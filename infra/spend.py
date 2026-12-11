"""Fail-closed Modal spend admission for submitters sharing the project ledger."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import fcntl
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from uuid import uuid4


DEFAULT_CAP = 25.5
DEFAULT_MAX_CONTAINERS = 40
DEFAULT_STAGE_FAILURE = Path("runs/stage1/failure.json")
MARGIN = 1.4
HOUR = 3600
RECEIPT_TTL = 2 * HOUR
RESERVATION_GRACE = 10 * 60
PROJECT_START = date(2026, 12, 8)  # Modal interprets ISO dates as midnight UTC.
PROJECT_CAP = Decimal("210")  # A9 ceiling. Smaller caller limits still apply.
APP_PREFIX = "microvla-"
_stage_step = ContextVar("stage_step", default=None)


class SpendRefused(RuntimeError):
    pass


class SpendBusy(SpendRefused):
    pass


def stage_app_name(default, suffix=""):
    name = os.environ.get("MICROVLA_STAGE2_STEP") or os.environ.get("MICROVLA_STAGE1_STEP")
    return f"{name}{suffix}" if name else default


def stage_failure_path():
    value = os.environ.get("MICROVLA_STAGE2_FAILURE") or os.environ.get("MICROVLA_STAGE1_FAILURE")
    return Path(value) if value else DEFAULT_STAGE_FAILURE


def stage_failure_record():
    path = stage_failure_path()
    try:
        path.stat()
    except FileNotFoundError:
        return None
    return path


def assert_no_failure():
    if failure := stage_failure_record():
        raise SpendRefused(f"Stage {2 if os.environ.get('MICROVLA_STAGE2_FAILURE') else 1} submission blocked by {failure}")


def record_failure(error, *, phase=None, step=None, status=1):
    from core.common import atomic_write

    if stage_failure_record() is not None:
        return
    path = stage_failure_path()
    stage2 = os.environ.get("MICROVLA_STAGE2_FAILURE")
    phase = phase or os.environ.get("MICROVLA_STAGE2_PHASE" if stage2 else "MICROVLA_STAGE1_PHASE")
    state = os.environ.get("MICROVLA_STAGE2_STATE" if stage2 else "MICROVLA_STAGE1_STATE")
    step = Path(state).name if state else step or _stage_step.get()
    evidence = {}
    if stage2 and hasattr(error, "measurements"):
        evidence["gate_measurements"] = error.measurements
    if stage2 and state:
        from hashlib import sha256

        context = Path(state) / "failure-context.json"
        if context.is_file():
            evidence.update(json.loads(context.read_bytes()))
            source = Path(evidence["source_receipt"])
            if not source.is_file() and source.name == "training.json" and source.with_name("started.json").is_file():
                source = source.with_name("started.json")
                evidence["source_receipt"] = str(source)
            if not source.is_file() and (state_path := Path(state) / "request.json").is_file():
                source = state_path
                evidence["source_receipt"] = str(source)
            if source.is_file():
                data = source.read_bytes()
                evidence.update(source_receipt_sha256=sha256(data).hexdigest(), measurements=json.loads(data))
    try:
        with atomic_write(path, "w", overwrite=False) as file:
            json.dump(dict(phase=phase, step=step, status=status, error=str(error),
                           time=datetime.now(timezone.utc).isoformat(), **evidence), file, indent=2)
            file.write("\n")
    except FileExistsError:
        pass  # Keep the first failure when children and the runner report concurrently.


@contextmanager
def stage_step(step=None, *, enabled=True):
    """Record errors at the Stage 1 command boundary or before a resource is released."""
    name = step or _stage_step.get() or os.environ.get("MICROVLA_STAGE2_STEP") or os.environ.get("MICROVLA_STAGE1_STEP")
    if not enabled or name is None:
        yield
        return
    token = _stage_step.set(name)
    try:
        yield
    except SystemExit as exc:
        if exc.code:
            record_failure(exc, status=exc.code if isinstance(exc.code, int) else 1)
        raise
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            record_failure("Interrupted by SIGINT", status=130)
        else:
            record_failure(exc)
        raise
    finally:
        _stage_step.reset(token)


def dollars(value):
    if isinstance(value, dict):
        if value.get("currency", "USD").upper() != "USD":
            raise ValueError("Expected USD billing")
        value = value.get("amount", value.get("usd"))
    amount = Decimal(str(value).strip().removeprefix("$").replace(",", ""))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a finite nonnegative dollar amount")
    return amount


def field_name(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def parse_billing(payload, start, end, cutoff):
    """Sum this project's apps across all complete hours in one report page."""
    rows = json.loads(payload, parse_float=Decimal)
    if not isinstance(rows, list):
        raise ValueError("Expected a list of Modal billing rows")
    total = Decimal(0)
    for row in rows:
        app = {field_name(key): value for key, value in row.items()}
        description = app["description"]
        if not isinstance(description, str):
            raise ValueError("Invalid billing description")
        if not description.startswith(APP_PREFIX):
            continue
        # A report can also contain other billable objects such as volumes.
        if not re.fullmatch(r"[a-z]+-.+", app["object_id"]):
            raise ValueError("Invalid billing object ID")
        if not app["object_id"].startswith("ap-"):
            continue
        # Modal emits ISO timestamps without a suffix for UTC.
        hour = datetime.fromisoformat(app["interval_start"])
        if hour.tzinfo is not None:
            hour = hour.astimezone(timezone.utc).replace(tzinfo=None)
        if hour.minute or hour.second or hour.microsecond:
            raise ValueError("Expected UTC hourly billing buckets")
        if not start <= hour.date() < end:
            raise ValueError("Billing row outside requested page")
        cost = dollars(app["cost"])
        if hour < cutoff:
            total += cost
    return total


def modal_output(*args):
    return subprocess.run(["modal", *args], check=True, capture_output=True, text=True, timeout=25).stdout


def metered_cost():
    """Read project spend from the fixed start or refuse the entire submission."""
    cutoff = datetime.fromtimestamp(time.time(), timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    today = cutoff.date()
    start = PROJECT_START
    total = Decimal(0)
    try:
        if today < start:
            raise ValueError("Clock precedes project start")
        while start <= today:
            end = start + timedelta(days=7)
            args = ["billing", "report", "--json", "--resolution", "h", "--start", start.isoformat()]
            # UTC end is exclusive. Default to now on the last page to include
            # today's complete hours without requesting future usage.
            if end <= today:
                args.extend(["--end", end.isoformat()])
            total += parse_billing(modal_output(*args), start, min(end, today + timedelta(days=1)), cutoff)
            if start == PROJECT_START and not total:
                raise ValueError("Missing historical Stage 1 project billing")
            start = end
        return total
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError,
            InvalidOperation, OverflowError) as exc:
        raise SpendRefused("Cannot verify cumulative Modal project billing. Submission refused.") from exc


def active_apps():
    data = json.loads(modal_output("app", "list", "--json"))
    if not isinstance(data, list):
        raise ValueError("Expected a list of Modal apps")
    apps = []
    for row in data:
        app = {field_name(key): value for key, value in row.items()}
        status = app["state"].strip().lower()
        if status not in {"stopped", "disabled"}:
            tasks = int(str(app["tasks"]))
            if tasks < 0:
                raise ValueError("Expected a nonnegative Modal task count")
            name = app.get("description") or app.get("name") or app.get("app_name")
            apps.append((name, tasks))
    return apps


def pid_exited(pid):
    if pid is not None:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
    return False


def ledger_path():
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
    # The workspace ledger and its MICROVLA_SPEND_LEDGER override belong to older checkouts.
    return state.expanduser() / "microvla-rl" / "modal-spend-project.json"


def receipt_expiry(completed):
    if type(completed) not in (int, float) or not isfinite(completed) or completed < 0:
        raise ValueError("Invalid receipt time")
    return ceil(completed / HOUR) * HOUR + RECEIPT_TTL


def carry_legacy(state, old, prefix, modified, now):
    """Reconstruct outstanding charges without adopting the old workspace meter or its credits."""
    pending = old["pending"]
    if not isinstance(pending, dict):
        raise ValueError("Invalid legacy reservations")
    group = old.get("inflight")
    if group is not None:
        if group["released"]:
            raise ValueError("Unresolved legacy releases require reconciliation")
        if dollars(group["measured"]):
            if group["receipt_id"] in pending:
                raise ValueError("Ambiguous legacy receipt identity")
            pending[group["receipt_id"]] = dict(complete=True, dollars=group["measured"],
                                                completed_at=group["completed_at"])
    # A legacy billing delta could shrink or remove an entire receipt. Its audit
    # timestamp bounds completion from above, even for a removed receipt.
    for event in old.get("receipt_audit", []):
        if event["action"] not in {"credited", "billed", "expired", "shrunk", "increased", "reconciled_no_app",
                                   "released_no_app"}:
            continue
        if now < receipt_expiry(event["at"]):
            entry = pending.setdefault(event["id"], dict(complete=True, dollars="0", completed_at=event["at"]))
            entry["dollars"] = str(max(dollars(entry["dollars"]), dollars(event["before"]), dollars(event["after"])))
    for key, entry in pending.items():
        if type(entry["complete"]) is not bool:
            raise ValueError("Invalid legacy reservation")
        if entry.get("app_name") and not entry["app_name"].startswith(APP_PREFIX):
            continue
        amount = dollars(entry["dollars"]) + dollars(entry.get("billed_while_running", 0))
        if entry["complete"]:
            completed = entry.get("completed_at", modified)
            if now >= receipt_expiry(completed):
                continue
            carried = dict(complete=True, completed_at=completed)
        else:
            carried = dict(complete=False, created_at=entry.get("created_at", modified),
                           pid=entry.get("pid"), app_name=entry.get("app_name"))
        identity = f"legacy:{prefix}:{key}"
        state["pending"][identity] = dict(carried, dollars=str(amount))
        audit_receipt(state, identity, "carryover", now, 0, amount)


def verify_handoff(state, locks, now):
    """Old submitters must stay stopped. Pin read-only inputs and refuse subsequent drift."""
    path = ledger_path()
    paths = {path.with_name("modal-spend.json").resolve()}
    if override := os.environ.get("MICROVLA_SPEND_LEDGER"):
        paths.add(Path(override).expanduser().resolve())
    snapshots = {}
    for index, old in enumerate(sorted(paths)):
        if old == path.resolve():
            raise ValueError("Legacy and project ledgers must be separate")
        # Older clients lock the sidecar and atomically replace the data file.
        # Never create a missing legacy lock or open a legacy file for writing.
        try:
            lock = locks.enter_context(old.with_suffix(old.suffix + ".lock").open("rb"))
        except FileNotFoundError:
            pass
        else:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        try:
            data = old.read_bytes()
        except FileNotFoundError:
            snapshots[str(old)] = None
            continue
        snapshots[str(old)] = sha256(data).hexdigest()
        if "legacy_sources" not in state:
            carry_legacy(state, json.loads(data), index, old.stat().st_mtime, now)
    if state.setdefault("legacy_sources", snapshots) != snapshots:
        raise SpendRefused("Legacy Modal ledger changed after handoff. Stop older submitters and reconcile.")


@contextmanager
def ledger():
    path = ledger_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(path.read_text()) if path.exists() else {"pending": {}}
            yield state
            with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
                temporary = Path(file.name)
                try:
                    json.dump(state, file)
                    file.flush()
                    os.fsync(file.fileno())
                    temporary.replace(path)
                    fd = os.open(path.parent, os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                finally:
                    temporary.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, InvalidOperation, OverflowError) as exc:
        raise SpendRefused(f"Cannot verify Modal reservations in {path}. Submission refused.") from exc


def audit_receipt(state, key, action, now, before, after):
    event = dict(id=key, action=action, at=now, before=str(before), after=str(after))
    state.setdefault("receipt_audit", []).append(event)
    return event


def reconcile_interrupted(state, now):
    pending = state["pending"]
    candidates = {key: entry for key, entry in pending.items() if not entry["complete"]
                  and now - entry["created_at"] > RESERVATION_GRACE
                  and (entry.get("pid") is None or pid_exited(entry["pid"]))}
    if not candidates:
        return
    try:
        apps = active_apps()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return
    observed_at = time.time()
    for key, entry in candidates.items():
        app_name = entry.get("app_name")
        has_app = any((not name or name == app_name) if app_name else tasks > 0 for name, tasks in apps)
        if not has_app:
            entry.update(complete=True, completed_at=observed_at)
            audit_receipt(state, key, "reconciled_no_app", observed_at, entry["dollars"], entry["dollars"])


def check(cap, estimate=0, *, reservation_id=None, app_name=None):
    """Count complete billing hours plus each outstanding job in full under the ledger lock."""
    cap, estimate = min(dollars(cap), PROJECT_CAP), dollars(estimate)
    with ExitStack() as locks, ledger() as state:
        # A report fetched across an hour boundary cannot justify expiry at that boundary.
        now = time.time()
        if "legacy_sources" in state and "billed_high_water" not in state:
            raise ValueError("Missing project billing high-water mark")
        verify_handoff(state, locks, now)
        reported = metered_cost()
        actual = max(reported, dollars(state.get("billed_high_water", 0)))
        state["billed_high_water"] = str(actual)
        reconcile_interrupted(state, now)
        pending = state["pending"]
        running = completed_cost = Decimal(0)
        for key, entry in list(pending.items()):
            amount = dollars(entry["dollars"])
            if not entry["complete"]:
                running += amount
                continue
            # The partial hour containing completion does not count toward the two full hours.
            expires = receipt_expiry(entry["completed_at"])
            if now >= expires:
                audit_receipt(state, key, "expired", now, amount, 0)
                del pending[key]
            else:
                completed_cost += amount
        projected = actual + running + completed_cost + estimate
        if projected <= cap and reservation_id is not None:
            pending[reservation_id] = dict(dollars=str(estimate), complete=False, created_at=now,
                                           pid=os.getpid(), app_name=app_name)
    if projected > cap:
        without_running = actual + completed_cost + estimate
        if (os.environ.get("MICROVLA_STAGE1_STEP") or os.environ.get("MICROVLA_STAGE2_STEP")) and running and without_running <= cap:
            raise SpendBusy("Waiting for active Modal reservations to clear")
        raise SpendRefused(f"Modal projected spend ${projected:.4f} exceeds cap ${cap:.2f} "
                           f"(project billing ${actual:.4f}, next submission ${estimate:.4f})")
    return projected


@contextmanager
def reserve(cap, estimate, *, app_name=None):
    """Reserve before submission and retain the charge while billing catches up.

    A successful exit without a measurement retains the full estimate until expiry.
    """
    key = uuid4().hex
    while True:
        assert_no_failure()
        try:
            projected = check(cap, estimate, reservation_id=key, app_name=app_name)
            if os.environ.get("MICROVLA_STAGE2_STEP"):
                print(f"spend: {app_name}: reserve ${dollars(estimate):.4f}, "
                      f"projected project spend ${projected:.4f} of ${min(dollars(cap), PROJECT_CAP):.2f}", flush=True)
            break
        except SpendBusy as exc:
            print(f"spend: {exc}", file=sys.stderr, flush=True)
            time.sleep(5)

    def receipt(cost):
        measured = Decimal(str(cost))
        if not measured.is_finite():
            raise ValueError("Expected a finite measured cost")
        if measured <= dollars(estimate):
            return
        # Persist overruns immediately, even if the client later loses the app.
        with ledger() as state:
            entry = state["pending"][key]
            reserved = dollars(entry["dollars"])
            if measured > reserved:
                entry["dollars"] = str(measured)
                audit_receipt(state, key, "increased", time.time(), reserved, measured)

    # Billing lookup and cap waits can outlast the runner's stop decision.
    if failure := stage_failure_record():
        with ledger() as state:
            del state["pending"][key]  # Never submitted.
        raise SpendRefused(f"Stage {2 if os.environ.get('MICROVLA_STAGE2_FAILURE') else 1} submission blocked by {failure}")
    # On exception the client may have left work running. Keep the active reservation.
    yield receipt
    with ledger() as state:
        state["pending"][key].update(complete=True, completed_at=time.time())
