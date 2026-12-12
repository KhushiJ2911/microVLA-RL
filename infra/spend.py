"""Fail-closed Modal spend admission for submitters sharing the project ledger."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException, InvalidOperation
import fcntl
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
MEASURED_FACTOR = Decimal("3")
MEASURED_FLOOR = Decimal("0.25")
RESERVATION_GRACE = 10 * 60
PROJECT_START = date(2026, 12, 8)  # Modal interprets ISO dates as midnight UTC.
PROJECT_CAP = Decimal("240")  # User raised 210 -> 240 on 2026-12-12 12:40 IST. Smaller caller limits still apply.
APP_PREFIX = "microvla-"
_stage_step = ContextVar("stage_step", default=None)


class SpendRefused(RuntimeError):
    pass


class SpendBusy(SpendRefused):
    pass


class HostInterrupted(RuntimeError):
    """A Stage 2 client lost its remote call; the runner must reconcile its app."""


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
    except HostInterrupted:
        raise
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


def parse_billing(payload, start, end, cutoff, *, by_app=None):
    """Sum this project's apps across all complete hours in one report page."""
    rows = json.loads(payload, parse_float=Decimal, object_pairs_hook=unique_fields)
    if not isinstance(rows, list):
        raise ValueError("Expected a list of Modal billing rows")
    total = Decimal(0)
    for row in rows:
        app = unique_fields((field_name(key), value) for key, value in row.items())
        description = app["description"]
        if not isinstance(description, str):
            raise ValueError("Invalid billing description")
        if not description.startswith(APP_PREFIX):
            continue
        # A report can also contain other billable objects such as volumes.
        app_id = app["object_id"]
        if not re.fullmatch(r"[a-z]+-.+", app_id):
            raise ValueError("Invalid billing object ID")
        if not app_id.startswith("ap-"):
            continue
        validate_app_id(app_id)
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
            if by_app is not None:
                by_app[app_id] = by_app.get(app_id, Decimal(0)) + cost
    return total


def modal_output(*args):
    return subprocess.run(["modal", *args], check=True, capture_output=True, text=True, timeout=25).stdout


def metered_cost(*, per_app=False):
    """Read project spend, optionally returning the same report by Modal app ID."""
    cutoff = datetime.fromtimestamp(time.time(), timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    today = cutoff.date()
    start = PROJECT_START
    total = Decimal(0)
    by_app = {} if per_app else None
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
            total += parse_billing(modal_output(*args), start, min(end, today + timedelta(days=1)), cutoff,
                                   by_app=by_app)
            if start == PROJECT_START and not total:
                raise ValueError("Missing historical Stage 1 project billing")
            start = end
        return (total, by_app) if per_app else total
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError,
            InvalidOperation, OverflowError) as exc:
        raise SpendRefused("Cannot verify cumulative Modal project billing. Submission refused.") from exc


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate JSON key: {key}")
        fields[key] = value
    return fields


def validate_app_id(value):
    # Match Modal 1.6.4's modal/_utils/name_utils.py and CLI app lookup.
    if not isinstance(value, str) or not re.fullmatch(r"ap-[a-zA-Z0-9]{22}", value):
        raise ValueError("Invalid Modal app ID")


def active_apps():
    data = json.loads(modal_output("app", "list", "--json"), object_pairs_hook=unique_fields)
    if not isinstance(data, list):
        raise ValueError("Expected a list of Modal apps")
    apps = []
    for row in data:
        app = unique_fields((field_name(key), value) for key, value in row.items())
        for field in ("app_id", "id"):
            if field in app:
                validate_app_id(app[field])
        status = app["state"].strip().lower()
        tasks = str(app["tasks"]).strip()
        if not status or not tasks.isdecimal():
            raise ValueError("Invalid Modal app state or task count")
        # A detached or stopping app can be momentarily idle. Conversely,
        # a terminal status alone cannot override a positive task count.
        if status in {"stopped", "disabled"} and int(tasks) == 0:
            continue
        name = app.get("description") or app.get("name") or app.get("app_name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("Invalid Modal app identity")
        apps.append((name, app.get("app_id", app.get("id"))))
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


def receipt_time(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("Invalid receipt time")
    return value


def check_old_reservations(locks, now):
    """Check only reservation status and age. Never import old amounts or billing."""
    path = ledger_path().with_name("modal-spend.json")

    def require_settled(key, complete, entry):
        if type(complete) is not bool:
            raise ValueError("Invalid reservation status")
        if not complete or now - receipt_time(entry["completed_at"]) < 3 * HOUR:
            reason = "is incomplete" if not complete else "completed less than 3 hours ago"
            raise SpendRefused(f"Submission refused. Reservation {key} in {path} {reason}. "
                               "Charges may still be missing from complete billing hours.")

    try:
        # Hold an existing writer lock through admission, without creating a sidecar.
        try:
            lock = locks.enter_context(path.with_suffix(".json.lock").open("rb"))
        except FileNotFoundError:
            pass
        else:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        try:
            old = json.loads(path.read_bytes())
        except FileNotFoundError:
            return
        for key, entry in old["pending"].items():
            require_settled(key, entry["complete"], entry)
        # An old overlap group may still hold released clients or a completed receipt.
        group = old.get("inflight")
        if group is not None:
            require_settled("inflight", not group["released"] and "completed_at" in group, group)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise SpendRefused(f"Cannot verify old Modal reservations in {path}. Submission refused.") from exc


def ledger_amount(value):
    # Both project ledger versions write Decimal strings, never billing objects.
    if not isinstance(value, str) or not re.fullmatch(r"-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?", value):
        raise ValueError("Invalid ledger amount")
    return dollars(value)


def load_project_ledger(path):
    state = json.loads(path.read_text(), object_pairs_hook=unique_fields)
    if not isinstance(state, dict) or not isinstance(state.get("pending"), dict):
        raise ValueError("Invalid project reservations")
    # The original project ledger only required pending. Never replace a
    # present but invalid high-water mark, or infer one from reservations.
    ledger_amount(state.setdefault("billed_high_water", "0"))
    for identity, measured in state.get("expired_measurements", {}).items():
        if not identity.strip():
            raise ValueError("Invalid measurement identity")
        ledger_amount(measured)
    for app_id, held in state.get("expired_holds", {}).items():
        validate_app_id(app_id)
        if ledger_amount(held) < ledger_amount(state["expired_measurements"][app_id]):
            raise ValueError("Expired hold below measurement")
    for key, entry in state["pending"].items():
        if not key or not isinstance(entry, dict) or type(entry.get("complete")) is not bool:
            raise ValueError("Invalid reservation")
        reserved = ledger_amount(entry["dollars"])
        if "measured" in entry and ledger_amount(entry["measured"]) > reserved:
            raise ValueError("Unreserved measured overrun")
        if not entry["complete"] or "created_at" in entry:
            receipt_time(entry["created_at"])
        if entry["complete"]:
            if receipt_time(entry["completed_at"]) < entry.get("created_at", 0):
                raise ValueError("Reservation completed before creation")
        elif "completed_at" in entry:
            raise ValueError("Incomplete reservation has a completion time")
        pid = entry.get("pid")
        if pid is not None and (type(pid) is not int or pid <= 0):
            raise ValueError("Invalid reservation PID")
        name = entry.get("app_name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("Invalid reservation app identity")
        if "app_id" in entry:
            validate_app_id(entry["app_id"])
    audit = state.get("receipt_audit", [])
    if not isinstance(audit, list):
        raise ValueError("Invalid receipt audit")
    for event in audit:
        if not isinstance(event["id"], str) or not isinstance(event["action"], str):
            raise ValueError("Invalid receipt event")
        receipt_time(event["at"])
        ledger_amount(event["before"])
        ledger_amount(event["after"])
    return state


def write_ledger(path, state):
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


@contextmanager
def ledger():
    path = ledger_path()
    try:
        if path.resolve() == path.with_name("modal-spend.json").resolve():
            raise SpendRefused("Project and old Modal ledgers must be separate. Submission refused.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = load_project_ledger(path)
            except FileNotFoundError:
                state = {"pending": {}, "billed_high_water": "0"}
                write_ledger(path, state)
            yield state
            write_ledger(path, state)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, DecimalException, OverflowError) as exc:
        raise SpendRefused(f"Cannot verify Modal reservations in {path}. Submission refused.") from exc


def audit_receipt(state, key, action, now, before, after):
    event = dict(id=key, action=action, at=now, before=str(before), after=str(after))
    state.setdefault("receipt_audit", []).append(event)
    return event


def reconcile_interrupted(state, now):
    pending = state["pending"]
    candidates = {key: entry for key, entry in pending.items() if not entry["complete"]
                  and now - entry["created_at"] > RESERVATION_GRACE
                  and pid_exited(entry.get("pid"))}
    if not candidates:
        return
    try:
        apps = active_apps()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return
    observed_at = time.time()
    for key, entry in candidates.items():
        # A recorded ID disambiguates repeated names. Missing identifying
        # information cannot rule out a match, so keep the full reservation.
        if app_id := entry.get("app_id"):
            has_app = any(not listed_id or listed_id == app_id for _, listed_id in apps)
        else:
            app_name = entry.get("app_name")
            has_app = any(not name or not app_name or name == app_name for name, _ in apps)
        if not has_app:
            # A dead client may have reported only the first shards of a wave.
            entry.pop("measured", None)
            entry.update(complete=True, completed_at=observed_at)
            audit_receipt(state, key, "reconciled_no_app", observed_at, entry["dollars"], entry["dollars"])


def measured_limit(measured):
    return max(MEASURED_FACTOR * measured, measured + MEASURED_FLOOR)


def completed_hold(entry):
    reserved = dollars(entry["dollars"])
    if "measured" not in entry:
        return reserved
    return min(reserved, measured_limit(dollars(entry["measured"])))


def calibration_error(measured, by_app, holds):
    for app_id, billed in by_app.items():
        if app_id not in measured:
            continue
        # Allow one floor per app, capped by the sum of individually capped holds.
        limit = min(measured_limit(measured[app_id]), holds[app_id])
        if billed > limit:
            return SpendRefused(f"measured-cost factor violated for {app_id}: billed ${billed} > "
                                f"${limit} (measured ${measured[app_id]}, held ${holds[app_id]})")
    return None


def check(cap, estimate=0, *, reservation_id=None, app_name=None):
    """Add running reservations and lagging receipts to the billing high-water mark."""
    cap, estimate = min(dollars(cap), PROJECT_CAP), dollars(estimate)
    with ExitStack() as locks, ledger() as state:
        # A report fetched across an hour boundary cannot justify expiry at that boundary.
        now = time.time()
        check_old_reservations(locks, now)
        total, by_app = metered_cost(per_app=True)
        actual = max(dollars(state["billed_high_water"]), total)
        state["billed_high_water"] = str(actual)
        reconcile_interrupted(state, now)
        pending = state["pending"]
        # Compare like periods. The report is cumulative even after individual
        # waves expire, so retain their measurements and holds for calibration only.
        # Legacy history can also contain app names. Only report IDs are eligible.
        measured = {app_id: dollars(value) for app_id, value in state.get("expired_measurements", {}).items()
                    if app_id in by_app}
        # Older ledgers only guarantee that each hold covered its measurement.
        expired_holds = state.get("expired_holds", {})
        holds = {app_id: dollars(expired_holds.get(app_id, cost)) for app_id, cost in measured.items()}
        running = completed_cost = Decimal(0)
        for key, entry in list(pending.items()):
            if not entry["complete"]:
                running += dollars(entry["dollars"])
                continue
            amount = completed_hold(entry)
            # The partial hour containing completion does not count toward the two full hours.
            expires = ceil(entry["completed_at"] / HOUR) * HOUR + RECEIPT_TTL
            if "app_id" in entry and "measured" in entry:
                app_id = entry["app_id"]
                cost = dollars(entry["measured"])
                measured[app_id] = measured.get(app_id, Decimal(0)) + cost
                holds[app_id] = holds.get(app_id, Decimal(0)) + amount
                if now >= expires:
                    history = state.setdefault("expired_measurements", {})
                    old_cost = dollars(history.get(app_id, "0"))
                    old_hold = dollars(expired_holds.get(app_id, old_cost))
                    history[app_id] = str(old_cost + cost)
                    state.setdefault("expired_holds", expired_holds)[app_id] = str(old_hold + amount)
            if now >= expires:
                audit_receipt(state, key, "expired", now, amount, 0)
                del pending[key]
            else:
                completed_cost += amount
        projected = actual + running + completed_cost + estimate
        violation = calibration_error(measured, by_app, holds)
        if violation:
            record_failure(violation)
        elif projected <= cap and reservation_id is not None:
            pending[reservation_id] = dict(dollars=str(estimate), complete=False, created_at=now,
                                           pid=os.getpid(), app_name=app_name)
    # Persist the high-water mark even on refusal.
    if violation:
        raise violation
    if projected > cap:
        if os.environ.get("MICROVLA_STAGE1_STEP") or os.environ.get("MICROVLA_STAGE2_STEP"):
            if completed_cost and actual + running + estimate <= cap:
                raise SpendBusy("Waiting for completed Modal receipts to expire")
            if running and actual + completed_cost + estimate <= cap:
                raise SpendBusy("Waiting for active Modal reservations to clear")
        raise SpendRefused(f"Modal projected spend ${projected:.4f} exceeds cap ${cap:.2f} "
                           f"(project billing ${actual:.4f}, next submission ${estimate:.4f})")
    return projected


class Receipt:
    def __init__(self, key):
        self.key = key
        self._run_incomplete = False
        self._succeeded = False

    def _bind(self, app):
        try:
            app_id = app.app_id
            validate_app_id(app_id)
        except (AttributeError, ValueError) as exc:
            raise SpendRefused("Cannot verify the running Modal app ID. Submission refused.") from exc
        with ledger() as state:
            entry = state["pending"][self.key]
            if entry["complete"] or "app_id" in entry:
                raise SpendRefused("Modal reservation already used")
            entry["app_id"] = app_id

    @contextmanager
    def run(self, app):
        """Bind the running app to this reservation before submitting work."""
        self._succeeded = False
        self._run_incomplete = True
        completed = False
        suppressed = None
        with app.run():
            try:
                self._bind(app)
                yield
                completed = True
            except BaseException as exc:
                suppressed = exc
                raise
        # Modal can suppress KeyboardInterrupt. A normal app exit alone
        # does not establish that the wave finished.
        if suppressed is not None:
            raise suppressed
        if not completed:
            raise KeyboardInterrupt
        self._run_incomplete = False

    def __call__(self, cost):
        """Report cumulative progress. This can increase the hold, never reduce it."""
        self._succeeded = False
        measured = Decimal(str(cost))
        if not measured.is_finite() or measured < 0:
            raise ValueError("Expected a finite nonnegative measured cost")
        with ledger() as state:
            entry = state["pending"][self.key]
            if entry["complete"] or measured < dollars(entry.get("measured", "0")):
                raise SpendRefused("Invalid cumulative Modal measurement")
            entry["measured"] = str(measured)
            reserved = dollars(entry["dollars"])
            if measured > reserved:
                entry["dollars"] = str(measured)
                audit_receipt(state, self.key, "increased", time.time(), reserved, measured)

    def succeeded(self, cost):
        """Confirm the final measurement after verifying the entire submission."""
        if self._run_incomplete:
            raise SpendRefused("Cannot confirm an unfinished Modal run")
        self(cost)
        self._succeeded = True


@contextmanager
def reserve(cap, estimate, *, app_name=None):
    """Reserve before submission and retain the charge while billing catches up.

    Start the app with receipt.run(app). Report partial costs with receipt(cost).
    After the run and all outcome checks, call receipt.succeeded(total_cost).
    Otherwise retain the full hold and exclude the measurement from calibration.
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

    # Billing lookup and cap waits can outlast the runner's stop decision.
    if failure := stage_failure_record():
        with ledger() as state:
            del state["pending"][key]  # Never submitted.
        raise SpendRefused(f"Stage {2 if os.environ.get('MICROVLA_STAGE2_FAILURE') else 1} submission blocked by {failure}")
    receipt = Receipt(key)
    yield receipt
    # A caller may catch the interruption before leaving reserve().
    if receipt._run_incomplete:
        return
    with ledger() as state:
        entry = state["pending"][key]
        if not receipt._succeeded:
            # Drop partial evidence atomically with completion. Overruns are
            # already included in dollars and survive until the hold expires.
            entry.pop("measured", None)
        entry.update(complete=True, completed_at=time.time())
