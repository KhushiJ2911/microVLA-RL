"""Fail-closed Modal spend admission for all submitters on this machine."""
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import fcntl
import json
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
MARGIN = 1.4
RECEIPT_MARGIN = Decimal("1")
RECEIPT_TTL = 2 * 60 * 60
RESERVATION_GRACE = 10 * 60


class SpendRefused(RuntimeError):
    pass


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


def is_compute(name):
    name = field_name(name)
    if set(name.split("_")) & {"credit", "credits", "discount", "allowance", "storage", "volume", "volumes",
                               "disk", "filesystem", "network", "egress", "ingress"}:
        return False
    return bool(re.fullmatch(
        r"(?:ephemeral_apps?|deployed_apps?|sandbox(?:es)?|cpu|gpu|memory|compute|"
        r"(?:nvidia_)?(?:t4|l4|l40s|a10g?|a100|h100|h200|b200|b300|rtx_pro_6000))(?:_.*)?", name))


def billing_breakdown(data):
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError("Expected a workspace billing summary")
    data = {field_name(key): value for key, value in data.items()}
    for wrapper in ("summary", "billing_summary", "data"):
        if wrapper in data and isinstance(data[wrapper], dict):
            return billing_breakdown(data[wrapper])
    breakdown = data.get("metered_cost_breakdown", data)
    if not isinstance(breakdown, dict):
        raise ValueError("Expected a metered cost breakdown")
    return breakdown.items()


def parse_billing(payload, *, as_json=True):
    if as_json:
        rows = billing_breakdown(json.loads(payload, parse_float=Decimal))
    else:
        # Rich may render ANSI styles and table borders around the label and the amount.
        plain = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", payload)
        rows = (line.strip().strip("│┃|").rsplit(":", 1)
                for line in re.split(r"\n|\s+/\s+", plain) if ":" in line)
    amounts = [dollars(value) for name, value in rows if is_compute(name)]
    if not amounts:
        raise ValueError("No compute charges in Modal billing summary")
    return sum(amounts, Decimal(0))


def modal_output(*args):
    return subprocess.run(["modal", *args], check=True, capture_output=True, text=True, timeout=25).stdout


def metered_cost():
    """Read the workspace's metered compute spend before credits."""
    try:
        try:
            payload = modal_output("billing", "summary", "--json")
        except subprocess.CalledProcessError as exc:
            error = (exc.stderr or "").lower()
            if "--json" not in error or not any(
                message in error for message in ("no such option", "unknown option", "unrecognized argument")
            ):
                raise
            return parse_billing(modal_output("billing", "summary"), as_json=False)
        return parse_billing(payload)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError, InvalidOperation) as exc:
        raise SpendRefused("Cannot verify cumulative Modal compute billing. Submission refused.") from exc


def active_apps():
    data = json.loads(modal_output("app", "list", "--json"))
    if not isinstance(data, list):
        raise ValueError("Expected a list of Modal apps")
    apps = []
    for row in data:
        app = {field_name(key): value for key, value in row.items()}
        status = app["state"].strip().lower()
        if status in {"running", "ephemeral", "ephemeral (detached)"}:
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
    return Path(os.environ.get("MICROVLA_SPEND_LEDGER", state / "microvla-rl" / "modal-spend.json")).expanduser()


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
    except (OSError, ValueError, KeyError, TypeError, AttributeError, InvalidOperation) as exc:
        raise SpendRefused(f"Cannot verify Modal reservations in {path}. Submission refused.") from exc


def audit_receipt(state, key, action, now, before, after):
    event = dict(id=key, action=action, at=now, before=str(before), after=str(after))
    state.setdefault("receipt_audit", []).append(event)
    return event


def release_interrupted(state, now):
    pending = state["pending"]
    candidates = []
    for key, entry in pending.items():
        if entry["complete"]:
            continue
        exited = pid_exited(entry.get("pid"))
        if exited or now - entry["created_at"] > RESERVATION_GRACE:
            candidates.append((key, entry, exited))
    if not candidates:
        return
    try:
        apps = active_apps()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return
    for key, entry, exited in candidates:
        app_name = entry.get("app_name")
        has_app = any(name == app_name if app_name else tasks > 0 for name, tasks in apps)
        if exited or not has_app:
            audit_receipt(state, key, "released_no_app", now, dollars(entry["dollars"]), 0)
            if not exited:
                # A live client can still hand in a measurement after its app stops.
                billing_group(state)["released"][key] = dict(at=now, pid=entry.get("pid"))
            del pending[key]


def billing_group(state):
    return state.setdefault("inflight", dict(billed="0", measured="0", released={}))


def group_remainder(group, running=0):
    return max(Decimal(0), dollars(group["measured"]) + running - dollars(group["billed"]))


def restore_running_credit(state):
    # Older ledgers stored credited billing and the remaining estimate per reservation.
    for entry in state["pending"].values():
        if not entry["complete"] and "billed_while_running" in entry:
            credit = dollars(entry.pop("billed_while_running"))
            entry["dollars"] = str(dollars(entry["dollars"]) + credit)
            group = billing_group(state)
            group["billed"] = str(dollars(group["billed"]) + credit)


def close_group(state, now):
    group = state.get("inflight")
    if group is None:
        return
    for key, released in list(group["released"].items()):
        pid = released["pid"]
        if pid_exited(pid) or (pid is None and now - released["at"] > RECEIPT_TTL):
            del group["released"][key]
    pending = state["pending"]
    if group["released"] or any(not entry["complete"] for entry in pending.values()):
        return
    if "receipt_id" in group:
        pending[group["receipt_id"]] = dict(dollars=str(group_remainder(group)), complete=True,
                                             completed_at=group["completed_at"])
    del state["inflight"]


def check(cap, estimate=0, *, reservation_id=None, app_name=None):
    """Read real billing and atomically admit an optional new reservation."""
    cap, estimate = dollars(cap), dollars(estimate)
    with ledger() as state:
        actual = metered_cost()
        # Start a new baseline for compute. The old metered total included storage and egress.
        previous = dollars(state["compute"]) if "compute" in state else actual
        if actual < previous:
            # Modal revises provisional usage downwards at times. Keep the higher figure (conservative).
            print(f"spend: Modal compute ${actual:.4f} < ledger ${previous:.4f}; keeping the ledger value", file=sys.stderr)
            actual = previous
        delta = actual - previous
        pending = state["pending"]
        now = time.time()
        restore_running_credit(state)
        close_group(state, now)
        legacy_time = None
        for entry in pending.values():
            timestamp = "completed_at" if entry["complete"] else "created_at"
            if timestamp not in entry:
                # The last legacy ledger write bounds creation and completion from above.
                if legacy_time is None:
                    legacy_time = ledger_path().stat().st_mtime
                entry[timestamp] = legacy_time
        completed = {key: entry for key, entry in pending.items() if entry["complete"]}
        for key, entry in sorted(completed.items(), key=lambda item: item[1]["completed_at"]):
            remaining = dollars(entry["dollars"])
            # Apply billing increases oldest first, including receipts aging out this check.
            credited = min(delta, remaining)
            delta -= credited
            if now - entry["completed_at"] > RECEIPT_TTL:
                audit_receipt(state, key, "expired", now, remaining, 0)
                del pending[key]
            elif credited == remaining:
                audit_receipt(state, key, "billed", now, remaining, 0)
                del pending[key]
            elif credited:
                entry["dollars"] = str(remaining - credited)
                audit_receipt(state, key, "credited", now, remaining, entry["dollars"])
        group = state.get("inflight")
        if delta and (any(not entry["complete"] for entry in pending.values()) or (group and group["released"])):
            # Keep billing in the overlap group until all running estimates are replaced
            # by receipts or released. Future receipts may use any excess group credit.
            group = billing_group(state)
            group["billed"] = str(dollars(group["billed"]) + delta)
        # A stopped app can have newly reported charges before its client records a receipt.
        release_interrupted(state, now)
        close_group(state, now)
        running = sum(dollars(entry["dollars"]) for entry in pending.values() if not entry["complete"])
        completed_cost = sum(dollars(entry["dollars"]) for entry in pending.values() if entry["complete"])
        group = state.get("inflight")
        projected = actual + completed_cost + (group_remainder(group, running) if group else running) + estimate
        state["compute"] = str(actual)
        if projected <= cap and reservation_id is not None:
            pending[reservation_id] = dict(dollars=str(estimate), complete=False, created_at=now,
                                           pid=os.getpid(), app_name=app_name)
    if projected > cap:
        raise SpendRefused(f"Modal projected spend ${projected:.4f} exceeds cap ${cap:.2f} "
                           f"(compute ${actual:.4f}, next submission ${estimate:.4f})")
    return projected


@contextmanager
def reserve(cap, estimate, *, app_name=None):
    """Reserve before submission and retain the charge while billing catches up.

    A successful exit without a receipt retains the unbilled estimate until expiry.
    """
    key = uuid4().hex
    check(cap, estimate, reservation_id=key, app_name=app_name)
    estimate = charge = dollars(estimate)

    def receipt(cost):
        nonlocal charge
        measured = Decimal(str(cost))
        if not measured.is_finite():
            raise ValueError("Expected a finite measured cost")
        # Image builds and startup can make billed cost exceed container measurements.
        # Those charges enter the projection through actual when Modal reports them.
        charge = max(Decimal(0), measured) * RECEIPT_MARGIN

    try:
        yield receipt
    except BaseException:
        # A lost client can leave work running. Retain the active reservation.
        raise
    else:
        with ledger() as state:
            now = time.time()
            restore_running_credit(state)
            group = billing_group(state)
            entry = state["pending"].pop(key, None)
            released_entry = group["released"].pop(key, None)
            if entry is None and released_entry is None:
                # A client may have been released by the old ledger implementation.
                released = next((event for event in reversed(state.get("receipt_audit", []))
                                 if event["id"] == key and event["action"] == "released_no_app"), {})
                group["billed"] = str(dollars(group["billed"]) + dollars(released.get("billed_while_running", 0)))
            group.update(measured=str(dollars(group["measured"]) + charge), receipt_id=key, completed_at=now)
            if charge != estimate:
                audit_receipt(state, key, "shrunk" if charge < estimate else "increased", now, estimate, charge)
            close_group(state, now)
