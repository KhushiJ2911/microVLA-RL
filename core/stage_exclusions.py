"""A7 gate evidence. The ledger is append-only and each event binds its source receipt."""
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
from pathlib import Path

from core import protocols, stage_layout
from core.common import sync_directory
from core.rollout import atomic_bytes


PILOT = stage_layout.PILOT
LABEL_GATE = "good>bad"
FLIP_GATE = "flip"


def ledger_path():
    return protocols.STAGE_SELECTION.with_name("exclusions.json")


@contextmanager
def locked(path):
    # Keep the ledger lock independent of the frozen-selection directory lock.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def event_key(item):
    return item["seed"], item["variant"], item["gate"], item["lr"]


def validate_ledger(data, path, locks):
    from core import stage_evidence

    items = tuple(json.loads(data)["failures"])
    if data != ledger_bytes(items):
        raise ValueError("Invalid Stage 1 exclusions")
    keys = []
    for item in items:
        seed, variant, gate, lr = event_key(item)
        if (type(seed) is not int or seed not in (PILOT, *protocols.ANALYSIS_SEEDS)
                or variant not in protocols.RECAP_VARIANTS or gate not in (FLIP_GATE, LABEL_GATE)
                or lr not in protocols.STAGE_LRS):
            raise ValueError(f"Invalid Stage 1 exclusion event: {item}")
        keys.append(event_key(item))
    if keys != sorted(set(keys)):
        raise ValueError("Stage 1 exclusion events must be unique and sorted")
    if items and locks is None:
        locks = protocols.read_stage_locks(path.parent / "locks")
    # Practice gates depend on which trials survived the flip gate.
    flips = []
    for gate in (FLIP_GATE, LABEL_GATE):
        for item in items:
            if item["gate"] != gate:
                continue
            seed, variant, _, lr = event_key(item)
            expected = stage_evidence.canonical_exclusion_event(variant, seed, lr, gate, locks,
                                                                 flips=flips, claimed=item)
            if gate == FLIP_GATE:
                flips.append(expected)
    return items


def finish_write(path, data, *, write_ledger=True, write_sidecar=True):
    if write_ledger:
        atomic_bytes(path, data)
    if write_sidecar:
        atomic_bytes(path.with_suffix(".sha256"), (sha256(data).hexdigest() + "\n").encode())
    sync_directory(path.parent)
    path.with_suffix(".pending").unlink()
    sync_directory(path.parent)


def read_ledger(path, locks):
    sidecar = path.with_suffix(".sha256")
    pending = path.with_suffix(".pending")
    data = path.read_bytes() if path.exists() else None
    pin = sidecar.read_text().strip() if sidecar.exists() else None
    actual = sha256(data).hexdigest() if data is not None else None
    if pending.exists():
        # A durable pending update allows either file to still hold its previous version.
        transaction = json.loads(pending.read_bytes())
        previous = transaction["previous_sha256"]
        new_data = ledger_bytes(transaction["failures"])
        new_pin = sha256(new_data).hexdigest()
        if actual not in (previous, new_pin) or pin not in (previous, new_pin):
            raise ValueError("Stage 1 exclusions disagree with the pending update")
        items = validate_ledger(new_data, path, locks)
        if data is not None and actual == previous:
            recovered = {event_key(item): protocols.manifest_bytes(item) for item in items}
            if any(recovered.get(event_key(item)) != protocols.manifest_bytes(item)
                   for item in validate_ledger(data, path, locks)):
                raise ValueError("Pending Stage 1 exclusions would replace existing evidence")
        finish_write(path, new_data, write_ledger=actual != new_pin, write_sidecar=pin != new_pin)
        return items
    if actual != pin:
        raise ValueError("Stage 1 exclusions disagree with exclusions.sha256")
    return () if data is None else validate_ledger(data, path, locks)


def read(path=None, *, locks=None):
    path = ledger_path() if path is None else path
    if not path.parent.exists():
        return ()
    with locked(path):
        return read_ledger(path, locks)


def receipt_name(receipt):
    receipt = Path(receipt)
    if receipt.is_relative_to(protocols.REPO_ROOT):
        receipt = receipt.relative_to(protocols.REPO_ROOT)
    return str(receipt)


def event(variant, lr, seed, gate, values, receipt, data):
    return dict(variant=variant, lr=lr, seed=seed, gate=gate, values=values,
                receipt=receipt_name(Path(receipt).resolve()),
                receipt_sha256=sha256(data).hexdigest())


def record(events, path=None, *, locks=None):
    if not events:
        return
    path = ledger_path() if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path):
        previous = read_ledger(path, locks)
        merged = {event_key(item): item for item in previous}
        for item in events:
            key = event_key(item)
            if protocols.manifest_bytes(merged.setdefault(key, item)) != protocols.manifest_bytes(item):
                raise ValueError(f"Conflicting Stage 1 exclusion evidence for {key}")
        if len(merged) != len(previous):
            failures = [merged[key] for key in sorted(merged)]
            data = ledger_bytes(failures)
            validate_ledger(data, path, locks)
            transaction = dict(previous_sha256=digest(previous), failures=failures)
            atomic_bytes(path.with_suffix(".pending"), protocols.manifest_bytes(transaction))
            sync_directory(path.parent)
            finish_write(path, data)


def registered_output(out, *, trial=None, path=None, locks=None):
    """Report a protected destination or trial so callers can skip it without a stage stop."""
    from core import stage_evidence

    out = Path(out).expanduser().resolve()
    for item in read(path, locks=locks):
        seed, mode, gate, lr = event_key(item)
        if trial == (mode, seed, lr):
            print(f"Skipped {out}: Stage 1 trial already registered ({mode}, seed {seed}, LR {lr:g}).", flush=True)
            return True
        receipt = stage_evidence.exclusion_receipt(mode, seed, lr, gate)
        fit = stage_evidence.exclusion_fit_receipt(mode, seed, lr)
        protected = (receipt, fit, fit.with_name("compute.json"), fit.with_name("latest.pt"))
        alias = out / receipt.name
        if (any(file.is_relative_to(out) or (out / file.name).resolve() == file for file in protected)
                or (alias.is_file() and sha256(alias.read_bytes()).hexdigest() == item["receipt_sha256"])):
            print(f"Skipped {out}: output is protected by the Stage 1 exclusion at {receipt}.", flush=True)
            return True
    return False


def failed_rates(events, variant, seed=PILOT):
    return {item["lr"] for item in events if item["variant"] == variant and item["seed"] == seed
            and item["gate"] == FLIP_GATE}


def excluded_variants(events):
    return {variant for variant in protocols.RECAP_VARIANTS
            if failed_rates(events, variant) == set(protocols.STAGE_LRS)
            or any(item["variant"] == variant and (item["seed"] != PILOT or item["gate"] == LABEL_GATE)
                   for item in events)}


def digest(events):
    return sha256(ledger_bytes(events)).hexdigest() if events else None


def ledger_bytes(events):
    return protocols.manifest_bytes(dict(amendment="A7", failures=list(events)))
