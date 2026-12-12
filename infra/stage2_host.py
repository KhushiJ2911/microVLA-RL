"""Outcome-blind Stage 2 host attempts. Only the runner can authorize another child."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

from infra import spend


KINDS = ("fit", "recap-dense", "collect", "evaluate")
MAX_ATTEMPTS = 3
INTERRUPTED_EXIT = 75
WAIT_SECONDS = 180
POLL_SECONDS = 5
_current = ContextVar("stage2_host", default=None)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def number():
    return _current.get()["attempt"] if _current.get() else 1


def staging(out):
    return out / f"host-{number()}" if _current.get() else out


def scope_key(key):
    return (*key, number()) if _current.get() else key


def publish(out, names):
    folder = staging(out)
    if folder != out:
        for name in names:
            (out / name).hardlink_to(folder / name)


def save_fit_return(folder, started, metrics, checkpoint, **fields):
    """Commit the return before leaving the app. The seal comes last."""
    from core import protocols as p
    from core.common import atomic_write

    digest = None
    if checkpoint is not None:
        digest = sha256(checkpoint).hexdigest()
        with atomic_write(folder / "returned.pt", "wb", overwrite=False) as output:
            output.write(checkpoint)
    record = p.seal_manifest(started_sha256=started["sha256"], metrics=metrics, checkpoint_sha256=digest, **fields)
    with atomic_write(folder / "returned.json", "wb", overwrite=False) as output:
        output.write(p.manifest_bytes(record))


def read_fit_return(folder, started):
    from core import stage2_protocol as s
    from core.stage2_evidence import GateError

    saved = s.read_sealed(folder / "returned.json")
    path = folder / "returned.pt"
    checkpoint = path.read_bytes() if path.exists() else None
    digest = sha256(checkpoint).hexdigest() if checkpoint is not None else None
    if saved["started_sha256"] != started["sha256"] or saved["checkpoint_sha256"] != digest:
        raise GateError("Stage 2 pending worker return changed on resume")
    return saved, checkpoint


class WorkerError(RuntimeError):
    """Preserve the worker origin across SDK exception serialization."""


def protect_worker(function):
    """Modal can re-raise a serialized worker exception as its original Python type."""
    if not _current.get():
        return function

    @wraps(function)
    def protected(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            raise WorkerError(f"Stage 2 worker raised {type(exc).__name__}: {exc}") from exc

    return protected


def worker_error(error):
    from infra.modal_app import modal

    return isinstance(error, (WorkerError, modal.exception.FunctionTimeoutError)) or hasattr(error, "__line_cache__")


def transient(error):
    from infra.modal_app import modal
    from grpclib import GRPCError, Status

    if worker_error(error):
        return False
    if isinstance(error, (modal.exception.ConnectionError, modal.exception.ClientClosed, TimeoutError)):
        return True
    if type(error) is modal.exception.TimeoutError:
        return True
    if isinstance(error, GRPCError):
        status = getattr(error, "_grpc_status", None) or getattr(error, "status", None)
        return status in (Status.UNAVAILABLE, Status.DEADLINE_EXCEEDED)
    grpc = sys.modules.get("grpc")
    if grpc and isinstance(error, grpc.RpcError) and callable(getattr(error, "code", None)):
        return error.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
    return isinstance(error, OSError) and error.errno == socket.EAI_AGAIN


def remember_app(app_id, name, reservation):
    host = _current.get()
    if host is not None:
        spend.validate_app_id(app_id)
        host["apps"].append(dict(app_id=app_id, name=name, reservation=reservation))


@contextmanager
def run(receipt, app):
    host = _current.get()
    if host is None:
        with receipt.run(app):
            yield
        return
    if host.get("status") == "completed":
        raise ValueError("Cannot resubmit a completed Stage 2 host attempt")
    entered = finished = False
    interruption = None

    try:
        with receipt.run(app):
            entered = True
            remember_app(app.app_id, app.name, receipt.key)
            try:
                yield
                finished = True
            except spend.HostInterrupted as exc:
                interruption = exc
                raise
    except Exception as exc:
        if interruption is not None:
            raise interruption
        if not entered and getattr(app, "app_id", None) and transient(exc):
            remember_app(app.app_id, app.name, receipt.key)
            client_error(exc)
        if finished and host["kind"] in ("collect", "evaluate"):
            client_error(exc)
        raise


def terminal(error):
    """Only a worker exception or a returned gate failure permanently closes an attempt."""
    host = _current.get()
    if host is not None:
        host.update(status="failed", error=str(error), error_type=type(error).__name__)


def client_error(error, exact=None, groups=(), pending=None):
    """Classify errors at the SDK boundary, never in guards or local processing."""
    host = _current.get()
    if host is None or not host["apps"]:
        return
    if worker_error(error):
        terminal(error)
        return
    if not transient(error):
        return
    missing = []
    if exact is not None:
        missing = [exact.paths(keys)[0].name for keys in groups if keys <= pending]
    host.update(app_id=host["apps"][-1]["app_id"], unresolved=missing,
                error_type=f"{type(error).__module__}.{type(error).__name__}", error=str(error), time=timestamp())
    raise spend.HostInterrupted(str(error)) from error


def responses(stream, exact, groups, pending):
    try:
        yield from stream
    except Exception as exc:
        client_error(exc, exact, groups, pending)
        raise


def wait_stopped(app):
    app_id = app["app_id"]
    spend.validate_app_id(app_id)
    if not app["name"].startswith("microvla-s2-"):
        raise ValueError("Not a Stage 2 runner app")
    stop_at = time.monotonic() + WAIT_SECONDS
    deadline = stop_at + WAIT_SECONDS
    requested = False
    while time.monotonic() < deadline:
        try:
            info = json.loads(spend.modal_output("app", "info", app_id, "--json"), object_pairs_hook=spend.unique_fields)
            if info["app_id"] != app_id or info["description"] != app["name"]:
                raise ValueError("Interrupted Stage 2 app identity mismatch")
            state = info["lifecycle"]["state"]
            if state in ("stopped", "disabled"):
                if not any(not listed or listed == app_id for _, listed in spend.active_apps()):
                    return dict(app_id=app_id, state=state, stop_requested=requested, time=timestamp())
            elif state not in ("ephemeral", "ephemeral (detached)", "initializing...", "stopping..."):
                raise ValueError(f"Unexpected Stage 2 app state: {state}")
            elif time.monotonic() >= stop_at and not requested and state != "stopping...":
                spend.modal_output("app", "stop", app_id, "--yes")
                requested = True
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Waiting for Modal app {app_id}: {exc}", file=sys.stderr, flush=True)
        time.sleep(POLL_SECONDS)
    raise RuntimeError(f"Cannot verify stopped Stage 2 app {app_id}; refusing resubmission")


def next_attempt(step, job, *, reconcile=False):
    from core import protocols as protocol, stage2_protocol as stage
    from core.stage2_collection import archive_interrupted

    for attempt in range(1, MAX_ATTEMPTS + 1):
        path = step / f"host-{attempt}.json"
        stopped = step / f"host-{attempt}-stopped.json"
        if (step / f"host-{attempt}-failed.json").exists():
            raise ValueError("Cannot retry a failed Stage 2 host attempt")
        if not path.exists():
            if stopped.exists() or any(any(step.glob(f"host-{later}*.json"))
                                       for later in range(attempt + 1, MAX_ATTEMPTS + 1)):
                raise ValueError("Missing Stage 2 interruption receipt")
            return attempt
        record = stage.read_sealed(path)
        if (record["request_sha256"] != job["sha256"] or record["attempt"] != attempt
                or record["kind"] != job["kind"]):
            raise ValueError("Stage 2 host attempt identity mismatch")
        if record["status"] == "completed":
            return attempt
        if (record["status"] != "interrupted" or not record.get("error_type") or not record.get("time")
                or not record["apps"] or record["app_id"] != record["apps"][-1]["app_id"]):
            raise ValueError("Unreconciled Stage 2 host attempt")
        if not stopped.exists() and reconcile:
            proof = wait_stopped(record["apps"][-1])
            if record["unresolved"] and attempt < MAX_ATTEMPTS:
                archive_interrupted(Path(job["out"]), job["kind"], attempt, record["unresolved"])
            protocol.write_manifest(stopped, protocol.seal_manifest(interrupted_sha256=record["sha256"], **proof))
        proof = stage.read_sealed(stopped)
        if (proof["interrupted_sha256"] != record["sha256"] or proof["app_id"] != record["app_id"]
                or proof["state"] not in ("stopped", "disabled")):
            raise ValueError("Invalid Stage 2 app stop evidence")
    raise RuntimeError(f"Stage 2 host attempts exhausted for {step.name} after {MAX_ATTEMPTS} interruptions")


def require_completed(step, job):
    attempt = next_attempt(step, job)
    expected = {f"host-{index}.json" for index in range(1, attempt + 1)}
    expected.update(f"host-{index}-stopped.json" for index in range(1, attempt))
    if {path.name for path in step.glob("host-*.json")} != expected:
        raise ValueError(f"Missing or conflicting Stage 2 host evidence for {step.name}")
    return attempt


@contextmanager
def attempt_scope(step, job):
    from core import protocols as protocol, stage2_protocol as stage

    if job["kind"] not in KINDS:
        yield
        return
    attempt = next_attempt(step, job)
    path = step / f"host-{attempt}.json"
    host = dict(attempt=attempt, kind=job["kind"], request_sha256=job["sha256"], apps=[], time=timestamp())
    if path.exists():
        host["status"] = stage.read_sealed(path)["status"]
    token = _current.set(host)
    try:
        yield
    except spend.HostInterrupted:
        protocol.write_manifest(path, protocol.seal_manifest(**host, status="interrupted"))
        raise
    except BaseException:
        # Local refusals leave the same attempt open. Existing submission journals
        # still block any work whose delivery cannot be ruled out.
        if host.get("status") == "failed":
            protocol.write_manifest(step / f"host-{attempt}-failed.json", protocol.seal_manifest(**host))
        raise
    else:
        if not path.exists():
            protocol.write_manifest(path, protocol.seal_manifest(**host, status="completed"))
    finally:
        _current.reset(token)
