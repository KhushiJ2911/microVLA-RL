from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from infra import spend
from core.update_audit import stratified_indices


BILLING = ["modal", "billing", "report", "--json", "--resolution", "h"]
APPS = ["modal", "app", "list", "--json"]
APP_ID = "ap-" + "a" * 22


@pytest.fixture(autouse=True)
def reject_real_modal_cli(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.delenv("MICROVLA_SPEND_LEDGER", raising=False)
    run = subprocess.run

    def reject_modal(command, *args, **kwargs):
        assert command[0] != "modal", f"Unexpected Modal CLI call: {command}"
        return run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", reject_modal)


@pytest.fixture
def billing_ledger(monkeypatch):
    path = spend.ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    billing = SimpleNamespace(actual=Decimal(5))
    monkeypatch.setattr(spend, "metered_cost", lambda *, per_app: (billing.actual, {}))
    return path, billing


@pytest.fixture
def single_page(monkeypatch):
    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc).timestamp()
    monkeypatch.setattr(spend.time, "time", lambda: now)


def app_row(description, cost):
    return dict(description=description, cost=cost, object_id=APP_ID, interval_start="2026-12-08T00:00:00")


def test_billing_sums_only_project_apps(monkeypatch, single_page):
    def billing(command, **kwargs):
        assert command == BILLING + ["--start", spend.PROJECT_START.isoformat()]
        return SimpleNamespace(stdout=json.dumps([
            app_row("microvla-train", "11.99"),
            app_row("microvla-eval", "2.50"),
            {"description": "sob-train", "cost": 99},
        ]))

    monkeypatch.setattr(subprocess, "run", billing)
    assert spend.metered_cost() == Decimal("14.49")


def test_stage1_waits_for_active_reservations_then_admits_with_measured_hold(billing_ledger, monkeypatch):
    monkeypatch.setenv("MICROVLA_STAGE1_STEP", "microvla-s1-test")
    with spend.reserve(7, 1.5) as receipt:
        with pytest.raises(spend.SpendBusy):
            spend.check(7, 1)
        with pytest.raises(spend.SpendRefused) as refused:
            spend.check(7, 3)
        assert type(refused.value) is spend.SpendRefused
        receipt.succeeded(.1)
    assert spend.check(7, 1) == Decimal("6.35")


def test_stage2_waits_for_expiring_receipt_with_running_job(billing_ledger, monkeypatch):
    path, _ = billing_ledger
    monkeypatch.setenv("MICROVLA_STAGE2_STEP", "microvla-s2-test")
    now = 3 * spend.HOUR
    monkeypatch.setattr(spend.time, "time", lambda: now)
    with spend.reserve(10, 4) as receipt:
        receipt.succeeded(1)
    with pytest.raises(spend.SpendBusy, match="expire"):
        spend.check(10, 5)
    now += spend.RECEIPT_TTL - 5

    def wait(seconds):
        nonlocal now
        assert seconds == 5 and now == 5 * spend.HOUR - 5
        assert len(json.loads(path.read_bytes())["pending"]) == 2
        now += seconds

    monkeypatch.setattr(spend.time, "sleep", wait)
    with spend.reserve(10, 1):
        with pytest.raises(spend.SpendBusy, match="expire"):
            spend.check(10, 4)
        with pytest.raises(spend.SpendRefused, match="exceeds cap") as refused:
            spend.check(10, 6)
        assert type(refused.value) is spend.SpendRefused
        with spend.reserve(10, 4):
            assert now == 5 * spend.HOUR
            assert spend.check(10) == 10


@pytest.mark.parametrize("during_billing", [False, True])
def test_stage1_checks_failure_before_entering_paid_context(billing_ledger, monkeypatch, tmp_path, during_billing):
    ledger, billing = billing_ledger
    marker = tmp_path / "failure.json"
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(marker))

    def actual(*, per_app):
        assert during_billing
        marker.touch()
        return billing.actual, {}

    if not during_billing:
        marker.touch()
    monkeypatch.setattr(spend, "metered_cost", actual)
    with pytest.raises(spend.SpendRefused, match="blocked by .*failure.json"):
        with spend.reserve(10, 2):
            pytest.fail("The paid context was entered after the failure marker appeared")
    if ledger.exists():
        assert all(entry["complete"] and Decimal(entry["dollars"]) == 0
                   for entry in json.loads(ledger.read_text())["pending"].values())


def test_stage_step_records_the_first_failure_before_outer_cleanup(stage_failure_path):
    with pytest.raises(ValueError, match="first failure"):
        with spend.stage_step("practice"):
            try:
                with spend.stage_step():
                    raise ValueError("first failure")
            finally:
                record = json.loads(stage_failure_path.read_text())
                assert record["step"] == "practice" and record["error"] == "first failure"
                spend.record_failure("later failure", step="another-step")
    assert json.loads(stage_failure_path.read_text()) == record
    with pytest.raises(spend.SpendRefused, match="blocked by .*failure.json"):
        spend.assert_no_failure()


def test_stage1_failure_stops_cap_wait_and_preserves_running_reservation(billing_ledger, monkeypatch, tmp_path):
    path, billing = billing_ledger
    monkeypatch.setenv("MICROVLA_STAGE1_STEP", "microvla-s1-test")
    marker = tmp_path / "failure.json"
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(marker))
    monkeypatch.setattr(spend.time, "sleep", lambda _: marker.touch())
    with spend.reserve(10, 4) as receipt:
        with pytest.raises(spend.SpendRefused, match="blocked by .*failure.json"):
            with spend.reserve(10, 3):
                pytest.fail("A waiting submission started after the failure marker appeared")
        running, = json.loads(path.read_text())["pending"].values()
        assert not running["complete"] and Decimal(running["dollars"]) == 4
        receipt.succeeded(1)
    assert spend.check(10) == billing.actual + 3


def test_billing_requires_json_without_workspace_fallback(monkeypatch, single_page):
    calls = []

    def billing(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(2, command, stderr="Error: No such option: --json")

    monkeypatch.setattr(subprocess, "run", billing)
    with pytest.raises(spend.SpendRefused):
        spend.metered_cost()
    assert calls == [BILLING + ["--start", spend.PROJECT_START.isoformat()]]


@pytest.mark.parametrize("payload", [
    '{"metered_cost":"15.34","billed_cost":"0","metered_cost_breakdown":{"volumes":"15.34"}}',
    '{"metered_cost":"15.34","billed_cost":"0"}',
    '{"metered_cost_breakdown":{"ephemeral_apps":"2.00","sandboxes":"missing"}}',
], ids=("volumes", "total", "partial"))
def test_billing_without_verifiable_compute_refuses(monkeypatch, payload):
    def billing(command, **kwargs):
        assert command[:len(BILLING)] == BILLING
        return SimpleNamespace(stdout=payload)

    monkeypatch.setattr(subprocess, "run", billing)
    with pytest.raises(spend.SpendRefused, match="Cannot verify cumulative Modal project billing"):
        spend.metered_cost()


@pytest.mark.parametrize("object_id", [None, "ap-short"], ids=("missing", "invalid"))
def test_billing_requires_a_valid_project_app_id(monkeypatch, single_page, object_id):
    row = app_row("microvla-tests", "1")
    if object_id is None:
        del row["object_id"]
    else:
        row["object_id"] = object_id
    monkeypatch.setattr(spend, "modal_output", lambda *args: json.dumps([row]))
    with pytest.raises(spend.SpendRefused, match="Cannot verify"):
        spend.metered_cost(per_app=True)


def test_run_persists_id_before_work_even_on_interruption(billing_ledger):
    path, _ = billing_ledger
    app = SimpleNamespace(name="microvla-tests", app_id=None)

    @contextmanager
    def run():
        app.app_id = APP_ID
        try:
            yield
        finally:
            app.app_id = None

    app.run = run
    with pytest.raises(RuntimeError, match="lost worker"):
        with spend.reserve(10, 2, app_name=app.name) as receipt:
            with receipt.run(app):
                entry, = json.loads(path.read_bytes())["pending"].values()
                assert entry["app_id"] == APP_ID and "measured" not in entry
                raise RuntimeError("lost worker")
    entry, = json.loads(path.read_bytes())["pending"].values()
    assert entry["app_id"] == APP_ID and not entry["complete"]
    assert spend.check(10) == 7


@pytest.mark.parametrize("app_id", [None, "ap-invalid"], ids=("missing", "invalid"))
def test_invalid_started_id_refuses_before_work_and_keeps_hold(billing_ledger, app_id):
    path, _ = billing_ledger
    app = SimpleNamespace(app_id=app_id, run=nullcontext)
    with pytest.raises(spend.SpendRefused):
        with spend.reserve(10, 2, app_name="microvla-tests") as receipt, receipt.run(app):
            pytest.fail("submitted without a valid app ID")
    entry, = json.loads(path.read_bytes())["pending"].values()
    assert "app_id" not in entry and not entry["complete"]
    assert spend.check(10) == 7


def test_interrupted_submission_keeps_larger_measurement(billing_ledger):
    with pytest.raises(RuntimeError, match="timeout"):
        with spend.reserve(10, 2) as receipt:
            receipt(3)
            raise RuntimeError("timeout")
    assert spend.check(10) == 8


def test_partial_measurements_without_success_keep_full_hold(billing_ledger):
    path, billing = billing_ledger
    with spend.reserve(10, 4) as receipt:
        for value in ("0.01", "0.50"):
            receipt(value)
            entry, = json.loads(path.read_bytes())["pending"].values()
            assert entry["measured"] == value
            assert spend.check(10) == billing.actual + 4
    entry, = json.loads(path.read_bytes())["pending"].values()
    assert entry["complete"] and "measured" not in entry
    assert spend.check(10) == billing.actual + 4


def test_explicit_success_reduces_hold_only_after_clean_exit(billing_ledger):
    _, billing = billing_ledger
    with spend.reserve(10, 4) as receipt:
        receipt("0.01")
        receipt.succeeded("0.50")
        assert spend.check(10) == billing.actual + 4
    assert spend.check(10) == billing.actual + Decimal("1.50")


def test_later_progress_or_exception_invalidates_success(billing_ledger):
    _, billing = billing_ledger
    with spend.reserve(10, 2) as receipt:
        receipt.succeeded("0.01")
        receipt("0.02")
    with pytest.raises(KeyboardInterrupt):
        with spend.reserve(10, 2) as receipt:
            receipt.succeeded("0.01")
            raise KeyboardInterrupt
    assert spend.check(10) == billing.actual + 4


def fake_modal_worker(remote):
    def app(name):
        return SimpleNamespace(name=name, app_id=APP_ID, run=nullcontext,
                               function=lambda **_: lambda worker: SimpleNamespace(remote=remote))

    return SimpleNamespace(App=app, enable_output=nullcontext)


def assert_full_uncalibrated_hold(monkeypatch, estimate):
    path = spend.ledger_path()
    entry, = json.loads(path.read_bytes())["pending"].values()
    assert entry["complete"] and entry["app_id"] == APP_ID and "measured" not in entry
    # A partial measurement would violate the factor against this app's bill.
    billed = Decimal(5)
    monkeypatch.setattr(spend, "metered_cost", lambda *, per_app: (billed, {APP_ID: billed}))
    assert spend.check(10) == billed + Decimal(str(estimate))
    monkeypatch.setattr(spend.time, "time", lambda: entry["completed_at"] + 3 * spend.HOUR)
    assert spend.check(10) == billed
    assert APP_ID not in json.loads(path.read_bytes()).get("expired_measurements", {})


def test_modal_stage2_failed_fit_keeps_full_hold(tmp_path, billing_ledger, monkeypatch):
    from core import protocols as p, stage2_evidence as gates, stage2_protocol as s
    from infra import modal_stage2 as fit

    config = s.fit_config("ppo", s.PILOT, s.RATES[0], 1)
    inputs = dict(config=config, source_sha256="a" * 64, behavior_sha256=p.V1_SHA256, actor_sha256=p.V1_SHA256,
                  recording=dict(behavior_sha256=p.V1_SHA256, sampler="flow-sde", producer="v1"))
    monkeypatch.setattr(fit, "training_image_for", lambda *_: None)
    monkeypatch.setattr(fit, "worker_sources", dict)
    monkeypatch.setattr(fit, "approved_worker_sources", lambda _: {})
    monkeypatch.setattr(fit, "verify_returned_journal", lambda started, metrics: None)

    def reject(*args, **kwargs):
        raise gates.GateError("fit gate rejected")

    monkeypatch.setattr(gates, "admitted_round", reject)
    for failure, checkpoint in (("worker exception", None), ("fit gate rejected", b"candidate")):
        metrics = dict(gpu_seconds=1., worker_entries=1, worker_sources={},
                       worker_source_sha256=inputs["source_sha256"])
        if checkpoint is None:
            metrics.update(error=failure, error_type="RuntimeError")
        out = tmp_path / failure
        with monkeypatch.context() as patch:
            patch.setenv("XDG_STATE_HOME", str(tmp_path / (failure + "-state")))
            patch.setattr(fit, "modal", fake_modal_worker(lambda *_: (metrics, checkpoint)))
            result = fit.fit(out, inputs, {}, parent=None, spend_cap=10, source_files={})
            assert result["status"] == "failed" and result["failure"] == failure
            assert s.read_sealed(out / "training.json") == result and not (out / "latest.pt").exists()
            assert_full_uncalibrated_hold(patch, fit.MAX_ENTRIES * config["round_seconds"] * fit.RATE * spend.MARGIN)


def test_modal_tests_interrupted_pytest_keeps_full_hold(tmp_path, billing_ledger, monkeypatch):
    from infra import modal_tests

    args = SimpleNamespace(stage1_report=None, stage2_report=None, spend_cap=10)
    monkeypatch.setattr(modal_tests, "image_for_tests", lambda _: (None, {}))
    monkeypatch.setattr(modal_tests, "source_tree_hash", lambda _: "source")
    rate = modal_tests.CONFIG.hourly_cost / 3600
    for returncode, expected in ((2, 2), (-2, 130), (-9, 137), (3, 3), (0, 0), (1, 1)):
        with monkeypatch.context() as patch:
            patch.setenv("XDG_STATE_HOME", str(tmp_path / str(returncode)))
            patch.setattr(modal_tests.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=returncode))
            patch.setattr(modal_tests, "modal", fake_modal_worker(
                lambda options: modal_tests.run_pytest(options, root=tmp_path)))
            assert modal_tests._submit_tests(args, ["-q"]) == expected
            if expected in (0, 1):
                entry, = json.loads(spend.ledger_path().read_bytes())["pending"].values()
                assert entry["complete"] and "measured" in entry
            else:
                assert_full_uncalibrated_hold(patch, modal_tests.TIMEOUT * rate * spend.MARGIN)


def test_completed_hold_floor_factor_and_ceiling():
    for reserved, measured, expected in (
        ("4", "0", "0.25"), ("4", "0.01", "0.26"), ("4", "0.125", "0.375"),
        ("4", "1", "3"), ("4", "2", "4"), ("0.10", "0.01", "0.10"),
    ):
        assert spend.completed_hold(dict(dollars=reserved, measured=measured)) == Decimal(expected)
    assert spend.completed_hold(dict(dollars="4")) == 4


def test_invalid_wave_update_keeps_the_full_reservation(billing_ledger):
    path, billing = billing_ledger
    with pytest.raises(spend.SpendRefused, match="cumulative"):
        with spend.reserve(10, 4) as receipt:
            receipt("0.20")
            for bad in ("-0.01", "NaN", "Infinity"):
                with pytest.raises(ValueError):
                    receipt(bad)
            receipt("0.10")
    entry, = json.loads(path.read_bytes())["pending"].values()
    assert not entry["complete"] and entry["measured"] == "0.20"
    assert spend.check(10) == billing.actual + 4


def test_completion_without_receipt_keeps_estimate_until_expiry(billing_ledger, monkeypatch):
    path, billing = billing_ledger
    now = 3 * spend.HOUR
    monkeypatch.setattr(spend.time, "time", lambda: now)
    with spend.reserve(10, 3):
        billing.actual = Decimal(6)
        assert spend.check(10) == 9
    now += spend.RECEIPT_TTL - 1
    assert spend.check(10) == 9
    now += 1
    assert spend.check(10) == billing.actual
    event, = json.loads(path.read_text())["receipt_audit"]
    assert event["action"] == "expired"
    assert Decimal(event["before"]) == 3


@pytest.mark.parametrize("early_billing", [0, 3])
def test_measured_cost_above_estimate_is_audited_as_increased(billing_ledger, early_billing):
    path, billing = billing_ledger
    measured = Decimal("3.5")
    with spend.reserve(10, 2) as receipt:
        billing.actual += early_billing
        assert spend.check(10) == billing.actual + 2
        receipt(measured)
    assert spend.check(20) == billing.actual + measured
    state = json.loads(path.read_text())
    entry, = state["pending"].values()
    assert Decimal(entry["dollars"]) == measured
    event, = state["receipt_audit"]
    assert event["action"] == "increased"
    assert Decimal(event["before"]) == 2
    assert Decimal(event["after"]) == measured


def test_overlapping_jobs_expire_independently_across_hour_boundary(billing_ledger, monkeypatch):
    _, billing = billing_ledger
    now = 3 * spend.HOUR - 1
    monkeypatch.setattr(spend.time, "time", lambda: now)
    with spend.reserve(30, 3) as older:
        with spend.reserve(30, 4) as newer:
            billing.actual += 5
            assert spend.check(30, 2) == 19
            newer.succeeded(1)
        now += 2
        assert spend.check(30) == 16
        older.succeeded(6)
    billing.actual += 4
    assert spend.check(30) == 23
    now = 5 * spend.HOUR
    assert spend.check(30) == 20
    now += spend.HOUR
    assert spend.check(30) == 14


def test_overlap_retains_live_reservations_even_without_a_listed_app(billing_ledger, monkeypatch):
    from contextlib import ExitStack

    path, billing = billing_ledger
    baseline, now = billing.actual, 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    monkeypatch.setattr(spend, "active_apps", lambda: pytest.fail("Live clients must retain their reservations"))
    with ExitStack() as older, ExitStack() as newer:
        a = older.enter_context(spend.reserve(20, 5, app_name="older"))
        b = newer.enter_context(spend.reserve(20, 5, app_name="later"))
        now += spend.RESERVATION_GRACE + 1
        billing.actual = baseline + 3
        assert spend.check(20) == billing.actual + 10
        state = json.loads(path.read_text())
        assert len(state["pending"]) == 2
        a.succeeded(1)
        older.close()
        billing.actual = baseline + 5
        assert spend.check(20) == billing.actual + 8
        b.succeeded(5)
    assert spend.check(20) == billing.actual + 8
    billing.actual = baseline + 8
    with pytest.raises(spend.SpendRefused):
        spend.check(20)


def test_completed_receipts_expire_and_audit_even_if_admission_is_refused(billing_ledger, monkeypatch):
    path, _ = billing_ledger
    clock = 3 * spend.HOUR - 1
    monkeypatch.setattr(spend.time, "time", lambda: clock)
    with spend.reserve(10, ".672") as receipt:
        receipt.succeeded(".06")
    clock += spend.RECEIPT_TTL
    assert spend.check(10) == Decimal("5.31")
    with spend.reserve(10, ".4", app_name="microvla-rl"):
        clock += 1
        with pytest.raises(spend.SpendRefused, match="exceeds cap"):
            spend.check(5)
        state = json.loads(path.read_text())
        assert list(state["pending"].values()) == [dict(dollars="0.4", complete=False, created_at=clock - 1,
                                                       pid=os.getpid(), app_name="microvla-rl")]
        expiry, = state["receipt_audit"]
        assert expiry["action"] == "expired" and Decimal(expiry["before"]) == Decimal(".31")
        assert expiry["after"] == "0"


def test_old_named_reservations_match_app_description(billing_ledger, monkeypatch):
    path, _ = billing_ledger
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    monkeypatch.setattr(spend, "pid_exited", lambda _: True)
    original = dict(dollars="1", complete=False, created_at=now - spend.RESERVATION_GRACE - 1, pid=12345)
    pending = {"named": dict(original, app_name="microvla-rl"),
               "other": dict(original, app_name="microvla-sft"),
               "unnamed": original}
    path.write_text(json.dumps(dict(pending=pending, billed_high_water="5")))

    def list_apps(command, **kwargs):
        assert command == APPS
        return SimpleNamespace(stdout=json.dumps([
            dict(state="ephemeral (detached)", description="microvla-rl", tasks="0"),
            dict(state="running", description="another-project", tasks="3"),
            dict(state="stopped", description="microvla-sft", tasks="0"),
        ]))

    monkeypatch.setattr(subprocess, "run", list_apps)
    assert spend.check(10) == 8
    state = json.loads(path.read_text())
    assert {key for key, entry in state["pending"].items() if not entry["complete"]} == {"named", "unnamed"}
    assert [event["id"] for event in state["receipt_audit"]] == ["other"]


@pytest.mark.parametrize(("listing", "reconciled"), [
    (None, False), ('[{"state":"running"}]', False),
    ('[{"state":"stopping","description":"fit","tasks":"0"}]', False),
    ('[{"state":"ephemeral","description":"fit","tasks":"1"}]', False), ("[]", True),
], ids=("missing", "running", "stopping", "active", "absent"))
def test_exited_pid_holds_estimate_until_app_is_absent(billing_ledger, monkeypatch, listing, reconciled):
    path, billing = billing_ledger
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    exited = dict(dollars="2", complete=False, created_at=now, pid=12345, app_name="fit")
    path.write_text(json.dumps(dict(pending={"exited": exited}, billed_high_water="5")))
    calls = []

    def kill(pid, signal):
        assert (pid, signal) == (12345, 0)
        raise ProcessLookupError

    def list_apps(command, **kwargs):
        assert command == APPS
        calls.append(command)
        if listing is None:
            raise subprocess.TimeoutExpired(command, 25)
        return SimpleNamespace(stdout=listing)

    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(subprocess, "run", list_apps)
    assert spend.check(10) == 7 and not calls
    now += spend.RESERVATION_GRACE + 1
    assert spend.check(10) == 7 and calls == [APPS]
    state = json.loads(path.read_text())
    assert state["pending"]["exited"]["complete"] == reconciled
    if reconciled:
        assert state["receipt_audit"][0]["action"] == "reconciled_no_app"
        billing.actual = Decimal(7)
        assert spend.check(10) == 9
        now += 3 * spend.HOUR
        assert spend.check(10) == 7
        assert json.loads(path.read_text())["pending"] == {}


@pytest.mark.parametrize("identity", [
    {"App ID": "invalid"}, {"App ID": "ap-fit"}, {"id": "ap-" + "a" * 21 + "_"},
    {"App ID": "", "id": "ap-" + "b" * 22}, {"App ID": None},
])
def test_malformed_listed_id_keeps_dead_pid_reservation(billing_ledger, monkeypatch, identity):
    path, _ = billing_ledger
    monkeypatch.setattr(spend.time, "time", lambda: 3 * spend.HOUR)
    monkeypatch.setattr(spend, "pid_exited", lambda _: True)
    entry = dict(dollars="2", complete=False, created_at=1, pid=12345,
                 app_name="microvla-fit", app_id="ap-" + "a" * 22)
    path.write_text(json.dumps(dict(pending={"lost": entry})))
    app = {**identity, "Description": entry["app_name"]}
    monkeypatch.setattr(spend, "modal_output", lambda *args: json.dumps([app]))

    for status, tasks in (("running", "1"), ("stopped", "0")):
        app.update(State=status, Tasks=tasks)
        assert spend.check(10) == 7
        state = json.loads(path.read_text())
        assert state["pending"]["lost"] == entry
        assert "receipt_audit" not in state


@pytest.mark.parametrize("by_id", [False, True], ids=("name", "app-id"))
def test_dead_pid_settles_in_full_from_observed_stop(billing_ledger, monkeypatch, by_id):
    path, billing = billing_ledger
    now = 3 * spend.HOUR
    monkeypatch.setattr(spend.time, "time", lambda: now)
    monkeypatch.setattr(spend, "pid_exited", lambda pid: pid == 12345)
    entry = dict(dollars="2", complete=False, created_at=1, pid=12345, app_name="microvla-fit")
    app = {"App ID": "ap-" + "Ab3x" + "0" * 18, "Description": "microvla-fit", "State": "running", "Tasks": "1"}
    other = {"App ID": "ap-" + "b" * 22, "Description": "other", "State": "running", "Tasks": "1"}
    if by_id:
        entry["app_id"] = app["App ID"]
        app["Description"] = "renamed"
        other["Description"] = "microvla-fit"
    path.write_text(json.dumps(dict(pending={"lost": entry})))
    monkeypatch.setattr(spend, "modal_output", lambda *args: json.dumps([app, other]))

    assert spend.check(10) == 7
    assert json.loads(path.read_text())["pending"]["lost"] == entry
    now += 3 * spend.HOUR
    app["State"] = "stopped"
    for tasks in ("1", "unknown", None):
        app["Tasks"] = tasks
        assert spend.check(10) == 7
        assert json.loads(path.read_text())["pending"]["lost"] == entry

    app["Tasks"] = "0"
    billing.actual = Decimal(6)
    assert spend.check(10) == 8
    state = json.loads(path.read_text())
    assert state["pending"]["lost"] == dict(entry, complete=True, completed_at=now)
    event, = state["receipt_audit"]
    assert event["before"] == event["after"] == "2"
    now += 2 * spend.HOUR - 1
    assert spend.check(10) == 8
    now += 1
    assert spend.check(10) == 6
    assert json.loads(path.read_text())["pending"] == {}


def test_unknown_pid_cannot_establish_client_exit(billing_ledger, monkeypatch):
    path, _ = billing_ledger
    entry = dict(dollars="2", complete=False, created_at=1, app_name="microvla-fit")
    path.write_text(json.dumps(dict(pending={"lost": entry})))
    monkeypatch.setattr(spend.time, "time", lambda: 4 * spend.HOUR)
    monkeypatch.setattr(spend, "active_apps", lambda: [])
    assert spend.check(10) == 7
    assert json.loads(path.read_text())["pending"]["lost"] == entry


def test_interrupted_job_expiry_starts_after_absence_is_observed(billing_ledger, monkeypatch):
    path, _ = billing_ledger
    now = 3 * spend.HOUR - 1
    monkeypatch.setattr(spend.time, "time", lambda: now)
    monkeypatch.setattr(spend, "pid_exited", lambda pid: True)
    with pytest.raises(RuntimeError, match="lost client"):
        with spend.reserve(10, 2, app_name="microvla-fit") as receipt:
            receipt("0.05")
            raise RuntimeError("lost client")
    now = 4 * spend.HOUR - 1

    def listing():
        nonlocal now
        now += 2
        return []

    monkeypatch.setattr(spend, "active_apps", listing)
    assert spend.check(10) == 7
    entry, = json.loads(path.read_bytes())["pending"].values()
    assert "measured" not in entry
    assert entry["completed_at"] == 4 * spend.HOUR + 1
    now = 6 * spend.HOUR
    assert spend.check(10) == 7
    now += spend.HOUR
    assert spend.check(10) == 5


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("modal", 25), ValueError("bad JSON")],
                         ids=("timeout", "invalid"))
def test_billing_unavailable_refuses(monkeypatch, failure):
    def billing(*_, **__):
        raise failure

    monkeypatch.setattr(subprocess, "run", billing)
    with pytest.raises(spend.SpendRefused, match="Cannot verify"):
        spend.check(25.5)
    assert json.loads(spend.ledger_path().read_bytes()) == {"pending": {}, "billed_high_water": "0"}


def test_fixed_stratified_audit_covers_rare_strata_and_has_no_duplicates():
    labels = [(task, time) for task in range(10) for time in range(9) for _ in range(120 if task == 0 else 6)]
    first = stratified_indices(labels, 3)
    assert len(first) == len(set(first.tolist())) == 512
    assert len({labels[i] for i in first}) == 90
    assert (first == stratified_indices(labels, 3)).all()
    assert (first != stratified_indices(labels, 4)).any()
    with pytest.raises(ValueError, match="512 distinct"):
        stratified_indices(labels[:511], 3)


def fake_slim_checkpoint(source, target):
    target.write_bytes(b"mounted checkpoint")
    return "checkpoint"


def test_collection_admits_only_one_bounded_wave_before_cap_refusal(tmp_path, monkeypatch):
    from pathlib import Path

    from infra import modal_app
    from core.rollout import Results, make_jobs

    monkeypatch.setattr(spend, "metered_cost", lambda *, per_app: (Decimal("5"), {}))
    monkeypatch.setattr(modal_app, "slim_checkpoint", fake_slim_checkpoint)
    jobs = make_jobs("libero_spatial", [0], "random:5", 0)
    wave_sizes = []

    def remote_calls(calls, *, order_outputs):
        wave_sizes.append(len(calls))
        assert not order_outputs
        for spec, chunk, _, _, _, original, mounted in calls:
            assert original == "checkpoint" and mounted == sha256(b"mounted checkpoint").hexdigest()
            yield [(dict(job, policy_spec=spec, checkpoint_sha256="checkpoint", success=True), None, None)
                   for job in chunk], 90, {}

    monkeypatch.setattr(modal_app, "rollout_function", lambda *_, **__: SimpleNamespace(starmap=remote_calls))
    monkeypatch.setattr(modal_app, "modal", SimpleNamespace(
        App=lambda name: SimpleNamespace(name=name, run=nullcontext, app_id=APP_ID)))
    with Results(Path(tmp_path) / "collection") as results:
        cap = 5 + modal_app.rollout_reservation(modal_app.RolloutConfig(), 2) + .001
        with pytest.raises(spend.SpendRefused, match="exceeds cap"):
            modal_app.collect_modal(results, "tiny:mock", jobs, shard_size=1, max_containers=2, spend_cap=cap, quiet=True)
        assert len(results.rows) == 2
    assert wave_sizes == [2]


def test_benchmark_requires_every_episode_before_success(tmp_path, monkeypatch, fake_receipt):
    from core import bench_rollout as bench
    from core.rollout import make_jobs

    jobs = make_jobs("libero_spatial", [0], "random:2", 0)
    # The shard count is correct but the worker returned only one of its two jobs.
    remote = SimpleNamespace(starmap=lambda *a, **kw: [([(jobs[0], None, None)], 1., {})])
    monkeypatch.setattr(bench, "modal", fake_modal_worker(None))
    monkeypatch.setattr(bench, "rollout_function", lambda *a, **kw: remote)
    monkeypatch.setattr(bench, "reserve", lambda *a, **kw: nullcontext(fake_receipt))
    with pytest.raises(RuntimeError, match="incomplete benchmark wave"):
        bench.run_arm(bench.RolloutConfig(), "tiny:mock", tmp_path / "checkpoint.pt", jobs, 2, 1)
    fake_receipt.succeeded.assert_not_called()


@pytest.mark.parametrize("benchmark", [False, True])
def test_rollouts_block_wave_when_stop_marker_appears_during_setup(tmp_path, monkeypatch, billing_ledger, benchmark):
    from core import bench_rollout
    from core.rollout import Results, make_jobs
    from infra import modal_app

    marker = tmp_path / "failure.json"
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(marker))
    submissions = []

    @contextmanager
    def cold_setup():
        assert not marker.exists()
        marker.touch()
        yield

    def starmap(calls, **_):
        submissions.extend(calls)
        return ()

    modal = SimpleNamespace(App=lambda name: SimpleNamespace(name=name, run=cold_setup, app_id=APP_ID),
                            enable_output=nullcontext)
    monkeypatch.setattr(modal_app, "modal", modal)
    monkeypatch.setattr(bench_rollout, "modal", modal)
    for module in (modal_app, bench_rollout):
        monkeypatch.setattr(module, "rollout_function", lambda *_, **__: SimpleNamespace(starmap=starmap))
    monkeypatch.setattr(modal_app, "slim_checkpoint", fake_slim_checkpoint)
    jobs = make_jobs("libero_spatial", [0], "random:2", 0)
    spec = "tiny:mock"
    with pytest.raises(spend.SpendRefused, match="blocked by .*failure.json"):
        if benchmark:
            bench_rollout.run_arm(modal_app.RolloutConfig(), spec, tmp_path / "checkpoint.pt", jobs, 1, 2)
        else:
            with Results(tmp_path / "collection") as results:
                modal_app.collect_modal(results, spec, jobs, shard_size=1, max_containers=2, quiet=True)
    assert not submissions
