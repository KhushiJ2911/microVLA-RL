from contextlib import contextmanager, nullcontext
from decimal import Decimal
from hashlib import sha256
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from infra import spend
from core.update_audit import stratified_indices


BILLING = ["modal", "billing", "summary", "--json"]
APPS = ["modal", "app", "list", "--json"]


@pytest.fixture(autouse=True)
def reject_real_modal_cli(monkeypatch):
    run = subprocess.run

    def reject_modal(command, *args, **kwargs):
        assert command[0] != "modal", f"Unexpected Modal CLI call: {command}"
        return run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", reject_modal)


@pytest.fixture
def billing_ledger(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    billing = SimpleNamespace(actual=Decimal(5))
    monkeypatch.setattr(spend, "metered_cost", lambda: billing.actual)
    return path, billing


def test_billing_sums_compute_breakdown_before_credits(monkeypatch):
    def billing(command, **kwargs):
        assert command == BILLING
        return SimpleNamespace(stdout=json.dumps({"metered_cost": "28.98", "billed_cost": "0",
                                               "adjustments": {"credits": "-28.98"},
                                               "metered_cost_breakdown": {
                                                   "ephemeral_apps": "11.99", "deployed_apps": "1.50",
                                                   "Sandboxes": "0.25", "GPU H100": .6, "CPU": .15,
                                                   "Volumes": "10.00", "Network Egress": "1.00",
                                                   "Sandbox Storage": "3.49"}}))

    monkeypatch.setattr(subprocess, "run", billing)
    assert spend.metered_cost() == Decimal("14.49")


def test_stage1_waits_only_when_active_reservations_use_the_available_cap(billing_ledger, monkeypatch):
    monkeypatch.setenv("MICROVLA_STAGE1_STEP", "microvla-s1-test")
    with spend.reserve(7, 1.5) as receipt:
        with pytest.raises(spend.SpendBusy):
            spend.check(7, 1)
        with pytest.raises(spend.SpendRefused) as refused:
            spend.check(7, 3)
        assert type(refused.value) is spend.SpendRefused
        receipt(.1)
    assert spend.check(7, 1) == Decimal("6.1")


@pytest.mark.parametrize("during_billing", [False, True])
def test_stage1_checks_failure_before_entering_paid_context(billing_ledger, monkeypatch, tmp_path, during_billing):
    ledger, billing = billing_ledger
    marker = tmp_path / "failure.json"
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(marker))

    def actual():
        assert during_billing
        marker.touch()
        return billing.actual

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
        receipt(1)
    assert spend.check(10) == billing.actual + 1


def test_billing_falls_back_to_text_without_json_flag(monkeypatch):
    calls = []

    def billing(command, **kwargs):
        calls.append(command)
        if command == BILLING:
            raise subprocess.CalledProcessError(2, command, stderr="Error: No such option: --json")
        return SimpleNamespace(stdout="""
             Metered Cost:                1,250.00
          │  \x1b[2mEphemeral Apps:\x1b[0m       $1,200.00 │
          │  Deployed Apps:                  12.50 │
             Sandboxes:                       1.00
             NVIDIA A100:                     0.25
             Volumes:                        36.00
             Network Egress:                  0.25
             Credits:                    -1,213.75
             Free Storage:                  -36.00
             Network Egress Allowance:       -0.25
             Billed Cost:                    $0.00
        """)

    monkeypatch.setattr(subprocess, "run", billing)
    assert spend.metered_cost() == Decimal("1213.75")
    assert calls == [BILLING, BILLING[:-1]]


@pytest.mark.parametrize("payload", [
    '{"metered_cost":"15.34","billed_cost":"0","metered_cost_breakdown":{"volumes":"15.34"}}',
    '{"metered_cost":"15.34","billed_cost":"0"}',
    '{"metered_cost_breakdown":{"ephemeral_apps":"2.00","sandboxes":"missing"}}',
])
def test_billing_without_verifiable_compute_refuses(monkeypatch, payload):
    def billing(command, **kwargs):
        assert command == BILLING
        return SimpleNamespace(stdout=payload)

    monkeypatch.setattr(subprocess, "run", billing)
    with pytest.raises(spend.SpendRefused, match="Cannot verify cumulative Modal compute billing"):
        spend.metered_cost()


def test_legacy_metered_total_is_preserved_and_compute_is_monotone(tmp_path, monkeypatch, capsys):
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"metered": "15.34", "pending": {}}))
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    compute = "11.99"

    def billing(command, **kwargs):
        assert command == BILLING
        return SimpleNamespace(stdout=json.dumps({"metered_cost_breakdown": {"ephemeral_apps": compute}}))

    monkeypatch.setattr(subprocess, "run", billing)
    assert spend.check(12) == Decimal("11.99")
    assert capsys.readouterr().err == ""
    compute = "11.00"
    assert spend.check(12) == Decimal("11.99")
    assert "keeping the ledger value" in capsys.readouterr().err
    assert json.loads(path.read_text()) == {"metered": "15.34", "compute": "11.99", "pending": {}}


def test_billing_admission_reserves_inflight_and_unbilled_receipts(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(tmp_path / "ledger.json"))
    actual = "5.43"

    def billing(command, **kwargs):
        assert command == BILLING
        return SimpleNamespace(stdout=json.dumps(dict(metered_cost_breakdown=dict(ephemeral_apps=actual))))

    monkeypatch.setattr(subprocess, "run", billing)
    with spend.reserve(7., 1.5) as receipt:
        with pytest.raises(spend.SpendRefused, match="exceeds cap"):
            spend.check(7., .08)
        receipt(.7)
    assert spend.check(7.) == Decimal("6.13")
    actual = "5.80"
    assert spend.check(7.) == Decimal("6.13")
    actual = "6.40"
    assert spend.check(7.) == Decimal("6.40")
    with pytest.raises(RuntimeError, match="timeout"):
        with spend.reserve(7., .5):
            raise RuntimeError("timeout")
    assert spend.check(7.) == Decimal("6.90")
    actual = "0"  # Modal revised usage downwards: keep the higher ledger value
    assert spend.check(7.) == Decimal("6.90")


def test_billing_before_completion_is_credited_once(billing_ledger):
    path, billing = billing_ledger
    with spend.reserve(20, 8) as receipt:
        billing.actual = Decimal(8)
        assert spend.check(20) == billing.actual + 5
        billing.actual = Decimal(11)
        assert spend.check(20) == billing.actual + 2
        assert spend.check(20) == billing.actual + 2
        state = json.loads(path.read_text())
        assert Decimal(state["inflight"]["billed"]) == 6
        receipt(6)
    assert spend.check(20) == billing.actual


def test_completion_without_receipt_keeps_unbilled_estimate_until_expiry(billing_ledger, monkeypatch):
    path, billing = billing_ledger
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    # A successful exit without a measurement carries the unbilled estimate as a receipt.
    with spend.reserve(10, 3):
        billing.actual = Decimal(6)
        assert spend.check(10) == 8
    now += spend.RECEIPT_TTL
    assert spend.check(10) == 8
    now += 1
    assert spend.check(10) == billing.actual
    event, = json.loads(path.read_text())["receipt_audit"]
    assert event["action"] == "expired"
    assert Decimal(event["before"]) == 2


@pytest.mark.parametrize("early_billing", [0, 3])
def test_measured_cost_above_estimate_is_audited_as_increased(billing_ledger, early_billing):
    path, billing = billing_ledger
    measured = Decimal("3.5")
    with spend.reserve(10, 2) as receipt:
        billing.actual += early_billing
        assert spend.check(10) == max(7, billing.actual)
        receipt(measured)
    assert spend.check(10) == Decimal("8.5")
    state = json.loads(path.read_text())
    entry, = state["pending"].values()
    assert Decimal(entry["dollars"]) == measured - early_billing
    event, = state["receipt_audit"]
    assert event["action"] == "increased"
    assert Decimal(event["before"]) == 2
    assert Decimal(event["after"]) == measured


def test_billing_credits_prior_receipts_then_the_overlap_group(billing_ledger, monkeypatch):
    path, billing = billing_ledger
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    with spend.reserve(20, 1) as receipt:
        receipt(1)
    with spend.reserve(20, 3) as older_receipt:
        now += 1
        with spend.reserve(20, 4) as newer_receipt:
            billing.actual = Decimal(11)
            assert spend.check(20) == billing.actual + 2
            state = json.loads(path.read_text())
            assert Decimal(state["inflight"]["billed"]) == 5
            assert [Decimal(entry["dollars"]) for entry in state["pending"].values()] == [3, 4]
            newer_receipt(3)
        assert spend.check(20) == billing.actual + 1
        older_receipt(3)
    assert spend.check(20) == billing.actual + 1
    billing.actual = Decimal(15)
    assert spend.check(20) == billing.actual


def test_overlap_carries_billing_for_newer_job_across_older_receipt_shrink(billing_ledger):
    from contextlib import ExitStack

    _, billing = billing_ledger
    baseline = billing.actual

    def assert_projection(expected):
        projected = spend.check(20)
        assert projected == expected
        assert projected >= billing.actual

    with ExitStack() as older, ExitStack() as newer:
        a = older.enter_context(spend.reserve(20, 5))
        b = newer.enter_context(spend.reserve(20, 5))
        billing.actual = baseline + 5  # B bills in full before A posts its smaller receipt.
        assert_projection(baseline + 10)
        a(1)
        older.close()
        assert_projection(baseline + 6)
        b(5)
    assert_projection(baseline + 6)
    billing.actual = baseline + 6
    assert_projection(baseline + 6)
    billing.actual = baseline + 7
    assert_projection(baseline + 7)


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
        assert spend.check(20) == baseline + 10 >= billing.actual
        state = json.loads(path.read_text())
        assert len(state["pending"]) == 2
        a(1)
        older.close()
        billing.actual = baseline + 5
        assert spend.check(20) == baseline + 6
        b(5)
    assert spend.check(20) == baseline + 6 >= billing.actual
    billing.actual = baseline + 6
    assert spend.check(20) == billing.actual


def test_completed_receipts_expire_and_audit_even_if_admission_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal(5))
    clock = 10000
    monkeypatch.setattr(spend.time, "time", lambda: clock)
    with spend.reserve(10, ".672") as receipt:
        receipt(".06")
    clock += spend.RECEIPT_TTL
    assert spend.check(10) == Decimal("5.06")
    with spend.reserve(10, ".4", app_name="microvla-rl"):
        clock += 1
        with pytest.raises(spend.SpendRefused, match="exceeds cap"):
            spend.check(5)
        state = json.loads(path.read_text())
        assert list(state["pending"].values()) == [dict(dollars="0.4", complete=False, created_at=clock - 1,
                                                       pid=os.getpid(), app_name="microvla-rl")]
        shrink, expiry = state["receipt_audit"]
        assert shrink["action"] == "shrunk" and expiry["action"] == "expired"
        assert shrink["id"] == expiry["id"]
        assert Decimal(shrink["after"]) == Decimal(".06")
        assert expiry["after"] == "0"


def test_legacy_receipts_age_from_last_write_and_negative_cost_clamps(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal(5))
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: SimpleNamespace(
        stdout='[{"state":"ephemeral","tasks":"1"}]'))
    clock = 20000
    monkeypatch.setattr(spend.time, "time", lambda: clock)
    path.write_text(json.dumps({"metered": "5", "pending": {
        "old": {"dollars": "2", "complete": True}, "active": {"dollars": "1", "complete": False}}}))
    os.utime(path, (clock - 1, clock - 1))
    assert spend.check(10) == 8
    assert json.loads(path.read_text())["pending"]["old"]["completed_at"] == clock - 1
    clock += spend.RECEIPT_TTL
    assert spend.check(10) == 6
    with spend.reserve(10, .4) as receipt:
        receipt(-.01)
    assert spend.check(10) == 6
    state = json.loads(path.read_text())
    assert list(state["pending"]) == ["active"]
    assert [entry["action"] for entry in state["receipt_audit"]] == ["expired", "shrunk"]


def test_legacy_interrupted_reservations_reconcile_after_grace(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    pending = {str(i): dict(dollars=amount, complete=False)
               for i, amount in enumerate(["4.91", "1.45", "0.13", "0.35"])}
    path.write_text(json.dumps(dict(metered="15.34", pending=pending)))
    os.utime(path, (10000, 10000))
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal("11.99"))
    clock = 10000 + spend.RESERVATION_GRACE
    monkeypatch.setattr(spend.time, "time", lambda: clock)
    calls = []

    def list_apps(command, **kwargs):
        assert command == APPS
        calls.append(command)
        return SimpleNamespace(stdout='[{"state":"stopped","tasks":"4"},{"state":"running","tasks":"0"}]')

    monkeypatch.setattr(subprocess, "run", list_apps)
    assert spend.check(25) == Decimal("18.83")
    assert calls == []
    clock += 1
    assert spend.check(25) == Decimal("18.83")
    assert calls == [APPS]
    state = json.loads(path.read_text())
    receipt, = state["pending"].values()
    assert receipt["complete"] and Decimal(receipt["dollars"]) == Decimal("6.84")
    assert state["receipt_audit"] == [dict(id=key, action="reconciled_no_app", at=clock,
                                           before=entry["dollars"], after=entry["dollars"])
                                      for key, entry in pending.items()]


def test_old_named_reservations_match_app_description(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal(5))
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    monkeypatch.setattr(spend, "pid_exited", lambda _: True)
    original = dict(dollars="1", complete=False, created_at=now - spend.RESERVATION_GRACE - 1, pid=12345)
    path.write_text(json.dumps(dict(pending={"named": dict(original, app_name="microvla-rl"),
                                             "other": dict(original, app_name="microvla-sft"),
                                             "unnamed": original})))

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
])
def test_exited_pid_holds_estimate_until_app_is_absent(billing_ledger, monkeypatch, listing, reconciled):
    path, billing = billing_ledger
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    path.write_text(json.dumps(dict(pending={"exited": dict(dollars="2", complete=False, created_at=now,
                                                            pid=12345, app_name="fit")})))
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
        assert spend.check(10) == 7
        assert json.loads(path.read_text())["pending"] == {}


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("modal", 25), ValueError("bad JSON")])
def test_billing_unavailable_refuses(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(tmp_path / "ledger.json"))

    def billing(*_, **__):
        raise failure

    monkeypatch.setattr(subprocess, "run", billing)
    with pytest.raises(spend.SpendRefused, match="Cannot verify"):
        spend.check(25.5)
    assert not (tmp_path / "ledger.json").exists()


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

    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(tmp_path / "ledger.json"))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal("5"))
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
    monkeypatch.setattr(modal_app, "modal",
                        SimpleNamespace(App=lambda name: SimpleNamespace(name=name, run=nullcontext)))
    with Results(Path(tmp_path) / "collection") as results:
        cap = 5 + modal_app.rollout_reservation(modal_app.RolloutConfig(), 2) + .001
        with pytest.raises(spend.SpendRefused, match="exceeds cap"):
            modal_app.collect_modal(results, "tiny:mock", jobs, shard_size=1, max_containers=2, spend_cap=cap, quiet=True)
        assert len(results.rows) == 2
    assert wave_sizes == [2]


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

    modal = SimpleNamespace(App=lambda name: SimpleNamespace(name=name, run=cold_setup),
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
