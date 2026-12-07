from decimal import Decimal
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
    assert spend.check(7.) == Decimal("6.305")
    actual = "5.80"
    assert spend.check(7.) == Decimal("6.305")
    actual = "6.40"
    assert spend.check(7.) == Decimal("6.40")
    with pytest.raises(RuntimeError, match="timeout"):
        with spend.reserve(7., .5):
            raise RuntimeError("timeout")
    assert spend.check(7.) == Decimal("6.90")
    actual = "0"  # Modal revised usage downwards: keep the higher ledger value
    assert spend.check(7.) == Decimal("6.90")


def test_completed_receipts_expire_and_audit_even_if_admission_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal(5))
    clock = 10000
    monkeypatch.setattr(spend.time, "time", lambda: clock)
    with spend.reserve(10, ".672") as receipt:
        receipt(".06")
    clock += spend.RECEIPT_TTL
    assert spend.check(10) == Decimal("5.075")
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
        assert Decimal(shrink["after"]) == Decimal(".075")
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
    assert [entry["action"] for entry in state["receipt_audit"]] == ["expired", "shrunk", "billed"]


def test_legacy_interrupted_reservations_release_after_grace(tmp_path, monkeypatch):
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
    assert spend.check(12) == Decimal("11.99")
    assert calls == [APPS]
    state = json.loads(path.read_text())
    assert state["pending"] == {}
    assert state["receipt_audit"] == [dict(id=key, action="released_no_app", at=clock,
                                           before=entry["dollars"], after="0") for key, entry in pending.items()]


def test_old_named_reservations_match_app_description(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal(5))
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    original = dict(dollars="1", complete=False, created_at=now - spend.RESERVATION_GRACE - 1,
                    pid=os.getpid())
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
    assert spend.check(10) == 7
    assert set(json.loads(path.read_text())["pending"]) == {"named", "unnamed"}


@pytest.mark.parametrize(("listing", "released"), [
    (None, False), ('[{"state":"running"}]', False), ('[{"state":"running","tasks":"1"}]', True),
])
def test_exited_pid_releases_without_grace_only_with_valid_app_listing(tmp_path, monkeypatch, listing, released):
    path = tmp_path / "ledger.json"
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(path))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal(5))
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)
    path.write_text(json.dumps(dict(pending={"exited": dict(dollars="2", complete=False, created_at=now, pid=12345)})))

    def kill(pid, signal):
        assert (pid, signal) == (12345, 0)
        raise ProcessLookupError

    def list_apps(command, **kwargs):
        assert command == APPS
        if listing is None:
            raise subprocess.TimeoutExpired(command, 25)
        return SimpleNamespace(stdout=listing)

    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(subprocess, "run", list_apps)
    if released:
        assert spend.check(5) == 5
        state = json.loads(path.read_text())
        assert state["pending"] == {}
        assert state["receipt_audit"][0]["action"] == "released_no_app"
    else:
        assert spend.check(10) == 7
        assert "receipt_audit" not in json.loads(path.read_text())


def test_completion_can_record_receipt_after_another_check_releases_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(tmp_path / "ledger.json"))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal(5))
    now = 10000
    monkeypatch.setattr(spend.time, "time", lambda: now)

    def list_apps(command, **kwargs):
        assert command == APPS
        return SimpleNamespace(stdout="[]")

    monkeypatch.setattr(subprocess, "run", list_apps)
    with spend.reserve(10, "3", app_name="microvla-rl") as receipt:
        now += spend.RESERVATION_GRACE + 1
        assert spend.check(10) == 5
        receipt("1")
    assert spend.check(10) == Decimal("6.25")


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


def test_collection_admits_only_one_bounded_wave_before_cap_refusal(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path

    from infra import modal_app
    from core.rollout import Results, make_jobs

    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(tmp_path / "ledger.json"))
    monkeypatch.setattr(spend, "metered_cost", lambda: Decimal("5"))
    monkeypatch.setattr(modal_app, "slim_checkpoint", lambda *_: "checkpoint")
    jobs = make_jobs("libero_spatial", [0], "random:5", 0)
    wave_sizes = []

    def remote_calls(calls, *, order_outputs):
        wave_sizes.append(len(calls))
        assert not order_outputs
        for spec, chunk, *_ in calls:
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
