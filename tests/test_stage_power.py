from importlib import import_module
from contextlib import contextmanager, nullcontext
import json
from math import isfinite
from types import SimpleNamespace

import pytest
from scipy.stats import nct, t


power = import_module("experiments.05_comparison.power")


def test_a7_power_uses_df_four_400_starts_and_three_holm_tests():
    result = power.report()
    assert (result["seeds"], result["df"], result["starts"]) == (5, 4, 400)
    assert {row["sd_pp"] for row in result["power"]} == {2, 3, 4, 5}
    assert {row["shared_fraction"] for row in result["power"]} == {0., .5, 1.}
    assert {(row["family"], row["alpha"]) for row in result["power"]} == {("main", .05 / 3)}
    for row in result["power"]:
        sd, alpha, shared = row["sd_pp"], row["alpha"], row["shared_fraction"]
        assert power.detection_power(row["mde_80_pp"], sd, alpha, shared) == pytest.approx(.8)
        if not shared:
            cutoff = t.isf(alpha / 2, 4)
            assert row["power_at_4pp"] == pytest.approx(nct.sf(cutoff, 4, 4 * 5**.5 / sd)
                                                       + nct.cdf(-cutoff, 4, 4 * 5**.5 / sd))
            assert row["null_rejection"] == pytest.approx(alpha)
        else:
            assert row["null_rejection"] > alpha


@pytest.mark.parametrize("sd", [2, 3, 4, 5])
@pytest.mark.parametrize("shared", [0., .5, 1.])
@pytest.mark.parametrize("alpha", power.ALPHAS.values())
def test_a7_power_is_finite_and_monotone_across_effects(sd, shared, alpha):
    effects = sorted({i / 4 for i in range(401)} | {19.87})
    curve = [power.detection_power(effect, sd, alpha, shared) for effect in effects]
    assert all(isfinite(value) and 0. <= value <= 1. for value in curve)
    assert all(right >= left - 1e-12 for left, right in zip(curve, curve[1:]))
    assert curve[-1] == pytest.approx(1.)


def test_a7_cost_counts_pilot_sweeps_practice_and_final_for_surviving_variants():
    primary, one_variant, both_variants = [power.stage_cost(n) for n in range(3)]
    assert [cost["final_arms"] for cost in (primary, one_variant, both_variants)] == [11, 16, 21]
    assert primary["items"]["analysis_practice"]["count"] == 3500
    assert primary["items"]["pilot_practice"]["count"] == 4600
    assert primary["items"]["pilot_lr_fits"]["count"] == 15
    assert primary["items"]["sampler_parity"]["count"] == 400
    assert both_variants["items"]["final_test"]["usd"] == pytest.approx(21 * 400 * .00056)
    assert primary["items"]["analysis_pools"]["usd"] == pytest.approx(5 * 1600 * .00069)
    assert primary["items"]["analysis_fits"]["usd"] == pytest.approx(5 * 4 * .13)
    assert primary["total_usd"] == pytest.approx(1.3 * (primary["subtotal_usd"]
                                                       + primary["video_allowance_before_overhead_usd"]) + .50)
    assert primary["total_usd_if_excluded_before_seed_fits"] < primary["total_usd"]
    assert both_variants["total_usd_if_excluded_before_seed_fits"] == both_variants["total_usd"]


@pytest.mark.parametrize("admitted", [True, False])
def test_modal_power_reserves_before_starting_app(tmp_path, monkeypatch, admitted, fake_receipt):
    from infra import modal_power
    from infra.spend import SpendRefused

    remote_report = power.report()
    charges = []
    sequence = []

    @contextmanager
    def reserve(cap, estimate, *, app_name):
        assert cap == 1. and 0. < estimate < .01 and app_name == modal_power.APP_NAME
        sequence.append("reserve")
        if not admitted:
            raise SpendRefused("cap reached")
        fake_receipt.succeeded.side_effect = charges.append
        yield fake_receipt

    @contextmanager
    def run():
        sequence.append("app")
        yield

    def compute():
        sequence.append("remote")
        return remote_report, 2.

    monkeypatch.setattr(modal_power, "reserve", reserve)
    monkeypatch.setattr(modal_power.modal, "enable_output", nullcontext)
    monkeypatch.setattr(modal_power, "app", SimpleNamespace(run=run))
    monkeypatch.setattr(modal_power, "compute", SimpleNamespace(remote=compute))
    out = tmp_path / "new" / "power.json"
    args = ["--out", str(out), "--spend-cap", "1"]
    if not admitted:
        with pytest.raises(SpendRefused, match="cap reached"):
            modal_power.main(args)
        assert sequence == ["reserve"] and not out.exists()
        return
    modal_power.main(args)
    assert sequence == ["reserve", "app", "remote"]
    assert json.loads(out.read_text()) == dict(
        remote_report, modal_compute=dict(worker_seconds=2., estimated_usd=2 * modal_power.RATE_PER_SECOND))
    assert charges == [2 * modal_power.RATE_PER_SECOND]
