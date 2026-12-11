"""CPU checks for the standalone RECAP flip diagnostic."""
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from infra import modal_app, modal_flip_diagnostic
from methods.recap_policy import EMBED, update_recap_ema


def test_shadow_emas_follow_recap_updates():
    model = nn.Module()
    model.backbone = nn.Parameter(torch.zeros(2))
    model.frozen = nn.Parameter(torch.ones(2), requires_grad=False)
    model.label_embed = nn.Embedding.from_pretrained(torch.zeros(3, 2), freeze=False)
    ema = {key: value.clone() for key, value in model.state_dict().items()}
    decays = (.99, .995, .999)
    expected = {decay: {key: value.clone() for key, value in ema.items()} for decay in decays}
    observer = modal_flip_diagnostic.FlipMeasurements()
    rng_before = torch.get_rng_state()

    for step in range(1, 3):
        with torch.no_grad():
            model.backbone.fill_(2. * step)
            model.frozen.fill_(-step)
            model.label_embed.weight.copy_(torch.arange(6).reshape(3, 2) * step)

        observer.update(ema, model, .999)
        assert set(observer.shadows) == {.99, .995}
        for decay, weights in {**observer.shadows, .999: ema}.items():
            update_recap_ema(expected[decay], model, decay)
            for key, value in weights.items():
                torch.testing.assert_close(value, expected[decay][key], rtol=0, atol=0)
            assert torch.equal(weights[EMBED], model.label_embed.weight)
            assert torch.equal(weights["frozen"], torch.ones(2))

    assert observer.step == 2
    assert observer.shadows[.99]["backbone"][0] > observer.shadows[.995]["backbone"][0] > ema["backbone"][0]
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_flip_diagnostic_uses_shared_modal_loader():
    assert modal_flip_diagnostic.modal is modal_app.modal


@pytest.mark.parametrize("out", [
    "experiments/05_comparison/stage1/locks/practice.json",
    "runs/stage1/flip-diagnostic.json",
])
def test_flip_diagnostic_rejects_stage1_output_before_packing_or_reserving(out, monkeypatch, capsys):
    monkeypatch.chdir(modal_flip_diagnostic.ROOT)
    prepare_pilot, reserve = Mock(), Mock()
    monkeypatch.setattr(modal_flip_diagnostic, "prepare_pilot", prepare_pilot)
    monkeypatch.setattr(modal_flip_diagnostic, "reserve", reserve)

    with pytest.raises(SystemExit) as error:
        modal_flip_diagnostic.main(["--out", out, "--spend-cap", "2"])

    assert error.value.code == 2
    assert "error: --out must" in capsys.readouterr().err
    prepare_pilot.assert_not_called()
    reserve.assert_not_called()


@pytest.mark.parametrize("existing_out", ["file", "symlink", "dangling_symlink", "parent_traversal"])
def test_flip_diagnostic_rejects_existing_output_before_packing_or_reserving(existing_out, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(modal_flip_diagnostic, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    demo_cache = tmp_path / "demos"
    demo_cache.mkdir()
    target = runs / "phi-diagnostic.json"
    original = '{"episodes": []}\n'
    if existing_out != "dangling_symlink":
        target.write_text(original)
    out = target
    if existing_out in ("symlink", "dangling_symlink"):
        out = demo_cache / "manifest.json"
        out.symlink_to(target)
    requested_out = str(out)
    expected_error = "--out must name a new file"
    if existing_out == "parent_traversal":
        requested_out = "runs/no-such-directory/../phi-diagnostic.json"
        expected_error = "--out must not contain '..' path components"

    prepare_pilot, reserve = Mock(), Mock()
    monkeypatch.setattr(modal_flip_diagnostic, "prepare_pilot", prepare_pilot)
    monkeypatch.setattr(modal_flip_diagnostic, "reserve", reserve)

    with pytest.raises(SystemExit) as error:
        modal_flip_diagnostic.main(["--out", requested_out, "--demo-cache", str(demo_cache), "--spend-cap", "2"])

    assert error.value.code == 2
    assert f"error: {expected_error}" in capsys.readouterr().err
    prepare_pilot.assert_not_called()
    reserve.assert_not_called()
    if existing_out in ("symlink", "dangling_symlink"):
        assert out.readlink() == target
    if existing_out == "dangling_symlink":
        assert not target.exists()
    else:
        assert target.read_text() == original
