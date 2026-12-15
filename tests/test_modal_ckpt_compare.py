"""CPU checks for the checkpoint diagnostic launcher."""
from pathlib import Path
from unittest.mock import Mock

import pytest

from infra import modal_app, modal_ckpt_compare


def test_ckpt_compare_uses_shared_modal_loader():
    assert modal_ckpt_compare.modal is modal_app.modal


@pytest.mark.parametrize("output", [
    "outside.json",
    "runs/stage1/ckpt-compare.json",
    "runs/stage-alias/ckpt-compare.json",
    "runs/escape/ckpt-compare.json",
    "runs/missing/../ckpt-compare.json",
    "runs/existing.json",
    "runs/existing-link.json",
    "runs/dangling.json",
])
def test_ckpt_compare_rejects_unsafe_output_before_packing_or_reserving(output, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(modal_ckpt_compare, "ROOT", tmp_path)
    runs = tmp_path / "runs"
    stage = runs / "stage1"
    stage.mkdir(parents=True)
    (runs / "stage-alias").symlink_to(stage, target_is_directory=True)
    (runs / "escape").symlink_to(tmp_path, target_is_directory=True)
    existing = runs / "existing.json"
    existing.write_text("original\n")
    (runs / "existing-link.json").symlink_to(existing)
    (runs / "dangling.json").symlink_to(runs / "missing.json")
    for name in ("base.pt", "other.pt"):
        (tmp_path / name).touch()
    pack, reserve = Mock(), Mock()
    monkeypatch.setattr(modal_ckpt_compare, "pack_gate", pack)
    monkeypatch.setattr(modal_ckpt_compare, "reserve", reserve)

    with pytest.raises(SystemExit) as error:
        modal_ckpt_compare.main(["--base", "base.pt", "--other", "other.pt", "--out", output, "--spend-cap", "1"])

    assert error.value.code == 2
    assert "error: --out" in capsys.readouterr().err
    pack.assert_not_called()
    reserve.assert_not_called()
    assert existing.read_text() == "original\n"
    assert not (runs / "missing.json").exists()
    assert not (stage / Path(output).name).exists()
