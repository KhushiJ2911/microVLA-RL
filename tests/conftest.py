import pytest

from infra import spend


@pytest.fixture(autouse=True)
def stage_failure_path(tmp_path, monkeypatch):
    path = tmp_path / "runs/stage1/failure.json"
    monkeypatch.delenv("MICROVLA_STAGE1_FAILURE", raising=False)
    monkeypatch.setattr(spend, "DEFAULT_STAGE_FAILURE", path)
    return path
