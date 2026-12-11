from unittest.mock import Mock

import pytest

from infra import spend


@pytest.fixture
def fake_receipt():
    """Exercise the fake app's startup and teardown without a spend ledger."""
    return Mock(spec=spend.Receipt, run=lambda app: app.run())


@pytest.fixture(autouse=True)
def stage_failure_path(tmp_path, monkeypatch):
    path = tmp_path / "runs/stage1/failure.json"
    monkeypatch.delenv("MICROVLA_STAGE1_FAILURE", raising=False)
    monkeypatch.setattr(spend, "DEFAULT_STAGE_FAILURE", path)
    return path
