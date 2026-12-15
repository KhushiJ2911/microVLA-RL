"""Exercise the demo audit with mock downloads and simulator replay."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from infra import modal_progress


REPO = "yifengzhu-hf/LIBERO-datasets"
REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"


@pytest.fixture
def spatial_demos(monkeypatch, tmp_path):
    tasks = [SimpleNamespace(name=f"task_{i}", problem_folder="libero_spatial", bddl_file=f"task_{i}.bddl")
             for i in range(10)]
    expected = {}
    for task in tasks:
        name = f"{task.name}_demo.hdf5"
        contents = task.name.encode()
        (tmp_path / name).write_bytes(contents)
        expected[name] = dict(size=len(contents), sha256=sha256(contents).hexdigest())
    manifest = tmp_path / "libero_spatial_hdf5.sha256.txt"
    manifest.write_text("".join(f"{name} {entry['size']} {entry['sha256']}\n" for name, entry in expected.items()))
    monkeypatch.setattr(modal_progress, "MANIFEST", manifest)
    monkeypatch.setattr(modal_progress, "REMOTE_MANIFEST", manifest)
    monkeypatch.setattr(modal_progress, "REMOTE_DEMOS", tmp_path)

    demo = MagicMock(attrs={"model_file": "<mujoco/>"})
    demo.__getitem__.return_value = [0]
    hdf5 = Mock(side_effect=lambda *_: nullcontext({"data": {"demo_0": demo}}))
    downloaded = []

    def fetch(*, filename, cache_dir, **_):
        assert hdf5.call_count == len(downloaded)
        assert not downloaded or not downloaded[-1].parent.exists()
        source = Path(cache_dir) / Path(filename).name
        source.write_bytes((tmp_path / source.name).read_bytes())
        downloaded.append(source)
        return str(source)

    download = Mock(side_effect=fetch)
    disk_usage = Mock(return_value=SimpleNamespace(free=1024**3))
    monkeypatch.setattr(modal_progress, "disk_usage", disk_usage)
    env = Mock(return_value=Mock())
    suite = SimpleNamespace(get_task=tasks.__getitem__)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setitem(sys.modules, "h5py", SimpleNamespace(File=hdf5))
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(get_libero_path=lambda name: tmp_path / name))
    monkeypatch.setitem(sys.modules, "libero.libero.benchmark",
                        SimpleNamespace(get_benchmark_dict=lambda: {"libero_spatial": lambda: suite}))
    monkeypatch.setitem(sys.modules, "libero.libero.envs.env_wrapper", SimpleNamespace(ControlEnv=env))
    monkeypatch.setattr(modal_progress, "demo_model", lambda xml, _: xml)
    monkeypatch.setattr(modal_progress.progress, "LiberoProgress", Mock())
    monkeypatch.setattr(modal_progress.progress, "from_recording", lambda _: 0.5)
    return SimpleNamespace(expected=expected, download=download, downloaded=downloaded, disk_usage=disk_usage,
                           hdf5=hdf5, env=env, manifest=manifest)


@pytest.mark.parametrize("local", [False, True])
def test_demo_progress_json_records_verified_dataset(monkeypatch, tmp_path, spatial_demos, local, fake_receipt):
    image = Mock()
    image.add_local_python_source.return_value = image
    image.add_local_file.return_value = image
    app = SimpleNamespace(name="demo-test", run=nullcontext,
                          function=Mock(return_value=lambda audit: SimpleNamespace(remote=audit)))
    reserve = Mock(return_value=nullcontext(fake_receipt))
    monkeypatch.setattr(modal_progress, "modal", SimpleNamespace(App=lambda _: app, enable_output=nullcontext))
    monkeypatch.setattr(modal_progress, "microvla_root", lambda: tmp_path)
    monkeypatch.setattr(modal_progress, "image_for", lambda *_, **__: image)
    monkeypatch.setattr(modal_progress, "reserve", reserve)
    monkeypatch.setattr(modal_progress, "assert_no_failure", Mock())

    out = tmp_path / "demo-progress.json"
    args = ["--out", str(out), "--per-task", "1", "--spend-cap", "1"]
    modal_progress.main(args + (["--demos", str(tmp_path)] if local else []))

    report = json.loads(out.read_text())
    assert report["dataset"] == dict(repo_id=REPO, revision=REVISION, source="local" if local else "huggingface",
                                     files=spatial_demos.expected)
    assert [row["source"] for row in report["demos"]] == list(spatial_demos.expected)
    mounts = [call(spatial_demos.manifest, str(modal_progress.REMOTE_MANIFEST))]
    if local:
        spatial_demos.download.assert_not_called()
        spatial_demos.disk_usage.assert_not_called()
        mounts.extend(call(tmp_path / name, str(modal_progress.REMOTE_DEMOS / name)) for name in spatial_demos.expected)
    else:
        directories = [str(source.parent) for source in spatial_demos.downloaded]
        assert spatial_demos.download.call_args_list == [
            call(repo_id=REPO, filename=f"libero_spatial/{name}", repo_type="dataset", revision=REVISION,
                 cache_dir=directory) for name, directory in zip(spatial_demos.expected, directories, strict=True)
        ]
        assert spatial_demos.disk_usage.call_args_list == [call(directory) for directory in directories]
        assert all(not source.parent.exists() for source in spatial_demos.downloaded)
    assert image.add_local_file.call_args_list == mounts
    config = app.function.call_args.kwargs
    assert "ephemeral_disk" not in config
    assert config["env"] == {"HF_HUB_DISABLE_XET": "1"}
    timeout = 600 if local else 1800
    assert config["timeout"] == timeout
    estimate = timeout / 3600 * modal_progress.CONFIG.hourly_cost * modal_progress.MARGIN
    reserve.assert_called_once_with(1, pytest.approx(estimate), app_name=app.name)
    fake_receipt.succeeded.assert_called_once()


@pytest.mark.parametrize(("contents", "error"), [(b"task_x", "SHA-256"), (b"short", "Size")])
@pytest.mark.parametrize("local", [False, True])
def test_demo_progress_rejects_mismatch_before_opening_hdf5(tmp_path, spatial_demos, contents, error, local):
    name = "task_9_demo.hdf5"
    (tmp_path / name).write_bytes(contents)

    with pytest.raises(ValueError, match=f"{error} mismatch for {name}"):
        modal_progress.audit_demos(per_task=1, use_local_demos=local)

    if local:
        spatial_demos.download.assert_not_called()
        spatial_demos.hdf5.assert_not_called()
        spatial_demos.env.assert_not_called()
    else:
        assert spatial_demos.download.call_count == 10
        assert spatial_demos.hdf5.call_args_list == [call(source, "r") for source in spatial_demos.downloaded[:-1]]
        assert all(not source.parent.exists() for source in spatial_demos.downloaded)


def test_demo_progress_checks_file_size_and_margin_before_download(spatial_demos):
    name = "task_0_demo.hdf5"
    required = spatial_demos.expected[name]["size"] + modal_progress.DOWNLOAD_MARGIN_BYTES
    spatial_demos.disk_usage.return_value.free = required - 1

    with pytest.raises(RuntimeError, match=rf"Insufficient disk space to download {name} .*need {required} bytes"):
        modal_progress.audit_demos(per_task=1)

    spatial_demos.disk_usage.assert_called_once()
    spatial_demos.download.assert_not_called()
    spatial_demos.hdf5.assert_not_called()
