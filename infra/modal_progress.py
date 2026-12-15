"""Audit the Stage 1 potential on original LIBERO-Spatial HDF5 demonstrations."""
import argparse
from contextlib import contextmanager, nullcontext
from hashlib import file_digest
import json
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
import time
from xml.etree import ElementTree

import numpy as np

from core.common import atomic_write, microvla_root
from core.stage_preflight import DEMO_MANIFEST as MANIFEST
from core.stage_preflight import HF_DATASET, HF_REVISION, demo_manifest, validate_progress_report
from infra.modal_app import RolloutConfig, image_for, modal
from infra.spend import MARGIN, assert_no_failure, reserve, stage_app_name, stage_step
from methods import progress


REMOTE_MANIFEST = Path("/opt/libero_spatial_hdf5.sha256.txt")
REMOTE_DEMOS = Path("/opt/spatial-demos")
DOWNLOAD_MARGIN_BYTES = 128 * 1024**2
LOCAL_TIMEOUT = 10 * 60
# At 10 MB/s, fetching 6.2 GB takes about 10 minutes. Allow 30 minutes for transfer, verification and replay.
DOWNLOAD_TIMEOUT = 30 * 60
CONFIG = RolloutConfig()


def demo_summary(values):
    values = np.asarray(values)
    peak = int(values.argmax())
    return dict(start_phi=float(values[0]), peak_phi=float(values[peak]), peak_decision=peak,
                last_phi=float(values[-1]), rise=float(values[peak] - values[0]), phi=values.tolist())


def demo_model(xml, assets):
    from libero.libero.utils.utils import postprocess_model_xml

    root = ElementTree.fromstring(postprocess_model_xml(xml))
    for element in root.findall("./asset/*[@file]"):
        path = Path(element.attrib["file"])
        if not path.is_file() and "assets" in path.parts and "robosuite" not in path.parts:
            element.set("file", str(assets.joinpath(*path.parts[path.parts.index("assets") + 1:])))
    return ElementTree.tostring(root, encoding="unicode")


def verified_demo(path, expected):
    size = path.stat().st_size
    if size != expected["size"]:
        raise ValueError(f"Size mismatch for {path.name}: expected {expected['size']} bytes, got {size}")
    with path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected['sha256']}, got {digest}")
    return dict(size=size, sha256=digest)


@contextmanager
def download_demo(name, size):
    from huggingface_hub import hf_hub_download

    with TemporaryDirectory(prefix="spatial-demo-") as directory:
        free = disk_usage(directory).free
        required = size + DOWNLOAD_MARGIN_BYTES
        if free < required:
            raise RuntimeError(f"Insufficient disk space to download {name} in {directory}: "
                               f"{free} bytes free, need {required} bytes including margin")
        yield Path(hf_hub_download(repo_id=HF_DATASET, filename=f"libero_spatial/{name}",
                                   repo_type="dataset", revision=HF_REVISION, cache_dir=directory))


def audit_demos(per_task, use_local_demos=False):
    start = time.perf_counter()
    import h5py
    from libero.libero import get_libero_path
    from libero.libero.benchmark import get_benchmark_dict
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = get_benchmark_dict()["libero_spatial"]()
    assets, bddl = (Path(get_libero_path(name)) for name in ("assets", "bddl_files"))
    manifest = demo_manifest(REMOTE_MANIFEST)
    task_demos, verified = [], {}
    for task_id in range(10):
        task = suite.get_task(task_id)
        name = f"{task.name}_demo.hdf5"
        task_demos.append((task, name))
        if use_local_demos:
            verified[name] = verified_demo(REMOTE_DEMOS / name, manifest[name])

    results = []
    for task_id, (task, name) in enumerate(task_demos):
        expected = manifest[name]
        source_context = nullcontext(REMOTE_DEMOS / name) if use_local_demos else download_demo(name, expected["size"])
        with source_context as source:
            if not use_local_demos:
                verified[name] = verified_demo(source, expected)
            wrapper = ControlEnv(bddl_file_name=str(bddl / task.problem_folder / task.bddl_file),
                                 use_camera_obs=False, has_offscreen_renderer=False)
            try:
                with h5py.File(source, "r") as file:
                    demos = file["data"]
                    if len(demos) < per_task:
                        raise ValueError(f"Need {per_task} demonstrations in {source.name}")
                    for demo_name in sorted(demos, key=lambda name: int(name.rsplit("_", 1)[1]))[:per_task]:
                        demo = demos[demo_name]
                        domain = wrapper.env
                        domain.reset_from_xml_string(demo_model(demo.attrs["model_file"], assets))
                        domain.sim.reset()
                        reader = None
                        values = []
                        for state in demo["states"][::5]:
                            domain.sim.set_state_from_flattened(state)
                            domain.sim.forward()
                            if reader is None:
                                reader = progress.LiberoProgress(domain)
                            values.append(progress.from_recording(reader.snapshot()))
                        results.append(dict(task=task_id, source=source.name, demo=demo_name, **demo_summary(values)))
            finally:
                wrapper.close()
    dataset = dict(repo_id=HF_DATASET, revision=HF_REVISION, source="local" if use_local_demos else "huggingface",
                   files=verified)
    return dict(progress_sha256=progress.version_sha256(), dataset=dataset, demos=results), time.perf_counter() - start


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, help="local LIBERO-Spatial HDF5 directory (default: download in Modal)")
    parser.add_argument("--per-task", type=int, default=2)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--spend-cap", required=True, type=float)
    with stage_step("demo-progress"):
        args = parser.parse_args(argv)
    from core.stage2_layout import check_destination

    check_destination(args.out)
    return _write_report(args, parser)


@stage_step("demo-progress")
def _write_report(args, parser):
    if args.per_task < 1:
        parser.error("--per-task must be positive")
    use_local_demos = args.demos is not None
    sources = []
    if use_local_demos:
        directory = args.demos.expanduser()
        sources = [directory / name for name in demo_manifest(MANIFEST)]
        if len(sources) != 10 or any(not source.is_file() for source in sources):
            parser.error("--demos must contain all ten Spatial HDF5 files listed in the manifest")
    image = (image_for(microvla_root(), None, CONFIG, extra_packages=("h5py==3.16.0",))
             .add_local_python_source("infra.modal_progress", "core.stage_preflight")
             .add_local_file(MANIFEST, str(REMOTE_MANIFEST)))
    for source in sources:
        image = image.add_local_file(source, f"{REMOTE_DEMOS}/{source.name}")
    app = modal.App(stage_app_name("microvla-stage1-progress"))
    timeout = LOCAL_TIMEOUT if use_local_demos else DOWNLOAD_TIMEOUT
    # Use HTTP transfers so Xet cannot write to a separate persistent cache.
    worker = app.function(image=image, cpu=CONFIG.cpu, memory=CONFIG.memory, timeout=timeout,
                          env={"HF_HUB_DISABLE_XET": "1"}, serialized=True)(audit_demos)
    rate = CONFIG.hourly_cost / 3600
    with reserve(args.spend_cap, timeout * rate * MARGIN, app_name=app.name) as receipt:
        with modal.enable_output(), receipt.run(app), stage_step():
            assert_no_failure()
            report, seconds = worker.remote(args.per_task, use_local_demos)
        validate_progress_report(report, args.out, progress_sha256=progress.version_sha256(),
                                 per_task=args.per_task, manifest=MANIFEST)
        with atomic_write(args.out, "w") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        receipt.succeeded(seconds * rate)


if __name__ == "__main__":
    main()
