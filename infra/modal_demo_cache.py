"""Rebuild the v1 LIBERO-Spatial demonstration cache on Modal CPU."""
import argparse
from hashlib import file_digest, sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
import tomllib


APP_NAME = "microvla-demo-cache"
CPU, MEMORY, TIMEOUT = 2, 4096, 150 * 60
IMAGE_SIZE, FRAMES, EPISODES = 96, 52_970, 432
REPO = "HuggingFaceVLA/libero"
REVISION = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
V1_FINGERPRINT = "6d9052a1da009f745641a9b87bb81742f103e1bc627a46c64901392f07bfb5c7"
REFERENCE_FINGERPRINT = "9d64a1760e63fc9fe26b12376519a286ead9a9ca66ba8a04ec74afc4be061c44"
REFERENCE_IMAGE_SIZE = 128
PIXEL_CHECK = "pixel_check.json"
# (episode_index, frame_index) pairs spanning eight Spatial tasks in cache order.
PIXEL_SAMPLES = ((1261, 0), (1315, 26), (1370, 76), (1425, 64),
                 (1484, 90), (1535, 23), (1590, 123), (1692, 108))
MUJUCO = Path(__file__).resolve().parents[2] / "Mujuco"
RUNS = MUJUCO / ".worktrees/infer/runs"
REFERENCE_CACHE = RUNS / "libero_cache_128"
SNAPSHOT = Path(f"/home/keyu/.cache/huggingface/hub/datasets--HuggingFaceVLA--libero/snapshots/{REVISION}")
REMOTE_CODE = Path("/opt/microvla")
TRANSFER = Path("/mnt/demo-cache")


def sorted_json_sha256(fields):
    return sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def manifest_fingerprint(manifest):
    """Use Mujuco's sorted-JSON digest of the manifest before fingerprint insertion."""
    return sorted_json_sha256({key: value for key, value in manifest.items() if key != "fingerprint"})


def read_reference(path):
    manifest = json.loads(path.read_text())
    if manifest.get("fingerprint") != REFERENCE_FINGERPRINT or manifest_fingerprint(manifest) != REFERENCE_FINGERPRINT:
        raise ValueError(f"Expected the pinned Spatial reference manifest at {path}")
    identity = manifest["identity"]
    return {key: identity[key] for key in ("tasks", "episodes", "files")} | {
        key: manifest[key] for key in ("val_episodes", "norm", "tokenizer")}


def matches_reference_episodes(manifest, reference):
    identity = manifest.get("identity")
    return (isinstance(identity, dict) and all(identity.get(key) == reference[key] for key in ("tasks", "episodes"))
            and manifest.get("val_episodes") == reference["val_episodes"])


def pixel_check_result(fingerprint, cameras):
    return dict(cache_fingerprint=fingerprint, reference_fingerprint=REFERENCE_FINGERPRINT,
                reference_image_size=REFERENCE_IMAGE_SIZE, frames=[list(pair) for pair in PIXEL_SAMPLES],
                cameras=list(cameras), equal=True)


def validate_pixel_check(cache, fingerprint, cameras):
    path = cache / PIXEL_CHECK
    try:
        result = json.loads(path.read_text())
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"Stage 1 requires a passed demo cache pixel check at {path}") from exc
    if (not isinstance(result, dict) or result.pop("sha256", None) != sorted_json_sha256(result)
            or result.get("equal") is not True or result != pixel_check_result(fingerprint, cameras)):
        raise ValueError(f"Stage 1 requires a passed demo cache pixel check at {path}")


def pixel_sample_indices(reference):
    offsets = {ep["episode_index"]: ep["offset"] for ep in reference["episodes"]}
    return {sample: offsets[sample[0]] + sample[1] for sample in PIXEL_SAMPLES}


def read_reference_pixels(cache, reference):
    # Mujuco stores two contiguous CHW RGB uint8 images per frame.
    frame_bytes = 2 * 3 * REFERENCE_IMAGE_SIZE**2
    samples = {}
    with (cache / "images.bin").open("rb") as images:
        for sample, index in pixel_sample_indices(reference).items():
            images.seek(index * frame_bytes)
            pixels = images.read(frame_bytes)
            if len(pixels) != frame_bytes:
                raise ValueError(f"Incomplete 128 px reference pixels for {sample}")
            samples[sample] = pixels
    return samples


def source_pixel_rows(files, samples, cameras):
    """Read image columns only in row groups containing one of the fixed samples."""
    from pyarrow.parquet import ParquetFile

    pending = set(samples)
    row_keys = ["episode_index", "frame_index"]
    for name in files:
        with ParquetFile(SNAPSHOT / name, pre_buffer=False) as parquet:
            for group in range(parquet.num_row_groups):
                ids = parquet.read_row_group(group, columns=row_keys, use_threads=False)
                matches = pending.intersection(zip(ids["episode_index"].to_pylist(), ids["frame_index"].to_pylist()))
                if not matches:
                    continue
                batches = parquet.iter_batches(row_groups=[group], columns=[*row_keys, *cameras],
                                               batch_size=32, use_threads=False)
                for row in (row for batch in batches for row in batch.to_pylist()):
                    sample = (row["episode_index"], row["frame_index"])
                    if sample not in matches:
                        continue
                    yield sample, row
                    matches.remove(sample)
                    pending.remove(sample)
                    if not matches:
                        break
                if not pending:
                    return
    raise ValueError(f"Missing source pixels for {sorted(pending)}")


def check_source_pixels(cache, reference, reference_pixels):
    from train import CAMERAS, decode_image

    indices = pixel_sample_indices(reference)
    frame_bytes = len(CAMERAS) * 3 * IMAGE_SIZE**2
    with (cache / "images.bin").open("rb") as rebuilt:
        for sample, row in source_pixel_rows(reference["files"], indices, CAMERAS):
            pixels = b"".join(decode_image(row[camera], REFERENCE_IMAGE_SIZE).tobytes() for camera in CAMERAS)
            if pixels != reference_pixels[sample]:
                raise ValueError(f"128 px reference pixel mismatch for {sample}")
            pixels = b"".join(decode_image(row[camera], IMAGE_SIZE).tobytes() for camera in CAMERAS)
            rebuilt.seek(indices[sample] * frame_bytes)
            if pixels != rebuilt.read(frame_bytes):
                raise ValueError(f"{IMAGE_SIZE} px rebuild pixel mismatch for {sample}")


def build_on_cpu(reference, reference_pixels, volume):
    start = time.perf_counter()
    from huggingface_hub import HfApi, RepoFile, snapshot_download

    sys.path.insert(0, str(REMOTE_CODE))
    from train import CAMERAS, array_specs, preprocess

    # The benchmark import needs a config even when only reading task languages.
    package = Path(next(iter(find_spec("libero").submodule_search_locations))) / "libero"
    config = Path(os.environ["LIBERO_CONFIG_PATH"])
    config.mkdir(parents=True, exist_ok=True)
    (config / "config.yaml").write_text(json.dumps(dict(
        benchmark_root=str(package), bddl_files=str(package / "bddl_files"),
        init_states=str(package / "init_files"), assets=str(package / "assets"),
        datasets=str(SNAPSHOT))))

    hf = dict(repo_type="dataset", revision=REVISION, token=False)
    entries = HfApi().list_repo_tree(REPO, "meta/episodes", recursive=True, **hf)
    metadata = sorted(entry.path for entry in entries
                      if isinstance(entry, RepoFile) and entry.path.endswith(".parquet"))
    if not metadata:
        raise ValueError("No episode metadata at the pinned revision")
    files = reference["files"]
    snapshot_download(REPO, local_dir=SNAPSHOT, max_workers=4,
                      allow_patterns=["meta/tasks.parquet", *metadata, *sorted(files)], **hf)
    for name, info in files.items():
        if (SNAPSHOT / name).stat().st_size != info["bytes"]:
            raise ValueError(f"Unexpected size for dataset shard {name}")

    with TemporaryDirectory(prefix="demo-cache-") as scratch:
        cache = Path(scratch) / "libero_cache"
        manifest = preprocess(source=SNAPSHOT, cache=cache, image_size=IMAGE_SIZE, seed=0, stream=False)
        identity = manifest["identity"]
        if (manifest["frames"] != FRAMES or len(identity["episodes"]) != EPISODES
                or not matches_reference_episodes(manifest, reference)
                or identity["files"].keys() != files.keys()
                or any(manifest[key] != reference[key] for key in ("norm", "tokenizer"))):
            raise ValueError("The rebuilt cache disagrees with the pinned Spatial reference")

        paths = sorted(cache.glob("*.bin"))
        if {path.stem for path in paths} != set(array_specs(FRAMES, IMAGE_SIZE)):
            raise ValueError("Missing or unexpected cache arrays")
        check_source_pixels(cache, reference, reference_pixels)
        pixel_check = pixel_check_result(manifest["fingerprint"], CAMERAS)
        pixel_check["sha256"] = sorted_json_sha256(pixel_check)
        (cache / PIXEL_CHECK).write_text(json.dumps(pixel_check, indent=2) + "\n")
        digests = {}
        for path in [*paths, cache / "manifest.json", cache / PIXEL_CHECK]:
            staged = TRANSFER / path.name
            shutil.copyfile(path, staged)
            with path.open("rb") as file:
                digests[path.name] = dict(bytes=path.stat().st_size, sha256=file_digest(file, "sha256").hexdigest())
    volume.commit()
    return manifest["fingerprint"], digests, time.perf_counter() - start


def download_cache(volume, digests, out):
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as folder:
        scratch = Path(folder)
        needed = sum(info["bytes"] for info in digests.values())
        if shutil.disk_usage(scratch).free < needed:
            raise ValueError(f"Cache download requires {needed:,} free bytes under {out.parent}")
        for name, info in digests.items():
            path = scratch / name
            with path.open("wb") as file:
                for block in volume.read_file(name):
                    file.write(block)
            with path.open("rb") as file:
                if path.stat().st_size != info["bytes"] or file_digest(file, "sha256").hexdigest() != info["sha256"]:
                    raise ValueError(f"Cache transfer verification failed for {name}")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        scratch.rename(out)


def main(argv=None):
    from infra.modal_app import RolloutConfig, modal
    from infra.spend import MARGIN, reserve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spend-cap", required=True, type=float, help="cumulative Modal compute cap in USD")
    args = parser.parse_args(argv)
    out = RUNS / "libero_cache_96"
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    reference = read_reference(REFERENCE_CACHE / "manifest.json")
    reference_pixels = read_reference_pixels(REFERENCE_CACHE, reference)
    versions = {row["name"]: row["version"] for row in tomllib.loads((MUJUCO / "uv.lock").read_text())["package"]}
    packages = ("numpy", "pillow", "pyarrow", "huggingface-hub", "pyyaml")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install(f"torch=={versions['torch']}+cpu", index_url="https://download.pytorch.org/whl/cpu",
                          extra_index_url="https://pypi.org/simple")
             .pip_install(*(f"{name}=={versions[name]}" for name in packages))
             # The benchmark task map needs no simulator or simulator assets.
             .pip_install(f"hf-libero=={versions['hf-libero']}", extra_options="--no-deps")
             .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                   "LIBERO_CONFIG_PATH": "/tmp/demo-libero-config"})
             .add_local_python_source("infra.modal_demo_cache")
             .add_local_file(MUJUCO / "train.py", str(REMOTE_CODE / "train.py")))
    rate = RolloutConfig(cpu=CPU, memory=MEMORY).hourly_cost / 3600
    reservation = TIMEOUT * rate * MARGIN
    print(f"Estimated Modal worker compute ${rate * 3600:.3f}/hour, ${TIMEOUT * rate:.3f} at the timeout. "
          f"Reserving ${reservation:.3f} with margin. Image build, storage and transfer are separate.", flush=True)
    with reserve(args.spend_cap, reservation, app_name=APP_NAME) as receipt:
        with modal.Volume.ephemeral() as volume:
            app = modal.App(APP_NAME)
            worker = app.function(image=image, cpu=(CPU, CPU), memory=(MEMORY, MEMORY), timeout=TIMEOUT,
                                  max_containers=1, retries=0, include_source=False,
                                  volumes={str(TRANSFER): volume})(build_on_cpu)
            with modal.enable_output(), receipt.run(app):
                fingerprint, digests, seconds = worker.remote(reference, reference_pixels, volume)
            match = "matches" if fingerprint == V1_FINGERPRINT else "differs from"
            print(f"Manifest fingerprint {fingerprint} {match} v1 ({V1_FINGERPRINT}). "
                  f"Estimated worker compute ${seconds * rate:.3f} "
                  f"for {seconds:.0f} seconds.", flush=True)
            download_cache(volume, digests, out)
        receipt.succeeded(seconds * rate)
    print(f"Published {out} after verifying SHA-256 for all {len(digests)} files.")


if __name__ == "__main__":
    main()
