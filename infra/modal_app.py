"""CPU and GPU LIBERO rollout workers with mounted checkpoints and streamed results."""
import argparse
import base64
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import itertools
from math import isfinite
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import tempfile
import time

from core.common import (MICROVLA_REFERENCE_SOURCES, NUMPY_TARGETS, RENDER_ENV, STAGE2_MAX_ENTRIES as MAX_ENTRIES,
                         dependency_versions, microvla_root, pin_stage2_numpy, stage2_worker_entries,
                         verified_stage2_cpu_env)
from infra.spend import DEFAULT_CAP, DEFAULT_MAX_CONTAINERS


def import_modal():
    try:
        import modal
    except ModuleNotFoundError as exc:
        if exc.name != "modal":
            raise
        # The standalone `uv tool install modal` client can share Python 3.12 with microVLA.
        cli = Path(shutil.which("modal") or "~/.local/bin/modal").expanduser().resolve()
        site.addsitedir(str(cli.parents[1] / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
                            / "site-packages"))
        import modal
    return modal


modal = import_modal()
app = modal.App("microvla-rl-local")
CPU, MEMORY = 2.0, 3072
GPU_HOURLY_COST = {None: 0, "T4": 0.59, "L4": 0.80}
MOUNTED_CHECKPOINT = "/checkpoints/tiny.pt"
MOUNTED_NOISE = "/checkpoints/noise.pt"
ASSET_REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
MESA_VENDOR = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
LLVMPIPE_KEYS = ("GALLIUM_OVERRIDE_CPU_CAPS", "LP_NATIVE_VECTOR_WIDTH")
STAGE2_CPU_ENV = {
    "ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "COMPATIBLE", "MKL_NUM_THREADS": "2",
    "ONEDNN_MAX_CPU_ISA": "AVX2", "DNNL_MAX_CPU_ISA": "AVX2", "OMP_NUM_THREADS": "2",
    "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE", "OPENBLAS_NUM_THREADS": "1",
    "OPENBLAS_CORETYPE": "HASWELL",
    "NPY_DISABLE_CPU_FEATURES": NUMPY_TARGETS,
}


def pin_stage2_cpu_env():
    """Restore the image settings before native thread pools or EGL initialize."""
    if "torch" in sys.modules:
        raise RuntimeError("Cannot pin Stage 2 CPU environment: torch is already imported")
    if RENDER_ENV and any(name in sys.modules for name in ("mujoco", "OpenGL.EGL", "robosuite")):
        raise RuntimeError("Cannot pin Stage 2 renderer after simulator or EGL import")
    pin_stage2_numpy()
    if RENDER_ENV:
        for key in LLVMPIPE_KEYS:
            os.environ.pop(key, None)
    os.environ.update({key: value for key, value in (STAGE2_CPU_ENV | RENDER_ENV).items()
                       if key != "NPY_DISABLE_CPU_FEATURES"})


def render_settings():
    return {key: os.environ[key] for key in (*LLVMPIPE_KEYS, *RENDER_ENV) if key in os.environ}


def render_metadata():
    effective = render_settings()
    if RENDER_ENV and RENDER_ENV != effective:
        raise RuntimeError("Stage 2 renderer environment differs from the pinned image")
    return dict(render_env=dict(RENDER_ENV), effective_render_env=effective)


def stage2_cpu_runtime(*, probe_baseline=False):
    return _cpu_runtime(STAGE2_CPU_ENV, probe_baseline=probe_baseline)


def _cpu_runtime(settings, *, probe_baseline=False):
    import torch

    env = verified_stage2_cpu_env(settings, probe_baseline=probe_baseline)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    return dict(env=env, torch=str(torch.__version__), threads=torch.get_num_threads(),
                precision=torch.get_float32_matmul_precision())


@dataclass(frozen=True)
class RolloutConfig:
    cpu: float = CPU
    memory: int = MEMORY  # MiB
    num_envs: int = 1
    gpu: str | None = None
    lp_threads: int | None = None
    render_on_demand: bool = True

    def __post_init__(self):
        if min(self.cpu, self.memory, self.num_envs, self.mesa_threads) <= 0 or self.gpu not in GPU_HOURLY_COST:
            raise ValueError("Use positive CPU, memory, environment and thread counts, with GPU T4 or L4")

    @property
    def mesa_threads(self):
        return self.lp_threads if self.lp_threads is not None else max(1, int(self.cpu) // self.num_envs)

    @property
    def hourly_cost(self):
        return self.cpu * 0.0473 + self.memory / 1024 * 0.008 + GPU_HOURLY_COST[self.gpu]


HOURLY_COST = RolloutConfig().hourly_cost
ROLLOUT_TIMEOUT = 2400
STAGE_EVALUATION_TIMEOUT = 4800
AUDIT_RECORDING_SECONDS_PER_EPISODE = 10
STARTUP_ALLOWANCE = 15
BASELINE_EPISODE_COST = .00072


def rollout_charge(config, durations, episode_count):
    from infra.spend import MARGIN, dollars

    floor = float(dollars(os.environ.get("MICROVLA_ROLLOUT_COST_FLOOR", BASELINE_EPISODE_COST)))
    rate = config.hourly_cost / 3600
    return MARGIN * max(max(BASELINE_EPISODE_COST, floor) * episode_count,
                        sum(duration + STARTUP_ALLOWANCE for duration in durations) * rate)


def rollout_reservation(config, wave_size, timeout=ROLLOUT_TIMEOUT):
    from infra.spend import MARGIN

    return MARGIN * wave_size * (timeout + STARTUP_ALLOWANCE) * config.hourly_cost / 3600


def rollout_config(args):
    num_envs = args.rollout_num_envs
    memory = args.rollout_memory if args.rollout_memory is not None else max(MEMORY, num_envs * 2048)
    return RolloutConfig(args.rollout_cpu, memory, num_envs, args.rollout_gpu,
                         args.rollout_lp_threads, not args.render_every_step)


def image_for(root, checkpoint, config=RolloutConfig(), noise_checkpoint=None, *, files=(), extra_packages=(),
              source_files=None):
    versions = dependency_versions(root, source_files)

    def pins(names):
        return [f"{name}=={versions[name]}" for name in names.split()]

    backend = "egl" if config.gpu else os.environ.get("MUJOCO_GL", "egl")
    if backend not in ("egl", "osmesa"):
        raise ValueError("Modal software rendering supports MUJOCO_GL=egl or osmesa")
    build_assets = f"""
import importlib.util
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

package = Path(next(iter(importlib.util.find_spec("libero").submodule_search_locations))) / "libero"
assets = package / "assets"
snapshot_download("lerobot/libero-assets", repo_type="dataset", revision={ASSET_REVISION!r}, local_dir=assets)
assert (assets / "scenes").is_dir()
config = Path(os.environ["LIBERO_CONFIG_PATH"])
config.mkdir(parents=True, exist_ok=True)
# JSON is valid YAML and avoids importing LIBERO's interactive configuration.
(config / "config.yaml").write_text(json.dumps(dict(benchmark_root=str(package), assets=str(assets),
    init_states=str(package / "init_files"), bddl_files=str(package / "bddl_files"), datasets=str(package.parent / "datasets"))))
"""
    # Keep the generated Dockerfile RUN command on a single line.
    encoded_assets = base64.b64encode(build_assets.encode("utf-8"))
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("libegl1", "libegl-mesa0", "libgl1", "libgl1-mesa-dri", "libosmesa6",
                          "libopengl0", "libglib2.0-0", "libgomp1", "cmake", "build-essential"))
    # The Stage 2 CPU collector and the L4 worker's CPU replay must use the same Torch build.
    if source_files is not None:
        image = (image.pip_install(*pins("torch torchvision wandb safetensors"), index_url="https://pypi.org/simple")
                 .env(STAGE2_CPU_ENV))
    elif config.gpu:
        image = image.pip_install(*pins("torch torchvision"), index_url="https://pypi.org/simple")
    else:
        image = image.pip_install(f"torch=={versions['torch']}+cpu", f"torchvision=={versions['torchvision']}+cpu",
                          index_url="https://download.pytorch.org/whl/cpu",
                          extra_index_url="https://pypi.org/simple")
    if config.gpu:
        renderer_env = {"NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics"}
    else:
        renderer_env = {"LIBGL_ALWAYS_SOFTWARE": "1", "__EGL_VENDOR_LIBRARY_FILENAMES": MESA_VENDOR}
        # Preserve the smoke image for the baseline. A selected Stage 2 variant replaces
        # both old overrides, so a width-only pin does not silently inherit "avx".
        if source_files is None or not RENDER_ENV:
            renderer_env.update(GALLIUM_OVERRIDE_CPU_CAPS="avx", LP_NATIVE_VECTOR_WIDTH="256")
    if source_files is not None:
        renderer_env.update(RENDER_ENV)
    image = (image
             .pip_install(*pins("lerobot hf-libero robosuite mujoco numpy pillow huggingface-hub gymnasium "
                                "numba scipy pyopengl opencv-python opencv-python-headless transformers av"))
             .env({**renderer_env, "MUJOCO_GL": backend,
                   "LIBERO_CONFIG_PATH": "/opt/libero-config", "MICROVLA_ROOT": "/opt/microvla",
                   # OSC torques during LIBERO settling depend on OpenBLAS's CPU dispatch.
                   "OPENBLAS_CORETYPE": "HASWELL",
                   "NUMBA_CACHE_DIR": "/tmp/numba", "OPENBLAS_NUM_THREADS": "1",
                   "OMP_NUM_THREADS": "1" if source_files is None else STAGE2_CPU_ENV["OMP_NUM_THREADS"]})
             .run_commands(f"python -c \"import base64; exec(base64.b64decode({encoded_assets!r}))\""))
    if extra_packages:
        image = image.pip_install(*extra_packages)
    if source_files is not None:
        from core.stage_test_evidence import stage2_worker_image
        image = stage2_worker_image(image)
    else:
        image = image.add_local_python_source("infra.modal_app", "infra.spend", "core.common", "core.rollout",
                                              "core.envs", "core.policies", "methods.dsrl", "methods.recap_policy",
                                              "methods.progress", "methods.stage2_euler_policy", "methods.expo")
    for path in MICROVLA_REFERENCE_SOURCES:
        image = image.add_local_file(root / path, f"/opt/microvla/{path}")
    if checkpoint is not None:
        image = image.add_local_file(checkpoint, MOUNTED_CHECKPOINT)
    if noise_checkpoint is not None:
        image = image.add_local_file(noise_checkpoint, MOUNTED_NOISE)
    for source, target in files:
        image = image.add_local_file(source, target)
    return image


_EGL_PROBE = """
import ctypes
import json

try:
    ctypes.CDLL("libEGL_nvidia.so.0")
    driver = "loadable"
except OSError as exc:
    driver = str(exc)
print(json.dumps({"libEGL_nvidia": driver}), flush=True)

from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim
from OpenGL import GL

sim = MjSim.from_xml_string('<mujoco><worldbody><camera name="probe" pos="0 0 2"/></worldbody></mujoco>')
context = MjRenderContextOffscreen(sim, device_id=-1)
sim.render(16, 16, camera_name="probe")
print(json.dumps({"vendor": GL.glGetString(GL.GL_VENDOR).decode(),
                  "renderer": GL.glGetString(GL.GL_RENDERER).decode()}), flush=True)
"""


def probe_egl(overrides):
    env = dict(os.environ)
    for key, value in overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    try:
        result = subprocess.run([sys.executable, "-c", _EGL_PROBE], env=env, capture_output=True, text=True,
                                timeout=20)
    except subprocess.TimeoutExpired:
        return {"error": "EGL probe timed out"}
    details = {}
    for line in result.stdout.splitlines():
        if line.startswith("{"):
            details.update(json.loads(line))
    if result.returncode:
        stderr = result.stderr.split("Exception ignored in:", 1)[0].strip()
        details["error"] = stderr.splitlines()[-1] if stderr else (
            f"EGL probe exited with code {result.returncode}")
    return details


def gpu_renderer(folder):
    # EGL and CUDA device enumeration can differ. The single-GPU render subprocess needs no CUDA filter.
    settings = dict(MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=None, CUDA_VISIBLE_DEVICES=None,
                    LIBGL_ALWAYS_SOFTWARE=None, __EGL_VENDOR_LIBRARY_FILENAMES=None)
    probe = probe_egl(settings)
    if "nvidia" not in probe.get("vendor", "").lower() and probe.get("libEGL_nvidia") == "loadable":
        # The driver can be mounted without its GLVND manifest, or Mesa can enumerate first.
        manifest = Path(folder) / "10_nvidia.json"
        manifest.write_text(json.dumps({"file_format_version": "1.0.0",
                                        "ICD": {"library_path": "libEGL_nvidia.so.0"}}))
        settings["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(manifest)
        probe = probe_egl(settings)
    if "nvidia" in probe.get("vendor", "").lower() and "error" not in probe:
        return settings, probe
    settings.update(LIBGL_ALWAYS_SOFTWARE="1", __EGL_VENDOR_LIBRARY_FILENAMES=MESA_VENDOR)
    software = probe_egl(settings)
    if "error" in software or "llvmpipe" not in software.get("renderer", "").lower():
        raise RuntimeError(f"NVIDIA EGL and llvmpipe probes failed: {probe!r}, {software!r}")
    return settings, {**software, "hardware_probe": probe}


def _rollout_runtime(config, folder):
    from core.rollout import setup_threads

    os.environ["LP_NUM_THREADS"] = str(config.mesa_threads)
    policy_threads = max(1, min(4, int(config.cpu) - config.num_envs)) if config.num_envs > 1 else config.mesa_threads
    setup_threads(1 if config.gpu else policy_threads)
    software_renderer = {"renderer": "llvmpipe" if os.environ.get("MUJOCO_GL", "egl") == "egl" else "osmesa"}
    if config.gpu:
        settings, renderer = gpu_renderer(folder)
        print(f"MuJoCo EGL probe {json.dumps(renderer)}", flush=True)
        return "cuda", settings, renderer
    return "cpu", None, software_renderer


def rollout_shard(policy_spec, jobs, record, success_only=False, config=RolloutConfig(), behavior_sha256=None,
                  mounted_sha256=None, entry_key=None, source_files=None):
    if source_files is not None:
        pin_stage2_cpu_env()
    entries = claim_stage2_entry(entry_key) if entry_key is not None else None
    start = time.perf_counter()
    if source_files is not None:
        from core.stage_test_evidence import verify_worker_source
        verified = verify_worker_source(source_files)
    from core.rollout import Runner, VectorRunner, rollout_groups, shard_metadata

    if any("group_id" in job for job in jobs):
        rollout_groups(jobs)
    metadata = shard_metadata()
    if entries is not None:
        metadata["worker_entries"] = entries
    if source_files is not None:
        metadata["worker_source_sha256"] = verified
    with tempfile.TemporaryDirectory(prefix="rollout-egl-") as folder:
        device, settings, renderer = _rollout_runtime(config, folder)
        if source_files is not None:
            metadata["cpu_inference"] = stage2_cpu_runtime()
            metadata.update(render_metadata())
        if config.gpu or config.num_envs > 1:
            runner = VectorRunner(policy_spec, device, config.num_envs, render_on_demand=config.render_on_demand,
                                  render_env=settings, base_sha256=behavior_sha256, mounted_sha256=mounted_sha256)
            outputs = list(runner.run_many(jobs, record, success_only))
        else:
            runner = Runner(policy_spec, device, render_on_demand=config.render_on_demand,
                            base_sha256=behavior_sha256, mounted_sha256=mounted_sha256)
            try:
                outputs = [runner.run(job, record, success_only) for job in jobs]
            finally:
                runner.close()
    for row, _, _ in outputs:
        row.update(metadata)
    return outputs, time.perf_counter() - start, renderer


def stage2_attempts(*, create=False):
    return modal.Dict.from_name("microvla-stage2-attempts", create_if_missing=create)


def claim_stage2_entry(key):
    """Count deliveries of one submitted input. A new submission cannot spend its restart slots."""
    attempts = stage2_attempts(create=True)
    # A platform restart belongs to the original call. The exact submission journals
    # also reject repeated keys within a single starmap before dispatch.
    call_id = modal.current_function_call_id()
    if not call_id:
        raise RuntimeError("Missing Stage 2 Modal call identity")
    first = (key, "entry")  # Existing boolean claims cannot authorize a restart.
    if attempts.put(first, call_id, skip_if_exists=True):
        return 1
    if attempts.get(first) != call_id:
        raise RuntimeError("Duplicate Stage 2 submission. The original reservation stays charged.")
    if key[0] not in ("collection", "evaluation", "render-probe", "torch-cpu-probe", "fit", "recap-dense"):
        raise RuntimeError("Unsafe Stage 2 worker re-entry. The original reservation stays charged.")
    for count in range(2, MAX_ENTRIES + 1):
        if attempts.put((key, "entry", count), call_id, skip_if_exists=True):
            return count
    raise RuntimeError(f"Stage 2 worker re-entry exceeds {MAX_ENTRIES} entries. The original reservation stays charged.")


def stage2_shard_entries(outputs):
    """Every episode in a returned shard must report the same delivery count."""
    entries = stage2_worker_entries(outputs[0][0])
    for row, _, _ in outputs:
        if stage2_worker_entries(row) != entries:
            raise ValueError("Invalid Stage 2 worker entry count")
    return entries


def fit_charge_seconds(metrics, seconds, timeout):
    """Only the return is timed. Charge each lost delivery its entire allowance."""
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid Stage 2 fit duration")
    return seconds + (stage2_worker_entries(metrics) - 1) * timeout


def submit_stage2_fit(worker, started, *args):
    from core.stage2_collection import archive_unsent_fit
    from infra import stage2_host
    from infra.spend import assert_no_failure

    refused = False
    try:
        try:
            assert_no_failure()
        except Exception:
            refused = True
            archive_unsent_fit(started)
            raise
        else:
            return worker.remote(*args)
    except Exception as exc:
        if not refused:
            stage2_host.client_error(exc)
        raise


def evaluation_shard(arms, bundles, config, source_files=None, entry_key=None):
    if source_files is not None:
        pin_stage2_cpu_env()
    entries = claim_stage2_entry(entry_key) if entry_key is not None else None
    start = time.perf_counter()
    if source_files is not None:
        from core.stage_test_evidence import verify_worker_source
        verified = verify_worker_source(source_files)
    from core.rollout import evaluation_runner

    with tempfile.TemporaryDirectory(prefix="rollout-egl-") as folder:
        device, settings, renderer = _rollout_runtime(config, folder)
        if source_files is not None:
            runtime = stage2_cpu_runtime()
            render = render_metadata()
        sequential = bool(bundles[0][0][1].get("_deployment_metrics"))
        with evaluation_runner(arms, device, config.num_envs, config.render_on_demand, settings,
                               sequential=sequential) as run:
            outputs = list(run(bundles))
        if bundles[0][0][1].get("_strict_diagnostic"):
            from core.stage2_diagnostic import exercise

            if source_files is None or entry_key is None:
                raise ValueError("Strict diagnostic requires a verified Stage 2 evaluation worker")
            first = outputs[0][0]
            first["strict_diagnostic"], first["_diagnostic_video"] = exercise(
                first["shard_id"], _worker_signature(config), verified)
    elapsed = time.perf_counter() - start
    if entries is not None:
        for row, _, _ in outputs:
            row["worker_entries"] = entries
    if source_files is not None:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for row, _, _ in outputs:
            row["worker_source_sha256"] = verified
            row["cpu_inference"] = runtime
            row.update(render)
            row.update(worker_peak_rss_kib=peak, worker_elapsed_s=elapsed)
    return outputs, elapsed, renderer


def stage2_dense_worker(settings, name, gpu, has_rollouts, has_demos):
    # modal_posttrain imports Torch at module scope. Load it only after admission.
    pin_stage2_cpu_env()
    entries = claim_stage2_entry(tuple(settings["worker_entry"]))
    from core.stage_test_evidence import verify_worker_source

    verified = verify_worker_source(settings["source_files"])
    from infra.modal_posttrain import _train_on_gpu

    return _train_on_gpu(settings, name, gpu, has_rollouts, has_demos, check=False,
                         metrics=dict(worker_source_sha256=verified, worker_entries=entries,
                                      cpu_inference=stage2_cpu_runtime()))


def rollout_function(remote_app, root, checkpoint, config, noise_checkpoint=None, *,
                     max_containers=DEFAULT_MAX_CONTAINERS, worker=rollout_shard, files=(), timeout=ROLLOUT_TIMEOUT,
                     source_files=None):
    from infra import stage2_host

    return remote_app.function(image=image_for(root, checkpoint, config, noise_checkpoint, files=files,
                                               source_files=source_files),
                               cpu=config.cpu, memory=config.memory,
                               gpu=config.gpu, timeout=timeout, serialized=True,
                               single_use_containers=True, max_containers=max_containers)(stage2_host.protect_worker(worker))


def slim_weights(ckpt):
    return dict(phase="train", model={**ckpt["model"], **(ckpt.get("ema") or {})},
                config=ckpt["config"], norm=ckpt["norm"], tokenizer=ckpt["tokenizer"])


def slim_checkpoint(source, target):
    import torch
    from core.policies import read_tiny

    ckpt, digest = read_tiny(source)
    torch.save(slim_weights(ckpt), target)
    return digest


def _worker_signature(config):
    return dict(asdict(config), mujoco_gl="egl" if config.gpu else os.environ.get("MUJOCO_GL", "egl"))


def _mount_policies(specs, folder, *, original=False):
    from core.policies import TINY_SPECS, checkpoint_digest, dsrl_digest, dsrl_paths, tiny_policy_spec, tiny_spec_parts

    arms, digests, bases, files = {}, {}, {}, []
    for spec in specs:
        if spec.startswith("dsrl:"):
            source, noise_source = dsrl_paths(spec)
            kind, beta = "tiny", None
        elif spec.startswith(TINY_SPECS):
            kind, source, beta = tiny_spec_parts(spec)
            noise_source = None
        else:
            raise ValueError("Modal rollout supports TinyVLA checkpoints")
        if source not in bases:
            name = f"tiny-{len(bases)}.pt"
            target, mounted = folder / name, f"/checkpoints/{name}"
            if original:
                target, digest = source, checkpoint_digest(source)
            else:
                digest = slim_checkpoint(source, target)
            bases[source] = mounted, digest, digest if original else checkpoint_digest(target)
            files.append((target, mounted))
        mounted, base_digest, mounted_digest = bases[source]
        worker_spec, digest = tiny_policy_spec(kind, mounted, beta), base_digest
        if noise_source is not None:
            name = f"noise-{len(arms)}.pt"
            target, mounted = folder / name, f"/checkpoints/{name}"
            shutil.copyfile(noise_source, target)
            files.append((target, mounted))
            worker_spec = f"dsrl:{worker_spec}@{mounted}"
            digest = dsrl_digest(base_digest, checkpoint_digest(target))
        if original and noise_source is not None:
            raise ValueError("Stage 2 original mounts require one checkpoint per policy")
        arms[spec], digests[spec] = (worker_spec, base_digest, mounted_digest), digest
    return arms, digests, files


def _collect_waves(results, shards, build, policies, config, quiet, spend_cap, max_containers,
                   timeout=ROLLOUT_TIMEOUT, *, audit_video_keys=frozenset(), failure_video_keys=frozenset(),
                   exact=None, source_sha256=None):
    from core.rollout import job_key
    from infra import stage2_host
    from infra.spend import MARGIN, assert_no_failure, reserve, stage_app_name, stage_step

    signature = _worker_signature(config)
    start = time.perf_counter()
    seconds, episodes = 0., 0
    total = sum(len(keys) for _, keys in shards)
    for wave in itertools.batched(shards, max_containers):
        calls, keys = zip(*wave)
        pending = set().union(*keys)
        expected_episodes = len(pending)
        wave_seconds, returned = 0., 0
        estimated = max(rollout_reservation(config, len(wave), timeout), rollout_charge(config, [], expected_episodes))
        audit_seconds = len(pending.intersection(audit_video_keys | failure_video_keys)) * AUDIT_RECORDING_SECONDS_PER_EPISODE
        estimated += MARGIN * audit_seconds * config.hourly_cost / 3600
        remote_app = modal.App(stage_app_name("microvla-rl"))
        remote = build(remote_app)
        with reserve(spend_cap, estimated, app_name=remote_app.name) as receipt:
            with (nullcontext() if quiet else modal.enable_output()), stage2_host.run(receipt, remote_app), stage_step():
                assert_no_failure()
                journaled = []
                try:
                    if exact is not None:
                        for group_keys in keys:
                            exact.submit(group_keys)
                            journaled.append(group_keys)
                except Exception:
                    if journaled:
                        exact.unsent(journaled)
                    raise
                refused = False
                try:
                    try:
                        assert_no_failure()
                    except Exception:
                        refused = True
                        if journaled:
                            exact.unsent(journaled)
                        raise
                    else:
                        responses = remote.starmap(calls, order_outputs=False)
                except Exception as exc:
                    if not refused:
                        stage2_host.client_error(exc, exact, keys, pending)
                    raise
                for outputs, duration, renderer in stage2_host.responses(responses, exact, keys, pending):
                    if not outputs:
                        if exact is not None:
                            exact.invalidate("Empty training worker return")
                        raise RuntimeError("Modal returned an empty rollout shard")
                    # Only the returning entry is timed. Estimate each delivery at that
                    # duration without changing measured latencies.
                    estimated_seconds = duration * (stage2_shard_entries(outputs) if exact is not None else 1)
                    returned += 1
                    wave_seconds += estimated_seconds
                    if exact is not None:
                        # Record cumulative cost so an interrupted wave retains any overrun.
                        receipt(wave_seconds * config.hourly_cost / 3600)
                    seconds += estimated_seconds
                    share = estimated_seconds * config.hourly_cost / (3600 * len(outputs))
                    arm_seconds = sum(row.get("worker_arm_seconds", 0.) for row, _, _ in outputs)
                    for row, trajectory, video in outputs:
                        if source_sha256 is not None and row.get("worker_source_sha256") != source_sha256:
                            raise ValueError("Stage 2 rollout worker source disagrees with preflight")
                        spec, digest = policies[row["policy_spec"]]
                        if row["checkpoint_sha256"] != digest:
                            raise ValueError("Rollout worker checkpoint disagrees with the submitted policy")
                        key = job_key(spec, row)
                        if key not in pending:
                            if exact is not None:
                                exact.invalidate("Unexpected or duplicate training worker return")
                            raise RuntimeError(f"Unexpected or duplicate Modal rollout result for {key}")
                        if key in audit_video_keys or (key in failure_video_keys and not row["success"]):
                            if not video:
                                raise RuntimeError(f"Modal returned no in-run audit video for {key}")
                            row["video_sha256"] = sha256(video).hexdigest()
                        pending.remove(key)
                        prior = results.rows.get(key, {})
                        row.update(policy_spec=spec, modal_renderer=renderer, modal_worker=signature,
                                   modal_cost=prior.get("modal_cost", 0.) + share)
                        if "deployment" in row:
                            row["deployment"]["allocated_worker_seconds"] = duration * row["worker_arm_seconds"] / arm_seconds
                    if exact is not None:
                        exact.receive(results, outputs)
                    for index, (row, trajectory, video) in enumerate(outputs):
                        if exact is not None:
                            # Exercise interrupted publication in the production smoke.
                            if not getattr(exact, "smoke", False) or index == 0:
                                results.commit(row)
                        else:
                            results.commit(row, trajectory, video)
                        episodes += 1
                        if not quiet:
                            print(f"{episodes}/{total} episodes", flush=True)
                if pending or returned != len(wave):
                    raise RuntimeError("Modal returned an incomplete rollout wave")
            receipt.succeeded(wave_seconds * config.hourly_cost / 3600)
    if not quiet:
        throughput = 60 * episodes / (time.perf_counter() - start)
        print(f"{episodes} episodes, {throughput:.2f} episodes/min, "
              f"estimated compute ${seconds * config.hourly_cost / 3600:.4f}", flush=True)


def collect_modal(results, spec, jobs, record=False, success_only=False, shard_size=10, *, quiet=False,
                  config=RolloutConfig(), spend_cap=DEFAULT_CAP, max_containers=DEFAULT_MAX_CONTAINERS,
                  original=False, expected_sha256=None, exact=None, source_files=None):
    from core.policies import RECAP_SPECS, TINY_SPECS, tiny_policy_spec, tiny_spec_parts
    from core.rollout import job_key, rollout_groups, same_shard
    from core.stage_test_evidence import source_tree_hash
    from infra import stage2_host

    source_sha256 = source_tree_hash(manifest=source_files) if source_files is not None else None

    if not spec.startswith((*TINY_SPECS, "dsrl:")):
        raise ValueError("Modal rollout supports TinyVLA checkpoints")
    if spec.startswith(RECAP_SPECS):
        spec = tiny_policy_spec(*tiny_spec_parts(spec))
    if min(shard_size, max_containers) < 1:
        raise ValueError("Shard size and maximum containers must be positive")
    signature = _worker_signature(config)
    if exact is not None:
        if not source_files:
            raise ValueError("Stage 2 collection claims require the approved source manifest")
        exact.recover(results)
    for job in jobs:
        row = results.rows.get(job_key(spec, job))
        if row is not None:
            if source_sha256 is not None and row.get("worker_source_sha256") != source_sha256:
                raise ValueError("Cached Stage 2 rollout source disagrees with preflight")
            worker = row.get("modal_worker")
            legacy = worker is None and not ("group_id" in job or job.get("verify_reset"))
            if not legacy and worker != signature:
                raise ValueError("Cached Modal rollout uses a different or unverified worker configuration")
    pending = list(results.pending(spec, jobs, record, success_only))
    if any("group_id" in job for job in jobs):
        pending_keys = {job_key(spec, job) for job in pending}
        groups = []
        for group in rollout_groups(jobs):
            keys = [job_key(spec, job) for job in group]
            if pending_keys.intersection(keys) or not same_shard([results.rows.get(key, {}) for key in keys]):
                groups.append(group)
        chunks = ([job for group in batch for job in group]
                  for batch in itertools.batched(groups, max(1, shard_size // 4)))
    else:
        chunks = itertools.batched(pending, shard_size)
    chunks = list(chunks)
    if not chunks:
        return
    with tempfile.TemporaryDirectory(prefix=f"microvla-modal-host-{stage2_host.number()}-") as folder:
        arms, digests, files = (_mount_policies([spec], Path(folder), original=True) if original
                                else _mount_policies([spec], Path(folder)))
        worker_spec, base_digest, mounted_digest = arms[spec]
        if original and base_digest != expected_sha256:
            raise ValueError("Stage 2 collection mount disagrees with the admitted checkpoint")

        def build(remote_app):
            return rollout_function(remote_app, microvla_root(), None, config, max_containers=max_containers, files=files,
                                    source_files=source_files)

        shards = []
        for chunk in chunks:
            keys = {job_key(spec, job) for job in chunk}
            call = (worker_spec, chunk, record, success_only, config, base_digest, mounted_digest)
            if exact is not None:
                if len(keys) != 4:
                    raise ValueError("Stage 2 training submits exactly one four-episode group per call")
                submitted, _ = exact.paths(keys)
                call += (stage2_host.scope_key(("collection", source_sha256, str(submitted))),)
            if source_files is not None:
                if exact is None:
                    call += (None,)
                call += (source_files,)
            shards.append((call, keys))
        failure_video_keys = {job_key(spec, job) for job in jobs if job.get("_failure_video")}
        _collect_waves(results, shards, build, {worker_spec: (spec, digests[spec])},
                       config, quiet, spend_cap, max_containers, failure_video_keys=failure_video_keys, exact=exact,
                       source_sha256=source_sha256)


def collect_evaluation_modal(results, bundles, shard_size, *, config=RolloutConfig(),
                             spend_cap=DEFAULT_CAP, max_containers=DEFAULT_MAX_CONTAINERS, stage=False,
                             original=False, expected_digests=None, source_files=None, exact=None, probe_timeout=None):
    from core.rollout import job_key, pending_evaluation
    from core.stage_test_evidence import source_tree_hash
    from infra import stage2_host

    source_sha256 = source_tree_hash(manifest=source_files) if source_files is not None else None

    if min(shard_size, max_containers) < 1:
        raise ValueError("Shard size and maximum containers must be positive")
    # Keep a whole start together. Up to 50 episodes share the worker, including the video allowance.
    timeout = STAGE_EVALUATION_TIMEOUT if stage else ROLLOUT_TIMEOUT
    if probe_timeout is not None:
        if (not stage or exact is not None or not source_files or type(probe_timeout) is not int
                or not 0 < probe_timeout <= timeout):
            raise ValueError("Invalid Stage 2 probe timeout")
        timeout = probe_timeout
    if stage:
        shard_size = 1
    if source_sha256 is not None and any(row.get("worker_source_sha256") != source_sha256
                                         for row in results.rows.values()):
        raise ValueError("Cached Stage 2 evaluation source disagrees with preflight")
    pending = list(pending_evaluation(results, bundles, _worker_signature(config)))
    if exact is not None and any(job_key(spec, job) in results.rows for bundle in pending for spec, job in bundle):
        raise ValueError("Cannot resubmit a committed Stage 2 evaluation start")
    if not pending:
        return
    with tempfile.TemporaryDirectory(prefix=f"microvla-modal-host-{stage2_host.number()}-") as folder:
        specs = dict.fromkeys(spec for spec, _ in pending[0])
        arms, digests, files = (_mount_policies(specs, Path(folder), original=True) if original
                                else _mount_policies(specs, Path(folder)))
        if original and digests != expected_digests:
            raise ValueError("Stage 2 evaluation mounts disagree with the admitted checkpoints")

        def build(remote_app):
            return rollout_function(remote_app, microvla_root(), None, config, max_containers=max_containers,
                                    worker=evaluation_shard, files=files, timeout=timeout, source_files=source_files)

        extra = (source_files,) if source_files is not None else ()
        shards = [((arms, chunk, config, *extra), {job_key(spec, job) for bundle in chunk for spec, job in bundle})
                  for chunk in itertools.batched(pending, shard_size)]
        if exact is not None:
            shards = [((*call, stage2_host.scope_key(exact.entry(keys))), keys) for call, keys in shards]
        elif probe_timeout is not None:
            # Only one delivery is budgeted per start. claim_stage2_entry refuses
            # platform restarts for this diagnostic key.
            shards = [((*call, ("probe-practice", folder, i)), keys) for i, (call, keys) in enumerate(shards)]
        audit_video_keys = {job_key(spec, job) for bundle in pending for spec, job in bundle
                            if stage and job.get("video")}
        _collect_waves(results, shards, build, {spec: (spec, digest) for spec, digest in digests.items()},
                       config, False, spend_cap, max_containers, timeout, audit_video_keys=audit_video_keys,
                       source_sha256=source_sha256, exact=exact)


@app.local_entrypoint()
def main(policy: str, out: str, suite: str = "libero_spatial", tasks: str = "0-9",
         inits: str = "bench:0-19", noise_seed: int = 0, shard_size: int = 10,
         record: bool = False, success_only_record: bool = False, smoke: bool = False,
         cpu: float = CPU, memory: int = 0, num_envs: int = 1, gpu: str = "", lp_threads: int = 0,
         render_every_step: bool = False, grpo_pilot: bool = False, record_images: bool = False,
         spend_cap: float = DEFAULT_CAP, max_containers: int = DEFAULT_MAX_CONTAINERS,
         sde_sigma_scale: float = .3, sde_times: str = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9"):
    from core.stage2_layout import check_destination

    check_destination(out)
    record = record or record_images
    if success_only_record and not record:
        raise ValueError("Combine --success-only-record with --record")
    # The modal CLI may start in its own venv; import the local model with microVLA's Python packages.
    if modal.is_local():
        root = microvla_root()
        if ".venv" not in sys.prefix:
            site.addsitedir(str(root / ".venv" / "lib" / "python3.12" / "site-packages"))
    from core.rollout import Results, index_range, make_jobs
    from core.policies import RECAP_SPECS, tiny_policy_spec, tiny_spec_parts

    if policy.startswith(RECAP_SPECS):
        policy = tiny_policy_spec(*tiny_spec_parts(policy))

    config = RolloutConfig(cpu, memory or max(MEMORY, num_envs * 2048), num_envs, gpu or None,
                           lp_threads or None, not render_every_step)
    if grpo_pilot:
        from core.protocols import training_jobs, write_manifest

        if smoke or success_only_record or suite != "libero_spatial" or policy.startswith("dsrl:"):
            raise ValueError("The GRPO pilot records all replicas on LIBERO-Spatial")
        from core.policies import sde_indices

        times = [float(t) for t in sde_times.split(",")] if isinstance(sde_times, str) else sde_times
        sde = dict(sigma_scale=sde_sigma_scale, times=times)
        sde_indices(**sde)
        jobs = training_jobs(-1, noise_seed, 1, 1, index_range(tasks), sde=sde)
        record = True
    else:
        jobs = make_jobs(suite, index_range(tasks), inits, noise_seed)
    recorded_jobs = [dict(job, record_images=True) for job in jobs] if record_images else jobs
    with Results(out) as results:
        if grpo_pilot:
            write_manifest(Path(out) / "manifest.json", jobs)
        tick = time.perf_counter()
        collect_modal(results, policy, recorded_jobs[:1] if smoke else recorded_jobs, record, success_only_record, shard_size,
                      config=config, spend_cap=spend_cap, max_containers=max_containers)
        if grpo_pilot:
            from scripts.rl_loop import verify_group_resets
            from core.rollout import atomic_bytes, job_key

            if list(results.pending(policy, recorded_jobs, record=True)):
                raise RuntimeError("Incomplete GRPO pilot")
            rows = [results.rows[job_key(policy, job)] for job in jobs]
            verify_group_resets(jobs, rows)
            cost = sum(row["modal_cost"] for row in rows)
            summary = dict(episodes=len(rows), estimated_modal_cost=cost, estimated_cost_per_episode=cost / len(rows),
                           elapsed_seconds_this_invocation=time.perf_counter() - tick,
                           shard_bytes=sum((results.out / row["trajectory"]).stat().st_size for row in rows),
                           behavior_sha256=rows[0]["checkpoint_sha256"])
            atomic_bytes(results.out / "pilot.json", (json.dumps(summary, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--tasks", default="0-9")
    parser.add_argument("--inits", default="bench:0-19")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=10)
    parser.add_argument("--cpu", type=float, default=CPU)
    parser.add_argument("--memory", type=int, default=0, help="MiB, defaults to sizing by environment count")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--gpu", choices=("T4", "L4"), default="")
    from core.policies import add_sde_args

    add_sde_args(parser)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    parser.add_argument("--max-containers", type=int, default=DEFAULT_MAX_CONTAINERS)
    parser.add_argument("--lp-threads", type=int, default=0, help="llvmpipe threads per simulator")
    for flag in ("record", "record-images", "success-only-record", "smoke", "render-every-step", "grpo-pilot"):
        parser.add_argument(f"--{flag}", action="store_true")
    main(**vars(parser.parse_args()))
