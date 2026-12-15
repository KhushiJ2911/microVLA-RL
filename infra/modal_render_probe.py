"""Paired CPU dispatch probes in a single-use Stage 2 llvmpipe container."""
from contextlib import redirect_stdout
import gc
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from core.common import NUMPY_TARGETS, numpy_limit
from core.stage_test_evidence import ROOT, verify_worker_source
from infra.modal_app import (MESA_VENDOR, RolloutConfig, _rollout_runtime, claim_stage2_entry,
                             pin_stage2_cpu_env, render_metadata, render_settings, stage2_cpu_runtime)


# Keep the rollout image's Mesa settings in all three children.
NUMPY_LIMIT = {"NPY_DISABLE_CPU_FEATURES": NUMPY_TARGETS}
VARIANTS = (
    {},
    NUMPY_LIMIT,
    {
        **NUMPY_LIMIT,
        "OPENCV_CPU_DISABLE": "AVX512_SKX,AVX512_COMMON,AVX512_KNL,AVX512_KNM,AVX512_CNL,AVX512_CLX,AVX512_ICL",
        "MKL_ENABLE_INSTRUCTIONS": "AVX2",
    },
)


def dispatch_env():
    return {key: os.environ[key] for key in VARIANTS[-1] if key in os.environ}


def variant_env(index, baseline, dispatch):
    settings = baseline | VARIANTS[index]
    if index:
        # Use the baseline child's compiled targets, including those absent on
        # this CPU. The feature dictionary also contains non-dispatch names.
        settings["NPY_DISABLE_CPU_FEATURES"] = numpy_limit(dispatch)
    return settings


def numpy_runtime():
    import numpy as np
    from numpy._core._multiarray_umath import __cpu_baseline__, __cpu_dispatch__, __cpu_features__

    with redirect_stdout(StringIO()) as runtime:
        np.show_runtime()
    return dict(version=np.__version__, baseline=__cpu_baseline__, dispatch=__cpu_dispatch__,
                enabled_features=sorted(name for name, enabled in __cpu_features__.items() if enabled),
                show_runtime=runtime.getvalue())


def component_hashes(obs, prefix=""):
    """Hash every raw leaf, retaining camera and state paths in nested observations."""
    from core.rollout import _observation_hash

    hashes = {}
    for key, value in obs.items():
        path = prefix + key
        if isinstance(value, dict):
            hashes.update(component_hashes(value, path + "/"))
        else:
            hashes[path] = _observation_hash({key: value})
    return hashes


def observation_processor(metadata):
    """Borrow v1's exact observe/prepare methods without constructing a model."""
    import torch
    from core.policies import TinyVLA, libero_processors
    from train import Config, TinyPolicy

    config = Config(**metadata["config"])
    settings = SimpleNamespace(chunk_size=config.horizon, max_action_dim=7, n_action_steps=config.horizon,
                               use_visual_memory=False, use_proprioceptive_memory=False)
    pre, _ = libero_processors(settings)

    class PrepareOnly:
        prepare = TinyPolicy.prepare
        model = SimpleNamespace(config=config)
        norm, tok, ablation = metadata["norm"], metadata["tokenizer"], None

        def parameters(self):
            # Upstream prepare() reads the device from its first parameter.
            yield torch.empty(0, device="cpu")

    observer = SimpleNamespace(env_pre=pre, adapter=PrepareOnly())
    return lambda raw, text: TinyVLA.observe(observer, raw, text)


def render(starts, metadata, folder):
    # The parent execs a clean interpreter with the selected env already applied.
    from core import envs
    from core.rollout import _Episode, _observation_hash, host_cpu
    import torch

    config = RolloutConfig()
    _rollout_runtime(config, folder)
    stage2_cpu_runtime(probe_baseline="NPY_DISABLE_CPU_FEATURES" not in os.environ)
    observe = observation_processor(metadata)
    rows = []
    with torch.inference_mode():
        for job in starts:
            env = envs.make_env(job["suite"], job["task_id"])
            try:
                episode = _Episode(env, job, n_exec=5, render_on_demand=config.render_on_demand)
                if not rows:
                    from OpenGL import GL

                    renderer = GL.glGetString(GL.GL_RENDERER)
                    version = GL.glGetString(GL.GL_VERSION)
                    if not renderer or b"llvmpipe" not in renderer.lower() or not version or b"Mesa" not in version:
                        raise RuntimeError(f"Expected current Mesa llvmpipe context, got {renderer!r}, {version!r}")
                components = component_hashes(episode.obs)
                prepared = observe(episode.obs, episode.text)
                rows.append(dict(task_id=job["task_id"], reset_seed=job["reset_seed"],
                                 raw_components_sha256=components,
                                 settled_pose_sha256=episode.pose_hash, settled_obs_sha256=_observation_hash(prepared)))
                del episode
            finally:
                env.close()
                del env
                gc.collect()
    return dict(host_cpu=host_cpu(include_flags=True), renderer=renderer.decode(), gl_version=version.decode(),
                env=render_settings(), dispatch_env=dispatch_env(), numpy=numpy_runtime(), rows=rows)


def probe_worker(index, run_id, starts, metadata, source_files):
    pin_stage2_cpu_env()
    started = time.perf_counter()
    # Refuse platform redelivery before doing any work on a replacement host.
    claim_stage2_entry(("render-probe", run_id, index))
    source = verify_worker_source(source_files)
    if (os.environ.get("MUJOCO_GL") != "egl" or os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1"
            or os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES") != MESA_VENDOR):
        raise RuntimeError("Render probe requires Stage 2 software EGL")
    baseline = render_metadata()["effective_render_env"]
    inherited = dispatch_env()
    inherited.pop("NPY_DISABLE_CPU_FEATURES", None)
    results = []
    for variant in range(len(VARIANTS)):
        dispatch = results[0]["numpy"]["dispatch"] if results else ()
        settings = variant_env(variant, inherited, dispatch)
        env = os.environ.copy()
        env.pop("NPY_DISABLE_CPU_FEATURES", None)
        env.update(settings)
        # Set dispatch controls before any native imports in a fresh interpreter.
        with TemporaryDirectory(prefix="render-probe-") as folder:
            env["MESA_SHADER_CACHE_DIR"] = folder
            env["PYTHONPATH"] = os.pathsep.join(sys.path)
            output = Path(folder) / "result.json"
            child = subprocess.run([sys.executable, "-m", "infra.modal_render_probe", str(output)],
                                   cwd=ROOT, env=env, input=json.dumps([starts, metadata]), text=True,
                                   capture_output=True)
            if child.returncode or not output.is_file():
                raise RuntimeError(f"Render worker {index}, variant {variant} failed ({child.returncode}): "
                                   f"{child.stdout[-500:]} {child.stderr[-2000:]}")
            result = json.loads(output.read_bytes())
            if result["env"] != baseline or result["dispatch_env"] != settings:
                raise RuntimeError(f"Unexpected probe environment for worker {index}, variant {variant}")
            results.append(result)
    return dict(index=index, source_sha256=source, variants=results, seconds=time.perf_counter() - started)


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    destination.write_text(json.dumps(render(*json.load(sys.stdin), destination.parent)))
