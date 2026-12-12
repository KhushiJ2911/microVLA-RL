"""One paired llvmpipe experiment per single-use Stage 2 CPU container."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from core.stage_test_evidence import ROOT, verify_worker_source
from infra.modal_app import (MESA_VENDOR, RolloutConfig, _rollout_runtime, claim_stage2_entry,
                             pin_stage2_cpu_env, render_metadata, render_settings, stage2_cpu_runtime)


# Baseline inherits the actual rollout image. The other variants replace both
# knobs, including the old GALLIUM_OVERRIDE_CPU_CAPS=avx on width-only runs.
VARIANTS = (None, {"LP_NATIVE_VECTOR_WIDTH": "128"}, {"LP_NATIVE_VECTOR_WIDTH": "256"},
            {"LP_NATIVE_VECTOR_WIDTH": "128", "GALLIUM_OVERRIDE_CPU_CAPS": "sse4.1"})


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
    stage2_cpu_runtime()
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
                prepared = observe(episode.obs, episode.text)
                rows.append(dict(task_id=job["task_id"], reset_seed=job["reset_seed"],
                                 settled_pose_sha256=episode.pose_hash, settled_obs_sha256=_observation_hash(prepared)))
                del episode
            finally:
                env.close()
                del env
                gc.collect()
    return dict(host_cpu=host_cpu(include_flags=True), renderer=renderer.decode(), gl_version=version.decode(),
                env=render_settings(), rows=rows)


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
    results = []
    for variant, settings in enumerate(VARIANTS):
        env = os.environ.copy()
        if settings is not None:
            for key in baseline:
                env.pop(key, None)
            env.update(settings)
        # llvmpipe caches dispatch state at initialization. Never switch variants
        # inside a live EGL process or share a shader cache between variants.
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
            if result["env"] != (baseline if settings is None else settings):
                raise RuntimeError(f"Unexpected renderer environment for worker {index}, variant {variant}")
            results.append(result)
    return dict(index=index, source_sha256=source, variants=results, seconds=time.perf_counter() - started)


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    destination.write_text(json.dumps(render(*json.load(sys.stdin), destination.parent)))
