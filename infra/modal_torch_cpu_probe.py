"""Trace four fresh CPU replay interpreters on one Stage 2 host."""
from collections import Counter
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from core.stage_test_evidence import ROOT, verify_worker_source
from infra.modal_app import (STAGE2_CPU_ENV, RolloutConfig, _cpu_runtime, _rollout_runtime,
                             claim_stage2_entry, pin_stage2_cpu_env)
from infra.modal_stage2 import ASSETS


K = 16
FIELDS = ("features", "base_prefix", "commands")
RESTARTS = {"collector": 6, "l4": 1}
GLIBC = {"GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX512F,-AVX512CD,-AVX512BW,-AVX512DQ,-AVX512VL,"
                           "-AVX512_VNNI,-AVX512_BF16,-AVX512_FP16"}
# Environment overrides and the expected torch.backends.mkldnn.enabled value.
VARIANTS = ((dict(MKL_CBWR="AVX2"), True), (dict(MKL_CBWR="COMPATIBLE"), True),
            (dict(MKL_CBWR="COMPATIBLE"), False), (dict(MKL_CBWR="SSE4_2"), False))


def claim_probe(run_id, role, index):
    from infra.modal_app import stage2_attempts

    entries = claim_stage2_entry(("torch-cpu-probe", run_id, role, index))
    if entries > 1:
        # The per-input entry limit alone would let every worker spend two more
        # timeouts. Admit redeliveries only against the role's shared reserve.
        attempts = stage2_attempts()
        for slot in range(RESTARTS[role]):
            key = ("torch-cpu-probe-restart", run_id, role, slot)
            if attempts.put(key, (index, entries), skip_if_exists=True):
                break
        else:
            raise RuntimeError(f"Exhausted {role} Torch probe restart budget")
    return entries


class StageTrace:
    """One singleton forward, retaining only metadata and digests, never activations."""

    def __init__(self):
        self.calls = Counter()
        self.metadata = []
        self.stages = []

    def record(self, name, value, module_name=None, module_type=None):
        import torch

        if value is None:
            return
        if isinstance(value, (tuple, list, dict)):
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for key, item in items:
                self.record(f"{name}[{key}]", item, module_name, module_type)
            return
        dtype = str(value.dtype)
        if isinstance(value, torch.Tensor):
            # Hash logical C-order bytes even for transposes and dtypes NumPy cannot represent.
            data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        else:
            data = value.tobytes()
        self.metadata.append(dict(name=name, module_name=module_name, module_type=module_type, dtype=dtype))
        self.stages.append((name, sha256(data).hexdigest()))

    def hook(self, name, module, args, output):
        self.calls[name] += 1
        self.record(f"{name}#{self.calls[name]}", output, name, type(module).__name__)

    def attach(self, model, stack):
        # Include composite modules (notably self_attn, vision blocks and JointBlock)
        # as well as leaves. The same JointBlock runs for prefix and every velocity.
        for name, module in model.named_modules():
            if name:
                stack.enter_context(module.register_forward_hook(partial(self.hook, name)))


def replay_rows(inputs):
    import torch
    from core.rollout import edit_draw, edit_seed
    from core.stage2_euler_data import OBS
    from methods.stage2_euler_train import base_draw, euler_audit_indices, prepare_euler_replay

    v1, gate, policy, replay = prepare_euler_replay(inputs, ASSETS)
    if policy.device.type != "cpu" or v1.device.type != "cpu":
        raise RuntimeError("Torch probe requires CPU inference")
    indices = euler_audit_indices(replay, inputs["config"])[:K]
    rows, metadata = [], None
    # Match replay_compatibility's singleton forward, including its keyed draws.
    # Hash the full returned commands, before trimming to the executed prefix.
    with torch.inference_mode():
        for index, (row, _) in zip(indices, replay.rows(indices), strict=True):
            task, seed = int(row["task_id"]), int(row["chunk_seed"])
            trace = StageTrace()
            obs = {key: row[key] for key in OBS}
            for key, value in obs.items():
                trace.record(f"raw.{key}", value)
            batch = policy.collate([obs])
            for key in OBS:
                trace.record(f"collated.{key}", batch[key])
            eps = base_draw(policy, seed)
            eta = edit_draw(edit_seed(seed))
            with ExitStack() as stack:
                trace.attach(policy.base.model, stack)
                _, commands, transition = policy.act(batch, noise=eps, task_ids=[task], edit_noise=eta, record=True)
            trace.record("features", transition["features"][0])
            trace.record("base_prefix", transition["base_prefix"][0])
            trace.record("commands", commands[0])
            if metadata is None:
                metadata = trace.metadata
            elif trace.metadata != metadata:
                raise RuntimeError(f"Torch stage order, module or dtype changed at replay index {index}")
            rows.append(dict(index=int(index), task_id=task, chunk_seed=seed,
                             stages=trace.stages, sha256=dict(trace.stages[-len(FIELDS):])))
    return rows, metadata


def run_variant(role, variant, inputs, folder, record_config):
    # Dispatch variables were set by the parent before this interpreter started.
    import torch

    overrides, mkldnn = VARIANTS[variant]
    if not mkldnn:
        torch.backends.mkldnn.enabled = False
    from core.rollout import host_cpu, setup_threads

    if role == "collector":
        _rollout_runtime(RolloutConfig(), folder)
    runtime = _cpu_runtime(STAGE2_CPU_ENV | overrides)
    if role == "l4":
        setup_threads(2)
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    if (role == "l4" and "L4" not in (gpu or "")) or (role == "collector" and gpu is not None):
        raise RuntimeError(f"Unexpected GPU for {role}: {gpu}")
    rows, metadata = replay_rows(inputs)
    runtime.update(cpu_capability=torch.backends.cpu.get_cpu_capability(), mkldnn=torch.backends.mkldnn.enabled)
    result = dict(variant=variant, host_cpu=host_cpu(include_flags=True), gpu=gpu, runtime=runtime,
                  stage_metadata=metadata, rows=rows)
    if record_config:
        result["torch_config"] = torch.__config__.show()
    return result


def probe_worker(role, index, run_id, inputs, source_files):
    started = time.perf_counter()
    pin_stage2_cpu_env()
    entries = claim_probe(run_id, role, index)
    source = verify_worker_source(source_files)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    for key in ("GLIBC_TUNABLES", "MKL_ENABLE_INSTRUCTIONS", "MKL_DEBUG_CPU_TYPE"):
        env.pop(key, None)
    variants = []
    for i, (overrides, _) in enumerate(VARIANTS):
        with TemporaryDirectory(prefix="torch-cpu-probe-") as folder:
            output = Path(folder) / "result.json"
            record_config = (role, index, i) == ("collector", 0, 0)
            child = subprocess.run([sys.executable, "-m", "infra.modal_torch_cpu_probe", str(output)],
                                   cwd=ROOT, env=env | overrides, capture_output=True, text=True,
                                   input=json.dumps([role, i, inputs, record_config], allow_nan=False))
            if child.returncode or not output.is_file():
                raise RuntimeError(f"Torch probe {role} {index}, variant {i} failed ({child.returncode}): "
                                   f"{child.stdout[-500:]} {child.stderr[-2000:]}")
            variants.append(json.loads(output.read_bytes()))
    return dict(role=role, index=index, worker_entries=entries, source_sha256=source,
                variants=variants, seconds=time.perf_counter() - started)


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    role, variant, inputs, record_config = json.load(sys.stdin)
    result = run_variant(role, variant, inputs, destination.parent, record_config)
    destination.write_text(json.dumps(result, allow_nan=False))
