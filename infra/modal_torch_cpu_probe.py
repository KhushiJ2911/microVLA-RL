"""Pair five fresh CPU replay interpreters on one Stage 2 host."""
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
STRICT = {"MKL_CBWR": "AVX2,STRICT"}
LIMIT = dict(STRICT, MKL_ENABLE_INSTRUCTIONS="AVX2", MKL_DEBUG_CPU_TYPE="5")
# Environment overrides and the expected torch.backends.mkldnn.enabled value.
VARIANTS = (({}, True), (STRICT, True), (LIMIT, True), (LIMIT, False),
            (dict(LIMIT, ATEN_CPU_CAPABILITY="default"), False))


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


def replay_rows(inputs):
    import torch
    from core.rollout import edit_draw, edit_seed
    from core.stage2_euler_data import OBS
    from methods.stage2_euler_train import base_draw, euler_audit_indices, prepare_euler_replay

    v1, gate, policy, replay = prepare_euler_replay(inputs, ASSETS)
    if policy.device.type != "cpu" or v1.device.type != "cpu":
        raise RuntimeError("Torch probe requires CPU inference")
    indices = euler_audit_indices(replay, inputs["config"])[:K]
    rows = []
    # Match replay_compatibility's singleton forward, including its keyed draws.
    # Hash the full returned commands, before trimming to the executed prefix.
    with torch.inference_mode():
        for index, (row, _) in zip(indices, replay.rows(indices), strict=True):
            task, seed = int(row["task_id"]), int(row["chunk_seed"])
            batch = policy.collate([{key: row[key] for key in OBS}])
            eps = base_draw(policy, seed)
            eta = edit_draw(edit_seed(seed))
            _, commands, transition = policy.act(batch, noise=eps, task_ids=[task], edit_noise=eta, record=True)
            values = dict(features=transition["features"][0].numpy(), base_prefix=transition["base_prefix"][0].numpy(),
                          commands=commands[0])
            rows.append(dict(index=int(index), task_id=task, chunk_seed=seed,
                             sha256={key: sha256(value.tobytes()).hexdigest() for key, value in values.items()}))
    return rows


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
    rows = replay_rows(inputs)
    runtime.update(cpu_capability=torch.backends.cpu.get_cpu_capability(), mkldnn=torch.backends.mkldnn.enabled)
    result = dict(variant=variant, host_cpu=host_cpu(include_flags=True), gpu=gpu, runtime=runtime, rows=rows)
    if record_config:
        result["torch_config"] = torch.__config__.show()
    return result


def probe_worker(role, index, run_id, inputs, source_files):
    started = time.perf_counter()
    pin_stage2_cpu_env()
    entries = claim_probe(run_id, role, index)
    source = verify_worker_source(source_files)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    for key in LIMIT.keys() - STAGE2_CPU_ENV.keys():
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
