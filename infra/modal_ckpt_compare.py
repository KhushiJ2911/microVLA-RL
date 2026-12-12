"""Compare saved TinyVLA checkpoints and replay the locked Stage 1 gate on Modal CPU."""
import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from core.common import atomic_write, microvla_root
from infra.modal_app import RolloutConfig, image_for, modal, slim_checkpoint
from infra.spend import MARGIN, assert_no_failure, ledger_path, reserve


ROOT = Path(__file__).resolve().parents[1]
GATE_RECORDING = Path("runs/stage1/gate-decisions")
LOCKS = Path("experiments/05_comparison/stage1/locks")
REMOTE = Path("/ckpt-compare")
APP_NAME = "microvla-ckpt-compare"
CONFIG = RolloutConfig(memory=6144)
TIMEOUT = 5 * 60
METADATA = ("norm", "tokenizer", "config")


def compare_weights(reference, candidate):
    import torch

    tensors = {}
    for name in sorted(reference.keys() | candidate.keys()):
        left, right = reference.get(name), candidate.get(name)
        delta = None
        if left is None:
            status = "only_in_candidate"
        elif right is None:
            status = "only_in_reference"
        elif left.shape != right.shape:
            status = "shape_mismatch"
        else:
            equal = torch.equal(left, right)
            if equal:
                delta = 0.0
            else:
                dtype = torch.complex128 if left.is_complex() or right.is_complex() else torch.float64
                delta = (left.to(dtype) - right.to(dtype)).abs().max().item()
                if not math.isfinite(delta):
                    delta = None
            status = "equal" if equal and left.dtype == right.dtype else "different"
        tensors[name] = dict(status=status, max_abs_diff=delta)
    shared = reference.keys() & candidate.keys()
    return dict(differing_tensors=sum(row["status"] != "equal" for row in tensors.values()),
                differing_shared_tensors=sum(tensors[name]["status"] != "equal" for name in shared), tensors=tensors)


def objects_equal(left, right):
    import torch

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(objects_equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(objects_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    return left == right


def policy_metadata(policy):
    return dict(norm=policy.adapter.norm, tokenizer=policy.adapter.tok, config=vars(policy.model_config))


def describe_checkpoint(raw, deployed, kind, digest):
    def dtypes(weights):
        return {name: str(tensor.dtype) for name, tensor in sorted(weights.items())}

    ema = raw.get("ema")
    return dict(sha256=digest, policy_kind=kind, raw_top_level_keys=sorted(raw),
                raw_model_dtypes=dtypes(raw["model"]), raw_ema_dtypes=None if ema is None else dtypes(ema),
                deployed_dtypes=dtypes(deployed))


def load_checkpoint(path, slim_path):
    import torch

    from core.policies import load_policy, tiny_policy_spec
    from methods.recap_policy import EMBED

    raw = torch.load(path, map_location="cpu", weights_only=True)
    digest = slim_checkpoint(path, slim_path)
    # The pilot used recap: for exports with the learned label embedding.
    kind = "recap" if EMBED in raw["model"] or EMBED in (raw.get("ema") or {}) else "tiny"
    policy = load_policy(tiny_policy_spec(kind, slim_path), "cpu")
    deployed = policy.model.state_dict()
    return raw, policy, deployed, describe_checkpoint(raw, deployed, kind, digest)


def compare_gate(path, base, candidate):
    import torch

    from methods.recap import ActionGates

    gates = ActionGates(path, base, candidate)
    passed = bool(gates.zero_update)
    proposals_equal = actions_equal = passed
    if not passed:
        # A difference in normalized proposals can disappear during action postprocessing.
        reference = gates.actions(base)
        actual = gates.actions(candidate)
        proposals_equal, actions_equal = (
            torch.equal(left.view(torch.uint8), right.view(torch.uint8))
            for left, right in zip(reference, actual, strict=True)
        )
    return dict(zero_update_bit_identical=passed, proposals_bit_identical=proposals_equal,
                actions_bit_identical=actions_equal)


def diagnose(paths):
    start = time.perf_counter()
    from core.policies import checkpoint_digest
    from core.rollout import setup_threads
    from methods.recap import GATE_DECISIONS, GATE_SEED

    setup_threads(CONFIG.mesa_threads)
    gate_pack = REMOTE / "gate-decisions.npz"
    with TemporaryDirectory(prefix="ckpt-compare-") as directory:
        slim = Path(directory) / "deployment.pt"
        base_raw, base_policy, base_weights, base_info = load_checkpoint(paths[0], slim)
        model, ema = base_raw["model"], base_raw.get("ema")
        overlay = {**model, **(ema or {})}
        base_metadata = policy_metadata(base_policy)
        base_info["raw_model_vs_raw_ema"] = None if ema is None else compare_weights(model, ema)
        comparisons = []
        for path in paths[1:]:
            raw, policy, deployed, info = load_checkpoint(path, slim)
            export_model = raw["model"]
            metadata = policy_metadata(policy)
            comparisons.append(dict(
                checkpoint=info,
                deployed_vs_base=compare_weights(base_weights, deployed),
                base_raw_model_vs_export_model=compare_weights(model, export_model),
                base_raw_ema_vs_export_model=None if ema is None else compare_weights(ema, export_model),
                base_ema_overlay_vs_export_model=compare_weights(overlay, export_model),
                raw_metadata_equal={key: objects_equal(base_raw[key], raw[key]) for key in METADATA},
                deployed_metadata_equal={key: objects_equal(base_metadata[key], metadata[key]) for key in METADATA},
                **compare_gate(gate_pack, base_policy, policy),
            ))

    gate = dict(decisions=GATE_DECISIONS, noise_seed=GATE_SEED, pack_sha256=checkpoint_digest(gate_pack))
    report = dict(precision="cpu-fp32", base=base_info, comparisons=comparisons, gate=gate)
    return report, time.perf_counter() - start


def pack_gate(path):
    from core.protocols import read_stage_locks
    from methods.recap import pack_gate_decisions, stage_recording

    locks = read_stage_locks(ROOT / LOCKS)
    episodes, receipt = stage_recording(ROOT / GATE_RECORDING, locks["practice"])
    pack_gate_decisions(episodes, path)
    return receipt["sha256"]


def output_path(parser, requested):
    from core.stage2_layout import check_destination

    check_destination(requested)
    runs = ROOT / "runs"
    stage = ROOT / "runs/stage1"
    if ".." in requested.parts:
        parser.error("--out must not contain '..' path components")
    requested = requested.expanduser().absolute()
    out = requested.parent.resolve() / requested.name
    if (not requested.is_relative_to(runs) or not out.is_relative_to(runs) or out == runs
            or requested.is_relative_to(stage) or out.is_relative_to(stage) or out.is_relative_to(stage.resolve())):
        parser.error("--out must be under the repository's runs/ directory and outside runs/stage1/")
    if os.path.lexists(out):
        parser.error(f"--out must name a new file. {out} already exists.")
    ledger = ledger_path()
    protected = (runs / "ckpt-compare.stop", ledger, ledger.with_suffix(ledger.suffix + ".lock"))
    if out in {path.resolve() for path in protected}:
        parser.error("--out must be separate from the diagnostic stop file and spend ledger")
    return out


def print_report(report):
    def count(comparison):
        return "n/a" if comparison is None else str(comparison["differing_tensors"])

    print(f"Base  {report['base']['path']}")
    columns = ("Deployed", "Raw model", "Raw EMA", "EMA overlay", "Norm", "Tokenizer", "Config", "Action bits", "Gate")
    comparisons = report["comparisons"]
    width = max(len("Checkpoint"), *(len(row["checkpoint"]["path"]) for row in comparisons))
    print(f"{'Checkpoint':<{width}}  " + "  ".join(columns))
    for row in comparisons:
        metadata = row["deployed_metadata_equal"]
        values = [count(row[key]) for key in ("deployed_vs_base", "base_raw_model_vs_export_model",
                                              "base_raw_ema_vs_export_model", "base_ema_overlay_vs_export_model")]
        values.extend("same" if metadata[key] else "diff" for key in METADATA)
        values.extend(("same" if row["actions_bit_identical"] else "diff",
                       "pass" if row["zero_update_bit_identical"] else "fail"))
        cells = "  ".join(f"{value:>{len(column)}}" for column, value in zip(columns, values, strict=True))
        print(f"{row['checkpoint']['path']:<{width}}  {cells}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--base", required=True, type=Path, help="original v1 checkpoint path")
    parser.add_argument("--other", required=True, type=Path, nargs="+", action="extend", help="checkpoint paths to compare")
    parser.add_argument("--out", required=True, type=Path, help="new report under runs/ and outside runs/stage1/")
    parser.add_argument("--spend-cap", required=True, type=float, help="cumulative Modal compute cap in USD")
    args = parser.parse_args(argv)
    out = output_path(parser, args.out)
    paths = [args.base, *args.other]
    sources = [path.expanduser().resolve() for path in paths]
    for source in sources:
        if not source.is_file():
            parser.error(f"expected a checkpoint file at {source}")

    # This standalone comparison can inspect a failed Stage 1 run without changing its stop marker.
    stop = ROOT / "runs/ckpt-compare.stop"
    with (patch.dict(os.environ, {"MICROVLA_STAGE1_FAILURE": str(stop)}),
          TemporaryDirectory(prefix="ckpt-compare-") as directory):
        gate = Path(directory) / "gate-decisions.npz"
        recording_digest = pack_gate(gate)
        remote_paths = [str(REMOTE / f"checkpoint-{index}.pt") for index in range(len(sources))]
        files = [(gate, str(REMOTE / gate.name)), *zip(sources, remote_paths, strict=True)]
        image = (image_for(microvla_root(), None, CONFIG, files=files)
                 .add_local_python_source("infra.modal_ckpt_compare", "core.protocols", "core.replay", "core.value",
                                          "methods.recap", "methods.rft"))
        app = modal.App(APP_NAME)
        worker = app.function(image=image, cpu=CONFIG.cpu, memory=CONFIG.memory, timeout=TIMEOUT,
                              serialized=True, max_containers=1, retries=0)(diagnose)
        rate = CONFIG.hourly_cost / 3600
        with reserve(args.spend_cap, TIMEOUT * rate * MARGIN, app_name=app.name) as receipt:
            with modal.enable_output(), receipt.run(app):
                assert_no_failure()
                report, seconds = worker.remote(remote_paths)
            report["base"]["path"] = str(paths[0])
            for path, row in zip(paths[1:], report["comparisons"], strict=True):
                row["checkpoint"]["path"] = str(path)
            report["gate"].update(recording=str(GATE_RECORDING), recording_sha256=recording_digest)
            report["compute"] = dict(cpu=CONFIG.cpu, memory_mib=CONFIG.memory,
                                     worker_seconds=seconds, modal_cost=seconds * rate)
            out = output_path(parser, out)
            with atomic_write(out, "w", overwrite=False) as file:
                json.dump(report, file, indent=2, allow_nan=False)
                file.write("\n")
            receipt.succeeded(seconds * rate)
    print_report(report)


if __name__ == "__main__":
    main()
