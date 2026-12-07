from contextlib import nullcontext
from itertools import groupby
import json
import math
from types import SimpleNamespace

import pytest

from core import evaluate
from infra import modal_app
from core import rollout
from infra import spend
from core.policies import checkpoint_digest, dsrl_digest
from core.protocols import evaluation_jobs, training_jobs


@pytest.fixture
def modal_workers(monkeypatch):
    calls, loads, seen = [], [], []

    def load(spec, device, *, base_sha256):
        loads.append(spec)
        digest = base_sha256
        if spec.startswith("dsrl:"):
            digest = dsrl_digest(digest, state.noise_digest)
        return SimpleNamespace(spec=spec, checkpoint_sha256=digest)

    def episode(policy, env, job, record, **kwargs):
        seen.append((env, policy.spec, job))
        row = dict(job, checkpoint_sha256=policy.checkpoint_sha256, task_text="pick",
                   init_index=job["init"][1], success=True, settled_pose_sha256="poses",
                   settled_obs_sha256="observations")
        if job.get("_fingerprint"):
            row["trajectory_sha256"] = "trajectory"
        if job.get("_verify_noise"):
            row.update(policy_calls=1, noise_sha256=[str(rollout.chunk_seed(job, 0))])
        return row, None

    def function(_app, *_args, worker=modal_app.rollout_shard, files=(), **_kwargs):
        state.mounts = [target for _, target in files]

        def starmap(wave, *, order_outputs):
            assert not order_outputs
            for call in reversed(wave):
                calls.append(call)
                outputs, _, renderer = worker(*call)
                yield outputs, 60, renderer

        return SimpleNamespace(starmap=starmap)

    state = SimpleNamespace(calls=calls, loads=loads, seen=seen, noise_digest=None)
    monkeypatch.setattr(modal_app, "rollout_function", function)
    monkeypatch.setattr(modal_app, "slim_checkpoint", lambda source, _: checkpoint_digest(source))
    monkeypatch.setattr(modal_app, "modal",
                        SimpleNamespace(App=lambda name: SimpleNamespace(name=name, run=nullcontext),
                                        enable_output=nullcontext))
    monkeypatch.setattr(spend, "reserve", lambda *_, **__: nullcontext(lambda *_: None))
    monkeypatch.setattr(rollout, "load_policy", load)
    monkeypatch.setattr(rollout, "run_episode", episode)
    monkeypatch.setattr(rollout.envs, "make_env", lambda *_: SimpleNamespace(close=lambda: None))
    return state


def test_modal_shards_hold_whole_jobs_and_load_distinct_arms_once(tmp_path, modal_workers):
    first, second, noise = (tmp_path / path for path in ("first.pt", "second.pt", "noise.pt"))
    for path in (first, second, noise):
        path.write_text(path.name)
    modal_workers.noise_digest = checkpoint_digest(noise)
    specs = [f"tiny:{first}", f"tiny:{second}", f"dsrl:tiny:{first}@{noise}"]
    out = tmp_path / "results"
    args = ["--backend", "modal", "--out", str(out), "--policy", *specs, "--tasks", "0",
            "--inits", "bench:0-4", "--shard-size", "2", "--max-containers", "2", "--wandb", "disabled"]
    summary = evaluate.main(args)
    assert len(modal_workers.loads) == len(specs) * 3
    assert len(modal_workers.mounts) == 3  # Two bases, one DSRL head.
    assert sorted(len(shard) for _, shard, _ in modal_workers.calls) == [1, 2, 2]
    assert all([spec for spec, _ in bundle] == specs
               for _, shard, _ in modal_workers.calls for bundle in shard)
    with rollout.Results(out) as results:
        groups = groupby(sorted(results.rows.values(), key=lambda row: row["init_index"]),
                         key=lambda row: row["init_index"])
        for _, members in groups:
            rows = list(members)
            assert len(rows) == len(specs) and rollout.same_shard(rows)
            assert {"model_name", "flags_sha256"} == rows[0]["host_cpu"].keys()
    assert summary["settled_jobs_checked"] == summary["co_located_jobs"] == 5
    assert summary["settled_mismatches"] == 0
    assert all(arm["episodes"] == arm["successes"] == 5 for arm in summary["arms"].values())
    assert summary["modal_cost"] == pytest.approx(180 * modal_app.HOURLY_COST / 3600)
    assert json.loads((out / "summary.json").read_text()) == summary
    assert evaluate.main(args) == summary
    assert len(modal_workers.calls) == 3


def test_grouped_modal_collection_retries_whole_groups(tmp_path, modal_workers):
    checkpoint = tmp_path / "base.pt"
    checkpoint.write_text("base")
    spec = f"tiny:{checkpoint}"
    jobs = training_jobs(0, 0, groups=5, tasks=[0])
    with rollout.Results(tmp_path / "collection") as results:
        results.commit(dict(jobs[0], policy_spec=spec, checkpoint_sha256=checkpoint_digest(checkpoint),
                            modal_worker=modal_app._worker_signature(modal_app.RolloutConfig()), success=True))
        modal_app.collect_modal(results, spec, jobs, shard_size=10, quiet=True)
        for group in rollout.rollout_groups(jobs):
            assert rollout.same_shard([results.rows[rollout.job_key(spec, job)] for job in group])
        modal_app.collect_modal(results, spec, jobs, shard_size=10, quiet=True)
    assert [len(chunk) for _, chunk, *_ in modal_workers.calls] == [4, 8, 8]
    with pytest.raises(ValueError, match="four contiguous replicas"):
        modal_app.rollout_shard(spec, jobs[:3], False)


def test_colocated_settled_mismatch_fails():
    job, = rollout.make_jobs("libero_spatial", [0], "bench:0", 0)
    specs = ["euler", "sde"]
    common = dict(job, **rollout.shard_metadata(), settled_pose_sha256="pose")
    rows = [dict(common, policy_spec=spec, settled_obs_sha256=spec) for spec in specs]
    with pytest.raises(ValueError, match=r"settled observation.*1 co-located job"):
        evaluate.summarize(rows, specs, verify_pairing=True)


def test_modal_protocol_reuses_original_seed_and_colocates_replicates(tmp_path, modal_workers):
    specs = []
    for name in ("grpo", "rft", "v1"):
        checkpoint = tmp_path / f"{name}.pt"
        checkpoint.write_text(name)
        specs.append(f"tiny:{checkpoint}")
    out = tmp_path / "results"
    args = ["--backend", "modal", "--protocol", "dev", "--dev-limit", "2", "--wandb", "disabled",
            "--shard-size", "3", "--out", str(out)]
    baseline = evaluate.main([*args, "--policy", *specs])
    manifest = (out / "manifest.json").read_bytes()
    old_jobs = evaluation_jobs("dev")
    old_seeds = {(job["task_id"], job["init"]): rollout.chunk_seed(job, 0) for job in old_jobs}
    assert all(rollout.chunk_seed(job, 0) == old_seeds[job["task_id"], job["init"]]
               for _, _, job in modal_workers.seen)
    path = out / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        assert row.pop("replicate") == 0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    modal_workers.calls.clear()
    args += ["--noise-replicates", "4", "--policy", *specs[:2]]
    summary = evaluate.main(args)
    assert (out / "manifest.json").read_bytes() == manifest
    assert summary["co_located_jobs"] == summary["settled_jobs_checked"] == 16
    assert summary["noise_replicates"] == 4
    pair = f"{specs[0]} vs {specs[1]}"
    assert summary["per_replicate"]["0"]["paired"][pair] == baseline["per_replicate"]["0"]["paired"][pair]
    for rep, table in summary["per_replicate"].items():
        assert table["noise_seed"] == int(rep)
        assert table["paired"][pair]["complete_pairs"] == 4
    assert summary["paired"][pair]["seed_averaged"]["complete_starts"] == 4
    bundles = [bundle for _, shard, _ in modal_workers.calls for bundle in shard]
    assert len(bundles) == 12  # Only the extra seeds need new episodes.
    assert all([spec for spec, _ in bundle] == specs[:2] for bundle in bundles)
    assert all(len({rollout.chunk_seed(job, 0) for _, job in bundle}) == 1 for bundle in bundles)
    with rollout.Results(out) as results:
        for bundle in bundles:
            arms = [results.rows[rollout.job_key(spec, job)] for spec, job in bundle]
            assert rollout.same_shard(arms)
            assert all(row["replicate"] == row["noise_seed"] > 0 for row in arms)
    assert evaluate.main(args) == summary
    assert len(modal_workers.calls) == 4


def test_seed_averaged_pair_uses_start_clusters_within_tasks():
    specs = ["grpo", "rft", "base"]
    # The two seeds vary within a start. Task 0 has effects [1, 0, .5], task 1 has [-1, -1].
    effects = [(0, 0, (1, 1)), (0, 1, (-1, 1)), (0, 2, (1, 0)),
               (1, 0, (-1, -1)), (1, 1, (-1, -1))]
    rows = [dict(job, policy_spec=spec, task_text="pick", replicate=rep, success=success)
            for task, init, outcomes in effects
            for rep, diff in enumerate(outcomes)
            for job in rollout.make_jobs("libero_spatial", [task], f"bench:{init}-{init}", rep)
            for spec, success in zip(specs, (diff == 1, diff == -1, False), strict=True)]
    summary = evaluate.summarize(rows, specs)
    assert len(summary["paired"]) == 3
    assert all(pair["seed_averaged"]["complete_starts"] == 5 for pair in summary["paired"].values())
    pair = summary["paired"]["grpo vs rft"]
    assert pair["paired_normal95"] is None and pair["mcnemar_exact_p"] is None
    assert pair["seed_averaged"]["rate_difference_a_minus_b"] == pytest.approx(-.1)
    half_width = 1.96 * math.sqrt(3 * .25) / 5
    assert pair["seed_averaged"]["cluster_robust95"] == pytest.approx([-.1 - half_width, -.1 + half_width])

    partial = evaluate.summarize(rows[3:], specs)["paired"]["grpo vs rft"]["seed_averaged"]
    assert partial["complete_starts"] == 4 and partial["incomplete_starts"] == 1
    assert partial["rate_difference_a_minus_b"] == pytest.approx(-.375)
