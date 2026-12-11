from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from importlib import import_module
from itertools import groupby
import json
import math
from types import SimpleNamespace

import pytest

from core import evaluate, protocols, stage_audit, stage_evidence, stage_exclusions
from infra import modal_app
from core import rollout
from infra import spend
from core.policies import checkpoint_digest, dsrl_digest
from core.protocols import evaluation_jobs, training_jobs


@pytest.fixture
def modal_workers(monkeypatch, fake_receipt):
    calls, loads, seen = [], [], []
    mounted = {}

    def slim(source, target):
        digest = checkpoint_digest(source)
        target.write_bytes(b"slim:" + digest.encode())
        mounted[digest] = checkpoint_digest(target)
        return digest

    def load(spec, device, *, base_sha256):
        loads.append(spec)
        digest = mounted[base_sha256]
        if spec.startswith("dsrl:"):
            digest = dsrl_digest(base_sha256, state.noise_digest)
        return SimpleNamespace(spec=spec, checkpoint_sha256=digest)

    def episode(policy, env, job, record, **kwargs):
        seen.append((env, policy.spec, job))
        row = dict(job, checkpoint_sha256=policy.checkpoint_sha256, task_text="pick",
                   init_index=job["init"][1], success=state.success(job), settled_pose_sha256="poses",
                   settled_obs_sha256="observations")
        if job.get("_fingerprint"):
            row["trajectory_sha256"] = "trajectory"
        if job.get("_verify_noise"):
            row.update(policy_calls=1, noise_sha256=[str(rollout.chunk_seed(job, 0))])
        if job.get("_stage_eval"):
            row.update(arm=job["_arm"], method=job["_method"], start=job["init"][1], episode_length=5,
                       max_episode_steps=job["max_steps"], actions_sha256="actions",
                       persistent_success=row["success"], success_trace=[True] * 10 if row["success"] else [],
                       mean_abs_action=.5, gripper_flips=1,
                       first_frame_sha256="mismatch" if (job["task_id"], job["_arm"]) == state.mismatch else "image")
        if job.get("_strict_success"):
            row["strict_success"] = row["success"]
        return row, None

    def function(_app, *_args, worker=modal_app.rollout_shard, files=(), **kwargs):
        state.mounts = [target for _, target in files]
        state.timeouts.append(kwargs.get("timeout"))

        def starmap(wave, *, order_outputs):
            assert not order_outputs
            for call in reversed(wave):
                calls.append(call)
                outputs, _, renderer = worker(*call)
                yield outputs, 60, renderer

        return SimpleNamespace(starmap=starmap)

    state = SimpleNamespace(calls=calls, loads=loads, seen=seen, noise_digest=None, mismatch=None, timeouts=[],
                            success=lambda job: True, apps=[], reservations=[])

    def app(name):
        state.apps.append(name)
        return SimpleNamespace(name=name, run=nullcontext)

    def reserve(_cap, estimate, **_):
        state.reservations.append(estimate)
        return nullcontext(fake_receipt)

    monkeypatch.setattr(modal_app, "rollout_function", function)
    monkeypatch.setattr(modal_app, "slim_checkpoint", slim)
    monkeypatch.setattr(modal_app, "modal",
                        SimpleNamespace(App=app, enable_output=nullcontext))
    monkeypatch.setattr(spend, "reserve", reserve)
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


def test_direct_modal_recap_canonicalizes_before_commit_and_resume(tmp_path, modal_workers):
    checkpoint = tmp_path / "recap.pt"
    checkpoint.write_bytes(b"recap")
    spec = f"recap:{checkpoint}"
    jobs = rollout.make_jobs("libero_spatial", [0], "bench:0", 0)
    with rollout.Results(tmp_path / "collection") as results:
        modal_app.collect_modal(results, spec, jobs, quiet=True)
        row, = results.rows.values()
        assert row["policy_spec"] == spec + "@beta=1.0"
        assert modal_workers.loads[0].endswith("@beta=1.0")
        modal_app.collect_modal(results, spec + "@beta=1", jobs, quiet=True)
        modal_app.collect_modal(results, spec, jobs, quiet=True)
        assert len(modal_workers.calls) == 1


def stage_fixture(tmp_path, monkeypatch, final_per_task=1, audit_per_task=1):
    monkeypatch.setattr(protocols, "STAGE_SELECTION", tmp_path / "selection.json")
    base = tmp_path / "v1.pt"
    base.write_bytes(b"v1")
    v1_digest = checkpoint_digest(base)
    monkeypatch.setattr(protocols, "V1_SHA256", v1_digest)
    monkeypatch.setattr(protocols, "FINAL_PER_TASK", final_per_task)
    monkeypatch.setattr(protocols, "STAGE_AUDIT_PER_TASK", audit_per_task)
    locks = protocols.stage_locks(list(range(50)), {}, final_per_task)
    protocols.write_stage_locks(tmp_path / "locks", locks)
    return f"tiny:{base}", locks


@pytest.mark.parametrize("sde_wins", [99, 100, 120, 121])
def test_stage_pool_sampler_parity_uses_200_shared_starts_and_absolute_threshold(
        tmp_path, monkeypatch, modal_workers, sde_wins):
    base, locks = stage_fixture(tmp_path, monkeypatch)
    plan = tmp_path / "PLAN.md"
    plan.write_text("- `practice-starts-per-task: 10`\n")
    monkeypatch.setattr(protocols, "STAGE_PLAN", plan)
    starts = locks["practice"]["jobs"]
    index = {job["noise_seed"]: i for i, job in enumerate(starts)}
    modal_workers.success = lambda job: index[job["noise_seed"]] < (sde_wins if job.get("sde") else 110)
    out = tmp_path / "sampler"
    args = ["--protocol", "stage", "--lock", str(tmp_path / "locks/practice.json"), "--compare-sde",
            "--policy", base, "--out", str(out), "--wandb", "disabled"]
    with pytest.raises(ValueError, match="Pilot and sampler practice requires 20 starts per task"):
        evaluate.main([*args, "--practice-starts-per-task", "10"])
    assert modal_workers.calls == []
    spend.stage_failure_path().unlink()
    passed = abs(110 - sde_wins) <= 10
    if passed:
        assert evaluate.main(args)["pool_sampler_parity"]["passed"]
    else:
        with pytest.raises(SystemExit, match="pool-sampler parity gate failed"):
            evaluate.main(args)
        record = json.loads(spend.stage_failure_path().read_text())
        assert record["step"] == "pool-sampler-parity" and "pool-sampler parity gate failed" in record["error"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sha256"] == protocols.manifest_sha256(summary)
    assert summary["rollout_precision"] == "cpu-fp32"
    assert summary["practice_starts_per_task"] == 20
    gate = summary["pool_sampler_parity"]
    assert gate["passed"] == passed
    assert gate["complete_pairs"] == len(starts) == 200
    assert gate["euler_rate"] == .55 and gate["flow_sde_rate"] == sde_wins / 200
    assert gate["paired_table"] == dict(both_succeed=min(110, sde_wins), only_a=max(110 - sde_wins, 0),
                                        only_b=max(sde_wins - 110, 0), both_fail=200 - max(110, sde_wins))
    for _, (bundle,), config in modal_workers.calls:
        (_, euler), (_, hybrid) = bundle
        assert config.gpu is None and euler["sde"] is None
        assert hybrid["sde"] == protocols.stage_sde_settings()
        assert euler["init"] == hybrid["init"] and rollout.chunk_seed(euler, 0) == rollout.chunk_seed(hybrid, 0)


@pytest.fixture
def final_stage(tmp_path, monkeypatch, request):
    params = getattr(request, "param", ())
    base, locks = stage_fixture(tmp_path, monkeypatch, *params[:2])
    monkeypatch.setattr(rollout, "_encode_video", lambda *_: b"mp4")
    practice = locks["practice"]
    out = tmp_path / "runs/stage1/final"
    monkeypatch.setattr(protocols, "STAGE_FINAL_OUT", out)
    monkeypatch.setattr(protocols, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("MICROVLA_STAGE1_STEP", "microvla-s1-test")
    n = len(practice["jobs"])
    common = {key: sha256(key.encode()).hexdigest() for key in stage_evidence.COMMON_DIGESTS}
    choices = dict(zip(protocols.STAGE_METHODS[:3], protocols.STAGE_LRS, strict=True))
    choices.update({mode: choices["recap"] for mode in protocols.RECAP_VARIANTS[1:]})
    if len(params) == 3 and params[2]:
        choices.update({"recap-dense": 1e-4, "recap-time-potential": 3e-5})

    def arm(mode, seed, steps, lr, selection=None, recipe=None):
        path = tmp_path / f"{mode}-{seed}-{steps}-{lr}" / "latest.pt"
        if (mode, seed, steps) == ("sft-continue", 100, 0):
            path = out.parent / "pilot-sft-continue-zero/latest.pt"
        elif mode in protocols.RECAP_VARIANTS and steps:
            path = stage_evidence.exclusion_fit_receipt(mode, seed, lr).with_name("latest.pt")
            protocols.write_manifest(path.with_name("compute.json"), dict(gpu="L4", gpu_seconds=441.))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.parent.name)
        config = dict(mode=mode, seed=seed, steps=steps, lr=lr)
        gates = dict(passed=True, decisions=64, noise_seed=0, zero_update_bit_identical=True,
                     mean_abs_action_delta_vs_v1=.02 if steps else 0.)
        if mode in protocols.RECAP_VARIANTS:
            config.update(label_lr=.001, label_dropout=.2, value_steps=300, critic_folds=5, critic_lr=.001,
                          critic_batch_size=256, critic_feature_precision="bf16", batch_size=64, ema=.999,
                          freeze="vision+prefix", demo_frac=.25, precision="bf16", gpu_seconds_cap=3600)
            if steps:
                gates.update(label_flip_passed=True, mean_abs_good_bad_action_delta=.01)
        protocols.write_manifest(path.with_name("training.json"), dict(
            config=config, checkpoint_sha256=checkpoint_digest(path), base_sha256=protocols.V1_SHA256, **common,
            qualifying=steps > 0, gates=gates, completed_steps=steps,
            practice_lock_sha256=practice["sha256"], pool_sampler="flow-sde",
            pool_lock_sha256=locks["pools"]["pools"][str(seed)]["sha256"],
            pool_sha256=sha256(str(seed).encode()).hexdigest(), selection_sha256=selection,
            recipe=recipe or mode, progress_sha256=stage_evidence.version_sha256(), demo_cache_admission="content"))
        return f"recap:{path}@beta=1.0" if mode in protocols.RECAP_VARIANTS else f"tiny:{path}"

    def write_summary(path, arms, scores, pairs, **extras):
        stats = {spec: dict(successes=wins, episodes=n, rate=wins/n) for spec, wins in scores.items()}
        summary = protocols.seal_manifest(protocol=practice["protocol"], lock_sha256=practice["sha256"],
                                          rollout_precision="cpu-fp32", planned_starts=n, valid_starts=n, voided_starts=0,
                                          practice_starts_per_task=20, checkpoints=arms, arms=stats, paired=pairs, **extras)
        protocols.write_manifest(path, summary)

    sampler = tmp_path / "sampler.json"
    euler, sde = stage_evidence.SAMPLER_ARMS
    table = dict(both_succeed=160, only_a=0, only_b=0, both_fail=40)
    pair = dict(table=table, complete_pairs=n, incomplete_pairs=0, rate_difference_a_minus_b=0.)
    write_summary(sampler, [dict(arm=name, spec=base, sha256=protocols.V1_SHA256) for name in (euler, sde)],
                  {euler: 160, sde: 160}, {f"{euler} vs {sde}": pair},
                  pool_sampler_parity=dict(passed=True, euler_rate=.8, flow_sde_rate=.8, euler_minus_flow_sde=0.,
                                           paired_table=table, complete_pairs=n))

    pilot_scores, pilot_pairs = {base: 160}, {}
    for mode, choice in choices.items():
        zero = arm(mode, 100, 0, 1e-4)
        pilot_scores[zero] = 160
        pilot_pairs[f"{base} vs {zero}"] = pair
        for lr in protocols.STAGE_LRS:
            spec = arm(mode, 100, 400, lr)
            tied_sft = mode == "sft-continue" and lr == 1e-4
            pilot_scores[spec] = 161 if lr == choice or tied_sft else 155
            if mode in protocols.RECAP_VARIANTS:
                pilot_scores[spec.replace("recap:", "recap-bad:")] = 140
    pilot = out.parent / "pilot-practice/summary.json"
    write_summary(pilot, evaluate.stage_arms(list(pilot_scores), locks), pilot_scores, pilot_pairs)
    anchor = "pilot-sft-continue-zero"
    training = out.parent / anchor / "training.json"
    protocols.write_manifest(out.parent / ".stage1-runner" / "steps" / anchor / "complete.json",
                             dict(files={str(training.relative_to(tmp_path)): checkpoint_digest(training)}))
    selection = tmp_path / "stage1/selection.json"
    monkeypatch.setattr(protocols, "STAGE_SELECTION", selection)
    plan = tmp_path / "PLAN.md"
    plan.write_text("- `practice-starts-per-task: 20`\n\n## Amendments\n")
    monkeypatch.setattr(protocols, "STAGE_PLAN", plan)
    evidence = ["--pilot-summary", str(pilot), "--sampler-summary", str(sampler)]
    freeze = ["freeze-selection", "--locks", str(tmp_path / "locks"), "--wandb", "disabled", *evidence]
    frozen = evaluate.main(freeze)
    deployed = dict(choices, **{mode: choices["recap"] for mode in protocols.RECAP_VARIANTS[1:]})
    assert frozen["learning_rates"] == deployed

    specs = [base]
    summaries = []
    for seed in protocols.ANALYSIS_SEEDS:
        scores = {base: 160}
        for recipe, (mode, lr) in protocols.stage_recipes(deployed).items():
            spec = arm(mode, seed, 400, lr, selection=frozen["sha256"], recipe=recipe)
            specs.append(spec)
            scores[spec] = 140 if mode == "sft-continue" else 155
            if mode in protocols.RECAP_VARIANTS:
                scores[spec.replace("recap:", "recap-bad:")] = 145
        path = tmp_path / f"practice-{seed}.json"
        write_summary(path, evaluate.stage_arms(list(scores), locks), scores, {})
        summaries.append(path)
        pool = f"pool-{seed}"
        collection = out.parent / pool / "collection-manifest.json"
        protocols.write_manifest(collection, dict(sha256=sha256(str(seed).encode()).hexdigest()))
        protocols.write_manifest(out.parent / ".stage1-runner" / "steps" / pool / "complete.json",
                                 dict(files={str(collection.relative_to(tmp_path)): checkpoint_digest(collection)}))

    args = ["--protocol", "stage", "--lock", str(tmp_path / "locks/final.json"), "--policy", *specs,
            "--out", str(out), "--wandb", "disabled", *evidence, "--practice-summary", *map(str, summaries)]
    return SimpleNamespace(args=args, freeze=freeze, frozen=frozen, selection=selection, specs=specs, base=base,
                           out=out, pilot=pilot, sampler=sampler, summaries=summaries, plan=plan, locks=locks)


def test_stage_pilot_requires_the_full_time_potential_lr_sweep(final_stage):
    summary = json.loads(final_stage.pilot.read_bytes())
    omitted = next(arm for arm in summary["checkpoints"] if arm["spec"].startswith("recap:")
                   and arm["training"]["config"]["mode"] == "recap-time-potential"
                   and arm["training"]["config"]["steps"] == 400)
    summary["checkpoints"].remove(omitted)
    with pytest.raises(ValueError, match="all three pilot trials per method"):
        stage_evidence.pilot_choices(summary, final_stage.locks)


def test_a7_selects_dense_over_passing_lrs_when_sparse_is_excluded(final_stage):
    summary = json.loads(final_stage.pilot.read_bytes())
    failed = {"recap": set(protocols.STAGE_LRS), "recap-dense": {3e-4}}
    failures = [dict(seed=100, variant=mode, gate="flip", lr=lr)
                for mode, rates in failed.items() for lr in rates]
    for arm in list(summary["checkpoints"]):
        config = arm.get("training", {}).get("config", {})
        if config.get("mode") == "recap" or (
                config.get("mode") == "recap-dense" and config["steps"] == 400 and config["lr"] == 3e-4):
            summary["checkpoints"].remove(arm)
            del summary["arms"][arm["spec"]]
        elif config.get("mode") == "recap-dense" and config["steps"] == 400 and arm["spec"].startswith("recap:"):
            summary["arms"][arm["spec"]]["successes"] = 157 if config["lr"] == 1e-4 else 156
    choices, _ = stage_evidence.pilot_choices(summary, final_stage.locks, failures=failures)
    assert "recap" not in choices
    assert choices["recap-dense"] == 1e-4
    assert choices["recap-time-potential"] == 3e-4


def test_a7_pilot_tied_labels_drop_only_that_variant(final_stage, monkeypatch, stage_failure_path):
    selection = final_stage.selection.with_name("candidate.json")
    monkeypatch.setattr(protocols, "STAGE_SELECTION", selection)

    def tie_selected_labels(summary):
        good = next(arm["spec"] for arm in summary["checkpoints"] if arm["spec"].startswith("recap:")
                    and arm["training"]["config"]["mode"] == "recap"
                    and arm["training"]["config"]["lr"] == 3e-4)
        summary["arms"][good.replace("recap:", "recap-bad:")].update(summary["arms"][good])

    rewrite_manifest(final_stage.pilot, tie_selected_labels, reseal=True)
    frozen = evaluate.main(final_stage.freeze)
    assert "recap" not in frozen["learning_rates"]
    failure, = stage_exclusions.read(locks=final_stage.locks)
    assert (failure["variant"], failure["lr"], failure["gate"]) == ("recap", 3e-4, "good>bad")
    assert failure["values"] == dict(good_successes=161, bad_successes=161, starts=200)
    assert not stage_failure_path.exists()


def test_a7_ledger_reconstructs_selected_failed_label_gate_from_practice(final_stage):
    pilot = json.loads(final_stage.pilot.read_bytes())
    own = next(arm["spec"] for arm in pilot["checkpoints"] if arm["spec"].startswith("recap:")
               and arm["training"]["config"]["mode"] == "recap-dense"
               and arm["training"]["config"]["lr"] == 3e-5)
    pilot["arms"][own.replace("recap:", "recap-bad:")].update(pilot["arms"][own])
    pilot["sha256"] = protocols.manifest_sha256(pilot)
    data = protocols.manifest_bytes(pilot)
    final_stage.pilot.write_bytes(data)
    item = stage_exclusions.event("recap-dense", 3e-5, 100, stage_exclusions.LABEL_GATE,
                                  dict(good_successes=155, bad_successes=155, starts=200), final_stage.pilot, data)
    path = stage_exclusions.ledger_path()
    sealed = stage_exclusions.ledger_bytes([item])
    path.write_bytes(sealed)
    path.with_suffix(".sha256").write_text(sha256(sealed).hexdigest() + "\n")
    with pytest.raises(ValueError, match="exclusion event disagrees with its receipt"):
        stage_exclusions.read(locks=final_stage.locks)


@pytest.mark.parametrize("seed", [100, 0])
def test_a7_ledger_rejects_alternate_practice_summary_at_deployed_rate(final_stage, tmp_path, seed):
    gate = stage_exclusions.LABEL_GATE
    mode = "recap-dense"
    lr = final_stage.frozen["learning_rates"][mode]
    canonical = stage_evidence.exclusion_receipt(mode, seed, lr, gate)
    if seed == 0:
        protocols.write_manifest(canonical, json.loads(final_stage.summaries[0].read_bytes()))
    passing = canonical.read_bytes()
    summary = json.loads(passing)
    good = next(arm["spec"] for arm in summary["checkpoints"] if arm["spec"].startswith("recap:")
                and arm["training"]["config"]["mode"] == mode and arm["training"]["config"]["lr"] == lr
                and arm["training"]["completed_steps"] == 400)
    summary["arms"][good.replace("recap:", "recap-bad:")].update(summary["arms"][good])
    summary["sha256"] = protocols.manifest_sha256(summary)
    alternate = tmp_path / "alternate-practice/summary.json"
    protocols.write_manifest(alternate, summary)
    assert (mode, lr) in stage_evidence.practice_failure_values(summary, alternate, final_stage.locks, seed, failures=())
    wins = summary["arms"][good]["successes"]
    values = dict(good_successes=wins, bad_successes=wins, starts=summary["planned_starts"])
    event = stage_exclusions.event(mode, lr, seed, gate, values, alternate, alternate.read_bytes())
    path = stage_exclusions.ledger_path()
    sealed = stage_exclusions.ledger_bytes([event])
    path.write_bytes(sealed)
    path.with_suffix(".sha256").write_text(sha256(sealed).hexdigest() + "\n")
    with pytest.raises(ValueError, match="expected canonical"):
        stage_exclusions.read(locks=final_stage.locks)
    assert canonical.read_bytes() == passing


@pytest.mark.parametrize("common_passes", [True, False])
@pytest.mark.parametrize("final_stage", [(1, 1, True)], indirect=True)
def test_a7_shaped_practice_applies_gates_at_the_deployment_rate(final_stage, common_passes):
    summary = json.loads(final_stage.pilot.read_bytes())
    dense = {arm["training"]["config"]["lr"]: arm["spec"] for arm in summary["checkpoints"]
             if arm["spec"].startswith("recap:") and arm["training"]["completed_steps"] == 400
             and arm["training"]["config"]["mode"] == "recap-dense"}
    own, common = dense[1e-4], dense[3e-4]
    summary["arms"][own.replace("recap:", "recap-bad:")].update(summary["arms"][own])
    if not common_passes:
        summary["arms"][common.replace("recap:", "recap-bad:")].update(summary["arms"][common])
    flags, failures = {}, {}
    choices, _ = stage_evidence.pilot_choices(summary, final_stage.locks, gate_flags=flags, label_failures=failures)
    assert own not in flags
    assert flags[common] == dict(collapse=True, good_beats_bad=common_passes)
    if common_passes:
        assert choices["recap-dense"] == 3e-4 and not failures
    else:
        assert "recap-dense" not in choices and set(failures) == {("recap-dense", 3e-4)}


@pytest.mark.parametrize("final_stage", [(1, 1, True)], indirect=True)
def test_stage_final_uses_one_common_lr_checkpoint_per_variant_and_seed(final_stage, modal_workers, tmp_path):
    seed_summary = json.loads(final_stage.summaries[0].read_bytes())
    checkpoints = seed_summary["checkpoints"]
    recipes = {arm["training"]["recipe"]: arm["training"]["config"]["lr"] for arm in checkpoints
               if "training" in arm and not arm["spec"].startswith("recap-bad:")}
    assert len(checkpoints) == 9
    assert recipes == {"sft-continue": 3e-5, "rft": 1e-4, "recap": 3e-4,
                       "recap-dense": 3e-4, "recap-time-potential": 3e-4}
    time_bad = next(arm["spec"] for arm in checkpoints if arm["spec"].startswith("recap-bad:")
                    and arm["training"]["recipe"] == "recap-time-potential")
    practice_args = seed_practice_args(final_stage, tmp_path)
    with pytest.raises(ValueError, match="matching RECAP bad-label arms"):
        evaluate.main([arg for arg in practice_args if arg != time_bad])
    assert modal_workers.calls == []
    missing = next(spec for spec in final_stage.specs if "/recap-time-potential-0/" in spec)
    with pytest.raises(ValueError, match="all frozen analysis recipes"):
        evaluate.main([arg for arg in final_stage.args if arg != missing])
    assert modal_workers.calls == []
    extra_args = list(final_stage.args)
    extra_args.insert(extra_args.index("--out"), "tiny:unexpected.pt")
    with pytest.raises(SystemExit):
        evaluate.main(extra_args)
    assert modal_workers.calls == []
    spend.stage_failure_path().unlink()
    result = evaluate.main(final_stage.args)
    assert len(result["checkpoints"]) == 26
    assert all(len(shard[0]) == 26 for _, shard, _ in modal_workers.calls)
    assert {arm["arm"] for arm in result["checkpoints"]} == protocols.stage_final_arm_ids(recipes)


def test_stage_final_keeps_26_arms_together_and_voids_whole_start(final_stage, modal_workers):
    out, args = final_stage.out, final_stage.args
    modal_workers.mismatch = (0, "recap:4")
    summary = evaluate.main(args)
    assert len(modal_workers.calls) == 10
    assert all(len(shard) == 1 and len(shard[0]) == 26 for _, shard, _ in modal_workers.calls)
    assert modal_workers.timeouts == [modal_app.STAGE_EVALUATION_TIMEOUT]
    assert len(modal_workers.mounts) == 26
    assert summary["voided_starts"] == 1 and summary["voided_by_reason"] == {"first_frame_sha256": 1}
    assert all(arm["episodes"] == 9 for arm in summary["arms"].values())
    assert all(pair["mcnemar_exact_p"] is None for pair in summary["paired"].values())
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    first_start = [row for row in rows if row["task_id"] == 0]
    assert len(first_start) == 26 and all(row["voided"] for row in first_start)
    assert len({tuple(row["noise_sha256"]) for row in first_start}) == 1
    assert all(row["policy_spec"].endswith("@beta=1.0") for row in rows if row["arm"].startswith("recap:"))
    assert summary["selection_sha256"] == final_stage.frozen["sha256"]
    practice_digests = {str(seed): json.loads(path.read_bytes())["sha256"]
                        for seed, path in zip(protocols.ANALYSIS_SEEDS, final_stage.summaries, strict=True)}
    for arm in summary["checkpoints"]:
        if arm["arm"] != "v1":
            assert arm["practice_summary_sha256"] == practice_digests[arm["arm"].split(":")[1]]
            assert arm["zero_step_summary_sha256"] == final_stage.frozen["pilot_summary_sha256"]
    marker = json.loads((out / "run-id.json").read_text())
    assert summary["run_id"] == marker["run_id"]
    assert all(row["run_id"] == marker["run_id"] for row in rows)
    assert marker["arms_sha256"] == sha256((out / "arms.json").read_bytes()).hexdigest()
    assert marker["progress_sha256"] == stage_evidence.version_sha256()
    assert evaluate.main(args) == summary
    assert json.loads((out / "run-id.json").read_text()) == marker
    with pytest.raises(ValueError, match="Job manifest changed: .*run-id.json"):
        evaluate.main([*args, "--rollout-cpu", "4"])
    alternate = out.parent / "another-final"
    with pytest.raises(ValueError, match="Stage 1 final requires --out"):
        evaluate.main([*args, "--out", str(alternate)])
    assert not alternate.exists()
    assert len(modal_workers.calls) == 10


def test_audit_selects_rows_without_frame_access_and_pools_seeds():
    rows = [dict(method=method, arm=f"{method}:{seed}", task_id=0, start=start, success=start != 4, voided=start == 5)
            for method in protocols.STAGE_METHODS for seed in range(2)
            for start in range(3 if method == "recap" else 15)]
    rows.append(dict(rows[0], method="v1", arm="v1"))
    audit_starts = {(0, start) for start in range(12)}
    selected = stage_audit.select_audit_episodes(rows, audit_starts, 10, 101)
    assert Counter(row["method"] for row in selected) == {**dict.fromkeys(protocols.STAGE_METHODS, 10), "recap": 6}
    assert {row["arm"] for row in selected if row["method"] == "rft"} == {"rft:0", "rft:1"}
    assert all(row["success"] and not row["voided"] and (row["task_id"], row["start"]) in audit_starts
               for row in selected)
    assert stage_audit.select_audit_episodes(list(reversed(rows)), audit_starts, 10, 101) == selected
    with pytest.raises(ValueError, match="1–10 clips"):
        stage_audit.select_audit_episodes(rows, audit_starts, 11, 101)


@pytest.mark.parametrize("final_stage", [(2, 1)], indirect=True)
def test_final_audit_records_locked_starts_and_publishes_write_once(final_stage, modal_workers, monkeypatch):
    out = final_stage.out
    args = [*final_stage.args, "--max-containers", "1", "--audit-videos", "1", "--audit-seed", "17"]
    audit_starts = protocols.stage_audit_starts(final_stage.locks["final"])
    modal_workers.success = lambda job: job["_arm"] != "v1" or job["task_id"] % 2 == 0
    atomic_bytes = rollout.atomic_bytes
    published = []

    def interrupt_second_clip(path, data):
        assert (out / "summary.json").is_file()
        published.append(path)
        if len(published) == 2:
            raise RuntimeError("interrupted clip publication")
        atomic_bytes(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(stage_audit, "atomic_bytes", interrupt_second_clip)
        with pytest.raises(RuntimeError, match="interrupted clip publication"):
            evaluate.main(args)
    assert modal_workers.apps == ["microvla-s1-test"] * 20
    for (_, (bundle,), config), estimate in zip(modal_workers.calls, modal_workers.reservations, strict=True):
        job = bundle[0][1]
        recorded = (job["task_id"], job["init"][1]) in audit_starts
        assert len(bundle) == 26 and any(job["_arm"] == "v1" for _, job in bundle)
        assert all(bool(job.get("video")) == recorded for _, job in bundle)
        base = modal_app.rollout_reservation(config, 1, modal_app.STAGE_EVALUATION_TIMEOUT)
        extra = spend.MARGIN * 26 * modal_app.AUDIT_RECORDING_SECONDS_PER_EPISODE * config.hourly_cost / 3600
        assert estimate == pytest.approx(base + (extra if recorded else 0))

    primary = {path: path.read_bytes() for path in [
        out / "results.jsonl", out / "summary.json", out / "commits/results.jsonl"]}
    rows = [json.loads(line) for line in primary[out / "results.jsonl"].splitlines()]
    recorded_rows = [row for row in rows if row.get("video")]
    assert len(recorded_rows) == 260 and sum(row["arm"] == "v1" for row in recorded_rows) == 10
    assert sum(not row["success"] for row in recorded_rows) == 5
    assert {(row["task_id"], row["start"]) for row in recorded_rows} == audit_starts
    assert all(row["video_sha256"] == sha256((out / "commits" / row["video"]).read_bytes()).hexdigest()
               for row in recorded_rows)
    index_path = out / stage_audit.SELECTION_PATH
    original = index_path.read_bytes()
    index = json.loads(original)
    assert index["seed"] == 17
    assert index["run_id"] == json.loads(primary[out / "summary.json"])["run_id"]
    assert index["results_sha256"] == sha256(primary[out / "results.jsonl"]).hexdigest()
    assert Counter(entry["method"] for entry in index["episodes"]) == dict.fromkeys(protocols.STAGE_METHODS, 1)
    for changed in (["--audit-seed", "18"], ["--audit-videos", "2"]):
        with pytest.raises(ValueError, match="Job manifest changed: .*run-id.json"):
            evaluate.main([*args, *changed])

    writes = []

    def track_clip(path, data):
        writes.append(path)
        atomic_bytes(path, data)

    monkeypatch.setattr(stage_audit, "atomic_bytes", track_clip)
    assert evaluate.main(args)["audit_recording"] == dict(starts=10, episodes=260)
    assert writes == [index_path.parent / entry["video"] for entry in index["episodes"][1:]]
    writes.clear()
    damaged = index_path.parent / index["episodes"][0]["video"]
    damaged.write_bytes(b"bad clip")
    evaluate.main(args)
    assert writes == [damaged]
    assert all((index_path.parent / entry["video"]).read_bytes() == b"mp4" for entry in index["episodes"])
    assert len(modal_workers.calls) == 20 and index_path.read_bytes() == original
    assert all(path.read_bytes() == data for path, data in primary.items())


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_stage_final_stays_incomplete_if_a_reference_clip_fails_verification(
        final_stage, modal_workers, monkeypatch, damage):
    out = final_stage.out
    collect = modal_app.collect_evaluation_modal

    def damage_recording(results, *args, **kwargs):
        collect(results, *args, **kwargs)
        row = next(row for row in results.rows.values() if row["arm"] == "v1" and row.get("video"))
        source = results.out / row["video"]
        if damage == "missing":
            source.unlink()
        else:
            source.write_bytes(b"damaged clip")

    with monkeypatch.context() as patch:
        patch.setattr(modal_app, "collect_evaluation_modal", damage_recording)
        with pytest.raises(ValueError, match=r"Missing or damaged in-run audit clip: .*\.mp4"):
            evaluate.main(final_stage.args)
    assert len(modal_workers.calls) == 10
    modal_workers.calls.clear()
    with pytest.raises(ValueError, match=r"Missing or damaged in-run audit clip: .*\.mp4"):
        evaluate.main(final_stage.args)
    assert modal_workers.calls == []
    assert not (out / "results.jsonl").exists()
    assert not (out / "summary.json").exists()
    assert not (out / stage_audit.SELECTION_PATH).exists()


@pytest.mark.parametrize("final_stage", [(4, 4)], indirect=True)
def test_stage_analysis_refuses_missing_reference_clip_after_publication(final_stage, modal_workers):
    summary = evaluate.main(final_stage.args)
    expected_recordings = 40 * len(final_stage.specs)
    assert summary["audit_recording"] == dict(starts=40, episodes=expected_recordings)
    out = final_stage.out
    results = out / "results.jsonl"
    report = out / "analysis.json"
    args = ["--results", str(results), "--out", str(report), "--wandb", "disabled"]
    analysis = import_module("experiments.05_comparison.analysis")
    assert analysis.main(args)["video_audit"]["recorded_episodes"] == expected_recordings
    rows = [json.loads(line) for line in results.read_bytes().splitlines()]
    reference = next(row for row in rows if row["arm"] == "v1" and row.get("video"))
    (out / "commits" / reference["video"]).unlink()
    previous = report.read_bytes()
    with pytest.raises(ValueError, match=r"Missing or damaged in-run audit clip: .*\.mp4"):
        analysis.main(args)
    assert report.read_bytes() == previous


def test_stage_analysis_refuses_swapped_seed_labels(final_stage, modal_workers):
    evaluate.main(final_stage.args)
    analysis = import_module("experiments.05_comparison.analysis")
    results = final_stage.out / "results.jsonl"
    analysis_out = final_stage.out / "analysis.json"
    args = ["--results", str(results), "--out", str(analysis_out), "--wandb", "disabled"]
    original = analysis.main(args)
    assert original["run_id"] == json.loads((final_stage.out / "run-id.json").read_text())["run_id"]
    assert original["video_audit"]["selected_per_method"] == dict.fromkeys(protocols.STAGE_METHODS, 10)
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    labels = {"recap:0": "recap:1", "recap:1": "recap:0"}
    for row in rows:
        row["arm"] = labels.get(row["arm"], row["arm"])
    results.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="disagrees with the admitted checkpoint"):
        analysis.main(args)
    assert json.loads(analysis_out.read_text()) == original
    arms = final_stage.out / "arms.json"
    manifest = json.loads(arms.read_text())
    for arm in manifest:
        arm["arm"] = labels.get(arm["arm"], arm["arm"])
    arms.write_bytes(protocols.manifest_bytes(manifest))
    with pytest.raises(ValueError, match="admitted arms disagree with the Stage 1 run-id marker"):
        analysis.main(args)


def test_stage_analysis_refuses_old_progress_evidence(final_stage, modal_workers, monkeypatch):
    evaluate.main(final_stage.args)
    out = final_stage.out
    marker = json.loads((out / "run-id.json").read_bytes())
    assert marker["progress_sha256"] == stage_evidence.version_sha256()
    monkeypatch.setattr(stage_evidence, "version_sha256", lambda: sha256(b"changed progress implementation").hexdigest())

    analysis = import_module("experiments.05_comparison.analysis")
    report = out / "analysis.json"
    with pytest.raises(ValueError, match="run-id marker has a different or missing progress implementation"):
        analysis.main(["--results", str(out / "results.jsonl"), "--out", str(report), "--wandb", "disabled"])
    assert not report.exists()


@pytest.mark.parametrize("alternate", [True, False], ids=["alternate-bundle", "wrong-selection"])
def test_stage_analysis_requires_canonical_admission(final_stage, modal_workers, tmp_path, alternate):
    evaluate.main(final_stage.args)
    analysis = import_module("experiments.05_comparison.analysis")
    final = final_stage.out
    lock_data = (final / "lock.json").read_bytes()
    arms = json.loads((final / "arms.json").read_bytes())
    original = json.loads((final / "run-id.json").read_bytes())
    rows = [json.loads(line) for line in (final / "results.jsonl").read_bytes().splitlines()]
    selection = final_stage.frozen["sha256"]
    if alternate:
        directory = tmp_path / "alternate"
        directory.mkdir()
        checkpoint = arms[1]
        checkpoint["sha256"] = sha256(b"another checkpoint").hexdigest()
        for row in rows:
            if row["arm"] == checkpoint["arm"]:
                row["checkpoint_sha256"] = checkpoint["sha256"]
        reason = "results disagree with the final lock or run-id marker"
    else:
        directory = final
        selection = sha256(b"another selection").hexdigest()
        reason = "admitted arms disagree with the Stage 1 run-id marker"
    arms_data = protocols.manifest_bytes(arms)
    marker = stage_evidence.final_run_marker(json.loads(lock_data), sha256(arms_data).hexdigest(),
                                             selection, original["worker"], audit_count=original["audit_count"],
                                             audit_seed=original["audit_seed"])
    for row in rows:
        row["run_id"] = marker["run_id"]
    (directory / "lock.json").write_bytes(lock_data)
    (directory / "arms.json").write_bytes(arms_data)
    (directory / "run-id.json").write_bytes(protocols.manifest_bytes(marker))
    results = directory / "results.jsonl"
    results.write_text("".join(json.dumps(row) + "\n" for row in rows))
    analysis_out = tmp_path / "analysis.json"
    with pytest.raises(ValueError, match=reason):
        analysis.main(["--results", str(results), "--out", str(analysis_out)])
    assert not analysis_out.exists()


@pytest.mark.parametrize("damage", ["missing", "partial-line", "complete-lines"])
def test_stage_final_refuses_damaged_completed_journal(final_stage, modal_workers, damage):
    evaluate.main(final_stage.args)
    modal_workers.calls.clear()
    out = final_stage.out
    published_paths = [out / name for name in ("run-id.json", "results.jsonl", "summary.json")]
    published = {path: path.read_bytes() for path in published_paths}
    journal = out / "commits/results.jsonl"
    lines = journal.read_bytes().splitlines(keepends=True)
    if damage == "missing":
        journal.unlink()
    else:
        last_line = lines[-1][:len(lines[-1]) // 2] if damage == "partial-line" else b""
        damaged = b"".join(lines[:-1]) + last_line
        journal.write_bytes(damaged)
    with pytest.raises(ValueError, match="Completed .* commits journal"):
        evaluate.main(final_stage.args)
    assert modal_workers.calls == []
    assert all(path.read_bytes() == original for path, original in published.items())
    if damage == "missing":
        assert not journal.exists()
    else:
        assert journal.read_bytes() == damaged


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_stage_final_refuses_damaged_committed_clip_before_resuming(final_stage, monkeypatch, modal_workers, damage):
    collect = modal_app.collect_evaluation_modal
    out = final_stage.out

    def interrupt(results, bundles, *args, **kwargs):
        assert len(bundles) > 1
        collect(results, bundles[:1], *args, **kwargs)
        raise RuntimeError("interrupted final run")

    with monkeypatch.context() as patch:
        patch.setattr(modal_app, "collect_evaluation_modal", interrupt)
        with pytest.raises(RuntimeError, match="interrupted final run"):
            evaluate.main(final_stage.args)
    assert len(modal_workers.calls) == 1
    commits = out / "commits"
    rows = [json.loads(line) for line in (commits / "results.jsonl").read_bytes().splitlines()]
    assert len(rows) == len(final_stage.specs) == 26
    reference, = (row for row in rows if row["arm"] == "v1")
    source = commits / reference["video"]
    if damage == "missing":
        source.unlink()
    else:
        source.write_bytes(b"damaged clip")

    modal_workers.calls.clear()
    modal_workers.reservations.clear()
    with pytest.raises(ValueError, match="Missing or damaged in-run audit clip") as error:
        evaluate.main(final_stage.args)
    assert str(source) in str(error.value)
    assert modal_workers.calls == []
    assert modal_workers.reservations == []
    assert not (out / "results.jsonl").exists()
    assert not (out / "summary.json").exists()
    assert not (out / stage_audit.SELECTION_PATH).exists()


def test_stage_final_resumes_interrupted_run_with_the_same_marker(final_stage, monkeypatch, modal_workers):
    collect = modal_app.collect_evaluation_modal
    out = final_stage.out
    marker = out / "run-id.json"
    args = [*final_stage.args, "--audit-videos", "2", "--audit-seed", "17"]

    def interrupt(results, bundles, *collector_args, **kwargs):
        admitted = json.loads(marker.read_bytes())
        assert (admitted["audit_count"], admitted["audit_seed"]) == (2, 17)
        collect(results, bundles[:3], *collector_args, **kwargs)
        with results.path.open("ab") as journal:
            journal.write(b'{"partial":')
        raise RuntimeError("interrupted final run")

    with monkeypatch.context() as patch:
        patch.setattr(modal_app, "collect_evaluation_modal", interrupt)
        with pytest.raises(RuntimeError, match="interrupted final run"):
            evaluate.main(args)
    original = marker.read_bytes()
    assert len(modal_workers.calls) == 3
    modal_workers.calls.clear()
    for changed in (["--audit-seed", "18"], ["--audit-videos", "3"]):
        with pytest.raises(ValueError, match="Job manifest changed: .*run-id.json"):
            evaluate.main([*args, *changed])
        assert modal_workers.calls == []
        assert not (out / "results.jsonl").exists()
        assert not (out / "summary.json").exists()
        assert not (out / stage_audit.SELECTION_PATH).exists()
        assert marker.read_bytes() == original
    spend.stage_failure_path().unlink()
    result = evaluate.main(args)
    assert result["valid_starts"] == 10 and len(modal_workers.calls) == 7
    assert marker.read_bytes() == original


def rewrite_manifest(path, update, *, reseal=False):
    manifest = json.loads(path.read_text())
    update(manifest)
    if reseal:
        manifest["sha256"] = protocols.manifest_sha256(manifest)
    path.write_bytes(protocols.manifest_bytes(manifest))


def sft_zero_step_arm(summary):
    return next(arm for arm in summary["checkpoints"]
                if arm.get("training", {}).get("completed_steps") == 0
                and arm["training"]["config"]["mode"] == "sft-continue")


@pytest.mark.parametrize("reverse_pair", [False, True])
def test_a8_freeze_seals_and_reports_balanced_zero_step_discordance(final_stage, monkeypatch, reverse_pair):
    candidate = final_stage.selection.with_name("candidate.json")
    monkeypatch.setattr(protocols, "STAGE_SELECTION", candidate)
    monkeypatch.setattr(evaluate.stage_wandb, "subprocess",
                        SimpleNamespace(check_output=lambda *_args, **_kwargs: "test-git-commit\n"))
    reports = []
    monkeypatch.setattr(evaluate.stage_wandb, "publish", lambda _args, _out, build: reports.extend(build()[2]))
    zero = sft_zero_step_arm(json.loads(final_stage.pilot.read_bytes()))["spec"]

    def balance_discordance(summary):
        key = f"{final_stage.base} vs {zero}"
        pair = summary["paired"][key]
        pair["table"].update(both_succeed=159, only_a=1, only_b=1, both_fail=39)
        if reverse_pair:
            summary["paired"][f"{zero} vs {final_stage.base}"] = summary["paired"].pop(key)

    rewrite_manifest(final_stage.pilot, balance_discordance, reseal=True)
    frozen = evaluate.main(final_stage.freeze)
    assert frozen["gate_flags"][zero] == dict(zero_step_rollout_parity=True, zero_step_discordant_starts=2)
    assert protocols.read_stage_selection(final_stage.locks) == frozen
    args = SimpleNamespace(pilot_summary=final_stage.pilot, sampler_summary=final_stage.sampler)
    assert evaluate.stage_pilot_evidence(args, final_stage.locks) == frozen
    report, = reports
    assert [zero, "zero_step_rollout_parity", True] in report["practice/rollout_gates"]["data"]
    assert [zero, 2] in report["practice/zero_step_discordant_starts"]["data"]


@pytest.mark.parametrize("pair_counts, cells", [
    pytest.param({}, {"both_fail": 39}, id="cell-sum"),
    pytest.param({}, {"only_a": 1, "both_fail": 39}, id="first-arm-marginal"),
    pytest.param({}, {"only_b": 1, "both_fail": 39}, id="second-arm-marginal"),
    pytest.param({"complete_pairs": 199}, {}, id="complete-pairs"),
    pytest.param({"incomplete_pairs": 1}, {}, id="incomplete-pairs"),
    pytest.param({"complete_pairs": 200.0}, {}, id="float-complete-pairs"),
    pytest.param({"incomplete_pairs": False}, {}, id="bool-incomplete-pairs"),
])
def test_a8_freeze_rejects_inconsistent_or_incomplete_pairs(final_stage, monkeypatch, pair_counts, cells):
    candidate = final_stage.selection.with_name("candidate.json")
    monkeypatch.setattr(protocols, "STAGE_SELECTION", candidate)

    def change_pair(summary):
        zero = sft_zero_step_arm(summary)["spec"]
        pair = summary["paired"][f"{final_stage.base} vs {zero}"]
        pair.update(pair_counts)
        pair["table"].update(cells)

    rewrite_manifest(final_stage.pilot, change_pair, reseal=True)
    with pytest.raises(ValueError, match="Stage 1 zero-step rollout parity failed for sft-continue"):
        evaluate.main(final_stage.freeze)
    assert not candidate.exists()


def test_a8_freeze_rejects_zero_step_receipt_without_bit_identity(final_stage, monkeypatch):
    candidate = final_stage.selection.with_name("candidate.json")
    monkeypatch.setattr(protocols, "STAGE_SELECTION", candidate)

    def fail_bit_identity(summary):
        sft_zero_step_arm(summary)["training"]["gates"]["zero_update_bit_identical"] = False

    rewrite_manifest(final_stage.pilot, fail_bit_identity, reseal=True)
    with pytest.raises(ValueError, match="passed action gates with zero-update parity"):
        evaluate.main(final_stage.freeze)
    assert not candidate.exists()


def test_stage_selection_is_written_once(final_stage, tmp_path, capsys, monkeypatch):
    original = final_stage.selection.read_bytes()
    locks = tmp_path / "locks"
    assert final_stage.frozen["lock_file_sha256"] == {
        path.name: sha256(path.read_bytes()).hexdigest() for path in locks.glob("*.json")}
    digest_path = final_stage.selection.with_suffix(".sha256")
    digest = sha256(original).hexdigest() + "\n"
    assert digest_path.read_text() == digest
    with pytest.raises(ValueError, match="already frozen"):
        evaluate.main(final_stage.freeze)
    with monkeypatch.context() as runner:
        runner.setenv("MICROVLA_STAGE1_STATE", str(tmp_path / "runner"))
        assert evaluate.main(final_stage.freeze) == final_stage.frozen
    rewrite_manifest(final_stage.pilot, lambda summary: summary.update(modal_cost=.5), reseal=True)
    with pytest.raises(ValueError, match="already frozen"):
        evaluate.main(final_stage.freeze)
    alternate = tmp_path / "alternate.json"
    for args in (final_stage.freeze, final_stage.args):
        with pytest.raises(SystemExit) as failure:
            evaluate.main([*args, "--selection", str(alternate)])
        assert failure.value.code == 2 and "unrecognized arguments: --selection" in capsys.readouterr().err
    assert not alternate.exists()
    assert final_stage.selection.read_bytes() == original
    assert digest_path.read_text() == digest


@pytest.mark.parametrize("name", ["final", "pools"])
def test_stage_selection_rejects_replaced_locks_even_with_an_intact_practice_lock(final_stage, name):
    locks = dict(final_stage.locks)
    locks[name] = protocols.seal_manifest(**dict(locks[name], generator_seed=0))
    with pytest.raises(ValueError, match="frozen lock digests"):
        protocols.read_stage_selection(locks)


@pytest.mark.parametrize("tamper", ["selection", "digest"])
def test_stage_final_checks_selection_file_and_sidecar(final_stage, modal_workers, tamper):
    if tamper == "selection":
        path = final_stage.selection
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        final_stage.selection.with_suffix(".sha256").write_text("0" * 64 + "\n")
    with pytest.raises(ValueError, match="does not match selection.sha256"):
        evaluate.main(final_stage.args)
    assert modal_workers.calls == [] and not final_stage.out.exists()


def test_stage_training_checks_selection_sidecar_before_packing(final_stage, tmp_path):
    from infra import modal_posttrain

    final_stage.selection.with_suffix(".sha256").write_text("0" * 64 + "\n")
    out = tmp_path / "train"
    args = ["--base", final_stage.base, "--out", str(out), "--locks", str(tmp_path / "locks"),
            "--pool", "pool", "--gate-decisions", "practice", "--demo-cache", "demos", "--mode", "rft",
            "--seed", "0", "--steps", "400", "--batch-size", "64", "--freeze", "vision+prefix", "--ema", ".999",
            "--lr", str(final_stage.frozen["learning_rates"]["rft"])]
    with pytest.raises(ValueError, match="does not match selection.sha256"):
        modal_posttrain.main(args)
    assert not out.exists()


@pytest.mark.parametrize("final_stage", [(1, 1, True)], indirect=True)
def test_stage_launcher_enforces_frozen_lr_before_packing(final_stage, tmp_path, monkeypatch):
    from infra import modal_posttrain

    class ReachedPack(Exception):
        pass

    def read_base(_):
        raise ReachedPack

    monkeypatch.setattr(modal_posttrain, "read_tiny", read_base)
    args = ["--base", final_stage.base, "--mode", "recap-dense", "--out", str(tmp_path / "fit"),
            "--locks", str(tmp_path / "locks"), "--pool", "pool", "--gate-decisions", "practice",
            "--steps", "400", "--batch-size", "64", "--ema", ".999", "--freeze", "vision+prefix"]
    with pytest.raises(ReachedPack):
        modal_posttrain.main([*args, "--lr", "3e-4"])
    with pytest.raises(ValueError, match="frozen Stage 1 selection"):
        modal_posttrain.main([*args, "--lr", "1e-4"])


@pytest.mark.parametrize("mode, seconds, movement, flip, stop", [
    ("recap", 1, .02, .007, False), ("rft", 1, .02, .007, True), ("recap", 3601, .02, .007, True),
    ("recap", 1, None, None, True), ("recap", 1, math.inf, .007, True),
    ("recap", 1, .02, None, False),
])
def test_a7_only_recap_flip_failures_within_budget_are_excludable(
        tmp_path, stage_failure_path, mode, seconds, movement, flip, stop):
    from infra.modal_posttrain import stage_fit_gate

    gates = dict(passed=False, reason=stage_evidence.FLIP_FAILURE_REASON, label_flip_passed=False,
                 zero_update_bit_identical=True, mean_abs_good_bad_action_delta=flip,
                 mean_abs_action_delta_vs_v1=movement)
    gate = stage_fit_gate(tmp_path, dict(gates=gates, completed_steps=400), None, seconds, 400,
                          excludable_mode=mode)
    assert gate["passed"] is False
    assert stage_failure_path.exists() == stop


@pytest.mark.parametrize("seed", [5, 6])
def test_a7_smoke_training_rejects_reserved_seeds_before_packing(final_stage, tmp_path, monkeypatch, seed):
    from infra import modal_posttrain

    monkeypatch.setattr(modal_posttrain, "read_tiny", lambda *_: pytest.fail("attempted to pack a reserved seed"))
    out = tmp_path / "smoke"
    args = ["--base", final_stage.base, "--mode", "rft", "--out", str(out), "--locks", str(tmp_path / "locks"),
            "--pool", "pool", "--demo-cache", "demos", "--smoke-gates", "--seed", str(seed),
            "--steps", "400", "--batch-size", "64", "--ema", ".999", "--freeze", "vision+prefix"]
    assert str(seed) in final_stage.locks["pools"]["pools"]
    with pytest.raises(ValueError, match="Training requires a Stage 1 pilot or analysis seed"):
        modal_posttrain.main(args)
    assert not out.exists()


def test_stage_runner_reuses_committed_fit_before_packing(final_stage, tmp_path, monkeypatch):
    from infra import modal_posttrain

    monkeypatch.setenv("MICROVLA_STAGE1_STATE", str(tmp_path / "runner"))
    monkeypatch.setattr(modal_posttrain, "read_tiny", lambda *_: pytest.fail("attempted to pack a completed fit"))
    spec = next(spec for spec in final_stage.specs if "/rft-0-400-" in spec)
    _, path, _ = evaluate.tiny_spec_parts(spec)
    out = path.parent
    receipt_path = out / "training.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt["config"].update(modal_posttrain.OFFLINE_SETTINGS)
    receipt_path.write_bytes(protocols.manifest_bytes(receipt))
    (out / "train.log").write_text("complete")
    protocols.write_manifest(out / "compute.json", dict(gpu="L4", gpu_seconds=1., modal_cost=.01))
    args = ["--base", final_stage.base, "--out", str(out), "--locks", str(tmp_path / "locks"),
            "--pool", "pool", "--gate-decisions", "practice", "--demo-cache", "demos", "--mode", "rft",
            "--seed", "0", "--steps", "400", "--batch-size", "64", "--freeze", "vision+prefix", "--ema", ".999",
            "--lr", "1e-4", "--wandb", "disabled"]
    assert modal_posttrain.main(args) == receipt
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checkpoint and Stage 1 training receipt disagree"):
        modal_posttrain.main(args)


def seed_practice_args(final_stage, tmp_path):
    checks = json.loads(final_stage.summaries[0].read_bytes())["checkpoints"]
    return ["--protocol", "stage", "--lock", str(tmp_path / "locks/practice.json"),
            "--out", str(tmp_path / "practice"), "--wandb", "disabled",
            "--policy", *(arm["spec"] for arm in checks)]


@pytest.mark.parametrize("missing_count", [1, 3])
def test_stage_practice_requires_training_receipts_before_spend(final_stage, tmp_path, modal_workers, missing_count):
    with final_stage.plan.open("a") as file:
        file.write("\n- `practice-starts-per-task: 10`\n")
    for spec in final_stage.specs[1:1 + missing_count]:
        _, path, _ = evaluate.tiny_spec_parts(spec)
        path.with_name("training.json").unlink()
    with pytest.raises(ValueError, match="Missing Stage 1 training receipt"):
        evaluate.main(seed_practice_args(final_stage, tmp_path))
    assert modal_workers.calls == [] and not (tmp_path / "practice").exists()


@pytest.mark.parametrize("field, reason", [
    ("pool_sha256", "share the same recorded pool"),
    ("demo_pack_sha256", "share the pilot demo and gate-decision digests"),
    ("demo_cache_admission", "valid demo_cache_admission"),
    ("gate_decisions_sha256", "share the pilot demo and gate-decision digests"),
    ("gate_recording_sha256", "share the pilot demo and gate-decision digests"),
    ("base_sha256", "v1 or qualifying fit evidence"),
])
def test_stage_practice_checks_lineage_before_100_start_submission(final_stage, tmp_path, modal_workers, field, reason):
    with final_stage.plan.open("a") as file:
        file.write("\n- `practice-starts-per-task: 10`\n")
    _, path, _ = evaluate.tiny_spec_parts(final_stage.specs[1])
    rewrite_manifest(path.with_name("training.json"), lambda receipt: receipt.update({field: "a" * 64}))
    with pytest.raises(ValueError, match=reason):
        evaluate.main(seed_practice_args(final_stage, tmp_path))
    assert modal_workers.calls == [] and not (tmp_path / "practice").exists()


def test_stage_practice_rejects_an_unpinned_reference_before_submission(final_stage, tmp_path, modal_workers):
    args = seed_practice_args(final_stage, tmp_path)
    _, trained, _ = evaluate.tiny_spec_parts(final_stage.specs[1])
    wrong = tmp_path / "alternate-v1.pt"
    wrong.write_bytes(b"alternate reference")
    receipt = json.loads(trained.with_name("training.json").read_bytes())
    receipt["checkpoint_sha256"] = checkpoint_digest(wrong)
    protocols.write_manifest(wrong.with_name("training.json"), receipt)
    args[args.index(final_stage.base)] = f"tiny:{wrong}"
    with pytest.raises(ValueError, match="exactly one v1 Euler reference"):
        evaluate.main(args)
    assert modal_workers.calls == [] and not (tmp_path / "practice").exists()


@pytest.mark.parametrize("final_stage", [(1, 1, True)], indirect=True)
@pytest.mark.parametrize("recipe, field, value, reason", [
    ("sft-continue", None, None, "zero-update parity"),
    ("rft", "zero_update_bit_identical", False, "zero-update parity"),
    ("recap", "mean_abs_action_delta_vs_v1", None, "finite movement"),
    ("sft-continue", "decisions", None, "64 decisions and noise seed 0"),
    ("rft", "decisions", 1, "64 decisions and noise seed 0"),
    ("rft", "decisions", 64.0, "64 decisions and noise seed 0"),
    ("recap", "noise_seed", None, "64 decisions and noise seed 0"),
    ("recap-dense", "noise_seed", 1, "64 decisions and noise seed 0"),
    ("recap-dense", "noise_seed", False, "64 decisions and noise seed 0"),
    ("recap-dense", "mean_abs_good_bad_action_delta", .009, "passed label flip"),
    ("recap-time-potential", "mean_abs_good_bad_action_delta", None, "passed label flip"),
    ("recap-dense", "label_flip_passed", False, "passed label flip"),
    ("recap-time-potential", "mean_abs_good_bad_action_delta", "0.01", "passed label flip"),
])
def test_stage_rejects_incomplete_action_gates_before_practice_and_final_spend(
        final_stage, tmp_path, modal_workers, recipe, field, value, reason):
    practice = final_stage.summaries[0]
    checks = json.loads(practice.read_bytes())["checkpoints"]
    spec = next(arm["spec"] for arm in checks if arm.get("training", {}).get("recipe") == recipe)
    _, path, _ = evaluate.tiny_spec_parts(spec)
    receipt_path = path.with_name("training.json")

    def update_receipt(receipt):
        if field is None:
            receipt["gates"] = {"passed": True}
        elif value is None:
            receipt["gates"].pop(field)
        else:
            receipt["gates"][field] = value

    rewrite_manifest(receipt_path, update_receipt)
    updated_gates = json.loads(receipt_path.read_bytes())["gates"]
    checkpoint_sha = checkpoint_digest(path)
    receipt_sha = checkpoint_digest(receipt_path)

    def bind_practice(summary):
        for arm in summary["checkpoints"]:
            if arm["sha256"] == checkpoint_sha:
                arm["training"]["gates"] = updated_gates
                arm["training_receipt_sha256"] = receipt_sha

    rewrite_manifest(practice, bind_practice, reseal=True)
    for args in (seed_practice_args(final_stage, tmp_path), final_stage.args):
        with pytest.raises(ValueError, match=reason):
            evaluate.main(args)
    assert modal_workers.calls == [] and not final_stage.out.exists() and not (tmp_path / "practice").exists()


@pytest.mark.parametrize("field, value, reason", [
    ("mean_abs_action_delta_vs_v1", float("nan"), "finite movement"),
    ("mean_abs_good_bad_action_delta", float("inf"), "passed label flip"),
])
def test_stage_practice_rejects_nonfinite_action_measurements(final_stage, tmp_path, modal_workers, field, value, reason):
    spec = next(spec for spec in final_stage.specs if spec.startswith("recap:"))
    _, path, _ = evaluate.tiny_spec_parts(spec)
    receipt_path = path.with_name("training.json")
    receipt = json.loads(receipt_path.read_bytes())
    receipt["gates"][field] = value
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=reason):
        evaluate.main(seed_practice_args(final_stage, tmp_path))
    assert modal_workers.calls == [] and not (tmp_path / "practice").exists()


@pytest.mark.parametrize("starts_per_task, wrong_value", [(20, 10), (10, 20)])
def test_stage_analysis_seed_practice_uses_plan_budget_before_spend(
        final_stage, tmp_path, modal_workers, starts_per_task, wrong_value):
    if starts_per_task == 10:
        with final_stage.plan.open("a") as file:
            file.write("\n  - `practice-starts-per-task: 10`\n")
    out = tmp_path / "practice"
    args = seed_practice_args(final_stage, tmp_path)
    with pytest.raises(ValueError, match=f"PLAN's analysis-seed practice gate requires {starts_per_task}"):
        evaluate.main([*args, "--practice-starts-per-task", str(wrong_value)])
    assert modal_workers.calls == [] and not out.exists()
    spend.stage_failure_path().unlink()
    modal_workers.success = lambda job: not job["_arm"].startswith("recap-bad:")
    summary = evaluate.main(args)
    starts = final_stage.locks["practice"]["jobs"]
    expected = [job["noise_seed"] for task in protocols.TASKS
                for job in [job for job in starts if job["task_id"] == task][:starts_per_task]]
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [row["noise_seed"] for row in rows if row["arm"] == "v1"] == expected
    assert len(modal_workers.calls) == summary["planned_starts"] == summary["valid_starts"] == 10 * starts_per_task
    assert summary["practice_starts_per_task"] == starts_per_task
    assert summary["lock_sha256"] == final_stage.locks["practice"]["sha256"]
    assert summary["analysis_seed_gate"] == dict(seed=0, passed=True)


def test_stage_pilot_practice_uses_200_starts_with_an_amended_plan(final_stage, tmp_path, modal_workers):
    with final_stage.plan.open("a") as file:
        file.write("\n- `practice-starts-per-task: 10`\n")
    pilot = json.loads(final_stage.pilot.read_text())
    specs = [arm["spec"] for arm in pilot["checkpoints"]]
    args = ["--protocol", "stage", "--lock", str(tmp_path / "locks/practice.json"), "--policy", *specs,
            "--out", str(tmp_path / "pilot-practice"), "--wandb", "disabled"]
    with pytest.raises(ValueError, match="Pilot and sampler practice requires 20 starts per task"):
        evaluate.main([*args, "--practice-starts-per-task", "10"])
    assert modal_workers.calls == []
    spend.stage_failure_path().unlink()
    summary = evaluate.main(args)
    assert len(modal_workers.calls) == summary["planned_starts"] == 200


@pytest.mark.parametrize("field", ["pool_sha256", *stage_evidence.COMMON_DIGESTS])
def test_stage_pilot_checks_all_arm_lineage_before_submission(final_stage, tmp_path, modal_workers, field):
    pilot = json.loads(final_stage.pilot.read_bytes())
    specs = [arm["spec"] for arm in pilot["checkpoints"]]
    assert len(specs) == 30
    kind, checkpoint, beta = evaluate.tiny_spec_parts(specs[-1])
    assert kind == "recap-bad"
    # Keep the good-label arm on the original receipt so only the bad-label arm differs.
    alternate = tmp_path / "alternate" / "latest.pt"
    alternate.parent.mkdir()
    alternate.write_bytes(checkpoint.read_bytes())
    receipt = alternate.with_name("training.json")
    receipt.write_bytes(checkpoint.with_name("training.json").read_bytes())
    rewrite_manifest(receipt, lambda training: training.update({field: "a" * 64}))
    specs[-1] = evaluate.tiny_policy_spec(kind, alternate, beta)

    out = tmp_path / "pilot-practice"
    args = ["--protocol", "stage", "--lock", str(tmp_path / "locks/practice.json"), "--policy", *specs,
            "--out", str(out), "--wandb", "disabled"]
    with pytest.raises(ValueError, match="pilot receipts must share the pool, demo, gate-decision and gate-recording"):
        evaluate.main(args)
    assert modal_workers.calls == [] and not out.exists()


@pytest.mark.parametrize("all_rates", [False, True])
def test_a7_direct_pilot_practice_blocks_excluded_trial_before_submission(final_stage, tmp_path, modal_workers, all_rates):
    summary = json.loads(final_stage.pilot.read_bytes())
    sparse = [arm for arm in summary["checkpoints"] if arm["spec"].startswith("recap:")
              and arm["training"]["config"]["mode"] == "recap"]
    trials = [arm for arm in sparse if arm["training"]["completed_steps"] == 400]
    blocked = next(arm for arm in sparse if arm["training"]["completed_steps"] == 0) if all_rates else trials[0]
    kind, checkpoint, beta = evaluate.tiny_spec_parts(blocked["spec"])
    copy = tmp_path / "alternate-fit/latest.pt"
    copy.parent.mkdir()
    copy.write_bytes(checkpoint.read_bytes())
    copy.with_name("training.json").write_bytes(checkpoint.with_name("training.json").read_bytes())
    events = []
    for arm in (trials if all_rates else trials[:1]):
        failed = arm["training"]
        failed.update(qualifying=False)
        failed["gates"].update(passed=False, reason=stage_evidence.FLIP_FAILURE_REASON,
                               label_flip_passed=False, mean_abs_good_bad_action_delta=.007)
        lr = failed["config"]["lr"]
        path = stage_evidence.exclusion_fit_receipt("recap", 100, lr)
        path.with_name("latest.pt").unlink()
        path.write_bytes(protocols.manifest_bytes(failed))
        events.append(stage_evidence.canonical_exclusion_event("recap", 100, lr, stage_exclusions.FLIP_GATE,
                                                                 final_stage.locks))
    stage_exclusions.record(events, locks=final_stage.locks)
    out = tmp_path / "direct-pilot"
    args = ["--protocol", "stage", "--lock", str(tmp_path / "locks/practice.json"),
            "--policy", final_stage.base, evaluate.tiny_policy_spec(kind, copy, beta), "--out", str(out),
            "--wandb", "disabled"]
    with pytest.raises(ValueError, match="pilot practice arm is excluded by the gate ledger"):
        evaluate.main(args)
    assert modal_workers.calls == [] and not out.exists()


@pytest.mark.parametrize("failure, reason", [
    ("sft-continue", "collapse gate failed"), ("rft", "collapse gate failed"), ("recap", "collapse gate failed"),
    ("recap-dense", "collapse gate failed"), ("recap-time-potential", "collapse gate failed"),
    ("voided", "Incomplete Stage 1 practice outcomes"),
])
def test_stage_seed_practice_persists_failed_gate_and_exits(
        final_stage, tmp_path, modal_workers, failure, reason, monkeypatch, stage_failure_path):
    args = seed_practice_args(final_stage, tmp_path)
    out = tmp_path / "practice"
    published = []

    def observe_publication(args, directory, build, *, local_only):
        assert args.wandb == "online" and directory == out and local_only
        assert reason in json.loads(stage_failure_path.read_text())["error"]
        assert (out / "summary.json").is_file()
        published.append(directory)

    atomic_bytes = evaluate.atomic_bytes

    def observe_results(path, data):
        if path == out / "results.jsonl":
            assert reason in json.loads(stage_failure_path.read_text())["error"]
        return atomic_bytes(path, data)

    monkeypatch.setattr(evaluate.stage_wandb, "publish", observe_publication)
    monkeypatch.setattr(evaluate, "atomic_bytes", observe_results)
    checks = json.loads(final_stage.summaries[0].read_bytes())["checkpoints"]
    trained = {arm["training"]["config"]["mode"]: arm["spec"] for arm in checks
               if "training" in arm and not arm["spec"].startswith("recap-bad:")}
    modal_workers.success = lambda job: job["_arm"] != trained.get(failure) and not job["_arm"].startswith("recap-bad:")
    if failure == "voided":
        modal_workers.mismatch = (0, trained["rft"])
    with pytest.raises(SystemExit, match=reason) as exit_info:
        evaluate.main([*args, "--wandb", "online"])
    assert exit_info.value.code != 0 and len(modal_workers.calls) == 200
    assert published == [out]
    assert (out / "results.jsonl").is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sha256"] == protocols.manifest_sha256(summary)
    gate = summary["analysis_seed_gate"]
    assert gate["seed"] == 0 and gate["passed"] is False and reason in gate["reason"]


def test_a7_analysis_practice_label_failure_excludes_all_seeds(
        final_stage, tmp_path, modal_workers, stage_failure_path):
    args = seed_practice_args(final_stage, tmp_path)
    out = final_stage.out.parent / "practice-0"
    args[args.index("--out") + 1] = str(out)
    dense = next(spec for spec in final_stage.specs if "/recap-dense-0/" in spec)
    bad = dense.replace("recap:", "recap-bad:")
    modal_workers.success = lambda job: job["_arm"] == bad or not job["_arm"].startswith("recap-bad:")
    summary = evaluate.main(args)
    assert summary["analysis_seed_gate"] == dict(seed=0, passed=False, excluded_variants=["recap-dense"])
    failure, = stage_exclusions.read(locks=final_stage.locks)
    assert (failure["variant"], failure["seed"], failure["gate"]) == ("recap-dense", 0, "good>bad")
    assert not stage_failure_path.exists()
    attempts = len(modal_workers.reservations)
    assert evaluate.main(args) is None
    assert len(modal_workers.reservations) == attempts
    assert json.loads((out / "summary.json").read_bytes()) == summary
    assert not stage_failure_path.exists()
    final_args = [str(out / "summary.json") if arg == str(final_stage.summaries[0]) else arg
                  for arg in final_stage.args]
    final_args = [arg for arg in final_args if not arg.startswith("recap:") or "/recap-dense-" not in arg]
    final = evaluate.main(final_args)
    assert len(final["checkpoints"]) == 21
    assert not any(arm["arm"].startswith("recap-dense:") for arm in final["checkpoints"])
    marker = json.loads((final_stage.out / "run-id.json").read_bytes())
    assert marker["exclusions_sha256"] == stage_exclusions.digest([failure])
    _, checkpoint, _ = evaluate.tiny_spec_parts(dense)
    rewrite_manifest(checkpoint.with_name("compute.json"), lambda compute: compute.update(gpu_seconds=3601))
    with pytest.raises(ValueError, match="GPU time within the registered cap"):
        stage_exclusions.read(locks=final_stage.locks)


def test_stage_final_admits_only_the_plan_practice_budget(final_stage, modal_workers):
    def halve_practice(summary):
        summary.update(practice_starts_per_task=10, planned_starts=100, valid_starts=100)
        for stats in summary["arms"].values():
            stats.update(episodes=100, successes=stats["successes"] // 2, rate=(stats["successes"] // 2) / 100)

    for path in final_stage.summaries:
        rewrite_manifest(path, halve_practice, reseal=True)
    with pytest.raises(ValueError, match="20 locked starts per task"):
        evaluate.main(final_stage.args)
    assert modal_workers.calls == []
    spend.stage_failure_path().unlink()
    with final_stage.plan.open("a") as file:
        file.write("\n### Analysis gate amendment\n\n- `practice-starts-per-task: 10`\n")
    assert evaluate.main(final_stage.args)["planned_starts"] == 10
    assert len(modal_workers.calls) == 10


def test_stage_final_refuses_to_mix_two_passing_practice_runs_for_one_seed(final_stage, tmp_path, modal_workers):
    practice_args = seed_practice_args(final_stage, tmp_path)
    modal_workers.success = lambda job: not job["_arm"].startswith("recap-bad:")
    original = evaluate.main(practice_args)
    assert original["analysis_seed_gate"] == dict(seed=0, passed=True)

    alternate_out = tmp_path / "alternate-practice"
    replacements = {}
    for arm in original["checkpoints"]:
        if arm.get("training", {}).get("recipe") not in ("sft-continue", "rft"):
            continue
        kind, checkpoint, beta = evaluate.tiny_spec_parts(arm["spec"])
        alternate = tmp_path / "alternate-fit" / checkpoint.parent.name / checkpoint.name
        alternate.parent.mkdir(parents=True)
        alternate.write_bytes(checkpoint.read_bytes() + b" alternate")
        receipt = json.loads(checkpoint.with_name("training.json").read_bytes())
        receipt["checkpoint_sha256"] = checkpoint_digest(alternate)
        protocols.write_manifest(alternate.with_name("training.json"), receipt)
        replacements[arm["spec"]] = evaluate.tiny_policy_spec(kind, alternate, beta)
    assert len(replacements) == 2
    alternate_args = [replacements.get(arg, arg) for arg in practice_args]
    alternate_args[alternate_args.index("--out") + 1] = str(alternate_out)
    alternate = evaluate.main(alternate_args)
    assert alternate["analysis_seed_gate"] == dict(seed=0, passed=True)
    assert original["sha256"] != alternate["sha256"]
    modal_workers.calls.clear()

    final_args = [str(tmp_path / "practice/summary.json") if arg == str(final_stage.summaries[0]) else arg
                  for arg in final_stage.args]
    mixed_args = list(final_args)
    original_spec = next(iter(replacements))
    mixed_args[mixed_args.index(original_spec)] = replacements[original_spec]
    with pytest.raises(ValueError, match="Missing checkpoint-bound"):
        evaluate.main(mixed_args)
    for args in (mixed_args, final_args):
        with pytest.raises(ValueError, match="exactly one practice summary digest for seed 0"):
            evaluate.main([*args, str(alternate_out / "summary.json")])
    assert modal_workers.calls == [] and not final_stage.out.exists()


@pytest.mark.parametrize("field, value, reason", [
    ("lr", 1e-4, "frozen Stage 1 selection"), ("label_lr", .002, "label lr"),
    ("label_dropout", .1, "label dropout"), ("selection_sha256", None, "frozen Stage 1 selection"),
    ("value_steps", 301, "pinned critic budget"), ("critic_folds", 4, "pinned critic budget"),
    ("critic_batch_size", 128, "pinned critic budget"), ("critic_lr", .002, "pinned critic budget"),
    ("critic_feature_precision", "fp32", "pinned critic budget"),
    ("demo_pack_sha256", "a" * 64, "share the pilot demo and gate-decision digests"),
    ("gate_decisions_sha256", "a" * 64, "share the pilot demo and gate-decision digests"),
    ("pool_lock_sha256", "a" * 64, "locked Flow-SDE pool"), ("pool_sampler", "euler", "locked Flow-SDE pool"),
    ("progress_sha256", "a" * 64, "locked Flow-SDE pool"),
    ("pool_sha256", "a" * 64, "share the same recorded pool"),
    ("seed", 100, "excludes the pilot"), ("seed", 5, "every analysis seed"), ("seed", 6, "every analysis seed"),
    ("beta", 0., "Invalid Stage 1 deployment"),
    ("collapse", 139, "collapse gate failed"), ("bad_label", 155, "analysis practice exclusions disagree"),
    ("missing_practice", None, "Missing checkpoint-bound"), ("summary_digest", None, "match its digest"),
    ("receipt_digest", None, "Missing checkpoint-bound"),
    ("practice_starts_per_task", 10, "20 locked starts per task"),
    ("zero_step", None, "zero-step rollout parity failed"),
])
def test_stage_final_refuses_missing_or_failed_evidence_before_spend(final_stage, modal_workers, field, value, reason):
    spec = next(spec for spec in final_stage.specs if spec.startswith("recap:"))
    _, path, _ = evaluate.tiny_spec_parts(spec)
    receipt = path.with_name("training.json")
    if field in {"lr", "label_lr", "label_dropout", "seed", *protocols.STAGE_RECAP_CRITIC}:
        rewrite_manifest(receipt, lambda r: r["config"].update({field: value}))
    elif field == "beta":
        final_stage.args[final_stage.args.index(spec)] = spec.replace("@beta=1.0", "@beta=0.0")
    elif field in {"collapse", "bad_label"}:
        target = spec.replace("recap:", "recap-bad:") if field == "bad_label" else spec
        rewrite_manifest(final_stage.summaries[0],
                         lambda summary: summary["arms"][target].update(successes=value,
                                                                        rate=value / summary["planned_starts"]),
                         reseal=True)
    elif field == "summary_digest":
        rewrite_manifest(final_stage.summaries[0], lambda summary: summary.update(modal_cost=.5))
    elif field == "practice_starts_per_task":
        rewrite_manifest(final_stage.summaries[0], lambda summary: summary.update({field: value}), reseal=True)
    elif field == "missing_practice":
        final_stage.args.remove(str(final_stage.summaries[0]))
    elif field == "receipt_digest":
        receipt.write_bytes(receipt.read_bytes() + b"\n")
    elif field == "zero_step":
        def change_zero_step_wins(summary):
            zero = sft_zero_step_arm(summary)["spec"]
            stats = summary["arms"][zero]
            wins = stats["successes"] - 1
            stats.update(successes=wins, rate=wins / stats["episodes"])
            pair = summary["paired"][f"{final_stage.base} vs {zero}"]
            pair["table"].update(both_succeed=wins, only_a=1)
            pair["rate_difference_a_minus_b"] = 1 / pair["complete_pairs"]

        rewrite_manifest(final_stage.pilot, change_zero_step_wins, reseal=True)
    else:
        rewrite_manifest(receipt, lambda r: r.update({field: value}))
    with pytest.raises(ValueError, match=reason):
        evaluate.main(final_stage.args)
    assert modal_workers.calls == [] and not final_stage.out.exists()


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
