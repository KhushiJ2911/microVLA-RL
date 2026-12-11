"""Stage 2 collection receipts and read-only Stage 1 artifact imports."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from core import protocols as p, stage2_protocol as s, stage_evidence
from core.policies import read_tiny, tiny_policy_spec
from core.rollout import Results
from core.stage2_layout import input_path
from methods.recap import pack_gate_decisions, stage_recording
from methods.sft import pack_subset


S1_DEMOS_PER_TASK = 5


def recording_index(episodes, receipt, lock):
    shaped = lock["protocol"] == "stage1-pool-v1" or receipt.get("producer") == s.PPO_DENSE
    if shaped and receipt.get("progress_sha256") != s.PROGRESS_SHA256:
        raise ValueError("Recording lacks the pinned PPO-dense progress digest")
    groups = Counter((ep.task, ep.reset) for ep in episodes)
    if (len(episodes) != s.EPISODES or set(groups.values()) != {4}
            or Counter(task for task, _ in groups) != dict.fromkeys(p.TASKS, 20)):
        raise ValueError("Stage 2 recording needs exactly 20 complete four-replica groups per task")
    starts = set(groups)
    jobs = [job for job in lock["jobs"] if (job["task_id"], job["reset_seed"]) in starts]
    ordered = sorted(zip(jobs, episodes, strict=True),
                     key=lambda pair: (pair[0]["task_id"], pair[0]["reset_seed"], pair[0]["replica_id"]))
    if any((job["task_id"], job["reset_seed"]) != ep.start for job, ep in ordered):
        raise ValueError("Stage 2 recording order disagrees with its locked episodes")
    names = [Path(ep.shard).name for _, ep in ordered]
    if len(set(names)) != s.EPISODES:
        raise ValueError("Stage 2 recording reuses a trajectory shard")
    return p.seal_manifest(
        manifest_sha256=lock["sha256"], recording_sha256=receipt["sha256"], sampler=receipt["sampler"],
        behavior_sha256=episodes[0].behavior, episodes=len(episodes), decisions=sum(ep.decisions for ep in episodes),
        **({"producer": receipt["producer"]} if "producer" in receipt else {}),
        **({"progress_sha256": receipt["progress_sha256"]} if shaped else {}),
        shards={name: receipt["shard_sha256"][name] for name in names},
        resets={Path(ep.shard).name: ep.reset for ep in episodes}, shard_order=names,
        pairing_sha256=p.manifest_sha256(dict(pairing=receipt["pairing"])) if "pairing" in receipt else None,
        per_task={str(task): dict(episodes=80, successes=sum(ep.success for ep in episodes if ep.task == task))
                  for task in p.TASKS})


def round1_index(directory, lock):
    directory = input_path(directory)
    for name in ("manifest.json", "collection.json", "results.jsonl", "collection-manifest.json", "shards", "videos"):
        input_path(directory / name)
    # Validate the full Stage 1 pool, then expose only the locked half to the Flow-SDE learners.
    authorized = set(lock["round_one_group_ids"])
    starts = {(job["task_id"], job["reset_seed"]) for job in lock["jobs"] if job["group_id"] in authorized}
    for line in (directory / "results.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        for name in ("trajectory", "video"):
            if row.get(name):
                input_path(directory / row[name])
    episodes, receipt = stage_recording(directory, lock)
    if receipt["sampler"] != "flow-sde":
        raise ValueError("Stage 2 requires the original Flow-SDE Stage 1 pool")
    return recording_index([ep for ep in episodes if ep.start in starts], receipt, lock)


def demo_evidence(cache, base, temporary_root, expected_pack):
    from infra.modal_posttrain import checkpoint_demo_ids, stage_demo_ids

    checkpoint, digest = read_tiny(base)
    if digest != p.V1_SHA256 or checkpoint["config"]["image_size"] != 96:
        raise ValueError("Stage 2 demo admission requires the pinned 96 px v1")
    cache = input_path(cache)
    for path in cache.iterdir():
        input_path(path)
    ids, admission = stage_demo_ids(cache, checkpoint_demo_ids(checkpoint), checkpoint)
    with TemporaryDirectory(prefix="demo-admission-", dir=temporary_root) as tmp:
        pack = Path(tmp) / "demos.npz"
        pack_subset(cache, S1_DEMOS_PER_TASK, 0, pack, episode_ids=ids, verbose=False)
        pack_digest = s.digest(pack)
    verify_demo_pack(pack_digest, expected_pack)
    files = {path.name: s.digest(path) for path in sorted(cache.glob("*.bin"))}
    return p.seal_manifest(demo_episode_ids=sorted(set(ids)), demo_cache_admission=admission,
                           demo_pack_sha256=pack_digest, cache_manifest_sha256=s.digest(cache / "manifest.json"),
                           cache_files=files, image_size=96, demos_per_task=S1_DEMOS_PER_TASK, pack_seed=0)


def verify_demo_pack(actual, expected):
    if actual != expected or not stage_evidence.is_digest(expected):
        raise ValueError("Stage 2 demo pack differs from the frozen Stage 1 selection")


def verify_collection_pairing(indexes):
    if len(indexes) < 2 or len({(index["manifest_sha256"], index["pairing_sha256"])
                               for index in indexes}) != 1 or not stage_evidence.is_digest(indexes[0]["pairing_sha256"]):
        raise ValueError("Stage 2 round-2 trials disagree on locked settled hashes or noise identity")


def collect(out, locked, checkpoint, behavior, *, spend_cap, max_containers, producer="v1", sampler="euler"):
    from infra.modal_app import RolloutConfig, _worker_signature, collect_modal
    from core.stage2_collection import ExactGroups

    if s.digest(checkpoint) != behavior:
        raise ValueError("Stage 2 collection checkpoint differs from locked behavior")
    if producer not in ("v1", *s.METHODS) or sampler != ("flow-sde" if producer in s.FLOW_METHODS else "euler"):
        raise ValueError("Stage 2 collection producer and sampler disagree")
    if producer == s.PPO_DENSE:
        from methods.progress import version_sha256

        if version_sha256() != s.PROGRESS_SHA256:
            raise ValueError("PPO-dense requires the pinned progress source before collection")
    spec = tiny_policy_spec("stage2-euler" if producer in s.EULER_METHODS else "tiny", checkpoint)
    grouped = locked["protocol"] in ("stage2-round1-euler-v1", "stage2-round2-v1")
    exact = ExactGroups(out) if grouped else None
    jobs = p.stage_collection_jobs(locked, sampler, producer=producer)
    config = RolloutConfig()
    receipt_path = out / "collection-manifest.json"
    with Results(out, completion_path=receipt_path) as results:
        p.write_manifest(out / "manifest.json", locked)
        p.write_manifest(out / "collection.json", dict(lock_sha256=locked["sha256"], sampler=sampler, policy_spec=spec,
                                                       producer=producer))
        if not results.completed:
            collect_modal(results, spec, jobs, record=True, shard_size=4, config=config,
                          spend_cap=spend_cap, max_containers=max_containers, original=True,
                          expected_sha256=behavior, exact=exact)
        if exact is not None:
            exact.recover(results, complete=True)
        episodes, receipt = stage_recording(out, locked, collecting=not results.completed,
                                           worker_signature=_worker_signature(config), behavior_sha256=behavior,
                                           expected_sampler=sampler, expected_producer=producer)
        if grouped:
            p.write_manifest(out / "index.json", recording_index(episodes, receipt, locked))
            retained = {name: sum(path.stat().st_size for path in (out / name).rglob("*") if path.is_file())
                        for name in ("group-attempts", "shards")}
            retained["collection_metadata"] = len(p.manifest_bytes(receipt)) + sum(
                (out / name).stat().st_size for name in ("manifest.json", "collection.json", "results.jsonl",
                                                        "index.json"))
            p.write_manifest(out / "storage.json", p.seal_manifest(retained_bytes=sum(retained.values()),
                                                                 bytes_by_directory=retained))
        else:
            gate_path = out / "gate.npz"
            key_path = out / "gate-keys.json"
            if not gate_path.exists() or not key_path.exists():
                # A small permanent gate pack, written atomically independently of the rollouts.
                with TemporaryDirectory(dir=out) as tmp:
                    packed = Path(tmp) / "gate.npz"
                    keys = Path(tmp) / key_path.name
                    pack_gate_decisions(episodes, packed, key_path=keys)
                    keys.replace(key_path)
                    packed.replace(gate_path)
            p.write_manifest(out / "gate.json", p.seal_manifest(gate_pack_sha256=s.digest(gate_path),
                                                               gate_keys_sha256=s.digest(key_path),
                                                               gate_recording_sha256=receipt["sha256"]))
        p.write_manifest(receipt_path, receipt)
    return receipt


def import_anchor(stage1_run, locks, selection, seed, round_one, method):
    recipe = s.ANCHORS[method]
    checkpoint = input_path(stage1_run / f"{recipe}-{seed}" / "latest.pt")
    training_path = input_path(checkpoint.with_name("training.json"))
    practice_path = input_path(stage1_run / f"practice-{seed}" / "summary.json")
    if training_path.parent != checkpoint.parent:
        raise ValueError("Stage 1 anchor checkout is inconsistent")
    digest = s.digest(checkpoint)
    training, training_sha = stage_evidence.read_training(checkpoint, digest)
    if s.digest(training_path) != training_sha:
        raise ValueError("Stage 1 anchor training receipt changed")
    mode = stage_evidence.validate_training(training, locks, seed=seed, steps=400)
    stage_evidence.check_analysis_lineage(training, selection, seed, {}, str(checkpoint))
    summary = stage_evidence.read_practice_summary(practice_path, locks["practice"],
                                                  starts_per_task=p.stage_practice_starts_per_task())
    if (mode != recipe or training["recipe"] != recipe or training["config"]["lr"] != selection["learning_rates"][recipe]
            or (method == "sft" and training["config"]["lr"] != 1e-4)
            or training["selection_sha256"] != selection["sha256"]
            or training["pool_sha256"] != round_one["recording_sha256"]):
        raise ValueError(f"Stage 1 {recipe} anchor lineage changed for seed {seed}")
    matched = [arm for arm in summary["checkpoints"] if arm["sha256"] == digest
               and arm.get("training_receipt_sha256") == training_sha and arm.get("training") == training]
    if len(matched) != 1:
        raise ValueError(f"Stage 1 practice receipt does not admit the {recipe} anchor for seed {seed}")
    arm, = matched
    stage_evidence.check_deployment(arm["spec"], recipe)
    stage_evidence.check_collapse_and_labels(summary, arm, recipe)
    return dict(arm=f"{method}:{seed}", spec=tiny_policy_spec("tiny", checkpoint), sha256=digest,
                training_sha256=training_sha,
                stage1=dict(selection_sha256=selection["sha256"], pool_sha256=training["pool_sha256"],
                            demo_pack_sha256=training["demo_pack_sha256"], practice_sha256=summary["sha256"],
                            gate_sha256=sha256(p.manifest_bytes(training["gates"])).hexdigest()))
