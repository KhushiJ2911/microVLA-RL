"""Stage 2 collection receipts and read-only Stage 1 artifact imports."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from core import protocols as p, stage2_protocol as s, stage_evidence
from core.policies import read_tiny, tiny_policy_spec
from core.rollout import Results, SETTLED_FIELDS, STAGE2_PAIRING_FIELDS, chunk_seed
from core.stage2_euler_data import edit_hashes
from core.stage2_evidence import compare_settled, render_counts
from core.stage2_layout import input_path
from methods.recap import pack_gate_decisions, stage_recording
from methods.sft import pack_subset


S1_DEMOS_PER_TASK = 5
ANCHOR_RATES = {"rft": 3e-5, "sft-continue": 1e-4}


def stage1_inventory(root, registry):
    """Freeze metadata bytes and the original shard/video digests checked by stage_recording."""
    paths = [registry / "selection.json", registry / "selection.sha256", registry / "locks/locks.sha256",
             *(registry / "locks" / f"{name}.json" for name in p.STAGE_RNG)]
    for seed in s.SEEDS:
        paths.append(root / f"practice-{seed}/summary.json")
        paths.extend(root / f"{recipe}-{seed}" / name for recipe in s.ANCHORS.values()
                     for name in ("latest.pt", "training.json"))
    files = {}
    for name in ("gate-decisions", *(f"pool-{seed}" for seed in (s.PILOT, *s.SEEDS))):
        folder = root / name
        paths.extend(folder / filename for filename in (
            "manifest.json", "collection.json", "results.jsonl", "collection-manifest.json"))
        receipt = s.read_sealed(folder / "collection-manifest.json")
        files.update({str(folder / "shards" / shard): digest for shard, digest in receipt["shard_sha256"].items()})
        if name == f"pool-{s.PILOT}":
            for row in map(json.loads, (folder / "results.jsonl").read_bytes().splitlines()):
                if row.get("video"):
                    files[str(folder / row["video"])] = row["video_sha256"]
    files.update({str(path): s.digest(input_path(path)) for path in paths})
    return p.seal_manifest(files=files)


def recheck_inventory(inventory, *directories):
    for name, expected in inventory["files"].items():
        path = Path(name)
        if directories and not any(path.is_relative_to(directory) for directory in directories):
            continue
        if input_path(path) != path or s.digest(path) != expected:
            raise ValueError(f"Stage 1 snapshot changed since preflight: {name}")


def check_anchor_config(config, recipe, seed):
    expected = dict(mode=recipe, seed=seed, steps=400, batch_size=64, lr=ANCHOR_RATES[recipe],
                    demo_frac=1. if recipe == "sft-continue" else .25, freeze="vision+prefix",
                    ema=.999, precision="bf16", gpu_seconds_cap=3600)
    if p.manifest_bytes(config) != p.manifest_bytes(expected):
        raise ValueError(f"Stage 1 {recipe} anchor differs from its frozen recipe")


def check_stage1_snapshot(root):
    """Refuse missing Stage 1 inputs before reading any checkpoint or submitting a worker."""
    def require(path):
        if not input_path(path).is_file():
            raise ValueError(f"Missing Stage 1 snapshot file {path}")

    for seed in s.SEEDS:
        for recipe in s.ANCHORS.values():
            for name in ("latest.pt", "training.json"):
                require(root / f"{recipe}-{seed}" / name)
        require(root / f"practice-{seed}/summary.json")
    for seed in (s.PILOT, *s.SEEDS):
        for name in ("manifest.json", "collection.json", "results.jsonl", "collection-manifest.json"):
            require(root / f"pool-{seed}" / name)
    gate = root / "gate-decisions"
    for name in ("manifest.json", "collection.json", "results.jsonl", "collection-manifest.json"):
        require(gate / name)
    receipt = s.read_sealed(gate / "collection-manifest.json")
    shards = receipt.get("shard_sha256", {})
    if not shards or len(shards) != receipt.get("episodes"):
        raise ValueError("Incomplete Stage 1 gate-decisions shard inventory")
    for name in shards:
        if Path(name).name != name or not name.endswith(".npz"):
            raise ValueError("Invalid Stage 1 gate-decisions shard path")
        require(gate / "shards" / name)


def verify_stage1_snapshot(root, locks, selection):
    """Use the same Stage 1 recording and anchor admissions as the later imports."""
    gate = root / "gate-decisions"
    _, receipt = stage_recording(gate, locks["practice"])
    if receipt["sha256"] != selection["gate_recording_sha256"]:
        raise ValueError("Stage 1 gate recording differs from the frozen selection")
    for seed in (s.PILOT, *s.SEEDS):
        pool = round1_index(root / f"pool-{seed}", locks["pools"]["pools"][str(seed)])
        if seed in s.SEEDS:
            for method in s.ANCHORS:
                import_anchor(root, locks, selection, seed, pool, method)


def recording_index(episodes, receipt, lock):
    shaped = p.stage_records_progress(lock["protocol"], receipt.get("producer"))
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
    # The selected half is an identity reference. Offline lineage uses the full pool receipt.
    authorized = set(lock["round_one_group_ids"])
    starts = {(job["task_id"], job["reset_seed"]) for job in lock["jobs"] if job["group_id"] in authorized}
    for line in (directory / "results.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        for name in ("trajectory", "video"):
            if row.get(name):
                input_path(directory / row[name])
    pairing = []
    episodes, receipt = stage_recording(directory, lock, pairing_out=pairing)
    if receipt["sampler"] != "flow-sde":
        raise ValueError("Stage 2 requires the original Flow-SDE Stage 1 pool")
    index = recording_index([ep for ep in episodes if ep.start in starts], receipt, lock)
    selected = [row for row in pairing if (row["task"], row["reset"]) in starts]
    return p.seal_manifest(**dict(index, pairing=selected, pairing_sha256=p.manifest_sha256(dict(pairing=selected))))


def round1_job_identity(job):
    return dict(task=job["task_id"], reset=job["reset_seed"], replica=job["replica_id"],
                group=job["group_id"], noise_seed=job["noise_seed"])


def round1_identity(pool, flow, lock):
    """Compare the two Flow-SDE environments before pairing the Stage 2 samplers."""
    expected = s.round1_lock(lock, "flow-sde")
    if (pool["manifest_sha256"] != lock["sha256"] or flow["manifest_sha256"] != expected["sha256"]
            or flow.get("producer") != "v1" or any(
                index["sampler"] != "flow-sde" or index["behavior_sha256"] != p.V1_SHA256
                or index.get("progress_sha256") != s.PROGRESS_SHA256 or index["episodes"] != s.EPISODES
                for index in (pool, flow))):
        raise ValueError("Round-one Flow-SDE recordings disagree with the selected Stage 1 pool")
    mismatches = 0
    for job, old, new in zip(expected["jobs"], pool["pairing"], flow["pairing"], strict=True):
        identity = round1_job_identity(job)
        if (any(row.get(key) != value for row in (old, new) for key, value in identity.items())
                or any(not stage_evidence.is_digest(row.get(field)) for row in (old, new) for field in SETTLED_FIELDS)
                or old["settled_pose_sha256"] != new["settled_pose_sha256"]):
            raise ValueError(f"Round-one Flow-SDE identity or settled pose disagrees for {identity}")
        mismatches += old["settled_obs_sha256"] != new["settled_obs_sha256"]
    return p.seal_manifest(seed=lock["seed"], stage1_lock_sha256=lock["sha256"], pool_sha256=pool["sha256"],
                           flow_sha256=flow["sha256"], replicas=len(expected["jobs"]), settled_obs_mismatches=mismatches)


def round1_pairing(flow, euler, lock):
    """Both shard validators authenticate all realized chunk keys, including unequal tails."""
    expected = s.round1_lock(lock, "euler")
    if (flow["manifest_sha256"] != s.round1_lock(lock, "flow-sde")["sha256"]
            or flow["sampler"] != "flow-sde" or flow.get("producer") != "v1"
            or euler["manifest_sha256"] != expected["sha256"] or euler["sampler"] != "euler"
            or euler["producer"] != "v1" or flow["behavior_sha256"] != p.V1_SHA256
            or euler["behavior_sha256"] != p.V1_SHA256 or any(
                sum(len(row["chunks"]) for row in index["pairing"]) != index["decisions"]
                for index in (flow, euler))):
        raise ValueError("Round-one recordings disagree with the selected Stage 1 pool")
    compared, differences = [], Counter()
    for job, left, right in zip(expected["jobs"], flow["pairing"], euler["pairing"], strict=True):
        identity = round1_job_identity(job)
        common = min(len(left["chunks"]), len(right["chunks"]))
        if (not common or any(row.get(key) != value for row in (left, right) for key, value in identity.items())
                or any(row["chunks"] != [chunk_seed(job, i) for i in range(len(row["chunks"]))]
                       for row in (left, right))):
            raise ValueError("Round-one replica, settled hashes or chunk keys disagree")
        try:
            compare_settled((left, right), differences)
        except ValueError as exc:
            raise ValueError(f"Round-one settled hashes disagree for {identity}: {exc}") from exc
        compared.append(dict(left, chunks=left["chunks"][:common]))
    return p.seal_manifest(seed=lock["seed"], flow_sha256=flow["sha256"], euler_sha256=euler["sha256"],
                           replicas=len(compared), common_chunks=sum(len(row["chunks"]) for row in compared),
                           common_sha256=p.manifest_sha256(dict(pairing=compared)), **render_counts(differences))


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


def verify_collection_pairing(receipts):
    """Compare realized prefixes per replica, including decisions beyond the shortest trial."""
    error = "Stage 2 round-2 trials disagree on locked settled hashes or noise identity"
    if len(receipts) < 2 or len({receipt["lock_sha256"] for receipt in receipts}) != 1:
        raise ValueError(error)
    trials = []
    for receipt in receipts:
        trial = {}
        for row in receipt["pairing"]:
            key = row["task"], row["reset"], row["replica"]
            metadata = dict(row)
            noise = metadata.pop("noise_sha256", None)
            edits = metadata.pop("edit_noise_sha256", None)
            if key in trial or not isinstance(noise, list) or not noise or not all(map(stage_evidence.is_digest, noise)):
                raise ValueError(error)
            if receipt.get("producer") in ("expo", "expo-ft", "v1"):
                job = dict(suite=p.SUITE, task_id=row["task"], init=["random", row["reset"]],
                           noise_seed=row["noise_seed"])
                if edits != edit_hashes(chunk_seed(job, i) for i in range(len(noise))):
                    raise ValueError("Stage 2 edit noise disagrees with the registered stream")
            elif edits is not None:
                raise ValueError(error)
            for field in STAGE2_PAIRING_FIELDS:
                metadata.pop(field, None)
            trial[key] = metadata, noise, row
        if len(trial) != s.EPISODES or (trials and trial.keys() != trials[0].keys()):
            raise ValueError(error)
        trials.append(trial)
    differences = Counter()
    for key in trials[0]:
        members = [trial[key] for trial in trials]
        reference, longest, _ = max(members, key=lambda item: len(item[1]))
        for metadata, noise, _ in members:
            if metadata != reference or noise != longest[:len(noise)]:
                raise ValueError(error)
        try:
            compare_settled((row for _, _, row in members), differences)
        except ValueError as exc:
            raise ValueError(f"{error} for {key}: {exc}") from exc
    return p.seal_manifest(lock_sha256=receipts[0]["lock_sha256"],
                           collections=sorted(p.manifest_sha256(receipt) for receipt in receipts),
                           **render_counts(differences))


def collect(out, locked, checkpoint, behavior, *, spend_cap, max_containers, source_files, producer="v1", sampler="euler"):
    from infra.modal_app import RolloutConfig, _worker_signature, collect_modal
    from core.stage2_collection import ExactGroups
    from core.stage_test_evidence import source_tree_hash

    if not source_files:
        raise ValueError("Stage 2 collection needs the approved source manifest")
    source_sha256 = source_tree_hash(manifest=source_files)
    if s.digest(checkpoint) != behavior:
        raise ValueError("Stage 2 collection checkpoint differs from locked behavior")
    protocol = locked["protocol"]
    round1 = protocol in p.STAGE2_ROUND1.values()
    if round1:
        if producer != "v1" or behavior != p.V1_SHA256 or protocol != p.STAGE2_ROUND1.get(sampler):
            raise ValueError("Stage 2 round one requires pinned v1 and the locked sampler")
    elif producer not in ("v1", *s.METHODS) or sampler != ("flow-sde" if producer in s.FLOW_METHODS else "euler"):
        raise ValueError("Stage 2 collection producer and sampler disagree")
    if p.stage_records_progress(protocol, producer):
        from methods.progress import version_sha256

        if version_sha256() != s.PROGRESS_SHA256:
            raise ValueError("PPO-dense requires the pinned progress source before collection")
    spec = tiny_policy_spec("stage2-euler" if producer in s.EULER_METHODS else "tiny", checkpoint)
    grouped = protocol in p.STAGE2_GROUPED
    exact = ExactGroups(out) if grouped else None
    jobs = p.stage_collection_jobs(locked, sampler, producer=producer)
    config = RolloutConfig()
    receipt_path = out / "collection-manifest.json"
    with Results(out, completion_path=receipt_path) as results:
        p.write_manifest(out / "manifest.json", locked)
        p.write_manifest(out / "collection.json", dict(lock_sha256=locked["sha256"], sampler=sampler, policy_spec=spec,
                                                       producer=producer, worker_source_sha256=source_sha256))
        if not results.completed:
            collect_modal(results, spec, jobs, record=True, shard_size=4, config=config,
                          spend_cap=spend_cap, max_containers=max_containers, original=True,
                          expected_sha256=behavior, exact=exact, source_files=source_files)
        if exact is not None:
            exact.recover(results, complete=True)
        pairing = [] if round1 else None
        episodes, receipt = stage_recording(out, locked, collecting=not results.completed, pairing_out=pairing,
                                           worker_signature=_worker_signature(config), behavior_sha256=behavior,
                                           expected_sampler=sampler, expected_producer=producer)
        if grouped:
            index = recording_index(episodes, receipt, locked)
            if pairing is not None:
                index = p.seal_manifest(**dict(index, pairing=pairing, pairing_sha256=p.manifest_sha256(
                    dict(pairing=pairing))))
            p.write_manifest(out / "index.json", index)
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
    check_anchor_config(training["config"], recipe, seed)
    stage_evidence.check_analysis_lineage(training, selection, seed, {}, str(checkpoint))
    summary = stage_evidence.read_practice_summary(practice_path, locks["practice"],
                                                  starts_per_task=p.stage_practice_starts_per_task())
    if (mode != recipe or training["recipe"] != recipe or training["config"]["lr"] != selection["learning_rates"][recipe]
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
