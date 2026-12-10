from collections import Counter
from hashlib import sha256
import json

import pytest

from core import protocols
from core.rollout import rollout_groups


def test_stage_locks_exclude_phase_one_and_select_intact_round_one_groups(tmp_path, capsys):
    run = tmp_path / "phase1"
    source_paths = [run / arm / f"round-{index:03d}" / "manifest.json"
                    for arm, count in (("grpo", 3), ("rft", 2)) for index in range(count)]
    source_paths.append(run / "pilot/manifest.json")
    training_resets = set()
    for index, path in enumerate(source_paths):
        reset = protocols.DEV_START + index
        training_resets.add(reset)
        protocols.write_manifest(path, [dict(init=["random", reset], reset_seed=reset)])
    fresh_600, fresh_75 = (tmp_path / f"fresh-{count}.json" for count in (600, 75))
    fresh_resets = [protocols.DEV_START + 100, protocols.DEV_START + 200]
    historical = {str(path.relative_to(run)): dict(jobs=1, sha256=sha256(path.read_bytes()).hexdigest())
                  for path in source_paths}
    protocols.write_manifest(fresh_600, dict(jobs=[dict(init=["random", fresh_resets[0]])], source_manifests=historical))
    protocols.write_manifest(fresh_75, dict(jobs=[dict(init=["random", fresh_resets[1]])]))
    out = tmp_path / "locks"
    sources = ["--stage", "1", "--recap-run", str(run), "--fresh-600", str(fresh_600), "--fresh-75", str(fresh_75)]
    lock_cmd = ["stage-lock", *sources, "--out", str(out)]
    verify_cmd = ["verify", *sources, "--locks", str(out)]
    protocols.main(lock_cmd)
    locks = protocols.read_stage_locks(out)
    sidecar = out / "locks.sha256"
    assert sidecar.read_text().splitlines() == [f"{sha256((out / name).read_bytes()).hexdigest()}  {name}"
                                               for name in ("practice.json", "final.json", "pools.json")]
    displayed = capsys.readouterr().out.splitlines()
    assert displayed == [f"{split} {count} episodes {locks[split]['sha256']}"
                         for split, count in (("practice", 200), ("final", 400), ("pools", 12_800))]
    protocols.main(lock_cmd)
    protocols.main(verify_cmd)
    dev_and_bench = {job["init"][1] for split in ("dev", "test") for job in protocols.evaluation_jobs(split)}
    used = set(dev_and_bench | training_resets | set(fresh_resets))
    for split, count in (("practice", 20), ("final", 40)):
        lock = locks[split]
        assert set(lock["excluded_resets"]) == dev_and_bench | training_resets | set(fresh_resets)
        assert lock["sha256"] == protocols.manifest_sha256(lock)
        assert Counter(job["task_id"] for job in lock["jobs"]) == dict.fromkeys(protocols.TASKS, count)
        for job in lock["jobs"]:
            assert job["init"][1] not in used
            used.add(job["init"][1])
    assert "audit_starts" not in locks["practice"] and "audit_starts" not in locks["pools"]
    final = locks["final"]
    audit_starts = protocols.stage_audit_starts(final)
    assert len(final["audit_starts"]) == len(audit_starts) == 40
    assert Counter(task for task, _ in audit_starts) == dict.fromkeys(protocols.TASKS, 4)
    assert audit_starts <= {(job["task_id"], job["init"][1]) for job in final["jobs"]}
    assert set(locks["pools"]["pools"]) == {str(seed) for seed in (100, *range(7))}
    for pool in locks["pools"]["pools"].values():
        assert len(pool["jobs"]) == len({job["noise_seed"] for job in pool["jobs"]}) == 1600
        selected = set(pool["round_one_group_ids"])
        chosen_tasks = Counter()
        for group in rollout_groups(pool["jobs"]):
            assert len({tuple(job["init"]) for job in group}) == 1
            reset = group[0]["reset_seed"]
            assert reset not in used
            used.add(reset)
            if group[0]["group_id"] in selected:
                chosen_tasks[group[0]["task_id"]] += 1
        assert len(selected) == 200 and chosen_tasks == dict.fromkeys(protocols.TASKS, 20)

    final_path = out / "final.json"
    final = json.loads(final_path.read_text())
    final["jobs"][0]["noise_seed"] += 1
    final_path.write_bytes(protocols.manifest_bytes(protocols.seal_manifest(**final)))
    with pytest.raises(ValueError, match="deterministic jobs"):
        protocols.main(verify_cmd)
    source_paths[-1].unlink()
    with pytest.raises(FileNotFoundError, match="Missing phase-1 manifests"):
        protocols.main(verify_cmd)
    fresh_75.unlink()
    with pytest.raises(FileNotFoundError, match="fresh-75"):
        protocols.main(lock_cmd)


def test_stage_locks_verify_all_pinned_file_digests(tmp_path):
    locks = protocols.stage_locks(list(range(50)), {}, protocols.FINAL_PER_TASK)
    protocols.write_stage_locks(tmp_path, locks)
    for name in locks:
        path = tmp_path / f"{name}.json"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="locks.sha256"):
            protocols.read_stage_locks(tmp_path)
        path.write_bytes(original)
    (tmp_path / "locks.sha256").write_text("")
    with pytest.raises(ValueError, match="locks.sha256"):
        protocols.read_stage_locks(tmp_path)
    with pytest.raises(ValueError, match="lock digests changed"):
        protocols.write_stage_locks(tmp_path, locks)


def test_stage_locks_refuse_self_consistent_final_size_outside_plan(tmp_path):
    locks = protocols.stage_locks(list(range(50)), {}, 60)
    protocols.write_stage_locks(tmp_path, locks)
    with pytest.raises(ValueError, match="PLAN's 40 starts per task"):
        protocols.read_stage_locks(tmp_path)


def test_a3_uses_actual_plan_and_keeps_the_full_pilot_lock():
    lock = protocols.stage_locks(list(range(50)), {}, 40)["practice"]
    analysis = protocols.stage_practice_jobs(lock, protocols.stage_practice_starts_per_task())
    pilot_and_parity = protocols.stage_practice_jobs(lock, protocols.PRACTICE_PER_TASK)
    assert len(analysis) == 100 and pilot_and_parity == lock["jobs"] and len(pilot_and_parity) == 200
    for task in protocols.TASKS:
        assert [job for job in analysis if job["task_id"] == task] == [
            job for job in pilot_and_parity if job["task_id"] == task][:10]


def test_stage_final_lock_rejects_redrawn_audit_starts_and_legacy_locks(tmp_path):
    locks = protocols.stage_locks(list(range(50)), {}, protocols.FINAL_PER_TASK)
    final = locks["final"]
    enrolled = protocols.stage_audit_starts(final)
    alternate = next(job["init"][1] for job in final["jobs"] if job["task_id"] == 0 and (0, job["init"][1]) not in enrolled)
    changed = dict(final, audit_starts=[[0, alternate], *final["audit_starts"][1:]])
    assert protocols.manifest_sha256(changed) != final["sha256"]
    redrawn = tmp_path / "redrawn"
    protocols.write_stage_locks(redrawn, dict(locks, final=protocols.seal_manifest(**changed)))
    with pytest.raises(ValueError, match="deterministic jobs"):
        protocols.read_stage_locks(redrawn)

    legacy = tmp_path / "legacy"
    legacy_final = {key: val for key, val in final.items() if key != "audit_starts"}
    old_locks = dict(locks, final=protocols.seal_manifest(**legacy_final))
    for name, lock in old_locks.items():
        protocols.write_manifest(legacy / f"{name}.json", lock)
    pin = protocols.stage_lock_sidecar(protocols.stage_lock_file_digests(old_locks))
    (legacy / "locks.sha256").write_bytes(pin)
    with pytest.raises(ValueError, match="predates preregistered audit starts"):
        protocols.read_stage_locks(legacy)
    with pytest.raises(ValueError, match="predates preregistered audit starts"):
        protocols.write_stage_locks(legacy, locks)
    assert (legacy / "locks.sha256").read_bytes() == pin
