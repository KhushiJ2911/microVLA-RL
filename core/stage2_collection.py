"""Stage 2 submission journals for training groups, fits and single-touch evaluations."""
from hashlib import sha256
import json
import re
from uuid import uuid4

from core import protocols as p, stage2_protocol as s
from core.common import atomic_write, sync_directory
from core.rollout import artifact_stem, job_key, same_shard


def archive_unsent_fit(started):
    """Called only on refusal of the last local check, before invoking the SDK."""
    archive = started.parent / "unsent" / uuid4().hex
    archive.mkdir(parents=True)
    started.rename(archive / started.name)
    for directory in (archive, archive.parent, started.parent):
        sync_directory(directory)


def archive_interrupted(out, kind, attempt, missing):
    """Retire only the unreturned part of a proven stopped wave, never sealed returns."""
    directory = out / {"collect": "group-attempts", "evaluate": "start-attempts"}[kind]
    archive = directory / f"interrupted-{attempt}"
    archive.mkdir(exist_ok=True)
    for name in missing:
        if not re.fullmatch(r"[a-f0-9]{64}\.json", name) or (directory / "returned" / name).exists():
            raise ValueError("Invalid or returned Stage 2 interrupted submission")
        source, target = directory / name, archive / name
        if target.is_file() and not source.exists():
            continue
        if target.exists() or not source.is_file():
            raise ValueError("Ambiguous interrupted Stage 2 submission")
        source.rename(target)
    sync_directory(archive)
    sync_directory(directory)


class ExactGroups:
    def __init__(self, out):
        self.directory = out / "group-attempts"

    def paths(self, keys):
        identity = sha256(p.manifest_bytes(sorted(keys))).hexdigest()
        return self.directory / f"{identity}.json", self.directory / "returned" / f"{identity}.json"

    def submit(self, keys):
        submitted, _ = self.paths(keys)
        with atomic_write(submitted, "wb", overwrite=False) as file:
            file.write(p.manifest_bytes(p.seal_manifest(keys=sorted(keys))))

    def unsent(self, wave):
        """Archive only attempts refused before submission. Recovery scans active attempts."""
        archive = self.directory / "unsent" / uuid4().hex
        archive.mkdir(parents=True)
        for keys in wave:
            submitted, returned = self.paths(keys)
            if returned.exists():
                raise ValueError("Cannot cancel a returned Stage 2 group")
            submitted.rename(archive / submitted.name)
        sync_directory(archive)
        sync_directory(archive.parent)
        sync_directory(self.directory)

    def invalidate(self, reason):
        p.write_manifest(self.directory / "invalid", p.seal_manifest(reason=reason))

    def receive(self, results, outputs):
        keys = {job_key(row["policy_spec"], row) for row, _, _ in outputs}
        submitted, returned = self.paths(keys)
        if len(outputs) != 4 or len(keys) != 4 or not submitted.is_file() or returned.exists():
            raise ValueError("Unexpected Stage 2 training group return")
        entries = []
        for row, trajectory, video in outputs:
            if not trajectory or video is not None:
                raise ValueError("Stage 2 training group must return four trajectories")
            key = job_key(row["policy_spec"], row)
            row["trajectory"] = f"shards/{artifact_stem(key)}.npz"
            with atomic_write(results.out / row["trajectory"], "wb", overwrite=False) as file:
                file.write(trajectory)
            entries.append(dict(row=row, shard_sha256=sha256(trajectory).hexdigest()))
        with atomic_write(returned, "wb", overwrite=False) as file:
            file.write(p.manifest_bytes(p.seal_manifest(entries=entries)))

    def recover(self, results, *, complete=False):
        if (self.directory / "invalid").exists():
            raise ValueError("Stage 2 collection has unaccounted or duplicate worker returns")
        accounted = set()
        committed = [job_key(row["policy_spec"], row) for row in
                     map(json.loads, results.path.read_bytes().splitlines())]
        if len(committed) != len(set(committed)):
            raise ValueError("Duplicate Stage 2 training episode commits")
        expected_returns = set()
        unresolved = []
        for submitted in sorted(self.directory.glob("*.json")):
            keys = {tuple(key) for key in s.read_sealed(submitted)["keys"]}
            if len(keys) != 4 or accounted.intersection(keys) or submitted != self.paths(keys)[0]:
                raise ValueError("Duplicate or inconsistent Stage 2 submitted training attempts")
            accounted.update(keys)
            _, returned = self.paths(keys)
            expected_returns.add(returned)
            if not returned.is_file():
                unresolved.append(submitted)
                continue
            entries = s.read_sealed(returned)["entries"]
            rows = [entry["row"] for entry in entries]
            if len(rows) != 4 or {job_key(row["policy_spec"], row) for row in rows} != keys:
                raise ValueError("Stage 2 returned training group disagrees with its submission")
            for row, entry in zip(rows, entries, strict=True):
                key = job_key(row["policy_spec"], row)
                if (row.get("trajectory") != f"shards/{artifact_stem(key)}.npz"
                        or s.digest(results.out / row["trajectory"]) != entry["shard_sha256"]):
                    raise ValueError("Stage 2 training shard disagrees with its returned group")
                prior = results.rows.get(key)
                if prior is None and not complete:
                    results.commit(row)
                elif prior != row:
                    raise ValueError("Stage 2 training commit disagrees with its returned group")
        if (unresolved or set((self.directory / "returned").glob("*.json")) != expected_returns
                or set(results.rows) != accounted):
            raise ValueError("Unaccounted Stage 2 training episodes. The group cannot be replayed.")


class ExactStarts(ExactGroups):
    """One immutable return per admitted start. JSONL is a recoverable projection."""

    def __init__(self, out, run_id, bundles, *, smoke=False):
        self.directory = out / "start-attempts"
        self.run_id = run_id
        self.smoke = smoke
        self.expected = {}
        for bundle in bundles:
            jobs = {job_key(spec, job): job for spec, job in bundle}
            submitted, _ = self.paths(jobs)
            if len(jobs) != len(bundle) or submitted in self.expected:
                raise ValueError("Duplicate Stage 2 evaluation start or arm")
            self.expected[submitted] = jobs

    def entry(self, keys):
        return ("evaluation", self.run_id, self.paths(keys)[0].stem)

    def submit(self, keys):
        submitted, _ = self.paths(keys)
        if submitted not in self.expected:
            raise ValueError("Unexpected Stage 2 evaluation submission")
        with atomic_write(submitted, "wb", overwrite=False) as file:
            file.write(p.manifest_bytes(p.seal_manifest(run_id=self.run_id, keys=sorted(keys))))
        sync_directory(self.directory.parent)

    def receive(self, results, outputs):
        rows = [row for row, _, _ in outputs]
        keys = [job_key(row["policy_spec"], row) for row in rows]
        submitted, returned = self.paths(keys)
        jobs = self.expected.get(submitted)
        if (not jobs or keys != list(jobs) or not submitted.is_file() or returned.exists()
                or not same_shard(rows) or results.rows.keys() & jobs.keys()):
            self.invalidate("Unexpected or duplicate evaluation worker return")
            raise ValueError("Unexpected or duplicate evaluation worker return")
        if self.smoke:
            from core.stage2_diagnostic import DIRECTORY, VIDEO

            clip = rows[0].pop("_diagnostic_video", None)
            if not clip or sha256(clip).hexdigest() != rows[0].get("strict_diagnostic", {}).get("video_sha256"):
                raise ValueError("Missing or damaged strict diagnostic video")
            with atomic_write(results.out.parent / DIRECTORY / "commits" / VIDEO, "wb", overwrite=False) as file:
                file.write(clip)
        for key, (row, trajectory, video) in zip(keys, outputs, strict=True):
            if trajectory is not None or row["arm"] != jobs[key]["_arm"] or bool(video) != jobs[key]["video"]:
                raise ValueError("Evaluation return disagrees with admitted start")
            if video:
                if sha256(video).hexdigest() != row["video_sha256"]:
                    raise ValueError("Evaluation video digest mismatch")
                row["video"] = f"videos/{artifact_stem(key)}.mp4"
                with atomic_write(results.out / row["video"], "wb", overwrite=False) as file:
                    file.write(video)
        with atomic_write(returned, "wb", overwrite=False) as file:
            file.write(p.manifest_bytes(p.seal_manifest(run_id=self.run_id, rows=rows)))
        sync_directory(self.directory)

    def recover(self, results, *, complete=False):
        if (self.directory / "invalid").exists():
            raise ValueError("Duplicate or invalid evaluation return requires reconciliation")
        if not results.unique:
            raise ValueError("Exact evaluation requires a single-commit journal")
        accounted, returns = set(), set()
        for submitted in sorted(self.directory.glob("*.json")):
            jobs = self.expected.get(submitted)
            if not jobs or s.read_sealed(submitted) != p.seal_manifest(
                    run_id=self.run_id, keys=[list(key) for key in sorted(jobs)]):
                raise ValueError("Evaluation submission disagrees with admission")
            _, returned = self.paths(jobs)
            if not returned.is_file():
                raise ValueError(f"Ambiguous evaluation submission requires reconciliation: {submitted}")
            returns.add(returned)
            record = s.read_sealed(returned)
            rows = record["rows"]
            if (record["run_id"] != self.run_id or not rows or not same_shard(rows)
                    or [job_key(row["policy_spec"], row) for row in rows] != list(jobs)):
                raise ValueError("Evaluation return disagrees with admission")
            for key, row in zip(jobs, rows, strict=True):
                accounted.add(key)
                if (row["arm"] != jobs[key]["_arm"] or type(row["success"]) is not bool
                        or bool(row.get("video")) != jobs[key]["video"]):
                    raise ValueError("Evaluation row disagrees with admission")
                if row.get("video") and (row["video"] != f"videos/{artifact_stem(key)}.mp4"
                                         or s.digest(results.out / row["video"]) != row["video_sha256"]):
                    raise ValueError("Damaged evaluation video")
                if key not in results.rows and not complete:
                    results.commit(row)
                elif p.manifest_bytes(results.rows.get(key)) != p.manifest_bytes(row):
                    raise ValueError("Conflicting or missing evaluation commit")
        if set((self.directory / "returned").glob("*.json")) != returns or set(results.rows) != accounted:
            raise ValueError("Unaccounted evaluation commits or returns require reconciliation")
        return p.manifest_sha256({path.name: s.digest(path) for path in sorted(returns)})
