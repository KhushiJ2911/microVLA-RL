"""Exact-budget recovery for Stage 2 four-episode training calls."""
from hashlib import sha256
import json
from uuid import uuid4

from core import protocols as p, stage2_protocol as s
from core.common import atomic_write, sync_directory
from core.rollout import artifact_stem, job_key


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
