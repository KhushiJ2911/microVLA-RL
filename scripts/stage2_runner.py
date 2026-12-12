"""Schedule Stage 2 with hash-verified resume, bounded concurrency and explicit reviews."""
import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager, suppress
import fcntl
import json
from math import isfinite
import os
from pathlib import Path
import signal
import sys
from uuid import uuid4

from core import protocols as p, stage2_evidence as gates, stage2_protocol as s, stage_evidence
from core.common import RENDER_ENV
from core.policies import tiny_policy_spec
from core.stage2_evaluate import EVALUATION_SMOKE, require_evaluation_smoke, verify_final_returns
from core.stage2_layout import REGISTRY, ROOT, RUN, STATE, input_path
from core.stage_test_evidence import fixture_invocation, source_tree_hash, source_tree_manifest
from infra import stage2_host
from infra.spend import assert_no_failure, record_failure


PHASES = ("preflight", "locks", "smoke", "pilot", "freeze", "seeds", "admission", "final", "analysis")
LOCKS = REGISTRY / "locks"
SELECTION = REGISTRY / "selection.json"
EXCLUSIONS = REGISTRY / "exclusions.json"
FAILURE = RUN / "failure.json"
ADMISSION = RUN / "admission.json"
LOCK_FILES = [*(LOCKS / f"{name}.json" for name in s.GENERATOR), LOCKS / "locks.sha256",
              EXCLUSIONS, EXCLUSIONS.with_suffix(".sha256")]


class ReviewPending(RuntimeError):
    pass


class PhaseOrderError(ValueError):
    pass


def file_hashes(paths):
    return {str(path): s.digest(path) for path in paths}


def verify_commit(path, request, files):
    receipt = s.read_sealed(path)
    if receipt["request_sha256"] != request["sha256"] or receipt["files"] != file_hashes(files):
        raise ValueError(f"Committed Stage 2 inputs or evidence changed in {path}")


def save_commit(path, request, files):
    p.write_manifest(path, p.seal_manifest(request_sha256=request["sha256"], files=file_hashes(files)))


def check_predecessors(state, phase):
    for earlier in PHASES[:PHASES.index(phase)]:
        path = state / f"{earlier}.done"
        if not path.is_file():
            if any((state / f"{later}.done").is_file() for later in PHASES[PHASES.index(earlier) + 1:]):
                raise ValueError(f"Missing committed Stage 2 phase receipt for {earlier}")
            raise PhaseOrderError(f"Complete Stage 2 {earlier} before {phase}")
        marker = s.read_sealed(path)
        if marker["phase"] != earlier or marker["files"] != file_hashes(map(Path, marker["files"])):
            raise ValueError(f"Stage 2 phase receipt changed for {earlier}")


@contextmanager
def failure_scope(phase=None):
    previous = {key: os.environ.get(key) for key in ("MICROVLA_STAGE2_FAILURE", "MICROVLA_STAGE2_PHASE")}
    os.environ["MICROVLA_STAGE2_FAILURE"] = str(FAILURE)
    if phase:
        os.environ["MICROVLA_STAGE2_PHASE"] = phase
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class Runner:
    def __init__(self, args):
        self.args = args
        self.source_files = source_tree_manifest()
        self.source = source_tree_hash(manifest=self.source_files)
        self.base = input_path(os.environ["V1"])
        self.demos = input_path(os.environ["DEMOS"])
        self.py = os.environ["PY"]
        self.v1 = dict(arm="v1", spec=tiny_policy_spec("tiny", self.base), sha256=p.V1_SHA256)
        self.stage1 = args.stage1_registry
        self.token = uuid4().hex[:10]
        self.slots = asyncio.Semaphore(args.max_parallel)
        self.phase = None
        self.artifacts = set()
        self.review_input = b""
        self.review_ready = None

    def open(self):
        if s.digest(self.base) != p.V1_SHA256 or not self.demos.is_dir():
            raise ValueError("Stage 2 requires the pinned v1 checkpoint and matching demo cache")
        config = dict(v1=str(self.base), demos=str(self.demos), source_sha256=self.source,
                      source_files=self.source_files, render_env=RENDER_ENV,
                      mujoco_gl=os.environ.get("MUJOCO_GL", "egl"))
        config.update({name: str(getattr(self.args, name)) for name in
                       ("stage1_run", "stage1_registry", "recap_run", "fresh_600", "fresh_75")})
        p.write_manifest(STATE / "inputs.json", p.seal_manifest(**config))
        if (STATE / "stage1.json").exists() or (STATE / "preflight.done").exists():
            self.check_snapshot()
        if (STATE / "preflight.done").exists():
            self.check_host_edits()

    def check_host_edits(self):
        from infra.modal_stage2_replay import require_edit_agreement

        require_edit_agreement(RUN / "preflight/edit-noise/agreement.json", self.source)

    def check_snapshot(self, *directories):
        from core.stage2_data import recheck_inventory

        inventory = s.read_sealed(STATE / "stage1.json")
        recheck_inventory(inventory, *directories)
        return inventory["sha256"]

    def collect_errors(self, exc):
        record_failure(exc)

    async def parallel(self, *work):
        async def guarded(job):
            async with self.slots:
                try:
                    assert_no_failure()
                except Exception:
                    job.close()
                    raise
                try:
                    return await job
                except Exception as exc:
                    self.collect_errors(exc)
                    raise

        results = await asyncio.gather(*(guarded(job) for job in work), return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                raise result
        return results

    async def step(self, name, kind, out, parameters, outputs, *, source_receipt, module="scripts.stage2_jobs"):
        assert_no_failure()
        state = STATE / "steps" / name
        log = RUN / "logs" / f"{name}.log"
        if any(path.resolve() != path for path in (state, out, log)):
            raise ValueError("Stage 2 operation outputs must use canonical paths")
        request = p.seal_manifest(kind=kind, out=str(out), source_sha256=self.source, parameters=parameters)
        request_path, done = state / "request.json", state / "complete.json"
        files = [out / name for name in outputs]
        p.write_manifest(request_path, request)
        managed = kind in stage2_host.KINDS
        if done.exists():
            if managed:
                stage2_host.require_completed(state, request)
            files.extend(sorted(state.glob("host-*.json")))
            verify_commit(done, request, files)
            self.artifacts.update([request_path, done, *files])
            print(f"Skipped {name} (verified)", flush=True)
            return
        context = dict(source_receipt=str(out / source_receipt), operation=kind, request_sha256=request["sha256"])
        config = parameters.get("inputs", {}).get("config") or parameters.get("trial")
        if config is not None and "seed" in config:
            context.update(seed=config["seed"], config=config)
        elif kind == "recap-dense":
            context.update(seed=parameters["seed"], config=dict(method=s.DENSE, display_label=s.DENSE_LABEL, lr=1e-4))
        elif kind == "evaluate":
            seed = int(name.removeprefix("practice-")) if name.removeprefix("practice-").isdigit() else None
            context.update(seed=s.PILOT if name in ("practice-smoke", "practice-pilot", "zero-parity",
                                                    "sampler-parity") else seed,
                           config=dict(gate=parameters["gate"], arms=parameters["arms"]))
        p.write_manifest(state / "failure-context.json", context)
        env = dict(os.environ, MICROVLA_STAGE2_STEP=f"microvla-s2-{self.token}-{name}",
                   MICROVLA_STAGE2_PHASE=self.phase, MICROVLA_STAGE2_STATE=str(state),
                   MICROVLA_STAGE2_FAILURE=str(FAILURE))
        cmd = [self.py, "-m", module]
        if module == "infra.modal_tests":
            cmd += ["--spend-cap", os.environ["CAP"], "--stage2-report", str(out / source_receipt)]
        else:
            cmd += ["--request", str(request_path), "--max-containers", str(self.args.max_containers)]
        out.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        attempt = await asyncio.to_thread(stage2_host.next_attempt, state, request, reconcile=True) if managed else 1
        while True:
            assert_no_failure()
            print(f"Starting {name} (host attempt {attempt}). See {log.relative_to(ROOT)}.", flush=True)
            with log.open("ab") as output:
                process = await asyncio.create_subprocess_exec(*cmd, env=env, stdout=output, stderr=output,
                                                               stdin=asyncio.subprocess.DEVNULL, start_new_session=True)
                status = await process.wait()
            if not managed or status != stage2_host.INTERRUPTED_EXIT:
                break
            try:
                following = await asyncio.to_thread(stage2_host.next_attempt, state, request, reconcile=True)
                if following != attempt + 1:
                    raise RuntimeError(f"Missing Stage 2 interruption evidence for {name}")
                attempt = following
            except Exception as exc:
                record_failure(exc, step=name, status=status)
                raise
        if status:
            record_failure(f"{name} exited with status {status}. See {log}.", step=name, status=status)
            raise RuntimeError(f"{name} failed. See {log}.")
        if managed and stage2_host.require_completed(state, request) != attempt:
            raise ValueError(f"Stage 2 host attempt changed for {name}")
        files.extend(sorted(state.glob("host-*.json")))
        save_commit(done, request, files)
        self.artifacts.update([request_path, done, *files])

    async def review(self, name, message, files):
        path = STATE / f"{name}.reviewed.json"
        evidence = p.seal_manifest(review=name, files=file_hashes(files))
        if path.is_file():
            if s.read_sealed(path) != evidence:
                raise ValueError(f"Stage 2 reviewed evidence changed for {name}")
        else:
            print(f"{message}\nType reviewed to continue.", flush=True)
            loop = asyncio.get_running_loop()
            fd = sys.stdin.fileno()
            while b"\n" not in self.review_input:
                ready = loop.create_future()
                try:
                    loop.add_reader(fd, lambda: ready.done() or ready.set_result(None))
                except PermissionError:
                    pass  # A regular file is already readable.
                else:
                    self.review_ready = ready
                    try:
                        await ready
                    finally:
                        self.review_ready = None
                        loop.remove_reader(fd)
                assert_no_failure()
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                self.review_input += chunk
            response, _, self.review_input = self.review_input.partition(b"\n")
            if response.strip() != b"reviewed":
                raise ReviewPending(f"Review pending. Resume {self.phase} after reviewing its receipts.")
            assert_no_failure()
            p.write_manifest(path, evidence)
        self.artifacts.add(path)

    def locks(self):
        exclusions = s.read_pin(EXCLUSIONS)
        return s.read_locks(LOCKS, exclusions)

    def s1_locks(self):
        path = input_path(self.stage1 / "locks")
        for name in (*[f"{split}.json" for split in p.STAGE_RNG], "locks.sha256"):
            input_path(path / name)
        first = p.read_stage_locks(path)
        if p.stage_lock_file_digests(first) != s.read_pin(EXCLUSIONS)["stage1_locks"]:
            raise ValueError("Stage 1 locks changed after Stage 2 lock creation")
        return first

    def s1_selection(self, locks=None):
        from core.stage2_data import ANCHOR_RATES

        if locks is None:
            locks = self.s1_locks()
        selection_path = input_path(self.stage1 / "selection.json")
        input_path(selection_path.with_suffix(".sha256"))
        selection = s.read_pin(selection_path)
        if (selection.get("stage") != 1 or selection.get("pilot_seed") != s.PILOT
                or selection.get("lock_file_sha256") != p.stage_lock_file_digests(locks)
                or selection.get("practice_lock_sha256") != locks["practice"]["sha256"]
                or selection.get("learning_rates") != ANCHOR_RATES
                or any(not stage_evidence.is_digest(selection.get(key)) for key in stage_evidence.COMMON_DIGESTS)):
            raise ValueError("Invalid frozen Stage 1 RFT or SFT selection")
        return selection

    async def preflight(self):
        from core.stage2_data import check_stage1_snapshot, stage1_inventory, verify_stage1_snapshot

        check_stage1_snapshot(self.args.stage1_run)
        snapshot = STATE / "stage1.json"
        inventory = stage1_inventory(self.args.stage1_run, self.stage1)
        s.prior_exclusions(self.stage1 / "locks", self.args.recap_run, self.args.fresh_600, self.args.fresh_75)
        locks = p.read_stage_locks(self.stage1 / "locks")
        verify_stage1_snapshot(self.args.stage1_run, locks, self.s1_selection(locks))
        p.write_manifest(snapshot, inventory)
        self.check_snapshot()
        self.artifacts.add(snapshot)
        base = RUN / "preflight"
        await self.parallel(
            self.step("edit-noise", "edit-noise", base / "edit-noise", {}, ["agreement.json", "operation.json"],
                      source_receipt="agreement.json"),
            self.step("power", "power", base / "power", {}, ["power.json", "operation.json"],
                      source_receipt="power.json"),
            self.step("fixtures", "fixtures", base / "fixtures", fixture_invocation(), ["pytest.json"],
                      source_receipt="pytest.json",
                      module="infra.modal_tests"))
        power, tests = base / "power/power.json", base / "fixtures/pytest.json"
        test_report = s.read_sealed(tests)
        from core.stage_test_evidence import stage2_fixture_passed

        if not stage2_fixture_passed(test_report, s.read_sealed(STATE / "steps/fixtures/request.json")):
            raise ValueError("Stage 2 requires a complete Modal fixture smoke of the current source")
        self.check_host_edits()
        await self.review("preflight", "Review the Stage 1 inventory, edit noise, power, cost and Modal fixtures.",
                          [snapshot, base / "edit-noise/agreement.json", power, tests])

    async def make_locks(self):
        exclusions = s.prior_exclusions(self.stage1 / "locks", self.args.recap_run, self.args.fresh_600,
                                        self.args.fresh_75)
        s.pin(EXCLUSIONS, exclusions)
        s.write_locks(LOCKS, exclusions)
        self.locks()
        self.artifacts.update(LOCK_FILES)

    def trial_dir(self, method, seed, lr):
        return RUN / "fits" / s.fit_name(method, seed, lr)

    async def import_pool(self, seed):
        directory = input_path(self.args.stage1_run / f"pool-{seed}")
        inventory = await asyncio.to_thread(self.check_snapshot, self.stage1, directory)
        out = RUN / "imports" / f"pool-{seed}"
        await self.step(f"import-pool-{seed}", "import-pool", out,
                        dict(lock=self.s1_locks()["pools"]["pools"][str(seed)], pool=str(directory),
                             inventory_sha256=inventory),
                        ["index.json", "operation.json"], source_receipt="index.json")

    def stage1_pool(self, seed):
        return s.read_sealed(RUN / "imports" / f"pool-{seed}" / "index.json")

    @staticmethod
    def round1_dir(seed, sampler):
        return RUN / "recordings" / f"v1-{sampler}-{seed}"

    def verify_round1(self, seed):
        from core.stage2_data import round1_identity, round1_pairing

        lock = self.s1_locks()["pools"]["pools"][str(seed)]
        indices = {sampler: s.read_sealed(self.round1_dir(seed, sampler) / "index.json")
                   for sampler in p.STAGE2_ROUND1}
        identity = round1_identity(self.stage1_pool(seed), indices["flow-sde"], lock)
        identity_path = self.round1_dir(seed, "flow-sde") / "stage1-identity.json"
        p.write_manifest(identity_path, identity)
        self.artifacts.add(identity_path)
        comparison = round1_pairing(indices["flow-sde"], indices["euler"], lock)
        comparison = p.seal_manifest(**comparison, stage1_identity_sha256=identity["sha256"])
        path = self.round1_dir(seed, "euler") / "round1-pairing.json"
        p.write_manifest(path, comparison)
        self.artifacts.add(path)
        return comparison["sha256"], indices

    async def collect_round1(self, seed, sampler):
        out = self.round1_dir(seed, sampler)
        lock = s.round1_lock(self.s1_locks()["pools"]["pools"][str(seed)], sampler)
        await self.step(out.name, "collect", out,
                        dict(lock=lock, behavior=p.V1_SHA256, checkpoint=str(self.base), producer="v1", sampler=sampler),
                        ["manifest.json", "collection.json", "collection-manifest.json", "index.json", "results.jsonl",
                         "operation.json", "storage.json", "wandb-payload.json"], source_receipt="collection-manifest.json")

    def round_receipt(self, folder, round_number):
        out = folder / f"round-{round_number}"
        receipt = s.read_sealed(out / "training.json")
        parent = self.round_receipt(folder, 1) if round_number == 2 else None
        gates.admitted_round(receipt, receipt["inputs"], parent=parent)
        if s.digest(out / "latest.pt") != receipt["checkpoint_sha256"]:
            raise ValueError(f"Committed Stage 2 checkpoint changed in {out}")
        return receipt

    async def fit(self, method, seed, lr, round_number):
        folder = self.trial_dir(method, seed, lr)
        config = s.fit_config(method, seed, lr, round_number)
        parent = self.round_receipt(folder, 1) if round_number == 2 else None
        behavior = parent["checkpoint_sha256"] if parent else p.V1_SHA256
        actor = folder / "round-1/latest.pt" if parent else self.base
        gate = RUN / "gate-decisions"
        gate_evidence = s.read_sealed(gate / "gate.json")
        assets = {"v1.pt": str(self.base), "actor.pt": str(actor), "gate.npz": str(gate / "gate.npz"),
                  "demos": str(self.demos)}
        if round_number < 2:
            pairing_sha, indices = self.verify_round1(seed)
            sampler = "euler" if method in s.EULER_METHODS else "flow-sde"
            recording = indices[sampler]
            assets["rollouts"] = str(self.round1_dir(seed, sampler) / "shards")
            # Preserve the full replica vectors in the sealed indices, outside worker requests.
            recording = p.seal_manifest(**{key: value for key, value in recording.items() if key != "pairing"})
        else:
            recording = s.read_sealed(folder / "collection/index.json")
            if recording["manifest_sha256"] != self.locks()["round2"]["pools"][str(seed)]["sha256"]:
                raise ValueError("Stage 2 round-2 replay disagrees with its seed's lock")
            assets["rollouts"] = str(folder / "collection/shards")
        assets["gate-keys.json"] = str(gate / "gate-keys.json")
        inputs = dict(config=config, behavior_sha256=behavior, actor_sha256=s.digest(actor), recording=recording,
                      round1_pairing_sha256=pairing_sha if round_number < 2 else None,
                      parent_sha256=parent["sha256"] if parent else None,
                      source_sha256=self.source, demos=s.read_sealed(RUN / "imports/demos/demos.json"),
                      gate_pack_sha256=gate_evidence["gate_pack_sha256"],
                      gate_keys_sha256=gate_evidence["gate_keys_sha256"],
                      gate_recording_sha256=gate_evidence["gate_recording_sha256"],
                      lock_file_sha256=s.lock_digests(self.locks()),
                      selection_sha256=None if seed == s.PILOT else s.read_pin(SELECTION)["sha256"])
        out = folder / f"round-{round_number}"
        await self.step(f"{folder.name}-round-{round_number}", "fit", out,
                        dict(inputs=inputs, parent=parent, assets=assets),
                        ["training.json", "started.json", "latest.pt", "operation.json", "wandb-payload.json"],
                        source_receipt="training.json")
        return self.round_receipt(folder, round_number)

    async def collect_trial(self, method, seed, lr):
        folder = self.trial_dir(method, seed, lr)
        first = await self.fit(method, seed, lr, 1)
        await self.step(f"{folder.name}-collection", "collect", folder / "collection",
                        dict(lock=self.locks()["round2"]["pools"][str(seed)], behavior=first["checkpoint_sha256"],
                             checkpoint=str(folder / "round-1/latest.pt"), trial=first["inputs"]["config"],
                             producer=method, sampler="euler" if method in s.EULER_METHODS else "flow-sde"),
                        ["manifest.json", "collection.json", "collection-manifest.json", "index.json", "results.jsonl",
                         "operation.json", "storage.json", "wandb-payload.json"], source_receipt="collection-manifest.json")

    def verify_trial_pairing(self, seed, trials):
        from core.stage2_data import verify_collection_pairing

        receipts = []
        for method, lr in trials:
            directory = self.trial_dir(method, seed, lr) / "collection"
            receipt = s.read_sealed(directory / "collection-manifest.json")
            index = s.read_sealed(directory / "index.json")
            if (receipt.get("producer") != method or receipt.get("worker_source_sha256") != self.source
                    or index["recording_sha256"] != receipt["sha256"]
                    or index["manifest_sha256"] != receipt["lock_sha256"]
                    or index["pairing_sha256"] != p.manifest_sha256(dict(pairing=receipt["pairing"]))):
                raise ValueError("Stage 2 pairing evidence disagrees with the replay index")
            receipts.append(receipt)
        pairing = verify_collection_pairing(receipts)
        path = RUN / "recordings" / f"round2-pairing-{seed}-{len(trials)}.json"
        p.write_manifest(path, pairing)
        self.artifacts.add(path)
        return pairing["sha256"]

    async def workflows(self, seed, trials, *, earlier=(), seed_slot=False):
        async def run(action, *args):
            if seed_slot:
                for method, lr in trials:
                    await action(method, seed, lr, *args)
            else:
                await self.parallel(*(action(method, seed, lr, *args) for method, lr in trials))

        await run(self.collect_trial)
        self.verify_trial_pairing(seed, [*earlier, *trials])
        await run(self.fit, 2)

    def online_arm(self, method, seed, lr, *, zero=False):
        folder = self.trial_dir(method, seed, lr)
        count = 0 if zero else 2
        receipt = self.round_receipt(folder, count)
        inputs = receipt["inputs"]
        selection_sha = None if seed == s.PILOT else s.read_pin(SELECTION)["sha256"]
        if (inputs["config"] != s.fit_config(method, seed, lr, count) or inputs["source_sha256"] != self.source
                or inputs["selection_sha256"] != selection_sha
                or inputs["demos"] != s.read_sealed(RUN / "imports/demos/demos.json")):
            raise ValueError(f"Stage 2 deployment provenance changed in {folder}")
        arm = dict(arm=(f"{method}:zero" if zero else folder.name if seed == s.PILOT else f"{method}:{seed}"),
                   method=method, spec=tiny_policy_spec("stage2-euler" if method in s.EULER_METHODS else "tiny",
                                                       folder / f"round-{count}/latest.pt"),
                   sha256=receipt["checkpoint_sha256"], training_sha256=receipt["sha256"],
                   worker_entries={f"round{count}": receipt["metrics"]["worker_entries"]})
        if method in s.EULER_METHODS:
            arm["bundle_components"] = receipt["metrics"]["deployment_components"]
        if not zero:
            first = s.read_sealed(folder / "round-1/training.json")
            arm["worker_entries"]["round1"] = first["metrics"]["worker_entries"]
            arm["gpu_seconds"] = dict(round1=first["metrics"]["gpu_seconds"], round2=receipt["metrics"]["gpu_seconds"],
                                      total=receipt["metrics"]["cumulative_gpu_seconds"])
        return arm

    async def evaluation(self, name, arms, *, gate="collapse", starts=20, selection=None, practices=None, lock=None):
        final = name == "final"
        out = RUN / name
        if lock is None:
            lock = self.locks()["final" if final else "practice"]
        files = ["summary.json", "results.jsonl", "arms.json", "run-id.json", "lock.json",
                 "commits/results.jsonl", "operation.json", "wandb-payload.json"]
        if final or name == EVALUATION_SMOKE:
            files.append("audit-videos/selection.json")
        if name == EVALUATION_SMOKE:
            files.extend(["strict-diagnostic/audit-videos/selection.json", "strict-diagnostic/audit-videos/episode-0001.mp4",
                          "strict-diagnostic/commits/videos/hold.mp4"])
        await self.step(name, "evaluate", out, dict(lock=lock, arms=arms, gate=gate, starts_per_task=starts,
                                                   source=self.source, selection=selection, practices=practices),
                        files, source_receipt="summary.json")
        summary = self.summary(name)
        if final:
            verify_final_returns(out, lock, arms, summary)
        return summary

    def summary(self, name):
        out = RUN / name
        summary = s.read_sealed(out / "summary.json")
        if s.digest(out / "results.jsonl") != summary["results_sha256"] or summary.get("failure"):
            raise ValueError(f"Stage 2 practice/final evidence changed or failed in {out}")
        return summary

    async def cross_worker_replay(self):
        gate = RUN / "gate-decisions"
        receipt = s.read_sealed(gate / "gate.json")
        paths = {key: str(gate / key) for key in ("gate.npz", "gate-keys.json")}
        digests = {"gate.npz": receipt["gate_pack_sha256"], "gate-keys.json": receipt["gate_keys_sha256"]}
        for method in s.EULER_METHODS:
            folder = self.trial_dir(method, s.PILOT, s.METHOD_RATES[method][0])
            paths[method + ".pt"] = str(folder / "round-0/latest.pt")
            digests[method + ".pt"] = self.round_receipt(folder, 0)["checkpoint_sha256"]
        await self.step("cross-worker-replay", "cross-worker-replay", RUN / "cross-worker-replay",
                        dict(paths=paths, digests=digests), ["collector.json", "l4.json", "replay.json", "operation.json"],
                        source_receipt="replay.json")

    def zero_timings(self):
        measurements = {}
        for method in s.METHODS:
            rate = s.METHOD_RATES[method][0]
            receipt = self.round_receipt(self.trial_dir(method, s.PILOT, rate), 0)
            metrics = receipt["metrics"]
            elapsed = metrics["gpu_seconds"]
            progress = metrics.get("zero_progress")
            phases = gates.zero_phase_seconds(method, progress, complete=True)
            if (receipt["inputs"]["config"] != s.fit_config(method, s.PILOT, rate, 0)
                    or receipt["inputs"]["source_sha256"] != self.source or metrics["worker_source_sha256"] != self.source
                    or metrics["gpu"] != "L4" or not gates.measured(elapsed) or not 0 < elapsed <= s.ZERO_SECONDS
                    or metrics.get("zero_seconds") != phases or progress[-1]["elapsed_s"] > elapsed
                    or metrics.get("journal_commits") != len(progress) or not gates.measured(metrics.get("journal_seconds"))
                    or not 0 < metrics["journal_seconds"] <= elapsed):
                raise ValueError(f"Missing or invalid Modal zero-step timing for {method}")
            measurements[method] = dict(training_sha256=receipt["sha256"], worker_seconds=elapsed,
                                        remaining_seconds=s.ZERO_SECONDS - elapsed, phases=phases,
                                        journal_seconds=metrics["journal_seconds"])
        return p.seal_manifest(limit_seconds=s.ZERO_SECONDS, methods=measurements)

    async def smoke(self):
        from core.stage2_resources import SmokeResources

        gate = RUN / "gate-decisions"
        demos = RUN / "imports/demos"
        await self.parallel(
            self.step("demos", "demo", demos, dict(cache=str(self.demos), v1=str(self.base),
                                                 expected_pack=self.s1_selection()["demo_pack_sha256"]),
                      ["demos.json", "operation.json"], source_receipt="demos.json"),
            self.step("gate-decisions", "collect", gate,
                      dict(lock=self.locks()["practice"], behavior=p.V1_SHA256, checkpoint=str(self.base)),
                      ["manifest.json", "collection.json", "collection-manifest.json", "gate.json", "gate.npz", "gate-keys.json",
                       "results.jsonl", "operation.json", "wandb-payload.json"], source_receipt="collection-manifest.json"),
            self.import_pool(s.PILOT),
            *(self.collect_round1(s.PILOT, sampler) for sampler in p.STAGE2_ROUND1),
            self.evaluation("sampler-parity", [dict(self.v1, arm="v1-euler"),
                                               dict(self.v1, arm="v1-flow-sde", sampler="flow-sde")], gate="sampler"))
        trials = [(method, s.METHOD_RATES[method][0]) for method in s.METHODS]
        self.verify_round1(s.PILOT)
        for method, lr in trials:
            await self.fit(method, s.PILOT, lr, 0)
        timing_path = RUN / "zero-timings.json"
        p.write_manifest(timing_path, self.zero_timings())
        self.artifacts.add(timing_path)
        await self.cross_worker_replay()
        await self.evaluation("zero-parity", [self.v1, *(self.online_arm(method, s.PILOT, lr, zero=True)
                                                        for method, lr in trials)], gate="zero")
        resource_path = RUN / "smoke-resources.json"
        monitor = SmokeResources(RUN, RUN / "smoke-resource-attempts" / f"{self.token}.json")
        sampling = asyncio.create_task(monitor.monitor())
        try:
            await self.workflows(s.PILOT, trials)
        finally:
            sampling.cancel()
            with suppress(asyncio.CancelledError):
                await sampling
            monitor.sample()
        if not resource_path.exists():
            retained = [s.read_sealed(self.trial_dir(method, s.PILOT, rate) / "collection/storage.json")["retained_bytes"]
                        for method, rate in trials]
            resources = monitor.report(retained, sum(len(rates) + len(s.SEEDS) - 1 for rates in s.METHOD_RATES.values()))
            shared = {sampler: s.read_sealed(self.round1_dir(s.PILOT, sampler) / "storage.json")["retained_bytes"]
                      for sampler in p.STAGE2_ROUND1}
            resources["round1_bytes_by_sampler"] = shared
            resources["projected_remaining_collection_bytes"] += len(s.SEEDS) * sum(shared.values())
            p.write_manifest(resource_path, p.seal_manifest(**resources))
        resources = s.read_sealed(resource_path)
        await self.evaluation("practice-smoke", [self.v1, *(self.online_arm(method, s.PILOT, lr)
                                                           for method, lr in trials)])
        files = [RUN / name / "summary.json" for name in ("sampler-parity", "zero-parity", "practice-smoke")]
        files.extend(self.trial_dir(method, s.PILOT, lr) / name / file for method, lr in trials
                     for name in ("round-0", "round-1", "collection", "round-2")
                     for file in ("operation.json", "collection-manifest.json" if name == "collection" else "training.json"))
        files.extend([resource_path, timing_path, self.round1_dir(s.PILOT, "flow-sde") / "stage1-identity.json",
                      self.round1_dir(s.PILOT, "euler") / "round1-pairing.json"])
        files.append(RUN / "cross-worker-replay/replay.json")
        await self.review("smoke", f"Review all {len(trials)} first fits, zero-step and journal timings, cross-worker "
                          f"and round-2 replay, practice collapse, deployment metrics, aggregate local RSS and "
                          f"minimum free disk in {resource_path}. At smoke collection "
                          f"sizes the remaining collections require about "
                          f"{resources['projected_remaining_collection_bytes'] / 2**30:.1f} GiB, before other outputs.",
                          files)

    async def pilot(self):
        if not (STATE / "smoke.reviewed.json").is_file():
            raise PhaseOrderError("All Stage 2 smoke trials need review before pilot batching")
        if s.read_sealed(RUN / "zero-timings.json") != self.zero_timings():
            raise ValueError("Modal zero-step measurements changed after smoke")
        trials = [(method, lr) for method in s.METHODS for lr in s.METHOD_RATES[method][1:]]
        await self.workflows(s.PILOT, trials, earlier=[(method, s.METHOD_RATES[method][0]) for method in s.METHODS])
        await self.evaluation("practice-pilot", [self.v1, *(self.online_arm(method, s.PILOT, lr)
                                                           for method, lr in trials)])

    def pilot_selection(self):
        from core.stage2_evaluate import gates_sampler, start_key

        smoke, pilot = (self.summary(name) for name in ("practice-smoke", "practice-pilot"))
        zero, sampler = (self.summary(name) for name in ("zero-parity", "sampler-parity"))
        gates.complete_practice(zero, 200)
        sampler_gate = gates_sampler(sampler)
        if not sampler_gate["passed"] or sampler["gates"].get("sampler") != sampler_gate:
            raise ValueError("Stage 2 sampler parity gate disagrees with the paired practice results")
        if smoke["worker"] != pilot["worker"] or smoke["lock_sha256"] != pilot["lock_sha256"]:
            raise ValueError("Stage 2 pilot waves must use the same practice starts and worker configuration")
        baseline = []
        for name, summary in zip(("practice-smoke", "practice-pilot"), (smoke, pilot), strict=True):
            gates.complete_practice(summary, 200)
            rows = [json.loads(line) for line in (RUN / name / "results.jsonl").read_bytes().splitlines()]
            reference = [row for row in rows if row["arm"] == "v1"]
            if len(reference) != 200 or any(row["voided"] for row in reference):
                raise ValueError("Stage 2 pilot v1 repetition is incomplete")
            baseline.append({start_key(row): row for row in reference})
        differences = Counter()
        for key, first in baseline[0].items():
            second = baseline[1].get(key)
            if second is None or first["noise_seed"] != second["noise_seed"]:
                raise ValueError("Stage 2 repeated v1 starts or noise identity disagree")
            gates.compare_settled((first, second), differences, evaluation=True)
            common = min(len(first["noise_sha256"]), len(second["noise_sha256"]))
            if first["noise_sha256"][:common] != second["noise_sha256"][:common]:
                raise ValueError("Stage 2 repeated v1 common noise differs")
        baseline = [{key: row["success"] for key, row in wave.items()} for wave in baseline]
        repeated = gates.repeated_baseline(baseline, (smoke, pilot))
        repeated.update(gates.render_counts(differences))
        pairing = self.verify_trial_pairing(s.PILOT, [(method, lr) for method in s.METHODS
                                                     for lr in s.METHOD_RATES[method]])
        trials = []
        pilot_entries = {}
        for method in s.METHODS:
            first_rate = s.METHOD_RATES[method][0]
            zero_arm = self.online_arm(method, s.PILOT, first_rate, zero=True)
            pilot_entries[zero_arm["arm"]] = zero_arm["worker_entries"]
            if zero_arm not in zero["checkpoints"] or gates.zero_parity(zero, "v1", zero_arm["arm"]) != zero["gates"].get(
                    zero_arm["arm"]):
                raise ValueError("Stage 2 zero rollout parity does not match the verified zero-step export")
            for lr in s.METHOD_RATES[method]:
                summary = smoke if lr == first_rate else pilot
                arm = self.online_arm(method, s.PILOT, lr)
                pilot_entries[arm["arm"]] = arm["worker_entries"]
                if arm not in summary["checkpoints"]:
                    raise ValueError("Stage 2 pilot summary references a different fit")
                trials.append(dict(method=method, lr=lr, **gates.collapse(summary, arm["arm"]),
                                   practice_sha256=summary["sha256"], training_sha256=arm["training_sha256"],
                                   checkpoint_sha256=arm["sha256"], gpu_seconds=arm["gpu_seconds"]))
        rates = gates.select_learning_rates(trials)
        return p.seal_manifest(stage=2, pilot_seed=s.PILOT, learning_rates=rates, trials=trials,
                               pilot_worker_entries=pilot_entries,
                               independent_winners=gates.independent_winners(trials), ppo_rate_source="ppo",
                               lock_file_sha256=s.lock_digests(self.locks()), source_sha256=self.source,
                               zero_parity=zero["gates"], zero_parity_sha256=zero["sha256"],
                               sampler_sha256=sampler["sha256"], sampler_parity=sampler["gates"],
                               repeated_v1=repeated, round2_pairing_sha256=pairing)

    async def freeze(self):
        selection = self.pilot_selection()
        s.pin(SELECTION, selection)
        await self.step("freeze", "freeze", RUN / "freeze", dict(selection=selection),
                        ["operation.json", "wandb-payload.json"], source_receipt="wandb-payload.json")
        self.artifacts.update([SELECTION, SELECTION.with_suffix(".sha256")])

    def selection(self):
        selection = s.read_pin(SELECTION)
        if selection != self.pilot_selection():
            raise ValueError("Stage 2 frozen selection no longer matches the full pilot grid")
        return selection

    def anchor(self, seed, method):
        from core.stage2_data import import_anchor

        self.check_snapshot(self.stage1, self.args.stage1_run / f"{s.ANCHORS[method]}-{seed}",
                            self.args.stage1_run / f"practice-{seed}")
        return import_anchor(self.args.stage1_run, self.s1_locks(), self.s1_selection(), seed, self.stage1_pool(seed),
                             method)

    def recap_inputs(self, seed):
        from methods.progress import version_sha256

        selection = self.s1_selection()
        return dict(source_sha256=self.source, pool_sha256=self.stage1_pool(seed)["recording_sha256"],
                    selection_sha256=selection["sha256"], progress_sha256=version_sha256(),
                    **{field: selection[field] for field in ("demo_pack_sha256", "gate_decisions_sha256",
                                                            "gate_recording_sha256")})

    def recap_arm(self, seed, *, with_practice=False):
        from infra.modal_posttrain import validate_stage2_dense

        out = RUN / "recap-dense" / f"seed-{seed}"
        digest, training, action_gate, entries = validate_stage2_dense(out, self.s1_locks(), seed, self.recap_inputs(seed))
        arm = dict(arm=f"{s.DENSE}:{seed}", method=s.DENSE, display_label=s.DENSE_LABEL,
                   spec=tiny_policy_spec("recap", out / "latest.pt", 1.), sha256=digest, training_sha256=training,
                   action_gate=action_gate, worker_entries=dict(fit=entries))
        if with_practice:
            summary = self.summary(f"recap-dense-practice-{seed}")
            lock = self.s1_locks()["practice"]
            gates.complete_practice(summary, len(p.stage_practice_jobs(lock, p.stage_practice_starts_per_task())))
            if (summary["lock_sha256"] != lock["sha256"]
                    or summary["checkpoints"] != [self.v1, arm, self.bad_recap_arm(arm)]
                    or summary["gates"][arm["arm"]] != gates.dense_practice(summary, arm["arm"])
                    or summary["gates"][arm["arm"]]["collapse"] is not True):
                raise ValueError(f"{s.DENSE_LABEL} practice evidence changed for seed {seed}")
            arm.update(stage1_practice_sha256=summary["sha256"], practice_gates=summary["gates"][arm["arm"]])
        return arm

    @staticmethod
    def bad_recap_arm(arm):
        return dict(arm, arm=arm["arm"] + ":bad", spec=arm["spec"].replace("recap:", "recap-bad:", 1))

    async def recap_dense(self, seed):
        self.check_snapshot(self.stage1, self.args.stage1_run / "gate-decisions")
        out = RUN / "recap-dense" / f"seed-{seed}"
        await self.step(f"recap-dense-{seed}", "recap-dense", out, dict(seed=seed, base=str(self.base),
                        demos=str(self.demos), pool=str(self.args.stage1_run / f"pool-{seed}"),
                        locks=str(self.stage1 / "locks"), gate=str(self.args.stage1_run / "gate-decisions"),
                        expected=self.recap_inputs(seed)),
                        ["training.json", "started.json", "latest.pt", "train.log", "compute.json", "operation.json",
                         "wandb-payload.json"], source_receipt="training.json")
        arm = self.recap_arm(seed)
        await self.evaluation(f"recap-dense-practice-{seed}", [self.v1, arm, self.bad_recap_arm(arm)],
                              gate="dense", starts=p.stage_practice_starts_per_task(),
                              lock=self.s1_locks()["practice"])
        return self.recap_arm(seed, with_practice=True)

    async def prepare_seed(self, seed):
        await self.import_pool(seed)
        for sampler in p.STAGE2_ROUND1:
            await self.collect_round1(seed, sampler)
        self.verify_round1(seed)
        return [await asyncio.to_thread(self.anchor, seed, method) for method in s.ANCHORS]

    def dense_smoke(self):
        arm = self.recap_arm(0, with_practice=True)
        return p.seal_manifest(seed=0, display_label=s.DENSE_LABEL, arm=arm, source_sha256=self.source)

    async def seed_workflow(self, seed, selection, prepared=None):
        if prepared is None:
            anchors = await self.prepare_seed(seed)
            dense = await self.recap_dense(seed)
        else:
            anchors, dense = prepared
        await self.workflows(seed, [(method, selection["learning_rates"][method]) for method in s.METHODS],
                             seed_slot=True)
        await self.evaluation(f"practice-{seed}", [self.v1, *anchors, dense, *(
            self.online_arm(method, seed, selection["learning_rates"][method]) for method in s.METHODS)], starts=10,
            selection=selection)

    async def seeds(self):
        selection = self.selection()
        anchors = await self.prepare_seed(0)
        dense = await self.recap_dense(0)
        path = RUN / "recap-dense/smoke.json"
        p.write_manifest(path, p.seal_manifest(seed=0, display_label=s.DENSE_LABEL, arm=dense,
                                              source_sha256=self.source))
        if s.read_sealed(path) != self.dense_smoke():
            raise ValueError(f"{s.DENSE_LABEL} smoke evidence changed before batching")
        self.artifacts.add(path)
        await self.parallel(*(self.seed_workflow(seed, selection, (anchors, dense) if seed == 0 else None)
                              for seed in s.SEEDS))

    def final_evidence(self):
        snapshot = self.check_snapshot()
        smoke = s.read_sealed(RUN / "recap-dense/smoke.json")
        if smoke != self.dense_smoke():
            raise ValueError(f"{s.DENSE_LABEL} smoke evidence changed before admission")
        selection = self.selection()
        arms = [self.v1]
        pairing = {}
        for seed in s.SEEDS:
            self.verify_round1(seed)
            pairing[str(seed)] = self.verify_trial_pairing(
                seed, [(method, selection["learning_rates"][method]) for method in s.METHODS])
            arms.extend(self.anchor(seed, method) for method in s.ANCHORS)
            arms.append(self.recap_arm(seed, with_practice=True))
            arms.extend(self.online_arm(method, seed, selection["learning_rates"][method]) for method in s.METHODS)
        practices = {seed: self.summary(f"practice-{seed}") for seed in s.SEEDS}
        gates.final_admission(arms, practices)
        admission = p.seal_manifest(stage=2, arms=arms, selection_sha256=selection["sha256"],
                                    round2_pairing_sha256=pairing,
                                    pilot_worker_entries=selection["pilot_worker_entries"],
                                    stage1_inventory_sha256=snapshot, dense_smoke_sha256=smoke["sha256"],
                                    ppo_rate=gates.ppo_rate_evidence(selection),
                                    source_sha256=self.source, practice={str(seed): summary["sha256"]
                                                                        for seed, summary in practices.items()},
                                    lock_sha256=self.locks()["final"]["sha256"])
        return admission, selection, practices

    def with_evaluation_smoke(self, admission):
        digest = require_evaluation_smoke(RUN / EVALUATION_SMOKE, self.locks()["practice"],
                                          admission["arms"], self.source)
        return p.seal_manifest(**admission, evaluation_smoke_sha256=digest)

    async def admission(self):
        admission, selection, practices = self.final_evidence()
        await self.evaluation(EVALUATION_SMOKE, admission["arms"], gate=EVALUATION_SMOKE, starts=None,
                              selection=selection, practices={str(seed): summary for seed, summary in practices.items()})
        p.write_manifest(ADMISSION, self.with_evaluation_smoke(admission))
        self.artifacts.add(ADMISSION)

    async def final(self):
        admission, selection, practices = self.final_evidence()
        if s.read_sealed(ADMISSION) != self.with_evaluation_smoke(admission):
            raise ValueError("Stage 2 final admission changed")
        await self.evaluation("final", admission["arms"], gate=None, selection=selection,
                              practices={str(seed): summary for seed, summary in practices.items()})

    def verify_completed_final(self):
        verify_final_returns(RUN / "final", self.locks()["final"], s.read_sealed(ADMISSION)["arms"], self.summary("final"))

    async def analysis(self):
        admission = s.read_sealed(ADMISSION)
        await self.step("analysis", "analysis", RUN / "analysis",
                        dict(final=str(RUN / "final"), lock=self.locks()["final"], admission=admission),
                        ["analysis.json", "operation.json", "wandb-payload.json"], source_receipt="analysis.json")

    async def run(self):
        loop = asyncio.get_running_loop()

        def interrupt(signum):
            record_failure(f"Interrupted by {signum.name}", status=128 + signum)
            if self.review_ready is not None and not self.review_ready.done():
                self.review_ready.set_result(None)

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, interrupt, sig)
        for phase in PHASES if self.args.phase == "all" else (self.args.phase,):
            self.phase = phase
            self.artifacts = set()
            with failure_scope(phase):
                try:
                    assert_no_failure()
                    check_predecessors(STATE, phase)
                    marker = STATE / f"{phase}.done"
                    if (phase == "final" and marker.is_file()) or (phase == "analysis" and self.args.phase == "analysis"):
                        self.verify_completed_final()
                    if marker.is_file():
                        saved = s.read_sealed(marker)
                        if saved["phase"] != phase or saved["files"] != file_hashes(map(Path, saved["files"])):
                            raise ValueError(f"Stage 2 phase receipt changed for {phase}")
                        continue
                    action = self.make_locks if phase == "locks" else getattr(self, phase)
                    await action()
                    assert_no_failure()
                    p.write_manifest(marker, p.seal_manifest(phase=phase, files=file_hashes(sorted(self.artifacts))))
                except (ReviewPending, PhaseOrderError):
                    raise
                except Exception as exc:
                    self.collect_errors(exc)
                    raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", *PHASES, "telemetry"))
    parser.add_argument("--max-parallel", type=int, default=3)
    parser.add_argument("--max-containers", type=int, default=64, help="Modal rollout containers per submission")
    for option, default in (("stage1-run", ROOT / "runs/stage1"),
                            ("stage1-registry", p.STAGE_SELECTION.parent),
                            ("recap-run", p.PHASE_ONE_RUN), ("fresh-600", p.FRESH_600), ("fresh-75", p.FRESH_75)):
        parser.add_argument("--" + option, default=default, type=input_path)
    args = parser.parse_args(argv)
    if args.max_parallel < 1 or not 1 <= args.max_containers <= 64:
        parser.error("Use positive --max-parallel and 1–64 --max-containers")
    try:
        cap = float(os.environ["CAP"])
        if not isfinite(cap) or cap < 0:
            raise ValueError
    except (KeyError, ValueError):
        parser.error("CAP must be the approved finite cumulative USD cap")
    for path in (RUN, REGISTRY, STATE, *LOCK_FILES, SELECTION, SELECTION.with_suffix(".sha256"), ADMISSION, FAILURE):
        if path.resolve() != path:
            parser.error("Stage 2 output namespaces must use canonical paths")
    RUN.mkdir(parents=True, exist_ok=True)
    try:
        with (RUN / ".stage2-runner.lock").open("a") as lock, failure_scope():
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.phase == "telemetry":
                from scripts.stage2_jobs import upload_saved

                upload_saved(RUN)
                return 0
            try:
                assert_no_failure()
                runner = Runner(args)
                runner.open()
            except Exception as exc:
                record_failure(exc, phase=args.phase)
                raise
            asyncio.run(runner.run())
    except ReviewPending as exc:
        print(exc, file=sys.stderr)
        return 2
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
