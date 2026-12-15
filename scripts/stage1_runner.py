"""Schedule the documented Stage 1 commands from the repository root."""
import argparse
import asyncio
import fcntl
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
import signal
import subprocess
import sys
from uuid import uuid4

from core import protocols, stage_evidence, stage_exclusions, stage_layout
from core.common import atomic_write
from core.stage_preflight import validate_power_report, validate_progress_report
from core.stage_test_evidence import certified, source_tree_hash
from core.stage_wandb import missing_analysis_publications
from infra.spend import SpendRefused, assert_no_failure, record_failure, stage_failure_path
from methods import progress


PHASES = ("pilot-a", "pilot-b", "freeze", "seeds", "final")
RUN = stage_layout.run_directory().relative_to(protocols.REPO_ROOT)
LOCKS = Path("experiments/05_comparison/stage1/locks")
LOCK_FILES = tuple(LOCKS / name for name in ("practice.json", "final.json", "pools.json", "locks.sha256"))
SELECTION = LOCKS.parent / "selection.json"
EXCLUSIONS = LOCKS.parent / "exclusions.json"
RATES = dict(zip(protocols.STAGE_LRS, ("3e-5", "1e-4", "3e-4"), strict=True))
PILOT_SUMMARY = RUN / stage_layout.practice_name(stage_layout.PILOT) / "summary.json"
SAMPLER_SUMMARY = RUN / "pool-sampler-parity/summary.json"
PILOT_EVIDENCE = ["--pilot-summary", PILOT_SUMMARY, "--sampler-summary", SAMPLER_SUMMARY]


class StepFailed(RuntimeError):
    def __init__(self, step, status, *, detail=None):
        detail = detail or f"exited with status {status}"
        super().__init__(f"{step} {detail}. See {RUN / 'logs' / (step + '.log')}.")
        self.step = step
        self.status = status


class ReviewPending(RuntimeError):
    pass


class StageStopped(RuntimeError):
    pass


def file_hash(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def hashes(files):
    return {str(path): file_hash(path) for path in files}


def write_json(path, data):
    with atomic_write(path, "w") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def completed_report(path, kind):
    if not path.exists():
        return False
    if kind == "power":
        validate_power_report(json.loads(path.read_bytes()), path)
    else:
        try:
            validate_progress_report(json.loads(path.read_bytes()), path, progress_sha256=progress.version_sha256())
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            return False
    return True


def current_progress(path):
    return path.is_file() and json.loads(path.read_bytes()).get("progress_sha256") == progress.version_sha256()


def missing_audit_clip(audit):
    for entry in json.loads(audit.read_bytes())["episodes"]:
        path = audit.parent / entry["video"]
        if not path.is_file() or file_hash(path) != entry["video_sha256"]:
            return True
    return False


def policy(mode, out):
    kind = "recap" if mode in protocols.RECAP_VARIANTS else "tiny"
    return f"{kind}:{out / 'latest.pt'}"


class Runner:
    def __init__(self, args):
        self.args = args
        self.state = (RUN / ".stage1-runner").resolve()
        self.logs = RUN / "logs"
        self.failure = stage_failure_path()
        self.status = None
        self.review_ready = None
        self.token = uuid4().hex[:12]
        self.active = {}
        self.review_input = b""
        self.prefix = f"microvla-s1-{self.token}-"
        self.py = os.environ["PY"]
        self.v1 = f"tiny:{os.environ['V1']}"
        self.spend = ["--spend-cap", os.environ["CAP"]]
        self.eval = ["--protocol", "stage", "--wandb", "online", *self.spend]
        self.fit_slots = asyncio.Semaphore(args.max_parallel)
        self.seed_slots = asyncio.Semaphore(min(len(protocols.ANALYSIS_SEEDS), args.max_parallel))

    def check_active(self):
        self.ensure_running()
        for process, name in self.active.items():
            status = process.poll()
            if status:
                raise StepFailed(name, status if status > 0 else 128 - status)

    def ensure_running(self):
        if self.status is not None:
            raise StageStopped(f"Stage 1 is blocked by {self.failure}")
        assert_no_failure()

    def record_failure(self, exc, status):
        if self.status is not None:
            return
        try:
            record_failure(exc, phase=self.args.phase, step=getattr(exc, "step", None), status=status)
        except OSError as error:
            print(f"Could not write {self.failure}: {error}", file=sys.stderr, flush=True)
        self.status = status
        print(f"{exc}\nStage 1 is draining active steps.", file=sys.stderr, flush=True)
        if self.review_ready is not None and not self.review_ready.done():
            self.review_ready.set_result(None)

    async def parallel(self, *steps):
        async def guarded(step):
            try:
                await step
            except Exception as exc:
                self.record_failure(exc, getattr(exc, "status", 1))

        await asyncio.gather(*(guarded(step) for step in steps))
        self.ensure_running()

    def receipt(self, name):
        return self.state / "steps" / name / "complete.json"

    def check_committed_files(self, step, files):
        receipt = json.loads(self.receipt(step).read_bytes())
        if receipt["files"] != hashes(files):
            raise ValueError(f"Committed evidence changed for {step}. See {self.receipt(step)}.")

    def check_preflight(self):
        log, report = self.logs / "tests.log", self.logs / "tests.json"
        if not certified(report, source_tree_hash()):
            raise ValueError("All required preflight tests must pass on the current source tree. "
                             "Complete pilot-a to certify the current source.")
        self.check_committed_files("tests", [log, report])

    def archive_pilot_flip_stop(self):
        if self.args.phase != "pilot-a" or not self.failure.is_file():
            return
        failure = json.loads(self.failure.read_bytes())
        for mode in protocols.RECAP_VARIANTS:
            for lr, rate in RATES.items():
                name = stage_layout.fit_name(mode, stage_layout.PILOT, lr)
                if (failure.get("phase"), failure.get("step"), failure.get("status")) != ("pilot-a", name, 1):
                    continue
                if self.receipt(name).is_file():
                    return
                receipt = RUN / name / "training.json"
                reason = stage_evidence.FLIP_FAILURE_REASON
                if failure.get("error") not in {f"{reason}. See {path}." for path in (receipt, receipt.resolve())}:
                    return
                if self.reuse_failed_fit(stage_exclusions.PILOT, mode, rate, 400, receipt):
                    # The legacy pilot had already submitted the sparse sweep when the first failure stopped it.
                    for sparse_lr, sparse_rate in RATES.items():
                        sparse_name = stage_layout.fit_name("recap", stage_layout.PILOT, sparse_lr)
                        if sparse_name != name and not self.receipt(sparse_name).is_file():
                            self.reuse_failed_fit(stage_layout.PILOT, "recap", sparse_rate, 400,
                                                  RUN / sparse_name / "training.json")
                    failures = stage_exclusions.read(EXCLUSIONS)
                    if stage_exclusions.failed_rates(failures, "recap") != set(protocols.STAGE_LRS):
                        return
                    archived = self.state / "prior-failures" / f"{self.token}.json"
                    archived.parent.mkdir(parents=True, exist_ok=True)
                    self.failure.rename(archived)
                    print(f"Archived the pre-A7 flip-gate stop at {archived}.", flush=True)
                return

    async def step(self, name, command, files=(), *, env=None, adopt=None, repair=None, progress_artifact=None,
                   validate=None, gate_exclusion=None):
        self.check_active()
        log = self.logs / f"{name}.log"
        receipt = self.receipt(name)
        state = receipt.parent
        command = list(map(str, command))
        # The approved cap may be raised between attempts without changing the step's inputs.
        identity = [value for i, value in enumerate(command) if i == 0 or command[i - 1] != "--spend-cap"]

        def evidence():
            if validate is not None:
                validate()
            return dict(command=identity, env=env, files=hashes(files))

        if progress_artifact is not None and progress_artifact.is_file() and not current_progress(progress_artifact):
            # The collector and fitter resume in place. Move old outputs and publication state aside together.
            archived = self.state / "stale-progress" / self.token / name
            archived.mkdir(parents=True)
            if state.exists():
                state.rename(archived / "state")
            progress_artifact.parent.rename(archived / "output")

        if receipt.is_file():
            previous = json.loads(receipt.read_bytes())
            refresh_preflight = name in ("tests", "demo-progress") and not adopt()
            if not refresh_preflight and previous != await asyncio.to_thread(evidence):
                raise ValueError(f"Completed step {name} has changed inputs or evidence. See {receipt}.")
            if not refresh_preflight and (repair is None or not repair()):
                print(f"Skipped {name} (validated receipt)", flush=True)
                return
            if repair is not None:
                receipt.unlink()
        if adopt is not None and adopt():
            with log.open("a") as output:
                output.write("Reused validated Stage 1 output.\n")
            write_json(receipt, evidence())
            print(f"Skipped {name} (validated output)", flush=True)
            return

        # Outputs imported from a sequential run may already have published W&B.
        imported = name != "analysis" and not state.exists() and files and all(path.is_file() for path in files)
        state.mkdir(parents=True, exist_ok=True)
        if imported:
            (state / "prior-output").touch()
        child_env = dict(os.environ, **(env or {}), MICROVLA_STAGE1_STEP=self.prefix + name,
                         MICROVLA_STAGE1_PHASE=self.args.phase,
                         MICROVLA_STAGE1_STATE=str(state), MICROVLA_STAGE1_FAILURE=str(self.failure.resolve()))
        with log.open("ab") as output:
            output.write(f"\n--- {self.args.phase}: {name} ({self.token}) ---\n".encode())
            output.flush()
            print(f"Starting {name}. See {log}.", flush=True)
            self.check_active()
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=child_env)
        self.active[process] = name
        try:
            while (status := process.poll()) is None:
                await asyncio.sleep(.1)
            if status:
                raise StepFailed(name, status if status > 0 else 128 - status)
            if gate_exclusion is not None and gate_exclusion():
                return
            if adopt is not None and not adopt():
                raise StepFailed(name, 1)
            if progress_artifact is not None and not current_progress(progress_artifact):
                raise StepFailed(name, 1, detail="is missing current progress evidence")
            committed = await asyncio.to_thread(evidence)
            if repair is not None and repair():
                raise StepFailed(name, 1, detail="is missing required completion evidence")
            write_json(receipt, committed)
        finally:
            del self.active[process]

    async def module(self, step, module, *args, **kwargs):
        await self.step(step, [self.py, "-m", module, *args], **kwargs)

    async def review(self, name, message, files):
        receipt = self.state / f"{name}.json"
        evidence = hashes(files)
        if receipt.is_file() and json.loads(receipt.read_bytes()) == evidence:
            return
        print(f"{message}\nType reviewed to continue.", flush=True)
        loop = asyncio.get_running_loop()
        fd = sys.stdin.fileno()
        while b"\n" not in self.review_input:
            ready = loop.create_future()
            try:
                loop.add_reader(fd, lambda: ready.done() or ready.set_result(None))
            except PermissionError:
                pass  # Regular files are already ready to read.
            else:
                self.review_ready = ready
                try:
                    await ready
                finally:
                    self.review_ready = None
                    loop.remove_reader(fd)
            self.ensure_running()
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            self.review_input += chunk
        response, _, self.review_input = self.review_input.partition(b"\n")
        if response.strip() != b"reviewed":
            raise ReviewPending(f"Review pending. Resume {self.args.phase} when it is complete.")
        write_json(receipt, evidence)

    async def pool(self, seed=None):
        name, split = ("gate-decisions", ["--practice"]) if seed is None else (
            f"pool-{seed}", ["--seed", seed, "--sampler", "flow-sde"])
        out = RUN / name
        await self.module(name, "scripts.collect_pool", *split, "--locks", LOCKS, "--base", self.v1,
                          "--out", out, *self.spend,
                          progress_artifact=out / "collection-manifest.json",
                          files=[out / file for file in ("manifest.json", "collection.json", "collection-manifest.json",
                                                        "results.jsonl")])

    def reuse_failed_fit(self, seed, mode, rate, steps, receipt):
        from methods.sft import output_lock

        lr = float(rate)
        if (steps != 400 or mode not in protocols.RECAP_VARIANTS
                or receipt.resolve() != stage_evidence.exclusion_fit_receipt(mode, seed, lr)
                or not receipt.is_file() or receipt.with_name("latest.pt").exists()):
            return False
        with output_lock(receipt.parent):
            locks = protocols.read_stage_locks(LOCKS)
            event = stage_evidence.canonical_exclusion_event(mode, seed, lr, stage_exclusions.FLIP_GATE,
                                                            locks, adopting=True)
            if event is None:
                return False
            stage_exclusions.record([event], EXCLUSIONS, locks=locks)
        print(f"{receipt.parent.name} failed gate ({event['values']['mean_abs_good_bad_action_delta']}); "
              f"recorded in {EXCLUSIONS}.", flush=True)
        return True

    async def fit(self, seed, mode, rate, steps, name):
        out = RUN / name
        receipt = out / "training.json"

        def gate_exclusion():
            return not self.receipt(name).is_file() and self.reuse_failed_fit(seed, mode, rate, steps, receipt)

        async with self.fit_slots:
            self.check_active()
            trial = (mode, seed, float(rate)) if steps == 400 else None
            if stage_exclusions.registered_output(out, trial=trial, path=EXCLUSIONS):
                return
            if gate_exclusion():
                return
            await self.module(name, "infra.modal_posttrain", "--mode", mode, "--seed", seed, "--base", self.v1,
                              "--gpu", "L4", "--pool", RUN / f"pool-{seed}", "--locks", LOCKS,
                              "--gate-decisions", RUN / "gate-decisions", "--demo-cache", os.environ["DEMOS"],
                              "--steps", steps, "--batch-size", 64, "--lr", rate, "--freeze", "vision+prefix",
                              "--ema", ".999", "--out", out, *self.spend,
                              progress_artifact=receipt,
                              files=[out / file for file in ("latest.pt", "training.json", "train.log", "compute.json")],
                              gate_exclusion=gate_exclusion,
                              validate=lambda: stage_evidence.require_demo_cache_admission(json.loads(receipt.read_bytes())))

    async def practice(self, name, arms, *args):
        out = RUN / name
        if stage_exclusions.registered_output(out, path=EXCLUSIONS):
            return
        await self.module(name, "core.evaluate", *self.eval, "--lock", LOCKS / "practice.json", *args,
                          "--policy", *arms, "--out", out,
                          files=[out / file for file in ("summary.json", "results.jsonl", "arms.json",
                                                        "commits/results.jsonl")])

    async def pilot_a(self):
        options = [arg for flag in ("recap_run", "fresh_600", "fresh_75")
                   if (value := getattr(self.args, flag)) is not None
                   for arg in ("--" + flag.replace("_", "-"), value)]
        adopt_locks = (lambda: bool(protocols.read_stage_locks(LOCKS))) if (
            not self.receipt("stage-lock").exists() and any(path.exists() for path in LOCK_FILES)) else None
        await self.module("stage-lock", "core.protocols", "stage-lock", "--stage", 1, "--out", LOCKS,
                          *options, files=LOCK_FILES, adopt=adopt_locks)
        await self.module("verify", "core.protocols", "verify", "--stage", 1, "--locks", LOCKS,
                          *options, files=LOCK_FILES)
        power = RUN / "power-cost-a7.json"
        await self.module("power-a7", "infra.modal_power", "--out", power, *self.spend,
                          files=[power], adopt=lambda: completed_report(power, "power"))
        test_log, test_report = self.logs / "tests.log", self.logs / "tests.json"
        await self.module("tests", "infra.modal_tests", *self.spend, "--stage1-report", test_report,
                          "--", "-q", files=[test_log, test_report],
                          env=dict(MICROVLA_V1=os.environ["V1"], MICROVLA_DEMO_CACHE=os.environ["DEMOS"]),
                          adopt=lambda: test_log.is_file() and certified(test_report, source_tree_hash()))
        demos = RUN / "demo-progress.json"
        raw_demos = os.environ.get("RAW_SPATIAL_DEMOS")
        demo_args = ["--demos", raw_demos] if raw_demos else []
        await self.module("demo-progress", "infra.modal_progress", *demo_args,
                          "--out", demos, *self.spend, files=[demos], adopt=lambda: completed_report(demos, "progress"))
        await self.review("preflight-review", "Record the lock verification, publish the power and cost tables, "
                          "and review the test log and demo progress traces as described in docs/usage.md.",
                          [*LOCK_FILES, power, test_log, test_report, demos])
        await self.practice("pool-sampler-parity", [self.v1], "--compare-sde")
        if self.args.max_parallel == 1:
            await self.pool(stage_exclusions.PILOT)
            await self.pool()
        else:
            await self.parallel(self.pool(stage_exclusions.PILOT), self.pool())
        await self.review("pool-review", "Review the ten highest-Φ failure clips listed in "
                          "runs/stage1/pool-100/collection-manifest.json.",
                          [RUN / "pool-100/collection-manifest.json"])
        # Failed pilot fits are checked against the committed input digests from this export.
        await self.fit(stage_exclusions.PILOT, "sft-continue", "1e-4", 0, "pilot-sft-continue-zero")
        trials = [("1e-4", 0), *((rate, 400) for rate in RATES.values())]
        await self.parallel(*(self.fit(stage_exclusions.PILOT, mode, rate, steps,
                                      stage_layout.fit_name(mode, stage_layout.PILOT, float(rate), steps=steps))
                              for mode in protocols.STAGE_METHODS for rate, steps in trials
                              if (mode, steps) != ("sft-continue", 0)))

    async def pilot_b(self):
        arms = [self.v1]
        failures = stage_exclusions.read(EXCLUSIONS)
        for mode in protocols.STAGE_METHODS:
            failed = stage_exclusions.failed_rates(failures, mode)
            if failed == set(protocols.STAGE_LRS):
                continue
            arms.append(policy(mode, RUN / stage_layout.fit_name(mode, stage_layout.PILOT, None, steps=0)))
            for lr in RATES:
                if lr in failed:
                    continue
                spec = policy(mode, RUN / stage_layout.fit_name(mode, stage_layout.PILOT, lr))
                arms.append(spec)
                if mode in protocols.RECAP_VARIANTS:
                    arms.append(spec.replace("recap:", "recap-bad:", 1))
        await self.practice(stage_layout.practice_name(stage_layout.PILOT), arms)

    async def freeze(self):
        await self.module("freeze-selection", "core.evaluate", "freeze-selection", "--locks", LOCKS,
                          *PILOT_EVIDENCE, *self.spend, files=[SELECTION, SELECTION.with_suffix(".sha256")])

    def recipes(self):
        self.check_committed_files("freeze-selection", [SELECTION, SELECTION.with_suffix(".sha256")])
        selection = json.loads(SELECTION.read_bytes())
        stage_evidence.check_frozen_pilot_exclusions(selection, stage_exclusions.read(EXCLUSIONS))
        return protocols.stage_recipes(selection["learning_rates"])

    async def seed(self, seed, recipes):
        async with self.seed_slots:
            await self.pool(seed)
            await self.parallel(*(self.fit(seed, mode, RATES[rate], 400, stage_layout.fit_name(recipe, seed, rate))
                                  for recipe, (mode, rate) in recipes.items()))
            failures = stage_exclusions.read(EXCLUSIONS)
            trained = [policy(mode, RUN / stage_layout.fit_name(recipe, seed, rate))
                       for recipe, (mode, rate) in recipes.items()
                       if rate not in stage_exclusions.failed_rates(failures, mode, seed)]
            bad = [spec.replace("recap:", "recap-bad:", 1) for spec in trained if spec.startswith("recap:")]
            await self.practice(stage_layout.practice_name(seed), [self.v1, *trained, *bad],
                                "--practice-starts-per-task", 10)

    async def seeds(self):
        recipes = self.recipes()
        await self.parallel(*(self.seed(seed, recipes) for seed in protocols.ANALYSIS_SEEDS))

    async def final(self):
        out = RUN / "final"
        if stage_exclusions.registered_output(out, path=EXCLUSIONS):
            return
        (self.state / "final.done").unlink(missing_ok=True)
        audit = out / "audit-videos/selection.json"
        marker = out / "run-id.json"
        failures = stage_exclusions.read(EXCLUSIONS)
        if marker.is_file() and not current_progress(marker):
            raise ValueError("Stage 1 final run-id marker has a different or missing progress implementation")
        if marker.is_file() and json.loads(marker.read_bytes()).get("exclusions_sha256") != stage_exclusions.digest(failures):
            raise ValueError("Stage 1 final run-id marker disagrees with the exclusion ledger")
        recipes = self.recipes()
        excluded = stage_exclusions.excluded_variants(failures)
        arms = [self.v1, *(policy(mode, RUN / stage_layout.fit_name(recipe, seed, rate))
                           for seed in protocols.ANALYSIS_SEEDS
                           for recipe, (mode, rate) in recipes.items() if mode not in excluded)]
        summaries = [RUN / stage_layout.practice_name(seed) / "summary.json" for seed in protocols.ANALYSIS_SEEDS]
        await self.module("final", "core.evaluate", *self.eval, "--lock", LOCKS / "final.json",
                          *PILOT_EVIDENCE, "--practice-summary", *summaries, "--policy", *arms, "--out", out,
                          files=[out / file for file in ("summary.json", "results.jsonl", "arms.json", "run-id.json",
                                                        "lock.json", "commits/results.jsonl")] + [audit],
                          repair=lambda: missing_audit_clip(audit))
        await self.module("analysis", "experiments.05_comparison.analysis", "--results", out / "results.jsonl",
                          "--out", out / "analysis.json", *self.spend, files=[out / "analysis.json"],
                          repair=lambda: self.missing_analysis_publication(out))

    def missing_analysis_publication(self, out):
        return bool(missing_analysis_publications(out, file_hash(out / "results.jsonl")))

    async def run(self):
        loop = asyncio.get_running_loop()

        def interrupt(sig):
            self.record_failure(RuntimeError(f"Interrupted by {sig.name}"), 128 + sig)

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, interrupt, sig)
        phase = self.args.phase
        try:
            if phase != "pilot-a":
                self.check_committed_files("verify", LOCK_FILES)
                self.check_preflight()
            await getattr(self, phase.replace("-", "_"))()
            self.ensure_running()
            write_json(self.state / f"{phase}.done", {"phase": phase})
        except ReviewPending as exc:
            print(exc, file=sys.stderr)
            return 2
        except Exception as exc:
            self.record_failure(exc, getattr(exc, "status", 1))
            return self.status
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--max-parallel", type=int, default=20)
    for flag in ("--recap-run", "--fresh-600", "--fresh-75"):
        parser.add_argument(flag, type=Path, help="override a historical lock source for pilot-a")
    args = parser.parse_args()
    if args.max_parallel < 1:
        parser.error("--max-parallel must be positive")
    if args.phase != "pilot-a" and any((args.recap_run, args.fresh_600, args.fresh_75)):
        parser.error("historical lock sources apply to pilot-a")
    try:
        cap = float(os.environ["CAP"])
    except ValueError:
        parser.error("CAP must be a finite nonnegative dollar amount")
    if not isfinite(cap) or cap < 0:
        parser.error("CAP must be a finite nonnegative dollar amount")
    runner = Runner(args)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / ".stage1-runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another Stage 1 phase is running")
        try:
            runner.archive_pilot_flip_stop()
            assert_no_failure()
        except (OSError, ValueError, SpendRefused) as exc:
            parser.error(str(exc))
        for earlier in PHASES[:PHASES.index(args.phase)]:
            if not (runner.state / f"{earlier}.done").is_file():
                parser.error(f"complete {earlier} before {args.phase}")
        if not Path(os.environ["V1"]).expanduser().is_file():
            parser.error("V1 must point to the preregistered checkpoint file")
        if not Path(os.environ["DEMOS"]).expanduser().is_dir():
            parser.error("DEMOS must point to its asset directory")
        raw_demos = os.environ.get("RAW_SPATIAL_DEMOS")
        if raw_demos and not Path(raw_demos).expanduser().is_dir():
            parser.error("RAW_SPATIAL_DEMOS must point to its asset directory")
        runner.logs.mkdir(exist_ok=True)
        return asyncio.run(runner.run())


if __name__ == "__main__":
    sys.exit(main())
