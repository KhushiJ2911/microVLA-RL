"""Out-of-tree disk janitor for the Stage 2 run (not part of the sealed source).

Deletes only raw `shards/` directories, and only after the runner's own completion
receipts show every consumer has finished (rules from notes/briefs/probe_disk_q_out.md).
Manifests, index/storage/results files, checkpoints, logs and evaluation outputs are kept.
Every deletion is appended to the log with the bytes freed.
"""
import json
import re
import shutil
import sys
import time
from pathlib import Path

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/stage2")
LOG = Path(sys.argv[2]) if len(sys.argv) > 2 else RUN.parent / "janitor.log"
STEPS = RUN / ".stage2-runner/steps"
PILOT = "100"
SEEDS = ("0", "1", "2", "3", "4")
GROUPS = {"flow-sde": ("grpo", "ppo", "ppo-dense"), "euler": ("dsrl", "expo", "expo-ft")}
PILOT_RATES = 3  # every method tries three learning rates on the pilot seed
LR = r"[0-9.e+-]+"


def done(name):
    return (STEPS / name / "complete.json").is_file()


def steps(pattern):
    if not STEPS.is_dir():
        return []
    rx = re.compile(pattern)
    return [p.name for p in STEPS.iterdir() if rx.fullmatch(p.name)]


def size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def delete(path, reason):
    if not path.is_dir():
        return
    freed = size(path)
    shutil.rmtree(path)
    with LOG.open("a") as log:
        log.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), path=str(path),
                                  bytes=freed, reason=reason)) + "\n")


def round1_consumers_done(seed, sampler):
    for method in GROUPS[sampler]:
        names = steps(rf"{re.escape(method)}-{seed}-{LR}-round-1")
        need = PILOT_RATES if seed == PILOT else 1
        finished = [n for n in names if done(n)]
        if len(finished) < need or len(finished) != len(names):
            return False
        if seed == PILOT and not all(done(n) for n in steps(rf"{re.escape(method)}-{seed}-{LR}-round-0")):
            return False
        if seed == PILOT and not steps(rf"{re.escape(method)}-{seed}-{LR}-round-0"):
            return False
    return True


def sweep():
    if done("gate-decisions"):
        delete(RUN / "gate-decisions/shards", "gate-decisions complete")
    for seed in (PILOT, *SEEDS):
        for sampler in GROUPS:
            name = f"v1-{sampler}-{seed}"
            if done(name) and round1_consumers_done(seed, sampler):
                delete(RUN / "recordings" / name / "shards", f"{name} and all its round-1 fits complete")
    fits = RUN / "fits"
    if fits.is_dir():
        for trial in fits.iterdir():
            if done(f"{trial.name}-collection") and done(f"{trial.name}-round-2"):
                delete(trial / "collection/shards", f"{trial.name} collection and round-2 fit complete")


if __name__ == "__main__":
    while True:
        try:
            sweep()
        except Exception as exc:  # keep sweeping; never touch anything on error
            with LOG.open("a") as log:
                log.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), error=repr(exc))) + "\n")
        if (RUN / ".stage2-runner/analysis.done").exists():
            break
        time.sleep(60)
