"""Sample the local Linux process tree and free space during smoke workflows."""
import asyncio
from collections import defaultdict
import os
from pathlib import Path
import shutil
from tempfile import gettempdir

from core import protocols as p, stage2_protocol as s
from core.common import atomic_write


def process_tree_rss_kib(root, proc=Path("/proc")):
    children, rss = defaultdict(list), {}
    for path in proc.glob("[0-9]*/stat"):
        try:
            fields = path.read_text(errors="replace").rsplit(")", 1)[1].split()
            pid = int(path.parent.name)
            children[int(fields[1])].append(pid)
            rss[pid] = int(fields[21])
        except (FileNotFoundError, ProcessLookupError):
            continue
    if root not in rss:
        raise RuntimeError("Stage 2 smoke cannot sample the local process tree")
    pending = [root]
    pages = 0
    while pending:
        pid = pending.pop()
        pages += rss[pid]
        pending.extend(children[pid])
    return pages * os.sysconf("SC_PAGE_SIZE") // 1024


class SmokeResources:
    def __init__(self, out, journal):
        self.paths = {"run": out, "temporary": Path(gettempdir())}
        self.journal = journal
        self.initial = self.free()
        self.minimum = dict(self.initial)
        self.peak = 0
        self.samples = 0

    def free(self):
        return {name: shutil.disk_usage(path).free for name, path in self.paths.items()}

    def sample(self):
        self.peak = max(self.peak, process_tree_rss_kib(os.getpid()))
        for name, available in self.free().items():
            self.minimum[name] = min(self.minimum[name], available)
        self.samples += 1
        with atomic_write(self.journal, "wb") as file:
            file.write(p.manifest_bytes(p.seal_manifest(samples=self.samples, peak_rss_kib=self.peak,
                                                       initial=self.initial, minimum=self.minimum)))

    async def monitor(self):
        while True:
            self.sample()
            await asyncio.sleep(1)

    def report(self, retained, remaining):
        self.sample()
        remaining_bytes = max(retained) * remaining
        attempts = [s.read_sealed(path) for path in self.journal.parent.glob("*.json")]
        minimum = {name: min(attempt["minimum"][name] for attempt in attempts) for name in self.paths}
        return dict(samples=sum(attempt["samples"] for attempt in attempts), interval_seconds=1,
                    peak_process_tree_rss_kib=max(attempt["peak_rss_kib"] for attempt in attempts),
                    minimum_free_disk_bytes=minimum,
                    remaining_round2_collections=remaining, projected_remaining_collection_bytes=remaining_bytes,
                    largest_attempt_disk_drawdown_bytes={name: max(attempt["initial"][name] - attempt["minimum"][name]
                                                                   for attempt in attempts) for name in self.paths},
                    ending_free_disk_bytes=self.free(), retained_bytes_per_smoke_collection=retained)
