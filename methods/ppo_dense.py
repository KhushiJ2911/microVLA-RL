"""Potential shaping for a single complete PPO episode, at decision boundaries."""

from collections import defaultdict

import numpy as np

from core.stage2_protocol import PROGRESS_SHA256
from methods import progress


def labels(row, recording):
    """Use the original terminal success and zero terminal potential, even on timeout."""
    if progress.version_sha256() != PROGRESS_SHA256 or row.get("progress_sha256") != PROGRESS_SHA256:
        raise ValueError("PPO-dense requires the pinned progress implementation and recording")
    decisions = row["policy_calls"]
    if decisions < 1:
        raise ValueError("PPO-dense needs at least one decision")
    done = recording["done"]
    if done.dtype != np.bool_ or done.shape != (decisions,) or not done[-1] or done[:-1].any():
        raise ValueError("PPO-dense requires one complete episode per shard")
    geometry = {key: recording[key] for key in progress.FIELDS if key in recording}
    progress.validate_inputs(geometry, decisions)
    phi = np.asarray(progress.from_recording(geometry), dtype=np.float64)
    if (phi.shape != (decisions,) or not np.isfinite(phi).all()
            or np.any((phi < 0) | (phi > progress.MAX_PHI))):
        raise ValueError("Invalid PPO-dense potential")
    sparse = recording["reward"]
    if (sparse.shape != phi.shape or np.any(sparse[:-1] != 0) or sparse[-1] not in (0, 1)
            or sparse[-1] != row["success"]):
        raise ValueError("Expected immutable sparse terminal reward")
    # Gamma = 1. Only the last decision receives the sparse outcome. Never
    # shift across episodes or repeat the difference for each executed action.
    return sparse + np.diff(phi, append=0.), float(row["success"]) - phi, phi


def decision_rewards(row, recording):
    return labels(row, recording)[0]


def diagnostics(episodes, traces):
    """Summarize increments by task and zero-based decision, separating terminal drops."""
    cells = defaultdict(list)
    for episode, phi in zip(episodes, traces, strict=True):
        for decision, delta in enumerate(np.diff(phi, append=0.)):
            cells[episode.task, decision].append((delta, decision == len(phi) - 1))
    rows = []
    for (task, decision), values in sorted(cells.items()):
        terminal = [x for x, last in values if last]
        rows.append(dict(task=task, decision=decision, count=len(values),
                         mean_increment=float(np.mean([x for x, _ in values])),
                         terminal_count=len(terminal),
                         mean_terminal_increment=float(np.mean(terminal)) if terminal else None))
    return rows
