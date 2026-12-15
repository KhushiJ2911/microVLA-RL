"""Validation for the FP32 Euler rollout records."""
from hashlib import sha256

import numpy as np

from core.rollout import GROUP_FIELDS, SETTLED_FIELDS, chunk_seed, edit_draw, edit_seed


OBS = ("images", "state", "tokens")
COMMON = (*OBS, "task_id", "features", "base_prefix", "selected_prefix", "executed_actions", "m",
          "reward", "done", "chunk_seed", "decision_index", "successor_index", "successor_seed", "terminal_kind")
LATENT = ("z", "mean_old", "log_std_old", "logp_old")
EDIT_KEYS = ("edit_seed", "edit_noise_sha256")
EDIT = ("edited_prefix", "twin_scores", "winner", "unit_edit")


def edit_hashes(seeds):
    return [sha256(edit_draw(edit_seed(seed)).numpy().tobytes()).hexdigest() for seed in seeds]


def validate_shard(data, job, row, producer):
    n = row["policy_calls"]
    fields = (*COMMON, *(LATENT if producer in ("v1", "dsrl") else ()),
              *(EDIT_KEYS if producer != "dsrl" else ()), *(EDIT if producer in ("expo", "expo-ft") else ()))
    identity = dict(sampler="euler", behavior_sha256=row["behavior_sha256"], flow_steps=10,
                    sampler_settings="null", **{field: job[field] for field in GROUP_FIELDS},
                    **{field: row[field] for field in SETTLED_FIELDS})
    if (any(field not in data or data[field].ndim == 0 or len(data[field]) != n for field in fields)
            or any(field not in data or data[field].shape != () or data[field].item() != value
                   for field, value in identity.items())):
        raise ValueError("Missing Euler replay fields or changed episode identity")
    m, done, reward = (data[field] for field in ("m", "done", "reward"))
    seeds = [chunk_seed(job, i) for i in range(n)]
    terminal_kind = ("success" if row["success"] else "timeout" if row["episode_length"] == row["max_episode_steps"]
                     else "failure")
    if (not np.array_equal(data["task_id"], np.full(n, job["task_id"]))
            or not np.array_equal(data["chunk_seed"], np.asarray(seeds, dtype=np.uint64))
            or not np.array_equal(data["decision_index"], np.arange(n))
            or not np.array_equal(data["successor_index"], [*range(1, n), -1])
            or not np.array_equal(data["successor_seed"], np.asarray([*seeds[1:], 0], dtype=np.uint64))
            or done.dtype != np.bool_ or not np.array_equal(done, [False] * (n - 1) + [True])
            or not np.array_equal(reward, [0] * (n - 1) + [int(row["success"])])
            or not np.array_equal(data["terminal_kind"], ["continue"] * (n - 1) + [terminal_kind])
            or m[:-1].tolist() != [5] * (n - 1) or int(m.sum()) != row["episode_length"]):
        raise ValueError("Euler replay keys, successor or terminal ordering disagree with the episode")
    for field in ("base_prefix", "selected_prefix", "features", *LATENT, *EDIT):
        if field not in fields or field == "winner":
            continue
        value = data[field]
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Euler replay requires finite FP32 {field}")
    for field in ("base_prefix", "selected_prefix", "executed_actions"):
        if data[field].shape != (n, 5, 7):
            raise ValueError(f"Invalid Euler prefix shape for {field}")
    if not np.isfinite(data["executed_actions"]).all():
        raise ValueError("Nonfinite Euler executed commands")
    if producer in ("v1", "dsrl"):
        if (any(data[field].shape != (n, 16, 7) for field in LATENT[:-1]) or data["logp_old"].shape != (n,)
                or np.any(data["log_std_old"]) or not np.array_equal(data["base_prefix"], data["selected_prefix"])):
            raise ValueError("Invalid fixed-variance Euler recording or selected prefix")
    else:
        winner, scores = data["winner"], data["twin_scores"]
        if (winner.dtype != np.bool_ or winner.shape != (n,) or scores.shape != (n, 2, 2)
                or data["edited_prefix"].shape != (n, 5, 7) or data["unit_edit"].shape != (n, 35)):
            raise ValueError("Invalid EXPO candidate or score shape")
        conservative = scores.min(axis=-1)
        selected = np.where(winner[:, None, None], data["edited_prefix"], data["base_prefix"])
        if (not np.array_equal(winner, conservative[:, 1] > conservative[:, 0])
                or not np.array_equal(selected, data["selected_prefix"])):
            raise ValueError("EXPO recording disagrees with its candidate selection")
    if producer != "dsrl":
        if not np.array_equal(data["edit_seed"], np.asarray([edit_seed(seed) for seed in seeds], dtype=np.uint64)):
            raise ValueError("Euler edit keys disagree with the locked base stream")
        realized = data["edit_noise_sha256"].tolist()
        if realized != edit_hashes(seeds):
            raise ValueError("Euler edit noise hashes disagree with their registered keys")
        return realized
