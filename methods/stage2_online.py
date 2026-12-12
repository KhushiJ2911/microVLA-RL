"""Shared transactional actor update and EMA export for Stage 2 GRPO and PPO."""
from dataclasses import asdict
import json
import time

import numpy as np
import torch

from core import protocols, stage2_evidence as gates, stage2_protocol as s
from core.policies import TinyVLA
from core.replay import DemoReplay
from core.rollout import setup_threads
from core.update_audit import finite, optimizer_candidate
from methods import ppo
from methods.grpo import FlowAudit, GroupReplay, check_replay
from methods.recap import ActionGates, Episode
from methods.sft import pack_manifest, pack_subset, unpack_demo_cache
from methods.stage2_euler_policy import identical, weights_hash


EXPORT_RESERVE = 90


class OnlineReplay(GroupReplay):
    """Provide the same advantage to the loss and the informative clip audit."""
    decision_advantage = None

    def batch(self, policy, indices, *, with_seed=False):
        obs, record, advantage, seeds = super().batch(policy, indices, with_seed=with_seed)
        if self.decision_advantage is not None:
            advantage = torch.as_tensor(self.decision_advantage[indices], device=policy.device)
        return obs, record, advantage, seeds


def actor_batches(size, rng):
    order = rng.permutation(size)
    offset = 0
    while True:
        part = order[offset:offset + s.ROLLOUT_BATCH]
        offset += len(part)
        if offset == size:
            order = rng.permutation(size)
            offset = s.ROLLOUT_BATCH - len(part)
            if offset:
                part = np.concatenate((part, order[:offset]))
        yield part


def actor_candidate(policy, replay, demo, indices, demo_rng, optimizer, params, audit, *, kl_ceiling=.02):
    from train import autocast

    batch, record, advantage, _ = replay.batch(policy, indices)
    logp, kl = policy.logprob(batch, record)
    log_ratio = logp - record["logp_old"]
    ratio = log_ratio.exp()
    clipped = ratio.clamp(.9, 1.1)
    actor = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    obs, actions, _ = zip(*demo.sample(s.DEMO_BATCH, demo_rng, execution_prefix=True), strict=True)
    batch = policy.collate(obs)
    batch["actions"] = torch.as_tensor(np.stack(actions), device=policy.device)
    optimizer.zero_grad(set_to_none=True)
    with autocast(policy.device):
        fm = policy.loss(batch, reduction="mean")
    loss = .75 * actor + .25 * fm
    if not finite(logp, log_ratio, ratio, kl, actor, fm, loss):
        return {}, "nonfinite_loss"
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.)
    if not finite(norm, *(p.grad for p in params)):
        return {}, "nonfinite_gradient"

    diagnostics, reason = optimizer_candidate(optimizer, params, kl_ceiling, lambda: audit.candidate(.10, ratio_quantiles=True))
    return dict(diagnostics, loss=loss.item(), actor_loss=actor.item(), demo_loss=fm.item(),
                grad_norm=norm.item()), reason


def update_actor_ema(ema, params, decay):
    """Expose just the ordered deployment parameters to Stage 1's EMA updater."""
    from train import update_ema

    actor = torch.nn.ParameterList(params)
    shadows = {name: value for (name, _), value in zip(actor.named_parameters(), ema, strict=True)}
    update_ema(shadows, actor, decay)


def run_updates(policy, ema, replay, demo, audit, config, params, deadline, metrics, optimizer, *,
                record_event=None, probe=None):
    target, ceiling = (.01, .02) if probe is None else (config["kl_target"], config["kl_ceiling"])
    if probe is not None:
        probe.initialize(params)
    seed, round_number = config["seed"], config["round"]
    draws_rng = np.random.default_rng([seed, round_number, 1])
    demo_rng = np.random.default_rng([seed, round_number, 2])
    torch.manual_seed(seed * 10 + round_number)
    unique = set()
    batches = actor_batches(metrics["decisions"], draws_rng)
    metrics.update(attempted_steps=0, accepted_steps=0, rollout_draws=0, demo_draws=0, updates=[])
    stop = "complete"
    for step in range(1, s.STEPS + 1):
        if time.perf_counter() >= deadline - EXPORT_RESERVE:
            stop = "gpu_export_reserve"
            break
        indices = next(batches)
        unique.update(indices.tolist())
        metrics["attempted_steps"] += 1
        metrics["rollout_draws"] += len(indices)
        metrics["demo_draws"] += s.DEMO_BATCH
        diagnostics, reason = actor_candidate(policy, replay, demo, indices, demo_rng, optimizer, params, audit,
                                              kl_ceiling=ceiling)
        accepted = reason is None
        if accepted:
            update_actor_ema(ema, params, config["ema"])
            if probe is not None:
                probe.accepted(params)
            metrics["accepted_steps"] += 1
            if diagnostics["kl"] >= target:
                reason = "kl_target_reached"
        event = dict(step=step, accepted=accepted, accepted_steps=metrics["accepted_steps"],
                     stop_reason=reason, elapsed_gpu_seconds=time.perf_counter() - (deadline - s.ROUND_SECONDS),
                     **diagnostics)
        metrics["updates"].append(event)
        if record_event is not None:
            record_event(event)
        print(json.dumps(event, allow_nan=False), flush=True)
        if reason is not None:
            stop = reason
            break
    metrics.update(stop_reason=stop, unique_decisions=len(unique),
                   effective_passes=metrics["rollout_draws"] / metrics["decisions"])
    # This optimizer is never exported, including the moments of a rejected candidate.


def deploy(policy, ema, names, device):
    state = policy.model.state_dict()
    weights = {**state, **dict(zip(names, ema, strict=True))}
    return TinyVLA(dict(config=asdict(policy.model_config), model=weights,
                        norm=policy.adapter.norm, tokenizer=policy.adapter.tok), device)


def initialization_parity(gate_path, reference, initialized, method):
    evidence = dict(method=method, reference_weights_sha256=weights_hash(reference.model),
                    initialized_weights_sha256=weights_hash(initialized.model),
                    actions_bit_identical=ActionGates(gate_path, reference, initialized).zero_update)
    gates.check_initialization(evidence, method)
    return evidence


def flow_movement(gate, parent, raw, deployed):
    def actions(policy):
        proposals, commands = gate.actions(policy)
        if not finite(proposals, commands):
            raise gates.GateError("Nonfinite Stage 2 Flow proposals or executable commands")
        return proposals

    prior = actions(parent)

    def measure(policy):
        current = actions(policy)
        return dict(v1_delta=(current - gate.reference).abs().mean().item(),
                    parent_delta=(current - prior).abs().mean().item())

    actor, ema = measure(raw), measure(deployed)
    return dict(raw=actor, ema=ema, finite_commands=True, raw_mean_abs_action_delta_vs_v1=actor["v1_delta"],
                ema_mean_abs_action_delta_vs_v1=ema["v1_delta"])


def train_round(inputs, assets, output, started, limit, metrics, *, record_event=None, record_phase=None, probe=None):
    config = inputs["config"]
    setup_threads(2)
    torch.set_float32_matmul_precision("highest")
    if config["method"] in s.EULER_METHODS:
        from core.policies import count_feature_rows
        from methods.stage2_euler_train import train_euler_round

        # The caller starts the L4 allowance at worker entry, including CPU replay and export.
        with count_feature_rows(metrics):
            return train_euler_round(inputs, assets, output, started, limit, metrics, record_event=record_event,
                                     record_phase=record_phase)
    v1_path, actor_path = assets / "v1.pt", assets / "actor.pt"
    gate_path = assets / "gate.npz"
    v1 = TinyVLA.load(v1_path)
    if v1.checkpoint_sha256 != protocols.V1_SHA256 or s.digest(actor_path) != inputs["actor_sha256"]:
        raise gates.GateError("Stage 2 worker checkpoint digest mismatch")
    if (s.digest(gate_path) != inputs["gate_pack_sha256"]
            or s.digest(assets / "gate-keys.json") != inputs["gate_keys_sha256"]):
        raise gates.GateError("Stage 2 worker gate pack digest mismatch")
    policy = TinyVLA.load(actor_path, "cuda")
    policy.trainable("vision+prefix")
    named = [(name, p) for name, p in policy.model.named_parameters() if p.requires_grad]
    names, params = zip(*named, strict=True)
    ema = [p.detach().clone() for p in params]
    round_number = config["round"]
    demos = inputs["demos"]
    metrics.update({key: demos[key] for key in ("demo_episode_ids", "demo_pack_sha256", "demo_cache_admission")})
    reference = v1 if round_number < 2 else TinyVLA.load(actor_path)
    recording = inputs["recording"]
    if record_phase:
        record_phase("shard_verification")
    files = {path.name: path for path in (assets / "rollouts").glob("*.npz")}
    if files.keys() != recording["shards"].keys() or any(
            s.digest(path) != recording["shards"][name] for name, path in files.items()):
        raise gates.GateError("Mounted Stage 2 shards disagree with the admitted recording")
    replay = OnlineReplay([assets / "rollouts"], inputs["behavior_sha256"],
                          shard_order=recording["shard_order"])
    if len(replay.shards) != s.EPISODES or int(replay.ends[-1]) != recording["decisions"]:
        raise gates.GateError("Replay index disagrees with the 800 admitted episodes")
    metrics.update(replay.metrics, decisions=int(replay.ends[-1]))
    if config["method"] == "grpo" and (metrics["mixed_groups"] < 50 or metrics["mixed_tasks"] < 6):
        raise gates.GateError("GRPO requires 50 mixed groups across six tasks")
    if record_phase:
        record_phase("flow_replay")
    if config["method"] in s.PPO_METHODS:
        episodes = [Episode(str(path), replay.tasks[i], recording["resets"][path.name],
                            inputs["behavior_sha256"], replay.successes[i], int(end - start), 0, 220)
                    for i, (path, start, end) in enumerate(zip(replay.shards, replay.starts, replay.ends, strict=True))]
        frozen_v1 = TinyVLA.load(v1_path, "cuda")
        replay.decision_advantage, critic = ppo.advantages(
            frozen_v1, replay, episodes, config["seed"], reward_mode=config["reward_mode"],
            progress_sha256=recording["progress_sha256"] if config["method"] == s.PPO_DENSE else None)
        del frozen_v1
        values = replay.decision_advantage
        metrics["critic"] = critic
        metrics.update({f"advantage/decision/{key}": float(getattr(values, key)())
                        for key in ("mean", "std", "min", "max")})
        metrics["advantage/decision/nonzero"] = int(np.count_nonzero(values))
        for key in tuple(metrics):
            if key.startswith("advantage/episode/"):
                del metrics[key]
    audit = FlowAudit(policy, replay, config["seed"], protocols.stage_sde_settings())
    metrics["replay"] = check_replay(audit, enforce=False)
    metrics["audit_decision_indices_sha256"] = ppo.array_hash(audit.indices)
    gates.check_replay_gate(metrics["replay"])
    if record_phase:
        record_phase("demos")
    pack = output.parent / "demos.npz"
    pack_subset(assets / "demos", demos["demos_per_task"], demos["pack_seed"], pack,
                episode_ids=demos["demo_episode_ids"], verbose=False)
    if s.digest(pack) != demos["demo_pack_sha256"]:
        raise gates.GateError("Worker demo pack differs from the pinned v1 subset")
    target = output.parent / "demo-cache"
    unpack_demo_cache(pack, target, pack_manifest(pack))
    pack.unlink()
    demo = DemoReplay(target, policy, False)
    if record_phase:
        record_phase("export_reload_gate")
    optimizer = torch.optim.AdamW(params, lr=config["lr"])
    metrics["initialization"] = initialization_parity(gate_path, reference, deploy(policy, params, names, "cpu"),
                                                      config["method"])
    metrics["initialization"]["gate_keys_sha256"] = inputs["gate_keys_sha256"]
    if (v1.model_config != policy.model_config or not identical(v1.adapter.norm, policy.adapter.norm)
            or not identical(v1.adapter.tok, policy.adapter.tok)):
        raise gates.GateError("Stage 2 flow replay changed v1 config, normalization or tokenizer")
    if round_number:
        run_updates(policy, ema, replay, demo, audit, config, params, started + limit, metrics, optimizer,
                    record_event=record_event, probe=probe)
        # Only the diagnostic may export an early, accepted KL-target stop.
        if probe is None or metrics["stop_reason"] != "kl_target_reached" or metrics["accepted_steps"] == s.STEPS:
            gates.exact_budget(dict(metrics, gpu_seconds=time.perf_counter() - started), previous_seconds=0.)
        raw = deploy(policy, params, names, "cpu")
        log_ratio, kl, times, _ = audit.likelihoods()
        if not finite(log_ratio, kl):
            raise gates.GateError("Nonfinite raw actor likelihood audit")
        metrics["round_local_raw_kl"] = kl.mean().item()
        if probe is not None:
            # The next operation replaces the live actor with the production EMA.
            probe.export(raw, policy, params, names, audit, metrics, config, output.parent)
        with torch.no_grad():
            for actor, shadow in zip(params, ema, strict=True):
                actor.copy_(shadow)
        log_ratio, kl, times, _ = audit.likelihoods()
        if not finite(log_ratio, kl):
            raise gates.GateError("Nonfinite EMA likelihood audit")
        metrics["round_local_ema_kl"] = kl.mean().item()
        metrics["round_local_ema_kl_by_time"] = audit.by_time(kl, times, lambda x: x.mean().item())
    else:
        metrics.update(attempted_steps=0, accepted_steps=0)
    deployed = deploy(policy, ema, names, "cpu")
    deployed.save(output, dict(step=metrics["accepted_steps"], stage2=config))
    reloaded = TinyVLA.load(output)
    if weights_hash(deployed.model) != weights_hash(reloaded.model):
        raise gates.GateError("Stage 2 checkpoint changed weights at export/reload")
    metrics["movement"] = dict(decisions=64, noise_seed=0)
    if round_number:
        action_gate = ActionGates(gate_path, v1, v1)
        metrics["movement"].update(flow_movement(action_gate, reference, raw, reloaded))
    else:
        parity = ActionGates(gate_path, v1, reloaded)
        metrics["movement"].update(raw_mean_abs_action_delta_vs_v1=0.,
                                   ema_mean_abs_action_delta_vs_v1=0. if parity.zero_update else None,
                                   zero_update_bit_identical=parity.zero_update,
                                   initial_weights_sha256=weights_hash(v1.model),
                                   deployed_weights_sha256=weights_hash(reloaded.model))
    gates.movement(metrics["movement"], zero=round_number == 0)
