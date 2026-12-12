"""Exact-budget Stage 2 training for fixed-variance DSRL, EXPO and EXPO-FT."""
from hashlib import sha256
import json
from math import exp, isfinite
import time

import numpy as np
import torch
from torch.func import functional_call

from core import protocols as p, stage2_evidence as gates, stage2_protocol as s
from core.policies import TinyVLA, load_policy
from core.replay import DemoReplay
from core.rollout import SHARD_IDENTITY_FIELDS, edit_draw, edit_seed
from core.stage2_euler_data import COMMON, EDIT, EDIT_KEYS, LATENT, OBS
from core.update_audit import finite, likelihood_stats, optimizer_candidate, stratified_indices
from methods import dsrl, expo
from methods.grpo import GroupedReplay
from methods.ppo import array_hash
from methods.sft import pack_manifest, pack_subset, unpack_demo_cache
from methods.recap import GATE_SEED
from methods.stage2_euler_policy import EulerPolicy, bitwise, identical, weights_hash
from methods.stage2_online import EXPORT_RESERVE, actor_batches, update_actor_ema


class EulerReplay(GroupedReplay):
    def __init__(self, directory, recording):
        producer = recording["producer"]
        extra = (*(LATENT if producer in ("v1", "dsrl") else ()),
                 *(EDIT_KEYS if producer != "dsrl" else ()), *(EDIT if producer in ("expo", "expo-ft") else ()))
        self.fields = (*COMMON, *extra)
        super().__init__([directory], recording["behavior_sha256"], (*SHARD_IDENTITY_FIELDS, *self.fields),
                         shard_order=recording["shard_order"])
        self.starts = np.array([0, *self.ends[:-1]])

    def rows(self, indices):
        episodes = np.searchsorted(self.ends, indices, side="right")
        for episode, index in zip(episodes, indices - self.starts[episodes], strict=True):
            data = self._load(episode)
            yield {key: value[index] for key, value in data.items()}, episode

    def batch(self, policy, indices):
        rows = list(self.rows(indices))
        obs = policy.collate([{key: row[key] for key in OBS} for row, _ in rows])
        keys = ("features", "task_id", "base_prefix", "selected_prefix", "m", "reward", "done")
        if policy.name == "dsrl":
            keys += LATENT
        values = policy.collate([{key: row[key] for key in keys} for row, _ in rows])
        values["advantage"] = torch.as_tensor([self.advantages[i] for _, i in rows], device=policy.device)
        return obs, values


def base_draw(policy, seed):
    return policy.sample_noise(1, torch.Generator().manual_seed(int(seed)))


def training_draws(policy, rng, count, *, edit=False):
    seeds = rng.integers(0, 2**63, size=count, dtype=np.int64)
    generator = edit_draw if edit else lambda key: base_draw(policy, key)
    return torch.cat([generator(int(seed)) for seed in seeds]).to(policy.device)


def replay_difference(actual, expected):
    mismatch = not bitwise(actual, expected)
    if not mismatch:
        return dict(mismatch=False, max_abs_diff=0.)
    a, b = (torch.as_tensor(value).detach().cpu().double() for value in (actual, expected))
    delta = (a - b).abs().max().item() if a.shape == b.shape and a.numel() else None
    return dict(mismatch=True, max_abs_diff=delta if delta is not None and isfinite(delta) else None)


@torch.inference_mode()
def replay_compatibility(policy, replay, recording, indices, *, diagnose=False):
    """Diagnostics return individual comparisons, never a sealed training receipt."""
    counts = dict.fromkeys(map(str, p.TASKS), 0)
    cpu = policy.device
    ratio_error = kl_max = 0.
    results = []
    for position, (row, episode) in enumerate(replay.rows(indices)):
        task, seed = int(row["task_id"]), int(row["chunk_seed"])
        issues = []
        batch = policy.collate([{key: row[key] for key in OBS}])
        eps = base_draw(policy, seed)
        edit_key = edit_seed(seed)
        eta = edit_draw(edit_key)
        if "edit_seed" in row and (edit_key != int(row["edit_seed"])
                or sha256(eta.numpy().tobytes()).hexdigest() != row["edit_noise_sha256"]):
            if not diagnose:
                raise gates.GateError("Euler replay edit draw disagrees with its recording")
            issues.append("edit_draw")
        proposal, commands, transition = policy.act(batch, noise=eps, task_ids=[task], edit_noise=eta, record=True)
        m = int(row["m"])
        pairs = dict(selected_prefix=(proposal[0, :5], row["selected_prefix"]),
                     base_prefix=(transition["base_prefix"][0], row["base_prefix"]),
                     executed_actions=(commands[0, :m], row["executed_actions"][:m]),
                     features=(transition["features"][0], row["features"]))
        if not diagnose and any(not bitwise(*pair) for pair in pairs.values()):
            raise gates.GateError("Euler collecting policy failed feature, prefix or command replay", task=task)
        if policy.name == "dsrl":
            values = {key: torch.as_tensor(row[key], device=cpu).unsqueeze(0) for key in LATENT}
            if (not bitwise(transition["z"], values["z"]) or torch.count_nonzero(values["log_std_old"])
                    or not bitwise(values["z"], values["mean_old"] + eps)):
                if not diagnose:
                    raise gates.GateError("DSRL recorded latent or fixed variance disagrees with its keyed draw")
                issues.append("dsrl_latent_or_variance")
            ratio_error = max(ratio_error, abs((transition["logp_old"] - values["logp_old"]).exp().item() - 1))
            kl_max = max(kl_max, dsrl.gaussian_kl(values["mean_old"], values["log_std_old"],
                                                transition["mean_old"], transition["log_std_old"]).item())
        elif recording["producer"] == "v1":
            if transition["winner"].any() or torch.count_nonzero(transition["twin_scores"]):
                if not diagnose:
                    raise gates.GateError("Initialized EXPO selector must score both candidates at zero and choose v1")
                issues.append("expo_selector")
        elif any(not bitwise(transition[key][0], row[key]) for key in EDIT):
            if not diagnose:
                raise gates.GateError("EXPO collecting policy changed a candidate, score or winner during replay")
            issues.append("expo_candidate_score_or_winner")
        if diagnose:
            results.append(dict(index=int(indices[position]), episode=int(episode), task_id=task,
                                decision_index=int(row["decision_index"]), chunk_seed=seed, m=m,
                                fields={key: replay_difference(*pair) for key, pair in pairs.items()},
                                other_mismatches=issues))
        counts[str(task)] += 1
    if diagnose:
        return results
    return p.seal_manifest(method=policy.name, producer=recording["producer"],
                           behavior_sha256=recording["behavior_sha256"], recording_sha256=recording["recording_sha256"],
                           components=policy.component_hashes(), checked_decisions=len(indices), task_counts=counts,
                           actions_and_commands_replayed=True, ratio_max_error=ratio_error, kl_max=kl_max)


class DeploymentGate:
    def __init__(self, path, keys, v1):
        with np.load(path, allow_pickle=False) as data:
            self.obs = {key: torch.from_numpy(data[key]) for key in OBS}
            self.mask = torch.arange(5) < torch.from_numpy(data["m"])[:, None]
        decisions = keys["decisions"]
        if (len(decisions) != 64 or len({(r["task"], r["reset"], r["decision"]) for r in decisions}) != 64
                or any(type(r["task"]) is not int or r["task"] not in p.TASKS
                       or r["edit_seed"] != edit_seed(r["chunk_seed"]) for r in decisions)):
            raise gates.GateError("Invalid Stage 2 gate decision keys")
        self.tasks = torch.tensor([row["task"] for row in decisions])
        if not set(self.tasks.tolist()) <= set(p.TASKS) or any(value.shape[0] != 64 for value in self.obs.values()):
            raise gates.GateError("Stage 2 Euler gate pack shape or task coverage is invalid")
        self.eta = torch.cat([edit_draw(row["edit_seed"]) for row in decisions])
        # Match the original ActionGates noise and batch shape.
        self.noise = v1.sample_noise(64, torch.Generator().manual_seed(GATE_SEED))
        self.reference = self.measure(v1)

    @torch.inference_mode()
    def measure(self, policy, *, zero=False):
        proposals, commands, actor_values, bases, winners, features = [], [], [], [], [], []
        for start in range(0, 64, 8):
            rows = slice(start, start + 8)
            obs = {name: data[rows] for name, data in self.obs.items()}
            noise = self.noise[rows]
            if isinstance(policy, EulerPolicy):
                tasks, eta = self.tasks[rows], self.eta[rows]
                proposal, action, values = policy.act(obs, noise=noise, task_ids=tasks, edit_noise=eta, record=True)
                bases.append(values["base_prefix"])
                if policy.name == "expo-ft" and not bitwise(values["features"], self.v1_features[rows]):
                    raise gates.GateError("EXPO-FT changed the frozen v1 prefix representation")
                if policy.name == "dsrl":
                    actor_values.append(values["mean_old"])
                    if zero and (torch.count_nonzero(values["mean_old"]) or torch.count_nonzero(values["log_std_old"])
                                 or not bitwise(values["z"], noise)):
                        raise gates.GateError("DSRL zero-step latent is not the unmodified unit Gaussian draw")
                else:
                    # Hold all editor inputs fixed even when the FT expert moves.
                    fixed = policy.conditioning(self.v1_features[rows], tasks)
                    actor_values.append(policy.actor.sample(fixed, self.v1_prefix[rows], eta)[2])
                    winners.append(values["winner"])
                    if zero and (values["twin_scores"].shape != (8, 2, 2)
                                 or torch.count_nonzero(values["twin_scores"]) or values["winner"].any()
                                 or not bitwise(proposal[:, :5], values["base_prefix"])):
                        raise gates.GateError("EXPO zero-step candidate scores or base tie selection changed")
            else:
                proposal, action = policy.act(obs, noise=noise)
                features.append(policy.features(obs))
            proposals.append(proposal[:, :5])
            commands.append(torch.from_numpy(action[:, :5]))
        if features:
            self.v1_features, self.v1_prefix = torch.cat(features), torch.cat(proposals)
        acted = torch.cat(proposals)[self.mask], torch.cat(commands)[self.mask]
        state = dict(actor=torch.cat(actor_values) if actor_values else None,
                     base=torch.cat(bases)[self.mask] if bases else acted[0],
                     winners=torch.cat(winners) if winners else None)
        if not finite(*acted, *(value for value in state.values() if value is not None)):
            raise gates.GateError("Nonfinite Stage 2 Euler deployment actions")
        return (*acted, state)

    def movement(self, measurement, initial):
        proposal, commands, info = measurement
        baseline, baseline_commands, _ = self.reference
        prior, _, prior_info = initial
        return dict(v1_delta=(proposal - baseline).abs().mean().item(),
                    parent_delta=(proposal - prior).abs().mean().item(),
                    changed_commands=int((commands != baseline_commands).any(dim=-1).sum()),
                    gripper_flips=int((commands[:, -1].sign() != baseline_commands[:, -1].sign()).sum()),
                    actor_delta=(info["actor"] - prior_info["actor"]).abs().mean().item(),
                    common_noise_base_delta=(info["base"] - prior_info["base"]).abs().mean().item(),
                    edit_wins=0 if info["winners"] is None else int(info["winners"].sum()),
                    base_wins=64 if info["winners"] is None else 64 - int(info["winners"].sum()))


def prepare_demo(policy, assets, output, demos):
    pack = output.parent / "demos.npz"
    pack_subset(assets / "demos", demos["demos_per_task"], demos["pack_seed"], pack,
                episode_ids=demos["demo_episode_ids"], verbose=False)
    if s.digest(pack) != demos["demo_pack_sha256"]:
        raise gates.GateError("Euler learner demo pack differs from the pinned v1 subset")
    target = output.parent / "demo-cache"
    unpack_demo_cache(pack, target, pack_manifest(pack))
    pack.unlink()
    return DemoReplay(target, policy.base, False)


def demo_batch(demo, policy, rng):
    observations, actions, _ = zip(*demo.sample(s.DEMO_BATCH, rng, execution_prefix=True, with_identity=True), strict=True)
    batch = policy.collate(observations)
    tasks, counts, indices = (batch.pop(key) for key in ("task_id", "executed_count", "demo_index"))
    return batch, torch.as_tensor(np.stack(actions), device=policy.device)[:, :5], tasks, counts, indices


def dsrl_demo_loss(policy, obs, tasks, targets, counts, eps):
    with torch.autocast(policy.device.type, enabled=False), policy.base._sde_precision():
        features, cache = policy.base.feature_cache(obs)
        mean, _ = policy.actor(features, tasks)
        return expo.prefix_mse(policy.euler(mean + eps, cache)[:, :5], targets, counts)


def dsrl_losses(policy, values, demos, eps):
    rollout_loss, metrics, log_ratio = dsrl.objective(policy.actor, values, beta=.01, clip=.2)
    obs, targets, tasks, counts, _ = demos
    supervised = dsrl_demo_loss(policy, obs, tasks, targets, counts, eps)
    return {"noise_head": .75 * rollout_loss + .25 * supervised}, {
        "noise_ppo_loss": metrics["actor_loss"], "prior_kl": metrics["kl_prior"],
        "demo_loss": supervised, "max_abs_log_ratio": log_ratio.abs().max()}


@torch.no_grad()
def next_candidates(policy, replay, indices, done, noise_rng, edit_rng):
    # Decode only nonterminal successor observations. Never cross a shard boundary.
    nonterminal = np.flatnonzero(~done.cpu().numpy())
    if not len(nonterminal):
        return None
    successors = indices[nonterminal] + 1
    obs, record = replay.batch(policy, successors)
    features, cache = policy.base.feature_cache(obs)
    base = policy.euler(training_draws(policy, noise_rng, len(successors)), cache)[:, :5]
    eta = training_draws(policy, edit_rng, len(successors), edit=True)
    return nonterminal.tolist(), policy.conditioning(features, record["task_id"]), base, eta


@torch.no_grad()
def targets_for(policy, values, next_pair, target_parameters=None):
    reward = values["reward"].float()
    next_q = torch.zeros_like(reward)
    if next_pair is not None:
        rows, features, base, eta = next_pair
        selected, _ = expo.select_action(policy.actor, policy.critics, features, base, eta)
        evaluated = (policy.target(features, selected) if target_parameters is None else
                     functional_call(policy.target, target_parameters, (features, selected)))
        next_q[rows] = expo.checked(evaluated).amin(dim=-1)
    return expo.td_target(reward, values["done"], values["m"], next_q)


def expo_losses(policy, obs, values, demos, next_pair, eps, eta, rollout_flow_seed):
    demo_obs, actions, tasks, counts, _ = demos
    features = policy.conditioning(values["features"], values["task_id"])
    target = targets_for(policy, values, next_pair)
    td_error = expo.checked(policy.critics(features, values["selected_prefix"])) - target[:, None]
    critic_loss = td_error.square().mean()
    edited, log_density, unit = policy.actor.sample(features, values["base_prefix"], eta)
    expo.checked(edited, log_density, unit)
    # Preserve the derivative through input actions without sending editor gradients into either Q.
    policy.critics.requires_grad_(False)
    try:
        editor_loss = (.01 * log_density - expo.checked(policy.critics(features, edited)).amin(dim=-1)).mean()
    finally:
        policy.critics.requires_grad_(True)
    with torch.no_grad():
        demo_features, cache = policy.base.feature_cache(demo_obs)
        demo_features = policy.conditioning(demo_features, tasks)
        demo_base = policy.euler(eps, cache)[:, :5]
    demo_mean, _ = policy.actor(demo_features, demo_base)
    demo_loss = expo.prefix_mse(demo_base + .05 * demo_mean.tanh().reshape_as(demo_base), actions, counts)
    losses = {"editor": .75 * editor_loss + .25 * demo_loss, "twin_q": critic_loss}
    if policy.name == "expo-ft":
        devices = [policy.device] if policy.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(rollout_flow_seed)
            rollout_fm = expo.expert_flow_loss(policy.base, obs, values["selected_prefix"], values["m"])
        demo_fm = expo.expert_flow_loss(policy.base, demo_obs, actions, counts)
        losses["action_expert"] = .75 * rollout_fm + .25 * demo_fm
    return losses, dict(editor_rollout_loss=editor_loss, demo_loss=demo_loss, mean_abs_td_error=td_error.abs().mean(),
                        edit_saturation=(unit.abs() >= .95).float().mean(), target_max=target.abs().max())


class CandidateAudit:
    def __init__(self, policy, replay, indices):
        self.policy, self.replay = policy, replay
        self.obs, self.values = replay.batch(policy, indices[:8])
        _, self.fixed = replay.batch(policy, indices)
        rows = [row for row, _ in replay.rows(indices)]
        seeds = [int(row["chunk_seed"]) for row in rows]
        self.eps = torch.cat([base_draw(policy, seed) for seed in seeds[:8]]).to(policy.device)
        self.eta = torch.cat([edit_draw(edit_seed(seed)) for seed in seeds]).to(policy.device)
        self.is_dsrl = policy.name == "dsrl"
        if not self.is_dsrl:
            self.features = policy.conditioning(self.fixed["features"], self.fixed["task_id"])
        with torch.no_grad():
            self.cache = policy.base.feature_cache(self.obs)[1]
            self.initial = self.gaussian()
            if self.is_dsrl:
                mean, log_std = self.initial
                kl = dsrl.gaussian_kl(self.fixed["mean_old"], self.fixed["log_std_old"], mean, log_std)
                log_ratio = dsrl.logprob(self.fixed["z"], mean, log_std) - self.fixed["logp_old"]
                error = (log_ratio.exp() - 1).abs()
                if not finite(kl, error) or error.max() > 1e-3 or kl.max() > 1e-6:
                    raise gates.GateError("DSRL worker likelihood replay exceeds the behavior tolerances")
                self.training_replay = dict(ratio_max_error=error.max().item(), kl_max=kl.max().item())
            self.initial_proposal, self.initial_commands, self.initial_base = self.probe()
            self.initial_winner = None if self.is_dsrl else self.selection()[1]["winner"]

    def gaussian(self):
        if self.is_dsrl:
            return self.policy.actor(self.fixed["features"], self.fixed["task_id"])
        return self.policy.actor(self.features, self.fixed["base_prefix"])

    def selection(self):
        return expo.select_action(self.policy.actor, self.policy.critics, self.features,
                                  self.fixed["base_prefix"], self.eta)

    def probe(self):
        policy = self.policy
        if self.is_dsrl:
            mean, _ = policy.actor(self.values["features"], self.values["task_id"])
            full = policy.euler(mean + self.eps, self.cache)
            return full[:, :5], policy.base.commands(full)[:, :5], full[:, :5]
        full = policy.euler(self.eps, self.cache)
        base = full[:, :5]
        features = policy.conditioning(self.values["features"], self.values["task_id"])
        prefix, _ = expo.select_action(policy.actor, policy.critics, features, base, self.eta[:len(base)])
        return prefix, policy.base.commands(torch.cat((prefix, full[:, 5:]), dim=1))[:, :5], base

    @torch.no_grad()
    def measure(self):
        mean, log_std = self.gaussian()
        old = (self.fixed["mean_old"], self.fixed["log_std_old"]) if self.is_dsrl else self.initial
        kl = dsrl.gaussian_kl(*old, mean, log_std)
        prefix, commands, base = self.probe()
        if not finite(kl, prefix, commands, base):
            return None
        mask = torch.arange(5, device=prefix.device) < self.values["m"][:, None]
        diagnostics = dict(kl=kl.mean().item(), kl_by_task={
            str(task): kl[self.fixed["task_id"] == task].mean().item() for task in p.TASKS},
            selected_prefix_delta=(prefix - self.initial_proposal).abs()[mask].mean().item(),
            selected_command_delta=(commands - self.initial_commands).abs()[mask].mean().item())
        if self.is_dsrl:
            log_ratio = dsrl.logprob(self.fixed["z"], mean, log_std) - self.fixed["logp_old"]
            ratio = log_ratio.exp()
            if not finite(log_ratio, ratio):
                return None
            stats = likelihood_stats(log_ratio, ratio, self.fixed["advantage"], .2)
            diagnostics.update(stats, **{f"ratio_{key}": exp(stats[f"log_ratio_{key}"]) for key in ("p05", "p50", "p95")},
                               prior_kl=(.5 * mean.square().flatten(1).sum(1)).mean().item(),
                               latent_abs_p99=(self.fixed["z"] - self.fixed["mean_old"] + mean).abs().flatten().quantile(.99).item())
        else:
            _, selected = self.selection()
            q = selected["twin_scores"]
            if not finite(q, selected["edited_prefix"]):
                return None
            diagnostics.update(winner_changes=int((selected["winner"] != self.initial_winner).sum()),
                               edit_wins=int(selected["winner"].sum()),
                               mean_score_gap=q.amin(dim=-1).diff(dim=1).abs().mean().item(),
                               twin_disagreement=q.diff(dim=-1).abs().mean().item(),
                               edit_saturation=(selected["unit_edit"].abs() >= .95).float().mean().item(),
                               base_delta=(base - self.initial_base).abs().mean().item())
        return diagnostics


def components(policy, settings):
    modules = {"noise_head": policy.actor} if policy.name == "dsrl" else {
        "editor": policy.actor, "twin_q": policy.critics}
    if policy.name == "expo-ft":
        modules["action_expert"] = policy.base.model
    return {key: [param for param in modules[key].parameters() if param.requires_grad] for key in settings}


def one_pass_batches(size, rng):
    order = rng.permutation(size)
    for first in range(0, size - s.ROLLOUT_BATCH + 1, s.ROLLOUT_BATCH):
        yield order[first:first + s.ROLLOUT_BATCH]


def candidate_update(optimizer, groups, losses, audit, *, check_candidate=lambda: True):
    optimizer.zero_grad(set_to_none=True)
    if not finite(*losses.values()):
        return {}, "nonfinite_loss"
    params = [param for group in groups.values() for param in group]
    norms, times, cuda_events = {}, {}, {}
    for name, group in groups.items():
        tick = time.perf_counter()
        if params[0].is_cuda:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
        losses[name].backward()
        norms[name] = torch.nn.utils.clip_grad_norm_(group, 1.)
        if params[0].is_cuda:
            end.record()
            cuda_events[name] = (begin, end)
        else:
            times[name] = time.perf_counter() - tick
    if any(param.grad is None for param in params) or not finite(*norms.values(), *(par.grad for par in params)):
        return {}, "nonfinite_gradient"
    # The finite checks above synchronize the gradient work before reading CUDA event pairs.
    times.update({name: begin.elapsed_time(end) / 1000 for name, (begin, end) in cuda_events.items()})

    def verify():
        try:
            return audit() if check_candidate() else None
        except expo.NonfiniteCandidate:
            return None  # optimizer_candidate rolls back before the rejection is journaled.

    diagnostics, reason = optimizer_candidate(optimizer, params, .02, verify)
    return dict(diagnostics, component_seconds=times, component_grad_norm={key: norm.item() for key, norm in norms.items()},
                component_loss={key: loss.item() for key, loss in losses.items()}), reason


def candidate_ema(ema, params, decay):
    # Stage 1 updates in place. Keep the committed shadows intact until the audit accepts.
    pending = [shadow.detach().clone() for shadow in ema]
    update_actor_ema(pending, params, decay)
    return pending


def expert_movement(initial, raw, deployed):
    def changed(model):
        current = dict(model.named_parameters())
        return sum(not bitwise(before, current[name]) for name, before in initial.items())

    counts = dict(raw_changed_expert_tensors=changed(raw), changed_expert_tensors=changed(deployed))
    if not all(counts.values()):
        raise gates.GateError("EXPO-FT requires both raw and deployed action expert movement", **counts)
    return counts


def run_updates(policy, replay, demo, config, optimizer, groups, audit, started, limit, metrics, record_event):
    seed, round_number = config["seed"], config["round"]
    draw_rng, demo_rng, demo_noise_rng, next_noise_rng, next_edit_rng, actor_edit_rng, rollout_flow_rng = (
        np.random.default_rng([seed, round_number, namespace]) for namespace in (1, 2, 11, 12, 13, 14, 15))
    torch.manual_seed(seed * 10 + round_number)
    dsrl_arm = policy.name == "dsrl"
    batches = one_pass_batches if dsrl_arm else actor_batches
    params = [param for name, group in groups.items() if name != "twin_q" for param in group]
    ema = [param.detach().clone() for param in params]
    unique, unique_demos = set(), set()
    metrics.update(attempted_steps=0, accepted_steps=0, rollout_draws=0, demo_draws=0, updates=[],
                   component_steps=dict.fromkeys(groups, 0), component_seconds=dict.fromkeys(groups, 0.))
    stop = "one_pass_exhausted"
    for step, indices in zip(range(1, s.STEPS + 1), batches(metrics["decisions"], draw_rng)):
        if time.perf_counter() >= started + limit - EXPORT_RESERVE:
            stop = "gpu_export_reserve"
            break
        tick = time.perf_counter()
        metrics["attempted_steps"] += 1
        metrics["rollout_draws"] += len(indices)
        metrics["demo_draws"] += s.DEMO_BATCH
        unique.update(indices.tolist())
        obs, values = replay.batch(policy, indices)
        demos = demo_batch(demo, policy, demo_rng)
        unique_demos.update(demos[-1].tolist())
        eps = training_draws(policy, demo_noise_rng, s.DEMO_BATCH)
        if dsrl_arm:
            losses, diagnostics = dsrl_losses(policy, values, demos, eps)
            next_pair = None
        else:
            with torch.autocast(policy.device.type, enabled=False), policy.base._sde_precision():
                next_pair = next_candidates(policy, replay, indices, values["done"], next_noise_rng, next_edit_rng)
                eta = training_draws(policy, actor_edit_rng, len(indices), edit=True)
                try:
                    losses, diagnostics = expo_losses(policy, obs, values, demos, next_pair, eps, eta,
                                                      int(rollout_flow_rng.integers(0, 2**63)))
                except expo.NonfiniteCandidate:
                    # Preserve the failed attempt in the same journal as a post-step rejection.
                    losses, diagnostics = None, {}
        if losses is None:
            update, reason = {}, "nonfinite_expo_candidate"
        elif not finite(*diagnostics.values()):
            update, reason = {}, "nonfinite_loss"
        else:
            pending = {}

            @torch.no_grad()
            def check_candidate():
                pending["ema"] = candidate_ema(ema, params, config["ema"])
                if dsrl_arm:
                    return finite(*pending["ema"])
                pairs = zip(policy.target.named_parameters(), policy.critics.parameters(), strict=True)
                targets = {name: target * .995 + critic * .005 for (name, target), critic in pairs}
                pending["targets"] = targets
                return finite(*pending["ema"], *targets.values(), targets_for(policy, values, next_pair, targets))

            update, reason = candidate_update(optimizer, groups, losses, audit.measure, check_candidate=check_candidate)
        accepted = reason is None
        if accepted:
            with torch.no_grad():
                ema = pending["ema"]
                if not dsrl_arm:
                    for name, target in policy.target.named_parameters():
                        target.copy_(pending["targets"][name])
            metrics["accepted_steps"] += 1
            for name in groups:
                metrics["component_steps"][name] += 1
            if update["kl"] >= .01:
                reason = "kl_target_reached"
        elapsed = time.perf_counter() - tick
        event = dict(step=step, accepted=accepted, accepted_steps=metrics["accepted_steps"], stop_reason=reason,
                     elapsed_gpu_seconds=time.perf_counter() - started, transaction_seconds=elapsed,
                     minibatch={name: value.item() for name, value in diagnostics.items() if finite(value)}, **update)
        if record_event is not None:
            record_event(event)
        metrics["updates"].append(event)
        print(json.dumps(event, allow_nan=False), flush=True)
        if reason is not None:
            stop = reason
            break
        if step == s.STEPS:
            stop = "complete"
            break
    metrics.update(component_seconds=gates.component_totals(metrics["updates"], groups),
                   stop_reason=stop, unique_decisions=len(unique), unique_demo_frames=len(unique_demos),
                   effective_passes=metrics["rollout_draws"] / metrics["decisions"])
    gates.exact_budget(dict(metrics, gpu_seconds=time.perf_counter() - started))
    return params, ema


def verify_base(v1, base, method):
    if (v1.model_config != base.model_config or not identical(v1.adapter.norm, base.adapter.norm)
            or not identical(v1.adapter.tok, base.adapter.tok)):
        raise gates.GateError("Stage 2 Euler artifact changed the v1 config, normalization or tokenizer")
    names = {name for name, param in base.model.named_parameters() if param.requires_grad}
    if method != "expo-ft":
        names = set()
    native, current = v1.model.state_dict(), base.model.state_dict()
    if native.keys() != current.keys() or any(not bitwise(native[name], current[name]) for name in native.keys() - names):
        raise gates.GateError("Stage 2 Euler artifact changed frozen v1 tensors")
    return names


def prepare_euler_replay(inputs, assets, *, record_phase=None):
    config, recording = inputs["config"], inputs["recording"]
    method, number = config["method"], config["round"]
    paths = {name: assets / name for name in ("v1.pt", "actor.pt", "gate.npz", "gate-keys.json")}
    expected = (p.V1_SHA256, inputs["actor_sha256"], inputs["gate_pack_sha256"], inputs["gate_keys_sha256"])
    if tuple(s.digest(path) for path in paths.values()) != expected:
        raise gates.GateError("Stage 2 Euler worker checkpoint or gate digest mismatch")
    v1 = TinyVLA.load(paths["v1.pt"])
    gate = DeploymentGate(paths["gate.npz"], s.read_sealed(paths["gate-keys.json"]), v1)
    if number == 2:
        initial = load_policy(f"stage2-euler:{paths['actor.pt']}", "cpu")
        if initial.name != method or initial.checkpoint_sha256 != inputs["behavior_sha256"]:
            raise gates.GateError("Stage 2 Euler worker loaded the wrong parent deployment")
    else:
        with torch.no_grad():
            feature_dim = v1.features({key: value[:1] for key, value in gate.obs.items()}).shape[-1]
        initial = EulerPolicy(TinyVLA.load(paths["actor.pt"]), method, feature_dim, seed=config["seed"])
    verify_base(v1, initial.base, method)
    if number < 2 and weights_hash(v1.model) != weights_hash(initial.base.model):
        raise gates.GateError("Stage 2 Euler zero step must start from every v1 tensor")
    if record_phase:
        record_phase("shard_verification")
    files = {path.name: path for path in (assets / "rollouts").glob("*.npz")}
    if files.keys() != recording["shards"].keys() or any(
            s.digest(path) != recording["shards"][name] for name, path in files.items()):
        raise gates.GateError("Euler learner shards disagree with the admitted recording")
    replay = EulerReplay(assets / "rollouts", recording)
    if len(replay.shards) != s.EPISODES or replay.ends[-1] != recording["decisions"]:
        raise gates.GateError("Euler learner replay disagrees with the 800 admitted episodes")
    return v1, gate, initial, replay


def euler_audit_indices(replay, config):
    labels = np.repeat(replay.tasks, np.diff(replay.ends, prepend=0))
    return stratified_indices(labels, [config["seed"], config["round"], 21])


def train_euler_round(inputs, assets, output, started, limit, metrics, *, record_event, record_phase=None):
    config, recording, demos = (inputs[key] for key in ("config", "recording", "demos"))
    method, number = config["method"], config["round"]
    v1, gate, initial, replay = prepare_euler_replay(inputs, assets, record_phase=record_phase)
    metrics.update(replay.metrics, decisions=replay.ends[-1])
    if method == "dsrl" and (metrics["mixed_groups"] < 50 or metrics["mixed_tasks"] < 6):
        raise gates.GateError("DSRL requires 50 mixed groups across at least six tasks")
    if method == "dsrl" and number and metrics["decisions"] < s.STEPS * s.ROLLOUT_BATCH:
        raise gates.GateError("DSRL needs 9,600 distinct decisions in its one shuffled pass")
    indices = euler_audit_indices(replay, config)
    if record_phase:
        record_phase("singleton_replay")
    metrics.update(audit_decision_indices_sha256=array_hash(indices),
                   replay=replay_compatibility(initial, replay, recording, indices),
                   **{key: demos[key] for key in ("demo_episode_ids", "demo_pack_sha256", "demo_cache_admission")})
    gates.euler_replay_gate(metrics["replay"], inputs)
    if record_phase:
        record_phase("export_reload_gate")
    device = "cuda"
    init_path = output.parent / "initialized.pt"
    initial.save(init_path, dict(stage2=config, step=0))
    policy = load_policy(f"stage2-euler:{init_path}", device)
    if record_phase:
        record_phase("demos")
    demo = prepare_demo(policy, assets, output, demos)
    if record_phase:
        record_phase("export_reload_gate")
    groups = components(policy, config["components"])
    optimizer = torch.optim.Adam([dict(params=params, lr=config["components"][name])
                                  for name, params in groups.items()])
    # Exercise the production loader after initializing the replay, modules, targets and optimizer.
    policy.save(init_path, dict(stage2=config, step=0))
    reloaded = load_policy(f"stage2-euler:{init_path}", "cpu")
    initial_measurement = gate.measure(reloaded, zero=number < 2)
    reference = gate.reference if number < 2 else gate.measure(initial)
    hashes = initial.component_hashes()
    metrics["initialization"] = dict(method=method, reference_weights_sha256=hashes["base"],
                                     initialized_weights_sha256=weights_hash(reloaded.base.model),
                                     actions_bit_identical=all(bitwise(x, y) for x, y in zip(
                                         initial_measurement[:2], reference[:2], strict=True)),
                                     reference_components=hashes, initialized_components=reloaded.component_hashes(),
                                     gate_keys_sha256=inputs["gate_keys_sha256"])
    gates.check_initialization(metrics["initialization"], method)
    if not number:
        metrics.update(attempted_steps=0, accepted_steps=0, movement=dict(
            decisions=64, raw_mean_abs_action_delta_vs_v1=0., ema_mean_abs_action_delta_vs_v1=0.,
            zero_update_bit_identical=True, initial_weights_sha256=hashes["base"],
            deployed_weights_sha256=hashes["base"]), deployment_components=hashes)
        init_path.replace(output)
        return
    initial_expert = {name: value.detach().clone() for name, value in initial.base.model.named_parameters()
                      if value.requires_grad} if method == "expo-ft" else {}
    with torch.autocast(policy.device.type, enabled=False), policy.base._sde_precision():
        audit = CandidateAudit(policy, replay, indices)
        if method == "dsrl":
            metrics["training_likelihood_replay"] = audit.training_replay
        params, ema = run_updates(policy, replay, demo, config, optimizer, groups, audit, started, limit, metrics, record_event)
        raw_audit = audit.measure()
        if raw_audit is None:
            raise gates.GateError("Nonfinite raw Euler policy")
        raw_path = output.parent / "raw.pt"
        policy.save(raw_path, dict(stage2=config, step=s.STEPS))
        with torch.no_grad():
            for param, value in zip(params, ema, strict=True):
                param.copy_(value)
        ema_audit = audit.measure()
        if ema_audit is None:
            raise gates.GateError("Nonfinite Euler EMA policy")
    raw = load_policy(f"stage2-euler:{raw_path}", "cpu")
    policy.save(output, dict(stage2=config, step=s.STEPS))
    deployed = load_policy(f"stage2-euler:{output}", "cpu")
    if policy.component_hashes() != deployed.component_hashes():
        raise gates.GateError("Stage 2 Euler export changed the deployed tensors")
    verify_base(v1, deployed.base, method)
    verify_base(v1, raw.base, method)
    counts = expert_movement(initial_expert, raw.base.model, deployed.base.model) if method == "expo-ft" else {}
    raw_motion = gate.movement(gate.measure(raw), initial_measurement)
    ema_motion = gate.movement(gate.measure(deployed), initial_measurement)
    metrics.update(deployment_components=deployed.component_hashes(), round_local_raw_audit=raw_audit,
                   round_local_ema_audit=ema_audit,
                   movement=dict(decisions=64, raw_mean_abs_action_delta_vs_v1=raw_motion["v1_delta"],
                                 ema_mean_abs_action_delta_vs_v1=ema_motion["v1_delta"],
                                 raw=raw_motion, ema=ema_motion, finite_commands=True, **counts,
                                 frozen_base_tensors_identical=True))
    if not all(isfinite(value) for movement in (raw_motion, ema_motion) for value in movement.values()):
        raise gates.GateError("Nonfinite Euler movement metric")
    gates.movement(metrics["movement"])
