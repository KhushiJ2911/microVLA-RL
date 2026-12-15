"""Policy adapters. Stored observations are CPU arrays; targets are in policy action units."""
from collections import deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict
from hashlib import file_digest, sha256
from inspect import signature
import math
from pathlib import Path
import os
import tempfile

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import default_collate

from core.common import add_microvla_to_path

add_microvla_to_path()

FLOW_SDE = dict(sigma_scale=0.3, times=tuple(i / 10 for i in range(1, 10)))
SDE_FIELDS = ("x", "y", "mu_old", "s2", "logp_old", "t_index")
RECAP_SPECS = ("recap:", "recap-bad:")
TINY_SPECS = ("tiny:", *RECAP_SPECS, "recap-legacy:", "stage2-euler:")

_feature_counts = ContextVar("feature_counts", default=None)


@contextmanager
def count_feature_rows(metrics):
    """Count extractions across all CPU and CUDA policy reloads within one timed fit."""
    counts = metrics["fit_feature_rows"] = dict(cpu=0, cuda=0)
    token = _feature_counts.set(counts)
    try:
        yield
    finally:
        _feature_counts.reset(token)


def tiny_spec_parts(spec):
    kind, _, path = spec.partition(":")
    beta = None
    if kind in ("recap", "recap-bad"):
        path, sep, value = path.rpartition("@beta=") if "@beta=" in path else (path, "", "")
        beta = float(value) if sep else 1.
        if not math.isfinite(beta):
            raise ValueError("RECAP beta must be finite")
        if kind == "recap-bad" and beta != 1.:
            raise ValueError("The RECAP bad-label practice arm requires beta=1")
    if not path:
        raise ValueError(f"Expected a checkpoint path in {spec}")
    return kind, Path(path).expanduser(), beta


def tiny_policy_spec(kind, path, beta=None):
    return f"{kind}:{path}" + (f"@beta={beta}" if beta is not None else "")


def sde_indices(sigma_scale, times, steps=10):
    if not math.isfinite(sigma_scale) or sigma_scale <= 0 or not times:
        raise ValueError("Use positive sigma_scale and distinct interior Euler times")
    indices = [round((1 - t) * steps) if math.isfinite(t) else -1 for t in times]
    if (len(set(indices)) != len(indices)
            or any(not 0 < i < steps or not math.isclose(t, 1 - i / steps)
                   for i, t in zip(indices, times, strict=True))):
        raise ValueError("Use positive sigma_scale and distinct interior Euler times")
    return indices


def add_sde_args(parser):
    parser.add_argument("--sde-sigma-scale", "--sigma-scale", type=float, default=FLOW_SDE["sigma_scale"])
    parser.add_argument("--sde-times", "--times", type=float, nargs="+", default=list(FLOW_SDE["times"]))


def sde_settings(args):
    settings = dict(sigma_scale=args.sde_sigma_scale, times=args.sde_times)
    sde_indices(**settings)
    return settings


def flow_sde_variance(t_index, sigma_scale, steps):
    t = (steps - t_index).float() / steps
    return sigma_scale ** 2 / steps * t / (1 - t)


def flow_sde_mean(x, v, t, s2, steps):
    # πRL §4.2 uses a Gaussian transition. Our clock runs from noise at 1 to action at 0.
    t = t[:, None, None]
    drift = s2[:, None, None] * steps / (2 * t) * (x + (1 - t) * v)
    return x - (v + drift) / steps


def gaussian_logprob(y, mu, s2):
    squared_error = (y - mu).square().flatten(1).sum(1)
    return -0.5 * (squared_error / s2 + y[0].numel() * (s2.log() + math.log(2 * math.pi)))


def torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            torch.save(value, f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def read_tiny(path):
    with Path(path).expanduser().resolve().open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
        f.seek(0)
        ckpt = torch.load(f, map_location="cpu", weights_only=True)
    if ckpt.get("phase") != "train":
        raise ValueError("Tiny checkpoint must have completed action training")
    return ckpt, digest


def checkpoint_digest(path):
    with Path(path).expanduser().open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def dsrl_paths(spec):
    base, sep, noise = spec.removeprefix("dsrl:tiny:").rpartition("@")
    if not spec.startswith("dsrl:tiny:") or not sep or not base or not noise:
        raise ValueError("Expected dsrl:tiny:BASE@NOISE_POLICY")
    return Path(base).expanduser(), Path(noise).expanduser()


def dsrl_digest(base_sha256, noise_sha256):
    return sha256(f"{base_sha256}:{noise_sha256}".encode()).hexdigest()


def canonical_batch(raw, task_text):
    """Use the same LeRobot conversion as bench.eval_libero's rollout."""
    from lerobot.envs.utils import prepare_canonical_observation, preprocess_observation

    if "pixels" in raw:
        obs = preprocess_observation(raw)
    else:
        if raw["observation.state"].ndim == 1:
            raw = {k: v[None] for k, v in raw.items()}
        obs = prepare_canonical_observation(raw)
    return {**obs, "task": [task_text]}


def libero_processors(config):
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors

    return make_env_pre_post_processors(LiberoEnvConfig(), config)


class Policy(nn.Module):
    """observe -> collate -> act. loss receives normalized full chunks in batch["actions"]."""

    name = "policy"
    horizon: int
    n_exec = 5
    checkpoint_sha256 = None
    meta = None

    # Preserve per-step history for adapters that implement advance().
    @property
    def needs_step_observations(self):
        return type(self).advance is not Policy.advance

    def observe(self, raw_env_obs, task_text):
        raise NotImplementedError

    def collate(self, observations):
        return default_collate(observations)

    def reset(self):
        pass

    def advance(self, raw_env_obs, task_text):
        """Optional history update for observations inside an executed chunk."""

    def act(self, batch, noise=None, generator=None):
        raise NotImplementedError

    def features(self, batch):
        """Return detached observation features with shape [B, D]."""
        raise NotImplementedError

    def loss(self, batch_with_actions, reduction="none"):
        raise NotImplementedError

    def trainable(self, mode):
        if mode != "none":
            raise ValueError(f"{self.name} does not implement freeze={mode}")
        return [{"params": [p for p in self.parameters() if p.requires_grad]}]

    def save(self, path, meta):
        raise NotImplementedError

    @classmethod
    def load(cls, path, device="cpu"):
        raise NotImplementedError


class TinyVLA(Policy):
    name = "tiny"
    flow_steps = 10

    def __init__(self, ckpt, device="cpu", *, use_ema=True):
        super().__init__()
        from train import TinyPolicy

        self.device = torch.device(device)
        self.adapter = TinyPolicy(ckpt if use_ema else {**ckpt, "ema": None}, device=self.device)
        self._inference_amp = False
        if self.device.type == "cuda":
            # T4 predates native BF16. Use FP32 inference on those GPUs.
            with torch.cuda.device(self.device):
                self._inference_amp = torch.cuda.is_bf16_supported(including_emulation=False)
        self.model_config = self.adapter.model.config
        self.horizon = self.model_config.horizon
        self.n_exec = min(self.n_exec, self.horizon)
        self.checkpoint_n_action_steps = self.adapter.config.n_action_steps
        self.env_pre, self.env_post = libero_processors(self.adapter.config)
        self.meta = ckpt.get("meta", {})
        self.eval()

    @property
    def model(self):
        return self.adapter.model

    @classmethod
    def load(cls, path, device="cpu", *, use_ema=True, **model_kwargs):
        ckpt, digest = read_tiny(path)
        policy = cls(ckpt, device, use_ema=use_ema, **model_kwargs)
        policy.checkpoint_sha256 = digest
        policy.meta = {**{k: ckpt[k] for k in ("settings", "demo_episode_ids", "train_episode_ids",
                                                "cache_fingerprint") if k in ckpt}, **policy.meta}
        return policy

    def observe(self, raw_env_obs, task_text):
        batch = self.env_pre(canonical_batch(raw_env_obs, task_text))
        images, state, tokens = self.adapter.prepare(batch)
        return {k: v[0].cpu().numpy() for k, v in zip(("images", "state", "tokens"), (images, state, tokens))}

    def collate(self, observations):
        return {k: v.to(self.device) for k, v in super().collate(observations).items()}

    def sample_noise(self, batch_size, generator):
        return torch.randn(batch_size, self.horizon, self.model_config.action_dim,
                           generator=generator, device=generator.device if generator else "cpu")

    @torch.inference_mode()
    def act(self, batch, noise=None, generator=None, *, sde=None, record_features=False):
        from train import autocast

        if sde is not None:
            with torch.autocast(self.device.type, enabled=False), self._sde_precision():
                proposal, record = self._sample_sde(batch, noise, generator, **sde)
            actions = self.env_post({"action": self.adapter.postprocess(proposal)})["action"]
            return proposal, actions.cpu().numpy(), record
        if noise is None:
            noise = self.sample_noise(len(batch["state"]), generator)
        if record_features:
            with torch.autocast(self.device.type, enabled=False), self._sde_precision():
                features, cache = self.feature_cache(batch)
                proposal = self.euler_from_cache(noise, cache)
                return proposal, self.commands(proposal).cpu().numpy(), dict(features=features)
        inputs = batch["images"], batch["state"], batch["tokens"]
        with autocast(self.device) if self._inference_amp else torch.autocast(self.device.type, enabled=False):
            proposal = self.adapter.predict_action_chunk({"tiny_inputs": inputs}, noise=noise.to(self.device),
                                                         num_steps=self.flow_steps)
        actions = self.env_post({"action": self.adapter.postprocess(proposal)})["action"]
        return proposal, actions.cpu().numpy()

    def _sde_precision(self):
        # Keep CPU collection and GPU likelihood replay in the same precision.
        return torch.backends.cudnn.flags(allow_tf32=False) if self.device.type == "cuda" else nullcontext()

    def _sample_sde(self, batch, noise, generator, sigma_scale=FLOW_SDE["sigma_scale"], times=FLOW_SDE["times"]):
        steps = self.flow_steps
        indices = sde_indices(sigma_scale, times, steps)
        count = len(batch["state"])
        generators = generator if isinstance(generator, (list, tuple)) else [generator] * count
        if len(generators) != count:
            raise ValueError("Provide one generator per chunk")
        if noise is None:
            noise = torch.cat([self.sample_noise(1, g).to(self.device) for g in generators])
        x = noise.to(device=self.device, dtype=torch.float32)
        t_index = torch.tensor([
            indices[torch.randint(len(indices), (), generator=g, device=g.device if g else "cpu").item()]
            for g in generators
        ], device=self.device)
        eps = torch.cat([self.sample_noise(1, g).to(device=self.device, dtype=x.dtype) for g in generators])
        s2 = flow_sde_variance(t_index, sigma_scale, steps)
        prefix = self.model.prefix_cache(batch["images"], batch["state"], batch["tokens"])
        return self._denoise_sde(x, eps, t_index, s2, prefix)

    def _denoise_sde(self, x, eps, t_index, s2, prefix):
        steps = self.flow_steps
        t = (steps - t_index).float() / steps
        cache, valid = prefix
        recorded_x = recorded_y = mu_old = torch.zeros_like(x)
        for step in range(steps):
            clock = torch.full_like(t, 1 - step / steps)
            # Use the same FP32 time in sampling and replay at the selected step.
            selected = t_index == step
            v = self.model.cached_velocity(x, torch.where(selected, t, clock), cache, valid).float()
            mask = selected[:, None, None]
            mu = flow_sde_mean(x, v, t, s2, steps)
            y = mu + s2.sqrt()[:, None, None] * eps
            recorded_x = torch.where(mask, x, recorded_x)
            recorded_y = torch.where(mask, y, recorded_y)
            mu_old = torch.where(mask, mu, mu_old)
            x = torch.where(mask, y, x - v / steps)
        return x, dict(x=recorded_x, y=recorded_y, mu_old=mu_old, s2=s2,
                       logp_old=gaussian_logprob(recorded_y, mu_old, s2), t_index=t_index)

    def logprob(self, batch, record, *, prefix=None):
        """Replay the sampled latent step and sum its log-density over the whole chunk."""
        values = [record[k].float() for k in ("x", "y", "mu_old", "s2")]
        x, y, mu_old, s2 = (v.clone() if v.is_inference() else v for v in values)
        t = (self.flow_steps - record["t_index"]).float() / self.flow_steps
        with torch.autocast(self.device.type, enabled=False), self._sde_precision():
            if prefix is None:
                prefix = self.model.prefix_cache(batch["images"], batch["state"], batch["tokens"])
            v = self.model.cached_velocity(x, t, *prefix).float()
            mu = flow_sde_mean(x, v, t, s2, self.flow_steps)
            kl = (mu_old - mu).square().flatten(1).sum(1) / (2 * s2)
            return gaussian_logprob(y, mu, s2), kl

    def action_prefix(self, proposal):
        from train import unnormalize

        return unnormalize(proposal[:, :5].float(), self.adapter.norm["action"])

    @torch.no_grad()
    def features(self, batch):
        """Mean-pool final prefix states for image, instruction and state tokens, excluding padding."""
        return self.feature_cache(batch)[0]

    @torch.no_grad()
    def feature_cache(self, batch):
        if (counts := _feature_counts.get()) is not None:
            counts[self.device.type] += len(batch["state"])
        inputs = batch["images"], batch["state"], batch["tokens"]
        if not self.model.layers:
            hidden, valid = self.model.embed_prefix(*inputs)
            cache = self.model.prefix_cache(*inputs)
        else:
            # microVLA's prefix pass returns KV caches; capture the final hidden states from that pass.
            hidden = None

            def capture(_layer, _inputs, output):
                nonlocal hidden
                hidden = output[0]

            with self.model.layers[-1].register_forward_hook(capture):
                cache = self.model.prefix_cache(*inputs)
                _, valid = cache
        pooled = hidden.float().masked_fill(~valid[..., None], 0).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        return pooled, cache

    def euler_from_cache(self, noise, cache):
        """Euler decode with a detached observation cache and a differentiable input latent."""
        x = noise.to(self.device)
        for step in range(self.flow_steps):
            clock = x.new_full((len(x),), 1 - step / self.flow_steps)
            x = x - self.model.cached_velocity(x, clock, *cache) / self.flow_steps
        return x

    def commands(self, proposal):
        return self.env_post({"action": self.adapter.postprocess(proposal)})["action"]

    def loss(self, batch_with_actions, reduction="none"):
        batch = batch_with_actions
        inputs = batch["images"], batch["state"], batch["tokens"]
        actions = batch["actions"].float().to(self.device)
        executed = batch.get("executed_count")
        if reduction == "mean" and executed is None:
            return self.model.loss(*inputs, actions)
        if reduction not in ("none", "mean"):
            raise ValueError(f"Unknown reduction: {reduction}")
        # MicroVLA.loss reduces over the batch; keep the same noise/time and MSE per example.
        noise = torch.randn_like(actions)
        t = torch.rand(len(actions), device=actions.device).pow(2 / 3) * 0.999 + 0.001
        noisy = t[:, None, None] * noise + (1 - t[:, None, None]) * actions
        if executed is not None:
            mask = torch.arange(actions.shape[1], device=actions.device) < executed[:, None]
            # Unexecuted proposals supply neither supervision nor context for the denoiser.
            noisy = torch.where(mask[..., None], noisy, noise)
        velocity = self.model(*inputs, noisy, t)
        error = (velocity.float() - (noise - actions)).square()
        if executed is not None:
            loss = error.mean(dim=2).masked_fill(~mask, 0).sum(dim=1) / executed
        else:
            loss = error.mean(dim=(1, 2))
        return loss.mean() if reduction == "mean" else loss

    def trainable(self, mode):
        if mode not in ("none", "vision", "vision+prefix"):
            raise ValueError(f"Unknown freeze mode: {mode}")
        for name, p in self.model.named_parameters():
            vision = name.startswith(("vision.", "camera_embedding"))
            prefix = name.startswith("tokens.") or ".prefix." in name
            p.requires_grad_(not ((mode != "none" and vision) or (mode == "vision+prefix" and prefix)))
        return super().trainable("none")

    def save(self, path, meta):
        # Keep the same checkpoint schema and EMA precedence as microVLA's evaluator.
        ckpt = dict(phase="train", config=asdict(self.model_config), model=self.model.state_dict(),
                    norm=self.adapter.norm, tokenizer=self.adapter.tok, meta={**self.meta, **meta})
        for key in ("step", "opt", "ema", "numpy_rng", "torch_rng", "cuda_rng", "settings", "cache_fingerprint", "awr"):
            if key in ckpt["meta"]:
                ckpt[key] = ckpt["meta"].pop(key)
        torch_save(path, ckpt)


class LeRobotPolicy(Policy):
    """Native LeRobot checkpoints with their policy and LIBERO processor pipelines."""

    def __init__(self, model, pre, post, device, *, nf4=False):
        super().__init__()
        self.model, self.pre, self.post = model, pre, post
        self.device, self.nf4 = torch.device(device), nf4
        cfg = model.config
        self.name = f"lerobot/{cfg.type}" + ("#nf4" if nf4 else "")
        n_action_steps = getattr(cfg, "n_action_steps", None)
        self.horizon = getattr(cfg, "chunk_size", getattr(cfg, "horizon", n_action_steps or 1))
        if cfg.type == "diffusion":
            # Its public predict_action_chunk returns the actionable slice of the diffusion window.
            self.horizon = n_action_steps
        self.checkpoint_n_action_steps = n_action_steps or self.horizon
        self.n_exec = min(self.n_exec, self.horizon, self.checkpoint_n_action_steps)
        self.history = deque(maxlen=getattr(cfg, "n_obs_steps", 1))
        self.env_pre, self.env_post = libero_processors(cfg)
        self.eval()

    @classmethod
    def load(cls, path, device="cpu", *, revision=None, nf4=False):
        from huggingface_hub import hf_hub_download
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        local = Path(path).expanduser()
        if nf4:
            offline = os.environ.get("HF_HUB_OFFLINE")
            import infer
            if offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = offline

            gpu = torch.device(device)
            if (path, revision or infer.REVISION) != (infer.POLICY, infer.REVISION) \
                    or gpu.type != "cuda" or gpu.index not in (None, 0):
                raise ValueError(f"#nf4 supports {infer.POLICY}@{infer.REVISION} on cuda:0 via Mujuco's loader")
            model, pre, post, _ = infer.load_policy("nf4", trim=True)
            local = infer.checkpoint()
        else:
            if not local.is_dir():
                config_path = Path(hf_hub_download(path, "config.json", revision=revision))
                revision = config_path.parent.name  # Resolve moving refs to one snapshot.
            source = local if local.is_dir() else path
            cfg = PreTrainedConfig.from_pretrained(source, revision=revision)
            cfg.device = str(device)
            model = get_policy_class(cfg.type).from_pretrained(source, config=cfg, revision=revision)
            pre, post = make_pre_post_processors(cfg, pretrained_path=source, pretrained_revision=revision,
                                                preprocessor_overrides={"device_processor": {"device": str(device)}})
        weight = local / "model.safetensors" if local.is_dir() else Path(
            hf_hub_download(path, "model.safetensors", revision=revision))
        policy = cls(model, pre, post, device, nf4=nf4)
        with weight.open("rb") as f:
            policy.checkpoint_sha256 = file_digest(f, "sha256").hexdigest()
        if local.is_dir() and (local / "posttrain.pt").exists():
            policy.meta = torch.load(local / "posttrain.pt", map_location="cpu", weights_only=True)
        return policy

    def reset(self):
        self.history.clear()
        for part in (self.model, self.pre, self.post, self.env_pre, self.env_post):
            part.reset()

    def _frame(self, raw_env_obs, task_text):
        obs = canonical_batch(raw_env_obs, task_text)
        frame = {}
        for key, val in obs.items():
            if not isinstance(val, torch.Tensor):
                continue
            value = val[0].cpu()
            if key.startswith("observation.images."):
                cfg = self.model.config
                feature = cfg.image_features.get(key)
                size = feature.shape[-2:] if feature else value.shape[-2:]
                if cfg.type == "pi05":
                    size = cfg.image_resolution
                if cfg.type == "pi05" and value.shape[-2:] != tuple(size):
                    from lerobot.policies.common.vla_utils import resize_with_pad_torch

                    value = resize_with_pad_torch(value, *size)[0]
                value = value.mul(255).round().clamp(0, 255).byte()
                if value.shape[-2:] != tuple(size):
                    image = Image.fromarray(value.permute(1, 2, 0).numpy())
                    resized = image.resize(tuple(reversed(size)), Image.Resampling.BILINEAR)
                    value = torch.from_numpy(np.array(resized)).permute(2, 0, 1)
            frame[key] = value.numpy()
        return frame

    def advance(self, raw_env_obs, task_text):
        if self.history.maxlen > 1:
            self.history.append(self._frame(raw_env_obs, task_text))

    @property
    def needs_step_observations(self):
        return self.history.maxlen > 1

    def observe(self, raw_env_obs, task_text):
        frame = self._frame(raw_env_obs, task_text)
        if self.history.maxlen > 1:
            self.history.append(frame)
            while len(self.history) < self.history.maxlen:
                self.history.appendleft(frame)
            frame = {k: np.stack([f[k] for f in self.history]) for k in frame}
        return {**frame, "task": task_text}

    def _prepare(self, batch):
        obs = {k: v.float().div(255) if k.startswith("observation.images.") else v
               for k, v in batch.items() if k != "actions"}
        obs = self.pre(self.env_pre(obs))
        if self.model.config.type == "diffusion":
            for key in ("observation.state", "observation.environment_state"):
                if key in obs and obs[key].ndim == 2:
                    obs[key] = obs[key].unsqueeze(1)
        return obs

    @torch.inference_mode()
    def act(self, batch, noise=None, generator=None):
        from lerobot.processor import policy_output_to_transition, transition_to_policy_action
        from train import autocast

        cfg = self.model.config
        kwargs = {}
        if "noise" in signature(self.model.predict_action_chunk).parameters:
            if noise is None and generator is not None:
                shape = (len(batch["task"]), getattr(cfg, "chunk_size", getattr(cfg, "horizon", self.horizon)),
                         getattr(cfg, "max_action_dim", cfg.action_feature.shape[0]))
                noise = torch.randn(shape, generator=generator, device=generator.device)
            if noise is not None:
                kwargs["noise"] = noise.to(self.device)
        elif noise is not None:
            raise ValueError(f"{self.name} does not accept explicit noise")

        # Also seed any internal stochastic steps, e.g. a DDPM scheduler.
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices, enabled=generator is not None):
            if generator is not None:
                torch.random.default_generator.manual_seed(generator.initial_seed())
                if devices:
                    with torch.cuda.device(self.device):
                        torch.cuda.manual_seed(generator.initial_seed())
            with autocast(self.device) if cfg.type == "pi05" else torch.no_grad():
                output = self.model.predict_action_chunk(self._prepare(batch), **kwargs)
        proposal = transition_to_policy_action(policy_output_to_transition(output))
        commands = list(proposal.unbind(1))
        if cfg.type == "act" and cfg.temporal_ensemble_coeff is not None:
            commands[0] = self.model.temporal_ensembler.update(proposal)
        actions = [self.env_post({"action": self.post(action)})["action"] for action in commands]
        return proposal, torch.stack(actions, dim=1).float().cpu().numpy()

    def features(self, batch):
        raise NotImplementedError("LeRobotPolicy does not expose observation features for AWR yet")

    def loss(self, batch_with_actions, reduction="none"):
        if reduction not in ("mean", "none"):
            raise ValueError(f"Unknown reduction: {reduction}")
        batch = self._prepare(batch_with_actions)
        actions = batch_with_actions["actions"].float().to(self.device)
        cfg = self.model.config
        if cfg.type == "diffusion":
            if actions.shape[1] != cfg.horizon:
                raise ValueError("LeRobot diffusion training requires full windows; its rollout returns a slice")
        batch["action"] = actions
        batch["action_is_pad"] = torch.zeros(actions.shape[:2], device=self.device, dtype=torch.bool)
        kwargs = {"reduction": reduction} if "reduction" in signature(self.model.forward).parameters else {}
        result = self.model.forward(batch, **kwargs)
        return result[0] if isinstance(result, tuple) else result

    def trainable(self, mode):
        if self.nf4:
            raise ValueError("Mujuco's nf4 loader is inference-only")
        return super().trainable(mode)

    def save(self, path, meta):
        if self.nf4:
            raise ValueError("Mujuco's nf4 loader is inference-only")
        self.model.save_pretrained(path)
        self.pre.save_pretrained(path, config_filename="policy_preprocessor.json")
        self.post.save_pretrained(path, config_filename="policy_postprocessor.json")
        torch_save(Path(path) / "posttrain.pt", meta)


class DSRLPolicy(Policy):
    """Compose a CPU noise policy with an inference-only TinyVLA."""

    name = "dsrl"

    def __init__(self, base, noise, digest):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.noise = noise.eval()
        self.checkpoint_sha256 = digest
        self.device, self.horizon, self.n_exec = base.device, base.horizon, base.n_exec
        self.flow_steps = base.flow_steps
        self.checkpoint_n_action_steps = base.checkpoint_n_action_steps
        if noise.shape != (base.horizon, base.model_config.action_dim) or (
                noise.config["feature_dim"] != base.model_config.width):
            raise ValueError("DSRL noise policy dimensions do not match TinyVLA")

    @classmethod
    def from_paths(cls, base_path, noise_path, device, base_sha256=None):
        from methods.dsrl import NoisePolicy

        base = TinyVLA.load(base_path, device)
        base_digest = base_sha256 or base.checkpoint_sha256
        with noise_path.open("rb") as f:
            noise_digest = file_digest(f, "sha256").hexdigest()
            f.seek(0)
            checkpoint = torch.load(f, map_location="cpu", weights_only=True)
        if checkpoint["base_sha256"] != base_digest:
            raise ValueError("DSRL noise policy was initialized for a different TinyVLA checkpoint")
        return cls(base, NoisePolicy.from_checkpoint(checkpoint), dsrl_digest(base_digest, noise_digest))

    def observe(self, raw_env_obs, task_text):
        return self.base.observe(raw_env_obs, task_text)

    def collate(self, observations):
        return self.base.collate(observations)

    def sample_noise(self, batch_size, generator):
        return self.base.sample_noise(batch_size, generator)

    @torch.inference_mode()
    def act(self, batch, noise=None, generator=None, *, task_ids, record=False):
        if noise is None:
            noise = self.sample_noise(len(batch["state"]), generator)
        # Use the stored precision for both rollout and likelihood replay.
        features = self.base.features(batch).to(device="cpu", dtype=torch.float16)
        tasks = torch.as_tensor(task_ids, dtype=torch.long, device="cpu")
        transition = self.noise.sample(features, tasks, noise.cpu())
        proposal, actions = self.base.act(batch, noise=transition["z"])
        return (proposal, actions, transition) if record else (proposal, actions)


def load_policy(spec, device, *, base_sha256=None, shared_base=None):
    kind, sep, source = spec.partition(":")
    if sep and source and kind == "tiny":
        return TinyVLA.load(source, device)
    if sep and source and kind == "stage2-euler":
        from methods.stage2_euler_policy import EulerPolicy

        return EulerPolicy.load(source, device, shared_base=shared_base)
    if sep and source and kind in ("recap", "recap-bad", "recap-legacy"):
        from methods.recap_policy import BAD, LegacyRecapVLA, RecapVLA

        _, path, beta = tiny_spec_parts(spec)
        if kind == "recap-legacy":
            return LegacyRecapVLA.load(path, device)
        return RecapVLA.load(path, device, beta=beta, evaluation_label=BAD if kind == "recap-bad" else None)
    if kind == "dsrl":
        base, noise = dsrl_paths(spec)
        return DSRLPolicy.from_paths(base, noise, device, base_sha256)
    if sep and source and kind == "lerobot":
        source, nf4 = source.removesuffix("#nf4"), source.endswith("#nf4")
        path, _, revision = source.rpartition("@") if "@" in source else (source, "", "")
        return LeRobotPolicy.load(path, device, revision=revision or None, nf4=nf4)
    raise ValueError("Expected tiny:PATH, recap:PATH[@beta=B], recap-bad:PATH[@beta=1], recap-legacy:PATH, "
                     "dsrl:tiny:BASE@NOISE_POLICY or lerobot:REPO_OR_PATH[@REVISION][#nf4]")
