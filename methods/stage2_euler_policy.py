"""Production artifacts for the combined experiment's Euler learners."""
from dataclasses import asdict
from copy import deepcopy
from hashlib import sha256

import torch
import numpy as np
from torch.nn import functional as F

from core.policies import Policy, TinyVLA, read_tiny, torch_save
from methods.dsrl import NoisePolicy
from methods.expo import EditPolicy, TwinQ, select_action


METHODS = ("dsrl", "expo", "expo-ft")


def tensor_hash(state):
    digest = sha256()
    for name, tensor in sorted(state.items()):
        digest.update(f"{name}:{tuple(tensor.shape)}:{tensor.dtype}:".encode())
        digest.update(memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def weights_hash(model):
    return tensor_hash(model.state_dict())


def bitwise(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.cpu().contiguous().reshape(-1).view(torch.uint8),
                            b.cpu().contiguous().reshape(-1).view(torch.uint8)))


def identical(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(identical(value, b[key]) for key, value in a.items())
    if isinstance(a, (tuple, list)) and isinstance(b, type(a)):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, (torch.Tensor, np.ndarray)):
        return bitwise(a, b)
    return a == b


class EulerPolicy(Policy):
    def __init__(self, base, method, feature_dim, *, seed=0):
        super().__init__()
        if (method not in METHODS or (base.horizon, base.model_config.action_dim, base.n_exec) != (16, 7, 5)
                or base.flow_steps != 10 or feature_dim != base.model_config.width):
            raise ValueError("Unexpected Stage 2 Euler deployment settings")
        self.base, self.name, self.feature_dim = base, method, feature_dim
        self.device, self.horizon, self.n_exec = base.device, base.horizon, base.n_exec
        self.model_config, self.flow_steps = base.model_config, base.flow_steps
        self.checkpoint_n_action_steps = base.checkpoint_n_action_steps
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if method == "dsrl":
                self.actor = NoisePolicy(feature_dim, 16, 7)
            else:
                self.actor = EditPolicy(feature_dim + 10)
                self.critics = TwinQ(feature_dim + 10, seed=seed)
                self.target = deepcopy(self.critics)
                self.target.requires_grad_(False)
        if method == "expo-ft":
            base.trainable("vision+prefix")
        else:
            base.model.requires_grad_(False)
        self.to(self.device).eval()

    def observe(self, raw_env_obs, task_text):
        return self.base.observe(raw_env_obs, task_text)

    def collate(self, observations):
        return self.base.collate(observations)

    def sample_noise(self, batch_size, generator):
        return self.base.sample_noise(batch_size, generator)

    @staticmethod
    def conditioning(features, tasks):
        return torch.cat((features.detach().float(), F.one_hot(tasks, 10).float()), dim=-1)

    def euler(self, noise, cache):
        return self.base.euler_from_cache(noise, cache)

    def _inference_feature_cache(self, batch):
        # v1 runs eval() with ordinary, unfrozen parameters. Its odd-head ViT
        # projects a noncontiguous [patches, cameras * batch, width] tensor.
        # Even under inference_mode, matmul's should_fold uses the transposed
        # weight's requires_grad to choose one mm vs a bmm. Match v1 on CPU
        # without changing the training freeze or recording a gradient graph.
        if self.device.type != "cpu":
            return self.base.feature_cache(batch)
        frozen = [block.self_attn.in_proj_weight for block in self.base.model.vision.blocks
                  if block.self_attn.num_heads % 2 and not block.self_attn.in_proj_weight.requires_grad]
        try:
            for weight in frozen:
                weight.requires_grad_(True)
            return self.base.feature_cache(batch)
        finally:
            for weight in frozen:
                weight.requires_grad_(False)

    @torch.inference_mode()
    def act(self, batch, *, noise, task_ids, edit_noise=None, record=False):
        tasks = torch.as_tensor(task_ids, device=self.device)
        with torch.autocast(self.device.type, enabled=False), self.base._sde_precision():
            features, cache = self._inference_feature_cache(batch)
            noise = noise.to(self.device)
            if self.name == "dsrl":
                record_values = self.actor.sample(features, tasks, noise)
                proposal = self.euler(record_values["z"], cache)
                record_values["base_prefix"] = proposal[:, :5].float()
            else:
                proposal = self.euler(noise, cache)
                prefix = proposal[:, :5].float()
                selected, record_values = select_action(self.actor, self.critics, self.conditioning(features, tasks),
                                                        prefix, edit_noise.to(self.device))
                proposal = torch.cat((selected, proposal[:, 5:]), dim=1)
                record_values.update(features=features, base_prefix=prefix)
            commands = self.base.commands(proposal).cpu().numpy()
        return (proposal, commands, record_values) if record else (proposal, commands)

    def component_hashes(self):
        state = dict(base=weights_hash(self.base.model), actor=weights_hash(self.actor))
        if self.name != "dsrl":
            state.update(twin_q=weights_hash(self.critics), target_q=weights_hash(self.target))
        return state

    def save(self, path, meta):
        aux = dict(method=self.name, feature_dim=self.feature_dim, actor=self.actor.state_dict(),
                   hashes=self.component_hashes(), base_proposals=1, flow_steps=10)
        if self.name != "dsrl":
            aux.update(twin_q=self.critics.state_dict(), target_q=self.target.state_dict(), edit_bound=.05)
        torch_save(path, dict(phase="train", config=asdict(self.base.model_config), model=self.base.model.state_dict(),
                              norm=self.base.adapter.norm, tokenizer=self.base.adapter.tok, stage2_euler=aux, meta=meta))

    @classmethod
    def load(cls, path, device="cpu", *, shared_base=None):
        checkpoint, digest = read_tiny(path)
        aux = checkpoint["stage2_euler"]
        if (aux["base_proposals"], aux["flow_steps"], aux.get("edit_bound")) != (
                1, 10, None if aux["method"] == "dsrl" else .05):
            raise ValueError("Invalid Stage 2 Euler settings")
        if checkpoint.get("ema"):
            raise ValueError("Stage 2 Euler export must contain the deployed base directly")
        if shared_base is not None and aux["method"] != "expo-ft":
            if (tensor_hash(checkpoint["model"]) != weights_hash(shared_base.model)
                    or checkpoint["config"] != asdict(shared_base.model_config)
                    or not identical(checkpoint["norm"], shared_base.adapter.norm)
                    or not identical(checkpoint["tokenizer"], shared_base.adapter.tok)):
                raise ValueError("Stage 2 frozen Euler base disagrees with the admitted v1 tensors or preprocessing")
            base = shared_base
        else:
            base = TinyVLA(checkpoint, device)
        policy = cls(base, aux["method"], aux["feature_dim"])
        policy.actor.load_state_dict(aux["actor"])
        if policy.name == "dsrl":
            policy.actor.set_fixed_std(True)
        else:
            policy.critics.load_state_dict(aux["twin_q"])
            policy.target.load_state_dict(aux["target_q"])
        policy.bundle_components = policy.component_hashes()
        if policy.bundle_components != aux["hashes"]:
            raise ValueError("Stage 2 Euler component digest mismatch")
        policy.checkpoint_sha256 = digest
        return policy
