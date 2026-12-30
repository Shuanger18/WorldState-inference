from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class RouterConfig:
    hidden_dim: int = 32
    content: bool = True
    pose: bool = True
    translation_scale: float = 1.0
    age_scale_latents: float = 32.0
    init_seed: int = 8701

    def __post_init__(self):
        if self.hidden_dim < 1 or not (self.content or self.pose):
            raise ValueError('At least one scoring input and a positive hidden dimension are required')
        if self.translation_scale <= 0 or self.age_scale_latents <= 0:
            raise ValueError('Pose and temporal scales must be positive')


class HeadLinear(nn.Module):
    def __init__(self, heads, in_features, out_features, generator, *, zero=False):
        super().__init__()
        weight = torch.zeros(heads, out_features, in_features)
        if not zero:
            weight = torch.randn(weight.shape, generator=generator) / math.sqrt(in_features)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(heads, out_features))

    def forward(self, x):
        return torch.einsum('bhnc,hoc->bhno', x.float(), self.weight.float()) + self.bias.float()[None, :, None]


def state_summary(states):
    if states.ndim != 5 or states.shape[-1] != states.shape[-2]:
        raise ValueError('Expected square per-head recurrent states B,H,N,D,D')
    s = states.float()
    rms = torch.sqrt(s.square().mean((-2, -1), keepdim=True) + 1e-8)
    unit = s / rms
    return torch.cat((unit.mean(-1), unit.mean(-2), unit.diagonal(dim1=-2, dim2=-1),
                      torch.log1p(rms[..., 0, 0])[..., None]), dim=-1)


class SharedContentPoseScore(nn.Module):
    def __init__(self, heads, dim, config=RouterConfig()):
        super().__init__()
        self.heads, self.dim, self.config = heads, dim, config
        generator = torch.Generator(device='cpu').manual_seed(config.init_seed)
        hidden, features = config.hidden_dim, 0
        if config.content:
            self.query_proj = HeadLinear(heads, dim, hidden, generator)
            self.memory_proj = HeadLinear(heads, 3 * dim + 1, hidden, generator)
            features += 3 * hidden
        if config.pose:
            self.pose_proj = HeadLinear(heads, 39, hidden, generator)
            features += hidden
        self.output = HeadLinear(heads, features, 1, generator, zero=True)

    def forward(self, query, states, relative_pose_features=None):
        if query.ndim != 3 or query.shape[1:] != (self.heads, self.dim):
            raise ValueError('Expected a spatially pooled B,H,D query')
        if states.shape[:2] != query.shape[:2] or states.shape[-2:] != (self.dim, self.dim):
            raise ValueError('Query and recurrent-state geometry disagree')
        n = states.shape[2]
        if n == 0:
            return query.new_empty((*query.shape[:2], 0), dtype=torch.float32)
        with torch.autocast(device_type=query.device.type, enabled=False):
            features = []
            if self.config.content:
                q = torch.tanh(self.query_proj(F.normalize(query.float(), dim=-1)[:, :, None]))
                memory = torch.tanh(self.memory_proj(state_summary(states)))
                q = q.expand(-1, -1, n, -1)
                features.extend((q, memory, q * memory))
            if self.config.pose:
                if relative_pose_features is None or relative_pose_features.shape != (query.shape[0], n, 39):
                    raise ValueError('Pose scoring requires aligned B,N,39 relative-pose features')
                pose = relative_pose_features.float()[:, None].expand(-1, self.heads, -1, -1)
                features.append(torch.tanh(self.pose_proj(pose)))
            return self.output(torch.cat(features, dim=-1)).squeeze(-1)


class PoseContext:
    def __init__(self, c2w, latent_frame_indices, *, allow_cfg_repeat=False):
        c2w = torch.as_tensor(c2w).detach().float()
        if c2w.ndim == 3:
            c2w = c2w[None]
        if c2w.ndim != 4 or c2w.shape[-2:] != (4, 4):
            raise ValueError('c2w must be F,4,4 or B,F,4,4')
        indices = torch.as_tensor(latent_frame_indices, dtype=torch.long, device=c2w.device)
        if indices.ndim != 1 or indices.numel() < 1:
            raise ValueError('Explicit one-dimensional latent_frame_indices are required')
        if int(indices.min()) < 0 or int(indices.max()) >= c2w.shape[1]:
            raise ValueError('Latent-to-RGB pose indices are out of range')
        if indices.numel() > 1 and not bool((indices[1:] > indices[:-1]).all()):
            raise ValueError('Latent pose indices must be strictly increasing')
        selected = c2w.index_select(1, indices)
        if not bool(torch.isfinite(selected).all()):
            raise ValueError('Nonfinite camera pose')
        bottom = selected.new_tensor([0., 0., 0., 1.]).expand_as(selected[..., 3, :])
        if not torch.allclose(selected[..., 3, :], bottom, atol=1e-5, rtol=0):
            raise ValueError('Expected homogeneous camera-to-world transforms')
        rotation = selected[..., :3, :3]
        eye = torch.eye(3, device=rotation.device).expand_as(rotation)
        if (not torch.allclose(rotation.transpose(-1, -2) @ rotation, eye, atol=2e-3, rtol=2e-3)
                or not torch.allclose(torch.linalg.det(rotation), torch.ones_like(rotation[..., 0, 0]), atol=2e-3, rtol=2e-3)):
            raise ValueError('Camera rotations must be proper orthonormal matrices')
        self.poses = selected
        self.allow_cfg_repeat = allow_cfg_repeat
        self._devices = {}

    def on(self, batch, device):
        key = (str(device), batch)
        if key not in self._devices:
            poses = self.poses.to(device=device)
            if poses.shape[0] != batch:
                if self.allow_cfg_repeat and poses.shape[0] == 1 and batch == 2:
                    poses = poses.expand(2, -1, -1, -1)
                else:
                    raise ValueError('Pose/query batch mismatch; CFG duplication must be explicit')
            self._devices[key] = poses
        return self._devices[key]

    def features(self, frame_index, intervals, batch, device, config):
        poses = self.on(batch, device)
        if not 0 <= frame_index < poses.shape[1]:
            raise ValueError('Current latent frame has no aligned camera pose')
        representatives = []
        for start, end in intervals:
            if not (0 <= start < end <= frame_index):
                raise ValueError('Candidate pose interval must be completed and strictly historical')
            representatives.append([start, (start + end - 1) // 2, end - 1])
        if not representatives:
            return poses.new_empty((batch, 0, 39))
        ids = torch.tensor(representatives, dtype=torch.long, device=device)
        past = poses[:, ids]
        current = poses[:, frame_index]
        inverse_rotation = current[:, :3, :3].transpose(-1, -2)[:, None, None]
        relative_rotation = inverse_rotation @ past[..., :3, :3]
        delta = past[..., :3, 3] - current[:, None, None, :3, 3]
        relative_translation = (inverse_rotation @ delta[..., None]).squeeze(-1)
        relative_translation = torch.asinh(relative_translation / config.translation_scale)
        age = torch.log1p((frame_index - ids).float() / config.age_scale_latents)
        age = age[None, ..., None].expand(batch, -1, -1, -1)
        return torch.cat((relative_translation, relative_rotation.flatten(-2), age), -1).flatten(-2)


def historical_weights(bank, query, states, relative_pose_features=None, *, route_clamp=1.5):
    n = states.shape[2]
    if n > bank.route_key.shape[1]:
        raise ValueError('Bucket count exceeds the existing bank capacity')
    q = query.float()
    logits = torch.einsum('bhd,hnd->bhn', q, bank.route_key[:, :n].float()) / math.sqrt(q.shape[-1])
    logits = logits + bank.route_bias[:, :n].float()[None]
    logits = logits + bank.content_pose_router(q, states, relative_pose_features)
    limit = math.log(route_clamp)
    weights = (limit * torch.tanh(logits / limit)).exp()
    return weights / weights.mean(dim=-1, keepdim=True).clamp_min(1e-6)
