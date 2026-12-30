from __future__ import annotations

from dataclasses import replace

import torch

from .router import PoseContext, RouterConfig, SharedContentPoseScore

def banks(model):
    return [m for m in model.modules() if hasattr(m, 'route_key') and hasattr(m, 'content_pose_router')]


def enable(model):
    from . import attention
    from .buckets import BANK_ATTRIBUTE, RoutedBucketBank

    converted = attention.enable(model)
    config = RouterConfig()
    for index, module in enumerate(attention.converted_modules(model)):
        if hasattr(module, BANK_ATTRIBUTE):
            raise RuntimeError('Historical bucket bank already attached')
        reference = next(module.parameters())
        bank = RoutedBucketBank(int(module.heads), int(module.dim))
        bank = bank.to(device=reference.device, dtype=torch.float32)
        adapter = SharedContentPoseScore(
            int(module.heads), int(module.dim), replace(config, init_seed=config.init_seed + index),
        )
        bank.add_module('content_pose_router', adapter.to(device=reference.device, dtype=torch.float32))
        module.add_module(BANK_ATTRIBUTE, bank)
    return converted


def set_pose_context(model, c2w, latent_frame_indices, *, allow_cfg_repeat=False):
    context = PoseContext(c2w, latent_frame_indices, allow_cfg_repeat=allow_cfg_repeat)
    for bank in banks(model):
        bank._content_pose_context = context


def clear_pose_context(model):
    for bank in banks(model):
        bank._content_pose_context = None
