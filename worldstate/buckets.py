"""Historical bucket updates and content/pose-conditioned reads."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .router import historical_weights

MAX_BUCKETS = 32
ROUTE_CLAMP = 1.5
BANK_ATTRIBUTE = "bucket_bank"


def bucket_edges(num_frames: int) -> list[tuple[int, int]]:
    """Return uniform intervals over latent frames."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")

    num_buckets = math.ceil(math.log2(max(num_frames, 2)))
    num_buckets = min(max(1, num_buckets), MAX_BUCKETS, num_frames)

    base_length, remainder = divmod(num_frames, num_buckets)
    edges: list[tuple[int, int]] = []
    start = 0
    for bucket_index in range(num_buckets):
        length = base_length + int(bucket_index < remainder)
        edges.append((start, start + length))
        start += length
    return edges


class RoutedBucketBank(nn.Module):
    """Store per-head routing parameters for sealed historical buckets."""

    def __init__(self, heads: int, dim: int) -> None:
        super().__init__()
        slots = MAX_BUCKETS - 1
        self.route_key = nn.Parameter(torch.zeros(heads, slots, dim))
        self.route_bias = nn.Parameter(torch.zeros(heads, slots))
        self._content_pose_context = None


def _weighted_bank_sum(bank, sealed_slots, query, frame_index, edges, num_frames):
    if not sealed_slots:
        zero_state = query.new_zeros(
            query.shape[0], query.shape[1], query.shape[-1], query.shape[-1],
            dtype=torch.float32,
        )
        return zero_state, zero_state

    stacked = torch.stack(sealed_slots, dim=2)
    config = bank.content_pose_router.config
    pose = None
    if config.pose:
        context = bank._content_pose_context
        if context is None:
            raise RuntimeError("Content and pose routing requires aligned camera poses")
        if num_frames > context.poses.shape[1]:
            raise RuntimeError("Model time axis exceeds the supplied latent-pose sequence")
        pose = context.features(
            frame_index, edges[:len(sealed_slots)], query.shape[0], query.device, config,
        )
    weights = historical_weights(bank, query.mean(dim=2), stacked, pose, route_clamp=ROUTE_CLAMP)
    return stacked.sum(dim=2), (stacked * weights[..., None, None]).sum(dim=2)


def bucketed_forward(bank, q_num, k_num, value, q_den, k_den, beta, erase, write, decay_channel):
    """Read sealed buckets with routed weights and update the exact recurrent state."""
    batch, heads, num_frames, _, dim = q_num.shape
    input_dtype = q_num.dtype
    q_num_f = q_num.float()
    k_num_f = k_num.float()
    value_f = value.float()
    q_den_f = q_den.float() if q_den is not None else None
    k_den_f = k_den.float() if k_den is not None else None

    edges = bucket_edges(num_frames)
    seal_at = {
        end - 1: bucket_index
        for bucket_index, (_, end) in enumerate(edges)
    }
    open_kv = torch.zeros(
        batch,
        heads,
        dim,
        dim,
        device=q_num.device,
        dtype=torch.float32,
    )
    sealed_slots: list[torch.Tensor] = []
    state_z = (
        torch.zeros(
            batch,
            heads,
            dim,
            device=q_num.device,
            dtype=torch.float32,
        )
        if q_den_f is not None
        else None
    )
    outputs: list[torch.Tensor] = []
    denominators: list[torch.Tensor] = []

    for frame_index in range(num_frames):
        channel_decay = (
            decay_channel[:, :, frame_index].float().unsqueeze(-1)
        )
        open_kv = open_kv * channel_decay
        sealed_slots = [slot * channel_decay for slot in sealed_slots]

        query = q_num_f[:, :, frame_index]
        key = k_num_f[:, :, frame_index]
        current_value = value_f[:, :, frame_index]
        route_query = query
        if getattr(bank, "route_query_source", "post_rope") == "pre_rope":
            if q_den_f is None:
                raise RuntimeError(
                    "pre-RoPE bucket routing requires the unrotated query stream"
                )
            route_query = q_den_f[:, :, frame_index]
        plain_sum, routed_sum = _weighted_bank_sum(
            bank, sealed_slots, route_query, frame_index, edges, num_frames,
        )
        read_state = open_kv + plain_sum
        erase_gate = erase[:, :, frame_index].float()
        write_gate = write[:, :, frame_index].float()
        erased = torch.einsum(
            "bhsd,bhde->bhse",
            erase_gate * key,
            read_state,
        )
        value_delta = write_gate * current_value - erased
        open_kv = open_kv + torch.einsum(
            "bhsd,bhse->bhde",
            key,
            value_delta,
        )
        effective_state = open_kv + routed_sum
        outputs.append(
            torch.einsum(
                "bhsd,bhde->bhse",
                query,
                effective_state,
            )
        )

        if state_z is not None:
            state_z = (
                state_z * decay_channel[:, :, frame_index].float()
            )
            denominator_key = k_den_f[:, :, frame_index]
            estimated_denominator = (
                denominator_key * state_z.unsqueeze(2)
            ).sum(dim=-1)
            denominator_delta = (
                1.0 - estimated_denominator
            ) * beta[:, :, frame_index].float()
            state_z = state_z + torch.einsum(
                "bhsd,bhs->bhd",
                denominator_key,
                denominator_delta,
            )
            denominators.append(
                (
                    q_den_f[:, :, frame_index]
                    * state_z.unsqueeze(2)
                ).sum(dim=-1)
            )

        bucket_index = seal_at.get(frame_index)
        if bucket_index is not None and frame_index < num_frames - 1:
            sealed_slots.append(open_kv)
            open_kv = torch.zeros_like(open_kv)

    output = torch.stack(outputs, dim=2).to(input_dtype)
    denominator = (
        torch.stack(denominators, dim=2).to(input_dtype)
        if denominators
        else None
    )
    return output, denominator
