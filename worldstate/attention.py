"""GDN-2 attention with channel-wise gates for WorldState inference."""

from __future__ import annotations

import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion.model.nets.sana_camctrl_blocks import (
    _maybe_drop_cam_branch,
    _prepare_ray_apply_fns,
)
from diffusion.model.nets.sana_gdn_blocks_triton import (
    _invert_SE3,
    _mask_reverse_gates_for_chunk_boundaries,
    _prepare_ucpe_rope_tables,
    _process_camera_conditions_raymats_only,
)
from diffusion.model.ops.fused_cam_gdn import (
    _torch_cam_prep_reference,
    cam_prep_func,
    cam_prep_func_with_grad,
)
from diffusion.utils.chunk_utils import normalize_chunk_index


from .buckets import BANK_ATTRIBUTE, bucketed_forward


_CONVERTED_ATTR = "_worldstate_gdn2_converted"


def _is_gdn_attention(module: nn.Module) -> bool:
    name = type(module).__name__
    return (
        "GDN" in name
        and "Softmax" not in name
        and hasattr(module, "qkv")
        and hasattr(module, "beta_proj")
        and hasattr(module, "gate_proj")
        and hasattr(module, "A_log")
        and hasattr(module, "dt_bias")
        and hasattr(module, "heads")
        and hasattr(module, "dim")
    )


def _new_zero_linear(module: nn.Module, out_features: int) -> nn.Linear:
    ref = next(module.parameters())
    layer = nn.Linear(module.in_dim, out_features, bias=True)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer.to(device=ref.device, dtype=ref.dtype)


def _compute_gates(
    module: nn.Module,
    x: torch.Tensor,
    hw: tuple[int, int, int],
) -> tuple[torch.Tensor, ...]:
    """Return beta, scalar decay, erase, write, channel decay.

    Shapes:
      beta:         (B,H,T,S)
      decay:        (B,H,T)
      erase/write:  (B,H,T,S,D)
      decay_channel:(B,H,T,D)
    """
    B, N, C = x.shape
    T, Hs, Ws = hw
    S = Hs * Ws
    Hh, D = module.heads, module.dim
    if N != T * S or C != Hh * D:
        raise ValueError(f"GDN-2 gate shape mismatch: x={tuple(x.shape)} HW={hw} heads={Hh} dim={D}")

    xd = x.to(module.beta_proj.weight.dtype)
    beta_logits = F.linear(xd, module.beta_proj.weight, module.beta_proj.bias)
    beta = beta_logits.sigmoid().reshape(B, T, S, Hh).permute(0, 3, 1, 2).float()

    frame_x = xd.reshape(B, T, S, C).mean(dim=2)
    gate_logits = F.linear(frame_x, module.gate_proj.weight, module.gate_proj.bias).float()
    log_decay = (
        -module.A_log.float().exp().view(1, 1, Hh)
        * F.softplus(gate_logits + module.dt_bias.float().view(1, 1, Hh))
    )
    decay = log_decay.exp().permute(0, 2, 1).contiguous()  # (B,H,T)

    # Compute per-channel erase and write gates.
    erase_delta = module.erase_delta(xd).reshape(B, T, S, Hh, D)
    write_delta = module.write_delta(xd).reshape(B, T, S, Hh, D)
    base_logits = beta_logits.reshape(B, T, S, Hh, 1)
    erase_logits = base_logits + erase_delta
    erase = torch.sigmoid(erase_logits).permute(0, 3, 1, 2, 4).float()
    write = torch.sigmoid(base_logits + write_delta).permute(0, 3, 1, 2, 4).float()

    # A zero delta preserves the base decay.
    decay_delta = module.decay_delta(frame_x).reshape(B, T, Hh, D).float()
    channel_log_decay = log_decay.unsqueeze(-1) * torch.exp(decay_delta)
    decay_channel = channel_log_decay.exp().permute(0, 2, 1, 3).contiguous()
    return beta, decay, erase, write, decay_channel


def _gdn2_direction(
    q_num: torch.Tensor,
    k_num: torch.Tensor,
    v: torch.Tensor,
    q_den: torch.Tensor | None,
    k_den: torch.Tensor | None,
    beta: torch.Tensor,
    decay: torch.Tensor,
    erase: torch.Tensor,
    write: torch.Tensor,
    decay_channel: torch.Tensor,
    *,
    reverse: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Frame-wise GDN-2 scan matching SANA's inclusive/exclusive directions.

    q/k/v: (B,H,T,S,D), beta: (B,H,T,S), erase/write: (B,H,T,S,D).
    """
    B, Hh, T, S, D = q_num.shape
    # all recurrence math in float32 (state is float32); avoids bf16/float mismatch.
    # capture input dtype and cast outputs back so downstream (rotary/apply_o) is unaffected.
    _in_dtype = q_num.dtype
    q_num = q_num.float()
    k_num = k_num.float()
    v = v.float()
    if q_den is not None:
        q_den = q_den.float()
    if k_den is not None:
        k_den = k_den.float()
    state = torch.zeros(B, Hh, D, D, device=q_num.device, dtype=torch.float32)
    state_z = (
        torch.zeros(B, Hh, D, device=q_num.device, dtype=torch.float32)
        if q_den is not None
        else None
    )
    outs: list[torch.Tensor | None] = [None] * T
    dens: list[torch.Tensor | None] | None = [None] * T if state_z is not None else None

    # Batch heads together to reduce per-frame kernel dispatches.
    use_bmm = os.environ.get("SANA_GDN2_BMM", "1") != "0"

    def update(idx: int) -> None:
        nonlocal state, state_z
        kt = k_num[:, :, idx]
        vt = v[:, :, idx]
        state = state * decay_channel[:, :, idx].unsqueeze(-1)
        bt = erase[:, :, idx]
        wt = write[:, :, idx]
        if use_bmm:
            bh = B * Hh
            state_b = state.reshape(bh, D, D)
            kt_b = kt.reshape(bh, S, D)
            read = torch.bmm(
                (bt * kt).reshape(bh, S, D), state_b
            ).reshape(B, Hh, S, D)
            v_new = wt * vt - read
            state = (
                state_b
                + torch.bmm(
                    kt_b.transpose(1, 2),
                    v_new.reshape(bh, S, D),
                )
            ).reshape(B, Hh, D, D)
        else:
            read = torch.einsum("bhsd,bhde->bhse", bt * kt, state)
            v_new = wt * vt - read
            state = state + torch.einsum("bhsd,bhse->bhde", kt, v_new)

        # Preserve SANA's mass-conservation denominator exactly.
        if state_z is not None:
        # Both streams use the same channel-wise decay.
            state_z = state_z * decay_channel[:, :, idx]
            kd = k_den[:, :, idx]
            z_hat = (kd * state_z.unsqueeze(2)).sum(dim=-1)
            dz = (1.0 - z_hat) * beta[:, :, idx]
            if use_bmm:
                state_z = state_z + torch.bmm(
                    kd.reshape(B * Hh, S, D).transpose(1, 2),
                    dz.reshape(B * Hh, S, 1),
                ).squeeze(-1).reshape(B, Hh, D)
            else:
                state_z = state_z + torch.einsum("bhsd,bhs->bhd", kd, dz)

    if not reverse:
        for t in range(T):
            update(t)
            if use_bmm:
                outs[t] = torch.bmm(
                    q_num[:, :, t].reshape(B * Hh, S, D),
                    state.reshape(B * Hh, D, D),
                ).reshape(B, Hh, S, D)
            else:
                outs[t] = torch.einsum("bhsd,bhde->bhse", q_num[:, :, t], state)
            if state_z is not None:
                dens[t] = (q_den[:, :, t] * state_z.unsqueeze(2)).sum(dim=-1)
    else:
        # SANA reverse scan is exclusive: frame t reads state from t+1..end.
        for t in range(T - 1, -1, -1):
            if t < T - 1:
                update(t + 1)
            if use_bmm:
                outs[t] = torch.bmm(
                    q_num[:, :, t].reshape(B * Hh, S, D),
                    state.reshape(B * Hh, D, D),
                ).reshape(B, Hh, S, D)
            else:
                outs[t] = torch.einsum("bhsd,bhde->bhse", q_num[:, :, t], state)
            if state_z is not None:
                dens[t] = (q_den[:, :, t] * state_z.unsqueeze(2)).sum(dim=-1)

    out = torch.stack([o for o in outs if o is not None], dim=2)
    den = (
        torch.stack([d for d in dens if d is not None], dim=2)
        if dens is not None
        else None
    )
    return out.to(_in_dtype), (den.to(_in_dtype) if den is not None else None)


def _masked_reverse_gates(
    beta: torch.Tensor,
    decay: torch.Tensor,
    erase: torch.Tensor,
    write: torch.Tensor,
    decay_channel: torch.Tensor,
    *,
    chunk_size: int | None,
    chunk_index: list[int] | None,
    chunk_split_strategy: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = beta.shape[2]
    valid, _ = normalize_chunk_index(chunk_index, T, chunk_size, chunk_split_strategy)
    beta_bwd, decay_bwd = _mask_reverse_gates_for_chunk_boundaries(beta, decay, valid)
    if beta_bwd is beta:
        return beta, decay, erase, write, decay_channel
    active_b = (beta_bwd != 0).unsqueeze(-1)
    active_d = (decay_bwd != 0).unsqueeze(-1)
    return (
        beta_bwd,
        decay_bwd,
        erase * active_b,
        write * active_b,
        decay_channel * active_d,
    )


def _prepare_main_qkv(
    module: nn.Module,
    x: torch.Tensor,
    hw: tuple[int, int, int],
    rotary_emb: torch.Tensor | None,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, N, C = x.shape
    T, Hs, Ws = hw
    S = Hs * Ws
    Hh, D = module.heads, module.dim
    qkv = module.qkv(x).reshape(B, N, 3, Hh, D)
    q, k, v = qkv.unbind(2)

    if module.conv_k is not None:
        k_flat = module._apply_temporal_short_conv(
            k.reshape(B, N, C), module.conv_k, hw, **kwargs
        )
        k = k_flat.reshape(B, N, Hh, D)
    if module.conv_q is not None:
        q = module._apply_temporal_short_conv(
            q.reshape(B, N, C), module.conv_q, hw, **kwargs
        ).reshape(B, N, Hh, D)
    if module.conv_v is not None:
        v = module._apply_temporal_short_conv(
            v.reshape(B, N, C), module.conv_v, hw, **kwargs
        ).reshape(B, N, Hh, D)

    q = module.q_norm(q.reshape(B, N, C)).reshape(B, N, Hh, D)
    k = module.k_norm(k.reshape(B, N, C)).reshape(B, N, Hh, D)
    q_pos = F.relu(q.float())
    k_pos = F.relu(k.float()) * module._key_scale(S)
    v = v.float()

    q_num = q_pos.permute(0, 2, 3, 1)
    k_num = k_pos.permute(0, 2, 3, 1)
    if rotary_emb is not None:
        q_num = module._apply_rotary_emb(q_num, rotary_emb)
        k_num = module._apply_rotary_emb(k_num, rotary_emb)

    def frame_layout(t: torch.Tensor) -> torch.Tensor:
        return t.permute(0, 1, 3, 2).reshape(B, Hh, T, S, D).contiguous()

    return (
        frame_layout(q_num),
        frame_layout(k_num),
        v.reshape(B, T, S, Hh, D).permute(0, 3, 1, 2, 4).contiguous(),
        q_pos.reshape(B, T, S, Hh, D).permute(0, 3, 1, 2, 4).contiguous(),
        k_pos.reshape(B, T, S, Hh, D).permute(0, 3, 1, 2, 4).contiguous(),
    )


def _main_raw(
    module: nn.Module,
    x: torch.Tensor,
    hw: tuple[int, int, int],
    rotary_emb: torch.Tensor | None,
    gates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    chunk_size: int | None,
    chunk_index: list[int] | None,
    chunk_split_strategy: str,
    mask_reverse: bool = True,
    **kwargs: object,
) -> torch.Tensor:
    B, N, C = x.shape
    Hh, D = module.heads, module.dim
    qn, kn, v, qd, kd = _prepare_main_qkv(
        module,
        x,
        hw,
        rotary_emb,
        chunk_size=chunk_size,
        chunk_index=chunk_index,
        chunk_split_strategy=chunk_split_strategy,
        **kwargs,
    )
    beta, decay, erase, write, decay_ch = gates
    bank = getattr(module, BANK_ATTRIBUTE, None)
    if bank is None:
        out_f, den_f = _gdn2_direction(
            qn, kn, v, qd, kd, beta, decay, erase, write, decay_ch, reverse=False,
        )
    else:
        out_f, den_f = bucketed_forward(
            bank, qn, kn, v, qd, kd, beta, erase, write, decay_ch,
        )
    if mask_reverse:
        b2, d2, e2, w2, dc2 = _masked_reverse_gates(
            beta,
            decay,
            erase,
            write,
            decay_ch,
            chunk_size=chunk_size,
            chunk_index=chunk_index,
            chunk_split_strategy=chunk_split_strategy,
        )
    else:
        # Bidirectional models have no chunk boundary resets.  Their reverse
        # scan sees the complete sequence, exactly like the original
        # BidirectionalGDN implementation.
        b2, d2, e2, w2, dc2 = beta, decay, erase, write, decay_ch
    out_b, den_b = _gdn2_direction(qn, kn, v, qd, kd, b2, d2, e2, w2, dc2, reverse=True)
    # Match the pretrained SANA normalization exactly.  The fused/reference
    # implementation uses ``num / (den + eps)`` rather than clamp_min.
    out = (out_f + out_b) / ((den_f + den_b).unsqueeze(-1) + module.eps)
    return out.permute(0, 2, 3, 1, 4).reshape(B, N, Hh * D).to(x.dtype)


def _camera_raw(
    module: nn.Module,
    x: torch.Tensor,
    hw: tuple[int, int, int],
    camera_conditions: torch.Tensor,
    rotary_emb: torch.Tensor | None,
    gates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    chunk_size: int | None,
    chunk_index: list[int] | None,
    chunk_split_strategy: str,
    mask_reverse: bool = True,
    **kwargs: object,
) -> torch.Tensor:
    B, N, _ = x.shape
    T, Hs, Ws = hw
    S = Hs * Ws
    Hh, D = module.cam_heads, module.cam_head_dim

    qkv_w = torch.cat([module.q_proj_cam.weight, module.k_proj_cam.weight, module.v_proj_cam.weight])
    qkv_b = torch.cat([module.q_proj_cam.bias, module.k_proj_cam.bias, module.v_proj_cam.bias])
    q_raw, k_raw, v_raw = F.linear(x, qkv_w, qkv_b).chunk(3, dim=-1)
    if module.conv_k_cam is not None:
        k_raw = module._apply_temporal_short_conv(
            k_raw,
            module.conv_k_cam,
            hw,
            chunk_size=chunk_size,
            chunk_index=chunk_index,
            chunk_split_strategy=chunk_split_strategy,
            **kwargs,
        )

    q_raw = q_raw.contiguous().view(B, N, Hh, D)
    k_raw = k_raw.contiguous().view(B, N, Hh, D)
    v_raw = v_raw.contiguous().view(B, N, Hh, D)
    raymats = _process_camera_conditions_raymats_only(camera_conditions, B, hw, module.patch_size)
    P = raymats.reshape(B, -1, 4, 4)
    P_T = P.transpose(-1, -2).contiguous()
    P_inv = _invert_SE3(P).contiguous()

    if rotary_emb is not None:
        orig_t = D // 2 - 2 * (D // 6)
        orig_h = D // 6
        new_hd = D // 2
        new_t = new_hd // 2 - 2 * (new_hd // 6)
        new_h = new_hd // 6
        new_w = new_hd // 6
        rotary_cam = torch.cat(
            [
                rotary_emb[..., :new_t],
                rotary_emb[..., orig_t : orig_t + new_h],
                rotary_emb[..., orig_t + orig_h : orig_t + orig_h + new_w],
            ],
            dim=-1,
        )
        rope_cos, rope_sin = _prepare_ucpe_rope_tables(rotary_cam, N, D // 2, x.device)
    else:
        rotary_cam = None
        rope_cos = torch.ones(N, D // 2, device=x.device, dtype=torch.float32)
        rope_sin = torch.zeros(N, D // 2, device=x.device, dtype=torch.float32)

    qnw = module.q_norm_cam.weight.float().contiguous()
    knw = module.k_norm_cam.weight.float().contiguous()
    norm_eps = float(getattr(module.q_norm_cam, "eps", 1e-5))
    # Use the reference implementation on CPU and fused kernels on CUDA.
    use_torch_cam_prep = os.environ.get(
        "SANA_GDN2_TORCH_CAM_PREP", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if x.device.type == "cpu" or use_torch_cam_prep:
        prep = _torch_cam_prep_reference
    else:
        prep = cam_prep_func_with_grad if torch.is_grad_enabled() else cam_prep_func
    q, k, v, inflation_sq = prep(
        q_raw,
        k_raw,
        v_raw,
        q_norm_weight=qnw,
        k_norm_weight=knw,
        proj_q=P_T,
        proj_kv=P_inv,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        k_scale=(D**-0.5) * (S**-0.5),
        norm_eps=norm_eps,
    )
    # prep returns (B,H,D,N); convert to frame layout.
    def fl(t: torch.Tensor) -> torch.Tensor:
        return t.permute(0, 1, 3, 2).reshape(B, Hh, T, S, D).float().contiguous()

    q, k, v = fl(q), fl(k), fl(v)
    beta, decay, erase, write, decay_ch = gates
    frame_infl = inflation_sq.view(B, Hh, T, S).mean(dim=-1).clamp_min(1.0)
    # Apply the same camera discount to both channel gates and beta.
    discount = frame_infl.reciprocal()
    beta_cam = beta * discount.unsqueeze(-1)
    discount_ch = discount.unsqueeze(-1).unsqueeze(-1)
    erase_cam = erase * discount_ch
    write_cam = write * discount_ch

    out_f, _ = _gdn2_direction(
        q, k, v, None, None, beta_cam, decay, erase_cam, write_cam, decay_ch, reverse=False
    )
    if mask_reverse:
        b2, d2, e2, w2, dc2 = _masked_reverse_gates(
            beta_cam,
            decay,
            erase_cam,
            write_cam,
            decay_ch,
            chunk_size=chunk_size,
            chunk_index=chunk_index,
            chunk_split_strategy=chunk_split_strategy,
        )
    else:
        b2, d2, e2, w2, dc2 = beta_cam, decay, erase_cam, write_cam, decay_ch
    out_b, _ = _gdn2_direction(q, k, v, None, None, b2, d2, e2, w2, dc2, reverse=True)
    out = (out_f + out_b).permute(0, 1, 4, 2, 3).reshape(B, Hh, D, N)

    # apply_o does projmat(P) + complex rope(rotary_cam); complex rope needs float32,
    # so run the whole output ray-apply in float32 (P/P_T/P_inv/rotary + out all float).
    _, _, apply_o = _prepare_ray_apply_fns(
        head_dim=D,
        P=P.float(),
        P_T=P_T.float(),
        P_inv=P_inv.float(),
        rotary_emb=(rotary_cam.float() if rotary_cam is not None else None),
    )
    out = apply_o(out.float().transpose(-1, -2)).transpose(-1, -2).contiguous()
    return out.reshape(B, module.cam_dim, N).permute(0, 2, 1).to(x.dtype)


def _converted_forward(
    module: nn.Module,
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    HW: tuple[int, int, int] | None = None,
    rotary_emb: torch.Tensor | None = None,
    block_mask: torch.Tensor | None = None,
    camera_conditions: torch.Tensor | None = None,
    chunk_size: int | None = None,
    **kwargs: object,
) -> torch.Tensor:
    del mask, block_mask
    if HW is None:
        raise ValueError("GDN-2 requires HW=(T,H,W)")
    chunk_index = kwargs.pop("chunk_index", None)
    strategy = kwargs.pop("chunk_split_strategy", "uniform")
    # Bidirectional blocks use the full reverse sequence.  Chunk-causal
    # blocks retain the original boundary-isolated reverse scan.
    bidirectional = "Bidirectional" in type(module).__name__
    mask_reverse = not bidirectional
    gates = _compute_gates(module, x, HW)
    main = _main_raw(
        module,
        x,
        HW,
        rotary_emb,
        gates,
        chunk_size=chunk_size,
        chunk_index=chunk_index,
        chunk_split_strategy=strategy,
        mask_reverse=mask_reverse,
        **kwargs,
    )

    cam: torch.Tensor | int = 0
    camera_conditions = _maybe_drop_cam_branch(
        camera_conditions,
        kwargs.get("cam_branch_drop_prob", 0.0),
        module.training,
        x.device,
    )
    if camera_conditions is not None and hasattr(module, "out_proj_cam"):
        cam_raw = _camera_raw(
            module,
            x,
            HW,
            camera_conditions,
            rotary_emb,
            gates,
            chunk_size=chunk_size,
            chunk_index=chunk_index,
            chunk_split_strategy=strategy,
            mask_reverse=mask_reverse,
            **kwargs,
        )
        cam = module.out_proj_cam(cam_raw)

    combined = module._apply_output_gate(main + cam, x)
    return module.proj(combined.to(module.proj.weight.dtype))


def enable(model: nn.Module) -> int:
    """Convert every non-softmax SANA GDN attention module in-place."""
    converted = 0
    for module in model.modules():
        if not _is_gdn_attention(module) or getattr(module, _CONVERTED_ATTR, False):
            continue
        C = module.heads * module.dim
        module.add_module("erase_delta", _new_zero_linear(module, C))
        module.add_module("write_delta", _new_zero_linear(module, C))
        module.add_module("decay_delta", _new_zero_linear(module, C))
        module.forward = types.MethodType(_converted_forward, module)
        setattr(module, _CONVERTED_ATTR, True)
        converted += 1
    return converted


def converted_modules(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if getattr(m, _CONVERTED_ATTR, False)]
