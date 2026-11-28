"""
Plug-and-play Ray Attention adapter for `Wan 2.1` & `Wan 2.2` (`1.3B`, `5B`, `14B`, `A14B`).

Zero external / host-engine dependencies (uses only `torch` and relative `ray_attn` modules).
Duck-typed across all three canonical `Wan` implementations in the ecosystem:
  1. HuggingFace Diffusers `WanTransformer3DModel` (`model.blocks[*].attn1` with `to_q/to_k/to_v`
     or fused `to_qkv`, `norm_q/norm_k`, `to_out`, and `(freqs_cos, freqs_sin)` `rotary_emb`).
  2. DiffSynth-Studio `WanModel` (`model.blocks[*].self_attn` with `q/k/v/o`, `norm_q/norm_k`,
     and complex `[S, 1, D//2]` `freqs`).
  3. Official `Wan-AI` `WanModel` (`model.blocks[*].self_attn(x, seq_lens, grid_sizes, freqs)`
     with complex `[M, D//2]` 1D frequency table + `[B, 3]` `grid_sizes`).

Fuses full-row `[H * D]` `RMSNorm(Q, K)` + `ROPE_INTERLEAVED` 3D RoPE (eliminating 60-80 per-step
`FP64` `rope_apply` / `apply_rotary_emb` allocations) + `2-CTA/SM` `WHT-INT8 / FP8` 3D Brick-MMA
with optional temporal causal (`causal_t=True`) and block-causal (`causal_block_frames=B_f`) masking
for DMD / CausVid / Self-Forcing autoregressive chunked video generation.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from ..core import ROPE_INTERLEAVED, ROPE_NONE, RayAttentionEngine, _is_graph_isolated
from ..functional import get_default_engine
from ..scheduler import RayStepScheduler


def _extract_sigma_from_timestep(ts: Any) -> Optional[float]:
    if isinstance(ts, (int, float)):
        val = float(ts)
    elif isinstance(ts, torch.Tensor) and ts.numel() > 0:
        if _is_graph_isolated(ts):
            return None
        val = float(ts.detach().float().max().item())
    else:
        return None
    if val > 1.0001:
        return max(0.0, min(1.0, val / 1000.0))
    return max(0.0, min(1.0, val))


def set_wan_step_sigma(model: nn.Module, sigma_or_timestep: Any) -> None:
    """Explicitly update the current step noise `sigma in [0, 1]` (or `[0, 1000]` timestep) on a patched Wan model."""
    state = getattr(model, "_ray_attn_state", None)
    if state is None:
        return
    sig = _extract_sigma_from_timestep(sigma_or_timestep)
    if sig is not None:
        state["step_sigma"] = sig


def _pack_diffusers_wan_rope_cached(
    state: Dict[str, Any],
    rotary_emb: Any,
    seq_len: int,
    head_dim: int,
) -> Optional[torch.Tensor]:
    if rotary_emb is None or not isinstance(rotary_emb, (tuple, list)) or len(rotary_emb) != 2:
        return None
    freqs_cos, freqs_sin = rotary_emb
    if not isinstance(freqs_cos, torch.Tensor) or not isinstance(freqs_sin, torch.Tensor):
        return None
    isolated = _is_graph_isolated(freqs_cos)
    key = None
    if not isolated:
        key = ("diffusers", int(freqs_cos.data_ptr()), int(freqs_sin.data_ptr()), tuple(freqs_cos.shape), int(seq_len))
        if state.get("rope_key") == key and state.get("rope_cs") is not None:
            return state["rope_cs"]

    # Diffusers WanRotaryPosEmbed stores repeat-interleaved [1, S, 1, D] (often float64):
    # cos = freqs_cos[..., 0::2], sin = freqs_sin[..., 1::2] -> pack to [B_r, S_r, H_r, D] FP32 [cos_0, sin_0, ...].
    cos_h = freqs_cos[..., 0::2].to(dtype=torch.float32)
    sin_h = freqs_sin[..., 1::2].to(dtype=torch.float32)
    packed = torch.stack((cos_h, sin_h), dim=-1).flatten(-2)
    if packed.ndim == 3:
        packed = packed.unsqueeze(2)
    packed = packed.contiguous()
    if packed.size(-1) != head_dim:
        return None
    if not isolated and key is not None:
        state["rope_key"] = key
        state["rope_cs"] = packed
    return packed


def _pack_complex_wan_rope_cached(
    state: Dict[str, Any],
    freqs: Any,
    seq_len: int,
    head_dim: int,
    grid_size: Optional[Tuple[int, int, int]] = None,
) -> Optional[torch.Tensor]:
    if not isinstance(freqs, torch.Tensor) or not freqs.is_complex():
        return None
    half_d = head_dim // 2
    isolated = _is_graph_isolated(freqs)

    # Case 1: DiffSynth pre-expanded complex [S, 1, D//2] or [B, S, 1, D//2]
    if freqs.ndim in (3, 4) and freqs.size(-1) == half_d and (
        (freqs.ndim == 3 and freqs.size(0) == seq_len) or (freqs.ndim == 4 and freqs.size(1) == seq_len)
    ):
        key = None
        if not isolated:
            key = ("complex_seq", int(freqs.data_ptr()), tuple(freqs.shape), int(seq_len))
            if state.get("rope_key") == key and state.get("rope_cs") is not None:
                return state["rope_cs"]
        real_pair = torch.view_as_real(freqs).to(dtype=torch.float32)
        if freqs.ndim == 3:
            # [S, H_r, D//2, 2] -> [1, S, H_r, D]
            packed = real_pair.flatten(-2).unsqueeze(0).contiguous()
        else:
            # [B_r, S, H_r, D//2, 2] -> [B_r, S, H_r, D]
            packed = real_pair.flatten(-2).contiguous()
        if not isolated and key is not None:
            state["rope_key"] = key
            state["rope_cs"] = packed
        return packed

    # Case 2: Official Wan-AI 1D complex table [M, D//2] + grid_size (f, h, w)
    if freqs.ndim == 2 and freqs.size(1) == half_d and grid_size is not None:
        gf, gh, gw = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        if gf * gh * gw != seq_len:
            return None
        key = None
        if not isolated:
            key = ("complex_1d", int(freqs.data_ptr()), tuple(freqs.shape), gf, gh, gw)
            if state.get("rope_key") == key and state.get("rope_cs") is not None:
                return state["rope_cs"]
        c_hw = half_d // 3
        c_t = half_d - 2 * c_hw
        ft, fh, fw = freqs.split([c_t, c_hw, c_hw], dim=1)
        seq_cis = torch.cat(
            [
                ft[:gf].view(gf, 1, 1, c_t).expand(gf, gh, gw, c_t),
                fh[:gh].view(1, gh, 1, c_hw).expand(gf, gh, gw, c_hw),
                fw[:gw].view(1, 1, gw, c_hw).expand(gf, gh, gw, c_hw),
            ],
            dim=-1,
        ).reshape(1, seq_len, 1, half_d)
        packed = torch.view_as_real(seq_cis).to(dtype=torch.float32).flatten(-2).contiguous()
        if not isolated and key is not None:
            state["rope_key"] = key
            state["rope_cs"] = packed
        return packed

    return None


def uninstall_wan_attention(model: nn.Module) -> None:
    """Restore original self-attention forward methods and remove hooks installed by `install_wan_attention`."""
    hooks: Optional[List[Any]] = getattr(model, "_ray_attn_wan_hooks", None)
    if hooks is not None:
        for h in hooks:
            try:
                h.remove()
            except Exception:
                pass
        delattr(model, "_ray_attn_wan_hooks")

    for attr in ("_ray_attn_scheduler", "_ray_attn_state", "_ray_attn_engine"):
        if hasattr(model, attr):
            delattr(model, attr)

    blocks = getattr(model, "blocks", None)
    if blocks is None:
        return
    for blk in blocks:
        for attn_name in ("attn1", "self_attn"):
            attn = getattr(blk, attn_name, None)
            if attn is not None and hasattr(attn, "_ray_attn_orig_forward"):
                attn.forward = attn._ray_attn_orig_forward
                delattr(attn, "_ray_attn_orig_forward")


def install_wan_attention(
    model: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    mid_mp_slabs: Optional[int] = None,
    causal_t: bool = False,
    causal_block_frames: int = 0,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
) -> RayAttentionEngine:
    """
    Patch `Wan 2.1 / Wan 2.2` (`WanTransformer3DModel` or `WanModel`) self-attention in memory with
    fused `Full-Row RMSNorm + 3D ROPE_INTERLEAVED + 2-Tier Multipole 3D-Brick MMA` (supporting both
    bidirectional diffusion and causal / block-causal DMD / CausVid generation).

    Call `uninstall_wan_attention(model)` to cleanly restore original methods and hooks.
    """
    uninstall_wan_attention(model)
    eng = engine if engine is not None else get_default_engine()

    blocks = getattr(model, "blocks", None)
    if blocks is None or len(blocks) == 0:
        return eng

    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_wan(len(blocks), preset=preset, dense_blocks=dense_blocks)
    )
    eff_mid_slabs = int(mid_mp_slabs) if mid_mp_slabs is not None else (16 if sched.is_qual else 8)
    state: Dict[str, Any] = {
        "grid_size": None,
        "step_sigma": 0.5,
        "rope_key": None,
        "rope_cs": None,
        "causal_t": bool(causal_t),
        "causal_block_frames": int(causal_block_frames),
    }
    hooks: List[Any] = []

    def _model_pre_hook(_mod, args, kwargs):
        ts = None
        if len(args) >= 2:
            ts = args[1]
        elif kwargs:
            ts = kwargs.get("timestep", kwargs.get("t"))
        sig = _extract_sigma_from_timestep(ts)
        if sig is not None:
            state["step_sigma"] = sig

    try:
        hooks.append(model.register_forward_pre_hook(_model_pre_hook, with_kwargs=True))
    except TypeError:
        hooks.append(model.register_forward_pre_hook(lambda m, a: _model_pre_hook(m, a, {})))

    cond_emb = getattr(model, "condition_embedder", None)
    if isinstance(cond_emb, nn.Module):
        def _cond_pre_hook(_mod, args):
            if len(args) >= 1:
                sig = _extract_sigma_from_timestep(args[0])
                if sig is not None:
                    state["step_sigma"] = sig

        hooks.append(cond_emb.register_forward_pre_hook(_cond_pre_hook))

    patch_emb = getattr(model, "patch_embedding", None)
    if isinstance(patch_emb, nn.Module):
        def _patch_fwd_hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor) and out.ndim == 5:
                state["grid_size"] = (int(out.size(2)), int(out.size(3)), int(out.size(4)))

        hooks.append(patch_emb.register_forward_hook(_patch_fwd_hook))

    for blk_idx, blk in enumerate(blocks):
        attn_diff = getattr(blk, "attn1", None)
        attn_wan = getattr(blk, "self_attn", None)

        if attn_diff is not None and hasattr(attn_diff, "norm_q") and hasattr(attn_diff, "to_out"):
            orig_fwd = attn_diff.forward
            attn_diff._ray_attn_orig_forward = orig_fwd

            def _make_diffusers_fwd(attn_mod: nn.Module, b_idx: int, fallback_fn):
                def _wan_diffusers_forward(
                    hidden_states: torch.Tensor,
                    encoder_hidden_states: Optional[torch.Tensor] = None,
                    attention_mask: Optional[torch.Tensor] = None,
                    rotary_emb: Any = None,
                    **kwargs,
                ) -> torch.Tensor:
                    if (
                        encoder_hidden_states is not None
                        or attention_mask is not None
                        or not hidden_states.is_cuda
                        or hidden_states.dtype not in (torch.float16, torch.bfloat16)
                    ):
                        return fallback_fn(
                            hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            attention_mask=attention_mask,
                            rotary_emb=rotary_emb,
                            **kwargs,
                        )

                    bsz, seq_len, _ = hidden_states.shape
                    heads = int(attn_mod.heads)
                    head_dim = int(attn_mod.inner_dim) // heads
                    if head_dim not in (64, 128) or seq_len < 64:
                        return fallback_fn(
                            hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            attention_mask=attention_mask,
                            rotary_emb=rotary_emb,
                            **kwargs,
                        )

                    g_size = state.get("grid_size")
                    if g_size is None or (int(g_size[0]) * int(g_size[1]) * int(g_size[2]) != seq_len):
                        return fallback_fn(
                            hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            attention_mask=attention_mask,
                            rotary_emb=rotary_emb,
                            **kwargs,
                        )

                    cs_q = _pack_diffusers_wan_rope_cached(state, rotary_emb, seq_len, head_dim)
                    if rotary_emb is not None and cs_q is None:
                        return fallback_fn(
                            hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            attention_mask=attention_mask,
                            rotary_emb=rotary_emb,
                            **kwargs,
                        )

                    if getattr(attn_mod, "fused_projections", False) and hasattr(attn_mod, "to_qkv"):
                        q_raw, k_raw, v_raw = attn_mod.to_qkv(hidden_states).chunk(3, dim=-1)
                        q_nhd = q_raw.contiguous().view(bsz, seq_len, heads, head_dim)
                        k_nhd = k_raw.contiguous().view(bsz, seq_len, heads, head_dim)
                        v_nhd = v_raw.contiguous().view(bsz, seq_len, heads, head_dim)
                    elif callable(getattr(attn_mod, "project_qkv", None)):
                        q_r, k_r, v_r = attn_mod.project_qkv(hidden_states)
                        q_nhd = q_r.contiguous().view(bsz, seq_len, heads, head_dim)
                        k_nhd = k_r.contiguous().view(bsz, seq_len, heads, head_dim)
                        v_nhd = v_r.contiguous().view(bsz, seq_len, heads, head_dim)
                    else:
                        from ..convrot import project_qkv_convrot

                        q_r, k_r, v_r = project_qkv_convrot(attn_mod, hidden_states)
                        q_nhd = q_r.contiguous().view(bsz, seq_len, heads, head_dim)
                        k_nhd = k_r.contiguous().view(bsz, seq_len, heads, head_dim)
                        v_nhd = v_r.contiguous().view(bsz, seq_len, heads, head_dim)

                    topo = eng.get_topology(q_nhd, seq_len, g_size, num_sink_tokens=0)
                    plan = sched.resolve_3d(
                        block_idx=b_idx,
                        sigma=float(state.get("step_sigma", 0.5)),
                        num_bricks=topo.num_kv_bricks,
                        seq_len=seq_len,
                        grid_t=int(g_size[0]),
                    )
                    eps_val = float(getattr(attn_mod.norm_q, "eps", 1e-6))
                    wq_n = getattr(attn_mod.norm_q, "weight", getattr(attn_mod.norm_q, "scale", None))
                    wk_n = getattr(attn_mod.norm_k, "weight", getattr(attn_mod.norm_k, "scale", None))
                    from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

                    if can_fuse_stage_c_fp8_to_out(attn_mod.to_out, q_nhd):
                        out_f8, out_sc, _ = eng.forward_ltx_fused(
                            q_nhd,
                            k_nhd,
                            v_nhd,
                            wq_n,
                            wk_n,
                            grid_size=g_size,
                            num_sink_tokens=0,
                            cos_sin_q=cs_q,
                            cos_sin_k=cs_q,
                            rope_mode=ROPE_INTERLEAVED if cs_q is not None else ROPE_NONE,
                            eps=eps_val,
                            dense_mode=plan.dense_mode,
                            radius_t=plan.radius_t,
                            radius_h=plan.radius_h,
                            radius_w=plan.radius_w,
                            sem_margin=plan.sem_margin,
                            max_active_bricks=plan.max_active_bricks,
                            adaptive_heads=bool(adaptive_heads),
                            mid_mp_slabs=eff_mid_slabs,
                            return_fp8=True,
                            allow_inplace=True,
                            causal_t=bool(state["causal_t"]),
                            causal_block_frames=int(state["causal_block_frames"]),
                        )
                        return forward_to_out_stage_c_fp8_linear(
                            attn_mod.to_out, out_f8, out_sc, out_dtype=hidden_states.dtype
                        )

                    out_nhd, _ = eng.forward_ltx_fused(
                        q_nhd,
                        k_nhd,
                        v_nhd,
                        wq_n,
                        wk_n,
                        grid_size=g_size,
                        num_sink_tokens=0,
                        cos_sin_q=cs_q,
                        cos_sin_k=cs_q,
                        rope_mode=ROPE_INTERLEAVED if cs_q is not None else ROPE_NONE,
                        eps=eps_val,
                        dense_mode=plan.dense_mode,
                        radius_t=plan.radius_t,
                        radius_h=plan.radius_h,
                        radius_w=plan.radius_w,
                        sem_margin=plan.sem_margin,
                        max_active_bricks=plan.max_active_bricks,
                        adaptive_heads=bool(adaptive_heads),
                        mid_mp_slabs=eff_mid_slabs,
                        allow_inplace=True,
                        causal_t=bool(state["causal_t"]),
                        causal_block_frames=int(state["causal_block_frames"]),
                    )
                    out_flat = out_nhd.reshape(bsz, seq_len, heads * head_dim)
                    out_flat = attn_mod.to_out[0](out_flat)
                    out_flat = attn_mod.to_out[1](out_flat)
                    return out_flat

                return _wan_diffusers_forward

            attn_diff.forward = _make_diffusers_fwd(attn_diff, blk_idx, orig_fwd)
            continue

        if attn_wan is not None and hasattr(attn_wan, "q") and hasattr(attn_wan, "norm_q") and hasattr(attn_wan, "o"):
            orig_fwd = attn_wan.forward
            attn_wan._ray_attn_orig_forward = orig_fwd

            def _make_wan_self_attn_fwd(attn_mod: nn.Module, b_idx: int, fallback_fn):
                def _wan_self_attn_forward(x: torch.Tensor, *args, **kwargs):
                    # Preserve FlashVSR / streaming KV-cache or LCSA topk paths unchanged
                    if (
                        kwargs.get("is_stream", False)
                        or kwargs.get("pre_cache_k") is not None
                        or kwargs.get("pre_cache_v") is not None
                        or kwargs.get("topk") is not None
                        or (len(args) >= 11 and bool(args[10]))
                        or (len(args) >= 5 and args[4] is not None)
                        or not x.is_cuda
                        or x.dtype not in (torch.float16, torch.bfloat16)
                    ):
                        return fallback_fn(x, *args, **kwargs)

                    bsz, seq_len, dim_tot = x.shape
                    heads = int(attn_mod.num_heads)
                    head_dim = int(getattr(attn_mod, "head_dim", dim_tot // heads))
                    if head_dim not in (64, 128) or seq_len < 64:
                        return fallback_fn(x, *args, **kwargs)

                    g_size: Optional[Tuple[int, int, int]] = None
                    freqs_arg = None

                    # Official Wan-AI signature: forward(x, seq_lens, grid_sizes, freqs)
                    if (
                        len(args) >= 3
                        and isinstance(args[0], torch.Tensor)
                        and isinstance(args[1], torch.Tensor)
                        and args[1].ndim == 2
                        and args[1].size(1) == 3
                    ):
                        seq_lens_t, grid_sizes_t, freqs_arg = args[0], args[1], args[2]
                        if not _is_graph_isolated(seq_lens_t):
                            if int(seq_lens_t.min().item()) != seq_len:
                                return fallback_fn(x, *args, **kwargs)
                            if bsz > 1 and not bool((grid_sizes_t == grid_sizes_t[0:1]).all().item()):
                                return fallback_fn(x, *args, **kwargs)
                            g0 = grid_sizes_t[0].tolist()
                            g_size = (int(g0[0]), int(g0[1]), int(g0[2]))
                        else:
                            g_size = state.get("grid_size")
                    else:
                        # DiffSynth signature: forward(x, freqs, [f, h, w, ...])
                        freqs_arg = args[0] if len(args) >= 1 else kwargs.get("freqs")
                        f_arg = args[1] if len(args) >= 2 else kwargs.get("f")
                        h_arg = args[2] if len(args) >= 3 else kwargs.get("h")
                        w_arg = args[3] if len(args) >= 4 else kwargs.get("w")
                        if f_arg is not None and h_arg is not None and w_arg is not None:
                            g_size = (int(f_arg), int(h_arg), int(w_arg))
                        else:
                            g_size = state.get("grid_size")

                    if g_size is None or (int(g_size[0]) * int(g_size[1]) * int(g_size[2]) != seq_len):
                        return fallback_fn(x, *args, **kwargs)

                    cs_q = _pack_complex_wan_rope_cached(state, freqs_arg, seq_len, head_dim, grid_size=g_size)
                    if freqs_arg is not None and cs_q is None:
                        return fallback_fn(x, *args, **kwargs)

                    from ..convrot import project_qkv_convrot

                    proj_fn = getattr(attn_mod, "project_qkv", None)
                    if callable(proj_fn):
                        q_r, k_r, v_r = proj_fn(x)
                    else:
                        q_r, k_r, v_r = project_qkv_convrot(attn_mod, x)
                    q_nhd = q_r.contiguous().view(bsz, seq_len, heads, head_dim)
                    k_nhd = k_r.contiguous().view(bsz, seq_len, heads, head_dim)
                    v_nhd = v_r.contiguous().view(bsz, seq_len, heads, head_dim)

                    topo = eng.get_topology(q_nhd, seq_len, g_size, num_sink_tokens=0)
                    plan = sched.resolve_3d(
                        block_idx=b_idx,
                        sigma=float(state.get("step_sigma", 0.5)),
                        num_bricks=topo.num_kv_bricks,
                        seq_len=seq_len,
                        grid_t=int(g_size[0]),
                    )
                    eps_val = float(getattr(attn_mod.norm_q, "eps", 1e-6))
                    wq_n = getattr(attn_mod.norm_q, "weight", getattr(attn_mod.norm_q, "scale", None))
                    wk_n = getattr(attn_mod.norm_k, "weight", getattr(attn_mod.norm_k, "scale", None))
                    from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

                    if can_fuse_stage_c_fp8_to_out(attn_mod.o, q_nhd):
                        out_f8, out_sc, _ = eng.forward_ltx_fused(
                            q_nhd,
                            k_nhd,
                            v_nhd,
                            wq_n,
                            wk_n,
                            grid_size=g_size,
                            num_sink_tokens=0,
                            cos_sin_q=cs_q,
                            cos_sin_k=cs_q,
                            rope_mode=ROPE_INTERLEAVED if cs_q is not None else ROPE_NONE,
                            eps=eps_val,
                            dense_mode=plan.dense_mode,
                            radius_t=plan.radius_t,
                            radius_h=plan.radius_h,
                            radius_w=plan.radius_w,
                            sem_margin=plan.sem_margin,
                            max_active_bricks=plan.max_active_bricks,
                            adaptive_heads=bool(adaptive_heads),
                            mid_mp_slabs=eff_mid_slabs,
                            return_fp8=True,
                            allow_inplace=True,
                            causal_t=bool(state["causal_t"]),
                            causal_block_frames=int(state["causal_block_frames"]),
                        )
                        return forward_to_out_stage_c_fp8_linear(attn_mod.o, out_f8, out_sc, out_dtype=x.dtype)

                    out_nhd, _ = eng.forward_ltx_fused(
                        q_nhd,
                        k_nhd,
                        v_nhd,
                        wq_n,
                        wk_n,
                        grid_size=g_size,
                        num_sink_tokens=0,
                        cos_sin_q=cs_q,
                        cos_sin_k=cs_q,
                        rope_mode=ROPE_INTERLEAVED if cs_q is not None else ROPE_NONE,
                        eps=eps_val,
                        dense_mode=plan.dense_mode,
                        radius_t=plan.radius_t,
                        radius_h=plan.radius_h,
                        radius_w=plan.radius_w,
                        sem_margin=plan.sem_margin,
                        max_active_bricks=plan.max_active_bricks,
                        adaptive_heads=bool(adaptive_heads),
                        mid_mp_slabs=eff_mid_slabs,
                        allow_inplace=True,
                        causal_t=bool(state["causal_t"]),
                        causal_block_frames=int(state["causal_block_frames"]),
                    )
                    return attn_mod.o(out_nhd.reshape(bsz, seq_len, heads * head_dim))

                return _wan_self_attn_forward

            attn_wan.forward = _make_wan_self_attn_fwd(attn_wan, blk_idx, orig_fwd)

    model._ray_attn_wan_hooks = hooks
    model._ray_attn_scheduler = sched
    model._ray_attn_state = state
    model._ray_attn_engine = eng
    return eng
