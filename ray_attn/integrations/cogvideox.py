"""
Plug-and-play Ray Attention adapter for `CogVideoX` (`2B`, `5B`, & `1.5-5B` T2V / I2V).

Zero external / host-engine dependencies (uses strictly `torch` and relative `ray_attn` modules).
Duck-typed across both canonical `CogVideoX` implementations in the ecosystem:
  1. HuggingFace Diffusers `CogVideoXTransformer3DModel` (`transformer_blocks[*].attn1`,
     `H = 30` on `2B` / `H = 48` on `5B` & `1.5-5B`, `D = 64`, unfused `to_q/k/v` or
     `fuse_qkv_projections()` `to_qkv`, additive 3D sin-cos `pos_embedding` on `2B` or
     3D `ROPE_INTERLEAVED` on `5B` & `1.5-5B`, T2V & `ofs_embed_dim` I2V).
  2. ComfyUI `CogVideoXTransformer3DModel` (`comfy.ldm.cogvideo.model.CogVideoXTransformer3DModel`:
     `blocks[*]` with `.q/.k/.v`, `.norm_q/.norm_k`, `.attn_out`, and `[B, C, T, H, W]` inputs).

Key optimizations:
  - Executes `LayerNorm(64)` directly on contiguous `NHD` `[B, S_txt + S_vid, H, 64]` tensors
    (eliminating strided `.transpose(1, 2)` copies in every block).
  - Pre-packs `(freqs_cos, freqs_sin)` + identity prefix text RoPE (`[1, S_txt + S_vid, 1, 64]`)
    once per step via an 8-slot LRU cache and fuses `FP32` `ROPE_INTERLEAVED` rotation directly
    into `WHT-64` CUDA brick quantization/gather (eliminating 84 per-step `apply_rotary_emb`
    slice/cat/cast launches on 42-layer `5B` / `1.5-5B` models).
  - Routes `[text_226, video]` through `2-CTA/SM` `D = 64` `WHT-INT8 / WHT-FP8` + `SM120a MXFP8`
    3D `(2, 4, 8)` Brick-MMA with `num_sink_tokens = -S_txt` and empirically Jacobian-ranked
    42-block anchors (`RayStepScheduler.for_cogvideox`).
"""

from collections import OrderedDict
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from ..core import (
    ROPE_INTERLEAVED,
    ROPE_NONE,
    RayAttentionEngine,
    _is_graph_isolated,
)
from ..functional import get_default_engine, ray_attention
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


def set_cogvideox_step_sigma(model: nn.Module, sigma_or_timestep: Any) -> None:
    """Explicitly update the current step `sigma in [0, 1]` (or `[0, 999]` DDIM timestep) on a patched CogVideoX model."""
    state = getattr(model, "_ray_attn_state", None)
    if state is None:
        return
    sig = _extract_sigma_from_timestep(sigma_or_timestep)
    if sig is not None:
        state["step_sigma"] = sig


def _get_pad_allow_mask(state: Dict[str, Any], dev: torch.device, isolated: bool = False) -> torch.Tensor:
    """Returns pre-packed `[1, 32]` `int32` regional allow bitmask (`row 0 = 1`, `rows 1..31 = 0`)."""
    if isolated:
        return (torch.arange(32, device=dev, dtype=torch.int32) == 0).to(torch.int32).unsqueeze(0)
    cache = state.setdefault("pad_allow_dev", {})
    if dev not in cache:
        bits = torch.zeros((1, 32), dtype=torch.int32, device=dev)
        bits[0, 0] = 1
        cache[dev] = bits
    return cache[dev]


def _make_interleaved_identity_rope(length: int, head_dim: int, dev: torch.device) -> torch.Tensor:
    """Builds `[length, head_dim]` interleaved `[1.0, 0.0, ...]` purely on `dev` (`CUDAGraph`-safe)."""
    half = head_dim // 2
    ones = torch.ones((length, half), dtype=torch.float32, device=dev)
    zeros = torch.zeros((length, half), dtype=torch.float32, device=dev)
    return torch.stack((ones, zeros), dim=-1).flatten(-2)


def _pack_cogvideox_rope_prefix_cached(
    state: Dict[str, Any],
    rotary_emb: Any,
    s_txt: int,
    s_vid: int,
    head_dim: int,
    dev: torch.device,
) -> Optional[torch.Tensor]:
    """
    Packs `s_txt` unrotated prefix text tokens (`[1.0, 0.0, ...]`) followed by `(freqs_cos, freqs_sin)`
    of shape `[s_vid, head_dim]` (repeat-interleaved pairs) into contiguous `FP32` `[1, s_txt + s_vid, 1, head_dim]`.
    """
    if rotary_emb is None:
        return None
    if not (isinstance(rotary_emb, (tuple, list)) and len(rotary_emb) == 2):
        return None

    freqs_cos, freqs_sin = rotary_emb
    if not (isinstance(freqs_cos, torch.Tensor) and isinstance(freqs_sin, torch.Tensor)):
        return None

    isolated = _is_graph_isolated(freqs_cos)
    rope_cache: "OrderedDict[Tuple, torch.Tensor]" = state.setdefault("rope_lru", OrderedDict())
    key = None
    if not isolated:
        key = (
            int(freqs_cos.data_ptr()),
            int(freqs_sin.data_ptr()),
            int(s_txt),
            int(s_vid),
            int(head_dim),
            dev,
        )
        if key in rope_cache:
            rope_cache.move_to_end(key)
            return rope_cache[key]

    fc = freqs_cos
    fs = freqs_sin
    if fc.ndim == 4:
        fc = fc.squeeze(0).squeeze(0)
        fs = fs.squeeze(0).squeeze(0)
    elif fc.ndim == 3:
        fc = fc.squeeze(0)
        fs = fs.squeeze(0)

    if fc.shape[0] != s_vid:
        return None
    if fc.shape[-1] == head_dim:
        cos_h = fc[:, 0::2].to(device=dev, dtype=torch.float32)
        sin_h = fs[:, 0::2].to(device=dev, dtype=torch.float32)
    elif fc.shape[-1] * 2 == head_dim:
        cos_h = fc.to(device=dev, dtype=torch.float32)
        sin_h = fs.to(device=dev, dtype=torch.float32)
    else:
        return None

    vid_cs = torch.stack((cos_h, sin_h), dim=-1).flatten(-2)  # [s_vid, head_dim]
    if s_txt > 0:
        txt_cs = _make_interleaved_identity_rope(int(s_txt), head_dim, dev)
        full_cs = torch.cat((txt_cs, vid_cs), dim=0).unsqueeze(0).unsqueeze(2).contiguous()
    else:
        full_cs = vid_cs.unsqueeze(0).unsqueeze(2).contiguous()

    if not isolated and key is not None:
        rope_cache[key] = full_cs
        while len(rope_cache) > 8:
            rope_cache.popitem(last=False)
    return full_cs


def _infer_cogvideox_grid(
    state: Dict[str, Any],
    s_vid: int,
    default_hw: Tuple[int, int] = (48, 85),
) -> Tuple[int, int, int]:
    """Resolves `(gt, gh, gw)` such that `gt * gh * gw == s_vid`."""
    cached = state.get("grid_size")
    if cached is not None and len(cached) == 3:
        gt, gh, gw = int(cached[0]), int(cached[1]), int(cached[2])
        if gt * gh * gw == s_vid and gt >= 1 and gh >= 1 and gw >= 1:
            return (gt, gh, gw)

    bh, bw = max(1, int(default_hw[0])), max(1, int(default_hw[1]))
    spatial_def = bh * bw
    if spatial_def > 0 and s_vid % spatial_def == 0:
        return (s_vid // spatial_def, bh, bw)

    # Fallback factorization preserving base aspect ratio
    aspect = float(bw) / float(bh)
    for gt_cand in (11, 21, 13, 9, 5, 4, 2, 1):
        if s_vid % gt_cand == 0:
            rem = s_vid // gt_cand
            gh_est = max(1, int(round(math.sqrt(rem / aspect))))
            for delta in range(0, 64):
                for gh_c in (gh_est - delta, gh_est + delta):
                    if gh_c >= 1 and rem % gh_c == 0:
                        return (gt_cand, gh_c, rem // gh_c)
    return (1, 1, s_vid)


def _resolve_cogvideox_mask(
    state: Dict[str, Any],
    attention_mask: Optional[torch.Tensor],
    bsz: int,
    s_txt: int,
    s_vid: int,
    dev: torch.device,
    isolated: bool,
) -> Tuple[str, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Resolves optional `attention_mask` into:
      - `("none", None, None)`                : All tokens valid (standard CogVideoX path)
      - `("regional", reg_ids, allow_bits)`   : 1D/token-level `[B, S_txt]` or `[B, S_txt + S_vid]` mask
      - `("unsupported", None, None)`         : Arbitrary 2D `[S_q, S_k]` mask -> fallback to original processor
    """
    if attention_mask is None:
        return ("none", None, None)

    m = attention_mask
    if m.ndim == 4:
        if m.shape[1] != 1 or m.shape[2] != 1:
            return ("unsupported", None, None)
        m = m.squeeze(1).squeeze(1)
    elif m.ndim == 3:
        if m.shape[1] != 1:
            return ("unsupported", None, None)
        m = m.squeeze(1)
    elif m.ndim == 1:
        m = m.unsqueeze(0)
    elif m.ndim != 2:
        return ("unsupported", None, None)

    if m.shape[0] == 1 and bsz > 1:
        m = m.expand(bsz, -1)
    elif m.shape[0] != bsz:
        return ("unsupported", None, None)

    tot = s_txt + s_vid
    if m.shape[1] == tot:
        tok_m = m
        has_vid = True
    elif m.shape[1] == s_txt:
        tok_m = m
        has_vid = False
    else:
        return ("unsupported", None, None)

    if torch.is_floating_point(tok_m):
        valid_bool = (tok_m > -0.5).to(device=dev)
    else:
        valid_bool = tok_m.to(device=dev, dtype=torch.bool)

    if not isolated and bool(valid_bool.all().item()):
        return ("none", None, None)

    if has_vid:
        reg_ids = (~valid_bool).to(dtype=torch.uint8).contiguous()
    else:
        txt_reg = (~valid_bool).to(dtype=torch.uint8)
        vid_reg = torch.zeros((bsz, s_vid), dtype=torch.uint8, device=dev)
        reg_ids = torch.cat((txt_reg, vid_reg), dim=1).contiguous()
    return ("regional", reg_ids, _get_pad_allow_mask(state, dev, isolated=isolated))


class RayCogVideoXAttnProcessor:
    """
    Drop-in replacement for Diffusers `CogVideoXAttnProcessor2_0` and `FusedCogVideoXAttnProcessor2_0`.
    """

    def __init__(
        self,
        block_idx: int,
        state: Dict[str, Any],
        engine: RayAttentionEngine,
        scheduler: RayStepScheduler,
        orig_processor: Any = None,
        default_hw: Tuple[int, int] = (48, 85),
        mid_mp_slabs: int = 8,
        qk_fp8: bool = False,
        bwd_fp8: bool = False,
    ) -> None:
        self.block_idx = int(block_idx)
        self.state = state
        self.engine = engine
        self.scheduler = scheduler
        self.orig_processor = orig_processor
        self.default_hw = default_hw
        self.mid_mp_slabs = int(mid_mp_slabs)
        self.qk_fp8 = bool(qk_fp8)
        self.bwd_fp8 = bool(bwd_fp8)

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Any = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if getattr(attn, "is_cross_attention", False):
            if self.orig_processor is not None:
                return self.orig_processor(
                    attn,
                    hidden_states,
                    encoder_hidden_states,
                    attention_mask=attention_mask,
                    image_rotary_emb=image_rotary_emb,
                )

        bsz, s_vid, _ = hidden_states.shape
        s_txt = int(encoder_hidden_states.size(1))
        s_tot = s_txt + s_vid
        dev = hidden_states.device
        isolated = _is_graph_isolated(hidden_states)

        mask_mode, reg_ids, allow_m = _resolve_cogvideox_mask(
            self.state, attention_mask, bsz, s_txt, s_vid, dev, isolated
        )
        if mask_mode == "unsupported":
            if self.orig_processor is not None:
                return self.orig_processor(
                    attn,
                    hidden_states,
                    encoder_hidden_states,
                    attention_mask=attention_mask,
                    image_rotary_emb=image_rotary_emb,
                )
            raise ValueError(f"Unsupported CogVideoX attention_mask shape: {tuple(attention_mask.shape)}")

        joint = torch.cat((encoder_hidden_states, hidden_states), dim=1)
        if mask_mode == "regional" and reg_ids is not None:
            # Zero masked-out input tokens before linear QKV projections so arbitrary `<pad>` spikes
            # cannot stretch per-head `FP8` `v_scale` (`PadBleed == 0.0`).
            joint = joint * (reg_ids == 0).unsqueeze(-1).to(joint.dtype)

        heads = int(attn.heads)
        if getattr(attn, "to_qkv", None) is not None and getattr(attn, "fused_projections", False):
            qkv = attn.to_qkv(joint)
            inner_dim = qkv.shape[-1] // 3
            head_dim = inner_dim // heads
            q, k, v = qkv.split(inner_dim, dim=-1)
            q = q.reshape(bsz, s_tot, heads, head_dim)
            k = k.reshape(bsz, s_tot, heads, head_dim)
            v = v.reshape(bsz, s_tot, heads, head_dim).contiguous()
        else:
            if callable(getattr(attn, "project_qkv", None)):
                q_raw, k_raw, v_raw = attn.project_qkv(joint)
            else:
                from ..convrot import project_qkv_convrot

                q_raw, k_raw, v_raw = project_qkv_convrot(attn, joint)
            inner_dim = k_raw.shape[-1]
            head_dim = inner_dim // heads
            q = q_raw.reshape(bsz, s_tot, heads, head_dim)
            k = k_raw.reshape(bsz, s_tot, heads, head_dim)
            v = v_raw.reshape(bsz, s_tot, heads, head_dim).contiguous()

        if head_dim not in (64, 96, 128, 256) or hidden_states.dtype not in (torch.bfloat16, torch.float16):
            if self.orig_processor is not None:
                return self.orig_processor(
                    attn,
                    hidden_states,
                    encoder_hidden_states,
                    attention_mask=attention_mask,
                    image_rotary_emb=image_rotary_emb,
                )

        if getattr(attn, "norm_q", None) is not None:
            q = attn.norm_q(q)
        if getattr(attn, "norm_k", None) is not None:
            k = attn.norm_k(k)
        if not q.is_contiguous():
            q = q.contiguous()
        if not k.is_contiguous():
            k = k.contiguous()
        if mask_mode == "regional" and reg_ids is not None:
            v = v * (reg_ids == 0).view(bsz, s_tot, 1, 1).to(v.dtype)

        gt, gh, gw = _infer_cogvideox_grid(self.state, s_vid, self.default_hw)
        topo = self.engine.get_topology(q, s_tot, (gt, gh, gw), num_sink_tokens=-s_txt)
        sigma = float(self.state.get("step_sigma", 0.5))
        plan = self.scheduler.resolve_3d(
            block_idx=self.block_idx,
            sigma=sigma,
            num_bricks=topo.num_kv_bricks,
            seq_len=s_vid,
            grid_t=gt,
        )

        packed_cs = _pack_cogvideox_rope_prefix_cached(
            self.state, image_rotary_emb, s_txt, s_vid, head_dim, dev
        )
        rope_mode = ROPE_INTERLEAVED if packed_cs is not None else ROPE_NONE
        if image_rotary_emb is not None and packed_cs is None and self.orig_processor is not None:
            return self.orig_processor(
                attn,
                hidden_states,
                encoder_hidden_states,
                attention_mask=attention_mask,
                image_rotary_emb=image_rotary_emb,
            )

        from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

        has_reg = reg_ids is not None
        to_out_m = getattr(attn, "to_out", None)
        if to_out_m is not None and can_fuse_stage_c_fp8_to_out(to_out_m, q):
            out_f8, out_sc = ray_attention(
                q,
                k,
                v,
                grid_size=(gt, gh, gw),
                tensor_layout="NHD",
                num_sink_tokens=-s_txt,
                cos_sin_q=packed_cs,
                cos_sin_k=None,
                rope_mode=rope_mode,
                dense_mode=plan.dense_mode,
                radius_t=plan.radius_t,
                radius_h=plan.radius_h,
                radius_w=plan.radius_w,
                sem_margin=plan.sem_margin,
                max_active_bricks=plan.max_active_bricks,
                keep_temporal_anchors=True,
                adaptive_heads=not has_reg,
                smooth_k=not has_reg,
                mid_mp_slabs=self.mid_mp_slabs,
                qk_fp8=self.qk_fp8,
                return_fp8=True,
                bwd_fp8=self.bwd_fp8,
                region_ids=reg_ids,
                region_allow_mask=allow_m,
            )
            out_flat = forward_to_out_stage_c_fp8_linear(to_out_m, out_f8, out_sc, out_dtype=hidden_states.dtype)
            enc_out, vid_out = out_flat.split((s_txt, s_vid), dim=1)
            return vid_out, enc_out

        out_nhd = ray_attention(
            q,
            k,
            v,
            grid_size=(gt, gh, gw),
            tensor_layout="NHD",
            num_sink_tokens=-s_txt,
            cos_sin_q=packed_cs,
            cos_sin_k=None,
            rope_mode=rope_mode,
            dense_mode=plan.dense_mode,
            radius_t=plan.radius_t,
            radius_h=plan.radius_h,
            radius_w=plan.radius_w,
            sem_margin=plan.sem_margin,
            max_active_bricks=plan.max_active_bricks,
            keep_temporal_anchors=True,
            adaptive_heads=not has_reg,
            smooth_k=not has_reg,
            mid_mp_slabs=self.mid_mp_slabs,
            qk_fp8=self.qk_fp8,
            bwd_fp8=self.bwd_fp8,
            region_ids=reg_ids,
            region_allow_mask=allow_m,
        )

        out_flat = out_nhd.reshape(bsz, s_tot, heads * head_dim)
        if getattr(attn, "to_out", None) is not None:
            out_flat = attn.to_out[0](out_flat)
            if len(attn.to_out) > 1:
                out_flat = attn.to_out[1](out_flat)

        enc_out, vid_out = out_flat.split((s_txt, s_vid), dim=1)
        return vid_out, enc_out


def _make_comfy_cogvideox_block_forward(
    block: nn.Module,
    block_idx: int,
    state: Dict[str, Any],
    engine: RayAttentionEngine,
    scheduler: RayStepScheduler,
    orig_forward: Any,
    default_hw: Tuple[int, int],
    mid_mp_slabs: int,
    qk_fp8: bool,
    bwd_fp8: bool,
):
    """Wraps a ComfyUI `comfy.ldm.cogvideo.model.CogVideoXBlock.forward` with Ray Attention."""
    import torch.nn.functional as F

    def _ray_comfy_block_fwd(
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: Any = None,
        transformer_options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = int(block.num_heads)
        d = int(block.head_dim)
        if d not in (64, 96, 128, 256) or hidden_states.dtype not in (torch.bfloat16, torch.float16):
            return orig_forward(hidden_states, encoder_hidden_states, temb, image_rotary_emb, transformer_options)

        s_txt = int(encoder_hidden_states.size(1))
        s_vid = int(hidden_states.size(1))
        s_tot = s_txt + s_vid
        bsz = int(hidden_states.size(0))
        dev = hidden_states.device

        norm_hidden, norm_encoder, gate_msa, enc_gate_msa = block.norm1(
            hidden_states, encoder_hidden_states, temb
        )
        qkv_input = torch.cat((norm_encoder, norm_hidden), dim=1)

        if callable(getattr(block, "project_qkv", None)):
            q_r, k_r, v_r = block.project_qkv(qkv_input)
        else:
            from ..convrot import project_qkv_convrot

            q_r, k_r, v_r = project_qkv_convrot(block, qkv_input)
        q = block.norm_q(q_r.reshape(bsz, s_tot, n, d)).reshape(bsz, s_tot, n, d).contiguous()
        k = block.norm_k(k_r.reshape(bsz, s_tot, n, d)).reshape(bsz, s_tot, n, d).contiguous()
        v = v_r.reshape(bsz, s_tot, n, d).contiguous()

        packed_cs = _pack_cogvideox_rope_prefix_cached(
            state, image_rotary_emb, s_txt, s_vid, d, dev
        )
        if image_rotary_emb is not None and packed_cs is None:
            return orig_forward(hidden_states, encoder_hidden_states, temb, image_rotary_emb, transformer_options)

        gt, gh, gw = _infer_cogvideox_grid(state, s_vid, default_hw)
        topo = engine.get_topology(q, s_tot, (gt, gh, gw), num_sink_tokens=-s_txt)
        sigma = float(state.get("step_sigma", 0.5))
        plan = scheduler.resolve_3d(
            block_idx=block_idx,
            sigma=sigma,
            num_bricks=topo.num_kv_bricks,
            seq_len=s_vid,
            grid_t=gt,
        )

        from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

        if can_fuse_stage_c_fp8_to_out(block.attn_out, q):
            out_f8, out_sc = ray_attention(
                q,
                k,
                v,
                grid_size=(gt, gh, gw),
                tensor_layout="NHD",
                num_sink_tokens=-s_txt,
                cos_sin_q=packed_cs,
                cos_sin_k=None,
                rope_mode=ROPE_INTERLEAVED if packed_cs is not None else ROPE_NONE,
                dense_mode=plan.dense_mode,
                radius_t=plan.radius_t,
                radius_h=plan.radius_h,
                radius_w=plan.radius_w,
                sem_margin=plan.sem_margin,
                max_active_bricks=plan.max_active_bricks,
                keep_temporal_anchors=True,
                adaptive_heads=True,
                smooth_k=True,
                mid_mp_slabs=mid_mp_slabs,
                qk_fp8=qk_fp8,
                return_fp8=True,
                bwd_fp8=bwd_fp8,
            )
            attn_out = forward_to_out_stage_c_fp8_linear(block.attn_out, out_f8, out_sc, out_dtype=hidden_states.dtype)
        else:
            out_nhd = ray_attention(
                q,
                k,
                v,
                grid_size=(gt, gh, gw),
                tensor_layout="NHD",
                num_sink_tokens=-s_txt,
                cos_sin_q=packed_cs,
                cos_sin_k=None,
                rope_mode=ROPE_INTERLEAVED if packed_cs is not None else ROPE_NONE,
                dense_mode=plan.dense_mode,
                radius_t=plan.radius_t,
                radius_h=plan.radius_h,
                radius_w=plan.radius_w,
                sem_margin=plan.sem_margin,
                max_active_bricks=plan.max_active_bricks,
                keep_temporal_anchors=True,
                adaptive_heads=True,
                smooth_k=True,
                mid_mp_slabs=mid_mp_slabs,
                qk_fp8=qk_fp8,
                bwd_fp8=bwd_fp8,
            )

            attn_out = block.attn_out(out_nhd.reshape(bsz, s_tot, n * d))
        attn_encoder, attn_hidden = attn_out.split((s_txt, s_vid), dim=1)
        hidden_states = hidden_states + gate_msa * attn_hidden
        encoder_hidden_states = encoder_hidden_states + enc_gate_msa * attn_encoder

        norm_hidden, norm_encoder, gate_ff, enc_gate_ff = block.norm2(
            hidden_states, encoder_hidden_states, temb
        )
        ff_input = torch.cat((norm_encoder, norm_hidden), dim=1)
        ff_output = block.ff_out(F.gelu(block.ff_proj(ff_input), approximate="tanh"))
        hidden_states = hidden_states + gate_ff * ff_output[:, s_txt:]
        encoder_hidden_states = encoder_hidden_states + enc_gate_ff * ff_output[:, :s_txt]
        return hidden_states, encoder_hidden_states

    return _ray_comfy_block_fwd


def install_cogvideox_attention(
    model: nn.Module,
    *,
    preset: str = "Quality",
    dense_blocks: Optional[Iterable[int]] = None,
    scheduler: Optional[RayStepScheduler] = None,
    engine: Optional[RayAttentionEngine] = None,
    mid_mp_slabs: int = 8,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
) -> nn.Module:
    """
    Installs Ray Attention into a `CogVideoX` (`2B`, `5B`, or `1.5-5B` T2V / I2V) transformer
    (HuggingFace Diffusers `CogVideoXTransformer3DModel` or ComfyUI `CogVideoXTransformer3DModel`).
    """
    uninstall_cogvideox_attention(model)
    eng = engine if engine is not None else get_default_engine()

    # Detect Diffusers (`transformer_blocks[*].attn1`) vs ComfyUI (`blocks[*]` with `.q/.k/.v/.attn_out`)
    diff_blocks = getattr(model, "transformer_blocks", None)
    comfy_blocks = getattr(model, "blocks", None)

    is_diffusers = (
        diff_blocks is not None
        and len(diff_blocks) > 0
        and hasattr(diff_blocks[0], "attn1")
        and hasattr(diff_blocks[0].attn1, "set_processor")
    )
    is_comfy = (
        not is_diffusers
        and comfy_blocks is not None
        and len(comfy_blocks) > 0
        and hasattr(comfy_blocks[0], "q")
        and hasattr(comfy_blocks[0], "attn_out")
    )
    if not (is_diffusers or is_comfy):
        raise TypeError(
            f"Unsupported CogVideoX model `{type(model).__name__}`: expected Diffusers `transformer_blocks[*].attn1` "
            "or ComfyUI `blocks[*].{q,k,v,attn_out}`."
        )

    n_blocks = len(diff_blocks) if is_diffusers else len(comfy_blocks)
    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_cogvideox(n_blocks=n_blocks, preset=preset, dense_blocks=dense_blocks)
    )

    cfg = getattr(model, "config", None)
    pe = getattr(model, "patch_embed", None)
    if cfg is not None:
        p = int(getattr(cfg, "patch_size", 2) or 2)
        p_t_raw = getattr(cfg, "patch_size_t", None)
        samp_h = int(getattr(cfg, "sample_height", 96) or 96)
        samp_w = int(getattr(cfg, "sample_width", 170) or 170)
    else:
        p = int(getattr(model, "patch_size", 2) or 2)
        p_t_raw = getattr(model, "patch_size_t", None)
        samp_h = int(getattr(pe, "sample_height", 96) or 96)
        samp_w = int(getattr(pe, "sample_width", 170) or 170)
    p_t = int(p_t_raw) if p_t_raw is not None else None
    default_hw = (max(1, samp_h // p), max(1, samp_w // p))

    state: Dict[str, Any] = {
        "grid_size": None,
        "step_sigma": 0.5,
        "rope_lru": OrderedDict(),
        "pad_allow_dev": {},
    }
    model._ray_attn_state = state

    hooks: List[Any] = []
    if is_diffusers:
        orig_procs: List[Any] = []
        for idx, blk in enumerate(diff_blocks):
            orig_p = blk.attn1.processor
            orig_procs.append(orig_p)
            blk.attn1.set_processor(
                RayCogVideoXAttnProcessor(
                    block_idx=idx,
                    state=state,
                    engine=eng,
                    scheduler=sched,
                    orig_processor=orig_p,
                    default_hw=default_hw,
                    mid_mp_slabs=mid_mp_slabs,
                    qk_fp8=qk_fp8,
                    bwd_fp8=bwd_fp8,
                )
            )
        model._ray_attn_cogvideox_orig_procs = orig_procs

        def _diffusers_pre_hook(_m: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            hs = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            ts = args[2] if len(args) > 2 else kwargs.get("timestep")
            if isinstance(hs, torch.Tensor) and hs.ndim == 5:
                # Diffusers CogVideoX input shape: [B, num_frames, C, H, W]
                nf, h_in, w_in = int(hs.shape[1]), int(hs.shape[3]), int(hs.shape[4])
                gt = nf if p_t is None else ((nf + p_t - 1) // p_t)
                state["grid_size"] = (max(1, gt), max(1, h_in // p), max(1, w_in // p))
            sig = _extract_sigma_from_timestep(ts)
            if sig is not None:
                state["step_sigma"] = sig

        hooks.append(model.register_forward_pre_hook(_diffusers_pre_hook, with_kwargs=True))
    else:
        orig_fwds: List[Any] = []
        for idx, blk in enumerate(comfy_blocks):
            orig_f = blk.forward
            orig_fwds.append(orig_f)
            blk.forward = _make_comfy_cogvideox_block_forward(
                block=blk,
                block_idx=idx,
                state=state,
                engine=eng,
                scheduler=sched,
                orig_forward=orig_f,
                default_hw=default_hw,
                mid_mp_slabs=mid_mp_slabs,
                qk_fp8=qk_fp8,
                bwd_fp8=bwd_fp8,
            )
        model._ray_attn_cogvideox_orig_fwds = orig_fwds

        def _comfy_pre_hook(_m: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            x = args[0] if len(args) > 0 else kwargs.get("x")
            ts = args[1] if len(args) > 1 else kwargs.get("timestep")
            if isinstance(x, torch.Tensor) and x.ndim == 5:
                # ComfyUI CogVideoX input shape: [B, C, T, H, W] (padded to multiples of `(p_t_eff, p, p)`)
                p_t_eff = p_t if p_t is not None else 1
                t_in, h_in, w_in = int(x.shape[2]), int(x.shape[3]), int(x.shape[4])
                gt = (t_in + p_t_eff - 1) // p_t_eff
                gh = (h_in + p - 1) // p
                gw = (w_in + p - 1) // p
                state["grid_size"] = (max(1, gt), max(1, gh), max(1, gw))
            sig = _extract_sigma_from_timestep(ts)
            if sig is not None:
                state["step_sigma"] = sig

        hooks.append(model.register_forward_pre_hook(_comfy_pre_hook, with_kwargs=True))

    model._ray_attn_cogvideox_hooks = hooks
    return model


def uninstall_cogvideox_attention(model: nn.Module) -> nn.Module:
    """Restores original attention processors / block forwards on a patched `CogVideoX` model."""
    hooks = getattr(model, "_ray_attn_cogvideox_hooks", None)
    if hooks:
        for h in hooks:
            h.remove()
        delattr(model, "_ray_attn_cogvideox_hooks")

    orig_procs = getattr(model, "_ray_attn_cogvideox_orig_procs", None)
    if orig_procs is not None:
        diff_blocks = getattr(model, "transformer_blocks", [])
        for blk, orig_p in zip(diff_blocks, orig_procs):
            blk.attn1.set_processor(orig_p)
        delattr(model, "_ray_attn_cogvideox_orig_procs")

    orig_fwds = getattr(model, "_ray_attn_cogvideox_orig_fwds", None)
    if orig_fwds is not None:
        comfy_blocks = getattr(model, "blocks", [])
        for blk, orig_f in zip(comfy_blocks, orig_fwds):
            blk.forward = orig_f
        delattr(model, "_ray_attn_cogvideox_orig_fwds")

    if hasattr(model, "_ray_attn_state"):
        delattr(model, "_ray_attn_state")

    return model
