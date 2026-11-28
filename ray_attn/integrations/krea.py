"""
Project-agnostic Ray Attention adapter for `Krea 2 SingleStreamDiT` (`12.82B`, `48:12` GQA, `D=128`).

Zero external Krea package imports — works in any project regardless of module path!
"""

from collections import OrderedDict
import math
from typing import Dict, Iterable, List, Optional, Tuple
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._ops import get_ray_ops
from .. import custom_ops
from ..convrot import RayFP32Linear, project_shared_convrot
from ..core import ROPE_INTERLEAVED, RayAttentionEngine, _is_graph_isolated
from ..functional import get_default_engine
from ..gguf import resolve_linear_compute_dtype
from ..scheduler import RayStepScheduler


def _expand_pair_mask(mask_2d: torch.Tensor) -> torch.Tensor:
    return mask_2d.unsqueeze(1).unsqueeze(2) & mask_2d.unsqueeze(1).unsqueeze(3)


def _sinusoidal_temb(
    t: torch.Tensor,
    dim: int,
    period: float = 1e4,
    tfactor: float = 1e3,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(period) * torch.arange(half, dtype=torch.float32, device=device) / half)
    args = (t.float() * tfactor)[:, None, None] * freqs
    return torch.cat((torch.cos(args), torch.sin(args)), dim=-1).to(dtype=dtype)


def uninstall_krea_attention(mmdit: nn.Module) -> None:
    if hasattr(mmdit, "_ray_attn_krea_orig_dit_forward"):
        mmdit.forward = mmdit._ray_attn_krea_orig_dit_forward
        delattr(mmdit, "_ray_attn_krea_orig_dit_forward")
    if hasattr(mmdit, "_ray_attn_scheduler"):
        delattr(mmdit, "_ray_attn_scheduler")
    blocks = getattr(mmdit, "blocks", None)
    if blocks is not None:
        for blk in blocks:
            attn = getattr(blk, "attn", None)
            if attn is not None and hasattr(attn, "_ray_attn_krea_orig_forward"):
                attn.forward = attn._ray_attn_krea_orig_forward
                delattr(attn, "_ray_attn_krea_orig_forward")
            mlp = getattr(blk, "mlp", None)
            if mlp is not None and hasattr(mlp, "_ray_attn_krea_orig_mlp_forward"):
                mlp.forward = mlp._ray_attn_krea_orig_mlp_forward
                delattr(mlp, "_ray_attn_krea_orig_mlp_forward")


def install_krea_attention(
    mmdit: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
    is_raw: bool = False,
    compile_grid_hw: Optional[Tuple[int, int]] = None,
) -> RayAttentionEngine:
    """
    Patches a `Krea 2 SingleStreamDiT` (`Turbo` or `Raw/Base`) model in memory
    (`preset`: `"Dense"`, `"Quality"`, `"Fast"`, `"Auto"`):
      1) Caches step-invariant `txtmlp(txtfusion(context))` + `valid_idx` compaction in an 8-slot LRU
         across alternating `cond`/`uncond` CFG passes (`0` `<pad>` pollution & `0` per-step `nonzero()` stalls),
      2) Packs 3-axis `(frame, row, col)` Interleaved RoPE `freqs` in an 8-slot LRU into lossless `FP32`,
      3) Uses `RayStepScheduler.for_krea` + in-place SwiGLU FFN (`-1.03 GB` peak VRAM at `2048x2048`),
      4) Fuses in-place `FP32` `qknorm` + 3-Axis RoPE + `Q40.23` `(mu_K, v_scale)` (`0` HND transposes),
      5) Runs `4:1 GQA` 2D `(1, 8, 8)` Brick-MMA + `4x4` Multipoles + Prefix Sun Routing + Epilogue `sigmoid(gate)`.
    Call `uninstall_krea_attention(mmdit)` to restore.
    """
    uninstall_krea_attention(mmdit)
    eng = engine if engine is not None else get_default_engine()

    blocks = getattr(mmdit, "blocks", None)
    if blocks is None:
        return eng

    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_krea(len(blocks), preset=preset, dense_blocks=dense_blocks, is_raw=is_raw)
    )
    mmdit._ray_attn_scheduler = sched

    max_lru_slots = 8
    state = {
        "active": False,
        "grid_hw": (64, 64),
        "prefix_tokens": 0,
        "cos_sin": None,
        "t_val": 1.0,
    }
    rope_cache: "OrderedDict[Tuple, torch.Tensor]" = OrderedDict()
    ctx_cache: "OrderedDict[Tuple, Tuple[List, torch.Tensor, torch.Tensor]]" = OrderedDict()
    grid_cache: "OrderedDict[Tuple, Tuple[int, int, float, float]]" = OrderedDict()

    for b_idx, blk in enumerate(blocks):
        attn = getattr(blk, "attn", None)
        if attn is not None:
            orig_attn_fwd = attn.forward
            attn._ray_attn_krea_orig_forward = orig_attn_fwd

            def _make_krea_attn(attn_mod, orig_fn, block_id: int):
                w_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}

                def _get_f32_weights(dev: torch.device, ref_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    sq = getattr(attn_mod.qknorm.qnorm, "scale", getattr(attn_mod.qknorm.qnorm, "weight", None))
                    sk = getattr(attn_mod.qknorm.knorm, "scale", getattr(attn_mod.qknorm.knorm, "weight", None))
                    if _is_graph_isolated(ref_tensor) or (
                        torch.is_grad_enabled() and (sq.requires_grad or sk.requires_grad)
                    ):
                        return (sq.float() + 1.0).to(dev), (sk.float() + 1.0).to(dev)
                    pair = w_cache.get(dev)
                    if pair is None:
                        wq_f32 = (sq.detach().float() + 1.0).to(dev).contiguous()
                        wk_f32 = (sk.detach().float() + 1.0).to(dev).contiguous()
                        pair = (wq_f32, wk_f32)
                        w_cache[dev] = pair
                    return pair

                def _krea_attn_fwd(
                    qkv: torch.Tensor,
                    freqs: Optional[torch.Tensor] = None,
                    mask: Optional[torch.Tensor] = None,
                    kv_capture: Optional[list] = None,
                    kv_cache: Optional[tuple] = None,
                ) -> torch.Tensor:
                    if (
                        not state["active"]
                        or not qkv.is_cuda
                        or mask is not None
                        or kv_capture is not None
                        or kv_cache is not None
                        or getattr(attn_mod, "headdim", 128) != 128
                    ):
                        return orig_fn(qkv, freqs=freqs, mask=mask, kv_capture=kv_capture, kv_cache=kv_cache)

                    bsz, s_tot, dim = qkv.shape
                    if callable(getattr(attn_mod, "project_qkv_gate", None)):
                        q, k, v, gate = attn_mod.project_qkv_gate(qkv)
                    elif callable(getattr(attn_mod, "project_qkv", None)):
                        q, k, v = attn_mod.project_qkv(qkv)
                        gate = attn_mod.gate(qkv)
                    else:
                        q, k, v, gate = project_shared_convrot(
                            qkv, (attn_mod.wq, attn_mod.wk, attn_mod.wv, attn_mod.gate)
                        )

                    wq_f32, wk_f32 = _get_f32_weights(qkv.device, qkv)
                    eps = float(getattr(attn_mod.qknorm.qnorm, "eps", 1e-5))
                    gh, gw = state["grid_hw"]
                    n_pre = state["prefix_tokens"]
                    cs = state["cos_sin"]
                    t_val = state["t_val"]

                    topo = eng.get_topology(q, s_tot, (1, gh, gw), num_sink_tokens=-n_pre if n_pre > 0 else 0)
                    n_brk = topo.num_kv_bricks
                    eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(block_id, t_val, n_brk, gh * gw)

                    from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

                    if can_fuse_stage_c_fp8_to_out(attn_mod.wo, q):
                        out_f8, out_sc, _ = eng.forward_single_stream_fused(
                            q, k, v,
                            grid_hw=(gh, gw),
                            prefix_tokens=n_pre,
                            head_dim=128,
                            wq=wq_f32,
                            wk=wk_f32,
                            eps=eps,
                            cos_sin_q=cs,
                            rope_mode=ROPE_INTERLEAVED,
                            gate_logits=gate,
                            dense_mode=eff_dense,
                            radius_h=rh,
                            radius_w=rw,
                            sem_margin=margin,
                            max_active_bricks=cap,
                            use_multipole=True,
                            smooth_k=True,
                            adaptive_heads=adaptive_heads,
                            return_fp8=True,
                        )
                        del q, k, v, gate
                        return forward_to_out_stage_c_fp8_linear(attn_mod.wo, out_f8, out_sc, out_dtype=qkv.dtype)

                    out_nhd, _ = eng.forward_single_stream_fused(
                        q, k, v,
                        grid_hw=(gh, gw),
                        prefix_tokens=n_pre,
                        head_dim=128,
                        wq=wq_f32,
                        wk=wk_f32,
                        eps=eps,
                        cos_sin_q=cs,
                        rope_mode=ROPE_INTERLEAVED,
                        gate_logits=gate,
                        dense_mode=eff_dense,
                        radius_h=rh,
                        radius_w=rw,
                        sem_margin=margin,
                        max_active_bricks=cap,
                        use_multipole=True,
                        smooth_k=True,
                        adaptive_heads=adaptive_heads,
                    )

                    del q, k, v, gate
                    return attn_mod.wo(out_nhd.view(bsz, s_tot, dim))

                return _krea_attn_fwd

            attn.forward = _make_krea_attn(attn, orig_attn_fwd, b_idx)

        mlp = getattr(blk, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate") and hasattr(mlp, "up") and hasattr(mlp, "down"):
            orig_mlp_fwd = mlp.forward
            mlp._ray_attn_krea_orig_mlp_forward = orig_mlp_fwd

            def _make_krea_mlp(mlp_mod, orig_m_fn):
                def _krea_mlp_fwd(x: torch.Tensor) -> torch.Tensor:
                    if not state["active"]:
                        return orig_m_fn(x)
                    if callable(getattr(mlp_mod, "project_ffn", None)):
                        g, u = mlp_mod.project_ffn(x)
                    else:
                        g, u = project_shared_convrot(x, (mlp_mod.gate, mlp_mod.up))
                    if torch.is_grad_enabled() or torch.compiler.is_compiling():
                        return mlp_mod.down(F.silu(g) * u)
                    F.silu(g, inplace=True)
                    g.mul_(u)
                    del u
                    out = mlp_mod.down(g)
                    del g
                    return out

                return _krea_mlp_fwd

            mlp.forward = _make_krea_mlp(mlp, orig_mlp_fwd)

    orig_dit_fwd = mmdit.forward
    mmdit._ray_attn_krea_orig_dit_forward = orig_dit_fwd

    def _wrapped_dit_forward(
        img: torch.Tensor,
        context: torch.Tensor,
        t: torch.Tensor,
        pos: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        source_img: Optional[torch.Tensor] = None,
        src_lens: Optional[list] = None,
        ref_boost: float = 1.0,
        ref_boost_a: float = 1.0,
        reftok: Optional[torch.Tensor] = None,
        ref_kv: Optional[list] = None,
        style_strength: float = 1.0,
        style_vis_len: int = 0,
        style_ref_len: int = 0,
    ) -> torch.Tensor:
        if (
            not img.is_cuda
            or source_img is not None
            or reftok is not None
            or ref_kv is not None
            or img.shape[0] != 1
        ):
            state["active"] = False
            return orig_dit_fwd(
                img=img, context=context, t=t, pos=pos, mask=mask,
                source_img=source_img, src_lens=src_lens,
                ref_boost=ref_boost, ref_boost_a=ref_boost_a,
                reftok=reftok, ref_kv=ref_kv,
                style_strength=style_strength,
                style_vis_len=style_vis_len, style_ref_len=style_ref_len,
            )

        isolated = _is_graph_isolated(img)
        can_cache = (not isolated) and (not torch.is_grad_enabled())
        ops = get_ray_ops()

        raw_txtlen = int(context.shape[1])
        imglen = int(img.shape[1])
        if isolated:
            if compile_grid_hw is not None:
                gh, gw = int(compile_grid_hw[0]), int(compile_grid_hw[1])
            else:
                gh = int(math.isqrt(imglen))
                gw = max(1, imglen // max(1, gh))
            p_r0, p_c1 = 0.0, 0.0
        else:
            gk = (int(pos.data_ptr()), raw_txtlen, imglen)
            hit_grid = grid_cache.get(gk) if can_cache else None
            if hit_grid is not None:
                grid_cache.move_to_end(gk)
                gh, gw, p_r0, p_c1 = hit_grid
            else:
                img_pos_slice = pos[0, raw_txtlen : raw_txtlen + imglen]
                gh = int(round(float(img_pos_slice[:, 1].max().item()))) + 1
                gw = int(round(float(img_pos_slice[:, 2].max().item()))) + 1
                if gh * gw != imglen:
                    gh = int(math.isqrt(imglen))
                    gw = max(1, imglen // max(1, gh))
                p_r0 = float(img_pos_slice[0, 1].item())
                p_c1 = float(img_pos_slice[-1, 2].item())
                if can_cache:
                    grid_cache[gk] = (gh, gw, p_r0, p_c1)
                    if len(grid_cache) > max_lru_slots:
                        grid_cache.popitem(last=False)

        tdim = int(getattr(getattr(mmdit, "config", None), "tdim", 256))
        first_dt = resolve_linear_compute_dtype(mmdit.first, img.dtype)
        first_has_f32 = isinstance(mmdit.first, nn.Module) and any(isinstance(m, RayFP32Linear) for m in mmdit.first.modules())
        img_in = img if first_has_f32 or img.dtype == first_dt else img.to(first_dt)
        img_h = mmdit.first(img_in)
        tmlp_has_f32 = isinstance(mmdit.tmlp, nn.Module) and any(isinstance(m, RayFP32Linear) for m in mmdit.tmlp.modules())
        tmlp_dt = torch.float32 if tmlp_has_f32 else resolve_linear_compute_dtype(mmdit.tmlp, img_h.dtype)
        t_emb = mmdit.tmlp(_sinusoidal_temb(t, tdim, device=img_h.device, dtype=tmlp_dt)).to(img_h.dtype)
        tproj_dt = resolve_linear_compute_dtype(mmdit.tproj, img_h.dtype)
        tproj_has_f32 = isinstance(mmdit.tproj, nn.Module) and any(isinstance(m, RayFP32Linear) for m in mmdit.tproj.modules())
        t_emb_proj = t_emb if tproj_has_f32 or t_emb.dtype == tproj_dt else t_emb.to(tproj_dt)
        tvec = mmdit.tproj(t_emb_proj).to(img_h.dtype)

        # 8-Slot LRU Cache for step-invariant `txtmlp(txtfusion(context))` + `valid_idx` compaction!
        ck = None
        hit_ctx = None
        if can_cache:
            ck = (
                int(context.data_ptr()),
                tuple(context.shape),
                context.dtype,
                int(mask.data_ptr()) if mask is not None else 0,
                int(pos.data_ptr()),
                img.device,
                id(ops),
            )
            hit_ctx = ctx_cache.get(ck)
        refs_ok = (
            hit_ctx is not None
            and hit_ctx[0][0]() is context
            and hit_ctx[0][1]() is pos
            and (mask is None or (len(hit_ctx[0]) > 2 and hit_ctx[0][2]() is mask))
        )
        if refs_ok:
            ctx_cache.move_to_end(ck)
            ctx_h, pos_txt = hit_ctx[1], hit_ctx[2]
        elif isolated:
            txt_bool = mask[:, :raw_txtlen].bool() if mask is not None else None
            txtmask = _expand_pair_mask(txt_bool) if txt_bool is not None else None
            ctx_h = mmdit.txtfusion(context, mask=txtmask)
            ctx_h = mmdit.txtmlp(ctx_h)
            if txt_bool is not None:
                ctx_h = ctx_h * txt_bool.unsqueeze(-1).to(ctx_h.dtype)
            pos_txt = pos[:, :raw_txtlen]
        else:
            txt_bool = mask[:, :raw_txtlen] if mask is not None else None
            txtmask = _expand_pair_mask(txt_bool) if (txt_bool is not None and not bool(txt_bool.all())) else None
            ctx_h = mmdit.txtfusion(context, mask=txtmask)
            ctx_h = mmdit.txtmlp(ctx_h)

            if txt_bool is not None and not bool(txt_bool.all()):
                valid_idx = torch.nonzero(txt_bool[0], as_tuple=False).squeeze(-1)
                ctx_h = ctx_h.index_select(1, valid_idx)
                pos_txt = pos[:, :raw_txtlen].index_select(1, valid_idx)
            else:
                pos_txt = pos[:, :raw_txtlen]

            if can_cache and ck is not None:
                try:
                    wrefs = [weakref.ref(context), weakref.ref(pos)]
                    if mask is not None:
                        wrefs.append(weakref.ref(mask))
                    ctx_cache[ck] = (wrefs, ctx_h, pos_txt)
                    if len(ctx_cache) > max_lru_slots:
                        ctx_cache.popitem(last=False)
                except TypeError:
                    pass

        n_txt_valid = int(ctx_h.shape[1])
        combined = torch.cat((ctx_h, img_h), dim=1)
        del img_h

        pos_key = None
        hit_rope = None
        if not isolated:
            pos_key = (
                gh,
                gw,
                n_txt_valid,
                int(pos.data_ptr()),
                p_r0,
                p_c1,
                img.device,
                id(ops),
            )
            hit_rope = rope_cache.get(pos_key)
        if hit_rope is not None:
            rope_cache.move_to_end(pos_key)
            cs_packed = hit_rope
        else:
            pos_valid = torch.cat((pos_txt, pos[:, raw_txtlen : raw_txtlen + imglen]), dim=1)
            freqs = mmdit.posemb(pos_valid)
            cs_packed = custom_ops.pack_ltx_rope(freqs.unsqueeze(2).contiguous(), False)
            del freqs
            if not isolated and pos_key is not None:
                rope_cache[pos_key] = cs_packed
                if len(rope_cache) > max_lru_slots:
                    rope_cache.popitem(last=False)

        t_val = 0.55 if isolated else float(t.detach().flatten()[0].item())

        state["active"] = True
        state["grid_hw"] = (gh, gw)
        state["prefix_tokens"] = n_txt_valid
        state["cos_sin"] = cs_packed
        state["t_val"] = t_val
        try:
            for block in mmdit.blocks:
                combined = block(combined, tvec, None, None)
        finally:
            state["active"] = False
            state["cos_sin"] = None

        final = mmdit.last(combined, t_emb)
        del combined
        return final[:, n_txt_valid : n_txt_valid + imglen, :]

    mmdit.forward = _wrapped_dit_forward
    return eng
