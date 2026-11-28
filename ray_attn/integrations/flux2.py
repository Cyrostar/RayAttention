"""
Project-agnostic Ray Attention adapter for `FLUX.2` & `FLUX.2 [klein]` (`4B` / `9B` / `Full`
Hybrid Double-Stream + Single-Stream Rectified Flow Transformers, `D = 128`).

Zero external framework or host imports — depends strictly on `torch` and `ray_attn`.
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
from ..convrot import RayFP32Linear, project_qkv_convrot, project_shared_convrot
from ..core import ROPE_INTERLEAVED, RayAttentionEngine, _is_graph_isolated
from ..functional import get_default_engine
from ..gguf import resolve_linear_compute_dtype
from ..scheduler import RayStepScheduler
from .diffusers_mmdit import install_flux_attention, uninstall_flux_attention


def _has_fp32_linear(mod: Optional[nn.Module]) -> bool:
    return isinstance(mod, nn.Module) and any(isinstance(m, RayFP32Linear) for m in mod.modules())


def _flux2_timestep_embedding(
    t: torch.Tensor,
    dim: int = 256,
    max_period: float = 10000.0,
    time_factor: float = 1000.0,
) -> torch.Tensor:
    t_scaled = time_factor * t.float()
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, device=t.device, dtype=torch.float32)
        / half
    )
    args = t_scaled[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        emb = emb.to(t.dtype)
    return emb


def uninstall_flux2_attention(dit: nn.Module) -> None:
    uninstall_flux_attention(dit)
    if hasattr(dit, "_ray_attn_flux2_orig_forward"):
        dit.forward = dit._ray_attn_flux2_orig_forward
        delattr(dit, "_ray_attn_flux2_orig_forward")
    if hasattr(dit, "_ray_attn_scheduler"):
        delattr(dit, "_ray_attn_scheduler")


def install_flux2_attention(
    dit: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
    compile_grid_hw: Optional[Tuple[int, int]] = None,
) -> RayAttentionEngine:
    """
    Patches a `Flux2` / `Klein` (`4B`, `9B`, or `Full`) transformer in memory (`preset`: `"Dense"`, `"Quality"`, `"Fast"`, `"Auto"`):
      1) Caches grid metadata, `dit.txt_in(ctx)`, and 4-axis Interleaved RoPE `[Img, Txt]` / `[Txt, Img]`
         in 8-slot LRU caches (`0` per-step `.item()` / `torch.equal()` CPU-GPU pipeline stalls),
      2) Uses `RayStepScheduler` (resolution-unshifted flow progress + Jacobian-ranked structural anchors),
      3) Executes zero-copy strided `RMSNorm(128) + 4D RoPE + WHT-INT8 / Exact-Partition FP8 Brick-MMA` on `double_blocks`,
      4) Executes zero-copy strided `SingleStreamBlock` `RMSNorm(128) + 4D RoPE + Prefix-Sun Brick-MMA` + in-place `SiLU` on `single_blocks`.
    Call `uninstall_flux2_attention(dit)` to restore.
    """
    uninstall_flux2_attention(dit)

    # Support Diffusers-dialect `Flux2Transformer2DModel` (`transformer_blocks` + `single_transformer_blocks`) seamlessly
    if getattr(dit, "double_blocks", None) is None and getattr(dit, "transformer_blocks", None) is not None:
        return install_flux_attention(
            dit,
            preset=preset,
            adaptive_heads=adaptive_heads,
            engine=engine,
            scheduler=scheduler,
            dense_blocks=dense_blocks,
            compile_grid_hw=compile_grid_hw,
        )

    eng = engine if engine is not None else get_default_engine()

    n_double = len(getattr(dit, "double_blocks", ()))
    n_single = len(getattr(dit, "single_blocks", ()))
    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_flux2(n_double, n_single, preset=preset, dense_blocks=dense_blocks)
    )
    dit._ray_attn_scheduler = sched

    max_lru_slots = 8
    double_w_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, ...]] = {}
    single_w_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}
    grid_cache: "OrderedDict[Tuple, Tuple[List, int, int, int, bool]]" = OrderedDict()
    rope_cache: "OrderedDict[Tuple, Tuple[List, torch.Tensor, torch.Tensor]]" = OrderedDict()
    txt_cache: "OrderedDict[Tuple, Tuple[weakref.ref, torch.Tensor]]" = OrderedDict()

    def _norm_param(norm_leaf: nn.Module) -> torch.Tensor:
        s = getattr(norm_leaf, "scale", None)
        if s is None:
            s = getattr(norm_leaf, "weight", None)
        return s

    def _get_double_weights(idx: int, blk: nn.Module, dev: torch.device):
        s_qi = _norm_param(blk.img_attn.norm.query_norm)
        s_ki = _norm_param(blk.img_attn.norm.key_norm)
        s_qt = _norm_param(blk.txt_attn.norm.query_norm)
        s_kt = _norm_param(blk.txt_attn.norm.key_norm)
        if _is_graph_isolated(s_qi) or (
            torch.is_grad_enabled() and (s_qi.requires_grad or s_ki.requires_grad or s_qt.requires_grad or s_kt.requires_grad)
        ):
            return s_qi.float(), s_ki.float(), s_qt.float(), s_kt.float()
        ck = (idx, dev)
        w = double_w_cache.get(ck)
        if w is None:
            w = (
                s_qi.detach().float().to(dev).contiguous(),
                s_ki.detach().float().to(dev).contiguous(),
                s_qt.detach().float().to(dev).contiguous(),
                s_kt.detach().float().to(dev).contiguous(),
            )
            double_w_cache[ck] = w
        return w

    def _get_single_weights(idx: int, sblk: nn.Module, dev: torch.device):
        s_q = _norm_param(sblk.norm.query_norm)
        s_k = _norm_param(sblk.norm.key_norm)
        if _is_graph_isolated(s_q) or (
            torch.is_grad_enabled() and (s_q.requires_grad or s_k.requires_grad)
        ):
            return s_q.float(), s_k.float()
        ck = (idx, dev)
        w = single_w_cache.get(ck)
        if w is None:
            w = (
                s_q.detach().float().to(dev).contiguous(),
                s_k.detach().float().to(dev).contiguous(),
            )
            single_w_cache[ck] = w
        return w

    orig_fwd = dit.forward
    dit._ray_attn_flux2_orig_forward = orig_fwd

    def _ray_flux2_forward(
        x: torch.Tensor,
        x_ids: torch.Tensor,
        timesteps: torch.Tensor,
        ctx: torch.Tensor,
        ctx_ids: torch.Tensor,
        guidance: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        head_dim = dit.hidden_size // dit.num_heads
        if args or kwargs or (not x.is_cuda) or head_dim != 128 or x_ids.ndim != 3:
            return orig_fwd(x, x_ids, timesteps, ctx, ctx_ids, guidance, *args, **kwargs)

        bsz, s_img, _ = x.shape
        s_txt = int(ctx.shape[1])
        hid = dit.hidden_size
        isolated = _is_graph_isolated(x)
        can_cache = (not isolated) and (not torch.is_grad_enabled())

        if isolated:
            if compile_grid_hw is not None:
                gh, gw = int(compile_grid_hw[0]), int(compile_grid_hw[1])
            else:
                side = int(math.isqrt(int(s_img)))
                if side * side != int(s_img):
                    return orig_fwd(x, x_ids, timesteps, ctx, ctx_ids, guidance=guidance)
                gh, gw = side, side
            t_val = 0.55
            pe_x = dit.pe_embedder(x_ids)
            pe_ctx = dit.pe_embedder(ctx_ids)
            pe_double = torch.cat((pe_x, pe_ctx), dim=2).transpose(1, 2).contiguous()
            pe_single = torch.cat((pe_ctx, pe_x), dim=2).transpose(1, 2).contiguous()
            cs_double = custom_ops.pack_ltx_rope(pe_double, False)
            cs_single = custom_ops.pack_ltx_rope(pe_single, False)
            ops = get_ray_ops()
        else:
            ops = get_ray_ops()
            gk = (int(x_ids.data_ptr()), int(ctx_ids.data_ptr()), bsz, s_img, s_txt, x.device)
            hit_grid = grid_cache.get(gk) if can_cache else None
            if (
                hit_grid is not None
                and hit_grid[0][0]() is x_ids
                and hit_grid[0][1]() is ctx_ids
            ):
                grid_cache.move_to_end(gk)
                _, gh, gw, t_max, shared_batch_ids = hit_grid
            else:
                gh = int(x_ids[0, :, 1].max().item()) + 1
                gw = int(x_ids[0, :, 2].max().item()) + 1
                t_max = int(x_ids[0, :, 0].max().item())
                shared_batch_ids = (
                    bsz == 1
                    or (
                        bool(torch.equal(x_ids[0], x_ids[-1]))
                        and bool(torch.equal(ctx_ids[0], ctx_ids[-1]))
                    )
                )
                if can_cache:
                    try:
                        grid_cache[gk] = (
                            [weakref.ref(x_ids), weakref.ref(ctx_ids)],
                            gh,
                            gw,
                            t_max,
                            shared_batch_ids,
                        )
                        if len(grid_cache) > max_lru_slots:
                            grid_cache.popitem(last=False)
                    except TypeError:
                        pass

            if gh * gw != s_img or t_max != 0:
                return orig_fwd(x, x_ids, timesteps, ctx, ctx_ids, guidance=guidance)

            t_val = float(timesteps.detach().flatten()[0].item()) if timesteps.numel() > 0 else 1.0
            if t_val > 1.001:
                t_val = t_val / 1000.0

            r_key = (
                gh,
                gw,
                s_txt,
                1 if shared_batch_ids else bsz,
                int(x_ids.data_ptr()),
                int(ctx_ids.data_ptr()),
                x.device,
                id(ops),
            )
            hit_rope = rope_cache.get(r_key) if can_cache else None
            if (
                hit_rope is not None
                and hit_rope[0][0]() is x_ids
                and hit_rope[0][1]() is ctx_ids
            ):
                rope_cache.move_to_end(r_key)
                _, cs_double, cs_single = hit_rope
            else:
                x_id_in = x_ids[:1] if shared_batch_ids else x_ids
                c_id_in = ctx_ids[:1] if shared_batch_ids else ctx_ids
                pe_x = dit.pe_embedder(x_id_in)
                pe_ctx = dit.pe_embedder(c_id_in)
                pe_double = torch.cat((pe_x, pe_ctx), dim=2).transpose(1, 2).contiguous()
                pe_single = torch.cat((pe_ctx, pe_x), dim=2).transpose(1, 2).contiguous()
                cs_double = custom_ops.pack_ltx_rope(pe_double, False)
                cs_single = custom_ops.pack_ltx_rope(pe_single, False)
                del pe_x, pe_ctx, pe_double, pe_single
                if can_cache:
                    try:
                        rope_cache[r_key] = (
                            [weakref.ref(x_ids), weakref.ref(ctx_ids)],
                            cs_double,
                            cs_single,
                        )
                        if len(rope_cache) > max_lru_slots:
                            rope_cache.popitem(last=False)
                    except TypeError:
                        pass

        img_in_dt = resolve_linear_compute_dtype(dit.img_in, x.dtype)
        img = dit.img_in(x if _has_fp32_linear(dit.img_in) or x.dtype == img_in_dt else x.to(img_in_dt))

        timestep_emb = _flux2_timestep_embedding(timesteps, 256)
        t_in_dt = resolve_linear_compute_dtype(dit.time_in, img.dtype)
        vec = dit.time_in(timestep_emb if _has_fp32_linear(dit.time_in) else timestep_emb.to(t_in_dt))
        if getattr(dit, "use_guidance_embed", False) and guidance is not None:
            guidance_emb = _flux2_timestep_embedding(guidance, 256)
            g_in_dt = resolve_linear_compute_dtype(dit.guidance_in, img.dtype)
            vec = vec + dit.guidance_in(guidance_emb if _has_fp32_linear(dit.guidance_in) else guidance_emb.to(g_in_dt))
        mod_dt = resolve_linear_compute_dtype(dit.double_stream_modulation_img, img.dtype)
        vec = vec.to(mod_dt)

        double_block_mod_img = dit.double_stream_modulation_img(vec)
        double_block_mod_txt = dit.double_stream_modulation_txt(vec)
        single_block_mod, _ = dit.single_stream_modulation(vec)

        tk = None
        hit_txt = None
        if can_cache:
            tk = (int(ctx.data_ptr()), tuple(ctx.shape), ctx.dtype, x.device, id(ops))
            hit_txt = txt_cache.get(tk)
        if hit_txt is not None and hit_txt[0]() is ctx:
            txt_cache.move_to_end(tk)
            txt = hit_txt[1]
        else:
            txt_in_dt = resolve_linear_compute_dtype(dit.txt_in, img.dtype)
            txt = dit.txt_in(ctx if _has_fp32_linear(dit.txt_in) or ctx.dtype == txt_in_dt else ctx.to(txt_in_dt))
            if txt.dtype != img.dtype:
                txt = txt.to(img.dtype)
            if can_cache and tk is not None:
                try:
                    txt_cache[tk] = (weakref.ref(ctx), txt)
                    if len(txt_cache) > max_lru_slots:
                        txt_cache.popitem(last=False)
                except TypeError:
                    pass

        topo = eng.get_topology(img, s_img + s_txt, (1, gh, gw), num_sink_tokens=s_txt)
        n_brk = topo.num_kv_bricks

        img_mod1, img_mod2 = double_block_mod_img
        txt_mod1, txt_mod2 = double_block_mod_txt
        img_mod1_shift, img_mod1_scale, img_mod1_gate = img_mod1
        img_mod2_shift, img_mod2_scale, img_mod2_gate = img_mod2
        txt_mod1_shift, txt_mod1_scale, txt_mod1_gate = txt_mod1
        txt_mod2_shift, txt_mod2_scale, txt_mod2_gate = txt_mod2
        mods_tuple = (
            img_mod1_gate, img_mod2_shift, img_mod2_scale, img_mod2_gate,
            txt_mod1_gate, txt_mod2_shift, txt_mod2_scale, txt_mod2_gate,
        )

        can_inplace_act = (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling())

        for b_idx, blk in enumerate(dit.double_blocks):
            _pre_d = getattr(blk, "_ray_block_prefetch_pre", None)
            if _pre_d is not None:
                _pre_d(blk, ())
            img_modulated = (1 + img_mod1_scale) * blk.img_norm1(img) + img_mod1_shift
            img_qkv = None
            if callable(getattr(blk.img_attn, "project_qkv", None)):
                qi, ki, vi = blk.img_attn.project_qkv(img_modulated)
            elif hasattr(blk.img_attn, "qkv") and callable(blk.img_attn.qkv):
                img_qkv = blk.img_attn.qkv(img_modulated)
                qi, ki, vi = img_qkv.chunk(3, dim=-1)
            else:
                qi, ki, vi = project_qkv_convrot(blk.img_attn, img_modulated)
            del img_modulated

            txt_modulated = (1 + txt_mod1_scale) * blk.txt_norm1(txt) + txt_mod1_shift
            txt_qkv = None
            if callable(getattr(blk.txt_attn, "project_qkv", None)):
                qt, kt, vt = blk.txt_attn.project_qkv(txt_modulated)
            elif hasattr(blk.txt_attn, "qkv") and callable(blk.txt_attn.qkv):
                txt_qkv = blk.txt_attn.qkv(txt_modulated)
                qt, kt, vt = txt_qkv.chunk(3, dim=-1)
            else:
                qt, kt, vt = project_qkv_convrot(blk.txt_attn, txt_modulated)
            del txt_modulated

            wqi, wki, wqt, wkt = _get_double_weights(b_idx, blk, img.device)
            eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(b_idx, t_val, n_brk, s_img)

            from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

            if can_fuse_stage_c_fp8_to_out(blk.img_attn.proj, qi) and can_fuse_stage_c_fp8_to_out(
                blk.txt_attn.proj, qt
            ):
                out_img_f8, sc_img, out_txt_f8, sc_txt, _ = eng.forward_mmdit_joint(
                    qi, ki, vi,
                    qt, kt, vt,
                    grid_hw=(gh, gw),
                    head_dim=128,
                    wq_img=wqi, wk_img=wki, wq_txt=wqt, wk_txt=wkt,
                    eps=1e-6,
                    need_txt_out=True,
                    cos_sin_q=cs_double,
                    rope_mode=ROPE_INTERLEAVED,
                    dense_mode=eff_dense,
                    radius_h=rh, radius_w=rw,
                    sem_margin=margin, max_active_bricks=cap,
                    use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
                    return_fp8=True,
                )
                del img_qkv, txt_qkv, qi, ki, vi, qt, kt, vt
                img_proj = forward_to_out_stage_c_fp8_linear(
                    blk.img_attn.proj, out_img_f8, sc_img, out_dtype=img.dtype
                )
                txt_proj = forward_to_out_stage_c_fp8_linear(
                    blk.txt_attn.proj, out_txt_f8, sc_txt, out_dtype=txt.dtype
                )
                del out_img_f8, sc_img, out_txt_f8, sc_txt
                if can_inplace_act:
                    img = img + img_mod1_gate * img_proj
                    del img_proj
                    img_m = blk.img_mlp[0]((1 + img_mod2_scale) * blk.img_norm2(img) + img_mod2_shift)
                    im1, im2 = img_m.chunk(2, dim=-1)
                    im_act = F.silu(im1).mul_(im2)
                    del img_m, im1, im2
                    img = img + img_mod2_gate * blk.img_mlp[2](im_act)
                    del im_act

                    txt = txt + txt_mod1_gate * txt_proj
                    del txt_proj
                    txt_m = blk.txt_mlp[0]((1 + txt_mod2_scale) * blk.txt_norm2(txt) + txt_mod2_shift)
                    tm1, tm2 = txt_m.chunk(2, dim=-1)
                    tm_act = F.silu(tm1).mul_(tm2)
                    del txt_m, tm1, tm2
                    txt = txt + txt_mod2_gate * blk.txt_mlp[2](tm_act)
                    del tm_act
                else:
                    img = img + img_mod1_gate * img_proj
                    im1, im2 = blk.img_mlp[0]((1 + img_mod2_scale) * blk.img_norm2(img) + img_mod2_shift).chunk(
                        2, dim=-1
                    )
                    img = img + img_mod2_gate * blk.img_mlp[2](F.silu(im1) * im2)

                    txt = txt + txt_mod1_gate * txt_proj
                    tm1, tm2 = blk.txt_mlp[0]((1 + txt_mod2_scale) * blk.txt_norm2(txt) + txt_mod2_shift).chunk(
                        2, dim=-1
                    )
                    txt = txt + txt_mod2_gate * blk.txt_mlp[2](F.silu(tm1) * tm2)
                    del img_proj, txt_proj
                _post_d = getattr(blk, "_ray_block_prefetch_post", None)
                if _post_d is not None:
                    _post_d(blk, (), None)
                continue

            out_img, out_txt, _ = eng.forward_mmdit_joint(
                qi, ki, vi,
                qt, kt, vt,
                grid_hw=(gh, gw),
                head_dim=128,
                wq_img=wqi, wk_img=wki, wq_txt=wqt, wk_txt=wkt,
                eps=1e-6,
                need_txt_out=True,
                cos_sin_q=cs_double,
                rope_mode=ROPE_INTERLEAVED,
                dense_mode=eff_dense,
                radius_h=rh, radius_w=rw,
                sem_margin=margin, max_active_bricks=cap,
                use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
            )
            del img_qkv, txt_qkv, qi, ki, vi, qt, kt, vt
            img_attn = out_img.view(bsz, s_img, hid)
            txt_attn = out_txt.view(bsz, s_txt, hid)
            del out_img, out_txt
            if can_inplace_act:
                img = img + img_mod1_gate * blk.img_attn.proj(img_attn)
                del img_attn
                img_m = blk.img_mlp[0]((1 + img_mod2_scale) * blk.img_norm2(img) + img_mod2_shift)
                im1, im2 = img_m.chunk(2, dim=-1)
                im_act = F.silu(im1).mul_(im2)
                del img_m, im1, im2
                img = img + img_mod2_gate * blk.img_mlp[2](im_act)
                del im_act

                txt = txt + txt_mod1_gate * blk.txt_attn.proj(txt_attn)
                del txt_attn
                txt_m = blk.txt_mlp[0]((1 + txt_mod2_scale) * blk.txt_norm2(txt) + txt_mod2_shift)
                tm1, tm2 = txt_m.chunk(2, dim=-1)
                tm_act = F.silu(tm1).mul_(tm2)
                del txt_m, tm1, tm2
                txt = txt + txt_mod2_gate * blk.txt_mlp[2](tm_act)
                del tm_act
            elif hasattr(blk, "_apply_residuals"):
                img, txt = blk._apply_residuals(img, txt, img_attn, txt_attn, mods_tuple)
                del img_attn, txt_attn
            else:
                img = img + img_mod1_gate * blk.img_attn.proj(img_attn)
                im1, im2 = blk.img_mlp[0]((1 + img_mod2_scale) * blk.img_norm2(img) + img_mod2_shift).chunk(2, dim=-1)
                img = img + img_mod2_gate * blk.img_mlp[2](F.silu(im1) * im2)

                txt = txt + txt_mod1_gate * blk.txt_attn.proj(txt_attn)
                tm1, tm2 = blk.txt_mlp[0]((1 + txt_mod2_scale) * blk.txt_norm2(txt) + txt_mod2_shift).chunk(2, dim=-1)
                txt = txt + txt_mod2_gate * blk.txt_mlp[2](F.silu(tm1) * tm2)
                del img_attn, txt_attn
            _post_d = getattr(blk, "_ray_block_prefetch_post", None)
            if _post_d is not None:
                _post_d(blk, (), None)

        x_seq = torch.cat((txt, img), dim=1)
        del img, txt
        s_tot = s_txt + s_img
        mod_shift, mod_scale, mod_gate = single_block_mod

        for s_idx, sblk in enumerate(dit.single_blocks):
            _pre_s = getattr(sblk, "_ray_block_prefetch_pre", None)
            if _pre_s is not None:
                _pre_s(sblk, ())
            x_mod = (1 + mod_scale) * sblk.pre_norm(x_seq) + mod_shift
            lin1 = None
            if callable(getattr(sblk, "project_qkv_mlp", None)):
                q_all, k_all, v_all, mlp = sblk.project_qkv_mlp(x_mod)
            elif hasattr(sblk, "linear1") and callable(sblk.linear1):
                lin1 = sblk.linear1(x_mod)
                q_all = lin1[:, :, 0:hid]
                k_all = lin1[:, :, hid : 2 * hid]
                v_all = lin1[:, :, 2 * hid : 3 * hid]
                mlp = lin1[:, :, 3 * hid :]
            else:
                s_attn = getattr(sblk, "attn", sblk)
                q_all, k_all, v_all, mlp = project_shared_convrot(
                    x_mod, (s_attn.to_q, s_attn.to_k, s_attn.to_v, sblk.proj_mlp)
                )
            del x_mod

            wq, wk = _get_single_weights(s_idx, sblk, x_seq.device)
            eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(n_double + s_idx, t_val, n_brk, s_img)

            out_nhd, _ = eng.forward_single_stream_fused(
                q_all, k_all, v_all,
                grid_hw=(gh, gw),
                prefix_tokens=s_txt,
                head_dim=128,
                wq=wq, wk=wk,
                eps=1e-6,
                cos_sin_q=cs_single,
                rope_mode=ROPE_INTERLEAVED,
                dense_mode=eff_dense,
                radius_h=rh, radius_w=rw,
                sem_margin=margin, max_active_bricks=cap,
                use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
            )
            attn = out_nhd.view(bsz, s_tot, hid)
            if can_inplace_act:
                m1, m2 = mlp.chunk(2, dim=-1)
                mlp_out = F.silu(m1).mul_(m2)
                del m1, m2
            elif hasattr(sblk, "mlp_act"):
                mlp_out = sblk.mlp_act(mlp)
            else:
                m1, m2 = mlp.chunk(2, dim=-1)
                mlp_out = F.silu(m1) * m2
            del lin1, q_all, k_all, v_all, mlp, out_nhd
            x_seq = x_seq + mod_gate * sblk.linear2(torch.cat((attn, mlp_out), dim=2))
            del attn, mlp_out
            _post_s = getattr(sblk, "_ray_block_prefetch_post", None)
            if _post_s is not None:
                _post_s(sblk, (), None)

        img_out = x_seq[:, s_txt:, ...]
        return dit.final_layer(img_out, vec)

    dit.forward = _ray_flux2_forward
    return eng


# Convenience aliases for FLUX.2 [klein] 4B / 9B models
install_klein_attention = install_flux2_attention
uninstall_klein_attention = uninstall_flux2_attention
