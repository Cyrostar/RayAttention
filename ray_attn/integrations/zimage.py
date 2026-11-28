"""
Project-agnostic Ray Attention adapter for `Z-Image` (`Z-Image-Turbo` & `Z-Image-Base`,
`6B` `30:30` MHA Single-Stream Diffusion Transformer, `D = 128`, `ROPE_THETA = 256.0`).

Zero external host or framework imports — depends strictly on `torch` and `ray_attn`.
"""

from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Tuple
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._ops import get_ray_ops
from ..convrot import RayFP32Linear, project_qkv_convrot, project_shared_convrot
from ..core import ROPE_INTERLEAVED, RayAttentionEngine, _is_graph_isolated
from ..functional import get_default_engine
from ..gguf import resolve_linear_compute_dtype
from ..scheduler import RayStepScheduler

_ZIMAGE_SEQ_MULTI_OF = 32


def _zimage_coord_grid(
    size: Tuple[int, int, int],
    start: Tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    axes = [
        torch.arange(x0, x0 + span, dtype=torch.int32, device=device)
        for x0, span in zip(start, size)
    ]
    grids = torch.meshgrid(axes, indexing="ij")
    return torch.stack(grids, dim=-1).flatten(0, 2)


def uninstall_zimage_attention(dit: nn.Module) -> None:
    if hasattr(dit, "_ray_attn_zimage_orig_forward"):
        dit.forward = dit._ray_attn_zimage_orig_forward
        delattr(dit, "_ray_attn_zimage_orig_forward")
    if hasattr(dit, "_ray_attn_scheduler"):
        delattr(dit, "_ray_attn_scheduler")


def install_zimage_attention(
    dit: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
    flow_shift: float = 3.0,
) -> RayAttentionEngine:
    """
    Patches a `ZImageTransformer2DModel` (`Z-Image-Turbo` or `Z-Image-Base`) in memory
    (`preset`: `"Dense"`, `"Quality"`, `"Fast"`, `"Auto"`):
      1) Eliminates per-step `nonzero()` boolean-mask CPU-GPU pipeline stalls (`x[bool_mask] = pad_token`),
      2) Zero-copy packs 3-axis `(t, h, w)` `complex64` `freqs_cis` into `[1, S, 1, 128]` `FP32` Interleaved RoPE
         with multi-slot LRU caching across alternating positive/negative CFG passes,
      3) Caches step-invariant `context_refiner(cap_embedder(cap_feats))` across Euler & CFG steps (`0.0` drift),
      4) Preserves exact Z-Image BF16 block `RMSNorm` rounding + zero-extra-allocation SwiGLU FFN,
      5) Routes `noise_refiner[0..1]` + `layers[0..29]` (`[Img, Cap]` Suffix-Sun `role=2`) through
         deterministic `Q40.23` `smooth_k` + `WHT_128 INT8` / `FP8 E4M3` Brick-MMA + `RayStepScheduler.for_zimage`
         (`flow_shift=3.0` for `Z-Image-Turbo`, `flow_shift=6.0` for `Z-Image-Base`).
    Call `uninstall_zimage_attention(dit)` to restore.
    """
    uninstall_zimage_attention(dit)
    eng = engine if engine is not None else get_default_engine()

    noise_refiner = getattr(dit, "noise_refiner", None)
    ctx_refiner = getattr(dit, "context_refiner", None)
    main_layers = getattr(dit, "layers", None)
    if noise_refiner is None or ctx_refiner is None or main_layers is None:
        return eng

    n_noise = len(noise_refiner)
    n_ctx = len(ctx_refiner)
    n_main = len(main_layers)

    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_zimage(
            n_noise_refiner=n_noise,
            n_layers=n_main,
            preset=preset,
            dense_blocks=dense_blocks,
            flow_shift=flow_shift,
        )
    )
    dit._ray_attn_scheduler = sched

    max_lru_slots = 8
    w_cache: Dict[Tuple[str, int, torch.device], Tuple[torch.Tensor, torch.Tensor, float]] = {}
    rope_cache: "OrderedDict[Tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]" = OrderedDict()
    ctx_cache: "OrderedDict[Tuple, Tuple[List, torch.Tensor]]" = OrderedDict()

    def _get_qk_weights(stage: str, idx: int, blk: nn.Module, dev: torch.device, ref_tensor: torch.Tensor):
        nq = getattr(blk.attention, "norm_q", None)
        nk = getattr(blk.attention, "norm_k", None)
        if nq is None or nk is None:
            return None, None, 1e-5
        wq_raw = getattr(nq, "weight", getattr(nq, "scale", None))
        wk_raw = getattr(nk, "weight", getattr(nk, "scale", None))
        if wq_raw is None or wk_raw is None:
            return None, None, 1e-5
        eps_val = float(getattr(nq, "eps", 1e-5))
        if _is_graph_isolated(ref_tensor) or (
            torch.is_grad_enabled() and (wq_raw.requires_grad or wk_raw.requires_grad)
        ):
            return wq_raw.float(), wk_raw.float(), eps_val
        ck = (stage, idx, dev)
        pair = w_cache.get(ck)
        if pair is None:
            pair = (
                wq_raw.detach().float().to(dev).contiguous(),
                wk_raw.detach().float().to(dev).contiguous(),
                eps_val,
            )
            w_cache[ck] = pair
        return pair

    def _run_attn(
        blk: nn.Module,
        h_in: torch.Tensor,
        wq_f32: Optional[torch.Tensor],
        wk_f32: Optional[torch.Tensor],
        eps_q: float,
        gh: int,
        gw: int,
        suffix_tokens: int,
        cs_packed: torch.Tensor,
        eff_dense: bool,
        rh: int,
        rw: int,
        margin: float,
        cap: int,
    ) -> torch.Tensor:
        bsz, s_tot, dim = h_in.shape
        attn_mod = blk.attention
        if callable(getattr(attn_mod, "project_qkv", None)):
            q, k, v = attn_mod.project_qkv(h_in)
        elif hasattr(attn_mod, "qkv") and callable(attn_mod.qkv):
            q, k, v = attn_mod.qkv(h_in).chunk(3, dim=-1)
        else:
            q, k, v = project_qkv_convrot(attn_mod, h_in)
        from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

        if can_fuse_stage_c_fp8_to_out(attn_mod.to_out, q):
            out_f8, out_sc, _ = eng.forward_single_stream_fused(
                q,
                k,
                v,
                grid_hw=(gh, gw),
                prefix_tokens=0,
                suffix_tokens=suffix_tokens,
                head_dim=128,
                wq=wq_f32,
                wk=wk_f32,
                eps=eps_q,
                cos_sin_q=cs_packed,
                rope_mode=ROPE_INTERLEAVED,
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
            del q, k, v
            return forward_to_out_stage_c_fp8_linear(attn_mod.to_out, out_f8, out_sc, out_dtype=h_in.dtype)

        out_nhd, _ = eng.forward_single_stream_fused(
            q,
            k,
            v,
            grid_hw=(gh, gw),
            prefix_tokens=0,
            suffix_tokens=suffix_tokens,
            head_dim=128,
            wq=wq_f32,
            wk=wk_f32,
            eps=eps_q,
            cos_sin_q=cs_packed,
            rope_mode=ROPE_INTERLEAVED,
            dense_mode=eff_dense,
            radius_h=rh,
            radius_w=rw,
            sem_margin=margin,
            max_active_bricks=cap,
            use_multipole=True,
            smooth_k=True,
            adaptive_heads=adaptive_heads,
        )
        del q, k, v
        out_mod = attn_mod.to_out[0] if isinstance(attn_mod.to_out, (nn.ModuleList, nn.Sequential, list, tuple)) else attn_mod.to_out
        return out_mod(out_nhd.view(bsz, s_tot, dim))

    def _run_ffn(ffn: nn.Module, h: torch.Tensor) -> torch.Tensor:
        if hasattr(ffn, "w2") and (callable(getattr(ffn, "project_ffn", None)) or (hasattr(ffn, "w1") and hasattr(ffn, "w3"))):
            if callable(getattr(ffn, "project_ffn", None)):
                h1, h3 = ffn.project_ffn(h)
            else:
                h1, h3 = project_shared_convrot(h, (ffn.w1, ffn.w3))
            if torch.is_grad_enabled() or torch.compiler.is_compiling():
                return ffn.w2(F.silu(h1) * h3)
            F.silu(h1, inplace=True)
            h1.mul_(h3)
            del h3
            out = ffn.w2(h1)
            del h1
            return out
        return ffn(h)

    def _run_block(
        blk: nn.Module,
        x_seq: torch.Tensor,
        adaln_input: Optional[torch.Tensor],
        wq_f32: Optional[torch.Tensor],
        wk_f32: Optional[torch.Tensor],
        eps_q: float,
        gh: int,
        gw: int,
        suffix_tokens: int,
        cs_packed: torch.Tensor,
        eff_dense: bool,
        rh: int,
        rw: int,
        margin: float,
        cap: int,
    ) -> torch.Tensor:
        _pre_b = getattr(blk, "_ray_block_prefetch_pre", None)
        if _pre_b is not None:
            _pre_b(blk, ())
        can_inplace = (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling())
        if blk.modulation:
            scale_msa, gate_msa, scale_mlp, gate_mlp = (
                blk.adaLN_modulation[0](adaln_input).unsqueeze(1).chunk(4, dim=2)
            )
            gate_msa = gate_msa.tanh()
            gate_mlp = gate_mlp.tanh()
            scale_msa = 1.0 + scale_msa
            scale_mlp = 1.0 + scale_mlp

            attn_in = blk.attention_norm1(x_seq)
            attn_in = attn_in.mul_(scale_msa) if can_inplace else (attn_in * scale_msa)
            attn_out = _run_attn(
                blk, attn_in, wq_f32, wk_f32, eps_q, gh, gw, suffix_tokens, cs_packed,
                eff_dense, rh, rw, margin, cap,
            )
            del attn_in
            norm_a2 = blk.attention_norm2(attn_out)
            del attn_out
            x_seq = x_seq + (norm_a2.mul_(gate_msa) if can_inplace else (gate_msa * norm_a2))
            del norm_a2

            ffn_in = blk.ffn_norm1(x_seq)
            ffn_in = ffn_in.mul_(scale_mlp) if can_inplace else (ffn_in * scale_mlp)
            ffn_out = _run_ffn(blk.feed_forward, ffn_in)
            del ffn_in
            norm_f2 = blk.ffn_norm2(ffn_out)
            del ffn_out
            x_seq = x_seq + (norm_f2.mul_(gate_mlp) if can_inplace else (gate_mlp * norm_f2))
            del norm_f2
            _post_b = getattr(blk, "_ray_block_prefetch_post", None)
            if _post_b is not None:
                _post_b(blk, (), None)
            return x_seq

        attn_out = _run_attn(
            blk, blk.attention_norm1(x_seq), wq_f32, wk_f32, eps_q, gh, gw, suffix_tokens, cs_packed,
            eff_dense, rh, rw, margin, cap,
        )
        x_seq = x_seq + blk.attention_norm2(attn_out)
        del attn_out
        ffn_out = _run_ffn(blk.feed_forward, blk.ffn_norm1(x_seq))
        x_seq = x_seq + blk.ffn_norm2(ffn_out)
        del ffn_out
        _post_b = getattr(blk, "_ray_block_prefetch_post", None)
        if _post_b is not None:
            _post_b(blk, (), None)
        return x_seq

    orig_fwd = dit.forward
    dit._ray_attn_zimage_orig_forward = orig_fwd

    def _ray_zimage_forward(
        x: List[torch.Tensor],
        t: torch.Tensor,
        cap_feats: List[torch.Tensor],
        patch_size: int = 2,
        f_patch_size: int = 1,
        *args,
        **kwargs,
    ):
        head_dim = dit.dim // dit.n_heads
        if (
            args
            or kwargs
            or not x
            or not x[0].is_cuda
            or head_dim != 128
            or patch_size != 2
            or f_patch_size != 1
        ):
            return orig_fwd(x, t, cap_feats, patch_size=patch_size, f_patch_size=f_patch_size, *args, **kwargs)

        bsz = len(x)
        dev = x[0].device
        first_shape = tuple(x[0].shape)
        if len(first_shape) != 4 or first_shape[1] != 1 or any(tuple(xi.shape) != first_shape for xi in x):
            return orig_fwd(x, t, cap_feats, patch_size=patch_size, f_patch_size=f_patch_size)

        c_in, _f_dim, h_lat, w_lat = first_shape
        gh, gw = h_lat // patch_size, w_lat // patch_size
        img_ori_len = gh * gw
        img_pad = (-img_ori_len) % _ZIMAGE_SEQ_MULTI_OF
        img_padded_len = img_ori_len + img_pad

        cap_ori_lens = [int(cf.shape[0]) for cf in cap_feats]
        cap_padded_lens = [
            ((L + _ZIMAGE_SEQ_MULTI_OF - 1) // _ZIMAGE_SEQ_MULTI_OF) * _ZIMAGE_SEQ_MULTI_OF
            for L in cap_ori_lens
        ]
        if len(set(cap_padded_lens)) != 1:
            return orig_fwd(x, t, cap_feats, patch_size=patch_size, f_patch_size=f_patch_size)
        cap_padded_len = cap_padded_lens[0]

        isolated = _is_graph_isolated(x[0])
        if isolated:
            sigma = 0.55
        else:
            # In Z-Image, model input `t = 1.0 - sigma` (`0.0` = pure noise `sigma=1.0`, `1.0` = clean `sigma=0.0`)
            t_model = float(t.detach().flatten()[0].item()) if t.numel() > 0 else 0.0
            sigma = max(0.0, min(1.0, 1.0 - t_model))

        ops = get_ray_ops()
        rk = (gh, gw, cap_padded_len, dev, id(ops))
        hit_rope = rope_cache.get(rk) if not isolated else None
        if hit_rope is not None:
            rope_cache.move_to_end(rk)
            cs_x, cs_cap, cs_uni = hit_rope
        else:
            cap_pos_ids = _zimage_coord_grid((cap_padded_len, 1, 1), (1, 0, 0), dev)
            x_ori_pos_ids = _zimage_coord_grid((1, gh, gw), (cap_padded_len + 1, 0, 0), dev)
            if img_pad > 0:
                pad_pos = torch.zeros((img_pad, 3), dtype=torch.int32, device=dev)
                x_pos_ids = torch.cat([x_ori_pos_ids, pad_pos], dim=0)
            else:
                x_pos_ids = x_ori_pos_ids
            fc_x = dit.rope_embedder(x_pos_ids)
            fc_cap = dit.rope_embedder(cap_pos_ids)
            fc_uni = torch.cat([fc_x, fc_cap], dim=0)
            cs_x = (torch.view_as_real(fc_x) if fc_x.is_complex() else fc_x).reshape(1, img_padded_len, 1, 128).contiguous()
            cs_cap = (torch.view_as_real(fc_cap) if fc_cap.is_complex() else fc_cap).reshape(1, cap_padded_len, 1, 128).contiguous()
            cs_uni = (torch.view_as_real(fc_uni) if fc_uni.is_complex() else fc_uni).reshape(1, img_padded_len + cap_padded_len, 1, 128).contiguous()
            if not isolated:
                rope_cache[rk] = (cs_x, cs_cap, cs_uni)
                if len(rope_cache) > max_lru_slots:
                    rope_cache.popitem(last=False)

        t_scaled = (t.float() * dit.t_scale).to(t.dtype) if t.dtype == torch.float32 else (t.float() * dit.t_scale)
        t_emb = dit.t_embedder(t_scaled)
        embed_key = f"{patch_size}-{f_patch_size}"

        x_patches = []
        for img_t in x:
            p = (
                img_t.view(c_in, 1, 1, gh, patch_size, gw, patch_size)
                .permute(1, 3, 5, 2, 4, 6, 0)
                .reshape(img_ori_len, patch_size * patch_size * c_in)
            )
            if img_pad > 0:
                p = torch.cat([p, p[-1:].expand(img_pad, -1)], dim=0)
            x_patches.append(p)
        x_emb_mod = dit.all_x_embedder[embed_key]
        x_in_dt = resolve_linear_compute_dtype(x_emb_mod, x[0].dtype)
        x_stacked = torch.stack(x_patches, dim=0)
        x_has_f32 = isinstance(x_emb_mod, nn.Module) and any(isinstance(m, RayFP32Linear) for m in x_emb_mod.modules())
        if not x_has_f32 and x_stacked.dtype != x_in_dt:
            x_stacked = x_stacked.to(x_in_dt)
        x_emb = x_emb_mod(x_stacked)
        if img_pad > 0:
            x_emb = x_emb.clone() if (torch.is_grad_enabled() or torch.compiler.is_compiling()) else x_emb
            x_emb[:, img_ori_len:, :] = dit.x_pad_token
        adaln_input = t_emb.type_as(x_emb)

        # Stage 1: Noise Refiner (2 blocks over spatial image tokens)
        topo_x = eng.get_topology(x_emb, img_padded_len, (1, gh, gw), num_sink_tokens=img_pad)
        n_brk_x = topo_x.num_kv_bricks
        for idx in range(n_noise):
            wq_f32, wk_f32, eps_q = _get_qk_weights("noise", idx, noise_refiner[idx], dev, x_emb)
            eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(idx, sigma, n_brk_x, img_ori_len)
            x_emb = _run_block(
                noise_refiner[idx], x_emb, adaln_input,
                wq_f32, wk_f32, eps_q, gh, gw, img_pad, cs_x,
                eff_dense, rh, rw, margin, cap,
            )

        # Stage 2: Context Refiner (2 blocks over caption tokens — independent of x and t!)
        can_cache_ctx = (not isolated) and (not torch.is_grad_enabled())
        ck = None
        hit_ctx = None
        if can_cache_ctx:
            ck = (tuple((int(cf.data_ptr()), int(cf.shape[0]), cf.dtype) for cf in cap_feats), dev, id(ops))
            hit_ctx = ctx_cache.get(ck)
        refs_match = (
            hit_ctx is not None
            and len(hit_ctx[0]) == len(cap_feats)
            and all(r() is cf for r, cf in zip(hit_ctx[0], cap_feats))
        )
        if refs_match:
            ctx_cache.move_to_end(ck)
            cap_emb = hit_ctx[1]
        else:
            cap_padded_list = [
                torch.cat([cf, cf[-1:].expand(cap_padded_len - ori_l, -1)], dim=0)
                if ori_l < cap_padded_len
                else cf
                for cf, ori_l in zip(cap_feats, cap_ori_lens)
            ]
            cap_stacked = torch.stack(cap_padded_list, dim=0)
            cap_dt = resolve_linear_compute_dtype(dit.cap_embedder, x_emb.dtype)
            cap_has_f32 = isinstance(dit.cap_embedder, nn.Module) and any(
                isinstance(m, RayFP32Linear) for m in dit.cap_embedder.modules()
            )
            if not cap_has_f32 and cap_stacked.dtype != cap_dt:
                cap_stacked = cap_stacked.to(cap_dt)
            cap_emb = dit.cap_embedder(cap_stacked)
            if cap_emb.dtype != x_emb.dtype:
                cap_emb = cap_emb.to(x_emb.dtype)
            if any(ori_l < cap_padded_len for ori_l in cap_ori_lens):
                if torch.is_grad_enabled() or torch.compiler.is_compiling():
                    cap_emb = cap_emb.clone()
                for b_i, ori_l in enumerate(cap_ori_lens):
                    if ori_l < cap_padded_len:
                        cap_emb[b_i, ori_l:cap_padded_len, :] = dit.cap_pad_token
            for idx in range(n_ctx):
                wq_f32, wk_f32, eps_q = _get_qk_weights("ctx", idx, ctx_refiner[idx], dev, cap_emb)
                cap_emb = _run_block(
                    ctx_refiner[idx], cap_emb, None,
                    wq_f32, wk_f32, eps_q, 1, cap_padded_len, 0, cs_cap,
                    True, 1, 1, 1.40, 0,
                )
            if can_cache_ctx and ck is not None:
                try:
                    ctx_cache[ck] = ([weakref.ref(cf) for cf in cap_feats], cap_emb)
                    if len(ctx_cache) > max_lru_slots:
                        ctx_cache.popitem(last=False)
                except TypeError:
                    pass

        # Stage 3: Unified Single-Stream Layers (30 blocks over [x_emb, cap_emb] with Suffix-Sun routing)
        unified = torch.cat([x_emb, cap_emb], dim=1)
        del x_emb
        suffix_uni = img_pad + cap_padded_len
        topo_uni = eng.get_topology(
            unified,
            img_padded_len + cap_padded_len,
            (1, gh, gw),
            num_sink_tokens=suffix_uni,
        )
        n_brk_uni = topo_uni.num_kv_bricks

        for idx in range(n_main):
            wq_f32, wk_f32, eps_q = _get_qk_weights("main", idx, main_layers[idx], dev, unified)
            eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(n_noise + idx, sigma, n_brk_uni, img_ori_len)
            unified = _run_block(
                main_layers[idx], unified, adaln_input,
                wq_f32, wk_f32, eps_q, gh, gw, suffix_uni, cs_uni,
                eff_dense, rh, rw, margin, cap,
            )

        out_tokens = dit.all_final_layer[embed_key](unified[:, :img_ori_len, :], adaln_input)
        del unified
        out_list = [
            out_tokens[b_i]
            .view(1, gh, gw, 1, patch_size, patch_size, dit.out_channels)
            .permute(6, 0, 3, 1, 4, 2, 5)
            .reshape(dit.out_channels, 1, h_lat, w_lat)
            for b_i in range(bsz)
        ]
        return out_list, {}

    dit.forward = _ray_zimage_forward
    return eng
