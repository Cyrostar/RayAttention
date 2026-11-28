"""
Plug-and-play Ray Attention adapter for Diffusers `SD3Transformer2DModel` (`SD 3` / `SD 3.5-Large` / `Medium`).

Fuses `norm_q`, `norm_k`, `norm_added_q`, `norm_added_k` + strided `fuse_qkv` views + `[Img, Txt]` pack +
`<D=64>` 2D `(1, 8, 8)` Brick-MMA + `4x4` Multipoles + Lossless Bidirectional Sun Routing + Dual Scatter.
"""

from typing import Any, Dict, Iterable, Optional
import math

import torch
import torch.nn as nn

from ..convrot import project_qkv_convrot
from ..core import RayAttentionEngine, _is_graph_isolated
from ..functional import get_default_engine
from ..scheduler import RayStepScheduler


def _apply_sd3_out(to_out: Any, x: torch.Tensor) -> torch.Tensor:
    if to_out is None:
        return x
    if isinstance(to_out, (nn.ModuleList, nn.Sequential, list, tuple)):
        for sub in to_out:
            x = sub(x)
        return x
    return to_out(x)


def uninstall_sd3_attention(transformer: nn.Module) -> None:
    hook = getattr(transformer, "_ray_attn_sd3_hook", None)
    if hook is not None:
        hook.remove()
        delattr(transformer, "_ray_attn_sd3_hook")
    orig = getattr(transformer, "_ray_attn_sd3_orig_procs", None)
    if orig is not None:
        if hasattr(transformer, "set_attn_processor") and isinstance(orig, dict):
            transformer.set_attn_processor(orig)
        else:
            blocks = getattr(transformer, "transformer_blocks", ())
            for idx, proc in orig:
                if 0 <= idx < len(blocks) and hasattr(blocks[idx], "attn"):
                    attn_m = blocks[idx].attn
                    if hasattr(attn_m, "set_processor"):
                        attn_m.set_processor(proc)
                    else:
                        attn_m.processor = proc
        delattr(transformer, "_ray_attn_sd3_orig_procs")
    if hasattr(transformer, "_ray_attn_scheduler"):
        delattr(transformer, "_ray_attn_scheduler")


def install_sd3_attention(
    transformer: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
) -> RayAttentionEngine:
    """
    Installs Ray Attention processors on a Diffusers `SD3Transformer2DModel` (`preset`: `"Dense"`, `"Quality"`, `"Fast"`, `"Auto"`).
    Compatible with `transformer.fuse_qkv_projections()` and `RayGGUFLinear` (including unaligned `2432` `SD 3.5-Large`).
    Call `uninstall_sd3_attention(transformer)` to restore.
    """
    uninstall_sd3_attention(transformer)
    eng = engine if engine is not None else get_default_engine()
    state: Dict[str, Any] = {"grid_hw": None, "step_sigma": 0.55}

    def _pre_hook(_mod, args, kwargs):
        hs = args[0] if len(args) > 0 else kwargs.get("hidden_states")
        ts = args[3] if len(args) > 3 else kwargs.get("timestep")
        if isinstance(hs, torch.Tensor):
            if hs.ndim == 4:
                p_sz = int(getattr(getattr(_mod, "config", None), "patch_size", getattr(_mod, "patch_size", 2)))
                state["grid_hw"] = (int(hs.shape[-2]) // p_sz, int(hs.shape[-1]) // p_sz)
            elif hs.ndim == 3:
                s_i = int(hs.shape[1])
                side = int(math.isqrt(s_i))
                state["grid_hw"] = (side, max(1, s_i // max(1, side)))
        if isinstance(ts, torch.Tensor) and ts.numel() > 0 and not _is_graph_isolated(ts):
            t_val = float(ts.detach().flatten()[0].item())
            state["step_sigma"] = t_val / 1000.0 if t_val > 1.001 else t_val

    hook_handle = transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    transformer._ray_attn_sd3_hook = hook_handle

    has_diffusers_procs = hasattr(transformer, "attn_processors") and hasattr(transformer, "set_attn_processor")
    blocks = getattr(transformer, "transformer_blocks", ())
    n_blocks = len(blocks) if len(blocks) > 0 else len(getattr(transformer, "attn_processors", ()))
    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_sd3(n_blocks, preset=preset, dense_blocks=dense_blocks)
    )
    transformer._ray_attn_scheduler = sched

    class _RaySD3Processor:
        def __init__(self, block_idx: int, fallback_proc):
            self.block_idx = int(block_idx)
            self.fallback_proc = fallback_proc
            self._w_cache = {}

        def _get_weights(self, attn, dev, ref_tensor: torch.Tensor):
            mods = (
                getattr(attn, "norm_q", None),
                getattr(attn, "norm_k", None),
                getattr(attn, "norm_added_q", None),
                getattr(attn, "norm_added_k", None),
            )
            ws = tuple(
                (getattr(m, "weight", getattr(m, "scale", None)) if m is not None else None)
                for m in mods
            )
            if _is_graph_isolated(ref_tensor) or (
                torch.is_grad_enabled()
                and any((isinstance(w_t, torch.Tensor) and w_t.requires_grad) for w_t in ws)
            ):
                return tuple(
                    (w_t.float() if isinstance(w_t, torch.Tensor) else None)
                    for w_t in ws
                )
            w = self._w_cache.get(dev)
            if w is None:
                w = tuple(
                    (w_t.detach().to(device=dev, dtype=torch.float32).contiguous() if isinstance(w_t, torch.Tensor) else None)
                    for w_t in ws
                )
                self._w_cache[dev] = w
            return w

        def __call__(
            self,
            attn,
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            *args,
            **kwargs,
        ):
            if encoder_hidden_states is None or attention_mask is not None or not hidden_states.is_cuda:
                return self.fallback_proc(attn, hidden_states, encoder_hidden_states, attention_mask, *args, **kwargs)

            b, s_img, _ = hidden_states.shape
            s_txt = int(encoder_hidden_states.shape[1])
            heads = int(attn.heads)
            head_dim = int(hidden_states.shape[-1] // heads)

            q_img, k_img, v_img = (
                attn.project_qkv(hidden_states)
                if callable(getattr(attn, "project_qkv", None))
                else project_qkv_convrot(attn, hidden_states, added=False)
            )
            need_txt_out = not bool(getattr(attn, "context_pre_only", False))
            q_txt, k_txt, v_txt = (
                attn.project_added_qkv(encoder_hidden_states)
                if callable(getattr(attn, "project_added_qkv", None))
                else project_qkv_convrot(attn, encoder_hidden_states, added=True)
            )

            wqi, wki, wqt, wkt = self._get_weights(attn, q_img.device, hidden_states)
            eps = float(getattr(getattr(attn, "norm_q", None), "eps", 1e-6))
            gh_gw = state.get("grid_hw")
            if gh_gw is None or int(gh_gw[0]) * int(gh_gw[1]) != s_img:
                side = int(math.isqrt(s_img))
                gh, gw = side, max(1, s_img // max(1, side))
            else:
                gh, gw = int(gh_gw[0]), int(gh_gw[1])
            sigma = float(state.get("step_sigma", 0.55))

            topo = eng.get_topology(q_img, s_img + s_txt, (1, gh, gw), num_sink_tokens=s_txt)
            n_brk = topo.num_kv_bricks
            eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(self.block_idx, sigma, n_brk, s_img)

            from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

            to_out_m = getattr(attn, "to_out", None)
            to_add_m = getattr(attn, "to_add_out", None)
            if can_fuse_stage_c_fp8_to_out(to_out_m, q_img) and (
                (not need_txt_out) or can_fuse_stage_c_fp8_to_out(to_add_m, q_txt)
            ):
                out_img_f8, sc_img, out_txt_f8, sc_txt, _ = eng.forward_mmdit_joint(
                    q_img, k_img, v_img,
                    q_txt, k_txt, v_txt,
                    grid_hw=(gh, gw),
                    head_dim=head_dim,
                    wq_img=wqi, wk_img=wki, wq_txt=wqt, wk_txt=wkt,
                    eps=eps,
                    need_txt_out=need_txt_out,
                    dense_mode=eff_dense,
                    radius_h=rh, radius_w=rw,
                    sem_margin=margin, max_active_bricks=cap,
                    use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
                    return_fp8=True,
                )
                del q_img, k_img, v_img, q_txt, k_txt, v_txt
                img_proj = forward_to_out_stage_c_fp8_linear(
                    to_out_m, out_img_f8, sc_img, out_dtype=hidden_states.dtype
                )
                if need_txt_out and out_txt_f8 is not None and sc_txt is not None:
                    txt_proj = forward_to_out_stage_c_fp8_linear(
                        to_add_m, out_txt_f8, sc_txt, out_dtype=encoder_hidden_states.dtype
                    )
                else:
                    txt_proj = encoder_hidden_states
                return img_proj, txt_proj

            out_img, out_txt, _ = eng.forward_mmdit_joint(
                q_img, k_img, v_img,
                q_txt, k_txt, v_txt,
                grid_hw=(gh, gw),
                head_dim=head_dim,
                wq_img=wqi, wk_img=wki, wq_txt=wqt, wk_txt=wkt,
                eps=eps,
                need_txt_out=need_txt_out,
                dense_mode=eff_dense,
                radius_h=rh, radius_w=rw,
                sem_margin=margin, max_active_bricks=cap,
                use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
            )

            del q_img, k_img, v_img, q_txt, k_txt, v_txt
            img_flat = out_img.reshape(b, s_img, heads * head_dim)
            img_proj = _apply_sd3_out(getattr(attn, "to_out", None), img_flat)
            if need_txt_out and out_txt is not None:
                txt_flat = out_txt.reshape(b, s_txt, heads * head_dim)
                txt_proj = _apply_sd3_out(getattr(attn, "to_add_out", None), txt_flat)
            else:
                txt_proj = encoder_hidden_states
            return img_proj, txt_proj

    if has_diffusers_procs:
        orig_procs = dict(transformer.attn_processors)
        transformer._ray_attn_sd3_orig_procs = orig_procs
        new_procs = {}
        for name, orig_p in orig_procs.items():
            parts = name.split(".")
            b_idx = int(parts[1]) if (len(parts) > 1 and parts[1].isdigit()) else 0
            new_procs[name] = _RaySD3Processor(b_idx, orig_p)
        transformer.set_attn_processor(new_procs)
    else:
        orig_list = []
        for b_idx, blk in enumerate(blocks):
            attn_m = getattr(blk, "attn", None)
            if attn_m is None:
                continue
            orig_p = getattr(attn_m, "processor", None)
            orig_list.append((b_idx, orig_p))
            proc = _RaySD3Processor(b_idx, orig_p)
            if hasattr(attn_m, "set_processor"):
                attn_m.set_processor(proc)
            else:
                attn_m.processor = proc
        transformer._ray_attn_sd3_orig_procs = orig_list
    return eng
