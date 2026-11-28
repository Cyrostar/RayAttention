"""
Generic Dual-Stream & Hybrid Single-Stream MMDiT Ray Attention processors & installer
for `D = 128` 2D Image DiTs (`FLUX.1-dev` / `FLUX.1-schnell` / `Qwen-Image 1.0`).
"""

from collections import OrderedDict
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import custom_ops
from .._ops import get_ray_ops
from ..convrot import RayFP32Linear, project_qkv_convrot, project_shared_convrot
from ..core import ROPE_INTERLEAVED, ROPE_NONE, RayAttentionEngine, _is_graph_isolated
from ..functional import get_default_engine
from ..gguf import resolve_linear_compute_dtype
from ..scheduler import RayStepScheduler


def _dispatch_qkv(attn_mod: nn.Module, hidden_states: torch.Tensor, *, added: bool = False):
    attr_n = "project_added_qkv" if added else "project_qkv"
    fn = getattr(attn_mod, attr_n, None)
    if callable(fn):
        return fn(hidden_states)
    return project_qkv_convrot(attn_mod, hidden_states, added=added)


def _norm_weight_or_scale(mod: Optional[nn.Module]) -> Optional[torch.Tensor]:
    if mod is None:
        return None
    w = getattr(mod, "weight", None)
    if w is None:
        w = getattr(mod, "scale", None)
    return w if isinstance(w, torch.Tensor) else None


def _apply_out_proj(to_out: Any, x: torch.Tensor) -> torch.Tensor:
    if to_out is None:
        return x
    if isinstance(to_out, (nn.ModuleList, nn.Sequential, list, tuple)):
        for sub in to_out:
            x = sub(x)
        return x
    return to_out(x)


class RayFluxQwenJointProcessor:
    """
    Reusable Dual-Stream `[Img, Txt]` & Single-Stream `[Txt, Img]` attention processor
    for `D = 128` MMDiTs (`FLUX.1` / `FLUX.2` Diffusers / `Qwen-Image 1.0`).
    Accepts optional `(cos, sin)` `[S_tot, 64]` or `[B, S_tot, 1, 64]` rotary embeddings.
    """

    def __init__(
        self,
        preset: str = "Quality",
        adaptive_heads: bool = True,
        engine: Optional[RayAttentionEngine] = None,
        block_idx: int = 0,
        scheduler: Optional[RayStepScheduler] = None,
        state: Optional[Dict[str, Any]] = None,
    ):
        self.preset = preset
        self.adaptive_heads = bool(adaptive_heads)
        self.engine = engine
        self.block_idx = int(block_idx)
        self.scheduler = scheduler
        self.state = state
        self._w_cache: Dict[torch.device, Tuple[Optional[torch.Tensor], ...]] = {}

    def _get_weights(self, attn, dev: torch.device, ref_tensor: torch.Tensor):
        mods = (
            getattr(attn, "norm_q", None),
            getattr(attn, "norm_k", None),
            getattr(attn, "norm_added_q", None),
            getattr(attn, "norm_added_k", None),
        )
        ws = tuple(_norm_weight_or_scale(m) for m in mods)
        if _is_graph_isolated(ref_tensor) or (
            torch.is_grad_enabled() and any((w_t is not None and w_t.requires_grad) for w_t in ws)
        ):
            return tuple((w_t.float() if w_t is not None else None) for w_t in ws)
        w = self._w_cache.get(dev)
        if w is None:
            w = tuple(
                (w_t.detach().to(device=dev, dtype=torch.float32).contiguous() if w_t is not None else None)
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
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
        step_sigma: Optional[float] = None,
    ):
        eng = self.engine if self.engine is not None else get_default_engine()
        b, s_first, _ = hidden_states.shape
        heads = int(attn.heads)
        head_dim = int(hidden_states.shape[-1] // heads)

        if grid_hw is None and self.state is not None:
            grid_hw = self.state.get("grid_hw")
        if step_sigma is None and self.state is not None:
            step_sigma = self.state.get("step_sigma")

        q_img, k_img, v_img = _dispatch_qkv(attn, hidden_states, added=False)
        wqi, wki, wqt, wkt = self._get_weights(attn, q_img.device, hidden_states)
        eps = float(getattr(getattr(attn, "norm_q", None), "eps", 1e-6))

        if encoder_hidden_states is not None:
            s_img = s_first
            s_txt = int(encoder_hidden_states.shape[1])
            if grid_hw is None or int(grid_hw[0]) * int(grid_hw[1]) != s_img:
                side = int(math.isqrt(s_img))
                grid_hw = (side, max(1, s_img // max(1, side)))

            cs_packed = None
            r_mode = ROPE_NONE
            if image_rotary_emb is not None:
                cos_t, sin_t = image_rotary_emb
                if cos_t.ndim == 2:
                    c_half = cos_t[:, 0::2] if cos_t.size(-1) == head_dim else cos_t
                    s_half = sin_t[:, 0::2] if sin_t.size(-1) == head_dim else sin_t
                    c_4d = c_half.unsqueeze(0).unsqueeze(2)
                    s_4d = s_half.unsqueeze(0).unsqueeze(2)
                else:
                    c_4d, s_4d = cos_t, sin_t
                if c_4d.size(1) == s_img + s_txt:
                    c_4d = torch.cat([c_4d[:, s_txt:], c_4d[:, :s_txt]], dim=1)
                    s_4d = torch.cat([s_4d[:, s_txt:], s_4d[:, :s_txt]], dim=1)
                cs_packed = eng.pack_cos_sin(c_4d, s_4d, split_pe=False)
                r_mode = ROPE_INTERLEAVED

            q_txt, k_txt, v_txt = _dispatch_qkv(attn, encoder_hidden_states, added=True)

            if self.scheduler is not None:
                topo = eng.get_topology(q_img, s_img + s_txt, (1, int(grid_hw[0]), int(grid_hw[1])), num_sink_tokens=s_txt)
                eff_dense, _, rh, rw, margin, cap = self.scheduler.resolve_2d(
                    self.block_idx,
                    0.55 if step_sigma is None else float(step_sigma),
                    topo.num_kv_bricks,
                    s_img,
                )
            else:
                eff_dense = self.preset.strip().lower() in ("dense", "densemma", "exact") or (s_img <= 4608)
                rh, rw, margin, cap = None, None, None, None

            from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

            to_out_m = getattr(attn, "to_out", None)
            to_add_m = getattr(attn, "to_add_out", None)
            if can_fuse_stage_c_fp8_to_out(to_out_m, q_img) and can_fuse_stage_c_fp8_to_out(to_add_m, q_txt):
                out_img_f8, sc_img, out_txt_f8, sc_txt, _ = eng.forward_mmdit_joint(
                    q_img, k_img, v_img,
                    q_txt, k_txt, v_txt,
                    grid_hw=grid_hw,
                    head_dim=head_dim,
                    wq_img=wqi, wk_img=wki, wq_txt=wqt, wk_txt=wkt,
                    eps=eps,
                    need_txt_out=True,
                    cos_sin_q=cs_packed,
                    rope_mode=r_mode,
                    dense_mode=eff_dense,
                    step_sigma=None if self.scheduler is not None else step_sigma,
                    radius_h=rh,
                    radius_w=rw,
                    sem_margin=margin,
                    max_active_bricks=cap,
                    adaptive_heads=self.adaptive_heads,
                    return_fp8=True,
                )
                img_proj = forward_to_out_stage_c_fp8_linear(
                    to_out_m, out_img_f8, sc_img, out_dtype=hidden_states.dtype
                )
                txt_proj = forward_to_out_stage_c_fp8_linear(
                    to_add_m, out_txt_f8, sc_txt, out_dtype=encoder_hidden_states.dtype
                )
                return img_proj, txt_proj

            out_img, out_txt, _ = eng.forward_mmdit_joint(
                q_img, k_img, v_img,
                q_txt, k_txt, v_txt,
                grid_hw=grid_hw,
                head_dim=head_dim,
                wq_img=wqi, wk_img=wki, wq_txt=wqt, wk_txt=wkt,
                eps=eps,
                need_txt_out=True,
                cos_sin_q=cs_packed,
                rope_mode=r_mode,
                dense_mode=eff_dense,
                step_sigma=None if self.scheduler is not None else step_sigma,
                radius_h=rh,
                radius_w=rw,
                sem_margin=margin,
                max_active_bricks=cap,
                adaptive_heads=self.adaptive_heads,
            )
            img_proj = _apply_out_proj(getattr(attn, "to_out", None), out_img.reshape(b, s_img, heads * head_dim))
            txt_proj = _apply_out_proj(getattr(attn, "to_add_out", None), out_txt.reshape(b, s_txt, heads * head_dim))
            return img_proj, txt_proj

        # Single-stream block (`[Txt, Img]` when `s_txt > 0` in `self.state`, else pure `Img`)
        s_txt_ss = int(self.state.get("s_txt", 0)) if self.state is not None else 0
        if 0 < s_txt_ss < s_first:
            s_img_ss = s_first - s_txt_ss
            prefix_toks = s_txt_ss
        else:
            s_img_ss = s_first
            prefix_toks = 0

        if grid_hw is None or int(grid_hw[0]) * int(grid_hw[1]) != s_img_ss:
            side = int(math.isqrt(s_img_ss))
            grid_hw = (side, max(1, s_img_ss // max(1, side)))

        cs_packed = None
        r_mode = ROPE_NONE
        if image_rotary_emb is not None:
            cos_t, sin_t = image_rotary_emb
            if cos_t.ndim == 2:
                c_half = cos_t[:, 0::2] if cos_t.size(-1) == head_dim else cos_t
                s_half = sin_t[:, 0::2] if sin_t.size(-1) == head_dim else sin_t
                c_4d = c_half.unsqueeze(0).unsqueeze(2)
                s_4d = s_half.unsqueeze(0).unsqueeze(2)
            else:
                c_4d, s_4d = cos_t, sin_t
            cs_packed = eng.pack_cos_sin(c_4d, s_4d, split_pe=False)
            r_mode = ROPE_INTERLEAVED

        if self.scheduler is not None:
            topo = eng.get_topology(
                q_img,
                s_first,
                (1, int(grid_hw[0]), int(grid_hw[1])),
                num_sink_tokens=-prefix_toks if prefix_toks > 0 else 0,
            )
            eff_dense, _, rh, rw, margin, cap = self.scheduler.resolve_2d(
                self.block_idx,
                0.55 if step_sigma is None else float(step_sigma),
                topo.num_kv_bricks,
                s_img_ss,
            )
        else:
            eff_dense = self.preset.strip().lower() in ("dense", "densemma", "exact") or (s_img_ss <= 4608)
            rh, rw, margin, cap = None, None, None, None

        from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

        to_out_ss = getattr(attn, "to_out", None)
        if can_fuse_stage_c_fp8_to_out(to_out_ss, q_img):
            out_f8, out_sc, _ = eng.forward_single_stream_fused(
                q_img, k_img, v_img,
                grid_hw=grid_hw,
                prefix_tokens=prefix_toks,
                head_dim=head_dim,
                wq=wqi, wk=wki,
                eps=eps,
                cos_sin_q=cs_packed,
                rope_mode=r_mode,
                dense_mode=eff_dense,
                radius_h=rh,
                radius_w=rw,
                sem_margin=margin,
                max_active_bricks=cap,
                adaptive_heads=self.adaptive_heads,
                return_fp8=True,
            )
            return forward_to_out_stage_c_fp8_linear(to_out_ss, out_f8, out_sc, out_dtype=hidden_states.dtype)

        out_single, _ = eng.forward_single_stream_fused(
            q_img, k_img, v_img,
            grid_hw=grid_hw,
            prefix_tokens=prefix_toks,
            head_dim=head_dim,
            wq=wqi, wk=wki,
            eps=eps,
            cos_sin_q=cs_packed,
            rope_mode=r_mode,
            dense_mode=eff_dense,
            radius_h=rh,
            radius_w=rw,
            sem_margin=margin,
            max_active_bricks=cap,
            adaptive_heads=self.adaptive_heads,
        )
        out_flat = out_single.reshape(b, s_first, heads * head_dim)
        return _apply_out_proj(getattr(attn, "to_out", None), out_flat)


def uninstall_flux_attention(dit: nn.Module) -> None:
    """Restores original processors / forward methods on a `FLUX.1` (or Diffusers `FLUX.2`) model."""
    hook = getattr(dit, "_ray_attn_flux_hook", None)
    if hook is not None:
        try:
            hook.remove()
        except Exception:
            pass
        delattr(dit, "_ray_attn_flux_hook")

    orig_procs = getattr(dit, "_ray_attn_flux_orig_procs", None)
    if orig_procs is not None:
        t_blocks = getattr(dit, "transformer_blocks", ())
        s_blocks = getattr(dit, "single_transformer_blocks", ())
        for kind, idx, proc in orig_procs:
            seq = t_blocks if kind == "double" else s_blocks
            if 0 <= idx < len(seq) and hasattr(seq[idx], "attn"):
                attn_m = seq[idx].attn
                if hasattr(attn_m, "set_processor"):
                    attn_m.set_processor(proc)
                else:
                    attn_m.processor = proc
        delattr(dit, "_ray_attn_flux_orig_procs")

    if hasattr(dit, "_ray_attn_flux1_orig_forward"):
        dit.forward = dit._ray_attn_flux1_orig_forward
        delattr(dit, "_ray_attn_flux1_orig_forward")
    for attr in ("_ray_attn_scheduler", "_ray_attn_flux_state", "_ray_attn_engine"):
        if hasattr(dit, attr):
            delattr(dit, attr)


def install_flux_attention(
    dit: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
    compile_grid_hw: Optional[Tuple[int, int]] = None,
) -> RayAttentionEngine:
    """
    Installs Ray Attention on `FLUX.1-dev` / `FLUX.1-schnell` (both Diffusers `FluxTransformer2DModel`
    with `transformer_blocks` + `single_transformer_blocks` and ComfyUI/BFL `Flux` with `double_blocks` +
    `single_blocks` per-block `img_mod` / `txt_mod` / `modulation`).
    """
    uninstall_flux_attention(dit)
    eng = engine if engine is not None else get_default_engine()

    # Path A: Diffusers `FluxTransformer2DModel` (`transformer_blocks` + `single_transformer_blocks`)
    t_blocks = getattr(dit, "transformer_blocks", None)
    if t_blocks is not None and len(t_blocks) > 0:
        s_blocks = getattr(dit, "single_transformer_blocks", ()) or ()
        n_double = len(t_blocks)
        n_single = len(s_blocks)
        sched = (
            scheduler
            if scheduler is not None
            else RayStepScheduler.for_flux2(n_double, n_single, preset=preset, dense_blocks=dense_blocks)
        )
        state: Dict[str, Any] = {
            "grid_hw": compile_grid_hw,
            "s_txt": 0,
            "step_sigma": 0.55,
        }

        def _flux_pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            hs = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            ehs = args[1] if len(args) > 1 else kwargs.get("encoder_hidden_states")
            ts = args[3] if len(args) > 3 else kwargs.get("timestep")
            img_ids = args[4] if len(args) > 4 else kwargs.get("img_ids")
            if isinstance(ehs, torch.Tensor) and ehs.ndim == 3:
                state["s_txt"] = int(ehs.shape[1])
            if compile_grid_hw is not None:
                state["grid_hw"] = (int(compile_grid_hw[0]), int(compile_grid_hw[1]))
            elif isinstance(hs, torch.Tensor) and hs.ndim == 3:
                s_img = int(hs.shape[1])
                if isinstance(img_ids, torch.Tensor) and not _is_graph_isolated(img_ids) and img_ids.numel() >= 3:
                    ids_2d = img_ids[0] if img_ids.ndim == 3 else img_ids
                    gh = int(ids_2d[:, 1].max().item()) + 1
                    gw = int(ids_2d[:, 2].max().item()) + 1
                    if gh * gw == s_img:
                        state["grid_hw"] = (gh, gw)
                    else:
                        side = int(math.isqrt(s_img))
                        state["grid_hw"] = (side, max(1, s_img // max(1, side)))
                else:
                    side = int(math.isqrt(s_img))
                    state["grid_hw"] = (side, max(1, s_img // max(1, side)))
            if isinstance(ts, torch.Tensor) and ts.numel() > 0 and not _is_graph_isolated(ts):
                t_val = float(ts.detach().flatten()[0].item())
                state["step_sigma"] = t_val / 1000.0 if t_val > 1.001 else t_val

        hook = dit.register_forward_pre_hook(_flux_pre_hook, with_kwargs=True)
        orig_procs: List[Tuple[str, int, Any]] = []
        for idx, blk in enumerate(t_blocks):
            attn_m = getattr(blk, "attn", None)
            if attn_m is None:
                continue
            orig_procs.append(("double", idx, getattr(attn_m, "processor", None)))
            proc = RayFluxQwenJointProcessor(
                preset=preset,
                adaptive_heads=adaptive_heads,
                engine=eng,
                block_idx=idx,
                scheduler=sched,
                state=state,
            )
            if hasattr(attn_m, "set_processor"):
                attn_m.set_processor(proc)
            else:
                attn_m.processor = proc

        for s_idx, sblk in enumerate(s_blocks):
            attn_m = getattr(sblk, "attn", None)
            if attn_m is None:
                continue
            orig_procs.append(("single", s_idx, getattr(attn_m, "processor", None)))
            proc = RayFluxQwenJointProcessor(
                preset=preset,
                adaptive_heads=adaptive_heads,
                engine=eng,
                block_idx=n_double + s_idx,
                scheduler=sched,
                state=state,
            )
            if hasattr(attn_m, "set_processor"):
                attn_m.set_processor(proc)
            else:
                attn_m.processor = proc

        dit._ray_attn_flux_hook = hook
        dit._ray_attn_flux_orig_procs = orig_procs
        dit._ray_attn_flux_state = state
        dit._ray_attn_scheduler = sched
        dit._ray_attn_engine = eng
        return eng

    # Path B: ComfyUI / BFL `Flux` (`double_blocks` + `single_blocks` with per-block `img_mod` / `txt_mod` / `modulation`)
    d_blocks = getattr(dit, "double_blocks", ())
    s_blocks = getattr(dit, "single_blocks", ())
    if len(d_blocks) == 0 and len(s_blocks) == 0:
        return eng

    n_double = len(d_blocks)
    n_single = len(s_blocks)
    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_flux2(n_double, n_single, preset=preset, dense_blocks=dense_blocks)
    )
    dit._ray_attn_scheduler = sched
    dit._ray_attn_engine = eng

    double_w_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, ...]] = {}
    single_w_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}
    rope_cache: "OrderedDict[Tuple, Tuple[List, torch.Tensor, torch.Tensor]]" = OrderedDict()

    def _norm_scale(norm_leaf: nn.Module) -> torch.Tensor:
        s = getattr(norm_leaf, "scale", None)
        if s is None:
            s = getattr(norm_leaf, "weight", None)
        return s

    def _get_d_w(idx: int, blk: nn.Module, dev: torch.device):
        s_qi = _norm_scale(blk.img_attn.norm.query_norm)
        s_ki = _norm_scale(blk.img_attn.norm.key_norm)
        s_qt = _norm_scale(blk.txt_attn.norm.query_norm)
        s_kt = _norm_scale(blk.txt_attn.norm.key_norm)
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

    def _get_s_w(idx: int, sblk: nn.Module, dev: torch.device):
        s_q = _norm_scale(sblk.norm.query_norm)
        s_k = _norm_scale(sblk.norm.key_norm)
        if _is_graph_isolated(s_q) or (torch.is_grad_enabled() and (s_q.requires_grad or s_k.requires_grad)):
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

    def _flux1_t_emb(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half
        )
        args = (1000.0 * t.float())[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return emb.to(t.dtype) if torch.is_floating_point(t) else emb

    orig_fwd = dit.forward
    dit._ray_attn_flux1_orig_forward = orig_fwd

    def _ray_flux1_comfy_forward(
        img: torch.Tensor,
        img_ids: torch.Tensor,
        txt: torch.Tensor,
        txt_ids: torch.Tensor,
        timesteps: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        guidance: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        hid = int(getattr(dit, "hidden_size", img.shape[-1]))
        n_heads = int(getattr(dit, "num_heads", max(1, hid // 128)))
        head_dim = hid // n_heads
        if args or kwargs or (not img.is_cuda) or head_dim != 128:
            return orig_fwd(img, img_ids, txt, txt_ids, timesteps, y, guidance, *args, **kwargs)

        bsz, s_img, _ = img.shape
        s_txt = int(txt.shape[1])
        isolated = _is_graph_isolated(img)
        if compile_grid_hw is not None:
            gh, gw = int(compile_grid_hw[0]), int(compile_grid_hw[1])
        elif not isolated and img_ids.ndim >= 2:
            ids_2d = img_ids[0] if img_ids.ndim == 3 else img_ids
            gh = int(ids_2d[:, 1].max().item()) + 1
            gw = int(ids_2d[:, 2].max().item()) + 1
            if gh * gw != s_img:
                side = int(math.isqrt(s_img))
                gh, gw = side, max(1, s_img // max(1, side))
        else:
            side = int(math.isqrt(s_img))
            gh, gw = side, max(1, s_img // max(1, side))

        t_val = 0.55 if isolated else (float(timesteps.detach().flatten()[0].item()) if timesteps.numel() > 0 else 1.0)
        if t_val > 1.001:
            t_val = t_val / 1000.0

        ops = get_ray_ops()
        hit_rope = None
        rk = None
        if not isolated and not torch.is_grad_enabled():
            rk = (gh, gw, s_txt, int(img_ids.data_ptr()), int(txt_ids.data_ptr()), img.device, id(ops))
            hit_rope = rope_cache.get(rk)
            if hit_rope is not None and hit_rope[0][0]() is img_ids and hit_rope[0][1]() is txt_ids:
                rope_cache.move_to_end(rk)
            else:
                hit_rope = None

        if hit_rope is not None:
            _, cs_double, cs_single = hit_rope
        else:
            x_id_in = img_ids[:1] if img_ids.ndim == 3 else img_ids.unsqueeze(0)
            c_id_in = txt_ids[:1] if txt_ids.ndim == 3 else txt_ids.unsqueeze(0)
            pe_x = dit.pe_embedder(x_id_in)
            pe_ctx = dit.pe_embedder(c_id_in)
            pe_double = torch.cat((pe_x, pe_ctx), dim=2).transpose(1, 2).contiguous()
            pe_single = torch.cat((pe_ctx, pe_x), dim=2).transpose(1, 2).contiguous()
            cs_double = custom_ops.pack_ltx_rope(pe_double, False)
            cs_single = custom_ops.pack_ltx_rope(pe_single, False)
            if rk is not None:
                try:
                    rope_cache[rk] = ([weakref.ref(img_ids), weakref.ref(txt_ids)], cs_double, cs_single)
                    if len(rope_cache) > 8:
                        rope_cache.popitem(last=False)
                except TypeError:
                    pass

        img_in_dt = resolve_linear_compute_dtype(dit.img_in, img.dtype)
        img_h = dit.img_in(img if isinstance(dit.img_in, RayFP32Linear) or img.dtype == img_in_dt else img.to(img_in_dt))
        t_in_dt = resolve_linear_compute_dtype(dit.time_in, img_h.dtype)
        t_emb_0 = _flux1_t_emb(timesteps, 256)
        vec = dit.time_in(t_emb_0 if isinstance(dit.time_in, RayFP32Linear) or any(isinstance(m, RayFP32Linear) for m in dit.time_in.modules()) else t_emb_0.to(t_in_dt))
        if getattr(dit, "guidance_in", None) is not None and guidance is not None:
            g_emb_0 = _flux1_t_emb(guidance, 256)
            g_in_dt = resolve_linear_compute_dtype(dit.guidance_in, img_h.dtype)
            vec = vec + dit.guidance_in(g_emb_0 if any(isinstance(m, RayFP32Linear) for m in dit.guidance_in.modules()) else g_emb_0.to(g_in_dt))
        if getattr(dit, "vector_in", None) is not None and y is not None:
            v_in_dt = resolve_linear_compute_dtype(dit.vector_in, img_h.dtype)
            vec = vec + dit.vector_in(y if any(isinstance(m, RayFP32Linear) for m in dit.vector_in.modules()) else y.to(v_in_dt))
        vec = vec.to(img_h.dtype)
        txt_in_dt = resolve_linear_compute_dtype(dit.txt_in, txt.dtype)
        txt_h = dit.txt_in(txt if isinstance(dit.txt_in, RayFP32Linear) or txt.dtype == txt_in_dt else txt.to(txt_in_dt))

        topo = eng.get_topology(img_h, s_img + s_txt, (1, gh, gw), num_sink_tokens=s_txt)
        n_brk = topo.num_kv_bricks

        for b_idx, blk in enumerate(dit.double_blocks):
            _pre_d = getattr(blk, "_ray_block_prefetch_pre", None)
            if _pre_d is not None:
                _pre_d(blk, ())
            img_mod1, img_mod2 = blk.img_mod(vec)
            txt_mod1, txt_mod2 = blk.txt_mod(vec)
            im1_s, im1_sc, im1_g = (img_mod1.shift, img_mod1.scale, img_mod1.gate) if hasattr(img_mod1, "shift") else img_mod1
            im2_s, im2_sc, im2_g = (img_mod2.shift, img_mod2.scale, img_mod2.gate) if hasattr(img_mod2, "shift") else img_mod2
            tm1_s, tm1_sc, tm1_g = (txt_mod1.shift, txt_mod1.scale, txt_mod1.gate) if hasattr(txt_mod1, "shift") else txt_mod1
            tm2_s, tm2_sc, tm2_g = (txt_mod2.shift, txt_mod2.scale, txt_mod2.gate) if hasattr(txt_mod2, "shift") else txt_mod2

            qi, ki, vi = _dispatch_qkv(blk.img_attn, (1 + im1_sc) * blk.img_norm1(img_h) + im1_s)
            qt, kt, vt = _dispatch_qkv(blk.txt_attn, (1 + tm1_sc) * blk.txt_norm1(txt_h) + tm1_s)
            wqi, wki, wqt, wkt = _get_d_w(b_idx, blk, img_h.device)
            eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(b_idx, t_val, n_brk, s_img)
            from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

            if can_fuse_stage_c_fp8_to_out(blk.img_attn.proj, qi) and can_fuse_stage_c_fp8_to_out(
                blk.txt_attn.proj, qt
            ):
                out_img_f8, sc_img, out_txt_f8, sc_txt, _ = eng.forward_mmdit_joint(
                    qi, ki, vi, qt, kt, vt,
                    grid_hw=(gh, gw), head_dim=128,
                    wq_img=wqi, wk_img=wki, wq_txt=wqt, wk_txt=wkt,
                    eps=1e-6, need_txt_out=True,
                    cos_sin_q=cs_double, rope_mode=ROPE_INTERLEAVED,
                    dense_mode=eff_dense, radius_h=rh, radius_w=rw,
                    sem_margin=margin, max_active_bricks=cap,
                    use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
                    return_fp8=True,
                )
                img_proj = forward_to_out_stage_c_fp8_linear(
                    blk.img_attn.proj, out_img_f8, sc_img, out_dtype=img_h.dtype
                )
                txt_proj = forward_to_out_stage_c_fp8_linear(
                    blk.txt_attn.proj, out_txt_f8, sc_txt, out_dtype=txt_h.dtype
                )
                img_h = img_h + im1_g * img_proj
                img_h = img_h + im2_g * blk.img_mlp((1 + im2_sc) * blk.img_norm2(img_h) + im2_s)
                txt_h = txt_h + tm1_g * txt_proj
                txt_h = txt_h + tm2_g * blk.txt_mlp((1 + tm2_sc) * blk.txt_norm2(txt_h) + tm2_s)
                _post_d = getattr(blk, "_ray_block_prefetch_post", None)
                if _post_d is not None:
                    _post_d(blk, (), None)
                continue

            out_img, out_txt, _ = eng.forward_mmdit_joint(
                qi, ki, vi, qt, kt, vt,
                grid_hw=(gh, gw), head_dim=128,
                wq_img=wqi, wk_img=wki, wq_txt=wqt, wk_txt=wkt,
                eps=1e-6, need_txt_out=True,
                cos_sin_q=cs_double, rope_mode=ROPE_INTERLEAVED,
                dense_mode=eff_dense, radius_h=rh, radius_w=rw,
                sem_margin=margin, max_active_bricks=cap,
                use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
            )
            img_h = img_h + im1_g * blk.img_attn.proj(out_img.view(bsz, s_img, hid))
            img_h = img_h + im2_g * blk.img_mlp((1 + im2_sc) * blk.img_norm2(img_h) + im2_s)
            txt_h = txt_h + tm1_g * blk.txt_attn.proj(out_txt.view(bsz, s_txt, hid))
            txt_h = txt_h + tm2_g * blk.txt_mlp((1 + tm2_sc) * blk.txt_norm2(txt_h) + tm2_s)
            _post_d = getattr(blk, "_ray_block_prefetch_post", None)
            if _post_d is not None:
                _post_d(blk, (), None)

        x_seq = torch.cat((txt_h, img_h), dim=1)
        s_tot = s_txt + s_img
        for s_idx, sblk in enumerate(dit.single_blocks):
            _pre_s = getattr(sblk, "_ray_block_prefetch_pre", None)
            if _pre_s is not None:
                _pre_s(sblk, ())
            s_mod = sblk.modulation(vec)
            if isinstance(s_mod, tuple):
                s_mod = s_mod[0]
            ms, msc, mg = (s_mod.shift, s_mod.scale, s_mod.gate) if hasattr(s_mod, "shift") else s_mod
            x_mod = (1 + msc) * sblk.pre_norm(x_seq) + ms
            if callable(getattr(sblk, "project_qkv_mlp", None)):
                q_all, k_all, v_all, mlp = sblk.project_qkv_mlp(x_mod)
            elif hasattr(sblk, "linear1") and callable(sblk.linear1):
                lin1 = sblk.linear1(x_mod)
                q_all, k_all, v_all, mlp = lin1[:, :, :hid], lin1[:, :, hid : 2 * hid], lin1[:, :, 2 * hid : 3 * hid], lin1[:, :, 3 * hid :]
            else:
                s_attn = getattr(sblk, "attn", sblk)
                q_all, k_all, v_all, mlp = project_shared_convrot(
                    x_mod, (s_attn.to_q, s_attn.to_k, s_attn.to_v, sblk.proj_mlp)
                )
            wq, wk = _get_s_w(s_idx, sblk, x_seq.device)
            eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(n_double + s_idx, t_val, n_brk, s_img)
            out_nhd, _ = eng.forward_single_stream_fused(
                q_all, k_all, v_all,
                grid_hw=(gh, gw), prefix_tokens=s_txt, head_dim=128,
                wq=wq, wk=wk, eps=1e-6,
                cos_sin_q=cs_single, rope_mode=ROPE_INTERLEAVED,
                dense_mode=eff_dense, radius_h=rh, radius_w=rw,
                sem_margin=margin, max_active_bricks=cap,
                use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
            )
            mlp_out = sblk.mlp_act(mlp) if hasattr(sblk, "mlp_act") else F.gelu(mlp, approximate="tanh")
            x_seq = x_seq + mg * sblk.linear2(torch.cat((out_nhd.view(bsz, s_tot, hid), mlp_out), dim=2))
            _post_s = getattr(sblk, "_ray_block_prefetch_post", None)
            if _post_s is not None:
                _post_s(sblk, (), None)

        return dit.final_layer(x_seq[:, s_txt:, ...], vec)

    dit.forward = _ray_flux1_comfy_forward
    return eng

