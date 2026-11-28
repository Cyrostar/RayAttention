"""
Core Ray Attention engine classes (`RayBrickTopology`, `RayStreamingSession`, `RayAttentionEngine`).

Framework-agnostic: depends only on `torch` and `ray_attn._ops`.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union
import weakref

import torch
import torch.nn as nn

from ._ops import get_ray_ops
from . import custom_ops

ROPE_NONE = 0
ROPE_SPLIT_HALF = 1
ROPE_INTERLEAVED = 2
ROPE_SPLIT_PARTIAL_96 = 3

ROUTER_DEADZONE_MOMENT = 0
ROUTER_MAX_MARGIN = 1
ROUTER_SOL_ROW_MOMENT = 2

IMP_DENSITY_SPREAD = 0
IMP_CUMULANT_MASS = 1


@dataclass
class RayBrickTopology:
    """Cached 3D `(2, 4, 8)` video or 2D `(1, 8, 8)` image brick + Sun token lookup table."""

    seq_len: int
    grid_t: int
    grid_h: int
    grid_w: int
    num_sink_tokens: int
    device: torch.device
    brick_to_seq: torch.Tensor
    brick_valid_count: torch.Tensor
    brick_coords: torch.Tensor

    @property
    def is_2d(self) -> bool:
        return self.grid_t <= 1

    @property
    def nt(self) -> int:
        return 1 if self.is_2d else ((self.grid_t + 1) // 2)

    @property
    def nh(self) -> int:
        return ((self.grid_h + 7) // 8) if self.is_2d else ((self.grid_h + 3) // 4)

    @property
    def nw(self) -> int:
        return (self.grid_w + 7) // 8

    @property
    def bricks_per_slab(self) -> int:
        return self.nh * self.nw

    @property
    def num_vid_bricks(self) -> int:
        return self.nt * self.nh * self.nw

    @property
    def num_kv_bricks(self) -> int:
        return int(self.brick_valid_count.size(0))

    @property
    def num_q_superbricks(self) -> int:
        return int(self.brick_valid_count.size(0) // 2)


@dataclass
class RayVarlenTopology:
    """Cached packed variable-length (`cu_seqlens`) multi-resolution 2D/3D brick + causal LUT."""

    total_tokens: int
    num_segments: int
    cu_seqlens_tuple: Tuple[int, ...]
    grid_sizes: Tuple[Tuple[int, int, int], ...]
    sink_tokens: Tuple[int, ...]
    causal_block_frames: Tuple[int, ...]
    device: torch.device
    cu_seqlens: torch.Tensor
    brick_to_seq: torch.Tensor
    brick_valid_count: torch.Tensor
    brick_coords: torch.Tensor
    token_causal_qk: Optional[torch.Tensor] = None

    @property
    def any_3d(self) -> bool:
        return any(gt > 1 for gt, _, _ in self.grid_sizes)

    @property
    def num_kv_bricks(self) -> int:
        return int(self.brick_valid_count.size(0))

    @property
    def num_q_superbricks(self) -> int:
        return int(self.brick_valid_count.size(0) // 2)


def build_regional_allow_mask(
    num_regions: int = 32,
    *,
    base_bidirectional: bool = True,
    self_attend: bool = True,
    extra_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    symmetric_extra: bool = False,
    device: Union[str, torch.device] = "cuda",
) -> torch.Tensor:
    """
    Construct a `[num_regions, num_regions]` boolean regional compatibility matrix `allow[r_q, r_k]`.

    Default compositional layout (`base_bidirectional=True, self_attend=True`):
      - Region `0` = Global Base / Shared Background / Global Prompt (`allow[0, :] = True`, `allow[:, 0] = True`).
      - Regions `1 .. num_regions - 1` = Isolated Subjects (`allow[r, r] = True`, `allow[r, r'] = False` for `r != r'`).
    """
    r_cnt = int(num_regions)
    if r_cnt < 1 or r_cnt > 32:
        raise ValueError(f"num_regions must be in 1..32, got {r_cnt}")
    dev = torch.device(device)
    allow = torch.zeros((r_cnt, r_cnt), device=dev, dtype=torch.bool)
    if self_attend:
        idx = torch.arange(r_cnt, device=dev)
        allow[idx, idx] = True
    if base_bidirectional:
        allow[0, :] = True
        allow[:, 0] = True
    if extra_pairs is not None:
        for rq, rk in extra_pairs:
            iq, ik = int(rq), int(rk)
            if not (0 <= iq < r_cnt and 0 <= ik < r_cnt):
                raise ValueError(f"extra_pairs entry ({iq}, {ik}) out of range for num_regions={r_cnt}")
            allow[iq, ik] = True
            if symmetric_extra:
                allow[ik, iq] = True
    return allow


def pack_regional_allow_bits(
    region_allow_mask: Optional[torch.Tensor],
    device: torch.device,
    batch_size: int = 1,
) -> Optional[torch.Tensor]:
    """
    Pack a boolean/numeric `[R, R]` or `[B, R, R]` regional compatibility matrix (`1 <= R <= 32`)
    into a `[1, 32]` or `[B, 32]` `torch.int32` bitmask tensor (`bit r_k` set in row `r_q` iff
    query region `r_q` attends to key region `r_k`). Returns `None` when `region_allow_mask is None`
    (selecting the zero-overhead GPU compositional default).
    """
    if region_allow_mask is None:
        return None
    if region_allow_mask.ndim == 1:
        if int(region_allow_mask.size(0)) != 32:
            raise ValueError(f"1D pre-packed region_allow_mask must have length 32, got {tuple(region_allow_mask.shape)}")
        t = region_allow_mask.to(device=device, dtype=torch.int32).unsqueeze(0).contiguous()
        return t
    if (
        region_allow_mask.ndim == 2
        and region_allow_mask.dtype == torch.int32
        and int(region_allow_mask.size(1)) == 32
        and int(region_allow_mask.size(0)) != 32
    ):
        if int(region_allow_mask.size(0)) not in (1, int(batch_size)):
            raise ValueError(
                f"Pre-packed 2D region_allow_mask must have shape [1, 32] or [B={batch_size}, 32], "
                f"got {tuple(region_allow_mask.shape)}"
            )
        return region_allow_mask.to(device=device, dtype=torch.int32).contiguous()

    if region_allow_mask.ndim not in (2, 3):
        raise ValueError(
            f"region_allow_mask must have shape [R, R] or [B, R, R] (1 <= R <= 32), got {tuple(region_allow_mask.shape)}"
        )
    m = region_allow_mask if region_allow_mask.dtype == torch.bool else (region_allow_mask != 0)
    if m.device != device:
        m = m.to(device)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    b_a, rq, rk = int(m.size(0)), int(m.size(1)), int(m.size(2))
    if rq != rk or rq < 1 or rq > 32:
        raise ValueError(
            f"region_allow_mask must be square [R, R] or [B, R, R] with 1 <= R <= 32, got {tuple(region_allow_mask.shape)}"
        )
    if b_a not in (1, int(batch_size)):
        raise ValueError(f"region_allow_mask batch dim {b_a} must be 1 or batch_size={batch_size}")

    shifts = torch.arange(rk, device=device, dtype=torch.int64)
    weights = torch.where(
        shifts == 31,
        torch.full_like(shifts, -2147483648),
        (1 << torch.clamp(shifts, max=30)),
    ).view(1, 1, rk)
    row_bits = (m.to(torch.int64) * weights).sum(dim=-1)
    if rq < 32:
        pad = torch.zeros((b_a, 32 - rq), device=device, dtype=torch.int64)
        row_bits = torch.cat([row_bits, pad], dim=-1)
    return row_bits.to(torch.int32).contiguous()


def _normalize_region_ids(
    region_ids: Optional[torch.Tensor],
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if region_ids is None:
        return None
    reg = region_ids
    if reg.device != device:
        reg = reg.to(device)
    if reg.ndim == 1:
        if int(reg.size(0)) != int(seq_len):
            raise ValueError(f"1D region_ids length ({int(reg.size(0))}) must match seq_len ({seq_len})")
        reg = reg.unsqueeze(0)
    elif reg.ndim == 2:
        if int(reg.size(1)) != int(seq_len) or int(reg.size(0)) not in (1, int(batch_size)):
            raise ValueError(
                f"2D region_ids shape {tuple(reg.shape)} must be [1, {seq_len}] or [{batch_size}, {seq_len}]"
            )
    else:
        if reg.numel() == int(seq_len):
            reg = reg.reshape(1, int(seq_len))
        elif reg.numel() == int(batch_size) * int(seq_len):
            reg = reg.reshape(int(batch_size), int(seq_len))
        else:
            raise ValueError(
                f"region_ids shape {tuple(reg.shape)} cannot broadcast to [{batch_size}, {seq_len}]"
            )
    if reg.dtype != torch.uint8:
        reg = reg.to(torch.uint8)
    return reg.contiguous()


def _prepare_mmdit_region_ids(
    region_ids: Optional[torch.Tensor],
    img_region_ids: Optional[torch.Tensor],
    txt_region_ids: Optional[torch.Tensor],
    batch_size: int,
    s_img: int,
    s_txt: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if region_ids is not None:
        if img_region_ids is not None or txt_region_ids is not None:
            raise ValueError("Pass either joint `region_ids` or split `img_region_ids` / `txt_region_ids`, not both.")
        return _normalize_region_ids(region_ids, batch_size, s_img + s_txt, device)
    if img_region_ids is None and txt_region_ids is None:
        return None
    ri = (
        _normalize_region_ids(img_region_ids, batch_size, s_img, device)
        if img_region_ids is not None
        else torch.zeros((1, s_img), device=device, dtype=torch.uint8)
    )
    rt = (
        _normalize_region_ids(txt_region_ids, batch_size, s_txt, device)
        if txt_region_ids is not None
        else torch.zeros((1, s_txt), device=device, dtype=torch.uint8)
    )
    b_r = max(int(ri.size(0)), int(rt.size(0)))
    if int(ri.size(0)) != b_r:
        ri = ri.expand(b_r, s_img)
    if int(rt.size(0)) != b_r:
        rt = rt.expand(b_r, s_txt)
    return torch.cat([ri, rt], dim=1).contiguous()


def _infer_varlen_seg_grid(
    seg_len: int,
    grid_spec: Optional[Union[Tuple[int, int], Tuple[int, int, int]]],
    sink_tokens: int,
) -> Tuple[int, int, int]:
    if grid_spec is not None:
        if len(grid_spec) == 2:
            return 1, max(1, int(grid_spec[0])), max(1, int(grid_spec[1]))
        if len(grid_spec) == 3:
            return max(1, int(grid_spec[0])), max(1, int(grid_spec[1])), max(1, int(grid_spec[2]))
        raise ValueError(f"Segment grid_size must be (H, W) or (T, H, W), got {grid_spec}")
    vis = max(1, int(seg_len) - abs(int(sink_tokens)))
    side = int(math.isqrt(vis))
    if side * side == vis:
        return 1, side, side
    for h in range(side, 3, -1):
        if vis % h == 0:
            return 1, h, vis // h
    if int(sink_tokens) <= 0:
        return 1, 8, max(1, (vis + 7) // 8)
    return 1, 1, vis


def _resolve_causal_args(
    topo: RayBrickTopology,
    causal_t: bool = False,
    causal_block_frames: int = 0,
) -> Tuple[int, int, int]:
    """
    Resolve `(causal_span, causal_prefix, causal_vid_end)` for 3D causal / block-causal temporal masking.
    When `causal_block_frames > 0`, uses block size `B_f = causal_block_frames` (`floor(t_k / B_f) <= floor(t_q / B_f)`).
    Otherwise when `causal_t=True`, uses strict frame-causal `B_f = 1` (`t_k <= t_q`).
    Returns `(0, 0, 0)` when causal masking is disabled or `topo.grid_t <= 1`.
    """
    bf_req = int(causal_block_frames)
    if (not bool(causal_t)) and bf_req <= 0:
        return 0, 0, 0
    if topo.grid_t <= 1:
        return 0, 0, 0
    bf = bf_req if bf_req > 0 else 1
    prefix = (-int(topo.num_sink_tokens)) if int(topo.num_sink_tokens) < 0 else 0
    spatial = int(topo.grid_h) * int(topo.grid_w)
    vid_end = prefix + int(topo.grid_t) * spatial
    span = bf * spatial
    return int(span), int(prefix), int(vid_end)


class RayStreamingSession:
    """
    Out-of-Core Windowed Halo + Global 2-Tier Multipole Streaming Session (`100K – 300K+` tokens).

    Streams temporal slabs from pinned CPU RAM (or GPU slabs) using compact global 2-Tier
    Barnes-Hut multipole summaries (`~155 MB` at `201,600` tokens across `32` heads) plus a
    sliding local fine-brick Halo pool.
    """

    def __init__(
        self,
        topo: RayBrickTopology,
        batch_size: int,
        h_q: int,
        h_kv: int,
        head_dim: int = 128,
        sm_scale: Optional[float] = None,
        smooth_k: bool = True,
        mid_mp_slabs: int = 4,
        causal_t: bool = False,
        causal_block_frames: int = 0,
        qk_fp8: bool = False,
        pv_fp4: bool = False,
        nvfp4: bool = False,
    ):
        self.ops = get_ray_ops()
        self.topo = topo
        self.batch_size = int(batch_size)
        self.h_q = int(h_q)
        self.h_kv = int(h_kv)
        self.head_dim = int(head_dim)
        self.total_hq = self.batch_size * self.h_q
        self.total_hkv = self.batch_size * self.h_kv
        self.seq_len = topo.seq_len
        self.sm_scale = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(self.head_dim)))
        self.causal_span, self.causal_prefix, self.causal_vid_end = _resolve_causal_args(
            topo, causal_t=causal_t, causal_block_frames=causal_block_frames
        )
        self.smooth_k = False if self.causal_span > 0 else bool(smooth_k)
        self.mid_mp_slabs = int(mid_mp_slabs)
        self.qk_fp8 = bool(qk_fp8)
        self.pv_fp4 = bool(pv_fp4)
        self.nvfp4 = bool(nvfp4)

        n_brk = topo.num_kv_bricks
        self.use_macro = (n_brk >= 384 and self.mid_mp_slabs > 0)
        self.num_macro_groups = ((n_brk + 15) // 16) if self.use_macro else 0
        self.mp_stride_bricks = n_brk + self.num_macro_groups

        dev = topo.device
        dev_idx = dev.index if dev.index is not None else 0
        eff_qmode = int(self.ops.resolve_quant_mode(int(dev_idx), bool(self.qk_fp8), bool(self.pv_fp4), bool(self.nvfp4)))
        v_mp_elem_bytes = 2 if eff_qmode == 4 else 1
        self.k_sum_accum = torch.zeros((self.total_hkv, self.head_dim), device=dev, dtype=torch.float32)
        self.v_max_accum = torch.full((self.total_hkv, self.head_dim), 1e-6, device=dev, dtype=torch.float32)
        self.mu_K = torch.zeros((self.total_hkv, self.head_dim), device=dev, dtype=torch.float32)
        self.v_scale = torch.zeros((self.total_hkv, self.head_dim), device=dev, dtype=torch.float32)

        self.K_bar = torch.zeros((self.total_hkv, n_brk, self.head_dim), device=dev, dtype=torch.float16)
        self.K_mp_int8 = torch.zeros(
            (self.total_hkv, self.mp_stride_bricks * 4, self.head_dim), device=dev, dtype=torch.int8
        )
        self.V_mp_fp8 = torch.zeros(
            (self.total_hkv, self.mp_stride_bricks * 4, self.head_dim * v_mp_elem_bytes), device=dev, dtype=torch.uint8
        )
        self.mp_meta = torch.zeros((self.total_hkv, self.mp_stride_bricks * 4, 4), device=dev, dtype=torch.float32)

    @property
    def global_state_megabytes(self) -> float:
        tensors = (self.mu_K, self.v_scale, self.K_bar, self.K_mp_int8, self.V_mp_fp8, self.mp_meta)
        return sum(t.numel() * t.element_size() for t in tensors) / (1024.0 * 1024.0)

    @property
    def prefix_sink(self) -> int:
        return (-self.topo.num_sink_tokens) if self.topo.num_sink_tokens < 0 else 0

    def slab_seq_range(self, slab_start: int, slab_count: int) -> Tuple[int, int]:
        frame_tokens = self.topo.grid_h * self.topo.grid_w
        bt = 1 if self.topo.is_2d else 2
        f0 = max(0, min(self.topo.grid_t, int(slab_start) * bt))
        f1 = max(f0, min(self.topo.grid_t, int(slab_start + slab_count) * bt))
        return self.prefix_sink + f0 * frame_tokens, self.prefix_sink + f1 * frame_tokens

    def accumulate_kv_slab_stats(self, k_slab: torch.Tensor, v_slab: torch.Tensor) -> None:
        self.ops.stream_accum_kv_stats(k_slab, v_slab, self.k_sum_accum, self.v_max_accum, self.smooth_k)

    def finalize_kv_stats(self, total_seq_len: Optional[int] = None) -> None:
        tot_s = int(total_seq_len) if total_seq_len is not None else self.seq_len
        self.ops.stream_finalize_kv_stats(
            self.k_sum_accum, self.v_max_accum, self.mu_K, self.v_scale, tot_s, self.smooth_k
        )

    def ingest_kv_slab(
        self,
        k_slab: torch.Tensor,
        v_slab: torch.Tensor,
        slab_start: int,
        slab_count: int,
    ) -> None:
        bps = self.topo.bricks_per_slab
        brk_start = int(slab_start) * bps
        brk_count = min(self.topo.num_vid_bricks - brk_start, int(slab_count) * bps)
        if brk_count <= 0:
            return
        seq_start, _ = self.slab_seq_range(slab_start, slab_count)
        self.ops.stream_ingest_kv_multipoles(
            k_slab,
            v_slab,
            self.topo.brick_to_seq,
            self.topo.brick_valid_count,
            self.mu_K,
            self.v_scale,
            self.K_bar,
            self.K_mp_int8,
            self.V_mp_fp8,
            self.mp_meta,
            self.sm_scale,
            brk_start,
            brk_count,
            seq_start,
            self.mp_stride_bricks,
            self.qk_fp8,
            self.pv_fp4,
            self.nvfp4,
        )

    def ingest_sun_kv(self, k_sun: torch.Tensor, v_sun: torch.Tensor, sun_seq_offset: int) -> None:
        sun_brk_start = self.topo.num_vid_bricks
        sun_brk_count = self.topo.num_kv_bricks - sun_brk_start
        if sun_brk_count <= 0 or k_sun.numel() == 0:
            return
        self.ops.stream_ingest_kv_multipoles(
            k_sun,
            v_sun,
            self.topo.brick_to_seq,
            self.topo.brick_valid_count,
            self.mu_K,
            self.v_scale,
            self.K_bar,
            self.K_mp_int8,
            self.V_mp_fp8,
            self.mp_meta,
            self.sm_scale,
            sun_brk_start,
            sun_brk_count,
            int(sun_seq_offset),
            self.mp_stride_bricks,
            self.qk_fp8,
            self.pv_fp4,
            self.nvfp4,
        )

    def build_macro_multipoles(self) -> None:
        if self.use_macro and self.num_macro_groups > 0:
            self.ops.stream_build_macro_multipoles(
                self.K_mp_int8,
                self.V_mp_fp8,
                self.mp_meta,
                self.total_hkv,
                self.topo.num_kv_bricks,
                self.num_macro_groups,
                self.mp_stride_bricks,
                self.qk_fp8,
                self.pv_fp4,
                self.nvfp4,
            )

    def attend_window(
        self,
        q_win: torch.Tensor,
        k_halo: torch.Tensor,
        v_halo: torch.Tensor,
        q_slab_start: int,
        q_slab_count: int,
        halo_slab_start: int,
        halo_slab_count: int,
        k_sun: Optional[torch.Tensor] = None,
        v_sun: Optional[torch.Tensor] = None,
        sun_seq_offset: int = 0,
        gate_logits_win: Optional[torch.Tensor] = None,
        radius_t: int = 1,
        radius_h: int = 1,
        radius_w: int = 1,
        sem_margin: float = 1.4,
        max_active_bricks: int = 160,
        adaptive_heads: bool = True,
        keep_temporal_anchors: bool = True,
    ) -> torch.Tensor:
        bps = self.topo.bricks_per_slab
        q_brk_start = int(q_slab_start) * bps
        q_brk_end = min(self.topo.num_vid_bricks, int(q_slab_start + q_slab_count) * bps)
        if q_brk_start % 2 != 0:
            raise ValueError(f"q_brk_start ({q_brk_start}) must be even so query super-bricks align cleanly.")
        m_sb_start = q_brk_start // 2

        include_trailing_sun = (
            q_brk_end == self.topo.num_vid_bricks
            and (q_brk_end % 2 == 1)
            and self.topo.num_kv_bricks > self.topo.num_vid_bricks
        )
        if include_trailing_sun:
            m_sb_win_total = self.topo.num_q_superbricks - m_sb_start
            q_seq_start, _ = self.slab_seq_range(q_slab_start, q_slab_count)
        else:
            if q_brk_end % 2 != 0:
                raise ValueError(f"q_brk_end ({q_brk_end}) must be even unless paired with trailing Sun bricks.")
            m_sb_win_total = (q_brk_end - q_brk_start) // 2
            q_seq_start, _ = self.slab_seq_range(q_slab_start, q_slab_count)

        halo_brk_start = max(0, int(halo_slab_start) * bps)
        halo_brk_end = min(self.topo.num_vid_bricks, int(halo_slab_start + halo_slab_count) * bps)
        halo_seq_start, _ = self.slab_seq_range(halo_slab_start, halo_slab_count)

        return self.ops.stream_attend_halo_window(
            q_win,
            k_halo,
            v_halo,
            self.topo.brick_to_seq,
            self.topo.brick_valid_count,
            self.topo.brick_coords,
            self.mu_K,
            self.v_scale,
            self.K_bar,
            self.K_mp_int8,
            self.V_mp_fp8,
            self.mp_meta,
            self.mp_stride_bricks,
            k_sun,
            v_sun,
            gate_logits_win,
            self.seq_len,
            q_seq_start,
            halo_seq_start,
            int(sun_seq_offset),
            m_sb_start,
            m_sb_win_total,
            halo_brk_start,
            halo_brk_end,
            self.topo.num_vid_bricks,
            self.sm_scale,
            self.mid_mp_slabs if self.use_macro else 0,
            bool(adaptive_heads),
            int(radius_t),
            int(radius_h),
            int(radius_w),
            float(sem_margin),
            int(max_active_bricks),
            bool(keep_temporal_anchors),
            int(self.causal_span),
            int(self.causal_prefix),
            int(self.causal_vid_end),
            bool(self.qk_fp8),
            bool(self.pv_fp4),
            bool(self.nvfp4),
        )

    def attend_sun_window(
        self,
        q_sun: torch.Tensor,
        k_halo: torch.Tensor,
        v_halo: torch.Tensor,
        halo_slab_start: int,
        halo_slab_count: int,
        k_sun: torch.Tensor,
        v_sun: torch.Tensor,
        sun_seq_offset: int,
        gate_logits_sun: Optional[torch.Tensor] = None,
        sem_margin: float = 1.4,
        max_active_bricks: int = 160,
        adaptive_heads: bool = True,
    ) -> torch.Tensor:
        num_vid = self.topo.num_vid_bricks
        if num_vid % 2 != 0:
            raise ValueError("Standalone attend_sun_window requires even num_vid_bricks.")
        m_sb_start = num_vid // 2
        m_sb_win_total = (self.topo.num_kv_bricks - num_vid) // 2
        bps = self.topo.bricks_per_slab
        halo_seq_start, _ = self.slab_seq_range(halo_slab_start, halo_slab_count)
        halo_brk_start = max(0, int(halo_slab_start) * bps)
        halo_brk_end = min(num_vid, int(halo_slab_start + halo_slab_count) * bps)

        return self.ops.stream_attend_halo_window(
            q_sun,
            k_halo,
            v_halo,
            self.topo.brick_to_seq,
            self.topo.brick_valid_count,
            self.topo.brick_coords,
            self.mu_K,
            self.v_scale,
            self.K_bar,
            self.K_mp_int8,
            self.V_mp_fp8,
            self.mp_meta,
            self.mp_stride_bricks,
            k_sun,
            v_sun,
            gate_logits_sun,
            self.seq_len,
            int(sun_seq_offset),
            halo_seq_start,
            int(sun_seq_offset),
            m_sb_start,
            m_sb_win_total,
            halo_brk_start,
            halo_brk_end,
            num_vid,
            self.sm_scale,
            self.mid_mp_slabs if self.use_macro else 0,
            bool(adaptive_heads),
            1,
            1,
            1,
            float(sem_margin),
            int(max_active_bricks),
            True,
            int(self.causal_span),
            int(self.causal_prefix),
            int(self.causal_vid_end),
            bool(self.qk_fp8),
            bool(self.pv_fp4),
            bool(self.nvfp4),
        )

    def close(self) -> None:
        self.k_sum_accum = None
        self.v_max_accum = None
        self.mu_K = None
        self.v_scale = None
        self.K_bar = None
        self.K_mp_int8 = None
        self.V_mp_fp8 = None
        self.mp_meta = None


def _is_graph_isolated(t: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return True
    return bool(t.is_cuda and torch.cuda.is_current_stream_capturing())


class RayAttentionEngine(nn.Module):
    """
    Stateful Ray Attention engine managing cached 2D/3D brick topologies, step-cached RoPE tables,
    and unified Video / Dual-Stream MMDiT / Single-Stream GQA / Out-of-Core Streaming execution.
    """

    def __init__(
        self,
        radius_t: int = 1,
        radius_h: int = 1,
        radius_w: int = 1,
        sem_margin: float = 1.4,
        max_active_bricks: int = 0,
        smooth_k: bool = True,
        use_multipole: bool = True,
        keep_temporal_anchors: bool = True,
        adaptive_heads: bool = True,
        mid_mp_slabs: int = 4,
        q_win_sb: int = 128,
        causal_t: bool = False,
        causal_block_frames: int = 0,
        qk_fp8: bool = False,
        bwd_fp8: bool = False,
        pv_fp4: bool = False,
        nvfp4: bool = False,
    ):
        super().__init__()
        self.radius_t = int(radius_t)
        self.radius_h = int(radius_h)
        self.radius_w = int(radius_w)
        self.sem_margin = float(sem_margin)
        self.max_active_bricks = int(max_active_bricks)
        self.smooth_k = bool(smooth_k)
        self.use_multipole = bool(use_multipole)
        self.keep_temporal_anchors = bool(keep_temporal_anchors)
        self.adaptive_heads = bool(adaptive_heads)
        self.mid_mp_slabs = int(mid_mp_slabs)
        self.q_win_sb = int(q_win_sb)
        self.causal_t = bool(causal_t)
        self.causal_block_frames = int(causal_block_frames)
        self.qk_fp8 = bool(qk_fp8)
        self.bwd_fp8 = bool(bwd_fp8)
        self.pv_fp4 = bool(pv_fp4)
        self.nvfp4 = bool(nvfp4)
        self._lut_cache: Dict[Tuple[int, int, int, int, int, int], RayBrickTopology] = {}
        self._varlen_cache: Dict[Tuple, RayVarlenTopology] = {}
        self._rope_cache_ref = None
        self._rope_cache_key: Optional[Tuple] = None
        self._rope_cache_val: Optional[torch.Tensor] = None
        self.last_lse: Optional[torch.Tensor] = None

    def clear_cache(self) -> None:
        self._lut_cache.clear()
        self._varlen_cache.clear()
        self._rope_cache_ref = None
        self._rope_cache_key = None
        self._rope_cache_val = None
        self.last_lse = None

    def release_workspace(self) -> None:
        from ._ops import release_loaded_workspace

        self.clear_cache()
        release_loaded_workspace()

    def get_topology(
        self,
        ref_tensor: torch.Tensor,
        seq_len: int,
        grid_size: Tuple[int, int, int],
        num_sink_tokens: int = 0,
    ) -> RayBrickTopology:
        gt, gh, gw = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        isolated = _is_graph_isolated(ref_tensor)
        dev_idx = ref_tensor.device.index if ref_tensor.device.index is not None else 0
        key = (int(seq_len), gt, gh, gw, int(num_sink_tokens), dev_idx)
        if not isolated:
            cached = self._lut_cache.get(key)
            if cached is not None:
                if (not torch.is_inference_mode_enabled()) and cached.brick_to_seq.is_inference():
                    cached = RayBrickTopology(
                        seq_len=cached.seq_len,
                        grid_t=cached.grid_t,
                        grid_h=cached.grid_h,
                        grid_w=cached.grid_w,
                        num_sink_tokens=cached.num_sink_tokens,
                        device=cached.device,
                        brick_to_seq=cached.brick_to_seq.clone(),
                        brick_valid_count=cached.brick_valid_count.clone(),
                        brick_coords=cached.brick_coords.clone(),
                    )
                    self._lut_cache[key] = cached
                return cached

        b2s, bvalid, bcoords = custom_ops.build_3d_brick_lut(
            ref_tensor, int(seq_len), gt, gh, gw, int(num_sink_tokens)
        )
        topo = RayBrickTopology(
            seq_len=int(seq_len),
            grid_t=gt,
            grid_h=gh,
            grid_w=gw,
            num_sink_tokens=int(num_sink_tokens),
            device=ref_tensor.device,
            brick_to_seq=b2s,
            brick_valid_count=bvalid,
            brick_coords=bcoords,
        )
        if not isolated:
            self._lut_cache[key] = topo
        return topo

    def get_varlen_topology(
        self,
        ref_tensor: torch.Tensor,
        cu_seqlens: Union[Sequence[int], torch.Tensor],
        grid_sizes: Optional[Sequence[Optional[Union[Tuple[int, int], Tuple[int, int, int]]]]] = None,
        num_sink_tokens: Union[int, Sequence[int]] = 0,
        causal_t: Union[bool, Sequence[bool]] = False,
        causal_block_frames: Union[int, Sequence[int]] = 0,
    ) -> RayVarlenTopology:
        if isinstance(cu_seqlens, torch.Tensor):
            cu_list = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        else:
            cu_list = [int(x) for x in cu_seqlens]
        if len(cu_list) < 2 or cu_list[0] != 0:
            raise ValueError(f"cu_seqlens must have length >= 2 starting at 0, got {cu_list}")
        for idx in range(len(cu_list) - 1):
            if cu_list[idx + 1] < cu_list[idx]:
                raise ValueError(f"cu_seqlens must be non-decreasing, got {cu_list}")

        num_segs = len(cu_list) - 1
        total_tokens = int(cu_list[-1])

        if isinstance(num_sink_tokens, int):
            sinks_list = [int(num_sink_tokens)] * num_segs
        else:
            sinks_list = [int(x) for x in num_sink_tokens]
            if len(sinks_list) != num_segs:
                raise ValueError(f"num_sink_tokens sequence length ({len(sinks_list)}) must match num_segments ({num_segs})")

        if grid_sizes is None:
            raw_grids = [None] * num_segs
        else:
            raw_grids = list(grid_sizes)
            if len(raw_grids) != num_segs:
                raise ValueError(f"grid_sizes length ({len(raw_grids)}) must match num_segments ({num_segs})")

        norm_grids: List[Tuple[int, int, int]] = []
        for i in range(num_segs):
            seg_len = cu_list[i + 1] - cu_list[i]
            norm_grids.append(_infer_varlen_seg_grid(seg_len, raw_grids[i], sinks_list[i]))

        if isinstance(causal_t, bool):
            ct_list = [bool(causal_t)] * num_segs
        else:
            ct_list = [bool(x) for x in causal_t]
            if len(ct_list) != num_segs:
                raise ValueError(f"causal_t sequence length ({len(ct_list)}) must match num_segments ({num_segs})")

        if isinstance(causal_block_frames, int):
            cbf_list = [int(causal_block_frames)] * num_segs
        else:
            cbf_list = [int(x) for x in causal_block_frames]
            if len(cbf_list) != num_segs:
                raise ValueError(f"causal_block_frames sequence length ({len(cbf_list)}) must match num_segments ({num_segs})")

        eff_cblk: List[int] = []
        for i in range(num_segs):
            gt = norm_grids[i][0]
            if gt <= 1:
                eff_cblk.append(0)
            elif cbf_list[i] > 0:
                eff_cblk.append(cbf_list[i])
            elif ct_list[i]:
                eff_cblk.append(1)
            else:
                eff_cblk.append(0)

        cu_tup = tuple(cu_list)
        grid_tup = tuple(norm_grids)
        sink_tup = tuple(sinks_list)
        cblk_tup = tuple(eff_cblk)

        isolated = _is_graph_isolated(ref_tensor)
        dev_idx = ref_tensor.device.index if ref_tensor.device.index is not None else 0
        cache_key = (cu_tup, grid_tup, sink_tup, cblk_tup, dev_idx)
        if not isolated:
            cached = self._varlen_cache.get(cache_key)
            if cached is not None:
                if (not torch.is_inference_mode_enabled()) and cached.brick_to_seq.is_inference():
                    cached = RayVarlenTopology(
                        total_tokens=cached.total_tokens,
                        num_segments=cached.num_segments,
                        cu_seqlens_tuple=cached.cu_seqlens_tuple,
                        grid_sizes=cached.grid_sizes,
                        sink_tokens=cached.sink_tokens,
                        causal_block_frames=cached.causal_block_frames,
                        device=cached.device,
                        cu_seqlens=cached.cu_seqlens.clone(),
                        brick_to_seq=cached.brick_to_seq.clone(),
                        brick_valid_count=cached.brick_valid_count.clone(),
                        brick_coords=cached.brick_coords.clone(),
                        token_causal_qk=(cached.token_causal_qk.clone() if cached.token_causal_qk is not None else None),
                    )
                    self._varlen_cache[cache_key] = cached
                return cached

        even_counts: List[int] = []
        seg_grid_rows: List[List[int]] = []
        for i in range(num_segs):
            seg_len = cu_list[i + 1] - cu_list[i]
            gt, gh, gw = norm_grids[i]
            sink = sinks_list[i]
            seg_grid_rows.append([gt, gh, gw, sink])
            if seg_len <= 0:
                even_counts.append(0)
                continue
            is_2d = gt <= 1
            bt = 1 if is_2d else 2
            bh = 8 if is_2d else 4
            bw = 8
            nt = (gt + bt - 1) // bt
            nh = (gh + bh - 1) // bh
            nw = (gw + bw - 1) // bw
            num_vid = nt * nh * nw
            pref = (-sink) if sink < 0 else 0
            vid_end = pref + gt * gh * gw
            suff = max(0, seg_len - vid_end)
            num_sun = (pref + suff + 63) // 64
            raw_i = max(2, num_vid + num_sun)
            even_counts.append((raw_i + 1) & ~1)

        sum_even = sum(even_counts)
        align16 = sum_even >= 384
        seg_offsets = [0]
        for ev in even_counts:
            span_b = (((ev + 15) & ~15) if align16 else ev) if ev > 0 else 0
            seg_offsets.append(seg_offsets[-1] + span_b)
        num_kv_bricks = max(2, seg_offsets[-1])

        dev = ref_tensor.device
        cu_gpu = torch.tensor(cu_list, device=dev, dtype=torch.int32)
        sg_gpu = torch.tensor(seg_grid_rows, device=dev, dtype=torch.int32)
        sbo_gpu = torch.tensor(seg_offsets, device=dev, dtype=torch.int32)

        b2s, bvalid, bcoords = custom_ops.build_varlen_brick_lut(
            ref_tensor, cu_gpu, sg_gpu, sbo_gpu, int(num_kv_bricks)
        )

        tok_cblk = None
        if any(x > 0 for x in eff_cblk) and total_tokens > 0:
            cf_gpu = torch.tensor(eff_cblk, device=dev, dtype=torch.int32)
            tok_cblk = custom_ops.build_varlen_token_causal(
                ref_tensor, cu_gpu, sg_gpu, cf_gpu, int(total_tokens)
            )

        vtopo = RayVarlenTopology(
            total_tokens=total_tokens,
            num_segments=num_segs,
            cu_seqlens_tuple=cu_tup,
            grid_sizes=grid_tup,
            sink_tokens=sink_tup,
            causal_block_frames=cblk_tup,
            device=dev,
            cu_seqlens=cu_gpu,
            brick_to_seq=b2s,
            brick_valid_count=bvalid,
            brick_coords=bcoords,
            token_causal_qk=tok_cblk,
        )
        if not isolated:
            self._varlen_cache[cache_key] = vtopo
        return vtopo

    def create_streaming_session(
        self,
        batch_size: int,
        seq_len: int,
        h_q: int,
        h_kv: int,
        grid_size: Tuple[int, int, int],
        head_dim: int = 128,
        num_sink_tokens: int = 0,
        device: Union[str, torch.device] = "cuda",
        sm_scale: Optional[float] = None,
        smooth_k: Optional[bool] = None,
        mid_mp_slabs: Optional[int] = None,
        causal_t: Optional[bool] = None,
        causal_block_frames: Optional[int] = None,
        qk_fp8: Optional[bool] = None,
        pv_fp4: Optional[bool] = None,
        nvfp4: Optional[bool] = None,
    ) -> RayStreamingSession:
        dev = torch.device(device)
        ref = torch.empty((1,), device=dev, dtype=torch.int32)
        topo = self.get_topology(ref, seq_len, grid_size, num_sink_tokens=num_sink_tokens)
        eff_ct = self.causal_t if causal_t is None else bool(causal_t)
        eff_cbf = self.causal_block_frames if causal_block_frames is None else int(causal_block_frames)
        eff_qk_fp8 = self.qk_fp8 if qk_fp8 is None else bool(qk_fp8)
        eff_pv_fp4 = self.pv_fp4 if pv_fp4 is None else bool(pv_fp4)
        eff_nvfp4 = self.nvfp4 if nvfp4 is None else bool(nvfp4)
        return RayStreamingSession(
            topo=topo,
            batch_size=batch_size,
            h_q=h_q,
            h_kv=h_kv,
            head_dim=head_dim,
            sm_scale=sm_scale,
            smooth_k=self.smooth_k if smooth_k is None else bool(smooth_k),
            mid_mp_slabs=self.mid_mp_slabs if mid_mp_slabs is None else int(mid_mp_slabs),
            causal_t=eff_ct,
            causal_block_frames=eff_cbf,
            qk_fp8=eff_qk_fp8,
            pv_fp4=eff_pv_fp4,
            nvfp4=eff_nvfp4,
        )

    def pack_cos_sin(self, cos_in: torch.Tensor, sin_in: torch.Tensor, split_pe: bool = True) -> torch.Tensor:
        return custom_ops.pack_cos_sin(cos_in, sin_in, bool(split_pe))

    def pack_rot_matrix_cached(self, rot_matrix: torch.Tensor, split_pe: bool = True) -> torch.Tensor:
        if _is_graph_isolated(rot_matrix):
            return custom_ops.pack_ltx_rope(rot_matrix, bool(split_pe))
        key = (int(rot_matrix.data_ptr()), tuple(rot_matrix.shape), bool(split_pe))
        if (
            self._rope_cache_ref is not None
            and self._rope_cache_ref() is rot_matrix
            and self._rope_cache_key == key
            and self._rope_cache_val is not None
        ):
            return self._rope_cache_val
        packed = custom_ops.pack_ltx_rope(rot_matrix, bool(split_pe))
        try:
            self._rope_cache_ref = weakref.ref(rot_matrix)
        except TypeError:
            self._rope_cache_ref = None
        self._rope_cache_key = key
        self._rope_cache_val = packed
        return packed

    # Alias preserved for backward compatibility
    pack_ltx_rope_cached = pack_rot_matrix_cached

    def forward_nhd(
        self,
        q_nhd: torch.Tensor,
        k_nhd: torch.Tensor,
        v_nhd: torch.Tensor,
        grid_size: Tuple[int, int, int],
        num_sink_tokens: int = 0,
        sm_scale: Optional[float] = None,
        dense_mode: bool = False,
        step_sigma: Optional[float] = None,
        radius_t: Optional[int] = None,
        radius_h: Optional[int] = None,
        radius_w: Optional[int] = None,
        sem_margin: Optional[float] = None,
        max_active_bricks: Optional[int] = None,
        use_multipole: Optional[bool] = None,
        smooth_k: Optional[bool] = None,
        keep_temporal_anchors: Optional[bool] = None,
        adaptive_heads: Optional[bool] = None,
        cos_sin_q: Optional[torch.Tensor] = None,
        cos_sin_k: Optional[torch.Tensor] = None,
        rope_mode: int = ROPE_NONE,
        rope_seq_offset: int = 0,
        gate_logits: Optional[torch.Tensor] = None,
        mid_mp_slabs: Optional[int] = None,
        q_win_sb: Optional[int] = None,
        return_stats: bool = False,
        return_lse: bool = False,
        causal_t: Optional[bool] = None,
        causal_block_frames: Optional[int] = None,
        qk_fp8: Optional[bool] = None,
        return_fp8: bool = False,
        bwd_fp8: Optional[bool] = None,
        region_ids: Optional[torch.Tensor] = None,
        region_allow_mask: Optional[torch.Tensor] = None,
        pv_fp4: Optional[bool] = None,
        nvfp4: Optional[bool] = None,
    ):
        batch_size = int(q_nhd.size(0))
        seq_len = int(q_nhd.size(1))
        topo = self.get_topology(q_nhd, seq_len, grid_size, num_sink_tokens=num_sink_tokens)
        eff_ct = self.causal_t if causal_t is None else bool(causal_t)
        eff_cbf = self.causal_block_frames if causal_block_frames is None else int(causal_block_frames)
        c_span, c_pref, c_vend = _resolve_causal_args(topo, causal_t=eff_ct, causal_block_frames=eff_cbf)
        eff_qk_fp8 = self.qk_fp8 if qk_fp8 is None else bool(qk_fp8)
        eff_bwd_fp8 = self.bwd_fp8 if bwd_fp8 is None else bool(bwd_fp8)
        eff_pv_fp4 = self.pv_fp4 if pv_fp4 is None else bool(pv_fp4)
        eff_nvfp4 = self.nvfp4 if nvfp4 is None else bool(nvfp4)

        reg_u8 = _normalize_region_ids(region_ids, batch_size, seq_len, q_nhd.device)
        allow_bits = (
            pack_regional_allow_bits(region_allow_mask, q_nhd.device, batch_size=batch_size)
            if reg_u8 is not None
            else None
        )

        eff_dense = bool(dense_mode)
        eff_rt = self.radius_t if radius_t is None else int(radius_t)
        eff_rh = self.radius_h if radius_h is None else int(radius_h)
        eff_rw = self.radius_w if radius_w is None else int(radius_w)
        eff_margin = self.sem_margin if sem_margin is None else float(sem_margin)
        eff_cap = self.max_active_bricks if max_active_bricks is None else int(max_active_bricks)
        eff_mp = self.use_multipole if use_multipole is None else bool(use_multipole)
        eff_sk = self.smooth_k if smooth_k is None else bool(smooth_k)
        eff_anc = self.keep_temporal_anchors if keep_temporal_anchors is None else bool(keep_temporal_anchors)
        eff_ah = self.adaptive_heads if adaptive_heads is None else bool(adaptive_heads)
        eff_mid = self.mid_mp_slabs if mid_mp_slabs is None else int(mid_mp_slabs)
        eff_win = self.q_win_sb if q_win_sb is None else int(q_win_sb)

        if step_sigma is not None and not dense_mode:
            if step_sigma >= 0.990 and seq_len <= 36000:
                eff_dense = True
            elif step_sigma >= 0.80:
                if sem_margin is None:
                    eff_margin = 1.45
                if max_active_bricks is None and eff_cap <= 0:
                    eff_cap = min(384, max(84, int(0.35 * topo.num_kv_bricks)))
            else:
                if sem_margin is None:
                    eff_margin = 1.25
                if max_active_bricks is None and eff_cap <= 0:
                    eff_cap = min(256, max(56, int(0.22 * topo.num_kv_bricks)))

        scale_val = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(q_nhd.size(-1))))
        if return_fp8:
            out_fp8, out_scale, stats, lse = custom_ops.nhd_fwd_fp8(
                q_nhd,
                k_nhd,
                v_nhd,
                gate_logits,
                cos_sin_q,
                cos_sin_k,
                topo.brick_to_seq,
                topo.brick_valid_count,
                topo.brick_coords,
                scale_val,
                eff_dense,
                eff_mp,
                eff_sk,
                eff_rt,
                eff_rh,
                eff_rw,
                eff_margin,
                eff_cap,
                eff_anc,
                bool(return_stats),
                eff_ah,
                int(rope_mode),
                int(rope_seq_offset),
                eff_mid,
                eff_win,
                bool(return_lse),
                c_span,
                c_pref,
                c_vend,
                eff_qk_fp8,
                reg_u8,
                allow_bits,
                None,
                False,
                eff_pv_fp4,
                eff_nvfp4,
            )
            if not _is_graph_isolated(q_nhd):
                self.last_lse = lse if lse.numel() > 0 else None
            stats_out = stats if return_stats else None
            if return_lse:
                return out_fp8, out_scale, stats_out, lse
            return out_fp8, out_scale, stats_out

        any_grad = torch.is_grad_enabled() and (
            q_nhd.requires_grad
            or k_nhd.requires_grad
            or v_nhd.requires_grad
            or (gate_logits is not None and gate_logits.requires_grad)
        )
        emit_lse = bool(return_lse or any_grad)
        out, stats, lse = custom_ops.nhd_fwd(
            q_nhd,
            k_nhd,
            v_nhd,
            gate_logits,
            cos_sin_q,
            cos_sin_k,
            topo.brick_to_seq,
            topo.brick_valid_count,
            topo.brick_coords,
            scale_val,
            eff_dense,
            eff_mp,
            eff_sk,
            eff_rt,
            eff_rh,
            eff_rw,
            eff_margin,
            eff_cap,
            eff_anc,
            bool(return_stats),
            eff_ah,
            int(rope_mode),
            int(rope_seq_offset),
            eff_mid,
            eff_win,
            emit_lse,
            c_span,
            c_pref,
            c_vend,
            eff_qk_fp8,
            eff_bwd_fp8,
            reg_u8,
            allow_bits,
            None,
            False,
            eff_pv_fp4,
            eff_nvfp4,
        )
        if not _is_graph_isolated(q_nhd):
            self.last_lse = lse if lse.numel() > 0 else None
        stats_out = stats if return_stats else None
        if return_lse:
            return out, stats_out, lse
        return out, stats_out

    def forward_varlen(
        self,
        q_nhd: torch.Tensor,
        k_nhd: torch.Tensor,
        v_nhd: torch.Tensor,
        cu_seqlens: Union[Sequence[int], torch.Tensor],
        grid_sizes: Optional[Sequence[Optional[Union[Tuple[int, int], Tuple[int, int, int]]]]] = None,
        num_sink_tokens: Union[int, Sequence[int]] = 0,
        varlen_topo: Optional[RayVarlenTopology] = None,
        sm_scale: Optional[float] = None,
        dense_mode: bool = False,
        step_sigma: Optional[float] = None,
        radius_t: Optional[int] = None,
        radius_h: Optional[int] = None,
        radius_w: Optional[int] = None,
        sem_margin: Optional[float] = None,
        max_active_bricks: Optional[int] = None,
        use_multipole: Optional[bool] = None,
        smooth_k: Optional[bool] = None,
        keep_temporal_anchors: Optional[bool] = None,
        adaptive_heads: Optional[bool] = None,
        cos_sin_q: Optional[torch.Tensor] = None,
        cos_sin_k: Optional[torch.Tensor] = None,
        rope_mode: int = ROPE_NONE,
        rope_seq_offset: int = 0,
        gate_logits: Optional[torch.Tensor] = None,
        mid_mp_slabs: Optional[int] = None,
        q_win_sb: Optional[int] = None,
        return_stats: bool = False,
        return_lse: bool = False,
        causal_t: Optional[Union[bool, Sequence[bool]]] = None,
        causal_block_frames: Optional[Union[int, Sequence[int]]] = None,
        qk_fp8: Optional[bool] = None,
        return_fp8: bool = False,
        bwd_fp8: Optional[bool] = None,
        region_ids: Optional[torch.Tensor] = None,
        region_allow_mask: Optional[torch.Tensor] = None,
        pv_fp4: Optional[bool] = None,
        nvfp4: Optional[bool] = None,
    ):
        batch_size = int(q_nhd.size(0))
        seq_len = int(q_nhd.size(1))
        eff_ct = self.causal_t if causal_t is None else causal_t
        eff_cbf = self.causal_block_frames if causal_block_frames is None else causal_block_frames
        vtopo = (
            varlen_topo
            if varlen_topo is not None
            else self.get_varlen_topology(
                q_nhd,
                cu_seqlens=cu_seqlens,
                grid_sizes=grid_sizes,
                num_sink_tokens=num_sink_tokens,
                causal_t=eff_ct,
                causal_block_frames=eff_cbf,
            )
        )
        if vtopo.total_tokens != seq_len:
            raise ValueError(
                f"cu_seqlens[-1] ({vtopo.total_tokens}) must match packed sequence length ({seq_len})"
            )

        eff_qk_fp8 = self.qk_fp8 if qk_fp8 is None else bool(qk_fp8)
        eff_bwd_fp8 = self.bwd_fp8 if bwd_fp8 is None else bool(bwd_fp8)
        eff_pv_fp4 = self.pv_fp4 if pv_fp4 is None else bool(pv_fp4)
        eff_nvfp4 = self.nvfp4 if nvfp4 is None else bool(nvfp4)

        reg_u8 = _normalize_region_ids(region_ids, batch_size, seq_len, q_nhd.device)
        allow_bits = (
            pack_regional_allow_bits(region_allow_mask, q_nhd.device, batch_size=batch_size)
            if reg_u8 is not None
            else None
        )

        any_3d = vtopo.any_3d
        eff_dense = bool(dense_mode)
        eff_rt = (self.radius_t if any_3d else 0) if radius_t is None else int(radius_t)
        eff_rh = (self.radius_h if any_3d else 2) if radius_h is None else int(radius_h)
        eff_rw = (self.radius_w if any_3d else 2) if radius_w is None else int(radius_w)
        eff_margin = self.sem_margin if sem_margin is None else float(sem_margin)
        eff_cap = self.max_active_bricks if max_active_bricks is None else int(max_active_bricks)
        eff_mp = self.use_multipole if use_multipole is None else bool(use_multipole)
        eff_sk = self.smooth_k if smooth_k is None else bool(smooth_k)
        eff_anc = (self.keep_temporal_anchors if any_3d else False) if keep_temporal_anchors is None else bool(keep_temporal_anchors)
        eff_ah = self.adaptive_heads if adaptive_heads is None else bool(adaptive_heads)
        eff_mid = (self.mid_mp_slabs if any_3d else 0) if mid_mp_slabs is None else int(mid_mp_slabs)
        eff_win = self.q_win_sb if q_win_sb is None else int(q_win_sb)

        if step_sigma is not None and not dense_mode:
            if step_sigma >= 0.990 and seq_len <= 36000:
                eff_dense = True
            elif step_sigma >= 0.80:
                if sem_margin is None:
                    eff_margin = 1.45
            else:
                if sem_margin is None:
                    eff_margin = 1.25

        scale_val = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(q_nhd.size(-1))))
        if return_fp8:
            out_fp8, out_scale, stats, lse = custom_ops.nhd_fwd_fp8(
                q_nhd,
                k_nhd,
                v_nhd,
                gate_logits,
                cos_sin_q,
                cos_sin_k,
                vtopo.brick_to_seq,
                vtopo.brick_valid_count,
                vtopo.brick_coords,
                scale_val,
                eff_dense,
                eff_mp,
                eff_sk,
                eff_rt,
                eff_rh,
                eff_rw,
                eff_margin,
                eff_cap,
                eff_anc,
                bool(return_stats),
                eff_ah,
                int(rope_mode),
                int(rope_seq_offset),
                eff_mid,
                eff_win,
                bool(return_lse),
                0,
                0,
                0,
                eff_qk_fp8,
                reg_u8,
                allow_bits,
                vtopo.token_causal_qk,
                True,
                eff_pv_fp4,
                eff_nvfp4,
            )
            if not _is_graph_isolated(q_nhd):
                self.last_lse = lse if lse.numel() > 0 else None
            stats_out = stats if return_stats else None
            if return_lse:
                return out_fp8, out_scale, stats_out, lse
            return out_fp8, out_scale, stats_out

        any_grad = torch.is_grad_enabled() and (
            q_nhd.requires_grad
            or k_nhd.requires_grad
            or v_nhd.requires_grad
            or (gate_logits is not None and gate_logits.requires_grad)
        )
        emit_lse = bool(return_lse or any_grad)
        out, stats, lse = custom_ops.nhd_fwd(
            q_nhd,
            k_nhd,
            v_nhd,
            gate_logits,
            cos_sin_q,
            cos_sin_k,
            vtopo.brick_to_seq,
            vtopo.brick_valid_count,
            vtopo.brick_coords,
            scale_val,
            eff_dense,
            eff_mp,
            eff_sk,
            eff_rt,
            eff_rh,
            eff_rw,
            eff_margin,
            eff_cap,
            eff_anc,
            bool(return_stats),
            eff_ah,
            int(rope_mode),
            int(rope_seq_offset),
            eff_mid,
            eff_win,
            emit_lse,
            0,
            0,
            0,
            eff_qk_fp8,
            eff_bwd_fp8,
            reg_u8,
            allow_bits,
            vtopo.token_causal_qk,
            True,
            eff_pv_fp4,
            eff_nvfp4,
        )
        if not _is_graph_isolated(q_nhd):
            self.last_lse = lse if lse.numel() > 0 else None
        stats_out = stats if return_stats else None
        if return_lse:
            return out, stats_out, lse
        return out, stats_out

    def forward_ltx_fused(
        self,
        q_nhd: torch.Tensor,
        k_nhd: torch.Tensor,
        v_nhd: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        grid_size: Tuple[int, int, int],
        num_sink_tokens: int = 0,
        cos_sin_q: Optional[torch.Tensor] = None,
        cos_sin_k: Optional[torch.Tensor] = None,
        rope_mode: int = ROPE_SPLIT_HALF,
        rope_seq_offset: int = 0,
        eps: float = 1e-5,
        gate_logits: Optional[torch.Tensor] = None,
        sm_scale: Optional[float] = None,
        dense_mode: bool = False,
        radius_t: int = 1,
        radius_h: int = 1,
        radius_w: int = 1,
        sem_margin: float = 1.4,
        max_active_bricks: int = 0,
        use_multipole: bool = True,
        smooth_k: bool = True,
        adaptive_heads: bool = True,
        keep_temporal_anchors: bool = True,
        mid_mp_slabs: int = 4,
        q_win_sb: int = 128,
        return_stats: bool = False,
        return_lse: bool = False,
        allow_inplace: bool = False,
        causal_t: Optional[bool] = None,
        causal_block_frames: Optional[int] = None,
        qk_fp8: Optional[bool] = None,
        return_fp8: bool = False,
        bwd_fp8: Optional[bool] = None,
        region_ids: Optional[torch.Tensor] = None,
        region_allow_mask: Optional[torch.Tensor] = None,
        pv_fp4: Optional[bool] = None,
        nvfp4: Optional[bool] = None,
    ):
        batch_size = int(q_nhd.size(0))
        seq_len = int(q_nhd.size(1))
        topo = self.get_topology(q_nhd, seq_len, grid_size, num_sink_tokens=num_sink_tokens)
        eff_ct = self.causal_t if causal_t is None else bool(causal_t)
        eff_cbf = self.causal_block_frames if causal_block_frames is None else int(causal_block_frames)
        c_span, c_pref, c_vend = _resolve_causal_args(topo, causal_t=eff_ct, causal_block_frames=eff_cbf)
        eff_qk_fp8 = self.qk_fp8 if qk_fp8 is None else bool(qk_fp8)
        eff_bwd_fp8 = self.bwd_fp8 if bwd_fp8 is None else bool(bwd_fp8)
        eff_pv_fp4 = self.pv_fp4 if pv_fp4 is None else bool(pv_fp4)
        eff_nvfp4 = self.nvfp4 if nvfp4 is None else bool(nvfp4)
        scale_val = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(q_nhd.size(-1))))

        reg_u8 = _normalize_region_ids(region_ids, batch_size, seq_len, q_nhd.device)
        allow_bits = (
            pack_regional_allow_bits(region_allow_mask, q_nhd.device, batch_size=batch_size)
            if reg_u8 is not None
            else None
        )

        if return_fp8:
            if allow_inplace and not return_lse and not _is_graph_isolated(q_nhd):
                res = get_ray_ops().ray_attn_ltx_fused_forward(
                    q_nhd,
                    k_nhd,
                    v_nhd,
                    wq,
                    wk,
                    topo.brick_to_seq,
                    topo.brick_valid_count,
                    topo.brick_coords,
                    cos_sin_q,
                    cos_sin_k,
                    int(rope_mode),
                    int(rope_seq_offset),
                    float(eps),
                    gate_logits,
                    scale_val,
                    bool(dense_mode),
                    bool(use_multipole),
                    bool(smooth_k),
                    bool(adaptive_heads),
                    int(radius_t),
                    int(radius_h),
                    int(radius_w),
                    float(sem_margin),
                    int(max_active_bricks),
                    bool(keep_temporal_anchors),
                    bool(return_stats),
                    int(mid_mp_slabs),
                    int(q_win_sb),
                    False,
                    True,
                    int(c_span),
                    int(c_pref),
                    int(c_vend),
                    eff_qk_fp8,
                    True,
                    reg_u8,
                    allow_bits,
                    None,
                    False,
                    eff_pv_fp4,
                    eff_nvfp4,
                )
                self.last_lse = None
                stats_out = res[1] if return_stats else None
                return res[0], res[2], stats_out

            out_fp8, out_scale, stats, lse = custom_ops.ltx_fused_fwd_fp8(
                q_nhd,
                k_nhd,
                v_nhd,
                wq,
                wk,
                gate_logits,
                cos_sin_q,
                cos_sin_k,
                topo.brick_to_seq,
                topo.brick_valid_count,
                topo.brick_coords,
                int(rope_mode),
                int(rope_seq_offset),
                float(eps),
                scale_val,
                bool(dense_mode),
                bool(use_multipole),
                bool(smooth_k),
                bool(adaptive_heads),
                int(radius_t),
                int(radius_h),
                int(radius_w),
                float(sem_margin),
                int(max_active_bricks),
                bool(keep_temporal_anchors),
                bool(return_stats),
                int(mid_mp_slabs),
                int(q_win_sb),
                bool(return_lse),
                c_span,
                c_pref,
                c_vend,
                eff_qk_fp8,
                reg_u8,
                allow_bits,
                None,
                False,
                eff_pv_fp4,
                eff_nvfp4,
            )
            if not _is_graph_isolated(q_nhd):
                self.last_lse = lse if lse.numel() > 0 else None
            stats_out = stats if return_stats else None
            if return_lse:
                return out_fp8, out_scale, stats_out, lse
            return out_fp8, out_scale, stats_out

        any_grad = torch.is_grad_enabled() and (
            q_nhd.requires_grad
            or k_nhd.requires_grad
            or v_nhd.requires_grad
            or wq.requires_grad
            or wk.requires_grad
            or (gate_logits is not None and gate_logits.requires_grad)
        )
        emit_lse = bool(return_lse or any_grad)
        if allow_inplace and not emit_lse and not _is_graph_isolated(q_nhd):
            res = get_ray_ops().ray_attn_ltx_fused_forward(
                q_nhd,
                k_nhd,
                v_nhd,
                wq,
                wk,
                topo.brick_to_seq,
                topo.brick_valid_count,
                topo.brick_coords,
                cos_sin_q,
                cos_sin_k,
                int(rope_mode),
                int(rope_seq_offset),
                float(eps),
                gate_logits,
                scale_val,
                bool(dense_mode),
                bool(use_multipole),
                bool(smooth_k),
                bool(adaptive_heads),
                int(radius_t),
                int(radius_h),
                int(radius_w),
                float(sem_margin),
                int(max_active_bricks),
                bool(keep_temporal_anchors),
                bool(return_stats),
                int(mid_mp_slabs),
                int(q_win_sb),
                False,
                True,
                int(c_span),
                int(c_pref),
                int(c_vend),
                eff_qk_fp8,
                False,
                reg_u8,
                allow_bits,
                None,
                False,
                eff_pv_fp4,
                eff_nvfp4,
            )
            self.last_lse = None
            out = res[0]
            stats_out = res[1] if return_stats else None
            return out, stats_out

        out, stats, lse = custom_ops.ltx_fused_fwd(
            q_nhd,
            k_nhd,
            v_nhd,
            wq,
            wk,
            gate_logits,
            cos_sin_q,
            cos_sin_k,
            topo.brick_to_seq,
            topo.brick_valid_count,
            topo.brick_coords,
            int(rope_mode),
            int(rope_seq_offset),
            float(eps),
            scale_val,
            bool(dense_mode),
            bool(use_multipole),
            bool(smooth_k),
            bool(adaptive_heads),
            int(radius_t),
            int(radius_h),
            int(radius_w),
            float(sem_margin),
            int(max_active_bricks),
            bool(keep_temporal_anchors),
            bool(return_stats),
            int(mid_mp_slabs),
            int(q_win_sb),
            emit_lse,
            c_span,
            c_pref,
            c_vend,
            eff_qk_fp8,
            eff_bwd_fp8,
            reg_u8,
            allow_bits,
            None,
            False,
            eff_pv_fp4,
            eff_nvfp4,
        )
        if not _is_graph_isolated(q_nhd):
            self.last_lse = lse if lse.numel() > 0 else None
        stats_out = stats if return_stats else None
        if return_lse:
            return out, stats_out, lse
        return out, stats_out

    def forward_mmdit_joint(
        self,
        q_img: torch.Tensor,
        k_img: torch.Tensor,
        v_img: torch.Tensor,
        q_txt: torch.Tensor,
        k_txt: torch.Tensor,
        v_txt: torch.Tensor,
        grid_hw: Optional[Tuple[int, int]] = None,
        head_dim: int = 64,
        wq_img: Optional[torch.Tensor] = None,
        wk_img: Optional[torch.Tensor] = None,
        wq_txt: Optional[torch.Tensor] = None,
        wk_txt: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
        need_txt_out: bool = True,
        cos_sin_q: Optional[torch.Tensor] = None,
        cos_sin_k: Optional[torch.Tensor] = None,
        rope_mode: int = ROPE_NONE,
        rope_seq_offset: int = 0,
        sm_scale: Optional[float] = None,
        dense_mode: bool = False,
        step_sigma: Optional[float] = None,
        radius_h: Optional[int] = None,
        radius_w: Optional[int] = None,
        sem_margin: Optional[float] = None,
        max_active_bricks: Optional[int] = None,
        use_multipole: Optional[bool] = None,
        smooth_k: Optional[bool] = None,
        adaptive_heads: Optional[bool] = None,
        q_win_sb: Optional[int] = None,
        return_stats: bool = False,
        return_lse: bool = False,
        qk_fp8: Optional[bool] = None,
        return_fp8: bool = False,
        bwd_fp8: Optional[bool] = None,
        region_ids: Optional[torch.Tensor] = None,
        img_region_ids: Optional[torch.Tensor] = None,
        txt_region_ids: Optional[torch.Tensor] = None,
        region_allow_mask: Optional[torch.Tensor] = None,
        grid_size: Optional[Tuple[int, int, int]] = None,
        radius_t: Optional[int] = None,
        keep_temporal_anchors: Optional[bool] = None,
        mid_mp_slabs: Optional[int] = None,
        pv_fp4: Optional[bool] = None,
        nvfp4: Optional[bool] = None,
        allow_inplace: bool = False,
    ):
        batch_size = int(q_img.size(0))
        s_img = int(q_img.size(1))
        s_txt = int(q_txt.size(1))
        s_tot = s_img + s_txt
        if grid_size is not None:
            gt, gh, gw = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        elif grid_hw is not None:
            if len(grid_hw) == 3:
                gt, gh, gw = int(grid_hw[0]), int(grid_hw[1]), int(grid_hw[2])
            else:
                gt, gh, gw = 1, int(grid_hw[0]), int(grid_hw[1])
        else:
            side = int(math.isqrt(max(1, s_img)))
            gt, gh, gw = 1, max(1, side), max(1, s_img // max(1, side))
        topo = self.get_topology(q_img, s_tot, (gt, gh, gw), num_sink_tokens=s_txt)
        is_3d = gt > 1
        eff_qk_fp8 = self.qk_fp8 if qk_fp8 is None else bool(qk_fp8)
        eff_bwd_fp8 = self.bwd_fp8 if bwd_fp8 is None else bool(bwd_fp8)
        eff_pv_fp4 = self.pv_fp4 if pv_fp4 is None else bool(pv_fp4)
        eff_nvfp4 = self.nvfp4 if nvfp4 is None else bool(nvfp4)

        reg_u8 = _prepare_mmdit_region_ids(
            region_ids, img_region_ids, txt_region_ids, batch_size, s_img, s_txt, q_img.device
        )
        allow_bits = (
            pack_regional_allow_bits(region_allow_mask, q_img.device, batch_size=batch_size)
            if reg_u8 is not None
            else None
        )

        eff_dense = bool(dense_mode)
        eff_rt = (1 if is_3d else 0) if radius_t is None else int(radius_t)
        eff_rh = (1 if is_3d else 2) if radius_h is None else int(radius_h)
        eff_rw = (1 if is_3d else 2) if radius_w is None else int(radius_w)
        eff_anchors = is_3d if keep_temporal_anchors is None else bool(keep_temporal_anchors)
        eff_mid_mp = (4 if is_3d else 0) if mid_mp_slabs is None else int(mid_mp_slabs)
        eff_margin = self.sem_margin if sem_margin is None else float(sem_margin)
        eff_cap = self.max_active_bricks if max_active_bricks is None else int(max_active_bricks)
        eff_mp = self.use_multipole if use_multipole is None else bool(use_multipole)
        eff_sk = self.smooth_k if smooth_k is None else bool(smooth_k)
        eff_ah = self.adaptive_heads if adaptive_heads is None else bool(adaptive_heads)
        eff_win = self.q_win_sb if q_win_sb is None else int(q_win_sb)

        if step_sigma is not None and not dense_mode:
            n_brk = topo.num_kv_bricks
            if step_sigma >= 0.975 and s_tot <= 40000:
                eff_dense = True
            elif step_sigma >= 0.70:
                if sem_margin is None:
                    eff_margin = 1.40
                if max_active_bricks is None and eff_cap <= 0:
                    eff_cap = max(32, min(160, int(0.35 * n_brk)))
            else:
                if sem_margin is None:
                    eff_margin = 1.15
                if max_active_bricks is None and eff_cap <= 0:
                    eff_cap = max(24, min(128, int(0.22 * n_brk)))

        scale_val = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(head_dim)))
        if return_fp8:
            out_img, sc_img, out_txt, sc_txt, stats, lse = custom_ops.mmdit_joint_fwd_fp8(
                q_img,
                k_img,
                v_img,
                q_txt,
                k_txt,
                v_txt,
                wq_img,
                wk_img,
                wq_txt,
                wk_txt,
                cos_sin_q,
                cos_sin_k,
                topo.brick_to_seq,
                topo.brick_valid_count,
                topo.brick_coords,
                int(head_dim),
                float(eps),
                bool(need_txt_out),
                int(rope_mode),
                int(rope_seq_offset),
                scale_val,
                eff_dense,
                eff_mp,
                eff_sk,
                eff_ah,
                eff_rt,
                eff_rh,
                eff_rw,
                eff_margin,
                eff_cap,
                eff_anchors,
                bool(return_stats),
                eff_mid_mp,
                eff_win,
                bool(return_lse),
                eff_qk_fp8,
                reg_u8,
                allow_bits,
                eff_pv_fp4,
                eff_nvfp4,
            )
            if not _is_graph_isolated(q_img):
                self.last_lse = lse if lse.numel() > 0 else None
            txt_out = out_txt if need_txt_out else None
            sc_txt_out = sc_txt if need_txt_out else None
            stats_out = stats if return_stats else None
            if return_lse:
                return out_img, sc_img, txt_out, sc_txt_out, stats_out, lse
            return out_img, sc_img, txt_out, sc_txt_out, stats_out

        any_grad = torch.is_grad_enabled() and (
            q_img.requires_grad
            or k_img.requires_grad
            or v_img.requires_grad
            or q_txt.requires_grad
            or k_txt.requires_grad
            or v_txt.requires_grad
            or (wq_img is not None and wq_img.requires_grad)
            or (wk_img is not None and wk_img.requires_grad)
            or (wq_txt is not None and wq_txt.requires_grad)
            or (wk_txt is not None and wk_txt.requires_grad)
        )
        emit_lse = bool(return_lse or any_grad)
        out_img, out_txt, stats, lse = custom_ops.mmdit_joint_fwd(
            q_img,
            k_img,
            v_img,
            q_txt,
            k_txt,
            v_txt,
            wq_img,
            wk_img,
            wq_txt,
            wk_txt,
            cos_sin_q,
            cos_sin_k,
            topo.brick_to_seq,
            topo.brick_valid_count,
            topo.brick_coords,
            int(head_dim),
            float(eps),
            bool(need_txt_out),
            int(rope_mode),
            int(rope_seq_offset),
            scale_val,
            eff_dense,
            eff_mp,
            eff_sk,
            eff_ah,
            eff_rt,
            eff_rh,
            eff_rw,
            eff_margin,
            eff_cap,
            eff_anchors,
            bool(return_stats),
            eff_mid_mp,
            eff_win,
            emit_lse,
            eff_qk_fp8,
            eff_bwd_fp8,
            reg_u8,
            allow_bits,
            eff_pv_fp4,
            eff_nvfp4,
        )
        if not _is_graph_isolated(q_img):
            self.last_lse = lse if lse.numel() > 0 else None
        txt_out = out_txt if need_txt_out else None
        stats_out = stats if return_stats else None
        if return_lse:
            return out_img, txt_out, stats_out, lse
        return out_img, txt_out, stats_out

    def forward_single_stream_fused(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        grid_hw: Optional[Tuple[int, int]] = None,
        prefix_tokens: int = 0,
        suffix_tokens: int = 0,
        head_dim: int = 128,
        wq: Optional[torch.Tensor] = None,
        wk: Optional[torch.Tensor] = None,
        eps: float = 1e-5,
        cos_sin_q: Optional[torch.Tensor] = None,
        cos_sin_k: Optional[torch.Tensor] = None,
        rope_mode: int = ROPE_INTERLEAVED,
        rope_seq_offset: int = 0,
        gate_logits: Optional[torch.Tensor] = None,
        sm_scale: Optional[float] = None,
        dense_mode: bool = False,
        radius_h: Optional[int] = None,
        radius_w: Optional[int] = None,
        sem_margin: Optional[float] = None,
        max_active_bricks: Optional[int] = None,
        use_multipole: Optional[bool] = None,
        smooth_k: Optional[bool] = None,
        adaptive_heads: Optional[bool] = None,
        q_win_sb: Optional[int] = None,
        return_stats: bool = False,
        return_lse: bool = False,
        qk_fp8: Optional[bool] = None,
        return_fp8: bool = False,
        bwd_fp8: Optional[bool] = None,
        region_ids: Optional[torch.Tensor] = None,
        region_allow_mask: Optional[torch.Tensor] = None,
        grid_size: Optional[Tuple[int, int, int]] = None,
        num_sink_tokens: Optional[int] = None,
        radius_t: Optional[int] = None,
        keep_temporal_anchors: Optional[bool] = None,
        mid_mp_slabs: Optional[int] = None,
        pv_fp4: Optional[bool] = None,
        nvfp4: Optional[bool] = None,
        allow_inplace: bool = False,
    ):
        batch_size = int(q_in.size(0))
        s_tot = int(q_in.size(1))
        sink_arg = (
            int(num_sink_tokens)
            if num_sink_tokens is not None
            else (-int(prefix_tokens) if int(prefix_tokens) > 0 else int(suffix_tokens))
        )
        if grid_size is not None:
            gt, gh, gw = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        elif grid_hw is not None:
            if len(grid_hw) == 3:
                gt, gh, gw = int(grid_hw[0]), int(grid_hw[1]), int(grid_hw[2])
            else:
                gt, gh, gw = 1, int(grid_hw[0]), int(grid_hw[1])
        else:
            s_vid_est = max(1, s_tot - abs(sink_arg))
            side = int(math.isqrt(s_vid_est))
            gt, gh, gw = 1, max(1, side), max(1, s_vid_est // max(1, side))
        topo = self.get_topology(q_in, s_tot, (gt, gh, gw), num_sink_tokens=sink_arg)
        is_3d = gt > 1
        eff_qk_fp8 = self.qk_fp8 if qk_fp8 is None else bool(qk_fp8)
        eff_bwd_fp8 = self.bwd_fp8 if bwd_fp8 is None else bool(bwd_fp8)
        eff_pv_fp4 = self.pv_fp4 if pv_fp4 is None else bool(pv_fp4)
        eff_nvfp4 = self.nvfp4 if nvfp4 is None else bool(nvfp4)

        reg_u8 = _normalize_region_ids(region_ids, batch_size, s_tot, q_in.device)
        allow_bits = (
            pack_regional_allow_bits(region_allow_mask, q_in.device, batch_size=batch_size)
            if reg_u8 is not None
            else None
        )

        eff_rt = (1 if is_3d else 0) if radius_t is None else int(radius_t)
        eff_rh = (1 if is_3d else 2) if radius_h is None else int(radius_h)
        eff_rw = (1 if is_3d else 2) if radius_w is None else int(radius_w)
        eff_anchors = is_3d if keep_temporal_anchors is None else bool(keep_temporal_anchors)
        eff_mid_mp = (4 if is_3d else 0) if mid_mp_slabs is None else int(mid_mp_slabs)
        eff_margin = self.sem_margin if sem_margin is None else float(sem_margin)
        eff_cap = self.max_active_bricks if max_active_bricks is None else int(max_active_bricks)
        eff_mp = self.use_multipole if use_multipole is None else bool(use_multipole)
        eff_sk = self.smooth_k if smooth_k is None else bool(smooth_k)
        eff_ah = self.adaptive_heads if adaptive_heads is None else bool(adaptive_heads)
        eff_win = self.q_win_sb if q_win_sb is None else int(q_win_sb)
        scale_val = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(head_dim)))

        if return_fp8:
            if allow_inplace and not return_lse and not _is_graph_isolated(q_in):
                res = get_ray_ops().ray_attn_single_stream_fused_forward(
                    q_in,
                    k_in,
                    v_in,
                    topo.brick_to_seq,
                    topo.brick_valid_count,
                    topo.brick_coords,
                    int(head_dim),
                    wq,
                    wk,
                    float(eps),
                    cos_sin_q,
                    cos_sin_k,
                    int(rope_mode),
                    int(rope_seq_offset),
                    gate_logits,
                    scale_val,
                    bool(dense_mode),
                    eff_mp,
                    eff_sk,
                    eff_ah,
                    eff_rt,
                    eff_rh,
                    eff_rw,
                    eff_margin,
                    eff_cap,
                    eff_anchors,
                    bool(return_stats),
                    eff_mid_mp,
                    eff_win,
                    False,
                    True,
                    0,
                    0,
                    0,
                    eff_qk_fp8,
                    True,
                    reg_u8,
                    allow_bits,
                    None,
                    False,
                    eff_pv_fp4,
                    eff_nvfp4,
                )
                self.last_lse = None
                stats_out = res[1] if return_stats else None
                return res[0], res[2], stats_out

            out_fp8, out_scale, stats, lse = custom_ops.single_stream_fwd_fp8(
                q_in,
                k_in,
                v_in,
                wq,
                wk,
                gate_logits,
                cos_sin_q,
                cos_sin_k,
                topo.brick_to_seq,
                topo.brick_valid_count,
                topo.brick_coords,
                int(head_dim),
                float(eps),
                int(rope_mode),
                int(rope_seq_offset),
                scale_val,
                bool(dense_mode),
                eff_mp,
                eff_sk,
                eff_ah,
                eff_rt,
                eff_rh,
                eff_rw,
                eff_margin,
                eff_cap,
                eff_anchors,
                bool(return_stats),
                eff_mid_mp,
                eff_win,
                bool(return_lse),
                0,
                0,
                0,
                eff_qk_fp8,
                reg_u8,
                allow_bits,
                None,
                False,
                eff_pv_fp4,
                eff_nvfp4,
            )
            if not _is_graph_isolated(q_in):
                self.last_lse = lse if lse.numel() > 0 else None
            stats_out = stats if return_stats else None
            if return_lse:
                return out_fp8, out_scale, stats_out, lse
            return out_fp8, out_scale, stats_out

        any_grad = torch.is_grad_enabled() and (
            q_in.requires_grad
            or k_in.requires_grad
            or v_in.requires_grad
            or (wq is not None and wq.requires_grad)
            or (wk is not None and wk.requires_grad)
            or (gate_logits is not None and gate_logits.requires_grad)
        )
        emit_lse = bool(return_lse or any_grad)
        if allow_inplace and not emit_lse and not _is_graph_isolated(q_in):
            res = get_ray_ops().ray_attn_single_stream_fused_forward(
                q_in,
                k_in,
                v_in,
                topo.brick_to_seq,
                topo.brick_valid_count,
                topo.brick_coords,
                int(head_dim),
                wq,
                wk,
                float(eps),
                cos_sin_q,
                cos_sin_k,
                int(rope_mode),
                int(rope_seq_offset),
                gate_logits,
                scale_val,
                bool(dense_mode),
                eff_mp,
                eff_sk,
                eff_ah,
                eff_rt,
                eff_rh,
                eff_rw,
                eff_margin,
                eff_cap,
                eff_anchors,
                bool(return_stats),
                eff_mid_mp,
                eff_win,
                False,
                True,
                0,
                0,
                0,
                eff_qk_fp8,
                False,
                reg_u8,
                allow_bits,
                None,
                False,
                eff_pv_fp4,
                eff_nvfp4,
            )
            self.last_lse = None
            stats_out = res[1] if return_stats else None
            return res[0], stats_out

        out_nhd, stats, lse = custom_ops.single_stream_fwd(
            q_in,
            k_in,
            v_in,
            wq,
            wk,
            gate_logits,
            cos_sin_q,
            cos_sin_k,
            topo.brick_to_seq,
            topo.brick_valid_count,
            topo.brick_coords,
            int(head_dim),
            float(eps),
            int(rope_mode),
            int(rope_seq_offset),
            scale_val,
            bool(dense_mode),
            eff_mp,
            eff_sk,
            eff_ah,
            eff_rt,
            eff_rh,
            eff_rw,
            eff_margin,
            eff_cap,
            eff_anchors,
            bool(return_stats),
            eff_mid_mp,
            eff_win,
            emit_lse,
            0,
            0,
            0,
            eff_qk_fp8,
            eff_bwd_fp8,
            reg_u8,
            allow_bits,
            None,
            False,
            eff_pv_fp4,
            eff_nvfp4,
        )
        if not _is_graph_isolated(q_in):
            self.last_lse = lse if lse.numel() > 0 else None
        stats_out = stats if return_stats else None
        if return_lse:
            return out_nhd, stats_out, lse
        return out_nhd, stats_out

    def forward_out_of_core_streaming(
        self,
        q_src: torch.Tensor,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        grid_size: Tuple[int, int, int],
        num_sink_tokens: int = 0,
        query_slabs: int = 8,
        halo_pad_slabs: int = 2,
        device: Union[str, torch.device] = "cuda",
        return_on_cpu: Optional[bool] = None,
        sm_scale: Optional[float] = None,
        radius_t: int = 1,
        radius_h: int = 1,
        radius_w: int = 1,
        sem_margin: float = 1.4,
        max_active_bricks: int = 160,
        adaptive_heads: bool = True,
        mid_mp_slabs: int = 4,
        keep_temporal_anchors: bool = True,
        causal_t: Optional[bool] = None,
        causal_block_frames: Optional[int] = None,
        qk_fp8: Optional[bool] = None,
        pv_fp4: Optional[bool] = None,
        nvfp4: Optional[bool] = None,
    ) -> torch.Tensor:
        dev = torch.device(device)
        out_cpu = (not q_src.is_cuda) if return_on_cpu is None else bool(return_on_cpu)
        b, seq_len, h_q, head_dim = q_src.shape
        h_kv = int(k_src.size(2))
        eff_ct = self.causal_t if causal_t is None else bool(causal_t)
        eff_cbf = self.causal_block_frames if causal_block_frames is None else int(causal_block_frames)

        session = self.create_streaming_session(
            batch_size=b,
            seq_len=seq_len,
            h_q=h_q,
            h_kv=h_kv,
            grid_size=grid_size,
            head_dim=int(head_dim),
            num_sink_tokens=num_sink_tokens,
            device=dev,
            sm_scale=sm_scale,
            smooth_k=self.smooth_k,
            mid_mp_slabs=mid_mp_slabs,
            causal_t=eff_ct,
            causal_block_frames=eff_cbf,
            qk_fp8=qk_fp8,
            pv_fp4=pv_fp4,
            nvfp4=nvfp4,
        )
        topo = session.topo
        bps = topo.bricks_per_slab
        align = 1 if (bps % 2 == 0) else 2
        q_slabs = max(align, (int(query_slabs) // align) * align)
        bf_eff = (eff_cbf if eff_cbf > 0 else 1) if session.causal_span > 0 else 0
        causal_pad_slabs = ((bf_eff + 1) // 2 + 1) if bf_eff > 0 else 0
        h_pad = max(int(radius_t), int(halo_pad_slabs), causal_pad_slabs)

        prefix_sink = session.prefix_sink
        vid_end = prefix_sink + topo.grid_t * topo.grid_h * topo.grid_w
        suffix_sink = max(0, seq_len - vid_end)

        k_sun_gpu = None
        v_sun_gpu = None
        sun_seq_offset = 0
        if suffix_sink > 0 and prefix_sink == 0:
            sun_seq_offset = vid_end
            k_sun_gpu = k_src[:, vid_end:seq_len].to(dev, non_blocking=True).contiguous()
            v_sun_gpu = v_src[:, vid_end:seq_len].to(dev, non_blocking=True).contiguous()
        elif prefix_sink > 0 and suffix_sink == 0:
            sun_seq_offset = 0
            k_sun_gpu = k_src[:, 0:prefix_sink].to(dev, non_blocking=True).contiguous()
            v_sun_gpu = v_src[:, 0:prefix_sink].to(dev, non_blocking=True).contiguous()

        for s0 in range(0, topo.nt, q_slabs):
            sc = min(q_slabs, topo.nt - s0)
            t_beg, t_end = session.slab_seq_range(s0, sc)
            ks = k_src[:, t_beg:t_end].to(dev, non_blocking=True)
            vs = v_src[:, t_beg:t_end].to(dev, non_blocking=True)
            session.accumulate_kv_slab_stats(ks, vs)
            del ks, vs
        if k_sun_gpu is not None and v_sun_gpu is not None:
            session.accumulate_kv_slab_stats(k_sun_gpu, v_sun_gpu)
        session.finalize_kv_stats()

        for s0 in range(0, topo.nt, q_slabs):
            sc = min(q_slabs, topo.nt - s0)
            t_beg, t_end = session.slab_seq_range(s0, sc)
            ks = k_src[:, t_beg:t_end].to(dev, non_blocking=True)
            vs = v_src[:, t_beg:t_end].to(dev, non_blocking=True)
            session.ingest_kv_slab(ks, vs, s0, sc)
            del ks, vs
        if k_sun_gpu is not None and v_sun_gpu is not None:
            session.ingest_sun_kv(k_sun_gpu, v_sun_gpu, sun_seq_offset)
        session.build_macro_multipoles()

        out_dev = torch.device("cpu") if out_cpu else dev
        out_full = torch.empty((b, seq_len, h_q, int(head_dim)), dtype=q_src.dtype, device=out_dev)

        for s0 in range(0, topo.nt, q_slabs):
            sc = min(q_slabs, topo.nt - s0)
            q_beg, q_end = session.slab_seq_range(s0, sc)
            h_beg_slab = max(0, s0 - h_pad)
            h_end_slab = min(topo.nt, s0 + sc + h_pad)
            hc = h_end_slab - h_beg_slab
            h_beg, h_end = session.slab_seq_range(h_beg_slab, hc)

            qw = q_src[:, q_beg:q_end].to(dev, non_blocking=True)
            kh = k_src[:, h_beg:h_end].to(dev, non_blocking=True)
            vh = v_src[:, h_beg:h_end].to(dev, non_blocking=True)

            ow = session.attend_window(
                qw,
                kh,
                vh,
                q_slab_start=s0,
                q_slab_count=sc,
                halo_slab_start=h_beg_slab,
                halo_slab_count=hc,
                k_sun=k_sun_gpu,
                v_sun=v_sun_gpu,
                sun_seq_offset=sun_seq_offset,
                radius_t=radius_t,
                radius_h=radius_h,
                radius_w=radius_w,
                sem_margin=sem_margin,
                max_active_bricks=max_active_bricks,
                adaptive_heads=adaptive_heads,
                keep_temporal_anchors=keep_temporal_anchors,
            )
            out_full[:, q_beg:q_end].copy_(ow, non_blocking=not out_cpu)
            del qw, kh, vh, ow

        if k_sun_gpu is not None and v_sun_gpu is not None:
            q_sun_gpu = q_src[:, sun_seq_offset : sun_seq_offset + k_sun_gpu.size(1)].to(dev, non_blocking=True)
            h_sun_cnt = min(topo.nt, max(2, h_pad * 2))
            sun_h_start = max(0, topo.nt - h_sun_cnt) if (session.causal_span > 0 and sun_seq_offset >= vid_end) else 0
            hb, he = session.slab_seq_range(sun_h_start, h_sun_cnt)
            kh = k_src[:, hb:he].to(dev, non_blocking=True)
            vh = v_src[:, hb:he].to(dev, non_blocking=True)
            osun = session.attend_sun_window(
                q_sun_gpu,
                kh,
                vh,
                sun_h_start,
                h_sun_cnt,
                k_sun_gpu,
                v_sun_gpu,
                sun_seq_offset,
                sem_margin=sem_margin,
                max_active_bricks=max_active_bricks,
                adaptive_heads=adaptive_heads,
            )
            out_full[:, sun_seq_offset : sun_seq_offset + k_sun_gpu.size(1)].copy_(osun, non_blocking=not out_cpu)
            del q_sun_gpu, kh, vh, osun

        session.close()
        return out_full
