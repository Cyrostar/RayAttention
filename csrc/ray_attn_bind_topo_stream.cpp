// ============================================================================
// Parallel Host C++ Translation Unit: Brick Topology, RoPE Packers, & Streaming
//
// Registers `TORCH_LIBRARY` schemas & C++ implementations for `ray_attn_topology_rope.h`
// and `ray_attn_stream_host.h` with zero `pybind11` / `libtorch_python` coupling.
// ============================================================================

#include "host/ray_attn_topology_rope.h"
#include "host/ray_attn_stream_host.h"

namespace ray_attn {
namespace host {

void register_topo_stream_ops(torch::Library& m) {
    // 1. Spatiotemporal / Spatial Brick Topology, Ragged Varlen, & RoPE Packers
    m.def(
        "build_3d_brick_lut(Tensor ref_tensor, int seq_len, int grid_t, int grid_h, int grid_w, "
        "int num_sink_tokens=0) -> Tensor[]",
        &build_3d_brick_lut);
    m.def(
        "build_varlen_brick_lut(Tensor ref_tensor, Tensor cu_seqlens, Tensor seg_grids, "
        "Tensor seg_brk_offsets, int num_kv_bricks) -> Tensor[]",
        &build_varlen_brick_lut);
    m.def(
        "build_varlen_token_causal(Tensor ref_tensor, Tensor cu_seqlens, Tensor seg_grids, "
        "Tensor seg_cblk_frames, int total_tokens) -> Tensor",
        &build_varlen_token_causal);
    m.def(
        "pack_ltx_rope(Tensor rot_matrix, bool split_pe=True, bool keep_dtype=False) -> Tensor",
        &pack_ltx_rope);
    m.def(
        "pack_cos_sin(Tensor cos_in, Tensor sin_in, bool split_pe=True) -> Tensor",
        &pack_cos_sin);
    m.def(
        "moss_situ_ffn_act(Tensor up_gate) -> Tensor",
        &moss_situ_ffn_act);

    // 2. Out-of-Core Slab-Streaming Attention Primitives (100K - 1M+ Tokens)
    m.def(
        "stream_accum_kv_stats(Tensor K_slab, Tensor V_slab, Tensor(a!) k_sum_accum, "
        "Tensor(b!) v_max_accum, bool smooth_k=True) -> ()",
        &stream_accum_kv_stats);
    m.def(
        "stream_finalize_kv_stats(Tensor k_sum_accum, Tensor v_max_accum, Tensor(a!) mu_K, "
        "Tensor(b!) v_scale, int total_seq_len, bool smooth_k=True) -> ()",
        &stream_finalize_kv_stats);
    m.def(
        "stream_ingest_kv_multipoles(Tensor K_slab, Tensor V_slab, Tensor brick_to_seq, "
        "Tensor brick_valid_count, Tensor mu_K, Tensor v_scale, Tensor(a!) K_bar, "
        "Tensor(b!) K_mp_int8, Tensor(c!) V_mp_fp8, Tensor(d!) mp_meta, float sm_scale, "
        "int brk_start, int brk_count, int slab_seq_offset, int mp_stride_bricks, "
        "bool qk_fp8=False, bool pv_fp4=False, bool nvfp4=False) -> ()",
        &stream_ingest_kv_multipoles);
    m.def(
        "stream_build_macro_multipoles(Tensor(a!) K_mp_int8, Tensor(b!) V_mp_fp8, "
        "Tensor(c!) mp_meta, int total_hkv, int num_kv_bricks, int num_macro_groups, "
        "int mp_stride_bricks, bool qk_fp8=False, bool pv_fp4=False, bool nvfp4=False) -> ()",
        &stream_build_macro_multipoles);
    m.def(
        "stream_attend_halo_window(Tensor Q_win, Tensor K_halo, Tensor V_halo, "
        "Tensor brick_to_seq, Tensor brick_valid_count, Tensor brick_coords, "
        "Tensor mu_K, Tensor v_scale, Tensor K_bar, Tensor K_mp_int8, Tensor V_mp_fp8, "
        "Tensor mp_meta, int mp_stride_bricks, Tensor? K_sun=None, Tensor? V_sun=None, "
        "Tensor? gate_logits_win=None, int total_seq_len=0, int q_seq_offset=0, "
        "int halo_seq_offset=0, int sun_seq_offset=0, int m_sb_start=0, int m_sb_win_total=0, "
        "int halo_brk_start=0, int halo_brk_end=0, int num_vid_bricks=0, float sm_scale=0.0, "
        "int mid_mp_slabs=4, bool adaptive_heads=True, int radius_t=1, int radius_h=1, "
        "int radius_w=1, float sem_margin=1.4, int max_active_bricks=160, "
        "bool keep_temporal_anchors=True, int causal_span=0, int causal_prefix=0, "
        "int causal_vid_end=0, bool qk_fp8=False, bool pv_fp4=False, bool nvfp4=False) -> Tensor",
        &stream_attend_halo_window);
}

} // namespace host
} // namespace ray_attn
