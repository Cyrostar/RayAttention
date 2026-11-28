#pragma once

// ============================================================================
// Host-to-CUDA ABI Boundary (`ray_attn_kernels.h`)
//
// Shared between PyTorch C++ host modules (`csrc/ray_attn_ext.cpp`, `csrc/host/*.h`)
// and pure CUDA translation units (`csrc/*.cu`).
//
// Design conventions for contributors:
//   1. Zero PyTorch / ATen / CUDA Runtime types appear in this header so both
//      MSVC/GCC (`.cpp`) and `nvcc` (`.cu`) parse it identically with C linkage.
//   2. `stream_ptr` is an opaque `cudaStream_t` (`reinterpret_cast<void*>(stream)`).
//   3. `scalar_type_code` encodes tensor element type: `0 = FP16`, `1 = BF16`, `2 = FP32`.
//   4. `(causal_span, causal_prefix, causal_vid_end)` carries three masking modes:
//        - `causal_span == 0`: unmasked spatial/spatiotemporal routing.
//        - `causal_span  > 0`: uniform block-causal span (`B_f * grid_h * grid_w`).
//        - `causal_span  < 0`: `RAY_SPAN_*` sentinel (`-1..-4`), with `(causal_prefix, causal_vid_end)`
//          holding the low/high 32 bits of a device `const RayMaskDesc*` pointer.
// ============================================================================

#include <cstdint>

extern "C" {

// ----------------------------------------------------------------------------
// 1. Brick Topology LUTs, Ragged `cu_seqlens` Causal Indices, & Regional Masks
//    Implemented in: `csrc/ray_attn_bricks_router.cu`
// ----------------------------------------------------------------------------

void launch_build_3d_brick_lut(
    void* stream_ptr,
    int32_t* brick_to_seq,
    int32_t* brick_valid_count,
    void* brick_coords,
    int64_t seq_len,
    int64_t grid_t,
    int64_t grid_h,
    int64_t grid_w,
    int64_t num_sink_tokens,
    int64_t num_vid_bricks,
    int64_t num_kv_bricks);

void launch_build_varlen_brick_lut(
    void* stream_ptr,
    int32_t* brick_to_seq,
    int32_t* brick_valid_count,
    void* brick_coords,
    const int32_t* cu_seqlens,
    const void* seg_grids_int4,
    const int32_t* seg_brk_offsets,
    int32_t num_segs,
    int64_t num_kv_bricks);

void launch_build_varlen_token_causal(
    void* stream_ptr,
    int32_t* q_causal_blk,
    int32_t* k_causal_blk,
    const int32_t* cu_seqlens,
    const void* seg_grids_int4,
    const int32_t* seg_cblk_frames,
    int32_t num_segs,
    int64_t total_tokens);

void launch_prepare_brick_mask_meta(
    void* stream_ptr,
    void* out_desc_ptr,
    uint32_t* brick_reg_masks,
    void* brick_cblk_mm_int4,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const uint8_t* region_ids,
    const uint32_t* allow_masks,
    const int32_t* q_causal_blk,
    const int32_t* k_causal_blk,
    int64_t b_reg_count,
    int64_t seq_len,
    int64_t num_kv_bricks,
    int64_t reg_b_stride,
    int64_t allow_b_stride,
    int64_t brk_reg_b_stride,
    int32_t uni_causal_span,
    int32_t uni_causal_prefix,
    int32_t uni_causal_vid_end);

// ----------------------------------------------------------------------------
// 2. RoPE Packing & Fused Pre-Attention QKNorm + RoPE + Deterministic Stats
//    Implemented in: `csrc/ray_attn_rope_norm.cu`
// ----------------------------------------------------------------------------

void launch_pack_ltx_rope(
    void* stream_ptr,
    int rot_type_code,
    int out_type_code,
    const void* rot_matrix,
    void* cos_sin_out,
    int64_t total_bsh,
    int rope_mode,
    int half_d);

void launch_pack_cos_sin_pair(
    void* stream_ptr,
    int cs_type_code,
    int head_dim,
    const void* cos_in,
    const void* sin_in,
    void* cos_sin_out,
    int64_t total_bsh,
    int rope_mode);

void launch_moss_situ_ffn_act(
    void* stream_ptr,
    int scalar_type_code,
    const void* up_gate_in,
    void* act_out,
    int64_t num_rows,
    int64_t ffn_dim);

void launch_fused_rmsnorm_rope_qk_stats(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_in,
    const void* K_in,
    const void* V_in,
    const void* wq,
    const void* wk,
    const void* cos_sin_q,
    const void* cos_sin_k,
    int cs_q_type_code,
    int cs_k_type_code,
    void* Q_out,
    void* K_out,
    float* mu_K,
    float* v_scale,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t h_q_count,
    int64_t h_kv_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_kv_rope_count,
    bool smooth_k);

void launch_fused_mmdit_qkv_pack_stats(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_img, int64_t q_img_b_stride, int64_t q_img_s_stride,
    const void* K_img, int64_t k_img_b_stride, int64_t k_img_s_stride,
    const void* V_img, int64_t v_img_b_stride, int64_t v_img_s_stride,
    const void* Q_txt, int64_t q_txt_b_stride, int64_t q_txt_s_stride,
    const void* K_txt, int64_t k_txt_b_stride, int64_t k_txt_s_stride,
    const void* V_txt, int64_t v_txt_b_stride, int64_t v_txt_s_stride,
    const void* wq_img, bool wq_img_per_head,
    const void* wk_img, bool wk_img_per_head,
    const void* wq_txt, bool wq_txt_per_head,
    const void* wk_txt, bool wk_txt_per_head,
    const void* cos_sin_q,
    const void* cos_sin_k,
    void* Q_joint,
    void* K_joint,
    void* V_joint,
    float* mu_K,
    float* v_scale,
    float eps,
    int64_t batch_size,
    int64_t s_img,
    int64_t s_txt,
    int64_t h_q_count,
    int64_t h_kv_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_kv_rope_count,
    bool smooth_k);

// ----------------------------------------------------------------------------
// 3. SM Occupancy Queries & In-VRAM Forward Attention Pipeline
//    Implemented in: `csrc/ray_attn_fwd_mma_d128.cu` & `csrc/ray_attn_bricks_router.cu`
// ----------------------------------------------------------------------------

int query_dense_mma_max_blocks_per_sm(int head_dim);
int query_sparse_mma_max_blocks_per_sm(int head_dim);
int query_dense_nvfp4_max_blocks_per_sm(int head_dim);
int query_sparse_nvfp4_max_blocks_per_sm(int head_dim);
int is_nvfp4_compiled_sm120a();
int query_dense_sm80_max_blocks_per_sm(int head_dim);
int query_sparse_sm80_max_blocks_per_sm(int head_dim);
int query_dense_sm100_max_blocks_per_sm(int head_dim);
int query_sparse_sm100_max_blocks_per_sm(int head_dim);
int is_sm100_tcgen05_compiled();

void set_ray_router_policy(int router_mode, int imp_mode);
int get_ray_router_mode();
int get_ray_imp_mode();

// ----------------------------------------------------------------------------
// 6. GGUF Zero-Spill Unpack, Clip-Free Row-Amax, & FP8 / MXFP8 Pre-Quantizer
//    Implemented in: `csrc/ray_attn_gguf.cu`
// ----------------------------------------------------------------------------

int launch_gguf_dequant(
    void* stream_ptr,
    const uint8_t* raw_in,
    void* out_ptr,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    int out_dtype_code);

int launch_gguf_extract_row_amax(
    void* stream_ptr,
    const uint8_t* raw_in,
    float* row_amax_out,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    bool exact);

int launch_gguf_dequant_to_fp8(
    void* stream_ptr,
    const uint8_t* raw_in,
    const float* w_inv_row_scale,
    uint8_t* fp8_out,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes);

int launch_gguf_dequant_to_mxfp8(
    void* stream_ptr,
    const uint8_t* raw_in,
    uint8_t* fp8_out,
    uint8_t* ue8m0_scale_out,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    bool swizzled_scales);

int launch_gguf_quant_act_fp8(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    float* row_amax_out,
    int64_t rows,
    int64_t cols);

int launch_gguf_quant_act_mxfp8(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    uint8_t* ue8m0_scale_out,
    int64_t rows,
    int64_t cols,
    bool swizzled_scales);

int launch_gguf_fp8_rescale_epilogue(
    void* stream_ptr,
    int mm_type_code,
    int out_type_code,
    const void* mm_out,
    const float* x_row_amax,
    const float* w_row_amax,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t rows,
    int64_t cols);

int launch_gguf_stage_c_to_fp8_row(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* fp8_row_out,
    float* row_amax_out,
    int64_t rows,
    int num_heads,
    int head_dim);

int launch_gguf_stage_c_to_mxfp8(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* mxfp8_out,
    uint8_t* ue8m0_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim,
    bool swizzled_scales);

void launch_precompute_head_stats_nhd(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* K_nhd,
    const void* V_nhd,
    const void* cos_sin_k,
    float* mu_K,
    float* v_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t h_kv_count,
    bool smooth_k,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count);

void launch_ray_attn_nhd_forward(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_nhd,
    const void* K_nhd,
    const void* V_nhd,
    const void* cos_sin_q,
    const void* cos_sin_k,
    const void* gate_logits_bsh,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const void* brick_coords,
    float* mu_K,
    float* v_scale,
    int8_t* Q_int8,
    float* Q_scale,
    int8_t* K_int8,
    float* K_scale,
    uint8_t* V_fp8_T,
    void* Q_bar,
    void* K_bar,
    int8_t* K_mp_int8,
    uint8_t* V_mp_fp8,
    void* mp_meta,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    void* stats_full_out,
    void* output_nhd,
    void* output_aux_nhd,
    float* lse_bhs,
    float sm_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t out_seq_len,
    int64_t aux_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_q_sb,
    int64_t q_win_sb,
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks,
    int64_t active_stride,
    int64_t skipped_stride,
    bool dense_mode,
    bool use_multipole,
    bool use_macro,
    int mid_mp_slabs,
    bool smooth_k,
    bool precomputed_stats,
    bool adaptive_heads,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start,
    int gate_mode,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    int quant_mode,
    float* out_scale_pri,
    float* out_scale_aux);

// ----------------------------------------------------------------------------
// 4. Constant-VRAM Out-of-Core Streaming Launchers
//    Implemented in: `csrc/ray_attn_bricks_router.cu`
// ----------------------------------------------------------------------------

void launch_accum_kv_slab_stats(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* K_slab,
    const void* V_slab,
    float* k_sum_accum,
    float* v_max_accum,
    int64_t batch_size,
    int64_t slab_seq_len,
    int64_t h_kv_count,
    bool smooth_k);

void launch_finalize_kv_slab_stats(
    void* stream_ptr,
    const float* k_sum_accum,
    const float* v_max_accum,
    float* mu_K,
    float* v_scale,
    int64_t total_seq_len,
    int64_t total_elems,
    bool smooth_k);

void launch_ingest_kv_slab_multipoles(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* K_slab,
    const void* V_slab,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const float* mu_K,
    const float* v_scale,
    void* K_bar,
    int8_t* K_mp_int8,
    uint8_t* V_mp_fp8,
    void* mp_meta,
    float sm_scale,
    int64_t batch_size,
    int64_t brk_start,
    int64_t brk_count,
    int64_t slab_seq_offset,
    int64_t slab_seq_len,
    int64_t h_kv_count,
    int64_t num_kv_bricks,
    int64_t mp_stride_bricks,
    int quant_mode);

void launch_build_macro_multipoles(
    void* stream_ptr,
    int head_dim,
    int8_t* K_mp_int8,
    uint8_t* V_mp_fp8,
    void* mp_meta,
    int64_t total_hkv,
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks,
    int quant_mode);

void launch_stream_attend_halo_window(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_win,
    const void* K_halo,
    const void* V_halo,
    const void* K_sun,
    const void* V_sun,
    const void* gate_logits_win,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const void* brick_coords,
    const float* mu_K,
    const float* v_scale,
    const void* K_bar,
    const int8_t* K_mp_int8,
    const uint8_t* V_mp_fp8,
    const void* mp_meta,
    int8_t* K_int8_pool,
    float* K_scale_pool,
    uint8_t* V_fp8_T_pool,
    int32_t* pool_brick_valid,
    int8_t* Q_int8,
    float* Q_scale,
    void* Q_bar,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    void* Out_win,
    float sm_scale,
    int64_t batch_size,
    int64_t total_seq_len,
    int64_t q_seq_offset,
    int64_t q_seq_len,
    int64_t halo_seq_offset,
    int64_t halo_seq_len,
    int64_t sun_seq_offset,
    int64_t sun_seq_len,
    int64_t h_q_count,
    int64_t h_kv_count,
    int64_t m_sb_start,
    int64_t m_sb_win_total,
    int64_t q_sub_win_sb,
    int64_t halo_brk_start,
    int64_t halo_brk_end,
    int64_t num_vid_bricks,
    int64_t pool_bricks,
    int64_t num_kv_bricks,
    int64_t mp_stride_bricks,
    int64_t active_stride,
    int64_t skipped_stride,
    bool use_macro,
    int mid_mp_slabs,
    bool adaptive_heads,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    int quant_mode);

// ----------------------------------------------------------------------------
// 5. Autograd Backward Pass Launchers (`Prepass`, `dQ`, `dKV`, `RMSNorm+InvRoPE`)
//    Implemented in: `csrc/ray_attn_bwd_prep.cu` (dispatching to `bwd_bf16_*` & `bwd_fp8_*`)
// ----------------------------------------------------------------------------

void launch_ray_attn_bwd_prepass(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* dO_pri, int64_t do_pri_b_stride, int64_t do_pri_s_stride,
    const void* O_pri,  int64_t o_pri_b_stride,  int64_t o_pri_s_stride,
    const void* dO_aux, int64_t do_aux_b_stride, int64_t do_aux_s_stride,
    const void* O_aux,  int64_t o_aux_b_stride,  int64_t o_aux_s_stride,
    const void* gate_bsh,
    float* delta_bhs,
    void* do_raw_nhd,
    void* dgate_out,
    bool dgate_fp32,
    int gate_mode,
    int64_t batch_size,
    int64_t s_pri,
    int64_t s_aux,
    int64_t s_delta,
    int64_t h_q_count);

void launch_ray_attn_bwd_dq(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_nhd,
    const void* K_nhd,
    const void* V_nhd,
    const void* dO_raw_nhd,
    const float* lse_bhs,
    const float* delta_bhs,
    const void* cos_sin_q,
    const void* cos_sin_k,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const void* brick_coords,
    float* mu_K,
    float* v_scale,
    void* Q_sb,
    void* dO_sb,
    float* lse_sb,
    float* delta_sb,
    void* K_brk,
    void* V_brk,
    void* Q_bar,
    void* K_bar,
    void* K_mp_t,
    void* V_mp_t,
    float* mp_log2w,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    void* dq_pri_nhd,
    void* dq_aux_nhd,
    float* dK_mp_f32,
    float* dV_mp_f32,
    float sm_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t out_seq_len,
    int64_t aux_seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_q_sb,
    int64_t q_win_sb,
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks,
    int64_t active_stride,
    int64_t skipped_stride,
    bool dense_mode,
    bool use_multipole,
    bool use_macro,
    int mid_mp_slabs,
    bool smooth_k,
    bool adaptive_heads,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    float* q_fp8_sc,
    float* kv_fp8_sc,
    bool bwd_fp8);

void launch_ray_attn_bwd_dkv(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_nhd,
    const void* K_nhd,
    const void* V_nhd,
    const void* dO_raw_nhd,
    const float* lse_bhs,
    const float* delta_bhs,
    const void* cos_sin_q,
    const void* cos_sin_k,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const void* brick_coords,
    const float* dK_mp_f32,
    const float* dV_mp_f32,
    float* mu_K,
    float* v_scale,
    void* Q_sb,
    void* dO_sb,
    float* lse_sb,
    float* delta_sb,
    void* K_brk,
    void* V_brk,
    void* Q_bar,
    void* K_bar,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    int32_t* kv_csr_counts,
    int32_t* kv_csr_offsets,
    int32_t* kv_csr_cursors,
    void* kv_csr_edges,
    void* dk_pri_nhd,
    void* dv_pri_nhd,
    void* dk_aux_nhd,
    void* dv_aux_nhd,
    float sm_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t kv_pri_seq_len,
    int64_t kv_aux_seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_q_sb,
    int64_t num_kv_bricks,
    int64_t mp_head_poles,
    int64_t active_stride,
    int64_t skipped_stride,
    int64_t max_edges_per_hkv,
    bool dense_mode,
    bool use_multipole,
    bool reuse_bwd_ws,
    int mid_mp_slabs,
    bool smooth_k,
    bool adaptive_heads,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    float* q_fp8_sc,
    float* kv_fp8_sc,
    bool bwd_fp8);

void launch_per_head_rmsnorm_inv_rope_bwd(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* dz_nhd,
    const void* x_in,
    int64_t x_b_stride,
    int64_t x_s_stride,
    const float* w_f32,
    bool w_per_head,
    const float* cos_sin,
    void* dx_out,
    float* dw_f32,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t cs_s_start,
    int64_t s_tot_cs,
    int64_t h_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count);

void launch_full_row_rmsnorm_inv_rope_bwd(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* dz_nhd,
    const void* x_nhd,
    const void* w_hd,
    const float* cos_sin,
    void* dx_out,
    float* dw_f32,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t h_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count);

// ----------------------------------------------------------------------------
// 7. Zero-Spill `INT8 ConvRot` Activation/Weight Quantizer, Dequantizer, & `W8A8`
//    Implemented in: `csrc/ray_attn_convrot.cu`
// ----------------------------------------------------------------------------

int launch_convrot_quant_act_int8(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    int8_t* q_out,
    float* row_scale_out,
    int64_t rows,
    int64_t cols,
    bool convrot,
    int group_size);

int launch_convrot_dequant_weight(
    void* stream_ptr,
    const int8_t* qweight,
    const float* w_scale,
    bool scale_per_row,
    void* out_ptr,
    int64_t rows,
    int64_t cols,
    bool convrot,
    int group_size,
    int out_type_code);

int launch_convrot_int8_rescale_epilogue(
    void* stream_ptr,
    const int32_t* mm_i32,
    const float* x_scale,
    const float* w_scale,
    bool w_scale_per_col,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t rows,
    int64_t cols,
    int out_type_code);

int launch_convrot_int8_gemv_dequant(
    void* stream_ptr,
    const int8_t* x_q,
    const int8_t* w_q,
    const float* x_scale,
    const float* w_scale,
    bool w_scale_per_row,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim,
    int out_type_code);

int launch_convrot_stage_c_quant_int8(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    int8_t* q_out,
    float* row_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim,
    bool convrot,
    int group_size);

int launch_convrot_quant_tensorwise_int8(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    const float* ext_scale_in,
    int8_t* q_out,
    float* scale_out,
    int64_t total_elems);

// ----------------------------------------------------------------------------
// 8. Zero-Unpack `FP8` Linear Weight Unpack/Quant, Activation Quantizers,
//    Epilogue, GEMV, & Block MMA (`csrc/cuda/ray_attn_fp8_*.cu`)
// ----------------------------------------------------------------------------

int launch_fp8_dequant_weight(
    void* stream_ptr,
    const uint8_t* qweight,
    bool is_e5m2,
    const float* w_scale,
    int scale_mode,
    int block_n,
    int block_k,
    int64_t w_sb_k,
    void* out_ptr,
    int out_type_code,
    int64_t rows,
    int64_t cols);

int launch_fp8_quant_weight(
    void* stream_ptr,
    int in_type_code,
    const void* w_in,
    uint8_t* fp8_out,
    float* scale_out,
    int scale_mode,
    int block_n,
    int block_k,
    int64_t rows,
    int64_t cols,
    bool is_e5m2);

int launch_fp8_quant_act_dynamic(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    float* row_scale_out,
    int64_t rows,
    int64_t cols,
    bool is_e5m2);

int launch_fp8_quant_act_static(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    const float* input_scale,
    uint8_t* fp8_out,
    int64_t total_elems,
    bool is_e5m2);

int launch_fp8_quant_act_block128(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    float* blk_scale_out,
    int64_t rows,
    int64_t cols,
    bool is_e5m2);

int launch_fp8_rescale_epilogue(
    void* stream_ptr,
    int mm_type_code,
    int out_type_code,
    const void* mm_out,
    const float* x_scale,
    bool x_per_row,
    const float* w_scale,
    int w_scale_mode,
    float global_scale,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t rows,
    int64_t cols);

int launch_fp8_small_m_gemv(
    void* stream_ptr,
    const uint8_t* x_fp8,
    const uint8_t* w_fp8,
    bool x_is_e5m2,
    bool w_is_e5m2,
    const float* x_scale,
    int x_scale_mode,
    const float* w_scale,
    int w_scale_mode,
    int block_n,
    int block_k,
    int64_t x_sb_k,
    int64_t w_sb_k,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int out_type_code,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim);

int launch_fp8_block128_mma(
    void* stream_ptr,
    const uint8_t* x_fp8,
    const uint8_t* w_fp8,
    const float* x_scale,
    int x_scale_mode,
    const float* w_scale,
    int w_scale_mode,
    int block_n,
    int block_k,
    int64_t x_sb_k,
    int64_t w_sb_k,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int out_type_code,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim);

int launch_fp8_stage_c_to_row(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* fp8_row_out,
    float* row_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim);

int launch_fp8_stage_c_to_static(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    const float* input_scale,
    uint8_t* fp8_out,
    int64_t rows,
    int num_heads,
    int head_dim);

int launch_fp8_stage_c_to_block128(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* fp8_blk_out,
    float* blk_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim);

} // extern "C"
