// ============================================================================
// Parallel CUDA Translation Unit: Brick LUTs, Router, Forward Pipeline, & Streaming
//
// Owns host launchers and pipeline orchestration for:
//   - `csrc/cuda/ray_attn_bricks.cuh`   : 2D/3D/Varlen LUTs, regional mask meta, Q/KV gather
//   - `csrc/cuda/ray_attn_router.cuh`   : Tensor-Core coarse centroid router & head importance
//   - `csrc/cuda/ray_attn_windowed.cuh` : Tier-2 Macro-Multipoles, 2-tier list compaction,
//                                         and constant-VRAM out-of-core halo streaming
//
// Note: The heavy register-bound forward MMA kernels themselves live in
// `ray_attn_fwd_mma_d{64,96,128,256}.cu` and are invoked via `cu::launch_fwd_mma_any`.
// ============================================================================

#include "ray_attn_kernels.h"
#include "cuda/ray_attn_cu_internal.h"
#include "cuda/ray_attn_bricks.cuh"
#include "cuda/ray_attn_router.cuh"
#include "cuda/ray_attn_windowed.cuh"

using namespace ray_attn;

namespace {

static int g_router_mode = RAY_ROUTER_DEADZONE_MOMENT;
static int g_imp_mode    = RAY_IMP_CUMULANT_MASS;

// Computes per-KV-head `mu_K` (key mean for `smooth_k`) and `v_scale` (per-channel V max):
//   - Short sequences or high head counts (`s_tiles == 1`) run a single-CTA-per-head pass.
//   - Long sequences with modest `B * H_kv` stripe across up to 32 sequence CTAs per head
//     using associative `Q40.23` fixed-point `int64` accumulation for bit-exact determinism.
template <typename data_t, int D>
void dispatch_head_stats_nhd(
    cudaStream_t stream,
    const void* K_nhd,
    const void* V_nhd,
    const void* cos_sin_k,
    float* mu_K,
    float* v_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    bool smooth_k,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start)
{
    const int64_t total_hkv = batch_size * h_kv_count;
    if (total_hkv <= 0) return;

    int64_t s_tiles = 1;
    if (seq_len > 1024 && total_hkv < 340 && h_kv_stats_stride == h_kv_count) {
        int64_t max_tiles = (seq_len + 255) / 256;
        int64_t target_tiles = (680 + total_hkv - 1) / total_hkv;
        s_tiles = (target_tiles < max_tiles) ? target_tiles : max_tiles;
        if (s_tiles > 32) s_tiles = 32;
        if (s_tiles < 1) s_tiles = 1;
    }

    if (s_tiles <= 1) {
        compute_head_stats_nhd_kernel<data_t, D><<<static_cast<unsigned int>(total_hkv), 256, 0, stream>>>(
            static_cast<const data_t*>(K_nhd),
            static_cast<const data_t*>(V_nhd),
            static_cast<const float*>(cos_sin_k),
            mu_K,
            v_scale,
            seq_len,
            h_kv_count,
            h_kv_stride,
            h_kv_stats_stride,
            smooth_k,
            rope_mode,
            b_rope_count,
            rope_seq_offset,
            rope_seq_len,
            h_kv_rope_count,
            h_kv_rope_start
        );
    } else {
        const int64_t total_elems = total_hkv * D;
        const size_t stat_bytes   = static_cast<size_t>(total_elems) * sizeof(float);
        cudaMemsetAsync(v_scale, 0, stat_bytes, stream);
        unsigned long long* mu_i64 = nullptr;
        if (smooth_k) {
            mu_i64 = reinterpret_cast<unsigned long long*>(mu_K + total_elems);
            cudaMemsetAsync(mu_i64, 0, static_cast<size_t>(total_elems) * sizeof(unsigned long long), stream);
        } else {
            cudaMemsetAsync(mu_K, 0, stat_bytes, stream);
        }

        dim3 grid(static_cast<unsigned int>(s_tiles), static_cast<unsigned int>(total_hkv));
        compute_head_stats_2d_nhd_kernel<data_t, D><<<grid, 256, 0, stream>>>(
            static_cast<const data_t*>(K_nhd),
            static_cast<const data_t*>(V_nhd),
            static_cast<const float*>(cos_sin_k),
            mu_i64,
            v_scale,
            seq_len,
            h_kv_count,
            h_kv_stride,
            h_kv_stats_stride,
            smooth_k,
            rope_mode,
            b_rope_count,
            rope_seq_offset,
            rope_seq_len,
            h_kv_rope_count,
            h_kv_rope_start
        );

        if (smooth_k && total_elems > 0) {
            cu::launch_finalize_mu_k_i64(stream, mu_i64, mu_K, total_elems);
        }
    }
}

template <typename data_t, int D>
void dispatch_ray_attn_pipeline(
    cudaStream_t stream,
    int scalar_type_code,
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
    float* out_scale_aux)
{
    constexpr int KV_THREADS = (D == 64) ? 128 : 256;

    const int64_t total_hq  = batch_size * h_q_count;
    const int64_t total_hkv = batch_size * h_kv_count;
    const bool causal_dense   = (dense_mode && causal_span != 0);
    const bool need_centroids = !dense_mode;

    // Phase 1: Per-KV-head centering (`mu_K`) & V dynamic-range scan (`v_scale`), unless precomputed.
    if (!precomputed_stats) {
        dispatch_head_stats_nhd<data_t, D>(
            stream, K_nhd, V_nhd, cos_sin_k, mu_K, v_scale,
            batch_size, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride,
            smooth_k, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len,
            h_kv_rope_count, h_kv_rope_start
        );
    }

    // Phase 1B: Crest-adaptive per-KV-head outlier check (`quant_mode == RAY_QUANT_FP4_FP4`, < 2.5 us).
    if (quant_mode == RAY_QUANT_FP4_FP4 && total_hkv > 0) {
        detect_qk_outlier_heads_kernel<data_t, D><<<static_cast<unsigned int>(total_hkv), 256, 0, stream>>>(
            static_cast<const data_t*>(Q_nhd),
            static_cast<const data_t*>(K_nhd),
            static_cast<const data_t*>(V_nhd),
            static_cast<const float*>(cos_sin_q),
            static_cast<const float*>(cos_sin_k),
            smooth_k ? mu_K : nullptr,
            v_scale,
            seq_len,
            h_q_count, h_q_stride,
            h_kv_count, h_kv_stride, h_kv_stats_stride,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len,
            h_q_rope_count, h_q_rope_start,
            h_kv_rope_count, h_kv_rope_start
        );
    }

    // Phase 2: Gather 64-token KV bricks, apply WHT_D + INT8/FP8/NVFP4 quantization, and emit Tier-1 multipoles.
    dim3 kv_grid(static_cast<unsigned int>(num_kv_bricks), static_cast<unsigned int>(total_hkv));
    gather_quant_kv_bricks_nhd_kernel<data_t, D><<<kv_grid, KV_THREADS, 0, stream>>>(
        static_cast<const data_t*>(K_nhd),
        static_cast<const data_t*>(V_nhd),
        static_cast<const float*>(cos_sin_k),
        brick_to_seq, brick_valid, mu_K, v_scale,
        K_int8, K_scale, V_fp8_T,
        static_cast<__half*>(K_bar),
        K_mp_int8, V_mp_fp8, static_cast<float4*>(mp_meta),
        sm_scale, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride,
        num_kv_bricks, mp_stride_bricks, need_centroids,
        rope_mode, b_rope_count, rope_seq_offset, rope_seq_len,
        h_kv_rope_count, h_kv_rope_start, quant_mode
    );

    // Phase 3: Collapse groups of 16 Tier-1 bricks into 4 Tier-2 Macro-Multipoles for long contexts.
    const bool eff_macro = (!dense_mode && use_multipole && use_macro && num_macro_groups > 0 && mid_mp_slabs > 0);
    if (eff_macro) {
        dim3 m_grid(static_cast<unsigned int>(num_macro_groups), static_cast<unsigned int>(total_hkv));
        build_macro_multipoles_kernel<D><<<m_grid, D, 0, stream>>>(
            K_mp_int8, V_mp_fp8, static_cast<float4*>(mp_meta),
            num_kv_bricks, num_macro_groups, mp_stride_bricks,
            quant_mode, v_scale, h_kv_count, h_kv_stats_stride
        );
    }

    cu::ensure_fwd_mma_smem_any(scalar_type_code, D, quant_mode);

    const int32_t i_seq   = static_cast<int32_t>(seq_len);
    const int32_t i_out   = static_cast<int32_t>(out_seq_len);
    const int32_t i_aux   = static_cast<int32_t>(aux_seq_len);
    const int32_t i_hq    = static_cast<int32_t>(h_q_count);
    const int32_t i_hqs   = static_cast<int32_t>(h_q_stride);
    const int32_t i_hkv   = static_cast<int32_t>(h_kv_count);
    const int32_t i_sts   = static_cast<int32_t>(h_kv_stats_stride);
    const int32_t i_nbr   = static_cast<int32_t>(num_kv_bricks);
    const int32_t i_mpstr = static_cast<int32_t>(mp_stride_bricks);
    const int32_t i_astr  = static_cast<int32_t>(active_stride);
    const int32_t i_sstr  = static_cast<int32_t>(skipped_stride);

    const int64_t step_q_sb   = (q_win_sb > 0 && q_win_sb < num_q_sb) ? q_win_sb : num_q_sb;
    const int64_t lse_seq_len = out_seq_len + ((output_aux_nhd != nullptr) ? aux_seq_len : 0);

    // Phase 4: Stream Query Super-Brick windows (`m_sb_start .. m_sb_start + cur_q_sb`):
    //   4a. Gather & quantize 128-token Q super-bricks (+ emit FP16 Q_bar centroids).
    //   4b. Route active fine bricks vs skipped Tier-1/Tier-2 multipoles (or causal/regional dense lists).
    //   4c. Execute DenseMMA or SparseMMA Tensor-Core attention + fused gate/FP8/scatter epilogue.
    for (int64_t m_sb_start = 0; m_sb_start < num_q_sb; m_sb_start += step_q_sb) {
        const int64_t cur_q_sb = (m_sb_start + step_q_sb <= num_q_sb) ? step_q_sb : (num_q_sb - m_sb_start);

        dim3 q_grid(static_cast<unsigned int>(cur_q_sb), static_cast<unsigned int>(total_hq));
        gather_quant_q_superbricks_nhd_kernel<data_t, D><<<q_grid, CTA_THREADS, 0, stream>>>(
            static_cast<const data_t*>(Q_nhd),
            static_cast<const float*>(cos_sin_q),
            brick_to_seq,
            smooth_k ? mu_K : nullptr,
            Q_int8,
            reinterpret_cast<float2*>(Q_scale),
            static_cast<__half*>(Q_bar),
            lse_bhs,
            sm_scale,
            seq_len, 0, seq_len, lse_seq_len,
            h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride,
            m_sb_start, cur_q_sb, need_centroids,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len,
            h_q_rope_count, h_q_rope_start, quant_mode, v_scale
        );

        if (causal_dense) {
            dim3 c_grid(static_cast<unsigned int>((cur_q_sb + 3) / 4), static_cast<unsigned int>(total_hq));
            compact_window_2tier_lists_kernel<<<c_grid, 128, 0, stream>>>(
                nullptr, nullptr, static_cast<const int4*>(brick_coords), brick_valid,
                active_indices, nullptr, static_cast<int4*>(brick_counts),
                m_sb_start, cur_q_sb, num_kv_bricks, num_kv_bricks, h_q_count,
                active_stride, 0, -1, -1, radius_t, radius_h, radius_w, 0,
                sem_margin, 0, keep_temporal_anchors, brick_to_seq,
                causal_span, causal_prefix, causal_vid_end, true
            );
        } else if (!dense_mode) {
            dim3 r_grid(
                static_cast<unsigned int>((cur_q_sb + 63) / 64),
                static_cast<unsigned int>((num_kv_bricks + 63) / 64),
                static_cast<unsigned int>(total_hq)
            );
            coarse_router_gemm_kernel<D><<<r_grid, 128, 0, stream>>>(
                static_cast<const __half*>(Q_bar), static_cast<const __half*>(K_bar),
                S_coarse, cur_q_sb, num_kv_bricks, h_q_count, h_kv_count
            );

            const float* head_imp_ptr = nullptr;
            if (adaptive_heads && head_importance != nullptr && h_q_count > 1) {
                dim3 imp_grid(static_cast<unsigned int>(h_q_count), static_cast<unsigned int>(batch_size));
                compute_head_importance_kernel<<<imp_grid, 256, 0, stream>>>(
                    S_coarse, static_cast<const int4*>(brick_coords), brick_valid,
                    head_importance, m_sb_start, cur_q_sb, num_kv_bricks, h_q_count,
                    radius_t, radius_h, radius_w, sem_margin, keep_temporal_anchors,
                    brick_to_seq, causal_span, causal_prefix, causal_vid_end, g_imp_mode
                );
                head_imp_ptr = head_importance;
            }

            dim3 c_grid(static_cast<unsigned int>((cur_q_sb + 3) / 4), static_cast<unsigned int>(total_hq));
            compact_window_2tier_lists_kernel<<<c_grid, 128, 0, stream>>>(
                S_coarse, head_imp_ptr, static_cast<const int4*>(brick_coords), brick_valid,
                active_indices, skipped_indices, static_cast<int4*>(brick_counts),
                m_sb_start, cur_q_sb, num_kv_bricks, num_kv_bricks, h_q_count,
                active_stride, skipped_stride, -1, -1,
                radius_t, radius_h, radius_w, eff_macro ? mid_mp_slabs : 0,
                sem_margin, max_active_bricks, keep_temporal_anchors,
                brick_to_seq, causal_span, causal_prefix, causal_vid_end, false, g_router_mode
            );

            if (stats_full_out != nullptr) {
                cudaMemcpy2DAsync(
                    static_cast<int4*>(stats_full_out) + m_sb_start,
                    static_cast<size_t>(num_q_sb) * sizeof(int4),
                    static_cast<const int4*>(brick_counts),
                    static_cast<size_t>(cur_q_sb) * sizeof(int4),
                    static_cast<size_t>(cur_q_sb) * sizeof(int4),
                    static_cast<size_t>(total_hq),
                    cudaMemcpyDeviceToDevice,
                    stream
                );
            }
        }

        // Negative `h_q_stride_signed` signals per-element `sigmoid(gate)` (`gate_mode == 2`)
        // to the MMA epilogue without consuming an extra kernel argument slot.
        const int32_t i_msbs       = static_cast<int32_t>(m_sb_start);
        const int32_t i_msbw       = static_cast<int32_t>(cur_q_sb);
        const int32_t i_hqs_signed = (gate_mode == 2) ? (-i_hqs) : i_hqs;
        const bool is_pure_dense   = (dense_mode && !causal_dense);
        const bool eff_mp          = (!causal_dense && use_multipole);

        cu::launch_fwd_mma_any(
            stream, scalar_type_code, D, q_grid,
            Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale,
            K_mp_int8, V_mp_fp8, mp_meta,
            brick_to_seq, brick_valid, active_indices, skipped_indices, brick_counts,
            gate_logits_bsh, output_nhd, output_aux_nhd, lse_bhs,
            i_seq, 0, i_out, i_aux,
            i_hq, i_hqs_signed, i_hkv, i_sts,
            i_msbs, i_msbw, i_nbr, i_mpstr,
            i_astr, i_sstr,
            causal_span, causal_prefix, causal_vid_end,
            -1, 0, 0,
            is_pure_dense, eff_mp, quant_mode,
            out_scale_pri, out_scale_aux
        );
    }
}

template <typename data_t, int D>
void dispatch_stream_attend_halo_window(
    cudaStream_t stream,
    int scalar_type_code,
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
    int quant_mode)
{
    constexpr int KV_THREADS = (D == 64) ? 128 : 256;

    const int64_t total_hq  = batch_size * h_q_count;
    const int64_t total_hkv = batch_size * h_kv_count;

    dim3 pack_grid(static_cast<unsigned int>(pool_bricks), static_cast<unsigned int>(total_hkv));
    pack_halo_kv_bricks_nhd_kernel<data_t, D><<<pack_grid, KV_THREADS, 0, stream>>>(
        static_cast<const data_t*>(K_halo),
        static_cast<const data_t*>(V_halo),
        static_cast<const data_t*>(K_sun),
        static_cast<const data_t*>(V_sun),
        brick_to_seq, brick_valid, mu_K, v_scale,
        K_int8_pool, K_scale_pool, V_fp8_T_pool, pool_brick_valid,
        halo_brk_start, halo_brk_end, num_vid_bricks, pool_bricks,
        halo_seq_offset, halo_seq_len, sun_seq_offset, sun_seq_len,
        h_kv_count, quant_mode
    );

    cu::ensure_fwd_mma_smem_any(scalar_type_code, D, quant_mode);
    const bool eff_macro = (use_macro && mp_stride_bricks > num_kv_bricks && mid_mp_slabs > 0);
    const int64_t step_sb = (q_sub_win_sb > 0 && q_sub_win_sb < m_sb_win_total) ? q_sub_win_sb : m_sb_win_total;

    for (int64_t sub_off = 0; sub_off < m_sb_win_total; sub_off += step_sb) {
        const int64_t cur_sb       = (sub_off + step_sb <= m_sb_win_total) ? step_sb : (m_sb_win_total - sub_off);
        const int64_t cur_m_global = m_sb_start + sub_off;

        dim3 q_grid(static_cast<unsigned int>(cur_sb), static_cast<unsigned int>(total_hq));
        gather_quant_q_superbricks_nhd_kernel<data_t, D><<<q_grid, CTA_THREADS, 0, stream>>>(
            static_cast<const data_t*>(Q_win), nullptr, brick_to_seq, nullptr,
            Q_int8, reinterpret_cast<float2*>(Q_scale), static_cast<__half*>(Q_bar), nullptr,
            sm_scale, total_seq_len, q_seq_offset, q_seq_len, 0,
            h_q_count, h_q_count, h_kv_count, h_kv_count,
            cur_m_global, cur_sb, true, 0, 1, 0, total_seq_len, 1, 0, quant_mode, v_scale
        );

        dim3 r_grid(
            static_cast<unsigned int>((cur_sb + 63) / 64),
            static_cast<unsigned int>((num_kv_bricks + 63) / 64),
            static_cast<unsigned int>(total_hq)
        );
        coarse_router_gemm_kernel<D><<<r_grid, 128, 0, stream>>>(
            static_cast<const __half*>(Q_bar), static_cast<const __half*>(K_bar),
            S_coarse, cur_sb, num_kv_bricks, h_q_count, h_kv_count
        );

        const float* head_imp_ptr = nullptr;
        if (adaptive_heads && head_importance != nullptr && h_q_count > 1) {
            dim3 imp_grid(static_cast<unsigned int>(h_q_count), static_cast<unsigned int>(batch_size));
            compute_head_importance_kernel<<<imp_grid, 256, 0, stream>>>(
                S_coarse, static_cast<const int4*>(brick_coords), brick_valid,
                head_importance, cur_m_global, cur_sb, num_kv_bricks, h_q_count,
                radius_t, radius_h, radius_w, sem_margin, keep_temporal_anchors,
                brick_to_seq, causal_span, causal_prefix, causal_vid_end, g_imp_mode
            );
            head_imp_ptr = head_importance;
        }

        dim3 c_grid(static_cast<unsigned int>((cur_sb + 3) / 4), static_cast<unsigned int>(total_hq));
        compact_window_2tier_lists_kernel<<<c_grid, 128, 0, stream>>>(
            S_coarse, head_imp_ptr, static_cast<const int4*>(brick_coords), brick_valid,
            active_indices, skipped_indices, static_cast<int4*>(brick_counts),
            cur_m_global, cur_sb, num_kv_bricks, num_vid_bricks, h_q_count,
            active_stride, skipped_stride, halo_brk_start, halo_brk_end,
            radius_t, radius_h, radius_w, eff_macro ? mid_mp_slabs : 0,
            sem_margin, max_active_bricks, keep_temporal_anchors,
            brick_to_seq, causal_span, causal_prefix, causal_vid_end, false, g_router_mode
        );

        cu::launch_fwd_mma_any(
            stream, scalar_type_code, D, q_grid,
            Q_int8, Q_scale, K_int8_pool, K_scale_pool, V_fp8_T_pool, v_scale,
            K_mp_int8, V_mp_fp8, mp_meta,
            brick_to_seq, pool_brick_valid, active_indices, skipped_indices, brick_counts,
            gate_logits_win, Out_win, nullptr, nullptr,
            static_cast<int32_t>(total_seq_len),
            static_cast<int32_t>(q_seq_offset),
            static_cast<int32_t>(q_seq_len),
            0,
            static_cast<int32_t>(h_q_count),
            static_cast<int32_t>(h_q_count),
            static_cast<int32_t>(h_kv_count),
            static_cast<int32_t>(h_kv_count),
            static_cast<int32_t>(cur_m_global),
            static_cast<int32_t>(cur_sb),
            static_cast<int32_t>(pool_bricks),
            static_cast<int32_t>(mp_stride_bricks),
            static_cast<int32_t>(active_stride),
            static_cast<int32_t>(skipped_stride),
            causal_span, causal_prefix, causal_vid_end,
            static_cast<int32_t>(halo_brk_start),
            static_cast<int32_t>(halo_brk_end - halo_brk_start),
            static_cast<int32_t>(num_vid_bricks),
            false, true, quant_mode,
            nullptr, nullptr
        );
    }
}

} // anonymous namespace

namespace ray_attn {
namespace cu {

void launch_head_stats_1d_bwd(
    cudaStream_t stream,
    int scalar_type_code,
    int head_dim,
    const void* K_nhd,
    const void* V_nhd,
    const void* cos_sin_k,
    float* mu_K,
    float* v_scale,
    int64_t total_hkv,
    int64_t seq_len,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    bool smooth_k,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start)
{
    if (total_hkv <= 0) return;
    unsigned int blocks = static_cast<unsigned int>(total_hkv);
    if (head_dim == 64) {
        if (scalar_type_code == 0) {
            compute_head_stats_nhd_kernel<__half, 64><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(K_nhd), static_cast<const __half*>(V_nhd),
                static_cast<const float*>(cos_sin_k), mu_K, v_scale,
                seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride, smooth_k,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start);
        } else {
            compute_head_stats_nhd_kernel<__nv_bfloat16, 64><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(K_nhd), static_cast<const __nv_bfloat16*>(V_nhd),
                static_cast<const float*>(cos_sin_k), mu_K, v_scale,
                seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride, smooth_k,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start);
        }
    } else {
        if (scalar_type_code == 0) {
            compute_head_stats_nhd_kernel<__half, 128><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(K_nhd), static_cast<const __half*>(V_nhd),
                static_cast<const float*>(cos_sin_k), mu_K, v_scale,
                seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride, smooth_k,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start);
        } else {
            compute_head_stats_nhd_kernel<__nv_bfloat16, 128><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(K_nhd), static_cast<const __nv_bfloat16*>(V_nhd),
                static_cast<const float*>(cos_sin_k), mu_K, v_scale,
                seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride, smooth_k,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start);
        }
    }
}

void route_q_window_bwd(
    cudaStream_t stream,
    int head_dim,
    const void* Q_bar,
    const void* K_bar,
    const void* brick_coords,
    const int32_t* brick_valid,
    const int32_t* brick_to_seq,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    int64_t batch_size,
    int64_t h_q_count,
    int64_t h_kv_count,
    int64_t m_sb_start,
    int64_t cur_q_sb,
    int64_t num_kv_bricks,
    int64_t active_stride,
    int64_t skipped_stride,
    bool causal_dense,
    bool dense_mode,
    bool adaptive_heads,
    int eff_mid_mp_slabs,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end)
{
    const int64_t total_hq = batch_size * h_q_count;
    if (causal_dense) {
        dim3 c_grid(static_cast<unsigned int>((cur_q_sb + 3) / 4), static_cast<unsigned int>(total_hq));
        compact_window_2tier_lists_kernel<<<c_grid, 128, 0, stream>>>(
            nullptr, nullptr, static_cast<const int4*>(brick_coords), brick_valid,
            active_indices, nullptr, static_cast<int4*>(brick_counts),
            m_sb_start, cur_q_sb, num_kv_bricks, num_kv_bricks, h_q_count,
            active_stride, 0, -1, -1, radius_t, radius_h, radius_w, 0,
            sem_margin, 0, keep_temporal_anchors, brick_to_seq,
            causal_span, causal_prefix, causal_vid_end, true
        );
    } else if (!dense_mode) {
        dim3 r_grid(
            static_cast<unsigned int>((cur_q_sb + 63) / 64),
            static_cast<unsigned int>((num_kv_bricks + 63) / 64),
            static_cast<unsigned int>(total_hq)
        );
        if (head_dim == 64) {
            coarse_router_gemm_kernel<64><<<r_grid, 128, 0, stream>>>(
                static_cast<const __half*>(Q_bar), static_cast<const __half*>(K_bar),
                S_coarse, cur_q_sb, num_kv_bricks, h_q_count, h_kv_count);
        } else {
            coarse_router_gemm_kernel<128><<<r_grid, 128, 0, stream>>>(
                static_cast<const __half*>(Q_bar), static_cast<const __half*>(K_bar),
                S_coarse, cur_q_sb, num_kv_bricks, h_q_count, h_kv_count);
        }

        const float* head_imp_ptr = nullptr;
        if (adaptive_heads && head_importance != nullptr && h_q_count > 1) {
            dim3 imp_grid(static_cast<unsigned int>(h_q_count), static_cast<unsigned int>(batch_size));
            compute_head_importance_kernel<<<imp_grid, 256, 0, stream>>>(
                S_coarse, static_cast<const int4*>(brick_coords), brick_valid,
                head_importance, m_sb_start, cur_q_sb, num_kv_bricks, h_q_count,
                radius_t, radius_h, radius_w, sem_margin, keep_temporal_anchors,
                brick_to_seq, causal_span, causal_prefix, causal_vid_end, g_imp_mode
            );
            head_imp_ptr = head_importance;
        }

        dim3 c_grid(static_cast<unsigned int>((cur_q_sb + 3) / 4), static_cast<unsigned int>(total_hq));
        compact_window_2tier_lists_kernel<<<c_grid, 128, 0, stream>>>(
            S_coarse, head_imp_ptr, static_cast<const int4*>(brick_coords), brick_valid,
            active_indices, skipped_indices, static_cast<int4*>(brick_counts),
            m_sb_start, cur_q_sb, num_kv_bricks, num_kv_bricks, h_q_count,
            active_stride, skipped_stride, -1, -1,
            radius_t, radius_h, radius_w, eff_mid_mp_slabs,
            sem_margin, max_active_bricks, keep_temporal_anchors,
            brick_to_seq, causal_span, causal_prefix, causal_vid_end, false, g_router_mode
        );
    }
}

} // namespace cu
} // namespace ray_attn

extern "C" {

void set_ray_router_policy(int router_mode, int imp_mode) {
    g_router_mode = (router_mode >= 0 && router_mode <= 2) ? router_mode : RAY_ROUTER_DEADZONE_MOMENT;
    g_imp_mode    = (imp_mode == RAY_IMP_DENSITY_SPREAD) ? RAY_IMP_DENSITY_SPREAD : RAY_IMP_CUMULANT_MASS;
}

int get_ray_router_mode() {
    return g_router_mode;
}

int get_ray_imp_mode() {
    return g_imp_mode;
}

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
    int64_t num_kv_bricks)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 128;
    int blocks = static_cast<int>((num_kv_bricks + threads - 1) / threads);
    build_3d_brick_lut_kernel<<<blocks, threads, 0, stream>>>(
        brick_to_seq, brick_valid_count, static_cast<int4*>(brick_coords),
        seq_len, grid_t, grid_h, grid_w, num_sink_tokens, num_vid_bricks, num_kv_bricks
    );
}

void launch_build_varlen_brick_lut(
    void* stream_ptr,
    int32_t* brick_to_seq,
    int32_t* brick_valid_count,
    void* brick_coords,
    const int32_t* cu_seqlens,
    const void* seg_grids_int4,
    const int32_t* seg_brk_offsets,
    int32_t num_segs,
    int64_t num_kv_bricks)
{
    if (num_kv_bricks <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 128;
    int blocks = static_cast<int>((num_kv_bricks + threads - 1) / threads);
    build_varlen_brick_lut_kernel<<<blocks, threads, 0, stream>>>(
        brick_to_seq,
        brick_valid_count,
        static_cast<int4*>(brick_coords),
        cu_seqlens,
        static_cast<const int4*>(seg_grids_int4),
        seg_brk_offsets,
        num_segs,
        num_kv_bricks
    );
}

void launch_build_varlen_token_causal(
    void* stream_ptr,
    int32_t* q_causal_blk,
    int32_t* k_causal_blk,
    const int32_t* cu_seqlens,
    const void* seg_grids_int4,
    const int32_t* seg_cblk_frames,
    int32_t num_segs,
    int64_t total_tokens)
{
    if (total_tokens <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((total_tokens + threads - 1) / threads);
    build_varlen_token_causal_kernel<<<blocks, threads, 0, stream>>>(
        q_causal_blk,
        k_causal_blk,
        cu_seqlens,
        static_cast<const int4*>(seg_grids_int4),
        seg_cblk_frames,
        num_segs,
        total_tokens
    );
}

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
    int32_t uni_causal_vid_end)
{
    if (num_kv_bricks <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t gy = (b_reg_count > 1) ? b_reg_count : 1;
    dim3 grid(static_cast<unsigned int>((num_kv_bricks + 7) / 8), static_cast<unsigned int>(gy));
    prepare_brick_mask_meta_kernel<<<grid, 256, 0, stream>>>(
        static_cast<RayMaskDesc*>(out_desc_ptr),
        brick_reg_masks,
        static_cast<int4*>(brick_cblk_mm_int4),
        brick_to_seq,
        brick_valid,
        region_ids,
        allow_masks,
        q_causal_blk,
        k_causal_blk,
        seq_len,
        num_kv_bricks,
        reg_b_stride,
        allow_b_stride,
        brk_reg_b_stride,
        uni_causal_span,
        uni_causal_prefix,
        uni_causal_vid_end
    );
}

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
    float* out_scale_aux)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    #define CALL_FWD_PIPE(T, D_CONST) \
        dispatch_ray_attn_pipeline<T, D_CONST>( \
            stream, scalar_type_code, Q_nhd, K_nhd, V_nhd, cos_sin_q, cos_sin_k, gate_logits_bsh, \
            brick_to_seq, brick_valid, brick_coords, \
            mu_K, v_scale, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, \
            Q_bar, K_bar, K_mp_int8, V_mp_fp8, mp_meta, \
            S_coarse, head_importance, \
            active_indices, skipped_indices, brick_counts, stats_full_out, \
            output_nhd, output_aux_nhd, lse_bhs, \
            sm_scale, batch_size, seq_len, out_seq_len, aux_seq_len, \
            h_q_count, h_q_stride, h_kv_count, h_kv_stride, h_kv_stats_stride, \
            num_q_sb, q_win_sb, num_kv_bricks, num_macro_groups, mp_stride_bricks, \
            active_stride, skipped_stride, \
            dense_mode, use_multipole, use_macro, mid_mp_slabs, smooth_k, precomputed_stats, adaptive_heads, \
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors, \
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, \
            h_q_rope_count, h_q_rope_start, h_kv_rope_count, h_kv_rope_start, gate_mode, \
            causal_span, causal_prefix, causal_vid_end, quant_mode, out_scale_pri, out_scale_aux)
    RAY_DISPATCH_D_2TYPE(head_dim, scalar_type_code, CALL_FWD_PIPE);
    #undef CALL_FWD_PIPE
}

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
    int64_t h_kv_rope_count)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    #define CALL_HEAD_STATS(T, D_CONST) \
        dispatch_head_stats_nhd<T, D_CONST>( \
            stream, K_nhd, V_nhd, cos_sin_k, mu_K, v_scale, \
            batch_size, seq_len, h_kv_count, h_kv_count, h_kv_count, \
            smooth_k, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, 0)
    RAY_DISPATCH_D_2TYPE(head_dim, scalar_type_code, CALL_HEAD_STATS);
    #undef CALL_HEAD_STATS
}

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
    bool smooth_k)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    unsigned int blocks = static_cast<unsigned int>(batch_size * h_kv_count);
    #define CALL_ACCUM_SLAB(T, D_CONST) \
        accumulate_kv_slab_stats_nhd_kernel<T, D_CONST><<<blocks, 256, 0, stream>>>( \
            static_cast<const T*>(K_slab), static_cast<const T*>(V_slab), \
            k_sum_accum, v_max_accum, slab_seq_len, h_kv_count, smooth_k)
    RAY_DISPATCH_D_2TYPE(head_dim, scalar_type_code, CALL_ACCUM_SLAB);
    #undef CALL_ACCUM_SLAB
}

void launch_finalize_kv_slab_stats(
    void* stream_ptr,
    const float* k_sum_accum,
    const float* v_max_accum,
    float* mu_K,
    float* v_scale,
    int64_t total_seq_len,
    int64_t total_elems,
    bool smooth_k)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((total_elems + threads - 1) / threads);
    finalize_kv_slab_stats_kernel<<<blocks, threads, 0, stream>>>(
        k_sum_accum, v_max_accum, mu_K, v_scale, total_seq_len, total_elems, smooth_k
    );
}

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
    int quant_mode)
{
    if (brk_count <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(brk_count), static_cast<unsigned int>(batch_size * h_kv_count));
    int kv_threads = (head_dim == 64) ? 128 : 256;
    #define CALL_INGEST_MP(T, D_CONST) \
        ingest_kv_slab_multipoles_nhd_kernel<T, D_CONST><<<grid, kv_threads, 0, stream>>>( \
            static_cast<const T*>(K_slab), static_cast<const T*>(V_slab), \
            brick_to_seq, brick_valid, mu_K, v_scale, \
            static_cast<__half*>(K_bar), K_mp_int8, V_mp_fp8, static_cast<float4*>(mp_meta), \
            sm_scale, brk_start, slab_seq_offset, slab_seq_len, h_kv_count, num_kv_bricks, mp_stride_bricks, quant_mode)
    RAY_DISPATCH_D_2TYPE(head_dim, scalar_type_code, CALL_INGEST_MP);
    #undef CALL_INGEST_MP
}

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
    int quant_mode)
{
    if (num_macro_groups <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(num_macro_groups), static_cast<unsigned int>(total_hkv));
    if (head_dim == 64) {
        build_macro_multipoles_kernel<64><<<grid, 64, 0, stream>>>(
            K_mp_int8, V_mp_fp8, static_cast<float4*>(mp_meta),
            num_kv_bricks, num_macro_groups, mp_stride_bricks, quant_mode);
    } else if (head_dim == 96) {
        build_macro_multipoles_kernel<96><<<grid, 96, 0, stream>>>(
            K_mp_int8, V_mp_fp8, static_cast<float4*>(mp_meta),
            num_kv_bricks, num_macro_groups, mp_stride_bricks, quant_mode);
    } else if (head_dim == 256) {
        build_macro_multipoles_kernel<256><<<grid, 256, 0, stream>>>(
            K_mp_int8, V_mp_fp8, static_cast<float4*>(mp_meta),
            num_kv_bricks, num_macro_groups, mp_stride_bricks, quant_mode);
    } else {
        build_macro_multipoles_kernel<128><<<grid, 128, 0, stream>>>(
            K_mp_int8, V_mp_fp8, static_cast<float4*>(mp_meta),
            num_kv_bricks, num_macro_groups, mp_stride_bricks, quant_mode);
    }
}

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
    int quant_mode)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    #define CALL_STREAM_HALO(T, D_CONST) \
        dispatch_stream_attend_halo_window<T, D_CONST>( \
            stream, scalar_type_code, Q_win, K_halo, V_halo, K_sun, V_sun, gate_logits_win, \
            brick_to_seq, brick_valid, brick_coords, \
            mu_K, v_scale, K_bar, K_mp_int8, V_mp_fp8, mp_meta, \
            K_int8_pool, K_scale_pool, V_fp8_T_pool, pool_brick_valid, \
            Q_int8, Q_scale, Q_bar, S_coarse, head_importance, \
            active_indices, skipped_indices, brick_counts, Out_win, \
            sm_scale, batch_size, total_seq_len, q_seq_offset, q_seq_len, \
            halo_seq_offset, halo_seq_len, sun_seq_offset, sun_seq_len, \
            h_q_count, h_kv_count, m_sb_start, m_sb_win_total, q_sub_win_sb, \
            halo_brk_start, halo_brk_end, num_vid_bricks, pool_bricks, \
            num_kv_bricks, mp_stride_bricks, active_stride, skipped_stride, \
            use_macro, mid_mp_slabs, adaptive_heads, \
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors, \
            causal_span, causal_prefix, causal_vid_end, quant_mode)
    RAY_DISPATCH_D_2TYPE(head_dim, scalar_type_code, CALL_STREAM_HALO);
    #undef CALL_STREAM_HALO
}

} // extern "C"
