#pragma once

// ============================================================================
// Tier-2 Macro-Multipoles, 2-Tier Windowed Compaction, & Slab-Streaming Kernels
//
// Navigation map for this header (compiled inside `ray_attn_bricks_router.cu`):
//   Section 1 (L25)  : `build_macro_multipoles_kernel`
//                      Reduces every 16 bricks (`1,024` tokens) into 4 token-weighted Tier-2
//                      Macro-Poles (`256` tokens/pole -> `16,384` tokens per MMA tile) in L2.
//   Section 2 (L149) : `compact_window_2tier_lists_kernel`
//                      Partitions non-attended bricks into Fine Active Bricks, Tier-1 Multipoles
//                      (mid-field / partial-group boundaries), and Tier-2 Macro-Poles (far-field),
//                      while optionally recording the `[M_sb, word]` routing bitmask for backward.
//   Section 3 (L553) : Out-of-Core Slab-Streaming Kernels (`100K - 1M+` tokens)
//                      - `accumulate_kv_slab_stats_nhd_kernel` / `finalize_kv_slab_stats_kernel`
//                      - `ingest_kv_slab_multipoles_nhd_kernel`
//                      - `pack_halo_kv_bricks_nhd_kernel`
// ============================================================================

#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"
#include "ray_attn_bricks.cuh"
#include "ray_attn_router.cuh"

namespace ray_attn {

constexpr int MACRO_BRICKS = 16; // 16 bricks = 1,024 tokens -> 4 Macro-Poles (256 tokens/pole -> 16,384 tokens/MMA tile!)

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t x) {
    __nv_fp8_e4m3 f;
    *reinterpret_cast<uint8_t*>(&f) = x;
    return static_cast<float>(f);
}

template <int D>
__device__ __forceinline__ float load_mp_pole_k_lane(
    const int8_t* pole_k_src,
    float pole_scale,
    int tid,
    int quant_mode,
    bool head_fp4)
{
    if (quant_mode == RAY_QUANT_FP4_FP4 && head_fp4) {
        constexpr int FP4_ROW_B = ((D + 63) / 64) * 32;
        const uint8_t* src_u8 = reinterpret_cast<const uint8_t*>(pole_k_src);
        uint8_t byte = __ldg(&src_u8[tid >> 1]);
        uint8_t nib  = (tid & 1) ? (byte >> 4) : (byte & 0x0Fu);
        float sf     = ue4m3_to_f32_fast(__ldg(&src_u8[FP4_ROW_B + (tid >> 4)]));
        return (e2m1_nibble_to_f32(nib) * sf) * pole_scale;
    } else if (quant_mode == RAY_QUANT_FP8_FP8 || quant_mode == RAY_QUANT_SM100_FP8) {
        return fp8_e4m3_to_f32(__ldg(reinterpret_cast<const uint8_t*>(&pole_k_src[tid]))) * pole_scale;
    } else {
        return static_cast<float>(__ldg(&pole_k_src[tid])) * pole_scale;
    }
}

// ============================================================================
// 1. Tier-2 Macro-Multipole Builder (< 15 us out of L2 Cache!)
//    Reduces every 16 consecutive bricks (64 Tier-1 poles = 1,024 tokens) into
//    4 exact token-count-weighted Macro-Poles (256 tokens/pole).
//    Preserves 100% of Softmax partition mass via log2(W_macro)!
// ============================================================================

template <int D = 128>
__global__ void build_macro_multipoles_kernel(
    int8_t* __restrict__ K_mp_int8,           // [B * H_kv, mp_stride_bricks * 4, D]
    uint8_t* __restrict__ V_mp_fp8,           // [B * H_kv, mp_stride_bricks * 4, D]
    float4* __restrict__ mp_meta,             // [B * H_kv, mp_stride_bricks * 4] -> (pole_scale, log2_w, ...)
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks,
    int quant_mode = RAY_QUANT_INT8_FP8,
    const float* __restrict__ v_scale = nullptr,
    int64_t h_kv_count = 0,
    int64_t h_kv_stats_stride = 0)
{
    constexpr int N_WARPS = D / 32; // 2 (D=64) | 3 (D=96) | 4 (D=128) | 8 (D=256)
    const int64_t g_id  = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv = static_cast<int64_t>(blockIdx.y);
    if (g_id >= num_macro_groups) return;

    const int tid     = threadIdx.x; // 0..D-1 (1 channel d per thread)
    const int warp_id = tid >> 5;    // 0..N_WARPS-1
    const int lane    = tid & 31;    // 0..31

    bool head_fp4 = (quant_mode == RAY_QUANT_FP4_FP4);
    if (head_fp4 && v_scale != nullptr && h_kv_count > 0) {
        int64_t b_idx = b_hkv / h_kv_count;
        int64_t h_kv  = b_hkv % h_kv_count;
        int64_t eff_sts = (h_kv_stats_stride > 0) ? h_kv_stats_stride : h_kv_count;
        head_fp4 = (__ldg(&v_scale[(b_idx * eff_sts + h_kv) * D]) >= 0.0f);
    }

    const bool pv_b16 = (quant_mode == RAY_QUANT_INT8_B16);
    const int64_t head_poles = mp_stride_bricks * 4;
    int8_t*  k_head     = K_mp_int8 + b_hkv * head_poles * D;
    uint8_t* v_head     = V_mp_fp8  + b_hkv * head_poles * D;
    __half*  v_head_f16 = reinterpret_cast<__half*>(V_mp_fp8) + b_hkv * head_poles * D;
    float4*  m_head     = mp_meta   + b_hkv * head_poles;

    __shared__ float smem_wmax_k[N_WARPS];

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float k_wsum = 0.0f;
        float v_wsum = 0.0f;
        float w_tot  = 0.0f;

        // Preserve (dt, dh_half) sub-brick phase q across all 16 bricks in the macro group
        // instead of averaging 4 vertically-stacked bricks (512 vertical px) into a single vector!
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            int64_t brk_idx = g_id * MACRO_BRICKS + s;
            if (brk_idx < num_kv_bricks) {
                int64_t p_id = brk_idx * 4 + q;
                float4 mf = __ldg(&m_head[p_id]);
                if (mf.y > -1e20f) {
                    float w  = exp2f(mf.y);
                    float kv = load_mp_pole_k_lane<D>(k_head + p_id * D, mf.x, tid, quant_mode, head_fp4);
                    float vv = pv_b16
                        ? __half2float(__ldg(&v_head_f16[p_id * D + tid]))
                        : fp8_e4m3_to_f32(__ldg(&v_head[p_id * D + tid]));
                    k_wsum += w * kv;
                    v_wsum += w * vv;
                    w_tot  += w;
                }
            }
        }

        float inv_w = (w_tot > 0.0f) ? (1.0f / w_tot) : 0.0f;
        float mk = k_wsum * inv_w;
        float mv = v_wsum * inv_w;

        float amax_k = fabsf(mk);
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, mask));
        }
        if (lane == 0) {
            smem_wmax_k[warp_id] = amax_k;
        }
        __syncthreads();

        float pmax_k = 1e-8f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            pmax_k = fmaxf(pmax_k, smem_wmax_k[w]);
        }

        int64_t out_pole = (num_kv_bricks + g_id) * 4 + q;
        float raw_k_sc = pack_mp_pole_k_lane<D>(
            k_head + out_pole * D, mk, pmax_k, tid, quant_mode, head_fp4
        );

        if (pv_b16) {
            v_head_f16[out_pole * D + tid] = __float2half_rn(mv);
        } else {
            __nv_fp8_storage_t qv = __nv_cvt_float_to_fp8(mv, __NV_SATFINITE, __NV_E4M3);
            v_head[out_pole * D + tid] = static_cast<uint8_t>(qv);
        }

        if (tid == 0) {
            float m_k_scale = (w_tot > 0.0f) ? raw_k_sc : 0.0f;
            float m_l2w     = (w_tot > 0.0f) ? log2f(w_tot) : -1e30f;
            m_head[out_pole] = make_float4(m_k_scale, m_l2w, 1.0f, 0.0f);
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Windowed 2-Tier Adaptive Stream Compaction Kernel
//    - Supports Query Super-Brick Window [m_sb_start .. m_sb_start + m_sb_win_count)
//    - Supports Optional Halo Fine-Brick Restriction [halo_brk_start, halo_brk_end)
//      + Sun Bricks [num_vid_bricks, n_brk_count) with pool-slot remapping!
//    - Collapses non-active far-temporal 16-brick groups (|dt| > mid_mp_slabs)
//      into single Tier-2 Macro-Group IDs with 100% exact token conservation!
// ============================================================================

__device__ __forceinline__ int32_t map_brick_to_fine_slot(
    int64_t n,
    int64_t halo_brk_start,
    int64_t halo_brk_end,
    int64_t num_vid_bricks)
{
    if (halo_brk_start < 0) {
        return static_cast<int32_t>(n);
    }
    if (n >= halo_brk_start && n < halo_brk_end) {
        return static_cast<int32_t>(n - halo_brk_start);
    }
    if (n >= num_vid_bricks) {
        int64_t halo_len = halo_brk_end - halo_brk_start;
        return static_cast<int32_t>(halo_len + (n - num_vid_bricks));
    }
    return -1; // Outside resident fine halo -> served by Global Tier-1 / Tier-2 Multipoles!
}

__global__ void compact_window_2tier_lists_kernel(
    const float* __restrict__ S_coarse_win,      // [B * H_q, m_sb_win_count, n_brk_count] (nullptr when force_all_causal_active)
    const float* __restrict__ head_importance,   // optional [B * H_q]
    const int4* __restrict__ brick_coords,       // [n_brk_count]
    const int32_t* __restrict__ brick_valid,     // [n_brk_count]
    int32_t* __restrict__ active_indices,        // [B * H_q, m_sb_win_count, active_stride]
    int32_t* __restrict__ skipped_indices,       // [B * H_q, m_sb_win_count, skipped_stride] (unified Tier-1 + Tier-2 IDs!)
    int4* __restrict__ brick_counts,             // [B * H_q, m_sb_win_count] -> (num_act, num_mp_units, num_macro, 0)
    int64_t m_sb_start,
    int64_t m_sb_win_count,
    int64_t n_brk_count,
    int64_t num_vid_bricks,
    int64_t h_q_count,
    int64_t active_stride,
    int64_t skipped_stride,
    int64_t halo_brk_start,                      // < 0: all bricks resident; >= 0: resident halo [start, end)
    int64_t halo_brk_end,
    int radius_t,
    int radius_h,
    int radius_w,
    int mid_mp_slabs,                            // <= 0: disable Tier-2 macro collapse
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    const int32_t* __restrict__ brick_to_seq = nullptr,
    int32_t causal_span = 0,
    int32_t causal_prefix = 0,
    int32_t causal_vid_end = 0,
    bool force_all_causal_active = false,
    int router_mode = RAY_ROUTER_DEADZONE_MOMENT)
{
    const int warp_in_cta = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;        // 0..31
    const int64_t m_local = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    const int64_t b_hq    = static_cast<int64_t>(blockIdx.y);

    if (m_local >= m_sb_win_count) return;
    const int64_t m_global  = m_sb_start + m_local;
    const int64_t b_idx_row = b_hq / h_q_count;
    const int64_t row_idx   = b_hq * m_sb_win_count + m_local;
    int32_t* act_out        = active_indices + row_idx * active_stride;

    const int4 c0 = __ldg(&brick_coords[m_global * 2]);
    const int4 c1 = __ldg(&brick_coords[m_global * 2 + 1]);
    const int32_t q_seg = (c0.w >= 0) ? brick_seg(c0.w) : brick_seg(c1.w);
    if (q_seg < 0) {
        if (lane == 0) {
            brick_counts[row_idx] = make_int4(0, 0, 0, 0);
        }
        return;
    }

    const bool has_causal = (brick_to_seq != nullptr) && (
        causal_span > 0 || causal_span == RAY_SPAN_TOKEN_CAUSAL || causal_span == RAY_SPAN_REGIONAL_CAUSAL);
    const bool has_regional = (causal_span == RAY_SPAN_REGIONAL || causal_span == RAY_SPAN_REGIONAL_CAUSAL);
    const RayMaskDesc* desc = (causal_span < 0 && causal_span > RAY_SPAN_VARLEN_SEG_ONLY)
        ? unpack_mask_desc(causal_prefix, causal_vid_end) : nullptr;
    const int2 q_mm = has_causal
        ? sb_query_causal_minmax(brick_to_seq, brick_valid, m_global, n_brk_count, causal_prefix, causal_vid_end, causal_span)
        : make_int2(-2, 0x3fffffff);

    const uint32_t* brk_rmask_row = nullptr;
    uint32_t reg_union_allow = 0xFFFFFFFFu;
    uint32_t reg_inter_allow = 0xFFFFFFFFu;
    if (has_regional) {
        sb_query_regional_allow(desc, b_idx_row, m_global, n_brk_count, brk_rmask_row, reg_union_allow, reg_inter_allow);
    }

    // Masked / Varlen DenseMMA fast path (`dense_mode && causal_span != 0`):
    // Zero coarse router GEMM, zero multipoles — compacts only allowed/same-segment fine bricks in < 5 us!
    if (force_all_causal_active) {
        int act_offset = 0;
        const int hard_max = static_cast<int>(min(n_brk_count, active_stride));
        for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
            int64_t n = base_n + lane;
            bool keep = false;
            bool is_straddle = false;
            int32_t fine_slot = -1;
            if (n < n_brk_count) {
                int vn = __ldg(&brick_valid[n]);
                if (vn > 0) {
                    fine_slot = map_brick_to_fine_slot(n, halo_brk_start, halo_brk_end, num_vid_bricks);
                    if (fine_slot >= 0) {
                        int4 cn = __ldg(&brick_coords[n]);
                        classify_brick_for_sb(
                            n, vn, cn, q_seg, has_causal, q_mm,
                            brick_to_seq, causal_span, causal_prefix, causal_vid_end,
                            brk_rmask_row, reg_union_allow, reg_inter_allow,
                            keep, is_straddle
                        );
                    }
                }
            }
            uint32_t keep_mask = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                int pos = act_offset + __popc(keep_mask & ((1u << lane) - 1u));
                if (pos < hard_max) {
                    act_out[pos] = is_straddle ? (fine_slot | CAUSAL_BRK_MASK_FLAG) : fine_slot;
                }
            }
            act_offset = min(hard_max, act_offset + __popc(keep_mask));
        }
        if (lane == 0) {
            brick_counts[row_idx] = make_int4(act_offset, 0, 0, 0);
        }
        return;
    }

    float w_head = 1.0f;
    if (head_importance != nullptr && h_q_count > 1) {
        const int64_t b_idx = b_idx_row;
        const int64_t h_q   = b_hq % h_q_count;
        const float* b_imp  = head_importance + b_idx * h_q_count;

        float raw_sum = 0.0f;
        for (int64_t hb = 0; hb < h_q_count; hb += 32) {
            int64_t h = hb + lane;
            float v = (h < h_q_count) ? __ldg(&b_imp[h]) : 0.0f;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, mask);
            }
            raw_sum += v;
        }
        float inv_mean = static_cast<float>(h_q_count) / fmaxf(raw_sum, 1e-6f);

        float clamped_sum = 0.0f;
        for (int64_t hb = 0; hb < h_q_count; hb += 32) {
            int64_t h = hb + lane;
            float rc = 0.0f;
            if (h < h_q_count) {
                rc = fminf(1.55f, fmaxf(0.80f, __ldg(&b_imp[h]) * inv_mean));
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                rc += __shfl_xor_sync(0xffffffffu, rc, mask);
            }
            clamped_sum += rc;
        }
        float my_rc = fminf(1.55f, fmaxf(0.80f, __ldg(&b_imp[h_q]) * inv_mean));
        w_head = my_rc * (static_cast<float>(h_q_count) / fmaxf(clamped_sum, 1e-6f));
    }

    const float* s_row = S_coarse_win    + row_idx * n_brk_count;
    int32_t* skp_out   = skipped_indices + row_idx * skipped_stride;
    const int q_t_ref  = (c0.w >= 0 && c0.x >= 0) ? c0.x : c1.x;

    float s_local_max = -1e30f;
    float s_far_max   = -1e30f;
    int must_keep_cnt = 0;
    int   far_cnt     = 0;
    float far_mean    = 0.0f;
    float far_m2      = 0.0f;
    const bool need_welford = (router_mode == RAY_ROUTER_SOL_ROW_MOMENT) ||
                              (router_mode == RAY_ROUTER_DEADZONE_MOMENT && max_active_bricks <= 0);

    for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
        int64_t n = base_n + lane;
        bool valid_res = false;
        bool must_keep = false;
        if (n < n_brk_count) {
            int vn = __ldg(&brick_valid[n]);
            if (vn > 0) {
                int32_t f_slot = map_brick_to_fine_slot(n, halo_brk_start, halo_brk_end, num_vid_bricks);
                if (f_slot >= 0) {
                    int4 cn = __ldg(&brick_coords[n]);
                    bool allow_n = false;
                    bool is_straddle = false;
                    classify_brick_for_sb(
                        n, vn, cn, q_seg, has_causal, q_mm,
                        brick_to_seq, causal_span, causal_prefix, causal_vid_end,
                        brk_rmask_row, reg_union_allow, reg_inter_allow,
                        allow_n, is_straddle
                    );
                    if (allow_n) {
                        valid_res = true;
                        must_keep = is_straddle || is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors);
                        float score = __ldg(&s_row[n]);
                        if (must_keep) {
                            if (!is_straddle) {
                                s_local_max = fmaxf(s_local_max, score);
                            }
                        } else {
                            s_far_max = fmaxf(s_far_max, score);
                            if (need_welford) {
                                ++far_cnt;
                                float d_w = score - far_mean;
                                far_mean += d_w / static_cast<float>(far_cnt);
                                far_m2   += d_w * (score - far_mean);
                            }
                        }
                    }
                }
            }
        }
        uint32_t mk_mask = __ballot_sync(0xffffffffu, valid_res && must_keep);
        must_keep_cnt += __popc(mk_mask);
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        s_local_max = fmaxf(s_local_max, __shfl_xor_sync(0xffffffffu, s_local_max, mask));
        s_far_max   = fmaxf(s_far_max,   __shfl_xor_sync(0xffffffffu, s_far_max, mask));
        if (need_welford) {
            int   b_cnt  = __shfl_xor_sync(0xffffffffu, far_cnt,  mask);
            float b_mean = __shfl_xor_sync(0xffffffffu, far_mean, mask);
            float b_m2   = __shfl_xor_sync(0xffffffffu, far_m2,   mask);
            int   ab_cnt = far_cnt + b_cnt;
            if (ab_cnt > 0 && b_cnt > 0) {
                float d_ab = b_mean - far_mean;
                far_mean = (far_cnt > 0)
                    ? (far_mean + d_ab * (static_cast<float>(b_cnt) / static_cast<float>(ab_cnt)))
                    : b_mean;
                far_m2 += b_m2 + d_ab * d_ab * (
                    static_cast<float>(far_cnt) * static_cast<float>(b_cnt) / static_cast<float>(ab_cnt)
                );
            }
            far_cnt = ab_cnt;
        }
    }

    float eff_sem_margin = (sem_margin > 0.0f) ? sem_margin : 0.0f;
    float ref_peak = (s_local_max > -1e20f) ? fmaxf(s_local_max, s_far_max - 1.0f) : s_far_max;
    float thresh = 1e30f;
    if (eff_sem_margin > 0.0f) {
        if (router_mode == RAY_ROUTER_MAX_MARGIN) {
            thresh = ref_peak - eff_sem_margin;
        } else if (router_mode == RAY_ROUTER_SOL_ROW_MOMENT) {
            float sigma_far = (far_cnt > 0) ? sqrtf(fmaxf(0.0f, far_m2 / static_cast<float>(far_cnt))) : 0.0f;
            float tau = (max_active_bricks > 0)
                ? fmaxf(-0.50f, 1.05f - 0.50f * eff_sem_margin)
                : fmaxf(-0.50f, 2.75f - eff_sem_margin);
            thresh = (far_cnt > 0) ? (far_mean + tau * sigma_far) : 1e30f;
        } else {
            float dead_floor = ref_peak - fmaxf(eff_sem_margin, 4.5f);
            if (max_active_bricks > 0 || n_brk_count <= 24) {
                // Budget-capped (`max_active_bricks > 0`) or tiny (`<= 24` bricks) regime:
                // `dead_floor` rejects `< 1.2e-4` Softmax-weight noise on pure-local heads while
                // letting the 7-step binary search fill the Cumulant-Mass-weighted `eff_cap`
                // without fixed-quantile starvation (`+1.49 dB` Wan 2.1, `+5.19 dB` Z-Image 4MP).
                thresh = dead_floor;
            } else {
                float sigma_far  = (far_cnt > 0) ? sqrtf(fmaxf(0.0f, far_m2 / static_cast<float>(far_cnt))) : 0.0f;
                float tau        = fmaxf(-0.50f, 2.75f - eff_sem_margin);
                float mom_thresh = (far_cnt > 0) ? (far_mean + tau * sigma_far) : 1e30f;
                // CLT uncorrelated white-noise guard (`1 / sqrt(128 * 64) = 0.011` logits):
                if (sigma_far < 0.025f && (ref_peak - far_mean) < 0.25f) {
                    thresh = dead_floor;
                } else {
                    thresh = fmaxf(dead_floor, mom_thresh);
                }
            }
        }
    }

    int hard_max = static_cast<int>(min(n_brk_count, active_stride));
    int eff_cap  = hard_max;
    if (max_active_bricks > 0) {
        int scaled_cap = __float2int_rn(static_cast<float>(max_active_bricks) * w_head);
        eff_cap = min(hard_max, max(must_keep_cnt, scaled_cap));
    }

    if (must_keep_cnt >= eff_cap || eff_sem_margin <= 0.0f) {
        thresh = 1e30f;
    } else if (s_far_max >= thresh) {
        int sem_budget = eff_cap - must_keep_cnt;
        int init_sem = 0;
        for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
            int64_t n = base_n + lane;
            bool sem_hit = false;
            if (n < n_brk_count) {
                int vn = __ldg(&brick_valid[n]);
                if (vn > 0 && map_brick_to_fine_slot(n, halo_brk_start, halo_brk_end, num_vid_bricks) >= 0) {
                    int4 cn = __ldg(&brick_coords[n]);
                    bool allow_n = false;
                    bool strad_n = false;
                    classify_brick_for_sb(
                        n, vn, cn, q_seg, has_causal, q_mm,
                        brick_to_seq, causal_span, causal_prefix, causal_vid_end,
                        brk_rmask_row, reg_union_allow, reg_inter_allow,
                        allow_n, strad_n
                    );
                    if (allow_n && !strad_n) {
                        if (!is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors)) {
                            sem_hit = (__ldg(&s_row[n]) >= thresh);
                        }
                    }
                }
            }
            init_sem += __popc(__ballot_sync(0xffffffffu, sem_hit));
        }
        if (init_sem > sem_budget) {
            float lo = thresh;
            float hi = s_far_max + 1e-4f;
            #pragma unroll
            for (int iter = 0; iter < 7; ++iter) {
                float mid = 0.5f * (lo + hi);
                int cnt = 0;
                for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
                    int64_t n = base_n + lane;
                    bool sem_hit = false;
                    if (n < n_brk_count) {
                        int vn = __ldg(&brick_valid[n]);
                        if (vn > 0 && map_brick_to_fine_slot(n, halo_brk_start, halo_brk_end, num_vid_bricks) >= 0) {
                            int4 cn = __ldg(&brick_coords[n]);
                            bool allow_n = false;
                            bool strad_n = false;
                            classify_brick_for_sb(
                                n, vn, cn, q_seg, has_causal, q_mm,
                                brick_to_seq, causal_span, causal_prefix, causal_vid_end,
                                brk_rmask_row, reg_union_allow, reg_inter_allow,
                                allow_n, strad_n
                            );
                            if (allow_n && !strad_n) {
                                if (!is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors)) {
                                    sem_hit = (__ldg(&s_row[n]) >= mid);
                                }
                            }
                        }
                    }
                    cnt += __popc(__ballot_sync(0xffffffffu, sem_hit));
                }
                if (cnt > sem_budget) lo = mid;
                else                  hi = mid;
            }
            thresh = hi;
        }
    }

    int act_offset = 0;
    int skp_offset = 0;
    int mac_offset = 0;
    int sem_added  = 0;
    const int sem_limit = max(0, eff_cap - must_keep_cnt);
    const bool enable_macro = (mid_mp_slabs > 0 && q_t_ref >= 0);

    for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
        int64_t n = base_n + lane;
        bool valid = false;
        bool keep  = false;
        bool is_mk_only = false;
        bool is_straddle = false;
        bool causal_excl = false;
        bool far_vid_only = false;
        int32_t fine_slot = -1;

        if (n < n_brk_count) {
            int vn = __ldg(&brick_valid[n]);
            if (vn > 0) {
                int4 cn = __ldg(&brick_coords[n]);
                classify_brick_for_sb(
                    n, vn, cn, q_seg, has_causal, q_mm,
                    brick_to_seq, causal_span, causal_prefix, causal_vid_end,
                    brk_rmask_row, reg_union_allow, reg_inter_allow,
                    valid, is_straddle
                );
                if (!valid) {
                    causal_excl = true;
                } else {
                    fine_slot = map_brick_to_fine_slot(n, halo_brk_start, halo_brk_end, num_vid_bricks);
                    if (fine_slot >= 0) {
                        bool mk = is_straddle || is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors);
                        if (mk) {
                            keep = true;
                            is_mk_only = true;
                        } else if (__ldg(&s_row[n]) >= thresh) {
                            keep = true;
                        }
                    } else if (is_straddle) {
                        // Safety guard if custom caller halo omitted a straddling brick: never leak via multipole!
                        valid = false;
                        causal_excl = true;
                    }
                    if (valid && !is_straddle && enable_macro && brick_role(cn.w) == 0 && cn.x >= 0 && abs(cn.x - q_t_ref) > mid_mp_slabs) {
                        far_vid_only = true;
                    }
                }
            }
        }

        uint32_t valid_mask = __ballot_sync(0xffffffffu, valid);
        uint32_t keep_mask  = __ballot_sync(0xffffffffu, valid && keep);
        if (keep_mask != 0u) {
            uint32_t mk_mask  = __ballot_sync(0xffffffffu, valid && keep && is_mk_only);
            uint32_t sem_mask = keep_mask & ~mk_mask;
            int sem_in_step   = __popc(sem_mask);
            if (sem_added + sem_in_step > sem_limit) {
                int my_sem_rank = __popc(sem_mask & ((1u << lane) - 1u));
                if ((sem_mask & (1u << lane)) && (sem_added + my_sem_rank >= sem_limit)) {
                    keep = false;
                }
                keep_mask   = __ballot_sync(0xffffffffu, valid && keep);
                sem_in_step = __popc(keep_mask & ~mk_mask);
            }
            if (act_offset + __popc(keep_mask) > hard_max) {
                int my_k_rank = __popc(keep_mask & ((1u << lane) - 1u));
                if ((keep_mask & (1u << lane)) && (act_offset + my_k_rank >= hard_max)) {
                    keep = false;
                }
                keep_mask = __ballot_sync(0xffffffffu, valid && keep);
            }
            sem_added += sem_in_step;
        }

        uint32_t straddle_mask = __ballot_sync(0xffffffffu, valid && is_straddle);
        uint32_t skip_mask     = valid_mask & ~keep_mask & ~straddle_mask;

        // Tier-2 Macro Collapse: emit unified virtual multipole ID `n_brk_count + group_id` directly into `skp_out`!
        // `(excl_mask & group_bits) == 0u` guarantees zero disallowed/cross-segment/straddling bricks inside the macro pole.
        int macro_in_step = 0;
        int32_t macro_id0 = 0, macro_id1 = 0;
        if (enable_macro) {
            uint32_t far_mask  = __ballot_sync(0xffffffffu, far_vid_only);
            uint32_t excl_mask = (causal_span != 0) ? __ballot_sync(0xffffffffu, causal_excl || is_straddle) : 0u;
            uint32_t v_lo = valid_mask & 0x0000FFFFu;
            uint32_t k_lo = keep_mask  & 0x0000FFFFu;
            uint32_t f_lo = far_mask   & 0x0000FFFFu;
            if (v_lo != 0u && k_lo == 0u && f_lo == v_lo && (excl_mask & 0x0000FFFFu) == 0u) {
                macro_id0 = static_cast<int32_t>(n_brk_count + (base_n >> 4));
                macro_in_step = 1;
                skip_mask &= ~0x0000FFFFu;
            }

            uint32_t v_hi = valid_mask & 0xFFFF0000u;
            uint32_t k_hi = keep_mask  & 0xFFFF0000u;
            uint32_t f_hi = far_mask   & 0xFFFF0000u;
            if (v_hi != 0u && k_hi == 0u && f_hi == v_hi && (excl_mask & 0xFFFF0000u) == 0u) {
                int32_t hi_id = static_cast<int32_t>(n_brk_count + (base_n >> 4) + 1);
                if (macro_in_step == 0) macro_id0 = hi_id; else macro_id1 = hi_id;
                ++macro_in_step;
                skip_mask &= ~0xFFFF0000u;
            }
        }

        uint32_t lane_prefix = (1u << lane) - 1u;
        if (valid && keep) {
            int pos = act_offset + __popc(keep_mask & lane_prefix);
            act_out[pos] = is_straddle ? (fine_slot | CAUSAL_BRK_MASK_FLAG) : fine_slot;
        } else if ((skip_mask & (1u << lane)) != 0u) {
            int pos = skp_offset + __popc(skip_mask & lane_prefix);
            if (pos < skipped_stride) {
                skp_out[pos] = static_cast<int32_t>(n);
            }
        }

        act_offset += __popc(keep_mask);
        skp_offset = min(static_cast<int>(skipped_stride), skp_offset + __popc(skip_mask));
        if (macro_in_step > 0) {
            if (lane < macro_in_step && skp_offset + lane < skipped_stride) {
                skp_out[skp_offset + lane] = (lane == 0) ? macro_id0 : macro_id1;
            }
            skp_offset = min(static_cast<int>(skipped_stride), skp_offset + macro_in_step);
            mac_offset += macro_in_step;
        }
    }

    if (lane == 0) {
        brick_counts[row_idx] = make_int4(act_offset, skp_offset, mac_offset, 0);
    }
}

// ============================================================================
// 3. Out-of-Core Streaming Kernels (100K - 300K+ Token Low-VRAM Session!)
//    - accumulate_kv_slab_stats_nhd_kernel / finalize_kv_slab_stats_kernel:
//      Exact global smooth_k (mu_K) & v_scale across arbitrarily many KV slabs.
//    - ingest_kv_slab_multipoles_nhd_kernel:
//      Packs ONLY global K_bar + 4-quadrant multipoles (K_mp_int8, V_mp_fp8, mp_meta)
//      for a temporal slab [brk_start .. brk_start + slab_bricks), ZERO fine KV alloc!
//    - pack_halo_kv_bricks_nhd_kernel:
//      Packs ONLY fine K_int8 + pi-permuted V_fp8_T for the active Halo window + Sun!
// ============================================================================

template <typename data_t, int D = 128>
__global__ void accumulate_kv_slab_stats_nhd_kernel(
    const data_t* __restrict__ K_slab,     // [B, slab_seq_len, H_kv, D]
    const data_t* __restrict__ V_slab,     // [B, slab_seq_len, H_kv, D]
    float* __restrict__ k_sum_accum,       // [B * H_kv, D] (FP32 running sum)
    float* __restrict__ v_max_accum,       // [B * H_kv, D] (FP32 running max)
    int64_t slab_seq_len,
    int64_t h_kv_count,
    bool smooth_k)
{
    constexpr int VEC_LANES = subwarp_lanes<D>(); // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int S_WORKERS = 256 / VEC_LANES;    // 32 (D=64) | 16 (D=96,128) | 8 (D=256)

    const int64_t b_hkv = static_cast<int64_t>(blockIdx.x);
    const int64_t b_idx = b_hkv / h_kv_count;
    const int64_t h_kv  = b_hkv % h_kv_count;

    const int tid      = threadIdx.x;             // 0..255
    const int col_lane = tid & (VEC_LANES - 1);
    const int s_worker = tid / VEC_LANES;
    const bool has_d   = (D != 96) || (col_lane < 12);

    float k_sum[8];
    float v_max[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        k_sum[i] = 0.0f;
        v_max[i] = 0.0f;
    }

    for (int64_t s = s_worker; s < slab_seq_len; s += S_WORKERS) {
        if (has_d) {
            int64_t base_off = ((b_idx * slab_seq_len + s) * h_kv_count + h_kv) * D;
            if (smooth_k) {
                const Pack8<data_t>* k_ptr = reinterpret_cast<const Pack8<data_t>*>(K_slab + base_off);
                Pack8<data_t> kp = load_pack8_ldg(&k_ptr[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) k_sum[i] += to_f32<data_t>(kp.v[i]);
            }
            const Pack8<data_t>* v_ptr = reinterpret_cast<const Pack8<data_t>*>(V_slab + base_off);
            Pack8<data_t> vp = load_pack8_ldg(&v_ptr[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float av = fabsf(to_f32<data_t>(vp.v[i]));
                if (av > v_max[i]) v_max[i] = av;
            }
        }
    }

    __shared__ float smem_k[S_WORKERS][D];
    __shared__ float smem_v[S_WORKERS][D];
    if (has_d) {
        int d_base = col_lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_k[s_worker][d_base + i] = k_sum[i];
            smem_v[s_worker][d_base + i] = v_max[i];
        }
    }
    __syncthreads();

    if (tid < D) {
        float ks = 0.0f;
        float vm = 0.0f;
        #pragma unroll
        for (int w = 0; w < S_WORKERS; ++w) {
            ks += smem_k[w][tid];
            vm = fmaxf(vm, smem_v[w][tid]);
        }
        int64_t idx = b_hkv * D + tid;
        if (smooth_k) k_sum_accum[idx] += ks;
        v_max_accum[idx] = fmaxf(v_max_accum[idx], vm);
    }
}

__global__ void finalize_kv_slab_stats_kernel(
    const float* __restrict__ k_sum_accum,
    const float* __restrict__ v_max_accum,
    float* __restrict__ mu_K,
    float* __restrict__ v_scale,
    int64_t total_seq_len,
    int64_t total_elems,
    bool smooth_k)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    float inv_s = (total_seq_len > 0) ? (1.0f / static_cast<float>(total_seq_len)) : 0.0f;
    mu_K[i]    = smooth_k ? (k_sum_accum[i] * inv_s) : 0.0f;
    v_scale[i] = fmaxf(v_max_accum[i], 1e-6f) * (1.0f / fp8_v_max_scale_dev());
}

template <typename data_t, int D = 128>
__global__ void ingest_kv_slab_multipoles_nhd_kernel(
    const data_t* __restrict__ K_slab,          // [B, slab_seq_len, H_kv, D]
    const data_t* __restrict__ V_slab,          // [B, slab_seq_len, H_kv, D]
    const int32_t* __restrict__ brick_to_seq,   // [num_kv_bricks * 64]
    const int32_t* __restrict__ brick_valid,    // [num_kv_bricks]
    const float* __restrict__ mu_K,             // [B * H_kv, D]
    const float* __restrict__ v_scale,          // [B * H_kv, D]
    __half* __restrict__ K_bar,                 // [B * H_kv, num_kv_bricks, D]
    int8_t* __restrict__ K_mp_int8,             // [B * H_kv, mp_stride_bricks * 4, D]
    uint8_t* __restrict__ V_mp_fp8,             // [B * H_kv, mp_stride_bricks * 4, D]
    float4* __restrict__ mp_meta,               // [B * H_kv, mp_stride_bricks * 4]
    float sm_scale,
    int64_t brk_start,
    int64_t slab_seq_offset,
    int64_t slab_seq_len,
    int64_t h_kv_count,
    int64_t num_kv_bricks,
    int64_t mp_stride_bricks,
    int quant_mode = RAY_QUANT_INT8_FP8)
{
    constexpr int KV_THREADS  = (D == 64) ? 128 : 256;    // 128 (D=64) | 256 (D=96, 128, 256)
    constexpr int VEC_LANES   = subwarp_lanes<D>();       // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int ROW_WORKERS = KV_THREADS / VEC_LANES;   // 16 (D=64,96,128) | 8 (D=256)
    constexpr int SUB_PASSES  = 16 / ROW_WORKERS;         // 1 (D=64,96,128)  | 2 (D=256)
    constexpr int TOTAL_ITERS = BLOCK_N / ROW_WORKERS;    // 4 (D=64,96,128)  | 8 (D=256)
    constexpr int N_MP_WARPS  = D / 32;                   // 2 (D=64) | 3 (D=96) | 4 (D=128) | 8 (D=256)

    const int64_t n_brk = brk_start + static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv = static_cast<int64_t>(blockIdx.y);
    if (n_brk >= num_kv_bricks) return;

    const int64_t b_idx = b_hkv / h_kv_count;
    const int64_t h_kv  = b_hkv % h_kv_count;

    const int tid      = threadIdx.x;             // 0..KV_THREADS-1
    const int hw       = tid / VEC_LANES;         // 0..ROW_WORKERS-1
    const int col_lane = tid & (VEC_LANES - 1);
    const bool has_d   = (D != 96) || (col_lane < 12);
    const int d_base   = col_lane * 8;
    const bool head_fp4 = (quant_mode == RAY_QUANT_FP4_FP4) && (__ldg(&v_scale[b_hkv * D]) >= 0.0f);

    float mu_reg[8];
    float inv_vs_reg[8];
    if (has_d) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mu_reg[i]     = __ldg(&mu_K[b_hkv * D + d_base + i]);
            float raw_vs  = __ldg(&v_scale[b_hkv * D + d_base + i]);
            float vs      = (quant_mode == RAY_QUANT_FP4_FP4) ? fabsf(raw_vs) : raw_vs;
            inv_vs_reg[i] = 1.0f / fmaxf(vs, 1e-8f);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mu_reg[i]     = 0.0f;
            inv_vs_reg[i] = 1.0f;
        }
    }

    const int32_t* brk_lut = brick_to_seq + n_brk * BLOCK_N;
    const int valid_n      = __ldg(&brick_valid[n_brk]);

    float k_reg[TOTAL_ITERS][8];
    float v_reg[TOTAL_ITERS][8];
    #pragma unroll
    for (int it = 0; it < TOTAL_ITERS; ++it) {
        int r = it * ROW_WORKERS + hw;
        int32_t orig_s = __ldg(&brk_lut[r]);
        int64_t rel_s  = static_cast<int64_t>(orig_s) - slab_seq_offset;
        if (has_d && orig_s >= 0 && rel_s >= 0 && rel_s < slab_seq_len) {
            int64_t kv_off = ((b_idx * slab_seq_len + rel_s) * h_kv_count + h_kv) * D;
            const Pack8<data_t>* k_ptr = reinterpret_cast<const Pack8<data_t>*>(K_slab + kv_off);
            const Pack8<data_t>* v_ptr = reinterpret_cast<const Pack8<data_t>*>(V_slab + kv_off);
            Pack8<data_t> kp = load_pack8_ldg(&k_ptr[col_lane]);
            Pack8<data_t> vp = load_pack8_ldg(&v_ptr[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_reg[it][i] = to_f32<data_t>(kp.v[i]) - mu_reg[i];
                v_reg[it][i] = to_f32<data_t>(vp.v[i]) * inv_vs_reg[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_reg[it][i] = 0.0f;
                v_reg[it][i] = 0.0f;
            }
        }
        apply_wht_lane_inplace<D>(k_reg[it], col_lane);
    }

    __shared__ float smem_k_sub[16][D];
    __shared__ float smem_v_sub[16][D];
    __shared__ float smem_pmax_k[4][N_MP_WARPS];

    float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float pw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float k_tot = 0.0f;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        __syncthreads();
        if (has_d) {
            #pragma unroll
            for (int sp = 0; sp < SUB_PASSES; ++sp) {
                int r_sub  = sp * ROW_WORKERS + hw;
                int it_idx = p * SUB_PASSES + sp;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    smem_k_sub[r_sub][d_base + i] = k_reg[it_idx][i];
                    smem_v_sub[r_sub][d_base + i] = v_reg[it_idx][i];
                }
            }
        }
        __syncthreads();

        int sub_n = min(16, max(0, valid_n - p * 16));
        if (tid < D && sub_n > 0) {
            float ks = 0.0f;
            float vs = 0.0f;
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                ks += smem_k_sub[h][tid];
                vs += smem_v_sub[h][tid];
            }
            k_tot += ks;
            float inv_sub = 1.0f / static_cast<float>(sub_n);
            pk[p] = ks * inv_sub;
            pv[p] = vs * inv_sub;
            pw[p] = static_cast<float>(sub_n);
        }
    }

    if (tid < D) {
        float inv_tot = (valid_n > 0) ? (1.0f / static_cast<float>(valid_n)) : 0.0f;
        K_bar[(b_hkv * num_kv_bricks + n_brk) * D + tid] =
            __float2half_rn(k_tot * inv_tot * sqrtf(sm_scale));

        const int w_mp = tid >> 5;
        const int l32  = tid & 31;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float amax_k = fabsf(pk[p]);
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, mask));
            }
            if (l32 == 0) {
                smem_pmax_k[p][w_mp] = amax_k;
            }
        }
    }
    __syncthreads();

    if (tid < D) {
        const int64_t pole_base = (b_hkv * mp_stride_bricks + n_brk) * 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float pmax_k = 1e-8f;
            #pragma unroll
            for (int w = 0; w < N_MP_WARPS; ++w) {
                pmax_k = fmaxf(pmax_k, smem_pmax_k[p][w]);
            }
            float raw_k_sc = pack_mp_pole_k_lane<D>(
                K_mp_int8 + (pole_base + p) * D, pk[p], pmax_k, tid, quant_mode, head_fp4
            );

            if (quant_mode == RAY_QUANT_INT8_B16) {
                reinterpret_cast<__half*>(V_mp_fp8)[(pole_base + p) * D + tid] = __float2half_rn(pv[p]);
            } else {
                __nv_fp8_storage_t qv_v = __nv_cvt_float_to_fp8(pv[p], __NV_SATFINITE, __NV_E4M3);
                V_mp_fp8[(pole_base + p) * D + tid] = static_cast<uint8_t>(qv_v);
            }
            if (tid == 0) {
                float k_p_scale = (pw[p] > 0.0f) ? raw_k_sc : 0.0f;
                float p_l2w     = (pw[p] > 0.0f) ? log2f(pw[p]) : -1e30f;
                mp_meta[pole_base + p] = make_float4(k_p_scale, p_l2w, 1.0f, 0.0f);
            }
        }
    }
}

template <typename data_t, int D = 128>
__global__ void pack_halo_kv_bricks_nhd_kernel(
    const data_t* __restrict__ K_halo,          // [B, halo_seq_len, H_kv, D]
    const data_t* __restrict__ V_halo,          // [B, halo_seq_len, H_kv, D]
    const data_t* __restrict__ K_sun,           // optional [B, sun_seq_len, H_kv, D]
    const data_t* __restrict__ V_sun,           // optional [B, sun_seq_len, H_kv, D]
    const int32_t* __restrict__ brick_to_seq,   // [num_kv_bricks * 64]
    const int32_t* __restrict__ brick_valid,    // [num_kv_bricks]
    const float* __restrict__ mu_K,             // [B * H_kv, D]
    const float* __restrict__ v_scale,          // [B * H_kv, D]
    int8_t* __restrict__ K_int8_pool,           // [B * H_kv, pool_bricks, 64, D]
    float* __restrict__ K_scale_pool,           // [B * H_kv, pool_bricks]
    uint8_t* __restrict__ V_fp8_T_pool,         // [B * H_kv, pool_bricks, D, 64]
    int32_t* __restrict__ pool_brick_valid,     // [pool_bricks]
    int64_t halo_brk_start,
    int64_t halo_brk_end,
    int64_t num_vid_bricks,
    int64_t pool_bricks,
    int64_t halo_seq_offset,
    int64_t halo_seq_len,
    int64_t sun_seq_offset,
    int64_t sun_seq_len,
    int64_t h_kv_count,
    int quant_mode = RAY_QUANT_INT8_FP8)
{
    constexpr int KV_THREADS  = (D == 64) ? 128 : 256;    // 128 (D=64) | 256 (D=96, 128, 256)
    constexpr int VEC_LANES   = subwarp_lanes<D>();       // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int ROW_WORKERS = KV_THREADS / VEC_LANES;   // 16 (D=64,96,128) | 8 (D=256)
    constexpr int TOTAL_ITERS = BLOCK_N / ROW_WORKERS;    // 4 (D=64,96,128)  | 8 (D=256)
    constexpr int KS_FP4      = (D + 63) / 64;
    constexpr int FP4_ROW_B   = KS_FP4 * 32;
    constexpr int SF_ROW_B    = KS_FP4 * 4;
    using VLayout             = PackedVBrickLayout<D>;

    const int64_t pool_slot = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv     = static_cast<int64_t>(blockIdx.y);
    if (pool_slot >= pool_bricks) return;

    const int64_t halo_len = halo_brk_end - halo_brk_start;
    const bool is_sun_slot = (pool_slot >= halo_len);
    const int64_t n_brk    = is_sun_slot ? (num_vid_bricks + (pool_slot - halo_len)) : (halo_brk_start + pool_slot);

    const int64_t b_idx = b_hkv / h_kv_count;
    const int64_t h_kv  = b_hkv % h_kv_count;

    const int tid      = threadIdx.x;             // 0..KV_THREADS-1
    const int hw       = tid / VEC_LANES;         // 0..ROW_WORKERS-1
    const int col_lane = tid & (VEC_LANES - 1);
    const bool has_d   = (D != 96) || (col_lane < 12);
    const int d_base   = col_lane * 8;

    const int valid_n   = __ldg(&brick_valid[n_brk]);
    const bool qk_fp8   = (quant_mode == RAY_QUANT_FP8_FP8 || quant_mode == RAY_QUANT_SM100_FP8);
    const bool pv_fp4   = (quant_mode == RAY_QUANT_INT8_FP4 || quant_mode == RAY_QUANT_FP4_FP4);
    const bool pv_b16   = (quant_mode == RAY_QUANT_INT8_B16);
    const bool sm100_qk = (quant_mode == RAY_QUANT_SM100_INT8 || quant_mode == RAY_QUANT_SM100_FP8);
    const bool head_fp4 = (quant_mode == RAY_QUANT_FP4_FP4) && (__ldg(&v_scale[b_hkv * D]) >= 0.0f);

    if (b_hkv == 0 && tid == 0) {
        pool_brick_valid[pool_slot] = valid_n;
    }

    float mu_reg[8];
    float inv_vs_reg[8];
    if (has_d) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mu_reg[i]     = __ldg(&mu_K[b_hkv * D + d_base + i]);
            float raw_vs  = __ldg(&v_scale[b_hkv * D + d_base + i]);
            float vs      = (quant_mode == RAY_QUANT_FP4_FP4) ? fabsf(raw_vs) : raw_vs;
            inv_vs_reg[i] = 1.0f / fmaxf(vs, 1e-8f);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mu_reg[i]     = 0.0f;
            inv_vs_reg[i] = 1.0f;
        }
    }

    const int32_t* brk_lut = brick_to_seq + n_brk * BLOCK_N;
    int8_t* k_out_base  = K_int8_pool + (b_hkv * pool_bricks + pool_slot) * (BLOCK_N * D);
    float*  k_scale_out = K_scale_pool + (b_hkv * pool_bricks + pool_slot) * BLOCK_N;
    const float max_k_code = qk_fp8 ? FP8_QK_MAX_SCALE : 127.0f;
    const float inv_max_k  = qk_fp8 ? (1.0f / FP8_QK_MAX_SCALE) : (1.0f / 127.0f);

    union HaloVSmem {
        __align__(16) uint8_t  vt[D][80];
        __align__(16) uint16_t vt_b16[D][72];
        Nvfp4BrickVSmem<D, ROW_WORKERS> nvfp4;
    };
    __shared__ HaloVSmem u_smem;

    float v_reg[TOTAL_ITERS][8];

    #pragma unroll
    for (int it = 0; it < TOTAL_ITERS; ++it) {
        int r = it * ROW_WORKERS + hw;
        int32_t orig_s = __ldg(&brk_lut[r]);
        const data_t* src_k = nullptr;
        const data_t* src_v = nullptr;
        int64_t rel_s = -1;
        int64_t s_len = 0;

        if (orig_s >= 0) {
            if (!is_sun_slot) {
                rel_s = static_cast<int64_t>(orig_s) - halo_seq_offset;
                s_len = halo_seq_len;
                src_k = K_halo;
                src_v = V_halo;
            } else if (K_sun != nullptr && V_sun != nullptr) {
                rel_s = static_cast<int64_t>(orig_s) - sun_seq_offset;
                s_len = sun_seq_len;
                src_k = K_sun;
                src_v = V_sun;
            }
        }

        float k_cur[8];
        float row_vmax = 0.0f;
        float row_vsum = 0.0f;
        uint16_t vp_b16[8] = {0u};
        bool valid_tok = (src_k != nullptr && rel_s >= 0 && rel_s < s_len);
        if (valid_tok && has_d) {
            int64_t kv_off = ((b_idx * s_len + rel_s) * h_kv_count + h_kv) * D;
            Pack8<data_t> kp = load_pack8_ldg(reinterpret_cast<const Pack8<data_t>*>(src_k + kv_off) + col_lane);
            Pack8<data_t> vp = load_pack8_ldg(reinterpret_cast<const Pack8<data_t>*>(src_v + kv_off) + col_lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_cur[i]     = to_f32<data_t>(kp.v[i]) - mu_reg[i];
                float vn     = to_f32<data_t>(vp.v[i]) * inv_vs_reg[i];
                v_reg[it][i] = vn;
                if (pv_b16) {
                    vp_b16[i] = *reinterpret_cast<const uint16_t*>(&vp.v[i]);
                } else if (pv_fp4) {
                    float av = fabsf(vn);
                    row_vmax = fmaxf(row_vmax, av);
                    row_vsum += av;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_cur[i]     = 0.0f;
                v_reg[it][i] = 0.0f;
            }
        }

        if (pv_fp4) {
            #pragma unroll
            for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
                row_vmax = fmaxf(row_vmax, __shfl_xor_sync(0xffffffffu, row_vmax, mask));
                row_vsum += __shfl_xor_sync(0xffffffffu, row_vsum, mask);
            }
            if (col_lane == 0) {
                u_smem.nvfp4.tok_vmax[r] = fmaxf(row_vsum * (1.0f / static_cast<float>(D)), 0.30f * row_vmax);
            }
        }

        apply_wht_lane_inplace<D>(k_cur, col_lane);

        float tok_k_max = 1e-8f;
        if (valid_tok && has_d) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tok_k_max = fmaxf(tok_k_max, fabsf(k_cur[i]));
            }
        }
        #pragma unroll
        for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
            tok_k_max = fmaxf(tok_k_max, __shfl_xor_sync(0xffffffffu, tok_k_max, mask));
        }

        if (head_fp4) {
            float inv_norm = NVFP4_QK_NORM_DIV * fast_rcpf_pos(tok_k_max);
            float loc_max  = 0.0f;
            float k_sc8[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float ks = k_cur[i] * inv_norm;
                k_sc8[i] = ks;
                loc_max  = fmaxf(loc_max, fabsf(ks));
            }
            float blk16_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, 1)) * 0.92f;
            float inv_sf16;
            uint8_t sf_u8 = cvt_pos_f32_to_ue4m3_fast(blk16_max * (1.0f / 6.0f), inv_sf16);
            uint32_t pk8 = pack_f32x8_to_e2m1x8(
                k_sc8[0] * inv_sf16, k_sc8[1] * inv_sf16, k_sc8[2] * inv_sf16, k_sc8[3] * inv_sf16,
                k_sc8[4] * inv_sf16, k_sc8[5] * inv_sf16, k_sc8[6] * inv_sf16, k_sc8[7] * inv_sf16
            );
            uint8_t* k_brk_u8 = reinterpret_cast<uint8_t*>(k_out_base);
            uint8_t* k_sf_u8  = k_brk_u8 + BLOCK_N * FP4_ROW_B;
            int c16_phys = swizzle_fp4_row_col16<FP4_ROW_B>(r, col_lane >> 2);
            reinterpret_cast<uint32_t*>(k_brk_u8 + r * FP4_ROW_B + c16_phys * 16)[col_lane & 3] = pk8;
            if ((col_lane & 1) == 0) {
                k_sf_u8[r * SF_ROW_B + (col_lane >> 1)] = sf_u8;
            }
            if (col_lane == 0) {
                k_scale_out[r] = valid_tok ? (tok_k_max * (1.0f / NVFP4_QK_NORM_DIV)) : 0.0f;
            }
        } else {
            if (has_d) {
                float inv_k_tok = max_k_code / tok_k_max;
                uint32_t pk_lo = qk_fp8
                    ? pack_f32x4_to_e4m3x4(k_cur[0] * inv_k_tok, k_cur[1] * inv_k_tok, k_cur[2] * inv_k_tok, k_cur[3] * inv_k_tok)
                    : pack_f32x4_to_s8x4  (k_cur[0] * inv_k_tok, k_cur[1] * inv_k_tok, k_cur[2] * inv_k_tok, k_cur[3] * inv_k_tok);
                uint32_t pk_hi = qk_fp8
                    ? pack_f32x4_to_e4m3x4(k_cur[4] * inv_k_tok, k_cur[5] * inv_k_tok, k_cur[6] * inv_k_tok, k_cur[7] * inv_k_tok)
                    : pack_f32x4_to_s8x4  (k_cur[4] * inv_k_tok, k_cur[5] * inv_k_tok, k_cur[6] * inv_k_tok, k_cur[7] * inv_k_tok);
                if (sm100_qk) {
                    store_sm100_qk_vec8<D>(k_out_base, BLOCK_N, r, col_lane, make_uint2(pk_lo, pk_hi));
                } else {
                    int kc_phys8 = (swizzle_k_col16<D>(r, col_lane >> 1) << 1) | (col_lane & 1);
                    reinterpret_cast<uint2*>(k_out_base + r * D)[kc_phys8] = make_uint2(pk_lo, pk_hi);
                }

                if (pv_b16) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        u_smem.vt_b16[d_base + i][r] = vp_b16[i];
                    }
                } else if (!pv_fp4) {
                    int k_pv = sm100_qk ? r : seq_row_to_pv_col(r);
                    uint32_t pv_lo = pack_f32x4_to_e4m3x4(
                        v_reg[it][0], v_reg[it][1], v_reg[it][2], v_reg[it][3]);
                    uint32_t pv_hi = pack_f32x4_to_e4m3x4(
                        v_reg[it][4], v_reg[it][5], v_reg[it][6], v_reg[it][7]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        u_smem.vt[d_base + i][k_pv]     = static_cast<uint8_t>((pv_lo >> (i * 8)) & 0xFFu);
                        u_smem.vt[d_base + 4 + i][k_pv] = static_cast<uint8_t>((pv_hi >> (i * 8)) & 0xFFu);
                    }
                }
            }
            if (col_lane == 0) {
                k_scale_out[r] = valid_tok ? (tok_k_max * inv_max_k) : 0.0f;
            }
        }
    }
    __syncthreads();

    if (pv_fp4) {
        uint8_t* v_dst = V_fp8_T_pool + (b_hkv * pool_bricks + pool_slot) * VLayout::TOTAL_BYTES;
        finish_pack_v_brick_nvfp4<D, KV_THREADS, ROW_WORKERS, TOTAL_ITERS>(
            u_smem.nvfp4, v_reg, v_dst, valid_n, tid, hw, d_base, has_d
        );
    } else if (pv_b16) {
        uint16_t* vt_out_b16 = reinterpret_cast<uint16_t*>(V_fp8_T_pool) + (b_hkv * pool_bricks + pool_slot) * (D * BLOCK_N);
        for (int idx8 = tid; idx8 < 8 * D; idx8 += KV_THREADS) {
            int d_row  = idx8 >> 3;
            int vc_log = idx8 & 7;
            uint4 vec16 = *reinterpret_cast<const uint4*>(&u_smem.vt_b16[d_row][vc_log * 8]);
            reinterpret_cast<uint4*>(vt_out_b16 + d_row * BLOCK_N)[swizzle_128B_col16(d_row, vc_log)] = vec16;
        }
    } else {
        uint8_t* vt_out_base = V_fp8_T_pool + (b_hkv * pool_bricks + pool_slot) * (D * BLOCK_N);
        for (int idx16 = tid; idx16 < 4 * D; idx16 += KV_THREADS) {
            int d_row  = idx16 >> 2;
            int vc_log = idx16 & 3;
            uint4 vec16 = *reinterpret_cast<const uint4*>(&u_smem.vt[d_row][vc_log * 16]);
            reinterpret_cast<uint4*>(vt_out_base + d_row * BLOCK_N)[swizzle_64B_col16(d_row, vc_log)] = vec16;
        }
    }
}

} // namespace ray_attn
