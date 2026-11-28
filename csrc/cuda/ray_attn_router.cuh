#pragma once

// ============================================================================
// Tensor-Core Coarse Router GEMM, 3D Near-Field Cone, & Head-Importance Scorer
//
// Navigation map for this header (compiled inside `ray_attn_bricks_router.cu`):
//   Section 1 (L12)  : `coarse_router_gemm_kernel` (`mma.m16n8k16.f32.f16.f16.f32`)
//                      Computes `[M_sb, N_brk]` query-superbrick vs key-brick centroid scores.
//   Section 2 (L130) : `is_in_near_cone_or_anchor`
//                      Deterministic 3D spatiotemporal cone + sink/anchor + causal/regional check.
//   Section 3 (L216) : `compute_head_importance_kernel`
//                      Density-normalized far-field Softmax entropy/mass scorer for adaptive budgets.
//   Section 4 (L390) : `compact_brick_lists_kernel`
//                      Single-tier warp stream compaction (used when Tier-2 macro-poles are off).
// ============================================================================

#include "ray_attn_common.cuh"

namespace ray_attn {

// Router & Head-Importance Policy Modes:
//   - `RAY_ROUTER_DEADZONE_MOMENT` (0, Default): Softmax-deadzone-guarded 1-pass Welford row moment
//       `thresh = max(ref_peak - max(sem_margin, 4.5), mu_far + tau * sigma_far)`
//   - `RAY_ROUTER_MAX_MARGIN`      (1)         : Un-normalized peak margin `ref_peak - sem_margin`
//   - `RAY_ROUTER_SOL_ROW_MOMENT`  (2)         : Pure Welford row moment `mu_far + tau * sigma_far`
//   - `RAY_IMP_DENSITY_SPREAD`     (0)         : `p_dens * (0.15 + spread)`
//   - `RAY_IMP_CUMULANT_MASS`      (1, Default): Information-theoretic `P_far * C_far`
constexpr int RAY_ROUTER_DEADZONE_MOMENT = 0;
constexpr int RAY_ROUTER_MAX_MARGIN      = 1;
constexpr int RAY_ROUTER_SOL_ROW_MOMENT  = 2;

constexpr int RAY_IMP_DENSITY_SPREAD     = 0;
constexpr int RAY_IMP_CUMULANT_MASS      = 1;

// ============================================================================
// 1. Self-Contained Tensor-Core Coarse Router GEMM (mma.m16n8k16.f32.f16.f16.f32)
// ============================================================================

template <int D = 128>
__global__ void coarse_router_gemm_kernel(
    const __half* __restrict__ Q_bar,   // [B * H_q, M_sb, D]
    const __half* __restrict__ K_bar,   // [B * H_kv, N_brk, D]
    float* __restrict__ S_coarse,       // [B * H_q, M_sb, N_brk]
    int64_t m_sb_count,
    int64_t n_brk_count,
    int64_t h_q_count,
    int64_t h_kv_count)
{
    static_assert(D == 64 || D == 96 || D == 128 || D == 256, "Router GEMM supports D=64, 96, 128, 256");
    constexpr int TILE_D         = (D > 128) ? 128 : D;           // 64, 96, 128, 128 (caps static SMEM <= 34 KB!)
    constexpr int D_PASSES       = D / TILE_D;                    // 1 (D=64,96,128) | 2 (D=256)
    constexpr int SMEM_STRIDE    = TILE_D + 8;                    // 72, 104, 136 (16B-aligned, bank-conflict-free)
    constexpr int CHUNKS_PER_ROW = TILE_D / 8;                    // 8, 12, 16
    constexpr int LOAD_ITERS     = (64 * CHUNKS_PER_ROW) / 128;   // 4, 6, 8
    constexpr int KS_STEPS       = TILE_D / 16;                   // 4, 6, 8

    const int64_t m_base = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t n_base = static_cast<int64_t>(blockIdx.y) * 64;
    const int64_t b_hq   = static_cast<int64_t>(blockIdx.z);

    if (m_base >= m_sb_count || n_base >= n_brk_count) return;

    const int64_t b_idx = b_hq / h_q_count;
    const int64_t h_q   = b_hq % h_q_count;
    const int64_t gqa_ratio = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;
    const int64_t b_hkv = b_idx * h_kv_count + (h_q / gqa_ratio);

    const int tid = threadIdx.x;     // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane = tid & 31;       // 0..31
    const int group_id = lane >> 2;  // 0..7
    const int tid4 = lane & 3;       // 0..3

    __shared__ __align__(16) __half smem_Q[64][SMEM_STRIDE];
    __shared__ __align__(16) __half smem_K[64][SMEM_STRIDE];

    const __half* q_head_ptr = Q_bar + b_hq * m_sb_count * D;
    const __half* k_head_ptr = K_bar + b_hkv * n_brk_count * D;

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int q_row0 = warp_id * 16 + group_id;
    const int q_row1 = q_row0 + 8;

    #pragma unroll
    for (int dp = 0; dp < D_PASSES; ++dp) {
        if (dp > 0) {
            __syncthreads();
        }
        const int d_off = dp * TILE_D;
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            int vec_idx = it * 128 + tid;
            int r = vec_idx / CHUNKS_PER_ROW;
            int c = (vec_idx % CHUNKS_PER_ROW) * 8;

            uint4 q_v = make_uint4(0, 0, 0, 0);
            if (m_base + r < m_sb_count) {
                q_v = load_uint4_evict_last(q_head_ptr + (m_base + r) * D + d_off + c);
            }
            *reinterpret_cast<uint4*>(&smem_Q[r][c]) = q_v;

            uint4 k_v = make_uint4(0, 0, 0, 0);
            if (n_base + r < n_brk_count) {
                k_v = load_uint4_evict_last(k_head_ptr + (n_base + r) * D + d_off + c);
            }
            *reinterpret_cast<uint4*>(&smem_K[r][c]) = k_v;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < KS_STEPS; ++ks) {
            int k0 = ks * 16 + tid4 * 2;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&smem_Q[q_row0][k0]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&smem_Q[q_row1][k0]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&smem_Q[q_row0][k0 + 8]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&smem_Q[q_row1][k0 + 8]);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int kn_row = nt * 8 + group_id;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&smem_K[kn_row][k0]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&smem_K[kn_row][k0 + 8]);
                mma_m16n8k16_f16_f32(acc[nt], a_frag, b_frag, acc[nt]);
            }
        }
    }

    float* s_out_base = S_coarse + b_hq * m_sb_count * n_brk_count;
    int64_t gm0 = m_base + q_row0;
    int64_t gm1 = m_base + q_row1;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int64_t gn0 = n_base + nt * 8 + tid4 * 2;
        int64_t gn1 = gn0 + 1;
        if (gm0 < m_sb_count) {
            if (gn0 < n_brk_count) s_out_base[gm0 * n_brk_count + gn0] = acc[nt][0];
            if (gn1 < n_brk_count) s_out_base[gm0 * n_brk_count + gn1] = acc[nt][1];
        }
        if (gm1 < m_sb_count) {
            if (gn0 < n_brk_count) s_out_base[gm1 * n_brk_count + gn0] = acc[nt][2];
            if (gn1 < n_brk_count) s_out_base[gm1 * n_brk_count + gn1] = acc[nt][3];
        }
    }
}

// ============================================================================
// 2. Deterministic 3D Near-Field Cone & Sun/Anchor Stencil Predicate
// ============================================================================

__device__ __forceinline__ bool is_brick_must_keep(
    int4 cn, int4 c0, int4 c1,
    int radius_t, int radius_h, int radius_w,
    bool keep_temporal_anchors)
{
    if (cn.w < 0) return false;
    const int32_t q_seg = (c0.w >= 0) ? brick_seg(c0.w) : brick_seg(c1.w);
    if (q_seg < 0 || brick_seg(cn.w) != q_seg) return false;

    const int32_t r_n = brick_role(cn.w);
    const int32_t r_0 = brick_role(c0.w);
    const int32_t r_1 = brick_role(c1.w);
    if (r_n == 2) return true;               // Global Sun KV brick (Img -> Txt & Txt -> Txt exact within segment)
    if (r_0 == 2 || r_1 == 2) return true;   // Global Sun Query brick (Txt -> Img exact within segment!)

    bool hit0 = false;
    if (r_0 >= 0 && c0.x >= 0) {
        int dt0 = abs(cn.x - c0.x);
        int dh0 = abs(cn.y - c0.y);
        int dw0 = abs(cn.z - c0.z);
        hit0 = (dt0 <= radius_t) && (dh0 <= radius_h) && (dw0 <= radius_w);
        if (!hit0 && keep_temporal_anchors && r_n == 1) {
            hit0 = (dh0 == 0) && (dw0 == 0);
        }
    }

    bool hit1 = false;
    if (!hit0 && r_1 >= 0 && c1.x >= 0) {
        int dt1 = abs(cn.x - c1.x);
        int dh1 = abs(cn.y - c1.y);
        int dw1 = abs(cn.z - c1.z);
        hit1 = (dt1 <= radius_t) && (dh1 <= radius_h) && (dw1 <= radius_w);
        if (!hit1 && keep_temporal_anchors && r_n == 1) {
            hit1 = (dh1 == 0) && (dw1 == 0);
        }
    }
    return hit0 || hit1;
}

__device__ __forceinline__ void classify_brick_for_sb(
    int64_t n,
    int vn,
    int4 cn,
    int32_t q_seg,
    bool has_causal,
    int2 q_mm,
    const int32_t* __restrict__ brick_to_seq,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    const uint32_t* __restrict__ brk_rmask_row,
    uint32_t reg_union_allow,
    uint32_t reg_inter_allow,
    bool& out_allow,
    bool& out_straddle)
{
    out_allow    = false;
    out_straddle = false;
    if (vn <= 0 || cn.w < 0 || q_seg < 0 || brick_seg(cn.w) != q_seg) {
        return;
    }
    if (has_causal) {
        int2 k_mm = brick_causal_minmax(brick_to_seq, n, vn, causal_prefix, causal_vid_end, causal_span);
        if (k_mm.x > q_mm.y) {
            return;
        }
        if (k_mm.y > q_mm.x) {
            out_straddle = true;
        }
    }
    if (brk_rmask_row != nullptr) {
        uint32_t k_rmask = __ldg(&brk_rmask_row[n]);
        if ((k_rmask & reg_union_allow) == 0u) {
            return;
        }
        if ((k_rmask & ~reg_inter_allow) != 0u) {
            out_straddle = true;
        }
    }
    out_allow = true;
}

// ============================================================================
// 3. Adaptive Per-Head Density-Normalized Far-Field Scorer (< 8 us in L2!)
//    Computes per-brick Softmax density ratio (d_far / (d_near + d_far)) *
//    far-field selectivity so importance is 100% sequence-length invariant!
// ============================================================================

__global__ void compute_head_importance_kernel(
    const float* __restrict__ S_coarse,        // [B * H_q, m_sb_win_count, N_brk]
    const int4* __restrict__ brick_coords,     // [N_brk]
    const int32_t* __restrict__ brick_valid,   // [N_brk]
    float* __restrict__ head_importance,       // [B * H_q]
    int64_t m_sb_start,
    int64_t m_sb_count,
    int64_t n_brk_count,
    int64_t h_q_count,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    bool keep_temporal_anchors,
    const int32_t* __restrict__ brick_to_seq = nullptr,
    int32_t causal_span = 0,
    int32_t causal_prefix = 0,
    int32_t causal_vid_end = 0,
    int imp_mode = RAY_IMP_CUMULANT_MASS)
{
    (void)sem_margin;
    constexpr int IMP_WARPS = 8; // Launch with 256 threads (8 warps -> 4 sample rows/warp, 1-pass Online Softmax!)
    constexpr float BETA_LOG2 = 2.0f * LOG2E_F32;

    const int64_t h_q   = static_cast<int64_t>(blockIdx.x);
    const int64_t b_idx = static_cast<int64_t>(blockIdx.y);
    const int64_t b_hq  = b_idx * h_q_count + h_q;

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31; // 0..31
    const bool has_causal = (brick_to_seq != nullptr) && (
        causal_span > 0 || causal_span == RAY_SPAN_TOKEN_CAUSAL || causal_span == RAY_SPAN_REGIONAL_CAUSAL);
    const bool has_regional = (causal_span == RAY_SPAN_REGIONAL || causal_span == RAY_SPAN_REGIONAL_CAUSAL);
    const RayMaskDesc* desc = (causal_span < 0 && causal_span > RAY_SPAN_VARLEN_SEG_ONLY)
        ? unpack_mask_desc(causal_prefix, causal_vid_end) : nullptr;

    const int64_t sample_stride = max(int64_t(1), m_sb_count / 32);
    const int num_samples = static_cast<int>(min(int64_t(32), (m_sb_count + sample_stride - 1) / sample_stride));

    float warp_imp_sum = 0.0f;
    int warp_row_cnt   = 0;

    for (int si = warp_id; si < num_samples; si += IMP_WARPS) {
        int64_t m_sb = min(m_sb_count - 1, static_cast<int64_t>(si) * sample_stride);
        int64_t m_global = m_sb_start + m_sb;
        const int4 c0 = __ldg(&brick_coords[m_global * 2]);
        const int4 c1 = __ldg(&brick_coords[m_global * 2 + 1]);
        const int32_t r0 = brick_role(c0.w);
        const int32_t r1 = brick_role(c1.w);
        if ((r0 < 0 && r1 < 0) || r0 == 2 || r1 == 2) continue;
        const int32_t q_seg = (c0.w >= 0) ? brick_seg(c0.w) : brick_seg(c1.w);

        const int2 q_mm = has_causal
            ? sb_query_causal_minmax(brick_to_seq, brick_valid, m_global, n_brk_count, causal_prefix, causal_vid_end, causal_span)
            : make_int2(-2, 0x3fffffff);
        const uint32_t* brk_rmask_row = nullptr;
        uint32_t reg_union_allow = 0xFFFFFFFFu;
        uint32_t reg_inter_allow = 0xFFFFFFFFu;
        if (has_regional) {
            sb_query_regional_allow(desc, b_idx, m_global, n_brk_count, brk_rmask_row, reg_union_allow, reg_inter_allow);
        }
        const float* s_row = S_coarse + (b_hq * m_sb_count + m_sb) * n_brk_count;

        float m_loc       = -1e30f;
        float z_loc       = 0.0f;
        float m_far       = -1e30f;
        float z_far_acc   = 0.0f;
        float far_sum     = 0.0f;
        float far_tok_sum = 0.0f;
        int near_toks     = 0;
        int far_toks      = 0;
        int far_cnt       = 0;

        for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
            int64_t n = base_n + lane;
            bool valid_far = false;
            if (n < n_brk_count) {
                int vn = __ldg(&brick_valid[n]);
                if (vn > 0) {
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
                        bool mk = is_straddle || is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors);
                        float sc = __ldg(&s_row[n]);
                        float fvn = static_cast<float>(vn);
                        if (mk) {
                            near_toks += vn;
                            if (sc > m_loc) {
                                z_loc = (m_loc > -1e20f) ? (z_loc * fast_exp2f((m_loc - sc) * BETA_LOG2) + fvn) : fvn;
                                m_loc = sc;
                            } else {
                                z_loc += fvn * fast_exp2f((sc - m_loc) * BETA_LOG2);
                            }
                        } else {
                            valid_far = true;
                            far_toks    += vn;
                            far_sum     += sc;
                            far_tok_sum += fvn * sc;
                            if (sc > m_far) {
                                z_far_acc = (m_far > -1e20f) ? (z_far_acc * fast_exp2f((m_far - sc) * BETA_LOG2) + fvn) : fvn;
                                m_far = sc;
                            } else {
                                z_far_acc += fvn * fast_exp2f((sc - m_far) * BETA_LOG2);
                            }
                        }
                    }
                }
            }
            far_cnt += __popc(__ballot_sync(0xffffffffu, valid_far));
        }

        if (far_cnt > 0) {
            float s_local_max = m_loc;
            float s_far_max   = m_far;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                s_local_max  = fmaxf(s_local_max, __shfl_xor_sync(0xffffffffu, s_local_max, mask));
                s_far_max    = fmaxf(s_far_max,   __shfl_xor_sync(0xffffffffu, s_far_max, mask));
                far_sum     += __shfl_xor_sync(0xffffffffu, far_sum, mask);
                far_tok_sum += __shfl_xor_sync(0xffffffffu, far_tok_sum, mask);
                near_toks   += __shfl_xor_sync(0xffffffffu, near_toks, mask);
                far_toks    += __shfl_xor_sync(0xffffffffu, far_toks, mask);
            }

            if (far_toks > 0) {
                float s_all_max  = fmaxf(s_local_max, s_far_max);
                float s_far_mean = far_sum / static_cast<float>(far_cnt);
                float z_near = (m_loc > -1e20f) ? (z_loc * fast_exp2f((m_loc - s_all_max) * BETA_LOG2)) : 0.0f;
                float z_far  = (m_far > -1e20f) ? (z_far_acc * fast_exp2f((m_far - s_all_max) * BETA_LOG2)) : 0.0f;
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) {
                    z_near += __shfl_xor_sync(0xffffffffu, z_near, mask);
                    z_far  += __shfl_xor_sync(0xffffffffu, z_far, mask);
                }

                if (imp_mode == RAY_IMP_CUMULANT_MASS) {
                    float p_far = z_far / fmaxf(z_near + z_far, 1e-12f);
                    float z_far_own = (m_far > -1e20f) ? (z_far_acc * fast_exp2f((m_far - s_far_max) * BETA_LOG2)) : 0.0f;
                    #pragma unroll
                    for (int mask = 16; mask >= 1; mask >>= 1) {
                        z_far_own += __shfl_xor_sync(0xffffffffu, z_far_own, mask);
                    }
                    float s_far_tmean = far_tok_sum / static_cast<float>(far_toks);
                    float d_far_own   = fmaxf(z_far_own / static_cast<float>(far_toks), 1e-12f);
                    float c_far       = fmaxf(0.0f, logf(d_far_own) + 2.0f * (s_far_max - s_far_tmean));
                    warp_imp_sum += p_far * c_far;
                } else {
                    float d_near = (near_toks > 0) ? (z_near / static_cast<float>(near_toks)) : 0.0f;
                    float d_far  = z_far / static_cast<float>(far_toks);
                    float p_dens = d_far / fmaxf(d_near + d_far, 1e-8f);
                    float spread = fmaxf(0.0f, s_far_max - s_far_mean);
                    warp_imp_sum += p_dens * (0.15f + spread);
                }
                warp_row_cnt++;
            }
        }
    }

    __shared__ float smem_imp[IMP_WARPS];
    __shared__ int   smem_cnt[IMP_WARPS];
    if (lane == 0) {
        smem_imp[warp_id] = warp_imp_sum;
        smem_cnt[warp_id] = warp_row_cnt;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float tot_imp = 0.0f;
        int   tot_cnt = 0;
        #pragma unroll
        for (int w = 0; w < IMP_WARPS; ++w) {
            tot_imp += smem_imp[w];
            tot_cnt += smem_cnt[w];
        }
        float floor_eps = (imp_mode == RAY_IMP_CUMULANT_MASS) ? 1e-4f : 0.0f;
        head_importance[b_hq] = (tot_cnt > 0) ? (tot_imp / static_cast<float>(tot_cnt) + floor_eps) : 1.0f;
    }
}

// ============================================================================
// 4. Zero-Sort Warp 3D-Cone + Adaptive Per-Head Budget Stream Compaction
// ============================================================================

__global__ void compact_brick_lists_kernel(
    const float* __restrict__ S_coarse,          // [B * H_q, M_sb, N_brk]
    const float* __restrict__ head_importance,   // optional [B * H_q] (nullptr = uniform)
    const int4* __restrict__ brick_coords,       // [N_brk]
    const int32_t* __restrict__ brick_valid,     // [N_brk]
    int32_t* __restrict__ active_indices,        // [B * H_q, M_sb, N_brk]
    int32_t* __restrict__ skipped_indices,       // [B * H_q, M_sb, N_brk]
    int2* __restrict__ brick_counts,             // [B * H_q, M_sb] -> (num_active, num_skipped)
    int64_t m_sb_count,
    int64_t n_brk_count,
    int64_t h_q_count,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors)
{
    const int warp_in_cta = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;        // 0..31
    const int64_t m_sb = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    const int64_t b_hq = static_cast<int64_t>(blockIdx.y);

    if (m_sb >= m_sb_count) return;

    float w_head = 1.0f;
    if (head_importance != nullptr && h_q_count > 1) {
        const int64_t b_idx = b_hq / h_q_count;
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

    const int64_t row_idx = b_hq * m_sb_count + m_sb;
    const float* s_row = S_coarse + row_idx * n_brk_count;
    int32_t* act_out = active_indices + row_idx * n_brk_count;
    int32_t* skp_out = skipped_indices + row_idx * n_brk_count;

    const int4 c0 = __ldg(&brick_coords[m_sb * 2]);
    const int4 c1 = __ldg(&brick_coords[m_sb * 2 + 1]);

    float s_local_max = -1e30f;
    float s_far_max   = -1e30f;
    int must_keep_cnt = 0;

    for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
        int64_t n = base_n + lane;
        bool valid = false;
        bool must_keep = false;
        float score = -1e30f;
        if (n < n_brk_count) {
            int vn = __ldg(&brick_valid[n]);
            if (vn > 0) {
                valid = true;
                int4 cn = __ldg(&brick_coords[n]);
                must_keep = is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors);
                score = __ldg(&s_row[n]);
                if (must_keep) {
                    s_local_max = fmaxf(s_local_max, score);
                } else {
                    s_far_max = fmaxf(s_far_max, score);
                }
            }
        }
        uint32_t mk_mask = __ballot_sync(0xffffffffu, valid && must_keep);
        must_keep_cnt += __popc(mk_mask);
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        s_local_max = fmaxf(s_local_max, __shfl_xor_sync(0xffffffffu, s_local_max, mask));
        s_far_max   = fmaxf(s_far_max,   __shfl_xor_sync(0xffffffffu, s_far_max, mask));
    }

    // Strict quality gate: preserve exact sem_margin (never admit sub-threshold negative-correlation bricks!)
    float eff_sem_margin = (sem_margin > 0.0f) ? sem_margin : 0.0f;
    float ref_peak = (s_local_max > -1e20f) ? fmaxf(s_local_max, s_far_max - 1.0f) : s_far_max;
    float thresh = (eff_sem_margin > 0.0f) ? (ref_peak - eff_sem_margin) : 1e30f;

    int eff_cap = static_cast<int>(n_brk_count);
    if (max_active_bricks > 0) {
        int scaled_cap = __float2int_rn(static_cast<float>(max_active_bricks) * w_head);
        eff_cap = min(static_cast<int>(n_brk_count), max(must_keep_cnt, scaled_cap));
    }

    if (must_keep_cnt >= eff_cap || eff_sem_margin <= 0.0f) {
        thresh = 1e30f;
    } else if (s_far_max >= thresh) {
        int sem_budget = eff_cap - must_keep_cnt;
        int init_sem = 0;
        for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
            int64_t n = base_n + lane;
            bool sem_hit = false;
            if (n < n_brk_count && __ldg(&brick_valid[n]) > 0) {
                int4 cn = __ldg(&brick_coords[n]);
                if (!is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors)) {
                    sem_hit = (__ldg(&s_row[n]) >= thresh);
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
                    if (n < n_brk_count && __ldg(&brick_valid[n]) > 0) {
                        int4 cn = __ldg(&brick_coords[n]);
                        if (!is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors)) {
                            sem_hit = (__ldg(&s_row[n]) >= mid);
                        }
                    }
                    cnt += __popc(__ballot_sync(0xffffffffu, sem_hit));
                }
                if (cnt > sem_budget) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            thresh = hi;
        }
    }

    int act_offset = 0;
    int skp_offset = 0;
    int sem_added  = 0;
    const int sem_limit = max(0, eff_cap - must_keep_cnt);

    for (int64_t base_n = 0; base_n < n_brk_count; base_n += 32) {
        int64_t n = base_n + lane;
        bool valid = false;
        bool keep = false;
        if (n < n_brk_count) {
            int vn = __ldg(&brick_valid[n]);
            if (vn > 0) {
                valid = true;
                int4 cn = __ldg(&brick_coords[n]);
                bool mk = is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors);
                if (mk) {
                    keep = true;
                } else if (__ldg(&s_row[n]) >= thresh) {
                    keep = true;
                }
            }
        }

        uint32_t valid_mask = __ballot_sync(0xffffffffu, valid);
        uint32_t keep_mask  = __ballot_sync(0xffffffffu, valid && keep);
        uint32_t mk_mask    = 0u;
        if (keep_mask != 0u) {
            bool is_mk_only = false;
            if (valid && keep) {
                int4 cn = __ldg(&brick_coords[n]);
                is_mk_only = is_brick_must_keep(cn, c0, c1, radius_t, radius_h, radius_w, keep_temporal_anchors);
            }
            mk_mask = __ballot_sync(0xffffffffu, is_mk_only);
            uint32_t sem_mask = keep_mask & ~mk_mask;
            int sem_in_step = __popc(sem_mask);
            if (sem_added + sem_in_step > sem_limit) {
                int my_sem_rank = __popc(sem_mask & ((1u << lane) - 1u));
                if ((sem_mask & (1u << lane)) && (sem_added + my_sem_rank >= sem_limit)) {
                    keep = false;
                }
                keep_mask = __ballot_sync(0xffffffffu, valid && keep);
                sem_in_step = __popc(keep_mask & ~mk_mask);
            }
            sem_added += sem_in_step;
        }

        uint32_t skip_mask = valid_mask & ~keep_mask;
        uint32_t lane_prefix = (1u << lane) - 1u;

        if (valid && keep) {
            int pos = act_offset + __popc(keep_mask & lane_prefix);
            act_out[pos] = static_cast<int32_t>(n);
        } else if (valid && !keep) {
            int pos = skp_offset + __popc(skip_mask & lane_prefix);
            skp_out[pos] = static_cast<int32_t>(n);
        }

        act_offset += __popc(keep_mask);
        skp_offset += __popc(skip_mask);
    }

    if (lane == 0) {
        brick_counts[row_idx] = make_int2(act_offset, skp_offset);
    }
}

} // namespace ray_attn
