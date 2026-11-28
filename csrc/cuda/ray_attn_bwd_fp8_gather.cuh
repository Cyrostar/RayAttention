#pragma once

// Header-isolation rule: no PyTorch/ATen headers in .cu / .cuh files.
#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"

namespace ray_attn {

// ============================================================================
// Orthonormal WHT_D + FP8 E4M3 Backward Brick Gather & Multipole Un-WHT Kernels
//    (`m16n8k32.e4m3` / Blackwell `SM120a` Full-Rate `QMMA.SF.16832.F32`)
//
//    Algebraic Invariant (`H_D^T == H_D`, `H_D^2 == I_D`):
//      - S  = Q K^T   == (Q H_D)(K H_D)^T
//      - dP = dO V^T  == (dO H_D)(V H_D)^T
//      - dQ = (dS (K H_D)) H_D
//      - dV = (P^T (dO H_D)) H_D
//      - dK = (dS^T (Q H_D)) H_D
//    All 4 backward Tensor-Core GEMMs execute in orthonormal WHT space with
//    dynamic per-token / per-brick FP32 scaling (`FP8_BWD_MAX_SCALE = 224.0f`),
//    guaranteeing full outlier equalization and GradScaler scale invariance.
// ============================================================================

template <int D = 128>
__global__ void unwht_bwd_multipole_grads_kernel(
    float* __restrict__ dK_mp_f32, // [total_hkv, head_poles_stride, D]
    float* __restrict__ dV_mp_f32, // [total_hkv, head_poles_stride, D]
    int64_t active_poles_per_head,
    int64_t head_poles_stride)
{
    constexpr int VEC_LANES    = D / 8;            // 16 (D=128) | 8 (D=64)
    constexpr int ROWS_PER_CTA = 256 / VEC_LANES;  // 16 (D=128) | 32 (D=64)

    const int64_t pole_idx = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA + (threadIdx.x / VEC_LANES);
    const int64_t b_hkv    = static_cast<int64_t>(blockIdx.y);
    const int     col_lane = threadIdx.x & (VEC_LANES - 1);
    const bool    valid_p  = (pole_idx < active_poles_per_head);

    float* dk_row = dK_mp_f32 + (b_hkv * head_poles_stride + pole_idx) * D + col_lane * 8;
    float* dv_row = dV_mp_f32 + (b_hkv * head_poles_stride + pole_idx) * D + col_lane * 8;

    float dk_v[8], dv_v[8];
    if (valid_p) {
        const float4* dkf4 = reinterpret_cast<const float4*>(dk_row);
        const float4* dvf4 = reinterpret_cast<const float4*>(dv_row);
        float4 k0 = dkf4[0], k1 = dkf4[1];
        float4 v0 = dvf4[0], v1 = dvf4[1];
        dk_v[0] = k0.x; dk_v[1] = k0.y; dk_v[2] = k0.z; dk_v[3] = k0.w;
        dk_v[4] = k1.x; dk_v[5] = k1.y; dk_v[6] = k1.z; dk_v[7] = k1.w;
        dv_v[0] = v0.x; dv_v[1] = v0.y; dv_v[2] = v0.z; dv_v[3] = v0.w;
        dv_v[4] = v1.x; dv_v[5] = v1.y; dv_v[6] = v1.z; dv_v[7] = v1.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dk_v[i] = 0.0f;
            dv_v[i] = 0.0f;
        }
    }

    apply_wht_lane_inplace<D>(dk_v, col_lane);
    apply_wht_lane_inplace<D>(dv_v, col_lane);

    if (valid_p) {
        float4* dkf4 = reinterpret_cast<float4*>(dk_row);
        float4* dvf4 = reinterpret_cast<float4*>(dv_row);
        dkf4[0] = make_float4(dk_v[0], dk_v[1], dk_v[2], dk_v[3]);
        dkf4[1] = make_float4(dk_v[4], dk_v[5], dk_v[6], dk_v[7]);
        dvf4[0] = make_float4(dv_v[0], dv_v[1], dv_v[2], dv_v[3]);
        dvf4[1] = make_float4(dv_v[4], dv_v[5], dv_v[6], dv_v[7]);
    }
}

template <typename data_t, int D = 128>
__global__ void gather_bwd_q_do_superbricks_fp8_nhd_kernel(
    const data_t* __restrict__ Q_nhd,           // [B, seq_len, H_q_stride, D]
    const data_t* __restrict__ dO_raw_nhd,      // [B, seq_len, H_q_stride, D]
    const float* __restrict__ cos_sin_q,        // optional [B_r, S_r, H_qr, D]
    const float* __restrict__ lse_bhs,          // [B, H_q_stride, lse_seq_len]
    const float* __restrict__ delta_bhs,        // [B, H_q_stride, lse_seq_len]
    const int32_t* __restrict__ brick_to_seq,   // [num_kv_bricks * 64] (or nullptr in DENSE_MODE)
    const float* __restrict__ mu_K,             // optional [B, H_kv_stats_stride, D] (for exact smooth_k LSE centering!)
    uint8_t* __restrict__ Q_fp8_wht,            // [B * H_q, m_sb_win_count, 128, D]
    uint8_t* __restrict__ Q_fp8_T,              // [B * H_q, m_sb_win_count, 2, D, 64]
    uint8_t* __restrict__ dO_fp8_wht,           // [B * H_q, m_sb_win_count, 128, D]
    uint8_t* __restrict__ dO_fp8_T,             // [B * H_q, m_sb_win_count, 2, D, 64]
    float* __restrict__ Q_wht_sc,               // [B * H_q, m_sb_win_count, 128]
    float* __restrict__ dO_wht_sc,              // [B * H_q, m_sb_win_count, 128]
    float* __restrict__ Q_sub_sc,               // [B * H_q, m_sb_win_count, 2]
    float* __restrict__ dO_sub_sc,              // [B * H_q, m_sb_win_count, 2]
    float* __restrict__ lse_sb,                 // [B * H_q, m_sb_win_count, 128]
    float* __restrict__ delta_sb,               // [B * H_q, m_sb_win_count, 128]
    __half* __restrict__ Q_bar,                 // optional [B * H_q, m_sb_win_count, D]
    float sm_scale,
    int64_t seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stats_stride,
    int64_t m_sb_start,
    int64_t m_sb_win_count,
    bool emit_centroids,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start)
{
    constexpr int Q_THREADS   = 2 * D;  // 256 (D=128) | 128 (D=64) -> 16 sub-warps!
    constexpr int VEC_LANES   = D / 8;  // 16 (D=128)  | 8 (D=64)
    constexpr int NUM_Q_WARPS = Q_THREADS / 32;

    const int64_t m_local  = static_cast<int64_t>(blockIdx.x);
    const int64_t m_global = m_sb_start + m_local;
    const int64_t b_hq     = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx    = b_hq / h_q_count;
    const int64_t h_q      = b_hq % h_q_count;

    const int tid      = threadIdx.x;           // 0..Q_THREADS-1
    const int warp_id  = tid >> 5;              // 0..NUM_Q_WARPS-1
    const int lane     = tid & 31;
    const int hw       = tid / VEC_LANES;       // 0..15
    const int col_lane = tid & (VEC_LANES - 1); // 0..VEC_LANES-1
    const int d_base   = col_lane * 8;

    float mu_reg[8];
    if (mu_K != nullptr) {
        const int64_t gqa_ratio = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;
        const int64_t h_kv      = h_q / gqa_ratio;
        const int64_t stat_base = (b_idx * h_kv_stats_stride + h_kv) * D + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_reg[i] = __ldg(&mu_K[stat_base + i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_reg[i] = 0.0f;
    }

    const int32_t* sb_lut = (brick_to_seq != nullptr) ? (brick_to_seq + m_global * BLOCK_M) : nullptr;
    const int64_t sb_idx  = b_hq * m_sb_win_count + m_local;

    uint8_t* qw_base  = Q_fp8_wht  + sb_idx * (BLOCK_M * D);
    uint8_t* dow_base = dO_fp8_wht + sb_idx * (BLOCK_M * D);
    float*   qsc_base = Q_wht_sc   + sb_idx * BLOCK_M;
    float*   dsc_base = dO_wht_sc  + sb_idx * BLOCK_M;
    float*   lse_base = lse_sb     + sb_idx * BLOCK_M;
    float*   del_base = delta_sb   + sb_idx * BLOCK_M;

    const float* lse_head   = lse_bhs   + (b_idx * h_q_stride + h_q) * lse_seq_len;
    const float* delta_head = delta_bhs + (b_idx * h_q_stride + h_q) * lse_seq_len;

    union SbFp8Smem {
        __align__(16) uint8_t xt[D][80];
        struct {
            float qsum[16][D];
            int   wvalid[NUM_Q_WARPS];
        } bar;
    };
    __shared__ SbFp8Smem u_smem;
    __shared__ float smem_sub_max[2][16];

    float q_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int warp_valid = 0;

    for (int sub = 0; sub < 2; ++sub) {
        float q_sub_reg[4][8];
        float do_sub_reg[4][8];
        float my_q_max  = 0.0f;
        float my_do_max = 0.0f;

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r_sub = (it << 4) + hw;      // 0..63
            int r_sb  = sub * 64 + r_sub;    // 0..127
            int32_t orig_s = (sb_lut != nullptr)
                ? __ldg(&sb_lut[r_sb])
                : static_cast<int32_t>(m_global * BLOCK_M + r_sb);
            bool valid_tok       = (orig_s >= 0 && orig_s < seq_len);
            bool active_grad_row = (valid_tok && orig_s < lse_seq_len);

            float q_cur[8], do_cur[8];
            if (valid_tok) {
                int64_t off = ((b_idx * seq_len + orig_s) * h_q_stride + h_q) * D;
                Pack8<data_t> qp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(Q_nhd + off)[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_cur[i] = to_f32<data_t>(qp.v[i]);
                if (active_grad_row) {
                    Pack8<data_t> dop = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(dO_raw_nhd + off)[col_lane]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) do_cur[i] = to_f32<data_t>(dop.v[i]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) do_cur[i] = 0.0f;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    q_cur[i]  = 0.0f;
                    do_cur[i] = 0.0f;
                }
            }

            if (rope_mode != ROPE_NONE && cos_sin_q != nullptr) {
                const float* cs_row = valid_tok
                    ? resolve_rope_cs_row<D>(cos_sin_q, b_idx, orig_s, h_q, seq_len,
                                             b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start)
                    : nullptr;
                apply_rope_lane_inplace<D>(q_cur, cs_row, col_lane, rope_mode);
            }

            float q_dot_mu = 0.0f;
            if (active_grad_row && mu_K != nullptr) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_dot_mu += q_cur[i] * mu_reg[i];
            }

            apply_wht_lane_inplace<D>(q_cur, col_lane);
            if (emit_centroids) {
                if (valid_tok) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) q_sum[i] += q_cur[i];
                }
                warp_valid += __popc(__ballot_sync(0xffffffffu, valid_tok && (col_lane == 0)));
            }

            if (!active_grad_row) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_cur[i] = 0.0f;
            }
            apply_wht_lane_inplace<D>(do_cur, col_lane);

            float tok_q_max  = 0.0f;
            float tok_do_max = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_sub_reg[it][i]  = q_cur[i];
                do_sub_reg[it][i] = do_cur[i];
                tok_q_max  = fmaxf(tok_q_max,  fabsf(q_cur[i]));
                tok_do_max = fmaxf(tok_do_max, fabsf(do_cur[i]));
            }
            #pragma unroll
            for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
                tok_q_max  = fmaxf(tok_q_max,  __shfl_xor_sync(0xffffffffu, tok_q_max,  mask));
                tok_do_max = fmaxf(tok_do_max, __shfl_xor_sync(0xffffffffu, tok_do_max, mask));
                q_dot_mu  += __shfl_xor_sync(0xffffffffu, q_dot_mu, mask);
            }

            float inv_q_sc  = (tok_q_max  > 1e-35f) ? (FP8_BWD_MAX_SCALE / tok_q_max)  : 0.0f;
            float inv_do_sc = (tok_do_max > 1e-35f) ? (FP8_BWD_MAX_SCALE / tok_do_max) : 0.0f;

            uint32_t pq_lo  = pack_f32x4_to_e4m3x4(q_cur[0]  * inv_q_sc,  q_cur[1]  * inv_q_sc,  q_cur[2]  * inv_q_sc,  q_cur[3]  * inv_q_sc);
            uint32_t pq_hi  = pack_f32x4_to_e4m3x4(q_cur[4]  * inv_q_sc,  q_cur[5]  * inv_q_sc,  q_cur[6]  * inv_q_sc,  q_cur[7]  * inv_q_sc);
            uint32_t pdo_lo = pack_f32x4_to_e4m3x4(do_cur[0] * inv_do_sc, do_cur[1] * inv_do_sc, do_cur[2] * inv_do_sc, do_cur[3] * inv_do_sc);
            uint32_t pdo_hi = pack_f32x4_to_e4m3x4(do_cur[4] * inv_do_sc, do_cur[5] * inv_do_sc, do_cur[6] * inv_do_sc, do_cur[7] * inv_do_sc);

            int phys_col_q = (swizzle_k_col16<D>(r_sb, col_lane >> 1) << 1) | (col_lane & 1);
            reinterpret_cast<uint2*>(qw_base  + r_sb * D)[phys_col_q] = make_uint2(pq_lo, pq_hi);
            reinterpret_cast<uint2*>(dow_base + r_sb * D)[phys_col_q] = make_uint2(pdo_lo, pdo_hi);

            if (col_lane == 0) {
                qsc_base[r_sb] = (tok_q_max  > 1e-35f) ? (tok_q_max  * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
                dsc_base[r_sb] = (tok_do_max > 1e-35f) ? (tok_do_max * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
                float lv = active_grad_row ? __ldg(&lse_head[orig_s]) : 1e30f;
                bool has_keys = (lv > -1e25f);
                lse_base[r_sb] = has_keys ? (lv - q_dot_mu * sm_scale) : 1e30f;
                del_base[r_sb] = (active_grad_row && has_keys) ? __ldg(&delta_head[orig_s]) : 0.0f;
            }
            my_q_max  = fmaxf(my_q_max,  tok_q_max);
            my_do_max = fmaxf(my_do_max, tok_do_max);
        }

        if (col_lane == 0) {
            smem_sub_max[0][hw] = my_q_max;
            smem_sub_max[1][hw] = my_do_max;
        }
        __syncthreads();

        float sub_q_max  = 0.0f;
        float sub_do_max = 0.0f;
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            sub_q_max  = fmaxf(sub_q_max,  smem_sub_max[0][h]);
            sub_do_max = fmaxf(sub_do_max, smem_sub_max[1][h]);
        }
        if (tid == 0) {
            Q_sub_sc[sb_idx * 2 + sub]  = (sub_q_max  > 1e-35f) ? (sub_q_max  * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
            dO_sub_sc[sb_idx * 2 + sub] = (sub_do_max > 1e-35f) ? (sub_do_max * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
        }

        const float inv_sub_q = (sub_q_max > 1e-35f) ? (FP8_BWD_MAX_SCALE / sub_q_max) : 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r_sub = (it << 4) + hw;
            int k_pv  = seq_row_to_pv_col(r_sub);
            uint32_t p_lo = pack_f32x4_to_e4m3x4(
                q_sub_reg[it][0] * inv_sub_q, q_sub_reg[it][1] * inv_sub_q,
                q_sub_reg[it][2] * inv_sub_q, q_sub_reg[it][3] * inv_sub_q
            );
            uint32_t p_hi = pack_f32x4_to_e4m3x4(
                q_sub_reg[it][4] * inv_sub_q, q_sub_reg[it][5] * inv_sub_q,
                q_sub_reg[it][6] * inv_sub_q, q_sub_reg[it][7] * inv_sub_q
            );
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                u_smem.xt[d_base + i][k_pv]     = static_cast<uint8_t>((p_lo >> (i * 8)) & 0xFFu);
                u_smem.xt[d_base + 4 + i][k_pv] = static_cast<uint8_t>((p_hi >> (i * 8)) & 0xFFu);
            }
        }
        __syncthreads();

        uint8_t* qt_out = Q_fp8_T + (sb_idx * 2 + sub) * (D * 64);
        for (int idx16 = tid; idx16 < 4 * D; idx16 += Q_THREADS) {
            int d_row   = idx16 >> 2;
            int tc_log  = idx16 & 3;
            int tc_phys = swizzle_64B_col16(d_row, tc_log);
            reinterpret_cast<uint4*>(qt_out + d_row * 64)[tc_phys] =
                *reinterpret_cast<const uint4*>(&u_smem.xt[d_row][tc_log * 16]);
        }
        __syncthreads();

        const float inv_sub_do = (sub_do_max > 1e-35f) ? (FP8_BWD_MAX_SCALE / sub_do_max) : 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r_sub = (it << 4) + hw;
            int k_pv  = seq_row_to_pv_col(r_sub);
            uint32_t p_lo = pack_f32x4_to_e4m3x4(
                do_sub_reg[it][0] * inv_sub_do, do_sub_reg[it][1] * inv_sub_do,
                do_sub_reg[it][2] * inv_sub_do, do_sub_reg[it][3] * inv_sub_do
            );
            uint32_t p_hi = pack_f32x4_to_e4m3x4(
                do_sub_reg[it][4] * inv_sub_do, do_sub_reg[it][5] * inv_sub_do,
                do_sub_reg[it][6] * inv_sub_do, do_sub_reg[it][7] * inv_sub_do
            );
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                u_smem.xt[d_base + i][k_pv]     = static_cast<uint8_t>((p_lo >> (i * 8)) & 0xFFu);
                u_smem.xt[d_base + 4 + i][k_pv] = static_cast<uint8_t>((p_hi >> (i * 8)) & 0xFFu);
            }
        }
        __syncthreads();

        uint8_t* dot_out = dO_fp8_T + (sb_idx * 2 + sub) * (D * 64);
        for (int idx16 = tid; idx16 < 4 * D; idx16 += Q_THREADS) {
            int d_row   = idx16 >> 2;
            int tc_log  = idx16 & 3;
            int tc_phys = swizzle_64B_col16(d_row, tc_log);
            reinterpret_cast<uint4*>(dot_out + d_row * 64)[tc_phys] =
                *reinterpret_cast<const uint4*>(&u_smem.xt[d_row][tc_log * 16]);
        }
        __syncthreads();
    }

    if (!emit_centroids) return;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u_smem.bar.qsum[hw][d_base + i] = q_sum[i];
    }
    if (lane == 0) {
        u_smem.bar.wvalid[warp_id] = warp_valid;
    }
    __syncthreads();

    if (tid < D) {
        int tot_v = 0;
        #pragma unroll
        for (int w = 0; w < NUM_Q_WARPS; ++w) tot_v += u_smem.bar.wvalid[w];
        float sum_d = 0.0f;
        #pragma unroll
        for (int h = 0; h < 16; ++h) sum_d += u_smem.bar.qsum[h][tid];
        float scale_bar = (tot_v > 0) ? (sqrtf(sm_scale) / static_cast<float>(tot_v)) : 0.0f;
        Q_bar[sb_idx * D + tid] = __float2half_rn(sum_d * scale_bar);
    }
}

template <typename data_t, int D = 128>
__global__ void gather_bwd_kv_bricks_fp8_nhd_kernel(
    const data_t* __restrict__ K_nhd,           // [B, seq_len, H_kv_stride, D]
    const data_t* __restrict__ V_nhd,           // [B, seq_len, H_kv_stride, D]
    const float* __restrict__ cos_sin_k,        // optional [B_r, S_r, H_kr, D]
    const int32_t* __restrict__ brick_to_seq,   // [num_kv_bricks * 64] (or nullptr in DENSE_MODE)
    const int32_t* __restrict__ brick_valid,    // [num_kv_bricks] (or nullptr in DENSE_MODE)
    const float* __restrict__ mu_K,             // optional [B, H_kv_stats_stride, D]
    uint8_t* __restrict__ K_fp8_wht,            // [B * H_kv, num_kv_bricks, 64, D]
    uint8_t* __restrict__ K_fp8_T,              // [B * H_kv, num_kv_bricks, D, 64]
    uint8_t* __restrict__ V_fp8_wht,            // [B * H_kv, num_kv_bricks, 64, D]
    float* __restrict__ K_wht_sc,               // [B * H_kv, num_kv_bricks, 64]
    float* __restrict__ V_wht_sc,               // [B * H_kv, num_kv_bricks, 64]
    float* __restrict__ K_brk_sc,               // [B * H_kv, num_kv_bricks]
    __half* __restrict__ K_bar,                 // optional [B * H_kv, num_kv_bricks, D]
    data_t* __restrict__ K_mp_t,                // optional [B * H_kv, mp_stride_bricks * 4, D]
    data_t* __restrict__ V_mp_t,                // optional [B * H_kv, mp_stride_bricks * 4, D]
    float* __restrict__ mp_log2w,               // optional [B * H_kv, mp_stride_bricks * 4]
    float sm_scale,
    int64_t seq_len,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_kv_bricks,
    int64_t mp_stride_bricks,
    bool emit_centroids,
    bool emit_multipoles,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start)
{
    constexpr int KV_THREADS = 2 * D;  // 256 (D=128) | 128 (D=64)
    constexpr int VEC_LANES  = D / 8;  // 16 (D=128)  | 8 (D=64)

    const int64_t n_brk = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx = b_hkv / h_kv_count;
    const int64_t h_kv  = b_hkv % h_kv_count;

    const int tid      = threadIdx.x;
    const int hw       = tid / VEC_LANES;
    const int col_lane = tid & (VEC_LANES - 1);
    const int d_base   = col_lane * 8;

    float mu_raw_reg[8];
    if (mu_K != nullptr) {
        const int64_t stat_base = (b_idx * h_kv_stats_stride + h_kv) * D + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_raw_reg[i] = __ldg(&mu_K[stat_base + i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_raw_reg[i] = 0.0f;
    }

    const int32_t* brk_lut = (brick_to_seq != nullptr) ? (brick_to_seq + n_brk * BLOCK_N) : nullptr;
    const int valid_n = (brick_valid != nullptr)
        ? __ldg(&brick_valid[n_brk])
        : static_cast<int>(max(int64_t(0), min(int64_t(BLOCK_N), seq_len - n_brk * BLOCK_N)));

    const int64_t brk_idx  = b_hkv * num_kv_bricks + n_brk;
    uint8_t* kw_out_base   = K_fp8_wht + brk_idx * (BLOCK_N * D);
    uint8_t* vw_out_base   = V_fp8_wht + brk_idx * (BLOCK_N * D);
    float*   ksc_out_base  = K_wht_sc  + brk_idx * BLOCK_N;
    float*   vsc_out_base  = V_wht_sc  + brk_idx * BLOCK_N;

    float k_raw_reg[4][8];
    float v_raw_reg[4][8];
    float k_wht_reg[4][8];
    float my_k_max = 0.0f;

    union KvFp8Smem {
        __align__(16) uint8_t kt[D][80];
        struct {
            float kwht[16][D];
            float kraw[16][D];
            float vraw[16][D];
        } mp;
    };
    __shared__ KvFp8Smem u_smem;
    __shared__ float smem_kmax[16];

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r = (it << 4) + hw;
        int32_t orig_s = (brk_lut != nullptr)
            ? __ldg(&brk_lut[r])
            : static_cast<int32_t>(n_brk * BLOCK_N + r);
        bool valid_tok = (orig_s >= 0 && orig_s < seq_len);

        float v_wht_cur[8];
        if (valid_tok) {
            int64_t kv_off = ((b_idx * seq_len + orig_s) * h_kv_stride + h_kv) * D;
            Pack8<data_t> kp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(K_nhd + kv_off)[col_lane]);
            Pack8<data_t> vp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(V_nhd + kv_off)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_raw_reg[it][i] = to_f32<data_t>(kp.v[i]);
                v_raw_reg[it][i] = to_f32<data_t>(vp.v[i]);
                v_wht_cur[i]     = v_raw_reg[it][i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_raw_reg[it][i] = 0.0f;
                v_raw_reg[it][i] = 0.0f;
                v_wht_cur[i]     = 0.0f;
            }
        }

        if (rope_mode != ROPE_NONE && cos_sin_k != nullptr) {
            const float* cs_row = valid_tok
                ? resolve_rope_cs_row<D>(cos_sin_k, b_idx, orig_s, h_kv, seq_len,
                                         b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start)
                : nullptr;
            apply_rope_lane_inplace<D>(k_raw_reg[it], cs_row, col_lane, rope_mode);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            k_raw_reg[it][i] = valid_tok ? (k_raw_reg[it][i] - mu_raw_reg[i]) : 0.0f;
            k_wht_reg[it][i] = k_raw_reg[it][i];
        }

        apply_wht_lane_inplace<D>(k_wht_reg[it], col_lane);
        apply_wht_lane_inplace<D>(v_wht_cur,     col_lane);

        float tok_k_max = 0.0f;
        float tok_v_max = 0.0f;
        if (valid_tok) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tok_k_max = fmaxf(tok_k_max, fabsf(k_wht_reg[it][i]));
                tok_v_max = fmaxf(tok_v_max, fabsf(v_wht_cur[i]));
            }
        }
        #pragma unroll
        for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
            tok_k_max = fmaxf(tok_k_max, __shfl_xor_sync(0xffffffffu, tok_k_max, mask));
            tok_v_max = fmaxf(tok_v_max, __shfl_xor_sync(0xffffffffu, tok_v_max, mask));
        }

        float inv_k_sc = (tok_k_max > 1e-35f) ? (FP8_BWD_MAX_SCALE / tok_k_max) : 0.0f;
        float inv_v_sc = (tok_v_max > 1e-35f) ? (FP8_BWD_MAX_SCALE / tok_v_max) : 0.0f;

        uint32_t pk_lo = pack_f32x4_to_e4m3x4(
            k_wht_reg[it][0] * inv_k_sc, k_wht_reg[it][1] * inv_k_sc,
            k_wht_reg[it][2] * inv_k_sc, k_wht_reg[it][3] * inv_k_sc
        );
        uint32_t pk_hi = pack_f32x4_to_e4m3x4(
            k_wht_reg[it][4] * inv_k_sc, k_wht_reg[it][5] * inv_k_sc,
            k_wht_reg[it][6] * inv_k_sc, k_wht_reg[it][7] * inv_k_sc
        );
        uint32_t pv_lo = pack_f32x4_to_e4m3x4(
            v_wht_cur[0] * inv_v_sc, v_wht_cur[1] * inv_v_sc,
            v_wht_cur[2] * inv_v_sc, v_wht_cur[3] * inv_v_sc
        );
        uint32_t pv_hi = pack_f32x4_to_e4m3x4(
            v_wht_cur[4] * inv_v_sc, v_wht_cur[5] * inv_v_sc,
            v_wht_cur[6] * inv_v_sc, v_wht_cur[7] * inv_v_sc
        );

        int phys_col_kv = (swizzle_k_col16<D>(r, col_lane >> 1) << 1) | (col_lane & 1);
        reinterpret_cast<uint2*>(kw_out_base + r * D)[phys_col_kv] = make_uint2(pk_lo, pk_hi);
        reinterpret_cast<uint2*>(vw_out_base + r * D)[phys_col_kv] = make_uint2(pv_lo, pv_hi);

        if (col_lane == 0) {
            ksc_out_base[r] = (tok_k_max > 1e-35f) ? (tok_k_max * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
            vsc_out_base[r] = (tok_v_max > 1e-35f) ? (tok_v_max * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
        }
        my_k_max = fmaxf(my_k_max, tok_k_max);
    }

    if (col_lane == 0) {
        smem_kmax[hw] = my_k_max;
    }
    __syncthreads();

    float brk_k_max = 0.0f;
    #pragma unroll
    for (int h = 0; h < 16; ++h) brk_k_max = fmaxf(brk_k_max, smem_kmax[h]);
    if (tid == 0) {
        K_brk_sc[brk_idx] = (brk_k_max > 1e-35f) ? (brk_k_max * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
    }

    const float inv_brk_k = (brk_k_max > 1e-35f) ? (FP8_BWD_MAX_SCALE / brk_k_max) : 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r    = (it << 4) + hw;
        int k_pv = seq_row_to_pv_col(r);
        uint32_t p_lo = pack_f32x4_to_e4m3x4(
            k_wht_reg[it][0] * inv_brk_k, k_wht_reg[it][1] * inv_brk_k,
            k_wht_reg[it][2] * inv_brk_k, k_wht_reg[it][3] * inv_brk_k
        );
        uint32_t p_hi = pack_f32x4_to_e4m3x4(
            k_wht_reg[it][4] * inv_brk_k, k_wht_reg[it][5] * inv_brk_k,
            k_wht_reg[it][6] * inv_brk_k, k_wht_reg[it][7] * inv_brk_k
        );
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            u_smem.kt[d_base + i][k_pv]     = static_cast<uint8_t>((p_lo >> (i * 8)) & 0xFFu);
            u_smem.kt[d_base + 4 + i][k_pv] = static_cast<uint8_t>((p_hi >> (i * 8)) & 0xFFu);
        }
    }
    __syncthreads();

    uint8_t* kt_out_base = K_fp8_T + brk_idx * (D * BLOCK_N);
    for (int idx16 = tid; idx16 < 4 * D; idx16 += KV_THREADS) {
        int d_row   = idx16 >> 2;
        int tc_log  = idx16 & 3;
        int tc_phys = swizzle_64B_col16(d_row, tc_log);
        reinterpret_cast<uint4*>(kt_out_base + d_row * BLOCK_N)[tc_phys] =
            *reinterpret_cast<const uint4*>(&u_smem.kt[d_row][tc_log * 16]);
    }

    if (!emit_centroids) return;

    float k_wht_tot = 0.0f;
    const int64_t pole_base = (b_hkv * mp_stride_bricks + n_brk) * 4;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u_smem.mp.kwht[hw][d_base + i] = k_wht_reg[p][i];
            if (emit_multipoles) {
                u_smem.mp.kraw[hw][d_base + i] = k_raw_reg[p][i];
                u_smem.mp.vraw[hw][d_base + i] = v_raw_reg[p][i];
            }
        }
        __syncthreads();

        int sub_n = min(16, max(0, valid_n - p * 16));
        if (tid < D) {
            float kw_s = 0.0f;
            if (sub_n > 0) {
                #pragma unroll
                for (int h = 0; h < 16; ++h) kw_s += u_smem.mp.kwht[h][tid];
                k_wht_tot += kw_s;
            }
            if (emit_multipoles) {
                float kr_s = 0.0f;
                float vr_s = 0.0f;
                if (sub_n > 0) {
                    #pragma unroll
                    for (int h = 0; h < 16; ++h) {
                        kr_s += u_smem.mp.kraw[h][tid];
                        vr_s += u_smem.mp.vraw[h][tid];
                    }
                }
                float inv_sub = (sub_n > 0) ? (1.0f / static_cast<float>(sub_n)) : 0.0f;
                K_mp_t[(pole_base + p) * D + tid] = from_f32<data_t>(kr_s * inv_sub);
                V_mp_t[(pole_base + p) * D + tid] = from_f32<data_t>(vr_s * inv_sub);
                if (tid == 0) {
                    mp_log2w[pole_base + p] = (sub_n > 0) ? log2f(static_cast<float>(sub_n)) : -1e30f;
                }
            }
        }
    }

    if (tid < D) {
        float centered_wht = (valid_n > 0) ? (k_wht_tot / static_cast<float>(valid_n)) : 0.0f;
        K_bar[brk_idx * D + tid] = __float2half_rn(centered_wht * sqrtf(sm_scale));
    }
}

} // namespace ray_attn
