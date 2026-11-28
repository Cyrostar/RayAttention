#pragma once

// Header-isolation rule: no PyTorch/ATen headers in .cu / .cuh files.
#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"

namespace ray_attn {

// ============================================================================
// 1. Fused Backward Pre-Pass Kernel (`D = 64` or `128`)
//   Computes in a single vectorized HBM pass:
//     1. `Delta_{b, h_q, s} = sum_{d=0}^{D-1} dO_{raw, d} * O_{raw, d} == sum_{d=0}^{D-1} dO_d * O_{out, d}`
//        into `[B, H_q, s_delta]` (`FP32`, exact analytical gate cancellation -> zero 0/0 singularities!)
//     2. Optional un-gated / joint-packed `dO_raw` into `[B, s_pri + s_aux, H_q, D]` (`data_t`):
//          - `gate_mode == 0`: `dO` (or skipped zero-copy when `do_raw_nhd == nullptr`)
//          - `gate_mode == 1`: `2 * sigmoid(g) * dO` (LTX per-head gate on primary stream)
//          - `gate_mode == 2`: `sigmoid(g_d) * dO_d` (Krea / Qwen per-element gate on primary stream)
//     3. Optional exact `dGate` (`FP32` or `data_t`, matching `gate_logits` dtype & shape):
//          - `gate_mode == 1`: `dGate = Delta * sigmoid(-g)` (`[B, s_pri, H_q]`)
//          - `gate_mode == 2`: `dGate_d = (dO_d * O_{out, d}) * sigmoid(-g_d)` (`[B, s_pri, H_q, D]`)
// ============================================================================

template <typename data_t, int D>
__global__ __launch_bounds__(256) void ray_attn_bwd_prepass_kernel(
    const data_t* __restrict__ dO_pri,     // [B, s_pri, H_q, D] (supports custom B/S strides)
    int64_t do_pri_b_stride,
    int64_t do_pri_s_stride,
    const data_t* __restrict__ O_pri,      // [B, s_pri, H_q, D] (supports custom B/S strides)
    int64_t o_pri_b_stride,
    int64_t o_pri_s_stride,
    const data_t* __restrict__ dO_aux,     // optional MMDiT txt [B, s_aux, H_q, D] (or nullptr)
    int64_t do_aux_b_stride,
    int64_t do_aux_s_stride,
    const data_t* __restrict__ O_aux,      // optional MMDiT txt [B, s_aux, H_q, D] (or nullptr)
    int64_t o_aux_b_stride,
    int64_t o_aux_s_stride,
    const data_t* __restrict__ gate_bsh,   // optional contiguous [B, s_pri, H_q] or [B, s_pri, H_q, D]
    float* __restrict__ delta_bhs,         // [B, H_q, s_delta] (FP32)
    data_t* __restrict__ do_raw_nhd,       // optional contiguous [B, s_pri + s_aux, H_q, D]
    void* __restrict__ dgate_out,          // optional contiguous [B, s_pri, H_q(, D)] (FP32 or data_t)
    bool dgate_fp32,
    int gate_mode,
    int64_t s_pri,
    int64_t s_aux,
    int64_t s_delta,
    int64_t h_q_count)
{
    static_assert(D == 64 || D == 128, "Ray Attention backward prepass supports D=64 or D=128");
    constexpr int VEC_LANES    = D / 8;             // 16 (D=128) | 8 (D=64)
    constexpr int ROWS_PER_CTA = 256 / VEC_LANES;   // 16 (D=128) | 32 (D=64)

    const int tid          = threadIdx.x;
    const int row_in_cta   = tid / VEC_LANES;
    const int col_lane     = tid & (VEC_LANES - 1);
    const int64_t b_idx    = static_cast<int64_t>(blockIdx.y);
    const int64_t s_tot    = s_pri + s_aux;
    const int64_t total_sh = s_tot * h_q_count;
    const int64_t row_lin  = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA + row_in_cta;
    const bool valid_row   = (row_lin < total_sh);

    const int64_t s   = valid_row ? (row_lin / h_q_count) : 0;
    const int64_t h_q = valid_row ? (row_lin % h_q_count) : 0;
    const bool is_pri = (s < s_pri);

    float dof[8];
    float of[8];

    if (valid_row) {
        if (is_pri) {
            const data_t* do_ptr = dO_pri + b_idx * do_pri_b_stride + s * do_pri_s_stride + h_q * D;
            const data_t* o_ptr  = O_pri  + b_idx * o_pri_b_stride  + s * o_pri_s_stride  + h_q * D;
            Pack8<data_t> dop = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(do_ptr)[col_lane]);
            Pack8<data_t> op  = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(o_ptr)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dof[i] = to_f32<data_t>(dop.v[i]);
                of[i]  = to_f32<data_t>(op.v[i]);
            }
        } else if (dO_aux != nullptr && O_aux != nullptr) {
            const int64_t s_t = s - s_pri;
            const data_t* do_ptr = dO_aux + b_idx * do_aux_b_stride + s_t * do_aux_s_stride + h_q * D;
            const data_t* o_ptr  = O_aux  + b_idx * o_aux_b_stride  + s_t * o_aux_s_stride  + h_q * D;
            Pack8<data_t> dop = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(do_ptr)[col_lane]);
            Pack8<data_t> op  = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(o_ptr)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dof[i] = to_f32<data_t>(dop.v[i]);
                of[i]  = to_f32<data_t>(op.v[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dof[i] = 0.0f;
                of[i]  = 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dof[i] = 0.0f;
            of[i]  = 0.0f;
        }
    }

    float dot_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dot_part += dof[i] * of[i];
    }

    // Unconditional power-of-2 sub-warp reduction (safe when total_sh % ROWS_PER_CTA != 0)
    #pragma unroll
    for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
        dot_part += __shfl_xor_sync(0xffffffffu, dot_part, mask);
    }

    if (!valid_row) return;

    if (delta_bhs != nullptr && col_lane == 0 && s < s_delta) {
        delta_bhs[(b_idx * h_q_count + h_q) * s_delta + s] = dot_part;
    }

    if (gate_mode == 1 && gate_bsh != nullptr && is_pri) {
        const int64_t g_idx = (b_idx * s_pri + s) * h_q_count + h_q;
        const float g = to_f32<data_t>(__ldg(&gate_bsh[g_idx]));
        if (dgate_out != nullptr && col_lane == 0) {
            // Exact 1 - sigmoid(g) == sigmoid(-g): avoids 1.0f - 1.0f cancellation for large +g!
            const float one_minus_sig = 1.0f / (1.0f + fast_exp2f(g * LOG2E_F32));
            const float dg = dot_part * one_minus_sig;
            if (dgate_fp32) {
                static_cast<float*>(dgate_out)[g_idx] = dg;
            } else {
                static_cast<data_t*>(dgate_out)[g_idx] = from_f32<data_t>(dg);
            }
        }
        const float m_gate = fast_2sigmoidf(g);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dof[i] *= m_gate;
        }
    } else if (gate_mode == 2 && gate_bsh != nullptr && is_pri) {
        const int64_t g_base = ((b_idx * s_pri + s) * h_q_count + h_q) * D;
        Pack8<data_t> gp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(gate_bsh + g_base)[col_lane]);
        float dg_vec[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = to_f32<data_t>(gp.v[i]);
            const float sig = fast_sigmoidf(g);
            const float one_minus_sig = 1.0f / (1.0f + fast_exp2f(g * LOG2E_F32));
            dg_vec[i] = (dof[i] * of[i]) * one_minus_sig;
            dof[i] *= sig;
        }
        if (dgate_out != nullptr) {
            if (dgate_fp32) {
                float4* dg_f4 = reinterpret_cast<float4*>(static_cast<float*>(dgate_out) + g_base + col_lane * 8);
                dg_f4[0] = make_float4(dg_vec[0], dg_vec[1], dg_vec[2], dg_vec[3]);
                dg_f4[1] = make_float4(dg_vec[4], dg_vec[5], dg_vec[6], dg_vec[7]);
            } else {
                Pack8<data_t> dgp;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dgp.v[i] = from_f32<data_t>(dg_vec[i]);
                reinterpret_cast<Pack8<data_t>*>(static_cast<data_t*>(dgate_out) + g_base)[col_lane] = dgp;
            }
        }
    }

    if (do_raw_nhd != nullptr) {
        Pack8<data_t> out_p;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_p.v[i] = from_f32<data_t>(dof[i]);
        }
        data_t* dst = do_raw_nhd + ((b_idx * s_tot + s) * h_q_count + h_q) * D;
        reinterpret_cast<Pack8<data_t>*>(dst)[col_lane] = out_p;
    }
}

// ============================================================================
// 2. BF16/FP16 Backward Brick Gather, Tier-1/Tier-2 Multipole Moments,
//    Deterministic Transposed-CSR Edge Builder, & Fused RMSNorm+InvRoPE Backward
// ============================================================================

template <typename data_t, int D = 128>
__global__ void gather_bwd_q_do_superbricks_nhd_kernel(
    const data_t* __restrict__ Q_nhd,           // [B, seq_len, H_q_stride, D]
    const data_t* __restrict__ dO_raw_nhd,      // [B, seq_len, H_q_stride, D]
    const float* __restrict__ cos_sin_q,        // optional [B_r, S_r, H_qr, D]
    const float* __restrict__ lse_bhs,          // [B, H_q_stride, lse_seq_len]
    const float* __restrict__ delta_bhs,        // [B, H_q_stride, lse_seq_len]
    const int32_t* __restrict__ brick_to_seq,   // [num_kv_bricks * 64] (or nullptr in DENSE_MODE)
    data_t* __restrict__ Q_sb,                  // [B * H_q, m_sb_win_count, 128, D]
    data_t* __restrict__ dO_sb,                 // [B * H_q, m_sb_win_count, 128, D]
    float* __restrict__ lse_sb,                 // [B * H_q, m_sb_win_count, 128]
    float* __restrict__ delta_sb,               // [B * H_q, m_sb_win_count, 128]
    __half* __restrict__ Q_bar,                 // optional [B * H_q, m_sb_win_count, D] (for exact router replay)
    float sm_scale,
    int64_t seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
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
    constexpr int VEC_LANES      = D / 8;                   // 16 (D=128) | 8 (D=64)
    constexpr int ROWS_PER_ITER  = 32 / VEC_LANES;          // 2 (D=128)  | 4 (D=64)
    constexpr int ITERS          = WARP_M / ROWS_PER_ITER;  // 16 (D=128) | 8 (D=64)
    constexpr int TOTAL_SUBWARPS = CTA_THREADS / VEC_LANES; // 8 (D=128)  | 16 (D=64)

    const int64_t m_local  = static_cast<int64_t>(blockIdx.x);
    const int64_t m_global = m_sb_start + m_local;
    const int64_t b_hq     = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx    = b_hq / h_q_count;
    const int64_t h_q      = b_hq % h_q_count;

    const int tid      = threadIdx.x; // 0..127
    const int warp_id  = tid >> 5;    // 0..3
    const int lane     = tid & 31;
    const int sub_warp = lane / VEC_LANES;
    const int col_lane = lane & (VEC_LANES - 1);

    const int32_t* sb_lut = (brick_to_seq != nullptr)
        ? (brick_to_seq + m_global * BLOCK_M + warp_id * WARP_M)
        : nullptr;

    const int64_t sb_row_base = (b_hq * m_sb_win_count + m_local) * BLOCK_M + warp_id * WARP_M;
    data_t* q_out_base   = Q_sb     + sb_row_base * D;
    data_t* do_out_base  = dO_sb    + sb_row_base * D;
    float*  lse_out_w    = lse_sb   + sb_row_base;
    float*  delta_out_w  = delta_sb + sb_row_base;

    const float* lse_head   = lse_bhs   + (b_idx * h_q_stride + h_q) * lse_seq_len;
    const float* delta_head = delta_bhs + (b_idx * h_q_stride + h_q) * lse_seq_len;

    float q_sum[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_sum[i] = 0.0f;
    int warp_valid = 0;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int r_in_warp = it * ROWS_PER_ITER + sub_warp;
        int32_t orig_s = (sb_lut != nullptr)
            ? __ldg(&sb_lut[r_in_warp])
            : static_cast<int32_t>(m_global * BLOCK_M + warp_id * WARP_M + r_in_warp);
        bool valid_tok = (orig_s >= 0 && orig_s < seq_len);
        bool active_grad_row = (valid_tok && orig_s < lse_seq_len);

        float q_cur[8];
        Pack8<data_t> do_pack;
        if (valid_tok) {
            int64_t off = ((b_idx * seq_len + orig_s) * h_q_stride + h_q) * D;
            Pack8<data_t> qp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(Q_nhd + off)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_cur[i] = to_f32<data_t>(qp.v[i]);
            if (active_grad_row) {
                do_pack = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(dO_raw_nhd + off)[col_lane]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) do_pack.v[i] = from_f32<data_t>(0.0f);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_cur[i] = 0.0f;
                do_pack.v[i] = from_f32<data_t>(0.0f);
            }
        }

        if (rope_mode != ROPE_NONE && cos_sin_q != nullptr) {
            const float* cs_row = valid_tok
                ? resolve_rope_cs_row<D>(cos_sin_q, b_idx, orig_s, h_q, seq_len,
                                         b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start)
                : nullptr;
            apply_rope_lane_inplace<D>(q_cur, cs_row, col_lane, rope_mode);
        }

        Pack8<data_t> q_pack;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_pack.v[i] = active_grad_row ? from_f32<data_t>(q_cur[i]) : from_f32<data_t>(0.0f);
        }
        reinterpret_cast<Pack8<data_t>*>(q_out_base  + r_in_warp * D)[col_lane] = q_pack;
        reinterpret_cast<Pack8<data_t>*>(do_out_base + r_in_warp * D)[col_lane] = do_pack;

        if (col_lane == 0) {
            // Setting lse = +1e30f on invalid/inactive/all-masked rows forces exp(s - lse) == 0.0f & dS == 0.0f!
            float lv = active_grad_row ? __ldg(&lse_head[orig_s]) : 1e30f;
            bool has_keys = (lv > -1e25f);
            lse_out_w[r_in_warp]   = has_keys ? lv : 1e30f;
            delta_out_w[r_in_warp] = (active_grad_row && has_keys) ? __ldg(&delta_head[orig_s]) : 0.0f;
        }

        if (emit_centroids) {
            apply_wht_lane_inplace<D>(q_cur, col_lane);
            if (valid_tok) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_sum[i] += q_cur[i];
            }
            warp_valid += __popc(__ballot_sync(0xffffffffu, valid_tok && (col_lane == 0)));
        }
    }

    if (!emit_centroids) return;

    __shared__ float smem_qsum[TOTAL_SUBWARPS][D];
    __shared__ int smem_wvalid[NUM_WARPS];

    int sw_global = tid / VEC_LANES;
    int d_base = col_lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_qsum[sw_global][d_base + i] = q_sum[i];
    }
    if (lane == 0) {
        smem_wvalid[warp_id] = warp_valid;
    }
    __syncthreads();

    if (tid < D) {
        int tot_v = smem_wvalid[0] + smem_wvalid[1] + smem_wvalid[2] + smem_wvalid[3];
        float sum_d = 0.0f;
        #pragma unroll
        for (int h = 0; h < TOTAL_SUBWARPS; ++h) {
            sum_d += smem_qsum[h][tid];
        }
        float scale_bar = (tot_v > 0) ? (sqrtf(sm_scale) / static_cast<float>(tot_v)) : 0.0f;
        Q_bar[(b_hq * m_sb_win_count + m_local) * D + tid] = __float2half_rn(sum_d * scale_bar);
    }
}

template <typename data_t, int D = 128>
__global__ void gather_bwd_kv_bricks_nhd_kernel(
    const data_t* __restrict__ K_nhd,           // [B, seq_len, H_kv_stride, D]
    const data_t* __restrict__ V_nhd,           // [B, seq_len, H_kv_stride, D]
    const float* __restrict__ cos_sin_k,        // optional [B_r, S_r, H_kr, D]
    const int32_t* __restrict__ brick_to_seq,   // [num_kv_bricks * 64] (or nullptr in DENSE_MODE)
    const int32_t* __restrict__ brick_valid,    // [num_kv_bricks] (or nullptr in DENSE_MODE)
    const float* __restrict__ mu_K,             // optional [B, H_kv_stats_stride, D] (for exact router K_bar)
    data_t* __restrict__ K_brk,                 // [B * H_kv, num_kv_bricks, 64, D]
    data_t* __restrict__ V_brk,                 // [B * H_kv, num_kv_bricks, 64, D]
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
    constexpr int VEC_LANES  = D / 8;       // 16 (D=128)  | 8 (D=64)

    const int64_t n_brk = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx = b_hkv / h_kv_count;
    const int64_t h_kv  = b_hkv % h_kv_count;

    const int tid      = threadIdx.x;       // 0..KV_THREADS-1
    const int hw       = tid / VEC_LANES;   // 0..15
    const int col_lane = tid & (VEC_LANES - 1);
    const int d_base   = col_lane * 8;

    float mu_reg[8];
    if (emit_centroids && mu_K != nullptr) {
        const int64_t stat_base = (b_idx * h_kv_stats_stride + h_kv) * D + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_reg[i] = __ldg(&mu_K[stat_base + i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_reg[i] = 0.0f;
    }

    const int32_t* brk_lut = (brick_to_seq != nullptr) ? (brick_to_seq + n_brk * BLOCK_N) : nullptr;
    const int valid_n = (brick_valid != nullptr)
        ? __ldg(&brick_valid[n_brk])
        : static_cast<int>(max(int64_t(0), min(int64_t(BLOCK_N), seq_len - n_brk * BLOCK_N)));

    data_t* k_out_base = K_brk + (b_hkv * num_kv_bricks + n_brk) * (BLOCK_N * D);
    data_t* v_out_base = V_brk + (b_hkv * num_kv_bricks + n_brk) * (BLOCK_N * D);

    float k_raw_reg[4][8];
    float k_wht_reg[4][8];
    float v_raw_reg[4][8];

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r = (it << 4) + hw; // 0..63
        int32_t orig_s = (brk_lut != nullptr)
            ? __ldg(&brk_lut[r])
            : static_cast<int32_t>(n_brk * BLOCK_N + r);
        bool valid_tok = (orig_s >= 0 && orig_s < seq_len);

        Pack8<data_t> vp_zero;
        #pragma unroll
        for (int i = 0; i < 8; ++i) vp_zero.v[i] = from_f32<data_t>(0.0f);

        if (valid_tok) {
            int64_t kv_off = ((b_idx * seq_len + orig_s) * h_kv_stride + h_kv) * D;
            Pack8<data_t> kp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(K_nhd + kv_off)[col_lane]);
            Pack8<data_t> vp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(V_nhd + kv_off)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_raw_reg[it][i] = to_f32<data_t>(kp.v[i]);
                v_raw_reg[it][i] = to_f32<data_t>(vp.v[i]);
            }
            reinterpret_cast<Pack8<data_t>*>(v_out_base + r * D)[col_lane] = vp;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_raw_reg[it][i] = 0.0f;
                v_raw_reg[it][i] = 0.0f;
            }
            reinterpret_cast<Pack8<data_t>*>(v_out_base + r * D)[col_lane] = vp_zero;
        }

        if (rope_mode != ROPE_NONE && cos_sin_k != nullptr) {
            const float* cs_row = valid_tok
                ? resolve_rope_cs_row<D>(cos_sin_k, b_idx, orig_s, h_kv, seq_len,
                                         b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start)
                : nullptr;
            apply_rope_lane_inplace<D>(k_raw_reg[it], cs_row, col_lane, rope_mode);
        }

        Pack8<data_t> kp_out;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            kp_out.v[i] = valid_tok ? from_f32<data_t>(k_raw_reg[it][i]) : from_f32<data_t>(0.0f);
            // Round k_raw_reg to data_t so multipole centroids match fine-brick data_t precision!
            k_raw_reg[it][i] = valid_tok ? to_f32<data_t>(kp_out.v[i]) : 0.0f;
            k_wht_reg[it][i] = valid_tok ? (k_raw_reg[it][i] - mu_reg[i]) : 0.0f;
        }
        reinterpret_cast<Pack8<data_t>*>(k_out_base + r * D)[col_lane] = kp_out;

        if (emit_centroids) {
            apply_wht_lane_inplace<D>(k_wht_reg[it], col_lane);
        }
    }

    if (!emit_centroids) return;

    __shared__ float smem_kwht[16][D];
    __shared__ float smem_kraw[16][D];
    __shared__ float smem_vraw[16][D];

    float k_wht_tot = 0.0f;
    const int64_t pole_base = (b_hkv * mp_stride_bricks + n_brk) * 4;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_kwht[hw][d_base + i] = k_wht_reg[p][i];
            if (emit_multipoles) {
                smem_kraw[hw][d_base + i] = k_raw_reg[p][i];
                smem_vraw[hw][d_base + i] = v_raw_reg[p][i];
            }
        }
        __syncthreads();

        int sub_n = min(16, max(0, valid_n - p * 16));
        if (tid < D) {
            float kw_s = 0.0f;
            if (sub_n > 0) {
                #pragma unroll
                for (int h = 0; h < 16; ++h) kw_s += smem_kwht[h][tid];
                k_wht_tot += kw_s;
            }
            if (emit_multipoles) {
                float kr_s = 0.0f;
                float vr_s = 0.0f;
                if (sub_n > 0) {
                    #pragma unroll
                    for (int h = 0; h < 16; ++h) {
                        kr_s += smem_kraw[h][tid];
                        vr_s += smem_vraw[h][tid];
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
        float inv_tot = (valid_n > 0) ? (1.0f / static_cast<float>(valid_n)) : 0.0f;
        K_bar[(b_hkv * num_kv_bricks + n_brk) * D + tid] =
            __float2half_rn(k_wht_tot * inv_tot * sqrtf(sm_scale));
    }
}

template <typename data_t, int D = 128>
__global__ void build_bwd_macro_multipoles_kernel(
    data_t* __restrict__ K_mp_t,          // [B * H_kv, mp_stride_bricks * 4, D]
    data_t* __restrict__ V_mp_t,          // [B * H_kv, mp_stride_bricks * 4, D]
    float* __restrict__ mp_log2w,         // [B * H_kv, mp_stride_bricks * 4]
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks)
{
    const int64_t g_id  = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv = static_cast<int64_t>(blockIdx.y);
    if (g_id >= num_macro_groups) return;

    const int tid = threadIdx.x; // 0..D-1
    const int64_t head_poles = mp_stride_bricks * 4;
    data_t* k_head = K_mp_t   + b_hkv * head_poles * D;
    data_t* v_head = V_mp_t   + b_hkv * head_poles * D;
    float*  w_head = mp_log2w + b_hkv * head_poles;

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int64_t brk_base = g_id * 16 + q * 4;
        float k_wsum = 0.0f;
        float v_wsum = 0.0f;
        float w_tot  = 0.0f;

        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            int64_t brk_idx = brk_base + (s >> 2);
            if (brk_idx < num_kv_bricks) {
                int64_t p_id = brk_idx * 4 + (s & 3);
                float l2w = __ldg(&w_head[p_id]);
                if (l2w > -1e20f) {
                    float w  = exp2f(l2w);
                    k_wsum += w * to_f32<data_t>(__ldg(&k_head[p_id * D + tid]));
                    v_wsum += w * to_f32<data_t>(__ldg(&v_head[p_id * D + tid]));
                    w_tot  += w;
                }
            }
        }

        float inv_w = (w_tot > 0.0f) ? (1.0f / w_tot) : 0.0f;
        int64_t out_pole = (num_kv_bricks + g_id) * 4 + q;
        k_head[out_pole * D + tid] = from_f32<data_t>(k_wsum * inv_w);
        v_head[out_pole * D + tid] = from_f32<data_t>(v_wsum * inv_w);
        if (tid == 0) {
            w_head[out_pole] = (w_tot > 0.0f) ? log2f(w_tot) : -1e30f;
        }
    }
}

template <int D = 128>
__global__ void pullback_bwd_macro_multipoles_kernel(
    float* __restrict__ dK_mp_f32,        // [B * H_kv, mp_stride_bricks * 4, D]
    float* __restrict__ dV_mp_f32,        // [B * H_kv, mp_stride_bricks * 4, D]
    const float* __restrict__ mp_log2w,   // [B * H_kv, mp_stride_bricks * 4]
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks)
{
    const int64_t g_id  = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv = static_cast<int64_t>(blockIdx.y);
    if (g_id >= num_macro_groups) return;

    const int tid = threadIdx.x; // 0..D-1
    const int64_t head_poles = mp_stride_bricks * 4;
    float*       dk_head = dK_mp_f32 + b_hkv * head_poles * D;
    float*       dv_head = dV_mp_f32 + b_hkv * head_poles * D;
    const float* w_head  = mp_log2w  + b_hkv * head_poles;

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int64_t macro_pole = (num_kv_bricks + g_id) * 4 + q;
        const float l2w_macro = __ldg(&w_head[macro_pole]);
        if (l2w_macro > -1e20f) {
            const float inv_w_macro = exp2f(-l2w_macro);
            const float dk_m = dk_head[macro_pole * D + tid];
            const float dv_m = dv_head[macro_pole * D + tid];
            if (dk_m != 0.0f || dv_m != 0.0f) {
                const int64_t brk_base = g_id * 16 + q * 4;
                #pragma unroll
                for (int s = 0; s < 16; ++s) {
                    int64_t brk_idx = brk_base + (s >> 2);
                    if (brk_idx < num_kv_bricks) {
                        int64_t p_id = brk_idx * 4 + (s & 3);
                        float l2w_sub = __ldg(&w_head[p_id]);
                        if (l2w_sub > -1e20f) {
                            float ratio = exp2f(l2w_sub) * inv_w_macro;
                            dk_head[p_id * D + tid] += ratio * dk_m;
                            dv_head[p_id * D + tid] += ratio * dv_m;
                        }
                    }
                }
            }
        }
    }
}

__global__ void csr_transpose_count_kernel(
    const int32_t* __restrict__ active_indices, // [B * H_q, num_q_sb, active_stride]
    const int4* __restrict__ brick_counts,      // [B * H_q, num_q_sb]
    int32_t* __restrict__ kv_csr_counts,        // [B * H_kv, num_kv_bricks]
    int32_t num_q_sb,
    int32_t num_kv_bricks,
    int32_t active_stride,
    int32_t h_q_count,
    int32_t h_kv_count)
{
    const int64_t m_sb  = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hq  = static_cast<int64_t>(blockIdx.y);
    if (m_sb >= num_q_sb) return;

    const int32_t gqa_ratio = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;
    const int64_t b_idx     = b_hq / h_q_count;
    const int64_t h_q       = b_hq % h_q_count;
    const int64_t b_hkv     = b_idx * h_kv_count + (h_q / gqa_ratio);

    const int64_t row_idx = b_hq * num_q_sb + m_sb;
    const int32_t num_act = __ldg(&brick_counts[row_idx]).x;
    const int32_t* act_row = active_indices + row_idx * active_stride;
    int32_t* cnt_head      = kv_csr_counts + b_hkv * num_kv_bricks;

    for (int k = threadIdx.x; k < num_act; k += blockDim.x) {
        int32_t n_brk = __ldg(&act_row[k]) & CAUSAL_BRK_ID_MASK;
        if (n_brk >= 0 && n_brk < num_kv_bricks) {
            atomicAdd(&cnt_head[n_brk], 1);
        }
    }
}

__global__ void csr_transpose_prefix_sum_kernel(
    const int32_t* __restrict__ kv_csr_counts,  // [B * H_kv, num_kv_bricks]
    int32_t* __restrict__ kv_csr_offsets,       // [B * H_kv, num_kv_bricks + 1]
    int32_t* __restrict__ kv_csr_cursors,       // [B * H_kv, num_kv_bricks]
    int32_t num_kv_bricks,
    int32_t max_edges_per_hkv)
{
    constexpr int SCAN_THREADS = 256;
    constexpr int SCAN_WARPS   = SCAN_THREADS / 32; // 8
    __shared__ int32_t smem_warp_totals[SCAN_WARPS];
    __shared__ int32_t smem_carry;

    const int64_t b_hkv = static_cast<int64_t>(blockIdx.x);
    const int tid       = threadIdx.x;
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;

    const int32_t* cnt_head = kv_csr_counts  + b_hkv * num_kv_bricks;
    int32_t*       off_head = kv_csr_offsets + b_hkv * (num_kv_bricks + 1);
    int32_t*       cur_head = kv_csr_cursors + b_hkv * num_kv_bricks;

    if (tid == 0) {
        smem_carry = static_cast<int32_t>(b_hkv) * max_edges_per_hkv;
    }
    __syncthreads();

    for (int32_t base = 0; base < num_kv_bricks; base += SCAN_THREADS) {
        int32_t idx = base + tid;
        int32_t val = (idx < num_kv_bricks) ? cnt_head[idx] : 0;

        // Inclusive warp scan
        int32_t scan = val;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            int32_t n = __shfl_up_sync(0xffffffffu, scan, offset);
            if (lane >= offset) scan += n;
        }
        if (lane == 31) {
            smem_warp_totals[warp_id] = scan;
        }
        __syncthreads();

        if (warp_id == 0) {
            int32_t w_val = (lane < SCAN_WARPS) ? smem_warp_totals[lane] : 0;
            #pragma unroll
            for (int offset = 1; offset < SCAN_WARPS; offset <<= 1) {
                int32_t n = __shfl_up_sync(0xffffffffu, w_val, offset);
                if (lane >= offset) w_val += n;
            }
            if (lane < SCAN_WARPS) {
                smem_warp_totals[lane] = w_val;
            }
        }
        __syncthreads();

        int32_t warp_prefix = (warp_id > 0) ? smem_warp_totals[warp_id - 1] : 0;
        int32_t excl_off    = smem_carry + warp_prefix + (scan - val);

        if (idx < num_kv_bricks) {
            off_head[idx] = excl_off;
            cur_head[idx] = excl_off;
        }
        __syncthreads();

        if (tid == 0) {
            smem_carry += smem_warp_totals[SCAN_WARPS - 1];
        }
        __syncthreads();
    }

    if (tid == 0) {
        off_head[num_kv_bricks] = smem_carry;
    }
}

__global__ void csr_transpose_scatter_kernel(
    const int32_t* __restrict__ active_indices, // [B * H_q, num_q_sb, active_stride]
    const int4* __restrict__ brick_counts,      // [B * H_q, num_q_sb]
    int32_t* __restrict__ kv_csr_cursors,       // [B * H_kv, num_kv_bricks]
    int2* __restrict__ kv_csr_edges,            // [B * H_kv * max_edges_per_hkv] -> (h_q, m_sb)
    int32_t num_q_sb,
    int32_t num_kv_bricks,
    int32_t active_stride,
    int32_t h_q_count,
    int32_t h_kv_count)
{
    const int64_t m_sb  = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hq  = static_cast<int64_t>(blockIdx.y);
    if (m_sb >= num_q_sb) return;

    const int32_t gqa_ratio = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;
    const int64_t b_idx     = b_hq / h_q_count;
    const int64_t h_q       = b_hq % h_q_count;
    const int64_t b_hkv     = b_idx * h_kv_count + (h_q / gqa_ratio);

    const int64_t row_idx  = b_hq * num_q_sb + m_sb;
    const int32_t num_act  = __ldg(&brick_counts[row_idx]).x;
    const int32_t* act_row = active_indices + row_idx * active_stride;
    int32_t* cur_head      = kv_csr_cursors + b_hkv * num_kv_bricks;

    for (int k = threadIdx.x; k < num_act; k += blockDim.x) {
        int32_t raw_brk = __ldg(&act_row[k]);
        int32_t n_brk   = raw_brk & CAUSAL_BRK_ID_MASK;
        if (n_brk >= 0 && n_brk < num_kv_bricks) {
            int32_t pos = atomicAdd(&cur_head[n_brk], 1);
            kv_csr_edges[pos] = make_int2(
                static_cast<int32_t>(h_q) | (raw_brk & CAUSAL_BRK_MASK_FLAG),
                static_cast<int32_t>(m_sb)
            );
        }
    }
}

// Canonicalizes each `(b_hkv, n_brk)` CSR edge slice into ascending `(m_sb, h_q)` order:
//   1. Guarantees 100% bit-exact deterministic `dK, dV` FP32 accumulation across runs
//      (including `reuse_bwd_ws=True` vs `False`).
//   2. Aligns L2 cache fetches of `(Q_sb, dO_sb)` across neighboring spatial KV bricks.
__global__ void csr_sort_edges_kernel(
    const int32_t* __restrict__ kv_csr_offsets, // [B * H_kv, num_kv_bricks + 1]
    int2* __restrict__ kv_csr_edges,            // [B * H_kv * max_edges_per_hkv] -> (h_q | flag, m_sb)
    int32_t num_kv_bricks,
    int32_t h_q_count,
    int32_t num_q_sb)
{
    constexpr int SORT_THREADS = 256;
    constexpr int MAX_SMEM_EDGES = 2048;
    __shared__ uint32_t smem_keys[MAX_SMEM_EDGES];

    const int64_t n_brk = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv = static_cast<int64_t>(blockIdx.y);
    if (n_brk >= num_kv_bricks) return;

    const int64_t off_base = b_hkv * (num_kv_bricks + 1) + n_brk;
    const int32_t edge_start = kv_csr_offsets[off_base];
    const int32_t edge_end   = kv_csr_offsets[off_base + 1];
    const int32_t num_edges  = edge_end - edge_start;
    if (num_edges <= 1) return;

    const int tid = threadIdx.x;
    int2* edges = kv_csr_edges + edge_start;

    if (num_edges <= MAX_SMEM_EDGES && h_q_count <= 2048 && num_q_sb < 1048575) {
        int32_t n_pow2 = 2;
        while (n_pow2 < num_edges) n_pow2 <<= 1;

        for (int i = tid; i < n_pow2; i += SORT_THREADS) {
            if (i < num_edges) {
                int2 e = edges[i];
                uint32_t h_bits = static_cast<uint32_t>(e.x & 0x7ff) | (((e.x & CAUSAL_BRK_MASK_FLAG) != 0) ? 0x800u : 0u);
                smem_keys[i] = (static_cast<uint32_t>(e.y) << 12) | h_bits;
            } else {
                smem_keys[i] = 0xffffffffu;
            }
        }
        __syncthreads();

        const int half_n = n_pow2 >> 1;
        for (int k = 2; k <= n_pow2; k <<= 1) {
            for (int j = (k >> 1); j > 0; j >>= 1) {
                const int low_mask = j - 1;
                for (int idx = tid; idx < half_n; idx += SORT_THREADS) {
                    const int i   = ((idx & ~low_mask) << 1) | (idx & low_mask);
                    const int ixj = i | j;
                    uint32_t vi = smem_keys[i];
                    uint32_t vx = smem_keys[ixj];
                    const bool asc = ((i & k) == 0);
                    if (asc ? (vi > vx) : (vi < vx)) {
                        smem_keys[i]   = vx;
                        smem_keys[ixj] = vi;
                    }
                }
                __syncthreads();
            }
        }

        for (int i = tid; i < num_edges; i += SORT_THREADS) {
            uint32_t packed = smem_keys[i];
            int32_t h_out = static_cast<int32_t>(packed & 0x7ffu) | (((packed & 0x800u) != 0u) ? CAUSAL_BRK_MASK_FLAG : 0);
            edges[i] = make_int2(
                h_out,
                static_cast<int32_t>(packed >> 12)
            );
        }
    } else if (tid == 0) {
        // Unbounded global-memory Shell sort fallback for ultra-long contexts (>2048 active Q super-bricks/brick)
        for (int gap = (num_edges >> 1); gap > 0; gap >>= 1) {
            for (int i = gap; i < num_edges; ++i) {
                int2 tmp = edges[i];
                int32_t tmp_hq = tmp.x & CAUSAL_BRK_ID_MASK;
                int j = i;
                while (j >= gap) {
                    int2 prev = edges[j - gap];
                    int32_t prev_hq = prev.x & CAUSAL_BRK_ID_MASK;
                    if (prev.y > tmp.y || (prev.y == tmp.y && prev_hq > tmp_hq)) {
                        edges[j] = prev;
                        j -= gap;
                    } else {
                        break;
                    }
                }
                edges[j] = tmp;
            }
        }
    }
}

// Per-Head `[D]` RMSNorm + Inverse-RoPE Backward (`Single-Stream` & `MMDiT Joint`):
//   Forward: `z = RoPE( round_bf16( x * rstd * w ) )`, where `rstd = rsqrt(mean_d(x^2) + eps)`.
//   Supports strided `x_in` (e.g. 3D `[B, S, H*D]` `qkv.chunk(3)` views), shared `[D]` or
//   per-head `[H*D]` `w_f32`, RoPE-only (`w_f32 == nullptr`), and optional `dx_out` / `dw_f32`.
template <typename data_t, int D>
__global__ void per_head_rmsnorm_inv_rope_bwd_kernel(
    const data_t* __restrict__ dz_nhd,   // contiguous [B, S, H, D]
    const data_t* __restrict__ x_in,     // strided [B, S, H, D] (x_b_stride, x_s_stride)
    int64_t x_b_stride,
    int64_t x_s_stride,
    const float* __restrict__ w_f32,     // optional [D] or [H * D] (nullptr => no RMSNorm)
    bool w_per_head,
    const float* __restrict__ cos_sin,   // optional [B_r, S_r, H_r, D]
    data_t* __restrict__ dx_out,         // optional contiguous [B, S, H, D]
    float* __restrict__ dw_f32,          // optional [D] or [H * D] (zeroed before launch)
    float eps,
    int64_t seq_len,                     // local stream sequence length S
    int64_t cs_s_start,                  // joint stream start (0 for img/single, s_img for MMDiT txt)
    int64_t s_tot_cs,                    // total joint sequence length for resolve_rope_cs_row
    int64_t h_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count)
{
    static_assert(D == 64 || D == 128, "Per-head RMSNorm+RoPE backward supports D=64 or D=128");
    constexpr int VEC_LANES = D / 8;          // 8 (D=64)  | 16 (D=128)
    constexpr int S_WORKERS = 256 / VEC_LANES; // 32 (D=64) | 16 (D=128)
    constexpr float INV_D   = 1.0f / static_cast<float>(D);

    const int tid       = threadIdx.x;
    const int col_lane  = tid & (VEC_LANES - 1);
    const int s_worker  = tid / VEC_LANES;
    const int64_t b_h   = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx = b_h / h_count;
    const int64_t h_idx = b_h % h_count;
    const int d_off     = col_lane * 8;

    float w_r[8];
    float dw_acc[8];
    if (w_f32 != nullptr) {
        const float* wp = w_f32 + (w_per_head ? (h_idx * D) : 0) + d_off;
        float4 f0 = __ldg(reinterpret_cast<const float4*>(wp));
        float4 f1 = __ldg(reinterpret_cast<const float4*>(wp + 4));
        w_r[0] = f0.x; w_r[1] = f0.y; w_r[2] = f0.z; w_r[3] = f0.w;
        w_r[4] = f1.x; w_r[5] = f1.y; w_r[6] = f1.z; w_r[7] = f1.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) w_r[i] = 1.0f;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) dw_acc[i] = 0.0f;

    const int64_t step_s = static_cast<int64_t>(gridDim.x) * S_WORKERS;

    for (int64_t s_base = static_cast<int64_t>(blockIdx.x) * S_WORKERS; s_base < seq_len; s_base += step_s) {
        int64_t s_loc  = s_base + s_worker;
        bool valid_s   = (s_loc < seq_len);

        float dy[8];
        if (valid_s) {
            const data_t* dz_ptr = dz_nhd + ((b_idx * seq_len + s_loc) * h_count + h_idx) * D;
            Pack8<data_t> dzp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(dz_ptr)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) dy[i] = to_f32<data_t>(dzp.v[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dy[i] = 0.0f;
        }

        if (rope_mode != ROPE_NONE && cos_sin != nullptr) {
            const float* cs_row = valid_s
                ? resolve_rope_cs_row<D>(
                      cos_sin, b_idx, static_cast<int32_t>(cs_s_start + s_loc), h_idx, s_tot_cs,
                      b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count, 0)
                : nullptr;
            apply_inv_rope_lane_inplace<D>(dy, cs_row, col_lane, rope_mode);
        }

        if (w_f32 == nullptr) {
            if (valid_s && dx_out != nullptr) {
                Pack8<data_t> dxp;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dxp.v[i] = from_f32<data_t>(dy[i]);
                data_t* dst = dx_out + ((b_idx * seq_len + s_loc) * h_count + h_idx) * D;
                reinterpret_cast<Pack8<data_t>*>(dst)[col_lane] = dxp;
            }
        } else {
            float xf[8];
            float x_sq = 0.0f;
            if (valid_s) {
                const data_t* xp = x_in + b_idx * x_b_stride + s_loc * x_s_stride + h_idx * D;
                Pack8<data_t> xv = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(xp)[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float f = to_f32<data_t>(xv.v[i]);
                    xf[i] = f;
                    x_sq += f * f;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) xf[i] = 0.0f;
            }

            #pragma unroll
            for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
                x_sq += __shfl_xor_sync(0xffffffffu, x_sq, mask);
            }

            float rstd = valid_s ? rsqrtf(x_sq * INV_D + eps) : 0.0f;
            float u[8];
            float x_hat[8];
            float dot_ux = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                x_hat[i] = xf[i] * rstd;
                u[i]     = dy[i] * w_r[i];
                dot_ux  += u[i] * x_hat[i];
                if (valid_s && dw_f32 != nullptr) {
                    dw_acc[i] += dy[i] * x_hat[i];
                }
            }

            #pragma unroll
            for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
                dot_ux += __shfl_xor_sync(0xffffffffu, dot_ux, mask);
            }

            if (valid_s && dx_out != nullptr) {
                float c_mean = dot_ux * INV_D;
                Pack8<data_t> dxp;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dxp.v[i] = from_f32<data_t>(rstd * (u[i] - c_mean * x_hat[i]));
                }
                data_t* dst = dx_out + ((b_idx * seq_len + s_loc) * h_count + h_idx) * D;
                reinterpret_cast<Pack8<data_t>*>(dst)[col_lane] = dxp;
            }
        }
    }

    if (w_f32 != nullptr && dw_f32 != nullptr) {
        __shared__ float smem_dw[S_WORKERS][D];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_dw[s_worker][d_off + i] = dw_acc[i];
        }
        __syncthreads();

        if (tid < D) {
            float sum_dw = 0.0f;
            #pragma unroll
            for (int w = 0; w < S_WORKERS; ++w) {
                sum_dw += smem_dw[w][tid];
            }
            if (sum_dw != 0.0f) {
                int64_t out_idx = (w_per_head ? (h_idx * D) : 0) + tid;
                atomicAdd(&dw_f32[out_idx], sum_dw);
            }
        }
    }
}

// Full-Row `[H * D]` RMSNorm + Inverse-RoPE Backward (`LTX-2.5`):
//   Forward: `z = RoPE( round_bf16( x * rstd * w ) )`, where `rstd = rsqrt(mean_{h,d}(x^2) + eps)`.
template <typename data_t, int MAX_H_GROUPS, int D = 128>
__global__ __launch_bounds__(256, 1) void full_row_rmsnorm_inv_rope_bwd_kernel(
    const data_t* __restrict__ dz_nhd,   // contiguous [B, S, H, D]
    const data_t* __restrict__ x_nhd,    // contiguous [B, S, H, D]
    const data_t* __restrict__ w_hd,     // [H * D] (matching forward dtype rounding)
    const float* __restrict__ cos_sin,   // optional [B_r, S_r, H_r, D]
    data_t* __restrict__ dx_out,         // optional contiguous [B, S, H, D]
    float* __restrict__ dw_f32,          // optional [H * D] (zeroed before launch)
    float eps,
    int64_t seq_len,
    int64_t h_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count)
{
    static_assert(D == 64 || D == 128, "Full-row RMSNorm+RoPE backward supports D=64 or D=128");
    constexpr int VEC_LANES       = D / 8;          // 16 (D=128) | 8 (D=64)
    constexpr int HEADS_PER_GROUP = 256 / VEC_LANES; // 16 (D=128) | 32 (D=64)

    const int tid       = threadIdx.x;
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int hw        = tid / VEC_LANES;
    const int col_lane  = tid & (VEC_LANES - 1);
    const int64_t b_idx = static_cast<int64_t>(blockIdx.y);

    float w_reg[MAX_H_GROUPS][8];
    float dw_acc[MAX_H_GROUPS][8];

    #pragma unroll
    for (int g = 0; g < MAX_H_GROUPS; ++g) {
        int h = g * HEADS_PER_GROUP + hw;
        if (w_hd != nullptr && h < h_count) {
            const Pack8<data_t>* wp = reinterpret_cast<const Pack8<data_t>*>(w_hd + h * D);
            Pack8<data_t> wv = load_pack8_ldg(&wp[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) w_reg[g][i] = to_f32<data_t>(wv.v[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) w_reg[g][i] = 1.0f;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) dw_acc[g][i] = 0.0f;
    }

    const float inv_hd = 1.0f / static_cast<float>(h_count * D);
    __shared__ float smem_red[2][8];

    for (int64_t s = static_cast<int64_t>(blockIdx.x); s < seq_len; s += static_cast<int64_t>(gridDim.x)) {
        float x_val[MAX_H_GROUPS][8];
        float dy_val[MAX_H_GROUPS][8];
        float x_sq = 0.0f;

        const int64_t tok_off = (b_idx * seq_len + s) * h_count * D;
        const int32_t s_i32   = static_cast<int32_t>(s);

        #pragma unroll
        for (int g = 0; g < MAX_H_GROUPS; ++g) {
            int h = g * HEADS_PER_GROUP + hw;
            if (h < h_count) {
                const Pack8<data_t>* xp  = reinterpret_cast<const Pack8<data_t>*>(x_nhd  + tok_off + h * D);
                const Pack8<data_t>* dzp = reinterpret_cast<const Pack8<data_t>*>(dz_nhd + tok_off + h * D);
                Pack8<data_t> xv  = load_pack8_ldg(&xp[col_lane]);
                Pack8<data_t> dzv = load_pack8_ldg(&dzp[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float fx = to_f32<data_t>(xv.v[i]);
                    x_val[g][i]  = fx;
                    dy_val[g][i] = to_f32<data_t>(dzv.v[i]);
                    x_sq += fx * fx;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    x_val[g][i]  = 0.0f;
                    dy_val[g][i] = 0.0f;
                }
            }

            if (rope_mode != ROPE_NONE && cos_sin != nullptr) {
                const float* cs_row = (h < h_count)
                    ? resolve_rope_cs_row<D>(cos_sin, b_idx, s_i32, h, seq_len,
                                             b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count, 0)
                    : nullptr;
                apply_inv_rope_lane_inplace<D>(dy_val[g], cs_row, col_lane, rope_mode);
            }
        }

        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            x_sq += __shfl_xor_sync(0xffffffffu, x_sq, mask);
        }
        if (lane == 0) {
            smem_red[0][warp_id] = x_sq;
        }
        __syncthreads();

        float tot_x_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot_x_sq += smem_red[0][w];
        const float rstd = (w_hd != nullptr) ? rsqrtf(tot_x_sq * inv_hd + eps) : 1.0f;

        float dot_ux = 0.0f;
        #pragma unroll
        for (int g = 0; g < MAX_H_GROUPS; ++g) {
            int h = g * HEADS_PER_GROUP + hw;
            if (h < h_count) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float x_hat = x_val[g][i] * rstd;
                    float dy    = dy_val[g][i];
                    if (dw_f32 != nullptr && w_hd != nullptr) {
                        dw_acc[g][i] += dy * x_hat;
                    }
                    float u = dy * w_reg[g][i];
                    x_val[g][i]  = x_hat;
                    dy_val[g][i] = u;
                    dot_ux += u * x_hat;
                }
            }
        }

        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            dot_ux += __shfl_xor_sync(0xffffffffu, dot_ux, mask);
        }
        if (lane == 0) {
            smem_red[1][warp_id] = dot_ux;
        }
        __syncthreads();

        if (dx_out != nullptr) {
            float tot_dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot_dot += smem_red[1][w];
            const float c_mean = (w_hd != nullptr) ? (tot_dot * inv_hd) : 0.0f;

            #pragma unroll
            for (int g = 0; g < MAX_H_GROUPS; ++g) {
                int h = g * HEADS_PER_GROUP + hw;
                if (h < h_count) {
                    Pack8<data_t> dxp;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dx_f = (w_hd != nullptr)
                            ? (rstd * (dy_val[g][i] - c_mean * x_val[g][i]))
                            : dy_val[g][i];
                        dxp.v[i] = from_f32<data_t>(dx_f);
                    }
                    reinterpret_cast<Pack8<data_t>*>(dx_out + tok_off + h * D)[col_lane] = dxp;
                }
            }
        }
        __syncthreads();
    }

    if (w_hd != nullptr && dw_f32 != nullptr) {
        int d_base = col_lane * 8;
        #pragma unroll
        for (int g = 0; g < MAX_H_GROUPS; ++g) {
            int h = g * HEADS_PER_GROUP + hw;
            if (h < h_count) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (dw_acc[g][i] != 0.0f) {
                        atomicAdd(&dw_f32[h * D + d_base + i], dw_acc[g][i]);
                    }
                }
            }
        }
    }
}

} // namespace ray_attn
