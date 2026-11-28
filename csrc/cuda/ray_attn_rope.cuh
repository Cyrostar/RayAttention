#pragma once

// ============================================================================
// RoPE Packing & Fused Pre-Attention QKNorm + RoPE + Deterministic Head-Stats
//   - `pack_ltx_rot_matrix_to_cos_sin_kernel` : flattens 2x2 rotation matrices
//   - `pack_cos_sin_pair_kernel`              : packs separate cos/sin into [D]
//   - `finalize_mu_k_from_i64_kernel`         : converts Q40.23 int64 sum -> FP32 mu_K
//   - `fused_rmsnorm_rope_qk_stats_nhd_kernel`: full-row [H*D] RMSNorm + RoPE + stats
//   - `fused_mmdit_qkv_rmsnorm_pack_stats_kernel`: per-head [D] dual/single-stream pack
// ============================================================================
#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"

namespace ray_attn {

template <typename rot_t, typename out_t = float>
__global__ void pack_ltx_rot_matrix_to_cos_sin_kernel(
    const rot_t* __restrict__ rot_matrix, // [B, S, H, half_d, 2, 2] -> (cos, -sin, +sin, cos)
    out_t* __restrict__ cos_sin_out,      // [B, S, H, 2 * half_d]
    int64_t total_bsh,                    // B * S * H
    int rope_mode,
    int half_d = 64)
{
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_pairs = total_bsh * half_d;
    if (pair_idx >= total_pairs) return;

    int64_t row = pair_idx / half_d;
    int p       = static_cast<int>(pair_idx % half_d);
    int full_d  = half_d * 2;

    const rot_t* src = rot_matrix + (row * half_d + p) * 4;
    out_t c_val = from_f32<out_t>(to_f32<rot_t>(__ldg(&src[0])));
    out_t s_val = from_f32<out_t>(to_f32<rot_t>(__ldg(&src[2])));

    out_t* dst = cos_sin_out + row * full_d;
    if (rope_mode == ROPE_SPLIT_HALF) {
        dst[p]          = c_val;
        dst[p + half_d] = s_val;
    } else {
        dst[2 * p]     = c_val;
        dst[2 * p + 1] = s_val;
    }
}

template <typename cs_t, int D = 128>
__global__ void pack_cos_sin_pair_kernel(
    const cs_t* __restrict__ cos_in,  // [B_r, S_r, H_r, D/2]
    const cs_t* __restrict__ sin_in,  // [B_r, S_r, H_r, D/2]
    float* __restrict__ cos_sin_out,  // [B_r, S_r, H_r, D] (lossless FP32!)
    int64_t total_bsh,
    int rope_mode)
{
    constexpr int HALF_D = D / 2;
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_pairs = total_bsh * HALF_D;
    if (pair_idx >= total_pairs) return;

    int64_t row = pair_idx / HALF_D;
    int p       = static_cast<int>(pair_idx % HALF_D);

    float c_val = to_f32<cs_t>(__ldg(&cos_in[row * HALF_D + p]));
    float s_val = to_f32<cs_t>(__ldg(&sin_in[row * HALF_D + p]));

    float* dst = cos_sin_out + row * D;
    if (rope_mode == ROPE_SPLIT_HALF) {
        dst[p]          = c_val;
        dst[p + HALF_D] = s_val;
    } else {
        dst[2 * p]     = c_val;
        dst[2 * p + 1] = s_val;
    }
}

// ============================================================================
// 3. Persistent Fused Full-Row RMSNorm(Q, K) + 3D RoPE + (mu_K, v_scale) Stats
//    (Used by LTX-2.5 where RMSNorm spans the full [H * D] hidden dimension)
// ============================================================================

__global__ void finalize_mu_k_from_i64_kernel(
    const int64_t* __restrict__ mu_i64,
    float* __restrict__ mu_K,
    int64_t total_elems)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        mu_K[idx] = static_cast<float>(mu_i64[idx]) * INV_MU_K_FX_SCALE;
    }
}

template <typename data_t, int MAX_H_GROUPS, int D = 128>
__global__ __launch_bounds__(256, 1) void fused_rmsnorm_rope_qk_stats_nhd_kernel(
    const data_t* __restrict__ Q_in,       // [B, S, H_q, D]
    const data_t* __restrict__ K_in,       // [B, S, H_kv, D]
    const data_t* __restrict__ V_in,       // [B, S, H_kv, D] (optional: nullptr skips stats)
    const data_t* __restrict__ wq,         // [H_q * D]
    const data_t* __restrict__ wk,         // [H_kv * D]
    const void* __restrict__ cos_sin_q,    // [B_r, S_r, H_qr, D] (FP16/BF16/FP32)
    const void* __restrict__ cos_sin_k,    // [B_r, S_r, H_kr, D] (FP16/BF16/FP32)
    int cs_q_type_code,
    int cs_k_type_code,
    data_t* __restrict__ Q_out,            // [B, S, H_q, D] (may alias Q_in)
    data_t* __restrict__ K_out,            // [B, S, H_kv, D] (may alias K_in)
    unsigned long long* __restrict__ mu_i64, // [B * H_kv, D] Q40.23 deterministic accum (zeroed before launch)
    float* __restrict__ v_scale,           // [B * H_kv, D] (zeroed before launch)
    float eps,
    int64_t seq_len,
    int64_t h_q_count,
    int64_t h_kv_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_kv_rope_count,
    bool smooth_k)
{
    constexpr int VEC_LANES       = subwarp_lanes<D>();    // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int HEADS_PER_GROUP = 256 / VEC_LANES;       // 32 (D=64) | 16 (D=96,128) | 8 (D=256)

    const int tid      = threadIdx.x;               // 0..255
    const int warp_id  = tid >> 5;                  // 0..7
    const int lane     = tid & 31;                  // 0..31
    const int hw       = tid / VEC_LANES;           // 0..HEADS_PER_GROUP-1
    const int col_lane = tid & (VEC_LANES - 1);     // 0..VEC_LANES-1
    const bool has_d   = (D != 96) || (col_lane < 12);
    const int64_t b_idx = static_cast<int64_t>(blockIdx.y);

    float wq_reg[MAX_H_GROUPS][8];
    float wk_reg[MAX_H_GROUPS][8];
    float k_sum_acc[MAX_H_GROUPS][8];
    float v_max_acc[MAX_H_GROUPS][8];

    #pragma unroll
    for (int g = 0; g < MAX_H_GROUPS; ++g) {
        int h = g * HEADS_PER_GROUP + hw;
        if (has_d && wq != nullptr && h < h_q_count) {
            const Pack8<data_t>* wq_p = reinterpret_cast<const Pack8<data_t>*>(wq + h * D);
            Pack8<data_t> wp = load_pack8_ldg(&wq_p[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wq_reg[g][i] = to_f32<data_t>(wp.v[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) wq_reg[g][i] = 1.0f;
        }

        if (has_d && wk != nullptr && h < h_kv_count) {
            const Pack8<data_t>* wk_p = reinterpret_cast<const Pack8<data_t>*>(wk + h * D);
            Pack8<data_t> wp = load_pack8_ldg(&wk_p[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wk_reg[g][i] = to_f32<data_t>(wp.v[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) wk_reg[g][i] = 1.0f;
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            k_sum_acc[g][i] = 0.0f;
            v_max_acc[g][i] = 1e-6f;
        }
    }

    const float inv_dq  = 1.0f / static_cast<float>(h_q_count * D);
    const float inv_dk  = 1.0f / static_cast<float>(h_kv_count * D);
    const float inv_seq = (seq_len > 0) ? (1.0f / static_cast<float>(seq_len)) : 0.0f;
    const bool collect_stats = (V_in != nullptr && v_scale != nullptr);

    __shared__ float smem_sq[2][8];

    for (int64_t s = static_cast<int64_t>(blockIdx.x); s < seq_len; s += static_cast<int64_t>(gridDim.x)) {
        float q_val[MAX_H_GROUPS][8];
        float k_val[MAX_H_GROUPS][8];
        float q_sq = 0.0f;
        float k_sq = 0.0f;

        const int64_t q_tok_off  = (b_idx * seq_len + s) * h_q_count * D;
        const int64_t kv_tok_off = (b_idx * seq_len + s) * h_kv_count * D;

        #pragma unroll
        for (int g = 0; g < MAX_H_GROUPS; ++g) {
            int h = g * HEADS_PER_GROUP + hw;
            if (has_d && h < h_q_count) {
                const Pack8<data_t>* qp = reinterpret_cast<const Pack8<data_t>*>(Q_in + q_tok_off + h * D);
                Pack8<data_t> qv = load_pack8_ldg(&qp[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float f = to_f32<data_t>(qv.v[i]);
                    q_val[g][i] = f;
                    q_sq += f * f;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_val[g][i] = 0.0f;
            }

            if (has_d && h < h_kv_count) {
                const Pack8<data_t>* kp = reinterpret_cast<const Pack8<data_t>*>(K_in + kv_tok_off + h * D);
                Pack8<data_t> kv = load_pack8_ldg(&kp[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float f = to_f32<data_t>(kv.v[i]);
                    k_val[g][i] = f;
                    k_sq += f * f;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) k_val[g][i] = 0.0f;
            }
        }

        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffffu, q_sq, mask);
            k_sq += __shfl_xor_sync(0xffffffffu, k_sq, mask);
        }
        if (lane == 0) {
            smem_sq[0][warp_id] = q_sq;
            smem_sq[1][warp_id] = k_sq;
        }
        __syncthreads();

        float tot_q_sq = 0.0f;
        float tot_k_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_q_sq += smem_sq[0][w];
            tot_k_sq += smem_sq[1][w];
        }
        float rstd_q = (wq != nullptr) ? rsqrtf(tot_q_sq * inv_dq + eps) : 1.0f;
        float rstd_k = (wk != nullptr) ? rsqrtf(tot_k_sq * inv_dk + eps) : 1.0f;

        int32_t s_i32 = static_cast<int32_t>(s);

        #pragma unroll
        for (int g = 0; g < MAX_H_GROUPS; ++g) {
            int h = g * HEADS_PER_GROUP + hw;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_val[g][i] = to_f32<data_t>(from_f32<data_t>(q_val[g][i] * rstd_q * wq_reg[g][i]));
            }
            apply_rope_lane_typed_inplace<D>(
                q_val[g], cos_sin_q, cs_q_type_code, b_idx, s_i32, h, seq_len,
                b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, 0,
                col_lane, rope_mode, (has_d && h < h_q_count)
            );

            if (has_d && h < h_q_count) {
                Pack8<data_t> q_out_p;
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_out_p.v[i] = from_f32<data_t>(q_val[g][i]);
                reinterpret_cast<Pack8<data_t>*>(Q_out + q_tok_off + h * D)[col_lane] = q_out_p;
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_val[g][i] = to_f32<data_t>(from_f32<data_t>(k_val[g][i] * rstd_k * wk_reg[g][i]));
            }
            apply_rope_lane_typed_inplace<D>(
                k_val[g], cos_sin_k, cs_k_type_code, b_idx, s_i32, h, seq_len,
                b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, 0,
                col_lane, rope_mode, (has_d && h < h_kv_count)
            );

            if (has_d && h < h_kv_count) {
                Pack8<data_t> k_out_p;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    data_t kv_d = from_f32<data_t>(k_val[g][i]);
                    k_out_p.v[i] = kv_d;
                    if (collect_stats && smooth_k) {
                        k_sum_acc[g][i] += to_f32<data_t>(kv_d);
                    }
                }
                reinterpret_cast<Pack8<data_t>*>(K_out + kv_tok_off + h * D)[col_lane] = k_out_p;

                if (collect_stats) {
                    const Pack8<data_t>* vp = reinterpret_cast<const Pack8<data_t>*>(V_in + kv_tok_off + h * D);
                    Pack8<data_t> vv = load_pack8_ldg(&vp[col_lane]);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float av = fabsf(to_f32<data_t>(vv.v[i]));
                        if (av > v_max_acc[g][i]) v_max_acc[g][i] = av;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (collect_stats && has_d) {
        int d_base = col_lane * 8;
        #pragma unroll
        for (int g = 0; g < MAX_H_GROUPS; ++g) {
            int h = g * HEADS_PER_GROUP + hw;
            if (h < h_kv_count) {
                int64_t b_hkv = b_idx * h_kv_count + h;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (smooth_k && mu_i64 != nullptr && k_sum_acc[g][i] != 0.0f) {
                        int64_t fx = __float2ll_rn((k_sum_acc[g][i] * inv_seq) * MU_K_FX_SCALE);
                        atomicAdd(&mu_i64[b_hkv * D + d_base + i], static_cast<unsigned long long>(fx));
                    }
                    float vs_part = v_max_acc[g][i] * (1.0f / fp8_v_max_scale_dev());
                    atomic_max_nonneg_f32(&v_scale[b_hkv * D + d_base + i], vs_part);
                }
            }
        }
    }
}

// ============================================================================
// 4. Fused MMDiT Dual-Stream [Img, Txt] Per-Head RMSNorm + RoPE + Pack + Stats
//    Designed for SD 3.5 (D=64), FLUX.1 / Krea (D=128), and Qwen-Image (D=128):
//      - Eliminates 4 separate RMSNorm launches + 6 transposes + 3 torch.cat copies
//        + Pass-1A compute_head_stats in ONE single memory-bandwidth-optimal pass!
//      - Supports strided Q/K/V views directly from fused `to_qkv.chunk(3, dim=-1)`.
//      - Zero __syncthreads() inside the inner token loop (pure sub-warp shuffles!).
// ============================================================================

template <typename data_t, int D>
__global__ void fused_mmdit_qkv_rmsnorm_pack_stats_kernel(
    const data_t* __restrict__ Q_img, int64_t q_img_b_stride, int64_t q_img_s_stride,
    const data_t* __restrict__ K_img, int64_t k_img_b_stride, int64_t k_img_s_stride,
    const data_t* __restrict__ V_img, int64_t v_img_b_stride, int64_t v_img_s_stride,
    const data_t* __restrict__ Q_txt, int64_t q_txt_b_stride, int64_t q_txt_s_stride,
    const data_t* __restrict__ K_txt, int64_t k_txt_b_stride, int64_t k_txt_s_stride,
    const data_t* __restrict__ V_txt, int64_t v_txt_b_stride, int64_t v_txt_s_stride,
    const float* __restrict__ wq_img, bool wq_img_per_head,
    const float* __restrict__ wk_img, bool wk_img_per_head,
    const float* __restrict__ wq_txt, bool wq_txt_per_head,
    const float* __restrict__ wk_txt, bool wk_txt_per_head,
    const float* __restrict__ cos_sin_q,
    const float* __restrict__ cos_sin_k,
    data_t* __restrict__ Q_joint,          // [B, S_img + S_txt, H_q, D]
    data_t* __restrict__ K_joint,          // [B, S_img + S_txt, H_kv, D]
    data_t* __restrict__ V_joint,          // [B, S_img + S_txt, H_kv, D]
    unsigned long long* __restrict__ mu_i64, // [B * H_kv, D] Q40.23 deterministic accum (zeroed before launch)
    float* __restrict__ v_scale,           // [B * H_kv, D] (zeroed before launch)
    float eps,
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
    bool smooth_k)
{
    static_assert(D == 64 || D == 96 || D == 128 || D == 256, "MMDiT pack supports D=64, 96, 128, 256");
    constexpr int VEC_LANES = subwarp_lanes<D>(); // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int S_WORKERS = 256 / VEC_LANES;    // 32 (D=64) | 16 (D=96,128) | 8 (D=256)

    const int tid        = threadIdx.x;             // 0..255
    const int col_lane   = tid & (VEC_LANES - 1);   // 0..VEC_LANES-1
    const int s_worker   = tid / VEC_LANES;         // 0..S_WORKERS-1
    const bool has_d     = (D != 96) || (col_lane < 12);
    const int64_t b_hq   = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx  = b_hq / h_q_count;
    const int64_t h_q    = b_hq % h_q_count;
    const int64_t gqa    = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;
    const bool do_kv     = ((h_q % gqa) == 0);
    const int64_t h_kv   = h_q / gqa;
    const int64_t s_tot  = s_img + s_txt;

    // Preload exact FP32 per-head RMSNorm weights into registers once per CTA!
    float wqi_r[8], wki_r[8], wqt_r[8], wkt_r[8];
    const int d_off = col_lane * 8;
    if (has_d && wq_img != nullptr) {
        const float* p = wq_img + (wq_img_per_head ? (h_q * D) : 0) + d_off;
        float4 f0 = __ldg(reinterpret_cast<const float4*>(p));
        float4 f1 = __ldg(reinterpret_cast<const float4*>(p + 4));
        wqi_r[0] = f0.x; wqi_r[1] = f0.y; wqi_r[2] = f0.z; wqi_r[3] = f0.w;
        wqi_r[4] = f1.x; wqi_r[5] = f1.y; wqi_r[6] = f1.z; wqi_r[7] = f1.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) wqi_r[i] = 1.0f;
    }

    if (has_d && do_kv && wk_img != nullptr) {
        const float* p = wk_img + (wk_img_per_head ? (h_kv * D) : 0) + d_off;
        float4 f0 = __ldg(reinterpret_cast<const float4*>(p));
        float4 f1 = __ldg(reinterpret_cast<const float4*>(p + 4));
        wki_r[0] = f0.x; wki_r[1] = f0.y; wki_r[2] = f0.z; wki_r[3] = f0.w;
        wki_r[4] = f1.x; wki_r[5] = f1.y; wki_r[6] = f1.z; wki_r[7] = f1.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) wki_r[i] = 1.0f;
    }

    if (has_d && wq_txt != nullptr) {
        const float* p = wq_txt + (wq_txt_per_head ? (h_q * D) : 0) + d_off;
        float4 f0 = __ldg(reinterpret_cast<const float4*>(p));
        float4 f1 = __ldg(reinterpret_cast<const float4*>(p + 4));
        wqt_r[0] = f0.x; wqt_r[1] = f0.y; wqt_r[2] = f0.z; wqt_r[3] = f0.w;
        wqt_r[4] = f1.x; wqt_r[5] = f1.y; wqt_r[6] = f1.z; wqt_r[7] = f1.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) wqt_r[i] = 1.0f;
    }

    if (has_d && do_kv && wk_txt != nullptr) {
        const float* p = wk_txt + (wk_txt_per_head ? (h_kv * D) : 0) + d_off;
        float4 f0 = __ldg(reinterpret_cast<const float4*>(p));
        float4 f1 = __ldg(reinterpret_cast<const float4*>(p + 4));
        wkt_r[0] = f0.x; wkt_r[1] = f0.y; wkt_r[2] = f0.z; wkt_r[3] = f0.w;
        wkt_r[4] = f1.x; wkt_r[5] = f1.y; wkt_r[6] = f1.z; wkt_r[7] = f1.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) wkt_r[i] = 1.0f;
    }

    float k_sum[8];
    float v_max[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        k_sum[i] = 0.0f;
        v_max[i] = 1e-6f;
    }

    constexpr float INV_D = 1.0f / static_cast<float>(D);
    const int64_t step_s = static_cast<int64_t>(gridDim.x) * S_WORKERS;

    // Lockstep warp-uniform loop bound so RoPE shuffles never diverge on tail tokens!
    for (int64_t s_base = static_cast<int64_t>(blockIdx.x) * S_WORKERS; s_base < s_tot; s_base += step_s) {
        int64_t s = s_base + s_worker;
        bool valid_s = (s < s_tot);
        bool is_img  = (s < s_img);

        float qf[8];
        float q_sq = 0.0f;
        if (valid_s && has_d) {
            const data_t* q_src = is_img
                ? (Q_img + b_idx * q_img_b_stride + s * q_img_s_stride + h_q * D)
                : (Q_txt + b_idx * q_txt_b_stride + (s - s_img) * q_txt_s_stride + h_q * D);
            Pack8<data_t> qp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(q_src)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float f = to_f32<data_t>(qp.v[i]);
                qf[i] = f;
                q_sq += f * f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) qf[i] = 0.0f;
        }
        // Unconditional warp-convergent RMSNorm reduction (safe when s_tot % S_WORKERS != 0!)
        #pragma unroll
        for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffffu, q_sq, mask);
        }
        if (valid_s && has_d) {
            const bool has_wq = is_img ? (wq_img != nullptr) : (wq_txt != nullptr);
            float rstd = has_wq ? rsqrtf(q_sq * INV_D + eps) : 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float qn = qf[i] * rstd * (is_img ? wqi_r[i] : wqt_r[i]);
                qf[i] = has_wq ? to_f32<data_t>(from_f32<data_t>(qn)) : qn;
            }
        }

        if (rope_mode != ROPE_NONE && cos_sin_q != nullptr) {
            const float* csq = (valid_s && has_d)
                ? resolve_rope_cs_row<D>(cos_sin_q, b_idx, static_cast<int32_t>(s), h_q, s_tot,
                                         b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, 0)
                : nullptr;
            apply_rope_lane_inplace<D>(qf, csq, col_lane, rope_mode);
        }

        if (valid_s && has_d) {
            Pack8<data_t> q_out;
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_out.v[i] = from_f32<data_t>(qf[i]);
            data_t* q_dst = Q_joint + ((b_idx * s_tot + s) * h_q_count + h_q) * D;
            reinterpret_cast<Pack8<data_t>*>(q_dst)[col_lane] = q_out;
        }

        if (do_kv) {
            float kf[8];
            float k_sq = 0.0f;
            if (valid_s && has_d) {
                const data_t* k_src = is_img
                    ? (K_img + b_idx * k_img_b_stride + s * k_img_s_stride + h_kv * D)
                    : (K_txt + b_idx * k_txt_b_stride + (s - s_img) * k_txt_s_stride + h_kv * D);
                Pack8<data_t> kp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(k_src)[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float f = to_f32<data_t>(kp.v[i]);
                    kf[i] = f;
                    k_sq += f * f;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) kf[i] = 0.0f;
            }
            #pragma unroll
            for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
                k_sq += __shfl_xor_sync(0xffffffffu, k_sq, mask);
            }
            if (valid_s && has_d) {
                const bool has_wk = is_img ? (wk_img != nullptr) : (wk_txt != nullptr);
                float rstd = has_wk ? rsqrtf(k_sq * INV_D + eps) : 1.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float kn = kf[i] * rstd * (is_img ? wki_r[i] : wkt_r[i]);
                    kf[i] = has_wk ? to_f32<data_t>(from_f32<data_t>(kn)) : kn;
                }
            }

            if (rope_mode != ROPE_NONE && cos_sin_k != nullptr) {
                const float* csk = (valid_s && has_d)
                    ? resolve_rope_cs_row<D>(cos_sin_k, b_idx, static_cast<int32_t>(s), h_kv, s_tot,
                                             b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, 0)
                    : nullptr;
                apply_rope_lane_inplace<D>(kf, csk, col_lane, rope_mode);
            }

            if (valid_s && has_d) {
                Pack8<data_t> k_out;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    data_t kv_d = from_f32<data_t>(kf[i]);
                    k_out.v[i] = kv_d;
                    if (smooth_k) k_sum[i] += to_f32<data_t>(kv_d);
                }
                data_t* k_dst = K_joint + ((b_idx * s_tot + s) * h_kv_count + h_kv) * D;
                reinterpret_cast<Pack8<data_t>*>(k_dst)[col_lane] = k_out;

                const data_t* v_src = is_img
                    ? (V_img + b_idx * v_img_b_stride + s * v_img_s_stride + h_kv * D)
                    : (V_txt + b_idx * v_txt_b_stride + (s - s_img) * v_txt_s_stride + h_kv * D);
                Pack8<data_t> vp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(v_src)[col_lane]);
                data_t* v_dst = V_joint + ((b_idx * s_tot + s) * h_kv_count + h_kv) * D;
                if (v_dst != v_src) {
                    reinterpret_cast<Pack8<data_t>*>(v_dst)[col_lane] = vp;
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float av = fabsf(to_f32<data_t>(vp.v[i]));
                    if (av > v_max[i]) v_max[i] = av;
                }
            }
        }
    }

    if (do_kv && v_scale != nullptr) {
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
            float vm = 1e-6f;
            #pragma unroll
            for (int w = 0; w < S_WORKERS; ++w) {
                ks += smem_k[w][tid];
                vm = fmaxf(vm, smem_v[w][tid]);
            }
            const int64_t b_hkv = b_idx * h_kv_count + h_kv;
            const float inv_s = (s_tot > 0) ? (1.0f / static_cast<float>(s_tot)) : 0.0f;
            if (smooth_k && mu_i64 != nullptr && ks != 0.0f) {
                int64_t fx = __float2ll_rn((ks * inv_s) * MU_K_FX_SCALE);
                atomicAdd(&mu_i64[b_hkv * D + tid], static_cast<unsigned long long>(fx));
            }
            atomic_max_nonneg_f32(&v_scale[b_hkv * D + tid], vm * (1.0f / fp8_v_max_scale_dev()));
        }
    }
}

// ============================================================================
// 5. Fused 1-Pass `MUFU.TANH` `MOSS-Image` `SiTU` Gated FFN Activation Kernel
//    Evaluates `(4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(h / 25))` in a single
//    streaming `ld.global.cs.v4.u32` -> `3x MUFU.TANH` -> `st.global.cs.v4.u32` pass,
//    collapsing 9 separate PyTorch elementwise kernel launches into 1 launch!
// ============================================================================

__device__ __forceinline__ float eval_moss_situ_f32(float h, float g) {
    float gate_act = (4.0f * fast_tanhf(0.25f * g)) * fast_sigmoidf(g);
    float hid_act  = 25.0f * fast_tanhf(0.04f * h);
    return gate_act * hid_act;
}

template <typename data_t>
__global__ __launch_bounds__(256) void moss_situ_ffn_act_pack8_kernel(
    const data_t* __restrict__ up_gate_in,
    data_t* __restrict__ act_out,
    int64_t total_packs,
    uint32_t packs_per_row,
    int64_t ffn_dim)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_packs) return;

    int64_t row;
    int64_t col_pack;
    if (total_packs <= 0x7fffffffll) {
        uint32_t u_idx = static_cast<uint32_t>(idx);
        uint32_t u_row = u_idx / packs_per_row;
        row      = static_cast<int64_t>(u_row);
        col_pack = static_cast<int64_t>(u_idx - u_row * packs_per_row);
    } else {
        row      = idx / static_cast<int64_t>(packs_per_row);
        col_pack = idx - row * static_cast<int64_t>(packs_per_row);
    }

    const data_t* row_in = up_gate_in + row * (2 * ffn_dim);
    data_t* row_out      = act_out    + row * ffn_dim;

    Pack8<data_t> hp = load_pack8_streaming(reinterpret_cast<const Pack8<data_t>*>(row_in) + col_pack);
    Pack8<data_t> gp = load_pack8_streaming(reinterpret_cast<const Pack8<data_t>*>(row_in + ffn_dim) + col_pack);
    Pack8<data_t> op;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float h = to_f32<data_t>(hp.v[i]);
        float g = to_f32<data_t>(gp.v[i]);
        op.v[i] = from_f32<data_t>(eval_moss_situ_f32(h, g));
    }
    store_uint4_streaming(
        reinterpret_cast<uint4*>(row_out) + col_pack,
        *reinterpret_cast<const uint4*>(&op)
    );
}

__global__ __launch_bounds__(256) void moss_situ_ffn_act_f32x4_kernel(
    const float* __restrict__ up_gate_in,
    float* __restrict__ act_out,
    int64_t total_packs,
    uint32_t packs_per_row,
    int64_t ffn_dim)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_packs) return;

    int64_t row;
    int64_t col_pack;
    if (total_packs <= 0x7fffffffll) {
        uint32_t u_idx = static_cast<uint32_t>(idx);
        uint32_t u_row = u_idx / packs_per_row;
        row      = static_cast<int64_t>(u_row);
        col_pack = static_cast<int64_t>(u_idx - u_row * packs_per_row);
    } else {
        row      = idx / static_cast<int64_t>(packs_per_row);
        col_pack = idx - row * static_cast<int64_t>(packs_per_row);
    }

    const float* row_in = up_gate_in + row * (2 * ffn_dim);
    float* row_out      = act_out    + row * ffn_dim;
    float4 hv = __ldg(reinterpret_cast<const float4*>(row_in) + col_pack);
    float4 gv = __ldg(reinterpret_cast<const float4*>(row_in + ffn_dim) + col_pack);
    float4 ov = make_float4(
        eval_moss_situ_f32(hv.x, gv.x),
        eval_moss_situ_f32(hv.y, gv.y),
        eval_moss_situ_f32(hv.z, gv.z),
        eval_moss_situ_f32(hv.w, gv.w)
    );
    store_uint4_streaming(
        reinterpret_cast<uint4*>(row_out) + col_pack,
        *reinterpret_cast<const uint4*>(&ov)
    );
}

template <typename data_t>
__global__ __launch_bounds__(256) void moss_situ_ffn_act_scalar_kernel(
    const data_t* __restrict__ up_gate_in,
    data_t* __restrict__ act_out,
    int64_t total_elems,
    int64_t ffn_dim)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_elems) return;
    const int64_t row = idx / ffn_dim;
    const int64_t col = idx - row * ffn_dim;
    const data_t* row_in = up_gate_in + row * (2 * ffn_dim);
    float h = to_f32<data_t>(__ldg(&row_in[col]));
    float g = to_f32<data_t>(__ldg(&row_in[ffn_dim + col]));
    act_out[idx] = from_f32<data_t>(eval_moss_situ_f32(h, g));
}

} // namespace ray_attn
