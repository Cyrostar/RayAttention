#pragma once

// ============================================================================
// Shared Warp-Level Register Transforms (RoPE, Inverse-RoPE, WHT_D, & Q_96)
//   Contains device inline helpers only (zero __global__ kernels) so multiple
//   .cu translation units can include this header without symbol duplication.
// ============================================================================
#include "ray_attn_common.cuh"

namespace ray_attn {

// RoPE layout modes:
//   0 = disabled (no-op)
//   1 = SPLIT_HALF       : y[0..D/2-1] = cos*x[0..D/2-1] - sin*x[D/2..D-1],
//                          y[D/2..D-1] = sin*x[0..D/2-1] + cos*x[D/2..D-1]
//                          cos_sin row [D] stores cos[0..D/2-1] in [0..D/2-1] and sin[0..D/2-1] in [D/2..D-1].
//   2 = INTERLEAVED      : y[2p] = cos_p*x[2p] - sin_p*x[2p+1], y[2p+1] = sin_p*x[2p] + cos_p*x[2p+1]
//                          cos_sin row [D] stores [cos_0, sin_0, cos_1, sin_1, ...].
//   3 = SPLIT_PARTIAL_96 : Partial-96 split-half 3D RoPE on D = 128 (e.g. MiniMax-H3):
//                          y[0..47]   = cos*x[0..47] - sin*x[48..95],
//                          y[48..95]  = sin*x[0..47] + cos*x[48..95],
//                          y[96..127] = x[96..127] (pass-through).
//                          cos_sin row [128] stores cos[0..47] in [0..47] and sin[0..47] in [48..95].
constexpr int ROPE_NONE             = 0;
constexpr int ROPE_SPLIT_HALF       = 1;
constexpr int ROPE_INTERLEAVED      = 2;
constexpr int ROPE_SPLIT_PARTIAL_96 = 3;

// ============================================================================
// 1. Warp-Convergent Register RoPE Helper (Templated for D = 64 or D = 128)
//    IMPORTANT: Must be called unconditionally by all 32 threads in the warp
//    so __shfl_xor_sync(0xffffffffu, ..., HALF_LANES) never diverges!
//    Pass cs_row = nullptr when a thread's token is out-of-bounds or unrotated.
// ============================================================================

template <int D = 128>
__device__ __forceinline__ void apply_rope_lane_inplace(
    float (&v)[8],
    const float* cs_row,
    int col_lane, // in [0 .. subwarp_lanes<D>()-1]
    int rope_mode)
{
    static_assert(D == 64 || D == 96 || D == 128 || D == 256, "RoPE supports D=64, 96, 128, 256");
    constexpr int HALF_LANES = (D == 96) ? 6 : (D / 16);
    const bool has_d = (D != 96) || (col_lane < 12);

    if (rope_mode == ROPE_NONE) return;

    float cs_f[8];
    if (has_d && cs_row != nullptr) {
        const float4* cs_vec_ptr = reinterpret_cast<const float4*>(cs_row);
        float4 c0 = __ldg(&cs_vec_ptr[col_lane * 2]);
        float4 c1 = __ldg(&cs_vec_ptr[col_lane * 2 + 1]);
        cs_f[0] = c0.x; cs_f[1] = c0.y; cs_f[2] = c0.z; cs_f[3] = c0.w;
        cs_f[4] = c1.x; cs_f[5] = c1.y; cs_f[6] = c1.z; cs_f[7] = c1.w;
    } else {
        if (rope_mode == ROPE_SPLIT_HALF) {
            float fill_v = (has_d && col_lane < HALF_LANES) ? 1.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) cs_f[i] = fill_v;
        } else if (rope_mode == ROPE_SPLIT_PARTIAL_96) {
            float fill_v = (has_d && col_lane < 6) ? 1.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) cs_f[i] = fill_v;
        } else {
            float fill_c = has_d ? 1.0f : 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                cs_f[2 * p]     = fill_c;
                cs_f[2 * p + 1] = 0.0f;
            }
        }
    }

    if (rope_mode == ROPE_SPLIT_HALF) {
        if constexpr (D == 96) {
            const int lane = threadIdx.x & 31;
            const int partner = (lane & 16) | ((col_lane < 6) ? (col_lane + 6) : ((col_lane < 12) ? (col_lane - 6) : col_lane));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float my_x     = v[i];
                float other_x  = __shfl_sync(0xffffffffu, my_x, partner);
                float my_cs    = cs_f[i];
                float other_cs = __shfl_sync(0xffffffffu, my_cs, partner);
                if (col_lane < 6)       v[i] = my_cs * my_x - other_cs * other_x;
                else if (col_lane < 12) v[i] = my_cs * other_x + other_cs * my_x;
                else                    v[i] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float my_x     = v[i];
                float other_x  = __shfl_xor_sync(0xffffffffu, my_x, HALF_LANES);
                float my_cs    = cs_f[i];
                float other_cs = __shfl_xor_sync(0xffffffffu, my_cs, HALF_LANES);

                float c_val = (col_lane < HALF_LANES) ? my_cs    : other_cs;
                float s_val = (col_lane < HALF_LANES) ? other_cs : my_cs;
                float x0    = (col_lane < HALF_LANES) ? my_x     : other_x;
                float x1    = (col_lane < HALF_LANES) ? other_x  : my_x;

                v[i] = (col_lane < HALF_LANES) ? (c_val * x0 - s_val * x1) : (s_val * x0 + c_val * x1);
            }
        }
    } else if (rope_mode == ROPE_SPLIT_PARTIAL_96) {
        if constexpr (D == 128) {
            const int lane = threadIdx.x & 31;
            const int partner = (lane & 16) | ((col_lane < 6) ? (col_lane + 6) : ((col_lane < 12) ? (col_lane - 6) : col_lane));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float my_x     = v[i];
                float other_x  = __shfl_sync(0xffffffffu, my_x, partner);
                float my_cs    = cs_f[i];
                float other_cs = __shfl_sync(0xffffffffu, my_cs, partner);
                if (col_lane < 6)       v[i] = my_cs * my_x - other_cs * other_x;
                else if (col_lane < 12) v[i] = my_cs * other_x + other_cs * my_x;
            }
        }
    } else { // ROPE_INTERLEAVED
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float xe = v[2 * p];
            float xo = v[2 * p + 1];
            float cv = cs_f[2 * p];
            float sv = cs_f[2 * p + 1];
            v[2 * p]     = has_d ? (cv * xe - sv * xo) : 0.0f;
            v[2 * p + 1] = has_d ? (sv * xe + cv * xo) : 0.0f;
        }
    }
}

__device__ __forceinline__ void apply_rope_lane16_inplace(
    float (&v)[8],
    const float* cs_row,
    int col_lane,
    int rope_mode)
{
    apply_rope_lane_inplace<128>(v, cs_row, col_lane, rope_mode);
}

// Orthonormal Fast Walsh-Hadamard Transform (WHT_64 / Q_96 = R_3 (x) H_32 / WHT_128 / WHT_256)
// in registers + sub-warp shuffles. Spreads extreme per-channel QKNorm outliers uniformly across
// all D channels with ZERO change to Q * K^T ((H q) . (H k) == q . k).
// Must be called unconditionally by all 32 warp lanes.
template <int D = 128>
__device__ __forceinline__ void apply_wht_lane_inplace(float (&v)[8], int col_lane) {
    static_assert(D == 64 || D == 96 || D == 128 || D == 256, "WHT supports D=64, 96, 128, 256");

    // 3 in-register butterfly stages (8-point WHT)
    {
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        float a4 = v[4] + v[5], a5 = v[4] - v[5];
        float a6 = v[6] + v[7], a7 = v[6] - v[7];

        float b0 = a0 + a2, b2 = a0 - a2;
        float b1 = a1 + a3, b3 = a1 - a3;
        float b4 = a4 + a6, b6 = a4 - a6;
        float b5 = a5 + a7, b7 = a5 - a7;

        v[0] = b0 + b4; v[4] = b0 - b4;
        v[1] = b1 + b5; v[5] = b1 - b5;
        v[2] = b2 + b6; v[6] = b2 - b6;
        v[3] = b3 + b7; v[7] = b3 - b7;
    }

    if constexpr (D == 96) {
        // Exact 96x96 Orthonormal Kronecker Transform Q_96 = R_3 (x) H_32 (R_3^T R_3 = I_3):
        //   1) 2 shuffle butterfly stages -> H_32 inside each 4-lane quad
        //   2) Rational 3x3 orthogonal Householder reflection R_3 = (1/3)*[[2,2,-1],[2,-1,2],[-1,2,2]] across quads 0,1,2
        #pragma unroll
        for (int mask = 1; mask < 4; mask <<= 1) {
            const bool upper = ((col_lane & mask) != 0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float mine  = v[i];
                float other = __shfl_xor_sync(0xffffffffu, mine, mask);
                v[i] = upper ? (other - mine) : (mine + other);
            }
        }
        const int lane   = threadIdx.x & 31;
        const int base_q = (lane & 16) | (col_lane & 3);
        const int q_id   = col_lane >> 2;
        constexpr float SCALE_96 = 0.17677669529663689f * (1.0f / 3.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float u0 = __shfl_sync(0xffffffffu, v[i], base_q);
            float u1 = __shfl_sync(0xffffffffu, v[i], base_q + 4);
            float u2 = __shfl_sync(0xffffffffu, v[i], base_q + 8);
            float out_v = 0.0f;
            if (q_id == 0)      out_v = (2.0f * u0 + 2.0f * u1 - u2) * SCALE_96;
            else if (q_id == 1) out_v = (2.0f * u0 - u1 + 2.0f * u2) * SCALE_96;
            else if (q_id == 2) out_v = (-u0 + 2.0f * u1 + 2.0f * u2) * SCALE_96;
            v[i] = out_v;
        }
    } else {
        constexpr int VEC_LANES = D / 8;
        constexpr float NORM = (D == 64) ? 0.125f : ((D == 128) ? 0.08838834764831845f : 0.0625f);
        #pragma unroll
        for (int mask = 1; mask < VEC_LANES; mask <<= 1) {
            const bool upper = ((col_lane & mask) != 0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float mine  = v[i];
                float other = __shfl_xor_sync(0xffffffffu, mine, mask);
                v[i] = upper ? (other - mine) : (mine + other);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] *= NORM;
        }
    }
}

template <int D = 128>
__device__ __forceinline__ const float* resolve_rope_cs_row(
    const float* cos_sin_base,
    int64_t b_idx,
    int32_t orig_s,
    int64_t h_idx,
    int64_t seq_len,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count,
    int64_t h_rope_start)
{
    if (cos_sin_base == nullptr || orig_s < 0 || orig_s >= seq_len) return nullptr;
    int64_t rel_s = static_cast<int64_t>(orig_s) - rope_seq_offset;
    if (rel_s < 0 || rel_s >= rope_seq_len) return nullptr;

    int64_t br = (b_rope_count > 1) ? b_idx : 0;
    int64_t hr = (h_rope_count > 1) ? (h_rope_start + h_idx) : 0;
    return cos_sin_base + ((br * rope_seq_len + rel_s) * h_rope_count + hr) * D;
}

// ============================================================================
// 2. Compact Coalesced FP32 Cos/Sin Packers (Run ONCE per diffusion pass / grid)
// ============================================================================

template <int D = 128>
__device__ __forceinline__ void apply_rope_lane_typed_inplace(
    float (&v)[8],
    const void* cos_sin_base,
    int cs_type_code,
    int64_t b_idx,
    int32_t orig_s,
    int64_t h_idx,
    int64_t seq_len,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count,
    int64_t h_rope_start,
    int col_lane,
    int rope_mode,
    bool lane_active)
{
    static_assert(D == 64 || D == 96 || D == 128 || D == 256, "RoPE supports D=64, 96, 128, 256");
    constexpr int HALF_LANES = (D == 96) ? 6 : (D / 16);
    const bool has_d = (D != 96) || (col_lane < 12);

    if (rope_mode == ROPE_NONE) return;

    int64_t row_elem_off = -1;
    if (has_d && lane_active && cos_sin_base != nullptr && orig_s >= 0 && orig_s < seq_len) {
        int64_t rel_s = static_cast<int64_t>(orig_s) - rope_seq_offset;
        if (rel_s >= 0 && rel_s < rope_seq_len) {
            int64_t br = (b_rope_count > 1) ? b_idx : 0;
            int64_t hr = (h_rope_count > 1) ? (h_rope_start + h_idx) : 0;
            row_elem_off = ((br * rope_seq_len + rel_s) * h_rope_count + hr) * D;
        }
    }

    float cs_f[8];
    if (row_elem_off >= 0) {
        if (cs_type_code == 0) {
            const __half* row_p = static_cast<const __half*>(cos_sin_base) + row_elem_off;
            Pack8<__half> cp = load_pack8_ldg(&reinterpret_cast<const Pack8<__half>*>(row_p)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) cs_f[i] = to_f32<__half>(cp.v[i]);
        } else if (cs_type_code == 1) {
            const __nv_bfloat16* row_p = static_cast<const __nv_bfloat16*>(cos_sin_base) + row_elem_off;
            Pack8<__nv_bfloat16> cp = load_pack8_ldg(&reinterpret_cast<const Pack8<__nv_bfloat16>*>(row_p)[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) cs_f[i] = to_f32<__nv_bfloat16>(cp.v[i]);
        } else {
            const float* row_p = static_cast<const float*>(cos_sin_base) + row_elem_off;
            const float4* cs_vec_ptr = reinterpret_cast<const float4*>(row_p);
            float4 c0 = __ldg(&cs_vec_ptr[col_lane * 2]);
            float4 c1 = __ldg(&cs_vec_ptr[col_lane * 2 + 1]);
            cs_f[0] = c0.x; cs_f[1] = c0.y; cs_f[2] = c0.z; cs_f[3] = c0.w;
            cs_f[4] = c1.x; cs_f[5] = c1.y; cs_f[6] = c1.z; cs_f[7] = c1.w;
        }
    } else {
        if (rope_mode == ROPE_SPLIT_HALF) {
            float fill_v = (has_d && col_lane < HALF_LANES) ? 1.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) cs_f[i] = fill_v;
        } else if (rope_mode == ROPE_SPLIT_PARTIAL_96) {
            float fill_v = (has_d && col_lane < 6) ? 1.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) cs_f[i] = fill_v;
        } else {
            float fill_c = has_d ? 1.0f : 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                cs_f[2 * p]     = fill_c;
                cs_f[2 * p + 1] = 0.0f;
            }
        }
    }

    if (rope_mode == ROPE_SPLIT_HALF) {
        if constexpr (D == 96) {
            const int lane = threadIdx.x & 31;
            const int partner = (lane & 16) | ((col_lane < 6) ? (col_lane + 6) : ((col_lane < 12) ? (col_lane - 6) : col_lane));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float my_x     = v[i];
                float other_x  = __shfl_sync(0xffffffffu, my_x, partner);
                float my_cs    = cs_f[i];
                float other_cs = __shfl_sync(0xffffffffu, my_cs, partner);
                if (col_lane < 6)       v[i] = my_cs * my_x - other_cs * other_x;
                else if (col_lane < 12) v[i] = my_cs * other_x + other_cs * my_x;
                else                    v[i] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float my_x     = v[i];
                float other_x  = __shfl_xor_sync(0xffffffffu, my_x, HALF_LANES);
                float my_cs    = cs_f[i];
                float other_cs = __shfl_xor_sync(0xffffffffu, my_cs, HALF_LANES);

                float c_val = (col_lane < HALF_LANES) ? my_cs    : other_cs;
                float s_val = (col_lane < HALF_LANES) ? other_cs : my_cs;
                float x0    = (col_lane < HALF_LANES) ? my_x     : other_x;
                float x1    = (col_lane < HALF_LANES) ? other_x  : my_x;

                v[i] = (col_lane < HALF_LANES) ? (c_val * x0 - s_val * x1) : (s_val * x0 + c_val * x1);
            }
        }
    } else if (rope_mode == ROPE_SPLIT_PARTIAL_96) {
        if constexpr (D == 128) {
            const int lane = threadIdx.x & 31;
            const int partner = (lane & 16) | ((col_lane < 6) ? (col_lane + 6) : ((col_lane < 12) ? (col_lane - 6) : col_lane));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float my_x     = v[i];
                float other_x  = __shfl_sync(0xffffffffu, my_x, partner);
                float my_cs    = cs_f[i];
                float other_cs = __shfl_sync(0xffffffffu, my_cs, partner);
                if (col_lane < 6)       v[i] = my_cs * my_x - other_cs * other_x;
                else if (col_lane < 12) v[i] = my_cs * other_x + other_cs * my_x;
            }
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float xe = v[2 * p];
            float xo = v[2 * p + 1];
            float cv = cs_f[2 * p];
            float sv = cs_f[2 * p + 1];
            v[2 * p]     = has_d ? (cv * xe - sv * xo) : 0.0f;
            v[2 * p + 1] = has_d ? (sv * xe + cv * xo) : 0.0f;
        }
    }
}

template <int D = 128>
__device__ __forceinline__ void apply_inv_rope_lane_inplace(
    float (&v)[8],
    const float* cs_row,
    int col_lane, // in [0 .. (D/8)-1]
    int rope_mode)
{
    static_assert(D == 64 || D == 128, "Inverse RoPE supports D=64 or D=128");
    constexpr int HALF_LANES = D / 16; // 8 for D=128, 4 for D=64

    if (rope_mode == ROPE_NONE) return;

    float cs_f[8];
    if (cs_row != nullptr) {
        const float4* cs_vec_ptr = reinterpret_cast<const float4*>(cs_row);
        float4 c0 = __ldg(&cs_vec_ptr[col_lane * 2]);
        float4 c1 = __ldg(&cs_vec_ptr[col_lane * 2 + 1]);
        cs_f[0] = c0.x; cs_f[1] = c0.y; cs_f[2] = c0.z; cs_f[3] = c0.w;
        cs_f[4] = c1.x; cs_f[5] = c1.y; cs_f[6] = c1.z; cs_f[7] = c1.w;
    } else {
        if (rope_mode == ROPE_SPLIT_HALF) {
            float fill_v = (col_lane < HALF_LANES) ? 1.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) cs_f[i] = fill_v;
        } else if (rope_mode == ROPE_SPLIT_PARTIAL_96) {
            float fill_v = (col_lane < 6) ? 1.0f : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) cs_f[i] = fill_v;
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                cs_f[2 * p]     = 1.0f;
                cs_f[2 * p + 1] = 0.0f;
            }
        }
    }

    if (rope_mode == ROPE_SPLIT_HALF) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float my_y     = v[i];
            float other_y  = __shfl_xor_sync(0xffffffffu, my_y, HALF_LANES);
            float my_cs    = cs_f[i];
            float other_cs = __shfl_xor_sync(0xffffffffu, my_cs, HALF_LANES);

            float c_val = (col_lane < HALF_LANES) ? my_cs    : other_cs;
            float s_val = (col_lane < HALF_LANES) ? other_cs : my_cs;
            float y0    = (col_lane < HALF_LANES) ? my_y     : other_y;
            float y1    = (col_lane < HALF_LANES) ? other_y  : my_y;

            v[i] = (col_lane < HALF_LANES) ? (c_val * y0 + s_val * y1) : (-s_val * y0 + c_val * y1);
        }
    } else if (rope_mode == ROPE_SPLIT_PARTIAL_96) {
        if constexpr (D == 128) {
            const int lane = threadIdx.x & 31;
            const int partner = (lane & 16) | ((col_lane < 6) ? (col_lane + 6) : ((col_lane < 12) ? (col_lane - 6) : col_lane));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float my_y     = v[i];
                float other_y  = __shfl_sync(0xffffffffu, my_y, partner);
                float my_cs    = cs_f[i];
                float other_cs = __shfl_sync(0xffffffffu, my_cs, partner);
                if (col_lane < 6)       v[i] =  my_cs * my_y + other_cs * other_y;
                else if (col_lane < 12) v[i] = -my_cs * other_y + other_cs * my_y;
            }
        }
    } else { // ROPE_INTERLEAVED
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float ye = v[2 * p];
            float yo = v[2 * p + 1];
            float cv = cs_f[2 * p];
            float sv = cs_f[2 * p + 1];
            v[2 * p]     =  cv * ye + sv * yo;
            v[2 * p + 1] = -sv * ye + cv * yo;
        }
    }
}

template <int D>
__device__ __forceinline__ void apply_wht_mma_acc_inplace(
    float (&acc)[D / 8][4],
    int tid4,
    float post_scale)
{
    static_assert(D == 64 || D == 128, "apply_wht_mma_acc_inplace supports D=64 or D=128");
    constexpr int DT_TILES = D / 8;
    constexpr float NORM = (D == 64) ? 0.125f : 0.08838834764831845f;
    const float eff_scale = post_scale * NORM;

    // Bit 0 (stride 1): intra-thread pair (0, 1) and (2, 3)
    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        float a0 = acc[dt][0], a1 = acc[dt][1];
        acc[dt][0] = a0 + a1;  acc[dt][1] = a0 - a1;
        float b0 = acc[dt][2], b1 = acc[dt][3];
        acc[dt][2] = b0 + b1;  acc[dt][3] = b0 - b1;
    }

    // Bit 1 (stride 2): quad lane xor 1
    const bool up1 = ((tid4 & 1) != 0);
    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float mine  = acc[dt][k];
            float other = __shfl_xor_sync(0xffffffffu, mine, 1);
            acc[dt][k]  = up1 ? (other - mine) : (mine + other);
        }
    }

    // Bit 2 (stride 4): quad lane xor 2
    const bool up2 = ((tid4 & 2) != 0);
    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float mine  = acc[dt][k];
            float other = __shfl_xor_sync(0xffffffffu, mine, 2);
            acc[dt][k]  = up2 ? (other - mine) : (mine + other);
        }
    }

    // Bits 3..log2(D)-1 (strides 8, 16, 32, [64]): intra-thread across `dt` tiles (0 shuffles!)
    #pragma unroll
    for (int step = 1; step < DT_TILES; step <<= 1) {
        #pragma unroll
        for (int dt = 0; dt < DT_TILES; ++dt) {
            if ((dt & step) == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float a = acc[dt][k];
                    float b = acc[dt + step][k];
                    acc[dt][k]        = a + b;
                    acc[dt + step][k] = a - b;
                }
            }
        }
    }

    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[dt][k] *= eff_scale;
        }
    }
}

__device__ __forceinline__ void atomic_add_f32x2(float* addr_even, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" :: "l"(addr_even), "f"(v0), "f"(v1) : "memory");
#else
    atomicAdd(addr_even,     v0);
    atomicAdd(addr_even + 1, v1);
#endif
}

} // namespace ray_attn
