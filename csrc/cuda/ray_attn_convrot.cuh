#pragma once

// ============================================================================
// Self-Contained Zero-Spill `INT8 ConvRot` (Kronecker Regular Hadamard)
// Activation/Weight Quantizer, Inverse Dequantizer, `__dp4a` Small-M GEMV,
// & Vectorized `W8A8` Tensor-Core Rescaling Epilogue Kernels
//
// Mathematical Contract (Bit-Compatible with `TensorWiseINT8Layout`):
//   - Base 4x4 Regular Orthogonal Hadamard (`R_4 = 0.5 * H_4_reg`, symmetric &
//     involutory `R_4^T = R_4`, `R_4^2 = I_4`):
//       H_4_reg = [[+1, +1, +1, -1],
//                  [+1, +1, -1, +1],
//                  [+1, -1, +1, +1],
//                  [-1, +1, +1, +1]]
//   - Supported `convrot_groupsize` (`G`):
//       * `G = 0`   (`convrot = false`): unrotated per-row INT8 quantization
//       * `G = 4`   : `R_4`
//       * `G = 16`  : `R_4 (x) R_4`
//       * `G = 32`  : `R_2 (x) R_16` (`R_2 = (1/sqrt(2)) [[1, 1], [1, -1]]`)
//       * `G = 64`  : `R_4 (x) R_4 (x) R_4`
//       * `G = 128` : `R_2 (x) R_64`
//       * `G = 256` : `R_4 (x) R_64`
//   - Row-wise dynamic INT8 quantization:
//       `scale[m] = max(amax_k |x_rot[m, k]| / 127.0f, 1e-30f)`
//       `q[m, k]  = clamp(rintf(x_rot[m, k] / scale[m]), -128, 127)`
//
// Strict Hardware Invariants:
//   1. Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   2. Pure warp-shuffle + register Kronecker-`H_4` butterfly (`0 B` rotation
//      SMEM, `32 B` warp-amax SMEM, `0 B` stack frame, `0 B` register spills).
// ============================================================================

#include "ray_attn_common.cuh"

#if !defined(RAY_CONVROT_TU_QUANT) && !defined(RAY_CONVROT_TU_GEMM_EPILOGUE)
#define RAY_CONVROT_TU_QUANT 1
#define RAY_CONVROT_TU_GEMM_EPILOGUE 1
#endif

namespace ray_attn {
namespace convrot_cu {

enum ConvRotDTypeCode : int {
    CR_DTYPE_FP16 = 0,
    CR_DTYPE_BF16 = 1,
    CR_DTYPE_FP32 = 2,
};

constexpr float CR_INV_SQRT2 = 0.70710678118654752440f;
constexpr float CR_SCALE_MIN = 1.0e-30f;

// ----------------------------------------------------------------------------
// Type Conversion & Vectorized Pack/Unpack Helpers
// ----------------------------------------------------------------------------

__device__ __forceinline__ float cr_bf16_bits_to_f32(uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ float cr_fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t cr_f32_to_bf16_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}

__device__ __forceinline__ uint16_t cr_f32_to_fp16_bits(float v) {
    return __half_as_ushort(__float2half(v));
}

__device__ __forceinline__ float cr_fp8_e4m3_bits_to_f32(uint8_t bits) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3);
    return __half2float(__ushort_as_half(hr.x));
}

__device__ __forceinline__ float cr_load_scalar_f32(const void* ptr, int64_t idx, int dtype_code) {
    if (dtype_code == CR_DTYPE_BF16) {
        return cr_bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    } else if (dtype_code == CR_DTYPE_FP16) {
        return cr_fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    } else {
        return __ldg(reinterpret_cast<const float*>(ptr) + idx);
    }
}

__device__ __forceinline__ void cr_store_scalar_from_f32(void* ptr, int64_t idx, float val, int dtype_code) {
    if (dtype_code == CR_DTYPE_BF16) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = cr_f32_to_bf16_bits(val);
    } else if (dtype_code == CR_DTYPE_FP16) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = cr_f32_to_fp16_bits(val);
    } else {
        reinterpret_cast<float*>(ptr)[idx] = val;
    }
}

__device__ __forceinline__ int8_t cr_quant_s8(float v_scaled) {
    float r = rintf(v_scaled);
    r = fminf(fmaxf(r, -128.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(r));
}

__device__ __forceinline__ uint32_t cr_pack4_s8(float v0, float v1, float v2, float v3, float inv_scale) {
    const uint32_t b0 = static_cast<uint8_t>(cr_quant_s8(v0 * inv_scale));
    const uint32_t b1 = static_cast<uint8_t>(cr_quant_s8(v1 * inv_scale));
    const uint32_t b2 = static_cast<uint8_t>(cr_quant_s8(v2 * inv_scale));
    const uint32_t b3 = static_cast<uint8_t>(cr_quant_s8(v3 * inv_scale));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Coalesced 8-element load (`[base_col .. base_col + 7]`) with tail safety
template <int DTypeCode>
__device__ __forceinline__ void cr_load8_f32(
    const void* __restrict__ row_ptr,
    int64_t base_col,
    int64_t cols,
    float (&v)[8])
{
    if (base_col + 8 <= cols) {
        if constexpr (DTypeCode == CR_DTYPE_BF16) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(reinterpret_cast<const uint16_t*>(row_ptr) + base_col);
            if ((addr & 15u) == 0u) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(addr));
                v[0] = cr_bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
                v[1] = cr_bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
                v[2] = cr_bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
                v[3] = cr_bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
                v[4] = cr_bf16_bits_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
                v[5] = cr_bf16_bits_to_f32(static_cast<uint16_t>(raw.z >> 16));
                v[6] = cr_bf16_bits_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
                v[7] = cr_bf16_bits_to_f32(static_cast<uint16_t>(raw.w >> 16));
                return;
            }
        } else if constexpr (DTypeCode == CR_DTYPE_FP16) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(reinterpret_cast<const uint16_t*>(row_ptr) + base_col);
            if ((addr & 15u) == 0u) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(addr));
                v[0] = cr_fp16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
                v[1] = cr_fp16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
                v[2] = cr_fp16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
                v[3] = cr_fp16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
                v[4] = cr_fp16_bits_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
                v[5] = cr_fp16_bits_to_f32(static_cast<uint16_t>(raw.z >> 16));
                v[6] = cr_fp16_bits_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
                v[7] = cr_fp16_bits_to_f32(static_cast<uint16_t>(raw.w >> 16));
                return;
            }
        } else {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(reinterpret_cast<const float*>(row_ptr) + base_col);
            if ((addr & 15u) == 0u) {
                const float4 a = __ldg(reinterpret_cast<const float4*>(addr));
                const float4 b = __ldg(reinterpret_cast<const float4*>(addr) + 1);
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
                v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
                return;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int64_t c = base_col + j;
        v[j] = (c < cols) ? cr_load_scalar_f32(row_ptr, c, DTypeCode) : 0.0f;
    }
}

__device__ __forceinline__ void cr_store8_s8(
    int8_t* __restrict__ q_row,
    int64_t base_col,
    int64_t cols,
    const float (&v)[8],
    float inv_scale)
{
    if (base_col + 8 <= cols) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(q_row + base_col);
        if ((addr & 7u) == 0u) {
            uint2 pack;
            pack.x = cr_pack4_s8(v[0], v[1], v[2], v[3], inv_scale);
            pack.y = cr_pack4_s8(v[4], v[5], v[6], v[7], inv_scale);
            *reinterpret_cast<uint2*>(addr) = pack;
            return;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int64_t c = base_col + j;
        if (c < cols) {
            q_row[c] = cr_quant_s8(v[j] * inv_scale);
        }
    }
}

// ----------------------------------------------------------------------------
// Warp-Shuffle Kronecker Regular Hadamard `R_G` (`G in {0, 4, 16, 32, 64, 128, 256}`)
//   1 warp (32 lanes) x 8 registers = 256 contiguous elements `[8*lane .. 8*lane+7]`.
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cr_reg_h4_inplace(float& x0, float& x1, float& x2, float& x3) {
    const float p01 = x0 + x1;
    const float d01 = x0 - x1;
    const float p23 = x2 + x3;
    const float d23 = x2 - x3;
    x0 = 0.5f * (p01 + d23);
    x1 = 0.5f * (p01 - d23);
    x2 = 0.5f * (d01 + p23);
    x3 = 0.5f * (p23 - d01);
}

__device__ __forceinline__ float cr_shfl_reg_h4(float x, int lane, int lane_stride) {
    const bool is_odd = ((lane / lane_stride) & 1) != 0;
    const float x_pair = __shfl_xor_sync(0xffffffffu, x, lane_stride);
    const float p = x + x_pair;
    const float q = is_odd ? (x_pair - x) : (x - x_pair);
    const float q_other = __shfl_xor_sync(0xffffffffu, q, 2 * lane_stride);
    return 0.5f * (is_odd ? (p - q_other) : (p + q_other));
}

template <int GroupSize>
__device__ __forceinline__ void cr_warp_convrot_256(float (&v)[8], int lane) {
    if constexpr (GroupSize <= 1) {
        return;
    } else {
        // Stage 1 (stride 1 elem): in-register 4-point Regular Hadamard (`G >= 4`)
        cr_reg_h4_inplace(v[0], v[1], v[2], v[3]);
        cr_reg_h4_inplace(v[4], v[5], v[6], v[7]);

        if constexpr (GroupSize >= 16) {
            // Stage 2 (stride 4 elems): across `(v[r], v[r+4])` of `lane` and `lane ^ 1`
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float p = v[r] + v[r + 4];
                const float q = v[r] - v[r + 4];
                const float q_other = __shfl_xor_sync(0xffffffffu, q, 1);
                v[r]     = 0.5f * (p + q_other);
                v[r + 4] = 0.5f * (p - q_other);
            }
        }

        if constexpr (GroupSize == 32) {
            // Radix-2 stage across stride 16 elems = 2 lanes (`(lane & 2)`)
            const bool second_half = (lane & 2) != 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float peer = __shfl_xor_sync(0xffffffffu, v[j], 2);
                v[j] = (second_half ? (peer - v[j]) : (v[j] + peer)) * CR_INV_SQRT2;
            }
        } else if constexpr (GroupSize >= 64) {
            // Stage 3 (stride 16 elems = 2 lanes): 4-point Regular Hadamard
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = cr_shfl_reg_h4(v[j], lane, 2);
            }

            if constexpr (GroupSize == 128) {
                // Radix-2 stage across stride 64 elems = 8 lanes (`(lane & 8)`)
                const bool second_half = (lane & 8) != 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float peer = __shfl_xor_sync(0xffffffffu, v[j], 8);
                    v[j] = (second_half ? (peer - v[j]) : (v[j] + peer)) * CR_INV_SQRT2;
                }
            } else if constexpr (GroupSize == 256) {
                // Stage 4 (stride 64 elems = 8 lanes): 4-point Regular Hadamard
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = cr_shfl_reg_h4(v[j], lane, 8);
                }
            }
        }
    }
}

template <int NumWarps>
__device__ __forceinline__ float cr_block_reduce_max(float val, float* s_warp_max) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask));
    }
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp_max[warp_id] = val;
    }
    __syncthreads();
    float blk_max = (threadIdx.x < NumWarps) ? s_warp_max[threadIdx.x] : 0.0f;
    if (warp_id == 0) {
        #pragma unroll
        for (int mask = (NumWarps >> 1); mask >= 1; mask >>= 1) {
            blk_max = fmaxf(blk_max, __shfl_xor_sync(0xffffffffu, blk_max, mask));
        }
        if (lane == 0) {
            s_warp_max[0] = blk_max;
        }
    }
    __syncthreads();
    return s_warp_max[0];
}

#if defined(RAY_CONVROT_TU_QUANT)

// ----------------------------------------------------------------------------
// 1A. Single-Pass Register-Resident ConvRot + Rowwise INT8 Quantizer (`K <= 8192`)
//     `NumWarps = 8` (`256` threads, `K <= 2048`) or `NumWarps = 16` (`512` threads,
//     `2048 < K <= 8192`, `MaxIters in {1, 2}` -> `<= 16` float regs, `0 B` spills!).
// ----------------------------------------------------------------------------

template <int DTypeCode, int GroupSize, int NumWarps, int MaxIters>
__global__ __launch_bounds__(NumWarps * 32) void convrot_quant_rowwise_reg_kernel(
    const void* __restrict__ x_in,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int64_t rows,
    int64_t cols)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    constexpr int COLS_PER_ITER = NumWarps * 256;
    __shared__ float s_warp_max[NumWarps];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    const size_t elem_bytes = (DTypeCode == CR_DTYPE_FP32) ? sizeof(float) : sizeof(uint16_t);
    const void* row_in = static_cast<const uint8_t*>(x_in) + static_cast<size_t>(row * cols) * elem_bytes;
    int8_t* row_q = q_out + row * cols;

    float reg_v[MaxIters][8];
    float local_amax = 0.0f;

    #pragma unroll
    for (int it = 0; it < MaxIters; ++it) {
        const int64_t warp_col0 = static_cast<int64_t>(it * COLS_PER_ITER + warp_id * 256);
        const int64_t base_col = warp_col0 + static_cast<int64_t>(lane * 8);
        if (warp_col0 < cols) {
            cr_load8_f32<DTypeCode>(row_in, base_col, cols, reg_v[it]);
            cr_warp_convrot_256<GroupSize>(reg_v[it], lane);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (base_col + j < cols) {
                    local_amax = fmaxf(local_amax, fabsf(reg_v[it][j]));
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                reg_v[it][j] = 0.0f;
            }
        }
    }

    const float row_amax = cr_block_reduce_max<NumWarps>(local_amax, s_warp_max);
    const float scale = fmaxf(row_amax / 127.0f, CR_SCALE_MIN);
    const float inv_scale = (row_amax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (threadIdx.x == 0) {
        scale_out[row] = scale;
    }

    #pragma unroll
    for (int it = 0; it < MaxIters; ++it) {
        const int64_t base_col = static_cast<int64_t>(it * COLS_PER_ITER + warp_id * 256 + lane * 8);
        if (base_col < cols) {
            cr_store8_s8(row_q, base_col, cols, reg_v[it], inv_scale);
        }
    }
}

// ----------------------------------------------------------------------------
// 1B. Streaming L2-Resident 2-Pass ConvRot + Rowwise INT8 Quantizer (`K > 8192`)
//     Zero intermediate HBM scratch buffers, `32 B` SMEM, `< 36` registers.
// ----------------------------------------------------------------------------

template <int DTypeCode, int GroupSize>
__global__ __launch_bounds__(256) void convrot_quant_rowwise_stream_kernel(
    const void* __restrict__ x_in,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int64_t rows,
    int64_t cols)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    __shared__ float s_warp_max[8];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    const size_t elem_bytes = (DTypeCode == CR_DTYPE_FP32) ? sizeof(float) : sizeof(uint16_t);
    const void* row_in = static_cast<const uint8_t*>(x_in) + static_cast<size_t>(row * cols) * elem_bytes;
    int8_t* row_q = q_out + row * cols;

    float local_amax = 0.0f;
    for (int64_t tile0 = 0; tile0 < cols; tile0 += 2048) {
        const int64_t warp_col0 = tile0 + static_cast<int64_t>(warp_id * 256);
        if (warp_col0 < cols) {
            const int64_t base_col = warp_col0 + static_cast<int64_t>(lane * 8);
            float v[8];
            cr_load8_f32<DTypeCode>(row_in, base_col, cols, v);
            cr_warp_convrot_256<GroupSize>(v, lane);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (base_col + j < cols) {
                    local_amax = fmaxf(local_amax, fabsf(v[j]));
                }
            }
        }
    }

    const float row_amax = cr_block_reduce_max<8>(local_amax, s_warp_max);
    const float scale = fmaxf(row_amax / 127.0f, CR_SCALE_MIN);
    const float inv_scale = (row_amax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (threadIdx.x == 0) {
        scale_out[row] = scale;
    }

    for (int64_t tile0 = 0; tile0 < cols; tile0 += 2048) {
        const int64_t warp_col0 = tile0 + static_cast<int64_t>(warp_id * 256);
        if (warp_col0 < cols) {
            const int64_t base_col = warp_col0 + static_cast<int64_t>(lane * 8);
            float v[8];
            cr_load8_f32<DTypeCode>(row_in, base_col, cols, v);
            cr_warp_convrot_256<GroupSize>(v, lane);
            cr_store8_s8(row_q, base_col, cols, v, inv_scale);
        }
    }
}

// ----------------------------------------------------------------------------
// 1C. Fused Post-Attention Stage-C (`FP8 E4M3 [M, H, D]` + `FP32 [M, H]` Scale)
//     -> 1-Pass Kronecker-`H_4` ConvRot + Row-Wise `INT8` Quantizer (`0` BF16 HBM!)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cr_load8_stage_c_f32(
    const uint8_t* __restrict__ fp8_row,
    const float* __restrict__ sc_row,
    int64_t base_col,
    int64_t cols,
    int head_dim,
    float (&v)[8])
{
    if (base_col + 8 <= cols && (head_dim & 7) == 0) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(fp8_row + base_col);
        const uint32_t h_idx = static_cast<uint32_t>(base_col) / static_cast<uint32_t>(head_dim);
        const float sh = __ldg(sc_row + h_idx);
        if ((addr & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(addr));
            v[0] = cr_fp8_e4m3_bits_to_f32(static_cast<uint8_t>(raw.x & 0xFFu)) * sh;
            v[1] = cr_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw.x >> 8) & 0xFFu)) * sh;
            v[2] = cr_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw.x >> 16) & 0xFFu)) * sh;
            v[3] = cr_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw.x >> 24) & 0xFFu)) * sh;
            v[4] = cr_fp8_e4m3_bits_to_f32(static_cast<uint8_t>(raw.y & 0xFFu)) * sh;
            v[5] = cr_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw.y >> 8) & 0xFFu)) * sh;
            v[6] = cr_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw.y >> 16) & 0xFFu)) * sh;
            v[7] = cr_fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw.y >> 24) & 0xFFu)) * sh;
            return;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int64_t c = base_col + j;
        if (c < cols) {
            const uint32_t h = static_cast<uint32_t>(c) / static_cast<uint32_t>(head_dim);
            v[j] = cr_fp8_e4m3_bits_to_f32(__ldg(fp8_row + c)) * __ldg(sc_row + h);
        } else {
            v[j] = 0.0f;
        }
    }
}

template <int GroupSize, int NumWarps, int MaxIters>
__global__ __launch_bounds__(NumWarps * 32, 2) void convrot_stage_c_quant_reg_kernel(
    const uint8_t* __restrict__ stage_c_fp8,
    const float* __restrict__ stage_c_scale,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    constexpr int COLS_PER_ITER = NumWarps * 256;
    __shared__ float s_warp_max[NumWarps];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const uint8_t* row_fp8 = stage_c_fp8 + row * cols;
    const float* row_sc = stage_c_scale + row * num_heads;
    int8_t* row_q = q_out + row * cols;

    float v0[8];
    float v1[8];
    float local_amax = 0.0f;

    {
        const int64_t warp_col0 = static_cast<int64_t>(warp_id * 256);
        const int64_t base_col = warp_col0 + static_cast<int64_t>(lane * 8);
        if (warp_col0 < cols) {
            cr_load8_stage_c_f32(row_fp8, row_sc, base_col, cols, head_dim, v0);
            cr_warp_convrot_256<GroupSize>(v0, lane);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (base_col + j < cols) {
                    local_amax = fmaxf(local_amax, fabsf(v0[j]));
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v0[j] = 0.0f;
        }
    }

    if constexpr (MaxIters >= 2) {
        const int64_t warp_col0 = static_cast<int64_t>(COLS_PER_ITER + warp_id * 256);
        const int64_t base_col = warp_col0 + static_cast<int64_t>(lane * 8);
        if (warp_col0 < cols) {
            cr_load8_stage_c_f32(row_fp8, row_sc, base_col, cols, head_dim, v1);
            cr_warp_convrot_256<GroupSize>(v1, lane);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (base_col + j < cols) {
                    local_amax = fmaxf(local_amax, fabsf(v1[j]));
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v1[j] = 0.0f;
        }
    }

    const float row_amax = cr_block_reduce_max<NumWarps>(local_amax, s_warp_max);
    const float scale = fmaxf(row_amax / 127.0f, CR_SCALE_MIN);
    const float inv_scale = (row_amax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (threadIdx.x == 0) {
        scale_out[row] = scale;
    }

    {
        const int64_t base_col = static_cast<int64_t>(warp_id * 256 + lane * 8);
        if (base_col < cols) {
            cr_store8_s8(row_q, base_col, cols, v0, inv_scale);
        }
    }
    if constexpr (MaxIters >= 2) {
        const int64_t base_col = static_cast<int64_t>(COLS_PER_ITER + warp_id * 256 + lane * 8);
        if (base_col < cols) {
            cr_store8_s8(row_q, base_col, cols, v1, inv_scale);
        }
    }
}

template <int GroupSize>
__global__ __launch_bounds__(256) void convrot_stage_c_quant_stream_kernel(
    const uint8_t* __restrict__ stage_c_fp8,
    const float* __restrict__ stage_c_scale,
    int8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    __shared__ float s_warp_max[8];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const uint8_t* row_fp8 = stage_c_fp8 + row * cols;
    const float* row_sc = stage_c_scale + row * num_heads;
    int8_t* row_q = q_out + row * cols;

    float local_amax = 0.0f;
    for (int64_t tile0 = 0; tile0 < cols; tile0 += 2048) {
        const int64_t warp_col0 = tile0 + static_cast<int64_t>(warp_id * 256);
        if (warp_col0 < cols) {
            const int64_t base_col = warp_col0 + static_cast<int64_t>(lane * 8);
            float v[8];
            cr_load8_stage_c_f32(row_fp8, row_sc, base_col, cols, head_dim, v);
            cr_warp_convrot_256<GroupSize>(v, lane);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (base_col + j < cols) {
                    local_amax = fmaxf(local_amax, fabsf(v[j]));
                }
            }
        }
    }

    const float row_amax = cr_block_reduce_max<8>(local_amax, s_warp_max);
    const float scale = fmaxf(row_amax / 127.0f, CR_SCALE_MIN);
    const float inv_scale = (row_amax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (threadIdx.x == 0) {
        scale_out[row] = scale;
    }

    for (int64_t tile0 = 0; tile0 < cols; tile0 += 2048) {
        const int64_t warp_col0 = tile0 + static_cast<int64_t>(warp_id * 256);
        if (warp_col0 < cols) {
            const int64_t base_col = warp_col0 + static_cast<int64_t>(lane * 8);
            float v[8];
            cr_load8_stage_c_f32(row_fp8, row_sc, base_col, cols, head_dim, v);
            cr_warp_convrot_256<GroupSize>(v, lane);
            cr_store8_s8(row_q, base_col, cols, v, inv_scale);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Inverse ConvRot Weight Dequantizer (`INT8 -> BF16 / FP16 / FP32`)
//    Applies `(q[n, k] * w_scale[n_or_0]) @ R_G` in 1 zero-SMEM warp pass.
// ----------------------------------------------------------------------------

template <int OutDTypeCode, int GroupSize>
__global__ __launch_bounds__(256) void convrot_dequant_weight_kernel(
    const int8_t* __restrict__ qweight,
    const float* __restrict__ w_scale,
    bool scale_per_row,
    void* __restrict__ out_ptr,
    int64_t rows,
    int64_t cols)
{
    const int warp_global = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int tiles_per_row = static_cast<int>((cols + 255) / 256);
    const int64_t total_tiles = rows * static_cast<int64_t>(tiles_per_row);
    if (static_cast<int64_t>(warp_global) >= total_tiles) return;

    const int64_t row = static_cast<int64_t>(warp_global) / tiles_per_row;
    const int tile_idx = static_cast<int>(static_cast<int64_t>(warp_global) % tiles_per_row);
    const int lane = threadIdx.x & 31;
    const int64_t base_col = static_cast<int64_t>(tile_idx) * 256 + static_cast<int64_t>(lane * 8);

    const float s = __ldg(scale_per_row ? (w_scale + row) : w_scale);
    const int8_t* q_row = qweight + row * cols;

    float v[8];
    if (base_col + 8 <= cols && ((reinterpret_cast<uintptr_t>(q_row + base_col) & 7u) == 0u)) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(q_row + base_col));
        v[0] = static_cast<float>(static_cast<int8_t>(raw.x & 0xFFu)) * s;
        v[1] = static_cast<float>(static_cast<int8_t>((raw.x >> 8) & 0xFFu)) * s;
        v[2] = static_cast<float>(static_cast<int8_t>((raw.x >> 16) & 0xFFu)) * s;
        v[3] = static_cast<float>(static_cast<int8_t>((raw.x >> 24) & 0xFFu)) * s;
        v[4] = static_cast<float>(static_cast<int8_t>(raw.y & 0xFFu)) * s;
        v[5] = static_cast<float>(static_cast<int8_t>((raw.y >> 8) & 0xFFu)) * s;
        v[6] = static_cast<float>(static_cast<int8_t>((raw.y >> 16) & 0xFFu)) * s;
        v[7] = static_cast<float>(static_cast<int8_t>((raw.y >> 24) & 0xFFu)) * s;
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t c = base_col + j;
            v[j] = (c < cols) ? (static_cast<float>(__ldg(q_row + c)) * s) : 0.0f;
        }
    }

    cr_warp_convrot_256<GroupSize>(v, lane);

    if (base_col >= cols) return;
    if (base_col + 8 <= cols) {
        if constexpr (OutDTypeCode == CR_DTYPE_BF16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(out_ptr) + row * cols + base_col;
            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                uint4 pack;
                pack.x = static_cast<uint32_t>(cr_f32_to_bf16_bits(v[0])) | (static_cast<uint32_t>(cr_f32_to_bf16_bits(v[1])) << 16);
                pack.y = static_cast<uint32_t>(cr_f32_to_bf16_bits(v[2])) | (static_cast<uint32_t>(cr_f32_to_bf16_bits(v[3])) << 16);
                pack.z = static_cast<uint32_t>(cr_f32_to_bf16_bits(v[4])) | (static_cast<uint32_t>(cr_f32_to_bf16_bits(v[5])) << 16);
                pack.w = static_cast<uint32_t>(cr_f32_to_bf16_bits(v[6])) | (static_cast<uint32_t>(cr_f32_to_bf16_bits(v[7])) << 16);
                *reinterpret_cast<uint4*>(dst) = pack;
                return;
            }
        } else if constexpr (OutDTypeCode == CR_DTYPE_FP16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(out_ptr) + row * cols + base_col;
            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                uint4 pack;
                pack.x = static_cast<uint32_t>(cr_f32_to_fp16_bits(v[0])) | (static_cast<uint32_t>(cr_f32_to_fp16_bits(v[1])) << 16);
                pack.y = static_cast<uint32_t>(cr_f32_to_fp16_bits(v[2])) | (static_cast<uint32_t>(cr_f32_to_fp16_bits(v[3])) << 16);
                pack.z = static_cast<uint32_t>(cr_f32_to_fp16_bits(v[4])) | (static_cast<uint32_t>(cr_f32_to_fp16_bits(v[5])) << 16);
                pack.w = static_cast<uint32_t>(cr_f32_to_fp16_bits(v[6])) | (static_cast<uint32_t>(cr_f32_to_fp16_bits(v[7])) << 16);
                *reinterpret_cast<uint4*>(dst) = pack;
                return;
            }
        } else {
            float* dst = reinterpret_cast<float*>(out_ptr) + row * cols + base_col;
            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
                *(reinterpret_cast<float4*>(dst) + 1) = make_float4(v[4], v[5], v[6], v[7]);
                return;
            }
        }
    }

    const int64_t row_off = row * cols;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int64_t c = base_col + j;
        if (c < cols) {
            cr_store_scalar_from_f32(out_ptr, row_off + c, v[j], OutDTypeCode);
        }
    }
}

// ----------------------------------------------------------------------------
// 2C. Zero-Spill Tensor-Wise `INT8` Quantizer (`per_channel = false`)
//     Deterministic CTA reduction + IEEE-754 `uint32` `atomicMax` (`0 B` workspace).
// ----------------------------------------------------------------------------

template <int DTypeCode>
__global__ __launch_bounds__(256, 4) void convrot_tensor_amax_atomic_kernel(
    const void* __restrict__ x_in,
    uint32_t* __restrict__ amax_bits_out,
    int64_t total_elems)
{
    const int tid = static_cast<int>(threadIdx.x);
    float local_max = 0.0f;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u);

    if (aligned16 && total_elems >= 8) {
        if constexpr (DTypeCode == CR_DTYPE_FP16 || DTypeCode == CR_DTYPE_BF16) {
            const int64_t vec8 = total_elems >> 3;
            const uint4* in_u4 = reinterpret_cast<const uint4*>(x_in);
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid;
                 i < vec8;
                 i += static_cast<int64_t>(gridDim.x) * 256)
            {
                const uint4 u = __ldg(in_u4 + i);
                if constexpr (DTypeCode == CR_DTYPE_BF16) {
                    local_max = fmaxf(local_max, fabsf(cr_bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu))));
                    local_max = fmaxf(local_max, fabsf(cr_bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16))));
                    local_max = fmaxf(local_max, fabsf(cr_bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu))));
                    local_max = fmaxf(local_max, fabsf(cr_bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16))));
                    local_max = fmaxf(local_max, fabsf(cr_bf16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu))));
                    local_max = fmaxf(local_max, fabsf(cr_bf16_bits_to_f32(static_cast<uint16_t>(u.z >> 16))));
                    local_max = fmaxf(local_max, fabsf(cr_bf16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu))));
                    local_max = fmaxf(local_max, fabsf(cr_bf16_bits_to_f32(static_cast<uint16_t>(u.w >> 16))));
                } else {
                    local_max = fmaxf(local_max, fabsf(cr_fp16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu))));
                    local_max = fmaxf(local_max, fabsf(cr_fp16_bits_to_f32(static_cast<uint16_t>(u.x >> 16))));
                    local_max = fmaxf(local_max, fabsf(cr_fp16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu))));
                    local_max = fmaxf(local_max, fabsf(cr_fp16_bits_to_f32(static_cast<uint16_t>(u.y >> 16))));
                    local_max = fmaxf(local_max, fabsf(cr_fp16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu))));
                    local_max = fmaxf(local_max, fabsf(cr_fp16_bits_to_f32(static_cast<uint16_t>(u.z >> 16))));
                    local_max = fmaxf(local_max, fabsf(cr_fp16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu))));
                    local_max = fmaxf(local_max, fabsf(cr_fp16_bits_to_f32(static_cast<uint16_t>(u.w >> 16))));
                }
            }
            for (int64_t idx = (vec8 << 3) + static_cast<int64_t>(blockIdx.x) * 256 + tid;
                 idx < total_elems;
                 idx += static_cast<int64_t>(gridDim.x) * 256)
            {
                local_max = fmaxf(local_max, fabsf(cr_load_scalar_f32(x_in, idx, DTypeCode)));
            }
        } else {
            const int64_t vec4 = total_elems >> 2;
            const float4* in_f4 = reinterpret_cast<const float4*>(x_in);
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid;
                 i < vec4;
                 i += static_cast<int64_t>(gridDim.x) * 256)
            {
                const float4 v = __ldg(in_f4 + i);
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            for (int64_t idx = (vec4 << 2) + static_cast<int64_t>(blockIdx.x) * 256 + tid;
                 idx < total_elems;
                 idx += static_cast<int64_t>(gridDim.x) * 256)
            {
                local_max = fmaxf(local_max, fabsf(reinterpret_cast<const float*>(x_in)[idx]));
            }
        }
    } else {
        for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + tid;
             idx < total_elems;
             idx += static_cast<int64_t>(gridDim.x) * 256)
        {
            local_max = fmaxf(local_max, fabsf(cr_load_scalar_f32(x_in, idx, DTypeCode)));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, mask));
    }
    __shared__ float s_warp[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        float bmax = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
        }
        if (lane == 0 && bmax > 0.0f) {
            atomicMax(amax_bits_out, __float_as_uint(bmax));
        }
    }
}

__global__ __launch_bounds__(32) void convrot_finalize_tensor_scale_kernel(
    float* __restrict__ scale_out,
    const float* __restrict__ ext_scale)
{
    if (threadIdx.x == 0) {
        if (ext_scale != nullptr) {
            scale_out[0] = fmaxf(__ldg(ext_scale), CR_SCALE_MIN);
        } else {
            const uint32_t bits = *reinterpret_cast<const uint32_t*>(scale_out);
            const float amax = __uint_as_float(bits);
            scale_out[0] = fmaxf(__fdiv_rn(amax, 127.0f), CR_SCALE_MIN);
        }
    }
}

template <int DTypeCode>
__global__ __launch_bounds__(256, 4) void convrot_quant_tensorwise_s8_kernel(
    const void* __restrict__ x_in,
    const float* __restrict__ scale_ptr,
    int8_t* __restrict__ q_out,
    int64_t total_elems)
{
    const float s = __ldg(scale_ptr);
    const float inv_s = (s > 0.0f) ? __frcp_rn(s) : 0.0f;
    const bool aligned = ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(q_out) & 7u) == 0u);
    const int64_t vec8 = aligned ? (total_elems >> 3) : 0;

    for (int64_t v_idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         v_idx < vec8;
         v_idx += static_cast<int64_t>(gridDim.x) * 256)
    {
        float f0, f1, f2, f3, f4, f5, f6, f7;
        if constexpr (DTypeCode == CR_DTYPE_BF16) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(x_in) + v_idx);
            f0 = cr_bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
            f1 = cr_bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16));
            f2 = cr_bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
            f3 = cr_bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16));
            f4 = cr_bf16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
            f5 = cr_bf16_bits_to_f32(static_cast<uint16_t>(u.z >> 16));
            f6 = cr_bf16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
            f7 = cr_bf16_bits_to_f32(static_cast<uint16_t>(u.w >> 16));
        } else if constexpr (DTypeCode == CR_DTYPE_FP16) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(x_in) + v_idx);
            f0 = cr_fp16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
            f1 = cr_fp16_bits_to_f32(static_cast<uint16_t>(u.x >> 16));
            f2 = cr_fp16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
            f3 = cr_fp16_bits_to_f32(static_cast<uint16_t>(u.y >> 16));
            f4 = cr_fp16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
            f5 = cr_fp16_bits_to_f32(static_cast<uint16_t>(u.z >> 16));
            f6 = cr_fp16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
            f7 = cr_fp16_bits_to_f32(static_cast<uint16_t>(u.w >> 16));
        } else {
            const float4* in_f4 = reinterpret_cast<const float4*>(x_in);
            const float4 a = __ldg(in_f4 + v_idx * 2);
            const float4 b = __ldg(in_f4 + v_idx * 2 + 1);
            f0 = a.x; f1 = a.y; f2 = a.z; f3 = a.w;
            f4 = b.x; f5 = b.y; f6 = b.z; f7 = b.w;
        }
        reinterpret_cast<uint2*>(q_out)[v_idx] = make_uint2(
            cr_pack4_s8(f0, f1, f2, f3, inv_s),
            cr_pack4_s8(f4, f5, f6, f7, inv_s)
        );
    }

    for (int64_t idx = (vec8 << 3) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * 256)
    {
        q_out[idx] = cr_quant_s8(cr_load_scalar_f32(x_in, idx, DTypeCode) * inv_s);
    }
}

#endif // defined(RAY_CONVROT_TU_QUANT)

#if defined(RAY_CONVROT_TU_GEMM_EPILOGUE)

// ----------------------------------------------------------------------------
// 3. Vectorized `int4` `W8A8` Rescaling + Bias Epilogue (`mm_i32 -> BF16/FP16/FP32`)
// ----------------------------------------------------------------------------

template <int OutDTypeCode>
__global__ __launch_bounds__(256) void convrot_int8_rescale_epilogue_kernel(
    const int32_t* __restrict__ mm_i32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    bool w_scale_per_col,
    const void* __restrict__ bias_ptr,
    int bias_type_code,
    void* __restrict__ out_ptr,
    int64_t rows,
    int64_t cols)
{
    const int64_t vec_cols = (cols + 3) >> 2;
    const int64_t total_vecs = rows * vec_cols;
    for (int64_t vid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vid < total_vecs;
         vid += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int64_t r = vid / vec_cols;
        const int64_t c0 = (vid - r * vec_cols) << 2;
        const float sx = __ldg(x_scale + r);
        const int64_t base = r * cols + c0;

        if (c0 + 4 <= cols && ((cols & 3) == 0)) {
            const int4 acc = __ldg(reinterpret_cast<const int4*>(mm_i32 + base));
            float ws0, ws1, ws2, ws3;
            if (w_scale_per_col) {
                const float4 wv = __ldg(reinterpret_cast<const float4*>(w_scale + c0));
                ws0 = wv.x; ws1 = wv.y; ws2 = wv.z; ws3 = wv.w;
            } else {
                ws0 = ws1 = ws2 = ws3 = __ldg(w_scale);
            }
            float y0 = static_cast<float>(acc.x) * (sx * ws0);
            float y1 = static_cast<float>(acc.y) * (sx * ws1);
            float y2 = static_cast<float>(acc.z) * (sx * ws2);
            float y3 = static_cast<float>(acc.w) * (sx * ws3);
            if (bias_ptr != nullptr) {
                y0 += cr_load_scalar_f32(bias_ptr, c0 + 0, bias_type_code);
                y1 += cr_load_scalar_f32(bias_ptr, c0 + 1, bias_type_code);
                y2 += cr_load_scalar_f32(bias_ptr, c0 + 2, bias_type_code);
                y3 += cr_load_scalar_f32(bias_ptr, c0 + 3, bias_type_code);
            }
            if constexpr (OutDTypeCode == CR_DTYPE_BF16) {
                uint2 pack;
                pack.x = static_cast<uint32_t>(cr_f32_to_bf16_bits(y0)) | (static_cast<uint32_t>(cr_f32_to_bf16_bits(y1)) << 16);
                pack.y = static_cast<uint32_t>(cr_f32_to_bf16_bits(y2)) | (static_cast<uint32_t>(cr_f32_to_bf16_bits(y3)) << 16);
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(out_ptr) + base) = pack;
            } else if constexpr (OutDTypeCode == CR_DTYPE_FP16) {
                uint2 pack;
                pack.x = static_cast<uint32_t>(cr_f32_to_fp16_bits(y0)) | (static_cast<uint32_t>(cr_f32_to_fp16_bits(y1)) << 16);
                pack.y = static_cast<uint32_t>(cr_f32_to_fp16_bits(y2)) | (static_cast<uint32_t>(cr_f32_to_fp16_bits(y3)) << 16);
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(out_ptr) + base) = pack;
            } else {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + base) = make_float4(y0, y1, y2, y3);
            }
        } else {
            const float ws_scalar = w_scale_per_col ? 0.0f : __ldg(w_scale);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = c0 + j;
                if (c < cols) {
                    const float ws = w_scale_per_col ? __ldg(w_scale + c) : ws_scalar;
                    float y = static_cast<float>(__ldg(mm_i32 + r * cols + c)) * (sx * ws);
                    if (bias_ptr != nullptr) {
                        y += cr_load_scalar_f32(bias_ptr, c, bias_type_code);
                    }
                    cr_store_scalar_from_f32(out_ptr, r * cols + c, y, OutDTypeCode);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4A. Hardware `__dp4a` Small-M (`M <= 16`) / Unaligned `W8A8` GEMV + Epilogue
//     8 warps/CTA (256 threads); caches `x_q` in SMEM for `M == 1` (`adaLN`)
//     and streams `w_q` via `.cs` 128-bit loads for `1,500+ GB/s` GDDR7 throughput.
// ----------------------------------------------------------------------------

__device__ __forceinline__ int4 cr_ld_cs_int4(const int4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int4 raw;
    asm volatile(
        "ld.global.cs.v4.s32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
        : "l"(ptr)
    );
    return raw;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ int cr_load_pack4_s8_unaligned(const int8_t* p, int64_t rem) {
    if (rem >= 4 && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
        return __ldg(reinterpret_cast<const int*>(p));
    }
    uint32_t u = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < rem) {
            u |= static_cast<uint32_t>(static_cast<uint8_t>(__ldg(p + i))) << (8 * i);
        }
    }
    return static_cast<int>(u);
}

template <int OutDTypeCode>
__global__ __launch_bounds__(256, 2) void convrot_int8_gemv_dequant_kernel(
    const int8_t* __restrict__ x_q,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    bool w_scale_per_row,
    const void* __restrict__ bias_ptr,
    int bias_type_code,
    void* __restrict__ out_ptr,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim)
{
    extern __shared__ int4 s_xq_v16[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * 4;
    if (m0 >= m_rows) return;

    const bool aligned16 = ((k_dim & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(w_q) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x_q) & 15u) == 0u);
    const bool smem_m1 = (m_rows == 1) && aligned16 && (k_dim <= 32768);

    if (smem_m1) {
        const int64_t k_vec16 = k_dim >> 4;
        const int4* x0_g = reinterpret_cast<const int4*>(x_q);
        for (int64_t i = threadIdx.x; i < k_vec16; i += 256) {
            s_xq_v16[i] = __ldg(x0_g + i);
        }
        __syncthreads();
    }

    if (n >= n_cols) return;

    const int8_t* w_row = w_q + n * k_dim;
    const int m_valid = static_cast<int>(min(static_cast<int64_t>(4), m_rows - m0));

    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    if (smem_m1) {
        const int64_t k_vec16 = k_dim >> 4;
        const int4* w_v16 = reinterpret_cast<const int4*>(w_row);
        int64_t kv = lane;
        for (; kv + 32 < k_vec16; kv += 64) {
            const int4 wv_a = cr_ld_cs_int4(w_v16 + kv);
            const int4 wv_b = cr_ld_cs_int4(w_v16 + kv + 32);
            const int4 xv_a = s_xq_v16[kv];
            const int4 xv_b = s_xq_v16[kv + 32];
            acc0 = __dp4a(xv_a.x, wv_a.x, acc0);
            acc0 = __dp4a(xv_a.y, wv_a.y, acc0);
            acc0 = __dp4a(xv_a.z, wv_a.z, acc0);
            acc0 = __dp4a(xv_a.w, wv_a.w, acc0);
            acc0 = __dp4a(xv_b.x, wv_b.x, acc0);
            acc0 = __dp4a(xv_b.y, wv_b.y, acc0);
            acc0 = __dp4a(xv_b.z, wv_b.z, acc0);
            acc0 = __dp4a(xv_b.w, wv_b.w, acc0);
        }
        if (kv < k_vec16) {
            const int4 wv = cr_ld_cs_int4(w_v16 + kv);
            const int4 xv = s_xq_v16[kv];
            acc0 = __dp4a(xv.x, wv.x, acc0);
            acc0 = __dp4a(xv.y, wv.y, acc0);
            acc0 = __dp4a(xv.z, wv.z, acc0);
            acc0 = __dp4a(xv.w, wv.w, acc0);
        }
    } else if (aligned16) {
        const int64_t k_vec16 = k_dim >> 4;
        const int4* w_v16 = reinterpret_cast<const int4*>(w_row);
        const int4* x0_v16 = reinterpret_cast<const int4*>(x_q + (m0 + 0) * k_dim);
        const int4* x1_v16 = (m_valid > 1) ? reinterpret_cast<const int4*>(x_q + (m0 + 1) * k_dim) : x0_v16;
        const int4* x2_v16 = (m_valid > 2) ? reinterpret_cast<const int4*>(x_q + (m0 + 2) * k_dim) : x0_v16;
        const int4* x3_v16 = (m_valid > 3) ? reinterpret_cast<const int4*>(x_q + (m0 + 3) * k_dim) : x0_v16;

        for (int64_t kv = lane; kv < k_vec16; kv += 32) {
            const int4 wv = cr_ld_cs_int4(w_v16 + kv);
            const int4 xv0 = __ldg(x0_v16 + kv);
            acc0 = __dp4a(xv0.x, wv.x, acc0);
            acc0 = __dp4a(xv0.y, wv.y, acc0);
            acc0 = __dp4a(xv0.z, wv.z, acc0);
            acc0 = __dp4a(xv0.w, wv.w, acc0);
            if (m_valid > 1) {
                const int4 xv1 = __ldg(x1_v16 + kv);
                acc1 = __dp4a(xv1.x, wv.x, acc1);
                acc1 = __dp4a(xv1.y, wv.y, acc1);
                acc1 = __dp4a(xv1.z, wv.z, acc1);
                acc1 = __dp4a(xv1.w, wv.w, acc1);
            }
            if (m_valid > 2) {
                const int4 xv2 = __ldg(x2_v16 + kv);
                acc2 = __dp4a(xv2.x, wv.x, acc2);
                acc2 = __dp4a(xv2.y, wv.y, acc2);
                acc2 = __dp4a(xv2.z, wv.z, acc2);
                acc2 = __dp4a(xv2.w, wv.w, acc2);
            }
            if (m_valid > 3) {
                const int4 xv3 = __ldg(x3_v16 + kv);
                acc3 = __dp4a(xv3.x, wv.x, acc3);
                acc3 = __dp4a(xv3.y, wv.y, acc3);
                acc3 = __dp4a(xv3.z, wv.z, acc3);
                acc3 = __dp4a(xv3.w, wv.w, acc3);
            }
        }
    } else {
        for (int64_t k = static_cast<int64_t>(lane) * 4; k < k_dim; k += 128) {
            const int64_t rem = k_dim - k;
            const int wp = cr_load_pack4_s8_unaligned(w_row + k, rem);
            acc0 = __dp4a(cr_load_pack4_s8_unaligned(x_q + (m0 + 0) * k_dim + k, rem), wp, acc0);
            if (m_valid > 1) acc1 = __dp4a(cr_load_pack4_s8_unaligned(x_q + (m0 + 1) * k_dim + k, rem), wp, acc1);
            if (m_valid > 2) acc2 = __dp4a(cr_load_pack4_s8_unaligned(x_q + (m0 + 2) * k_dim + k, rem), wp, acc2);
            if (m_valid > 3) acc3 = __dp4a(cr_load_pack4_s8_unaligned(x_q + (m0 + 3) * k_dim + k, rem), wp, acc3);
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, mask);
        if (!smem_m1) {
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, mask);
            acc2 += __shfl_xor_sync(0xffffffffu, acc2, mask);
            acc3 += __shfl_xor_sync(0xffffffffu, acc3, mask);
        }
    }

    if (lane == 0) {
        const float ws = __ldg(w_scale_per_row ? (w_scale + n) : w_scale);
        const float b = (bias_ptr != nullptr) ? cr_load_scalar_f32(bias_ptr, n, bias_type_code) : 0.0f;
        if (smem_m1) {
            const float sx = __ldg(x_scale);
            cr_store_scalar_from_f32(out_ptr, n, static_cast<float>(acc0) * (sx * ws) + b, OutDTypeCode);
        } else {
            const float sx0 = __ldg(x_scale + m0 + 0);
            cr_store_scalar_from_f32(out_ptr, (m0 + 0) * n_cols + n, static_cast<float>(acc0) * (sx0 * ws) + b, OutDTypeCode);
            if (m_valid > 1) {
                const float sx1 = __ldg(x_scale + m0 + 1);
                cr_store_scalar_from_f32(out_ptr, (m0 + 1) * n_cols + n, static_cast<float>(acc1) * (sx1 * ws) + b, OutDTypeCode);
            }
            if (m_valid > 2) {
                const float sx2 = __ldg(x_scale + m0 + 2);
                cr_store_scalar_from_f32(out_ptr, (m0 + 2) * n_cols + n, static_cast<float>(acc2) * (sx2 * ws) + b, OutDTypeCode);
            }
            if (m_valid > 3) {
                const float sx3 = __ldg(x_scale + m0 + 3);
                cr_store_scalar_from_f32(out_ptr, (m0 + 3) * n_cols + n, static_cast<float>(acc3) * (sx3 * ws) + b, OutDTypeCode);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4B. Zero-Spill Fused `SM80+` `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
//     `W8A8` Tensor-Core GEMM + In-Register `(x_scale * w_scale) * acc + bias`
//     Epilogue (`BM=128, BN=128, BK=64, STAGES=3`, `2 CTAs/SM`, `0 B` `mm_i32` HBM!)
// ----------------------------------------------------------------------------

constexpr int CR_MMA_BM = 128;
constexpr int CR_MMA_BN = 128;
constexpr int CR_MMA_BK = 64;
constexpr int CR_MMA_STAGES = 3;
constexpr int CR_MMA_STAGE_A_BYTES = CR_MMA_BM * CR_MMA_BK;  // 8,192 B
constexpr int CR_MMA_STAGE_B_BYTES = CR_MMA_BN * CR_MMA_BK;  // 8,192 B
constexpr int CR_MMA_DYN_SMEM_BYTES = CR_MMA_STAGES * (CR_MMA_STAGE_A_BYTES + CR_MMA_STAGE_B_BYTES);  // 49,152 B

template <int OutDTypeCode>
__global__ __launch_bounds__(256, 2) void convrot_w8a8_mma_dequant_kernel(
    const int8_t* __restrict__ x_q,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    bool w_scale_per_row,
    const void* __restrict__ bias_ptr,
    int bias_type_code,
    void* __restrict__ out_ptr,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ uint8_t dyn_smem[];

    // 2D L2-friendly CTA group swizzle (`GROUP_M = 8`)
    const int pid = static_cast<int>(blockIdx.x);
    const int num_pid_m = static_cast<int>((m_rows + CR_MMA_BM - 1) / CR_MMA_BM);
    const int num_pid_n = static_cast<int>((n_cols + CR_MMA_BN - 1) / CR_MMA_BN);
    if (pid >= num_pid_m * num_pid_n) return;

    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;

    const int64_t m0 = static_cast<int64_t>(pid_m) * CR_MMA_BM;
    const int64_t n0 = static_cast<int64_t>(pid_n) * CR_MMA_BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;       // 0..7
    const int lane = tid & 31;          // 0..31
    const int warp_m = warp_id >> 1;    // 0..3 -> 32 rows/warp
    const int warp_n = warp_id & 1;     // 0..1 -> 64 cols/warp
    const int ld_r8 = lane & 7;
    const int ld_c1 = (lane >> 3) & 1;

    uint8_t* smem_a_base = dyn_smem;
    uint8_t* smem_b_base = dyn_smem + CR_MMA_STAGES * CR_MMA_STAGE_A_BYTES;
    const uint32_t sa0 = smem_u32_addr(smem_a_base);
    const uint32_t sb0 = smem_u32_addr(smem_b_base);

    int32_t acc[2][8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[mt][nt][0] = 0;
            acc[mt][nt][1] = 0;
            acc[mt][nt][2] = 0;
            acc[mt][nt][3] = 0;
        }
    }

    const int k_tiles = static_cast<int>(k_dim / CR_MMA_BK);

    auto issue_stage = [&](int stage, int kt) {
        const int64_t k_off = static_cast<int64_t>(kt) * CR_MMA_BK;
        const uint32_t sa_stg = sa0 + static_cast<uint32_t>(stage * CR_MMA_STAGE_A_BYTES);
        const uint32_t sb_stg = sb0 + static_cast<uint32_t>(stage * CR_MMA_STAGE_B_BYTES);
        uint8_t* pa_stg = smem_a_base + stage * CR_MMA_STAGE_A_BYTES;
        uint8_t* pb_stg = smem_b_base + stage * CR_MMA_STAGE_B_BYTES;

        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx = c * 256 + tid;     // 0..511
            const int r = idx >> 2;            // 0..127
            const int c16 = idx & 3;           // 0..3
            const int phys_c16 = swizzle_64B_col16(r, c16);
            const uint32_t byte_off = static_cast<uint32_t>(r * CR_MMA_BK + phys_c16 * 16);

            if (m0 + r < m_rows) {
                cp_async_cg_16B(sa_stg + byte_off, x_q + (m0 + r) * k_dim + k_off + c16 * 16);
            } else {
                *reinterpret_cast<uint4*>(pa_stg + byte_off) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (n0 + r < n_cols) {
                cp_async_cg_16B(sb_stg + byte_off, w_q + (n0 + r) * k_dim + k_off + c16 * 16);
            } else {
                *reinterpret_cast<uint4*>(pb_stg + byte_off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    // Prime `STAGES - 1` async tiles
    #pragma unroll
    for (int s = 0; s < CR_MMA_STAGES - 1; ++s) {
        if (s < k_tiles) {
            issue_stage(s, s);
        }
    }

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int cur_stage = kt % CR_MMA_STAGES;
        const int next_kt = kt + (CR_MMA_STAGES - 1);
        if (next_kt < k_tiles) {
            issue_stage(next_kt % CR_MMA_STAGES, next_kt);
            cp_async_wait<CR_MMA_STAGES - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t sa_cur = sa0 + static_cast<uint32_t>(cur_stage * CR_MMA_STAGE_A_BYTES);
        const uint32_t sb_cur = sb0 + static_cast<uint32_t>(cur_stage * CR_MMA_STAGE_B_BYTES);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t af[2][4];
            const int ac_log = ks * 2 + (lane >> 4);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = warp_m * 32 + mt * 16 + (lane & 15);
                const int ac_phys = swizzle_64B_col16(ar, ac_log);
                ldmatrix_x4_b16(
                    af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                    sa_cur + static_cast<uint32_t>(ar * CR_MMA_BK + ac_phys * 16)
                );
            }

            const int bc_log = ks * 2 + ld_c1;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int br = warp_n * 64 + nt * 8 + ld_r8;
                const int bc_phys = swizzle_64B_col16(br, bc_log);
                uint32_t bf[2];
                ldmatrix_x2_b16(
                    bf[0], bf[1],
                    sb_cur + static_cast<uint32_t>(br * CR_MMA_BK + bc_phys * 16)
                );
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_m16n8k32_s8_s32(acc[mt][nt], af[mt], bf, acc[mt][nt]);
                }
            }
        }
        __syncthreads();
    }

    // Reuse `dyn_smem` (`49,152 B`) for `[128]` scales/bias + bank-conflict-free `[128, 136]` output tile!
    float* s_xs = reinterpret_cast<float*>(dyn_smem);                       // 512 B
    float* s_ws = s_xs + CR_MMA_BM;                                         // 512 B
    float* s_bias = s_ws + CR_MMA_BN;                                       // 512 B
    uint16_t* s_out = reinterpret_cast<uint16_t*>(s_bias + CR_MMA_BN);      // 128 * 136 * 2 = 34,816 B
    constexpr int OUT_SMEM_STRIDE = 136;  // 136 * 2B = 272B = 17 * 16B (odd 16B stride -> 0 bank conflicts!)

    if (tid < CR_MMA_BM) {
        s_xs[tid] = (m0 + tid < m_rows) ? __ldg(x_scale + m0 + tid) : 0.0f;
    }
    if (tid < CR_MMA_BN) {
        const int64_t gn = n0 + tid;
        s_ws[tid] = (gn < n_cols) ? __ldg(w_scale_per_row ? (w_scale + gn) : w_scale) : 0.0f;
        s_bias[tid] = (bias_ptr != nullptr && gn < n_cols)
            ? cr_load_scalar_f32(bias_ptr, gn, bias_type_code)
            : 0.0f;
    }
    __syncthreads();

    const int group_id = lane >> 2;  // 0..7
    const int tid4 = lane & 3;       // 0..3

    if constexpr (OutDTypeCode == CR_DTYPE_FP32) {
        float* out_f32 = reinterpret_cast<float*>(out_ptr);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int lr0 = warp_m * 32 + mt * 16 + group_id;
            const int lr1 = lr0 + 8;
            const float sx0 = s_xs[lr0];
            const float sx1 = s_xs[lr1];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int lc0 = warp_n * 64 + nt * 8 + tid4 * 2;
                const int64_t gc0 = n0 + lc0;
                if (gc0 + 2 <= n_cols) {
                    const float ws0 = s_ws[lc0];
                    const float ws1 = s_ws[lc0 + 1];
                    const float b0 = s_bias[lc0];
                    const float b1 = s_bias[lc0 + 1];
                    if (m0 + lr0 < m_rows) {
                        *reinterpret_cast<float2*>(out_f32 + (m0 + lr0) * n_cols + gc0) = make_float2(
                            static_cast<float>(acc[mt][nt][0]) * (sx0 * ws0) + b0,
                            static_cast<float>(acc[mt][nt][1]) * (sx0 * ws1) + b1
                        );
                    }
                    if (m0 + lr1 < m_rows) {
                        *reinterpret_cast<float2*>(out_f32 + (m0 + lr1) * n_cols + gc0) = make_float2(
                            static_cast<float>(acc[mt][nt][2]) * (sx1 * ws0) + b0,
                            static_cast<float>(acc[mt][nt][3]) * (sx1 * ws1) + b1
                        );
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int lr0 = warp_m * 32 + mt * 16 + group_id;
            const int lr1 = lr0 + 8;
            const float sx0 = s_xs[lr0];
            const float sx1 = s_xs[lr1];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int lc0 = warp_n * 64 + nt * 8 + tid4 * 2;
                const float ws0 = s_ws[lc0];
                const float ws1 = s_ws[lc0 + 1];
                const float b0 = s_bias[lc0];
                const float b1 = s_bias[lc0 + 1];
                const float y00 = static_cast<float>(acc[mt][nt][0]) * (sx0 * ws0) + b0;
                const float y01 = static_cast<float>(acc[mt][nt][1]) * (sx0 * ws1) + b1;
                const float y10 = static_cast<float>(acc[mt][nt][2]) * (sx1 * ws0) + b0;
                const float y11 = static_cast<float>(acc[mt][nt][3]) * (sx1 * ws1) + b1;
                if constexpr (OutDTypeCode == CR_DTYPE_BF16) {
                    *reinterpret_cast<uint32_t*>(&s_out[lr0 * OUT_SMEM_STRIDE + lc0]) = pack_f32x2_to_bf16x2(y00, y01);
                    *reinterpret_cast<uint32_t*>(&s_out[lr1 * OUT_SMEM_STRIDE + lc0]) = pack_f32x2_to_bf16x2(y10, y11);
                } else {
                    *reinterpret_cast<uint32_t*>(&s_out[lr0 * OUT_SMEM_STRIDE + lc0]) = pack_f32x2_to_f16x2(y00, y01);
                    *reinterpret_cast<uint32_t*>(&s_out[lr1 * OUT_SMEM_STRIDE + lc0]) = pack_f32x2_to_f16x2(y10, y11);
                }
            }
        }
        __syncthreads();

        // Coalesced `128`-bit (`8 x b16`) streaming stores (`16` threads per row x `8` elems = `128` cols)
        uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_ptr);
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = step * 16 + (tid >> 4);
            const int c = (tid & 15) * 8;
            const int64_t gr = m0 + r;
            const int64_t gc = n0 + c;
            if (gr < m_rows && gc + 8 <= n_cols) {
                uint16_t* dst = out_u16 + gr * n_cols + gc;
                const uint4 v = *reinterpret_cast<const uint4*>(&s_out[r * OUT_SMEM_STRIDE + c]);
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    store_uint4_streaming(dst, v);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dst[j] = s_out[r * OUT_SMEM_STRIDE + c + j];
                    }
                }
            }
        }
    }
#else
    (void)x_q; (void)w_q; (void)x_scale; (void)w_scale; (void)w_scale_per_row;
    (void)bias_ptr; (void)bias_type_code; (void)out_ptr; (void)m_rows; (void)n_cols; (void)k_dim;
#endif
}

#endif // defined(RAY_CONVROT_TU_GEMM_EPILOGUE)

} // namespace convrot_cu
} // namespace ray_attn
