#pragma once

// ============================================================================
// Pure-CUDA Zero-Spill `FP8` (`E4M3FN` / `E5M2`) Linear Activation Quantizers,
// Factorized Rescaling Epilogue, Small-M GEMV, & `128x128` Block-Scaled Tensor-Core GEMM
//
// Hardware & Numerical Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`nvcc` C++20 pure CUDA).
//   - `0 B` stack frame, `0 B` spill stores, `0 B` spill loads across all kernels.
//   - Full-rate `QMMA.SF.16832.F32.E4M3.E4M3.E8` (`0x7F7F7F7Fu` unit UE8M0) on
//     consumer Blackwell `SM120a`, and `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
//     on Ada `SM89` / Hopper `SM90` (avoiding `FP16` accumulator overflow on `[-448, +448]` tiles).
// ============================================================================

#include "ray_attn_common.cuh"

#if !defined(RAY_FP8_TU_UNPACK_QUANT) && !defined(RAY_FP8_TU_GEMM) && !defined(RAY_FP8_TU_EPILOGUE)
#define RAY_FP8_TU_UNPACK_QUANT 1
#define RAY_FP8_TU_GEMM 1
#define RAY_FP8_TU_EPILOGUE 1
#endif

namespace ray_attn {
namespace fp8_lin {

static constexpr float kFP8E4M3Max     = 448.0f;
static constexpr float kFP8E4M3InvMax  = 1.0f / 448.0f;
static constexpr float kFP8E5M2Max     = 57344.0f;
static constexpr float kFP8E5M2InvMax  = 1.0f / 57344.0f;
static constexpr float kFP8ScaleFloor  = 1.0e-30f;

__device__ __forceinline__ float fp8_elem_to_f32_code(const void* base, int64_t idx, int type_code) {
    if (type_code == 0) {
        return __half2float(static_cast<const __half*>(base)[idx]);
    }
    if (type_code == 1) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[idx]);
    }
    return static_cast<const float*>(base)[idx];
}

__device__ __forceinline__ void fp8_store_f32_code(void* base, int64_t idx, float val, int type_code) {
    if (type_code == 0) {
        static_cast<__half*>(base)[idx] = __float2half_rn(val);
    } else if (type_code == 1) {
        static_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(val);
    } else {
        static_cast<float*>(base)[idx] = val;
    }
}

template <int TYPE_CODE>
__device__ __forceinline__ void fp8_unpack_16B_to_f32x4(
    uint4 u, float& f0, float& f1, float& f2, float& f3,
    float& f4, float& f5, float& f6, float& f7)
{
    if constexpr (TYPE_CODE == 0) {
        float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        f0 = p0.x; f1 = p0.y;
        f2 = p1.x; f3 = p1.y;
        f4 = p2.x; f5 = p2.y;
        f6 = p3.x; f7 = p3.y;
    } else {
        float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        f0 = p0.x; f1 = p0.y;
        f2 = p1.x; f3 = p1.y;
        f4 = p2.x; f5 = p2.y;
        f6 = p3.x; f7 = p3.y;
    }
}

template <int TYPE_CODE>
__device__ __forceinline__ uint4 fp8_pack_f32x8_to_16B(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7)
{
    uint4 out;
    if constexpr (TYPE_CODE == 0) {
        __half2 h0 = __floats2half2_rn(f0, f1);
        __half2 h1 = __floats2half2_rn(f2, f3);
        __half2 h2 = __floats2half2_rn(f4, f5);
        __half2 h3 = __floats2half2_rn(f6, f7);
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        out.z = *reinterpret_cast<const uint32_t*>(&h2);
        out.w = *reinterpret_cast<const uint32_t*>(&h3);
    } else {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0, f1);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f2, f3);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f4, f5);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f6, f7);
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        out.z = *reinterpret_cast<const uint32_t*>(&b2);
        out.w = *reinterpret_cast<const uint32_t*>(&b3);
    }
    return out;
}

template <bool IS_E5M2>
__device__ __forceinline__ uint16_t fp8_cvt_f32x2(float a, float b) {
    if constexpr (!IS_E5M2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        uint16_t out;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
        return out;
#else
        float2 f2 = make_float2(
            fminf(fmaxf(a, -kFP8E4M3Max), kFP8E4M3Max),
            fminf(fmaxf(b, -kFP8E4M3Max), kFP8E4M3Max)
        );
        return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3));
#endif
    } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        uint16_t out;
        asm("cvt.rn.satfinite.e5m2x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
        return out;
#else
        float2 f2 = make_float2(
            fminf(fmaxf(a, -kFP8E5M2Max), kFP8E5M2Max),
            fminf(fmaxf(b, -kFP8E5M2Max), kFP8E5M2Max)
        );
        return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E5M2));
#endif
    }
}

template <bool IS_E5M2>
__device__ __forceinline__ uint2 fp8_pack_f32x8_scaled(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7,
    float inv_scale)
{
    uint16_t p0 = fp8_cvt_f32x2<IS_E5M2>(f0 * inv_scale, f1 * inv_scale);
    uint16_t p1 = fp8_cvt_f32x2<IS_E5M2>(f2 * inv_scale, f3 * inv_scale);
    uint16_t p2 = fp8_cvt_f32x2<IS_E5M2>(f4 * inv_scale, f5 * inv_scale);
    uint16_t p3 = fp8_cvt_f32x2<IS_E5M2>(f6 * inv_scale, f7 * inv_scale);
    return make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
    );
}

template <bool IS_E5M2>
__device__ __forceinline__ uint8_t fp8_cvt_f32_scalar(float v) {
    uint16_t pk = fp8_cvt_f32x2<IS_E5M2>(v, 0.0f);
    return static_cast<uint8_t>(pk & 0xFFu);
}

template <bool IS_E5M2>
__device__ __forceinline__ float2 fp8_u16_to_f32x2(uint16_t packed2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    if constexpr (!IS_E5M2) {
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_u32) : "h"(packed2));
    } else {
        asm("cvt.rn.f16x2.e5m2x2 %0, %1;\n" : "=r"(h2_u32) : "h"(packed2));
    }
    union { uint32_t u; __half2 h2; } cvt;
    cvt.u = h2_u32;
    return __half22float2(cvt.h2);
#else
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed2),
        IS_E5M2 ? __NV_E5M2 : __NV_E4M3
    );
    __half2 h2(hr);
    return __half22float2(h2);
#endif
}

template <bool IS_E5M2>
__device__ __forceinline__ float4 fp8_u32_to_f32x4(uint32_t packed4) {
    float2 lo = fp8_u16_to_f32x2<IS_E5M2>(static_cast<uint16_t>(packed4 & 0xFFFFu));
    float2 hi = fp8_u16_to_f32x2<IS_E5M2>(static_cast<uint16_t>(packed4 >> 16));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <bool IS_E5M2>
__device__ __forceinline__ float fp8_u8_to_f32(uint8_t b) {
    return fp8_u16_to_f32x2<IS_E5M2>(static_cast<uint16_t>(b)).x;
}

__device__ __forceinline__ float fp8_block_reduce_max_256(float val, float* s_warp, int tid) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask));
    }
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_warp[wid] = val;
    }
    __syncthreads();
    float bmax = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
        }
        if (lane == 0) {
            s_warp[0] = bmax;
        }
    }
    __syncthreads();
    return s_warp[0];
}

#if defined(RAY_FP8_TU_UNPACK_QUANT)

// ============================================================================
// 1. Dynamic Per-Row 1-Pass Activation Quantizer (`[M, K] -> (x_fp8, x_scale [M, 1])`)
//    Emits `x_scale[m] = max(row_amax / FP8_MAX, 1e-30f)` and `x_fp8 = cvt(x / x_scale)`.
// ============================================================================

template <int IN_CODE, bool IS_E5M2, int ITERS>
__global__ __launch_bounds__(256, 3) void fp8_quant_act_dynamic_b16_reg_kernel(
    const uint4* __restrict__ x_u4,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_scale_out,
    int64_t rows,
    int cols_vec8)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    constexpr float kMax    = IS_E5M2 ? kFP8E5M2Max    : kFP8E4M3Max;
    constexpr float kInvMax = IS_E5M2 ? kFP8E5M2InvMax : kFP8E4M3InvMax;

    const int tid = static_cast<int>(threadIdx.x);
    const uint4* row_in = x_u4 + row * cols_vec8;
    uint2* row_out = reinterpret_cast<uint2*>(fp8_out + row * (static_cast<int64_t>(cols_vec8) << 3));

    uint4 raw[ITERS];
    float local_max = 0.0f;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = it * 256 + tid;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (c < cols_vec8) {
            u = __ldg(row_in + c);
            float f0, f1, f2, f3, f4, f5, f6, f7;
            fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        }
        raw[it] = u;
    }

    __shared__ float s_warp[8];
    const float row_amax = fp8_block_reduce_max_256(local_max, s_warp, tid);
    const float scale    = (row_amax > kFP8ScaleFloor) ? __fdiv_rn(row_amax, kMax) : 1.0f;
    const float inv_s    = (row_amax > kFP8ScaleFloor) ? __frcp_rn(scale)          : 0.0f;
    if (tid == 0) {
        row_scale_out[row] = scale;
    }

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = it * 256 + tid;
        if (c < cols_vec8) {
            float f0, f1, f2, f3, f4, f5, f6, f7;
            fp8_unpack_16B_to_f32x4<IN_CODE>(raw[it], f0, f1, f2, f3, f4, f5, f6, f7);
            row_out[c] = fp8_pack_f32x8_scaled<IS_E5M2>(f0, f1, f2, f3, f4, f5, f6, f7, inv_s);
        }
    }
}

template <int IN_CODE, bool IS_E5M2>
__global__ __launch_bounds__(256, 4) void fp8_quant_act_dynamic_stream_kernel(
    const void* __restrict__ x_in,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_scale_out,
    int64_t rows,
    int64_t cols)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    constexpr float kMax    = IS_E5M2 ? kFP8E5M2Max    : kFP8E4M3Max;
    constexpr float kInvMax = IS_E5M2 ? kFP8E5M2InvMax : kFP8E4M3InvMax;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = row * cols;
    const int64_t vec8 = cols >> 3;
    float local_max = 0.0f;

    if constexpr (IN_CODE == 0 || IN_CODE == 1) {
        const uint4* in_u4 = reinterpret_cast<const uint4*>(
            static_cast<const uint16_t*>(x_in) + base
        );
        if ((reinterpret_cast<uintptr_t>(in_u4) & 15u) == 0u) {
            for (int64_t c = tid; c < vec8; c += 256) {
                uint4 u = __ldg(in_u4 + c);
                float f0, f1, f2, f3, f4, f5, f6, f7;
                fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            }
            for (int64_t k = (vec8 << 3) + tid; k < cols; k += 256) {
                local_max = fmaxf(local_max, fabsf(fp8_elem_to_f32_code(x_in, base + k, IN_CODE)));
            }
        } else {
            for (int64_t k = tid; k < cols; k += 256) {
                local_max = fmaxf(local_max, fabsf(fp8_elem_to_f32_code(x_in, base + k, IN_CODE)));
            }
        }
    } else {
        const float* in_f = static_cast<const float*>(x_in) + base;
        if ((reinterpret_cast<uintptr_t>(in_f) & 15u) == 0u) {
            const float4* in_f4 = reinterpret_cast<const float4*>(in_f);
            const int64_t vec4 = cols >> 2;
            for (int64_t c = tid; c < vec4; c += 256) {
                float4 v = __ldg(in_f4 + c);
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            for (int64_t k = (vec4 << 2) + tid; k < cols; k += 256) {
                local_max = fmaxf(local_max, fabsf(in_f[k]));
            }
        } else {
            for (int64_t k = tid; k < cols; k += 256) {
                local_max = fmaxf(local_max, fabsf(in_f[k]));
            }
        }
    }

    __shared__ float s_warp[8];
    const float row_amax = fp8_block_reduce_max_256(local_max, s_warp, tid);
    const float scale    = (row_amax > kFP8ScaleFloor) ? __fdiv_rn(row_amax, kMax) : 1.0f;
    const float inv_s    = (row_amax > kFP8ScaleFloor) ? __frcp_rn(scale)          : 0.0f;
    if (tid == 0) {
        row_scale_out[row] = scale;
    }

    uint8_t* out_row = fp8_out + base;
    if ((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0u) {
        uint2* out_u2 = reinterpret_cast<uint2*>(out_row);
        if constexpr (IN_CODE == 0 || IN_CODE == 1) {
            const uint4* in_u4 = reinterpret_cast<const uint4*>(
                static_cast<const uint16_t*>(x_in) + base
            );
            if ((reinterpret_cast<uintptr_t>(in_u4) & 15u) == 0u) {
                for (int64_t c = tid; c < vec8; c += 256) {
                    uint4 u = __ldg(in_u4 + c);
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
                    out_u2[c] = fp8_pack_f32x8_scaled<IS_E5M2>(f0, f1, f2, f3, f4, f5, f6, f7, inv_s);
                }
                for (int64_t k = (vec8 << 3) + tid; k < cols; k += 256) {
                    out_row[k] = fp8_cvt_f32_scalar<IS_E5M2>(fp8_elem_to_f32_code(x_in, base + k, IN_CODE) * inv_s);
                }
                return;
            }
        } else {
            const float* in_f = static_cast<const float*>(x_in) + base;
            if ((reinterpret_cast<uintptr_t>(in_f) & 15u) == 0u) {
                const float4* in_f4 = reinterpret_cast<const float4*>(in_f);
                for (int64_t c = tid; c < vec8; c += 256) {
                    float4 a = __ldg(in_f4 + c * 2);
                    float4 b = __ldg(in_f4 + c * 2 + 1);
                    out_u2[c] = fp8_pack_f32x8_scaled<IS_E5M2>(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, inv_s);
                }
                for (int64_t k = (vec8 << 3) + tid; k < cols; k += 256) {
                    out_row[k] = fp8_cvt_f32_scalar<IS_E5M2>(in_f[k] * inv_s);
                }
                return;
            }
        }
    }

    for (int64_t k = tid; k < cols; k += 256) {
        out_row[k] = fp8_cvt_f32_scalar<IS_E5M2>(fp8_elem_to_f32_code(x_in, base + k, IN_CODE) * inv_s);
    }
}

template <int IN_CODE, bool IS_E5M2>
inline int dispatch_fp8_quant_act_dynamic_typed(
    cudaStream_t stream,
    const void* x_in,
    uint8_t* fp8_out,
    float* row_scale_out,
    int64_t rows,
    int64_t cols)
{
    if (rows <= 0) return 0;
    dim3 grid(static_cast<uint32_t>(rows));
    dim3 block(256);

    if constexpr (IN_CODE == 0 || IN_CODE == 1) {
        if ((cols & 7) == 0 && cols > 0 && cols <= 16384 &&
            (reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(fp8_out) & 7u) == 0u)
        {
            const int cols_vec8 = static_cast<int>(cols >> 3);
            const int iters = (cols_vec8 + 255) >> 8;
            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_in);
            switch (iters) {
                case 1: fp8_quant_act_dynamic_b16_reg_kernel<IN_CODE, IS_E5M2, 1><<<grid, block, 0, stream>>>(x_u4, fp8_out, row_scale_out, rows, cols_vec8); return 0;
                case 2: fp8_quant_act_dynamic_b16_reg_kernel<IN_CODE, IS_E5M2, 2><<<grid, block, 0, stream>>>(x_u4, fp8_out, row_scale_out, rows, cols_vec8); return 0;
                case 3: fp8_quant_act_dynamic_b16_reg_kernel<IN_CODE, IS_E5M2, 3><<<grid, block, 0, stream>>>(x_u4, fp8_out, row_scale_out, rows, cols_vec8); return 0;
                case 4: fp8_quant_act_dynamic_b16_reg_kernel<IN_CODE, IS_E5M2, 4><<<grid, block, 0, stream>>>(x_u4, fp8_out, row_scale_out, rows, cols_vec8); return 0;
                case 5: fp8_quant_act_dynamic_b16_reg_kernel<IN_CODE, IS_E5M2, 5><<<grid, block, 0, stream>>>(x_u4, fp8_out, row_scale_out, rows, cols_vec8); return 0;
                case 6: fp8_quant_act_dynamic_b16_reg_kernel<IN_CODE, IS_E5M2, 6><<<grid, block, 0, stream>>>(x_u4, fp8_out, row_scale_out, rows, cols_vec8); return 0;
                case 7: fp8_quant_act_dynamic_b16_reg_kernel<IN_CODE, IS_E5M2, 7><<<grid, block, 0, stream>>>(x_u4, fp8_out, row_scale_out, rows, cols_vec8); return 0;
                case 8: fp8_quant_act_dynamic_b16_reg_kernel<IN_CODE, IS_E5M2, 8><<<grid, block, 0, stream>>>(x_u4, fp8_out, row_scale_out, rows, cols_vec8); return 0;
                default: break;
            }
        }
    }
    fp8_quant_act_dynamic_stream_kernel<IN_CODE, IS_E5M2><<<grid, block, 0, stream>>>(
        x_in, fp8_out, row_scale_out, rows, cols
    );
    return 0;
}

inline int launch_fp8_quant_act_dynamic_impl(
    cudaStream_t stream,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    float* row_scale_out,
    int64_t rows,
    int64_t cols,
    bool is_e5m2)
{
    if (!is_e5m2) {
        switch (in_type_code) {
            case 0: return dispatch_fp8_quant_act_dynamic_typed<0, false>(stream, x_in, fp8_out, row_scale_out, rows, cols);
            case 1: return dispatch_fp8_quant_act_dynamic_typed<1, false>(stream, x_in, fp8_out, row_scale_out, rows, cols);
            case 2: return dispatch_fp8_quant_act_dynamic_typed<2, false>(stream, x_in, fp8_out, row_scale_out, rows, cols);
            default: return -1;
        }
    } else {
        switch (in_type_code) {
            case 0: return dispatch_fp8_quant_act_dynamic_typed<0, true>(stream, x_in, fp8_out, row_scale_out, rows, cols);
            case 1: return dispatch_fp8_quant_act_dynamic_typed<1, true>(stream, x_in, fp8_out, row_scale_out, rows, cols);
            case 2: return dispatch_fp8_quant_act_dynamic_typed<2, true>(stream, x_in, fp8_out, row_scale_out, rows, cols);
            default: return -1;
        }
    }
}

// ============================================================================
// 2. Static-Scale 1-Pass `0`-SMEM Activation Quantizer (`[M, K], s_in [1] -> x_fp8`)
//    Reads `input_scale[0]` directly on GPU (`0` host sync, 100% CUDAGraph safe).
// ============================================================================

template <int IN_CODE, bool IS_E5M2>
__global__ __launch_bounds__(256, 4) void fp8_quant_act_static_vec_kernel(
    const void* __restrict__ x_in,
    const float* __restrict__ input_scale,
    uint2* __restrict__ out_u2,
    int64_t total_vec8)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_vec8) return;

    const float s = __ldg(input_scale);
    const float inv_s = (s > kFP8ScaleFloor) ? __frcp_rn(s) : 0.0f;

    float f0, f1, f2, f3, f4, f5, f6, f7;
    if constexpr (IN_CODE == 0 || IN_CODE == 1) {
        uint4 u = __ldg(reinterpret_cast<const uint4*>(x_in) + idx);
        fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
    } else {
        const float4* in_f4 = reinterpret_cast<const float4*>(x_in);
        float4 a = __ldg(in_f4 + idx * 2);
        float4 b = __ldg(in_f4 + idx * 2 + 1);
        f0 = a.x; f1 = a.y; f2 = a.z; f3 = a.w;
        f4 = b.x; f5 = b.y; f6 = b.z; f7 = b.w;
    }
    out_u2[idx] = fp8_pack_f32x8_scaled<IS_E5M2>(f0, f1, f2, f3, f4, f5, f6, f7, inv_s);
}

template <int IN_CODE, bool IS_E5M2>
__global__ __launch_bounds__(256, 4) void fp8_quant_act_static_scalar_kernel(
    const void* __restrict__ x_in,
    const float* __restrict__ input_scale,
    uint8_t* __restrict__ fp8_out,
    int64_t start_idx,
    int64_t total_elems)
{
    const int64_t idx = start_idx + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_elems) return;
    const float s = __ldg(input_scale);
    const float inv_s = (s > kFP8ScaleFloor) ? __frcp_rn(s) : 0.0f;
    fp8_out[idx] = fp8_cvt_f32_scalar<IS_E5M2>(fp8_elem_to_f32_code(x_in, idx, IN_CODE) * inv_s);
}

template <int IN_CODE, bool IS_E5M2>
inline int dispatch_fp8_quant_act_static_typed(
    cudaStream_t stream,
    const void* x_in,
    const float* input_scale,
    uint8_t* fp8_out,
    int64_t total_elems)
{
    if (total_elems <= 0) return 0;
    const bool aligned = ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(fp8_out) & 7u) == 0u);
    int64_t vec8 = aligned ? (total_elems >> 3) : 0;
    if (vec8 > 0) {
        uint32_t blocks = static_cast<uint32_t>((vec8 + 255) >> 8);
        fp8_quant_act_static_vec_kernel<IN_CODE, IS_E5M2><<<blocks, 256, 0, stream>>>(
            x_in, input_scale, reinterpret_cast<uint2*>(fp8_out), vec8
        );
    }
    const int64_t rem_start = vec8 << 3;
    if (rem_start < total_elems) {
        uint32_t blocks = static_cast<uint32_t>(((total_elems - rem_start) + 255) >> 8);
        fp8_quant_act_static_scalar_kernel<IN_CODE, IS_E5M2><<<blocks, 256, 0, stream>>>(
            x_in, input_scale, fp8_out, rem_start, total_elems
        );
    }
    return 0;
}

inline int launch_fp8_quant_act_static_impl(
    cudaStream_t stream,
    int in_type_code,
    const void* x_in,
    const float* input_scale,
    uint8_t* fp8_out,
    int64_t total_elems,
    bool is_e5m2)
{
    if (!is_e5m2) {
        switch (in_type_code) {
            case 0: return dispatch_fp8_quant_act_static_typed<0, false>(stream, x_in, input_scale, fp8_out, total_elems);
            case 1: return dispatch_fp8_quant_act_static_typed<1, false>(stream, x_in, input_scale, fp8_out, total_elems);
            case 2: return dispatch_fp8_quant_act_static_typed<2, false>(stream, x_in, input_scale, fp8_out, total_elems);
            default: return -1;
        }
    } else {
        switch (in_type_code) {
            case 0: return dispatch_fp8_quant_act_static_typed<0, true>(stream, x_in, input_scale, fp8_out, total_elems);
            case 1: return dispatch_fp8_quant_act_static_typed<1, true>(stream, x_in, input_scale, fp8_out, total_elems);
            case 2: return dispatch_fp8_quant_act_static_typed<2, true>(stream, x_in, input_scale, fp8_out, total_elems);
            default: return -1;
        }
    }
}

// ============================================================================
// 3. Per-`(row, 128-col)` Block Activation Quantizer (`0` SMEM, Half-Warp Shuffles)
//    `16` lanes * `8` elems/lane = `128` elems (`1` block) reduced via 4 XOR shuffles!
// ============================================================================

template <int IN_CODE, bool IS_E5M2, bool ALIGNED8>
__global__ __launch_bounds__(256, 4) void fp8_quant_act_block128_kernel(
    const void* __restrict__ x_in,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ blk_scale_out,
    int64_t rows,
    int64_t cols,
    int64_t sb_k)
{
    // 256 threads = 16 half-warps; each half-warp processes 1 `(row, kb)` 128-element block.
    const int64_t hw_idx  = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    const int64_t total_b = rows * sb_k;
    if (hw_idx >= total_b) return;

    constexpr float kMax    = IS_E5M2 ? kFP8E5M2Max    : kFP8E4M3Max;
    constexpr float kInvMax = IS_E5M2 ? kFP8E5M2InvMax : kFP8E4M3InvMax;

    const int sub_lane = static_cast<int>(threadIdx.x & 15);
    const int64_t row  = hw_idx / sb_k;
    const int64_t kb   = hw_idx - row * sb_k;
    const int64_t col0 = (kb << 7) + (sub_lane << 3);
    const int64_t base = row * cols;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

    if constexpr (ALIGNED8) {
        if (col0 < cols) {
            if constexpr (IN_CODE == 0 || IN_CODE == 1) {
                const uint4* in_u4 = reinterpret_cast<const uint4*>(
                    static_cast<const uint16_t*>(x_in) + base + col0
                );
                uint4 u = __ldg(in_u4);
                fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
            } else {
                const float4* in_f4 = reinterpret_cast<const float4*>(
                    static_cast<const float*>(x_in) + base + col0
                );
                float4 a = __ldg(in_f4);
                float4 b = __ldg(in_f4 + 1);
                f0 = a.x; f1 = a.y; f2 = a.z; f3 = a.w;
                f4 = b.x; f5 = b.y; f6 = b.z; f7 = b.w;
            }
        }
    } else {
        if (col0 + 0 < cols) f0 = fp8_elem_to_f32_code(x_in, base + col0 + 0, IN_CODE);
        if (col0 + 1 < cols) f1 = fp8_elem_to_f32_code(x_in, base + col0 + 1, IN_CODE);
        if (col0 + 2 < cols) f2 = fp8_elem_to_f32_code(x_in, base + col0 + 2, IN_CODE);
        if (col0 + 3 < cols) f3 = fp8_elem_to_f32_code(x_in, base + col0 + 3, IN_CODE);
        if (col0 + 4 < cols) f4 = fp8_elem_to_f32_code(x_in, base + col0 + 4, IN_CODE);
        if (col0 + 5 < cols) f5 = fp8_elem_to_f32_code(x_in, base + col0 + 5, IN_CODE);
        if (col0 + 6 < cols) f6 = fp8_elem_to_f32_code(x_in, base + col0 + 6, IN_CODE);
        if (col0 + 7 < cols) f7 = fp8_elem_to_f32_code(x_in, base + col0 + 7, IN_CODE);
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
        fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)))
    );
    #pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }

    const float scale = (amax > kFP8ScaleFloor) ? __fdiv_rn(amax, kMax) : 1.0f;
    const float inv_s = (amax > kFP8ScaleFloor) ? __frcp_rn(scale)      : 0.0f;
    if (sub_lane == 0) {
        blk_scale_out[hw_idx] = scale;
    }

    if constexpr (ALIGNED8) {
        if (col0 < cols) {
            *reinterpret_cast<uint2*>(fp8_out + base + col0) =
                fp8_pack_f32x8_scaled<IS_E5M2>(f0, f1, f2, f3, f4, f5, f6, f7, inv_s);
        }
    } else {
        if (col0 + 0 < cols) fp8_out[base + col0 + 0] = fp8_cvt_f32_scalar<IS_E5M2>(f0 * inv_s);
        if (col0 + 1 < cols) fp8_out[base + col0 + 1] = fp8_cvt_f32_scalar<IS_E5M2>(f1 * inv_s);
        if (col0 + 2 < cols) fp8_out[base + col0 + 2] = fp8_cvt_f32_scalar<IS_E5M2>(f2 * inv_s);
        if (col0 + 3 < cols) fp8_out[base + col0 + 3] = fp8_cvt_f32_scalar<IS_E5M2>(f3 * inv_s);
        if (col0 + 4 < cols) fp8_out[base + col0 + 4] = fp8_cvt_f32_scalar<IS_E5M2>(f4 * inv_s);
        if (col0 + 5 < cols) fp8_out[base + col0 + 5] = fp8_cvt_f32_scalar<IS_E5M2>(f5 * inv_s);
        if (col0 + 6 < cols) fp8_out[base + col0 + 6] = fp8_cvt_f32_scalar<IS_E5M2>(f6 * inv_s);
        if (col0 + 7 < cols) fp8_out[base + col0 + 7] = fp8_cvt_f32_scalar<IS_E5M2>(f7 * inv_s);
    }
}

template <int IN_CODE, bool IS_E5M2>
inline int dispatch_fp8_quant_act_block128_typed(
    cudaStream_t stream,
    const void* x_in,
    uint8_t* fp8_out,
    float* blk_scale_out,
    int64_t rows,
    int64_t cols)
{
    if (rows <= 0 || cols <= 0) return 0;
    const int64_t sb_k = (cols + 127) >> 7;
    const int64_t total_blocks = rows * sb_k;
    const uint32_t grid = static_cast<uint32_t>((total_blocks + 15) >> 4);
    const bool aligned8 = ((cols & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(fp8_out) & 7u) == 0u);
    if (aligned8) {
        fp8_quant_act_block128_kernel<IN_CODE, IS_E5M2, true><<<grid, 256, 0, stream>>>(
            x_in, fp8_out, blk_scale_out, rows, cols, sb_k
        );
    } else {
        fp8_quant_act_block128_kernel<IN_CODE, IS_E5M2, false><<<grid, 256, 0, stream>>>(
            x_in, fp8_out, blk_scale_out, rows, cols, sb_k
        );
    }
    return 0;
}

inline int launch_fp8_quant_act_block128_impl(
    cudaStream_t stream,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    float* blk_scale_out,
    int64_t rows,
    int64_t cols,
    bool is_e5m2)
{
    if (!is_e5m2) {
        switch (in_type_code) {
            case 0: return dispatch_fp8_quant_act_block128_typed<0, false>(stream, x_in, fp8_out, blk_scale_out, rows, cols);
            case 1: return dispatch_fp8_quant_act_block128_typed<1, false>(stream, x_in, fp8_out, blk_scale_out, rows, cols);
            case 2: return dispatch_fp8_quant_act_block128_typed<2, false>(stream, x_in, fp8_out, blk_scale_out, rows, cols);
            default: return -1;
        }
    } else {
        switch (in_type_code) {
            case 0: return dispatch_fp8_quant_act_block128_typed<0, true>(stream, x_in, fp8_out, blk_scale_out, rows, cols);
            case 1: return dispatch_fp8_quant_act_block128_typed<1, true>(stream, x_in, fp8_out, blk_scale_out, rows, cols);
            case 2: return dispatch_fp8_quant_act_block128_typed<2, true>(stream, x_in, fp8_out, blk_scale_out, rows, cols);
            default: return -1;
        }
    }
}

// ============================================================================
// 3B. Pure-CUDA Zero-Spill `FP8` Weight Unpack (`fp8_dequant_weight`)
//     1-Pass `[N, K] FP8 (E4M3/E5M2) -> FP16/BF16/FP32` across `unscaled`,
//     `tensorwise`, `channelwise`, & arbitrary `(block_n, block_k)` `blockwise`
//     with `0 B` intermediate `FP32` HBM allocation!
// ============================================================================

template <bool IS_E5M2, int OUT_CODE>
__global__ __launch_bounds__(256, 4) void fp8_dequant_weight_vec8_kernel(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ w_scale,
    int scale_mode, // 0=unscaled, 1=tensorwise, 2=channelwise, 3=blockwise
    int block_n,
    int block_k,
    int64_t w_sb_k,
    void* __restrict__ out_ptr,
    int64_t rows,
    int64_t cols_v8)
{
    const int64_t total_v8 = rows * cols_v8;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total_v8;
         idx += static_cast<int64_t>(gridDim.x) * 256)
    {
        const int64_t r  = idx / cols_v8;
        const int64_t cv = idx - r * cols_v8;
        const int64_t c0 = cv << 3;

        float s = 1.0f;
        if (scale_mode == 1) {
            s = __ldg(w_scale);
        } else if (scale_mode == 2) {
            s = __ldg(w_scale + r);
        } else if (scale_mode == 3) {
            s = __ldg(w_scale + (r / block_n) * w_sb_k + (c0 / block_k));
        }

        const uint2 u = __ldg(reinterpret_cast<const uint2*>(qweight) + idx);
        float4 a = fp8_u32_to_f32x4<IS_E5M2>(u.x);
        float4 b = fp8_u32_to_f32x4<IS_E5M2>(u.y);
        a.x *= s; a.y *= s; a.z *= s; a.w *= s;
        b.x *= s; b.y *= s; b.z *= s; b.w *= s;

        if constexpr (OUT_CODE == 0 || OUT_CODE == 1) {
            reinterpret_cast<uint4*>(out_ptr)[idx] =
                fp8_pack_f32x8_to_16B<OUT_CODE>(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
        } else {
            float4* out_f4 = reinterpret_cast<float4*>(out_ptr);
            out_f4[idx * 2]     = a;
            out_f4[idx * 2 + 1] = b;
        }
    }
}

template <bool IS_E5M2, int OUT_CODE>
__global__ __launch_bounds__(256, 4) void fp8_dequant_weight_scalar_kernel(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ w_scale,
    int scale_mode,
    int block_n,
    int block_k,
    int64_t w_sb_k,
    void* __restrict__ out_ptr,
    int64_t rows,
    int64_t cols)
{
    const int64_t total = rows * cols;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * 256)
    {
        const int64_t r = idx / cols;
        const int64_t c = idx - r * cols;
        float s = 1.0f;
        if (scale_mode == 1) {
            s = __ldg(w_scale);
        } else if (scale_mode == 2) {
            s = __ldg(w_scale + r);
        } else if (scale_mode == 3) {
            s = __ldg(w_scale + (r / block_n) * w_sb_k + (c / block_k));
        }
        const float y = fp8_u8_to_f32<IS_E5M2>(__ldg(qweight + idx)) * s;
        fp8_store_f32_code(out_ptr, idx, y, OUT_CODE);
    }
}

template <bool IS_E5M2>
inline int dispatch_fp8_dequant_weight_fmt(
    cudaStream_t stream,
    const uint8_t* qweight,
    const float* w_scale,
    int scale_mode,
    int block_n,
    int block_k,
    int64_t w_sb_k,
    void* out_ptr,
    int out_type_code,
    int64_t rows,
    int64_t cols)
{
    if (rows <= 0 || cols <= 0) return 0;
    const bool aligned8 = ((cols & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(qweight) & 7u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u) &&
                          (scale_mode != 3 || (block_n > 0 && block_k > 0 && (block_k & 7) == 0));
    if (aligned8) {
        const int64_t cols_v8  = cols >> 3;
        const int64_t total_v8 = rows * cols_v8;
        const int64_t ctas_i64 = (total_v8 + 255) >> 8;
        const uint32_t blocks  = static_cast<uint32_t>(ctas_i64 > 1048576 ? 1048576 : ctas_i64);
        switch (out_type_code) {
            case 0: fp8_dequant_weight_vec8_kernel<IS_E5M2, 0><<<blocks, 256, 0, stream>>>(qweight, w_scale, scale_mode, block_n, block_k, w_sb_k, out_ptr, rows, cols_v8); return 0;
            case 1: fp8_dequant_weight_vec8_kernel<IS_E5M2, 1><<<blocks, 256, 0, stream>>>(qweight, w_scale, scale_mode, block_n, block_k, w_sb_k, out_ptr, rows, cols_v8); return 0;
            case 2: fp8_dequant_weight_vec8_kernel<IS_E5M2, 2><<<blocks, 256, 0, stream>>>(qweight, w_scale, scale_mode, block_n, block_k, w_sb_k, out_ptr, rows, cols_v8); return 0;
            default: return -1;
        }
    } else {
        const int64_t total    = rows * cols;
        const int64_t ctas_i64 = (total + 255) >> 8;
        const uint32_t blocks  = static_cast<uint32_t>(ctas_i64 > 1048576 ? 1048576 : ctas_i64);
        switch (out_type_code) {
            case 0: fp8_dequant_weight_scalar_kernel<IS_E5M2, 0><<<blocks, 256, 0, stream>>>(qweight, w_scale, scale_mode, block_n, block_k, w_sb_k, out_ptr, rows, cols); return 0;
            case 1: fp8_dequant_weight_scalar_kernel<IS_E5M2, 1><<<blocks, 256, 0, stream>>>(qweight, w_scale, scale_mode, block_n, block_k, w_sb_k, out_ptr, rows, cols); return 0;
            case 2: fp8_dequant_weight_scalar_kernel<IS_E5M2, 2><<<blocks, 256, 0, stream>>>(qweight, w_scale, scale_mode, block_n, block_k, w_sb_k, out_ptr, rows, cols); return 0;
            default: return -1;
        }
    }
}

inline int launch_fp8_dequant_weight_impl(
    cudaStream_t stream,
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
    int64_t cols)
{
    if (!is_e5m2) {
        return dispatch_fp8_dequant_weight_fmt<false>(
            stream, qweight, w_scale, scale_mode, block_n, block_k, w_sb_k, out_ptr, out_type_code, rows, cols
        );
    }
    return dispatch_fp8_dequant_weight_fmt<true>(
        stream, qweight, w_scale, scale_mode, block_n, block_k, w_sb_k, out_ptr, out_type_code, rows, cols
    );
}

// ============================================================================
// 3C. Pure-CUDA Zero-Spill `FP8` Weight Quantizer (`fp8_quant_weight`)
//     Supports `unscaled` (`0`), `tensorwise` (`1`), `channelwise` (`2`), and
//     arbitrary `(block_n, block_k)` `blockwise` (`3`) with `0 B` `FP32` HBM!
// ============================================================================

template <int IN_CODE, bool IS_E5M2>
__global__ __launch_bounds__(256, 4) void fp8_quant_unscaled_kernel(
    const void* __restrict__ w_in,
    uint8_t* __restrict__ fp8_out,
    int64_t total_elems)
{
    const bool aligned = ((reinterpret_cast<uintptr_t>(w_in) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(fp8_out) & 7u) == 0u);
    const int64_t vec8 = aligned ? (total_elems >> 3) : 0;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < vec8;
         idx += static_cast<int64_t>(gridDim.x) * 256)
    {
        float f0, f1, f2, f3, f4, f5, f6, f7;
        if constexpr (IN_CODE == 0 || IN_CODE == 1) {
            uint4 u = __ldg(reinterpret_cast<const uint4*>(w_in) + idx);
            fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
        } else {
            const float4* in_f4 = reinterpret_cast<const float4*>(w_in);
            float4 a = __ldg(in_f4 + idx * 2);
            float4 b = __ldg(in_f4 + idx * 2 + 1);
            f0 = a.x; f1 = a.y; f2 = a.z; f3 = a.w;
            f4 = b.x; f5 = b.y; f6 = b.z; f7 = b.w;
        }
        reinterpret_cast<uint2*>(fp8_out)[idx] =
            fp8_pack_f32x8_scaled<IS_E5M2>(f0, f1, f2, f3, f4, f5, f6, f7, 1.0f);
    }

    for (int64_t idx = (vec8 << 3) + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * 256)
    {
        fp8_out[idx] = fp8_cvt_f32_scalar<IS_E5M2>(fp8_elem_to_f32_code(w_in, idx, IN_CODE));
    }
}

template <int IN_CODE>
__global__ __launch_bounds__(256, 4) void fp8_tensor_amax_atomic_kernel(
    const void* __restrict__ w_in,
    uint32_t* __restrict__ amax_bits_out,
    int64_t total_elems)
{
    const int tid = static_cast<int>(threadIdx.x);
    float local_max = 0.0f;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(w_in) & 15u) == 0u);
    const int64_t vec8 = (aligned16 && total_elems >= 8) ? (total_elems >> 3) : 0;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + tid;
         idx < vec8;
         idx += static_cast<int64_t>(gridDim.x) * 256)
    {
        float f0, f1, f2, f3, f4, f5, f6, f7;
        if constexpr (IN_CODE == 0 || IN_CODE == 1) {
            uint4 u = __ldg(reinterpret_cast<const uint4*>(w_in) + idx);
            fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
        } else {
            const float4* in_f4 = reinterpret_cast<const float4*>(w_in);
            float4 a = __ldg(in_f4 + idx * 2);
            float4 b = __ldg(in_f4 + idx * 2 + 1);
            f0 = a.x; f1 = a.y; f2 = a.z; f3 = a.w;
            f4 = b.x; f5 = b.y; f6 = b.z; f7 = b.w;
        }
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    }

    for (int64_t idx = (vec8 << 3) + static_cast<int64_t>(blockIdx.x) * 256 + tid;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * 256)
    {
        local_max = fmaxf(local_max, fabsf(fp8_elem_to_f32_code(w_in, idx, IN_CODE)));
    }

    __shared__ float s_warp[8];
    const float bmax = fp8_block_reduce_max_256(local_max, s_warp, tid);
    if (tid == 0 && bmax > 0.0f) {
        atomicMax(amax_bits_out, __float_as_uint(bmax));
    }
}

template <bool IS_E5M2>
__global__ __launch_bounds__(32) void fp8_finalize_tensor_scale_kernel(float* __restrict__ scale_out) {
    if (threadIdx.x == 0) {
        constexpr float kMax = IS_E5M2 ? kFP8E5M2Max : kFP8E4M3Max;
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(scale_out);
        const float amax = __uint_as_float(bits);
        scale_out[0] = (amax > kFP8ScaleFloor) ? __fdiv_rn(amax, kMax) : 1.0f;
    }
}

template <int IN_CODE, bool IS_E5M2>
__global__ __launch_bounds__(256, 4) void fp8_quant_weight_block_kernel(
    const void* __restrict__ w_in,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ scale_out,
    int64_t rows,
    int64_t cols,
    int block_n,
    int block_k,
    int64_t sb_n,
    int64_t sb_k)
{
    constexpr float kMax    = IS_E5M2 ? kFP8E5M2Max    : kFP8E4M3Max;
    constexpr float kInvMax = IS_E5M2 ? kFP8E5M2InvMax : kFP8E4M3InvMax;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t total_tiles = sb_n * sb_k;
    const bool base_aligned = ((cols & 7) == 0) &&
                              ((reinterpret_cast<uintptr_t>(w_in) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(fp8_out) & 7u) == 0u);
    __shared__ float s_warp[8];

    for (int64_t tile_idx = static_cast<int64_t>(blockIdx.x);
         tile_idx < total_tiles;
         tile_idx += static_cast<int64_t>(gridDim.x))
    {
        const int64_t nb = tile_idx / sb_k;
        const int64_t kb = tile_idx - nb * sb_k;
        const int64_t r0 = nb * block_n;
        const int64_t c0 = kb * block_k;
        const int64_t r_cnt = (rows - r0 < block_n) ? (rows - r0) : static_cast<int64_t>(block_n);
        const int64_t c_cnt = (cols - c0 < block_k) ? (cols - c0) : static_cast<int64_t>(block_k);

        float local_max = 0.0f;
        const bool vec8_ok = base_aligned && ((c0 & 7) == 0) && ((c_cnt & 7) == 0) && (r_cnt > 0) && (c_cnt > 0);

        if (vec8_ok) {
            const int64_t c_v8 = c_cnt >> 3;
            const int64_t tile_v8 = r_cnt * c_v8;
            for (int64_t v_i = tid; v_i < tile_v8; v_i += 256) {
                const int64_t lr  = v_i / c_v8;
                const int64_t lcv = v_i - lr * c_v8;
                const int64_t off = (r0 + lr) * cols + c0 + (lcv << 3);
                float f0, f1, f2, f3, f4, f5, f6, f7;
                if constexpr (IN_CODE == 0 || IN_CODE == 1) {
                    uint4 u = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w_in) + off));
                    fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
                } else {
                    const float4* in_f4 = reinterpret_cast<const float4*>(static_cast<const float*>(w_in) + off);
                    float4 a = __ldg(in_f4);
                    float4 b = __ldg(in_f4 + 1);
                    f0 = a.x; f1 = a.y; f2 = a.z; f3 = a.w;
                    f4 = b.x; f5 = b.y; f6 = b.z; f7 = b.w;
                }
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            }
        } else if (r_cnt > 0 && c_cnt > 0) {
            const int64_t tile_elems = r_cnt * c_cnt;
            for (int64_t e_i = tid; e_i < tile_elems; e_i += 256) {
                const int64_t lr = e_i / c_cnt;
                const int64_t lc = e_i - lr * c_cnt;
                local_max = fmaxf(local_max, fabsf(fp8_elem_to_f32_code(w_in, (r0 + lr) * cols + c0 + lc, IN_CODE)));
            }
        }

        const float amax  = fp8_block_reduce_max_256(local_max, s_warp, tid);
        const float scale = (amax > kFP8ScaleFloor) ? __fdiv_rn(amax, kMax) : 1.0f;
        const float inv_s = (amax > kFP8ScaleFloor) ? __frcp_rn(scale)      : 0.0f;
        if (tid == 0) {
            scale_out[tile_idx] = scale;
        }

        if (vec8_ok) {
            const int64_t c_v8 = c_cnt >> 3;
            const int64_t tile_v8 = r_cnt * c_v8;
            for (int64_t v_i = tid; v_i < tile_v8; v_i += 256) {
                const int64_t lr  = v_i / c_v8;
                const int64_t lcv = v_i - lr * c_v8;
                const int64_t off = (r0 + lr) * cols + c0 + (lcv << 3);
                float f0, f1, f2, f3, f4, f5, f6, f7;
                if constexpr (IN_CODE == 0 || IN_CODE == 1) {
                    uint4 u = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w_in) + off));
                    fp8_unpack_16B_to_f32x4<IN_CODE>(u, f0, f1, f2, f3, f4, f5, f6, f7);
                } else {
                    const float4* in_f4 = reinterpret_cast<const float4*>(static_cast<const float*>(w_in) + off);
                    float4 a = __ldg(in_f4);
                    float4 b = __ldg(in_f4 + 1);
                    f0 = a.x; f1 = a.y; f2 = a.z; f3 = a.w;
                    f4 = b.x; f5 = b.y; f6 = b.z; f7 = b.w;
                }
                *reinterpret_cast<uint2*>(fp8_out + off) =
                    fp8_pack_f32x8_scaled<IS_E5M2>(f0, f1, f2, f3, f4, f5, f6, f7, inv_s);
            }
        } else if (r_cnt > 0 && c_cnt > 0) {
            const int64_t tile_elems = r_cnt * c_cnt;
            for (int64_t e_i = tid; e_i < tile_elems; e_i += 256) {
                const int64_t lr  = e_i / c_cnt;
                const int64_t lc  = e_i - lr * c_cnt;
                const int64_t off = (r0 + lr) * cols + c0 + lc;
                fp8_out[off] = fp8_cvt_f32_scalar<IS_E5M2>(fp8_elem_to_f32_code(w_in, off, IN_CODE) * inv_s);
            }
        }

        if (tile_idx + static_cast<int64_t>(gridDim.x) < total_tiles) {
            __syncthreads();
        }
    }
}

template <int IN_CODE, bool IS_E5M2>
inline int dispatch_fp8_quant_weight_typed(
    cudaStream_t stream,
    const void* w_in,
    uint8_t* fp8_out,
    float* scale_out,
    int scale_mode,
    int block_n,
    int block_k,
    int64_t rows,
    int64_t cols)
{
    const int64_t total_elems = rows * cols;
    if (scale_mode == 0) {
        if (total_elems <= 0) return 0;
        const int64_t ctas = ((total_elems + 2047) >> 11);
        const uint32_t blocks = static_cast<uint32_t>(ctas < 1 ? 1 : (ctas > 65535 ? 65535 : ctas));
        fp8_quant_unscaled_kernel<IN_CODE, IS_E5M2><<<blocks, 256, 0, stream>>>(w_in, fp8_out, total_elems);
        return 0;
    }
    if (scale_mode == 1) {
        cudaError_t m_err = cudaMemsetAsync(scale_out, 0, sizeof(uint32_t), stream);
        if (m_err != cudaSuccess) return static_cast<int>(m_err);
        if (total_elems > 0) {
            const int64_t ctas = (total_elems + 2047) >> 11;
            const uint32_t blocks = static_cast<uint32_t>(ctas < 1 ? 1 : (ctas > 1024 ? 1024 : ctas));
            fp8_tensor_amax_atomic_kernel<IN_CODE><<<blocks, 256, 0, stream>>>(
                w_in, reinterpret_cast<uint32_t*>(scale_out), total_elems
            );
        }
        fp8_finalize_tensor_scale_kernel<IS_E5M2><<<1, 32, 0, stream>>>(scale_out);
        return dispatch_fp8_quant_act_static_typed<IN_CODE, IS_E5M2>(stream, w_in, scale_out, fp8_out, total_elems);
    }
    if (scale_mode == 2) {
        return dispatch_fp8_quant_act_dynamic_typed<IN_CODE, IS_E5M2>(stream, w_in, fp8_out, scale_out, rows, cols);
    }
    if (scale_mode == 3) {
        if (block_n <= 0 || block_k <= 0) return -2;
        if (rows <= 0 || cols <= 0) return 0;
        const int64_t sb_n = (rows + block_n - 1) / block_n;
        const int64_t sb_k = (cols + block_k - 1) / block_k;
        const int64_t total_tiles = sb_n * sb_k;
        if (total_tiles <= 0) return 0;
        const uint32_t blocks = static_cast<uint32_t>(total_tiles > 1048576 ? 1048576 : total_tiles);
        fp8_quant_weight_block_kernel<IN_CODE, IS_E5M2><<<blocks, 256, 0, stream>>>(
            w_in, fp8_out, scale_out, rows, cols, block_n, block_k, sb_n, sb_k
        );
        return 0;
    }
    return -1;
}

inline int launch_fp8_quant_weight_impl(
    cudaStream_t stream,
    int in_type_code,
    const void* w_in,
    uint8_t* fp8_out,
    float* scale_out,
    int scale_mode,
    int block_n,
    int block_k,
    int64_t rows,
    int64_t cols,
    bool is_e5m2)
{
    if (!is_e5m2) {
        switch (in_type_code) {
            case 0: return dispatch_fp8_quant_weight_typed<0, false>(stream, w_in, fp8_out, scale_out, scale_mode, block_n, block_k, rows, cols);
            case 1: return dispatch_fp8_quant_weight_typed<1, false>(stream, w_in, fp8_out, scale_out, scale_mode, block_n, block_k, rows, cols);
            case 2: return dispatch_fp8_quant_weight_typed<2, false>(stream, w_in, fp8_out, scale_out, scale_mode, block_n, block_k, rows, cols);
            default: return -1;
        }
    } else {
        switch (in_type_code) {
            case 0: return dispatch_fp8_quant_weight_typed<0, true>(stream, w_in, fp8_out, scale_out, scale_mode, block_n, block_k, rows, cols);
            case 1: return dispatch_fp8_quant_weight_typed<1, true>(stream, w_in, fp8_out, scale_out, scale_mode, block_n, block_k, rows, cols);
            case 2: return dispatch_fp8_quant_weight_typed<2, true>(stream, w_in, fp8_out, scale_out, scale_mode, block_n, block_k, rows, cols);
            default: return -1;
        }
    }
}

#endif // defined(RAY_FP8_TU_UNPACK_QUANT)

#if defined(RAY_FP8_TU_EPILOGUE)

// ============================================================================
// 4. Factorized `torch._scaled_mm` Rescaling + Bias Epilogue (`128`-bit Vectorized)
//    Computes `out[r, c] = mm_out[r, c] * (global_scale * x_s[r|0] * w_s[c|0|1]) + bias[c]`
// ============================================================================

template <int MM_CODE, int OUT_CODE>
__global__ __launch_bounds__(256, 4) void fp8_rescale_epilogue_vec8_kernel(
    const void* __restrict__ mm_out,
    const float* __restrict__ x_scale,
    bool x_per_row,
    const float* __restrict__ w_scale,
    int w_scale_mode, // 0 = none (1.0f), 1 = scalar [1], 2 = per-col [N]
    float global_scale,
    const void* __restrict__ bias_ptr,
    int bias_type_code,
    void* __restrict__ out_ptr,
    int64_t rows,
    int64_t cols_vec8)
{
    const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = rows * cols_vec8;
    if (idx >= total) return;

    const int64_t r  = idx / cols_vec8;
    const int64_t cv = idx - r * cols_vec8;
    const int64_t c0 = cv << 3;

    const float sx = global_scale * __ldg(x_scale + (x_per_row ? r : 0));

    float sw0 = 1.0f, sw1 = 1.0f, sw2 = 1.0f, sw3 = 1.0f;
    float sw4 = 1.0f, sw5 = 1.0f, sw6 = 1.0f, sw7 = 1.0f;
    if (w_scale_mode == 1) {
        const float sw = __ldg(w_scale);
        sw0 = sw1 = sw2 = sw3 = sw4 = sw5 = sw6 = sw7 = sw;
    } else if (w_scale_mode == 2) {
        const float4 wa = __ldg(reinterpret_cast<const float4*>(w_scale + c0));
        const float4 wb = __ldg(reinterpret_cast<const float4*>(w_scale + c0 + 4));
        sw0 = wa.x; sw1 = wa.y; sw2 = wa.z; sw3 = wa.w;
        sw4 = wb.x; sw5 = wb.y; sw6 = wb.z; sw7 = wb.w;
    }

    float m0, m1, m2, m3, m4, m5, m6, m7;
    if constexpr (MM_CODE == 0 || MM_CODE == 1) {
        uint4 u = __ldg(reinterpret_cast<const uint4*>(mm_out) + idx);
        fp8_unpack_16B_to_f32x4<MM_CODE>(u, m0, m1, m2, m3, m4, m5, m6, m7);
    } else {
        const float4* mm_f4 = reinterpret_cast<const float4*>(mm_out);
        float4 a = __ldg(mm_f4 + idx * 2);
        float4 b = __ldg(mm_f4 + idx * 2 + 1);
        m0 = a.x; m1 = a.y; m2 = a.z; m3 = a.w;
        m4 = b.x; m5 = b.y; m6 = b.z; m7 = b.w;
    }

    float y0 = m0 * (sx * sw0);
    float y1 = m1 * (sx * sw1);
    float y2 = m2 * (sx * sw2);
    float y3 = m3 * (sx * sw3);
    float y4 = m4 * (sx * sw4);
    float y5 = m5 * (sx * sw5);
    float y6 = m6 * (sx * sw6);
    float y7 = m7 * (sx * sw7);

    if (bias_ptr != nullptr) {
        if (bias_type_code == 1) {
            uint4 bu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(bias_ptr) + c0));
            float b0, b1, b2, b3, b4, b5, b6, b7;
            fp8_unpack_16B_to_f32x4<1>(bu, b0, b1, b2, b3, b4, b5, b6, b7);
            y0 += b0; y1 += b1; y2 += b2; y3 += b3;
            y4 += b4; y5 += b5; y6 += b6; y7 += b7;
        } else if (bias_type_code == 0) {
            uint4 bu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(bias_ptr) + c0));
            float b0, b1, b2, b3, b4, b5, b6, b7;
            fp8_unpack_16B_to_f32x4<0>(bu, b0, b1, b2, b3, b4, b5, b6, b7);
            y0 += b0; y1 += b1; y2 += b2; y3 += b3;
            y4 += b4; y5 += b5; y6 += b6; y7 += b7;
        } else {
            const float4 ba = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(bias_ptr) + c0));
            const float4 bb = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(bias_ptr) + c0 + 4));
            y0 += ba.x; y1 += ba.y; y2 += ba.z; y3 += ba.w;
            y4 += bb.x; y5 += bb.y; y6 += bb.z; y7 += bb.w;
        }
    }

    if constexpr (OUT_CODE == 0 || OUT_CODE == 1) {
        reinterpret_cast<uint4*>(out_ptr)[idx] =
            fp8_pack_f32x8_to_16B<OUT_CODE>(y0, y1, y2, y3, y4, y5, y6, y7);
    } else {
        float4* out_f4 = reinterpret_cast<float4*>(out_ptr);
        out_f4[idx * 2]     = make_float4(y0, y1, y2, y3);
        out_f4[idx * 2 + 1] = make_float4(y4, y5, y6, y7);
    }
}

__global__ __launch_bounds__(256, 4) void fp8_rescale_epilogue_scalar_kernel(
    int mm_code,
    int out_code,
    const void* __restrict__ mm_out,
    const float* __restrict__ x_scale,
    bool x_per_row,
    const float* __restrict__ w_scale,
    int w_scale_mode,
    float global_scale,
    const void* __restrict__ bias_ptr,
    int bias_type_code,
    void* __restrict__ out_ptr,
    int64_t rows,
    int64_t cols)
{
    const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx >= total) return;

    const int64_t r = idx / cols;
    const int64_t c = idx - r * cols;
    const float sx = global_scale * __ldg(x_scale + (x_per_row ? r : 0));
    float sw = 1.0f;
    if (w_scale_mode == 1) sw = __ldg(w_scale);
    else if (w_scale_mode == 2) sw = __ldg(w_scale + c);

    float y = fp8_elem_to_f32_code(mm_out, idx, mm_code) * (sx * sw);
    if (bias_ptr != nullptr) {
        y += fp8_elem_to_f32_code(bias_ptr, c, bias_type_code);
    }
    fp8_store_f32_code(out_ptr, idx, y, out_code);
}

inline int launch_fp8_rescale_epilogue_impl(
    cudaStream_t stream,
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
    int64_t cols)
{
    if (rows <= 0 || cols <= 0) return 0;
    const bool aligned8 = ((cols & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(mm_out) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u) &&
                          (w_scale_mode != 2 || (reinterpret_cast<uintptr_t>(w_scale) & 15u) == 0u) &&
                          (bias_ptr == nullptr || (reinterpret_cast<uintptr_t>(bias_ptr) & 15u) == 0u);
    if (aligned8) {
        const int64_t cols_vec8 = cols >> 3;
        const int64_t total_v8  = rows * cols_vec8;
        const uint32_t blocks   = static_cast<uint32_t>((total_v8 + 255) >> 8);
        const int combo = mm_type_code * 3 + out_type_code;
        switch (combo) {
            case 0: fp8_rescale_epilogue_vec8_kernel<0, 0><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            case 1: fp8_rescale_epilogue_vec8_kernel<0, 1><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            case 2: fp8_rescale_epilogue_vec8_kernel<0, 2><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            case 3: fp8_rescale_epilogue_vec8_kernel<1, 0><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            case 4: fp8_rescale_epilogue_vec8_kernel<1, 1><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            case 5: fp8_rescale_epilogue_vec8_kernel<1, 2><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            case 6: fp8_rescale_epilogue_vec8_kernel<2, 0><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            case 7: fp8_rescale_epilogue_vec8_kernel<2, 1><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            case 8: fp8_rescale_epilogue_vec8_kernel<2, 2><<<blocks, 256, 0, stream>>>(mm_out, x_scale, x_per_row, w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols_vec8); return 0;
            default: break;
        }
    }

    const int64_t total = rows * cols;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) >> 8);
    fp8_rescale_epilogue_scalar_kernel<<<blocks, 256, 0, stream>>>(
        mm_type_code, out_type_code, mm_out, x_scale, x_per_row,
        w_scale, w_scale_mode, global_scale, bias_ptr, bias_type_code, out_ptr, rows, cols
    );
    return 0;
}

#endif // defined(RAY_FP8_TU_EPILOGUE)

#if defined(RAY_FP8_TU_GEMM)

// ============================================================================
// 5. Zero-Unpack Small-M / Unaligned `FP8 x FP8` GEMV (`BM_GEMV = 8` in `grid.y`)
//    Prevents `BF16` weight unpack on `M = 1..16` (`adaLN`, LLM decode) & odd `(N, K)`!
// ============================================================================

template <bool X_E5M2, bool W_E5M2>
__global__ __launch_bounds__(256, 2) void fp8_small_m_gemv_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ x_scale,
    int x_scale_mode, // 0 = none (1.0f), 1 = scalar [1], 2 = per-row [M], 3 = blockwise [M, sb_k]
    const float* __restrict__ w_scale,
    int w_scale_mode, // 0 = none (1.0f), 1 = scalar [1], 2 = per-row [N], 3 = blockwise [sb_n, sb_k]
    int block_n,
    int block_k,
    int64_t x_sb_k,
    int64_t w_sb_k,
    const void* __restrict__ bias_ptr,
    int bias_type_code,
    void* __restrict__ out_ptr,
    int out_type_code,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim)
{
    // 8 warps per CTA; each warp computes `n = blockIdx.x * 8 + wid` for up to 8 M-rows `m0..m0+7`.
    const int wid  = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t n  = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * 8;
    if (n >= n_cols || m0 >= m_rows) return;

    const int m_cnt = static_cast<int>((m_rows - m0 < 8) ? (m_rows - m0) : 8);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    float sw_fixed = 1.0f;
    if (w_scale_mode == 1) sw_fixed = __ldg(w_scale);
    else if (w_scale_mode == 2) sw_fixed = __ldg(w_scale + n);
    const int64_t nb = (w_scale_mode == 3 && block_n > 0) ? (n / block_n) : 0;

    float sx0 = 1.0f, sx1 = 1.0f, sx2 = 1.0f, sx3 = 1.0f;
    float sx4 = 1.0f, sx5 = 1.0f, sx6 = 1.0f, sx7 = 1.0f;
    if (x_scale_mode == 1) {
        const float s0 = __ldg(x_scale);
        sx0 = sx1 = sx2 = sx3 = sx4 = sx5 = sx6 = sx7 = s0;
    } else if (x_scale_mode == 2) {
        if (0 < m_cnt) sx0 = __ldg(x_scale + m0 + 0);
        if (1 < m_cnt) sx1 = __ldg(x_scale + m0 + 1);
        if (2 < m_cnt) sx2 = __ldg(x_scale + m0 + 2);
        if (3 < m_cnt) sx3 = __ldg(x_scale + m0 + 3);
        if (4 < m_cnt) sx4 = __ldg(x_scale + m0 + 4);
        if (5 < m_cnt) sx5 = __ldg(x_scale + m0 + 5);
        if (6 < m_cnt) sx6 = __ldg(x_scale + m0 + 6);
        if (7 < m_cnt) sx7 = __ldg(x_scale + m0 + 7);
    }

    const uint8_t* w_row = w_fp8 + n * k_dim;
    const bool aligned4 = ((k_dim & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(x_fp8) & 3u) == 0u) &&
                          (w_scale_mode != 3 || (block_k & 3) == 0) &&
                          (x_scale_mode != 3 || (block_k & 3) == 0);

    #define RAY_FP8_GEMV_ACC4(MI, ACCV, SXV) \
        if ((MI) < m_cnt) { \
            const uint32_t xu = __ldg(reinterpret_cast<const uint32_t*>(x_fp8 + (m0 + (MI)) * k_dim) + kv); \
            float4 xf = fp8_u32_to_f32x4<X_E5M2>(xu); \
            float dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, fmaf(xf.z, wf.z, xf.w * wf.w))); \
            float sx = (x_scale_mode == 3) ? __ldg(x_scale + (m0 + (MI)) * x_sb_k + kb) : (SXV); \
            (ACCV) = fmaf(dot, sx, (ACCV)); \
        }

    #define RAY_FP8_GEMV_ACC1(MI, ACCV, SXV) \
        if ((MI) < m_cnt) { \
            const float xf = fp8_u8_to_f32<X_E5M2>(__ldg(x_fp8 + (m0 + (MI)) * k_dim + k)); \
            float sx = (x_scale_mode == 3) ? __ldg(x_scale + (m0 + (MI)) * x_sb_k + kb) : (SXV); \
            (ACCV) = fmaf(xf * wf, sx, (ACCV)); \
        }

    if (aligned4) {
        const int64_t k_vec4 = k_dim >> 2;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
        for (int64_t kv = lane; kv < k_vec4; kv += 32) {
            const int64_t k  = kv << 2;
            const int64_t kb = (w_scale_mode == 3 || x_scale_mode == 3) ? (k / block_k) : 0;
            const float sw   = (w_scale_mode == 3) ? __ldg(w_scale + nb * w_sb_k + kb) : sw_fixed;
            float4 wf = fp8_u32_to_f32x4<W_E5M2>(__ldg(w_u32 + kv));
            wf.x *= sw; wf.y *= sw; wf.z *= sw; wf.w *= sw;

            RAY_FP8_GEMV_ACC4(0, acc0, sx0);
            RAY_FP8_GEMV_ACC4(1, acc1, sx1);
            RAY_FP8_GEMV_ACC4(2, acc2, sx2);
            RAY_FP8_GEMV_ACC4(3, acc3, sx3);
            RAY_FP8_GEMV_ACC4(4, acc4, sx4);
            RAY_FP8_GEMV_ACC4(5, acc5, sx5);
            RAY_FP8_GEMV_ACC4(6, acc6, sx6);
            RAY_FP8_GEMV_ACC4(7, acc7, sx7);
        }
    } else {
        for (int64_t k = lane; k < k_dim; k += 32) {
            const int64_t kb = (w_scale_mode == 3 || x_scale_mode == 3) ? (k / block_k) : 0;
            const float sw   = (w_scale_mode == 3) ? __ldg(w_scale + nb * w_sb_k + kb) : sw_fixed;
            const float wf   = fp8_u8_to_f32<W_E5M2>(__ldg(w_row + k)) * sw;

            RAY_FP8_GEMV_ACC1(0, acc0, sx0);
            RAY_FP8_GEMV_ACC1(1, acc1, sx1);
            RAY_FP8_GEMV_ACC1(2, acc2, sx2);
            RAY_FP8_GEMV_ACC1(3, acc3, sx3);
            RAY_FP8_GEMV_ACC1(4, acc4, sx4);
            RAY_FP8_GEMV_ACC1(5, acc5, sx5);
            RAY_FP8_GEMV_ACC1(6, acc6, sx6);
            RAY_FP8_GEMV_ACC1(7, acc7, sx7);
        }
    }

    #undef RAY_FP8_GEMV_ACC4
    #undef RAY_FP8_GEMV_ACC1

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, mask);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, mask);
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, mask);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, mask);
        acc4 += __shfl_xor_sync(0xffffffffu, acc4, mask);
        acc5 += __shfl_xor_sync(0xffffffffu, acc5, mask);
        acc6 += __shfl_xor_sync(0xffffffffu, acc6, mask);
        acc7 += __shfl_xor_sync(0xffffffffu, acc7, mask);
    }

    if (lane == 0) {
        const float b_val = (bias_ptr != nullptr) ? fp8_elem_to_f32_code(bias_ptr, n, bias_type_code) : 0.0f;
        if (0 < m_cnt) fp8_store_f32_code(out_ptr, (m0 + 0) * n_cols + n, acc0 + b_val, out_type_code);
        if (1 < m_cnt) fp8_store_f32_code(out_ptr, (m0 + 1) * n_cols + n, acc1 + b_val, out_type_code);
        if (2 < m_cnt) fp8_store_f32_code(out_ptr, (m0 + 2) * n_cols + n, acc2 + b_val, out_type_code);
        if (3 < m_cnt) fp8_store_f32_code(out_ptr, (m0 + 3) * n_cols + n, acc3 + b_val, out_type_code);
        if (4 < m_cnt) fp8_store_f32_code(out_ptr, (m0 + 4) * n_cols + n, acc4 + b_val, out_type_code);
        if (5 < m_cnt) fp8_store_f32_code(out_ptr, (m0 + 5) * n_cols + n, acc5 + b_val, out_type_code);
        if (6 < m_cnt) fp8_store_f32_code(out_ptr, (m0 + 6) * n_cols + n, acc6 + b_val, out_type_code);
        if (7 < m_cnt) fp8_store_f32_code(out_ptr, (m0 + 7) * n_cols + n, acc7 + b_val, out_type_code);
    }
}

inline int launch_fp8_small_m_gemv_impl(
    cudaStream_t stream,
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
    int64_t k_dim)
{
    if (m_rows <= 0 || n_cols <= 0) return 0;
    dim3 grid(static_cast<uint32_t>((n_cols + 7) >> 3), static_cast<uint32_t>((m_rows + 7) >> 3));
    dim3 block(256);
    const int fmt = (x_is_e5m2 ? 2 : 0) | (w_is_e5m2 ? 1 : 0);
    switch (fmt) {
        case 0: fp8_small_m_gemv_kernel<false, false><<<grid, block, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, out_type_code, m_rows, n_cols, k_dim); return 0;
        case 1: fp8_small_m_gemv_kernel<false, true><<<grid, block, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, out_type_code, m_rows, n_cols, k_dim); return 0;
        case 2: fp8_small_m_gemv_kernel<true, false><<<grid, block, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, out_type_code, m_rows, n_cols, k_dim); return 0;
        case 3: fp8_small_m_gemv_kernel<true, true><<<grid, block, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, out_type_code, m_rows, n_cols, k_dim); return 0;
        default: return -1;
    }
}

// ============================================================================
// 6. Zero-Unpack, Zero-Spill `128x64` Block-Scaled `FP8 E4M3` Tensor-Core GEMM
//    (`BM = 128, BN = 64, BK = 64`, `256` threads = `8` warps `[4x2]`, `2 CTAs/SM`)
//
//    - On `SM120a` (RTX 5090): full-rate `QMMA.SF.16832.F32.E4M3.E4M3.E8` (`0x7F7F7F7Fu`).
//    - On `SM89` / `SM90`: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`.
//    - Each warp computes `[WM = 32, WN = 32]` (`acc[2][4][4]` = ONLY `32` FP32 regs!)
//      with `8` scratch regs `t0[4], t1[4]`, staying comfortably below `112` regs at
//      `2 CTAs/SM` (`512 threads/SM`, `0 B` stack, `0 B` spills!).
// ============================================================================

__device__ __forceinline__ int fp8_swz_col16(int row, int col16) {
    return col16 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ void fp8_cp_async_pred_16B(uint32_t smem_addr, const void* gmem_ptr, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int src_sz = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_sz)
    );
#else
    if (valid) {
        *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void fp8_mma_m16n8k32_e4m3_accum(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint32_t kUnitUE8M0 = 0x7F7F7F7Fu;
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(d, a, b, c, kUnitUE8M0, kUnitUE8M0);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    mma_m16n8k32_e4m3_f32(d, a, b, c);
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ uint4 fp8_load_unaligned_16B(
    const uint8_t* gmem_base,
    int64_t gr,
    int64_t gk,
    int64_t max_rows,
    int64_t k_dim)
{
    if (gr >= max_rows) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    const uint8_t* row_p = gmem_base + gr * k_dim;
    auto ld_u32 = [&](int off) -> uint32_t {
        uint32_t b0 = (gk + off + 0 < k_dim) ? static_cast<uint32_t>(__ldg(row_p + gk + off + 0)) : 0u;
        uint32_t b1 = (gk + off + 1 < k_dim) ? static_cast<uint32_t>(__ldg(row_p + gk + off + 1)) : 0u;
        uint32_t b2 = (gk + off + 2 < k_dim) ? static_cast<uint32_t>(__ldg(row_p + gk + off + 2)) : 0u;
        uint32_t b3 = (gk + off + 3 < k_dim) ? static_cast<uint32_t>(__ldg(row_p + gk + off + 3)) : 0u;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    return make_uint4(ld_u32(0), ld_u32(4), ld_u32(8), ld_u32(12));
}

template <int ROWS, bool ALIGNED16>
__device__ __forceinline__ void fp8_stage_tile_Rx64(
    uint8_t* smem_tile,
    const uint8_t* gmem_base,
    int64_t row0,
    int64_t k0,
    int64_t max_rows,
    int64_t k_dim,
    int tid)
{
    constexpr int PASSES = (ROWS * 4) / 256;
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int chunk = tid + p * 256;
        const int r     = chunk >> 2;
        const int c16   = chunk & 3;
        const int c_swz = fp8_swz_col16(r, c16);
        const int64_t gr = row0 + r;
        const int64_t gk = k0 + (c16 << 4);
        uint8_t* dst_ptr = smem_tile + (r << 6) + (c_swz << 4);

        if constexpr (ALIGNED16) {
            const bool valid = (gr < max_rows) && (gk + 16 <= k_dim);
            const void* src_ptr = valid ? static_cast<const void*>(gmem_base + gr * k_dim + gk)
                                        : static_cast<const void*>(gmem_base);
            fp8_cp_async_pred_16B(smem_u32_addr(dst_ptr), src_ptr, valid);
        } else {
            *reinterpret_cast<uint4*>(dst_ptr) = fp8_load_unaligned_16B(gmem_base, gr, gk, max_rows, k_dim);
        }
    }
}

__device__ __forceinline__ void fp8_stage_scales_128x64(
    float* s_x_sc,
    float* s_w_sc,
    const float* x_scale,
    int x_scale_mode, // 0=1.0, 1=scalar, 2=per-row [M], 3=block [M, x_sb_k]
    const float* w_scale,
    int w_scale_mode, // 0=1.0, 1=scalar, 2=per-row [N], 3=block [sb_n, w_sb_k]
    int64_t m0,
    int64_t n0,
    int64_t k0,
    int block_n,
    int block_k,
    int64_t m_rows,
    int64_t n_cols,
    int64_t x_sb_k,
    int64_t w_sb_k,
    int tid)
{
    if (tid < 128) {
        const int64_t gm = m0 + tid;
        float sx = 1.0f;
        if (gm < m_rows) {
            if (x_scale_mode == 1) sx = __ldg(x_scale);
            else if (x_scale_mode == 2) sx = __ldg(x_scale + gm);
            else if (x_scale_mode == 3) sx = __ldg(x_scale + gm * x_sb_k + (k0 / block_k));
        }
        s_x_sc[tid] = sx;
    } else if (tid < 192) {
        const int tn = tid - 128;
        const int64_t gn = n0 + tn;
        float sw = 1.0f;
        if (gn < n_cols) {
            if (w_scale_mode == 1) sw = __ldg(w_scale);
            else if (w_scale_mode == 2) sw = __ldg(w_scale + gn);
            else if (w_scale_mode == 3) sw = __ldg(w_scale + (gn / block_n) * w_sb_k + (k0 / block_k));
        }
        s_w_sc[tn] = sw;
    }
}

template <int OUT_CODE, bool ALIGNED16>
__global__ __launch_bounds__(256, 2) void fp8_block128_mma_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ x_scale,
    int x_scale_mode,
    const float* __restrict__ w_scale,
    int w_scale_mode,
    int block_n,
    int block_k,
    int64_t x_sb_k,
    int64_t w_sb_k,
    const void* __restrict__ bias_ptr,
    int bias_type_code,
    void* __restrict__ out_ptr,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim,
    int num_m_blocks,
    int num_n_blocks)
{
    // L2-friendly grouped 2D CTA swizzle (`GROUP_M = 8`, `BM = 128, BN = 64`).
    const int pid       = static_cast<int>(blockIdx.x);
    constexpr int GRP_M = 8;
    const int num_pid_in_grp = GRP_M * num_n_blocks;
    const int grp_id         = pid / num_pid_in_grp;
    const int first_pid_m    = grp_id * GRP_M;
    const int grp_sz_m       = ((num_m_blocks - first_pid_m) < GRP_M) ? (num_m_blocks - first_pid_m) : GRP_M;
    const int pid_in_grp     = pid - grp_id * num_pid_in_grp;
    const int pid_m          = first_pid_m + (pid_in_grp % grp_sz_m);
    const int pid_n          = pid_in_grp / grp_sz_m;

    const int64_t m0 = static_cast<int64_t>(pid_m) << 7;
    const int64_t n0 = static_cast<int64_t>(pid_n) << 6;
    if (m0 >= m_rows || n0 >= n_cols) return;

    // 25.5 KiB static shared memory -> 2 CTAs/SM = 51.0 KiB, ~96 regs/thread, 0 B spills!
    __shared__ alignas(16) uint8_t sA[2][128 * 64];
    __shared__ alignas(16) uint8_t sB[2][64 * 64];
    __shared__ alignas(16) float   s_x_sc[2][128];
    __shared__ alignas(16) float   s_w_sc[2][64];

    const int tid      = static_cast<int>(threadIdx.x);
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m0  = (wid >> 1) << 5; // 4 M-warps * 32 = 128
    const int warp_n0  = (wid & 1)  << 5; // 2 N-warps * 32 = 64
    const int mat_id   = lane >> 3;
    const int sub_row  = lane & 7;
    const int group_id = lane >> 2;
    const int tid4     = lane & 3;

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    const int num_k_tiles = static_cast<int>((k_dim + 63) >> 6);

    fp8_stage_tile_Rx64<128, ALIGNED16>(sA[0], x_fp8, m0, 0, m_rows, k_dim, tid);
    fp8_stage_tile_Rx64<64,  ALIGNED16>(sB[0], w_fp8, n0, 0, n_cols, k_dim, tid);
    fp8_stage_scales_128x64(
        s_x_sc[0], s_w_sc[0], x_scale, x_scale_mode, w_scale, w_scale_mode,
        m0, n0, 0, block_n, block_k, m_rows, n_cols, x_sb_k, w_sb_k, tid
    );
    if constexpr (ALIGNED16) {
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;

        if (kt + 1 < num_k_tiles) {
            const int64_t next_k0 = static_cast<int64_t>(kt + 1) << 6;
            fp8_stage_tile_Rx64<128, ALIGNED16>(sA[nxt], x_fp8, m0, next_k0, m_rows, k_dim, tid);
            fp8_stage_tile_Rx64<64,  ALIGNED16>(sB[nxt], w_fp8, n0, next_k0, n_cols, k_dim, tid);
            fp8_stage_scales_128x64(
                s_x_sc[nxt], s_w_sc[nxt], x_scale, x_scale_mode, w_scale, w_scale_mode,
                m0, n0, next_k0, block_n, block_k, m_rows, n_cols, x_sb_k, w_sb_k, tid
            );
            if constexpr (ALIGNED16) {
                cp_async_commit();
            }
        }

        uint32_t a0[2][4];
        uint32_t a1[2][4];
        float sx0[2], sx1[2];

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r_base = warp_m0 + (mt << 4);
            const int r_a    = r_base + ((mat_id & 1) << 3) + sub_row;
            const int c0_swz = fp8_swz_col16(r_a, (mat_id >> 1));
            const int c1_swz = fp8_swz_col16(r_a, 2 + (mat_id >> 1));

            ldmatrix_x4_b16(
                a0[mt][0], a0[mt][1], a0[mt][2], a0[mt][3],
                smem_u32_addr(&sA[cur][(r_a << 6) + (c0_swz << 4)])
            );
            ldmatrix_x4_b16(
                a1[mt][0], a1[mt][1], a1[mt][2], a1[mt][3],
                smem_u32_addr(&sA[cur][(r_a << 6) + (c1_swz << 4)])
            );
            sx0[mt] = s_x_sc[cur][r_base + group_id];
            sx1[mt] = s_x_sc[cur][r_base + group_id + 8];
        }

        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int b_base  = warp_n0 + (g << 4);
            const int r_b     = b_base + ((mat_id >> 1) << 3) + sub_row;
            const int cb0_swz = fp8_swz_col16(r_b, (mat_id & 1));
            const int cb1_swz = fp8_swz_col16(r_b, 2 + (mat_id & 1));

            uint32_t b0_0[2], b0_1[2], b1_0[2], b1_1[2];
            ldmatrix_x4_b16(
                b0_0[0], b0_0[1], b0_1[0], b0_1[1],
                smem_u32_addr(&sB[cur][(r_b << 6) + (cb0_swz << 4)])
            );
            ldmatrix_x4_b16(
                b1_0[0], b1_0[1], b1_1[0], b1_1[1],
                smem_u32_addr(&sB[cur][(r_b << 6) + (cb1_swz << 4)])
            );

            const int nt0 = g << 1;
            const int nt1 = nt0 + 1;
            const float2 sw_pair0 = *reinterpret_cast<const float2*>(&s_w_sc[cur][b_base + (tid4 << 1)]);
            const float2 sw_pair1 = *reinterpret_cast<const float2*>(&s_w_sc[cur][b_base + 8 + (tid4 << 1)]);

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                fp8_mma_m16n8k32_e4m3_accum(t0, a0[mt], b0_0, t0);
                fp8_mma_m16n8k32_e4m3_accum(t0, a1[mt], b1_0, t0);
                fp8_mma_m16n8k32_e4m3_accum(t1, a0[mt], b0_1, t1);
                fp8_mma_m16n8k32_e4m3_accum(t1, a1[mt], b1_1, t1);

                acc[mt][nt0][0] = fmaf(t0[0], sx0[mt] * sw_pair0.x, acc[mt][nt0][0]);
                acc[mt][nt0][1] = fmaf(t0[1], sx0[mt] * sw_pair0.y, acc[mt][nt0][1]);
                acc[mt][nt0][2] = fmaf(t0[2], sx1[mt] * sw_pair0.x, acc[mt][nt0][2]);
                acc[mt][nt0][3] = fmaf(t0[3], sx1[mt] * sw_pair0.y, acc[mt][nt0][3]);

                acc[mt][nt1][0] = fmaf(t1[0], sx0[mt] * sw_pair1.x, acc[mt][nt1][0]);
                acc[mt][nt1][1] = fmaf(t1[1], sx0[mt] * sw_pair1.y, acc[mt][nt1][1]);
                acc[mt][nt1][2] = fmaf(t1[2], sx1[mt] * sw_pair1.x, acc[mt][nt1][2]);
                acc[mt][nt1][3] = fmaf(t1[3], sx1[mt] * sw_pair1.y, acc[mt][nt1][3]);
            }
        }

        if (kt + 1 < num_k_tiles) {
            if constexpr (ALIGNED16) {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    __syncthreads();

    if (tid < 64) {
        const int64_t gn = n0 + tid;
        s_w_sc[0][tid] = (bias_ptr != nullptr && gn < n_cols)
            ? fp8_elem_to_f32_code(bias_ptr, gn, bias_type_code)
            : 0.0f;
    }
    __syncthreads();

    const bool full_n = (n0 + 64 <= n_cols) && ((n_cols & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);

    if constexpr (OUT_CODE == 0 || OUT_CODE == 1) {
        // Each warp stages `[16, 40]` `uint16_t` (`1,280 B` per warp inside `sA`; `40 * 2B = 80B` is 16B-aligned & bank-conflict-free).
        constexpr int EP_STRIDE = 40;
        uint16_t* warp_ep = reinterpret_cast<uint16_t*>(&sA[0][0]) + wid * (16 * EP_STRIDE);

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r_base = warp_m0 + (mt << 4);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c_rel = (nt << 3) + (tid4 << 1);
                const float2 bp = *reinterpret_cast<const float2*>(&s_w_sc[0][warp_n0 + c_rel]);
                const float v00 = acc[mt][nt][0] + bp.x;
                const float v01 = acc[mt][nt][1] + bp.y;
                const float v10 = acc[mt][nt][2] + bp.x;
                const float v11 = acc[mt][nt][3] + bp.y;

                union { uint32_t u; __half2 h2; __nv_bfloat162 b2; } p0, p1;
                if constexpr (OUT_CODE == 0) {
                    p0.h2 = __floats2half2_rn(v00, v01);
                    p1.h2 = __floats2half2_rn(v10, v11);
                } else {
                    p0.b2 = __floats2bfloat162_rn(v00, v01);
                    p1.b2 = __floats2bfloat162_rn(v10, v11);
                }
                *reinterpret_cast<uint32_t*>(&warp_ep[group_id       * EP_STRIDE + c_rel]) = p0.u;
                *reinterpret_cast<uint32_t*>(&warp_ep[(group_id + 8) * EP_STRIDE + c_rel]) = p1.u;
            }
            __syncwarp();

            if (full_n) {
                // 32 lanes: 4 cols of `uint4` (`32` elems) x 8 rows/step x 2 steps = 16 rows!
                const int sub_r = lane >> 2;
                const int c8    = (lane & 3) << 3;
                uint16_t* out_u16 = static_cast<uint16_t*>(out_ptr);
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = (s << 3) + sub_r;
                    const int64_t gm = m0 + r_base + r;
                    if (gm < m_rows) {
                        uint4 v = *reinterpret_cast<const uint4*>(&warp_ep[r * EP_STRIDE + c8]);
                        *reinterpret_cast<uint4*>(out_u16 + gm * n_cols + n0 + warp_n0 + c8) = v;
                    }
                }
            } else {
                uint16_t* out_u16 = static_cast<uint16_t*>(out_ptr);
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const int64_t gm = m0 + r_base + r;
                    if (gm < m_rows) {
                        const int64_t gn = n0 + warp_n0 + lane;
                        if (gn < n_cols) {
                            out_u16[gm * n_cols + gn] = warp_ep[r * EP_STRIDE + lane];
                        }
                    }
                }
            }
            __syncwarp();
        }
    } else {
        float* out_f32 = static_cast<float*>(out_ptr);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int64_t gm0 = m0 + warp_m0 + (mt << 4) + group_id;
            const int64_t gm1 = gm0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c_rel = (nt << 3) + (tid4 << 1);
                const int64_t gn0 = n0 + warp_n0 + c_rel;
                const float2 bp = *reinterpret_cast<const float2*>(&s_w_sc[0][warp_n0 + c_rel]);
                if (gm0 < m_rows) {
                    if (gn0     < n_cols) out_f32[gm0 * n_cols + gn0]     = acc[mt][nt][0] + bp.x;
                    if (gn0 + 1 < n_cols) out_f32[gm0 * n_cols + gn0 + 1] = acc[mt][nt][1] + bp.y;
                }
                if (gm1 < m_rows) {
                    if (gn0     < n_cols) out_f32[gm1 * n_cols + gn0]     = acc[mt][nt][2] + bp.x;
                    if (gn0 + 1 < n_cols) out_f32[gm1 * n_cols + gn0 + 1] = acc[mt][nt][3] + bp.y;
                }
            }
        }
    }
}

inline int launch_fp8_block128_mma_impl(
    cudaStream_t stream,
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
    int64_t k_dim)
{
    if (m_rows <= 0 || n_cols <= 0) return 0;
    const int num_m_blocks = static_cast<int>((m_rows + 127) >> 7);
    const int num_n_blocks = static_cast<int>((n_cols + 63) >> 6);
    const uint32_t total_ctas = static_cast<uint32_t>(num_m_blocks * num_n_blocks);
    const bool aligned16 = ((k_dim & 15) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x_fp8) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w_fp8) & 15u) == 0u);

    if (aligned16) {
        switch (out_type_code) {
            case 0: fp8_block128_mma_kernel<0, true><<<total_ctas, 256, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim, num_m_blocks, num_n_blocks); return 0;
            case 1: fp8_block128_mma_kernel<1, true><<<total_ctas, 256, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim, num_m_blocks, num_n_blocks); return 0;
            case 2: fp8_block128_mma_kernel<2, true><<<total_ctas, 256, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim, num_m_blocks, num_n_blocks); return 0;
            default: return -1;
        }
    } else {
        switch (out_type_code) {
            case 0: fp8_block128_mma_kernel<0, false><<<total_ctas, 256, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim, num_m_blocks, num_n_blocks); return 0;
            case 1: fp8_block128_mma_kernel<1, false><<<total_ctas, 256, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim, num_m_blocks, num_n_blocks); return 0;
            case 2: fp8_block128_mma_kernel<2, false><<<total_ctas, 256, 0, stream>>>(x_fp8, w_fp8, x_scale, x_scale_mode, w_scale, w_scale_mode, block_n, block_k, x_sb_k, w_sb_k, bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim, num_m_blocks, num_n_blocks); return 0;
            default: return -1;
        }
    }
}

#endif // defined(RAY_FP8_TU_GEMM)

#if defined(RAY_FP8_TU_EPILOGUE)

// ============================================================================
// 7. Stage-C (`return_fp8=True`) -> `RayFP8Linear` Zero-`BF16` Bridge Kernels
//    Reconciles `(stage_c_fp8 [M, H, D], stage_c_scale [M, H])` directly into:
//      (a) Rowwise `(fp8_row [M, H*D], row_scale [M, 1])` (`factor = 1.0f` lossless on peak head!)
//      (b) Static-scale `fp8_static [M, H*D]` (`0` SMEM, `0` host sync)
//      (c) `1x128` Blockwise `(fp8_blk [M, H*D], blk_scale [M, ceil(H*D/128)])` (`0` SMEM half-warp)
// ============================================================================

template <bool ALIGNED8>
__global__ __launch_bounds__(256, 4) void fp8_stage_c_to_row_kernel(
    const uint8_t* __restrict__ stage_c_fp8,
    const float* __restrict__ stage_c_scale,
    uint8_t* __restrict__ fp8_row_out,
    float* __restrict__ row_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const float* sc_row = stage_c_scale + row * num_heads;

    float local_max_s = 0.0f;
    for (int h = tid; h < num_heads; h += 256) {
        local_max_s = fmaxf(local_max_s, fabsf(__ldg(sc_row + h)));
    }

    __shared__ float s_warp[8];
    const float max_s   = fp8_block_reduce_max_256(local_max_s, s_warp, tid);
    const float row_s   = (max_s > kFP8ScaleFloor) ? max_s : 1.0f;
    const float inv_row = (max_s > kFP8ScaleFloor) ? (1.0f / max_s) : 0.0f;
    if (tid == 0) {
        row_scale_out[row] = row_s;
    }

    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const int64_t base = row * cols;

    if constexpr (ALIGNED8) {
        const int64_t vec8 = cols >> 3;
        const uint2* in_u2 = reinterpret_cast<const uint2*>(stage_c_fp8 + base);
        uint2* out_u2      = reinterpret_cast<uint2*>(fp8_row_out + base);
        for (int64_t cv = tid; cv < vec8; cv += 256) {
            const int h = static_cast<int>((cv << 3) / head_dim);
            const float factor = __ldg(sc_row + h) * inv_row;
            const uint2 u = __ldg(in_u2 + cv);
            const float4 f03 = fp8_u32_to_f32x4<false>(u.x);
            const float4 f47 = fp8_u32_to_f32x4<false>(u.y);
            out_u2[cv] = fp8_pack_f32x8_scaled<false>(
                f03.x, f03.y, f03.z, f03.w, f47.x, f47.y, f47.z, f47.w, factor
            );
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            const int h = static_cast<int>(c / head_dim);
            const float factor = __ldg(sc_row + h) * inv_row;
            const float v = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + c)) * factor;
            fp8_row_out[base + c] = fp8_cvt_f32_scalar<false>(v);
        }
    }
}

inline int launch_fp8_stage_c_to_row_impl(
    cudaStream_t stream,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* fp8_row_out,
    float* row_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    if (rows <= 0 || num_heads <= 0 || head_dim <= 0) return 0;
    const bool aligned8 = ((head_dim & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(stage_c_fp8) & 7u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(fp8_row_out) & 7u) == 0u);
    dim3 grid(static_cast<uint32_t>(rows));
    if (aligned8) {
        fp8_stage_c_to_row_kernel<true><<<grid, 256, 0, stream>>>(
            stage_c_fp8, stage_c_scale, fp8_row_out, row_scale_out, rows, num_heads, head_dim
        );
    } else {
        fp8_stage_c_to_row_kernel<false><<<grid, 256, 0, stream>>>(
            stage_c_fp8, stage_c_scale, fp8_row_out, row_scale_out, rows, num_heads, head_dim
        );
    }
    return 0;
}

template <bool ALIGNED8>
__global__ __launch_bounds__(256, 4) void fp8_stage_c_to_static_kernel(
    const uint8_t* __restrict__ stage_c_fp8,
    const float* __restrict__ stage_c_scale,
    const float* __restrict__ input_scale,
    uint8_t* __restrict__ fp8_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const float s_in   = __ldg(input_scale);
    const float inv_s  = (s_in > kFP8ScaleFloor) ? (1.0f / s_in) : 0.0f;

    if constexpr (ALIGNED8) {
        const int64_t idx      = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        const int64_t cols_v8  = cols >> 3;
        const int64_t total_v8 = rows * cols_v8;
        if (idx >= total_v8) return;

        const int64_t r  = idx / cols_v8;
        const int64_t cv = idx - r * cols_v8;
        const int h      = static_cast<int>((cv << 3) / head_dim);
        const float factor = __ldg(stage_c_scale + r * num_heads + h) * inv_s;

        const uint2 u = __ldg(reinterpret_cast<const uint2*>(stage_c_fp8) + idx);
        const float4 f03 = fp8_u32_to_f32x4<false>(u.x);
        const float4 f47 = fp8_u32_to_f32x4<false>(u.y);
        reinterpret_cast<uint2*>(fp8_out)[idx] = fp8_pack_f32x8_scaled<false>(
            f03.x, f03.y, f03.z, f03.w, f47.x, f47.y, f47.z, f47.w, factor
        );
    } else {
        const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        const int64_t total = rows * cols;
        if (idx >= total) return;

        const int64_t r = idx / cols;
        const int64_t c = idx - r * cols;
        const int h     = static_cast<int>(c / head_dim);
        const float factor = __ldg(stage_c_scale + r * num_heads + h) * inv_s;
        const float v = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + idx)) * factor;
        fp8_out[idx] = fp8_cvt_f32_scalar<false>(v);
    }
}

inline int launch_fp8_stage_c_to_static_impl(
    cudaStream_t stream,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    const float* input_scale,
    uint8_t* fp8_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    if (rows <= 0 || num_heads <= 0 || head_dim <= 0) return 0;
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const bool aligned8 = ((head_dim & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(stage_c_fp8) & 7u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(fp8_out) & 7u) == 0u);
    if (aligned8) {
        const int64_t total_v8 = rows * (cols >> 3);
        const uint32_t blocks  = static_cast<uint32_t>((total_v8 + 255) >> 8);
        fp8_stage_c_to_static_kernel<true><<<blocks, 256, 0, stream>>>(
            stage_c_fp8, stage_c_scale, input_scale, fp8_out, rows, num_heads, head_dim
        );
    } else {
        const int64_t total   = rows * cols;
        const uint32_t blocks = static_cast<uint32_t>((total + 255) >> 8);
        fp8_stage_c_to_static_kernel<false><<<blocks, 256, 0, stream>>>(
            stage_c_fp8, stage_c_scale, input_scale, fp8_out, rows, num_heads, head_dim
        );
    }
    return 0;
}

template <bool ALIGNED8>
__global__ __launch_bounds__(256, 4) void fp8_stage_c_to_block128_kernel(
    const uint8_t* __restrict__ stage_c_fp8,
    const float* __restrict__ stage_c_scale,
    uint8_t* __restrict__ fp8_blk_out,
    float* __restrict__ blk_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim,
    int64_t sb_k)
{
    // 16 half-warps per CTA; each half-warp processes 1 `(row, kb)` 128-element block.
    const int64_t hw_idx  = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    const int64_t total_b = rows * sb_k;
    if (hw_idx >= total_b) return;

    const int sub_lane = static_cast<int>(threadIdx.x & 15);
    const int64_t row  = hw_idx / sb_k;
    const int64_t kb   = hw_idx - row * sb_k;
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const int64_t col0 = (kb << 7) + (sub_lane << 3);
    const int64_t base = row * cols;
    const float* sc_row = stage_c_scale + row * num_heads;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

    if constexpr (ALIGNED8) {
        if (col0 < cols) {
            const int h = static_cast<int>(col0 / head_dim);
            const float sc_h = __ldg(sc_row + h);
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(stage_c_fp8 + base + col0));
            const float4 a = fp8_u32_to_f32x4<false>(u.x);
            const float4 b = fp8_u32_to_f32x4<false>(u.y);
            f0 = a.x * sc_h; f1 = a.y * sc_h; f2 = a.z * sc_h; f3 = a.w * sc_h;
            f4 = b.x * sc_h; f5 = b.y * sc_h; f6 = b.z * sc_h; f7 = b.w * sc_h;
        }
    } else {
        if (col0 + 0 < cols) f0 = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + col0 + 0)) * __ldg(sc_row + ((col0 + 0) / head_dim));
        if (col0 + 1 < cols) f1 = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + col0 + 1)) * __ldg(sc_row + ((col0 + 1) / head_dim));
        if (col0 + 2 < cols) f2 = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + col0 + 2)) * __ldg(sc_row + ((col0 + 2) / head_dim));
        if (col0 + 3 < cols) f3 = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + col0 + 3)) * __ldg(sc_row + ((col0 + 3) / head_dim));
        if (col0 + 4 < cols) f4 = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + col0 + 4)) * __ldg(sc_row + ((col0 + 4) / head_dim));
        if (col0 + 5 < cols) f5 = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + col0 + 5)) * __ldg(sc_row + ((col0 + 5) / head_dim));
        if (col0 + 6 < cols) f6 = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + col0 + 6)) * __ldg(sc_row + ((col0 + 6) / head_dim));
        if (col0 + 7 < cols) f7 = fp8_u8_to_f32<false>(__ldg(stage_c_fp8 + base + col0 + 7)) * __ldg(sc_row + ((col0 + 7) / head_dim));
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
        fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)))
    );
    #pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }

    const float scale = (amax > kFP8ScaleFloor) ? (amax * kFP8E4M3InvMax) : 1.0f;
    const float inv_s = (amax > kFP8ScaleFloor) ? (kFP8E4M3Max / amax)     : 0.0f;
    if (sub_lane == 0) {
        blk_scale_out[hw_idx] = scale;
    }

    if constexpr (ALIGNED8) {
        if (col0 < cols) {
            *reinterpret_cast<uint2*>(fp8_blk_out + base + col0) =
                fp8_pack_f32x8_scaled<false>(f0, f1, f2, f3, f4, f5, f6, f7, inv_s);
        }
    } else {
        if (col0 + 0 < cols) fp8_blk_out[base + col0 + 0] = fp8_cvt_f32_scalar<false>(f0 * inv_s);
        if (col0 + 1 < cols) fp8_blk_out[base + col0 + 1] = fp8_cvt_f32_scalar<false>(f1 * inv_s);
        if (col0 + 2 < cols) fp8_blk_out[base + col0 + 2] = fp8_cvt_f32_scalar<false>(f2 * inv_s);
        if (col0 + 3 < cols) fp8_blk_out[base + col0 + 3] = fp8_cvt_f32_scalar<false>(f3 * inv_s);
        if (col0 + 4 < cols) fp8_blk_out[base + col0 + 4] = fp8_cvt_f32_scalar<false>(f4 * inv_s);
        if (col0 + 5 < cols) fp8_blk_out[base + col0 + 5] = fp8_cvt_f32_scalar<false>(f5 * inv_s);
        if (col0 + 6 < cols) fp8_blk_out[base + col0 + 6] = fp8_cvt_f32_scalar<false>(f6 * inv_s);
        if (col0 + 7 < cols) fp8_blk_out[base + col0 + 7] = fp8_cvt_f32_scalar<false>(f7 * inv_s);
    }
}

inline int launch_fp8_stage_c_to_block128_impl(
    cudaStream_t stream,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* fp8_blk_out,
    float* blk_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    if (rows <= 0 || num_heads <= 0 || head_dim <= 0) return 0;
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const int64_t sb_k = (cols + 127) >> 7;
    const uint32_t grid = static_cast<uint32_t>(((rows * sb_k) + 15) >> 4);
    const bool aligned8 = ((head_dim & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(stage_c_fp8) & 7u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(fp8_blk_out) & 7u) == 0u);
    if (aligned8) {
        fp8_stage_c_to_block128_kernel<true><<<grid, 256, 0, stream>>>(
            stage_c_fp8, stage_c_scale, fp8_blk_out, blk_scale_out, rows, num_heads, head_dim, sb_k
        );
    } else {
        fp8_stage_c_to_block128_kernel<false><<<grid, 256, 0, stream>>>(
            stage_c_fp8, stage_c_scale, fp8_blk_out, blk_scale_out, rows, num_heads, head_dim, sb_k
        );
    }
    return 0;
}

#endif // defined(RAY_FP8_TU_EPILOGUE)

} // namespace fp8_lin
} // namespace ray_attn
