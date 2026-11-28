#pragma once

// ============================================================================
// Complete Zero-Spill GGUF Unpack, Clip-Free Row-Amax, & FP8 / MXFP8 Kernels
//
// Supports all 34 canonical `GGMLQuantizationType` formats + `F8_E4M3` (`-1`):
//   - Legacy 32-elem blocks : Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 (36B & 40B)
//   - K-Quant 256-elem SBs  : Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K
//   - Importance-Matrix IQs : IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
//                             IQ1_S, IQ1_M, IQ4_NL, IQ4_XS
//   - Ternary / Block-FP4   : TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0
//   - Plain Scalar / Float  : F32, F16, BF16, F64, F8_E4M3, I8, I16, I32, I64
//
// Strict Hardware Invariants:
//   1. Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   2. Byte-safe `__ldg` unaligned header loads (`0` `cudaErrorMisalignedAddress`
//      on 17B/18B/22B/34B/50B/54B/66B/74B/82B/98B/110B/210B block strides).
//   3. Zero dynamic per-thread register arrays (`0 B` stack, `0 B` spills).
// ============================================================================

#include "ray_attn_common.cuh"

#if !defined(RAY_GGUF_TU_UNPACK) && !defined(RAY_GGUF_TU_AMAX) && !defined(RAY_GGUF_TU_ACT_EPILOGUE)
#define RAY_GGUF_TU_UNPACK 1
#define RAY_GGUF_TU_AMAX 1
#define RAY_GGUF_TU_ACT_EPILOGUE 1
#endif

#if defined(RAY_GGUF_TU_UNPACK) || defined(RAY_GGUF_TU_AMAX)
#include "ray_attn_gguf_tables.cuh"
#endif

namespace ray_attn {
namespace gguf_cu {

enum GGUFQTypeCode : int {
    QT_F8_E4M3 = -1,
    QT_F32     = 0,
    QT_F16     = 1,
    QT_Q4_0    = 2,
    QT_Q4_1    = 3,
    QT_Q5_0    = 6,
    QT_Q5_1    = 7,
    QT_Q8_0    = 8,
    QT_Q8_1    = 9,
    QT_Q2_K    = 10,
    QT_Q3_K    = 11,
    QT_Q4_K    = 12,
    QT_Q5_K    = 13,
    QT_Q6_K    = 14,
    QT_Q8_K    = 15,
    QT_IQ2_XXS = 16,
    QT_IQ2_XS  = 17,
    QT_IQ3_XXS = 18,
    QT_IQ1_S   = 19,
    QT_IQ4_NL  = 20,
    QT_IQ3_S   = 21,
    QT_IQ2_S   = 22,
    QT_IQ4_XS  = 23,
    QT_I8      = 24,
    QT_I16     = 25,
    QT_I32     = 26,
    QT_I64     = 27,
    QT_F64     = 28,
    QT_IQ1_M   = 29,
    QT_BF16    = 30,
    QT_TQ1_0   = 34,
    QT_TQ2_0   = 35,
    QT_MXFP4   = 39,
    QT_NVFP4   = 40,
    QT_Q1_0    = 41,
};

enum GGUFOutMode : int {
    OUT_FP16    = 0,
    OUT_BF16    = 1,
    OUT_FP32    = 2,
    OUT_FP8_ROW = 3,
    OUT_MXFP8   = 4,
};

// ----------------------------------------------------------------------------
// Alignment-Safe Little-Endian Device Load Primitives
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint8_t ld_u8(const uint8_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ int8_t ld_s8(const uint8_t* p) {
    return static_cast<int8_t>(__ldg(p));
}

__device__ __forceinline__ uint16_t ld_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t ld_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(__ldg(p))
         | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
         | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
         | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ uint64_t ld_u64_le(const uint8_t* p) {
    return static_cast<uint64_t>(ld_u32_le(p)) | (static_cast<uint64_t>(ld_u32_le(p + 4)) << 32);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half_raw hr;
    hr.x = bits;
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    __nv_bfloat16_raw br;
    br.x = bits;
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&br));
}

__device__ __forceinline__ float fp8_e4m3_bits_to_f32(uint8_t bits) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ float ld_f16_le(const uint8_t* p) {
    return fp16_bits_to_f32(ld_u16_le(p));
}

__device__ __forceinline__ float ld_f32_le(const uint8_t* p) {
    return __uint_as_float(ld_u32_le(p));
}

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue4m3_to_fp32_half(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t exp = (static_cast<uint32_t>(x) >> 3) & 0x0Fu;
    float man = static_cast<float>(x & 0x07u);
    float raw = (exp == 0u)
        ? (man * (1.0f / 512.0f))
        : ((1.0f + man * 0.125f) * __uint_as_float((exp + 120u) << 23));
    return raw * 0.5f;
}

__device__ __forceinline__ float decode_iq2_grid_elem(uint16_t packed_word, int bit_in_oct) {
    uint32_t code = (static_cast<uint32_t>(packed_word) >> (2 * bit_in_oct)) & 3u;
    return (code == 0u) ? 8.0f : ((code == 1u) ? 25.0f : 43.0f);
}

__device__ __forceinline__ float decode_iq_odd_parity_sign(uint32_t sign7, int bit_in_oct) {
    uint32_t s7 = sign7 & 0x7Fu;
    uint32_t s8 = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7);
    return ((s8 >> bit_in_oct) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

__device__ __forceinline__ int64_t cublas_ue8m0_offset(int64_t row, int64_t kb, int64_t n_k_tiles) {
    const int64_t r_tile    = row >> 7;
    const int64_t sub32     = (row >> 5) & 3;
    const int64_t row_in_32 = row & 31;
    const int64_t k_tile    = kb >> 2;
    const int64_t k_in_4    = kb & 3;
    return (r_tile * n_k_tiles + k_tile) * 512 + row_in_32 * 16 + sub32 * 4 + k_in_4;
}

__device__ __forceinline__ uint16_t pack_f32x2_to_fp8x2(float v0, float v1) {
    float2 f2;
    f2.x = v0;
    f2.y = v1;
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t pack_f32x4_to_fp8x4(float v0, float v1, float v2, float v3) {
    uint32_t lo = static_cast<uint32_t>(pack_f32x2_to_fp8x2(v0, v1));
    uint32_t hi = static_cast<uint32_t>(pack_f32x2_to_fp8x2(v2, v3));
    return lo | (hi << 16);
}

// ----------------------------------------------------------------------------
// Coalesced 32-Lane Output Epilogue (`FP16`, `BF16`, `FP32`, `FP8_ROW`, `MXFP8`)
// ----------------------------------------------------------------------------

template <int OUT_MODE>
__device__ __forceinline__ void emit_warp32_chunk(
    void* out_ptr,
    uint8_t* ue8m0_out,
    int64_t elem_base,
    int lane,
    float val,
    float inv_row_scale,
    int64_t k_blocks_swz = 0)
{
    if constexpr (OUT_MODE == OUT_FP16) {
        reinterpret_cast<__half*>(out_ptr)[elem_base + lane] = __float2half_rn(val);
    } else if constexpr (OUT_MODE == OUT_BF16) {
        reinterpret_cast<__nv_bfloat16*>(out_ptr)[elem_base + lane] = __float2bfloat16_rn(val);
    } else if constexpr (OUT_MODE == OUT_FP32) {
        reinterpret_cast<float*>(out_ptr)[elem_base + lane] = val;
    } else if constexpr (OUT_MODE == OUT_FP8_ROW) {
        float scaled = val * inv_row_scale;
        __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
        reinterpret_cast<uint8_t*>(out_ptr)[elem_base + lane] = static_cast<uint8_t>(q8);
    } else if constexpr (OUT_MODE == OUT_MXFP8) {
        float amax32 = warp_reduce_max_f32(fabsf(val));
        uint8_t e_u8 = 127u;
        float inv_s = 1.0f;
        if (amax32 > 0.0f) {
            float target = amax32 * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(target);
            int ceil_exp = static_cast<int>((bits + 0x007FFFFFu) >> 23);
            if (ceil_exp < 1) ceil_exp = 1;
            if (ceil_exp > 254) ceil_exp = 254;
            e_u8 = static_cast<uint8_t>(ceil_exp);
            inv_s = (ceil_exp < 254)
                ? __uint_as_float(static_cast<uint32_t>(254 - ceil_exp) << 23)
                : __uint_as_float(0x00400000u);
        }
        __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(val * inv_s, __NV_SATFINITE, __NV_E4M3);
        reinterpret_cast<uint8_t*>(out_ptr)[elem_base + lane] = static_cast<uint8_t>(q8);
        if (lane == 0) {
            const int64_t chunk32 = elem_base >> 5;
            if (k_blocks_swz > 0) {
                const int64_t row = chunk32 / k_blocks_swz;
                const int64_t kb  = chunk32 - row * k_blocks_swz;
                const int64_t n_k_tiles = (k_blocks_swz + 3) >> 2;
                ue8m0_out[cublas_ue8m0_offset(row, kb, n_k_tiles)] = e_u8;
            } else {
                ue8m0_out[chunk32] = e_u8;
            }
        }
    }
}

#if defined(RAY_GGUF_TU_UNPACK) || defined(RAY_GGUF_TU_AMAX)

// ----------------------------------------------------------------------------
// Per-Format Element Decoders (`sub in 0 .. (block_size / 32) - 1`, `lane in 0..31`)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void decode_q4k_scale_min(const uint8_t* scales, int sub, uint32_t& sc, uint32_t& mn) {
    if (sub < 4) {
        sc = ld_u8(scales + sub) & 0x3Fu;
        mn = ld_u8(scales + sub + 4) & 0x3Fu;
    } else {
        uint32_t md = ld_u8(scales + sub + 4);
        uint32_t d_lo = ld_u8(scales + sub - 4);
        uint32_t m_lo = ld_u8(scales + sub);
        sc = (md & 0x0Fu) | ((d_lo >> 2) & 0x30u);
        mn = (md >> 4) | ((m_lo >> 2) & 0x30u);
    }
}

__device__ __forceinline__ int decode_q3k_scale(const uint8_t* scales, int s_idx) {
    uint32_t lo4 = (s_idx < 8) ? (ld_u8(scales + s_idx) & 0x0Fu) : ((ld_u8(scales + s_idx - 8) >> 4) & 0x0Fu);
    uint32_t hi2 = (ld_u8(scales + 8 + (s_idx & 3)) >> ((s_idx >> 2) * 2)) & 0x03u;
    return static_cast<int>(lo4 | (hi2 << 4)) - 32;
}

template <int QTYPE>
__device__ __forceinline__ float decode_block_elem(const uint8_t* b, int sub, int lane, int q8_1_stride) {
    if constexpr (QTYPE == QT_Q4_0) {
        float d = ld_f16_le(b);
        uint32_t nib = (lane < 16) ? (ld_u8(b + 2 + lane) & 0x0Fu) : (ld_u8(b + 2 + lane - 16) >> 4);
        return d * static_cast<float>(static_cast<int>(nib) - 8);
    } else if constexpr (QTYPE == QT_Q4_1) {
        float d = ld_f16_le(b);
        float m = ld_f16_le(b + 2);
        uint32_t nib = (lane < 16) ? (ld_u8(b + 4 + lane) & 0x0Fu) : (ld_u8(b + 4 + lane - 16) >> 4);
        return d * static_cast<float>(nib) + m;
    } else if constexpr (QTYPE == QT_Q5_0) {
        float d = ld_f16_le(b);
        uint32_t qh = ld_u32_le(b + 2);
        uint32_t ql = (lane < 16) ? (ld_u8(b + 6 + lane) & 0x0Fu) : (ld_u8(b + 6 + lane - 16) >> 4);
        uint32_t qh_b = (qh >> lane) & 1u;
        return d * static_cast<float>(static_cast<int>(ql | (qh_b << 4)) - 16);
    } else if constexpr (QTYPE == QT_Q5_1) {
        float d = ld_f16_le(b);
        float m = ld_f16_le(b + 2);
        uint32_t qh = ld_u32_le(b + 4);
        uint32_t ql = (lane < 16) ? (ld_u8(b + 8 + lane) & 0x0Fu) : (ld_u8(b + 8 + lane - 16) >> 4);
        uint32_t qh_b = (qh >> lane) & 1u;
        return d * static_cast<float>(ql | (qh_b << 4)) + m;
    } else if constexpr (QTYPE == QT_Q8_0) {
        float d = ld_f16_le(b);
        return d * static_cast<float>(ld_s8(b + 2 + lane));
    } else if constexpr (QTYPE == QT_Q8_1) {
        if (q8_1_stride == 36) {
            float d = ld_f16_le(b);
            return d * static_cast<float>(ld_s8(b + 4 + lane));
        } else {
            float d = ld_f32_le(b);
            return d * static_cast<float>(ld_s8(b + 8 + lane));
        }
    } else if constexpr (QTYPE == QT_Q2_K) {
        float d = ld_f16_le(b + 80);
        float dmin = ld_f16_le(b + 82);
        uint32_t q = (ld_u8(b + 16 + (sub >> 2) * 32 + lane) >> ((sub & 3) * 2)) & 3u;
        uint8_t sc_b = ld_u8(b + sub * 2 + (lane >> 4));
        return (d * static_cast<float>(sc_b & 0x0Fu)) * static_cast<float>(q)
             - (dmin * static_cast<float>(sc_b >> 4));
    } else if constexpr (QTYPE == QT_Q3_K) {
        float d = ld_f16_le(b + 108);
        uint32_t ql = (ld_u8(b + 32 + (sub >> 2) * 32 + lane) >> ((sub & 3) * 2)) & 3u;
        uint32_t qh_b = (ld_u8(b + lane) >> sub) & 1u;
        int q = static_cast<int>(ql) - (qh_b ? 0 : 4);
        int sc = decode_q3k_scale(b + 96, sub * 2 + (lane >> 4));
        return (d * static_cast<float>(sc)) * static_cast<float>(q);
    } else if constexpr (QTYPE == QT_Q4_K) {
        float d = ld_f16_le(b);
        float dmin = ld_f16_le(b + 2);
        uint32_t sc, mn;
        decode_q4k_scale_min(b + 4, sub, sc, mn);
        uint32_t q = (ld_u8(b + 16 + (sub >> 1) * 32 + lane) >> ((sub & 1) * 4)) & 0x0Fu;
        return (d * static_cast<float>(sc)) * static_cast<float>(q) - (dmin * static_cast<float>(mn));
    } else if constexpr (QTYPE == QT_Q5_K) {
        float d = ld_f16_le(b);
        float dmin = ld_f16_le(b + 2);
        uint32_t sc, mn;
        decode_q4k_scale_min(b + 4, sub, sc, mn);
        uint32_t ql = (ld_u8(b + 48 + (sub >> 1) * 32 + lane) >> ((sub & 1) * 4)) & 0x0Fu;
        uint32_t qh_b = (ld_u8(b + 16 + lane) >> sub) & 1u;
        return (d * static_cast<float>(sc)) * static_cast<float>(ql | (qh_b << 4))
             - (dmin * static_cast<float>(mn));
    } else if constexpr (QTYPE == QT_Q6_K) {
        float d = ld_f16_le(b + 208);
        int half = sub >> 2;
        int rem128 = (sub & 3) * 32 + lane;
        uint32_t ql_v = (ld_u8(b + half * 64 + (rem128 & 63)) >> ((rem128 >> 6) * 4)) & 0x0Fu;
        uint32_t qh_v = (ld_u8(b + 128 + half * 32 + lane) >> ((sub & 3) * 2)) & 0x03u;
        int q = static_cast<int>(ql_v | (qh_v << 4)) - 32;
        int sc = static_cast<int>(ld_s8(b + 192 + sub * 2 + (lane >> 4)));
        return (d * static_cast<float>(sc)) * static_cast<float>(q);
    } else if constexpr (QTYPE == QT_Q8_K) {
        float d = ld_f32_le(b);
        return d * static_cast<float>(ld_s8(b + 4 + sub * 32 + lane));
    } else if constexpr (QTYPE == QT_IQ4_NL) {
        float d = ld_f16_le(b);
        uint32_t nib = (lane < 16) ? (ld_u8(b + 2 + lane) & 0x0Fu) : (ld_u8(b + 2 + lane - 16) >> 4);
        return d * static_cast<float>(c_kvalues_iq4nl[nib]);
    } else if constexpr (QTYPE == QT_IQ4_XS) {
        float d = ld_f16_le(b);
        uint16_t scales_h = ld_u16_le(b + 2);
        uint32_t sl = (ld_u8(b + 4 + (sub >> 1)) >> ((sub & 1) * 4)) & 0x0Fu;
        uint32_t sh = (scales_h >> (2 * sub)) & 0x03u;
        int sc = static_cast<int>(sl | (sh << 4)) - 32;
        const uint8_t* qs_sub = b + 8 + sub * 16;
        uint32_t nib = (lane < 16) ? (ld_u8(qs_sub + lane) & 0x0Fu) : (ld_u8(qs_sub + lane - 16) >> 4);
        return (d * static_cast<float>(sc)) * static_cast<float>(c_kvalues_iq4nl[nib]);
    } else if constexpr (QTYPE == QT_IQ2_XXS) {
        float d = ld_f16_le(b);
        uint32_t q0 = ld_u32_le(b + 2 + sub * 8);
        uint32_t q1 = ld_u32_le(b + 6 + sub * 8);
        float db = d * (0.5f + static_cast<float>(q1 >> 28)) * 0.25f;
        int oct = lane >> 3;
        int bit_in_oct = lane & 7;
        float sgn = decode_iq_odd_parity_sign(q1 >> (7 * oct), bit_in_oct);
        uint32_t g_idx = (q0 >> (8 * oct)) & 0xFFu;
        return db * decode_iq2_grid_elem(c_iq2xxs_packed[g_idx], bit_in_oct) * sgn;
    } else if constexpr (QTYPE == QT_IQ2_XS) {
        float d = ld_f16_le(b);
        uint32_t sc4 = (ld_u8(b + 66 + sub) >> ((lane >> 4) * 4)) & 0x0Fu;
        float db = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
        int oct32 = sub * 4 + (lane >> 3);
        int bit_in_oct = lane & 7;
        uint16_t q16 = ld_u16_le(b + 2 + oct32 * 2);
        float sgn = decode_iq_odd_parity_sign(static_cast<uint32_t>(q16 >> 9), bit_in_oct);
        return db * decode_iq2_grid_elem(c_iq2xs_packed[q16 & 0x1FFu], bit_in_oct) * sgn;
    } else if constexpr (QTYPE == QT_IQ2_S) {
        float d = ld_f16_le(b);
        uint32_t sc4 = (ld_u8(b + 74 + sub) >> ((lane >> 4) * 4)) & 0x0Fu;
        float db = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
        int oct = lane >> 3;
        int oct32 = sub * 4 + oct;
        int bit_in_oct = lane & 7;
        float sgn = ((ld_u8(b + 34 + oct32) >> bit_in_oct) & 1u) ? -1.0f : 1.0f;
        uint32_t qh2 = (ld_u8(b + 66 + sub) >> (2 * oct)) & 0x03u;
        uint32_t g_idx = static_cast<uint32_t>(ld_u8(b + 2 + oct32)) | (qh2 << 8);
        return db * decode_iq2_grid_elem(c_iq2s_packed[g_idx], bit_in_oct) * sgn;
    } else if constexpr (QTYPE == QT_IQ3_XXS) {
        float d = ld_f16_le(b);
        uint32_t s32 = ld_u32_le(b + 66 + sub * 4);
        float db = d * (0.5f + static_cast<float>(s32 >> 28)) * 0.5f;
        int oct = lane >> 3;
        int bit_in_oct = lane & 7;
        float sgn = decode_iq_odd_parity_sign(s32 >> (7 * oct), bit_in_oct);
        int quad = lane >> 2;
        uint32_t g_idx = ld_u8(b + 2 + sub * 8 + quad);
        uint32_t g_byte = (c_iq3xxs_grid[g_idx] >> (8 * (lane & 3))) & 0xFFu;
        return db * static_cast<float>(g_byte) * sgn;
    } else if constexpr (QTYPE == QT_IQ3_S) {
        float d = ld_f16_le(b);
        uint32_t sc4 = (ld_u8(b + 106 + (sub >> 1)) >> ((sub & 1) * 4)) & 0x0Fu;
        float db = d * static_cast<float>(1u + 2u * sc4);
        int oct = lane >> 3;
        float sgn = ((ld_u8(b + 74 + sub * 4 + oct) >> (lane & 7)) & 1u) ? -1.0f : 1.0f;
        int quad = lane >> 2;
        uint32_t qh_b = (ld_u8(b + 66 + sub) >> quad) & 1u;
        uint32_t g_idx = static_cast<uint32_t>(ld_u8(b + 2 + sub * 8 + quad)) | (qh_b << 8);
        uint32_t g_byte = (c_iq3s_grid[g_idx] >> (8 * (lane & 3))) & 0xFFu;
        return db * static_cast<float>(g_byte) * sgn;
    } else if constexpr (QTYPE == QT_IQ1_S) {
        float d = ld_f16_le(b);
        uint16_t qh_v = ld_u16_le(b + 34 + sub * 2);
        float dl = d * static_cast<float>(2u * ((qh_v >> 12) & 7u) + 1u);
        float delta = (qh_v & 0x8000u) ? -0.125f : 0.125f;
        int oct = lane >> 3;
        uint32_t g_idx = static_cast<uint32_t>(ld_u8(b + 2 + sub * 4 + oct))
                       | ((static_cast<uint32_t>(qh_v >> (3 * oct)) & 7u) << 8);
        int code2 = static_cast<int>((c_iq1s_packed[g_idx] >> (2 * (lane & 7))) & 3u) - 1;
        return dl * (static_cast<float>(code2) + delta);
    } else if constexpr (QTYPE == QT_IQ1_M) {
        uint16_t s0 = ld_u16_le(b + 48);
        uint16_t s1 = ld_u16_le(b + 50);
        uint16_t s2 = ld_u16_le(b + 52);
        uint16_t s3 = ld_u16_le(b + 54);
        uint16_t d_bits = ((s0 & 0xF000u) >> 12) | ((s1 & 0xF000u) >> 8) | ((s2 & 0xF000u) >> 4) | (s3 & 0xF000u);
        float d = fp16_bits_to_f32(d_bits);
        int sc_idx = sub * 2 + (lane >> 4);
        uint16_t s_word = ld_u16_le(b + 48 + (sc_idx >> 2) * 2);
        uint32_t sc3 = (s_word >> (3 * (sc_idx & 3))) & 7u;
        float dl = d * static_cast<float>(2u * sc3 + 1u);
        int oct32 = sub * 4 + (lane >> 3);
        uint32_t qh_nib = (ld_u8(b + 32 + (oct32 >> 1)) >> ((oct32 & 1) * 4)) & 0x0Fu;
        float delta = (qh_nib & 8u) ? -0.125f : 0.125f;
        uint32_t g_idx = static_cast<uint32_t>(ld_u8(b + oct32)) | ((qh_nib & 7u) << 8);
        int code2 = static_cast<int>((c_iq1s_packed[g_idx] >> (2 * (lane & 7))) & 3u) - 1;
        return dl * (static_cast<float>(code2) + delta);
    } else if constexpr (QTYPE == QT_TQ1_0) {
        float d = ld_f16_le(b + 52);
        uint8_t raw_b = 0u;
        uint8_t pow3 = 1u;
        if (sub < 5) {
            raw_b = ld_u8(b + lane);
            pow3 = (sub == 0) ? 1u : ((sub == 1) ? 3u : ((sub == 2) ? 9u : ((sub == 3) ? 27u : 81u)));
        } else if (sub == 5) {
            raw_b = ld_u8(b + 32 + (lane & 15));
            pow3 = (lane < 16) ? 1u : 3u;
        } else if (sub == 6) {
            raw_b = ld_u8(b + 32 + (lane & 15));
            pow3 = (lane < 16) ? 9u : 27u;
        } else {
            if (lane < 16) {
                raw_b = ld_u8(b + 32 + lane);
                pow3 = 81u;
            } else {
                int rem = lane - 16;
                int g4 = rem >> 2;
                raw_b = ld_u8(b + 48 + (rem & 3));
                pow3 = (g4 == 0) ? 1u : ((g4 == 1) ? 3u : ((g4 == 2) ? 9u : 27u));
            }
        }
        uint8_t prod = static_cast<uint8_t>(raw_b * pow3);
        int q = static_cast<int>((static_cast<uint16_t>(prod) * 3u) >> 8) - 1;
        return d * static_cast<float>(q);
    } else if constexpr (QTYPE == QT_TQ2_0) {
        float d = ld_f16_le(b + 64);
        uint32_t q = (ld_u8(b + (sub >> 2) * 32 + lane) >> ((sub & 3) * 2)) & 3u;
        return d * static_cast<float>(static_cast<int>(q) - 1);
    } else if constexpr (QTYPE == QT_MXFP4) {
        float d = e8m0_to_fp32_half(ld_u8(b));
        uint32_t nib = (lane < 16) ? (ld_u8(b + 1 + lane) & 0x0Fu) : (ld_u8(b + 1 + lane - 16) >> 4);
        return d * static_cast<float>(c_kvalues_mxfp4[nib]);
    } else if constexpr (QTYPE == QT_NVFP4) {
        int e = sub * 32 + lane;
        int grp = e >> 4;
        int in16 = e & 15;
        float d = ue4m3_to_fp32_half(ld_u8(b + grp));
        const uint8_t* qs_g = b + 4 + grp * 8;
        uint32_t nib = (in16 < 8) ? (ld_u8(qs_g + in16) & 0x0Fu) : (ld_u8(qs_g + in16 - 8) >> 4);
        return d * static_cast<float>(c_kvalues_mxfp4[nib]);
    } else if constexpr (QTYPE == QT_Q1_0) {
        float d = ld_f16_le(b);
        int e = sub * 32 + lane;
        uint32_t bit = (ld_u8(b + 2 + (e >> 3)) >> (e & 7)) & 1u;
        return bit ? d : -d;
    } else {
        return 0.0f;
    }
}

// ----------------------------------------------------------------------------
// Clip-Free Header-Only Block Upper-Bound (`< 0.1 ms/layer`, 0 Payload Reads)
// ----------------------------------------------------------------------------

template <int QTYPE>
__device__ __forceinline__ float block_header_amax_bound(const uint8_t* b, int q8_1_stride) {
    if constexpr (QTYPE == QT_Q4_0) {
        return 8.0f * fabsf(ld_f16_le(b));
    } else if constexpr (QTYPE == QT_Q4_1) {
        float d = ld_f16_le(b);
        float m = ld_f16_le(b + 2);
        return fmaxf(fabsf(m), fabsf(15.0f * d + m));
    } else if constexpr (QTYPE == QT_Q5_0) {
        return 16.0f * fabsf(ld_f16_le(b));
    } else if constexpr (QTYPE == QT_Q5_1) {
        float d = ld_f16_le(b);
        float m = ld_f16_le(b + 2);
        return fmaxf(fabsf(m), fabsf(31.0f * d + m));
    } else if constexpr (QTYPE == QT_Q8_0) {
        return 128.0f * fabsf(ld_f16_le(b));
    } else if constexpr (QTYPE == QT_Q8_1) {
        float d = (q8_1_stride == 36) ? ld_f16_le(b) : ld_f32_le(b);
        return 128.0f * fabsf(d);
    } else if constexpr (QTYPE == QT_Q2_K) {
        float d = ld_f16_le(b + 80);
        float dmin = ld_f16_le(b + 82);
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t sb = ld_u8(b + j);
            float dl = d * static_cast<float>(sb & 0x0Fu);
            float ml = dmin * static_cast<float>(sb >> 4);
            mx = fmaxf(mx, fmaxf(fabsf(3.0f * dl - ml), fabsf(ml)));
        }
        return mx;
    } else if constexpr (QTYPE == QT_Q3_K) {
        float ad = fabsf(ld_f16_le(b + 108));
        int max_sc = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int sc = decode_q3k_scale(b + 96, j);
            int asc = sc < 0 ? -sc : sc;
            if (asc > max_sc) max_sc = asc;
        }
        return 4.0f * ad * static_cast<float>(max_sc);
    } else if constexpr (QTYPE == QT_Q4_K || QTYPE == QT_Q5_K) {
        constexpr float QMAX = (QTYPE == QT_Q4_K) ? 15.0f : 31.0f;
        float d = ld_f16_le(b);
        float dmin = ld_f16_le(b + 2);
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t sc, mn;
            decode_q4k_scale_min(b + 4, j, sc, mn);
            float dl = d * static_cast<float>(sc);
            float ml = dmin * static_cast<float>(mn);
            mx = fmaxf(mx, fmaxf(fabsf(QMAX * dl - ml), fabsf(ml)));
        }
        return mx;
    } else if constexpr (QTYPE == QT_Q6_K) {
        float ad = fabsf(ld_f16_le(b + 208));
        int max_sc = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int sc = static_cast<int>(ld_s8(b + 192 + j));
            int asc = sc < 0 ? -sc : sc;
            if (asc > max_sc) max_sc = asc;
        }
        return 32.0f * ad * static_cast<float>(max_sc);
    } else if constexpr (QTYPE == QT_Q8_K) {
        return 128.0f * fabsf(ld_f32_le(b));
    } else if constexpr (QTYPE == QT_IQ4_NL) {
        return 127.0f * fabsf(ld_f16_le(b));
    } else if constexpr (QTYPE == QT_IQ4_XS) {
        float ad = fabsf(ld_f16_le(b));
        uint16_t scales_h = ld_u16_le(b + 2);
        int max_sc = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t sl = (ld_u8(b + 4 + (j >> 1)) >> ((j & 1) * 4)) & 0x0Fu;
            uint32_t sh = (scales_h >> (2 * j)) & 0x03u;
            int sc = static_cast<int>(sl | (sh << 4)) - 32;
            int asc = sc < 0 ? -sc : sc;
            if (asc > max_sc) max_sc = asc;
        }
        return 127.0f * ad * static_cast<float>(max_sc);
    } else if constexpr (QTYPE == QT_IQ2_XXS) {
        float ad = fabsf(ld_f16_le(b));
        uint32_t max_s = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t s = ld_u32_le(b + 6 + j * 8) >> 28;
            if (s > max_s) max_s = s;
        }
        return 43.0f * ad * (0.5f + static_cast<float>(max_s)) * 0.25f;
    } else if constexpr (QTYPE == QT_IQ2_XS || QTYPE == QT_IQ2_S) {
        constexpr int SC_OFF = (QTYPE == QT_IQ2_XS) ? 66 : 74;
        float ad = fabsf(ld_f16_le(b));
        uint32_t max_s = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t sb = ld_u8(b + SC_OFF + j);
            uint32_t s0 = sb & 0x0Fu;
            uint32_t s1 = sb >> 4;
            if (s0 > max_s) max_s = s0;
            if (s1 > max_s) max_s = s1;
        }
        return 43.0f * ad * (0.5f + static_cast<float>(max_s)) * 0.25f;
    } else if constexpr (QTYPE == QT_IQ3_XXS) {
        float ad = fabsf(ld_f16_le(b));
        uint32_t max_s = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t s = ld_u32_le(b + 66 + j * 4) >> 28;
            if (s > max_s) max_s = s;
        }
        return 62.0f * ad * (0.5f + static_cast<float>(max_s)) * 0.5f;
    } else if constexpr (QTYPE == QT_IQ3_S) {
        float ad = fabsf(ld_f16_le(b));
        uint32_t max_s = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sb = ld_u8(b + 106 + j);
            uint32_t s0 = sb & 0x0Fu;
            uint32_t s1 = sb >> 4;
            if (s0 > max_s) max_s = s0;
            if (s1 > max_s) max_s = s1;
        }
        return 15.0f * ad * static_cast<float>(1u + 2u * max_s);
    } else if constexpr (QTYPE == QT_IQ1_S) {
        float ad = fabsf(ld_f16_le(b));
        uint32_t max_s = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t s = (ld_u16_le(b + 34 + j * 2) >> 12) & 7u;
            if (s > max_s) max_s = s;
        }
        return 1.125f * ad * static_cast<float>(2u * max_s + 1u);
    } else if constexpr (QTYPE == QT_IQ1_M) {
        uint16_t s0 = ld_u16_le(b + 48);
        uint16_t s1 = ld_u16_le(b + 50);
        uint16_t s2 = ld_u16_le(b + 52);
        uint16_t s3 = ld_u16_le(b + 54);
        uint16_t d_bits = ((s0 & 0xF000u) >> 12) | ((s1 & 0xF000u) >> 8) | ((s2 & 0xF000u) >> 4) | (s3 & 0xF000u);
        float ad = fabsf(fp16_bits_to_f32(d_bits));
        uint32_t max_s = 0u;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint16_t sw = ld_u16_le(b + 48 + w * 2);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t sc = (sw >> (3 * k)) & 7u;
                if (sc > max_s) max_s = sc;
            }
        }
        return 1.125f * ad * static_cast<float>(2u * max_s + 1u);
    } else if constexpr (QTYPE == QT_TQ1_0) {
        return fabsf(ld_f16_le(b + 52));
    } else if constexpr (QTYPE == QT_TQ2_0) {
        return fabsf(ld_f16_le(b + 64));
    } else if constexpr (QTYPE == QT_MXFP4) {
        return 12.0f * fabsf(e8m0_to_fp32_half(ld_u8(b)));
    } else if constexpr (QTYPE == QT_NVFP4) {
        float mx = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            mx = fmaxf(mx, fabsf(ue4m3_to_fp32_half(ld_u8(b + g))));
        }
        return 12.0f * mx;
    } else if constexpr (QTYPE == QT_Q1_0) {
        return fabsf(ld_f16_le(b));
    } else {
        return 0.0f;
    }
}

// ----------------------------------------------------------------------------
// Compile-Time Block Geometry Traits
// ----------------------------------------------------------------------------

template <int QTYPE>
struct QuantTraits;

#define RAY_DEF_QUANT_TRAITS(QT, BS, TS)              \
    template <> struct QuantTraits<QT> {              \
        static constexpr int BLOCK_SIZE = (BS);       \
        static constexpr int TYPE_SIZE  = (TS);       \
        static constexpr int CHUNKS_32  = (BS) / 32;  \
    }

RAY_DEF_QUANT_TRAITS(QT_Q4_0,    32,  18);
RAY_DEF_QUANT_TRAITS(QT_Q4_1,    32,  20);
RAY_DEF_QUANT_TRAITS(QT_Q5_0,    32,  22);
RAY_DEF_QUANT_TRAITS(QT_Q5_1,    32,  24);
RAY_DEF_QUANT_TRAITS(QT_Q8_0,    32,  34);
RAY_DEF_QUANT_TRAITS(QT_Q8_1,    32,  40);
RAY_DEF_QUANT_TRAITS(QT_Q2_K,   256,  84);
RAY_DEF_QUANT_TRAITS(QT_Q3_K,   256, 110);
RAY_DEF_QUANT_TRAITS(QT_Q4_K,   256, 144);
RAY_DEF_QUANT_TRAITS(QT_Q5_K,   256, 176);
RAY_DEF_QUANT_TRAITS(QT_Q6_K,   256, 210);
RAY_DEF_QUANT_TRAITS(QT_Q8_K,   256, 292);
RAY_DEF_QUANT_TRAITS(QT_IQ2_XXS,256,  66);
RAY_DEF_QUANT_TRAITS(QT_IQ2_XS, 256,  74);
RAY_DEF_QUANT_TRAITS(QT_IQ3_XXS,256,  98);
RAY_DEF_QUANT_TRAITS(QT_IQ1_S,  256,  50);
RAY_DEF_QUANT_TRAITS(QT_IQ4_NL,  32,  18);
RAY_DEF_QUANT_TRAITS(QT_IQ3_S,  256, 110);
RAY_DEF_QUANT_TRAITS(QT_IQ2_S,  256,  82);
RAY_DEF_QUANT_TRAITS(QT_IQ4_XS, 256, 136);
RAY_DEF_QUANT_TRAITS(QT_IQ1_M,  256,  56);
RAY_DEF_QUANT_TRAITS(QT_TQ1_0,  256,  54);
RAY_DEF_QUANT_TRAITS(QT_TQ2_0,  256,  66);
RAY_DEF_QUANT_TRAITS(QT_MXFP4,   32,  17);
RAY_DEF_QUANT_TRAITS(QT_NVFP4,   64,  36);
RAY_DEF_QUANT_TRAITS(QT_Q1_0,   128,  18);

#undef RAY_DEF_QUANT_TRAITS

#if defined(RAY_GGUF_TU_UNPACK)

// ----------------------------------------------------------------------------
// 1. Unified Block-Quantized Unpack / Pre-Quantize Kernel (`8` Warps = `256` Threads)
//    1 Warp (`32` lanes) = 1 Block (`32`, `64`, `128`, or `256` elements)
// ----------------------------------------------------------------------------

template <int QTYPE, int OUT_MODE>
__global__ __launch_bounds__(256, 4)
void gguf_unpack_blocks_kernel(
    const uint8_t* __restrict__ raw_in,
    const float* __restrict__ w_inv_row_scale,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ ue8m0_out,
    int64_t total_blocks,
    int64_t blocks_per_row,
    int block_byte_stride,
    int64_t k_blocks_swz = 0)
{
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
    if (blk_idx >= total_blocks) return;

    using Traits = QuantTraits<QTYPE>;
    const uint8_t* b = raw_in + blk_idx * static_cast<int64_t>(block_byte_stride);

    float inv_row_s = 1.0f;
    if constexpr (OUT_MODE == OUT_FP8_ROW) {
        if (lane == 0) {
            const int64_t row_idx = (((blk_idx | blocks_per_row) >> 32) == 0)
                ? static_cast<int64_t>(static_cast<uint32_t>(blk_idx) / static_cast<uint32_t>(blocks_per_row))
                : (blk_idx / blocks_per_row);
            inv_row_s = __ldg(w_inv_row_scale + row_idx);
        }
        inv_row_s = __shfl_sync(0xffffffffu, inv_row_s, 0);
    }

    const int64_t blk_elem_base = blk_idx * Traits::BLOCK_SIZE;
    #pragma unroll
    for (int sub = 0; sub < Traits::CHUNKS_32; ++sub) {
        float val = decode_block_elem<QTYPE>(b, sub, lane, block_byte_stride);
        emit_warp32_chunk<OUT_MODE>(
            out_ptr, ue8m0_out, blk_elem_base + sub * 32, lane, val, inv_row_s, k_blocks_swz
        );
    }
}

#endif // defined(RAY_GGUF_TU_UNPACK)

#if defined(RAY_GGUF_TU_AMAX)

// ----------------------------------------------------------------------------
// 2. Load-Time Per-Row `w_row_amax` Kernel (`1` CTA = `256` Threads = `8` Warps per Row)
// ----------------------------------------------------------------------------

template <int QTYPE, bool EXACT>
__global__ __launch_bounds__(256, 4)
void gguf_row_amax_blocks_kernel(
    const uint8_t* __restrict__ raw_in,
    float* __restrict__ row_amax_out,
    int64_t rows,
    int64_t blocks_per_row,
    int block_byte_stride)
{
    const int64_t row_idx = static_cast<int64_t>(blockIdx.x);
    if (row_idx >= rows) return;

    using Traits = QuantTraits<QTYPE>;
    const uint8_t* row_ptr = raw_in + row_idx * blocks_per_row * static_cast<int64_t>(block_byte_stride);

    float thread_max = 1e-12f;
    if constexpr (!EXACT) {
        for (int64_t bi = threadIdx.x; bi < blocks_per_row; bi += 256) {
            const uint8_t* b = row_ptr + bi * static_cast<int64_t>(block_byte_stride);
            thread_max = fmaxf(thread_max, block_header_amax_bound<QTYPE>(b, block_byte_stride));
        }
    } else {
        const int warp_id = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int64_t bi = warp_id; bi < blocks_per_row; bi += 8) {
            const uint8_t* b = row_ptr + bi * static_cast<int64_t>(block_byte_stride);
            #pragma unroll
            for (int sub = 0; sub < Traits::CHUNKS_32; ++sub) {
                float v = decode_block_elem<QTYPE>(b, sub, lane, block_byte_stride);
                thread_max = fmaxf(thread_max, fabsf(v));
            }
        }
    }

    float warp_max = warp_reduce_max_f32(thread_max);
    __shared__ float smem_warp_max[8];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        smem_warp_max[warp_id] = warp_max;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? smem_warp_max[lane] : 1e-12f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
        }
        if (lane == 0) {
            row_amax_out[row_idx] = fmaxf(v, 1e-12f);
        }
    }
}

#endif // defined(RAY_GGUF_TU_AMAX)

// ----------------------------------------------------------------------------
// 3. Plain Scalar / Float Formats (`F32`, `F16`, `BF16`, `F64`, `F8_E4M3`, `I8..I64`)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float decode_plain_elem(const uint8_t* raw_in, int qtype, int64_t idx) {
    switch (qtype) {
        case QT_F32:     return ld_f32_le(raw_in + idx * 4);
        case QT_F16:     return ld_f16_le(raw_in + idx * 2);
        case QT_BF16:    return bf16_bits_to_f32(ld_u16_le(raw_in + idx * 2));
        case QT_F8_E4M3: return fp8_e4m3_bits_to_f32(ld_u8(raw_in + idx));
        case QT_F64:     return static_cast<float>(__longlong_as_double(static_cast<long long>(ld_u64_le(raw_in + idx * 8))));
        case QT_I8:      return static_cast<float>(ld_s8(raw_in + idx));
        case QT_I16:     return static_cast<float>(static_cast<int16_t>(ld_u16_le(raw_in + idx * 2)));
        case QT_I32:     return static_cast<float>(static_cast<int32_t>(ld_u32_le(raw_in + idx * 4)));
        case QT_I64:     return static_cast<float>(static_cast<int64_t>(ld_u64_le(raw_in + idx * 8)));
        default:         return 0.0f;
    }
}

#if defined(RAY_GGUF_TU_UNPACK)

template <int OUT_MODE>
__global__ __launch_bounds__(256, 4)
void gguf_plain_unpack_kernel(
    const uint8_t* __restrict__ raw_in,
    const float* __restrict__ w_inv_row_scale,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ ue8m0_out,
    int qtype,
    int64_t total_elems,
    int64_t cols,
    int64_t k_blocks_swz = 0)
{
    if constexpr (OUT_MODE == OUT_MXFP8) {
        // cols is guaranteed divisible by 32 by host check
        const int warp_in_cta = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
        const int64_t elem_base = chunk_idx * 32;
        if (elem_base >= total_elems) return;
        float val = decode_plain_elem(raw_in, qtype, elem_base + lane);
        emit_warp32_chunk<OUT_MXFP8>(out_ptr, ue8m0_out, elem_base, lane, val, 1.0f, k_blocks_swz);
    } else {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        if (idx >= total_elems) return;
        float val = decode_plain_elem(raw_in, qtype, idx);
        if constexpr (OUT_MODE == OUT_FP16) {
            reinterpret_cast<__half*>(out_ptr)[idx] = __float2half_rn(val);
        } else if constexpr (OUT_MODE == OUT_BF16) {
            reinterpret_cast<__nv_bfloat16*>(out_ptr)[idx] = __float2bfloat16_rn(val);
        } else if constexpr (OUT_MODE == OUT_FP32) {
            reinterpret_cast<float*>(out_ptr)[idx] = val;
        } else if constexpr (OUT_MODE == OUT_FP8_ROW) {
            const int64_t row_idx = idx / cols;
            float scaled = val * __ldg(w_inv_row_scale + row_idx);
            __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
            reinterpret_cast<uint8_t*>(out_ptr)[idx] = static_cast<uint8_t>(q8);
        }
    }
}

#endif // defined(RAY_GGUF_TU_UNPACK)

#if defined(RAY_GGUF_TU_AMAX)

__global__ __launch_bounds__(256, 4)
void gguf_plain_row_amax_kernel(
    const uint8_t* __restrict__ raw_in,
    float* __restrict__ row_amax_out,
    int qtype,
    int64_t rows,
    int64_t cols)
{
    const int64_t row_idx = static_cast<int64_t>(blockIdx.x);
    if (row_idx >= rows) return;

    const int64_t row_base = row_idx * cols;
    float thread_max = 1e-12f;
    for (int64_t c = threadIdx.x; c < cols; c += 256) {
        thread_max = fmaxf(thread_max, fabsf(decode_plain_elem(raw_in, qtype, row_base + c)));
    }

    float warp_max = warp_reduce_max_f32(thread_max);
    __shared__ float smem_warp_max[8];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem_warp_max[warp_id] = warp_max;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? smem_warp_max[lane] : 1e-12f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
        }
        if (lane == 0) row_amax_out[row_idx] = fmaxf(v, 1e-12f);
    }
}

#endif // defined(RAY_GGUF_TU_AMAX)

#endif // defined(RAY_GGUF_TU_UNPACK) || defined(RAY_GGUF_TU_AMAX)

#if defined(RAY_GGUF_TU_ACT_EPILOGUE)

// ----------------------------------------------------------------------------
// 4. Hardware Tensor-Core `RayGGUFLinear` Activation Quantizers,
//    Fused `(x_row_amax * w_row_amax) * y + bias` Epilogue, & Stage-C `return_fp8` Fusion
// ----------------------------------------------------------------------------

template <int TYPE_CODE>
__device__ __forceinline__ float load_typed_elem(const void* ptr, int64_t idx) {
    if constexpr (TYPE_CODE == 0) {
        return __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + idx));
    } else if constexpr (TYPE_CODE == 1) {
        return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(ptr) + idx));
    } else {
        return __ldg(reinterpret_cast<const float*>(ptr) + idx);
    }
}

template <int TYPE_CODE>
__device__ __forceinline__ void store_typed_elem(void* ptr, int64_t idx, float val) {
    if constexpr (TYPE_CODE == 0) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half_rn(val);
    } else if constexpr (TYPE_CODE == 1) {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(val);
    } else {
        reinterpret_cast<float*>(ptr)[idx] = val;
    }
}

template <int IN_CODE>
__global__ __launch_bounds__(256, 4)
void gguf_quant_act_fp8_kernel(
    const void* __restrict__ x_in,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ row_amax_out,
    int64_t rows,
    int64_t cols)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int64_t row_base = row * cols;
    const bool vec4_ok = ((cols & 3) == 0);
    float thread_max = 1e-12f;

    if (vec4_ok) {
        for (int64_t c = static_cast<int64_t>(threadIdx.x) * 4; c < cols; c += 1024) {
            float v0 = load_typed_elem<IN_CODE>(x_in, row_base + c);
            float v1 = load_typed_elem<IN_CODE>(x_in, row_base + c + 1);
            float v2 = load_typed_elem<IN_CODE>(x_in, row_base + c + 2);
            float v3 = load_typed_elem<IN_CODE>(x_in, row_base + c + 3);
            thread_max = fmaxf(thread_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    } else {
        for (int64_t c = threadIdx.x; c < cols; c += 256) {
            thread_max = fmaxf(thread_max, fabsf(load_typed_elem<IN_CODE>(x_in, row_base + c)));
        }
    }

    float warp_max = warp_reduce_max_f32(thread_max);
    __shared__ float smem_buf[9];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem_buf[warp_id] = warp_max;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? smem_buf[lane] : 1e-12f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
        }
        if (lane == 0) {
            float r_amax = fmaxf(v, 1e-12f);
            row_amax_out[row] = r_amax;
            smem_buf[8] = 448.0f / r_amax;
        }
    }
    __syncthreads();

    const float inv_s = smem_buf[8];
    if (vec4_ok) {
        uint32_t* out4 = reinterpret_cast<uint32_t*>(fp8_out + row_base);
        for (int64_t c = static_cast<int64_t>(threadIdx.x) * 4; c < cols; c += 1024) {
            float v0 = load_typed_elem<IN_CODE>(x_in, row_base + c) * inv_s;
            float v1 = load_typed_elem<IN_CODE>(x_in, row_base + c + 1) * inv_s;
            float v2 = load_typed_elem<IN_CODE>(x_in, row_base + c + 2) * inv_s;
            float v3 = load_typed_elem<IN_CODE>(x_in, row_base + c + 3) * inv_s;
            out4[c >> 2] = pack_f32x4_to_fp8x4(v0, v1, v2, v3);
        }
    } else {
        for (int64_t c = threadIdx.x; c < cols; c += 256) {
            float v = load_typed_elem<IN_CODE>(x_in, row_base + c) * inv_s;
            __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
            fp8_out[row_base + c] = static_cast<uint8_t>(q8);
        }
    }
}

template <int IN_CODE>
__global__ __launch_bounds__(256, 4)
void gguf_quant_act_mxfp8_kernel(
    const void* __restrict__ x_in,
    uint8_t* __restrict__ fp8_out,
    uint8_t* __restrict__ ue8m0_out,
    int64_t total_elems,
    int64_t k_blocks_swz)
{
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
    const int64_t elem_base = chunk_idx * 32;
    if (elem_base >= total_elems) return;

    float val = load_typed_elem<IN_CODE>(x_in, elem_base + lane);
    emit_warp32_chunk<OUT_MXFP8>(fp8_out, ue8m0_out, elem_base, lane, val, 1.0f, k_blocks_swz);
}

template <int MM_CODE, int OUT_CODE>
__global__ __launch_bounds__(256, 4)
void gguf_fp8_rescale_epilogue_kernel(
    const void* __restrict__ mm_out,
    const float* __restrict__ x_row_amax,
    const float* __restrict__ w_row_amax,
    const void* __restrict__ bias_ptr,
    int bias_code,
    void* __restrict__ out_ptr,
    int64_t total_elems,
    int64_t cols)
{
    if ((cols & 3) == 0) {
        const int64_t base = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
        if (base >= total_elems) return;
        const int64_t row = base / cols;
        const int64_t col = base - row * cols;
        const float xs = __ldg(x_row_amax + row);
        const float4 ws = *reinterpret_cast<const float4*>(w_row_amax + col);

        float y0, y1, y2, y3;
        if constexpr (MM_CODE == 2) {
            const float4 yv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(mm_out) + base);
            y0 = yv.x; y1 = yv.y; y2 = yv.z; y3 = yv.w;
        } else {
            y0 = load_typed_elem<MM_CODE>(mm_out, base);
            y1 = load_typed_elem<MM_CODE>(mm_out, base + 1);
            y2 = load_typed_elem<MM_CODE>(mm_out, base + 2);
            y3 = load_typed_elem<MM_CODE>(mm_out, base + 3);
        }

        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (bias_ptr != nullptr) {
            if (bias_code == 0) {
                b0 = load_typed_elem<0>(bias_ptr, col);
                b1 = load_typed_elem<0>(bias_ptr, col + 1);
                b2 = load_typed_elem<0>(bias_ptr, col + 2);
                b3 = load_typed_elem<0>(bias_ptr, col + 3);
            } else if (bias_code == 1) {
                b0 = load_typed_elem<1>(bias_ptr, col);
                b1 = load_typed_elem<1>(bias_ptr, col + 1);
                b2 = load_typed_elem<1>(bias_ptr, col + 2);
                b3 = load_typed_elem<1>(bias_ptr, col + 3);
            } else {
                const float4 bv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(bias_ptr) + col);
                b0 = bv.x; b1 = bv.y; b2 = bv.z; b3 = bv.w;
            }
        }

        float r0 = y0 * (xs * ws.x) + b0;
        float r1 = y1 * (xs * ws.y) + b1;
        float r2 = y2 * (xs * ws.z) + b2;
        float r3 = y3 * (xs * ws.w) + b3;

        if constexpr (OUT_CODE == 2) {
            float4 ov;
            ov.x = r0; ov.y = r1; ov.z = r2; ov.w = r3;
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + base) = ov;
        } else if constexpr (OUT_CODE == 1) {
            uint2 u;
            __nv_bfloat162 p0 = __floats2bfloat162_rn(r0, r1);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(r2, r3);
            u.x = *reinterpret_cast<const uint32_t*>(&p0);
            u.y = *reinterpret_cast<const uint32_t*>(&p1);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out_ptr) + base) = u;
        } else {
            uint2 u;
            __half2 p0 = __floats2half2_rn(r0, r1);
            __half2 p1 = __floats2half2_rn(r2, r3);
            u.x = *reinterpret_cast<const uint32_t*>(&p0);
            u.y = *reinterpret_cast<const uint32_t*>(&p1);
            *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(out_ptr) + base) = u;
        }
    } else {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        if (idx >= total_elems) return;
        const int64_t row = idx / cols;
        const int64_t col = idx - row * cols;
        float y = load_typed_elem<MM_CODE>(mm_out, idx);
        float b = 0.0f;
        if (bias_ptr != nullptr) {
            b = (bias_code == 0) ? load_typed_elem<0>(bias_ptr, col)
              : ((bias_code == 1) ? load_typed_elem<1>(bias_ptr, col) : load_typed_elem<2>(bias_ptr, col));
        }
        store_typed_elem<OUT_CODE>(out_ptr, idx, y * (__ldg(x_row_amax + row) * __ldg(w_row_amax + col)) + b);
    }
}

__global__ __launch_bounds__(256, 4)
void gguf_stage_c_to_fp8_row_kernel(
    const uint8_t* __restrict__ stage_c_fp8,
    const float* __restrict__ stage_c_scale,
    uint8_t* __restrict__ fp8_row_out,
    float* __restrict__ row_amax_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const float* sc_row = stage_c_scale + row * num_heads;
    float t_max_sc = 0.0f;
    for (int h = threadIdx.x; h < num_heads; h += 256) {
        t_max_sc = fmaxf(t_max_sc, fabsf(__ldg(sc_row + h)));
    }

    float warp_max = warp_reduce_max_f32(t_max_sc);
    __shared__ float smem_sc[9];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem_sc[warp_id] = warp_max;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? smem_sc[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
        }
        if (lane == 0) {
            float r_amax = fmaxf(v * 448.0f, 1e-12f);
            row_amax_out[row] = r_amax;
            smem_sc[8] = 448.0f / r_amax;
        }
    }
    __syncthreads();

    const float inv_row_s = smem_sc[8];
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const int64_t row_base = row * cols;
    const uint32_t* in4 = reinterpret_cast<const uint32_t*>(stage_c_fp8 + row_base);
    uint32_t* out4 = reinterpret_cast<uint32_t*>(fp8_row_out + row_base);

    for (int64_t c = static_cast<int64_t>(threadIdx.x) * 4; c < cols; c += 1024) {
        const int h = static_cast<int>(c) / head_dim;
        const float factor = __ldg(sc_row + h) * inv_row_s;
        const uint32_t raw = __ldg(in4 + (c >> 2));
        float v0 = fp8_e4m3_bits_to_f32(static_cast<uint8_t>(raw & 0xFFu)) * factor;
        float v1 = fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw >> 8) & 0xFFu)) * factor;
        float v2 = fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw >> 16) & 0xFFu)) * factor;
        float v3 = fp8_e4m3_bits_to_f32(static_cast<uint8_t>((raw >> 24) & 0xFFu)) * factor;
        out4[c >> 2] = pack_f32x4_to_fp8x4(v0, v1, v2, v3);
    }
}

__global__ __launch_bounds__(256, 4)
void gguf_stage_c_to_mxfp8_kernel(
    const uint8_t* __restrict__ stage_c_fp8,
    const float* __restrict__ stage_c_scale,
    uint8_t* __restrict__ mxfp8_out,
    uint8_t* __restrict__ ue8m0_out,
    int64_t total_elems,
    int64_t cols,
    int num_heads,
    int head_dim,
    int64_t k_blocks_swz)
{
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
    const int64_t elem_base = chunk_idx * 32;
    if (elem_base >= total_elems) return;

    float sc_h = 1.0f;
    if (lane == 0) {
        const int64_t row = elem_base / cols;
        const int col_in_row = static_cast<int>(elem_base - row * cols);
        const int h = col_in_row / head_dim;
        sc_h = __ldg(stage_c_scale + row * num_heads + h);
    }
    sc_h = __shfl_sync(0xffffffffu, sc_h, 0);

    float val = fp8_e4m3_bits_to_f32(ld_u8(stage_c_fp8 + elem_base + lane)) * sc_h;
    emit_warp32_chunk<OUT_MXFP8>(mxfp8_out, ue8m0_out, elem_base, lane, val, 1.0f, k_blocks_swz);
}

#endif // defined(RAY_GGUF_TU_ACT_EPILOGUE)

} // namespace gguf_cu
} // namespace ray_attn
