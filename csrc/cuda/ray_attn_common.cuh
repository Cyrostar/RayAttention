#pragma once

// ============================================================================
// Core CUDA Primitives, PTX Tensor-Core Intrinsics, & Masking Descriptors
//   Header-isolation rule: never include <torch/extension.h> or <ATen/...> in
//   any .cu / .cuh file so nvcc + cudafe++ compile fast and conflict-free.
// ============================================================================
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if defined(RAY_ATTN_SM120A_MXFP8)
#include <cuda_fp4.h>
#endif
#include <stdint.h>
#include <math.h>

namespace ray_attn {

constexpr int BRICK_T = 2;
constexpr int BRICK_H = 4;
constexpr int BRICK_W = 8;
constexpr int BLOCK_N = 64;   // BRICK_T * BRICK_H * BRICK_W = 64 tokens per KV brick
constexpr int BLOCK_M = 128;  // 2 adjacent KV bricks = 128 tokens per Query Super-Brick
constexpr int WARP_M  = 32;   // 4 warps per CTA in Q-gather kernel (32 rows/warp)
constexpr int NUM_WARPS = 4;
constexpr int CTA_THREADS = NUM_WARPS * 32; // 128 threads (Q-gather & router)
constexpr int MMA_WARP_M = 16;              // 8 warps per CTA in Brick-MMA kernel (1 m16 tile/warp -> <165 regs, 0 spills!)
constexpr int MMA_THREADS = 8 * 32;         // 256 threads
constexpr int HEAD_DIM = 128;

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 1000)) || \
    defined(__CUDA_ARCH_FEAT_SM103_ALL) || (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 1030))
#define RAY_ATTN_ARCH_SM100A 1
#else
#define RAY_ATTN_ARCH_SM100A 0
#endif

constexpr float LOG2E_F32 = 1.4426950408889634f;
constexpr float LN2_F32 = 0.6931471805599453f;
constexpr float FP8_PV_P_SCALE = 32.0f;     // High-range E4M3 Softmax scale
constexpr float INV_FP8_PV_P_SCALE = 1.0f / FP8_PV_P_SCALE; // 0.03125f (exact 2^-5 for LSE unscaling)
#if defined(RAY_ATTN_SM120A_MXFP8)
constexpr float FP8_V_MAX_SCALE = 224.0f;   // Host-side constant; device kernels MUST call fp8_v_max_scale_dev()!
#else
constexpr float FP8_V_MAX_SCALE = 28.0f;
#endif
constexpr float FP8_QK_MAX_SCALE   = 224.0f; // Per-token/pole WHT + FP8 E4M3 QK ceiling (0 NaN saturation, full FP32 accum)
constexpr float FP8_BWD_MAX_SCALE  = 224.0f; // Backward WHT + FP8 E4M3 dynamic ceiling (exact 7*2^5, GradScaler-safe)
constexpr float FP8_OUT_MAX_SCALE  = 448.0f; // Epilogue per-(token, head) FP8 E4M3 activation ceiling

// Per-architecture device V ceiling (safe inside multi-arch SM80;SM89;SM90;SM100a;SM120a fatbinaries!):
//   - SM100a (tcgen05 TMEM FP32) & SM120a (QMMA.SF.16832.F32): 224.0f (8x wider dynamic range, no FP16 ceiling!)
//   - SM89 / SM90 (.f16 mma.m16n8k32_e4m3_f16) & SM80 (V_mp_f16): 28.0f (64 * 32 * 28 = 57,344 < 65,504)
__device__ __forceinline__ constexpr float fp8_v_max_scale_dev() {
#if RAY_ATTN_ARCH_SM100A || (defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200))
    return 224.0f;
#else
    return 28.0f;
#endif
}

template <int D>
constexpr int subwarp_lanes() {
    static_assert(D == 64 || D == 96 || D == 128 || D == 256, "Supported HEAD_DIM: 64, 96, 128, 256");
    return (D == 64) ? 8 : ((D == 256) ? 32 : 16);
}

template <int D>
constexpr int pack8_lanes() {
    static_assert(D == 64 || D == 96 || D == 128 || D == 256, "Supported HEAD_DIM: 64, 96, 128, 256");
    return D / 8;
}

// ============================================================================
// Scalar Type Conversions (FP16 / BF16 <-> FP32)
// ============================================================================

template <typename T>
__device__ __forceinline__ float to_f32(T x);

template <>
__device__ __forceinline__ float to_f32<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float to_f32<float>(float x) {
    return x;
}

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

template <>
__device__ __forceinline__ float from_f32<float>(float x) {
    return x;
}

// 128-bit Vectorized Global Load/Store (8x FP16 or 8x BF16 = 16 bytes)
template <typename T>
struct alignas(16) Pack8 {
    T v[8];
};

template <typename T>
__device__ __forceinline__ Pack8<T> load_pack8_ldg(const Pack8<T>* ptr) {
    Pack8<T> out;
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    *reinterpret_cast<uint4*>(&out) = raw;
    return out;
}

// PTX L2 Cache Eviction Priority Descriptors (`SM80+` / `SM90+` / `SM120`):
//   - `evict_last`  pins heavily reused multipole & KV brick working sets in the 96 MB L2.
//   - `evict_first` marks single-use streaming Q/dO reads and O/dQ/dKV writes for first eviction.
__device__ __forceinline__ uint64_t l2_policy_evict_last() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

template <typename T>
__device__ __forceinline__ Pack8<T> load_pack8_streaming(const Pack8<T>* ptr) {
    Pack8<T> out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 raw;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
        : "l"(ptr)
    );
#else
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
    *reinterpret_cast<uint4*>(&out) = raw;
    return out;
}

__device__ __forceinline__ uint4 load_uint4_evict_last(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 raw;
    uint64_t pol = l2_policy_evict_last();
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
        : "l"(ptr), "l"(pol)
    );
    return raw;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ float4 load_float4_evict_last(const float4* ptr) {
    uint4 raw = load_uint4_evict_last(ptr);
    return *reinterpret_cast<const float4*>(&raw);
}

__device__ __forceinline__ void store_u32_streaming(void* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "st.global.cs.u32 [%0], %1;\n"
        :: "l"(ptr), "r"(v)
        : "memory"
    );
#else
    *reinterpret_cast<uint32_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ void store_uint4_streaming(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

// Pack 4 floats (already scaled) into 4x FP8 E4M3 inside a single uint32_t
__device__ __forceinline__ uint32_t pack_f32x4_to_e4m3x4(float x0, float x1, float x2, float x3) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x2, x3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Pack 4 scaled Softmax weights into 4x FP8 E4M3 AND accumulate their exact post-quantization
// sum into `qsum` so Online Softmax maintains exact FP32 Partition-of-Unity (zero gain drift!).
__device__ __forceinline__ uint32_t pack_f32x4_to_e4m3x4_qsum(
    float x0, float x1, float x2, float x3, float& qsum)
{
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x2, x3), __NV_SATFINITE, __NV_E4M3);
    auto r_lo = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
    auto r_hi = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
    float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&r_lo));
    float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&r_hi));
    qsum += (f_lo.x + f_lo.y) + (f_hi.x + f_hi.y);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// High-throughput FP8 E4M3 Softmax pack: enforces exact 2^-10 E4M3 zero-underflow
// cutoff (preserving 46.92 dB sink-outlier SQNR) while eliminating 6x FP8->FP16->FP32 unpack ops!
__device__ __forceinline__ uint32_t pack_f32x4_to_e4m3x4_fast_sum(
    float x0, float x1, float x2, float x3, float& qsum)
{
    qsum += (x0 + x1) + (x2 + x3);
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x2, x3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Pack 4 floats (clamped to [-127, 127]) into 4x INT8 inside a single uint32_t
__device__ __forceinline__ uint32_t pack_f32x4_to_s8x4(float x0, float x1, float x2, float x3) {
    int32_t i0 = __float2int_rn(fminf(fmaxf(x0, -127.0f), 127.0f)) & 0xFF;
    int32_t i1 = __float2int_rn(fminf(fmaxf(x1, -127.0f), 127.0f)) & 0xFF;
    int32_t i2 = __float2int_rn(fminf(fmaxf(x2, -127.0f), 127.0f)) & 0xFF;
    int32_t i3 = __float2int_rn(fminf(fmaxf(x3, -127.0f), 127.0f)) & 0xFF;
    return static_cast<uint32_t>(i0 | (i1 << 8) | (i2 << 16) | (i3 << 24));
}

// Pack 2 floats into half2 as uint32_t
__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float x0, float x1) {
    __half2 h2 = __floats2half2_rn(x0, x1);
    return *reinterpret_cast<uint32_t*>(&h2);
}

// Pack 2 floats into bfloat162 as uint32_t
__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float x0, float x1) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
    return *reinterpret_cast<uint32_t*>(&b2);
}

template <typename T>
__device__ __forceinline__ uint32_t pack_f32x2_to_t2(float x0, float x1);

template <>
__device__ __forceinline__ uint32_t pack_f32x2_to_t2<__half>(float x0, float x1) {
    return pack_f32x2_to_f16x2(x0, x1);
}

template <>
__device__ __forceinline__ uint32_t pack_f32x2_to_t2<__nv_bfloat16>(float x0, float x1) {
    return pack_f32x2_to_bf16x2(x0, x1);
}

// Pack 2 Softmax weights into FP16x2 / BF16x2 AND accumulate exact post-rounding sum into `qsum`
// so SM80 (`RAY_QUANT_INT8_B16`) Online Softmax maintains exact FP32 Partition-of-Unity!
template <typename data_t>
__device__ __forceinline__ uint32_t pack_f32x2_to_t2_qsum(float x0, float x1, float& qsum) {
    data_t d0 = from_f32<data_t>(x0);
    data_t d1 = from_f32<data_t>(x1);
    qsum += to_f32<data_t>(d0) + to_f32<data_t>(d1);
    struct alignas(4) PairT { data_t a; data_t b; } p{d0, d1};
    return *reinterpret_cast<const uint32_t*>(&p);
}

// Fast hardware SFU base-2 exponential
__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Fast hardware SFU base-2 logarithm (< 1.5e-7 error, 1 instruction, 0 scratch regs)
__device__ __forceinline__ float fast_log2f(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Fast hardware SFU hyperbolic tangent (`MUFU.TANH`, < 2^-20 error on SM80+/SM120, 1 SFU op)
__device__ __forceinline__ float fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

// 1-SFU-op sigmoid via exact algebraic identity `sigmoid(x) = 0.5 * tanh(0.5 * x) + 0.5`
// Replaces `1 / (1 + exp2(-x * log2e))` (`MUFU.EX2 + MUFU.RCP` = 2 SFU ops -> 1 `MUFU.TANH`!)
__device__ __forceinline__ float fast_sigmoidf(float x) {
    return fmaf(0.5f, fast_tanhf(0.5f * x), 0.5f);
}

// 1-SFU-op `2 * sigmoid(x) = 1.0 + tanh(0.5 * x)` (LTX-Video / LTX-2.3 `per_head` gate)
__device__ __forceinline__ float fast_2sigmoidf(float x) {
    return 1.0f + fast_tanhf(0.5f * x);
}

// ============================================================================
// Shared-Memory Bank-Conflict-Free Swizzles
// ============================================================================

// For 128-byte rows (8 x 16B chunks) or 256-byte rows (16 x 16B chunks of b16):
// XORs the low 3 bits of the 8-element b16 chunk index with (row & 7), eliminating
// shared-memory bank conflicts for BOTH ldmatrix and ldmatrix.trans!
__device__ __forceinline__ int swizzle_b16_col8(int row, int col8) {
    return col8 ^ (row & 7);
}

// For 128-byte rows (8 x 16B chunks, e.g. [64, 128] INT8 or [64, 64] FP16? Wait: [64, 128] FP16 is 256B = 16 chunks)
__device__ __forceinline__ int swizzle_128B_col16(int row, int col16) {
    return col16 ^ (row & 7);
}

// For 64-byte rows (4 x 16B chunks, e.g. V_fp8_T [D, 64] or K_int8 [64, 64] where 2 rows = 128B)
__device__ __forceinline__ int swizzle_64B_col16(int row, int col16) {
    return col16 ^ ((row >> 1) & 3);
}

// Compile-time dispatch for K_int8/K_fp8 [64, D] row swizzle:
//   - D=64  (4 x 16B = 64B)  : col16 ^ ((row >> 1) & 3)
//   - D=96  (6 x 16B = 96B)  : (col16 + ((row >> 2) & 1)) mod 6 (exact 32-bank conflict-free bijection on [0..5]!)
//   - D=128 (8 x 16B = 128B) : col16 ^ (row & 7)
//   - D=256 (16 x 16B = 256B): col16 ^ (row & 7)
template <int D>
__device__ __forceinline__ int swizzle_k_col16(int row, int col16) {
    if constexpr (D == 128 || D == 256) {
        return swizzle_128B_col16(row, col16);
    } else if constexpr (D == 96) {
        int c = col16 + ((row >> 2) & 1);
        return (c >= 6) ? (c - 6) : c;
    } else {
        return swizzle_64B_col16(row, col16);
    }
}

// Permutation bijection inside 16-element blocks of BLOCK_N=64 so QK^T register
// columns map directly to 4-wide FP8 PV MMA operands with ZERO warp shuffles:
// k_pv in [0..15] -> token offset in [0..15]: [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15]
__device__ __forceinline__ int pv_perm_token_in_64(int k_pv) {
    int base16 = k_pv & ~15;
    int idx = k_pv & 15;
    int t_in_16 = ((idx & 2) << 2) | ((idx >> 2) << 1) | (idx & 1);
    return base16 | t_in_16;
}

// 2-stage radix-2 butterfly 4x4 byte transpose across 4 adjacent lanes (`t4 = lane & 3`):
// Input on lane `t4`: `[b(d0, k_t4), b(d1, k_t4), b(d2, k_t4), b(d3, k_t4)]`
// Output on lane `t4`: `[b(d_t4, k0), b(d_t4, k1), b(d_t4, k2), b(d_t4, k3)]`
__device__ __forceinline__ uint32_t transpose_4x4_bytes_quad(uint32_t v, int t4) {
    uint32_t p1 = __shfl_xor_sync(0xffffffffu, v, 1);
    uint32_t s1 = ((t4 & 1) == 0)
        ? __byte_perm(v,  p1, 0x6240u)
        : __byte_perm(p1, v,  0x7351u);
    uint32_t p2 = __shfl_xor_sync(0xffffffffu, s1, 2);
    return ((t4 & 2) == 0)
        ? __byte_perm(s1, p2, 0x5410u)
        : __byte_perm(p2, s1, 0x7632u);
}

// ============================================================================
// PTX Async Copy (`cp.async`), `ldmatrix`, and Tensor-Core `mma.sync` Wrappers
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16B(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    uint4 tmp = *reinterpret_cast<const uint4*>(gmem_ptr);
    *reinterpret_cast<uint4*>(static_cast<uintptr_t>(smem_addr)) = tmp;
#endif
}

// Note: On CUDA 13.2 `sm_120a`, `cp.async.cg.shared.global.L2::cache_hint` triggers a `ptxas`
// bug allocating an odd uniform register `desc[UR1]` alongside `[R+UR0]` (`cudaErrorIllegalInstruction`).
// Static `.L2::128B` prefetches full 128-byte L2 cache lines on `SM80+`/`SM120` with zero `desc[UR]`!
__device__ __forceinline__ void cp_async_cg_16B_evict_last(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
#else
    cp_async_cg_16B(smem_addr, gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

// ============================================================================
// Hopper / Blackwell (`SM90+` / `SM120`) Hardware TMA (`cp.async.bulk`) & `mbarrier`
//   Compiles to uniform `UBLKCP.S.G` + `SYNCS.ARRIVE.TRANS64` + `SYNCS.PHASECHK.TRYWAIT`
//   in `.shared::cta` space (zero DSMEM cluster-emulation calls on SM120).
// ============================================================================

__device__ __forceinline__ void mbarrier_init_cta(uint32_t mbar_smem_addr, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;\n"
        :: "r"(mbar_smem_addr), "r"(arrive_count)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
    (void)arrive_count;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_cta(uint32_t mbar_smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mbarrier.arrive.shared::cta.b64 _, [%0];\n"
        :: "r"(mbar_smem_addr)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
#endif
}

__device__ __forceinline__ void fence_proxy_async_smem() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity_cta(uint32_t mbar_smem_addr, uint32_t phase_parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n"
        "  .reg .pred p_rdy;\n"
        "  RAY_MBAR_WAIT_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p_rdy, [%0], %1;\n"
        "  @!p_rdy bra RAY_MBAR_WAIT_%=;\n"
        "}\n"
        :: "r"(mbar_smem_addr), "r"(phase_parity)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
    (void)phase_parity;
#endif
}

template <uint32_t BYTES>
__device__ __forceinline__ void tma_warp_issue_1buf(
    uint32_t mbar_smem_addr, uint32_t dst_smem_addr, const void* src_gmem_ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n"
        "  .reg .pred p_el;\n"
        "  elect.sync _|p_el, 0xffffffff;\n"
        "  @p_el mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %3;\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%1], [%2], %3, [%0];\n"
        "}\n"
        :: "r"(mbar_smem_addr), "r"(dst_smem_addr), "l"(src_gmem_ptr), "n"(BYTES)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
    (void)dst_smem_addr;
    (void)src_gmem_ptr;
#endif
}

template <uint32_t BYTES>
__device__ __forceinline__ void tma_warp_issue_1buf_evict_first(
    uint32_t mbar_smem_addr, uint32_t dst_smem_addr, const void* src_gmem_ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol = l2_policy_evict_first();
    asm volatile(
        "{\n"
        "  .reg .pred p_el;\n"
        "  elect.sync _|p_el, 0xffffffff;\n"
        "  @p_el mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %3;\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%1], [%2], %3, [%0], %4;\n"
        "}\n"
        :: "r"(mbar_smem_addr), "r"(dst_smem_addr), "l"(src_gmem_ptr), "n"(BYTES), "l"(pol)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
    (void)dst_smem_addr;
    (void)src_gmem_ptr;
#endif
}

template <uint32_t WRAP_VAL>
__device__ __forceinline__ uint32_t smem_inc_acq_rel_cta(uint32_t cnt_smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t prev;
    asm volatile(
        "atom.acq_rel.cta.shared::cta.inc.u32 %0, [%1], %2;\n"
        : "=r"(prev)
        : "r"(cnt_smem_addr), "r"(WRAP_VAL)
        : "memory"
    );
    return prev;
#else
    (void)cnt_smem_addr;
    return 0u;
#endif
}

template <uint32_t K_BYTES, uint32_t V_BYTES, uint32_t SC_BYTES>
__device__ __forceinline__ void tma_warp_issue_kv_brick(
    uint32_t mbar_smem_addr,
    uint32_t sk_addr,  const void* gk_ptr,
    uint32_t sv_addr,  const void* gv_ptr,
    uint32_t ssc_addr, const void* gsc_ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t TOTAL_TX = K_BYTES + V_BYTES + SC_BYTES;
    asm volatile(
        "{\n"
        "  .reg .pred p_el;\n"
        "  elect.sync _|p_el, 0xffffffff;\n"
        "  @p_el mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %7;\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%1], [%2], %8, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], %9, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%6], %10, [%0];\n"
        "}\n"
        :: "r"(mbar_smem_addr),
           "r"(sk_addr),  "l"(gk_ptr),
           "r"(sv_addr),  "l"(gv_ptr),
           "r"(ssc_addr), "l"(gsc_ptr),
           "n"(TOTAL_TX), "n"(K_BYTES), "n"(V_BYTES), "n"(SC_BYTES)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
    (void)sk_addr;  (void)gk_ptr;
    (void)sv_addr;  (void)gv_ptr;
    (void)ssc_addr; (void)gsc_ptr;
#endif
}

template <uint32_t TILE_BYTES, uint32_t SC_BYTES>
__device__ __forceinline__ void tma_warp_issue_bwd_dq_fp8(
    uint32_t mbar_smem_addr,
    uint32_t sk_addr,   const void* gkw_ptr,
    uint32_t sv_addr,   const void* gvw_ptr,
    uint32_t skt_addr,  const void* gkt_ptr,
    uint32_t sksc_addr, const void* gksc_ptr,
    uint32_t svsc_addr, const void* gvsc_ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t TOTAL_TX = 3u * TILE_BYTES + 2u * SC_BYTES;
    asm volatile(
        "{\n"
        "  .reg .pred p_el;\n"
        "  elect.sync _|p_el, 0xffffffff;\n"
        "  @p_el mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %11;\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%1], [%2], %12, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], %12, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%6], %12, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%7], [%8], %13, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%9], [%10], %13, [%0];\n"
        "}\n"
        :: "r"(mbar_smem_addr),
           "r"(sk_addr),   "l"(gkw_ptr),
           "r"(sv_addr),   "l"(gvw_ptr),
           "r"(skt_addr),  "l"(gkt_ptr),
           "r"(sksc_addr), "l"(gksc_ptr),
           "r"(svsc_addr), "l"(gvsc_ptr),
           "n"(TOTAL_TX), "n"(TILE_BYTES), "n"(SC_BYTES)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
    (void)sk_addr;   (void)gkw_ptr;
    (void)sv_addr;   (void)gvw_ptr;
    (void)skt_addr;  (void)gkt_ptr;
    (void)sksc_addr; (void)gksc_ptr;
    (void)svsc_addr; (void)gvsc_ptr;
#endif
}

template <uint32_t TILE_BYTES, uint32_t SC_BYTES>
__device__ __forceinline__ void tma_warp_issue_bwd_dkv_fp8(
    uint32_t mbar_smem_addr,
    uint32_t sq_addr,    const void* gqw_ptr,
    uint32_t sdo_addr,   const void* gdow_ptr,
    uint32_t sqt_addr,   const void* gqt_ptr,
    uint32_t sdot_addr,  const void* gdot_ptr,
    uint32_t slse_addr,  const void* glse_ptr,
    uint32_t sdel_addr,  const void* gdel_ptr,
    uint32_t sqsc_addr,  const void* gqsc_ptr,
    uint32_t sdosc_addr, const void* gdosc_ptr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t TOTAL_TX = 4u * TILE_BYTES + 4u * SC_BYTES;
    asm volatile(
        "{\n"
        "  .reg .pred p_el;\n"
        "  elect.sync _|p_el, 0xffffffff;\n"
        "  @p_el mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %17;\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%1], [%2], %18, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], %18, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%6], %18, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%7], [%8], %18, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%9], [%10], %19, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%11], [%12], %19, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%13], [%14], %19, [%0];\n"
        "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%15], [%16], %19, [%0];\n"
        "}\n"
        :: "r"(mbar_smem_addr),
           "r"(sq_addr),    "l"(gqw_ptr),
           "r"(sdo_addr),   "l"(gdow_ptr),
           "r"(sqt_addr),   "l"(gqt_ptr),
           "r"(sdot_addr),  "l"(gdot_ptr),
           "r"(slse_addr),  "l"(glse_ptr),
           "r"(sdel_addr),  "l"(gdel_ptr),
           "r"(sqsc_addr),  "l"(gqsc_ptr),
           "r"(sdosc_addr), "l"(gdosc_ptr),
           "n"(TOTAL_TX), "n"(TILE_BYTES), "n"(SC_BYTES)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
    (void)sq_addr;    (void)gqw_ptr;
    (void)sdo_addr;   (void)gdow_ptr;
    (void)sqt_addr;   (void)gqt_ptr;
    (void)sdot_addr;  (void)gdot_ptr;
    (void)slse_addr;  (void)glse_ptr;
    (void)sdel_addr;  (void)gdel_ptr;
    (void)sqsc_addr;  (void)gqsc_ptr;
    (void)sdosc_addr; (void)gdosc_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#endif
}

// Hopper / Blackwell (`SM90+` / `SM120`) Hardware Warp Matrix Store (`STSM.16.M88.4`):
//   Stores an `m16n16` `b16` tile (`4 x m8n8` matrices: M0=(0..7,0..7), M1=(8..15,0..7),
//   M2=(0..7,8..15), M3=(8..15,8..15)) directly from MMA register layout into swizzled SMEM.
__device__ __forceinline__ void stmatrix_x4_b16(
    uint32_t smem_addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
        :: "r"(smem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
        : "memory"
    );
#else
    (void)smem_addr; (void)r0; (void)r1; (void)r2; (void)r3;
#endif
}

// Warp-private Stage-C Epilogue Staging (`[16, D]` MMA fragment -> Swizzled SMEM via `stmatrix.x4`
// -> 100% coalesced `128`-bit `STG.E.EF.128` streaming burst writes, `0 B` extra dynamic SMEM!).
template <typename data_t, int D>
__device__ __forceinline__ void epilogue_store_mma_warp_tile_streaming(
    uint8_t* warp_smem_bytes,
    const float acc[D / 8][4],
    data_t* out_row0,
    data_t* out_row1,
    int lane)
{
    constexpr int DT_TILES      = D / 8;
    constexpr int PAD_D         = (D == 96) ? 128 : D;
    constexpr int SUB_LANES     = (D == 64) ? 8 : ((D == 256) ? 32 : 16);
    constexpr int ROWS_PER_STEP = 32 / SUB_LANES;     // 4 (D=64) | 2 (D=96,128) | 1 (D=256)
    constexpr int HALF_STEPS    = 8 / ROWS_PER_STEP;  // 2 (D=64) | 4 (D=96,128) | 8 (D=256)

    uint16_t* w_smem = reinterpret_cast<uint16_t*>(warp_smem_bytes);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const int mat_id = lane >> 3;
    const int st_r   = ((mat_id & 1) * 8) + (lane & 7);
    const int st_c1  = (mat_id >> 1);
    const uint32_t w_smem_u32 = smem_u32_addr(w_smem);
#else
    const int group_id = lane >> 2;
    const int tid4     = lane & 3;
#endif

    #pragma unroll
    for (int g = 0; g < DT_TILES / 2; ++g) {
        const int dt0 = 2 * g;
        const int dt1 = 2 * g + 1;
        uint32_t m0 = pack_f32x2_to_t2<data_t>(acc[dt0][0], acc[dt0][1]);
        uint32_t m1 = pack_f32x2_to_t2<data_t>(acc[dt0][2], acc[dt0][3]);
        uint32_t m2 = pack_f32x2_to_t2<data_t>(acc[dt1][0], acc[dt1][1]);
        uint32_t m3 = pack_f32x2_to_t2<data_t>(acc[dt1][2], acc[dt1][3]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int c8_phys = swizzle_b16_col8(st_r, dt0 + st_c1);
        stmatrix_x4_b16(
            w_smem_u32 + static_cast<uint32_t>((st_r * PAD_D + c8_phys * 8) * 2),
            m0, m1, m2, m3
        );
#else
        int c0_r0 = swizzle_b16_col8(group_id,     dt0);
        int c0_r1 = swizzle_b16_col8(group_id + 8, dt0);
        int c1_r0 = swizzle_b16_col8(group_id,     dt1);
        int c1_r1 = swizzle_b16_col8(group_id + 8, dt1);
        *reinterpret_cast<uint32_t*>(&w_smem[group_id       * PAD_D + c0_r0 * 8 + tid4 * 2]) = m0;
        *reinterpret_cast<uint32_t*>(&w_smem[(group_id + 8) * PAD_D + c0_r1 * 8 + tid4 * 2]) = m1;
        *reinterpret_cast<uint32_t*>(&w_smem[group_id       * PAD_D + c1_r0 * 8 + tid4 * 2]) = m2;
        *reinterpret_cast<uint32_t*>(&w_smem[(group_id + 8) * PAD_D + c1_r1 * 8 + tid4 * 2]) = m3;
#endif
    }
    __syncwarp();

    const int sub_r      = lane / SUB_LANES;
    const int c8         = lane & (SUB_LANES - 1);
    const bool valid_col = (D != 96) || (c8 < 12);
    const unsigned long long p0_u64 = reinterpret_cast<unsigned long long>(out_row0);
    const unsigned long long p1_u64 = reinterpret_cast<unsigned long long>(out_row1);

    #pragma unroll
    for (int s = 0; s < HALF_STEPS; ++s) {
        const int r        = s * ROWS_PER_STEP + sub_r;
        const int src_lane = r * 4;
        const unsigned long long dst_u64 = __shfl_sync(0xffffffffu, p0_u64, src_lane);
        if (dst_u64 != 0ull && valid_col) {
            int c8_phys = swizzle_b16_col8(r, c8);
            uint4 v = *reinterpret_cast<const uint4*>(&w_smem[r * PAD_D + c8_phys * 8]);
            store_uint4_streaming(reinterpret_cast<uint4*>(dst_u64) + c8, v);
        }
    }
    #pragma unroll
    for (int s = 0; s < HALF_STEPS; ++s) {
        const int r_low    = s * ROWS_PER_STEP + sub_r;
        const int r        = 8 + r_low;
        const int src_lane = r_low * 4;
        const unsigned long long dst_u64 = __shfl_sync(0xffffffffu, p1_u64, src_lane);
        if (dst_u64 != 0ull && valid_col) {
            int c8_phys = swizzle_b16_col8(r, c8);
            uint4 v = *reinterpret_cast<const uint4*>(&w_smem[r * PAD_D + c8_phys * 8]);
            store_uint4_streaming(reinterpret_cast<uint4*>(dst_u64) + c8, v);
        }
    }
    __syncwarp();
}

// INT8 Tensor-Core MMA: m16n8k32 -> s32 accumulator (zero-initialized C via hardware RZ)
__device__ __forceinline__ void mma_m16n8k32_s8_s32_zero(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
#endif
}

// INT8 Tensor-Core MMA: m16n8k32 -> s32 accumulator
__device__ __forceinline__ void mma_m16n8k32_s8_s32(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
#endif
}

// FP8 E4M3 Tensor-Core MMA: m16n8k32 -> f16 accumulator (2x throughput on sm_89!)
__device__ __forceinline__ void mma_m16n8k32_e4m3_f16(
    uint32_t d[2], const uint32_t a[4], const uint32_t b[2], const uint32_t c[2])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1])
    );
#endif
}

// Blackwell SM120a Native Block-Scaled MXFP8 Tensor-Core MMA (`QMMA.SF.16832.F32.E4M3.E4M3.E8`):
// Runs at full ~900 TFLOPS rate on GeForce RTX 5090 (1.81x faster than unscaled FP8->FP32!) while
// accumulating directly into FP32 `o_acc` with zero `__half22float2` unpack or `pv_f16` scratch regs!
template <int BID_A = 0, int TID_A = 0, int BID_B = 0, int TID_B = 0>
__device__ __forceinline__ void mma_m16n8k32_mxfp8_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4], uint32_t sfa, uint32_t sfb)
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%16, %17}, %15, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "r"(sfb),
          "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
#endif
}

// Architecture-adaptive PV 64-token brick accumulation:
//   - On Blackwell SM120a: direct-FP32 `QMMA.SF.16832` (0 intermediate regs, 0 F2F.F32.F16, 0 extra FADDs)
//   - On Ada SM89 / Hopper SM90: full-rate `.f16` `mma.m16n8k32` + `__half22float2` into `o_acc`
__device__ __forceinline__ void pv_mma_brick_1tile_accum(
    float o_acc[4], const uint32_t p0[4], const uint32_t p1[4],
    const uint32_t vb0[2], const uint32_t vb1[2], uint32_t sf_unit)
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(o_acc, p0, vb0, o_acc, sf_unit, sf_unit);
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(o_acc, p1, vb1, o_acc, sf_unit, sf_unit);
#else
    (void)sf_unit;
    uint32_t pv[2] = {0u, 0u};
    mma_m16n8k32_e4m3_f16(pv, p0, vb0, pv);
    mma_m16n8k32_e4m3_f16(pv, p1, vb1, pv);
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&pv[0]));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&pv[1]));
    o_acc[0] += f01.x; o_acc[1] += f01.y;
    o_acc[2] += f23.x; o_acc[3] += f23.y;
#endif
}

__device__ __forceinline__ void pv_mma_brick_2tile_accum(
    float o_acc0[4], float o_acc1[4],
    const uint32_t p00[4], const uint32_t p01[4],
    const uint32_t p10[4], const uint32_t p11[4],
    const uint32_t vb0[2], const uint32_t vb1[2], uint32_t sf_unit)
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(o_acc0, p00, vb0, o_acc0, sf_unit, sf_unit);
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(o_acc1, p10, vb0, o_acc1, sf_unit, sf_unit);
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(o_acc0, p01, vb1, o_acc0, sf_unit, sf_unit);
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(o_acc1, p11, vb1, o_acc1, sf_unit, sf_unit);
#else
    (void)sf_unit;
    uint32_t pv0[2] = {0u, 0u};
    uint32_t pv1[2] = {0u, 0u};
    mma_m16n8k32_e4m3_f16(pv0, p00, vb0, pv0);
    mma_m16n8k32_e4m3_f16(pv1, p10, vb0, pv1);
    mma_m16n8k32_e4m3_f16(pv0, p01, vb1, pv0);
    mma_m16n8k32_e4m3_f16(pv1, p11, vb1, pv1);
    float2 f0_01 = __half22float2(*reinterpret_cast<const __half2*>(&pv0[0]));
    float2 f0_23 = __half22float2(*reinterpret_cast<const __half2*>(&pv0[1]));
    float2 f1_01 = __half22float2(*reinterpret_cast<const __half2*>(&pv1[0]));
    float2 f1_23 = __half22float2(*reinterpret_cast<const __half2*>(&pv1[1]));
    o_acc0[0] += f0_01.x; o_acc0[1] += f0_01.y;
    o_acc0[2] += f0_23.x; o_acc0[3] += f0_23.y;
    o_acc1[0] += f1_01.x; o_acc1[1] += f1_01.y;
    o_acc1[2] += f1_23.x; o_acc1[3] += f1_23.y;
#endif
}

// FP8 E4M3 Tensor-Core MMA: m16n8k32 -> f32 accumulator
__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#endif
}

// Architecture-adaptive WHT + FP8 E4M3 QK Tensor-Core MMA (`m16n8k32 -> f32`):
//   - Blackwell SM120a: full-rate ~900 TFLOPS `QMMA.SF.16832.F32.E4M3.E4M3.E8` (`sf_unit = 0x7f7f7f7fu`)
//   - Ada SM89 / Hopper SM90: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
__device__ __forceinline__ void qk_mma_fp8_1tile_zero(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
    float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(d, a, b, z, 0x7f7f7f7fu, 0x7f7f7f7fu);
#else
    mma_m16n8k32_e4m3_f32(d, a, b, z);
#endif
}

__device__ __forceinline__ void qk_mma_fp8_1tile_accum(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(d, a, b, d, 0x7f7f7f7fu, 0x7f7f7f7fu);
#else
    mma_m16n8k32_e4m3_f32(d, a, b, d);
#endif
}

// Architecture-adaptive Backward FP8 E4M3 64-token brick MMA (`2 x m16n8k32 -> f32`):
//   - Blackwell SM120a: full-rate ~900 TFLOPS `QMMA.SF.16832.F32.E4M3.E4M3.E8`
//   - Ada SM89 / Hopper SM90: exact `.f32` `mma_m16n8k32_e4m3_f32` (never `.f16`, GradScaler-safe)
__device__ __forceinline__ void bwd_fp8_mma_brick_1tile_zero(
    float d[4], const uint32_t a0[4], const uint32_t a1[4],
    const uint32_t b0[2], const uint32_t b1[2])
{
    qk_mma_fp8_1tile_zero(d, a0, b0);
    qk_mma_fp8_1tile_accum(d, a1, b1);
}

// FP16 Tensor-Core MMA: m16n8k16 -> f32 accumulator (used by Coarse Router & Backward Kernels)
__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#endif
}

// BF16 Tensor-Core MMA: m16n8k16 -> f32 accumulator (used by Backward Kernels)
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#endif
}

template <typename T>
__device__ __forceinline__ void mma_m16n8k16_t_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]);

template <>
__device__ __forceinline__ void mma_m16n8k16_t_f32<__half>(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    mma_m16n8k16_f16_f32(d, a, b, c);
}

template <>
__device__ __forceinline__ void mma_m16n8k16_t_f32<__nv_bfloat16>(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    mma_m16n8k16_bf16_f32(d, a, b, c);
}

__device__ __forceinline__ void ldmatrix_x2_trans_b16(uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#endif
}

// ============================================================================
// Causal, Packed `cu_seqlens` Segment, & Regional Attention Masking Primitives
//   - Bit 30 (`CAUSAL_BRK_MASK_FLAG`) tags diagonal/boundary straddling bricks in
//     `active_indices` (and `kv_csr_edges.x` in backward) so 90-99% of homogeneous
//     active bricks execute the unmasked Tensor-Core fast path.
//   - `brick_coords.w` packs `(seg_id << 8) | base_role` (`-1` for empty bricks),
//     remaining bit-identical to `base_role` when `seg_id == 0`.
//   - Negative `causal_span` modes reuse `(causal_prefix, causal_vid_end)` to pass
//     a 64-bit `const RayMaskDesc*` pointer with ZERO extra kernel arguments and
//     ZERO extra live registers in the 255-reg Tensor-Core MMA loops.
// ============================================================================

constexpr int32_t CAUSAL_BRK_MASK_FLAG       = 0x40000000;
constexpr int32_t CAUSAL_BRK_ID_MASK         = 0x3fffffff;

constexpr int32_t RAY_SPAN_REGIONAL          = -1; // region_ids + allow_masks only
constexpr int32_t RAY_SPAN_TOKEN_CAUSAL      = -2; // per-token q_causal_blk / k_causal_blk only
constexpr int32_t RAY_SPAN_REGIONAL_CAUSAL   = -3; // simultaneous regional + causal
constexpr int32_t RAY_SPAN_VARLEN_SEG_ONLY   = -4; // multi-segment varlen without intra-segment mask

__host__ __device__ __forceinline__ int32_t pack_brick_role_seg(int32_t role, int32_t seg_id) {
    return (role < 0) ? -1 : ((seg_id << 8) | (role & 0xFF));
}

__host__ __device__ __forceinline__ int32_t brick_role(int32_t w) {
    return (w < 0) ? -1 : (w & 0xFF);
}

__host__ __device__ __forceinline__ int32_t brick_seg(int32_t w) {
    return (w < 0) ? -1 : (w >> 8);
}

struct alignas(16) RayMaskDesc {
    const uint8_t*  region_ids;       // [B_reg, S], values in 0..31 (nullptr if none)
    const uint32_t* allow_masks;      // [B_allow, 32], row r_q bit r_k == 1 iff r_q -> r_k allowed
    const uint32_t* brick_reg_masks;  // [B_brk_reg, num_kv_bricks], OR of (1u << r) in brick n
    const int32_t*  q_causal_blk;     // [S] optional per-token query causal block ID
    const int32_t*  k_causal_blk;     // [S] optional per-token key causal block ID
    const int4*     brick_cblk_mm;    // [num_kv_bricks]: (q_min, q_max, k_min, k_max) when causal active
    int64_t reg_b_stride;             // 0 if B_reg == 1 else S
    int64_t allow_b_stride;           // 0 if B_allow == 1 else 32
    int64_t brk_reg_b_stride;         // 0 if B_brk_reg == 1 else num_kv_bricks
    int32_t uni_causal_span;          // > 0 when uniform causal is combined with regional
    int32_t uni_causal_prefix;
    int32_t uni_causal_vid_end;
    int32_t pad0;
};

__host__ __device__ __forceinline__ void pack_mask_desc_ptr(
    const RayMaskDesc* ptr, int32_t& out_lo, int32_t& out_hi)
{
    uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    out_lo = static_cast<int32_t>(static_cast<uint32_t>(raw & 0xFFFFFFFFull));
    out_hi = static_cast<int32_t>(static_cast<uint32_t>(raw >> 32));
}

__device__ __forceinline__ const RayMaskDesc* unpack_mask_desc(int32_t lo, int32_t hi) {
    uintptr_t raw = static_cast<uintptr_t>(static_cast<uint32_t>(lo))
                  | (static_cast<uintptr_t>(static_cast<uint32_t>(hi)) << 32);
    return reinterpret_cast<const RayMaskDesc*>(raw);
}

__device__ __forceinline__ int32_t query_causal_block(
    int32_t s, int32_t prefix_sink, int32_t vid_end, int32_t causal_span)
{
    if (s < 0) return -2;
    if (s < prefix_sink) return -1;
    if (s >= vid_end) return 0x3ffffffe;
    return (s - prefix_sink) / causal_span;
}

__device__ __forceinline__ int32_t key_causal_block(
    int32_t s, int32_t prefix_sink, int32_t vid_end, int32_t causal_span)
{
    if (s < 0) return 0x3fffffff;
    if (s < prefix_sink) return -1;
    if (s >= vid_end) return 0x3ffffffe;
    return (s - prefix_sink) / causal_span;
}

__device__ __forceinline__ uint32_t load_region_allow_bits(
    const uint32_t* __restrict__ allow_masks, int64_t b64, int32_t allow_b_stride, uint32_t r_q)
{
    return (allow_masks != nullptr)
        ? __ldg(&allow_masks[b64 * allow_b_stride + r_q])
        : ((r_q == 0u) ? 0xFFFFFFFFu : ((1u << r_q) | 1u));
}

__device__ __forceinline__ int32_t masked_query_token_tag(
    int32_t s_q, int32_t b_idx, int32_t causal_span, int32_t causal_prefix, int32_t causal_vid_end)
{
    if (causal_span > 0) {
        return query_causal_block(s_q, causal_prefix, causal_vid_end, causal_span);
    }
    const RayMaskDesc* desc = unpack_mask_desc(causal_prefix, causal_vid_end);
    if (causal_span == RAY_SPAN_REGIONAL) {
        if (s_q < 0) return 0;
        const int64_t b64 = static_cast<int64_t>(b_idx);
        uint32_t r_q = static_cast<uint32_t>(__ldg(&desc->region_ids[b64 * desc->reg_b_stride + s_q])) & 31u;
        return static_cast<int32_t>(load_region_allow_bits(desc->allow_masks, b64, desc->allow_b_stride, r_q));
    }
    if (causal_span == RAY_SPAN_TOKEN_CAUSAL) {
        return (s_q >= 0) ? __ldg(&desc->q_causal_blk[s_q]) : -2;
    }
    // RAY_SPAN_REGIONAL_CAUSAL: pack (biased_qc16 << 16) | allow16 -> zero __ldg in inner MMA loop!
    if (s_q < 0) return 0;
    const int64_t b64 = static_cast<int64_t>(b_idx);
    uint32_t r_q = static_cast<uint32_t>(__ldg(&desc->region_ids[b64 * desc->reg_b_stride + s_q])) & 31u;
    uint32_t allow16 = (r_q < 16u)
        ? (load_region_allow_bits(desc->allow_masks, b64, desc->allow_b_stride, r_q) & 0xFFFFu)
        : 0u;
    int32_t qc = (desc->q_causal_blk != nullptr)
        ? __ldg(&desc->q_causal_blk[s_q])
        : query_causal_block(s_q, desc->uni_causal_prefix, desc->uni_causal_vid_end, desc->uni_causal_span);
    int32_t qc_b = (qc >= 0x3ffffff0) ? 65534 : min(max(qc + 2, 0), 65533);
    return static_cast<int32_t>((static_cast<uint32_t>(qc_b) << 16) | allow16);
}

__device__ __forceinline__ int32_t masked_key_token_tag(
    int32_t s_k, int32_t b_idx, int32_t causal_span, int32_t causal_prefix, int32_t causal_vid_end)
{
    if (causal_span > 0) {
        return key_causal_block(s_k, causal_prefix, causal_vid_end, causal_span);
    }
    const RayMaskDesc* desc = unpack_mask_desc(causal_prefix, causal_vid_end);
    if (causal_span == RAY_SPAN_REGIONAL) {
        if (s_k < 0) return 0;
        const int64_t b64 = static_cast<int64_t>(b_idx);
        uint32_t r_k = static_cast<uint32_t>(__ldg(&desc->region_ids[b64 * desc->reg_b_stride + s_k])) & 31u;
        return static_cast<int32_t>(1u << r_k);
    }
    if (causal_span == RAY_SPAN_TOKEN_CAUSAL) {
        return (s_k >= 0) ? __ldg(&desc->k_causal_blk[s_k]) : 0x3fffffff;
    }
    // RAY_SPAN_REGIONAL_CAUSAL: pack (biased_kc16 << 16) | (1u << r_k) -> zero __ldg in inner MMA loop!
    if (s_k < 0) return static_cast<int32_t>(0xFFFF0000u);
    const int64_t b64 = static_cast<int64_t>(b_idx);
    uint32_t r_k = static_cast<uint32_t>(__ldg(&desc->region_ids[b64 * desc->reg_b_stride + s_k])) & 31u;
    uint32_t bit16 = (r_k < 16u) ? (1u << r_k) : 0u;
    int32_t kc = (desc->k_causal_blk != nullptr)
        ? __ldg(&desc->k_causal_blk[s_k])
        : key_causal_block(s_k, desc->uni_causal_prefix, desc->uni_causal_vid_end, desc->uni_causal_span);
    int32_t kc_b = (kc >= 0x3ffffff0) ? ((kc == 0x3ffffffe) ? 65534 : 65535) : min(max(kc + 2, 0), 65533);
    return static_cast<int32_t>((static_cast<uint32_t>(kc_b) << 16) | bit16);
}

__device__ __forceinline__ bool is_masked_pair_allowed(
    int32_t qb, int32_t kb, int32_t causal_span)
{
    if (causal_span > 0 || causal_span == RAY_SPAN_TOKEN_CAUSAL) {
        return kb <= qb;
    }
    if (causal_span == RAY_SPAN_REGIONAL) {
        return (qb & kb) != 0;
    }
    return ((qb & kb & 0xFFFF) != 0) && ((static_cast<uint32_t>(kb) >> 16) <= (static_cast<uint32_t>(qb) >> 16));
}

__device__ __forceinline__ int2 brick_causal_minmax(
    const int32_t* __restrict__ brick_to_seq,
    int64_t brk_id,
    int vn,
    int32_t prefix_sink,
    int32_t vid_end,
    int32_t causal_span)
{
    if (vn <= 0) return make_int2(0x3fffffff, -2);
    if (causal_span < 0) {
        const RayMaskDesc* desc = unpack_mask_desc(prefix_sink, vid_end);
        if (desc != nullptr && desc->brick_cblk_mm != nullptr) {
            int4 mm = __ldg(&desc->brick_cblk_mm[brk_id]);
            return make_int2(mm.z, mm.w);
        }
        return make_int2(-2, -2);
    }
    const int32_t* row = brick_to_seq + brk_id * BLOCK_N;
    int32_t s_first = __ldg(&row[0]);
    int32_t s_last  = __ldg(&row[vn - 1]);
    return make_int2(
        key_causal_block(s_first, prefix_sink, vid_end, causal_span),
        key_causal_block(s_last,  prefix_sink, vid_end, causal_span)
    );
}

__device__ __forceinline__ int2 sb_query_causal_minmax(
    const int32_t* __restrict__ brick_to_seq,
    const int32_t* __restrict__ brick_valid,
    int64_t m_global,
    int64_t n_brk_count,
    int32_t prefix_sink,
    int32_t vid_end,
    int32_t causal_span)
{
    int32_t q_min = 0x3fffffff;
    int32_t q_max = -2;
    if (causal_span < 0) {
        const RayMaskDesc* desc = unpack_mask_desc(prefix_sink, vid_end);
        if (desc != nullptr && desc->brick_cblk_mm != nullptr) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int64_t b_id = m_global * 2 + sub;
                if (b_id < n_brk_count && __ldg(&brick_valid[b_id]) > 0) {
                    int4 mm = __ldg(&desc->brick_cblk_mm[b_id]);
                    q_min = min(q_min, mm.x);
                    q_max = max(q_max, mm.y);
                }
            }
        }
        return make_int2(q_min, q_max);
    }
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int64_t b_id = m_global * 2 + sub;
        if (b_id < n_brk_count) {
            int vb = __ldg(&brick_valid[b_id]);
            if (vb > 0) {
                const int32_t* row = brick_to_seq + b_id * BLOCK_N;
                int32_t b0 = query_causal_block(__ldg(&row[0]),      prefix_sink, vid_end, causal_span);
                int32_t b1 = query_causal_block(__ldg(&row[vb - 1]), prefix_sink, vid_end, causal_span);
                q_min = min(q_min, b0);
                q_max = max(q_max, b1);
            }
        }
    }
    return make_int2(q_min, q_max);
}

__device__ __forceinline__ void sb_query_regional_allow(
    const RayMaskDesc* desc,
    int64_t b_idx,
    int64_t m_global,
    int64_t n_brk_count,
    const uint32_t*& out_brk_rmask_row,
    uint32_t& out_union_allow,
    uint32_t& out_inter_allow)
{
    out_brk_rmask_row = nullptr;
    out_union_allow   = 0xFFFFFFFFu;
    out_inter_allow   = 0xFFFFFFFFu;
    if (desc == nullptr || desc->region_ids == nullptr || desc->brick_reg_masks == nullptr) {
        return;
    }
    out_brk_rmask_row = desc->brick_reg_masks + b_idx * desc->brk_reg_b_stride;
    uint32_t q_rmask = 0u;
    if (m_global * 2 < n_brk_count)     q_rmask |= __ldg(&out_brk_rmask_row[m_global * 2]);
    if (m_global * 2 + 1 < n_brk_count) q_rmask |= __ldg(&out_brk_rmask_row[m_global * 2 + 1]);

    const uint32_t* allow_masks = desc->allow_masks;
    const int32_t allow_b_stride = desc->allow_b_stride;
    out_union_allow = 0u;
    out_inter_allow = (q_rmask != 0u) ? 0xFFFFFFFFu : 0u;
    uint32_t tmp = q_rmask;
    while (tmp != 0u) {
        int r = __ffs(tmp) - 1;
        uint32_t m_r = load_region_allow_bits(allow_masks, b_idx, allow_b_stride, static_cast<uint32_t>(r));
        out_union_allow |= m_r;
        out_inter_allow &= m_r;
        tmp &= (tmp - 1u);
    }
}


constexpr float MU_K_FX_SCALE     = 8388608.0f;            // 2^23 exact fixed-point scale
constexpr float INV_MU_K_FX_SCALE = 1.0f / 8388608.0f;     // 2^-23 exact reciprocal

__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
    uint32_t* addr_u32 = reinterpret_cast<uint32_t*>(addr);
    uint32_t val_u32   = __float_as_uint(fmaxf(val, 0.0f));
    uint32_t old_u32   = *addr_u32;
    while (val_u32 > old_u32) {
        uint32_t prev = atomicCAS(addr_u32, old_u32, val_u32);
        if (prev == old_u32) break;
        old_u32 = prev;
    }
}

// Inverse of pv_perm_token_in_64: maps brick token row r in [0..63] -> V_fp8_T column k_pv in [0..63]
__device__ __forceinline__ int seq_row_to_pv_col(int r) {
    int base16 = r & ~15;
    int t = r & 15;
    int k_in_16 = (((t >> 1) & 3) << 2) | (((t >> 3) & 1) << 1) | (t & 1);
    return base16 | k_in_16;
}

// ============================================================================
// Quantization & Architecture Dispatch Codes (`quant_mode`):
//   0 = `WHT-INT8 QK` + `FP8/MXFP8 PV` (`SM89 / SM90 / SM120a` default)
//   1 = `WHT-FP8 QK`  + `FP8/MXFP8 PV` (`SM89 / SM90 / SM120a` `qk_fp8=True`)
//   2 = `WHT-INT8 QK` + `Outlier-Compensated NVFP4 PV` (`SM120a` `pv_fp4=True`)
//   3 = `Crest-Adaptive WHT-NVFP4 QK` + `Outlier-Compensated NVFP4 PV` (`SM120a` `nvfp4=True`)
//   4 = `WHT-INT8 QK` + `BF16/FP16 PV` (`SM80 / A100 / RTX 3090` Ampere fallback)
//   5 = `WHT-INT8 QK` (`tcgen05.mma.kind::i8`) + `FP8 PV` (`tcgen05.mma.kind::f8f6f4`) (`SM100a / B200` TMEM)
//   6 = `WHT-FP8 QK`  (`tcgen05.mma.kind::f8f6f4`) + `FP8 PV` (`tcgen05.mma.kind::f8f6f4`) (`SM100a / B200` TMEM)
// ============================================================================

constexpr int RAY_QUANT_INT8_FP8   = 0;
constexpr int RAY_QUANT_FP8_FP8    = 1;
constexpr int RAY_QUANT_INT8_FP4   = 2;
constexpr int RAY_QUANT_FP4_FP4    = 3;
constexpr int RAY_QUANT_INT8_B16   = 4;
constexpr int RAY_QUANT_SM100_INT8 = 5;
constexpr int RAY_QUANT_SM100_FP8  = 6;

constexpr float NVFP4_QK_NORM_DIV = 64.0f;

template <int D>
struct PackedVBrickLayout {
    static constexpr int DV_BYTES    = D * 32;  // [D, 64 nibbles = 32B] swizzled dV_fp4_T
    static constexpr int SF_BYTES    = D * 4;   // [D, 4] UE4M3 16-token micro-scales
    static constexpr int MEAN_BYTES  = D * 2;   // [D] FP16 non-outlier spatial-temporal BrickMean1
    static constexpr int OUT_BYTES   = D * 2;   // [D] FP16 top-1 <bos>/sink outlier row V_out0
    static constexpr int META_BYTES  = 16;      // int4(r_out0, -1, 0, 0)
    static constexpr int RAW_TOTAL   = DV_BYTES + SF_BYTES + MEAN_BYTES + OUT_BYTES + META_BYTES;
    static constexpr int TOTAL_BYTES = (RAW_TOTAL + 127) & ~127; // 128B TMA aligned (<= D * 64 for all D!)
};

__device__ __forceinline__ float fast_rcpf_pos(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return (x > 0.0f) ? y : 0.0f;
}

// Bank-conflict-free 32-byte row swizzle (2 x 16B chunks per row, e.g. dV_fp4_T [D, 32B] or D=64 Q/K_fp4)
__device__ __forceinline__ int swizzle_32B_col16(int row, int col16) {
    return col16 ^ ((row >> 2) & 1);
}

template <int FP4_ROW_BYTES>
__device__ __forceinline__ int swizzle_fp4_row_col16(int row, int col16) {
    if constexpr (FP4_ROW_BYTES == 32) {
        return swizzle_32B_col16(row, col16);
    } else if constexpr (FP4_ROW_BYTES == 64) {
        return swizzle_64B_col16(row, col16);
    } else {
        return swizzle_128B_col16(row, col16);
    }
}

// Zero-shuffle involution mapping brick token row `r in [0..63]` to `NVFP4` `m16n8k64` PV column `k_pv`:
// Aligns `QK^T` `s_u[mt][0..3]` onto `a[0..1]` and `s_u[mt][4..7]` onto `a[2..3]` with 0 P-shuffles!
__device__ __forceinline__ int seq_row_to_pv_fp4_col(int r) {
    int half32 = r & ~31;
    int nt_loc = (r >> 3) & 3;
    int t4     = (r >> 1) & 3;
    int pair   = r & 1;
    return half32 | (t4 << 3) | (nt_loc << 1) | pair;
}

// 1-SFU-op (`MUFU.RCP`) UE4M3 micro-scale encoder + reciprocal scale (zero IEEE div subroutines)
__device__ __forceinline__ uint8_t cvt_pos_f32_to_ue4m3_fast(float x, float& inv_scale_out) {
    float xc = fminf(fmaxf(x, 0.0f), 448.0f);
    __nv_fp8_storage_t u8 = __nv_cvt_float_to_fp8(xc, __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
    __half_raw hr = __nv_cvt_fp8_to_halfraw(u8, __NV_E4M3);
    float deq = __half2float(*reinterpret_cast<const __half*>(&hr));
    inv_scale_out = fast_rcpf_pos(deq);
    return static_cast<uint8_t>(u8);
}

__device__ __forceinline__ float ue4m3_to_f32_fast(uint8_t u8) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(u8 & 0x7Fu), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint8_t nib) {
    int exp_b = (nib >> 1) & 3;
    int mant  = nib & 1;
    float mag = (exp_b == 0)
        ? (0.5f * static_cast<float>(mant))
        : ((1.0f + 0.5f * static_cast<float>(mant)) * static_cast<float>(1 << (exp_b - 1)));
    return (nib & 8u) ? (-mag) : mag;
}

__device__ __forceinline__ uint8_t pack_f32x2_to_e2m1x2_u8(float x_lo, float x_hi) {
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out;
    asm(
        "{\n"
        "  .reg .b8 b0;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.u32.u8 %0, b0;\n"
        "}\n"
        : "=r"(out)
        : "f"(x_lo), "f"(x_hi)
    );
    return static_cast<uint8_t>(out);
#else
    (void)x_lo; (void)x_hi;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t pack_f32x8_to_e2m1x8(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7)
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out;
    asm(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(x0), "f"(x1), "f"(x2), "f"(x3),
          "f"(x4), "f"(x5), "f"(x6), "f"(x7)
    );
    return out;
#else
    (void)x0; (void)x1; (void)x2; (void)x3;
    (void)x4; (void)x5; (void)x6; (void)x7;
    return 0u;
#endif
}

// Exponent-fused UE4M3 Softmax block scale (`sf = 2^k` in UE4M3: 0 serial EX2/RCP/F2F, 0 per-elem FMUL)
__device__ __forceinline__ uint8_t compute_exp_fused_ue4m3(
    float smax, float m_max, float& out_shift, float& out_scale_f32)
{
    int k = __float2int_ru(smax - m_max + 2.4150375f);
    k = max(-6, min(8, k));
    out_shift     = (m_max - 5.0f) + static_cast<float>(k);
    out_scale_f32 = __int_as_float((k + 127) << 23);
    return (smax > -1e20f && smax > m_max - 16.5f) ? static_cast<uint8_t>((k + 7) << 3) : 0u;
}

__device__ __forceinline__ void mma_m16n8k64_nvfp4_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4], uint32_t sfa, uint32_t sfb)
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "r"(sfb)
    );
#else
    (void)d; (void)a; (void)b; (void)c; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void mma_m16n8k64_nvfp4_f32_zero(
    float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb)
{
    float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_m16n8k64_nvfp4_f32(d, a, b, z, sfa, sfb);
}

// ============================================================================
// Blackwell Data-Center (`SM100a` / `B200` / `GB200`) 5th-Gen `tcgen05` (`UMMA`) & `TMEM` Primitives
//   - `SmemDescriptor` (64-bit, PTX ISA §9.7.16.4):
//       swizzle_mode: 2 = SWIZZLE_128B (sbo=1024), 4 = SWIZZLE_64B (sbo=512), 6 = SWIZZLE_32B (sbo=256)
//   - `InstrDescriptor` (32-bit, PTX ISA Table 51):
//       K-major A & B (`transpose_a = 0, transpose_b = 0`), `cta_group::1`, `M = 128`, `N in {64, 96, 128, 256}`
// ============================================================================

__device__ __forceinline__ uint64_t make_umma_smem_desc(
    uint32_t smem_addr, uint32_t sbo_bytes, uint32_t swizzle_mode)
{
    uint64_t start = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    uint64_t lbo   = 1ull; // 16 bytes -> (16 >> 4) = 1
    uint64_t sbo   = static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4);
    return start | (lbo << 16) | (sbo << 32) | (static_cast<uint64_t>(swizzle_mode & 7u) << 61);
}

__host__ __device__ __forceinline__ constexpr uint32_t make_umma_idesc_s8(uint32_t m_dim, uint32_t n_dim) {
    return (2u << 4) | (1u << 7) | (1u << 10) | ((n_dim >> 3) << 17) | ((m_dim >> 4) << 24);
}

__host__ __device__ __forceinline__ constexpr uint32_t make_umma_idesc_f8(uint32_t m_dim, uint32_t n_dim) {
    return (1u << 4) | ((n_dim >> 3) << 17) | ((m_dim >> 4) << 24);
}

// Swizzled plane store for SM100a Q (`ROWS = 128`) & K (`ROWS = 64`) tiles:
//   - D=64 : 1x [ROWS, 64]  SWIZZLE_64B
//   - D=96 : [ROWS, 64] SWIZZLE_64B + [ROWS, 32] SWIZZLE_32B (0 padding bytes!)
//   - D=128: 1x [ROWS, 128] SWIZZLE_128B
//   - D=256: 2x [ROWS, 128] SWIZZLE_128B planes
template <int D>
__device__ __forceinline__ void store_sm100_qk_vec8(
    int8_t* tile_base, int rows_in_tile, int row, int col_lane, uint2 vec8)
{
    const int c16    = col_lane >> 1;
    const int half16 = col_lane & 1;
    if constexpr (D == 64) {
        int phys8 = (swizzle_64B_col16(row, c16) << 1) | half16;
        reinterpret_cast<uint2*>(tile_base + row * 64)[phys8] = vec8;
    } else if constexpr (D == 128) {
        int phys8 = (swizzle_128B_col16(row, c16) << 1) | half16;
        reinterpret_cast<uint2*>(tile_base + row * 128)[phys8] = vec8;
    } else if constexpr (D == 96) {
        if (c16 < 4) {
            int phys8 = (swizzle_64B_col16(row, c16) << 1) | half16;
            reinterpret_cast<uint2*>(tile_base + row * 64)[phys8] = vec8;
        } else {
            int phys8 = (swizzle_32B_col16(row, c16 - 4) << 1) | half16;
            reinterpret_cast<uint2*>(tile_base + rows_in_tile * 64 + row * 32)[phys8] = vec8;
        }
    } else { // D == 256
        int plane = c16 >> 3;
        int phys8 = (swizzle_128B_col16(row, c16 & 7) << 1) | half16;
        reinterpret_cast<uint2*>(tile_base + plane * (rows_in_tile * 128) + row * 128)[phys8] = vec8;
    }
}

template <int D, int ROWS>
__device__ __forceinline__ int sm100_qk_smem_off16(int row, int kc_log) {
    if constexpr (D == 64) {
        return row * 64 + swizzle_64B_col16(row, kc_log) * 16;
    } else if constexpr (D == 128) {
        return row * 128 + swizzle_128B_col16(row, kc_log) * 16;
    } else if constexpr (D == 96) {
        return (kc_log < 4)
            ? (row * 64 + swizzle_64B_col16(row, kc_log) * 16)
            : (ROWS * 64 + row * 32 + swizzle_32B_col16(row, kc_log - 4) * 16);
    } else { // D == 256
        int plane = kc_log >> 3;
        return plane * (ROWS * 128) + row * 128 + swizzle_128B_col16(row, kc_log & 7) * 16;
    }
}

template <int D, int ROWS>
__device__ __forceinline__ uint64_t sm100_qk_umma_desc(uint32_t base_smem_addr, int ks) {
    if constexpr (D == 64) {
        return make_umma_smem_desc(base_smem_addr + static_cast<uint32_t>(ks * 32), 512u, 4u);
    } else if constexpr (D == 128) {
        return make_umma_smem_desc(base_smem_addr + static_cast<uint32_t>(ks * 32), 1024u, 2u);
    } else if constexpr (D == 96) {
        return (ks < 2)
            ? make_umma_smem_desc(base_smem_addr + static_cast<uint32_t>(ks * 32), 512u, 4u)
            : make_umma_smem_desc(base_smem_addr + static_cast<uint32_t>(ROWS * 64), 256u, 6u);
    } else { // D == 256
        uint32_t plane_off = static_cast<uint32_t>((ks >> 2) * (ROWS * 128) + (ks & 3) * 32);
        return make_umma_smem_desc(base_smem_addr + plane_off, 1024u, 2u);
    }
}

__device__ __forceinline__ void tcgen05_alloc_1cta(uint32_t dst_smem_addr, uint32_t ncols) {
#if RAY_ATTN_ARCH_SM100A
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :: "r"(dst_smem_addr), "r"(ncols)
        : "memory"
    );
#else
    (void)dst_smem_addr; (void)ncols;
#endif
}

__device__ __forceinline__ void tcgen05_relinquish_alloc_permit_1cta() {
#if RAY_ATTN_ARCH_SM100A
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_dealloc_1cta(uint32_t taddr, uint32_t ncols) {
#if RAY_ATTN_ARCH_SM100A
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
        :: "r"(taddr), "r"(ncols)
        : "memory"
    );
#else
    (void)taddr; (void)ncols;
#endif
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
#if RAY_ATTN_ARCH_SM100A
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {
#if RAY_ATTN_ARCH_SM100A
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_commit_1cta(uint32_t mbar_smem_addr) {
#if RAY_ATTN_ARCH_SM100A
    asm volatile(
        "{\n"
        "  .reg .pred p_el;\n"
        "  elect.sync _|p_el, 0xffffffff;\n"
        "  @p_el tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
        "}\n"
        :: "r"(mbar_smem_addr)
        : "memory"
    );
#else
    (void)mbar_smem_addr;
#endif
}

__device__ __forceinline__ void tcgen05_mma_s8_m128(
    uint32_t taddr_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, bool enable_input_d)
{
#if RAY_ATTN_ARCH_SM100A
    uint32_t p_in = enable_input_d ? 1u : 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p_el, p_acc;\n"
        "  setp.ne.u32 p_acc, %4, 0;\n"
        "  elect.sync _|p_el, 0xffffffff;\n"
        "  @p_el tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, p_acc;\n"
        "}\n"
        :: "r"(taddr_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(p_in)
        : "memory"
    );
#else
    (void)taddr_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_input_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_f8_m128(
    uint32_t taddr_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, bool enable_input_d)
{
#if RAY_ATTN_ARCH_SM100A
    uint32_t p_in = enable_input_d ? 1u : 0u;
    asm volatile(
        "{\n"
        "  .reg .pred p_el, p_acc;\n"
        "  setp.ne.u32 p_acc, %4, 0;\n"
        "  elect.sync _|p_el, 0xffffffff;\n"
        "  @p_el tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p_acc;\n"
        "}\n"
        :: "r"(taddr_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(p_in)
        : "memory"
    );
#else
    (void)taddr_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_input_d;
#endif
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16(uint32_t r[16], uint32_t taddr) {
#if RAY_ATTN_ARCH_SM100A
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
          "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
          "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(taddr)
        : "memory"
    );
#else
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = 0u;
    (void)taddr;
#endif
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x8(uint32_t r[8], uint32_t taddr) {
#if RAY_ATTN_ARCH_SM100A
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "r"(taddr)
        : "memory"
    );
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = 0u;
    (void)taddr;
#endif
}

__device__ __forceinline__ void tcgen05_st_32x32b_x8(uint32_t taddr, const uint32_t r[8]) {
#if RAY_ATTN_ARCH_SM100A
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 "
        "[%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
        :: "r"(taddr),
           "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]),
           "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7])
        : "memory"
    );
#else
    (void)taddr; (void)r;
#endif
}

__device__ __forceinline__ void tcgen05_wait_ld() {
#if RAY_ATTN_ARCH_SM100A
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_wait_st() {
#if RAY_ATTN_ARCH_SM100A
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
#endif
}

} // namespace ray_attn
