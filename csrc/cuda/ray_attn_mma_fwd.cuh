#pragma once

#include "ray_attn_common.cuh"

namespace ray_attn {

// ============================================================================
// High-Occupancy Multi-Head-Dim (`D in {64, 96, 128, 256}`) Brick-MMA Forward Kernels
//   - `D in {64, 96, 128}`: 4 Warps/CTA (`128` threads), `MT = 2` (`WARP_M = 32`), `2 CTAs / SM`
//   - `D == 256`:           8 Warps/CTA (`256` threads), `MT = 1` (`WARP_M = 16`), `1 CTA / SM` (`98,816 B` SMEM, 0 B spills)
//   - Compile-time `QK_FP8`:
//       * `false`: Orthonormal `WHT_D` + INT8 (`m16n8k32.s32.s8.s8.s32`) `Q @ K^T`
//       * `true`:  Orthonormal `WHT_D` + Native FP8 E4M3 (`QMMA.SF.16832.F32.E4M3.E4M3.E8` on SM120a /
//                  `mma.m16n8k32.f32.e4m3.e4m3.f32` on SM89/SM90) `Q @ K^T`
//   - Stage C Optional Fused Post-Attention `FP8 E4M3` Activation Quantization Epilogue:
//       When `out_scale_pri != nullptr`, reduces per-(token, head) `amax` across `tid4 = 0..3` in 2 warp
//       shuffles (`0 B` SMEM, `0` barriers) and emits `float8_e4m3fn` outputs + `float32` `amax / 448` scales.
// ============================================================================

constexpr int DENSE_MMA_THREADS = 128;
constexpr int DENSE_MMA_WARP_M  = 32;

template <int D>
__host__ __device__ constexpr int mma_fwd_threads() {
    return (D == 256) ? 256 : 128;
}

template <int D>
__host__ __device__ constexpr int mma_fwd_min_ctas() {
    return (D == 256) ? 1 : 2;
}

template <int D>
__host__ __device__ constexpr int mma_fwd_mt_tiles() {
    return (D == 256) ? 1 : 2;
}

template <int D>
__host__ __device__ constexpr int mma_fwd_warp_m() {
    return (D == 256) ? 16 : 32;
}

union QkFrag {
    int32_t i[4];
    float   f[4];
};

// ============================================================================
// 4-Tile `dg`-Grouped Hazard-Free `PV` Accumulation & Ping-Pong Stagger (`SM90+` / `SM120a`)
//   1. `pv_mma_4dt_group_sm120a`: Evaluates `ks_pv = 0` (`cols 0..31`) across all 4 `dt` tiles in `dg`
//      BEFORE `ks_pv = 1` (`cols 32..63`), stretching `o_acc[mt][dt]` `QMMA` RAW distance from `1-2`
//      instructions to `8-12` instructions while keeping `s_u[MT][8]` (`64` regs) dead before `PV`!
//   2. Companion Warp-Subset / Co-Resident CTA Ping-Pong Stagger (`pingpong_stagger_entry`):
//      Offsets `warp_id >= 4` (on `8`-warp `D = 256`) or odd co-resident CTAs `(blockIdx.x & 1)`
//      (on `2-CTA/SM` `D in {64, 96, 128}`) by ~half a brick (~192 ns) once before `step = 0` so
//      one warp subset executes Softmax `MUFU.EX2` (`16` SFU pipes/SM) while its SMSP companion
//      executes `QK^T` / `PV` `QMMA` on the Tensor Core!
// ============================================================================

template <int D>
__device__ __forceinline__ void pingpong_stagger_fwd_entry(int warp_id, int num_steps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (D == 256) {
        // `D = 256` runs `8` warps/CTA (`Warp w` and `Warp w+4` share SMSP `w`) with `KS_STEPS = 8`:
        // offsetting `warp_id >= 4` by ~256 ns aligns companion `QK^T QMMA` with `Warp 0..3` Softmax `MUFU.EX2`!
        if (num_steps >= 4 && warp_id >= 4) {
            __nanosleep(256);
        }
    } else {
        (void)warp_id;
        (void)num_steps;
    }
#else
    (void)warp_id;
    (void)num_steps;
#endif
}

template <int MT, int DT_TILES, bool BARRIER_DG = true>
__device__ __forceinline__ void pv_mma_all_dt_sm120a(
    float o_acc[MT][DT_TILES][4],
    const uint32_t p_fp8[MT][2][4],
    uint32_t sv_addr,
    int ld_r8,
    int ld_c1)
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t sf_unit = 0x7f7f7f7fu;
    #pragma unroll
    for (int dg = 0; dg < DT_TILES / 4; ++dg) {
        if constexpr (BARRIER_DG) {
            asm volatile("" ::: "memory");
        }
        uint32_t vb0[4][2];
        uint32_t vb1[4][2];
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int dt = dg * 4 + di;
            int vr = dt * 8 + ld_r8;
            int phys_c0 = swizzle_64B_col16(vr, ld_c1);
            int phys_c1 = swizzle_64B_col16(vr, 2 + ld_c1);
            ldmatrix_x2_b16(vb0[di][0], vb0[di][1], sv_addr + vr * 64 + phys_c0 * 16);
            ldmatrix_x2_b16(vb1[di][0], vb1[di][1], sv_addr + vr * 64 + phys_c1 * 16);
        }
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int dt = dg * 4 + di;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(o_acc[mt][dt], p_fp8[mt][0], vb0[di], o_acc[mt][dt], sf_unit, sf_unit);
            }
        }
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int dt = dg * 4 + di;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_m16n8k32_mxfp8_f32<0, 0, 0, 0>(o_acc[mt][dt], p_fp8[mt][1], vb1[di], o_acc[mt][dt], sf_unit, sf_unit);
            }
        }
    }
#else
    (void)o_acc; (void)p_fp8; (void)sv_addr; (void)ld_r8; (void)ld_c1;
#endif
}

template <typename data_t, int D, bool USE_MULTIPOLE, bool QK_FP8 = false>
__global__ __launch_bounds__(mma_fwd_threads<D>(), mma_fwd_min_ctas<D>()) void ray_attn_sparse_mma_fwd_kernel(
    const int8_t* __restrict__ Q_int8,            // [B * H_q, m_sb_win_count, 128, D] (INT8 or FP8 E4M3 storage)
    const float2* __restrict__ Q_scale,           // reinterpreted as float [B * H_q, m_sb_win_count, 128]
    const int8_t* __restrict__ K_int8,            // [B * H_kv, fine_kv_bricks, 64, D] (INT8 or FP8 E4M3 storage)
    const float* __restrict__ K_scale,            // [B * H_kv, fine_kv_bricks, 64]
    const uint8_t* __restrict__ V_fp8_T,          // [B * H_kv, fine_kv_bricks, D, 64] (FP8 E4M3, pi-permuted)
    const float* __restrict__ v_scale,            // [B, H_kv_stats_stride, D]
    const int8_t* __restrict__ K_mp_int8,         // [B * H_kv, mp_stride_bricks * 4, D] (INT8 or FP8 E4M3 storage)
    const uint8_t* __restrict__ V_mp_fp8,         // [B * H_kv, mp_stride_bricks * 4, D] (FP8 E4M3)
    const float4* __restrict__ mp_meta,           // [B * H_kv, mp_stride_bricks * 4] -> (k_pole_sc, log2_w, 1, 0)
    const int32_t* __restrict__ brick_to_seq,     // [num_kv_bricks * 64]
    const int32_t* __restrict__ fine_brick_valid, // [fine_kv_bricks]
    const int32_t* __restrict__ active_indices,   // [B * H_q, m_sb_win_count, active_stride]
    const int32_t* __restrict__ skipped_indices,  // [B * H_q, m_sb_win_count, skipped_stride]
    const int4* __restrict__ brick_counts,        // [B * H_q, m_sb_win_count] -> (num_act, num_mp_units, num_macro, 0)
    const data_t* __restrict__ gate_logits_bsh,   // optional [B, out_seq_len, H_q_stride]
    data_t* __restrict__ output_nhd,              // [B, out_seq_len, H_q_stride, D] (or uint8_t FP8 E4M3 when out_scale_pri != nullptr)
    data_t* __restrict__ output_aux_nhd,          // optional MMDiT txt stream [B, aux_seq_len, H_q_stride, D]
    float* __restrict__ lse_bhs,                  // optional [B, H_q_stride, out_seq_len + aux_seq_len] (FP32 natural-log LSE)
    int32_t seq_len,
    int32_t out_seq_offset,
    int32_t out_seq_len,
    int32_t aux_seq_len,
    int32_t h_q_count,
    int32_t h_q_stride,
    int32_t h_kv_count,
    int32_t h_kv_stats_stride,
    int32_t m_sb_start,
    int32_t m_sb_win_count,
    int32_t fine_kv_bricks,
    int32_t mp_stride_bricks,
    int32_t active_stride,
    int32_t skipped_stride,
    int32_t causal_span = 0,
    int32_t causal_prefix = 0,
    int32_t causal_vid_end = 0,
    int32_t causal_halo_start = -1,
    int32_t causal_halo_len = 0,
    int32_t causal_num_vid_bricks = 0,
    float* __restrict__ out_scale_pri = nullptr,
    float* __restrict__ out_scale_aux = nullptr)
{
    static_assert(D == 64 || D == 96 || D == 128 || D == 256,
                  "Ray Attention SparseMMA supports D in {64, 96, 128, 256}");
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int FWD_THREADS    = mma_fwd_threads<D>();                     // 128 (D=64,96,128) | 256 (D=256)
    constexpr int FWD_WARP_M     = mma_fwd_warp_m<D>();                      // 32  (D=64,96,128) | 16  (D=256)
    constexpr int MT             = mma_fwd_mt_tiles<D>();                    // 2   (D=64,96,128) | 1   (D=256)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES         = (D == 64) ? 4 : 2;
    constexpr int STAGE_SHIFT    = (D == 64) ? 2 : 1;
#else
    constexpr int STAGES         = 2;
    constexpr int STAGE_SHIFT    = 1;
#endif
    constexpr int STAGE_K_BYTES  = BLOCK_N * D;                              // 4096 | 6144 | 8192  | 16384 B
    constexpr int STAGE_V_BYTES  = D * BLOCK_N;                              // 4096 | 6144 | 8192  | 16384 B
    constexpr int Q_SMEM_BYTES   = BLOCK_M * D;                              // 8192 | 12288| 16384 | 32768 B
    constexpr int KS_STEPS       = D / 32;                                   // 2    | 3    | 4     | 8
    constexpr int DT_TILES       = D / 8;                                    // 8    | 12   | 16    | 32
    constexpr int K_ROW_CHUNKS16 = D / 16;                                   // 4    | 6    | 8     | 16
    constexpr int CPY_ITERS      = STAGE_K_BYTES / (FWD_THREADS * 16);       // 2    | 3    | 4     | 4
    constexpr int Q_CPY_ITERS    = Q_SMEM_BYTES / (FWD_THREADS * 16);        // 4    | 6    | 8     | 8

    const int tid      = threadIdx.x;     // 0..FWD_THREADS-1
    const int warp_id  = tid >> 5;        // 0..(FWD_THREADS/32)-1
    const int lane     = tid & 31;        // 0..31
    const int group_id = lane >> 2;       // 0..7
    const int tid4     = lane & 3;        // 0..3
    const int ld_r8    = lane & 7;
    const int ld_c1    = (lane >> 3) & 1;

    const int64_t row_idx  = static_cast<int64_t>(blockIdx.y) * m_sb_win_count + static_cast<int64_t>(blockIdx.x);
    const int4 counts      = __ldg(&brick_counts[row_idx]);
    const int num_active   = counts.x;
    const int num_skipped  = USE_MULTIPOLE ? counts.y : 0;

    float m_max[MT][2];
    float l_part[MT][2];
    float o_acc[MT][DT_TILES][4];

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        m_max[mt][0]  = -1e30f;
        m_max[mt][1]  = -1e30f;
        l_part[mt][0] = 0.0f;
        l_part[mt][1] = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < DT_TILES; ++dt) {
            o_acc[mt][dt][0] = 0.0f;
            o_acc[mt][dt][1] = 0.0f;
            o_acc[mt][dt][2] = 0.0f;
            o_acc[mt][dt][3] = 0.0f;
        }
    }

    uint8_t* q_smem_base  = dyn_smem + STAGES * (STAGE_K_BYTES + STAGE_V_BYTES);
    const uint32_t sq_base = smem_u32_addr(q_smem_base);
    constexpr uint32_t STAGE_SC_BYTES = BLOCK_N * sizeof(float);
    constexpr uint32_t MBAR_Q_OFF     = STAGES * (STAGE_K_BYTES + STAGE_V_BYTES) + Q_SMEM_BYTES + STAGES * STAGE_SC_BYTES;
    constexpr int      NUM_FWD_WARPS  = FWD_THREADS / 32;

    if (num_active > 0 || num_skipped > 0) {
        const int8_t* q_sb_gmem = Q_int8 + (row_idx * BLOCK_M) * D;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (tid == 0) {
            uint32_t mq = smem_u32_addr(dyn_smem + MBAR_Q_OFF);
            mbarrier_init_cta(mq, 1u);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                mbarrier_init_cta(mq + 8u + static_cast<uint32_t>(s) * 8u, 1u);
                if constexpr (D == 256) {
                    reinterpret_cast<uint32_t*>(dyn_smem + MBAR_Q_OFF + 32u)[s] = 0u;
                } else {
                    mbarrier_init_cta(mq + static_cast<uint32_t>(1 + STAGES + s) * 8u, NUM_FWD_WARPS);
                }
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            tma_warp_issue_1buf_evict_first<Q_SMEM_BYTES>(smem_u32_addr(dyn_smem + MBAR_Q_OFF), sq_base, q_sb_gmem);
        }
#else
        #pragma unroll
        for (int c = 0; c < Q_CPY_ITERS; ++c) {
            int off16 = (c * FWD_THREADS + tid) * 16;
            cp_async_cg_16B(sq_base + off16, q_sb_gmem + off16);
        }
#endif
    }

    // ========================================================================
    // STAGE A: Unified 2-Tier Multipole Prologue (INT8 / FP8 QK + MXFP8 PV)
    // ========================================================================
    if constexpr (USE_MULTIPOLE) {
        if (num_skipped > 0) {
            constexpr int V_RAW_STRIDE  = (D == 96) ? (D + 16) : (D + 32);       // 96 | 112 | 160 | 288 B -> 100% conflict-free 32-bank LDS!
            constexpr int V_RAW_BYTES   = BLOCK_N * V_RAW_STRIDE;                // <= STAGE_K_BYTES + STAGE_V_BYTES - 1024 for all D!
            constexpr int V_TR_ITERS    = (BLOCK_N * D) / (FWD_THREADS * 4);     // 8  | 12  | 16  | 16
            constexpr int D_GRP4_COUNT  = D / 4;                                 // 16 | 24  | 32  | 64

            uint8_t* mp_k_smem = dyn_smem;
            uint8_t* mp_v_smem = dyn_smem + STAGE_K_BYTES;
            uint8_t* mp_v_raw  = dyn_smem + STAGE_K_BYTES + STAGE_V_BYTES;
            float4*  smem_meta = reinterpret_cast<float4*>(mp_v_raw + V_RAW_BYTES);

            const uint32_t u_hq_a     = static_cast<uint32_t>(h_q_count);
            const uint32_t u_gqa_a    = (h_kv_count > 0 && h_kv_count < h_q_count)
                                      ? (u_hq_a / static_cast<uint32_t>(h_kv_count)) : 1u;
            const int64_t b_hkv_a     = static_cast<int64_t>(blockIdx.y / u_hq_a) * h_kv_count
                                      + static_cast<int64_t>((blockIdx.y % u_hq_a) / u_gqa_a);
            const int64_t total_poles = static_cast<int64_t>(mp_stride_bricks) * 4;
            const int32_t* skp_list   = skipped_indices + row_idx * skipped_stride;
            const int8_t*  k_mp_head  = K_mp_int8 + b_hkv_a * total_poles * D;
            const uint8_t* v_mp_head  = V_mp_fp8  + b_hkv_a * total_poles * D;
            const float4*  meta_head  = mp_meta   + b_hkv_a * total_poles;

            const uint32_t sk0    = smem_u32_addr(mp_k_smem);
            const uint32_t sv0    = smem_u32_addr(mp_v_smem);
            const uint32_t sv_raw = smem_u32_addr(mp_v_raw);

            for (int skp_base = 0; skp_base < num_skipped; skp_base += 16) {
                const int chunk_bricks = min(16, num_skipped - skp_base);
                const int chunk_poles  = chunk_bricks * 4;

                if (tid < BLOCK_N) {
                    if (tid < chunk_poles) {
                        int32_t brk_id = __ldg(&skp_list[skp_base + (tid >> 2)]);
                        smem_meta[tid] = load_float4_evict_last(&meta_head[static_cast<int64_t>(brk_id) * 4 + (tid & 3)]);
                    } else {
                        smem_meta[tid] = make_float4(0.0f, -1e30f, 0.0f, 0.0f);
                    }
                }

                #pragma unroll 1
                for (int c = 0; c < CPY_ITERS; ++c) {
                    int idx      = c * FWD_THREADS + tid;
                    int pole_col = idx / K_ROW_CHUNKS16;
                    int kc_log   = idx % K_ROW_CHUNKS16;
                    int kc_phys  = swizzle_k_col16<D>(pole_col, kc_log);
                    int k_pv     = seq_row_to_pv_col(pole_col);

                    if (pole_col < chunk_poles) {
                        int32_t brk_id  = __ldg(&skp_list[skp_base + (pole_col >> 2)]);
                        int64_t pole_id = static_cast<int64_t>(brk_id) * 4 + (pole_col & 3);
                        cp_async_cg_16B_evict_last(sk0    + pole_col * D            + kc_phys * 16, k_mp_head + pole_id * D + kc_log * 16);
                        cp_async_cg_16B_evict_last(sv_raw + k_pv     * V_RAW_STRIDE + kc_log  * 16, v_mp_head + pole_id * D + kc_log * 16);
                    } else {
                        *reinterpret_cast<uint4*>(mp_k_smem + pole_col * D            + kc_phys * 16) = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(mp_v_raw  + k_pv     * V_RAW_STRIDE + kc_log  * 16) = make_uint4(0, 0, 0, 0);
                    }
                }
                cp_async_commit();
                cp_async_wait<0>();
                __syncthreads();

                // 32-bank conflict-free SMEM `LDS.U32` -> butterfly `4x4` `PRMT` -> `STS.U32` into `mp_v_smem`
                #pragma unroll 4
                for (int it = 0; it < V_TR_ITERS; ++it) {
                    int q_idx  = it * (FWD_THREADS / 4) + (tid >> 2);
                    int d_grp4 = q_idx % D_GRP4_COUNT;
                    int k_grp4 = q_idx / D_GRP4_COUNT;
                    int k_pv   = k_grp4 * 4 + tid4;

                    uint32_t raw_u32 = *reinterpret_cast<const uint32_t*>(mp_v_raw + k_pv * V_RAW_STRIDE + d_grp4 * 4);
                    uint32_t tr      = transpose_4x4_bytes_quad(raw_u32, tid4);

                    int d       = d_grp4 * 4 + tid4;
                    int vc_phys = swizzle_64B_col16(d, k_grp4 >> 2);
                    *reinterpret_cast<uint32_t*>(mp_v_smem + d * 64 + vc_phys * 16 + (k_grp4 & 3) * 4) = tr;
                }
                __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                if (skp_base == 0) {
                    mbarrier_wait_parity_cta(smem_u32_addr(dyn_smem + MBAR_Q_OFF), 0u);
                }
#endif

                QkFrag s_u[MT][8];
                {
                    const int q_base_r = warp_id * FWD_WARP_M + (lane & 15);
                    #pragma unroll 1
                    for (int ks = 0; ks < KS_STEPS; ++ks) {
                        int qc_log = ks * 2 + (lane >> 4);
                        uint32_t qf[MT][4];
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            int qr = q_base_r + mt * 16;
                            ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * D + swizzle_k_col16<D>(qr, qc_log) * 16);
                        }

                        int log_c16 = ks * 2 + ld_c1;
                        if (ks == 0) {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                int phys_c16 = swizzle_k_col16<D>(kr, log_c16);
                                uint32_t kb_frag[2];
                                ldmatrix_x2_b16(kb_frag[0], kb_frag[1], sk0 + kr * D + phys_c16 * 16);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    if constexpr (QK_FP8) {
                                        qk_mma_fp8_1tile_zero(s_u[mt][nt].f, qf[mt], kb_frag);
                                    } else {
                                        mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb_frag);
                                    }
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                int phys_c16 = swizzle_k_col16<D>(kr, log_c16);
                                uint32_t kb_frag[2];
                                ldmatrix_x2_b16(kb_frag[0], kb_frag[1], sk0 + kr * D + phys_c16 * 16);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    if constexpr (QK_FP8) {
                                        qk_mma_fp8_1tile_accum(s_u[mt][nt].f, qf[mt], kb_frag);
                                    } else {
                                        mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb_frag, s_u[mt][nt].i);
                                    }
                                }
                            }
                        }
                    }
                }

                float brk_m[MT][2];
                {
                    const int q_r00 = warp_id * FWD_WARP_M + group_id;
                    const float* q_sc_ptr = reinterpret_cast<const float*>(Q_scale) + row_idx * BLOCK_M;
                    float q_sc[MT][2];
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        brk_m[mt][0] = -1e30f;
                        brk_m[mt][1] = -1e30f;
                        q_sc[mt][0]  = __ldg(&q_sc_ptr[q_r00 + mt * 16]);
                        q_sc[mt][1]  = __ldg(&q_sc_ptr[q_r00 + mt * 16 + 8]);
                    }

                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int col0 = nt * 8 + tid4 * 2;
                        float4 m0 = smem_meta[col0];
                        float4 m1 = smem_meta[col0 + 1];
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const float r0 = QK_FP8 ? s_u[mt][nt].f[0] : static_cast<float>(s_u[mt][nt].i[0]);
                            const float r1 = QK_FP8 ? s_u[mt][nt].f[1] : static_cast<float>(s_u[mt][nt].i[1]);
                            const float r2 = QK_FP8 ? s_u[mt][nt].f[2] : static_cast<float>(s_u[mt][nt].i[2]);
                            const float r3 = QK_FP8 ? s_u[mt][nt].f[3] : static_cast<float>(s_u[mt][nt].i[3]);

                            float f0 = (m0.y > -1e20f) ? (r0 * (q_sc[mt][0] * m0.x) + m0.y) : -1e30f;
                            float f1 = (m1.y > -1e20f) ? (r1 * (q_sc[mt][0] * m1.x) + m1.y) : -1e30f;
                            float f2 = (m0.y > -1e20f) ? (r2 * (q_sc[mt][1] * m0.x) + m0.y) : -1e30f;
                            float f3 = (m1.y > -1e20f) ? (r3 * (q_sc[mt][1] * m1.x) + m1.y) : -1e30f;

                            brk_m[mt][0] = fmaxf(brk_m[mt][0], fmaxf(f0, f1));
                            brk_m[mt][1] = fmaxf(brk_m[mt][1], fmaxf(f2, f3));

                            s_u[mt][nt].f[0] = f0; s_u[mt][nt].f[1] = f1;
                            s_u[mt][nt].f[2] = f2; s_u[mt][nt].f[3] = f3;
                        }
                    }
                }

                bool thread_nz = false;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    thread_nz = thread_nz || (brk_m[mt][0] > m_max[mt][0] - 15.5f) || (brk_m[mt][1] > m_max[mt][1] - 15.5f);
                }
                const bool any_nonzero = __any_sync(0xffffffffu, thread_nz);

                if (any_nonzero) {
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        float cm0 = fmaxf(m_max[mt][0], brk_m[mt][0]);
                        float cm1 = fmaxf(m_max[mt][1], brk_m[mt][1]);
                        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 1));
                        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 2));
                        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 1));
                        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 2));

                        if (cm0 > m_max[mt][0]) {
                            float a0 = (m_max[mt][0] > -1e20f) ? fast_exp2f(m_max[mt][0] - cm0) : 0.0f;
                            m_max[mt][0] = cm0;
                            l_part[mt][0] *= a0;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) {
                                o_acc[mt][dt][0] *= a0;
                                o_acc[mt][dt][1] *= a0;
                            }
                        }
                        if (cm1 > m_max[mt][1]) {
                            float a1 = (m_max[mt][1] > -1e20f) ? fast_exp2f(m_max[mt][1] - cm1) : 0.0f;
                            m_max[mt][1] = cm1;
                            l_part[mt][1] *= a1;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) {
                                o_acc[mt][dt][2] *= a1;
                                o_acc[mt][dt][3] *= a1;
                            }
                        }
                    }

                    uint32_t p_fp8[MT][2][4];
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        float lp0 = 0.0f;
                        float lp1 = 0.0f;
                        const float mb0 = m_max[mt][0] - 5.0f;
                        const float mb1 = m_max[mt][1] - 5.0f;
                        const float mf0 = m_max[mt][0] - 15.0f;
                        const float mf1 = m_max[mt][1] - 15.0f;
                        #pragma unroll
                        for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                            int b = ks_pv * 4;
                            float sf;
                            sf = s_u[mt][b + 0].f[0]; float p00 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 0].f[1]; float p01 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 1].f[0]; float p10 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 1].f[1]; float p11 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            p_fp8[mt][ks_pv][0] = pack_f32x4_to_e4m3x4_fast_sum(p00, p01, p10, p11, lp0);

                            sf = s_u[mt][b + 0].f[2]; float q02 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 0].f[3]; float q03 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 1].f[2]; float q12 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 1].f[3]; float q13 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            p_fp8[mt][ks_pv][1] = pack_f32x4_to_e4m3x4_fast_sum(q02, q03, q12, q13, lp1);

                            sf = s_u[mt][b + 2].f[0]; float p20 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 2].f[1]; float p21 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 3].f[0]; float p30 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 3].f[1]; float p31 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            p_fp8[mt][ks_pv][2] = pack_f32x4_to_e4m3x4_fast_sum(p20, p21, p30, p31, lp0);

                            sf = s_u[mt][b + 2].f[2]; float q22 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 2].f[3]; float q23 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 3].f[2]; float q32 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 3].f[3]; float q33 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            p_fp8[mt][ks_pv][3] = pack_f32x4_to_e4m3x4_fast_sum(q22, q23, q32, q33, lp1);
                        }
                        l_part[mt][0] += lp0;
                        l_part[mt][1] += lp1;
                    }

                    const uint32_t sf_unit_mp = 0x7f7f7f7fu;
                    #pragma unroll
                    for (int dg = 0; dg < DT_TILES / 4; ++dg) {
                        asm volatile("" ::: "memory");
                        #pragma unroll
                        for (int di = 0; di < 4; ++di) {
                            const int dt = dg * 4 + di;
                            int vr = dt * 8 + ld_r8;
                            int phys_c0 = swizzle_64B_col16(vr, ld_c1);
                            int phys_c1 = swizzle_64B_col16(vr, 2 + ld_c1);
                            uint32_t vb0[2], vb1[2];
                            ldmatrix_x2_b16(vb0[0], vb0[1], sv0 + vr * 64 + phys_c0 * 16);
                            ldmatrix_x2_b16(vb1[0], vb1[1], sv0 + vr * 64 + phys_c1 * 16);
                            if constexpr (MT == 2) {
                                pv_mma_brick_2tile_accum(
                                    o_acc[0][dt], o_acc[1][dt],
                                    p_fp8[0][0], p_fp8[0][1],
                                    p_fp8[1][0], p_fp8[1][1],
                                    vb0, vb1, sf_unit_mp
                                );
                            } else {
                                pv_mma_brick_1tile_accum(
                                    o_acc[0][dt],
                                    p_fp8[0][0], p_fp8[0][1],
                                    vb0, vb1, sf_unit_mp
                                );
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // ========================================================================
    // STAGE B: Single-Barrier 2-Stage `cp.async` Pipelined Active Fine Bricks
    // ========================================================================
    if (num_active > 0) {
        int64_t row_idx_b           = static_cast<int64_t>(blockIdx.y) * m_sb_win_count + static_cast<int64_t>(blockIdx.x);
        asm volatile("" : "+l"(row_idx_b));
        uint8_t* k_smem_base        = dyn_smem;
        uint8_t* v_smem_base        = dyn_smem + STAGES * STAGE_K_BYTES;
        float*   sc_smem_base       = reinterpret_cast<float*>(dyn_smem + STAGES * (STAGE_K_BYTES + STAGE_V_BYTES) + Q_SMEM_BYTES);
        const uint32_t u_hq_b       = static_cast<uint32_t>(h_q_count);
        const uint32_t u_gqa_b      = (h_kv_count > 0 && h_kv_count < h_q_count)
                                    ? (u_hq_b / static_cast<uint32_t>(h_kv_count)) : 1u;
        const int64_t b_hkv_b       = static_cast<int64_t>(blockIdx.y / u_hq_b) * h_kv_count
                                    + static_cast<int64_t>((blockIdx.y % u_hq_b) / u_gqa_b);
        const int32_t* act_list     = active_indices + row_idx_b * active_stride;
        const int8_t*  k_head_gmem  = K_int8  + b_hkv_b * fine_kv_bricks * STAGE_K_BYTES;
        const uint8_t* v_head_gmem  = V_fp8_T + b_hkv_b * fine_kv_bricks * STAGE_V_BYTES;
        const float*   sc_head_gmem = K_scale + b_hkv_b * fine_kv_bricks * BLOCK_N;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        auto issue_tma_stage = [&](int step_idx, int stage_slot) {
            const int64_t brk_id = static_cast<int64_t>(__ldg(&act_list[step_idx]) & CAUSAL_BRK_ID_MASK);
            tma_warp_issue_kv_brick<STAGE_K_BYTES, STAGE_V_BYTES, STAGE_SC_BYTES>(
                smem_u32_addr(dyn_smem + MBAR_Q_OFF + 8u + static_cast<uint32_t>(stage_slot) * 8u),
                smem_u32_addr(k_smem_base  + stage_slot * STAGE_K_BYTES), k_head_gmem  + brk_id * STAGE_K_BYTES,
                smem_u32_addr(v_smem_base  + stage_slot * STAGE_V_BYTES), v_head_gmem  + brk_id * STAGE_V_BYTES,
                smem_u32_addr(sc_smem_base + stage_slot * BLOCK_N),       sc_head_gmem + brk_id * BLOCK_N
            );
        };

        if (warp_id == 0) {
            if constexpr (USE_MULTIPOLE) {
                if (num_skipped > 0) {
                    fence_proxy_async_smem();
                }
            }
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                if (s < num_active) {
                    issue_tma_stage(s, s);
                }
            }
        }
        if (!USE_MULTIPOLE || num_skipped == 0) {
            mbarrier_wait_parity_cta(smem_u32_addr(dyn_smem + MBAR_Q_OFF), 0u);
        }
#else
        auto issue_stage_loads = [&](int step_idx, int stage_slot) {
            const int64_t brk_id = static_cast<int64_t>(__ldg(&act_list[step_idx]) & CAUSAL_BRK_ID_MASK);
            const int8_t*  gk  = k_head_gmem  + brk_id * STAGE_K_BYTES;
            const uint8_t* gv  = v_head_gmem  + brk_id * STAGE_V_BYTES;
            const float*   gsc = sc_head_gmem + brk_id * BLOCK_N;
            uint32_t sk_base  = smem_u32_addr(k_smem_base  + stage_slot * STAGE_K_BYTES);
            uint32_t sv_base  = smem_u32_addr(v_smem_base  + stage_slot * STAGE_V_BYTES);
            uint32_t ssc_base = smem_u32_addr(sc_smem_base + stage_slot * BLOCK_N);

            #pragma unroll
            for (int c = 0; c < CPY_ITERS; ++c) {
                int off16 = (c * FWD_THREADS + tid) * 16;
                cp_async_cg_16B_evict_last(sk_base + off16, gk + off16);
                cp_async_cg_16B_evict_last(sv_base + off16, gv + off16);
            }
            if (tid < (BLOCK_N / 4)) {
                cp_async_cg_16B_evict_last(ssc_base + tid * 16, gsc + tid * 4);
            }
        };

        issue_stage_loads(0, 0);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
#endif

        for (int step = 0; step < num_active; ++step) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            const int cur_stage = step & (STAGES - 1);
            const uint32_t cur_phase = static_cast<uint32_t>((step >> STAGE_SHIFT) & 1);
            mbarrier_wait_parity_cta(
                smem_u32_addr(dyn_smem + MBAR_Q_OFF + 8u + static_cast<uint32_t>(cur_stage) * 8u),
                cur_phase
            );
            if (step == 0) {
                pingpong_stagger_fwd_entry<D>(warp_id, num_active);
            }
#else
            const int cur_stage = step & 1;
            const int prefetch_step = step + 1;
            if (prefetch_step < num_active) {
                issue_stage_loads(prefetch_step, prefetch_step & 1);
                cp_async_commit();
            }
#endif

            uint64_t valid_mask64 = 0xFFFFFFFFFFFFFFFFull;
            {
                const int32_t cur_raw_act = __ldg(&act_list[step]);
                const int64_t cur_brk     = static_cast<int64_t>(cur_raw_act & CAUSAL_BRK_ID_MASK);
                const bool is_causal_brk  = (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0)
                                         && ((cur_raw_act & CAUSAL_BRK_MASK_FLAG) != 0);
                const int valid_n = (fine_brick_valid != nullptr)
                    ? __ldg(&fine_brick_valid[cur_brk])
                    : min(BLOCK_N, static_cast<int>(seq_len - cur_brk * BLOCK_N));

                if (valid_n < BLOCK_N || is_causal_brk) {
                    valid_mask64 = (MT == 1) ? 0xF0F0F0F0F0F0F0F0ull : 0ull;
                    int32_t qb[MT][2] = {};
                    int32_t b_idx_m   = 0;
                    const int32_t* k_lut = nullptr;
                    if (is_causal_brk) {
                        const int q_r00          = warp_id * FWD_WARP_M + group_id;
                        b_idx_m                  = static_cast<int32_t>(blockIdx.y / static_cast<uint32_t>(h_q_count));
                        const int64_t m_glob_q   = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
                        const int32_t* q_seq_lut = brick_to_seq + m_glob_q * BLOCK_M;
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            qb[mt][0] = masked_query_token_tag(__ldg(&q_seq_lut[q_r00 + mt * 16]),     b_idx_m, causal_span, causal_prefix, causal_vid_end);
                            qb[mt][1] = masked_query_token_tag(__ldg(&q_seq_lut[q_r00 + mt * 16 + 8]), b_idx_m, causal_span, causal_prefix, causal_vid_end);
                        }
                        const int64_t k_glob = (causal_halo_start < 0)
                            ? cur_brk
                            : ((cur_brk < causal_halo_len)
                                ? (static_cast<int64_t>(causal_halo_start) + cur_brk)
                                : (static_cast<int64_t>(causal_num_vid_bricks) + (cur_brk - causal_halo_len)));
                        k_lut = brick_to_seq + k_glob * BLOCK_N;
                    }
                    #pragma unroll 1
                    for (int nt = 0; nt < 8; ++nt) {
                        int col0  = nt * 8 + tid4 * 2;
                        bool v_c0 = (col0 < valid_n);
                        bool v_c1 = (col0 + 1 < valid_n);
                        int32_t kb0 = 0, kb1 = 0;
                        if (is_causal_brk) {
                            kb0 = v_c0 ? masked_key_token_tag(__ldg(&k_lut[col0]),     b_idx_m, causal_span, causal_prefix, causal_vid_end) : 0;
                            kb1 = v_c1 ? masked_key_token_tag(__ldg(&k_lut[col0 + 1]), b_idx_m, causal_span, causal_prefix, causal_vid_end) : 0;
                        }
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            bool ok0 = v_c0 && (!is_causal_brk || is_masked_pair_allowed(qb[mt][0], kb0, causal_span));
                            bool ok1 = v_c1 && (!is_causal_brk || is_masked_pair_allowed(qb[mt][0], kb1, causal_span));
                            bool ok2 = v_c0 && (!is_causal_brk || is_masked_pair_allowed(qb[mt][1], kb0, causal_span));
                            bool ok3 = v_c1 && (!is_causal_brk || is_masked_pair_allowed(qb[mt][1], kb1, causal_span));
                            uint64_t mb4 = (ok0 ? 1ull : 0ull) | (ok1 ? 2ull : 0ull) | (ok2 ? 4ull : 0ull) | (ok3 ? 8ull : 0ull);
                            valid_mask64 |= (mb4 << (nt * 8 + mt * 4));
                        }
                    }
                }
            }

            const float*   k_sc_brk = sc_smem_base + cur_stage * BLOCK_N;
            const uint32_t sk_stage = smem_u32_addr(k_smem_base + cur_stage * STAGE_K_BYTES);
            const uint32_t sv_stage = smem_u32_addr(v_smem_base + cur_stage * STAGE_V_BYTES);

            QkFrag s_u[MT][8];
            {
                const int q_base_r = warp_id * FWD_WARP_M + (lane & 15);
                #pragma unroll 1
                for (int ks = 0; ks < KS_STEPS; ++ks) {
                    int qc_log = ks * 2 + (lane >> 4);
                    uint32_t qf[MT][4];
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        int qr = q_base_r + mt * 16;
                        ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * D + swizzle_k_col16<D>(qr, qc_log) * 16);
                    }

                    int log_c16 = ks * 2 + ld_c1;
                    if (ks == 0) {
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            int kr = nt * 8 + ld_r8;
                            int phys_c16 = swizzle_k_col16<D>(kr, log_c16);
                            uint32_t kb_frag[2];
                            ldmatrix_x2_b16(kb_frag[0], kb_frag[1], sk_stage + kr * D + phys_c16 * 16);
                            #pragma unroll
                            for (int mt = 0; mt < MT; ++mt) {
                                if constexpr (QK_FP8) {
                                    qk_mma_fp8_1tile_zero(s_u[mt][nt].f, qf[mt], kb_frag);
                                } else {
                                    mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb_frag);
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            int kr = nt * 8 + ld_r8;
                            int phys_c16 = swizzle_k_col16<D>(kr, log_c16);
                            uint32_t kb_frag[2];
                            ldmatrix_x2_b16(kb_frag[0], kb_frag[1], sk_stage + kr * D + phys_c16 * 16);
                            #pragma unroll
                            for (int mt = 0; mt < MT; ++mt) {
                                if constexpr (QK_FP8) {
                                    qk_mma_fp8_1tile_accum(s_u[mt][nt].f, qf[mt], kb_frag);
                                } else {
                                    mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb_frag, s_u[mt][nt].i);
                                }
                            }
                        }
                    }
                }
            }

            float brk_m[MT][2];
            {
                const int q_r00 = warp_id * FWD_WARP_M + group_id;
                const float* q_sc_ptr = reinterpret_cast<const float*>(Q_scale) + row_idx_b * BLOCK_M;
                float q_sc[MT][2];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    brk_m[mt][0] = -1e31f;
                    brk_m[mt][1] = -1e31f;
                    q_sc[mt][0]  = __ldg(&q_sc_ptr[q_r00 + mt * 16]);
                    q_sc[mt][1]  = __ldg(&q_sc_ptr[q_r00 + mt * 16 + 8]);
                }

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col0 = nt * 8 + tid4 * 2;
                    float2 k01 = *reinterpret_cast<const float2*>(&k_sc_brk[col0]);
                    const uint32_t m_byte = static_cast<uint32_t>(valid_mask64 >> (nt * 8));

                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const float r0 = QK_FP8 ? s_u[mt][nt].f[0] : static_cast<float>(s_u[mt][nt].i[0]);
                        const float r1 = QK_FP8 ? s_u[mt][nt].f[1] : static_cast<float>(s_u[mt][nt].i[1]);
                        const float r2 = QK_FP8 ? s_u[mt][nt].f[2] : static_cast<float>(s_u[mt][nt].i[2]);
                        const float r3 = QK_FP8 ? s_u[mt][nt].f[3] : static_cast<float>(s_u[mt][nt].i[3]);

                        float f0 = (r0 * k01.x) * q_sc[mt][0];
                        float f1 = (r1 * k01.y) * q_sc[mt][0];
                        float f2 = (r2 * k01.x) * q_sc[mt][1];
                        float f3 = (r3 * k01.y) * q_sc[mt][1];

                        if (valid_mask64 != 0xFFFFFFFFFFFFFFFFull) {
                            const uint32_t mb4 = m_byte >> (mt * 4);
                            if ((mb4 & 1u) == 0u) f0 = -1e31f;
                            if ((mb4 & 2u) == 0u) f1 = -1e31f;
                            if ((mb4 & 4u) == 0u) f2 = -1e31f;
                            if ((mb4 & 8u) == 0u) f3 = -1e31f;
                        }

                        brk_m[mt][0] = fmaxf(brk_m[mt][0], fmaxf(f0, f1));
                        brk_m[mt][1] = fmaxf(brk_m[mt][1], fmaxf(f2, f3));

                        s_u[mt][nt].f[0] = f0; s_u[mt][nt].f[1] = f1;
                        s_u[mt][nt].f[2] = f2; s_u[mt][nt].f[3] = f3;
                    }
                }
            }

            bool thread_nz = false;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                thread_nz = thread_nz || (brk_m[mt][0] > m_max[mt][0] - 15.5f) || (brk_m[mt][1] > m_max[mt][1] - 15.5f);
            }
            const bool any_nonzero = __any_sync(0xffffffffu, thread_nz);

            if (any_nonzero) {
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    float cm0 = fmaxf(m_max[mt][0], brk_m[mt][0]);
                    float cm1 = fmaxf(m_max[mt][1], brk_m[mt][1]);
                    cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 1));
                    cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 2));
                    cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 1));
                    cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 2));

                    if (cm0 > m_max[mt][0]) {
                        float a0 = (m_max[mt][0] > -1e20f) ? fast_exp2f(m_max[mt][0] - cm0) : 0.0f;
                        m_max[mt][0] = cm0;
                        l_part[mt][0] *= a0;
                        #pragma unroll
                        for (int dt = 0; dt < DT_TILES; ++dt) {
                            o_acc[mt][dt][0] *= a0;
                            o_acc[mt][dt][1] *= a0;
                        }
                    }
                    if (cm1 > m_max[mt][1]) {
                        float a1 = (m_max[mt][1] > -1e20f) ? fast_exp2f(m_max[mt][1] - cm1) : 0.0f;
                        m_max[mt][1] = cm1;
                        l_part[mt][1] *= a1;
                        #pragma unroll
                        for (int dt = 0; dt < DT_TILES; ++dt) {
                            o_acc[mt][dt][2] *= a1;
                            o_acc[mt][dt][3] *= a1;
                        }
                    }
                }

                uint32_t p_fp8[MT][2][4];
                if (__all_sync(0xffffffffu, valid_mask64 == 0xFFFFFFFFFFFFFFFFull)) {
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        float lp0 = 0.0f;
                        float lp1 = 0.0f;
                        const float mb0 = m_max[mt][0] - 5.0f;
                        const float mb1 = m_max[mt][1] - 5.0f;
                        #pragma unroll
                        for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                            int b = ks_pv * 4;
                            float p00 = fast_exp2f(s_u[mt][b + 0].f[0] - mb0);
                            float p01 = fast_exp2f(s_u[mt][b + 0].f[1] - mb0);
                            float p10 = fast_exp2f(s_u[mt][b + 1].f[0] - mb0);
                            float p11 = fast_exp2f(s_u[mt][b + 1].f[1] - mb0);
                            p_fp8[mt][ks_pv][0] = pack_f32x4_to_e4m3x4_fast_sum(p00, p01, p10, p11, lp0);

                            float q02 = fast_exp2f(s_u[mt][b + 0].f[2] - mb1);
                            float q03 = fast_exp2f(s_u[mt][b + 0].f[3] - mb1);
                            float q12 = fast_exp2f(s_u[mt][b + 1].f[2] - mb1);
                            float q13 = fast_exp2f(s_u[mt][b + 1].f[3] - mb1);
                            p_fp8[mt][ks_pv][1] = pack_f32x4_to_e4m3x4_fast_sum(q02, q03, q12, q13, lp1);

                            float p20 = fast_exp2f(s_u[mt][b + 2].f[0] - mb0);
                            float p21 = fast_exp2f(s_u[mt][b + 2].f[1] - mb0);
                            float p30 = fast_exp2f(s_u[mt][b + 3].f[0] - mb0);
                            float p31 = fast_exp2f(s_u[mt][b + 3].f[1] - mb0);
                            p_fp8[mt][ks_pv][2] = pack_f32x4_to_e4m3x4_fast_sum(p20, p21, p30, p31, lp0);

                            float q22 = fast_exp2f(s_u[mt][b + 2].f[2] - mb1);
                            float q23 = fast_exp2f(s_u[mt][b + 2].f[3] - mb1);
                            float q32 = fast_exp2f(s_u[mt][b + 3].f[2] - mb1);
                            float q33 = fast_exp2f(s_u[mt][b + 3].f[3] - mb1);
                            p_fp8[mt][ks_pv][3] = pack_f32x4_to_e4m3x4_fast_sum(q22, q23, q32, q33, lp1);
                        }
                        l_part[mt][0] += lp0;
                        l_part[mt][1] += lp1;
                    }
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        float lp0 = 0.0f;
                        float lp1 = 0.0f;
                        const float mb0 = m_max[mt][0] - 5.0f;
                        const float mb1 = m_max[mt][1] - 5.0f;
                        const float mf0 = m_max[mt][0] - 15.0f;
                        const float mf1 = m_max[mt][1] - 15.0f;
                        #pragma unroll
                        for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                            int b = ks_pv * 4;
                            float sf;
                            sf = s_u[mt][b + 0].f[0]; float p00 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 0].f[1]; float p01 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 1].f[0]; float p10 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 1].f[1]; float p11 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            p_fp8[mt][ks_pv][0] = pack_f32x4_to_e4m3x4_fast_sum(p00, p01, p10, p11, lp0);

                            sf = s_u[mt][b + 0].f[2]; float q02 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 0].f[3]; float q03 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 1].f[2]; float q12 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 1].f[3]; float q13 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            p_fp8[mt][ks_pv][1] = pack_f32x4_to_e4m3x4_fast_sum(q02, q03, q12, q13, lp1);

                            sf = s_u[mt][b + 2].f[0]; float p20 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 2].f[1]; float p21 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 3].f[0]; float p30 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            sf = s_u[mt][b + 3].f[1]; float p31 = (sf > mf0) ? fast_exp2f(sf - mb0) : 0.0f;
                            p_fp8[mt][ks_pv][2] = pack_f32x4_to_e4m3x4_fast_sum(p20, p21, p30, p31, lp0);

                            sf = s_u[mt][b + 2].f[2]; float q22 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 2].f[3]; float q23 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 3].f[2]; float q32 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            sf = s_u[mt][b + 3].f[3]; float q33 = (sf > mf1) ? fast_exp2f(sf - mb1) : 0.0f;
                            p_fp8[mt][ks_pv][3] = pack_f32x4_to_e4m3x4_fast_sum(q22, q23, q32, q33, lp1);
                        }
                        l_part[mt][0] += lp0;
                        l_part[mt][1] += lp1;
                    }
                }

#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                pv_mma_all_dt_sm120a<MT, DT_TILES, true>(o_acc, p_fp8, sv_stage, ld_r8, ld_c1);
#else
                const uint32_t sf_unit_pv = 0x7f7f7f7fu;
                #pragma unroll
                for (int dg = 0; dg < DT_TILES / 4; ++dg) {
                    asm volatile("" ::: "memory");
                    #pragma unroll
                    for (int di = 0; di < 4; ++di) {
                        const int dt = dg * 4 + di;
                        int vr = dt * 8 + ld_r8;
                        int phys_c0 = swizzle_64B_col16(vr, ld_c1);
                        int phys_c1 = swizzle_64B_col16(vr, 2 + ld_c1);
                        uint32_t vb0[2], vb1[2];
                        ldmatrix_x2_b16(vb0[0], vb0[1], sv_stage + vr * 64 + phys_c0 * 16);
                        ldmatrix_x2_b16(vb1[0], vb1[1], sv_stage + vr * 64 + phys_c1 * 16);
                        if constexpr (MT == 2) {
                            pv_mma_brick_2tile_accum(
                                o_acc[0][dt], o_acc[1][dt],
                                p_fp8[0][0], p_fp8[0][1],
                                p_fp8[1][0], p_fp8[1][1],
                                vb0, vb1, sf_unit_pv
                            );
                        } else {
                            pv_mma_brick_1tile_accum(
                                o_acc[0][dt],
                                p_fp8[0][0], p_fp8[0][1],
                                vb0, vb1, sf_unit_pv
                            );
                        }
                    }
                }
#endif
            }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            __syncwarp();
            fence_proxy_async_smem();
            if constexpr (D == 256) {
                if (step + STAGES < num_active) {
                    uint32_t prev_w = 0u;
                    if (lane == 0) {
                        prev_w = smem_inc_acq_rel_cta<NUM_FWD_WARPS - 1>(
                            smem_u32_addr(dyn_smem + MBAR_Q_OFF + 32u + static_cast<uint32_t>(cur_stage) * 4u)
                        );
                    }
                    if (__shfl_sync(0xffffffffu, prev_w, 0) == static_cast<uint32_t>(NUM_FWD_WARPS - 1)) {
                        issue_tma_stage(step + STAGES, cur_stage);
                    }
                }
            } else {
                constexpr uint32_t EMPTY_OFF = MBAR_Q_OFF + static_cast<uint32_t>(1 + STAGES) * 8u;
                if (lane == 0) {
                    mbarrier_arrive_cta(smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(cur_stage) * 8u));
                }
                if (step + STAGES < num_active && warp_id == 0) {
                    mbarrier_wait_parity_cta(
                        smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(cur_stage) * 8u),
                        cur_phase
                    );
                    issue_tma_stage(step + STAGES, cur_stage);
                }
            }
#else
            cp_async_wait<0>();
            if (step + 1 < num_active) {
                __syncthreads();
            }
#endif
        }
    }

    // ========================================================================
    // STAGE C: Epilogue — Final Denominator Reduction, V Dequant, Fused Gate,
    //          Optional Per-(Token, Head) FP8 E4M3 Quantization & NHD Scatter
    // ========================================================================
    const int64_t  m_global      = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
    const uint32_t u_hq_c        = static_cast<uint32_t>(h_q_count);
    const uint32_t u_gqa_c       = (h_kv_count > 0 && h_kv_count < h_q_count)
                                 ? (u_hq_c / static_cast<uint32_t>(h_kv_count)) : 1u;
    const int64_t  b_idx         = static_cast<int64_t>(blockIdx.y / u_hq_c);
    const int64_t  h_q           = static_cast<int64_t>(blockIdx.y % u_hq_c);
    const int32_t* sb_q_lut      = (brick_to_seq != nullptr) ? (brick_to_seq + m_global * BLOCK_M) : nullptr;
    const int64_t  h_kv_local    = static_cast<int64_t>((blockIdx.y % u_hq_c) / u_gqa_c);
    const float*   vs_head       = v_scale + (b_idx * h_kv_stats_stride + h_kv_local) * D;
    const int32_t  eff_hq_stride = (h_q_stride < 0) ? (-h_q_stride) : h_q_stride;
    const bool     per_elem_gate = (gate_logits_bsh != nullptr && h_q_stride < 0);
    const int64_t  lse_seq_len   = static_cast<int64_t>(out_seq_len) + ((output_aux_nhd != nullptr) ? static_cast<int64_t>(aux_seq_len) : 0);
    if (out_scale_pri == nullptr) {
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float l0 = l_part[mt][0];
        float l1 = l_part[mt][1];
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

        float inv_d0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_d1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

        const int q_r0 = warp_id * FWD_WARP_M + mt * 16 + group_id;
        const int q_r1 = q_r0 + 8;
        const int32_t s0 = (sb_q_lut != nullptr)
            ? __ldg(&sb_q_lut[q_r0])
            : static_cast<int32_t>(m_global * BLOCK_M + q_r0);
        const int32_t s1 = (sb_q_lut != nullptr)
            ? __ldg(&sb_q_lut[q_r1])
            : static_cast<int32_t>(m_global * BLOCK_M + q_r1);

        const int32_t rel_s0 = s0 - out_seq_offset;
        const int32_t rel_s1 = s1 - out_seq_offset;
        const bool v0_pri = (s0 >= 0 && s0 < seq_len && rel_s0 >= 0 && rel_s0 < out_seq_len);
        const bool v1_pri = (s1 >= 0 && s1 < seq_len && rel_s1 >= 0 && rel_s1 < out_seq_len);
        const int32_t aux_s0 = rel_s0 - out_seq_len;
        const int32_t aux_s1 = rel_s1 - out_seq_len;
        const bool v0_aux = (!v0_pri && output_aux_nhd != nullptr && s0 >= 0 && s0 < seq_len && aux_s0 >= 0 && aux_s0 < aux_seq_len);
        const bool v1_aux = (!v1_pri && output_aux_nhd != nullptr && s1 >= 0 && s1 < seq_len && aux_s1 >= 0 && aux_s1 < aux_seq_len);

        const int64_t pri_tok_idx0 = (b_idx * out_seq_len + rel_s0) * eff_hq_stride + h_q;
        const int64_t pri_tok_idx1 = (b_idx * out_seq_len + rel_s1) * eff_hq_stride + h_q;
        const int64_t aux_tok_idx0 = (b_idx * aux_seq_len + aux_s0) * eff_hq_stride + h_q;
        const int64_t aux_tok_idx1 = (b_idx * aux_seq_len + aux_s1) * eff_hq_stride + h_q;

        if (gate_logits_bsh != nullptr && h_q_stride > 0) {
            if (v0_pri) {
                float g0 = to_f32<data_t>(__ldg(&gate_logits_bsh[pri_tok_idx0]));
                inv_d0 *= fast_2sigmoidf(g0);
            }
            if (v1_pri) {
                float g1 = to_f32<data_t>(__ldg(&gate_logits_bsh[pri_tok_idx1]));
                inv_d1 *= fast_2sigmoidf(g1);
            }
        }

        struct alignas(4) PairT { data_t a; data_t b; };

        if (out_scale_pri == nullptr) {
            constexpr int WARP_EPILOGUE_BYTES = 16 * ((D == 96) ? 128 : D) * 2;
            data_t* out_row0 = v0_pri
                ? (output_nhd + pri_tok_idx0 * D)
                : (v0_aux ? (output_aux_nhd + aux_tok_idx0 * D) : nullptr);
            data_t* out_row1 = v1_pri
                ? (output_nhd + pri_tok_idx1 * D)
                : (v1_aux ? (output_aux_nhd + aux_tok_idx1 * D) : nullptr);

            if (__any_sync(0xffffffffu, out_row0 != nullptr || out_row1 != nullptr)) {
                #pragma unroll
                for (int dt = 0; dt < DT_TILES; ++dt) {
                    int col = dt * 8 + tid4 * 2;
                    float vs0 = __ldg(&vs_head[col]);
                    float vs1 = __ldg(&vs_head[col + 1]);
                    float r0_0 = o_acc[mt][dt][0] * inv_d0 * vs0;
                    float r0_1 = o_acc[mt][dt][1] * inv_d0 * vs1;
                    float r1_0 = o_acc[mt][dt][2] * inv_d1 * vs0;
                    float r1_1 = o_acc[mt][dt][3] * inv_d1 * vs1;
                    if (per_elem_gate) {
                        if (v0_pri) {
                            const data_t* gr0 = gate_logits_bsh + pri_tok_idx0 * D + col;
                            uint32_t g_bits = __ldg(reinterpret_cast<const uint32_t*>(gr0));
                            const PairT* gp = reinterpret_cast<const PairT*>(&g_bits);
                            r0_0 *= fast_sigmoidf(to_f32<data_t>(gp->a));
                            r0_1 *= fast_sigmoidf(to_f32<data_t>(gp->b));
                        }
                        if (v1_pri) {
                            const data_t* gr1 = gate_logits_bsh + pri_tok_idx1 * D + col;
                            uint32_t g_bits = __ldg(reinterpret_cast<const uint32_t*>(gr1));
                            const PairT* gp = reinterpret_cast<const PairT*>(&g_bits);
                            r1_0 *= fast_sigmoidf(to_f32<data_t>(gp->a));
                            r1_1 *= fast_sigmoidf(to_f32<data_t>(gp->b));
                        }
                    }
                    o_acc[mt][dt][0] = r0_0;
                    o_acc[mt][dt][1] = r0_1;
                    o_acc[mt][dt][2] = r1_0;
                    o_acc[mt][dt][3] = r1_1;
                }
                epilogue_store_mma_warp_tile_streaming<data_t, D>(
                    dyn_smem + warp_id * WARP_EPILOGUE_BYTES,
                    o_acc[mt], out_row0, out_row1, lane
                );
            }
        } else {
            uint8_t* fp8_pri = reinterpret_cast<uint8_t*>(output_nhd);
            uint8_t* fp8_aux = reinterpret_cast<uint8_t*>(output_aux_nhd);
            uint8_t* fp8_row0 = v0_pri
                ? (fp8_pri + pri_tok_idx0 * D)
                : (v0_aux ? (fp8_aux + aux_tok_idx0 * D) : nullptr);
            uint8_t* fp8_row1 = v1_pri
                ? (fp8_pri + pri_tok_idx1 * D)
                : (v1_aux ? (fp8_aux + aux_tok_idx1 * D) : nullptr);

            float amax0 = 0.0f;
            float amax1 = 0.0f;
            #pragma unroll
            for (int dt = 0; dt < DT_TILES; ++dt) {
                int col = dt * 8 + tid4 * 2;
                float vs0 = __ldg(&vs_head[col]);
                float vs1 = __ldg(&vs_head[col + 1]);

                if (fp8_row0 != nullptr) {
                    float o0 = o_acc[mt][dt][0] * inv_d0 * vs0;
                    float o1 = o_acc[mt][dt][1] * inv_d0 * vs1;
                    if (per_elem_gate && v0_pri) {
                        const data_t* gr0 = gate_logits_bsh + pri_tok_idx0 * D + col;
                        uint32_t g_bits = __ldg(reinterpret_cast<const uint32_t*>(gr0));
                        const PairT* gp = reinterpret_cast<const PairT*>(&g_bits);
                        o0 *= fast_sigmoidf(to_f32<data_t>(gp->a));
                        o1 *= fast_sigmoidf(to_f32<data_t>(gp->b));
                    }
                    o_acc[mt][dt][0] = o0;
                    o_acc[mt][dt][1] = o1;
                    amax0 = fmaxf(amax0, fmaxf(fabsf(o0), fabsf(o1)));
                }
                if (fp8_row1 != nullptr) {
                    float o2 = o_acc[mt][dt][2] * inv_d1 * vs0;
                    float o3 = o_acc[mt][dt][3] * inv_d1 * vs1;
                    if (per_elem_gate && v1_pri) {
                        const data_t* gr1 = gate_logits_bsh + pri_tok_idx1 * D + col;
                        uint32_t g_bits = __ldg(reinterpret_cast<const uint32_t*>(gr1));
                        const PairT* gp = reinterpret_cast<const PairT*>(&g_bits);
                        o2 *= fast_sigmoidf(to_f32<data_t>(gp->a));
                        o3 *= fast_sigmoidf(to_f32<data_t>(gp->b));
                    }
                    o_acc[mt][dt][2] = o2;
                    o_acc[mt][dt][3] = o3;
                    amax1 = fmaxf(amax1, fmaxf(fabsf(o2), fabsf(o3)));
                }
            }

            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

            const float sc0     = fmaxf(amax0 * (1.0f / FP8_OUT_MAX_SCALE), 1e-12f);
            const float sc1     = fmaxf(amax1 * (1.0f / FP8_OUT_MAX_SCALE), 1e-12f);
            const float inv_sc0 = 1.0f / sc0;
            const float inv_sc1 = 1.0f / sc1;

            #pragma unroll
            for (int dt = 0; dt < DT_TILES; ++dt) {
                int col = dt * 8 + tid4 * 2;
                if (fp8_row0 != nullptr) {
                    float2 f01 = make_float2(o_acc[mt][dt][0] * inv_sc0, o_acc[mt][dt][1] * inv_sc0);
                    uint16_t pk0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
                    *reinterpret_cast<uint16_t*>(fp8_row0 + col) = pk0;
                }
                if (fp8_row1 != nullptr) {
                    float2 f23 = make_float2(o_acc[mt][dt][2] * inv_sc1, o_acc[mt][dt][3] * inv_sc1);
                    uint16_t pk1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
                    *reinterpret_cast<uint16_t*>(fp8_row1 + col) = pk1;
                }
            }

            if (tid4 == 0) {
                if (v0_pri) {
                    out_scale_pri[pri_tok_idx0] = sc0;
                } else if (v0_aux && out_scale_aux != nullptr) {
                    out_scale_aux[aux_tok_idx0] = sc0;
                }
                if (v1_pri) {
                    out_scale_pri[pri_tok_idx1] = sc1;
                } else if (v1_aux && out_scale_aux != nullptr) {
                    out_scale_aux[aux_tok_idx1] = sc1;
                }
            }
        }

        if (lse_bhs != nullptr && tid4 == 0) {
            float* lse_head = lse_bhs + (b_idx * eff_hq_stride + h_q) * lse_seq_len;
            if (v0_pri || v0_aux) {
                float base0 = lse_head[rel_s0];
                lse_head[rel_s0] = (l0 > 0.0f)
                    ? (base0 + (m_max[mt][0] + fast_log2f(l0 * INV_FP8_PV_P_SCALE)) * LN2_F32)
                    : __int_as_float(0xff800000u);
            }
            if (v1_pri || v1_aux) {
                float base1 = lse_head[rel_s1];
                lse_head[rel_s1] = (l1 > 0.0f)
                    ? (base1 + (m_max[mt][1] + fast_log2f(l1 * INV_FP8_PV_P_SCALE)) * LN2_F32)
                    : __int_as_float(0xff800000u);
            }
        }
    }
}

// ============================================================================
// Unmasked Full-Sequence Dense Tensor-Core Forward Kernel (`D in {64, 96, 128, 256}`)
//   Single-barrier 2-stage cp.async pipeline over flat 64-token KV tiles with
//   swizzled SMEM Q reuse (0 B router/multipole scratch).
// ============================================================================

template <typename data_t, int D, bool QK_FP8 = false>
__global__ __launch_bounds__(mma_fwd_threads<D>(), mma_fwd_min_ctas<D>()) void ray_attn_dense_mma_fwd_kernel(
    const int8_t* __restrict__ Q_int8,            // [B * H_q, m_sb_win_count, 128, D] (INT8 or FP8 E4M3 storage)
    const float2* __restrict__ Q_scale,           // reinterpreted as float [B * H_q, m_sb_win_count, 128]
    const int8_t* __restrict__ K_int8,            // [B * H_kv, fine_kv_bricks, 64, D] (INT8 or FP8 E4M3 storage)
    const float* __restrict__ K_scale,            // [B * H_kv, fine_kv_bricks, 64]
    const uint8_t* __restrict__ V_fp8_T,          // [B * H_kv, fine_kv_bricks, D, 64] (FP8 E4M3, pi-permuted)
    const float* __restrict__ v_scale,            // [B, H_kv_stats_stride, D]
    const data_t* __restrict__ gate_logits_bsh,   // optional [B, out_seq_len, H_q_stride]
    data_t* __restrict__ output_nhd,              // [B, out_seq_len, H_q_stride, D] (or uint8_t FP8 E4M3 when out_scale_pri != nullptr)
    data_t* __restrict__ output_aux_nhd,          // optional MMDiT txt stream [B, aux_seq_len, H_q_stride, D]
    float* __restrict__ lse_bhs,                  // optional [B, H_q_stride, out_seq_len + aux_seq_len]
    int32_t seq_len,
    int32_t out_seq_offset,
    int32_t out_seq_len,
    int32_t aux_seq_len,
    int32_t h_q_count,
    int32_t h_q_stride,
    int32_t h_kv_count,
    int32_t h_kv_stats_stride,
    int32_t m_sb_start,
    int32_t m_sb_win_count,
    int32_t fine_kv_bricks,
    float* __restrict__ out_scale_pri = nullptr,
    float* __restrict__ out_scale_aux = nullptr)
{
    static_assert(D == 64 || D == 96 || D == 128 || D == 256,
                  "Ray Attention DenseMMA supports D in {64, 96, 128, 256}");
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int FWD_THREADS    = mma_fwd_threads<D>();                     // 128 (D=64,96,128) | 256 (D=256)
    constexpr int FWD_WARP_M     = mma_fwd_warp_m<D>();                      // 32  (D=64,96,128) | 16  (D=256)
    constexpr int MT             = mma_fwd_mt_tiles<D>();                    // 2   (D=64,96,128) | 1   (D=256)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES         = (D == 64) ? 4 : 2;
    constexpr int STAGE_SHIFT    = (D == 64) ? 2 : 1;
#else
    constexpr int STAGES         = 2;
    constexpr int STAGE_SHIFT    = 1;
#endif
    constexpr int STAGE_K_BYTES  = BLOCK_N * D;                              // 4096 | 6144 | 8192  | 16384 B
    constexpr int STAGE_V_BYTES  = D * BLOCK_N;                              // 4096 | 6144 | 8192  | 16384 B
    constexpr int Q_SMEM_BYTES   = BLOCK_M * D;                              // 8192 | 12288| 16384 | 32768 B
    constexpr int KS_STEPS       = D / 32;                                   // 2    | 3    | 4     | 8
    constexpr int DT_TILES       = D / 8;                                    // 8    | 12   | 16    | 32
    constexpr int K_ROW_CHUNKS16 = D / 16;                                   // 4    | 6    | 8     | 16
    constexpr int CPY_ITERS      = STAGE_K_BYTES / (FWD_THREADS * 16);       // 2    | 3    | 4     | 4
    constexpr int Q_CPY_ITERS    = Q_SMEM_BYTES / (FWD_THREADS * 16);        // 4    | 6    | 8     | 8

    const int64_t m_local   = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hq      = static_cast<int64_t>(blockIdx.y);
    const uint32_t u_hq     = static_cast<uint32_t>(h_q_count);
    const uint32_t u_gqa    = (h_kv_count > 0 && h_kv_count < h_q_count) ? (u_hq / static_cast<uint32_t>(h_kv_count)) : 1u;
    const int64_t b_idx     = static_cast<int64_t>(blockIdx.y / u_hq);
    const int64_t h_q       = static_cast<int64_t>(blockIdx.y % u_hq);
    const int32_t gqa_ratio = static_cast<int32_t>(u_gqa);
    const int64_t b_hkv     = b_idx * h_kv_count + static_cast<int64_t>((blockIdx.y % u_hq) / u_gqa);

    const int tid      = threadIdx.x;     // 0..FWD_THREADS-1
    const int warp_id  = tid >> 5;        // 0..(FWD_THREADS/32)-1
    const int lane     = tid & 31;        // 0..31
    const int group_id = lane >> 2;       // 0..7
    const int tid4     = lane & 3;        // 0..3
    const int ld_r8    = lane & 7;
    const int ld_c1    = (lane >> 3) & 1;

    const int64_t row_idx   = b_hq * m_sb_win_count + m_local;
    const int64_t m_global  = static_cast<int64_t>(m_sb_start) + m_local;
    const int real_bricks   = min(static_cast<int>(fine_kv_bricks), (seq_len > 0) ? ((seq_len + BLOCK_N - 1) / BLOCK_N) : 0);
    const bool warp_valid_q = (m_global * BLOCK_M + warp_id * FWD_WARP_M < static_cast<int64_t>(seq_len));

    const int q_r00 = warp_id * FWD_WARP_M + group_id;
    const int8_t* q_sb_gmem = Q_int8 + (row_idx * BLOCK_M) * D;
    const float*  q_sc_ptr  = reinterpret_cast<const float*>(Q_scale) + row_idx * BLOCK_M;
    float q_sc[MT][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        q_sc[mt][0] = __ldg(&q_sc_ptr[q_r00 + mt * 16]);
        q_sc[mt][1] = __ldg(&q_sc_ptr[q_r00 + mt * 16 + 8]);
    }

    float m_max[MT][2];
    float l_part[MT][2];
    float o_acc[MT][DT_TILES][4];

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        m_max[mt][0]  = -1e30f;
        m_max[mt][1]  = -1e30f;
        l_part[mt][0] = 0.0f;
        l_part[mt][1] = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < DT_TILES; ++dt) {
            o_acc[mt][dt][0] = 0.0f;
            o_acc[mt][dt][1] = 0.0f;
            o_acc[mt][dt][2] = 0.0f;
            o_acc[mt][dt][3] = 0.0f;
        }
    }

    if (real_bricks > 0) {
        constexpr uint32_t STAGE_SC_BYTES = BLOCK_N * sizeof(float);
        constexpr uint32_t MBAR_Q_OFF     = STAGES * (STAGE_K_BYTES + STAGE_V_BYTES) + Q_SMEM_BYTES + STAGES * STAGE_SC_BYTES;
        constexpr int      NUM_FWD_WARPS  = FWD_THREADS / 32;

        uint8_t* k_smem_base        = dyn_smem;
        uint8_t* v_smem_base        = dyn_smem + STAGES * STAGE_K_BYTES;
        uint8_t* q_smem_base        = dyn_smem + STAGES * (STAGE_K_BYTES + STAGE_V_BYTES);
        float*   sc_smem_base       = reinterpret_cast<float*>(q_smem_base + Q_SMEM_BYTES);
        const uint32_t sq_base      = smem_u32_addr(q_smem_base);
        const int8_t*  k_head_gmem  = K_int8  + b_hkv * fine_kv_bricks * STAGE_K_BYTES;
        const uint8_t* v_head_gmem  = V_fp8_T + b_hkv * fine_kv_bricks * STAGE_V_BYTES;
        const float*   sc_head_gmem = K_scale + b_hkv * fine_kv_bricks * BLOCK_N;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (tid == 0) {
            uint32_t mq = smem_u32_addr(dyn_smem + MBAR_Q_OFF);
            mbarrier_init_cta(mq, 1u);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                mbarrier_init_cta(mq + 8u + static_cast<uint32_t>(s) * 8u, 1u);
                if constexpr (D == 256) {
                    reinterpret_cast<uint32_t*>(dyn_smem + MBAR_Q_OFF + 32u)[s] = 0u;
                } else {
                    mbarrier_init_cta(mq + static_cast<uint32_t>(1 + STAGES + s) * 8u, NUM_FWD_WARPS);
                }
            }
        }
        __syncthreads();

        auto issue_tma_stage = [&](int step_idx, int stage_slot) {
            const int64_t brk_id = static_cast<int64_t>(step_idx);
            tma_warp_issue_kv_brick<STAGE_K_BYTES, STAGE_V_BYTES, STAGE_SC_BYTES>(
                smem_u32_addr(dyn_smem + MBAR_Q_OFF + 8u + static_cast<uint32_t>(stage_slot) * 8u),
                smem_u32_addr(k_smem_base  + stage_slot * STAGE_K_BYTES), k_head_gmem  + brk_id * STAGE_K_BYTES,
                smem_u32_addr(v_smem_base  + stage_slot * STAGE_V_BYTES), v_head_gmem  + brk_id * STAGE_V_BYTES,
                smem_u32_addr(sc_smem_base + stage_slot * BLOCK_N),       sc_head_gmem + brk_id * BLOCK_N
            );
        };

        if (warp_id == 0) {
            tma_warp_issue_1buf_evict_first<Q_SMEM_BYTES>(smem_u32_addr(dyn_smem + MBAR_Q_OFF), sq_base, q_sb_gmem);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                if (s < real_bricks) {
                    issue_tma_stage(s, s);
                }
            }
        }
        mbarrier_wait_parity_cta(smem_u32_addr(dyn_smem + MBAR_Q_OFF), 0u);
#else
        #pragma unroll
        for (int c = 0; c < Q_CPY_ITERS; ++c) {
            int off16 = (c * FWD_THREADS + tid) * 16;
            cp_async_cg_16B(sq_base + off16, q_sb_gmem + off16);
        }

        auto issue_stage_loads = [&](int step_idx, int stage_slot) {
            const int64_t brk_id = static_cast<int64_t>(step_idx);
            const int8_t*  gk  = k_head_gmem  + brk_id * STAGE_K_BYTES;
            const uint8_t* gv  = v_head_gmem  + brk_id * STAGE_V_BYTES;
            const float*   gsc = sc_head_gmem + brk_id * BLOCK_N;
            uint32_t sk_base  = smem_u32_addr(k_smem_base  + stage_slot * STAGE_K_BYTES);
            uint32_t sv_base  = smem_u32_addr(v_smem_base  + stage_slot * STAGE_V_BYTES);
            uint32_t ssc_base = smem_u32_addr(sc_smem_base + stage_slot * BLOCK_N);

            #pragma unroll
            for (int c = 0; c < CPY_ITERS; ++c) {
                int off16 = (c * FWD_THREADS + tid) * 16;
                cp_async_cg_16B_evict_last(sk_base + off16, gk + off16);
                cp_async_cg_16B_evict_last(sv_base + off16, gv + off16);
            }
            if (tid < (BLOCK_N / 4)) {
                cp_async_cg_16B_evict_last(ssc_base + tid * 16, gsc + tid * 4);
            }
        };

        issue_stage_loads(0, 0);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
#endif

        const int q_base_r = warp_id * FWD_WARP_M + (lane & 15);

        for (int step = 0; step < real_bricks; ++step) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            const int cur_stage = step & (STAGES - 1);
            const uint32_t cur_phase = static_cast<uint32_t>((step >> STAGE_SHIFT) & 1);
            mbarrier_wait_parity_cta(
                smem_u32_addr(dyn_smem + MBAR_Q_OFF + 8u + static_cast<uint32_t>(cur_stage) * 8u),
                cur_phase
            );
            if (step == 0) {
                pingpong_stagger_fwd_entry<D>(warp_id, real_bricks);
            }
#else
            const int cur_stage = step & 1;
            const int prefetch_step = step + 1;
            if (prefetch_step < real_bricks) {
                issue_stage_loads(prefetch_step, prefetch_step & 1);
                cp_async_commit();
            }
#endif

            if (warp_valid_q) {
                const int valid_n = min(BLOCK_N, seq_len - step * BLOCK_N);
                const float* k_sc_brk   = sc_smem_base + cur_stage * BLOCK_N;
                const uint32_t sk_stage = smem_u32_addr(k_smem_base + cur_stage * STAGE_K_BYTES);
                const uint32_t sv_stage = smem_u32_addr(v_smem_base + cur_stage * STAGE_V_BYTES);

                QkFrag s_u[MT][8];

                #pragma unroll 1
                for (int ks = 0; ks < KS_STEPS; ++ks) {
                    int qc_log = ks * 2 + (lane >> 4);
                    uint32_t qf[MT][4];
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        int qr = q_base_r + mt * 16;
                        ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * D + swizzle_k_col16<D>(qr, qc_log) * 16);
                    }

                    int log_c16 = ks * 2 + ld_c1;
                    if (ks == 0) {
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            int kr = nt * 8 + ld_r8;
                            int phys_c16 = swizzle_k_col16<D>(kr, log_c16);
                            uint32_t kb_frag[2];
                            ldmatrix_x2_b16(kb_frag[0], kb_frag[1], sk_stage + kr * D + phys_c16 * 16);
                            #pragma unroll
                            for (int mt = 0; mt < MT; ++mt) {
                                if constexpr (QK_FP8) {
                                    qk_mma_fp8_1tile_zero(s_u[mt][nt].f, qf[mt], kb_frag);
                                } else {
                                    mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb_frag);
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            int kr = nt * 8 + ld_r8;
                            int phys_c16 = swizzle_k_col16<D>(kr, log_c16);
                            uint32_t kb_frag[2];
                            ldmatrix_x2_b16(kb_frag[0], kb_frag[1], sk_stage + kr * D + phys_c16 * 16);
                            #pragma unroll
                            for (int mt = 0; mt < MT; ++mt) {
                                if constexpr (QK_FP8) {
                                    qk_mma_fp8_1tile_accum(s_u[mt][nt].f, qf[mt], kb_frag);
                                } else {
                                    mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb_frag, s_u[mt][nt].i);
                                }
                            }
                        }
                    }
                }

                float brk_m[MT][2];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    brk_m[mt][0] = -1e30f;
                    brk_m[mt][1] = -1e30f;
                }

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col0 = nt * 8 + tid4 * 2;
                    float2 k01 = *reinterpret_cast<const float2*>(&k_sc_brk[col0]);
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const float r0 = QK_FP8 ? s_u[mt][nt].f[0] : static_cast<float>(s_u[mt][nt].i[0]);
                        const float r1 = QK_FP8 ? s_u[mt][nt].f[1] : static_cast<float>(s_u[mt][nt].i[1]);
                        const float r2 = QK_FP8 ? s_u[mt][nt].f[2] : static_cast<float>(s_u[mt][nt].i[2]);
                        const float r3 = QK_FP8 ? s_u[mt][nt].f[3] : static_cast<float>(s_u[mt][nt].i[3]);

                        float f0 = (r0 * k01.x) * q_sc[mt][0];
                        float f1 = (r1 * k01.y) * q_sc[mt][0];
                        float f2 = (r2 * k01.x) * q_sc[mt][1];
                        float f3 = (r3 * k01.y) * q_sc[mt][1];

                        if (valid_n < BLOCK_N) {
                            if (col0 >= valid_n)     { f0 = -1e30f; f2 = -1e30f; }
                            if (col0 + 1 >= valid_n) { f1 = -1e30f; f3 = -1e30f; }
                        }

                        brk_m[mt][0] = fmaxf(brk_m[mt][0], fmaxf(f0, f1));
                        brk_m[mt][1] = fmaxf(brk_m[mt][1], fmaxf(f2, f3));

                        s_u[mt][nt].f[0] = f0; s_u[mt][nt].f[1] = f1;
                        s_u[mt][nt].f[2] = f2; s_u[mt][nt].f[3] = f3;
                    }
                }

                // Exact zero-contribution brick skip: FP8 E4M3 flushes <= 2^-10 (`s - m_max <= -15.0`) to exact 0x00!
                bool thread_nz = false;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    thread_nz = thread_nz || (brk_m[mt][0] > m_max[mt][0] - 15.5f) || (brk_m[mt][1] > m_max[mt][1] - 15.5f);
                }
                const bool any_nonzero = __any_sync(0xffffffffu, thread_nz);

                if (any_nonzero) {
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        float cm0 = fmaxf(m_max[mt][0], brk_m[mt][0]);
                        float cm1 = fmaxf(m_max[mt][1], brk_m[mt][1]);
                        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 1));
                        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 2));
                        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 1));
                        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 2));

                        if (cm0 > m_max[mt][0]) {
                            float a0 = (m_max[mt][0] > -1e20f) ? fast_exp2f(m_max[mt][0] - cm0) : 0.0f;
                            m_max[mt][0] = cm0;
                            l_part[mt][0] *= a0;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) {
                                o_acc[mt][dt][0] *= a0;
                                o_acc[mt][dt][1] *= a0;
                            }
                        }
                        if (cm1 > m_max[mt][1]) {
                            float a1 = (m_max[mt][1] > -1e20f) ? fast_exp2f(m_max[mt][1] - cm1) : 0.0f;
                            m_max[mt][1] = cm1;
                            l_part[mt][1] *= a1;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) {
                                o_acc[mt][dt][2] *= a1;
                                o_acc[mt][dt][3] *= a1;
                            }
                        }
                    }

                    uint32_t p_fp8[MT][2][4];
                    if (valid_n == BLOCK_N) {
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            float lp0 = 0.0f;
                            float lp1 = 0.0f;
                            const float mb0 = m_max[mt][0] - 5.0f;
                            const float mb1 = m_max[mt][1] - 5.0f;
                            #pragma unroll
                            for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                                int b = ks_pv * 4;
                                float p00 = fast_exp2f(s_u[mt][b + 0].f[0] - mb0);
                                float p01 = fast_exp2f(s_u[mt][b + 0].f[1] - mb0);
                                float p10 = fast_exp2f(s_u[mt][b + 1].f[0] - mb0);
                                float p11 = fast_exp2f(s_u[mt][b + 1].f[1] - mb0);
                                p_fp8[mt][ks_pv][0] = pack_f32x4_to_e4m3x4_fast_sum(p00, p01, p10, p11, lp0);

                                float q02 = fast_exp2f(s_u[mt][b + 0].f[2] - mb1);
                                float q03 = fast_exp2f(s_u[mt][b + 0].f[3] - mb1);
                                float q12 = fast_exp2f(s_u[mt][b + 1].f[2] - mb1);
                                float q13 = fast_exp2f(s_u[mt][b + 1].f[3] - mb1);
                                p_fp8[mt][ks_pv][1] = pack_f32x4_to_e4m3x4_fast_sum(q02, q03, q12, q13, lp1);

                                float p20 = fast_exp2f(s_u[mt][b + 2].f[0] - mb0);
                                float p21 = fast_exp2f(s_u[mt][b + 2].f[1] - mb0);
                                float p30 = fast_exp2f(s_u[mt][b + 3].f[0] - mb0);
                                float p31 = fast_exp2f(s_u[mt][b + 3].f[1] - mb0);
                                p_fp8[mt][ks_pv][2] = pack_f32x4_to_e4m3x4_fast_sum(p20, p21, p30, p31, lp0);

                                float q22 = fast_exp2f(s_u[mt][b + 2].f[2] - mb1);
                                float q23 = fast_exp2f(s_u[mt][b + 2].f[3] - mb1);
                                float q32 = fast_exp2f(s_u[mt][b + 3].f[2] - mb1);
                                float q33 = fast_exp2f(s_u[mt][b + 3].f[3] - mb1);
                                p_fp8[mt][ks_pv][3] = pack_f32x4_to_e4m3x4_fast_sum(q22, q23, q32, q33, lp1);
                            }
                            l_part[mt][0] += lp0;
                            l_part[mt][1] += lp1;
                        }
                    } else {
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            float lp0 = 0.0f;
                            float lp1 = 0.0f;
                            const float mb0 = m_max[mt][0] - 5.0f;
                            const float mb1 = m_max[mt][1] - 5.0f;
                            #pragma unroll
                            for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                                int b = ks_pv * 4;
                                float sf;
                                sf = s_u[mt][b + 0].f[0]; float p00 = (sf > -1e20f) ? fast_exp2f(sf - mb0) : 0.0f;
                                sf = s_u[mt][b + 0].f[1]; float p01 = (sf > -1e20f) ? fast_exp2f(sf - mb0) : 0.0f;
                                sf = s_u[mt][b + 1].f[0]; float p10 = (sf > -1e20f) ? fast_exp2f(sf - mb0) : 0.0f;
                                sf = s_u[mt][b + 1].f[1]; float p11 = (sf > -1e20f) ? fast_exp2f(sf - mb0) : 0.0f;
                                p_fp8[mt][ks_pv][0] = pack_f32x4_to_e4m3x4_fast_sum(p00, p01, p10, p11, lp0);

                                sf = s_u[mt][b + 0].f[2]; float q02 = (sf > -1e20f) ? fast_exp2f(sf - mb1) : 0.0f;
                                sf = s_u[mt][b + 0].f[3]; float q03 = (sf > -1e20f) ? fast_exp2f(sf - mb1) : 0.0f;
                                sf = s_u[mt][b + 1].f[2]; float q12 = (sf > -1e20f) ? fast_exp2f(sf - mb1) : 0.0f;
                                sf = s_u[mt][b + 1].f[3]; float q13 = (sf > -1e20f) ? fast_exp2f(sf - mb1) : 0.0f;
                                p_fp8[mt][ks_pv][1] = pack_f32x4_to_e4m3x4_fast_sum(q02, q03, q12, q13, lp1);

                                sf = s_u[mt][b + 2].f[0]; float p20 = (sf > -1e20f) ? fast_exp2f(sf - mb0) : 0.0f;
                                sf = s_u[mt][b + 2].f[1]; float p21 = (sf > -1e20f) ? fast_exp2f(sf - mb0) : 0.0f;
                                sf = s_u[mt][b + 3].f[0]; float p30 = (sf > -1e20f) ? fast_exp2f(sf - mb0) : 0.0f;
                                sf = s_u[mt][b + 3].f[1]; float p31 = (sf > -1e20f) ? fast_exp2f(sf - mb0) : 0.0f;
                                p_fp8[mt][ks_pv][2] = pack_f32x4_to_e4m3x4_fast_sum(p20, p21, p30, p31, lp0);

                                sf = s_u[mt][b + 2].f[2]; float q22 = (sf > -1e20f) ? fast_exp2f(sf - mb1) : 0.0f;
                                sf = s_u[mt][b + 2].f[3]; float q23 = (sf > -1e20f) ? fast_exp2f(sf - mb1) : 0.0f;
                                sf = s_u[mt][b + 3].f[2]; float q32 = (sf > -1e20f) ? fast_exp2f(sf - mb1) : 0.0f;
                                sf = s_u[mt][b + 3].f[3]; float q33 = (sf > -1e20f) ? fast_exp2f(sf - mb1) : 0.0f;
                                p_fp8[mt][ks_pv][3] = pack_f32x4_to_e4m3x4_fast_sum(q22, q23, q32, q33, lp1);
                            }
                            l_part[mt][0] += lp0;
                            l_part[mt][1] += lp1;
                        }
                    }

#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                    pv_mma_all_dt_sm120a<MT, DT_TILES, (D == 256)>(o_acc, p_fp8, sv_stage, ld_r8, ld_c1);
#else
                    const uint32_t sf_unit_dense = 0x7f7f7f7fu;
                    #pragma unroll
                    for (int dg = 0; dg < DT_TILES / 4; ++dg) {
                        if constexpr (D == 256) {
                            asm volatile("" ::: "memory");
                        }
                        #pragma unroll
                        for (int di = 0; di < 4; ++di) {
                            const int dt = dg * 4 + di;
                            int vr = dt * 8 + ld_r8;
                            int phys_c0 = swizzle_64B_col16(vr, ld_c1);
                            int phys_c1 = swizzle_64B_col16(vr, 2 + ld_c1);
                            uint32_t vb0[2], vb1[2];
                            ldmatrix_x2_b16(vb0[0], vb0[1], sv_stage + vr * 64 + phys_c0 * 16);
                            ldmatrix_x2_b16(vb1[0], vb1[1], sv_stage + vr * 64 + phys_c1 * 16);
                            if constexpr (MT == 2) {
                                pv_mma_brick_2tile_accum(
                                    o_acc[0][dt], o_acc[1][dt],
                                    p_fp8[0][0], p_fp8[0][1],
                                    p_fp8[1][0], p_fp8[1][1],
                                    vb0, vb1, sf_unit_dense
                                );
                            } else {
                                pv_mma_brick_1tile_accum(
                                    o_acc[0][dt],
                                    p_fp8[0][0], p_fp8[0][1],
                                    vb0, vb1, sf_unit_dense
                                );
                            }
                        }
                    }
#endif
                }
            }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            __syncwarp();
            fence_proxy_async_smem();
            if constexpr (D == 256) {
                if (step + STAGES < real_bricks) {
                    uint32_t prev_w = 0u;
                    if (lane == 0) {
                        prev_w = smem_inc_acq_rel_cta<NUM_FWD_WARPS - 1>(
                            smem_u32_addr(dyn_smem + MBAR_Q_OFF + 32u + static_cast<uint32_t>(cur_stage) * 4u)
                        );
                    }
                    if (__shfl_sync(0xffffffffu, prev_w, 0) == static_cast<uint32_t>(NUM_FWD_WARPS - 1)) {
                        issue_tma_stage(step + STAGES, cur_stage);
                    }
                }
            } else {
                constexpr uint32_t EMPTY_OFF = MBAR_Q_OFF + static_cast<uint32_t>(1 + STAGES) * 8u;
                if (lane == 0) {
                    mbarrier_arrive_cta(smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(cur_stage) * 8u));
                }
                if (step + STAGES < real_bricks && warp_id == 0) {
                    mbarrier_wait_parity_cta(
                        smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(cur_stage) * 8u),
                        cur_phase
                    );
                    issue_tma_stage(step + STAGES, cur_stage);
                }
            }
#else
            cp_async_wait<0>();
            if (step + 1 < real_bricks) {
                __syncthreads();
            }
#endif
        }
    }

    // Epilogue for `mt = 0 .. MT - 1` (supports both data_t scatter and fused FP8 E4M3 activation quantization)
    const int64_t h_kv_local    = (h_q / gqa_ratio);
    const float*  vs_head       = v_scale + (b_idx * h_kv_stats_stride + h_kv_local) * D;
    const int32_t eff_hq_stride = (h_q_stride < 0) ? (-h_q_stride) : h_q_stride;
    const bool    per_elem_gate = (gate_logits_bsh != nullptr && h_q_stride < 0);
    const int64_t lse_seq_len   = static_cast<int64_t>(out_seq_len) + ((output_aux_nhd != nullptr) ? static_cast<int64_t>(aux_seq_len) : 0);
    if (out_scale_pri == nullptr) {
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float l0 = l_part[mt][0];
        float l1 = l_part[mt][1];
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

        float inv_d0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_d1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

        const int q_r0 = warp_id * FWD_WARP_M + mt * 16 + group_id;
        const int q_r1 = q_r0 + 8;
        const int32_t s0 = static_cast<int32_t>(m_global * BLOCK_M + q_r0);
        const int32_t s1 = static_cast<int32_t>(m_global * BLOCK_M + q_r1);

        const int32_t rel_s0 = s0 - out_seq_offset;
        const int32_t rel_s1 = s1 - out_seq_offset;
        const bool v0_pri = (s0 >= 0 && s0 < seq_len && rel_s0 >= 0 && rel_s0 < out_seq_len);
        const bool v1_pri = (s1 >= 0 && s1 < seq_len && rel_s1 >= 0 && rel_s1 < out_seq_len);
        const int32_t aux_s0 = rel_s0 - out_seq_len;
        const int32_t aux_s1 = rel_s1 - out_seq_len;
        const bool v0_aux = (!v0_pri && output_aux_nhd != nullptr && s0 >= 0 && s0 < seq_len && aux_s0 >= 0 && aux_s0 < aux_seq_len);
        const bool v1_aux = (!v1_pri && output_aux_nhd != nullptr && s1 >= 0 && s1 < seq_len && aux_s1 >= 0 && aux_s1 < aux_seq_len);

        const int64_t pri_tok_idx0 = (b_idx * out_seq_len + rel_s0) * eff_hq_stride + h_q;
        const int64_t pri_tok_idx1 = (b_idx * out_seq_len + rel_s1) * eff_hq_stride + h_q;
        const int64_t aux_tok_idx0 = (b_idx * aux_seq_len + aux_s0) * eff_hq_stride + h_q;
        const int64_t aux_tok_idx1 = (b_idx * aux_seq_len + aux_s1) * eff_hq_stride + h_q;

        if (gate_logits_bsh != nullptr && h_q_stride > 0) {
            if (v0_pri) {
                float g0 = to_f32<data_t>(__ldg(&gate_logits_bsh[pri_tok_idx0]));
                inv_d0 *= fast_2sigmoidf(g0);
            }
            if (v1_pri) {
                float g1 = to_f32<data_t>(__ldg(&gate_logits_bsh[pri_tok_idx1]));
                inv_d1 *= fast_2sigmoidf(g1);
            }
        }

        struct alignas(4) PairT { data_t a; data_t b; };

        if (out_scale_pri == nullptr) {
            constexpr int WARP_EPILOGUE_BYTES = 16 * ((D == 96) ? 128 : D) * 2;
            data_t* out_row0 = v0_pri
                ? (output_nhd + pri_tok_idx0 * D)
                : (v0_aux ? (output_aux_nhd + aux_tok_idx0 * D) : nullptr);
            data_t* out_row1 = v1_pri
                ? (output_nhd + pri_tok_idx1 * D)
                : (v1_aux ? (output_aux_nhd + aux_tok_idx1 * D) : nullptr);

            if (__any_sync(0xffffffffu, out_row0 != nullptr || out_row1 != nullptr)) {
                #pragma unroll
                for (int dt = 0; dt < DT_TILES; ++dt) {
                    int col = dt * 8 + tid4 * 2;
                    float vs0 = __ldg(&vs_head[col]);
                    float vs1 = __ldg(&vs_head[col + 1]);
                    float r0_0 = o_acc[mt][dt][0] * inv_d0 * vs0;
                    float r0_1 = o_acc[mt][dt][1] * inv_d0 * vs1;
                    float r1_0 = o_acc[mt][dt][2] * inv_d1 * vs0;
                    float r1_1 = o_acc[mt][dt][3] * inv_d1 * vs1;
                    if (per_elem_gate) {
                        if (v0_pri) {
                            const data_t* gr0 = gate_logits_bsh + pri_tok_idx0 * D + col;
                            uint32_t g_bits = __ldg(reinterpret_cast<const uint32_t*>(gr0));
                            const PairT* gp = reinterpret_cast<const PairT*>(&g_bits);
                            r0_0 *= fast_sigmoidf(to_f32<data_t>(gp->a));
                            r0_1 *= fast_sigmoidf(to_f32<data_t>(gp->b));
                        }
                        if (v1_pri) {
                            const data_t* gr1 = gate_logits_bsh + pri_tok_idx1 * D + col;
                            uint32_t g_bits = __ldg(reinterpret_cast<const uint32_t*>(gr1));
                            const PairT* gp = reinterpret_cast<const PairT*>(&g_bits);
                            r1_0 *= fast_sigmoidf(to_f32<data_t>(gp->a));
                            r1_1 *= fast_sigmoidf(to_f32<data_t>(gp->b));
                        }
                    }
                    o_acc[mt][dt][0] = r0_0;
                    o_acc[mt][dt][1] = r0_1;
                    o_acc[mt][dt][2] = r1_0;
                    o_acc[mt][dt][3] = r1_1;
                }
                epilogue_store_mma_warp_tile_streaming<data_t, D>(
                    dyn_smem + warp_id * WARP_EPILOGUE_BYTES,
                    o_acc[mt], out_row0, out_row1, lane
                );
            }
        } else {
            uint8_t* fp8_pri = reinterpret_cast<uint8_t*>(output_nhd);
            uint8_t* fp8_aux = reinterpret_cast<uint8_t*>(output_aux_nhd);
            uint8_t* fp8_row0 = v0_pri
                ? (fp8_pri + pri_tok_idx0 * D)
                : (v0_aux ? (fp8_aux + aux_tok_idx0 * D) : nullptr);
            uint8_t* fp8_row1 = v1_pri
                ? (fp8_pri + pri_tok_idx1 * D)
                : (v1_aux ? (fp8_aux + aux_tok_idx1 * D) : nullptr);

            float amax0 = 0.0f;
            float amax1 = 0.0f;
            #pragma unroll
            for (int dt = 0; dt < DT_TILES; ++dt) {
                int col = dt * 8 + tid4 * 2;
                float vs0 = __ldg(&vs_head[col]);
                float vs1 = __ldg(&vs_head[col + 1]);

                if (fp8_row0 != nullptr) {
                    float o0 = o_acc[mt][dt][0] * inv_d0 * vs0;
                    float o1 = o_acc[mt][dt][1] * inv_d0 * vs1;
                    if (per_elem_gate && v0_pri) {
                        const data_t* gr0 = gate_logits_bsh + pri_tok_idx0 * D + col;
                        uint32_t g_bits = __ldg(reinterpret_cast<const uint32_t*>(gr0));
                        const PairT* gp = reinterpret_cast<const PairT*>(&g_bits);
                        o0 *= fast_sigmoidf(to_f32<data_t>(gp->a));
                        o1 *= fast_sigmoidf(to_f32<data_t>(gp->b));
                    }
                    o_acc[mt][dt][0] = o0;
                    o_acc[mt][dt][1] = o1;
                    amax0 = fmaxf(amax0, fmaxf(fabsf(o0), fabsf(o1)));
                }
                if (fp8_row1 != nullptr) {
                    float o2 = o_acc[mt][dt][2] * inv_d1 * vs0;
                    float o3 = o_acc[mt][dt][3] * inv_d1 * vs1;
                    if (per_elem_gate && v1_pri) {
                        const data_t* gr1 = gate_logits_bsh + pri_tok_idx1 * D + col;
                        uint32_t g_bits = __ldg(reinterpret_cast<const uint32_t*>(gr1));
                        const PairT* gp = reinterpret_cast<const PairT*>(&g_bits);
                        o2 *= fast_sigmoidf(to_f32<data_t>(gp->a));
                        o3 *= fast_sigmoidf(to_f32<data_t>(gp->b));
                    }
                    o_acc[mt][dt][2] = o2;
                    o_acc[mt][dt][3] = o3;
                    amax1 = fmaxf(amax1, fmaxf(fabsf(o2), fabsf(o3)));
                }
            }

            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

            const float sc0     = fmaxf(amax0 * (1.0f / FP8_OUT_MAX_SCALE), 1e-12f);
            const float sc1     = fmaxf(amax1 * (1.0f / FP8_OUT_MAX_SCALE), 1e-12f);
            const float inv_sc0 = 1.0f / sc0;
            const float inv_sc1 = 1.0f / sc1;

            #pragma unroll
            for (int dt = 0; dt < DT_TILES; ++dt) {
                int col = dt * 8 + tid4 * 2;
                if (fp8_row0 != nullptr) {
                    float2 f01 = make_float2(o_acc[mt][dt][0] * inv_sc0, o_acc[mt][dt][1] * inv_sc0);
                    uint16_t pk0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f01, __NV_SATFINITE, __NV_E4M3));
                    *reinterpret_cast<uint16_t*>(fp8_row0 + col) = pk0;
                }
                if (fp8_row1 != nullptr) {
                    float2 f23 = make_float2(o_acc[mt][dt][2] * inv_sc1, o_acc[mt][dt][3] * inv_sc1);
                    uint16_t pk1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f23, __NV_SATFINITE, __NV_E4M3));
                    *reinterpret_cast<uint16_t*>(fp8_row1 + col) = pk1;
                }
            }

            if (tid4 == 0) {
                if (v0_pri) {
                    out_scale_pri[pri_tok_idx0] = sc0;
                } else if (v0_aux && out_scale_aux != nullptr) {
                    out_scale_aux[aux_tok_idx0] = sc0;
                }
                if (v1_pri) {
                    out_scale_pri[pri_tok_idx1] = sc1;
                } else if (v1_aux && out_scale_aux != nullptr) {
                    out_scale_aux[aux_tok_idx1] = sc1;
                }
            }
        }

        if (lse_bhs != nullptr && tid4 == 0) {
            float* lse_head = lse_bhs + (b_idx * eff_hq_stride + h_q) * lse_seq_len;
            if (v0_pri || v0_aux) {
                float base0 = lse_head[rel_s0];
                lse_head[rel_s0] = (l0 > 0.0f)
                    ? (base0 + (m_max[mt][0] + fast_log2f(l0 * INV_FP8_PV_P_SCALE)) * LN2_F32)
                    : __int_as_float(0xff800000u);
            }
            if (v1_pri || v1_aux) {
                float base1 = lse_head[rel_s1];
                lse_head[rel_s1] = (l1 > 0.0f)
                    ? (base1 + (m_max[mt][1] + fast_log2f(l1 * INV_FP8_PV_P_SCALE)) * LN2_F32)
                    : __int_as_float(0xff800000u);
            }
        }
    }
}

} // namespace ray_attn
