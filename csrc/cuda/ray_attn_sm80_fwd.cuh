#pragma once

#include "ray_attn_common.cuh"

namespace ray_attn {

// ============================================================================
// Ampere / Ada-Fallback (`SM80+` / `A100` / `RTX 3090`) Forward Brick-MMA Kernels
//   (`quant_mode == RAY_QUANT_INT8_B16 = 4`)
//
//   When `FP8 E4M3` Tensor Cores (`SM89+`) are unavailable (`80 <= cc < 89`):
//     1. `Q @ K^T` executes at full `2x` INT8 Tensor-Core rate via orthonormal
//        `WHT_D` + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`smooth_k` +
//        per-token FP32 `Q_scale * K_scale` dequantization).
//     2. `P @ V` executes in lossless native `BF16` / `FP16` (`data_t`) via
//        `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32` into
//        FP32 accumulators with zero-permutation operand mapping (`s_u -> p_ks`),
//        exact post-rounding Partition-of-Unity (`pack_f32x2_to_t2_qsum`), and
//        unscaled `V_b16_T` (`[D, 64]` `SWIZZLE_128B`).
//     3. Dynamic SMEM stays `<= 90.0 KB` across all `D in {64, 96, 128, 256}` so
//        both `A100` (`164 KB`) and `SM86` (`RTX 3090`, `100 KB`) launch cleanly.
// ============================================================================

template <int D>
__host__ __device__ constexpr int sm80_fwd_threads() {
    return (D >= 128) ? 256 : 128;
}

template <int D>
__host__ __device__ constexpr int sm80_fwd_min_ctas() {
    return (D >= 128) ? 1 : 2;
}

template <int D>
__host__ __device__ constexpr int sm80_fwd_mt_tiles() {
    return (D >= 128) ? 1 : 2;
}

template <int D>
__host__ __device__ constexpr int sm80_fwd_warp_m() {
    return (D >= 128) ? 16 : 32;
}

template <int D>
__host__ __device__ constexpr int sm80_fwd_stages() {
    return (D == 256) ? 1 : 2;
}

union Sm80QkFrag {
    int32_t i[4];
    float   f[4];
};

template <typename data_t, int MT, int DT_TILES>
__device__ __forceinline__ void sm80_pv_softmax_accum_brick(
    float o_acc[MT][DT_TILES][4],
    float l_part[MT][2],
    const float m_max[MT][2],
    const Sm80QkFrag s_u[MT][8],
    uint32_t sv_addr,
    bool all_unmasked,
    int lane,
    int ld_r8,
    int ld_c1)
{
    const int hi_mat = (lane >> 4) * 8;
    #pragma unroll 1
    for (int ks_pv = 0; ks_pv < 4; ++ks_pv) {
        const bool lo_half = (ks_pv < 2);
        const bool is_k0   = (ks_pv == 0);
        const bool is_k2   = (ks_pv == 2);
        uint32_t p_ks[MT][4];

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #define SM80_SEL_SU(off_nt, elem) \
                (lo_half ? (is_k0 ? s_u[mt][0 + (off_nt)].f[elem] : s_u[mt][2 + (off_nt)].f[elem]) \
                         : (is_k2 ? s_u[mt][4 + (off_nt)].f[elem] : s_u[mt][6 + (off_nt)].f[elem]))
            const float s00 = SM80_SEL_SU(0, 0);
            const float s01 = SM80_SEL_SU(0, 1);
            const float s02 = SM80_SEL_SU(0, 2);
            const float s03 = SM80_SEL_SU(0, 3);
            const float s10 = SM80_SEL_SU(1, 0);
            const float s11 = SM80_SEL_SU(1, 1);
            const float s12 = SM80_SEL_SU(1, 2);
            const float s13 = SM80_SEL_SU(1, 3);
            #undef SM80_SEL_SU

            float lp0 = 0.0f;
            float lp1 = 0.0f;
            const float mb0 = m_max[mt][0];
            const float mb1 = m_max[mt][1];
            const float mf0 = mb0 - 24.5f;
            const float mf1 = mb1 - 24.5f;

            float p00 = (all_unmasked || s00 > mf0) ? fast_exp2f(s00 - mb0) : 0.0f;
            float p01 = (all_unmasked || s01 > mf0) ? fast_exp2f(s01 - mb0) : 0.0f;
            p_ks[mt][0] = pack_f32x2_to_t2_qsum<data_t>(p00, p01, lp0);

            float p02 = (all_unmasked || s02 > mf1) ? fast_exp2f(s02 - mb1) : 0.0f;
            float p03 = (all_unmasked || s03 > mf1) ? fast_exp2f(s03 - mb1) : 0.0f;
            p_ks[mt][1] = pack_f32x2_to_t2_qsum<data_t>(p02, p03, lp1);

            float p10 = (all_unmasked || s10 > mf0) ? fast_exp2f(s10 - mb0) : 0.0f;
            float p11 = (all_unmasked || s11 > mf0) ? fast_exp2f(s11 - mb0) : 0.0f;
            p_ks[mt][2] = pack_f32x2_to_t2_qsum<data_t>(p10, p11, lp0);

            float p12 = (all_unmasked || s12 > mf1) ? fast_exp2f(s12 - mb1) : 0.0f;
            float p13 = (all_unmasked || s13 > mf1) ? fast_exp2f(s13 - mb1) : 0.0f;
            p_ks[mt][3] = pack_f32x2_to_t2_qsum<data_t>(p12, p13, lp1);

            l_part[mt][0] += lp0;
            l_part[mt][1] += lp1;
        }

        const int log_c8 = ks_pv * 2 + ld_c1;
        #pragma unroll
        for (int dtp = 0; dtp < DT_TILES / 2; ++dtp) {
            const int dt0 = 2 * dtp;
            const int dt1 = 2 * dtp + 1;
            const int vr_x4 = dt0 * 8 + hi_mat + ld_r8;
            const int phys_c8 = swizzle_128B_col16(vr_x4, log_c8);
            uint32_t vb0[2], vb1[2];
            ldmatrix_x4_b16(
                vb0[0], vb0[1], vb1[0], vb1[1],
                sv_addr + static_cast<uint32_t>((vr_x4 * BLOCK_N + phys_c8 * 8) * 2)
            );
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_m16n8k16_t_f32<data_t>(o_acc[mt][dt0], p_ks[mt], vb0, o_acc[mt][dt0]);
                mma_m16n8k16_t_f32<data_t>(o_acc[mt][dt1], p_ks[mt], vb1, o_acc[mt][dt1]);
            }
        }
    }
}

template <typename data_t, int D, bool USE_MULTIPOLE>
__global__ __launch_bounds__(sm80_fwd_threads<D>(), sm80_fwd_min_ctas<D>()) void ray_attn_sparse_sm80_fwd_kernel(
    const int8_t* __restrict__ Q_int8,            // [B * H_q, m_sb_win_count, 128, D]
    const float2* __restrict__ Q_scale,           // float [B * H_q, m_sb_win_count, 128]
    const int8_t* __restrict__ K_int8,            // [B * H_kv, fine_kv_bricks, 64, D]
    const float* __restrict__ K_scale,            // [B * H_kv, fine_kv_bricks, 64]
    const uint8_t* __restrict__ V_b16_T_raw,      // [B * H_kv, fine_kv_bricks, D, 64] of data_t (SWIZZLE_128B)
    const float* __restrict__ v_scale,            // [B, H_kv_stats_stride, D] (for V_mp_f16 unscaling)
    const int8_t* __restrict__ K_mp_int8,         // [B * H_kv, mp_stride_bricks * 4, D]
    const uint8_t* __restrict__ V_mp_f16_raw,     // [B * H_kv, mp_stride_bricks * 4, D] of __half
    const float4* __restrict__ mp_meta,           // [B * H_kv, mp_stride_bricks * 4]
    const int32_t* __restrict__ brick_to_seq,     // [num_kv_bricks * 64]
    const int32_t* __restrict__ fine_brick_valid, // [fine_kv_bricks]
    const int32_t* __restrict__ active_indices,   // [B * H_q, m_sb_win_count, active_stride]
    const int32_t* __restrict__ skipped_indices,  // [B * H_q, m_sb_win_count, skipped_stride]
    const int4* __restrict__ brick_counts,        // [B * H_q, m_sb_win_count]
    const data_t* __restrict__ gate_logits_bsh,   // optional [B, out_seq_len, H_q_stride]
    data_t* __restrict__ output_nhd,              // [B, out_seq_len, H_q_stride, D] (or uint8_t FP8 E4M3)
    data_t* __restrict__ output_aux_nhd,          // optional MMDiT txt stream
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
                  "Ray Attention SM80 SparseMMA supports D in {64, 96, 128, 256}");
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int FWD_THREADS    = sm80_fwd_threads<D>();
    constexpr int FWD_WARP_M     = sm80_fwd_warp_m<D>();
    constexpr int MT             = sm80_fwd_mt_tiles<D>();
    constexpr int STAGES         = sm80_fwd_stages<D>();
    constexpr int STAGE_K_BYTES  = BLOCK_N * D;
    constexpr int STAGE_V_BYTES  = D * BLOCK_N * 2;
    constexpr int Q_SMEM_BYTES   = BLOCK_M * D;
    constexpr int KS_STEPS       = D / 32;
    constexpr int DT_TILES       = D / 8;
    constexpr int K_ROW_CHUNKS16 = D / 16;
    constexpr int K_CPY_ITERS    = STAGE_K_BYTES / (FWD_THREADS * 16);
    constexpr int V_CPY_ITERS    = STAGE_V_BYTES / (FWD_THREADS * 16);
    constexpr int Q_CPY_ITERS    = Q_SMEM_BYTES  / (FWD_THREADS * 16);

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int group_id = lane >> 2;
    const int tid4     = lane & 3;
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

    if (num_active > 0 || num_skipped > 0) {
        const int8_t* q_sb_gmem = Q_int8 + (row_idx * BLOCK_M) * D;
        #pragma unroll
        for (int c = 0; c < Q_CPY_ITERS; ++c) {
            int off16 = (c * FWD_THREADS + tid) * 16;
            cp_async_cg_16B(sq_base + off16, q_sb_gmem + off16);
        }
    }

    // ========================================================================
    // STAGE A: Unified 2-Tier Multipole Prologue (WHT-INT8 QK + BF16/FP16 PV)
    // ========================================================================
    if constexpr (USE_MULTIPOLE) {
        if (num_skipped > 0) {
            constexpr int N_V_STRIPS      = D / 32;
            constexpr int STRIP_RAW_BYTES = BLOCK_N * 40 * 2; // [64, 40] __half = 5,120 B
            constexpr int STRIP_CPY_ITERS = (BLOCK_N * 4) / FWD_THREADS; // 2 (128 thr) | 1 (256 thr)
            constexpr int STRIP_TR_ITERS  = (32 * 8) / FWD_THREADS;      // 2 (128 thr) | 1 (256 thr)
            constexpr int MP_SCRATCH_OFF  = (STAGES == 1)
                ? (STAGE_K_BYTES + STAGE_V_BYTES + Q_SMEM_BYTES)
                : (STAGE_K_BYTES + STAGE_V_BYTES);

            uint8_t* mp_k_smem  = dyn_smem;
            data_t*  mp_v_smem  = reinterpret_cast<data_t*>(dyn_smem + STAGE_K_BYTES);
            __half*  mp_v_strip = reinterpret_cast<__half*>(dyn_smem + MP_SCRATCH_OFF);
            float4*  smem_meta  = reinterpret_cast<float4*>(dyn_smem + MP_SCRATCH_OFF + STRIP_RAW_BYTES);

            int64_t row_idx_a         = static_cast<int64_t>(blockIdx.y) * m_sb_win_count + static_cast<int64_t>(blockIdx.x);
            asm volatile("" : "+l"(row_idx_a));
            const uint32_t u_hq_a     = static_cast<uint32_t>(h_q_count);
            const uint32_t u_gqa_a    = (h_kv_count > 0 && h_kv_count < h_q_count)
                                      ? (u_hq_a / static_cast<uint32_t>(h_kv_count)) : 1u;
            const int64_t  b_idx_a    = static_cast<int64_t>(blockIdx.y / u_hq_a);
            const int64_t  h_kv_loc_a = static_cast<int64_t>((blockIdx.y % u_hq_a) / u_gqa_a);
            const int64_t  b_hkv_a    = b_idx_a * h_kv_count + h_kv_loc_a;
            const int64_t  total_poles = static_cast<int64_t>(mp_stride_bricks) * 4;
            int64_t        head_pole_base = b_hkv_a * total_poles;
            int64_t        vs_off_a       = (b_idx_a * h_kv_stats_stride + h_kv_loc_a) * D;
            asm volatile("" : "+l"(head_pole_base), "+l"(vs_off_a));
            const int32_t* skp_list   = skipped_indices + row_idx_a * skipped_stride;

            const uint32_t sk0      = smem_u32_addr(mp_k_smem);
            const uint32_t sv0      = smem_u32_addr(mp_v_smem);
            const uint32_t sv_strip = smem_u32_addr(mp_v_strip);

            #pragma unroll 1
            for (int skp_base = 0; skp_base < num_skipped; skp_base += 16) {
                const int chunk_bricks = min(16, num_skipped - skp_base);
                const int chunk_poles  = chunk_bricks * 4;

                if (tid < BLOCK_N) {
                    if (tid < chunk_poles) {
                        int32_t brk_id = __ldg(&skp_list[skp_base + (tid >> 2)]);
                        int64_t pole_g = head_pole_base + static_cast<int64_t>(brk_id) * 4 + (tid & 3);
                        smem_meta[tid] = load_float4_evict_last(&mp_meta[pole_g]);
                    } else {
                        smem_meta[tid] = make_float4(0.0f, -1e30f, 0.0f, 0.0f);
                    }
                }

                #pragma unroll 1
                for (int c = 0; c < K_CPY_ITERS; ++c) {
                    int idx      = c * FWD_THREADS + tid;
                    int pole_col = idx / K_ROW_CHUNKS16;
                    int kc_log   = idx % K_ROW_CHUNKS16;
                    int kc_phys  = swizzle_k_col16<D>(pole_col, kc_log);
                    if (pole_col < chunk_poles) {
                        int32_t brk_id  = __ldg(&skp_list[skp_base + (pole_col >> 2)]);
                        int64_t pole_g  = head_pole_base + static_cast<int64_t>(brk_id) * 4 + (pole_col & 3);
                        cp_async_cg_16B_evict_last(sk0 + pole_col * D + kc_phys * 16, K_mp_int8 + pole_g * D + kc_log * 16);
                    } else {
                        *reinterpret_cast<uint4*>(mp_k_smem + pole_col * D + kc_phys * 16) = make_uint4(0, 0, 0, 0);
                    }
                }

                #pragma unroll 1
                for (int s_strip = 0; s_strip < N_V_STRIPS; ++s_strip) {
                    const int d_strip_base = s_strip * 32;
                    #pragma unroll 1
                    for (int c = 0; c < STRIP_CPY_ITERS; ++c) {
                        int idx      = c * FWD_THREADS + tid;
                        int pole_col = idx >> 2;
                        int c8_in_32 = idx & 3;
                        if (pole_col < chunk_poles) {
                            int32_t brk_id  = __ldg(&skp_list[skp_base + (pole_col >> 2)]);
                            int64_t pole_g  = head_pole_base + static_cast<int64_t>(brk_id) * 4 + (pole_col & 3);
                            const __half* v_mp_gmem = reinterpret_cast<const __half*>(V_mp_f16_raw);
                            cp_async_cg_16B_evict_last(
                                sv_strip + static_cast<uint32_t>((pole_col * 40 + c8_in_32 * 8) * 2),
                                v_mp_gmem + pole_g * D + d_strip_base + c8_in_32 * 8
                            );
                        } else {
                            *reinterpret_cast<uint4*>(mp_v_strip + pole_col * 40 + c8_in_32 * 8) = make_uint4(0, 0, 0, 0);
                        }
                    }
                    cp_async_commit();
                    cp_async_wait<0>();
                    __syncthreads();

                    #pragma unroll 1
                    for (int it = 0; it < STRIP_TR_ITERS; ++it) {
                        int idx    = it * FWD_THREADS + tid;
                        int d_loc  = idx >> 3;
                        int vc_log = idx & 7;
                        int d_glob = d_strip_base + d_loc;
                        int r_base = vc_log * 8;
                        float vs_d = __ldg(&v_scale[vs_off_a + d_glob]);
                        Pack8<data_t> out_p;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float vf = __half2float(mp_v_strip[(r_base + i) * 40 + d_loc]) * vs_d;
                            out_p.v[i] = from_f32<data_t>(vf);
                        }
                        int vc_phys = swizzle_128B_col16(d_glob, vc_log);
                        reinterpret_cast<Pack8<data_t>*>(mp_v_smem + d_glob * BLOCK_N)[vc_phys] = out_p;
                    }
                    __syncthreads();
                }

                Sm80QkFrag s_u[MT][8];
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
                                    mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb_frag);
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
                                    mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb_frag, s_u[mt][nt].i);
                                }
                            }
                        }
                    }
                }

                float brk_m[MT][2];
                {
                    const int q_r00 = warp_id * FWD_WARP_M + group_id;
                    const float* q_sc_ptr = reinterpret_cast<const float*>(Q_scale) + row_idx_a * BLOCK_M;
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
                            const float r0 = static_cast<float>(s_u[mt][nt].i[0]);
                            const float r1 = static_cast<float>(s_u[mt][nt].i[1]);
                            const float r2 = static_cast<float>(s_u[mt][nt].i[2]);
                            const float r3 = static_cast<float>(s_u[mt][nt].i[3]);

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
                    thread_nz = thread_nz || (brk_m[mt][0] > m_max[mt][0] - 24.5f) || (brk_m[mt][1] > m_max[mt][1] - 24.5f);
                }
                if (__any_sync(0xffffffffu, thread_nz)) {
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
                            m_max[mt][0]  = cm0;
                            l_part[mt][0] *= a0;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) {
                                o_acc[mt][dt][0] *= a0;
                                o_acc[mt][dt][1] *= a0;
                            }
                        }
                        if (cm1 > m_max[mt][1]) {
                            float a1 = (m_max[mt][1] > -1e20f) ? fast_exp2f(m_max[mt][1] - cm1) : 0.0f;
                            m_max[mt][1]  = cm1;
                            l_part[mt][1] *= a1;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) {
                                o_acc[mt][dt][2] *= a1;
                                o_acc[mt][dt][3] *= a1;
                            }
                        }
                    }

                    sm80_pv_softmax_accum_brick<data_t, MT, DT_TILES>(
                        o_acc, l_part, m_max, s_u, sv0, /*all_unmasked=*/false, lane, ld_r8, ld_c1
                    );
                }
                __syncthreads();
            }
        }
    }

    // ========================================================================
    // STAGE B: `cp.async` Pipelined Active Fine Bricks (`WHT-INT8 QK` + `BF16/FP16 PV`)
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
        int64_t head_brk_base       = b_hkv_b * fine_kv_bricks;
        asm volatile("" : "+l"(head_brk_base));
        const int32_t* act_list     = active_indices + row_idx_b * active_stride;

        auto issue_stage_loads = [&](int step_idx, int stage_slot) {
            const int64_t brk_g = head_brk_base + static_cast<int64_t>(__ldg(&act_list[step_idx]) & CAUSAL_BRK_ID_MASK);
            const int8_t*  gk  = K_int8      + brk_g * STAGE_K_BYTES;
            const uint8_t* gv  = V_b16_T_raw + brk_g * STAGE_V_BYTES;
            const float*   gsc = K_scale     + brk_g * BLOCK_N;
            uint32_t sk_base  = smem_u32_addr(k_smem_base  + stage_slot * STAGE_K_BYTES);
            uint32_t sv_base  = smem_u32_addr(v_smem_base  + stage_slot * STAGE_V_BYTES);
            uint32_t ssc_base = smem_u32_addr(sc_smem_base + stage_slot * BLOCK_N);

            #pragma unroll 1
            for (int c = 0; c < K_CPY_ITERS; ++c) {
                int off16 = (c * FWD_THREADS + tid) * 16;
                cp_async_cg_16B_evict_last(sk_base + off16, gk + off16);
            }
            #pragma unroll 1
            for (int c = 0; c < V_CPY_ITERS; ++c) {
                int off16 = (c * FWD_THREADS + tid) * 16;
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

        #pragma unroll 1
        for (int step = 0; step < num_active; ++step) {
            int cur_stage = 0;
            if constexpr (STAGES == 2) {
                cur_stage = step & 1;
                const int prefetch_step = step + 1;
                if (prefetch_step < num_active) {
                    issue_stage_loads(prefetch_step, prefetch_step & 1);
                    cp_async_commit();
                }
            } else {
                if (step > 0) {
                    __syncthreads();
                    issue_stage_loads(step, 0);
                    cp_async_commit();
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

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

            Sm80QkFrag s_u[MT][8];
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
                                mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb_frag);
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
                                mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb_frag, s_u[mt][nt].i);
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
                        float f0 = (static_cast<float>(s_u[mt][nt].i[0]) * k01.x) * q_sc[mt][0];
                        float f1 = (static_cast<float>(s_u[mt][nt].i[1]) * k01.y) * q_sc[mt][0];
                        float f2 = (static_cast<float>(s_u[mt][nt].i[2]) * k01.x) * q_sc[mt][1];
                        float f3 = (static_cast<float>(s_u[mt][nt].i[3]) * k01.y) * q_sc[mt][1];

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
                thread_nz = thread_nz || (brk_m[mt][0] > m_max[mt][0] - 24.5f) || (brk_m[mt][1] > m_max[mt][1] - 24.5f);
            }
            if (__any_sync(0xffffffffu, thread_nz)) {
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
                        m_max[mt][0]  = cm0;
                        l_part[mt][0] *= a0;
                        #pragma unroll
                        for (int dt = 0; dt < DT_TILES; ++dt) {
                            o_acc[mt][dt][0] *= a0;
                            o_acc[mt][dt][1] *= a0;
                        }
                    }
                    if (cm1 > m_max[mt][1]) {
                        float a1 = (m_max[mt][1] > -1e20f) ? fast_exp2f(m_max[mt][1] - cm1) : 0.0f;
                        m_max[mt][1]  = cm1;
                        l_part[mt][1] *= a1;
                        #pragma unroll
                        for (int dt = 0; dt < DT_TILES; ++dt) {
                            o_acc[mt][dt][2] *= a1;
                            o_acc[mt][dt][3] *= a1;
                        }
                    }
                }

                const bool all_unmasked = __all_sync(0xffffffffu, valid_mask64 == 0xFFFFFFFFFFFFFFFFull);
                sm80_pv_softmax_accum_brick<data_t, MT, DT_TILES>(
                    o_acc, l_part, m_max, s_u, sv_stage, all_unmasked, lane, ld_r8, ld_c1
                );
            }

            if constexpr (STAGES == 2) {
                cp_async_wait<0>();
                if (step + 1 < num_active) {
                    __syncthreads();
                }
            }
        }
    }

    // ========================================================================
    // STAGE C: Epilogue — Partition-of-Unity Normalization, Gate, FP8, & Scatter
    //   Note: `V_b16_T` is stored in unscaled `data_t`, so `o_acc` is already in
    //   output units (`vs_head = 1.0`) and `LSE` has no `FP8_PV_P_SCALE` offset!
    // ========================================================================
    const int64_t  m_global      = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
    const uint32_t u_hq_c        = static_cast<uint32_t>(h_q_count);
    const int64_t  b_idx         = static_cast<int64_t>(blockIdx.y / u_hq_c);
    const int64_t  h_q           = static_cast<int64_t>(blockIdx.y % u_hq_c);
    const int32_t* sb_q_lut      = (brick_to_seq != nullptr) ? (brick_to_seq + m_global * BLOCK_M) : nullptr;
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
                    float r0_0 = o_acc[mt][dt][0] * inv_d0;
                    float r0_1 = o_acc[mt][dt][1] * inv_d0;
                    float r1_0 = o_acc[mt][dt][2] * inv_d1;
                    float r1_1 = o_acc[mt][dt][3] * inv_d1;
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
                if (fp8_row0 != nullptr) {
                    float o0 = o_acc[mt][dt][0] * inv_d0;
                    float o1 = o_acc[mt][dt][1] * inv_d0;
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
                    float o2 = o_acc[mt][dt][2] * inv_d1;
                    float o3 = o_acc[mt][dt][3] * inv_d1;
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
                    ? (base0 + (m_max[mt][0] + fast_log2f(l0)) * LN2_F32)
                    : __int_as_float(0xff800000u);
            }
            if (v1_pri || v1_aux) {
                float base1 = lse_head[rel_s1];
                lse_head[rel_s1] = (l1 > 0.0f)
                    ? (base1 + (m_max[mt][1] + fast_log2f(l1)) * LN2_F32)
                    : __int_as_float(0xff800000u);
            }
        }
    }
}

// ============================================================================
// Unmasked Full-Sequence Dense SM80 Forward Kernel (`WHT-INT8 QK` + `BF16/FP16 PV`)
// ============================================================================

template <typename data_t, int D>
__global__ __launch_bounds__(sm80_fwd_threads<D>(), sm80_fwd_min_ctas<D>()) void ray_attn_dense_sm80_fwd_kernel(
    const int8_t* __restrict__ Q_int8,
    const float2* __restrict__ Q_scale,
    const int8_t* __restrict__ K_int8,
    const float* __restrict__ K_scale,
    const uint8_t* __restrict__ V_b16_T_raw,
    const data_t* __restrict__ gate_logits_bsh,
    data_t* __restrict__ output_nhd,
    data_t* __restrict__ output_aux_nhd,
    float* __restrict__ lse_bhs,
    int32_t seq_len,
    int32_t out_seq_offset,
    int32_t out_seq_len,
    int32_t aux_seq_len,
    int32_t h_q_count,
    int32_t h_q_stride,
    int32_t h_kv_count,
    int32_t m_sb_start,
    int32_t m_sb_win_count,
    int32_t fine_kv_bricks,
    float* __restrict__ out_scale_pri = nullptr,
    float* __restrict__ out_scale_aux = nullptr)
{
    static_assert(D == 64 || D == 96 || D == 128 || D == 256,
                  "Ray Attention SM80 DenseMMA supports D in {64, 96, 128, 256}");
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int FWD_THREADS   = sm80_fwd_threads<D>();
    constexpr int FWD_WARP_M    = sm80_fwd_warp_m<D>();
    constexpr int MT            = sm80_fwd_mt_tiles<D>();
    constexpr int STAGES        = sm80_fwd_stages<D>();
    constexpr int STAGE_K_BYTES = BLOCK_N * D;
    constexpr int STAGE_V_BYTES = D * BLOCK_N * 2;
    constexpr int Q_SMEM_BYTES  = BLOCK_M * D;
    constexpr int KS_STEPS      = D / 32;
    constexpr int DT_TILES      = D / 8;
    constexpr int K_CPY_ITERS   = STAGE_K_BYTES / (FWD_THREADS * 16);
    constexpr int V_CPY_ITERS   = STAGE_V_BYTES / (FWD_THREADS * 16);
    constexpr int Q_CPY_ITERS   = Q_SMEM_BYTES  / (FWD_THREADS * 16);

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int group_id = lane >> 2;
    const int tid4     = lane & 3;
    const int ld_r8    = lane & 7;
    const int ld_c1    = (lane >> 3) & 1;

    int64_t row_idx         = static_cast<int64_t>(blockIdx.y) * m_sb_win_count + static_cast<int64_t>(blockIdx.x);
    asm volatile("" : "+l"(row_idx));
    const int real_bricks   = min(static_cast<int>(fine_kv_bricks), (seq_len > 0) ? ((seq_len + BLOCK_N - 1) / BLOCK_N) : 0);
    const bool warp_valid_q = ((static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x)) * BLOCK_M + warp_id * FWD_WARP_M < static_cast<int64_t>(seq_len));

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
        const uint32_t u_hq         = static_cast<uint32_t>(h_q_count);
        const uint32_t u_gqa        = (h_kv_count > 0 && h_kv_count < h_q_count) ? (u_hq / static_cast<uint32_t>(h_kv_count)) : 1u;
        const int64_t  b_hkv        = static_cast<int64_t>(blockIdx.y / u_hq) * h_kv_count + static_cast<int64_t>((blockIdx.y % u_hq) / u_gqa);
        uint8_t* k_smem_base        = dyn_smem;
        uint8_t* v_smem_base        = dyn_smem + STAGES * STAGE_K_BYTES;
        uint8_t* q_smem_base        = dyn_smem + STAGES * (STAGE_K_BYTES + STAGE_V_BYTES);
        float*   sc_smem_base       = reinterpret_cast<float*>(q_smem_base + Q_SMEM_BYTES);
        const uint32_t sq_base      = smem_u32_addr(q_smem_base);
        const int8_t*  q_sb_gmem    = Q_int8      + (row_idx * BLOCK_M) * D;
        const int8_t*  k_head_gmem  = K_int8      + b_hkv * fine_kv_bricks * STAGE_K_BYTES;
        const uint8_t* v_head_gmem  = V_b16_T_raw + b_hkv * fine_kv_bricks * STAGE_V_BYTES;
        const float*   sc_head_gmem = K_scale     + b_hkv * fine_kv_bricks * BLOCK_N;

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
            for (int c = 0; c < K_CPY_ITERS; ++c) {
                int off16 = (c * FWD_THREADS + tid) * 16;
                cp_async_cg_16B_evict_last(sk_base + off16, gk + off16);
            }
            #pragma unroll
            for (int c = 0; c < V_CPY_ITERS; ++c) {
                int off16 = (c * FWD_THREADS + tid) * 16;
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

        const int q_base_r = warp_id * FWD_WARP_M + (lane & 15);

        #pragma unroll 1
        for (int step = 0; step < real_bricks; ++step) {
            int cur_stage = 0;
            if constexpr (STAGES == 2) {
                cur_stage = step & 1;
                const int prefetch_step = step + 1;
                if (prefetch_step < real_bricks) {
                    issue_stage_loads(prefetch_step, prefetch_step & 1);
                    cp_async_commit();
                }
            } else {
                if (step > 0) {
                    __syncthreads();
                    issue_stage_loads(step, 0);
                    cp_async_commit();
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            if (warp_valid_q) {
                const int valid_n       = min(BLOCK_N, seq_len - step * BLOCK_N);
                const float* k_sc_brk   = sc_smem_base + cur_stage * BLOCK_N;
                const uint32_t sk_stage = smem_u32_addr(k_smem_base + cur_stage * STAGE_K_BYTES);
                const uint32_t sv_stage = smem_u32_addr(v_smem_base + cur_stage * STAGE_V_BYTES);

                Sm80QkFrag s_u[MT][8];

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
                                mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb_frag);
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
                                mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb_frag, s_u[mt][nt].i);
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
                        float2 k01 = *reinterpret_cast<const float2*>(&k_sc_brk[col0]);
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            float f0 = (static_cast<float>(s_u[mt][nt].i[0]) * k01.x) * q_sc[mt][0];
                            float f1 = (static_cast<float>(s_u[mt][nt].i[1]) * k01.y) * q_sc[mt][0];
                            float f2 = (static_cast<float>(s_u[mt][nt].i[2]) * k01.x) * q_sc[mt][1];
                            float f3 = (static_cast<float>(s_u[mt][nt].i[3]) * k01.y) * q_sc[mt][1];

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
                }

                bool thread_nz = false;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    thread_nz = thread_nz || (brk_m[mt][0] > m_max[mt][0] - 24.5f) || (brk_m[mt][1] > m_max[mt][1] - 24.5f);
                }
                if (__any_sync(0xffffffffu, thread_nz)) {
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
                            m_max[mt][0]  = cm0;
                            l_part[mt][0] *= a0;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) {
                                o_acc[mt][dt][0] *= a0;
                                o_acc[mt][dt][1] *= a0;
                            }
                        }
                        if (cm1 > m_max[mt][1]) {
                            float a1 = (m_max[mt][1] > -1e20f) ? fast_exp2f(m_max[mt][1] - cm1) : 0.0f;
                            m_max[mt][1]  = cm1;
                            l_part[mt][1] *= a1;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) {
                                o_acc[mt][dt][2] *= a1;
                                o_acc[mt][dt][3] *= a1;
                            }
                        }
                    }

                    sm80_pv_softmax_accum_brick<data_t, MT, DT_TILES>(
                        o_acc, l_part, m_max, s_u, sv_stage, (valid_n == BLOCK_N), lane, ld_r8, ld_c1
                    );
                }
            }

            if constexpr (STAGES == 2) {
                cp_async_wait<0>();
                if (step + 1 < real_bricks) {
                    __syncthreads();
                }
            }
        }
    }

    const uint32_t u_hq_c        = static_cast<uint32_t>(h_q_count);
    const int64_t  b_idx         = static_cast<int64_t>(blockIdx.y / u_hq_c);
    const int64_t  h_q           = static_cast<int64_t>(blockIdx.y % u_hq_c);
    const int64_t  m_global      = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
    const int32_t  eff_hq_stride = (h_q_stride < 0) ? (-h_q_stride) : h_q_stride;
    const bool     per_elem_gate = (gate_logits_bsh != nullptr && h_q_stride < 0);
    const int64_t  lse_seq_len   = static_cast<int64_t>(out_seq_len) + ((output_aux_nhd != nullptr) ? static_cast<int64_t>(aux_seq_len) : 0);
    if (out_scale_pri == nullptr) {
        __syncthreads();
    }

    if (!warp_valid_q) return;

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
                    float r0_0 = o_acc[mt][dt][0] * inv_d0;
                    float r0_1 = o_acc[mt][dt][1] * inv_d0;
                    float r1_0 = o_acc[mt][dt][2] * inv_d1;
                    float r1_1 = o_acc[mt][dt][3] * inv_d1;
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
                if (fp8_row0 != nullptr) {
                    float o0 = o_acc[mt][dt][0] * inv_d0;
                    float o1 = o_acc[mt][dt][1] * inv_d0;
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
                    float o2 = o_acc[mt][dt][2] * inv_d1;
                    float o3 = o_acc[mt][dt][3] * inv_d1;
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
                    ? (base0 + (m_max[mt][0] + fast_log2f(l0)) * LN2_F32)
                    : __int_as_float(0xff800000u);
            }
            if (v1_pri || v1_aux) {
                float base1 = lse_head[rel_s1];
                lse_head[rel_s1] = (l1 > 0.0f)
                    ? (base1 + (m_max[mt][1] + fast_log2f(l1)) * LN2_F32)
                    : __int_as_float(0xff800000u);
            }
        }
    }
}

} // namespace ray_attn
