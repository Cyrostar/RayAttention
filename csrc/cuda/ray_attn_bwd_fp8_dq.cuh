#pragma once

// ============================================================================
// Query-Parallel All-WHT FP8 E4M3 Backward `dQ` + Multipole `(dK_mp, dV_mp)` Kernel
//   - Stage A: Evaluates skipped multipoles in WHT space (BF16 m16n8k16) and
//              accumulates WHT-domain `(dK_mp_f32, dV_mp_f32)` via inline PTX red.v2.
//   - Stage B: Evaluates active 64-token KV bricks via k=32 E4M3 Tensor Cores
//              (`S = Q_w @ K_w^T`, `dP = dO_w @ V_w^T`, `dQ_w += dS_fp8 @ K_fp8_T`),
//              packing per-thread validity/mask checks into a single `uint32_t`.
//   - Stage C: Applies self-inverse `WHT_D`, optional inverse RoPE, and NHD scatter.
// ============================================================================
#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"

namespace ray_attn {

template <typename data_t, int D, bool DENSE_MODE, bool USE_MULTIPOLE>
__global__ __launch_bounds__(MMA_THREADS, 1) void ray_attn_bwd_dq_fp8_kernel(
    const uint8_t* __restrict__ Q_fp8_wht,        // [B * H_q, m_sb_win_count, 128, D]
    const uint8_t* __restrict__ Q_fp8_T,          // [B * H_q, m_sb_win_count, 2, D, 64]
    const uint8_t* __restrict__ dO_fp8_wht,       // [B * H_q, m_sb_win_count, 128, D]
    const uint8_t* __restrict__ dO_fp8_T,         // [B * H_q, m_sb_win_count, 2, D, 64]
    const float* __restrict__ Q_wht_sc,           // [B * H_q, m_sb_win_count, 128]
    const float* __restrict__ dO_wht_sc,          // [B * H_q, m_sb_win_count, 128]
    const float* __restrict__ Q_sub_sc,           // [B * H_q, m_sb_win_count, 2]
    const float* __restrict__ dO_sub_sc,          // [B * H_q, m_sb_win_count, 2]
    const float* __restrict__ lse_sb,             // [B * H_q, m_sb_win_count, 128]
    const float* __restrict__ delta_sb,           // [B * H_q, m_sb_win_count, 128]
    const uint8_t* __restrict__ K_fp8_wht,        // [B * H_kv, fine_kv_bricks, 64, D]
    const uint8_t* __restrict__ K_fp8_T,          // [B * H_kv, fine_kv_bricks, D, 64]
    const uint8_t* __restrict__ V_fp8_wht,        // [B * H_kv, fine_kv_bricks, 64, D]
    const float* __restrict__ K_wht_sc,           // [B * H_kv, fine_kv_bricks, 64]
    const float* __restrict__ V_wht_sc,           // [B * H_kv, fine_kv_bricks, 64]
    const float* __restrict__ K_brk_sc,           // [B * H_kv, fine_kv_bricks]
    const data_t* __restrict__ K_mp_t,            // [B * H_kv, mp_stride_bricks * 4, D]
    const data_t* __restrict__ V_mp_t,            // [B * H_kv, mp_stride_bricks * 4, D]
    const float* __restrict__ mp_log2w,           // [B * H_kv, mp_stride_bricks * 4]
    const int32_t* __restrict__ brick_to_seq,     // [num_kv_bricks * 64]
    const int32_t* __restrict__ fine_brick_valid, // [fine_kv_bricks]
    const int32_t* __restrict__ active_indices,   // [B * H_q, m_sb_win_count, active_stride]
    const int32_t* __restrict__ skipped_indices,  // [B * H_q, m_sb_win_count, skipped_stride]
    const int4* __restrict__ brick_counts,        // [B * H_q, m_sb_win_count]
    const float* __restrict__ cos_sin_q,          // optional [B_r, S_r, H_qr, D]
    data_t* __restrict__ dq_pri_nhd,              // [B, out_seq_len, H_q_stride, D]
    data_t* __restrict__ dq_aux_nhd,              // optional MMDiT txt [B, aux_seq_len, H_q_stride, D]
    float* __restrict__ dK_mp_f32,                // optional [B * H_kv, mp_stride_bricks * 4, D] (WHT-space accum)
    float* __restrict__ dV_mp_f32,                // optional [B * H_kv, mp_stride_bricks * 4, D] (WHT-space accum)
    float sm_scale,
    int32_t seq_len,
    int32_t out_seq_len,
    int32_t aux_seq_len,
    int32_t h_q_count,
    int32_t h_q_stride,
    int32_t h_kv_count,
    int32_t m_sb_start,
    int32_t m_sb_win_count,
    int32_t fine_kv_bricks,
    int32_t mp_stride_bricks,
    int32_t active_stride,
    int32_t skipped_stride,
    int32_t rope_mode,
    int32_t b_rope_count,
    int32_t rope_seq_offset,
    int32_t rope_seq_len,
    int32_t h_q_rope_count,
    int32_t h_q_rope_start,
    int32_t causal_span = 0,
    int32_t causal_prefix = 0,
    int32_t causal_vid_end = 0)
{
    static_assert(D == 64 || D == 128, "Ray Attention FP8 backward dQ supports D=64 or D=128");
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int STAGES          = 2;
    constexpr int TILE_FP8_BYTES  = BLOCK_N * D;                        // 8,192 B (D=128) | 4,096 B (D=64)
    constexpr int KS_FP8_STEPS    = D / 32;                             // 4 (D=128)       | 2 (D=64)
    constexpr int DT_TILES        = D / 8;                              // 16 (D=128)      | 8 (D=64)
    constexpr int ROW_U32_STR_FP8 = D / 4;                              // 32 (D=128)      | 16 (D=64)
    constexpr int K_ROW_CHUNKS16  = D / 16;                             // 8 (D=128)       | 4 (D=64)
    constexpr int CPY_ITERS       = TILE_FP8_BYTES / (MMA_THREADS * 16);// 2 (D=128)       | 1 (D=64)
    constexpr int MP_STRIDE_BF16  = 68;                                 // padded [64][68] bf16 -> 8B-aligned, low bank conflict

    const int tid      = threadIdx.x; // 0..255
    const int warp_id  = tid >> 5;    // 0..7
    const int lane     = tid & 31;    // 0..31
    const int group_id = lane >> 2;   // 0..7
    const int tid4     = lane & 3;    // 0..3
    const int ld_r8    = lane & 7;
    const int ld_c1    = (lane >> 3) & 1;

    const int32_t cta_y     = static_cast<int32_t>(blockIdx.y);
    const int32_t gqa_ratio = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;
    const int64_t b_hkv     = static_cast<int64_t>(cta_y / h_q_count) * h_kv_count + ((cta_y % h_q_count) / gqa_ratio);
    const int64_t row_idx   = static_cast<int64_t>(cta_y) * m_sb_win_count + static_cast<int64_t>(blockIdx.x);

    int num_active  = fine_kv_bricks;
    int num_skipped = 0;
    if constexpr (!DENSE_MODE) {
        int4 counts = __ldg(&brick_counts[row_idx]);
        num_active  = counts.x;
        num_skipped = counts.y;
    }

    const int q_r0 = warp_id * MMA_WARP_M + group_id;
    const int q_r1 = q_r0 + 8;

    const float sm_log2   = sm_scale * LOG2E_F32;
    const float lse0_log2 = __ldg(&lse_sb[row_idx * BLOCK_M + q_r0]) * LOG2E_F32;
    const float lse1_log2 = __ldg(&lse_sb[row_idx * BLOCK_M + q_r1]) * LOG2E_F32;
    const float delta0    = __ldg(&delta_sb[row_idx * BLOCK_M + q_r0]);
    const float delta1    = __ldg(&delta_sb[row_idx * BLOCK_M + q_r1]);
    const float q_sc0     = __ldg(&Q_wht_sc[row_idx * BLOCK_M + q_r0]);
    const float q_sc1     = __ldg(&Q_wht_sc[row_idx * BLOCK_M + q_r1]);
    const float do_sc0    = __ldg(&dO_wht_sc[row_idx * BLOCK_M + q_r0]);
    const float do_sc1    = __ldg(&dO_wht_sc[row_idx * BLOCK_M + q_r1]);

    float dq_acc[DT_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f;
        dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
    }

    // ========================================================================
    // STAGE A: Unified 2-Tier WHT + FP8 Multipole Backward (`dQ_mp` + `dK_mp` + `dV_mp`)
    // ========================================================================
    if constexpr (!DENSE_MODE && USE_MULTIPOLE) {
        if (num_skipped > 0) {
            constexpr int VEC_LANES   = D / 8;               // 16 (D=128) | 8 (D=64)
            constexpr int ROW_WORKERS = 256 / VEC_LANES;     // 16 (D=128) | 32 (D=64)
            constexpr int MP_ITERS    = 64 / ROW_WORKERS;    // 4 (D=128)  | 2 (D=64)
            constexpr int META_OFF    = 3 * TILE_FP8_BYTES;  // 24 KB (D=128) | 12 KB (D=64)
            constexpr int PT_OFF      = META_OFF + 1536;     // 16B-aligned

            uint8_t*  mp_kwht_smem  = dyn_smem;
            uint8_t*  mp_vwht_smem  = dyn_smem + TILE_FP8_BYTES;
            uint8_t*  mp_kt_smem    = dyn_smem + 2 * TILE_FP8_BYTES;
            float*    smem_log2w    = reinterpret_cast<float*>(dyn_smem + META_OFF);
            int32_t*  smem_pole_id  = reinterpret_cast<int32_t*>(smem_log2w + BLOCK_N);
            float*    smem_mp_ksc   = reinterpret_cast<float*>(smem_pole_id + BLOCK_N);
            float*    smem_mp_vsc   = smem_mp_ksc + BLOCK_N;
            float*    smem_kmax_red = smem_mp_vsc + BLOCK_N; // [ROW_WORKERS]
            __nv_bfloat16* smem_P_T  = reinterpret_cast<__nv_bfloat16*>(dyn_smem + PT_OFF);
            __nv_bfloat16* smem_dS_T = smem_P_T + 2 * BLOCK_N * MP_STRIDE_BF16;

            const int64_t  total_poles = static_cast<int64_t>(mp_stride_bricks) * 4;
            const int32_t* skp_list    = skipped_indices + row_idx * skipped_stride;
            const data_t*  k_mp_head   = K_mp_t   + b_hkv * total_poles * D;
            const data_t*  v_mp_head   = V_mp_t   + b_hkv * total_poles * D;
            const float*   w_mp_head   = mp_log2w + b_hkv * total_poles;
            const bool     accum_mp    = (dK_mp_f32 != nullptr && dV_mp_f32 != nullptr);

            const int hw       = tid / VEC_LANES;
            const int col_lane = tid & (VEC_LANES - 1);
            const int d_base   = col_lane * 8;

            uint32_t sk0  = smem_u32_addr(mp_kwht_smem);
            uint32_t sv0  = smem_u32_addr(mp_vwht_smem);
            uint32_t skt0 = smem_u32_addr(mp_kt_smem);

            for (int skp_base = 0; skp_base < num_skipped; skp_base += 16) {
                int chunk_bricks = min(16, num_skipped - skp_base);
                int chunk_poles  = chunk_bricks * 4;

                if (tid < BLOCK_N) {
                    if (tid < chunk_poles) {
                        int32_t brk_id  = __ldg(&skp_list[skp_base + (tid >> 2)]);
                        int32_t pole_id = brk_id * 4 + (tid & 3);
                        smem_pole_id[tid] = pole_id;
                        smem_log2w[tid]   = __ldg(&w_mp_head[pole_id]);
                    } else {
                        smem_pole_id[tid] = -1;
                        smem_log2w[tid]   = -1e30f;
                    }
                }
                __syncthreads();

                // Step A.0: Transform 64 BF16 multipoles into WHT-FP8 (`mp_kwht`, `mp_vwht`, `mp_kt`) in SMEM.
                // Stage WHT-transformed `k_cur` in `smem_P_T`/`smem_dS_T` (`34.8 KB >= 32 KB` scratch, unused in A.0)
                // so zero 32-reg `kw_reg` array stays live alongside `dq_acc[16][4]`!
                float* mp_kw_scratch = reinterpret_cast<float*>(smem_P_T);
                float my_mp_kmax = 0.0f;
                #pragma unroll 1
                for (int it = 0; it < MP_ITERS; ++it) {
                    int p_col   = it * ROW_WORKERS + hw;
                    int32_t pid = smem_pole_id[p_col];
                    float k_cur[8], v_cur[8];
                    if (pid >= 0) {
                        Pack8<data_t> kp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(k_mp_head + static_cast<int64_t>(pid) * D)[col_lane]);
                        Pack8<data_t> vp = load_pack8_ldg(&reinterpret_cast<const Pack8<data_t>*>(v_mp_head + static_cast<int64_t>(pid) * D)[col_lane]);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            k_cur[i] = to_f32<data_t>(kp.v[i]);
                            v_cur[i] = to_f32<data_t>(vp.v[i]);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            k_cur[i] = 0.0f;
                            v_cur[i] = 0.0f;
                        }
                    }

                    apply_wht_lane_inplace<D>(k_cur, col_lane);
                    apply_wht_lane_inplace<D>(v_cur, col_lane);

                    *reinterpret_cast<float4*>(&mp_kw_scratch[p_col * D + d_base])     = make_float4(k_cur[0], k_cur[1], k_cur[2], k_cur[3]);
                    *reinterpret_cast<float4*>(&mp_kw_scratch[p_col * D + d_base + 4]) = make_float4(k_cur[4], k_cur[5], k_cur[6], k_cur[7]);

                    float tk_max = 0.0f, tv_max = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tk_max = fmaxf(tk_max, fabsf(k_cur[i]));
                        tv_max = fmaxf(tv_max, fabsf(v_cur[i]));
                    }
                    #pragma unroll
                    for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
                        tk_max = fmaxf(tk_max, __shfl_xor_sync(0xffffffffu, tk_max, mask));
                        tv_max = fmaxf(tv_max, __shfl_xor_sync(0xffffffffu, tv_max, mask));
                    }

                    float inv_k = (tk_max > 1e-35f) ? (FP8_BWD_MAX_SCALE / tk_max) : 0.0f;
                    float inv_v = (tv_max > 1e-35f) ? (FP8_BWD_MAX_SCALE / tv_max) : 0.0f;
                    uint32_t pk0 = pack_f32x4_to_e4m3x4(k_cur[0] * inv_k, k_cur[1] * inv_k, k_cur[2] * inv_k, k_cur[3] * inv_k);
                    uint32_t pk1 = pack_f32x4_to_e4m3x4(k_cur[4] * inv_k, k_cur[5] * inv_k, k_cur[6] * inv_k, k_cur[7] * inv_k);
                    uint32_t pv0 = pack_f32x4_to_e4m3x4(v_cur[0] * inv_v, v_cur[1] * inv_v, v_cur[2] * inv_v, v_cur[3] * inv_v);
                    uint32_t pv1 = pack_f32x4_to_e4m3x4(v_cur[4] * inv_v, v_cur[5] * inv_v, v_cur[6] * inv_v, v_cur[7] * inv_v);

                    int c16_log  = col_lane >> 1;
                    int c16_phys = swizzle_k_col16<D>(p_col, c16_log);
                    int sub_u2   = col_lane & 1;
                    reinterpret_cast<uint2*>(mp_kwht_smem + p_col * D + c16_phys * 16)[sub_u2] = make_uint2(pk0, pk1);
                    reinterpret_cast<uint2*>(mp_vwht_smem + p_col * D + c16_phys * 16)[sub_u2] = make_uint2(pv0, pv1);

                    if (col_lane == 0) {
                        smem_mp_ksc[p_col] = (tk_max > 1e-35f) ? (tk_max * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
                        smem_mp_vsc[p_col] = (tv_max > 1e-35f) ? (tv_max * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
                    }
                    my_mp_kmax = fmaxf(my_mp_kmax, tk_max);
                }

                if (col_lane == 0) smem_kmax_red[hw] = my_mp_kmax;
                __syncthreads();

                float chunk_kmax = 0.0f;
                #pragma unroll
                for (int h = 0; h < ROW_WORKERS; ++h) chunk_kmax = fmaxf(chunk_kmax, smem_kmax_red[h]);
                const float mp_kt_sc  = (chunk_kmax > 1e-35f) ? (chunk_kmax * (1.0f / FP8_BWD_MAX_SCALE)) : 0.0f;
                const float inv_mp_kt = (chunk_kmax > 1e-35f) ? (FP8_BWD_MAX_SCALE / chunk_kmax) : 0.0f;

                #pragma unroll 1
                for (int it = 0; it < MP_ITERS; ++it) {
                    int p_col = it * ROW_WORKERS + hw;
                    int k_pv  = seq_row_to_pv_col(p_col);
                    int tc_log = k_pv >> 4;
                    int tc_rem = k_pv & 15;
                    float4 kf0 = *reinterpret_cast<const float4*>(&mp_kw_scratch[p_col * D + d_base]);
                    float4 kf1 = *reinterpret_cast<const float4*>(&mp_kw_scratch[p_col * D + d_base + 4]);
                    uint32_t pk0 = pack_f32x4_to_e4m3x4(
                        kf0.x * inv_mp_kt, kf0.y * inv_mp_kt,
                        kf0.z * inv_mp_kt, kf0.w * inv_mp_kt
                    );
                    uint32_t pk1 = pack_f32x4_to_e4m3x4(
                        kf1.x * inv_mp_kt, kf1.y * inv_mp_kt,
                        kf1.z * inv_mp_kt, kf1.w * inv_mp_kt
                    );
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d0 = d_base + i;
                        int d1 = d_base + 4 + i;
                        mp_kt_smem[d0 * 64 + swizzle_64B_col16(d0, tc_log) * 16 + tc_rem] = static_cast<uint8_t>((pk0 >> (i * 8)) & 0xFFu);
                        mp_kt_smem[d1 * 64 + swizzle_64B_col16(d1, tc_log) * 16 + tc_rem] = static_cast<uint8_t>((pk1 >> (i * 8)) & 0xFFu);
                    }
                }
                __syncthreads();

                // Step A.1+2: Recompute P_mp & dP_mp via WHT-FP8 QMMA
                // Scope `q_frag`/`do_frag` locally so their 32 registers are dead during Step A.3 & Step A.4!
                float ds_mp_f[4][8];
                float ds_mp_max0 = 0.0f, ds_mp_max1 = 0.0f;
                {
                    uint32_t q_frag[KS_FP8_STEPS][4];
                    uint32_t do_frag[KS_FP8_STEPS][4];
                    const uint32_t* q_u32  = reinterpret_cast<const uint32_t*>(Q_fp8_wht  + (row_idx * BLOCK_M) * D);
                    const uint32_t* do_u32 = reinterpret_cast<const uint32_t*>(dO_fp8_wht + (row_idx * BLOCK_M) * D);
                    #pragma unroll
                    for (int ks = 0; ks < KS_FP8_STEPS; ++ks) {
                        int c_u32_0 = swizzle_k_col16<D>(q_r0, ks * 2)     * 4 + tid4;
                        int c_u32_1 = swizzle_k_col16<D>(q_r0, ks * 2 + 1) * 4 + tid4;
                        q_frag[ks][0]  = __ldg(&q_u32[q_r0 * ROW_U32_STR_FP8 + c_u32_0]);
                        q_frag[ks][1]  = __ldg(&q_u32[q_r1 * ROW_U32_STR_FP8 + c_u32_0]);
                        q_frag[ks][2]  = __ldg(&q_u32[q_r0 * ROW_U32_STR_FP8 + c_u32_1]);
                        q_frag[ks][3]  = __ldg(&q_u32[q_r1 * ROW_U32_STR_FP8 + c_u32_1]);

                        do_frag[ks][0] = __ldg(&do_u32[q_r0 * ROW_U32_STR_FP8 + c_u32_0]);
                        do_frag[ks][1] = __ldg(&do_u32[q_r1 * ROW_U32_STR_FP8 + c_u32_0]);
                        do_frag[ks][2] = __ldg(&do_u32[q_r0 * ROW_U32_STR_FP8 + c_u32_1]);
                        do_frag[ks][3] = __ldg(&do_u32[q_r1 * ROW_U32_STR_FP8 + c_u32_1]);
                    }

                    const int sub_w = warp_id >> 2;
                    const int k_pv0 = seq_row_to_pv_col((warp_id & 3) * 16 + group_id);
                    const int k_pv1 = seq_row_to_pv_col((warp_id & 3) * 16 + group_id + 8);

                    #pragma unroll
                    for (int ks_n = 0; ks_n < 4; ++ks_n) {
                        const int nt0 = 2 * ks_n;
                        const int nt1 = 2 * ks_n + 1;
                        float s0[4], s1[4];
                        #pragma unroll
                        for (int ks = 0; ks < KS_FP8_STEPS; ++ks) {
                            int r_x4     = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                            int phys_c16 = swizzle_k_col16<D>(r_x4, ks * 2 + ld_c1);
                            uint32_t kb0[2], kb1[2];
                            ldmatrix_x4_b16(kb0[0], kb0[1], kb1[0], kb1[1], sk0 + r_x4 * D + phys_c16 * 16);
                            if (ks == 0) {
                                qk_mma_fp8_1tile_zero(s0, q_frag[0], kb0);
                                qk_mma_fp8_1tile_zero(s1, q_frag[0], kb1);
                            } else {
                                qk_mma_fp8_1tile_accum(s0, q_frag[ks], kb0);
                                qk_mma_fp8_1tile_accum(s1, q_frag[ks], kb1);
                            }
                        }

                        int col0_0   = nt0 * 8 + tid4 * 2;
                        int col0_1   = nt1 * 8 + tid4 * 2;
                        float l2w00  = smem_log2w[col0_0],     l2w01 = smem_log2w[col0_0 + 1];
                        float l2w10  = smem_log2w[col0_1],     l2w11 = smem_log2w[col0_1 + 1];
                        float ksc00  = smem_mp_ksc[col0_0],    ksc01 = smem_mp_ksc[col0_0 + 1];
                        float ksc10  = smem_mp_ksc[col0_1],    ksc11 = smem_mp_ksc[col0_1 + 1];

                        float q0_sm = q_sc0 * sm_log2;
                        float q1_sm = q_sc1 * sm_log2;
                        float p00 = (l2w00 > -1e20f && lse0_log2 < 1e25f) ? fast_exp2f(fminf(s0[0] * (q0_sm * ksc00) + l2w00 - lse0_log2, 0.0f)) : 0.0f;
                        float p01 = (l2w01 > -1e20f && lse0_log2 < 1e25f) ? fast_exp2f(fminf(s0[1] * (q0_sm * ksc01) + l2w01 - lse0_log2, 0.0f)) : 0.0f;
                        float p02 = (l2w00 > -1e20f && lse1_log2 < 1e25f) ? fast_exp2f(fminf(s0[2] * (q1_sm * ksc00) + l2w00 - lse1_log2, 0.0f)) : 0.0f;
                        float p03 = (l2w01 > -1e20f && lse1_log2 < 1e25f) ? fast_exp2f(fminf(s0[3] * (q1_sm * ksc01) + l2w01 - lse1_log2, 0.0f)) : 0.0f;

                        float p10 = (l2w10 > -1e20f && lse0_log2 < 1e25f) ? fast_exp2f(fminf(s1[0] * (q0_sm * ksc10) + l2w10 - lse0_log2, 0.0f)) : 0.0f;
                        float p11 = (l2w11 > -1e20f && lse0_log2 < 1e25f) ? fast_exp2f(fminf(s1[1] * (q0_sm * ksc11) + l2w11 - lse0_log2, 0.0f)) : 0.0f;
                        float p12 = (l2w10 > -1e20f && lse1_log2 < 1e25f) ? fast_exp2f(fminf(s1[2] * (q1_sm * ksc10) + l2w10 - lse1_log2, 0.0f)) : 0.0f;
                        float p13 = (l2w11 > -1e20f && lse1_log2 < 1e25f) ? fast_exp2f(fminf(s1[3] * (q1_sm * ksc11) + l2w11 - lse1_log2, 0.0f)) : 0.0f;

                        float dp0[4], dp1[4];
                        #pragma unroll
                        for (int ks = 0; ks < KS_FP8_STEPS; ++ks) {
                            int r_x4     = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                            int phys_c16 = swizzle_k_col16<D>(r_x4, ks * 2 + ld_c1);
                            uint32_t vb0[2], vb1[2];
                            ldmatrix_x4_b16(vb0[0], vb0[1], vb1[0], vb1[1], sv0 + r_x4 * D + phys_c16 * 16);
                            if (ks == 0) {
                                qk_mma_fp8_1tile_zero(dp0, do_frag[0], vb0);
                                qk_mma_fp8_1tile_zero(dp1, do_frag[0], vb1);
                            } else {
                                qk_mma_fp8_1tile_accum(dp0, do_frag[ks], vb0);
                                qk_mma_fp8_1tile_accum(dp1, do_frag[ks], vb1);
                            }
                        }

                        float vsc00 = smem_mp_vsc[col0_0], vsc01 = smem_mp_vsc[col0_0 + 1];
                        float vsc10 = smem_mp_vsc[col0_1], vsc11 = smem_mp_vsc[col0_1 + 1];

                        float ds00 = p00 * (dp0[0] * (do_sc0 * vsc00) - delta0);
                        float ds01 = p01 * (dp0[1] * (do_sc0 * vsc01) - delta0);
                        float ds10 = p10 * (dp1[0] * (do_sc0 * vsc10) - delta0);
                        float ds11 = p11 * (dp1[1] * (do_sc0 * vsc11) - delta0);

                        float ds02 = p02 * (dp0[2] * (do_sc1 * vsc00) - delta1);
                        float ds03 = p03 * (dp0[3] * (do_sc1 * vsc01) - delta1);
                        float ds12 = p12 * (dp1[2] * (do_sc1 * vsc10) - delta1);
                        float ds13 = p13 * (dp1[3] * (do_sc1 * vsc11) - delta1);

                        ds_mp_f[ks_n][0] = ds00; ds_mp_f[ks_n][1] = ds01; ds_mp_f[ks_n][2] = ds10; ds_mp_f[ks_n][3] = ds11;
                        ds_mp_f[ks_n][4] = ds02; ds_mp_f[ks_n][5] = ds03; ds_mp_f[ks_n][6] = ds12; ds_mp_f[ks_n][7] = ds13;

                        ds_mp_max0 = fmaxf(ds_mp_max0, fmaxf(fmaxf(fabsf(ds00), fabsf(ds01)), fmaxf(fabsf(ds10), fabsf(ds11))));
                        ds_mp_max1 = fmaxf(ds_mp_max1, fmaxf(fmaxf(fabsf(ds02), fabsf(ds03)), fmaxf(fabsf(ds12), fabsf(ds13))));

                        if (accum_mp) {
                            __nv_bfloat16* p_sub  = smem_P_T  + sub_w * (BLOCK_N * MP_STRIDE_BF16);
                            __nv_bfloat16* ds_sub = smem_dS_T + sub_w * (BLOCK_N * MP_STRIDE_BF16);
                            p_sub[col0_0       * MP_STRIDE_BF16 + k_pv0] = __float2bfloat16_rn(p00);
                            p_sub[(col0_0 + 1) * MP_STRIDE_BF16 + k_pv0] = __float2bfloat16_rn(p01);
                            p_sub[col0_0       * MP_STRIDE_BF16 + k_pv1] = __float2bfloat16_rn(p02);
                            p_sub[(col0_0 + 1) * MP_STRIDE_BF16 + k_pv1] = __float2bfloat16_rn(p03);
                            p_sub[col0_1       * MP_STRIDE_BF16 + k_pv0] = __float2bfloat16_rn(p10);
                            p_sub[(col0_1 + 1) * MP_STRIDE_BF16 + k_pv0] = __float2bfloat16_rn(p11);
                            p_sub[col0_1       * MP_STRIDE_BF16 + k_pv1] = __float2bfloat16_rn(p12);
                            p_sub[(col0_1 + 1) * MP_STRIDE_BF16 + k_pv1] = __float2bfloat16_rn(p13);

                            ds_sub[col0_0       * MP_STRIDE_BF16 + k_pv0] = __float2bfloat16_rn(ds00);
                            ds_sub[(col0_0 + 1) * MP_STRIDE_BF16 + k_pv0] = __float2bfloat16_rn(ds01);
                            ds_sub[col0_0       * MP_STRIDE_BF16 + k_pv1] = __float2bfloat16_rn(ds02);
                            ds_sub[(col0_0 + 1) * MP_STRIDE_BF16 + k_pv1] = __float2bfloat16_rn(ds03);
                            ds_sub[col0_1       * MP_STRIDE_BF16 + k_pv0] = __float2bfloat16_rn(ds10);
                            ds_sub[(col0_1 + 1) * MP_STRIDE_BF16 + k_pv0] = __float2bfloat16_rn(ds11);
                            ds_sub[col0_1       * MP_STRIDE_BF16 + k_pv1] = __float2bfloat16_rn(ds12);
                            ds_sub[(col0_1 + 1) * MP_STRIDE_BF16 + k_pv1] = __float2bfloat16_rn(ds13);
                        }
                    }
                }

                // Step A.3: Accumulate `dq_acc += dS_mp @ K_mp_T` in WHT space
                ds_mp_max0 = fmaxf(ds_mp_max0, __shfl_xor_sync(0xffffffffu, ds_mp_max0, 1));
                ds_mp_max0 = fmaxf(ds_mp_max0, __shfl_xor_sync(0xffffffffu, ds_mp_max0, 2));
                ds_mp_max1 = fmaxf(ds_mp_max1, __shfl_xor_sync(0xffffffffu, ds_mp_max1, 1));
                ds_mp_max1 = fmaxf(ds_mp_max1, __shfl_xor_sync(0xffffffffu, ds_mp_max1, 2));

                if (__any_sync(0xffffffffu, ((ds_mp_max0 > 1e-35f) || (ds_mp_max1 > 1e-35f)) && (mp_kt_sc > 1e-35f))) {
                    float inv_m0 = (ds_mp_max0 > 1e-35f) ? (FP8_BWD_MAX_SCALE / ds_mp_max0) : 0.0f;
                    float inv_m1 = (ds_mp_max1 > 1e-35f) ? (FP8_BWD_MAX_SCALE / ds_mp_max1) : 0.0f;
                    float sc_m0  = (ds_mp_max0 > 1e-35f) ? ((ds_mp_max0 * (1.0f / FP8_BWD_MAX_SCALE)) * mp_kt_sc) : 0.0f;
                    float sc_m1  = (ds_mp_max1 > 1e-35f) ? ((ds_mp_max1 * (1.0f / FP8_BWD_MAX_SCALE)) * mp_kt_sc) : 0.0f;

                    uint32_t ds_mp_fp8[2][4];
                    #pragma unroll
                    for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                        int k0 = ks_pv * 2, k1 = ks_pv * 2 + 1;
                        ds_mp_fp8[ks_pv][0] = pack_f32x4_to_e4m3x4(ds_mp_f[k0][0] * inv_m0, ds_mp_f[k0][1] * inv_m0, ds_mp_f[k0][2] * inv_m0, ds_mp_f[k0][3] * inv_m0);
                        ds_mp_fp8[ks_pv][1] = pack_f32x4_to_e4m3x4(ds_mp_f[k0][4] * inv_m1, ds_mp_f[k0][5] * inv_m1, ds_mp_f[k0][6] * inv_m1, ds_mp_f[k0][7] * inv_m1);
                        ds_mp_fp8[ks_pv][2] = pack_f32x4_to_e4m3x4(ds_mp_f[k1][0] * inv_m0, ds_mp_f[k1][1] * inv_m0, ds_mp_f[k1][2] * inv_m0, ds_mp_f[k1][3] * inv_m0);
                        ds_mp_fp8[ks_pv][3] = pack_f32x4_to_e4m3x4(ds_mp_f[k1][4] * inv_m1, ds_mp_f[k1][5] * inv_m1, ds_mp_f[k1][6] * inv_m1, ds_mp_f[k1][7] * inv_m1);
                    }

                    #pragma unroll
                    for (int dt = 0; dt < DT_TILES; ++dt) {
                        int tr = dt * 8 + ld_r8;
                        uint32_t kt0[2], kt1[2];
                        ldmatrix_x4_b16(kt0[0], kt0[1], kt1[0], kt1[1], skt0 + tr * 64 + swizzle_64B_col16(tr, lane >> 3) * 16);
                        float tmp[4];
                        bwd_fp8_mma_brick_1tile_zero(tmp, ds_mp_fp8[0], ds_mp_fp8[1], kt0, kt1);
                        dq_acc[dt][0] += tmp[0] * sc_m0;
                        dq_acc[dt][1] += tmp[1] * sc_m0;
                        dq_acc[dt][2] += tmp[2] * sc_m1;
                        dq_acc[dt][3] += tmp[3] * sc_m1;
                    }
                }
                __syncthreads();

                // Step A.4: CTA-Cooperative WHT-FP8 Multipole Gradients (`dV_mp`, `dK_mp`)
                if (accum_mp) {
                    constexpr int DT_HALF = DT_TILES / 2; // 8 (D=128) | 4 (D=64)
                    const int my_pb       = warp_id >> 1; // 0..3 -> 16 poles/warp-pair
                    const int my_d_half   = warp_id & 1;  // 0..1 -> D/2 channels/warp
                    const int pr0         = my_pb * 16 + group_id;
                    const int pr1         = pr0 + 8;
                    const int32_t pid0    = (pr0 < chunk_poles) ? smem_pole_id[pr0] : -1;
                    const int32_t pid1    = (pr1 < chunk_poles) ? smem_pole_id[pr1] : -1;
                    uint8_t*  wx_t_smem   = dyn_smem;     // reuse first 8KB/4KB (`mp_kwht` is dead!)
                    uint32_t  sxt_addr    = smem_u32_addr(wx_t_smem);

                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const __nv_bfloat16* m_smem_base = (pass == 0) ? smem_P_T  : smem_dS_T;
                        const uint8_t*       xt_gmem_sb  = ((pass == 0) ? dO_fp8_T : Q_fp8_T) + row_idx * (2 * D * 64);
                        const float*         xt_sc_sb    = ((pass == 0) ? dO_sub_sc : Q_sub_sc) + row_idx * 2;
                        float*               out_mp_head = ((pass == 0) ? dV_mp_f32 : dK_mp_f32) + b_hkv * total_poles * D;
                        const float          out_scale   = (pass == 0) ? 1.0f : sm_scale;

                        float mp_acc[DT_HALF][4];
                        #pragma unroll
                        for (int dh = 0; dh < DT_HALF; ++dh) {
                            mp_acc[dh][0] = 0.0f; mp_acc[dh][1] = 0.0f;
                            mp_acc[dh][2] = 0.0f; mp_acc[dh][3] = 0.0f;
                        }

                        #pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint8_t* gxt = xt_gmem_sb + sub * (D * 64);
                            #pragma unroll
                            for (int c = 0; c < CPY_ITERS; ++c) {
                                int idx = c * MMA_THREADS + tid;
                                reinterpret_cast<uint4*>(wx_t_smem)[idx] =
                                    __ldg(&reinterpret_cast<const uint4*>(gxt)[idx]);
                            }
                            __syncthreads();

                            if (my_pb * 16 < chunk_poles) {
                                const __nv_bfloat16* m_sub = m_smem_base + sub * (BLOCK_N * MP_STRIDE_BF16);
                                float m_max0 = 0.0f, m_max1 = 0.0f;
                                #pragma unroll
                                for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                                    #pragma unroll
                                    for (int half16 = 0; half16 < 2; ++half16) {
                                        int c_off = ks_pv * 32 + half16 * 16 + tid4 * 4;
                                        uint2 u0 = (pid0 >= 0) ? *reinterpret_cast<const uint2*>(&m_sub[pr0 * MP_STRIDE_BF16 + c_off]) : make_uint2(0, 0);
                                        uint2 u1 = (pid1 >= 0) ? *reinterpret_cast<const uint2*>(&m_sub[pr1 * MP_STRIDE_BF16 + c_off]) : make_uint2(0, 0);
                                        float2 f0_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
                                        float2 f0_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
                                        float2 f1_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
                                        float2 f1_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
                                        m_max0 = fmaxf(m_max0, fmaxf(fmaxf(fabsf(f0_lo.x), fabsf(f0_lo.y)), fmaxf(fabsf(f0_hi.x), fabsf(f0_hi.y))));
                                        m_max1 = fmaxf(m_max1, fmaxf(fmaxf(fabsf(f1_lo.x), fabsf(f1_lo.y)), fmaxf(fabsf(f1_hi.x), fabsf(f1_hi.y))));
                                    }
                                }
                                m_max0 = fmaxf(m_max0, __shfl_xor_sync(0xffffffffu, m_max0, 1));
                                m_max0 = fmaxf(m_max0, __shfl_xor_sync(0xffffffffu, m_max0, 2));
                                m_max1 = fmaxf(m_max1, __shfl_xor_sync(0xffffffffu, m_max1, 1));
                                m_max1 = fmaxf(m_max1, __shfl_xor_sync(0xffffffffu, m_max1, 2));

                                const float xt_sc = __ldg(&xt_sc_sb[sub]);
                                if (__any_sync(0xffffffffu, ((m_max0 > 1e-35f) || (m_max1 > 1e-35f)) && (xt_sc > 1e-35f))) {
                                    float inv0 = (m_max0 > 1e-35f) ? (FP8_BWD_MAX_SCALE / m_max0) : 0.0f;
                                    float inv1 = (m_max1 > 1e-35f) ? (FP8_BWD_MAX_SCALE / m_max1) : 0.0f;
                                    float sc0  = (m_max0 > 1e-35f) ? ((m_max0 * (1.0f / FP8_BWD_MAX_SCALE)) * xt_sc) : 0.0f;
                                    float sc1  = (m_max1 > 1e-35f) ? ((m_max1 * (1.0f / FP8_BWD_MAX_SCALE)) * xt_sc) : 0.0f;

                                    uint32_t m_fp8[2][4];
                                    #pragma unroll
                                    for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                                        int c0 = ks_pv * 32 + tid4 * 4;
                                        int c1 = c0 + 16;
                                        uint2 r0_a = (pid0 >= 0) ? *reinterpret_cast<const uint2*>(&m_sub[pr0 * MP_STRIDE_BF16 + c0]) : make_uint2(0, 0);
                                        uint2 r0_b = (pid0 >= 0) ? *reinterpret_cast<const uint2*>(&m_sub[pr0 * MP_STRIDE_BF16 + c1]) : make_uint2(0, 0);
                                        float2 r0a_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0_a.x));
                                        float2 r0a_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0_a.y));
                                        float2 r0b_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0_b.x));
                                        float2 r0b_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0_b.y));
                                        m_fp8[ks_pv][0] = pack_f32x4_to_e4m3x4(r0a_lo.x * inv0, r0a_lo.y * inv0, r0a_hi.x * inv0, r0a_hi.y * inv0);
                                        m_fp8[ks_pv][2] = pack_f32x4_to_e4m3x4(r0b_lo.x * inv0, r0b_lo.y * inv0, r0b_hi.x * inv0, r0b_hi.y * inv0);

                                        uint2 r1_a = (pid1 >= 0) ? *reinterpret_cast<const uint2*>(&m_sub[pr1 * MP_STRIDE_BF16 + c0]) : make_uint2(0, 0);
                                        uint2 r1_b = (pid1 >= 0) ? *reinterpret_cast<const uint2*>(&m_sub[pr1 * MP_STRIDE_BF16 + c1]) : make_uint2(0, 0);
                                        float2 a_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1_a.x));
                                        float2 a_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1_a.y));
                                        float2 b_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1_b.x));
                                        float2 b_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1_b.y));
                                        m_fp8[ks_pv][1] = pack_f32x4_to_e4m3x4(a_lo.x * inv1, a_lo.y * inv1, a_hi.x * inv1, a_hi.y * inv1);
                                        m_fp8[ks_pv][3] = pack_f32x4_to_e4m3x4(b_lo.x * inv1, b_lo.y * inv1, b_hi.x * inv1, b_hi.y * inv1);
                                    }

                                    const int dt_base = my_d_half * DT_HALF;
                                    #pragma unroll
                                    for (int dh = 0; dh < DT_HALF; ++dh) {
                                        int tr = (dt_base + dh) * 8 + ld_r8;
                                        uint32_t xt0[2], xt1[2];
                                        ldmatrix_x4_b16(xt0[0], xt0[1], xt1[0], xt1[1], sxt_addr + tr * 64 + swizzle_64B_col16(tr, lane >> 3) * 16);
                                        float tmp[4];
                                        bwd_fp8_mma_brick_1tile_zero(tmp, m_fp8[0], m_fp8[1], xt0, xt1);
                                        mp_acc[dh][0] += tmp[0] * sc0;
                                        mp_acc[dh][1] += tmp[1] * sc0;
                                        mp_acc[dh][2] += tmp[2] * sc1;
                                        mp_acc[dh][3] += tmp[3] * sc1;
                                    }
                                }
                            }
                            __syncthreads();
                        }

                        if (my_pb * 16 < chunk_poles) {
                            const int dt_base = my_d_half * DT_HALF;
                            #pragma unroll
                            for (int dh = 0; dh < DT_HALF; ++dh) {
                                int col = (dt_base + dh) * 8 + tid4 * 2;
                                if (pid0 >= 0) {
                                    atomic_add_f32x2(
                                        &out_mp_head[static_cast<int64_t>(pid0) * D + col],
                                        mp_acc[dh][0] * out_scale, mp_acc[dh][1] * out_scale
                                    );
                                }
                                if (pid1 >= 0) {
                                    atomic_add_f32x2(
                                        &out_mp_head[static_cast<int64_t>(pid1) * D + col],
                                        mp_acc[dh][2] * out_scale, mp_acc[dh][3] * out_scale
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // STAGE B: 2-Stage `cp.async` Double-Buffered WHT + FP8 Fine-Brick Loop
    // ========================================================================
    if (num_active > 0) {
        constexpr uint32_t Q_FP8_BYTES    = BLOCK_M * D;
        constexpr int      Q_CPY_ITERS    = Q_FP8_BYTES / (MMA_THREADS * 16);
        constexpr uint32_t STAGE_SC_BYTES = BLOCK_N * sizeof(float);
        constexpr uint32_t MBAR_DQ_OFF    = 10u * TILE_FP8_BYTES + 1024u;
        constexpr int      NUM_BWD_WARPS  = MMA_THREADS / 32;

        const int32_t* act_list    = DENSE_MODE ? nullptr : (active_indices + row_idx * active_stride);
        const uint32_t smem_u32_0  = smem_u32_addr(dyn_smem);
        const uint32_t sv_u32_0    = smem_u32_0 + STAGES * TILE_FP8_BYTES;
        const uint32_t skt_u32_0   = sv_u32_0   + STAGES * TILE_FP8_BYTES;
        const uint32_t sq_u32      = skt_u32_0  + STAGES * TILE_FP8_BYTES;
        const uint32_t sdo_u32     = sq_u32     + Q_FP8_BYTES;
        float* smem_ksc_base       = reinterpret_cast<float*>(dyn_smem + 10u * TILE_FP8_BYTES);
        float* smem_vsc_base       = smem_ksc_base + STAGES * BLOCK_N;
        const uint32_t sksc_u32_0  = smem_u32_addr(smem_ksc_base);
        const uint32_t svsc_u32_0  = smem_u32_addr(smem_vsc_base);

        const uint8_t* q_sb_g  = Q_fp8_wht  + (row_idx * BLOCK_M) * D;
        const uint8_t* do_sb_g = dO_fp8_wht + (row_idx * BLOCK_M) * D;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (tid == 0) {
            uint32_t mq = smem_u32_addr(dyn_smem + MBAR_DQ_OFF);
            mbarrier_init_cta(mq,       1u);
            mbarrier_init_cta(mq + 8u,  1u);
            mbarrier_init_cta(mq + 16u, 1u);
            mbarrier_init_cta(mq + 24u, NUM_BWD_WARPS);
            mbarrier_init_cta(mq + 32u, NUM_BWD_WARPS);
        }
        __syncthreads();

        auto issue_tma_stage = [&](int step_idx, int stage_slot) {
            int64_t brk_id = DENSE_MODE
                ? static_cast<int64_t>(step_idx)
                : static_cast<int64_t>(__ldg(&act_list[step_idx]) & CAUSAL_BRK_ID_MASK);
            const int64_t full_brk = b_hkv * fine_kv_bricks + brk_id;
            tma_warp_issue_bwd_dq_fp8<TILE_FP8_BYTES, STAGE_SC_BYTES>(
                smem_u32_addr(dyn_smem + MBAR_DQ_OFF + 8u + static_cast<uint32_t>(stage_slot) * 8u),
                smem_u32_0 + stage_slot * TILE_FP8_BYTES, K_fp8_wht + full_brk * TILE_FP8_BYTES,
                sv_u32_0   + stage_slot * TILE_FP8_BYTES, V_fp8_wht + full_brk * TILE_FP8_BYTES,
                skt_u32_0  + stage_slot * TILE_FP8_BYTES, K_fp8_T   + full_brk * TILE_FP8_BYTES,
                sksc_u32_0 + stage_slot * STAGE_SC_BYTES, K_wht_sc  + full_brk * BLOCK_N,
                svsc_u32_0 + stage_slot * STAGE_SC_BYTES, V_wht_sc  + full_brk * BLOCK_N
            );
        };

        if (warp_id == 0) {
            if constexpr (!DENSE_MODE && USE_MULTIPOLE) {
                if (num_skipped > 0) {
                    fence_proxy_async_smem();
                }
            }
            asm volatile(
                "{\n"
                "  .reg .pred p_el;\n"
                "  elect.sync _|p_el, 0xffffffff;\n"
                "  @p_el mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %5;\n"
                "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%1], [%2], %6, [%0];\n"
                "  @p_el cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], %6, [%0];\n"
                "}\n"
                :: "r"(smem_u32_addr(dyn_smem + MBAR_DQ_OFF)),
                   "r"(sq_u32),  "l"(q_sb_g),
                   "r"(sdo_u32), "l"(do_sb_g),
                   "n"(2u * Q_FP8_BYTES), "n"(Q_FP8_BYTES)
                : "memory"
            );
            issue_tma_stage(0, 0);
            if (num_active > 1) {
                issue_tma_stage(1, 1);
            }
        }
        mbarrier_wait_parity_cta(smem_u32_addr(dyn_smem + MBAR_DQ_OFF), 0u);
#else
        #pragma unroll
        for (int c = 0; c < Q_CPY_ITERS; ++c) {
            int off16 = (c * MMA_THREADS + tid) * 16;
            cp_async_cg_16B(sq_u32  + off16, q_sb_g  + off16);
            cp_async_cg_16B(sdo_u32 + off16, do_sb_g + off16);
        }

        auto issue_stage_loads = [&](int step_idx, int stage_slot) {
            int64_t brk_id = DENSE_MODE
                ? static_cast<int64_t>(step_idx)
                : static_cast<int64_t>(__ldg(&act_list[step_idx]) & CAUSAL_BRK_ID_MASK);
            const int64_t full_brk = b_hkv * fine_kv_bricks + brk_id;
            const uint8_t* gkw  = K_fp8_wht + full_brk * TILE_FP8_BYTES;
            const uint8_t* gkt  = K_fp8_T   + full_brk * TILE_FP8_BYTES;
            const uint8_t* gvw  = V_fp8_wht + full_brk * TILE_FP8_BYTES;
            const float*   gksc = K_wht_sc  + full_brk * BLOCK_N;
            const float*   gvsc = V_wht_sc  + full_brk * BLOCK_N;

            uint32_t sk_base  = smem_u32_0 + stage_slot * TILE_FP8_BYTES;
            uint32_t sv_base  = sv_u32_0   + stage_slot * TILE_FP8_BYTES;
            uint32_t skt_base = skt_u32_0  + stage_slot * TILE_FP8_BYTES;

            #pragma unroll
            for (int c = 0; c < CPY_ITERS; ++c) {
                int off16 = (c * MMA_THREADS + tid) * 16;
                cp_async_cg_16B(sk_base  + off16, gkw + off16);
                cp_async_cg_16B(sv_base  + off16, gvw + off16);
                cp_async_cg_16B(skt_base + off16, gkt + off16);
            }
            if (tid < (BLOCK_N / 4)) {
                cp_async_cg_16B(sksc_u32_0 + (stage_slot * BLOCK_N + tid * 4) * 4, gksc + tid * 4);
                cp_async_cg_16B(svsc_u32_0 + (stage_slot * BLOCK_N + tid * 4) * 4, gvsc + tid * 4);
            }
        };

        issue_stage_loads(0, 0);
        cp_async_commit();
#endif

        const int q_ld_r = warp_id * MMA_WARP_M + (lane & 15);

        for (int step = 0; step < num_active; ++step) {
            int cur_stage = step & 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            const uint32_t cur_phase = static_cast<uint32_t>((step >> 1) & 1);
            mbarrier_wait_parity_cta(
                smem_u32_addr(dyn_smem + MBAR_DQ_OFF + 8u + static_cast<uint32_t>(cur_stage) * 8u),
                cur_phase
            );
#else
            if (step + 1 < num_active) {
                issue_stage_loads(step + 1, (step + 1) & 1);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
#endif

            int32_t cur_raw_act = DENSE_MODE ? 0 : __ldg(&act_list[step]);
            int64_t cur_brk = DENSE_MODE
                ? static_cast<int64_t>(step)
                : static_cast<int64_t>(cur_raw_act & CAUSAL_BRK_ID_MASK);
            int valid_n = DENSE_MODE
                ? static_cast<int>(max(int64_t(0), min(int64_t(BLOCK_N), static_cast<int64_t>(seq_len) - cur_brk * BLOCK_N)))
                : __ldg(&fine_brick_valid[cur_brk]);

            // Pre-pack all 32 (q_r0/q_r1 x 16 cols) mask bits into ONE `uint32_t` BEFORE `ds_f[4][8]` (32 regs) is live!
            uint32_t valid_pair_bits = 0xFFFFFFFFu;
            {
                bool do_mask = false;
                if constexpr (!DENSE_MODE) {
                    do_mask = (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0)
                           && ((cur_raw_act & CAUSAL_BRK_MASK_FLAG) != 0);
                }
                if (valid_n < BLOCK_N || do_mask) {
                    valid_pair_bits = 0u;
                    int32_t qb0 = 0, qb1 = 0;
                    const int32_t* k_lut = nullptr;
                    if constexpr (!DENSE_MODE) {
                        if (do_mask) {
                            const int32_t  b_idx_m  = cta_y / h_q_count;
                            const int64_t  m_glob_q = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
                            const int32_t* q_lut    = brick_to_seq + m_glob_q * BLOCK_M;
                            k_lut = brick_to_seq + cur_brk * BLOCK_N;
                            qb0 = masked_query_token_tag(__ldg(&q_lut[q_r0]), b_idx_m, causal_span, causal_prefix, causal_vid_end);
                            qb1 = masked_query_token_tag(__ldg(&q_lut[q_r1]), b_idx_m, causal_span, causal_prefix, causal_vid_end);
                        }
                    }
                    #pragma unroll 1
                    for (int nt = 0; nt < 8; ++nt) {
                        int c0 = nt * 8 + tid4 * 2;
                        bool ok0_r0 = (c0 < valid_n),     ok0_r1 = ok0_r0;
                        bool ok1_r0 = (c0 + 1 < valid_n), ok1_r1 = ok1_r0;
                        if constexpr (!DENSE_MODE) {
                            if (do_mask) {
                                const int32_t b_idx_m = cta_y / h_q_count;
                                int32_t kb0 = ok0_r0 ? masked_key_token_tag(__ldg(&k_lut[c0]),     b_idx_m, causal_span, causal_prefix, causal_vid_end) : 0;
                                int32_t kb1 = ok1_r0 ? masked_key_token_tag(__ldg(&k_lut[c0 + 1]), b_idx_m, causal_span, causal_prefix, causal_vid_end) : 0;
                                ok0_r0 = ok0_r0 && is_masked_pair_allowed(qb0, kb0, causal_span);
                                ok0_r1 = ok0_r1 && is_masked_pair_allowed(qb1, kb0, causal_span);
                                ok1_r0 = ok1_r0 && is_masked_pair_allowed(qb0, kb1, causal_span);
                                ok1_r1 = ok1_r1 && is_masked_pair_allowed(qb1, kb1, causal_span);
                            }
                        }
                        uint32_t b4 = (ok0_r0 ? 1u : 0u) | (ok1_r0 ? 2u : 0u) | (ok0_r1 ? 4u : 0u) | (ok1_r1 ? 8u : 0u);
                        valid_pair_bits |= (b4 << (nt * 4));
                    }
                }
            }

            uint32_t sk_stage  = smem_u32_0 + cur_stage * TILE_FP8_BYTES;
            uint32_t sv_stage  = sv_u32_0   + cur_stage * TILE_FP8_BYTES;
            uint32_t skt_stage = skt_u32_0  + cur_stage * TILE_FP8_BYTES;
            const float* ksc_cur = smem_ksc_base + cur_stage * BLOCK_N;
            const float* vsc_cur = smem_vsc_base + cur_stage * BLOCK_N;
            const float  kt_brk_sc = __ldg(&K_brk_sc[b_hkv * fine_kv_bricks + cur_brk]);

            // 1+2) Fused 4-wide `ldmatrix.x4` WHT-FP8 QMMA recomputation of P & dP -> dS
            float ds_f[4][8];
            float ds_max0 = 0.0f, ds_max1 = 0.0f;

            #pragma unroll
            for (int ks_n = 0; ks_n < 4; ++ks_n) {
                const int nt0 = 2 * ks_n;
                const int nt1 = 2 * ks_n + 1;
                float s0[4], s1[4];
                #pragma unroll
                for (int ks = 0; ks < KS_FP8_STEPS; ++ks) {
                    int qc_log = ks * 2 + (lane >> 4);
                    uint32_t qf[4];
                    ldmatrix_x4_b16(qf[0], qf[1], qf[2], qf[3], sq_u32 + q_ld_r * D + swizzle_k_col16<D>(q_ld_r, qc_log) * 16);
                    int r_x4     = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                    int phys_c16 = swizzle_k_col16<D>(r_x4, ks * 2 + ld_c1);
                    uint32_t kb0[2], kb1[2];
                    ldmatrix_x4_b16(kb0[0], kb0[1], kb1[0], kb1[1], sk_stage + r_x4 * D + phys_c16 * 16);
                    if (ks == 0) {
                        qk_mma_fp8_1tile_zero(s0, qf, kb0);
                        qk_mma_fp8_1tile_zero(s1, qf, kb1);
                    } else {
                        qk_mma_fp8_1tile_accum(s0, qf, kb0);
                        qk_mma_fp8_1tile_accum(s1, qf, kb1);
                    }
                }

                int col0_0 = nt0 * 8 + tid4 * 2;
                int col0_1 = nt1 * 8 + tid4 * 2;
                uint32_t vb8 = (valid_pair_bits >> (ks_n * 8));

                float2 ksc0 = *reinterpret_cast<const float2*>(&ksc_cur[col0_0]);
                float2 ksc1 = *reinterpret_cast<const float2*>(&ksc_cur[col0_1]);
                float q0_sm = q_sc0 * sm_log2;
                float q1_sm = q_sc1 * sm_log2;

                float p00 = (((vb8 & 0x01u) != 0u) && lse0_log2 < 1e25f) ? fast_exp2f(fminf(s0[0] * (q0_sm * ksc0.x) - lse0_log2, 0.0f)) : 0.0f;
                float p01 = (((vb8 & 0x02u) != 0u) && lse0_log2 < 1e25f) ? fast_exp2f(fminf(s0[1] * (q0_sm * ksc0.y) - lse0_log2, 0.0f)) : 0.0f;
                float p02 = (((vb8 & 0x04u) != 0u) && lse1_log2 < 1e25f) ? fast_exp2f(fminf(s0[2] * (q1_sm * ksc0.x) - lse1_log2, 0.0f)) : 0.0f;
                float p03 = (((vb8 & 0x08u) != 0u) && lse1_log2 < 1e25f) ? fast_exp2f(fminf(s0[3] * (q1_sm * ksc0.y) - lse1_log2, 0.0f)) : 0.0f;

                float p10 = (((vb8 & 0x10u) != 0u) && lse0_log2 < 1e25f) ? fast_exp2f(fminf(s1[0] * (q0_sm * ksc1.x) - lse0_log2, 0.0f)) : 0.0f;
                float p11 = (((vb8 & 0x20u) != 0u) && lse0_log2 < 1e25f) ? fast_exp2f(fminf(s1[1] * (q0_sm * ksc1.y) - lse0_log2, 0.0f)) : 0.0f;
                float p12 = (((vb8 & 0x40u) != 0u) && lse1_log2 < 1e25f) ? fast_exp2f(fminf(s1[2] * (q1_sm * ksc1.x) - lse1_log2, 0.0f)) : 0.0f;
                float p13 = (((vb8 & 0x80u) != 0u) && lse1_log2 < 1e25f) ? fast_exp2f(fminf(s1[3] * (q1_sm * ksc1.y) - lse1_log2, 0.0f)) : 0.0f;

                float dp0[4], dp1[4];
                #pragma unroll
                for (int ks = 0; ks < KS_FP8_STEPS; ++ks) {
                    int qc_log = ks * 2 + (lane >> 4);
                    uint32_t dof[4];
                    ldmatrix_x4_b16(dof[0], dof[1], dof[2], dof[3], sdo_u32 + q_ld_r * D + swizzle_k_col16<D>(q_ld_r, qc_log) * 16);
                    int r_x4     = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                    int phys_c16 = swizzle_k_col16<D>(r_x4, ks * 2 + ld_c1);
                    uint32_t vb0[2], vb1[2];
                    ldmatrix_x4_b16(vb0[0], vb0[1], vb1[0], vb1[1], sv_stage + r_x4 * D + phys_c16 * 16);
                    if (ks == 0) {
                        qk_mma_fp8_1tile_zero(dp0, dof, vb0);
                        qk_mma_fp8_1tile_zero(dp1, dof, vb1);
                    } else {
                        qk_mma_fp8_1tile_accum(dp0, dof, vb0);
                        qk_mma_fp8_1tile_accum(dp1, dof, vb1);
                    }
                }

                float2 vsc0 = *reinterpret_cast<const float2*>(&vsc_cur[col0_0]);
                float2 vsc1 = *reinterpret_cast<const float2*>(&vsc_cur[col0_1]);

                float ds00 = p00 * (dp0[0] * (do_sc0 * vsc0.x) - delta0);
                float ds01 = p01 * (dp0[1] * (do_sc0 * vsc0.y) - delta0);
                float ds10 = p10 * (dp1[0] * (do_sc0 * vsc1.x) - delta0);
                float ds11 = p11 * (dp1[1] * (do_sc0 * vsc1.y) - delta0);

                float ds02 = p02 * (dp0[2] * (do_sc1 * vsc0.x) - delta1);
                float ds03 = p03 * (dp0[3] * (do_sc1 * vsc0.y) - delta1);
                float ds12 = p12 * (dp1[2] * (do_sc1 * vsc1.x) - delta1);
                float ds13 = p13 * (dp1[3] * (do_sc1 * vsc1.y) - delta1);

                ds_f[ks_n][0] = ds00; ds_f[ks_n][1] = ds01; ds_f[ks_n][2] = ds10; ds_f[ks_n][3] = ds11;
                ds_f[ks_n][4] = ds02; ds_f[ks_n][5] = ds03; ds_f[ks_n][6] = ds12; ds_f[ks_n][7] = ds13;

                ds_max0 = fmaxf(ds_max0, fmaxf(fmaxf(fabsf(ds00), fabsf(ds01)), fmaxf(fabsf(ds10), fabsf(ds11))));
                ds_max1 = fmaxf(ds_max1, fmaxf(fmaxf(fabsf(ds02), fabsf(ds03)), fmaxf(fabsf(ds12), fabsf(ds13))));
            }

            // 3) Per-(row, brick) dynamic E4M3 quantization + 4-tile interleaved `dS @ K_T` QMMA
            ds_max0 = fmaxf(ds_max0, __shfl_xor_sync(0xffffffffu, ds_max0, 1));
            ds_max0 = fmaxf(ds_max0, __shfl_xor_sync(0xffffffffu, ds_max0, 2));
            ds_max1 = fmaxf(ds_max1, __shfl_xor_sync(0xffffffffu, ds_max1, 1));
            ds_max1 = fmaxf(ds_max1, __shfl_xor_sync(0xffffffffu, ds_max1, 2));

            if (__any_sync(0xffffffffu, ((ds_max0 > 1e-35f) || (ds_max1 > 1e-35f)) && (kt_brk_sc > 1e-35f))) {
                float inv_sc0 = (ds_max0 > 1e-35f) ? (FP8_BWD_MAX_SCALE / ds_max0) : 0.0f;
                float inv_sc1 = (ds_max1 > 1e-35f) ? (FP8_BWD_MAX_SCALE / ds_max1) : 0.0f;
                float eff_sc0 = (ds_max0 > 1e-35f) ? ((ds_max0 * (1.0f / FP8_BWD_MAX_SCALE)) * kt_brk_sc) : 0.0f;
                float eff_sc1 = (ds_max1 > 1e-35f) ? ((ds_max1 * (1.0f / FP8_BWD_MAX_SCALE)) * kt_brk_sc) : 0.0f;

                uint32_t ds_fp8[2][4];
                #pragma unroll
                for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                    int k0 = ks_pv * 2, k1 = ks_pv * 2 + 1;
                    ds_fp8[ks_pv][0] = pack_f32x4_to_e4m3x4(ds_f[k0][0] * inv_sc0, ds_f[k0][1] * inv_sc0, ds_f[k0][2] * inv_sc0, ds_f[k0][3] * inv_sc0);
                    ds_fp8[ks_pv][1] = pack_f32x4_to_e4m3x4(ds_f[k0][4] * inv_sc1, ds_f[k0][5] * inv_sc1, ds_f[k0][6] * inv_sc1, ds_f[k0][7] * inv_sc1);
                    ds_fp8[ks_pv][2] = pack_f32x4_to_e4m3x4(ds_f[k1][0] * inv_sc0, ds_f[k1][1] * inv_sc0, ds_f[k1][2] * inv_sc0, ds_f[k1][3] * inv_sc0);
                    ds_fp8[ks_pv][3] = pack_f32x4_to_e4m3x4(ds_f[k1][4] * inv_sc1, ds_f[k1][5] * inv_sc1, ds_f[k1][6] * inv_sc1, ds_f[k1][7] * inv_sc1);
                }

                #pragma unroll
                for (int dg = 0; dg < DT_TILES / 4; ++dg) {
                    float tmp[4][4];
                    #pragma unroll
                    for (int di = 0; di < 4; ++di) {
                        int dt = dg * 4 + di;
                        int tr = dt * 8 + ld_r8;
                        uint32_t kt0[2], kt1[2];
                        ldmatrix_x4_b16(kt0[0], kt0[1], kt1[0], kt1[1], skt_stage + tr * 64 + swizzle_64B_col16(tr, lane >> 3) * 16);
                        bwd_fp8_mma_brick_1tile_zero(tmp[di], ds_fp8[0], ds_fp8[1], kt0, kt1);
                    }
                    #pragma unroll
                    for (int di = 0; di < 4; ++di) {
                        int dt = dg * 4 + di;
                        dq_acc[dt][0] += tmp[di][0] * eff_sc0;
                        dq_acc[dt][1] += tmp[di][1] * eff_sc0;
                        dq_acc[dt][2] += tmp[di][2] * eff_sc1;
                        dq_acc[dt][3] += tmp[di][3] * eff_sc1;
                    }
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            __syncwarp();
            fence_proxy_async_smem();
            if (lane == 0) {
                mbarrier_arrive_cta(smem_u32_addr(dyn_smem + MBAR_DQ_OFF + 24u + static_cast<uint32_t>(cur_stage) * 8u));
            }
            if (step + 2 < num_active && warp_id == 0) {
                mbarrier_wait_parity_cta(
                    smem_u32_addr(dyn_smem + MBAR_DQ_OFF + 24u + static_cast<uint32_t>(cur_stage) * 8u),
                    cur_phase
                );
                issue_tma_stage(step + 2, cur_stage);
            }
#else
            __syncthreads();
#endif
        }
    }

    // ========================================================================
    // STAGE C: Inverse WHT_D (`H_D^2 == I_D`) * `sm_scale`, Inverse RoPE, & Scatter
    // ========================================================================
    apply_wht_mma_acc_inplace<D>(dq_acc, tid4, sm_scale);

    const int64_t m_global  = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
    const int64_t b_hq_c    = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx     = b_hq_c / h_q_count;
    const int64_t h_q       = b_hq_c % h_q_count;
    const int32_t* sb_q_lut = DENSE_MODE ? nullptr : (brick_to_seq + m_global * BLOCK_M);

    int32_t s0 = DENSE_MODE ? static_cast<int32_t>(m_global * BLOCK_M + q_r0) : __ldg(&sb_q_lut[q_r0]);
    int32_t s1 = DENSE_MODE ? static_cast<int32_t>(m_global * BLOCK_M + q_r1) : __ldg(&sb_q_lut[q_r1]);

    const bool v0_pri = (s0 >= 0 && s0 < out_seq_len);
    const bool v1_pri = (s1 >= 0 && s1 < out_seq_len);
    const int32_t aux_s0 = s0 - out_seq_len;
    const int32_t aux_s1 = s1 - out_seq_len;
    const bool v0_aux = (!v0_pri && dq_aux_nhd != nullptr && s0 >= 0 && s0 < seq_len && aux_s0 >= 0 && aux_s0 < aux_seq_len);
    const bool v1_aux = (!v1_pri && dq_aux_nhd != nullptr && s1 >= 0 && s1 < seq_len && aux_s1 >= 0 && aux_s1 < aux_seq_len);

    if (rope_mode != ROPE_NONE && cos_sin_q != nullptr) {
        const float* cs0 = (v0_pri || v0_aux)
            ? resolve_rope_cs_row<D>(cos_sin_q, b_idx, s0, h_q, seq_len,
                                     b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start)
            : nullptr;
        const float* cs1 = (v1_pri || v1_aux)
            ? resolve_rope_cs_row<D>(cos_sin_q, b_idx, s1, h_q, seq_len,
                                     b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start)
            : nullptr;

        if (rope_mode == ROPE_SPLIT_HALF) {
            constexpr int HALF_DT = DT_TILES / 2;
            #pragma unroll
            for (int dt = 0; dt < HALF_DT; ++dt) {
                int col = dt * 8 + tid4 * 2;
                if (cs0 != nullptr) {
                    float2 c = *reinterpret_cast<const float2*>(&cs0[col]);
                    float2 s = *reinterpret_cast<const float2*>(&cs0[col + D / 2]);
                    float x0 = dq_acc[dt][0],           y0 = dq_acc[dt + HALF_DT][0];
                    float x1 = dq_acc[dt][1],           y1 = dq_acc[dt + HALF_DT][1];
                    dq_acc[dt][0]           =  c.x * x0 + s.x * y0;
                    dq_acc[dt + HALF_DT][0] = -s.x * x0 + c.x * y0;
                    dq_acc[dt][1]           =  c.y * x1 + s.y * y1;
                    dq_acc[dt + HALF_DT][1] = -s.y * x1 + c.y * y1;
                }
                if (cs1 != nullptr) {
                    float2 c = *reinterpret_cast<const float2*>(&cs1[col]);
                    float2 s = *reinterpret_cast<const float2*>(&cs1[col + D / 2]);
                    float x0 = dq_acc[dt][2],           y0 = dq_acc[dt + HALF_DT][2];
                    float x1 = dq_acc[dt][3],           y1 = dq_acc[dt + HALF_DT][3];
                    dq_acc[dt][2]           =  c.x * x0 + s.x * y0;
                    dq_acc[dt + HALF_DT][2] = -s.x * x0 + c.x * y0;
                    dq_acc[dt][3]           =  c.y * x1 + s.y * y1;
                    dq_acc[dt + HALF_DT][3] = -s.y * x1 + c.y * y1;
                }
            }
        } else if (rope_mode == ROPE_SPLIT_PARTIAL_96) {
            if constexpr (D == 128) {
                #pragma unroll
                for (int dt = 0; dt < 6; ++dt) {
                    int col = dt * 8 + tid4 * 2;
                    if (cs0 != nullptr) {
                        float2 c = *reinterpret_cast<const float2*>(&cs0[col]);
                        float2 s = *reinterpret_cast<const float2*>(&cs0[col + 48]);
                        float x0 = dq_acc[dt][0],     y0 = dq_acc[dt + 6][0];
                        float x1 = dq_acc[dt][1],     y1 = dq_acc[dt + 6][1];
                        dq_acc[dt][0]     =  c.x * x0 + s.x * y0;
                        dq_acc[dt + 6][0] = -s.x * x0 + c.x * y0;
                        dq_acc[dt][1]     =  c.y * x1 + s.y * y1;
                        dq_acc[dt + 6][1] = -s.y * x1 + c.y * y1;
                    }
                    if (cs1 != nullptr) {
                        float2 c = *reinterpret_cast<const float2*>(&cs1[col]);
                        float2 s = *reinterpret_cast<const float2*>(&cs1[col + 48]);
                        float x0 = dq_acc[dt][2],     y0 = dq_acc[dt + 6][2];
                        float x1 = dq_acc[dt][3],     y1 = dq_acc[dt + 6][3];
                        dq_acc[dt][2]     =  c.x * x0 + s.x * y0;
                        dq_acc[dt + 6][2] = -s.x * x0 + c.x * y0;
                        dq_acc[dt][3]     =  c.y * x1 + s.y * y1;
                        dq_acc[dt + 6][3] = -s.y * x1 + c.y * y1;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < DT_TILES; ++dt) {
                int col = dt * 8 + tid4 * 2;
                if (cs0 != nullptr) {
                    float2 cs = *reinterpret_cast<const float2*>(&cs0[col]);
                    float xe = dq_acc[dt][0], xo = dq_acc[dt][1];
                    dq_acc[dt][0] =  cs.x * xe + cs.y * xo;
                    dq_acc[dt][1] = -cs.y * xe + cs.x * xo;
                }
                if (cs1 != nullptr) {
                    float2 cs = *reinterpret_cast<const float2*>(&cs1[col]);
                    float xe = dq_acc[dt][2], xo = dq_acc[dt][3];
                    dq_acc[dt][2] =  cs.x * xe + cs.y * xo;
                    dq_acc[dt][3] = -cs.y * xe + cs.x * xo;
                }
            }
        }
    }

    data_t* out_row0 = v0_pri
        ? (dq_pri_nhd + ((b_idx * out_seq_len + s0) * h_q_stride + h_q) * D)
        : (v0_aux ? (dq_aux_nhd + ((b_idx * aux_seq_len + aux_s0) * h_q_stride + h_q) * D) : nullptr);
    data_t* out_row1 = v1_pri
        ? (dq_pri_nhd + ((b_idx * out_seq_len + s1) * h_q_stride + h_q) * D)
        : (v1_aux ? (dq_aux_nhd + ((b_idx * aux_seq_len + aux_s1) * h_q_stride + h_q) * D) : nullptr);

    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        int col = dt * 8 + tid4 * 2;
        if (out_row0 != nullptr) {
            store_u32_streaming(out_row0 + col, pack_f32x2_to_t2<data_t>(dq_acc[dt][0], dq_acc[dt][1]));
        }
        if (out_row1 != nullptr) {
            store_u32_streaming(out_row1 + col, pack_f32x2_to_t2<data_t>(dq_acc[dt][2], dq_acc[dt][3]));
        }
    }
}

} // namespace ray_attn
