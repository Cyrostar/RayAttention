#pragma once

// ============================================================================
// Query-Parallel Exact BF16/FP16 -> FP32 Backward `dQ` + Multipole `(dK_mp, dV_mp)`
//   - Stage A: Evaluates skipped Tier-1 / Tier-2 multipole poles and atomically
//              accumulates far-field `(dK_mp_f32, dV_mp_f32)` via inline PTX red.v2.
//   - Stage B: Streams active 64-token KV bricks (`S = Q @ K^T`, `dP = dO @ V^T`,
//              `dQ += dS @ K`) across 8 warps (1 m16 query tile per warp).
//   - Stage C: Applies optional inverse RoPE and scatters `dQ` to primary/aux NHD.
// ============================================================================
#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"

namespace ray_attn {

template <typename data_t, int D, bool DENSE_MODE, bool USE_MULTIPOLE>
__global__ __launch_bounds__(MMA_THREADS, 1) void ray_attn_bwd_dq_kernel(
    const data_t* __restrict__ Q_sb,              // [B * H_q, m_sb_win_count, 128, D]
    const data_t* __restrict__ dO_sb,             // [B * H_q, m_sb_win_count, 128, D]
    const float* __restrict__ lse_sb,             // [B * H_q, m_sb_win_count, 128]
    const float* __restrict__ delta_sb,           // [B * H_q, m_sb_win_count, 128]
    const data_t* __restrict__ K_brk,             // [B * H_kv, fine_kv_bricks, 64, D]
    const data_t* __restrict__ V_brk,             // [B * H_kv, fine_kv_bricks, 64, D]
    const data_t* __restrict__ K_mp_t,            // [B * H_kv, mp_stride_bricks * 4, D]
    const data_t* __restrict__ V_mp_t,            // [B * H_kv, mp_stride_bricks * 4, D]
    const float* __restrict__ mp_log2w,           // [B * H_kv, mp_stride_bricks * 4]
    const int32_t* __restrict__ brick_to_seq,     // [num_kv_bricks * 64]
    const int32_t* __restrict__ fine_brick_valid, // [fine_kv_bricks]
    const int32_t* __restrict__ active_indices,   // [B * H_q, m_sb_win_count, active_stride]
    const int32_t* __restrict__ skipped_indices,  // [B * H_q, m_sb_win_count, skipped_stride]
    const int4* __restrict__ brick_counts,        // [B * H_q, m_sb_win_count]
    const float* __restrict__ cos_sin_q,          // optional [B_r, S_r, H_qr, D] (for fused inverse RoPE)
    data_t* __restrict__ dq_pri_nhd,              // [B, out_seq_len, H_q_stride, D]
    data_t* __restrict__ dq_aux_nhd,              // optional MMDiT txt [B, aux_seq_len, H_q_stride, D]
    float* __restrict__ dK_mp_f32,                // optional [B * H_kv, mp_stride_bricks * 4, D]
    float* __restrict__ dV_mp_f32,                // optional [B * H_kv, mp_stride_bricks * 4, D]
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
    static_assert(D == 64 || D == 128, "Ray Attention backward dQ supports D=64 or D=128");
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int STAGES        = 2;
    constexpr int STAGE_BYTES   = BLOCK_N * D * 2;                     // 16,384 B (D=128) | 8,192 B (D=64)
    constexpr int KS_D_STEPS    = D / 16;                              // 8 (D=128)        | 4 (D=64)
    constexpr int DT_TILES      = D / 8;                               // 16 (D=128)       | 8 (D=64)
    constexpr int ROW_U32_STR   = D / 2;                               // 64 (D=128)       | 32 (D=64)
    constexpr int ROW_CHUNKS8   = D / 8;                               // 16 (D=128)       | 8 (D=64)
    constexpr int CPY_ITERS     = STAGE_BYTES / (MMA_THREADS * 16);    // 4 (D=128)        | 2 (D=64)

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

    const float sm_log2    = sm_scale * LOG2E_F32;
    const float lse0_log2  = __ldg(&lse_sb[row_idx * BLOCK_M + q_r0]) * LOG2E_F32;
    const float lse1_log2  = __ldg(&lse_sb[row_idx * BLOCK_M + q_r1]) * LOG2E_F32;
    const float delta0     = __ldg(&delta_sb[row_idx * BLOCK_M + q_r0]);
    const float delta1     = __ldg(&delta_sb[row_idx * BLOCK_M + q_r1]);

    float dq_acc[DT_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f;
        dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
    }

    // ========================================================================
    // STAGE A: Unified 2-Tier Multipole Backward (`dQ_mp` + `dK_mp` + `dV_mp`)
    //   `q_frag` & `do_frag` (64 regs) are deliberately loaded AFTER Stage A so
    //   Stage A has ~64 extra registers of headroom and 0 B stack / 0 B spills!
    // ========================================================================
    if constexpr (!DENSE_MODE && USE_MULTIPOLE) {
        if (num_skipped > 0) {
            constexpr int META_OFFSET = (D == 128) ? (2 * STAGES * STAGE_BYTES) : (2 * STAGE_BYTES + 32768);
            data_t*  mp_k_smem    = reinterpret_cast<data_t*>(dyn_smem);
            data_t*  mp_v_smem    = reinterpret_cast<data_t*>(dyn_smem + STAGE_BYTES);
            float*   smem_log2w   = reinterpret_cast<float*>(dyn_smem + META_OFFSET);
            int32_t* smem_pole_id = reinterpret_cast<int32_t*>(smem_log2w + BLOCK_N);

            const int64_t   total_poles = static_cast<int64_t>(mp_stride_bricks) * 4;
            const int32_t*  skp_list    = skipped_indices + row_idx * skipped_stride;
            const data_t*   k_mp_head   = K_mp_t   + b_hkv * total_poles * D;
            const data_t*   v_mp_head   = V_mp_t   + b_hkv * total_poles * D;
            const float*    w_mp_head   = mp_log2w + b_hkv * total_poles;
            const uint32_t* q_sb_u32    = reinterpret_cast<const uint32_t*>(Q_sb  + (row_idx * BLOCK_M) * D);
            const uint32_t* do_sb_u32   = reinterpret_cast<const uint32_t*>(dO_sb + (row_idx * BLOCK_M) * D);
            const bool      accum_mp    = (dK_mp_f32 != nullptr && dV_mp_f32 != nullptr);

            uint32_t sk0 = smem_u32_addr(mp_k_smem);
            uint32_t sv0 = smem_u32_addr(mp_v_smem);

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

                #pragma unroll
                for (int c = 0; c < CPY_ITERS; ++c) {
                    int idx       = c * MMA_THREADS + tid;
                    int pole_col  = idx / ROW_CHUNKS8;
                    int c8_log    = idx & (ROW_CHUNKS8 - 1);
                    int c8_phys   = swizzle_b16_col8(pole_col, c8_log);

                    uint4 kv16 = make_uint4(0, 0, 0, 0);
                    uint4 vv16 = make_uint4(0, 0, 0, 0);
                    if (pole_col < chunk_poles) {
                        int32_t brk_id  = __ldg(&skp_list[skp_base + (pole_col >> 2)]);
                        int64_t pole_id = static_cast<int64_t>(brk_id) * 4 + (pole_col & 3);
                        kv16 = __ldg(reinterpret_cast<const uint4*>(k_mp_head + pole_id * D + c8_log * 8));
                        vv16 = __ldg(reinterpret_cast<const uint4*>(v_mp_head + pole_id * D + c8_log * 8));
                    }
                    *reinterpret_cast<uint4*>(mp_k_smem + pole_col * D + c8_phys * 8) = kv16;
                    *reinterpret_cast<uint4*>(mp_v_smem + pole_col * D + c8_phys * 8) = vv16;
                }
                __syncthreads();

                data_t*   wx_smem   = reinterpret_cast<data_t*>(dyn_smem + warp_id * (16 * D * 2));
                uint32_t* wm_p_u32  = reinterpret_cast<uint32_t*>(dyn_smem + 2 * STAGE_BYTES + warp_id * 2048);
                uint32_t* wm_ds_u32 = reinterpret_cast<uint32_t*>(dyn_smem + 2 * STAGE_BYTES + 16384 + warp_id * 2048);

                // 1+2) Fused 4-wide `ldmatrix.x4` P_mp & dP_mp -> pack dS_mp (and stream P_w & dS_w to SMEM)
                uint32_t ds_mp_frag[4][4];
                #pragma unroll
                for (int ks_n = 0; ks_n < 4; ++ks_n) {
                    const int nt0 = 2 * ks_n;
                    const int nt1 = 2 * ks_n + 1;
                    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int ks = 0; ks < KS_D_STEPS; ++ks) {
                        int c_u32 = ks * 8 + tid4;
                        uint32_t q_ks[4] = {
                            __ldg(&q_sb_u32[q_r0 * ROW_U32_STR + c_u32]),
                            __ldg(&q_sb_u32[q_r1 * ROW_U32_STR + c_u32]),
                            __ldg(&q_sb_u32[q_r0 * ROW_U32_STR + c_u32 + 4]),
                            __ldg(&q_sb_u32[q_r1 * ROW_U32_STR + c_u32 + 4])
                        };
                        int r_x4   = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                        int phys_r = swizzle_b16_col8(r_x4, ks * 2 + ld_c1);
                        uint32_t kb0[2], kb1[2];
                        ldmatrix_x4_b16(kb0[0], kb0[1], kb1[0], kb1[1], sk0 + (r_x4 * D + phys_r * 8) * 2);
                        mma_m16n8k16_t_f32<data_t>(s0, q_ks, kb0, s0);
                        mma_m16n8k16_t_f32<data_t>(s1, q_ks, kb1, s1);
                    }

                    // Issue independent `dO @ V^T` HMMA BEFORE `exp2(S - LSE)` SFU so `MUFU.EX2`
                    // executes concurrently with `dO @ V^T` Tensor-Core math!
                    float dp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float dp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int ks = 0; ks < KS_D_STEPS; ++ks) {
                        int c_u32 = ks * 8 + tid4;
                        uint32_t do_ks[4] = {
                            __ldg(&do_sb_u32[q_r0 * ROW_U32_STR + c_u32]),
                            __ldg(&do_sb_u32[q_r1 * ROW_U32_STR + c_u32]),
                            __ldg(&do_sb_u32[q_r0 * ROW_U32_STR + c_u32 + 4]),
                            __ldg(&do_sb_u32[q_r1 * ROW_U32_STR + c_u32 + 4])
                        };
                        int r_x4   = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                        int phys_r = swizzle_b16_col8(r_x4, ks * 2 + ld_c1);
                        uint32_t vb0[2], vb1[2];
                        ldmatrix_x4_b16(vb0[0], vb0[1], vb1[0], vb1[1], sv0 + (r_x4 * D + phys_r * 8) * 2);
                        mma_m16n8k16_t_f32<data_t>(dp0, do_ks, vb0, dp0);
                        mma_m16n8k16_t_f32<data_t>(dp1, do_ks, vb1, dp1);
                    }

                    float lse0_bar = lse0_log2;
                    float lse1_bar = lse1_log2;
                    asm volatile("" : "+f"(lse0_bar), "+f"(lse1_bar));

                    int col0_0 = nt0 * 8 + tid4 * 2;
                    int col0_1 = nt1 * 8 + tid4 * 2;
                    float l2w00 = smem_log2w[col0_0];
                    float l2w01 = smem_log2w[col0_0 + 1];
                    float l2w10 = smem_log2w[col0_1];
                    float l2w11 = smem_log2w[col0_1 + 1];

                    float p00 = (l2w00 > -1e20f) ? fast_exp2f(s0[0] * sm_log2 + l2w00 - lse0_bar) : 0.0f;
                    float p01 = (l2w01 > -1e20f) ? fast_exp2f(s0[1] * sm_log2 + l2w01 - lse0_bar) : 0.0f;
                    float p02 = (l2w00 > -1e20f) ? fast_exp2f(s0[2] * sm_log2 + l2w00 - lse1_bar) : 0.0f;
                    float p03 = (l2w01 > -1e20f) ? fast_exp2f(s0[3] * sm_log2 + l2w01 - lse1_bar) : 0.0f;

                    float p10 = (l2w10 > -1e20f) ? fast_exp2f(s1[0] * sm_log2 + l2w10 - lse0_bar) : 0.0f;
                    float p11 = (l2w11 > -1e20f) ? fast_exp2f(s1[1] * sm_log2 + l2w11 - lse0_bar) : 0.0f;
                    float p12 = (l2w10 > -1e20f) ? fast_exp2f(s1[2] * sm_log2 + l2w10 - lse1_bar) : 0.0f;
                    float p13 = (l2w11 > -1e20f) ? fast_exp2f(s1[3] * sm_log2 + l2w11 - lse1_bar) : 0.0f;

                    ds_mp_frag[ks_n][0] = pack_f32x2_to_t2<data_t>(p00 * (dp0[0] - delta0), p01 * (dp0[1] - delta0));
                    ds_mp_frag[ks_n][1] = pack_f32x2_to_t2<data_t>(p02 * (dp0[2] - delta1), p03 * (dp0[3] - delta1));
                    ds_mp_frag[ks_n][2] = pack_f32x2_to_t2<data_t>(p10 * (dp1[0] - delta0), p11 * (dp1[1] - delta0));
                    ds_mp_frag[ks_n][3] = pack_f32x2_to_t2<data_t>(p12 * (dp1[2] - delta1), p13 * (dp1[3] - delta1));

                    if (accum_mp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                        int mat_id      = lane >> 3;
                        int st_r        = ((mat_id & 1) * 8) + ld_r8;
                        int st_c8       = swizzle_b16_col8(st_r, nt0 + (mat_id >> 1));
                        uint32_t st_off = static_cast<uint32_t>((st_r * 64 + st_c8 * 8) * 2);
                        stmatrix_x4_b16(
                            smem_u32_addr(wm_p_u32) + st_off,
                            pack_f32x2_to_t2<data_t>(p00, p01),
                            pack_f32x2_to_t2<data_t>(p02, p03),
                            pack_f32x2_to_t2<data_t>(p10, p11),
                            pack_f32x2_to_t2<data_t>(p12, p13)
                        );
                        stmatrix_x4_b16(
                            smem_u32_addr(wm_ds_u32) + st_off,
                            ds_mp_frag[ks_n][0], ds_mp_frag[ks_n][1],
                            ds_mp_frag[ks_n][2], ds_mp_frag[ks_n][3]
                        );
#else
                        int c0_r0 = swizzle_b16_col8(group_id,     nt0);
                        int c0_r1 = swizzle_b16_col8(group_id + 8, nt0);
                        int c1_r0 = swizzle_b16_col8(group_id,     nt1);
                        int c1_r1 = swizzle_b16_col8(group_id + 8, nt1);
                        wm_p_u32[group_id       * 32 + c0_r0 * 4 + tid4] = pack_f32x2_to_t2<data_t>(p00, p01);
                        wm_p_u32[(group_id + 8) * 32 + c0_r1 * 4 + tid4] = pack_f32x2_to_t2<data_t>(p02, p03);
                        wm_p_u32[group_id       * 32 + c1_r0 * 4 + tid4] = pack_f32x2_to_t2<data_t>(p10, p11);
                        wm_p_u32[(group_id + 8) * 32 + c1_r1 * 4 + tid4] = pack_f32x2_to_t2<data_t>(p12, p13);

                        wm_ds_u32[group_id       * 32 + c0_r0 * 4 + tid4] = ds_mp_frag[ks_n][0];
                        wm_ds_u32[(group_id + 8) * 32 + c0_r1 * 4 + tid4] = ds_mp_frag[ks_n][1];
                        wm_ds_u32[group_id       * 32 + c1_r0 * 4 + tid4] = ds_mp_frag[ks_n][2];
                        wm_ds_u32[(group_id + 8) * 32 + c1_r1 * 4 + tid4] = ds_mp_frag[ks_n][3];
#endif
                    }
                }

                // 3) Accumulate `dq_acc += dS_mp @ K_mp` via `ldmatrix.x2.trans` (saves 16 prefetched regs -> 0 B spills)
                #pragma unroll
                for (int ks_n = 0; ks_n < 4; ++ks_n) {
                    int kr = ks_n * 16 + ld_c1 * 8 + ld_r8;
                    #pragma unroll
                    for (int dt = 0; dt < DT_TILES; ++dt) {
                        int phys_c8 = swizzle_b16_col8(kr, dt);
                        uint32_t kt_frag[2];
                        ldmatrix_x2_trans_b16(kt_frag[0], kt_frag[1], sk0 + (kr * D + phys_c8 * 8) * 2);
                        mma_m16n8k16_t_f32<data_t>(dq_acc[dt], ds_mp_frag[ks_n], kt_frag, dq_acc[dt]);
                    }
                }
                __syncthreads();

                // 4) CTA-Cooperative Multipole Gradients (`[64 poles, D] = [64, 128] @ [128, D]` -> 1x float2 atomicAdd/CTA!)
                if (accum_mp) {
                    constexpr int DT_HALF            = DT_TILES / 2;              // 8 (D=128) | 4 (D=64)
                    constexpr int DT_QUARTER         = DT_TILES / 4;              // 4 (D=128) | 2 (D=64) -> 16 regs!
                    constexpr int WX_CHUNKS_PER_LANE = (16 * ROW_CHUNKS8) / 32;   // 8 (D=128) | 4 (D=64)

                    uint32_t wx_cta_addr    = smem_u32_addr(dyn_smem);
                    uint32_t wm_p_cta_addr  = smem_u32_addr(dyn_smem + 2 * STAGE_BYTES);
                    uint32_t wm_ds_cta_addr = smem_u32_addr(dyn_smem + 2 * STAGE_BYTES + 16384);

                    const int mat_id    = lane >> 3;
                    const int mr        = ((mat_id >> 1) * 8) + ld_r8;
                    const int xr        = ld_c1 * 8 + ld_r8;
                    const int my_pb     = warp_id >> 1;      // 0..3 -> 16 poles per warp pair
                    const int my_d_half = warp_id & 1;       // 0..1 -> D/2 channels per warp

                    for (int pass = 0; pass < 2; ++pass) {
                        const data_t* src_w = ((pass == 0) ? dO_sb : Q_sb) + (row_idx * BLOCK_M + warp_id * 16) * D;
                        #pragma unroll
                        for (int i = 0; i < WX_CHUNKS_PER_LANE; ++i) {
                            int idx     = i * 32 + lane;
                            int r       = idx / ROW_CHUNKS8;
                            int c8_log  = idx & (ROW_CHUNKS8 - 1);
                            int c8_phys = swizzle_b16_col8(r, c8_log);
                            *reinterpret_cast<uint4*>(wx_smem + r * D + c8_phys * 8) =
                                __ldg(reinterpret_cast<const uint4*>(src_w + r * D + c8_log * 8));
                        }
                        __syncthreads();

                        if (my_pb * 16 < chunk_poles) {
                            uint32_t wm_cur_cta  = (pass == 0) ? wm_p_cta_addr : wm_ds_cta_addr;
                            int      mc8_phys    = swizzle_b16_col8(mr, 2 * my_pb + (mat_id & 1));
                            int      pr0         = my_pb * 16 + group_id;
                            int      pr1         = pr0 + 8;
                            int32_t  pid0        = (pr0 < chunk_poles) ? smem_pole_id[pr0] : -1;
                            int32_t  pid1        = (pr1 < chunk_poles) ? smem_pole_id[pr1] : -1;
                            float*   out_mp_head = ((pass == 0) ? dV_mp_f32 : dK_mp_f32) + b_hkv * total_poles * D;
                            float    out_scale   = (pass == 0) ? 1.0f : sm_scale;

                            #pragma unroll 1
                            for (int d_sub = 0; d_sub < 2; ++d_sub) {
                                const int dt_base = my_d_half * DT_HALF + d_sub * DT_QUARTER;
                                float mp_acc[DT_QUARTER][4];
                                #pragma unroll
                                for (int dh = 0; dh < DT_QUARTER; ++dh) {
                                    mp_acc[dh][0] = 0.0f; mp_acc[dh][1] = 0.0f;
                                    mp_acc[dh][2] = 0.0f; mp_acc[dh][3] = 0.0f;
                                }

                                #pragma unroll 1
                                for (int kw = 0; kw < 8; ++kw) {
                                    uint32_t a_mp[4];
                                    ldmatrix_x4_trans_b16(
                                        a_mp[0], a_mp[1], a_mp[2], a_mp[3],
                                        wm_cur_cta + kw * 2048 + (mr * 64 + mc8_phys * 8) * 2
                                    );
                                    uint32_t wx_kw = wx_cta_addr + kw * (16 * D * 2);

                                    #pragma unroll
                                    for (int dhp = 0; dhp < DT_QUARTER / 2; ++dhp) {
                                        int dt_col = dt_base + 2 * dhp + (lane >> 4);
                                        uint32_t b0[2], b1[2];
                                        ldmatrix_x4_trans_b16(
                                            b0[0], b0[1], b1[0], b1[1],
                                            wx_kw + (xr * D + swizzle_b16_col8(xr, dt_col) * 8) * 2
                                        );
                                        mma_m16n8k16_t_f32<data_t>(mp_acc[2 * dhp],     a_mp, b0, mp_acc[2 * dhp]);
                                        mma_m16n8k16_t_f32<data_t>(mp_acc[2 * dhp + 1], a_mp, b1, mp_acc[2 * dhp + 1]);
                                    }
                                }

                                #pragma unroll
                                for (int dh = 0; dh < DT_QUARTER; ++dh) {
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
                        __syncthreads();
                    }
                }
            }
        }
    }

    // ========================================================================
    // STAGE B: 2-Stage `cp.async` Double-Buffered Fine-Brick Tensor-Core Loop
    // ========================================================================
    if (num_active > 0) {
        int32_t qb0 = 0, qb1 = 0;
        if constexpr (!DENSE_MODE) {
            if (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0) {
                const int32_t  b_idx_m  = cta_y / h_q_count;
                const int64_t  m_glob_q = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
                const int32_t* q_lut    = brick_to_seq + m_glob_q * BLOCK_M;
                qb0 = masked_query_token_tag(__ldg(&q_lut[q_r0]), b_idx_m, causal_span, causal_prefix, causal_vid_end);
                qb1 = masked_query_token_tag(__ldg(&q_lut[q_r1]), b_idx_m, causal_span, causal_prefix, causal_vid_end);
            }
        }

        uint32_t q_frag[KS_D_STEPS][4];
        uint32_t do_frag[KS_D_STEPS][4];
        {
            const uint32_t* q_u32  = reinterpret_cast<const uint32_t*>(Q_sb  + (row_idx * BLOCK_M) * D);
            const uint32_t* do_u32 = reinterpret_cast<const uint32_t*>(dO_sb + (row_idx * BLOCK_M) * D);
            #pragma unroll
            for (int ks = 0; ks < KS_D_STEPS; ++ks) {
                int c_u32 = ks * 8 + tid4;
                q_frag[ks][0]  = __ldg(&q_u32[q_r0 * ROW_U32_STR + c_u32]);
                q_frag[ks][1]  = __ldg(&q_u32[q_r1 * ROW_U32_STR + c_u32]);
                q_frag[ks][2]  = __ldg(&q_u32[q_r0 * ROW_U32_STR + c_u32 + 4]);
                q_frag[ks][3]  = __ldg(&q_u32[q_r1 * ROW_U32_STR + c_u32 + 4]);

                do_frag[ks][0] = __ldg(&do_u32[q_r0 * ROW_U32_STR + c_u32]);
                do_frag[ks][1] = __ldg(&do_u32[q_r1 * ROW_U32_STR + c_u32]);
                do_frag[ks][2] = __ldg(&do_u32[q_r0 * ROW_U32_STR + c_u32 + 4]);
                do_frag[ks][3] = __ldg(&do_u32[q_r1 * ROW_U32_STR + c_u32 + 4]);
            }
        }
        const int32_t* act_list   = DENSE_MODE ? nullptr : (active_indices + row_idx * active_stride);
        const uint32_t smem_u32_0 = smem_u32_addr(dyn_smem);
        int32_t*       smem_kb    = reinterpret_cast<int32_t*>(dyn_smem + 2 * STAGES * STAGE_BYTES);
        const data_t* k_head_gmem = K_brk + b_hkv * fine_kv_bricks * (BLOCK_N * D);
        const data_t* v_head_gmem = V_brk + b_hkv * fine_kv_bricks * (BLOCK_N * D);

        auto issue_stage_loads = [&](int step_idx, int stage_slot) {
            int64_t brk_id = DENSE_MODE
                ? static_cast<int64_t>(step_idx)
                : static_cast<int64_t>(__ldg(&act_list[step_idx]) & CAUSAL_BRK_ID_MASK);
            const data_t* gk = k_head_gmem + brk_id * (BLOCK_N * D);
            const data_t* gv = v_head_gmem + brk_id * (BLOCK_N * D);
            uint32_t sk_base = smem_u32_0 + stage_slot * STAGE_BYTES;
            uint32_t sv_base = sk_base + STAGES * STAGE_BYTES;

            #pragma unroll
            for (int c = 0; c < CPY_ITERS; ++c) {
                int idx     = c * MMA_THREADS + tid;
                int r       = idx / ROW_CHUNKS8;
                int c8_log  = idx & (ROW_CHUNKS8 - 1);
                int c8_phys = swizzle_b16_col8(r, c8_log);
                cp_async_cg_16B_evict_last(sk_base + (r * D + c8_phys * 8) * 2, gk + r * D + c8_log * 8);
                cp_async_cg_16B_evict_last(sv_base + (r * D + c8_phys * 8) * 2, gv + r * D + c8_log * 8);
            }
        };

        issue_stage_loads(0, 0);
        cp_async_commit();

        for (int step = 0; step < num_active; ++step) {
            int cur_stage = step & 1;
            if (step + 1 < num_active) {
                issue_stage_loads(step + 1, (step + 1) & 1);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }

            bool is_masked_brk = false;
            if constexpr (!DENSE_MODE) {
                int32_t raw_act = __ldg(&act_list[step]);
                is_masked_brk = (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0)
                             && ((raw_act & CAUSAL_BRK_MASK_FLAG) != 0);
                if (is_masked_brk && tid < BLOCK_N) {
                    int64_t k_brk_m = static_cast<int64_t>(raw_act & CAUSAL_BRK_ID_MASK);
                    int vn_m        = __ldg(&fine_brick_valid[k_brk_m]);
                    int32_t s_k     = (tid < vn_m) ? __ldg(&brick_to_seq[k_brk_m * BLOCK_N + tid]) : -1;
                    smem_kb[tid]    = masked_key_token_tag(s_k, cta_y / h_q_count, causal_span, causal_prefix, causal_vid_end);
                }
            }
            __syncthreads();

            int64_t cur_brk = DENSE_MODE
                ? static_cast<int64_t>(step)
                : static_cast<int64_t>(__ldg(&act_list[step]) & CAUSAL_BRK_ID_MASK);
            int valid_n = DENSE_MODE
                ? static_cast<int>(max(int64_t(0), min(int64_t(BLOCK_N), static_cast<int64_t>(seq_len) - cur_brk * BLOCK_N)))
                : __ldg(&fine_brick_valid[cur_brk]);

            uint32_t sk_stage = smem_u32_0 + cur_stage * STAGE_BYTES;
            uint32_t sv_stage = sk_stage + STAGES * STAGE_BYTES;

            // 1+2) Fused 4-wide `ldmatrix.x4` recomputation of P & dP -> pack dS = P * (dP - Delta)
            uint32_t ds_frag[4][4];
            #pragma unroll
            for (int ks_n = 0; ks_n < 4; ++ks_n) {
                const int nt0 = 2 * ks_n;
                const int nt1 = 2 * ks_n + 1;
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ks = 0; ks < KS_D_STEPS; ++ks) {
                    int r_x4   = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                    int phys_r = swizzle_b16_col8(r_x4, ks * 2 + ld_c1);
                    uint32_t kb0[2], kb1[2];
                    ldmatrix_x4_b16(kb0[0], kb0[1], kb1[0], kb1[1], sk_stage + (r_x4 * D + phys_r * 8) * 2);
                    mma_m16n8k16_t_f32<data_t>(s0, q_frag[ks], kb0, s0);
                    mma_m16n8k16_t_f32<data_t>(s1, q_frag[ks], kb1, s1);
                }

                // Issue independent `dO @ V^T` HMMA BEFORE `exp2(S - LSE)` SFU so `MUFU.EX2`
                // executes concurrently with `dO @ V^T` Tensor-Core math!
                float dp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ks = 0; ks < KS_D_STEPS; ++ks) {
                    int r_x4   = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                    int phys_r = swizzle_b16_col8(r_x4, ks * 2 + ld_c1);
                    uint32_t vb0[2], vb1[2];
                    ldmatrix_x4_b16(vb0[0], vb0[1], vb1[0], vb1[1], sv_stage + (r_x4 * D + phys_r * 8) * 2);
                    mma_m16n8k16_t_f32<data_t>(dp0, do_frag[ks], vb0, dp0);
                    mma_m16n8k16_t_f32<data_t>(dp1, do_frag[ks], vb1, dp1);
                }

                float lse0_bar = lse0_log2;
                float lse1_bar = lse1_log2;
                asm volatile("" : "+f"(lse0_bar), "+f"(lse1_bar));

                int col0_0 = nt0 * 8 + tid4 * 2;
                int col0_1 = nt1 * 8 + tid4 * 2;
                bool v00_r0 = (col0_0 < valid_n),     v00_r1 = v00_r0;
                bool v01_r0 = (col0_0 + 1 < valid_n), v01_r1 = v01_r0;
                bool v10_r0 = (col0_1 < valid_n),     v10_r1 = v10_r0;
                bool v11_r0 = (col0_1 + 1 < valid_n), v11_r1 = v11_r0;

                if constexpr (!DENSE_MODE) {
                    if (is_masked_brk) {
                        int2 kb01 = *reinterpret_cast<const int2*>(&smem_kb[col0_0]);
                        int2 kb23 = *reinterpret_cast<const int2*>(&smem_kb[col0_1]);
                        v00_r0 = v00_r0 && is_masked_pair_allowed(qb0, kb01.x, causal_span);
                        v00_r1 = v00_r1 && is_masked_pair_allowed(qb1, kb01.x, causal_span);
                        v01_r0 = v01_r0 && is_masked_pair_allowed(qb0, kb01.y, causal_span);
                        v01_r1 = v01_r1 && is_masked_pair_allowed(qb1, kb01.y, causal_span);
                        v10_r0 = v10_r0 && is_masked_pair_allowed(qb0, kb23.x, causal_span);
                        v10_r1 = v10_r1 && is_masked_pair_allowed(qb1, kb23.x, causal_span);
                        v11_r0 = v11_r0 && is_masked_pair_allowed(qb0, kb23.y, causal_span);
                        v11_r1 = v11_r1 && is_masked_pair_allowed(qb1, kb23.y, causal_span);
                    }
                }

                float p00 = v00_r0 ? fast_exp2f(s0[0] * sm_log2 - lse0_bar) : 0.0f;
                float p01 = v01_r0 ? fast_exp2f(s0[1] * sm_log2 - lse0_bar) : 0.0f;
                float p02 = v00_r1 ? fast_exp2f(s0[2] * sm_log2 - lse1_bar) : 0.0f;
                float p03 = v01_r1 ? fast_exp2f(s0[3] * sm_log2 - lse1_bar) : 0.0f;

                float p10 = v10_r0 ? fast_exp2f(s1[0] * sm_log2 - lse0_bar) : 0.0f;
                float p11 = v11_r0 ? fast_exp2f(s1[1] * sm_log2 - lse0_bar) : 0.0f;
                float p12 = v10_r1 ? fast_exp2f(s1[2] * sm_log2 - lse1_bar) : 0.0f;
                float p13 = v11_r1 ? fast_exp2f(s1[3] * sm_log2 - lse1_bar) : 0.0f;

                ds_frag[ks_n][0] = pack_f32x2_to_t2<data_t>(p00 * (dp0[0] - delta0), p01 * (dp0[1] - delta0));
                ds_frag[ks_n][1] = pack_f32x2_to_t2<data_t>(p02 * (dp0[2] - delta1), p03 * (dp0[3] - delta1));
                ds_frag[ks_n][2] = pack_f32x2_to_t2<data_t>(p10 * (dp1[0] - delta0), p11 * (dp1[1] - delta0));
                ds_frag[ks_n][3] = pack_f32x2_to_t2<data_t>(p12 * (dp1[2] - delta1), p13 * (dp1[3] - delta1));
            }

            // 3) Accumulate `dq_acc += dS @ K` via `ldmatrix.x2.trans` (saves 16 prefetched regs -> 0 B spills)
            #pragma unroll
            for (int ks_n = 0; ks_n < 4; ++ks_n) {
                int kr = ks_n * 16 + ld_c1 * 8 + ld_r8;
                #pragma unroll
                for (int dt = 0; dt < DT_TILES; ++dt) {
                    int phys_c8 = swizzle_b16_col8(kr, dt);
                    uint32_t kt_frag[2];
                    ldmatrix_x2_trans_b16(kt_frag[0], kt_frag[1], sk_stage + (kr * D + phys_c8 * 8) * 2);
                    mma_m16n8k16_t_f32<data_t>(dq_acc[dt], ds_frag[ks_n], kt_frag, dq_acc[dt]);
                }
            }
            __syncthreads();
        }
    }

    // ========================================================================
    // STAGE C: Scale by `sm_scale`, Optional Zero-Shuffle Inverse RoPE, & NHD Scatter
    // ========================================================================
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

    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        dq_acc[dt][0] *= sm_scale;
        dq_acc[dt][1] *= sm_scale;
        dq_acc[dt][2] *= sm_scale;
        dq_acc[dt][3] *= sm_scale;
    }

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
        } else { // ROPE_INTERLEAVED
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

    __syncthreads();

    data_t* out_row0 = v0_pri
        ? (dq_pri_nhd + ((b_idx * out_seq_len + s0) * h_q_stride + h_q) * D)
        : (v0_aux ? (dq_aux_nhd + ((b_idx * aux_seq_len + aux_s0) * h_q_stride + h_q) * D) : nullptr);
    data_t* out_row1 = v1_pri
        ? (dq_pri_nhd + ((b_idx * out_seq_len + s1) * h_q_stride + h_q) * D)
        : (v1_aux ? (dq_aux_nhd + ((b_idx * aux_seq_len + aux_s1) * h_q_stride + h_q) * D) : nullptr);

    if (__any_sync(0xffffffffu, out_row0 != nullptr || out_row1 != nullptr)) {
        constexpr int WARP_EPILOGUE_BYTES = 16 * D * 2;
        epilogue_store_mma_warp_tile_streaming<data_t, D>(
            dyn_smem + warp_id * WARP_EPILOGUE_BYTES,
            dq_acc, out_row0, out_row1, lane
        );
    }
}

} // namespace ray_attn
