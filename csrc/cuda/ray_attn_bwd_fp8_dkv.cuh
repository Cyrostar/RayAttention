#pragma once

// ============================================================================
// Key-Parallel All-WHT FP8 E4M3 Backward `dK, dV` Kernel
//   - Symmetric 8-warp CTA per `(b_hkv, n_brk)`:
//       * Warps `0..3` compute `S = K_w @ Q_w^T -> P` and `dV_w += P_fp8 @ dO_fp8_T`.
//       * Warps `4..7` compute `dP = V_w @ dO_w^T -> dS` and `dK_w += dS_fp8 @ Q_fp8_T`.
//   - Stage C applies self-inverse `WHT_D`, folds canonical un-WHT'd `(dK_mp, dV_mp)`,
//     applies optional inverse RoPE to `dK`, and scatters `dK, dV` to HBM.
// ============================================================================
#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"

namespace ray_attn {

template <typename data_t, int D, bool DENSE_MODE, bool USE_MULTIPOLE>
__global__ __launch_bounds__(MMA_THREADS, 1) void ray_attn_bwd_dkv_fp8_kernel(
    const uint8_t* __restrict__ Q_fp8_wht,        // [B * H_q, num_q_sb, 128, D]
    const uint8_t* __restrict__ Q_fp8_T,          // [B * H_q, num_q_sb, 2, D, 64]
    const uint8_t* __restrict__ dO_fp8_wht,       // [B * H_q, num_q_sb, 128, D]
    const uint8_t* __restrict__ dO_fp8_T,         // [B * H_q, num_q_sb, 2, D, 64]
    const float* __restrict__ Q_wht_sc,           // [B * H_q, num_q_sb, 128]
    const float* __restrict__ dO_wht_sc,          // [B * H_q, num_q_sb, 128]
    const float* __restrict__ Q_sub_sc,           // [B * H_q, num_q_sb, 2]
    const float* __restrict__ dO_sub_sc,          // [B * H_q, num_q_sb, 2]
    const float* __restrict__ lse_sb,             // [B * H_q, num_q_sb, 128]
    const float* __restrict__ delta_sb,           // [B * H_q, num_q_sb, 128]
    const uint8_t* __restrict__ K_fp8_wht,        // [B * H_kv, num_kv_bricks, 64, D]
    const uint8_t* __restrict__ V_fp8_wht,        // [B * H_kv, num_kv_bricks, 64, D]
    const float* __restrict__ K_wht_sc,           // [B * H_kv, num_kv_bricks, 64]
    const float* __restrict__ V_wht_sc,           // [B * H_kv, num_kv_bricks, 64]
    const int32_t* __restrict__ brick_to_seq,     // [num_kv_bricks * 64] (or nullptr in DENSE_MODE)
    const int32_t* __restrict__ fine_brick_valid, // [num_kv_bricks] (or nullptr in DENSE_MODE)
    const int32_t* __restrict__ kv_csr_offsets,   // [B * H_kv, num_kv_bricks + 1] (when !DENSE_MODE)
    const int2* __restrict__ kv_csr_edges,        // [total_edges] -> (h_q, m_sb) (when !DENSE_MODE)
    const float* __restrict__ dK_mp_f32,          // optional [B * H_kv, mp_head_poles, D] (canonical un-WHT'd!)
    const float* __restrict__ dV_mp_f32,          // optional [B * H_kv, mp_head_poles, D] (canonical un-WHT'd!)
    const float* __restrict__ cos_sin_k,          // optional [B_r, S_r, H_kr, D]
    data_t* __restrict__ dk_pri_nhd,              // [B, kv_pri_seq_len, H_kv_stride, D]
    data_t* __restrict__ dv_pri_nhd,              // [B, kv_pri_seq_len, H_kv_stride, D]
    data_t* __restrict__ dk_aux_nhd,              // optional MMDiT txt [B, kv_aux_seq_len, H_kv_stride, D]
    data_t* __restrict__ dv_aux_nhd,              // optional MMDiT txt [B, kv_aux_seq_len, H_kv_stride, D]
    float sm_scale,
    int32_t seq_len,
    int32_t kv_pri_seq_len,
    int32_t kv_aux_seq_len,
    int32_t h_q_count,
    int32_t h_kv_count,
    int32_t h_kv_stride,
    int32_t num_q_sb,
    int32_t num_kv_bricks,
    int32_t mp_head_poles,
    int32_t rope_mode,
    int32_t b_rope_count,
    int32_t rope_seq_offset,
    int32_t rope_seq_len,
    int32_t h_kv_rope_count,
    int32_t h_kv_rope_start,
    int32_t causal_span = 0,
    int32_t causal_prefix = 0,
    int32_t causal_vid_end = 0)
{
    static_assert(D == 64 || D == 128, "Ray Attention FP8 backward dKV supports D=64 or D=128");
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int STAGES          = 2;
    constexpr int SUB_M           = 64;
    constexpr int TILE_FP8_BYTES  = SUB_M * D;                          // 8,192 B (D=128) | 4,096 B (D=64)
    constexpr int KS_FP8_STEPS    = D / 32;                             // 4 (D=128)       | 2 (D=64)
    constexpr int DT_TILES        = D / 8;                              // 16 (D=128)      | 8 (D=64)
    constexpr int ROW_U32_STR_FP8 = D / 4;                              // 32 (D=128)      | 16 (D=64)
    constexpr int K_ROW_CHUNKS16  = D / 16;                             // 8 (D=128)       | 4 (D=64)
    constexpr int CPY_ITERS       = TILE_FP8_BYTES / (MMA_THREADS * 16);// 2 (D=128)       | 1 (D=64)

    const int32_t n_brk = static_cast<int32_t>(blockIdx.x);
    const int32_t b_hkv = static_cast<int32_t>(blockIdx.y);
    const int32_t b_idx = b_hkv / h_kv_count;
    const int32_t h_kv  = b_hkv % h_kv_count;
    const int32_t gqa_ratio = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;

    const int tid        = threadIdx.x;     // 0..255
    const int warp_id    = tid >> 5;        // 0..7
    const int lane       = tid & 31;        // 0..31
    const int group_id   = lane >> 2;       // 0..7
    const int tid4       = lane & 3;        // 0..3
    const int ld_r8      = lane & 7;
    const int ld_c1      = (lane >> 3) & 1;
    const bool is_dk_warp = (warp_id >= 4); // Warps 0..3 -> dV (pin K_wht), Warps 4..7 -> dK (pin V_wht)
    const int n_tile     = warp_id & 3;     // 0..3 -> 16 KV rows per warp

    const int valid_n = DENSE_MODE
        ? static_cast<int>(max(int32_t(0), min(int32_t(BLOCK_N), seq_len - n_brk * BLOCK_N)))
        : __ldg(&fine_brick_valid[n_brk]);
    if (valid_n <= 0) return;

    const int kv_r0 = n_tile * 16 + group_id;
    const int kv_r1 = kv_r0 + 8;
    const bool valid_kv0 = (kv_r0 < valid_n);
    const bool valid_kv1 = (kv_r1 < valid_n);

    const int64_t brk_idx = static_cast<int64_t>(b_hkv) * num_kv_bricks + n_brk;
    const float* kv_sc_ptr = (is_dk_warp ? V_wht_sc : K_wht_sc) + brk_idx * BLOCK_N;
    const float kv_sc0 = __ldg(&kv_sc_ptr[kv_r0]);
    const float kv_sc1 = __ldg(&kv_sc_ptr[kv_r1]);

    // Pinned 16-reg WHT-FP8 KV fragment (`K` on Warps 0..3, `V` on Warps 4..7; half of BF16's 32 regs!)
    uint32_t kv_frag[KS_FP8_STEPS][4];
    {
        const uint8_t* kv_src = (is_dk_warp ? V_fp8_wht : K_fp8_wht) + brk_idx * (BLOCK_N * D);
        const uint32_t* kv_u32 = reinterpret_cast<const uint32_t*>(kv_src);
        #pragma unroll
        for (int ks = 0; ks < KS_FP8_STEPS; ++ks) {
            int c_u32_0 = swizzle_k_col16<D>(kv_r0, ks * 2)     * 4 + tid4;
            int c_u32_1 = swizzle_k_col16<D>(kv_r0, ks * 2 + 1) * 4 + tid4;
            kv_frag[ks][0] = __ldg(&kv_u32[kv_r0 * ROW_U32_STR_FP8 + c_u32_0]);
            kv_frag[ks][1] = __ldg(&kv_u32[kv_r1 * ROW_U32_STR_FP8 + c_u32_0]);
            kv_frag[ks][2] = __ldg(&kv_u32[kv_r0 * ROW_U32_STR_FP8 + c_u32_1]);
            kv_frag[ks][3] = __ldg(&kv_u32[kv_r1 * ROW_U32_STR_FP8 + c_u32_1]);
        }
    }

    float out_acc[DT_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        out_acc[dt][0] = 0.0f; out_acc[dt][1] = 0.0f;
        out_acc[dt][2] = 0.0f; out_acc[dt][3] = 0.0f;
    }

    int32_t csr_start   = 0;
    int32_t total_steps = 0;
    if constexpr (DENSE_MODE) {
        total_steps = gqa_ratio * num_q_sb * 2;
    } else {
        const int32_t* off_head = kv_csr_offsets + static_cast<int64_t>(b_hkv) * (num_kv_bricks + 1);
        csr_start = __ldg(&off_head[n_brk]);
        int32_t csr_end = __ldg(&off_head[n_brk + 1]);
        total_steps = (csr_end - csr_start) * 2;
    }

    // ========================================================================
    // STAGE B: 2-Stage `cp.async` Double-Buffered Query Half-Superbrick Loop
    // ========================================================================
    if (total_steps > 0) {
        const uint32_t sq_u32_0   = smem_u32_addr(dyn_smem);
        const uint32_t sdo_u32_0  = sq_u32_0  + STAGES * TILE_FP8_BYTES;
        const uint32_t sqt_u32_0  = sdo_u32_0 + STAGES * TILE_FP8_BYTES;
        const uint32_t sdot_u32_0 = sqt_u32_0 + STAGES * TILE_FP8_BYTES;
        float* smem_P_f32         = reinterpret_cast<float*>(dyn_smem + 4 * STAGES * TILE_FP8_BYTES);
        float* smem_lse_base      = reinterpret_cast<float*>(dyn_smem + 4 * STAGES * TILE_FP8_BYTES + 16384);
        float* smem_delta_base    = smem_lse_base   + STAGES * SUB_M;
        float* smem_qsc_base      = smem_delta_base + STAGES * SUB_M;
        float* smem_dosc_base     = smem_qsc_base   + STAGES * SUB_M;

        constexpr uint32_t MBAR_DKV_OFF   = 8u * TILE_FP8_BYTES + 16384u + 2048u;
        constexpr uint32_t STAGE_SC_BYTES = SUB_M * sizeof(float);

        const uint32_t slse_u32_0  = smem_u32_addr(smem_lse_base);
        const uint32_t sdel_u32_0  = smem_u32_addr(smem_delta_base);
        const uint32_t sqsc_u32_0  = smem_u32_addr(smem_qsc_base);
        const uint32_t sdosc_u32_0 = smem_u32_addr(smem_dosc_base);
        const float sm_log2        = sm_scale * LOG2E_F32;

        auto resolve_step_sb = [&](int step_idx, int64_t& sb_flat, int& sub) {
            int64_t h_q  = 0;
            int64_t m_sb = 0;
            sub = step_idx & 1;
            if constexpr (DENSE_MODE) {
                int pair_idx = step_idx >> 1;
                m_sb = pair_idx / gqa_ratio;
                int g = pair_idx - static_cast<int>(m_sb) * gqa_ratio;
                h_q  = static_cast<int64_t>(h_kv) * gqa_ratio + g;
            } else {
                int2 edge = __ldg(&kv_csr_edges[csr_start + (step_idx >> 1)]);
                h_q  = edge.x & CAUSAL_BRK_ID_MASK;
                m_sb = edge.y;
            }
            sb_flat = (static_cast<int64_t>(b_idx) * h_q_count + h_q) * num_q_sb + m_sb;
        };

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (tid == 0) {
            uint32_t mq = smem_u32_addr(dyn_smem + MBAR_DKV_OFF);
            mbarrier_init_cta(mq,      1u);
            mbarrier_init_cta(mq + 8u, 1u);
        }
        __syncthreads();

        auto issue_q_tma_stage = [&](int step_idx, int stage_slot) {
            int64_t sb_flat = 0;
            int sub = 0;
            resolve_step_sb(step_idx, sb_flat, sub);
            const int64_t q_row_base = sb_flat * BLOCK_M + sub * SUB_M;
            const int64_t sub_idx    = sb_flat * 2 + sub;

            tma_warp_issue_bwd_dkv_fp8<TILE_FP8_BYTES, STAGE_SC_BYTES>(
                smem_u32_addr(dyn_smem + MBAR_DKV_OFF + static_cast<uint32_t>(stage_slot) * 8u),
                sq_u32_0    + stage_slot * TILE_FP8_BYTES, Q_fp8_wht  + q_row_base * D,
                sdo_u32_0   + stage_slot * TILE_FP8_BYTES, dO_fp8_wht + q_row_base * D,
                sqt_u32_0   + stage_slot * TILE_FP8_BYTES, Q_fp8_T    + sub_idx * TILE_FP8_BYTES,
                sdot_u32_0  + stage_slot * TILE_FP8_BYTES, dO_fp8_T   + sub_idx * TILE_FP8_BYTES,
                slse_u32_0  + stage_slot * STAGE_SC_BYTES, lse_sb     + q_row_base,
                sdel_u32_0  + stage_slot * STAGE_SC_BYTES, delta_sb   + q_row_base,
                sqsc_u32_0  + stage_slot * STAGE_SC_BYTES, Q_wht_sc   + q_row_base,
                sdosc_u32_0 + stage_slot * STAGE_SC_BYTES, dO_wht_sc  + q_row_base
            );
        };

        if (warp_id == 0) {
            issue_q_tma_stage(0, 0);
            if (total_steps > 1) {
                issue_q_tma_stage(1, 1);
            }
        }
#else
        auto issue_q_stage_loads = [&](int step_idx, int stage_slot) {
            int64_t sb_flat = 0;
            int sub = 0;
            resolve_step_sb(step_idx, sb_flat, sub);

            const int64_t q_row_base = sb_flat * BLOCK_M + sub * SUB_M;
            const int64_t sub_idx    = sb_flat * 2 + sub;

            const uint8_t* gqw  = Q_fp8_wht  + q_row_base * D;
            const uint8_t* gdow = dO_fp8_wht + q_row_base * D;
            const uint8_t* gqt  = Q_fp8_T    + sub_idx * TILE_FP8_BYTES;
            const uint8_t* gdot = dO_fp8_T   + sub_idx * TILE_FP8_BYTES;

            uint32_t sq_base   = sq_u32_0   + stage_slot * TILE_FP8_BYTES;
            uint32_t sdo_base  = sdo_u32_0  + stage_slot * TILE_FP8_BYTES;
            uint32_t sqt_base  = sqt_u32_0  + stage_slot * TILE_FP8_BYTES;
            uint32_t sdot_base = sdot_u32_0 + stage_slot * TILE_FP8_BYTES;

            #pragma unroll
            for (int c = 0; c < CPY_ITERS; ++c) {
                int off16 = (c * MMA_THREADS + tid) * 16;
                cp_async_cg_16B(sq_base   + off16, gqw  + off16);
                cp_async_cg_16B(sdo_base  + off16, gdow + off16);
                cp_async_cg_16B(sqt_base  + off16, gqt  + off16);
                cp_async_cg_16B(sdot_base + off16, gdot + off16);
            }
            if (tid < (SUB_M / 4)) {
                cp_async_cg_16B(slse_u32_0  + (stage_slot * SUB_M + tid * 4) * 4, lse_sb    + q_row_base + tid * 4);
                cp_async_cg_16B(sdel_u32_0  + (stage_slot * SUB_M + tid * 4) * 4, delta_sb  + q_row_base + tid * 4);
                cp_async_cg_16B(sqsc_u32_0  + (stage_slot * SUB_M + tid * 4) * 4, Q_wht_sc  + q_row_base + tid * 4);
                cp_async_cg_16B(sdosc_u32_0 + (stage_slot * SUB_M + tid * 4) * 4, dO_wht_sc + q_row_base + tid * 4);
            }
        };

        issue_q_stage_loads(0, 0);
        cp_async_commit();
#endif

        for (int step = 0; step < total_steps; ++step) {
            int cur_stage = step & 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            const uint32_t cur_phase = static_cast<uint32_t>((step >> 1) & 1);
            mbarrier_wait_parity_cta(
                smem_u32_addr(dyn_smem + MBAR_DKV_OFF + static_cast<uint32_t>(cur_stage) * 8u),
                cur_phase
            );
#else
            if (step + 1 < total_steps) {
                issue_q_stage_loads(step + 1, (step + 1) & 1);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
#endif

            int64_t cur_sb_flat = 0;
            int cur_sub = 0;
            resolve_step_sb(step, cur_sb_flat, cur_sub);
            const int64_t cur_sub_idx = cur_sb_flat * 2 + cur_sub;

            const uint32_t sq_stage   = sq_u32_0   + cur_stage * TILE_FP8_BYTES;
            const uint32_t sdo_stage  = sdo_u32_0  + cur_stage * TILE_FP8_BYTES;
            const uint32_t sqt_stage  = sqt_u32_0  + cur_stage * TILE_FP8_BYTES;
            const uint32_t sdot_stage = sdot_u32_0 + cur_stage * TILE_FP8_BYTES;
            const float*   lse_cur    = smem_lse_base   + cur_stage * SUB_M;
            const float*   del_cur    = smem_delta_base + cur_stage * SUB_M;
            const float*   qsc_cur    = smem_qsc_base   + cur_stage * SUB_M;
            const float*   dosc_cur   = smem_dosc_base  + cur_stage * SUB_M;

            // Phase 1: Warps 0..3 compute `S = K @ Q^T -> P`; Warps 4..7 compute `dP = V @ dO^T -> dP - Delta`
            const uint32_t src_phase1 = is_dk_warp ? sdo_stage : sq_stage;
            float m_acc[4][2][4];
            #pragma unroll
            for (int ks = 0; ks < KS_FP8_STEPS; ++ks) {
                #pragma unroll
                for (int ks_n = 0; ks_n < 4; ++ks_n) {
                    int r_x4     = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                    int phys_c16 = swizzle_k_col16<D>(r_x4, ks * 2 + ld_c1);
                    uint32_t b0[2], b1[2];
                    ldmatrix_x4_b16(b0[0], b0[1], b1[0], b1[1], src_phase1 + r_x4 * D + phys_c16 * 16);
                    if (ks == 0) {
                        qk_mma_fp8_1tile_zero(m_acc[ks_n][0], kv_frag[0], b0);
                        qk_mma_fp8_1tile_zero(m_acc[ks_n][1], kv_frag[0], b1);
                    } else {
                        qk_mma_fp8_1tile_accum(m_acc[ks_n][0], kv_frag[ks], b0);
                        qk_mma_fp8_1tile_accum(m_acc[ks_n][1], kv_frag[ks], b1);
                    }
                }
            }

            float w_f[4][8];
            float w_max0 = 0.0f, w_max1 = 0.0f;

            #pragma unroll
            for (int ks_n = 0; ks_n < 4; ++ks_n) {
                const int col0_0 = (2 * ks_n)     * 8 + tid4 * 2;
                const int col0_1 = (2 * ks_n + 1) * 8 + tid4 * 2;

                if (!is_dk_warp) {
                    float2 l0   = *reinterpret_cast<const float2*>(&lse_cur[col0_0]);
                    float2 l1   = *reinterpret_cast<const float2*>(&lse_cur[col0_1]);
                    float2 qsc0 = *reinterpret_cast<const float2*>(&qsc_cur[col0_0]);
                    float2 qsc1 = *reinterpret_cast<const float2*>(&qsc_cur[col0_1]);
                    float l00 = l0.x * LOG2E_F32, l01 = l0.y * LOG2E_F32;
                    float l10 = l1.x * LOG2E_F32, l11 = l1.y * LOG2E_F32;

                    bool ok0_00 = valid_kv0, ok0_01 = valid_kv0, ok1_00 = valid_kv1, ok1_01 = valid_kv1;
                    bool ok0_10 = valid_kv0, ok0_11 = valid_kv0, ok1_10 = valid_kv1, ok1_11 = valid_kv1;
                    if constexpr (!DENSE_MODE) {
                        if (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0) {
                            int2 cur_edge = __ldg(&kv_csr_edges[csr_start + (step >> 1)]);
                            if ((cur_edge.x & CAUSAL_BRK_MASK_FLAG) != 0) {
                                const int32_t* k_lut = brick_to_seq + static_cast<int64_t>(n_brk) * BLOCK_N;
                                const int32_t* q_lut = brick_to_seq + static_cast<int64_t>(cur_edge.y) * BLOCK_M + cur_sub * SUB_M;
                                int32_t kb0  = valid_kv0 ? masked_key_token_tag(__ldg(&k_lut[kv_r0]), b_idx, causal_span, causal_prefix, causal_vid_end) : 0;
                                int32_t kb1  = valid_kv1 ? masked_key_token_tag(__ldg(&k_lut[kv_r1]), b_idx, causal_span, causal_prefix, causal_vid_end) : 0;
                                int32_t qb00 = masked_query_token_tag(__ldg(&q_lut[col0_0]),     b_idx, causal_span, causal_prefix, causal_vid_end);
                                int32_t qb01 = masked_query_token_tag(__ldg(&q_lut[col0_0 + 1]), b_idx, causal_span, causal_prefix, causal_vid_end);
                                int32_t qb10 = masked_query_token_tag(__ldg(&q_lut[col0_1]),     b_idx, causal_span, causal_prefix, causal_vid_end);
                                int32_t qb11 = masked_query_token_tag(__ldg(&q_lut[col0_1 + 1]), b_idx, causal_span, causal_prefix, causal_vid_end);
                                ok0_00 = ok0_00 && is_masked_pair_allowed(qb00, kb0, causal_span);
                                ok0_01 = ok0_01 && is_masked_pair_allowed(qb01, kb0, causal_span);
                                ok1_00 = ok1_00 && is_masked_pair_allowed(qb00, kb1, causal_span);
                                ok1_01 = ok1_01 && is_masked_pair_allowed(qb01, kb1, causal_span);
                                ok0_10 = ok0_10 && is_masked_pair_allowed(qb10, kb0, causal_span);
                                ok0_11 = ok0_11 && is_masked_pair_allowed(qb11, kb0, causal_span);
                                ok1_10 = ok1_10 && is_masked_pair_allowed(qb10, kb1, causal_span);
                                ok1_11 = ok1_11 && is_masked_pair_allowed(qb11, kb1, causal_span);
                            }
                        }
                    }

                    float k0_sm = kv_sc0 * sm_log2;
                    float k1_sm = kv_sc1 * sm_log2;
                    float p00 = ok0_00 ? fast_exp2f(fminf(m_acc[ks_n][0][0] * (k0_sm * qsc0.x) - l00, 0.0f)) : 0.0f;
                    float p01 = ok0_01 ? fast_exp2f(fminf(m_acc[ks_n][0][1] * (k0_sm * qsc0.y) - l01, 0.0f)) : 0.0f;
                    float p02 = ok1_00 ? fast_exp2f(fminf(m_acc[ks_n][0][2] * (k1_sm * qsc0.x) - l00, 0.0f)) : 0.0f;
                    float p03 = ok1_01 ? fast_exp2f(fminf(m_acc[ks_n][0][3] * (k1_sm * qsc0.y) - l01, 0.0f)) : 0.0f;

                    float p10 = ok0_10 ? fast_exp2f(fminf(m_acc[ks_n][1][0] * (k0_sm * qsc1.x) - l10, 0.0f)) : 0.0f;
                    float p11 = ok0_11 ? fast_exp2f(fminf(m_acc[ks_n][1][1] * (k0_sm * qsc1.y) - l11, 0.0f)) : 0.0f;
                    float p12 = ok1_10 ? fast_exp2f(fminf(m_acc[ks_n][1][2] * (k1_sm * qsc1.x) - l10, 0.0f)) : 0.0f;
                    float p13 = ok1_11 ? fast_exp2f(fminf(m_acc[ks_n][1][3] * (k1_sm * qsc1.y) - l11, 0.0f)) : 0.0f;

                    w_f[ks_n][0] = p00; w_f[ks_n][1] = p01; w_f[ks_n][2] = p10; w_f[ks_n][3] = p11;
                    w_f[ks_n][4] = p02; w_f[ks_n][5] = p03; w_f[ks_n][6] = p12; w_f[ks_n][7] = p13;
                    w_max0 = fmaxf(w_max0, fmaxf(fmaxf(p00, p01), fmaxf(p10, p11)));
                    w_max1 = fmaxf(w_max1, fmaxf(fmaxf(p02, p03), fmaxf(p12, p13)));

                    float* p_slot = smem_P_f32 + (n_tile * 4 + ks_n) * 256 + lane;
                    p_slot[0 * 32] = p00; p_slot[1 * 32] = p01;
                    p_slot[2 * 32] = p02; p_slot[3 * 32] = p03;
                    p_slot[4 * 32] = p10; p_slot[5 * 32] = p11;
                    p_slot[6 * 32] = p12; p_slot[7 * 32] = p13;
                } else {
                    float2 d0    = *reinterpret_cast<const float2*>(&del_cur[col0_0]);
                    float2 d1    = *reinterpret_cast<const float2*>(&del_cur[col0_1]);
                    float2 dosc0 = *reinterpret_cast<const float2*>(&dosc_cur[col0_0]);
                    float2 dosc1 = *reinterpret_cast<const float2*>(&dosc_cur[col0_1]);

                    m_acc[ks_n][0][0] = m_acc[ks_n][0][0] * (kv_sc0 * dosc0.x) - d0.x;
                    m_acc[ks_n][0][1] = m_acc[ks_n][0][1] * (kv_sc0 * dosc0.y) - d0.y;
                    m_acc[ks_n][0][2] = m_acc[ks_n][0][2] * (kv_sc1 * dosc0.x) - d0.x;
                    m_acc[ks_n][0][3] = m_acc[ks_n][0][3] * (kv_sc1 * dosc0.y) - d0.y;
                    m_acc[ks_n][1][0] = m_acc[ks_n][1][0] * (kv_sc0 * dosc1.x) - d1.x;
                    m_acc[ks_n][1][1] = m_acc[ks_n][1][1] * (kv_sc0 * dosc1.y) - d1.y;
                    m_acc[ks_n][1][2] = m_acc[ks_n][1][2] * (kv_sc1 * dosc1.x) - d1.x;
                    m_acc[ks_n][1][3] = m_acc[ks_n][1][3] * (kv_sc1 * dosc1.y) - d1.y;
                }
            }
            __syncthreads();

            if (is_dk_warp) {
                #pragma unroll
                for (int ks_n = 0; ks_n < 4; ++ks_n) {
                    const float* p_slot = smem_P_f32 + (n_tile * 4 + ks_n) * 256 + lane;
                    float ds00 = p_slot[0 * 32] * m_acc[ks_n][0][0];
                    float ds01 = p_slot[1 * 32] * m_acc[ks_n][0][1];
                    float ds02 = p_slot[2 * 32] * m_acc[ks_n][0][2];
                    float ds03 = p_slot[3 * 32] * m_acc[ks_n][0][3];
                    float ds10 = p_slot[4 * 32] * m_acc[ks_n][1][0];
                    float ds11 = p_slot[5 * 32] * m_acc[ks_n][1][1];
                    float ds12 = p_slot[6 * 32] * m_acc[ks_n][1][2];
                    float ds13 = p_slot[7 * 32] * m_acc[ks_n][1][3];

                    w_f[ks_n][0] = ds00; w_f[ks_n][1] = ds01; w_f[ks_n][2] = ds10; w_f[ks_n][3] = ds11;
                    w_f[ks_n][4] = ds02; w_f[ks_n][5] = ds03; w_f[ks_n][6] = ds12; w_f[ks_n][7] = ds13;
                    w_max0 = fmaxf(w_max0, fmaxf(fmaxf(fabsf(ds00), fabsf(ds01)), fmaxf(fabsf(ds10), fabsf(ds11))));
                    w_max1 = fmaxf(w_max1, fmaxf(fmaxf(fabsf(ds02), fabsf(ds03)), fmaxf(fabsf(ds12), fabsf(ds13))));
                }
            }

            // Phase 2: Dynamic per-(row, step) E4M3 quantization + 4-tile interleaved QMMA (`P @ dO_T`, `dS @ Q_T`)
            w_max0 = fmaxf(w_max0, __shfl_xor_sync(0xffffffffu, w_max0, 1));
            w_max0 = fmaxf(w_max0, __shfl_xor_sync(0xffffffffu, w_max0, 2));
            w_max1 = fmaxf(w_max1, __shfl_xor_sync(0xffffffffu, w_max1, 1));
            w_max1 = fmaxf(w_max1, __shfl_xor_sync(0xffffffffu, w_max1, 2));

            const float xt_sub_sc = is_dk_warp ? __ldg(&Q_sub_sc[cur_sub_idx]) : __ldg(&dO_sub_sc[cur_sub_idx]);
            if (__any_sync(0xffffffffu, ((w_max0 > 1e-35f) || (w_max1 > 1e-35f)) && (xt_sub_sc > 1e-35f))) {
                float inv_w0 = (w_max0 > 1e-35f) ? (FP8_BWD_MAX_SCALE / w_max0) : 0.0f;
                float inv_w1 = (w_max1 > 1e-35f) ? (FP8_BWD_MAX_SCALE / w_max1) : 0.0f;
                float eff_w0 = (w_max0 > 1e-35f) ? ((w_max0 * (1.0f / FP8_BWD_MAX_SCALE)) * xt_sub_sc) : 0.0f;
                float eff_w1 = (w_max1 > 1e-35f) ? ((w_max1 * (1.0f / FP8_BWD_MAX_SCALE)) * xt_sub_sc) : 0.0f;

                uint32_t w_fp8[2][4];
                #pragma unroll
                for (int ks_pv = 0; ks_pv < 2; ++ks_pv) {
                    int k0 = ks_pv * 2, k1 = ks_pv * 2 + 1;
                    w_fp8[ks_pv][0] = pack_f32x4_to_e4m3x4(w_f[k0][0] * inv_w0, w_f[k0][1] * inv_w0, w_f[k0][2] * inv_w0, w_f[k0][3] * inv_w0);
                    w_fp8[ks_pv][1] = pack_f32x4_to_e4m3x4(w_f[k0][4] * inv_w1, w_f[k0][5] * inv_w1, w_f[k0][6] * inv_w1, w_f[k0][7] * inv_w1);
                    w_fp8[ks_pv][2] = pack_f32x4_to_e4m3x4(w_f[k1][0] * inv_w0, w_f[k1][1] * inv_w0, w_f[k1][2] * inv_w0, w_f[k1][3] * inv_w0);
                    w_fp8[ks_pv][3] = pack_f32x4_to_e4m3x4(w_f[k1][4] * inv_w1, w_f[k1][5] * inv_w1, w_f[k1][6] * inv_w1, w_f[k1][7] * inv_w1);
                }

                const uint32_t src_phase2 = is_dk_warp ? sqt_stage : sdot_stage;
                #pragma unroll
                for (int dg = 0; dg < DT_TILES / 4; ++dg) {
                    float tmp[4][4];
                    #pragma unroll
                    for (int di = 0; di < 4; ++di) {
                        int dt = dg * 4 + di;
                        int tr = dt * 8 + ld_r8;
                        uint32_t xt0[2], xt1[2];
                        ldmatrix_x4_b16(xt0[0], xt0[1], xt1[0], xt1[1], src_phase2 + tr * 64 + swizzle_64B_col16(tr, lane >> 3) * 16);
                        bwd_fp8_mma_brick_1tile_zero(tmp[di], w_fp8[0], w_fp8[1], xt0, xt1);
                    }
                    #pragma unroll
                    for (int di = 0; di < 4; ++di) {
                        int dt = dg * 4 + di;
                        out_acc[dt][0] += tmp[di][0] * eff_w0;
                        out_acc[dt][1] += tmp[di][1] * eff_w0;
                        out_acc[dt][2] += tmp[di][2] * eff_w1;
                        out_acc[dt][3] += tmp[di][3] * eff_w1;
                    }
                }
            }
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            if (step + 2 < total_steps && warp_id == 0) {
                fence_proxy_async_smem();
                issue_q_tma_stage(step + 2, cur_stage);
            }
#endif
        }
    }

    // ========================================================================
    // STAGE C: Inverse WHT_D (`H_D^2 == I_D`), Fold Canonical Multipoles, Inverse RoPE, & Scatter
    // ========================================================================
    apply_wht_mma_acc_inplace<D>(out_acc, tid4, is_dk_warp ? sm_scale : 1.0f);

    if constexpr (!DENSE_MODE && USE_MULTIPOLE) {
        const float* mp_ptr = is_dk_warp ? dK_mp_f32 : dV_mp_f32;
        const int sub_n = min(16, max(0, valid_n - n_tile * 16));
        if (mp_ptr != nullptr && sub_n > 0) {
            const float inv_sub = 1.0f / static_cast<float>(sub_n);
            const int64_t pole_row = (static_cast<int64_t>(b_hkv) * mp_head_poles + (n_brk * 4 + n_tile)) * D;
            const float* pole_vec  = mp_ptr + pole_row;
            #pragma unroll
            for (int dt = 0; dt < DT_TILES; ++dt) {
                int col = dt * 8 + tid4 * 2;
                float2 mp2 = __ldg(reinterpret_cast<const float2*>(pole_vec + col));
                float g0 = mp2.x * inv_sub;
                float g1 = mp2.y * inv_sub;
                if (valid_kv0) { out_acc[dt][0] += g0; out_acc[dt][1] += g1; }
                if (valid_kv1) { out_acc[dt][2] += g0; out_acc[dt][3] += g1; }
            }
        }
    }

    const int32_t* brk_lut = DENSE_MODE ? nullptr : (brick_to_seq + static_cast<int64_t>(n_brk) * BLOCK_N);
    const int32_t s0 = valid_kv0 ? (DENSE_MODE ? (n_brk * BLOCK_N + kv_r0) : __ldg(&brk_lut[kv_r0])) : -1;
    const int32_t s1 = valid_kv1 ? (DENSE_MODE ? (n_brk * BLOCK_N + kv_r1) : __ldg(&brk_lut[kv_r1])) : -1;

    const bool v0_pri = (s0 >= 0 && s0 < kv_pri_seq_len);
    const bool v1_pri = (s1 >= 0 && s1 < kv_pri_seq_len);
    const int32_t aux_s0 = s0 - kv_pri_seq_len;
    const int32_t aux_s1 = s1 - kv_pri_seq_len;

    data_t* pri_base = is_dk_warp ? dk_pri_nhd : dv_pri_nhd;
    data_t* aux_base = is_dk_warp ? dk_aux_nhd : dv_aux_nhd;
    const bool v0_aux = (!v0_pri && aux_base != nullptr && s0 >= 0 && s0 < seq_len && aux_s0 >= 0 && aux_s0 < kv_aux_seq_len);
    const bool v1_aux = (!v1_pri && aux_base != nullptr && s1 >= 0 && s1 < seq_len && aux_s1 >= 0 && aux_s1 < kv_aux_seq_len);

    if (is_dk_warp && rope_mode != ROPE_NONE && cos_sin_k != nullptr) {
        const float* cs0 = (v0_pri || v0_aux)
            ? resolve_rope_cs_row<D>(cos_sin_k, b_idx, s0, h_kv, seq_len,
                                     b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start)
            : nullptr;
        const float* cs1 = (v1_pri || v1_aux)
            ? resolve_rope_cs_row<D>(cos_sin_k, b_idx, s1, h_kv, seq_len,
                                     b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start)
            : nullptr;

        if (rope_mode == ROPE_SPLIT_HALF) {
            constexpr int HALF_DT = DT_TILES / 2;
            #pragma unroll
            for (int dt = 0; dt < HALF_DT; ++dt) {
                int col = dt * 8 + tid4 * 2;
                if (cs0 != nullptr) {
                    float2 c = *reinterpret_cast<const float2*>(&cs0[col]);
                    float2 s = *reinterpret_cast<const float2*>(&cs0[col + D / 2]);
                    float x0 = out_acc[dt][0],           y0 = out_acc[dt + HALF_DT][0];
                    float x1 = out_acc[dt][1],           y1 = out_acc[dt + HALF_DT][1];
                    out_acc[dt][0]           =  c.x * x0 + s.x * y0;
                    out_acc[dt + HALF_DT][0] = -s.x * x0 + c.x * y0;
                    out_acc[dt][1]           =  c.y * x1 + s.y * y1;
                    out_acc[dt + HALF_DT][1] = -s.y * x1 + c.y * y1;
                }
                if (cs1 != nullptr) {
                    float2 c = *reinterpret_cast<const float2*>(&cs1[col]);
                    float2 s = *reinterpret_cast<const float2*>(&cs1[col + D / 2]);
                    float x0 = out_acc[dt][2],           y0 = out_acc[dt + HALF_DT][2];
                    float x1 = out_acc[dt][3],           y1 = out_acc[dt + HALF_DT][3];
                    out_acc[dt][2]           =  c.x * x0 + s.x * y0;
                    out_acc[dt + HALF_DT][2] = -s.x * x0 + c.x * y0;
                    out_acc[dt][3]           =  c.y * x1 + s.y * y1;
                    out_acc[dt + HALF_DT][3] = -s.y * x1 + c.y * y1;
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
                        float x0 = out_acc[dt][0],     y0 = out_acc[dt + 6][0];
                        float x1 = out_acc[dt][1],     y1 = out_acc[dt + 6][1];
                        out_acc[dt][0]     =  c.x * x0 + s.x * y0;
                        out_acc[dt + 6][0] = -s.x * x0 + c.x * y0;
                        out_acc[dt][1]     =  c.y * x1 + s.y * y1;
                        out_acc[dt + 6][1] = -s.y * x1 + c.y * y1;
                    }
                    if (cs1 != nullptr) {
                        float2 c = *reinterpret_cast<const float2*>(&cs1[col]);
                        float2 s = *reinterpret_cast<const float2*>(&cs1[col + 48]);
                        float x0 = out_acc[dt][2],     y0 = out_acc[dt + 6][2];
                        float x1 = out_acc[dt][3],     y1 = out_acc[dt + 6][3];
                        out_acc[dt][2]     =  c.x * x0 + s.x * y0;
                        out_acc[dt + 6][2] = -s.x * x0 + c.x * y0;
                        out_acc[dt][3]     =  c.y * x1 + s.y * y1;
                        out_acc[dt + 6][3] = -s.y * x1 + c.y * y1;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < DT_TILES; ++dt) {
                int col = dt * 8 + tid4 * 2;
                if (cs0 != nullptr) {
                    float2 cs = *reinterpret_cast<const float2*>(&cs0[col]);
                    float xe = out_acc[dt][0], xo = out_acc[dt][1];
                    out_acc[dt][0] =  cs.x * xe + cs.y * xo;
                    out_acc[dt][1] = -cs.y * xe + cs.x * xo;
                }
                if (cs1 != nullptr) {
                    float2 cs = *reinterpret_cast<const float2*>(&cs1[col]);
                    float xe = out_acc[dt][2], xo = out_acc[dt][3];
                    out_acc[dt][2] =  cs.x * xe + cs.y * xo;
                    out_acc[dt][3] = -cs.y * xe + cs.x * xo;
                }
            }
        }
    }

    data_t* out_row0 = v0_pri
        ? (pri_base + ((static_cast<int64_t>(b_idx) * kv_pri_seq_len + s0) * h_kv_stride + h_kv) * D)
        : (v0_aux ? (aux_base + ((static_cast<int64_t>(b_idx) * kv_aux_seq_len + aux_s0) * h_kv_stride + h_kv) * D) : nullptr);
    data_t* out_row1 = v1_pri
        ? (pri_base + ((static_cast<int64_t>(b_idx) * kv_pri_seq_len + s1) * h_kv_stride + h_kv) * D)
        : (v1_aux ? (aux_base + ((static_cast<int64_t>(b_idx) * kv_aux_seq_len + aux_s1) * h_kv_stride + h_kv) * D) : nullptr);

    #pragma unroll
    for (int dt = 0; dt < DT_TILES; ++dt) {
        int col = dt * 8 + tid4 * 2;
        if (out_row0 != nullptr) {
            store_u32_streaming(out_row0 + col, pack_f32x2_to_t2<data_t>(out_acc[dt][0], out_acc[dt][1]));
        }
        if (out_row1 != nullptr) {
            store_u32_streaming(out_row1 + col, pack_f32x2_to_t2<data_t>(out_acc[dt][2], out_acc[dt][3]));
        }
    }
}

} // namespace ray_attn
