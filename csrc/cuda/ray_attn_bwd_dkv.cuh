#pragma once

// Header-isolation rule: no PyTorch/ATen headers in .cu / .cuh files.
#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"

namespace ray_attn {

// ============================================================================
// Key-Parallel Exact BF16/FP16 -> FP32 Backward `dK, dV` Kernel
//   - 8-warp (`256`-thread) symmetric warp-specialized CTA per `(b_hkv, n_brk)`:
//       * Warps `0..3` (`!is_dk_warp`) pin `K_brk` (`32` regs) & `dV_acc` (`64` regs),
//         computing `S = K @ Q^T -> P` (`smem_P_f32`) and `dV += P @ dO`.
//       * Warps `4..7` (`is_dk_warp`)  pin `V_brk` (`32` regs) & `dK_acc` (`64` regs),
//         computing `dP = V @ dO^T -> dS = P * (dP - Delta)` and `dK += dS @ Q`.
//   - Native in-register GQA reduction across all `g = 0..gqa_ratio-1` query heads
//     from transposed-CSR `(h_q, m_sb)` edges with zero global atomics.
//   - Folds query-pass multipole gradients `(dK_mp, dV_mp) / sub_n` (including pulled-back Tier-2 Macro-Poles)
//         onto constituent valid tokens, applies zero-shuffle inverse RoPE on `dK`, and
//         scatters `[dK_pri, dK_aux]` & `[dV_pri, dV_aux]`.
// ============================================================================

template <typename data_t, int D, bool DENSE_MODE, bool USE_MULTIPOLE>
__global__ __launch_bounds__(MMA_THREADS, 1) void ray_attn_bwd_dkv_kernel(
    const data_t* __restrict__ Q_sb,              // [B * H_q, num_q_sb, 128, D]
    const data_t* __restrict__ dO_sb,             // [B * H_q, num_q_sb, 128, D]
    const float* __restrict__ lse_sb,             // [B * H_q, num_q_sb, 128]
    const float* __restrict__ delta_sb,           // [B * H_q, num_q_sb, 128]
    const data_t* __restrict__ K_brk,             // [B * H_kv, num_kv_bricks, 64, D]
    const data_t* __restrict__ V_brk,             // [B * H_kv, num_kv_bricks, 64, D]
    const int32_t* __restrict__ brick_to_seq,     // [num_kv_bricks * 64] (or nullptr in DENSE_MODE)
    const int32_t* __restrict__ fine_brick_valid, // [num_kv_bricks] (or nullptr in DENSE_MODE)
    const int32_t* __restrict__ kv_csr_offsets,   // [B * H_kv, num_kv_bricks + 1] (when !DENSE_MODE)
    const int2* __restrict__ kv_csr_edges,        // [total_edges] -> (h_q, m_sb) (when !DENSE_MODE)
    const float* __restrict__ dK_mp_f32,          // optional [B * H_kv, mp_head_poles, D]
    const float* __restrict__ dV_mp_f32,          // optional [B * H_kv, mp_head_poles, D]
    const float* __restrict__ cos_sin_k,          // optional [B_r, S_r, H_kr, D] (for inverse RoPE on dK)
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
    static_assert(D == 64 || D == 128, "Ray Attention backward dKV supports D=64 or D=128");
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int STAGES      = 2;
    constexpr int SUB_M       = 64;                                 // 64 queries per half-superbrick step
    constexpr int STAGE_BYTES = SUB_M * D * 2;                      // 16,384 B (D=128) | 8,192 B (D=64)
    constexpr int KS_D_STEPS  = D / 16;                             // 8 (D=128)        | 4 (D=64)
    constexpr int DT_TILES    = D / 8;                              // 16 (D=128)       | 8 (D=64)
    constexpr int ROW_U32_STR = D / 2;                              // 64 (D=128)       | 32 (D=64)
    constexpr int ROW_CHUNKS8 = D / 8;                              // 16 (D=128)       | 8 (D=64)
    constexpr int CPY_ITERS   = STAGE_BYTES / (MMA_THREADS * 16);   // 4 (D=128)        | 2 (D=64)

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
    const bool is_dk_warp = (warp_id >= 4); // Warps 0..3 -> dV (pin K), Warps 4..7 -> dK (pin V)
    const int n_tile     = warp_id & 3;     // 0..3 -> 16 KV rows per warp

    const int valid_n = DENSE_MODE
        ? static_cast<int>(max(int32_t(0), min(int32_t(BLOCK_N), seq_len - n_brk * BLOCK_N)))
        : __ldg(&fine_brick_valid[n_brk]);
    if (valid_n <= 0) return;

    const int kv_r0 = n_tile * 16 + group_id;
    const int kv_r1 = kv_r0 + 8;
    const bool valid_kv0 = (kv_r0 < valid_n);
    const bool valid_kv1 = (kv_r1 < valid_n);

    // Unified 32-reg operand fragment (`K` on Warps 0..3, `V` on Warps 4..7)
    uint32_t kv_frag[KS_D_STEPS][4];
    {
        const data_t* kv_src = (is_dk_warp ? V_brk : K_brk) +
            (static_cast<int64_t>(b_hkv) * num_kv_bricks + n_brk) * (BLOCK_N * D);
        const uint32_t* kv_u32 = reinterpret_cast<const uint32_t*>(kv_src);
        #pragma unroll
        for (int ks = 0; ks < KS_D_STEPS; ++ks) {
            int c_u32 = ks * 8 + tid4;
            kv_frag[ks][0] = __ldg(&kv_u32[kv_r0 * ROW_U32_STR + c_u32]);
            kv_frag[ks][1] = __ldg(&kv_u32[kv_r1 * ROW_U32_STR + c_u32]);
            kv_frag[ks][2] = __ldg(&kv_u32[kv_r0 * ROW_U32_STR + c_u32 + 4]);
            kv_frag[ks][3] = __ldg(&kv_u32[kv_r1 * ROW_U32_STR + c_u32 + 4]);
        }
    }

    // Unified 64-reg output accumulator (`dV` on Warps 0..3, `dK_unscaled` on Warps 4..7)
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
        const uint32_t smem_u32_0 = smem_u32_addr(dyn_smem);
        float* smem_P_f32         = reinterpret_cast<float*>(dyn_smem + 2 * STAGES * STAGE_BYTES);
        float* smem_lse_base      = reinterpret_cast<float*>(dyn_smem + 2 * STAGES * STAGE_BYTES + 16384);
        float* smem_delta_base    = smem_lse_base + STAGES * SUB_M;
        const uint32_t slse_u32_0 = smem_u32_addr(smem_lse_base);
        const uint32_t sdel_u32_0 = smem_u32_addr(smem_delta_base);
        const float sm_log2       = sm_scale * LOG2E_F32;

        auto issue_q_stage_loads = [&](int step_idx, int stage_slot) {
            int64_t h_q  = 0;
            int64_t m_sb = 0;
            int     sub  = step_idx & 1;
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

            int64_t q_row_base = ((static_cast<int64_t>(b_idx) * h_q_count + h_q) * num_q_sb + m_sb) * BLOCK_M + sub * SUB_M;
            const data_t* gq   = Q_sb  + q_row_base * D;
            const data_t* gdo  = dO_sb + q_row_base * D;

            uint32_t sq_base  = smem_u32_0 + stage_slot * STAGE_BYTES;
            uint32_t sdo_base = sq_base + STAGES * STAGE_BYTES;

            #pragma unroll
            for (int c = 0; c < CPY_ITERS; ++c) {
                int idx     = c * MMA_THREADS + tid;
                int r       = idx / ROW_CHUNKS8;
                int c8_log  = idx & (ROW_CHUNKS8 - 1);
                int c8_phys = swizzle_b16_col8(r, c8_log);
                cp_async_cg_16B_evict_last(sq_base  + (r * D + c8_phys * 8) * 2, gq  + r * D + c8_log * 8);
                cp_async_cg_16B_evict_last(sdo_base + (r * D + c8_phys * 8) * 2, gdo + r * D + c8_log * 8);
            }
            if (tid < (SUB_M / 4)) {
                cp_async_cg_16B_evict_last(slse_u32_0 + (stage_slot * SUB_M + tid * 4) * 4, lse_sb   + q_row_base + tid * 4);
                cp_async_cg_16B_evict_last(sdel_u32_0 + (stage_slot * SUB_M + tid * 4) * 4, delta_sb + q_row_base + tid * 4);
            }
        };

        int32_t kb0_tag = 0, kb1_tag = 0;
        if constexpr (!DENSE_MODE) {
            if (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0) {
                const int32_t* k_lut = brick_to_seq + static_cast<int64_t>(n_brk) * BLOCK_N;
                kb0_tag = valid_kv0 ? masked_key_token_tag(__ldg(&k_lut[kv_r0]), b_idx, causal_span, causal_prefix, causal_vid_end) : 0;
                kb1_tag = valid_kv1 ? masked_key_token_tag(__ldg(&k_lut[kv_r1]), b_idx, causal_span, causal_prefix, causal_vid_end) : 0;
            }
        }

        issue_q_stage_loads(0, 0);
        cp_async_commit();

        for (int step = 0; step < total_steps; ++step) {
            int cur_stage = step & 1;
            if (step + 1 < total_steps) {
                issue_q_stage_loads(step + 1, (step + 1) & 1);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const uint32_t sq_stage  = smem_u32_0 + cur_stage * STAGE_BYTES;
            const uint32_t sdo_stage = sq_stage + STAGES * STAGE_BYTES;
            const float*   lse_cur   = smem_lse_base   + cur_stage * SUB_M;
            const float*   del_cur   = smem_delta_base + cur_stage * SUB_M;

            // Phase 1: Warps 0..3 compute `S = K @ Q^T -> P`; Warps 4..7 compute `dP = V @ dO^T -> dP - Delta`
            // Accumulate all 4 `ks_n` sub-tiles (`8` independent m16n8k16 accumulators/warp) across `ks`
            // to hide Blackwell `sm_120` Tensor-Core MMA accumulator RAW latency completely.
            const uint32_t src_phase1 = is_dk_warp ? sdo_stage : sq_stage;
            uint32_t w_frag[4][4];
            float    m_acc[4][2][4];
            #pragma unroll
            for (int ks_n = 0; ks_n < 4; ++ks_n) {
                m_acc[ks_n][0][0] = 0.0f; m_acc[ks_n][0][1] = 0.0f;
                m_acc[ks_n][0][2] = 0.0f; m_acc[ks_n][0][3] = 0.0f;
                m_acc[ks_n][1][0] = 0.0f; m_acc[ks_n][1][1] = 0.0f;
                m_acc[ks_n][1][2] = 0.0f; m_acc[ks_n][1][3] = 0.0f;
            }

            #pragma unroll
            for (int ks = 0; ks < KS_D_STEPS; ++ks) {
                #pragma unroll
                for (int ks_n = 0; ks_n < 4; ++ks_n) {
                    int r_x4   = ks_n * 16 + ((lane >> 4) * 8) + ld_r8;
                    int phys_r = swizzle_b16_col8(r_x4, ks * 2 + ld_c1);
                    uint32_t b0[2], b1[2];
                    ldmatrix_x4_b16(b0[0], b0[1], b1[0], b1[1], src_phase1 + (r_x4 * D + phys_r * 8) * 2);
                    mma_m16n8k16_t_f32<data_t>(m_acc[ks_n][0], kv_frag[ks], b0, m_acc[ks_n][0]);
                    mma_m16n8k16_t_f32<data_t>(m_acc[ks_n][1], kv_frag[ks], b1, m_acc[ks_n][1]);
                }
            }

            #pragma unroll
            for (int ks_n = 0; ks_n < 4; ++ks_n) {
                const int col0_0 = (2 * ks_n)     * 8 + tid4 * 2;
                const int col0_1 = (2 * ks_n + 1) * 8 + tid4 * 2;

                if (!is_dk_warp) {
                    float l00 = lse_cur[col0_0]     * LOG2E_F32;
                    float l01 = lse_cur[col0_0 + 1] * LOG2E_F32;
                    float l10 = lse_cur[col0_1]     * LOG2E_F32;
                    float l11 = lse_cur[col0_1 + 1] * LOG2E_F32;

                    bool ok0_00 = valid_kv0, ok0_01 = valid_kv0, ok1_00 = valid_kv1, ok1_01 = valid_kv1;
                    bool ok0_10 = valid_kv0, ok0_11 = valid_kv0, ok1_10 = valid_kv1, ok1_11 = valid_kv1;
                    if constexpr (!DENSE_MODE) {
                        if (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0) {
                            int2 cur_edge = __ldg(&kv_csr_edges[csr_start + (step >> 1)]);
                            if ((cur_edge.x & CAUSAL_BRK_MASK_FLAG) != 0) {
                                const int32_t* q_lut = brick_to_seq + static_cast<int64_t>(cur_edge.y) * BLOCK_M + (step & 1) * SUB_M;
                                int32_t qb00 = masked_query_token_tag(__ldg(&q_lut[col0_0]),     b_idx, causal_span, causal_prefix, causal_vid_end);
                                int32_t qb01 = masked_query_token_tag(__ldg(&q_lut[col0_0 + 1]), b_idx, causal_span, causal_prefix, causal_vid_end);
                                int32_t qb10 = masked_query_token_tag(__ldg(&q_lut[col0_1]),     b_idx, causal_span, causal_prefix, causal_vid_end);
                                int32_t qb11 = masked_query_token_tag(__ldg(&q_lut[col0_1 + 1]), b_idx, causal_span, causal_prefix, causal_vid_end);
                                ok0_00 = ok0_00 && is_masked_pair_allowed(qb00, kb0_tag, causal_span);
                                ok0_01 = ok0_01 && is_masked_pair_allowed(qb01, kb0_tag, causal_span);
                                ok1_00 = ok1_00 && is_masked_pair_allowed(qb00, kb1_tag, causal_span);
                                ok1_01 = ok1_01 && is_masked_pair_allowed(qb01, kb1_tag, causal_span);
                                ok0_10 = ok0_10 && is_masked_pair_allowed(qb10, kb0_tag, causal_span);
                                ok0_11 = ok0_11 && is_masked_pair_allowed(qb11, kb0_tag, causal_span);
                                ok1_10 = ok1_10 && is_masked_pair_allowed(qb10, kb1_tag, causal_span);
                                ok1_11 = ok1_11 && is_masked_pair_allowed(qb11, kb1_tag, causal_span);
                            }
                        }
                    }

                    float p00 = ok0_00 ? fast_exp2f(m_acc[ks_n][0][0] * sm_log2 - l00) : 0.0f;
                    float p01 = ok0_01 ? fast_exp2f(m_acc[ks_n][0][1] * sm_log2 - l01) : 0.0f;
                    float p02 = ok1_00 ? fast_exp2f(m_acc[ks_n][0][2] * sm_log2 - l00) : 0.0f;
                    float p03 = ok1_01 ? fast_exp2f(m_acc[ks_n][0][3] * sm_log2 - l01) : 0.0f;

                    float p10 = ok0_10 ? fast_exp2f(m_acc[ks_n][1][0] * sm_log2 - l10) : 0.0f;
                    float p11 = ok0_11 ? fast_exp2f(m_acc[ks_n][1][1] * sm_log2 - l11) : 0.0f;
                    float p12 = ok1_10 ? fast_exp2f(m_acc[ks_n][1][2] * sm_log2 - l10) : 0.0f;
                    float p13 = ok1_11 ? fast_exp2f(m_acc[ks_n][1][3] * sm_log2 - l11) : 0.0f;

                    w_frag[ks_n][0] = pack_f32x2_to_t2<data_t>(p00, p01);
                    w_frag[ks_n][1] = pack_f32x2_to_t2<data_t>(p02, p03);
                    w_frag[ks_n][2] = pack_f32x2_to_t2<data_t>(p10, p11);
                    w_frag[ks_n][3] = pack_f32x2_to_t2<data_t>(p12, p13);

                    float* p_slot = smem_P_f32 + (n_tile * 4 + ks_n) * 256 + lane;
                    p_slot[0 * 32] = p00; p_slot[1 * 32] = p01;
                    p_slot[2 * 32] = p02; p_slot[3 * 32] = p03;
                    p_slot[4 * 32] = p10; p_slot[5 * 32] = p11;
                    p_slot[6 * 32] = p12; p_slot[7 * 32] = p13;
                } else {
                    float d00 = del_cur[col0_0];
                    float d01 = del_cur[col0_0 + 1];
                    float d10 = del_cur[col0_1];
                    float d11 = del_cur[col0_1 + 1];

                    m_acc[ks_n][0][0] -= d00;
                    m_acc[ks_n][0][1] -= d01;
                    m_acc[ks_n][0][2] -= d00;
                    m_acc[ks_n][0][3] -= d01;
                    m_acc[ks_n][1][0] -= d10;
                    m_acc[ks_n][1][1] -= d11;
                    m_acc[ks_n][1][2] -= d10;
                    m_acc[ks_n][1][3] -= d11;
                }
            }
            __syncthreads();

            if (is_dk_warp) {
                #pragma unroll
                for (int ks_n = 0; ks_n < 4; ++ks_n) {
                    const float* p_slot = smem_P_f32 + (n_tile * 4 + ks_n) * 256 + lane;
                    w_frag[ks_n][0] = pack_f32x2_to_t2<data_t>(p_slot[0 * 32] * m_acc[ks_n][0][0], p_slot[1 * 32] * m_acc[ks_n][0][1]);
                    w_frag[ks_n][1] = pack_f32x2_to_t2<data_t>(p_slot[2 * 32] * m_acc[ks_n][0][2], p_slot[3 * 32] * m_acc[ks_n][0][3]);
                    w_frag[ks_n][2] = pack_f32x2_to_t2<data_t>(p_slot[4 * 32] * m_acc[ks_n][1][0], p_slot[5 * 32] * m_acc[ks_n][1][1]);
                    w_frag[ks_n][3] = pack_f32x2_to_t2<data_t>(p_slot[6 * 32] * m_acc[ks_n][1][2], p_slot[7 * 32] * m_acc[ks_n][1][3]);
                }
            }

            // Phase 2: Warps 0..3 compute `dV += P @ dO`; Warps 4..7 compute `dK += dS @ Q`
            const uint32_t src_phase2 = is_dk_warp ? sq_stage : sdo_stage;
            #pragma unroll
            for (int ks_n = 0; ks_n < 4; ++ks_n) {
                int qr = ks_n * 16 + ld_c1 * 8 + ld_r8;
                #pragma unroll
                for (int dtp = 0; dtp < DT_TILES / 2; ++dtp) {
                    int dt_col  = 2 * dtp + (lane >> 4);
                    int phys_c8 = swizzle_b16_col8(qr, dt_col);
                    uint32_t xt0[2], xt1[2];
                    ldmatrix_x4_trans_b16(xt0[0], xt0[1], xt1[0], xt1[1], src_phase2 + (qr * D + phys_c8 * 8) * 2);
                    mma_m16n8k16_t_f32<data_t>(out_acc[2 * dtp],     w_frag[ks_n], xt0, out_acc[2 * dtp]);
                    mma_m16n8k16_t_f32<data_t>(out_acc[2 * dtp + 1], w_frag[ks_n], xt1, out_acc[2 * dtp + 1]);
                }
            }
            __syncthreads();
        }
    }

    // ========================================================================
    // STAGE C: Scale `dK`, Fold Multipole Gradients, Inverse RoPE (`dK`), & Scatter
    // ========================================================================
    if (is_dk_warp) {
        #pragma unroll
        for (int dt = 0; dt < DT_TILES; ++dt) {
            out_acc[dt][0] *= sm_scale;
            out_acc[dt][1] *= sm_scale;
            out_acc[dt][2] *= sm_scale;
            out_acc[dt][3] *= sm_scale;
        }
    }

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
    const int32_t s0 = valid_kv0
        ? (DENSE_MODE ? (n_brk * BLOCK_N + kv_r0) : __ldg(&brk_lut[kv_r0]))
        : -1;
    const int32_t s1 = valid_kv1
        ? (DENSE_MODE ? (n_brk * BLOCK_N + kv_r1) : __ldg(&brk_lut[kv_r1]))
        : -1;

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
        } else { // ROPE_INTERLEAVED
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

    __syncthreads();

    data_t* out_row0 = v0_pri
        ? (pri_base + ((static_cast<int64_t>(b_idx) * kv_pri_seq_len + s0) * h_kv_stride + h_kv) * D)
        : (v0_aux ? (aux_base + ((static_cast<int64_t>(b_idx) * kv_aux_seq_len + aux_s0) * h_kv_stride + h_kv) * D) : nullptr);
    data_t* out_row1 = v1_pri
        ? (pri_base + ((static_cast<int64_t>(b_idx) * kv_pri_seq_len + s1) * h_kv_stride + h_kv) * D)
        : (v1_aux ? (aux_base + ((static_cast<int64_t>(b_idx) * kv_aux_seq_len + aux_s1) * h_kv_stride + h_kv) * D) : nullptr);

    if (__any_sync(0xffffffffu, out_row0 != nullptr || out_row1 != nullptr)) {
        constexpr int WARP_EPILOGUE_BYTES = 16 * D * 2;
        epilogue_store_mma_warp_tile_streaming<data_t, D>(
            dyn_smem + warp_id * WARP_EPILOGUE_BYTES,
            out_acc, out_row0, out_row1, lane
        );
    }
}

} // namespace ray_attn
