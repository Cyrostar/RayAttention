#pragma once

// ============================================================================
// Blackwell (`SM120a`) Block-Scaled `NVFP4` (`OMMA.SF.16864`) Forward Kernels
//   - Supports `D in {64, 96, 128, 256}`:
//       * `D in {64, 96, 128}`: 4 Warps/CTA (`128` threads), `MT = 2`, `2 CTAs / SM`
//       * `D == 256`:           8 Warps/CTA (`256` threads), `MT = 1`, `1 CTA / SM`
//   - Modes:
//       * `PURE_QK_FP4 == false` (`pv_fp4=True`):
//           `WHT-INT8` `Q @ K^T` (`IMMA.16832`) + `BrickMean1` / `<bos>`-Outlier-Compensated `NVFP4` `P @ dV`
//       * `PURE_QK_FP4 == true`  (`nvfp4=True`):
//           4-Stage Hardware TMA (`UBLKCP.S.G`) + `WHT-NVFP4` `Q @ K^T` (`OMMA.SF.16864`) +
//           `BrickMean1` / `<bos>`-Outlier-Compensated `NVFP4` `P @ dV`, with automatic
//           per-KV-head crest fallback (`v_scale[0] < 0`) to `WHT-INT8 QK + NVFP4 PV`.
//   - Zero-Spill Guarantee:
//       Exponent-fused `UE4M3` Softmax scale (`compute_exp_fused_ue4m3`) + post-`s_u`
//       `BrickMean1` & `r_out0` epilogue keep all 48 kernel instantiations <= 255 regs (`0 B` spills).
// ============================================================================

#include "ray_attn_mma_fwd.cuh"

namespace ray_attn {

constexpr uint32_t max_const_u32(uint32_t a, uint32_t b) {
    return (a > b) ? a : b;
}

template <int D, bool QK_IS_FP4>
__host__ __device__ constexpr size_t nvfp4_cta_smem_bytes() {
    constexpr uint32_t KS_FP4       = (D + 63) / 64;
    constexpr uint32_t FP4_ROW_B    = KS_FP4 * 32u;
    constexpr uint32_t SF_ROW_B     = KS_FP4 * 4u;
    constexpr uint32_t STAGES       = (QK_IS_FP4 || D == 64) ? 4u : 2u;
    constexpr uint32_t STAGE_K_B    = QK_IS_FP4
        ? static_cast<uint32_t>(BLOCK_N) * (FP4_ROW_B + SF_ROW_B)
        : static_cast<uint32_t>(BLOCK_N * D);
    constexpr uint32_t STAGE_V_B    = static_cast<uint32_t>(PackedVBrickLayout<D>::TOTAL_BYTES);
    constexpr uint32_t V_RAW_STRIDE = static_cast<uint32_t>((D == 96) ? (D + 16) : (D + 32));
    constexpr uint32_t STAGE_A_MIN  = static_cast<uint32_t>(BLOCK_N * D + D * BLOCK_N)
                                    + static_cast<uint32_t>(BLOCK_N) * V_RAW_STRIDE + 1024u;
    constexpr uint32_t KV_POOL_B    = max_const_u32(STAGES * (STAGE_K_B + STAGE_V_B), STAGE_A_MIN);
    constexpr uint32_t Q_SMEM_B     = QK_IS_FP4
        ? static_cast<uint32_t>(BLOCK_M) * (FP4_ROW_B + SF_ROW_B)
        : static_cast<uint32_t>(BLOCK_M * D);
    constexpr uint32_t STAGE_SC_B   = static_cast<uint32_t>(BLOCK_N * sizeof(float));
    return static_cast<size_t>(KV_POOL_B + Q_SMEM_B + STAGES * STAGE_SC_B + 128u);
}

template <int D, bool PURE_QK_FP4>
__host__ __device__ constexpr size_t fwd_nvfp4_smem_bytes() {
    if constexpr (PURE_QK_FP4) {
        constexpr size_t s_fp4 = nvfp4_cta_smem_bytes<D, true>();
        constexpr size_t s_fb  = nvfp4_cta_smem_bytes<D, false>();
        return (s_fp4 > s_fb) ? s_fp4 : s_fb;
    } else {
        return nvfp4_cta_smem_bytes<D, false>();
    }
}

template <typename data_t, int D>
__device__ __forceinline__ void nvfp4_stage_c_epilogue(
    uint8_t* dyn_smem,
    float o_acc[mma_fwd_mt_tiles<D>()][D / 8][4],
    const float m_max[mma_fwd_mt_tiles<D>()][2],
    const float l_part[mma_fwd_mt_tiles<D>()][2],
    const int32_t* brick_to_seq,
    const float* v_scale,
    const data_t* gate_logits_bsh,
    data_t* output_nhd,
    data_t* output_aux_nhd,
    float* lse_bhs,
    float* out_scale_pri,
    float* out_scale_aux,
    int32_t seq_len,
    int32_t out_seq_offset,
    int32_t out_seq_len,
    int32_t aux_seq_len,
    int32_t h_q_count,
    int32_t h_q_stride,
    int32_t h_kv_count,
    int32_t h_kv_stats_stride,
    int32_t m_sb_start)
{
    constexpr int FWD_WARP_M = mma_fwd_warp_m<D>();
    constexpr int MT         = mma_fwd_mt_tiles<D>();
    constexpr int DT_TILES   = D / 8;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int group_id = lane >> 2;
    const int tid4     = lane & 3;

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

        float inv_d0 = fast_rcpf_pos(l0);
        float inv_d1 = fast_rcpf_pos(l1);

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
                    float vs0 = fabsf(__ldg(&vs_head[col]));
                    float vs1 = fabsf(__ldg(&vs_head[col + 1]));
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
                float vs0 = fabsf(__ldg(&vs_head[col]));
                float vs1 = fabsf(__ldg(&vs_head[col + 1]));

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
            const float inv_sc0 = fast_rcpf_pos(sc0);
            const float inv_sc1 = fast_rcpf_pos(sc1);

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

// Shared Stage-B Online Softmax + `NVFP4` `PV` + `BrickMean1` + `r_out0` Accumulation
template <int D, int MT>
__device__ __forceinline__ void nvfp4_softmax_pv_step(
    QkFrag s_u[MT][8],
    const float brk_m[MT][2],
    float m_max[MT][2],
    float l_part[MT][2],
    float o_acc[MT][D / 8][4],
    const uint8_t* v_stage_p,
    uint32_t sv_stage,
    bool all_unmasked,
    int group_id,
    int tid4,
    int ld_r8,
    int ld_c1)
{
    constexpr int DT_TILES = D / 8;
    using VLayout = PackedVBrickLayout<D>;

    bool thread_nz = false;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        thread_nz = thread_nz || (brk_m[mt][0] > m_max[mt][0] - 15.5f) || (brk_m[mt][1] > m_max[mt][1] - 15.5f);
    }
    if (!__any_sync(0xffffffffu, thread_nz)) {
        return;
    }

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

    const int r_out0 = *reinterpret_cast<const int*>(
        v_stage_p + VLayout::DV_BYTES + VLayout::SF_BYTES + VLayout::MEAN_BYTES + VLayout::OUT_BYTES
    );
    uint32_t packed_po[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) packed_po[mt] = 0u;

    if (r_out0 >= 0) {
        int nt_o   = r_out0 >> 3;
        int src_t4 = (r_out0 >> 1) & 3;
        int pair_o = r_out0 & 1;
        int src_ln = (group_id << 2) | src_t4;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float my_s0 = 0.0f, my_s1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt == nt_o) {
                    my_s0 = pair_o ? s_u[mt][nt].f[1] : s_u[mt][nt].f[0];
                    my_s1 = pair_o ? s_u[mt][nt].f[3] : s_u[mt][nt].f[2];
                    if (tid4 == src_t4) {
                        if (pair_o) { s_u[mt][nt].f[1] = -1e30f; s_u[mt][nt].f[3] = -1e30f; }
                        else        { s_u[mt][nt].f[0] = -1e30f; s_u[mt][nt].f[2] = -1e30f; }
                    }
                }
            }
            float s0_b = __shfl_sync(0xffffffffu, my_s0, src_ln);
            float s1_b = __shfl_sync(0xffffffffu, my_s1, src_ln);
            float po0  = (s0_b > -1e20f) ? fast_exp2f(s0_b - (m_max[mt][0] - 5.0f)) : 0.0f;
            float po1  = (s1_b > -1e20f) ? fast_exp2f(s1_b - (m_max[mt][1] - 5.0f)) : 0.0f;
            if (tid4 == 0) {
                l_part[mt][0] += po0;
                l_part[mt][1] += po1;
            }
            __half2 h2 = __floats2half2_rn(po0, po1);
            packed_po[mt] = *reinterpret_cast<uint32_t*>(&h2);
        }
    }

    uint32_t p_fp4[MT][4];
    uint32_t p_sfa[MT];
    float    w_mean[MT][2];

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float sm0_r0 = -1e30f, sm0_r1 = -1e30f;
        float sm1_r0 = -1e30f, sm1_r1 = -1e30f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm0_r0 = fmaxf(sm0_r0, fmaxf(s_u[mt][i].f[0],     s_u[mt][i].f[1]));
            sm0_r1 = fmaxf(sm0_r1, fmaxf(s_u[mt][i].f[2],     s_u[mt][i].f[3]));
            sm1_r0 = fmaxf(sm1_r0, fmaxf(s_u[mt][4 + i].f[0], s_u[mt][4 + i].f[1]));
            sm1_r1 = fmaxf(sm1_r1, fmaxf(s_u[mt][4 + i].f[2], s_u[mt][4 + i].f[3]));
        }
        sm0_r0 = fmaxf(sm0_r0, __shfl_xor_sync(0xffffffffu, sm0_r0, 1));
        sm0_r1 = fmaxf(sm0_r1, __shfl_xor_sync(0xffffffffu, sm0_r1, 1));
        sm1_r0 = fmaxf(sm1_r0, __shfl_xor_sync(0xffffffffu, sm1_r0, 1));
        sm1_r1 = fmaxf(sm1_r1, __shfl_xor_sync(0xffffffffu, sm1_r1, 1));

        float sh0_r0, sc0_r0, sh0_r1, sc0_r1, sh1_r0, sc1_r0, sh1_r1, sc1_r1;
        uint8_t sf0_r0 = compute_exp_fused_ue4m3(sm0_r0, m_max[mt][0], sh0_r0, sc0_r0);
        uint8_t sf0_r1 = compute_exp_fused_ue4m3(sm0_r1, m_max[mt][1], sh0_r1, sc0_r1);
        uint8_t sf1_r0 = compute_exp_fused_ue4m3(sm1_r0, m_max[mt][0], sh1_r0, sc1_r0);
        uint8_t sf1_r1 = compute_exp_fused_ue4m3(sm1_r1, m_max[mt][1], sh1_r1, sc1_r1);

        uint32_t my_sf = ((tid4 & 1) == 0)
            ? (static_cast<uint32_t>(sf0_r0) | (static_cast<uint32_t>(sf1_r0) << 16))
            : (static_cast<uint32_t>(sf0_r1) | (static_cast<uint32_t>(sf1_r1) << 16));
        uint32_t peer_sf = __shfl_xor_sync(0xffffffffu, my_sf, 2);
        p_sfa[mt] = ((tid4 & 2) == 0) ? (my_sf | (peer_sf << 8)) : (peer_sf | (my_sf << 8));

        float lp0 = 0.0f, lp1 = 0.0f;
        if (all_unmasked && r_out0 < 0) {
            {
                float p0 = fast_exp2f(s_u[mt][0].f[0] - sh0_r0), p1 = fast_exp2f(s_u[mt][0].f[1] - sh0_r0);
                float p2 = fast_exp2f(s_u[mt][1].f[0] - sh0_r0), p3 = fast_exp2f(s_u[mt][1].f[1] - sh0_r0);
                float p4 = fast_exp2f(s_u[mt][2].f[0] - sh0_r0), p5 = fast_exp2f(s_u[mt][2].f[1] - sh0_r0);
                float p6 = fast_exp2f(s_u[mt][3].f[0] - sh0_r0), p7 = fast_exp2f(s_u[mt][3].f[1] - sh0_r0);
                lp0 = fmaf(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)), sc0_r0, lp0);
                p_fp4[mt][0] = pack_f32x8_to_e2m1x8(p0, p1, p2, p3, p4, p5, p6, p7);
            }
            {
                float q0 = fast_exp2f(s_u[mt][0].f[2] - sh0_r1), q1 = fast_exp2f(s_u[mt][0].f[3] - sh0_r1);
                float q2 = fast_exp2f(s_u[mt][1].f[2] - sh0_r1), q3 = fast_exp2f(s_u[mt][1].f[3] - sh0_r1);
                float q4 = fast_exp2f(s_u[mt][2].f[2] - sh0_r1), q5 = fast_exp2f(s_u[mt][2].f[3] - sh0_r1);
                float q6 = fast_exp2f(s_u[mt][3].f[2] - sh0_r1), q7 = fast_exp2f(s_u[mt][3].f[3] - sh0_r1);
                lp1 = fmaf(((q0 + q1) + (q2 + q3)) + ((q4 + q5) + (q6 + q7)), sc0_r1, lp1);
                p_fp4[mt][1] = pack_f32x8_to_e2m1x8(q0, q1, q2, q3, q4, q5, q6, q7);
            }
            {
                float p0 = fast_exp2f(s_u[mt][4].f[0] - sh1_r0), p1 = fast_exp2f(s_u[mt][4].f[1] - sh1_r0);
                float p2 = fast_exp2f(s_u[mt][5].f[0] - sh1_r0), p3 = fast_exp2f(s_u[mt][5].f[1] - sh1_r0);
                float p4 = fast_exp2f(s_u[mt][6].f[0] - sh1_r0), p5 = fast_exp2f(s_u[mt][6].f[1] - sh1_r0);
                float p6 = fast_exp2f(s_u[mt][7].f[0] - sh1_r0), p7 = fast_exp2f(s_u[mt][7].f[1] - sh1_r0);
                lp0 = fmaf(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)), sc1_r0, lp0);
                p_fp4[mt][2] = pack_f32x8_to_e2m1x8(p0, p1, p2, p3, p4, p5, p6, p7);
            }
            {
                float q0 = fast_exp2f(s_u[mt][4].f[2] - sh1_r1), q1 = fast_exp2f(s_u[mt][4].f[3] - sh1_r1);
                float q2 = fast_exp2f(s_u[mt][5].f[2] - sh1_r1), q3 = fast_exp2f(s_u[mt][5].f[3] - sh1_r1);
                float q4 = fast_exp2f(s_u[mt][6].f[2] - sh1_r1), q5 = fast_exp2f(s_u[mt][6].f[3] - sh1_r1);
                float q6 = fast_exp2f(s_u[mt][7].f[2] - sh1_r1), q7 = fast_exp2f(s_u[mt][7].f[3] - sh1_r1);
                lp1 = fmaf(((q0 + q1) + (q2 + q3)) + ((q4 + q5) + (q6 + q7)), sc1_r1, lp1);
                p_fp4[mt][3] = pack_f32x8_to_e2m1x8(q0, q1, q2, q3, q4, q5, q6, q7);
            }
        } else {
            {
                float p0 = (s_u[mt][0].f[0] > -1e20f) ? fast_exp2f(s_u[mt][0].f[0] - sh0_r0) : 0.0f;
                float p1 = (s_u[mt][0].f[1] > -1e20f) ? fast_exp2f(s_u[mt][0].f[1] - sh0_r0) : 0.0f;
                float p2 = (s_u[mt][1].f[0] > -1e20f) ? fast_exp2f(s_u[mt][1].f[0] - sh0_r0) : 0.0f;
                float p3 = (s_u[mt][1].f[1] > -1e20f) ? fast_exp2f(s_u[mt][1].f[1] - sh0_r0) : 0.0f;
                float p4 = (s_u[mt][2].f[0] > -1e20f) ? fast_exp2f(s_u[mt][2].f[0] - sh0_r0) : 0.0f;
                float p5 = (s_u[mt][2].f[1] > -1e20f) ? fast_exp2f(s_u[mt][2].f[1] - sh0_r0) : 0.0f;
                float p6 = (s_u[mt][3].f[0] > -1e20f) ? fast_exp2f(s_u[mt][3].f[0] - sh0_r0) : 0.0f;
                float p7 = (s_u[mt][3].f[1] > -1e20f) ? fast_exp2f(s_u[mt][3].f[1] - sh0_r0) : 0.0f;
                lp0 = fmaf(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)), sc0_r0, lp0);
                p_fp4[mt][0] = pack_f32x8_to_e2m1x8(p0, p1, p2, p3, p4, p5, p6, p7);
            }
            {
                float q0 = (s_u[mt][0].f[2] > -1e20f) ? fast_exp2f(s_u[mt][0].f[2] - sh0_r1) : 0.0f;
                float q1 = (s_u[mt][0].f[3] > -1e20f) ? fast_exp2f(s_u[mt][0].f[3] - sh0_r1) : 0.0f;
                float q2 = (s_u[mt][1].f[2] > -1e20f) ? fast_exp2f(s_u[mt][1].f[2] - sh0_r1) : 0.0f;
                float q3 = (s_u[mt][1].f[3] > -1e20f) ? fast_exp2f(s_u[mt][1].f[3] - sh0_r1) : 0.0f;
                float q4 = (s_u[mt][2].f[2] > -1e20f) ? fast_exp2f(s_u[mt][2].f[2] - sh0_r1) : 0.0f;
                float q5 = (s_u[mt][2].f[3] > -1e20f) ? fast_exp2f(s_u[mt][2].f[3] - sh0_r1) : 0.0f;
                float q6 = (s_u[mt][3].f[2] > -1e20f) ? fast_exp2f(s_u[mt][3].f[2] - sh0_r1) : 0.0f;
                float q7 = (s_u[mt][3].f[3] > -1e20f) ? fast_exp2f(s_u[mt][3].f[3] - sh0_r1) : 0.0f;
                lp1 = fmaf(((q0 + q1) + (q2 + q3)) + ((q4 + q5) + (q6 + q7)), sc0_r1, lp1);
                p_fp4[mt][1] = pack_f32x8_to_e2m1x8(q0, q1, q2, q3, q4, q5, q6, q7);
            }
            {
                float p0 = (s_u[mt][4].f[0] > -1e20f) ? fast_exp2f(s_u[mt][4].f[0] - sh1_r0) : 0.0f;
                float p1 = (s_u[mt][4].f[1] > -1e20f) ? fast_exp2f(s_u[mt][4].f[1] - sh1_r0) : 0.0f;
                float p2 = (s_u[mt][5].f[0] > -1e20f) ? fast_exp2f(s_u[mt][5].f[0] - sh1_r0) : 0.0f;
                float p3 = (s_u[mt][5].f[1] > -1e20f) ? fast_exp2f(s_u[mt][5].f[1] - sh1_r0) : 0.0f;
                float p4 = (s_u[mt][6].f[0] > -1e20f) ? fast_exp2f(s_u[mt][6].f[0] - sh1_r0) : 0.0f;
                float p5 = (s_u[mt][6].f[1] > -1e20f) ? fast_exp2f(s_u[mt][6].f[1] - sh1_r0) : 0.0f;
                float p6 = (s_u[mt][7].f[0] > -1e20f) ? fast_exp2f(s_u[mt][7].f[0] - sh1_r0) : 0.0f;
                float p7 = (s_u[mt][7].f[1] > -1e20f) ? fast_exp2f(s_u[mt][7].f[1] - sh1_r0) : 0.0f;
                lp0 = fmaf(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)), sc1_r0, lp0);
                p_fp4[mt][2] = pack_f32x8_to_e2m1x8(p0, p1, p2, p3, p4, p5, p6, p7);
            }
            {
                float q0 = (s_u[mt][4].f[2] > -1e20f) ? fast_exp2f(s_u[mt][4].f[2] - sh1_r1) : 0.0f;
                float q1 = (s_u[mt][4].f[3] > -1e20f) ? fast_exp2f(s_u[mt][4].f[3] - sh1_r1) : 0.0f;
                float q2 = (s_u[mt][5].f[2] > -1e20f) ? fast_exp2f(s_u[mt][5].f[2] - sh1_r1) : 0.0f;
                float q3 = (s_u[mt][5].f[3] > -1e20f) ? fast_exp2f(s_u[mt][5].f[3] - sh1_r1) : 0.0f;
                float q4 = (s_u[mt][6].f[2] > -1e20f) ? fast_exp2f(s_u[mt][6].f[2] - sh1_r1) : 0.0f;
                float q5 = (s_u[mt][6].f[3] > -1e20f) ? fast_exp2f(s_u[mt][6].f[3] - sh1_r1) : 0.0f;
                float q6 = (s_u[mt][7].f[2] > -1e20f) ? fast_exp2f(s_u[mt][7].f[2] - sh1_r1) : 0.0f;
                float q7 = (s_u[mt][7].f[3] > -1e20f) ? fast_exp2f(s_u[mt][7].f[3] - sh1_r1) : 0.0f;
                lp1 = fmaf(((q0 + q1) + (q2 + q3)) + ((q4 + q5) + (q6 + q7)), sc1_r1, lp1);
                p_fp4[mt][3] = pack_f32x8_to_e2m1x8(q0, q1, q2, q3, q4, q5, q6, q7);
            }
        }

        l_part[mt][0] += lp0;
        l_part[mt][1] += lp1;

        float w0 = lp0 + __shfl_xor_sync(0xffffffffu, lp0, 1);
        w0 += __shfl_xor_sync(0xffffffffu, w0, 2);
        float w1 = lp1 + __shfl_xor_sync(0xffffffffu, lp1, 1);
        w1 += __shfl_xor_sync(0xffffffffu, w1, 2);
        w_mean[mt][0] = w0;
        w_mean[mt][1] = w1;
    }

    // Compiler fence ensuring `s_u` (`64` regs on `MT=2`) is retired before loading `dV` & `V_mean1`
    asm volatile("" ::: "memory");

    const uint32_t* v_sf_u32  = reinterpret_cast<const uint32_t*>(v_stage_p + VLayout::DV_BYTES);
    const __half2*  v_mean_h2 = reinterpret_cast<const __half2*>(v_stage_p + VLayout::DV_BYTES + VLayout::SF_BYTES);

    #pragma unroll
    for (int dg = 0; dg < DT_TILES / 4; ++dg) {
        uint32_t vb[4][2];
        uint32_t sfb[4];
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int dt = dg * 4 + di;
            int vr = dt * 8 + ld_r8;
            ldmatrix_x2_b16(vb[di][0], vb[di][1], sv_stage + vr * 32 + swizzle_32B_col16(vr, ld_c1) * 16);
            sfb[di] = v_sf_u32[dt * 8 + group_id];
        }
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int dt = dg * 4 + di;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_m16n8k64_nvfp4_f32(o_acc[mt][dt], p_fp4[mt], vb[di], o_acc[mt][dt], p_sfa[mt], sfb[di]);
            }
        }
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            const int dt = dg * 4 + di;
            float2 vm = __half22float2(v_mean_h2[dt * 4 + tid4]);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                o_acc[mt][dt][0] = fmaf(w_mean[mt][0], vm.x, o_acc[mt][dt][0]);
                o_acc[mt][dt][1] = fmaf(w_mean[mt][0], vm.y, o_acc[mt][dt][1]);
                o_acc[mt][dt][2] = fmaf(w_mean[mt][1], vm.x, o_acc[mt][dt][2]);
                o_acc[mt][dt][3] = fmaf(w_mean[mt][1], vm.y, o_acc[mt][dt][3]);
            }
        }
    }

    if (r_out0 >= 0) {
        const __half2* vo_h2 = reinterpret_cast<const __half2*>(
            v_stage_p + VLayout::DV_BYTES + VLayout::SF_BYTES + VLayout::MEAN_BYTES
        );
        #pragma unroll
        for (int dt = 0; dt < DT_TILES; ++dt) {
            float2 vo = __half22float2(vo_h2[dt * 4 + tid4]);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                float2 po_m = __half22float2(*reinterpret_cast<const __half2*>(&packed_po[mt]));
                o_acc[mt][dt][0] = fmaf(po_m.x, vo.x, o_acc[mt][dt][0]);
                o_acc[mt][dt][1] = fmaf(po_m.x, vo.y, o_acc[mt][dt][1]);
                o_acc[mt][dt][2] = fmaf(po_m.y, vo.x, o_acc[mt][dt][2]);
                o_acc[mt][dt][3] = fmaf(po_m.y, vo.y, o_acc[mt][dt][3]);
            }
        }
    }
}

// ============================================================================
// 1. Dense `NVFP4` CTA Body (`QK_IS_FP4 == true`: 4-Stage TMA NVFP4 QK+PV;
//                            `QK_IS_FP4 == false`: TMA WHT-INT8 QK + NVFP4 PV)
// ============================================================================

template <typename data_t, int D, bool QK_IS_FP4>
__device__ __forceinline__ void dense_nvfp4_cta_body(
    uint8_t* dyn_smem,
    const int8_t* Q_int8,
    const float2* Q_scale,
    const int8_t* K_int8,
    const float* K_scale,
    const uint8_t* V_fp8_T,
    const float* v_scale,
    const data_t* gate_logits_bsh,
    data_t* output_nhd,
    data_t* output_aux_nhd,
    float* lse_bhs,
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
    float* out_scale_pri,
    float* out_scale_aux)
{
    constexpr int FWD_THREADS   = mma_fwd_threads<D>();
    constexpr int FWD_WARP_M    = mma_fwd_warp_m<D>();
    constexpr int MT            = mma_fwd_mt_tiles<D>();
    constexpr int NUM_FWD_WARPS = FWD_THREADS / 32;
    constexpr int DT_TILES      = D / 8;
    constexpr int KS_FP4        = (D + 63) / 64;
    constexpr int FP4_ROW_B     = KS_FP4 * 32;
    constexpr int SF_ROW_B      = KS_FP4 * 4;
    constexpr int STAGES        = (QK_IS_FP4 || D == 64) ? 4 : 2;
    constexpr int STAGE_SHIFT   = (STAGES == 4) ? 2 : 1;

    constexpr uint32_t STAGE_K_B  = QK_IS_FP4
        ? static_cast<uint32_t>(BLOCK_N * (FP4_ROW_B + SF_ROW_B))
        : static_cast<uint32_t>(BLOCK_N * D);
    constexpr uint32_t STAGE_V_B  = static_cast<uint32_t>(PackedVBrickLayout<D>::TOTAL_BYTES);
    constexpr uint32_t Q_SMEM_B   = QK_IS_FP4
        ? static_cast<uint32_t>(BLOCK_M * (FP4_ROW_B + SF_ROW_B))
        : static_cast<uint32_t>(BLOCK_M * D);
    constexpr uint32_t STAGE_SC_B = static_cast<uint32_t>(BLOCK_N * sizeof(float));
    constexpr uint32_t MBAR_Q_OFF = STAGES * (STAGE_K_B + STAGE_V_B) + Q_SMEM_B + STAGES * STAGE_SC_B;
    constexpr uint32_t EMPTY_OFF  = MBAR_Q_OFF + static_cast<uint32_t>(1 + STAGES) * 8u;

    const int64_t  m_local   = static_cast<int64_t>(blockIdx.x);
    const int64_t  b_hq      = static_cast<int64_t>(blockIdx.y);
    const uint32_t u_hq      = static_cast<uint32_t>(h_q_count);
    const uint32_t u_gqa     = (h_kv_count > 0 && h_kv_count < h_q_count) ? (u_hq / static_cast<uint32_t>(h_kv_count)) : 1u;
    const int64_t  b_idx     = static_cast<int64_t>(blockIdx.y / u_hq);
    const int64_t  b_hkv     = b_idx * h_kv_count + static_cast<int64_t>((blockIdx.y % u_hq) / u_gqa);
    const int64_t  row_idx   = b_hq * m_sb_win_count + m_local;
    const int64_t  m_global  = static_cast<int64_t>(m_sb_start) + m_local;
    const int      real_brks = min(static_cast<int>(fine_kv_bricks), (seq_len > 0) ? ((seq_len + BLOCK_N - 1) / BLOCK_N) : 0);

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int group_id = lane >> 2;
    const int tid4     = lane & 3;
    const int ld_r8    = lane & 7;
    const int ld_c1    = (lane >> 3) & 1;

    float m_max[MT][2];
    float l_part[MT][2];
    float o_acc[MT][DT_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        m_max[mt][0]  = -1e30f; m_max[mt][1]  = -1e30f;
        l_part[mt][0] = 0.0f;   l_part[mt][1] = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < DT_TILES; ++dt) {
            o_acc[mt][dt][0] = 0.0f; o_acc[mt][dt][1] = 0.0f;
            o_acc[mt][dt][2] = 0.0f; o_acc[mt][dt][3] = 0.0f;
        }
    }

    if (real_brks > 0) {
        uint8_t* k_smem_base        = dyn_smem;
        uint8_t* v_smem_base        = dyn_smem + STAGES * STAGE_K_B;
        uint8_t* q_smem_base        = dyn_smem + STAGES * (STAGE_K_B + STAGE_V_B);
        float*   sc_smem_base       = reinterpret_cast<float*>(q_smem_base + Q_SMEM_B);
        const uint32_t sq_base      = smem_u32_addr(q_smem_base);
        const uint8_t* q_sb_gmem    = reinterpret_cast<const uint8_t*>(Q_int8) + (row_idx * BLOCK_M) * D;
        const uint8_t* k_head_gmem  = reinterpret_cast<const uint8_t*>(K_int8) + b_hkv * fine_kv_bricks * (BLOCK_N * D);
        const uint8_t* v_head_gmem  = V_fp8_T + b_hkv * fine_kv_bricks * STAGE_V_B;
        const float*   sc_head_gmem = K_scale + b_hkv * fine_kv_bricks * BLOCK_N;

        if (tid == 0) {
            uint32_t mq = smem_u32_addr(dyn_smem + MBAR_Q_OFF);
            mbarrier_init_cta(mq, 1u);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                mbarrier_init_cta(mq + 8u + static_cast<uint32_t>(s) * 8u, 1u);
                if constexpr (D == 256) {
                    reinterpret_cast<uint32_t*>(dyn_smem + EMPTY_OFF)[s] = 0u;
                } else {
                    mbarrier_init_cta(smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(s) * 8u), NUM_FWD_WARPS);
                }
            }
        }
        __syncthreads();

        auto issue_tma_stage = [&](int step_idx, int stage_slot) {
            const int64_t brk_id = static_cast<int64_t>(step_idx);
            tma_warp_issue_kv_brick<STAGE_K_B, STAGE_V_B, STAGE_SC_B>(
                smem_u32_addr(dyn_smem + MBAR_Q_OFF + 8u + static_cast<uint32_t>(stage_slot) * 8u),
                smem_u32_addr(k_smem_base  + stage_slot * STAGE_K_B), k_head_gmem  + brk_id * (BLOCK_N * D),
                smem_u32_addr(v_smem_base  + stage_slot * STAGE_V_B), v_head_gmem  + brk_id * STAGE_V_B,
                smem_u32_addr(sc_smem_base + stage_slot * BLOCK_N),   sc_head_gmem + brk_id * BLOCK_N
            );
        };

        if (warp_id == 0) {
            tma_warp_issue_1buf_evict_first<Q_SMEM_B>(smem_u32_addr(dyn_smem + MBAR_Q_OFF), sq_base, q_sb_gmem);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                if (s < real_brks) issue_tma_stage(s, s);
            }
        }
        mbarrier_wait_parity_cta(smem_u32_addr(dyn_smem + MBAR_Q_OFF), 0u);

        const int  q_base_r     = warp_id * FWD_WARP_M + (lane & 15);
        const bool warp_valid_q = (m_global * BLOCK_M + warp_id * FWD_WARP_M < static_cast<int64_t>(seq_len));

        for (int step = 0; step < real_brks; ++step) {
            const int cur_stage = step & (STAGES - 1);
            const uint32_t cur_phase = static_cast<uint32_t>((step >> STAGE_SHIFT) & 1);
            mbarrier_wait_parity_cta(
                smem_u32_addr(dyn_smem + MBAR_Q_OFF + 8u + static_cast<uint32_t>(cur_stage) * 8u),
                cur_phase
            );
            if (step == 0) {
                pingpong_stagger_fwd_entry<D>(warp_id, real_brks);
            }

            if (warp_valid_q) {
                const int valid_n        = min(BLOCK_N, seq_len - step * BLOCK_N);
                const float*   k_sc_brk  = sc_smem_base + cur_stage * BLOCK_N;
                const uint8_t* k_stage_p = k_smem_base  + cur_stage * STAGE_K_B;
                const uint8_t* v_stage_p = v_smem_base  + cur_stage * STAGE_V_B;
                const uint32_t sk_stage  = smem_u32_addr(k_stage_p);
                const uint32_t sv_stage  = smem_u32_addr(v_stage_p);

                QkFrag s_u[MT][8];
                if constexpr (QK_IS_FP4) {
                    const uint8_t* q_sf_smem = q_smem_base + BLOCK_M * FP4_ROW_B;
                    const uint8_t* k_sf_smem = k_stage_p   + BLOCK_N * FP4_ROW_B;
                    const int sfa_row = warp_id * FWD_WARP_M + group_id + ((tid4 & 1) * 8);
                    #pragma unroll 1
                    for (int ks = 0; ks < KS_FP4; ++ks) {
                        int qc_log = ks * 2 + (lane >> 4);
                        uint32_t qf[MT][4];
                        uint32_t sfa[MT];
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            int qr = q_base_r + mt * 16;
                            int qc_phys = swizzle_fp4_row_col16<FP4_ROW_B>(qr, qc_log);
                            ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * FP4_ROW_B + qc_phys * 16);
                            sfa[mt] = *reinterpret_cast<const uint32_t*>(q_sf_smem + (sfa_row + mt * 16) * SF_ROW_B + ks * 4);
                        }
                        int kc_log = ks * 2 + ld_c1;
                        if (ks == 0) {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                uint32_t kb[2];
                                ldmatrix_x2_b16(kb[0], kb[1], sk_stage + kr * FP4_ROW_B + swizzle_fp4_row_col16<FP4_ROW_B>(kr, kc_log) * 16);
                                uint32_t sfb = *reinterpret_cast<const uint32_t*>(k_sf_smem + (nt * 8 + group_id) * SF_ROW_B);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    mma_m16n8k64_nvfp4_f32_zero(s_u[mt][nt].f, qf[mt], kb, sfa[mt], sfb);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                uint32_t kb[2];
                                ldmatrix_x2_b16(kb[0], kb[1], sk_stage + kr * FP4_ROW_B + swizzle_fp4_row_col16<FP4_ROW_B>(kr, kc_log) * 16);
                                uint32_t sfb = *reinterpret_cast<const uint32_t*>(k_sf_smem + (nt * 8 + group_id) * SF_ROW_B + ks * 4);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    mma_m16n8k64_nvfp4_f32(s_u[mt][nt].f, qf[mt], kb, s_u[mt][nt].f, sfa[mt], sfb);
                                }
                            }
                        }
                    }
                } else {
                    constexpr int KS_S8 = D / 32;
                    #pragma unroll 1
                    for (int ks = 0; ks < KS_S8; ++ks) {
                        int qc_log = ks * 2 + (lane >> 4);
                        uint32_t qf[MT][4];
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            int qr = q_base_r + mt * 16;
                            ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * D + swizzle_k_col16<D>(qr, qc_log) * 16);
                        }
                        int kc_log = ks * 2 + ld_c1;
                        if (ks == 0) {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                uint32_t kb[2];
                                ldmatrix_x2_b16(kb[0], kb[1], sk_stage + kr * D + swizzle_k_col16<D>(kr, kc_log) * 16);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                uint32_t kb[2];
                                ldmatrix_x2_b16(kb[0], kb[1], sk_stage + kr * D + swizzle_k_col16<D>(kr, kc_log) * 16);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb, s_u[mt][nt].i);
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
                        float2 k01 = *reinterpret_cast<const float2*>(&k_sc_brk[col0]);
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            float r0 = QK_IS_FP4 ? s_u[mt][nt].f[0] : static_cast<float>(s_u[mt][nt].i[0]);
                            float r1 = QK_IS_FP4 ? s_u[mt][nt].f[1] : static_cast<float>(s_u[mt][nt].i[1]);
                            float r2 = QK_IS_FP4 ? s_u[mt][nt].f[2] : static_cast<float>(s_u[mt][nt].i[2]);
                            float r3 = QK_IS_FP4 ? s_u[mt][nt].f[3] : static_cast<float>(s_u[mt][nt].i[3]);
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
                }

                nvfp4_softmax_pv_step<D, MT>(
                    s_u, brk_m, m_max, l_part, o_acc,
                    v_stage_p, sv_stage, (valid_n == BLOCK_N),
                    group_id, tid4, ld_r8, ld_c1
                );
            }

            __syncwarp();
            fence_proxy_async_smem();
            if constexpr (D == 256) {
                if (step + STAGES < real_brks) {
                    uint32_t prev_w = 0u;
                    if (lane == 0) {
                        prev_w = smem_inc_acq_rel_cta<NUM_FWD_WARPS - 1>(
                            smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(cur_stage) * 4u)
                        );
                    }
                    if (__shfl_sync(0xffffffffu, prev_w, 0) == static_cast<uint32_t>(NUM_FWD_WARPS - 1)) {
                        issue_tma_stage(step + STAGES, cur_stage);
                    }
                }
            } else {
                if (lane == 0) {
                    mbarrier_arrive_cta(smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(cur_stage) * 8u));
                }
                if (step + STAGES < real_brks && warp_id == 0) {
                    mbarrier_wait_parity_cta(
                        smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(cur_stage) * 8u),
                        cur_phase
                    );
                    issue_tma_stage(step + STAGES, cur_stage);
                }
            }
        }
    }

    nvfp4_stage_c_epilogue<data_t, D>(
        dyn_smem, o_acc, m_max, l_part,
        nullptr, v_scale, gate_logits_bsh, output_nhd, output_aux_nhd,
        lse_bhs, out_scale_pri, out_scale_aux,
        seq_len, out_seq_offset, out_seq_len, aux_seq_len,
        h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, m_sb_start
    );
}

// ============================================================================
// 2. Sparse / Masked `NVFP4` CTA Body (Stage A 2-Tier Multipoles + Stage B TMA)
// ============================================================================

template <typename data_t, int D, bool USE_MULTIPOLE, bool QK_IS_FP4>
__device__ __forceinline__ void sparse_nvfp4_cta_body(
    uint8_t* dyn_smem,
    const int8_t* Q_int8,
    const float2* Q_scale,
    const int8_t* K_int8,
    const float* K_scale,
    const uint8_t* V_fp8_T,
    const float* v_scale,
    const int8_t* K_mp_int8,
    const uint8_t* V_mp_fp8,
    const float4* mp_meta,
    const int32_t* brick_to_seq,
    const int32_t* fine_brick_valid,
    const int32_t* active_indices,
    const int32_t* skipped_indices,
    const int4* brick_counts,
    const data_t* gate_logits_bsh,
    data_t* output_nhd,
    data_t* output_aux_nhd,
    float* lse_bhs,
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
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    int32_t causal_halo_start,
    int32_t causal_halo_len,
    int32_t causal_num_vid_bricks,
    float* out_scale_pri,
    float* out_scale_aux)
{
    constexpr int FWD_THREADS    = mma_fwd_threads<D>();
    constexpr int FWD_WARP_M     = mma_fwd_warp_m<D>();
    constexpr int MT             = mma_fwd_mt_tiles<D>();
    constexpr int NUM_FWD_WARPS  = FWD_THREADS / 32;
    constexpr int DT_TILES       = D / 8;
    constexpr int KS_FP4         = (D + 63) / 64;
    constexpr int FP4_ROW_B      = KS_FP4 * 32;
    constexpr int SF_ROW_B       = KS_FP4 * 4;
    constexpr int STAGES         = (QK_IS_FP4 || D == 64) ? 4 : 2;
    constexpr int STAGE_SHIFT    = (STAGES == 4) ? 2 : 1;

    constexpr uint32_t STAGE_K_B    = QK_IS_FP4
        ? static_cast<uint32_t>(BLOCK_N * (FP4_ROW_B + SF_ROW_B))
        : static_cast<uint32_t>(BLOCK_N * D);
    constexpr uint32_t STAGE_V_B    = static_cast<uint32_t>(PackedVBrickLayout<D>::TOTAL_BYTES);
    constexpr uint32_t V_RAW_STRIDE = static_cast<uint32_t>((D == 96) ? (D + 16) : (D + 32));
    constexpr uint32_t STAGE_A_MIN  = static_cast<uint32_t>(BLOCK_N * D + D * BLOCK_N)
                                    + static_cast<uint32_t>(BLOCK_N) * V_RAW_STRIDE + 1024u;
    constexpr uint32_t KV_POOL_B    = max_const_u32(STAGES * (STAGE_K_B + STAGE_V_B), STAGE_A_MIN);
    constexpr uint32_t Q_SMEM_B     = QK_IS_FP4
        ? static_cast<uint32_t>(BLOCK_M * (FP4_ROW_B + SF_ROW_B))
        : static_cast<uint32_t>(BLOCK_M * D);
    constexpr uint32_t STAGE_SC_B   = static_cast<uint32_t>(BLOCK_N * sizeof(float));
    constexpr uint32_t MBAR_Q_OFF   = KV_POOL_B + Q_SMEM_B + STAGES * STAGE_SC_B;
    constexpr uint32_t EMPTY_OFF    = MBAR_Q_OFF + static_cast<uint32_t>(1 + STAGES) * 8u;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int group_id = lane >> 2;
    const int tid4     = lane & 3;
    const int ld_r8    = lane & 7;
    const int ld_c1    = (lane >> 3) & 1;

    const int64_t row_idx     = static_cast<int64_t>(blockIdx.y) * m_sb_win_count + static_cast<int64_t>(blockIdx.x);
    const int4    counts      = __ldg(&brick_counts[row_idx]);
    const int     num_active  = counts.x;
    const int     num_skipped = USE_MULTIPOLE ? counts.y : 0;

    float m_max[MT][2];
    float l_part[MT][2];
    float o_acc[MT][DT_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        m_max[mt][0]  = -1e30f; m_max[mt][1]  = -1e30f;
        l_part[mt][0] = 0.0f;   l_part[mt][1] = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < DT_TILES; ++dt) {
            o_acc[mt][dt][0] = 0.0f; o_acc[mt][dt][1] = 0.0f;
            o_acc[mt][dt][2] = 0.0f; o_acc[mt][dt][3] = 0.0f;
        }
    }

    uint8_t*       q_smem_base = dyn_smem + KV_POOL_B;
    const uint32_t sq_base     = smem_u32_addr(q_smem_base);

    if (num_active > 0 || num_skipped > 0) {
        const uint8_t* q_sb_gmem = reinterpret_cast<const uint8_t*>(Q_int8) + (row_idx * BLOCK_M) * D;
        if (tid == 0) {
            uint32_t mq = smem_u32_addr(dyn_smem + MBAR_Q_OFF);
            mbarrier_init_cta(mq, 1u);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                mbarrier_init_cta(mq + 8u + static_cast<uint32_t>(s) * 8u, 1u);
                if constexpr (D == 256) {
                    reinterpret_cast<uint32_t*>(dyn_smem + EMPTY_OFF)[s] = 0u;
                } else {
                    mbarrier_init_cta(smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(s) * 8u), NUM_FWD_WARPS);
                }
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            tma_warp_issue_1buf_evict_first<Q_SMEM_B>(smem_u32_addr(dyn_smem + MBAR_Q_OFF), sq_base, q_sb_gmem);
        }
    }

    // ========================================================================
    // STAGE A: Unified 2-Tier Multipole Prologue (`NVFP4` or `INT8` QK + `MXFP8` PV)
    // ========================================================================
    if constexpr (USE_MULTIPOLE) {
        if (num_skipped > 0) {
            constexpr int V_RAW_BYTES   = BLOCK_N * static_cast<int>(V_RAW_STRIDE);
            constexpr int V_TR_ITERS    = (BLOCK_N * D) / (FWD_THREADS * 4);
            constexpr int D_GRP4_COUNT  = D / 4;
            constexpr int K_ROW_CHUNKS16 = D / 16;
            constexpr int CPY_ITERS      = (BLOCK_N * D) / (FWD_THREADS * 16);

            uint8_t* mp_k_smem = dyn_smem;
            uint8_t* mp_v_smem = dyn_smem + BLOCK_N * D;
            uint8_t* mp_v_raw  = mp_v_smem + D * BLOCK_N;
            float4*  smem_meta = reinterpret_cast<float4*>(mp_v_raw + V_RAW_BYTES);

            const uint32_t u_hq_a      = static_cast<uint32_t>(h_q_count);
            const uint32_t u_gqa_a     = (h_kv_count > 0 && h_kv_count < h_q_count)
                                       ? (u_hq_a / static_cast<uint32_t>(h_kv_count)) : 1u;
            const int64_t  b_hkv_a     = static_cast<int64_t>(blockIdx.y / u_hq_a) * h_kv_count
                                       + static_cast<int64_t>((blockIdx.y % u_hq_a) / u_gqa_a);
            const int64_t  total_poles = static_cast<int64_t>(mp_stride_bricks) * 4;
            const int32_t* skp_list    = skipped_indices + row_idx * skipped_stride;
            const uint8_t* k_mp_head   = reinterpret_cast<const uint8_t*>(K_mp_int8) + b_hkv_a * total_poles * D;
            const uint8_t* v_mp_head   = V_mp_fp8  + b_hkv_a * total_poles * D;
            const float4*  meta_head   = mp_meta   + b_hkv_a * total_poles;

            const uint32_t sk0    = smem_u32_addr(mp_k_smem);
            const uint32_t sv0    = smem_u32_addr(mp_v_smem);
            const uint32_t sv_raw = smem_u32_addr(mp_v_raw);

            for (int skp_base = 0; skp_base < num_skipped; skp_base += 16) {
                const int chunk_bricks = min(16, num_skipped - skp_base);
                const int chunk_poles  = chunk_bricks * 4;

                if (tid < BLOCK_N) {
                    if (tid < chunk_poles) {
                        int32_t brk_id  = __ldg(&skp_list[skp_base + (tid >> 2)]);
                        int64_t pole_id = static_cast<int64_t>(brk_id) * 4 + (tid & 3);
                        smem_meta[tid]  = load_float4_evict_last(&meta_head[pole_id]);
                        if constexpr (QK_IS_FP4) {
                            uint8_t* mp_k_sf = mp_k_smem + BLOCK_N * FP4_ROW_B;
                            const uint8_t* sf_src = k_mp_head + pole_id * D + FP4_ROW_B;
                            if constexpr (SF_ROW_B == 4) {
                                reinterpret_cast<uint32_t*>(mp_k_sf)[tid] = __ldg(reinterpret_cast<const uint32_t*>(sf_src));
                            } else if constexpr (SF_ROW_B == 8) {
                                reinterpret_cast<uint2*>(mp_k_sf)[tid] = __ldg(reinterpret_cast<const uint2*>(sf_src));
                            } else {
                                reinterpret_cast<uint4*>(mp_k_sf)[tid] = __ldg(reinterpret_cast<const uint4*>(sf_src));
                            }
                        }
                    } else {
                        smem_meta[tid] = make_float4(0.0f, -1e30f, 0.0f, 0.0f);
                        if constexpr (QK_IS_FP4) {
                            uint8_t* mp_k_sf = mp_k_smem + BLOCK_N * FP4_ROW_B;
                            if constexpr (SF_ROW_B == 4) {
                                reinterpret_cast<uint32_t*>(mp_k_sf)[tid] = 0u;
                            } else if constexpr (SF_ROW_B == 8) {
                                reinterpret_cast<uint2*>(mp_k_sf)[tid] = make_uint2(0u, 0u);
                            } else {
                                reinterpret_cast<uint4*>(mp_k_sf)[tid] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                }

                if constexpr (QK_IS_FP4) {
                    constexpr int K_FP4_CHUNKS16  = FP4_ROW_B / 16;
                    constexpr int K_FP4_CPY_ITERS = (BLOCK_N * FP4_ROW_B) / (FWD_THREADS * 16);
                    #pragma unroll 1
                    for (int c = 0; c < K_FP4_CPY_ITERS; ++c) {
                        int idx      = c * FWD_THREADS + tid;
                        int pole_col = idx / K_FP4_CHUNKS16;
                        int kc_log   = idx % K_FP4_CHUNKS16;
                        int kc_phys  = swizzle_fp4_row_col16<FP4_ROW_B>(pole_col, kc_log);
                        if (pole_col < chunk_poles) {
                            int32_t brk_id  = __ldg(&skp_list[skp_base + (pole_col >> 2)]);
                            int64_t pole_id = static_cast<int64_t>(brk_id) * 4 + (pole_col & 3);
                            cp_async_cg_16B_evict_last(sk0 + pole_col * FP4_ROW_B + kc_phys * 16, k_mp_head + pole_id * D + kc_log * 16);
                        } else {
                            *reinterpret_cast<uint4*>(mp_k_smem + pole_col * FP4_ROW_B + kc_phys * 16) = make_uint4(0, 0, 0, 0);
                        }
                    }
                    #pragma unroll 1
                    for (int c = 0; c < CPY_ITERS; ++c) {
                        int idx      = c * FWD_THREADS + tid;
                        int pole_col = idx / K_ROW_CHUNKS16;
                        int kc_log   = idx % K_ROW_CHUNKS16;
                        int k_pv     = seq_row_to_pv_col(pole_col);
                        if (pole_col < chunk_poles) {
                            int32_t brk_id  = __ldg(&skp_list[skp_base + (pole_col >> 2)]);
                            int64_t pole_id = static_cast<int64_t>(brk_id) * 4 + (pole_col & 3);
                            cp_async_cg_16B_evict_last(sv_raw + k_pv * V_RAW_STRIDE + kc_log * 16, v_mp_head + pole_id * D + kc_log * 16);
                        } else {
                            *reinterpret_cast<uint4*>(mp_v_raw + k_pv * V_RAW_STRIDE + kc_log * 16) = make_uint4(0, 0, 0, 0);
                        }
                    }
                } else {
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
                }
                cp_async_commit();
                cp_async_wait<0>();
                __syncthreads();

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

                if (skp_base == 0) {
                    mbarrier_wait_parity_cta(smem_u32_addr(dyn_smem + MBAR_Q_OFF), 0u);
                }

                QkFrag s_u[MT][8];
                {
                    const int q_base_r = warp_id * FWD_WARP_M + (lane & 15);
                    if constexpr (QK_IS_FP4) {
                        const uint8_t* q_sf_smem = q_smem_base + BLOCK_M * FP4_ROW_B;
                        const uint8_t* k_sf_smem = mp_k_smem   + BLOCK_N * FP4_ROW_B;
                        const int sfa_row = warp_id * FWD_WARP_M + group_id + ((tid4 & 1) * 8);
                        #pragma unroll 1
                        for (int ks = 0; ks < KS_FP4; ++ks) {
                            int qc_log = ks * 2 + (lane >> 4);
                            uint32_t qf[MT][4];
                            uint32_t sfa[MT];
                            #pragma unroll
                            for (int mt = 0; mt < MT; ++mt) {
                                int qr = q_base_r + mt * 16;
                                ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * FP4_ROW_B + swizzle_fp4_row_col16<FP4_ROW_B>(qr, qc_log) * 16);
                                sfa[mt] = *reinterpret_cast<const uint32_t*>(q_sf_smem + (sfa_row + mt * 16) * SF_ROW_B + ks * 4);
                            }
                            int kc_log = ks * 2 + ld_c1;
                            if (ks == 0) {
                                #pragma unroll
                                for (int nt = 0; nt < 8; ++nt) {
                                    int kr = nt * 8 + ld_r8;
                                    uint32_t kb[2];
                                    ldmatrix_x2_b16(kb[0], kb[1], sk0 + kr * FP4_ROW_B + swizzle_fp4_row_col16<FP4_ROW_B>(kr, kc_log) * 16);
                                    uint32_t sfb = *reinterpret_cast<const uint32_t*>(k_sf_smem + (nt * 8 + group_id) * SF_ROW_B);
                                    #pragma unroll
                                    for (int mt = 0; mt < MT; ++mt) {
                                        mma_m16n8k64_nvfp4_f32_zero(s_u[mt][nt].f, qf[mt], kb, sfa[mt], sfb);
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int nt = 0; nt < 8; ++nt) {
                                    int kr = nt * 8 + ld_r8;
                                    uint32_t kb[2];
                                    ldmatrix_x2_b16(kb[0], kb[1], sk0 + kr * FP4_ROW_B + swizzle_fp4_row_col16<FP4_ROW_B>(kr, kc_log) * 16);
                                    uint32_t sfb = *reinterpret_cast<const uint32_t*>(k_sf_smem + (nt * 8 + group_id) * SF_ROW_B + ks * 4);
                                    #pragma unroll
                                    for (int mt = 0; mt < MT; ++mt) {
                                        mma_m16n8k64_nvfp4_f32(s_u[mt][nt].f, qf[mt], kb, s_u[mt][nt].f, sfa[mt], sfb);
                                    }
                                }
                            }
                        }
                    } else {
                        constexpr int KS_S8 = D / 32;
                        #pragma unroll 1
                        for (int ks = 0; ks < KS_S8; ++ks) {
                            int qc_log = ks * 2 + (lane >> 4);
                            uint32_t qf[MT][4];
                            #pragma unroll
                            for (int mt = 0; mt < MT; ++mt) {
                                int qr = q_base_r + mt * 16;
                                ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * D + swizzle_k_col16<D>(qr, qc_log) * 16);
                            }
                            int kc_log = ks * 2 + ld_c1;
                            if (ks == 0) {
                                #pragma unroll
                                for (int nt = 0; nt < 8; ++nt) {
                                    int kr = nt * 8 + ld_r8;
                                    uint32_t kb[2];
                                    ldmatrix_x2_b16(kb[0], kb[1], sk0 + kr * D + swizzle_k_col16<D>(kr, kc_log) * 16);
                                    #pragma unroll
                                    for (int mt = 0; mt < MT; ++mt) {
                                        mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb);
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int nt = 0; nt < 8; ++nt) {
                                    int kr = nt * 8 + ld_r8;
                                    uint32_t kb[2];
                                    ldmatrix_x2_b16(kb[0], kb[1], sk0 + kr * D + swizzle_k_col16<D>(kr, kc_log) * 16);
                                    #pragma unroll
                                    for (int mt = 0; mt < MT; ++mt) {
                                        mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb, s_u[mt][nt].i);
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
                            const float r0 = QK_IS_FP4 ? s_u[mt][nt].f[0] : static_cast<float>(s_u[mt][nt].i[0]);
                            const float r1 = QK_IS_FP4 ? s_u[mt][nt].f[1] : static_cast<float>(s_u[mt][nt].i[1]);
                            const float r2 = QK_IS_FP4 ? s_u[mt][nt].f[2] : static_cast<float>(s_u[mt][nt].i[2]);
                            const float r3 = QK_IS_FP4 ? s_u[mt][nt].f[3] : static_cast<float>(s_u[mt][nt].i[3]);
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
                            m_max[mt][0] = cm0;
                            l_part[mt][0] *= a0;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) { o_acc[mt][dt][0] *= a0; o_acc[mt][dt][1] *= a0; }
                        }
                        if (cm1 > m_max[mt][1]) {
                            float a1 = (m_max[mt][1] > -1e20f) ? fast_exp2f(m_max[mt][1] - cm1) : 0.0f;
                            m_max[mt][1] = cm1;
                            l_part[mt][1] *= a1;
                            #pragma unroll
                            for (int dt = 0; dt < DT_TILES; ++dt) { o_acc[mt][dt][2] *= a1; o_acc[mt][dt][3] *= a1; }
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

                    pv_mma_all_dt_sm120a<MT, DT_TILES, true>(o_acc, p_fp8, sv0, ld_r8, ld_c1);
                }
                __syncthreads();
            }
        }
    }

    // ========================================================================
    // STAGE B: Hardware TMA Pipelined Active Fine Bricks (`NVFP4` PV)
    // ========================================================================
    if (num_active > 0) {
        int64_t row_idx_b           = static_cast<int64_t>(blockIdx.y) * m_sb_win_count + static_cast<int64_t>(blockIdx.x);
        asm volatile("" : "+l"(row_idx_b));
        uint8_t* k_smem_base        = dyn_smem;
        uint8_t* v_smem_base        = dyn_smem + STAGES * STAGE_K_B;
        float*   sc_smem_base       = reinterpret_cast<float*>(q_smem_base + Q_SMEM_B);
        const uint32_t u_hq_b       = static_cast<uint32_t>(h_q_count);
        const uint32_t u_gqa_b      = (h_kv_count > 0 && h_kv_count < h_q_count)
                                    ? (u_hq_b / static_cast<uint32_t>(h_kv_count)) : 1u;
        const int64_t  b_hkv_b      = static_cast<int64_t>(blockIdx.y / u_hq_b) * h_kv_count
                                    + static_cast<int64_t>((blockIdx.y % u_hq_b) / u_gqa_b);
        const int32_t* act_list     = active_indices + row_idx_b * active_stride;
        const uint8_t* k_head_gmem  = reinterpret_cast<const uint8_t*>(K_int8) + b_hkv_b * fine_kv_bricks * (BLOCK_N * D);
        const uint8_t* v_head_gmem  = V_fp8_T + b_hkv_b * fine_kv_bricks * STAGE_V_B;
        const float*   sc_head_gmem = K_scale + b_hkv_b * fine_kv_bricks * BLOCK_N;

        auto issue_tma_stage = [&](int step_idx, int stage_slot) {
            const int64_t brk_id = static_cast<int64_t>(__ldg(&act_list[step_idx]) & CAUSAL_BRK_ID_MASK);
            tma_warp_issue_kv_brick<STAGE_K_B, STAGE_V_B, STAGE_SC_B>(
                smem_u32_addr(dyn_smem + MBAR_Q_OFF + 8u + static_cast<uint32_t>(stage_slot) * 8u),
                smem_u32_addr(k_smem_base  + stage_slot * STAGE_K_B), k_head_gmem  + brk_id * (BLOCK_N * D),
                smem_u32_addr(v_smem_base  + stage_slot * STAGE_V_B), v_head_gmem  + brk_id * STAGE_V_B,
                smem_u32_addr(sc_smem_base + stage_slot * BLOCK_N),   sc_head_gmem + brk_id * BLOCK_N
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

        for (int step = 0; step < num_active; ++step) {
            const int cur_stage = step & (STAGES - 1);
            const uint32_t cur_phase = static_cast<uint32_t>((step >> STAGE_SHIFT) & 1);
            mbarrier_wait_parity_cta(
                smem_u32_addr(dyn_smem + MBAR_Q_OFF + 8u + static_cast<uint32_t>(cur_stage) * 8u),
                cur_phase
            );
            if (step == 0) {
                pingpong_stagger_fwd_entry<D>(warp_id, num_active);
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

            const float*   k_sc_brk  = sc_smem_base + cur_stage * BLOCK_N;
            const uint8_t* k_stage_p = k_smem_base  + cur_stage * STAGE_K_B;
            const uint8_t* v_stage_p = v_smem_base  + cur_stage * STAGE_V_B;
            const uint32_t sk_stage  = smem_u32_addr(k_stage_p);
            const uint32_t sv_stage  = smem_u32_addr(v_stage_p);

            QkFrag s_u[MT][8];
            {
                const int q_base_r = warp_id * FWD_WARP_M + (lane & 15);
                if constexpr (QK_IS_FP4) {
                    const uint8_t* q_sf_smem = q_smem_base + BLOCK_M * FP4_ROW_B;
                    const uint8_t* k_sf_smem = k_stage_p   + BLOCK_N * FP4_ROW_B;
                    const int sfa_row = warp_id * FWD_WARP_M + group_id + ((tid4 & 1) * 8);
                    #pragma unroll 1
                    for (int ks = 0; ks < KS_FP4; ++ks) {
                        int qc_log = ks * 2 + (lane >> 4);
                        uint32_t qf[MT][4];
                        uint32_t sfa[MT];
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            int qr = q_base_r + mt * 16;
                            ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * FP4_ROW_B + swizzle_fp4_row_col16<FP4_ROW_B>(qr, qc_log) * 16);
                            sfa[mt] = *reinterpret_cast<const uint32_t*>(q_sf_smem + (sfa_row + mt * 16) * SF_ROW_B + ks * 4);
                        }
                        int kc_log = ks * 2 + ld_c1;
                        if (ks == 0) {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                uint32_t kb[2];
                                ldmatrix_x2_b16(kb[0], kb[1], sk_stage + kr * FP4_ROW_B + swizzle_fp4_row_col16<FP4_ROW_B>(kr, kc_log) * 16);
                                uint32_t sfb = *reinterpret_cast<const uint32_t*>(k_sf_smem + (nt * 8 + group_id) * SF_ROW_B);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    mma_m16n8k64_nvfp4_f32_zero(s_u[mt][nt].f, qf[mt], kb, sfa[mt], sfb);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                uint32_t kb[2];
                                ldmatrix_x2_b16(kb[0], kb[1], sk_stage + kr * FP4_ROW_B + swizzle_fp4_row_col16<FP4_ROW_B>(kr, kc_log) * 16);
                                uint32_t sfb = *reinterpret_cast<const uint32_t*>(k_sf_smem + (nt * 8 + group_id) * SF_ROW_B + ks * 4);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    mma_m16n8k64_nvfp4_f32(s_u[mt][nt].f, qf[mt], kb, s_u[mt][nt].f, sfa[mt], sfb);
                                }
                            }
                        }
                    }
                } else {
                    constexpr int KS_S8 = D / 32;
                    #pragma unroll 1
                    for (int ks = 0; ks < KS_S8; ++ks) {
                        int qc_log = ks * 2 + (lane >> 4);
                        uint32_t qf[MT][4];
                        #pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            int qr = q_base_r + mt * 16;
                            ldmatrix_x4_b16(qf[mt][0], qf[mt][1], qf[mt][2], qf[mt][3], sq_base + qr * D + swizzle_k_col16<D>(qr, qc_log) * 16);
                        }
                        int kc_log = ks * 2 + ld_c1;
                        if (ks == 0) {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                uint32_t kb[2];
                                ldmatrix_x2_b16(kb[0], kb[1], sk_stage + kr * D + swizzle_k_col16<D>(kr, kc_log) * 16);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    mma_m16n8k32_s8_s32_zero(s_u[mt][nt].i, qf[mt], kb);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + ld_r8;
                                uint32_t kb[2];
                                ldmatrix_x2_b16(kb[0], kb[1], sk_stage + kr * D + swizzle_k_col16<D>(kr, kc_log) * 16);
                                #pragma unroll
                                for (int mt = 0; mt < MT; ++mt) {
                                    mma_m16n8k32_s8_s32(s_u[mt][nt].i, qf[mt], kb, s_u[mt][nt].i);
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
                        const float r0 = QK_IS_FP4 ? s_u[mt][nt].f[0] : static_cast<float>(s_u[mt][nt].i[0]);
                        const float r1 = QK_IS_FP4 ? s_u[mt][nt].f[1] : static_cast<float>(s_u[mt][nt].i[1]);
                        const float r2 = QK_IS_FP4 ? s_u[mt][nt].f[2] : static_cast<float>(s_u[mt][nt].i[2]);
                        const float r3 = QK_IS_FP4 ? s_u[mt][nt].f[3] : static_cast<float>(s_u[mt][nt].i[3]);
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

            const bool warp_all_unmasked = __all_sync(0xffffffffu, valid_mask64 == 0xFFFFFFFFFFFFFFFFull);
            nvfp4_softmax_pv_step<D, MT>(
                s_u, brk_m, m_max, l_part, o_acc,
                v_stage_p, sv_stage, warp_all_unmasked,
                group_id, tid4, ld_r8, ld_c1
            );

            __syncwarp();
            fence_proxy_async_smem();
            if constexpr (D == 256) {
                if (step + STAGES < num_active) {
                    uint32_t prev_w = 0u;
                    if (lane == 0) {
                        prev_w = smem_inc_acq_rel_cta<NUM_FWD_WARPS - 1>(
                            smem_u32_addr(dyn_smem + EMPTY_OFF + static_cast<uint32_t>(cur_stage) * 4u)
                        );
                    }
                    if (__shfl_sync(0xffffffffu, prev_w, 0) == static_cast<uint32_t>(NUM_FWD_WARPS - 1)) {
                        issue_tma_stage(step + STAGES, cur_stage);
                    }
                }
            } else {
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
        }
    }

    nvfp4_stage_c_epilogue<data_t, D>(
        dyn_smem, o_acc, m_max, l_part,
        brick_to_seq, v_scale, gate_logits_bsh, output_nhd, output_aux_nhd,
        lse_bhs, out_scale_pri, out_scale_aux,
        seq_len, out_seq_offset, out_seq_len, aux_seq_len,
        h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, m_sb_start
    );
}

// ============================================================================
// 3. Global Kernel Entrypoints (`Dense` & `Sparse` x `{pv_fp4, nvfp4}`)
// ============================================================================

template <typename data_t, int D, bool PURE_QK_FP4 = false>
__global__ __launch_bounds__(mma_fwd_threads<D>(), mma_fwd_min_ctas<D>()) void ray_attn_dense_nvfp4_fwd_kernel(
    const int8_t* __restrict__ Q_int8,
    const float2* __restrict__ Q_scale,
    const int8_t* __restrict__ K_int8,
    const float* __restrict__ K_scale,
    const uint8_t* __restrict__ V_fp8_T,
    const float* __restrict__ v_scale,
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
    int32_t h_kv_stats_stride,
    int32_t m_sb_start,
    int32_t m_sb_win_count,
    int32_t fine_kv_bricks,
    float* __restrict__ out_scale_pri = nullptr,
    float* __restrict__ out_scale_aux = nullptr)
{
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    if constexpr (PURE_QK_FP4) {
        const uint32_t u_hq  = static_cast<uint32_t>(h_q_count);
        const uint32_t u_gqa = (h_kv_count > 0 && h_kv_count < h_q_count) ? (u_hq / static_cast<uint32_t>(h_kv_count)) : 1u;
        const int64_t  b_idx = static_cast<int64_t>(blockIdx.y / u_hq);
        const int64_t  h_kv  = static_cast<int64_t>((blockIdx.y % u_hq) / u_gqa);
        if (__ldg(&v_scale[(b_idx * h_kv_stats_stride + h_kv) * D]) >= 0.0f) {
            dense_nvfp4_cta_body<data_t, D, true>(
                dyn_smem, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale, gate_logits_bsh,
                output_nhd, output_aux_nhd, lse_bhs, seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, m_sb_start, m_sb_win_count, fine_kv_bricks,
                out_scale_pri, out_scale_aux
            );
        } else {
            dense_nvfp4_cta_body<data_t, D, false>(
                dyn_smem, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale, gate_logits_bsh,
                output_nhd, output_aux_nhd, lse_bhs, seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, m_sb_start, m_sb_win_count, fine_kv_bricks,
                out_scale_pri, out_scale_aux
            );
        }
    } else {
        dense_nvfp4_cta_body<data_t, D, false>(
            dyn_smem, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale, gate_logits_bsh,
            output_nhd, output_aux_nhd, lse_bhs, seq_len, out_seq_offset, out_seq_len, aux_seq_len,
            h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, m_sb_start, m_sb_win_count, fine_kv_bricks,
            out_scale_pri, out_scale_aux
        );
    }
#else
    (void)Q_int8; (void)Q_scale; (void)K_int8; (void)K_scale; (void)V_fp8_T; (void)v_scale;
    (void)gate_logits_bsh; (void)output_nhd; (void)output_aux_nhd; (void)lse_bhs;
    (void)seq_len; (void)out_seq_offset; (void)out_seq_len; (void)aux_seq_len;
    (void)h_q_count; (void)h_q_stride; (void)h_kv_count; (void)h_kv_stats_stride;
    (void)m_sb_start; (void)m_sb_win_count; (void)fine_kv_bricks;
    (void)out_scale_pri; (void)out_scale_aux;
#endif
}

template <typename data_t, int D, bool USE_MULTIPOLE, bool PURE_QK_FP4 = false>
__global__ __launch_bounds__(mma_fwd_threads<D>(), mma_fwd_min_ctas<D>()) void ray_attn_sparse_nvfp4_fwd_kernel(
    const int8_t* __restrict__ Q_int8,
    const float2* __restrict__ Q_scale,
    const int8_t* __restrict__ K_int8,
    const float* __restrict__ K_scale,
    const uint8_t* __restrict__ V_fp8_T,
    const float* __restrict__ v_scale,
    const int8_t* __restrict__ K_mp_int8,
    const uint8_t* __restrict__ V_mp_fp8,
    const float4* __restrict__ mp_meta,
    const int32_t* __restrict__ brick_to_seq,
    const int32_t* __restrict__ fine_brick_valid,
    const int32_t* __restrict__ active_indices,
    const int32_t* __restrict__ skipped_indices,
    const int4* __restrict__ brick_counts,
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
#if defined(RAY_ATTN_SM120A_MXFP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    if constexpr (PURE_QK_FP4) {
        const uint32_t u_hq  = static_cast<uint32_t>(h_q_count);
        const uint32_t u_gqa = (h_kv_count > 0 && h_kv_count < h_q_count) ? (u_hq / static_cast<uint32_t>(h_kv_count)) : 1u;
        const int64_t  b_idx = static_cast<int64_t>(blockIdx.y / u_hq);
        const int64_t  h_kv  = static_cast<int64_t>((blockIdx.y % u_hq) / u_gqa);
        if (__ldg(&v_scale[(b_idx * h_kv_stats_stride + h_kv) * D]) >= 0.0f) {
            sparse_nvfp4_cta_body<data_t, D, USE_MULTIPOLE, true>(
                dyn_smem, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale,
                K_mp_int8, V_mp_fp8, mp_meta, brick_to_seq, fine_brick_valid,
                active_indices, skipped_indices, brick_counts, gate_logits_bsh,
                output_nhd, output_aux_nhd, lse_bhs, seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, m_sb_start, m_sb_win_count,
                fine_kv_bricks, mp_stride_bricks, active_stride, skipped_stride,
                causal_span, causal_prefix, causal_vid_end, causal_halo_start, causal_halo_len, causal_num_vid_bricks,
                out_scale_pri, out_scale_aux
            );
        } else {
            sparse_nvfp4_cta_body<data_t, D, USE_MULTIPOLE, false>(
                dyn_smem, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale,
                K_mp_int8, V_mp_fp8, mp_meta, brick_to_seq, fine_brick_valid,
                active_indices, skipped_indices, brick_counts, gate_logits_bsh,
                output_nhd, output_aux_nhd, lse_bhs, seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, m_sb_start, m_sb_win_count,
                fine_kv_bricks, mp_stride_bricks, active_stride, skipped_stride,
                causal_span, causal_prefix, causal_vid_end, causal_halo_start, causal_halo_len, causal_num_vid_bricks,
                out_scale_pri, out_scale_aux
            );
        }
    } else {
        sparse_nvfp4_cta_body<data_t, D, USE_MULTIPOLE, false>(
            dyn_smem, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale,
            K_mp_int8, V_mp_fp8, mp_meta, brick_to_seq, fine_brick_valid,
            active_indices, skipped_indices, brick_counts, gate_logits_bsh,
            output_nhd, output_aux_nhd, lse_bhs, seq_len, out_seq_offset, out_seq_len, aux_seq_len,
            h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, m_sb_start, m_sb_win_count,
            fine_kv_bricks, mp_stride_bricks, active_stride, skipped_stride,
            causal_span, causal_prefix, causal_vid_end, causal_halo_start, causal_halo_len, causal_num_vid_bricks,
            out_scale_pri, out_scale_aux
        );
    }
#else
    (void)Q_int8; (void)Q_scale; (void)K_int8; (void)K_scale; (void)V_fp8_T; (void)v_scale;
    (void)K_mp_int8; (void)V_mp_fp8; (void)mp_meta; (void)brick_to_seq; (void)fine_brick_valid;
    (void)active_indices; (void)skipped_indices; (void)brick_counts; (void)gate_logits_bsh;
    (void)output_nhd; (void)output_aux_nhd; (void)lse_bhs;
    (void)seq_len; (void)out_seq_offset; (void)out_seq_len; (void)aux_seq_len;
    (void)h_q_count; (void)h_q_stride; (void)h_kv_count; (void)h_kv_stats_stride;
    (void)m_sb_start; (void)m_sb_win_count; (void)fine_kv_bricks; (void)mp_stride_bricks;
    (void)active_stride; (void)skipped_stride; (void)causal_span; (void)causal_prefix; (void)causal_vid_end;
    (void)causal_halo_start; (void)causal_halo_len; (void)causal_num_vid_bricks;
    (void)out_scale_pri; (void)out_scale_aux;
#endif
}

} // namespace ray_attn
