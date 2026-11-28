#pragma once

#include "ray_attn_common.cuh"

namespace ray_attn {

// ============================================================================
// Blackwell Data-Center (`SM100a` / `B200` / `GB200`) `tcgen05` + `TMEM` Forward Kernels
//   (`quant_mode == RAY_QUANT_SM100_INT8 (5)` or `RAY_QUANT_SM100_FP8 (6)`)
//
//   Hardware Microarchitecture (`128` threads = `4` warps = `1` thread per Query row `0..127`):
//     1. `TMEM` Resident Accumulators (`tcgen05.alloc.cta_group::1`):
//        - Columns `[0 .. D-1]`     : `tmem_O` (`[128, D]` FP32 output accumulator, `0` RF regs!)
//        - Columns `[D .. D + 63]`  : `tmem_S` (`[128, 64]` S32 / FP32 score tile)
//        - `N_TMEM_COLS` = `128` (`D=64`), `256` (`D=96, 128` -> `2 CTAs/SM`), `512` (`D=256` -> `1 CTA/SM`).
//     2. Single-Warp Asynchronous `UMMA` Issue (`Warp 0` `elect.sync`):
//        - `Q @ K^T` : `tcgen05.mma.cta_group::1.kind::i8` (or `.kind::f8f6f4` when `QK_FP8=true`)
//          from swizzled `SMEM` planes (`SWIZZLE_128B` / `64B` / `32B`) directly into `tmem_S`.
//        - `P @ V`   : `tcgen05.mma.cta_group::1.kind::f8f6f4` (`[128, 64] @ [64, D] -> [128, D]`)
//          accumulating directly in FP32 inside `tmem_O` (`FP8_V_MAX_SCALE = 224.0f`, `8x` dynamic range!).
//     3. Zero-Shuffle Per-Row Online Softmax (`tid = 0..127` owns all `64` columns of row `tid`):
//        - Loads `tmem_S` via `4x tcgen05.ld.sync.aligned.32x32b.x16.b32`, scales & masks in RF,
//          rescales `tmem_O` via `tcgen05.ld/st.32x32b.x8` only when `brk_m > m_max`, and writes
//          swizzled `[128, 64]` `E4M3` `smem_P` with `0` bank conflicts.
//     4. Mandatory `tcgen05.dealloc.cta_group::1.sync.aligned.b32` before CTA exit.
// ============================================================================

constexpr int SM100_FWD_THREADS = 128;

template <int D>
__host__ __device__ constexpr int sm100_fwd_min_ctas() {
    return (D == 256) ? 1 : 2;
}

template <int D>
__host__ __device__ constexpr uint32_t sm100_tmem_cols() {
    return (D == 64) ? 128u : ((D == 256) ? 512u : 256u);
}

template <int D>
__host__ __device__ constexpr int sm100_fwd_stages() {
    return (D == 64) ? 4 : 2;
}

template <int D>
__host__ __device__ constexpr int sm100_fwd_stage_shift() {
    return (D == 64) ? 2 : 1;
}

template <typename data_t, int D>
__device__ __forceinline__ void sm100_epilogue_store_warp_rows(
    uint8_t* warp_smem_bytes,
    const uint32_t my_tmem_o,
    const float* vs_head,
    const data_t* gate_logits_bsh,
    int64_t pri_tok_idx,
    bool v_pri,
    bool per_elem_gate,
    bool o_initialized,
    float inv_d,
    data_t* my_out_row,
    int lane)
{
    constexpr int PAD_D         = (D == 96) ? 128 : D;
    constexpr int SUB_LANES     = subwarp_lanes<D>(); // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int ROWS_PER_STEP = 32 / SUB_LANES;     // 4 (D=64) | 2 (D=96,128)  | 1 (D=256)
    constexpr int STEPS         = 32 / ROWS_PER_STEP; // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int C8_CHUNKS     = D / 8;

    uint16_t* w_smem = reinterpret_cast<uint16_t*>(warp_smem_bytes);
    struct alignas(4) PairT { data_t a; data_t b; };

    #pragma unroll
    for (int c8_idx = 0; c8_idx < C8_CHUNKS; ++c8_idx) {
        const int col = c8_idx * 8;
        uint32_t ob[8];
        if (o_initialized) {
            tcgen05_ld_32x32b_x8(ob, my_tmem_o + static_cast<uint32_t>(col));
            tcgen05_wait_ld();
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) ob[i] = 0u;
        }

        Pack8<data_t> pk;
        if (my_out_row != nullptr && inv_d != 0.0f) {
            float4 vs0 = __ldg(reinterpret_cast<const float4*>(vs_head + col));
            float4 vs1 = __ldg(reinterpret_cast<const float4*>(vs_head + col + 4));
            float r[8] = {
                __uint_as_float(ob[0]) * inv_d * vs0.x,
                __uint_as_float(ob[1]) * inv_d * vs0.y,
                __uint_as_float(ob[2]) * inv_d * vs0.z,
                __uint_as_float(ob[3]) * inv_d * vs0.w,
                __uint_as_float(ob[4]) * inv_d * vs1.x,
                __uint_as_float(ob[5]) * inv_d * vs1.y,
                __uint_as_float(ob[6]) * inv_d * vs1.z,
                __uint_as_float(ob[7]) * inv_d * vs1.w
            };
            if (per_elem_gate && v_pri) {
                Pack8<data_t> gp = load_pack8_ldg(reinterpret_cast<const Pack8<data_t>*>(gate_logits_bsh + pri_tok_idx * D + col));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] *= fast_sigmoidf(to_f32<data_t>(gp.v[i]));
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) pk.v[i] = from_f32<data_t>(r[i]);
        } else {
            *reinterpret_cast<uint4*>(&pk) = make_uint4(0, 0, 0, 0);
        }

        int c8_phys = swizzle_b16_col8(lane, c8_idx);
        *reinterpret_cast<uint4*>(&w_smem[lane * PAD_D + c8_phys * 8]) = *reinterpret_cast<const uint4*>(&pk);
    }
    __syncwarp();

    const int sub_r      = lane / SUB_LANES;
    const int c8_col     = lane & (SUB_LANES - 1);
    const bool valid_col = (D != 96) || (c8_col < 12);
    const unsigned long long my_ptr_u64 = reinterpret_cast<unsigned long long>(my_out_row);

    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        const int r = s * ROWS_PER_STEP + sub_r;
        const unsigned long long dst_u64 = __shfl_sync(0xffffffffu, my_ptr_u64, r);
        if (dst_u64 != 0ull && valid_col) {
            int c8_phys = swizzle_b16_col8(r, c8_col);
            uint4 v = *reinterpret_cast<const uint4*>(&w_smem[r * PAD_D + c8_phys * 8]);
            store_uint4_streaming(reinterpret_cast<uint4*>(dst_u64) + c8_col, v);
        }
    }
    __syncwarp();
}

template <typename data_t, int D>
__device__ __forceinline__ void sm100_epilogue_store_fp8_row(
    const uint32_t my_tmem_o,
    const float* vs_head,
    const data_t* gate_logits_bsh,
    int64_t pri_tok_idx,
    bool v_pri,
    bool per_elem_gate,
    bool o_initialized,
    float inv_d,
    uint8_t* my_fp8_row,
    float& out_scale_val)
{
    constexpr int C8_CHUNKS = D / 8;
    float amax = 0.0f;

    #pragma unroll
    for (int c8_idx = 0; c8_idx < C8_CHUNKS; ++c8_idx) {
        const int col = c8_idx * 8;
        uint32_t ob[8];
        if (o_initialized) {
            tcgen05_ld_32x32b_x8(ob, my_tmem_o + static_cast<uint32_t>(col));
            tcgen05_wait_ld();
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) ob[i] = 0u;
        }
        if (my_fp8_row != nullptr && inv_d != 0.0f) {
            float4 vs0 = __ldg(reinterpret_cast<const float4*>(vs_head + col));
            float4 vs1 = __ldg(reinterpret_cast<const float4*>(vs_head + col + 4));
            float r[8] = {
                __uint_as_float(ob[0]) * inv_d * vs0.x,
                __uint_as_float(ob[1]) * inv_d * vs0.y,
                __uint_as_float(ob[2]) * inv_d * vs0.z,
                __uint_as_float(ob[3]) * inv_d * vs0.w,
                __uint_as_float(ob[4]) * inv_d * vs1.x,
                __uint_as_float(ob[5]) * inv_d * vs1.y,
                __uint_as_float(ob[6]) * inv_d * vs1.z,
                __uint_as_float(ob[7]) * inv_d * vs1.w
            };
            if (per_elem_gate && v_pri) {
                Pack8<data_t> gp = load_pack8_ldg(reinterpret_cast<const Pack8<data_t>*>(gate_logits_bsh + pri_tok_idx * D + col));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] *= fast_sigmoidf(to_f32<data_t>(gp.v[i]));
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                amax = fmaxf(amax, fabsf(r[i]));
            }
        }
    }

    const float sc     = fmaxf(amax * (1.0f / FP8_OUT_MAX_SCALE), 1e-12f);
    const float inv_sc = 1.0f / sc;
    out_scale_val      = sc;

    #pragma unroll
    for (int c8_idx = 0; c8_idx < C8_CHUNKS; ++c8_idx) {
        const int col = c8_idx * 8;
        uint32_t ob[8];
        if (o_initialized) {
            tcgen05_ld_32x32b_x8(ob, my_tmem_o + static_cast<uint32_t>(col));
            tcgen05_wait_ld();
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) ob[i] = 0u;
        }
        if (my_fp8_row != nullptr) {
            float4 vs0 = __ldg(reinterpret_cast<const float4*>(vs_head + col));
            float4 vs1 = __ldg(reinterpret_cast<const float4*>(vs_head + col + 4));
            const float tot_mul = inv_d * inv_sc;
            float r[8] = {
                __uint_as_float(ob[0]) * tot_mul * vs0.x,
                __uint_as_float(ob[1]) * tot_mul * vs0.y,
                __uint_as_float(ob[2]) * tot_mul * vs0.z,
                __uint_as_float(ob[3]) * tot_mul * vs0.w,
                __uint_as_float(ob[4]) * tot_mul * vs1.x,
                __uint_as_float(ob[5]) * tot_mul * vs1.y,
                __uint_as_float(ob[6]) * tot_mul * vs1.z,
                __uint_as_float(ob[7]) * tot_mul * vs1.w
            };
            if (per_elem_gate && v_pri) {
                Pack8<data_t> gp = load_pack8_ldg(reinterpret_cast<const Pack8<data_t>*>(gate_logits_bsh + pri_tok_idx * D + col));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] *= fast_sigmoidf(to_f32<data_t>(gp.v[i]));
                }
            }
            uint32_t lo = pack_f32x4_to_e4m3x4(r[0], r[1], r[2], r[3]);
            uint32_t hi = pack_f32x4_to_e4m3x4(r[4], r[5], r[6], r[7]);
            *reinterpret_cast<uint2*>(my_fp8_row + col) = make_uint2(lo, hi);
        }
    }
}

template <typename data_t, int D, bool USE_MULTIPOLE, bool QK_FP8 = false>
__global__ __launch_bounds__(SM100_FWD_THREADS, sm100_fwd_min_ctas<D>()) void ray_attn_sparse_sm100_fwd_kernel(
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
    static_assert(D == 64 || D == 96 || D == 128 || D == 256,
                  "Ray Attention SM100a SparseMMA supports D in {64, 96, 128, 256}");
#if RAY_ATTN_ARCH_SM100A
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int      STAGES         = sm100_fwd_stages<D>();
    constexpr int      STAGE_SHIFT    = sm100_fwd_stage_shift<D>();
    constexpr uint32_t N_TMEM_COLS    = sm100_tmem_cols<D>();
    constexpr uint32_t STAGE_K_BYTES  = BLOCK_N * D;
    constexpr uint32_t STAGE_V_BYTES  = D * BLOCK_N;
    constexpr uint32_t Q_SMEM_BYTES   = BLOCK_M * D;
    constexpr uint32_t P_SMEM_BYTES   = BLOCK_M * BLOCK_N; // 8,192 B
    constexpr uint32_t STAGE_SC_BYTES = BLOCK_N * sizeof(float);
    constexpr int      KS_STEPS       = D / 32;
    constexpr int      K_ROW_CHUNKS16 = D / 16;
    constexpr int      CPY_ITERS      = STAGE_K_BYTES / (SM100_FWD_THREADS * 16);

    constexpr uint32_t Q_OFF          = STAGES * (STAGE_K_BYTES + STAGE_V_BYTES);
    constexpr uint32_t P_OFF          = Q_OFF + Q_SMEM_BYTES;
    constexpr uint32_t SC_OFF         = P_OFF + P_SMEM_BYTES;
    constexpr uint32_t MBAR_Q_OFF     = SC_OFF + STAGES * STAGE_SC_BYTES;
    constexpr uint32_t MBAR_UMMA_OFF  = MBAR_Q_OFF + 8u;
    constexpr uint32_t MBAR_KV_OFF    = MBAR_UMMA_OFF + 8u;
    constexpr uint32_t TMEM_BASE_OFF  = MBAR_KV_OFF + static_cast<uint32_t>(STAGES) * 8u;

    constexpr uint32_t IDESC_QK = QK_FP8 ? make_umma_idesc_f8(BLOCK_M, BLOCK_N) : make_umma_idesc_s8(BLOCK_M, BLOCK_N);
    constexpr uint32_t IDESC_PV = make_umma_idesc_f8(BLOCK_M, D);

    const int tid     = threadIdx.x; // 0..127 == query row 0..127!
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;    // 0..31
    const int tid4    = lane & 3;

    const int64_t row_idx     = static_cast<int64_t>(blockIdx.y) * m_sb_win_count + static_cast<int64_t>(blockIdx.x);
    const int4    counts      = __ldg(&brick_counts[row_idx]);
    const int     num_active  = counts.x;
    const int     num_skipped = USE_MULTIPOLE ? counts.y : 0;
    const bool    has_work    = (num_active > 0 || num_skipped > 0);

    float m_max  = -1e30f;
    float l_part = 0.0f;
    bool  o_initialized = false;

    uint8_t*       q_smem_base    = dyn_smem + Q_OFF;
    uint8_t*       p_smem_base    = dyn_smem + P_OFF;
    const uint32_t sq_base        = smem_u32_addr(q_smem_base);
    const uint32_t sp_base        = smem_u32_addr(p_smem_base);
    const uint32_t mbar_q_addr    = smem_u32_addr(dyn_smem + MBAR_Q_OFF);
    const uint32_t mbar_umma_addr = smem_u32_addr(dyn_smem + MBAR_UMMA_OFF);
    const uint32_t tmem_ptr_smem  = smem_u32_addr(dyn_smem + TMEM_BASE_OFF);

    uint32_t tmem_base  = 0u;
    uint32_t my_tmem_o  = 0u;
    uint32_t my_tmem_s  = 0u;
    uint32_t umma_phase = 0u;

    const float q_sc = __ldg(&(reinterpret_cast<const float*>(Q_scale) + row_idx * BLOCK_M)[tid]);

    if (has_work) {
        if (tid == 0) {
            mbarrier_init_cta(mbar_q_addr,    1u);
            mbarrier_init_cta(mbar_umma_addr, 1u);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                mbarrier_init_cta(smem_u32_addr(dyn_smem + MBAR_KV_OFF + static_cast<uint32_t>(s) * 8u), 1u);
            }
        }
        if (warp_id == 0) {
            tcgen05_alloc_1cta(tmem_ptr_smem, N_TMEM_COLS);
            tcgen05_relinquish_alloc_permit_1cta();
        }
        __syncthreads();

        tmem_base = *reinterpret_cast<const uint32_t*>(dyn_smem + TMEM_BASE_OFF);
        my_tmem_o = tmem_base + (static_cast<uint32_t>(warp_id * 32) << 16);
        my_tmem_s = my_tmem_o + static_cast<uint32_t>(D);

        if (warp_id == 0) {
            const int8_t* q_sb_gmem = Q_int8 + (row_idx * BLOCK_M) * D;
            tma_warp_issue_1buf_evict_first<Q_SMEM_BYTES>(mbar_q_addr, sq_base, q_sb_gmem);
        }
    }

    // ========================================================================
    // STAGE A: Unified 2-Tier Multipole Prologue (`tcgen05` QK^T + TMEM PV)
    // ========================================================================
    if constexpr (USE_MULTIPOLE) {
        if (num_skipped > 0) {
            constexpr int V_RAW_STRIDE = (D == 96) ? (D + 16) : (D + 32);
            constexpr int V_RAW_BYTES  = BLOCK_N * V_RAW_STRIDE;
            constexpr int V_TR_ITERS   = (BLOCK_N * D) / (SM100_FWD_THREADS * 4);
            constexpr int D_GRP4_COUNT = D / 4;

            uint8_t* mp_k_smem = dyn_smem;
            uint8_t* mp_v_smem = dyn_smem + STAGE_K_BYTES;
            uint8_t* mp_v_raw  = dyn_smem + STAGE_K_BYTES + STAGE_V_BYTES;
            float4*  smem_meta = reinterpret_cast<float4*>(mp_v_raw + V_RAW_BYTES);

            const uint32_t u_hq_a      = static_cast<uint32_t>(h_q_count);
            const uint32_t u_gqa_a     = (h_kv_count > 0 && h_kv_count < h_q_count)
                                       ? (u_hq_a / static_cast<uint32_t>(h_kv_count)) : 1u;
            const int64_t  b_hkv_a     = static_cast<int64_t>(blockIdx.y / u_hq_a) * h_kv_count
                                       + static_cast<int64_t>((blockIdx.y % u_hq_a) / u_gqa_a);
            const int64_t  total_poles = static_cast<int64_t>(mp_stride_bricks) * 4;
            const int32_t* skp_list    = skipped_indices + row_idx * skipped_stride;
            const int8_t*  k_mp_head   = K_mp_int8 + b_hkv_a * total_poles * D;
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
                        int32_t brk_id = __ldg(&skp_list[skp_base + (tid >> 2)]);
                        smem_meta[tid] = load_float4_evict_last(&meta_head[static_cast<int64_t>(brk_id) * 4 + (tid & 3)]);
                    } else {
                        smem_meta[tid] = make_float4(0.0f, -1e30f, 0.0f, 0.0f);
                    }
                }

                #pragma unroll 1
                for (int c = 0; c < CPY_ITERS; ++c) {
                    int idx      = c * SM100_FWD_THREADS + tid;
                    int pole_col = idx / K_ROW_CHUNKS16;
                    int kc_log   = idx % K_ROW_CHUNKS16;
                    int k_off16  = sm100_qk_smem_off16<D, BLOCK_N>(pole_col, kc_log);

                    if (pole_col < chunk_poles) {
                        int32_t brk_id  = __ldg(&skp_list[skp_base + (pole_col >> 2)]);
                        int64_t pole_id = static_cast<int64_t>(brk_id) * 4 + (pole_col & 3);
                        cp_async_cg_16B_evict_last(sk0    + static_cast<uint32_t>(k_off16),          k_mp_head + pole_id * D + kc_log * 16);
                        cp_async_cg_16B_evict_last(sv_raw + pole_col * V_RAW_STRIDE + kc_log * 16,   v_mp_head + pole_id * D + kc_log * 16);
                    } else {
                        *reinterpret_cast<uint4*>(mp_k_smem + k_off16)                               = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(mp_v_raw  + pole_col * V_RAW_STRIDE + kc_log * 16) = make_uint4(0, 0, 0, 0);
                    }
                }
                cp_async_commit();
                cp_async_wait<0>();
                __syncthreads();

                #pragma unroll 4
                for (int it = 0; it < V_TR_ITERS; ++it) {
                    int q_idx  = it * (SM100_FWD_THREADS / 4) + (tid >> 2);
                    int d_grp4 = q_idx % D_GRP4_COUNT;
                    int k_grp4 = q_idx / D_GRP4_COUNT;
                    int k_lin  = k_grp4 * 4 + tid4;

                    uint32_t raw_u32 = *reinterpret_cast<const uint32_t*>(mp_v_raw + k_lin * V_RAW_STRIDE + d_grp4 * 4);
                    uint32_t tr      = transpose_4x4_bytes_quad(raw_u32, tid4);

                    int d       = d_grp4 * 4 + tid4;
                    int vc_phys = swizzle_64B_col16(d, k_grp4 >> 2);
                    *reinterpret_cast<uint32_t*>(mp_v_smem + d * 64 + vc_phys * 16 + (k_grp4 & 3) * 4) = tr;
                }
                fence_proxy_async_smem();
                __syncthreads();

                if (skp_base == 0) {
                    mbarrier_wait_parity_cta(mbar_q_addr, 0u);
                }
                tcgen05_fence_after_thread_sync();

                if (warp_id == 0) {
                    #pragma unroll
                    for (int ks = 0; ks < KS_STEPS; ++ks) {
                        uint64_t desc_q = sm100_qk_umma_desc<D, BLOCK_M>(sq_base, ks);
                        uint64_t desc_k = sm100_qk_umma_desc<D, BLOCK_N>(sk0,     ks);
                        if constexpr (QK_FP8) {
                            tcgen05_mma_f8_m128(tmem_base + static_cast<uint32_t>(D), desc_q, desc_k, IDESC_QK, ks > 0);
                        } else {
                            tcgen05_mma_s8_m128(tmem_base + static_cast<uint32_t>(D), desc_q, desc_k, IDESC_QK, ks > 0);
                        }
                    }
                    tcgen05_commit_1cta(mbar_umma_addr);
                }
                mbarrier_wait_parity_cta(mbar_umma_addr, umma_phase);
                umma_phase ^= 1u;
                tcgen05_fence_after_thread_sync();

                float s_row[64];
                float brk_m = -1e30f;
                #pragma unroll
                for (int seg = 0; seg < 4; ++seg) {
                    uint32_t raw_s[16];
                    tcgen05_ld_32x32b_x16(raw_s, my_tmem_s + static_cast<uint32_t>(seg * 16));
                    tcgen05_wait_ld();
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int col = seg * 16 + i;
                        const float4 mf = smem_meta[col];
                        const float r_val = QK_FP8 ? __uint_as_float(raw_s[i]) : static_cast<float>(static_cast<int32_t>(raw_s[i]));
                        const float fv = (mf.y > -1e20f) ? (r_val * (q_sc * mf.x) + mf.y) : -1e30f;
                        s_row[col] = fv;
                        brk_m = fmaxf(brk_m, fv);
                    }
                }

                const bool row_nz = (brk_m > m_max - 15.5f);
                if (__syncthreads_or(row_nz)) {
                    float alpha = 1.0f;
                    if (row_nz && brk_m > m_max) {
                        alpha  = (m_max > -1e20f) ? fast_exp2f(m_max - brk_m) : 0.0f;
                        m_max  = brk_m;
                        l_part *= alpha;
                    }
                    if (o_initialized && __any_sync(0xffffffffu, alpha < 1.0f)) {
                        #pragma unroll
                        for (int c8 = 0; c8 < D; c8 += 8) {
                            uint32_t ob[8];
                            tcgen05_ld_32x32b_x8(ob, my_tmem_o + static_cast<uint32_t>(c8));
                            tcgen05_wait_ld();
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                ob[i] = __float_as_uint(__uint_as_float(ob[i]) * alpha);
                            }
                            tcgen05_st_32x32b_x8(my_tmem_o + static_cast<uint32_t>(c8), ob);
                            tcgen05_wait_st();
                        }
                    }

                    const float mb = m_max - 5.0f;
                    const float mf = m_max - 15.0f;
                    float lp = 0.0f;
                    #pragma unroll
                    for (int vc_log = 0; vc_log < 4; ++vc_log) {
                        uint4 pk16 = make_uint4(0, 0, 0, 0);
                        if (row_nz) {
                            const int c0 = vc_log * 16;
                            #define SM100_EXP(idx) ((s_row[c0 + (idx)] > mf) ? fast_exp2f(s_row[c0 + (idx)] - mb) : 0.0f)
                            pk16.x = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP(0),  SM100_EXP(1),  SM100_EXP(2),  SM100_EXP(3),  lp);
                            pk16.y = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP(4),  SM100_EXP(5),  SM100_EXP(6),  SM100_EXP(7),  lp);
                            pk16.z = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP(8),  SM100_EXP(9),  SM100_EXP(10), SM100_EXP(11), lp);
                            pk16.w = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP(12), SM100_EXP(13), SM100_EXP(14), SM100_EXP(15), lp);
                            #undef SM100_EXP
                        }
                        int vc_phys = swizzle_64B_col16(tid, vc_log);
                        *reinterpret_cast<uint4*>(p_smem_base + tid * 64 + vc_phys * 16) = pk16;
                    }
                    l_part += lp;

                    fence_proxy_async_smem();
                    __syncthreads();
                    tcgen05_fence_after_thread_sync();

                    if (warp_id == 0) {
                        uint64_t desc_p0 = make_umma_smem_desc(sp_base + 0u,  512u, 4u);
                        uint64_t desc_p1 = make_umma_smem_desc(sp_base + 32u, 512u, 4u);
                        uint64_t desc_v0 = make_umma_smem_desc(sv0     + 0u,  512u, 4u);
                        uint64_t desc_v1 = make_umma_smem_desc(sv0     + 32u, 512u, 4u);
                        tcgen05_mma_f8_m128(tmem_base, desc_p0, desc_v0, IDESC_PV, o_initialized);
                        tcgen05_mma_f8_m128(tmem_base, desc_p1, desc_v1, IDESC_PV, true);
                        tcgen05_commit_1cta(mbar_umma_addr);
                    }
                    mbarrier_wait_parity_cta(mbar_umma_addr, umma_phase);
                    umma_phase ^= 1u;
                    tcgen05_fence_after_thread_sync();
                    o_initialized = true;
                }
                __syncthreads();
            }
        }
    }

    // ========================================================================
    // STAGE B: TMA-Pipelined Active Fine Bricks (`tcgen05` QK^T + TMEM PV)
    // ========================================================================
    if (num_active > 0) {
        uint8_t*       k_smem_base  = dyn_smem;
        uint8_t*       v_smem_base  = dyn_smem + STAGES * STAGE_K_BYTES;
        float*         sc_smem_base = reinterpret_cast<float*>(dyn_smem + SC_OFF);
        const uint32_t u_hq_b       = static_cast<uint32_t>(h_q_count);
        const uint32_t u_gqa_b      = (h_kv_count > 0 && h_kv_count < h_q_count)
                                    ? (u_hq_b / static_cast<uint32_t>(h_kv_count)) : 1u;
        const int64_t  b_hkv_b      = static_cast<int64_t>(blockIdx.y / u_hq_b) * h_kv_count
                                    + static_cast<int64_t>((blockIdx.y % u_hq_b) / u_gqa_b);
        const int32_t* act_list     = active_indices + row_idx * active_stride;
        const int8_t*  k_head_gmem  = K_int8  + b_hkv_b * fine_kv_bricks * STAGE_K_BYTES;
        const uint8_t* v_head_gmem  = V_fp8_T + b_hkv_b * fine_kv_bricks * STAGE_V_BYTES;
        const float*   sc_head_gmem = K_scale + b_hkv_b * fine_kv_bricks * BLOCK_N;

        auto issue_tma_stage = [&](int step_idx, int stage_slot) {
            const int64_t brk_id = static_cast<int64_t>(__ldg(&act_list[step_idx]) & CAUSAL_BRK_ID_MASK);
            tma_warp_issue_kv_brick<STAGE_K_BYTES, STAGE_V_BYTES, STAGE_SC_BYTES>(
                smem_u32_addr(dyn_smem + MBAR_KV_OFF + static_cast<uint32_t>(stage_slot) * 8u),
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
            mbarrier_wait_parity_cta(mbar_q_addr, 0u);
        }

        int32_t my_q_tag = 0;
        const int32_t b_idx_m = static_cast<int32_t>(blockIdx.y / u_hq_b);
        if (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0 && brick_to_seq != nullptr) {
            const int64_t m_glob_q = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
            int32_t s_q = __ldg(&brick_to_seq[m_glob_q * BLOCK_M + tid]);
            my_q_tag = masked_query_token_tag(s_q, b_idx_m, causal_span, causal_prefix, causal_vid_end);
        }

        for (int step = 0; step < num_active; ++step) {
            const int      cur_stage = step & (STAGES - 1);
            const uint32_t cur_phase = static_cast<uint32_t>((step >> STAGE_SHIFT) & 1);
            mbarrier_wait_parity_cta(
                smem_u32_addr(dyn_smem + MBAR_KV_OFF + static_cast<uint32_t>(cur_stage) * 8u),
                cur_phase
            );
            tcgen05_fence_after_thread_sync();

            const uint32_t sk_stage = smem_u32_addr(k_smem_base + cur_stage * STAGE_K_BYTES);
            const uint32_t sv_stage = smem_u32_addr(v_smem_base + cur_stage * STAGE_V_BYTES);
            const float*   k_sc_brk = sc_smem_base + cur_stage * BLOCK_N;

            if (warp_id == 0) {
                #pragma unroll
                for (int ks = 0; ks < KS_STEPS; ++ks) {
                    uint64_t desc_q = sm100_qk_umma_desc<D, BLOCK_M>(sq_base,  ks);
                    uint64_t desc_k = sm100_qk_umma_desc<D, BLOCK_N>(sk_stage, ks);
                    if constexpr (QK_FP8) {
                        tcgen05_mma_f8_m128(tmem_base + static_cast<uint32_t>(D), desc_q, desc_k, IDESC_QK, ks > 0);
                    } else {
                        tcgen05_mma_s8_m128(tmem_base + static_cast<uint32_t>(D), desc_q, desc_k, IDESC_QK, ks > 0);
                    }
                }
                tcgen05_commit_1cta(mbar_umma_addr);
            }

            const int32_t cur_raw_act   = __ldg(&act_list[step]);
            const int64_t cur_brk       = static_cast<int64_t>(cur_raw_act & CAUSAL_BRK_ID_MASK);
            const bool    is_causal_brk = (causal_span > RAY_SPAN_VARLEN_SEG_ONLY && causal_span != 0)
                                       && ((cur_raw_act & CAUSAL_BRK_MASK_FLAG) != 0);
            const int     valid_n       = (fine_brick_valid != nullptr)
                ? __ldg(&fine_brick_valid[cur_brk])
                : min(BLOCK_N, static_cast<int>(seq_len - cur_brk * BLOCK_N));

            int32_t* smem_k_tag = reinterpret_cast<int32_t*>(p_smem_base);
            if (is_causal_brk) {
                if (tid < BLOCK_N) {
                    const int64_t k_glob = (causal_halo_start < 0)
                        ? cur_brk
                        : ((cur_brk < causal_halo_len)
                            ? (static_cast<int64_t>(causal_halo_start) + cur_brk)
                            : (static_cast<int64_t>(causal_num_vid_bricks) + (cur_brk - causal_halo_len)));
                    int32_t s_k = (tid < valid_n) ? __ldg(&brick_to_seq[k_glob * BLOCK_N + tid]) : -1;
                    smem_k_tag[tid] = (tid < valid_n)
                        ? masked_key_token_tag(s_k, b_idx_m, causal_span, causal_prefix, causal_vid_end)
                        : 0;
                }
                __syncthreads();
            }

            mbarrier_wait_parity_cta(mbar_umma_addr, umma_phase);
            umma_phase ^= 1u;
            tcgen05_fence_after_thread_sync();

            float s_row[64];
            float brk_m = -1e31f;
            #pragma unroll
            for (int seg = 0; seg < 4; ++seg) {
                uint32_t raw_s[16];
                tcgen05_ld_32x32b_x16(raw_s, my_tmem_s + static_cast<uint32_t>(seg * 16));
                tcgen05_wait_ld();
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int col = seg * 16 + i;
                    const float r_val = QK_FP8 ? __uint_as_float(raw_s[i]) : static_cast<float>(static_cast<int32_t>(raw_s[i]));
                    float fv = (r_val * k_sc_brk[col]) * q_sc;
                    if (col >= valid_n || (is_causal_brk && !is_masked_pair_allowed(my_q_tag, smem_k_tag[col], causal_span))) {
                        fv = -1e31f;
                    }
                    s_row[col] = fv;
                    brk_m = fmaxf(brk_m, fv);
                }
            }

            const bool row_nz = (brk_m > m_max - 15.5f);
            if (__syncthreads_or(row_nz)) {
                float alpha = 1.0f;
                if (row_nz && brk_m > m_max) {
                    alpha  = (m_max > -1e20f) ? fast_exp2f(m_max - brk_m) : 0.0f;
                    m_max  = brk_m;
                    l_part *= alpha;
                }
                if (o_initialized && __any_sync(0xffffffffu, alpha < 1.0f)) {
                    #pragma unroll
                    for (int c8 = 0; c8 < D; c8 += 8) {
                        uint32_t ob[8];
                        tcgen05_ld_32x32b_x8(ob, my_tmem_o + static_cast<uint32_t>(c8));
                        tcgen05_wait_ld();
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            ob[i] = __float_as_uint(__uint_as_float(ob[i]) * alpha);
                        }
                        tcgen05_st_32x32b_x8(my_tmem_o + static_cast<uint32_t>(c8), ob);
                        tcgen05_wait_st();
                    }
                }

                const float mb = m_max - 5.0f;
                const float mf = m_max - 15.0f;
                const bool  unmasked_brick = (valid_n == BLOCK_N) && !is_causal_brk;
                float lp = 0.0f;
                #pragma unroll
                for (int vc_log = 0; vc_log < 4; ++vc_log) {
                    uint4 pk16 = make_uint4(0, 0, 0, 0);
                    if (row_nz) {
                        const int c0 = vc_log * 16;
                        if (unmasked_brick) {
                            #define SM100_EXP_U(idx) fast_exp2f(s_row[c0 + (idx)] - mb)
                            pk16.x = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP_U(0),  SM100_EXP_U(1),  SM100_EXP_U(2),  SM100_EXP_U(3),  lp);
                            pk16.y = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP_U(4),  SM100_EXP_U(5),  SM100_EXP_U(6),  SM100_EXP_U(7),  lp);
                            pk16.z = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP_U(8),  SM100_EXP_U(9),  SM100_EXP_U(10), SM100_EXP_U(11), lp);
                            pk16.w = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP_U(12), SM100_EXP_U(13), SM100_EXP_U(14), SM100_EXP_U(15), lp);
                            #undef SM100_EXP_U
                        } else {
                            #define SM100_EXP_M(idx) ((s_row[c0 + (idx)] > mf) ? fast_exp2f(s_row[c0 + (idx)] - mb) : 0.0f)
                            pk16.x = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP_M(0),  SM100_EXP_M(1),  SM100_EXP_M(2),  SM100_EXP_M(3),  lp);
                            pk16.y = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP_M(4),  SM100_EXP_M(5),  SM100_EXP_M(6),  SM100_EXP_M(7),  lp);
                            pk16.z = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP_M(8),  SM100_EXP_M(9),  SM100_EXP_M(10), SM100_EXP_M(11), lp);
                            pk16.w = pack_f32x4_to_e4m3x4_fast_sum(SM100_EXP_M(12), SM100_EXP_M(13), SM100_EXP_M(14), SM100_EXP_M(15), lp);
                            #undef SM100_EXP_M
                        }
                    }
                    int vc_phys = swizzle_64B_col16(tid, vc_log);
                    *reinterpret_cast<uint4*>(p_smem_base + tid * 64 + vc_phys * 16) = pk16;
                }
                l_part += lp;

                fence_proxy_async_smem();
                __syncthreads();
                tcgen05_fence_after_thread_sync();

                if (warp_id == 0) {
                    uint64_t desc_p0 = make_umma_smem_desc(sp_base  + 0u,  512u, 4u);
                    uint64_t desc_p1 = make_umma_smem_desc(sp_base  + 32u, 512u, 4u);
                    uint64_t desc_v0 = make_umma_smem_desc(sv_stage + 0u,  512u, 4u);
                    uint64_t desc_v1 = make_umma_smem_desc(sv_stage + 32u, 512u, 4u);
                    tcgen05_mma_f8_m128(tmem_base, desc_p0, desc_v0, IDESC_PV, o_initialized);
                    tcgen05_mma_f8_m128(tmem_base, desc_p1, desc_v1, IDESC_PV, true);
                    tcgen05_commit_1cta(mbar_umma_addr);
                }
                mbarrier_wait_parity_cta(mbar_umma_addr, umma_phase);
                umma_phase ^= 1u;
                tcgen05_fence_after_thread_sync();
                o_initialized = true;
            }

            if (step + STAGES < num_active && warp_id == 0) {
                fence_proxy_async_smem();
                issue_tma_stage(step + STAGES, cur_stage);
            }
        }
    }

    // ========================================================================
    // STAGE C: Epilogue (`TMEM -> Coalesced NHD / FP8 / LSE`) + `tcgen05.dealloc`
    // ========================================================================
    const int64_t  m_global      = static_cast<int64_t>(m_sb_start) + static_cast<int64_t>(blockIdx.x);
    const uint32_t u_hq_c        = static_cast<uint32_t>(h_q_count);
    const uint32_t u_gqa_c       = (h_kv_count > 0 && h_kv_count < h_q_count)
                                 ? (u_hq_c / static_cast<uint32_t>(h_kv_count)) : 1u;
    const int64_t  b_idx         = static_cast<int64_t>(blockIdx.y / u_hq_c);
    const int64_t  h_q           = static_cast<int64_t>(blockIdx.y % u_hq_c);
    const int64_t  h_kv_local    = static_cast<int64_t>((blockIdx.y % u_hq_c) / u_gqa_c);
    const float*   vs_head       = v_scale + (b_idx * h_kv_stats_stride + h_kv_local) * D;
    const int32_t* sb_q_lut      = (brick_to_seq != nullptr) ? (brick_to_seq + m_global * BLOCK_M) : nullptr;
    const int32_t  eff_hq_stride = (h_q_stride < 0) ? (-h_q_stride) : h_q_stride;
    const bool     per_elem_gate = (gate_logits_bsh != nullptr && h_q_stride < 0);
    const int64_t  lse_seq_len   = static_cast<int64_t>(out_seq_len) + ((output_aux_nhd != nullptr) ? static_cast<int64_t>(aux_seq_len) : 0);

    const int32_t s_orig = (sb_q_lut != nullptr)
        ? __ldg(&sb_q_lut[tid])
        : static_cast<int32_t>(m_global * BLOCK_M + tid);
    const int32_t rel_s  = s_orig - out_seq_offset;
    const bool    v_pri  = (s_orig >= 0 && s_orig < seq_len && rel_s >= 0 && rel_s < out_seq_len);
    const int32_t aux_s  = rel_s - out_seq_len;
    const bool    v_aux  = (!v_pri && output_aux_nhd != nullptr && s_orig >= 0 && s_orig < seq_len && aux_s >= 0 && aux_s < aux_seq_len);

    const int64_t pri_tok_idx = (b_idx * out_seq_len + rel_s) * eff_hq_stride + h_q;
    const int64_t aux_tok_idx = (b_idx * aux_seq_len + aux_s) * eff_hq_stride + h_q;

    float inv_d = (o_initialized && l_part > 0.0f) ? (1.0f / l_part) : 0.0f;
    if (gate_logits_bsh != nullptr && h_q_stride > 0 && v_pri) {
        inv_d *= fast_2sigmoidf(to_f32<data_t>(__ldg(&gate_logits_bsh[pri_tok_idx])));
    }

    if (out_scale_pri == nullptr) {
        __syncthreads();
        constexpr int WARP_STAGE_BYTES = 32 * ((D == 96) ? 128 : D) * 2;
        data_t* my_out_row = v_pri
            ? (output_nhd + pri_tok_idx * D)
            : (v_aux ? (output_aux_nhd + aux_tok_idx * D) : nullptr);
        if (__any_sync(0xffffffffu, my_out_row != nullptr)) {
            sm100_epilogue_store_warp_rows<data_t, D>(
                dyn_smem + warp_id * WARP_STAGE_BYTES,
                my_tmem_o, vs_head, gate_logits_bsh,
                pri_tok_idx, v_pri, per_elem_gate, o_initialized,
                inv_d, my_out_row, lane
            );
        }
    } else {
        uint8_t* fp8_pri    = reinterpret_cast<uint8_t*>(output_nhd);
        uint8_t* fp8_aux    = reinterpret_cast<uint8_t*>(output_aux_nhd);
        uint8_t* my_fp8_row = v_pri
            ? (fp8_pri + pri_tok_idx * D)
            : (v_aux ? (fp8_aux + aux_tok_idx * D) : nullptr);
        float sc_out = 1e-12f;
        sm100_epilogue_store_fp8_row<data_t, D>(
            my_tmem_o, vs_head, gate_logits_bsh,
            pri_tok_idx, v_pri, per_elem_gate, o_initialized,
            inv_d, my_fp8_row, sc_out
        );
        if (v_pri) {
            out_scale_pri[pri_tok_idx] = sc_out;
        } else if (v_aux && out_scale_aux != nullptr) {
            out_scale_aux[aux_tok_idx] = sc_out;
        }
    }

    if (lse_bhs != nullptr && (v_pri || v_aux)) {
        float* lse_head = lse_bhs + (b_idx * eff_hq_stride + h_q) * lse_seq_len;
        float  base_lse = lse_head[rel_s];
        lse_head[rel_s] = (o_initialized && l_part > 0.0f)
            ? (base_lse + (m_max + fast_log2f(l_part * INV_FP8_PV_P_SCALE)) * LN2_F32)
            : __int_as_float(0xff800000u);
    }

    if (has_work) {
        __syncthreads();
        if (warp_id == 0) {
            tcgen05_dealloc_1cta(tmem_base, N_TMEM_COLS);
        }
    }
#else
    (void)Q_int8; (void)Q_scale; (void)K_int8; (void)K_scale; (void)V_fp8_T; (void)v_scale;
    (void)K_mp_int8; (void)V_mp_fp8; (void)mp_meta; (void)brick_to_seq; (void)fine_brick_valid;
    (void)active_indices; (void)skipped_indices; (void)brick_counts; (void)gate_logits_bsh;
    (void)output_nhd; (void)output_aux_nhd; (void)lse_bhs;
    (void)seq_len; (void)out_seq_offset; (void)out_seq_len; (void)aux_seq_len;
    (void)h_q_count; (void)h_q_stride; (void)h_kv_count; (void)h_kv_stats_stride;
    (void)m_sb_start; (void)m_sb_win_count; (void)fine_kv_bricks; (void)mp_stride_bricks;
    (void)active_stride; (void)skipped_stride;
    (void)causal_span; (void)causal_prefix; (void)causal_vid_end;
    (void)causal_halo_start; (void)causal_halo_len; (void)causal_num_vid_bricks;
    (void)out_scale_pri; (void)out_scale_aux;
#endif
}

// ============================================================================
// Unmasked Full-Sequence Dense SM100a Forward Kernel (`tcgen05` + `TMEM`)
// ============================================================================

template <typename data_t, int D, bool QK_FP8 = false>
__global__ __launch_bounds__(SM100_FWD_THREADS, sm100_fwd_min_ctas<D>()) void ray_attn_dense_sm100_fwd_kernel(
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
    static_assert(D == 64 || D == 96 || D == 128 || D == 256,
                  "Ray Attention SM100a DenseMMA supports D in {64, 96, 128, 256}");
#if RAY_ATTN_ARCH_SM100A
    extern __shared__ __align__(16) uint8_t dyn_smem[];

    constexpr int      STAGES         = sm100_fwd_stages<D>();
    constexpr int      STAGE_SHIFT    = sm100_fwd_stage_shift<D>();
    constexpr uint32_t N_TMEM_COLS    = sm100_tmem_cols<D>();
    constexpr uint32_t STAGE_K_BYTES  = BLOCK_N * D;
    constexpr uint32_t STAGE_V_BYTES  = D * BLOCK_N;
    constexpr uint32_t Q_SMEM_BYTES   = BLOCK_M * D;
    constexpr uint32_t P_SMEM_BYTES   = BLOCK_M * BLOCK_N;
    constexpr uint32_t STAGE_SC_BYTES = BLOCK_N * sizeof(float);
    constexpr int      KS_STEPS       = D / 32;

    constexpr uint32_t Q_OFF          = STAGES * (STAGE_K_BYTES + STAGE_V_BYTES);
    constexpr uint32_t P_OFF          = Q_OFF + Q_SMEM_BYTES;
    constexpr uint32_t SC_OFF         = P_OFF + P_SMEM_BYTES;
    constexpr uint32_t MBAR_Q_OFF     = SC_OFF + STAGES * STAGE_SC_BYTES;
    constexpr uint32_t MBAR_UMMA_OFF  = MBAR_Q_OFF + 8u;
    constexpr uint32_t MBAR_KV_OFF    = MBAR_UMMA_OFF + 8u;
    constexpr uint32_t TMEM_BASE_OFF  = MBAR_KV_OFF + static_cast<uint32_t>(STAGES) * 8u;

    constexpr uint32_t IDESC_QK = QK_FP8 ? make_umma_idesc_f8(BLOCK_M, BLOCK_N) : make_umma_idesc_s8(BLOCK_M, BLOCK_N);
    constexpr uint32_t IDESC_PV = make_umma_idesc_f8(BLOCK_M, D);

    const int64_t  m_local = static_cast<int64_t>(blockIdx.x);
    const int64_t  b_hq    = static_cast<int64_t>(blockIdx.y);
    const uint32_t u_hq    = static_cast<uint32_t>(h_q_count);
    const uint32_t u_gqa   = (h_kv_count > 0 && h_kv_count < h_q_count) ? (u_hq / static_cast<uint32_t>(h_kv_count)) : 1u;
    const int64_t  b_idx   = static_cast<int64_t>(blockIdx.y / u_hq);
    const int64_t  h_q     = static_cast<int64_t>(blockIdx.y % u_hq);
    const int64_t  h_kv_loc = static_cast<int64_t>((blockIdx.y % u_hq) / u_gqa);
    const int64_t  b_hkv   = b_idx * h_kv_count + h_kv_loc;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int64_t row_idx     = b_hq * m_sb_win_count + m_local;
    const int64_t m_global    = static_cast<int64_t>(m_sb_start) + m_local;
    const int     real_bricks = min(static_cast<int>(fine_kv_bricks), (seq_len > 0) ? ((seq_len + BLOCK_N - 1) / BLOCK_N) : 0);
    const bool    cta_valid_q = (m_global * BLOCK_M < static_cast<int64_t>(seq_len));
    const bool    has_work    = (real_bricks > 0 && cta_valid_q);

    const float q_sc = __ldg(&(reinterpret_cast<const float*>(Q_scale) + row_idx * BLOCK_M)[tid]);

    float m_max  = -1e30f;
    float l_part = 0.0f;
    bool  o_initialized = false;

    uint32_t tmem_base  = 0u;
    uint32_t my_tmem_o  = 0u;
    uint32_t my_tmem_s  = 0u;
    uint32_t umma_phase = 0u;

    if (has_work) {
        uint8_t*       k_smem_base    = dyn_smem;
        uint8_t*       v_smem_base    = dyn_smem + STAGES * STAGE_K_BYTES;
        uint8_t*       q_smem_base    = dyn_smem + Q_OFF;
        uint8_t*       p_smem_base    = dyn_smem + P_OFF;
        float*         sc_smem_base   = reinterpret_cast<float*>(dyn_smem + SC_OFF);
        const uint32_t sq_base        = smem_u32_addr(q_smem_base);
        const uint32_t sp_base        = smem_u32_addr(p_smem_base);
        const uint32_t mbar_q_addr    = smem_u32_addr(dyn_smem + MBAR_Q_OFF);
        const uint32_t mbar_umma_addr = smem_u32_addr(dyn_smem + MBAR_UMMA_OFF);
        const uint32_t tmem_ptr_smem  = smem_u32_addr(dyn_smem + TMEM_BASE_OFF);

        const int8_t*  q_sb_gmem    = Q_int8  + (row_idx * BLOCK_M) * D;
        const int8_t*  k_head_gmem  = K_int8  + b_hkv * fine_kv_bricks * STAGE_K_BYTES;
        const uint8_t* v_head_gmem  = V_fp8_T + b_hkv * fine_kv_bricks * STAGE_V_BYTES;
        const float*   sc_head_gmem = K_scale + b_hkv * fine_kv_bricks * BLOCK_N;

        if (tid == 0) {
            mbarrier_init_cta(mbar_q_addr,    1u);
            mbarrier_init_cta(mbar_umma_addr, 1u);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                mbarrier_init_cta(smem_u32_addr(dyn_smem + MBAR_KV_OFF + static_cast<uint32_t>(s) * 8u), 1u);
            }
        }
        if (warp_id == 0) {
            tcgen05_alloc_1cta(tmem_ptr_smem, N_TMEM_COLS);
            tcgen05_relinquish_alloc_permit_1cta();
        }
        __syncthreads();

        tmem_base = *reinterpret_cast<const uint32_t*>(dyn_smem + TMEM_BASE_OFF);
        my_tmem_o = tmem_base + (static_cast<uint32_t>(warp_id * 32) << 16);
        my_tmem_s = my_tmem_o + static_cast<uint32_t>(D);

        auto issue_tma_stage = [&](int step_idx, int stage_slot) {
            const int64_t brk_id = static_cast<int64_t>(step_idx);
            tma_warp_issue_kv_brick<STAGE_K_BYTES, STAGE_V_BYTES, STAGE_SC_BYTES>(
                smem_u32_addr(dyn_smem + MBAR_KV_OFF + static_cast<uint32_t>(stage_slot) * 8u),
                smem_u32_addr(k_smem_base  + stage_slot * STAGE_K_BYTES), k_head_gmem  + brk_id * STAGE_K_BYTES,
                smem_u32_addr(v_smem_base  + stage_slot * STAGE_V_BYTES), v_head_gmem  + brk_id * STAGE_V_BYTES,
                smem_u32_addr(sc_smem_base + stage_slot * BLOCK_N),       sc_head_gmem + brk_id * BLOCK_N
            );
        };

        if (warp_id == 0) {
            tma_warp_issue_1buf_evict_first<Q_SMEM_BYTES>(mbar_q_addr, sq_base, q_sb_gmem);
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                if (s < real_bricks) {
                    issue_tma_stage(s, s);
                }
            }
        }
        mbarrier_wait_parity_cta(mbar_q_addr, 0u);

        for (int step = 0; step < real_bricks; ++step) {
            const int      cur_stage = step & (STAGES - 1);
            const uint32_t cur_phase = static_cast<uint32_t>((step >> STAGE_SHIFT) & 1);
            mbarrier_wait_parity_cta(
                smem_u32_addr(dyn_smem + MBAR_KV_OFF + static_cast<uint32_t>(cur_stage) * 8u),
                cur_phase
            );
            tcgen05_fence_after_thread_sync();

            const int      valid_n  = min(BLOCK_N, seq_len - step * BLOCK_N);
            const float*   k_sc_brk = sc_smem_base + cur_stage * BLOCK_N;
            const uint32_t sk_stage = smem_u32_addr(k_smem_base + cur_stage * STAGE_K_BYTES);
            const uint32_t sv_stage = smem_u32_addr(v_smem_base + cur_stage * STAGE_V_BYTES);

            if (warp_id == 0) {
                #pragma unroll
                for (int ks = 0; ks < KS_STEPS; ++ks) {
                    uint64_t desc_q = sm100_qk_umma_desc<D, BLOCK_M>(sq_base,  ks);
                    uint64_t desc_k = sm100_qk_umma_desc<D, BLOCK_N>(sk_stage, ks);
                    if constexpr (QK_FP8) {
                        tcgen05_mma_f8_m128(tmem_base + static_cast<uint32_t>(D), desc_q, desc_k, IDESC_QK, ks > 0);
                    } else {
                        tcgen05_mma_s8_m128(tmem_base + static_cast<uint32_t>(D), desc_q, desc_k, IDESC_QK, ks > 0);
                    }
                }
                tcgen05_commit_1cta(mbar_umma_addr);
            }
            mbarrier_wait_parity_cta(mbar_umma_addr, umma_phase);
            umma_phase ^= 1u;
            tcgen05_fence_after_thread_sync();

            float s_row[64];
            float brk_m = -1e30f;
            #pragma unroll
            for (int seg = 0; seg < 4; ++seg) {
                uint32_t raw_s[16];
                tcgen05_ld_32x32b_x16(raw_s, my_tmem_s + static_cast<uint32_t>(seg * 16));
                tcgen05_wait_ld();
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int col = seg * 16 + i;
                    const float r_val = QK_FP8 ? __uint_as_float(raw_s[i]) : static_cast<float>(static_cast<int32_t>(raw_s[i]));
                    float fv = (col < valid_n) ? ((r_val * k_sc_brk[col]) * q_sc) : -1e30f;
                    s_row[col] = fv;
                    brk_m = fmaxf(brk_m, fv);
                }
            }

            const bool row_nz = (brk_m > m_max - 15.5f);
            if (__syncthreads_or(row_nz)) {
                float alpha = 1.0f;
                if (row_nz && brk_m > m_max) {
                    alpha  = (m_max > -1e20f) ? fast_exp2f(m_max - brk_m) : 0.0f;
                    m_max  = brk_m;
                    l_part *= alpha;
                }
                if (o_initialized && __any_sync(0xffffffffu, alpha < 1.0f)) {
                    #pragma unroll
                    for (int c8 = 0; c8 < D; c8 += 8) {
                        uint32_t ob[8];
                        tcgen05_ld_32x32b_x8(ob, my_tmem_o + static_cast<uint32_t>(c8));
                        tcgen05_wait_ld();
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            ob[i] = __float_as_uint(__uint_as_float(ob[i]) * alpha);
                        }
                        tcgen05_st_32x32b_x8(my_tmem_o + static_cast<uint32_t>(c8), ob);
                        tcgen05_wait_st();
                    }
                }

                const float mb = m_max - 5.0f;
                const float mf = m_max - 15.0f;
                float lp = 0.0f;
                #pragma unroll
                for (int vc_log = 0; vc_log < 4; ++vc_log) {
                    uint4 pk16 = make_uint4(0, 0, 0, 0);
                    if (row_nz) {
                        const int c0 = vc_log * 16;
                        if (valid_n == BLOCK_N) {
                            #define SM100_DEXP_U(idx) fast_exp2f(s_row[c0 + (idx)] - mb)
                            pk16.x = pack_f32x4_to_e4m3x4_fast_sum(SM100_DEXP_U(0),  SM100_DEXP_U(1),  SM100_DEXP_U(2),  SM100_DEXP_U(3),  lp);
                            pk16.y = pack_f32x4_to_e4m3x4_fast_sum(SM100_DEXP_U(4),  SM100_DEXP_U(5),  SM100_DEXP_U(6),  SM100_DEXP_U(7),  lp);
                            pk16.z = pack_f32x4_to_e4m3x4_fast_sum(SM100_DEXP_U(8),  SM100_DEXP_U(9),  SM100_DEXP_U(10), SM100_DEXP_U(11), lp);
                            pk16.w = pack_f32x4_to_e4m3x4_fast_sum(SM100_DEXP_U(12), SM100_DEXP_U(13), SM100_DEXP_U(14), SM100_DEXP_U(15), lp);
                            #undef SM100_DEXP_U
                        } else {
                            #define SM100_DEXP_M(idx) ((s_row[c0 + (idx)] > mf) ? fast_exp2f(s_row[c0 + (idx)] - mb) : 0.0f)
                            pk16.x = pack_f32x4_to_e4m3x4_fast_sum(SM100_DEXP_M(0),  SM100_DEXP_M(1),  SM100_DEXP_M(2),  SM100_DEXP_M(3),  lp);
                            pk16.y = pack_f32x4_to_e4m3x4_fast_sum(SM100_DEXP_M(4),  SM100_DEXP_M(5),  SM100_DEXP_M(6),  SM100_DEXP_M(7),  lp);
                            pk16.z = pack_f32x4_to_e4m3x4_fast_sum(SM100_DEXP_M(8),  SM100_DEXP_M(9),  SM100_DEXP_M(10), SM100_DEXP_M(11), lp);
                            pk16.w = pack_f32x4_to_e4m3x4_fast_sum(SM100_DEXP_M(12), SM100_DEXP_M(13), SM100_DEXP_M(14), SM100_DEXP_M(15), lp);
                            #undef SM100_DEXP_M
                        }
                    }
                    int vc_phys = swizzle_64B_col16(tid, vc_log);
                    *reinterpret_cast<uint4*>(p_smem_base + tid * 64 + vc_phys * 16) = pk16;
                }
                l_part += lp;

                fence_proxy_async_smem();
                __syncthreads();
                tcgen05_fence_after_thread_sync();

                if (warp_id == 0) {
                    uint64_t desc_p0 = make_umma_smem_desc(sp_base  + 0u,  512u, 4u);
                    uint64_t desc_p1 = make_umma_smem_desc(sp_base  + 32u, 512u, 4u);
                    uint64_t desc_v0 = make_umma_smem_desc(sv_stage + 0u,  512u, 4u);
                    uint64_t desc_v1 = make_umma_smem_desc(sv_stage + 32u, 512u, 4u);
                    tcgen05_mma_f8_m128(tmem_base, desc_p0, desc_v0, IDESC_PV, o_initialized);
                    tcgen05_mma_f8_m128(tmem_base, desc_p1, desc_v1, IDESC_PV, true);
                    tcgen05_commit_1cta(mbar_umma_addr);
                }
                mbarrier_wait_parity_cta(mbar_umma_addr, umma_phase);
                umma_phase ^= 1u;
                tcgen05_fence_after_thread_sync();
                o_initialized = true;
            }

            if (step + STAGES < real_bricks && warp_id == 0) {
                fence_proxy_async_smem();
                issue_tma_stage(step + STAGES, cur_stage);
            }
        }
    }

    if (!cta_valid_q) return;

    const float*  vs_head       = v_scale + (b_idx * h_kv_stats_stride + h_kv_loc) * D;
    const int32_t eff_hq_stride = (h_q_stride < 0) ? (-h_q_stride) : h_q_stride;
    const bool    per_elem_gate = (gate_logits_bsh != nullptr && h_q_stride < 0);
    const int64_t lse_seq_len   = static_cast<int64_t>(out_seq_len) + ((output_aux_nhd != nullptr) ? static_cast<int64_t>(aux_seq_len) : 0);

    const int32_t s_orig = static_cast<int32_t>(m_global * BLOCK_M + tid);
    const int32_t rel_s  = s_orig - out_seq_offset;
    const bool    v_pri  = (s_orig >= 0 && s_orig < seq_len && rel_s >= 0 && rel_s < out_seq_len);
    const int32_t aux_s  = rel_s - out_seq_len;
    const bool    v_aux  = (!v_pri && output_aux_nhd != nullptr && s_orig >= 0 && s_orig < seq_len && aux_s >= 0 && aux_s < aux_seq_len);

    const int64_t pri_tok_idx = (b_idx * out_seq_len + rel_s) * eff_hq_stride + h_q;
    const int64_t aux_tok_idx = (b_idx * aux_seq_len + aux_s) * eff_hq_stride + h_q;

    float inv_d = (o_initialized && l_part > 0.0f) ? (1.0f / l_part) : 0.0f;
    if (gate_logits_bsh != nullptr && h_q_stride > 0 && v_pri) {
        inv_d *= fast_2sigmoidf(to_f32<data_t>(__ldg(&gate_logits_bsh[pri_tok_idx])));
    }

    if (out_scale_pri == nullptr) {
        __syncthreads();
        constexpr int WARP_STAGE_BYTES = 32 * ((D == 96) ? 128 : D) * 2;
        data_t* my_out_row = v_pri
            ? (output_nhd + pri_tok_idx * D)
            : (v_aux ? (output_aux_nhd + aux_tok_idx * D) : nullptr);
        if (__any_sync(0xffffffffu, my_out_row != nullptr)) {
            sm100_epilogue_store_warp_rows<data_t, D>(
                dyn_smem + warp_id * WARP_STAGE_BYTES,
                my_tmem_o, vs_head, gate_logits_bsh,
                pri_tok_idx, v_pri, per_elem_gate, o_initialized,
                inv_d, my_out_row, lane
            );
        }
    } else {
        uint8_t* fp8_pri    = reinterpret_cast<uint8_t*>(output_nhd);
        uint8_t* fp8_aux    = reinterpret_cast<uint8_t*>(output_aux_nhd);
        uint8_t* my_fp8_row = v_pri
            ? (fp8_pri + pri_tok_idx * D)
            : (v_aux ? (fp8_aux + aux_tok_idx * D) : nullptr);
        float sc_out = 1e-12f;
        sm100_epilogue_store_fp8_row<data_t, D>(
            my_tmem_o, vs_head, gate_logits_bsh,
            pri_tok_idx, v_pri, per_elem_gate, o_initialized,
            inv_d, my_fp8_row, sc_out
        );
        if (v_pri) {
            out_scale_pri[pri_tok_idx] = sc_out;
        } else if (v_aux && out_scale_aux != nullptr) {
            out_scale_aux[aux_tok_idx] = sc_out;
        }
    }

    if (lse_bhs != nullptr && (v_pri || v_aux)) {
        float* lse_head = lse_bhs + (b_idx * eff_hq_stride + h_q) * lse_seq_len;
        float  base_lse = lse_head[rel_s];
        lse_head[rel_s] = (o_initialized && l_part > 0.0f)
            ? (base_lse + (m_max + fast_log2f(l_part * INV_FP8_PV_P_SCALE)) * LN2_F32)
            : __int_as_float(0xff800000u);
    }

    if (has_work) {
        __syncthreads();
        if (warp_id == 0) {
            tcgen05_dealloc_1cta(tmem_base, N_TMEM_COLS);
        }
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

} // namespace ray_attn
