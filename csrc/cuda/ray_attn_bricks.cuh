#pragma once

// ============================================================================
// Brick Topology LUTs, Mask Precomputation, Head Stats, & Q/KV Brick Quantizers
//
// Navigation map for this header (compiled inside `ray_attn_bricks_router.cu`):
//   Section 1 (L15)  : Topology & Mask Builders
//                      - `build_3d_brick_lut_kernel`         : Uniform 3D (2,4,8) / 2D (1,8,8) LUT
//                      - `build_varlen_brick_lut_kernel`     : Ragged `cu_seqlens` multi-res LUT
//                      - `build_varlen_token_causal_kernel`  : Per-token `(q_cblk, k_cblk)` causal IDs
//                      - `prepare_brick_mask_meta_kernel`    : Per-brick 32-region bitmask & causal range
//   Section 2 (L432) : Global Head Statistics (`smooth_k` Mean `mu_K` & Per-Channel `v_scale`)
//                      - `compute_head_stats_nhd_kernel`     : Single-CTA loop for moderate `S`
//                      - `compute_head_stats_2d_nhd_kernel`  : 2D grid-split atomic reduction for long `S`
//   Section 3 (L661) : Query Super-Brick Gather & Quantization (`128` rows/SB)
//                      - `gather_quant_q_superbricks_nhd_kernel`: Optional RoPE + WHT-INT8/FP8 + `Q_bar`
//   Section 4 (L857) : Key/Value Brick Gather, Quantization, & Tier-1 Multipoles (`64` rows/brick)
//                      - `gather_quant_kv_bricks_nhd_kernel` : Optional RoPE + `smooth_k` + WHT-INT8/FP8
//                                                              K + FP8 E4M3 V + `K_bar` + 4 Tier-1 poles
// ============================================================================

#include "ray_attn_common.cuh"
#include "ray_attn_transforms.cuh"

namespace ray_attn {

// ============================================================================
// 1. Unified 3D (2, 4, 8) Video / 2D (1, 8, 8) Image Brick LUT Builder
//    - grid_t > 1  : 3D (2, 4, 8) spatiotemporal bricks (4 x (1,2,8) multipoles)
//    - grid_t <= 1 : 2D (1, 8, 8) spatial bricks ordered as 4 isotropic (1,4,4)
//                    sub-patches so every 16-token multipole is a 4x4 patch!
// ============================================================================

__global__ void build_3d_brick_lut_kernel(
    int32_t* __restrict__ brick_to_seq,       // [num_kv_bricks * 64]
    int32_t* __restrict__ brick_valid_count,  // [num_kv_bricks]
    int4* __restrict__ brick_coords,          // [num_kv_bricks]: (ut, uh, uw, role_flag)
    int64_t seq_len,
    int64_t grid_t,
    int64_t grid_h,
    int64_t grid_w,
    int64_t num_sink_tokens, // >=0: suffix tokens; <0: prefix tokens of count -num_sink_tokens
    int64_t num_vid_bricks,
    int64_t num_kv_bricks)
{
    int64_t b_id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b_id >= num_kv_bricks) return;

    const bool is_2d = (grid_t <= 1);
    const int64_t bt = is_2d ? 1 : BRICK_T;
    const int64_t bh = is_2d ? 8 : BRICK_H;
    const int64_t bw = is_2d ? 8 : BRICK_W;

    const int64_t nt = (grid_t + bt - 1) / bt;
    const int64_t nh = (grid_h + bh - 1) / bh;
    const int64_t nw = (grid_w + bw - 1) / bw;
    const int64_t grid_vol = grid_t * grid_h * grid_w;
    const int64_t prefix_sink = (num_sink_tokens < 0) ? (-num_sink_tokens) : 0;
    const int64_t vid_end = prefix_sink + grid_vol;

    int32_t* out_slots = brick_to_seq + b_id * BLOCK_N;

    if (b_id < num_vid_bricks) {
        // ih varies fastest so pairs (2*m, 2*m+1) form contiguous (2, 8, 8) or (1, 16, 8) Query Super-Bricks
        int64_t ih = b_id % nh;
        int64_t rem = b_id / nh;
        int64_t iw = rem % nw;
        int64_t it = rem / nw;

        int64_t t0 = it * bt;
        int64_t h0 = ih * bh;
        int64_t w0 = iw * bw;

        int valid = 0;
        if (is_2d) {
            // Order 8x8 spatial brick into four 4x4 sub-quadrants (16 tokens each)
            for (int qh = 0; qh < 2; ++qh) {
                for (int qw = 0; qw < 2; ++qw) {
                    for (int dh = 0; dh < 4; ++dh) {
                        for (int dw = 0; dw < 4; ++dw) {
                            int64_t h = h0 + qh * 4 + dh;
                            int64_t w = w0 + qw * 4 + dw;
                            if (h < grid_h && w < grid_w) {
                                int64_t s = prefix_sink + h * grid_w + w;
                                if (s < seq_len) {
                                    out_slots[valid++] = static_cast<int32_t>(s);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (int dt = 0; dt < BRICK_T; ++dt) {
                for (int dh = 0; dh < BRICK_H; ++dh) {
                    for (int dw = 0; dw < BRICK_W; ++dw) {
                        int64_t t = t0 + dt;
                        int64_t h = h0 + dh;
                        int64_t w = w0 + dw;
                        if (t < grid_t && h < grid_h && w < grid_w) {
                            int64_t s = prefix_sink + (t * grid_h + h) * grid_w + w;
                            if (s < seq_len) {
                                out_slots[valid++] = static_cast<int32_t>(s);
                            }
                        }
                    }
                }
            }
        }
        for (int rem_i = valid; rem_i < BLOCK_N; ++rem_i) {
            out_slots[rem_i] = -1;
        }
        brick_valid_count[b_id] = valid;
        // Pin first/last slabs plus periodic temporal keyframes every 8 slabs (~5.1s @ 25fps) on long clips (nt >= 12)
        // so midpoint transitions (e.g. t = T/2) maintain continuous co-located fine anchors and Tier-1 shot fences.
        const bool is_temp_anchor = !is_2d && (
            it == 0 || it == nt - 1 || (nt >= 12 && (it & 7) == 0)
        );
        int role = (valid == 0) ? -1 : (is_temp_anchor ? 1 : 0);
        brick_coords[b_id] = make_int4(static_cast<int>(it), static_cast<int>(ih), static_cast<int>(iw), role);
    } else {
        int64_t sun_idx = b_id - num_vid_bricks;
        int64_t suffix_count = (seq_len > vid_end) ? (seq_len - vid_end) : 0;
        int64_t total_sun_tokens = prefix_sink + suffix_count;
        int64_t sun_start = sun_idx * BLOCK_N;

        int valid = 0;
        for (int i = 0; i < BLOCK_N; ++i) {
            int64_t idx = sun_start + i;
            if (idx < total_sun_tokens) {
                int64_t s = (idx < prefix_sink) ? idx : (vid_end + (idx - prefix_sink));
                out_slots[valid++] = static_cast<int32_t>(s);
            }
        }
        for (int rem_i = valid; rem_i < BLOCK_N; ++rem_i) {
            out_slots[rem_i] = -1;
        }
        brick_valid_count[b_id] = valid;
        int role = (valid > 0) ? 2 : -1;
        brick_coords[b_id] = make_int4(-1, -1, -1, role);
    }
}

// ============================================================================
// 1B. Packed Variable-Length (`cu_seqlens`) Multi-Resolution Brick LUT Builder
//     Tags `brick_coords[b_id].w = (seg_id << 8) | base_role` (`-1` if empty)
//     so single-launch GPU routing isolates segments with ZERO padding waste!
// ============================================================================

__global__ void build_varlen_brick_lut_kernel(
    int32_t* __restrict__ brick_to_seq,           // [num_kv_bricks * 64]
    int32_t* __restrict__ brick_valid_count,      // [num_kv_bricks]
    int4* __restrict__ brick_coords,              // [num_kv_bricks]: (ut, uh, uw, (seg_id<<8)|role)
    const int32_t* __restrict__ cu_seqlens,       // [num_segs + 1]
    const int4* __restrict__ seg_grids,           // [num_segs]: (grid_t, grid_h, grid_w, num_sink_tokens)
    const int32_t* __restrict__ seg_brk_offsets,  // [num_segs + 1]
    int32_t num_segs,
    int64_t num_kv_bricks)
{
    int64_t b_id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b_id >= num_kv_bricks) return;

    int32_t* out_slots = brick_to_seq + b_id * BLOCK_N;

    int32_t total_seg_brks = __ldg(&seg_brk_offsets[num_segs]);
    if (num_segs <= 0 || b_id >= static_cast<int64_t>(total_seg_brks)) {
        for (int i = 0; i < BLOCK_N; ++i) out_slots[i] = -1;
        brick_valid_count[b_id] = 0;
        brick_coords[b_id] = make_int4(-1, -1, -1, -1);
        return;
    }

    int32_t lo = 0;
    int32_t hi = num_segs - 1;
    while (lo < hi) {
        int32_t mid = (lo + hi + 1) >> 1;
        if (static_cast<int64_t>(__ldg(&seg_brk_offsets[mid])) <= b_id) lo = mid;
        else                                                            hi = mid - 1;
    }
    const int32_t seg_id    = lo;
    const int64_t brk_start = static_cast<int64_t>(__ldg(&seg_brk_offsets[seg_id]));
    const int64_t b_local   = b_id - brk_start;

    const int64_t seg_seq_start = static_cast<int64_t>(__ldg(&cu_seqlens[seg_id]));
    const int64_t seg_seq_end   = static_cast<int64_t>(__ldg(&cu_seqlens[seg_id + 1]));
    const int64_t seg_len       = max(int64_t(0), seg_seq_end - seg_seq_start);

    const int4 gm = __ldg(&seg_grids[seg_id]);
    const int64_t grid_t = max(int64_t(1), static_cast<int64_t>(gm.x));
    const int64_t grid_h = max(int64_t(1), static_cast<int64_t>(gm.y));
    const int64_t grid_w = max(int64_t(1), static_cast<int64_t>(gm.z));
    const int64_t num_sink_tokens = static_cast<int64_t>(gm.w);

    const bool is_2d  = (grid_t <= 1);
    const int64_t bt  = is_2d ? 1 : BRICK_T;
    const int64_t bh  = is_2d ? 8 : BRICK_H;
    const int64_t bw  = is_2d ? 8 : BRICK_W;
    const int64_t nt  = (grid_t + bt - 1) / bt;
    const int64_t nh  = (grid_h + bh - 1) / bh;
    const int64_t nw  = (grid_w + bw - 1) / bw;
    const int64_t num_vid_bricks = nt * nh * nw;

    const int64_t grid_vol    = grid_t * grid_h * grid_w;
    const int64_t prefix_sink = (num_sink_tokens < 0) ? (-num_sink_tokens) : 0;
    const int64_t vid_end     = prefix_sink + grid_vol;
    const int64_t suffix_cnt  = (seg_len > vid_end) ? (seg_len - vid_end) : 0;
    const int64_t total_sun   = prefix_sink + suffix_cnt;
    const int64_t num_sun_brks = (total_sun + BLOCK_N - 1) / BLOCK_N;

    if (seg_len <= 0 || b_local >= num_vid_bricks + num_sun_brks) {
        for (int i = 0; i < BLOCK_N; ++i) out_slots[i] = -1;
        brick_valid_count[b_id] = 0;
        brick_coords[b_id] = make_int4(-1, -1, -1, -1);
        return;
    }

    if (b_local < num_vid_bricks) {
        int64_t ih  = b_local % nh;
        int64_t rem = b_local / nh;
        int64_t iw  = rem % nw;
        int64_t it  = rem / nw;

        int64_t t0 = it * bt;
        int64_t h0 = ih * bh;
        int64_t w0 = iw * bw;

        int valid = 0;
        if (is_2d) {
            for (int qh = 0; qh < 2; ++qh) {
                for (int qw = 0; qw < 2; ++qw) {
                    for (int dh = 0; dh < 4; ++dh) {
                        for (int dw = 0; dw < 4; ++dw) {
                            int64_t h = h0 + qh * 4 + dh;
                            int64_t w = w0 + qw * 4 + dw;
                            if (h < grid_h && w < grid_w) {
                                int64_t s_loc = prefix_sink + h * grid_w + w;
                                if (s_loc < seg_len) {
                                    out_slots[valid++] = static_cast<int32_t>(seg_seq_start + s_loc);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (int dt = 0; dt < BRICK_T; ++dt) {
                for (int dh = 0; dh < BRICK_H; ++dh) {
                    for (int dw = 0; dw < BRICK_W; ++dw) {
                        int64_t t = t0 + dt;
                        int64_t h = h0 + dh;
                        int64_t w = w0 + dw;
                        if (t < grid_t && h < grid_h && w < grid_w) {
                            int64_t s_loc = prefix_sink + (t * grid_h + h) * grid_w + w;
                            if (s_loc < seg_len) {
                                out_slots[valid++] = static_cast<int32_t>(seg_seq_start + s_loc);
                            }
                        }
                    }
                }
            }
        }
        for (int rem_i = valid; rem_i < BLOCK_N; ++rem_i) {
            out_slots[rem_i] = -1;
        }
        brick_valid_count[b_id] = valid;
        const bool is_temp_anchor = !is_2d && (
            it == 0 || it == nt - 1 || (nt >= 12 && (it & 7) == 0)
        );
        int base_role = (valid == 0) ? -1 : (is_temp_anchor ? 1 : 0);
        brick_coords[b_id] = make_int4(
            static_cast<int>(it),
            static_cast<int>(ih),
            static_cast<int>(iw),
            pack_brick_role_seg(base_role, seg_id)
        );
    } else {
        int64_t sun_idx   = b_local - num_vid_bricks;
        int64_t sun_start = sun_idx * BLOCK_N;
        int valid = 0;
        for (int i = 0; i < BLOCK_N; ++i) {
            int64_t idx = sun_start + i;
            if (idx < total_sun) {
                int64_t s_loc = (idx < prefix_sink) ? idx : (vid_end + (idx - prefix_sink));
                if (s_loc < seg_len) {
                    out_slots[valid++] = static_cast<int32_t>(seg_seq_start + s_loc);
                }
            }
        }
        for (int rem_i = valid; rem_i < BLOCK_N; ++rem_i) {
            out_slots[rem_i] = -1;
        }
        brick_valid_count[b_id] = valid;
        int base_role = (valid > 0) ? 2 : -1;
        brick_coords[b_id] = make_int4(-1, -1, -1, pack_brick_role_seg(base_role, seg_id));
    }
}

__global__ void build_varlen_token_causal_kernel(
    int32_t* __restrict__ q_causal_blk,          // [total_tokens]
    int32_t* __restrict__ k_causal_blk,          // [total_tokens]
    const int32_t* __restrict__ cu_seqlens,      // [num_segs + 1]
    const int4* __restrict__ seg_grids,          // [num_segs]: (grid_t, grid_h, grid_w, num_sink_tokens)
    const int32_t* __restrict__ seg_cblk_frames, // [num_segs]: <= 0 unmasked, > 0 block-causal frames
    int32_t num_segs,
    int64_t total_tokens)
{
    int64_t tok = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= total_tokens) return;

    int32_t lo = 0;
    int32_t hi = max(0, num_segs - 1);
    while (lo < hi) {
        int32_t mid = (lo + hi + 1) >> 1;
        if (static_cast<int64_t>(__ldg(&cu_seqlens[mid])) <= tok) lo = mid;
        else                                                      hi = mid - 1;
    }
    const int32_t seg_id    = lo;
    const int32_t seg_start = __ldg(&cu_seqlens[seg_id]);
    const int32_t local_s   = static_cast<int32_t>(tok) - seg_start;
    const int4 gm           = __ldg(&seg_grids[seg_id]);
    const int32_t bf        = __ldg(&seg_cblk_frames[seg_id]);

    if (bf <= 0 || gm.x <= 1) {
        q_causal_blk[tok] = 0;
        k_causal_blk[tok] = 0;
        return;
    }
    const int32_t prefix  = (gm.w < 0) ? (-gm.w) : 0;
    const int32_t spatial = gm.y * gm.z;
    const int32_t vid_end = prefix + gm.x * spatial;
    const int32_t span    = bf * spatial;
    q_causal_blk[tok] = query_causal_block(local_s, prefix, vid_end, span);
    k_causal_blk[tok] = key_causal_block  (local_s, prefix, vid_end, span);
}

// ============================================================================
// 1C. CUDA-Graph-Safe Regional Brick Mask & Causal Min/Max Precomputation (< 2 us)
//     1 warp (32 threads) per (b_reg, brk_id); also populates RayMaskDesc on GPU!
// ============================================================================

__global__ void prepare_brick_mask_meta_kernel(
    RayMaskDesc* __restrict__ out_desc,
    uint32_t* __restrict__ brick_reg_masks,       // [b_reg_count, num_kv_bricks] (optional)
    int4* __restrict__ brick_cblk_mm,             // [num_kv_bricks] (optional)
    const int32_t* __restrict__ brick_to_seq,     // [num_kv_bricks * 64]
    const int32_t* __restrict__ brick_valid,      // [num_kv_bricks]
    const uint8_t* __restrict__ region_ids,       // [b_reg_count, seq_len] (optional)
    const uint32_t* __restrict__ allow_masks,     // [b_allow_count, 32] (optional)
    const int32_t* __restrict__ q_causal_blk,     // [seq_len] (optional)
    const int32_t* __restrict__ k_causal_blk,     // [seq_len] (optional)
    int64_t seq_len,
    int64_t num_kv_bricks,
    int64_t reg_b_stride,
    int64_t allow_b_stride,
    int64_t brk_reg_b_stride,
    int32_t uni_causal_span,
    int32_t uni_causal_prefix,
    int32_t uni_causal_vid_end)
{
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && out_desc != nullptr) {
        RayMaskDesc d;
        d.region_ids        = region_ids;
        d.allow_masks       = allow_masks;
        d.brick_reg_masks   = brick_reg_masks;
        d.q_causal_blk      = q_causal_blk;
        d.k_causal_blk      = k_causal_blk;
        d.brick_cblk_mm     = brick_cblk_mm;
        d.reg_b_stride      = reg_b_stride;
        d.allow_b_stride    = allow_b_stride;
        d.brk_reg_b_stride  = brk_reg_b_stride;
        d.uni_causal_span   = uni_causal_span;
        d.uni_causal_prefix = uni_causal_prefix;
        d.uni_causal_vid_end = uni_causal_vid_end;
        d.pad0              = 0;
        *out_desc = d;
    }

    const int warp_in_cta = threadIdx.x >> 5; // 0..7 (8 bricks per 256-thread CTA)
    const int lane        = threadIdx.x & 31;
    const int64_t brk_id  = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
    const int64_t b_reg   = static_cast<int64_t>(blockIdx.y);
    if (brk_id >= num_kv_bricks) return;

    const int vn = __ldg(&brick_valid[brk_id]);
    const int32_t* lut = brick_to_seq + brk_id * BLOCK_N;

    if (region_ids != nullptr && brick_reg_masks != nullptr) {
        const uint8_t* reg_row = region_ids + b_reg * reg_b_stride;
        uint32_t rmask = 0u;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = p * 32 + lane;
            if (idx < vn) {
                int32_t s = __ldg(&lut[idx]);
                if (s >= 0 && s < seq_len) {
                    uint32_t r = static_cast<uint32_t>(__ldg(&reg_row[s])) & 31u;
                    rmask |= (1u << r);
                }
            }
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            rmask |= __shfl_xor_sync(0xffffffffu, rmask, mask);
        }
        if (lane == 0) {
            brick_reg_masks[b_reg * brk_reg_b_stride + brk_id] = rmask;
        }
    }

    if (b_reg == 0 && brick_cblk_mm != nullptr) {
        int32_t q_min = 0x3fffffff;
        int32_t q_max = -2;
        int32_t k_min = 0x3fffffff;
        int32_t k_max = -2;
        const bool use_tok_cblk = (q_causal_blk != nullptr && k_causal_blk != nullptr);
        if (vn > 0 && (use_tok_cblk || uni_causal_span > 0)) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = p * 32 + lane;
                if (idx < vn) {
                    int32_t s = __ldg(&lut[idx]);
                    if (s >= 0 && s < seq_len) {
                        int32_t qc = use_tok_cblk
                            ? __ldg(&q_causal_blk[s])
                            : query_causal_block(s, uni_causal_prefix, uni_causal_vid_end, uni_causal_span);
                        int32_t kc = use_tok_cblk
                            ? __ldg(&k_causal_blk[s])
                            : key_causal_block  (s, uni_causal_prefix, uni_causal_vid_end, uni_causal_span);
                        q_min = min(q_min, qc);
                        q_max = max(q_max, qc);
                        k_min = min(k_min, kc);
                        k_max = max(k_max, kc);
                    }
                }
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                q_min = min(q_min, __shfl_xor_sync(0xffffffffu, q_min, mask));
                q_max = max(q_max, __shfl_xor_sync(0xffffffffu, q_max, mask));
                k_min = min(k_min, __shfl_xor_sync(0xffffffffu, k_min, mask));
                k_max = max(k_max, __shfl_xor_sync(0xffffffffu, k_max, mask));
            }
        }
        if (lane == 0) {
            brick_cblk_mm[brk_id] = make_int4(q_min, q_max, k_min, k_max);
        }
    }
}

// ============================================================================
// 2. Pass 1A: Single-Pass Per-Head Key Mean (mu_K) & Per-Channel V Scale
//    Templated for D = 64 (SD 3.5) and D = 128 (LTX-2.5 / FLUX / Qwen-Image / Wan)
// ============================================================================

template <typename data_t, int D = 128>
__global__ void compute_head_stats_nhd_kernel(
    const data_t* __restrict__ K_nhd,       // [B, S, H_kv_stride, D]
    const data_t* __restrict__ V_nhd,       // [B, S, H_kv_stride, D]
    const float* __restrict__ cos_sin_k,    // optional [B_r, S_r, H_kr, D]
    float* __restrict__ mu_K,               // [B, H_kv_stats_stride, D]
    float* __restrict__ v_scale,            // [B, H_kv_stats_stride, D]
    int64_t seq_len,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    bool smooth_k,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start)
{
    constexpr int VEC_LANES = subwarp_lanes<D>(); // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int S_WORKERS = 256 / VEC_LANES;    // 32 (D=64) | 16 (D=96,128) | 8 (D=256)

    const int64_t b_hkv = static_cast<int64_t>(blockIdx.x);
    const int64_t b_idx = b_hkv / h_kv_count;
    const int64_t h_kv  = b_hkv % h_kv_count;

    const int tid      = threadIdx.x;             // 0..255
    const int col_lane = tid & (VEC_LANES - 1);   // 0..VEC_LANES-1
    const int s_worker = tid / VEC_LANES;         // 0..S_WORKERS-1
    const bool has_d   = (D != 96) || (col_lane < 12);

    float k_sum[8];
    float v_max[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        k_sum[i] = 0.0f;
        v_max[i] = 1e-6f;
    }

    for (int64_t s_base = 0; s_base < seq_len; s_base += S_WORKERS) {
        int64_t s = s_base + s_worker;
        bool valid_s = (s < seq_len);
        int64_t base_off = valid_s ? (((b_idx * seq_len + s) * h_kv_stride + h_kv) * D) : 0;

        if (smooth_k) {
            float kf[8];
            if (valid_s && has_d) {
                const Pack8<data_t>* k_ptr = reinterpret_cast<const Pack8<data_t>*>(K_nhd + base_off);
                Pack8<data_t> kp = load_pack8_ldg(&k_ptr[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) kf[i] = to_f32<data_t>(kp.v[i]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) kf[i] = 0.0f;
            }

            if (rope_mode != ROPE_NONE && cos_sin_k != nullptr) {
                const float* cs_row = (valid_s && has_d)
                    ? resolve_rope_cs_row<D>(cos_sin_k, b_idx, static_cast<int32_t>(s), h_kv, seq_len,
                                             b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start)
                    : nullptr;
                apply_rope_lane_inplace<D>(kf, cs_row, col_lane, rope_mode);
            }

            if (valid_s && has_d) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) k_sum[i] += kf[i];
            }
        }

        if (valid_s && has_d) {
            const Pack8<data_t>* v_ptr = reinterpret_cast<const Pack8<data_t>*>(V_nhd + base_off);
            Pack8<data_t> vp = load_pack8_ldg(&v_ptr[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float av = fabsf(to_f32<data_t>(vp.v[i]));
                if (av > v_max[i]) v_max[i] = av;
            }
        }
    }

    __shared__ float smem_k[S_WORKERS][D];
    __shared__ float smem_v[S_WORKERS][D];

    if (has_d) {
        int d_base = col_lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_k[s_worker][d_base + i] = k_sum[i];
            smem_v[s_worker][d_base + i] = v_max[i];
        }
    }
    __syncthreads();

    if (tid < D) {
        float ks = 0.0f;
        float vm = 1e-6f;
        #pragma unroll
        for (int w = 0; w < S_WORKERS; ++w) {
            ks += smem_k[w][tid];
            vm = fmaxf(vm, smem_v[w][tid]);
        }
        float inv_s = (seq_len > 0) ? (1.0f / static_cast<float>(seq_len)) : 0.0f;
        int64_t stat_off = (b_idx * h_kv_stats_stride + h_kv) * D + tid;
        mu_K[stat_off]    = smooth_k ? (ks * inv_s) : 0.0f;
        v_scale[stat_off] = vm * (1.0f / fp8_v_max_scale_dev());
    }
}

template <typename data_t, int D = 128>
__global__ void compute_head_stats_2d_nhd_kernel(
    const data_t* __restrict__ K_nhd,           // [B, S, H_kv_stride, D]
    const data_t* __restrict__ V_nhd,           // [B, S, H_kv_stride, D]
    const float* __restrict__ cos_sin_k,        // optional [B_r, S_r, H_kr, D]
    unsigned long long* __restrict__ mu_i64,    // [B * H_kv_stats_stride, D] Q40.23 accum
    float* __restrict__ v_scale,                // [B, H_kv_stats_stride, D]
    int64_t seq_len,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    bool smooth_k,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start)
{
    constexpr int VEC_LANES = subwarp_lanes<D>(); // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int S_WORKERS = 256 / VEC_LANES;    // 32 (D=64) | 16 (D=96,128) | 8 (D=256)

    const int64_t b_hkv  = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx  = b_hkv / h_kv_count;
    const int64_t h_kv   = b_hkv % h_kv_count;
    const int64_t s_step = static_cast<int64_t>(gridDim.x) * S_WORKERS;

    const int tid      = threadIdx.x;
    const int col_lane = tid & (VEC_LANES - 1);
    const int s_worker = tid / VEC_LANES;
    const bool has_d   = (D != 96) || (col_lane < 12);

    float k_sum[8];
    float v_max[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        k_sum[i] = 0.0f;
        v_max[i] = 1e-6f;
    }

    // Lockstep warp-uniform loop bound so RoPE shuffles (`0xffffffffu`) never diverge on odd tail tokens!
    for (int64_t s_base = static_cast<int64_t>(blockIdx.x) * S_WORKERS; s_base < seq_len; s_base += s_step) {
        int64_t s = s_base + s_worker;
        bool valid_s = (s < seq_len);
        int64_t base_off = valid_s ? (((b_idx * seq_len + s) * h_kv_stride + h_kv) * D) : 0;

        if (smooth_k) {
            float kf[8];
            if (valid_s && has_d) {
                const Pack8<data_t>* k_ptr = reinterpret_cast<const Pack8<data_t>*>(K_nhd + base_off);
                Pack8<data_t> kp = load_pack8_ldg(&k_ptr[col_lane]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) kf[i] = to_f32<data_t>(kp.v[i]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) kf[i] = 0.0f;
            }

            if (rope_mode != ROPE_NONE && cos_sin_k != nullptr) {
                const float* cs_row = (valid_s && has_d)
                    ? resolve_rope_cs_row<D>(
                          cos_sin_k, b_idx, static_cast<int32_t>(s), h_kv, seq_len,
                          b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start
                      )
                    : nullptr;
                apply_rope_lane_inplace<D>(kf, cs_row, col_lane, rope_mode);
            }
            if (valid_s && has_d) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) k_sum[i] += kf[i];
            }
        }

        if (valid_s && has_d) {
            const Pack8<data_t>* v_ptr = reinterpret_cast<const Pack8<data_t>*>(V_nhd + base_off);
            Pack8<data_t> vp = load_pack8_ldg(&v_ptr[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float av = fabsf(to_f32<data_t>(vp.v[i]));
                if (av > v_max[i]) v_max[i] = av;
            }
        }
    }

    __shared__ float smem_k[S_WORKERS][D];
    __shared__ float smem_v[S_WORKERS][D];

    if (has_d) {
        int d_base = col_lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_k[s_worker][d_base + i] = k_sum[i];
            smem_v[s_worker][d_base + i] = v_max[i];
        }
    }
    __syncthreads();

    if (tid < D) {
        float ks = 0.0f;
        float vm = 1e-6f;
        #pragma unroll
        for (int w = 0; w < S_WORKERS; ++w) {
            ks += smem_k[w][tid];
            vm = fmaxf(vm, smem_v[w][tid]);
        }
        float inv_s = (seq_len > 0) ? (1.0f / static_cast<float>(seq_len)) : 0.0f;
        int64_t stat_off = (b_idx * h_kv_stats_stride + h_kv) * D + tid;
        if (smooth_k && mu_i64 != nullptr) {
            int64_t fx = llrintf(ks * inv_s * MU_K_FX_SCALE);
            atomicAdd(&mu_i64[stat_off], static_cast<unsigned long long>(fx));
        }
        atomic_max_nonneg_f32(&v_scale[stat_off], vm * (1.0f / fp8_v_max_scale_dev()));
    }
}

// ============================================================================
// 2B. Crest-Adaptive Per-KV-Head Outlier Detector (`quant_mode == RAY_QUANT_FP4_FP4`)
//     Samples strided Q, K, & V tokens (< 2.5 us across all heads) and negates
//     `v_scale[stat_off + 0]` when either:
//       (a) extreme QKNorm channel spikes (`qk_crest > 3.5x`), or
//       (b) extreme `<bos>`/sink V spikes (`global_v_max > 36x * typical_v_amax`)
//     are present, automatically promoting that head's QK^T to `WHT-INT8` while
//     keeping `NVFP4 PV` (`OMMA.SF.16864`) with zero host synchronization.
// ============================================================================

template <typename data_t, int D = 128>
__global__ void detect_qk_outlier_heads_kernel(
    const data_t* __restrict__ Q_nhd,
    const data_t* __restrict__ K_nhd,
    const data_t* __restrict__ V_nhd,
    const float* __restrict__ cos_sin_q,
    const float* __restrict__ cos_sin_k,
    const float* __restrict__ mu_K,
    float* __restrict__ v_scale,
    int64_t seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start)
{
    constexpr int VEC_LANES = subwarp_lanes<D>();
    constexpr int S_WORKERS = 256 / VEC_LANES;
    constexpr int MAX_SAMP  = 64;

    const int64_t b_hkv = static_cast<int64_t>(blockIdx.x);
    const int64_t b_idx = b_hkv / h_kv_count;
    const int64_t h_kv  = b_hkv % h_kv_count;
    const int64_t gqa   = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;
    const int64_t h_q0  = h_kv * gqa;

    const int tid      = threadIdx.x;
    const int col_lane = tid & (VEC_LANES - 1);
    const int s_worker = tid / VEC_LANES;
    const bool has_d   = (D != 96) || (col_lane < 12);

    float mu_reg[8];
    if (has_d && mu_K != nullptr) {
        int64_t st_base = (b_idx * h_kv_stats_stride + h_kv) * D + col_lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_reg[i] = __ldg(&mu_K[st_base + i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_reg[i] = 0.0f;
    }

    __shared__ float smem_qa[S_WORKERS][D];
    __shared__ float smem_ka[S_WORKERS][D];
    __shared__ float smem_va[MAX_SAMP];
    __shared__ float smem_e[D];
    __shared__ float smem_vs[D];

    if (tid < MAX_SAMP) smem_va[tid] = -1.0f;

    float q_abs[8] = {0.0f};
    float k_abs[8] = {0.0f};
    const int64_t eff_hq_s = (h_q_stride < 0) ? (-h_q_stride) : h_q_stride;
    const int64_t s_step   = max(int64_t(1), seq_len / MAX_SAMP);

    for (int samp_base = 0; samp_base < MAX_SAMP; samp_base += S_WORKERS) {
        int samp_idx = samp_base + s_worker;
        int64_t s = static_cast<int64_t>(samp_idx) * s_step;
        bool valid_s = (samp_idx < seq_len) && (s < seq_len);
        float qf[8] = {0.0f};
        float kf[8] = {0.0f};
        float v_rmax = 0.0f;
        if (valid_s && has_d) {
            int64_t q_off = ((b_idx * seq_len + s) * eff_hq_s + h_q0) * D;
            int64_t k_off = ((b_idx * seq_len + s) * h_kv_stride + h_kv) * D;
            Pack8<data_t> qp = load_pack8_ldg(reinterpret_cast<const Pack8<data_t>*>(Q_nhd + q_off) + col_lane);
            Pack8<data_t> kp = load_pack8_ldg(reinterpret_cast<const Pack8<data_t>*>(K_nhd + k_off) + col_lane);
            Pack8<data_t> vp = load_pack8_ldg(reinterpret_cast<const Pack8<data_t>*>(V_nhd + k_off) + col_lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i]  = to_f32<data_t>(qp.v[i]);
                kf[i]  = to_f32<data_t>(kp.v[i]);
                v_rmax = fmaxf(v_rmax, fabsf(to_f32<data_t>(vp.v[i])));
            }
        }
        #pragma unroll
        for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
            v_rmax = fmaxf(v_rmax, __shfl_xor_sync(0xffffffffu, v_rmax, mask));
        }
        if (valid_s && col_lane == 0 && samp_idx < MAX_SAMP) {
            smem_va[samp_idx] = v_rmax;
        }
        if (rope_mode != ROPE_NONE) {
            if (cos_sin_q != nullptr) {
                const float* csq_row = (valid_s && has_d)
                    ? resolve_rope_cs_row<D>(cos_sin_q, b_idx, static_cast<int32_t>(s), h_q0, seq_len,
                                             b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start)
                    : nullptr;
                apply_rope_lane_inplace<D>(qf, csq_row, col_lane, rope_mode);
            }
            if (cos_sin_k != nullptr) {
                const float* csk_row = (valid_s && has_d)
                    ? resolve_rope_cs_row<D>(cos_sin_k, b_idx, static_cast<int32_t>(s), h_kv, seq_len,
                                             b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start)
                    : nullptr;
                apply_rope_lane_inplace<D>(kf, csk_row, col_lane, rope_mode);
            }
        }
        if (valid_s && has_d) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_abs[i] += fabsf(qf[i]);
                k_abs[i] += fabsf(kf[i] - mu_reg[i]);
            }
        }
    }

    if (has_d) {
        int d_base = col_lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_qa[s_worker][d_base + i] = q_abs[i];
            smem_ka[s_worker][d_base + i] = k_abs[i];
        }
    }
    __syncthreads();

    const int64_t stat_off0 = (b_idx * h_kv_stats_stride + h_kv) * D;
    if (tid < D) {
        float qa = 0.0f, ka = 0.0f;
        #pragma unroll
        for (int w = 0; w < S_WORKERS; ++w) {
            qa += smem_qa[w][tid];
            ka += smem_ka[w][tid];
        }
        smem_e[tid]  = sqrtf(fmaxf(qa, 1e-12f) * fmaxf(ka, 1e-12f));
        smem_vs[tid] = fabsf(v_scale[stat_off0 + tid]) * fp8_v_max_scale_dev();
    }
    __syncthreads();

    if (tid == 0) {
        float mx = 0.0f, sum_e = 0.0f, global_vmax = 0.0f;
        for (int d = 0; d < D; ++d) {
            float e = smem_e[d];
            mx          = fmaxf(mx, e);
            sum_e      += e;
            global_vmax = fmaxf(global_vmax, smem_vs[d]);
        }
        bool qk_outlier = (seq_len >= 8) && (mx > 3.5f * (sum_e * (1.0f / static_cast<float>(D))));

        int n_va = 0;
        float sum_va = 0.0f, m1_va = 0.0f, m2_va = 0.0f;
        for (int i = 0; i < MAX_SAMP; ++i) {
            float v = smem_va[i];
            if (v >= 0.0f) {
                ++n_va;
                sum_va += v;
                if (v > m1_va) { m2_va = m1_va; m1_va = v; }
                else if (v > m2_va) { m2_va = v; }
            }
        }
        float typ_va = (n_va >= 4)
            ? fmaxf((sum_va - m1_va - m2_va) / static_cast<float>(n_va - 2), 1e-6f)
            : fmaxf(sum_va / static_cast<float>(max(1, n_va)), 1e-6f);
        bool v_sink_outlier = (n_va >= 4) && (global_vmax > 120.0f * typ_va);

        float vs0 = fabsf(v_scale[stat_off0]);
        v_scale[stat_off0] = (qk_outlier || v_sink_outlier) ? (-vs0) : vs0;
    }
}

// Shared `NVFP4` V-Brick (`BrickMean1` + Top-1 `<bos>`/sink outlier + `dV_fp4_T`) & `K_mp` helpers
template <int D, int ROW_WORKERS>
struct Nvfp4BrickVSmem {
    float tok_vmax[BLOCK_N];
    int   out_idx0;
    int   pad_i[3];
    union {
        struct {
            __align__(16) float  v_mean[ROW_WORKERS][D];
            __align__(16) __half v_final_mean[D];
            __align__(16) __half v_out0[D];
        } phase1;
        __align__(16) __half dv_perm[BLOCK_N][D + 8];
    };
};

template <int D, int KV_THREADS, int ROW_WORKERS, int TOTAL_ITERS>
__device__ __forceinline__ void finish_pack_v_brick_nvfp4(
    Nvfp4BrickVSmem<D, ROW_WORKERS>& nv,
    const float v_reg[TOTAL_ITERS][8],
    uint8_t* v_dst,
    int valid_n,
    int tid,
    int hw,
    int d_base,
    bool has_d)
{
    using VLayout = PackedVBrickLayout<D>;

    if (tid < 32) {
        int r0 = tid;
        int r1 = tid + 32;
        float v0 = (r0 < valid_n) ? nv.tok_vmax[r0] : 0.0f;
        float v1 = (r1 < valid_n) ? nv.tok_vmax[r1] : 0.0f;
        float sum_v = v0 + v1;
        float m0 = (r0 < valid_n) ? v0 : -1.0f;
        int   i0 = (r0 < valid_n) ? r0 : -1;
        if (r1 < valid_n && v1 > m0) { m0 = v1; i0 = r1; }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            sum_v += __shfl_xor_sync(0xffffffffu, sum_v, mask);
            float om = __shfl_xor_sync(0xffffffffu, m0, mask);
            int   oi = __shfl_xor_sync(0xffffffffu, i0, mask);
            if (om > m0 || (om == m0 && oi < i0 && oi >= 0)) { m0 = om; i0 = oi; }
        }
        if (tid == 0) {
            int rem_n = max(1, valid_n - 1);
            float base_mean = fmaxf((sum_v - fmaxf(m0, 0.0f)) / static_cast<float>(rem_n), 1e-6f);
            nv.out_idx0 = (valid_n > 2 && m0 > 2.2f * base_mean) ? i0 : -1;
        }
    }
    __syncthreads();

    const int out_r0 = nv.out_idx0;
    float v_sum[8] = {0.0f};
    if (has_d) {
        #pragma unroll
        for (int it = 0; it < TOTAL_ITERS; ++it) {
            int r = it * ROW_WORKERS + hw;
            if (r == out_r0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    nv.phase1.v_out0[d_base + i] = __float2half_rn(v_reg[it][i]);
                }
            } else if (r < valid_n) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v_sum[i] += v_reg[it][i];
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            nv.phase1.v_mean[hw][d_base + i] = v_sum[i];
        }
    }
    __syncthreads();

    int non_out_cnt = max(1, valid_n - (out_r0 >= 0 ? 1 : 0));
    if (tid < D) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < ROW_WORKERS; ++w) {
            s += nv.phase1.v_mean[w][tid];
        }
        __half mh = (valid_n > 0) ? __float2half_rn(s / static_cast<float>(non_out_cnt)) : __float2half_rn(0.0f);
        nv.phase1.v_final_mean[tid] = mh;
        if (out_r0 < 0) {
            nv.phase1.v_out0[tid] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    float mean_reg[8] = {0.0f};
    if (has_d) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mean_reg[i] = __half2float(nv.phase1.v_final_mean[d_base + i]);
        }
    }

    uint8_t* mean_dst = v_dst + VLayout::DV_BYTES + VLayout::SF_BYTES;
    for (int i16 = tid; i16 < VLayout::MEAN_BYTES / 16; i16 += KV_THREADS) {
        reinterpret_cast<uint4*>(mean_dst)[i16] = reinterpret_cast<const uint4*>(&nv.phase1.v_final_mean[0])[i16];
    }
    uint8_t* out_dst = mean_dst + VLayout::MEAN_BYTES;
    for (int i16 = tid; i16 < VLayout::OUT_BYTES / 16; i16 += KV_THREADS) {
        reinterpret_cast<uint4*>(out_dst)[i16] = reinterpret_cast<const uint4*>(&nv.phase1.v_out0[0])[i16];
    }
    if (tid == 0) {
        *reinterpret_cast<int4*>(out_dst + VLayout::OUT_BYTES) = make_int4(out_r0, -1, 0, 0);
    }
    __syncthreads();

    if (has_d) {
        #pragma unroll
        for (int it = 0; it < TOTAL_ITERS; ++it) {
            int r     = it * ROW_WORKERS + hw;
            int k_pv  = seq_row_to_pv_fp4_col(r);
            bool keep = (r < valid_n) && (r != out_r0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dv = keep ? (v_reg[it][i] - mean_reg[i]) : 0.0f;
                nv.dv_perm[k_pv][d_base + i] = __float2half_rn(dv);
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < D * 4; idx += KV_THREADS) {
        int d  = idx >> 2;
        int p  = idx & 3;
        int k0 = p * 16;
        float dv16[16];
        float amax16 = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            float v = __half2float(nv.dv_perm[k0 + t][d]);
            dv16[t] = v;
            amax16  = fmaxf(amax16, fabsf(v));
        }
        float inv_sf;
        uint8_t sf_u8 = cvt_pos_f32_to_ue4m3_fast((amax16 * 0.95f) * (1.0f / 6.0f), inv_sf);
        uint32_t pk_lo = pack_f32x8_to_e2m1x8(
            dv16[0] * inv_sf, dv16[1] * inv_sf, dv16[2] * inv_sf, dv16[3] * inv_sf,
            dv16[4] * inv_sf, dv16[5] * inv_sf, dv16[6] * inv_sf, dv16[7] * inv_sf
        );
        uint32_t pk_hi = pack_f32x8_to_e2m1x8(
            dv16[8]  * inv_sf, dv16[9]  * inv_sf, dv16[10] * inv_sf, dv16[11] * inv_sf,
            dv16[12] * inv_sf, dv16[13] * inv_sf, dv16[14] * inv_sf, dv16[15] * inv_sf
        );
        int c16_phys = swizzle_32B_col16(d, p >> 1);
        reinterpret_cast<uint2*>(v_dst + d * 32 + c16_phys * 16)[p & 1] = make_uint2(pk_lo, pk_hi);

        uint32_t s32   = static_cast<uint32_t>(sf_u8);
        uint32_t s_p1  = __shfl_xor_sync(0xffffffffu, s32, 1);
        uint32_t s01   = ((p & 1) == 0) ? (s32 | (s_p1 << 8)) : (s_p1 | (s32 << 8));
        uint32_t s_p2  = __shfl_xor_sync(0xffffffffu, s01, 2);
        uint32_t s0123 = ((p & 2) == 0) ? (s01 | (s_p2 << 16)) : (s_p2 | (s01 << 16));
        if (p == 0) {
            reinterpret_cast<uint32_t*>(v_dst + VLayout::DV_BYTES)[d] = s0123;
        }
    }
}

// Must be called by all `tid < D` threads (note: `D in {64, 96, 128, 256}` is always an exact multiple of 32!).
template <int D>
__device__ __forceinline__ float pack_mp_pole_k_lane(
    int8_t* pole_k_dst,
    float pk_val,
    float pmax_k,
    int tid,
    int quant_mode,
    bool head_fp4)
{
    if (quant_mode == RAY_QUANT_FP4_FP4 && head_fp4) {
        constexpr int KS_FP4    = (D + 63) / 64;
        constexpr int FP4_ROW_B = KS_FP4 * 32;
        float inv_norm  = NVFP4_QK_NORM_DIV * fast_rcpf_pos(pmax_k);
        float ks        = pk_val * inv_norm;
        float blk16_max = fabsf(ks);
        #pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            blk16_max = fmaxf(blk16_max, __shfl_xor_sync(0xffffffffu, blk16_max, mask));
        }
        float inv_sf16;
        uint8_t sf_u8 = cvt_pos_f32_to_ue4m3_fast((blk16_max * 0.92f) * (1.0f / 6.0f), inv_sf16);
        float my_s  = ks * inv_sf16;
        float odd_s = __shfl_xor_sync(0xffffffffu, my_s, 1);
        uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(pole_k_dst);
        if ((tid & 1) == 0) {
            dst_u8[tid >> 1] = pack_f32x2_to_e2m1x2_u8(my_s, odd_s);
        }
        if ((tid & 15) == 0) {
            dst_u8[FP4_ROW_B + (tid >> 4)] = sf_u8;
        }
        if constexpr (D == 96) {
            if (tid < 16) dst_u8[48 + tid] = 0u;
            if (tid < 2)  dst_u8[FP4_ROW_B + 6 + tid] = 0u;
        }
        return pmax_k * (1.0f / NVFP4_QK_NORM_DIV);
    } else if (quant_mode == RAY_QUANT_FP8_FP8 || quant_mode == RAY_QUANT_SM100_FP8) {
        float inv_ps_k = FP8_QK_MAX_SCALE / pmax_k;
        __nv_fp8_storage_t qk_f = __nv_cvt_float_to_fp8(pk_val * inv_ps_k, __NV_SATFINITE, __NV_E4M3);
        reinterpret_cast<uint8_t*>(pole_k_dst)[tid] = static_cast<uint8_t>(qk_f);
        return pmax_k * (1.0f / FP8_QK_MAX_SCALE);
    } else {
        float inv_ps_k = 127.0f / pmax_k;
        int32_t qv_k = __float2int_rn(fminf(fmaxf(pk_val * inv_ps_k, -127.0f), 127.0f));
        pole_k_dst[tid] = static_cast<int8_t>(qv_k);
        return pmax_k * (1.0f / 127.0f);
    }
}

// ============================================================================
// 3. Pass 1B-Q: Fused Super-Brick Q Gather + Optional RoPE + INT8 Quant + Q_bar
// ============================================================================

template <typename data_t, int D = 128>
__global__ void gather_quant_q_superbricks_nhd_kernel(
    const data_t* __restrict__ Q_nhd,           // [B, q_seq_len, H_q_stride, D]
    const float* __restrict__ cos_sin_q,        // optional [B_r, S_r, H_qr, D]
    const int32_t* __restrict__ brick_to_seq,   // [num_kv_bricks * 64]
    const float* __restrict__ mu_K,             // optional [B, H_kv_stats_stride, D] (for canonical uncentered LSE)
    int8_t* __restrict__ Q_int8,                // [B * H_q, m_sb_win_count, 128, D]
    float2* __restrict__ Q_scale,               // [B * H_q, m_sb_win_count, 4]
    __half* __restrict__ Q_bar,                 // [B * H_q, m_sb_win_count, D]
    float* __restrict__ lse_bhs,                // optional [B, H_q_stride, lse_seq_len]
    float sm_scale,
    int64_t seq_len,
    int64_t q_seq_offset,
    int64_t q_seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stats_stride,
    int64_t m_sb_start,
    int64_t m_sb_win_count,
    bool emit_centroids,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int quant_mode = RAY_QUANT_INT8_FP8,
    const float* __restrict__ v_scale = nullptr)
{
    constexpr int VEC_LANES      = subwarp_lanes<D>();        // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int ROWS_PER_ITER  = 32 / VEC_LANES;            // 4 (D=64) | 2 (D=96,128) | 1 (D=256)
    constexpr int ITERS          = WARP_M / ROWS_PER_ITER;    // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int TOTAL_SUBWARPS = CTA_THREADS / VEC_LANES;   // 16 (D=64) | 8 (D=96,128) | 4 (D=256)
    constexpr int KS_FP4         = (D + 63) / 64;
    constexpr int FP4_ROW_B      = KS_FP4 * 32;
    constexpr int SF_ROW_B       = KS_FP4 * 4;

    const int64_t m_local  = static_cast<int64_t>(blockIdx.x);
    const int64_t m_global = m_sb_start + m_local;
    const int64_t b_hq     = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx    = b_hq / h_q_count;
    const int64_t h_q      = b_hq % h_q_count;
    const int64_t gqa_q    = (h_kv_count > 0 && h_kv_count < h_q_count) ? (h_q_count / h_kv_count) : 1;
    const int64_t h_kv_q   = h_q / gqa_q;

    const int tid      = threadIdx.x;           // 0..127
    const int warp_id  = tid >> 5;              // 0..3
    const int lane     = tid & 31;              // 0..31
    const int sub_warp = lane / VEC_LANES;      // 0..ROWS_PER_ITER-1
    const int col_lane = lane & (VEC_LANES - 1);
    const bool has_d   = (D != 96) || (col_lane < 12);

    const bool qk_fp8   = (quant_mode == RAY_QUANT_FP8_FP8 || quant_mode == RAY_QUANT_SM100_FP8);
    const bool sm100_qk = (quant_mode == RAY_QUANT_SM100_INT8 || quant_mode == RAY_QUANT_SM100_FP8);
    const bool head_fp4 = (quant_mode == RAY_QUANT_FP4_FP4) &&
                          ((v_scale == nullptr) || (__ldg(&v_scale[(b_idx * h_kv_stats_stride + h_kv_q) * D]) >= 0.0f));

    const int32_t* sb_lut = (brick_to_seq != nullptr)
        ? (brick_to_seq + m_global * BLOCK_M + warp_id * WARP_M)
        : nullptr;

    int8_t* q_sb_base    = Q_int8 + (b_hq * m_sb_win_count + m_local) * (BLOCK_M * D);
    int8_t* q_out_base   = q_sb_base + (warp_id * WARP_M) * D;
    float*  q_scale_warp = reinterpret_cast<float*>(Q_scale) + (b_hq * m_sb_win_count + m_local) * BLOCK_M + warp_id * WARP_M;

    float* lse_head = (lse_bhs != nullptr)
        ? (lse_bhs + (b_idx * h_q_stride + h_q) * lse_seq_len)
        : nullptr;
    float mu_q_reg[8];
    if (has_d && lse_head != nullptr && mu_K != nullptr) {
        const float* mu_head = mu_K + (b_idx * h_kv_stats_stride + h_kv_q) * D + col_lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_q_reg[i] = __ldg(&mu_head[i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) mu_q_reg[i] = 0.0f;
    }

    float q_sum[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_sum[i] = 0.0f;

    int warp_valid = 0;
    const float max_q_code = qk_fp8 ? FP8_QK_MAX_SCALE : 127.0f;
    const float inv_max_q  = qk_fp8 ? (1.0f / FP8_QK_MAX_SCALE) : (1.0f / 127.0f);

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int r_in_warp = it * ROWS_PER_ITER + sub_warp; // 0..31
        int32_t orig_s = (sb_lut != nullptr)
            ? __ldg(&sb_lut[r_in_warp])
            : static_cast<int32_t>(m_global * BLOCK_M + warp_id * WARP_M + r_in_warp);
        int64_t rel_s = static_cast<int64_t>(orig_s) - q_seq_offset;
        bool valid_tok = (orig_s >= 0 && orig_s < seq_len && rel_s >= 0 && rel_s < q_seq_len);

        float q_cur[8];
        if (valid_tok && has_d) {
            int64_t q_off = ((b_idx * q_seq_len + rel_s) * h_q_stride + h_q) * D;
            const Pack8<data_t>* q_ptr = reinterpret_cast<const Pack8<data_t>*>(Q_nhd + q_off);
            Pack8<data_t> qp = load_pack8_streaming(&q_ptr[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_cur[i] = to_f32<data_t>(qp.v[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_cur[i] = 0.0f;
            }
        }

        if (rope_mode != ROPE_NONE && cos_sin_q != nullptr) {
            const float* cs_row = (valid_tok && has_d)
                ? resolve_rope_cs_row<D>(cos_sin_q, b_idx, orig_s, h_q, seq_len,
                                         b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start)
                : nullptr;
            apply_rope_lane_inplace<D>(q_cur, cs_row, col_lane, rope_mode);
        }

        if (lse_head != nullptr) {
            float q_dot_mu = 0.0f;
            if (mu_K != nullptr && valid_tok && has_d) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    q_dot_mu += q_cur[i] * mu_q_reg[i];
                }
            }
            #pragma unroll
            for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
                q_dot_mu += __shfl_xor_sync(0xffffffffu, q_dot_mu, mask);
            }
            if (col_lane == 0 && valid_tok && rel_s < lse_seq_len) {
                lse_head[rel_s] = q_dot_mu * sm_scale;
            }
        }

        // Orthonormal WHT_D spreads per-channel outliers across all D channels ((H q).(H k) == q.k)
        apply_wht_lane_inplace<D>(q_cur, col_lane);

        float tok_max = 1e-8f;
        if (valid_tok && has_d) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = q_cur[i];
                q_sum[i] += v;
                tok_max = fmaxf(tok_max, fabsf(v));
            }
        }
        #pragma unroll
        for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
            tok_max = fmaxf(tok_max, __shfl_xor_sync(0xffffffffu, tok_max, mask));
        }

        if (head_fp4) {
            int qr_sb = warp_id * WARP_M + r_in_warp;
            float inv_norm = NVFP4_QK_NORM_DIV * fast_rcpf_pos(tok_max);
            float loc_max  = 0.0f;
            float q_sc8[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float qs = q_cur[i] * inv_norm;
                q_sc8[i] = qs;
                loc_max  = fmaxf(loc_max, fabsf(qs));
            }
            float blk16_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, 1)) * 0.92f;
            float inv_sf16;
            uint8_t sf_u8 = cvt_pos_f32_to_ue4m3_fast(blk16_max * (1.0f / 6.0f), inv_sf16);
            uint32_t pk8 = pack_f32x8_to_e2m1x8(
                q_sc8[0] * inv_sf16, q_sc8[1] * inv_sf16, q_sc8[2] * inv_sf16, q_sc8[3] * inv_sf16,
                q_sc8[4] * inv_sf16, q_sc8[5] * inv_sf16, q_sc8[6] * inv_sf16, q_sc8[7] * inv_sf16
            );
            uint8_t* q_sb_u8 = reinterpret_cast<uint8_t*>(q_sb_base);
            uint8_t* q_sf_u8 = q_sb_u8 + BLOCK_M * FP4_ROW_B;
            int c16_phys = swizzle_fp4_row_col16<FP4_ROW_B>(qr_sb, col_lane >> 2);
            reinterpret_cast<uint32_t*>(q_sb_u8 + qr_sb * FP4_ROW_B + c16_phys * 16)[col_lane & 3] = pk8;
            if ((col_lane & 1) == 0) {
                q_sf_u8[qr_sb * SF_ROW_B + (col_lane >> 1)] = sf_u8;
            }
            if (col_lane == 0) {
                q_scale_warp[r_in_warp] = valid_tok ? ((tok_max * (1.0f / NVFP4_QK_NORM_DIV)) * sm_scale * LOG2E_F32) : 0.0f;
            }
        } else {
            if (has_d) {
                float inv_q_scale = max_q_code / tok_max;
                uint32_t p_lo = qk_fp8
                    ? pack_f32x4_to_e4m3x4(q_cur[0] * inv_q_scale, q_cur[1] * inv_q_scale, q_cur[2] * inv_q_scale, q_cur[3] * inv_q_scale)
                    : pack_f32x4_to_s8x4  (q_cur[0] * inv_q_scale, q_cur[1] * inv_q_scale, q_cur[2] * inv_q_scale, q_cur[3] * inv_q_scale);
                uint32_t p_hi = qk_fp8
                    ? pack_f32x4_to_e4m3x4(q_cur[4] * inv_q_scale, q_cur[5] * inv_q_scale, q_cur[6] * inv_q_scale, q_cur[7] * inv_q_scale)
                    : pack_f32x4_to_s8x4  (q_cur[4] * inv_q_scale, q_cur[5] * inv_q_scale, q_cur[6] * inv_q_scale, q_cur[7] * inv_q_scale);
                int qr_sb = warp_id * WARP_M + r_in_warp;
                if (sm100_qk) {
                    store_sm100_qk_vec8<D>(q_sb_base, BLOCK_M, qr_sb, col_lane, make_uint2(p_lo, p_hi));
                } else {
                    int qc_phys8 = (swizzle_k_col16<D>(qr_sb, col_lane >> 1) << 1) | (col_lane & 1);
                    reinterpret_cast<uint2*>(q_out_base + r_in_warp * D)[qc_phys8] = make_uint2(p_lo, p_hi);
                }
            }
            if (col_lane == 0) {
                q_scale_warp[r_in_warp] = valid_tok ? ((tok_max * inv_max_q) * sm_scale * LOG2E_F32) : 0.0f;
            }
        }
        warp_valid += __popc(__ballot_sync(0xffffffffu, valid_tok && (col_lane == 0)));
    }

    if (!emit_centroids) return;

    __shared__ float smem_qsum[TOTAL_SUBWARPS][D];
    __shared__ int smem_wvalid[NUM_WARPS];

    int sw_global = tid / VEC_LANES;
    if (has_d) {
        int d_base = col_lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_qsum[sw_global][d_base + i] = q_sum[i];
        }
    }
    if (lane == 0) {
        smem_wvalid[warp_id] = warp_valid;
    }
    __syncthreads();

    const int tot_v = smem_wvalid[0] + smem_wvalid[1] + smem_wvalid[2] + smem_wvalid[3];
    const float scale_bar = (tot_v > 0) ? (sqrtf(sm_scale) / static_cast<float>(tot_v)) : 0.0f;
    #pragma unroll
    for (int d_idx = tid; d_idx < D; d_idx += CTA_THREADS) {
        float sum_d = 0.0f;
        #pragma unroll
        for (int h = 0; h < TOTAL_SUBWARPS; ++h) {
            sum_d += smem_qsum[h][d_idx];
        }
        Q_bar[(b_hq * m_sb_win_count + m_local) * D + d_idx] = __float2half_rn(sum_d * scale_bar);
    }
}

// ============================================================================
// 4. Pass 1B-KV: Fused Brick KV Gather + Optional RoPE + smooth_k +
//                INT8/FP8 K + Permuted FP8 V_T + Coarse K_bar + 4-Quadrant Multipoles!
//    Launch with KV_THREADS = 128 (D=64) or 256 (D=96, 128, 256)!
// ============================================================================

template <typename data_t, int D = 128>
__global__ void gather_quant_kv_bricks_nhd_kernel(
    const data_t* __restrict__ K_nhd,           // [B, S, H_kv_stride, D]
    const data_t* __restrict__ V_nhd,           // [B, S, H_kv_stride, D]
    const float* __restrict__ cos_sin_k,        // optional [B_r, S_r, H_kr, D]
    const int32_t* __restrict__ brick_to_seq,   // [num_kv_bricks * 64]
    const int32_t* __restrict__ brick_valid,    // [num_kv_bricks]
    const float* __restrict__ mu_K,             // [B, H_kv_stats_stride, D]
    const float* __restrict__ v_scale,          // [B, H_kv_stats_stride, D]
    int8_t* __restrict__ K_int8,                // [B * H_kv, num_kv_bricks, 64, D]
    float* __restrict__ K_scale,                // [B * H_kv, num_kv_bricks, 64]
    uint8_t* __restrict__ V_fp8_T,              // [B * H_kv, num_kv_bricks, D, 64] (FP8 E4M3, pi-permuted)
    __half* __restrict__ K_bar,                 // [B * H_kv, num_kv_bricks, D]
    int8_t* __restrict__ K_mp_int8,             // [B * H_kv, mp_stride_bricks * 4, D]
    uint8_t* __restrict__ V_mp_fp8,             // [B * H_kv, mp_stride_bricks * 4, D]
    float4* __restrict__ mp_meta,               // [B * H_kv, mp_stride_bricks * 4]
    float sm_scale,
    int64_t seq_len,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_kv_bricks,
    int64_t mp_stride_bricks,
    bool emit_centroids,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start,
    int quant_mode = RAY_QUANT_INT8_FP8)
{
    constexpr int KV_THREADS  = (D == 64) ? 128 : 256;    // 128 (D=64) | 256 (D=96, 128, 256)
    constexpr int VEC_LANES   = subwarp_lanes<D>();       // 8 (D=64) | 16 (D=96,128) | 32 (D=256)
    constexpr int ROW_WORKERS = KV_THREADS / VEC_LANES;   // 16 (D=64,96,128) | 8 (D=256)
    constexpr int SUB_PASSES  = 16 / ROW_WORKERS;         // 1 (D=64,96,128)  | 2 (D=256)
    constexpr int TOTAL_ITERS = BLOCK_N / ROW_WORKERS;    // 4 (D=64,96,128)  | 8 (D=256)
    constexpr int N_MP_WARPS  = D / 32;                   // 2 (D=64) | 3 (D=96) | 4 (D=128) | 8 (D=256)
    constexpr int KS_FP4      = (D + 63) / 64;
    constexpr int FP4_ROW_B   = KS_FP4 * 32;
    constexpr int SF_ROW_B    = KS_FP4 * 4;
    using VLayout             = PackedVBrickLayout<D>;

    const int64_t n_brk = static_cast<int64_t>(blockIdx.x);
    const int64_t b_hkv = static_cast<int64_t>(blockIdx.y);
    const int64_t b_idx = b_hkv / h_kv_count;
    const int64_t h_kv  = b_hkv % h_kv_count;

    const int tid      = threadIdx.x;             // 0..KV_THREADS-1
    const int hw       = tid / VEC_LANES;         // 0..ROW_WORKERS-1
    const int col_lane = tid & (VEC_LANES - 1);   // 0..VEC_LANES-1
    const bool has_d   = (D != 96) || (col_lane < 12);

    const int64_t stat_head_off = (b_idx * h_kv_stats_stride + h_kv) * D;
    const bool qk_fp8   = (quant_mode == RAY_QUANT_FP8_FP8 || quant_mode == RAY_QUANT_SM100_FP8);
    const bool pv_fp4   = (quant_mode == RAY_QUANT_INT8_FP4 || quant_mode == RAY_QUANT_FP4_FP4);
    const bool pv_b16   = (quant_mode == RAY_QUANT_INT8_B16);
    const bool sm100_qk = (quant_mode == RAY_QUANT_SM100_INT8 || quant_mode == RAY_QUANT_SM100_FP8);
    const bool head_fp4 = (quant_mode == RAY_QUANT_FP4_FP4) && (__ldg(&v_scale[stat_head_off]) >= 0.0f);

    const int d_base = col_lane * 8;
    const int64_t stat_base = stat_head_off + d_base;
    float mu_reg[8];
    float inv_vs_reg[8];
    if (has_d) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mu_reg[i] = __ldg(&mu_K[stat_base + i]);
            float raw_vs = __ldg(&v_scale[stat_base + i]);
            float vs = (quant_mode == RAY_QUANT_FP4_FP4) ? fabsf(raw_vs) : raw_vs;
            inv_vs_reg[i] = 1.0f / fmaxf(vs, 1e-8f);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mu_reg[i] = 0.0f;
            inv_vs_reg[i] = 1.0f;
        }
    }

    const int32_t* brk_lut = (brick_to_seq != nullptr) ? (brick_to_seq + n_brk * BLOCK_N) : nullptr;
    const int valid_n = (brick_valid != nullptr)
        ? __ldg(&brick_valid[n_brk])
        : static_cast<int>(max(int64_t(0), min(int64_t(BLOCK_N), seq_len - n_brk * BLOCK_N)));

    float k_reg[TOTAL_ITERS][8];
    float v_reg[TOTAL_ITERS][8];

    union BrickKVSmem {
        __align__(16) uint8_t  vt[D][80];
        __align__(16) uint16_t vt_b16[D][72];
        Nvfp4BrickVSmem<D, ROW_WORKERS> nvfp4;
        struct {
            float k_sub[16][D];
            float v_sub[16][D];
            float pmax_k[4][N_MP_WARPS];
        } mp;
    };
    __shared__ BrickKVSmem u_smem;

    int8_t* k_out_base  = K_int8 + (b_hkv * num_kv_bricks + n_brk) * (BLOCK_N * D);
    float*  k_scale_out = K_scale + (b_hkv * num_kv_bricks + n_brk) * BLOCK_N;
    const float max_k_code = qk_fp8 ? FP8_QK_MAX_SCALE : 127.0f;
    const float inv_max_k  = qk_fp8 ? (1.0f / FP8_QK_MAX_SCALE) : (1.0f / 127.0f);

    #pragma unroll
    for (int it = 0; it < TOTAL_ITERS; ++it) {
        int r = it * ROW_WORKERS + hw; // 0..63
        int32_t orig_s = (brk_lut != nullptr)
            ? __ldg(&brk_lut[r])
            : static_cast<int32_t>(n_brk * BLOCK_N + r);
        bool valid_tok = (orig_s >= 0 && orig_s < seq_len);

        float row_vmax = 0.0f;
        float row_vsum = 0.0f;
        uint16_t vp_b16[8] = {0u};
        if (valid_tok && has_d) {
            int64_t kv_off = ((b_idx * seq_len + orig_s) * h_kv_stride + h_kv) * D;
            const Pack8<data_t>* k_ptr = reinterpret_cast<const Pack8<data_t>*>(K_nhd + kv_off);
            const Pack8<data_t>* v_ptr = reinterpret_cast<const Pack8<data_t>*>(V_nhd + kv_off);
            Pack8<data_t> kp = load_pack8_ldg(&k_ptr[col_lane]);
            Pack8<data_t> vp = load_pack8_ldg(&v_ptr[col_lane]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_reg[it][i] = to_f32<data_t>(kp.v[i]);
                float vn     = to_f32<data_t>(vp.v[i]) * inv_vs_reg[i];
                v_reg[it][i] = vn;
                if (pv_b16) {
                    vp_b16[i] = *reinterpret_cast<const uint16_t*>(&vp.v[i]);
                } else if (pv_fp4) {
                    float av = fabsf(vn);
                    row_vmax = fmaxf(row_vmax, av);
                    row_vsum += av;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_reg[it][i] = 0.0f;
                v_reg[it][i] = 0.0f;
            }
        }

        if (pv_fp4) {
            #pragma unroll
            for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
                row_vmax = fmaxf(row_vmax, __shfl_xor_sync(0xffffffffu, row_vmax, mask));
                row_vsum += __shfl_xor_sync(0xffffffffu, row_vsum, mask);
            }
            if (col_lane == 0) {
                u_smem.nvfp4.tok_vmax[r] = fmaxf(row_vsum * (1.0f / static_cast<float>(D)), 0.30f * row_vmax);
            }
        }

        if (rope_mode != ROPE_NONE && cos_sin_k != nullptr) {
            const float* cs_row = (valid_tok && has_d)
                ? resolve_rope_cs_row<D>(cos_sin_k, b_idx, orig_s, h_kv, seq_len,
                                         b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start)
                : nullptr;
            apply_rope_lane_inplace<D>(k_reg[it], cs_row, col_lane, rope_mode);
        }

        if (valid_tok && has_d) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_reg[it][i] -= mu_reg[i];
            }
        }

        // Orthonormal WHT_D spreads extreme channel outliers uniformly across D!
        apply_wht_lane_inplace<D>(k_reg[it], col_lane);

        float tok_k_max = 1e-8f;
        if (valid_tok && has_d) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tok_k_max = fmaxf(tok_k_max, fabsf(k_reg[it][i]));
            }
        }
        #pragma unroll
        for (int mask = VEC_LANES / 2; mask >= 1; mask >>= 1) {
            tok_k_max = fmaxf(tok_k_max, __shfl_xor_sync(0xffffffffu, tok_k_max, mask));
        }

        if (head_fp4) {
            float inv_norm = NVFP4_QK_NORM_DIV * fast_rcpf_pos(tok_k_max);
            float loc_max  = 0.0f;
            float k_sc8[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float ks = k_reg[it][i] * inv_norm;
                k_sc8[i] = ks;
                loc_max  = fmaxf(loc_max, fabsf(ks));
            }
            float blk16_max = fmaxf(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, 1)) * 0.92f;
            float inv_sf16;
            uint8_t sf_u8 = cvt_pos_f32_to_ue4m3_fast(blk16_max * (1.0f / 6.0f), inv_sf16);
            uint32_t pk8 = pack_f32x8_to_e2m1x8(
                k_sc8[0] * inv_sf16, k_sc8[1] * inv_sf16, k_sc8[2] * inv_sf16, k_sc8[3] * inv_sf16,
                k_sc8[4] * inv_sf16, k_sc8[5] * inv_sf16, k_sc8[6] * inv_sf16, k_sc8[7] * inv_sf16
            );
            uint8_t* k_brk_u8 = reinterpret_cast<uint8_t*>(k_out_base);
            uint8_t* k_sf_u8  = k_brk_u8 + BLOCK_N * FP4_ROW_B;
            int c16_phys = swizzle_fp4_row_col16<FP4_ROW_B>(r, col_lane >> 2);
            reinterpret_cast<uint32_t*>(k_brk_u8 + r * FP4_ROW_B + c16_phys * 16)[col_lane & 3] = pk8;
            if ((col_lane & 1) == 0) {
                k_sf_u8[r * SF_ROW_B + (col_lane >> 1)] = sf_u8;
            }
            if (col_lane == 0) {
                k_scale_out[r] = valid_tok ? (tok_k_max * (1.0f / NVFP4_QK_NORM_DIV)) : 0.0f;
            }
        } else {
            if (has_d) {
                float inv_k_tok = max_k_code / tok_k_max;
                uint32_t pk_lo = qk_fp8
                    ? pack_f32x4_to_e4m3x4(k_reg[it][0] * inv_k_tok, k_reg[it][1] * inv_k_tok, k_reg[it][2] * inv_k_tok, k_reg[it][3] * inv_k_tok)
                    : pack_f32x4_to_s8x4  (k_reg[it][0] * inv_k_tok, k_reg[it][1] * inv_k_tok, k_reg[it][2] * inv_k_tok, k_reg[it][3] * inv_k_tok);
                uint32_t pk_hi = qk_fp8
                    ? pack_f32x4_to_e4m3x4(k_reg[it][4] * inv_k_tok, k_reg[it][5] * inv_k_tok, k_reg[it][6] * inv_k_tok, k_reg[it][7] * inv_k_tok)
                    : pack_f32x4_to_s8x4  (k_reg[it][4] * inv_k_tok, k_reg[it][5] * inv_k_tok, k_reg[it][6] * inv_k_tok, k_reg[it][7] * inv_k_tok);
                if (sm100_qk) {
                    store_sm100_qk_vec8<D>(k_out_base, BLOCK_N, r, col_lane, make_uint2(pk_lo, pk_hi));
                } else {
                    int kc_phys8 = (swizzle_k_col16<D>(r, col_lane >> 1) << 1) | (col_lane & 1);
                    reinterpret_cast<uint2*>(k_out_base + r * D)[kc_phys8] = make_uint2(pk_lo, pk_hi);
                }

                if (pv_b16) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        u_smem.vt_b16[d_base + i][r] = vp_b16[i];
                    }
                } else if (!pv_fp4) {
                    int k_pv = sm100_qk ? r : seq_row_to_pv_col(r);
                    uint32_t pv_lo = pack_f32x4_to_e4m3x4(
                        v_reg[it][0], v_reg[it][1], v_reg[it][2], v_reg[it][3]
                    );
                    uint32_t pv_hi = pack_f32x4_to_e4m3x4(
                        v_reg[it][4], v_reg[it][5], v_reg[it][6], v_reg[it][7]
                    );
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        u_smem.vt[d_base + i][k_pv]     = static_cast<uint8_t>((pv_lo >> (i * 8)) & 0xFFu);
                        u_smem.vt[d_base + 4 + i][k_pv] = static_cast<uint8_t>((pv_hi >> (i * 8)) & 0xFFu);
                    }
                }
            }
            if (col_lane == 0) {
                k_scale_out[r] = valid_tok ? (tok_k_max * inv_max_k) : 0.0f;
            }
        }
    }
    __syncthreads();

    if (pv_fp4) {
        uint8_t* v_dst = V_fp8_T + (b_hkv * num_kv_bricks + n_brk) * VLayout::TOTAL_BYTES;
        finish_pack_v_brick_nvfp4<D, KV_THREADS, ROW_WORKERS, TOTAL_ITERS>(
            u_smem.nvfp4, v_reg, v_dst, valid_n, tid, hw, d_base, has_d
        );
    } else if (pv_b16) {
        uint16_t* vt_out_b16 = reinterpret_cast<uint16_t*>(V_fp8_T) + (b_hkv * num_kv_bricks + n_brk) * (D * BLOCK_N);
        for (int idx8 = tid; idx8 < 8 * D; idx8 += KV_THREADS) {
            int d_row  = idx8 >> 3;
            int vc_log = idx8 & 7;
            uint4 vec16 = *reinterpret_cast<const uint4*>(&u_smem.vt_b16[d_row][vc_log * 8]);
            reinterpret_cast<uint4*>(vt_out_b16 + d_row * BLOCK_N)[swizzle_128B_col16(d_row, vc_log)] = vec16;
        }
    } else {
        uint8_t* vt_out_base = V_fp8_T + (b_hkv * num_kv_bricks + n_brk) * (D * BLOCK_N);
        for (int idx16 = tid; idx16 < 4 * D; idx16 += KV_THREADS) {
            int d_row  = idx16 >> 2;
            int vc_log = idx16 & 3;
            uint4 vec16 = *reinterpret_cast<const uint4*>(&u_smem.vt[d_row][vc_log * 16]);
            reinterpret_cast<uint4*>(vt_out_base + d_row * BLOCK_N)[swizzle_64B_col16(d_row, vc_log)] = vec16;
        }
    }

    if (!emit_centroids) return;

    float pk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float pw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float k_tot = 0.0f;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        __syncthreads();
        if (has_d) {
            #pragma unroll
            for (int sp = 0; sp < SUB_PASSES; ++sp) {
                int r_sub = sp * ROW_WORKERS + hw;
                int it_idx = p * SUB_PASSES + sp;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u_smem.mp.k_sub[r_sub][d_base + i] = k_reg[it_idx][i];
                    u_smem.mp.v_sub[r_sub][d_base + i] = v_reg[it_idx][i];
                }
            }
        }
        __syncthreads();

        int sub_n = min(16, max(0, valid_n - p * 16));
        if (tid < D && sub_n > 0) {
            float ks = 0.0f;
            float vs = 0.0f;
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                ks += u_smem.mp.k_sub[h][tid];
                vs += u_smem.mp.v_sub[h][tid];
            }
            k_tot += ks;
            float inv_sub = 1.0f / static_cast<float>(sub_n);
            pk[p] = ks * inv_sub;
            pv[p] = vs * inv_sub;
            pw[p] = static_cast<float>(sub_n);
        }
    }

    if (tid < D) {
        float inv_tot = (valid_n > 0) ? (1.0f / static_cast<float>(valid_n)) : 0.0f;
        K_bar[(b_hkv * num_kv_bricks + n_brk) * D + tid] =
            __float2half_rn(k_tot * inv_tot * sqrtf(sm_scale));

        const int w_mp = tid >> 5;
        const int l32  = tid & 31;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float amax_k = fabsf(pk[p]);
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, mask));
            }
            if (l32 == 0) {
                u_smem.mp.pmax_k[p][w_mp] = amax_k;
            }
        }
    }
    __syncthreads();

    if (tid < D) {
        const int64_t pole_base = (b_hkv * mp_stride_bricks + n_brk) * 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float pmax_k = 1e-8f;
            #pragma unroll
            for (int w = 0; w < N_MP_WARPS; ++w) {
                pmax_k = fmaxf(pmax_k, u_smem.mp.pmax_k[p][w]);
            }
            float raw_k_sc = pack_mp_pole_k_lane<D>(
                K_mp_int8 + (pole_base + p) * D, pk[p], pmax_k, tid, quant_mode, head_fp4
            );

            if (pv_b16) {
                reinterpret_cast<__half*>(V_mp_fp8)[(pole_base + p) * D + tid] = __float2half_rn(pv[p]);
            } else {
                __nv_fp8_storage_t qv_v = __nv_cvt_float_to_fp8(pv[p], __NV_SATFINITE, __NV_E4M3);
                V_mp_fp8[(pole_base + p) * D + tid] = static_cast<uint8_t>(qv_v);
            }

            if (tid == 0) {
                float k_p_scale = (pw[p] > 0.0f) ? raw_k_sc : 0.0f;
                float p_l2w     = (pw[p] > 0.0f) ? log2f(pw[p]) : -1e30f;
                mp_meta[pole_base + p] = make_float4(k_p_scale, p_l2w, 1.0f, 0.0f);
            }
        }
    }
}

} // namespace ray_attn
