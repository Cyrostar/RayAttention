#pragma once

// ============================================================================
// Persistent GPU Workspace Arena, CUDA-Graph Pool Scope, & Runtime Mask Setup
//
// How workspace management works in `ray_attn`:
//   1. Eager Execution (`g_eager_ws`):
//      Reuses persistent GPU scratch buffers across denoising/training steps so
//      forward and backward calls incur zero `cudaMalloc` / caching-allocator
//      churn after warmup.
//   2. CUDA Graph Capture (`ActiveWorkspaceScope::cap_ws`):
//      When `cudaStreamIsCapturing(stream)` is true, `ActiveWorkspaceScope`
//      redirects `active_ws()` to a stack-scoped `cap_ws` whose allocations live
//      inside PyTorch's private CUDA-Graph memory pool. Calling `release_workspace()`
//      on `g_eager_ws` therefore never invalidates captured graph pointers.
//   3. Zero-ABI-Inflation Runtime Mask Descriptor (`prepare_runtime_mask_args`):
//      When regional (`region_ids`) or per-token causal (`token_causal_qk`)
//      masks are active, populates `g_ws.mask_desc_buf` (`RayMaskDesc`) in-place
//      on the current CUDA stream and packs its 64-bit device address into the
//      existing `(causal_prefix, causal_vid_end)` `int32_t` scalar arguments
//      alongside a negative `causal_span` sentinel (`-1..-4`).
// ============================================================================

#include <ATen/ATen.h>
#include <torch/types.h>
#include <torch/library.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "../ray_attn_kernels.h"

namespace ray_attn {
namespace host {

inline int get_dtype_code_3way(c10::ScalarType st) {
    if (st == torch::kFloat16)  return 0;
    if (st == torch::kBFloat16) return 1;
    if (st == torch::kFloat32)  return 2;
    TORCH_CHECK(false, "Expected FP16, BF16, or FP32 tensor");
    return -1;
}

inline bool is_supported_fwd_head_dim(int64_t d) {
    return d == 64 || d == 96 || d == 128 || d == 256;
}

inline int64_t max_full_row_rmsnorm_heads(int64_t d) {
    if (d == 64)  return 128;
    if (d == 256) return 32;
    return 64;
}

// Returns a 4D `[B, S, H, D]` view without copying whenever the input tensor's
// base pointer and `(B, S)` strides satisfy 16-byte (`uint4` / `Pack8`) alignment
// (e.g., strided QKV slices from fused `Linear(D_model, 3 * H * D)` projections).
inline torch::Tensor prepare_nhd_view(torch::Tensor t, int64_t head_dim) {
    const size_t eb = t.element_size();
    const bool ptr_aligned = (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) == 0;
    if (t.dim() == 4) {
        if (ptr_aligned && t.stride(2) == head_dim && t.stride(3) == 1 &&
            ((t.stride(0) * eb) % 16 == 0) && ((t.stride(1) * eb) % 16 == 0)) {
            return t;
        }
        return t.contiguous();
    }
    TORCH_CHECK(t.dim() == 3 && t.size(2) % head_dim == 0, "Expected 3D [B, S, H*D] or 4D [B, S, H, D] tensor");
    int64_t h = t.size(2) / head_dim;
    if (ptr_aligned && t.stride(2) == 1 &&
        ((t.stride(0) * eb) % 16 == 0) && ((t.stride(1) * eb) % 16 == 0)) {
        return t.as_strided({t.size(0), t.size(1), h, head_dim}, {t.stride(0), t.stride(1), head_dim, 1});
    }
    return t.contiguous().view({t.size(0), t.size(1), h, head_dim});
}

struct RayAttnWorkspace {
    // --- Forward head-stat & quantized brick buffers ---
    // Note: `mu_K` reserves `3 * stats_hkv * D` floats: the first `[stats_hkv * D]`
    // holds finalized `FP32` `mu_K`, and the trailing `2 * stats_hkv * D` (`8 B/elem`)
    // serves as the `Q40.23` `int64` deterministic reduction scratchpad.
    torch::Tensor mu_K;
    torch::Tensor v_scale;
    torch::Tensor Q_int8;
    torch::Tensor Q_scale;
    torch::Tensor K_int8;
    torch::Tensor K_scale;
    torch::Tensor V_fp8_T;
    torch::Tensor pool_brick_valid;

    // --- Sparse centroid router & 2-Tier Barnes-Hut multipole buffers ---
    torch::Tensor Q_bar;
    torch::Tensor K_bar;
    torch::Tensor K_mp_int8;
    torch::Tensor V_mp_fp8;
    torch::Tensor mp_meta;
    torch::Tensor S_coarse;
    torch::Tensor head_importance;
    torch::Tensor active_indices;
    torch::Tensor skipped_indices;
    torch::Tensor brick_counts;

    // --- Fused QKNorm + RoPE joint packing buffers & cached Softmax LSE ---
    torch::Tensor joint_Q;
    torch::Tensor joint_K;
    torch::Tensor joint_V;
    torch::Tensor last_lse;

    // --- Backward workspace buffers (allocated lazily only during `.backward()`) ---
    torch::Tensor bwd_Q_sb;
    torch::Tensor bwd_dO_sb;
    torch::Tensor bwd_lse_sb;
    torch::Tensor bwd_delta_sb;
    torch::Tensor bwd_K_brk;
    torch::Tensor bwd_V_brk;
    torch::Tensor bwd_K_mp_t;
    torch::Tensor bwd_V_mp_t;
    torch::Tensor bwd_mp_log2w;
    torch::Tensor bwd_csr_counts;
    torch::Tensor bwd_csr_offsets;
    torch::Tensor bwd_csr_cursors;
    torch::Tensor bwd_csr_edges;
    torch::Tensor bwd_q_fp8_sc;
    torch::Tensor bwd_kv_fp8_sc;

    // --- Regional & per-token causal mask descriptor buffers ---
    // `held_*` keep transient contiguous/cast mask tensors alive until the stream
    // finishes consuming the raw pointers stored inside `mask_desc_buf`.
    torch::Tensor mask_desc_buf;
    torch::Tensor brick_reg_masks;
    torch::Tensor brick_cblk_mm;
    torch::Tensor held_region_ids;
    torch::Tensor held_allow_bits;
    torch::Tensor held_tok_cblk;

    // --- Backward workspace cache tag (`bwd_dq` -> `bwd_dkv` gather/route reuse) ---
    bool bwd_ws_ready = false;
    bool bwd_ws_fp8 = false;
    bool bwd_ws_smooth_k = false;
    int64_t bwd_ws_batch = 0;
    int64_t bwd_ws_seq_len = 0;
    int64_t bwd_ws_lse_len = 0;
    int64_t bwd_ws_hq = 0;
    int64_t bwd_ws_hkv = 0;
    int64_t bwd_ws_d = 0;
    int64_t bwd_ws_num_q_sb = 0;
    int64_t bwd_ws_num_kv_brk = 0;
    int64_t bwd_ws_act_stride = 0;
    bool bwd_ws_dense = false;
    int64_t bwd_ws_causal_span = 0;
    int64_t bwd_ws_causal_prefix = 0;
    int64_t bwd_ws_causal_vid_end = 0;

    static void ensure_cap(torch::Tensor& t, int64_t req_elems, const torch::TensorOptions& opts) {
        if (!t.defined() || t.device() != opts.device() || t.dtype() != opts.dtype() || t.numel() < req_elems) {
            t = torch::empty({req_elems}, opts);
        }
    }

    void ensure(
        c10::Device dev,
        int64_t head_dim,
        int64_t total_hq,
        int64_t total_hkv,
        int64_t stats_hkv,
        int64_t q_win_sb,
        int64_t num_kv_bricks,
        int64_t mp_stride_bricks,
        int64_t active_stride,
        int64_t skipped_stride,
        bool need_sparse,
        bool need_active_lists = false,
        int64_t v_elem_bytes = 1)
    {
        bwd_ws_ready = false;
        auto f32_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
        auto f16_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat16);
        auto i8_opts  = torch::TensorOptions().device(dev).dtype(torch::kInt8);
        auto u8_opts  = torch::TensorOptions().device(dev).dtype(torch::kUInt8);
        auto i32_opts = torch::TensorOptions().device(dev).dtype(torch::kInt32);

        ensure_cap(mu_K,    3 * stats_hkv * head_dim, f32_opts);
        ensure_cap(v_scale, stats_hkv * head_dim, f32_opts);
        ensure_cap(Q_int8,  total_hq * q_win_sb * 128 * head_dim, i8_opts);
        ensure_cap(Q_scale, total_hq * q_win_sb * 128, f32_opts);
        ensure_cap(K_int8,  total_hkv * num_kv_bricks * 64 * head_dim, i8_opts);
        ensure_cap(K_scale, total_hkv * num_kv_bricks * 64, f32_opts);
        ensure_cap(V_fp8_T, total_hkv * num_kv_bricks * head_dim * 64 * v_elem_bytes, u8_opts);

        if (need_sparse) {
            ensure_cap(Q_bar,           total_hq * q_win_sb * head_dim, f16_opts);
            ensure_cap(K_bar,           total_hkv * num_kv_bricks * head_dim, f16_opts);
            ensure_cap(K_mp_int8,       total_hkv * mp_stride_bricks * 4 * head_dim, i8_opts);
            ensure_cap(V_mp_fp8,        total_hkv * mp_stride_bricks * 4 * head_dim * v_elem_bytes, u8_opts);
            ensure_cap(mp_meta,         total_hkv * mp_stride_bricks * 4 * 4, f32_opts);
            ensure_cap(S_coarse,        total_hq * q_win_sb * num_kv_bricks, f32_opts);
            ensure_cap(head_importance, total_hq, f32_opts);
            ensure_cap(active_indices,  total_hq * q_win_sb * active_stride, i32_opts);
            ensure_cap(skipped_indices, total_hq * q_win_sb * skipped_stride, i32_opts);
            ensure_cap(brick_counts,    total_hq * q_win_sb * 4, i32_opts);
        } else if (need_active_lists) {
            ensure_cap(active_indices,  total_hq * q_win_sb * active_stride, i32_opts);
            ensure_cap(brick_counts,    total_hq * q_win_sb * 4, i32_opts);
        }
    }

    void ensure_stream_window(
        c10::Device dev,
        int64_t head_dim,
        int64_t total_hq,
        int64_t total_hkv,
        int64_t q_sub_sb,
        int64_t pool_bricks,
        int64_t num_kv_bricks,
        int64_t active_stride,
        int64_t skipped_stride,
        int64_t v_elem_bytes = 1)
    {
        bwd_ws_ready = false;
        auto f32_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
        auto f16_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat16);
        auto i8_opts  = torch::TensorOptions().device(dev).dtype(torch::kInt8);
        auto u8_opts  = torch::TensorOptions().device(dev).dtype(torch::kUInt8);
        auto i32_opts = torch::TensorOptions().device(dev).dtype(torch::kInt32);

        ensure_cap(K_int8,           total_hkv * pool_bricks * 64 * head_dim, i8_opts);
        ensure_cap(K_scale,          total_hkv * pool_bricks * 64, f32_opts);
        ensure_cap(V_fp8_T,          total_hkv * pool_bricks * head_dim * 64 * v_elem_bytes, u8_opts);
        ensure_cap(pool_brick_valid, pool_bricks, i32_opts);

        ensure_cap(Q_int8,           total_hq * q_sub_sb * 128 * head_dim, i8_opts);
        ensure_cap(Q_scale,          total_hq * q_sub_sb * 128, f32_opts);
        ensure_cap(Q_bar,            total_hq * q_sub_sb * head_dim, f16_opts);
        ensure_cap(S_coarse,         total_hq * q_sub_sb * num_kv_bricks, f32_opts);
        ensure_cap(head_importance,  total_hq, f32_opts);
        ensure_cap(active_indices,   total_hq * q_sub_sb * active_stride, i32_opts);
        ensure_cap(skipped_indices,  total_hq * q_sub_sb * skipped_stride, i32_opts);
        ensure_cap(brick_counts,     total_hq * q_sub_sb * 4, i32_opts);
    }

    // Note on `bwd_fp8` layout: each FP16/BF16 element is 2 bytes, so `dt_opts` with
    // `128 * head_dim` elements provides `2 * 128 * D` bytes (holding both row-major
    // `[128, D]` `E4M3` and pi-permuted `[2, D, 64]` `E4M3` tiles in one buffer!).
    void ensure_bwd(
        c10::Device dev,
        c10::ScalarType dt,
        int64_t head_dim,
        int64_t total_hq,
        int64_t total_hkv,
        int64_t stats_hkv,
        int64_t q_win_sb,
        int64_t num_kv_bricks,
        int64_t mp_stride_bricks,
        int64_t active_stride,
        int64_t skipped_stride,
        bool need_sparse,
        bool need_mp,
        bool need_active_lists = false,
        bool bwd_fp8 = false)
    {
        auto dt_opts  = torch::TensorOptions().device(dev).dtype(dt);
        auto f32_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
        auto f16_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat16);
        auto i32_opts = torch::TensorOptions().device(dev).dtype(torch::kInt32);

        ensure_cap(bwd_Q_sb,     total_hq * q_win_sb * 128 * head_dim, dt_opts);
        ensure_cap(bwd_dO_sb,    total_hq * q_win_sb * 128 * head_dim, dt_opts);
        ensure_cap(bwd_lse_sb,   total_hq * q_win_sb * 128, f32_opts);
        ensure_cap(bwd_delta_sb, total_hq * q_win_sb * 128, f32_opts);
        ensure_cap(bwd_K_brk,    total_hkv * num_kv_bricks * 64 * head_dim, dt_opts);
        ensure_cap(bwd_V_brk,    total_hkv * num_kv_bricks * (bwd_fp8 ? 32 : 64) * head_dim, dt_opts);
        if (bwd_fp8) {
            ensure_cap(bwd_q_fp8_sc,  total_hq  * q_win_sb      * 260, f32_opts);
            ensure_cap(bwd_kv_fp8_sc, total_hkv * num_kv_bricks * 129, f32_opts);
        }

        if (need_sparse || bwd_fp8) {
            ensure_cap(mu_K,    3 * stats_hkv * head_dim, f32_opts);
            ensure_cap(v_scale, stats_hkv * head_dim, f32_opts);
        }

        if (need_sparse) {
            ensure_cap(Q_bar,           total_hq * q_win_sb * head_dim, f16_opts);
            ensure_cap(K_bar,           total_hkv * num_kv_bricks * head_dim, f16_opts);
            ensure_cap(S_coarse,        total_hq * q_win_sb * num_kv_bricks, f32_opts);
            ensure_cap(head_importance, total_hq, f32_opts);
            ensure_cap(active_indices,  total_hq * q_win_sb * active_stride, i32_opts);
            ensure_cap(skipped_indices, total_hq * q_win_sb * skipped_stride, i32_opts);
            ensure_cap(brick_counts,    total_hq * q_win_sb * 4, i32_opts);
            if (need_mp) {
                ensure_cap(bwd_K_mp_t,   total_hkv * mp_stride_bricks * 4 * head_dim, dt_opts);
                ensure_cap(bwd_V_mp_t,   total_hkv * mp_stride_bricks * 4 * head_dim, dt_opts);
                ensure_cap(bwd_mp_log2w, total_hkv * mp_stride_bricks * 4, f32_opts);
            }
        } else if (need_active_lists) {
            ensure_cap(active_indices,  total_hq * q_win_sb * active_stride, i32_opts);
            ensure_cap(brick_counts,    total_hq * q_win_sb * 4, i32_opts);
        }
    }

    void ensure_bwd_csr(
        c10::Device dev,
        int64_t total_hkv,
        int64_t num_kv_bricks,
        int64_t max_edges_per_hkv)
    {
        auto i32_opts = torch::TensorOptions().device(dev).dtype(torch::kInt32);
        ensure_cap(bwd_csr_counts,  total_hkv * num_kv_bricks, i32_opts);
        ensure_cap(bwd_csr_offsets, total_hkv * (num_kv_bricks + 1), i32_opts);
        ensure_cap(bwd_csr_cursors, total_hkv * num_kv_bricks, i32_opts);
        ensure_cap(bwd_csr_edges,   total_hkv * max_edges_per_hkv * 2, i32_opts);
    }

    void release() {
        mu_K = torch::Tensor();
        v_scale = torch::Tensor();
        Q_int8 = torch::Tensor();
        Q_scale = torch::Tensor();
        K_int8 = torch::Tensor();
        K_scale = torch::Tensor();
        V_fp8_T = torch::Tensor();
        pool_brick_valid = torch::Tensor();
        Q_bar = torch::Tensor();
        K_bar = torch::Tensor();
        K_mp_int8 = torch::Tensor();
        V_mp_fp8 = torch::Tensor();
        mp_meta = torch::Tensor();
        S_coarse = torch::Tensor();
        head_importance = torch::Tensor();
        active_indices = torch::Tensor();
        skipped_indices = torch::Tensor();
        brick_counts = torch::Tensor();
        joint_Q = torch::Tensor();
        joint_K = torch::Tensor();
        joint_V = torch::Tensor();
        last_lse = torch::Tensor();
        bwd_Q_sb = torch::Tensor();
        bwd_dO_sb = torch::Tensor();
        bwd_lse_sb = torch::Tensor();
        bwd_delta_sb = torch::Tensor();
        bwd_K_brk = torch::Tensor();
        bwd_V_brk = torch::Tensor();
        bwd_K_mp_t = torch::Tensor();
        bwd_V_mp_t = torch::Tensor();
        bwd_mp_log2w = torch::Tensor();
        bwd_csr_counts = torch::Tensor();
        bwd_csr_offsets = torch::Tensor();
        bwd_csr_cursors = torch::Tensor();
        bwd_csr_edges = torch::Tensor();
        bwd_q_fp8_sc = torch::Tensor();
        bwd_kv_fp8_sc = torch::Tensor();
        mask_desc_buf = torch::Tensor();
        brick_reg_masks = torch::Tensor();
        brick_cblk_mm = torch::Tensor();
        held_region_ids = torch::Tensor();
        held_allow_bits = torch::Tensor();
        held_tok_cblk = torch::Tensor();
        bwd_ws_ready = false;
        bwd_ws_fp8 = false;
        bwd_ws_causal_span = 0;
        bwd_ws_causal_prefix = 0;
        bwd_ws_causal_vid_end = 0;
    }
};

// Cross-TU singleton accessors defined once in `ray_attn_ext.cpp` so all
// parallel `.cpp` translation units share the exact same eager workspace and
// per-thread CUDA-Graph capture pointer.
RayAttnWorkspace& eager_ws();
RayAttnWorkspace*& tls_active_ws_ptr();
int64_t& arch_dispatch_override_ref();

inline bool is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaError_t err = cudaStreamIsCapturing(stream, &status);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return status != cudaStreamCaptureStatusNone;
}

// RAII scope selecting `cap_ws` (private CUDA-Graph memory pool) during stream
// capture and `eager_ws()` during normal eager execution. Nested internal C++
// calls (e.g., `nhd_bwd -> bwd_dq / bwd_dkv`) inherit the outer scope (`owns=false`).
struct ActiveWorkspaceScope {
    RayAttnWorkspace cap_ws;
    bool owns = false;

    explicit ActiveWorkspaceScope(c10::Device dev) {
        RayAttnWorkspace*& tl_ws = tls_active_ws_ptr();
        if (tl_ws == nullptr) {
            owns = true;
            cudaStream_t s = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
            tl_ws = is_stream_capturing(s) ? &cap_ws : &eager_ws();
        }
    }
    ~ActiveWorkspaceScope() {
        if (owns) {
            tls_active_ws_ptr() = nullptr;
        }
    }
};

inline RayAttnWorkspace& active_ws() {
    RayAttnWorkspace* tl_ws = tls_active_ws_ptr();
    return (tl_ws != nullptr) ? *tl_ws : eager_ws();
}

// Prepares per-brick regional bitmasks (`brick_reg_masks`) and causal min/max
// intervals (`brick_cblk_mm`), writes `RayMaskDesc` into `g_ws.mask_desc_buf`,
// and encodes the resulting mode into `(out_span, out_prefix, out_vid_end)`.
// Returns `true` if `mask_desc_buf` was populated on this call.
inline bool prepare_runtime_mask_args(
    RayAttnWorkspace& g_ws,
    cudaStream_t stream,
    c10::Device dev,
    int64_t batch_size,
    int64_t seq_len,
    const torch::Tensor& brick_to_seq_in,
    const torch::Tensor& brick_valid_in,
    const c10::optional<torch::Tensor>& region_ids_opt,
    const c10::optional<torch::Tensor>& region_allow_bits_opt,
    const c10::optional<torch::Tensor>& token_causal_qk_opt,
    bool is_varlen,
    int64_t in_causal_span,
    int64_t in_causal_prefix,
    int64_t in_causal_vid_end,
    int64_t& out_span,
    int64_t& out_prefix,
    int64_t& out_vid_end)
{
    const bool has_reg = (region_ids_opt.has_value() && region_ids_opt->defined() && region_ids_opt->numel() > 0);
    const bool has_tok_cblk = (token_causal_qk_opt.has_value() && token_causal_qk_opt->defined() && token_causal_qk_opt->numel() > 0);

    // Fast path when neither `region_ids` nor `token_causal_qk` tensors were passed:
    //   - `in_causal_span < 0` : caller already packed a `RayMaskDesc*` (e.g., `nhd_bwd -> bwd_dq`).
    //   - `is_varlen == true`  : segment-isolated varlen without intra-segment causal/regional masks (`-4`).
    //   - otherwise            : standard unmasked (`0`) or uniform block-causal (`> 0`) mode.
    if (!has_reg && !has_tok_cblk) {
        if (in_causal_span < 0) {
            out_span    = in_causal_span;
            out_prefix  = in_causal_prefix;
            out_vid_end = in_causal_vid_end;
        } else if (is_varlen) {
            out_span    = -4; // RAY_SPAN_VARLEN_SEG_ONLY
            out_prefix  = 0;
            out_vid_end = 0;
        } else {
            out_span    = in_causal_span;
            out_prefix  = in_causal_prefix;
            out_vid_end = in_causal_vid_end;
        }
        return false;
    }

    TORCH_CHECK(brick_to_seq_in.defined() && brick_to_seq_in.is_cuda() &&
                brick_valid_in.defined() && brick_valid_in.is_cuda(),
                "3D/varlen brick topology LUT tensors must be defined on CUDA when regional or token-causal masks are used");
    torch::Tensor b2s    = brick_to_seq_in.is_contiguous() ? brick_to_seq_in : brick_to_seq_in.contiguous();
    torch::Tensor bvalid = brick_valid_in.is_contiguous()  ? brick_valid_in  : brick_valid_in.contiguous();
    const int64_t num_kv_bricks = bvalid.size(0);

    const uint8_t*  reg_ptr        = nullptr;
    const uint32_t* allow_ptr      = nullptr;
    uint32_t*       brk_rmask_ptr  = nullptr;
    int64_t         b_reg_count    = 1;
    int64_t         reg_b_stride   = 0;
    int64_t         allow_b_stride = 0;
    int64_t         brk_b_stride   = 0;

    auto i32_opts = torch::TensorOptions().device(dev).dtype(torch::kInt32);
    auto u8_opts  = torch::TensorOptions().device(dev).dtype(torch::kUInt8);

    if (has_reg) {
        torch::Tensor reg = *region_ids_opt;
        TORCH_CHECK(reg.is_cuda(), "region_ids must be a CUDA tensor");
        if (reg.dim() == 1) {
            TORCH_CHECK(reg.size(0) == seq_len, "1D region_ids must have length == seq_len");
            reg = reg.unsqueeze(0);
        } else if (reg.dim() != 2) {
            if (reg.numel() == seq_len) {
                reg = reg.reshape({1, seq_len});
            } else {
                TORCH_CHECK(reg.numel() == batch_size * seq_len,
                            "region_ids must have shape [S], [B, S], or numel == B*S");
                reg = reg.reshape({batch_size, seq_len});
            }
        }
        TORCH_CHECK(reg.size(1) == seq_len && (reg.size(0) == 1 || reg.size(0) == batch_size),
                    "region_ids must have shape [1, S] or [B, S]");
        if (reg.scalar_type() != torch::kUInt8) {
            reg = reg.to(torch::kUInt8);
        }
        if (!reg.is_contiguous()) {
            reg = reg.contiguous();
        }
        g_ws.held_region_ids = reg;
        b_reg_count  = reg.size(0);
        reg_b_stride = (b_reg_count > 1) ? seq_len : 0;
        reg_ptr      = reg.data_ptr<uint8_t>();

        if (region_allow_bits_opt.has_value() && region_allow_bits_opt->defined() && region_allow_bits_opt->numel() > 0) {
            torch::Tensor allow_t = *region_allow_bits_opt;
            TORCH_CHECK(allow_t.is_cuda(), "region_allow_bits must be a CUDA tensor");
            if (allow_t.dim() == 1) {
                TORCH_CHECK(allow_t.size(0) == 32, "1D region_allow_bits must have length 32");
                allow_t = allow_t.unsqueeze(0);
            }
            TORCH_CHECK(allow_t.dim() == 2 && allow_t.size(1) == 32 &&
                        (allow_t.size(0) == 1 || allow_t.size(0) == batch_size),
                        "region_allow_bits must have shape [1, 32] or [B, 32]");
            if (allow_t.scalar_type() != torch::kInt32) {
                allow_t = allow_t.to(torch::kInt32);
            }
            if (!allow_t.is_contiguous()) {
                allow_t = allow_t.contiguous();
            }
            g_ws.held_allow_bits = allow_t;
            allow_b_stride = (allow_t.size(0) > 1) ? 32 : 0;
            allow_ptr      = reinterpret_cast<const uint32_t*>(allow_t.data_ptr<int32_t>());
        }

        RayAttnWorkspace::ensure_cap(g_ws.brick_reg_masks, b_reg_count * num_kv_bricks, i32_opts);
        brk_b_stride  = (b_reg_count > 1) ? num_kv_bricks : 0;
        brk_rmask_ptr = reinterpret_cast<uint32_t*>(g_ws.brick_reg_masks.data_ptr<int32_t>());
    }

    const int32_t* q_cblk_ptr = nullptr;
    const int32_t* k_cblk_ptr = nullptr;
    if (has_tok_cblk) {
        torch::Tensor tc = *token_causal_qk_opt;
        TORCH_CHECK(tc.is_cuda() && tc.dim() == 2 && tc.size(0) == 2 && tc.size(1) == seq_len,
                    "token_causal_qk must be a CUDA tensor of shape [2, seq_len]");
        if (tc.scalar_type() != torch::kInt32) {
            tc = tc.to(torch::kInt32);
        }
        if (!tc.is_contiguous()) {
            tc = tc.contiguous();
        }
        g_ws.held_tok_cblk = tc;
        q_cblk_ptr = tc.data_ptr<int32_t>();
        k_cblk_ptr = q_cblk_ptr + seq_len;
    }

    const int32_t uni_span = (!has_tok_cblk && in_causal_span > 0) ? static_cast<int32_t>(in_causal_span) : 0;
    const int32_t uni_pref = (uni_span > 0) ? static_cast<int32_t>(in_causal_prefix) : 0;
    const int32_t uni_vend = (uni_span > 0) ? static_cast<int32_t>(in_causal_vid_end) : 0;
    const bool any_causal  = has_tok_cblk || (uni_span > 0);

    void* cblk_mm_ptr = nullptr;
    if (any_causal) {
        RayAttnWorkspace::ensure_cap(g_ws.brick_cblk_mm, num_kv_bricks * 4, i32_opts);
        cblk_mm_ptr = g_ws.brick_cblk_mm.data_ptr<int32_t>();
    }

    RayAttnWorkspace::ensure_cap(g_ws.mask_desc_buf, 256, u8_opts);
    void* desc_ptr = g_ws.mask_desc_buf.data_ptr();

    launch_prepare_brick_mask_meta(
        reinterpret_cast<void*>(stream),
        desc_ptr,
        brk_rmask_ptr,
        cblk_mm_ptr,
        b2s.data_ptr<int32_t>(),
        bvalid.data_ptr<int32_t>(),
        reg_ptr,
        allow_ptr,
        q_cblk_ptr,
        k_cblk_ptr,
        b_reg_count,
        seq_len,
        num_kv_bricks,
        reg_b_stride,
        allow_b_stride,
        brk_b_stride,
        uni_span,
        uni_pref,
        uni_vend
    );

    if (has_reg && any_causal) {
        out_span = -3; // RAY_SPAN_REGIONAL_CAUSAL
    } else if (has_reg) {
        out_span = -1; // RAY_SPAN_REGIONAL
    } else {
        out_span = -2; // RAY_SPAN_TOKEN_CAUSAL
    }
    uintptr_t raw_ptr = reinterpret_cast<uintptr_t>(desc_ptr);
    out_prefix  = static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(raw_ptr & 0xFFFFFFFFull)));
    out_vid_end = static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(raw_ptr >> 32)));
    return true;
}

inline void release_ray_attn_workspace() {
    eager_ws().release();
}

inline torch::Tensor get_last_ray_attn_lse() {
    auto& ws = eager_ws();
    return ws.last_lse.defined() ? ws.last_lse : torch::empty({0}, torch::dtype(torch::kFloat32));
}

inline int64_t get_dense_mma_occupancy_i64(int64_t head_dim = 128) {
    return static_cast<int64_t>(query_dense_mma_max_blocks_per_sm(static_cast<int>(head_dim)));
}

inline int64_t get_sparse_mma_occupancy_i64(int64_t head_dim = 128) {
    return static_cast<int64_t>(query_sparse_mma_max_blocks_per_sm(static_cast<int>(head_dim)));
}

inline int64_t get_dense_nvfp4_occupancy_i64(int64_t head_dim = 128) {
    return static_cast<int64_t>(query_dense_nvfp4_max_blocks_per_sm(static_cast<int>(head_dim)));
}

inline int64_t get_sparse_nvfp4_occupancy_i64(int64_t head_dim = 128) {
    return static_cast<int64_t>(query_sparse_nvfp4_max_blocks_per_sm(static_cast<int>(head_dim)));
}

inline int64_t get_dense_sm80_occupancy_i64(int64_t head_dim = 128) {
    return static_cast<int64_t>(query_dense_sm80_max_blocks_per_sm(static_cast<int>(head_dim)));
}

inline int64_t get_sparse_sm80_occupancy_i64(int64_t head_dim = 128) {
    return static_cast<int64_t>(query_sparse_sm80_max_blocks_per_sm(static_cast<int>(head_dim)));
}

inline int64_t get_dense_sm100_occupancy_i64(int64_t head_dim = 128) {
    return static_cast<int64_t>(query_dense_sm100_max_blocks_per_sm(static_cast<int>(head_dim)));
}

inline int64_t get_sparse_sm100_occupancy_i64(int64_t head_dim = 128) {
    return static_cast<int64_t>(query_sparse_sm100_max_blocks_per_sm(static_cast<int>(head_dim)));
}

inline void set_arch_dispatch_override(int64_t cc = 0) {
    arch_dispatch_override_ref() = cc;
}

inline int64_t get_arch_dispatch_override() {
    return arch_dispatch_override_ref();
}

inline void set_router_policy_i64(int64_t router_mode = 0, int64_t imp_mode = 1) {
    eager_ws().bwd_ws_ready = false;
    set_ray_router_policy(static_cast<int>(router_mode), static_cast<int>(imp_mode));
}

inline int64_t get_router_mode_i64() {
    return static_cast<int64_t>(get_ray_router_mode());
}

inline int64_t get_imp_mode_i64() {
    return static_cast<int64_t>(get_ray_imp_mode());
}

inline int get_effective_device_cc(c10::Device dev) {
    const int64_t ov = arch_dispatch_override_ref();
    if (ov > 0) {
        return static_cast<int>(ov);
    }
    int dev_idx = dev.has_index() ? static_cast<int>(dev.index()) : 0;
    if (dev_idx < 0) dev_idx = 0;
    static int s_cc_code[16] = {};
    int cc = (dev_idx < 16) ? s_cc_code[dev_idx] : 0;
    if (cc == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_idx);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_idx);
        cc = major * 10 + minor;
        if (dev_idx < 16 && cc > 0) {
            s_cc_code[dev_idx] = cc;
        }
    }
    return cc;
}

inline bool device_has_fp8_tc(c10::Device dev) {
    return get_effective_device_cc(dev) >= 89;
}

// Resolves `(qk_fp8, pv_fp4, nvfp4)` to runtime `quant_mode` (`0..6`), caching per-device
// compute capability once so CUDA-Graph capture incurs zero driver queries:
//   - `cc < 89`  (`SM80` Ampere A100 / RTX 30xx) : `4` (`RAY_QUANT_INT8_B16`, `INT8 QK + BF16/FP16 PV`)
//   - `cc == 100 | 103` (`B200` / `B300`, `tcgen05`) : `5` (`SM100 INT8+FP8`) or `6` (`SM100 FP8+FP8`)
//   - `cc >= 120` (`SM120a` Blackwell `OMMA.SF.16864`) : `2` (`pv_fp4`) or `3` (`nvfp4`) when requested
//   - `SM89` Ada / `SM90` Hopper / default `SM120a`   : `0` (`WHT-INT8 + FP8`) or `1` (`WHT-FP8 + FP8`)
inline int resolve_effective_quant_mode(c10::Device dev, bool qk_fp8, bool pv_fp4, bool nvfp4) {
    const int cc = get_effective_device_cc(dev);
    if (cc < 89) {
        return 4;
    }
    if (cc == 100 || cc == 103) {
        static int s_sm100_ok = -1;
        if (s_sm100_ok < 0) {
            s_sm100_ok = (is_sm100_tcgen05_compiled() != 0) ? 1 : 0;
        }
        if (s_sm100_ok != 0) {
            return (nvfp4 || qk_fp8) ? 6 : 5;
        }
    }
    if (cc >= 120 && (pv_fp4 || nvfp4)) {
        static int s_sm120_ok = -1;
        if (s_sm120_ok < 0) {
            s_sm120_ok = (is_nvfp4_compiled_sm120a() != 0) ? 1 : 0;
        }
        if (s_sm120_ok != 0) {
            return nvfp4 ? 3 : 2;
        }
    }
    return (nvfp4 || qk_fp8) ? 1 : 0;
}

inline int64_t resolve_quant_mode_i64(int64_t dev_index = 0, bool qk_fp8 = false, bool pv_fp4 = false, bool nvfp4 = false) {
    return static_cast<int64_t>(resolve_effective_quant_mode(
        c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_index)), qk_fp8, pv_fp4, nvfp4
    ));
}

// Parallel `TORCH_LIBRARY` domain registration entrypoints implemented across
// `ray_attn_bind_*.cpp` (zero PyBind11 / `libtorch_python` coupling for `cp310-abi3`).
void register_topo_stream_ops(torch::Library& m);
void register_fwd_ops(torch::Library& m);
void register_bwd_core_ops(torch::Library& m);
void register_bwd_fused_ops(torch::Library& m);

} // namespace host
} // namespace ray_attn
