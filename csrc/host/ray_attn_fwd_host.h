#pragma once

// ============================================================================
// Core L2-Chunked Forward Engine & Fused DiT Forward Entrypoints
//
// Entrypoints in this file:
//   - `run_ray_attn_core`                  : shared L2-cache-chunked GQA forward driver
//   - `ray_attn_nhd_forward`               : standalone 4D NHD `[B, S, H, D]` attention
//   - `ray_attn_ltx_fused_forward`         : full-row `[H*D]` RMSNorm + RoPE + attention + head gate
//   - `ray_attn_ltx_rmsnorm_rope_inplace`  : zero-allocation in-place full-row RMSNorm + RoPE
//   - `ray_attn_mmdit_joint_forward`       : dual-stream `[Img, Txt]` per-head QKNorm + RoPE + dual scatter
//   - `ray_attn_single_stream_fused_forward`: single-stream in-place/strided QKNorm + RoPE + GQA + gate
//
// Important Autograd & Custom-Op Invariant:
//   PyTorch sets `at::GradMode::is_enabled() = false` inside `autograd.Function.forward`,
//   and `torch.library.custom_op(..., mutates_args=())` forbids mutating input tensors.
//   Fused entrypoints therefore guard non-mutating workspace buffers (`g_ws.joint_Q/K/V`)
//   on `emit_lse || !allow_inplace` so saved inputs are never overwritten in-place.
// ============================================================================

#include "ray_attn_workspace.h"

namespace ray_attn {
namespace host {

inline std::vector<torch::Tensor> run_ray_attn_core(
    torch::Tensor Q_nhd,
    torch::Tensor K_nhd,
    torch::Tensor V_nhd,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    const c10::optional<torch::Tensor>& cos_sin_q_opt,
    const c10::optional<torch::Tensor>& cos_sin_k_opt,
    const c10::optional<torch::Tensor>& gate_logits_opt,
    int rope_mode,
    int64_t rope_seq_offset,
    bool precomputed_stats,
    bool adaptive_heads,
    double sm_scale,
    bool dense_mode,
    bool use_multipole,
    bool smooth_k,
    int64_t radius_t,
    int64_t radius_h,
    int64_t radius_w,
    double sem_margin,
    int64_t max_active_bricks,
    bool keep_temporal_anchors,
    bool return_stats,
    int64_t mid_mp_slabs,
    int64_t req_q_win_sb,
    torch::Tensor prealloc_out_pri = torch::Tensor(),
    torch::Tensor prealloc_out_aux = torch::Tensor(),
    bool emit_lse = false,
    bool return_lse = false,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool qk_fp8 = false,
    bool return_fp8 = false,
    bool pv_fp4 = false,
    bool nvfp4 = false)
{
    ActiveWorkspaceScope _ws_scope(Q_nhd.device());
    auto& g_ws = active_ws();
    int scalar_code = (Q_nhd.scalar_type() == torch::kFloat16) ? 0 : 1;
    const size_t elem_bytes = Q_nhd.element_size();
    const int eff_quant_mode = resolve_effective_quant_mode(Q_nhd.device(), qk_fp8, pv_fp4, nvfp4);

    // When `dense_mode` is combined with causal, varlen, or regional masking (`causal_span != 0`),
    // `causal_dense` routes allowed bricks into `active_indices` without multipoles and disables
    // `smooth_k` (`mu_K = 0`) so masked/future/cross-segment keys never leak through key centering.
    const bool causal_dense   = (dense_mode && causal_span != 0);
    const bool need_brick_lut = (!dense_mode || causal_dense);
    const bool eff_smooth_k   = (causal_span != 0) ? false : smooth_k;

    const int64_t batch_size = Q_nhd.size(0);
    const int64_t seq_len    = Q_nhd.size(1);
    const int64_t h_q_count  = Q_nhd.size(2);
    const int64_t head_dim   = Q_nhd.size(3);
    const int64_t h_kv_count = K_nhd.size(2);
    const int64_t gqa_ratio  = h_q_count / h_kv_count;

    // 1. Validate optional in-kernel RoPE tables (`[B_r, S_r, H_r, head_dim]`, FP32).
    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = seq_len;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;

    if (rope_mode != 0 && cos_sin_q_opt.has_value() && cos_sin_q_opt->defined()) {
        csq_c = *cos_sin_q_opt;
        if (csq_c.scalar_type() != torch::kFloat32) csq_c = csq_c.to(torch::kFloat32);
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        TORCH_CHECK(csq_c.dim() == 4 && csq_c.size(3) == head_dim,
                    "cos_sin_q must have shape [B_r, S_r, H_r, head_dim]");
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);

        if (cos_sin_k_opt.has_value() && cos_sin_k_opt->defined()) {
            csk_c = *cos_sin_k_opt;
            if (csk_c.scalar_type() != torch::kFloat32) csk_c = csk_c.to(torch::kFloat32);
            if (!csk_c.is_contiguous()) csk_c = csk_c.contiguous();
            TORCH_CHECK(csk_c.dim() == 4 && csk_c.size(3) == head_dim,
                        "cos_sin_k must have shape [B_r, S_r, H_r, head_dim]");
            csk_ptr         = csk_c.data_ptr();
            h_kv_rope_count = csk_c.size(2);
        } else {
            csk_ptr         = csq_ptr;
            h_kv_rope_count = h_q_rope_count;
        }
    } else {
        rope_mode = 0;
    }

    const int64_t out_seq_len = prealloc_out_pri.defined() ? prealloc_out_pri.size(1) : seq_len;
    const int64_t aux_seq_len = (prealloc_out_aux.defined() && prealloc_out_aux.numel() > 0) ? prealloc_out_aux.size(1) : 0;

    // 2. Resolve optional epilogue gate mode:
    //    `gate_mode == 1`: per-head `2 * sigmoid(g)` (`[B, out_seq_len, H_q]`)
    //    `gate_mode == 2`: per-element `sigmoid(g_d)` (`[B, out_seq_len, H_q, D]`)
    torch::Tensor gate_c;
    const uint8_t* gate_base_ptr = nullptr;
    int gate_mode = 0;
    if (gate_logits_opt.has_value() && gate_logits_opt->defined() && gate_logits_opt->numel() > 0) {
        gate_c = *gate_logits_opt;
        if (gate_c.scalar_type() != Q_nhd.scalar_type()) {
            gate_c = gate_c.to(Q_nhd.scalar_type());
        }
        if (!gate_c.is_contiguous()) gate_c = gate_c.contiguous();
        const int64_t n_per_head = batch_size * out_seq_len * h_q_count;
        const int64_t n_per_elem = n_per_head * head_dim;
        TORCH_CHECK(gate_c.numel() == n_per_head || gate_c.numel() == n_per_elem,
                    "gate_logits must have numel == B*out_seq_len*H_q (per-head 2*sigmoid) or B*out_seq_len*H_q*D (per-element sigmoid)");
        gate_mode = (gate_c.numel() == n_per_elem) ? 2 : 1;
        gate_base_ptr = static_cast<const uint8_t*>(gate_c.data_ptr());
    }

    // 3. Determine total KV bricks & Query Super-Bricks (`num_q_sb = num_kv_bricks / 2`).
    int64_t num_kv_bricks = 0;
    if (need_brick_lut) {
        TORCH_CHECK(brick_to_seq.defined() && brick_to_seq.is_cuda() &&
                    brick_valid_count.defined() && brick_valid_count.is_cuda() &&
                    brick_coords.defined() && brick_coords.is_cuda(),
                    "3D brick topology LUT tensors must be defined on CUDA for sparse or causal attention");
        if (!brick_to_seq.is_contiguous()) brick_to_seq = brick_to_seq.contiguous();
        if (!brick_valid_count.is_contiguous()) brick_valid_count = brick_valid_count.contiguous();
        if (!brick_coords.is_contiguous()) brick_coords = brick_coords.contiguous();
        num_kv_bricks = brick_valid_count.size(0);
    } else {
        int64_t raw_flat = (seq_len + 63) / 64;
        if (raw_flat < 2) raw_flat = 2;
        num_kv_bricks = (raw_flat + 1) & ~int64_t(1);
    }
    const int64_t num_q_sb  = num_kv_bricks / 2;
    const float eff_scale   = (sm_scale > 0.0)
        ? static_cast<float>(sm_scale)
        : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    // 4. L2-Cache-Aware KV-Head Chunking (`kv_chunk`) & Query Windowing (`q_win_sb`):
    //    Partitioning large multi-head sequences into `kv_chunk` head groups keeps the
    //    quantized `Q_int8 + K_int8 + V_fp8_T` working set inside Ada (72 MB) / Blackwell
    //    (96 MB) L2 cache instead of thrashing HBM across 32+ concurrent heads.
    const int64_t total_q_toks = batch_size * seq_len * h_q_count;
    const int64_t pad_d_fp4    = (head_dim == 96) ? 128 : head_dim;
    const int64_t k_brk_bytes  = (eff_quant_mode == 3)
        ? (64 * ((pad_d_fp4 / 2) + (pad_d_fp4 / 16)))
        : (64 * head_dim);
    const int64_t v_brk_bytes  = (eff_quant_mode == 2 || eff_quant_mode == 3)
        ? ((head_dim * 40 + 16 + 127) & ~int64_t(127))
        : ((eff_quant_mode == 4) ? (128 * head_dim) : (64 * head_dim));
    const int64_t q_sb_bytes   = (eff_quant_mode == 3)
        ? (128 * ((pad_d_fp4 / 2) + (pad_d_fp4 / 16)))
        : (128 * head_dim);
    const int64_t kv_bytes_per_hkv = batch_size * num_kv_bricks * (k_brk_bytes + v_brk_bytes);
    int64_t kv_chunk = h_kv_count;
    if (!return_stats && h_kv_count >= 16 && total_q_toks >= 1000000) {
        if (dense_mode && !causal_dense && num_q_sb >= 128) {
            const int64_t qkv_bytes_per_hkv = kv_bytes_per_hkv + batch_size * gqa_ratio * num_q_sb * q_sb_bytes;
            constexpr int64_t DENSE_QKV_BUDGET = 94LL << 20;
            if (qkv_bytes_per_hkv * 16 <= DENSE_QKV_BUDGET) {
                kv_chunk = 16;
            } else if (qkv_bytes_per_hkv * 8 <= DENSE_QKV_BUDGET) {
                kv_chunk = 8;
            } else if (qkv_bytes_per_hkv * 4 <= DENSE_QKV_BUDGET) {
                kv_chunk = 4;
            } else {
                kv_chunk = 2;
            }
        } else {
            const int64_t sparse_kv_bytes = batch_size * num_kv_bricks * (((eff_quant_mode == 4) ? 192 : 128) * head_dim);
            constexpr int64_t L2_KV_BUDGET = 68LL << 20;
            if (sparse_kv_bytes * 8 <= L2_KV_BUDGET) {
                kv_chunk = 8;
            } else if (sparse_kv_bytes * 4 <= L2_KV_BUDGET) {
                kv_chunk = 4;
            } else {
                kv_chunk = (num_q_sb * gqa_ratio * 2 >= 680) ? 2 : 4;
            }
        }
    }

    int64_t q_win_sb = num_q_sb;
    if (dense_mode) {
        if (num_q_sb > 1024) {
            q_win_sb = 512;
        }
    } else if (req_q_win_sb > 0) {
        int64_t eff_req_win = req_q_win_sb;
        if (kv_chunk <= 2 && eff_req_win < 1024) {
            eff_req_win = 1024;
        } else if (kv_chunk <= 4 && eff_req_win < 256) {
            eff_req_win = 256;
        }
        int64_t min_split_sb = (eff_req_win >= 1024)
            ? eff_req_win
            : ((eff_req_win >= 512)
                ? (eff_req_win + 256)
                : ((eff_req_win >= 128) ? (eff_req_win * 2) : (eff_req_win + 16)));
        if (num_q_sb > min_split_sb) {
            q_win_sb = eff_req_win;
        }
    }

    // 5. Size 2-Tier Macro-Multipole stride & active-brick list capacity.
    //    When `causal_span < 0` (regional / token-causal masking), reserve full
    //    `num_kv_bricks` capacity so straddling boundary bricks never overflow `hard_max`.
    const bool use_macro = (!dense_mode && use_multipole && num_kv_bricks >= 384 && mid_mp_slabs > 0);
    const int64_t num_macro_groups = use_macro ? ((num_kv_bricks + 15) / 16) : 0;
    const int64_t mp_stride_bricks = num_kv_bricks + num_macro_groups;

    const int64_t min_act_cap = (num_kv_bricks <= 1024) ? num_kv_bricks : 512;
    const int64_t active_stride = (!dense_mode && max_active_bricks > 0 && causal_span >= 0)
        ? std::min<int64_t>(num_kv_bricks, std::max<int64_t>(min_act_cap, max_active_bricks * 2))
        : num_kv_bricks;
    const int64_t skipped_stride = num_kv_bricks;

    // 6. Allocate output tensors (`FP16`/`BF16` or fused `float8_e4m3fn` + `float32` scales).
    torch::Tensor output_nhd = prealloc_out_pri.defined()
        ? prealloc_out_pri
        : (return_fp8
            ? torch::empty({batch_size, out_seq_len, h_q_count, head_dim}, Q_nhd.options().dtype(torch::kFloat8_e4m3fn))
            : torch::empty_like(Q_nhd));
    const size_t out_elem_bytes = output_nhd.element_size();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_nhd.device().index()).stream();

    torch::Tensor out_scale_pri;
    torch::Tensor out_scale_aux;
    float* scale_pri_base_ptr = nullptr;
    float* scale_aux_base_ptr = nullptr;
    if (return_fp8) {
        out_scale_pri = torch::empty({batch_size, out_seq_len, h_q_count}, Q_nhd.options().dtype(torch::kFloat32));
        scale_pri_base_ptr = out_scale_pri.data_ptr<float>();
        if (aux_seq_len > 0) {
            out_scale_aux = torch::empty({batch_size, aux_seq_len, h_q_count}, Q_nhd.options().dtype(torch::kFloat32));
            scale_aux_base_ptr = out_scale_aux.data_ptr<float>();
        } else {
            out_scale_aux = torch::empty({0}, Q_nhd.options().dtype(torch::kFloat32));
        }
    }

    const uint8_t* q_base_ptr = static_cast<const uint8_t*>(Q_nhd.data_ptr());
    const uint8_t* k_base_ptr = static_cast<const uint8_t*>(K_nhd.data_ptr());
    const uint8_t* v_base_ptr = static_cast<const uint8_t*>(V_nhd.data_ptr());
    uint8_t* out_base_ptr     = static_cast<uint8_t*>(output_nhd.data_ptr());
    uint8_t* aux_base_ptr     = (aux_seq_len > 0) ? static_cast<uint8_t*>(prealloc_out_aux.data_ptr()) : nullptr;

    int64_t q_chunk   = kv_chunk * gqa_ratio;
    const bool precompute_all_stats = (!precomputed_stats && kv_chunk < h_kv_count);
    int64_t stats_hkv = (precomputed_stats || precompute_all_stats) ? (batch_size * h_kv_count) : (batch_size * kv_chunk);
    g_ws.ensure(
        Q_nhd.device(),
        head_dim,
        batch_size * q_chunk,
        batch_size * kv_chunk,
        stats_hkv,
        q_win_sb,
        num_kv_bricks,
        mp_stride_bricks,
        active_stride,
        skipped_stride,
        !dense_mode,
        causal_dense,
        (eff_quant_mode == 4) ? 2 : 1
    );

    // Precompute `mu_K` and `v_scale` across all `H_kv` heads in a single 2D grid launch
    // rather than issuing small per-chunk head-stats launches inside the loop below.
    if (precompute_all_stats) {
        launch_precompute_head_stats_nhd(
            reinterpret_cast<void*>(stream),
            scalar_code,
            static_cast<int>(head_dim),
            k_base_ptr,
            v_base_ptr,
            csk_ptr,
            g_ws.mu_K.data_ptr<float>(),
            g_ws.v_scale.data_ptr<float>(),
            batch_size,
            seq_len,
            h_kv_count,
            eff_smooth_k,
            rope_mode,
            b_rope_count,
            rope_seq_offset,
            rope_seq_len,
            h_kv_rope_count
        );
        precomputed_stats = true;
    }

    torch::Tensor stats;
    void* stats_full_ptr = nullptr;
    if (return_stats && !dense_mode) {
        stats = torch::empty({batch_size * h_q_count, num_q_sb, 4}, Q_nhd.options().dtype(torch::kInt32));
        stats_full_ptr = stats.data_ptr<int32_t>();
    } else {
        stats = torch::empty({0}, Q_nhd.options().dtype(torch::kInt32));
    }

    const int64_t lse_seq_len = out_seq_len + ((aux_base_ptr != nullptr) ? aux_seq_len : 0);
    torch::Tensor lse;
    float* lse_base_ptr = nullptr;
    if (emit_lse && lse_seq_len > 0) {
        lse = torch::empty({batch_size, h_q_count, lse_seq_len}, Q_nhd.options().dtype(torch::kFloat32));
        lse_base_ptr = lse.data_ptr<float>();
    } else {
        lse = torch::empty({0}, Q_nhd.options().dtype(torch::kFloat32));
    }

    // 7. Execute forward pipeline across `kv_chunk` GQA head groups.
    for (int64_t h_kv_s = 0; h_kv_s < h_kv_count; h_kv_s += kv_chunk) {
        int64_t cur_kv = std::min(kv_chunk, h_kv_count - h_kv_s);
        int64_t h_q_s  = h_kv_s * gqa_ratio;
        int64_t cur_q  = cur_kv * gqa_ratio;

        const void* q_chunk_ptr = q_base_ptr + (h_q_s * head_dim) * elem_bytes;
        const void* k_chunk_ptr = k_base_ptr + (h_kv_s * head_dim) * elem_bytes;
        const void* v_chunk_ptr = v_base_ptr + (h_kv_s * head_dim) * elem_bytes;
        void* out_chunk_ptr     = out_base_ptr + (h_q_s * head_dim) * out_elem_bytes;
        void* aux_chunk_ptr     = (aux_base_ptr != nullptr) ? (aux_base_ptr + (h_q_s * head_dim) * out_elem_bytes) : nullptr;
        float* lse_chunk_ptr    = (lse_base_ptr != nullptr) ? (lse_base_ptr + h_q_s * lse_seq_len) : nullptr;
        float* sc_pri_chunk_ptr = (scale_pri_base_ptr != nullptr) ? (scale_pri_base_ptr + h_q_s) : nullptr;
        float* sc_aux_chunk_ptr = (scale_aux_base_ptr != nullptr) ? (scale_aux_base_ptr + h_q_s) : nullptr;
        const void* gate_chunk  = (gate_base_ptr != nullptr)
            ? (gate_base_ptr + ((gate_mode == 2) ? (h_q_s * head_dim) : h_q_s) * elem_bytes)
            : nullptr;

        float* mu_chunk_ptr  = precomputed_stats ? (g_ws.mu_K.data_ptr<float>() + h_kv_s * head_dim) : g_ws.mu_K.data_ptr<float>();
        float* vs_chunk_ptr  = precomputed_stats ? (g_ws.v_scale.data_ptr<float>() + h_kv_s * head_dim) : g_ws.v_scale.data_ptr<float>();
        int64_t stats_stride = precomputed_stats ? h_kv_count : cur_kv;

        int64_t h_qr_start  = (h_q_rope_count > 1)  ? h_q_s  : 0;
        int64_t h_kvr_start = (h_kv_rope_count > 1) ? h_kv_s : 0;

        launch_ray_attn_nhd_forward(
            reinterpret_cast<void*>(stream),
            scalar_code,
            static_cast<int>(head_dim),
            q_chunk_ptr,
            k_chunk_ptr,
            v_chunk_ptr,
            csq_ptr,
            csk_ptr,
            gate_chunk,
            need_brick_lut ? brick_to_seq.data_ptr<int32_t>() : nullptr,
            need_brick_lut ? brick_valid_count.data_ptr<int32_t>() : nullptr,
            need_brick_lut ? brick_coords.data_ptr<int32_t>() : nullptr,
            mu_chunk_ptr,
            vs_chunk_ptr,
            g_ws.Q_int8.data_ptr<int8_t>(),
            g_ws.Q_scale.data_ptr<float>(),
            g_ws.K_int8.data_ptr<int8_t>(),
            g_ws.K_scale.data_ptr<float>(),
            g_ws.V_fp8_T.data_ptr<uint8_t>(),
            dense_mode ? nullptr : g_ws.Q_bar.data_ptr(),
            dense_mode ? nullptr : g_ws.K_bar.data_ptr(),
            dense_mode ? nullptr : g_ws.K_mp_int8.data_ptr<int8_t>(),
            dense_mode ? nullptr : g_ws.V_mp_fp8.data_ptr<uint8_t>(),
            dense_mode ? nullptr : g_ws.mp_meta.data_ptr<float>(),
            dense_mode ? nullptr : g_ws.S_coarse.data_ptr<float>(),
            dense_mode ? nullptr : g_ws.head_importance.data_ptr<float>(),
            need_brick_lut ? g_ws.active_indices.data_ptr<int32_t>() : nullptr,
            dense_mode ? nullptr : g_ws.skipped_indices.data_ptr<int32_t>(),
            need_brick_lut ? g_ws.brick_counts.data_ptr<int32_t>() : nullptr,
            stats_full_ptr,
            out_chunk_ptr,
            aux_chunk_ptr,
            lse_chunk_ptr,
            eff_scale,
            batch_size,
            seq_len,
            out_seq_len,
            aux_seq_len,
            cur_q,
            h_q_count,
            cur_kv,
            h_kv_count,
            stats_stride,
            num_q_sb,
            q_win_sb,
            num_kv_bricks,
            num_macro_groups,
            mp_stride_bricks,
            active_stride,
            skipped_stride,
            dense_mode,
            use_multipole,
            use_macro,
            static_cast<int>(mid_mp_slabs),
            eff_smooth_k,
            precomputed_stats,
            (causal_span != 0) ? false : adaptive_heads,
            static_cast<int>(radius_t),
            static_cast<int>(radius_h),
            static_cast<int>(radius_w),
            static_cast<float>(sem_margin),
            static_cast<int>(max_active_bricks),
            keep_temporal_anchors,
            rope_mode,
            b_rope_count,
            rope_seq_offset,
            rope_seq_len,
            h_q_rope_count,
            h_qr_start,
            h_kv_rope_count,
            h_kvr_start,
            gate_mode,
            static_cast<int32_t>(causal_span),
            static_cast<int32_t>(causal_prefix),
            static_cast<int32_t>(causal_vid_end),
            eff_quant_mode,
            sc_pri_chunk_ptr,
            sc_aux_chunk_ptr
        );
    }

    // Release multi-gigabyte scratch arenas automatically after ultra-large one-off calls (`>= 16.7M` head-tokens).
    if (total_q_toks >= 16777216) {
        g_ws.release();
    }
    g_ws.last_lse = lse;

    std::vector<torch::Tensor> res = {output_nhd, stats};
    if (return_lse) {
        res.push_back(lse);
    }
    if (return_fp8) {
        res.push_back(out_scale_pri);
        if (aux_seq_len > 0) {
            res.push_back(out_scale_aux);
        }
    }
    return res;
}

inline std::vector<torch::Tensor> ray_attn_nhd_forward(
    torch::Tensor Q_nhd,
    torch::Tensor K_nhd,
    torch::Tensor V_nhd,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    int64_t radius_t = 1,
    int64_t radius_h = 1,
    int64_t radius_w = 1,
    double sem_margin = 1.5,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = true,
    bool return_stats = false,
    bool adaptive_heads = true,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 0,
    int64_t rope_seq_offset = 0,
    c10::optional<torch::Tensor> gate_logits = c10::nullopt,
    int64_t mid_mp_slabs = 4,
    int64_t q_win_sb = 128,
    bool return_lse = false,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool qk_fp8 = false,
    bool return_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    c10::optional<torch::Tensor> token_causal_qk = c10::nullopt,
    bool is_varlen = false,
    bool pv_fp4 = false,
    bool nvfp4 = false)
{
    TORCH_CHECK(Q_nhd.is_cuda() && K_nhd.is_cuda() && V_nhd.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(Q_nhd.dim() == 4 && K_nhd.dim() == 4 && V_nhd.dim() == 4, "Q, K, V must be 4D NHD [B, S, H, D]");
    const int64_t head_dim = Q_nhd.size(3);
    TORCH_CHECK(is_supported_fwd_head_dim(head_dim) && K_nhd.size(3) == head_dim && V_nhd.size(3) == head_dim,
                "Ray Attention Brick-MMA requires head_dim in {64, 96, 128, 256}");
    TORCH_CHECK(Q_nhd.scalar_type() == K_nhd.scalar_type() && Q_nhd.scalar_type() == V_nhd.scalar_type(),
                "Q, K, V must share dtype (FP16 or BF16)");
    TORCH_CHECK(Q_nhd.scalar_type() == torch::kFloat16 || Q_nhd.scalar_type() == torch::kBFloat16,
                "Ray Attention requires torch.float16 or torch.bfloat16 inputs");

    const bool any_grad = at::GradMode::is_enabled() && (
        Q_nhd.requires_grad() || K_nhd.requires_grad() || V_nhd.requires_grad() ||
        (gate_logits.has_value() && gate_logits->defined() && gate_logits->requires_grad()));
    TORCH_CHECK(!(return_fp8 && any_grad), "return_fp8 is an inference epilogue; disable autograd or set return_fp8=False");
    const bool emit_lse = return_lse || any_grad;

    c10::cuda::CUDAGuard device_guard(Q_nhd.device());
    ActiveWorkspaceScope _ws_scope(Q_nhd.device());
    auto& g_ws = active_ws();
    if (!Q_nhd.is_contiguous()) Q_nhd = Q_nhd.contiguous();
    if (!K_nhd.is_contiguous()) K_nhd = K_nhd.contiguous();
    if (!V_nhd.is_contiguous()) V_nhd = V_nhd.contiguous();

    TORCH_CHECK(K_nhd.size(1) == Q_nhd.size(1) && V_nhd.size(1) == Q_nhd.size(1),
                "Ray Attention self-attention requires S_q == S_k");
    TORCH_CHECK(Q_nhd.size(2) % K_nhd.size(2) == 0, "H_q must be divisible by H_kv");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_nhd.device().index()).stream();
    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, Q_nhd.device(), Q_nhd.size(0), Q_nhd.size(1),
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        causal_span, causal_prefix, causal_vid_end,
        eff_span, eff_pref, eff_vend
    );

    return run_ray_attn_core(
        Q_nhd, K_nhd, V_nhd,
        brick_to_seq, brick_valid_count, brick_coords,
        cos_sin_q, cos_sin_k, gate_logits,
        static_cast<int>(rope_mode), rope_seq_offset,
        /*precomputed_stats=*/false, adaptive_heads,
        sm_scale, dense_mode, use_multipole, smooth_k,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, return_stats,
        mid_mp_slabs, q_win_sb,
        torch::Tensor(), torch::Tensor(), emit_lse, return_lse,
        eff_span, eff_pref, eff_vend,
        qk_fp8, return_fp8, pv_fp4, nvfp4
    );
}

// Fused full-row `[H*D]` RMSNorm + 3D RoPE + Ray Attention + optional per-head gate
// (used by LTX-Video / LTX-2.5 and Wan 2.1 / 2.2).
inline std::vector<torch::Tensor> ray_attn_ltx_fused_forward(
    torch::Tensor Q_nhd,
    torch::Tensor K_nhd,
    torch::Tensor V_nhd,
    torch::Tensor wq,
    torch::Tensor wk,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 1,
    int64_t rope_seq_offset = 0,
    double eps = 1e-5,
    c10::optional<torch::Tensor> gate_logits = c10::nullopt,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    bool adaptive_heads = true,
    int64_t radius_t = 1,
    int64_t radius_h = 1,
    int64_t radius_w = 1,
    double sem_margin = 1.5,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = true,
    bool return_stats = false,
    int64_t mid_mp_slabs = 4,
    int64_t q_win_sb = 128,
    bool return_lse = false,
    bool allow_inplace = true,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool qk_fp8 = false,
    bool return_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    c10::optional<torch::Tensor> token_causal_qk = c10::nullopt,
    bool is_varlen = false,
    bool pv_fp4 = false,
    bool nvfp4 = false)
{
    TORCH_CHECK(Q_nhd.is_cuda() && K_nhd.is_cuda() && V_nhd.is_cuda(), "Q, K, V must be CUDA tensors");
    const int64_t head_dim = Q_nhd.size(3);
    TORCH_CHECK(Q_nhd.dim() == 4 && K_nhd.dim() == 4 && V_nhd.dim() == 4 &&
                is_supported_fwd_head_dim(head_dim),
                "Expected [B, S, H, 64|96|128|256] Q, K, V");
    TORCH_CHECK(Q_nhd.scalar_type() == torch::kFloat16 || Q_nhd.scalar_type() == torch::kBFloat16,
                "Ray Attention requires FP16 or BF16");

    const bool any_grad = at::GradMode::is_enabled() && (
        Q_nhd.requires_grad() || K_nhd.requires_grad() || V_nhd.requires_grad() ||
        wq.requires_grad() || wk.requires_grad() ||
        (gate_logits.has_value() && gate_logits->defined() && gate_logits->requires_grad()));
    TORCH_CHECK(!(return_fp8 && any_grad), "return_fp8 is an inference epilogue; disable autograd or set return_fp8=False");
    const bool emit_lse = return_lse || any_grad;

    c10::cuda::CUDAGuard device_guard(Q_nhd.device());
    ActiveWorkspaceScope _ws_scope(Q_nhd.device());
    auto& g_ws = active_ws();
    if (!Q_nhd.is_contiguous()) Q_nhd = Q_nhd.contiguous();
    if (!K_nhd.is_contiguous()) K_nhd = K_nhd.contiguous();
    if (!V_nhd.is_contiguous()) V_nhd = V_nhd.contiguous();

    torch::Tensor wq_c = wq.to(Q_nhd.device(), Q_nhd.scalar_type());
    torch::Tensor wk_c = wk.to(K_nhd.device(), K_nhd.scalar_type());
    if (!wq_c.is_contiguous()) wq_c = wq_c.contiguous();
    if (!wk_c.is_contiguous()) wk_c = wk_c.contiguous();

    const int64_t batch_size = Q_nhd.size(0);
    const int64_t seq_len    = Q_nhd.size(1);
    const int64_t h_q_count  = Q_nhd.size(2);
    const int64_t h_kv_count = K_nhd.size(2);
    const int64_t max_heads  = max_full_row_rmsnorm_heads(head_dim);
    TORCH_CHECK(h_q_count <= max_heads && h_kv_count <= max_heads, "Fused RMSNorm+RoPE exceeded max head count");

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = seq_len;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;

    int eff_rope_mode = static_cast<int>(rope_mode);
    int csq_type = 2;
    int csk_type = 2;
    if (eff_rope_mode != 0 && cos_sin_q.has_value() && cos_sin_q->defined()) {
        csq_c = *cos_sin_q;
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        csq_type       = get_dtype_code_3way(csq_c.scalar_type());
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);
        if (cos_sin_k.has_value() && cos_sin_k->defined()) {
            csk_c = *cos_sin_k;
            if (!csk_c.is_contiguous()) csk_c = csk_c.contiguous();
            csk_type        = get_dtype_code_3way(csk_c.scalar_type());
            csk_ptr         = csk_c.data_ptr();
            h_kv_rope_count = csk_c.size(2);
        } else {
            csk_type        = csq_type;
            csk_ptr         = csq_ptr;
            h_kv_rope_count = h_q_rope_count;
        }
    } else {
        eff_rope_mode = 0;
    }

    auto f32_opts = torch::TensorOptions().device(Q_nhd.device()).dtype(torch::kFloat32);
    RayAttnWorkspace::ensure_cap(g_ws.mu_K,    3 * batch_size * h_kv_count * head_dim, f32_opts);
    RayAttnWorkspace::ensure_cap(g_ws.v_scale, batch_size * h_kv_count * head_dim, f32_opts);

    torch::Tensor q_post = Q_nhd;
    torch::Tensor k_post = K_nhd;
    // Route normalized/rotated Q and K into scratch buffers whenever `LSE` is emitted
    // (autograd backward saves raw un-normalized `Q_nhd, K_nhd`) or `allow_inplace=False`.
    if (emit_lse || !allow_inplace) {
        auto q_opts = torch::TensorOptions().device(Q_nhd.device()).dtype(Q_nhd.scalar_type());
        RayAttnWorkspace::ensure_cap(g_ws.joint_Q, batch_size * seq_len * h_q_count  * head_dim, q_opts);
        RayAttnWorkspace::ensure_cap(g_ws.joint_K, batch_size * seq_len * h_kv_count * head_dim, q_opts);
        q_post = g_ws.joint_Q.narrow(0, 0, batch_size * seq_len * h_q_count  * head_dim).view({batch_size, seq_len, h_q_count,  head_dim});
        k_post = g_ws.joint_K.narrow(0, 0, batch_size * seq_len * h_kv_count * head_dim).view({batch_size, seq_len, h_kv_count, head_dim});
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_nhd.device().index()).stream();
    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, Q_nhd.device(), batch_size, seq_len,
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        causal_span, causal_prefix, causal_vid_end,
        eff_span, eff_pref, eff_vend
    );

    const bool eff_smooth_k = (eff_span != 0) ? false : smooth_k;
    int scalar_code = (Q_nhd.scalar_type() == torch::kFloat16) ? 0 : 1;

    launch_fused_rmsnorm_rope_qk_stats(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        Q_nhd.data_ptr(),
        K_nhd.data_ptr(),
        V_nhd.data_ptr(),
        wq_c.data_ptr(),
        wk_c.data_ptr(),
        csq_ptr,
        csk_ptr,
        csq_type,
        csk_type,
        q_post.data_ptr(),
        k_post.data_ptr(),
        g_ws.mu_K.data_ptr<float>(),
        g_ws.v_scale.data_ptr<float>(),
        static_cast<float>(eps),
        batch_size,
        seq_len,
        h_q_count,
        h_kv_count,
        eff_rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_q_rope_count,
        h_kv_rope_count,
        eff_smooth_k
    );

    return run_ray_attn_core(
        q_post, k_post, V_nhd,
        brick_to_seq, brick_valid_count, brick_coords,
        /*cos_sin_q=*/c10::nullopt, /*cos_sin_k=*/c10::nullopt, gate_logits,
        /*rope_mode=*/0, /*rope_seq_offset=*/0,
        /*precomputed_stats=*/true, adaptive_heads,
        sm_scale, dense_mode, use_multipole, eff_smooth_k,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, return_stats,
        mid_mp_slabs, q_win_sb,
        torch::Tensor(), torch::Tensor(), emit_lse, return_lse,
        eff_span, eff_pref, eff_vend,
        qk_fp8, return_fp8, pv_fp4, nvfp4
    );
}

// Standalone zero-allocation in-place full-row `[H*D]` RMSNorm + RoPE helper
// (used when decomposing `GuideAttentionMask` into video + guide LSE sub-terms).
inline void ray_attn_ltx_rmsnorm_rope_inplace(
    torch::Tensor Q_nhd,
    torch::Tensor K_nhd,
    torch::Tensor wq,
    torch::Tensor wk,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 1,
    int64_t rope_seq_offset = 0,
    double eps = 1e-5)
{
    TORCH_CHECK(Q_nhd.is_cuda() && K_nhd.is_cuda(), "Q and K must be CUDA tensors");
    TORCH_CHECK(Q_nhd.dim() == 4 && K_nhd.dim() == 4, "Q and K must be 4D NHD [B, S, H, D]");
    TORCH_CHECK(Q_nhd.is_contiguous() && K_nhd.is_contiguous(), "Q and K must be contiguous for in-place RMSNorm+RoPE");
    const int64_t head_dim = Q_nhd.size(3);
    TORCH_CHECK(is_supported_fwd_head_dim(head_dim) && K_nhd.size(3) == head_dim &&
                Q_nhd.size(0) == K_nhd.size(0) && Q_nhd.size(1) == K_nhd.size(1),
                "Expected matching [B, S, H, 64|96|128|256] Q and K");
    TORCH_CHECK(Q_nhd.scalar_type() == K_nhd.scalar_type() &&
                (Q_nhd.scalar_type() == torch::kFloat16 || Q_nhd.scalar_type() == torch::kBFloat16),
                "Ray Attention requires FP16 or BF16");

    c10::cuda::CUDAGuard device_guard(Q_nhd.device());
    torch::Tensor wq_c = wq.to(Q_nhd.device(), Q_nhd.scalar_type());
    torch::Tensor wk_c = wk.to(K_nhd.device(), K_nhd.scalar_type());
    if (!wq_c.is_contiguous()) wq_c = wq_c.contiguous();
    if (!wk_c.is_contiguous()) wk_c = wk_c.contiguous();

    const int64_t batch_size = Q_nhd.size(0);
    const int64_t seq_len    = Q_nhd.size(1);
    const int64_t h_q_count  = Q_nhd.size(2);
    const int64_t h_kv_count = K_nhd.size(2);
    const int64_t max_heads  = max_full_row_rmsnorm_heads(head_dim);
    TORCH_CHECK(h_q_count <= max_heads && h_kv_count <= max_heads, "Fused RMSNorm+RoPE exceeded max head count");

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = seq_len;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;

    int eff_rope_mode = static_cast<int>(rope_mode);
    int csq_type = 2;
    int csk_type = 2;
    if (eff_rope_mode != 0 && cos_sin_q.has_value() && cos_sin_q->defined()) {
        csq_c = *cos_sin_q;
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        csq_type       = get_dtype_code_3way(csq_c.scalar_type());
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);
        if (cos_sin_k.has_value() && cos_sin_k->defined()) {
            csk_c = *cos_sin_k;
            if (!csk_c.is_contiguous()) csk_c = csk_c.contiguous();
            csk_type        = get_dtype_code_3way(csk_c.scalar_type());
            csk_ptr         = csk_c.data_ptr();
            h_kv_rope_count = csk_c.size(2);
        } else {
            csk_type        = csq_type;
            csk_ptr         = csq_ptr;
            h_kv_rope_count = h_q_rope_count;
        }
    } else {
        eff_rope_mode = 0;
    }

    int scalar_code = (Q_nhd.scalar_type() == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_nhd.device().index()).stream();

    launch_fused_rmsnorm_rope_qk_stats(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        Q_nhd.data_ptr(),
        K_nhd.data_ptr(),
        /*V_in=*/nullptr,
        wq_c.data_ptr(),
        wk_c.data_ptr(),
        csq_ptr,
        csk_ptr,
        csq_type,
        csk_type,
        Q_nhd.data_ptr(),
        K_nhd.data_ptr(),
        /*mu_K=*/nullptr,
        /*v_scale=*/nullptr,
        static_cast<float>(eps),
        batch_size,
        seq_len,
        h_q_count,
        h_kv_count,
        eff_rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_q_rope_count,
        h_kv_rope_count,
        /*smooth_k=*/false
    );
}

// Fused Dual-Stream MMDiT `[Img, Txt]` Forward (SD 3.5, FLUX, Qwen-Image 1.0):
//   Packs strided/contiguous `(Q_img, Q_txt)` into `g_ws.joint_Q/K/V` with fused
//   per-head FP32 RMSNorm + RoPE + Q40.23 stats, then scatters `out_img` and
//   `out_txt` directly into separate output tensors with zero post-attention split.
inline std::vector<torch::Tensor> ray_attn_mmdit_joint_forward(
    torch::Tensor Q_img,
    torch::Tensor K_img,
    torch::Tensor V_img,
    torch::Tensor Q_txt,
    torch::Tensor K_txt,
    torch::Tensor V_txt,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    int64_t head_dim,
    c10::optional<torch::Tensor> wq_img = c10::nullopt,
    c10::optional<torch::Tensor> wk_img = c10::nullopt,
    c10::optional<torch::Tensor> wq_txt = c10::nullopt,
    c10::optional<torch::Tensor> wk_txt = c10::nullopt,
    double eps = 1e-6,
    bool need_txt_out = true,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 0,
    int64_t rope_seq_offset = 0,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    bool adaptive_heads = true,
    int64_t radius_t = 0,
    int64_t radius_h = 2,
    int64_t radius_w = 2,
    double sem_margin = 1.4,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = false,
    bool return_stats = false,
    int64_t mid_mp_slabs = 0,
    int64_t q_win_sb = 128,
    bool return_lse = false,
    bool qk_fp8 = false,
    bool return_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    bool pv_fp4 = false,
    bool nvfp4 = false)
{
    TORCH_CHECK(is_supported_fwd_head_dim(head_dim), "MMDiT joint forward requires head_dim in {64, 96, 128, 256}");
    TORCH_CHECK(Q_img.is_cuda() && Q_txt.is_cuda(), "Q_img and Q_txt must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(Q_img.device());
    ActiveWorkspaceScope _ws_scope(Q_img.device());
    auto& g_ws = active_ws();

    const bool any_grad = at::GradMode::is_enabled() && (
        Q_img.requires_grad() || K_img.requires_grad() || V_img.requires_grad() ||
        Q_txt.requires_grad() || K_txt.requires_grad() || V_txt.requires_grad() ||
        (wq_img.has_value() && wq_img->defined() && wq_img->requires_grad()) ||
        (wk_img.has_value() && wk_img->defined() && wk_img->requires_grad()) ||
        (wq_txt.has_value() && wq_txt->defined() && wq_txt->requires_grad()) ||
        (wk_txt.has_value() && wk_txt->defined() && wk_txt->requires_grad()));
    TORCH_CHECK(!(return_fp8 && any_grad), "return_fp8 is an inference epilogue; disable autograd or set return_fp8=False");
    const bool emit_lse = return_lse || any_grad;

    auto dt = Q_img.scalar_type();
    TORCH_CHECK(dt == torch::kFloat16 || dt == torch::kBFloat16, "Expected FP16 or BF16");

    torch::Tensor qi = prepare_nhd_view(Q_img, head_dim);
    torch::Tensor ki = prepare_nhd_view(K_img, head_dim);
    torch::Tensor vi = prepare_nhd_view(V_img, head_dim);
    torch::Tensor qt = prepare_nhd_view(Q_txt, head_dim);
    torch::Tensor kt = prepare_nhd_view(K_txt, head_dim);
    torch::Tensor vt = prepare_nhd_view(V_txt, head_dim);

    const int64_t batch_size = qi.size(0);
    const int64_t s_img      = qi.size(1);
    const int64_t s_txt      = qt.size(1);
    const int64_t s_tot      = s_img + s_txt;
    const int64_t h_q_count  = qi.size(2);
    const int64_t h_kv_count = ki.size(2);

    auto prep_w = [&](const c10::optional<torch::Tensor>& w_opt, int64_t h_cnt, torch::Tensor& holder, bool& per_head) -> const void* {
        per_head = false;
        if (!w_opt.has_value() || !w_opt->defined() || w_opt->numel() == 0) return nullptr;
        holder = *w_opt;
        if (holder.scalar_type() != torch::kFloat32 || holder.device() != qi.device()) {
            holder = holder.to(qi.device(), torch::kFloat32);
        }
        if (!holder.is_contiguous()) holder = holder.contiguous();
        int64_t n = holder.numel();
        TORCH_CHECK(n == head_dim || n == h_cnt * head_dim, "RMSNorm weight must have numel == D or H * D");
        per_head = (n == h_cnt * head_dim);
        return holder.data_ptr();
    };

    torch::Tensor wqi_c, wki_c, wqt_c, wkt_c;
    bool wqi_ph = false, wki_ph = false, wqt_ph = false, wkt_ph = false;
    const void* wqi_ptr = prep_w(wq_img, h_q_count,  wqi_c, wqi_ph);
    const void* wki_ptr = prep_w(wk_img, h_kv_count, wki_c, wki_ph);
    const void* wqt_ptr = prep_w(wq_txt, h_q_count,  wqt_c, wqt_ph);
    const void* wkt_ptr = prep_w(wk_txt, h_kv_count, wkt_c, wkt_ph);

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = s_tot;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;

    int eff_rope_mode = static_cast<int>(rope_mode);
    if (eff_rope_mode != 0 && cos_sin_q.has_value() && cos_sin_q->defined()) {
        csq_c = *cos_sin_q;
        if (csq_c.scalar_type() != torch::kFloat32) csq_c = csq_c.to(torch::kFloat32);
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);
        if (cos_sin_k.has_value() && cos_sin_k->defined()) {
            csk_c = *cos_sin_k;
            if (csk_c.scalar_type() != torch::kFloat32) csk_c = csk_c.to(torch::kFloat32);
            if (!csk_c.is_contiguous()) csk_c = csk_c.contiguous();
            csk_ptr         = csk_c.data_ptr();
            h_kv_rope_count = csk_c.size(2);
        } else {
            csk_ptr         = csq_ptr;
            h_kv_rope_count = h_q_rope_count;
        }
    } else {
        eff_rope_mode = 0;
    }

    auto q_opts   = torch::TensorOptions().device(qi.device()).dtype(dt);
    auto f32_opts = torch::TensorOptions().device(qi.device()).dtype(torch::kFloat32);
    RayAttnWorkspace::ensure_cap(g_ws.joint_Q, batch_size * s_tot * h_q_count  * head_dim, q_opts);
    RayAttnWorkspace::ensure_cap(g_ws.joint_K, batch_size * s_tot * h_kv_count * head_dim, q_opts);
    RayAttnWorkspace::ensure_cap(g_ws.joint_V, batch_size * s_tot * h_kv_count * head_dim, q_opts);
    RayAttnWorkspace::ensure_cap(g_ws.mu_K,    3 * batch_size * h_kv_count * head_dim, f32_opts);
    RayAttnWorkspace::ensure_cap(g_ws.v_scale, batch_size * h_kv_count * head_dim, f32_opts);

    torch::Tensor jq = g_ws.joint_Q.narrow(0, 0, batch_size * s_tot * h_q_count  * head_dim).view({batch_size, s_tot, h_q_count,  head_dim});
    torch::Tensor jk = g_ws.joint_K.narrow(0, 0, batch_size * s_tot * h_kv_count * head_dim).view({batch_size, s_tot, h_kv_count, head_dim});
    torch::Tensor jv = g_ws.joint_V.narrow(0, 0, batch_size * s_tot * h_kv_count * head_dim).view({batch_size, s_tot, h_kv_count, head_dim});

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qi.device().index()).stream();
    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, qi.device(), batch_size, s_tot,
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, /*token_causal_qk=*/c10::nullopt, /*is_varlen=*/false,
        /*in_causal_span=*/0, /*in_causal_prefix=*/0, /*in_causal_vid_end=*/0,
        eff_span, eff_pref, eff_vend
    );
    const bool eff_smooth_k = (eff_span != 0) ? false : smooth_k;

    launch_fused_mmdit_qkv_pack_stats(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        qi.data_ptr(), qi.stride(0), qi.stride(1),
        ki.data_ptr(), ki.stride(0), ki.stride(1),
        vi.data_ptr(), vi.stride(0), vi.stride(1),
        qt.data_ptr(), qt.stride(0), qt.stride(1),
        kt.data_ptr(), kt.stride(0), kt.stride(1),
        vt.data_ptr(), vt.stride(0), vt.stride(1),
        wqi_ptr, wqi_ph,
        wki_ptr, wki_ph,
        wqt_ptr, wqt_ph,
        wkt_ptr, wkt_ph,
        csq_ptr,
        csk_ptr,
        jq.data_ptr(),
        jk.data_ptr(),
        jv.data_ptr(),
        g_ws.mu_K.data_ptr<float>(),
        g_ws.v_scale.data_ptr<float>(),
        static_cast<float>(eps),
        batch_size,
        s_img,
        s_txt,
        h_q_count,
        h_kv_count,
        eff_rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_q_rope_count,
        h_kv_rope_count,
        eff_smooth_k
    );

    auto out_opts = return_fp8
        ? torch::TensorOptions().device(qi.device()).dtype(torch::kFloat8_e4m3fn)
        : q_opts;
    auto out_img = torch::empty({batch_size, s_img, h_q_count, head_dim}, out_opts);
    auto out_txt = need_txt_out
        ? torch::empty({batch_size, s_txt, h_q_count, head_dim}, out_opts)
        : torch::empty({0}, out_opts);

    auto core_res = run_ray_attn_core(
        jq, jk, jv,
        brick_to_seq, brick_valid_count, brick_coords,
        /*cos_sin_q=*/c10::nullopt, /*cos_sin_k=*/c10::nullopt, /*gate_logits=*/c10::nullopt,
        /*rope_mode=*/0, /*rope_seq_offset=*/0,
        /*precomputed_stats=*/true, adaptive_heads,
        sm_scale, dense_mode, use_multipole, eff_smooth_k,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, return_stats,
        mid_mp_slabs, q_win_sb,
        out_img, out_txt, emit_lse, return_lse,
        eff_span, eff_pref, eff_vend,
        qk_fp8, return_fp8, pv_fp4, nvfp4
    );

    std::vector<torch::Tensor> mmdit_res = {out_img, out_txt, core_res[1]};
    size_t idx_next = 2;
    if (return_lse) {
        mmdit_res.push_back(core_res[idx_next++]);
    }
    if (return_fp8) {
        mmdit_res.push_back(core_res[idx_next++]); // out_scale_pri
        if (need_txt_out && idx_next < core_res.size()) {
            mmdit_res.push_back(core_res[idx_next++]);
        } else {
            mmdit_res.push_back(torch::empty({0}, f32_opts));
        }
    }
    return mmdit_res;
}

// Fused Single-Stream DiT Forward (FLUX.2 / Klein single-stream, Krea 2, Z-Image, Qwen-Image 2.1):
//   Accepts contiguous or strided `[B, S, H*D]` / `[B, S, H, D]` Q, K, V slices directly
//   from fused linear projections and fuses per-head QKNorm + RoPE + GQA + sigmoid gate.
inline std::vector<torch::Tensor> ray_attn_single_stream_fused_forward(
    torch::Tensor Q_in,
    torch::Tensor K_in,
    torch::Tensor V_in,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    int64_t head_dim,
    c10::optional<torch::Tensor> wq = c10::nullopt,
    c10::optional<torch::Tensor> wk = c10::nullopt,
    double eps = 1e-5,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 2,
    int64_t rope_seq_offset = 0,
    c10::optional<torch::Tensor> gate_logits = c10::nullopt,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    bool adaptive_heads = true,
    int64_t radius_t = 0,
    int64_t radius_h = 2,
    int64_t radius_w = 2,
    double sem_margin = 1.4,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = false,
    bool return_stats = false,
    int64_t mid_mp_slabs = 0,
    int64_t q_win_sb = 128,
    bool return_lse = false,
    bool allow_inplace = true,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool qk_fp8 = false,
    bool return_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    c10::optional<torch::Tensor> token_causal_qk = c10::nullopt,
    bool is_varlen = false,
    bool pv_fp4 = false,
    bool nvfp4 = false)
{
    TORCH_CHECK(is_supported_fwd_head_dim(head_dim), "Single-stream fused forward requires head_dim in {64, 96, 128, 256}");
    TORCH_CHECK(Q_in.is_cuda() && K_in.is_cuda() && V_in.is_cuda(), "Q_in, K_in, V_in must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(Q_in.device());
    ActiveWorkspaceScope _ws_scope(Q_in.device());
    auto& g_ws = active_ws();

    auto dt = Q_in.scalar_type();
    TORCH_CHECK(dt == torch::kFloat16 || dt == torch::kBFloat16, "Expected FP16 or BF16");

    const bool any_grad = at::GradMode::is_enabled() && (
        Q_in.requires_grad() || K_in.requires_grad() || V_in.requires_grad() ||
        (wq.has_value() && wq->defined() && wq->requires_grad()) ||
        (wk.has_value() && wk->defined() && wk->requires_grad()) ||
        (gate_logits.has_value() && gate_logits->defined() && gate_logits->requires_grad()));
    TORCH_CHECK(!(return_fp8 && any_grad), "return_fp8 is an inference epilogue; disable autograd or set return_fp8=False");
    const bool emit_lse = return_lse || any_grad;

    torch::Tensor qi = prepare_nhd_view(Q_in, head_dim);
    torch::Tensor ki = prepare_nhd_view(K_in, head_dim);
    torch::Tensor vi = prepare_nhd_view(V_in, head_dim);

    const int64_t batch_size = qi.size(0);
    const int64_t s_tot      = qi.size(1);
    const int64_t h_q_count  = qi.size(2);
    const int64_t h_kv_count = ki.size(2);

    // Mutate `qi, ki` in-place only when eager inference (`!emit_lse && allow_inplace`)
    // passes already-contiguous tensors; otherwise stream strided inputs into `g_ws.joint_*`.
    const bool can_inplace = !emit_lse && allow_inplace && qi.is_contiguous() && ki.is_contiguous() && vi.is_contiguous();
    torch::Tensor jq, jk, jv;
    if (can_inplace) {
        jq = qi;
        jk = ki;
        jv = vi;
    } else {
        auto q_opts = torch::TensorOptions().device(qi.device()).dtype(dt);
        RayAttnWorkspace::ensure_cap(g_ws.joint_Q, batch_size * s_tot * h_q_count  * head_dim, q_opts);
        RayAttnWorkspace::ensure_cap(g_ws.joint_K, batch_size * s_tot * h_kv_count * head_dim, q_opts);
        RayAttnWorkspace::ensure_cap(g_ws.joint_V, batch_size * s_tot * h_kv_count * head_dim, q_opts);
        jq = g_ws.joint_Q.narrow(0, 0, batch_size * s_tot * h_q_count  * head_dim).view({batch_size, s_tot, h_q_count,  head_dim});
        jk = g_ws.joint_K.narrow(0, 0, batch_size * s_tot * h_kv_count * head_dim).view({batch_size, s_tot, h_kv_count, head_dim});
        jv = g_ws.joint_V.narrow(0, 0, batch_size * s_tot * h_kv_count * head_dim).view({batch_size, s_tot, h_kv_count, head_dim});
    }

    auto prep_w = [&](const c10::optional<torch::Tensor>& w_opt, int64_t h_cnt, torch::Tensor& holder, bool& per_head) -> const void* {
        per_head = false;
        if (!w_opt.has_value() || !w_opt->defined() || w_opt->numel() == 0) return nullptr;
        holder = *w_opt;
        if (holder.scalar_type() != torch::kFloat32 || holder.device() != qi.device()) {
            holder = holder.to(qi.device(), torch::kFloat32);
        }
        if (!holder.is_contiguous()) holder = holder.contiguous();
        int64_t n = holder.numel();
        TORCH_CHECK(n == head_dim || n == h_cnt * head_dim, "RMSNorm weight must have numel == D or H * D");
        per_head = (n == h_cnt * head_dim);
        return holder.data_ptr();
    };

    torch::Tensor wq_c, wk_c;
    bool wq_ph = false, wk_ph = false;
    const void* wq_ptr = prep_w(wq, h_q_count,  wq_c, wq_ph);
    const void* wk_ptr = prep_w(wk, h_kv_count, wk_c, wk_ph);

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = s_tot;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;

    int eff_rope_mode = static_cast<int>(rope_mode);
    if (eff_rope_mode != 0 && cos_sin_q.has_value() && cos_sin_q->defined()) {
        csq_c = *cos_sin_q;
        if (csq_c.scalar_type() != torch::kFloat32) csq_c = csq_c.to(torch::kFloat32);
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);
        if (cos_sin_k.has_value() && cos_sin_k->defined()) {
            csk_c = *cos_sin_k;
            if (csk_c.scalar_type() != torch::kFloat32) csk_c = csk_c.to(torch::kFloat32);
            if (!csk_c.is_contiguous()) csk_c = csk_c.contiguous();
            csk_ptr         = csk_c.data_ptr();
            h_kv_rope_count = csk_c.size(2);
        } else {
            csk_ptr         = csq_ptr;
            h_kv_rope_count = h_q_rope_count;
        }
    } else {
        eff_rope_mode = 0;
    }

    auto f32_opts = torch::TensorOptions().device(qi.device()).dtype(torch::kFloat32);
    RayAttnWorkspace::ensure_cap(g_ws.mu_K,    3 * batch_size * h_kv_count * head_dim, f32_opts);
    RayAttnWorkspace::ensure_cap(g_ws.v_scale, batch_size * h_kv_count * head_dim, f32_opts);

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qi.device().index()).stream();
    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, qi.device(), batch_size, s_tot,
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        causal_span, causal_prefix, causal_vid_end,
        eff_span, eff_pref, eff_vend
    );
    const bool eff_smooth_k = (eff_span != 0) ? false : smooth_k;

    launch_fused_mmdit_qkv_pack_stats(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        qi.data_ptr(), qi.stride(0), qi.stride(1),
        ki.data_ptr(), ki.stride(0), ki.stride(1),
        vi.data_ptr(), vi.stride(0), vi.stride(1),
        /*Q_txt=*/nullptr, 0, 0,
        /*K_txt=*/nullptr, 0, 0,
        /*V_txt=*/nullptr, 0, 0,
        wq_ptr, wq_ph,
        wk_ptr, wk_ph,
        /*wq_txt=*/nullptr, false,
        /*wk_txt=*/nullptr, false,
        csq_ptr,
        csk_ptr,
        jq.data_ptr(),
        jk.data_ptr(),
        jv.data_ptr(),
        g_ws.mu_K.data_ptr<float>(),
        g_ws.v_scale.data_ptr<float>(),
        static_cast<float>(eps),
        batch_size,
        /*s_img=*/s_tot,
        /*s_txt=*/0,
        h_q_count,
        h_kv_count,
        eff_rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_q_rope_count,
        h_kv_rope_count,
        eff_smooth_k
    );

    return run_ray_attn_core(
        jq, jk, jv,
        brick_to_seq, brick_valid_count, brick_coords,
        /*cos_sin_q=*/c10::nullopt, /*cos_sin_k=*/c10::nullopt, gate_logits,
        /*rope_mode=*/0, /*rope_seq_offset=*/0,
        /*precomputed_stats=*/true, adaptive_heads,
        sm_scale, dense_mode, use_multipole, eff_smooth_k,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, return_stats,
        mid_mp_slabs, q_win_sb,
        torch::Tensor(), torch::Tensor(), emit_lse, return_lse,
        eff_span, eff_pref, eff_vend,
        qk_fp8, return_fp8, pv_fp4, nvfp4
    );
}

} // namespace host
} // namespace ray_attn
