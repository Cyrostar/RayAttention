#pragma once

// ============================================================================
// Constant-VRAM Out-of-Core Streaming Host Entrypoints (`RayStreamingSession`)
//
// Enables 100K - 300K+ token 3D video attention when full Q, K, V live in
// pinned CPU RAM (~1.1 GB peak GPU VRAM):
//   - Pass 1 (Global KV Stats):
//       Stream KV slabs over PCIe -> `stream_accum_kv_stats` -> `stream_finalize_kv_stats`
//       to obtain exact global `mu_K` and `v_scale`.
//   - Pass 2 (Global 2-Tier Multipole Summary):
//       Stream KV slabs -> `stream_ingest_kv_multipoles` -> `stream_build_macro_multipoles`
//       to populate compact GPU-resident `K_bar`, Tier-1 `(K_mp_int8, V_mp_fp8)`, and
//       Tier-2 Macro-Multipoles covering the entire timeline.
//   - Pass 3 (Windowed Halo + Global Multipole Attention):
//       For each query slab `Q_win` and local KV halo `K_halo, V_halo` (+ optional
//       `K_sun, V_sun` global sinks), `stream_attend_halo_window` evaluates local
//       fine bricks alongside global 2-Tier multipoles in bounded scratch VRAM.
// ============================================================================

#include "ray_attn_workspace.h"

namespace ray_attn {
namespace host {

inline void stream_accum_kv_stats(
    torch::Tensor K_slab,
    torch::Tensor V_slab,
    torch::Tensor k_sum_accum,
    torch::Tensor v_max_accum,
    bool smooth_k = true)
{
    TORCH_CHECK(K_slab.is_cuda() && V_slab.is_cuda(), "K_slab and V_slab must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(K_slab.device());
    if (!K_slab.is_contiguous()) K_slab = K_slab.contiguous();
    if (!V_slab.is_contiguous()) V_slab = V_slab.contiguous();

    int scalar_code = (K_slab.scalar_type() == torch::kFloat16) ? 0 : 1;
    int head_dim    = static_cast<int>(K_slab.size(3));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(K_slab.device().index()).stream();
    launch_accum_kv_slab_stats(
        reinterpret_cast<void*>(stream),
        scalar_code,
        head_dim,
        K_slab.data_ptr(),
        V_slab.data_ptr(),
        k_sum_accum.data_ptr<float>(),
        v_max_accum.data_ptr<float>(),
        K_slab.size(0),
        K_slab.size(1),
        K_slab.size(2),
        smooth_k
    );
}

inline void stream_finalize_kv_stats(
    torch::Tensor k_sum_accum,
    torch::Tensor v_max_accum,
    torch::Tensor mu_K,
    torch::Tensor v_scale,
    int64_t total_seq_len,
    bool smooth_k = true)
{
    TORCH_CHECK(k_sum_accum.is_cuda(), "k_sum_accum must be CUDA");
    c10::cuda::CUDAGuard device_guard(k_sum_accum.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(k_sum_accum.device().index()).stream();
    launch_finalize_kv_slab_stats(
        reinterpret_cast<void*>(stream),
        k_sum_accum.data_ptr<float>(),
        v_max_accum.data_ptr<float>(),
        mu_K.data_ptr<float>(),
        v_scale.data_ptr<float>(),
        total_seq_len,
        mu_K.numel(),
        smooth_k
    );
}

inline void stream_ingest_kv_multipoles(
    torch::Tensor K_slab,
    torch::Tensor V_slab,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor mu_K,
    torch::Tensor v_scale,
    torch::Tensor K_bar,
    torch::Tensor K_mp_int8,
    torch::Tensor V_mp_fp8,
    torch::Tensor mp_meta,
    double sm_scale,
    int64_t brk_start,
    int64_t brk_count,
    int64_t slab_seq_offset,
    int64_t mp_stride_bricks,
    bool qk_fp8 = false,
    bool pv_fp4 = false,
    bool nvfp4 = false)
{
    TORCH_CHECK(K_slab.is_cuda() && V_slab.is_cuda(), "K_slab and V_slab must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(K_slab.device());
    if (!K_slab.is_contiguous()) K_slab = K_slab.contiguous();
    if (!V_slab.is_contiguous()) V_slab = V_slab.contiguous();

    const int head_dim    = static_cast<int>(K_slab.size(3));
    const float eff_scale = (sm_scale > 0.0) ? static_cast<float>(sm_scale) : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    int scalar_code       = (K_slab.scalar_type() == torch::kFloat16) ? 0 : 1;
    int eff_quant_mode    = resolve_effective_quant_mode(K_slab.device(), qk_fp8, pv_fp4, nvfp4);
    cudaStream_t stream   = c10::cuda::getCurrentCUDAStream(K_slab.device().index()).stream();

    launch_ingest_kv_slab_multipoles(
        reinterpret_cast<void*>(stream),
        scalar_code,
        head_dim,
        K_slab.data_ptr(),
        V_slab.data_ptr(),
        brick_to_seq.data_ptr<int32_t>(),
        brick_valid_count.data_ptr<int32_t>(),
        mu_K.data_ptr<float>(),
        v_scale.data_ptr<float>(),
        K_bar.data_ptr(),
        K_mp_int8.data_ptr<int8_t>(),
        V_mp_fp8.data_ptr<uint8_t>(),
        mp_meta.data_ptr<float>(),
        eff_scale,
        K_slab.size(0),
        brk_start,
        brk_count,
        slab_seq_offset,
        K_slab.size(1),
        K_slab.size(2),
        brick_valid_count.size(0),
        mp_stride_bricks,
        eff_quant_mode
    );
}

inline void stream_build_macro_multipoles(
    torch::Tensor K_mp_int8,
    torch::Tensor V_mp_fp8,
    torch::Tensor mp_meta,
    int64_t total_hkv,
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks,
    bool qk_fp8 = false,
    bool pv_fp4 = false,
    bool nvfp4 = false)
{
    TORCH_CHECK(K_mp_int8.is_cuda(), "K_mp_int8 must be CUDA");
    c10::cuda::CUDAGuard device_guard(K_mp_int8.device());
    int head_dim       = static_cast<int>(K_mp_int8.size(-1));
    int eff_quant_mode = resolve_effective_quant_mode(K_mp_int8.device(), qk_fp8, pv_fp4, nvfp4);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(K_mp_int8.device().index()).stream();
    launch_build_macro_multipoles(
        reinterpret_cast<void*>(stream),
        head_dim,
        K_mp_int8.data_ptr<int8_t>(),
        V_mp_fp8.data_ptr<uint8_t>(),
        mp_meta.data_ptr<float>(),
        total_hkv,
        num_kv_bricks,
        num_macro_groups,
        mp_stride_bricks,
        eff_quant_mode
    );
}

inline torch::Tensor stream_attend_halo_window(
    torch::Tensor Q_win,
    torch::Tensor K_halo,
    torch::Tensor V_halo,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    torch::Tensor mu_K,
    torch::Tensor v_scale,
    torch::Tensor K_bar,
    torch::Tensor K_mp_int8,
    torch::Tensor V_mp_fp8,
    torch::Tensor mp_meta,
    int64_t mp_stride_bricks,
    c10::optional<torch::Tensor> K_sun = c10::nullopt,
    c10::optional<torch::Tensor> V_sun = c10::nullopt,
    c10::optional<torch::Tensor> gate_logits_win = c10::nullopt,
    int64_t total_seq_len = 0,
    int64_t q_seq_offset = 0,
    int64_t halo_seq_offset = 0,
    int64_t sun_seq_offset = 0,
    int64_t m_sb_start = 0,
    int64_t m_sb_win_total = 0,
    int64_t halo_brk_start = 0,
    int64_t halo_brk_end = 0,
    int64_t num_vid_bricks = 0,
    double sm_scale = 0.0,
    int64_t mid_mp_slabs = 4,
    bool adaptive_heads = true,
    int64_t radius_t = 1,
    int64_t radius_h = 1,
    int64_t radius_w = 1,
    double sem_margin = 1.4,
    int64_t max_active_bricks = 160,
    bool keep_temporal_anchors = true,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool qk_fp8 = false,
    bool pv_fp4 = false,
    bool nvfp4 = false)
{
    TORCH_CHECK(Q_win.is_cuda() && K_halo.is_cuda() && V_halo.is_cuda(), "Q_win, K_halo, V_halo must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(Q_win.device());
    ActiveWorkspaceScope _ws_scope(Q_win.device());
    auto& g_ws = active_ws();
    if (!Q_win.is_contiguous()) Q_win = Q_win.contiguous();
    if (!K_halo.is_contiguous()) K_halo = K_halo.contiguous();
    if (!V_halo.is_contiguous()) V_halo = V_halo.contiguous();

    const int64_t batch_size    = Q_win.size(0);
    const int64_t q_seq_len     = Q_win.size(1);
    const int64_t h_q_count     = Q_win.size(2);
    const int64_t head_dim      = Q_win.size(3);
    const int64_t h_kv_count    = K_halo.size(2);
    const int64_t halo_seq_len  = K_halo.size(1);
    const int64_t num_kv_bricks = brick_valid_count.size(0);
    const int64_t num_sun_brks  = std::max<int64_t>(0, num_kv_bricks - num_vid_bricks);
    const int64_t pool_bricks   = std::max<int64_t>(1, (halo_brk_end - halo_brk_start) + num_sun_brks);

    torch::Tensor k_sun_c, v_sun_c, gate_c;
    const void* k_sun_ptr = nullptr;
    const void* v_sun_ptr = nullptr;
    int64_t sun_seq_len = 0;
    if (K_sun.has_value() && K_sun->defined() && K_sun->numel() > 0 &&
        V_sun.has_value() && V_sun->defined() && V_sun->numel() > 0) {
        k_sun_c = K_sun->is_contiguous() ? *K_sun : K_sun->contiguous();
        v_sun_c = V_sun->is_contiguous() ? *V_sun : V_sun->contiguous();
        k_sun_ptr   = k_sun_c.data_ptr();
        v_sun_ptr   = v_sun_c.data_ptr();
        sun_seq_len = k_sun_c.size(1);
    }

    const void* gate_ptr = nullptr;
    if (gate_logits_win.has_value() && gate_logits_win->defined() && gate_logits_win->numel() > 0) {
        gate_c = *gate_logits_win;
        if (gate_c.scalar_type() != Q_win.scalar_type()) gate_c = gate_c.to(Q_win.scalar_type());
        if (!gate_c.is_contiguous()) gate_c = gate_c.contiguous();
        gate_ptr = gate_c.data_ptr();
    }

    const bool use_macro = (mp_stride_bricks > num_kv_bricks && mid_mp_slabs > 0);
    const int64_t q_sub_sb = std::min<int64_t>(128, std::max<int64_t>(1, m_sb_win_total));

    const int64_t active_stride = (max_active_bricks > 0)
        ? std::min<int64_t>(pool_bricks, std::max<int64_t>(256, max_active_bricks * 2))
        : pool_bricks;
    const int64_t skipped_stride = num_kv_bricks;

    const int eff_quant_mode = resolve_effective_quant_mode(Q_win.device(), qk_fp8, pv_fp4, nvfp4);
    g_ws.ensure_stream_window(
        Q_win.device(),
        head_dim,
        batch_size * h_q_count,
        batch_size * h_kv_count,
        q_sub_sb,
        pool_bricks,
        num_kv_bricks,
        active_stride,
        skipped_stride,
        (eff_quant_mode == 4) ? 2 : 1
    );

    auto Out_win = torch::empty_like(Q_win);
    const float eff_scale = (sm_scale > 0.0) ? static_cast<float>(sm_scale) : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    int scalar_code    = (Q_win.scalar_type() == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_win.device().index()).stream();

    launch_stream_attend_halo_window(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        Q_win.data_ptr(),
        K_halo.data_ptr(),
        V_halo.data_ptr(),
        k_sun_ptr,
        v_sun_ptr,
        gate_ptr,
        brick_to_seq.data_ptr<int32_t>(),
        brick_valid_count.data_ptr<int32_t>(),
        brick_coords.data_ptr<int32_t>(),
        mu_K.data_ptr<float>(),
        v_scale.data_ptr<float>(),
        K_bar.data_ptr(),
        K_mp_int8.data_ptr<int8_t>(),
        V_mp_fp8.data_ptr<uint8_t>(),
        mp_meta.data_ptr<float>(),
        g_ws.K_int8.data_ptr<int8_t>(),
        g_ws.K_scale.data_ptr<float>(),
        g_ws.V_fp8_T.data_ptr<uint8_t>(),
        g_ws.pool_brick_valid.data_ptr<int32_t>(),
        g_ws.Q_int8.data_ptr<int8_t>(),
        g_ws.Q_scale.data_ptr<float>(),
        g_ws.Q_bar.data_ptr(),
        g_ws.S_coarse.data_ptr<float>(),
        g_ws.head_importance.data_ptr<float>(),
        g_ws.active_indices.data_ptr<int32_t>(),
        g_ws.skipped_indices.data_ptr<int32_t>(),
        g_ws.brick_counts.data_ptr<int32_t>(),
        Out_win.data_ptr(),
        eff_scale,
        batch_size,
        total_seq_len,
        q_seq_offset,
        q_seq_len,
        halo_seq_offset,
        halo_seq_len,
        sun_seq_offset,
        sun_seq_len,
        h_q_count,
        h_kv_count,
        m_sb_start,
        m_sb_win_total,
        q_sub_sb,
        halo_brk_start,
        halo_brk_end,
        num_vid_bricks,
        pool_bricks,
        num_kv_bricks,
        mp_stride_bricks,
        active_stride,
        skipped_stride,
        use_macro,
        static_cast<int>(mid_mp_slabs),
        (causal_span > 0) ? false : adaptive_heads,
        static_cast<int>(radius_t),
        static_cast<int>(radius_h),
        static_cast<int>(radius_w),
        static_cast<float>(sem_margin),
        static_cast<int>(max_active_bricks),
        keep_temporal_anchors,
        static_cast<int32_t>(causal_span),
        static_cast<int32_t>(causal_prefix),
        static_cast<int32_t>(causal_vid_end),
        eff_quant_mode
    );

    return Out_win;
}

} // namespace host
} // namespace ray_attn
