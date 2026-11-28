// ============================================================================
// Parallel CUDA Translation Unit: RoPE Packing & Fused QKNorm + RoPE + Stats
//
// Owns host launchers for `csrc/cuda/ray_attn_rope.cuh`:
//   - `launch_pack_ltx_rope` / `launch_pack_cos_sin_pair`
//   - `launch_fused_rmsnorm_rope_qk_stats` (full-row `[H*D]` RMSNorm + RoPE + Q40.23 `mu_K`)
//   - `launch_fused_mmdit_qkv_pack_stats`  (per-head `[D]` dual/single-stream pack + stats)
//   - `cu::launch_finalize_mu_k_i64`       (converts associative int64 `Q40.23` sum to FP32)
// ============================================================================

#include "ray_attn_kernels.h"
#include "cuda/ray_attn_cu_internal.h"
#include "cuda/ray_attn_rope.cuh"

using namespace ray_attn;

namespace ray_attn {
namespace cu {

void launch_finalize_mu_k_i64(
    cudaStream_t stream,
    const unsigned long long* mu_i64,
    float* mu_K,
    int64_t total_elems)
{
    if (total_elems <= 0) return;
    finalize_mu_k_from_i64_kernel<<<static_cast<unsigned int>((total_elems + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(mu_i64), mu_K, total_elems
    );
}

} // namespace cu
} // namespace ray_attn

namespace {

template <typename data_t, int D>
void dispatch_fused_rmsnorm_rope_qk_stats(
    cudaStream_t stream,
    const void* Q_in,
    const void* K_in,
    const void* V_in,
    const void* wq,
    const void* wk,
    const void* cos_sin_q,
    const void* cos_sin_k,
    int cs_q_type_code,
    int cs_k_type_code,
    void* Q_out,
    void* K_out,
    float* mu_K,
    float* v_scale,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t h_q_count,
    int64_t h_kv_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_kv_rope_count,
    bool smooth_k)
{
    const int64_t total_elems = batch_size * h_kv_count * D;
    const bool collect_stats = (V_in != nullptr && mu_K != nullptr && v_scale != nullptr);
    unsigned long long* mu_i64 = nullptr;
    if (collect_stats) {
        size_t stat_bytes = static_cast<size_t>(total_elems) * sizeof(float);
        cudaMemsetAsync(v_scale, 0, stat_bytes, stream);
        if (smooth_k) {
            mu_i64 = reinterpret_cast<unsigned long long*>(mu_K + total_elems);
            cudaMemsetAsync(mu_i64, 0, static_cast<size_t>(total_elems) * sizeof(unsigned long long), stream);
        } else {
            cudaMemsetAsync(mu_K, 0, stat_bytes, stream);
        }
    }

    constexpr int HEADS_PER_GROUP = 256 / subwarp_lanes<D>(); // 32 (D=64) | 16 (D=96,128) | 8 (D=256)
    int64_t max_h = (h_q_count > h_kv_count) ? h_q_count : h_kv_count;
    unsigned int s_blocks = static_cast<unsigned int>((seq_len < 680) ? (seq_len > 0 ? seq_len : 1) : 680);
    dim3 grid(s_blocks, static_cast<unsigned int>(batch_size));

    if (max_h <= HEADS_PER_GROUP) {
        fused_rmsnorm_rope_qk_stats_nhd_kernel<data_t, 1, D><<<grid, 256, 0, stream>>>(
            static_cast<const data_t*>(Q_in), static_cast<const data_t*>(K_in), static_cast<const data_t*>(V_in),
            static_cast<const data_t*>(wq), static_cast<const data_t*>(wk),
            cos_sin_q, cos_sin_k, cs_q_type_code, cs_k_type_code,
            static_cast<data_t*>(Q_out), static_cast<data_t*>(K_out),
            mu_i64, v_scale, eps, seq_len, h_q_count, h_kv_count,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len,
            h_q_rope_count, h_kv_rope_count, smooth_k
        );
    } else if (max_h <= 2 * HEADS_PER_GROUP) {
        fused_rmsnorm_rope_qk_stats_nhd_kernel<data_t, 2, D><<<grid, 256, 0, stream>>>(
            static_cast<const data_t*>(Q_in), static_cast<const data_t*>(K_in), static_cast<const data_t*>(V_in),
            static_cast<const data_t*>(wq), static_cast<const data_t*>(wk),
            cos_sin_q, cos_sin_k, cs_q_type_code, cs_k_type_code,
            static_cast<data_t*>(Q_out), static_cast<data_t*>(K_out),
            mu_i64, v_scale, eps, seq_len, h_q_count, h_kv_count,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len,
            h_q_rope_count, h_kv_rope_count, smooth_k
        );
    } else {
        fused_rmsnorm_rope_qk_stats_nhd_kernel<data_t, 4, D><<<grid, 256, 0, stream>>>(
            static_cast<const data_t*>(Q_in), static_cast<const data_t*>(K_in), static_cast<const data_t*>(V_in),
            static_cast<const data_t*>(wq), static_cast<const data_t*>(wk),
            cos_sin_q, cos_sin_k, cs_q_type_code, cs_k_type_code,
            static_cast<data_t*>(Q_out), static_cast<data_t*>(K_out),
            mu_i64, v_scale, eps, seq_len, h_q_count, h_kv_count,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len,
            h_q_rope_count, h_kv_rope_count, smooth_k
        );
    }

    if (collect_stats && smooth_k && total_elems > 0) {
        cu::launch_finalize_mu_k_i64(stream, mu_i64, mu_K, total_elems);
    }
}

template <typename data_t, int D>
void dispatch_fused_mmdit_qkv_pack_stats(
    cudaStream_t stream,
    const void* Q_img, int64_t q_img_b_stride, int64_t q_img_s_stride,
    const void* K_img, int64_t k_img_b_stride, int64_t k_img_s_stride,
    const void* V_img, int64_t v_img_b_stride, int64_t v_img_s_stride,
    const void* Q_txt, int64_t q_txt_b_stride, int64_t q_txt_s_stride,
    const void* K_txt, int64_t k_txt_b_stride, int64_t k_txt_s_stride,
    const void* V_txt, int64_t v_txt_b_stride, int64_t v_txt_s_stride,
    const void* wq_img, bool wq_img_per_head,
    const void* wk_img, bool wk_img_per_head,
    const void* wq_txt, bool wq_txt_per_head,
    const void* wk_txt, bool wk_txt_per_head,
    const void* cos_sin_q,
    const void* cos_sin_k,
    void* Q_joint,
    void* K_joint,
    void* V_joint,
    float* mu_K,
    float* v_scale,
    float eps,
    int64_t batch_size,
    int64_t s_img,
    int64_t s_txt,
    int64_t h_q_count,
    int64_t h_kv_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_kv_rope_count,
    bool smooth_k)
{
    const int64_t total_elems = batch_size * h_kv_count * D;
    const bool collect_stats = (mu_K != nullptr && v_scale != nullptr);
    unsigned long long* mu_i64 = nullptr;
    if (collect_stats) {
        size_t stat_bytes = static_cast<size_t>(total_elems) * sizeof(float);
        cudaMemsetAsync(v_scale, 0, stat_bytes, stream);
        if (smooth_k) {
            mu_i64 = reinterpret_cast<unsigned long long*>(mu_K + total_elems);
            cudaMemsetAsync(mu_i64, 0, static_cast<size_t>(total_elems) * sizeof(unsigned long long), stream);
        } else {
            cudaMemsetAsync(mu_K, 0, stat_bytes, stream);
        }
    }

    constexpr int64_t S_WORKERS = 256 / subwarp_lanes<D>(); // 32 (D=64) | 16 (D=96,128) | 8 (D=256)
    const int64_t s_tot         = s_img + s_txt;
    const int64_t total_hq      = batch_size * h_q_count;
    const int64_t max_tiles     = (s_tot + S_WORKERS - 1) / S_WORKERS;
    const int64_t target_s_ctas = (total_hq > 0) ? ((680 + total_hq - 1) / total_hq) : 1;
    int64_t s_tiles = (target_s_ctas < max_tiles) ? target_s_ctas : max_tiles;
    if (s_tiles < 1) s_tiles = 1;
    if (s_tiles > 16) s_tiles = 16;

    dim3 grid(static_cast<unsigned int>(s_tiles), static_cast<unsigned int>(total_hq));
    fused_mmdit_qkv_rmsnorm_pack_stats_kernel<data_t, D><<<grid, 256, 0, stream>>>(
        static_cast<const data_t*>(Q_img), q_img_b_stride, q_img_s_stride,
        static_cast<const data_t*>(K_img), k_img_b_stride, k_img_s_stride,
        static_cast<const data_t*>(V_img), v_img_b_stride, v_img_s_stride,
        static_cast<const data_t*>(Q_txt), q_txt_b_stride, q_txt_s_stride,
        static_cast<const data_t*>(K_txt), k_txt_b_stride, k_txt_s_stride,
        static_cast<const data_t*>(V_txt), v_txt_b_stride, v_txt_s_stride,
        static_cast<const float*>(wq_img), wq_img_per_head,
        static_cast<const float*>(wk_img), wk_img_per_head,
        static_cast<const float*>(wq_txt), wq_txt_per_head,
        static_cast<const float*>(wk_txt), wk_txt_per_head,
        static_cast<const float*>(cos_sin_q),
        static_cast<const float*>(cos_sin_k),
        static_cast<data_t*>(Q_joint),
        static_cast<data_t*>(K_joint),
        static_cast<data_t*>(V_joint),
        mu_i64,
        v_scale,
        eps,
        s_img,
        s_txt,
        h_q_count,
        h_kv_count,
        rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_q_rope_count,
        h_kv_rope_count,
        smooth_k
    );

    if (collect_stats && smooth_k && total_elems > 0) {
        cu::launch_finalize_mu_k_i64(stream, mu_i64, mu_K, total_elems);
    }
}

} // anonymous namespace

extern "C" {

void launch_pack_ltx_rope(
    void* stream_ptr,
    int rot_type_code,
    int out_type_code,
    const void* rot_matrix,
    void* cos_sin_out,
    int64_t total_bsh,
    int rope_mode,
    int half_d)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = static_cast<int>((total_bsh * half_d + threads - 1) / threads);
    if (rot_type_code == 0) {
        if (out_type_code == 0) {
            pack_ltx_rot_matrix_to_cos_sin_kernel<__half, __half><<<blocks, threads, 0, stream>>>(
                static_cast<const __half*>(rot_matrix), static_cast<__half*>(cos_sin_out), total_bsh, rope_mode, half_d
            );
        } else {
            pack_ltx_rot_matrix_to_cos_sin_kernel<__half, float><<<blocks, threads, 0, stream>>>(
                static_cast<const __half*>(rot_matrix), static_cast<float*>(cos_sin_out), total_bsh, rope_mode, half_d
            );
        }
    } else if (rot_type_code == 1) {
        if (out_type_code == 1) {
            pack_ltx_rot_matrix_to_cos_sin_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(rot_matrix), static_cast<__nv_bfloat16*>(cos_sin_out), total_bsh, rope_mode, half_d
            );
        } else {
            pack_ltx_rot_matrix_to_cos_sin_kernel<__nv_bfloat16, float><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(rot_matrix), static_cast<float*>(cos_sin_out), total_bsh, rope_mode, half_d
            );
        }
    } else {
        pack_ltx_rot_matrix_to_cos_sin_kernel<float, float><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(rot_matrix), static_cast<float*>(cos_sin_out), total_bsh, rope_mode, half_d
        );
    }
}

void launch_pack_cos_sin_pair(
    void* stream_ptr,
    int cs_type_code,
    int head_dim,
    const void* cos_in,
    const void* sin_in,
    void* cos_sin_out,
    int64_t total_bsh,
    int rope_mode)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int half_d = head_dim / 2;
    int blocks = static_cast<int>((total_bsh * half_d + threads - 1) / threads);
    auto launch_for_d = [&](auto d_tag) {
        constexpr int D = decltype(d_tag)::value;
        if (cs_type_code == 0) {
            pack_cos_sin_pair_kernel<__half, D><<<blocks, threads, 0, stream>>>(
                static_cast<const __half*>(cos_in), static_cast<const __half*>(sin_in),
                static_cast<float*>(cos_sin_out), total_bsh, rope_mode);
        } else if (cs_type_code == 1) {
            pack_cos_sin_pair_kernel<__nv_bfloat16, D><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(cos_in), static_cast<const __nv_bfloat16*>(sin_in),
                static_cast<float*>(cos_sin_out), total_bsh, rope_mode);
        } else {
            pack_cos_sin_pair_kernel<float, D><<<blocks, threads, 0, stream>>>(
                static_cast<const float*>(cos_in), static_cast<const float*>(sin_in),
                static_cast<float*>(cos_sin_out), total_bsh, rope_mode);
        }
    };
    if (head_dim == 64)       launch_for_d(cu::IntTag<64>{});
    else if (head_dim == 96)  launch_for_d(cu::IntTag<96>{});
    else if (head_dim == 256) launch_for_d(cu::IntTag<256>{});
    else                      launch_for_d(cu::IntTag<128>{});
}

void launch_fused_rmsnorm_rope_qk_stats(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_in,
    const void* K_in,
    const void* V_in,
    const void* wq,
    const void* wk,
    const void* cos_sin_q,
    const void* cos_sin_k,
    int cs_q_type_code,
    int cs_k_type_code,
    void* Q_out,
    void* K_out,
    float* mu_K,
    float* v_scale,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t h_q_count,
    int64_t h_kv_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_kv_rope_count,
    bool smooth_k)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    #define CALL_RMS_ROPE(T, D_CONST) \
        dispatch_fused_rmsnorm_rope_qk_stats<T, D_CONST>( \
            stream, Q_in, K_in, V_in, wq, wk, cos_sin_q, cos_sin_k, cs_q_type_code, cs_k_type_code, \
            Q_out, K_out, mu_K, v_scale, eps, batch_size, seq_len, \
            h_q_count, h_kv_count, rope_mode, b_rope_count, \
            rope_seq_offset, rope_seq_len, h_q_rope_count, h_kv_rope_count, smooth_k)
    RAY_DISPATCH_D_2TYPE(head_dim, scalar_type_code, CALL_RMS_ROPE);
    #undef CALL_RMS_ROPE
}

void launch_fused_mmdit_qkv_pack_stats(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_img, int64_t q_img_b_stride, int64_t q_img_s_stride,
    const void* K_img, int64_t k_img_b_stride, int64_t k_img_s_stride,
    const void* V_img, int64_t v_img_b_stride, int64_t v_img_s_stride,
    const void* Q_txt, int64_t q_txt_b_stride, int64_t q_txt_s_stride,
    const void* K_txt, int64_t k_txt_b_stride, int64_t k_txt_s_stride,
    const void* V_txt, int64_t v_txt_b_stride, int64_t v_txt_s_stride,
    const void* wq_img, bool wq_img_per_head,
    const void* wk_img, bool wk_img_per_head,
    const void* wq_txt, bool wq_txt_per_head,
    const void* wk_txt, bool wk_txt_per_head,
    const void* cos_sin_q,
    const void* cos_sin_k,
    void* Q_joint,
    void* K_joint,
    void* V_joint,
    float* mu_K,
    float* v_scale,
    float eps,
    int64_t batch_size,
    int64_t s_img,
    int64_t s_txt,
    int64_t h_q_count,
    int64_t h_kv_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_kv_rope_count,
    bool smooth_k)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    #define CALL_MMDIT_PACK(T, D_CONST) \
        dispatch_fused_mmdit_qkv_pack_stats<T, D_CONST>( \
            stream, Q_img, q_img_b_stride, q_img_s_stride, K_img, k_img_b_stride, k_img_s_stride, V_img, v_img_b_stride, v_img_s_stride, \
            Q_txt, q_txt_b_stride, q_txt_s_stride, K_txt, k_txt_b_stride, k_txt_s_stride, V_txt, v_txt_b_stride, v_txt_s_stride, \
            wq_img, wq_img_per_head, wk_img, wk_img_per_head, wq_txt, wq_txt_per_head, wk_txt, wk_txt_per_head, \
            cos_sin_q, cos_sin_k, Q_joint, K_joint, V_joint, mu_K, v_scale, eps, \
            batch_size, s_img, s_txt, h_q_count, h_kv_count, rope_mode, \
            b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_kv_rope_count, smooth_k)
    RAY_DISPATCH_D_2TYPE(head_dim, scalar_type_code, CALL_MMDIT_PACK);
    #undef CALL_MMDIT_PACK
}

void launch_moss_situ_ffn_act(
    void* stream_ptr,
    int scalar_type_code,
    const void* up_gate_in,
    void* act_out,
    int64_t num_rows,
    int64_t ffn_dim)
{
    if (num_rows <= 0 || ffn_dim <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool aligned_16B =
        ((reinterpret_cast<uintptr_t>(up_gate_in) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(act_out) & 15u) == 0u);

    if (scalar_type_code == 0) {
        if (aligned_16B && (ffn_dim & 7) == 0 && (ffn_dim >> 3) <= 0x7fffffffll) {
            uint32_t packs_per_row = static_cast<uint32_t>(ffn_dim >> 3);
            int64_t total_packs    = num_rows * static_cast<int64_t>(packs_per_row);
            unsigned int blocks    = static_cast<unsigned int>((total_packs + 255) / 256);
            moss_situ_ffn_act_pack8_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(up_gate_in), static_cast<__half*>(act_out),
                total_packs, packs_per_row, ffn_dim
            );
        } else {
            int64_t total_elems = num_rows * ffn_dim;
            unsigned int blocks = static_cast<unsigned int>((total_elems + 255) / 256);
            moss_situ_ffn_act_scalar_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(up_gate_in), static_cast<__half*>(act_out),
                total_elems, ffn_dim
            );
        }
    } else if (scalar_type_code == 1) {
        if (aligned_16B && (ffn_dim & 7) == 0 && (ffn_dim >> 3) <= 0x7fffffffll) {
            uint32_t packs_per_row = static_cast<uint32_t>(ffn_dim >> 3);
            int64_t total_packs    = num_rows * static_cast<int64_t>(packs_per_row);
            unsigned int blocks    = static_cast<unsigned int>((total_packs + 255) / 256);
            moss_situ_ffn_act_pack8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(up_gate_in), static_cast<__nv_bfloat16*>(act_out),
                total_packs, packs_per_row, ffn_dim
            );
        } else {
            int64_t total_elems = num_rows * ffn_dim;
            unsigned int blocks = static_cast<unsigned int>((total_elems + 255) / 256);
            moss_situ_ffn_act_scalar_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(up_gate_in), static_cast<__nv_bfloat16*>(act_out),
                total_elems, ffn_dim
            );
        }
    } else {
        if (aligned_16B && (ffn_dim & 3) == 0 && (ffn_dim >> 2) <= 0x7fffffffll) {
            uint32_t packs_per_row = static_cast<uint32_t>(ffn_dim >> 2);
            int64_t total_packs    = num_rows * static_cast<int64_t>(packs_per_row);
            unsigned int blocks    = static_cast<unsigned int>((total_packs + 255) / 256);
            moss_situ_ffn_act_f32x4_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(up_gate_in), static_cast<float*>(act_out),
                total_packs, packs_per_row, ffn_dim
            );
        } else {
            int64_t total_elems = num_rows * ffn_dim;
            unsigned int blocks = static_cast<unsigned int>((total_elems + 255) / 256);
            moss_situ_ffn_act_scalar_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(up_gate_in), static_cast<float*>(act_out),
                total_elems, ffn_dim
            );
        }
    }
}

} // extern "C"
