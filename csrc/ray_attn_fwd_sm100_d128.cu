// ============================================================================
// Parallel CUDA Translation Unit: Forward SM100a `tcgen05` + `TMEM` (`D = 128`)
// ============================================================================

#include "ray_attn_kernels.h"
#include "cuda/ray_attn_cu_internal.h"
#include "cuda/ray_attn_fwd_sm100_launch.cuh"

namespace ray_attn {
namespace cu {

int query_dense_sm100_occ_d128()  { return query_dense_sm100_occ_impl<128>(); }
int query_sparse_sm100_occ_d128() { return query_sparse_sm100_occ_impl<128>(); }

void ensure_fwd_sm100_smem_d128(int scalar_type_code) {
    if (scalar_type_code == 0) ensure_fwd_sm100_smem_attrs_impl<__half, 128>();
    else                       ensure_fwd_sm100_smem_attrs_impl<__nv_bfloat16, 128>();
}

void launch_fwd_sm100_step_d128(RAY_FWD_MMA_STEP_PARAMS) {
    if (scalar_type_code == 0) {
        launch_fwd_sm100_typed<__half, 128>(
            stream, q_grid, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale, K_mp_int8, V_mp_fp8,
            mp_meta, brick_to_seq, fine_brick_valid, active_indices, skipped_indices, brick_counts,
            gate_logits_bsh, output_nhd, output_aux_nhd, lse_bhs,
            seq_len, out_seq_offset, out_seq_len, aux_seq_len,
            h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride,
            m_sb_start, m_sb_win_count, fine_kv_bricks, mp_stride_bricks,
            active_stride, skipped_stride, causal_span, causal_prefix, causal_vid_end,
            halo_brk_start, halo_brk_len, sun_brk_base,
            is_pure_dense, use_multipole, qk_fp8, out_scale_pri, out_scale_aux);
    } else {
        launch_fwd_sm100_typed<__nv_bfloat16, 128>(
            stream, q_grid, Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale, K_mp_int8, V_mp_fp8,
            mp_meta, brick_to_seq, fine_brick_valid, active_indices, skipped_indices, brick_counts,
            gate_logits_bsh, output_nhd, output_aux_nhd, lse_bhs,
            seq_len, out_seq_offset, out_seq_len, aux_seq_len,
            h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride,
            m_sb_start, m_sb_win_count, fine_kv_bricks, mp_stride_bricks,
            active_stride, skipped_stride, causal_span, causal_prefix, causal_vid_end,
            halo_brk_start, halo_brk_len, sun_brk_base,
            is_pure_dense, use_multipole, qk_fp8, out_scale_pri, out_scale_aux);
    }
}

} // namespace cu
} // namespace ray_attn

extern "C" {

int query_dense_sm100_max_blocks_per_sm(int head_dim) {
    if (head_dim == 64)  return ray_attn::cu::query_dense_sm100_occ_d64();
    if (head_dim == 96)  return ray_attn::cu::query_dense_sm100_occ_d96();
    if (head_dim == 256) return ray_attn::cu::query_dense_sm100_occ_d256();
    return ray_attn::cu::query_dense_sm100_occ_d128();
}

int query_sparse_sm100_max_blocks_per_sm(int head_dim) {
    if (head_dim == 64)  return ray_attn::cu::query_sparse_sm100_occ_d64();
    if (head_dim == 96)  return ray_attn::cu::query_sparse_sm100_occ_d96();
    if (head_dim == 256) return ray_attn::cu::query_sparse_sm100_occ_d256();
    return ray_attn::cu::query_sparse_sm100_occ_d128();
}

int is_sm100_tcgen05_compiled() {
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(
        &attr, ray_attn::ray_attn_dense_sm100_fwd_kernel<__nv_bfloat16, 128, false>
    );
    if (err != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return (attr.binaryVersion == 100 || attr.binaryVersion == 103) ? 1 : 0;
}

} // extern "C"
