// ============================================================================
// Parallel Host C++ Translation Unit: Low-Level Backward Autograd Primitives
//
// Registers `TORCH_LIBRARY` schemas & C++ implementations for `ray_attn_bwd_core_host.h`
// (`bwd_prepass`, `bwd_dq`, `bwd_dkv`, per-head & full-row RMSNorm+RoPE backward).
// ============================================================================

#include "host/ray_attn_bwd_core_host.h"

namespace ray_attn {
namespace host {

void register_bwd_core_ops(torch::Library& m) {
    m.def(
        "ray_attn_bwd_prepass(Tensor dO_pri, Tensor O_pri, Tensor? gate_logits=None, "
        "bool need_dgate=True, Tensor? dO_aux=None, Tensor? O_aux=None, "
        "int s_aux_total=0, int head_dim=0) -> Tensor[]",
        &ray_attn_bwd_prepass);

    m.def(
        "ray_attn_bwd_dq(Tensor Q_nhd, Tensor K_nhd, Tensor V_nhd, Tensor dO_raw_nhd, "
        "Tensor lse_bhs, Tensor delta_bhs, Tensor brick_to_seq, Tensor brick_valid_count, "
        "Tensor brick_coords, float sm_scale=0.0, bool dense_mode=False, "
        "bool use_multipole=True, bool smooth_k=True, bool adaptive_heads=True, "
        "int radius_t=1, int radius_h=1, int radius_w=1, float sem_margin=1.4, "
        "int max_active_bricks=0, bool keep_temporal_anchors=True, "
        "Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, int rope_mode=0, int rope_seq_offset=0, "
        "int mid_mp_slabs=4, int q_win_sb=128, int out_seq_len_req=0, int aux_seq_len_req=0, "
        "bool need_mp_grads=True, int causal_span=0, int causal_prefix=0, int causal_vid_end=0, "
        "bool bwd_fp8=False, Tensor? region_ids=None, Tensor? region_allow_bits=None, "
        "Tensor? token_causal_qk=None, bool is_varlen=False) -> Tensor[]",
        &ray_attn_bwd_dq);

    m.def(
        "ray_attn_bwd_dkv(Tensor Q_nhd, Tensor K_nhd, Tensor V_nhd, Tensor dO_raw_nhd, "
        "Tensor lse_bhs, Tensor delta_bhs, Tensor brick_to_seq, Tensor brick_valid_count, "
        "Tensor brick_coords, Tensor? dK_mp=None, Tensor? dV_mp=None, float sm_scale=0.0, "
        "bool dense_mode=False, bool use_multipole=True, bool smooth_k=True, "
        "bool adaptive_heads=True, int radius_t=1, int radius_h=1, int radius_w=1, "
        "float sem_margin=1.4, int max_active_bricks=0, bool keep_temporal_anchors=True, "
        "Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, int rope_mode=0, int rope_seq_offset=0, "
        "int mid_mp_slabs=4, int kv_pri_seq_len_req=0, int kv_aux_seq_len_req=0, "
        "bool reuse_bwd_ws=False, int causal_span=0, int causal_prefix=0, int causal_vid_end=0, "
        "bool bwd_fp8=False, Tensor? region_ids=None, Tensor? region_allow_bits=None, "
        "Tensor? token_causal_qk=None, bool is_varlen=False) -> Tensor[]",
        &ray_attn_bwd_dkv);

    m.def(
        "ray_attn_per_head_rmsnorm_rope_bwd(Tensor dz_nhd, Tensor x_in, int head_dim, "
        "Tensor? w=None, Tensor? cos_sin=None, float eps=1e-6, int cs_s_start=0, "
        "int s_tot_cs_req=0, int rope_mode=0, int rope_seq_offset=0, "
        "bool need_dx=True, bool need_dw=True) -> Tensor[]",
        &ray_attn_per_head_rmsnorm_rope_bwd);

    m.def(
        "ray_attn_full_row_rmsnorm_rope_bwd(Tensor dz_nhd, Tensor x_nhd, Tensor w, "
        "Tensor? cos_sin=None, float eps=1e-5, int rope_mode=1, int rope_seq_offset=0, "
        "bool need_dx=True, bool need_dw=True) -> Tensor[]",
        &ray_attn_full_row_rmsnorm_rope_bwd);
}

} // namespace host
} // namespace ray_attn
