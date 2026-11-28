// ============================================================================
// Parallel Host C++ Translation Unit: End-to-End Fused Autograd Orchestrators
//
// Registers `TORCH_LIBRARY` schemas & C++ implementations for `ray_attn_bwd_fused_host.h`
// (`nhd_bwd`, `single_stream_fused_bwd`, `mmdit_joint_bwd`, `ltx_fused_bwd`).
// ============================================================================

#include "host/ray_attn_bwd_fused_host.h"

namespace ray_attn {
namespace host {

void register_bwd_fused_ops(torch::Library& m) {
    m.def(
        "ray_attn_nhd_bwd(Tensor Q_nhd, Tensor K_nhd, Tensor V_nhd, Tensor O_nhd, "
        "Tensor dO_nhd, Tensor lse_bhs, Tensor brick_to_seq, Tensor brick_valid_count, "
        "Tensor brick_coords, float sm_scale=0.0, bool dense_mode=False, "
        "bool use_multipole=True, bool smooth_k=True, bool adaptive_heads=True, "
        "int radius_t=1, int radius_h=1, int radius_w=1, float sem_margin=1.5, "
        "int max_active_bricks=0, bool keep_temporal_anchors=True, "
        "Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, int rope_mode=0, int rope_seq_offset=0, "
        "Tensor? gate_logits=None, int mid_mp_slabs=4, int q_win_sb=128, "
        "bool need_dq=True, bool need_dk=True, bool need_dv=True, bool need_dgate=True, "
        "int causal_span=0, int causal_prefix=0, int causal_vid_end=0, bool bwd_fp8=False, "
        "Tensor? region_ids=None, Tensor? region_allow_bits=None, "
        "Tensor? token_causal_qk=None, bool is_varlen=False) -> Tensor[]",
        &ray_attn_nhd_bwd);

    m.def(
        "ray_attn_single_stream_fused_bwd(Tensor Q_in, Tensor K_in, Tensor V_in, "
        "Tensor O_nhd, Tensor dO_in, Tensor lse_bhs, Tensor brick_to_seq, "
        "Tensor brick_valid_count, Tensor brick_coords, int head_dim, "
        "Tensor? wq=None, Tensor? wk=None, float eps=1e-5, "
        "Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, int rope_mode=2, int rope_seq_offset=0, "
        "Tensor? gate_logits=None, float sm_scale=0.0, bool dense_mode=False, "
        "bool use_multipole=True, bool smooth_k=True, bool adaptive_heads=True, "
        "int radius_t=0, int radius_h=2, int radius_w=2, float sem_margin=1.4, "
        "int max_active_bricks=0, bool keep_temporal_anchors=False, int mid_mp_slabs=0, "
        "int q_win_sb=128, bool need_dq=True, bool need_dk=True, bool need_dv=True, "
        "bool need_dwq=True, bool need_dwk=True, bool need_dgate=True, "
        "int causal_span=0, int causal_prefix=0, int causal_vid_end=0, bool bwd_fp8=False, "
        "Tensor? region_ids=None, Tensor? region_allow_bits=None, "
        "Tensor? token_causal_qk=None, bool is_varlen=False) -> Tensor[]",
        &ray_attn_single_stream_fused_bwd);

    m.def(
        "ray_attn_mmdit_joint_bwd(Tensor Q_img, Tensor K_img, Tensor V_img, "
        "Tensor Q_txt, Tensor K_txt, Tensor V_txt, Tensor O_img, Tensor? O_txt, "
        "Tensor dO_img, Tensor? dO_txt, Tensor lse_bhs, Tensor brick_to_seq, "
        "Tensor brick_valid_count, Tensor brick_coords, int head_dim, "
        "Tensor? wq_img=None, Tensor? wk_img=None, Tensor? wq_txt=None, Tensor? wk_txt=None, "
        "float eps=1e-6, bool need_txt_out=True, Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, "
        "int rope_mode=0, int rope_seq_offset=0, float sm_scale=0.0, "
        "bool dense_mode=False, bool use_multipole=True, bool smooth_k=True, bool adaptive_heads=True, "
        "int radius_t=0, int radius_h=2, int radius_w=2, float sem_margin=1.4, "
        "int max_active_bricks=0, bool keep_temporal_anchors=False, int mid_mp_slabs=0, "
        "int q_win_sb=128, bool need_dqi=True, bool need_dki=True, bool need_dvi=True, "
        "bool need_dqt=True, bool need_dkt=True, bool need_dvt=True, "
        "bool need_dwqi=True, bool need_dwki=True, bool need_dwqt=True, bool need_dwkt=True, "
        "bool bwd_fp8=False, Tensor? region_ids=None, Tensor? region_allow_bits=None) -> Tensor[]",
        &ray_attn_mmdit_joint_bwd);

    m.def(
        "ray_attn_ltx_fused_bwd(Tensor Q_nhd, Tensor K_nhd, Tensor V_nhd, "
        "Tensor wq, Tensor wk, Tensor O_nhd, Tensor dO_nhd, Tensor lse_bhs, "
        "Tensor brick_to_seq, Tensor brick_valid_count, Tensor brick_coords, "
        "Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, int rope_mode=1, int rope_seq_offset=0, "
        "float eps=1e-5, Tensor? gate_logits=None, float sm_scale=0.0, "
        "bool dense_mode=False, bool use_multipole=True, bool smooth_k=True, bool adaptive_heads=True, "
        "int radius_t=1, int radius_h=1, int radius_w=1, float sem_margin=1.5, "
        "int max_active_bricks=0, bool keep_temporal_anchors=True, int mid_mp_slabs=4, "
        "int q_win_sb=128, bool need_dq=True, bool need_dk=True, bool need_dv=True, "
        "bool need_dwq=True, bool need_dwk=True, bool need_dgate=True, "
        "int causal_span=0, int causal_prefix=0, int causal_vid_end=0, bool bwd_fp8=False, "
        "Tensor? region_ids=None, Tensor? region_allow_bits=None, "
        "Tensor? token_causal_qk=None, bool is_varlen=False) -> Tensor[]",
        &ray_attn_ltx_fused_bwd);
}

} // namespace host
} // namespace ray_attn
