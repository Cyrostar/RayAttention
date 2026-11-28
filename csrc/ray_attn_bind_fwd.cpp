// ============================================================================
// Parallel Host C++ Translation Unit: Forward Attention & Fused DiT / MMDiT Ops
//
// Registers `TORCH_LIBRARY` schemas & C++ implementations for `ray_attn_fwd_host.h`
// (`nhd_forward`, `ltx_fused_forward`, `mmdit_joint_forward`, `single_stream_fused_forward`,
// and `ltx_rmsnorm_rope_inplace`) with zero `pybind11` / `libtorch_python` coupling.
// ============================================================================

#include "host/ray_attn_fwd_host.h"

namespace ray_attn {
namespace host {

void register_fwd_ops(torch::Library& m) {
    m.def(
        "ray_attn_nhd_forward(Tensor Q_nhd, Tensor K_nhd, Tensor V_nhd, "
        "Tensor brick_to_seq, Tensor brick_valid_count, Tensor brick_coords, "
        "float sm_scale=0.0, bool dense_mode=False, bool use_multipole=True, bool smooth_k=True, "
        "int radius_t=1, int radius_h=1, int radius_w=1, float sem_margin=1.5, "
        "int max_active_bricks=0, bool keep_temporal_anchors=True, bool return_stats=False, "
        "bool adaptive_heads=True, Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, "
        "int rope_mode=0, int rope_seq_offset=0, Tensor? gate_logits=None, "
        "int mid_mp_slabs=4, int q_win_sb=128, bool return_lse=False, "
        "int causal_span=0, int causal_prefix=0, int causal_vid_end=0, "
        "bool qk_fp8=False, bool return_fp8=False, Tensor? region_ids=None, "
        "Tensor? region_allow_bits=None, Tensor? token_causal_qk=None, "
        "bool is_varlen=False, bool pv_fp4=False, bool nvfp4=False) -> Tensor[]",
        &ray_attn_nhd_forward);

    m.def(
        "ray_attn_ltx_fused_forward(Tensor Q_nhd, Tensor K_nhd, Tensor V_nhd, "
        "Tensor wq, Tensor wk, Tensor brick_to_seq, Tensor brick_valid_count, Tensor brick_coords, "
        "Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, int rope_mode=1, int rope_seq_offset=0, "
        "float eps=1e-5, Tensor? gate_logits=None, float sm_scale=0.0, "
        "bool dense_mode=False, bool use_multipole=True, bool smooth_k=True, bool adaptive_heads=True, "
        "int radius_t=1, int radius_h=1, int radius_w=1, float sem_margin=1.5, "
        "int max_active_bricks=0, bool keep_temporal_anchors=True, bool return_stats=False, "
        "int mid_mp_slabs=4, int q_win_sb=128, bool return_lse=False, bool allow_inplace=True, "
        "int causal_span=0, int causal_prefix=0, int causal_vid_end=0, "
        "bool qk_fp8=False, bool return_fp8=False, Tensor? region_ids=None, "
        "Tensor? region_allow_bits=None, Tensor? token_causal_qk=None, "
        "bool is_varlen=False, bool pv_fp4=False, bool nvfp4=False) -> Tensor[]",
        &ray_attn_ltx_fused_forward);

    m.def(
        "ray_attn_mmdit_joint_forward(Tensor Q_img, Tensor K_img, Tensor V_img, "
        "Tensor Q_txt, Tensor K_txt, Tensor V_txt, Tensor brick_to_seq, "
        "Tensor brick_valid_count, Tensor brick_coords, int head_dim, "
        "Tensor? wq_img=None, Tensor? wk_img=None, Tensor? wq_txt=None, Tensor? wk_txt=None, "
        "float eps=1e-6, bool need_txt_out=True, Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, "
        "int rope_mode=0, int rope_seq_offset=0, float sm_scale=0.0, "
        "bool dense_mode=False, bool use_multipole=True, bool smooth_k=True, bool adaptive_heads=True, "
        "int radius_t=0, int radius_h=2, int radius_w=2, float sem_margin=1.4, "
        "int max_active_bricks=0, bool keep_temporal_anchors=False, bool return_stats=False, "
        "int mid_mp_slabs=0, int q_win_sb=128, bool return_lse=False, "
        "bool qk_fp8=False, bool return_fp8=False, Tensor? region_ids=None, "
        "Tensor? region_allow_bits=None, bool pv_fp4=False, bool nvfp4=False) -> Tensor[]",
        &ray_attn_mmdit_joint_forward);

    m.def(
        "ray_attn_single_stream_fused_forward(Tensor Q_in, Tensor K_in, Tensor V_in, "
        "Tensor brick_to_seq, Tensor brick_valid_count, Tensor brick_coords, int head_dim, "
        "Tensor? wq=None, Tensor? wk=None, float eps=1e-5, "
        "Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, int rope_mode=2, int rope_seq_offset=0, "
        "Tensor? gate_logits=None, float sm_scale=0.0, "
        "bool dense_mode=False, bool use_multipole=True, bool smooth_k=True, bool adaptive_heads=True, "
        "int radius_t=0, int radius_h=2, int radius_w=2, float sem_margin=1.4, "
        "int max_active_bricks=0, bool keep_temporal_anchors=False, bool return_stats=False, "
        "int mid_mp_slabs=0, int q_win_sb=128, bool return_lse=False, bool allow_inplace=True, "
        "int causal_span=0, int causal_prefix=0, int causal_vid_end=0, "
        "bool qk_fp8=False, bool return_fp8=False, Tensor? region_ids=None, "
        "Tensor? region_allow_bits=None, Tensor? token_causal_qk=None, "
        "bool is_varlen=False, bool pv_fp4=False, bool nvfp4=False) -> Tensor[]",
        &ray_attn_single_stream_fused_forward);

    m.def(
        "ray_attn_ltx_rmsnorm_rope_inplace(Tensor(a!) Q_nhd, Tensor(b!) K_nhd, "
        "Tensor wq, Tensor wk, Tensor? cos_sin_q=None, Tensor? cos_sin_k=None, "
        "int rope_mode=1, int rope_seq_offset=0, float eps=1e-5) -> ()",
        &ray_attn_ltx_rmsnorm_rope_inplace);
}

} // namespace host
} // namespace ray_attn
