#pragma once

// ============================================================================
// RoPE Packing & 2D / 3D / Ragged `cu_seqlens` Brick Topology Builders
//
// Brick Geometry Overview:
//   - 3D Video (`grid_t > 1`)  : `(2, 4, 8) = 64`-token spatiotemporal bricks,
//                                ordered so 4 consecutive 16-token slices form
//                                `(1, 2, 8)` Tier-1 multipoles.
//   - 2D Image (`grid_t <= 1`) : `(1, 8, 8) = 64`-token spatial bricks, ordered
//                                as four `(1, 4, 4)` 16-token sub-quadrants.
//   - Sun Sink Tokens          : `num_sink_tokens < 0` places `-num_sink_tokens`
//                                prefix tokens (e.g., text/system prompts) into
//                                `role = 2` bricks; `num_sink_tokens > 0` packs
//                                trailing suffix tokens (e.g., MMDiT text or LTX
//                                guide frames) into `role = 2` bricks.
//   - Total `num_kv_bricks` is always rounded up to an even integer (`>= 2`) so
//     every pair `(2*m, 2*m + 1)` forms a 128-token Query Super-Brick.
// ============================================================================

#include "ray_attn_workspace.h"

namespace ray_attn {
namespace host {

inline torch::Tensor pack_ltx_rope(torch::Tensor rot_matrix, bool split_pe = true, bool keep_dtype = false) {
    TORCH_CHECK(rot_matrix.is_cuda(), "rot_matrix must be on CUDA");
    TORCH_CHECK(rot_matrix.dim() == 6 &&
                (rot_matrix.size(3) == 32 || rot_matrix.size(3) == 48 || rot_matrix.size(3) == 64 || rot_matrix.size(3) == 128) &&
                rot_matrix.size(4) == 2 && rot_matrix.size(5) == 2,
                "Expected LTX rot_matrix shape [B, S, H, D/2 (32, 48, 64, or 128), 2, 2]");
    c10::cuda::CUDAGuard device_guard(rot_matrix.device());
    if (!rot_matrix.is_contiguous()) rot_matrix = rot_matrix.contiguous();

    int64_t b = rot_matrix.size(0);
    int64_t s = rot_matrix.size(1);
    int64_t h = rot_matrix.size(2);
    int64_t half_d = rot_matrix.size(3);
    int in_code = get_dtype_code_3way(rot_matrix.scalar_type());
    auto out_dtype = keep_dtype ? rot_matrix.scalar_type() : torch::kFloat32;
    int out_code = keep_dtype ? in_code : 2;
    auto out = torch::empty({b, s, h, half_d * 2}, rot_matrix.options().dtype(out_dtype));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(rot_matrix.device().index()).stream();

    launch_pack_ltx_rope(
        reinterpret_cast<void*>(stream),
        in_code,
        out_code,
        rot_matrix.data_ptr(),
        out.data_ptr(),
        b * s * h,
        split_pe ? 1 : 2,
        static_cast<int>(half_d)
    );
    return out;
}

inline torch::Tensor pack_cos_sin(torch::Tensor cos_in, torch::Tensor sin_in, bool split_pe = true) {
    TORCH_CHECK(cos_in.is_cuda() && sin_in.is_cuda(), "cos and sin must be on CUDA");
    TORCH_CHECK(cos_in.sizes() == sin_in.sizes() && cos_in.dim() == 4 &&
                (cos_in.size(3) == 32 || cos_in.size(3) == 48 || cos_in.size(3) == 64 || cos_in.size(3) == 128),
                "Expected cos/sin shape [B_r, S_r, H_r, 32, 48, 64, or 128]");
    TORCH_CHECK(cos_in.scalar_type() == sin_in.scalar_type(), "cos and sin must share dtype");
    c10::cuda::CUDAGuard device_guard(cos_in.device());
    if (!cos_in.is_contiguous()) cos_in = cos_in.contiguous();
    if (!sin_in.is_contiguous()) sin_in = sin_in.contiguous();

    int64_t b      = cos_in.size(0);
    int64_t s      = cos_in.size(1);
    int64_t h      = cos_in.size(2);
    int64_t head_d = cos_in.size(3) * 2;
    auto out = torch::empty({b, s, h, head_d}, cos_in.options().dtype(torch::kFloat32));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(cos_in.device().index()).stream();

    launch_pack_cos_sin_pair(
        reinterpret_cast<void*>(stream),
        get_dtype_code_3way(cos_in.scalar_type()),
        static_cast<int>(head_d),
        cos_in.data_ptr(),
        sin_in.data_ptr(),
        out.data_ptr(),
        b * s * h,
        split_pe ? 1 : 2
    );
    return out;
}

inline std::vector<torch::Tensor> build_3d_brick_lut(
    torch::Tensor ref_tensor,
    int64_t seq_len,
    int64_t grid_t,
    int64_t grid_h,
    int64_t grid_w,
    int64_t num_sink_tokens = 0)
{
    TORCH_CHECK(ref_tensor.is_cuda(), "ref_tensor must be on CUDA");
    c10::cuda::CUDAGuard device_guard(ref_tensor.device());

    const bool is_2d = (grid_t <= 1);
    const int64_t bt = is_2d ? 1 : 2;
    const int64_t bh = is_2d ? 8 : 4;
    const int64_t bw = 8;

    const int64_t nt = (grid_t + bt - 1) / bt;
    const int64_t nh = (grid_h + bh - 1) / bh;
    const int64_t nw = (grid_w + bw - 1) / bw;
    const int64_t num_vid_bricks = nt * nh * nw;

    const int64_t grid_vol = grid_t * grid_h * grid_w;
    const int64_t prefix_sink = (num_sink_tokens < 0) ? (-num_sink_tokens) : 0;
    const int64_t vid_end = prefix_sink + grid_vol;
    const int64_t suffix_count = (seq_len > vid_end) ? (seq_len - vid_end) : 0;
    const int64_t total_sun_tokens = prefix_sink + suffix_count;
    const int64_t num_sun_bricks = (total_sun_tokens + 63) / 64;

    int64_t raw_bricks = num_vid_bricks + num_sun_bricks;
    if (raw_bricks < 2) raw_bricks = 2;
    const int64_t num_kv_bricks = (raw_bricks + 1) & ~int64_t(1);

    auto i32_opts = torch::TensorOptions().device(ref_tensor.device()).dtype(torch::kInt32);
    auto brick_to_seq      = torch::empty({num_kv_bricks * 64}, i32_opts);
    auto brick_valid_count = torch::empty({num_kv_bricks}, i32_opts);
    auto brick_coords      = torch::empty({num_kv_bricks, 4}, i32_opts);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ref_tensor.device().index()).stream();
    launch_build_3d_brick_lut(
        reinterpret_cast<void*>(stream),
        brick_to_seq.data_ptr<int32_t>(),
        brick_valid_count.data_ptr<int32_t>(),
        brick_coords.data_ptr<int32_t>(),
        seq_len,
        grid_t,
        grid_h,
        grid_w,
        num_sink_tokens,
        num_vid_bricks,
        num_kv_bricks
    );

    return {brick_to_seq, brick_valid_count, brick_coords};
}

// Builds a unified brick LUT across `num_segs` ragged variable-length segments
// (`cu_seqlens` `[num_segs + 1]`). Caller aligns `seg_brk_offsets` to multiples
// of `2` (or `16` when Tier-2 Macro-Multipoles are active) so no query super-brick
// or macro-multipole group ever straddles two distinct batch segments.
inline std::vector<torch::Tensor> build_varlen_brick_lut(
    torch::Tensor ref_tensor,
    torch::Tensor cu_seqlens,
    torch::Tensor seg_grids,
    torch::Tensor seg_brk_offsets,
    int64_t num_kv_bricks)
{
    TORCH_CHECK(ref_tensor.is_cuda(), "ref_tensor must be on CUDA");
    c10::cuda::CUDAGuard device_guard(ref_tensor.device());

    torch::Tensor cs_c  = cu_seqlens.to(ref_tensor.device(), torch::kInt32).contiguous();
    torch::Tensor sg_c  = seg_grids.to(ref_tensor.device(), torch::kInt32).contiguous();
    torch::Tensor sbo_c = seg_brk_offsets.to(ref_tensor.device(), torch::kInt32).contiguous();

    const int32_t num_segs = static_cast<int32_t>(sg_c.size(0));
    TORCH_CHECK(cs_c.dim() == 1 && cs_c.size(0) == num_segs + 1, "cu_seqlens must have shape [num_segs + 1]");
    TORCH_CHECK(sg_c.dim() == 2 && sg_c.size(1) == 4, "seg_grids must have shape [num_segs, 4]");
    TORCH_CHECK(sbo_c.dim() == 1 && sbo_c.size(0) == num_segs + 1, "seg_brk_offsets must have shape [num_segs + 1]");

    int64_t eff_bricks = std::max<int64_t>(2, (num_kv_bricks + 1) & ~int64_t(1));
    auto i32_opts = torch::TensorOptions().device(ref_tensor.device()).dtype(torch::kInt32);
    auto brick_to_seq      = torch::empty({eff_bricks * 64}, i32_opts);
    auto brick_valid_count = torch::empty({eff_bricks}, i32_opts);
    auto brick_coords      = torch::empty({eff_bricks, 4}, i32_opts);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ref_tensor.device().index()).stream();
    launch_build_varlen_brick_lut(
        reinterpret_cast<void*>(stream),
        brick_to_seq.data_ptr<int32_t>(),
        brick_valid_count.data_ptr<int32_t>(),
        brick_coords.data_ptr<int32_t>(),
        cs_c.data_ptr<int32_t>(),
        sg_c.data_ptr<int32_t>(),
        sbo_c.data_ptr<int32_t>(),
        num_segs,
        eff_bricks
    );
    return {brick_to_seq, brick_valid_count, brick_coords};
}

// Emits `[2, total_tokens]` (`q_causal_blk`, `k_causal_blk`) temporal block IDs
// for ragged `cu_seqlens` batches where individual segments enable block-causal masking.
inline torch::Tensor build_varlen_token_causal(
    torch::Tensor ref_tensor,
    torch::Tensor cu_seqlens,
    torch::Tensor seg_grids,
    torch::Tensor seg_cblk_frames,
    int64_t total_tokens)
{
    TORCH_CHECK(ref_tensor.is_cuda(), "ref_tensor must be on CUDA");
    c10::cuda::CUDAGuard device_guard(ref_tensor.device());

    torch::Tensor cs_c = cu_seqlens.to(ref_tensor.device(), torch::kInt32).contiguous();
    torch::Tensor sg_c = seg_grids.to(ref_tensor.device(), torch::kInt32).contiguous();
    torch::Tensor cf_c = seg_cblk_frames.to(ref_tensor.device(), torch::kInt32).contiguous();

    const int32_t num_segs = static_cast<int32_t>(sg_c.size(0));
    auto i32_opts = torch::TensorOptions().device(ref_tensor.device()).dtype(torch::kInt32);
    auto out_qk   = torch::empty({2, std::max<int64_t>(0, total_tokens)}, i32_opts);
    if (total_tokens > 0) {
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ref_tensor.device().index()).stream();
        int32_t* q_ptr = out_qk.data_ptr<int32_t>();
        int32_t* k_ptr = q_ptr + total_tokens;
        launch_build_varlen_token_causal(
            reinterpret_cast<void*>(stream),
            q_ptr,
            k_ptr,
            cs_c.data_ptr<int32_t>(),
            sg_c.data_ptr<int32_t>(),
            cf_c.data_ptr<int32_t>(),
            num_segs,
            total_tokens
        );
    }
    return out_qk;
}

// Fused 1-pass `MUFU.TANH` `MOSS-Image` `SiTU` gated FFN activation:
//   Input `up_gate`: `[..., 2 * ffn_dim]` (`BF16`, `FP16`, or `FP32`)
//   Output `act`:    `[..., ffn_dim]` (`(4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(h / 25))`)
inline torch::Tensor moss_situ_ffn_act(torch::Tensor up_gate) {
    TORCH_CHECK(up_gate.is_cuda(), "up_gate must be on CUDA");
    TORCH_CHECK(up_gate.dim() >= 1 && (up_gate.size(-1) % 2) == 0 && up_gate.size(-1) >= 2,
                "Expected up_gate last dimension to be an even integer >= 2 (2 * ffn_dim)");
    c10::cuda::CUDAGuard device_guard(up_gate.device());
    if (!up_gate.is_contiguous()) {
        up_gate = up_gate.contiguous();
    }

    const int type_code = get_dtype_code_3way(up_gate.scalar_type());
    std::vector<int64_t> out_sizes(up_gate.sizes().begin(), up_gate.sizes().end());
    const int64_t ffn_dim = out_sizes.back() / 2;
    out_sizes.back() = ffn_dim;
    auto out = torch::empty(out_sizes, up_gate.options());

    const int64_t num_rows = (ffn_dim > 0) ? (out.numel() / ffn_dim) : 0;
    if (num_rows > 0 && ffn_dim > 0) {
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(up_gate.device().index()).stream();
        launch_moss_situ_ffn_act(
            reinterpret_cast<void*>(stream),
            type_code,
            up_gate.data_ptr(),
            out.data_ptr(),
            num_rows,
            ffn_dim
        );
    }
    return out;
}

} // namespace host
} // namespace ray_attn
