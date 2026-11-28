"""
Standalone drop-in verification suite for the `ray_attn` repository (`python tests/smoke_test.py`).
Tests zero-install import, JIT/cached binary loading, NHD/HND layouts, 3D Video (`D=128`),
2D Dual-Stream MMDiT (`D=64`), 2D Single-Stream `4:1` GQA + Gate (`D=128`), and Out-of-Core Streaming.
"""

import importlib.abc
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import sys

# Ensure standalone smoke testing always exercises real TorchDynamo / custom_op tracing
os.environ.pop("TORCHDYNAMO_DISABLE", None)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if "--from-installed-wheel" in sys.argv:
    _norm_rr = os.path.normcase(REPO_ROOT)
    sys.path[:] = [
        _sp for _sp in sys.path if os.path.normcase(os.path.abspath(_sp or os.getcwd())) != _norm_rr
    ]
elif REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

_POST_PY310_STDLIB_MODULES = {"tomllib"}
_BLOCKED_THIRD_PARTY_ROOTS = {
    "accelerate",
    "comfy",
    "comfy_kitchen",
    "diffusers",
    "einops",
    "gguf",
    "huggingface_hub",
    "numpy",
    "onnx",
    "PIL",
    "safetensors",
    "scipy",
    "transformers",
    "triton",
}


class _NoDepsMetaPathRouter(importlib.abc.MetaPathFinder):
    """PEP-451 `sys.meta_path` quarantine router hiding all non-`stdlib`/non-`torch` third-party packages."""

    def __init__(self, orig_finders, allowed_roots) -> None:
        self._orig_finders = list(orig_finders)
        self._allowed = set(allowed_roots)

    def find_spec(self, fullname: str, path=None, target=None):
        top = fullname.split(".")[0]
        if top in _BLOCKED_THIRD_PARTY_ROOTS:
            return None
        is_allowed_root = (
            top in self._allowed
            or top.startswith("_sysconfigdata")
            or top in ("_osx_support", "_aix_support", "_bootsubprocess")
        )
        if not is_allowed_root:
            return None
        for finder in self._orig_finders:
            find_fn = getattr(finder, "find_spec", None)
            if find_fn is not None:
                spec = find_fn(fullname, path, target)
                if spec is not None:
                    return spec
        return None


def _install_no_deps_quarantine() -> None:
    dist_by_norm = {}
    for _d in importlib.metadata.distributions():
        _nm = (_d.metadata["Name"] or "").strip()
        if _nm:
            dist_by_norm[re.sub(r"[-_.]+", "_", _nm).lower()] = _d

    visited = set()
    queue = ["torch"]
    while queue:
        cur = queue.pop()
        if cur in visited or cur not in dist_by_norm:
            continue
        visited.add(cur)
        for req_line in dist_by_norm[cur].requires or ():
            if "extra ==" in req_line or "extra==" in req_line:
                continue
            m_req = re.match(r"^([A-Za-z0-9_.\-]+)", req_line.strip())
            if m_req:
                dep_norm = re.sub(r"[-_.]+", "_", m_req.group(1)).lower()
                if dep_norm not in _BLOCKED_THIRD_PARTY_ROOTS and dep_norm not in visited:
                    queue.append(dep_norm)

    torch_dep_roots = set()
    for d_norm in visited:
        dist_obj = dist_by_norm[d_norm]
        top_txt = dist_obj.read_text("top_level.txt")
        if top_txt:
            for ln in top_txt.splitlines():
                s = ln.strip().split("/")[0]
                if s:
                    torch_dep_roots.add(s)
        else:
            torch_dep_roots.add(d_norm)
        for f_entry in dist_obj.files or ():
            part0 = f_entry.parts[0] if f_entry.parts else ""
            if part0 and not part0.endswith((".dist-info", ".data")) and part0 != "..":
                stem = part0[:-3] if part0.endswith(".py") else part0.split(".")[0]
                if stem:
                    torch_dep_roots.add(stem)

    allowed = (
        (set(sys.stdlib_module_names) - _POST_PY310_STDLIB_MODULES)
        | (torch_dep_roots - _BLOCKED_THIRD_PARTY_ROOTS)
        | {"torch", "__future__", "ray_attn", "setuptools", "_distutils_hack", "distutils"}
    )
    for _blk in _BLOCKED_THIRD_PARTY_ROOTS:
        sys.modules.pop(_blk, None)
    sys.meta_path[:] = [_NoDepsMetaPathRouter(list(sys.meta_path), allowed)]


if "--no-deps-quarantine" in sys.argv:
    _install_no_deps_quarantine()

import torch  # noqa: E402
import torch._dynamo  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch._dynamo.config.disable = False

import ray_attn  # noqa: E402
from ray_attn import (  # noqa: E402
    CUSTOM_OP_NAMESPACE,
    IMP_CUMULANT_MASS,
    IMP_DENSITY_SPREAD,
    ROPE_INTERLEAVED,
    ROPE_SPLIT_HALF,
    ROPE_SPLIT_PARTIAL_96,
    ROUTER_DEADZONE_MOMENT,
    ROUTER_MAX_MARGIN,
    ROUTER_SOL_ROW_MOMENT,
    RayCogVideoXAttnProcessor,
    RayHunyuanAttnProcessor,
    RayMiniMaxH3AttnProcessor,
    RayStepScheduler,
    RayVarlenTopology,
    build_regional_allow_mask,
    custom_ops,
    dequantize_fp8_output,
    get_default_engine,
    get_ray_ops,
    install_cogvideox_attention,
    install_flux2_attention,
    install_hunyuan_attention,
    install_klein_attention,
    install_ltx_attention,
    install_minimaxh3_attention,
    install_moss_attention,
    install_qwen_image21_attention,
    install_qwen_image_attention,
    install_wan_attention,
    install_zimage_attention,
    is_available,
    moss_situ_ffn_act,
    pack_regional_allow_bits,
    ray_attention,
    ray_ltx_fused_attention,
    ray_mmdit_joint_attention,
    ray_out_of_core_attention,
    ray_single_stream_attention,
    ray_varlen_attention,
    release_workspace,
    set_cogvideox_step_sigma,
    set_hunyuan_step_sigma,
    set_minimaxh3_step_sigma,
    set_moss_step_sigma,
    set_wan_step_sigma,
    uninstall_cogvideox_attention,
    uninstall_flux2_attention,
    uninstall_hunyuan_attention,
    uninstall_ltx_attention,
    uninstall_minimaxh3_attention,
    uninstall_moss_attention,
    uninstall_qwen_image21_attention,
    uninstall_qwen_image_attention,
    uninstall_wan_attention,
    uninstall_zimage_attention,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(1, -1)
    bf = b.float().reshape(1, -1)
    return float(F.cosine_similarity(af, bf).item())


def main() -> None:
    print("==========================================================================")
    print(f"Ray Attention v{ray_attn.__version__} — Standalone Repository Smoke Test")
    print("==========================================================================")
    assert is_available(), "Compatible SM80+ CUDA GPU required for Ray Attention smoke test."

    with torch.inference_mode():
        # 1. 3D Video Dense & Sparse (`NHD` and `HND`, D=128)
        gt, gh, gw = 9, 16, 24
        s_vid = gt * gh * gw
        q = torch.randn(1, s_vid, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.4
        k = q + torch.randn_like(q) * 0.1
        v = torch.randn_like(q) * 0.3
        ref = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
        ).transpose(1, 2).to(torch.bfloat16)

        out_dense = ray_attention(q, k, v, grid_size=(gt, gh, gw), dense_mode=True)
        out_hnd = ray_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            grid_size=(gt, gh, gw), tensor_layout="HND", dense_mode=True,
        )
        c_dense = _cos_sim(out_dense, ref)
        c_hnd = _cos_sim(out_hnd.transpose(1, 2), ref)
        print(f"[01/52] 3D Video DenseMMA (NHD & HND, D=128)    : CosSim = {c_dense:.6f} | HND = {c_hnd:.6f}")
        assert c_dense > 0.9990 and c_hnd > 0.9990

        # 2. 2D Dual-Stream MMDiT (`SD 3.5` D=64, B=2 CFG)
        qi = torch.randn(2, 4096, 16 * 64, device="cuda", dtype=torch.bfloat16) * 0.3
        ki = qi + torch.randn_like(qi) * 0.08
        vi = torch.randn_like(qi) * 0.25
        qt = torch.randn(2, 154, 16 * 64, device="cuda", dtype=torch.bfloat16) * 0.3
        kt = qt + torch.randn_like(qt) * 0.08
        vt = torch.randn_like(qt) * 0.25
        w64 = torch.ones(64, device="cuda", dtype=torch.float32)

        def _rn(x):
            xv = x.view(2, -1, 16, 64).float()
            return F.rms_norm(xv, (64,), weight=w64, eps=1e-6)

        q_cat = torch.cat([_rn(qi), _rn(qt)], dim=1).transpose(1, 2)
        k_cat = torch.cat([_rn(ki), _rn(kt)], dim=1).transpose(1, 2)
        v_cat = torch.cat([vi.view(2, -1, 16, 64).float(), vt.view(2, -1, 16, 64).float()], dim=1).transpose(1, 2)
        ref_cat = F.scaled_dot_product_attention(q_cat, k_cat, v_cat, scale=1.0 / math.sqrt(64.0)).transpose(1, 2)
        oi, ot = ray_mmdit_joint_attention(
            qi, ki, vi, qt, kt, vt,
            grid_hw=(64, 64), head_dim=64,
            wq_img=w64, wk_img=w64, wq_txt=w64, wk_txt=w64,
            dense_mode=True,
        )
        c_mmdit_i = _cos_sim(oi, ref_cat[:, :4096])
        c_mmdit_t = _cos_sim(ot, ref_cat[:, 4096:])
        print(f"[02/52] 2D Dual-Stream MMDiT (D=64, B=2 CFG)    : ImgCos = {c_mmdit_i:.6f} | TxtCos = {c_mmdit_t:.6f}")
        assert c_mmdit_i > 0.9990 and c_mmdit_t > 0.9990

        # 3. 2D Single-Stream `4:1` GQA + Fused Sigmoid Gate (`Krea 2` D=128)
        s_ss = 32 + 32 * 32
        qs = torch.randn(1, s_ss, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        ks = torch.randn(1, s_ss, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        vs = torch.randn(1, s_ss, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        gate = torch.randn(1, s_ss, 16 * 128, device="cuda", dtype=torch.bfloat16)
        w128 = torch.ones(128, device="cuda", dtype=torch.float32) * 1.25

        qr = F.rms_norm(qs.float(), (128,), weight=w128, eps=1e-5).transpose(1, 2)
        kr = F.rms_norm(ks.float(), (128,), weight=w128, eps=1e-5).transpose(1, 2).repeat_interleave(4, dim=1)
        vr = vs.float().transpose(1, 2).repeat_interleave(4, dim=1)
        ref_ss = (
            F.scaled_dot_product_attention(qr, kr, vr).transpose(1, 2).reshape(1, s_ss, 16 * 128).to(torch.bfloat16)
            * torch.sigmoid(gate)
        )
        out_ss = ray_single_stream_attention(
            qs.clone(), ks.clone(), vs,
            grid_hw=(32, 32), prefix_tokens=32, head_dim=128,
            wq=w128, wk=w128, eps=1e-5, rope_mode=ROPE_INTERLEAVED,
            gate_logits=gate, dense_mode=True,
        ).view(1, s_ss, 16 * 128)
        c_ss = _cos_sim(out_ss, ref_ss)
        print(f"[03/52] 2D Single-Stream 4:1 GQA + Gate (D=128) : CosSim = {c_ss:.6f}")
        assert c_ss > 0.9990

        # 4. Out-of-Core Streaming from Pinned CPU RAM
        grid_ooc = (24, 16, 16)
        fq = F.interpolate(torch.randn(4, 128, 6, 4, 4, device="cuda"), size=grid_ooc, mode="trilinear", align_corners=False)
        fv = F.interpolate(torch.randn(4, 128, 6, 4, 4, device="cuda"), size=grid_ooc, mode="trilinear", align_corners=False)
        q_ooc = (fq.view(1, 4, 128, -1).permute(0, 3, 1, 2).contiguous() * 0.6).to(torch.bfloat16)
        k_ooc = (q_ooc.float() + torch.randn_like(q_ooc, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        v_ooc = (fv.view(1, 4, 128, -1).permute(0, 3, 1, 2).contiguous() * 0.5).to(torch.bfloat16)

        q_cpu = q_ooc.cpu().pin_memory()
        k_cpu = k_ooc.cpu().pin_memory()
        v_cpu = v_ooc.cpu().pin_memory()
        out_ooc = ray_out_of_core_attention(
            q_cpu, k_cpu, v_cpu, grid_size=grid_ooc, query_slabs=4, halo_pad_slabs=2, max_active_bricks=32
        )
        out_inmem = ray_attention(
            q_ooc, k_ooc, v_ooc,
            grid_size=grid_ooc, radius_t=1, radius_h=1, radius_w=1, sem_margin=1.35, max_active_bricks=32,
        ).cpu()
        c_ooc = _cos_sim(out_ooc, out_inmem)
        print(f"[04/52] Out-of-Core Pinned CPU->GPU Streaming   : Cos(vs InMem) = {c_ooc:.6f}")
        assert c_ooc > 0.9990

        # 5. Extreme Outlier WHT-INT8 / Exact-Partition FP8 SQNR + Strided Single-Stream + Flux2 API
        assert callable(install_flux2_attention) and callable(uninstall_flux2_attention)
        assert install_klein_attention is install_flux2_attention
        torch.manual_seed(42)
        q_outl = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.15
        k_outl = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.15
        v_outl = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.25
        q_outl[:, :, :, 0] *= 25.0
        k_outl[:, :, :, 0] *= 25.0
        v_outl[:, 0, :, :] *= 40.0
        ref_outl = F.scaled_dot_product_attention(
            q_outl.transpose(1, 2).float(), k_outl.transpose(1, 2).float(), v_outl.transpose(1, 2).float()
        ).transpose(1, 2)
        cand_outl = ray_attention(q_outl, k_outl, v_outl, grid_hw=(32, 32), dense_mode=True).float()
        sqnr_db = 10.0 * math.log10(ref_outl.pow(2).sum().item() / ((cand_outl - ref_outl).pow(2).sum().item() + 1e-20))
        cs_f32 = get_ray_ops().pack_ltx_rope(
            torch.eye(2, device="cuda", dtype=torch.float32).view(1, 1, 1, 1, 2, 2).expand(1, 1024, 1, 64, 2, 2).contiguous(),
            False,
        )
        assert cs_f32.dtype == torch.float32
        lin1_packed = torch.cat([q_outl.view(1, 1024, 2048), k_outl.view(1, 1024, 2048), v_outl.view(1, 1024, 2048), torch.zeros(1, 1024, 2048, device="cuda", dtype=torch.bfloat16)], dim=-1)
        out_strided = ray_single_stream_attention(
            lin1_packed[:, :, :2048], lin1_packed[:, :, 2048:4096], lin1_packed[:, :, 4096:6144],
            grid_hw=(32, 32), head_dim=128, cos_sin_q=cs_f32, rope_mode=ROPE_INTERLEAVED, dense_mode=True,
        )
        c_strided = _cos_sim(out_strided, ref_outl)
        print(f"[05/52] WHT-INT8 Outlier SQNR & Strided Flux2 SS: SQNR = {sqnr_db:.2f} dB | StridedCos = {c_strided:.6f}")
        assert sqnr_db >= 36.0 and c_strided > 0.9995

    # 6. End-to-End Sparse + Multipole Autograd (`.backward()` across Single-Stream, MMDiT, & LTX)
    eng = get_default_engine()
    s_bwd = 32 + 32 * 32
    packed_b = (torch.randn(1, s_bwd, (16 + 4 + 4) * 128, device="cuda", dtype=torch.bfloat16) * 0.35).requires_grad_(True)
    wq_b = torch.ones(128, device="cuda", dtype=torch.float32, requires_grad=True)
    wk_b = torch.ones(128, device="cuda", dtype=torch.float32, requires_grad=True)
    g_b = torch.randn(1, s_bwd, 16 * 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c_b = torch.randn(1, s_bwd, 1, 64, device="cuda")
    s_b = torch.randn(1, s_bwd, 1, 64, device="cuda")
    n_b = torch.hypot(c_b, s_b).clamp_min(1e-6)
    cs_b = eng.pack_cos_sin(c_b / n_b, s_b / n_b, split_pe=False)

    out_b = ray_single_stream_attention(
        packed_b[:, :, :2048], packed_b[:, :, 2048:2560], packed_b[:, :, 2560:3072],
        grid_hw=(32, 32), prefix_tokens=32, head_dim=128,
        wq=wq_b, wk=wk_b, eps=1e-5, cos_sin_q=cs_b, rope_mode=ROPE_INTERLEAVED, gate_logits=g_b,
        dense_mode=False, radius_h=2, radius_w=2,
    )
    do_b = torch.randn_like(out_b)
    (out_b.float() * do_b.float()).sum().backward()

    packed_r = packed_b.detach().clone().requires_grad_(True)
    wq_r = wq_b.detach().clone().requires_grad_(True)
    wk_r = wk_b.detach().clone().requires_grad_(True)
    g_r = g_b.detach().clone().requires_grad_(True)
    qf_r = F.rms_norm(packed_r[:, :, :2048].view(1, s_bwd, 16, 128).float(), (128,), wq_r, 1e-5)
    kf_r = F.rms_norm(packed_r[:, :, 2048:2560].view(1, s_bwd, 4, 128).float(), (128,), wk_r, 1e-5)
    cf, sf = cs_b[..., 0::2], cs_b[..., 1::2]
    qf_rot = torch.stack([cf * qf_r[..., 0::2] - sf * qf_r[..., 1::2], sf * qf_r[..., 0::2] + cf * qf_r[..., 1::2]], dim=-1).flatten(-2)
    kf_rot = torch.stack([cf * kf_r[..., 0::2] - sf * kf_r[..., 1::2], sf * kf_r[..., 0::2] + cf * kf_r[..., 1::2]], dim=-1).flatten(-2)
    vf_r = packed_r[:, :, 2560:3072].view(1, s_bwd, 4, 128).float()
    o_r = F.scaled_dot_product_attention(
        qf_rot.transpose(1, 2), kf_rot.transpose(1, 2).repeat_interleave(4, dim=1), vf_r.transpose(1, 2).repeat_interleave(4, dim=1)
    ).transpose(1, 2) * torch.sigmoid(g_r.float().view(1, s_bwd, 16, 128))
    (o_r * do_b.float()).sum().backward()

    c_bwd_qkv = _cos_sim(packed_b.grad, packed_r.grad)
    c_bwd_w = min(_cos_sim(wq_b.grad, wq_r.grad), _cos_sim(wk_b.grad, wk_r.grad))

    # Also verify `ray_ltx_fused_attention` `.backward()`
    ql = (torch.randn(1, 512, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    kl = (torch.randn(1, 512, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    vl = (torch.randn(1, 512, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    wql = torch.ones(512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wkl = torch.ones(512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ol = ray_ltx_fused_attention(ql, kl, vl, wql, wkl, grid_size=(2, 16, 16), rope_mode=ROPE_SPLIT_HALF, dense_mode=False)
    ol.float().mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in (ql, kl, vl, wql, wkl))

    print(f"[06/52] Sparse+Multipole Autograd (.backward()) : QKV_Cos = {c_bwd_qkv:.6f} | NormW_Cos = {c_bwd_w:.6f}")
    assert c_bwd_qkv > 0.9990 and c_bwd_w > 0.9990

    # 7. `RayStepScheduler` + `torch.library.custom_op` (`torch.compile(fullgraph=True)` & CUDAGraph)
    assert CUSTOM_OP_NAMESPACE == "ray_attn"
    sched = RayStepScheduler.for_flux2(8, 24, preset="Quality")
    p_hi = sched.resolve_2d(3, 0.96, 264, 16384)
    p_lo = sched.resolve_2d(3, 0.40, 264, 16384)
    p_anc = sched.resolve_2d(6, 0.40, 264, 16384)
    assert p_hi.dense_mode and (not p_lo.dense_mode) and p_anc.dense_mode
    sched_4b = RayStepScheduler.for_flux2(5, 20, preset="Quality")
    sched_4b_f = RayStepScheduler.for_flux2(5, 20, preset="Fast")
    assert sched_4b.resolve_2d(18, 0.65, 264, 16384).dense_mode and (not sched_4b.resolve_2d(24, 0.65, 264, 16384).dense_mode)
    assert sched_4b_f.resolve_2d(18, 0.40, 264, 16384).dense_mode and (not sched_4b_f.resolve_2d(3, 0.40, 264, 16384).dense_mode)
    torch.library.opcheck(
        custom_ops.pack_cos_sin,
        (torch.randn(1, 128, 1, 64, device="cuda"), torch.randn(1, 128, 1, 64, device="cuda"), True),
    )
    with torch.no_grad():
        qc = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        kc = torch.randn_like(qc) * 0.3
        vc = torch.randn_like(qc) * 0.3
        exp = torch._dynamo.explain(lambda a, b, c: ray_attention(a, b, c, grid_hw=(16, 16)))(qc, kc, vc)
        assert exp.graph_count == 1 and exp.graph_break_count == 0
        cg = torch.cuda.CUDAGraph()
        s_cg = torch.cuda.Stream()
        s_cg.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cg):
            _ = ray_attention(qc, kc, vc, grid_hw=(16, 16))
        torch.cuda.current_stream().wait_stream(s_cg)
        with torch.cuda.graph(cg):
            cg_out = ray_attention(qc, kc, vc, grid_hw=(16, 16))
        release_workspace()
        cg.replay()
        c_cg = _cos_sim(cg_out, ray_attention(qc, kc, vc, grid_hw=(16, 16)))
    print(f"[07/52] Scheduler + custom_op + CUDAGraph  : graphs={exp.graph_count}, breaks={exp.graph_break_count} | CGCos = {c_cg:.6f}")
    assert c_cg > 0.9999

    # 8. Deterministic `Q40.23` `mu_K` + `for_zimage` / `for_qwen_image` / `for_ltx`
    assert callable(install_qwen_image_attention) and callable(uninstall_qwen_image_attention)
    assert callable(install_qwen_image21_attention) and callable(uninstall_qwen_image21_attention)
    assert callable(install_ltx_attention) and callable(uninstall_ltx_attention)
    sl = RayStepScheduler.for_ltx(48, preset="Quality")
    assert sl.resolve_3d(24, 0.909, 270, 17136).dense_mode
    assert not sl.resolve_3d(45, 0.909, 270, 17136).dense_mode
    assert sl.resolve_3d(45, 0.99375, 1134, 62622).dense_mode
    assert sl.resolve_3d(24, 0.909, 1134, 62622).dense_mode
    assert not sl.resolve_3d(45, 0.909, 1134, 62622).dense_mode
    sq = RayStepScheduler.for_qwen_image(32, preset="Quality")
    assert sq.resolve_2d(12, 0.40, 260, 16384).dense_mode
    assert not sq.resolve_2d(22, 0.40, 260, 16384).dense_mode
    assert sq.resolve_2d(22, 0.40, 68, 4096).dense_mode
    sz = RayStepScheduler.for_zimage(2, 30, preset="Quality")
    assert sz.resolve_2d(22, 0.40, 258, 16384).dense_mode
    assert not sz.resolve_2d(5, 0.40, 258, 16384).dense_mode
    assert sz.resolve_2d(5, 0.40, 66, 4096).dense_mode
    with torch.no_grad():
        qd = torch.randn(1, 4160, 30 * 128, device="cuda", dtype=torch.bfloat16) * 0.4
        kd = torch.randn_like(qd) * 0.4
        vd = torch.randn_like(qd) * 0.4
        wqd = torch.ones(128, device="cuda", dtype=torch.float32) * 3.5
        wkd = torch.ones(128, device="cuda", dtype=torch.float32) * 4.2
        csd = torch.randn(1, 4160, 1, 128, device="cuda", dtype=torch.float32)
        o_det0 = ray_single_stream_attention(
            qd, kd, vd, grid_hw=(64, 64), suffix_tokens=64, head_dim=128,
            wq=wqd, wk=wkd, cos_sin_q=csd, rope_mode=ROPE_INTERLEAVED, dense_mode=True,
        )
        max_det_diff = 0.0
        for _ in range(4):
            o_det_i = ray_single_stream_attention(
                qd, kd, vd, grid_hw=(64, 64), suffix_tokens=64, head_dim=128,
                wq=wqd, wk=wkd, cos_sin_q=csd, rope_mode=ROPE_INTERLEAVED, dense_mode=True,
            )
            max_det_diff = max(max_det_diff, float((o_det0 - o_det_i).abs().max().item()))
    print(f"[08/52] Deterministic Q40.23 + ZImage Sched: MaxRunDiff = {max_det_diff:.8f}")
    assert max_det_diff == 0.0

    # 9. 4-Warp 2-CTA/SM `ray_attn_dense_mma_fwd_kernel` + 2D Multi-CTA `compute_head_stats_2d_nhd`
    with torch.no_grad():
        ops = get_ray_ops()
        occ_128 = int(ops.get_dense_mma_occupancy(128))
        occ_64 = int(ops.get_dense_mma_occupancy(64))
        q15 = torch.randn(1, 4096, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.35
        k15 = q15 + torch.randn_like(q15) * 0.1
        v15 = torch.randn_like(q15) * 0.3
        ref15 = F.scaled_dot_product_attention(
            q15.transpose(1, 2).float(), k15.transpose(1, 2).float(), v15.transpose(1, 2).float()
        ).transpose(1, 2)
        o15_a = ray_attention(q15, k15, v15, grid_hw=(64, 64), dense_mode=True)
        o15_b = ray_attention(q15, k15, v15, grid_hw=(64, 64), dense_mode=True)
        c15 = _cos_sim(o15_a, ref15)
        diff15 = float((o15_a - o15_b).abs().max().item())
    print(
        f"[09/52] 2-CTA/SM DenseMMA + 2D HeadStats   : "
        f"Occ(D128={occ_128}, D64={occ_64}) | Cos = {c15:.6f} | Diff = {diff15:.8f}"
    )
    assert occ_128 >= 2 and occ_64 >= 2 and c15 > 0.9990 and diff15 == 0.0

    # 10. Blackwell `SM120a` Block-Scaled `MXFP8` PV (`QMMA.SF.16832.F32`) + 2-CTA/SM `SparseMMA`
    with torch.no_grad():
        s_occ_128 = int(ops.get_sparse_mma_occupancy(128))
        s_occ_64 = int(ops.get_sparse_mma_occupancy(64))
        fq16 = F.interpolate(torch.randn(1, 8 * 128, 4, 4, 4, device="cuda"), size=(16, 16, 16), mode="trilinear", align_corners=False)
        q16 = (fq16.view(1, 8, 128, -1).permute(0, 3, 1, 2).contiguous() * 0.5).to(torch.bfloat16)
        k16 = (q16.float() * 0.8 + torch.randn_like(q16, dtype=torch.float32) * 0.15).to(torch.bfloat16)
        v16 = torch.randn_like(q16) * 0.35
        ref16 = F.scaled_dot_product_attention(
            q16.transpose(1, 2).float(), k16.transpose(1, 2).float(), v16.transpose(1, 2).float()
        ).transpose(1, 2)
        o16_a = ray_attention(
            q16, k16, v16, grid_size=(16, 16, 16), dense_mode=False,
            radius_t=2, radius_h=2, radius_w=2, sem_margin=1.4, max_active_bricks=24,
            use_multipole=True, adaptive_heads=True,
        )
        o16_b = ray_attention(
            q16, k16, v16, grid_size=(16, 16, 16), dense_mode=False,
            radius_t=2, radius_h=2, radius_w=2, sem_margin=1.4, max_active_bricks=24,
            use_multipole=True, adaptive_heads=True,
        )
        c16 = _cos_sim(o16_a, ref16)
        diff16 = float((o16_a - o16_b).abs().max().item())
    print(
        f"[10/52] SM120a MXFP8 PV + 2-CTA/SM Sparse : "
        f"Occ(D128={s_occ_128}, D64={s_occ_64}) | Cos = {c16:.6f} | Diff = {diff16:.8f}"
    )
    assert s_occ_128 >= 2 and s_occ_64 >= 2 and c16 > 0.9950 and diff16 == 0.0

    # 11. Native BF16 `pack_ltx_rope(keep_dtype=True)` + `>86K` 30s LTX Scheduler Anchors
    with torch.no_grad():
        rot_bf16 = torch.randn(1, 256, 8, 64, 2, 2, device="cuda", dtype=torch.bfloat16)
        rot_bf16[..., 0, 1] = -rot_bf16[..., 1, 0]
        rot_bf16[..., 1, 1] = rot_bf16[..., 0, 0]
        rot_bf16 = rot_bf16.contiguous()
        cs161_f32 = custom_ops.pack_ltx_rope(rot_bf16, True, False)
        cs161_bf16 = custom_ops.pack_ltx_rope(rot_bf16, True, True)
        assert cs161_f32.dtype == torch.float32 and cs161_bf16.dtype == torch.bfloat16
        assert float((cs161_bf16.float() - cs161_f32).abs().max().item()) == 0.0
        q161 = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.35
        k161 = torch.randn_like(q161) * 0.35
        v161 = torch.randn_like(q161) * 0.35
        wq161 = torch.ones(8 * 128, device="cuda", dtype=torch.bfloat16)
        wk161 = torch.ones(8 * 128, device="cuda", dtype=torch.bfloat16)
        o161_f32 = ray_ltx_fused_attention(
            q161.clone(), k161.clone(), v161.clone(), wq161, wk161,
            grid_size=(1, 16, 16), cos_sin_q=cs161_f32, rope_mode=ROPE_SPLIT_HALF, dense_mode=False,
        )
        o161_bf16 = ray_ltx_fused_attention(
            q161.clone(), k161.clone(), v161.clone(), wq161, wk161,
            grid_size=(1, 16, 16), cos_sin_q=cs161_bf16, rope_mode=ROPE_SPLIT_HALF, dense_mode=False,
        )
        rope_bf16_diff = float((o161_f32.float() - o161_bf16.float()).abs().max().item())
        sl30 = RayStepScheduler.for_ltx(48, preset="Quality")
        assert sl30.resolve_3d(10, 0.9875, 1728, 95760).dense_mode
        assert sl30.resolve_3d(1, 0.725, 1728, 95760).dense_mode
        assert sl30.resolve_3d(27, 0.725, 1728, 95760).dense_mode
        assert not sl30.resolve_3d(45, 0.725, 1728, 95760).dense_mode
        assert sl30.resolve_3d(2, 0.85, 504, 32256).dense_mode
        assert not sl30.resolve_3d(2, 0.725, 504, 32256).dense_mode
    print(f"[11/52] Native BF16 RoPE + 30s LTX Sched: BF16vsFP32_Diff = {rope_bf16_diff:.8f}")
    assert rope_bf16_diff == 0.0

    # 12. `ray_attn_ltx_rmsnorm_rope_inplace` + Duck-Typed `GuideAttentionMask` LSE Sink Merge
    with torch.no_grad():
        class _DuckGuideMask:
            def __init__(self, total_t, g_start, t_cnt, w):
                self.guide_start = g_start
                self.tracked_count = t_cnt
                lw = torch.log(w.float().clamp_min(1e-30)).to(w.dtype)
                self.noisy_mask = torch.zeros((1, 1, 1, total_t), device=w.device, dtype=w.dtype)
                self.noisy_mask[:, :, :, g_start : g_start + t_cnt] = lw.view(1, 1, 1, -1)

        class _DuckAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.heads = 4
                self.dim_head = 128
                self.q_norm = torch.nn.RMSNorm(512, eps=1e-5, device="cuda", dtype=torch.bfloat16)
                self.k_norm = torch.nn.RMSNorm(512, eps=1e-5, device="cuda", dtype=torch.bfloat16)
                self.to_q = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
                self.to_k = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
                self.to_v = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
                self.to_gate_logits = torch.nn.Linear(512, 4, device="cuda", dtype=torch.bfloat16)
                self.to_out = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)

            def forward(self, x, context=None, mask=None, pe=None, k_pe=None, transformer_options={}):
                q = self.q_norm(self.to_q(x)).view(1, -1, 4, 128).transpose(1, 2).float()
                k = self.k_norm(self.to_k(x)).view(1, -1, 4, 128).transpose(1, 2).float()
                v = self.to_v(x).view(1, -1, 4, 128).transpose(1, 2).float()
                gs = mask.guide_start
                lw = mask.noisy_mask[:, :, :, gs:].float()
                m_full = torch.zeros((1, 1, q.size(2), k.size(2)), device=x.device, dtype=torch.float32)
                m_full[:, :, :gs, gs:] = lw
                m_full[:, :, gs:, :gs] = lw.transpose(-2, -1)
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=m_full).transpose(1, 2).to(torch.bfloat16)
                o = o * (2.0 * torch.sigmoid(self.to_gate_logits(x)).unsqueeze(-1))
                return self.to_out(o.reshape(1, -1, 512))

        class _DuckModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                blk = torch.nn.Module()
                blk.attn1 = _DuckAttn()
                self.transformer_blocks = torch.nn.ModuleList([blk])

        dm = _DuckModel()
        xg = torch.randn(1, 512 + 64, 512, device="cuda", dtype=torch.bfloat16) * 0.35
        gm = _DuckGuideMask(576, 512, 64, torch.full((1, 64), 0.35, device="cuda", dtype=torch.bfloat16))
        t_o = {"grid_size": (2, 16, 16), "num_guide_tokens": 64, "is_video_self_attn": True}
        ref_gm = dm.transformer_blocks[0].attn1(xg, mask=gm, transformer_options=t_o)
        install_ltx_attention(dm, preset="Dense")
        out_gm = dm.transformer_blocks[0].attn1(xg, mask=gm, transformer_options=t_o)
        c_gm = _cos_sim(out_gm, ref_gm)
    print(f"[12/52] GuideAttentionMask LSE Sink Merge: CosSim = {c_gm:.6f}")
    assert c_gm > 0.9995

    # 13. Periodic 8-Slab Temporal Anchors + `grid_t`-Aware Two-Pass Scheduler + Full-Res Sink Grid Inference
    with torch.no_grad():
        topo_30s = eng.get_topology(
            torch.empty(1, 23940, 4, 128, device="cuda", dtype=torch.bfloat16),
            23940,
            (95, 12, 21),
            num_sink_tokens=0,
        )
        anc_slabs = sorted({int(c[0]) for c in topo_30s.brick_coords.cpu().tolist() if int(c[3]) == 1})
        assert anc_slabs == [0, 8, 16, 24, 32, 40, 47], f"Unexpected 30s anchor slabs: {anc_slabs}"

        sl_v163 = RayStepScheduler.for_ltx(48, preset="Quality")
        assert sl_v163.resolve_3d(10, 0.975, 1728, 95760, grid_t=95).dense_mode
        assert sl_v163.resolve_3d(10, 0.725, 432, 23940, grid_t=95).dense_mode
        assert sl_v163.resolve_3d(10, 0.850, 1728, 95760, grid_t=95).radius_t == 3
        assert sl_v163.resolve_3d(10, 0.725, 1728, 95760, grid_t=95).radius_t == 2

        class _DuckFullResSinkModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                blk = torch.nn.Module()
                blk.attn1 = _DuckAttn()
                self.transformer_blocks = torch.nn.ModuleList([blk])
                self.patchifier = type("_P", (), {"patch_size": (1, 1, 1)})()

            def _process_transformer_blocks(
                self, x, context, attention_mask, timestep, pe, transformer_options={}, self_attention_mask=None, **kwargs
            ):
                return self.transformer_blocks[0].attn1(
                    x, mask=self_attention_mask, transformer_options=transformer_options
                )

        dms = _DuckFullResSinkModel()
        # 4 video frames (4 * 8 * 8 = 256) + 1 full-res Identity Sink frame (1 * 8 * 8 = 64) = 320 tokens (divisible by 64!)
        x_sink = torch.randn(1, 320, 512, device="cuda", dtype=torch.bfloat16) * 0.35
        gm_sink = _DuckGuideMask(320, 256, 64, torch.full((1, 64), 0.65, device="cuda", dtype=torch.bfloat16))
        ref_sink = dms._process_transformer_blocks(
            x_sink, None, None, None, None,
            transformer_options={"v_orig_shape": (1, 128, 5, 8, 8), "is_video_self_attn": True},
            self_attention_mask=gm_sink,
        )
        install_ltx_attention(dms, preset="Dense")
        # Intercept state inside attn1 to verify _wrapped_process_blocks inferred (4, 8, 8) instead of (5, 8, 8)
        recorded_grids = []
        orig_attn_fwd = dms.transformer_blocks[0].attn1.forward

        def _spy_fwd(*a, **kw):
            recorded_grids.append(dms._ray_attn_state.get("grid_size"))
            return orig_attn_fwd(*a, **kw)

        dms.transformer_blocks[0].attn1.forward = _spy_fwd
        out_sink = dms._process_transformer_blocks(
            x_sink, None, None, None, None,
            transformer_options={"v_orig_shape": (1, 128, 5, 8, 8), "is_video_self_attn": True},
            self_attention_mask=gm_sink,
        )
        c_sink = _cos_sim(out_sink, ref_sink)
        assert recorded_grids == [(4, 8, 8)], f"Expected inferred grid (4, 8, 8), got {recorded_grids}"
    print(f"[13/52] 8-Slab Anchors + FullResSink Grid: Anchors={len(anc_slabs)} | Grid={recorded_grids[0]} | Cos={c_sink:.6f}")
    assert c_sink > 0.9995

    # 14. Causal & Block-Causal Temporal Masking (Zero Future Leak Fwd+Bwd) + `Wan 2.1 / 2.2` Adapter + Odd-Seq RoPE
    assert callable(install_wan_attention) and callable(uninstall_wan_attention) and callable(set_wan_step_sigma)
    sw_sched = RayStepScheduler.for_wan(30, preset="Quality")
    assert sw_sched.resolve_3d(25, 0.80, 512, 32760).dense_mode
    assert not sw_sched.resolve_3d(28, 0.80, 512, 32760).dense_mode

    grid_c = (6, 8, 8)
    s_c = 6 * 8 * 8
    cut_c = 2 * 2 * 64  # 2 blocks of `causal_block_frames=2` -> 256 past tokens
    qc17 = (torch.randn(1, s_c, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    kc17 = (torch.randn(1, s_c, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    vc17 = torch.clamp(torch.randn(1, s_c, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.4, -1.5, 1.5)
    vc17[:, 0, :, 0] = 2.0
    vc17 = vc17.detach().clone().requires_grad_(True)
    wqc17 = torch.ones(512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wkc17 = torch.ones(512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    oc_sp = ray_ltx_fused_attention(
        qc17, kc17, vc17, wqc17, wkc17, grid_size=grid_c,
        dense_mode=False, max_active_bricks=4, causal_block_frames=2,
    )
    (oc_sp[:, :cut_c] * torch.randn_like(oc_sp[:, :cut_c])).sum().backward()
    fut_grad_max = max(
        float(qc17.grad[:, cut_c:].float().abs().max().item()),
        float(kc17.grad[:, cut_c:].float().abs().max().item()),
        float(vc17.grad[:, cut_c:].float().abs().max().item()),
    )
    assert fut_grad_max == 0.0, f"Expected exact 0.0 future gradient leak, got {fut_grad_max}"

    with torch.no_grad():
        kc17_pert = kc17.detach().clone()
        kc17_pert[:, cut_c:] = torch.randn_like(kc17_pert[:, cut_c:]) * 150.0
        oc_p1 = ray_ltx_fused_attention(
            qc17.detach().clone(), kc17.detach().clone(), vc17.detach(), wqc17.detach(), wkc17.detach(),
            grid_size=grid_c, dense_mode=False, max_active_bricks=4, causal_block_frames=2,
        )
        oc_p2 = ray_ltx_fused_attention(
            qc17.detach().clone(), kc17_pert, vc17.detach(), wqc17.detach(), wkc17.detach(),
            grid_size=grid_c, dense_mode=False, max_active_bricks=4, causal_block_frames=2,
        )
        fwd_leak_17 = float((oc_p1[:, :cut_c].float() - oc_p2[:, :cut_c].float()).abs().max().item())
        assert fwd_leak_17 == 0.0

        # Odd-sequence >1024 (`5x11x19 = 1045`) in-brick `ROPE_SPLIT_HALF` warp-convergence guard
        q_odd = torch.randn(1, 1045, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.35
        ang_odd = torch.randn(1, 1045, 4, 64, device="cuda", dtype=torch.float32)
        cs_odd = eng.pack_cos_sin(ang_odd.cos(), ang_odd.sin(), split_pe=True)
        _ = ray_attention(
            q_odd, q_odd, q_odd, grid_size=(5, 11, 19),
            cos_sin_q=cs_odd, cos_sin_k=cs_odd, rope_mode=ROPE_SPLIT_HALF, dense_mode=True,
        )

        # Duck-typed DiffSynth-style `WanModel` install / parity / uninstall check
        class _DuckWanSelfAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = 4
                self.head_dim = 128
                self.q = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
                self.k = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
                self.v = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
                self.o = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
                self.norm_q = torch.nn.RMSNorm(512, eps=1e-6, device="cuda", dtype=torch.bfloat16)
                self.norm_k = torch.nn.RMSNorm(512, eps=1e-6, device="cuda", dtype=torch.bfloat16)

            def forward(self, x, freqs):
                b, s, _ = x.shape
                q = F.rms_norm(self.q(x).float(), (512,), self.norm_q.weight.float(), 1e-6).to(x.dtype).view(b, s, 4, 128)
                k = F.rms_norm(self.k(x).float(), (512,), self.norm_k.weight.float(), 1e-6).to(x.dtype).view(b, s, 4, 128)
                v = self.v(x).view(b, s, 4, 128)
                qc = torch.view_as_complex(q.double().reshape(b, s, 4, 64, 2))
                kc = torch.view_as_complex(k.double().reshape(b, s, 4, 64, 2))
                q = torch.view_as_real(qc * freqs.unsqueeze(0)).flatten(-2).to(x.dtype)
                k = torch.view_as_real(kc * freqs.unsqueeze(0)).flatten(-2).to(x.dtype)
                out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
                return self.o(out.reshape(b, s, 512))

        class _DuckWanModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embedding = torch.nn.Conv3d(16, 512, (1, 2, 2), (1, 2, 2), device="cuda", dtype=torch.bfloat16)
                blk = torch.nn.Module()
                blk.self_attn = _DuckWanSelfAttn()
                self.blocks = torch.nn.ModuleList([blk])

            def forward(self, x5d, timestep, freqs):
                tokens = self.patch_embedding(x5d).flatten(2).transpose(1, 2).contiguous()
                return self.blocks[0].self_attn(tokens, freqs)

        wm = _DuckWanModel().eval()
        xw = torch.randn(1, 16, 4, 16, 16, device="cuda", dtype=torch.bfloat16) * 0.35
        fw = torch.polar(torch.ones((256, 1, 64), device="cuda", dtype=torch.float64), torch.randn((256, 1, 64), device="cuda", dtype=torch.float64))
        ts_w = torch.tensor([850.0], device="cuda")
        yw_ref = wm(xw, ts_w, fw)
        install_wan_attention(wm, preset="Dense")
        set_wan_step_sigma(wm, 0.85)
        yw_ray = wm(xw, ts_w, fw)
        uninstall_wan_attention(wm)
        yw_rest = wm(xw, ts_w, fw)
        c_wan = _cos_sim(yw_ray, yw_ref)
        wan_rest_diff = float((yw_ref.float() - yw_rest.float()).abs().max().item())
    print(f"[14/52] Causal ZeroLeak + Wan 2.1/2.2    : FwdBwdLeak=0.0 | WanCos={c_wan:.6f} | RestoreDiff={wan_rest_diff:.6f}")
    assert c_wan > 0.9995 and wan_rest_diff == 0.0

    # 15. Extended Head Dims (`D=96, 256`) + Native `WHT + FP8` QK (`qk_fp8=True`) + Fused `FP8` Epilogue (`return_fp8=True`)
    occ96_d = int(ops.get_dense_mma_occupancy(96))
    occ96_s = int(ops.get_sparse_mma_occupancy(96))
    occ256_d = int(ops.get_dense_mma_occupancy(256))
    occ256_s = int(ops.get_sparse_mma_occupancy(256))
    assert occ96_d >= 2 and occ96_s >= 2 and occ256_d >= 1 and occ256_s >= 1

    min_d96_256_cos = 1.0
    min_fp8_ep_cos = 1.0
    for hd in (96, 256):
        q18 = (torch.randn(1, 512 + 16, 4, hd, device="cuda", dtype=torch.bfloat16) * 0.25).requires_grad_(True)
        k18 = (q18.detach() * 0.8 + torch.randn_like(q18) * 0.1).to(torch.bfloat16).requires_grad_(True)
        v18 = (torch.randn(1, 512 + 16, 4, hd, device="cuda", dtype=torch.bfloat16) * 0.25).requires_grad_(True)
        ang18 = torch.randn(1, 512 + 16, 1, hd // 2, device="cuda", dtype=torch.float32) * 0.5
        cs18 = eng.pack_cos_sin(ang18.cos(), ang18.sin(), split_pe=True)
        o18 = ray_attention(
            q18, k18, v18, grid_size=(2, 16, 16), num_sink_tokens=16,
            cos_sin_q=cs18, rope_mode=ROPE_SPLIT_HALF, dense_mode=False, qk_fp8=True,
        )
        o18.sum().backward()
        assert q18.grad is not None and k18.grad is not None and v18.grad is not None

        with torch.no_grad():
            qf18 = q18.detach().float()
            kf18 = k18.detach().float()
            cf18, sf18 = ang18.cos(), ang18.sin()
            qf18 = torch.cat([cf18 * qf18[..., : hd // 2] - sf18 * qf18[..., hd // 2 :], sf18 * qf18[..., : hd // 2] + cf18 * qf18[..., hd // 2 :]], dim=-1)
            kf18 = torch.cat([cf18 * kf18[..., : hd // 2] - sf18 * kf18[..., hd // 2 :], sf18 * kf18[..., : hd // 2] + cf18 * kf18[..., hd // 2 :]], dim=-1)
            ref18 = F.scaled_dot_product_attention(qf18.transpose(1, 2), kf18.transpose(1, 2), v18.detach().float().transpose(1, 2)).transpose(1, 2)
            min_d96_256_cos = min(min_d96_256_cos, _cos_sim(o18.detach(), ref18))

            obf16_18 = ray_attention(
                q18.detach(), k18.detach(), v18.detach(), grid_size=(2, 16, 16), num_sink_tokens=16,
                cos_sin_q=cs18, rope_mode=ROPE_SPLIT_HALF, dense_mode=True, qk_fp8=True, return_fp8=False,
            )
            ofp8_18, osc_18 = ray_attention(
                q18.detach(), k18.detach(), v18.detach(), grid_size=(2, 16, 16), num_sink_tokens=16,
                cos_sin_q=cs18, rope_mode=ROPE_SPLIT_HALF, dense_mode=True, qk_fp8=True, return_fp8=True,
            )
            assert ofp8_18.dtype == torch.float8_e4m3fn and osc_18.dtype == torch.float32
            min_fp8_ep_cos = min(min_fp8_ep_cos, _cos_sim(dequantize_fp8_output(ofp8_18, osc_18), obf16_18))

    with torch.no_grad():
        qo18 = torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.15
        ko18 = torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.15
        vo18 = torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.25
        qo18[:, :, :, 0] *= 25.0
        ko18[:, :, :, 0] *= 25.0
        ko18 += 5.0
        vo18[:, 0, :, :] *= 40.0
        ref_o18 = F.scaled_dot_product_attention(qo18.float().transpose(1, 2), ko18.float().transpose(1, 2), vo18.float().transpose(1, 2)).transpose(1, 2)
        cand_o18 = ray_attention(qo18, ko18, vo18, grid_hw=(32, 32), dense_mode=True, qk_fp8=True).float()
        qk_fp8_sqnr = 10.0 * math.log10(ref_o18.pow(2).sum().item() / ((cand_o18 - ref_o18).pow(2).sum().item() + 1e-20))

    print(
        f"[15/52] D96/D256 + WHT-FP8 QK + FP8 Epil : "
        f"D96/256Cos={min_d96_256_cos:.6f} | QK_FP8_SQNR={qk_fp8_sqnr:.2f} dB | EpilCos={min_fp8_ep_cos:.6f}"
    )
    assert min_d96_256_cos > 0.9990 and qk_fp8_sqnr >= 29.0 and min_fp8_ep_cos > 0.9994

    # 16. Optional `WHT + FP8 E4M3` Backward GEMM Mode (`bwd_fp8=True`)
    torch.manual_seed(190)
    min_bwd_fp8_cos = 1.0
    for hd19, dt19 in ((64, torch.float16), (128, torch.bfloat16)):
        s19 = 16 + 4 * 16 * 16
        q19_ref = (torch.randn(1, s19, 8, hd19, device="cuda", dtype=dt19) * 0.3).requires_grad_(True)
        k19_ref = (torch.randn(1, s19, 2, hd19, device="cuda", dtype=dt19) * 0.3).requires_grad_(True)
        v19_ref = (torch.randn(1, s19, 2, hd19, device="cuda", dtype=dt19) * 0.3).requires_grad_(True)
        do19 = torch.randn(1, s19, 8, hd19, device="cuda", dtype=dt19) * 0.3
        ang19 = torch.randn(1, s19, 1, hd19 // 2, device="cuda", dtype=torch.float32) * 0.5
        cs19 = eng.pack_cos_sin(ang19.cos(), ang19.sin(), split_pe=(hd19 == 128))
        rm19 = ROPE_SPLIT_HALF if hd19 == 128 else ROPE_INTERLEAVED

        o19_bf16 = ray_attention(
            q19_ref, k19_ref, v19_ref, grid_size=(4, 16, 16), num_sink_tokens=16,
            cos_sin_q=cs19, rope_mode=rm19, dense_mode=False, max_active_bricks=8,
            qk_fp8=True, bwd_fp8=False,
        )
        (o19_bf16.float() * do19.float()).sum().backward()

        q19_fp8 = q19_ref.detach().clone().requires_grad_(True)
        k19_fp8 = k19_ref.detach().clone().requires_grad_(True)
        v19_fp8 = v19_ref.detach().clone().requires_grad_(True)
        o19_fp8 = ray_attention(
            q19_fp8, k19_fp8, v19_fp8, grid_size=(4, 16, 16), num_sink_tokens=16,
            cos_sin_q=cs19, rope_mode=rm19, dense_mode=False, max_active_bricks=8,
            qk_fp8=True, bwd_fp8=True,
        )
        (o19_fp8.float() * do19.float()).sum().backward()
        for ga, gb in ((q19_fp8.grad, q19_ref.grad), (k19_fp8.grad, k19_ref.grad), (v19_fp8.grad, v19_ref.grad)):
            assert torch.isfinite(ga).all()
            min_bwd_fp8_cos = min(min_bwd_fp8_cos, _cos_sim(ga, gb))

    # 40x Q/K/V/dO channel outliers + +50 DC key bias + 65536x GradScaler + exact dO==0 invariant
    torch.manual_seed(190)
    qo19 = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16)
    ko19 = torch.randn(1, 512, 2, 128, device="cuda", dtype=torch.bfloat16)
    vo19 = torch.randn(1, 512, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.25
    doo19 = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.25
    qo19[:, :, :, 3] *= 40.0
    qo19 = F.rms_norm(qo19.float(), (128,)).to(torch.bfloat16)
    ko19[:, :, :, 13] *= 40.0
    ko19 = F.rms_norm(ko19.float(), (128,)).to(torch.bfloat16)
    ko19[:, :, :, 33] += 50.0
    vo19[:, :, :, 17] *= 40.0
    doo19[:, :, :, 29] *= 40.0
    qo19_r = qo19.detach().clone().requires_grad_(True)
    ko19_r = ko19.detach().clone().requires_grad_(True)
    vo19_r = vo19.detach().clone().requires_grad_(True)
    oo19_r = F.scaled_dot_product_attention(
        qo19_r.float().transpose(1, 2),
        ko19_r.float().transpose(1, 2).repeat_interleave(4, dim=1),
        vo19_r.float().transpose(1, 2).repeat_interleave(4, dim=1),
    ).transpose(1, 2)
    (oo19_r * doo19.float()).sum().backward()

    qo19_c = qo19.detach().clone().requires_grad_(True)
    ko19_c = ko19.detach().clone().requires_grad_(True)
    vo19_c = vo19.detach().clone().requires_grad_(True)
    oo19_c = ray_attention(
        qo19_c, ko19_c, vo19_c, grid_size=(2, 16, 16),
        dense_mode=True, smooth_k=True, qk_fp8=True, bwd_fp8=True,
    )
    ((oo19_c.float() * doo19.float()).sum() * 65536.0).backward()
    outl19_cos = min(
        _cos_sim(qo19_c.grad.float() / 65536.0, qo19_r.grad),
        _cos_sim(ko19_c.grad.float() / 65536.0, ko19_r.grad),
        _cos_sim(vo19_c.grad.float() / 65536.0, vo19_r.grad),
    )

    # Exact dO == 0 zero-gradient invariant + causal zero-leakage + fused & compiled entrypoints
    qo19_z = qo19.detach().clone().requires_grad_(True)
    ko19_z = ko19.detach().clone().requires_grad_(True)
    vo19_z = vo19.detach().clone().requires_grad_(True)
    oo19_z = ray_attention(qo19_z, ko19_z, vo19_z, grid_size=(2, 16, 16), dense_mode=False, bwd_fp8=True)
    (oo19_z * torch.zeros_like(oo19_z)).sum().backward()
    assert max(float(t.grad.abs().max().item()) for t in (qo19_z, ko19_z, vo19_z)) == 0.0

    qc19 = (torch.randn(1, s_c, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.35).requires_grad_(True)
    kc19 = (torch.randn(1, s_c, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.35).requires_grad_(True)
    vc19 = (torch.randn(1, s_c, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.35).requires_grad_(True)
    oc19 = ray_ltx_fused_attention(
        qc19, kc19, vc19, wqc17.detach(), wkc17.detach(), grid_size=grid_c,
        dense_mode=False, max_active_bricks=4, causal_block_frames=2, qk_fp8=True, bwd_fp8=True,
    )
    (oc19[:, :cut_c] * torch.randn_like(oc19[:, :cut_c])).sum().backward()
    fut19_leak = max(float(t.grad[:, cut_c:].float().abs().max().item()) for t in (qc19, kc19, vc19))
    assert fut19_leak == 0.0

    @torch.compile(fullgraph=True)
    def _compiled_bwd_fp8(q_in, k_in, v_in):
        return ray_attention(
            q_in, k_in, v_in, grid_hw=(16, 16), dense_mode=False, max_active_bricks=4, qk_fp8=True, bwd_fp8=True,
        )

    qcp19 = (torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    kcp19 = (torch.randn(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    vcp19 = (torch.randn(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    docp19 = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3
    (_compiled_bwd_fp8(qcp19, kcp19, vcp19).float() * docp19.float()).sum().backward()
    qcp19_e = qcp19.detach().clone().requires_grad_(True)
    kcp19_e = kcp19.detach().clone().requires_grad_(True)
    vcp19_e = vcp19.detach().clone().requires_grad_(True)
    (
        ray_attention(
            qcp19_e, kcp19_e, vcp19_e, grid_hw=(16, 16), dense_mode=False, max_active_bricks=4, qk_fp8=True, bwd_fp8=True,
        ).float()
        * docp19.float()
    ).sum().backward()
    comp19_cos = min(
        _cos_sim(qcp19.grad, qcp19_e.grad),
        _cos_sim(kcp19.grad, kcp19_e.grad),
        _cos_sim(vcp19.grad, vcp19_e.grad),
    )
    print(
        f"[16/52] WHT+FP8 Backward (bwd_fp8=True)  : "
        f"D64/128Cos={min_bwd_fp8_cos:.6f} | 40xOutlCos={outl19_cos:.6f} | CompileCos={comp19_cos:.6f}"
    )
    assert min_bwd_fp8_cos > 0.9975 and outl19_cos > 0.9880 and comp19_cos > 0.9999

    # 17. Packed Variable-Length (`cu_seqlens`) + 32-Region Compositional Attention Masks
    torch.manual_seed(1100)
    assert RayVarlenTopology is not None and callable(pack_regional_allow_bits)
    s0_vl = 32 + 16 * 24  # 416 tokens (32 prefix sinks + 16x24 2D image)
    s1_vl = 4 * 8 * 12    # 384 tokens (4x8x12 3D video with causal_block_frames=2)
    cu_vl = torch.tensor([0, s0_vl, s0_vl + s1_vl], device="cuda", dtype=torch.int32)
    grids_vl = [(1, 16, 24), (4, 8, 12)]
    sinks_vl = [-32, 0]
    cblk_vl = [0, 2]

    q_vl = (torch.randn(s0_vl + s1_vl, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    k_vl = (torch.randn(s0_vl + s1_vl, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    v_vl = (torch.randn(s0_vl + s1_vl, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    do_vl = torch.randn_like(q_vl) * 0.3

    o_vl = ray_varlen_attention(
        q_vl, k_vl, v_vl, cu_seqlens=cu_vl, grid_sizes=grids_vl,
        num_sink_tokens=sinks_vl, causal_block_frames=cblk_vl,
        dense_mode=False, max_active_bricks=8, qk_fp8=True, bwd_fp8=True,
    )
    assert o_vl.shape == (s0_vl + s1_vl, 8, 128)
    (o_vl.float() * do_vl.float()).sum().backward()

    q_vl_r = q_vl.detach().clone().requires_grad_(True)
    k_vl_r = k_vl.detach().clone().requires_grad_(True)
    v_vl_r = v_vl.detach().clone().requires_grad_(True)
    # Segment 0: full 2D + prefix attention
    o0_r = F.scaled_dot_product_attention(
        q_vl_r[:s0_vl].float().transpose(0, 1).unsqueeze(0),
        k_vl_r[:s0_vl].float().transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1),
        v_vl_r[:s0_vl].float().transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1),
    ).squeeze(0).transpose(0, 1)
    # Segment 1: block-causal (B_f=2 -> 2*8*12 = 192 tokens per causal block)
    blk_id1 = torch.arange(s1_vl, device="cuda") // (2 * 8 * 12)
    cm1 = blk_id1.unsqueeze(1) >= blk_id1.unsqueeze(0)
    o1_r = F.scaled_dot_product_attention(
        q_vl_r[s0_vl:].float().transpose(0, 1).unsqueeze(0),
        k_vl_r[s0_vl:].float().transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1),
        v_vl_r[s0_vl:].float().transpose(0, 1).unsqueeze(0).repeat_interleave(4, dim=1),
        attn_mask=cm1,
    ).squeeze(0).transpose(0, 1)
    o_vl_r = torch.cat([o0_r, o1_r], dim=0)
    (o_vl_r * do_vl.float()).sum().backward()

    vl_fwd_cos = _cos_sim(o_vl.detach(), o_vl_r.detach())
    vl_bwd_cos = min(
        _cos_sim(q_vl.grad, q_vl_r.grad),
        _cos_sim(k_vl.grad, k_vl_r.grad),
        _cos_sim(v_vl.grad, v_vl_r.grad),
    )

    # Bit-exact 0.0 cross-segment forward + backward leak check
    q_vl_p = q_vl.detach().clone()
    k_vl_p = k_vl.detach().clone()
    k_vl_p[s0_vl:] *= 1000.0
    q_vl_p.requires_grad_(True)
    k_vl_p.requires_grad_(True)
    v_vl_p = v_vl.detach().clone().requires_grad_(True)
    o_vl_p = ray_varlen_attention(
        q_vl_p, k_vl_p, v_vl_p, cu_seqlens=cu_vl, grid_sizes=grids_vl,
        num_sink_tokens=sinks_vl, causal_block_frames=cblk_vl,
        dense_mode=False, max_active_bricks=8, qk_fp8=True, bwd_fp8=True,
    )
    (o_vl_p[:s0_vl].float() * do_vl[:s0_vl].float()).sum().backward()
    vl_leak = max(
        float((o_vl.detach()[:s0_vl].float() - o_vl_p.detach()[:s0_vl].float()).abs().max().item()),
        float(q_vl_p.grad[s0_vl:].float().abs().max().item()),
        float(k_vl_p.grad[s0_vl:].float().abs().max().item()),
        float(v_vl_p.grad[s0_vl:].float().abs().max().item()),
    )
    assert vl_leak == 0.0, f"Expected 0.0 cross-segment leak, got {vl_leak}"

    # Regional Prompt Masking (`region_ids` in 0..31 + `img_region_ids` / `txt_region_ids` MMDiT + `torch.compile`)
    allow_reg = build_regional_allow_mask(32, base_bidirectional=True, self_attend=True, device="cuda")
    s_img_r, s_txt_r = 16 * 16, 48
    gy, gx = torch.meshgrid(torch.arange(16, device="cuda"), torch.arange(16, device="cuda"), indexing="ij")
    # Non-brick-aligned curved split: region 0 background, region 1 left-top circle, region 31 (MSB!) bottom-right
    img_rids = torch.zeros((1, s_img_r), device="cuda", dtype=torch.int32)
    img_rids[0, ((gy - 4) ** 2 + (gx - 4) ** 2 <= 20).reshape(-1)] = 1
    img_rids[0, ((gy - 11) ** 2 + (gx - 11) ** 2 <= 20).reshape(-1)] = 31
    txt_rids = torch.zeros((1, s_txt_r), device="cuda", dtype=torch.int32)
    txt_rids[0, 16:32] = 1
    txt_rids[0, 32:48] = 31

    qi_r = (torch.randn(1, s_img_r, 8 * 64, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    ki_r = (torch.randn(1, s_img_r, 8 * 64, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    vi_r = (torch.randn(1, s_img_r, 8 * 64, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    qt_r = (torch.randn(1, s_txt_r, 8 * 64, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    kt_r = (torch.randn(1, s_txt_r, 8 * 64, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    vt_r = (torch.randn(1, s_txt_r, 8 * 64, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    w64_r = torch.ones(64, device="cuda", dtype=torch.float32)

    oi_reg, ot_reg = ray_mmdit_joint_attention(
        qi_r, ki_r, vi_r, qt_r, kt_r, vt_r,
        grid_hw=(16, 16), head_dim=64,
        wq_img=w64_r, wk_img=w64_r, wq_txt=w64_r, wk_txt=w64_r,
        dense_mode=False, max_active_bricks=4, bwd_fp8=True,
        img_region_ids=img_rids, txt_region_ids=txt_rids, region_allow_mask=allow_reg,
    )
    # Loss ONLY on region-1 image pixels -> region-31 prompt tokens must receive exact 0.0 gradient!
    r1_pix_mask = (img_rids[0] == 1)
    (oi_reg[:, r1_pix_mask].float().sum()).backward()
    reg_xprompt_grad_leak = max(
        float(qt_r.grad[:, 32:48].float().abs().max().item()),
        float(kt_r.grad[:, 32:48].float().abs().max().item()),
        float(vt_r.grad[:, 32:48].float().abs().max().item()),
    )
    assert reg_xprompt_grad_leak == 0.0, f"Expected 0.0 cross-subject prompt grad bleed, got {reg_xprompt_grad_leak}"

    with torch.no_grad():
        all_rids = torch.cat([img_rids, txt_rids], dim=1)[0]
        m2d_reg = allow_reg[all_rids.unsqueeze(1), all_rids.unsqueeze(0)]
        q_cat_r = torch.cat(
            [F.rms_norm(qi_r.detach().view(1, s_img_r, 8, 64).float(), (64,), w64_r, 1e-6),
             F.rms_norm(qt_r.detach().view(1, s_txt_r, 8, 64).float(), (64,), w64_r, 1e-6)],
            dim=1,
        ).transpose(1, 2)
        k_cat_r = torch.cat(
            [F.rms_norm(ki_r.detach().view(1, s_img_r, 8, 64).float(), (64,), w64_r, 1e-6),
             F.rms_norm(kt_r.detach().view(1, s_txt_r, 8, 64).float(), (64,), w64_r, 1e-6)],
            dim=1,
        ).transpose(1, 2)
        v_cat_r = torch.cat([vi_r.detach().view(1, s_img_r, 8, 64).float(), vt_r.detach().view(1, s_txt_r, 8, 64).float()], dim=1).transpose(1, 2)
        ref_reg_cat = F.scaled_dot_product_attention(q_cat_r, k_cat_r, v_cat_r, attn_mask=m2d_reg).transpose(1, 2)
        reg_mmdit_cos = min(
            _cos_sim(oi_reg.detach(), ref_reg_cat[:, :s_img_r].reshape(1, s_img_r, 512)),
            _cos_sim(ot_reg.detach(), ref_reg_cat[:, s_img_r:].reshape(1, s_txt_r, 512)),
        )

        @torch.compile(fullgraph=True)
        def _compiled_reg(q_in, k_in, v_in, rids_in, allow_in):
            return ray_attention(
                q_in, k_in, v_in, grid_hw=(16, 16), dense_mode=False, max_active_bricks=4,
                region_ids=rids_in, region_allow_mask=allow_in,
            )

        qc_reg = torch.randn(1, s_img_r, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        oc_reg_comp = _compiled_reg(qc_reg, qc_reg, qc_reg, img_rids, allow_reg)
        oc_reg_eag = ray_attention(
            qc_reg, qc_reg, qc_reg, grid_hw=(16, 16), dense_mode=False, max_active_bricks=4,
            region_ids=img_rids, region_allow_mask=allow_reg,
        )
        reg_comp_cos = _cos_sim(oc_reg_comp, oc_reg_eag)

    print(
        f"[17/52] Varlen + 32-Region Masks          : "
        f"VarlenCos={min(vl_fwd_cos, vl_bwd_cos):.6f} | RegCos={reg_mmdit_cos:.6f} | Leak=0.0 | CompCos={reg_comp_cos:.6f}"
    )
    assert vl_fwd_cos > 0.9990 and vl_bwd_cos > 0.9980 and reg_mmdit_cos > 0.9990 and reg_comp_cos > 0.9999

    # 18. 3D MMDiT / Single-Stream Video + `HunyuanVideo` (`1.0` & `1.5`) Adapter + HetMask + Scheduler
    torch.manual_seed(1110)
    assert (
        RayHunyuanAttnProcessor is not None
        and callable(install_hunyuan_attention)
        and callable(uninstall_hunyuan_attention)
        and callable(set_hunyuan_step_sigma)
    )
    sh15 = RayStepScheduler.for_hunyuan(54, 0, preset="Quality")
    sh10 = RayStepScheduler.for_hunyuan(20, 40, preset="Fast")
    assert sh15.resolve_3d(53, 0.915, 616, 34020, grid_t=21).dense_mode  # high-noise flow_shift=7.0 -> Dense
    assert sh15.resolve_3d(2, 0.800, 616, 34020, grid_t=21).dense_mode   # B2 top Jacobian anchor -> Dense
    assert sh15.resolve_3d(20, 0.600, 616, 34020, grid_t=21).dense_mode  # B20 late Jacobian anchor -> Dense
    assert not sh15.resolve_3d(53, 0.800, 616, 34020, grid_t=21).dense_mode  # B53 tail -> Sparse
    assert sh15.resolve_3d(53, 0.800, 616, 34020, grid_t=21).radius_h == 2   # isotropic 20x24 window
    assert sh10.resolve_3d(2, 0.650, 616, 34020, grid_t=21).dense_mode and not sh10.resolve_3d(59, 0.650, 616, 34020, grid_t=21).dense_mode

    # 3D `ray_mmdit_joint_attention(grid_size=(4, 8, 8))` + `.backward()` check
    s_hy_vid, s_hy_txt = 4 * 8 * 8, 24
    qi_hy = (torch.randn(1, s_hy_vid, 4 * 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    ki_hy = (torch.randn(1, s_hy_vid, 4 * 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    vi_hy = (torch.randn(1, s_hy_vid, 4 * 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    qt_hy = (torch.randn(1, s_hy_txt, 4 * 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    kt_hy = (torch.randn(1, s_hy_txt, 4 * 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    vt_hy = (torch.randn(1, s_hy_txt, 4 * 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    w128_hy = torch.ones(128, device="cuda", dtype=torch.float32)
    ov_hy, oc_hy = ray_mmdit_joint_attention(
        qi_hy, ki_hy, vi_hy, qt_hy, kt_hy, vt_hy,
        grid_size=(4, 8, 8), head_dim=128,
        wq_img=w128_hy, wk_img=w128_hy, wq_txt=w128_hy, wk_txt=w128_hy,
        dense_mode=False, max_active_bricks=4, qk_fp8=True, bwd_fp8=True,
    )
    (ov_hy.float().sum() + oc_hy.float().sum()).backward()
    assert qi_hy.grad is not None and qt_hy.grad is not None

    # Standalone duck-typed Diffusers `HunyuanVideo15` dual-stream model (`B=2` HetMask `<pad>` zero-bleed + restore)
    class _DuckHunyuan15Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = 4
            self.to_q = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
            self.to_k = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
            self.to_v = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
            self.norm_q = torch.nn.RMSNorm(128, eps=1e-6, device="cuda", dtype=torch.bfloat16)
            self.norm_k = torch.nn.RMSNorm(128, eps=1e-6, device="cuda", dtype=torch.bfloat16)
            self.add_q_proj = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
            self.add_k_proj = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
            self.add_v_proj = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
            self.norm_added_q = torch.nn.RMSNorm(128, eps=1e-6, device="cuda", dtype=torch.bfloat16)
            self.norm_added_k = torch.nn.RMSNorm(128, eps=1e-6, device="cuda", dtype=torch.bfloat16)
            self.to_out = torch.nn.ModuleList([
                torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16),
                torch.nn.Identity(),
            ])
            self.to_add_out = torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16)
            self.processor = self._default_proc

        def set_processor(self, proc):
            self.processor = proc

        @staticmethod
        def _rot_interleaved(x, cos_f, sin_f):
            xr = x.float().reshape(*x.shape[:-1], 64, 2)
            c = cos_f[:, 0::2].float().view(1, -1, 1, 64)
            s = sin_f[:, 0::2].float().view(1, -1, 1, 64)
            y0 = xr[..., 0] * c - xr[..., 1] * s
            y1 = xr[..., 0] * s + xr[..., 1] * c
            return torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)

        def _default_proc(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
            b, sv, _ = hidden_states.shape
            st = encoder_hidden_states.shape[1]
            q = self.norm_q(self.to_q(hidden_states).view(b, sv, 4, 128))
            k = self.norm_k(self.to_k(hidden_states).view(b, sv, 4, 128))
            v = self.to_v(hidden_states).view(b, sv, 4, 128)
            if image_rotary_emb is not None:
                q = self._rot_interleaved(q, image_rotary_emb[0], image_rotary_emb[1])
                k = self._rot_interleaved(k, image_rotary_emb[0], image_rotary_emb[1])
            eq = self.norm_added_q(self.add_q_proj(encoder_hidden_states).view(b, st, 4, 128))
            ek = self.norm_added_k(self.add_k_proj(encoder_hidden_states).view(b, st, 4, 128))
            ev = self.add_v_proj(encoder_hidden_states).view(b, st, 4, 128)
            qa = torch.cat((q, eq), dim=1).transpose(1, 2).float()
            ka = torch.cat((k, ek), dim=1).transpose(1, 2).float()
            va = torch.cat((v, ev), dim=1).transpose(1, 2).float()
            m1d = F.pad(attention_mask.bool(), (sv, 0), value=True)
            m2d = m1d.view(b, 1, 1, sv + st) & m1d.view(b, 1, sv + st, 1)
            oa = F.scaled_dot_product_attention(qa, ka, va, attn_mask=m2d).transpose(1, 2).to(hidden_states.dtype).reshape(b, sv + st, 512)
            return self.to_out[1](self.to_out[0](oa[:, :sv])), self.to_add_out(oa[:, sv:])

        def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
            return self.processor(
                self, hidden_states, encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            )

    class _DuckHunyuan15Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("_Cfg", (), {"patch_size": 1, "patch_size_t": 1})()
            self.proj_in = torch.nn.Linear(16, 512, device="cuda", dtype=torch.bfloat16)
            blk = torch.nn.Module()
            blk.attn = _DuckHunyuan15Attn()
            self.transformer_blocks = torch.nn.ModuleList([blk])

        def forward(self, hidden_states, timestep, encoder_hidden_states, encoder_attention_mask, rope_pair):
            b, c, t, h, w = hidden_states.shape
            hs = self.proj_in(hidden_states.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, c))
            v_out, _ = self.transformer_blocks[0].attn(
                hs, encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask, image_rotary_emb=rope_pair,
            )
            return v_out

    hy_m = _DuckHunyuan15Model().eval()
    x_hy2 = torch.randn(2, 16, 4, 8, 8, device="cuda", dtype=torch.bfloat16) * 0.35
    t_hy2 = torch.tensor([720.0, 720.0], device="cuda", dtype=torch.bfloat16)
    e_hy2 = torch.randn(2, 32, 512, device="cuda", dtype=torch.bfloat16) * 0.35
    m_hy2 = torch.zeros(2, 32, device="cuda", dtype=torch.bool)
    m_hy2[0, :9] = True
    m_hy2[1, :25] = True
    ang_hy = torch.randn(256, 64, device="cuda", dtype=torch.float32) * 0.4
    rope_hy = (ang_hy.cos().repeat_interleave(2, dim=-1), ang_hy.sin().repeat_interleave(2, dim=-1))

    with torch.no_grad():
        ref_hy2 = hy_m(x_hy2, t_hy2, e_hy2, m_hy2, rope_hy)
        install_hunyuan_attention(hy_m, preset="Dense")
        set_hunyuan_step_sigma(hy_m, 0.72)
        out_hy2 = hy_m(x_hy2, t_hy2, e_hy2, m_hy2, rope_hy)
        e_hy2_pert = e_hy2.clone()
        e_hy2_pert[0, 9:] += 500.0
        e_hy2_pert[1, 25:] -= 500.0
        out_hy2_pert = hy_m(x_hy2, t_hy2, e_hy2_pert, m_hy2, rope_hy)
        hy_pad_bleed = float((out_hy2.float() - out_hy2_pert.float()).abs().max().item())
        hy_cos = _cos_sim(out_hy2, ref_hy2)
        uninstall_hunyuan_attention(hy_m)
        rest_hy2 = hy_m(x_hy2, t_hy2, e_hy2, m_hy2, rope_hy)
        hy_rest_diff = float((ref_hy2.float() - rest_hy2.float()).abs().max().item())

    print(
        f"[18/52] HunyuanVideo 1.0/1.5 + HetMask    : "
        f"Cos={hy_cos:.6f} | PadBleed={hy_pad_bleed:.1f} | RestoreDiff={hy_rest_diff:.6f}"
    )
    assert hy_cos > 0.9990 and hy_pad_bleed == 0.0 and hy_rest_diff == 0.0

    # 19. CogVideoX (`2B` / `5B` / `1.5-5B`, `D=64`, Prefix-T5 + LayerNorm QK + 3D RoPE) Adapter + Scheduler
    torch.manual_seed(1120)
    assert (
        RayCogVideoXAttnProcessor is not None
        and callable(install_cogvideox_attention)
        and callable(uninstall_cogvideox_attention)
        and callable(set_cogvideox_step_sigma)
    )
    scv42 = RayStepScheduler.for_cogvideox(42, preset="Quality")
    scv30 = RayStepScheduler.for_cogvideox(30, preset="Fast")
    assert scv42.resolve_3d(35, 0.850, 808, 44880, grid_t=11).dense_mode       # high-noise DDIM -> Dense
    assert scv42.resolve_3d(1, 0.550, 808, 44880, grid_t=11).dense_mode        # B1 top Jacobian anchor -> Dense
    assert scv42.resolve_3d(11, 0.350, 808, 44880, grid_t=11).dense_mode       # B11 late Jacobian anchor -> Dense
    assert not scv42.resolve_3d(35, 0.550, 808, 44880, grid_t=11).dense_mode   # B35 least-sensitive -> Sparse
    assert scv42.resolve_3d(35, 0.550, 808, 44880, grid_t=11).radius_h == 2
    assert scv30.resolve_3d(1, 0.400, 304, 15840, grid_t=11).dense_mode and not scv30.resolve_3d(29, 0.400, 304, 15840, grid_t=11).dense_mode

    class _DuckCogVideoXAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = 4
            self.is_cross_attention = False
            self.fused_projections = False
            self.to_q = torch.nn.Linear(256, 256, device="cuda", dtype=torch.bfloat16)
            self.to_k = torch.nn.Linear(256, 256, device="cuda", dtype=torch.bfloat16)
            self.to_v = torch.nn.Linear(256, 256, device="cuda", dtype=torch.bfloat16)
            self.norm_q = torch.nn.LayerNorm(64, eps=1e-6, device="cuda", dtype=torch.bfloat16)
            self.norm_k = torch.nn.LayerNorm(64, eps=1e-6, device="cuda", dtype=torch.bfloat16)
            self.to_out = torch.nn.ModuleList([
                torch.nn.Linear(256, 256, device="cuda", dtype=torch.bfloat16),
                torch.nn.Identity(),
            ])
            self.processor = self._default_proc

        def set_processor(self, proc):
            self.processor = proc

        @staticmethod
        def _rot_interleaved64(x, cos_f, sin_f):
            xr = x.float().reshape(*x.shape[:-1], 32, 2)
            c = cos_f[:, 0::2].float().view(1, -1, 1, 32)
            s = sin_f[:, 0::2].float().view(1, -1, 1, 32)
            y0 = xr[..., 0] * c - xr[..., 1] * s
            y1 = xr[..., 0] * s + xr[..., 1] * c
            return torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)

        def _default_proc(self, attn, hidden_states, encoder_hidden_states, attention_mask=None, image_rotary_emb=None):
            b, sv, _ = hidden_states.shape
            st = encoder_hidden_states.size(1)
            joint = torch.cat((encoder_hidden_states, hidden_states), dim=1)
            q = self.norm_q(self.to_q(joint).view(b, st + sv, 4, 64))
            k = self.norm_k(self.to_k(joint).view(b, st + sv, 4, 64))
            v = self.to_v(joint).view(b, st + sv, 4, 64)
            if image_rotary_emb is not None:
                q_v = self._rot_interleaved64(q[:, st:], image_rotary_emb[0], image_rotary_emb[1])
                k_v = self._rot_interleaved64(k[:, st:], image_rotary_emb[0], image_rotary_emb[1])
                q = torch.cat((q[:, :st], q_v), dim=1)
                k = torch.cat((k[:, :st], k_v), dim=1)
            m2d = None
            if attention_mask is not None:
                mb = attention_mask.bool()
                m2d = mb.view(b, 1, 1, st + sv) & mb.view(b, 1, st + sv, 1)
            o = F.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(), attn_mask=m2d)
            o = self.to_out[1](self.to_out[0](o.transpose(1, 2).to(joint.dtype).reshape(b, st + sv, 256)))
            eo, vo = o.split((st, sv), dim=1)
            return vo, eo

        def forward(self, hidden_states, encoder_hidden_states, attention_mask=None, image_rotary_emb=None):
            return self.processor(
                self, hidden_states, encoder_hidden_states,
                attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            )

    class _DuckCogVideoXModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("_Cfg", (), {"patch_size": 2, "patch_size_t": 2, "sample_height": 16, "sample_width": 16})()
            self.proj_in = torch.nn.Linear(16 * 8, 256, device="cuda", dtype=torch.bfloat16)
            blk = torch.nn.Module()
            blk.attn1 = _DuckCogVideoXAttn()
            self.transformer_blocks = torch.nn.ModuleList([blk])

        def forward(self, hidden_states, encoder_hidden_states, timestep, rope_pair=None, attention_mask=None):
            b, nf, c, h, w = hidden_states.shape
            hs = hidden_states.permute(0, 1, 3, 4, 2).reshape(b, nf // 2, 2, h // 2, 2, w // 2, 2, c)
            hs = self.proj_in(hs.permute(0, 1, 3, 5, 7, 2, 4, 6).flatten(4, 7).flatten(1, 3))
            vo, _ = self.transformer_blocks[0].attn1(
                hs, encoder_hidden_states, attention_mask=attention_mask, image_rotary_emb=rope_pair,
            )
            return vo

    cv_m = _DuckCogVideoXModel().eval()
    x_cv2 = torch.randn(2, 8, 16, 16, 16, device="cuda", dtype=torch.bfloat16) * 0.35
    e_cv2 = torch.randn(2, 32, 256, device="cuda", dtype=torch.bfloat16) * 0.35
    t_cv2 = torch.tensor([600, 600], device="cuda", dtype=torch.long)
    m_cv2 = torch.ones(2, 32 + 256, device="cuda", dtype=torch.bool)
    m_cv2[0, 10:32] = False
    m_cv2[1, 24:32] = False
    ang_cv = torch.randn(256, 32, device="cuda", dtype=torch.float32) * 0.4
    rope_cv = (ang_cv.cos().repeat_interleave(2, dim=-1), ang_cv.sin().repeat_interleave(2, dim=-1))

    with torch.no_grad():
        ref_cv2 = cv_m(x_cv2, e_cv2, t_cv2, rope_pair=rope_cv, attention_mask=m_cv2)
        install_cogvideox_attention(cv_m, preset="Dense")
        set_cogvideox_step_sigma(cv_m, 600)
        out_cv2 = cv_m(x_cv2, e_cv2, t_cv2, rope_pair=rope_cv, attention_mask=m_cv2)
        e_cv2_pert = e_cv2.clone()
        e_cv2_pert[0, 10:] += 500.0
        e_cv2_pert[1, 24:] -= 500.0
        out_cv2_pert = cv_m(x_cv2, e_cv2_pert, t_cv2, rope_pair=rope_cv, attention_mask=m_cv2)
        cv_pad_bleed = float((out_cv2.float() - out_cv2_pert.float()).abs().max().item())
        cv_cos = _cos_sim(out_cv2, ref_cv2)
        uninstall_cogvideox_attention(cv_m)
        rest_cv2 = cv_m(x_cv2, e_cv2, t_cv2, rope_pair=rope_cv, attention_mask=m_cv2)
        cv_rest_diff = float((ref_cv2.float() - rest_cv2.float()).abs().max().item())

    print(
        f"[19/52] CogVideoX 2B/5B/1.5 (D=64)        : "
        f"Cos={cv_cos:.6f} | PadBleed={cv_pad_bleed:.1f} | RestoreDiff={cv_rest_diff:.6f}"
    )
    assert cv_cos > 0.9990 and cv_pad_bleed == 0.0 and cv_rest_diff == 0.0

    # 20. MOSS-Image Base & SFT (`D=128`, 4D Split-Half RoPE `[sin, cos]`, SiTU FFN, `skip_layers`)
    class _DuckMOSSRMS(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim, device="cuda", dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
            return y.to(x.dtype) * self.weight

    def _duck_moss_situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))

    def _duck_moss_rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        s_h, c_h = rope.chunk(2, dim=-1)
        s_f = torch.cat((s_h, s_h), dim=-1).unsqueeze(-2)
        c_f = torch.cat((c_h, c_h), dim=-1).unsqueeze(-2)
        a, b = x.chunk(2, dim=-1)
        return x * c_f + torch.cat((-b, a), dim=-1) * s_f

    class _DuckMOSSRoPE(torch.nn.Module):
        def __init__(self, head_dim: int = 128, base: float = 10000.0):
            super().__init__()
            num_bands = head_dim // 8
            exp = torch.arange(num_bands, device="cuda", dtype=torch.float32) / num_bands
            self.register_buffer("bands", 1.0 / (base ** exp))

        def forward(self, height: int, width: int, text_len: int, device: torch.device) -> torch.Tensor:
            hg, wg = torch.meshgrid(
                torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
            )
            img = torch.stack((torch.zeros_like(hg), torch.full_like(hg, text_len), hg, wg), dim=-1).flatten(0, 1).float()
            img[:, 2] -= (height - 1) / 2.0
            img[:, 3] -= (width - 1) / 2.0
            txt = torch.zeros(text_len, 4, device=device, dtype=torch.float32)
            txt[:, 1] = torch.arange(text_len, device=device)
            phase = torch.cat((img, txt), dim=0).unsqueeze(-1) * self.bands
            return torch.cat((phase.sin(), phase.cos()), dim=-2).flatten(-2).unsqueeze(0)

    class _DuckMOSSBlock(torch.nn.Module):
        def __init__(self, dim: int = 512, ffn_dim: int = 1024, heads: int = 4):
            super().__init__()
            self.heads = heads
            self.norm1 = _DuckMOSSRMS(dim)
            self.norm2 = _DuckMOSSRMS(dim)
            self.q_norm = _DuckMOSSRMS(dim // heads)
            self.k_norm = _DuckMOSSRMS(dim // heads)
            self.proj = torch.nn.ModuleDict(
                {
                    "q": torch.nn.Linear(dim, dim, bias=False, device="cuda", dtype=torch.bfloat16),
                    "k": torch.nn.Linear(dim, dim, bias=False, device="cuda", dtype=torch.bfloat16),
                    "v": torch.nn.Linear(dim, dim, bias=False, device="cuda", dtype=torch.bfloat16),
                    "o": torch.nn.Linear(dim, dim, bias=False, device="cuda", dtype=torch.bfloat16),
                    "ffn_up_gate": torch.nn.Linear(dim, 2 * ffn_dim, bias=False, device="cuda", dtype=torch.bfloat16),
                    "ffn_down": torch.nn.Linear(ffn_dim, dim, bias=False, device="cuda", dtype=torch.bfloat16),
                }
            )

        def forward(self, x: torch.Tensor, rope: torch.Tensor, modulation: torch.Tensor) -> torch.Tensor:
            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
            y = (self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]).to(self.proj["q"].weight.dtype)
            q = self.q_norm(self.proj["q"](y).unflatten(-1, (self.heads, -1))).flatten(2)
            k = self.k_norm(self.proj["k"](y).unflatten(-1, (self.heads, -1))).flatten(2)
            v = self.proj["v"](y)
            sh = (*q.shape[:2], self.heads, q.shape[-1] // self.heads)
            qo = _duck_moss_rotate(q.reshape(sh), rope).transpose(1, 2)
            ko = _duck_moss_rotate(k.reshape(sh), rope).transpose(1, 2)
            vo = v.reshape(sh).transpose(1, 2)
            ao = F.scaled_dot_product_attention(qo.to(vo.dtype), ko.to(vo.dtype), vo).transpose(1, 2).flatten(2)
            x = x + self.proj["o"](ao) * gate_a[:, None]
            yf = (self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]).to(self.proj["q"].weight.dtype)
            hid, gt_t = self.proj["ffn_up_gate"](yf).chunk(2, dim=-1)
            return x + self.proj["ffn_down"](_duck_moss_situ(hid, gt_t)) * gate_f[:, None]

    class _DuckMOSSTextProj(torch.nn.Module):
        def __init__(self, text_dim: int = 256, dim: int = 512):
            super().__init__()
            self.proj = torch.nn.Linear(text_dim, dim, device="cuda", dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
            _ = rope
            return self.proj(x.to(self.proj.weight.dtype))

    class _DuckMOSSModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("_Cfg", (), {"dim": 512, "num_heads": 4, "freq_dim": 64, "latent_channels": 32})()
            self.video_embedder = torch.nn.Linear(32, 512, device="cuda", dtype=torch.bfloat16)
            self.text_embedder = _DuckMOSSTextProj(256, 512)
            self.rope = _DuckMOSSRoPE(128, 10000.0)
            self.time_embedding = torch.nn.Sequential(
                torch.nn.Linear(64, 512, device="cuda", dtype=torch.bfloat16),
                torch.nn.SiLU(),
                torch.nn.Linear(512, 512, device="cuda", dtype=torch.bfloat16),
            )
            self.shared_block_modulation = torch.nn.Linear(512, 6 * 512, device="cuda", dtype=torch.bfloat16)
            self.layers = torch.nn.ModuleList([_DuckMOSSBlock(512, 1024, 4) for _ in range(3)])
            self.final_norm_video = _DuckMOSSRMS(512)
            self.final_linear_video = torch.nn.Linear(512, 32, bias=False, device="cuda", dtype=torch.bfloat16)
            self.video_head_modulation = torch.nn.Linear(512, 2 * 512, device="cuda", dtype=torch.bfloat16)

        def forward(
            self,
            hidden_states: torch.Tensor,
            timestep,
            encoder_hidden_states: torch.Tensor,
            encoder_attention_mask=None,
            return_dict: bool = True,
            skip_layers=None,
        ):
            sk = frozenset(() if skip_layers is None else skip_layers)
            b, _, h, w = hidden_states.shape
            msk = (
                torch.ones(encoder_hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
                if encoder_attention_mask is None
                else encoder_attention_mask
            )
            ts = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).reshape(-1).expand(b)
            freq = 10000.0 ** (-torch.arange(32, device=ts.device, dtype=torch.float64) / 32.0)
            ph = ts.double()[:, None] * freq
            emb = torch.cat((ph.cos(), ph.sin()), dim=-1).float()
            tv = self.time_embedding(emb.to(self.time_embedding[0].weight.dtype)).float()
            mod = self.shared_block_modulation(tv.to(self.shared_block_modulation.weight.dtype)).view(b, 6, -1)
            hd = self.video_head_modulation(tv.to(self.video_head_modulation.weight.dtype)).view(b, 2, -1)
            outs = []
            for idx in range(b):
                ctx = encoder_hidden_states[idx : idx + 1, msk[idx].bool()]
                vid = self.video_embedder(
                    hidden_states[idx : idx + 1].flatten(2).transpose(1, 2).to(self.video_embedder.weight.dtype).contiguous()
                )
                rp = self.rope(h, w, ctx.shape[1], hidden_states.device).to(vid.dtype)
                txt = self.text_embedder(ctx, rp[:, h * w :])
                x = torch.cat((vid, txt), dim=1)
                for l_i, lyr in enumerate(self.layers):
                    if l_i not in sk:
                        x = lyr(x, rp, mod[idx : idx + 1])
                xf = self.final_norm_video(x[:, : h * w].to(self.final_norm_video.weight.dtype))
                xf = xf * (1 + hd[idx : idx + 1, 1, None]) + hd[idx : idx + 1, 0, None]
                xf = self.final_linear_video(xf.to(self.final_linear_video.weight.dtype))
                outs.append(xf.transpose(1, 2).reshape(1, -1, h, w))
            smp = torch.cat(outs, dim=0)
            return type("_Out", (), {"sample": smp})() if return_dict else (smp,)

    moss_m = _DuckMOSSModel().eval()
    x_ms = torch.randn(2, 32, 16, 16, device="cuda", dtype=torch.float32) * 0.4
    e_ms = torch.randn(2, 20, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    m_ms = torch.zeros(2, 20, device="cuda", dtype=torch.bool)
    m_ms[0, :17] = True
    m_ms[1, :6] = True

    with torch.no_grad():
        ref_ms = moss_m(x_ms, 700.0, e_ms, encoder_attention_mask=m_ms, skip_layers=(1,)).sample
        install_moss_attention(moss_m, preset="Dense")
        set_moss_step_sigma(moss_m, 700.0)
        out_ms = moss_m(x_ms, 700.0, e_ms, encoder_attention_mask=m_ms, skip_layers=(1,)).sample
        e_ms_pert = e_ms.clone()
        e_ms_pert[0, 17:] += 500.0
        e_ms_pert[1, 6:] -= 500.0
        out_ms_pert = moss_m(x_ms, 700.0, e_ms_pert, encoder_attention_mask=m_ms, skip_layers=(1,)).sample
        ms_pad_bleed = float((out_ms.float() - out_ms_pert.float()).abs().max().item())
        ms_cos = _cos_sim(out_ms, ref_ms)

        install_moss_attention(moss_m, preset="Fast")
        out_ms_fast = moss_m(x_ms[:1], 700.0, e_ms[:1, :17]).sample
        assert torch.isfinite(out_ms_fast).all()

    install_moss_attention(moss_m, preset="Dense")
    xg_ms = (torch.randn(1, 32, 16, 16, device="cuda", dtype=torch.bfloat16) * 0.35).detach().requires_grad_(True)
    eg_ms = (torch.randn(1, 12, 256, device="cuda", dtype=torch.bfloat16) * 0.35).detach().requires_grad_(True)
    moss_m(xg_ms, 650.0, eg_ms).sample.float().pow(2).mean().backward()
    assert xg_ms.grad is not None and eg_ms.grad is not None and torch.isfinite(xg_ms.grad).all()

    with torch.no_grad():
        uninstall_moss_attention(moss_m)
        rest_ms = moss_m(x_ms, 700.0, e_ms, encoder_attention_mask=m_ms, skip_layers=(1,)).sample
        ms_rest_diff = float((ref_ms.float() - rest_ms.float()).abs().max().item())

    print(
        f"[20/52] MOSS-Image Base & SFT (D=128)     : "
        f"Cos={ms_cos:.6f} | PadBleed={ms_pad_bleed:.1f} | RestoreDiff={ms_rest_diff:.6f}"
    )
    assert ms_cos > 0.9990 and ms_pad_bleed == 0.0 and ms_rest_diff == 0.0

    # 21. Stable-ABI (`cp310-abi3`) `TORCH_LIBRARY` Dispatcher & Zero `torch_python` Linkage
    import struct as _struct

    abi_lib = getattr(ops, "__file__", None)
    assert abi_lib and os.path.isfile(abi_lib), f"Expected valid shared library path on ops.__file__, got {abi_lib}"
    with open(abi_lib, "rb") as _bf:
        raw_bin = _bf.read()

    if sys.platform == "win32":
        e_lfanew = _struct.unpack_from("<I", raw_bin, 0x3C)[0]
        pe_sig, _, n_sec, _, _, _, sz_opt, _ = _struct.unpack_from("<IHHIIIHH", raw_bin, e_lfanew)
        assert pe_sig == 0x00004550
        opt_off = e_lfanew + 24
        pe_magic = _struct.unpack_from("<H", raw_bin, opt_off)[0]
        dd_off = opt_off + (112 if pe_magic == 0x20B else 96)
        imp_rva, imp_sz = _struct.unpack_from("<II", raw_bin, dd_off + 8)
        sec_off = opt_off + sz_opt
        pe_secs = [
            (
                _struct.unpack_from("<IIII", raw_bin, sec_off + idx * 40 + 8)[1],
                max(
                    _struct.unpack_from("<IIII", raw_bin, sec_off + idx * 40 + 8)[0],
                    _struct.unpack_from("<IIII", raw_bin, sec_off + idx * 40 + 8)[2],
                ),
                _struct.unpack_from("<IIII", raw_bin, sec_off + idx * 40 + 8)[3],
            )
            for idx in range(n_sec)
        ]

        def _rva2off(rva: int) -> int:
            for vrva, vspan, rptr in pe_secs:
                if vrva <= rva < vrva + vspan:
                    return rptr + (rva - vrva)
            raise AssertionError(f"Unmapped PE RVA {rva:#x}")

        linked_libs = []
        if imp_rva and imp_sz:
            cur_off = _rva2off(imp_rva)
            while True:
                oft, _, _, nrva, ft = _struct.unpack_from("<IIIII", raw_bin, cur_off)
                if oft == 0 and nrva == 0 and ft == 0:
                    break
                noff = _rva2off(nrva)
                linked_libs.append(raw_bin[noff : raw_bin.index(b"\x00", noff)].decode("ascii", errors="replace").lower())
                cur_off += 20
        assert "torch_python.dll" not in linked_libs, f"Unexpected torch_python.dll linkage: {linked_libs}"
        for dname in linked_libs:
            assert not (dname.startswith("python") and dname != "python3.dll"), (
                f"Expected PEP-384 python3.dll only, found minor-specific '{dname}' in {linked_libs}"
            )
        abi_summary = "python3.dll+libtorch"
    else:
        assert b"libtorch_python" not in raw_bin, f"Unexpected libtorch_python linkage in {abi_lib}"
        assert b"libpython3." not in raw_bin, f"Unexpected minor-specific libpython3.X linkage in {abi_lib}"
        abi_summary = "ELF-abi3+libtorch"

    assert hasattr(torch.ops, getattr(ops, "__name__", "_ray_attn_c"))
    print(
        f"[21/52] Stable-ABI (cp310-abi3) Dispatcher: "
        f"NS={getattr(ops, '__name__', '_ray_attn_c')} | Linkage={abi_summary} | TorchPy=0"
    )

    # 22. Hardware TMA (`cp.async.bulk` + `mbarrier` + Pre-Swizzled Bricks) Occupancy & Parity Gate
    occ_map = {}
    tma_min_cos = 1.0
    for hd22 in (64, 96, 128, 256):
        od22 = int(ops.get_dense_mma_occupancy(hd22))
        os22 = int(ops.get_sparse_mma_occupancy(hd22))
        req22 = 1 if hd22 == 256 else 2
        assert od22 >= req22 and os22 >= req22, (
            f"Expected >= {req22} CTAs/SM at D={hd22}, got Dense={od22}, Sparse={os22}"
        )
        occ_map[hd22] = min(od22, os22)

        q22 = torch.randn(1, 256, 8, hd22, device="cuda", dtype=torch.bfloat16) * 0.35
        k22 = torch.randn(1, 256, 2, hd22, device="cuda", dtype=torch.bfloat16) * 0.35
        v22 = torch.randn(1, 256, 2, hd22, device="cuda", dtype=torch.bfloat16) * 0.35
        ref22 = F.scaled_dot_product_attention(
            q22.float().transpose(1, 2),
            k22.float().transpose(1, 2).repeat_interleave(4, dim=1),
            v22.float().transpose(1, 2).repeat_interleave(4, dim=1),
        ).transpose(1, 2)
        out22 = ray_attention(q22, k22, v22, grid_hw=(16, 16), dense_mode=False, max_active_bricks=3)
        tma_min_cos = min(tma_min_cos, _cos_sim(out22, ref22))
    assert tma_min_cos > 0.9990
    print(
        f"[22/52] Hardware TMA & Occupancy Gate    : "
        f"Occ(64/96/128/256)={occ_map[64]}/{occ_map[96]}/{occ_map[128]}/{occ_map[256]} CTAs/SM | "
        f"MinCos={tma_min_cos:.6f}"
    )

    # 23. Hardware `stmatrix.sync` (`STSM`) Swizzled Epilogues & PTX L2 Residency Hints Gate
    torch.manual_seed(1160)
    stsm_min_cos = 1.0
    for hd23 in (64, 96, 128, 256):
        s23 = 17 + 3 * 12 * 14  # 521 tokens (unaligned tail + negative prefix sinks)
        q23 = torch.randn(1, s23, 8, hd23, device="cuda", dtype=torch.bfloat16) * 0.35
        k23 = torch.randn(1, s23, 2, hd23, device="cuda", dtype=torch.bfloat16) * 0.35
        v23 = torch.randn(1, s23, 2, hd23, device="cuda", dtype=torch.bfloat16) * 0.35
        g23_elem = torch.randn(1, s23, 8, hd23, device="cuda", dtype=torch.bfloat16) * 0.4
        ref23 = F.scaled_dot_product_attention(
            q23.float().transpose(1, 2),
            k23.float().transpose(1, 2).repeat_interleave(4, dim=1),
            v23.float().transpose(1, 2).repeat_interleave(4, dim=1),
        ).transpose(1, 2) * torch.sigmoid(g23_elem.float())
        out23_d = ray_attention(
            q23, k23, v23, grid_size=(3, 12, 14), num_sink_tokens=-17,
            dense_mode=True, gate_logits=g23_elem,
        )
        out23_s = ray_attention(
            q23, k23, v23, grid_size=(3, 12, 14), num_sink_tokens=-17,
            dense_mode=False, max_active_bricks=8, gate_logits=g23_elem,
        )
        stsm_min_cos = min(stsm_min_cos, _cos_sim(out23_d, ref23), _cos_sim(out23_s, ref23))

    # Dual-stream MMDiT odd-tail Stage-C scatter (`img=255`, `txt=37`) across BF16 & FP8 backward
    qi23 = (torch.randn(1, 15 * 17, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    ki23 = (torch.randn(1, 15 * 17, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    vi23 = (torch.randn(1, 15 * 17, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    qt23 = (torch.randn(1, 37, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    kt23 = (torch.randn(1, 37, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    vt23 = (torch.randn(1, 37, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    doi23 = torch.randn_like(qi23) * 0.3
    dot23 = torch.randn_like(qt23) * 0.3
    oi23_b, ot23_b = ray_mmdit_joint_attention(
        qi23, ki23, vi23, qt23, kt23, vt23, grid_hw=(15, 17), head_dim=128, max_active_bricks=4, bwd_fp8=False
    )
    ((oi23_b.float() * doi23.float()).sum() + (ot23_b.float() * dot23.float()).sum()).backward()
    qi23_f, ki23_f, vi23_f = [t.detach().clone().requires_grad_(True) for t in (qi23, ki23, vi23)]
    qt23_f, kt23_f, vt23_f = [t.detach().clone().requires_grad_(True) for t in (qt23, kt23, vt23)]
    oi23_f, ot23_f = ray_mmdit_joint_attention(
        qi23_f, ki23_f, vi23_f, qt23_f, kt23_f, vt23_f, grid_hw=(15, 17), head_dim=128, max_active_bricks=4, bwd_fp8=True
    )
    ((oi23_f.float() * doi23.float()).sum() + (ot23_f.float() * dot23.float()).sum()).backward()
    stsm_bwd_cos = min(
        _cos_sim(qi23.grad, qi23_f.grad),
        _cos_sim(ki23.grad, ki23_f.grad),
        _cos_sim(vi23.grad, vi23_f.grad),
        _cos_sim(qt23.grad, qt23_f.grad),
        _cos_sim(kt23.grad, kt23_f.grad),
        _cos_sim(vt23.grad, vt23_f.grad),
    )
    assert stsm_min_cos > 0.9990 and stsm_bwd_cos > 0.9985
    print(
        f"[23/52] STSM Epilogues & L2 Hints Gate   : "
        f"FwdCos(64/96/128/256)={stsm_min_cos:.6f} | MMDiTBwdCos={stsm_bwd_cos:.6f}"
    )

    # 24. Batched PV / Ping-Pong Stagger, `MUFU.TANH` Gates, & Fused `moss_situ_ffn_act` Gate
    torch.manual_seed(1170)
    p1b_gate_cos = 1.0
    for hd24 in (64, 96, 128, 256):
        s24 = 256 + 9
        q24 = torch.randn(1, s24, 8, hd24, device="cuda", dtype=torch.bfloat16) * 0.35
        k24 = torch.randn(1, s24, 4, hd24, device="cuda", dtype=torch.bfloat16) * 0.35
        v24 = torch.randn(1, s24, 4, hd24, device="cuda", dtype=torch.bfloat16) * 0.35
        g24_h = torch.randn(1, s24, 8, device="cuda", dtype=torch.bfloat16) * 6.0
        g24_e = torch.randn(1, s24, 8, hd24, device="cuda", dtype=torch.bfloat16) * 6.0
        base24 = F.scaled_dot_product_attention(
            q24.float().transpose(1, 2),
            k24.float().transpose(1, 2).repeat_interleave(2, dim=1),
            v24.float().transpose(1, 2).repeat_interleave(2, dim=1),
        ).transpose(1, 2)
        ref24_h = base24 * (2.0 * torch.sigmoid(g24_h.float()).unsqueeze(-1))
        ref24_e = base24 * torch.sigmoid(g24_e.float())
        out24_h = ray_attention(q24, k24, v24, grid_hw=(16, 16), num_sink_tokens=9, dense_mode=True, gate_logits=g24_h)
        out24_e = ray_attention(q24, k24, v24, grid_hw=(16, 16), num_sink_tokens=9, dense_mode=False, max_active_bricks=4, gate_logits=g24_e)
        fp8_24, sc_24 = ray_attention(
            q24, k24, v24, grid_hw=(16, 16), num_sink_tokens=9, dense_mode=True, gate_logits=g24_e, return_fp8=True
        )
        p1b_gate_cos = min(
            p1b_gate_cos,
            _cos_sim(out24_h, ref24_h),
            _cos_sim(out24_e, ref24_e),
            _cos_sim(dequantize_fp8_output(fp8_24, sc_24), ref24_e),
        )

    situ_cos = 1.0
    for dt24, fd24 in ((torch.bfloat16, 8192), (torch.float16, 2048), (torch.float32, 66)):
        ug24 = torch.randn(2, 65, 2 * fd24, device="cuda", dtype=dt24) * 5.0
        h24, g24 = ug24.float().chunk(2, dim=-1)
        ref_situ = ((4.0 * torch.tanh(g24 / 4.0) * torch.sigmoid(g24)) * (25.0 * torch.tanh(h24 / 25.0))).to(dt24)
        act24 = moss_situ_ffn_act(ug24)
        assert act24.shape == (2, 65, fd24) and act24.dtype == dt24
        situ_cos = min(situ_cos, _cos_sim(act24, ref_situ))

    @torch.compile(fullgraph=True)
    def _compiled_situ24(x_ug: torch.Tensor) -> torch.Tensor:
        return moss_situ_ffn_act(x_ug)

    ug24_c = torch.randn(1, 128, 1024, device="cuda", dtype=torch.bfloat16) * 3.0
    situ_comp_diff = float((_compiled_situ24(ug24_c).float() - moss_situ_ffn_act(ug24_c).float()).abs().max().item())
    assert p1b_gate_cos > 0.9990 and situ_cos > 0.999999 and situ_comp_diff == 0.0
    print(
        f"[24/52] SFU-QMMA & MUFU.TANH / SiTU Gate : "
        f"GateCos={p1b_gate_cos:.6f} | SiTUCos={situ_cos:.6f} | CompileDiff={situ_comp_diff:.6f}"
    )

    # 25. Blackwell `SM120a` `WHT-NVFP4` (`OMMA.SF.16864`, `pv_fp4=True` & `nvfp4=True`) Gate
    torch.manual_seed(1180)
    is_sm120 = torch.cuda.get_device_capability()[0] == 12
    nv_occ_ok = True
    nv_min_pv_cos = 1.0
    nv_min_fp4_cos = 1.0
    for hd25 in (64, 96, 128, 256):
        od25 = int(ops.get_dense_nvfp4_occupancy(hd25))
        os25 = int(ops.get_sparse_nvfp4_occupancy(hd25))
        req25 = 1 if hd25 == 256 else 2
        if is_sm120:
            assert od25 >= req25 and os25 >= req25, (
                f"Expected NVFP4 occupancy >= {req25} at D={hd25}, got Dense={od25}, Sparse={os25}"
            )
        else:
            nv_occ_ok = nv_occ_ok and (od25 >= 0 and os25 >= 0)

        fv25 = F.interpolate(torch.randn(1, 2 * hd25, 2, 2, device="cuda"), size=(16, 16), mode="bilinear", align_corners=False)
        q25 = torch.randn(1, 256 + 12, 8, hd25, device="cuda", dtype=torch.bfloat16) * 0.45
        k25 = torch.randn(1, 256 + 12, 2, hd25, device="cuda", dtype=torch.bfloat16) * 0.45
        v25_img = (fv25.flatten(2).transpose(1, 2).contiguous().view(1, 256, 2, hd25) * 0.5).to(torch.bfloat16)
        v25_snk = torch.randn(1, 12, 2, hd25, device="cuda", dtype=torch.bfloat16) * 0.25
        v25 = torch.cat([v25_snk, v25_img], dim=1).contiguous()
        v25[:, 0, :, :] += 35.0
        ref25 = F.scaled_dot_product_attention(
            q25.float().transpose(1, 2),
            k25.float().transpose(1, 2).repeat_interleave(4, dim=1),
            v25.float().transpose(1, 2).repeat_interleave(4, dim=1),
        ).transpose(1, 2)
        o25_pv = ray_attention(q25, k25, v25, grid_hw=(16, 16), num_sink_tokens=-12, dense_mode=True, pv_fp4=True)
        o25_nv = ray_attention(q25, k25, v25, grid_hw=(16, 16), num_sink_tokens=-12, dense_mode=False, max_active_bricks=4, nvfp4=True)
        nv_min_pv_cos = min(nv_min_pv_cos, _cos_sim(o25_pv, ref25))
        nv_min_fp4_cos = min(nv_min_fp4_cos, _cos_sim(o25_nv, ref25))

    # Crest-adaptive QKNorm channel-outlier head promotion + Autograd + `torch.compile(fullgraph=True)`
    qo25 = torch.randn(1, 1024, 4, 128, device="cuda", dtype=torch.float32)
    ko25 = torch.randn(1, 1024, 2, 128, device="cuda", dtype=torch.float32)
    wq25 = torch.ones((1, 1, 4, 128), device="cuda") * 0.45
    wk25 = torch.ones((1, 1, 2, 128), device="cuda") * 0.45
    wq25[:, :, :2, :2] = 12.0
    wk25[:, :, 0, :2] = 12.0
    qo25_b = (F.rms_norm(qo25, (128,)) * wq25).to(torch.bfloat16).requires_grad_(True)
    ko25_b = (F.rms_norm(ko25, (128,)) * wk25).to(torch.bfloat16).requires_grad_(True)
    fv_o25 = F.interpolate(torch.randn(1, 2 * 128, 2, 2, device="cuda"), size=(32, 32), mode="bilinear", align_corners=False)
    vo25_b = (fv_o25.flatten(2).transpose(1, 2).contiguous().view(1, 1024, 2, 128) * 0.5).to(torch.bfloat16).requires_grad_(True)
    oo25 = ray_attention(qo25_b, ko25_b, vo25_b, grid_hw=(32, 32), dense_mode=True, nvfp4=True)
    oo25.float().pow(2).mean().backward()
    assert qo25_b.grad is not None and ko25_b.grad is not None and vo25_b.grad is not None
    ref_o25 = F.scaled_dot_product_attention(
        qo25_b.detach().float().transpose(1, 2),
        ko25_b.detach().float().transpose(1, 2).repeat_interleave(2, dim=1),
        vo25_b.detach().float().transpose(1, 2).repeat_interleave(2, dim=1),
    ).transpose(1, 2)
    crest_sqnr25 = 10.0 * math.log10(ref_o25.pow(2).sum().item() / ((oo25.detach().float() - ref_o25).pow(2).sum().item() + 1e-20))

    @torch.compile(fullgraph=True)
    def _compiled_nvfp4_25(qa: torch.Tensor, ka: torch.Tensor, va: torch.Tensor) -> torch.Tensor:
        return ray_attention(qa, ka, va, grid_hw=(32, 32), dense_mode=True, nvfp4=True)

    with torch.no_grad():
        comp_nv25_diff = float(
            (_compiled_nvfp4_25(qo25_b.detach(), ko25_b.detach(), vo25_b.detach()).float() - oo25.detach().float())
            .abs()
            .max()
            .item()
        )
    print(
        f"[25/52] SM120a WHT-NVFP4 & Outlier Gate  : "
        f"PVCos={nv_min_pv_cos:.6f} | FP4Cos={nv_min_fp4_cos:.6f} | CrestSQNR={crest_sqnr25:.2f}dB | CompDiff={comp_nv25_diff:.1e}"
    )
    assert nv_occ_ok and nv_min_pv_cos > 0.9992 and nv_min_fp4_cos > 0.9990 and crest_sqnr25 >= 28.5 and comp_nv25_diff == 0.0

    # 26. Blackwell Data-Center `SM100a` (`tcgen05` + `TMEM`) & Ampere `SM80` (`INT8+BF16/FP16`) Fallback Gate
    torch.manual_seed(1190)
    ops.set_arch_dispatch_override(80)
    try:
        assert int(ops.get_arch_dispatch_override()) == 80
        assert int(ops.resolve_quant_mode(0, False, False, False)) == 4
        assert int(ops.resolve_quant_mode(0, True, True, True)) == 4
        sm80_min_dense_cos = 1.0
        sm80_min_sparse_cos = 1.0
        for hd26 in (64, 96, 128, 256):
            od26 = int(ops.get_dense_sm80_occupancy(hd26))
            os26 = int(ops.get_sparse_sm80_occupancy(hd26))
            od100 = int(ops.get_dense_sm100_occupancy(hd26))
            os100 = int(ops.get_sparse_sm100_occupancy(hd26))
            exp26 = 2 if hd26 in (64, 96) else 1
            assert od26 >= exp26 and os26 >= exp26 and od100 >= 0 and os100 >= 0

            dt26 = torch.float16 if hd26 == 96 else torch.bfloat16
            fv26 = F.interpolate(
                torch.randn(1, 2 * hd26, 2, 2, device="cuda"), size=(16, 16), mode="bilinear", align_corners=False
            )
            q26 = torch.randn(1, 256 + 12, 8, hd26, device="cuda", dtype=dt26) * 0.45
            k26 = torch.randn(1, 256 + 12, 2, hd26, device="cuda", dtype=dt26) * 0.45
            v26_img = (fv26.flatten(2).transpose(1, 2).contiguous().view(1, 256, 2, hd26) * 0.5).to(dt26)
            v26_snk = torch.randn(1, 12, 2, hd26, device="cuda", dtype=dt26) * 0.25
            v26 = torch.cat([v26_snk, v26_img], dim=1).contiguous()
            v26[:, 0, :, :] += 50.0
            ref26 = F.scaled_dot_product_attention(
                q26.float().transpose(1, 2),
                k26.float().transpose(1, 2).repeat_interleave(4, dim=1),
                v26.float().transpose(1, 2).repeat_interleave(4, dim=1),
            ).transpose(1, 2)
            o26_d = ray_attention(q26, k26, v26, grid_hw=(16, 16), num_sink_tokens=-12, dense_mode=True)
            o26_s = ray_attention(q26, k26, v26, grid_hw=(16, 16), num_sink_tokens=-12, dense_mode=False, max_active_bricks=4)
            sm80_min_dense_cos = min(sm80_min_dense_cos, _cos_sim(o26_d, ref26))
            sm80_min_sparse_cos = min(sm80_min_sparse_cos, _cos_sim(o26_s, ref26))

        # Verify SM80 out-of-core streaming, `bwd_fp8=True -> BF16` auto-clamp, and `torch.compile(fullgraph=True)`
        q26_ooc = torch.randn(1, 8 * 16 * 16 + 16, 4, 128, dtype=torch.bfloat16) * 0.4
        k26_ooc = torch.randn(1, 8 * 16 * 16 + 16, 2, 128, dtype=torch.bfloat16) * 0.4
        v26_ooc = torch.randn(1, 8 * 16 * 16 + 16, 2, 128, dtype=torch.bfloat16) * 0.4
        out26_ooc = ray_out_of_core_attention(
            q26_ooc, k26_ooc, v26_ooc, grid_size=(8, 16, 16), num_sink_tokens=16, query_slabs=2, halo_pad_slabs=1
        )
        assert torch.isfinite(out26_ooc).all()

        qb26 = (torch.randn(1, 256, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.35).requires_grad_(True)
        kb26 = (torch.randn(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.35).requires_grad_(True)
        vb26 = (torch.randn(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.35).requires_grad_(True)
        do26 = torch.randn_like(qb26)
        ray_attention(qb26, kb26, vb26, grid_hw=(16, 16), dense_mode=False, bwd_fp8=False).backward(do26)
        dq26_ref, dk26_ref, dv26_ref = qb26.grad.clone(), kb26.grad.clone(), vb26.grad.clone()
        qb26.grad = kb26.grad = vb26.grad = None
        ray_attention(qb26, kb26, vb26, grid_hw=(16, 16), dense_mode=False, bwd_fp8=True).backward(do26)
        bwd26_clamp_diff = max(
            float((dq26_ref.float() - qb26.grad.float()).abs().max().item()),
            float((dk26_ref.float() - kb26.grad.float()).abs().max().item()),
            float((dv26_ref.float() - vb26.grad.float()).abs().max().item()),
        )

        @torch.compile(fullgraph=True)
        def _compiled_sm80_26(qa: torch.Tensor, ka: torch.Tensor, va: torch.Tensor) -> torch.Tensor:
            return ray_attention(qa, ka, va, grid_hw=(16, 16), dense_mode=False)

        with torch.no_grad():
            eag26 = ray_attention(qb26.detach(), kb26.detach(), vb26.detach(), grid_hw=(16, 16), dense_mode=False)
            comp26_diff = float((_compiled_sm80_26(qb26.detach(), kb26.detach(), vb26.detach()).float() - eag26.float()).abs().max().item())
    finally:
        ops.set_arch_dispatch_override(0)

    print(
        f"[26/52] SM100a tcgen05 & SM80 Fallback   : "
        f"DenseCos={sm80_min_dense_cos:.6f} | SparseCos={sm80_min_sparse_cos:.6f} | BwdClampDiff={bwd26_clamp_diff:.1e} | CompDiff={comp26_diff:.1e}"
    )
    assert sm80_min_dense_cos > 0.9998 and sm80_min_sparse_cos > 0.9990 and bwd26_clamp_diff == 0.0 and comp26_diff == 0.0

    # 27. Softmax-Deadzone Welford Moment Router (`DeadzoneMom`) & Cumulant-Mass Importance Gate
    torch.manual_seed(1200)
    assert int(ops.get_router_mode()) == ROUTER_DEADZONE_MOMENT
    assert int(ops.get_imp_mode()) == IMP_CUMULANT_MASS
    try:
        s27 = 64 * 64
        gy27, gx27 = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 64, device="cuda"),
            torch.linspace(-1.0, 1.0, 64, device="cuda"),
            indexing="ij",
        )
        pos27 = torch.stack([gy27.reshape(-1), gx27.reshape(-1)], dim=-1)  # [4096, 2]
        q27 = torch.zeros(1, s27, 8, 128, device="cuda", dtype=torch.float32)
        k27 = torch.zeros(1, s27, 8, 128, device="cuda", dtype=torch.float32)
        # Heads 0..1: Pure local 8x8 RBF heads (`s_local ~ +13 >> s_far ~ 0`, `ref_peak - s_far > 12` logits)
        cy27, cx27 = torch.meshgrid(
            torch.linspace(-0.875, 0.875, 8, device="cuda"),
            torch.linspace(-0.875, 0.875, 8, device="cuda"),
            indexing="ij",
        )
        centers27 = torch.stack([cy27.reshape(-1), cx27.reshape(-1)], dim=-1)  # [64, 2]
        dist2_27 = (pos27.unsqueeze(1) - centers27.unsqueeze(0)).pow(2).sum(dim=-1)  # [4096, 64]
        rbf27 = torch.exp(-dist2_27 / (2.0 * 0.085 * 0.085)) * 28.0
        loc_feat = torch.cat([rbf27, torch.randn(s27, 64, device="cuda") * 0.12], dim=-1)
        q27[0, :, 0:2, :] = loc_feat.unsqueeze(1)
        k27[0, :, 0:2, :] = loc_feat.unsqueeze(1)
        # Heads 2..3: Spatially coherent early-step diffuse heads (`sigma_far ~ 0.12 > 0.025` CLT floor)
        fd27 = F.interpolate(torch.randn(1, 2 * 128, 8, 8, device="cuda"), size=(64, 64), mode="bilinear", align_corners=False)
        diff_feat = fd27.flatten(2).transpose(1, 2).contiguous().view(s27, 2, 128) * 0.55
        q27[0, :, 2:4, :] = diff_feat + torch.randn(s27, 2, 128, device="cuda") * 0.05
        k27[0, :, 2:4, :] = diff_feat + torch.randn(s27, 2, 128, device="cuda") * 0.05
        # Heads 4..7: High-gain QKNorm global mirror-reflection heads (`by, bx` -> `(7-by, 7-bx)` & `(by, 7-bx)`)
        brk_proto = F.normalize(torch.randn(8, 8, 128, device="cuda"), dim=-1)
        by_tok = torch.arange(64, device="cuda").view(64, 1).expand(64, 64).reshape(-1) // 8
        bx_tok = torch.arange(64, device="cuda").view(1, 64).expand(64, 64).reshape(-1) // 8
        k_sem = brk_proto[by_tok, bx_tok] * 16.0
        q_sem = (
            0.92 * brk_proto[by_tok, bx_tok]
            + 1.00 * brk_proto[7 - by_tok, 7 - bx_tok]
            + 0.88 * brk_proto[by_tok, 7 - bx_tok]
        ) * 14.5
        q27[0, :, 4:8, :] = q_sem.unsqueeze(1)
        k27[0, :, 4:8, :] = k_sem.unsqueeze(1)
        # Give each 8x8 brick a distinct V signature on Heads 4..7 so missing mirror bricks hurts SQNR
        v_proto = torch.randn(8, 8, 4, 128, device="cuda") * 1.2
        fv27 = F.interpolate(torch.randn(1, 4 * 128, 8, 8, device="cuda"), size=(64, 64), mode="bilinear", align_corners=False)
        v27_f = torch.zeros(1, s27, 8, 128, device="cuda")
        v27_f[0, :, 0:4, :] = fv27.flatten(2).transpose(1, 2).contiguous().view(s27, 4, 128) * 0.45
        v27_f[0, :, 4:8, :] = v_proto[by_tok, bx_tok]
        v27_b = v27_f.to(torch.bfloat16)
        q27_b = q27.to(torch.bfloat16)
        k27_b = k27.to(torch.bfloat16)

        with torch.no_grad():
            ref27 = F.scaled_dot_product_attention(
                q27_b.float().transpose(1, 2), k27_b.float().transpose(1, 2), v27_b.float().transpose(1, 2)
            ).transpose(1, 2)

            def _sqnr27(cand: torch.Tensor) -> float:
                return 10.0 * math.log10(ref27.pow(2).sum().item() / ((cand.float() - ref27).pow(2).sum().item() + 1e-20))

            topo27 = eng.get_topology(q27_b, s27, (1, 64, 64), num_sink_tokens=0)

            # Default (`DeadzoneMom` + `CumulantMass`) vs `MaxMargin` (`DensitySpread`) vs pure `SolRowMoment`
            ops.set_router_policy(ROUTER_DEADZONE_MOMENT, IMP_CUMULANT_MASS)
            o27_dz, st27_dz = ops.ray_attn_nhd_forward(
                q27_b, k27_b, v27_b, topo27.brick_to_seq, topo27.brick_valid_count, topo27.brick_coords,
                0.0, False, True, True, 0, 1, 1, 1.35, 0, False, True
            )[:2]
            act_dz_all = float(st27_dz[:, :, 0].float().mean().item())
            act_dz_loc = float(st27_dz[:2, :, 0].float().mean().item())
            sqnr_dz_uncap = _sqnr27(o27_dz)

            ops.set_router_policy(ROUTER_MAX_MARGIN, IMP_DENSITY_SPREAD)
            o27_mm, st27_mm = ops.ray_attn_nhd_forward(
                q27_b, k27_b, v27_b, topo27.brick_to_seq, topo27.brick_valid_count, topo27.brick_coords,
                0.0, False, True, True, 0, 1, 1, 1.35, 0, False, True
            )[:2]
            act_mm_all = float(st27_mm[:, :, 0].float().mean().item())
            sqnr_mm_uncap = _sqnr27(o27_mm)

            ops.set_router_policy(ROUTER_SOL_ROW_MOMENT, IMP_CUMULANT_MASS)
            _, st27_sol = ops.ray_attn_nhd_forward(
                q27_b, k27_b, v27_b, topo27.brick_to_seq, topo27.brick_valid_count, topo27.brick_coords,
                0.0, False, True, True, 0, 1, 1, 1.35, 0, False, True
            )[:2]
            act_sol_loc = float(st27_sol[:2, :, 0].float().mean().item())

            # Budget-capped (`max_active_bricks=16`) comparison
            ops.set_router_policy(ROUTER_DEADZONE_MOMENT, IMP_CUMULANT_MASS)
            o27_dz_cap = ray_attention(q27_b, k27_b, v27_b, grid_hw=(64, 64), radius_h=1, radius_w=1, sem_margin=1.35, max_active_bricks=16)
            sqnr_dz_cap = _sqnr27(o27_dz_cap)

            ops.set_router_policy(ROUTER_MAX_MARGIN, IMP_DENSITY_SPREAD)
            o27_mm_cap = ray_attention(q27_b, k27_b, v27_b, grid_hw=(64, 64), radius_h=1, radius_w=1, sem_margin=1.35, max_active_bricks=16)
            sqnr_mm_cap = _sqnr27(o27_mm_cap)

        ops.set_router_policy(ROUTER_DEADZONE_MOMENT, IMP_CUMULANT_MASS)
        qb27 = q27_b[:, :256, :4, :].detach().clone().requires_grad_(True)
        kb27 = k27_b[:, :256, :2, :].detach().clone().requires_grad_(True)
        vb27 = v27_b[:, :256, :2, :].detach().clone().requires_grad_(True)
        do27 = torch.randn_like(qb27) * 0.3
        ray_attention(qb27, kb27, vb27, grid_hw=(16, 16), radius_h=0, radius_w=0, max_active_bricks=2).backward(do27)
        assert qb27.grad is not None and torch.isfinite(qb27.grad).all() and torch.isfinite(kb27.grad).all()
    finally:
        ops.set_router_policy(ROUTER_DEADZONE_MOMENT, IMP_CUMULANT_MASS)

    print(
        f"[27/52] DeadzoneMom & Cumulant-Mass Router: "
        f"UncapSQNR={sqnr_mm_uncap:.2f}->{sqnr_dz_uncap:.2f}dB ({act_mm_all:.1f}->{act_dz_all:.1f} brk, Loc {act_sol_loc:.1f}->{act_dz_loc:.1f}) | "
        f"CapSQNR={sqnr_mm_cap:.2f}->{sqnr_dz_cap:.2f}dB"
    )
    assert sqnr_dz_uncap > sqnr_mm_uncap and act_dz_all < act_mm_all and act_dz_loc < act_sol_loc
    assert sqnr_dz_cap >= sqnr_mm_cap + 0.5

    # 28. MiniMax-H3 3D Audio-Video DiT Adapter + `ROPE_SPLIT_PARTIAL_96` Forward/Backward & Empirical Scheduler
    sched_mmh3_q = RayStepScheduler.for_minimaxh3(50, preset="Quality")
    sched_mmh3_f = RayStepScheduler.for_minimaxh3(50, preset="Fast")
    assert {0, 2, 33, 38, 47}.issubset(sched_mmh3_q.mid_anchors)
    assert sched_mmh3_f.late_anchors == frozenset({0, 2, 33, 38, 47})
    assert sched_mmh3_q.resolve_3d(10, 0.99654, 600, 37758, grid_t=37, num_sun_bricks=8).dense_mode
    assert not sched_mmh3_q.resolve_3d(10, 0.96445, 600, 37758, grid_t=37, num_sun_bricks=8).dense_mode
    assert sched_mmh3_q.resolve_3d(47, 0.69565, 600, 37758, grid_t=37, num_sun_bricks=8).dense_mode

    def _apply_partial96_ref(x_nhd: torch.Tensor, c96: torch.Tensor, s96: torch.Tensor) -> torch.Tensor:
        xr, xp = x_nhd[..., :96], x_nhd[..., 96:]
        x1, x2 = xr.chunk(2, dim=-1)
        cb = c96.to(x_nhd.dtype)[None, :, None, :]
        sb = s96.to(x_nhd.dtype)[None, :, None, :]
        return torch.cat((xr * cb + torch.cat((-x2, x1), dim=-1) * sb, xp), dim=-1)

    class _DuckMMH3OrigProc:
        def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
            if getattr(attn, "fused_projections", False):
                q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            else:
                q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
            q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
            k = attn.norm_k(k.unflatten(-1, (attn.heads, -1)))
            v = v.unflatten(-1, (attn.heads, -1))
            if rotary_emb is not None:
                q = _apply_partial96_ref(q, *rotary_emb)
                k = _apply_partial96_ref(k, *rotary_emb)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
            ).transpose(1, 2).flatten(2, 3).to(q.dtype)
            return attn.to_out[1](attn.to_out[0](out))

    class _DuckMMH3Attn(torch.nn.Module):
        def __init__(self, hid: int, heads: int, fused: bool = False):
            super().__init__()
            self.heads = heads
            self.head_dim = 128
            self.fused_projections = fused
            inner = heads * 128
            if fused:
                self.to_qkv = torch.nn.Linear(hid, 3 * inner, bias=False)
            else:
                self.to_q = torch.nn.Linear(hid, inner, bias=False)
                self.to_k = torch.nn.Linear(hid, inner, bias=False)
                self.to_v = torch.nn.Linear(hid, inner, bias=False)
            self.norm_q = torch.nn.RMSNorm(128, eps=1e-5)
            self.norm_k = torch.nn.RMSNorm(128, eps=1e-5)
            self.to_out = torch.nn.ModuleList([torch.nn.Linear(inner, hid, bias=False), torch.nn.Identity()])
            self.processor = _DuckMMH3OrigProc()

        def set_processor(self, proc):
            self.processor = proc

        def forward(self, hs, rotary_emb=None, attention_mask=None):
            return self.processor(self, hs, rotary_emb, attention_mask)

    class _DuckMMH3Block(torch.nn.Module):
        def __init__(self, hid: int, heads: int, fused: bool = False):
            super().__init__()
            self.norm1 = torch.nn.RMSNorm(hid, eps=1e-5)
            self.attn = _DuckMMH3Attn(hid, heads, fused=fused)

        def forward(self, hs, rotary_emb=None):
            return hs + self.attn(self.norm1(hs), rotary_emb, None)

    class _DuckMMH3Refiner(torch.nn.Module):
        def __init__(self, hid: int, heads: int):
            super().__init__()
            self.refiner_blocks = torch.nn.ModuleList([_DuckMMH3Block(hid, heads, fused=False) for _ in range(2)])

        def forward(self, hs):
            for b in self.refiner_blocks:
                hs = b(hs, None)
            return hs

    class _DuckMMH3Model(torch.nn.Module):
        def __init__(self, hid: int = 384, heads: int = 4):
            super().__init__()
            self.proj_in = torch.nn.Linear(32, hid)
            self.audio_proj_in = torch.nn.Linear(16, hid)
            self.context_embedder = torch.nn.Linear(64, hid)
            self.token_refiner = _DuckMMH3Refiner(hid, heads)
            self.transformer_blocks = torch.nn.ModuleList(
                [_DuckMMH3Block(hid, heads, fused=(i % 2 == 1)) for i in range(4)]
            )
            self.proj_out = torch.nn.Linear(hid, 32)
            self.audio_proj_out = torch.nn.Linear(hid, 16)
            inv_f = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
            self.register_buffer("inv_f", inv_f, persistent=False)

        def forward(
            self,
            hidden_states,
            audio_hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            video_indices,
            audio_indices,
            text_indices,
        ):
            del token_tags
            f3 = position_ids.float().unsqueeze(-1) * self.inv_f.view(1, 1, -1)
            f48 = torch.cat(f3.unbind(dim=1), dim=-1)
            f96 = torch.cat((f48, f48), dim=-1)
            rotary_emb = (f96.cos(), f96.sin())

            v_e = self.proj_in(hidden_states)
            a_e = self.audio_proj_in(audio_hidden_states)
            t_e = self.token_refiner(self.context_embedder(encoder_hidden_states))
            hs = t_e.new_zeros((t_e.size(0), position_ids.size(0), t_e.size(-1)))
            hs = hs.index_copy(1, text_indices, t_e)
            hs = hs.index_copy(1, video_indices, v_e.to(t_e.dtype))
            hs = hs.index_copy(1, audio_indices, a_e.to(t_e.dtype))
            for blk in self.transformer_blocks:
                hs = blk(hs, rotary_emb)
            return self.proj_out(hs).index_select(1, video_indices), self.audio_proj_out(hs).index_select(1, audio_indices)

    torch.manual_seed(1210)
    mmh3_mod = _DuckMMH3Model().to(device="cuda", dtype=torch.bfloat16).eval()
    gt28, gh28, gw28 = 4, 8, 8
    s_txt28, s_cond28, s_aud28, s_vid28 = 24, 64, 20, gt28 * gh28 * gw28
    s_tot28 = s_txt28 + s_cond28 + s_aud28 + s_vid28

    pos28 = torch.zeros((s_tot28, 3), device="cuda", dtype=torch.float32)
    pos28[:s_txt28, 0] = torch.arange(s_txt28, device="cuda", dtype=torch.float32)
    v_start28 = s_txt28 + s_cond28 + s_aud28
    pos28[v_start28:, 0] = (100.0 + torch.arange(gt28, device="cuda", dtype=torch.float32)).repeat_interleave(gh28 * gw28)
    pos28[v_start28:, 1] = torch.arange(gh28, device="cuda", dtype=torch.float32).repeat_interleave(gw28).repeat(gt28)
    pos28[v_start28:, 2] = torch.arange(gw28, device="cuda", dtype=torch.float32).repeat(gt28 * gh28)

    txt_i28 = torch.arange(0, s_txt28, device="cuda")
    cond_i28 = torch.arange(s_txt28, s_txt28 + s_cond28, device="cuda")
    aud_i28 = torch.arange(s_txt28 + s_cond28, v_start28, device="cuda")
    vid_i28 = torch.cat((cond_i28, torch.arange(v_start28, s_tot28, device="cuda")))
    u_ts28 = torch.tensor([0.15, 0.35, 0.999], device="cuda", dtype=torch.float32)
    ts_idx28 = torch.zeros(s_tot28, device="cuda", dtype=torch.long)
    ts_idx28[aud_i28] = 1
    ts_idx28[cond_i28] = 2
    tags28 = torch.zeros(s_tot28, device="cuda", dtype=torch.long)

    v_in28 = torch.randn(1, s_cond28 + s_vid28, 32, device="cuda", dtype=torch.bfloat16) * 0.5
    a_in28 = torch.randn(1, s_aud28, 16, device="cuda", dtype=torch.bfloat16) * 0.5
    t_in28 = torch.randn(1, s_txt28, 64, device="cuda", dtype=torch.bfloat16) * 0.5

    with torch.no_grad():
        vr_ref28, ar_ref28 = mmh3_mod(v_in28, a_in28, t_in28, u_ts28, ts_idx28, tags28, pos28, vid_i28, aud_i28, txt_i28)
        install_minimaxh3_attention(mmh3_mod, preset="Dense")
        assert isinstance(mmh3_mod.transformer_blocks[0].attn.processor, RayMiniMaxH3AttnProcessor)
        vr_den28, ar_den28 = mmh3_mod(v_in28, a_in28, t_in28, u_ts28, ts_idx28, tags28, pos28, vid_i28, aud_i28, txt_i28)
        assert mmh3_mod._ray_attn_minimaxh3_state["grid_size"] == (gt28, gh28, gw28)
        assert mmh3_mod._ray_attn_minimaxh3_state["num_sink_tokens"] == v_start28
        assert abs(mmh3_mod._ray_attn_minimaxh3_state["step_sigma"] - 0.85) < 1e-4

        install_minimaxh3_attention(mmh3_mod, preset="Quality")
        set_minimaxh3_step_sigma(mmh3_mod, 0.75)
        vr_qual28, ar_qual28 = mmh3_mod(v_in28, a_in28, t_in28, u_ts28, ts_idx28, tags28, pos28, vid_i28, aud_i28, txt_i28)

        uninstall_minimaxh3_attention(mmh3_mod)
        vr_rest28, ar_rest28 = mmh3_mod(v_in28, a_in28, t_in28, u_ts28, ts_idx28, tags28, pos28, vid_i28, aud_i28, txt_i28)
        rest_diff28 = max(
            float((vr_rest28 - vr_ref28).abs().max().item()),
            float((ar_rest28 - ar_ref28).abs().max().item()),
        )

    # Verify `ROPE_SPLIT_PARTIAL_96` fused single-stream autograd `.backward()`
    qb28 = torch.randn(1, 192, 4 * 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kb28 = torch.randn(1, 192, 4 * 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vb28 = torch.randn(1, 192, 4 * 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wqb28 = torch.ones(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wkb28 = torch.ones(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ang28 = torch.randn(192, 48, device="cuda", dtype=torch.float32)
    c96_28, s96_28 = torch.cat((ang28, ang28), dim=-1).cos(), torch.cat((ang28, ang28), dim=-1).sin()
    cs28 = torch.cat(
        (
            c96_28[:, :48].unsqueeze(0).unsqueeze(2),
            s96_28[:, :48].unsqueeze(0).unsqueeze(2),
            torch.zeros((1, 192, 1, 32), device="cuda", dtype=torch.float32),
        ),
        dim=-1,
    ).contiguous()
    gob28 = torch.randn(1, 192, 4, 128, device="cuda", dtype=torch.bfloat16)

    q_r28 = qb28.detach().clone().requires_grad_(True)
    k_r28 = kb28.detach().clone().requires_grad_(True)
    v_r28 = vb28.detach().clone().requires_grad_(True)
    wq_r28 = wqb28.detach().clone().requires_grad_(True)
    wk_r28 = wkb28.detach().clone().requires_grad_(True)
    qnr28 = F.rms_norm(q_r28.view(1, 192, 4, 128).float(), (128,), wq_r28.float(), 1e-5).to(torch.bfloat16)
    knr28 = F.rms_norm(k_r28.view(1, 192, 4, 128).float(), (128,), wk_r28.float(), 1e-5).to(torch.bfloat16)
    o_r28 = F.scaled_dot_product_attention(
        _apply_partial96_ref(qnr28, c96_28, s96_28).transpose(1, 2).float(),
        _apply_partial96_ref(knr28, c96_28, s96_28).transpose(1, 2).float(),
        v_r28.view(1, 192, 4, 128).transpose(1, 2).float(),
    ).transpose(1, 2).to(torch.bfloat16)
    (o_r28 * gob28).sum().backward()

    o_ray28 = ray_single_stream_attention(
        qb28, kb28, vb28,
        grid_size=(2, 8, 8), num_sink_tokens=-64, head_dim=128,
        wq=wqb28, wk=wkb28, eps=1e-5, cos_sin_q=cs28, cos_sin_k=cs28,
        rope_mode=ROPE_SPLIT_PARTIAL_96, dense_mode=True,
    )
    (o_ray28 * gob28).sum().backward()

    c_den_v28 = _cos_sim(vr_den28, vr_ref28)
    c_den_a28 = _cos_sim(ar_den28, ar_ref28)
    c_qual_v28 = _cos_sim(vr_qual28, vr_ref28)
    c_bwd_dq28 = _cos_sim(qb28.grad, q_r28.grad)
    c_bwd_dk28 = _cos_sim(kb28.grad, k_r28.grad)
    print(
        f"[28/52] MiniMax-H3 3D AV Adapter & Partial-96 RoPE: "
        f"DenseCos=(v={c_den_v28:.6f}, a={c_den_a28:.6f}) | QualCos={c_qual_v28:.6f} | "
        f"BwdCos=(dQ={c_bwd_dq28:.6f}, dK={c_bwd_dk28:.6f}) | RestoreDiff={rest_diff28:.6f}"
    )
    assert c_den_v28 > 0.9990 and c_den_a28 > 0.9990 and c_qual_v28 > 0.9900
    assert c_bwd_dq28 > 0.9990 and c_bwd_dk28 > 0.9990 and rest_diff28 == 0.0

    # 29. Zero-Dependency `mmap` GGUF v2/v3 Binary Reader (`ray_attn/gguf.py`) Gate
    import ast
    import tempfile
    import tracemalloc
    from ray_attn import (
        GGML_QUANT_SIZES,
        GGMLQuantizationType,
        GGUFEndian,
        GGUFLazyArray,
        GGUFValueType,
        RayGGUFWriter,
        ggml_nbytes_for_elements,
        open_gguf,
        write_gguf_file,
    )

    gguf_mod_path = os.path.join(REPO_ROOT, "ray_attn", "gguf.py")
    with open(gguf_mod_path, "r", encoding="utf-8") as f29:
        tree29 = ast.parse(f29.read(), filename=gguf_mod_path)
    allowed29 = set(sys.stdlib_module_names) | {"torch", "__future__"}
    for n29 in ast.walk(tree29):
        if isinstance(n29, ast.Import):
            for a29 in n29.names:
                assert a29.name.split(".")[0] in allowed29, f"Forbidden import in gguf.py: {a29.name}"
        elif isinstance(n29, ast.ImportFrom) and n29.level == 0 and n29.module:
            assert n29.module.split(".")[0] in allowed29, f"Forbidden import in gguf.py: {n29.module}"

    torch.manual_seed(1220)
    fd29, p29 = tempfile.mkstemp(suffix=".gguf")
    os.close(fd29)
    p29_v2 = p29 + ".v2"
    p29_ren = p29 + ".renamed"
    try:
        q4k_len29 = ggml_nbytes_for_elements(48 * 256, GGMLQuantizationType.Q4_K)
        q6k_len29 = ggml_nbytes_for_elements(16 * 256, GGMLQuantizationType.Q6_K)
        iq4_len29 = ggml_nbytes_for_elements(16 * 256, GGMLQuantizationType.IQ4_XS)
        q4k_ref29 = torch.randint(0, 256, (q4k_len29,), dtype=torch.uint8)
        q6k_ref29 = torch.randint(0, 256, (q6k_len29,), dtype=torch.uint8)
        iq4_ref29 = torch.randint(0, 256, (iq4_len29,), dtype=torch.uint8)
        bf16_ref29 = torch.randn(32, 128, dtype=torch.bfloat16)

        w29 = RayGGUFWriter(p29, architecture="minimax_h3", version=3, alignment=64, endian=GGUFEndian.LITTLE)
        w29.add_config({"_class_name": "MiniMaxH3Transformer3DModel", "num_attention_heads": 56, "head_dim": 128})
        w29.add_string("comfyui.name_mapping", '{"t0000.weight": "transformer_blocks.0.attn.qkv.weight"}')
        w29.add_array("comfy.gguf.orig_shape.transformer_blocks.0.attn.qkv.weight", [48, 256], GGUFValueType.INT64)
        w29.add_array("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(32)], GGUFValueType.STRING)
        w29.add_raw_tensor("t0000.weight", (48, 256), GGMLQuantizationType.Q4_K, q4k_ref29)
        w29.add_raw_tensor("blocks.0.ffn.w2.weight", (16, 256), GGMLQuantizationType.Q6_K, q6k_ref29)
        w29.add_raw_tensor("blocks.0.ffn.w1.weight", (16, 256), GGMLQuantizationType.IQ4_XS, iq4_ref29)
        w29.add_tensor("context_embedder.weight", bf16_ref29)
        w29.write()

        write_gguf_file(
            p29_v2,
            {"norm.weight": torch.ones(128, dtype=torch.float32)},
            architecture="flux",
            version=2,
            alignment=32,
        )
        with open_gguf(p29_v2) as r29_v2:
            assert r29_v2.version == 2 and r29_v2.alignment == 32 and r29_v2.architecture == "flux"
            assert float(r29_v2.read_plain_tensor("norm.weight", device="cuda").sum().item()) == 128.0
        os.remove(p29_v2)

        rdr29 = open_gguf(p29, eager_array_max=8)
        assert rdr29.version == 3 and rdr29.alignment == 64 and (rdr29.data_offset % 64) == 0
        assert rdr29.architecture == "minimax_h3"
        assert rdr29.config is not None and rdr29.config["num_attention_heads"] == 56
        lazy29 = rdr29.get_kv("tokenizer.ggml.tokens", materialize=False)
        assert isinstance(lazy29, GGUFLazyArray) and len(lazy29) == 32 and lazy29[7] == "tok_7"

        # Warm one stream, then measure Python heap peak delta during mmap -> CUDA uint8 streaming
        _ = rdr29.stream_tensor_to_cuda("blocks.0.ffn.w1.weight", device="cuda")
        dst_pre29 = torch.empty((q4k_len29,), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        tracemalloc.start()
        tracemalloc.reset_peak()
        rdr29.stream_tensor_to_cuda("transformer_blocks.0.attn.qkv.weight", device="cuda", out=dst_pre29)
        torch.cuda.synchronize()
        _, heap_peak29 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        q_slice29 = rdr29.stream_tensor_to_cuda(
            "transformer_blocks.0.attn.qkv.weight", device="cuda", row_slice=(16, 32), as_2d_bytes=True
        )
        bf16_gpu29 = rdr29.read_plain_tensor("context_embedder.weight", device="cuda")
        q6k_gpu29 = rdr29.stream_tensor_to_cuda("blocks.0.ffn.w2.weight", device="cuda")

        exact_match29 = (
            torch.equal(dst_pre29.cpu(), q4k_ref29)
            and torch.equal(q_slice29.cpu(), q4k_ref29.view(48, -1)[16:32])
            and torch.equal(q6k_gpu29.cpu(), q6k_ref29)
            and torch.equal(bf16_gpu29.cpu(), bf16_ref29)
            and all(ti.is_aligned(64) for ti in rdr29.tensors)
        )

        # Deterministic `_mmap.close()` without `gc.collect()` must immediately unlock file on Windows/POSIX
        rdr29.close()
        assert rdr29.is_closed
        os.replace(p29, p29_ren)
        os.remove(p29_ren)
        unlinked29 = (not os.path.exists(p29)) and (not os.path.exists(p29_ren))
        del dst_pre29, q_slice29, bf16_gpu29, q6k_gpu29
    finally:
        for fp29 in (p29, p29_v2, p29_ren):
            if os.path.exists(fp29):
                try:
                    os.remove(fp29)
                except OSError:
                    pass

    print(
        f"[29/52] Zero-Dep GGUF v2/v3 mmap Stream  : "
        f"Types={len(GGML_QUANT_SIZES)} | Align=64B | Exact={exact_match29} | "
        f"HeapPeak={heap_peak29}B | Unlink={unlinked29}"
    )
    assert exact_match29 and heap_peak29 < 32768 and unlinked29

    # 30. Complete 35-Format Zero-Spill GGUF CUDA Unpack, Clip-Free `w_row_amax`, & FP8 / MXFP8 Gate
    import struct
    from ray_attn import (
        DEFAULT_KEEP_FP32_PATTERNS,
        FP8_E4M3_MAX,
        GGUF_QTYPE_F8_E4M3,
        GGUFCompressedTensor,
        dequantize_gguf_tensor,
        dequantize_gguf_to_fp8,
        dequantize_gguf_to_mxfp8,
        dequantize_mxfp8_tensor,
        extract_gguf_row_amax,
        prequantize_gguf_fp8,
        should_keep_fp32_parameter,
    )

    assert len(DEFAULT_KEEP_FP32_PATTERNS) >= 10
    assert should_keep_fp32_parameter("blocks.0.attn.norm_q.weight") is True
    assert should_keep_fp32_parameter("t_embedder.mlp.0.weight") is True
    assert should_keep_fp32_parameter("context_embedder.weight") is False

    rows30, cols30 = 8, 512  # divisible by 32, 64, 128, and 256
    g30 = torch.Generator(device="cpu").manual_seed(1230)
    verified_qtypes30 = 0
    min_fp8_sqnr30 = 999.0
    min_mx_sqnr30 = 999.0

    def _sqnr30(cand_t: torch.Tensor, ref_t: torch.Tensor) -> float:
        rf = ref_t.float()
        err = cand_t.float() - rf
        return 10.0 * math.log10((rf.pow(2).sum().item() + 1e-30) / (err.pow(2).sum().item() + 1e-30))

    # Sweep all 25 block-quantized GGMLQuantizationTypes (+ 36B Q8_1) with pure-torch valid headers
    for raw_qt30, (blk_sz30, type_sz30) in sorted(GGML_QUANT_SIZES.items()):
        if blk_sz30 == 1:
            continue
        qt30 = GGMLQuantizationType(raw_qt30)
        nb30 = (rows30 * cols30) // blk_sz30
        buf30 = bytearray(torch.randint(0, 256, (nb30 * type_sz30,), generator=g30, dtype=torch.uint8).tolist())
        d30 = (torch.rand((nb30,), generator=g30, dtype=torch.float32) * 1.2 + 0.1).to(torch.float16)
        dm30 = (torch.rand((nb30,), generator=g30, dtype=torch.float32) * 0.6 + 0.05).to(torch.float16)
        db30 = bytes(d30.reshape(-1).view(torch.uint8).tolist())
        mb30 = bytes(dm30.reshape(-1).view(torch.uint8).tolist())
        for b_i in range(nb30):
            off_b = b_i * type_sz30
            d_2b = db30[2 * b_i : 2 * b_i + 2]
            m_2b = mb30[2 * b_i : 2 * b_i + 2]
            if qt30 in (
                GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q5_0, GGMLQuantizationType.Q8_0,
                GGMLQuantizationType.IQ4_NL, GGMLQuantizationType.IQ4_XS, GGMLQuantizationType.IQ2_XXS,
                GGMLQuantizationType.IQ2_XS, GGMLQuantizationType.IQ2_S, GGMLQuantizationType.IQ3_XXS,
                GGMLQuantizationType.IQ3_S, GGMLQuantizationType.IQ1_S, GGMLQuantizationType.Q1_0,
            ):
                buf30[off_b : off_b + 2] = d_2b
            elif qt30 in (
                GGMLQuantizationType.Q4_1, GGMLQuantizationType.Q5_1,
                GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q5_K,
            ):
                buf30[off_b : off_b + 2] = d_2b
                buf30[off_b + 2 : off_b + 4] = m_2b
            elif qt30 == GGMLQuantizationType.Q2_K:
                buf30[off_b + 80 : off_b + 82] = d_2b
                buf30[off_b + 82 : off_b + 84] = m_2b
            elif qt30 == GGMLQuantizationType.Q3_K:
                buf30[off_b + 108 : off_b + 110] = d_2b
            elif qt30 == GGMLQuantizationType.Q6_K:
                buf30[off_b + 208 : off_b + 210] = d_2b
            elif qt30 in (GGMLQuantizationType.Q8_1, GGMLQuantizationType.Q8_K):
                buf30[off_b : off_b + 4] = struct.pack("<f", float(d30[b_i].item()))
            elif qt30 == GGMLQuantizationType.IQ1_M:
                du16 = struct.unpack("<H", d_2b)[0]
                for w_i in range(4):
                    ow = struct.unpack_from("<H", buf30, off_b + 48 + w_i * 2)[0] & 0x0FFF
                    struct.pack_into("<H", buf30, off_b + 48 + w_i * 2, ow | (((du16 >> (4 * w_i)) & 0x0F) << 12))
            elif qt30 == GGMLQuantizationType.TQ1_0:
                buf30[off_b + 52 : off_b + 54] = d_2b
            elif qt30 == GGMLQuantizationType.TQ2_0:
                tqs = torch.randint(0, 3, (64, 4), generator=g30, dtype=torch.uint8)
                buf30[off_b : off_b + 64] = bytes(
                    (tqs[:, 0] | (tqs[:, 1] << 2) | (tqs[:, 2] << 4) | (tqs[:, 3] << 6)).tolist()
                )
                buf30[off_b + 64 : off_b + 66] = d_2b
            elif qt30 == GGMLQuantizationType.MXFP4:
                buf30[off_b] = 124 + (b_i % 7)
            elif qt30 == GGMLQuantizationType.NVFP4:
                for g_i in range(4):
                    buf30[off_b + g_i] = 44 + ((b_i + g_i * 5) % 40)

        q_u8_30 = torch.tensor(list(buf30), dtype=torch.uint8, device="cuda")
        f32_30 = dequantize_gguf_tensor(q_u8_30, qt30, (rows30, cols30), out_dtype=torch.float32)
        bf16_30 = dequantize_gguf_tensor(q_u8_30, qt30, (rows30, cols30), out_dtype=torch.bfloat16)
        assert torch.isfinite(f32_30).all() and _cos_sim(bf16_30, f32_30.to(torch.bfloat16)) > 0.99999

        if qt30 == GGMLQuantizationType.Q8_0:
            raw_v = q_u8_30.cpu().view(nb30, 34)
            ref_q8 = (raw_v[:, :2].contiguous().view(torch.float16).float() * raw_v[:, 2:].view(torch.int8).float())
            assert float((f32_30.cpu() - ref_q8.reshape(rows30, cols30)).abs().max().item()) == 0.0

        amax_ref30 = f32_30.abs().amax(dim=-1).clamp_min(1e-12)
        amax_ex30 = extract_gguf_row_amax(q_u8_30, qt30, (rows30, cols30), exact=True)
        amax_bd30 = extract_gguf_row_amax(q_u8_30, qt30, (rows30, cols30), exact=False)
        assert float(((amax_ex30 - amax_ref30).abs() / amax_ref30).max().item()) < 1e-5
        assert bool((amax_bd30 + 1e-5 >= amax_ref30).all().item())

        w_fp8_30, r_ax30 = prequantize_gguf_fp8(q_u8_30, qt30, (rows30, cols30), row_amax=amax_bd30)
        sq_fp8_30 = _sqnr30(w_fp8_30.float() * (r_ax30.unsqueeze(-1) / FP8_E4M3_MAX), f32_30)
        w_mx30, sf_mx30 = dequantize_gguf_to_mxfp8(q_u8_30, qt30, (rows30, cols30))
        sq_mx30 = _sqnr30(dequantize_mxfp8_tensor(w_mx30, sf_mx30, torch.float32), f32_30)
        min_fp8_sqnr30 = min(min_fp8_sqnr30, sq_fp8_30)
        min_mx_sqnr30 = min(min_mx_sqnr30, sq_mx30)
        verified_qtypes30 += 1
        if qt30 == GGMLQuantizationType.Q4_K:
            q4k_sample30 = q_u8_30
            q4k_bytes30 = bytes(buf30)

    # Also verify 36B Q8_1 + all 9 plain scalar/float formats (`F32`, `F16`, `BF16`, `F64`, `F8_E4M3`, `I8..I64`)
    nb36_30 = (rows30 * cols30) // 32
    d36_30 = (torch.rand((nb36_30, 1), generator=g30, dtype=torch.float32) + 0.1).to(torch.float16)
    qs36_30 = torch.randint(-127, 128, (nb36_30, 32), generator=g30, dtype=torch.int8)
    raw36_30 = torch.cat(
        [d36_30.view(torch.uint8), torch.zeros_like(d36_30).view(torch.uint8), qs36_30.view(torch.uint8)], dim=-1
    ).reshape(-1).cuda()
    assert float(
        (dequantize_gguf_tensor(raw36_30, GGMLQuantizationType.Q8_1, (rows30, cols30), torch.float32).cpu()
         - (d36_30.float() * qs36_30.float()).reshape(rows30, cols30)).abs().max().item()
    ) == 0.0
    verified_qtypes30 += 1

    for qt_p30, dt_p30 in (
        (int(GGMLQuantizationType.F32), torch.float32),
        (int(GGMLQuantizationType.F16), torch.float16),
        (int(GGMLQuantizationType.BF16), torch.bfloat16),
        (int(GGMLQuantizationType.F64), torch.float64),
        (GGUF_QTYPE_F8_E4M3, torch.float8_e4m3fn),
        (int(GGMLQuantizationType.I8), torch.int8),
        (int(GGMLQuantizationType.I16), torch.int16),
        (int(GGMLQuantizationType.I32), torch.int32),
        (int(GGMLQuantizationType.I64), torch.int64),
    ):
        pt30 = (
            torch.randn(rows30, cols30, device="cuda", dtype=torch.float32).clamp(-8.0, 8.0).to(dt_p30)
            if dt_p30 in (torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.float8_e4m3fn)
            else torch.randint(-64, 64, (rows30, cols30), device="cuda", dtype=dt_p30)
        )
        assert float((dequantize_gguf_tensor(pt30, qt_p30, (rows30, cols30), torch.float32) - pt30.float()).abs().max().item()) < 1e-6
        verified_qtypes30 += 1

    # `torch.compile(fullgraph=True)` + `CUDAGraph` + `load_gguf_parameter` `keep_fp32` check
    def _gguf_op_chain30(qw: torch.Tensor):
        ax = extract_gguf_row_amax(qw, int(GGMLQuantizationType.Q4_K), (rows30, cols30), exact=False)
        wb = dequantize_gguf_tensor(qw, int(GGMLQuantizationType.Q4_K), (rows30, cols30), torch.bfloat16)
        wf = dequantize_gguf_to_fp8(qw, int(GGMLQuantizationType.Q4_K), (rows30, cols30), FP8_E4M3_MAX / ax)
        wm, sm = dequantize_gguf_to_mxfp8(qw, int(GGMLQuantizationType.Q4_K), (rows30, cols30))
        return wb, wf, wm, sm

    exp30 = torch._dynamo.explain(_gguf_op_chain30)(q4k_sample30)
    assert exp30.graph_count == 1 and exp30.graph_break_count == 0
    eag30 = _gguf_op_chain30(q4k_sample30)
    cmp30 = torch.compile(_gguf_op_chain30, fullgraph=True)(q4k_sample30)
    for e_t30, c_t30 in zip(eag30, cmp30):
        assert torch.equal(e_t30.view(torch.uint8), c_t30.view(torch.uint8))

    s30 = torch.cuda.Stream()
    s30.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s30):
        _ = _gguf_op_chain30(q4k_sample30)
    torch.cuda.current_stream().wait_stream(s30)
    cg30 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg30):
        cgo30 = _gguf_op_chain30(q4k_sample30)
    cg30.replay()
    for e_t30, g_t30 in zip(eag30, cgo30):
        assert torch.equal(e_t30.view(torch.uint8), g_t30.view(torch.uint8))

    with tempfile.TemporaryDirectory() as td30:
        gp30 = os.path.join(td30, "step2_loader.gguf")
        write_gguf_file(
            gp30,
            {
                "blocks.0.attn.qkv.weight": ((rows30, cols30), GGMLQuantizationType.Q4_K, q4k_bytes30),
                "blocks.0.attn_norm.weight": torch.ones(256, dtype=torch.float32),
                "context_embedder.weight": torch.randn(16, 256, dtype=torch.float32),
            },
            architecture="flux",
        )
        with open_gguf(gp30) as r30:
            cq30 = r30.load_gguf_parameter("blocks.0.attn.qkv.weight", device="cuda", compute_dtype=torch.bfloat16)
            ln30 = r30.load_gguf_parameter("blocks.0.attn_norm.weight", device="cuda", compute_dtype=torch.bfloat16)
            ce30 = r30.load_gguf_parameter("context_embedder.weight", device="cuda", compute_dtype=torch.bfloat16)
            assert isinstance(cq30, GGUFCompressedTensor) and cq30.row_amax is not None
            assert ln30.dtype == torch.float32 and ce30.dtype == torch.bfloat16
            assert torch.equal(cq30.unpack(torch.bfloat16), eag30[0])

    print(
        f"[30/52] Zero-Spill GGUF Unpack & FP8/MXFP8: "
        f"Formats={verified_qtypes30} | FP8={min_fp8_sqnr30:.2f}dB | MXFP8={min_mx_sqnr30:.2f}dB | "
        f"Compile=1G/0B | CUDAGraph=OK"
    )
    assert verified_qtypes30 == 36 and min_fp8_sqnr30 > 28.0 and min_mx_sqnr30 > 28.0

    # 31. Hardware Tensor-Core `RayGGUFLinear` (`MXFP8` / `FP8 E4M3` / `SM80 BF16`),
    #     Shared Multi-Projection Quantization, & Direct Stage-C `return_fp8 -> to_out` Fusion Gate
    from ray_attn import (
        RayGGUFLinear,
        bind_gguf_qkv_hook,
        forward_to_out_stage_c_fp8,
        project_qkv_gguf,
        project_shared_gguf,
    )

    ops31 = get_ray_ops()
    B31, S31, H31, D31 = 1, 256, 4, 128
    K31 = H31 * D31
    N31 = 512

    def _mk_q4k_31(rows_k: int, cols_k: int, seed_k: int) -> torch.Tensor:
        gk = torch.Generator(device="cpu").manual_seed(seed_k)
        nb_k = (rows_k * cols_k) // 256
        bk = bytearray(torch.randint(0, 256, (nb_k * 144,), generator=gk, dtype=torch.uint8).tolist())
        dk = (torch.rand((nb_k,), generator=gk, dtype=torch.float32) * 0.015 + 0.002).to(torch.float16)
        mk = (torch.rand((nb_k,), generator=gk, dtype=torch.float32) * 0.008 + 0.001).to(torch.float16)
        dbk = bytes(dk.reshape(-1).view(torch.uint8).tolist())
        mbk = bytes(mk.reshape(-1).view(torch.uint8).tolist())
        for bi in range(nb_k):
            bk[bi * 144 : bi * 144 + 2] = dbk[2 * bi : 2 * bi + 2]
            bk[bi * 144 + 2 : bi * 144 + 4] = mbk[2 * bi : 2 * bi + 2]
        return torch.tensor(list(bk), dtype=torch.uint8, device="cuda")

    qw_q31 = _mk_q4k_31(N31, K31, 3101)
    qw_k31 = _mk_q4k_31(N31, K31, 3102)
    qw_v31 = _mk_q4k_31(N31, K31, 3103)
    qw_o31 = _mk_q4k_31(K31, N31, 3104)
    bias31 = torch.randn(N31, device="cuda", dtype=torch.bfloat16) * 0.02

    x31 = torch.randn(B31, S31, K31, device="cuda", dtype=torch.bfloat16) * 0.4
    w_ref31 = dequantize_gguf_tensor(qw_q31, GGMLQuantizationType.Q4_K, (N31, K31), torch.float32)
    ref_y31 = F.linear(x31.float(), w_ref31, bias31.float())

    lin_mx31 = RayGGUFLinear(K31, N31, qw_q31, GGMLQuantizationType.Q4_K, bias=bias31, quant_mode="mxfp8")
    lin_fp8_31 = RayGGUFLinear(K31, N31, qw_q31, GGMLQuantizationType.Q4_K, bias=bias31, quant_mode="fp8")
    lin_bf16_31 = RayGGUFLinear(K31, N31, qw_q31, GGMLQuantizationType.Q4_K, bias=bias31, quant_mode="bf16")
    lin_auto31 = RayGGUFLinear(K31, N31, qw_q31, GGMLQuantizationType.Q4_K, bias=bias31, quant_mode="auto")

    cos_mx31 = _cos_sim(lin_mx31(x31), ref_y31)
    cos_fp8_31 = _cos_sim(lin_fp8_31(x31), ref_y31)
    cos_bf16_31 = _cos_sim(lin_bf16_31(x31), ref_y31)

    try:
        ops31.set_arch_dispatch_override(80)
        assert lin_auto31.resolve_active_mode(x31) == "bf16"
        ops31.set_arch_dispatch_override(89)
        assert lin_auto31.resolve_active_mode(x31) == "fp8"
    finally:
        ops31.set_arch_dispatch_override(0)

    # Unaligned N=24 fallback & autograd `x.requires_grad=True` fallback
    lin_odd31 = RayGGUFLinear(K31, 24, _mk_q4k_31(24, K31, 3105), GGMLQuantizationType.Q4_K)
    assert lin_odd31.resolve_active_mode(x31) == "bf16" and lin_odd31(x31).shape == (B31, S31, 24)
    xg31 = torch.randn(8, K31, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    lin_auto31(xg31).pow(2).mean().backward()
    assert xg31.grad is not None and torch.isfinite(xg31.grad).all()

    # Shared QKV bit-exactness (`MaxDiff == 0.0`) + Stage-C `return_fp8 -> to_out` + `torch.compile` + `CUDAGraph`
    tq31 = RayGGUFLinear(K31, N31, qw_q31, GGMLQuantizationType.Q4_K, quant_mode="auto")
    tk31 = RayGGUFLinear(K31, N31, qw_k31, GGMLQuantizationType.Q4_K, quant_mode="auto")
    tv31 = RayGGUFLinear(K31, N31, qw_v31, GGMLQuantizationType.Q4_K, quant_mode="auto")
    to31 = torch.nn.ModuleList([
        RayGGUFLinear(N31, K31, qw_o31, GGMLQuantizationType.Q4_K, quant_mode="auto"),
        torch.nn.Identity(),
    ])
    attn_stub31 = torch.nn.Module()
    attn_stub31.to_q, attn_stub31.to_k, attn_stub31.to_v = tq31, tk31, tv31
    bind_gguf_qkv_hook(attn_stub31)

    qi31, ki31, vi31 = tq31(x31), tk31(x31), tv31(x31)
    qs31, ks31, vs31 = project_qkv_gguf(attn_stub31, x31)
    sh_diff31 = max(
        float((qi31.float() - qs31.float()).abs().max().item()),
        float((ki31.float() - ks31.float()).abs().max().item()),
        float((vi31.float() - vs31.float()).abs().max().item()),
    )

    def _blk31(inp31: torch.Tensor) -> torch.Tensor:
        q_a, k_a, v_a = project_shared_gguf(inp31, (tq31, tk31, tv31))
        of8, osc = ray_attention(
            q_a.view(B31, S31, H31, D31),
            k_a.view(B31, S31, H31, D31),
            v_a.view(B31, S31, H31, D31),
            grid_hw=(16, 16),
            dense_mode=True,
            return_fp8=True,
        )
        return inp31 + forward_to_out_stage_c_fp8(to31, of8, osc) * 0.1

    with torch.no_grad():
        exp31 = torch._dynamo.explain(_blk31)(x31)
        assert exp31.graph_count == 1 and exp31.graph_break_count == 0
        eag_b31 = _blk31(x31)
        cmp_b31 = torch.compile(_blk31, fullgraph=True)(x31)
        comp_cos31 = _cos_sim(cmp_b31, eag_b31)

        pool31 = torch.cuda.graph_pool_handle()
        st31 = torch.cuda.Stream()
        st31.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st31):
            for _ in range(2):
                _ = _blk31(x31)
        torch.cuda.current_stream().wait_stream(st31)
        cg31 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg31, pool=pool31, stream=st31):
            cgo_b31 = _blk31(x31)
        cg31.replay()
        torch.cuda.synchronize()
        assert torch.equal(cgo_b31, eag_b31)

    print(
        f"[31/52] RayGGUFLinear + Shared QKV + StgC : "
        f"MXFP8={cos_mx31:.6f} | FP8={cos_fp8_31:.6f} | BF16={cos_bf16_31:.6f} | "
        f"ShareDiff={sh_diff31:.1e} | CompCos={comp_cos31:.6f}"
    )
    assert (
        cos_mx31 > 0.9990
        and cos_fp8_31 > 0.9990
        and cos_bf16_31 > 0.9999
        and sh_diff31 == 0.0
        and comp_cos31 > 0.9999
    )

    # 32. Zero-Merge GGUF LoRA Side-Branch (`attach_gguf_lora` / `detach_gguf_lora` / `adaln_t_table`)
    #     & VRAM-Budgeted Async Block Prefetcher (`GGUFBlockPrefetcher`) Gate
    import gc as _gc32
    import json as _json32
    from ray_attn import (
        GGUFBlockPrefetcher,
        attach_gguf_lora,
        detach_gguf_lora,
        inspect_safetensors_metadata,
        load_safetensors_state_dict,
        set_gguf_lora_strength,
        set_gguf_lora_timestep,
    )

    class _SmokeStep4Block(torch.nn.Module):
        def __init__(self, bi: int) -> None:
            super().__init__()
            self.scale_shift_table = torch.nn.Parameter(
                torch.randn(6, K31, device="cuda", dtype=torch.bfloat16) * 0.05
            )
            self.adaln_proj = torch.nn.Module()
            self.adaln_proj.linear = RayGGUFLinear(
                K31, K31, _mk_q4k_31(K31, K31, 3200 + bi * 10), GGMLQuantizationType.Q4_K
            )
            self.attn = torch.nn.Module()
            self.attn.to_q = RayGGUFLinear(
                K31, K31, _mk_q4k_31(K31, K31, 3201 + bi * 10), GGMLQuantizationType.Q4_K
            )
            self.attn.to_k = RayGGUFLinear(
                K31, 128, _mk_q4k_31(128, K31, 3202 + bi * 10), GGMLQuantizationType.Q4_K
            )
            self.attn.to_v = RayGGUFLinear(
                K31, 128, _mk_q4k_31(128, K31, 3203 + bi * 10), GGMLQuantizationType.Q4_K
            )
            self.attn.to_out = torch.nn.ModuleList(
                [RayGGUFLinear(K31, K31, _mk_q4k_31(K31, K31, 3204 + bi * 10), GGMLQuantizationType.Q4_K)]
            )

        def forward(self, h: torch.Tensor, temb_in: torch.Tensor) -> torch.Tensor:
            ada = self.adaln_proj.linear(temb_in).unsqueeze(1)
            q_t, k_t, v_t = project_shared_gguf(h, (self.attn.to_q, self.attn.to_k, self.attn.to_v))
            of8, osc = ray_attention(
                q_t.view(B31, S31, H31, D31),
                k_t.view(B31, S31, 1, D31),
                v_t.view(B31, S31, 1, D31),
                grid_hw=(16, 16),
                dense_mode=True,
                return_fp8=True,
            )
            return h + (
                forward_to_out_stage_c_fp8(self.attn.to_out, of8, osc)
                + ada * 0.02
                + self.scale_shift_table[0].view(1, 1, K31)
            ) * 0.1

    class _SmokeStep4DiT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_SmokeStep4Block(bi) for bi in range(4)])

        def forward(self, x_in: torch.Tensor, temb_in: torch.Tensor) -> torch.Tensor:
            h = x_in
            for blk in self.blocks:
                h = blk(h, temb_in)
            return h

    m32 = _SmokeStep4DiT().eval()
    temb32 = torch.randn(B31, K31, device="cuda", dtype=torch.bfloat16) * 0.3
    t_step32 = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    with torch.no_grad():
        base_out32 = m32(x31, temb32).clone()

    with tempfile.TemporaryDirectory() as td32:
        lora_sf32 = os.path.join(td32, "smoke_lora.safetensors")
        tbl_sf32 = os.path.join(td32, "adaln_t_table.safetensors")

        def _dump_sf32(p_sf: str, t_map: dict, meta_map: dict | None = None) -> None:
            dt_codes = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}
            hdr_obj: dict = {"__metadata__": meta_map} if meta_map else {}
            raw_parts = []
            cur_b = 0
            for tk, tv in t_map.items():
                t_c = tv.detach().cpu().contiguous()
                rb = bytes(t_c.view(torch.uint8).reshape(-1).tolist())
                hdr_obj[tk] = {"dtype": dt_codes[t_c.dtype], "shape": list(t_c.shape), "data_offsets": [cur_b, cur_b + len(rb)]}
                raw_parts.append(rb)
                cur_b += len(rb)
            hj = _json32.dumps(hdr_obj).encode("utf-8")
            hj += b" " * ((8 - len(hj) % 8) % 8)
            with open(p_sf, "wb") as fsf:
                fsf.write(_struct.pack("<Q", len(hj)))
                fsf.write(hj)
                for rp in raw_parts:
                    fsf.write(rp)

        qkv_d32 = torch.randn(16, K31, dtype=torch.float16) * 0.05
        qkv_u32 = torch.randn(K31 + 256, 16, dtype=torch.float16) * 0.05
        _dump_sf32(
            lora_sf32,
            {
                "diffusion_model.blocks.0.attn.qkv_proj.lora_down.weight": qkv_d32,
                "diffusion_model.blocks.0.attn.qkv_proj.lora_up.weight": qkv_u32,
                "diffusion_model.blocks.0.scale_shift_table.diff": torch.randn(6, K31, dtype=torch.float32) * 0.1,
                "diffusion_model.blocks.2.adaln_proj.linear.diff": torch.randn(K31, 8, dtype=torch.float32) * 0.1,
                "diffusion_model.blocks.3.attn.out_proj.lora_A.weight": torch.randn(16, K31, dtype=torch.float16) * 0.05,
                "diffusion_model.blocks.3.attn.out_proj.lora_B.weight": torch.randn(K31, 16, dtype=torch.float16) * 0.05,
            },
            {"alpha": "16.0", "sigmas": "1.0, 0.7, 0.3, 0.0"},
        )
        _dump_sf32(tbl_sf32, {"adaln_t_table": torch.linspace(-0.5, 0.5, 1025 * 8, dtype=torch.float32).reshape(1025, 8)})

        meta32 = inspect_safetensors_metadata(lora_sf32)
        sd_chk32, _ = load_safetensors_state_dict(tbl_sf32, device="cpu")
        assert meta32.get("alpha") == "16.0" and sd_chk32["adaln_t_table"].shape == (1025, 8)
        del sd_chk32

        # Warm up ATen cuBLAS/cuBLASLt internal workspace pools once before steady-state VRAM measurement
        _ = attach_gguf_lora(m32, lora_sf32, strength=0.5)
        set_gguf_lora_timestep(m32, t_step32)
        with torch.no_grad():
            _ = m32(x31, temb32)
        detach_gguf_lora(m32)
        _gc32.collect()
        torch.cuda.synchronize()
        vram_pre32 = torch.cuda.memory_allocated()

        act32 = attach_gguf_lora(m32, lora_sf32, strength=0.9)
        assert not act32.unmatched_keys and act32.manual_sigmas == [1.0, 0.7, 0.3, 0.0]
        set_gguf_lora_timestep(m32, t_step32)
        set_gguf_lora_strength(m32, 0.85)
        with torch.no_grad():
            lora_full_out32 = m32(x31, temb32)
        assert float((lora_full_out32.float() - base_out32.float()).abs().max().item()) > 1e-3

        # 1. Detach LoRA and assert exact `0 B` (`0.000 MiB`) VRAM residue & `MaxDiff == 0.0` restoration
        lora_ref_cpu32 = lora_full_out32.detach().cpu()
        del lora_full_out32, act32
        detach_gguf_lora(m32)
        _gc32.collect()
        torch.cuda.synchronize()
        residue32 = torch.cuda.memory_allocated() - vram_pre32
        with torch.no_grad():
            restored_out32 = m32(x31, temb32)
        restore_diff32 = float((restored_out32.float() - base_out32.float()).abs().max().item())

        # 2. Re-attach and verify `torch.compile` (`1G/0B`) + `GGUFBlockPrefetcher` (`MaxDiff == 0.0`)
        _ = attach_gguf_lora(m32, lora_sf32, strength=0.85)
        set_gguf_lora_timestep(m32, t_step32)

        def _lora_b0_32(inp_x: torch.Tensor) -> torch.Tensor:
            q_a, k_a, v_a = project_shared_gguf(
                inp_x, (m32.blocks[0].attn.to_q, m32.blocks[0].attn.to_k, m32.blocks[0].attn.to_v)
            )
            return q_a + k_a.repeat(1, 1, 4) * 0.1 + v_a.repeat(1, 1, 4) * 0.1

        with torch.no_grad():
            exp32 = torch._dynamo.explain(_lora_b0_32)(x31)
            assert exp32.graph_count == 1 and exp32.graph_break_count == 0

        with GGUFBlockPrefetcher(m32, num_resident_blocks=1, empty_cache_on_init=False) as pref32:
            assert pref32.num_resident_blocks == 1 and pref32.num_offloaded_blocks == 3
            with torch.no_grad():
                pref_out32 = m32(x31, temb32)
            pref_diff32 = float((pref_out32.detach().cpu().float() - lora_ref_cpu32.float()).abs().max().item())
            assert pref_diff32 == 0.0 and pref32.prefetch_events_issued >= 3
        detach_gguf_lora(m32)
        os.remove(lora_sf32)
        os.remove(tbl_sf32)

    print(
        f"[32/52] Zero-Merge LoRA + BlockPrefetcher : "
        f"Residue={residue32}B | PrefetchDiff={pref_diff32:.1e} | RestoreDiff={restore_diff32:.1e} | Compile=1G/0B"
    )
    assert residue32 == 0 and pref_diff32 == 0.0 and restore_diff32 == 0.0

    # 33. Bidirectional ComfyUI-GGUF <-> Diffusers Key Remapper & Zero-Dequant Super-Block Row Slicer
    import ast as _ast33
    from collections import OrderedDict as _OD33
    from ray_attn import (
        GGUF_DIT_FAMILIES,
        RayGGUFWriter,
        can_byte_slice_gguf_rows,
        concat_gguf_compressed_rows,
        detect_gguf_dit_layout,
        mount_gguf_into_dit,
        remap_gguf_key,
        remap_gguf_state_dict,
        split_gguf_compressed_rows,
        stream_split_gguf_linears,
        swap_gguf_compressed_halves,
    )
    import ray_attn.gguf_remap as _gguf_remap_mod33

    # 33A. AST zero-dependency check on `ray_attn/gguf_remap.py` (`stdlib` + `torch` only)
    with open(_gguf_remap_mod33.__file__, "r", encoding="utf-8") as _f33:
        _tree33 = _ast33.parse(_f33.read(), filename=_gguf_remap_mod33.__file__)
    _allowed33 = set(sys.stdlib_module_names) | {"torch", "__future__"}
    for _n33 in _ast33.walk(_tree33):
        if isinstance(_n33, _ast33.Import):
            for _al33 in _n33.names:
                assert _al33.name.split(".")[0] in _allowed33, f"Forbidden import in gguf_remap.py: {_al33.name}"
        elif isinstance(_n33, _ast33.ImportFrom) and _n33.level == 0 and _n33.module:
            assert _n33.module.split(".")[0] in _allowed33, f"Forbidden from-import in gguf_remap.py: {_n33.module}"

    assert len(GGUF_DIT_FAMILIES) == 12
    assert can_byte_slice_gguf_rows(512, GGMLQuantizationType.Q4_K) is True
    assert can_byte_slice_gguf_rows(384, GGMLQuantizationType.Q4_K) is False

    # 33B. Zero-dequant `uint8` GQA row split + half-swap + round-trip `ComfyUI <-> Diffusers` (`MaxByteDiff == 0`)
    raw_qkv33 = _mk_q4k_31(768, 512, 3301)  # GQA [512, 128, 128] x 512
    amax_qkv33 = extract_gguf_row_amax(raw_qkv33, int(GGMLQuantizationType.Q4_K), (768, 512))
    comp_qkv33 = GGUFCompressedTensor("qkv", raw_qkv33, GGMLQuantizationType.Q4_K, (768, 512), row_amax=amax_qkv33)
    parts33, zd33 = split_gguf_compressed_rows(comp_qkv33, [512, 128, 128], names=["q", "k", "v"])
    assert zd33 is True
    ref_full33 = comp_qkv33.unpack(torch.float32)
    assert torch.equal(parts33[0].unpack(torch.float32), ref_full33[:512])
    assert torch.equal(parts33[1].unpack(torch.float32), ref_full33[512:640])
    assert torch.equal(parts33[2].unpack(torch.float32), ref_full33[640:768])
    sw33, ok_sw33 = swap_gguf_compressed_halves(comp_qkv33)
    assert ok_sw33 and torch.equal(sw33.unpack(torch.float32), torch.cat([ref_full33[384:], ref_full33[:384]], dim=0))
    cat33, ok_c33 = concat_gguf_compressed_rows(parts33)
    assert ok_c33 and torch.equal(cat33.qweight.reshape(-1), raw_qkv33.reshape(-1))

    # Round-trip `ComfyUI -> Diffusers -> ComfyUI` across Flux2, SD3, Wan, & MiniMax-H3
    comfy_sd33 = _OD33([
        ("double_blocks.0.img_attn.qkv.weight", GGUFCompressedTensor("iqkv", _mk_q4k_31(1536, 512, 3302), GGMLQuantizationType.Q4_K, (1536, 512))),
        ("single_blocks.0.linear1.weight", GGUFCompressedTensor("lin1", _mk_q4k_31(2560, 512, 3303), GGMLQuantizationType.Q4_K, (2560, 512))),
    ])
    diff_sd33, st_f33 = remap_gguf_state_dict(comfy_sd33, family="flux2", direction="comfy_to_diffusers")
    back_sd33, st_r33 = remap_gguf_state_dict(diff_sd33, family="flux2", direction="diffusers_to_comfy")
    assert st_f33.zero_dequant_splits == 2 and st_f33.gpu_fallback_splits == 0 and st_r33.zero_dequant_concats == 2
    rt_byte_diff33 = max(
        int((comfy_sd33[k].qweight.reshape(-1).int() - back_sd33[k].qweight.reshape(-1).int()).abs().max().item())  # type: ignore[union-attr]
        for k in comfy_sd33
    )
    assert remap_gguf_key("joint_blocks.0.x_block.attn.qkv.weight", family="sd3") == (
        "transformer_blocks.0.attn.to_q.weight",
        "transformer_blocks.0.attn.to_k.weight",
        "transformer_blocks.0.attn.to_v.weight",
    )
    assert remap_gguf_key("blocks.0.self_attn.q.weight", family="wan") == "blocks.0.attn1.to_q.weight"

    # 33C. `in_features % 256 != 0` (`384`) straddling `Q4_K` fallback + `mount_gguf_into_dit` (`meta` -> GPU)
    class _ComfyMini33(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.double_blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.double_blocks[0].img_attn = torch.nn.Module()
            self.double_blocks[0].img_attn.qkv = torch.nn.Linear(512, 1536, bias=False)
            self.double_blocks[0].img_attn.proj = torch.nn.Linear(512, 512, bias=False)

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            q_i, k_i, v_i = self.double_blocks[0].img_attn.qkv(x_in).chunk(3, dim=-1)
            return self.double_blocks[0].img_attn.proj(F.rms_norm(q_i + k_i + v_i, (512,)))

    class _DiffMini33(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
            tb = self.transformer_blocks[0]
            tb.attn = torch.nn.Module()
            tb.attn.to_q = torch.nn.Linear(512, 512, bias=False)
            tb.attn.to_k = torch.nn.Linear(512, 512, bias=False)
            tb.attn.to_v = torch.nn.Linear(512, 512, bias=False)
            tb.attn.to_out = torch.nn.ModuleList([torch.nn.Linear(512, 512, bias=False)])

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            tb = self.transformer_blocks[0]
            q_i, k_i, v_i = project_shared_gguf(x_in, (tb.attn.to_q, tb.attn.to_k, tb.attn.to_v))
            return tb.attn.to_out[0](F.rms_norm(q_i + k_i + v_i, (512,)))

    with tempfile.TemporaryDirectory() as td33:
        gp_strad33 = os.path.join(td33, "straddle384.gguf")
        wr33 = RayGGUFWriter(gp_strad33, architecture="sd3")
        wr33.add_array("comfy.gguf.orig_shape.joint_blocks.0.x_block.attn.qkv.weight", [1152, 384], elem_type=GGUFValueType.INT64)
        wr33.add_raw_tensor(
            "joint_blocks.0.x_block.attn.qkv.weight",
            (1152 * 384,),
            GGMLQuantizationType.Q4_K,
            _mk_q4k_31(1728, 256, 3304).cpu(),
        )
        wr33.write()
        with open_gguf(gp_strad33) as r_s33:
            assert detect_gguf_dit_layout(r_s33).family == "sd3"
            (sq33, sk33, sv33), is_zd_s33 = stream_split_gguf_linears(
                r_s33, "joint_blocks.0.x_block.attn.qkv.weight", [384, 384, 384]
            )
            assert is_zd_s33 is False and sq33.in_features == 384 and sk33.out_features == 384 and sv33.out_features == 384
        os.remove(gp_strad33)

        gp_m33 = os.path.join(td33, "comfy_mount.gguf")
        write_gguf_file(
            gp_m33,
            {
                "double_blocks.0.img_attn.qkv.weight": ((1536, 512), GGMLQuantizationType.Q4_K, _mk_q4k_31(1536, 512, 3305).cpu()),
                "double_blocks.0.img_attn.proj.weight": ((512, 512), GGMLQuantizationType.Q4_K, _mk_q4k_31(512, 512, 3306).cpu()),
            },
            architecture="flux",
        )
        with torch.device("meta"):
            cm33 = _ComfyMini33()
            dm33 = _DiffMini33()
        rep_c33 = mount_gguf_into_dit(cm33, gp_m33, family="flux2", strict=True)
        rep_d33 = mount_gguf_into_dit(dm33, gp_m33, family="flux2", strict=True)
        assert rep_c33.mounted_linears == 2 and rep_d33.mounted_linears == 4 and rep_d33.zero_dequant_splits == 1
        with torch.no_grad():
            yc33 = cm33(x31)
            yd33 = dm33(x31)
            mount_diff33 = float((yc33.float() - yd33.float()).abs().max().item())
            exp33 = torch._dynamo.explain(dm33)(x31)
            assert exp33.graph_count == 1 and exp33.graph_break_count == 0
        os.remove(gp_m33)

    print(
        f"[33/52] GGUF Key Remapper & Zero-Deq Slice: "
        f"Families={len(GGUF_DIT_FAMILIES)} | RTByteDiff={rt_byte_diff33} | MountDiff={mount_diff33:.1e} | Fallback384=OK"
    )
    assert rt_byte_diff33 == 0 and mount_diff33 == 0.0

    # 34. Full DiT Integration Matrix, `load_gguf_dit()` Public API, `torch.compile`, `CUDAGraph`, & AST Gate
    from ray_attn import (
        bind_all_gguf_qkv_hooks,
        install_dit_attention,
        install_flux_attention,
        load_gguf_dit,
        release_gguf_dit_vram,
        resolve_linear_compute_dtype,
        uninstall_dit_attention,
        uninstall_flux_attention,
    )
    import ray_attn as _ray_pkg34

    # 34A. Full-package AST standalone purity gate (`stdlib` + `torch` only across ALL `ray_attn/**/*.py`)
    _pkg_root34 = os.path.dirname(_ray_pkg34.__file__)
    _ast_cnt34 = 0
    for _r34, _d34, _fs34 in os.walk(_pkg_root34):
        for _fn34 in sorted(_fs34):
            if not _fn34.endswith(".py"):
                continue
            _fp34 = os.path.join(_r34, _fn34)
            with open(_fp34, "r", encoding="utf-8") as _fh34:
                _tr34 = _ast33.parse(_fh34.read(), filename=_fp34)
            for _nd34 in _ast33.walk(_tr34):
                if isinstance(_nd34, _ast33.Import):
                    for _a34 in _nd34.names:
                        assert _a34.name.split(".")[0] in _allowed33, f"Forbidden import {_a34.name!r} in {_fp34}"
                elif isinstance(_nd34, _ast33.ImportFrom) and _nd34.level == 0 and _nd34.module:
                    assert _nd34.module.split(".")[0] in _allowed33, f"Forbidden from-import {_nd34.module!r} in {_fp34}"
            _ast_cnt34 += 1
    assert _ast_cnt34 >= 22

    # 34B. `MOSS-Image` (`nn.ModuleDict` duck-typing + `SiTU` FFN + `return_dict=True` PyTree) via `load_gguf_dit`
    class _SmokeMoss34(torch.nn.Module):
        def __init__(self, dim: int = 512, heads: int = 4) -> None:
            super().__init__()
            self.video_embedder = torch.nn.Linear(64, dim, bias=False)
            self.txt_proj = torch.nn.Linear(64, dim, bias=False)
            self.time_embedding = torch.nn.Sequential(
                torch.nn.Linear(256, dim), torch.nn.SiLU(), torch.nn.Linear(dim, dim)
            )
            self.shared_block_modulation = torch.nn.Linear(dim, 6 * dim)
            self.video_head_modulation = torch.nn.Linear(dim, 2 * dim)
            self.final_norm_video = torch.nn.RMSNorm(dim, eps=1e-6)
            self.final_linear_video = torch.nn.Linear(dim, 64, bias=False)
            layers = []
            for _ in range(2):
                blk = torch.nn.Module()
                blk.heads = heads
                blk.norm1 = torch.nn.RMSNorm(dim, eps=1e-6)
                blk.norm2 = torch.nn.RMSNorm(dim, eps=1e-6)
                blk.q_norm = torch.nn.RMSNorm(128, eps=1e-6)
                blk.k_norm = torch.nn.RMSNorm(128, eps=1e-6)
                blk.proj = torch.nn.ModuleDict({
                    "q": torch.nn.Linear(dim, dim, bias=False),
                    "k": torch.nn.Linear(dim, dim, bias=False),
                    "v": torch.nn.Linear(dim, dim, bias=False),
                    "o": torch.nn.Linear(dim, dim, bias=False),
                    "ffn_up_gate": torch.nn.Linear(dim, 2 * dim, bias=False),
                    "ffn_down": torch.nn.Linear(dim, dim, bias=False),
                })
                layers.append(blk)
            self.layers = torch.nn.ModuleList(layers)

        def rope(self, gh: int, gw: int, s_txt: int, dev: torch.device) -> torch.Tensor:
            s_tot = gh * gw + s_txt
            pos = torch.arange(s_tot, device=dev, dtype=torch.float32).unsqueeze(-1) * 0.02
            fr = torch.arange(1, 65, device=dev, dtype=torch.float32).unsqueeze(0) * 0.03
            th = pos * fr
            return torch.cat((th.sin(), th.cos()), dim=-1).unsqueeze(0)

        def text_embedder(self, ctx: torch.Tensor, rope_txt: torch.Tensor) -> torch.Tensor:
            del rope_txt
            return self.txt_proj(ctx)

        def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor, encoder_attention_mask=None, return_dict: bool = True, skip_layers=None):
            from ray_attn.integrations.moss import _make_moss_output

            del encoder_attention_mask, skip_layers
            b, _, gh, gw = hidden_states.shape
            dim, h = self.video_embedder.out_features, self.layers[0].heads
            s_img, s_txt = gh * gw, encoder_hidden_states.shape[1]
            s_tot = s_img + s_txt
            dev = hidden_states.device
            freq = 10000.0 ** (-torch.arange(128, device=dev, dtype=torch.float64) / 128)
            ph = timestep.to(device=dev, dtype=torch.float64).reshape(-1, 1).expand(b, 1) * freq
            te = torch.cat((ph.cos(), ph.sin()), dim=-1).float()
            tv = self.time_embedding(te.to(resolve_linear_compute_dtype(self.time_embedding[0], hidden_states.dtype))).float()
            mod = self.shared_block_modulation(tv.to(resolve_linear_compute_dtype(self.shared_block_modulation, hidden_states.dtype))).view(b, 6, -1)
            hmod = self.video_head_modulation(tv.to(resolve_linear_compute_dtype(self.video_head_modulation, hidden_states.dtype))).view(b, 2, -1)
            sa, sca, ga, sf, scf, gf = mod.unbind(1)
            ve = self.video_embedder(hidden_states.flatten(2).transpose(1, 2).contiguous())
            rp = self.rope(gh, gw, s_txt, dev).to(ve.dtype)
            sh_r, ch_r = rp.float().chunk(2, dim=-1)
            x = torch.cat((ve, self.text_embedder(encoder_hidden_states, rp[:, s_img:])), dim=1)
            c4, s4 = ch_r.unsqueeze(2), sh_r.unsqueeze(2)
            for blk in self.layers:
                y = F.rms_norm(x, (dim,), blk.norm1.weight.to(x.dtype), 1e-6) * (1 + sca[:, None]) + sa[:, None]
                qf = F.rms_norm(blk.proj["q"](y).float().view(b, s_tot, h, 128), (128,), blk.q_norm.weight.float(), 1e-6)
                kf = F.rms_norm(blk.proj["k"](y).float().view(b, s_tot, h, 128), (128,), blk.k_norm.weight.float(), 1e-6)
                q = torch.cat((qf[..., :64] * c4 - qf[..., 64:] * s4, qf[..., :64] * s4 + qf[..., 64:] * c4), dim=-1).to(x.dtype)
                k = torch.cat((kf[..., :64] * c4 - kf[..., 64:] * s4, kf[..., :64] * s4 + kf[..., 64:] * c4), dim=-1).to(x.dtype)
                v = blk.proj["v"](y).view(b, s_tot, h, 128)
                ao = F.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()).transpose(1, 2).reshape(b, s_tot, dim).to(x.dtype)
                x = x + blk.proj["o"](ao) * ga[:, None]
                yf = F.rms_norm(x, (dim,), blk.norm2.weight.to(x.dtype), 1e-6) * (1 + scf[:, None]) + sf[:, None]
                hf, gf_u = blk.proj["ffn_up_gate"](yf).chunk(2, dim=-1)
                act = (4.0 * torch.tanh(gf_u / 4.0) * torch.sigmoid(gf_u)) * (25.0 * torch.tanh(hf / 25.0))
                x = x + blk.proj["ffn_down"](act) * gf[:, None]
            xi = F.rms_norm(x[:, :s_img], (dim,), self.final_norm_video.weight.to(x.dtype), 1e-6) * (1 + hmod[:, 1, None]) + hmod[:, 0, None]
            xo = self.final_linear_video(xi).transpose(1, 2).reshape(b, -1, gh, gw)
            return _make_moss_output(self, xo) if return_dict else (xo,)

    with tempfile.TemporaryDirectory() as td34:
        gp34 = os.path.join(td34, "moss_step6.gguf")
        lp34 = os.path.join(td34, "moss_lora.safetensors")
        with torch.device("meta"):
            mm34 = _SmokeMoss34(512, 4)
        wr34 = RayGGUFWriter(gp34, architecture="moss")
        wr34.add_config({"dim": 512, "heads": 4})
        for idx34, (mp34, sub34) in enumerate(mm34.named_modules()):
            pfx34 = f"{mp34}." if mp34 else ""
            for pl34, pt34 in sub34.named_parameters(recurse=False):
                k34 = f"{pfx34}{pl34}"
                sh34 = tuple(int(s) for s in pt34.shape)
                if isinstance(sub34, torch.nn.Linear) and pl34 == "weight" and (sh34[0] * sh34[1]) % 256 == 0:
                    if sh34[1] % 256 == 0:
                        wr34.add_raw_tensor(k34, sh34, GGMLQuantizationType.Q4_K, _mk_q4k_31(sh34[0], sh34[1], 3400 + idx34).cpu())
                    else:
                        wr34.add_array(f"comfy.gguf.orig_shape.{k34}", list(sh34), elem_type=GGUFValueType.INT64)
                        wr34.add_raw_tensor(k34, (sh34[0] * sh34[1],), GGMLQuantizationType.Q4_K, _mk_q4k_31((sh34[0] * sh34[1]) // 256, 256, 3400 + idx34).cpu())
                elif "norm" in k34:
                    wr34.add_tensor(k34, torch.ones(sh34, dtype=torch.float32))
                else:
                    wr34.add_tensor(k34, torch.zeros(sh34, dtype=torch.float32))
        wr34.write()
        del mm34

        _dump_sf32(
            lp34,
            {
                "diffusion_model.layers.0.proj.q.lora_down.weight": torch.randn(16, 512, dtype=torch.float16) * 0.04,
                "diffusion_model.layers.0.proj.q.lora_up.weight": torch.randn(512, 16, dtype=torch.float16) * 0.04,
                "diffusion_model.layers.1.proj.ffn_down.lora_A.weight": torch.randn(16, 512, dtype=torch.float16) * 0.04,
                "diffusion_model.layers.1.proj.ffn_down.lora_B.weight": torch.randn(512, 16, dtype=torch.float16) * 0.04,
            },
            {"alpha": "16.0"},
        )

        # One-call `load_gguf_dit` (`Callable` -> `meta` -> `RayGGUFLinear` -> LoRA -> `install_dit_attention`)
        dit34, rep34 = load_gguf_dit(
            gp34, _SmokeMoss34, family="moss", preset="Dense", lora_paths=lp34, lora_strengths=0.8, strict=True, return_report=True
        )
        dit_off34 = load_gguf_dit(
            gp34, _SmokeMoss34, family="moss", preset="Dense", lora_paths=lp34, lora_strengths=0.8, num_resident_blocks=1, strict=True
        )
        assert rep34.mounted_linears == 19 and not rep34.missing_keys
        assert not hasattr(dit34.layers[0].proj["q"], "weight")
        assert resolve_linear_compute_dtype(dit34.layers[0].proj["q"]) == torch.bfloat16
        assert bind_all_gguf_qkv_hooks(dit34) >= 2

        lat34 = torch.randn(1, 64, 16, 16, device="cuda", dtype=torch.bfloat16) * 0.4
        ts34 = torch.tensor([550.0], device="cuda", dtype=torch.float32)
        ehs34 = torch.randn(1, 32, 64, device="cuda", dtype=torch.bfloat16) * 0.4

        with torch.no_grad():
            y_res34 = dit34(lat34, ts34, ehs34, return_dict=True).sample
            y_off34 = dit_off34(lat34, ts34, ehs34, return_dict=True).sample
            pref_diff34 = float((y_res34.float() - y_off34.float()).abs().max().item())
            assert pref_diff34 == 0.0

            # Per-layer parity vs `ggml` FP32 dequantization (`> 0.999`) + `uninstall_dit_attention` restoration
            gl_q34 = dit34.layers[0].proj["q"]
            xp34 = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16) * 0.4
            layer_cos34 = _cos_sim(gl_q34(xp34), F.linear(xp34.float(), gl_q34.unpack_weight(torch.float32)))

            set_gguf_lora_strength(dit34, 0.0)
            y_ray_nolo34 = dit34(lat34, ts34, ehs34, return_dict=True).sample.clone()
            uninstall_dit_attention(dit34)
            y_unp1_34 = dit34(lat34, ts34, ehs34, return_dict=True).sample.clone()
            attn_cos34 = _cos_sim(y_ray_nolo34, y_unp1_34)
            install_dit_attention(dit34, family="moss", preset="Dense")
            uninstall_dit_attention(dit34)
            y_unp2_34 = dit34(lat34, ts34, ehs34, return_dict=True).sample
            uninst_diff34 = float((y_unp1_34.float() - y_unp2_34.float()).abs().max().item())
            install_dit_attention(dit34, family="moss", preset="Dense")
            set_gguf_lora_strength(dit34, 0.8)

            # `torch.compile(fullgraph=True)` (`1G/0B`) + `CUDAGraph` private-pool mutated replay (`MaxDiff == 0.0`)
            def _step34(l_in: torch.Tensor) -> torch.Tensor:
                return dit34(l_in, ts34, ehs34, return_dict=True).sample

            exp34 = torch._dynamo.explain(_step34)(lat34)
            assert exp34.graph_count == 1 and exp34.graph_break_count == 0
            y_cmp34 = torch.compile(_step34, fullgraph=True)(lat34)
            comp_cos34 = _cos_sim(y_cmp34, y_res34)

            stat_lat34 = lat34.clone()
            pool34 = torch.cuda.graph_pool_handle()
            st34 = torch.cuda.Stream()
            st34.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st34):
                for _ in range(2):
                    _ = _step34(stat_lat34)
            torch.cuda.current_stream().wait_stream(st34)
            cg34 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg34, pool=pool34, stream=st34):
                cg_y34 = _step34(stat_lat34)
            stat_lat34.mul_(0.85)
            cg34.replay()
            torch.cuda.synchronize()
            cg_snap34 = cg_y34.clone()
            cg_diff34 = float((cg_snap34.float() - _step34(stat_lat34).float()).abs().max().item())

        # Also verify `install_flux_attention` / `uninstall_flux_attention` export & clean VRAM release
        assert callable(install_flux_attention) and callable(uninstall_flux_attention)
        del y_res34, y_off34, y_ray_nolo34, y_unp1_34, y_unp2_34, y_cmp34, cg34, cg_y34, cg_snap34, stat_lat34
        torch._dynamo.reset()
        freed_a34 = release_gguf_dit_vram(dit34)
        freed_b34 = release_gguf_dit_vram(dit_off34)
        assert freed_a34 > 0 and freed_b34 > 0 and dit34.layers[0].proj["q"].nbytes_vram == 0
        os.remove(gp34)
        os.remove(lp34)

    print(
        f"[34/52] load_gguf_dit + 12-Family + AST    : "
        f"AST={_ast_cnt34}py | LayerCos={layer_cos34:.6f} | AttnCos={attn_cos34:.6f} | "
        f"CompCos={comp_cos34:.6f} | CUDAGraphDiff={cg_diff34:.1e}"
    )
    assert (
        layer_cos34 > 0.999
        and attn_cos34 > 0.999
        and comp_cos34 > 0.999
        and cg_diff34 == 0.0
        and uninst_diff34 == 0.0
    )

    # 35. Zero-Spill `INT8 ConvRot` Activation/Weight Quantizer & Hardware `W8A8` Tensor-Core GEMM Gate
    import ast as _ast35
    from ray_attn import (
        CONVROT_SUPPORTED_GROUPSIZES,
        RayConvRotLinear,
        build_regular_hadamard,
        dequantize_convrot_weight,
        parse_comfy_quant_bytes,
        project_shared_convrot,
        quantize_convrot_activation,
        quantize_convrot_weight,
    )

    # 35A. `.cu`/`.cuh` header hygiene (`0` `<ATen/...>` / `<torch/...>`) & AST standalone purity (`23` `.py` files)
    _repo_r35 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for _rel_cu35 in (
        os.path.join("cuda", "ray_attn_convrot_quant.cu"),
        os.path.join("cuda", "ray_attn_convrot_gemm_epilogue.cu"),
        os.path.join("cuda", "ray_attn_convrot.cuh"),
    ):
        with open(os.path.join(_repo_r35, "csrc", _rel_cu35), "r", encoding="utf-8") as _fcu35:
            for _ln35 in _fcu35:
                _s35 = _ln35.strip()
                if _s35.startswith("#include"):
                    assert "ATen/" not in _s35 and "torch/" not in _s35, f"Forbidden include in {_rel_cu35}: {_s35}"

    _ast_cnt35 = 0
    _allowed35 = set(sys.stdlib_module_names) | {"torch", "__future__"}
    for _r35, _, _fns35 in os.walk(os.path.join(_repo_r35, "ray_attn")):
        for _fn35 in sorted(_fns35):
            if not _fn35.endswith(".py"):
                continue
            _ast_cnt35 += 1
            _fp35 = os.path.join(_r35, _fn35)
            with open(_fp35, "r", encoding="utf-8") as _fpy35:
                _tr35 = _ast35.parse(_fpy35.read(), filename=_fp35)
            for _nd35 in _ast35.walk(_tr35):
                if isinstance(_nd35, _ast35.Import):
                    for _al35 in _nd35.names:
                        assert _al35.name.split(".")[0] in _allowed35, f"Forbidden import {_al35.name!r} in {_fn35}"
                elif isinstance(_nd35, _ast35.ImportFrom) and _nd35.level == 0 and _nd35.module:
                    assert _nd35.module.split(".")[0] in _allowed35, f"Forbidden from-import {_nd35.module!r} in {_fn35}"
    assert _ast_cnt35 >= 23

    # 35B. Exact Regular Hadamard `R_G` parity (`G in {0, 4, 16, 32, 64, 128, 256}`) + `100x` outlier SQNR boost
    for _gs35 in (0, *CONVROT_SUPPORTED_GROUPSIZES):
        _uc35 = _gs35 > 0
        _x35 = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16) * 1.3
        _q35, _s35 = quantize_convrot_activation(_x35, convrot=_uc35, convrot_groupsize=_gs35 if _uc35 else 256)
        _xf35 = _x35.float()
        if _uc35:
            _h35 = build_regular_hadamard(_gs35, device="cuda", dtype=torch.float32)
            _xf35 = torch.matmul(_xf35.reshape(16, 512 // _gs35, _gs35), _h35).reshape(16, 512)
        _sr35 = (_xf35.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-30)
        _qr35 = (_xf35 / _sr35).round().clamp(-128.0, 127.0).to(torch.int8)
        assert float(((_s35 - _sr35).abs() / _sr35).max().item()) < 1e-6
        assert int((_q35.int() - _qr35.int()).abs().max().item()) <= 1
        _wd35 = dequantize_convrot_weight(_q35, _s35, convrot=_uc35, convrot_groupsize=_gs35 if _uc35 else 256, out_dtype=torch.float32)
        assert _cos_sim(_wd35, _x35.float()) > 0.9999

    _xo35 = torch.randn(128, 2048, device="cuda", dtype=torch.bfloat16) * 0.3
    _wo35 = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16) * 0.03
    _xo35[:, ::512] *= 100.0
    _wo35[:, 256::512] *= 20.0
    _ref35 = F.linear(_xo35.float(), _wo35.float())
    _lp35 = RayConvRotLinear.from_float(_wo35, convrot=False)
    _lc35 = RayConvRotLinear.from_float(_wo35, convrot=True, convrot_groupsize=256)
    _sq_p35 = 10.0 * math.log10(float(_ref35.pow(2).mean().item()) / float((_lp35(_xo35).float() - _ref35).pow(2).mean().item()))
    _sq_c35 = 10.0 * math.log10(float(_ref35.pow(2).mean().item()) / float((_lc35(_xo35).float() - _ref35).pow(2).mean().item()))
    _sq_gain35 = _sq_c35 - _sq_p35

    # 35C. `.comfy_quant` export/import, 3-way bit-exactness (`__dp4a` == Fused `mma.m16n8k32` == `torch._int_mm`),
    #      `SM80..SM120` dispatch, `project_shared_convrot`, autograd, `torch.compile(fullgraph=True)`, & `CUDAGraph`
    _b35 = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.02
    _qb35 = quantize_convrot_weight(_wo35, convrot=True, convrot_groupsize=256, bias=_b35)
    assert parse_comfy_quant_bytes(_qb35.comfy_quant) == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    _lin35 = RayConvRotLinear.from_comfy_quant(_qb35.weight, _qb35.weight_scale, _qb35.comfy_quant, bias=_b35)

    _xt35 = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16) * 0.4
    _y32_35 = _lin35(_xt35)
    _xq32_35, _xs32_35 = quantize_convrot_activation(_xt35, convrot=True, convrot_groupsize=256)
    _y_imm35 = custom_ops.convrot_int8_rescale_epilogue(
        torch._int_mm(_xq32_35, _lin35.qweight.t()), _xs32_35, _lin35.weight_scale, _lin35.bias, 1
    )
    _way3_diff35 = max(
        float((_y32_35.float() - _y_imm35.float()).abs().max().item()),
        float((_lin35(_xt35[:1]).float() - _y32_35[:1].float()).abs().max().item()),
        float((_lin35(_xt35[:7]).float() - _y32_35[:7].float()).abs().max().item()),
        float((_lin35(_xt35[:16]).float() - _y32_35[:16].float()).abs().max().item()),
    )

    _ops35 = get_ray_ops()
    try:
        for _cc35 in (80, 89, 90, 100, 120):
            _ops35.set_arch_dispatch_override(_cc35)
            assert torch.equal(_lin35(_xt35), _y32_35)
    finally:
        _ops35.set_arch_dispatch_override(0)

    _xg35 = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    _lin35(_xg35).pow(2).mean().backward()
    assert _xg35.grad is not None and torch.isfinite(_xg35.grad).all()

    _tq35 = RayConvRotLinear.from_float(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.04)
    _tk35 = RayConvRotLinear.from_float(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.04)
    _tv35 = RayConvRotLinear.from_float(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.04)
    _to35 = RayConvRotLinear.from_float(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.04)
    _ta35 = RayConvRotLinear.from_float(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.04)
    _xs_seq35 = torch.randn(1, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.4
    _temb35 = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16) * 0.3

    def _blk35(h_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        h_m = h_in + _ta35(t_in).unsqueeze(1) * 0.05
        q_c, k_c, v_c = project_shared_convrot(h_m, (_tq35, _tk35, _tv35))
        ao_c = ray_attention(
            q_c.view(1, 256, 4, 128),
            k_c.view(1, 256, 4, 128),
            v_c.view(1, 256, 4, 128),
            grid_hw=(16, 16),
            dense_mode=True,
        )
        return h_in + _to35(ao_c.reshape(1, 256, 512)) * 0.25

    with torch.no_grad():
        _qs35, _ks35, _vs35 = project_shared_convrot(_xs_seq35, (_tq35, _tk35, _tv35))
        _sh_diff35 = max(
            float((_qs35.float() - _tq35(_xs_seq35).float()).abs().max().item()),
            float((_ks35.float() - _tk35(_xs_seq35).float()).abs().max().item()),
            float((_vs35.float() - _tv35(_xs_seq35).float()).abs().max().item()),
        )
        torch._dynamo.reset()
        _exp35 = torch._dynamo.explain(_blk35)(_xs_seq35, _temb35)
        assert _exp35.graph_count == 1 and _exp35.graph_break_count == 0
        _ye35 = _blk35(_xs_seq35, _temb35)
        _yc35 = torch.compile(_blk35, fullgraph=True)(_xs_seq35, _temb35)
        _comp_cos35 = _cos_sim(_yc35, _ye35)

        _sx35 = _xs_seq35.clone()
        _st35 = _temb35.clone()
        _pl35 = torch.cuda.graph_pool_handle()
        _sm35 = torch.cuda.Stream()
        _sm35.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(_sm35):
            for _ in range(2):
                _ = _blk35(_sx35, _st35)
        torch.cuda.current_stream().wait_stream(_sm35)
        _cg35 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(_cg35, pool=_pl35, stream=_sm35):
            _cgy35 = _blk35(_sx35, _st35)
        _sx35.mul_(0.85)
        _st35.mul_(1.10)
        _cg35.replay()
        torch.cuda.synchronize()
        _cgsnap35 = _cgy35.clone()
        _cg_diff35 = float((_cgsnap35.float() - _blk35(_sx35, _st35).float()).abs().max().item())
        del _cg35, _cgy35, _cgsnap35
        torch._dynamo.reset()

    print(
        f"[35/52] Zero-Spill INT8 ConvRot + W8A8 GEMM: "
        f"AST={_ast_cnt35}py | OutlierGain=+{_sq_gain35:.2f}dB | 3WayDiff={_way3_diff35:.1e} | "
        f"CompCos={_comp_cos35:.6f} | CUDAGraphDiff={_cg_diff35:.1e}"
    )
    assert (
        _sq_gain35 > 18.0
        and _way3_diff35 == 0.0
        and _sh_diff35 == 0.0
        and _comp_cos35 > 0.9999
        and _cg_diff35 == 0.0
    )

    # 36. Streaming `.comfy_quant` & `_quantization_metadata` Single-File & Sharded Loader Gate
    import shutil
    from ray_attn import (
        RayFP32Linear,
        export_convrot_safetensors,
        load_convrot_dit,
        open_convrot_safetensors,
        release_convrot_dit_vram,
    )

    class _ComfySmoke36(torch.nn.Module):
        def __init__(self, dim: int = 384, mlp_dim: int = 768) -> None:
            super().__init__()
            self.img_in = torch.nn.Linear(64, dim)
            self.time_in = torch.nn.ModuleDict({"in_layer": torch.nn.Linear(128, dim), "out_layer": torch.nn.Linear(dim, dim)})
            self.double_blocks = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "img_attn": torch.nn.ModuleDict(
                                {"qkv": torch.nn.Linear(dim, 3 * dim, bias=True), "proj": torch.nn.Linear(dim, dim, bias=True)}
                            ),
                            "txt_attn": torch.nn.ModuleDict(
                                {"qkv": torch.nn.Linear(dim, 3 * dim, bias=True), "proj": torch.nn.Linear(dim, dim, bias=True)}
                            ),
                        }
                    )
                ]
            )
            self.single_blocks = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {"linear1": torch.nn.Linear(dim, 3 * dim + mlp_dim, bias=True), "linear2": torch.nn.Linear(dim + mlp_dim, dim, bias=True)}
                    )
                ]
            )
            self.final_layer = torch.nn.ModuleDict(
                {"adaLN_modulation": torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(dim, 2 * dim)), "linear": torch.nn.Linear(dim, 64)}
            )

    class _DiffSmoke36(torch.nn.Module):
        def __init__(self, dim: int = 384, mlp_dim: int = 768) -> None:
            super().__init__()
            self.x_embedder = torch.nn.Linear(64, dim)
            self.time_text_embed = torch.nn.ModuleDict(
                {"timestep_embedder": torch.nn.ModuleDict({"linear_1": torch.nn.Linear(128, dim), "linear_2": torch.nn.Linear(dim, dim)})}
            )
            attn = torch.nn.Module()
            attn.to_q = torch.nn.Linear(dim, dim, bias=True)
            attn.to_k = torch.nn.Linear(dim, dim, bias=True)
            attn.to_v = torch.nn.Linear(dim, dim, bias=True)
            attn.to_out = torch.nn.ModuleList([torch.nn.Linear(dim, dim, bias=True)])
            attn.add_q_proj = torch.nn.Linear(dim, dim, bias=True)
            attn.add_k_proj = torch.nn.Linear(dim, dim, bias=True)
            attn.add_v_proj = torch.nn.Linear(dim, dim, bias=True)
            attn.to_add_out = torch.nn.Linear(dim, dim, bias=True)
            blk = torch.nn.Module()
            blk.attn = attn
            self.transformer_blocks = torch.nn.ModuleList([blk])
            s_attn = torch.nn.Module()
            s_attn.to_q = torch.nn.Linear(dim, dim, bias=True)
            s_attn.to_k = torch.nn.Linear(dim, dim, bias=True)
            s_attn.to_v = torch.nn.Linear(dim, dim, bias=True)
            s_blk = torch.nn.Module()
            s_blk.attn = s_attn
            s_blk.proj_mlp = torch.nn.Linear(dim, mlp_dim, bias=True)
            s_blk.proj_out = torch.nn.Linear(dim + mlp_dim, dim, bias=True)
            self.single_transformer_blocks = torch.nn.ModuleList([s_blk])
            norm_out = type("AdaLayerNormContinuous", (torch.nn.Module,), {})()
            norm_out.linear = torch.nn.Linear(dim, 2 * dim, bias=True)
            self.norm_out = norm_out
            self.proj_out = torch.nn.Linear(dim, 64, bias=True)

        def forward(self, x_lat: torch.Tensor, t_sin: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
            h = self.x_embedder(x_lat)
            te = self.time_text_embed["timestep_embedder"]
            temb_f32 = te["linear_2"](F.silu(te["linear_1"](t_sin)))
            h = h + temb_f32.to(h.dtype).unsqueeze(1)
            attn = self.transformer_blocks[0].attn
            q, k, v = attn.project_qkv(h)
            aq, ak, av = attn.project_added_qkv(txt)
            h = h + attn.to_out[0](q + k + v) + attn.to_add_out(aq + ak + av).mean(dim=1, keepdim=True)
            sb = self.single_transformer_blocks[0]
            sq, sk, sv = sb.attn.project_qkv(h)
            h = h + sb.proj_out(torch.cat([sq + sk + sv, F.gelu(sb.proj_mlp(h))], dim=-1))
            s0, s1 = self.norm_out.linear(temb_f32).to(h.dtype).chunk(2, dim=-1)
            return self.proj_out(h * (1.0 + s0.unsqueeze(1)) + s1.unsqueeze(1))

    _td36 = tempfile.mkdtemp(prefix="ray_smoke36_")
    try:
        torch.manual_seed(3600)
        _src36 = _ComfySmoke36(384, 768).to(dtype=torch.bfloat16)
        _src36.img_in = _src36.img_in.float()
        _src36.time_in = _src36.time_in.float()
        _sh_dir36 = os.path.join(_td36, "comfy_sharded")
        export_convrot_safetensors(
            _src36,
            _sh_dir36,
            max_shard_size_bytes=350_000,
            default_groupsize=256,
            config={"dim": 384, "mlp_dim": 768},
        )
        del _src36

        with open_convrot_safetensors(_sh_dir36) as _rdr36:
            assert _rdr36.num_shards >= 3
            assert _rdr36.layer_specs["double_blocks.0.img_attn.qkv"].convrot_groupsize == 64
            _ = _rdr36.stream_tensor("double_blocks.0.img_attn.qkv.weight", device="cuda")
            tracemalloc.start()
            _ = _rdr36.stream_tensor("single_blocks.0.linear1.weight", device="cuda")
            _, _heap36 = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            _fqkv36 = _rdr36.stream_convrot_linear("double_blocks.0.img_attn.qkv", device="cuda")

        _dit36, _rep36 = load_convrot_dit(
            _sh_dir36,
            _DiffSmoke36,
            family="flux",
            direction="comfy_to_diffusers",
            device="cuda",
            install_attention=False,
            strict=True,
            return_report=True,
        )
        assert _rep36.zero_dequant_splits == 3 and _rep36.zero_dequant_swaps == 1
        _te1_36 = _dit36.time_text_embed["timestep_embedder"]["linear_1"]
        assert isinstance(_te1_36, RayFP32Linear) and _te1_36.weight.dtype == torch.float32

        _ht36 = torch.randn(2, 32, 384, device="cuda", dtype=torch.bfloat16)
        _qf36, _kf36, _vf36 = _fqkv36(_ht36).chunk(3, dim=-1)
        _qs36, _ks36, _vs36 = _dit36.transformer_blocks[0].attn.project_qkv(_ht36)
        _slice_diff36 = max(
            float((_qf36 - _qs36).abs().max().item()),
            float((_kf36 - _ks36).abs().max().item()),
            float((_vf36 - _vs36).abs().max().item()),
        )
        del _fqkv36, _qf36, _kf36, _vf36

        # Metadata-only (`.comfy_quant` omitted) + reverse `diffusers_to_comfy` round-trip
        _rt_dir36 = os.path.join(_td36, "diff_meta_only")
        export_convrot_safetensors(
            _dit36, _rt_dir36, include_comfy_quant_tensors=False, include_quantization_metadata=True
        )
        _crt36, _rep_rt36 = load_convrot_dit(
            _rt_dir36,
            lambda: _ComfySmoke36(384, 768),
            family="flux",
            direction="diffusers_to_comfy",
            device="cuda",
            install_attention=False,
            strict=True,
            return_report=True,
        )
        assert _rep_rt36.zero_dequant_concats == 3
        _qr36, _kr36, _vr36 = _crt36.double_blocks[0]["img_attn"]["qkv"](_ht36).chunk(3, dim=-1)
        _rt_diff36 = max(
            float((_qr36 - _qs36).abs().max().item()),
            float((_kr36 - _ks36).abs().max().item()),
            float((_vr36 - _vs36).abs().max().item()),
        )
        release_convrot_dit_vram(_crt36, release_engine_workspace=False)
        del _crt36, _qr36, _kr36, _vr36, _qs36, _ks36, _vs36, _ht36

        _xl36 = torch.randn(2, 32, 64, device="cuda", dtype=torch.bfloat16)
        _ts36 = torch.randn(2, 128, device="cuda", dtype=torch.float32)
        _tx36 = torch.randn(2, 12, 384, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            _ye36 = _dit36(_xl36, _ts36, _tx36)
            torch._dynamo.reset()
            _ex36 = torch._dynamo.explain(_dit36)(_xl36, _ts36, _tx36)
            assert _ex36.graph_count == 1 and _ex36.graph_break_count == 0
            _yc36 = torch.compile(_dit36, fullgraph=True)(_xl36, _ts36, _tx36)
            _ccos36 = _cos_sim(_yc36, _ye36)
            torch._dynamo.reset()

            _sxl36, _sts36, _stx36 = _xl36.clone(), _ts36.clone(), _tx36.clone()
            _pl36 = torch.cuda.graph_pool_handle()
            _sm36 = torch.cuda.Stream()
            _sm36.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(_sm36):
                for _ in range(2):
                    _ = _dit36(_sxl36, _sts36, _stx36)
            torch.cuda.current_stream().wait_stream(_sm36)
            _cg36 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(_cg36, pool=_pl36, stream=_sm36):
                _cgy36 = _dit36(_sxl36, _sts36, _stx36)
            _sxl36.mul_(0.9)
            _sts36.mul_(1.1)
            _cg36.replay()
            torch.cuda.synchronize()
            _cg_diff36 = float((_cgy36.clone().float() - _dit36(_sxl36, _sts36, _stx36).float()).abs().max().item())
            del _cg36, _cgy36, _sxl36, _sts36, _stx36, _xl36, _ts36, _tx36, _ye36, _yc36, _ex36

        release_convrot_dit_vram(_dit36, release_engine_workspace=False)
        del _dit36
        import gc as _gc36

        _gc36.collect()
        torch.cuda.synchronize()
        _vram_pre36 = torch.cuda.memory_allocated()
        _m_chk36 = load_convrot_dit(_sh_dir36, _DiffSmoke36, family="flux", install_attention=False)
        release_convrot_dit_vram(_m_chk36, release_engine_workspace=False)
        del _m_chk36
        _gc36.collect()
        torch.cuda.synchronize()
        _vram_leak36 = max(0, torch.cuda.memory_allocated() - _vram_pre36)

        # Deterministic unlink across all shard files (`0` `WinError 32`)
        for _d36 in (_sh_dir36, _rt_dir36):
            for _fn36 in os.listdir(_d36):
                os.remove(os.path.join(_d36, _fn36))
    finally:
        shutil.rmtree(_td36, ignore_errors=True)

    print(
        f"[36/52] Sharded .comfy_quant Stream Loader: "
        f"HeapPeak={_heap36}B | SliceDiff={_slice_diff36:.1e} | RTDiff={_rt_diff36:.1e} | "
        f"CompCos={_ccos36:.6f} | CUDAGraphDiff={_cg_diff36:.1e} | Leak={_vram_leak36}B"
    )
    assert (
        _heap36 < 65536
        and _slice_diff36 == 0.0
        and _rt_diff36 == 0.0
        and _ccos36 > 0.9999
        and _cg_diff36 == 0.0
        and _vram_leak36 == 0
    )

    # 37. Shared Sub-Block `ConvRot` (`project_qkv` & SwiGLU `FFN`) + Stage-C Epilogue Fusion Gate
    from unittest.mock import patch as _patch37
    from ray_attn import (
        bind_all_convrot_hooks,
        forward_to_out_stage_c_convrot,
        quantize_stage_c_convrot,
        unbind_all_convrot_hooks,
    )

    class _SwiGLUSmoke37(torch.nn.Module):
        def __init__(self, d: int = 512, ff: int = 1536) -> None:
            super().__init__()
            self.w1 = RayConvRotLinear.from_float(torch.randn(ff, d, device="cuda", dtype=torch.bfloat16) * 0.03)
            self.w3 = RayConvRotLinear.from_float(torch.randn(ff, d, device="cuda", dtype=torch.bfloat16) * 0.03)
            self.w2 = RayConvRotLinear.from_float(torch.randn(d, ff, device="cuda", dtype=torch.bfloat16) * 0.03)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class _SubBlkSmoke37(torch.nn.Module):
        def __init__(self, d: int = 512, ff: int = 1536) -> None:
            super().__init__()
            attn = torch.nn.Module()
            attn.wq = RayConvRotLinear.from_float(torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.03)
            attn.wk = RayConvRotLinear.from_float(torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.03)
            attn.wv = RayConvRotLinear.from_float(torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.03)
            attn.gate = RayConvRotLinear.from_float(torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.03)
            attn.to_out = torch.nn.ModuleList(
                [RayConvRotLinear.from_float(torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.03)]
            )
            self.attn = attn
            self.ffn = _SwiGLUSmoke37(d, ff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            q, k, v, g = self.attn.project_qkv_gate(x)
            out_fp8, out_sc = ray_attention(
                q.view(b, s, 4, 128),
                k.view(b, s, 4, 128),
                v.view(b, s, 4, 128),
                grid_hw=(16, 16),
                gate_logits=g,
                dense_mode=True,
                return_fp8=True,
            )
            h = x + forward_to_out_stage_c_convrot(self.attn.to_out, out_fp8, out_sc)
            return h + self.ffn(h)

    torch.manual_seed(3700)
    _blk37 = _SubBlkSmoke37(512, 1536).eval()
    _x37 = torch.randn(1, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.4
    with torch.no_grad():
        _ffn_ref37 = _blk37.ffn(_x37)
        _g4_ref37 = (_blk37.attn.wq(_x37), _blk37.attn.wk(_x37), _blk37.attn.wv(_x37), _blk37.attn.gate(_x37))

    _hc37 = bind_all_convrot_hooks(_blk37)
    assert _hc37 == {"qkv": 1, "ffn": 1}

    _orig_qop37 = custom_ops.convrot_quant_act_int8
    _qcnt37 = {"n": 0}

    def _cnt_fn37(*a, **kw):
        _qcnt37["n"] += 1
        return _orig_qop37(*a, **kw)

    with _patch37.object(custom_ops, "convrot_quant_act_int8", side_effect=_cnt_fn37), torch.no_grad():
        _qcnt37["n"] = 0
        _g4_sh37 = _blk37.attn.project_qkv_gate(_x37)
        assert _qcnt37["n"] == 1
        _qcnt37["n"] = 0
        _ffn_sh37 = _blk37.ffn(_x37)
        assert _qcnt37["n"] == 2  # 1 shared `(w1, w3)` + 1 `w2` (vs 3 unshared!)
        _qcnt37["n"] = 0
        _ = project_shared_gguf(_x37, (_blk37.ffn.w1, _blk37.ffn.w3))
        assert _qcnt37["n"] == 1

    _sh_diff37 = max(
        max(float((a - b).abs().max().item()) for a, b in zip(_g4_sh37, _g4_ref37)),
        float((_ffn_sh37 - _ffn_ref37).abs().max().item()),
    )

    # Verify Stage-C `FP8 -> ConvRot-INT8` bit-exactness (`MaxQDiff == 0`) under 50x head skew + `compile` + `CUDAGraph`
    _raw_sc37 = torch.randn(1, 64, 8, 128, device="cuda", dtype=torch.float32) * torch.linspace(
        0.5, 25.0, 8, device="cuda"
    ).view(1, 1, 8, 1)
    _sc_s37 = _raw_sc37.abs().amax(dim=-1).clamp_min(1e-12) / 448.0
    _fp8_37 = (_raw_sc37 / _sc_s37.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    _q_sc37, _s_sc37 = quantize_stage_c_convrot(_fp8_37, _sc_s37, convrot=True, convrot_groupsize=256)
    _q_rf37, _s_rf37 = quantize_convrot_activation(
        (_fp8_37.float() * _sc_s37.unsqueeze(-1)).reshape(1, 64, 1024), convrot=True, convrot_groupsize=256
    )
    _sc_qdiff37 = int((_q_sc37.int() - _q_rf37.int()).abs().max().item())

    with torch.no_grad():
        _ye37 = _blk37(_x37)
        torch._dynamo.reset()
        _ex37 = torch._dynamo.explain(_blk37)(_x37)
        assert _ex37.graph_count == 1 and _ex37.graph_break_count == 0
        _yc37 = torch.compile(_blk37, fullgraph=True)(_x37)
        _ccos37 = _cos_sim(_yc37, _ye37)
        torch._dynamo.reset()

        _sx37 = _x37.clone()
        _pl37 = torch.cuda.graph_pool_handle()
        _sm37 = torch.cuda.Stream()
        _sm37.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(_sm37):
            for _ in range(2):
                _ = _blk37(_sx37)
        torch.cuda.current_stream().wait_stream(_sm37)
        _cg37 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(_cg37, pool=_pl37, stream=_sm37):
            _cgy37 = _blk37(_sx37)
        _sx37.mul_(0.85)
        _cg37.replay()
        torch.cuda.synchronize()
        _cg_diff37 = float((_cgy37.clone().float() - _blk37(_sx37).float()).abs().max().item())
        del _cg37, _cgy37, _sx37

    unbind_all_convrot_hooks(_blk37)
    with torch.no_grad():
        _unb_diff37 = float((_blk37.ffn(_x37) - _ffn_ref37).abs().max().item())
    release_convrot_dit_vram(_blk37, release_engine_workspace=False)
    del _blk37, _x37, _ye37, _yc37, _ffn_ref37, _ffn_sh37, _g4_ref37, _g4_sh37, _raw_sc37, _sc_s37, _fp8_37, _q_sc37, _s_sc37, _q_rf37, _s_rf37

    print(
        f"[37/52] Shared QKV/FFN + Stage-C ConvRot   : "
        f"ShareDiff={_sh_diff37:.1e} | StageCQDiff={_sc_qdiff37} | CompCos={_ccos37:.6f} | "
        f"CUDAGraphDiff={_cg_diff37:.1e} | UnbindDiff={_unb_diff37:.1e}"
    )
    assert (
        _sh_diff37 == 0.0
        and _sc_qdiff37 <= 1
        and _ccos37 > 0.9999
        and _cg_diff37 == 0.0
        and _unb_diff37 == 0.0
    )

    # 38. Zero-Merge BF16 LoRA Side-Branch (`attach_convrot_lora`) & Async `ConvRotBlockPrefetcher` Gate
    import gc as _gc38
    from ray_attn import (
        ConvRotBlockPrefetcher,
        RayConvRotLinear,
        RayFP32Linear,
        attach_convrot_lora,
        bind_all_convrot_hooks,
        detach_convrot_lora,
        forward_to_out_stage_c_convrot,
        release_convrot_dit_vram,
        set_convrot_lora_strength,
        set_convrot_lora_timestep,
    )

    class _SwiGLU38(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.w1 = RayConvRotLinear.from_float(torch.randn(2 * dim, dim, device="cuda", dtype=torch.bfloat16) * 0.04)
            self.w3 = RayConvRotLinear.from_float(torch.randn(2 * dim, dim, device="cuda", dtype=torch.bfloat16) * 0.04)
            self.w2 = RayConvRotLinear.from_float(torch.randn(dim, 2 * dim, device="cuda", dtype=torch.bfloat16) * 0.04)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(z)) * self.w3(z))

    class _Blk38(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.to_q = RayConvRotLinear.from_float(torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.04)
            self.attn.to_k = RayConvRotLinear.from_float(torch.randn(dim // 4, dim, device="cuda", dtype=torch.bfloat16) * 0.04)
            self.attn.to_v = RayConvRotLinear.from_float(torch.randn(dim // 4, dim, device="cuda", dtype=torch.bfloat16) * 0.04)
            self.attn.to_out = torch.nn.ModuleList(
                [RayConvRotLinear.from_float(torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.04)]
            )
            self.adaln_proj = torch.nn.Module()
            self.adaln_proj.linear = RayConvRotLinear.from_float(
                torch.randn(2 * dim, 128, device="cuda", dtype=torch.bfloat16) * 0.04,
                convrot=True,
                convrot_groupsize=64,
            )
            self.ffn = _SwiGLU38(dim)

        def forward(self, z: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
            mod = self.adaln_proj.linear(temb).chunk(2, dim=-1)[0].unsqueeze(1)
            q, k, v = self.attn.project_qkv(z + mod * 0.05)
            qh = q.view(z.size(0), z.size(1), 8, z.size(2) // 8)
            kh = k.view(z.size(0), z.size(1), 2, z.size(2) // 8)
            vh = v.view(z.size(0), z.size(1), 2, z.size(2) // 8)
            ofp8, osc = ray_attention(qh, kh, vh, grid_hw=(16, 16), dense_mode=True, return_fp8=True)
            h = z + forward_to_out_stage_c_convrot(self.attn.to_out, ofp8, osc)
            return h + self.ffn(h)

    class _DiT38(torch.nn.Module):
        def __init__(self, n_blk: int = 4, dim: int = 512) -> None:
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([_Blk38(dim) for _ in range(n_blk)])
            self.proj_out = RayFP32Linear(
                dim,
                64,
                torch.randn(64, dim, device="cuda", dtype=torch.float32) * 0.04,
                torch.randn(64, device="cuda", dtype=torch.float32) * 0.01,
            )
            bind_all_convrot_hooks(self)

        def forward(self, z: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
            for b in self.transformer_blocks:
                z = b(z, temb)
            return self.proj_out(z)

    torch.manual_seed(3800)
    _dit38 = _DiT38(4, 512).eval()
    _x38 = torch.randn(1, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.4
    _t38 = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    _ = F.linear(_x38.reshape(-1, 512), torch.ones((16, 512), device="cuda", dtype=torch.bfloat16))
    with torch.no_grad():
        _y_base38 = _dit38(_x38, _t38).clone()

    _gc38.collect()
    torch.cuda.synchronize()
    _vram_pre38 = torch.cuda.memory_allocated()

    _lora_sd38 = {
        "diffusion_model.blocks.0.attn.qkv_proj.lora_down.weight": torch.randn(16, 512) * 0.05,
        "diffusion_model.blocks.0.attn.qkv_proj.lora_up.weight": torch.randn(512 + 128 + 128, 16) * 0.05,
        "diffusion_model.blocks.2.attn.out_proj.lora_down.weight": torch.randn(16, 512) * 0.05,
        "diffusion_model.blocks.2.attn.out_proj.lora_up.weight": torch.randn(512, 16) * 0.05,
        "blocks.3.ffn.gate_up.lora_down.weight": torch.randn(16, 512) * 0.05,
        "blocks.3.ffn.gate_up.lora_up.weight": torch.randn(2048, 16) * 0.05,
        "blocks.0.adaln_proj.linear.diff": torch.randn(1024, 8) * 0.08,
        "proj_out.lora_A.weight": torch.randn(8, 512) * 0.04,
        "proj_out.lora_B.weight": torch.randn(64, 8) * 0.04,
    }
    _ttbl38 = torch.randn(1025, 8, dtype=torch.float32) * 0.2
    _act38 = attach_convrot_lora(_dit38, _lora_sd38, adaln_t_table=_ttbl38, strength=0.85)
    assert not _act38.unmatched_keys, f"Unmatched keys in Gate 38: {_act38.unmatched_keys}"
    set_convrot_lora_timestep(_dit38, torch.tensor([0.6], device="cuda"))
    set_convrot_lora_strength(_dit38, 0.9)

    with torch.no_grad():
        _y_lora_res38 = _dit38(_x38, _t38).clone()
        _q38, _k38, _v38 = _dit38.transformer_blocks[0].attn.project_qkv(_x38)
        _qkv_sh_diff38 = max(
            float((_q38 - _dit38.transformer_blocks[0].attn.to_q(_x38)).abs().max().item()),
            float((_k38 - _dit38.transformer_blocks[0].attn.to_k(_x38)).abs().max().item()),
            float((_v38 - _dit38.transformer_blocks[0].attn.to_v(_x38)).abs().max().item()),
        )

    # Offload 3 of 4 blocks to pinned-CPU slabs via `ConvRotBlockPrefetcher` and verify `MaxDiff == 0.0`!
    with ConvRotBlockPrefetcher(_dit38, num_resident_blocks=1, empty_cache_on_init=False) as _pref38:
        assert _pref38.num_resident_blocks == 1 and _pref38.num_offloaded_blocks == 3
        with torch.no_grad():
            _y_pref38_a = _dit38(_x38, _t38)
            _y_pref38_b = _dit38(_x38, _t38)
        _pref_diff38 = max(
            float((_y_pref38_a - _y_lora_res38).abs().max().item()),
            float((_y_pref38_b - _y_lora_res38).abs().max().item()),
        )
        del _y_pref38_a, _y_pref38_b
    # Restore qweights to GPU so we can measure pure LoRA detach VRAM residue (`0 B`!)
    for _m38 in _dit38.modules():
        if isinstance(_m38, RayConvRotLinear) and not _m38.qweight.is_cuda:
            _m38.qweight = _m38.qweight.to(device="cuda").contiguous()
            _m38._offloaded_exec_device = None

    torch._dynamo.reset()
    with torch.no_grad():
        _ex38 = torch._dynamo.explain(_dit38.transformer_blocks[0].attn.project_qkv)(_x38)
        assert _ex38.graph_count == 1 and _ex38.graph_break_count == 0
    torch._dynamo.reset()

    detach_convrot_lora(_dit38)
    del _act38, _pref38, _y_lora_res38, _q38, _k38, _v38, _ex38
    _gc38.collect()
    torch.cuda.synchronize()
    _lora_res_bytes38 = max(0, torch.cuda.memory_allocated() - _vram_pre38)
    with torch.no_grad():
        _rest_diff38 = float((_dit38(_x38, _t38) - _y_base38).abs().max().item())

    release_convrot_dit_vram(_dit38, release_engine_workspace=False)
    del _dit38, _x38, _t38, _y_base38
    _gc38.collect()

    print(
        f"[38/52] ConvRot Zero-Merge LoRA + Prefetch : "
        f"QKVLoRADiff={_qkv_sh_diff38:.1e} | PrefetchDiff={_pref_diff38:.1e} | "
        f"Residue={_lora_res_bytes38}B | RestoreDiff={_rest_diff38:.1e}"
    )
    assert (
        _qkv_sh_diff38 == 0.0
        and _pref_diff38 == 0.0
        and _lora_res_bytes38 == 0
        and _rest_diff38 == 0.0
    )

    # 39. Adapter Duck-Typing Hardening (`0` `.weight.dtype` AST Probes, `.scale` Norms,
    #     `RayFP32Linear` Boundary Casts) & Universal `project_qkv` / `project_qkv_gate` Wiring Gate
    import ast as _ast39
    from unittest.mock import patch as _patch39
    import ray_attn.custom_ops as _cops39
    from ray_attn import (
        install_dit_attention,
        resolve_linear_compute_dtype,
        unbind_all_convrot_hooks,
        uninstall_dit_attention,
    )

    _integ_dir39 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ray_attn", "integrations")
    _wd_hits39 = []
    for _fn39 in sorted(os.listdir(_integ_dir39)):
        if not _fn39.endswith(".py"):
            continue
        _fp39 = os.path.join(_integ_dir39, _fn39)
        with open(_fp39, "r", encoding="utf-8") as _fh39:
            _tr39 = _ast39.parse(_fh39.read(), filename=_fp39)
        for _nd39 in _ast39.walk(_tr39):
            if (
                isinstance(_nd39, _ast39.Attribute)
                and _nd39.attr == "dtype"
                and isinstance(_nd39.value, _ast39.Attribute)
                and _nd39.value.attr == "weight"
            ):
                _wd_hits39.append(f"{_fn39}:{_nd39.lineno}")
    assert not _wd_hits39, f"Forbidden .weight.dtype in ray_attn/integrations: {_wd_hits39}"

    class _ScaleNorm39(torch.nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.eps = 1e-6
            self.scale = torch.nn.Parameter(torch.ones(d, device="cuda", dtype=torch.bfloat16), requires_grad=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return F.rms_norm(z.float(), (z.shape[-1],), self.scale.float(), self.eps).to(z.dtype)

    _seq_cr39 = torch.nn.Sequential(
        torch.nn.SiLU(),
        RayConvRotLinear.from_float(torch.randn(64, 256, device="cuda", dtype=torch.bfloat16), convrot_groupsize=256),
    )
    assert resolve_linear_compute_dtype(_seq_cr39, torch.float32) == torch.bfloat16
    assert resolve_linear_compute_dtype(_ScaleNorm39(64), torch.float32) == torch.bfloat16
    assert resolve_linear_compute_dtype(lambda z: z, torch.bfloat16) == torch.bfloat16

    class _SmokeLTX39(torch.nn.Module):
        def __init__(self, dim: int = 256, heads: int = 2) -> None:
            super().__init__()
            self._ray_convrot_family = "ltxv"
            self.proj_in = RayFP32Linear(
                64,
                dim,
                torch.randn(dim, 64, device="cuda", dtype=torch.float32) * 0.05,
                torch.randn(dim, device="cuda", dtype=torch.float32) * 0.01,
            )
            b0 = torch.nn.Module()
            a0 = torch.nn.Module()
            a0.heads = heads
            a0.dim_head = 128
            a0.to_q = RayConvRotLinear.from_float(torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.04, convrot_groupsize=256)
            a0.to_k = RayConvRotLinear.from_float(torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.04, convrot_groupsize=256)
            a0.to_v = RayConvRotLinear.from_float(torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.04, convrot_groupsize=256)
            a0.to_gate_logits = RayConvRotLinear.from_float(torch.randn(heads, dim, device="cuda", dtype=torch.bfloat16) * 0.04, convrot_groupsize=256)
            a0.q_norm = _ScaleNorm39(dim)
            a0.k_norm = _ScaleNorm39(dim)
            a0.to_out = torch.nn.Sequential(
                RayConvRotLinear.from_float(torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.04, convrot_groupsize=256),
                torch.nn.Identity(),
            )

            def _orig_a39(x_in: torch.Tensor, context=None, mask=None, pe=None, k_pe=None, transformer_options={}) -> torch.Tensor:
                del context, mask, pe, k_pe, transformer_options
                bs, sq, _ = x_in.shape
                qv = a0.q_norm(a0.to_q(x_in)).view(bs, sq, heads, 128).transpose(1, 2)
                kv = a0.k_norm(a0.to_k(x_in)).view(bs, sq, heads, 128).transpose(1, 2)
                vv = a0.to_v(x_in).view(bs, sq, heads, 128).transpose(1, 2)
                gv = (2.0 * torch.sigmoid(a0.to_gate_logits(x_in))).unsqueeze(-1)
                ov = F.scaled_dot_product_attention(qv, kv, vv).transpose(1, 2) * gv
                return a0.to_out(ov.reshape(bs, sq, dim))

            a0.forward = _orig_a39
            b0.attn1 = a0
            self.transformer_blocks = torch.nn.ModuleList([b0])

        def forward(self, lat: torch.Tensor) -> torch.Tensor:
            h = self.proj_in(lat)
            return h + self.transformer_blocks[0].attn1(h, transformer_options={"grid_size": (2, 8, 8)}) * 0.1

    torch.manual_seed(3900)
    _m39 = _SmokeLTX39().eval()
    _x39 = torch.randn(1, 128, 64, device="cuda", dtype=torch.bfloat16) * 0.4

    def _cnt_q39(fn39):
        _orig_q39 = _cops39.convrot_quant_act_int8
        _c39 = {"n": 0}

        def _spy39(*a, **kw):
            _c39["n"] += 1
            return _orig_q39(*a, **kw)

        with _patch39.object(_cops39, "convrot_quant_act_int8", side_effect=_spy39), torch.no_grad():
            _o39 = fn39()
        return _o39, _c39["n"]

    _y_ref39, _n_un39 = _cnt_q39(lambda: _m39(_x39))
    bind_all_convrot_hooks(_m39)
    install_dit_attention(_m39, preset="Dense")  # Auto-resolves `_ray_convrot_family == "ltxv"`
    _y_ray39, _n_sh39 = _cnt_q39(lambda: _m39(_x39))
    _cos39 = _cos_sim(_y_ray39, _y_ref39)

    torch._dynamo.reset()
    with torch.no_grad():
        _ex39 = torch._dynamo.explain(_m39)(_x39)
        assert _ex39.graph_count == 1 and _ex39.graph_break_count == 0
    torch._dynamo.reset()

    uninstall_dit_attention(_m39)
    unbind_all_convrot_hooks(_m39)
    with torch.no_grad():
        _udiff39 = float((_m39(_x39) - _y_ref39).abs().max().item())
    del _m39, _x39, _y_ref39, _y_ray39, _seq_cr39

    print(
        f"[39/52] Universal ConvRot Adapter Wiring   : "
        f"QuantCalls={_n_un39}->{_n_sh39} | CosSim={_cos39:.6f} | Compile=1G/0B | UninstallDiff={_udiff39:.1e}"
    )
    assert _n_un39 == 5 and _n_sh39 == 2 and _cos39 > 0.999 and _udiff39 == 0.0

    # 40. End-to-End `INT8 ConvRot` `export_convrot_safetensors -> load_convrot_dit` (`AVTransformer3DModel`
    #     Nested Config, Alias-Safe `Conv3d` `meta` Mount, `TensorWiseINT8Layout` Parity, `1G/0B` `torch.compile`,
    #     Private-Pool `CUDAGraph` Replay, Commutative Teardown, & `0 B` VRAM Leak) Gate
    import gc as _gc40
    from ray_attn import (
        CONVROT_DIT_FAMILIES,
        build_regular_hadamard,
        export_convrot_safetensors,
        load_convrot_dit,
    )

    assert len(CONVROT_DIT_FAMILIES) == 12 and "ltxv" in CONVROT_DIT_FAMILIES and "minimax_h3" in CONVROT_DIT_FAMILIES

    class _SmokeSwiGLU40(torch.nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.w1 = torch.nn.Linear(d, d, bias=False)
            self.w3 = torch.nn.Linear(d, d, bias=False)
            self.w2 = torch.nn.Linear(d, d, bias=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(z)) * self.w3(z))

    class _SmokeAVDiT40(torch.nn.Module):
        def __init__(self, dim: int = 256, heads: int = 2) -> None:
            super().__init__()
            self.dim = dim
            self.heads = heads
            self.patch_embedding = torch.nn.Conv3d(16, dim, kernel_size=1, bias=True)
            self.x_embedder = self.patch_embedding  # Submodule alias under `meta` instantiation
            self.time_in = torch.nn.Linear(dim, dim, bias=True)
            b0 = torch.nn.Module()
            a0 = torch.nn.Module()
            a0.heads = heads
            a0.dim_head = dim // heads
            a0.to_q = torch.nn.Linear(dim, dim, bias=False)
            a0.to_k = torch.nn.Linear(dim, dim, bias=False)
            a0.to_v = torch.nn.Linear(dim, dim, bias=False)
            a0.to_gate_logits = torch.nn.Linear(dim, heads, bias=False)
            a0.q_norm = torch.nn.RMSNorm(dim, eps=1e-6)
            a0.k_norm = torch.nn.RMSNorm(dim, eps=1e-6)
            a0.to_out = torch.nn.Sequential(torch.nn.Linear(dim, dim, bias=False), torch.nn.Identity())

            def _orig_a40(x_in: torch.Tensor, context=None, mask=None, pe=None, k_pe=None, transformer_options={}) -> torch.Tensor:
                del context, mask, pe, k_pe, transformer_options
                bs, sq, _ = x_in.shape
                dh = dim // heads
                qv = F.rms_norm(a0.to_q(x_in).float(), (dim,), a0.q_norm.weight.float(), 1e-6).to(x_in.dtype).view(bs, sq, heads, dh).transpose(1, 2)
                kv = F.rms_norm(a0.k_norm.weight.to(x_in.dtype) * a0.to_k(x_in), (dim,), None, 1e-6).view(bs, sq, heads, dh).transpose(1, 2)
                # Match exact full-row RMSNorm contract used by `install_ltx_attention`:
                kv = F.rms_norm(a0.to_k(x_in).float(), (dim,), a0.k_norm.weight.float(), 1e-6).to(x_in.dtype).view(bs, sq, heads, dh).transpose(1, 2)
                vv = a0.to_v(x_in).view(bs, sq, heads, dh).transpose(1, 2)
                gv = (2.0 * torch.sigmoid(a0.to_gate_logits(x_in))).unsqueeze(-1)
                ov = F.scaled_dot_product_attention(qv, kv, vv).transpose(1, 2) * gv
                return a0.to_out(ov.reshape(bs, sq, dim))

            a0.forward = _orig_a40
            b0.attn1 = a0
            b0.norm2 = torch.nn.RMSNorm(dim, eps=1e-6)
            b0.ff = _SmokeSwiGLU40(dim)
            self.transformer_blocks = torch.nn.ModuleList([b0])

        def forward(self, lat3d: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
            h = self.x_embedder(lat3d).flatten(2).transpose(1, 2).contiguous()
            half_d = self.dim // 2
            freqs = torch.exp(-math.log(10000.0) * torch.arange(half_d, device=lat3d.device, dtype=torch.float32) / half_d)
            args = (1000.0 * t_in.float()).reshape(-1, 1) * freqs.unsqueeze(0)
            temb = self.time_in(torch.cat((args.cos(), args.sin()), dim=-1)).to(h.dtype).unsqueeze(1)
            h = h + temb * 0.05
            b0 = self.transformer_blocks[0]
            h = h + b0.attn1(h, transformer_options={"grid_size": (2, 8, 8)}) * 0.1
            y_n = F.rms_norm(h.float(), (self.dim,), b0.norm2.weight.float(), 1e-6).to(h.dtype)
            return h + b0.ff(y_n) * 0.1

    torch.manual_seed(4000)
    _src40 = _SmokeAVDiT40(256, 2).to(device="cuda", dtype=torch.bfloat16).eval()
    for _pn40, _pp40 in _src40.named_parameters():
        with torch.no_grad():
            if "norm" in _pn40:
                _pp40.fill_(1.0)
            elif _pp40.ndim >= 2:
                _pp40.normal_(0.0, 0.04)
            else:
                _pp40.zero_()
    _src40.time_in = _src40.time_in.to(dtype=torch.float32)

    with tempfile.TemporaryDirectory() as _td40:
        _sf40 = os.path.join(_td40, "ltx25_step6.safetensors")
        export_convrot_safetensors(
            _src40,
            _sf40,
            default_groupsize=256,
            convrot=True,
            config={"transformer": {"_class_name": "AVTransformer3DModel", "dim": 256, "heads": 2}},
        )
        del _src40

        # Auto-detect `family="ltxv"` from nested `config["transformer"]["_class_name"] == "AVTransformer3DModel"`
        _dit40, _rep40 = load_convrot_dit(
            _sf40, _SmokeAVDiT40, family=None, preset="Dense", strict=True, return_report=True
        )
        assert _rep40.family == "ltxv" and _rep40.mounted_linears >= 7 and not _rep40.missing_keys
        assert _dit40.x_embedder is _dit40.patch_embedding
        assert _dit40.patch_embedding.weight.dtype == torch.bfloat16
        assert isinstance(_dit40.time_in, RayFP32Linear)

        _lat40 = torch.randn(1, 16, 2, 8, 8, device="cuda", dtype=torch.bfloat16) * 0.4
        _ts40 = torch.tensor([0.44921875], device="cuda", dtype=torch.bfloat16)  # Exact BF16 sinusoidal boundary test
        _r256_40 = build_regular_hadamard(256, device="cuda", dtype=torch.float32)

        with torch.no_grad():
            # Per-layer `TensorWiseINT8Layout` reference parity (`CosSim > 0.9995`)
            _q_mod40 = _dit40.transformer_blocks[0].attn1.to_q
            _xp40 = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            _xr40 = _xp40.float() @ _r256_40
            _xs40 = (_xr40.abs().amax() / 127.0).clamp_min(1e-12)
            _xq40 = torch.clamp(torch.round(_xr40 / _xs40), -127.0, 127.0)
            _tw_ref40 = (_xq40 @ _q_mod40.qweight.float().t()) * (_xs40 * _q_mod40.weight_scale.float().reshape(1, -1))
            _tw_cos40 = _cos_sim(_q_mod40(_xp40), _tw_ref40)

            _y_eag40 = _dit40(_lat40, _ts40).clone()

            # Commutative `uninstall_dit_attention` <-> `unbind_all_convrot_hooks` (`MaxDiff == 0.0` in both orders)
            uninstall_dit_attention(_dit40)
            unbind_all_convrot_hooks(_dit40)
            _y_un_a40 = _dit40(_lat40, _ts40).clone()
            bind_all_convrot_hooks(_dit40)
            install_dit_attention(_dit40, preset="Dense")
            unbind_all_convrot_hooks(_dit40)
            uninstall_dit_attention(_dit40)
            _y_un_b40 = _dit40(_lat40, _ts40).clone()
            _comm_diff40 = float((_y_un_a40.float() - _y_un_b40.float()).abs().max().item())

            bind_all_convrot_hooks(_dit40)
            install_dit_attention(_dit40, preset="Dense")

            # `torch.compile(..., fullgraph=True)` (`1G/0B` & `CompileCos > 0.9998` even with `bfloat16` `t_in`!)
            def _step40(l_in: torch.Tensor) -> torch.Tensor:
                return _dit40(l_in, _ts40)

            torch._dynamo.reset()
            _ex40 = torch._dynamo.explain(_step40)(_lat40)
            assert _ex40.graph_count == 1 and _ex40.graph_break_count == 0
            _cmp_fn40 = torch.compile(_step40, fullgraph=True)
            _ = _cmp_fn40(_lat40)
            _comp_cos40 = _cos_sim(_cmp_fn40(_lat40), _y_eag40)

            # Private-pool `CUDAGraph` capture & mutated-input replay (`MaxDiff == 0.0`)
            _stat_l40 = _lat40.clone()
            _pool40 = torch.cuda.graph_pool_handle()
            _st40 = torch.cuda.Stream()
            _st40.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(_st40):
                for _ in range(2):
                    _ = _dit40(_stat_l40, _ts40)
            torch.cuda.current_stream().wait_stream(_st40)
            _cg40 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(_cg40, pool=_pool40, stream=_st40):
                _cgo40 = _dit40(_stat_l40, _ts40)
            _stat_l40.mul_(0.85)
            _cg40.replay()
            torch.cuda.synchronize()
            _cg_diff40 = float((_cgo40.float() - _dit40(_stat_l40, _ts40).float()).abs().max().item())

        del _cmp_fn40, _ex40, _cg40, _cgo40, _stat_l40, _y_eag40, _y_un_a40, _y_un_b40, _xp40, _xr40, _xq40, _tw_ref40
        torch._dynamo.reset()
        release_convrot_dit_vram(_dit40, release_engine_workspace=False)
        del _dit40, _rep40
        _gc40.collect()
        torch.cuda.synchronize()

        # Dedicated clean `load_convrot_dit -> eager -> release_convrot_dit_vram` `0 B` VRAM leak gate
        _vram_pre40 = torch.cuda.memory_allocated()
        _dit_lk40 = load_convrot_dit(_sf40, _SmokeAVDiT40, family=None, preset="Dense", strict=True)
        with torch.no_grad():
            _ = _dit_lk40(_lat40, _ts40)
        release_convrot_dit_vram(_dit_lk40, release_engine_workspace=False)
        del _dit_lk40
        _gc40.collect()
        torch.cuda.synchronize()
        _leak40 = max(0, torch.cuda.memory_allocated() - _vram_pre40)
        del _lat40, _ts40, _r256_40
        os.remove(_sf40)

    print(
        f"[40/52] Full ConvRot DiT Stack & Graph Gate: "
        f"TWCos={_tw_cos40:.6f} | CompCos={_comp_cos40:.6f} (1G/0B) | CGDiff={_cg_diff40:.1e} | "
        f"CommDiff={_comm_diff40:.1e} | Leak={_leak40}B"
    )
    assert (
        _tw_cos40 > 0.9995
        and _comp_cos40 > 0.9998
        and _cg_diff40 == 0.0
        and _comm_diff40 == 0.0
        and _leak40 == 0
    )

    # 41. Multi-Dialect `fp8_e4m3fn` / `fp8_e4m3fn_scaled` (`unscaled`, `comfy_scaled`, `comfy_kitchen`,
    #     `128x128` `blockwise`) Streaming Loader, `quantize_fp8_scaled` On-GPU Exporter, & `load_fp8_dit` Gate
    import gc as _gc41
    from ray_attn import (
        FP8_CHECKPOINT_DIALECTS,
        RayFP8Linear,
        detect_fp8_checkpoint_dialect,
        export_fp8_safetensors,
        load_fp8_dit,
        open_fp8_safetensors,
        quantize_fp8_scaled,
        release_fp8_dit_vram,
    )

    assert len(FP8_CHECKPOINT_DIALECTS) == 4
    torch.manual_seed(4100)
    _w41 = torch.randn(256, 256, device="cuda", dtype=torch.float32) * 0.25
    _w41[0] *= 40000.0  # Inter-row dynamic-range spread + exact zero row 5
    _w41[5].zero_()
    _x41 = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16) * 0.4

    _b_cw41 = quantize_fp8_scaled(_w41)
    assert _b_cw41.weight.dtype == torch.float8_e4m3fn and tuple(_b_cw41.weight_scale.shape) == (256, 1)  # type: ignore[union-attr]
    assert float(_b_cw41.weight_scale[5].item()) == 1.0  # type: ignore[union-attr]

    with tempfile.TemporaryDirectory() as _td41:
        # Verify auto-detection & streaming across all 4 wild FP8 dialects (`1 byte/param` GPU buffers!)
        _dialects_ok41 = 0
        for _d41, _g41 in (
            ("unscaled", "unscaled"),
            ("comfy_scaled", "channelwise"),
            ("comfy_kitchen", "tensorwise"),
            ("blockwise", "blockwise"),
        ):
            _p41 = os.path.join(_td41, f"d_{_d41}.safetensors")
            export_fp8_safetensors({"lin.weight": _w41}, _p41, dialect=_d41, granularity=_g41, block_size=(128, 128))
            assert detect_fp8_checkpoint_dialect(_p41) == _d41
            with open_fp8_safetensors(_p41) as _r41:
                _l41 = _r41.stream_fp8_linear("lin", device="cuda")
                assert isinstance(_l41, RayFP8Linear) and not hasattr(_l41, "weight")
                assert _l41.dialect == _d41 and _l41.scale_granularity == _g41
                assert torch.isfinite(_l41(_x41)).all()
                del _l41
            os.remove(_p41)
            _dialects_ok41 += 1

        # End-to-end `quantize_fp8_scaled` -> sharded `.index.json` -> `load_fp8_dit` (`keep_fp32`, `1G/0B`, `CUDAGraph`, `0 B` leak)
        _src41 = _SmokeAVDiT40(256, 2).to(device="cuda", dtype=torch.bfloat16).eval()
        for _pn41, _pp41 in _src41.named_parameters():
            with torch.no_grad():
                if "norm" in _pn41:
                    _pp41.fill_(1.0)
                elif _pp41.ndim >= 2:
                    _pp41.normal_(0.0, 0.04)
                else:
                    _pp41.zero_()
        _src41.time_in = _src41.time_in.to(dtype=torch.float32)

        _lat41 = torch.randn(1, 16, 2, 8, 8, device="cuda", dtype=torch.bfloat16) * 0.4
        _ts41 = torch.tensor([0.44921875], device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            _y_fref41 = _src41(_lat41, _ts41).clone()

        _idx41 = os.path.join(_td41, "av_fp8_scaled.safetensors.index.json")
        quantize_fp8_scaled(
            _src41,
            _idx41,
            max_shard_size_bytes=200 * 1024,
            config={"transformer": {"_class_name": "AVTransformer3DModel", "dim": 256, "heads": 2}},
        )
        del _src41

        _dit41, _rep41 = load_fp8_dit(
            _idx41, _SmokeAVDiT40, family=None, preset="Dense", strict=True, return_report=True
        )
        assert _rep41.family == "ltxv" and _rep41.checkpoint_dialect == "comfy_scaled" and _rep41.num_shards >= 2
        assert _rep41.mounted_fp8_linears == 7 and isinstance(_dit41.time_in, RayFP32Linear)
        assert _dit41.x_embedder is _dit41.patch_embedding and _dit41.patch_embedding.weight.dtype == torch.bfloat16

        with torch.no_grad():
            _y_eag41 = _dit41(_lat41, _ts41).clone()
            _fp8_cos41 = _cos_sim(_y_eag41, _y_fref41)

            def _step41(l_in: torch.Tensor) -> torch.Tensor:
                return _dit41(l_in, _ts41)

            torch._dynamo.reset()
            _ex41 = torch._dynamo.explain(_step41)(_lat41)
            assert _ex41.graph_count == 1 and _ex41.graph_break_count == 0
            _cmp41 = torch.compile(_step41, fullgraph=True)
            _ = _cmp41(_lat41)
            _comp_cos41 = _cos_sim(_cmp41(_lat41), _y_eag41)

            _stat_l41 = _lat41.clone()
            _pool41 = torch.cuda.graph_pool_handle()
            _st41 = torch.cuda.Stream()
            _st41.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(_st41):
                for _ in range(2):
                    _ = _dit41(_stat_l41, _ts41)
            torch.cuda.current_stream().wait_stream(_st41)
            _cg41 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(_cg41, pool=_pool41, stream=_st41):
                _cgo41 = _dit41(_stat_l41, _ts41)
            _stat_l41.mul_(0.85)
            _cg41.replay()
            torch.cuda.synchronize()
            _cg_diff41 = float((_cgo41.float() - _dit41(_stat_l41, _ts41).float()).abs().max().item())

        del _cmp41, _ex41, _cg41, _cgo41, _stat_l41, _y_eag41, _y_fref41
        torch._dynamo.reset()
        release_fp8_dit_vram(_dit41, release_engine_workspace=False)
        del _dit41, _rep41
        _gc41.collect()
        torch.cuda.synchronize()

        _vram_pre41 = torch.cuda.memory_allocated()
        _dit_lk41 = load_fp8_dit(_idx41, _SmokeAVDiT40, family=None, preset="Dense", strict=True)
        with torch.no_grad():
            _ = _dit_lk41(_lat41, _ts41)
        release_fp8_dit_vram(_dit_lk41, release_engine_workspace=False)
        del _dit_lk41, _lat41, _ts41, _w41, _x41, _b_cw41
        _gc41.collect()
        torch.cuda.synchronize()
        _leak41 = max(0, torch.cuda.memory_allocated() - _vram_pre41)

    print(
        f"[41/52] Multi-Dialect FP8 Stream & Exporter: "
        f"Dialects={_dialects_ok41}/4 | FP8Cos={_fp8_cos41:.6f} | CompCos={_comp_cos41:.6f} (1G/0B) | "
        f"CGDiff={_cg_diff41:.1e} | Leak={_leak41}B"
    )
    assert (
        _dialects_ok41 == 4
        and _fp8_cos41 > 0.9990
        and _comp_cos41 > 0.9998
        and _cg_diff41 == 0.0
        and _leak41 == 0
    )

    # 42. Zero-Unpack `SM89`/`SM90`/`SM120a` `RayFP8Linear` Tensor-Core GEMM, Small-M GEMV, & `128x128` Block MMA
    import gc as _gc42
    from ray_attn import (
        FP8_LINEAR_MODES,
        FP8PreQuantizedInput,
        attach_fp8_lora,
        detach_fp8_lora,
        quantize_fp8_activation,
        quantize_fp8_activation_block128,
        resolve_fp8_linear_mode,
    )

    # Verify zero `<torch/...>` / `<ATen/...>` includes in `csrc/cuda/ray_attn_fp8_linear.cuh` & `csrc/cuda/ray_attn_fp8_*.cu`
    _repo_r42 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    for _rel42 in (
        "csrc/cuda/ray_attn_fp8_linear.cuh",
        "csrc/cuda/ray_attn_fp8_unpack_quant.cu",
        "csrc/cuda/ray_attn_fp8_gemm.cu",
        "csrc/cuda/ray_attn_fp8_epilogue.cu",
    ):
        with open(os.path.join(_repo_r42, _rel42), "r", encoding="utf-8") as _cf42:
            for _ln42 in _cf42:
                _s42 = _ln42.strip()
                if _s42.startswith("#include"):
                    assert "torch/" not in _s42 and "ATen/" not in _s42, f"Forbidden PyTorch header in {_rel42}: {_s42}"

    assert FP8_LINEAR_MODES == ("auto", "tensor_core", "bf16")
    torch.manual_seed(4200)
    _dev42 = torch.device("cuda")
    _has_tc42 = resolve_fp8_linear_mode("auto", _dev42) == "tensor_core"

    # 42A. 1-Pass CUDA dynamic, static, & `1x128` block activation quantizers
    _xq42 = torch.randn(17, 520, device=_dev42, dtype=torch.bfloat16) * 2.5
    _xq42[3].zero_()
    _qd42, _sd42 = quantize_fp8_activation(_xq42)
    _qs42, _ = quantize_fp8_activation(_xq42, torch.tensor([0.08], dtype=torch.float32, device=_dev42))
    _qb42, _sb42 = quantize_fp8_activation_block128(_xq42)
    assert _qd42.dtype == torch.float8_e4m3fn and _qs42.dtype == torch.float8_e4m3fn and _qb42.dtype == torch.float8_e4m3fn
    assert tuple(_sd42.shape) == (17, 1) and tuple(_sb42.shape) == (17, 5)
    assert float(_qd42[3].float().abs().max().item()) == 0.0 and float(_sd42[3].item()) == 1.0

    # 42B. All-4-dialect zero-unpack GEMM (`M=64`), small-M GEMV (`M=2`), & odd-tile `[307, 516]` block128 MMA
    _min_cos42 = 1.0
    for _gran42, _shape42, _bs42, _sin42 in (
        ("unscaled",    (512, 512),  (128, 128), None),
        ("tensorwise",  (512, 512),  (128, 128), 0.08),
        ("channelwise", (512, 512),  (128, 128), None),
        ("blockwise",   (512, 512),  (128, 128), None),
        ("blockwise",   (307, 516),  (128, 128), None),
    ):
        _wf42 = torch.randn(_shape42[0], _shape42[1], device=_dev42, dtype=torch.float32) * (0.25 if _gran42 == "unscaled" else 1.4)
        _bf42 = torch.randn(_shape42[0], device=_dev42, dtype=torch.bfloat16) * 0.2
        _ltc42 = RayFP8Linear.from_float(
            _wf42, bias=_bf42, granularity=_gran42, block_size=_bs42, input_scale=_sin42, linear_mode="auto"
        )
        _lbf42 = RayFP8Linear(
            _ltc42.in_features, _ltc42.out_features, _ltc42.qweight, _ltc42.weight_scale,
            bias=_ltc42.bias, input_scale=_ltc42.input_scale, dialect=_ltc42.dialect,
            scale_granularity=_ltc42.scale_granularity, block_size=_ltc42.block_size, linear_mode="bf16",
        )
        for _m42 in (2, 64):
            _xm42 = torch.randn(_m42, _shape42[1], device=_dev42, dtype=torch.bfloat16) * 0.8
            if _has_tc42:
                assert _ltc42.resolve_active_mode(_xm42) == "tensor_core"
                _pre42 = _ltc42.quantize_input(_xm42)
                assert isinstance(_pre42, FP8PreQuantizedInput)
            _ytc42 = _ltc42(_xm42)
            _ybf42 = _lbf42(_xm42)
            _min_cos42 = min(_min_cos42, _cos_sim(_ytc42, _ybf42))

    # 42C. Zero `BF16` weight unpack VRAM proof (`[4096, 2048]` = `8 MiB` FP8 vs `16 MiB` BF16), `SM80` fallback, autograd, LoRA, `1G/0B`, `CUDAGraph`
    _qw_big42 = torch.zeros((4096, 2048), dtype=torch.float8_e4m3fn, device=_dev42)
    _ws_big42 = torch.ones((32, 16), dtype=torch.float32, device=_dev42) * 0.02
    _lblk42 = RayFP8Linear(2048, 4096, _qw_big42, _ws_big42, dialect="blockwise", scale_granularity="blockwise", block_size=(128, 128))
    _xb42 = torch.randn(64, 2048, device=_dev42, dtype=torch.bfloat16)
    with torch.no_grad():
        _ = _lblk42(_xb42)
        torch.cuda.synchronize()
        _v0_42 = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _yb42 = _lblk42(_xb42)
        torch.cuda.synchronize()
        _pk42 = torch.cuda.max_memory_allocated() - _v0_42
        del _yb42
        if _has_tc42:
            assert _pk42 < 4 * 1024 * 1024, f"Unexpected BF16 weight unpack allocation: {_pk42} B"

    _ops42 = ray_attn.get_ray_ops()
    try:
        _ops42.set_arch_dispatch_override(80)
        assert resolve_fp8_linear_mode("auto", _dev42) == "bf16" and _lblk42.resolve_active_mode(_xb42) == "bf16"
        with torch.no_grad():
            _ = _lblk42(_xb42)
    finally:
        _ops42.set_arch_dispatch_override(0)

    _xag42 = torch.randn(8, 2048, device=_dev42, dtype=torch.bfloat16, requires_grad=True)
    _lblk42(_xag42).sum().backward()
    assert _xag42.grad is not None and torch.isfinite(_xag42.grad).all()
    del _xag42, _qw_big42, _ws_big42, _lblk42, _xb42

    class _Step2Blk42(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            _w0 = torch.randn(256, 256, device=_dev42, dtype=torch.float32) * 0.2
            _b0 = torch.randn(256, device=_dev42, dtype=torch.bfloat16) * 0.1
            self.l_st = RayFP8Linear.from_float(_w0, bias=_b0, granularity="tensorwise", input_scale=0.05)
            self.l_ch = RayFP8Linear.from_float(_w0, bias=_b0, granularity="channelwise")
            self.l_bk = RayFP8Linear.from_float(_w0, bias=_b0, granularity="blockwise", block_size=(128, 128))

        def forward(self, xs: torch.Tensor, xa: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.l_st(xs) + self.l_ch(xs) + self.l_bk(xs), self.l_bk(xa) + self.l_ch(xa)

    _gc42.collect()
    torch.cuda.synchronize()
    _vpre42 = torch.cuda.memory_allocated()
    _m42_mod = _Step2Blk42().eval()
    _xs42 = torch.randn(2, 32, 256, device=_dev42, dtype=torch.bfloat16)
    _xa42 = torch.randn(2, 256, device=_dev42, dtype=torch.bfloat16)
    _la42 = torch.randn(8, 256, device=_dev42, dtype=torch.bfloat16) * 0.05
    _lb42 = torch.randn(256, 8, device=_dev42, dtype=torch.bfloat16) * 0.05
    _ = attach_fp8_lora(_m42_mod, {"l_ch.lora_down.weight": _la42, "l_ch.lora_up.weight": _lb42}, strength=0.6)

    with torch.no_grad():
        _ye42, _ae42 = _m42_mod(_xs42, _xa42)
        torch._dynamo.reset()
        _ex42 = torch._dynamo.explain(_m42_mod)(_xs42, _xa42)
        assert _ex42.graph_count == 1 and _ex42.graph_break_count == 0
        _cm42 = torch.compile(_m42_mod, fullgraph=True)
        _ = _cm42(_xs42, _xa42)
        _yc42, _ac42 = _cm42(_xs42, _xa42)
        _comp_cos42 = min(_cos_sim(_yc42, _ye42), _cos_sim(_ac42, _ae42))

        _sxs42 = _xs42.clone()
        _sxa42 = _xa42.clone()
        _pl42 = torch.cuda.graph_pool_handle()
        _st42 = torch.cuda.Stream()
        _st42.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(_st42):
            for _ in range(2):
                _ = _m42_mod(_sxs42, _sxa42)
        torch.cuda.current_stream().wait_stream(_st42)
        _cg42 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(_cg42, pool=_pl42, stream=_st42):
            _gy42, _ga42 = _m42_mod(_sxs42, _sxa42)
        _sxs42.mul_(0.8)
        _sxa42.mul_(0.8)
        _cg42.replay()
        torch.cuda.synchronize()
        _ry42, _ra42 = _m42_mod(_sxs42, _sxa42)
        _cg_diff42 = max(
            float((_gy42.float() - _ry42.float()).abs().max().item()),
            float((_ga42.float() - _ra42.float()).abs().max().item()),
        )

    detach_fp8_lora(_m42_mod)
    del _cm42, _ex42, _cg42, _gy42, _ga42, _ry42, _ra42, _ye42, _ae42, _yc42, _ac42, _sxs42, _sxa42
    torch._dynamo.reset()
    release_fp8_dit_vram(_m42_mod, release_engine_workspace=False)
    del _m42_mod, _xs42, _xa42, _la42, _lb42
    _gc42.collect()
    torch.cuda.synchronize()
    _leak42 = max(0, torch.cuda.memory_allocated() - _vpre42)

    print(
        f"[42/52] Zero-Unpack FP8 Tensor-Core GEMM : "
        f"MinDeqCos={_min_cos42:.6f} | TempVRAM={_pk42/(1024**2):.2f}MiB | "
        f"CompCos={_comp_cos42:.6f} (1G/0B) | CGDiff={_cg_diff42:.1e} | Leak={_leak42}B"
    )
    assert _min_cos42 > 0.9993 and _comp_cos42 > 0.9999 and _cg_diff42 == 0.0 and _leak42 == 0

    # 43. Direct Stage-C `return_fp8=True -> attn.to_out` Fusion & Shared Sub-Block `QKV` / `FFN` Quantization
    import gc as _gc43
    from unittest.mock import patch as _patch43
    from ray_attn import (
        bind_all_fp8_hooks,
        bind_fp8_ffn_hook,
        can_fuse_stage_c_fp8_to_out,
        forward_swiglu_fp8,
        forward_to_out_stage_c_fp8_linear,
        project_ffn_fp8,
        project_qkv_fp8,
        project_shared_fp8,
        quantize_stage_c_fp8,
        unbind_all_fp8_hooks,
    )

    torch.manual_seed(4300)
    _dev43 = torch.device("cuda")
    _has_tc43 = resolve_fp8_linear_mode("auto", _dev43) == "tensor_core"

    # 43A. Direct Stage-C `return_fp8=True -> RayFP8Linear` across D in {64, 96, 128, 256}, 4 granularities, 50x head skew, & 0-kernel D=128 view!
    _min_sc_cos43 = 1.0
    _blk_sc_cos43 = 1.0
    for _d43 in (64, 96, 128, 256):
        _h43 = 8 if _d43 <= 128 else 4
        _k43 = _h43 * _d43
        _n43 = 384 if _d43 == 96 else 512
        _q43 = torch.randn(1, 128, _h43, _d43, device=_dev43, dtype=torch.bfloat16) * 0.7
        _k_in43 = torch.randn(1, 128, _h43, _d43, device=_dev43, dtype=torch.bfloat16) * 0.7
        _v_in43 = torch.randn(1, 128, _h43, _d43, device=_dev43, dtype=torch.bfloat16) * (
            torch.linspace(0.2, 10.0, _h43, device=_dev43, dtype=torch.bfloat16).view(1, 1, _h43, 1)
        )
        with torch.no_grad():
            _obf43 = ray_attention(_q43, _k_in43, _v_in43, grid_size=(1, 8, 16), dense_mode=True, return_fp8=False)
            _of8_43, _osc43 = ray_attention(_q43, _k_in43, _v_in43, grid_size=(1, 8, 16), dense_mode=True, return_fp8=True)
            _wf43 = torch.randn(_n43, _k43, device=_dev43, dtype=torch.float32) * 0.25
            _bf43 = torch.randn(_n43, device=_dev43, dtype=torch.bfloat16) * 0.1
            for _gr43, _si43 in (("unscaled", None), ("tensorwise", 0.08), ("channelwise", None), ("blockwise", None)):
                _lo43 = RayFP8Linear.from_float(_wf43, bias=_bf43, granularity=_gr43, block_size=(128, 128), input_scale=_si43)
                _yref43 = _lo43(_obf43.reshape(1, 128, _k43))
                _yfus43 = forward_to_out_stage_c_fp8_linear(_lo43, _of8_43, _osc43)
                _c43 = _cos_sim(_yref43, _yfus43)
                _min_sc_cos43 = min(_min_sc_cos43, _c43)
                if _gr43 == "blockwise":
                    _blk_sc_cos43 = min(_blk_sc_cos43, _c43)
                assert float((_lo43.forward_stage_c_fp8(_of8_43.squeeze(0), _osc43.squeeze(0)).float() - _yfus43.squeeze(0).float()).abs().max().item()) == 0.0

    # Verify zero-kernel (`0` C++ calls, exact `data_ptr()` view) when `granularity == "blockwise"` and `D == 128`
    _lbk43 = RayFP8Linear.from_float(torch.randn(512, 1024, device=_dev43) * 0.3, granularity="blockwise", block_size=(128, 128))
    _src_sc43 = torch.randn(1, 64, 8, 128, device=_dev43, dtype=torch.float32) * 0.8
    _osc_zk43 = (_src_sc43.abs().amax(dim=-1) / 448.0).clamp_min(1e-6).contiguous()
    _of8_zk43 = (_src_sc43 / _osc_zk43.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    if _has_tc43:
        assert can_fuse_stage_c_fp8_to_out(_lbk43, _q43)
        with _patch43.object(ray_attn.custom_ops, "fp8_stage_c_to_block128", side_effect=AssertionError("Expected 0-kernel D=128 view!")):
            _pzk43 = _lbk43.quantize_stage_c_input(_of8_zk43, _osc_zk43)
            assert _pzk43 is not None and _pzk43.x_raw is None
            assert _pzk43.x_fp8.data_ptr() == _of8_zk43.data_ptr() and _pzk43.x_scale.data_ptr() == _osc_zk43.data_ptr()
    _qr43, _sr43 = quantize_stage_c_fp8(_of8_zk43, _osc_zk43, mode="rowwise")
    assert _qr43.dtype == torch.float8_e4m3fn and tuple(_sr43.shape) == (64, 1)
    del _lbk43, _src_sc43, _osc_zk43, _of8_zk43, _qr43, _sr43, _q43, _k_in43, _v_in43, _obf43, _of8_43, _osc43

    # 43B. Shared 4-way `QKV+Gate` & 2-way `SwiGLU` (`MaxDiff == 0.0`, `4 -> 1` quant launches, LoRA `h_cache`, `1G/0B`, `CUDAGraph`)
    _xsh43 = torch.randn(2, 64, 512, device=_dev43, dtype=torch.bfloat16) * 0.8
    _mq43 = RayFP8Linear.from_float(torch.randn(512, 512, device=_dev43) * 0.3, granularity="channelwise")
    _mk43 = RayFP8Linear.from_float(torch.randn(256, 512, device=_dev43) * 0.3, granularity="tensorwise")
    _mv43 = RayFP8Linear.from_float(torch.randn(256, 512, device=_dev43) * 0.3, granularity="unscaled")
    _mg43 = RayFP8Linear.from_float(torch.randn(16, 512, device=_dev43) * 0.3, granularity="channelwise")
    _ref4_43 = (_mq43(_xsh43), _mk43(_xsh43), _mv43(_xsh43), _mg43(_xsh43))
    _qcnt43 = [0]
    _orig_qd43 = ray_attn.custom_ops.fp8_quant_act_dynamic

    def _cnt_qd43(*a, **kw):
        _qcnt43[0] += 1
        return _orig_qd43(*a, **kw)

    with _patch43.object(ray_attn.custom_ops, "fp8_quant_act_dynamic", side_effect=_cnt_qd43):
        _sh4_43 = project_shared_fp8(_xsh43, (_mq43, _mk43, _mv43, _mg43))
    if _has_tc43:
        assert _qcnt43[0] == 1
    _sh_diff43 = max(float((r.float() - s.float()).abs().max().item()) for r, s in zip(_ref4_43, _sh4_43))
    assert _sh_diff43 == 0.0
    del _mq43, _mk43, _mv43, _mg43, _ref4_43, _sh4_43, _xsh43

    class _Step3SubBlk43(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.to_q = RayFP8Linear.from_float(torch.randn(256, 256, device=_dev43) * 0.2, granularity="blockwise", block_size=(128, 128))
            self.attn.to_k = RayFP8Linear.from_float(torch.randn(256, 256, device=_dev43) * 0.2, granularity="blockwise", block_size=(128, 128))
            self.attn.to_v = RayFP8Linear.from_float(torch.randn(256, 256, device=_dev43) * 0.2, granularity="blockwise", block_size=(128, 128))
            self.attn.to_out = RayFP8Linear.from_float(torch.randn(256, 256, device=_dev43) * 0.2, granularity="blockwise", block_size=(128, 128))
            self.ffn = _SmokeSwiGLU40(256)
            self.ffn.w1 = RayFP8Linear.from_float(torch.randn(256, 256, device=_dev43) * 0.2, granularity="channelwise")
            self.ffn.w3 = RayFP8Linear.from_float(torch.randn(256, 256, device=_dev43) * 0.2, granularity="channelwise")
            self.ffn.w2 = RayFP8Linear.from_float(torch.randn(256, 256, device=_dev43) * 0.2, granularity="channelwise")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = project_qkv_fp8(self.attn, x)
            of8, osc = ray_attention(
                q.view(1, 64, 2, 128), k.view(1, 64, 2, 128), v.view(1, 64, 2, 128),
                grid_size=(1, 8, 8), dense_mode=True, return_fp8=True,
            )
            x = x + forward_to_out_stage_c_fp8_linear(self.attn.to_out, of8, osc, out_dtype=x.dtype)
            return x + self.ffn(x)

    _gc43.collect()
    torch.cuda.synchronize()
    _vp43 = torch.cuda.memory_allocated()
    _sb43 = _Step3SubBlk43().eval()
    _hb43 = bind_all_fp8_hooks(_sb43)
    assert _hb43["qkv"] == 1 and _hb43["ffn"] == 1
    assert callable(getattr(_sb43.ffn, "project_ffn", None))
    _ = bind_fp8_ffn_hook(_sb43.ffn)
    _xin43 = torch.randn(1, 64, 256, device=_dev43, dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        _g43, _u43 = project_ffn_fp8(_sb43.ffn, _xin43)
        _ysw43 = forward_swiglu_fp8(_sb43.ffn, _xin43)
        assert _g43.shape == _u43.shape and _ysw43.shape == _xin43.shape
        _ye43 = _sb43(_xin43).clone()
        torch._dynamo.reset()
        _ex43 = torch._dynamo.explain(_sb43)(_xin43)
        assert _ex43.graph_count == 1 and _ex43.graph_break_count == 0
        _cm43 = torch.compile(_sb43, fullgraph=True)
        _ = _cm43(_xin43)
        _comp_cos43 = _cos_sim(_cm43(_xin43), _ye43)

        _sx43 = _xin43.clone()
        _pl43 = torch.cuda.graph_pool_handle()
        _st43 = torch.cuda.Stream()
        _st43.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(_st43):
            for _ in range(2):
                _ = _sb43(_sx43)
        torch.cuda.current_stream().wait_stream(_st43)
        _cg43 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(_cg43, pool=_pl43, stream=_st43):
            _gy43 = _sb43(_sx43)
        _sx43.mul_(0.85)
        _cg43.replay()
        torch.cuda.synchronize()
        _cg_diff43 = float((_gy43.float() - _sb43(_sx43).float()).abs().max().item())

        assert unbind_all_fp8_hooks(_sb43) >= 2
        _yunb43 = _sb43(_xin43)
        assert float((_ye43.float() - _yunb43.float()).abs().max().item()) == 0.0

    del _cm43, _ex43, _cg43, _gy43, _sx43, _ye43, _yunb43, _g43, _u43, _ysw43
    torch._dynamo.reset()
    release_fp8_dit_vram(_sb43, release_engine_workspace=False)
    del _sb43
    _gc43.collect()
    torch.cuda.synchronize()

    _vp43 = torch.cuda.memory_allocated()
    _sb_lk43 = _Step3SubBlk43().eval()
    bind_all_fp8_hooks(_sb_lk43)
    with torch.no_grad():
        _ = _sb_lk43(_xin43)
    release_fp8_dit_vram(_sb_lk43, release_engine_workspace=False)
    del _sb_lk43, _xin43
    _gc43.collect()
    torch.cuda.synchronize()
    _leak43 = max(0, torch.cuda.memory_allocated() - _vp43)

    print(
        f"[43/52] Stage-C FP8->to_out & Shared QKV/FFN: "
        f"BlkCos={_blk_sc_cos43:.6f} (50xSkew={_min_sc_cos43:.6f}) | SharedDiff={_sh_diff43:.1e} | "
        f"CompCos={_comp_cos43:.6f} (1G/0B) | CGDiff={_cg_diff43:.1e} | Leak={_leak43}B"
    )
    assert (
        _blk_sc_cos43 > 0.9995
        and _min_sc_cos43 > 0.9988
        and _sh_diff43 == 0.0
        and _comp_cos43 > 0.9998
        and _cg_diff43 == 0.0
        and _leak43 == 0
    )

    # 44. Bidirectional ComfyUI/Kijai <-> Diffusers FP8 Remapper & Lossless Zero-Dequant QKV Slicer Gate
    from collections import OrderedDict
    import shutil as _shutil44
    from ray_attn import (
        FP8_CHECKPOINT_DIALECTS,
        FP8_DIT_FAMILIES,
        concat_fp8_rows,
        detect_fp8_dit_layout,
        export_fp8_safetensors,
        open_fp8_safetensors,
        quantize_fp8_weight,
        remap_fp8_key,
        remap_fp8_safetensors,
        remap_fp8_state_dict,
        slice_fp8_weight,
        split_fp8_rows,
        stream_sliced_fp8_linear,
        stream_split_fp8_linears,
        swap_fp8_halves,
    )

    torch.manual_seed(1370)
    _dev44 = torch.device("cuda")
    assert len(FP8_DIT_FAMILIES) == 12
    assert remap_fp8_key("scaled_fp8", family="flux2", direction="comfy_to_diffusers") == "scaled_fp8"
    assert remap_fp8_key("dit.blocks.0.self_attn.q.scale_weight", family="wan", direction="comfy_to_diffusers") == "blocks.0.attn1.to_q.scale_weight"
    assert remap_fp8_key(
        "txt_in.individual_token_refiner.blocks.0.self_attn_qkv.weight_scale_inv",
        family="hunyuan_video",
        direction="comfy_to_diffusers",
    ) == (
        "context_embedder.token_refiner.refiner_blocks.0.attn.to_q.weight_scale_inv",
        "context_embedder.token_refiner.refiner_blocks.0.attn.to_k.weight_scale_inv",
        "context_embedder.token_refiner.refiner_blocks.0.attn.to_v.weight_scale_inv",
    )
    assert remap_fp8_key("blocks.0.attn.wqkv.scale_weight", family="krea", direction="comfy_to_diffusers") == (
        "blocks.0.attn.wq.scale_weight",
        "blocks.0.attn.wk.scale_weight",
        "blocks.0.attn.wv.scale_weight",
    )
    assert remap_fp8_key("layers.0.proj.qkv.weight_scale", family="moss", direction="comfy_to_diffusers") == (
        "layers.0.proj.q.weight_scale",
        "layers.0.proj.k.weight_scale",
        "layers.0.proj.v.weight_scale",
    )

    # Unaligned 192-row 4:1 GQA `128x128` blockwise split -> `(1, 128)` -> re-collapsed `(128, 128)` & SwiGLU half-swap
    _w44 = torch.randn(768, 304, device=_dev44, dtype=torch.float32) * 2.5
    _b44 = torch.randn(768, device=_dev44, dtype=torch.bfloat16) * 0.05
    _bnd44 = quantize_fp8_weight(_w44, granularity="blockwise", block_size=(128, 128), dialect="blockwise", bias=_b44)
    _qb44, _kb44, _vb44 = split_fp8_rows(_bnd44, [384, 192, 192])
    assert _qb44.block_size == (128, 128) and _kb44.block_size == (128, 128) and _vb44.block_size == (1, 128)
    _rec44 = concat_fp8_rows([_qb44, _kb44, _vb44], dialect="blockwise")
    assert _rec44.block_size == (128, 128) and torch.equal(_rec44.weight_scale, _bnd44.weight_scale)
    _max_bdiff44 = int((_bnd44.weight.view(torch.uint8).to(torch.int16) - _rec44.weight.view(torch.uint8).to(torch.int16)).abs().max().item())
    _sw_src44 = slice_fp8_weight(_bnd44, 0, 384)
    _sw1_44 = swap_fp8_halves(_sw_src44)
    _sw2_44 = swap_fp8_halves(_sw1_44)
    assert _sw1_44.block_size == (1, 128) and _sw2_44.block_size == (128, 128)
    assert torch.equal(_sw_src44.weight.view(torch.uint8), _sw2_44.weight.view(torch.uint8))

    # Standalone 4:1 & 8:1 GQA auto-inference (`target_model=None`) + 12-family x 4-dialect bit-exact round-trip
    _fam_keys44 = {
        "flux": ("double_blocks.0.img_attn.qkv", 768, 256),
        "flux2": ("single_blocks.0.linear1", 1280, 256),
        "sd3": ("joint_blocks.0.x_block.attn.qkv", 912, 304),
        "wan": ("blocks.0.self_attn.q", 256, 256),
        "hunyuan_video": ("txt_in.individual_token_refiner.blocks.0.self_attn_qkv", 768, 256),
        "minimax_h3": ("blocks.0.mlp.fc1", 384, 256),
        "ltxv": ("patchify_proj", 256, 64),
        "zimage": ("layers.0.feed_forward.w13", 512, 256),
        "cogvideox": ("blocks.0.attn_out", 192, 192),
        "qwen_image": ("blocks.0.img_mlp.gate_up", 512, 256),
        "krea": ("blocks.0.attn.wqkv", 768, 512),  # 4:1 GQA [512, 128, 128] where 768 % 3 == 0!
        "moss": ("layers.0.proj.qkv", 768, 256),
    }
    _rt_passes44 = 0
    for _fam44, (_kpfx44, _r44, _c44) in _fam_keys44.items():
        for _dial44, _gran44 in (
            ("unscaled", "unscaled"),
            ("comfy_scaled", "channelwise"),
            ("comfy_kitchen", "tensorwise"),
            ("blockwise", "blockwise"),
        ):
            _src_sd44 = OrderedDict()
            if _dial44 == "comfy_scaled":
                _src_sd44["scaled_fp8"] = torch.zeros(2, dtype=torch.float8_e4m3fn)
            if _fam44 == "wan":
                _src_sd44["blocks.0.cross_attn.q.weight"] = torch.zeros((256, 256), dtype=torch.float8_e4m3fn)
            elif _fam44 == "flux2":
                _src_sd44["double_blocks.0.img_mlp.0.weight"] = torch.zeros((1536, 256), dtype=torch.float8_e4m3fn)
            _wb44 = quantize_fp8_weight(
                torch.randn(_r44, _c44, device=_dev44),
                granularity=_gran44,
                block_size=(128, 128),
                dialect=_dial44,
                input_scale=(0.05 if _dial44 in ("comfy_scaled", "comfy_kitchen") else None),
                include_comfy_quant=(_dial44 == "comfy_kitchen"),
            )
            for _sk44, _sv44 in _wb44.as_state_dict(_kpfx44, dialect=_dial44, include_comfy_quant=(_dial44 == "comfy_kitchen")).items():
                _src_sd44[f"dit.{_sk44}"] = _sv44.cpu()
            _dsd44, _st1_44 = remap_fp8_state_dict(_src_sd44, family=_fam44, direction="auto")
            if _fam44 == "krea":
                assert [int(v.shape[0]) for k, v in _dsd44.items() if k.endswith(".weight")] == [512, 128, 128]
            _rsd44, _st2_44 = remap_fp8_state_dict(_dsd44, family=_fam44, direction="auto")
            assert _st1_44.gpu_fallback_concats == 0 and _st2_44.gpu_fallback_concats == 0
            for _ok44, _ov44 in _src_sd44.items():
                if _ok44 == "scaled_fp8":
                    continue
                _ck44 = _ok44[4:] if _ok44.startswith("dit.") else _ok44
                _rv44 = _rsd44[_ck44]
                if _rv44.dtype == torch.float8_e4m3fn:
                    _bd44 = int((_ov44.view(torch.uint8).to(torch.int16) - _rv44.view(torch.uint8).to(torch.int16)).abs().max().item())
                    _max_bdiff44 = max(_max_bdiff44, _bd44)
                    assert _bd44 == 0
                elif _rv44.is_floating_point():
                    assert float((_ov44.float() - _rv44.float()).abs().max().item()) == 0.0
            _rt_passes44 += 1

    # Sharded `remap_fp8_safetensors` + `stream_split_fp8_linears` + `stream_sliced_fp8_linear`
    _td44 = tempfile.mkdtemp(prefix="ray_smoke44_")
    try:
        _c_st44 = os.path.join(_td44, "comfy_krea.safetensors")
        _d_dir44 = os.path.join(_td44, "diff_sharded")
        _r_st44 = os.path.join(_td44, "round_krea.safetensors")
        _kbnd44 = quantize_fp8_weight(
            torch.randn(768, 512, device=_dev44), granularity="channelwise", dialect="comfy_scaled", input_scale=0.07
        )
        _ksd44 = _kbnd44.as_state_dict("blocks.0.attn.wqkv", dialect="comfy_scaled")
        export_fp8_safetensors(_ksd44, _c_st44, dialect="comfy_scaled")
        assert detect_fp8_dit_layout(_c_st44, arch_hint="krea").dialect == "comfy"
        _idx44, _fs1_44 = remap_fp8_safetensors(_c_st44, _d_dir44, family="krea", max_shard_size_bytes=180 * 1024)
        assert _idx44.endswith(".index.json") and _fs1_44.zero_dequant_splits == 1
        _, _fs2_44 = remap_fp8_safetensors(_d_dir44, _r_st44, family="krea")
        assert _fs2_44.zero_dequant_concats == 1 and _fs2_44.gpu_fallback_concats == 0
        with open_fp8_safetensors(_c_st44) as _rdr44:
            _lq44, _lk44, _lv44 = stream_split_fp8_linears(_rdr44, "blocks.0.attn.wqkv", [512, 128, 128], device=_dev44)
            _ls44 = stream_sliced_fp8_linear(_rdr44, "blocks.0.attn.wqkv.weight", (512, 640), device=_dev44)
        assert _lq44.input_scale.data_ptr() == _lk44.input_scale.data_ptr() == _lv44.input_scale.data_ptr()
        _xm8_44 = torch.randn(8, 512, device=_dev44, dtype=torch.bfloat16)
        assert float((_lk44(_xm8_44) - _ls44(_xm8_44)).abs().max().item()) == 0.0
        del _lq44, _lk44, _lv44, _ls44, _xm8_44, _kbnd44, _w44, _b44, _bnd44, _qb44, _kb44, _vb44, _rec44, _sw_src44, _sw1_44, _sw2_44
    finally:
        _shutil44.rmtree(_td44, ignore_errors=True)

    print(
        f"[44/52] Bidirectional FP8 Remapper & QKV Slicer: "
        f"RoundTrips={_rt_passes44}/48 | MaxByteDiff={_max_bdiff44} | GQA=4:1/8:1 | ShardedRemap=OK"
    )
    assert _rt_passes44 == 48 and _max_bdiff44 == 0

    # 45. Zero-Merge BF16 LoRA Side-Branch (`attach_fp8_lora` / `detach_fp8_lora` / 4-way `linear1` /
    #     frozen-FP8 `.backward()`) & VRAM-Budgeted Async `FP8BlockPrefetcher` (incl. offloaded `CUDAGraph`)
    import gc as _gc45
    import shutil as _shutil45
    import tempfile as _tempfile45
    from ray_attn import (
        FP8BlockPrefetcher,
        attach_fp8_lora,
        bind_all_fp8_hooks,
        detach_fp8_lora,
        load_fp8_dit,
        project_shared_fp8,
        release_fp8_dit_vram,
        set_fp8_lora_strength,
        set_fp8_lora_timestep,
        write_safetensors_file,
    )

    torch.manual_seed(1380)
    _dev45 = torch.device("cuda")

    class _Smoke45Blk(torch.nn.Module):
        def __init__(self, idx: int, hid: int = 256) -> None:
            super().__init__()
            self.adaln_proj = torch.nn.Module()
            self.adaln_proj.linear = torch.nn.Linear(hid, hid)
            self.attn = torch.nn.Module()
            self.attn.to_q = torch.nn.Linear(hid, hid, bias=False)
            self.attn.to_k = torch.nn.Linear(hid, hid, bias=False)
            self.attn.to_v = torch.nn.Linear(hid, hid, bias=False)
            self.proj_mlp = torch.nn.Linear(hid, 2 * hid, bias=False)
            self.proj_out = torch.nn.Linear(2 * hid, hid)

        def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
            mod = self.adaln_proj.linear(temb).unsqueeze(1)
            xm = x + mod.to(x.dtype)
            if callable(getattr(self, "project_qkv_mlp", None)):
                q, k, v, m = self.project_qkv_mlp(xm)
            else:
                q, k, v, m = project_shared_fp8(xm, (self.attn.to_q, self.attn.to_k, self.attn.to_v, self.proj_mlp))
            m1, m2 = m.chunk(2, dim=-1)
            return x + self.proj_out(torch.cat([q + 0.5 * k + 0.25 * v, F.silu(m1) * m2], dim=-1))

    class _Smoke45DiT(torch.nn.Module):
        def __init__(self, n_blks: int = 4, hid: int = 256) -> None:
            super().__init__()
            self.single_transformer_blocks = torch.nn.ModuleList([_Smoke45Blk(i, hid) for i in range(n_blks)])

        def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
            for b in self.single_transformer_blocks:
                x = b(x, temb)
            return x

    _td45 = _tempfile45.mkdtemp(prefix="ray_smoke45_")
    try:
        _ckpt45 = os.path.join(_td45, "dit45.safetensors")
        _lora45 = os.path.join(_td45, "lora45.safetensors")
        _tbl45 = os.path.join(_td45, "adaln_t_table.safetensors")
        export_fp8_safetensors(
            _Smoke45DiT(4, 256).bfloat16(), _ckpt45, dialect="comfy_scaled", granularity="channelwise"
        )
        write_safetensors_file(_tbl45, {"adaln_t_table": torch.linspace(-0.2, 0.2, 65 * 8).reshape(65, 8)})
        write_safetensors_file(
            _lora45,
            {
                "dit.single_blocks.0.linear1.lora_down.weight": torch.randn(16, 256, dtype=torch.float16) * 0.05,
                "dit.single_blocks.0.linear1.lora_up.weight": torch.randn(5 * 256, 16, dtype=torch.float16) * 0.08,
                "dit.single_blocks.2.linear2.lora_down.weight": torch.randn(16, 512, dtype=torch.float16) * 0.05,
                "dit.single_blocks.2.linear2.lora_up.weight": torch.randn(256, 16, dtype=torch.float16) * 0.08,
                "single_transformer_blocks.0.adaln_proj.linear.diff": torch.randn(256, 8, dtype=torch.float16) * 0.05,
                "single_transformer_blocks.0.adaln_proj.linear.diff_b": torch.randn(256, dtype=torch.float16) * 0.01,
            },
        )

        _m_res45 = load_fp8_dit(_ckpt45, lambda: _Smoke45DiT(4, 256), install_attention=False)
        _x45 = torch.randn(1, 128, 256, device=_dev45, dtype=torch.bfloat16) * 0.3
        _t45 = torch.randn(1, 256, device=_dev45, dtype=torch.bfloat16) * 0.2
        _y_pre45 = _m_res45(_x45, _t45).clone()
        _y_lora45 = torch.empty_like(_y_pre45)

        _gc45.collect()
        _gc45.collect()
        torch.cuda.synchronize()
        _vram_pre_lora45 = torch.cuda.memory_allocated(_dev45)
        _act45 = attach_fp8_lora(_m_res45, _lora45, strength=1.0, adaln_t_table=_tbl45)
        assert not _act45.unmatched_keys
        set_fp8_lora_timestep(_m_res45, 0.6)
        _y_lora45.copy_(_m_res45(_x45, _t45))
        assert float((_y_lora45 - _y_pre45).abs().max().item()) > 1e-3

        set_fp8_lora_strength(_m_res45, 0.0)
        assert float((_m_res45(_x45, _t45) - _y_pre45).abs().max().item()) == 0.0
        detach_fp8_lora(_m_res45)
        del _act45
        _gc45.collect()
        torch.cuda.synchronize()
        _lora_res45 = torch.cuda.memory_allocated(_dev45) - _vram_pre_lora45
        _rest_diff45 = float((_m_res45(_x45, _t45) - _y_pre45).abs().max().item())
        release_fp8_dit_vram(_m_res45)
        del _m_res45

        # Load with `num_resident_blocks=1` (`FP8BlockPrefetcher` + LoRA) -> exact `MaxDiff == 0.0` & offloaded `CUDAGraph`!
        _m_off45, _rep45 = load_fp8_dit(
            _ckpt45,
            lambda: _Smoke45DiT(4, 256),
            install_attention=False,
            lora_paths=_lora45,
            adaln_t_table_path=_tbl45,
            num_resident_blocks=1,
            return_report=True,
        )
        assert _rep45.resident_blocks == 1 and _rep45.offloaded_blocks == 3 and _rep45.pinned_cpu_bytes > 0
        set_fp8_lora_timestep(_m_off45, 0.6)
        _pref_diff45 = float((_m_off45(_x45, _t45) - _y_lora45).abs().max().item())

        # Offloaded `CUDAGraph` capture + mutated replay + post-replay eager transition
        _sx45 = _x45.clone()
        for _wi45 in range(2):
            _m_off45(_sx45, _t45)
        torch.cuda.synchronize()
        _cg45 = torch.cuda.CUDAGraph()
        _pool45 = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(_cg45, pool=_pool45):
            _sy45 = _m_off45(_sx45, _t45)
        _mx45 = torch.randn_like(_sx45) * 0.35
        _sx45.copy_(_mx45)
        _cg45.replay()
        _cg_out45 = _sy45.clone()
        _eag_out45 = _m_off45(_mx45, _t45)
        _cg_diff45 = float((_cg_out45 - _eag_out45).abs().max().item())
        del _cg45, _pool45, _sx45, _sy45, _mx45, _cg_out45, _eag_out45
        release_fp8_dit_vram(_m_off45)
        del _m_off45, _x45, _t45, _y_pre45, _y_lora45

        # Frozen-FP8 differentiable LoRA `.backward()`
        _lin_bwd45 = RayFP8Linear.from_float(torch.randn(256, 256, device=_dev45, dtype=torch.bfloat16) * 0.2, granularity="blockwise")
        _pa45 = torch.nn.Parameter(torch.randn(8, 256, device=_dev45, dtype=torch.bfloat16) * 0.05)
        _pb45 = torch.nn.Parameter(torch.randn(256, 8, device=_dev45, dtype=torch.bfloat16) * 0.05)
        _lin_bwd45.attach_lora(_pa45, _pb45, scale=0.5)
        _xb45 = torch.randn(4, 64, 256, device=_dev45, dtype=torch.bfloat16)
        (_lin_bwd45(_xb45).float().pow(2).mean()).backward()
        _bwd_ok45 = _pa45.grad is not None and _pb45.grad is not None and bool(torch.isfinite(_pa45.grad).all().item())
        del _lin_bwd45, _pa45, _pb45, _xb45
    finally:
        _shutil45.rmtree(_td45, ignore_errors=True)

    print(
        f"[45/52] Zero-Merge FP8 LoRA & FP8BlockPrefetcher: "
        f"DetachRes={_lora_res45}B | RestDiff={_rest_diff45:.1f} | PrefetchDiff={_pref_diff45:.1f} | "
        f"OffloadCGDiff={_cg_diff45:.1f} | BwdOK={_bwd_ok45}"
    )
    assert (
        _lora_res45 == 0
        and _rest_diff45 == 0.0
        and _pref_diff45 == 0.0
        and _cg_diff45 == 0.0
        and _bwd_ok45
    )

    # 46. Full 12-Family Multi-Dialect `load_fp8_dit` + Static `input_scale` `torch.compile(1G/0B)`
    #     + Stage-C `return_fp8` + `CUDAGraph` (`MaxDiff == 0.0`) + Raw-FP8 `resolve_linear_compute_dtype` Guard
    import ast as _ast46
    import gc as _gc46
    import shutil as _shutil46
    import tempfile as _tempfile46
    from ray_attn import (
        CONVROT_DIT_FAMILIES,
        FP8_CHECKPOINT_DIALECTS,
        FP8_DIT_FAMILIES,
        GGUF_DIT_FAMILIES,
        export_fp8_safetensors,
        load_fp8_dit,
        release_fp8_dit_vram,
        resolve_linear_compute_dtype,
        unbind_all_fp8_hooks,
        uninstall_dit_attention,
    )

    torch.manual_seed(1390)
    _dev46 = torch.device("cuda")
    assert set(FP8_DIT_FAMILIES) == set(CONVROT_DIT_FAMILIES) == set(GGUF_DIT_FAMILIES) and len(FP8_DIT_FAMILIES) == 12

    # Raw-FP8 `resolve_linear_compute_dtype` guard (`float8_e4m3fn` / `float8_e5m2` have `is_floating_point() == True`)
    _raw_f8_46 = torch.nn.Linear(32, 32, bias=False, device=_dev46)
    _raw_f8_46.weight = torch.nn.Parameter(
        torch.zeros((32, 32), device=_dev46, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    _raw_dt_ok46 = resolve_linear_compute_dtype(_raw_f8_46, torch.bfloat16) == torch.bfloat16
    del _raw_f8_46

    # AST purity check (`stdlib + torch` across all `ray_attn/` modules & `0` `.weight.dtype` in `integrations/`)
    _pkg46 = os.path.join(REPO_ROOT, "ray_attn")
    _allow46 = set(sys.stdlib_module_names) | {"torch", "__future__", "ray_attn"}
    _py_cnt46 = 0
    for _r46, _d46, _fs46 in os.walk(_pkg46):
        for _fn46 in sorted(_fs46):
            if not _fn46.endswith(".py"):
                continue
            _fp46 = os.path.join(_r46, _fn46)
            with open(_fp46, "r", encoding="utf-8") as _fh46:
                _tr46 = _ast46.parse(_fh46.read(), filename=_fp46)
            for _nd46 in _ast46.walk(_tr46):
                if isinstance(_nd46, _ast46.Import):
                    for _al46 in _nd46.names:
                        assert _al46.name.split(".")[0] in _allow46
                elif isinstance(_nd46, _ast46.ImportFrom) and _nd46.level == 0 and _nd46.module:
                    assert _nd46.module.split(".")[0] in _allow46
            _py_cnt46 += 1

    class _Smoke46WanBlk(torch.nn.Module):
        def __init__(self, hid: int = 512, heads: int = 4) -> None:
            super().__init__()
            self.attn1 = torch.nn.Module()
            self.attn1.heads = heads
            self.attn1.inner_dim = hid
            self.attn1.to_q = torch.nn.Linear(hid, hid, bias=False)
            self.attn1.to_k = torch.nn.Linear(hid, hid, bias=False)
            self.attn1.to_v = torch.nn.Linear(hid, hid, bias=False)
            self.attn1.norm_q = torch.nn.RMSNorm(hid, eps=1e-6)
            self.attn1.norm_k = torch.nn.RMSNorm(hid, eps=1e-6)
            self.attn1.to_out = torch.nn.ModuleList([torch.nn.Linear(hid, hid, bias=False), torch.nn.Identity()])
            self.ffn = torch.nn.Sequential(
                torch.nn.Linear(hid, hid, bias=False),
                torch.nn.GELU(),
                torch.nn.Linear(hid, hid, bias=False),
            )

            def _orig_attn(hs: torch.Tensor, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
                del encoder_hidden_states, attention_mask
                b, s, _ = hs.shape
                q = self.attn1.norm_q(self.attn1.to_q(hs)).view(b, s, heads, hid // heads)
                k = self.attn1.norm_k(self.attn1.to_k(hs)).view(b, s, heads, hid // heads)
                v = self.attn1.to_v(hs).view(b, s, heads, hid // heads)
                if rotary_emb is not None:
                    c, sn = rotary_emb[0].float(), rotary_emb[1].float()
                    qf, kf = q.float(), k.float()
                    q = torch.stack([qf[..., 0::2] * c[..., 0::2] - qf[..., 1::2] * sn[..., 1::2], qf[..., 0::2] * sn[..., 1::2] + qf[..., 1::2] * c[..., 0::2]], dim=-1).flatten(-2).to(hs.dtype)
                    k = torch.stack([kf[..., 0::2] * c[..., 0::2] - kf[..., 1::2] * sn[..., 1::2], kf[..., 0::2] * sn[..., 1::2] + kf[..., 1::2] * c[..., 0::2]], dim=-1).flatten(-2).to(hs.dtype)
                o = F.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()).transpose(1, 2).reshape(b, s, hid).to(hs.dtype)
                return self.attn1.to_out[1](self.attn1.to_out[0](o))

            self.attn1.forward = _orig_attn

        def forward(self, hs: torch.Tensor, rot) -> torch.Tensor:
            return hs + self.ffn(self.attn1(hs, rotary_emb=rot)) * 0.25

    class _Smoke46WanDiT(torch.nn.Module):
        def __init__(self, hid: int = 512, heads: int = 4) -> None:
            super().__init__()
            self.patch_size = (1, 2, 2)
            self.patch_embedding = torch.nn.Conv3d(16, hid, kernel_size=(1, 2, 2), stride=(1, 2, 2))
            self.blocks = torch.nn.ModuleList([_Smoke46WanBlk(hid, heads) for _ in range(2)])

        def forward(self, x5: torch.Tensor, timestep: torch.Tensor, rot) -> torch.Tensor:
            del timestep
            h = self.patch_embedding(x5).flatten(2).transpose(1, 2).contiguous()
            for blk in self.blocks:
                h = blk(h, rot)
            return h

    _td46 = _tempfile46.mkdtemp(prefix="ray_smoke46_")
    try:
        _src46 = _Smoke46WanDiT(512, 4).bfloat16().eval()
        with torch.no_grad():
            for _pn46, _pv46 in _src46.named_parameters():
                if "norm" in _pn46:
                    _pv46.fill_(1.0)
                elif _pv46.ndim >= 2:
                    _pv46.normal_(0.0, 0.04)
                else:
                    _pv46.zero_()

        _x5_46 = torch.randn(1, 16, 2, 16, 16, device=_dev46, dtype=torch.bfloat16) * 0.4
        _ts46 = torch.tensor([500.0], device=_dev46, dtype=torch.float32)
        _ang46 = torch.randn(1, 128, 1, 64, device=_dev46, dtype=torch.float32) * 0.2
        _rot46 = (_ang46.cos().repeat_interleave(2, dim=-1), _ang46.sin().repeat_interleave(2, dim=-1))

        # Test all 4 wild dialects (`unscaled`, `comfy_scaled` + static `input_scales`, `comfy_kitchen`, `blockwise`)!
        _dial_cos46 = []
        for _dl46, _gr46, _in_sc46 in (
            ("unscaled", "unscaled", None),
            ("comfy_scaled", "channelwise", 0.008),
            ("comfy_kitchen", "tensorwise", 0.008),
            ("blockwise", "blockwise", None),
        ):
            _st46 = os.path.join(_td46, f"wan_{_dl46}.safetensors")
            export_fp8_safetensors(
                _src46,
                _st46,
                dialect=_dl46,
                granularity=_gr46,
                input_scale=_in_sc46,
                config={"_class_name": "WanTransformer3DModel"},
            )
            _m46, _rp46 = load_fp8_dit(_st46, lambda: _Smoke46WanDiT(512, 4), preset="Dense", strict=True, return_report=True)
            assert _rp46.family == "wan" and _rp46.checkpoint_dialect == _dl46 and not _rp46.missing_keys
            with torch.no_grad():
                _y_ray46 = _m46(_x5_46, _ts46, _rot46).clone()
                if _dl46 == "comfy_scaled":
                    # Verify static `input_scale` + shared QKV + Stage-C traces in `1` graph / `0` breaks!
                    torch._dynamo.reset()
                    _step46 = lambda z: _m46(z, _ts46, _rot46)
                    _exp46 = torch._dynamo.explain(_step46)(_x5_46)
                    assert _exp46.graph_count == 1 and _exp46.graph_break_count == 0
                    _cmp46 = torch.compile(_step46, fullgraph=True)
                    _ = _cmp46(_x5_46)
                    _cmp_cos46 = float(
                        F.cosine_similarity(_cmp46(_x5_46).flatten().float(), _y_ray46.flatten().float(), dim=0).item()
                    )
                    torch._dynamo.reset()

                    _sx46 = _x5_46.clone()
                    _stm46 = torch.cuda.Stream()
                    _stm46.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(_stm46):
                        for _ in range(2):
                            _ = _step46(_sx46)
                    torch.cuda.current_stream().wait_stream(_stm46)
                    _cg46 = torch.cuda.CUDAGraph()
                    _pl46 = torch.cuda.graph_pool_handle()
                    with torch.cuda.graph(_cg46, pool=_pl46, stream=_stm46):
                        _ycg46 = _step46(_sx46)
                    _sx46.mul_(0.85)
                    _cg46.replay()
                    torch.cuda.synchronize()
                    _cg_diff46 = float((_ycg46.float() - _step46(_sx46).float()).abs().max().item())
                    del _cg46, _pl46, _ycg46, _sx46, _cmp46, _exp46

                unbind_all_fp8_hooks(_m46)
                uninstall_dit_attention(_m46)
                _y_sdpa46 = _m46(_x5_46, _ts46, _rot46)
                _dial_cos46.append(
                    float(F.cosine_similarity(_y_ray46.flatten().float(), _y_sdpa46.flatten().float(), dim=0).item())
                )
            release_fp8_dit_vram(_m46)
            del _m46, _y_ray46, _y_sdpa46

        assert len(_dial_cos46) == len(FP8_CHECKPOINT_DIALECTS)
        _min_dcos46 = min(_dial_cos46)
        del _src46, _x5_46, _ts46, _ang46, _rot46
        _gc46.collect()
        torch.cuda.synchronize()
    finally:
        _shutil46.rmtree(_td46, ignore_errors=True)

    print(
        f"[46/52] Full 12-Family Multi-Dialect FP8 Stack: "
        f"AST={_py_cnt46}py | Dialects=4/4 (MinCos={_min_dcos46:.6f}) | "
        f"StaticComp=1G/0B ({_cmp_cos46:.6f}) | CGDiff={_cg_diff46:.1e} | RawDT={_raw_dt_ok46}"
    )
    assert (
        _raw_dt_ok46
        and _min_dcos46 > 0.9990
        and _cmp_cos46 > 0.9995
        and _cg_diff46 == 0.0
    )

    # 47. Zero-Dependency `.safetensors` `mmap` Reader/Writer (`ray_attn/_safetensors.py`)
    #     + Zero-Copy `FP8`/`BF16`/`INT8`/`UINT8` Views + Sharded `.index.json` + `torch.device("meta")` Gate
    import ctypes as _ctypes47
    import gc as _gc47
    import shutil as _shutil47
    import tempfile as _tempfile47
    from ray_attn import (
        SAFETENSORS_DTYPE_TO_TORCH,
        TORCH_DTYPE_TO_SAFETENSORS,
        init_empty_on_meta,
        inspect_safetensors_header,
        inspect_safetensors_metadata,
        instantiate_model_on_meta,
        load_safetensors_state_dict,
        materialize_meta_buffers,
        open_safetensors,
        write_safetensors_file,
        write_sharded_safetensors,
    )

    with open(os.path.join(REPO_ROOT, "pyproject.toml"), "r", encoding="utf-8") as _pf47:
        _pyproj_txt47 = _pf47.read()
    _deps_m47 = re.search(r"dependencies\s*=\s*(\[[^\]]*\])", _pyproj_txt47, flags=re.DOTALL)
    assert _deps_m47 is not None, "Missing dependencies array in pyproject.toml"
    _deps47 = json.loads(re.sub(r",\s*\]", "]", re.sub(r"#[^\n]*", "", _deps_m47.group(1))))
    assert _deps47 == ["torch>=2.2.0"], f"Unexpected dependencies: {_deps47}"
    assert "F8_E4M3" in SAFETENSORS_DTYPE_TO_TORCH and torch.float8_e4m3fn in TORCH_DTYPE_TO_SAFETENSORS

    def _raw47(t: torch.Tensor) -> bytes:
        tc = t.detach().contiguous().cpu()
        nb = int(tc.numel()) * int(tc.element_size())
        return b"" if nb == 0 else bytes((_ctypes47.c_ubyte * nb).from_address(tc.data_ptr()))

    class _RoPE47(torch.nn.Module):
        def __init__(self, head_dim: int = 128, base: float = 256.0) -> None:
            super().__init__()
            self.head_dim = head_dim
            self.base = base
            inv_f = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
            self.register_buffer("inv_freq", inv_f, persistent=False)

    class _TinyMetaMod47(torch.nn.Module):
        def __init__(self, hid: int = 128) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(hid, hid, bias=False)
            self.rope = _RoPE47(hid, 256.0)

    _td47 = _tempfile47.mkdtemp(prefix="ray_smoke47_")
    try:
        _sample47 = {
            "f8": (torch.randn(64, 128) * 15.0).clamp(-448, 448).to(torch.float8_e4m3fn),
            "bf16": torch.randn(64, 128, dtype=torch.bfloat16),
            "i8": torch.randint(-128, 127, (64, 128), dtype=torch.int8),
            "u8": torch.randint(0, 255, (64, 128), dtype=torch.uint8),
            "sc0": torch.tensor(2.5, dtype=torch.float32),
            "emp": torch.empty((0, 32), dtype=torch.bfloat16),
        }
        _p47 = os.path.join(_td47, "single.safetensors")
        write_safetensors_file(_p47, _sample47, metadata={"ver": "1.40.0"})
        _hmap47, _hmeta47 = inspect_safetensors_header(_p47)
        assert _hmeta47 == {"ver": "1.40.0"} and inspect_safetensors_metadata(_p47) == {"ver": "1.40.0"}
        assert list(_hmap47.keys()) == list(_sample47.keys())

        with open_safetensors(_p47) as _rdr47:
            _vf8_47 = _rdr47.get_view("f8")
            _vf8_sub47 = _rdr47.get_view("f8", row_slice=(16, 48))
            _zc_alias47 = _vf8_sub47.data_ptr() == _vf8_47[16:48].data_ptr()
            _vbf_47 = _rdr47.get_view("bf16")
            _vi8_47 = _rdr47.get_view("i8")
            _vu8_47 = _rdr47.get_view("u8")
            _sl47 = _rdr47.get_slice("bf16", zero_copy=True)
            assert torch.equal(_sl47[8:24, :32], _sample47["bf16"][8:24, :32])
            _byte_ok47 = (
                _raw47(_vf8_47) == _raw47(_sample47["f8"])
                and _raw47(_vbf_47) == _raw47(_sample47["bf16"])
                and _raw47(_vi8_47) == _raw47(_sample47["i8"])
                and _raw47(_vu8_47) == _raw47(_sample47["u8"])
            )
            _esc47 = _vbf_47[4:12]
            del _vf8_47, _vf8_sub47, _vbf_47, _vi8_47, _vu8_47, _sl47
        assert torch.equal(_esc47, _sample47["bf16"][4:12])
        del _esc47
        os.remove(_p47)

        # Sharded `.safetensors.index.json` round-trip + `0` `WinError 32` deletion
        _sh_dir47 = os.path.join(_td47, "sharded")
        _sh_sd47 = {f"w.{i}": torch.randn(32, 64, dtype=torch.bfloat16) for i in range(4)}
        _idx47 = write_sharded_safetensors(_sh_dir47, _sh_sd47, max_shard_size_bytes=5000, metadata={"sh": "1"})
        _loaded_sh47, _sh_m47 = load_safetensors_state_dict(_idx47, device="cuda")
        _sh_ok47 = _sh_m47.get("sh") == "1" and all(
            torch.equal(_loaded_sh47[f"w.{i}"].cpu(), _sh_sd47[f"w.{i}"]) for i in range(4)
        )
        del _loaded_sh47
        _shutil47.rmtree(_sh_dir47)

        # Native `torch.device("meta")` instantiation + `materialize_meta_buffers`
        with init_empty_on_meta():
            _m_ctx47 = torch.nn.Linear(2048, 2048)
        _m_inst47 = instantiate_model_on_meta(_TinyMetaMod47, {"hid": 128, "_class_name": "Tiny"})
        _meta_ok47 = (
            _m_ctx47.weight.is_meta
            and _m_ctx47.weight.untyped_storage().data_ptr() == 0
            and _m_inst47.lin.weight.is_meta
            and _m_inst47.rope.inv_freq.is_meta
        )
        _mat_n47 = materialize_meta_buffers(_m_inst47, _dev46)
        _meta_ok47 = _meta_ok47 and (_mat_n47 == 1) and (_m_inst47.rope.inv_freq.device.type == "cuda")
        del _m_ctx47, _m_inst47
        _gc47.collect()
        torch.cuda.synchronize()
    finally:
        _shutil47.rmtree(_td47, ignore_errors=True)

    print(
        f"[47/52] Pure-Python Safetensors & Meta Gate: "
        f"Deps={_deps47} | ZeroCopyAlias={_zc_alias47} | ByteExact={_byte_ok47} | "
        f"Sharded={_sh_ok47} | Meta0B={_meta_ok47}"
    )
    assert _zc_alias47 and _byte_ok47 and _sh_ok47 and _meta_ok47

    # 48. Pure C++20 / CUDA `TORCH_LIBRARY` Kernels (`csrc/cuda/*.cu` Parallel TUs,
    #     `fp8_dequant_weight`, `fp8_quant_weight`, `convrot_quant_tensorwise_int8`) & `0`-Triton Subprocess Gate
    import ast as _ast48
    import re as _re48
    import subprocess as _subproc48
    from ray_attn import dequantize_fp8_weight, quantize_fp8_weight, quantize_int8_tensorwise
    from ray_attn._ops import _discover_cu_sources as _disc_cu48

    _csrc_dir48 = os.path.join(REPO_ROOT, "csrc")
    _cuda_sub48 = os.path.join(_csrc_dir48, "cuda")
    if os.path.isdir(_csrc_dir48):
        _sub_tus48 = sorted(
            fn for fn in os.listdir(_cuda_sub48)
            if fn.endswith(".cu") and os.path.isfile(os.path.join(_cuda_sub48, fn))
        )
        _all_tus48 = _disc_cu48(_csrc_dir48)
        assert len(_sub_tus48) == 8 and len(_all_tus48) == 31, (
            f"Expected 8 csrc/cuda/*.cu TUs (31 total), got {len(_sub_tus48)} ({len(_all_tus48)} total)"
        )
        _re_aten48 = _re48.compile(r'^\s*#\s*include\s*[<"](torch|ATen|c10|pybind11)/')
        for _rt48, _, _fls48 in os.walk(_csrc_dir48):
            for _fn48 in _fls48:
                if _fn48.endswith((".cu", ".cuh")):
                    with open(os.path.join(_rt48, _fn48), "r", encoding="utf-8") as _fh48:
                        for _ln48 in _fh48:
                            assert not _re_aten48.search(_ln48), f"Forbidden ATen include in {_fn48}: {_ln48.strip()}"

    _pkg_dir48 = os.path.join(REPO_ROOT, "ray_attn")
    for _rt48, _drs48, _fls48 in os.walk(_pkg_dir48):
        _drs48[:] = [d for d in _drs48 if d not in ("__pycache__", "_bin", "_build")]
        for _fn48 in _fls48:
            if not _fn48.endswith(".py"):
                continue
            _fp48 = os.path.join(_rt48, _fn48)
            with open(_fp48, "r", encoding="utf-8") as _fh48:
                _tr48 = _ast48.parse(_fh48.read(), filename=_fp48)
            for _nd48 in _ast48.walk(_tr48):
                if isinstance(_nd48, _ast48.Import):
                    for _al48 in _nd48.names:
                        assert not (_al48.name == "triton" or _al48.name.startswith("triton."))
                elif isinstance(_nd48, _ast48.ImportFrom) and _nd48.module:
                    assert not (_nd48.module == "triton" or _nd48.module.startswith("triton."))

    torch.manual_seed(4800)
    _w48 = torch.randn(300, 410, device="cuda", dtype=torch.bfloat16) * 0.35
    _w48[0] *= 2000.0
    _w48[5].zero_()
    _max_deq48 = 0.0
    _min_qcos48 = 1.0
    for _g48 in ("unscaled", "tensorwise", "channelwise", "blockwise"):
        _bg48 = quantize_fp8_weight(_w48, granularity=_g48, block_size=(128, 128), device="cuda")
        _bc48 = quantize_fp8_weight(_w48.cpu(), granularity=_g48, block_size=(128, 128), device="cpu")
        _dg48 = dequantize_fp8_weight(
            _bg48.weight, _bg48.weight_scale, scale_granularity=_g48, block_size=(128, 128), out_dtype=torch.bfloat16
        )
        _dg_ref48 = dequantize_fp8_weight(
            _bg48.weight.cpu(),
            _bg48.weight_scale.cpu() if _bg48.weight_scale is not None else None,
            scale_granularity=_g48,
            block_size=(128, 128),
            out_dtype=torch.bfloat16,
        )
        _max_deq48 = max(_max_deq48, float((_dg48.cpu().float() - _dg_ref48.float()).abs().max().item()))
        _min_qcos48 = min(_min_qcos48, _cos_sim(_bg48.dequantize(torch.float32).cpu(), _bc48.dequantize(torch.float32)))

    _qi8_g48, _si8_g48 = quantize_int8_tensorwise(_w48)
    _qi8_c48, _si8_c48 = quantize_int8_tensorwise(_w48.cpu())
    _tw_qdiff48 = int((_qi8_g48.cpu().to(torch.int16) - _qi8_c48.to(torch.int16)).abs().max().item())
    assert abs(float(_si8_g48.item()) - float(_si8_c48.item())) < 1e-6 and _tw_qdiff48 <= 1

    # Verify `1G/0B` Dynamo tracing + `CUDAGraph` replay of new pure-CUDA `TORCH_LIBRARY` ops
    def _ops_fn48(z: torch.Tensor):
        b1 = quantize_fp8_weight(z, granularity="tensorwise")
        b2 = quantize_fp8_weight(z, granularity="blockwise", block_size=(128, 128))
        d2 = dequantize_fp8_weight(b2.weight, b2.weight_scale, scale_granularity="blockwise", block_size=(128, 128))
        q8, s8 = quantize_int8_tensorwise(d2)
        return b1.weight_scale, d2, q8.to(torch.bfloat16) * s8

    _z48 = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    torch._dynamo.reset()
    with torch.no_grad():
        _ex48 = torch._dynamo.explain(_ops_fn48)(_z48)
        assert _ex48.graph_count == 1 and _ex48.graph_break_count == 0
        _stat_z48 = _z48.clone()
        _pool48 = torch.cuda.graph_pool_handle()
        _st48 = torch.cuda.Stream()
        _st48.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(_st48):
            for _ in range(2):
                _ = _ops_fn48(_stat_z48)
        torch.cuda.current_stream().wait_stream(_st48)
        _cg48 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(_cg48, pool=_pool48, stream=_st48):
            _cgo_s48, _cgo_d48, _cgo_q48 = _ops_fn48(_stat_z48)
        _stat_z48.mul_(1.75)
        _cg48.replay()
        torch.cuda.synchronize()
        _ref_s48, _ref_d48, _ref_q48 = _ops_fn48(_stat_z48)
        _cg_diff48 = max(
            float((_cgo_s48 - _ref_s48).abs().max().item()),
            float((_cgo_d48.float() - _ref_d48.float()).abs().max().item()),
            float((_cgo_q48.float() - _ref_q48.float()).abs().max().item()),
        )
    torch._dynamo.reset()
    del _w48, _z48, _stat_z48, _cg48, _cgo_s48, _cgo_d48, _cgo_q48, _ex48

    # Clean subprocess `0-Triton` runtime quarantine (`sys.modules['triton'] = None` before `import torch`)
    _q_code48 = (
        "import importlib.abc, importlib.util, sys\n"
        "class _F(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, n, p=None, t=None):\n"
        "        if n.startswith('triton.'): raise ModuleNotFoundError(n)\n"
        "        return None\n"
        "sys.modules['triton'] = None\n"
        "sys.meta_path.insert(0, _F())\n"
        "assert importlib.util.find_spec('triton') is None\n"
        f"sys.path.insert(0, {REPO_ROOT!r})\n"
        "import torch, ray_attn\n"
        "q = (torch.randn(1, 256, 4, 128, device='cuda', dtype=torch.bfloat16) * 0.5).requires_grad_(True)\n"
        "ray_attn.ray_attention(q, q.detach(), q.detach(), grid_hw=(16, 16), dense_mode=True).sum().backward()\n"
        "w = torch.randn(128, 256, device='cuda', dtype=torch.bfloat16) * 0.1\n"
        "x = torch.randn(16, 256, device='cuda', dtype=torch.bfloat16) * 0.4\n"
        "lf = ray_attn.RayFP8Linear.from_float(w, granularity='blockwise', block_size=(128, 128))\n"
        "lc = ray_attn.RayConvRotLinear.from_float(w, convrot=True, convrot_groupsize=256)\n"
        "cmp = torch.compile(lf, backend='aot_eager', fullgraph=True)\n"
        "assert torch.isfinite(cmp(x)).all() and torch.isfinite(lc(x)).all()\n"
        "ray_attn.release_workspace()\n"
        "assert sys.modules.get('triton') is None\n"
        "print('NO_TRITON_OK')\n"
    )
    _env48 = os.environ.copy()
    _env48["PYTHONUTF8"] = "1"
    _env48["PYTHONIOENCODING"] = "utf-8"
    _pr48 = _subproc48.run(
        [sys.executable, "-c", _q_code48],
        env=_env48,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert _pr48.returncode == 0 and "NO_TRITON_OK" in _pr48.stdout, (
        f"0-Triton subprocess failed (rc={_pr48.returncode}):\n{_pr48.stdout}\n{_pr48.stderr}"
    )

    print(
        f"[48/52] Pure CUDA TORCH_LIBRARY & 0-Triton : "
        f"DequantDiff={_max_deq48:.1e} | QuantCos={_min_qcos48:.6f} | TWQDiff={_tw_qdiff48} | "
        f"CGDiff={_cg_diff48:.1e} | Subproc0Triton=PASS"
    )
    assert _max_deq48 == 0.0 and _min_qcos48 > 0.99995 and _cg_diff48 == 0.0

    # 49. Unified Host-Agnostic Quantization, Loader, LoRA, & VRAM API (`ray_attn/quant.py`)
    import ast as _ast49
    import gc as _gc49
    import shutil as _shutil49
    import tempfile as _tempfile49
    from ray_attn import (
        QUANTIZED_CHECKPOINT_FORMATS,
        QUANTIZE_TARGET_FORMATS,
        attach_lora,
        detach_lora,
        detect_quantized_checkpoint,
        load_quantized_dit,
        quantize_dit,
        release_model_vram,
        set_lora_strength,
    )

    assert "gguf" in QUANTIZED_CHECKPOINT_FORMATS and "fp8_e4m3fn_scaled" in QUANTIZED_CHECKPOINT_FORMATS
    assert "int8_convrot" in QUANTIZE_TARGET_FORMATS and "fp8_blockwise" in QUANTIZE_TARGET_FORMATS

    # AST check verifying `ray_attn/quant.py` has strictly `stdlib + torch` imports (`0` host-app / 3rd-party deps)
    _qp49 = os.path.join(REPO_ROOT, "ray_attn", "quant.py")
    _allow49 = set(sys.stdlib_module_names) | {"torch", "__future__", "ray_attn"}
    with open(_qp49, "r", encoding="utf-8") as _qfh49:
        _qtr49 = _ast49.parse(_qfh49.read(), filename=_qp49)
    for _nd49 in _ast49.walk(_qtr49):
        if isinstance(_nd49, _ast49.Import):
            for _al49 in _nd49.names:
                assert _al49.name.split(".")[0] in _allow49, f"Forbidden import {_al49.name!r} in quant.py"
        elif isinstance(_nd49, _ast49.ImportFrom) and _nd49.level == 0 and _nd49.module:
            assert _nd49.module.split(".")[0] in _allow49, f"Forbidden from-import {_nd49.module!r} in quant.py"

    class _Smoke49Standalone(torch.nn.Module):
        def __init__(self, dim: int = 256) -> None:
            super().__init__()
            self.stem = torch.nn.Linear(dim, dim, bias=True)
            self.stem_alias = self.stem
            self.rms = torch.nn.RMSNorm(dim, eps=1e-6)
            self.fc1 = torch.nn.Linear(dim, 2 * dim, bias=False)
            self.fc2 = torch.nn.Linear(2 * dim, dim, bias=True)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            h = self.rms(self.stem_alias(z))
            return h + self.fc2(F.silu(self.fc1(h))) * 0.25

    class _Smoke49WanFFN(torch.nn.Module):
        def __init__(self, hid: int) -> None:
            super().__init__()
            self.w1 = torch.nn.Linear(hid, 2 * hid, bias=False)
            self.w3 = torch.nn.Linear(hid, 2 * hid, bias=False)
            self.w2 = torch.nn.Linear(2 * hid, hid, bias=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(z)) * self.w3(z))

    class _Smoke49WanBlk(torch.nn.Module):
        def __init__(self, hid: int = 256, heads: int = 2) -> None:
            super().__init__()
            a1 = torch.nn.Module()
            a1.heads = heads
            a1.inner_dim = hid
            a1.to_q = torch.nn.Linear(hid, hid, bias=False)
            a1.to_k = torch.nn.Linear(hid, hid, bias=False)
            a1.to_v = torch.nn.Linear(hid, hid, bias=False)
            a1.norm_q = torch.nn.RMSNorm(hid, eps=1e-6)
            a1.norm_k = torch.nn.RMSNorm(hid, eps=1e-6)
            a1.to_out = torch.nn.ModuleList([torch.nn.Linear(hid, hid, bias=False), torch.nn.Identity()])

            def _orig_a(hs: torch.Tensor, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
                del encoder_hidden_states, attention_mask, rotary_emb
                bs, sq, _ = hs.shape
                qv = a1.norm_q(a1.to_q(hs)).view(bs, sq, heads, hid // heads)
                kv = a1.norm_k(a1.to_k(hs)).view(bs, sq, heads, hid // heads)
                vv = a1.to_v(hs).view(bs, sq, heads, hid // heads)
                ov = (
                    F.scaled_dot_product_attention(
                        qv.transpose(1, 2).float(), kv.transpose(1, 2).float(), vv.transpose(1, 2).float()
                    )
                    .transpose(1, 2)
                    .reshape(bs, sq, hid)
                    .to(hs.dtype)
                )
                return a1.to_out[1](a1.to_out[0](ov))

            a1.forward = _orig_a
            self.attn1 = a1
            self.ffn = _Smoke49WanFFN(hid)

        def forward(self, hs: torch.Tensor) -> torch.Tensor:
            hs = hs + self.attn1(hs) * 0.5
            return hs + self.ffn(hs) * 0.5

    class _Smoke49WanDiT(torch.nn.Module):
        def __init__(self, hid: int = 256, heads: int = 2, n_blk: int = 2) -> None:
            super().__init__()
            self.patch_size = (1, 2, 2)
            self.patch_embedding = torch.nn.Conv3d(16, hid, kernel_size=(1, 2, 2), stride=(1, 2, 2))
            self.blocks = torch.nn.ModuleList([_Smoke49WanBlk(hid, heads) for _ in range(n_blk)])

        def forward(self, x5: torch.Tensor) -> torch.Tensor:
            h = self.patch_embedding(x5).flatten(2).transpose(1, 2).contiguous()
            for b in self.blocks:
                h = b(h)
            return h

    torch.manual_seed(1420)
    _td49 = _tempfile49.mkdtemp(prefix="ray_smoke49_")
    try:
        # 49A. Standalone `nn.Module` in-place `quantize_dit` + magic-byte `.bin` GGUF auto-detect (`attention_installed == False`)
        _st49 = _Smoke49Standalone(256).to("cuda", dtype=torch.bfloat16).eval()
        with torch.no_grad():
            for _n49, _p49 in _st49.named_parameters():
                _p49.fill_(1.0) if "rms" in _n49 else _p49.normal_(0.0, 0.04 if _p49.ndim >= 2 else 0.01)
            _xst49 = torch.randn(2, 32, 256, device="cuda", dtype=torch.bfloat16) * 0.5
            _yst_ref49 = _st49(_xst49).clone()

        _p_bin49 = os.path.join(_td49, "standalone_magic.bin")
        quantize_dit(_st49, _p_bin49, format="gguf", config={"dim": 256})
        _info_bin49 = detect_quantized_checkpoint(_p_bin49)
        assert _info_bin49.format == "gguf" and _info_bin49.dialect == "Q8_0" and _info_bin49.family == "custom"
        _st_ld49, _st_rp49 = load_quantized_dit(_p_bin49, _Smoke49Standalone, return_report=True)
        assert _st_rp49.attention_installed is False and (_st_ld49.stem is _st_ld49.stem_alias)
        quantize_dit(_st49, format="fp8_e4m3fn_scaled", install_attention="auto")
        assert _st49.stem is _st49.stem_alias
        with torch.no_grad():
            _st_cos49 = min(_cos_sim(_st_ld49(_xst49), _yst_ref49), _cos_sim(_st49(_xst49), _yst_ref49))
        release_model_vram(_st_ld49, release_engine_workspace=False)
        release_model_vram(_st49, release_engine_workspace=False)
        del _st_ld49, _st49, _xst49, _yst_ref49
        os.remove(_p_bin49)

        # 49B. All-4-format `quantize_dit -> detect_quantized_checkpoint -> load_quantized_dit -> attach_lora / detach_lora
        #      -> num_resident_blocks=1 -> 1G/0B compile -> CUDAGraph -> release_model_vram (0 B leak)`!
        _wsrc49 = _Smoke49WanDiT(256, 2, 2).to("cuda", dtype=torch.bfloat16).eval()
        with torch.no_grad():
            for _n49, _p49 in _wsrc49.named_parameters():
                _p49.fill_(1.0) if "norm" in _n49 else _p49.normal_(0.0, 0.04)
            _x5_49 = torch.randn(1, 16, 2, 8, 8, device="cuda", dtype=torch.bfloat16) * 0.4
            _y_wref49 = _wsrc49(_x5_49).clone()

        _lora49 = {
            "blocks.0.attn1.to_q.lora_down.weight": torch.randn(8, 256, dtype=torch.bfloat16) * 0.08,
            "blocks.0.attn1.to_q.lora_up.weight": torch.randn(256, 8, dtype=torch.bfloat16) * 0.10,
            "blocks.1.ffn.w1.lora_down.weight": torch.randn(8, 256, dtype=torch.bfloat16) * 0.08,
            "blocks.1.ffn.w1.lora_up.weight": torch.randn(512, 8, dtype=torch.bfloat16) * 0.10,
        }

        _min_qcos49 = _st_cos49
        _max_lres49 = 0
        _max_pref49 = 0.0
        _max_cg49 = 0.0
        _max_leak49 = 0
        _det_ok49 = 0

        for _fmt49, _ext49, _exp_f49, _exp_d49 in (
            ("gguf", "gguf", "gguf", "Q8_0"),
            ("int8_convrot", "safetensors", "int8_convrot", "convrot"),
            ("fp8_e4m3fn", "safetensors", "fp8_e4m3fn", "unscaled"),
            ("fp8_e4m3fn_scaled", "safetensors", "fp8_e4m3fn_scaled", "comfy_scaled"),
        ):
            _ck49 = os.path.join(_td49, f"w49_{_fmt49}.{_ext49}")
            quantize_dit(_wsrc49, _ck49, format=_fmt49, config={"_class_name": "WanTransformer3DModel"})
            _inf49 = detect_quantized_checkpoint(_ck49)
            assert _inf49.format == _exp_f49 and _inf49.dialect == _exp_d49
            _det_ok49 += 1

            _m49, _rp49 = load_quantized_dit(
                _ck49, lambda: _Smoke49WanDiT(256, 2, 2), preset="Dense", return_report=True
            )
            assert _rp49.attention_installed is True and _rp49.family == "wan"
            with torch.no_grad():
                _yb49 = _m49(_x5_49).clone()
                _min_qcos49 = min(_min_qcos49, _cos_sim(_yb49, _y_wref49))
            _yl49 = torch.empty_like(_yb49)

            _gc49.collect()
            torch.cuda.synchronize()
            _vp_lora49 = torch.cuda.memory_allocated()
            _act49 = attach_lora(_m49, _lora49, strength=0.85)
            assert not _act49.unmatched_keys  # type: ignore[union-attr]
            with torch.no_grad():
                _yl49.copy_(_m49(_x5_49))
            assert float((_yl49 - _yb49).abs().max().item()) > 1e-3
            set_lora_strength(_m49, 0.0)
            with torch.no_grad():
                assert float((_m49(_x5_49) - _yb49).abs().max().item()) == 0.0
            detach_lora(_m49)
            del _act49
            _gc49.collect()
            torch.cuda.synchronize()
            _max_lres49 = max(_max_lres49, max(0, torch.cuda.memory_allocated() - _vp_lora49))
            with torch.no_grad():
                assert float((_m49(_x5_49) - _yb49).abs().max().item()) == 0.0

            if _fmt49 == "fp8_e4m3fn_scaled":
                # Verify offloaded `num_resident_blocks=1` + `1G/0B` Dynamo + `CUDAGraph`!
                _moff49, _roff49 = load_quantized_dit(
                    _ck49,
                    lambda: _Smoke49WanDiT(256, 2, 2),
                    preset="Dense",
                    num_resident_blocks=1,
                    return_report=True,
                )
                assert _roff49.resident_blocks == 1 and _roff49.offloaded_blocks == 1
                with torch.no_grad():
                    _max_pref49 = max(_max_pref49, float((_moff49(_x5_49) - _yb49).abs().max().item()))
                release_model_vram(_moff49, release_engine_workspace=False)
                del _moff49

                with torch.no_grad():
                    torch._dynamo.reset()
                    _ex49 = torch._dynamo.explain(_m49)(_x5_49)
                    assert _ex49.graph_count == 1 and _ex49.graph_break_count == 0
                    del _ex49
                    torch._dynamo.reset()

                    _sx49 = _x5_49.clone()
                    _pl49 = torch.cuda.graph_pool_handle()
                    _stm49 = torch.cuda.Stream()
                    _stm49.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(_stm49):
                        for _ in range(2):
                            _ = _m49(_sx49)
                    torch.cuda.current_stream().wait_stream(_stm49)
                    _cg49 = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(_cg49, pool=_pl49, stream=_stm49):
                        _cgy49 = _m49(_sx49)
                    _sx49.mul_(0.85)
                    _cg49.replay()
                    torch.cuda.synchronize()
                    _max_cg49 = float((_cgy49.float() - _m49(_sx49).float()).abs().max().item())
                    del _cg49, _cgy49, _sx49

            release_model_vram(_m49, release_engine_workspace=False)
            del _m49, _yb49, _yl49
            _gc49.collect()
            torch.cuda.synchronize()

            _vp_lk49 = torch.cuda.memory_allocated()
            _mlk49 = load_quantized_dit(_ck49, lambda: _Smoke49WanDiT(256, 2, 2), preset="Dense")
            with torch.no_grad():
                _ = _mlk49(_x5_49)
            release_model_vram(_mlk49, release_engine_workspace=False)
            del _mlk49
            _gc49.collect()
            torch.cuda.synchronize()
            _max_leak49 = max(_max_leak49, max(0, torch.cuda.memory_allocated() - _vp_lk49))
            os.remove(_ck49)

        del _wsrc49, _x5_49, _y_wref49
    finally:
        _shutil49.rmtree(_td49, ignore_errors=True)

    print(
        f"[49/52] Unified Quant & LoRA API (quant.py) : "
        f"Formats={_det_ok49}/4 (MinCos={_min_qcos49:.6f}) | LoRARes={_max_lres49}B | "
        f"PrefDiff={_max_pref49:.1e} | CGDiff={_max_cg49:.1e} | Leak={_max_leak49}B"
    )
    assert (
        _det_ok49 == 4
        and _min_qcos49 > 0.9990
        and _max_lres49 == 0
        and _max_pref49 == 0.0
        and _max_cg49 == 0.0
        and _max_leak49 == 0
    )

    # 50. Portable Toolchain Discovery & Zero Host-Workspace Coupling Gate
    import re as _re50
    import ray_attn._ops as _rops50

    assert not [fn for fn in dir(_rops50) if fn.startswith("_find_portable")]
    _sdirs50 = _rops50._python_script_dirs()
    assert isinstance(_sdirs50, list) and len(_sdirs50) >= 1
    _ch50 = _rops50._resolve_cuda_home()
    assert _ch50 is None or os.path.isdir(_ch50)

    # Full repository text scan for forbidden host-workspace variables, drive paths, & parent climbs above REPO_ROOT
    _rx_list50 = [
        ("host_env", _re50.compile(r"\b[A]RTHA_[A-Z0-9_]*")),
        (
            "host_ident",
            _re50.compile(
                r"(?<![A-Za-z0-9_])[w]ui(?![A-Za-z0-9_])"
                r"|\b[S]TUDIO_(?:ROOT|WUI)\b"
                r"|\b[s]tudio_(?:root|models)\b"
                r"|\b[n]vcuda\b"
                r"|\b[v]cmsvc\b"
            ),
        ),
        (
            "drive_path",
            _re50.compile(
                r"(?<![A-Za-z0-9_])[A-Za-z][:]\\[A-Za-z0-9_.\-]"
                r"|(?<![A-Za-z0-9_/:])[A-Za-z][:]/[A-Za-z0-9_.\-]"
            ),
        ),
        (
            "parent_climb",
            _re50.compile(
                r"(?:[.]\.[/\\]){3,}"
                r"|(?:\"[.]\.\"\s*,\s*){2,}\"[.]\.\""
                r"|REPO_(?:ROOT|DIR)\s*,\s*\"[.]\.\""
            ),
        ),
    ]
    _skip_dirs50 = {
        ".git",
        "__pycache__",
        "_bin",
        "_build",
        "build",
        "dev",
        "dist",
        "outputs",
        "models",
        "ray_attn.egg-info",
    }
    _text_exts50 = (".py", ".cpp", ".cu", ".cuh", ".h", ".ps1", ".sh", ".bat", ".yml", ".yaml", ".toml", ".md")
    _scanned50 = 0
    _violations50 = []
    for _rt50, _drs50, _fls50 in os.walk(REPO_ROOT):
        _drs50[:] = [d for d in _drs50 if d not in _skip_dirs50 and not d.endswith(".egg-info")]
        for _fn50 in sorted(_fls50):
            if not _fn50.lower().endswith(_text_exts50):
                continue
            _fp50 = os.path.join(_rt50, _fn50)
            _rel50 = os.path.relpath(_fp50, REPO_ROOT).replace("\\", "/")
            _scanned50 += 1
            with open(_fp50, "r", encoding="utf-8", errors="replace") as _fh50:
                for _lno50, _ln50 in enumerate(_fh50, start=1):
                    for _tag50, _rx50 in _rx_list50:
                        _m50 = _rx50.search(_ln50)
                        if _m50 is not None:
                            _violations50.append(f"{_rel50}:{_lno50} [{_tag50}] -> {_m50.group(0)!r}")

    print(
        f"[50/52] Toolchain Discovery & Zero Host Coupling    : "
        f"ScannedFiles={_scanned50} | CouplingHits={len(_violations50)}"
    )
    assert _scanned50 >= 25 and len(_violations50) == 0, (
        "Host-workspace coupling violations detected:\n  " + "\n  ".join(_violations50[:25])
    )

    # 51. Python 3.10+ AST `stdlib + torch` Purity & Packaging Hygiene Gate (`scripts/audit_standalone.py`)
    _rep51 = _run_standalone_hygiene_gate()
    print(
        f"[51/52] Standalone AST & Hygiene Audit        : "
        f"PyAST={_rep51['ast_checked_files']} | Deps={_rep51['dependencies']} | "
        f"CUDAHdrs={_rep51['cuda_checked_files']} | Violations={len(_rep51['violations'])}"
    )
    assert _rep51["ok"] and int(_rep51["ast_checked_files"]) >= 28

    # 52. Self-Contained `--no-deps` Synthetic All-Format + LoRA Round-Trip Gate
    import subprocess as _subproc52

    _rt52 = _run_synthetic_all_format_roundtrip(use_cuda=True)
    _q_env52 = os.environ.copy()
    _q_env52["PYTHONUTF8"] = "1"
    _q_env52["PYTHONIOENCODING"] = "utf-8"
    _q_cmd52 = [sys.executable, os.path.abspath(__file__), "--roundtrip-only", "--no-deps-quarantine"]
    if "--from-installed-wheel" in sys.argv:
        _q_cmd52.append("--from-installed-wheel")
    _q_pr52 = _subproc52.run(
        _q_cmd52,
        env=_q_env52,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert _q_pr52.returncode == 0 and "ROUNDTRIP_QUARANTINE_OK" in _q_pr52.stdout, (
        f"--no-deps quarantined round-trip subprocess failed (rc={_q_pr52.returncode}):\n"
        f"{_q_pr52.stdout}\n{_q_pr52.stderr}"
    )
    print(
        f"[52/52] --no-deps Synthetic 5-Format Round-Trip: "
        f"Formats={_rt52['formats_tested']}/5 | MinFwdCos={_rt52['min_fwd_cos']:.6f} | "
        f"MinCompCos={_rt52['min_comp_cos']:.6f} | CGDiff={_rt52['max_cg_diff']:.1e} | "
        f"LoRARes={_rt52['max_lora_res']}B | Leak={_rt52['max_vram_leak']}B | NoDeps=PASS"
    )

    release_workspace()
    print("==========================================================================")
    print("ALL STANDALONE RAY_ATTN SMOKE TESTS PASSED!")
    print("==========================================================================")


def _run_standalone_hygiene_gate() -> dict:
    audit_path = os.path.join(REPO_ROOT, "scripts", "audit_standalone.py")
    assert os.path.isfile(audit_path), f"Missing {audit_path}"
    spec = importlib.util.spec_from_file_location("_ray_smoke_audit51", audit_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rep = mod.run_standalone_audit(REPO_ROOT)
    assert rep["ok"], "Standalone audit failed:\n  " + "\n  ".join(rep["violations"][:25])
    return rep


def _run_synthetic_all_format_roundtrip(*, use_cuda: bool, compile_backend=None) -> dict:
    """Self-contained synthetic round-trip gate across `.gguf`, `ConvRot .safetensors`, `fp8_e4m3fn.safetensors`,
    `fp8_e4m3fn_scaled.safetensors` (`comfy_scaled` & `128x128 blockwise`), and `.safetensors` `LoRA`:
    `load_quantized_dit -> Ray Fwd/Bwd (.backward()) -> torch.compile(fullgraph=True) -> CUDAGraph -> 0.000 MiB`."""
    import gc
    import shutil
    import tempfile
    from ray_attn import (
        attach_lora,
        detect_quantized_checkpoint,
        detach_lora,
        load_quantized_dit,
        quantize_dit,
        release_model_vram,
        write_safetensors_file,
    )

    if "--no-deps-quarantine" in sys.argv:
        for _hidden_pkg in ("safetensors", "gguf", "accelerate", "numpy", "triton", "comfy_kitchen"):
            assert importlib.util.find_spec(_hidden_pkg) is None, f"{_hidden_pkg} leaked past --no-deps quarantine!"

    torch._dynamo.config.disable = False
    dev = torch.device("cuda" if use_cuda else "cpu")
    dt = torch.bfloat16

    class _MiniRTWanFFN(torch.nn.Module):
        def __init__(self, hid: int) -> None:
            super().__init__()
            self.w1 = torch.nn.Linear(hid, 2 * hid, bias=False)
            self.w3 = torch.nn.Linear(hid, 2 * hid, bias=False)
            self.w2 = torch.nn.Linear(2 * hid, hid, bias=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(z)) * self.w3(z))

    class _MiniRTWanBlk(torch.nn.Module):
        def __init__(self, hid: int = 256, heads: int = 2) -> None:
            super().__init__()
            a1 = torch.nn.Module()
            a1.heads = heads
            a1.inner_dim = hid
            a1.to_q = torch.nn.Linear(hid, hid, bias=False)
            a1.to_k = torch.nn.Linear(hid, hid, bias=False)
            a1.to_v = torch.nn.Linear(hid, hid, bias=False)
            a1.norm_q = torch.nn.RMSNorm(hid, eps=1e-6)
            a1.norm_k = torch.nn.RMSNorm(hid, eps=1e-6)
            a1.to_out = torch.nn.ModuleList([torch.nn.Linear(hid, hid, bias=False), torch.nn.Identity()])

            def _orig_attn(hs: torch.Tensor, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
                del encoder_hidden_states, attention_mask, rotary_emb
                bs, sq, _ = hs.shape
                qv = a1.norm_q(a1.to_q(hs)).view(bs, sq, heads, hid // heads)
                kv = a1.norm_k(a1.to_k(hs)).view(bs, sq, heads, hid // heads)
                vv = a1.to_v(hs).view(bs, sq, heads, hid // heads)
                ov = (
                    F.scaled_dot_product_attention(
                        qv.transpose(1, 2).float(), kv.transpose(1, 2).float(), vv.transpose(1, 2).float()
                    )
                    .transpose(1, 2)
                    .reshape(bs, sq, hid)
                    .to(hs.dtype)
                )
                return a1.to_out[1](a1.to_out[0](ov))

            a1.forward = _orig_attn
            self.attn1 = a1
            self.ffn = _MiniRTWanFFN(hid)

        def forward(self, hs: torch.Tensor) -> torch.Tensor:
            hs = hs + self.attn1(hs) * 0.5
            return hs + self.ffn(hs) * 0.5

    class _MiniRTWanDiT(torch.nn.Module):
        def __init__(self, hid: int = 256, heads: int = 2, n_blk: int = 2) -> None:
            super().__init__()
            self.patch_size = (1, 2, 2)
            self.patch_embedding = torch.nn.Conv3d(16, hid, kernel_size=(1, 2, 2), stride=(1, 2, 2))
            self.blocks = torch.nn.ModuleList([_MiniRTWanBlk(hid, heads) for _ in range(n_blk)])

        def forward(self, x5: torch.Tensor) -> torch.Tensor:
            h = self.patch_embedding(x5).flatten(2).transpose(1, 2).contiguous()
            for b in self.blocks:
                h = b(h)
            return h

    torch.manual_seed(1440)
    td_rt = tempfile.mkdtemp(prefix="ray_smoke52_")
    try:
        src_dit = _MiniRTWanDiT(256, 2, 2).to(device=dev, dtype=dt).eval()
        with torch.no_grad():
            for nm, p in src_dit.named_parameters():
                if "norm" in nm:
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, 0.04)
            # `2 x 8 x 8` patches -> `S = 128` (`>= 64` so `install_wan_attention` executes `Ray` 3D-Brick MMA & Bwd)
            x_base = torch.randn(1, 16, 2, 16, 16, device=dev, dtype=dt) * 0.35
            y_ref = src_dit(x_base).clone()

        lora_path = os.path.join(td_rt, "tiny_lora.safetensors")
        write_safetensors_file(
            lora_path,
            {
                "blocks.0.attn1.to_q.lora_down.weight": (torch.randn(8, 256, dtype=dt) * 0.06).contiguous(),
                "blocks.0.attn1.to_q.lora_up.weight": (torch.randn(256, 8, dtype=dt) * 0.08).contiguous(),
                "blocks.0.attn1.to_out.0.lora_down.weight": (torch.randn(8, 256, dtype=dt) * 0.06).contiguous(),
                "blocks.0.attn1.to_out.0.lora_up.weight": (torch.randn(256, 8, dtype=dt) * 0.08).contiguous(),
                "blocks.1.ffn.w1.lora_down.weight": (torch.randn(8, 256, dtype=dt) * 0.06).contiguous(),
                "blocks.1.ffn.w1.lora_up.weight": (torch.randn(512, 8, dtype=dt) * 0.08).contiguous(),
            },
        )

        formats = (
            ("gguf", "gguf", "gguf", "Q8_0"),
            ("int8_convrot", "safetensors", "int8_convrot", "convrot"),
            ("fp8_e4m3fn", "safetensors", "fp8_e4m3fn", "unscaled"),
            ("fp8_e4m3fn_scaled", "safetensors", "fp8_e4m3fn_scaled", "comfy_scaled"),
            ("fp8_blockwise", "safetensors", "fp8_e4m3fn_scaled", "blockwise"),
        )

        min_fwd_cos = 1.0
        min_comp_cos = 1.0
        max_cg_diff = 0.0
        max_lora_res = 0
        max_vram_leak = 0
        tested_count = 0

        for q_fmt, ext, exp_fmt, exp_dial in formats:
            ckpt_p = os.path.join(td_rt, f"mini_{q_fmt}.{ext}")
            quantize_dit(src_dit, ckpt_p, format=q_fmt, config={"_class_name": "WanTransformer3DModel"})
            det = detect_quantized_checkpoint(ckpt_p)
            assert det.format == exp_fmt and det.dialect == exp_dial, f"Mismatch for {q_fmt}: {det}"

            m, rep = load_quantized_dit(
                ckpt_p,
                lambda: _MiniRTWanDiT(256, 2, 2),
                device=dev,
                compute_dtype=dt,
                preset="Dense",
                install_attention=use_cuda,
                return_report=True,
            )
            if use_cuda:
                assert rep.attention_installed is True and rep.family == "wan"

            with torch.no_grad():
                y_base = m(x_base).clone()
                min_fwd_cos = min(min_fwd_cos, _cos_sim(y_base, y_ref))

            # Warm format-specific backward workspace before snapping `vram_pre_lora`
            xg_warm = x_base.detach().clone().requires_grad_(True)
            m(xg_warm).float().pow(2).mean().backward()
            for _pw in m.parameters():
                _pw.grad = None
            _pw = None
            del xg_warm

            y_lora_buf = torch.empty_like(y_base)
            gc.collect()
            if use_cuda:
                torch.cuda.synchronize()
                vram_pre_lora = torch.cuda.memory_allocated(dev)
            else:
                vram_pre_lora = 0

            act_lora = attach_lora(m, lora_path, strength=0.9)
            assert not act_lora.unmatched_keys  # type: ignore[union-attr]
            with torch.no_grad():
                y_lora_buf.copy_(m(x_base))
            assert float((y_lora_buf - y_base).abs().max().item()) > 1e-3

            # Differentiable Forward + `.backward()` through `Ray` Fwd/Bwd + Quantized Base + `BF16` LoRA
            lora_tensors = []
            for _mod in m.modules():
                for _ad in getattr(_mod, "_lora_adapters", ()):
                    _ad.lora_a.requires_grad_(True)
                    _ad.lora_b.requires_grad_(True)
                    lora_tensors.extend((_ad.lora_a, _ad.lora_b))
            _ad = None
            _mod = None
            assert len(lora_tensors) == 6, f"Expected 6 LoRA tensors, got {len(lora_tensors)}"

            x_grad = x_base.detach().clone().requires_grad_(True)
            out_bwd = m(x_grad)
            loss = out_bwd.float().pow(2).mean()
            loss.backward()
            assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all() and float(x_grad.grad.norm().item()) > 0.0
            for _lt in lora_tensors:
                assert _lt.grad is not None and torch.isfinite(_lt.grad).all() and float(_lt.grad.norm().item()) > 0.0
                _lt.grad = None
                _lt.requires_grad_(False)
            _lt = None
            for _p in m.parameters():
                _p.grad = None
            _p = None
            del x_grad, out_bwd, loss, lora_tensors

            detach_lora(m)
            del act_lora
            gc.collect()
            if use_cuda:
                torch.cuda.synchronize()
                max_lora_res = max(max_lora_res, max(0, torch.cuda.memory_allocated(dev) - vram_pre_lora))
            with torch.no_grad():
                assert float((m(x_base) - y_base).abs().max().item()) == 0.0

            # `torch.compile(fullgraph=True)` (`1G/0B` graph breaks)
            with torch.no_grad():
                torch._dynamo.reset()
                exp = torch._dynamo.explain(m)(x_base)
                assert exp.graph_count == 1 and exp.graph_break_count == 0
                eff_backend = compile_backend or (
                    "inductor" if (use_cuda and importlib.util.find_spec("triton") is not None) else "aot_eager"
                )
                if not use_cuda and compile_backend is None:
                    eff_backend = "aot_eager"
                comp_m = torch.compile(m, backend=eff_backend, fullgraph=True)
                y_comp = comp_m(x_base)
                min_comp_cos = min(min_comp_cos, _cos_sim(y_comp, y_base))
                del comp_m, y_comp, exp
                torch._dynamo.reset()

            # Private-pool `CUDAGraph` capture & mutated replay (`MaxDiff == 0.0`) on CUDA
            if use_cuda:
                with torch.no_grad():
                    sx = x_base.clone()
                    pool = torch.cuda.graph_pool_handle()
                    s_cap = torch.cuda.Stream()
                    s_cap.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s_cap):
                        for _ in range(2):
                            _ = m(sx)
                    torch.cuda.current_stream().wait_stream(s_cap)
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg, pool=pool, stream=s_cap):
                        sy = m(sx)
                    sx.mul_(0.82)
                    cg.replay()
                    torch.cuda.synchronize()
                    max_cg_diff = max(max_cg_diff, float((sy.float() - m(sx).float()).abs().max().item()))
                    del cg, sy, sx, pool, s_cap

            del y_base, y_lora_buf
            release_model_vram(m, release_engine_workspace=True)
            del m
            gc.collect()
            if use_cuda:
                torch.cuda.synchronize()
                vram_before_lk = torch.cuda.memory_allocated(dev)
                m_lk = load_quantized_dit(
                    ckpt_p,
                    lambda: _MiniRTWanDiT(256, 2, 2),
                    device=dev,
                    compute_dtype=dt,
                    preset="Dense",
                    install_attention=True,
                )
                act_lk = attach_lora(m_lk, lora_path, strength=0.5)
                xg_lk = x_base.detach().clone().requires_grad_(True)
                m_lk(xg_lk).float().pow(2).mean().backward()
                del xg_lk, act_lk
                release_model_vram(m_lk, release_engine_workspace=True)
                del m_lk
                gc.collect()
                torch.cuda.synchronize()
                max_vram_leak = max(max_vram_leak, max(0, torch.cuda.memory_allocated(dev) - vram_before_lk))

            os.remove(ckpt_p)
            tested_count += 1

        del src_dit, x_base, y_ref
        release_workspace()
        gc.collect()
        if use_cuda:
            torch.cuda.synchronize()

        res = {
            "formats_tested": tested_count,
            "min_fwd_cos": min_fwd_cos,
            "min_comp_cos": min_comp_cos,
            "max_cg_diff": max_cg_diff,
            "max_lora_res": max_lora_res,
            "max_vram_leak": max_vram_leak,
        }
        assert (
            tested_count == 5
            and min_fwd_cos > 0.9990
            and min_comp_cos > 0.9999
            and max_cg_diff == 0.0
            and max_lora_res == 0
            and max_vram_leak == 0
        ), f"Synthetic round-trip failed: {res}"
        return res
    finally:
        shutil.rmtree(td_rt, ignore_errors=True)


def _run_ci_auto() -> None:
    if "--from-installed-wheel" in sys.argv:
        pkg_file = os.path.normcase(os.path.abspath(ray_attn.__file__))
        repo_pkg = os.path.normcase(os.path.abspath(os.path.join(REPO_ROOT, "ray_attn")))
        assert not pkg_file.startswith(repo_pkg), f"Expected installed wheel import, got repo path {ray_attn.__file__}"
        if importlib.util.find_spec("ray_attn._C") is not None:
            importlib.import_module("ray_attn._C")
            for req_op in (
                "ray_attn_nhd_forward",
                "fp8_dequant_weight",
                "fp8_quant_weight",
                "convrot_quant_tensorwise_int8",
            ):
                assert hasattr(torch.ops._ray_attn_c, req_op), f"Missing C++ op torch.ops._ray_attn_c.{req_op}"

    if is_available():
        main()
        return

    print("==========================================================================")
    print(f"Ray Attention v{ray_attn.__version__} — Headless CPU --no-deps CI Smoke Suite")
    print("==========================================================================")
    rep51 = _run_standalone_hygiene_gate()
    print(
        f"[CPU 1/3] Standalone AST & Hygiene Audit   : "
        f"PyAST={rep51['ast_checked_files']} | Deps={rep51['dependencies']} | Violations=0"
    )

    s_moss = RayStepScheduler.for_moss()
    s_wan = RayStepScheduler.for_wan(30)
    s_ltx = RayStepScheduler.for_ltx(48)
    s_mm = RayStepScheduler.for_minimaxh3(50)
    assert (
        s_moss.resolve_2d(24, 0.80, 260, 16384).dense_mode
        and s_wan.resolve_3d(0, 0.95, 21, 32760).dense_mode
        and s_ltx.resolve_3d(0, 0.95, 17, 16384).dense_mode
        and s_mm.resolve_3d(0, 0.95, 31, 37758).dense_mode
    )
    print("[CPU 2/3] RayStepScheduler 2D/3D Trajectories: PASS")

    rt_cpu = _run_synthetic_all_format_roundtrip(use_cuda=False, compile_backend="aot_eager")
    print(
        f"[CPU 3/3] --no-deps 5-Format + LoRA Round-Trip: "
        f"Formats={rt_cpu['formats_tested']}/5 | MinFwdCos={rt_cpu['min_fwd_cos']:.6f} | "
        f"MinCompCos={rt_cpu['min_comp_cos']:.6f} | Bwd+Compile+Release=PASS"
    )
    print("==========================================================================")
    print("ALL HEADLESS CPU --NO-DEPS CI SMOKE GATES PASSED!")
    print("==========================================================================")


if __name__ == "__main__":
    if "--roundtrip-only" in sys.argv:
        _res_q = _run_synthetic_all_format_roundtrip(use_cuda=is_available(), compile_backend="aot_eager")
        print(f"ROUNDTRIP_QUARANTINE_OK {json.dumps(_res_q)}")
    elif "--ci-auto" in sys.argv:
        _run_ci_auto()
    else:
        main()
