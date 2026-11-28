"""
Native Zero-Dependency `INT8 ConvRot` (`W8A8` Kronecker Regular Hadamard) Runtime (`ray_attn/convrot.py`).

Implements:
  1. Pure-CUDA (`0` `<ATen/...>` headers in `.cu`, `0 B` spills) 1-pass Kronecker-`H_4_reg`
     online activation quantizer (`quantize_convrot_activation`: `G in {4, 16, 32, 64, 128, 256}`
     plus unrotated `convrot=False` row-wise INT8) bit-compatible with `TensorWiseINT8Layout`.
  2. Hardware `W8A8 -> INT32` Tensor-Core GEMM (`torch._int_mm` across `SM80`, `SM89`, `SM90`,
     `SM100a`, and `SM120a` `976+ TOPS`) + vectorized 1-pass `(x_scale * weight_scale) * acc + bias`
     epilogue, paired with a zero-padding `__dp4a` CUDA fast path for `M <= 16` / unaligned `(N, K)`.
  3. On-GPU offline weight quantizer (`quantize_convrot_weight`) emitting `.weight`, `.weight_scale`,
     and `.comfy_quant` UTF-8 JSON byte tensors (`0` external `comfy_kitchen` / `safetensors` / `numpy` deps).
  4. `RayConvRotLinear` module & `ConvRotPreQuantizedInput` shared sub-block pre-quantizer.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from dataclasses import dataclass, field
import gc
import inspect
import json
import math
import mmap
import os
import struct
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import custom_ops
from ._ops import get_ray_ops
from ._safetensors import (
    RaySafetensorsReader,
    SafetensorsTensorInfo,
    _SAFETENSORS_DTYPE_TO_TORCH,
    _TORCH_DTYPE_TO_SAFETENSORS,
    _discover_safetensors_target,
    _frombuffer_u8_silent,
    _instantiate_dit_on_meta,
    _materialize_meta_computed_buffers,
    write_safetensors_file,
)

CONVROT_FORMAT_TAG: str = "int8_tensorwise"
CONVROT_SUPPORTED_GROUPSIZES: Tuple[int, ...] = (4, 16, 32, 64, 128, 256)
CONVROT_SCALE_MIN: float = 1.0e-30
CONVROT_DIT_FAMILIES: Tuple[str, ...] = (
    "flux",
    "flux2",
    "sd3",
    "wan",
    "hunyuan_video",
    "minimax_h3",
    "ltxv",
    "zimage",
    "cogvideox",
    "qwen_image",
    "krea",
    "moss",
)

_OUT_DTYPE_TO_CODE: Dict[torch.dtype, int] = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}

_HADAMARD_CPU_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def _effective_cuda_cc(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    if not torch.compiler.is_compiling():
        try:
            override = int(get_ray_ops().get_arch_dispatch_override())
            if override > 0:
                return override
        except Exception:
            pass
    maj, minr = torch.cuda.get_device_capability(device)
    return maj * 10 + minr


def build_regular_hadamard(
    group_size: int,
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Builds the orthonormal Regular Hadamard matrix `R_G` (`R_G == R_G.T`, `R_G @ R_G == I_G`).

    Matches `TensorWiseINT8Layout`'s exact `4x4` Regular Hadamard Kronecker basis for
    powers of 4 (`4, 16, 64, 256`) and extends cleanly via `R_2 (x) R_{G/2}` for `32` & `128`.
    """
    gs = int(group_size)
    if gs not in CONVROT_SUPPORTED_GROUPSIZES:
        raise ValueError(
            f"Unsupported convrot_groupsize={group_size} (expected one of {CONVROT_SUPPORTED_GROUPSIZES})"
        )
    dev = torch.device(device)
    key = (gs, str(dev), dtype)
    cached = _HADAMARD_CPU_CACHE.get(key)
    if cached is not None:
        return cached

    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=dev,
    ) * 0.5

    if gs in (4, 16, 64, 256):
        mat = h4
        cur = 4
        while cur < gs:
            mat = torch.kron(mat, h4)
            cur *= 4
    else:
        # `gs in (32, 128)`: `R_2 (x) R_{gs // 2}` (symmetric & involutory)
        sub = build_regular_hadamard(gs // 2, device=dev, dtype=torch.float32)
        r2 = torch.tensor(
            [[1.0, 1.0], [1.0, -1.0]],
            dtype=torch.float32,
            device=dev,
        ) * (1.0 / math.sqrt(2.0))
        mat = torch.kron(r2, sub)

    out = mat.to(dtype=dtype).contiguous()
    if dev.type == "cpu":
        _HADAMARD_CPU_CACHE[key] = out
    return out


def make_comfy_quant_bytes(
    convrot: bool = True,
    convrot_groupsize: int = 256,
) -> torch.Tensor:
    """Encodes a `.comfy_quant` 1D `torch.uint8` UTF-8 JSON descriptor matching `TensorWiseINT8Layout`."""
    payload: Dict[str, Any] = {"format": CONVROT_FORMAT_TAG}
    if convrot:
        gs = int(convrot_groupsize)
        if gs not in CONVROT_SUPPORTED_GROUPSIZES:
            raise ValueError(
                f"Unsupported convrot_groupsize={convrot_groupsize} (expected {CONVROT_SUPPORTED_GROUPSIZES})"
            )
        payload["convrot"] = True
        payload["convrot_groupsize"] = gs
    raw = json.dumps(payload).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def parse_comfy_quant_bytes(
    comfy_quant: Union[torch.Tensor, bytes, bytearray, memoryview, str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Decodes a `.comfy_quant` `uint8` tensor / bytes / JSON string into normalized metadata."""
    if isinstance(comfy_quant, Mapping):
        obj = dict(comfy_quant)
    elif isinstance(comfy_quant, str):
        obj = json.loads(comfy_quant)
    else:
        if isinstance(comfy_quant, torch.Tensor):
            raw_b = bytes(comfy_quant.detach().to(device="cpu", dtype=torch.uint8).reshape(-1).tolist())
        else:
            raw_b = bytes(comfy_quant)
        obj = json.loads(raw_b.decode("utf-8"))

    # Handle nested `{"format": "int8_tensorwise", "params": {"convrot": true, ...}}` header style too
    params_sub = obj.get("params")
    if isinstance(params_sub, Mapping):
        merged = dict(obj)
        for k, v in params_sub.items():
            merged.setdefault(k, v)
        obj = merged

    fmt = str(obj.get("format", CONVROT_FORMAT_TAG)).strip().lower()
    use_cr = bool(obj.get("convrot", False))
    gs = int(obj.get("convrot_groupsize", 256 if use_cr else 0))
    return {
        "format": fmt,
        "convrot": use_cr,
        "convrot_groupsize": gs if use_cr else 0,
    }


def _cpu_quantize_convrot_rowwise(
    x_2d: torch.Tensor,
    convrot: bool,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    if rows == 0 or cols == 0:
        return (
            torch.empty((rows, cols), dtype=torch.int8, device=x_2d.device),
            torch.full((rows, 1), CONVROT_SCALE_MIN, dtype=torch.float32, device=x_2d.device),
        )
    xf = x_2d.float()
    if convrot and group_size > 0:
        if (cols % group_size) != 0:
            raise ValueError(f"Inner dim K={cols} must be divisible by convrot_groupsize={group_size}")
        h = build_regular_hadamard(group_size, device=x_2d.device, dtype=torch.float32)
        xf = torch.matmul(xf.reshape(rows, cols // group_size, group_size), h).reshape(rows, cols)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp_min(CONVROT_SCALE_MIN)
    inv_s = torch.where(amax > 0.0, 1.0 / scale, torch.zeros_like(scale))
    q = (xf * inv_s).round().clamp(-128.0, 127.0).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def quantize_convrot_activation(
    x: torch.Tensor,
    *,
    convrot: bool = True,
    convrot_groupsize: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-pass Kronecker-`H_4` rotation + per-row INT8 dynamic quantizer (`x -> (x_qdata, x_scale)`).

    Args:
        x: Input activation `[*batch, K]` in `BF16`, `FP16`, or `FP32`.
        convrot: Whether to apply online Regular Hadamard rotation before INT8 quantization.
        convrot_groupsize: Rotation block size (`4, 16, 32, 64, 128, or 256`).

    Returns:
        `(x_qdata [*batch, K] int8, x_scale [*batch, 1] float32)`.
    """
    if x.ndim < 1:
        raise ValueError("quantize_convrot_activation expects at least a 1D tensor")
    orig_shape = tuple(int(d) for d in x.shape)
    cols = orig_shape[-1]
    gs = int(convrot_groupsize) if convrot else 0
    if convrot and gs not in CONVROT_SUPPORTED_GROUPSIZES:
        raise ValueError(
            f"Unsupported convrot_groupsize={convrot_groupsize} (expected {CONVROT_SUPPORTED_GROUPSIZES})"
        )
    if convrot and cols > 0 and (cols % gs) != 0:
        raise ValueError(f"Input features K={cols} not divisible by convrot_groupsize={gs}")

    x_in = x if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else x.float()
    x_2d = x_in.reshape(-1, cols)
    if x_2d.is_cuda:
        q_2d, s_2d = custom_ops.convrot_quant_act_int8(x_2d, bool(convrot), gs)
    else:
        q_2d, s_2d = _cpu_quantize_convrot_rowwise(x_2d, bool(convrot), gs)

    scale_shape = (*orig_shape[:-1], 1) if len(orig_shape) > 1 else (1,)
    return q_2d.reshape(orig_shape), s_2d.reshape(scale_shape)


def quantize_stage_c_convrot(
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    *,
    convrot: bool = True,
    convrot_groupsize: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-pass `Stage-C FP8 ([B, S, H, D] or [S_tot, H, D]) -> ConvRot + INT8` quantizer (`0` BF16 HBM!)."""
    if out_fp8.ndim == 4 and out_scale.ndim == 3:
        batch_dims = (int(out_fp8.size(0)), int(out_fp8.size(1)))
        num_heads = int(out_fp8.size(2))
        head_dim = int(out_fp8.size(3))
    elif out_fp8.ndim == 3 and out_scale.ndim == 2:
        batch_dims = (int(out_fp8.size(0)),)
        num_heads = int(out_fp8.size(1))
        head_dim = int(out_fp8.size(2))
    else:
        raise ValueError(
            f"Expected Stage-C (out_fp8 [B, S, H, D], out_scale [B, S, H]) or ([S_tot, H, D], [S_tot, H]), "
            f"got {tuple(out_fp8.shape)} and {tuple(out_scale.shape)}"
        )

    cols = num_heads * head_dim
    gs = int(convrot_groupsize) if convrot else 0
    if convrot and gs not in CONVROT_SUPPORTED_GROUPSIZES:
        raise ValueError(
            f"Unsupported convrot_groupsize={convrot_groupsize} (expected {CONVROT_SUPPORTED_GROUPSIZES})"
        )
    if convrot and cols > 0 and (cols % gs) != 0:
        raise ValueError(f"Total attention features H*D={cols} not divisible by convrot_groupsize={gs}")

    if out_fp8.is_cuda:
        q_2d, s_2d = custom_ops.convrot_stage_c_quant_int8(out_fp8, out_scale, head_dim, bool(convrot), gs)
    else:
        x_f32 = (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1)).reshape(-1, cols)
        q_2d, s_2d = _cpu_quantize_convrot_rowwise(x_f32, bool(convrot), gs)

    return q_2d.reshape(*batch_dims, cols), s_2d.reshape(*batch_dims, 1)


def quantize_int8_tensorwise(
    x: torch.Tensor,
    *,
    scale: Optional[Union[torch.Tensor, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantizes `x` to `int8` with a single scalar `float32` scale (`amax / 127.0`)."""
    if x.is_cuda:
        x_in = x if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else x.float()
        ext_s: Optional[torch.Tensor] = None
        if scale is not None:
            ext_s = (
                scale.to(device=x.device, dtype=torch.float32).reshape(())
                if isinstance(scale, torch.Tensor)
                else torch.tensor(float(scale), device=x.device, dtype=torch.float32)
            )
        return custom_ops.convrot_quant_tensorwise_int8(x_in, ext_s)

    xf = x.float()
    if scale is None:
        amax = xf.abs().max() if xf.numel() > 0 else torch.tensor(0.0, device=x.device, dtype=torch.float32)
        s = (amax / 127.0).clamp_min(CONVROT_SCALE_MIN)
        inv_s = torch.where(amax > 0.0, 1.0 / s, torch.zeros_like(s))
    else:
        s = (
            scale.to(device=x.device, dtype=torch.float32).reshape(())
            if isinstance(scale, torch.Tensor)
            else torch.tensor(float(scale), device=x.device, dtype=torch.float32)
        )
        s = s.clamp_min(CONVROT_SCALE_MIN)
        inv_s = 1.0 / s
    q = (xf * inv_s).round().clamp(-128.0, 127.0).to(torch.int8).contiguous()
    return q, s


@dataclass
class ConvRotQuantizedWeight:
    """Serialized bundle produced by `quantize_convrot_weight` (compatible with `TensorWiseINT8Layout`)."""

    weight: torch.Tensor        # `[N, K]` `torch.int8`
    weight_scale: torch.Tensor  # `[N, 1]` per-channel or `[]` tensorwise `torch.float32`
    comfy_quant: torch.Tensor   # `[L]` `torch.uint8` UTF-8 JSON descriptor
    convrot: bool = True
    convrot_groupsize: int = 256
    bias: Optional[torch.Tensor] = None

    def __iter__(self) -> Iterator[torch.Tensor]:
        """Allows tuple unpacking: `qweight, weight_scale, comfy_quant = quantize_convrot_weight(w)`."""
        yield self.weight
        yield self.weight_scale
        yield self.comfy_quant

    def as_state_dict(self, prefix: str = "", *, include_bias: bool = True) -> Dict[str, torch.Tensor]:
        pfx = prefix.rstrip(".")
        sep = f"{pfx}." if pfx else ""
        out: Dict[str, torch.Tensor] = {
            f"{sep}weight": self.weight,
            f"{sep}weight_scale": self.weight_scale,
            f"{sep}comfy_quant": self.comfy_quant,
        }
        if include_bias and self.bias is not None:
            out[f"{sep}bias"] = self.bias
        return out


def quantize_convrot_weight(
    weight: torch.Tensor,
    *,
    convrot: bool = True,
    convrot_groupsize: int = 256,
    per_channel: bool = True,
    bias: Optional[torch.Tensor] = None,
    prefix: Optional[str] = None,
) -> Union[ConvRotQuantizedWeight, Dict[str, torch.Tensor]]:
    """On-GPU offline `INT8 ConvRot` weight quantizer emitting `.weight`, `.weight_scale`, and `.comfy_quant`.

    Because `R_G` is symmetric (`R_G.T == R_G`), `W @ R_G.T == W @ R_G` executes through the exact same
    zero-spill 1-pass CUDA kernel as online activation quantization (`0` intermediate `BF16` buffer).
    """
    if weight.ndim != 2:
        raise ValueError(f"quantize_convrot_weight expects 2D [out_features, in_features] weight, got {tuple(weight.shape)}")
    if convrot and not per_channel:
        raise ValueError("convrot=True requires per_channel=True (row-wise [N, 1] weight_scale)")

    gs = int(convrot_groupsize) if convrot else 0
    if per_channel:
        qweight, w_scale = quantize_convrot_activation(
            weight, convrot=bool(convrot), convrot_groupsize=gs if convrot else 256
        )
    else:
        qweight, w_scale = quantize_int8_tensorwise(weight)

    cq_u8 = make_comfy_quant_bytes(convrot=bool(convrot), convrot_groupsize=gs if convrot else 256)
    bundle = ConvRotQuantizedWeight(
        weight=qweight,
        weight_scale=w_scale,
        comfy_quant=cq_u8,
        convrot=bool(convrot),
        convrot_groupsize=gs,
        bias=bias,
    )
    if prefix is not None:
        return bundle.as_state_dict(prefix=prefix)
    return bundle


def dequantize_convrot_weight(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    convrot: bool = True,
    convrot_groupsize: int = 256,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantizes `[N, K]` `int8` weights and applies inverse `R_G` back to `out_dtype`."""
    if qweight.ndim != 2 or qweight.dtype != torch.int8:
        raise ValueError(f"Expected 2D int8 qweight, got dtype={qweight.dtype}, shape={tuple(qweight.shape)}")
    code = _OUT_DTYPE_TO_CODE.get(out_dtype)
    if code is None:
        raise ValueError(f"Unsupported out_dtype={out_dtype} (expected float16, bfloat16, or float32)")

    gs = int(convrot_groupsize) if convrot else 0
    if qweight.is_cuda:
        ws = weight_scale if weight_scale.is_cuda else weight_scale.to(device=qweight.device)
        return custom_ops.convrot_dequant_weight(qweight, ws, bool(convrot), gs, code)

    rows, cols = int(qweight.shape[0]), int(qweight.shape[1])
    ws_cpu = weight_scale.to(device=qweight.device, dtype=torch.float32)
    ws_view = ws_cpu.reshape(rows, 1) if ws_cpu.numel() == rows else ws_cpu.reshape(1, 1)
    wf = qweight.float() * ws_view
    if convrot and gs > 0:
        h = build_regular_hadamard(gs, device=qweight.device, dtype=torch.float32)
        wf = torch.matmul(wf.reshape(rows, cols // gs, gs), h).reshape(rows, cols)
    return wf.to(dtype=out_dtype).contiguous()


@dataclass
class ConvRotLoRAAdapter:
    """Zero-merge `BF16`/`FP16` low-rank side-branch adapter attached to `RayConvRotLinear`."""

    lora_a: torch.Tensor  # `[rank, in_features]`
    lora_b: torch.Tensor  # `[slice_out, rank]`
    scale: float = 1.0
    base_scale: float = 1.0
    name: str = "default"
    out_slice: Optional[Tuple[int, int]] = None


@dataclass
class ConvRotPreQuantizedInput:
    """Pre-rotated & dynamically quantized INT8 activation shared across sibling `RayConvRotLinear`s."""

    orig_shape: Tuple[int, ...]
    in_features: int
    out_dtype: torch.dtype
    convrot: bool
    convrot_groupsize: int
    x_qdata: torch.Tensor   # `[M, K]` `torch.int8`
    x_scale: torch.Tensor   # `[M, 1]` `torch.float32`
    x_raw: Optional[torch.Tensor] = None
    lora_h_cache: Optional[Dict[Tuple[int, torch.dtype], torch.Tensor]] = None


def _execute_w8a8_from_quantized_2d(
    x_q_2d: torch.Tensor,
    x_scale_2d: torch.Tensor,
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    m_rows, k_dim = int(x_q_2d.shape[0]), int(x_q_2d.shape[1])
    n_cols = int(qweight.shape[0])
    out_code = _OUT_DTYPE_TO_CODE.get(out_dtype)
    if out_code is None:
        raise ValueError(f"Unsupported out_dtype={out_dtype} (expected float16, bfloat16, or float32)")

    if m_rows == 0 or n_cols == 0:
        return x_q_2d.new_empty((m_rows, n_cols), dtype=out_dtype)

    if not x_q_2d.is_cuda:
        ws = weight_scale.to(device=x_q_2d.device, dtype=torch.float32)
        ws_2d = ws.reshape(1, n_cols) if ws.numel() == n_cols else ws.reshape(1, 1)
        acc = torch.matmul(x_q_2d.float(), qweight.to(device=x_q_2d.device, dtype=torch.float32).t())
        y = acc * (x_scale_2d.to(torch.float32).reshape(m_rows, 1) * ws_2d)
        if bias is not None:
            y = y + bias.to(device=x_q_2d.device, dtype=torch.float32).reshape(1, n_cols)
        return y.to(dtype=out_dtype).contiguous()

    target_dev = x_q_2d.device
    wq_ready = qweight if (qweight.device == target_dev and qweight.is_contiguous()) else qweight.to(target_dev).contiguous()
    ws_ready = weight_scale if weight_scale.device == target_dev else weight_scale.to(target_dev)
    b_ready = None if bias is None else (bias if bias.device == target_dev else bias.to(target_dev))

    cc = _effective_cuda_cc(target_dev)
    # 1. Zero-intermediate-HBM fused `mma.m16n8k32.s32.s8.s8.s32` (`M > 16, K % 64 == 0, N % 8 == 0`)
    #    and SMEM-cached `__dp4a` (`M <= 16` or unaligned `(N, K)`) single-launch fast path!
    if cc >= 80 and (m_rows <= 16 or (k_dim >= 64 and (k_dim % 64) == 0 and (n_cols % 8) == 0)):
        return custom_ops.convrot_int8_gemv_dequant(x_q_2d, wq_ready, x_scale_2d, ws_ready, b_ready, out_code)

    # 2. `torch._int_mm` + 1-pass vectorized rescale epilogue when `16 <= K < 64` or `K % 64 != 0` (e.g. `K=80`)
    can_use_int_mm = (
        cc >= 80
        and m_rows > 16
        and k_dim >= 16
        and (k_dim % 8) == 0
        and (n_cols % 8) == 0
    )
    if can_use_int_mm:
        mm_i32 = torch._int_mm(x_q_2d, wq_ready.t())
        return custom_ops.convrot_int8_rescale_epilogue(mm_i32, x_scale_2d, ws_ready, b_ready, out_code)

    return custom_ops.convrot_int8_gemv_dequant(x_q_2d, wq_ready, x_scale_2d, ws_ready, b_ready, out_code)


def convrot_w8a8_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    convrot: bool = True,
    convrot_groupsize: int = 256,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Executes dynamic `INT8 ConvRot` `W8A8` Linear (`y = x @ W.T + bias`)."""
    if qweight.ndim != 2 or qweight.dtype != torch.int8:
        raise ValueError(f"Expected 2D int8 qweight, got dtype={qweight.dtype}, shape={tuple(qweight.shape)}")
    n_out, k_in = int(qweight.shape[0]), int(qweight.shape[1])
    if int(x.shape[-1]) != k_in:
        raise ValueError(f"Input K={x.shape[-1]} does not match qweight in_features={k_in}")

    eff_out_dt = out_dtype if out_dtype is not None else (
        x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
    )

    need_grad = torch.is_grad_enabled() and (
        x.requires_grad or (bias is not None and bias.requires_grad)
    )
    if need_grad or (x.is_cuda and _effective_cuda_cc(x.device) < 75):
        work_dt = eff_out_dt if eff_out_dt in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
        w_deq = dequantize_convrot_weight(
            qweight.to(device=x.device),
            weight_scale.to(device=x.device),
            convrot=convrot,
            convrot_groupsize=convrot_groupsize,
            out_dtype=work_dt,
        )
        b_deq = None if bias is None else bias.to(device=x.device, dtype=work_dt)
        return F.linear(x.to(dtype=work_dt), w_deq, b_deq).to(dtype=eff_out_dt)

    orig_shape = tuple(int(d) for d in x.shape)
    x_2d = x.reshape(-1, k_in)
    x_q_2d, x_s_2d = quantize_convrot_activation(
        x_2d, convrot=convrot, convrot_groupsize=convrot_groupsize
    )
    y_2d = _execute_w8a8_from_quantized_2d(x_q_2d, x_s_2d, qweight, weight_scale, bias, eff_out_dt)
    return y_2d.reshape(*orig_shape[:-1], n_out)


class RayConvRotLinear(nn.Module):
    """Hardware `W8A8` Tensor-Core Linear layer backed by `INT8 ConvRot` (`TensorWiseINT8Layout`) weights.

    Stores compressed `1-byte` `int8` `qweight [out_features, in_features]` + `float32` `weight_scale`
    with zero external `comfy_kitchen` runtime dependency.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
        convrot: bool = True,
        convrot_groupsize: int = 256,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.convrot: bool = bool(convrot)
        self.convrot_groupsize: int = int(convrot_groupsize) if self.convrot else 0
        self.compute_dtype: torch.dtype = compute_dtype

        if self.convrot:
            if self.convrot_groupsize not in CONVROT_SUPPORTED_GROUPSIZES:
                raise ValueError(
                    f"Unsupported convrot_groupsize={convrot_groupsize} (expected {CONVROT_SUPPORTED_GROUPSIZES})"
                )
            if self.in_features > 0 and (self.in_features % self.convrot_groupsize) != 0:
                raise ValueError(
                    f"in_features={self.in_features} must be divisible by convrot_groupsize={self.convrot_groupsize}"
                )

        qw = qweight.detach().to(dtype=torch.int8).reshape(self.out_features, self.in_features).contiguous()
        aux_dev = weight_scale.device if (weight_scale.is_cuda and not qw.is_cuda) else qw.device
        ws = weight_scale.detach().to(device=aux_dev, dtype=torch.float32).contiguous()
        if ws.numel() not in (1, self.out_features):
            raise ValueError(
                f"weight_scale numel ({ws.numel()}) must be 1 or out_features ({self.out_features})"
            )
        self.register_buffer("qweight", qw)
        self.register_buffer("weight_scale", ws)
        if bias is not None:
            self.register_buffer("bias", bias.detach().reshape(self.out_features).to(device=aux_dev).contiguous())
        else:
            self.register_buffer("bias", None)
        self._prefetched_qweight: Optional[torch.Tensor] = None
        self._offloaded_exec_device: Optional[torch.device] = aux_dev if aux_dev != qw.device else None
        self._lora_adapters: List[ConvRotLoRAAdapter] = []

    @classmethod
    def from_float(
        cls,
        module_or_weight: Union[nn.Linear, torch.Tensor],
        *,
        bias: Optional[torch.Tensor] = None,
        convrot: bool = True,
        convrot_groupsize: int = 256,
        per_channel: bool = True,
        compute_dtype: Optional[torch.dtype] = None,
    ) -> "RayConvRotLinear":
        """Quantizes a floating-point `nn.Linear` or `[out_features, in_features]` tensor into `RayConvRotLinear`."""
        if isinstance(module_or_weight, nn.Linear):
            w = module_or_weight.weight.detach()
            b = module_or_weight.bias.detach() if (bias is None and module_or_weight.bias is not None) else bias
        else:
            w = module_or_weight.detach()
            b = bias
        comp_dt = compute_dtype if compute_dtype is not None else (
            w.dtype if w.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        )
        bundle = quantize_convrot_weight(
            w, convrot=convrot, convrot_groupsize=convrot_groupsize, per_channel=per_channel, bias=b
        )
        assert isinstance(bundle, ConvRotQuantizedWeight)
        return cls(
            in_features=int(w.shape[1]),
            out_features=int(w.shape[0]),
            qweight=bundle.weight,
            weight_scale=bundle.weight_scale,
            bias=b,
            convrot=convrot,
            convrot_groupsize=convrot_groupsize,
            compute_dtype=comp_dt,
        )

    @classmethod
    def from_comfy_quant(
        cls,
        qweight: torch.Tensor,
        weight_scale: torch.Tensor,
        comfy_quant: Optional[Union[torch.Tensor, bytes, str, Mapping[str, Any]]] = None,
        *,
        bias: Optional[torch.Tensor] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "RayConvRotLinear":
        """Constructs `RayConvRotLinear` directly from checkpoint `(.weight, .weight_scale, .comfy_quant)` tensors."""
        if comfy_quant is not None:
            meta = parse_comfy_quant_bytes(comfy_quant)
            use_cr = bool(meta["convrot"])
            gs = int(meta["convrot_groupsize"])
        else:
            use_cr = False
            gs = 0
        return cls(
            in_features=int(qweight.shape[1]),
            out_features=int(qweight.shape[0]),
            qweight=qweight,
            weight_scale=weight_scale,
            bias=bias,
            convrot=use_cr,
            convrot_groupsize=gs if use_cr else 256,
            compute_dtype=compute_dtype,
        )

    @property
    def device(self) -> torch.device:
        if self._prefetched_qweight is not None:
            return self._prefetched_qweight.device
        if self._offloaded_exec_device is not None:
            return self._offloaded_exec_device
        return self.qweight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.compute_dtype

    @property
    def nbytes_vram(self) -> int:
        total = 0
        for buf in (self.qweight, self.weight_scale, self.bias):
            if buf is not None and buf.is_cuda:
                total += buf.numel() * buf.element_size()
        seen_ptrs: set[int] = set()
        for ad in self._lora_adapters:
            for t in (ad.lora_a, ad.lora_b):
                if t.is_cuda:
                    ptr = int(t.data_ptr())
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        total += t.numel() * t.element_size()
        return total

    @property
    def nbytes_cpu_pinned(self) -> int:
        if not self.qweight.is_cuda and self.qweight.is_pinned():
            return self.qweight.numel() * self.qweight.element_size()
        return 0

    def _active_qweight(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        pq = self._prefetched_qweight
        if pq is not None:
            return pq
        qw = self.qweight
        if target_device is not None and qw.device != target_device:
            return qw.to(device=target_device, non_blocking=qw.is_pinned())
        return qw

    def _has_cuda_weight_path(self) -> bool:
        return (
            self.qweight.is_cuda
            or self._prefetched_qweight is not None
            or (self._offloaded_exec_device is not None and self._offloaded_exec_device.type == "cuda")
        )

    def attach_lora(
        self,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        *,
        scale: float = 1.0,
        base_scale: Optional[float] = None,
        name: str = "default",
        out_slice: Optional[Tuple[int, int]] = None,
        append: bool = False,
        dtype: Optional[torch.dtype] = None,
    ) -> ConvRotLoRAAdapter:
        """Attaches a zero-merge `BF16`/`FP16` `(lora_a, lora_b, scale)` side-branch adapter."""
        if lora_a.ndim != 2 or lora_b.ndim != 2:
            raise ValueError(
                f"Expected 2D (lora_a, lora_b), got shapes {tuple(lora_a.shape)} and {tuple(lora_b.shape)}"
            )
        if int(lora_a.shape[1]) != self.in_features:
            raise ValueError(f"lora_a in_features={lora_a.shape[1]} != {self.in_features}")
        if int(lora_a.shape[0]) != int(lora_b.shape[1]):
            raise ValueError(f"LoRA rank mismatch: lora_a={tuple(lora_a.shape)} vs lora_b={tuple(lora_b.shape)}")
        norm_slice: Optional[Tuple[int, int]] = None
        if out_slice is None:
            if int(lora_b.shape[0]) != self.out_features:
                raise ValueError(f"lora_b out_features={lora_b.shape[0]} != {self.out_features}")
        else:
            s0, s1 = int(out_slice[0]), int(out_slice[1])
            if s0 < 0 or s1 > self.out_features or s1 < s0 or int(lora_b.shape[0]) != (s1 - s0):
                raise ValueError(
                    f"Invalid out_slice={out_slice} for out_features={self.out_features} and lora_b={tuple(lora_b.shape)}"
                )
            norm_slice = (s0, s1)

        target_dev = self.device
        target_dt = dtype if dtype is not None else self.compute_dtype
        if target_dt not in (torch.float16, torch.bfloat16, torch.float32):
            target_dt = torch.bfloat16

        if lora_a.device == target_dev and lora_a.dtype == target_dt and lora_a.is_contiguous():
            a_ready = lora_a
        elif lora_a.requires_grad:
            a_ready = lora_a.to(device=target_dev, dtype=target_dt).contiguous()
        else:
            a_ready = lora_a.detach().to(device=target_dev, dtype=target_dt).contiguous()

        if lora_b.device == target_dev and lora_b.dtype == target_dt and lora_b.is_contiguous():
            b_ready = lora_b
        elif lora_b.requires_grad:
            b_ready = lora_b.to(device=target_dev, dtype=target_dt).contiguous()
        else:
            b_ready = lora_b.detach().to(device=target_dev, dtype=target_dt).contiguous()

        if not append:
            self._lora_adapters.clear()
        else:
            self._lora_adapters = [ad for ad in self._lora_adapters if ad.name != name]

        b_sc = float(scale) if base_scale is None else float(base_scale)
        adapter = ConvRotLoRAAdapter(
            lora_a=a_ready,
            lora_b=b_ready,
            scale=float(scale),
            base_scale=b_sc,
            name=str(name),
            out_slice=norm_slice,
        )
        self._lora_adapters.append(adapter)
        return adapter

    def clear_loras(self, name: Optional[str] = None) -> int:
        """Removes attached LoRA adapters (`0 B` VRAM residue)."""
        if name is None:
            n = len(self._lora_adapters)
            self._lora_adapters.clear()
            return n
        pfx = f"{name}:"
        kept = [ad for ad in self._lora_adapters if not (ad.name == name or ad.name.startswith(pfx))]
        removed = len(self._lora_adapters) - len(kept)
        self._lora_adapters = kept
        return removed

    def set_lora_strength(self, strength: float, *, name: Optional[str] = None) -> None:
        """Updates `ad.scale = strength * ad.base_scale` in-place without reloading weights."""
        eff_s = float(strength)
        pfx = f"{name}:" if name is not None else ""
        for ad in self._lora_adapters:
            if name is None or ad.name == name or ad.name.startswith(pfx):
                ad.scale = eff_s * ad.base_scale

    def _apply_lora_2d(
        self,
        y_2d: torch.Tensor,
        x_2d: torch.Tensor,
        out_dtype: torch.dtype,
        h_cache: Optional[Dict[Tuple[int, torch.dtype], torch.Tensor]] = None,
    ) -> torch.Tensor:
        if not self._lora_adapters or y_2d.numel() == 0:
            return y_2d
        work_dt = out_dtype if out_dtype in (torch.bfloat16, torch.float16, torch.float32) else self.compute_dtype
        y_cur = y_2d if y_2d.dtype == work_dt else y_2d.to(dtype=work_dt)
        x_w: Optional[torch.Tensor] = None
        for ad in self._lora_adapters:
            if ad.scale == 0.0 and not (ad.lora_a.requires_grad or ad.lora_b.requires_grad):
                continue
            if x_w is None:
                x_w = x_2d if x_2d.dtype == work_dt else x_2d.to(dtype=work_dt)
            a_t = ad.lora_a if ad.lora_a.dtype == work_dt else ad.lora_a.to(dtype=work_dt)
            b_t = ad.lora_b if ad.lora_b.dtype == work_dt else ad.lora_b.to(dtype=work_dt)
            if h_cache is not None:
                ck = (id(ad.lora_a), work_dt)
                h = h_cache.get(ck)
                if h is None:
                    h = torch.mm(x_w, a_t.t())
                    h_cache[ck] = h
            else:
                h = torch.mm(x_w, a_t.t())

            sc = float(ad.scale)
            if ad.out_slice is None:
                y_cur = torch.addmm(y_cur, h, b_t.t(), beta=1.0, alpha=sc)
            else:
                s0, s1 = ad.out_slice
                y_mid = torch.addmm(y_cur[:, s0:s1], h, b_t.t(), beta=1.0, alpha=sc)
                parts: List[torch.Tensor] = []
                if s0 > 0:
                    parts.append(y_cur[:, :s0])
                parts.append(y_mid)
                if s1 < int(y_cur.shape[1]):
                    parts.append(y_cur[:, s1:])
                y_cur = torch.cat(parts, dim=1)
        return y_cur if y_cur.dtype == out_dtype else y_cur.to(dtype=out_dtype)

    def to_state_dict_tensors(self, prefix: str = "", *, include_bias: bool = True) -> Dict[str, torch.Tensor]:
        """Exports `(.weight, .weight_scale, .comfy_quant[, .bias])` tensors ready for `.safetensors`."""
        cq = make_comfy_quant_bytes(self.convrot, self.convrot_groupsize if self.convrot else 256)
        bundle = ConvRotQuantizedWeight(
            weight=self.qweight,
            weight_scale=self.weight_scale,
            comfy_quant=cq,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
            bias=self.bias,
        )
        return bundle.as_state_dict(prefix=prefix, include_bias=include_bias)

    def unpack_weight(self, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = self.compute_dtype if out_dtype is None else out_dtype
        qw = self._active_qweight(self.device if self._has_cuda_weight_path() else None)
        return dequantize_convrot_weight(
            qw,
            self.weight_scale,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize if self.convrot else 256,
            out_dtype=dt,
        )

    def _resolve_out_dtype(self, x_dtype: torch.dtype) -> torch.dtype:
        if x_dtype in (torch.float16, torch.bfloat16, torch.float32):
            return x_dtype
        return self.compute_dtype

    def quantize_input(
        self,
        x: torch.Tensor,
        *,
        enable_lora_cache: bool = False,
    ) -> Optional[ConvRotPreQuantizedInput]:
        if int(x.shape[-1]) != self.in_features:
            raise ValueError(f"Expected input K={self.in_features}, got {tuple(x.shape)}")
        need_grad = torch.is_grad_enabled() and (
            x.requires_grad or (self.bias is not None and self.bias.requires_grad)
        )
        if need_grad or (x.is_cuda and _effective_cuda_cc(x.device) < 75):
            return None
        out_dt = self._resolve_out_dtype(x.dtype)
        orig_shape = tuple(int(d) for d in x.shape)
        x_2d = x.reshape(-1, self.in_features)
        x_q, x_s = quantize_convrot_activation(
            x_2d,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize if self.convrot else 256,
        )
        return ConvRotPreQuantizedInput(
            orig_shape=orig_shape,
            in_features=self.in_features,
            out_dtype=out_dt,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
            x_qdata=x_q,
            x_scale=x_s,
            x_raw=x,
            lora_h_cache=({} if enable_lora_cache else None),
        )

    def forward_prequantized(
        self,
        pre_x: ConvRotPreQuantizedInput,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if pre_x.in_features != self.in_features:
            raise ValueError(f"PreQuantized K={pre_x.in_features} != in_features={self.in_features}")
        if pre_x.convrot != self.convrot or pre_x.convrot_groupsize != self.convrot_groupsize:
            raise ValueError(
                f"PreQuantized ConvRot spec ({pre_x.convrot}, {pre_x.convrot_groupsize}) != "
                f"layer spec ({self.convrot}, {self.convrot_groupsize})"
            )
        eff_dt = pre_x.out_dtype if out_dtype is None else out_dtype
        qw_act = self._active_qweight(pre_x.x_qdata.device if pre_x.x_qdata.is_cuda else None)
        y_2d = _execute_w8a8_from_quantized_2d(
            pre_x.x_qdata,
            pre_x.x_scale,
            qw_act,
            self.weight_scale,
            self.bias,
            eff_dt,
        )
        if self._lora_adapters and pre_x.x_raw is not None:
            y_2d = self._apply_lora_2d(
                y_2d,
                pre_x.x_raw.reshape(-1, self.in_features),
                eff_dt,
                h_cache=pre_x.lora_h_cache,
            )
        return y_2d.reshape(*pre_x.orig_shape[:-1], self.out_features)

    def quantize_stage_c_input(
        self,
        out_fp8: torch.Tensor,
        out_scale: torch.Tensor,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Optional[ConvRotPreQuantizedInput]:
        """Quantizes `ray_attention(..., return_fp8=True)` Stage-C outputs directly into `ConvRotPreQuantizedInput`."""
        if out_fp8.ndim == 4 and out_scale.ndim == 3:
            batch_dims = (int(out_fp8.size(0)), int(out_fp8.size(1)))
            num_heads = int(out_fp8.size(2))
            head_dim = int(out_fp8.size(3))
        elif out_fp8.ndim == 3 and out_scale.ndim == 2:
            batch_dims = (int(out_fp8.size(0)),)
            num_heads = int(out_fp8.size(1))
            head_dim = int(out_fp8.size(2))
        else:
            raise ValueError(
                f"Expected NHD Stage-C out_fp8 [B, S, H, D] or [S_tot, H, D], got {tuple(out_fp8.shape)}"
            )
        tot_in = num_heads * head_dim
        if tot_in != self.in_features:
            raise ValueError(f"Stage-C H*D ({tot_in}) != RayConvRotLinear.in_features ({self.in_features})")

        need_grad = torch.is_grad_enabled() and (
            out_fp8.requires_grad
            or out_scale.requires_grad
            or (self.bias is not None and self.bias.requires_grad)
        )
        if need_grad or (out_fp8.is_cuda and _effective_cuda_cc(out_fp8.device) < 75):
            return None

        target_dt = self.compute_dtype if out_dtype is None else out_dtype
        gs = self.convrot_groupsize if self.convrot else 0
        if out_fp8.is_cuda:
            x_q_2d, x_s_2d = custom_ops.convrot_stage_c_quant_int8(
                out_fp8, out_scale, head_dim, bool(self.convrot), gs
            )
            x_raw_lora: Optional[torch.Tensor] = None
            if self._lora_adapters:
                from .functional import dequantize_fp8_output

                if out_fp8.ndim == 4:
                    x_raw_lora = dequantize_fp8_output(out_fp8, out_scale, target_dt).reshape(-1, tot_in)
                else:
                    x_raw_lora = dequantize_fp8_output(
                        out_fp8.unsqueeze(0), out_scale.unsqueeze(0), target_dt
                    ).reshape(-1, tot_in)
        else:
            x_f32 = (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1)).reshape(-1, tot_in)
            x_q_2d, x_s_2d = _cpu_quantize_convrot_rowwise(x_f32, bool(self.convrot), gs)
            x_raw_lora = x_f32.to(dtype=target_dt) if self._lora_adapters else None

        return ConvRotPreQuantizedInput(
            orig_shape=(*batch_dims, tot_in),
            in_features=tot_in,
            out_dtype=target_dt,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
            x_qdata=x_q_2d,
            x_scale=x_s_2d,
            x_raw=x_raw_lora,
        )

    def forward_stage_c_fp8(
        self,
        out_fp8: torch.Tensor,
        out_scale: torch.Tensor,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Consumes `ray_attention(..., return_fp8=True)` `(out_fp8, out_scale)` directly into `to_out` `W8A8`
        Tensor Cores with **`0` intermediate `BF16` HBM writes or reads** (and optional zero-merge LoRA)."""
        target_dt = self.compute_dtype if out_dtype is None else out_dtype
        pre_x = self.quantize_stage_c_input(out_fp8, out_scale, out_dtype=target_dt)
        if pre_x is None:
            if out_fp8.ndim == 4:
                batch_dims: Tuple[int, ...] = (int(out_fp8.size(0)), int(out_fp8.size(1)))
            else:
                batch_dims = (int(out_fp8.size(0)),)
            x_dense = (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1)).to(dtype=target_dt)
            return self.forward(x_dense.reshape(*batch_dims, self.in_features))
        return self.forward_prequantized(pre_x, out_dtype=target_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre_x = self.quantize_input(x)
        if pre_x is None:
            out_dt = self._resolve_out_dtype(x.dtype)
            y = convrot_w8a8_linear(
                x,
                self._active_qweight(x.device if x.is_cuda else None),
                self.weight_scale,
                self.bias,
                convrot=self.convrot,
                convrot_groupsize=self.convrot_groupsize if self.convrot else 256,
                out_dtype=out_dt,
            )
            if self._lora_adapters:
                orig_shape = tuple(int(d) for d in y.shape)
                y_2d = self._apply_lora_2d(
                    y.reshape(-1, self.out_features),
                    x.reshape(-1, self.in_features),
                    out_dt,
                )
                return y_2d.reshape(orig_shape)
            return y
        return self.forward_prequantized(pre_x)

    def extra_repr(self) -> str:
        lora_str = f", loras={len(self._lora_adapters)}" if self._lora_adapters else ""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, convrot={self.convrot}, "
            f"convrot_groupsize={self.convrot_groupsize}, compute_dtype={self.compute_dtype}{lora_str}"
        )


def project_shared_convrot(
    x: torch.Tensor,
    modules: Sequence[nn.Module],
) -> Tuple[torch.Tensor, ...]:
    """Executes sibling `RayConvRotLinear`s (`Q/K/V`, `Q/K/V/gate`, `Q/K/V/MLP`, or SwiGLU `w1/w3`) sharing
    ONE 1-pass `ConvRot + INT8` quantization (`MaxDiff = 0.0`, `-50%` to `-75%` quantizer HBM traffic)!"""
    n_mods = len(modules)
    if n_mods == 0:
        return ()
    if n_mods == 1:
        return (modules[0](x),)

    k_in = int(x.shape[-1])
    # Select the dominant `(convrot, convrot_groupsize)` group shared by `>= 2` `RayConvRotLinear` siblings
    best_leader: Optional[RayConvRotLinear] = None
    best_count = 0
    counts: Dict[Tuple[bool, int], Tuple[RayConvRotLinear, int]] = {}
    for m in modules:
        if isinstance(m, RayConvRotLinear) and m.in_features == k_in:
            sig = (m.convrot, m.convrot_groupsize)
            prev = counts.get(sig)
            if prev is None:
                counts[sig] = (m, 1)
                if 1 > best_count:
                    best_leader = m
                    best_count = 1
            else:
                new_c = prev[1] + 1
                counts[sig] = (prev[0], new_c)
                if new_c > best_count:
                    best_leader = prev[0]
                    best_count = new_c

    if best_leader is None or best_count < 2:
        # Cross-delegate to `project_shared_fp8` / `project_shared_gguf` if siblings are `RayFP8Linear` / `RayGGUFLinear`
        from .fp8_linear import RayFP8Linear, project_shared_fp8

        if any(isinstance(m, RayFP8Linear) for m in modules):
            return project_shared_fp8(x, modules)

        from .gguf import RayGGUFLinear, project_shared_gguf

        if any(isinstance(m, RayGGUFLinear) for m in modules):
            return project_shared_gguf(x, modules)
        return tuple(m(x) for m in modules)

    any_lora = any(isinstance(m, RayConvRotLinear) and bool(m._lora_adapters) for m in modules)
    pre_x = best_leader.quantize_input(x, enable_lora_cache=any_lora)
    if pre_x is None:
        return tuple(m(x) for m in modules)

    outs: List[torch.Tensor] = []
    for m in modules:
        if (
            isinstance(m, RayConvRotLinear)
            and m.in_features == pre_x.in_features
            and m.convrot == pre_x.convrot
            and m.convrot_groupsize == pre_x.convrot_groupsize
        ):
            outs.append(m.forward_prequantized(pre_x, out_dtype=m._resolve_out_dtype(x.dtype)))
        else:
            outs.append(m(x))
    return tuple(outs)


def forward_to_out_stage_c_convrot(
    to_out_mod: nn.Module,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Routes `ray_attention(..., return_fp8=True)` `(out_fp8, out_scale)` directly into `attn.to_out`
    (`RayConvRotLinear`, `ModuleList([RayConvRotLinear, Dropout])`, `RayGGUFLinear`, or fallback `nn.Linear`)
    with **`0` intermediate `BF16` HBM round-trips**."""
    if isinstance(to_out_mod, RayConvRotLinear):
        return to_out_mod.forward_stage_c_fp8(out_fp8, out_scale, out_dtype=out_dtype)

    if isinstance(to_out_mod, (nn.ModuleList, nn.Sequential)) and len(to_out_mod) > 0:
        first = to_out_mod[0]
        if isinstance(first, RayConvRotLinear):
            y = first.forward_stage_c_fp8(out_fp8, out_scale, out_dtype=out_dtype)
            for sub in list(to_out_mod)[1:]:
                y = sub(y)
            return y

    from .fp8_linear import RayFP8Linear, forward_to_out_stage_c_fp8_linear

    if isinstance(to_out_mod, RayFP8Linear) or (
        isinstance(to_out_mod, (nn.ModuleList, nn.Sequential))
        and len(to_out_mod) > 0
        and isinstance(to_out_mod[0], RayFP8Linear)
    ):
        return forward_to_out_stage_c_fp8_linear(to_out_mod, out_fp8, out_scale, out_dtype=out_dtype)

    from .gguf import RayGGUFLinear, forward_to_out_stage_c_fp8

    if isinstance(to_out_mod, RayGGUFLinear) or (
        isinstance(to_out_mod, (nn.ModuleList, nn.Sequential))
        and len(to_out_mod) > 0
        and isinstance(to_out_mod[0], RayGGUFLinear)
    ):
        return forward_to_out_stage_c_fp8(to_out_mod, out_fp8, out_scale, out_dtype=out_dtype)

    eff_dt = torch.bfloat16 if out_dtype is None else out_dtype
    if out_fp8.ndim == 4:
        b, s, h, d = out_fp8.shape
        x_dense = (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1)).to(dtype=eff_dt).reshape(b, s, h * d)
    else:
        s, h, d = out_fp8.shape
        x_dense = (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1)).to(dtype=eff_dt).reshape(s, h * d)
    if isinstance(to_out_mod, nn.ModuleList):
        y = x_dense
        for sub in to_out_mod:
            y = sub(y)
        return y
    return to_out_mod(x_dense)


# ==============================================================================
# Streaming `.comfy_quant` & `_quantization_metadata` Single-File
# and Sharded `.safetensors` Reader, Exporter, & DiT Loader
# ==============================================================================

SENSITIVE_CONVROT_PATTERNS: Tuple[str, ...] = (
    "norm",
    "ln_",
    "layernorm",
    "rmsnorm",
    "time_embed",
    "time_in",
    "timestep",
    "t_embed",
    "patch_embed",
    "pos_embed",
    "rope",
    "freqs",
    "proj_in",
    "proj_out",
    "x_embedder",
    "y_embedder",
    "t_embedder",
    "final_layer",
    "scale_shift_table",
    "guidance_in",
    "vector_in",
    "txt_in",
    "img_in",
)

def parse_quantization_metadata(
    raw: Union[str, bytes, bytearray, memoryview, Mapping[str, Any], None],
) -> Dict[str, Dict[str, Any]]:
    """Parses `.safetensors` `__metadata__['_quantization_metadata']` into `{layer_prefix: spec_dict}`."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        obj = dict(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        obj = json.loads(s)
    else:
        b = bytes(raw)
        if not b:
            return {}
        obj = json.loads(b.decode("utf-8"))

    if not isinstance(obj, Mapping):
        return {}
    layers_src = obj.get("layers")
    entries = layers_src if isinstance(layers_src, Mapping) else obj
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in entries.items():
        if isinstance(v, Mapping):
            out[str(k)] = parse_comfy_quant_bytes(v)
    return out


def make_quantization_metadata(
    layer_specs: Mapping[str, Mapping[str, Any]],
) -> str:
    """Encodes canonical `_quantization_metadata` JSON matching `TensorWiseINT8Layout` checkpoints."""
    layers_payload: Dict[str, Any] = {}
    for pfx, spec in layer_specs.items():
        fmt = str(spec.get("format", CONVROT_FORMAT_TAG))
        use_cr = bool(spec.get("convrot", False))
        gs = int(spec.get("convrot_groupsize", 256 if use_cr else 0))
        entry: Dict[str, Any] = {"format": fmt}
        if use_cr:
            entry["params"] = {"convrot": True, "convrot_groupsize": gs}
        else:
            entry["params"] = {"convrot": False}
        layers_payload[str(pfx)] = entry
    return json.dumps({"layers": layers_payload})


@dataclass(frozen=True)
class ConvRotLayerSpec:
    """Normalized metadata for a quantized `INT8 ConvRot` / `int8_tensorwise` linear layer."""

    prefix: str
    weight_key: str
    scale_key: str
    comfy_quant_key: Optional[str]
    bias_key: Optional[str]
    shape: Tuple[int, int]
    format: str
    convrot: bool
    convrot_groupsize: int
    source: str  # `"comfy_quant" | "quantization_metadata" | "inferred_int8"`


class RayConvRotSafetensorsReader(RaySafetensorsReader):
    """Zero-dependency pure-`stdlib` `mmap` streaming reader for single-file & sharded `.comfy_quant` `.safetensors`.

    - Inherits header-only `<Q` + UTF-8 JSON indexing, bounded `max_open_shards` `mmap.ACCESS_READ` pooling,
      zero-copy CPU `get_view()`, and `stream_tensor()` from `RaySafetensorsReader` (`ray_attn/_safetensors.py`).
    - Resolves per-layer `<prefix>.comfy_quant` UTF-8 JSON descriptors, `_quantization_metadata` headers, and
      cross-shard `INT8 ConvRot` `(weight, weight_scale, bias)` layer specs on open (`0 B` weight bytes read).
    """

    def __init__(
        self,
        path_or_dir: Union[str, os.PathLike[str]],
        *,
        max_open_shards: int = 2,
    ) -> None:
        self.quantization_metadata: Dict[str, Dict[str, Any]] = {}
        self.layer_specs: "OrderedDict[str, ConvRotLayerSpec]" = OrderedDict()
        super().__init__(
            path_or_dir,
            max_open_shards=max_open_shards,
            inline_u8_suffix=".comfy_quant",
        )
        self._resolve_convrot_specs()

    def _resolve_convrot_specs(self) -> None:
        for sh_meta in self.shard_metadata:
            if "_quantization_metadata" in sh_meta:
                self.quantization_metadata.update(
                    parse_quantization_metadata(sh_meta["_quantization_metadata"])
                )
        inline_cq_meta: Dict[str, Dict[str, Any]] = {
            cq_k[: -len(".comfy_quant")]: parse_comfy_quant_bytes(cq_bytes)
            for cq_k, cq_bytes in self._inline_u8_blobs.items()
            if cq_k.endswith(".comfy_quant")
        }

        # Resolve quantized ConvRot / `int8_tensorwise` layers across all shards (including cross-shard pairs!)
        for t_name, t_info in self.tensor_map.items():
            if not t_name.endswith(".weight") or t_info.torch_dtype != torch.int8 or len(t_info.shape) != 2:
                continue
            pfx = t_name[: -len(".weight")]
            sc_key = f"{pfx}.weight_scale"
            if sc_key not in self.tensor_map:
                continue
            cq_key = f"{pfx}.comfy_quant" if f"{pfx}.comfy_quant" in self.tensor_map else None
            b_key = f"{pfx}.bias" if f"{pfx}.bias" in self.tensor_map else None

            if pfx in inline_cq_meta:
                q_meta = inline_cq_meta[pfx]
                src_tag = "comfy_quant"
            elif pfx in self.quantization_metadata:
                q_meta = self.quantization_metadata[pfx]
                src_tag = "quantization_metadata"
            else:
                q_meta = {"format": CONVROT_FORMAT_TAG, "convrot": False, "convrot_groupsize": 0}
                src_tag = "inferred_int8"

            fmt = str(q_meta.get("format", CONVROT_FORMAT_TAG))
            use_cr = bool(q_meta.get("convrot", False))
            gs = int(q_meta.get("convrot_groupsize", 256 if use_cr else 0)) if use_cr else 0
            self.layer_specs[pfx] = ConvRotLayerSpec(
                prefix=pfx,
                weight_key=t_name,
                scale_key=sc_key,
                comfy_quant_key=cq_key,
                bias_key=b_key,
                shape=(int(t_info.shape[0]), int(t_info.shape[1])),
                format=fmt,
                convrot=use_cr,
                convrot_groupsize=gs,
                source=src_tag,
            )

    def logical_weight_keys(self) -> List[str]:
        """Returns all PyTorch parameter/buffer keys excluding `.weight_scale` and `.comfy_quant` sidecars."""
        return [
            k
            for k in self.tensor_map.keys()
            if not k.endswith((".weight_scale", ".comfy_quant"))
        ]

    def __enter__(self) -> "RayConvRotSafetensorsReader":
        return self

    def stream_convrot_linear(
        self,
        prefix: str,
        *,
        device: Union[str, torch.device] = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
        bias_dtype: Optional[torch.dtype] = None,
        row_slice: Optional[Tuple[int, int]] = None,
        swap_halves: bool = False,
        explicit_bias_key: Optional[str] = None,
    ) -> RayConvRotLinear:
        """Streams a quantized `.comfy_quant` / `_quantization_metadata` layer directly into `RayConvRotLinear`."""
        if prefix not in self.layer_specs:
            raise KeyError(f"Quantized ConvRot layer {prefix!r} not found in {self.source_path!r}")
        spec = self.layer_specs[prefix]
        dev = torch.device(device)

        qw = self.stream_tensor(
            spec.weight_key,
            device=dev,
            dtype=torch.int8,
            row_slice=row_slice,
            swap_halves=swap_halves,
        )
        sc_info = self.tensor_map[spec.scale_key]
        if sc_info.numel == spec.shape[0] and len(sc_info.shape) >= 1:
            ws = self.stream_tensor(
                spec.scale_key,
                device=dev,
                dtype=torch.float32,
                row_slice=row_slice,
                swap_halves=swap_halves,
            ).reshape(-1, 1)
        else:
            ws = self.stream_tensor(spec.scale_key, device=dev, dtype=torch.float32)

        b_tensor: Optional[torch.Tensor] = None
        b_key = explicit_bias_key if explicit_bias_key is not None else spec.bias_key
        if b_key is not None and b_key in self.tensor_map:
            eff_b_dt = compute_dtype if bias_dtype is None else bias_dtype
            b_tensor = self.stream_tensor(
                b_key,
                device=dev,
                dtype=eff_b_dt,
                row_slice=row_slice,
                swap_halves=swap_halves,
            ).reshape(-1)

        return RayConvRotLinear(
            in_features=int(qw.shape[1]),
            out_features=int(qw.shape[0]),
            qweight=qw,
            weight_scale=ws,
            bias=b_tensor,
            convrot=spec.convrot,
            convrot_groupsize=spec.convrot_groupsize if spec.convrot else 256,
            compute_dtype=compute_dtype,
        )


def open_convrot_safetensors(
    path_or_dir: Union[str, os.PathLike[str]],
    *,
    max_open_shards: int = 2,
) -> RayConvRotSafetensorsReader:
    """Opens a single `.safetensors` file, `.safetensors.index.json`, or checkpoint directory for streaming."""
    return RayConvRotSafetensorsReader(path_or_dir, max_open_shards=max_open_shards)


def _select_convrot_groupsize_for_dim(in_features: int, preferred: int = 256) -> Optional[int]:
    # Prioritize pure `H_4` Kronecker powers-of-4 (`256, 64, 16, 4`) for 100% `TensorWiseINT8Layout`
    # cross-tool compatibility before falling back to `(128, 32)` `R_2 (x) R_{G/2}` extensions.
    cand_order = [preferred] + [g for g in (256, 64, 16, 4, 128, 32) if g != preferred]
    for g in cand_order:
        if g in CONVROT_SUPPORTED_GROUPSIZES and in_features >= g and (in_features % g) == 0:
            return g
    return None


def export_convrot_safetensors(
    model_or_state_dict: Union[nn.Module, Mapping[str, torch.Tensor]],
    output_path: Union[str, os.PathLike[str]],
    *,
    max_shard_size_bytes: Optional[int] = None,
    default_groupsize: int = 256,
    convrot: bool = True,
    skip_patterns: Sequence[str] = SENSITIVE_CONVROT_PATTERNS,
    include_comfy_quant_tensors: bool = True,
    include_quantization_metadata: bool = True,
    metadata: Optional[Mapping[str, str]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Exports an `nn.Module` (holding `RayConvRotLinear` or float `nn.Linear`s) or `state_dict` to single-file
    or sharded `.safetensors` + `.safetensors.index.json` with zero third-party serializer dependencies."""
    out_target = os.path.abspath(os.fspath(output_path))
    out_tensors: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    q_specs_for_header: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    if isinstance(model_or_state_dict, nn.Module):
        root = model_or_state_dict
        handled_params: set[str] = set()
        for mod_name, sub_m in root.named_modules():
            if not mod_name:
                continue
            if isinstance(sub_m, RayConvRotLinear):
                sd_part = sub_m.to_state_dict_tensors(prefix=mod_name, include_bias=True)
                if not include_comfy_quant_tensors:
                    sd_part.pop(f"{mod_name}.comfy_quant", None)
                for k, v in sd_part.items():
                    out_tensors[k] = v.detach().cpu()
                q_specs_for_header[mod_name] = {
                    "format": CONVROT_FORMAT_TAG,
                    "convrot": sub_m.convrot,
                    "convrot_groupsize": sub_m.convrot_groupsize,
                }
                handled_params.update({f"{mod_name}.qweight", f"{mod_name}.weight_scale", f"{mod_name}.bias"})
            elif isinstance(sub_m, nn.Linear) and not isinstance(sub_m, RayFP32Linear):
                low_name = mod_name.lower()
                is_skip = any(pat in low_name for pat in skip_patterns)
                gs_sel = _select_convrot_groupsize_for_dim(int(sub_m.in_features), preferred=default_groupsize) if convrot else 0
                if not is_skip and (not convrot or gs_sel is not None):
                    eff_cr = bool(convrot and gs_sel is not None)
                    bundle = quantize_convrot_weight(
                        sub_m.weight.detach(),
                        convrot=eff_cr,
                        convrot_groupsize=int(gs_sel or 256),
                        bias=sub_m.bias.detach() if sub_m.bias is not None else None,
                    )
                    assert isinstance(bundle, ConvRotQuantizedWeight)
                    sd_part = bundle.as_state_dict(prefix=mod_name, include_bias=True)
                    if not include_comfy_quant_tensors:
                        sd_part.pop(f"{mod_name}.comfy_quant", None)
                    for k, v in sd_part.items():
                        out_tensors[k] = v.detach().cpu()
                    q_specs_for_header[mod_name] = {
                        "format": CONVROT_FORMAT_TAG,
                        "convrot": eff_cr,
                        "convrot_groupsize": int(gs_sel or 0) if eff_cr else 0,
                    }
                    handled_params.update({f"{mod_name}.weight", f"{mod_name}.bias"})

        for p_name, p_val in root.named_parameters():
            if p_name not in handled_params:
                out_tensors[p_name] = p_val.detach().cpu()
        for b_name, b_val in root.named_buffers():
            if b_name not in handled_params:
                # Skip non-persistent buffers
                mod_p, _, loc_b = b_name.rpartition(".")
                owner = root.get_submodule(mod_p) if mod_p else root
                if loc_b in getattr(owner, "_non_persistent_buffers_set", set()):
                    continue
                out_tensors[b_name] = b_val.detach().cpu()
    else:
        raw_sd = model_or_state_dict
        for k, v in raw_sd.items():
            if k.endswith(".weight") and v.ndim == 2 and v.is_floating_point():
                pfx = k[: -len(".weight")]
                low_k = k.lower()
                is_skip = any(pat in low_k for pat in skip_patterns)
                gs_sel = _select_convrot_groupsize_for_dim(int(v.shape[1]), preferred=default_groupsize) if convrot else 0
                if not is_skip and (not convrot or gs_sel is not None):
                    eff_cr = bool(convrot and gs_sel is not None)
                    bundle = quantize_convrot_weight(
                        v.detach(),
                        convrot=eff_cr,
                        convrot_groupsize=int(gs_sel or 256),
                    )
                    assert isinstance(bundle, ConvRotQuantizedWeight)
                    out_tensors[k] = bundle.weight.detach().cpu()
                    out_tensors[f"{pfx}.weight_scale"] = bundle.weight_scale.detach().cpu()
                    if include_comfy_quant_tensors:
                        out_tensors[f"{pfx}.comfy_quant"] = bundle.comfy_quant.detach().cpu()
                    q_specs_for_header[pfx] = {
                        "format": CONVROT_FORMAT_TAG,
                        "convrot": eff_cr,
                        "convrot_groupsize": int(gs_sel or 0) if eff_cr else 0,
                    }
                    continue
            elif k.endswith(".weight") and v.dtype == torch.int8 and f"{k[:-7]}.weight_scale" in raw_sd:
                pfx = k[: -len(".weight")]
                cq_k = f"{pfx}.comfy_quant"
                if cq_k in raw_sd:
                    q_specs_for_header[pfx] = parse_comfy_quant_bytes(raw_sd[cq_k])
                else:
                    q_specs_for_header[pfx] = {
                        "format": CONVROT_FORMAT_TAG,
                        "convrot": bool(convrot),
                        "convrot_groupsize": int(default_groupsize) if convrot else 0,
                    }
            if not include_comfy_quant_tensors and k.endswith(".comfy_quant"):
                continue
            out_tensors[k] = v.detach().cpu()

    base_meta: Dict[str, str] = {"format": "pt"}
    if metadata:
        for mk, mv in metadata.items():
            base_meta[str(mk)] = str(mv)

    # Single-file vs sharded export
    is_dir_target = out_target.endswith(os.sep) or os.path.isdir(out_target) or (
        not out_target.endswith(".safetensors") and not out_target.endswith(".index.json")
    )
    if max_shard_size_bytes is None and not out_target.endswith(".index.json"):
        st_file = (
            os.path.join(out_target, "diffusion_pytorch_model.safetensors")
            if is_dir_target
            else out_target
        )
        os.makedirs(os.path.dirname(st_file) or ".", exist_ok=True)
        hdr_meta = dict(base_meta)
        if include_quantization_metadata and q_specs_for_header:
            hdr_meta["_quantization_metadata"] = make_quantization_metadata(q_specs_for_header)
        write_safetensors_file(st_file, out_tensors, metadata=hdr_meta)
        if config is not None:
            cfg_p = os.path.join(os.path.dirname(st_file), "config.json")
            with open(cfg_p, "w", encoding="utf-8") as cf:
                json.dump(dict(config), cf, indent=2)
        return st_file

    # Multi-shard `.safetensors.index.json` export
    if out_target.endswith(".index.json"):
        out_dir = os.path.dirname(out_target)
        idx_file = out_target
        stem = os.path.basename(out_target)[: -len(".safetensors.index.json")]
        if not stem:
            stem = "diffusion_pytorch_model"
    elif out_target.endswith(".safetensors"):
        out_dir = os.path.dirname(out_target)
        stem = os.path.basename(out_target)[: -len(".safetensors")]
        idx_file = f"{out_target}.index.json"
    else:
        out_dir = out_target
        stem = "diffusion_pytorch_model"
        idx_file = os.path.join(out_dir, f"{stem}.safetensors.index.json")

    os.makedirs(out_dir or ".", exist_ok=True)
    limit = max(1, int(max_shard_size_bytes or (4 * 1024 * 1024 * 1024)))
    shards_bins: List["OrderedDict[str, torch.Tensor]"] = []
    cur_bin: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    cur_bytes = 0
    total_bytes = 0
    for k, t in out_tensors.items():
        nb = int(t.numel()) * int(t.element_size())
        total_bytes += nb
        if cur_bin and (cur_bytes + nb) > limit:
            shards_bins.append(cur_bin)
            cur_bin = OrderedDict()
            cur_bytes = 0
        cur_bin[k] = t
        cur_bytes += nb
    if cur_bin or not shards_bins:
        shards_bins.append(cur_bin)

    num_shards = len(shards_bins)
    weight_map: "OrderedDict[str, str]" = OrderedDict()
    for i, s_bin in enumerate(shards_bins, start=1):
        shard_fn = f"{stem}-{i:05d}-of-{num_shards:05d}.safetensors"
        shard_abs = os.path.join(out_dir, shard_fn)
        sh_q_specs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        for k in s_bin.keys():
            weight_map[k] = shard_fn
            if k.endswith(".weight"):
                pfx = k[:-7]
                if pfx in q_specs_for_header:
                    sh_q_specs[pfx] = q_specs_for_header[pfx]
        sh_meta = dict(base_meta)
        if include_quantization_metadata and sh_q_specs:
            sh_meta["_quantization_metadata"] = make_quantization_metadata(sh_q_specs)
        write_safetensors_file(shard_abs, s_bin, metadata=sh_meta)

    idx_payload = {
        "metadata": {
            "total_size": total_bytes,
            "quantization": "int8_convrot" if convrot else CONVROT_FORMAT_TAG,
        },
        "weight_map": weight_map,
    }
    with open(idx_file, "w", encoding="utf-8") as jf:
        json.dump(idx_payload, jf, indent=2)
    if config is not None:
        cfg_p = os.path.join(out_dir, "config.json")
        with open(cfg_p, "w", encoding="utf-8") as cf:
            json.dump(dict(config), cf, indent=2)
    return idx_file


class RayFP32Linear(nn.Linear):
    """`keep_fp32`-preserving `nn.Linear` subclass (`isinstance(m, nn.Linear) == True`).

    Stores `.weight` and `.bias` in exact `torch.float32` on GPU, computes `F.linear` in full
    `FP32` precision (`x.float()`), and returns `torch.float32` when `x.dtype == torch.float32`
    (preserving `FP32` sinusoidal/timestep chains) or casts back to `x.dtype` (`BF16`/`FP16`)
    when called with reduced-precision hidden states — avoiding ATen mixed-dtype crashes while
    retaining `keep_fp32` precision on sensitive norms, `adaLN`, RoPE, and embeddings.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        nn.Module.__init__(self)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype: torch.dtype = compute_dtype
        w_f32 = weight.detach().to(dtype=torch.float32).reshape(self.out_features, self.in_features).contiguous()
        self.weight = nn.Parameter(w_f32, requires_grad=False)
        if bias is not None:
            b_f32 = bias.detach().to(device=w_f32.device, dtype=torch.float32).reshape(self.out_features).contiguous()
            self.bias = nn.Parameter(b_f32, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dt = x.dtype
        x_f32 = x if orig_dt == torch.float32 else x.float()
        w_f32 = self.weight if self.weight.device == x.device else self.weight.to(device=x.device)
        b_f32 = (
            None
            if self.bias is None
            else (self.bias if self.bias.device == x.device else self.bias.to(device=x.device))
        )
        y = F.linear(x_f32, w_f32, b_f32)
        if orig_dt in (torch.float16, torch.bfloat16):
            return y.to(dtype=orig_dt)
        return y


def project_qkv_convrot(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    *,
    added: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adapter-ready `project_qkv` sharing 1 `ConvRot + INT8` quantization pass across `(Q, K, V)`."""
    if added:
        custom_add = getattr(attn_mod, "project_added_qkv", None)
        if callable(custom_add) and not getattr(custom_add, "_is_ray_bound_qkv", False):
            q, k, v = custom_add(hidden_states)
            return q, k, v
        to_add_qkv = getattr(attn_mod, "to_added_qkv", None)
        if to_add_qkv is not None and (
            getattr(attn_mod, "fused_projections", False) or getattr(attn_mod, "add_q_proj", None) is None
        ):
            q, k, v = to_add_qkv(hidden_states).chunk(3, dim=-1)
            return q, k, v
        q_m = getattr(attn_mod, "add_q_proj", None)
        k_m = getattr(attn_mod, "add_k_proj", None)
        v_m = getattr(attn_mod, "add_v_proj", None)
        if q_m is not None and k_m is not None and v_m is not None:
            q, k, v = project_shared_convrot(hidden_states, (q_m, k_m, v_m))
            return q, k, v
        to_add_kv = getattr(attn_mod, "to_added_kv", None)
        if to_add_kv is not None:
            kv = to_add_kv(hidden_states)
            if kv.shape[-1] == 3 * hidden_states.shape[-1]:
                q, k, v = kv.chunk(3, dim=-1)
                return q, k, v
            k, v = kv.chunk(2, dim=-1)
            return hidden_states, k, v
        raise AttributeError(f"Cannot locate added QKV projections on {type(attn_mod).__name__}")

    custom_qkv = getattr(attn_mod, "project_qkv", None)
    if callable(custom_qkv) and not getattr(custom_qkv, "_is_ray_bound_qkv", False):
        q, k, v = custom_qkv(hidden_states)
        return q, k, v

    to_qkv = getattr(attn_mod, "to_qkv", None)
    if to_qkv is not None and (
        getattr(attn_mod, "fused_projections", False)
        or (
            getattr(attn_mod, "to_q", None) is None
            and getattr(attn_mod, "q_proj", None) is None
            and getattr(attn_mod, "q", None) is None
            and getattr(attn_mod, "wq", None) is None
        )
    ):
        q, k, v = to_qkv(hidden_states).chunk(3, dim=-1)
        return q, k, v
    if hasattr(attn_mod, "qkv") and callable(attn_mod.qkv):
        q, k, v = attn_mod.qkv(hidden_states).chunk(3, dim=-1)
        return q, k, v

    if isinstance(attn_mod, nn.ModuleDict) and "q" in attn_mod and "k" in attn_mod and "v" in attn_mod:
        q, k, v = project_shared_convrot(hidden_states, (attn_mod["q"], attn_mod["k"], attn_mod["v"]))
        return q, k, v

    q_m = (
        getattr(attn_mod, "to_q", None)
        or getattr(attn_mod, "q_proj", None)
        or getattr(attn_mod, "q", None)
        or getattr(attn_mod, "wq", None)
    )
    k_m = (
        getattr(attn_mod, "to_k", None)
        or getattr(attn_mod, "k_proj", None)
        or getattr(attn_mod, "k", None)
        or getattr(attn_mod, "wk", None)
    )
    v_m = (
        getattr(attn_mod, "to_v", None)
        or getattr(attn_mod, "v_proj", None)
        or getattr(attn_mod, "v", None)
        or getattr(attn_mod, "wv", None)
    )
    if q_m is None or k_m is None or v_m is None:
        proj_dict = getattr(attn_mod, "proj", None)
        if isinstance(proj_dict, nn.ModuleDict) and "q" in proj_dict and "k" in proj_dict and "v" in proj_dict:
            q, k, v = project_shared_convrot(hidden_states, (proj_dict["q"], proj_dict["k"], proj_dict["v"]))
            return q, k, v
        raise AttributeError(f"Cannot locate (to_q, to_k, to_v) or fused qkv on {type(attn_mod).__name__}")
    q, k, v = project_shared_convrot(hidden_states, (q_m, k_m, v_m))
    return q, k, v


def _locate_qkv_triplet(attn_mod: nn.Module) -> Optional[Tuple[nn.Module, nn.Module, nn.Module]]:
    if isinstance(attn_mod, nn.ModuleDict) and "q" in attn_mod and "k" in attn_mod and "v" in attn_mod:
        return attn_mod["q"], attn_mod["k"], attn_mod["v"]
    for qa, ka, va in (("to_q", "to_k", "to_v"), ("q_proj", "k_proj", "v_proj"), ("q", "k", "v"), ("wq", "wk", "wv")):
        qm, km, vm = getattr(attn_mod, qa, None), getattr(attn_mod, ka, None), getattr(attn_mod, va, None)
        if qm is not None and km is not None and vm is not None:
            return qm, km, vm
    proj_dict = getattr(attn_mod, "proj", None)
    if isinstance(proj_dict, nn.ModuleDict) and "q" in proj_dict and "k" in proj_dict and "v" in proj_dict:
        return proj_dict["q"], proj_dict["k"], proj_dict["v"]
    return None


def _locate_attn_gate_linear(attn_mod: nn.Module) -> Optional[nn.Module]:
    for ga in ("gate", "to_gate_logits", "gate_proj", "g_proj"):
        gm = getattr(attn_mod, ga, None)
        if isinstance(gm, (nn.Linear, RayConvRotLinear)):
            return gm
    return None


def bind_convrot_qkv_hook(attn_mod: nn.Module) -> nn.Module:
    """Attaches `.project_qkv(x)`, optional `.project_added_qkv(x)` (MMDiT), and optional `.project_qkv_gate(x)`
    (`4`-way `(Q, K, V, gate)` sharing `1` `ConvRot + INT8` pass = `-75%` traffic) onto `attn_mod`."""
    fn_qkv = lambda x, _m=attn_mod: project_qkv_convrot(_m, x, added=False)
    fn_qkv._is_ray_bound_qkv = True  # type: ignore[attr-defined]
    attn_mod.project_qkv = fn_qkv  # type: ignore[attr-defined]
    if getattr(attn_mod, "add_q_proj", None) is not None or getattr(attn_mod, "to_added_qkv", None) is not None:
        fn_add = lambda x, _m=attn_mod: project_qkv_convrot(_m, x, added=True)
        fn_add._is_ray_bound_qkv = True  # type: ignore[attr-defined]
        attn_mod.project_added_qkv = fn_add  # type: ignore[attr-defined]
    triplet = _locate_qkv_triplet(attn_mod)
    gate_m = _locate_attn_gate_linear(attn_mod)
    if triplet is not None and gate_m is not None:
        q_m, k_m, v_m = triplet
        fn_gate = lambda x, _mods=(q_m, k_m, v_m, gate_m): project_shared_convrot(x, _mods)
        fn_gate._is_ray_bound_qkv = True  # type: ignore[attr-defined]
        attn_mod.project_qkv_gate = fn_gate  # type: ignore[attr-defined]
    return attn_mod


def bind_all_convrot_qkv_hooks(model: nn.Module) -> int:
    """Walks `model` and binds `.project_qkv` / `.project_added_qkv` / `.project_qkv_gate` onto attention
    submodules plus `.project_qkv_mlp` (`4`-way `(to_q, to_k, to_v, proj_mlp)`) onto single-stream MMDiT blocks."""
    bound = 0
    for sub_m in model.modules():
        if sub_m is model:
            continue
        matched = False
        triplet = _locate_qkv_triplet(sub_m)
        if triplet is not None and any(isinstance(t_m, RayConvRotLinear) for t_m in triplet):
            bind_convrot_qkv_hook(sub_m)
            matched = True
        elif isinstance(getattr(sub_m, "to_qkv", None), RayConvRotLinear) or isinstance(
            getattr(sub_m, "qkv", None), RayConvRotLinear
        ):
            bind_convrot_qkv_hook(sub_m)
            matched = True
        if matched:
            bound += 1

        # Single-stream hybrid MMDiT block (`FluxSingleTransformerBlock` / `HunyuanVideoSingleTransformerBlock`):
        # `sub_m.attn.{to_q, to_k, to_v}` + `sub_m.proj_mlp` all consume `norm_hidden_states`!
        blk_attn = getattr(sub_m, "attn", None)
        proj_mlp = getattr(sub_m, "proj_mlp", None)
        if blk_attn is not None and isinstance(proj_mlp, RayConvRotLinear):
            blk_trip = _locate_qkv_triplet(blk_attn)
            if blk_trip is not None and any(isinstance(t_m, RayConvRotLinear) for t_m in blk_trip):
                qm, km, vm = blk_trip
                sub_m.project_qkv_mlp = (  # type: ignore[attr-defined]
                    lambda x, _mods=(qm, km, vm, proj_mlp): project_shared_convrot(x, _mods)
                )
    return bound


_FFN_PAIR_SPECS: Tuple[Tuple[str, str, Optional[str]], ...] = (
    ("w1", "w3", "w2"),
    ("gate_proj", "up_proj", "down_proj"),
    ("gate", "up", "down"),
    ("gate_layer", "proj", "out"),
    ("fc1_g", "fc1_u", "fc2"),
    ("wi_0", "wi_1", "wo"),
)


def _locate_ffn_swiglu_modules(
    ffn_mod: nn.Module,
) -> Optional[Tuple[nn.Module, nn.Module, Optional[nn.Module], str]]:
    if isinstance(ffn_mod, nn.ModuleDict):
        for g_name, u_name, d_name in _FFN_PAIR_SPECS:
            if g_name in ffn_mod and u_name in ffn_mod:
                d_mod = ffn_mod[d_name] if (d_name is not None and d_name in ffn_mod) else None
                return ffn_mod[g_name], ffn_mod[u_name], d_mod, f"{g_name}_{u_name}"
        return None
    for g_name, u_name, d_name in _FFN_PAIR_SPECS:
        gm = getattr(ffn_mod, g_name, None)
        um = getattr(ffn_mod, u_name, None)
        if isinstance(gm, (nn.Linear, RayConvRotLinear)) and isinstance(um, (nn.Linear, RayConvRotLinear)):
            dm = getattr(ffn_mod, d_name, None) if d_name is not None else None
            return gm, um, dm if isinstance(dm, nn.Module) else None, f"{g_name}_{u_name}"
    return None


def project_ffn_convrot(
    ffn_mod: nn.Module,
    hidden_states: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Executes unfused 2-projection gated FFN / SwiGLU inputs (`(w1, w3)`, `(gate_proj, up_proj)`, `(gate, up)`)
    sharing **1** `ConvRot + INT8` quantization pass (`MaxDiff = 0.0`, `-50%` quantizer HBM traffic)."""
    located = _locate_ffn_swiglu_modules(ffn_mod)
    if located is None:
        raise AttributeError(
            f"Cannot locate gated FFN pair ((w1, w3), (gate_proj, up_proj), or (gate, up)) on {type(ffn_mod).__name__}"
        )
    gate_m, up_m, _, _ = located
    g_out, u_out = project_shared_convrot(hidden_states, (gate_m, up_m))
    return g_out, u_out


def forward_swiglu_convrot(
    ffn_mod: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Executes `down(F.silu(gate(x)) * up(x))` sharing 1-pass `ConvRot + INT8` input quantization across
    `(gate, up)` and fusing `silu` + `mul_` in-place during eager inference (`0` extra `[B, S, D_ff]` buffer)."""
    located = _locate_ffn_swiglu_modules(ffn_mod)
    if located is None or located[2] is None:
        raise AttributeError(f"Cannot locate complete SwiGLU (gate, up, down) triplet on {type(ffn_mod).__name__}")
    gate_m, up_m, down_m, _ = located
    assert down_m is not None
    g_out, u_out = project_shared_convrot(hidden_states, (gate_m, up_m))
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return down_m(F.silu(g_out) * u_out)
    F.silu(g_out, inplace=True)
    g_out.mul_(u_out)
    return down_m(g_out)


def _is_safe_pure_swiglu_forward(ffn_mod: nn.Module) -> bool:
    """Returns `True` iff `ffn_mod` is a standard single-input `SiLU` SwiGLU block (never overriding custom
    activations like `MOSS` `SiTU` or multi-argument modulated FFNs)."""
    cls_low = type(ffn_mod).__name__.lower()
    if "moss" in cls_low or "situ" in cls_low or "geglu" in cls_low:
        return False
    for act_attr in ("act", "act_fn", "activation", "nonlinearity"):
        act_v = getattr(ffn_mod, act_attr, None)
        if act_v is not None and not isinstance(act_v, nn.SiLU):
            return False
    orig_fwd = getattr(ffn_mod, "_ray_convrot_orig_ffn_forward", getattr(ffn_mod, "forward", None))
    if orig_fwd is None or isinstance(ffn_mod, nn.ModuleDict):
        return False
    try:
        sig = inspect.signature(orig_fwd)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        req_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
        if len(req_pos) != 1 or len(pos_params) > 1:
            return False
    except (TypeError, ValueError):
        return False
    return True


def bind_convrot_ffn_hook(
    ffn_mod: nn.Module,
    *,
    wrap_forward: bool = True,
) -> nn.Module:
    """Attaches `.project_ffn(x)` onto `ffn_mod` and (when safe & `wrap_forward=True`) patches `.forward(x)`
    to share 1-pass `ConvRot + INT8` quantization across SwiGLU `(w1, w3)` / `(gate_proj, up_proj)` / `(gate, up)`."""
    located = _locate_ffn_swiglu_modules(ffn_mod)
    if located is None:
        return ffn_mod
    gate_m, up_m, down_m, _ = located
    ffn_mod.project_ffn = (  # type: ignore[attr-defined]
        lambda x, _gm=gate_m, _um=up_m: project_shared_convrot(x, (_gm, _um))
    )
    if wrap_forward and down_m is not None and _is_safe_pure_swiglu_forward(ffn_mod):
        if not hasattr(ffn_mod, "_ray_convrot_orig_ffn_forward"):
            ffn_mod._ray_convrot_orig_ffn_forward = ffn_mod.forward  # type: ignore[attr-defined]

        def _wrapped_ffn_fwd(x: torch.Tensor, _gm: nn.Module = gate_m, _um: nn.Module = up_m, _dm: nn.Module = down_m) -> torch.Tensor:
            g_out, u_out = project_shared_convrot(x, (_gm, _um))
            if torch.is_grad_enabled() or torch.compiler.is_compiling():
                return _dm(F.silu(g_out) * u_out)
            F.silu(g_out, inplace=True)
            g_out.mul_(u_out)
            return _dm(g_out)

        ffn_mod._ray_convrot_wrapped_ffn_forward = _wrapped_ffn_fwd  # type: ignore[attr-defined]
        ffn_mod.forward = _wrapped_ffn_fwd  # type: ignore[method-assign]
    return ffn_mod


def bind_all_convrot_ffn_hooks(
    model: nn.Module,
    *,
    wrap_forward: bool = True,
) -> int:
    """Walks `model` and binds `.project_ffn(x)` (plus safe SwiGLU `.forward` sharing) onto all gated FFN submodules
    holding `>= 2` `RayConvRotLinear` siblings."""
    bound = 0
    for sub_m in model.modules():
        if sub_m is model:
            continue
        located = _locate_ffn_swiglu_modules(sub_m)
        if located is None:
            continue
        gate_m, up_m, _, _ = located
        if isinstance(gate_m, RayConvRotLinear) and isinstance(up_m, RayConvRotLinear):
            bind_convrot_ffn_hook(sub_m, wrap_forward=wrap_forward)
            bound += 1
    return bound


def bind_all_convrot_hooks(
    model: nn.Module,
    *,
    bind_qkv: bool = True,
    bind_ffn: bool = True,
    wrap_ffn_forward: bool = True,
) -> Dict[str, int]:
    """Binds all sub-block `ConvRot` shared-input hooks (`QKV`, `QKV+gate`, `QKV+MLP`, and `SwiGLU FFN`) on `model`."""
    qkv_n = bind_all_convrot_qkv_hooks(model) if bind_qkv else 0
    ffn_n = bind_all_convrot_ffn_hooks(model, wrap_forward=wrap_ffn_forward) if bind_ffn else 0
    return {"qkv": qkv_n, "ffn": ffn_n}


def unbind_all_convrot_hooks(model: nn.Module) -> int:
    """Restores any wrapped SwiGLU `.forward` methods and removes bound `.project_*` hooks (`MaxDiff = 0.0` restore)."""
    restored = 0
    for sub_m in model.modules():
        had_any = False
        if hasattr(sub_m, "_ray_convrot_orig_ffn_forward"):
            orig_ffn = sub_m._ray_convrot_orig_ffn_forward
            wrapped_ffn = getattr(sub_m, "_ray_convrot_wrapped_ffn_forward", None)
            if hasattr(sub_m, "_ray_attn_krea_orig_mlp_forward") and (
                wrapped_ffn is None or sub_m._ray_attn_krea_orig_mlp_forward is wrapped_ffn
            ):
                sub_m._ray_attn_krea_orig_mlp_forward = orig_ffn
            else:
                sub_m.forward = orig_ffn  # type: ignore[method-assign]
            delattr(sub_m, "_ray_convrot_orig_ffn_forward")
            if hasattr(sub_m, "_ray_convrot_wrapped_ffn_forward"):
                delattr(sub_m, "_ray_convrot_wrapped_ffn_forward")
            had_any = True
        for hook_attr in (
            "project_qkv",
            "project_added_qkv",
            "project_qkv_gate",
            "project_qkv_mlp",
            "project_ffn",
        ):
            if hook_attr in sub_m.__dict__:
                del sub_m.__dict__[hook_attr]
                had_any = True
        if had_any:
            restored += 1
    return restored


@dataclass
class _ConvRotStreamPlanEntry:
    kind: str  # `"direct"` or `"concat"`
    src_raw_keys: Tuple[str, ...]
    row_slice: Optional[Tuple[int, int]] = None
    swap_halves: bool = False


@dataclass
class ConvRotMountReport:
    """Summary returned by `mount_convrot_into_dit` / `load_convrot_dit(..., return_report=True)`."""

    family: str
    source_dialect: str
    target_dialect: str
    direction: str
    num_shards: int = 1
    mounted_convrot_linears: int = 0
    mounted_fp32_linears: int = 0
    mounted_dense_linears: int = 0
    mounted_parameters: int = 0
    zero_dequant_splits: int = 0
    zero_dequant_concats: int = 0
    zero_dequant_swaps: int = 0
    gpu_fallback_concats: int = 0
    groupsize_histogram: Dict[int, int] = field(default_factory=dict)
    missing_keys: List[str] = field(default_factory=list)
    unexpected_keys: List[str] = field(default_factory=list)

    @property
    def mounted_linears(self) -> int:
        return self.mounted_convrot_linears + self.mounted_fp32_linears + self.mounted_dense_linears


def _build_convrot_stream_plan(
    rdr: RayConvRotSafetensorsReader,
    *,
    family: str,
    direction: str,
    target_model: Optional[nn.Module],
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: bool = False,
) -> Tuple["OrderedDict[str, _ConvRotStreamPlanEntry]", int, int]:
    """Builds a `0 B` tensor-data streaming remap plan mapping target keys to `(shard, row_slice, swap)`."""
    from .gguf_remap import _collect_target_shapes, _infer_split_sizes, remap_gguf_key, strip_dit_prefix

    plan: "OrderedDict[str, _ConvRotStreamPlanEntry]" = OrderedDict()
    zd_splits = 0
    zd_swaps = 0
    logical_keys = rdr.logical_weight_keys()

    if direction == "identity":
        for raw_k in logical_keys:
            clean_k = strip_dit_prefix(raw_k)
            plan[clean_k] = _ConvRotStreamPlanEntry(kind="direct", src_raw_keys=(raw_k,))
        return plan, 0, 0

    target_shapes = _collect_target_shapes(target_model)
    single_split = True
    if target_shapes and any(".to_qkv_mlp_proj." in k for k in target_shapes):
        single_split = False

    if direction == "comfy_to_diffusers":
        for raw_k in logical_keys:
            clean_k = strip_dit_prefix(raw_k)
            mapped = remap_gguf_key(clean_k, family=family, direction="comfy_to_diffusers", single_block_split=single_split)
            t_info = rdr.tensor_map[raw_k]
            if isinstance(mapped, tuple):
                total_rows = int(t_info.shape[0])
                in_f = int(t_info.shape[1]) if len(t_info.shape) >= 2 else total_rows // max(1, len(mapped))
                sizes = _infer_split_sizes(
                    total_rows,
                    in_f,
                    mapped,
                    target_shapes=target_shapes,
                    split_hints=split_hints,
                    src_key=clean_k,
                )
                cur_r = 0
                for dk, sz in zip(mapped, sizes):
                    plan[dk] = _ConvRotStreamPlanEntry(
                        kind="direct",
                        src_raw_keys=(raw_k,),
                        row_slice=(cur_r, cur_r + sz),
                    )
                    cur_r += sz
                if raw_k.endswith(".weight"):
                    zd_splits += 1
                continue

            need_swap = (
                family == "minimax_h3"
                and swap_minimax_swiglu
                and clean_k.endswith((".mlp.fc1.weight", ".mlp.fc1.bias"))
            ) or (
                swap_final_adaln_halves
                and clean_k.endswith(("final_layer.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.1.bias"))
            )
            if need_swap and raw_k.endswith(".weight"):
                zd_swaps += 1
            plan[mapped] = _ConvRotStreamPlanEntry(
                kind="direct",
                src_raw_keys=(raw_k,),
                swap_halves=bool(need_swap),
            )
        return plan, zd_splits, zd_swaps

    # `diffusers_to_comfy`
    def _part_order_rank(src_clean: str) -> int:
        stem = src_clean.rsplit(".", 1)[0] if "." in src_clean else src_clean
        if stem.endswith((".to_q", ".add_q_proj", ".w1", ".gate_proj")):
            return 0
        if stem.endswith((".to_k", ".add_k_proj")):
            return 1
        if stem.endswith((".to_v", ".add_v_proj", ".w3", ".up_proj")):
            return 2
        if stem.endswith(".proj_mlp"):
            return 3
        return 0

    fusion_groups: "OrderedDict[str, List[Tuple[int, str, str]]]" = OrderedDict()
    for raw_k in logical_keys:
        clean_k = strip_dit_prefix(raw_k)
        dst_k = remap_gguf_key(clean_k, family=family, direction="diffusers_to_comfy")
        assert isinstance(dst_k, str)
        stem_src = clean_k.rsplit(".", 1)[0] if "." in clean_k else clean_k
        is_part_of_fused = (
            (family in ("flux", "flux2", "hunyuan_video") and stem_src.endswith((".to_q", ".to_k", ".to_v", ".add_q_proj", ".add_k_proj", ".add_v_proj", ".proj_mlp")))
            or (family == "sd3" and stem_src.endswith((".to_q", ".to_k", ".to_v", ".add_q_proj", ".add_k_proj", ".add_v_proj")))
            or (family == "minimax_h3" and stem_src.endswith((".to_q", ".to_k", ".to_v")))
            or (family == "zimage" and stem_src.endswith((".attention.to_q", ".attention.to_k", ".attention.to_v", ".feed_forward.w1", ".feed_forward.w3")))
            or (family in ("krea", "qwen_image") and stem_src.endswith((".attn.to_q", ".attn.to_k", ".attn.to_v")))
        )
        if is_part_of_fused:
            fusion_groups.setdefault(dst_k, []).append((_part_order_rank(clean_k), clean_k, raw_k))
        else:
            need_swap = (
                family == "minimax_h3"
                and swap_minimax_swiglu
                and clean_k.endswith((".ff.net.0.proj.weight", ".ff.net.0.proj.bias"))
            ) or (
                swap_final_adaln_halves and clean_k.endswith(("norm_out.linear.weight", "norm_out.linear.bias"))
            )
            if need_swap and raw_k.endswith(".weight"):
                zd_swaps += 1
            plan[dst_k] = _ConvRotStreamPlanEntry(
                kind="direct",
                src_raw_keys=(raw_k,),
                swap_halves=bool(need_swap),
            )

    for dst_k, entries in fusion_groups.items():
        entries_sorted = sorted(entries, key=lambda item: item[0])
        plan[dst_k] = _ConvRotStreamPlanEntry(
            kind="concat",
            src_raw_keys=tuple(e[2] for e in entries_sorted),
        )
    return plan, zd_splits, zd_swaps


def mount_convrot_into_dit(
    model: nn.Module,
    reader_or_path: Union[str, os.PathLike[str], RayConvRotSafetensorsReader],
    *,
    family: Optional[str] = None,
    direction: str = "auto",
    device: Union[str, torch.device] = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    keep_fp32: bool = True,
    keep_fp32_patterns: Sequence[str] = (),
    preserve_checkpoint_fp32: bool = True,
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: Optional[bool] = None,
    strict: bool = False,
    vram_budget_bytes: Optional[int] = None,
    vram_budget_gib: Optional[float] = None,
) -> ConvRotMountReport:
    """Streams single-file or sharded `.comfy_quant` / `_quantization_metadata` `.safetensors` directly into `model`
    (`meta`, CPU, or GPU) layer-by-layer with **`0 B` intermediate `state_dict` RAM spike**."""
    from .gguf import should_keep_fp32_parameter
    from .gguf_remap import _replace_submodule, detect_gguf_dit_layout, strip_dit_prefix

    dev = torch.device(device)
    eff_vram_budget: Optional[int] = None
    if vram_budget_bytes is not None:
        eff_vram_budget = int(vram_budget_bytes)
    elif vram_budget_gib is not None:
        eff_vram_budget = int(float(vram_budget_gib) * (1024**3))

    def _select_qweight_stream_device(qw_nbytes: int) -> torch.device:
        if dev.type != "cuda" or eff_vram_budget is None or not torch.cuda.is_available():
            return dev
        # Leave staging/aux headroom so initial load never OOMs before `ConvRotBlockPrefetcher` packs slabs
        headroom = min(max(64 * 1024 * 1024, int(eff_vram_budget * 0.15)), int(eff_vram_budget * 0.45))
        if torch.cuda.memory_allocated(dev) + int(qw_nbytes) > max(0, eff_vram_budget - headroom):
            return torch.device("cpu")
        return dev

    owns_reader = not isinstance(reader_or_path, RayConvRotSafetensorsReader)
    rdr: RayConvRotSafetensorsReader = (
        open_convrot_safetensors(reader_or_path) if owns_reader else reader_or_path  # type: ignore[arg-type]
    )

    try:
        src_layout = detect_gguf_dit_layout(rdr.logical_weight_keys(), arch_hint=family, config=rdr.config)
        fam = (family or src_layout.family).strip().lower()
        tgt_layout = detect_gguf_dit_layout(model, arch_hint=fam)

        dir_norm = direction.strip().lower()
        if dir_norm == "auto":
            if src_layout.dialect == tgt_layout.dialect:
                dir_norm = "identity"
            elif src_layout.dialect == "comfy" and tgt_layout.dialect == "diffusers":
                dir_norm = "comfy_to_diffusers"
            else:
                dir_norm = "diffusers_to_comfy"

        if swap_final_adaln_halves is None:
            norm_out_mod = getattr(model, "norm_out", None)
            swap_final_adaln_halves = type(norm_out_mod).__name__ == "AdaLayerNormContinuous"

        plan, zd_splits, zd_swaps = _build_convrot_stream_plan(
            rdr,
            family=fam,
            direction=dir_norm,
            target_model=model,
            split_hints=split_hints,
            swap_minimax_swiglu=swap_minimax_swiglu,
            swap_final_adaln_halves=bool(swap_final_adaln_halves),
        )

        mod_dict: Dict[str, nn.Module] = {strip_dit_prefix(k): m for k, m in model.named_modules() if k}
        param_map: Dict[str, Tuple[nn.Module, str, bool]] = {}
        non_persistent_keys: set[str] = set()
        for mod_path, sub_m in model.named_modules():
            clean_mp = strip_dit_prefix(mod_path)
            pfx = f"{clean_mp}." if clean_mp else ""
            non_pers = getattr(sub_m, "_non_persistent_buffers_set", set())
            for p_local, _ in sub_m.named_parameters(recurse=False):
                param_map[f"{pfx}{p_local}"] = (sub_m, p_local, True)
            for b_local, _ in sub_m.named_buffers(recurse=False):
                full_bk = f"{pfx}{b_local}"
                param_map[full_bk] = (sub_m, b_local, False)
                if b_local in non_pers:
                    non_persistent_keys.add(full_bk)

        consumed: set[str] = set()
        mounted_cr = 0
        mounted_fp32_lin = 0
        mounted_dense_lin = 0
        mounted_params = 0
        zd_concats = 0
        fb_concats = 0
        gs_hist: Dict[int, int] = {}
        explicit_fp32_only = tuple(keep_fp32_patterns)

        def _stream_plan_tensor(entry: _ConvRotStreamPlanEntry, target_dt: Optional[torch.dtype]) -> torch.Tensor:
            if entry.kind == "direct":
                return rdr.stream_tensor(
                    entry.src_raw_keys[0],
                    device=dev,
                    dtype=target_dt,
                    row_slice=entry.row_slice,
                    swap_halves=entry.swap_halves,
                )
            parts: List[torch.Tensor] = []
            for sk in entry.src_raw_keys:
                if sk.endswith(".weight") and sk[:-7] in rdr.layer_specs:
                    sp = rdr.layer_specs[sk[:-7]]
                    lin_tmp = rdr.stream_convrot_linear(sp.prefix, device=dev, compute_dtype=target_dt or compute_dtype)
                    parts.append(lin_tmp.unpack_weight(target_dt or compute_dtype))
                else:
                    parts.append(rdr.stream_tensor(sk, device=dev, dtype=target_dt))
            return torch.cat(parts, dim=0).contiguous()

        # 1. Stream linear submodules directly from `mmap` -> GPU (`RayConvRotLinear` / `RayFP32Linear` / `nn.Linear`)
        for mod_name, sub_m in list(mod_dict.items()):
            if not isinstance(sub_m, (nn.Linear, RayConvRotLinear)):
                continue
            w_key = f"{mod_name}.weight"
            b_key = f"{mod_name}.bias"
            if w_key not in plan:
                continue
            w_entry = plan[w_key]
            consumed.add(w_key)

            keep_fp32_mod = should_keep_fp32_parameter(
                mod_name,
                extra_patterns=keep_fp32_patterns,
                include_defaults=keep_fp32,
            )
            force_lin_fp32 = bool(explicit_fp32_only) and should_keep_fp32_parameter(
                mod_name, extra_patterns=explicit_fp32_only, include_defaults=False
            )
            lin_dt = torch.float32 if force_lin_fp32 else compute_dtype

            b_entry = plan.get(b_key)
            if b_entry is not None:
                consumed.add(b_key)

            if w_entry.kind == "direct":
                raw_w_key = w_entry.src_raw_keys[0]
                src_pfx = raw_w_key[:-7] if raw_w_key.endswith(".weight") else raw_w_key
                if src_pfx in rdr.layer_specs:
                    spec = rdr.layer_specs[src_pfx]
                    bias_dt = torch.float32 if keep_fp32_mod else compute_dtype
                    b_tensor = _stream_plan_tensor(b_entry, bias_dt).reshape(-1) if b_entry is not None else None
                    est_rows = (
                        int(w_entry.row_slice[1] - w_entry.row_slice[0])
                        if w_entry.row_slice is not None
                        else int(spec.shape[0])
                    )
                    qw_dev = _select_qweight_stream_device(est_rows * int(spec.shape[1]))
                    qw = rdr.stream_tensor(
                        spec.weight_key,
                        device=qw_dev,
                        dtype=torch.int8,
                        row_slice=w_entry.row_slice,
                        swap_halves=w_entry.swap_halves,
                    )
                    sc_info = rdr.tensor_map[spec.scale_key]
                    if sc_info.numel == spec.shape[0] and len(sc_info.shape) >= 1:
                        ws = rdr.stream_tensor(
                            spec.scale_key,
                            device=dev,
                            dtype=torch.float32,
                            row_slice=w_entry.row_slice,
                            swap_halves=w_entry.swap_halves,
                        ).reshape(-1, 1)
                    else:
                        ws = rdr.stream_tensor(spec.scale_key, device=dev, dtype=torch.float32)

                    new_lin: nn.Module = RayConvRotLinear(
                        in_features=int(qw.shape[1]),
                        out_features=int(qw.shape[0]),
                        qweight=qw,
                        weight_scale=ws,
                        bias=b_tensor,
                        convrot=spec.convrot,
                        convrot_groupsize=spec.convrot_groupsize if spec.convrot else 256,
                        compute_dtype=lin_dt,
                    )
                    _replace_submodule(model, mod_name, new_lin)
                    mounted_cr += 1
                    gs_key = spec.convrot_groupsize if spec.convrot else 0
                    gs_hist[gs_key] = gs_hist.get(gs_key, 0) + 1
                    param_map.pop(w_key, None)
                    param_map.pop(b_key, None)
                    param_map.pop(f"{mod_name}.qweight", None)
                    param_map.pop(f"{mod_name}.weight_scale", None)
                    continue

                # Unquantized `nn.Linear` in checkpoint: check `keep_fp32` / `preserve_checkpoint_fp32`!
                src_w_dt = rdr.tensor_map[raw_w_key].torch_dtype
                use_fp32_lin = keep_fp32_mod or (preserve_checkpoint_fp32 and src_w_dt == torch.float32)
                if use_fp32_lin:
                    w_f32 = _stream_plan_tensor(w_entry, torch.float32)
                    b_f32 = _stream_plan_tensor(b_entry, torch.float32).reshape(-1) if b_entry is not None else None
                    new_lin = RayFP32Linear(
                        in_features=int(w_f32.shape[1]),
                        out_features=int(w_f32.shape[0]),
                        weight=w_f32,
                        bias=b_f32,
                        compute_dtype=compute_dtype,
                    )
                    _replace_submodule(model, mod_name, new_lin)
                    mounted_fp32_lin += 1
                else:
                    w_dense = _stream_plan_tensor(w_entry, compute_dtype)
                    b_dense = _stream_plan_tensor(b_entry, compute_dtype).reshape(-1) if b_entry is not None else None
                    dense_lin = nn.Linear(int(w_dense.shape[1]), int(w_dense.shape[0]), bias=(b_dense is not None), device="meta")
                    dense_lin.weight = nn.Parameter(w_dense.contiguous(), requires_grad=False)
                    if b_dense is not None:
                        dense_lin.bias = nn.Parameter(b_dense.contiguous(), requires_grad=False)
                    _replace_submodule(model, mod_name, dense_lin)
                    mounted_dense_lin += 1
                param_map.pop(w_key, None)
                param_map.pop(b_key, None)
                continue

            # `w_entry.kind == "concat"` (`diffusers_to_comfy` fused QKV / `linear1` concatenation!)
            src_pfxs = [sk[:-7] if sk.endswith(".weight") else sk for sk in w_entry.src_raw_keys]
            if all(sp in rdr.layer_specs for sp in src_pfxs):
                specs_cat = [rdr.layer_specs[sp] for sp in src_pfxs]
                sp0 = specs_cat[0]
                same_rot = all(
                    s.convrot == sp0.convrot
                    and s.convrot_groupsize == sp0.convrot_groupsize
                    and s.shape[1] == sp0.shape[1]
                    for s in specs_cat
                )
                bias_dt = torch.float32 if keep_fp32_mod else compute_dtype
                b_tensor = _stream_plan_tensor(b_entry, bias_dt).reshape(-1) if b_entry is not None else None
                if same_rot:
                    tot_rows = sum(s.shape[0] for s in specs_cat)
                    in_f = sp0.shape[1]
                    qw_dev = _select_qweight_stream_device(tot_rows * in_f)
                    qw_cat = torch.empty((tot_rows, in_f), dtype=torch.int8, device=qw_dev)
                    ws_cat = torch.empty((tot_rows, 1), dtype=torch.float32, device=dev)
                    cur_r = 0
                    for s in specs_cat:
                        nr = s.shape[0]
                        qw_part = rdr.stream_tensor(s.weight_key, device=qw_dev, dtype=torch.int8)
                        qw_cat[cur_r : cur_r + nr].copy_(qw_part)
                        sc_part = rdr.stream_tensor(s.scale_key, device=dev, dtype=torch.float32)
                        if sc_part.numel() == nr:
                            ws_cat[cur_r : cur_r + nr].copy_(sc_part.reshape(nr, 1))
                        else:
                            ws_cat[cur_r : cur_r + nr].fill_(float(sc_part.reshape(-1)[0].item()))
                        cur_r += nr
                    new_lin = RayConvRotLinear(
                        in_features=in_f,
                        out_features=tot_rows,
                        qweight=qw_cat,
                        weight_scale=ws_cat,
                        bias=b_tensor,
                        convrot=sp0.convrot,
                        convrot_groupsize=sp0.convrot_groupsize if sp0.convrot else 256,
                        compute_dtype=lin_dt,
                    )
                    zd_concats += 1
                    gs_key = sp0.convrot_groupsize if sp0.convrot else 0
                else:
                    w_fused = _stream_plan_tensor(w_entry, compute_dtype)
                    gs_fb = _select_convrot_groupsize_for_dim(int(w_fused.shape[1]), preferred=256)
                    new_lin = RayConvRotLinear.from_float(
                        w_fused,
                        bias=b_tensor,
                        convrot=(gs_fb is not None),
                        convrot_groupsize=int(gs_fb or 256),
                        compute_dtype=lin_dt,
                    )
                    fb_concats += 1
                    gs_key = int(gs_fb or 0)
                _replace_submodule(model, mod_name, new_lin)
                mounted_cr += 1
                gs_hist[gs_key] = gs_hist.get(gs_key, 0) + 1
            else:
                any_f32 = any(rdr.tensor_map[sk].torch_dtype == torch.float32 for sk in w_entry.src_raw_keys)
                use_fp32_lin = keep_fp32_mod or (preserve_checkpoint_fp32 and any_f32)
                if use_fp32_lin:
                    w_f32 = _stream_plan_tensor(w_entry, torch.float32)
                    b_f32 = _stream_plan_tensor(b_entry, torch.float32).reshape(-1) if b_entry is not None else None
                    new_lin = RayFP32Linear(
                        in_features=int(w_f32.shape[1]),
                        out_features=int(w_f32.shape[0]),
                        weight=w_f32,
                        bias=b_f32,
                        compute_dtype=compute_dtype,
                    )
                    _replace_submodule(model, mod_name, new_lin)
                    mounted_fp32_lin += 1
                else:
                    w_dense = _stream_plan_tensor(w_entry, compute_dtype)
                    b_dense = _stream_plan_tensor(b_entry, compute_dtype).reshape(-1) if b_entry is not None else None
                    dense_lin = nn.Linear(int(w_dense.shape[1]), int(w_dense.shape[0]), bias=(b_dense is not None), device="meta")
                    dense_lin.weight = nn.Parameter(w_dense.contiguous(), requires_grad=False)
                    if b_dense is not None:
                        dense_lin.bias = nn.Parameter(b_dense.contiguous(), requires_grad=False)
                    _replace_submodule(model, mod_name, dense_lin)
                    mounted_dense_lin += 1
            param_map.pop(w_key, None)
            param_map.pop(b_key, None)

        # 2. Stream remaining non-linear parameters & buffers (`Conv2d/3d`, `RMSNorm`, `LayerNorm`, `scale_shift_table`, RoPE)
        for p_key, (owner_mod, attr_name, is_param) in list(param_map.items()):
            cand_key = p_key
            if cand_key not in plan:
                if cand_key.endswith(".scale") and (cand_key[:-6] + ".weight") in plan:
                    cand_key = cand_key[:-6] + ".weight"
                elif cand_key.endswith(".weight") and (cand_key[:-7] + ".scale") in plan:
                    cand_key = cand_key[:-7] + ".scale"
                else:
                    continue
            p_entry = plan[cand_key]
            consumed.add(cand_key)

            src_first_dt = rdr.tensor_map[p_entry.src_raw_keys[0]].torch_dtype
            is_float_src = src_first_dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            if not is_float_src:
                t_val = _stream_plan_tensor(p_entry, None)
            else:
                force_p_fp32 = bool(explicit_fp32_only) and should_keep_fp32_parameter(
                    p_key, extra_patterns=explicit_fp32_only, include_defaults=False
                )
                aten_strict_mod = isinstance(
                    owner_mod,
                    (
                        nn.LayerNorm,
                        nn.RMSNorm,
                        nn.GroupNorm,
                        nn.Conv1d,
                        nn.Conv2d,
                        nn.Conv3d,
                        nn.ConvTranspose1d,
                        nn.ConvTranspose2d,
                        nn.ConvTranspose3d,
                    ),
                )
                additive_table = any(tok in p_key.lower() for tok in ("scale_shift_table", "pad_token", "pos_embed"))
                if force_p_fp32:
                    target_dt = torch.float32
                elif aten_strict_mod or additive_table:
                    target_dt = compute_dtype
                else:
                    keep_fp32_p = should_keep_fp32_parameter(
                        p_key, extra_patterns=keep_fp32_patterns, include_defaults=keep_fp32
                    ) or (preserve_checkpoint_fp32 and src_first_dt == torch.float32)
                    target_dt = torch.float32 if keep_fp32_p else compute_dtype
                t_val = _stream_plan_tensor(p_entry, target_dt)

            existing_t = getattr(owner_mod, attr_name)
            if (
                existing_t is not None
                and tuple(existing_t.shape) != tuple(t_val.shape)
                and existing_t.numel() == t_val.numel()
            ):
                t_val = t_val.reshape(existing_t.shape)

            if is_param:
                setattr(owner_mod, attr_name, nn.Parameter(t_val.contiguous(), requires_grad=False))
            else:
                owner_mod.register_buffer(attr_name, t_val.contiguous())
            mounted_params += 1

        _materialize_meta_computed_buffers(model, dev)
        if hasattr(model, "tie_weights"):
            try:
                model.tie_weights()  # type: ignore[operator]
            except Exception:
                pass

        missing_keys = sorted(
            k
            for k in param_map.keys()
            if k not in consumed
            and k not in non_persistent_keys
            and not (k.endswith(".scale") and (k[:-6] + ".weight") in consumed)
            and not (k.endswith(".weight") and (k[:-7] + ".scale") in consumed)
        )
        unexpected_keys = sorted(k for k in plan.keys() if k not in consumed)

        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"Strict ConvRot mount failed (family={fam!r}, direction={dir_norm!r}): "
                f"missing={missing_keys[:10]}, unexpected={unexpected_keys[:10]}"
            )

        report = ConvRotMountReport(
            family=fam,
            source_dialect=src_layout.dialect,
            target_dialect=tgt_layout.dialect,
            direction=dir_norm,
            num_shards=rdr.num_shards,
            mounted_convrot_linears=mounted_cr,
            mounted_fp32_linears=mounted_fp32_lin,
            mounted_dense_linears=mounted_dense_lin,
            mounted_parameters=mounted_params,
            zero_dequant_splits=zd_splits,
            zero_dequant_concats=zd_concats,
            zero_dequant_swaps=zd_swaps,
            gpu_fallback_concats=fb_concats,
            groupsize_histogram=gs_hist,
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
        )
        model._convrot_compute_dtype = compute_dtype  # type: ignore[attr-defined]
        model._ray_convrot_family = report.family  # type: ignore[attr-defined]
        model._ray_convrot_report = report  # type: ignore[attr-defined]
        return report
    finally:
        if owns_reader:
            rdr.close()


# ==============================================================================
# Zero-Merge `BF16`/`FP16` LoRA Side-Branch & VRAM-Budgeted Async
# Pinned-CPU `ConvRotBlockPrefetcher`
# ==============================================================================

from .gguf import (
    GGUFActiveLoRA as ConvRotActiveLoRA,
    GGUFAdaLNCurveAdapter as ConvRotAdaLNCurveAdapter,
    _discover_dit_blocks,
    align_offset as _align_slab_offset,
    attach_gguf_lora as _attach_unified_lora,
    detach_gguf_lora as _detach_unified_lora,
    resolve_linear_compute_dtype,
    set_gguf_lora_strength as _set_unified_lora_strength,
    set_gguf_lora_timestep as _set_unified_lora_timestep,
)


def attach_convrot_lora(
    model: nn.Module,
    lora_source: Union[str, os.PathLike[str], Mapping[str, torch.Tensor]],
    *,
    strength: float = 1.0,
    adapter_name: str = "default",
    key_map: Optional[Mapping[str, str]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    adaln_t_table: Optional[Union[str, os.PathLike[str], torch.Tensor]] = None,
    swap_swiglu_halves: Optional[bool] = None,
    append: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> ConvRotActiveLoRA:
    """Attaches a zero-merge `BF16`/`FP16` LoRA (`.safetensors`, `.gguf`, or `state_dict`) onto an `INT8 ConvRot` DiT.

    Avoids destructive `INT8` merge-and-requantize fine-delta drift on 2–4 step distilled adapters (`pi-H3`,
    Hyper-FLUX, Turbo-Wan) and guarantees **`0.000 MiB` (`0 B`) VRAM residue** upon `detach_convrot_lora`.
    """
    act = _attach_unified_lora(
        model,
        lora_source,
        strength=strength,
        adapter_name=adapter_name,
        key_map=key_map,
        metadata=metadata,
        adaln_t_table=adaln_t_table,
        swap_swiglu_halves=swap_swiglu_halves,
        append=append,
        device=device,
        dtype=dtype,
    )
    reg = getattr(model, "_gguf_active_loras", None)
    if reg is not None:
        model._convrot_active_loras = reg  # type: ignore[attr-defined]
    model._convrot_active_lora = act  # type: ignore[attr-defined]
    return act


def detach_convrot_lora(
    model: Optional[nn.Module],
    *,
    adapter_name: Optional[str] = None,
) -> int:
    """Detaches `INT8 ConvRot` LoRA side-branches, hooks, and `adaLN` tables with **`0.000 MiB` (`0 B`) VRAM residue**."""
    return _detach_unified_lora(model, adapter_name=adapter_name)


def set_convrot_lora_strength(
    model: nn.Module,
    strength: float,
    *,
    adapter_name: Optional[str] = None,
) -> None:
    """Rescales an attached `INT8 ConvRot` LoRA (`RayConvRotLinear` side-branches, hooks, `adaLN` curves, & `.diff`s) in-place."""
    _set_unified_lora_strength(model, strength, adapter_name=adapter_name)


def set_convrot_lora_timestep(
    model: nn.Module,
    timesteps: Optional[Union[float, int, torch.Tensor]],
    *,
    adapter_name: Optional[str] = None,
) -> None:
    """Sets the active continuous diffusion timestep `t in [0, 1]` for `adaln_t_table` curve LoRAs (`pi-H3`)."""
    _set_unified_lora_timestep(model, timesteps, adapter_name=adapter_name)


@dataclass
class _ConvRotLinearSlabSlice:
    linear: RayConvRotLinear
    offset: int
    nbytes: int
    orig_shape: Tuple[int, int]


class ConvRotBlockPrefetcher:
    """VRAM-budgeted pinned-CPU `int8 qweight` residence + double-buffered async CUDA prefetch stream.

    Partitions transformer blocks into permanently GPU-resident blocks `[0 .. K_res - 1]` and pinned-CPU
    offloaded blocks `[K_res .. N - 1]` against `vram_budget_bytes` / `vram_budget_gib`:
      - Packs each offloaded block's `RayConvRotLinear.qweight` (`int8 [N, K]`) into ONE `256`-byte-aligned
        pinned-CPU `uint8` slab (`1` single `cudaMemcpyAsync` DMA burst per block, preserving `16`-byte
        pointer alignment so prefetched `qweight` views run at full `546 TOPS` `mma.m16n8k32` speed!).
      - Keeps tiny `weight_scale`, `bias`, `RayFP32Linear`s, and `BF16` LoRA adapters permanently on GPU.
      - Pre-allocates `2` fixed GPU `uint8` staging slots (`2 * max_offloaded_slab_bytes`) upfront so **`0`
        runtime `cudaMalloc`s occur and zero Windows WDDM shared-VRAM spill happens** on `12–24 GB` GPUs.
      - Uses a dedicated `prefetch_stream` synchronized via CUDA events + `wait_stream` + `record_stream`
        to overlap block `k + 1`'s PCIe H2D transfer with block `k`'s `W8A8` Tensor-Core GEMMs (`MaxDiff == 0.0`).
    """

    SLAB_ALIGNMENT: int = 256

    def __init__(
        self,
        model_or_blocks: Union[nn.Module, Sequence[nn.Module]],
        *,
        vram_budget_bytes: Optional[int] = None,
        vram_budget_gib: Optional[float] = None,
        num_resident_blocks: Optional[int] = None,
        activation_headroom_bytes: int = 0,
        include_current_allocated: bool = False,
        device: Union[str, torch.device] = "cuda",
        empty_cache_on_init: bool = True,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"ConvRotBlockPrefetcher requires a CUDA device, got {self.device}")
        self.blocks: List[nn.Module] = _discover_dit_blocks(model_or_blocks)
        self.num_blocks: int = len(self.blocks)

        self._block_specs: List[List[_ConvRotLinearSlabSlice]] = []
        self._block_slab_nbytes: List[int] = []
        self._block_raw_qweight_nbytes: List[int] = []
        fixed_block_aux_bytes = 0
        seen_lora_ptrs: set[int] = set()

        for blk in self.blocks:
            specs: List[_ConvRotLinearSlabSlice] = []
            cursor = 0
            raw_sum = 0
            seen_lins: set[int] = set()
            for sub in blk.modules():
                if isinstance(sub, RayConvRotLinear) and id(sub) not in seen_lins:
                    seen_lins.add(id(sub))
                    qw = sub.qweight
                    nb = int(qw.numel() * qw.element_size())
                    specs.append(
                        _ConvRotLinearSlabSlice(
                            linear=sub,
                            offset=cursor,
                            nbytes=nb,
                            orig_shape=(sub.out_features, sub.in_features),
                        )
                    )
                    cursor = _align_slab_offset(cursor + nb, self.SLAB_ALIGNMENT)
                    raw_sum += nb
                    for aux in (sub.weight_scale, sub.bias):
                        if aux is not None and aux.is_cuda:
                            fixed_block_aux_bytes += int(aux.numel() * aux.element_size())
                    for ad in sub._lora_adapters:
                        for lt in (ad.lora_a, ad.lora_b):
                            if lt.is_cuda:
                                ptr = int(lt.data_ptr())
                                if ptr not in seen_lora_ptrs:
                                    seen_lora_ptrs.add(ptr)
                                    fixed_block_aux_bytes += int(lt.numel() * lt.element_size())
            self._block_specs.append(specs)
            self._block_slab_nbytes.append(cursor)
            self._block_raw_qweight_nbytes.append(raw_sum)

        total_raw_qw = sum(self._block_raw_qweight_nbytes)
        if vram_budget_bytes is None and vram_budget_gib is not None:
            vram_budget_bytes = int(float(vram_budget_gib) * (1024**3))
        if vram_budget_bytes is None and num_resident_blocks is None:
            _free_b, total_b = torch.cuda.mem_get_info(self.device)
            vram_budget_bytes = int(total_b * 0.80)
        self.vram_budget_bytes: Optional[int] = int(vram_budget_bytes) if vram_budget_bytes is not None else None

        if include_current_allocated:
            cur_gpu_qw = sum(
                sp.nbytes
                for blk_sp in self._block_specs
                for sp in blk_sp
                if sp.linear.qweight.is_cuda
            )
            fixed_overhead = max(0, int(torch.cuda.memory_allocated(self.device)) - cur_gpu_qw)
        else:
            fixed_overhead = fixed_block_aux_bytes

        if num_resident_blocks is not None:
            k_res = max(0, min(self.num_blocks, int(num_resident_blocks)))
        elif self.vram_budget_bytes is None or (
            fixed_overhead + int(activation_headroom_bytes) + total_raw_qw <= self.vram_budget_bytes
        ):
            k_res = self.num_blocks
        else:
            max_any_slab = max(self._block_slab_nbytes) if self._block_slab_nbytes else 0
            slot_mult = 2 if self.num_blocks >= 2 else 1
            avail_res = max(
                0,
                self.vram_budget_bytes - fixed_overhead - int(activation_headroom_bytes) - slot_mult * max_any_slab,
            )
            cum = 0
            k_res = 0
            for b_idx in range(self.num_blocks):
                nb = self._block_raw_qweight_nbytes[b_idx]
                if cum + nb <= avail_res:
                    cum += nb
                    k_res += 1
                else:
                    break

        self.num_resident_blocks: int = k_res
        self.num_offloaded_blocks: int = self.num_blocks - k_res
        self.resident_indices: List[int] = list(range(0, k_res))
        self.offloaded_indices: List[int] = list(range(k_res, self.num_blocks))

        self._cpu_slabs: Dict[int, torch.Tensor] = {}
        self._gpu_slots: List[torch.Tensor] = []
        self._slot_loaded_block: List[Optional[int]] = [None, None]
        self._hook_handles: List[Any] = []
        self._patched_blocks: List[nn.Module] = []
        self._active_block: Optional[int] = None
        self.prefetch_events_issued: int = 0
        self._closed: bool = False

        # Ensure resident blocks have `qweight`, `weight_scale`, and `bias` on `self.device`
        for b_idx in self.resident_indices:
            for sp in self._block_specs[b_idx]:
                lin = sp.linear
                if lin.qweight.device != self.device:
                    lin.qweight = lin.qweight.to(device=self.device).contiguous()
                if lin.weight_scale.device != self.device:
                    lin.weight_scale = lin.weight_scale.to(device=self.device).contiguous()
                if lin.bias is not None and lin.bias.device != self.device:
                    lin.bias = lin.bias.to(device=self.device).contiguous()
                lin._offloaded_exec_device = None
                lin._prefetched_qweight = None

        if self.num_offloaded_blocks == 0:
            self.prefetch_stream: Optional[torch.cuda.Stream] = None
            self.staging_slot_bytes: int = 0
            return

        # Pack offloaded blocks into `256 B`-aligned pinned-CPU `uint8` slabs and free GPU `qweight` storage!
        for b_idx in self.offloaded_indices:
            slab_sz = self._block_slab_nbytes[b_idx]
            if slab_sz == 0:
                self._cpu_slabs[b_idx] = torch.empty((0,), dtype=torch.uint8)
                continue
            cpu_slab = torch.empty((slab_sz,), dtype=torch.uint8, device="cpu", pin_memory=True)
            for sp in self._block_specs[b_idx]:
                lin = sp.linear
                if lin.weight_scale.device != self.device:
                    lin.weight_scale = lin.weight_scale.to(device=self.device).contiguous()
                if lin.bias is not None and lin.bias.device != self.device:
                    lin.bias = lin.bias.to(device=self.device).contiguous()

                qw_u8 = lin.qweight.detach().contiguous().view(torch.uint8).reshape(-1)
                cpu_view_u8 = cpu_slab.narrow(0, sp.offset, sp.nbytes)
                cpu_view_u8.copy_(qw_u8, non_blocking=False)
                lin.qweight = cpu_view_u8.view(torch.int8).reshape(sp.orig_shape)
                lin._offloaded_exec_device = self.device
                lin._prefetched_qweight = None
            self._cpu_slabs[b_idx] = cpu_slab

        torch.cuda.synchronize(self.device)
        gc.collect()
        if empty_cache_on_init:
            torch.cuda.empty_cache()

        max_off_slab = max(self._block_slab_nbytes[b] for b in self.offloaded_indices)
        self.staging_slot_bytes = int(max_off_slab)
        num_slots = 2 if self.num_offloaded_blocks >= 2 else 1
        self._num_slots: int = num_slots
        self._gpu_slots = [
            torch.empty((self.staging_slot_bytes,), dtype=torch.uint8, device=self.device)
            for _ in range(num_slots)
        ]
        self._slot_loaded_block = [None] * num_slots
        self.prefetch_stream = torch.cuda.Stream(device=self.device)
        self._h2d_ready_events: List[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=False) for _ in range(num_slots)
        ]
        self._compute_done_events: List[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=False) for _ in range(num_slots)
        ]
        init_stream = torch.cuda.current_stream(self.device)
        for ev in self._compute_done_events:
            ev.record(init_stream)

        self._install_hooks()

    @property
    def vram_resident_qweight_bytes(self) -> int:
        return sum(self._block_raw_qweight_nbytes[b] for b in self.resident_indices)

    @property
    def vram_staging_bytes(self) -> int:
        return sum(int(s.numel()) for s in self._gpu_slots)

    @property
    def cpu_pinned_bytes(self) -> int:
        return sum(int(s.numel()) for s in self._cpu_slabs.values())

    def stats(self) -> Dict[str, Any]:
        return {
            "num_blocks": self.num_blocks,
            "num_resident_blocks": self.num_resident_blocks,
            "num_offloaded_blocks": self.num_offloaded_blocks,
            "vram_budget_bytes": self.vram_budget_bytes,
            "vram_resident_qweight_mib": self.vram_resident_qweight_bytes / (1024.0 * 1024.0),
            "vram_staging_mib": self.vram_staging_bytes / (1024.0 * 1024.0),
            "cpu_pinned_mib": self.cpu_pinned_bytes / (1024.0 * 1024.0),
            "prefetch_events_issued": self.prefetch_events_issued,
        }

    def _issue_prefetch(self, slot: int, block_idx: int) -> None:
        if self.prefetch_stream is None:
            return
        slab_sz = self._block_slab_nbytes[block_idx]
        if slab_sz > 0:
            with torch.cuda.stream(self.prefetch_stream):
                self.prefetch_stream.wait_event(self._compute_done_events[slot])
                dst_u8 = self._gpu_slots[slot].narrow(0, 0, slab_sz)
                dst_u8.copy_(self._cpu_slabs[block_idx], non_blocking=True)
                self._h2d_ready_events[slot].record(self.prefetch_stream)
        self._slot_loaded_block[slot] = block_idx
        self.prefetch_events_issued += 1

    def _install_hooks(self) -> None:
        first_off = self.offloaded_indices[0]
        if self.num_resident_blocks > 0:
            kick_idx = self.num_resident_blocks - 1
            kick_blk = self.blocks[kick_idx]

            def _kickoff_pre_hook(_mod: nn.Module, _inputs: Tuple[Any, ...]) -> None:
                if self._closed or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
                    return
                if self._slot_loaded_block[0] != first_off:
                    self._issue_prefetch(0, first_off)

            self._hook_handles.append(kick_blk.register_forward_pre_hook(_kickoff_pre_hook))
            kick_blk._ray_block_prefetch_pre = _kickoff_pre_hook  # type: ignore[attr-defined]
            self._patched_blocks.append(kick_blk)

        n_off = self.num_offloaded_blocks
        n_slots = self._num_slots
        for j, b_idx in enumerate(self.offloaded_indices):
            slot = j % n_slots
            next_b: Optional[int] = self.offloaded_indices[j + 1] if (j + 1 < n_off and n_slots >= 2) else None
            next_slot: int = (j + 1) % n_slots

            def _make_pre_hook(
                _b: int = b_idx,
                _slot: int = slot,
                _next_b: Optional[int] = next_b,
                _next_slot: int = next_slot,
            ) -> Callable[[nn.Module, Tuple[Any, ...]], None]:
                def _pre(_mod: nn.Module, _inputs: Tuple[Any, ...]) -> None:
                    if self._closed or self.prefetch_stream is None or torch.compiler.is_compiling():
                        return
                    if self._active_block == _b:
                        return
                    self._active_block = _b
                    comp_stream = torch.cuda.current_stream(self.device)
                    if torch.cuda.is_current_stream_capturing():
                        self.prefetch_stream.wait_stream(comp_stream)
                    if self._slot_loaded_block[_slot] != _b:
                        self._issue_prefetch(_slot, _b)
                    comp_stream.wait_event(self._h2d_ready_events[_slot])
                    gpu_buf = self._gpu_slots[_slot]
                    if not torch.cuda.is_current_stream_capturing():
                        gpu_buf.record_stream(comp_stream)
                    for sp in self._block_specs[_b]:
                        if sp.nbytes > 0:
                            sp.linear._prefetched_qweight = (
                                gpu_buf.narrow(0, sp.offset, sp.nbytes).view(torch.int8).reshape(sp.orig_shape)
                            )
                    if _next_b is not None and self._slot_loaded_block[_next_slot] != _next_b:
                        self._issue_prefetch(_next_slot, _next_b)

                return _pre

            def _make_post_hook(
                _b: int = b_idx,
                _slot: int = slot,
            ) -> Callable[[nn.Module, Tuple[Any, ...], Any], None]:
                def _post(_mod: nn.Module, _inputs: Tuple[Any, ...], _output: Any) -> None:
                    if self._closed or torch.compiler.is_compiling():
                        return
                    if self._active_block != _b and all(
                        sp.linear._prefetched_qweight is None for sp in self._block_specs[_b]
                    ):
                        return
                    self._active_block = None
                    comp_stream = torch.cuda.current_stream(self.device)
                    for sp in self._block_specs[_b]:
                        sp.linear._prefetched_qweight = None
                    self._slot_loaded_block[_slot] = None
                    self._compute_done_events[_slot].record(comp_stream)

                return _post

            pre_fn = _make_pre_hook()
            post_fn = _make_post_hook()
            blk_obj = self.blocks[b_idx]
            self._hook_handles.append(blk_obj.register_forward_pre_hook(pre_fn))
            self._hook_handles.append(blk_obj.register_forward_hook(post_fn))
            blk_obj._ray_block_prefetch_pre = pre_fn  # type: ignore[attr-defined]
            blk_obj._ray_block_prefetch_post = post_fn  # type: ignore[attr-defined]
            self._patched_blocks.append(blk_obj)

    def wait_stream(self, compute_stream: Optional[torch.cuda.Stream] = None) -> None:
        """Explicitly joins `self.prefetch_stream` onto `compute_stream` (`torch.cuda.current_stream` default)."""
        if self.prefetch_stream is not None:
            cs = compute_stream if compute_stream is not None else torch.cuda.current_stream(self.device)
            cs.wait_stream(self.prefetch_stream)

    def close(self, *, restore_to_gpu: bool = False, empty_cache: bool = False) -> None:
        """Removes all hooks, synchronizes `prefetch_stream`, and frees GPU staging slots (and pinned slabs if restored)."""
        if self._closed:
            return
        self._closed = True
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        for blk_obj in self._patched_blocks:
            for attr_p in ("_ray_block_prefetch_pre", "_ray_block_prefetch_post"):
                if hasattr(blk_obj, attr_p):
                    delattr(blk_obj, attr_p)
        self._patched_blocks.clear()
        self._active_block = None

        if self.prefetch_stream is not None:
            comp_stream = torch.cuda.current_stream(self.device)
            comp_stream.wait_stream(self.prefetch_stream)
            self.prefetch_stream.synchronize()

        for b_idx in self.offloaded_indices:
            for sp in self._block_specs[b_idx]:
                sp.linear._prefetched_qweight = None
                if restore_to_gpu:
                    sp.linear.qweight = sp.linear.qweight.to(device=self.device).contiguous()
                    sp.linear._offloaded_exec_device = None

        self._gpu_slots.clear()
        self._slot_loaded_block = []
        if restore_to_gpu:
            self._cpu_slabs.clear()
        self.prefetch_stream = None
        if empty_cache:
            gc.collect()
            torch.cuda.empty_cache()

    def __enter__(self) -> "ConvRotBlockPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def load_convrot_dit(
    checkpoint_path_or_reader: Union[str, os.PathLike[str], RayConvRotSafetensorsReader, nn.Module],
    model: Optional[Union[nn.Module, Callable[..., nn.Module], str, os.PathLike[str], RayConvRotSafetensorsReader]] = None,
    *,
    config: Optional[Mapping[str, Any]] = None,
    family: Optional[str] = None,
    direction: str = "auto",
    device: Union[str, torch.device] = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    keep_fp32: bool = True,
    keep_fp32_patterns: Sequence[str] = (),
    preserve_checkpoint_fp32: bool = True,
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: Optional[bool] = None,
    strict: bool = False,
    bind_qkv_hooks: bool = True,
    bind_ffn_hooks: bool = True,
    wrap_ffn_forward: bool = True,
    lora_paths: Optional[
        Union[
            str,
            os.PathLike[str],
            Mapping[str, torch.Tensor],
            Sequence[Union[str, os.PathLike[str], Mapping[str, torch.Tensor]]],
        ]
    ] = None,
    lora_strengths: Union[float, Sequence[float]] = 1.0,
    adaln_t_table_path: Optional[Union[str, os.PathLike[str], torch.Tensor]] = None,
    vram_budget_bytes: Optional[int] = None,
    vram_budget_gib: Optional[float] = None,
    num_resident_blocks: Optional[int] = None,
    install_attention: bool = True,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    dense_blocks: Optional[Sequence[int]] = None,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    return_report: bool = False,
) -> Union[nn.Module, Tuple[nn.Module, ConvRotMountReport]]:
    """Public one-call `INT8 ConvRot` `.safetensors` DiT loader:
      1. Accepts single `.safetensors`, `.safetensors.index.json`, or a directory (including `transformer/` + `config.json`),
         with either `(path, model_or_builder)` or `(model, path)` argument order.
      2. Instantiates `Callable` model classes/builders inside `with torch.device("meta"):` (`0 B` host RAM spike).
      3. Streams per-layer `<prefix>.comfy_quant` & `_quantization_metadata` weights directly from `mmap` into
         `RayConvRotLinear` modules (`G in {256, 128, 64, 32, 16, 4}`) with bidirectional `ComfyUI <-> Diffusers`
         zero-dequantization row slicing/concatenation, `keep_fp32` `RayFP32Linear`s, and direct CPU overflow under
         `vram_budget_bytes` / `vram_budget_gib`.
      4. Binds shared QKV/FFN `ConvRot` hooks (`MaxDiff = 0.0`), optional zero-merge `.safetensors` LoRA side-branches
         (`attach_convrot_lora`), optional double-buffered pinned-CPU `ConvRotBlockPrefetcher`, and family-matched
         Ray Attention (`install_dit_attention`).
    """
    from .integrations import install_dit_attention

    if isinstance(checkpoint_path_or_reader, nn.Module):
        if model is None:
            raise ValueError("Expected `checkpoint_path_or_reader` when first argument is an `nn.Module`.")
        dit_arg: Any = checkpoint_path_or_reader
        src_arg: Union[str, os.PathLike[str], RayConvRotSafetensorsReader] = model  # type: ignore[assignment]
    else:
        src_arg = checkpoint_path_or_reader
        dit_arg = model

    if dit_arg is None:
        raise ValueError(
            "load_convrot_dit requires `model` (an `nn.Module` on `meta`/CPU/GPU or a `Callable` model class/builder)."
        )

    owns_reader = not isinstance(src_arg, RayConvRotSafetensorsReader)
    rdr: RayConvRotSafetensorsReader = (
        open_convrot_safetensors(src_arg) if owns_reader else src_arg  # type: ignore[arg-type]
    )
    try:
        if isinstance(dit_arg, nn.Module):
            dit = dit_arg
        elif callable(dit_arg):
            merged_cfg: Optional[Dict[str, Any]] = None
            if rdr.config is not None:
                merged_cfg = dict(rdr.config)
            if config is not None:
                merged_cfg = dict(merged_cfg or {})
                merged_cfg.update(config)
            dit = _instantiate_dit_on_meta(dit_arg, merged_cfg)
        else:
            raise TypeError(f"Unsupported `model` argument of type {type(dit_arg).__name__}")

        report = mount_convrot_into_dit(
            dit,
            rdr,
            family=family,
            direction=direction,
            device=device,
            compute_dtype=compute_dtype,
            keep_fp32=keep_fp32,
            keep_fp32_patterns=keep_fp32_patterns,
            preserve_checkpoint_fp32=preserve_checkpoint_fp32,
            split_hints=split_hints,
            swap_minimax_swiglu=swap_minimax_swiglu,
            swap_final_adaln_halves=swap_final_adaln_halves,
            strict=strict,
            vram_budget_bytes=vram_budget_bytes,
            vram_budget_gib=vram_budget_gib,
        )
    finally:
        if owns_reader:
            rdr.close()

    if bind_qkv_hooks or bind_ffn_hooks:
        bind_all_convrot_hooks(
            dit,
            bind_qkv=bind_qkv_hooks,
            bind_ffn=bind_ffn_hooks,
            wrap_ffn_forward=wrap_ffn_forward,
        )

    if lora_paths is not None:
        paths_seq: List[Union[str, os.PathLike[str], Mapping[str, torch.Tensor]]] = (
            [lora_paths]
            if isinstance(lora_paths, (str, os.PathLike, Mapping))
            else list(lora_paths)
        )
        if isinstance(lora_strengths, (int, float)):
            strengths_seq = [float(lora_strengths)] * len(paths_seq)
        else:
            strengths_seq = [float(s) for s in lora_strengths]
            if len(strengths_seq) != len(paths_seq):
                raise ValueError(
                    f"lora_strengths length ({len(strengths_seq)}) != lora_paths length ({len(paths_seq)})"
                )
        for idx, (lp, ls) in enumerate(zip(paths_seq, strengths_seq)):
            attach_convrot_lora(
                dit,
                lp,
                strength=ls,
                adapter_name="default" if idx == 0 else f"lora_{idx}",
                adaln_t_table=adaln_t_table_path if idx == 0 else None,
                append=(idx > 0),
                device=device,
                dtype=compute_dtype,
            )

    if (
        (vram_budget_bytes is not None or vram_budget_gib is not None or num_resident_blocks is not None)
        and torch.device(device).type == "cuda"
    ):
        pref = ConvRotBlockPrefetcher(
            dit,
            vram_budget_bytes=vram_budget_bytes,
            vram_budget_gib=vram_budget_gib,
            num_resident_blocks=num_resident_blocks,
            include_current_allocated=(vram_budget_bytes is not None or vram_budget_gib is not None),
            device=device,
        )
        dit._ray_convrot_prefetcher = pref  # type: ignore[attr-defined]

    if install_attention:
        eff_fam = family or report.family
        install_dit_attention(
            dit,
            family=eff_fam,
            preset=preset,
            adaptive_heads=adaptive_heads,
            engine=engine,
            scheduler=scheduler,
            dense_blocks=dense_blocks,
            **(attention_kwargs or {}),
        )

    dit._ray_convrot_family = report.family  # type: ignore[attr-defined]
    dit._ray_convrot_report = report  # type: ignore[attr-defined]
    dit.eval()
    if return_report:
        return dit, report
    return dit


def release_convrot_dit_vram(
    model: nn.Module,
    *,
    release_engine_workspace: bool = True,
) -> int:
    """Detaches prefetchers, LoRAs, and Ray Attention hooks on `model` and replaces GPU weights/buffers
    with `0 B` `meta` placeholders (`0 B` GPU VRAM residue)."""
    from .functional import release_workspace
    from .integrations import uninstall_dit_attention

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
    else:
        before = 0

    pref = getattr(model, "_ray_convrot_prefetcher", None)
    if pref is not None:
        try:
            pref.close(restore_to_gpu=False)
        except Exception:
            pass
        delattr(model, "_ray_convrot_prefetcher")

    try:
        detach_convrot_lora(model)
    except Exception:
        pass

    uninstall_dit_attention(model)
    unbind_all_convrot_hooks(model)

    for sub_m in model.modules():
        if isinstance(sub_m, RayConvRotLinear):
            sub_m.clear_loras()
            sub_m._prefetched_qweight = None
            sub_m._offloaded_exec_device = None
        for p_name, p_val in list(sub_m._parameters.items()):
            if p_val is not None and p_val.is_cuda:
                sub_m._parameters[p_name] = nn.Parameter(
                    torch.empty(0, dtype=p_val.dtype, device="meta"), requires_grad=False
                )
        for b_name, b_val in list(sub_m._buffers.items()):
            if b_val is not None and b_val.is_cuda:
                sub_m._buffers[b_name] = torch.empty(0, dtype=b_val.dtype, device="meta")

    if release_engine_workspace:
        release_workspace()
    gc.collect()
    if has_cuda:
        torch.cuda.synchronize()
        after = torch.cuda.memory_allocated()
        return max(0, before - after)
    return 0


__all__ = [
    "CONVROT_DIT_FAMILIES",
    "CONVROT_FORMAT_TAG",
    "CONVROT_SUPPORTED_GROUPSIZES",
    "CONVROT_SCALE_MIN",
    "SENSITIVE_CONVROT_PATTERNS",
    "ConvRotQuantizedWeight",
    "ConvRotLoRAAdapter",
    "ConvRotPreQuantizedInput",
    "SafetensorsTensorInfo",
    "ConvRotLayerSpec",
    "ConvRotMountReport",
    "ConvRotAdaLNCurveAdapter",
    "ConvRotActiveLoRA",
    "ConvRotBlockPrefetcher",
    "RayConvRotLinear",
    "RayFP32Linear",
    "RayConvRotSafetensorsReader",
    "build_regular_hadamard",
    "make_comfy_quant_bytes",
    "parse_comfy_quant_bytes",
    "parse_quantization_metadata",
    "make_quantization_metadata",
    "quantize_convrot_activation",
    "quantize_stage_c_convrot",
    "quantize_int8_tensorwise",
    "quantize_convrot_weight",
    "dequantize_convrot_weight",
    "convrot_w8a8_linear",
    "project_shared_convrot",
    "forward_to_out_stage_c_convrot",
    "project_qkv_convrot",
    "project_ffn_convrot",
    "forward_swiglu_convrot",
    "bind_convrot_qkv_hook",
    "bind_all_convrot_qkv_hooks",
    "bind_convrot_ffn_hook",
    "bind_all_convrot_ffn_hooks",
    "bind_all_convrot_hooks",
    "unbind_all_convrot_hooks",
    "open_convrot_safetensors",
    "write_safetensors_file",
    "export_convrot_safetensors",
    "mount_convrot_into_dit",
    "load_convrot_dit",
    "release_convrot_dit_vram",
    "attach_convrot_lora",
    "detach_convrot_lora",
    "set_convrot_lora_strength",
    "set_convrot_lora_timestep",
    "resolve_linear_compute_dtype",
]
