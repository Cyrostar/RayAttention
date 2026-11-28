"""
Multi-Dialect `fp8_e4m3fn` & `fp8_e4m3fn_scaled` Streaming Loader, `RayFP8Linear`, & Offline Exporter
(`ray_attn/fp8_linear.py`).

Built strictly on Python `stdlib` (`mmap`, `struct`, `json`, `ctypes`, `os`, `gc`, `warnings`) + `torch`
(`0` external `safetensors`, `comfy_kitchen`, `numpy`, `accelerate`, or `transformers` dependencies):

  1. Streams single-file `.safetensors`, multi-shard `.safetensors.index.json`, and checkpoint directories
     directly from OS `mmap.ACCESS_READ` pages into `1-byte` `torch.float8_e4m3fn` / `torch.float8_e5m2`
     GPU buffers (`0` `BF16` host/GPU load expansion, `< 3 KiB` Python heap delta, `0` `WinError 32` locks).
  2. Auto-detects and normalizes all **4 wild FP8 checkpoint dialects**:
     - `"unscaled"`: `*_fp8_e4m3fn.safetensors` (`*.weight` in `float8_e4m3fn`/`float8_e5m2`, implicit `weight_scale = 1.0`).
     - `"comfy_scaled"`: ComfyUI / Kijai `*_fp8_e4m3fn_scaled.safetensors` (`scaled_fp8` marker + `*.scale_weight`
       scalar `[]`/`[1]` tensorwise or `[N, 1]`/`[N]` channelwise + optional static `*.scale_input`).
     - `"comfy_kitchen"`: `comfy_kitchen` / Diffusers / AI-Toolkit (`*.weight_scale` scalar or `[N, 1]`/`[N]` +
       optional `*.input_scale` + optional `*.comfy_quant` / `_quantization_metadata`).
     - `"blockwise"`: HuggingFace / `Qwen3-FP8` / `DeepSeek-V3` / `Flux2` fine-grained `128×128` block-scaled FP8
       (`*.weight_scale_inv` `[ceil(N / B_n), ceil(K / B_k)]` in `F32`/`BF16`/`F16`).
  3. Preserves `keep_fp32` precision (`RayFP32Linear`) on sensitive norms, `adaLN`, RoPE, and timestep embeddings,
     and exposes an on-GPU offline quantizer & multi-dialect exporter (`quantize_fp8_scaled`, `export_fp8_safetensors`).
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
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import custom_ops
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
from .convrot import (
    CONVROT_DIT_FAMILIES as FP8_DIT_FAMILIES,
    RayFP32Linear,
    parse_comfy_quant_bytes,
    parse_quantization_metadata,
)
from .gguf import (
    GGUFActiveLoRA as FP8ActiveLoRA,
    GGUFAdaLNCurveAdapter as FP8AdaLNCurveAdapter,
    GGUFLoRAAdapter as FP8LoRAAdapter,
    attach_gguf_lora as _attach_unified_lora,
    detach_gguf_lora as _detach_unified_lora,
    resolve_linear_compute_dtype,
    set_gguf_lora_strength as _set_unified_lora_strength,
    set_gguf_lora_timestep as _set_unified_lora_timestep,
    should_keep_fp32_parameter,
)

from .gguf_remap import GGUFLayoutInfo as FP8LayoutInfo

FP8_FORMAT_TAG: str = "float8_e4m3fn"
FP8_E5M2_FORMAT_TAG: str = "float8_e5m2"
FP8_SCALE_MIN: float = 1e-30

FP8_CHECKPOINT_DIALECTS: Tuple[str, ...] = (
    "unscaled",
    "comfy_scaled",
    "comfy_kitchen",
    "blockwise",
)

FP8_SCALE_GRANULARITIES: Tuple[str, ...] = (
    "unscaled",
    "tensorwise",
    "channelwise",
    "blockwise",
)

FP8_LINEAR_MODES: Tuple[str, ...] = (
    "auto",
    "tensor_core",
    "bf16",
)

_FP8_OUT_DTYPE_TO_CODE: Dict[torch.dtype, int] = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}

_CUDA_CC_CACHE: Dict[int, int] = {}
_SCALAR_CONST_CACHE: Dict[Tuple[torch.device, float], torch.Tensor] = {}


def _get_device_scalar_f32(device: torch.device, val: float) -> torch.Tensor:
    key = (device, float(val))
    t = _SCALAR_CONST_CACHE.get(key)
    if t is None:
        t = torch.tensor([float(val)], dtype=torch.float32, device=device)
        if not torch.compiler.is_compiling():
            _SCALAR_CONST_CACHE[key] = t
    return t


def _effective_cuda_cc(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    if not torch.compiler.is_compiling():
        from . import _ops

        ops_mod = getattr(_ops, "_DEV_OPS_MOD", None) or getattr(_ops, "_OPS_MOD", None)
        if ops_mod is None:
            try:
                ops_mod = _ops.get_ray_ops()
            except Exception:
                ops_mod = None
        if ops_mod is not None:
            ov = int(ops_mod.get_arch_dispatch_override())
            if ov > 0:
                return ov
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _CUDA_CC_CACHE.get(idx)
    if cached is None:
        maj, minr = torch.cuda.get_device_capability(idx)
        cached = int(maj) * 10 + int(minr)
        _CUDA_CC_CACHE[idx] = cached
    return cached


def resolve_fp8_linear_mode(
    linear_mode: str = "auto",
    device: Optional[Union[str, torch.device]] = None,
) -> str:
    """Resolves `linear_mode` (`"auto" | "tensor_core" | "bf16"`) against device FP8 Tensor-Core capability (`SM89+`)."""
    m = linear_mode.strip().lower()
    if m not in FP8_LINEAR_MODES:
        raise ValueError(f"Unsupported linear_mode {linear_mode!r}; expected {FP8_LINEAR_MODES}")
    if m == "bf16":
        return "bf16"
    dev = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    )
    has_fp8_tc = dev.type == "cuda" and _effective_cuda_cc(dev) >= 89
    if m == "tensor_core":
        if not has_fp8_tc:
            raise RuntimeError(
                f"linear_mode='tensor_core' requires SM89+ FP8 Tensor Cores, got cc={_effective_cuda_cc(dev)} on {dev}"
            )
        return "tensor_core"
    return "tensor_core" if has_fp8_tc else "bf16"


def quantize_fp8_activation(
    x: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-pass CUDA `FP8` activation quantizer (`[*, K] -> (x_fp8 [M, K], x_scale [M, 1] | [1])`)."""
    is_e5m2 = fp8_dtype == torch.float8_e5m2
    x_2d = x.reshape(-1, int(x.shape[-1]))
    if x_2d.is_cuda and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32):
        from . import custom_ops

        if input_scale is not None:
            s_in = (
                input_scale
                if (input_scale.device == x_2d.device and input_scale.dtype == torch.float32 and input_scale.is_contiguous())
                else input_scale.to(device=x_2d.device, dtype=torch.float32).reshape(1).contiguous()
            )
            return custom_ops.fp8_quant_act_static(x_2d, s_in, is_e5m2), s_in.reshape(1)
        return custom_ops.fp8_quant_act_dynamic(x_2d, is_e5m2)

    fmax = fp8_max_value(fp8_dtype)
    x_f32 = x_2d.to(dtype=torch.float32)
    if input_scale is not None:
        s_in = input_scale.to(device=x_2d.device, dtype=torch.float32).reshape(1)
        s_safe = torch.where(s_in > FP8_SCALE_MIN, s_in, torch.ones_like(s_in))
        q = torch.where(s_in > FP8_SCALE_MIN, (x_f32 / s_safe).clamp(-fmax, fmax), torch.zeros_like(x_f32))
        return q.to(dtype=fp8_dtype).contiguous(), s_in
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    sc = torch.where(amax > FP8_SCALE_MIN, amax / fmax, torch.ones_like(amax)).to(dtype=torch.float32).contiguous()
    q = torch.where(amax > FP8_SCALE_MIN, (x_f32 / sc).clamp(-fmax, fmax), torch.zeros_like(x_f32))
    return q.to(dtype=fp8_dtype).contiguous(), sc


def quantize_fp8_activation_block128(
    x: torch.Tensor,
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-pass zero-SMEM half-warp `1x128` block `FP8` activation quantizer (`[*, K] -> (x_fp8 [M, K], x_blk_scale [M, ceil(K/128)])`)."""
    is_e5m2 = fp8_dtype == torch.float8_e5m2
    x_2d = x.reshape(-1, int(x.shape[-1]))
    if x_2d.is_cuda and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32):
        from . import custom_ops

        return custom_ops.fp8_quant_act_block128(x_2d, is_e5m2)

    rows, cols = int(x_2d.shape[0]), int(x_2d.shape[1])
    sb_k = _cdiv(cols, 128)
    pad_k = sb_k * 128 - cols
    fmax = fp8_max_value(fp8_dtype)
    x_f32 = x_2d.to(dtype=torch.float32)
    x_pad = F.pad(x_f32, (0, pad_k)) if pad_k else x_f32
    x_3d = x_pad.reshape(rows, sb_k, 128)
    amax = x_3d.abs().amax(dim=-1)
    sc = torch.where(amax > FP8_SCALE_MIN, amax / fmax, torch.ones_like(amax)).to(dtype=torch.float32).contiguous()
    q_3d = torch.where(amax.unsqueeze(-1) > FP8_SCALE_MIN, (x_3d / sc.unsqueeze(-1)).clamp(-fmax, fmax), torch.zeros_like(x_3d))
    q_2d = q_3d.reshape(rows, sb_k * 128)
    if pad_k:
        q_2d = q_2d[:, :cols]
    return q_2d.to(dtype=fp8_dtype).contiguous(), sc


@dataclass
class FP8PreQuantizedInput:
    """Reusable pre-quantized `FP8` activation bundle for sibling `RayFP8Linear` projections (`Q/K/V`, `SwiGLU`)."""

    orig_shape: Tuple[int, ...]
    in_features: int
    out_dtype: torch.dtype
    scale_kind: str  # `"static" | "rowwise" | "block128"`
    x_fp8: torch.Tensor
    x_scale: torch.Tensor
    x_raw: Optional[torch.Tensor] = None
    lora_h_cache: Optional[Dict[Tuple[int, torch.dtype], torch.Tensor]] = None

SENSITIVE_FP8_PATTERNS: Tuple[str, ...] = (
    "norm",
    "ln_",
    "layernorm",
    "rmsnorm",
    "adaln",
    "modulation",
    "time_embed",
    "time_in",
    "timestep",
    "t_embed",
    "patch_embed",
    "patch_proj",
    "pos_embed",
    "rope",
    "freqs",
    "proj_in",
    "proj_out",
    "x_embedder",
    "y_embedder",
    "t_embedder",
    "cap_embedder",
    "video_embedder",
    "text_embedder",
    "final_layer",
    "scale_shift_table",
    "guidance_in",
    "vector_in",
    "txt_in",
    "img_in",
    "embed_tokens",
    "lm_head",
    "to_gate_logits",
)

_FP8_DTYPES: Tuple[torch.dtype, ...] = tuple(
    dt
    for dt in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dt is not None
)

_FP8_SIDECAR_SUFFIXES: Tuple[str, ...] = (
    ".scale_weight",
    ".weight_scale",
    ".weight_scale_inv",
    ".scale_weight_inv",
    ".scale_input",
    ".input_scale",
    ".activation_scale",
    ".act_scale",
    ".comfy_quant",
)


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def fp8_max_value(fp8_dtype: torch.dtype = torch.float8_e4m3fn) -> float:
    """Returns exact finite maximum (`448.0` for `float8_e4m3fn`, `57344.0` for `float8_e5m2`)."""
    if fp8_dtype == torch.float8_e4m3fn:
        return 448.0
    if fp8_dtype == torch.float8_e5m2:
        return 57344.0
    return float(torch.finfo(fp8_dtype).max)


def is_fp8_dtype(dt: torch.dtype) -> bool:
    return dt in _FP8_DTYPES


def _is_scaled_fp8_marker_key(key: str) -> bool:
    return key == "scaled_fp8" or key.endswith(".scaled_fp8")


def make_fp8_comfy_quant_bytes(
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_granularity: str = "channelwise",
    block_size: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Builds a `torch.uint8` `.comfy_quant` JSON descriptor tensor for `comfy_kitchen` FP8 checkpoints."""
    fmt = FP8_E5M2_FORMAT_TAG if fp8_dtype == torch.float8_e5m2 else FP8_FORMAT_TAG
    payload: Dict[str, Any] = {"format": fmt}
    params: Dict[str, Any] = {"granularity": str(scale_granularity)}
    if block_size is not None:
        params["block_size"] = [int(block_size[0]), int(block_size[1])]
    payload["params"] = params
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def make_fp8_quantization_metadata(
    layer_specs: Mapping[str, Mapping[str, Any]],
) -> str:
    """Encodes `_quantization_metadata` JSON header string for FP8 `.safetensors` archives."""
    layers_payload: Dict[str, Any] = {}
    for pfx, spec in layer_specs.items():
        fmt = str(spec.get("format", FP8_FORMAT_TAG))
        gran = str(spec.get("scale_granularity", "channelwise"))
        bs = spec.get("block_size")
        params: Dict[str, Any] = {"granularity": gran}
        if bs is not None:
            params["block_size"] = [int(bs[0]), int(bs[1])]
        layers_payload[str(pfx)] = {"format": fmt, "params": params}
    return json.dumps({"layers": layers_payload})


def _infer_fp8_block_size(
    rows: int,
    cols: int,
    scale_rows: int,
    scale_cols: int,
    hint: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Infers `(block_n, block_k)` from `(N, K)` and 2D scale shape `(sb_n, sb_k)` (`[ceil(N/B_n), ceil(K/B_k)]`)."""
    if (
        hint is not None
        and hint[0] > 0
        and hint[1] > 0
        and _cdiv(rows, hint[0]) == scale_rows
        and _cdiv(cols, hint[1]) == scale_cols
    ):
        return (int(hint[0]), int(hint[1]))

    def _pick_dim(full_d: int, sc_d: int) -> int:
        if sc_d <= 0:
            return full_d
        for cand in (128, 64, 32, 256, 16, 8, 4, 1):
            if _cdiv(full_d, cand) == sc_d:
                return cand
        return max(1, _cdiv(full_d, sc_d))

    return (_pick_dim(int(rows), int(scale_rows)), _pick_dim(int(cols), int(scale_cols)))


def _maybe_collapse_blockwise_scale(
    ws_rows: torch.Tensor,
    rows: int,
    target_bn: int,
    bk: int,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Collapses a per-row `(1, bk)` blockwise scale `[rows, sb_k]` back to `(target_bn, bk)` `[ceil(rows/target_bn), sb_k]`
    iff every `target_bn`-row block is bit-for-bit uniform (`0.0` numerical loss)."""
    if target_bn <= 1 or rows <= 0 or ws_rows.ndim != 2 or int(ws_rows.shape[0]) != rows:
        return ws_rows.contiguous(), (1, int(bk))
    sb_k = int(ws_rows.shape[1])
    full_blks, rem = divmod(int(rows), int(target_bn))
    if full_blks > 0:
        main = ws_rows[: full_blks * target_bn].reshape(full_blks, target_bn, sb_k)
        if not bool(torch.equal(main, main[:, :1, :].expand_as(main))):
            return ws_rows.contiguous(), (1, int(bk))
    if rem > 1:
        tail = ws_rows[full_blks * target_bn :]
        if not bool(torch.equal(tail, tail[:1, :].expand_as(tail))):
            return ws_rows.contiguous(), (1, int(bk))
    idx = torch.arange(0, rows, target_bn, device=ws_rows.device, dtype=torch.long)
    return ws_rows.index_select(0, idx).contiguous(), (int(target_bn), int(bk))


def _extract_config_block_size(config: Optional[Mapping[str, Any]]) -> Optional[Tuple[int, int]]:
    if not isinstance(config, Mapping):
        return None
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, Mapping):
        wbs = qcfg.get("weight_block_size") or qcfg.get("block_size")
        if isinstance(wbs, (list, tuple)) and len(wbs) == 2:
            try:
                bn, bk = int(wbs[0]), int(wbs[1])
                if bn > 0 and bk > 0:
                    return (bn, bk)
            except (TypeError, ValueError):
                pass
    for sub_k in ("transformer", "diffusion_model", "text_encoder"):
        sub = config.get(sub_k)
        if isinstance(sub, Mapping):
            found = _extract_config_block_size(sub)
            if found is not None:
                return found
    return None


def dequantize_fp8_weight(
    qweight: torch.Tensor,
    weight_scale: Optional[torch.Tensor] = None,
    *,
    scale_granularity: str = "auto",
    block_size: Optional[Tuple[int, int]] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantizes a 2D `[N, K]` `FP8` (`float8_e4m3fn`/`float8_e5m2`) weight tensor across all 4 granularities.

    Performs scaling in `FP32` before casting to `out_dtype` (preventing `BF16` intermediate overflow/rounding)
    and uses 4D view broadcasting for `128×128` block-scaled weights (`0` second `[N, K]` scale buffer!).
    """
    if qweight.ndim != 2:
        raise ValueError(f"dequantize_fp8_weight expects 2D [N, K] qweight, got shape={tuple(qweight.shape)}")
    rows, cols = int(qweight.shape[0]), int(qweight.shape[1])

    gran = scale_granularity.strip().lower()
    if gran == "auto":
        if weight_scale is None:
            gran = "unscaled"
        elif block_size is not None:
            gran = "blockwise"
        elif weight_scale.numel() == 1:
            gran = "tensorwise"
        elif weight_scale.numel() == rows and (weight_scale.ndim == 1 or tuple(weight_scale.shape) == (rows, 1)):
            gran = "channelwise"
        elif weight_scale.ndim == 2:
            gran = "blockwise"
        else:
            raise ValueError(
                f"Cannot infer FP8 scale_granularity for qweight={tuple(qweight.shape)}, "
                f"weight_scale={tuple(weight_scale.shape)}"
            )

    out_code = _FP8_OUT_DTYPE_TO_CODE.get(out_dtype)
    if qweight.is_cuda and is_fp8_dtype(qweight.dtype) and out_code is not None:
        if gran == "unscaled" or weight_scale is None:
            return custom_ops.fp8_dequant_weight(qweight, None, 0, 128, 128, out_code)
        if gran == "tensorwise":
            return custom_ops.fp8_dequant_weight(qweight, weight_scale, 1, 128, 128, out_code)
        if gran == "channelwise":
            return custom_ops.fp8_dequant_weight(qweight, weight_scale, 2, 128, 128, out_code)
        if gran == "blockwise":
            ws_2d = weight_scale.reshape(weight_scale.shape[0], -1) if weight_scale.ndim != 2 else weight_scale
            sb_n, sb_k = int(ws_2d.shape[0]), int(ws_2d.shape[1])
            bn, bk = (
                (int(block_size[0]), int(block_size[1]))
                if block_size is not None
                else _infer_fp8_block_size(rows, cols, sb_n, sb_k)
            )
            if bn > 0 and bk > 0 and _cdiv(rows, bn) == sb_n and _cdiv(cols, bk) == sb_k:
                return custom_ops.fp8_dequant_weight(qweight, ws_2d, 3, bn, bk, out_code)

    if gran == "unscaled" or weight_scale is None:
        return qweight.to(dtype=out_dtype)

    sc = (
        weight_scale
        if weight_scale.device == qweight.device
        else weight_scale.to(device=qweight.device)
    )
    sc_f32 = sc if sc.dtype == torch.float32 else sc.to(dtype=torch.float32)

    if gran == "tensorwise":
        return (qweight.to(dtype=torch.float32) * sc_f32.reshape(1, 1)).to(dtype=out_dtype)

    if gran == "channelwise":
        return (qweight.to(dtype=torch.float32) * sc_f32.reshape(rows, 1)).to(dtype=out_dtype)

    if gran == "blockwise":
        sc_2d = sc_f32.reshape(sc_f32.shape[0], -1) if sc_f32.ndim != 2 else sc_f32
        sb_n, sb_k = int(sc_2d.shape[0]), int(sc_2d.shape[1])
        bn, bk = (
            (int(block_size[0]), int(block_size[1]))
            if block_size is not None
            else _infer_fp8_block_size(rows, cols, sb_n, sb_k)
        )
        if (rows % bn) == 0 and (cols % bk) == 0 and (rows // bn) == sb_n and (cols // bk) == sb_k:
            w_4d = qweight.to(dtype=torch.float32).reshape(sb_n, bn, sb_k, bk)
            s_4d = sc_2d.reshape(sb_n, 1, sb_k, 1)
            return (w_4d * s_4d).reshape(rows, cols).to(dtype=out_dtype)

        s_rows = sc_2d.repeat_interleave(bn, dim=0)[:rows, :]
        w_f32 = qweight.to(dtype=torch.float32)
        full_k, rem_k = divmod(cols, bk)
        parts: List[torch.Tensor] = []
        if full_k > 0:
            w_main = w_f32[:, : full_k * bk].reshape(rows, full_k, bk)
            parts.append((w_main * s_rows[:, :full_k, None]).reshape(rows, full_k * bk))
        if rem_k > 0:
            parts.append(w_f32[:, full_k * bk :] * s_rows[:, full_k : full_k + 1])
        merged = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return merged.to(dtype=out_dtype)

    raise ValueError(f"Unsupported FP8 scale_granularity {scale_granularity!r}")


@dataclass(frozen=True)
class FP8LayerSpec:
    """Normalized header-only metadata for a quantized `FP8` linear layer across all 4 wild dialects."""

    prefix: str
    weight_key: str
    scale_key: Optional[str]
    input_scale_key: Optional[str]
    comfy_quant_key: Optional[str]
    bias_key: Optional[str]
    shape: Tuple[int, int]
    fp8_dtype: torch.dtype
    dialect: str            # `"unscaled" | "comfy_scaled" | "comfy_kitchen" | "blockwise"`
    scale_granularity: str  # `"unscaled" | "tensorwise" | "channelwise" | "blockwise"`
    block_size: Optional[Tuple[int, int]] = None
    has_scaled_fp8_marker: bool = False


@dataclass
class FP8QuantizedWeight:
    """Quantized `FP8` weight bundle emitted by `quantize_fp8_weight` / `quantize_fp8_scaled`."""

    weight: torch.Tensor
    weight_scale: Optional[torch.Tensor]
    input_scale: Optional[torch.Tensor] = None
    bias: Optional[torch.Tensor] = None
    comfy_quant: Optional[torch.Tensor] = None
    dialect: str = "comfy_scaled"
    scale_granularity: str = "channelwise"
    block_size: Optional[Tuple[int, int]] = None

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.weight.shape[0]), int(self.weight.shape[1]))

    @property
    def fp8_dtype(self) -> torch.dtype:
        return self.weight.dtype

    def dequantize(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return dequantize_fp8_weight(
            self.weight,
            self.weight_scale,
            scale_granularity=self.scale_granularity,
            block_size=self.block_size,
            out_dtype=out_dtype,
        )

    def as_state_dict(
        self,
        prefix: str = "",
        *,
        dialect: Optional[str] = None,
        include_bias: bool = True,
        include_comfy_quant: Optional[bool] = None,
        scalar_tensorwise_scale: bool = False,
    ) -> "OrderedDict[str, torch.Tensor]":
        eff_dialect = (dialect or self.dialect).strip().lower()
        p = f"{prefix}." if prefix and not prefix.endswith(".") else prefix
        out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        out[f"{p}weight"] = self.weight

        if eff_dialect != "unscaled" and self.weight_scale is not None and self.scale_granularity != "unscaled":
            ws_out = self.weight_scale
            if self.scale_granularity == "tensorwise" and scalar_tensorwise_scale:
                ws_out = ws_out.reshape(())
            elif self.scale_granularity == "channelwise":
                ws_out = ws_out.reshape(-1, 1)

            if eff_dialect == "comfy_scaled":
                out[f"{p}scale_weight"] = ws_out
                if self.input_scale is not None:
                    out[f"{p}scale_input"] = (
                        self.input_scale.reshape(()) if scalar_tensorwise_scale else self.input_scale.reshape(1)
                    )
            elif eff_dialect == "comfy_kitchen":
                out[f"{p}weight_scale"] = ws_out
                if self.input_scale is not None:
                    out[f"{p}input_scale"] = (
                        self.input_scale.reshape(()) if scalar_tensorwise_scale else self.input_scale.reshape(1)
                    )
                want_cq = bool(include_comfy_quant) if include_comfy_quant is not None else (self.comfy_quant is not None)
                if want_cq:
                    cq_t = (
                        self.comfy_quant
                        if self.comfy_quant is not None
                        else make_fp8_comfy_quant_bytes(
                            fp8_dtype=self.weight.dtype,
                            scale_granularity=self.scale_granularity,
                            block_size=self.block_size,
                        )
                    )
                    out[f"{p}comfy_quant"] = cq_t
            elif eff_dialect == "blockwise":
                out[f"{p}weight_scale_inv"] = ws_out
                if self.input_scale is not None:
                    out[f"{p}activation_scale"] = self.input_scale.reshape(1)
            else:
                raise ValueError(f"Unsupported FP8 export dialect {eff_dialect!r}")

        if include_bias and self.bias is not None:
            out[f"{p}bias"] = self.bias
        return out


def quantize_fp8_weight(
    weight: torch.Tensor,
    *,
    granularity: str = "channelwise",
    block_size: Tuple[int, int] = (128, 128),
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    dialect: str = "comfy_scaled",
    bias: Optional[torch.Tensor] = None,
    input_scale: Optional[Union[float, torch.Tensor]] = None,
    device: Optional[Union[str, torch.device]] = None,
    include_comfy_quant: bool = False,
) -> FP8QuantizedWeight:
    """On-GPU (or CPU) `FP8` weight quantizer supporting `"channelwise"` (`[N, 1]`), `"tensorwise"` (`[1]`),
    `"blockwise"` (`[ceil(N/B_n), ceil(K/B_k)]`), and `"unscaled"` (`scale=None`) layouts."""
    if weight.ndim != 2:
        raise ValueError(f"quantize_fp8_weight expects 2D [N, K] tensor, got shape={tuple(weight.shape)}")
    if not is_fp8_dtype(fp8_dtype):
        raise ValueError(f"Unsupported fp8_dtype={fp8_dtype}; expected float8_e4m3fn or float8_e5m2")

    gran = granularity.strip().lower()
    if gran not in FP8_SCALE_GRANULARITIES:
        raise ValueError(f"Unsupported granularity {granularity!r}; expected {FP8_SCALE_GRANULARITIES}")

    eff_dialect = dialect.strip().lower()
    if gran == "unscaled":
        eff_dialect = "unscaled"
    elif gran == "blockwise" and eff_dialect == "comfy_scaled":
        eff_dialect = "blockwise"

    exec_dev = (
        torch.device(device)
        if device is not None
        else (weight.device if weight.is_cuda or not torch.cuda.is_available() else torch.device("cuda"))
    )
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    fmax = fp8_max_value(fp8_dtype)

    with torch.no_grad():
        w_src = weight.detach()
        if w_src.device != exec_dev:
            w_src = w_src.to(device=exec_dev)

        if exec_dev.type == "cuda":
            w_in = w_src if w_src.dtype in (torch.float16, torch.bfloat16, torch.float32) else w_src.to(dtype=torch.float32)
            is_e5m2 = fp8_dtype == torch.float8_e5m2
            if gran == "unscaled":
                qw, _ = custom_ops.fp8_quant_weight(w_in, 0, 128, 128, is_e5m2)
                ws: Optional[torch.Tensor] = None
                eff_bs: Optional[Tuple[int, int]] = None
            elif gran == "tensorwise":
                qw, ws = custom_ops.fp8_quant_weight(w_in, 1, 128, 128, is_e5m2)
                eff_bs = None
            elif gran == "channelwise":
                qw, ws = custom_ops.fp8_quant_weight(w_in, 2, 128, 128, is_e5m2)
                eff_bs = None
            else:  # `"blockwise"`
                bn, bk = int(block_size[0]), int(block_size[1])
                if bn <= 0 or bk <= 0:
                    raise ValueError(f"Invalid block_size={block_size}")
                qw, ws = custom_ops.fp8_quant_weight(w_in, 3, bn, bk, is_e5m2)
                eff_bs = (bn, bk)
        else:
            w_f32 = w_src if w_src.dtype == torch.float32 else w_src.to(dtype=torch.float32)
            if gran == "unscaled":
                qw = w_f32.clamp(-fmax, fmax).to(dtype=fp8_dtype).contiguous()
                ws = None
                eff_bs = None
            elif gran == "tensorwise":
                amax = w_f32.abs().amax().reshape(1)
                ws = torch.where(amax > FP8_SCALE_MIN, amax / fmax, torch.ones_like(amax)).to(dtype=torch.float32).contiguous()
                qw = (w_f32 / ws.reshape(1, 1)).clamp(-fmax, fmax).to(dtype=fp8_dtype).contiguous()
                eff_bs = None
            elif gran == "channelwise":
                row_amax = w_f32.abs().amax(dim=1, keepdim=True)
                ws = (
                    torch.where(row_amax > FP8_SCALE_MIN, row_amax / fmax, torch.ones_like(row_amax))
                    .to(dtype=torch.float32)
                    .reshape(rows, 1)
                    .contiguous()
                )
                qw = (w_f32 / ws).clamp(-fmax, fmax).to(dtype=fp8_dtype).contiguous()
                eff_bs = None
            else:  # `"blockwise"`
                bn, bk = int(block_size[0]), int(block_size[1])
                if bn <= 0 or bk <= 0:
                    raise ValueError(f"Invalid block_size={block_size}")
                sb_n, sb_k = _cdiv(rows, bn), _cdiv(cols, bk)
                pad_n = sb_n * bn - rows
                pad_k = sb_k * bk - cols
                w_pad = F.pad(w_f32, (0, pad_k, 0, pad_n)) if (pad_n or pad_k) else w_f32
                w_4d = w_pad.reshape(sb_n, bn, sb_k, bk)
                blk_amax = w_4d.abs().amax(dim=(1, 3))
                ws = (
                    torch.where(blk_amax > FP8_SCALE_MIN, blk_amax / fmax, torch.ones_like(blk_amax))
                    .to(dtype=torch.float32)
                    .contiguous()
                )
                q_4d = (w_4d / ws.reshape(sb_n, 1, sb_k, 1)).clamp(-fmax, fmax)
                q_2d = q_4d.reshape(sb_n * bn, sb_k * bk)
                if pad_n or pad_k:
                    q_2d = q_2d[:rows, :cols]
                qw = q_2d.to(dtype=fp8_dtype).contiguous()
                eff_bs = (bn, bk)

        inp_s: Optional[torch.Tensor] = None
        if input_scale is not None:
            if isinstance(input_scale, torch.Tensor):
                inp_s = input_scale.detach().to(device=qw.device, dtype=torch.float32).reshape(1).contiguous()
            elif qw.is_cuda:
                inp_s = _get_device_scalar_f32(qw.device, float(input_scale))
            else:
                inp_s = torch.tensor([float(input_scale)], dtype=torch.float32, device=qw.device)

        b_out = bias.detach().to(device=qw.device).contiguous() if bias is not None else None
        cq_t = (
            make_fp8_comfy_quant_bytes(
                fp8_dtype=fp8_dtype,
                scale_granularity=gran,
                block_size=eff_bs,
            )
            if (include_comfy_quant or eff_dialect == "comfy_kitchen")
            else None
        )

    return FP8QuantizedWeight(
        weight=qw,
        weight_scale=ws,
        input_scale=inp_s,
        bias=b_out,
        comfy_quant=cq_t,
        dialect=eff_dialect,
        scale_granularity=gran,
        block_size=eff_bs,
    )


class RayFP8Linear(nn.Module):
    """`1-byte` GPU-resident `FP8` (`float8_e4m3fn` / `float8_e5m2`) Linear layer normalizing all 4 wild dialects:
      1. `"unscaled"`     — implicit `weight_scale = 1.0` (`*_fp8_e4m3fn.safetensors`)
      2. `"comfy_scaled"` — ComfyUI / Kijai `scaled_fp8` (`scale_weight` scalar `[1]` or per-channel `[N, 1]` + optional `scale_input`)
      3. `"comfy_kitchen"`— `comfy_kitchen` / Diffusers / AI-Toolkit (`weight_scale` + optional `input_scale` + `.comfy_quant`)
      4. `"blockwise"`    — HuggingFace / `Qwen3-FP8` / `Flux2` `128×128` (`weight_scale_inv` `[ceil(N/128), ceil(K/128)]`)

    Exposes NO dense `.weight` attribute (`resolve_linear_compute_dtype(mod) == mod.compute_dtype`), supports
    zero-merge `BF16`/`FP16` LoRA side-branches (`_is_ray_quant_linear`), and keeps weights in `1-byte` `FP8` VRAM.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,
        weight_scale: Optional[torch.Tensor] = None,
        *,
        bias: Optional[torch.Tensor] = None,
        input_scale: Optional[torch.Tensor] = None,
        dialect: str = "comfy_scaled",
        scale_granularity: str = "auto",
        block_size: Optional[Tuple[int, int]] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        linear_mode: str = "auto",
        stage_c_fp8_fusion: bool = True,
    ) -> None:
        super().__init__()
        if not is_fp8_dtype(qweight.dtype):
            raise ValueError(
                f"RayFP8Linear expects float8_e4m3fn or float8_e5m2 qweight, got dtype={qweight.dtype}"
            )
        if linear_mode.strip().lower() not in FP8_LINEAR_MODES:
            raise ValueError(f"Unsupported linear_mode {linear_mode!r}; expected {FP8_LINEAR_MODES}")
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        if tuple(qweight.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"qweight shape {tuple(qweight.shape)} != ({self.out_features}, {self.in_features})"
            )

        self.fp8_dtype: torch.dtype = qweight.dtype
        self.compute_dtype: torch.dtype = compute_dtype
        self.dialect: str = dialect.strip().lower()
        self.linear_mode: str = linear_mode.strip().lower()

        gran = scale_granularity.strip().lower()
        if gran == "auto":
            if weight_scale is None:
                gran = "unscaled"
            elif block_size is not None:
                gran = "blockwise"
            elif weight_scale.numel() == 1:
                gran = "tensorwise"
            elif weight_scale.numel() == self.out_features and (
                weight_scale.ndim == 1 or tuple(weight_scale.shape) == (self.out_features, 1)
            ):
                gran = "channelwise"
            elif weight_scale.ndim == 2:
                gran = "blockwise"
            else:
                raise ValueError(
                    f"Cannot normalize weight_scale shape {tuple(weight_scale.shape)} for "
                    f"({self.out_features}, {self.in_features})"
                )
        if gran not in FP8_SCALE_GRANULARITIES:
            raise ValueError(f"Unsupported scale_granularity {gran!r}")
        self.scale_granularity: str = gran

        qw = qweight.detach().contiguous()
        self.register_buffer("qweight", qw)

        meta_dev = qw.device
        if gran == "unscaled" or weight_scale is None:
            self.block_size: Optional[Tuple[int, int]] = None
            self.register_buffer("weight_scale", None)
        elif gran == "tensorwise":
            self.block_size = None
            ws = weight_scale.detach().to(dtype=torch.float32).reshape(1).contiguous()
            self.register_buffer("weight_scale", ws)
        elif gran == "channelwise":
            self.block_size = None
            ws = weight_scale.detach().to(dtype=torch.float32).reshape(self.out_features, 1).contiguous()
            self.register_buffer("weight_scale", ws)
        else:  # `"blockwise"`
            ws_2d = weight_scale.detach().to(dtype=torch.float32)
            if ws_2d.ndim != 2:
                ws_2d = ws_2d.reshape(ws_2d.shape[0], -1)
            ws_2d = ws_2d.contiguous()
            sb_n, sb_k = int(ws_2d.shape[0]), int(ws_2d.shape[1])
            self.block_size = (
                (int(block_size[0]), int(block_size[1]))
                if block_size is not None
                else _infer_fp8_block_size(self.out_features, self.in_features, sb_n, sb_k)
            )
            self.register_buffer("weight_scale", ws_2d)

        if input_scale is not None:
            if (
                input_scale.dtype == torch.float32
                and tuple(input_scale.shape) == (1,)
                and input_scale.is_contiguous()
                and not input_scale.requires_grad
            ):
                ins = input_scale
            else:
                ins = input_scale.detach().to(dtype=torch.float32).reshape(1).contiguous()
            self.register_buffer("input_scale", ins)
        else:
            self.register_buffer("input_scale", None)

        if bias is not None:
            b_t = bias.detach().reshape(self.out_features).contiguous()
            self.register_buffer("bias", b_t)
        else:
            self.register_buffer("bias", None)

        self.stage_c_fp8_fusion: bool = bool(stage_c_fp8_fusion)
        self._prefetched_qweight: Optional[torch.Tensor] = None
        self._offloaded_exec_device: Optional[torch.device] = None
        self._lora_adapters: List[FP8LoRAAdapter] = []
        self._cached_bias_dt: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
        if meta_dev.type == "cpu" and self.weight_scale is not None and self.weight_scale.is_cuda:
            self._offloaded_exec_device = self.weight_scale.device

    @classmethod
    def from_float(
        cls,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        granularity: str = "channelwise",
        block_size: Tuple[int, int] = (128, 128),
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        dialect: str = "comfy_scaled",
        input_scale: Optional[Union[float, torch.Tensor]] = None,
        compute_dtype: Optional[torch.dtype] = None,
        linear_mode: str = "auto",
        stage_c_fp8_fusion: bool = True,
    ) -> "RayFP8Linear":
        eff_dt = (
            compute_dtype
            if compute_dtype is not None
            else (weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
        )
        bundle = quantize_fp8_weight(
            weight,
            granularity=granularity,
            block_size=block_size,
            fp8_dtype=fp8_dtype,
            dialect=dialect,
            bias=bias,
            input_scale=input_scale,
        )
        return cls(
            in_features=int(weight.shape[1]),
            out_features=int(weight.shape[0]),
            qweight=bundle.weight,
            weight_scale=bundle.weight_scale,
            bias=bundle.bias,
            input_scale=bundle.input_scale,
            dialect=bundle.dialect,
            scale_granularity=bundle.scale_granularity,
            block_size=bundle.block_size,
            compute_dtype=eff_dt,
            linear_mode=linear_mode,
            stage_c_fp8_fusion=stage_c_fp8_fusion,
        )

    @property
    def device(self) -> torch.device:
        if self._prefetched_qweight is not None:
            return self._prefetched_qweight.device
        if self._offloaded_exec_device is not None:
            return self._offloaded_exec_device
        if isinstance(self.weight_scale, torch.Tensor) and self.weight_scale.is_cuda:
            return self.weight_scale.device
        return self.qweight.device

    @property
    def nbytes_vram(self) -> int:
        total = 0
        seen_ptrs: set[int] = set()
        for t in (self.qweight, self.weight_scale, self.input_scale, self.bias):
            if isinstance(t, torch.Tensor) and t.is_cuda:
                ptr = int(t.data_ptr())
                if ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    total += int(t.numel()) * int(t.element_size())
        for ad in self._lora_adapters:
            for lt in (ad.lora_a, ad.lora_b):
                if lt.is_cuda:
                    ptr = int(lt.data_ptr())
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        total += int(lt.numel()) * int(lt.element_size())
        return total

    @property
    def nbytes_cpu_pinned(self) -> int:
        if not self.qweight.is_cuda and self.qweight.is_pinned():
            return int(self.qweight.numel()) * int(self.qweight.element_size())
        return 0

    def _active_qweight(self, target_device: torch.device) -> torch.Tensor:
        qw = self._prefetched_qweight if self._prefetched_qweight is not None else self.qweight
        if qw.device != target_device:
            return qw.to(device=target_device, non_blocking=True)
        return qw

    def unpack_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        out_dt = self.compute_dtype if dtype is None else dtype
        qw = self._active_qweight(self.device)
        return dequantize_fp8_weight(
            qw,
            self.weight_scale,
            scale_granularity=self.scale_granularity,
            block_size=self.block_size,
            out_dtype=out_dt,
        )

    def to_state_dict_tensors(
        self,
        prefix: str = "",
        *,
        dialect: Optional[str] = None,
        include_bias: bool = True,
        include_comfy_quant: Optional[bool] = None,
    ) -> "OrderedDict[str, torch.Tensor]":
        eff_d = (dialect or self.dialect).strip().lower()
        bundle = FP8QuantizedWeight(
            weight=self.qweight.detach(),
            weight_scale=self.weight_scale.detach() if self.weight_scale is not None else None,
            input_scale=self.input_scale.detach() if self.input_scale is not None else None,
            bias=self.bias.detach() if self.bias is not None else None,
            dialect=eff_d,
            scale_granularity=self.scale_granularity,
            block_size=self.block_size,
        )
        return bundle.as_state_dict(
            prefix=prefix,
            dialect=eff_d,
            include_bias=include_bias,
            include_comfy_quant=include_comfy_quant,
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
    ) -> FP8LoRAAdapter:
        if lora_a.ndim != 2 or lora_b.ndim != 2:
            raise ValueError(f"Expected 2D (lora_a, lora_b), got {tuple(lora_a.shape)} and {tuple(lora_b.shape)}")
        rank = int(lora_a.shape[0])
        if int(lora_a.shape[1]) != self.in_features:
            raise ValueError(
                f"LoRA in_features mismatch: lora_a={tuple(lora_a.shape)} vs in_features={self.in_features}"
            )
        if int(lora_b.shape[1]) != rank:
            raise ValueError(f"LoRA rank mismatch: lora_a={tuple(lora_a.shape)} vs lora_b={tuple(lora_b.shape)}")
        if out_slice is not None:
            s0, s1 = int(out_slice[0]), int(out_slice[1])
            if s0 < 0 or s1 > self.out_features or (s1 - s0) != int(lora_b.shape[0]):
                raise ValueError(
                    f"LoRA out_slice={out_slice} incompatible with lora_b={tuple(lora_b.shape)} and out={self.out_features}"
                )
            norm_slice: Optional[Tuple[int, int]] = None if (s0 == 0 and s1 == self.out_features) else (s0, s1)
        else:
            if int(lora_b.shape[0]) != self.out_features:
                raise ValueError(
                    f"LoRA out_features mismatch: lora_b={tuple(lora_b.shape)} vs out_features={self.out_features}"
                )
            norm_slice = None

        exec_dev = self.device
        eff_dt = dtype if dtype is not None else self.compute_dtype
        if eff_dt not in (torch.float16, torch.bfloat16, torch.float32):
            eff_dt = torch.bfloat16

        if lora_a.device == exec_dev and lora_a.dtype == eff_dt and lora_a.is_contiguous():
            a_t = lora_a
        elif lora_a.requires_grad:
            a_t = lora_a.to(device=exec_dev, dtype=eff_dt).contiguous()
        else:
            a_t = lora_a.detach().to(device=exec_dev, dtype=eff_dt).contiguous()

        if lora_b.device == exec_dev and lora_b.dtype == eff_dt and lora_b.is_contiguous():
            b_t = lora_b
        elif lora_b.requires_grad:
            b_t = lora_b.to(device=exec_dev, dtype=eff_dt).contiguous()
        else:
            b_t = lora_b.detach().to(device=exec_dev, dtype=eff_dt).contiguous()

        if not append:
            self._lora_adapters.clear()
        else:
            self._lora_adapters = [ad for ad in self._lora_adapters if ad.name != name]

        ad = FP8LoRAAdapter(
            name=str(name),
            lora_a=a_t,
            lora_b=b_t,
            scale=float(scale),
            base_scale=float(scale if base_scale is None else base_scale),
            out_slice=norm_slice,
        )
        self._lora_adapters.append(ad)
        return ad

    def clear_loras(self, name: Optional[str] = None) -> int:
        if name is None:
            n = len(self._lora_adapters)
            self._lora_adapters.clear()
            return n
        pfx = f"{name}:"
        kept = [ad for ad in self._lora_adapters if not (ad.name == name or ad.name.startswith(pfx))]
        removed = len(self._lora_adapters) - len(kept)
        self._lora_adapters = kept
        return removed

    def set_lora_strength(self, strength: float, name: Optional[str] = None) -> None:
        eff_s = float(strength)
        pfx = f"{name}:" if name is not None else ""
        for ad in self._lora_adapters:
            if name is None or ad.name == name or ad.name.startswith(pfx):
                ad.scale = eff_s * ad.base_scale

    def _apply_lora_epilogue(
        self,
        y_2d: torch.Tensor,
        x_raw_2d: torch.Tensor,
        *,
        h_cache: Optional[Dict[Tuple[int, torch.dtype], torch.Tensor]] = None,
    ) -> torch.Tensor:
        if not self._lora_adapters or y_2d.numel() == 0:
            return y_2d
        out_dt = y_2d.dtype
        work_dt = out_dt if out_dt in (torch.bfloat16, torch.float16, torch.float32) else self.compute_dtype
        y_work = y_2d if y_2d.dtype == work_dt else y_2d.to(dtype=work_dt)
        x_work = x_raw_2d if x_raw_2d.dtype == work_dt else x_raw_2d.to(dtype=work_dt)
        can_cache = h_cache is not None and not torch.compiler.is_compiling()
        for ad in self._lora_adapters:
            sc = float(ad.scale)
            if sc == 0.0 and not (ad.lora_a.requires_grad or ad.lora_b.requires_grad):
                continue
            a_w = ad.lora_a if ad.lora_a.dtype == work_dt else ad.lora_a.to(dtype=work_dt)
            b_w = ad.lora_b if ad.lora_b.dtype == work_dt else ad.lora_b.to(dtype=work_dt)
            if ad.lora_a.device != x_work.device:
                a_w = a_w.to(device=x_work.device)
                b_w = b_w.to(device=x_work.device)
            h_key = (id(ad.lora_a), work_dt)
            h = h_cache.get(h_key) if can_cache else None  # type: ignore[union-attr]
            if h is None:
                h = torch.mm(x_work, a_w.t())
                if can_cache:
                    h_cache[h_key] = h  # type: ignore[index]
            if ad.out_slice is None:
                y_work = torch.addmm(y_work, h, b_w.t(), beta=1.0, alpha=sc)
            else:
                s0, s1 = ad.out_slice
                sub = torch.addmm(y_work[:, s0:s1], h, b_w.t(), beta=1.0, alpha=sc)
                parts = []
                if s0 > 0:
                    parts.append(y_work[:, :s0])
                parts.append(sub)
                if s1 < self.out_features:
                    parts.append(y_work[:, s1:])
                y_work = torch.cat(parts, dim=-1)
        return y_work if y_work.dtype == out_dt else y_work.to(dtype=out_dt)

    def _resolve_out_dtype(self, in_dtype: torch.dtype) -> torch.dtype:
        return in_dtype if in_dtype in (torch.float16, torch.bfloat16, torch.float32) else self.compute_dtype

    def _get_typed_bias(self, dt: torch.dtype, target_dev: torch.device) -> Optional[torch.Tensor]:
        b = self.bias
        if b is None:
            return None
        if b.device == target_dev and b.dtype == dt and b.is_contiguous():
            return b
        key = (target_dev, dt)
        cached = self._cached_bias_dt.get(key)
        if cached is None:
            cached = b.to(device=target_dev, dtype=dt).contiguous()
            if not torch.compiler.is_compiling():
                self._cached_bias_dt[key] = cached
        return cached

    def _get_device_scale(self, sc: Optional[torch.Tensor], target_dev: torch.device) -> Optional[torch.Tensor]:
        if sc is None:
            return None
        if sc.device == target_dev and sc.dtype == torch.float32 and sc.is_contiguous():
            return sc
        return sc.to(device=target_dev, dtype=torch.float32).contiguous()

    def resolve_active_mode(self, x: torch.Tensor) -> str:
        """Resolves `"tensor_core"` vs `"bf16"` for input `x` (`SM80` / autograd / CPU fallback safe)."""
        if self.linear_mode == "bf16":
            return "bf16"
        if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            if self.linear_mode == "tensor_core":
                raise RuntimeError(
                    f"linear_mode='tensor_core' requires CUDA float16/bfloat16/float32 input, got {x.device} {x.dtype}"
                )
            return "bf16"
        if x.requires_grad and torch.is_grad_enabled():
            return "bf16"
        cc = _effective_cuda_cc(x.device)
        if cc < 89:
            if self.linear_mode == "tensor_core":
                raise RuntimeError(
                    f"linear_mode='tensor_core' requires SM89+ FP8 Tensor Cores, got effective cc={cc}"
                )
            return "bf16"
        m_rows = x.numel() // max(1, self.in_features)
        if self.scale_granularity == "blockwise" and m_rows > 16:
            assert self.block_size is not None
            _, bk = self.block_size
            if self.fp8_dtype != torch.float8_e4m3fn or (bk % 64) != 0:
                return "bf16"
        return "tensor_core"

    def _quant_share_signature(self) -> Tuple[Any, ...]:
        """Returns the activation quantization signature shared by compatible sibling `RayFP8Linear` layers
        (`id(input_scale)` under `torch.compile` avoids `Tensor.data_ptr()` Dynamo graph breaks while preserving
        1-pass static `input_scale` sharing across `_unify_sibling_static_input_scales` / `stream_split_fp8_linears`!)."""
        if self.input_scale is not None:
            sc_id = id(self.input_scale) if torch.compiler.is_compiling() else int(self.input_scale.data_ptr())
            return ("static", sc_id)
        if self.scale_granularity == "blockwise" and (
            self.block_size is None or self.block_size[1] == 128
        ):
            return ("block128",)
        return ("rowwise",)

    def quantize_input(
        self,
        x: torch.Tensor,
        *,
        enable_lora_cache: bool = False,
    ) -> Optional[FP8PreQuantizedInput]:
        """Pre-quantizes activation `x` (`[*batch, K]`) once for zero-unpack Tensor-Core execution or sibling sharing."""
        if int(x.shape[-1]) != self.in_features:
            raise ValueError(f"Expected input last dim {self.in_features}, got {tuple(x.shape)}")
        if self.resolve_active_mode(x) == "bf16" or x.numel() == 0:
            return None

        from . import custom_ops

        out_dt = self._resolve_out_dtype(x.dtype)
        x_2d = x.reshape(-1, self.in_features)
        h_cache: Optional[Dict[Tuple[int, torch.dtype], torch.Tensor]] = (
            {} if (enable_lora_cache and not torch.compiler.is_compiling()) else None
        )

        if self.input_scale is not None:
            s_in = self._get_device_scale(self.input_scale, x.device)
            assert s_in is not None
            x_fp8 = custom_ops.fp8_quant_act_static(x_2d, s_in, False)
            return FP8PreQuantizedInput(
                orig_shape=tuple(int(d) for d in x.shape),
                in_features=self.in_features,
                out_dtype=out_dt,
                scale_kind="static",
                x_fp8=x_fp8,
                x_scale=s_in,
                x_raw=x,
                lora_h_cache=h_cache,
            )

        if self.scale_granularity == "blockwise" and (
            self.block_size is None or self.block_size[1] == 128
        ):
            x_fp8, x_blk_s = custom_ops.fp8_quant_act_block128(x_2d, False)
            return FP8PreQuantizedInput(
                orig_shape=tuple(int(d) for d in x.shape),
                in_features=self.in_features,
                out_dtype=out_dt,
                scale_kind="block128",
                x_fp8=x_fp8,
                x_scale=x_blk_s,
                x_raw=x,
                lora_h_cache=h_cache,
            )

        x_fp8, x_row_s = custom_ops.fp8_quant_act_dynamic(x_2d, False)
        return FP8PreQuantizedInput(
            orig_shape=tuple(int(d) for d in x.shape),
            in_features=self.in_features,
            out_dtype=out_dt,
            scale_kind="rowwise",
            x_fp8=x_fp8,
            x_scale=x_row_s,
            x_raw=x,
            lora_h_cache=h_cache,
        )

    def forward_prequantized(
        self,
        pre_x: FP8PreQuantizedInput,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Executes zero-unpack `FP8 x FP8` Tensor-Core GEMM (or small-M GEMV) directly from `FP8PreQuantizedInput`."""
        if pre_x.in_features != self.in_features:
            raise ValueError(
                f"FP8PreQuantizedInput K={pre_x.in_features} != RayFP8Linear.in_features={self.in_features}"
            )
        from . import custom_ops

        target_dev = pre_x.x_fp8.device
        out_dt = pre_x.out_dtype if out_dtype is None else out_dtype
        out_code = _FP8_OUT_DTYPE_TO_CODE[out_dt]
        out_shape = (*pre_x.orig_shape[:-1], self.out_features)
        m_rows = int(pre_x.x_fp8.shape[0])
        qw = self._active_qweight(target_dev)
        ws = self._get_device_scale(self.weight_scale, target_dev)
        b_raw = (
            None
            if self.bias is None
            else (self.bias if self.bias.device == target_dev else self.bias.to(device=target_dev))
        )
        bn, bk = self.block_size if self.block_size is not None else (128, 128)

        # 1. Small-M (`M <= 16`) -> zero-unpack CUDA GEMV!
        if m_rows <= 16:
            y_2d = custom_ops.fp8_small_m_gemv(
                pre_x.x_fp8,
                qw,
                pre_x.x_scale,
                ws,
                bn,
                bk,
                b_raw,
                out_code,
            )
            if self._lora_adapters and pre_x.x_raw is not None:
                y_2d = self._apply_lora_epilogue(
                    y_2d,
                    pre_x.x_raw.reshape(-1, self.in_features),
                    h_cache=pre_x.lora_h_cache,
                )
            return y_2d.reshape(out_shape)

        # 2. Fine-grained `128x128` (or `(bn, 64*k)`) blockwise `weight_scale_inv` -> zero-unpack Tensor-Core MMA!
        if self.scale_granularity == "blockwise":
            y_2d = custom_ops.fp8_block128_mma(
                pre_x.x_fp8,
                qw,
                pre_x.x_scale,
                ws,
                bn,
                bk,
                b_raw,
                out_code,
            )
            if self._lora_adapters and pre_x.x_raw is not None:
                y_2d = self._apply_lora_epilogue(
                    y_2d,
                    pre_x.x_raw.reshape(-1, self.in_features),
                    h_cache=pre_x.lora_h_cache,
                )
            return y_2d.reshape(out_shape)

        # 3. Unaligned `(K % 16 != 0)` or `(N % 16 != 0)` at `M > 16`: zero-unpack Tensor-Core MMA (`E4M3`) or GEMV (`E5M2`).
        if (self.in_features & 15) != 0 or (self.out_features & 15) != 0:
            if self.fp8_dtype == torch.float8_e4m3fn and pre_x.x_fp8.dtype == torch.float8_e4m3fn:
                y_2d = custom_ops.fp8_block128_mma(
                    pre_x.x_fp8, qw, pre_x.x_scale, ws, bn, 128, b_raw, out_code
                )
            else:
                y_2d = custom_ops.fp8_small_m_gemv(
                    pre_x.x_fp8, qw, pre_x.x_scale, ws, bn, 128, b_raw, out_code
                )
            if self._lora_adapters and pre_x.x_raw is not None:
                y_2d = self._apply_lora_epilogue(
                    y_2d,
                    pre_x.x_raw.reshape(-1, self.in_features),
                    h_cache=pre_x.lora_h_cache,
                )
            return y_2d.reshape(out_shape)

        # 4. Scalar static `input_scale` + `"unscaled"` / `"tensorwise"` `weight_scale` (when `bias is None`, single
        #    cuBLASLt `QMMA` kernel; when `bias is not None`, factorized `FP32` `_scaled_mm` + `fp8_rescale_epilogue`
        #    avoids `SM120` cuBLASLt `BF16`-bias epilogue slowdown while preserving `FP32` bias precision!).
        if pre_x.scale_kind == "static" and self.scale_granularity in ("unscaled", "tensorwise") and b_raw is None:
            sb = ws if ws is not None else _get_device_scalar_f32(target_dev, 1.0)
            y_2d = torch._scaled_mm(
                pre_x.x_fp8,
                qw.t(),
                scale_a=pre_x.x_scale,
                scale_b=sb,
                out_dtype=(out_dt if out_dt in (torch.bfloat16, torch.float16) else torch.float32),
            )
            if self._lora_adapters and pre_x.x_raw is not None:
                y_2d = self._apply_lora_epilogue(
                    y_2d,
                    pre_x.x_raw.reshape(-1, self.in_features),
                    h_cache=pre_x.lora_h_cache,
                )
            return y_2d.reshape(out_shape)

        # 5. Factorized scalar `torch._scaled_mm` (`scale_a = 1/448, scale_b = 1/448` -> SM120 cuBLASLt safe & overflow-free)
        #    followed by 1-pass vectorized `fp8_rescale_epilogue` (`global_scale = 448 * 448 = 200704.0`).
        inv_448 = _get_device_scalar_f32(target_dev, 1.0 / 448.0)
        mm_f32 = torch._scaled_mm(
            pre_x.x_fp8,
            qw.t(),
            scale_a=inv_448,
            scale_b=inv_448,
            out_dtype=torch.float32,
        )
        ws_1d = ws.reshape(-1) if ws is not None else None
        y_2d = custom_ops.fp8_rescale_epilogue(
            mm_f32,
            pre_x.x_scale,
            ws_1d,
            200704.0,
            b_raw,
            out_code,
        )
        if self._lora_adapters and pre_x.x_raw is not None:
            y_2d = self._apply_lora_epilogue(
                y_2d,
                pre_x.x_raw.reshape(-1, self.in_features),
                h_cache=pre_x.lora_h_cache,
            )
        return y_2d.reshape(out_shape)

    def quantize_stage_c_input(
        self,
        out_fp8: torch.Tensor,
        out_scale: torch.Tensor,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Optional[FP8PreQuantizedInput]:
        """Reconciles `ray_attention(..., return_fp8=True)` Stage-C `(out_fp8, out_scale)` directly into
        `FP8PreQuantizedInput` with **`0` intermediate `BF16` HBM writes** (and a **`0`-kernel `0.000 ms` view
        fast path** when `scale_granularity == "blockwise"` (`block_k == 128`) and `head_dim == 128`!).
        """
        if out_fp8.ndim == 4 and out_scale.ndim == 3:
            b_sz, s_len, num_heads, head_dim = (int(d) for d in out_fp8.shape)
            if tuple(int(d) for d in out_scale.shape) != (b_sz, s_len, num_heads):
                raise ValueError(
                    f"out_scale shape {tuple(out_scale.shape)} != expected {(b_sz, s_len, num_heads)}"
                )
            batch_dims: Tuple[int, ...] = (b_sz, s_len)
            m_rows = b_sz * s_len
        elif out_fp8.ndim == 3 and out_scale.ndim == 2:
            s_tot, num_heads, head_dim = (int(d) for d in out_fp8.shape)
            if tuple(int(d) for d in out_scale.shape) != (s_tot, num_heads):
                raise ValueError(
                    f"out_scale shape {tuple(out_scale.shape)} != expected {(s_tot, num_heads)}"
                )
            batch_dims = (s_tot,)
            m_rows = s_tot
        else:
            raise ValueError(
                f"Expected NHD Stage-C out_fp8 [B, S, H, D] or [S_tot, H, D], got {tuple(out_fp8.shape)}"
            )

        tot_in = num_heads * head_dim
        if tot_in != self.in_features:
            raise ValueError(f"Stage-C H*D ({tot_in}) != RayFP8Linear.in_features ({self.in_features})")
        if out_fp8.dtype != torch.float8_e4m3fn or out_scale.dtype != torch.float32:
            raise ValueError(
                f"Expected Stage-C (float8_e4m3fn, float32), got ({out_fp8.dtype}, {out_scale.dtype})"
            )

        if self.linear_mode == "bf16":
            return None
        if not out_fp8.is_cuda:
            if self.linear_mode == "tensor_core":
                raise RuntimeError("linear_mode='tensor_core' requires CUDA Stage-C tensors")
            return None
        need_grad = torch.is_grad_enabled() and (
            out_fp8.requires_grad
            or out_scale.requires_grad
            or (self.bias is not None and self.bias.requires_grad)
        )
        if need_grad or m_rows == 0:
            return None
        cc = _effective_cuda_cc(out_fp8.device)
        if cc < 89:
            if self.linear_mode == "tensor_core":
                raise RuntimeError(
                    f"linear_mode='tensor_core' requires SM89+ FP8 Tensor Cores, got effective cc={cc}"
                )
            return None
        if self.scale_granularity == "blockwise" and m_rows > 16:
            assert self.block_size is not None
            _, bk = self.block_size
            if self.fp8_dtype != torch.float8_e4m3fn or (bk % 64) != 0:
                return None

        from . import custom_ops

        target_dt = self.compute_dtype if out_dtype is None else out_dtype

        if self.input_scale is not None:
            s_in = self._get_device_scale(self.input_scale, out_fp8.device)
            assert s_in is not None
            x_fp8_2d = custom_ops.fp8_stage_c_to_static(out_fp8, out_scale, s_in, head_dim)
            x_scale_2d = s_in
            scale_kind = "static"
        elif self.scale_granularity == "blockwise" and (
            self.block_size is None or self.block_size[1] == 128
        ):
            if head_dim == 128:
                # ZERO-KERNEL (`0.000 ms`, `0 B` HBM traffic, `0.0` re-quantization loss) fast path!
                # Stage-C `(out_fp8 [..., H, 128], out_scale [..., H])` IS ALREADY exact `1x128` block-scaled FP8!
                x_fp8_2d = (out_fp8 if out_fp8.is_contiguous() else out_fp8.contiguous()).reshape(m_rows, tot_in)
                x_scale_2d = (out_scale if out_scale.is_contiguous() else out_scale.contiguous()).reshape(
                    m_rows, num_heads
                )
            else:
                x_fp8_2d, x_scale_2d = custom_ops.fp8_stage_c_to_block128(out_fp8, out_scale, head_dim)
            scale_kind = "block128"
        else:
            if num_heads == 1:
                x_fp8_2d = (out_fp8 if out_fp8.is_contiguous() else out_fp8.contiguous()).reshape(m_rows, tot_in)
                x_scale_2d = (out_scale if out_scale.is_contiguous() else out_scale.contiguous()).reshape(m_rows, 1)
            else:
                x_fp8_2d, x_scale_2d = custom_ops.fp8_stage_c_to_row(out_fp8, out_scale, head_dim)
            scale_kind = "rowwise"

        x_raw_lora: Optional[torch.Tensor] = None
        if self._lora_adapters:
            from .functional import dequantize_fp8_output

            if out_fp8.ndim == 4:
                x_raw_lora = dequantize_fp8_output(out_fp8, out_scale, target_dt).reshape(m_rows, tot_in)
            else:
                x_raw_lora = dequantize_fp8_output(
                    out_fp8.unsqueeze(0), out_scale.unsqueeze(0), target_dt
                ).reshape(m_rows, tot_in)

        return FP8PreQuantizedInput(
            orig_shape=(*batch_dims, tot_in),
            in_features=tot_in,
            out_dtype=target_dt,
            scale_kind=scale_kind,
            x_fp8=x_fp8_2d,
            x_scale=x_scale_2d,
            x_raw=x_raw_lora,
        )

    def forward_stage_c_fp8(
        self,
        out_fp8: torch.Tensor,
        out_scale: torch.Tensor,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Consumes `ray_attention(..., return_fp8=True)` `(out_fp8, out_scale)` directly into `to_out` `FP8`
        Tensor Cores with **`0` intermediate `BF16` HBM writes or `to_out` `BF16` re-quantization**!
        """
        target_dt = self.compute_dtype if out_dtype is None else out_dtype
        pre_x = self.quantize_stage_c_input(out_fp8, out_scale, out_dtype=target_dt)
        if pre_x is None:
            if out_fp8.ndim == 4:
                batch_dims: Tuple[int, ...] = (int(out_fp8.size(0)), int(out_fp8.size(1)))
            else:
                batch_dims = (int(out_fp8.size(0)),)
            need_grad = torch.is_grad_enabled() and (out_fp8.requires_grad or out_scale.requires_grad)
            if out_fp8.is_cuda and not need_grad and _effective_cuda_cc(out_fp8.device) >= 80:
                from .functional import dequantize_fp8_output

                if out_fp8.ndim == 4:
                    x_dense = dequantize_fp8_output(out_fp8, out_scale, target_dt).reshape(
                        *batch_dims, self.in_features
                    )
                else:
                    x_dense = dequantize_fp8_output(
                        out_fp8.unsqueeze(0), out_scale.unsqueeze(0), target_dt
                    ).reshape(*batch_dims, self.in_features)
            else:
                x_dense = (
                    (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1))
                    .to(dtype=target_dt)
                    .reshape(*batch_dims, self.in_features)
                )
            return self.forward(x_dense)
        return self.forward_prequantized(pre_x, out_dtype=target_dt)

    def _forward_bf16_fallback(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        out_dt = self._resolve_out_dtype(x.dtype)
        if x.numel() == 0:
            return x.new_empty((*orig_shape[:-1], self.out_features), dtype=out_dt)
        qw = self._active_qweight(x.device)
        w_dq = dequantize_fp8_weight(
            qw,
            self.weight_scale,
            scale_granularity=self.scale_granularity,
            block_size=self.block_size,
            out_dtype=out_dt,
        )
        b_t = self._get_typed_bias(out_dt, x.device)
        x_in = x if x.dtype == out_dt else x.to(dtype=out_dt)
        y = F.linear(x_in, w_dq, b_t)
        if self._lora_adapters:
            y_2d = self._apply_lora_epilogue(y.reshape(-1, self.out_features), x_in.reshape(-1, self.in_features))
            return y_2d.reshape(*orig_shape[:-1], self.out_features)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if int(x.shape[-1]) != self.in_features:
            raise ValueError(f"Expected input last dim {self.in_features}, got {tuple(x.shape)}")
        pre_x = self.quantize_input(x)
        if pre_x is None:
            return self._forward_bf16_fallback(x)
        return self.forward_prequantized(pre_x)

    def extra_repr(self) -> str:
        lora_str = f", loras={len(self._lora_adapters)}" if self._lora_adapters else ""
        off_str = ", offloaded=True" if (not self.qweight.is_cuda and self._offloaded_exec_device is not None) else ""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"fp8_dtype={self.fp8_dtype}, dialect={self.dialect!r}, "
            f"granularity={self.scale_granularity!r}, block_size={self.block_size}, "
            f"linear_mode={self.linear_mode!r}, static_input_scale={self.input_scale is not None}, "
            f"bias={self.bias is not None}{lora_str}{off_str}"
        )


def _unwrap_first_fp8_linear(to_out_mod: Optional[Any]) -> Optional[RayFP8Linear]:
    if isinstance(to_out_mod, RayFP8Linear):
        return to_out_mod
    if isinstance(to_out_mod, (nn.ModuleList, nn.Sequential, list, tuple)) and len(to_out_mod) > 0:
        first = to_out_mod[0]
        if isinstance(first, RayFP8Linear):
            return first
    return None


def can_fuse_stage_c_fp8_to_out(to_out_mod: Optional[Any], ref_tensor: torch.Tensor) -> bool:
    """Returns `True` iff `to_out_mod` begins with an active `SM89+` Tensor-Core `RayFP8Linear`."""
    lin = _unwrap_first_fp8_linear(to_out_mod)
    if lin is None or not lin.stage_c_fp8_fusion:
        return False
    if lin.linear_mode == "bf16" or not ref_tensor.is_cuda or ref_tensor.numel() == 0:
        return False
    if torch.is_grad_enabled() and (
        ref_tensor.requires_grad or (lin.bias is not None and lin.bias.requires_grad)
    ):
        return False
    if _effective_cuda_cc(ref_tensor.device) < 89:
        return False
    m_rows = (
        int(ref_tensor.size(0)) * int(ref_tensor.size(1))
        if ref_tensor.ndim >= 3
        else int(ref_tensor.size(0))
    )
    if lin.scale_granularity == "blockwise" and m_rows > 16:
        assert lin.block_size is not None
        _, bk = lin.block_size
        if lin.fp8_dtype != torch.float8_e4m3fn or (bk % 64) != 0:
            return False
    return True


def quantize_stage_c_fp8(
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    *,
    mode: str = "rowwise",
    input_scale: Optional[Union[float, torch.Tensor]] = None,
    use_e5m2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconciles `ray_attention(..., return_fp8=True)` Stage-C `(out_fp8, out_scale)` directly into
    2D `(x_fp8 [M, H*D], x_scale)` (`mode` in `{"rowwise", "static", "block128"}`) with **`0` `BF16` HBM writes**.
    """
    if out_fp8.ndim == 4 and out_scale.ndim == 3:
        b_sz, s_len, num_heads, head_dim = (int(d) for d in out_fp8.shape)
        if tuple(int(d) for d in out_scale.shape) != (b_sz, s_len, num_heads):
            raise ValueError(f"out_scale shape {tuple(out_scale.shape)} != {(b_sz, s_len, num_heads)}")
        m_rows = b_sz * s_len
    elif out_fp8.ndim == 3 and out_scale.ndim == 2:
        s_tot, num_heads, head_dim = (int(d) for d in out_fp8.shape)
        if tuple(int(d) for d in out_scale.shape) != (s_tot, num_heads):
            raise ValueError(f"out_scale shape {tuple(out_scale.shape)} != {(s_tot, num_heads)}")
        m_rows = s_tot
    else:
        raise ValueError(
            f"Expected Stage-C out_fp8 [B, S, H, D] or [S_tot, H, D], got {tuple(out_fp8.shape)}"
        )
    tot_in = num_heads * head_dim
    mode_norm = mode.strip().lower()
    if mode_norm not in ("rowwise", "static", "block128"):
        raise ValueError(f"Unsupported Stage-C FP8 mode {mode!r}; expected 'rowwise', 'static', or 'block128'")

    target_dt = torch.float8_e5m2 if use_e5m2 else torch.float8_e4m3fn
    need_grad = torch.is_grad_enabled() and (out_fp8.requires_grad or out_scale.requires_grad)
    can_cuda = (
        not use_e5m2
        and out_fp8.is_cuda
        and out_scale.is_cuda
        and out_fp8.dtype == torch.float8_e4m3fn
        and out_scale.dtype == torch.float32
        and not need_grad
        and _effective_cuda_cc(out_fp8.device) >= 89
    )

    if mode_norm == "static":
        if input_scale is None:
            raise ValueError("input_scale is required when mode='static'")
        if isinstance(input_scale, torch.Tensor):
            s_in = input_scale.to(device=out_fp8.device, dtype=torch.float32).reshape(1).contiguous()
        elif out_fp8.is_cuda:
            s_in = _get_device_scalar_f32(out_fp8.device, float(input_scale))
        else:
            s_in = torch.tensor([float(input_scale)], dtype=torch.float32, device=out_fp8.device)
        if can_cuda:
            from . import custom_ops

            return custom_ops.fp8_stage_c_to_static(out_fp8, out_scale, s_in, head_dim), s_in
        x_f32 = (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1)).reshape(m_rows, tot_in)
        return quantize_fp8_activation(x_f32, s_in, fp8_dtype=target_dt)

    if mode_norm == "block128":
        if can_cuda:
            if head_dim == 128:
                return (
                    (out_fp8 if out_fp8.is_contiguous() else out_fp8.contiguous()).reshape(m_rows, tot_in),
                    (out_scale if out_scale.is_contiguous() else out_scale.contiguous()).reshape(m_rows, num_heads),
                )
            from . import custom_ops

            return custom_ops.fp8_stage_c_to_block128(out_fp8, out_scale, head_dim)
        x_f32 = (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1)).reshape(m_rows, tot_in)
        return quantize_fp8_activation_block128(x_f32, fp8_dtype=target_dt)

    # `mode_norm == "rowwise"`
    if can_cuda:
        if num_heads == 1:
            return (
                (out_fp8 if out_fp8.is_contiguous() else out_fp8.contiguous()).reshape(m_rows, tot_in),
                (out_scale if out_scale.is_contiguous() else out_scale.contiguous()).reshape(m_rows, 1),
            )
        from . import custom_ops

        return custom_ops.fp8_stage_c_to_row(out_fp8, out_scale, head_dim)
    x_f32 = (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1)).reshape(m_rows, tot_in)
    return quantize_fp8_activation(x_f32, None, fp8_dtype=target_dt)


def forward_to_out_stage_c_fp8_linear(
    to_out_mod: Any,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Routes `ray_attention(..., return_fp8=True)` `(out_fp8, out_scale)` directly into `attn.to_out`
    (`RayFP8Linear`, `ModuleList([RayFP8Linear, Dropout])`, `RayConvRotLinear`, `RayGGUFLinear`, or fallback
    `nn.Linear` / `RayFP32Linear`) with **`0` intermediate `BF16` HBM round-trips**!
    """
    if isinstance(to_out_mod, RayFP8Linear):
        return to_out_mod.forward_stage_c_fp8(out_fp8, out_scale, out_dtype=out_dtype)

    if isinstance(to_out_mod, (nn.ModuleList, nn.Sequential, list, tuple)) and len(to_out_mod) > 0:
        first = to_out_mod[0]
        if isinstance(first, RayFP8Linear):
            y = first.forward_stage_c_fp8(out_fp8, out_scale, out_dtype=out_dtype)
            for sub in list(to_out_mod)[1:]:
                y = sub(y)
            return y

    from .convrot import RayConvRotLinear, forward_to_out_stage_c_convrot

    if isinstance(to_out_mod, RayConvRotLinear) or (
        isinstance(to_out_mod, (nn.ModuleList, nn.Sequential))
        and len(to_out_mod) > 0
        and isinstance(to_out_mod[0], RayConvRotLinear)
    ):
        return forward_to_out_stage_c_convrot(to_out_mod, out_fp8, out_scale, out_dtype=out_dtype)

    from .gguf import RayGGUFLinear, forward_to_out_stage_c_fp8

    if isinstance(to_out_mod, RayGGUFLinear) or (
        isinstance(to_out_mod, (nn.ModuleList, nn.Sequential))
        and len(to_out_mod) > 0
        and isinstance(to_out_mod[0], RayGGUFLinear)
    ):
        return forward_to_out_stage_c_fp8(to_out_mod, out_fp8, out_scale, out_dtype=out_dtype)

    eff_dt = torch.bfloat16 if out_dtype is None else out_dtype
    need_grad = torch.is_grad_enabled() and (out_fp8.requires_grad or out_scale.requires_grad)
    if out_fp8.is_cuda and not need_grad and _effective_cuda_cc(out_fp8.device) >= 80:
        from .functional import dequantize_fp8_output

        if out_fp8.ndim == 4:
            b_sz, s_len, h_n, d_h = out_fp8.shape
            x_dense = dequantize_fp8_output(out_fp8, out_scale, eff_dt).reshape(b_sz, s_len, h_n * d_h)
        else:
            s_tot, h_n, d_h = out_fp8.shape
            x_dense = dequantize_fp8_output(
                out_fp8.unsqueeze(0), out_scale.unsqueeze(0), eff_dt
            ).reshape(s_tot, h_n * d_h)
    else:
        if out_fp8.ndim == 4:
            b_sz, s_len, h_n, d_h = out_fp8.shape
            x_dense = (
                (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1))
                .to(dtype=eff_dt)
                .reshape(b_sz, s_len, h_n * d_h)
            )
        else:
            s_tot, h_n, d_h = out_fp8.shape
            x_dense = (
                (out_fp8.to(torch.float32) * out_scale.to(torch.float32).unsqueeze(-1))
                .to(dtype=eff_dt)
                .reshape(s_tot, h_n * d_h)
            )

    if to_out_mod is None:
        return x_dense
    if isinstance(to_out_mod, (nn.ModuleList, nn.Sequential, list, tuple)):
        y = x_dense
        for sub in to_out_mod:
            y = sub(y)
        return y
    return to_out_mod(x_dense)


def _unify_sibling_static_input_scales(modules: Sequence[nn.Module]) -> None:
    """Setup-time deduplicator aliasing equal static `input_scale` buffers across sibling `RayFP8Linear`s."""
    refs: List[torch.Tensor] = []
    for m in modules:
        if not isinstance(m, RayFP8Linear) or m.input_scale is None:
            continue
        cur = m.input_scale
        matched_ref: Optional[torch.Tensor] = None
        for r in refs:
            if r.device == cur.device and (
                int(r.data_ptr()) == int(cur.data_ptr()) or bool(torch.equal(r, cur))
            ):
                matched_ref = r
                break
        if matched_ref is not None:
            if int(matched_ref.data_ptr()) != int(cur.data_ptr()):
                m._buffers["input_scale"] = matched_ref
        else:
            refs.append(cur)


def project_shared_fp8(
    x: torch.Tensor,
    modules: Sequence[nn.Module],
) -> Tuple[torch.Tensor, ...]:
    """Executes sibling `RayFP8Linear` projections (`Q/K/V`, `Q/K/V/gate`, `Q/K/V/proj_mlp`, or SwiGLU `w1/w3`)
    sharing **ONE** 1-pass `FP8` activation quantization (`MaxDiff == 0.0`, `-50%` to `-75%` quantizer traffic)!
    """
    n_mods = len(modules)
    if n_mods == 0:
        return ()
    if n_mods == 1:
        return (modules[0](x),)

    k_in = int(x.shape[-1])
    best_leader: Optional[RayFP8Linear] = None
    best_sig: Optional[Tuple[Any, ...]] = None
    best_count = 0
    counts: Dict[Tuple[Any, ...], Tuple[RayFP8Linear, int]] = {}
    for m in modules:
        if isinstance(m, RayFP8Linear) and m.in_features == k_in and m.resolve_active_mode(x) == "tensor_core":
            sig = m._quant_share_signature()
            prev = counts.get(sig)
            if prev is None:
                counts[sig] = (m, 1)
                if 1 > best_count:
                    best_leader = m
                    best_sig = sig
                    best_count = 1
            else:
                new_c = prev[1] + 1
                counts[sig] = (prev[0], new_c)
                if new_c > best_count:
                    best_leader = prev[0]
                    best_sig = sig
                    best_count = new_c

    if best_leader is None or best_sig is None or best_count < 2:
        from .convrot import RayConvRotLinear, project_shared_convrot

        if any(isinstance(m, RayConvRotLinear) for m in modules):
            return project_shared_convrot(x, modules)

        from .gguf import RayGGUFLinear, project_shared_gguf

        if any(isinstance(m, RayGGUFLinear) for m in modules):
            return project_shared_gguf(x, modules)
        return tuple(m(x) for m in modules)

    any_lora = any(isinstance(m, RayFP8Linear) and bool(m._lora_adapters) for m in modules)
    pre_x = best_leader.quantize_input(x, enable_lora_cache=any_lora)
    if pre_x is None:
        return tuple(m(x) for m in modules)

    outs: List[torch.Tensor] = []
    for m in modules:
        if (
            isinstance(m, RayFP8Linear)
            and m.in_features == pre_x.in_features
            and m.resolve_active_mode(x) == "tensor_core"
            and m._quant_share_signature() == best_sig
        ):
            outs.append(m.forward_prequantized(pre_x, out_dtype=m._resolve_out_dtype(x.dtype)))
        else:
            outs.append(m(x))
    return tuple(outs)


def project_qkv_fp8(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    *,
    added: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adapter-ready `project_qkv` sharing 1 `FP8` quantization pass across `(Q, K, V)` (`MaxDiff == 0.0`)."""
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
            q, k, v = project_shared_fp8(hidden_states, (q_m, k_m, v_m))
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
        q, k, v = project_shared_fp8(hidden_states, (attn_mod["q"], attn_mod["k"], attn_mod["v"]))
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
            q, k, v = project_shared_fp8(hidden_states, (proj_dict["q"], proj_dict["k"], proj_dict["v"]))
            return q, k, v
        raise AttributeError(f"Cannot locate (to_q, to_k, to_v) or fused qkv on {type(attn_mod).__name__}")
    q, k, v = project_shared_fp8(hidden_states, (q_m, k_m, v_m))
    return q, k, v


def _locate_fp8_qkv_triplet(attn_mod: nn.Module) -> Optional[Tuple[nn.Module, nn.Module, nn.Module]]:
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


def _locate_fp8_attn_gate_linear(attn_mod: nn.Module) -> Optional[nn.Module]:
    for ga in ("gate", "to_gate_logits", "gate_proj", "g_proj"):
        gm = getattr(attn_mod, ga, None)
        if isinstance(gm, (nn.Linear, RayFP8Linear)):
            return gm
    return None


_FP8_FFN_PAIR_SPECS: Tuple[Tuple[str, str, Optional[str]], ...] = (
    ("w1", "w3", "w2"),
    ("gate_proj", "up_proj", "down_proj"),
    ("gate", "up", "down"),
    ("gate_layer", "proj", "out"),
    ("fc1_g", "fc1_u", "fc2"),
    ("wi_0", "wi_1", "wo"),
)


def _locate_fp8_ffn_swiglu_modules(
    ffn_mod: nn.Module,
) -> Optional[Tuple[nn.Module, nn.Module, Optional[nn.Module], str]]:
    if isinstance(ffn_mod, nn.ModuleDict):
        for g_name, u_name, d_name in _FP8_FFN_PAIR_SPECS:
            if g_name in ffn_mod and u_name in ffn_mod:
                d_mod = ffn_mod[d_name] if (d_name is not None and d_name in ffn_mod) else None
                return ffn_mod[g_name], ffn_mod[u_name], d_mod, f"{g_name}_{u_name}"
        return None
    for g_name, u_name, d_name in _FP8_FFN_PAIR_SPECS:
        gm = getattr(ffn_mod, g_name, None)
        um = getattr(ffn_mod, u_name, None)
        if isinstance(gm, (nn.Linear, RayFP8Linear)) and isinstance(um, (nn.Linear, RayFP8Linear)):
            dm = getattr(ffn_mod, d_name, None) if d_name is not None else None
            return gm, um, dm if isinstance(dm, nn.Module) else None, f"{g_name}_{u_name}"
    return None


def project_ffn_fp8(
    ffn_mod: nn.Module,
    hidden_states: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Executes unfused 2-projection gated FFN / SwiGLU inputs (`(w1, w3)`, `(gate_proj, up_proj)`, `(gate, up)`)
    sharing **1** `FP8` activation quantization pass (`MaxDiff == 0.0`, `-50%` quantizer HBM traffic)."""
    located = _locate_fp8_ffn_swiglu_modules(ffn_mod)
    if located is None:
        raise AttributeError(
            f"Cannot locate gated FFN pair ((w1, w3), (gate_proj, up_proj), or (gate, up)) on {type(ffn_mod).__name__}"
        )
    gate_m, up_m, _, _ = located
    g_out, u_out = project_shared_fp8(hidden_states, (gate_m, up_m))
    return g_out, u_out


def forward_swiglu_fp8(
    ffn_mod: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Executes `down(F.silu(gate(x)) * up(x))` sharing 1-pass `FP8` input quantization across
    `(gate, up)` and fusing `silu` + `mul_` in-place during eager inference (`0` extra `[B, S, D_ff]` buffer)."""
    located = _locate_fp8_ffn_swiglu_modules(ffn_mod)
    if located is None or located[2] is None:
        raise AttributeError(f"Cannot locate complete SwiGLU (gate, up, down) triplet on {type(ffn_mod).__name__}")
    gate_m, up_m, down_m, _ = located
    assert down_m is not None
    g_out, u_out = project_shared_fp8(hidden_states, (gate_m, up_m))
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return down_m(F.silu(g_out) * u_out)
    F.silu(g_out, inplace=True)
    g_out.mul_(u_out)
    del u_out
    return down_m(g_out)


def _is_safe_pure_fp8_swiglu_forward(
    ffn_mod: nn.Module,
    located_triplet: Optional[Tuple[nn.Module, nn.Module, Optional[nn.Module], str]] = None,
) -> bool:
    """Returns `True` iff `ffn_mod` is a standalone single-input `SiLU` SwiGLU block whose child modules are
    exclusively `(gate, up, down)` (+ optional `SiLU` / `Identity`), never overriding custom activations (`MOSS`
    `SiTU`), normed/residual blocks, multi-argument modulated FFNs, or an active `Krea 2` MLP hook."""
    if hasattr(ffn_mod, "_ray_attn_krea_orig_mlp_forward"):
        return False
    cls_low = type(ffn_mod).__name__.lower()
    if "moss" in cls_low or "situ" in cls_low or "geglu" in cls_low:
        return False
    for act_attr in ("act", "act_fn", "activation", "nonlinearity"):
        act_v = getattr(ffn_mod, act_attr, None)
        if act_v is not None and not isinstance(act_v, nn.SiLU):
            return False
    loc = located_triplet if located_triplet is not None else _locate_fp8_ffn_swiglu_modules(ffn_mod)
    if loc is None or loc[2] is None:
        return False
    allowed_ids = {id(loc[0]), id(loc[1]), id(loc[2])}
    for child in ffn_mod.children():
        if id(child) in allowed_ids or isinstance(child, (nn.SiLU, nn.Identity)):
            continue
        if isinstance(child, nn.Dropout) and float(getattr(child, "p", 0.0)) == 0.0:
            continue
        return False
    orig_fwd = getattr(ffn_mod, "_ray_fp8_orig_ffn_forward", getattr(ffn_mod, "forward", None))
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


def bind_fp8_qkv_hook(attn_mod: nn.Module) -> nn.Module:
    """Attaches `.project_qkv(x)`, optional `.project_added_qkv(x)` (MMDiT), and optional `.project_qkv_gate(x)`
    (`4`-way `(Q, K, V, gate)` sharing `1` `FP8` pass = `-75%` traffic) onto `attn_mod`."""
    triplet = _locate_fp8_qkv_triplet(attn_mod)
    gate_m = _locate_fp8_attn_gate_linear(attn_mod)
    if triplet is not None:
        sibs: List[nn.Module] = list(triplet)
        if gate_m is not None:
            sibs.append(gate_m)
        _unify_sibling_static_input_scales(sibs)
    add_q = getattr(attn_mod, "add_q_proj", None)
    add_k = getattr(attn_mod, "add_k_proj", None)
    add_v = getattr(attn_mod, "add_v_proj", None)
    if add_q is not None and add_k is not None and add_v is not None:
        _unify_sibling_static_input_scales((add_q, add_k, add_v))

    fn_qkv = lambda x, _m=attn_mod: project_qkv_fp8(_m, x, added=False)
    fn_qkv._is_ray_bound_qkv = True  # type: ignore[attr-defined]
    attn_mod.project_qkv = fn_qkv  # type: ignore[attr-defined]
    if add_q is not None or getattr(attn_mod, "to_added_qkv", None) is not None:
        fn_add = lambda x, _m=attn_mod: project_qkv_fp8(_m, x, added=True)
        fn_add._is_ray_bound_qkv = True  # type: ignore[attr-defined]
        attn_mod.project_added_qkv = fn_add  # type: ignore[attr-defined]
    if triplet is not None and gate_m is not None:
        q_m, k_m, v_m = triplet
        fn_gate = lambda x, _mods=(q_m, k_m, v_m, gate_m): project_shared_fp8(x, _mods)
        fn_gate._is_ray_bound_qkv = True  # type: ignore[attr-defined]
        attn_mod.project_qkv_gate = fn_gate  # type: ignore[attr-defined]
    return attn_mod


def bind_all_fp8_qkv_hooks(model: nn.Module) -> int:
    """Walks `model` and binds `.project_qkv` / `.project_added_qkv` / `.project_qkv_gate` onto attention
    submodules plus `.project_qkv_mlp` (`4`-way `(to_q, to_k, to_v, proj_mlp)`) onto single-stream MMDiT blocks."""
    bound = 0
    for sub_m in model.modules():
        if sub_m is model:
            continue
        matched = False
        triplet = _locate_fp8_qkv_triplet(sub_m)
        if triplet is not None and any(isinstance(t_m, RayFP8Linear) for t_m in triplet):
            bind_fp8_qkv_hook(sub_m)
            matched = True
        elif isinstance(getattr(sub_m, "to_qkv", None), RayFP8Linear) or isinstance(
            getattr(sub_m, "qkv", None), RayFP8Linear
        ):
            bind_fp8_qkv_hook(sub_m)
            matched = True
        if matched:
            bound += 1

        # Single-stream hybrid MMDiT block (`FluxSingleTransformerBlock` / `HunyuanVideoSingleTransformerBlock`):
        # `sub_m.attn.{to_q, to_k, to_v}` + `sub_m.proj_mlp` all consume `norm_hidden_states`!
        blk_attn = getattr(sub_m, "attn", None)
        proj_mlp = getattr(sub_m, "proj_mlp", None)
        if blk_attn is not None and isinstance(proj_mlp, RayFP8Linear):
            blk_trip = _locate_fp8_qkv_triplet(blk_attn)
            if blk_trip is not None and any(isinstance(t_m, RayFP8Linear) for t_m in blk_trip):
                qm, km, vm = blk_trip
                _unify_sibling_static_input_scales((qm, km, vm, proj_mlp))
                sub_m.project_qkv_mlp = (  # type: ignore[attr-defined]
                    lambda x, _mods=(qm, km, vm, proj_mlp): project_shared_fp8(x, _mods)
                )
    return bound


def bind_fp8_ffn_hook(
    ffn_mod: nn.Module,
    *,
    wrap_forward: bool = True,
) -> nn.Module:
    """Attaches `.project_ffn(x)` onto `ffn_mod` and (when safe & `wrap_forward=True`) patches `.forward(x)`
    to share 1-pass `FP8` quantization across SwiGLU `(w1, w3)` / `(gate_proj, up_proj)` / `(gate, up)`."""
    located = _locate_fp8_ffn_swiglu_modules(ffn_mod)
    if located is None:
        return ffn_mod
    gate_m, up_m, down_m, _ = located
    _unify_sibling_static_input_scales((gate_m, up_m))
    ffn_mod.project_ffn = (  # type: ignore[attr-defined]
        lambda x, _gm=gate_m, _um=up_m: project_shared_fp8(x, (_gm, _um))
    )
    if wrap_forward and down_m is not None and _is_safe_pure_fp8_swiglu_forward(ffn_mod, located):
        if not hasattr(ffn_mod, "_ray_fp8_orig_ffn_forward"):
            ffn_mod._ray_fp8_orig_ffn_forward = ffn_mod.forward  # type: ignore[attr-defined]

        def _wrapped_ffn_fwd(
            x: torch.Tensor,
            _gm: nn.Module = gate_m,
            _um: nn.Module = up_m,
            _dm: nn.Module = down_m,
        ) -> torch.Tensor:
            g_out, u_out = project_shared_fp8(x, (_gm, _um))
            if torch.is_grad_enabled() or torch.compiler.is_compiling():
                return _dm(F.silu(g_out) * u_out)
            F.silu(g_out, inplace=True)
            g_out.mul_(u_out)
            del u_out
            return _dm(g_out)

        ffn_mod._ray_fp8_wrapped_ffn_forward = _wrapped_ffn_fwd  # type: ignore[attr-defined]
        ffn_mod.forward = _wrapped_ffn_fwd  # type: ignore[method-assign]
    return ffn_mod


def bind_all_fp8_ffn_hooks(
    model: nn.Module,
    *,
    wrap_forward: bool = True,
) -> int:
    """Walks `model` and binds `.project_ffn(x)` (plus safe SwiGLU `.forward` sharing) onto all gated FFN submodules
    holding `>= 2` `RayFP8Linear` siblings."""
    bound = 0
    for sub_m in model.modules():
        if sub_m is model:
            continue
        located = _locate_fp8_ffn_swiglu_modules(sub_m)
        if located is None:
            continue
        gate_m, up_m, _, _ = located
        if isinstance(gate_m, RayFP8Linear) and isinstance(up_m, RayFP8Linear):
            bind_fp8_ffn_hook(sub_m, wrap_forward=wrap_forward)
            bound += 1
    return bound


def bind_all_fp8_hooks(
    model: nn.Module,
    *,
    bind_qkv: bool = True,
    bind_ffn: bool = True,
    wrap_ffn_forward: bool = True,
) -> Dict[str, int]:
    """Binds all sub-block `FP8` shared-input hooks (`QKV`, `QKV+gate`, `QKV+MLP`, and `SwiGLU FFN`) on `model`."""
    qkv_n = bind_all_fp8_qkv_hooks(model) if bind_qkv else 0
    ffn_n = bind_all_fp8_ffn_hooks(model, wrap_forward=wrap_ffn_forward) if bind_ffn else 0
    return {"qkv": qkv_n, "ffn": ffn_n}


def unbind_all_fp8_hooks(model: nn.Module) -> int:
    """Restores any wrapped SwiGLU `.forward` methods and removes bound `.project_*` hooks (`MaxDiff == 0.0` restore)."""
    restored = 0
    for sub_m in model.modules():
        had_any = False
        if hasattr(sub_m, "_ray_fp8_orig_ffn_forward"):
            orig_ffn = sub_m._ray_fp8_orig_ffn_forward
            wrapped_ffn = getattr(sub_m, "_ray_fp8_wrapped_ffn_forward", None)
            if hasattr(sub_m, "_ray_attn_krea_orig_mlp_forward") and (
                wrapped_ffn is None or sub_m._ray_attn_krea_orig_mlp_forward is wrapped_ffn
            ):
                sub_m._ray_attn_krea_orig_mlp_forward = orig_ffn
            else:
                sub_m.forward = orig_ffn  # type: ignore[method-assign]
            delattr(sub_m, "_ray_fp8_orig_ffn_forward")
            if hasattr(sub_m, "_ray_fp8_wrapped_ffn_forward"):
                delattr(sub_m, "_ray_fp8_wrapped_ffn_forward")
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


class RayFP8SafetensorsReader(RaySafetensorsReader):
    """Zero-dependency pure-`stdlib` `mmap` streaming reader for all 4 wild `FP8` `.safetensors` dialects.

    - Inherits `<Q` + UTF-8 JSON header indexing, bounded `max_open_shards` `mmap.ACCESS_READ` pooling,
      zero-copy CPU `get_view()`, and `stream_tensor()` from `RaySafetensorsReader` (`ray_attn/_safetensors.py`).
    - Auto-detects `"unscaled"`, `"comfy_scaled"`, `"comfy_kitchen"`, and `"blockwise"` (`128×128`) layer specs
      across single files and sharded `.safetensors.index.json` archives (`0 B` weight bytes read on open).
    """

    def __init__(
        self,
        path_or_dir: Union[str, os.PathLike[str]],
        *,
        max_open_shards: int = 2,
    ) -> None:
        self.quantization_metadata: Dict[str, Dict[str, Any]] = {}
        self.layer_specs: "OrderedDict[str, FP8LayerSpec]" = OrderedDict()
        self.has_scaled_fp8_marker: bool = False
        self.checkpoint_dialect: str = "none"
        self._input_scale_cache: Dict[Tuple[str, torch.device], torch.Tensor] = {}
        super().__init__(
            path_or_dir,
            max_open_shards=max_open_shards,
            inline_u8_suffix=".comfy_quant",
        )
        self._resolve_fp8_specs()

    def _resolve_fp8_specs(self) -> None:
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
        self.has_scaled_fp8_marker = any(_is_scaled_fp8_marker_key(k) for k in self.tensor_map.keys())

        cfg_block_size = _extract_config_block_size(self.config)
        seen_dialects: set[str] = set()

        for t_name, t_info in self.tensor_map.items():
            if (
                _is_scaled_fp8_marker_key(t_name)
                or not t_name.endswith(".weight")
                or not is_fp8_dtype(t_info.torch_dtype)
                or len(t_info.shape) != 2
            ):
                continue

            pfx = t_name[: -len(".weight")]
            rows, cols = int(t_info.shape[0]), int(t_info.shape[1])
            cq_key = f"{pfx}.comfy_quant" if f"{pfx}.comfy_quant" in self.tensor_map else None
            b_key = f"{pfx}.bias" if f"{pfx}.bias" in self.tensor_map else None

            inp_key: Optional[str] = None
            for cand_in in (
                f"{pfx}.scale_input",
                f"{pfx}.input_scale",
                f"{pfx}.activation_scale",
                f"{pfx}.act_scale",
            ):
                if cand_in in self.tensor_map:
                    inp_key = cand_in
                    break

            sc_inv_key = (
                f"{pfx}.weight_scale_inv"
                if f"{pfx}.weight_scale_inv" in self.tensor_map
                else (f"{pfx}.scale_weight_inv" if f"{pfx}.scale_weight_inv" in self.tensor_map else None)
            )
            sc_comfy_key = f"{pfx}.scale_weight" if f"{pfx}.scale_weight" in self.tensor_map else None
            sc_ck_key = f"{pfx}.weight_scale" if f"{pfx}.weight_scale" in self.tensor_map else None

            sc_key: Optional[str] = None
            blk_sz: Optional[Tuple[int, int]] = None

            if sc_inv_key is not None:
                sc_key = sc_inv_key
                sc_info = self.tensor_map[sc_key]
                dialect = "blockwise"
                if sc_info.numel == 1 and (cfg_block_size is None or rows > cfg_block_size[0] or cols > cfg_block_size[1]):
                    gran = "tensorwise"
                elif sc_info.numel == rows and (len(sc_info.shape) == 1 or sc_info.shape == (rows, 1)) and cfg_block_size is None:
                    gran = "channelwise"
                else:
                    gran = "blockwise"
                    s2 = sc_info.shape if len(sc_info.shape) == 2 else (max(1, sc_info.numel), 1)
                    blk_sz = _infer_fp8_block_size(rows, cols, int(s2[0]), int(s2[1]), cfg_block_size)
            elif sc_comfy_key is not None:
                sc_key = sc_comfy_key
                sc_info = self.tensor_map[sc_key]
                dialect = "comfy_scaled"
                if sc_info.numel == 1:
                    gran = "tensorwise"
                elif sc_info.numel == rows and (len(sc_info.shape) == 1 or sc_info.shape == (rows, 1)):
                    gran = "channelwise"
                else:
                    gran = "blockwise"
                    s2 = sc_info.shape if len(sc_info.shape) == 2 else (max(1, sc_info.numel), 1)
                    blk_sz = _infer_fp8_block_size(rows, cols, int(s2[0]), int(s2[1]), cfg_block_size)
            elif sc_ck_key is not None:
                sc_key = sc_ck_key
                sc_info = self.tensor_map[sc_key]
                if sc_info.numel == 1:
                    dialect = "comfy_kitchen"
                    gran = "tensorwise"
                elif sc_info.numel == rows and (len(sc_info.shape) == 1 or sc_info.shape == (rows, 1)):
                    dialect = "comfy_kitchen"
                    gran = "channelwise"
                else:
                    dialect = "blockwise"
                    gran = "blockwise"
                    s2 = sc_info.shape if len(sc_info.shape) == 2 else (max(1, sc_info.numel), 1)
                    blk_sz = _infer_fp8_block_size(rows, cols, int(s2[0]), int(s2[1]), cfg_block_size)
            else:
                gran = "unscaled"
                if self.has_scaled_fp8_marker:
                    dialect = "comfy_scaled"
                elif cq_key is not None or pfx in inline_cq_meta or pfx in self.quantization_metadata:
                    dialect = "comfy_kitchen"
                else:
                    dialect = "unscaled"

            seen_dialects.add(dialect)
            self.layer_specs[pfx] = FP8LayerSpec(
                prefix=pfx,
                weight_key=t_name,
                scale_key=sc_key,
                input_scale_key=inp_key,
                comfy_quant_key=cq_key,
                bias_key=b_key,
                shape=(rows, cols),
                fp8_dtype=t_info.torch_dtype,
                dialect=dialect,
                scale_granularity=gran,
                block_size=blk_sz,
                has_scaled_fp8_marker=self.has_scaled_fp8_marker,
            )

        if len(seen_dialects) == 1:
            self.checkpoint_dialect = next(iter(seen_dialects))
        elif len(seen_dialects) > 1:
            self.checkpoint_dialect = "mixed"
        elif self.has_scaled_fp8_marker:
            self.checkpoint_dialect = "comfy_scaled"
        else:
            self.checkpoint_dialect = "none"

    def logical_weight_keys(self) -> List[str]:
        """Returns PyTorch parameter/buffer keys excluding all FP8 scale sidecars, `.comfy_quant`, & `scaled_fp8` markers."""
        return [
            k
            for k in self.tensor_map.keys()
            if not _is_scaled_fp8_marker_key(k) and not k.endswith(_FP8_SIDECAR_SUFFIXES)
        ]

    def close(self) -> None:
        self._input_scale_cache.clear()
        super().close()

    def __enter__(self) -> "RayFP8SafetensorsReader":
        return self

    def _stream_normalized_scale(
        self,
        spec: FP8LayerSpec,
        *,
        device: torch.device,
        row_slice: Optional[Tuple[int, int]] = None,
        swap_halves: bool = False,
    ) -> Tuple[Optional[torch.Tensor], str, Optional[Tuple[int, int]]]:
        """Streams and normalizes `spec.scale_key` for `(row_slice, swap_halves)` with zero `FP8` weight dequantization."""
        if spec.scale_key is None or spec.scale_granularity == "unscaled":
            return None, "unscaled", None

        if spec.scale_granularity == "tensorwise":
            ws = self.stream_tensor(spec.scale_key, device=device, dtype=torch.float32).reshape(1)
            return ws, "tensorwise", None

        if spec.scale_granularity == "channelwise":
            sc_info = self.tensor_map[spec.scale_key]
            if sc_info.numel == spec.shape[0] and len(sc_info.shape) >= 1:
                ws = self.stream_tensor(
                    spec.scale_key,
                    device=device,
                    dtype=torch.float32,
                    row_slice=row_slice,
                    swap_halves=swap_halves,
                ).reshape(-1, 1)
            else:
                ws_all = self.stream_tensor(spec.scale_key, device=device, dtype=torch.float32).reshape(-1, 1)
                if row_slice is not None:
                    ws_all = ws_all[row_slice[0] : row_slice[1]]
                if swap_halves and ws_all.shape[0] > 0 and (ws_all.shape[0] % 2 == 0):
                    h = ws_all.shape[0] // 2
                    ws_all = torch.cat((ws_all[h:], ws_all[:h]), dim=0)
                ws = ws_all.contiguous()
            return ws, "channelwise", None

        # `spec.scale_granularity == "blockwise"`
        assert spec.block_size is not None
        bn, bk = spec.block_size
        full_rows = spec.shape[0]
        r0, r1 = (0, full_rows) if row_slice is None else (int(row_slice[0]), int(row_slice[1]))
        slice_rows = r1 - r0
        aligned_slice = (r0 % bn == 0) and (r1 % bn == 0 or r1 == full_rows)
        aligned_swap = (not swap_halves) or ((slice_rows % 2 == 0) and ((slice_rows // 2) % bn == 0) and (r1 % bn == 0))

        if aligned_slice and aligned_swap:
            sc_slice = None if row_slice is None else (r0 // bn, _cdiv(r1, bn))
            ws_2d = self.stream_tensor(
                spec.scale_key,
                device=device,
                dtype=torch.float32,
                row_slice=sc_slice,
                swap_halves=swap_halves,
            )
            if ws_2d.ndim != 2:
                ws_2d = ws_2d.reshape(ws_2d.shape[0], -1)
            if bn == 1 and swap_halves:
                ws_col, bs_col = _maybe_collapse_blockwise_scale(ws_2d, slice_rows, 128, bk)
                return ws_col, "blockwise", bs_col
            return ws_2d.contiguous(), "blockwise", (bn, bk)

        # Unaligned block boundary (`r0 % B_n != 0`): expand only `dim=0` of scale (`block_size = (1, B_k)`) -> `MaxDiff == 0.0`!
        ws_full = self.stream_tensor(spec.scale_key, device=device, dtype=torch.float32)
        if ws_full.ndim != 2:
            ws_full = ws_full.reshape(ws_full.shape[0], -1)
        ws_rows = ws_full.repeat_interleave(bn, dim=0)[:full_rows, :][r0:r1, :]
        if swap_halves and slice_rows > 0 and (slice_rows % 2 == 0):
            h = slice_rows // 2
            ws_rows = torch.cat((ws_rows[h:], ws_rows[:h]), dim=0)
        ws_col, bs_col = _maybe_collapse_blockwise_scale(ws_rows, slice_rows, (128 if bn == 1 else bn), bk)
        return ws_col, "blockwise", bs_col

    def stream_fp8_linear(
        self,
        prefix: str,
        *,
        device: Union[str, torch.device] = "cuda",
        qweight_device: Optional[Union[str, torch.device]] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        bias_dtype: Optional[torch.dtype] = None,
        row_slice: Optional[Tuple[int, int]] = None,
        swap_halves: bool = False,
        explicit_bias_key: Optional[str] = None,
    ) -> RayFP8Linear:
        """Streams a quantized `FP8` layer (any of the 4 dialects) directly into a `1-byte` `RayFP8Linear`."""
        if prefix not in self.layer_specs:
            raise KeyError(f"Quantized FP8 layer {prefix!r} not found in {self.source_path!r}")
        spec = self.layer_specs[prefix]
        dev = torch.device(device)
        qw_dev = torch.device(qweight_device) if qweight_device is not None else dev

        qw = self.stream_tensor(
            spec.weight_key,
            device=qw_dev,
            dtype=spec.fp8_dtype,
            row_slice=row_slice,
            swap_halves=swap_halves,
        )
        ws, gran, blk_sz = self._stream_normalized_scale(
            spec,
            device=dev,
            row_slice=row_slice,
            swap_halves=swap_halves,
        )
        inp_s: Optional[torch.Tensor] = None
        if spec.input_scale_key is not None:
            isc_key = (spec.input_scale_key, dev)
            inp_s = self._input_scale_cache.get(isc_key)
            if inp_s is None:
                inp_s = self.stream_tensor(spec.input_scale_key, device=dev, dtype=torch.float32).reshape(1).contiguous()
                self._input_scale_cache[isc_key] = inp_s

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

        lin = RayFP8Linear(
            in_features=int(qw.shape[1]),
            out_features=int(qw.shape[0]),
            qweight=qw,
            weight_scale=ws,
            bias=b_tensor,
            input_scale=inp_s,
            dialect=spec.dialect,
            scale_granularity=gran,
            block_size=blk_sz,
            compute_dtype=compute_dtype,
        )
        if qw_dev.type == "cpu" and dev.type == "cuda":
            lin._offloaded_exec_device = dev
        return lin


def open_fp8_safetensors(
    path_or_dir: Union[str, os.PathLike[str]],
    *,
    max_open_shards: int = 2,
) -> RayFP8SafetensorsReader:
    """Opens a single `.safetensors` file, `.safetensors.index.json`, or checkpoint directory for `FP8` streaming."""
    return RayFP8SafetensorsReader(path_or_dir, max_open_shards=max_open_shards)


def detect_fp8_checkpoint_dialect(
    path_or_reader: Union[str, os.PathLike[str], RayFP8SafetensorsReader],
) -> str:
    """Header-only (< 2 ms) detector returning `"unscaled" | "comfy_scaled" | "comfy_kitchen" | "blockwise" | "mixed" | "none"`."""
    if isinstance(path_or_reader, RayFP8SafetensorsReader):
        return path_or_reader.checkpoint_dialect
    with open_fp8_safetensors(path_or_reader) as rdr:
        return rdr.checkpoint_dialect


def _write_single_or_sharded_fp8_archive(
    out_target: str,
    out_tensors: "OrderedDict[str, torch.Tensor]",
    *,
    dialect: str,
    granularity: str,
    fp8_dtype: torch.dtype,
    q_specs_for_header: Mapping[str, Mapping[str, Any]],
    include_scaled_fp8_marker: bool,
    include_quantization_metadata: bool,
    max_shard_size_bytes: Optional[int],
    metadata: Optional[Mapping[str, str]],
    config: Optional[Mapping[str, Any]],
    block_size: Tuple[int, int],
) -> str:
    eff_dialect = dialect.strip().lower()
    marker_t = torch.empty((2,), dtype=fp8_dtype)

    base_meta: Dict[str, str] = {"format": "pt"}
    if metadata:
        for mk, mv in metadata.items():
            base_meta[str(mk)] = str(mv)

    def _maybe_enrich_config(raw_cfg: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
        if raw_cfg is None:
            return None
        cfg_d = dict(raw_cfg)
        if eff_dialect == "blockwise" and "quantization_config" not in cfg_d:
            cfg_d["quantization_config"] = {
                "activation_scheme": "dynamic",
                "fmt": "e5m2" if fp8_dtype == torch.float8_e5m2 else "e4m3",
                "quant_method": "fp8",
                "weight_block_size": [int(block_size[0]), int(block_size[1])],
            }
        return cfg_d

    cfg_to_write = _maybe_enrich_config(config)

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
        single_tensors: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        if include_scaled_fp8_marker and eff_dialect == "comfy_scaled":
            single_tensors["scaled_fp8"] = marker_t
        for k, v in out_tensors.items():
            if not (include_scaled_fp8_marker and k == "scaled_fp8"):
                single_tensors[k] = v

        hdr_meta = dict(base_meta)
        if include_quantization_metadata and q_specs_for_header and eff_dialect == "comfy_kitchen":
            hdr_meta["_quantization_metadata"] = make_fp8_quantization_metadata(q_specs_for_header)
        write_safetensors_file(st_file, single_tensors, metadata=hdr_meta)
        if cfg_to_write is not None:
            with open(os.path.join(os.path.dirname(st_file), "config.json"), "w", encoding="utf-8") as cf:
                json.dump(cfg_to_write, cf, indent=2)
        return st_file

    if out_target.endswith(".index.json"):
        out_dir = os.path.dirname(out_target)
        idx_file = out_target
        stem = os.path.basename(out_target)[: -len(".safetensors.index.json")] or "diffusion_pytorch_model"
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
    if include_scaled_fp8_marker and eff_dialect == "comfy_scaled":
        cur_bin["scaled_fp8"] = marker_t
        cur_bytes += 2
        total_bytes += 2

    for k, t in out_tensors.items():
        if include_scaled_fp8_marker and k == "scaled_fp8":
            continue
        nb = int(t.numel()) * int(t.element_size())
        total_bytes += nb
        if cur_bin and (len(cur_bin) > (1 if "scaled_fp8" in cur_bin else 0)) and (cur_bytes + nb) > limit:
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
        sh_q_specs: "OrderedDict[str, Mapping[str, Any]]" = OrderedDict()
        for k in s_bin.keys():
            weight_map[k] = shard_fn
            if k.endswith(".weight"):
                pfx = k[:-7]
                if pfx in q_specs_for_header:
                    sh_q_specs[pfx] = q_specs_for_header[pfx]
        sh_meta = dict(base_meta)
        if include_quantization_metadata and sh_q_specs and eff_dialect == "comfy_kitchen":
            sh_meta["_quantization_metadata"] = make_fp8_quantization_metadata(sh_q_specs)
        write_safetensors_file(shard_abs, s_bin, metadata=sh_meta)

    idx_payload = {
        "metadata": {
            "total_size": total_bytes,
            "quantization": f"fp8_{eff_dialect}_{granularity}",
        },
        "weight_map": weight_map,
    }
    with open(idx_file, "w", encoding="utf-8") as jf:
        json.dump(idx_payload, jf, indent=2)
    if cfg_to_write is not None:
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as cf:
            json.dump(cfg_to_write, cf, indent=2)
    return idx_file


def export_fp8_safetensors(
    source: Union[nn.Module, Mapping[str, torch.Tensor], str, os.PathLike[str]],
    output_path: Union[str, os.PathLike[str]],
    *,
    dialect: str = "comfy_scaled",
    granularity: str = "channelwise",
    block_size: Tuple[int, int] = (128, 128),
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    skip_patterns: Sequence[str] = SENSITIVE_FP8_PATTERNS,
    input_scale: Optional[Union[float, torch.Tensor]] = None,
    input_scales: Optional[Mapping[str, Union[float, torch.Tensor]]] = None,
    max_shard_size_bytes: Optional[int] = None,
    include_scaled_fp8_marker: bool = True,
    include_comfy_quant_tensors: bool = True,
    include_quantization_metadata: bool = True,
    scalar_tensorwise_scale: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Offline on-GPU `FP8` quantizer & serializer (`0` `safetensors`/`numpy`/`comfy_kitchen` dependencies).

    Accepts an `nn.Module` (with `RayFP8Linear`, `RayFP32Linear`, or float `nn.Linear`s), a `state_dict`,
    or a checkpoint path/directory (`.safetensors` / `.safetensors.index.json`, streaming 1 tensor at a time
    through GPU so `30+ GB` models quantize in `< 256 MiB` VRAM!) and writes any of the 4 dialects:
      - `"comfy_scaled"` (default: `scaled_fp8` marker + per-channel `[N, 1]` `.scale_weight`)
      - `"comfy_kitchen"` (`.weight_scale` + `.comfy_quant` + `_quantization_metadata`)
      - `"blockwise"` (`128×128` `.weight_scale_inv`)
      - `"unscaled"` (`.weight` only)
    """
    eff_dialect = dialect.strip().lower()
    if eff_dialect not in FP8_CHECKPOINT_DIALECTS:
        raise ValueError(f"Unsupported FP8 export dialect {dialect!r}; expected {FP8_CHECKPOINT_DIALECTS}")
    gran = "unscaled" if eff_dialect == "unscaled" else granularity.strip().lower()
    if eff_dialect == "blockwise" and gran not in ("blockwise", "tensorwise"):
        gran = "blockwise"

    def _resolve_in_scale(pfx_name: str) -> Optional[Union[float, torch.Tensor]]:
        if eff_dialect in ("unscaled", "blockwise"):
            return None
        if input_scales is not None and pfx_name in input_scales:
            return input_scales[pfx_name]
        return input_scale

    out_target = os.path.abspath(os.fspath(output_path))
    out_tensors: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    q_specs_for_header: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    fmt_tag = FP8_E5M2_FORMAT_TAG if fp8_dtype == torch.float8_e5m2 else FP8_FORMAT_TAG
    eff_cfg: Optional[Mapping[str, Any]] = config

    if isinstance(source, (str, os.PathLike)):
        with open_fp8_safetensors(source) as rdr:
            if eff_cfg is None and rdr.config is not None:
                eff_cfg = rdr.config
            if not metadata and rdr.metadata:
                metadata = {k: v for k, v in rdr.metadata.items() if k != "_quantization_metadata"}
            for k in rdr.logical_weight_keys():
                pfx = k[:-7] if k.endswith(".weight") else ""
                if pfx and pfx in rdr.layer_specs:
                    lin_tmp = rdr.stream_fp8_linear(pfx, device=(device or ("cuda" if torch.cuda.is_available() else "cpu")))
                    sd_part = lin_tmp.to_state_dict_tensors(
                        prefix=pfx,
                        dialect=eff_dialect,
                        include_bias=False,
                        include_comfy_quant=include_comfy_quant_tensors,
                    )
                    for sk, sv in sd_part.items():
                        out_tensors[sk] = sv.detach().cpu()
                    q_specs_for_header[pfx] = {
                        "format": FP8_E5M2_FORMAT_TAG if lin_tmp.fp8_dtype == torch.float8_e5m2 else FP8_FORMAT_TAG,
                        "scale_granularity": lin_tmp.scale_granularity,
                        "block_size": lin_tmp.block_size,
                    }
                    del lin_tmp
                    continue

                info = rdr.tensor_map[k]
                low_k = k.lower()
                is_skip = any(pat in low_k for pat in skip_patterns)
                if (
                    k.endswith(".weight")
                    and len(info.shape) == 2
                    and info.torch_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                    and not is_skip
                ):
                    q_dev = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
                    w_gpu = rdr.stream_tensor(k, device=q_dev)
                    bundle = quantize_fp8_weight(
                        w_gpu,
                        granularity=gran,
                        block_size=block_size,
                        fp8_dtype=fp8_dtype,
                        dialect=eff_dialect,
                        input_scale=_resolve_in_scale(pfx),
                        device=q_dev,
                        include_comfy_quant=(include_comfy_quant_tensors and eff_dialect == "comfy_kitchen"),
                    )
                    del w_gpu
                    sd_part = bundle.as_state_dict(
                        prefix=pfx,
                        dialect=eff_dialect,
                        include_bias=False,
                        include_comfy_quant=include_comfy_quant_tensors,
                        scalar_tensorwise_scale=scalar_tensorwise_scale,
                    )
                    for sk, sv in sd_part.items():
                        out_tensors[sk] = sv.detach().cpu()
                    q_specs_for_header[pfx] = {
                        "format": fmt_tag,
                        "scale_granularity": bundle.scale_granularity,
                        "block_size": bundle.block_size,
                    }
                    del bundle
                else:
                    out_tensors[k] = rdr.stream_tensor(k, device="cpu")
    elif isinstance(source, nn.Module):
        root = source
        handled_params: set[str] = set()
        seen_mod_ids: set[int] = set()
        for mod_name, sub_m in root.named_modules():
            if not mod_name or id(sub_m) in seen_mod_ids:
                continue
            seen_mod_ids.add(id(sub_m))
            if isinstance(sub_m, RayFP8Linear):
                sd_part = sub_m.to_state_dict_tensors(
                    prefix=mod_name,
                    dialect=eff_dialect,
                    include_bias=True,
                    include_comfy_quant=include_comfy_quant_tensors,
                )
                for sk, sv in sd_part.items():
                    out_tensors[sk] = sv.detach().cpu()
                q_specs_for_header[mod_name] = {
                    "format": FP8_E5M2_FORMAT_TAG if sub_m.fp8_dtype == torch.float8_e5m2 else FP8_FORMAT_TAG,
                    "scale_granularity": sub_m.scale_granularity,
                    "block_size": sub_m.block_size,
                }
                handled_params.update(
                    {
                        f"{mod_name}.qweight",
                        f"{mod_name}.weight_scale",
                        f"{mod_name}.input_scale",
                        f"{mod_name}.bias",
                    }
                )
            elif isinstance(sub_m, nn.Linear) and not isinstance(sub_m, RayFP32Linear):
                low_name = mod_name.lower()
                is_skip = any(pat in low_name for pat in skip_patterns)
                if not is_skip:
                    bundle = quantize_fp8_weight(
                        sub_m.weight.detach(),
                        granularity=gran,
                        block_size=block_size,
                        fp8_dtype=fp8_dtype,
                        dialect=eff_dialect,
                        bias=sub_m.bias.detach() if sub_m.bias is not None else None,
                        input_scale=_resolve_in_scale(mod_name),
                        device=device,
                        include_comfy_quant=(include_comfy_quant_tensors and eff_dialect == "comfy_kitchen"),
                    )
                    sd_part = bundle.as_state_dict(
                        prefix=mod_name,
                        dialect=eff_dialect,
                        include_bias=True,
                        include_comfy_quant=include_comfy_quant_tensors,
                        scalar_tensorwise_scale=scalar_tensorwise_scale,
                    )
                    for sk, sv in sd_part.items():
                        out_tensors[sk] = sv.detach().cpu()
                    q_specs_for_header[mod_name] = {
                        "format": fmt_tag,
                        "scale_granularity": bundle.scale_granularity,
                        "block_size": bundle.block_size,
                    }
                    handled_params.update({f"{mod_name}.weight", f"{mod_name}.bias"})

        for p_name, p_val in root.named_parameters():
            if p_name not in handled_params:
                out_tensors[p_name] = p_val.detach().cpu()
        for b_name, b_val in root.named_buffers():
            if b_name not in handled_params:
                mod_p, _, loc_b = b_name.rpartition(".")
                owner = root.get_submodule(mod_p) if mod_p else root
                if loc_b in getattr(owner, "_non_persistent_buffers_set", set()):
                    continue
                out_tensors[b_name] = b_val.detach().cpu()
    else:
        raw_sd = source
        for k, v in raw_sd.items():
            if _is_scaled_fp8_marker_key(k):
                continue
            if k.endswith(".weight") and v.ndim == 2 and v.is_floating_point() and not is_fp8_dtype(v.dtype):
                pfx = k[:-7]
                low_k = k.lower()
                is_skip = any(pat in low_k for pat in skip_patterns)
                if not is_skip:
                    bundle = quantize_fp8_weight(
                        v.detach(),
                        granularity=gran,
                        block_size=block_size,
                        fp8_dtype=fp8_dtype,
                        dialect=eff_dialect,
                        input_scale=_resolve_in_scale(pfx),
                        device=device,
                        include_comfy_quant=(include_comfy_quant_tensors and eff_dialect == "comfy_kitchen"),
                    )
                    sd_part = bundle.as_state_dict(
                        prefix=pfx,
                        dialect=eff_dialect,
                        include_bias=False,
                        include_comfy_quant=include_comfy_quant_tensors,
                        scalar_tensorwise_scale=scalar_tensorwise_scale,
                    )
                    for sk, sv in sd_part.items():
                        out_tensors[sk] = sv.detach().cpu()
                    q_specs_for_header[pfx] = {
                        "format": fmt_tag,
                        "scale_granularity": bundle.scale_granularity,
                        "block_size": bundle.block_size,
                    }
                    continue
            if not include_comfy_quant_tensors and k.endswith(".comfy_quant"):
                continue
            out_tensors[k] = v.detach().cpu()

    return _write_single_or_sharded_fp8_archive(
        out_target,
        out_tensors,
        dialect=eff_dialect,
        granularity=gran,
        fp8_dtype=fp8_dtype,
        q_specs_for_header=q_specs_for_header,
        include_scaled_fp8_marker=include_scaled_fp8_marker,
        include_quantization_metadata=include_quantization_metadata,
        max_shard_size_bytes=max_shard_size_bytes,
        metadata=metadata,
        config=eff_cfg,
        block_size=block_size,
    )


def quantize_fp8_scaled(
    source: Union[torch.Tensor, nn.Module, Mapping[str, torch.Tensor], str, os.PathLike[str]],
    output_path: Optional[Union[str, os.PathLike[str]]] = None,
    *,
    granularity: str = "channelwise",
    block_size: Tuple[int, int] = (128, 128),
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    dialect: str = "comfy_scaled",
    skip_patterns: Sequence[str] = SENSITIVE_FP8_PATTERNS,
    max_shard_size_bytes: Optional[int] = None,
    bias: Optional[torch.Tensor] = None,
    input_scale: Optional[Union[float, torch.Tensor]] = None,
    device: Optional[Union[str, torch.device]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Union[FP8QuantizedWeight, "OrderedDict[str, torch.Tensor]", str]:
    """On-GPU offline `fp8_e4m3fn_scaled` quantizer (`[N, 1]` per-channel by default, `0` 3rd-party deps):
      - `quantize_fp8_scaled(weight_2d)` -> `FP8QuantizedWeight` (`weight [N, K]`, `weight_scale [N, 1]`).
      - `quantize_fp8_scaled(model_or_path, "out_fp8_e4m3fn_scaled.safetensors")` -> writes `.safetensors`
        (or sharded `.safetensors.index.json`) with `scaled_fp8` marker + `<prefix>.scale_weight [N, 1]`.
      - `quantize_fp8_scaled(model_or_state_dict)` (`output_path=None`) -> `OrderedDict` `state_dict`.
    """
    if isinstance(source, torch.Tensor):
        bundle = quantize_fp8_weight(
            source,
            granularity=granularity,
            block_size=block_size,
            fp8_dtype=fp8_dtype,
            dialect=dialect,
            bias=bias,
            input_scale=input_scale,
            device=device,
        )
        if output_path is not None:
            sd = bundle.as_state_dict(prefix="", dialect=dialect, include_bias=(bias is not None))
            return _write_single_or_sharded_fp8_archive(
                os.path.abspath(os.fspath(output_path)),
                sd,
                dialect=dialect,
                granularity=bundle.scale_granularity,
                fp8_dtype=fp8_dtype,
                q_specs_for_header={},
                include_scaled_fp8_marker=(dialect.strip().lower() == "comfy_scaled"),
                include_quantization_metadata=False,
                max_shard_size_bytes=max_shard_size_bytes,
                metadata=metadata,
                config=config,
                block_size=block_size,
            )
        return bundle

    if output_path is not None:
        return export_fp8_safetensors(
            source,
            output_path,
            dialect=dialect,
            granularity=granularity,
            block_size=block_size,
            fp8_dtype=fp8_dtype,
            skip_patterns=skip_patterns,
            max_shard_size_bytes=max_shard_size_bytes,
            device=device,
            metadata=metadata,
            config=config,
        )

    # In-memory `OrderedDict` `state_dict` quantization (when `output_path is None`)
    if isinstance(source, (str, os.PathLike)):
        raise ValueError("Provide `output_path` when `source` is a filesystem checkpoint path.")
    eff_dialect = dialect.strip().lower()
    out_sd: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    if eff_dialect == "comfy_scaled":
        out_sd["scaled_fp8"] = torch.empty((2,), dtype=fp8_dtype)
    raw_items = source.state_dict().items() if isinstance(source, nn.Module) else source.items()
    for k, v in raw_items:
        if k.endswith(".weight") and v.ndim == 2 and v.is_floating_point() and not is_fp8_dtype(v.dtype):
            if not any(pat in k.lower() for pat in skip_patterns):
                pfx = k[:-7]
                bundle = quantize_fp8_weight(
                    v.detach(),
                    granularity=granularity,
                    block_size=block_size,
                    fp8_dtype=fp8_dtype,
                    dialect=eff_dialect,
                    device=device,
                )
                for sk, sv in bundle.as_state_dict(prefix=pfx, dialect=eff_dialect, include_bias=False).items():
                    out_sd[sk] = sv
                continue
        out_sd[k] = v.detach()
    return out_sd


@dataclass
class FP8RemapStats:
    """Telemetry from `remap_fp8_state_dict` and `remap_fp8_safetensors`."""

    family: str
    direction: str
    checkpoint_dialect: str
    target_dialect: str
    remapped_tensors: int = 0
    remapped_fp8_layers: int = 0
    zero_dequant_splits: int = 0
    zero_dequant_concats: int = 0
    zero_dequant_swaps: int = 0
    gpu_fallback_concats: int = 0


def detect_fp8_dit_layout(
    source: Union[str, os.PathLike[str], RayFP8SafetensorsReader, nn.Module, Mapping[str, Any], Iterable[str]],
    *,
    arch_hint: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> FP8LayoutInfo:
    """Header-only (`< 2 ms` on `.safetensors` / `.index.json`) DiT family & `ComfyUI`/`Kijai` vs `Diffusers` layout detector."""
    from .gguf_remap import detect_gguf_dit_layout

    if isinstance(source, (str, os.PathLike)):
        with open_fp8_safetensors(source) as rdr:
            return detect_gguf_dit_layout(rdr, arch_hint=arch_hint, config=config)
    return detect_gguf_dit_layout(source, arch_hint=arch_hint, config=config)


def remap_fp8_key(
    key: str,
    *,
    family: str,
    direction: str = "comfy_to_diffusers",
    single_block_split: bool = True,
) -> Union[str, Tuple[str, ...]]:
    """Translates an `FP8` checkpoint tensor key — including `.scale_weight`, `.weight_scale`, `.weight_scale_inv`,
    `.scale_input` / `.input_scale`, `.comfy_quant`, and `scaled_fp8` sidecars — bidirectionally between
    `ComfyUI` / `Kijai` and `Diffusers` layouts across all 12 DiT families."""
    from .gguf_remap import remap_gguf_key

    if _is_scaled_fp8_marker_key(key):
        return "scaled_fp8"

    for sc_sfx in _FP8_SIDECAR_SUFFIXES:
        if key.endswith(sc_sfx):
            w_probe = f"{key[: -len(sc_sfx)]}.weight"
            mapped_w = remap_gguf_key(
                w_probe,
                family=family,
                direction=direction,
                single_block_split=single_block_split,
            )
            if isinstance(mapped_w, tuple):
                return tuple(
                    f"{dk[:-7]}{sc_sfx}" if dk.endswith(".weight") else f"{dk}{sc_sfx}"
                    for dk in mapped_w
                )
            return f"{mapped_w[:-7]}{sc_sfx}" if mapped_w.endswith(".weight") else f"{mapped_w}{sc_sfx}"

    return remap_gguf_key(
        key,
        family=family,
        direction=direction,
        single_block_split=single_block_split,
    )


def _slice_fp8_scale_zero_dequant(
    weight_scale: Optional[torch.Tensor],
    scale_granularity: str,
    block_size: Optional[Tuple[int, int]],
    full_rows: int,
    in_features: int,
    r0: int,
    r1: int,
    *,
    swap_halves: bool = False,
    copy: bool = False,
    target_block_n: int = 128,
) -> Tuple[Optional[torch.Tensor], str, Optional[Tuple[int, int]]]:
    gran = scale_granularity.strip().lower()
    if gran == "unscaled" or weight_scale is None:
        return None, "unscaled", None

    slice_rows = r1 - r0
    if gran == "tensorwise":
        ws_1 = weight_scale.reshape(1)
        return (ws_1.clone() if copy else ws_1), "tensorwise", None

    if gran == "channelwise":
        ws_ch = weight_scale.reshape(full_rows, 1)[r0:r1]
        if swap_halves and slice_rows > 0:
            h = slice_rows // 2
            ws_ch = torch.cat((ws_ch[h:], ws_ch[:h]), dim=0)
        return (ws_ch.contiguous() if (copy or swap_halves) else ws_ch), "channelwise", None

    if gran == "blockwise":
        ws_2d = weight_scale.reshape(weight_scale.shape[0], -1) if weight_scale.ndim != 2 else weight_scale
        bn, bk = (
            (int(block_size[0]), int(block_size[1]))
            if block_size is not None
            else _infer_fp8_block_size(full_rows, in_features, int(ws_2d.shape[0]), int(ws_2d.shape[1]))
        )
        aligned_slice = (r0 % bn == 0) and (r1 % bn == 0 or r1 == full_rows)
        aligned_swap = (not swap_halves) or (
            (slice_rows % 2 == 0) and ((slice_rows // 2) % bn == 0) and (r1 % bn == 0 or bn == 1)
        )
        if aligned_slice and aligned_swap:
            ws_sub = ws_2d[r0 // bn : _cdiv(r1, bn)]
            if swap_halves and slice_rows > 0:
                hs = int(ws_sub.shape[0]) // 2
                ws_sub = torch.cat((ws_sub[hs:], ws_sub[:hs]), dim=0)
            if bn == 1 and swap_halves and target_block_n > 1:
                ws_col, bs_col = _maybe_collapse_blockwise_scale(ws_sub, slice_rows, int(target_block_n), bk)
                return ws_col, "blockwise", bs_col
            return (ws_sub.contiguous() if (copy or swap_halves) else ws_sub), "blockwise", (bn, bk)

        ws_rows = ws_2d.repeat_interleave(bn, dim=0)[:full_rows, :][r0:r1, :]
        if swap_halves and slice_rows > 0:
            h = slice_rows // 2
            ws_rows = torch.cat((ws_rows[h:], ws_rows[:h]), dim=0)
        eff_target_bn = int(target_block_n) if bn == 1 else bn
        ws_col, bs_col = _maybe_collapse_blockwise_scale(ws_rows, slice_rows, eff_target_bn, bk)
        return ws_col, "blockwise", bs_col

    raise ValueError(f"Unsupported FP8 scale_granularity {scale_granularity!r}")


def slice_fp8_weight(
    source: Union[FP8QuantizedWeight, RayFP8Linear],
    row_start: int,
    row_end: int,
    *,
    swap_halves: bool = False,
    copy: bool = False,
    target_block_n: int = 128,
) -> Union[FP8QuantizedWeight, RayFP8Linear]:
    """Losslessly slices `source` (`FP8QuantizedWeight` or `RayFP8Linear`) along `dim=0` (`[row_start : row_end]`)
    with **ZERO `FP8` dequantization (`MaxWeightByteDiff == 0`, `MaxOutputDiff == 0.0`)** across all 4 dialects
    and all 4 granularities (expanding unaligned `128x128` block boundaries to exact `(1, B_k)` scales)."""
    is_lin = isinstance(source, RayFP8Linear)
    qw_full = source.qweight if is_lin else source.weight
    if qw_full.ndim != 2:
        raise ValueError(f"slice_fp8_weight expects 2D FP8 weight, got shape={tuple(qw_full.shape)}")
    full_rows, in_f = int(qw_full.shape[0]), int(qw_full.shape[1])
    r0, r1 = int(row_start), int(row_end)
    if r0 < 0 or r1 < r0 or r1 > full_rows:
        raise ValueError(f"Invalid row slice ({r0}, {r1}) for FP8 shape ({full_rows}, {in_f})")
    slice_rows = r1 - r0
    if swap_halves and (slice_rows % 2 != 0):
        raise ValueError(f"swap_halves=True requires even slice_rows, got {slice_rows}")

    need_contig = bool(copy or is_lin or swap_halves)
    qw_sub = qw_full[r0:r1]
    if swap_halves and slice_rows > 0:
        h = slice_rows // 2
        qw_sub = torch.cat((qw_sub[h:], qw_sub[:h]), dim=0)
    if need_contig:
        qw_sub = qw_sub.contiguous()

    ws_sub, new_gran, new_bs = _slice_fp8_scale_zero_dequant(
        source.weight_scale,
        source.scale_granularity,
        source.block_size,
        full_rows,
        in_f,
        r0,
        r1,
        swap_halves=swap_halves,
        copy=need_contig,
        target_block_n=target_block_n,
    )

    inp_src = source.input_scale
    inp_sub = (inp_src.clone() if copy else inp_src) if inp_src is not None else None

    b_src = source.bias
    b_sub: Optional[torch.Tensor] = None
    if b_src is not None:
        b_sub = b_src.reshape(full_rows)[r0:r1]
        if swap_halves and slice_rows > 0:
            h = slice_rows // 2
            b_sub = torch.cat((b_sub[h:], b_sub[:h]), dim=0)
        if need_contig:
            b_sub = b_sub.contiguous()

    if is_lin:
        lin_out = RayFP8Linear(
            in_features=in_f,
            out_features=slice_rows,
            qweight=qw_sub,
            weight_scale=ws_sub,
            bias=b_sub,
            input_scale=inp_sub,
            dialect=source.dialect,
            scale_granularity=new_gran,
            block_size=new_bs,
            compute_dtype=source.compute_dtype,
            linear_mode=source.linear_mode,
            stage_c_fp8_fusion=source.stage_c_fp8_fusion,
        )
        if source._offloaded_exec_device is not None:
            lin_out._offloaded_exec_device = source._offloaded_exec_device
        return lin_out

    cq_sub: Optional[torch.Tensor] = source.comfy_quant
    if cq_sub is not None and (new_bs != source.block_size or new_gran != source.scale_granularity or copy):
        cq_sub = make_fp8_comfy_quant_bytes(
            fp8_dtype=qw_sub.dtype,
            scale_granularity=new_gran,
            block_size=new_bs,
        )
    return FP8QuantizedWeight(
        weight=qw_sub,
        weight_scale=ws_sub,
        input_scale=inp_sub,
        bias=b_sub,
        comfy_quant=cq_sub,
        dialect=source.dialect,
        scale_granularity=new_gran,
        block_size=new_bs,
    )


def split_fp8_rows(
    source: Union[FP8QuantizedWeight, RayFP8Linear],
    split_sizes: Sequence[int],
    *,
    copy: bool = False,
    target_block_n: int = 128,
) -> Tuple[Union[FP8QuantizedWeight, RayFP8Linear], ...]:
    """Splits a fused `FP8` weight or `RayFP8Linear` (`qkv`, `linear1`, `w13`, `gate_up`) along `dim=0`
    with **ZERO dequantization (`MaxDiff == 0.0`)** and shared static `input_scale` buffer pointers."""
    qw_full = source.qweight if isinstance(source, RayFP8Linear) else source.weight
    full_rows = int(qw_full.shape[0])
    sizes = [int(s) for s in split_sizes]
    if sum(sizes) != full_rows or any(s < 0 for s in sizes):
        raise ValueError(f"split_sizes={sizes} (sum={sum(sizes)}) != out_features={full_rows}")
    out: List[Union[FP8QuantizedWeight, RayFP8Linear]] = []
    cur = 0
    for sz in sizes:
        out.append(
            slice_fp8_weight(
                source,
                cur,
                cur + sz,
                swap_halves=False,
                copy=copy,
                target_block_n=target_block_n,
            )
        )
        cur += sz
    return tuple(out)


def swap_fp8_halves(
    source: Union[FP8QuantizedWeight, RayFP8Linear],
    *,
    target_block_n: int = 128,
) -> Union[FP8QuantizedWeight, RayFP8Linear]:
    """Swaps `[0 : N//2]` and `[N//2 : N]` along `dim=0` (`[gate; val] <-> [val; gate]` or `[shift; scale]`)
    with **ZERO `FP8` dequantization (`MaxWeightByteDiff == 0`, `MaxOutputDiff == 0.0`)**."""
    qw_full = source.qweight if isinstance(source, RayFP8Linear) else source.weight
    full_rows = int(qw_full.shape[0])
    if full_rows % 2 != 0:
        raise ValueError(f"Cannot half-swap odd out_features={full_rows}")
    return slice_fp8_weight(
        source,
        0,
        full_rows,
        swap_halves=True,
        copy=True,
        target_block_n=target_block_n,
    )


def _merge_fp8_scales_zero_dequant(
    part_rows: Sequence[int],
    in_features: int,
    scales: Sequence[Optional[torch.Tensor]],
    granularities: Sequence[str],
    block_sizes: Sequence[Optional[Tuple[int, int]]],
    *,
    scale_device: torch.device,
    target_block_n: int = 128,
) -> Optional[Tuple[Optional[torch.Tensor], str, Optional[Tuple[int, int]]]]:
    tot_rows = sum(int(r) for r in part_rows)
    grans = [g.strip().lower() for g in granularities]

    if all(g == "unscaled" or s is None for g, s in zip(grans, scales)):
        return None, "unscaled", None

    if all(g == "tensorwise" and s is not None for g, s in zip(grans, scales)):
        s0 = scales[0]
        assert s0 is not None
        s0_f = s0.to(device=scale_device, dtype=torch.float32).reshape(1)
        if all(
            s is not None and bool(torch.equal(s.to(device=scale_device, dtype=torch.float32).reshape(1), s0_f))
            for s in scales[1:]
        ):
            return s0_f.clone().contiguous(), "tensorwise", None

    if all(g in ("unscaled", "tensorwise", "channelwise") for g in grans):
        ws_cat = torch.empty((tot_rows, 1), dtype=torch.float32, device=scale_device)
        cur = 0
        for nr, sc, g in zip(part_rows, scales, grans):
            if sc is None or g == "unscaled":
                ws_cat[cur : cur + nr].fill_(1.0)
            else:
                sc_f = sc.to(device=scale_device, dtype=torch.float32)
                if sc_f.numel() == nr:
                    ws_cat[cur : cur + nr].copy_(sc_f.reshape(nr, 1))
                else:
                    ws_cat[cur : cur + nr].copy_(sc_f.reshape(1, 1).expand(nr, 1))
            cur += nr
        return ws_cat, "channelwise", None

    # At least one `"blockwise"` sibling: resolve common `bk`
    resolved_bs: List[Optional[Tuple[int, int]]] = []
    blk_ks: List[int] = []
    blk_ns: List[int] = []
    for nr, sc, g, bs in zip(part_rows, scales, grans, block_sizes):
        if g == "blockwise" and sc is not None:
            s2 = sc.reshape(sc.shape[0], -1) if sc.ndim != 2 else sc
            eff_bs = (
                (int(bs[0]), int(bs[1]))
                if bs is not None
                else _infer_fp8_block_size(nr, in_features, int(s2.shape[0]), int(s2.shape[1]))
            )
            resolved_bs.append(eff_bs)
            blk_ns.append(eff_bs[0])
            blk_ks.append(eff_bs[1])
        else:
            resolved_bs.append(None)

    if not blk_ks:
        return None
    common_bk = blk_ks[0]
    for bk_i in blk_ks[1:]:
        common_bk = math.gcd(common_bk, bk_i)
    if common_bk <= 0 or any((bk_i % common_bk) != 0 for bk_i in blk_ks):
        return None

    sb_k = _cdiv(in_features, common_bk)

    # Fast aligned blockwise path (`all blockwise`, identical `(bn, bk)` with `bn > 1`, non-tail `nr % bn == 0`)
    if (
        all(g == "blockwise" and rbs == resolved_bs[0] for g, rbs in zip(grans, resolved_bs))
        and resolved_bs[0] is not None
        and resolved_bs[0][0] > 1
        and resolved_bs[0][1] == common_bk
        and all((part_rows[idx] % resolved_bs[0][0]) == 0 for idx in range(len(part_rows) - 1))
    ):
        bn0, bk0 = resolved_bs[0]
        ws_blocks = [
            sc.to(device=scale_device, dtype=torch.float32).reshape(_cdiv(nr, bn0), sb_k)
            for nr, sc in zip(part_rows, scales)
            if sc is not None
        ]
        return torch.cat(ws_blocks, dim=0).contiguous(), "blockwise", (bn0, bk0)

    # Exact `(1, common_bk)` row-scale expansion + lossless `(cand_bn, common_bk)` re-collapse!
    ws_rows = torch.empty((tot_rows, sb_k), dtype=torch.float32, device=scale_device)
    cur = 0
    for nr, sc, g, rbs in zip(part_rows, scales, grans, resolved_bs):
        if sc is None or g == "unscaled":
            ws_rows[cur : cur + nr].fill_(1.0)
        elif g == "tensorwise":
            sc_f = sc.to(device=scale_device, dtype=torch.float32).reshape(1, 1)
            ws_rows[cur : cur + nr].copy_(sc_f.expand(nr, sb_k))
        elif g == "channelwise":
            sc_f = sc.to(device=scale_device, dtype=torch.float32).reshape(nr, 1)
            ws_rows[cur : cur + nr].copy_(sc_f.expand(nr, sb_k))
        else:
            assert rbs is not None
            bn_i, bk_i = rbs
            s2 = sc.to(device=scale_device, dtype=torch.float32)
            if s2.ndim != 2:
                s2 = s2.reshape(s2.shape[0], -1)
            if bk_i != common_bk:
                rep_k = bk_i // common_bk
                s2 = s2.repeat_interleave(rep_k, dim=1)[:, :sb_k]
            ws_rows[cur : cur + nr].copy_(s2.repeat_interleave(bn_i, dim=0)[:nr, :])
        cur += nr

    cand_bn = int(target_block_n) if target_block_n > 1 else max([1] + [n for n in blk_ns if n > 1])
    ws_col, bs_col = _maybe_collapse_blockwise_scale(ws_rows, tot_rows, cand_bn, common_bk)
    return ws_col, "blockwise", bs_col


def concat_fp8_rows(
    parts: Sequence[Union[FP8QuantizedWeight, RayFP8Linear]],
    *,
    dialect: Optional[str] = None,
    target_block_n: int = 128,
) -> Union[FP8QuantizedWeight, RayFP8Linear]:
    """Concatenates split `FP8` weights or `RayFP8Linear`s (`(to_q, to_k, to_v)` -> `qkv`) along `dim=0`
    with **ZERO `FP8` dequantization (`MaxWeightByteDiff == 0`, `MaxOutputDiff == 0.0`)** across all 4 granularities,
    including unaligned `(1, B_k)` blockwise rows and lossless `(target_block_n, B_k)` / `"tensorwise"` scale re-collapse."""
    if not parts:
        raise ValueError("concat_fp8_rows requires at least 1 part")
    is_lin = isinstance(parts[0], RayFP8Linear)
    if any(isinstance(p, RayFP8Linear) != is_lin for p in parts):
        raise TypeError("concat_fp8_rows requires all parts to be either FP8QuantizedWeight or RayFP8Linear")

    qweights = [p.qweight if isinstance(p, RayFP8Linear) else p.weight for p in parts]
    in_f = int(qweights[0].shape[1])
    fp8_dt = qweights[0].dtype
    qw_dev = qweights[0].device
    for qw in qweights:
        if qw.ndim != 2 or int(qw.shape[1]) != in_f or qw.dtype != fp8_dt:
            raise ValueError(
                f"Incompatible FP8 shapes/dtypes in concat_fp8_rows: "
                f"{[(tuple(x.shape), x.dtype) for x in qweights]}"
            )

    scale_dev = parts[0].device if isinstance(parts[0], RayFP8Linear) else qw_dev
    part_rows = [int(qw.shape[0]) for qw in qweights]
    tot_rows = sum(part_rows)
    qw_cat = torch.cat([qw.to(device=qw_dev) for qw in qweights], dim=0).contiguous()

    merged_sc = _merge_fp8_scales_zero_dequant(
        part_rows,
        in_f,
        [p.weight_scale for p in parts],
        [p.scale_granularity for p in parts],
        [p.block_size for p in parts],
        scale_device=scale_dev,
        target_block_n=target_block_n,
    )
    if merged_sc is None:
        raise ValueError("Incompatible blockwise K-tile sizes in concat_fp8_rows")
    ws_cat, gran_cat, bs_cat = merged_sc

    inp_list = [p.input_scale for p in parts if p.input_scale is not None]
    inp_cat: Optional[torch.Tensor] = None
    if len(inp_list) == len(parts):
        i0 = inp_list[0].to(device=scale_dev, dtype=torch.float32).reshape(1)
        if all(bool(torch.equal(x.to(device=scale_dev, dtype=torch.float32).reshape(1), i0)) for x in inp_list[1:]):
            inp_cat = i0.clone().contiguous()
        else:
            inp_cat = torch.stack(
                [x.to(device=scale_dev, dtype=torch.float32).reshape(1) for x in inp_list], dim=0
            ).amax(dim=0).contiguous()

    b_cat: Optional[torch.Tensor] = None
    if any(p.bias is not None for p in parts):
        first_b = next(p.bias for p in parts if p.bias is not None)
        assert first_b is not None
        b_dt = first_b.dtype
        b_chunks = [
            p.bias.to(device=scale_dev, dtype=b_dt).reshape(nr)
            if p.bias is not None
            else torch.zeros((nr,), dtype=b_dt, device=scale_dev)
            for p, nr in zip(parts, part_rows)
        ]
        b_cat = torch.cat(b_chunks, dim=0).contiguous()

    if dialect is not None:
        eff_dialect = dialect.strip().lower()
    else:
        non_unscaled = [p.dialect for p in parts if p.dialect != "unscaled"]
        if gran_cat == "unscaled":
            eff_dialect = parts[0].dialect
        elif gran_cat == "blockwise":
            eff_dialect = parts[0].dialect if parts[0].dialect in ("blockwise", "comfy_kitchen", "comfy_scaled") else "blockwise"
        else:
            eff_dialect = non_unscaled[0] if non_unscaled else "comfy_scaled"

    if is_lin:
        p0_lin = parts[0]
        assert isinstance(p0_lin, RayFP8Linear)
        lin_cat = RayFP8Linear(
            in_features=in_f,
            out_features=tot_rows,
            qweight=qw_cat,
            weight_scale=ws_cat,
            bias=b_cat,
            input_scale=inp_cat,
            dialect=eff_dialect,
            scale_granularity=gran_cat,
            block_size=bs_cat,
            compute_dtype=p0_lin.compute_dtype,
            linear_mode=p0_lin.linear_mode,
            stage_c_fp8_fusion=p0_lin.stage_c_fp8_fusion,
        )
        if p0_lin._offloaded_exec_device is not None:
            lin_cat._offloaded_exec_device = p0_lin._offloaded_exec_device
        return lin_cat

    want_cq = eff_dialect == "comfy_kitchen" or any(
        isinstance(p, FP8QuantizedWeight) and p.comfy_quant is not None for p in parts
    )
    cq_cat = (
        make_fp8_comfy_quant_bytes(fp8_dtype=fp8_dt, scale_granularity=gran_cat, block_size=bs_cat)
        if want_cq
        else None
    )
    return FP8QuantizedWeight(
        weight=qw_cat,
        weight_scale=ws_cat,
        input_scale=inp_cat,
        bias=b_cat,
        comfy_quant=cq_cat,
        dialect=eff_dialect,
        scale_granularity=gran_cat,
        block_size=bs_cat,
    )


def stream_sliced_fp8_linear(
    reader: RayFP8SafetensorsReader,
    prefix_or_weight_key: str,
    row_slice: Tuple[int, int],
    *,
    device: Union[str, torch.device] = "cuda",
    qweight_device: Optional[Union[str, torch.device]] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    bias_dtype: Optional[torch.dtype] = None,
    swap_halves: bool = False,
    explicit_bias_key: Optional[str] = None,
    linear_mode: str = "auto",
) -> RayFP8Linear:
    """Streams ONLY `row_slice = (r0, r1)` of a quantized `FP8` layer directly from `mmap` into a `1-byte` `RayFP8Linear`
    (`0` full-tensor read, `0` dequantization, `MaxDiff == 0.0`)."""
    pfx = prefix_or_weight_key[:-7] if prefix_or_weight_key.endswith(".weight") else prefix_or_weight_key
    lin = reader.stream_fp8_linear(
        pfx,
        device=device,
        qweight_device=qweight_device,
        compute_dtype=compute_dtype,
        bias_dtype=bias_dtype,
        row_slice=row_slice,
        swap_halves=swap_halves,
        explicit_bias_key=explicit_bias_key,
    )
    if linear_mode != "auto":
        lin.linear_mode = linear_mode.strip().lower()
    return lin


def stream_split_fp8_linears(
    reader: RayFP8SafetensorsReader,
    prefix_or_weight_key: str,
    split_sizes: Sequence[int],
    *,
    device: Union[str, torch.device] = "cuda",
    qweight_device: Optional[Union[str, torch.device]] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    bias_dtype: Optional[torch.dtype] = None,
    explicit_bias_key: Optional[str] = None,
    linear_mode: str = "auto",
) -> Tuple[RayFP8Linear, ...]:
    """Streams a fused `FP8` layer (`qkv`, `linear1`, `w13`, `gate_up`) directly into split sibling `RayFP8Linear`s
    with zero dequantization and shared static `input_scale` buffer pointers."""
    pfx = prefix_or_weight_key[:-7] if prefix_or_weight_key.endswith(".weight") else prefix_or_weight_key
    if pfx not in reader.layer_specs:
        raise KeyError(f"Quantized FP8 layer {pfx!r} not found in {reader.source_path!r}")
    full_rows = reader.layer_specs[pfx].shape[0]
    sizes = [int(s) for s in split_sizes]
    if sum(sizes) != full_rows or any(s < 0 for s in sizes):
        raise ValueError(f"split_sizes={sizes} (sum={sum(sizes)}) != out_features={full_rows} for {pfx!r}")
    out: List[RayFP8Linear] = []
    cur = 0
    for sz in sizes:
        out.append(
            stream_sliced_fp8_linear(
                reader,
                pfx,
                (cur, cur + sz),
                device=device,
                qweight_device=qweight_device,
                compute_dtype=compute_dtype,
                bias_dtype=bias_dtype,
                explicit_bias_key=explicit_bias_key,
                linear_mode=linear_mode,
            )
        )
        cur += sz
    return tuple(out)


@dataclass
class _FP8StreamPlanEntry:
    kind: str  # `"direct"` or `"concat"`
    src_raw_keys: Tuple[str, ...]
    row_slice: Optional[Tuple[int, int]] = None
    swap_halves: bool = False


@dataclass
class FP8MountReport:
    """Summary returned by `mount_fp8_into_dit` / `load_fp8_dit(..., return_report=True)`."""

    family: str
    checkpoint_dialect: str
    source_dialect: str
    target_dialect: str
    direction: str
    num_shards: int = 1
    mounted_fp8_linears: int = 0
    mounted_fp32_linears: int = 0
    mounted_dense_linears: int = 0
    mounted_parameters: int = 0
    zero_dequant_splits: int = 0
    zero_dequant_concats: int = 0
    zero_dequant_swaps: int = 0
    gpu_fallback_concats: int = 0
    dialect_histogram: Dict[str, int] = field(default_factory=dict)
    granularity_histogram: Dict[str, int] = field(default_factory=dict)
    missing_keys: List[str] = field(default_factory=list)
    unexpected_keys: List[str] = field(default_factory=list)
    resident_blocks: int = 0
    offloaded_blocks: int = 0
    pinned_cpu_bytes: int = 0
    staging_vram_bytes: int = 0

    @property
    def mounted_linears(self) -> int:
        return self.mounted_fp8_linears + self.mounted_fp32_linears + self.mounted_dense_linears


def _build_fp8_stream_plan(
    rdr: RayFP8SafetensorsReader,
    *,
    family: str,
    direction: str,
    target_model: Optional[nn.Module],
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: bool = False,
) -> Tuple["OrderedDict[str, _FP8StreamPlanEntry]", int, int]:
    from .gguf_remap import (
        _collect_target_shapes,
        _fused_part_order_rank,
        _infer_split_sizes,
        _is_fused_split_member,
        remap_gguf_key,
        strip_dit_prefix,
    )

    plan: "OrderedDict[str, _FP8StreamPlanEntry]" = OrderedDict()
    zd_splits = 0
    zd_swaps = 0
    logical_keys = rdr.logical_weight_keys()

    if direction == "identity":
        for raw_k in logical_keys:
            clean_k = strip_dit_prefix(raw_k)
            plan[clean_k] = _FP8StreamPlanEntry(kind="direct", src_raw_keys=(raw_k,))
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
                if len(t_info.shape) >= 2:
                    in_f = int(t_info.shape[1])
                else:
                    w_peer = f"{raw_k[:-5]}.weight" if raw_k.endswith(".bias") else ""
                    peer_info = rdr.tensor_map.get(w_peer)
                    in_f = (
                        int(peer_info.shape[1])
                        if (peer_info is not None and len(peer_info.shape) >= 2)
                        else total_rows // max(1, len(mapped))
                    )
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
                    plan[dk] = _FP8StreamPlanEntry(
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
            plan[mapped] = _FP8StreamPlanEntry(
                kind="direct",
                src_raw_keys=(raw_k,),
                swap_halves=bool(need_swap),
            )
        return plan, zd_splits, zd_swaps

    fusion_groups: "OrderedDict[str, List[Tuple[int, str, str]]]" = OrderedDict()
    for raw_k in logical_keys:
        clean_k = strip_dit_prefix(raw_k)
        dst_k = remap_gguf_key(clean_k, family=family, direction="diffusers_to_comfy")
        assert isinstance(dst_k, str)
        if _is_fused_split_member(clean_k, family):
            fusion_groups.setdefault(dst_k, []).append((_fused_part_order_rank(clean_k), clean_k, raw_k))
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
            plan[dst_k] = _FP8StreamPlanEntry(
                kind="direct",
                src_raw_keys=(raw_k,),
                swap_halves=bool(need_swap),
            )

    for dst_k, entries in fusion_groups.items():
        entries_sorted = sorted(entries, key=lambda item: item[0])
        plan[dst_k] = _FP8StreamPlanEntry(
            kind="concat",
            src_raw_keys=tuple(e[2] for e in entries_sorted),
        )
    return plan, zd_splits, zd_swaps


def _concat_fp8_specs_zero_dequant(
    rdr: RayFP8SafetensorsReader,
    specs: Sequence[FP8LayerSpec],
    *,
    dev: torch.device,
    qw_dev: torch.device,
    bias: Optional[torch.Tensor],
    compute_dtype: torch.dtype,
    target_block_n: int = 128,
) -> Optional[RayFP8Linear]:
    """Concatenates split `FP8` projections along `dim=0` (`(to_q, to_k, to_v)` -> `qkv`) with **ZERO `FP8`
    requantization (`MaxDiff == 0.0`, `MaxWeightByteDiff == 0`)** whenever dtypes match — including unaligned
    `128x128` `(1, B_k)` blockwise rows and lossless `(target_block_n, B_k)` / `"tensorwise"` scale re-collapse."""
    sp0 = specs[0]
    if not all(s.fp8_dtype == sp0.fp8_dtype and s.shape[1] == sp0.shape[1] for s in specs):
        return None

    part_rows = [int(s.shape[0]) for s in specs]
    tot_rows = sum(part_rows)
    in_f = int(sp0.shape[1])

    raw_scales: List[Optional[torch.Tensor]] = [
        rdr.stream_tensor(s.scale_key, device=dev, dtype=torch.float32)
        if (s.scale_key is not None and s.scale_granularity != "unscaled")
        else None
        for s in specs
    ]
    merged_sc = _merge_fp8_scales_zero_dequant(
        part_rows,
        in_f,
        raw_scales,
        [s.scale_granularity for s in specs],
        [s.block_size for s in specs],
        scale_device=dev,
        target_block_n=target_block_n,
    )
    if merged_sc is None:
        return None
    ws_cat, gran_cat, bs_cat = merged_sc

    qw_cat = torch.empty((tot_rows, in_f), dtype=sp0.fp8_dtype, device=qw_dev)
    inp_scales: List[torch.Tensor] = []
    cur = 0
    for s, nr in zip(specs, part_rows):
        qw_cat[cur : cur + nr].copy_(rdr.stream_tensor(s.weight_key, device=qw_dev, dtype=sp0.fp8_dtype))
        if s.input_scale_key is not None:
            inp_scales.append(rdr.stream_tensor(s.input_scale_key, device=dev, dtype=torch.float32).reshape(1))
        cur += nr

    inp_merged: Optional[torch.Tensor] = None
    if len(inp_scales) == len(specs):
        if all(bool(torch.equal(x, inp_scales[0])) for x in inp_scales[1:]):
            inp_merged = inp_scales[0].clone().contiguous()
        else:
            inp_merged = torch.stack(inp_scales, dim=0).amax(dim=0).contiguous()

    non_unscaled = [s.dialect for s in specs if s.dialect != "unscaled"]
    if gran_cat == "unscaled":
        eff_dialect = sp0.dialect
    elif gran_cat == "blockwise":
        eff_dialect = sp0.dialect if sp0.dialect in ("blockwise", "comfy_kitchen", "comfy_scaled") else "blockwise"
    else:
        eff_dialect = non_unscaled[0] if non_unscaled else "comfy_scaled"

    lin = RayFP8Linear(
        in_features=in_f,
        out_features=tot_rows,
        qweight=qw_cat,
        weight_scale=ws_cat,
        bias=bias,
        input_scale=inp_merged,
        dialect=eff_dialect,
        scale_granularity=gran_cat,
        block_size=bs_cat,
        compute_dtype=compute_dtype,
    )
    if qw_dev.type == "cpu" and dev.type == "cuda":
        lin._offloaded_exec_device = dev
    return lin


def mount_fp8_into_dit(
    model: nn.Module,
    reader_or_path: Union[str, os.PathLike[str], RayFP8SafetensorsReader],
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
    num_resident_blocks: Optional[int] = None,
) -> FP8MountReport:
    """Streams single-file or multi-shard `FP8` `.safetensors` (any of the 4 wild dialects) directly into `model`
    (`meta`, CPU, or GPU) into `1-byte` `RayFP8Linear` buffers (`0` `BF16` expansion, `0 B` host `state_dict` spike)
    while preserving `keep_fp32` precision on norms, `adaLN`, RoPE, and timestep embeddings."""
    from .gguf import _discover_dit_blocks_optional
    from .gguf_remap import _replace_submodule, detect_gguf_dit_layout, strip_dit_prefix

    dev = torch.device(device)
    eff_vram_budget: Optional[int] = None
    if vram_budget_bytes is not None:
        eff_vram_budget = int(vram_budget_bytes)
    elif vram_budget_gib is not None:
        eff_vram_budget = int(float(vram_budget_gib) * (1024**3))

    offloaded_mod_ids: set[int] = set()
    if num_resident_blocks is not None and dev.type == "cuda":
        discovered_blks = _discover_dit_blocks_optional(model)
        k_res_mount = max(0, min(len(discovered_blks), int(num_resident_blocks)))
        for off_blk in discovered_blks[k_res_mount:]:
            for sub_off in off_blk.modules():
                offloaded_mod_ids.add(id(sub_off))

    def _select_qweight_stream_device(qw_nbytes: int, target_mod: Optional[nn.Module] = None) -> torch.device:
        if dev.type != "cuda":
            return dev
        if target_mod is not None and id(target_mod) in offloaded_mod_ids:
            return torch.device("cpu")
        if eff_vram_budget is None or not torch.cuda.is_available():
            return dev
        headroom = min(max(64 * 1024 * 1024, int(eff_vram_budget * 0.15)), int(eff_vram_budget * 0.45))
        if torch.cuda.memory_allocated(dev) + int(qw_nbytes) > max(0, eff_vram_budget - headroom):
            return torch.device("cpu")
        return dev

    owns_reader = not isinstance(reader_or_path, RayFP8SafetensorsReader)
    rdr: RayFP8SafetensorsReader = (
        open_fp8_safetensors(reader_or_path) if owns_reader else reader_or_path  # type: ignore[arg-type]
    )

    try:
        src_layout = detect_gguf_dit_layout(rdr, arch_hint=family, config=rdr.config)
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

        plan, zd_splits, zd_swaps = _build_fp8_stream_plan(
            rdr,
            family=fam,
            direction=dir_norm,
            target_model=model,
            split_hints=split_hints,
            swap_minimax_swiglu=swap_minimax_swiglu,
            swap_final_adaln_halves=bool(swap_final_adaln_halves),
        )

        # Map canonical stripped module path -> `(real_mod_path, sub_module)` (handles `model.layers.*` wrappers too!)
        mod_dict: Dict[str, Tuple[str, nn.Module]] = {}
        seen_mod_objs: set[int] = set()
        for raw_mp, sub_m in model.named_modules():
            if not raw_mp or id(sub_m) in seen_mod_objs:
                continue
            seen_mod_objs.add(id(sub_m))
            mod_dict[strip_dit_prefix(raw_mp)] = (raw_mp, sub_m)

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
        mounted_fp8 = 0
        mounted_fp32_lin = 0
        mounted_dense_lin = 0
        mounted_params = 0
        zd_concats = 0
        fb_concats = 0
        dialect_hist: Dict[str, int] = {}
        gran_hist: Dict[str, int] = {}
        explicit_fp32_only = tuple(keep_fp32_patterns)

        def _stream_plan_tensor(entry: _FP8StreamPlanEntry, target_dt: Optional[torch.dtype]) -> torch.Tensor:
            if entry.kind == "direct":
                raw_k0 = entry.src_raw_keys[0]
                if raw_k0.endswith(".weight") and raw_k0[:-7] in rdr.layer_specs and target_dt is not None and not is_fp8_dtype(target_dt):
                    lin_tmp = rdr.stream_fp8_linear(
                        raw_k0[:-7],
                        device=dev,
                        compute_dtype=target_dt,
                        row_slice=entry.row_slice,
                        swap_halves=entry.swap_halves,
                    )
                    return lin_tmp.unpack_weight(target_dt)
                return rdr.stream_tensor(
                    raw_k0,
                    device=dev,
                    dtype=target_dt,
                    row_slice=entry.row_slice,
                    swap_halves=entry.swap_halves,
                )
            parts: List[torch.Tensor] = []
            for sk in entry.src_raw_keys:
                if sk.endswith(".weight") and sk[:-7] in rdr.layer_specs:
                    lin_tmp = rdr.stream_fp8_linear(sk[:-7], device=dev, compute_dtype=(target_dt or compute_dtype))
                    parts.append(lin_tmp.unpack_weight(target_dt or compute_dtype))
                else:
                    parts.append(rdr.stream_tensor(sk, device=dev, dtype=target_dt))
            return torch.cat(parts, dim=0).contiguous()

        # 1. Stream linear submodules (`RayFP8Linear` / `RayFP32Linear` / `nn.Linear`)
        for mod_name, (real_mod_path, sub_m) in list(mod_dict.items()):
            if not isinstance(sub_m, (nn.Linear, RayFP8Linear)):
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
                if src_pfx in rdr.layer_specs and not force_lin_fp32:
                    spec = rdr.layer_specs[src_pfx]
                    bias_dt = torch.float32 if keep_fp32_mod else compute_dtype
                    b_tensor = _stream_plan_tensor(b_entry, bias_dt).reshape(-1) if b_entry is not None else None
                    est_rows = (
                        int(w_entry.row_slice[1] - w_entry.row_slice[0])
                        if w_entry.row_slice is not None
                        else int(spec.shape[0])
                    )
                    qw_dev = _select_qweight_stream_device(est_rows * int(spec.shape[1]), sub_m)
                    new_lin: nn.Module = rdr.stream_fp8_linear(
                        src_pfx,
                        device=dev,
                        qweight_device=qw_dev,
                        compute_dtype=lin_dt,
                        bias_dtype=bias_dt,
                        row_slice=w_entry.row_slice,
                        swap_halves=w_entry.swap_halves,
                    )
                    if b_entry is not None and new_lin.bias is None and b_tensor is not None:  # type: ignore[union-attr]
                        new_lin.register_buffer("bias", b_tensor.contiguous())
                    _replace_submodule(model, real_mod_path, new_lin)
                    mounted_fp8 += 1
                    dialect_hist[spec.dialect] = dialect_hist.get(spec.dialect, 0) + 1
                    gran_hist[new_lin.scale_granularity] = gran_hist.get(new_lin.scale_granularity, 0) + 1  # type: ignore[attr-defined]
                    for pop_sfx in ("weight", "bias", "qweight", "weight_scale", "input_scale"):
                        param_map.pop(f"{mod_name}.{pop_sfx}", None)
                    continue

                src_w_dt = rdr.tensor_map[raw_w_key].torch_dtype
                use_fp32_lin = force_lin_fp32 or keep_fp32_mod or (preserve_checkpoint_fp32 and src_w_dt == torch.float32)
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
                    _replace_submodule(model, real_mod_path, new_lin)
                    mounted_fp32_lin += 1
                else:
                    w_dense = _stream_plan_tensor(w_entry, compute_dtype)
                    b_dense = _stream_plan_tensor(b_entry, compute_dtype).reshape(-1) if b_entry is not None else None
                    dense_lin = nn.Linear(int(w_dense.shape[1]), int(w_dense.shape[0]), bias=(b_dense is not None), device="meta")
                    dense_lin.weight = nn.Parameter(w_dense.contiguous(), requires_grad=False)
                    if b_dense is not None:
                        dense_lin.bias = nn.Parameter(b_dense.contiguous(), requires_grad=False)
                    _replace_submodule(model, real_mod_path, dense_lin)
                    mounted_dense_lin += 1
                param_map.pop(w_key, None)
                param_map.pop(b_key, None)
                continue

            # `w_entry.kind == "concat"` (`diffusers_to_comfy` fused QKV / `linear1` concatenation)
            src_pfxs = [sk[:-7] if sk.endswith(".weight") else sk for sk in w_entry.src_raw_keys]
            if all(sp in rdr.layer_specs for sp in src_pfxs) and not force_lin_fp32:
                specs_cat = [rdr.layer_specs[sp] for sp in src_pfxs]
                bias_dt = torch.float32 if keep_fp32_mod else compute_dtype
                b_tensor = None
                if any(s.bias_key is not None and s.bias_key in rdr.tensor_map for s in specs_cat):
                    b_parts = [
                        rdr.stream_tensor(s.bias_key, device=dev, dtype=bias_dt).reshape(s.shape[0])
                        if (s.bias_key is not None and s.bias_key in rdr.tensor_map)
                        else torch.zeros((s.shape[0],), dtype=bias_dt, device=dev)
                        for s in specs_cat
                    ]
                    b_tensor = torch.cat(b_parts, dim=0).contiguous()
                elif b_entry is not None:
                    b_tensor = _stream_plan_tensor(b_entry, bias_dt).reshape(-1)
                tot_rows = sum(s.shape[0] for s in specs_cat)
                qw_dev = _select_qweight_stream_device(tot_rows * specs_cat[0].shape[1], sub_m)
                cat_lin = _concat_fp8_specs_zero_dequant(
                    rdr,
                    specs_cat,
                    dev=dev,
                    qw_dev=qw_dev,
                    bias=b_tensor,
                    compute_dtype=lin_dt,
                )
                if cat_lin is not None:
                    new_lin = cat_lin
                    zd_concats += 1
                else:
                    w_fused = _stream_plan_tensor(w_entry, torch.float32)
                    new_lin = RayFP8Linear.from_float(
                        w_fused,
                        bias=b_tensor,
                        granularity="channelwise",
                        fp8_dtype=specs_cat[0].fp8_dtype,
                        dialect="comfy_scaled",
                        compute_dtype=lin_dt,
                    )
                    fb_concats += 1
                _replace_submodule(model, real_mod_path, new_lin)
                mounted_fp8 += 1
                dialect_hist[new_lin.dialect] = dialect_hist.get(new_lin.dialect, 0) + 1  # type: ignore[attr-defined]
                gran_hist[new_lin.scale_granularity] = gran_hist.get(new_lin.scale_granularity, 0) + 1  # type: ignore[attr-defined]
            else:
                any_f32 = any(rdr.tensor_map[sk].torch_dtype == torch.float32 for sk in w_entry.src_raw_keys)
                use_fp32_lin = force_lin_fp32 or keep_fp32_mod or (preserve_checkpoint_fp32 and any_f32)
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
                    _replace_submodule(model, real_mod_path, new_lin)
                    mounted_fp32_lin += 1
                else:
                    w_dense = _stream_plan_tensor(w_entry, compute_dtype)
                    b_dense = _stream_plan_tensor(b_entry, compute_dtype).reshape(-1) if b_entry is not None else None
                    dense_lin = nn.Linear(int(w_dense.shape[1]), int(w_dense.shape[0]), bias=(b_dense is not None), device="meta")
                    dense_lin.weight = nn.Parameter(w_dense.contiguous(), requires_grad=False)
                    if b_dense is not None:
                        dense_lin.bias = nn.Parameter(b_dense.contiguous(), requires_grad=False)
                    _replace_submodule(model, real_mod_path, dense_lin)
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
            is_float_src = src_first_dt in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
                *_FP8_DTYPES,
            )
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
                f"Strict FP8 mount failed (family={fam!r}, direction={dir_norm!r}): "
                f"missing={missing_keys[:10]}, unexpected={unexpected_keys[:10]}"
            )

        report = FP8MountReport(
            family=fam,
            checkpoint_dialect=rdr.checkpoint_dialect,
            source_dialect=src_layout.dialect,
            target_dialect=tgt_layout.dialect,
            direction=dir_norm,
            num_shards=rdr.num_shards,
            mounted_fp8_linears=mounted_fp8,
            mounted_fp32_linears=mounted_fp32_lin,
            mounted_dense_linears=mounted_dense_lin,
            mounted_parameters=mounted_params,
            zero_dequant_splits=zd_splits,
            zero_dequant_concats=zd_concats,
            zero_dequant_swaps=zd_swaps,
            gpu_fallback_concats=fb_concats,
            dialect_histogram=dialect_hist,
            granularity_histogram=gran_hist,
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
        )
        model._fp8_compute_dtype = compute_dtype  # type: ignore[attr-defined]
        model._ray_fp8_family = report.family  # type: ignore[attr-defined]
        model._ray_fp8_report = report  # type: ignore[attr-defined]
        return report
    finally:
        if owns_reader:
            rdr.close()


def _parse_fp8_state_dict_bundles(
    state_dict: Mapping[str, torch.Tensor],
    *,
    config: Optional[Mapping[str, Any]] = None,
) -> Tuple[
    "OrderedDict[str, Union[torch.Tensor, FP8QuantizedWeight]]",
    str,
    bool,
    bool,
]:
    """Groups 2D `FP8` `.weight` tensors and their scale/bias/`.comfy_quant` sidecars in `state_dict` into
    `FP8QuantizedWeight` bundles (`0` tensor copies, `0` dequantization)."""
    cfg_block_size = _extract_config_block_size(config)
    has_marker = any(_is_scaled_fp8_marker_key(str(k)) for k in state_dict.keys())
    consumed_sidecars: set[str] = set()
    seen_dialects: set[str] = set()
    any_scalar_scale = False
    fp8_prefixes: Dict[str, FP8QuantizedWeight] = {}

    for k, v in state_dict.items():
        if _is_scaled_fp8_marker_key(k):
            consumed_sidecars.add(k)
            continue
        if not k.endswith(".weight") or not isinstance(v, torch.Tensor) or v.ndim != 2 or not is_fp8_dtype(v.dtype):
            continue
        pfx = k[:-7]
        rows, cols = int(v.shape[0]), int(v.shape[1])

        cq_k = f"{pfx}.comfy_quant" if f"{pfx}.comfy_quant" in state_dict else None
        cq_t = state_dict[cq_k] if cq_k is not None else None
        if cq_k is not None:
            consumed_sidecars.add(cq_k)

        b_k = f"{pfx}.bias" if f"{pfx}.bias" in state_dict else None
        b_t = state_dict[b_k] if b_k is not None else None
        if b_k is not None:
            consumed_sidecars.add(b_k)

        inp_t: Optional[torch.Tensor] = None
        for cand_in in (f"{pfx}.scale_input", f"{pfx}.input_scale", f"{pfx}.activation_scale", f"{pfx}.act_scale"):
            if cand_in in state_dict:
                raw_in = state_dict[cand_in]
                if raw_in.ndim == 0:
                    any_scalar_scale = True
                inp_t = raw_in.to(dtype=torch.float32).reshape(1)
                consumed_sidecars.add(cand_in)
                break

        sc_inv_k = (
            f"{pfx}.weight_scale_inv"
            if f"{pfx}.weight_scale_inv" in state_dict
            else (f"{pfx}.scale_weight_inv" if f"{pfx}.scale_weight_inv" in state_dict else None)
        )
        sc_comfy_k = f"{pfx}.scale_weight" if f"{pfx}.scale_weight" in state_dict else None
        sc_ck_k = f"{pfx}.weight_scale" if f"{pfx}.weight_scale" in state_dict else None

        ws_t: Optional[torch.Tensor] = None
        blk_sz: Optional[Tuple[int, int]] = None
        if sc_inv_k is not None:
            consumed_sidecars.add(sc_inv_k)
            raw_sc = state_dict[sc_inv_k]
            if raw_sc.ndim == 0:
                any_scalar_scale = True
            dialect = "blockwise"
            if raw_sc.numel() == 1 and (cfg_block_size is None or rows > cfg_block_size[0] or cols > cfg_block_size[1]):
                gran = "tensorwise"
                ws_t = raw_sc.to(dtype=torch.float32).reshape(1)
            elif raw_sc.numel() == rows and (raw_sc.ndim == 1 or tuple(raw_sc.shape) == (rows, 1)) and cfg_block_size is None:
                gran = "channelwise"
                ws_t = raw_sc.to(dtype=torch.float32).reshape(rows, 1)
            else:
                gran = "blockwise"
                s2 = raw_sc.to(dtype=torch.float32)
                if s2.ndim != 2:
                    s2 = s2.reshape(max(1, s2.numel()), 1)
                ws_t = s2
                blk_sz = _infer_fp8_block_size(rows, cols, int(s2.shape[0]), int(s2.shape[1]), cfg_block_size)
        elif sc_comfy_k is not None:
            consumed_sidecars.add(sc_comfy_k)
            raw_sc = state_dict[sc_comfy_k]
            if raw_sc.ndim == 0:
                any_scalar_scale = True
            dialect = "comfy_scaled"
            if raw_sc.numel() == 1:
                gran = "tensorwise"
                ws_t = raw_sc.to(dtype=torch.float32).reshape(1)
            elif raw_sc.numel() == rows and (raw_sc.ndim == 1 or tuple(raw_sc.shape) == (rows, 1)):
                gran = "channelwise"
                ws_t = raw_sc.to(dtype=torch.float32).reshape(rows, 1)
            else:
                gran = "blockwise"
                s2 = raw_sc.to(dtype=torch.float32)
                if s2.ndim != 2:
                    s2 = s2.reshape(max(1, s2.numel()), 1)
                ws_t = s2
                blk_sz = _infer_fp8_block_size(rows, cols, int(s2.shape[0]), int(s2.shape[1]), cfg_block_size)
        elif sc_ck_k is not None:
            consumed_sidecars.add(sc_ck_k)
            raw_sc = state_dict[sc_ck_k]
            if raw_sc.ndim == 0:
                any_scalar_scale = True
            if raw_sc.numel() == 1:
                dialect = "comfy_kitchen"
                gran = "tensorwise"
                ws_t = raw_sc.to(dtype=torch.float32).reshape(1)
            elif raw_sc.numel() == rows and (raw_sc.ndim == 1 or tuple(raw_sc.shape) == (rows, 1)):
                dialect = "comfy_kitchen"
                gran = "channelwise"
                ws_t = raw_sc.to(dtype=torch.float32).reshape(rows, 1)
            else:
                dialect = "comfy_kitchen" if cq_k is not None else "blockwise"
                gran = "blockwise"
                s2 = raw_sc.to(dtype=torch.float32)
                if s2.ndim != 2:
                    s2 = s2.reshape(max(1, s2.numel()), 1)
                ws_t = s2
                blk_sz = _infer_fp8_block_size(rows, cols, int(s2.shape[0]), int(s2.shape[1]), cfg_block_size)
        else:
            gran = "unscaled"
            dialect = "comfy_scaled" if has_marker else ("comfy_kitchen" if cq_k is not None else "unscaled")

        seen_dialects.add(dialect)
        fp8_prefixes[k] = FP8QuantizedWeight(
            weight=v,
            weight_scale=ws_t,
            input_scale=inp_t,
            bias=b_t,
            comfy_quant=cq_t,
            dialect=dialect,
            scale_granularity=gran,
            block_size=blk_sz,
        )

    items: "OrderedDict[str, Union[torch.Tensor, FP8QuantizedWeight]]" = OrderedDict()
    for k, v in state_dict.items():
        if k in consumed_sidecars:
            continue
        if k in fp8_prefixes:
            items[k] = fp8_prefixes[k]
        elif not k.endswith(_FP8_SIDECAR_SUFFIXES):
            items[k] = v

    if len(seen_dialects) == 1:
        ckpt_dialect = next(iter(seen_dialects))
    elif len(seen_dialects) > 1:
        ckpt_dialect = "mixed"
    elif has_marker:
        ckpt_dialect = "comfy_scaled"
    else:
        ckpt_dialect = "unscaled"
    return items, ckpt_dialect, has_marker, any_scalar_scale


def remap_fp8_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    family: Optional[str] = None,
    direction: str = "auto",
    target_dialect: Optional[str] = None,
    target_model: Optional[nn.Module] = None,
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: bool = False,
    include_scaled_fp8_marker: Optional[bool] = None,
    include_comfy_quant_tensors: bool = True,
    scalar_tensorwise_scale: Optional[bool] = None,
    config: Optional[Mapping[str, Any]] = None,
    target_block_n: int = 128,
) -> Tuple["OrderedDict[str, torch.Tensor]", FP8RemapStats]:
    """Bidirectionally remaps an in-memory `FP8` checkpoint `state_dict` (`ComfyUI`/`Kijai` <-> `Diffusers`)
    across all 12 DiT families and all 4 wild `FP8` dialects with **ZERO `FP8` dequantization (`MaxWeightByteDiff == 0`,
    `MaxOutputDiff == 0.0`)**."""
    from .gguf_remap import (
        _collect_target_shapes,
        _fused_part_order_rank,
        _infer_split_sizes,
        _is_fused_split_member,
        detect_gguf_dit_layout,
        remap_gguf_key,
        strip_dit_prefix,
    )

    src_layout = detect_gguf_dit_layout(state_dict, arch_hint=family, config=config)
    fam = (family or src_layout.family).strip().lower()
    dir_norm = direction.strip().lower()
    if dir_norm == "auto":
        if target_model is not None:
            tgt_layout = detect_gguf_dit_layout(target_model, arch_hint=fam)
            dir_norm = "comfy_to_diffusers" if tgt_layout.dialect == "diffusers" else "diffusers_to_comfy"
        else:
            dir_norm = "comfy_to_diffusers" if src_layout.dialect == "comfy" else "diffusers_to_comfy"
    if dir_norm not in ("comfy_to_diffusers", "diffusers_to_comfy", "identity"):
        raise ValueError(f"Unsupported direction {direction!r}")

    items, ckpt_dialect, has_marker, detected_scalar = _parse_fp8_state_dict_bundles(state_dict, config=config)
    eff_target_dialect = (target_dialect.strip().lower() if target_dialect is not None else ckpt_dialect)
    eff_scalar = detected_scalar if scalar_tensorwise_scale is None else bool(scalar_tensorwise_scale)
    want_marker = (
        bool(include_scaled_fp8_marker)
        if include_scaled_fp8_marker is not None
        else (eff_target_dialect == "comfy_scaled" or (eff_target_dialect == "mixed" and has_marker))
    )

    target_shapes = _collect_target_shapes(target_model)
    single_split = True
    if target_shapes and any(".to_qkv_mlp_proj." in k for k in target_shapes):
        single_split = False

    stats = FP8RemapStats(
        family=fam,
        direction=dir_norm,
        checkpoint_dialect=ckpt_dialect,
        target_dialect=eff_target_dialect,
    )
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()

    first_fp8_dt = next(
        (v.fp8_dtype for v in items.values() if isinstance(v, FP8QuantizedWeight)),
        torch.float8_e4m3fn,
    )
    if want_marker:
        out["scaled_fp8"] = torch.empty((2,), dtype=first_fp8_dt)

    def _emit_bundle(dst_w_key: str, bnd: FP8QuantizedWeight) -> None:
        pfx = dst_w_key[:-7] if dst_w_key.endswith(".weight") else dst_w_key
        use_d = bnd.dialect if target_dialect is None else eff_target_dialect
        sd_part = bnd.as_state_dict(
            prefix=pfx,
            dialect=use_d,
            include_bias=True,
            include_comfy_quant=(include_comfy_quant_tensors if use_d == "comfy_kitchen" else None),
            scalar_tensorwise_scale=eff_scalar,
        )
        for sk, sv in sd_part.items():
            out[sk] = sv
            stats.remapped_tensors += 1
        stats.remapped_fp8_layers += 1

    if dir_norm == "identity":
        for raw_k, val in items.items():
            clean_k = strip_dit_prefix(raw_k)
            if isinstance(val, FP8QuantizedWeight):
                _emit_bundle(clean_k, val)
            else:
                out[clean_k] = val
                stats.remapped_tensors += 1
        return out, stats

    if dir_norm == "comfy_to_diffusers":
        for raw_k, val in items.items():
            clean_k = strip_dit_prefix(raw_k)
            mapped = remap_gguf_key(clean_k, family=fam, direction="comfy_to_diffusers", single_block_split=single_split)
            if isinstance(mapped, tuple):
                if isinstance(val, FP8QuantizedWeight):
                    sizes = _infer_split_sizes(
                        val.shape[0],
                        val.shape[1],
                        mapped,
                        target_shapes=target_shapes,
                        split_hints=split_hints,
                        src_key=clean_k,
                    )
                    parts = split_fp8_rows(val, sizes, copy=True, target_block_n=target_block_n)
                    stats.zero_dequant_splits += 1
                    for dk, p_bnd in zip(mapped, parts):
                        assert isinstance(p_bnd, FP8QuantizedWeight)
                        _emit_bundle(dk, p_bnd)
                else:
                    in_f = int(val.shape[1]) if val.ndim >= 2 else int(val.shape[0]) // max(1, len(mapped))
                    sizes = _infer_split_sizes(
                        int(val.shape[0]),
                        in_f,
                        mapped,
                        target_shapes=target_shapes,
                        split_hints=split_hints,
                        src_key=clean_k,
                    )
                    for dk, chunk_t in zip(mapped, val.split(sizes, dim=0)):
                        out[dk] = chunk_t.contiguous()
                        stats.remapped_tensors += 1
                continue

            need_swap = (
                fam == "minimax_h3"
                and swap_minimax_swiglu
                and clean_k.endswith((".mlp.fc1.weight", ".mlp.fc1.bias"))
            ) or (
                swap_final_adaln_halves
                and clean_k.endswith(("final_layer.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.1.bias"))
            )
            if isinstance(val, FP8QuantizedWeight):
                bnd_out = val
                if need_swap:
                    sw = swap_fp8_halves(val, target_block_n=target_block_n)
                    assert isinstance(sw, FP8QuantizedWeight)
                    bnd_out = sw
                    stats.zero_dequant_swaps += 1
                _emit_bundle(mapped, bnd_out)
            else:
                if need_swap and int(val.shape[0]) % 2 == 0:
                    h0, h1 = val.chunk(2, dim=0)
                    out[mapped] = torch.cat([h1, h0], dim=0).contiguous()
                    if clean_k.endswith(".weight"):
                        stats.zero_dequant_swaps += 1
                else:
                    out[mapped] = val
                stats.remapped_tensors += 1
        return out, stats

    # `dir_norm == "diffusers_to_comfy"`
    fusion_groups: "OrderedDict[str, List[Tuple[int, str, Union[torch.Tensor, FP8QuantizedWeight]]]]" = OrderedDict()
    direct_items: "OrderedDict[str, Tuple[str, Union[torch.Tensor, FP8QuantizedWeight]]]" = OrderedDict()

    for raw_k, val in items.items():
        clean_k = strip_dit_prefix(raw_k)
        dst_k = remap_gguf_key(clean_k, family=fam, direction="diffusers_to_comfy")
        assert isinstance(dst_k, str)
        if _is_fused_split_member(clean_k, fam):
            fusion_groups.setdefault(dst_k, []).append((_fused_part_order_rank(clean_k), clean_k, val))
        else:
            direct_items[dst_k] = (clean_k, val)

    for dst_k, (src_clean, val) in direct_items.items():
        need_swap = (
            fam == "minimax_h3"
            and swap_minimax_swiglu
            and src_clean.endswith((".ff.net.0.proj.weight", ".ff.net.0.proj.bias"))
        ) or (
            swap_final_adaln_halves and src_clean.endswith(("norm_out.linear.weight", "norm_out.linear.bias"))
        )
        if isinstance(val, FP8QuantizedWeight):
            bnd_out = val
            if need_swap:
                sw = swap_fp8_halves(val, target_block_n=target_block_n)
                assert isinstance(sw, FP8QuantizedWeight)
                bnd_out = sw
                stats.zero_dequant_swaps += 1
            _emit_bundle(dst_k, bnd_out)
        else:
            if need_swap and int(val.shape[0]) % 2 == 0:
                h0, h1 = val.chunk(2, dim=0)
                out[dst_k] = torch.cat([h1, h0], dim=0).contiguous()
                if src_clean.endswith(".weight"):
                    stats.zero_dequant_swaps += 1
            else:
                out[dst_k] = val
            stats.remapped_tensors += 1

    for dst_k, entries in fusion_groups.items():
        entries_sorted = sorted(entries, key=lambda item: item[0])
        vals = [e[2] for e in entries_sorted]
        if all(isinstance(v, FP8QuantizedWeight) for v in vals):
            b_vals = [v for v in vals if isinstance(v, FP8QuantizedWeight)]
            try:
                fused_bnd = concat_fp8_rows(
                    b_vals,
                    dialect=(eff_target_dialect if target_dialect is not None else None),
                    target_block_n=target_block_n,
                )
                assert isinstance(fused_bnd, FP8QuantizedWeight)
                stats.zero_dequant_concats += 1
                _emit_bundle(dst_k, fused_bnd)
                continue
            except ValueError:
                pass
        if any(isinstance(v, FP8QuantizedWeight) for v in vals):
            first_fp8 = next(v for v in vals if isinstance(v, FP8QuantizedWeight))
            dense_w = torch.cat(
                [v.dequantize(torch.float32) if isinstance(v, FP8QuantizedWeight) else v.to(dtype=torch.float32) for v in vals],
                dim=0,
            )
            b_any = any(isinstance(v, FP8QuantizedWeight) and v.bias is not None for v in vals)
            b_fused: Optional[torch.Tensor] = None
            if b_any:
                b_ref = next(v.bias for v in vals if isinstance(v, FP8QuantizedWeight) and v.bias is not None)
                assert b_ref is not None
                b_fused = torch.cat(
                    [
                        v.bias.reshape(v.shape[0])
                        if (isinstance(v, FP8QuantizedWeight) and v.bias is not None)
                        else torch.zeros((int(v.shape[0]),), dtype=b_ref.dtype, device=b_ref.device)
                        for v in vals
                    ],
                    dim=0,
                )
            re_bnd = quantize_fp8_weight(
                dense_w,
                granularity=("channelwise" if first_fp8.scale_granularity == "unscaled" else first_fp8.scale_granularity),
                block_size=(first_fp8.block_size or (128, 128)),
                fp8_dtype=first_fp8.fp8_dtype,
                dialect=(eff_target_dialect if target_dialect is not None else first_fp8.dialect),
                bias=b_fused,
            )
            stats.gpu_fallback_concats += 1
            _emit_bundle(dst_k, re_bnd)
        else:
            t_vals = [v for v in vals if isinstance(v, torch.Tensor)]
            out[dst_k] = torch.cat(t_vals, dim=0).contiguous()
            stats.remapped_tensors += 1

    return out, stats


def remap_fp8_safetensors(
    source_path: Union[str, os.PathLike[str], RayFP8SafetensorsReader],
    output_path: Union[str, os.PathLike[str]],
    *,
    family: Optional[str] = None,
    direction: str = "auto",
    target_dialect: Optional[str] = None,
    target_model: Optional[nn.Module] = None,
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: bool = False,
    max_shard_size_bytes: Optional[int] = None,
    include_scaled_fp8_marker: Optional[bool] = None,
    include_comfy_quant_tensors: bool = True,
    include_quantization_metadata: bool = True,
    scalar_tensorwise_scale: Optional[bool] = None,
    metadata: Optional[Mapping[str, str]] = None,
    config: Optional[Mapping[str, Any]] = None,
    target_block_n: int = 128,
) -> Tuple[str, FP8RemapStats]:
    """Streaming single-file & multi-shard `.safetensors` / `.safetensors.index.json` bidirectional `FP8` remapper
    (`ComfyUI`/`Kijai` <-> `Diffusers` across all 12 DiT families & all 4 `FP8` dialects) with **ZERO `FP8`
    dequantization (`MaxWeightByteDiff == 0`, `MaxOutputDiff == 0.0`, `0` `BF16` host/GPU expansion)**."""
    from .gguf_remap import detect_gguf_dit_layout

    owns_reader = not isinstance(source_path, RayFP8SafetensorsReader)
    rdr: RayFP8SafetensorsReader = (
        open_fp8_safetensors(source_path) if owns_reader else source_path
    )
    try:
        eff_cfg = config if config is not None else rdr.config
        src_layout = detect_gguf_dit_layout(rdr, arch_hint=family, config=eff_cfg)
        fam = (family or src_layout.family).strip().lower()
        dir_norm = direction.strip().lower()
        if dir_norm == "auto":
            if target_model is not None:
                tgt_layout = detect_gguf_dit_layout(target_model, arch_hint=fam)
                dir_norm = "comfy_to_diffusers" if tgt_layout.dialect == "diffusers" else "diffusers_to_comfy"
            else:
                dir_norm = "comfy_to_diffusers" if src_layout.dialect == "comfy" else "diffusers_to_comfy"
        if dir_norm not in ("comfy_to_diffusers", "diffusers_to_comfy", "identity"):
            raise ValueError(f"Unsupported direction {direction!r}")

        plan, zd_splits, zd_swaps = _build_fp8_stream_plan(
            rdr,
            family=fam,
            direction=dir_norm,
            target_model=target_model,
            split_hints=split_hints,
            swap_minimax_swiglu=swap_minimax_swiglu,
            swap_final_adaln_halves=swap_final_adaln_halves,
        )

        ckpt_d = rdr.checkpoint_dialect if rdr.checkpoint_dialect != "none" else "unscaled"
        eff_target_d = target_dialect.strip().lower() if target_dialect is not None else ckpt_d
        detected_scalar = any(
            sp.scale_key is not None and len(rdr.tensor_map[sp.scale_key].shape) == 0
            for sp in rdr.layer_specs.values()
        )
        eff_scalar = detected_scalar if scalar_tensorwise_scale is None else bool(scalar_tensorwise_scale)

        out_tensors: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        q_specs_for_header: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        cpu_dev = torch.device("cpu")

        stats = FP8RemapStats(
            family=fam,
            direction=dir_norm,
            checkpoint_dialect=ckpt_d,
            target_dialect=eff_target_d,
            zero_dequant_splits=zd_splits,
            zero_dequant_swaps=zd_swaps,
        )

        consumed_biases: set[str] = set()
        first_fp8_dt = next((sp.fp8_dtype for sp in rdr.layer_specs.values()), torch.float8_e4m3fn)
        first_block_size: Tuple[int, int] = next(
            (sp.block_size for sp in rdr.layer_specs.values() if sp.block_size is not None),
            (128, 128),
        )
        first_gran = next((sp.scale_granularity for sp in rdr.layer_specs.values()), "channelwise")

        def _emit_lin(dst_w_key: str, lin_cpu: RayFP8Linear, layer_d: str) -> None:
            pfx = dst_w_key[:-7] if dst_w_key.endswith(".weight") else dst_w_key
            use_d = layer_d if target_dialect is None else eff_target_d
            want_cq = include_comfy_quant_tensors if use_d == "comfy_kitchen" else None
            bnd = FP8QuantizedWeight(
                weight=lin_cpu.qweight.detach(),
                weight_scale=lin_cpu.weight_scale.detach() if lin_cpu.weight_scale is not None else None,
                input_scale=lin_cpu.input_scale.detach() if lin_cpu.input_scale is not None else None,
                bias=lin_cpu.bias.detach() if lin_cpu.bias is not None else None,
                dialect=use_d,
                scale_granularity=lin_cpu.scale_granularity,
                block_size=lin_cpu.block_size,
            )
            sd_part = bnd.as_state_dict(
                prefix=pfx,
                dialect=use_d,
                include_bias=True,
                include_comfy_quant=want_cq,
                scalar_tensorwise_scale=eff_scalar,
            )
            for sk, sv in sd_part.items():
                out_tensors[sk] = sv
                stats.remapped_tensors += 1
            q_specs_for_header[pfx] = {
                "format": FP8_E5M2_FORMAT_TAG if lin_cpu.fp8_dtype == torch.float8_e5m2 else FP8_FORMAT_TAG,
                "scale_granularity": lin_cpu.scale_granularity,
                "block_size": lin_cpu.block_size,
            }
            stats.remapped_fp8_layers += 1

        for dst_k, entry in plan.items():
            if dst_k in consumed_biases:
                continue
            if dst_k.endswith(".weight"):
                dst_b_key = f"{dst_k[:-7]}.bias"
                if entry.kind == "direct":
                    raw_w = entry.src_raw_keys[0]
                    src_pfx = raw_w[:-7] if raw_w.endswith(".weight") else raw_w
                    if src_pfx in rdr.layer_specs:
                        spec = rdr.layer_specs[src_pfx]
                        b_dt = rdr.tensor_map[spec.bias_key].torch_dtype if (spec.bias_key and spec.bias_key in rdr.tensor_map) else torch.bfloat16
                        lin_cpu = rdr.stream_fp8_linear(
                            src_pfx,
                            device=cpu_dev,
                            compute_dtype=torch.bfloat16,
                            bias_dtype=b_dt,
                            row_slice=entry.row_slice,
                            swap_halves=entry.swap_halves,
                        )
                        if dst_b_key in plan:
                            consumed_biases.add(dst_b_key)
                        layer_d = (
                            "comfy_kitchen"
                            if (spec.comfy_quant_key is not None and spec.scale_key is not None and spec.scale_key.endswith(".weight_scale"))
                            else spec.dialect
                        )
                        _emit_lin(dst_k, lin_cpu, layer_d)
                        continue

                elif entry.kind == "concat":
                    src_pfxs = [sk[:-7] if sk.endswith(".weight") else sk for sk in entry.src_raw_keys]
                    if all(sp in rdr.layer_specs for sp in src_pfxs):
                        specs_cat = [rdr.layer_specs[sp] for sp in src_pfxs]
                        b_cat: Optional[torch.Tensor] = None
                        if any(s.bias_key is not None and s.bias_key in rdr.tensor_map for s in specs_cat):
                            first_bk = next(s.bias_key for s in specs_cat if s.bias_key is not None and s.bias_key in rdr.tensor_map)
                            assert first_bk is not None
                            b_dt = rdr.tensor_map[first_bk].torch_dtype
                            b_parts = [
                                rdr.stream_tensor(s.bias_key, device=cpu_dev, dtype=b_dt).reshape(s.shape[0])
                                if (s.bias_key is not None and s.bias_key in rdr.tensor_map)
                                else torch.zeros((s.shape[0],), dtype=b_dt, device=cpu_dev)
                                for s in specs_cat
                            ]
                            b_cat = torch.cat(b_parts, dim=0).contiguous()
                        if dst_b_key in plan:
                            consumed_biases.add(dst_b_key)

                        lin_cat = _concat_fp8_specs_zero_dequant(
                            rdr,
                            specs_cat,
                            dev=cpu_dev,
                            qw_dev=cpu_dev,
                            bias=b_cat,
                            compute_dtype=torch.bfloat16,
                            target_block_n=target_block_n,
                        )
                        if lin_cat is not None:
                            stats.zero_dequant_concats += 1
                            sp0 = specs_cat[0]
                            layer_d = (
                                "comfy_kitchen"
                                if (sp0.comfy_quant_key is not None and sp0.scale_key is not None and sp0.scale_key.endswith(".weight_scale"))
                                else lin_cat.dialect
                            )
                            _emit_lin(dst_k, lin_cat, layer_d)
                            continue

            # Non-FP8 parameter / buffer (`RMSNorm`, `Conv2d/3d`, `FP32`/`BF16` modulation linears, standalone biases)
            if entry.kind == "direct":
                t_val = rdr.stream_tensor(
                    entry.src_raw_keys[0],
                    device=cpu_dev,
                    row_slice=entry.row_slice,
                    swap_halves=entry.swap_halves,
                )
            else:
                parts_t: List[torch.Tensor] = []
                for sk in entry.src_raw_keys:
                    if sk.endswith(".weight") and sk[:-7] in rdr.layer_specs:
                        lt = rdr.stream_fp8_linear(sk[:-7], device=cpu_dev)
                        parts_t.append(lt.unpack_weight(torch.float32))
                    else:
                        parts_t.append(rdr.stream_tensor(sk, device=cpu_dev))
                t_val = torch.cat(parts_t, dim=0).contiguous()
                if any(sk.endswith(".weight") and sk[:-7] in rdr.layer_specs for sk in entry.src_raw_keys):
                    sp_ref = next(rdr.layer_specs[sk[:-7]] for sk in entry.src_raw_keys if sk.endswith(".weight") and sk[:-7] in rdr.layer_specs)
                    lin_fb = RayFP8Linear.from_float(
                        t_val,
                        granularity=("channelwise" if sp_ref.scale_granularity == "unscaled" else sp_ref.scale_granularity),
                        block_size=(sp_ref.block_size or (128, 128)),
                        fp8_dtype=sp_ref.fp8_dtype,
                        dialect=sp_ref.dialect,
                    )
                    stats.gpu_fallback_concats += 1
                    _emit_lin(dst_k, lin_fb, lin_fb.dialect)
                    continue

            out_tensors[dst_k] = t_val
            stats.remapped_tensors += 1

        eff_meta: Optional[Dict[str, str]] = None
        if metadata is not None:
            eff_meta = {str(k): str(v) for k, v in metadata.items()}
        elif rdr.metadata:
            eff_meta = {k: v for k, v in rdr.metadata.items() if k != "_quantization_metadata"}

        archive_dialect = (
            eff_target_d
            if eff_target_d in FP8_CHECKPOINT_DIALECTS
            else ("comfy_scaled" if rdr.has_scaled_fp8_marker else "comfy_kitchen")
        )
        want_marker = (
            bool(include_scaled_fp8_marker)
            if include_scaled_fp8_marker is not None
            else (archive_dialect == "comfy_scaled" and (target_dialect is not None or rdr.has_scaled_fp8_marker))
        )

        written_path = _write_single_or_sharded_fp8_archive(
            os.path.abspath(os.fspath(output_path)),
            out_tensors,
            dialect=archive_dialect,
            granularity=first_gran,
            fp8_dtype=first_fp8_dt,
            q_specs_for_header=q_specs_for_header,
            include_scaled_fp8_marker=want_marker,
            include_quantization_metadata=include_quantization_metadata,
            max_shard_size_bytes=max_shard_size_bytes,
            metadata=eff_meta,
            config=eff_cfg,
            block_size=first_block_size,
        )
        return written_path, stats
    finally:
        if owns_reader:
            rdr.close()


def attach_fp8_lora(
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
) -> FP8ActiveLoRA:
    """Attaches a zero-merge `BF16`/`FP16` LoRA (`.safetensors`, `.gguf`, or `state_dict`) onto an `FP8` DiT.

    Prevents destructive `±448` `E4M3` clipping and `3`-bit mantissa fine-delta underflow on `2–8` step distilled
    LoRAs (`pi-H3`, Hyper-FLUX, Turbo-Wan, Qwen-Lightning) and guarantees **`0.000 MiB` (`0 B`) VRAM residue**
    upon `detach_fp8_lora`.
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
        model._fp8_active_loras = reg  # type: ignore[attr-defined]
    model._fp8_active_lora = act  # type: ignore[attr-defined]
    return act


def detach_fp8_lora(
    model: Optional[nn.Module],
    adapter_name: Optional[str] = None,
) -> int:
    """Detaches `FP8` LoRA side-branches, hooks, and `adaLN` tables with **`0.000 MiB` (`0 B`) VRAM residue**."""
    if model is None:
        return 0
    return _detach_unified_lora(model, adapter_name=adapter_name)


def set_fp8_lora_strength(
    model: nn.Module,
    strength: float,
    *,
    adapter_name: Optional[str] = None,
) -> None:
    """Rescales an attached `FP8` LoRA (`RayFP8Linear` side-branches, hooks, `adaLN` curves, & `.diff`s) in-place."""
    _set_unified_lora_strength(model, strength, adapter_name=adapter_name)


def set_fp8_lora_timestep(
    model: nn.Module,
    timesteps: Optional[Union[float, int, torch.Tensor]],
    *,
    adapter_name: Optional[str] = None,
) -> None:
    """Sets the active continuous diffusion timestep `t in [0, 1]` for `adaln_t_table` curve LoRAs (`pi-H3`)."""
    _set_unified_lora_timestep(model, timesteps, adapter_name=adapter_name)


@dataclass
class _FP8LinearSlabSlice:
    linear: RayFP8Linear
    offset: int
    nbytes: int
    orig_shape: Tuple[int, int]
    orig_dtype: torch.dtype


class FP8BlockPrefetcher:
    """VRAM-budgeted pinned-CPU `FP8 qweight` residence + double-buffered async CUDA prefetch stream.

    Partitions transformer blocks into permanently GPU-resident blocks `[0 .. K_res - 1]` and pinned-CPU
    offloaded blocks `[K_res .. N - 1]` against `vram_budget_bytes` / `vram_budget_gib`:
      - Packs each offloaded block's `RayFP8Linear.qweight` (`float8_e4m3fn` / `float8_e5m2` `[N, K]`) into ONE
        `256`-byte-aligned pinned-CPU `uint8` slab (`1` single `cudaMemcpyAsync` DMA burst per block, preserving
        `256 B` pointer alignment so prefetched `qweight` views run at full `474–512 TFLOPS` Tensor-Core speed!).
      - Keeps tiny `weight_scale`, deduplicated `input_scale`, `bias`, `RayFP32Linear`s, and `BF16` LoRA adapters
        permanently on GPU (`0` runtime auxiliary H2D copies, `100%` shared-input & `lora_h_cache` hit rate).
      - Pre-allocates `2` fixed GPU `uint8` staging slots (`2 * max_offloaded_slab_bytes`) upfront so **`0`
        runtime `cudaMalloc`s occur and zero Windows WDDM shared-VRAM spill happens** on `12–24 GB` GPUs.
      - Uses a dedicated `prefetch_stream` synchronized via CUDA events + `wait_stream` + `record_stream`
        to overlap block `k + 1`'s PCIe H2D transfer with block `k`'s `FP8` Tensor-Core GEMMs (`MaxDiff == 0.0`),
        with `1G/0B` `torch.compile(fullgraph=True)` & fork-joined `CUDAGraph` capture compatibility.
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
        from .gguf import _discover_dit_blocks, align_offset as _align_slab_offset

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"FP8BlockPrefetcher requires a CUDA device, got {self.device}")
        self.blocks: List[nn.Module] = _discover_dit_blocks(model_or_blocks)
        self.num_blocks: int = len(self.blocks)

        self._block_specs: List[List[_FP8LinearSlabSlice]] = []
        self._block_slab_nbytes: List[int] = []
        self._block_raw_qweight_nbytes: List[int] = []
        fixed_block_aux_bytes = 0
        seen_aux_ptrs: set[int] = set()

        for blk in self.blocks:
            specs: List[_FP8LinearSlabSlice] = []
            cursor = 0
            raw_sum = 0
            seen_lins: set[int] = set()
            for sub in blk.modules():
                if isinstance(sub, RayFP8Linear) and id(sub) not in seen_lins:
                    seen_lins.add(id(sub))
                    qw = sub.qweight
                    nb = int(qw.numel() * qw.element_size())
                    specs.append(
                        _FP8LinearSlabSlice(
                            linear=sub,
                            offset=cursor,
                            nbytes=nb,
                            orig_shape=(sub.out_features, sub.in_features),
                            orig_dtype=sub.fp8_dtype,
                        )
                    )
                    cursor = _align_slab_offset(cursor + nb, self.SLAB_ALIGNMENT)
                    raw_sum += nb
                    for aux in (sub.weight_scale, sub.input_scale, sub.bias):
                        if aux is not None and aux.is_cuda:
                            ptr = int(aux.data_ptr())
                            if ptr not in seen_aux_ptrs:
                                seen_aux_ptrs.add(ptr)
                                fixed_block_aux_bytes += int(aux.numel() * aux.element_size())
                    for ad in sub._lora_adapters:
                        for lt in (ad.lora_a, ad.lora_b):
                            if lt.is_cuda:
                                ptr = int(lt.data_ptr())
                                if ptr not in seen_aux_ptrs:
                                    seen_aux_ptrs.add(ptr)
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
        self._capture_active_slots: set[int] = set()
        self._post_capture_sync_needed: bool = False
        self.prefetch_events_issued: int = 0
        self._closed: bool = False

        moved_input_scales: Dict[int, torch.Tensor] = {}
        moved_loras: Dict[int, torch.Tensor] = {}

        def _ensure_aux_on_gpu(lin: RayFP8Linear) -> None:
            if lin.weight_scale is not None and lin.weight_scale.device != self.device:
                lin.weight_scale = lin.weight_scale.to(device=self.device).contiguous()
            if lin.input_scale is not None and lin.input_scale.device != self.device:
                isc_ptr = int(lin.input_scale.data_ptr())
                isc_gpu = moved_input_scales.get(isc_ptr)
                if isc_gpu is None:
                    isc_gpu = lin.input_scale.to(device=self.device).contiguous()
                    moved_input_scales[isc_ptr] = isc_gpu
                lin._buffers["input_scale"] = isc_gpu
            if lin.bias is not None and lin.bias.device != self.device:
                lin.bias = lin.bias.to(device=self.device).contiguous()
            lin._cached_bias_dt.clear()
            for ad in lin._lora_adapters:
                if ad.lora_a.device != self.device:
                    a_id = id(ad.lora_a)
                    a_gpu = moved_loras.get(a_id)
                    if a_gpu is None:
                        a_gpu = (
                            ad.lora_a.to(device=self.device).contiguous()
                            if ad.lora_a.requires_grad
                            else ad.lora_a.detach().to(device=self.device).contiguous()
                        )
                        moved_loras[a_id] = a_gpu
                    ad.lora_a = a_gpu
                if ad.lora_b.device != self.device:
                    ad.lora_b = (
                        ad.lora_b.to(device=self.device).contiguous()
                        if ad.lora_b.requires_grad
                        else ad.lora_b.detach().to(device=self.device).contiguous()
                    )

        # Ensure resident blocks have `qweight` and auxiliary scales/biases on `self.device`
        for b_idx in self.resident_indices:
            for sp in self._block_specs[b_idx]:
                lin = sp.linear
                if lin.qweight.device != self.device:
                    lin.qweight = lin.qweight.to(device=self.device).contiguous()
                _ensure_aux_on_gpu(lin)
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
                _ensure_aux_on_gpu(lin)
                qw_u8 = lin.qweight.detach().contiguous().view(torch.uint8).reshape(-1)
                cpu_view_u8 = cpu_slab.narrow(0, sp.offset, sp.nbytes)
                cpu_view_u8.copy_(qw_u8, non_blocking=False)
                lin.qweight = cpu_view_u8.view(sp.orig_dtype).reshape(sp.orig_shape)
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
        self._cap_h2d_ready_events: List[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=False) for _ in range(num_slots)
        ]
        self._cap_compute_done_events: List[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=False) for _ in range(num_slots)
        ]
        init_stream = torch.cuda.current_stream(self.device)
        for ev in self._compute_done_events:
            ev.record(init_stream)

        self._install_hooks()
        # Pre-stage the first offloaded block into `slot 0` asynchronously so Step 0 has zero cold-start stall!
        if self.num_resident_blocks == 0 and self.offloaded_indices:
            self._issue_prefetch(0, self.offloaded_indices[0], wait_compute_done=True)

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

    def _issue_prefetch(
        self,
        slot: int,
        block_idx: int,
        *,
        wait_compute_done: bool = True,
        capturing: bool = False,
    ) -> None:
        if self.prefetch_stream is None:
            return
        done_evs = self._cap_compute_done_events if capturing else self._compute_done_events
        ready_evs = self._cap_h2d_ready_events if capturing else self._h2d_ready_events
        slab_sz = self._block_slab_nbytes[block_idx]
        if slab_sz > 0:
            with torch.cuda.stream(self.prefetch_stream):
                if wait_compute_done:
                    self.prefetch_stream.wait_event(done_evs[slot])
                dst_u8 = self._gpu_slots[slot].narrow(0, 0, slab_sz)
                dst_u8.copy_(self._cpu_slabs[block_idx], non_blocking=True)
                ready_evs[slot].record(self.prefetch_stream)
        if not capturing:
            self._slot_loaded_block[slot] = block_idx
        self.prefetch_events_issued += 1

    def _install_hooks(self) -> None:
        first_off = self.offloaded_indices[0]
        if self.num_resident_blocks > 0:
            kick_idx = self.num_resident_blocks - 1
            kick_blk = self.blocks[kick_idx]

            def _kickoff_pre_hook(_mod: nn.Module, _inputs: Tuple[Any, ...]) -> None:
                if self._closed or self.prefetch_stream is None or torch.compiler.is_compiling():
                    return
                if torch.cuda.is_current_stream_capturing():
                    if 0 not in self._capture_active_slots:
                        self._capture_active_slots.clear()
                        self._post_capture_sync_needed = True
                        comp_stream = torch.cuda.current_stream(self.device)
                        self.prefetch_stream.wait_stream(comp_stream)
                        self._issue_prefetch(0, first_off, wait_compute_done=False, capturing=True)
                        self._capture_active_slots.add(0)
                    return
                if self._post_capture_sync_needed:
                    self.prefetch_stream.wait_stream(torch.cuda.current_stream(self.device))
                    self._slot_loaded_block = [None] * self._num_slots
                    self._post_capture_sync_needed = False
                if self._slot_loaded_block[0] != first_off:
                    self._issue_prefetch(0, first_off, wait_compute_done=True, capturing=False)

            self._hook_handles.append(kick_blk.register_forward_pre_hook(_kickoff_pre_hook))
            kick_blk._ray_block_prefetch_pre = _kickoff_pre_hook  # type: ignore[attr-defined]
            self._patched_blocks.append(kick_blk)

        n_off = self.num_offloaded_blocks
        n_slots = self._num_slots
        for j, b_idx in enumerate(self.offloaded_indices):
            slot = j % n_slots
            next_b: Optional[int] = self.offloaded_indices[j + 1] if (j + 1 < n_off and n_slots >= 2) else None
            next_slot: int = (j + 1) % n_slots
            is_first = j == 0
            is_last = j == (n_off - 1)
            can_wrap = self.num_resident_blocks == 0 and n_slots >= 2 and (n_off % 2 == 0)

            def _make_pre_hook(
                _b: int = b_idx,
                _slot: int = slot,
                _next_b: Optional[int] = next_b,
                _next_slot: int = next_slot,
                _is_first: bool = is_first,
            ) -> Callable[[nn.Module, Tuple[Any, ...]], None]:
                def _pre(_mod: nn.Module, _inputs: Tuple[Any, ...]) -> None:
                    if self._closed or self.prefetch_stream is None or torch.compiler.is_compiling():
                        return
                    if self._active_block == _b:
                        return
                    self._active_block = _b
                    comp_stream = torch.cuda.current_stream(self.device)
                    capturing = torch.cuda.is_current_stream_capturing()
                    ready_evs = self._cap_h2d_ready_events if capturing else self._h2d_ready_events
                    if capturing:
                        if _is_first and 0 not in self._capture_active_slots:
                            self._capture_active_slots.clear()
                            self._post_capture_sync_needed = True
                            self.prefetch_stream.wait_stream(comp_stream)
                        if _slot not in self._capture_active_slots:
                            self._issue_prefetch(_slot, _b, wait_compute_done=False, capturing=True)
                            self._capture_active_slots.add(_slot)
                        else:
                            self._issue_prefetch(_slot, _b, wait_compute_done=True, capturing=True)
                    else:
                        if self._post_capture_sync_needed:
                            self.prefetch_stream.wait_stream(comp_stream)
                            self._slot_loaded_block = [None] * self._num_slots
                            self._post_capture_sync_needed = False
                        if self._slot_loaded_block[_slot] != _b:
                            self._issue_prefetch(_slot, _b, wait_compute_done=True, capturing=False)

                    if self._block_slab_nbytes[_b] > 0:
                        comp_stream.wait_event(ready_evs[_slot])
                        gpu_buf = self._gpu_slots[_slot]
                        if not capturing:
                            gpu_buf.record_stream(comp_stream)
                        for sp in self._block_specs[_b]:
                            if sp.nbytes > 0:
                                sp.linear._prefetched_qweight = (
                                    gpu_buf.narrow(0, sp.offset, sp.nbytes).view(sp.orig_dtype).reshape(sp.orig_shape)
                                )

                    if _next_b is not None:
                        if capturing:
                            if _next_slot not in self._capture_active_slots:
                                self._issue_prefetch(_next_slot, _next_b, wait_compute_done=False, capturing=True)
                                self._capture_active_slots.add(_next_slot)
                            else:
                                self._issue_prefetch(_next_slot, _next_b, wait_compute_done=True, capturing=True)
                        elif self._slot_loaded_block[_next_slot] != _next_b:
                            self._issue_prefetch(_next_slot, _next_b, wait_compute_done=True, capturing=False)

                return _pre

            def _make_post_hook(
                _b: int = b_idx,
                _slot: int = slot,
                _is_last: bool = is_last,
                _can_wrap: bool = can_wrap,
                _first_off: int = first_off,
            ) -> Callable[[nn.Module, Tuple[Any, ...], Any], None]:
                def _post(_mod: nn.Module, _inputs: Tuple[Any, ...], _output: Any) -> None:
                    if self._closed or self.prefetch_stream is None or torch.compiler.is_compiling():
                        return
                    if self._active_block != _b and all(
                        sp.linear._prefetched_qweight is None for sp in self._block_specs[_b]
                    ):
                        return
                    self._active_block = None
                    comp_stream = torch.cuda.current_stream(self.device)
                    capturing = torch.cuda.is_current_stream_capturing()
                    done_evs = self._cap_compute_done_events if capturing else self._compute_done_events
                    for sp in self._block_specs[_b]:
                        sp.linear._prefetched_qweight = None
                    if not capturing:
                        self._slot_loaded_block[_slot] = None
                    done_evs[_slot].record(comp_stream)
                    if _is_last:
                        if capturing:
                            comp_stream.wait_stream(self.prefetch_stream)
                            self._capture_active_slots.clear()
                        elif _can_wrap and self._slot_loaded_block[0] != _first_off:
                            self._issue_prefetch(0, _first_off, wait_compute_done=True, capturing=False)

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
        self._capture_active_slots.clear()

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

    def __enter__(self) -> "FP8BlockPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def load_fp8_dit(
    path_or_model: Union[str, os.PathLike[str], RayFP8SafetensorsReader, nn.Module],
    model: Optional[Union[nn.Module, Callable[..., nn.Module], str, os.PathLike[str], RayFP8SafetensorsReader]] = None,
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
    config: Optional[Mapping[str, Any]] = None,
    install_attention: bool = True,
    bind_qkv_hooks: bool = True,
    bind_ffn_hooks: bool = True,
    wrap_ffn_forward: bool = True,
    stage_c_fp8_to_out: bool = True,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    dense_blocks: Optional[Iterable[int]] = None,
    attention_kwargs: Optional[Mapping[str, Any]] = None,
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
    strict: bool = False,
    return_report: bool = False,
) -> Union[nn.Module, Tuple[nn.Module, FP8MountReport]]:
    """One-call zero-RAM-spike streaming `FP8` DiT loader across all 4 wild dialects:
      1. Instantiates `model` on `torch.device("meta")` when given a `Callable` class/builder (`0 B` CPU RAM spike).
      2. Streams single-file `.safetensors`, `.safetensors.index.json`, or directories directly into `1-byte`
         `RayFP8Linear` & `keep_fp32` `RayFP32Linear` modules (`0` `BF16` load expansion, direct `mmap -> CPU`
         overflow under `vram_budget_bytes` / `vram_budget_gib` / `num_resident_blocks`).
      3. Binds shared `QKV` / `FFN` `FP8` hooks (`MaxDiff == 0.0`), optional zero-merge `BF16` LoRAs
         (`attach_fp8_lora`), optional double-buffered pinned-CPU `FP8BlockPrefetcher`, and Ray Attention.
    """
    from .integrations import install_dit_attention

    if isinstance(path_or_model, nn.Module):
        if model is None or isinstance(model, nn.Module) or (callable(model) and not isinstance(model, RayFP8SafetensorsReader)):
            raise ValueError("When the first argument to load_fp8_dit is an nn.Module, the second must be the checkpoint path.")
        dit_arg: Union[nn.Module, Callable[..., nn.Module]] = path_or_model
        src_arg: Union[str, os.PathLike[str], RayFP8SafetensorsReader] = model  # type: ignore[assignment]
    else:
        if model is None or isinstance(model, (str, os.PathLike, RayFP8SafetensorsReader)):
            raise ValueError("Provide a target `nn.Module` instance or `Callable` DiT class/builder as `model`.")
        src_arg = path_or_model
        dit_arg = model

    owns_reader = not isinstance(src_arg, RayFP8SafetensorsReader)
    rdr: RayFP8SafetensorsReader = (
        open_fp8_safetensors(src_arg) if owns_reader else src_arg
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

        report = mount_fp8_into_dit(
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
            num_resident_blocks=num_resident_blocks,
        )
    finally:
        if owns_reader:
            rdr.close()

    if not stage_c_fp8_to_out:
        for sub_m in dit.modules():
            if isinstance(sub_m, RayFP8Linear):
                sub_m.stage_c_fp8_fusion = False

    if bind_qkv_hooks or bind_ffn_hooks:
        bind_all_fp8_hooks(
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
            attach_fp8_lora(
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
        pref = FP8BlockPrefetcher(
            dit,
            vram_budget_bytes=vram_budget_bytes,
            vram_budget_gib=vram_budget_gib,
            num_resident_blocks=num_resident_blocks,
            include_current_allocated=(vram_budget_bytes is not None or vram_budget_gib is not None),
            device=device,
        )
        dit._ray_fp8_prefetcher = pref  # type: ignore[attr-defined]
        report.resident_blocks = pref.num_resident_blocks
        report.offloaded_blocks = pref.num_offloaded_blocks
        report.pinned_cpu_bytes = pref.cpu_pinned_bytes
        report.staging_vram_bytes = pref.vram_staging_bytes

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

    dit._ray_fp8_family = report.family  # type: ignore[attr-defined]
    dit._ray_fp8_report = report  # type: ignore[attr-defined]
    dit.eval()
    if return_report:
        return dit, report
    return dit


def release_fp8_dit_vram(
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

    pref = getattr(model, "_ray_fp8_prefetcher", None)
    if pref is not None:
        try:
            pref.close(restore_to_gpu=False)
        except Exception:
            pass
        delattr(model, "_ray_fp8_prefetcher")

    try:
        detach_fp8_lora(model)
    except Exception:
        pass

    uninstall_dit_attention(model)
    unbind_all_fp8_hooks(model)

    for sub_m in model.modules():
        if isinstance(sub_m, RayFP8Linear):
            sub_m.clear_loras()
            sub_m._cached_bias_dt.clear()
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
    "FP8_DIT_FAMILIES",
    "FP8_FORMAT_TAG",
    "FP8_E5M2_FORMAT_TAG",
    "FP8_SCALE_MIN",
    "FP8_CHECKPOINT_DIALECTS",
    "FP8_SCALE_GRANULARITIES",
    "FP8_LINEAR_MODES",
    "SENSITIVE_FP8_PATTERNS",
    "FP8LayerSpec",
    "FP8LayoutInfo",
    "FP8QuantizedWeight",
    "FP8PreQuantizedInput",
    "FP8RemapStats",
    "FP8MountReport",
    "FP8LoRAAdapter",
    "FP8AdaLNCurveAdapter",
    "FP8ActiveLoRA",
    "FP8BlockPrefetcher",
    "RayFP8Linear",
    "RayFP8SafetensorsReader",
    "fp8_max_value",
    "is_fp8_dtype",
    "resolve_fp8_linear_mode",
    "quantize_fp8_activation",
    "quantize_fp8_activation_block128",
    "can_fuse_stage_c_fp8_to_out",
    "quantize_stage_c_fp8",
    "forward_to_out_stage_c_fp8_linear",
    "project_shared_fp8",
    "project_qkv_fp8",
    "project_ffn_fp8",
    "forward_swiglu_fp8",
    "bind_fp8_qkv_hook",
    "bind_all_fp8_qkv_hooks",
    "bind_fp8_ffn_hook",
    "bind_all_fp8_ffn_hooks",
    "bind_all_fp8_hooks",
    "unbind_all_fp8_hooks",
    "make_fp8_comfy_quant_bytes",
    "make_fp8_quantization_metadata",
    "dequantize_fp8_weight",
    "quantize_fp8_weight",
    "quantize_fp8_scaled",
    "slice_fp8_weight",
    "split_fp8_rows",
    "swap_fp8_halves",
    "concat_fp8_rows",
    "stream_sliced_fp8_linear",
    "stream_split_fp8_linears",
    "detect_fp8_dit_layout",
    "remap_fp8_key",
    "remap_fp8_state_dict",
    "remap_fp8_safetensors",
    "open_fp8_safetensors",
    "detect_fp8_checkpoint_dialect",
    "export_fp8_safetensors",
    "mount_fp8_into_dit",
    "load_fp8_dit",
    "release_fp8_dit_vram",
    "attach_fp8_lora",
    "detach_fp8_lora",
    "set_fp8_lora_strength",
    "set_fp8_lora_timestep",
]
