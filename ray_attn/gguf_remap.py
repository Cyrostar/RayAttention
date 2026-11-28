"""
Bidirectional `ComfyUI-GGUF` (`city96` / Native BFL / Official Repo) <-> `Diffusers` Key Remapper
& Zero-Dequantization `uint8` Super-Block Row Slicing (`ray_attn/gguf_remap.py`).

Uses strictly Python `stdlib` + `torch` + `.gguf` (`0` external `gguf`, `numpy`, `safetensors`, or `diffusers` deps):
  1. Auto-detects DiT architecture family (`flux`, `flux2`, `sd3`, `wan`, `hunyuan_video`, `minimax_h3`,
     `ltxv`, `zimage`, `cogvideox`, `qwen_image`, `krea`, `moss`) and naming dialect (`"comfy"` vs `"diffusers"`).
  2. Performs **lossless zero-dequantization `uint8` byte-slice splitting** (and reverse concatenation /
     SwiGLU half-swapping) of fused `qkv`, `linear1`, and `gate_up` / `fc1` GGUF tensors along `dim=0`
     whenever `in_features % 256 == 0` (each output row spans an exact integer number of `256`-element
     super-blocks / `32`-element blocks), falling back to a single one-time GPU unpack-and-slice pass
     only when `in_features % 256 != 0` (e.g. `SD 3.5-Large` `2432` or `CogVideoX-2B` `1920`).
  3. Streams and mounts GGUF checkpoints directly onto split `Diffusers` or fused `ComfyUI` / custom DiT
     `nn.Module` hierarchies in-place as `RayGGUFLinear` layers with `keep_fp32` norm/modulation retention.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from .gguf import (
    FP8_E4M3_MAX,
    GGML_QUANT_SIZES,
    GGMLQuantizationType,
    GGUF_QTYPE_F8_E4M3,
    GGUFCompressedTensor,
    GGUFTensorInfo,
    QK_K,
    RayGGUFLinear,
    RayGGUFReader,
    dequantize_gguf_tensor,
    extract_gguf_row_amax,
    ggml_is_quantized,
    ggml_quant_block_info,
    open_gguf,
    should_keep_fp32_parameter,
)

GGUF_DIT_FAMILIES: Tuple[str, ...] = (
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

_TORCH_DTYPE_TO_PLAIN_QTYPE: Dict[torch.dtype, Union[int, GGMLQuantizationType]] = {
    torch.float32: GGMLQuantizationType.F32,
    torch.float16: GGMLQuantizationType.F16,
    torch.bfloat16: GGMLQuantizationType.BF16,
    torch.float64: GGMLQuantizationType.F64,
    torch.float8_e4m3fn: GGUF_QTYPE_F8_E4M3,
    torch.int8: GGMLQuantizationType.I8,
    torch.int16: GGMLQuantizationType.I16,
    torch.int32: GGMLQuantizationType.I32,
    torch.int64: GGMLQuantizationType.I64,
}


# ==============================================================================
# 1. Zero-Dequantization `uint8` Super-Block Row Slicing & Concatenation Engine
# ==============================================================================


def can_byte_slice_gguf_rows(
    in_features: int,
    qtype: Union[int, GGMLQuantizationType],
    *,
    out_features: Optional[int] = None,
    total_bytes: Optional[int] = None,
    require_256_multiple: bool = True,
) -> bool:
    """Returns `True` iff a 2D `[out_features, in_features]` GGUF weight can be losslessly byte-sliced along `dim=0`.

    For block-quantized formats (`Q4_K`, `Q6_K`, `Q8_0`, `IQ*`, `TQ*`, `MXFP4`/`NVFP4`), when
    `in_features % 256 == 0` (`QK_K = 256`), every output row spans an exact integer number of
    `256`-element super-blocks (and `32`-element legacy blocks) with zero cross-row block straddling.
    """
    in_f = int(in_features)
    if in_f <= 0:
        return False
    qt_int = int(qtype)
    if qt_int == GGUF_QTYPE_F8_E4M3:
        if out_features is not None and total_bytes is not None:
            return int(total_bytes) == int(out_features) * in_f
        return True
    if not ggml_is_quantized(qt_int):
        _, elem_sz = ggml_quant_block_info(qt_int)
        if out_features is not None and total_bytes is not None:
            return int(total_bytes) == int(out_features) * in_f * elem_sz
        return True

    blk_sz, type_sz = ggml_quant_block_info(qt_int)
    align_req = QK_K if require_256_multiple else blk_sz
    if (in_f % align_req) != 0 or (in_f % blk_sz) != 0:
        return False
    row_nbytes = (in_f // blk_sz) * type_sz
    if out_features is not None and total_bytes is not None:
        if qt_int == int(GGMLQuantizationType.Q8_1):
            n_blks = int(out_features) * (in_f // blk_sz)
            return int(total_bytes) in (n_blks * 36, n_blks * 40)
        return int(total_bytes) == int(out_features) * row_nbytes
    return True


def gguf_row_nbytes(
    in_features: int,
    qtype: Union[int, GGMLQuantizationType],
    *,
    out_features: Optional[int] = None,
    total_bytes: Optional[int] = None,
) -> int:
    """Computes exact byte stride per output row (`dim=0`) when row-aligned."""
    in_f = int(in_features)
    qt_int = int(qtype)
    if qt_int == GGUF_QTYPE_F8_E4M3:
        return in_f
    blk_sz, type_sz = ggml_quant_block_info(qt_int)
    if qt_int == int(GGMLQuantizationType.Q8_1) and out_features is not None and total_bytes is not None:
        n_blks = int(out_features) * (in_f // blk_sz)
        if n_blks > 0 and int(total_bytes) == n_blks * 36:
            type_sz = 36
    return (in_f // blk_sz) * type_sz


def _dense_slice_to_compressed(
    w_sub: torch.Tensor,
    name: str,
) -> GGUFCompressedTensor:
    w_contig = w_sub.contiguous()
    plain_qt = _TORCH_DTYPE_TO_PLAIN_QTYPE.get(w_contig.dtype, GGMLQuantizationType.BF16)
    r_amax: Optional[torch.Tensor] = None
    inv_s: Optional[torch.Tensor] = None
    if w_contig.is_cuda and w_contig.ndim >= 2 and w_contig.numel() > 0:
        r_amax = w_contig.detach().float().abs().amax(dim=-1).clamp(min=1e-12).contiguous()
        inv_s = (FP8_E4M3_MAX / r_amax).contiguous()
    return GGUFCompressedTensor(
        name=name,
        qweight=w_contig,
        qtype=plain_qt,  # type: ignore[arg-type]
        shape=tuple(int(d) for d in w_contig.shape),
        row_amax=r_amax,
        inv_row_scale=inv_s,
    )


def split_gguf_compressed_rows(
    comp: GGUFCompressedTensor,
    split_sizes: Sequence[int],
    *,
    names: Optional[Sequence[str]] = None,
    fallback_dtype: torch.dtype = torch.bfloat16,
    require_256_multiple: bool = True,
    copy_bytes: bool = False,
) -> Tuple[List[GGUFCompressedTensor], bool]:
    """Splits a 2D `GGUFCompressedTensor` along `dim=0` (`sum(split_sizes) == out_features`).

    Returns `(parts, is_zero_dequant)`:
      - `is_zero_dequant == True`: pure `uint8` byte slicing (`0` kernel launches, `0` precision loss,
        `MaxDiff = 0.0` vs reference unpack, keeping compressed GGUF super-blocks in VRAM).
      - `is_zero_dequant == False`: `in_features % 256 != 0` fallback — unpacks `comp` ONCE on GPU and
        slices into `fallback_dtype` sub-tensors.
    """
    if len(comp.shape) != 2:
        raise ValueError(f"split_gguf_compressed_rows expects 2D tensor, got shape={comp.shape} for {comp.name!r}")
    out_f, in_f = int(comp.shape[0]), int(comp.shape[1])
    sizes = [int(s) for s in split_sizes]
    if sum(sizes) != out_f or any(s < 0 for s in sizes):
        raise ValueError(f"split_sizes={sizes} (sum={sum(sizes)}) != out_features={out_f} for {comp.name!r}")
    part_names = (
        [str(n) for n in names]
        if names is not None
        else [f"{comp.name}.part{idx}" for idx in range(len(sizes))]
    )
    if len(part_names) != len(sizes):
        raise ValueError(f"Expected {len(sizes)} names, got {len(part_names)}")

    total_b = int(comp.qweight.numel() * comp.qweight.element_size())
    if can_byte_slice_gguf_rows(
        in_f, comp.qtype, out_features=out_f, total_bytes=total_b, require_256_multiple=require_256_multiple
    ):
        qt_int = int(comp.qtype)
        parts: List[GGUFCompressedTensor] = []
        row_cur = 0
        if qt_int != GGUF_QTYPE_F8_E4M3 and ggml_is_quantized(qt_int):
            row_b = gguf_row_nbytes(in_f, qt_int, out_features=out_f, total_bytes=total_b)
            flat_u8 = comp.qweight.contiguous().view(torch.uint8).reshape(out_f, row_b)
            for sz, nm in zip(sizes, part_names):
                r0, r1 = row_cur, row_cur + sz
                row_cur = r1
                sub_qw = flat_u8[r0:r1].contiguous() if copy_bytes else flat_u8[r0:r1]
                sub_amax = comp.row_amax[r0:r1].contiguous() if (comp.row_amax is not None and copy_bytes) else (
                    comp.row_amax[r0:r1] if comp.row_amax is not None else None
                )
                sub_inv = (
                    comp.inv_row_scale[r0:r1].contiguous()
                    if (comp.inv_row_scale is not None and copy_bytes)
                    else (comp.inv_row_scale[r0:r1] if comp.inv_row_scale is not None else None)
                )
                parts.append(
                    GGUFCompressedTensor(
                        name=nm,
                        qweight=sub_qw,
                        qtype=comp.qtype,
                        shape=(sz, in_f),
                        row_amax=sub_amax,
                        inv_row_scale=sub_inv,
                    )
                )
        else:
            # Plain 2D tensor (`F32`, `F16`, `BF16`, `F8_E4M3`, `I8..I64`)
            elem_sz = 1 if qt_int == GGUF_QTYPE_F8_E4M3 else ggml_quant_block_info(qt_int)[1]
            if comp.qweight.dtype == torch.uint8 and elem_sz > 1:
                row_b = in_f * elem_sz
                flat_2d = comp.qweight.contiguous().reshape(out_f, row_b)
            else:
                flat_2d = comp.qweight.reshape(out_f, in_f)
            for sz, nm in zip(sizes, part_names):
                r0, r1 = row_cur, row_cur + sz
                row_cur = r1
                sub_qw = flat_2d[r0:r1].contiguous() if copy_bytes else flat_2d[r0:r1]
                sub_amax = comp.row_amax[r0:r1] if comp.row_amax is not None else None
                sub_inv = comp.inv_row_scale[r0:r1] if comp.inv_row_scale is not None else None
                parts.append(
                    GGUFCompressedTensor(
                        name=nm,
                        qweight=sub_qw,
                        qtype=comp.qtype,
                        shape=(sz, in_f),
                        row_amax=sub_amax,
                        inv_row_scale=sub_inv,
                    )
                )
        return parts, True

    # Fallback path (`in_features % 256 != 0` or straddling super-blocks): ONE GPU unpack, then slice!
    qw_cuda = comp.qweight if comp.qweight.is_cuda else comp.qweight.to(device="cuda")
    w_dense = dequantize_gguf_tensor(qw_cuda, comp.qtype, (out_f, in_f), out_dtype=fallback_dtype)
    if not comp.qweight.is_cuda:
        w_dense = w_dense.to(device=comp.qweight.device)
    out_parts: List[GGUFCompressedTensor] = []
    row_cur = 0
    for sz, nm in zip(sizes, part_names):
        r0, r1 = row_cur, row_cur + sz
        row_cur = r1
        out_parts.append(_dense_slice_to_compressed(w_dense[r0:r1, :], nm))
    del w_dense
    return out_parts, False


def slice_gguf_compressed_rows(
    comp: GGUFCompressedTensor,
    row_start: int,
    row_end: int,
    *,
    new_name: Optional[str] = None,
    fallback_dtype: torch.dtype = torch.bfloat16,
    require_256_multiple: bool = True,
    copy_bytes: bool = False,
) -> Tuple[GGUFCompressedTensor, bool]:
    """Extracts a single `[row_start : row_end]` `dim=0` row slice from `comp`."""
    if len(comp.shape) != 2:
        raise ValueError(f"Expected 2D GGUFCompressedTensor, got shape={comp.shape}")
    out_f = int(comp.shape[0])
    r0, r1 = int(row_start), int(row_end)
    if r0 < 0 or r1 < r0 or r1 > out_f:
        raise ValueError(f"Invalid row slice ({r0}, {r1}) for shape {comp.shape}")
    nm = new_name if new_name is not None else f"{comp.name}[{r0}:{r1}]"
    if r0 == 0 and r1 == out_f:
        parts, ok = split_gguf_compressed_rows(
            comp, [out_f], names=[nm], fallback_dtype=fallback_dtype, require_256_multiple=require_256_multiple, copy_bytes=copy_bytes
        )
        return parts[0], ok
    split_sz = [r0, r1 - r0, out_f - r1]
    parts, ok = split_gguf_compressed_rows(
        comp,
        split_sz,
        names=["_head", nm, "_tail"],
        fallback_dtype=fallback_dtype,
        require_256_multiple=require_256_multiple,
        copy_bytes=copy_bytes,
    )
    return parts[1], ok


def swap_gguf_compressed_halves(
    comp: GGUFCompressedTensor,
    *,
    new_name: Optional[str] = None,
    fallback_dtype: torch.dtype = torch.bfloat16,
    require_256_multiple: bool = True,
) -> Tuple[GGUFCompressedTensor, bool]:
    """Swaps `[0 : N//2]` and `[N//2 : N]` along `dim=0` (`[gate; val] <-> [val; gate]` or `[shift; scale]`)
    using lossless zero-dequantization `uint8` row concatenation whenever `in_features % 256 == 0`."""
    out_f = int(comp.shape[0])
    if out_f % 2 != 0:
        raise ValueError(f"Cannot half-swap odd out_features={out_f} on {comp.name!r}")
    half = out_f // 2
    nm = new_name if new_name is not None else comp.name
    parts, ok_split = split_gguf_compressed_rows(
        comp, [half, half], names=["_h0", "_h1"], fallback_dtype=fallback_dtype, require_256_multiple=require_256_multiple
    )
    fused, ok_cat = concat_gguf_compressed_rows([parts[1], parts[0]], name=nm, fallback_dtype=fallback_dtype, require_256_multiple=require_256_multiple)
    return fused, (ok_split and ok_cat)


def concat_gguf_compressed_rows(
    parts: Sequence[GGUFCompressedTensor],
    *,
    name: str = "",
    fallback_dtype: torch.dtype = torch.bfloat16,
    require_256_multiple: bool = True,
) -> Tuple[GGUFCompressedTensor, bool]:
    """Concatenates multiple 2D `GGUFCompressedTensor`s along `dim=0` (`Diffusers -> ComfyUI` fusion).

    Uses lossless zero-dequantization `uint8` concatenation whenever all `parts` share the same `qtype`
    and satisfy `can_byte_slice_gguf_rows(in_features, qtype)`; otherwise unpacks to `fallback_dtype`.
    """
    if not parts:
        raise ValueError("concat_gguf_compressed_rows requires at least 1 tensor")
    if len(parts) == 1:
        p0 = parts[0]
        return (
            GGUFCompressedTensor(
                name=name or p0.name,
                qweight=p0.qweight.contiguous(),
                qtype=p0.qtype,
                shape=p0.shape,
                row_amax=p0.row_amax.contiguous() if p0.row_amax is not None else None,
                inv_row_scale=p0.inv_row_scale.contiguous() if p0.inv_row_scale is not None else None,
            ),
            True,
        )

    in_f = int(parts[0].shape[1])
    for p in parts:
        if len(p.shape) != 2 or int(p.shape[1]) != in_f:
            raise ValueError(f"Incompatible shapes in concat_gguf_compressed_rows: {[x.shape for x in parts]}")

    qtypes = {int(p.qtype) for p in parts}
    same_qt = len(qtypes) == 1
    qt0 = parts[0].qtype
    all_sliceable = same_qt and all(
        can_byte_slice_gguf_rows(
            in_f,
            p.qtype,
            out_features=int(p.shape[0]),
            total_bytes=int(p.qweight.numel() * p.qweight.element_size()),
            require_256_multiple=require_256_multiple,
        )
        for p in parts
    )
    total_out = sum(int(p.shape[0]) for p in parts)

    if all_sliceable:
        if int(qt0) != GGUF_QTYPE_F8_E4M3 and ggml_is_quantized(int(qt0)):
            u8_chunks = [p.qweight.contiguous().view(torch.uint8).reshape(int(p.shape[0]), -1) for p in parts]
            cat_qw = torch.cat(u8_chunks, dim=0).contiguous()
        else:
            cat_qw = torch.cat([p.qweight.reshape(int(p.shape[0]), -1) for p in parts], dim=0).contiguous()
            if parts[0].qweight.dtype != torch.uint8:
                cat_qw = cat_qw.reshape(total_out, in_f)

        cat_amax: Optional[torch.Tensor] = None
        cat_inv: Optional[torch.Tensor] = None
        if all(p.row_amax is not None for p in parts):
            cat_amax = torch.cat([p.row_amax.reshape(-1) for p in parts if p.row_amax is not None], dim=0).contiguous()
            cat_inv = (FP8_E4M3_MAX / cat_amax).contiguous()
        return (
            GGUFCompressedTensor(
                name=name or parts[0].name,
                qweight=cat_qw,
                qtype=qt0,
                shape=(total_out, in_f),
                row_amax=cat_amax,
                inv_row_scale=cat_inv,
            ),
            True,
        )

    # Mixed quantization types (e.g. Q5_K `to_q` + Q8_0 `to_v`) or `in_features % 256 != 0`: unpack & concat
    dense_list: List[torch.Tensor] = []
    for p in parts:
        qw_c = p.qweight if p.qweight.is_cuda else p.qweight.to(device="cuda")
        w_d = dequantize_gguf_tensor(qw_c, p.qtype, p.shape, out_dtype=fallback_dtype)
        if not p.qweight.is_cuda:
            w_d = w_d.to(device=p.qweight.device)
        dense_list.append(w_d)
    w_cat = torch.cat(dense_list, dim=0)
    del dense_list
    return _dense_slice_to_compressed(w_cat, name or parts[0].name), False


def stream_sliced_gguf_linear(
    reader: RayGGUFReader,
    weight_name: Union[str, int, GGUFTensorInfo],
    row_slice: Tuple[int, int],
    *,
    bias_name: Optional[Union[str, int, GGUFTensorInfo]] = None,
    device: Union[str, torch.device] = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_mode: str = "auto",
    cache_quantized_weight: bool = False,
    require_256_multiple: bool = True,
) -> Tuple[RayGGUFLinear, bool]:
    """Streams ONLY `row_slice = (r0, r1)` directly from `reader` (`mmap`) into a `RayGGUFLinear` on `device`
    whenever `in_features % 256 == 0` (`0` full-tensor VRAM expansion), falling back to 1-time GPU slice otherwise."""
    dev = torch.device(device)
    info = reader.resolve_tensor(weight_name)
    full_shape = info.orig_shape
    if len(full_shape) != 2:
        raise ValueError(f"stream_sliced_gguf_linear expects 2D tensor, got shape={full_shape} for {info.orig_name!r}")
    out_f, in_f = int(full_shape[0]), int(full_shape[1])
    r0, r1 = int(row_slice[0]), int(row_slice[1])
    if r0 < 0 or r1 < r0 or r1 > out_f:
        raise ValueError(f"Invalid row_slice=({r0}, {r1}) for {info.orig_name!r} of shape {full_shape}")
    sub_out = r1 - r0

    bias_sub: Optional[torch.Tensor] = None
    if bias_name is not None and (not isinstance(bias_name, str) or bias_name in reader):
        b_loaded = reader.load_gguf_parameter(
            bias_name, device=dev, compute_dtype=compute_dtype, include_default_keep_fp32=False
        )
        b_full = b_loaded.unpack(compute_dtype) if isinstance(b_loaded, GGUFCompressedTensor) else b_loaded
        bias_sub = b_full.reshape(-1)[r0:r1].contiguous()

    # Fast path: `mmap -> CUDA` direct `row_slice` (`0` full-tensor read when `info.torch_shape == full_shape`)
    if (
        info.torch_shape == full_shape
        and can_byte_slice_gguf_rows(
            in_f, info.qtype, out_features=out_f, total_bytes=info.n_bytes, require_256_multiple=require_256_multiple
        )
    ):
        if info.is_quantized:
            raw_sub = reader.stream_tensor_to_cuda(info, device=dev, row_slice=(r0, r1), as_2d_bytes=True)
            lin = RayGGUFLinear(
                in_features=in_f,
                out_features=sub_out,
                qweight=raw_sub,
                qtype=info.qtype,
                bias=bias_sub,
                compute_dtype=compute_dtype,
                quant_mode=quant_mode,
                cache_quantized_weight=cache_quantized_weight,
            )
            return lin, True
        plain_full = reader.read_plain_tensor(info, device=dev, use_orig_shape=True)
        plain_sub = plain_full[r0:r1].contiguous()
        del plain_full
        lin = RayGGUFLinear(
            in_features=in_f,
            out_features=sub_out,
            qweight=plain_sub,
            qtype=info.qtype,
            bias=bias_sub,
            compute_dtype=compute_dtype,
            quant_mode=quant_mode,
            cache_quantized_weight=cache_quantized_weight,
        )
        return lin, True

    # Fallback path (`in_features % 256 != 0` or flattened `comfy.gguf.orig_shape` 1D tensor)
    loaded = reader.load_gguf_parameter(info, device=dev, compute_dtype=compute_dtype, include_default_keep_fp32=False)
    if isinstance(loaded, GGUFCompressedTensor):
        sub_comp, is_zd = slice_gguf_compressed_rows(
            loaded, r0, r1, fallback_dtype=compute_dtype, require_256_multiple=require_256_multiple, copy_bytes=True
        )
        return (
            RayGGUFLinear.from_compressed(
                sub_comp,
                bias=bias_sub,
                compute_dtype=compute_dtype,
                quant_mode=quant_mode,
                cache_quantized_weight=cache_quantized_weight,
            ),
            is_zd,
        )
    sub_t = loaded.reshape(out_f, in_f)[r0:r1].contiguous()
    plain_qt = _TORCH_DTYPE_TO_PLAIN_QTYPE.get(sub_t.dtype, GGMLQuantizationType.BF16)
    return (
        RayGGUFLinear(
            in_features=in_f,
            out_features=sub_out,
            qweight=sub_t,
            qtype=plain_qt,
            bias=bias_sub,
            compute_dtype=compute_dtype,
            quant_mode=quant_mode,
            cache_quantized_weight=cache_quantized_weight,
        ),
        False,
    )


def stream_split_gguf_linears(
    reader: RayGGUFReader,
    weight_name: Union[str, int, GGUFTensorInfo],
    split_sizes: Sequence[int],
    *,
    bias_name: Optional[Union[str, int, GGUFTensorInfo]] = None,
    device: Union[str, torch.device] = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_mode: str = "auto",
    cache_quantized_weight: bool = False,
    require_256_multiple: bool = True,
) -> Tuple[Tuple[RayGGUFLinear, ...], bool]:
    """Streams a fused GGUF weight (`qkv`, `linear1`, `gate_up`) once and splits it into sibling `RayGGUFLinear`s."""
    dev = torch.device(device)
    info = reader.resolve_tensor(weight_name)
    loaded = reader.load_gguf_parameter(info, device=dev, compute_dtype=compute_dtype, include_default_keep_fp32=False)
    if not isinstance(loaded, GGUFCompressedTensor):
        plain_qt = _TORCH_DTYPE_TO_PLAIN_QTYPE.get(loaded.dtype, GGMLQuantizationType.BF16)
        loaded = GGUFCompressedTensor(name=info.orig_name, qweight=loaded, qtype=plain_qt, shape=info.orig_shape)  # type: ignore[arg-type]

    parts, is_zd = split_gguf_compressed_rows(
        loaded,
        split_sizes,
        fallback_dtype=compute_dtype,
        require_256_multiple=require_256_multiple,
        copy_bytes=True,
    )
    del loaded

    bias_parts: List[Optional[torch.Tensor]] = [None] * len(parts)
    if bias_name is not None and (not isinstance(bias_name, str) or bias_name in reader):
        b_loaded = reader.load_gguf_parameter(
            bias_name, device=dev, compute_dtype=compute_dtype, include_default_keep_fp32=False
        )
        b_full = b_loaded.unpack(compute_dtype) if isinstance(b_loaded, GGUFCompressedTensor) else b_loaded
        bias_parts = [b_s.contiguous() for b_s in b_full.reshape(-1).split([int(s) for s in split_sizes], dim=0)]

    linears = tuple(
        RayGGUFLinear.from_compressed(
            comp_p,
            bias=b_p,
            compute_dtype=compute_dtype,
            quant_mode=quant_mode,
            cache_quantized_weight=cache_quantized_weight,
        )
        for comp_p, b_p in zip(parts, bias_parts)
    )
    return linears, is_zd


# ==============================================================================
# 2. Architecture & Naming-Dialect Auto-Detection (`detect_gguf_dit_layout`)
# ==============================================================================


@dataclass(frozen=True)
class GGUFLayoutInfo:
    """Detected model family and checkpoint key dialect (`"comfy"` vs `"diffusers"`)."""

    family: str
    dialect: str  # "comfy" or "diffusers"
    has_fused_qkv: bool
    has_fused_linear1: bool
    architecture_tag: Optional[str] = None


_WRAPPER_PREFIXES: Tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
    "dit.",
)

_REMAPPABLE_SIDECAR_SUFFIXES: Tuple[str, ...] = (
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


def _is_sidecar_or_marker_key(key: str) -> bool:
    return key == "scaled_fp8" or key.endswith(".scaled_fp8") or key.endswith(_REMAPPABLE_SIDECAR_SUFFIXES)


def strip_dit_prefix(key: str) -> str:
    out = key
    changed = True
    while changed:
        changed = False
        for p in _WRAPPER_PREFIXES:
            if out.startswith(p):
                out = out[len(p) :]
                changed = True
    return out


def detect_gguf_dit_layout(
    source: Union[RayGGUFReader, torch.nn.Module, Mapping[str, Any], Iterable[str], Any],
    *,
    arch_hint: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> GGUFLayoutInfo:
    """Auto-detects `(family, dialect, has_fused_qkv, has_fused_linear1)` from a reader, `nn.Module`, `state_dict`, or key list."""
    raw_arch: Optional[str] = arch_hint
    cfg: Dict[str, Any] = dict(config) if config is not None else {}
    tensor_shapes: Dict[str, Tuple[int, ...]] = {}

    if isinstance(source, RayGGUFReader):
        if raw_arch is None:
            raw_arch = source.architecture
        if not cfg and source.config is not None:
            cfg = dict(source.config)
        keys = [strip_dit_prefix(ti.orig_name) for ti in source.tensors]
        for ti in source.tensors:
            tensor_shapes[strip_dit_prefix(ti.orig_name)] = ti.orig_shape
    elif hasattr(source, "tensor_map") and callable(getattr(source, "logical_weight_keys", None)):
        src_cfg = getattr(source, "config", None)
        if not cfg and isinstance(src_cfg, Mapping):
            cfg = dict(src_cfg)
        t_map = getattr(source, "tensor_map")
        keys = []
        for raw_k in source.logical_weight_keys():
            ck = strip_dit_prefix(str(raw_k))
            keys.append(ck)
            t_info = t_map.get(raw_k)
            sh = getattr(t_info, "shape", None)
            if isinstance(sh, (tuple, list)):
                tensor_shapes[ck] = tuple(int(d) for d in sh)
    elif isinstance(source, torch.nn.Module):
        cls_name = type(source).__name__
        cfg.setdefault("_class_name", cls_name)
        mod_cfg = getattr(source, "config", None)
        if isinstance(mod_cfg, Mapping):
            for k_c, v_c in mod_cfg.items():
                cfg.setdefault(str(k_c), v_c)
        elif mod_cfg is not None and hasattr(mod_cfg, "__dict__"):
            for k_c, v_c in vars(mod_cfg).items():
                cfg.setdefault(str(k_c), v_c)
        keys = []
        for p_n, p_t in source.named_parameters():
            keys.append(strip_dit_prefix(p_n))
            tensor_shapes[strip_dit_prefix(p_n)] = tuple(int(d) for d in p_t.shape)
        mod_lookup = dict(source.named_modules())
        for b_n, b_t in source.named_buffers():
            ck = strip_dit_prefix(b_n)
            owner = mod_lookup.get(ck[: -len(".qweight")]) if ck.endswith(".qweight") else None
            if owner is not None and hasattr(owner, "in_features") and hasattr(owner, "out_features"):
                w_key = ck[: -len(".qweight")] + ".weight"
                keys.append(w_key)
                tensor_shapes[w_key] = (int(owner.out_features), int(owner.in_features))
            else:
                keys.append(ck)
                tensor_shapes[ck] = tuple(int(d) for d in b_t.shape)
    elif isinstance(source, Mapping):
        keys = []
        for raw_k, raw_v in source.items():
            ks = str(raw_k)
            if _is_sidecar_or_marker_key(ks):
                continue
            ck = strip_dit_prefix(ks)
            keys.append(ck)
            sh = getattr(raw_v, "shape", None)
            if isinstance(sh, (tuple, list, torch.Size)):
                tensor_shapes[ck] = tuple(int(d) for d in sh)
    else:
        keys = [strip_dit_prefix(str(k)) for k in source if not _is_sidecar_or_marker_key(str(k))]

    key_set = set(keys)
    arch_low = (raw_arch or "").strip().lower()
    eff_cfg: Mapping[str, Any] = cfg
    if not eff_cfg.get("_class_name") and not eff_cfg.get("model_type"):
        for sub_k in ("transformer", "diffusion_model", "model"):
            sub_v = eff_cfg.get(sub_k)
            if isinstance(sub_v, Mapping):
                eff_cfg = sub_v
                break
    cls_low = str(eff_cfg.get("_class_name", "") or eff_cfg.get("model_type", "")).strip().lower()

    has_fused_qkv = any(
        k.endswith(
            (
                ".qkv.weight",
                ".qkv_proj.weight",
                ".to_qkv.weight",
                ".wqkv.weight",
                ".img_attn_qkv.weight",
                ".txt_attn_qkv.weight",
                ".self_attn_qkv.weight",
                ".add_qkv_proj.weight",
            )
        )
        for k in key_set
    )
    has_fused_linear1 = any(".linear1.weight" in k or ".to_qkv_mlp_proj.weight" in k for k in key_set)

    family: Optional[str] = None
    # 1. Explicit architecture / class hints
    hint_text = f"{arch_low} {cls_low}"
    if "minimax" in hint_text:
        family = "minimax_h3"
    elif "sd3" in hint_text or "mmdit" in arch_low:
        family = "sd3"
    elif "hunyuan" in hint_text:
        family = "hunyuan_video"
    elif "wan" in hint_text:
        family = "wan"
    elif "ltx" in hint_text or "avtransformer" in hint_text:
        family = "ltxv"
    elif "cogvideo" in hint_text:
        family = "cogvideox"
    elif "zimage" in hint_text or "lumina" in hint_text or "nextdit" in hint_text:
        family = "zimage"
    elif "moss" in hint_text:
        family = "moss"
    elif "krea" in hint_text:
        family = "krea"
    elif "qwenimage" in hint_text or "qwen_image" in hint_text or "qwen-image" in hint_text:
        family = "qwen_image"
    elif "flux2" in hint_text or "klein" in hint_text:
        family = "flux2"

    # 2. Structural tensor-name signatures (overrides generic `general.architecture == "llama"` or `"flux"`)
    if family is None:
        if any(k.startswith("joint_blocks.") for k in key_set):
            family = "sd3"
        elif any(k.startswith(("audio_proj_in.", "video_patch_proj.", "token_refiner.")) for k in key_set):
            family = "minimax_h3"
        elif any("double_stream_modulation_img" in k or "single_stream_modulation" in k for k in key_set):
            family = "flux2"
        elif any(k.startswith("double_blocks.") for k in key_set):
            if any(
                "img_attn_qkv" in k
                or k.startswith(("txt_in.t_embedder", "txt_in.c_embedder", "txt_in.individual_token_refiner", "byt5_in"))
                for k in key_set
            ):
                family = "hunyuan_video"
            else:
                # Distinguish FLUX.2 / Klein (`img_mlp.0` is `6 * D` SwiGLU and no per-block `img_mod.lin`) from FLUX.1 (`4 * D`)
                mlp0_sh = tensor_shapes.get("double_blocks.0.img_mlp.0.weight")
                has_blk_mod = "double_blocks.0.img_mod.lin.weight" in key_set
                if (mlp0_sh is not None and len(mlp0_sh) == 2 and mlp0_sh[0] == 6 * mlp0_sh[1]) or not has_blk_mod:
                    family = "flux2"
                else:
                    family = "flux"
        elif any(k.startswith("context_embedder.token_refiner.") for k in key_set):
            family = "hunyuan_video"
        elif any(".self_attn." in k and k.startswith("blocks.") for k in key_set) and any(
            ".cross_attn." in k for k in key_set
        ):
            family = "wan"
        elif any(k.startswith("blocks.") and ".attn1." in k for k in key_set) and any(
            k.startswith("condition_embedder.") for k in key_set
        ):
            family = "wan"
        elif any(k.startswith(("noise_refiner.", "context_refiner.")) or ".feed_forward.w1" in k for k in key_set):
            family = "zimage"
        elif any("shared_block_modulation" in k or ".proj.ffn_up_gate." in k or ".proj.qkv." in k for k in key_set):
            family = "moss"
        elif any(k.startswith(("txtfusion.", "txtmlp.")) or ".qknorm.qnorm." in k for k in key_set):
            family = "krea"
        elif any(
            ".mlp.gate_layer." in k
            or ".img_mlp.gate_layer." in k
            or ".img_mlp.gate_up." in k
            or ".attn.add_qkv_proj." in k
            or k.startswith("txt_norm.")
            for k in key_set
        ):
            family = "qwen_image"
        elif any(
            k.startswith(("patchify_proj.", "adaln_single."))
            or ".to_gate_logits." in k
            or ".audio_attn1." in k
            for k in key_set
        ):
            family = "ltxv"
        elif any(".attn_out." in k or "ofs_embed" in k for k in key_set):
            family = "cogvideox"
        elif any(k.startswith("single_transformer_blocks.") for k in key_set):
            if any("byt5" in k or "token_replace" in k for k in key_set):
                family = "hunyuan_video"
            else:
                family = "flux"
        elif arch_low == "flux":
            family = "flux"
        else:
            family = "flux"

    # 3. Determine `"comfy"` vs `"diffusers"` naming dialect
    is_comfy = False
    if family in ("flux", "flux2", "hunyuan_video"):
        is_comfy = any(k.startswith(("double_blocks.", "single_blocks.")) for k in key_set)
    elif family == "sd3":
        is_comfy = any(k.startswith("joint_blocks.") for k in key_set)
    elif family == "wan":
        is_comfy = any(".self_attn." in k or k.startswith("text_embedding.") for k in key_set)
    elif family == "minimax_h3":
        is_comfy = any(k.startswith(("blocks.", "video_patch_proj.", "final_layer.")) for k in key_set)
    elif family == "zimage":
        is_comfy = any(".attention.qkv." in k or ".feed_forward.w13." in k for k in key_set)
    elif family == "cogvideox":
        is_comfy = any(k.startswith("blocks.") and (".attn_out." in k or ".q." in k or ".qkv." in k) for k in key_set)
    elif family == "ltxv":
        has_proj_in = any(k.startswith("proj_in.") for k in key_set)
        is_comfy = any(
            k.startswith("patchify_proj.")
            or ".attn1.qkv." in k
            or ".attn2.qkv." in k
            or (".q_norm." in k and not has_proj_in)
            for k in key_set
        )
    elif family == "qwen_image":
        is_comfy = any(
            k.startswith("blocks.")
            or ".attn.qkv." in k
            or ".attn.add_qkv_proj." in k
            or ".img_mlp.gate_up." in k
            or ".mlp.gate_up." in k
            for k in key_set
        )
    elif family == "krea":
        is_comfy = any(
            ".attn.qkv." in k or ".attn.wqkv." in k or ".mlp.gate_up." in k
            for k in key_set
        )
    elif family == "moss":
        is_comfy = any(
            ".proj.qkv." in k or ".attn.qkv." in k
            for k in key_set
        )
    else:
        is_comfy = has_fused_qkv and not any(k.startswith("transformer_blocks.") for k in key_set)

    dialect = "comfy" if is_comfy else "diffusers"
    return GGUFLayoutInfo(
        family=family,
        dialect=dialect,
        has_fused_qkv=has_fused_qkv,
        has_fused_linear1=has_fused_linear1,
        architecture_tag=raw_arch,
    )


# ==============================================================================
# 3. Bidirectional Key Translation Rules (`ComfyUI-GGUF` <-> `Diffusers`)
# ==============================================================================

_FLUX_TOP_C2D: Dict[str, str] = {
    "img_in": "x_embedder",
    "txt_in": "context_embedder",
    "time_in.in_layer": "time_text_embed.timestep_embedder.linear_1",
    "time_in.out_layer": "time_text_embed.timestep_embedder.linear_2",
    "vector_in.in_layer": "time_text_embed.text_embedder.linear_1",
    "vector_in.out_layer": "time_text_embed.text_embedder.linear_2",
    "guidance_in.in_layer": "time_text_embed.guidance_embedder.linear_1",
    "guidance_in.out_layer": "time_text_embed.guidance_embedder.linear_2",
    "double_stream_modulation_img.lin": "double_stream_modulation_img.linear",
    "double_stream_modulation_txt.lin": "double_stream_modulation_txt.linear",
    "single_stream_modulation.lin": "single_stream_modulation.linear",
    "final_layer.adaLN_modulation.1": "norm_out.linear",
    "final_layer.linear": "proj_out",
}
_FLUX_TOP_D2C: Dict[str, str] = {v: k for k, v in _FLUX_TOP_C2D.items()}

_SD3_TOP_C2D: Dict[str, str] = {
    "x_embedder.proj": "pos_embed.proj",
    "t_embedder.mlp.0": "time_text_embed.timestep_embedder.linear_1",
    "t_embedder.mlp.2": "time_text_embed.timestep_embedder.linear_2",
    "y_embedder.mlp.0": "time_text_embed.text_embedder.linear_1",
    "y_embedder.mlp.2": "time_text_embed.text_embedder.linear_2",
    "context_embedder": "context_embedder",
    "final_layer.adaLN_modulation.1": "norm_out.linear",
    "final_layer.linear": "proj_out",
}
_SD3_TOP_D2C: Dict[str, str] = {v: k for k, v in _SD3_TOP_C2D.items()}

_WAN_TOP_C2D: Dict[str, str] = {
    "patch_embedding": "patch_embedding",
    "text_embedding.0": "condition_embedder.text_embedder.linear_1",
    "text_embedding.2": "condition_embedder.text_embedder.linear_2",
    "time_embedding.0": "condition_embedder.time_embedder.linear_1",
    "time_embedding.2": "condition_embedder.time_embedder.linear_2",
    "time_projection.1": "condition_embedder.time_proj",
    "img_emb.proj.1": "condition_embedder.image_embedder.ff.net.0.proj",
    "img_emb.proj.3": "condition_embedder.image_embedder.ff.net.2",
    "img_emb.proj.0": "condition_embedder.image_embedder.norm1",
    "img_emb.proj.4": "condition_embedder.image_embedder.norm2",
    "head.head": "proj_out",
}
_WAN_TOP_D2C: Dict[str, str] = {v: k for k, v in _WAN_TOP_C2D.items()}

_MINIMAX_TOP_C2D: Dict[str, str] = {
    "video_patch_proj": "proj_in",
    "audio_patch_proj": "audio_proj_in",
    "condition_proj": "context_embedder",
    "time_embedder.proj_in": "time_embedder.linear_1",
    "time_embedder.proj_out": "time_embedder.linear_2",
    "final_layer.adaln_proj.linear": "norm_out.linear",
    "final_layer.norm": "norm_out.norm",
    "final_layer.video_out": "proj_out",
    "final_layer.audio_out": "audio_proj_out",
}
_MINIMAX_TOP_D2C: Dict[str, str] = {v: k for k, v in _MINIMAX_TOP_C2D.items()}


_HUNYUAN_TOP_C2D: Dict[str, str] = {
    "img_in": "x_embedder",
    "img_in.proj": "x_embedder.proj",
    "time_in.mlp.0": "time_text_embed.timestep_embedder.linear_1",
    "time_in.mlp.2": "time_text_embed.timestep_embedder.linear_2",
    "guidance_in.mlp.0": "time_text_embed.guidance_embedder.linear_1",
    "guidance_in.mlp.2": "time_text_embed.guidance_embedder.linear_2",
    "vector_in.in_layer": "time_text_embed.text_embedder.linear_1",
    "vector_in.out_layer": "time_text_embed.text_embedder.linear_2",
    "txt_in.input_embedder": "context_embedder.proj_in",
    "txt_in.t_embedder.mlp.0": "context_embedder.time_text_embed.timestep_embedder.linear_1",
    "txt_in.t_embedder.mlp.2": "context_embedder.time_text_embed.timestep_embedder.linear_2",
    "txt_in.c_embedder.linear_1": "context_embedder.time_text_embed.text_embedder.linear_1",
    "txt_in.c_embedder.linear_2": "context_embedder.time_text_embed.text_embedder.linear_2",
    "final_layer.adaLN_modulation.1": "norm_out.linear",
    "final_layer.linear": "proj_out",
}
_HUNYUAN_TOP_D2C: Dict[str, str] = {v: k for k, v in _HUNYUAN_TOP_C2D.items()}


def _split_stem_param(key: str) -> Tuple[str, str]:
    for suf in (".weight", ".bias", ".scale"):
        if key.endswith(suf):
            return key[: -len(suf)], suf[1:]
    return key, ""


def _fused_part_order_rank(src_clean: str) -> int:
    stem, _ = _split_stem_param(src_clean)
    if stem.endswith((".to_q", ".add_q_proj", ".wq", ".proj.q", ".w1", ".gate_proj", ".gate_layer", ".mlp.gate")):
        return 0
    if stem.endswith((".to_k", ".add_k_proj", ".wk", ".proj.k", ".w3", ".up_proj", ".mlp.proj", ".mlp.up")):
        return 1
    if stem.endswith((".to_v", ".add_v_proj", ".wv", ".proj.v")):
        return 2
    if stem.endswith(".proj_mlp"):
        return 3
    return 0


def _is_fused_split_member(src_clean: str, family: str) -> bool:
    fam = family.strip().lower()
    stem_src, _ = _split_stem_param(src_clean)
    if fam in ("flux", "flux2", "hunyuan_video"):
        return stem_src.endswith(
            (
                ".attn.to_q",
                ".attn.to_k",
                ".attn.to_v",
                ".attn.add_q_proj",
                ".attn.add_k_proj",
                ".attn.add_v_proj",
                ".proj_mlp",
            )
        )
    if fam == "sd3":
        return stem_src.endswith(
            (".to_q", ".to_k", ".to_v", ".add_q_proj", ".add_k_proj", ".add_v_proj")
        )
    if fam == "minimax_h3":
        return stem_src.endswith((".attn.to_q", ".attn.to_k", ".attn.to_v"))
    if fam == "zimage":
        return stem_src.endswith(
            (".attention.to_q", ".attention.to_k", ".attention.to_v", ".feed_forward.w1", ".feed_forward.w3")
        )
    if fam == "qwen_image":
        return stem_src.endswith(
            (
                ".attn.to_q",
                ".attn.to_k",
                ".attn.to_v",
                ".attn.add_q_proj",
                ".attn.add_k_proj",
                ".attn.add_v_proj",
                ".mlp.gate_layer",
                ".mlp.proj",
            )
        )
    if fam == "krea":
        return stem_src.endswith(
            (
                ".attn.to_q",
                ".attn.to_k",
                ".attn.to_v",
                ".attn.wq",
                ".attn.wk",
                ".attn.wv",
                ".mlp.gate",
                ".mlp.up",
            )
        )
    if fam == "moss":
        return stem_src.endswith((".proj.q", ".proj.k", ".proj.v"))
    return False


def remap_gguf_key(
    key: str,
    *,
    family: str,
    direction: str = "comfy_to_diffusers",
    single_block_split: bool = True,
) -> Union[str, Tuple[str, ...]]:
    """Translates a single tensor key between `ComfyUI` / `Kijai` (`city96`) and `Diffusers` layouts.

    When `direction == "comfy_to_diffusers"` and `key` is a fused tensor (`qkv`, `linear1`, `w13`, `gate_up`),
    returns the ordered `Tuple[str, ...]` of split `Diffusers` destination keys!
    When `direction == "diffusers_to_comfy"` and `key` is one of `(to_q, to_k, to_v)` / `(proj_mlp)`,
    returns the fused `ComfyUI` destination key!
    """
    clean = strip_dit_prefix(key)
    fam = family.strip().lower()
    dir_norm = direction.strip().lower()
    if dir_norm not in ("comfy_to_diffusers", "diffusers_to_comfy"):
        raise ValueError(f"Unsupported direction {direction!r}")

    stem, param = _split_stem_param(clean)
    sfx = f".{param}" if param else ""

    # ------------------------------------------------------------------
    # Family 1: FLUX.1 / FLUX.2 / FLUX.2 [klein] & HunyuanVideo
    # ------------------------------------------------------------------
    if fam in ("flux", "flux2", "hunyuan_video"):
        if dir_norm == "comfy_to_diffusers":
            if fam == "hunyuan_video":
                if stem in _HUNYUAN_TOP_C2D:
                    out_p = ".weight" if param == "scale" else sfx
                    return f"{_HUNYUAN_TOP_C2D[stem]}{out_p}"
                m_itr = re.match(r"^txt_in\.individual_token_refiner\.blocks\.(\d+)\.(.+)$", stem)
                if m_itr:
                    idx, sub = m_itr.group(1), m_itr.group(2)
                    rb = f"context_embedder.token_refiner.refiner_blocks.{idx}"
                    if sub in ("self_attn_qkv", "self_attn.qkv"):
                        return (f"{rb}.attn.to_q{sfx}", f"{rb}.attn.to_k{sfx}", f"{rb}.attn.to_v{sfx}")
                    itr_map = {
                        "self_attn_proj": f"{rb}.attn.to_out.0{sfx}",
                        "self_attn.proj": f"{rb}.attn.to_out.0{sfx}",
                        "mlp.fc1": f"{rb}.ff.net.0.proj{sfx}",
                        "mlp.0": f"{rb}.ff.net.0.proj{sfx}",
                        "mlp.fc2": f"{rb}.ff.net.2{sfx}",
                        "mlp.2": f"{rb}.ff.net.2{sfx}",
                        "adaLN_modulation.1": f"{rb}.norm_out.linear{sfx}",
                        "norm1": f"{rb}.norm1{sfx}",
                        "norm2": f"{rb}.norm2{sfx}",
                    }
                    if sub in itr_map:
                        return itr_map[sub]
            if stem in _FLUX_TOP_C2D:
                out_p = ".weight" if param == "scale" else sfx
                return f"{_FLUX_TOP_C2D[stem]}{out_p}"
            m_db = re.match(r"^double_blocks\.(\d+)\.(.+)$", stem)
            if m_db:
                idx, sub = m_db.group(1), m_db.group(2)
                tb = f"transformer_blocks.{idx}"
                if sub in ("img_attn.qkv", "img_attn_qkv"):
                    return (f"{tb}.attn.to_q{sfx}", f"{tb}.attn.to_k{sfx}", f"{tb}.attn.to_v{sfx}")
                if sub in ("txt_attn.qkv", "txt_attn_qkv"):
                    return (f"{tb}.attn.add_q_proj{sfx}", f"{tb}.attn.add_k_proj{sfx}", f"{tb}.attn.add_v_proj{sfx}")
                db_map = {
                    "img_attn.proj": f"{tb}.attn.to_out.0{sfx}",
                    "img_attn_proj": f"{tb}.attn.to_out.0{sfx}",
                    "txt_attn.proj": f"{tb}.attn.to_add_out{sfx}",
                    "txt_attn_proj": f"{tb}.attn.to_add_out{sfx}",
                    "img_attn.norm.query_norm": f"{tb}.attn.norm_q.weight",
                    "img_attn_q_norm": f"{tb}.attn.norm_q.weight",
                    "img_attn.norm.key_norm": f"{tb}.attn.norm_k.weight",
                    "img_attn_k_norm": f"{tb}.attn.norm_k.weight",
                    "txt_attn.norm.query_norm": f"{tb}.attn.norm_added_q.weight",
                    "txt_attn_q_norm": f"{tb}.attn.norm_added_q.weight",
                    "txt_attn.norm.key_norm": f"{tb}.attn.norm_added_k.weight",
                    "txt_attn_k_norm": f"{tb}.attn.norm_added_k.weight",
                    "img_mod.lin": f"{tb}.norm1.linear{sfx}",
                    "img_mod.linear": f"{tb}.norm1.linear{sfx}",
                    "txt_mod.lin": f"{tb}.norm1_context.linear{sfx}",
                    "txt_mod.linear": f"{tb}.norm1_context.linear{sfx}",
                    "img_mlp.0": f"{tb}.ff.net.0.proj{sfx}",
                    "img_mlp.fc1": f"{tb}.ff.net.0.proj{sfx}",
                    "img_mlp.2": f"{tb}.ff.net.2{sfx}",
                    "img_mlp.fc2": f"{tb}.ff.net.2{sfx}",
                    "txt_mlp.0": f"{tb}.ff_context.net.0.proj{sfx}",
                    "txt_mlp.fc1": f"{tb}.ff_context.net.0.proj{sfx}",
                    "txt_mlp.2": f"{tb}.ff_context.net.2{sfx}",
                    "txt_mlp.fc2": f"{tb}.ff_context.net.2{sfx}",
                }
                if sub in db_map:
                    return db_map[sub]
            m_sb = re.match(r"^single_blocks\.(\d+)\.(.+)$", stem)
            if m_sb:
                idx, sub = m_sb.group(1), m_sb.group(2)
                sb = f"single_transformer_blocks.{idx}"
                if sub == "linear1":
                    if single_block_split:
                        return (
                            f"{sb}.attn.to_q{sfx}",
                            f"{sb}.attn.to_k{sfx}",
                            f"{sb}.attn.to_v{sfx}",
                            f"{sb}.proj_mlp{sfx}",
                        )
                    return f"{sb}.attn.to_qkv_mlp_proj{sfx}"
                sb_map = {
                    "linear2": f"{sb}.proj_out{sfx}",
                    "modulation.lin": f"{sb}.norm.linear{sfx}",
                    "modulation.linear": f"{sb}.norm.linear{sfx}",
                    "norm.query_norm": f"{sb}.attn.norm_q.weight",
                    "q_norm": f"{sb}.attn.norm_q.weight",
                    "norm.key_norm": f"{sb}.attn.norm_k.weight",
                    "k_norm": f"{sb}.attn.norm_k.weight",
                }
                if sub in sb_map:
                    return sb_map[sub]
            return clean

        # Reverse: `diffusers_to_comfy`
        if fam == "hunyuan_video":
            if stem in _HUNYUAN_TOP_D2C:
                return f"{_HUNYUAN_TOP_D2C[stem]}{sfx}"
            m_rtr = re.match(r"^context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.(.+)$", stem)
            if m_rtr:
                idx, sub = m_rtr.group(1), m_rtr.group(2)
                cb = f"txt_in.individual_token_refiner.blocks.{idx}"
                if sub in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_qkv"):
                    return f"{cb}.self_attn_qkv{sfx}"
                rev_itr = {
                    "attn.to_out.0": f"{cb}.self_attn_proj{sfx}",
                    "ff.net.0.proj": f"{cb}.mlp.fc1{sfx}",
                    "ff.net.2": f"{cb}.mlp.fc2{sfx}",
                    "norm_out.linear": f"{cb}.adaLN_modulation.1{sfx}",
                    "norm1": f"{cb}.norm1{sfx}",
                    "norm2": f"{cb}.norm2{sfx}",
                }
                if sub in rev_itr:
                    return rev_itr[sub]
        if stem in _FLUX_TOP_D2C:
            return f"{_FLUX_TOP_D2C[stem]}{sfx}"
        m_tb = re.match(r"^transformer_blocks\.(\d+)\.(.+)$", stem)
        if m_tb:
            idx, sub = m_tb.group(1), m_tb.group(2)
            db = f"double_blocks.{idx}"
            if sub in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_qkv"):
                return f"{db}.img_attn.qkv{sfx}"
            if sub in ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_added_qkv"):
                return f"{db}.txt_attn.qkv{sfx}"
            rev_db = {
                "attn.to_out.0": f"{db}.img_attn.proj{sfx}",
                "attn.to_add_out": f"{db}.txt_attn.proj{sfx}",
                "attn.norm_q": f"{db}.img_attn.norm.query_norm.scale",
                "attn.norm_k": f"{db}.img_attn.norm.key_norm.scale",
                "attn.norm_added_q": f"{db}.txt_attn.norm.query_norm.scale",
                "attn.norm_added_k": f"{db}.txt_attn.norm.key_norm.scale",
                "norm1.linear": f"{db}.img_mod.lin{sfx}",
                "norm1_context.linear": f"{db}.txt_mod.lin{sfx}",
                "ff.net.0.proj": f"{db}.img_mlp.0{sfx}",
                "ff.linear_in": f"{db}.img_mlp.0{sfx}",
                "ff.net.2": f"{db}.img_mlp.2{sfx}",
                "ff.linear_out": f"{db}.img_mlp.2{sfx}",
                "ff_context.net.0.proj": f"{db}.txt_mlp.0{sfx}",
                "ff_context.linear_in": f"{db}.txt_mlp.0{sfx}",
                "ff_context.net.2": f"{db}.txt_mlp.2{sfx}",
                "ff_context.linear_out": f"{db}.txt_mlp.2{sfx}",
            }
            if sub in rev_db:
                return rev_db[sub]
        m_stb = re.match(r"^single_transformer_blocks\.(\d+)\.(.+)$", stem)
        if m_stb:
            idx, sub = m_stb.group(1), m_stb.group(2)
            sb = f"single_blocks.{idx}"
            if sub in ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp", "attn.to_qkv_mlp_proj"):
                return f"{sb}.linear1{sfx}"
            rev_sb = {
                "proj_out": f"{sb}.linear2{sfx}",
                "attn.to_out": f"{sb}.linear2{sfx}",
                "norm.linear": f"{sb}.modulation.lin{sfx}",
                "attn.norm_q": f"{sb}.norm.query_norm.scale",
                "attn.norm_k": f"{sb}.norm.key_norm.scale",
            }
            if sub in rev_sb:
                return rev_sb[sub]
        return clean

    # ------------------------------------------------------------------
    # Family 2: SD 3 / SD 3.5 (`joint_blocks.*` <-> `transformer_blocks.*`)
    # ------------------------------------------------------------------
    if fam == "sd3":
        if dir_norm == "comfy_to_diffusers":
            if clean == "pos_embed":
                return "pos_embed.pos_embed"
            if stem in _SD3_TOP_C2D:
                return f"{_SD3_TOP_C2D[stem]}{sfx}"
            m_jb = re.match(r"^joint_blocks\.(\d+)\.(.+)$", stem)
            if m_jb:
                idx, sub = m_jb.group(1), m_jb.group(2)
                tb = f"transformer_blocks.{idx}"
                if sub == "x_block.attn.qkv":
                    return (f"{tb}.attn.to_q{sfx}", f"{tb}.attn.to_k{sfx}", f"{tb}.attn.to_v{sfx}")
                if sub == "x_block.attn2.qkv":
                    return (f"{tb}.attn2.to_q{sfx}", f"{tb}.attn2.to_k{sfx}", f"{tb}.attn2.to_v{sfx}")
                if sub == "context_block.attn.qkv":
                    return (f"{tb}.attn.add_q_proj{sfx}", f"{tb}.attn.add_k_proj{sfx}", f"{tb}.attn.add_v_proj{sfx}")
                jb_map = {
                    "x_block.attn.proj": f"{tb}.attn.to_out.0{sfx}",
                    "x_block.attn.ln_q": f"{tb}.attn.norm_q{sfx}",
                    "x_block.attn.ln_k": f"{tb}.attn.norm_k{sfx}",
                    "x_block.attn2.proj": f"{tb}.attn2.to_out.0{sfx}",
                    "x_block.attn2.ln_q": f"{tb}.attn2.norm_q{sfx}",
                    "x_block.attn2.ln_k": f"{tb}.attn2.norm_k{sfx}",
                    "x_block.adaLN_modulation.1": f"{tb}.norm1.linear{sfx}",
                    "x_block.mlp.fc1": f"{tb}.ff.net.0.proj{sfx}",
                    "x_block.mlp.fc2": f"{tb}.ff.net.2{sfx}",
                    "context_block.attn.proj": f"{tb}.attn.to_add_out{sfx}",
                    "context_block.attn.ln_q": f"{tb}.attn.norm_added_q{sfx}",
                    "context_block.attn.ln_k": f"{tb}.attn.norm_added_k{sfx}",
                    "context_block.adaLN_modulation.1": f"{tb}.norm1_context.linear{sfx}",
                    "context_block.mlp.fc1": f"{tb}.ff_context.net.0.proj{sfx}",
                    "context_block.mlp.fc2": f"{tb}.ff_context.net.2{sfx}",
                }
                if sub in jb_map:
                    return jb_map[sub]
            return clean

        if clean == "pos_embed.pos_embed":
            return "pos_embed"
        if stem in _SD3_TOP_D2C:
            return f"{_SD3_TOP_D2C[stem]}{sfx}"
        m_tb = re.match(r"^transformer_blocks\.(\d+)\.(.+)$", stem)
        if m_tb:
            idx, sub = m_tb.group(1), m_tb.group(2)
            jb = f"joint_blocks.{idx}"
            if sub in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_qkv"):
                return f"{jb}.x_block.attn.qkv{sfx}"
            if sub in ("attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_qkv"):
                return f"{jb}.x_block.attn2.qkv{sfx}"
            if sub in ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_added_qkv"):
                return f"{jb}.context_block.attn.qkv{sfx}"
            rev_jb = {
                "attn.to_out.0": f"{jb}.x_block.attn.proj{sfx}",
                "attn.norm_q": f"{jb}.x_block.attn.ln_q{sfx}",
                "attn.norm_k": f"{jb}.x_block.attn.ln_k{sfx}",
                "attn2.to_out.0": f"{jb}.x_block.attn2.proj{sfx}",
                "attn2.norm_q": f"{jb}.x_block.attn2.ln_q{sfx}",
                "attn2.norm_k": f"{jb}.x_block.attn2.ln_k{sfx}",
                "norm1.linear": f"{jb}.x_block.adaLN_modulation.1{sfx}",
                "ff.net.0.proj": f"{jb}.x_block.mlp.fc1{sfx}",
                "ff.net.2": f"{jb}.x_block.mlp.fc2{sfx}",
                "attn.to_add_out": f"{jb}.context_block.attn.proj{sfx}",
                "attn.norm_added_q": f"{jb}.context_block.attn.ln_q{sfx}",
                "attn.norm_added_k": f"{jb}.context_block.attn.ln_k{sfx}",
                "norm1_context.linear": f"{jb}.context_block.adaLN_modulation.1{sfx}",
                "ff_context.net.0.proj": f"{jb}.context_block.mlp.fc1{sfx}",
                "ff_context.net.2": f"{jb}.context_block.mlp.fc2{sfx}",
            }
            if sub in rev_jb:
                return rev_jb[sub]
        return clean

    # ------------------------------------------------------------------
    # Family 3: Wan 2.1 / Wan 2.2 (`blocks.*.self_attn.*` <-> `blocks.*.attn1.*`)
    # ------------------------------------------------------------------
    if fam == "wan":
        if dir_norm == "comfy_to_diffusers":
            if clean == "head.modulation":
                return "scale_shift_table"
            if clean == "img_emb.emb_pos":
                return "condition_embedder.image_embedder.pos_embed"
            if stem in _WAN_TOP_C2D:
                return f"{_WAN_TOP_C2D[stem]}{sfx}"
            m_wb = re.match(r"^blocks\.(\d+)\.(.+)$", clean)
            if m_wb and m_wb.group(2) == "modulation":
                return f"blocks.{m_wb.group(1)}.scale_shift_table"
            m_ws = re.match(r"^blocks\.(\d+)\.(.+)$", stem)
            if m_ws:
                idx, sub = m_ws.group(1), m_ws.group(2)
                wb = f"blocks.{idx}"
                if sub == "self_attn.qkv":
                    return (f"{wb}.attn1.to_q{sfx}", f"{wb}.attn1.to_k{sfx}", f"{wb}.attn1.to_v{sfx}")
                if sub == "cross_attn.kv":
                    return (f"{wb}.attn2.to_k{sfx}", f"{wb}.attn2.to_v{sfx}")
                w_map = {
                    "self_attn.q": f"{wb}.attn1.to_q{sfx}",
                    "self_attn.k": f"{wb}.attn1.to_k{sfx}",
                    "self_attn.v": f"{wb}.attn1.to_v{sfx}",
                    "self_attn.o": f"{wb}.attn1.to_out.0{sfx}",
                    "self_attn.norm_q": f"{wb}.attn1.norm_q{sfx}",
                    "self_attn.norm_k": f"{wb}.attn1.norm_k{sfx}",
                    "cross_attn.q": f"{wb}.attn2.to_q{sfx}",
                    "cross_attn.k": f"{wb}.attn2.to_k{sfx}",
                    "cross_attn.v": f"{wb}.attn2.to_v{sfx}",
                    "cross_attn.o": f"{wb}.attn2.to_out.0{sfx}",
                    "cross_attn.norm_q": f"{wb}.attn2.norm_q{sfx}",
                    "cross_attn.norm_k": f"{wb}.attn2.norm_k{sfx}",
                    "cross_attn.k_img": f"{wb}.attn2.add_k_proj{sfx}",
                    "cross_attn.v_img": f"{wb}.attn2.add_v_proj{sfx}",
                    "cross_attn.norm_k_img": f"{wb}.attn2.norm_added_k{sfx}",
                    "norm3": f"{wb}.norm2{sfx}",
                    "ffn.0": f"{wb}.ffn.net.0.proj{sfx}",
                    "ffn.2": f"{wb}.ffn.net.2{sfx}",
                }
                if sub in w_map:
                    return w_map[sub]
            return clean

        if clean == "scale_shift_table":
            return "head.modulation"
        if clean == "condition_embedder.image_embedder.pos_embed":
            return "img_emb.emb_pos"
        if stem in _WAN_TOP_D2C:
            return f"{_WAN_TOP_D2C[stem]}{sfx}"
        m_wb = re.match(r"^blocks\.(\d+)\.(.+)$", clean)
        if m_wb and m_wb.group(2) == "scale_shift_table":
            return f"blocks.{m_wb.group(1)}.modulation"
        m_ws = re.match(r"^blocks\.(\d+)\.(.+)$", stem)
        if m_ws:
            idx, sub = m_ws.group(1), m_ws.group(2)
            wb = f"blocks.{idx}"
            rev_w = {
                "attn1.to_q": f"{wb}.self_attn.q{sfx}",
                "attn1.to_k": f"{wb}.self_attn.k{sfx}",
                "attn1.to_v": f"{wb}.self_attn.v{sfx}",
                "attn1.to_out.0": f"{wb}.self_attn.o{sfx}",
                "attn1.norm_q": f"{wb}.self_attn.norm_q{sfx}",
                "attn1.norm_k": f"{wb}.self_attn.norm_k{sfx}",
                "attn2.to_q": f"{wb}.cross_attn.q{sfx}",
                "attn2.to_k": f"{wb}.cross_attn.k{sfx}",
                "attn2.to_v": f"{wb}.cross_attn.v{sfx}",
                "attn2.to_out.0": f"{wb}.cross_attn.o{sfx}",
                "attn2.norm_q": f"{wb}.cross_attn.norm_q{sfx}",
                "attn2.norm_k": f"{wb}.cross_attn.norm_k{sfx}",
                "attn2.add_k_proj": f"{wb}.cross_attn.k_img{sfx}",
                "attn2.add_v_proj": f"{wb}.cross_attn.v_img{sfx}",
                "attn2.norm_added_k": f"{wb}.cross_attn.norm_k_img{sfx}",
                "norm2": f"{wb}.norm3{sfx}",
                "ffn.net.0.proj": f"{wb}.ffn.0{sfx}",
                "ffn.net.2": f"{wb}.ffn.2{sfx}",
            }
            if sub in rev_w:
                return rev_w[sub]
        return clean

    # ------------------------------------------------------------------
    # Family 4: MiniMax-H3 (`blocks.*` <-> `transformer_blocks.*`)
    # ------------------------------------------------------------------
    if fam == "minimax_h3":
        if dir_norm == "comfy_to_diffusers":
            if stem in _MINIMAX_TOP_C2D:
                return f"{_MINIMAX_TOP_C2D[stem]}{sfx}"
            for src_r, dst_r in (
                ("token_refiner.blocks", "token_refiner.refiner_blocks"),
                ("blocks", "transformer_blocks"),
            ):
                m_mm = re.match(rf"^{re.escape(src_r)}\.(\d+)\.(.+)$", stem)
                if m_mm:
                    idx, sub = m_mm.group(1), m_mm.group(2)
                    dp = f"{dst_r}.{idx}"
                    if sub in ("attn.qkv_proj", "attn.qkv"):
                        return (f"{dp}.attn.to_q{sfx}", f"{dp}.attn.to_k{sfx}", f"{dp}.attn.to_v{sfx}")
                    mm_map = {
                        "attn.out_proj": f"{dp}.attn.to_out.0{sfx}",
                        "attn.q_norm": f"{dp}.attn.norm_q{sfx}",
                        "attn.k_norm": f"{dp}.attn.norm_k{sfx}",
                        "mlp.fc1": f"{dp}.ff.net.0.proj{sfx}",
                        "mlp.fc2": f"{dp}.ff.net.2{sfx}",
                        "adaln_proj.linear": f"{dp}.adaln_proj.linear{sfx}",
                        "norm1": f"{dp}.norm1{sfx}",
                        "norm2": f"{dp}.norm2{sfx}",
                    }
                    if sub in mm_map:
                        return mm_map[sub]
            return clean

        if stem in _MINIMAX_TOP_D2C:
            return f"{_MINIMAX_TOP_D2C[stem]}{sfx}"
        for src_r, dst_r in (
            ("token_refiner.refiner_blocks", "token_refiner.blocks"),
            ("transformer_blocks", "blocks"),
        ):
            m_mm = re.match(rf"^{re.escape(src_r)}\.(\d+)\.(.+)$", stem)
            if m_mm:
                idx, sub = m_mm.group(1), m_mm.group(2)
                dp = f"{dst_r}.{idx}"
                if sub in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_qkv"):
                    return f"{dp}.attn.qkv_proj{sfx}"
                rev_mm = {
                    "attn.to_out.0": f"{dp}.attn.out_proj{sfx}",
                    "attn.norm_q": f"{dp}.attn.q_norm{sfx}",
                    "attn.norm_k": f"{dp}.attn.k_norm{sfx}",
                    "ff.net.0.proj": f"{dp}.mlp.fc1{sfx}",
                    "ff.net.2": f"{dp}.mlp.fc2{sfx}",
                    "adaln_proj.linear": f"{dp}.adaln_proj.linear{sfx}",
                    "norm1": f"{dp}.norm1{sfx}",
                    "norm2": f"{dp}.norm2{sfx}",
                }
                if sub in rev_mm:
                    return rev_mm[sub]
        return clean

    # ------------------------------------------------------------------
    # Family 5: Z-Image / Lumina2 (`layers.*.attention.qkv` <-> `to_q/k/v`)
    # ------------------------------------------------------------------
    if fam == "zimage":
        for grp in ("layers", "noise_refiner", "context_refiner"):
            m_zi = re.match(rf"^{grp}\.(\d+)\.(.+)$", stem)
            if m_zi:
                idx, sub = m_zi.group(1), m_zi.group(2)
                zp = f"{grp}.{idx}"
                if dir_norm == "comfy_to_diffusers":
                    if sub == "attention.qkv":
                        return (f"{zp}.attention.to_q{sfx}", f"{zp}.attention.to_k{sfx}", f"{zp}.attention.to_v{sfx}")
                    if sub == "feed_forward.w13":
                        return (f"{zp}.feed_forward.w1{sfx}", f"{zp}.feed_forward.w3{sfx}")
                    zi_map = {
                        "attention.out": f"{zp}.attention.to_out.0{sfx}",
                        "attention.q_norm": f"{zp}.attention.norm_q{sfx}",
                        "attention.k_norm": f"{zp}.attention.norm_k{sfx}",
                    }
                    if sub in zi_map:
                        return zi_map[sub]
                else:
                    if sub in ("attention.to_q", "attention.to_k", "attention.to_v"):
                        return f"{zp}.attention.qkv{sfx}"
                    if sub in ("feed_forward.w1", "feed_forward.w3"):
                        return f"{zp}.feed_forward.w13{sfx}"
                    rev_zi = {
                        "attention.to_out.0": f"{zp}.attention.out{sfx}",
                        "attention.norm_q": f"{zp}.attention.q_norm{sfx}",
                        "attention.norm_k": f"{zp}.attention.k_norm{sfx}",
                    }
                    if sub in rev_zi:
                        return rev_zi[sub]
        return clean

    # ------------------------------------------------------------------
    # Family 6: LTX-Video / LTX-2.5, CogVideoX, Qwen-Image, Krea 2, MOSS
    # ------------------------------------------------------------------
    if fam == "ltxv":
        if dir_norm == "comfy_to_diffusers":
            if stem == "patchify_proj":
                return f"proj_in{sfx}"
            m_ltx = re.match(r"^(?:blocks|transformer_blocks)\.(\d+)\.(attn1|attn2|audio_attn1|audio_attn2)\.qkv$", stem)
            if m_ltx:
                idx, attn_sub = m_ltx.group(1), m_ltx.group(2)
                tp = f"transformer_blocks.{idx}.{attn_sub}"
                return (f"{tp}.to_q{sfx}", f"{tp}.to_k{sfx}", f"{tp}.to_v{sfx}")
            return clean.replace(".q_norm.", ".norm_q.").replace(".k_norm.", ".norm_k.")
        if stem == "proj_in":
            return f"patchify_proj{sfx}"
        return clean.replace(".norm_q.", ".q_norm.").replace(".norm_k.", ".k_norm.")

    if fam == "cogvideox":
        if dir_norm == "comfy_to_diffusers":
            m_cv = re.match(r"^blocks\.(\d+)\.(.+)$", stem)
            if m_cv:
                idx, sub = m_cv.group(1), m_cv.group(2)
                tb = f"transformer_blocks.{idx}"
                if sub in ("attn1.qkv", "qkv"):
                    return (f"{tb}.attn1.to_q{sfx}", f"{tb}.attn1.to_k{sfx}", f"{tb}.attn1.to_v{sfx}")
                cv_map = {
                    "q": f"{tb}.attn1.to_q{sfx}",
                    "k": f"{tb}.attn1.to_k{sfx}",
                    "v": f"{tb}.attn1.to_v{sfx}",
                    "attn_out": f"{tb}.attn1.to_out.0{sfx}",
                    "norm_q": f"{tb}.attn1.norm_q{sfx}",
                    "norm_k": f"{tb}.attn1.norm_k{sfx}",
                    "ff.0": f"{tb}.ff.net.0.proj{sfx}",
                    "ff.2": f"{tb}.ff.net.2{sfx}",
                }
                if sub in cv_map:
                    return cv_map[sub]
        else:
            m_cv = re.match(r"^transformer_blocks\.(\d+)\.(.+)$", stem)
            if m_cv:
                idx, sub = m_cv.group(1), m_cv.group(2)
                cb = f"blocks.{idx}"
                rev_cv = {
                    "attn1.to_q": f"{cb}.q{sfx}",
                    "attn1.to_k": f"{cb}.k{sfx}",
                    "attn1.to_v": f"{cb}.v{sfx}",
                    "attn1.to_out.0": f"{cb}.attn_out{sfx}",
                    "attn1.norm_q": f"{cb}.norm_q{sfx}",
                    "attn1.norm_k": f"{cb}.norm_k{sfx}",
                    "ff.net.0.proj": f"{cb}.ff.0{sfx}",
                    "ff.net.2": f"{cb}.ff.2{sfx}",
                }
                if sub in rev_cv:
                    return rev_cv[sub]
        return clean

    if fam == "qwen_image":
        m_qw = re.match(r"^(blocks|transformer_blocks)\.(\d+)\.(.+)$", stem)
        if m_qw:
            root_b, idx, sub = m_qw.group(1), m_qw.group(2), m_qw.group(3)
            if dir_norm == "comfy_to_diffusers":
                tb = f"transformer_blocks.{idx}"
                if sub in ("attn.qkv", "img_attn.qkv"):
                    return (f"{tb}.attn.to_q{sfx}", f"{tb}.attn.to_k{sfx}", f"{tb}.attn.to_v{sfx}")
                if sub in ("attn.add_qkv_proj", "txt_attn.qkv"):
                    return (f"{tb}.attn.add_q_proj{sfx}", f"{tb}.attn.add_k_proj{sfx}", f"{tb}.attn.add_v_proj{sfx}")
                if sub in ("img_mlp.gate_up", "mlp.gate_up"):
                    return (f"{tb}.mlp.gate_layer{sfx}", f"{tb}.mlp.proj{sfx}")
                qw_map = {
                    "attn.out": f"{tb}.attn.to_out.0{sfx}",
                    "attn.proj": f"{tb}.attn.to_out.0{sfx}",
                    "attn.add_out_proj": f"{tb}.attn.to_add_out{sfx}",
                    "txt_attn.proj": f"{tb}.attn.to_add_out{sfx}",
                    "attn.q_norm": f"{tb}.attn.norm_q{sfx}",
                    "attn.k_norm": f"{tb}.attn.norm_k{sfx}",
                    "attn.add_q_norm": f"{tb}.attn.norm_added_q{sfx}",
                    "attn.add_k_norm": f"{tb}.attn.norm_added_k{sfx}",
                    "img_mlp.down": f"{tb}.mlp.out{sfx}",
                    "mlp.down": f"{tb}.mlp.out{sfx}",
                }
                if sub in qw_map:
                    return qw_map[sub]
                if root_b == "blocks":
                    return f"{tb}.{sub}{sfx}"
            else:
                cb = f"blocks.{idx}"
                if sub in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_qkv"):
                    return f"{cb}.attn.qkv{sfx}"
                if sub in ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_added_qkv"):
                    return f"{cb}.attn.add_qkv_proj{sfx}"
                if sub in ("mlp.gate_layer", "mlp.proj"):
                    return f"{cb}.img_mlp.gate_up{sfx}"
                rev_qw = {
                    "attn.to_out.0": f"{cb}.attn.out{sfx}",
                    "attn.to_add_out": f"{cb}.attn.add_out_proj{sfx}",
                    "attn.norm_q": f"{cb}.attn.q_norm{sfx}",
                    "attn.norm_k": f"{cb}.attn.k_norm{sfx}",
                    "attn.norm_added_q": f"{cb}.attn.add_q_norm{sfx}",
                    "attn.norm_added_k": f"{cb}.attn.add_k_norm{sfx}",
                    "mlp.out": f"{cb}.img_mlp.down{sfx}",
                }
                if sub in rev_qw:
                    return rev_qw[sub]
                if root_b == "transformer_blocks":
                    return f"{cb}.{sub}{sfx}"
        return clean

    if fam == "krea":
        m_kr = re.match(r"^(blocks|transformer_blocks)\.(\d+)\.(.+)$", stem)
        if m_kr:
            _root_b, idx, sub = m_kr.group(1), m_kr.group(2), m_kr.group(3)
            if dir_norm == "comfy_to_diffusers":
                if sub == "attn.wqkv":
                    return (
                        f"blocks.{idx}.attn.wq{sfx}",
                        f"blocks.{idx}.attn.wk{sfx}",
                        f"blocks.{idx}.attn.wv{sfx}",
                    )
                if sub == "attn.qkv":
                    return (
                        f"transformer_blocks.{idx}.attn.to_q{sfx}",
                        f"transformer_blocks.{idx}.attn.to_k{sfx}",
                        f"transformer_blocks.{idx}.attn.to_v{sfx}",
                    )
                if sub == "mlp.gate_up":
                    return (f"blocks.{idx}.mlp.gate{sfx}", f"blocks.{idx}.mlp.up{sfx}")
            else:
                if sub in ("attn.wq", "attn.wk", "attn.wv"):
                    return f"blocks.{idx}.attn.wqkv{sfx}"
                if sub in ("attn.to_q", "attn.to_k", "attn.to_v"):
                    return f"blocks.{idx}.attn.qkv{sfx}"
                if sub in ("mlp.gate", "mlp.up"):
                    return f"blocks.{idx}.mlp.gate_up{sfx}"
        return clean

    if fam == "moss":
        for grp in ("text_embedder.layers", "layers"):
            m_ms = re.match(rf"^{re.escape(grp)}\.(\d+)\.(.+)$", stem)
            if m_ms:
                idx, sub = m_ms.group(1), m_ms.group(2)
                mp = f"{grp}.{idx}"
                if dir_norm == "comfy_to_diffusers" and sub == "proj.qkv":
                    return (f"{mp}.proj.q{sfx}", f"{mp}.proj.k{sfx}", f"{mp}.proj.v{sfx}")
                if dir_norm == "diffusers_to_comfy" and sub in ("proj.q", "proj.k", "proj.v"):
                    return f"{mp}.proj.qkv{sfx}"
        m_mb = re.match(r"^blocks\.(\d+)\.(.+)$", stem)
        if m_mb and dir_norm == "comfy_to_diffusers":
            idx, sub = m_mb.group(1), m_mb.group(2)
            mp = f"layers.{idx}"
            if sub == "attn.qkv":
                return (f"{mp}.proj.q{sfx}", f"{mp}.proj.k{sfx}", f"{mp}.proj.v{sfx}")
            if sub in ("attn.proj", "attn.out"):
                return f"{mp}.proj.o{sfx}"
        return clean

    return clean


# ==============================================================================
# 4. State-Dict Remapper & Direct In-Place DiT Module Mounter
# ==============================================================================


@dataclass
class GGUFRemapStats:
    """Telemetry from `remap_gguf_state_dict`."""

    family: str
    direction: str
    remapped_tensors: int = 0
    zero_dequant_splits: int = 0
    gpu_fallback_splits: int = 0
    zero_dequant_concats: int = 0
    gpu_fallback_concats: int = 0
    zero_dequant_swaps: int = 0


def _infer_split_sizes(
    total_rows: int,
    in_features: int,
    dst_keys: Tuple[str, ...],
    *,
    target_shapes: Mapping[str, Tuple[int, ...]],
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    src_key: str = "",
) -> List[int]:
    if split_hints:
        clean_src = strip_dit_prefix(src_key)
        stem_src, _ = _split_stem_param(clean_src)
        for cand_h in (src_key, clean_src, f"{stem_src}.weight", stem_src):
            if cand_h and cand_h in split_hints:
                s = [int(x) for x in split_hints[cand_h]]
                if sum(s) == total_rows:
                    return s
    if target_shapes:
        if all(dk in target_shapes for dk in dst_keys):
            s = [int(target_shapes[dk][0]) for dk in dst_keys]
            if sum(s) == total_rows:
                return s
        w_dst = [f"{_split_stem_param(dk)[0]}.weight" for dk in dst_keys]
        if all(wk in target_shapes for wk in w_dst):
            s = [int(target_shapes[wk][0]) for wk in w_dst]
            if sum(s) == total_rows:
                return s

    n_parts = len(dst_keys)
    if n_parts == 4 and any(
        _split_stem_param(dk)[0].endswith(".proj_mlp") for dk in dst_keys
    ):
        # FLUX.1 / FLUX.2 / Hunyuan single_blocks.i.linear1: `[Q=D, K=D, V=D, MLP=total_rows - 3*D]`
        qkv_dim = in_features
        mlp_dim = total_rows - 3 * qkv_dim
        if mlp_dim > 0:
            return [qkv_dim, qkv_dim, qkv_dim, mlp_dim]

    if n_parts == 3 and dst_keys:
        stem0, _ = _split_stem_param(dst_keys[0])
        is_qkv = stem0.endswith((".to_q", ".add_q_proj", ".wq", ".q_proj", ".q"))
        if is_qkv and in_features > 0:
            if total_rows == 3 * in_features:
                return [in_features, in_features, in_features]
            if in_features < total_rows < 3 * in_features and (total_rows - in_features) % 2 == 0:
                kv_dim = (total_rows - in_features) // 2
                if kv_dim > 0 and (in_features % kv_dim == 0):
                    gqa_ratio = in_features // kv_dim
                    if (total_rows % 3 != 0) or (2 <= gqa_ratio <= 8 and kv_dim >= 64):
                        return [in_features, kv_dim, kv_dim]

    if total_rows % n_parts == 0:
        each = total_rows // n_parts
        return [each] * n_parts
    raise ValueError(
        f"Cannot infer heterogeneous row split_sizes for {src_key!r} (total_rows={total_rows}, in={in_features}) -> "
        f"{dst_keys}; pass `target_model=...` or `split_hints={{key: [...]}}`."
    )


def _collect_target_shapes(target_model: Optional[torch.nn.Module]) -> Dict[str, Tuple[int, ...]]:
    shapes: Dict[str, Tuple[int, ...]] = {}
    if target_model is None:
        return shapes
    for p_n, p_t in target_model.named_parameters():
        shapes[strip_dit_prefix(p_n)] = tuple(int(d) for d in p_t.shape)
    for b_n, b_t in target_model.named_buffers():
        shapes[strip_dit_prefix(b_n)] = tuple(int(d) for d in b_t.shape)
    for m_n, sub in target_model.named_modules():
        clean_m = strip_dit_prefix(m_n)
        if isinstance(sub, RayGGUFLinear) or (
            hasattr(sub, "qweight") and hasattr(sub, "in_features") and hasattr(sub, "out_features")
        ):
            shapes[f"{clean_m}.weight"] = (int(sub.out_features), int(sub.in_features))
            if getattr(sub, "bias", None) is not None:
                shapes[f"{clean_m}.bias"] = (int(sub.out_features),)
        elif isinstance(sub, torch.nn.Linear):
            shapes[f"{clean_m}.weight"] = (int(sub.out_features), int(sub.in_features))
            if sub.bias is not None:
                shapes[f"{clean_m}.bias"] = (int(sub.out_features),)
    return shapes


def remap_gguf_state_dict(
    state_dict: Mapping[str, Union[torch.Tensor, GGUFCompressedTensor]],
    *,
    family: Optional[str] = None,
    direction: str = "comfy_to_diffusers",
    target_model: Optional[torch.nn.Module] = None,
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: bool = False,
    fallback_dtype: torch.dtype = torch.bfloat16,
    require_256_multiple: bool = True,
) -> Tuple["OrderedDict[str, Union[torch.Tensor, GGUFCompressedTensor]]", GGUFRemapStats]:
    """Remaps an in-memory dictionary of `GGUFCompressedTensor` / `torch.Tensor` weights bidirectionally
    between `ComfyUI-GGUF` (`city96`) and `Diffusers` layouts with zero-dequantization `uint8` row slicing/fusion."""
    layout = detect_gguf_dit_layout(state_dict.keys(), arch_hint=family)
    fam = (family or layout.family).strip().lower()
    dir_norm = direction.strip().lower()
    if dir_norm == "auto":
        if target_model is not None:
            tgt_layout = detect_gguf_dit_layout(target_model, arch_hint=fam)
            dir_norm = "comfy_to_diffusers" if tgt_layout.dialect == "diffusers" else "diffusers_to_comfy"
        else:
            dir_norm = "comfy_to_diffusers" if layout.dialect == "comfy" else "diffusers_to_comfy"

    target_shapes = _collect_target_shapes(target_model)
    # Check whether target `single_transformer_blocks` keep fused `to_qkv_mlp_proj` (`Flux2Transformer2DModel`)
    single_split = True
    if target_shapes and any(".to_qkv_mlp_proj." in k for k in target_shapes):
        single_split = False

    stats = GGUFRemapStats(family=fam, direction=dir_norm)
    out: "OrderedDict[str, Union[torch.Tensor, GGUFCompressedTensor]]" = OrderedDict()

    if dir_norm == "comfy_to_diffusers":
        for raw_k, val in state_dict.items():
            clean_k = strip_dit_prefix(raw_k)
            mapped = remap_gguf_key(clean_k, family=fam, direction="comfy_to_diffusers", single_block_split=single_split)
            if isinstance(mapped, tuple):
                if isinstance(val, GGUFCompressedTensor):
                    sizes = _infer_split_sizes(
                        int(val.shape[0]),
                        int(val.shape[1]),
                        mapped,
                        target_shapes=target_shapes,
                        split_hints=split_hints,
                        src_key=clean_k,
                    )
                    parts, is_zd = split_gguf_compressed_rows(
                        val,
                        sizes,
                        names=mapped,
                        fallback_dtype=fallback_dtype,
                        require_256_multiple=require_256_multiple,
                        copy_bytes=True,
                    )
                    if is_zd:
                        stats.zero_dequant_splits += 1
                    else:
                        stats.gpu_fallback_splits += 1
                    for dk, p_comp in zip(mapped, parts):
                        out[dk] = p_comp
                        stats.remapped_tensors += 1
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

            # Optional lossless zero-dequant half-swaps (`MiniMax-H3` SwiGLU `mlp.fc1` & `AdaLayerNormContinuous`)
            need_swap = (
                fam == "minimax_h3"
                and swap_minimax_swiglu
                and clean_k.endswith((".mlp.fc1.weight", ".mlp.fc1.bias"))
            ) or (
                swap_final_adaln_halves
                and clean_k.endswith(("final_layer.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.1.bias"))
            )
            if need_swap:
                if isinstance(val, GGUFCompressedTensor) and len(val.shape) == 2:
                    swapped, ok_sw = swap_gguf_compressed_halves(
                        val, new_name=mapped, fallback_dtype=fallback_dtype, require_256_multiple=require_256_multiple
                    )
                    if ok_sw:
                        stats.zero_dequant_swaps += 1
                    out[mapped] = swapped
                elif isinstance(val, torch.Tensor) and int(val.shape[0]) % 2 == 0:
                    h0, h1 = val.chunk(2, dim=0)
                    out[mapped] = torch.cat([h1, h0], dim=0).contiguous()
                else:
                    out[mapped] = val
            else:
                if isinstance(val, GGUFCompressedTensor):
                    out[mapped] = GGUFCompressedTensor(
                        name=mapped,
                        qweight=val.qweight,
                        qtype=val.qtype,
                        shape=val.shape,
                        row_amax=val.row_amax,
                        inv_row_scale=val.inv_row_scale,
                    )
                else:
                    out[mapped] = val
            stats.remapped_tensors += 1
        return out, stats

    # Reverse direction: `diffusers_to_comfy` (groups split Q/K/V / MLP projections and fuses them in canonical order!)
    fusion_groups: "OrderedDict[str, List[Tuple[int, str, Union[torch.Tensor, GGUFCompressedTensor]]]]" = OrderedDict()
    direct_items: "OrderedDict[str, Tuple[str, Union[torch.Tensor, GGUFCompressedTensor]]]" = OrderedDict()

    for raw_k, val in state_dict.items():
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
        if need_swap:
            if isinstance(val, GGUFCompressedTensor) and len(val.shape) == 2:
                swapped, ok_sw = swap_gguf_compressed_halves(
                    val, new_name=dst_k, fallback_dtype=fallback_dtype, require_256_multiple=require_256_multiple
                )
                if ok_sw:
                    stats.zero_dequant_swaps += 1
                out[dst_k] = swapped
            elif isinstance(val, torch.Tensor) and int(val.shape[0]) % 2 == 0:
                h0, h1 = val.chunk(2, dim=0)
                out[dst_k] = torch.cat([h1, h0], dim=0).contiguous()
            else:
                out[dst_k] = val
        elif isinstance(val, GGUFCompressedTensor):
            out[dst_k] = GGUFCompressedTensor(
                name=dst_k,
                qweight=val.qweight,
                qtype=val.qtype,
                shape=val.shape,
                row_amax=val.row_amax,
                inv_row_scale=val.inv_row_scale,
            )
        else:
            out[dst_k] = val
        stats.remapped_tensors += 1

    for dst_k, entries in fusion_groups.items():
        entries_sorted = sorted(entries, key=lambda item: item[0])
        vals = [e[2] for e in entries_sorted]
        if all(isinstance(v, GGUFCompressedTensor) for v in vals):
            fused_c, ok_cat = concat_gguf_compressed_rows(
                vals,  # type: ignore[arg-type]
                name=dst_k,
                fallback_dtype=fallback_dtype,
                require_256_multiple=require_256_multiple,
            )
            if ok_cat:
                stats.zero_dequant_concats += 1
            else:
                stats.gpu_fallback_concats += 1
            out[dst_k] = fused_c
        else:
            dense_parts = [
                v.unpack(fallback_dtype) if isinstance(v, GGUFCompressedTensor) else v for v in vals
            ]
            out[dst_k] = torch.cat(dense_parts, dim=0).contiguous()
        stats.remapped_tensors += 1

    return out, stats


@dataclass
class GGUFMountReport:
    """Summary returned by `mount_gguf_into_dit`."""

    family: str
    source_dialect: str
    target_dialect: str
    direction: str
    mounted_linears: int = 0
    mounted_parameters: int = 0
    zero_dequant_splits: int = 0
    zero_dequant_swaps: int = 0
    zero_dequant_concats: int = 0
    gpu_fallback_splits: int = 0
    missing_keys: List[str] = field(default_factory=list)
    unexpected_keys: List[str] = field(default_factory=list)


def _replace_submodule(root: torch.nn.Module, dotted_path: str, new_mod: torch.nn.Module) -> None:
    if "." not in dotted_path:
        parent = root
        leaf = dotted_path
    else:
        p_path, leaf = dotted_path.rsplit(".", 1)
        parent = root
        for seg in p_path.split("."):
            if isinstance(parent, torch.nn.ModuleDict):
                parent = parent[seg]
            elif seg.isdigit() and isinstance(parent, (torch.nn.ModuleList, torch.nn.Sequential)):
                parent = parent[int(seg)]
            else:
                parent = getattr(parent, seg)
    if isinstance(parent, torch.nn.ModuleDict):
        old_mod = parent[leaf] if leaf in parent else None
        parent[leaf] = new_mod
    elif leaf.isdigit() and isinstance(parent, (torch.nn.ModuleList, torch.nn.Sequential)):
        old_mod = parent[int(leaf)]
        parent[int(leaf)] = new_mod
    else:
        old_mod = getattr(parent, leaf, None)
        setattr(parent, leaf, new_mod)
    if isinstance(old_mod, torch.nn.Module) and old_mod is not new_mod:
        for sub in root.modules():
            for alias_k, alias_v in list(sub._modules.items()):
                if alias_v is old_mod:
                    sub._modules[alias_k] = new_mod


def mount_gguf_into_dit(
    model: torch.nn.Module,
    reader_or_path: Union[str, os.PathLike[str], RayGGUFReader],
    *,
    family: Optional[str] = None,
    direction: str = "auto",
    device: Union[str, torch.device] = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_mode: str = "auto",
    cache_quantized_weight: bool = False,
    keep_fp32_patterns: Sequence[str] = (),
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: Optional[bool] = None,
    require_256_multiple: bool = True,
    strict: bool = False,
) -> GGUFMountReport:
    """Streams a GGUF checkpoint (`ComfyUI-GGUF` or `Diffusers`) directly into `model` (`meta`, CPU, or GPU),
    replacing linear layers with compressed `RayGGUFLinear`s via zero-dequantization super-block slicing."""
    dev = torch.device(device)
    owns_reader = not isinstance(reader_or_path, RayGGUFReader)
    rdr: RayGGUFReader = open_gguf(reader_or_path) if owns_reader else reader_or_path  # type: ignore[arg-type]

    try:
        src_layout = detect_gguf_dit_layout(rdr, arch_hint=family)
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

        # Stream GGUF tensors once onto `dev` keeping quantized matrices compressed (`GGUFCompressedTensor`)
        raw_loaded: "OrderedDict[str, Union[torch.Tensor, GGUFCompressedTensor]]" = OrderedDict()
        for ti in rdr.tensors:
            raw_loaded[ti.orig_name] = rdr.load_gguf_parameter(
                ti,
                device=dev,
                compute_dtype=compute_dtype,
                keep_fp32_patterns=keep_fp32_patterns,
            )

        if dir_norm == "identity":
            mapped_sd: "OrderedDict[str, Union[torch.Tensor, GGUFCompressedTensor]]" = OrderedDict(
                (strip_dit_prefix(k), v) for k, v in raw_loaded.items()
            )
            r_stats = GGUFRemapStats(family=fam, direction="identity", remapped_tensors=len(mapped_sd))
        else:
            mapped_sd, r_stats = remap_gguf_state_dict(
                raw_loaded,
                family=fam,
                direction=dir_norm,
                target_model=model,
                swap_minimax_swiglu=swap_minimax_swiglu,
                swap_final_adaln_halves=bool(swap_final_adaln_halves),
                fallback_dtype=compute_dtype,
                require_256_multiple=require_256_multiple,
            )
        del raw_loaded

        mod_dict: Dict[str, torch.nn.Module] = {strip_dit_prefix(k): m for k, m in model.named_modules() if k}
        param_map: Dict[str, Tuple[torch.nn.Module, str, bool]] = {}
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
        mounted_linears = 0
        mounted_params = 0
        explicit_fp32_only = tuple(keep_fp32_patterns)

        # 1. Mount `RayGGUFLinear` on all matched `nn.Linear` / `RayGGUFLinear` submodules
        for mod_name, sub_m in list(mod_dict.items()):
            if not isinstance(sub_m, (torch.nn.Linear, RayGGUFLinear)):
                continue
            w_key = f"{mod_name}.weight"
            b_key = f"{mod_name}.bias"
            if w_key not in mapped_sd:
                continue
            w_entry = mapped_sd[w_key]
            consumed.add(w_key)

            keep_fp32_mod = should_keep_fp32_parameter(mod_name, extra_patterns=keep_fp32_patterns)
            bias_dt = torch.float32 if keep_fp32_mod else compute_dtype

            b_tensor: Optional[torch.Tensor] = None
            if b_key in mapped_sd:
                b_entry = mapped_sd[b_key]
                consumed.add(b_key)
                b_tensor = (
                    b_entry.unpack(bias_dt)
                    if isinstance(b_entry, GGUFCompressedTensor)
                    else b_entry.to(device=dev, dtype=bias_dt)
                )

            # Keep `RayGGUFLinear.compute_dtype` aligned with model activation `compute_dtype`
            # (unless explicitly forced via `keep_fp32_patterns`) so intermediate activations stay BF16/FP16.
            force_lin_fp32 = bool(explicit_fp32_only) and should_keep_fp32_parameter(
                mod_name, extra_patterns=explicit_fp32_only, include_defaults=False
            )
            lin_dt = torch.float32 if force_lin_fp32 else compute_dtype

            if isinstance(w_entry, GGUFCompressedTensor):
                new_lin = RayGGUFLinear.from_compressed(
                    w_entry,
                    bias=b_tensor,
                    compute_dtype=lin_dt,
                    quant_mode=quant_mode,
                    cache_quantized_weight=cache_quantized_weight,
                )
            else:
                plain_qt = _TORCH_DTYPE_TO_PLAIN_QTYPE.get(w_entry.dtype, GGMLQuantizationType.BF16)
                out_f = int(w_entry.shape[0])
                in_f = int(w_entry.numel()) // out_f
                plain_qmode = "bf16" if quant_mode.strip().lower() == "auto" else quant_mode
                new_lin = RayGGUFLinear(
                    in_features=in_f,
                    out_features=out_f,
                    qweight=w_entry.reshape(out_f, in_f),
                    qtype=plain_qt,
                    bias=b_tensor,
                    compute_dtype=lin_dt,
                    quant_mode=plain_qmode,
                    cache_quantized_weight=cache_quantized_weight,
                    orig_weight_shape=tuple(int(d) for d in w_entry.shape),
                )
            _replace_submodule(model, mod_name, new_lin)
            mounted_linears += 1
            # Remove replaced module's old `.weight`/`.bias` from `param_map`
            param_map.pop(w_key, None)
            param_map.pop(b_key, None)

        # 2. Mount remaining non-linear parameters & buffers (Conv2d/3d patchifiers, RMSNorms, tables, pos_embed)
        for p_key, (owner_mod, attr_name, is_param) in list(param_map.items()):
            cand_key = p_key
            if cand_key not in mapped_sd:
                # Handle `.scale` <-> `.weight` norm attribute aliases automatically
                if cand_key.endswith(".scale") and (cand_key[: -len(".scale")] + ".weight") in mapped_sd:
                    cand_key = cand_key[: -len(".scale")] + ".weight"
                elif cand_key.endswith(".weight") and (cand_key[: -len(".weight")] + ".scale") in mapped_sd:
                    cand_key = cand_key[: -len(".weight")] + ".scale"
                else:
                    continue
            val_entry = mapped_sd[cand_key]
            consumed.add(cand_key)

            force_p_fp32 = bool(explicit_fp32_only) and should_keep_fp32_parameter(
                p_key, extra_patterns=explicit_fp32_only, include_defaults=False
            )
            # Standard ATen `nn.LayerNorm` / `nn.RMSNorm` / `nn.GroupNorm` require `weight.dtype == input.dtype`,
            # and additive tables (`scale_shift_table`, `pad_token`) must match `compute_dtype` to avoid upcasting
            # BF16/FP16 hidden states to FP32 mid-block.
            aten_strict_norm = isinstance(owner_mod, (torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.GroupNorm))
            additive_table = any(tok in p_key.lower() for tok in ("scale_shift_table", "pad_token", "pos_embed"))
            if force_p_fp32:
                target_dt = torch.float32
            elif aten_strict_norm or additive_table:
                target_dt = compute_dtype
            else:
                keep_fp32_p = should_keep_fp32_parameter(p_key, extra_patterns=keep_fp32_patterns)
                target_dt = torch.float32 if keep_fp32_p else compute_dtype

            if isinstance(val_entry, GGUFCompressedTensor):
                t_val = val_entry.unpack(target_dt)
            else:
                t_val = val_entry.to(device=dev, dtype=target_dt) if val_entry.is_floating_point() else val_entry.to(device=dev)

            existing_t = getattr(owner_mod, attr_name)
            if existing_t is not None and tuple(existing_t.shape) != tuple(t_val.shape) and existing_t.numel() == t_val.numel():
                t_val = t_val.reshape(existing_t.shape)

            if is_param:
                setattr(owner_mod, attr_name, torch.nn.Parameter(t_val.contiguous(), requires_grad=False))
            else:
                owner_mod.register_buffer(attr_name, t_val.contiguous())
            mounted_params += 1

        # Materialize any remaining `meta` non-persistent / RoPE `inv_freq` buffers so `with torch.device("meta"):` models run cleanly
        from ._safetensors import materialize_meta_buffers

        materialize_meta_buffers(model, dev)

        missing_keys = sorted(
            k
            for k in param_map.keys()
            if k not in consumed
            and k not in non_persistent_keys
            and not (k.endswith(".scale") and (k[:-6] + ".weight") in consumed)
            and not (k.endswith(".weight") and (k[:-7] + ".scale") in consumed)
        )
        unexpected_keys = sorted(k for k in mapped_sd.keys() if k not in consumed)

        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"Strict GGUF mount failed (family={fam!r}, direction={dir_norm!r}): "
                f"missing={missing_keys[:10]}, unexpected={unexpected_keys[:10]}"
            )

        report = GGUFMountReport(
            family=fam,
            source_dialect=src_layout.dialect,
            target_dialect=tgt_layout.dialect,
            direction=dir_norm,
            mounted_linears=mounted_linears,
            mounted_parameters=mounted_params,
            zero_dequant_splits=r_stats.zero_dequant_splits + r_stats.zero_dequant_concats + r_stats.zero_dequant_swaps,
            zero_dequant_swaps=r_stats.zero_dequant_swaps,
            zero_dequant_concats=r_stats.zero_dequant_concats,
            gpu_fallback_splits=r_stats.gpu_fallback_splits + r_stats.gpu_fallback_concats,
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
        )
        model._gguf_compute_dtype = compute_dtype  # type: ignore[attr-defined]
        model._ray_gguf_report = report  # type: ignore[attr-defined]
        return report
    finally:
        if owns_reader:
            rdr.close()


from ._safetensors import instantiate_model_on_meta as _instantiate_dit_on_meta


def load_gguf_dit(
    gguf_path_or_reader: Union[str, os.PathLike[str], RayGGUFReader, torch.nn.Module],
    model: Optional[Union[torch.nn.Module, Any, str, os.PathLike[str], RayGGUFReader]] = None,
    *,
    family: Optional[str] = None,
    direction: str = "auto",
    device: Union[str, torch.device] = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_mode: str = "auto",
    cache_quantized_weight: bool = False,
    keep_fp32_patterns: Sequence[str] = (),
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: Optional[bool] = None,
    require_256_multiple: bool = True,
    strict: bool = False,
    install_attention: bool = True,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    dense_blocks: Optional[Sequence[int]] = None,
    bind_qkv_hooks: bool = True,
    lora_paths: Optional[
        Union[
            str,
            os.PathLike[str],
            Mapping[str, torch.Tensor],
            Sequence[Union[str, os.PathLike[str], Mapping[str, torch.Tensor]]],
        ]
    ] = None,
    lora_strengths: Union[float, Sequence[float]] = 1.0,
    adaln_t_table_path: Optional[Union[str, os.PathLike[str]]] = None,
    vram_budget_gib: Optional[float] = None,
    num_resident_blocks: Optional[int] = None,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    return_report: bool = False,
) -> Union[torch.nn.Module, Tuple[torch.nn.Module, GGUFMountReport]]:
    """Public one-call GGUF DiT loader:
      1. Accepts either `(gguf_path, model_or_builder)` or `(model, gguf_path)` (`meta`, CPU, or GPU `nn.Module`,
         or a `Callable` class/factory instantiated automatically on `torch.device("meta")` with `0 B` host RAM spike).
      2. Streams compressed GGUF tensors directly from `mmap` into `RayGGUFLinear`s (`SM120a MXFP8` / `SM89+ FP8` / `SM80 BF16`)
         with bidirectional `ComfyUI-GGUF <-> Diffusers` remapping & zero-dequantization super-block row slicing.
      3. Binds shared QKV quantization hooks (`-66.7%` activation quant traffic at `MaxDiff = 0.0`), optional zero-merge
         `.safetensors` LoRA side-branches, optional VRAM-budgeted `GGUFBlockPrefetcher`, and family-matched
         `install_*_attention` across all `12` DiT families (`flux`, `flux2`, `sd3`, `wan`, `hunyuan_video`,
         `minimax_h3`, `ltxv`, `zimage`, `cogvideox`, `qwen_image`, `krea`, `moss`).
    """
    from .gguf import GGUFBlockPrefetcher, attach_gguf_lora, bind_all_gguf_qkv_hooks
    from .integrations import install_dit_attention

    if isinstance(gguf_path_or_reader, torch.nn.Module):
        if model is None:
            raise ValueError("Expected `gguf_path_or_reader` when first argument is an `nn.Module`.")
        dit_arg: Any = gguf_path_or_reader
        src_arg: Union[str, os.PathLike[str], RayGGUFReader] = model  # type: ignore[assignment]
    else:
        src_arg = gguf_path_or_reader
        dit_arg = model

    if dit_arg is None:
        raise ValueError(
            "load_gguf_dit requires `model` (an `nn.Module` on `meta`/CPU/GPU or a `Callable` model class/builder)."
        )

    owns_reader = not isinstance(src_arg, RayGGUFReader)
    rdr: RayGGUFReader = open_gguf(src_arg) if owns_reader else src_arg  # type: ignore[arg-type]
    try:
        if isinstance(dit_arg, torch.nn.Module):
            dit = dit_arg
        elif callable(dit_arg):
            dit = _instantiate_dit_on_meta(dit_arg, rdr.config)
        else:
            raise TypeError(f"Unsupported `model` argument of type {type(dit_arg).__name__}")

        report = mount_gguf_into_dit(
            dit,
            rdr,
            family=family,
            direction=direction,
            device=device,
            compute_dtype=compute_dtype,
            quant_mode=quant_mode,
            cache_quantized_weight=cache_quantized_weight,
            keep_fp32_patterns=keep_fp32_patterns,
            swap_minimax_swiglu=swap_minimax_swiglu,
            swap_final_adaln_halves=swap_final_adaln_halves,
            require_256_multiple=require_256_multiple,
            strict=strict,
        )
    finally:
        if owns_reader:
            rdr.close()

    if bind_qkv_hooks:
        bind_all_gguf_qkv_hooks(dit)

    if lora_paths is not None:
        paths_seq = (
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
            attach_gguf_lora(
                dit,
                lp,
                strength=ls,
                adapter_name="default" if idx == 0 else f"lora_{idx}",
                adaln_t_table=adaln_t_table_path if idx == 0 else None,
                append=(idx > 0),
                device=device,
                dtype=compute_dtype,
            )

    if vram_budget_gib is not None or num_resident_blocks is not None:
        pref = GGUFBlockPrefetcher(
            dit,
            vram_budget_gib=vram_budget_gib,
            num_resident_blocks=num_resident_blocks,
            device=device,
        )
        dit._ray_gguf_prefetcher = pref  # type: ignore[attr-defined]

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

    dit._ray_gguf_family = report.family  # type: ignore[attr-defined]
    dit._ray_gguf_report = report  # type: ignore[attr-defined]
    dit.eval()
    if return_report:
        return dit, report
    return dit


def release_gguf_dit_vram(
    model: torch.nn.Module,
    *,
    release_engine_workspace: bool = True,
) -> int:
    """Detaches prefetchers, LoRAs, and Ray Attention hooks on `model`, replaces GPU weights/parameters
    with `0 B` `meta` placeholders, and optionally frees engine workspace (`0 B` GPU VRAM residue)."""
    import gc
    from .functional import release_workspace
    from .gguf import detach_gguf_lora
    from .integrations import uninstall_dit_attention

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
    else:
        before = 0

    pref = getattr(model, "_ray_gguf_prefetcher", None)
    if pref is not None:
        try:
            pref.close(restore_to_gpu=False)
        except Exception:
            pass
        delattr(model, "_ray_gguf_prefetcher")

    try:
        detach_gguf_lora(model)
    except Exception:
        pass

    uninstall_dit_attention(model)

    for sub_m in model.modules():
        if isinstance(sub_m, RayGGUFLinear):
            sub_m.clear_loras()
            sub_m.clear_weight_cache()
            sub_m._prefetched_qweight = None
            sub_m._offloaded_exec_device = None
        for p_name, p_val in list(sub_m._parameters.items()):
            if p_val is not None and p_val.is_cuda:
                sub_m._parameters[p_name] = torch.nn.Parameter(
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
    "GGUF_DIT_FAMILIES",
    "GGUFLayoutInfo",
    "GGUFRemapStats",
    "GGUFMountReport",
    "can_byte_slice_gguf_rows",
    "gguf_row_nbytes",
    "slice_gguf_compressed_rows",
    "split_gguf_compressed_rows",
    "swap_gguf_compressed_halves",
    "concat_gguf_compressed_rows",
    "stream_sliced_gguf_linear",
    "stream_split_gguf_linears",
    "strip_dit_prefix",
    "detect_gguf_dit_layout",
    "remap_gguf_key",
    "remap_gguf_state_dict",
    "mount_gguf_into_dit",
    "load_gguf_dit",
    "release_gguf_dit_vram",
]
