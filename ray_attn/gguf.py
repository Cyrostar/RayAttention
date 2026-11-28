"""
Zero-Dependency Pure-Python `mmap` GGUF v2/v3 Binary Reader & Writer (`ray_attn/gguf.py`).

Uses strictly Python `stdlib` (`mmap`, `struct`, `json`, `os`, `gc`, `warnings`, `weakref`) + `torch`:
  - ZERO external runtime dependencies (`0` `gguf`, `0` `numpy`, `0` `safetensors`, `0` `accelerate`).
  - Parses GGUF `v2` & `v3` (little-endian and big-endian), KV metadata (`general.architecture`,
    `general.alignment`, embedded `config` JSON, `comfyui.name_mapping`, `comfy.gguf.orig_shape.*`),
    and `32`/`64`-byte-aligned tensor tables with lazy `O(1)` skipping over huge tokenizer arrays.
  - Streams raw quantized byte slices (full tensors or exact `dim=0` `row_slice` sub-ranges) directly
    from OS read-only `mmap` pages (`0 B` Windows pagefile commit charge) into `torch.uint8` CUDA
    buffers with `0` intermediate CPU heap `.copy()` spikes and deterministic `_mmap.close()` cleanup.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from enum import IntEnum
import gc
import json
import mmap
import os
import re
import struct
import sys
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import warnings
import weakref

import torch

GGUF_MAGIC: int = 0x46554747  # b"GGUF" in little-endian uint32
GGUF_MAGIC_BYTES: bytes = b"GGUF"
GGUF_SUPPORTED_VERSIONS: Tuple[int, int] = (2, 3)
GGUF_DEFAULT_ALIGNMENT: int = 32
GGUF_PREFERRED_ALIGNMENT: int = 64
GGUF_MAX_DIMS: int = 8
QK_K: int = 256


class GGUFEndian(IntEnum):
    LITTLE = 0
    BIG = 1


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLQuantizationType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41


# Canonical (block_size_elements, type_size_bytes) table matching ggml.h / gguf.constants
GGML_QUANT_SIZES: Dict[int, Tuple[int, int]] = {
    int(GGMLQuantizationType.F32): (1, 4),
    int(GGMLQuantizationType.F16): (1, 2),
    int(GGMLQuantizationType.Q4_0): (32, 2 + 16),
    int(GGMLQuantizationType.Q4_1): (32, 2 + 2 + 16),
    int(GGMLQuantizationType.Q5_0): (32, 2 + 4 + 16),
    int(GGMLQuantizationType.Q5_1): (32, 2 + 2 + 4 + 16),
    int(GGMLQuantizationType.Q8_0): (32, 2 + 32),
    int(GGMLQuantizationType.Q8_1): (32, 4 + 4 + 32),
    int(GGMLQuantizationType.Q2_K): (256, 2 + 2 + QK_K // 16 + QK_K // 4),
    int(GGMLQuantizationType.Q3_K): (256, 2 + QK_K // 4 + QK_K // 8 + 12),
    int(GGMLQuantizationType.Q4_K): (256, 2 + 2 + QK_K // 2 + 12),
    int(GGMLQuantizationType.Q5_K): (256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),
    int(GGMLQuantizationType.Q6_K): (256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16),
    int(GGMLQuantizationType.Q8_K): (256, 4 + QK_K + QK_K // 8),
    int(GGMLQuantizationType.IQ2_XXS): (256, 2 + QK_K // 4),
    int(GGMLQuantizationType.IQ2_XS): (256, 2 + QK_K // 4 + QK_K // 32),
    int(GGMLQuantizationType.IQ3_XXS): (256, 2 + QK_K // 4 + QK_K // 8),
    int(GGMLQuantizationType.IQ1_S): (256, 2 + QK_K // 8 + QK_K // 16),
    int(GGMLQuantizationType.IQ4_NL): (32, 2 + 16),
    int(GGMLQuantizationType.IQ3_S): (256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4),
    int(GGMLQuantizationType.IQ2_S): (256, 2 + QK_K // 4 + QK_K // 16),
    int(GGMLQuantizationType.IQ4_XS): (256, 2 + 2 + QK_K // 2 + QK_K // 64),
    int(GGMLQuantizationType.I8): (1, 1),
    int(GGMLQuantizationType.I16): (1, 2),
    int(GGMLQuantizationType.I32): (1, 4),
    int(GGMLQuantizationType.I64): (1, 8),
    int(GGMLQuantizationType.F64): (1, 8),
    int(GGMLQuantizationType.IQ1_M): (256, QK_K // 8 + QK_K // 16 + QK_K // 32),
    int(GGMLQuantizationType.BF16): (1, 2),
    int(GGMLQuantizationType.TQ1_0): (256, 2 + 4 * 13),
    int(GGMLQuantizationType.TQ2_0): (256, 2 + 64),
    int(GGMLQuantizationType.MXFP4): (32, 1 + 16),
    int(GGMLQuantizationType.NVFP4): (64, 4 + 32),
    int(GGMLQuantizationType.Q1_0): (128, 2 + 16),
}

_PLAIN_TORCH_DTYPES: Dict[int, torch.dtype] = {
    int(GGMLQuantizationType.F32): torch.float32,
    int(GGMLQuantizationType.F16): torch.float16,
    int(GGMLQuantizationType.BF16): torch.bfloat16,
    int(GGMLQuantizationType.F64): torch.float64,
    int(GGMLQuantizationType.I8): torch.int8,
    int(GGMLQuantizationType.I16): torch.int16,
    int(GGMLQuantizationType.I32): torch.int32,
    int(GGMLQuantizationType.I64): torch.int64,
}

_TORCH_TO_GGML_PLAIN: Dict[torch.dtype, GGMLQuantizationType] = {
    v: GGMLQuantizationType(k) for k, v in _PLAIN_TORCH_DTYPES.items()
}

# (struct format char, byte width) for fixed-size scalar GGUFValueType entries
_SCALAR_VTYPE_SPEC: Dict[GGUFValueType, Tuple[str, int]] = {
    GGUFValueType.UINT8: ("B", 1),
    GGUFValueType.INT8: ("b", 1),
    GGUFValueType.UINT16: ("H", 2),
    GGUFValueType.INT16: ("h", 2),
    GGUFValueType.UINT32: ("I", 4),
    GGUFValueType.INT32: ("i", 4),
    GGUFValueType.FLOAT32: ("f", 4),
    GGUFValueType.BOOL: ("b", 1),
    GGUFValueType.UINT64: ("Q", 8),
    GGUFValueType.INT64: ("q", 8),
    GGUFValueType.FLOAT64: ("d", 8),
}


def align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    """Rounds `offset` up to the next multiple of power-of-two `alignment`."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"GGUF alignment must be a non-zero power of two, got {alignment}")
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def ggml_quant_block_info(qtype: Union[int, GGMLQuantizationType]) -> Tuple[int, int]:
    """Returns `(block_size, type_size)` for a `GGMLQuantizationType`."""
    info = GGML_QUANT_SIZES.get(int(qtype))
    if info is None:
        raise ValueError(f"Unsupported or unknown GGMLQuantizationType: {int(qtype)}")
    return info


def ggml_is_quantized(qtype: Union[int, GGMLQuantizationType]) -> bool:
    """Returns `True` if `qtype` is a block-quantized format (`block_size > 1`)."""
    block_size, _ = ggml_quant_block_info(qtype)
    return block_size > 1


def ggml_type_to_torch_dtype(qtype: Union[int, GGMLQuantizationType]) -> Optional[torch.dtype]:
    """Returns the exact `torch.dtype` for unquantized scalar types, or `None` for quantized blocks."""
    return _PLAIN_TORCH_DTYPES.get(int(qtype))


def ggml_nbytes_for_elements(n_elements: int, qtype: Union[int, GGMLQuantizationType]) -> int:
    """Computes exact raw byte count for `n_elements` encoded with `qtype`."""
    block_size, type_size = ggml_quant_block_info(qtype)
    if n_elements < 0 or (n_elements % block_size) != 0:
        raise ValueError(
            f"Element count ({n_elements}) is not divisible by {GGMLQuantizationType(int(qtype)).name} "
            f"block_size ({block_size})"
        )
    return (n_elements // block_size) * type_size


def ggml_byte_shape(torch_shape: Sequence[int], qtype: Union[int, GGMLQuantizationType]) -> Tuple[int, ...]:
    """Converts logical row-major `torch_shape` into its packed `uint8` byte tensor shape."""
    block_size, type_size = ggml_quant_block_info(qtype)
    if not torch_shape:
        return (type_size,)
    inner = int(torch_shape[-1])
    if inner % block_size != 0:
        qname = GGMLQuantizationType(int(qtype)).name if int(qtype) in GGMLQuantizationType._value2member_map_ else str(qtype)
        raise ValueError(f"Innermost dimension ({inner}) is not divisible by {qname} block_size ({block_size})")
    return (*tuple(int(d) for d in torch_shape[:-1]), (inner // block_size) * type_size)


def _frombuffer_readonly_u8(mv: memoryview) -> torch.Tensor:
    """Wraps a read-only `memoryview` slice as a zero-copy `torch.uint8` CPU tensor without warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable", category=UserWarning)
        return torch.frombuffer(mv, dtype=torch.uint8)


class _StructCodec:
    """Pre-compiled endian-specific `struct.Struct` unpackers/packers for fast zero-overhead parsing."""

    __slots__ = ("prefix", "u32", "u64", "u64x2", "scalars")

    def __init__(self, endian: GGUFEndian) -> None:
        p = "<" if endian == GGUFEndian.LITTLE else ">"
        self.prefix = p
        self.u32 = struct.Struct(f"{p}I")
        self.u64 = struct.Struct(f"{p}Q")
        self.u64x2 = struct.Struct(f"{p}QQ")
        self.scalars: Dict[GGUFValueType, Tuple[struct.Struct, int]] = {
            vt: (struct.Struct(f"{p}{fmt}"), sz) for vt, (fmt, sz) in _SCALAR_VTYPE_SPEC.items()
        }


_CODEC_LE = _StructCodec(GGUFEndian.LITTLE)
_CODEC_BE = _StructCodec(GGUFEndian.BIG)


class GGUFLazyArray:
    """Zero-heap-bloat lazy view over large GGUF metadata arrays (e.g. `262K–515K` tokenizer tables).

    Holds only a `weakref` to the parent `RayGGUFReader` plus file byte coordinates, so `reader.close()`
    is never blocked by lingering `memoryview` exports. Materializes individual items or full Python
    lists on demand when indexed or `.to_list()` is called.
    """

    __slots__ = ("_reader_ref", "key", "elem_type", "count", "data_offset", "byte_length")

    def __init__(
        self,
        reader: "RayGGUFReader",
        key: str,
        elem_type: GGUFValueType,
        count: int,
        data_offset: int,
        byte_length: int,
    ) -> None:
        self._reader_ref = weakref.ref(reader)
        self.key = key
        self.elem_type = elem_type
        self.count = int(count)
        self.data_offset = int(data_offset)
        self.byte_length = int(byte_length)

    def _require_reader(self) -> "RayGGUFReader":
        rdr = self._reader_ref()
        if rdr is None or rdr.is_closed:
            raise RuntimeError(f"Cannot materialize GGUFLazyArray({self.key!r}): parent RayGGUFReader is closed")
        return rdr

    def __len__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        return f"GGUFLazyArray(key={self.key!r}, elem_type={self.elem_type.name}, len={self.count})"

    def to_list(self) -> List[Any]:
        rdr = self._require_reader()
        mm = rdr._require_mmap()
        codec = rdr._codec
        mv = memoryview(mm)[self.data_offset : self.data_offset + self.byte_length]
        try:
            if self.elem_type in _SCALAR_VTYPE_SPEC:
                if self.count == 0:
                    return []
                if self.elem_type == GGUFValueType.BOOL:
                    return [bool(b) for b in mv]
                fmt, _ = _SCALAR_VTYPE_SPEC[self.elem_type]
                return list(struct.unpack_from(f"{codec.prefix}{self.count}{fmt}", mv, 0))
            if self.elem_type == GGUFValueType.STRING:
                out: List[str] = []
                pos = 0
                u64_unpack = codec.u64.unpack_from
                for _ in range(self.count):
                    slen = u64_unpack(mv, pos)[0]
                    pos += 8
                    out.append(bytes(mv[pos : pos + slen]).decode("utf-8", errors="replace"))
                    pos += slen
                return out
            raise ValueError(f"Unsupported lazy array element type: {self.elem_type}")
        finally:
            mv.release()

    def __getitem__(self, idx: Union[int, slice]) -> Any:
        if isinstance(idx, slice):
            return self.to_list()[idx]
        i = int(idx)
        if i < 0:
            i += self.count
        if i < 0 or i >= self.count:
            raise IndexError(f"GGUFLazyArray index {idx} out of range for length {self.count}")
        if self.elem_type in _SCALAR_VTYPE_SPEC:
            rdr = self._require_reader()
            mm = rdr._require_mmap()
            st, sz = rdr._codec.scalars[self.elem_type]
            mv = memoryview(mm)[self.data_offset + i * sz : self.data_offset + (i + 1) * sz]
            try:
                raw = st.unpack_from(mv, 0)[0]
                return bool(raw) if self.elem_type == GGUFValueType.BOOL else raw
            finally:
                mv.release()
        return self.to_list()[i]

    def __iter__(self) -> Iterator[Any]:
        return iter(self.to_list())


@dataclass(frozen=True)
class GGUFField:
    """Parsed GGUF header/KV metadata entry."""

    key: str
    value_type: GGUFValueType
    value: Any
    offset: int
    elem_type: Optional[GGUFValueType] = None
    count: Optional[int] = None

    def materialize(self) -> Any:
        if isinstance(self.value, GGUFLazyArray):
            return self.value.to_list()
        return self.value


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Parsed GGUF tensor-table entry with GGML & PyTorch shapes and exact file byte coordinates."""

    index: int
    name: str
    orig_name: str
    qtype: GGMLQuantizationType
    raw_qtype: int
    ggml_shape: Tuple[int, ...]
    torch_shape: Tuple[int, ...]
    orig_shape: Tuple[int, ...]
    byte_shape: Tuple[int, ...]
    n_elements: int
    block_size: int
    type_size: int
    n_bytes: int
    rel_offset: int
    data_offset: int

    @property
    def is_quantized(self) -> bool:
        return self.block_size > 1

    @property
    def torch_dtype(self) -> Optional[torch.dtype]:
        return _PLAIN_TORCH_DTYPES.get(self.raw_qtype)

    @property
    def qtype_name(self) -> str:
        return self.qtype.name

    @property
    def row_nbytes(self) -> int:
        """Exact byte stride of one outer `dim=0` slice (`torch_shape[0]`) for zero-dequant slicing."""
        if not self.torch_shape:
            return self.n_bytes
        rows = int(self.torch_shape[0])
        if rows == 0:
            return 0
        if self.n_bytes % rows != 0:
            raise ValueError(f"Tensor {self.name!r} n_bytes ({self.n_bytes}) not divisible by dim0 ({rows})")
        return self.n_bytes // rows

    def is_aligned(self, alignment: int = GGUF_PREFERRED_ALIGNMENT) -> bool:
        return (self.data_offset % alignment) == 0


class RayGGUFReader:
    """Zero-dependency pure-Python `mmap` GGUF v2/v3 parser and direct `mmap -> CUDA uint8` streamer.

    Design invariants:
      1. Opens files with `mmap.ACCESS_READ` (`0 B` Windows pagefile commit charge even on `20+ GiB` files).
      2. Never retains a persistent `memoryview` on `self._mmap`; every header parse and tensor stream
         creates a scoped `memoryview` slice and calls `mv.release()` inside a `finally` block.
      3. Streams quantized bytes directly into GPU `torch.uint8` tensors via `torch.frombuffer` + `copy_`,
         producing `0 B` intermediate CPU heap `.copy()` spikes and allowing `close()` to release both
         `_mmap` and the OS file handle deterministically on the first call (`0` `WinError 32` locks).
    """

    def __init__(
        self,
        path: Union[str, os.PathLike[str]],
        *,
        eager_array_max: int = 1024,
        strict_bounds: bool = True,
    ) -> None:
        self.path: str = os.fspath(path)
        self.eager_array_max: int = max(0, int(eager_array_max))
        self.strict_bounds: bool = bool(strict_bounds)

        self._file: Optional[Any] = None
        self._mmap: Optional[mmap.mmap] = None
        self._closed: bool = False
        self._cpu_view_refs: List[weakref.ref[Any]] = []

        self.file_size: int = 0
        self.version: int = 0
        self.endian: GGUFEndian = GGUFEndian.LITTLE
        self._codec: _StructCodec = _CODEC_LE
        self.tensor_count: int = 0
        self.kv_count: int = 0
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.header_end_offset: int = 0
        self.data_offset: int = 0

        self.fields: "OrderedDict[str, GGUFField]" = OrderedDict()
        self.metadata: "OrderedDict[str, Any]" = OrderedDict()
        self.tensors: List[GGUFTensorInfo] = []
        self.tensor_map: "OrderedDict[str, GGUFTensorInfo]" = OrderedDict()
        self.orig_tensor_map: "OrderedDict[str, GGUFTensorInfo]" = OrderedDict()

        self._cached_config: Optional[Dict[str, Any]] = None
        self._config_parsed: bool = False
        self.name_mapping: Dict[str, str] = {}

        f = open(self.path, "rb")
        try:
            st_size = os.fstat(f.fileno()).st_size
            if st_size < 24:
                raise ValueError(
                    f"Invalid or truncated GGUF file ({st_size} bytes < 24-byte header minimum): {self.path}"
                )
            self.file_size = int(st_size)
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._file = f
            self._mmap = mm
            self._parse_header_and_tables()
        except BaseException:
            if self._mmap is not None:
                try:
                    self._mmap.close()
                except Exception:
                    pass
                self._mmap = None
            try:
                f.close()
            except Exception:
                pass
            self._file = None
            self._closed = True
            raise

    # ------------------------------------------------------------------
    # Lifecycle & Context Manager
    # ------------------------------------------------------------------

    @property
    def is_closed(self) -> bool:
        return self._closed or self._mmap is None

    def _require_mmap(self) -> mmap.mmap:
        if self._closed or self._mmap is None:
            raise RuntimeError(f"RayGGUFReader is closed: {self.path}")
        return self._mmap

    def close(self) -> None:
        """Deterministically closes the OS `mmap` view and underlying file descriptor."""
        if self._closed:
            return
        self._closed = True
        mm = self._mmap
        f = self._file
        self._mmap = None
        self._file = None
        self._cpu_view_refs.clear()
        try:
            if mm is not None:
                try:
                    mm.close()
                except BufferError:
                    # Only triggered if the caller explicitly requested `get_cpu_tensor_view()` and
                    # dropped the last Python reference without cyclic GC running yet.
                    gc.collect()
                    mm.close()
        finally:
            if f is not None:
                f.close()

    def __enter__(self) -> "RayGGUFReader":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Header, KV Metadata, & Aligned Tensor-Table Parser
    # ------------------------------------------------------------------

    def _check_span(self, pos: int, n: int, desc: str) -> None:
        if pos < 0 or n < 0 or (pos + n) > self.file_size:
            raise ValueError(
                f"Truncated GGUF {desc} at offset {pos} (+{n} bytes > file_size {self.file_size}): {self.path}"
            )

    def _read_string(self, mv: memoryview, pos: int, desc: str) -> Tuple[str, int]:
        self._check_span(pos, 8, f"{desc} length")
        slen = self._codec.u64.unpack_from(mv, pos)[0]
        pos += 8
        self._check_span(pos, slen, f"{desc} payload")
        s = bytes(mv[pos : pos + slen]).decode("utf-8", errors="replace")
        return s, pos + slen

    def _parse_value(
        self,
        mv: memoryview,
        pos: int,
        raw_vtype: int,
        key: str,
        allow_lazy: bool = True,
    ) -> Tuple[Any, int, Optional[GGUFValueType], Optional[int]]:
        try:
            vtype = GGUFValueType(raw_vtype)
        except ValueError as exc:
            raise ValueError(f"Unknown GGUFValueType {raw_vtype} for key {key!r} at offset {pos}") from exc

        if vtype in _SCALAR_VTYPE_SPEC:
            st, sz = self._codec.scalars[vtype]
            self._check_span(pos, sz, f"scalar {key!r}")
            raw_val = st.unpack_from(mv, pos)[0]
            val = bool(raw_val) if vtype == GGUFValueType.BOOL else raw_val
            return val, pos + sz, None, None

        if vtype == GGUFValueType.STRING:
            s, next_pos = self._read_string(mv, pos, f"string {key!r}")
            return s, next_pos, None, None

        if vtype == GGUFValueType.ARRAY:
            self._check_span(pos, 12, f"array header {key!r}")
            raw_elem = self._codec.u32.unpack_from(mv, pos)[0]
            count = self._codec.u64.unpack_from(mv, pos + 4)[0]
            pos += 12
            try:
                elem_type = GGUFValueType(raw_elem)
            except ValueError as exc:
                raise ValueError(
                    f"Unknown GGUF array element type {raw_elem} for key {key!r} at offset {pos - 12}"
                ) from exc

            if elem_type in _SCALAR_VTYPE_SPEC:
                fmt, elem_sz = _SCALAR_VTYPE_SPEC[elem_type]
                byte_len = count * elem_sz
                self._check_span(pos, byte_len, f"scalar array {key!r}")
                if allow_lazy and count > self.eager_array_max:
                    lazy = GGUFLazyArray(self, key, elem_type, count, pos, byte_len)
                    return lazy, pos + byte_len, elem_type, count
                if count == 0:
                    return [], pos, elem_type, 0
                if elem_type == GGUFValueType.BOOL:
                    arr_b = [bool(b) for b in mv[pos : pos + byte_len]]
                    return arr_b, pos + byte_len, elem_type, count
                arr = list(struct.unpack_from(f"{self._codec.prefix}{count}{fmt}", mv, pos))
                return arr, pos + byte_len, elem_type, count

            if elem_type == GGUFValueType.STRING:
                if allow_lazy and count > self.eager_array_max:
                    scan = pos
                    u64_unpack = self._codec.u64.unpack_from
                    fsize = self.file_size
                    for _ in range(count):
                        if scan + 8 > fsize:
                            raise ValueError(f"Truncated string array {key!r} at offset {scan}")
                        slen = u64_unpack(mv, scan)[0]
                        scan += 8 + slen
                        if scan > fsize:
                            raise ValueError(f"Truncated string array element in {key!r} at offset {scan}")
                    lazy = GGUFLazyArray(self, key, elem_type, count, pos, scan - pos)
                    return lazy, scan, elem_type, count

                str_list: List[str] = []
                cur = pos
                for _ in range(count):
                    s_item, cur = self._read_string(mv, cur, f"array string {key!r}")
                    str_list.append(s_item)
                return str_list, cur, elem_type, count

            if elem_type == GGUFValueType.ARRAY:
                nested: List[Any] = []
                cur = pos
                for i in range(count):
                    sub_val, cur, _, _ = self._parse_value(
                        mv, cur, int(GGUFValueType.ARRAY), f"{key}[{i}]", allow_lazy=False
                    )
                    nested.append(sub_val)
                return nested, cur, elem_type, count

        raise ValueError(f"Unhandled GGUFValueType {vtype} for key {key!r}")

    def _parse_header_and_tables(self) -> None:
        mm = self._require_mmap()
        mv = memoryview(mm)
        try:
            if bytes(mv[0:4]) != GGUF_MAGIC_BYTES:
                magic_u32 = _CODEC_LE.u32.unpack_from(mv, 0)[0]
                raise ValueError(f"Invalid GGUF magic 0x{magic_u32:08x} (expected b'GGUF' / 0x46554747): {self.path}")

            ver_le = _CODEC_LE.u32.unpack_from(mv, 4)[0]
            if ver_le in GGUF_SUPPORTED_VERSIONS:
                self.endian = GGUFEndian.LITTLE
                self._codec = _CODEC_LE
                self.version = int(ver_le)
            else:
                ver_be = _CODEC_BE.u32.unpack_from(mv, 4)[0]
                if ver_be in GGUF_SUPPORTED_VERSIONS:
                    self.endian = GGUFEndian.BIG
                    self._codec = _CODEC_BE
                    self.version = int(ver_be)
                else:
                    raise ValueError(
                        f"Unsupported GGUF version {ver_le} (supported: {GGUF_SUPPORTED_VERSIONS}): {self.path}"
                    )

            tensor_count, kv_count = self._codec.u64x2.unpack_from(mv, 8)
            self.tensor_count = int(tensor_count)
            self.kv_count = int(kv_count)
            pos = 24

            # Parse KV metadata section
            u32_unpack = self._codec.u32.unpack_from
            for _ in range(self.kv_count):
                entry_offset = pos
                key, pos = self._read_string(mv, pos, "KV key")
                if key in self.fields:
                    raise ValueError(f"Duplicate GGUF metadata key {key!r} at offset {entry_offset}")
                self._check_span(pos, 4, f"KV type for {key!r}")
                raw_vtype = u32_unpack(mv, pos)[0]
                pos += 4
                val, pos, elem_type, arr_cnt = self._parse_value(mv, pos, raw_vtype, key, allow_lazy=True)
                field = GGUFField(
                    key=key,
                    value_type=GGUFValueType(raw_vtype),
                    value=val,
                    offset=entry_offset,
                    elem_type=elem_type,
                    count=arr_cnt,
                )
                self.fields[key] = field
                self.metadata[key] = val

            # Resolve optional custom `general.alignment` (default 32; 64 for Ray/cache-line aligned GGUFs)
            align_field = self.fields.get("general.alignment")
            if align_field is not None:
                if align_field.value_type != GGUFValueType.UINT32:
                    raise ValueError(
                        f"GGUF 'general.alignment' must have type UINT32, got {align_field.value_type.name}"
                    )
                align_val = int(align_field.value)
                if align_val <= 0 or (align_val & (align_val - 1)) != 0:
                    raise ValueError(f"GGUF 'general.alignment' must be a non-zero power of two, got {align_val}")
                self.alignment = align_val
            else:
                self.alignment = GGUF_DEFAULT_ALIGNMENT

            # Resolve optional ComfyUI-GGUF long-name mapping
            raw_map = self.metadata.get("comfyui.name_mapping")
            if isinstance(raw_map, str) and raw_map:
                try:
                    parsed_map = json.loads(raw_map)
                    if isinstance(parsed_map, dict):
                        self.name_mapping = {str(k): str(v) for k, v in parsed_map.items()}
                except Exception:
                    self.name_mapping = {}

            # Parse tensor descriptor table
            raw_tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
            seen_names: set[str] = set()
            u64_unpack = self._codec.u64.unpack_from
            prefix = self._codec.prefix
            for _ in range(self.tensor_count):
                t_name, pos = self._read_string(mv, pos, "tensor name")
                if t_name in seen_names:
                    raise ValueError(f"Duplicate GGUF tensor name {t_name!r}")
                seen_names.add(t_name)

                self._check_span(pos, 4, f"n_dims for {t_name!r}")
                n_dims = u32_unpack(mv, pos)[0]
                pos += 4
                if n_dims > GGUF_MAX_DIMS:
                    raise ValueError(f"Tensor {t_name!r} n_dims={n_dims} exceeds max supported ({GGUF_MAX_DIMS})")

                dims_bytes = n_dims * 8
                self._check_span(pos, dims_bytes + 12, f"dims+type+offset for {t_name!r}")
                if n_dims == 0:
                    dims: Tuple[int, ...] = ()
                elif n_dims == 1:
                    dims = (u64_unpack(mv, pos)[0],)
                elif n_dims == 2:
                    dims = self._codec.u64x2.unpack_from(mv, pos)
                else:
                    dims = struct.unpack_from(f"{prefix}{n_dims}Q", mv, pos)
                pos += dims_bytes

                raw_qtype = u32_unpack(mv, pos)[0]
                rel_offset = u64_unpack(mv, pos + 4)[0]
                pos += 12
                raw_tensors.append((t_name, dims, int(raw_qtype), int(rel_offset)))

            self.header_end_offset = pos
            self.data_offset = align_offset(pos, self.alignment)
            if self.tensor_count > 0 and self.strict_bounds and self.data_offset > self.file_size:
                raise ValueError(
                    f"Aligned GGUF data_offset ({self.data_offset}) exceeds file_size ({self.file_size}): {self.path}"
                )

            arch = self.architecture or ""
            for idx, (t_name, ggml_dims, raw_qt, rel_off) in enumerate(raw_tensors):
                try:
                    qtype = GGMLQuantizationType(raw_qt)
                except ValueError as exc:
                    raise ValueError(f"Unsupported GGMLQuantizationType {raw_qt} on tensor {t_name!r}") from exc

                block_size, type_size = GGML_QUANT_SIZES[raw_qt]
                n_elems = 1
                for d in ggml_dims:
                    n_elems *= int(d)

                if ggml_dims and n_elems > 0 and (ggml_dims[0] % block_size) != 0:
                    raise ValueError(
                        f"Tensor {t_name!r} innermost GGML dim ({ggml_dims[0]}) is not a multiple of "
                        f"{qtype.name} block_size ({block_size})"
                    )
                if (n_elems % block_size) != 0:
                    raise ValueError(
                        f"Tensor {t_name!r} n_elements ({n_elems}) not divisible by {qtype.name} block_size ({block_size})"
                    )

                n_bytes = (n_elems // block_size) * type_size
                abs_offset = self.data_offset + rel_off
                if self.strict_bounds:
                    if (rel_off % self.alignment) != 0:
                        raise ValueError(
                            f"Tensor {t_name!r} relative offset ({rel_off}) is not {self.alignment}-byte aligned"
                        )
                    if abs_offset < self.data_offset or (abs_offset + n_bytes) > self.file_size:
                        raise ValueError(
                            f"Tensor {t_name!r} byte span [{abs_offset}, {abs_offset + n_bytes}) exceeds "
                            f"file_size ({self.file_size})"
                        )

                torch_shape = tuple(int(d) for d in reversed(ggml_dims))
                orig_name = self.name_mapping.get(t_name, t_name)
                orig_shape = self._lookup_orig_shape(t_name, orig_name, arch, torch_shape)
                b_shape = ggml_byte_shape(torch_shape, qtype)

                info = GGUFTensorInfo(
                    index=idx,
                    name=t_name,
                    orig_name=orig_name,
                    qtype=qtype,
                    raw_qtype=raw_qt,
                    ggml_shape=tuple(int(d) for d in ggml_dims),
                    torch_shape=torch_shape,
                    orig_shape=orig_shape,
                    byte_shape=b_shape,
                    n_elements=n_elems,
                    block_size=block_size,
                    type_size=type_size,
                    n_bytes=n_bytes,
                    rel_offset=rel_off,
                    data_offset=abs_offset,
                )
                self.tensors.append(info)
                self.tensor_map[t_name] = info
                self.orig_tensor_map[orig_name] = info
        finally:
            mv.release()

    def _lookup_orig_shape(
        self,
        t_name: str,
        orig_name: str,
        arch: str,
        default_shape: Tuple[int, ...],
    ) -> Tuple[int, ...]:
        candidates = (
            f"comfy.gguf.orig_shape.{orig_name}",
            f"comfy.gguf.orig_shape.{t_name}",
        )
        if arch:
            candidates = (
                *candidates,
                f"{arch}.tensor_shape.{orig_name}",
                f"{arch}.tensor_shape.{t_name}",
            )
        for key in candidates:
            field = self.fields.get(key)
            if field is not None:
                vals = field.materialize()
                if isinstance(vals, (list, tuple)) and all(isinstance(x, int) for x in vals):
                    return tuple(int(x) for x in vals)
        return default_shape

    # ------------------------------------------------------------------
    # Metadata & Config Queries
    # ------------------------------------------------------------------

    @property
    def architecture(self) -> Optional[str]:
        val = self.metadata.get("general.architecture")
        return str(val) if isinstance(val, str) else None

    @property
    def quantization_version(self) -> Optional[int]:
        val = self.metadata.get("general.quantization_version")
        return int(val) if isinstance(val, int) else None

    @property
    def file_type(self) -> Optional[int]:
        val = self.metadata.get("general.file_type")
        return int(val) if isinstance(val, int) else None

    @property
    def config(self) -> Optional[Dict[str, Any]]:
        """Parses embedded JSON model config (`config`, `safetensors.config`, or `<arch>.config`) if present."""
        if self._config_parsed:
            return self._cached_config
        self._config_parsed = True
        arch = self.architecture
        keys = ["config", "safetensors.config", "general.config"]
        if arch:
            keys.append(f"{arch}.config")
        for k in keys:
            raw = self.metadata.get(k)
            if isinstance(raw, str) and raw.strip():
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        self._cached_config = parsed
                        return parsed
                except Exception:
                    continue
        return None

    def get_kv(self, key: str, default: Any = None, *, materialize: bool = True) -> Any:
        field = self.fields.get(key)
        if field is None:
            return default
        return field.materialize() if materialize else field.value

    def resolve_tensor(self, name_or_info: Union[str, int, GGUFTensorInfo]) -> GGUFTensorInfo:
        if isinstance(name_or_info, GGUFTensorInfo):
            return name_or_info
        if isinstance(name_or_info, int):
            return self.tensors[name_or_info]
        info = self.tensor_map.get(name_or_info)
        if info is None:
            info = self.orig_tensor_map.get(name_or_info)
        if info is None:
            raise KeyError(f"Tensor {name_or_info!r} not found in GGUF ({len(self.tensors)} tensors): {self.path}")
        return info

    def __len__(self) -> int:
        return len(self.tensors)

    def __contains__(self, name: str) -> bool:
        return name in self.tensor_map or name in self.orig_tensor_map

    # ------------------------------------------------------------------
    # Zero-Heap-Spike Streaming (`mmap` -> CUDA `uint8` / Plain Tensors)
    # ------------------------------------------------------------------

    def stream_tensor_to_cuda(
        self,
        name_or_info: Union[str, int, GGUFTensorInfo],
        device: Union[str, torch.device] = "cuda",
        *,
        out: Optional[torch.Tensor] = None,
        row_slice: Optional[Tuple[int, int]] = None,
        byte_slice: Optional[Tuple[int, int]] = None,
        as_2d_bytes: bool = False,
    ) -> torch.Tensor:
        """Streams raw quantized bytes directly from the OS `mmap` view into a `torch.uint8` buffer on `device`.

        Achieves `0 B` intermediate CPU heap `.copy()` spikes by wrapping the exact `memoryview` window in a
        scoped `torch.frombuffer` view, issuing a direct H2D `copy_` into `dst`, and immediately releasing
        both `cpu_u8` and `mv` inside `finally:` before returning.
        """
        mm = self._require_mmap()
        info = self.resolve_tensor(name_or_info)
        dev = torch.device(device)

        if row_slice is not None and byte_slice is not None:
            raise ValueError("Specify at most one of `row_slice` or `byte_slice`, not both")

        if row_slice is not None:
            if not info.torch_shape:
                raise ValueError(f"Cannot apply row_slice to 0D scalar tensor {info.name!r}")
            total_rows = int(info.torch_shape[0])
            r0, r1 = int(row_slice[0]), int(row_slice[1])
            if r0 < 0 or r1 < r0 or r1 > total_rows:
                raise ValueError(f"Invalid row_slice=({r0}, {r1}) for tensor {info.name!r} with {total_rows} rows")
            row_b = info.row_nbytes
            start_off = info.data_offset + r0 * row_b
            length = (r1 - r0) * row_b
            target_shape: Tuple[int, ...] = (r1 - r0, row_b) if as_2d_bytes else (length,)
        elif byte_slice is not None:
            b0, b1 = int(byte_slice[0]), int(byte_slice[1])
            if b0 < 0 or b1 < b0 or b1 > info.n_bytes:
                raise ValueError(f"Invalid byte_slice=({b0}, {b1}) for tensor {info.name!r} ({info.n_bytes} bytes)")
            start_off = info.data_offset + b0
            length = b1 - b0
            target_shape = (length,)
        else:
            start_off = info.data_offset
            length = info.n_bytes
            target_shape = info.byte_shape if as_2d_bytes else (length,)

        if out is not None:
            if out.dtype != torch.uint8:
                raise ValueError(f"`out` buffer must have dtype torch.uint8, got {out.dtype}")
            if out.numel() != length:
                raise ValueError(f"`out` numel ({out.numel()}) != slice byte length ({length})")
            if not out.is_contiguous():
                raise ValueError("`out` buffer must be contiguous")
            dst = out
        else:
            dst = torch.empty(target_shape, dtype=torch.uint8, device=dev)

        if length == 0:
            return dst.view(target_shape)

        mv: Optional[memoryview] = None
        cpu_u8: Optional[torch.Tensor] = None
        try:
            mv = memoryview(mm)[start_off : start_off + length]
            cpu_u8 = _frombuffer_readonly_u8(mv)
            # Synchronous `copy_` guarantees the CUDA DMA engine finishes reading the file-backed mmap
            # pages before `cpu_u8` and `mv` are released in `finally`.
            dst.view(-1).copy_(cpu_u8, non_blocking=False)
        finally:
            del cpu_u8
            if mv is not None:
                mv.release()

        return dst.view(target_shape)

    def read_plain_tensor(
        self,
        name_or_info: Union[str, int, GGUFTensorInfo],
        device: Union[str, torch.device] = "cuda",
        *,
        dtype: Optional[torch.dtype] = None,
        use_orig_shape: bool = True,
    ) -> torch.Tensor:
        """Streams an unquantized GGUF tensor (`F32`/`F16`/`BF16`/`F64`/`I8..I64`) directly to `device`."""
        info = self.resolve_tensor(name_or_info)
        disk_dtype = info.torch_dtype
        if disk_dtype is None:
            raise ValueError(
                f"Tensor {info.name!r} has block-quantized type {info.qtype.name}; "
                f"use `stream_tensor_to_cuda` + GPU unpack instead"
            )

        dev = torch.device(device)
        out_shape = info.orig_shape if use_orig_shape else info.torch_shape
        raw_u8 = self.stream_tensor_to_cuda(info, device=dev)

        host_is_le = sys.byteorder == "little"
        file_is_le = self.endian == GGUFEndian.LITTLE
        elem_bytes = info.type_size
        if host_is_le != file_is_le and elem_bytes > 1 and raw_u8.numel() > 0:
            raw_u8 = raw_u8.view(-1, elem_bytes).flip(-1).contiguous().view(-1)

        typed = raw_u8.view(disk_dtype).reshape(out_shape)
        if dtype is not None and dtype != disk_dtype:
            return typed.to(dtype=dtype)
        return typed

    def get_cpu_tensor_view(self, name_or_info: Union[str, int, GGUFTensorInfo]) -> torch.Tensor:
        """Returns a zero-copy CPU `torch.uint8` view directly over `mmap` (caller must drop before `close()`)."""
        mm = self._require_mmap()
        info = self.resolve_tensor(name_or_info)
        if info.n_bytes == 0:
            return torch.empty((0,), dtype=torch.uint8, device="cpu")
        mv = memoryview(mm)[info.data_offset : info.data_offset + info.n_bytes]
        view_t = _frombuffer_readonly_u8(mv)
        self._cpu_view_refs.append(weakref.ref(view_t))
        return view_t

    def iter_cuda_raw_tensors(
        self,
        device: Union[str, torch.device] = "cuda",
        *,
        predicate: Optional[Callable[[GGUFTensorInfo], bool]] = None,
    ) -> Iterator[Tuple[GGUFTensorInfo, torch.Tensor]]:
        """Streams matching tensors sequentially into `torch.uint8` buffers on `device` with `0` CPU heap growth."""
        dev = torch.device(device)
        for info in self.tensors:
            if predicate is not None and not predicate(info):
                continue
            yield info, self.stream_tensor_to_cuda(info, device=dev)

    def load_gguf_parameter(
        self,
        name_or_info: Union[str, int, GGUFTensorInfo],
        device: Union[str, torch.device] = "cuda",
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
        keep_fp32_patterns: Sequence[str] = (),
        include_default_keep_fp32: bool = True,
        unpack_keep_fp32_quantized: bool = False,
        precompute_row_amax: bool = True,
        exact_row_amax: bool = False,
        use_orig_shape: bool = True,
    ) -> Union[torch.Tensor, "GGUFCompressedTensor"]:
        """Loads a GGUF parameter onto `device` keeping quantized weights compressed in VRAM (`GGUFCompressedTensor`)
        with clip-free `row_amax` pre-extracted, while retaining `FP32` for `keep_fp32` norms/embeddings/modulations."""
        info = self.resolve_tensor(name_or_info)
        dev = torch.device(device)
        target_shape = info.orig_shape if use_orig_shape else info.torch_shape
        keep_fp32 = should_keep_fp32_parameter(
            info.orig_name,
            extra_patterns=keep_fp32_patterns,
            include_defaults=include_default_keep_fp32,
        )

        if info.is_quantized:
            raw_u8 = self.stream_tensor_to_cuda(info, device=dev)
            if keep_fp32 and (unpack_keep_fp32_quantized or len(target_shape) <= 1) and dev.type == "cuda":
                return dequantize_gguf_tensor(raw_u8, info.qtype, target_shape, out_dtype=torch.float32)

            r_amax: Optional[torch.Tensor] = None
            inv_s: Optional[torch.Tensor] = None
            row_aligned = len(target_shape) >= 2 and (int(target_shape[-1]) % info.block_size) == 0
            if precompute_row_amax and dev.type == "cuda" and info.n_elements > 0 and row_aligned:
                r_amax = extract_gguf_row_amax(raw_u8, info.qtype, target_shape, exact=exact_row_amax)
                inv_s = (FP8_E4M3_MAX / r_amax.reshape(-1)).contiguous()
            return GGUFCompressedTensor(
                name=info.orig_name,
                qweight=raw_u8,
                qtype=info.qtype,
                shape=target_shape,
                row_amax=r_amax,
                inv_row_scale=inv_s,
            )

        plain_t = self.read_plain_tensor(info, device=dev, use_orig_shape=use_orig_shape)
        if plain_t.is_floating_point():
            target_dt = torch.float32 if keep_fp32 else compute_dtype
            if plain_t.dtype != target_dt:
                if dev.type == "cuda" and target_dt in _OUT_DTYPE_TO_CODE and plain_t.numel() > 0:
                    return dequantize_gguf_tensor(plain_t, int(info.qtype), target_shape, out_dtype=target_dt)
                return plain_t.to(dtype=target_dt)
        return plain_t


class RayGGUFWriter:
    """Pure-Python zero-dependency GGUF `v2`/`v3` binary writer (`64`-byte-aligned by default).

    Supports writing all 13 `GGUFValueType` metadata entries, embedded `config` JSON, and both
    pre-packed quantized `uint8` payloads and plain `torch.Tensor` weights without `gguf` or `numpy`.
    """

    def __init__(
        self,
        path: Union[str, os.PathLike[str]],
        architecture: str = "llama",
        *,
        version: int = 3,
        alignment: int = GGUF_PREFERRED_ALIGNMENT,
        endian: GGUFEndian = GGUFEndian.LITTLE,
    ) -> None:
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version {version} (expected {GGUF_SUPPORTED_VERSIONS})")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Alignment must be a non-zero power of two, got {alignment}")

        self.path: str = os.fspath(path)
        self.version: int = int(version)
        self.alignment: int = int(alignment)
        self.endian: GGUFEndian = endian
        self._codec: _StructCodec = _CODEC_LE if endian == GGUFEndian.LITTLE else _CODEC_BE

        self._kv_entries: "OrderedDict[str, Tuple[GGUFValueType, Any, Optional[GGUFValueType]]]" = OrderedDict()
        self._tensors: "OrderedDict[str, Tuple[Tuple[int, ...], GGMLQuantizationType, Union[bytes, bytearray, memoryview, torch.Tensor]]]" = (
            OrderedDict()
        )

        if architecture:
            self.add_string("general.architecture", str(architecture))
        if self.alignment != GGUF_DEFAULT_ALIGNMENT:
            self.add_uint32("general.alignment", self.alignment)

    # ------------------------------------------------------------------
    # Metadata Builders
    # ------------------------------------------------------------------

    def add_kv(
        self,
        key: str,
        value: Any,
        value_type: GGUFValueType,
        elem_type: Optional[GGUFValueType] = None,
    ) -> None:
        self._kv_entries[str(key)] = (GGUFValueType(value_type), value, elem_type)

    def add_uint8(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), GGUFValueType.UINT8)

    def add_int8(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), GGUFValueType.INT8)

    def add_uint16(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), GGUFValueType.UINT16)

    def add_int16(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), GGUFValueType.INT16)

    def add_uint32(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), GGUFValueType.UINT32)

    def add_int32(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), GGUFValueType.INT32)

    def add_uint64(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), GGUFValueType.UINT64)

    def add_int64(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), GGUFValueType.INT64)

    def add_float32(self, key: str, val: float) -> None:
        self.add_kv(key, float(val), GGUFValueType.FLOAT32)

    def add_float64(self, key: str, val: float) -> None:
        self.add_kv(key, float(val), GGUFValueType.FLOAT64)

    def add_bool(self, key: str, val: bool) -> None:
        self.add_kv(key, bool(val), GGUFValueType.BOOL)

    def add_string(self, key: str, val: str) -> None:
        self.add_kv(key, str(val), GGUFValueType.STRING)

    def add_config(self, config_dict: Mapping[str, Any], key: str = "config") -> None:
        self.add_string(key, json.dumps(dict(config_dict), ensure_ascii=False))

    def add_array(self, key: str, values: Sequence[Any], elem_type: GGUFValueType) -> None:
        self.add_kv(key, list(values), GGUFValueType.ARRAY, elem_type=GGUFValueType(elem_type))

    # ------------------------------------------------------------------
    # Tensor Builders
    # ------------------------------------------------------------------

    def add_raw_tensor(
        self,
        name: str,
        torch_shape: Sequence[int],
        qtype: Union[int, GGMLQuantizationType],
        raw_data: Union[bytes, bytearray, memoryview, torch.Tensor],
    ) -> None:
        """Registers a tensor using PyTorch row-major `torch_shape` and raw quantized/plain bytes."""
        qt = GGMLQuantizationType(int(qtype))
        shape_tup = tuple(int(d) for d in torch_shape)
        n_elems = 1
        for d in shape_tup:
            n_elems *= d
        expected_bytes = ggml_nbytes_for_elements(n_elems, qt)
        if shape_tup and n_elems > 0:
            block_size, _ = ggml_quant_block_info(qt)
            if shape_tup[-1] % block_size != 0:
                raise ValueError(
                    f"Tensor {name!r} innermost dim ({shape_tup[-1]}) not divisible by {qt.name} block_size ({block_size})"
                )

        if isinstance(raw_data, torch.Tensor):
            actual_bytes = raw_data.numel() * raw_data.element_size()
        else:
            actual_bytes = len(raw_data)
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Tensor {name!r} payload size ({actual_bytes} B) != expected {qt.name} size ({expected_bytes} B) "
                f"for shape {shape_tup}"
            )
        ggml_dims = tuple(reversed(shape_tup))
        self._tensors[str(name)] = (ggml_dims, qt, raw_data)

    def add_tensor(self, name: str, tensor: torch.Tensor) -> None:
        """Registers an unquantized PyTorch tensor (`F32`/`F16`/`BF16`/`F64`/`I8..I64`)."""
        qt = _TORCH_TO_GGML_PLAIN.get(tensor.dtype)
        if qt is None:
            raise ValueError(f"Unsupported plain torch.dtype {tensor.dtype} for GGUF tensor {name!r}")
        t_contig = tensor.detach().cpu().contiguous()
        self.add_raw_tensor(name, tuple(t_contig.shape), qt, t_contig.reshape(-1).view(torch.uint8))

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def _pack_string(self, buf: bytearray, s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(self._codec.u64.pack(len(b)))
        buf.extend(b)

    def _pack_value(
        self,
        buf: bytearray,
        vtype: GGUFValueType,
        val: Any,
        elem_type: Optional[GGUFValueType] = None,
    ) -> None:
        if vtype in _SCALAR_VTYPE_SPEC:
            st, _ = self._codec.scalars[vtype]
            buf.extend(st.pack(1 if bool(val) else 0) if vtype == GGUFValueType.BOOL else st.pack(val))
            return
        if vtype == GGUFValueType.STRING:
            self._pack_string(buf, str(val))
            return
        if vtype == GGUFValueType.ARRAY:
            if elem_type is None:
                if not val:
                    elem_type = GGUFValueType.INT32
                elif isinstance(val[0], bool):
                    elem_type = GGUFValueType.BOOL
                elif isinstance(val[0], int):
                    elem_type = GGUFValueType.INT64
                elif isinstance(val[0], float):
                    elem_type = GGUFValueType.FLOAT32
                elif isinstance(val[0], str):
                    elem_type = GGUFValueType.STRING
                elif isinstance(val[0], (list, tuple)):
                    elem_type = GGUFValueType.ARRAY
                else:
                    raise ValueError(f"Cannot infer GGUF array elem_type from {type(val[0])}")
            items = list(val)
            buf.extend(self._codec.u32.pack(int(elem_type)))
            buf.extend(self._codec.u64.pack(len(items)))
            if elem_type in _SCALAR_VTYPE_SPEC:
                if not items:
                    return
                if elem_type == GGUFValueType.BOOL:
                    buf.extend(bytes(1 if bool(x) else 0 for x in items))
                    return
                fmt, _ = _SCALAR_VTYPE_SPEC[elem_type]
                buf.extend(struct.pack(f"{self._codec.prefix}{len(items)}{fmt}", *items))
                return
            if elem_type == GGUFValueType.STRING:
                for s_item in items:
                    self._pack_string(buf, str(s_item))
                return
            if elem_type == GGUFValueType.ARRAY:
                for sub in items:
                    self._pack_value(buf, GGUFValueType.ARRAY, sub, elem_type=None)
                return
        raise ValueError(f"Unsupported GGUFValueType {vtype}")

    def write(self) -> int:
        """Writes the complete aligned GGUF binary file to `self.path` and returns total bytes written."""
        header = bytearray()
        header.extend(GGUF_MAGIC_BYTES)
        header.extend(self._codec.u32.pack(self.version))
        header.extend(self._codec.u64x2.pack(len(self._tensors), len(self._kv_entries)))

        for key, (vtype, val, elem_type) in self._kv_entries.items():
            self._pack_string(header, key)
            header.extend(self._codec.u32.pack(int(vtype)))
            self._pack_value(header, vtype, val, elem_type=elem_type)

        rel_offsets: List[int] = []
        cur_rel = 0
        for name, (ggml_dims, qt, raw_data) in self._tensors.items():
            cur_rel = align_offset(cur_rel, self.alignment)
            rel_offsets.append(cur_rel)
            self._pack_string(header, name)
            header.extend(self._codec.u32.pack(len(ggml_dims)))
            if ggml_dims:
                header.extend(struct.pack(f"{self._codec.prefix}{len(ggml_dims)}Q", *ggml_dims))
            header.extend(self._codec.u32.pack(int(qt)))
            header.extend(self._codec.u64.pack(cur_rel))
            n_bytes = (
                raw_data.numel() * raw_data.element_size()
                if isinstance(raw_data, torch.Tensor)
                else len(raw_data)
            )
            cur_rel += n_bytes

        data_start = align_offset(len(header), self.alignment)
        if data_start > len(header):
            header.extend(b"\x00" * (data_start - len(header)))

        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        host_is_le = sys.byteorder == "little"
        file_is_le = self.endian == GGUFEndian.LITTLE

        with open(self.path, "wb") as f:
            f.write(header)
            written_rel = 0
            for idx, (_name, (_ggml_dims, qt, raw_data)) in enumerate(self._tensors.items()):
                target_rel = rel_offsets[idx]
                if target_rel > written_rel:
                    f.write(b"\x00" * (target_rel - written_rel))
                    written_rel = target_rel
                if isinstance(raw_data, torch.Tensor):
                    t_cpu = raw_data.detach().cpu().contiguous()
                    elem_sz = GGML_QUANT_SIZES[int(qt)][1] if int(qt) in _PLAIN_TORCH_DTYPES else 1
                    u8 = t_cpu.reshape(-1).view(torch.uint8)
                    if host_is_le != file_is_le and elem_sz > 1 and u8.numel() > 0:
                        u8 = u8.view(-1, elem_sz).flip(-1).contiguous().view(-1)
                    # Stream in 16 MiB chunks via memoryview over storage buffer (`0` full-tensor bytes copy)
                    chunk_sz = 16 * 1024 * 1024
                    total_b = u8.numel()
                    for off in range(0, total_b, chunk_sz):
                        sub = u8[off : min(off + chunk_sz, total_b)]
                        f.write(bytes(sub.tolist()) if total_b <= 4096 else memoryview_from_tensor_u8(sub))
                    written_rel += total_b
                else:
                    f.write(raw_data)
                    written_rel += len(raw_data)
            return data_start + written_rel


def memoryview_from_tensor_u8(t_u8: torch.Tensor) -> memoryview:
    """Obtains a zero-copy `ctypes` `memoryview` over a contiguous CPU `torch.uint8` tensor without `numpy`."""
    import ctypes

    if t_u8.device.type != "cpu" or t_u8.dtype != torch.uint8 or not t_u8.is_contiguous():
        t_u8 = t_u8.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    n = int(t_u8.numel())
    c_arr = (ctypes.c_uint8 * n).from_address(int(t_u8.data_ptr()))
    return memoryview(c_arr)


def open_gguf(
    path: Union[str, os.PathLike[str]],
    *,
    eager_array_max: int = 1024,
    strict_bounds: bool = True,
) -> RayGGUFReader:
    """Opens a GGUF `v2`/`v3` file with read-only OS `mmap` (`with open_gguf(path) as rdr:`)."""
    return RayGGUFReader(path, eager_array_max=eager_array_max, strict_bounds=strict_bounds)


def write_gguf_file(
    path: Union[str, os.PathLike[str]],
    tensors: Mapping[str, Union[torch.Tensor, Tuple[Sequence[int], Union[int, GGMLQuantizationType], Union[bytes, bytearray, memoryview, torch.Tensor]]]],
    *,
    architecture: str = "llama",
    config: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    version: int = 3,
    alignment: int = GGUF_PREFERRED_ALIGNMENT,
) -> int:
    """Convenience helper to write a `64`-byte-aligned GGUF `v2`/`v3` file with zero external dependencies."""
    writer = RayGGUFWriter(path, architecture=architecture, version=version, alignment=alignment)
    if config is not None:
        writer.add_config(config)
    if metadata is not None:
        for k, v in metadata.items():
            if isinstance(v, bool):
                writer.add_bool(k, v)
            elif isinstance(v, int):
                if 0 <= v <= 0xFFFFFFFF:
                    writer.add_uint32(k, v)
                else:
                    writer.add_int64(k, v)
            elif isinstance(v, float):
                writer.add_float32(k, v)
            elif isinstance(v, str):
                writer.add_string(k, v)
            elif isinstance(v, (list, tuple)):
                writer.add_kv(k, list(v), GGUFValueType.ARRAY, elem_type=None)
            else:
                raise ValueError(f"Unsupported metadata value type {type(v)} for key {k!r}")

    for name, spec in tensors.items():
        if isinstance(spec, torch.Tensor):
            writer.add_tensor(name, spec)
        else:
            shape, qtype, raw = spec
            writer.add_raw_tensor(name, shape, qtype, raw)
    return writer.write()


# ==============================================================================
# Zero-Spill CUDA Unpack, Clip-Free `w_row_amax`, & FP8 / MXFP8 Quantizers
# ==============================================================================

GGUF_QTYPE_F8_E4M3: int = -1
FP8_E4M3_MAX: float = 448.0

DEFAULT_KEEP_FP32_PATTERNS: Tuple[str, ...] = (
    "norm",
    "ln_",
    "layernorm",
    "rmsnorm",
    "adaln",
    "modulation",
    "scale_shift",
    "rope",
    "freqs",
    "time_embed",
    "timestep",
    ".t_embedder",
    "ofs_embed",
    "learnable_registers",
)

_OUT_DTYPE_TO_CODE: Dict[torch.dtype, int] = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def should_keep_fp32_parameter(
    name: str,
    extra_patterns: Sequence[str] = (),
    *,
    include_defaults: bool = True,
) -> bool:
    """Returns `True` if parameter `name` matches numerically sensitive `FP32`-retention patterns."""
    dotted = f".{name.lower()}"
    if include_defaults and any(pat in dotted for pat in DEFAULT_KEEP_FP32_PATTERNS):
        return True
    if extra_patterns and any(pat.lower() in dotted for pat in extra_patterns):
        return True
    return False


def _resolve_cuda_qtype_and_2d(
    qweight: torch.Tensor,
    qtype: Optional[Union[int, GGMLQuantizationType]],
    shape: Sequence[int],
) -> Tuple[int, int, int, Tuple[int, ...]]:
    shape_tup = tuple(int(d) for d in shape)
    if not shape_tup:
        rows, cols = 1, 1
    elif len(shape_tup) == 1:
        rows, cols = 1, shape_tup[0]
    else:
        rows = 1
        for d in shape_tup[:-1]:
            rows *= d
        cols = shape_tup[-1]

    if qtype is None:
        if qweight.dtype == torch.float8_e4m3fn:
            eff_qt = GGUF_QTYPE_F8_E4M3
        elif qweight.dtype in _TORCH_TO_GGML_PLAIN:
            eff_qt = int(_TORCH_TO_GGML_PLAIN[qweight.dtype])
        else:
            raise ValueError(f"qtype must be specified when qweight has dtype {qweight.dtype}")
    else:
        eff_qt = int(qtype)
    return eff_qt, rows, cols, shape_tup


def dequantize_gguf_tensor(
    qweight: torch.Tensor,
    qtype: Optional[Union[int, GGMLQuantizationType]],
    shape: Sequence[int],
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpacks any compressed GGUF `uint8` block format (or plain/FP8 tensor) on CUDA (with CPU fallback for `Q8_0`/`Q4_0`/`F8_E4M3`/plain)."""
    code = _OUT_DTYPE_TO_CODE.get(out_dtype)
    if code is None:
        raise ValueError(f"Unsupported out_dtype {out_dtype} (expected float16, bfloat16, or float32)")
    eff_qt, rows, cols, shape_tup = _resolve_cuda_qtype_and_2d(qweight, qtype, shape)
    if not qweight.is_cuda:
        if qweight.dtype != torch.uint8:
            return qweight.to(dtype=out_dtype).reshape(shape_tup)
        if eff_qt == GGUF_QTYPE_F8_E4M3:
            return qweight.view(torch.float8_e4m3fn).to(dtype=torch.float32).reshape(shape_tup).to(dtype=out_dtype)
        if eff_qt == int(GGMLQuantizationType.Q8_0):
            blks = qweight.reshape(-1, 34)
            d = blks[:, :2].contiguous().view(torch.float16).to(dtype=torch.float32)
            qs = blks[:, 2:].view(torch.int8).to(dtype=torch.float32)
            return (d * qs).reshape(shape_tup).to(dtype=out_dtype)
        if eff_qt == int(GGMLQuantizationType.Q4_0):
            blks = qweight.reshape(-1, 18)
            d = blks[:, :2].contiguous().view(torch.float16).to(dtype=torch.float32)
            packed = blks[:, 2:]
            lo = (packed & 0x0F).to(dtype=torch.float32) - 8.0
            hi = (packed >> 4).to(dtype=torch.float32) - 8.0
            return (d * torch.cat((lo, hi), dim=1)).reshape(shape_tup).to(dtype=out_dtype)
        raise RuntimeError(
            f"dequantize_gguf_tensor for qtype={eff_qt} requires a CUDA tensor (got {qweight.device})"
        )
    # Support `city96` flattened 1D super-block tensors (`cols % block_size != 0`, `(rows * cols) % block_size == 0`)
    if eff_qt in GGML_QUANT_SIZES:
        blk_sz = GGML_QUANT_SIZES[eff_qt][0]
        if cols > 0 and (cols % blk_sz) != 0 and ((rows * cols) % blk_sz) == 0:
            rows, cols = 1, rows * cols
    from . import custom_ops

    out_2d = custom_ops.gguf_dequant(qweight, eff_qt, rows, cols, code)
    return out_2d.reshape(shape_tup)


def extract_gguf_row_amax(
    qweight: torch.Tensor,
    qtype: Optional[Union[int, GGMLQuantizationType]],
    shape: Sequence[int],
    *,
    exact: bool = False,
) -> torch.Tensor:
    """Extracts clip-free per-row `w_row_amax` (`float32`, clamped `>= 1e-12`) directly from GGUF scale headers."""
    eff_qt, rows, cols, shape_tup = _resolve_cuda_qtype_and_2d(qweight, qtype, shape)
    from . import custom_ops

    amax_1d = custom_ops.gguf_extract_row_amax(qweight, eff_qt, rows, cols, bool(exact))
    if len(shape_tup) <= 2:
        return amax_1d
    return amax_1d.reshape(shape_tup[:-1])


def dequantize_gguf_to_fp8(
    qweight: torch.Tensor,
    qtype: Optional[Union[int, GGMLQuantizationType]],
    shape: Sequence[int],
    w_inv_row_scale: torch.Tensor,
) -> torch.Tensor:
    """Single-pass CUDA unpack + row-wise scaling into `torch.float8_e4m3fn` (`0` `BF16` intermediate)."""
    eff_qt, rows, cols, shape_tup = _resolve_cuda_qtype_and_2d(qweight, qtype, shape)
    from . import custom_ops

    fp8_2d = custom_ops.gguf_dequant_to_fp8(qweight, w_inv_row_scale.reshape(-1), eff_qt, rows, cols)
    return fp8_2d.reshape(shape_tup)


def prequantize_gguf_fp8(
    qweight: torch.Tensor,
    qtype: Optional[Union[int, GGMLQuantizationType]],
    shape: Sequence[int],
    *,
    row_amax: Optional[torch.Tensor] = None,
    exact_amax: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes `(w_fp8, row_amax)` from compressed GGUF `qweight` without materializing `BF16` weights."""
    if row_amax is None:
        row_amax = extract_gguf_row_amax(qweight, qtype, shape, exact=exact_amax)
    inv_scale = (FP8_E4M3_MAX / row_amax.reshape(-1)).contiguous()
    w_fp8 = dequantize_gguf_to_fp8(qweight, qtype, shape, inv_scale)
    return w_fp8, row_amax


def dequantize_gguf_to_mxfp8(
    qweight: torch.Tensor,
    qtype: Optional[Union[int, GGMLQuantizationType]],
    shape: Sequence[int],
    *,
    swizzled_scales: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass CUDA unpack into OCP `MXFP8` (`float8_e4m3fn` + linear `[..., K // 32]` or `128×4` cuBLASLt `UE8M0`)."""
    eff_qt, rows, cols, shape_tup = _resolve_cuda_qtype_and_2d(qweight, qtype, shape)
    if cols % 32 != 0:
        raise ValueError(f"dequantize_gguf_to_mxfp8 requires innermost dim ({cols}) divisible by 32")
    from . import custom_ops

    fp8_2d, sf_t = custom_ops.gguf_dequant_to_mxfp8(qweight, eff_qt, rows, cols, bool(swizzled_scales))
    if swizzled_scales:
        return fp8_2d.reshape(shape_tup), sf_t
    sf_shape = (*shape_tup[:-1], cols // 32) if shape_tup else (1,)
    return fp8_2d.reshape(shape_tup), sf_t.reshape(sf_shape)


def dequantize_mxfp8_tensor(
    w_fp8: torch.Tensor,
    w_ue8m0: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstructs `w_fp8 * 2^(ue8m0 - 127)` for `MXFP8` accuracy verification & fallback paths."""
    orig_shape = w_fp8.shape
    cols = int(orig_shape[-1])
    e_i32 = w_ue8m0.to(dtype=torch.int32)
    scale = torch.ldexp(torch.ones_like(e_i32, dtype=torch.float32), e_i32 - 127)
    vals = w_fp8.to(dtype=torch.float32).reshape(*orig_shape[:-1], cols // 32, 32) * scale.unsqueeze(-1)
    return vals.reshape(orig_shape).to(dtype=out_dtype)


@dataclass
class GGUFCompressedTensor:
    """VRAM-resident compressed GGUF weight with pre-extracted clip-free per-row `row_amax`."""

    name: str
    qweight: torch.Tensor
    qtype: GGMLQuantizationType
    shape: Tuple[int, ...]
    row_amax: Optional[torch.Tensor] = None
    inv_row_scale: Optional[torch.Tensor] = None

    @property
    def nbytes_vram(self) -> int:
        total = self.qweight.numel() * self.qweight.element_size()
        if self.row_amax is not None:
            total += self.row_amax.numel() * self.row_amax.element_size()
        if self.inv_row_scale is not None:
            total += self.inv_row_scale.numel() * self.inv_row_scale.element_size()
        return total

    def unpack(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return dequantize_gguf_tensor(self.qweight, self.qtype, self.shape, out_dtype=out_dtype)

    def to_fp8(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.inv_row_scale is not None and self.row_amax is not None:
            return dequantize_gguf_to_fp8(self.qweight, self.qtype, self.shape, self.inv_row_scale), self.row_amax
        return prequantize_gguf_fp8(self.qweight, self.qtype, self.shape)

    def to_mxfp8(self, *, swizzled_scales: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        return dequantize_gguf_to_mxfp8(self.qweight, self.qtype, self.shape, swizzled_scales=swizzled_scales)


# ==============================================================================
# Hardware Tensor-Core `RayGGUFLinear` (`MXFP8` / `FP8 E4M3` / `SM80 BF16`),
# Shared Multi-Projection Quantization, & Stage-C `return_fp8` Fusion
# ==============================================================================

GGUF_LINEAR_MODES: Tuple[str, ...] = ("auto", "mxfp8", "fp8", "bf16")
_FP8_UNIT_SCALE_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_fp8_unit_scale(device: torch.device) -> torch.Tensor:
    s = _FP8_UNIT_SCALE_CACHE.get(device)
    if s is None:
        s = torch.tensor(1.0 / FP8_E4M3_MAX, dtype=torch.float32, device=device)
        _FP8_UNIT_SCALE_CACHE[device] = s
    return s


def _effective_cuda_cc(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    if not torch.compiler.is_compiling():
        try:
            from ._ops import get_ray_ops

            ov = int(get_ray_ops().get_arch_dispatch_override())
            if ov > 0:
                return ov
        except Exception:
            pass
    maj, minr = torch.cuda.get_device_capability(device)
    return int(maj) * 10 + int(minr)


def _supports_mxfp8_tc(cc: int) -> bool:
    return hasattr(torch, "float8_e8m0fnu") and (cc >= 120 or (100 <= cc < 110))


def resolve_gguf_linear_mode(
    quant_mode: str,
    device: torch.device,
    in_features: int,
    out_features: int,
    out_dtype: torch.dtype = torch.bfloat16,
) -> str:
    """Resolves `"auto" | "mxfp8" | "fp8" | "bf16"` to an executable backend given SM arch & `(K, N)` alignment."""
    qmode = quant_mode.strip().lower()
    if qmode not in GGUF_LINEAR_MODES:
        raise ValueError(f"Unsupported quant_mode {quant_mode!r} (expected one of {GGUF_LINEAR_MODES})")
    if device.type != "cuda" or qmode == "bf16":
        return "bf16"
    if (int(in_features) % 32) != 0 or (int(out_features) % 16) != 0:
        return "bf16"

    cc = _effective_cuda_cc(device)
    if cc < 89:
        return "bf16"
    if qmode == "fp8":
        return "fp8"
    if qmode == "mxfp8":
        return "mxfp8" if _supports_mxfp8_tc(cc) else "fp8"
    # "auto": prefer block-scaled MXFP8 on SM100a/SM120a for BF16/FP16 outputs (32-elem outlier immunity + fused bias)
    if _supports_mxfp8_tc(cc) and out_dtype in (torch.bfloat16, torch.float16):
        return "mxfp8"
    return "fp8"


def quantize_activation_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-pass dynamic per-row `FP8 E4M3` activation quantizer returning `(x_fp8 [M, K], x_row_amax [M])`."""
    from . import custom_ops

    orig_shape = x.shape
    k = int(orig_shape[-1])
    x_2d = x.reshape(-1, k)
    x_fp8, x_amax = custom_ops.gguf_quant_act_fp8(x_2d)
    return x_fp8, x_amax


def quantize_activation_mxfp8(
    x: torch.Tensor,
    *,
    swizzled_scales: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-pass dynamic `32`-element `MXFP8` activation quantizer returning `(x_fp8 [M, K], x_ue8m0)`."""
    from . import custom_ops

    orig_shape = x.shape
    k = int(orig_shape[-1])
    x_2d = x.reshape(-1, k)
    x_fp8, x_sf = custom_ops.gguf_quant_act_mxfp8(x_2d, bool(swizzled_scales))
    return x_fp8, x_sf


@dataclass
class GGUFLoRAAdapter:
    """Zero-merge low-rank side-branch `scale * ((x @ lora_a.T) @ lora_b.T)` attached to a `RayGGUFLinear`."""

    name: str
    lora_a: torch.Tensor  # `[rank, in_features]`
    lora_b: torch.Tensor  # `[slice_out_features, rank]`
    scale: float = 1.0
    base_scale: float = 1.0  # `alpha / rank` before multiplying user `strength`
    out_slice: Optional[Tuple[int, int]] = None  # optional `(start, end)` along `out_features`


@dataclass
class GGUFPreQuantizedInput:
    """Pre-quantized input activation shared across sibling `RayGGUFLinear` projections (`Q/K/V`, `w1/w3`)."""

    orig_shape: Tuple[int, ...]
    in_features: int
    out_dtype: torch.dtype
    mode: str  # "mxfp8" or "fp8"
    x_fp8: torch.Tensor
    x_scale: torch.Tensor  # `uint8` blocked UE8M0 for `"mxfp8"`, or `float32 [M]` `x_row_amax` for `"fp8"`
    x_raw: Optional[torch.Tensor] = None  # original unquantized `x` view for full-BF16 zero-merge LoRA side-branches
    lora_h_cache: Optional[Dict[Tuple[int, torch.dtype], torch.Tensor]] = None


class RayGGUFLinear(torch.nn.Module):
    """Hardware Tensor-Core Linear layer backed directly by VRAM-compressed GGUF weights (`0` `BF16` load expansion).

    Dispatches across three hardware-matched paths:
      - `"mxfp8"` (`SM100a` / `SM120a`): 1-pass `GGUF -> MXFP8` (`128×4` `UE8M0`) + `torch._scaled_mm` (`QMMA.SF.16832`)
      - `"fp8"`   (`SM89+` Ada/Hopper/Blackwell): 1-pass `GGUF -> FP8 E4M3` + scalar `(1/448, 1/448)` `torch._scaled_mm`
        + fused 1-pass CUDA `(x_row_amax * w_row_amax) * y + bias` epilogue
      - `"bf16"`  (`SM80` Ampere / unaligned `(K, N)` / flattened `Conv` / autograd `x.requires_grad`):
        zero-spill `dequantize_gguf_tensor` + `torch.nn.functional.linear`

    Supports hot-swappable zero-merge `BF16`/`FP16` `(lora_a, lora_b, scale)` side-branch adapters (`0.000 MiB`
    detach residue) and pinned-CPU `qweight` offloading with async double-buffered `GGUFBlockPrefetcher` staging.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,
        qtype: Union[int, GGMLQuantizationType],
        *,
        bias: Optional[torch.Tensor] = None,
        row_amax: Optional[torch.Tensor] = None,
        inv_row_scale: Optional[torch.Tensor] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        quant_mode: str = "auto",
        cache_quantized_weight: bool = False,
        orig_weight_shape: Optional[Tuple[int, ...]] = None,
    ) -> None:
        super().__init__()
        if quant_mode.strip().lower() not in GGUF_LINEAR_MODES:
            raise ValueError(f"Unsupported quant_mode {quant_mode!r} (expected {GGUF_LINEAR_MODES})")
        self.in_features: int = int(in_features)
        self.out_features: int = int(out_features)
        self.qtype: Union[int, GGMLQuantizationType] = (
            GGMLQuantizationType(int(qtype)) if int(qtype) in GGML_QUANT_SIZES else int(qtype)
        )
        self.compute_dtype: torch.dtype = compute_dtype
        self.quant_mode: str = quant_mode.strip().lower()
        self.cache_quantized_weight: bool = bool(cache_quantized_weight)
        self.orig_weight_shape: Tuple[int, ...] = (
            tuple(int(d) for d in orig_weight_shape)
            if orig_weight_shape is not None
            else (self.out_features, self.in_features)
        )

        qw = qweight.detach().contiguous()
        self.register_buffer("qweight", qw)

        if row_amax is None and qw.is_cuda and self.out_features > 0 and self.in_features > 0:
            eff_blk = GGML_QUANT_SIZES[int(self.qtype)][0] if int(self.qtype) in GGML_QUANT_SIZES else 1
            if (self.in_features % eff_blk) == 0:
                row_amax = extract_gguf_row_amax(qw, int(self.qtype), (self.out_features, self.in_features))
        if row_amax is not None:
            ra = row_amax.detach().reshape(self.out_features).to(dtype=torch.float32, device=qw.device).contiguous()
            inv_s = (
                inv_row_scale.detach().reshape(self.out_features).to(dtype=torch.float32, device=qw.device).contiguous()
                if inv_row_scale is not None
                else (FP8_E4M3_MAX / ra).contiguous()
            )
            self.register_buffer("w_row_amax", ra)
            self.register_buffer("w_inv_row_scale", inv_s)
        else:
            self.register_buffer("w_row_amax", None)
            self.register_buffer("w_inv_row_scale", None)

        if bias is not None:
            self.register_buffer("bias", bias.detach().reshape(self.out_features).to(device=qw.device).contiguous())
        else:
            self.register_buffer("bias", None)

        self.register_buffer(
            "_fp8_unit_scale",
            torch.tensor(1.0 / FP8_E4M3_MAX, dtype=torch.float32, device=qw.device),
            persistent=False,
        )
        self._cached_fp8: Optional[torch.Tensor] = None
        self._cached_mxfp8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._cached_bias_dt: Dict[torch.dtype, torch.Tensor] = {}
        self._prefetched_qweight: Optional[torch.Tensor] = None
        self._offloaded_exec_device: Optional[torch.device] = None
        self._lora_adapters: List[GGUFLoRAAdapter] = []

    @classmethod
    def from_compressed(
        cls,
        comp: GGUFCompressedTensor,
        *,
        bias: Optional[torch.Tensor] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        quant_mode: str = "auto",
        cache_quantized_weight: bool = False,
    ) -> "RayGGUFLinear":
        if len(comp.shape) < 2:
            raise ValueError(f"RayGGUFLinear expects >=2D weight tensor, got shape={comp.shape} for {comp.name!r}")
        out_f = int(comp.shape[0])
        in_f = 1
        for d in comp.shape[1:]:
            in_f *= int(d)
        r_amax = comp.row_amax
        inv_s = comp.inv_row_scale
        if len(comp.shape) > 2 and r_amax is not None and r_amax.numel() != out_f:
            r_amax = None
            inv_s = None
        return cls(
            in_features=in_f,
            out_features=out_f,
            qweight=comp.qweight,
            qtype=comp.qtype,
            bias=bias,
            row_amax=r_amax,
            inv_row_scale=inv_s,
            compute_dtype=compute_dtype,
            quant_mode=quant_mode,
            cache_quantized_weight=cache_quantized_weight,
            orig_weight_shape=comp.shape,
        )

    @classmethod
    def from_gguf(
        cls,
        reader: RayGGUFReader,
        weight_name: Union[str, int, GGUFTensorInfo],
        bias_name: Optional[Union[str, int, GGUFTensorInfo]] = None,
        *,
        device: Union[str, torch.device] = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
        quant_mode: str = "auto",
        cache_quantized_weight: bool = False,
    ) -> "RayGGUFLinear":
        dev = torch.device(device)
        info = reader.resolve_tensor(weight_name)
        bias_t: Optional[torch.Tensor] = None
        if bias_name is not None and (not isinstance(bias_name, str) or bias_name in reader):
            loaded_b = reader.load_gguf_parameter(
                bias_name, device=dev, compute_dtype=compute_dtype, include_default_keep_fp32=False
            )
            bias_t = loaded_b.unpack(compute_dtype) if isinstance(loaded_b, GGUFCompressedTensor) else loaded_b

        if info.is_quantized:
            raw_u8 = reader.stream_tensor_to_cuda(info, device=dev)
            comp = GGUFCompressedTensor(
                name=info.orig_name,
                qweight=raw_u8,
                qtype=info.qtype,
                shape=info.orig_shape,
            )
            return cls.from_compressed(
                comp,
                bias=bias_t,
                compute_dtype=compute_dtype,
                quant_mode=quant_mode,
                cache_quantized_weight=cache_quantized_weight,
            )

        plain_w = reader.read_plain_tensor(info, device=dev, use_orig_shape=True)
        out_f = int(plain_w.shape[0])
        in_f = int(plain_w.numel()) // out_f
        return cls(
            in_features=in_f,
            out_features=out_f,
            qweight=plain_w.reshape(out_f, in_f),
            qtype=info.qtype,
            bias=bias_t,
            compute_dtype=compute_dtype,
            quant_mode=quant_mode,
            cache_quantized_weight=cache_quantized_weight,
            orig_weight_shape=tuple(int(d) for d in plain_w.shape),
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
        if self.qweight.is_cuda:
            total += self.qweight.numel() * self.qweight.element_size()
        for buf in (self.w_row_amax, self.w_inv_row_scale, self.bias):
            if buf is not None and buf.is_cuda:
                total += buf.numel() * buf.element_size()
        if self._cached_fp8 is not None and self._cached_fp8.is_cuda:
            total += self._cached_fp8.numel()
        if self._cached_mxfp8 is not None and self._cached_mxfp8[0].is_cuda:
            total += self._cached_mxfp8[0].numel() + self._cached_mxfp8[1].numel()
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
            or self._offloaded_exec_device is not None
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
    ) -> GGUFLoRAAdapter:
        """Attaches a zero-merge low-rank `(lora_a [R, K], lora_b [N_slice, R])` side-branch adapter."""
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

        target_dev = self.device
        target_dt = self.compute_dtype if dtype is None else dtype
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
        elif norm_slice is None:
            self._lora_adapters = [ad for ad in self._lora_adapters if ad.name != name]
        else:
            self._lora_adapters = [ad for ad in self._lora_adapters if ad.name != name]
        eff_base = float(scale if base_scale is None else base_scale)
        adapter = GGUFLoRAAdapter(
            name=str(name),
            lora_a=a_ready,
            lora_b=b_ready,
            scale=float(scale),
            base_scale=eff_base,
            out_slice=norm_slice,
        )
        self._lora_adapters.append(adapter)
        return adapter

    def clear_loras(self, name: Optional[str] = None) -> int:
        """Removes all (or matching `name` / `name:*`) LoRA adapters with `0 B` VRAM residue."""
        if name is None:
            n = len(self._lora_adapters)
            self._lora_adapters.clear()
            return n
        pfx = f"{name}:"
        before = len(self._lora_adapters)
        self._lora_adapters = [
            ad for ad in self._lora_adapters if not (ad.name == name or ad.name.startswith(pfx))
        ]
        return before - len(self._lora_adapters)

    def set_lora_strength(self, strength: float, name: Optional[str] = None) -> None:
        """Updates `scale = strength * base_scale` in-place without reallocating GPU LoRA weights."""
        s = float(strength)
        pfx = f"{name}:" if name is not None else ""
        for ad in self._lora_adapters:
            if name is None or ad.name == name or ad.name.startswith(pfx):
                ad.scale = s * ad.base_scale

    def _apply_lora_2d(
        self,
        x_raw: Optional[torch.Tensor],
        y_2d: torch.Tensor,
        *,
        h_cache: Optional[Dict[Tuple[int, torch.dtype], torch.Tensor]] = None,
    ) -> torch.Tensor:
        if not self._lora_adapters or x_raw is None or y_2d.numel() == 0:
            return y_2d
        out_dt = y_2d.dtype
        work_dt = out_dt if out_dt in (torch.bfloat16, torch.float16, torch.float32) else self.compute_dtype
        x_2d = x_raw.reshape(-1, self.in_features)
        x_w = x_2d if x_2d.dtype == work_dt else x_2d.to(dtype=work_dt)
        y_acc = y_2d if y_2d.dtype == work_dt else y_2d.to(dtype=work_dt)
        can_cache = h_cache is not None and not torch.compiler.is_compiling()
        sliced_cloned = False

        for ad in self._lora_adapters:
            sc = float(ad.scale)
            if sc == 0.0 and not (ad.lora_a.requires_grad or ad.lora_b.requires_grad):
                continue
            a_w = ad.lora_a if ad.lora_a.dtype == work_dt else ad.lora_a.to(dtype=work_dt)
            b_w = ad.lora_b if ad.lora_b.dtype == work_dt else ad.lora_b.to(dtype=work_dt)
            cache_key = (id(ad.lora_a), work_dt)
            if can_cache and cache_key in h_cache:  # type: ignore[operator]
                h = h_cache[cache_key]  # type: ignore[index]
            else:
                h = torch.mm(x_w, a_w.t())
                if can_cache:
                    h_cache[cache_key] = h  # type: ignore[index]

            if ad.out_slice is None:
                y_acc = torch.addmm(y_acc, h, b_w.t(), beta=1.0, alpha=sc)
            else:
                s0, s1 = ad.out_slice
                delta = torch.mm(h, b_w.t())
                if sc != 1.0:
                    delta = delta * sc
                if not sliced_cloned:
                    y_acc = y_acc.clone()
                    sliced_cloned = True
                y_acc[:, s0:s1] = y_acc[:, s0:s1] + delta

        return y_acc if y_acc.dtype == out_dt else y_acc.to(dtype=out_dt)

    def clear_weight_cache(self) -> None:
        self._cached_fp8 = None
        self._cached_mxfp8 = None
        self._cached_bias_dt.clear()

    def unpack_weight(self, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = self.compute_dtype if out_dtype is None else out_dtype
        qw = self._active_qweight(self.device)
        w_2d = dequantize_gguf_tensor(
            qw, int(self.qtype), (self.out_features, self.in_features), out_dtype=dt
        )
        return w_2d.reshape(self.orig_weight_shape)

    def _resolve_out_dtype(self, x_dtype: torch.dtype) -> torch.dtype:
        if x_dtype in (torch.float16, torch.bfloat16, torch.float32):
            return x_dtype
        return self.compute_dtype

    def resolve_active_mode(self, x: torch.Tensor) -> str:
        if not x.is_cuda or not self._has_cuda_weight_path() or x.numel() == 0:
            return "bf16"
        if int(self.qtype) in GGML_QUANT_SIZES and (self.in_features % GGML_QUANT_SIZES[int(self.qtype)][0]) != 0:
            return "bf16"
        if torch.is_grad_enabled() and (
            x.requires_grad or (self.bias is not None and self.bias.requires_grad)
        ):
            return "bf16"
        out_dt = self._resolve_out_dtype(x.dtype)
        return resolve_gguf_linear_mode(
            self.quant_mode, x.device, self.in_features, self.out_features, out_dtype=out_dt
        )

    def _get_typed_bias(self, dt: torch.dtype, dev: Optional[torch.device] = None) -> Optional[torch.Tensor]:
        if self.bias is None:
            return None
        b = self.bias if (dev is None or self.bias.device == dev) else self.bias.to(device=dev)
        if b.dtype == dt and b is self.bias:
            return b
        if torch.compiler.is_compiling():
            return b.to(dtype=dt)
        cached = self._cached_bias_dt.get(dt)
        target_dev = b.device
        if cached is None or cached.device != target_dev:
            cached = b.to(dtype=dt).contiguous()
            self._cached_bias_dt[dt] = cached
        return cached

    def _get_fp8_weight(self, target_device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        from . import custom_ops

        qw = self._active_qweight(target_device)
        if self.w_row_amax is None or self.w_inv_row_scale is None:
            r_amax = extract_gguf_row_amax(
                qw, int(self.qtype), (self.out_features, self.in_features)
            )
            inv_s = (FP8_E4M3_MAX / r_amax).contiguous()
            if not torch.compiler.is_compiling():
                self.w_row_amax = r_amax
                self.w_inv_row_scale = inv_s
        else:
            r_amax = self.w_row_amax if self.w_row_amax.device == target_device else self.w_row_amax.to(target_device)
            inv_s = (
                self.w_inv_row_scale
                if self.w_inv_row_scale.device == target_device
                else self.w_inv_row_scale.to(target_device)
            )

        if self.cache_quantized_weight and self._cached_fp8 is not None and self._cached_fp8.device == target_device:
            return self._cached_fp8, r_amax
        w_fp8 = custom_ops.gguf_dequant_to_fp8(
            qw, inv_s, int(self.qtype), self.out_features, self.in_features
        )
        if self.cache_quantized_weight and not torch.compiler.is_compiling():
            self._cached_fp8 = w_fp8
        return w_fp8, r_amax

    def _get_mxfp8_weight(self, target_device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        from . import custom_ops

        if (
            self.cache_quantized_weight
            and self._cached_mxfp8 is not None
            and self._cached_mxfp8[0].device == target_device
        ):
            return self._cached_mxfp8
        qw = self._active_qweight(target_device)
        w_fp8, w_sf = custom_ops.gguf_dequant_to_mxfp8(
            qw, int(self.qtype), self.out_features, self.in_features, True
        )
        if self.cache_quantized_weight and not torch.compiler.is_compiling():
            self._cached_mxfp8 = (w_fp8, w_sf)
        return w_fp8, w_sf

    def quantize_input(self, x: torch.Tensor, *, enable_lora_cache: bool = False) -> Optional[GGUFPreQuantizedInput]:
        """Pre-quantizes activation `x` (`[*batch, in_features]`) for reuse across sibling `RayGGUFLinear`s."""
        if int(x.shape[-1]) != self.in_features:
            raise ValueError(f"Expected last dim {self.in_features}, got {tuple(x.shape)}")
        mode = self.resolve_active_mode(x)
        if mode == "bf16":
            return None
        out_dt = self._resolve_out_dtype(x.dtype)
        x_2d = x.reshape(-1, self.in_features)
        h_cache: Optional[Dict[Tuple[int, torch.dtype], torch.Tensor]] = (
            {} if (enable_lora_cache and not torch.compiler.is_compiling()) else None
        )
        if mode == "mxfp8":
            from . import custom_ops

            x_fp8, x_sf = custom_ops.gguf_quant_act_mxfp8(x_2d, True)
            return GGUFPreQuantizedInput(
                orig_shape=tuple(int(d) for d in x.shape),
                in_features=self.in_features,
                out_dtype=out_dt,
                mode="mxfp8",
                x_fp8=x_fp8,
                x_scale=x_sf,
                x_raw=x,
                lora_h_cache=h_cache,
            )
        from . import custom_ops

        x_fp8, x_amax = custom_ops.gguf_quant_act_fp8(x_2d)
        return GGUFPreQuantizedInput(
            orig_shape=tuple(int(d) for d in x.shape),
            in_features=self.in_features,
            out_dtype=out_dt,
            mode="fp8",
            x_fp8=x_fp8,
            x_scale=x_amax,
            x_raw=x,
            lora_h_cache=h_cache,
        )

    def forward_prequantized(self, pre_x: GGUFPreQuantizedInput) -> torch.Tensor:
        """Executes Tensor-Core GEMM directly from a shared `GGUFPreQuantizedInput` (`0` redundant quant passes)."""
        out_shape = (*pre_x.orig_shape[:-1], self.out_features)
        out_dt = pre_x.out_dtype
        target_dev = pre_x.x_fp8.device
        if pre_x.mode == "mxfp8":
            w_fp8, w_sf = self._get_mxfp8_weight(target_dev)
            sa = pre_x.x_scale.view(torch.float8_e8m0fnu)
            sb = w_sf.view(torch.float8_e8m0fnu)
            if out_dt in (torch.bfloat16, torch.float16):
                b_arg = self._get_typed_bias(out_dt, target_dev)
                y_2d = torch._scaled_mm(pre_x.x_fp8, w_fp8.t(), scale_a=sa, scale_b=sb, bias=b_arg, out_dtype=out_dt)
            else:
                y_2d = torch._scaled_mm(
                    pre_x.x_fp8, w_fp8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32
                )
                if self.bias is not None:
                    b_f32 = self.bias if self.bias.device == target_dev else self.bias.to(target_dev)
                    y_2d = y_2d + b_f32.float()
            if self._lora_adapters:
                y_2d = self._apply_lora_2d(pre_x.x_raw, y_2d, h_cache=pre_x.lora_h_cache)
            return y_2d.reshape(out_shape)

        from . import custom_ops

        w_fp8, w_amax = self._get_fp8_weight(target_dev)
        unit_s = (
            self._fp8_unit_scale
            if self._fp8_unit_scale.device == target_dev
            else self._fp8_unit_scale.to(device=target_dev)
        )
        mm_f32 = torch._scaled_mm(
            pre_x.x_fp8,
            w_fp8.t(),
            scale_a=unit_s,
            scale_b=unit_s,
            out_dtype=torch.float32,
        )
        b_ep = (
            None
            if self.bias is None
            else (self.bias if self.bias.device == target_dev else self.bias.to(device=target_dev))
        )
        y_2d = custom_ops.gguf_fp8_rescale_epilogue(
            mm_f32, pre_x.x_scale, w_amax, b_ep, _OUT_DTYPE_TO_CODE[out_dt]
        )
        if self._lora_adapters:
            y_2d = self._apply_lora_2d(pre_x.x_raw, y_2d, h_cache=pre_x.lora_h_cache)
        return y_2d.reshape(out_shape)

    def _forward_bf16_fallback(self, x: torch.Tensor) -> torch.Tensor:
        out_dt = self._resolve_out_dtype(x.dtype)
        work_dt = out_dt if out_dt in (torch.float16, torch.bfloat16, torch.float32) else self.compute_dtype
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], self.out_features), dtype=out_dt)
        if (
            x.is_cuda
            and (
                self._has_cuda_weight_path()
                or int(self.qtype) in GGML_QUANT_SIZES
                or int(self.qtype) == GGUF_QTYPE_F8_E4M3
            )
        ) or (
            not x.is_cuda
            and self.qweight.dtype == torch.uint8
            and int(self.qtype)
            in (
                int(GGMLQuantizationType.Q8_0),
                int(GGMLQuantizationType.Q4_0),
                GGUF_QTYPE_F8_E4M3,
            )
        ):
            qw = self._active_qweight(x.device)
            w = dequantize_gguf_tensor(
                qw, int(self.qtype), (self.out_features, self.in_features), out_dtype=work_dt
            )
        else:
            w = self.qweight.to(device=x.device, dtype=work_dt).reshape(self.out_features, self.in_features)
        b_w = self._get_typed_bias(work_dt, x.device)
        y = torch.nn.functional.linear(x.to(dtype=work_dt), w, b_w)
        if self._lora_adapters:
            y_2d = self._apply_lora_2d(x, y.reshape(-1, self.out_features))
            y = y_2d.reshape(*x.shape[:-1], self.out_features)
        return y if y.dtype == out_dt else y.to(dtype=out_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if int(x.shape[-1]) != self.in_features:
            raise ValueError(f"Expected input last dim {self.in_features}, got {tuple(x.shape)}")
        pre_x = self.quantize_input(x)
        if pre_x is None:
            return self._forward_bf16_fallback(x)
        return self.forward_prequantized(pre_x)

    def forward_stage_c_fp8(
        self,
        out_fp8: torch.Tensor,
        out_scale: torch.Tensor,
        *,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Consumes `ray_attention(..., return_fp8=True)` `(out_fp8 [B, S, H, D], out_scale [B, S, H])`
        directly into `to_out` Tensor Cores with **`0` intermediate `BF16` HBM round-trip**."""
        target_dt = self.compute_dtype if out_dtype is None else out_dtype
        if out_fp8.ndim == 4:
            batch_dims = (int(out_fp8.size(0)), int(out_fp8.size(1)))
            head_dim = int(out_fp8.size(3))
            tot_in = int(out_fp8.size(2)) * head_dim
        elif out_fp8.ndim == 3 and out_scale.ndim == 2:
            batch_dims = (int(out_fp8.size(0)),)
            head_dim = int(out_fp8.size(2))
            tot_in = int(out_fp8.size(1)) * head_dim
        else:
            raise ValueError(
                f"Expected NHD Stage-C out_fp8 [B, S, H, D] (or [S_tot, H, D]), got shape={tuple(out_fp8.shape)}"
            )

        if tot_in != self.in_features:
            raise ValueError(f"Stage-C H*D ({tot_in}) != RayGGUFLinear.in_features ({self.in_features})")

        row_blk_unaligned = (
            int(self.qtype) in GGML_QUANT_SIZES and (self.in_features % GGML_QUANT_SIZES[int(self.qtype)][0]) != 0
        )
        mode = (
            "bf16"
            if (not out_fp8.is_cuda or not self._has_cuda_weight_path() or out_fp8.numel() == 0 or row_blk_unaligned)
            else resolve_gguf_linear_mode(
                self.quant_mode, out_fp8.device, self.in_features, self.out_features, out_dtype=target_dt
            )
        )
        if mode == "bf16" or (head_dim % 4) != 0:
            x_bf16 = (out_fp8.to(torch.float32) * out_scale.unsqueeze(-1)).to(dtype=target_dt)
            return self._forward_bf16_fallback(x_bf16.reshape(*batch_dims, self.in_features))

        x_lora: Optional[torch.Tensor] = None
        if self._lora_adapters:
            x_lora = (out_fp8.to(torch.float32) * out_scale.unsqueeze(-1)).to(dtype=target_dt).reshape(
                *batch_dims, self.in_features
            )

        from . import custom_ops

        if mode == "mxfp8" and (head_dim % 32) == 0:
            x_mx, sf_mx = custom_ops.gguf_stage_c_to_mxfp8(out_fp8, out_scale, head_dim, True)
            pre = GGUFPreQuantizedInput(
                orig_shape=(*batch_dims, self.in_features),
                in_features=self.in_features,
                out_dtype=target_dt,
                mode="mxfp8",
                x_fp8=x_mx,
                x_scale=sf_mx,
                x_raw=x_lora,
            )
            return self.forward_prequantized(pre)

        x_r, r_amax = custom_ops.gguf_stage_c_to_fp8_row(out_fp8, out_scale, head_dim)
        pre = GGUFPreQuantizedInput(
            orig_shape=(*batch_dims, self.in_features),
            in_features=self.in_features,
            out_dtype=target_dt,
            mode="fp8",
            x_fp8=x_r,
            x_scale=r_amax,
            x_raw=x_lora,
        )
        return self.forward_prequantized(pre)

    def extra_repr(self) -> str:
        qt_name = self.qtype.name if isinstance(self.qtype, GGMLQuantizationType) else f"qtype={self.qtype}"
        lora_str = f", loras={len(self._lora_adapters)}" if self._lora_adapters else ""
        off_str = ", offloaded=True" if (not self.qweight.is_cuda and self._offloaded_exec_device is not None) else ""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"qtype={qt_name}, quant_mode={self.quant_mode!r}, bias={self.bias is not None}{lora_str}{off_str}"
        )


def project_shared_gguf(
    x: torch.Tensor,
    layers: Sequence[torch.nn.Module],
) -> Tuple[torch.Tensor, ...]:
    """Quantizes `x` **once** across sibling `RayGGUFLinear` modules (`(to_q, to_k, to_v)`, `(w1, w3)`),
    saving `-50%` to `-75%` activation quantization HBM traffic with `MaxDiff = 0.0` bit parity."""
    n_layers = len(layers)
    if n_layers == 0:
        return ()
    if n_layers == 1:
        return (layers[0](x),)

    # Identify the dominant active Tensor-Core mode shared by >=2 RayGGUFLinear siblings
    shared_leader: Optional[RayGGUFLinear] = None
    shared_mode: Optional[str] = None
    match_count = 0
    for mod in layers:
        if isinstance(mod, RayGGUFLinear) and mod.in_features == int(x.shape[-1]):
            m = mod.resolve_active_mode(x)
            if m in ("mxfp8", "fp8"):
                if shared_leader is None:
                    shared_leader = mod
                    shared_mode = m
                    match_count = 1
                elif m == shared_mode:
                    match_count += 1

    if shared_leader is None or match_count < 2:
        from .fp8_linear import RayFP8Linear, project_shared_fp8

        if any(isinstance(mod, RayFP8Linear) for mod in layers):
            return project_shared_fp8(x, layers)

        from .convrot import RayConvRotLinear, project_shared_convrot

        if any(isinstance(mod, RayConvRotLinear) for mod in layers):
            return project_shared_convrot(x, layers)
        return tuple(mod(x) for mod in layers)

    any_lora = any(isinstance(m, RayGGUFLinear) and bool(m._lora_adapters) for m in layers)
    pre_x = shared_leader.quantize_input(x, enable_lora_cache=any_lora)
    if pre_x is None:
        return tuple(mod(x) for mod in layers)

    outs: List[torch.Tensor] = []
    for mod in layers:
        if (
            isinstance(mod, RayGGUFLinear)
            and mod.in_features == pre_x.in_features
            and mod.resolve_active_mode(x) == pre_x.mode
        ):
            outs.append(mod.forward_prequantized(pre_x))
        else:
            outs.append(mod(x))
    return tuple(outs)


_NON_FP8_COMPUTE_DTYPES: Tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def resolve_linear_compute_dtype(
    mod: Optional[torch.nn.Module],
    default: torch.dtype = torch.bfloat16,
) -> torch.dtype:
    """Duck-typed compute/weight dtype resolver across `RayFP8Linear`, `RayConvRotLinear`, `RayGGUFLinear`,
    `RayFP32Linear`, `nn.Linear` (filtering raw `FP8` storage weights), Norms, and container modules."""
    if mod is None:
        return default
    cd = getattr(mod, "compute_dtype", None)
    if isinstance(cd, torch.dtype) and cd in _NON_FP8_COMPUTE_DTYPES:
        return cd
    dt = getattr(mod, "dtype", None)
    if isinstance(dt, torch.dtype) and dt in _NON_FP8_COMPUTE_DTYPES:
        return dt
    w = getattr(mod, "weight", getattr(mod, "scale", None))
    if isinstance(w, torch.Tensor) and w.dtype in _NON_FP8_COMPUTE_DTYPES:
        return w.dtype
    if not isinstance(mod, torch.nn.Module):
        return default
    for p in mod.parameters(recurse=False):
        if p.dtype in _NON_FP8_COMPUTE_DTYPES:
            return p.dtype
    for sub in mod.modules():
        if sub is mod:
            continue
        sub_cd = getattr(sub, "compute_dtype", None)
        if isinstance(sub_cd, torch.dtype) and sub_cd in _NON_FP8_COMPUTE_DTYPES:
            return sub_cd
        sub_dt = getattr(sub, "dtype", None)
        if isinstance(sub_dt, torch.dtype) and sub_dt in _NON_FP8_COMPUTE_DTYPES:
            return sub_dt
        sub_w = getattr(sub, "weight", getattr(sub, "scale", None))
        if isinstance(sub_w, torch.Tensor) and sub_w.dtype in _NON_FP8_COMPUTE_DTYPES:
            return sub_w.dtype
    for p in mod.parameters(recurse=True):
        if p.dtype in _NON_FP8_COMPUTE_DTYPES:
            return p.dtype
    return default


def project_qkv_gguf(
    attn_mod: torch.nn.Module,
    hidden_states: torch.Tensor,
    *,
    added: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adapter-ready `qkv_proj_fn(attn, hidden_states)` sharing 1 activation quantization pass across `(Q, K, V)`."""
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
            q, k, v = project_shared_gguf(hidden_states, (q_m, k_m, v_m))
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

    if isinstance(attn_mod, torch.nn.ModuleDict) and "q" in attn_mod and "k" in attn_mod and "v" in attn_mod:
        q, k, v = project_shared_gguf(hidden_states, (attn_mod["q"], attn_mod["k"], attn_mod["v"]))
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
        if isinstance(proj_dict, torch.nn.ModuleDict) and "q" in proj_dict and "k" in proj_dict and "v" in proj_dict:
            q, k, v = project_shared_gguf(hidden_states, (proj_dict["q"], proj_dict["k"], proj_dict["v"]))
            return q, k, v
        raise AttributeError(f"Cannot locate (to_q, to_k, to_v) or fused qkv on {type(attn_mod).__name__}")
    q, k, v = project_shared_gguf(hidden_states, (q_m, k_m, v_m))
    return q, k, v


def bind_gguf_qkv_hook(attn_mod: torch.nn.Module) -> torch.nn.Module:
    """Attaches `.project_qkv(x)` (and `.project_added_qkv(x)` if MMDiT) onto `attn_mod` for zero-overhead QKV sharing."""
    fn_qkv = lambda x, _m=attn_mod: project_qkv_gguf(_m, x, added=False)
    fn_qkv._is_ray_bound_qkv = True  # type: ignore[attr-defined]
    attn_mod.project_qkv = fn_qkv  # type: ignore[attr-defined]
    if getattr(attn_mod, "add_q_proj", None) is not None or getattr(attn_mod, "to_added_qkv", None) is not None:
        fn_add = lambda x, _m=attn_mod: project_qkv_gguf(_m, x, added=True)
        fn_add._is_ray_bound_qkv = True  # type: ignore[attr-defined]
        attn_mod.project_added_qkv = fn_add  # type: ignore[attr-defined]
    return attn_mod


def bind_all_gguf_qkv_hooks(model: torch.nn.Module) -> int:
    """Walks `model` and binds `.project_qkv` / `.project_added_qkv` onto all attention submodules holding `RayGGUFLinear`."""
    bound = 0
    triplet_attrs = (
        ("to_q", "to_k", "to_v"),
        ("q_proj", "k_proj", "v_proj"),
        ("q", "k", "v"),
        ("wq", "wk", "wv"),
    )
    for sub_m in model.modules():
        if sub_m is model:
            continue
        matched = False
        for qa, ka, va in triplet_attrs:
            qm, km, vm = getattr(sub_m, qa, None), getattr(sub_m, ka, None), getattr(sub_m, va, None)
            if isinstance(qm, RayGGUFLinear) and isinstance(km, RayGGUFLinear) and isinstance(vm, RayGGUFLinear):
                bind_gguf_qkv_hook(sub_m)
                matched = True
                break
        if not matched and isinstance(getattr(sub_m, "to_qkv", None), RayGGUFLinear):
            bind_gguf_qkv_hook(sub_m)
            matched = True
        elif not matched and isinstance(getattr(sub_m, "qkv", None), RayGGUFLinear):
            bind_gguf_qkv_hook(sub_m)
            matched = True
        if matched:
            bound += 1
    return bound


def forward_to_out_stage_c_fp8(
    to_out_mod: torch.nn.Module,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Routes Stage-C `(out_fp8, out_scale)` directly into `attn.to_out` (`RayGGUFLinear` or Diffusers `ModuleList`)."""
    if isinstance(to_out_mod, RayGGUFLinear):
        return to_out_mod.forward_stage_c_fp8(out_fp8, out_scale, out_dtype=out_dtype)

    from .fp8_linear import RayFP8Linear, forward_to_out_stage_c_fp8_linear

    if isinstance(to_out_mod, RayFP8Linear) or (
        isinstance(to_out_mod, (torch.nn.ModuleList, torch.nn.Sequential))
        and len(to_out_mod) > 0
        and isinstance(to_out_mod[0], RayFP8Linear)
    ):
        return forward_to_out_stage_c_fp8_linear(to_out_mod, out_fp8, out_scale, out_dtype=out_dtype)

    from .convrot import RayConvRotLinear, forward_to_out_stage_c_convrot

    if isinstance(to_out_mod, RayConvRotLinear) or (
        isinstance(to_out_mod, (torch.nn.ModuleList, torch.nn.Sequential))
        and len(to_out_mod) > 0
        and isinstance(to_out_mod[0], RayConvRotLinear)
    ):
        return forward_to_out_stage_c_convrot(to_out_mod, out_fp8, out_scale, out_dtype=out_dtype)
    if isinstance(to_out_mod, (torch.nn.ModuleList, torch.nn.Sequential)) and len(to_out_mod) > 0:
        first = to_out_mod[0]
        if isinstance(first, RayGGUFLinear):
            y = first.forward_stage_c_fp8(out_fp8, out_scale, out_dtype=out_dtype)
            for sub in list(to_out_mod)[1:]:
                y = sub(y)
            return y
    # Fallback for plain nn.Linear / wrapped modules: dequantize to `out_dtype`
    if out_fp8.ndim == 4:
        b, s, h, d = out_fp8.shape
        x_dense = (out_fp8.to(torch.float32) * out_scale.unsqueeze(-1)).to(dtype=out_dtype).reshape(b, s, h * d)
    else:
        s, h, d = out_fp8.shape
        x_dense = (out_fp8.to(torch.float32) * out_scale.unsqueeze(-1)).to(dtype=out_dtype).reshape(s, h * d)
    if isinstance(to_out_mod, torch.nn.ModuleList):
        y = x_dense
        for sub in to_out_mod:
            y = sub(y)
        return y
    return to_out_mod(x_dense)


# ==============================================================================
# Zero-Dependency `.safetensors` Reader & Zero-Merge GGUF LoRA Engine
# ==============================================================================

from ._safetensors import (
    SAFETENSORS_DTYPE_TO_TORCH as _SAFETENSORS_DTYPE_MAP,
    inspect_safetensors_metadata,
    load_safetensors_state_dict,
)


@dataclass
class GGUFAdaLNCurveAdapter:
    """Continuous timestep-curve `adaLN` adapter (`strength * (c(t) @ diff.T + diff_b)` against `adaln_t_table`)."""

    target_key: str
    diff: torch.Tensor  # `[out_features, curve_dim]` float32 on GPU
    diff_b: Optional[torch.Tensor] = None  # `[out_features]` float32 on GPU


@dataclass
class _GGUFParamBackup:
    """Lossless CPU bit-backup for in-place `nn.Parameter` / buffer table LoRAs (`scale_shift_table`, `norm.diff`)."""

    target_obj: torch.Tensor
    orig_cpu: torch.Tensor
    delta_gpu: torch.Tensor  # unscaled `base_scale * delta` so `set_gguf_lora_strength` updates cleanly!


@dataclass
class GGUFActiveLoRA:
    """Handle tracking all side-branches, forward hooks, parameter backups, and `adaLN` curve tables for a LoRA."""

    name: str
    path: Optional[str] = None
    strength: float = 1.0
    metadata: Dict[str, str] = field(default_factory=dict)
    manual_sigmas: Optional[List[float]] = None
    attached_modules: List[str] = field(default_factory=list)
    unmatched_keys: List[str] = field(default_factory=list)
    adaln_t_table: Optional[torch.Tensor] = None  # `[T_bins, curve_dim]` float32
    adaln_curve_adapters: Dict[str, GGUFAdaLNCurveAdapter] = field(default_factory=dict)
    current_timesteps: Optional[torch.Tensor] = None
    _ray_linears: List[RayGGUFLinear] = field(default_factory=list, repr=False)
    _hook_handles: List[Any] = field(default_factory=list, repr=False)
    _hook_tensors: List[torch.Tensor] = field(default_factory=list, repr=False)
    _param_backups: List[_GGUFParamBackup] = field(default_factory=list, repr=False)

    def eval_t_curve(self, timesteps: Union[float, int, torch.Tensor]) -> Optional[torch.Tensor]:
        """Linearly interpolates `adaln_t_table` `[T_bins, C]` at continuous `timesteps` in `[0, 1]`."""
        tbl = self.adaln_t_table
        if tbl is None:
            return None
        max_idx = int(tbl.shape[0]) - 1
        if max_idx <= 0:
            return tbl[:1]
        if not isinstance(timesteps, torch.Tensor):
            t_t = torch.tensor([float(timesteps)], dtype=torch.float32, device=tbl.device)
        else:
            t_t = timesteps.to(device=tbl.device, dtype=torch.float32).reshape(-1)
        pos = t_t.clamp(0.0, 1.0) * float(max_idx)
        idx0 = pos.floor().long().clamp(0, max_idx - 1)
        idx1 = (idx0 + 1).clamp(0, max_idx)
        frac = (pos - idx0.float()).unsqueeze(-1)
        v0 = tbl.index_select(0, idx0)
        v1 = tbl.index_select(0, idx1)
        return v0 + frac * (v1 - v0)

    def eval_adaln_delta(
        self,
        target_key: str,
        timesteps: Union[float, int, torch.Tensor],
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> Optional[torch.Tensor]:
        """Evaluates `strength * (eval_t_curve(timesteps) @ diff.T + diff_b)` (`[B, out_features]`) for `target_key`."""
        ad = self.adaln_curve_adapters.get(target_key)
        if ad is None or self.adaln_t_table is None:
            return None
        c_t = self.eval_t_curve(timesteps)
        if c_t is None:
            return None
        delta = torch.mm(c_t, ad.diff.t())
        if ad.diff_b is not None:
            delta = delta + ad.diff_b.unsqueeze(0)
        if self.strength != 1.0:
            delta = delta * float(self.strength)
        return delta if delta.dtype == out_dtype else delta.to(dtype=out_dtype)


_LORA_STRIP_PREFIXES: Tuple[str, ...] = (
    "base_model.model.",
    "diffusion_model.",
    "transformer.",
    "model.diffusion_model.",
    "model.",
    "unet.",
    "dit.",
)

_LORA_DOWN_SUFFIXES: Tuple[str, ...] = (
    ".lora_down.weight",
    ".lora_A.default.weight",
    ".lora_A.weight",
    ".lora.down.weight",
    ".lora_linear_layer.down.weight",
)

_LORA_UP_SUFFIXES: Tuple[str, ...] = (
    ".lora_up.weight",
    ".lora_B.default.weight",
    ".lora_B.weight",
    ".lora.up.weight",
    ".lora_linear_layer.up.weight",
)

_STANDALONE_DIT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "video_patch_proj": ("proj_in",),
    "audio_patch_proj": ("audio_proj_in",),
    "condition_proj": ("context_embedder",),
    "time_embedder.proj_in": ("time_embedder.linear_1",),
    "time_embedder.proj_out": ("time_embedder.linear_2",),
    "final_layer.adaln_proj.linear": ("norm_out.linear",),
    "final_layer.norm": ("norm_out.norm", "norm_out"),
    "final_layer.video_out": ("proj_out",),
    "final_layer.audio_out": ("audio_proj_out",),
}

_LEAF_DIT_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (".attn.q_proj", (".attn.to_q", ".self_attn.to_q", ".attn.wq")),
    (".attn.k_proj", (".attn.to_k", ".self_attn.to_k", ".attn.wk")),
    (".attn.v_proj", (".attn.to_v", ".self_attn.to_v", ".attn.wv")),
    (".attn.to_q", (".attn.q_proj", ".self_attn.q_proj", ".attn.wq", ".proj.q")),
    (".attn.to_k", (".attn.k_proj", ".self_attn.k_proj", ".attn.wk", ".proj.k")),
    (".attn.to_v", (".attn.v_proj", ".self_attn.v_proj", ".attn.wv", ".proj.v")),
    (".attn.wq", (".attn.to_q", ".attn.q_proj")),
    (".attn.wk", (".attn.to_k", ".attn.k_proj")),
    (".attn.wv", (".attn.to_v", ".attn.v_proj")),
    (".attn.wo", (".attn.to_out.0", ".attn.to_out", ".attn.out_proj")),
    (".proj.o", (".attn.to_out.0", ".attn.to_out")),
    (".attention.out", (".attention.to_out.0", ".attention.to_out")),
    (".attention.to_out.0", (".attention.out", ".attention.to_out")),
    (".attn.out_proj", (".attn.to_out.0", ".attn.to_out", ".attn.wo")),
    (".self_attn.o_proj", (".attn.to_out.0", ".attn.to_out", ".self_attn.to_out.0")),
    (".attn.proj", (".attn.to_out.0", ".attn.to_out", ".img_attn.proj")),
    (".img_attn.proj", (".attn.to_out.0", ".attn.to_out", ".attn.proj")),
    (".txt_attn.proj", (".attn.to_add_out",)),
    (".linear2", (".proj_out",)),
    (".proj_out", (".linear2",)),
    (".mlp.fc1", (".ff.net.0.proj", ".mlp.gate_up_proj")),
    (".mlp.fc2", (".ff.net.2", ".mlp.down_proj", ".ffn.w2", ".mlp.down")),
    (".mlp.down", (".ff.net.2", ".mlp.down_proj", ".mlp.fc2")),
    (".img_mlp.net.2", (".mlp.out", ".img_mlp.out", ".ff.net.2")),
    (".mlp.out", (".img_mlp.net.2", ".img_mlp.out")),
    (".attn.to_out.0", (".attn.out_proj", ".attn.proj", ".img_attn.proj", ".self_attn.o_proj", ".attn.wo", ".proj.o")),
    (".attn.to_add_out", (".txt_attn.proj",)),
    (".ff.net.0.proj", (".mlp.fc1", ".mlp.gate_up_proj")),
    (".ff.net.2", (".mlp.fc2", ".mlp.down_proj", ".ffn.w2", ".mlp.down", ".proj.w2")),
)


def _strip_lora_prefix(key: str) -> str:
    out = key
    changed = True
    while changed:
        changed = False
        for p in _LORA_STRIP_PREFIXES:
            if out.startswith(p):
                out = out[len(p) :]
                changed = True
    return out


def _squeeze_conv1x1_lora(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4 and int(t.shape[2]) == 1 and int(t.shape[3]) == 1:
        return t.squeeze(-1).squeeze(-1)
    return t


def _prepare_lora_tensor(t: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if t.device == device and t.dtype == dtype and t.is_contiguous():
        return t
    if t.requires_grad:
        return t.to(device=device, dtype=dtype).contiguous()
    return t.detach().to(device=device, dtype=dtype).contiguous()


def _apply_user_key_map(base_key: str, key_map: Optional[Mapping[str, str]]) -> List[str]:
    if not key_map:
        return [base_key]
    cands: List[str] = []
    if base_key in key_map:
        cands.append(key_map[base_key])
    for src_p, dst_p in sorted(key_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        if base_key.startswith(src_p):
            mapped = dst_p + base_key[len(src_p) :]
            if mapped not in cands:
                cands.append(mapped)
    if base_key not in cands:
        cands.append(base_key)
    return cands


def _expand_block_root_variants(key: str) -> List[str]:
    variants: List[str] = [key]
    block_swaps = (
        ("txt_in.individual_token_refiner.blocks.", "context_embedder.token_refiner.refiner_blocks."),
        ("context_embedder.token_refiner.refiner_blocks.", "txt_in.individual_token_refiner.blocks."),
        ("token_refiner.blocks.", "token_refiner.refiner_blocks."),
        ("token_refiner.refiner_blocks.", "token_refiner.blocks."),
        ("blocks.", "transformer_blocks."),
        ("transformer_blocks.", "blocks."),
        ("blocks.", "mmdit.blocks."),
        ("mmdit.blocks.", "blocks."),
        ("double_blocks.", "transformer_blocks."),
        ("transformer_blocks.", "double_blocks."),
        ("single_blocks.", "single_transformer_blocks."),
        ("single_transformer_blocks.", "single_blocks."),
        ("layers.", "model.layers."),
        ("model.layers.", "layers."),
    )
    for src_r, dst_r in block_swaps:
        if key.startswith(src_r):
            cand = dst_r + key[len(src_r) :]
            if cand not in variants:
                variants.append(cand)
    return variants


def _candidate_module_keys(base_key: str, key_map: Optional[Mapping[str, str]]) -> List[str]:
    seeds = _apply_user_key_map(base_key, key_map)
    out: List[str] = []
    for s in seeds:
        if s not in out:
            out.append(s)
        if s in _STANDALONE_DIT_ALIASES:
            for al in _STANDALONE_DIT_ALIASES[s]:
                if al not in out:
                    out.append(al)
        for blk_v in _expand_block_root_variants(s):
            if blk_v not in out:
                out.append(blk_v)
            for leaf_src, leaf_dsts in _LEAF_DIT_ALIASES:
                if blk_v.endswith(leaf_src):
                    stem = blk_v[: -len(leaf_src)]
                    for ld in leaf_dsts:
                        cand = stem + ld
                        if cand not in out:
                            out.append(cand)
    return out


def _is_ray_quant_linear(mod: torch.nn.Module) -> bool:
    return isinstance(mod, RayGGUFLinear) or (
        hasattr(mod, "attach_lora") and hasattr(mod, "clear_loras") and hasattr(mod, "_lora_adapters")
    )


def _get_linear_dims(mod: torch.nn.Module) -> Optional[Tuple[int, int]]:
    if _is_ray_quant_linear(mod):
        return (int(mod.in_features), int(mod.out_features))
    if isinstance(mod, torch.nn.Linear):
        return (int(mod.in_features), int(mod.out_features))
    in_f = getattr(mod, "in_features", None)
    out_f = getattr(mod, "out_features", None)
    if isinstance(in_f, int) and isinstance(out_f, int):
        return (in_f, out_f)
    return None


def _attach_single_linear_lora(
    mod: torch.nn.Module,
    mod_name: str,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    *,
    base_scale: float,
    strength: float,
    adapter_name: str,
    out_slice: Optional[Tuple[int, int]],
    append: bool,
    device: torch.device,
    dtype: torch.dtype,
    active: GGUFActiveLoRA,
) -> None:
    eff_scale = float(strength) * float(base_scale)
    if _is_ray_quant_linear(mod):
        mod.attach_lora(  # type: ignore[operator]
            lora_a,
            lora_b,
            scale=eff_scale,
            base_scale=base_scale,
            name=adapter_name,
            out_slice=out_slice,
            append=append,
            dtype=dtype,
        )
        if mod not in active._ray_linears:
            active._ray_linears.append(mod)  # type: ignore[arg-type]
        active.attached_modules.append(mod_name)
        return

    # Non-destructively hook standard `nn.Linear` / custom linear modules (`0` base weight mutation!)
    a_gpu = _prepare_lora_tensor(lora_a, device, dtype)
    b_gpu = _prepare_lora_tensor(lora_b, device, dtype)
    active._hook_tensors.extend([a_gpu, b_gpu])

    def _linear_lora_hook(_m: torch.nn.Module, inputs: Tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        sc = float(active.strength) * float(base_scale)
        if sc == 0.0 and not (a_gpu.requires_grad or b_gpu.requires_grad):
            return output
        if not inputs:
            return output
        x_in = inputs[0]
        if not isinstance(x_in, torch.Tensor) or output.numel() == 0:
            return output
        out_dt = output.dtype
        work_dt = out_dt if out_dt in (torch.bfloat16, torch.float16, torch.float32) else dtype
        x_2d = x_in.reshape(-1, int(a_gpu.shape[1]))
        x_w = x_2d if x_2d.dtype == work_dt else x_2d.to(dtype=work_dt)
        a_w = a_gpu if a_gpu.dtype == work_dt else a_gpu.to(dtype=work_dt)
        b_w = b_gpu if b_gpu.dtype == work_dt else b_gpu.to(dtype=work_dt)
        h = torch.mm(x_w, a_w.t())
        y_2d = output.reshape(-1, int(output.shape[-1]))
        y_w = y_2d if y_2d.dtype == work_dt else y_2d.to(dtype=work_dt)
        if out_slice is None:
            y_out = torch.addmm(y_w, h, b_w.t(), beta=1.0, alpha=sc)
        else:
            s0, s1 = out_slice
            y_out = y_w.clone()
            y_out[:, s0:s1] = y_out[:, s0:s1] + torch.mm(h, b_w.t()) * sc
        y_res = y_out.reshape_as(output)
        return y_res if y_res.dtype == out_dt else y_res.to(dtype=out_dt)

    handle = mod.register_forward_hook(_linear_lora_hook)
    active._hook_handles.append(handle)
    active.attached_modules.append(mod_name)


def _find_companion_adaln_t_table(lora_path: Optional[str]) -> Optional[str]:
    if not lora_path:
        return None
    cand = os.path.join(os.path.dirname(os.path.abspath(lora_path)), "adaln_t_table.safetensors")
    return cand if os.path.isfile(cand) else None


def set_gguf_lora_timestep(
    model: torch.nn.Module,
    timesteps: Optional[Union[float, int, torch.Tensor]],
    *,
    adapter_name: Optional[str] = None,
) -> None:
    """Sets the active continuous diffusion timestep `t in [0, 1]` for `adaln_t_table` curve LoRAs."""
    reg: Optional[OrderedDict[str, GGUFActiveLoRA]] = getattr(model, "_gguf_active_loras", None)
    if not reg:
        return
    for name, act in reg.items():
        if adapter_name is None or name == adapter_name:
            if timesteps is None:
                act.current_timesteps = None
            elif isinstance(timesteps, torch.Tensor):
                act.current_timesteps = timesteps.detach()
            else:
                dev = act.adaln_t_table.device if act.adaln_t_table is not None else torch.device("cpu")
                act.current_timesteps = torch.tensor([float(timesteps)], dtype=torch.float32, device=dev)


def set_gguf_lora_strength(
    model: torch.nn.Module,
    strength: float,
    *,
    adapter_name: Optional[str] = None,
) -> None:
    """Rescales an attached GGUF LoRA (`RayGGUFLinear` side-branches, hooks, `adaLN` curves, & param tables) in-place."""
    reg: Optional[OrderedDict[str, GGUFActiveLoRA]] = getattr(model, "_gguf_active_loras", None)
    if not reg:
        return
    eff_s = float(strength)
    for name, act in reg.items():
        if adapter_name is not None and name != adapter_name:
            continue
        act.strength = eff_s
        for lin in act._ray_linears:
            lin.set_lora_strength(eff_s, name=name)
        for pb in act._param_backups:
            dev = pb.target_obj.device
            dt = pb.target_obj.dtype
            orig_dev = pb.orig_cpu.to(device=dev, dtype=torch.float32)
            with torch.no_grad():
                pb.target_obj.data.copy_((orig_dev + eff_s * pb.delta_gpu).to(dtype=dt))


def detach_gguf_lora(
    model: Optional[torch.nn.Module],
    *,
    adapter_name: Optional[str] = None,
) -> int:
    """Detaches GGUF LoRA side-branches, hooks, and `adaLN` tables with **`0.000 MiB` (`0 B`) VRAM residue**."""
    if model is None:
        return 0
    reg: Optional[OrderedDict[str, GGUFActiveLoRA]] = getattr(model, "_gguf_active_loras", None)
    detached_count = 0
    if reg:
        target_names = list(reg.keys()) if adapter_name is None else ([adapter_name] if adapter_name in reg else [])
        for name in target_names:
            act = reg.pop(name)
            detached_count += 1
            for h in act._hook_handles:
                h.remove()
            act._hook_handles.clear()
            act._hook_tensors.clear()
            for lin in act._ray_linears:
                lin.clear_loras(name=name)
            act._ray_linears.clear()
            for pb in reversed(act._param_backups):
                with torch.no_grad():
                    pb.target_obj.data.copy_(pb.orig_cpu.to(device=pb.target_obj.device, dtype=pb.target_obj.dtype))
            act._param_backups.clear()
            act.adaln_curve_adapters.clear()
            act.adaln_t_table = None
            act.current_timesteps = None

    if adapter_name is None:
        for mod in model.modules():
            if _is_ray_quant_linear(mod) and mod._lora_adapters:  # type: ignore[attr-defined]
                mod.clear_loras()  # type: ignore[operator]
        for attr_n in (
            "_gguf_active_loras",
            "_gguf_active_lora",
            "_convrot_active_loras",
            "_convrot_active_lora",
            "_fp8_active_loras",
            "_fp8_active_lora",
        ):
            if hasattr(model, attr_n):
                delattr(model, attr_n)
    else:
        if reg:
            last_act = next(reversed(reg.values()))
            model._gguf_active_lora = last_act  # type: ignore[attr-defined]
            if hasattr(model, "_convrot_active_loras"):
                model._convrot_active_lora = last_act  # type: ignore[attr-defined]
            if hasattr(model, "_fp8_active_loras"):
                model._fp8_active_lora = last_act  # type: ignore[attr-defined]
        else:
            for attr_n in (
                "_gguf_active_loras",
                "_gguf_active_lora",
                "_convrot_active_loras",
                "_convrot_active_lora",
                "_fp8_active_loras",
                "_fp8_active_lora",
            ):
                if hasattr(model, attr_n):
                    delattr(model, attr_n)
    return detached_count


def attach_gguf_lora(
    model: torch.nn.Module,
    lora_source: Union[str, os.PathLike, Mapping[str, torch.Tensor]],
    *,
    strength: float = 1.0,
    adapter_name: str = "default",
    key_map: Optional[Mapping[str, str]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    adaln_t_table: Optional[Union[str, os.PathLike, torch.Tensor]] = None,
    swap_swiglu_halves: Optional[bool] = None,
    append: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> GGUFActiveLoRA:
    """Attaches a zero-merge LoRA (`.safetensors`, `.gguf`, or `state_dict`) onto a GGUF DiT / Transformer.

    Supports:
      - Standard Kohya (`.lora_down`/`.lora_up`/`.alpha`) & Diffusers/PEFT (`.lora_A`/`.lora_B`) LoRAs
      - Stacked multi-LoRA composition (`append=True` with distinct `adapter_name`)
      - Bidirectional fused/split projections:
        * Fused `qkv` / `qkv_proj` / `to_qkv` LoRA -> split `(to_q, to_k, to_v)` (MHA & GQA, sharing `lora_a`!)
        * Split `(to_q, to_k, to_v)` LoRA -> fused `qkv` / `to_qkv` (`out_slice`)
        * Fused `mlp.fc1` / `gate_up` <-> split `(w1, w3)` / `(gate_proj, up_proj)` + SwiGLU half-swap
      - `adaLN` table LoRAs:
        * Parameter/buffer table diffs (`scale_shift_table`, `norm.diff`, full-rank linear `.diff`/`.diff_b`)
        * Continuous timestep-curve `adaln_t_table [1025, 8]` + `.adaln_proj.linear.diff` / `.diff_b` (`pi-H3`)
    """
    eff_strength = float(strength)
    src_path: Optional[str] = None
    if isinstance(lora_source, (str, os.PathLike)):
        src_path = os.path.abspath(os.fspath(lora_source))

    existing_reg: Optional[OrderedDict[str, GGUFActiveLoRA]] = getattr(model, "_gguf_active_loras", None)
    if (
        not append
        and src_path is not None
        and existing_reg is not None
        and len(existing_reg) == 1
        and adapter_name in existing_reg
        and existing_reg[adapter_name].path == src_path
    ):
        set_gguf_lora_strength(model, eff_strength, adapter_name=adapter_name)
        return existing_reg[adapter_name]

    if append:
        detach_gguf_lora(model, adapter_name=adapter_name)
    else:
        detach_gguf_lora(model)

    if device is not None:
        dev = torch.device(device)
    else:
        dev = torch.device("cpu")
        for mod in model.modules():
            if _is_ray_quant_linear(mod):
                dev = mod.device  # type: ignore[assignment]
                break
        else:
            for p in model.parameters():
                dev = p.device
                break

    meta_dict: Dict[str, str] = {str(k): str(v) for k, v in metadata.items()} if metadata else {}
    raw_sd: Dict[str, torch.Tensor]
    if src_path is not None:
        if src_path.lower().endswith(".gguf"):
            raw_sd = {}
            with open_gguf(src_path) as rdr:
                for k_m, f_m in rdr.fields.items():
                    meta_dict[k_m] = str(f_m.value)
                for ti in rdr.tensors:
                    loaded = rdr.load_gguf_parameter(ti, device="cpu", compute_dtype=torch.float32)
                    raw_sd[ti.orig_name] = (
                        loaded.unpack(torch.float32) if isinstance(loaded, GGUFCompressedTensor) else loaded
                    )
        else:
            loaded_sd, file_meta = load_safetensors_state_dict(src_path, device="cpu")
            for k_m, v_m in file_meta.items():
                meta_dict.setdefault(k_m, v_m)
            raw_sd = loaded_sd
    else:
        raw_sd = dict(lora_source)  # type: ignore[arg-type]

    manual_sigmas: Optional[List[float]] = None
    sig_str = meta_dict.get("sigmas", "").strip()
    if sig_str:
        try:
            vals = [float(x.strip()) for x in sig_str.split(",") if x.strip()]
            if len(vals) >= 2:
                manual_sigmas = vals
        except ValueError:
            manual_sigmas = None

    net_alpha: Optional[float] = None
    if "alpha" in meta_dict:
        try:
            net_alpha = float(meta_dict["alpha"])
        except ValueError:
            net_alpha = None

    active = GGUFActiveLoRA(
        name=str(adapter_name),
        path=src_path,
        strength=eff_strength,
        metadata=meta_dict,
        manual_sigmas=manual_sigmas,
    )

    # Partition normalized LoRA keys into `(down, up, alpha)` pairs and `.diff` / `.diff_b` entries
    downs: Dict[str, torch.Tensor] = {}
    ups: Dict[str, torch.Tensor] = {}
    alphas: Dict[str, float] = {}
    diffs: Dict[str, torch.Tensor] = {}
    diff_bs: Dict[str, torch.Tensor] = {}
    embedded_t_table: Optional[torch.Tensor] = None

    for raw_k, val in raw_sd.items():
        clean_k = _strip_lora_prefix(raw_k)
        if clean_k == "adaln_t_table" or raw_k == "adaln_t_table":
            embedded_t_table = val
            continue
        matched = False
        for ds in _LORA_DOWN_SUFFIXES:
            if clean_k.endswith(ds):
                downs[clean_k[: -len(ds)]] = _squeeze_conv1x1_lora(val)
                matched = True
                break
        if matched:
            continue
        for us in _LORA_UP_SUFFIXES:
            if clean_k.endswith(us):
                ups[clean_k[: -len(us)]] = _squeeze_conv1x1_lora(val)
                matched = True
                break
        if matched:
            continue
        if clean_k.endswith(".alpha"):
            alphas[clean_k[: -len(".alpha")]] = float(val.detach().float().item())
        elif clean_k.endswith(".diff"):
            diffs[clean_k[: -len(".diff")]] = val
        elif clean_k.endswith(".diff_b"):
            diff_bs[clean_k[: -len(".diff_b")]] = val
        else:
            active.unmatched_keys.append(raw_k)

    # Resolve optional `adaln_t_table` (`[1025, 8]`) if passed or present on disk
    resolved_t_table: Optional[torch.Tensor] = None
    if isinstance(adaln_t_table, torch.Tensor):
        resolved_t_table = adaln_t_table.detach().to(device=dev, dtype=torch.float32).contiguous()
    elif isinstance(adaln_t_table, (str, os.PathLike)):
        st_d, _ = load_safetensors_state_dict(adaln_t_table, device=dev)
        tbl_cand = st_d["adaln_t_table"] if "adaln_t_table" in st_d else next(iter(st_d.values()), None)
        if tbl_cand is not None:
            resolved_t_table = tbl_cand.to(device=dev, dtype=torch.float32).contiguous()
    elif embedded_t_table is not None:
        resolved_t_table = embedded_t_table.detach().to(device=dev, dtype=torch.float32).contiguous()

    mod_dict: Dict[str, torch.nn.Module] = dict(model.named_modules())
    param_dict: Dict[str, torch.Tensor] = dict(model.named_parameters())
    for b_k, b_v in model.named_buffers():
        param_dict.setdefault(b_k, b_v)

    # 1. Attach all low-rank `(down, up)` pairs
    for base_k in sorted(downs.keys()):
        if base_k not in ups:
            active.unmatched_keys.append(base_k)
            continue
        down_t = downs[base_k]
        up_t = ups[base_k]
        rank = int(down_t.shape[0])
        if base_k in alphas:
            b_scale = float(alphas[base_k]) / max(1, rank)
        elif net_alpha is not None:
            b_scale = float(net_alpha) / max(1, rank)
        else:
            b_scale = 1.0

        cands = _candidate_module_keys(base_k, key_map)
        attached_here = False

        # Case 1A: Direct or aliased linear module match
        for cand in cands:
            if cand in mod_dict:
                target_mod = mod_dict[cand]
                dims = _get_linear_dims(target_mod)
                if dims is not None and dims[0] == int(down_t.shape[1]) and dims[1] == int(up_t.shape[0]):
                    up_use = up_t
                    do_swap = (
                        swap_swiglu_halves
                        if swap_swiglu_halves is not None
                        else (
                            (base_k.endswith(".mlp.fc1") and cand.endswith(".ff.net.0.proj"))
                            or (base_k.endswith(".ff.net.0.proj") and cand.endswith(".mlp.fc1"))
                        )
                    )
                    if do_swap and int(up_use.shape[0]) % 2 == 0:
                        u_g, u_v = up_use.chunk(2, dim=0)
                        up_use = torch.cat([u_v, u_g], dim=0)
                    _attach_single_linear_lora(
                        target_mod,
                        cand,
                        down_t,
                        up_use,
                        base_scale=b_scale,
                        strength=eff_strength,
                        adapter_name=adapter_name,
                        out_slice=None,
                        append=append,
                        device=dev,
                        dtype=dtype,
                        active=active,
                    )
                    attached_here = True
                    break

        if attached_here:
            continue

        # Case 1B: Fused LoRA (`qkv` / `wqkv` / `linear1` / `fc1` / `gate_up`) -> Split Target Projections
        for cand in cands:
            if "." not in cand:
                parent_name, leaf_name = "", cand
            else:
                parent_name, leaf_name = cand.rsplit(".", 1)

            if leaf_name in (
                "qkv",
                "qkv_proj",
                "to_qkv",
                "wqkv",
                "self_attn_qkv",
                "img_attn_qkv",
                "txt_attn_qkv",
                "add_qkv_proj",
                "to_added_qkv",
            ):
                attn_candidates = [parent_name]
                if parent_name.endswith(".img_attn"):
                    attn_candidates.append(parent_name[: -len(".img_attn")] + ".attn")
                elif parent_name.endswith(".txt_attn"):
                    attn_candidates.append(parent_name[: -len(".txt_attn")] + ".attn")
                elif parent_name.endswith(".self_attn"):
                    attn_candidates.append(parent_name[: -len(".self_attn")] + ".attn")
                elif not parent_name.endswith((".attn", ".attention", ".proj")):
                    pfx_cand = f"{parent_name}." if parent_name else ""
                    attn_candidates.extend([f"{pfx_cand}attn", f"{pfx_cand}attention", f"{pfx_cand}proj"])
                is_txt_qkv = parent_name.endswith(".txt_attn") or leaf_name in (
                    "txt_attn_qkv",
                    "add_qkv_proj",
                    "to_added_qkv",
                )
                for attn_p in attn_candidates:
                    attn_mod = mod_dict.get(attn_p)
                    if attn_mod is None:
                        continue
                    if isinstance(attn_mod, torch.nn.ModuleDict) and all(k in attn_mod for k in ("q", "k", "v")):
                        qm_d, km_d, vm_d = attn_mod["q"], attn_mod["k"], attn_mod["v"]
                        qd, kd, vd = _get_linear_dims(qm_d), _get_linear_dims(km_d), _get_linear_dims(vm_d)
                        if (
                            qd is not None
                            and kd is not None
                            and vd is not None
                            and qd[1] + kd[1] + vd[1] == int(up_t.shape[0])
                            and qd[0] == int(down_t.shape[1])
                        ):
                            a_shared = _prepare_lora_tensor(down_t, dev, dtype)
                            uq, uk, uv = up_t.split([qd[1], kd[1], vd[1]], dim=0)
                            pfx = f"{attn_p}." if attn_p else ""
                            for sub_m, sub_n, sub_u in ((qm_d, "q", uq), (km_d, "k", uk), (vm_d, "v", uv)):
                                _attach_single_linear_lora(
                                    sub_m,
                                    f"{pfx}{sub_n}",
                                    a_shared,
                                    sub_u,
                                    base_scale=b_scale,
                                    strength=eff_strength,
                                    adapter_name=adapter_name,
                                    out_slice=None,
                                    append=append,
                                    device=dev,
                                    dtype=dtype,
                                    active=active,
                                )
                            attached_here = True
                            break
                    triplet_names = (
                        (("add_q_proj", "add_k_proj", "add_v_proj"), ("to_q", "to_k", "to_v"), ("q_proj", "k_proj", "v_proj"))
                        if is_txt_qkv
                        else (
                            ("to_q", "to_k", "to_v"),
                            ("q_proj", "k_proj", "v_proj"),
                            ("wq", "wk", "wv"),
                            ("q", "k", "v"),
                        )
                    )
                    for qn, kn, vn in triplet_names:
                        qm = getattr(attn_mod, qn, None)
                        km = getattr(attn_mod, kn, None)
                        vm = getattr(attn_mod, vn, None)
                        if qm is None or km is None or vm is None:
                            continue
                        qd, kd, vd = _get_linear_dims(qm), _get_linear_dims(km), _get_linear_dims(vm)
                        if (
                            qd is not None
                            and kd is not None
                            and vd is not None
                            and qd[1] + kd[1] + vd[1] == int(up_t.shape[0])
                            and qd[0] == int(down_t.shape[1])
                        ):
                            a_shared = _prepare_lora_tensor(down_t, dev, dtype)
                            uq, uk, uv = up_t.split([qd[1], kd[1], vd[1]], dim=0)
                            pfx = f"{attn_p}." if attn_p else ""
                            for sub_m, sub_n, sub_u in ((qm, qn, uq), (km, kn, uk), (vm, vn, uv)):
                                _attach_single_linear_lora(
                                    sub_m,
                                    f"{pfx}{sub_n}",
                                    a_shared,
                                    sub_u,
                                    base_scale=b_scale,
                                    strength=eff_strength,
                                    adapter_name=adapter_name,
                                    out_slice=None,
                                    append=append,
                                    device=dev,
                                    dtype=dtype,
                                    active=active,
                                )
                            attached_here = True
                            break
                    if attached_here:
                        break

            elif leaf_name in ("linear1", "to_qkv_mlp_proj"):
                blk_mod = mod_dict.get(parent_name)
                if blk_mod is not None:
                    blk_attn = getattr(blk_mod, "attn", blk_mod)
                    pm = getattr(blk_mod, "proj_mlp", None)
                    pd = _get_linear_dims(pm) if pm is not None else None
                    if pm is not None and pd is not None:
                        for qn, kn, vn in (("to_q", "to_k", "to_v"), ("q_proj", "k_proj", "v_proj"), ("wq", "wk", "wv")):
                            qm = getattr(blk_attn, qn, None)
                            km = getattr(blk_attn, kn, None)
                            vm = getattr(blk_attn, vn, None)
                            if qm is None or km is None or vm is None:
                                continue
                            qd, kd, vd = _get_linear_dims(qm), _get_linear_dims(km), _get_linear_dims(vm)
                            if (
                                qd is not None
                                and kd is not None
                                and vd is not None
                                and qd[1] + kd[1] + vd[1] + pd[1] == int(up_t.shape[0])
                                and qd[0] == int(down_t.shape[1])
                            ):
                                a_shared = _prepare_lora_tensor(down_t, dev, dtype)
                                uq, uk, uv, up_mlp = up_t.split([qd[1], kd[1], vd[1], pd[1]], dim=0)
                                b_pfx = f"{parent_name}." if parent_name else ""
                                a_pfx = f"{b_pfx}attn." if blk_attn is not blk_mod else b_pfx
                                for sub_m, sub_n, sub_u in (
                                    (qm, f"{a_pfx}{qn}", uq),
                                    (km, f"{a_pfx}{kn}", uk),
                                    (vm, f"{a_pfx}{vn}", uv),
                                    (pm, f"{b_pfx}proj_mlp", up_mlp),
                                ):
                                    _attach_single_linear_lora(
                                        sub_m,
                                        sub_n,
                                        a_shared,
                                        sub_u,
                                        base_scale=b_scale,
                                        strength=eff_strength,
                                        adapter_name=adapter_name,
                                        out_slice=None,
                                        append=append,
                                        device=dev,
                                        dtype=dtype,
                                        active=active,
                                    )
                                attached_here = True
                                break

            elif leaf_name in ("fc1", "gate_up", "gate_up_proj", "w13"):
                ffn_candidates = [parent_name]
                if parent_name.endswith(".mlp"):
                    stem = parent_name[: -len(".mlp")]
                    ffn_candidates.extend([f"{stem}.ffn", f"{stem}.feed_forward", f"{stem}.ff", f"{stem}.img_mlp", f"{stem}.proj"])
                elif parent_name.endswith(".img_mlp"):
                    stem = parent_name[: -len(".img_mlp")]
                    ffn_candidates.extend([f"{stem}.mlp", f"{stem}.ff"])
                for ffn_p in ffn_candidates:
                    ffn_mod = mod_dict.get(ffn_p)
                    if ffn_mod is None:
                        continue
                    if isinstance(ffn_mod, torch.nn.ModuleDict) and "w1" in ffn_mod and "w3" in ffn_mod:
                        m0_d, m1_d = ffn_mod["w1"], ffn_mod["w3"]
                        d0, d1 = _get_linear_dims(m0_d), _get_linear_dims(m1_d)
                        if (
                            d0 is not None
                            and d1 is not None
                            and d0[1] + d1[1] == int(up_t.shape[0])
                            and d0[0] == int(down_t.shape[1])
                        ):
                            a_shared = _prepare_lora_tensor(down_t, dev, dtype)
                            u0, u1 = up_t.split([d0[1], d1[1]], dim=0)
                            if swap_swiglu_halves and d0[1] == d1[1]:
                                u0, u1 = u1, u0
                            pfx = f"{ffn_p}." if ffn_p else ""
                            for sub_m, sub_n, sub_u in ((m0_d, "w1", u0), (m1_d, "w3", u1)):
                                _attach_single_linear_lora(
                                    sub_m,
                                    f"{pfx}{sub_n}",
                                    a_shared,
                                    sub_u,
                                    base_scale=b_scale,
                                    strength=eff_strength,
                                    adapter_name=adapter_name,
                                    out_slice=None,
                                    append=append,
                                    device=dev,
                                    dtype=dtype,
                                    active=active,
                                )
                            attached_here = True
                            break
                    for n0, n1 in (("w1", "w3"), ("gate_proj", "up_proj"), ("gate", "up"), ("gate_layer", "proj")):
                        m0 = getattr(ffn_mod, n0, None)
                        m1 = getattr(ffn_mod, n1, None)
                        if m0 is None or m1 is None:
                            continue
                        d0, d1 = _get_linear_dims(m0), _get_linear_dims(m1)
                        if (
                            d0 is not None
                            and d1 is not None
                            and d0[1] + d1[1] == int(up_t.shape[0])
                            and d0[0] == int(down_t.shape[1])
                        ):
                            a_shared = _prepare_lora_tensor(down_t, dev, dtype)
                            u0, u1 = up_t.split([d0[1], d1[1]], dim=0)
                            if swap_swiglu_halves and d0[1] == d1[1]:
                                u0, u1 = u1, u0
                            pfx = f"{ffn_p}." if ffn_p else ""
                            for sub_m, sub_n, sub_u in ((m0, n0, u0), (m1, n1, u1)):
                                _attach_single_linear_lora(
                                    sub_m,
                                    f"{pfx}{sub_n}",
                                    a_shared,
                                    sub_u,
                                    base_scale=b_scale,
                                    strength=eff_strength,
                                    adapter_name=adapter_name,
                                    out_slice=None,
                                    append=append,
                                    device=dev,
                                    dtype=dtype,
                                    active=active,
                                )
                            attached_here = True
                            break
                    if attached_here:
                        break
            if attached_here:
                break

        if attached_here:
            continue

        # Case 1C: Split LoRA (`to_q`/`to_k`/`to_v`, `proj_mlp`, or `w1`/`w3`) -> Fused Target Module (`out_slice`)
        for cand in cands:
            if "." not in cand:
                parent_name, leaf_name = "", cand
            else:
                parent_name, leaf_name = cand.rsplit(".", 1)
            parent_mod = mod_dict.get(parent_name)
            if leaf_name in (
                "to_q",
                "to_k",
                "to_v",
                "q_proj",
                "k_proj",
                "v_proj",
                "wq",
                "wk",
                "wv",
                "q",
                "k",
                "v",
                "add_q_proj",
                "add_k_proj",
                "add_v_proj",
            ):
                parent_search = [(parent_name, parent_mod)]
                if parent_name.endswith(".attn"):
                    blk_stem = parent_name[: -len(".attn")]
                    for alt_sub in (
                        f"{blk_stem}.img_attn" if not leaf_name.startswith("add_") else f"{blk_stem}.txt_attn",
                        blk_stem,
                    ):
                        if alt_sub in mod_dict:
                            parent_search.append((alt_sub, mod_dict[alt_sub]))
                elif parent_name.endswith(".proj"):
                    blk_stem = parent_name[: -len(".proj")]
                    if blk_stem in mod_dict:
                        parent_search.append((blk_stem, mod_dict[blk_stem]))

                idx_part = (
                    0
                    if leaf_name in ("to_q", "q_proj", "wq", "q", "add_q_proj")
                    else (1 if leaf_name in ("to_k", "k_proj", "wk", "k", "add_k_proj") else 2)
                )
                for p_nm, p_md in parent_search:
                    if p_md is None:
                        continue
                    for fused_attr in (
                        "qkv",
                        "to_qkv",
                        "qkv_proj",
                        "wqkv",
                        "add_qkv_proj",
                        "to_added_qkv",
                        "self_attn_qkv",
                        "linear1",
                        "to_qkv_mlp_proj",
                    ):
                        f_mod = getattr(p_md, fused_attr, None)
                        f_dims = _get_linear_dims(f_mod) if f_mod is not None else None
                        if f_dims is None or f_dims[0] != int(down_t.shape[1]):
                            continue
                        part_out = int(up_t.shape[0])
                        if fused_attr in ("linear1", "to_qkv_mlp_proj"):
                            if 3 * part_out >= f_dims[1]:
                                continue
                            s0, s1 = idx_part * part_out, (idx_part + 1) * part_out
                        elif f_dims[1] == 3 * part_out:
                            s0, s1 = idx_part * part_out, (idx_part + 1) * part_out
                        else:
                            stem_b = base_k[: -len(leaf_name)]
                            if leaf_name.startswith("to_"):
                                q_sfx, k_sfx = "to_q", "to_k"
                            elif leaf_name.endswith("_proj") and leaf_name.startswith("add_"):
                                q_sfx, k_sfx = "add_q_proj", "add_k_proj"
                            elif leaf_name.endswith("_proj"):
                                q_sfx, k_sfx = "q_proj", "k_proj"
                            elif leaf_name.startswith("w"):
                                q_sfx, k_sfx = "wq", "wk"
                            else:
                                q_sfx, k_sfx = "q", "k"
                            q_up = ups.get(stem_b + q_sfx)
                            k_up = ups.get(stem_b + k_sfx)
                            q_len = int(q_up.shape[0]) if q_up is not None else part_out
                            k_len = int(k_up.shape[0]) if k_up is not None else part_out
                            if idx_part == 0:
                                s0, s1 = 0, part_out
                            elif idx_part == 1:
                                s0, s1 = q_len, q_len + part_out
                            else:
                                s0, s1 = q_len + k_len, q_len + k_len + part_out
                        if s1 <= f_dims[1]:
                            f_name = f"{p_nm}.{fused_attr}" if p_nm else fused_attr
                            _attach_single_linear_lora(
                                f_mod,  # type: ignore[arg-type]
                                f_name,
                                down_t,
                                up_t,
                                base_scale=b_scale,
                                strength=eff_strength,
                                adapter_name=f"{adapter_name}:{leaf_name}",
                                out_slice=(s0, s1),
                                append=True,
                                device=dev,
                                dtype=dtype,
                                active=active,
                            )
                            attached_here = True
                            break
                    if attached_here:
                        break
            elif parent_mod is not None and leaf_name == "proj_mlp":
                for fused_attr in ("linear1", "to_qkv_mlp_proj"):
                    f_mod = getattr(parent_mod, fused_attr, None)
                    f_dims = _get_linear_dims(f_mod) if f_mod is not None else None
                    part_out = int(up_t.shape[0])
                    if f_dims is not None and f_dims[0] == int(down_t.shape[1]) and f_dims[1] > part_out:
                        qkv_tot = f_dims[1] - part_out
                        if qkv_tot > 0 and (qkv_tot % 3) == 0:
                            s0, s1 = qkv_tot, f_dims[1]
                            f_name = f"{parent_name}.{fused_attr}" if parent_name else fused_attr
                            _attach_single_linear_lora(
                                f_mod,  # type: ignore[arg-type]
                                f_name,
                                down_t,
                                up_t,
                                base_scale=b_scale,
                                strength=eff_strength,
                                adapter_name=f"{adapter_name}:{leaf_name}",
                                out_slice=(s0, s1),
                                append=True,
                                device=dev,
                                dtype=dtype,
                                active=active,
                            )
                            attached_here = True
                            break
            elif parent_mod is not None and leaf_name in (
                "w1",
                "w3",
                "gate_proj",
                "up_proj",
                "gate",
                "up",
                "gate_layer",
                "proj",
            ):
                parent_ffn_search = [(parent_name, parent_mod)]
                if parent_name.endswith(".mlp"):
                    blk_stem = parent_name[: -len(".mlp")]
                    for alt_ffn in (f"{blk_stem}.img_mlp", f"{blk_stem}.ff"):
                        if alt_ffn in mod_dict:
                            parent_ffn_search.append((alt_ffn, mod_dict[alt_ffn]))
                for p_nm, p_md in parent_ffn_search:
                    for fused_attr in ("gate_up", "gate_up_proj", "fc1", "w13", "0"):
                        f_mod = (
                            p_md[0]
                            if (fused_attr == "0" and isinstance(p_md, (torch.nn.Sequential, torch.nn.ModuleList)) and len(p_md) > 0)
                            else getattr(p_md, fused_attr, None)
                        )
                        f_dims = _get_linear_dims(f_mod) if f_mod is not None else None
                        part_out = int(up_t.shape[0])
                        if f_dims is not None and f_dims[0] == int(down_t.shape[1]) and f_dims[1] == 2 * part_out:
                            idx_part = 0 if leaf_name in ("w1", "gate_proj", "gate", "gate_layer") else 1
                            if swap_swiglu_halves:
                                idx_part = 1 - idx_part
                            s0, s1 = idx_part * part_out, (idx_part + 1) * part_out
                            f_name = f"{p_nm}.{fused_attr}" if p_nm else fused_attr
                            _attach_single_linear_lora(
                                f_mod,  # type: ignore[arg-type]
                                f_name,
                                down_t,
                                up_t,
                                base_scale=b_scale,
                                strength=eff_strength,
                                adapter_name=f"{adapter_name}:{leaf_name}",
                                out_slice=(s0, s1),
                                append=True,
                                device=dev,
                                dtype=dtype,
                                active=active,
                            )
                            attached_here = True
                            break
                    if attached_here:
                        break
            if attached_here:
                break

        if attached_here:
            continue

        # Case 1D: Low-rank `(down, up)` targeting an `nn.Parameter` / buffer table (e.g. `scale_shift_table`)
        for cand in cands:
            for p_cand in (cand, f"{cand}.weight"):
                if p_cand in param_dict:
                    p_obj = param_dict[p_cand]
                    if p_obj.ndim == 2 and tuple(int(d) for d in p_obj.shape) == (int(up_t.shape[0]), int(down_t.shape[1])):
                        orig_cpu = p_obj.detach().to(device="cpu", copy=True)
                        delta_gpu = (
                            torch.mm(up_t.to(device=p_obj.device, dtype=torch.float32), down_t.to(device=p_obj.device, dtype=torch.float32))
                            * b_scale
                        ).contiguous()
                        with torch.no_grad():
                            orig_f32 = orig_cpu.to(device=p_obj.device, dtype=torch.float32)
                            p_obj.data.copy_((orig_f32 + eff_strength * delta_gpu).to(dtype=p_obj.dtype))
                        active._param_backups.append(
                            _GGUFParamBackup(target_obj=p_obj, orig_cpu=orig_cpu, delta_gpu=delta_gpu)
                        )
                        active.attached_modules.append(p_cand)
                        attached_here = True
                        break
            if attached_here:
                break

        if not attached_here:
            active.unmatched_keys.append(base_k)

    # 2. Attach `.diff` / `.diff_b` adapters (`adaLN` curve tables, `scale_shift_table`, & full-rank diffs)
    all_diff_keys = sorted(set(diffs.keys()) | set(diff_bs.keys()))
    if all_diff_keys and resolved_t_table is None:
        comp_path = _find_companion_adaln_t_table(src_path)
        if comp_path is not None:
            st_d, _ = load_safetensors_state_dict(comp_path, device=dev)
            tbl_cand = st_d["adaln_t_table"] if "adaln_t_table" in st_d else next(iter(st_d.values()), None)
            if tbl_cand is not None:
                resolved_t_table = tbl_cand.to(device=dev, dtype=torch.float32).contiguous()

    t_curve_dim = int(resolved_t_table.shape[1]) if (resolved_t_table is not None and resolved_t_table.ndim == 2) else -1

    for dk in all_diff_keys:
        d_w = diffs.get(dk)
        d_b = diff_bs.get(dk)
        cands = _candidate_module_keys(dk, key_map)
        resolved_key = cands[0]
        matched_mod: Optional[torch.nn.Module] = None
        for c in cands:
            if c in mod_dict:
                resolved_key = c
                matched_mod = mod_dict[c]
                break

        # Case 2A: Pruned-curve `adaln_t_table` adapter (`d_w.shape == [out_features, curve_dim]`)
        is_curve_diff = (
            d_w is not None
            and d_w.ndim == 2
            and (
                (t_curve_dim > 0 and int(d_w.shape[1]) == t_curve_dim)
                or (
                    matched_mod is not None
                    and _get_linear_dims(matched_mod) is not None
                    and int(d_w.shape[0]) == _get_linear_dims(matched_mod)[1]  # type: ignore[index]
                    and int(d_w.shape[1]) != _get_linear_dims(matched_mod)[0]  # type: ignore[index]
                    and int(d_w.shape[1]) <= 64
                )
            )
        )
        if is_curve_diff and d_w is not None:
            if resolved_t_table is None:
                raise FileNotFoundError(
                    f"Curve-diff LoRA tensor {dk!r} ({tuple(d_w.shape)}) requires `adaln_t_table` "
                    f"(pass `adaln_t_table=...` or place `adaln_t_table.safetensors` alongside the LoRA)."
                )
            active.adaln_t_table = resolved_t_table
            dw_gpu = d_w.detach().to(device=dev, dtype=torch.float32).contiguous()
            db_gpu = d_b.detach().to(device=dev, dtype=torch.float32).contiguous() if d_b is not None else None
            curve_ad = GGUFAdaLNCurveAdapter(target_key=resolved_key, diff=dw_gpu, diff_b=db_gpu)
            active.adaln_curve_adapters[resolved_key] = curve_ad
            if dk != resolved_key:
                active.adaln_curve_adapters[dk] = curve_ad

            if matched_mod is not None:
                def _adaln_curve_hook(
                    _m: torch.nn.Module,
                    _in: Tuple[Any, ...],
                    output: torch.Tensor,
                    _key: str = resolved_key,
                ) -> torch.Tensor:
                    t_cur = active.current_timesteps
                    if t_cur is None or active.strength == 0.0:
                        return output
                    delta = active.eval_adaln_delta(_key, t_cur, out_dtype=output.dtype)
                    if delta is None:
                        return output
                    if output.ndim > 2:
                        view_shape = [int(delta.shape[0])] + [1] * (output.ndim - 2) + [int(delta.shape[-1])]
                        if int(delta.shape[0]) not in (1, int(output.shape[0])):
                            return output
                        delta = delta.reshape(*view_shape)
                    elif output.ndim == 1 and int(delta.shape[0]) == 1:
                        delta = delta.squeeze(0)
                    return output + delta

                active._hook_handles.append(matched_mod.register_forward_hook(_adaln_curve_hook))
                active.attached_modules.append(resolved_key)
            continue

        # Case 2B: Full-rank linear `.diff` / `.diff_b` on `RayGGUFLinear` or `nn.Linear` (e.g. `video_out.diff`)
        if matched_mod is not None and _get_linear_dims(matched_mod) is not None:
            in_f, out_f = _get_linear_dims(matched_mod)  # type: ignore[misc]
            if (d_w is None or tuple(int(x) for x in d_w.shape) == (out_f, in_f)) and (
                d_b is None or tuple(int(x) for x in d_b.shape) == (out_f,)
            ):
                dw_g = d_w.detach().to(device=dev, dtype=dtype).contiguous() if d_w is not None else None
                db_g = d_b.detach().to(device=dev, dtype=dtype).contiguous() if d_b is not None else None
                if dw_g is not None:
                    active._hook_tensors.append(dw_g)
                if db_g is not None:
                    active._hook_tensors.append(db_g)

                def _full_diff_hook(
                    _m: torch.nn.Module,
                    inputs: Tuple[Any, ...],
                    output: torch.Tensor,
                    _dw: Optional[torch.Tensor] = dw_g,
                    _db: Optional[torch.Tensor] = db_g,
                ) -> torch.Tensor:
                    sc = float(active.strength)
                    if sc == 0.0 or not inputs:
                        return output
                    x_in = inputs[0]
                    out_dt = output.dtype
                    if _dw is not None:
                        w_dt = _dw if _dw.dtype == out_dt else _dw.to(dtype=out_dt)
                        b_dt = None if _db is None else (_db if _db.dtype == out_dt else _db.to(dtype=out_dt))
                        delta = torch.nn.functional.linear(x_in.to(dtype=out_dt), w_dt, b_dt)
                    elif _db is not None:
                        delta = _db if _db.dtype == out_dt else _db.to(dtype=out_dt)
                    else:
                        return output
                    return output + delta * sc

                active._hook_handles.append(matched_mod.register_forward_hook(_full_diff_hook))
                active.attached_modules.append(resolved_key)
                continue

        # Case 2C: Direct parameter / buffer table `.diff` (`scale_shift_table`, `norm.weight`, etc.)
        param_matched = False
        if d_w is not None:
            for c in cands:
                for p_cand in (c, f"{c}.weight"):
                    if p_cand in param_dict:
                        p_obj = param_dict[p_cand]
                        if tuple(int(x) for x in p_obj.shape) == tuple(int(x) for x in d_w.shape):
                            orig_cpu = p_obj.detach().to(device="cpu", copy=True)
                            delta_gpu = d_w.detach().to(device=p_obj.device, dtype=torch.float32).contiguous()
                            with torch.no_grad():
                                orig_f32 = orig_cpu.to(device=p_obj.device, dtype=torch.float32)
                                p_obj.data.copy_((orig_f32 + eff_strength * delta_gpu).to(dtype=p_obj.dtype))
                            active._param_backups.append(
                                _GGUFParamBackup(target_obj=p_obj, orig_cpu=orig_cpu, delta_gpu=delta_gpu)
                            )
                            active.attached_modules.append(p_cand)
                            param_matched = True
                            break
                if param_matched:
                    break
        if not param_matched:
            active.unmatched_keys.append(dk)

    reg_out: OrderedDict[str, GGUFActiveLoRA] = getattr(model, "_gguf_active_loras", None) or OrderedDict()
    reg_out[adapter_name] = active
    model._gguf_active_loras = reg_out  # type: ignore[attr-defined]
    model._gguf_active_lora = active  # type: ignore[attr-defined]
    return active


# ==============================================================================
# VRAM-Budgeted Pinned-CPU `qweight` Residence & Async CUDA Prefetcher
# ==============================================================================


@dataclass
class _GGUFLinearSlabSlice:
    linear: RayGGUFLinear
    offset: int
    nbytes: int
    orig_shape: Tuple[int, ...]
    orig_dtype: torch.dtype


def _discover_dit_blocks_optional(model_or_blocks: Union[torch.nn.Module, Sequence[torch.nn.Module]]) -> List[torch.nn.Module]:
    if isinstance(model_or_blocks, torch.nn.Module) and not isinstance(
        model_or_blocks, (torch.nn.ModuleList, torch.nn.Sequential)
    ):
        block_attrs = (
            "transformer_blocks",
            "double_blocks",
            "single_transformer_blocks",
            "single_blocks",
            "blocks",
            "joint_blocks",
            "layers",
        )
        collected: List[torch.nn.Module] = []
        for attr in block_attrs:
            seq = getattr(model_or_blocks, attr, None)
            if isinstance(seq, (torch.nn.ModuleList, list, tuple)) and len(seq) > 0:
                collected.extend(list(seq))
        if not collected:
            for wrap_attr in ("model", "mmdit", "dit", "transformer", "diffusion_model"):
                inner = getattr(model_or_blocks, wrap_attr, None)
                if isinstance(inner, torch.nn.Module) and inner is not model_or_blocks:
                    for attr in block_attrs:
                        seq = getattr(inner, attr, None)
                        if isinstance(seq, (torch.nn.ModuleList, list, tuple)) and len(seq) > 0:
                            collected.extend(list(seq))
                    if collected:
                        break
        return collected
    return list(model_or_blocks)


def _discover_dit_blocks(model_or_blocks: Union[torch.nn.Module, Sequence[torch.nn.Module]]) -> List[torch.nn.Module]:
    collected = _discover_dit_blocks_optional(model_or_blocks)
    if not collected and isinstance(model_or_blocks, torch.nn.Module) and not isinstance(
        model_or_blocks, (torch.nn.ModuleList, torch.nn.Sequential)
    ):
        raise ValueError(
            f"Could not auto-discover transformer block list on {type(model_or_blocks).__name__}; "
            "pass `blocks=model.transformer_blocks` explicitly."
        )
    return collected


class GGUFBlockPrefetcher:
    """VRAM-budgeted pinned-CPU `qweight` residence + dedicated double-buffered async CUDA prefetch stream.

    Partitions transformer blocks into permanently GPU-resident blocks `[0 .. K_res - 1]` and pinned-CPU
    offloaded blocks `[K_res .. N - 1]` against an explicit `vram_budget_bytes` / `vram_budget_gib`:
      - Packs each offloaded block's `RayGGUFLinear.qweight` buffers into ONE contiguous `256`-byte-aligned
        pinned-CPU `uint8` slab (`1` single `cudaMemcpyAsync` DMA burst per block, `0` per-layer launch overhead).
      - Pre-allocates `2` fixed GPU `uint8` staging slots (`2 * max_offloaded_block_bytes`) upfront so **`0`
        runtime `cudaMalloc`s occur and zero Windows WDDM shared-VRAM spill happens** on `12–16 GB` GPUs.
      - Uses a dedicated `prefetch_stream` synchronized via CUDA events + `wait_stream` + `record_stream`
        to overlap block `k + 1`'s PCIe H2D transfer with block `k`'s Tensor-Core GEMMs (`MaxDiff = 0.0`).
    """

    SLAB_ALIGNMENT: int = 256

    def __init__(
        self,
        model_or_blocks: Union[torch.nn.Module, Sequence[torch.nn.Module]],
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
            raise ValueError(f"GGUFBlockPrefetcher requires a CUDA device, got {self.device}")
        self.blocks: List[torch.nn.Module] = _discover_dit_blocks(model_or_blocks)
        self.num_blocks: int = len(self.blocks)

        # Collect `RayGGUFLinear` modules and `256 B`-aligned slab footprints per block
        self._block_specs: List[List[_GGUFLinearSlabSlice]] = []
        self._block_slab_nbytes: List[int] = []
        self._block_raw_qweight_nbytes: List[int] = []
        fixed_block_aux_bytes = 0

        for blk in self.blocks:
            specs: List[_GGUFLinearSlabSlice] = []
            cursor = 0
            raw_sum = 0
            seen_lins: set[int] = set()
            for sub in blk.modules():
                if isinstance(sub, RayGGUFLinear) and id(sub) not in seen_lins:
                    seen_lins.add(id(sub))
                    qw = sub.qweight
                    nb = int(qw.numel() * qw.element_size())
                    specs.append(
                        _GGUFLinearSlabSlice(
                            linear=sub,
                            offset=cursor,
                            nbytes=nb,
                            orig_shape=tuple(int(d) for d in qw.shape),
                            orig_dtype=qw.dtype,
                        )
                    )
                    cursor = align_offset(cursor + nb, self.SLAB_ALIGNMENT)
                    raw_sum += nb
                    for aux in (sub.w_row_amax, sub.w_inv_row_scale, sub.bias):
                        if aux is not None and aux.is_cuda:
                            fixed_block_aux_bytes += int(aux.numel() * aux.element_size())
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
            # Reserve `2 * max_offloaded_slab` for double-buffered GPU staging slots
            max_any_slab = max(self._block_slab_nbytes) if self._block_slab_nbytes else 0
            avail_res = max(
                0,
                self.vram_budget_bytes - fixed_overhead - int(activation_headroom_bytes) - 2 * max_any_slab,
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
        self._patched_blocks: List[torch.nn.Module] = []
        self._active_block: Optional[int] = None
        self.prefetch_events_issued: int = 0
        self._closed: bool = False

        # Ensure resident blocks live on `self.device`
        for b_idx in self.resident_indices:
            for sp in self._block_specs[b_idx]:
                if sp.linear.qweight.device != self.device:
                    sp.linear.qweight = sp.linear.qweight.to(device=self.device).contiguous()
                sp.linear._offloaded_exec_device = None
                sp.linear._prefetched_qweight = None

        if self.num_offloaded_blocks == 0:
            self.prefetch_stream: Optional[torch.cuda.Stream] = None
            self.staging_slot_bytes: int = 0
            return

        # Pack offloaded blocks into contiguous pinned-CPU `uint8` slabs and release GPU `qweight` storage!
        for b_idx in self.offloaded_indices:
            slab_sz = self._block_slab_nbytes[b_idx]
            if slab_sz == 0:
                self._cpu_slabs[b_idx] = torch.empty((0,), dtype=torch.uint8)
                continue
            cpu_slab = torch.empty((slab_sz,), dtype=torch.uint8, device="cpu", pin_memory=True)
            for sp in self._block_specs[b_idx]:
                lin = sp.linear
                # Ensure tiny auxiliary scale/bias buffers stay on `self.device` (`0` runtime aux H2D copies)
                if lin.w_row_amax is not None and lin.w_row_amax.device != self.device:
                    lin.w_row_amax = lin.w_row_amax.to(device=self.device).contiguous()
                if lin.w_inv_row_scale is not None and lin.w_inv_row_scale.device != self.device:
                    lin.w_inv_row_scale = lin.w_inv_row_scale.to(device=self.device).contiguous()
                if lin.bias is not None and lin.bias.device != self.device:
                    lin.bias = lin.bias.to(device=self.device).contiguous()
                if lin._fp8_unit_scale.device != self.device:
                    lin._fp8_unit_scale = lin._fp8_unit_scale.to(device=self.device)
                lin.clear_weight_cache()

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
        # Record initial ready state on current stream so first `wait_event` is valid even under stream capture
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
        # Kick off `first_off` early during the preceding GPU-resident block to hide its PCIe latency!
        if self.num_resident_blocks > 0:
            kick_idx = self.num_resident_blocks - 1
            kick_blk = self.blocks[kick_idx]

            def _kickoff_pre_hook(_mod: torch.nn.Module, _inputs: Tuple[Any, ...]) -> None:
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
            ) -> Callable[[torch.nn.Module, Tuple[Any, ...]], None]:
                def _pre(_mod: torch.nn.Module, _inputs: Tuple[Any, ...]) -> None:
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
                                gpu_buf.narrow(0, sp.offset, sp.nbytes).view(sp.orig_dtype).reshape(sp.orig_shape)
                            )
                    if _next_b is not None and self._slot_loaded_block[_next_slot] != _next_b:
                        self._issue_prefetch(_next_slot, _next_b)

                return _pre

            def _make_post_hook(
                _b: int = b_idx,
                _slot: int = slot,
            ) -> Callable[[torch.nn.Module, Tuple[Any, ...], Any], None]:
                def _post(_mod: torch.nn.Module, _inputs: Tuple[Any, ...], _output: Any) -> None:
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

    def __enter__(self) -> "GGUFBlockPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = [
    "GGUF_MAGIC",
    "GGUF_MAGIC_BYTES",
    "GGUF_SUPPORTED_VERSIONS",
    "GGUF_DEFAULT_ALIGNMENT",
    "GGUF_PREFERRED_ALIGNMENT",
    "GGUF_MAX_DIMS",
    "GGUF_QTYPE_F8_E4M3",
    "FP8_E4M3_MAX",
    "DEFAULT_KEEP_FP32_PATTERNS",
    "QK_K",
    "GGUFEndian",
    "GGUFValueType",
    "GGMLQuantizationType",
    "GGML_QUANT_SIZES",
    "align_offset",
    "ggml_quant_block_info",
    "ggml_is_quantized",
    "ggml_type_to_torch_dtype",
    "ggml_nbytes_for_elements",
    "ggml_byte_shape",
    "should_keep_fp32_parameter",
    "dequantize_gguf_tensor",
    "extract_gguf_row_amax",
    "dequantize_gguf_to_fp8",
    "prequantize_gguf_fp8",
    "dequantize_gguf_to_mxfp8",
    "dequantize_mxfp8_tensor",
    "GGUFLazyArray",
    "GGUFField",
    "GGUFTensorInfo",
    "GGUFCompressedTensor",
    "GGUF_LINEAR_MODES",
    "GGUFLoRAAdapter",
    "GGUFPreQuantizedInput",
    "RayGGUFLinear",
    "resolve_gguf_linear_mode",
    "resolve_linear_compute_dtype",
    "quantize_activation_fp8",
    "quantize_activation_mxfp8",
    "project_shared_gguf",
    "project_qkv_gguf",
    "bind_gguf_qkv_hook",
    "bind_all_gguf_qkv_hooks",
    "forward_to_out_stage_c_fp8",
    "inspect_safetensors_metadata",
    "load_safetensors_state_dict",
    "GGUFAdaLNCurveAdapter",
    "GGUFActiveLoRA",
    "attach_gguf_lora",
    "detach_gguf_lora",
    "set_gguf_lora_timestep",
    "set_gguf_lora_strength",
    "GGUFBlockPrefetcher",
    "RayGGUFReader",
    "RayGGUFWriter",
    "open_gguf",
    "write_gguf_file",
]
