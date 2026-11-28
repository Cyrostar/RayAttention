"""
Zero-Dependency Pure-Python `.safetensors` `v1` `mmap` Reader/Writer & `torch.device("meta")` Instantiation
(`ray_attn/_safetensors.py`).

Built strictly on Python `stdlib` (`collections`, `contextlib`, `ctypes`, `dataclasses`, `gc`, `inspect`,
`json`, `mmap`, `os`, `re`, `struct`, `warnings`) + `torch` (`0` external `safetensors`, `gguf`, `numpy`,
`comfy_kitchen`, `accelerate`, or `transformers` runtime dependencies):

  1. Single-file `.safetensors`, sharded `.safetensors.index.json`, multi-part `*-00001-of-0000N.safetensors`,
     and checkpoint directory discovery + `< 1 ms` header-only indexing (`0 B` weight reads on open, strict
     byte-span & element-count validation, `__metadata__` & companion `config.json` resolution).
  2. Bounded `max_open_shards` read-only `mmap.ACCESS_READ` (`0 B` Windows pagefile commit charge) supporting:
     - **Zero-copy CPU `mmap` views** (`get_view` / `zero_copy=True`) in native `float8_e4m3fn`, `float8_e5m2`,
       `bfloat16`, `float16`, `float32`, `float64`, `int8`, `uint8`, `int16..int64`, `uint16..uint64`, & `bool`.
     - **Zero-heap-spike streaming** (`stream_tensor` / `get_tensor` / `get_slice`) directly from OS `mmap`
       pages into CUDA or owned CPU tensors with `dim=0` `row_slice` & SwiGLU `swap_halves`, deterministic
       `mmap.close()`, and `0` Windows `WinError 32` file locks.
  3. Zero-copy `ctypes` `.safetensors` `v1` single-file & sharded `.index.json` writer (`write_safetensors_file`,
     `write_sharded_safetensors`).
  4. Native PyTorch `with torch.device("meta"):` zero-RAM model instantiation (`init_empty_on_meta`,
     `instantiate_model_on_meta`, `materialize_meta_buffers`), replacing `accelerate.init_empty_weights`.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import gc
import inspect
import json
import mmap
import os
import re
import struct
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import torch
import torch.nn as nn

MAX_SAFETENSORS_HEADER_BYTES: int = 256 * 1024 * 1024

SAFETENSORS_DTYPE_TO_TORCH: Dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
for _opt_code, _opt_attr in (
    ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E5M2", "float8_e5m2"),
    ("F8_E8M0", "float8_e8m0fnu"),
    ("F4", "float4_e2m1fn_x2"),
):
    _opt_dt = getattr(torch, _opt_attr, None)
    if isinstance(_opt_dt, torch.dtype):
        SAFETENSORS_DTYPE_TO_TORCH[_opt_code] = _opt_dt
for _u_code, _u_attr, _u_fb in (
    ("U16", "uint16", torch.int16),
    ("U32", "uint32", torch.int32),
    ("U64", "uint64", torch.int64),
):
    SAFETENSORS_DTYPE_TO_TORCH[_u_code] = getattr(torch, _u_attr, _u_fb)

TORCH_DTYPE_TO_SAFETENSORS: Dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
for _opt_code, _opt_attr in (
    ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E5M2", "float8_e5m2"),
    ("F8_E8M0", "float8_e8m0fnu"),
    ("F4", "float4_e2m1fn_x2"),
    ("U16", "uint16"),
    ("U32", "uint32"),
    ("U64", "uint64"),
):
    _opt_dt = getattr(torch, _opt_attr, None)
    if isinstance(_opt_dt, torch.dtype) and _opt_dt not in TORCH_DTYPE_TO_SAFETENSORS:
        TORCH_DTYPE_TO_SAFETENSORS[_opt_dt] = _opt_code

# Internal compatibility aliases
_SAFETENSORS_DTYPE_TO_TORCH = SAFETENSORS_DTYPE_TO_TORCH
_TORCH_DTYPE_TO_SAFETENSORS = TORCH_DTYPE_TO_SAFETENSORS

_SHARD_PART_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.safetensors$")


def _expected_tensor_nbytes(dtype_str: str, torch_dtype: torch.dtype, shape: Tuple[int, ...]) -> int:
    numel = 1
    for d in shape:
        if d < 0:
            raise ValueError(f"Negative dimension in .safetensors shape={shape}")
        numel *= int(d)
    if dtype_str == "F4":
        return (numel + 1) // 2
    elem_sz = int(torch.empty((), dtype=torch_dtype, device="meta").element_size())
    return numel * elem_sz


def _frombuffer_u8_silent(
    buf: Any,
    *,
    count: int = -1,
    offset: int = 0,
) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*not writable.*", category=UserWarning)
        return torch.frombuffer(buf, dtype=torch.uint8, count=count, offset=offset)


@dataclass(frozen=True)
class SafetensorsTensorInfo:
    """Header-only descriptor for a single tensor inside a single or sharded `.safetensors` archive."""

    name: str
    shard_index: int
    shard_path: str
    dtype_str: str
    torch_dtype: torch.dtype
    shape: Tuple[int, ...]
    data_start: int   # Absolute byte offset in `shard_path` (`8 + header_len + off_start`)
    data_end: int     # Absolute byte offset in `shard_path` (`8 + header_len + off_end`)

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start

    @property
    def numel(self) -> int:
        prod = 1
        for d in self.shape:
            prod *= d
        return prod


def _read_companion_config(folder: str) -> Optional[Dict[str, Any]]:
    for cand_dir in (folder, os.path.dirname(folder)):
        if not cand_dir:
            continue
        cfg_p = os.path.join(cand_dir, "config.json")
        if os.path.isfile(cfg_p):
            try:
                with open(cfg_p, "r", encoding="utf-8") as cf:
                    loaded = json.load(cf)
                if isinstance(loaded, dict):
                    return loaded
            except Exception:
                pass
    return None


def discover_safetensors_target(
    path_or_dir: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
) -> Tuple[List[str], Optional[str], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Resolves `path_or_dir` (file, `.index.json`, directory, or shard list) to
    `(shard_paths, index_json_path, companion_config, index_metadata)`."""
    if not isinstance(path_or_dir, (str, bytes, os.PathLike)) and isinstance(path_or_dir, Sequence):
        shards = [os.path.abspath(os.fspath(sp)) for sp in path_or_dir]
        if not shards:
            raise ValueError("Empty shard sequence passed to discover_safetensors_target.")
        for sp in shards:
            if not os.path.isfile(sp):
                raise FileNotFoundError(f"Missing .safetensors shard: {sp!r}")
        cfg_seq = _read_companion_config(os.path.dirname(shards[0]))
        return shards, None, cfg_seq, {}

    p = os.path.abspath(os.fspath(path_or_dir))  # type: ignore[arg-type]

    if os.path.isdir(p):
        snap_root = os.path.join(p, "snapshots")
        if os.path.isdir(snap_root):
            ref_main = os.path.join(p, "refs", "main")
            if os.path.isfile(ref_main):
                try:
                    with open(ref_main, "r", encoding="utf-8") as rf:
                        rev = rf.read().strip()
                    cand_snap = os.path.join(snap_root, rev)
                    if rev and os.path.isdir(cand_snap):
                        return discover_safetensors_target(cand_snap)
                except Exception:
                    pass
            snaps = sorted(
                (os.path.join(snap_root, d) for d in os.listdir(snap_root) if os.path.isdir(os.path.join(snap_root, d))),
                key=lambda sp: os.path.getmtime(sp),
                reverse=True,
            )
            for cand_snap in snaps:
                try:
                    return discover_safetensors_target(cand_snap)
                except FileNotFoundError:
                    continue

        search_dirs = [p]
        for sub_name in ("transformer", "diffusion_model", "unet"):
            sub_p = os.path.join(p, sub_name)
            if os.path.isdir(sub_p):
                search_dirs.append(sub_p)

        for d in search_dirs:
            for idx_name in (
                "diffusion_pytorch_model.safetensors.index.json",
                "model.safetensors.index.json",
            ):
                cand_idx = os.path.join(d, idx_name)
                if os.path.isfile(cand_idx):
                    return discover_safetensors_target(cand_idx)
            all_idx = sorted(fn for fn in os.listdir(d) if fn.endswith(".safetensors.index.json"))
            if len(all_idx) == 1:
                return discover_safetensors_target(os.path.join(d, all_idx[0]))

            for st_name in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
                cand_st = os.path.join(d, st_name)
                if os.path.isfile(cand_st):
                    return [cand_st], None, _read_companion_config(d), {}

            all_st = sorted(
                fn
                for fn in os.listdir(d)
                if fn.endswith(".safetensors") and not fn.endswith((".incomplete", ".part"))
            )
            if len(all_st) == 1:
                return [os.path.join(d, all_st[0])], None, _read_companion_config(d), {}
            if len(all_st) > 1:
                grouped: Dict[Tuple[str, int], Dict[int, str]] = {}
                for fn in all_st:
                    m = _SHARD_PART_RE.match(fn)
                    if m is not None:
                        stem, idx_s, tot_s = m.group(1), int(m.group(2)), int(m.group(3))
                        grouped.setdefault((stem, tot_s), {})[idx_s] = os.path.join(d, fn)
                if len(grouped) == 1:
                    (_, total_parts), part_map = next(iter(grouped.items()))
                    if total_parts > 0 and all(i in part_map for i in range(1, total_parts + 1)):
                        ordered_parts = [part_map[i] for i in range(1, total_parts + 1)]
                        return ordered_parts, None, _read_companion_config(d), {}

        raise FileNotFoundError(
            f"Could not locate `.safetensors` or `.safetensors.index.json` inside directory {p!r}"
        )

    if not os.path.isfile(p):
        raise FileNotFoundError(f"Checkpoint path does not exist: {p!r}")

    parent_dir = os.path.dirname(p)
    cfg = _read_companion_config(parent_dir)

    if p.endswith(".index.json"):
        with open(p, "r", encoding="utf-8") as f:
            idx_obj = json.load(f)
        if not isinstance(idx_obj, dict) or not isinstance(idx_obj.get("weight_map"), dict):
            raise ValueError(f"Invalid `.safetensors.index.json` missing `weight_map`: {p!r}")
        weight_map: Dict[str, str] = idx_obj["weight_map"]
        seen_shards: Dict[str, None] = {}
        for rel_shard in weight_map.values():
            abs_shard = os.path.abspath(os.path.join(parent_dir, str(rel_shard)))
            if not os.path.isfile(abs_shard):
                raise FileNotFoundError(f"Missing shard referenced by {p!r}: {abs_shard!r}")
            seen_shards.setdefault(abs_shard, None)
        idx_meta = idx_obj.get("metadata") if isinstance(idx_obj.get("metadata"), dict) else {}
        return list(seen_shards.keys()), p, cfg, dict(idx_meta)

    return [p], None, cfg, {}


_discover_safetensors_target = discover_safetensors_target


class SafetensorsSliceView:
    """`safetensors.safe_open`-compatible lazy slice proxy over a `RaySafetensorsReader` tensor."""

    def __init__(
        self,
        reader: "RaySafetensorsReader",
        info: SafetensorsTensorInfo,
        *,
        device: Union[str, torch.device] = "cpu",
        zero_copy: bool = False,
    ) -> None:
        self._reader = reader
        self._info = info
        self._device = torch.device(device)
        self._zero_copy = bool(zero_copy)

    def get_shape(self) -> List[int]:
        return list(self._info.shape)

    def get_dtype(self) -> str:
        return self._info.dtype_str

    def __len__(self) -> int:
        if not self._info.shape:
            raise TypeError("len() of unsized 0D safetensors tensor")
        return int(self._info.shape[0])

    def __getitem__(self, item: Any) -> torch.Tensor:
        shape = self._info.shape
        if item is Ellipsis or (isinstance(item, slice) and item == slice(None, None, None)):
            return self._reader.stream_tensor(
                self._info.name,
                device=self._device,
                zero_copy=self._zero_copy,
            )
        if isinstance(item, slice) and (item.step is None or item.step == 1) and len(shape) >= 1:
            r0, r1, _ = item.indices(shape[0])
            return self._reader.stream_tensor(
                self._info.name,
                device=self._device,
                row_slice=(r0, r1),
                zero_copy=self._zero_copy,
            )
        if isinstance(item, int) and len(shape) >= 1:
            dim0 = shape[0]
            idx = item + dim0 if item < 0 else item
            if idx < 0 or idx >= dim0:
                raise IndexError(f"Row index {item} out of bounds for dim0={dim0}")
            sub = self._reader.stream_tensor(
                self._info.name,
                device=self._device,
                row_slice=(idx, idx + 1),
                zero_copy=self._zero_copy,
            )
            return sub.squeeze(0)
        if isinstance(item, tuple) and len(item) >= 1 and len(shape) >= 1:
            first = item[0]
            if isinstance(first, slice) and (first.step is None or first.step == 1):
                r0, r1, _ = first.indices(shape[0])
                v = self._reader.get_view(self._info.name, row_slice=(r0, r1))[
                    (slice(None), *item[1:])
                ]
                if self._zero_copy and self._device.type == "cpu":
                    return v
                return v.clone() if self._device.type == "cpu" else v.to(device=self._device)
        v_full = self._reader.get_view(self._info.name)[item]
        if self._zero_copy and self._device.type == "cpu":
            return v_full
        return v_full.clone() if self._device.type == "cpu" else v_full.to(device=self._device)


class RaySafetensorsReader:
    """Zero-dependency pure-`stdlib` `mmap` `.safetensors` `v1` reader for single files, `.index.json` shard maps,
    and checkpoint directories.

    - Parses ONLY the `8`-byte `<Q` header length + UTF-8 JSON header per shard on open (`0 B` weight bytes read).
    - Maps shards lazily with `mmap.ACCESS_READ` (`0 B` Windows pagefile commit charge), bounding open handles to
      `max_open_shards` and closing deterministically (`0` `WinError 32` file locks).
    - Supports both **zero-copy CPU `mmap` views** (`get_view` / `zero_copy=True`) across `float8_e4m3fn`, `float8_e5m2`,
      `bfloat16`, `float16`, `float32`, `int8`, `uint8`, etc., and **direct `mmap -> GPU/CPU` streaming** (`stream_tensor`).
    """

    def __init__(
        self,
        path_or_dir: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
        *,
        max_open_shards: int = 2,
        inline_u8_suffix: Optional[str] = None,
        max_inline_u8_bytes: int = 4096,
    ) -> None:
        shard_paths, index_path, cfg, idx_meta = discover_safetensors_target(path_or_dir)
        if isinstance(path_or_dir, (str, bytes, os.PathLike)):
            self.source_path: str = os.path.abspath(os.fspath(path_or_dir))  # type: ignore[arg-type]
        else:
            self.source_path = shard_paths[0]
        self.shard_paths: Tuple[str, ...] = tuple(shard_paths)
        self.index_path: Optional[str] = index_path
        self.index_metadata: Dict[str, Any] = idx_meta
        self.config: Optional[Dict[str, Any]] = cfg
        self.max_open_shards: int = max(1, int(max_open_shards))

        self.metadata: Dict[str, str] = {}
        self.shard_metadata: List[Dict[str, str]] = []
        self.tensor_map: "OrderedDict[str, SafetensorsTensorInfo]" = OrderedDict()
        self._inline_u8_blobs: Dict[str, bytes] = {}
        self._open_shards: "OrderedDict[int, Tuple[Any, mmap.mmap]]" = OrderedDict()
        self._closed: bool = False

        self._index_safetensors_headers(
            inline_u8_suffix=inline_u8_suffix,
            max_inline_u8_bytes=max_inline_u8_bytes,
        )

    def _index_safetensors_headers(
        self,
        *,
        inline_u8_suffix: Optional[str],
        max_inline_u8_bytes: int,
    ) -> None:
        for sh_idx, sh_path in enumerate(self.shard_paths):
            fsize = os.path.getsize(sh_path)
            if fsize < 8:
                raise ValueError(f"Invalid .safetensors shard (<8 bytes): {sh_path!r}")
            with open(sh_path, "rb") as f:
                raw8 = f.read(8)
                if len(raw8) < 8:
                    raise ValueError(f"Truncated .safetensors header in {sh_path!r}")
                (hdr_len,) = struct.unpack("<Q", raw8)
                data_base = 8 + int(hdr_len)
                if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES or data_base > fsize:
                    raise ValueError(
                        f"Corrupt .safetensors header length {hdr_len} (file_size={fsize}) in {sh_path!r}"
                    )
                hdr_bytes = f.read(hdr_len)
                if len(hdr_bytes) != hdr_len:
                    raise ValueError(f"Truncated .safetensors JSON header in {sh_path!r}")
                header = json.loads(hdr_bytes.decode("utf-8"))
                if not isinstance(header, dict):
                    raise ValueError(f"Invalid .safetensors header root (expected JSON object) in {sh_path!r}")

                raw_meta = header.get("__metadata__")
                sh_meta_dict: Dict[str, str] = {}
                if raw_meta is not None:
                    if not isinstance(raw_meta, Mapping):
                        raise ValueError(f"Invalid __metadata__ (expected object) in {sh_path!r}")
                    for mk, mv in raw_meta.items():
                        ks, vs = str(mk), str(mv)
                        sh_meta_dict[ks] = vs
                        if ks == "_quantization_metadata" and ks in self.metadata:
                            try:
                                prev_q = json.loads(self.metadata[ks])
                                cur_q = json.loads(vs)
                                if isinstance(prev_q, dict) and isinstance(cur_q, dict):
                                    if isinstance(prev_q.get("layers"), dict) and isinstance(cur_q.get("layers"), dict):
                                        prev_q["layers"].update(cur_q["layers"])
                                    else:
                                        prev_q.update(cur_q)
                                    self.metadata[ks] = json.dumps(prev_q)
                                    continue
                            except Exception:
                                pass
                        self.metadata.setdefault(ks, vs)
                self.shard_metadata.append(sh_meta_dict)

                inline_reads: List[Tuple[str, int, int]] = []
                for t_name, info in header.items():
                    if t_name == "__metadata__":
                        continue
                    if not isinstance(info, Mapping):
                        raise ValueError(f"Invalid tensor descriptor for {t_name!r} in {sh_path!r}")
                    dt_str = str(info["dtype"])
                    if dt_str not in SAFETENSORS_DTYPE_TO_TORCH:
                        raise ValueError(
                            f"Unsupported .safetensors dtype {dt_str!r} for {t_name!r} in {sh_path!r}"
                        )
                    t_dt = SAFETENSORS_DTYPE_TO_TORCH[dt_str]
                    t_shape = tuple(int(d) for d in info["shape"])
                    offsets = info["data_offsets"]
                    if not isinstance(offsets, Sequence) or len(offsets) != 2:
                        raise ValueError(f"Invalid data_offsets for {t_name!r} in {sh_path!r}")
                    off0, off1 = int(offsets[0]), int(offsets[1])
                    abs0 = data_base + off0
                    abs1 = data_base + off1
                    if off0 < 0 or off1 < off0 or abs1 > fsize:
                        raise ValueError(
                            f"Out-of-bounds data_offsets={(off0, off1)} for {t_name!r} in {sh_path!r}"
                        )
                    exp_nb = _expected_tensor_nbytes(dt_str, t_dt, t_shape)
                    if (off1 - off0) != exp_nb:
                        raise ValueError(
                            f"Byte-span mismatch for {t_name!r} in {sh_path!r}: "
                            f"data_offsets span {off1 - off0} B != expected {exp_nb} B (dtype={dt_str}, shape={t_shape})"
                        )
                    self.tensor_map[t_name] = SafetensorsTensorInfo(
                        name=t_name,
                        shard_index=sh_idx,
                        shard_path=sh_path,
                        dtype_str=dt_str,
                        torch_dtype=t_dt,
                        shape=t_shape,
                        data_start=abs0,
                        data_end=abs1,
                    )
                    if (
                        inline_u8_suffix is not None
                        and t_name.endswith(inline_u8_suffix)
                        and dt_str == "U8"
                        and 0 < (abs1 - abs0) <= max_inline_u8_bytes
                    ):
                        inline_reads.append((t_name, abs0, abs1 - abs0))

                for blob_key, blob_off, blob_len in inline_reads:
                    f.seek(blob_off)
                    self._inline_u8_blobs[blob_key] = f.read(blob_len)

        if self.config is None:
            raw_cfg = self.metadata.get("config")
            if isinstance(raw_cfg, str) and raw_cfg.strip().startswith("{"):
                try:
                    parsed_cfg = json.loads(raw_cfg)
                    if isinstance(parsed_cfg, dict):
                        self.config = parsed_cfg
                except Exception:
                    pass

    @property
    def num_shards(self) -> int:
        return len(self.shard_paths)

    @property
    def total_tensor_bytes(self) -> int:
        return sum(ti.nbytes for ti in self.tensor_map.values())

    def keys(self) -> List[str]:
        return list(self.tensor_map.keys())

    def inspect_metadata(self) -> Dict[str, str]:
        return dict(self.metadata)

    def __contains__(self, name: object) -> bool:
        return name in self.tensor_map

    def __len__(self) -> int:
        return len(self.tensor_map)

    def _try_close_shard(
        self,
        shard_index: int,
        *,
        allow_defer: bool = False,
        detach_if_busy: bool = False,
    ) -> bool:
        entry = self._open_shards.get(shard_index)
        if entry is None:
            return True
        fh, mm = entry
        try:
            mm.close()
        except BufferError:
            gc.collect()
            try:
                mm.close()
            except BufferError:
                if detach_if_busy:
                    # A caller intentionally kept a zero-copy `get_view()` tensor alive past `close()`.
                    # Close our `fh` wrapper and release `self._open_shards`'s reference so `mm` stays
                    # mapped solely via `Tensor -> StorageImpl -> memoryview(mm) -> mm` and unmaps
                    # automatically in C (`mmap_dealloc`) the instant the last tensor view is deleted.
                    self._open_shards.pop(shard_index, None)
                    fh.close()
                    return True
                if allow_defer:
                    return False
                raise
        self._open_shards.pop(shard_index, None)
        fh.close()
        return True

    def _get_shard_mmap(self, shard_index: int) -> mmap.mmap:
        if self._closed:
            raise RuntimeError(f"{type(self).__name__} is closed.")
        existing = self._open_shards.get(shard_index)
        if existing is not None:
            self._open_shards.move_to_end(shard_index)
            return existing[1]
        if len(self._open_shards) >= self.max_open_shards:
            for cand_idx in list(self._open_shards.keys()):
                if len(self._open_shards) < self.max_open_shards:
                    break
                self._try_close_shard(cand_idx, allow_defer=True)
        sh_path = self.shard_paths[shard_index]
        fh = open(sh_path, "rb")
        try:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            fh.close()
            raise
        self._open_shards[shard_index] = (fh, mm)
        return mm

    def close_shard(self, shard_index: int) -> None:
        self._try_close_shard(shard_index, detach_if_busy=True)

    def close(self) -> None:
        for idx in list(self._open_shards.keys()):
            self._try_close_shard(idx, detach_if_busy=True)
        self._closed = True

    def __enter__(self) -> "RaySafetensorsReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _resolve_tensor_span(
        self,
        name: str,
        row_slice: Optional[Tuple[int, int]],
    ) -> Tuple[SafetensorsTensorInfo, int, int, Tuple[int, ...]]:
        if name not in self.tensor_map:
            raise KeyError(f"Tensor {name!r} not found in checkpoint {self.source_path!r}")
        info = self.tensor_map[name]
        if row_slice is None:
            return info, info.data_start, info.data_end, info.shape
        if len(info.shape) == 0:
            raise ValueError(f"Cannot apply row_slice={row_slice} to 0D scalar tensor {name!r}")
        if info.dtype_str == "F4":
            raise ValueError(f"Packed 4-bit F4 tensor {name!r} does not support generic row_slice")
        r0, r1 = int(row_slice[0]), int(row_slice[1])
        dim0 = int(info.shape[0])
        if r0 < 0 or r1 < r0 or r1 > dim0:
            raise ValueError(f"Invalid row_slice=({r0}, {r1}) for {name!r} with shape={info.shape}")
        elem_sz = int(torch.empty((), dtype=info.torch_dtype, device="meta").element_size())
        row_elems = 1
        for d in info.shape[1:]:
            row_elems *= int(d)
        row_bytes = row_elems * elem_sz
        abs_start = info.data_start + r0 * row_bytes
        abs_end = info.data_start + r1 * row_bytes
        return info, abs_start, abs_end, (r1 - r0, *info.shape[1:])

    def get_view(
        self,
        name: str,
        *,
        row_slice: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Returns a **zero-copy CPU tensor view** (`float8_e4m3fn`, `float8_e5m2`, `bfloat16`, `float16`,
        `float32`, `int8`, `uint8`, etc.) backed directly by OS `mmap.ACCESS_READ` pages (`0 B` heap copy).

        Note: Keep this reader open while the returned zero-copy view is alive, and delete view references
        before calling `reader.close()` on Windows.
        """
        info, abs_start, abs_end, slice_shape = self._resolve_tensor_span(name, row_slice)
        total_bytes = abs_end - abs_start
        src_dt = info.torch_dtype
        if total_bytes == 0:
            return torch.empty(slice_shape, dtype=src_dt, device="cpu")
        mm = self._get_shard_mmap(info.shard_index)
        # Wrap `mm` in `memoryview(mm)` so PyTorch's `StorageImpl` (`Py_INCREF(mv)`) holds an active
        # CPython `Py_buffer` export on `mm` for the exact lifetime of the returned zero-copy tensor
        # (preventing LRU `mm.close()` / Windows `MapViewOfFile` VA reuse while any view is alive,
        # while releasing automatically as soon as the tensor's `StorageImpl` is freed).
        mv = memoryview(mm)
        u8_view = _frombuffer_u8_silent(mv, count=total_bytes, offset=abs_start)
        del mv
        if info.dtype_str == "F4":
            return u8_view.view(src_dt)
        return u8_view.view(src_dt).reshape(slice_shape)

    def stream_tensor(
        self,
        name: str,
        *,
        device: Union[str, torch.device] = "cuda",
        dtype: Optional[torch.dtype] = None,
        row_slice: Optional[Tuple[int, int]] = None,
        swap_halves: bool = False,
        zero_copy: bool = False,
    ) -> torch.Tensor:
        """Streams `name` (or `dim=0` `row_slice=(r0, r1)`) directly from OS `mmap` into `device`
        (`0 B` intermediate CPU heap spike), or returns a zero-copy CPU `mmap` view when `zero_copy=True`."""
        dev = torch.device(device)
        info, abs_start, abs_end, slice_shape = self._resolve_tensor_span(name, row_slice)
        src_dt = info.torch_dtype
        out_dt = src_dt if dtype is None else dtype

        if zero_copy:
            if dev.type != "cpu":
                raise ValueError(f"zero_copy=True requires device='cpu', got {dev}")
            if swap_halves:
                raise ValueError("zero_copy=True cannot be combined with swap_halves=True")
            if out_dt != src_dt:
                raise ValueError(
                    f"zero_copy=True requires native tensor dtype {src_dt}, got requested dtype={out_dt}"
                )
            return self.get_view(name, row_slice=row_slice)

        total_bytes = abs_end - abs_start
        if total_bytes == 0:
            return torch.empty(slice_shape, dtype=out_dt, device=dev)

        mm = self._get_shard_mmap(info.shard_index)
        do_swap = bool(swap_halves) and len(slice_shape) >= 1 and (slice_shape[0] % 2 == 0) and slice_shape[0] > 0
        alloc_shape = (total_bytes,) if info.dtype_str == "F4" else slice_shape
        alloc_dt = torch.uint8 if info.dtype_str == "F4" else src_dt
        dst_src = torch.empty(alloc_shape, dtype=alloc_dt, device=("cpu" if dev.type == "cpu" else dev))

        u8_view: Optional[torch.Tensor] = None
        cpu_view: Optional[torch.Tensor] = None
        try:
            if do_swap:
                half_rows = slice_shape[0] // 2
                half_bytes = total_bytes // 2
                half_shape = (half_rows, *slice_shape[1:])
                mid_off = abs_start + half_bytes
                u8_view = _frombuffer_u8_silent(mm, count=half_bytes, offset=mid_off)
                cpu_view = u8_view.view(src_dt).reshape(half_shape)
                dst_src[:half_rows].copy_(cpu_view, non_blocking=False)
                del cpu_view, u8_view
                cpu_view = None
                u8_view = None

                u8_view = _frombuffer_u8_silent(mm, count=half_bytes, offset=abs_start)
                cpu_view = u8_view.view(src_dt).reshape(half_shape)
                dst_src[half_rows:].copy_(cpu_view, non_blocking=False)
                del cpu_view, u8_view
                cpu_view = None
                u8_view = None
            else:
                u8_view = _frombuffer_u8_silent(mm, count=total_bytes, offset=abs_start)
                cpu_view = u8_view if info.dtype_str == "F4" else u8_view.view(src_dt).reshape(slice_shape)
                dst_src.copy_(cpu_view, non_blocking=False)
                del cpu_view, u8_view
                cpu_view = None
                u8_view = None
        finally:
            del cpu_view, u8_view

        if info.dtype_str == "F4":
            return dst_src.view(src_dt)
        if dst_src.dtype != out_dt:
            return dst_src.to(dtype=out_dt)
        return dst_src

    def get_tensor(
        self,
        name: str,
        *,
        device: Union[str, torch.device] = "cpu",
        dtype: Optional[torch.dtype] = None,
        row_slice: Optional[Tuple[int, int]] = None,
        zero_copy: bool = False,
    ) -> torch.Tensor:
        """`safetensors.safe_open`-compatible tensor accessor (`device='cpu'` default)."""
        return self.stream_tensor(
            name,
            device=device,
            dtype=dtype,
            row_slice=row_slice,
            zero_copy=zero_copy,
        )

    def get_slice(
        self,
        name: str,
        *,
        device: Union[str, torch.device] = "cpu",
        zero_copy: bool = False,
    ) -> SafetensorsSliceView:
        """Returns a `SafetensorsSliceView` supporting `.get_shape()`, `.get_dtype()`, and `[r0:r1]` slicing."""
        if name not in self.tensor_map:
            raise KeyError(f"Tensor {name!r} not found in checkpoint {self.source_path!r}")
        return SafetensorsSliceView(self, self.tensor_map[name], device=device, zero_copy=zero_copy)


def open_safetensors(
    path_or_dir: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
    *,
    max_open_shards: int = 2,
) -> RaySafetensorsReader:
    """Opens a single `.safetensors` file, `.safetensors.index.json`, shard list, or directory for `mmap` access."""
    return RaySafetensorsReader(path_or_dir, max_open_shards=max_open_shards)


def inspect_safetensors_metadata(
    path_or_dir: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
) -> Dict[str, str]:
    """Reads ONLY the `.safetensors` JSON header `__metadata__` (single-file or sharded) in `< 1 ms`."""
    shard_paths, _, _, _ = discover_safetensors_target(path_or_dir)
    merged: Dict[str, str] = {}
    for sh_path in shard_paths:
        fsize = os.path.getsize(sh_path)
        if fsize < 8:
            raise ValueError(f"Invalid .safetensors file (<8 bytes): {sh_path!r}")
        with open(sh_path, "rb") as f:
            raw8 = f.read(8)
            if len(raw8) < 8:
                raise ValueError(f"Truncated .safetensors header in {sh_path!r}")
            (header_len,) = struct.unpack("<Q", raw8)
            if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or (8 + int(header_len)) > fsize:
                raise ValueError(f"Invalid .safetensors header length {header_len} in {sh_path!r}")
            hdr_bytes = f.read(header_len)
        if len(hdr_bytes) != header_len:
            raise ValueError(f"Truncated .safetensors JSON header in {sh_path!r}")
        header = json.loads(hdr_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Invalid .safetensors JSON header root in {sh_path!r}")
        meta = header.get("__metadata__")
        if isinstance(meta, Mapping):
            for k, v in meta.items():
                ks, vs = str(k), str(v)
                if ks == "_quantization_metadata" and ks in merged:
                    try:
                        prev_q = json.loads(merged[ks])
                        cur_q = json.loads(vs)
                        if isinstance(prev_q, dict) and isinstance(cur_q, dict):
                            if isinstance(prev_q.get("layers"), dict) and isinstance(cur_q.get("layers"), dict):
                                prev_q["layers"].update(cur_q["layers"])
                            else:
                                prev_q.update(cur_q)
                            merged[ks] = json.dumps(prev_q)
                            continue
                    except Exception:
                        pass
                merged.setdefault(ks, vs)
    return merged


def inspect_safetensors_header(
    path_or_dir: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
) -> Tuple["OrderedDict[str, SafetensorsTensorInfo]", Dict[str, str]]:
    """Parses `(tensor_map, metadata)` across single-file or sharded `.safetensors` with `0 B` weight reads."""
    with open_safetensors(path_or_dir, max_open_shards=1) as rdr:
        return OrderedDict(rdr.tensor_map), dict(rdr.metadata)


def load_safetensors_state_dict(
    path_or_dir: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: Optional[torch.dtype] = None,
) -> Tuple["OrderedDict[str, torch.Tensor]", Dict[str, str]]:
    """Loads a single-file or sharded `.safetensors` archive into `(state_dict, metadata)` with deterministic `mmap.close()`."""
    tensors: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    with open_safetensors(path_or_dir, max_open_shards=2) as rdr:
        meta_out = dict(rdr.metadata)
        for key in rdr.tensor_map.keys():
            tensors[key] = rdr.stream_tensor(key, device=device, dtype=dtype)
    return tensors, meta_out


def write_safetensors_file(
    path: Union[str, os.PathLike[str]],
    tensors: Mapping[str, torch.Tensor],
    metadata: Optional[Mapping[str, str]] = None,
) -> int:
    """Pure-`stdlib` (`struct` + `json` + `ctypes` + `torch`, `0` `safetensors`/`numpy` deps) `.safetensors` `v1` writer."""
    out_path = os.path.abspath(os.fspath(path))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    header_dict: "OrderedDict[str, Any]" = OrderedDict()
    if metadata:
        header_dict["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    cur_off = 0
    ordered_keys = list(tensors.keys())
    for k in ordered_keys:
        t = tensors[k]
        if t.is_meta:
            raise ValueError(f"Cannot serialize meta tensor {k!r} in write_safetensors_file")
        dt_code = TORCH_DTYPE_TO_SAFETENSORS.get(t.dtype)
        if dt_code is None:
            raise ValueError(f"Unsupported tensor dtype {t.dtype} for key {k!r} in write_safetensors_file")
        nb = int(t.numel()) * int(t.element_size())
        shape_out = [nb * 2] if dt_code == "F4" and t.ndim == 1 else [int(d) for d in t.shape]
        header_dict[k] = {
            "dtype": dt_code,
            "shape": shape_out,
            "data_offsets": [cur_off, cur_off + nb],
        }
        cur_off += nb

    hdr_raw = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_raw) % 8)) % 8
    if pad:
        hdr_raw = hdr_raw + (b" " * pad)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_raw)))
        f.write(hdr_raw)
        for k in ordered_keys:
            t = tensors[k]
            nb = int(t.numel()) * int(t.element_size())
            if nb == 0:
                continue
            t_cpu = t.detach() if (t.device.type == "cpu" and t.is_contiguous()) else t.detach().contiguous().cpu()
            c_buf = (ctypes.c_ubyte * nb).from_address(t_cpu.data_ptr())
            mv = memoryview(c_buf)
            try:
                f.write(mv)
            finally:
                mv.release()
            del c_buf, t_cpu

    return 8 + len(hdr_raw) + cur_off


def write_sharded_safetensors(
    output_path: Union[str, os.PathLike[str]],
    tensors: Mapping[str, torch.Tensor],
    *,
    max_shard_size_bytes: int = 4 * 1024 * 1024 * 1024,
    metadata: Optional[Mapping[str, str]] = None,
    index_metadata: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Writes a multi-shard `.safetensors` archive + `.safetensors.index.json` (`0` external serializer deps)."""
    out_target = os.path.abspath(os.fspath(output_path))
    if out_target.endswith(".index.json"):
        out_dir = os.path.dirname(out_target)
        idx_file = out_target
        stem = os.path.basename(out_target)[: -len(".safetensors.index.json")] or "model"
    elif out_target.endswith(".safetensors"):
        out_dir = os.path.dirname(out_target)
        stem = os.path.basename(out_target)[: -len(".safetensors")] or "model"
        idx_file = f"{out_target}.index.json"
    else:
        out_dir = out_target
        stem = "model"
        idx_file = os.path.join(out_dir, f"{stem}.safetensors.index.json")

    os.makedirs(out_dir or ".", exist_ok=True)
    limit = max(1, int(max_shard_size_bytes))
    shards_bins: List["OrderedDict[str, torch.Tensor]"] = []
    cur_bin: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    cur_bytes = 0
    total_bytes = 0
    for k, t in tensors.items():
        if t.is_meta:
            raise ValueError(f"Cannot serialize meta tensor {k!r} in write_sharded_safetensors")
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
    hdr_meta: Dict[str, str] = {"format": "pt"}
    if metadata:
        for mk, mv in metadata.items():
            hdr_meta[str(mk)] = str(mv)

    for i, s_bin in enumerate(shards_bins, start=1):
        shard_fn = f"{stem}-{i:05d}-of-{num_shards:05d}.safetensors"
        shard_abs = os.path.join(out_dir, shard_fn)
        for k in s_bin.keys():
            weight_map[k] = shard_fn
        write_safetensors_file(shard_abs, s_bin, metadata=hdr_meta)

    idx_meta_out: Dict[str, Any] = {"total_size": total_bytes}
    if index_metadata:
        idx_meta_out.update(dict(index_metadata))
    with open(idx_file, "w", encoding="utf-8") as jf:
        json.dump({"metadata": idx_meta_out, "weight_map": weight_map}, jf, indent=2)
    if config is not None:
        cfg_p = os.path.join(out_dir, "config.json")
        with open(cfg_p, "w", encoding="utf-8") as cf:
            json.dump(dict(config), cf, indent=2)
    return idx_file


def _noop_reset_parameters(_self: nn.Module) -> None:
    return None


@contextmanager
def init_empty_on_meta(*, skip_init: bool = True) -> Iterator[None]:
    """Zero-dependency native PyTorch `with torch.device("meta"):` context manager replacing
    `accelerate.init_empty_weights()` (`0 B` host RAM & `0 B` GPU VRAM parameter/buffer allocation),
    eliding redundant `kaiming_uniform_` `reset_parameters()` dispatches on `meta` tensors when `skip_init=True`."""
    if not skip_init:
        with torch.device("meta"):
            yield
        return

    patched_classes = (nn.Linear, nn.modules.conv._ConvNd, nn.Embedding)
    saved_resets = [cls.reset_parameters for cls in patched_classes]
    for cls in patched_classes:
        cls.reset_parameters = _noop_reset_parameters  # type: ignore[method-assign]
    try:
        with torch.device("meta"):
            yield
    finally:
        for cls, orig_fn in zip(patched_classes, saved_resets):
            cls.reset_parameters = orig_fn  # type: ignore[method-assign]


def instantiate_model_on_meta(
    builder: Callable[..., nn.Module],
    config: Optional[Mapping[str, Any]] = None,
) -> nn.Module:
    """Instantiates `builder` inside `with torch.device("meta"):` (`0 B` host RAM / GPU VRAM spike),
    automatically unwrapping nested `transformer`/`diffusion_model` configs and matching constructor kwargs
    or Diffusers-style `.from_config(config)` factories."""
    cfg: Dict[str, Any] = dict(config) if isinstance(config, Mapping) else {}
    if cfg and not cfg.get("_class_name") and len(cfg) <= 4:
        for sub_k in ("transformer", "diffusion_model", "unet"):
            sub_v = cfg.get(sub_k)
            if isinstance(sub_v, Mapping):
                unwrapped = dict(sub_v)
                for k_top, v_top in cfg.items():
                    if k_top != sub_k:
                        unwrapped.setdefault(k_top, v_top)
                cfg = unwrapped
                break

    with init_empty_on_meta():
        if not cfg:
            return builder()
        from_cfg = getattr(builder, "from_config", None)
        if inspect.isclass(builder) and callable(from_cfg):
            try:
                built = from_cfg(dict(cfg))
                if isinstance(built, nn.Module):
                    return built
            except Exception:
                pass
        try:
            sig = inspect.signature(builder)
            params = list(sig.parameters.values())
            pos_params = [
                p
                for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
            if len(pos_params) == 1 and pos_params[0].name in ("config", "cfg", "model_config") and not has_varkw:
                return builder(cfg)
            clean_cfg = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
            if has_varkw:
                return builder(**clean_cfg)
            accepted = {p.name for p in params if p.kind != inspect.Parameter.POSITIONAL_ONLY}
            filtered = {k: v for k, v in clean_cfg.items() if k in accepted}
            if filtered:
                return builder(**filtered)
            if len(pos_params) == 1:
                return builder(cfg)
            return builder()
        except TypeError:
            return builder()


_instantiate_dit_on_meta = instantiate_model_on_meta


def materialize_meta_buffers(
    model: nn.Module,
    device: Union[str, torch.device],
) -> int:
    """Materializes computed non-persistent `meta` buffers (such as RoPE `inv_freq` and zero scratch buffers)
    on `device` after streaming weights into a `with torch.device("meta"):` model."""
    dev = torch.device(device)
    materialized = 0
    for _mp, sub_m in model.named_modules():
        non_pers = getattr(sub_m, "_non_persistent_buffers_set", set())
        for b_local, b_val in list(sub_m.named_buffers(recurse=False)):
            if b_val is None or not b_val.is_meta:
                continue
            if b_local == "inv_freq":
                dim_cand = getattr(sub_m, "dim", getattr(sub_m, "head_dim", None))
                theta_cand = getattr(sub_m, "theta", getattr(sub_m, "base", getattr(sub_m, "rope_theta", None)))
                if isinstance(dim_cand, (int, float)) and isinstance(theta_cand, (int, float)) and int(dim_cand) > 0:
                    dim_v = int(dim_cand)
                    if b_val.numel() == (dim_v // 2):
                        theta_v = float(theta_cand)
                        inv_f = 1.0 / (
                            theta_v ** (torch.arange(0, dim_v, 2, dtype=torch.float32, device=dev) / float(dim_v))
                        )
                        sub_m.register_buffer(b_local, inv_f, persistent=(b_local not in non_pers))
                        materialized += 1
                        continue
            if b_local in non_pers:
                sub_m.register_buffer(
                    b_local,
                    torch.zeros(b_val.shape, dtype=b_val.dtype, device=dev),
                    persistent=False,
                )
                materialized += 1
    return materialized


_materialize_meta_computed_buffers = materialize_meta_buffers

__all__ = [
    "MAX_SAFETENSORS_HEADER_BYTES",
    "SAFETENSORS_DTYPE_TO_TORCH",
    "TORCH_DTYPE_TO_SAFETENSORS",
    "SafetensorsTensorInfo",
    "SafetensorsSliceView",
    "RaySafetensorsReader",
    "discover_safetensors_target",
    "open_safetensors",
    "inspect_safetensors_metadata",
    "inspect_safetensors_header",
    "load_safetensors_state_dict",
    "write_safetensors_file",
    "write_sharded_safetensors",
    "init_empty_on_meta",
    "instantiate_model_on_meta",
    "materialize_meta_buffers",
]
