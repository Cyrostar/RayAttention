"""
Unified, Host-Agnostic Public Quantization, Streaming Loader, LoRA, & VRAM API.

Exposes a single framework-neutral interface across `Diffusers`, `ComfyUI`, and standalone `torch.nn.Module`
architectures (`dependencies = ["torch>=2.2.0"]`, `100%` Python `stdlib + torch`, `0` `triton` / `safetensors` /
`accelerate` / `gguf` / `numpy` / `comfy_kitchen` dependencies, strictly one-way `host app -> ray_attn` coupling):

  - `detect_quantized_checkpoint(source)` -> `QuantizedCheckpointInfo` (header-only `< 5 ms`, `0 B` weight reads)
  - `load_quantized_dit(checkpoint_or_model, model=None, ...)` -> auto-detects `.gguf`, `.comfy_quant` `INT8 ConvRot`,
    `fp8_e4m3fn`, `fp8_e4m3fn_scaled` (`comfy_scaled`, `comfy_kitchen`, `128x128` `blockwise`), and float `.safetensors`
  - `quantize_dit(source, output_path=None, *, format="auto", ...)` -> in-place `nn.Module` quantization, in-memory
    `state_dict` quantization, or streaming on-GPU file/shard export (`.safetensors`, `.index.json`, or `.gguf`)
  - `attach_lora` / `detach_lora` / `set_lora_strength` / `set_lora_timestep` -> zero-merge `BF16` side-branches
    with `0.000 MiB` (`0 B`) VRAM detach residue across `GGUF`, `ConvRot`, `FP8`, and float `nn.Linear` modules
  - `release_model_vram(model, ...)` -> tears down prefetchers, LoRAs, attention/QKV/FFN hooks, and GPU parameters/buffers
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import gc
import json
import os
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ._safetensors import (
    RaySafetensorsReader,
    discover_safetensors_target,
    open_safetensors,
    write_safetensors_file,
)
from .convrot import (
    CONVROT_FORMAT_TAG,
    CONVROT_SUPPORTED_GROUPSIZES,
    SENSITIVE_CONVROT_PATTERNS,
    ConvRotMountReport,
    RayConvRotLinear,
    RayConvRotSafetensorsReader,
    RayFP32Linear,
    _select_convrot_groupsize_for_dim,
    bind_all_convrot_hooks,
    export_convrot_safetensors,
    load_convrot_dit,
    make_quantization_metadata,
    open_convrot_safetensors,
    parse_comfy_quant_bytes,
    parse_quantization_metadata,
    quantize_convrot_weight,
    unbind_all_convrot_hooks,
)
from .fp8_linear import (
    FP8_CHECKPOINT_DIALECTS,
    FP8_FORMAT_TAG,
    SENSITIVE_FP8_PATTERNS,
    FP8MountReport,
    RayFP8Linear,
    RayFP8SafetensorsReader,
    bind_all_fp8_hooks,
    export_fp8_safetensors,
    is_fp8_dtype,
    load_fp8_dit,
    open_fp8_safetensors,
    quantize_fp8_scaled,
    quantize_fp8_weight,
    unbind_all_fp8_hooks,
)
from .functional import release_workspace
from .gguf import (
    DEFAULT_KEEP_FP32_PATTERNS,
    GGMLQuantizationType,
    GGUF_PREFERRED_ALIGNMENT,
    GGUFActiveLoRA,
    GGUFCompressedTensor,
    RayGGUFLinear,
    RayGGUFReader,
    RayGGUFWriter,
    attach_gguf_lora,
    bind_all_gguf_qkv_hooks,
    detach_gguf_lora,
    ggml_is_quantized,
    open_gguf,
    set_gguf_lora_strength,
    set_gguf_lora_timestep,
    should_keep_fp32_parameter,
)
from .gguf_remap import (
    GGUFMountReport,
    _replace_submodule,
    detect_gguf_dit_layout,
    load_gguf_dit,
    strip_dit_prefix,
)
from .integrations import _FAMILY_INSTALLERS, install_dit_attention, uninstall_dit_attention

ActiveLoRA = GGUFActiveLoRA

QUANTIZED_CHECKPOINT_FORMATS: Tuple[str, ...] = (
    "gguf",
    "int8_convrot",
    "fp8_e4m3fn",
    "fp8_e4m3fn_scaled",
    "fp8_e5m2",
    "float",
)

QUANTIZE_TARGET_FORMATS: Tuple[str, ...] = (
    "auto",
    "fp8_e4m3fn_scaled",
    "fp8_e4m3fn",
    "fp8_blockwise",
    "fp8_comfy_kitchen",
    "fp8_e5m2",
    "int8_convrot",
    "int8_tensorwise",
    "gguf",
    "gguf_q8_0",
    "gguf_bf16",
    "gguf_f16",
    "gguf_f32",
)

_GGUF_MAGIC_HEADERS: Tuple[bytes, bytes] = (b"GGUF", b"FUGG")


# ==============================================================================
# 1. Header-Only Checkpoint Discovery & Format Auto-Detection (`< 5 ms`, `0 B` Weights)
# ==============================================================================


@dataclass(frozen=True)
class QuantizedCheckpointInfo:
    """Header-only metadata summary produced by `detect_quantized_checkpoint` (`0 B` weight bytes read)."""

    format: str  # `"gguf" | "int8_convrot" | "fp8_e4m3fn" | "fp8_e4m3fn_scaled" | "fp8_e5m2" | "float"`
    backend: str  # `"gguf" | "convrot" | "fp8" | "float"`
    dialect: str  # e.g. `"Q4_K"`, `"Q8_0"`, `"convrot"`, `"int8_tensorwise"`, `"unscaled"`, `"comfy_scaled"`, `"comfy_kitchen"`, `"blockwise"`
    granularity: str  # `"superblock" | "block32" | "tensorwise" | "channelwise" | "blockwise" | "unscaled" | "mixed" | "none"`
    source_path: str
    shard_paths: Tuple[str, ...]
    num_shards: int
    num_tensors: int
    num_quantized_layers: int
    family: str
    layout_dialect: str  # `"diffusers" | "comfy" | "custom"`
    config: Optional[Dict[str, Any]] = None
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class QuantizedLoadReport:
    """Unified mount, remap, LoRA, prefetcher, and attention report returned by `load_quantized_dit(..., return_report=True)`."""

    format: str
    backend: str
    dialect: str
    granularity: str
    family: str
    direction: str
    num_shards: int = 1
    mounted_quant_linears: int = 0
    mounted_fp32_linears: int = 0
    mounted_dense_linears: int = 0
    mounted_tensors: int = 0
    zero_dequant_splits: int = 0
    zero_dequant_swaps: int = 0
    zero_dequant_concats: int = 0
    resident_blocks: int = 0
    offloaded_blocks: int = 0
    pinned_cpu_bytes: int = 0
    staging_vram_bytes: int = 0
    attention_installed: bool = False
    attached_loras: int = 0
    missing_keys: List[str] = field(default_factory=list)
    unexpected_keys: List[str] = field(default_factory=list)
    backend_report: Optional[Union[GGUFMountReport, ConvRotMountReport, FP8MountReport]] = None


def _is_gguf_file_magic(path: str) -> bool:
    """Checks the first 4 bytes of `path` for GGUF `v2`/`v3` magic (`b'GGUF'` / `b'FUGG'`)."""
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as fh:
            magic = fh.read(4)
        return len(magic) == 4 and magic in _GGUF_MAGIC_HEADERS
    except OSError:
        return False


def _read_dir_companion_config(dir_path: str) -> Optional[Dict[str, Any]]:
    for cand_fn in ("config.json", "model_index.json"):
        cp = os.path.join(dir_path, cand_fn)
        if os.path.isfile(cp):
            try:
                with open(cp, "r", encoding="utf-8") as cf:
                    obj = json.load(cf)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def _find_gguf_in_dir(dir_path: str) -> Optional[str]:
    """Resolves a single `.gguf` file inside `dir_path`, its DiT subfolders, or an offline HF Hub `snapshots/` dir."""
    snap_root = os.path.join(dir_path, "snapshots")
    if os.path.isdir(snap_root):
        ref_main = os.path.join(dir_path, "refs", "main")
        if os.path.isfile(ref_main):
            try:
                with open(ref_main, "r", encoding="utf-8") as rf:
                    rev = rf.read().strip()
                cand_snap = os.path.join(snap_root, rev)
                if rev and os.path.isdir(cand_snap):
                    found = _find_gguf_in_dir(cand_snap)
                    if found is not None:
                        return found
            except OSError:
                pass
        snaps = sorted(
            (os.path.join(snap_root, d) for d in os.listdir(snap_root) if os.path.isdir(os.path.join(snap_root, d))),
            key=lambda sp: os.path.getmtime(sp),
            reverse=True,
        )
        for cand_snap in snaps:
            found = _find_gguf_in_dir(cand_snap)
            if found is not None:
                return found

    search_dirs = [dir_path]
    for sub in ("transformer", "diffusion_model", "unet"):
        sp = os.path.join(dir_path, sub)
        if os.path.isdir(sp):
            search_dirs.append(sp)

    for d in search_dirs:
        ggufs = sorted(
            fn
            for fn in os.listdir(d)
            if fn.lower().endswith(".gguf") and not fn.endswith((".incomplete", ".part"))
        )
        if len(ggufs) == 1:
            return os.path.join(d, ggufs[0])
        if len(ggufs) > 1:
            # Deterministic selection when only one non-mmproj/non-lora GGUF model exists
            primary = [fn for fn in ggufs if "mmproj" not in fn.lower() and "lora" not in fn.lower()]
            if len(primary) == 1:
                return os.path.join(d, primary[0])
            raise ValueError(
                f"Multiple `.gguf` files found in {d!r} ({ggufs}); pass the explicit `.gguf` file path."
            )
    return None


def discover_checkpoint_target(
    path_or_dir: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
) -> Tuple[str, List[str], Optional[str], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Resolves a single file (`.gguf`, `.safetensors`, `.index.json`), shard list, model directory, or offline
    `HF_HUB_CACHE` directory into `(container_kind, shard_paths, index_json_path, companion_config, index_metadata)`
    where `container_kind` is `"gguf"` or `"safetensors"`."""
    if not isinstance(path_or_dir, (str, bytes, os.PathLike)) and isinstance(path_or_dir, Sequence):
        shards, idx_p, cfg, idx_meta = discover_safetensors_target(path_or_dir)
        return "safetensors", shards, idx_p, cfg, idx_meta

    p = os.path.abspath(os.fspath(path_or_dir))  # type: ignore[arg-type]
    if os.path.isfile(p):
        if p.lower().endswith(".gguf") or _is_gguf_file_magic(p):
            cfg = _read_dir_companion_config(os.path.dirname(p))
            return "gguf", [p], None, cfg, {}
        shards, idx_p, cfg, idx_meta = discover_safetensors_target(p)
        return "safetensors", shards, idx_p, cfg, idx_meta

    if os.path.isdir(p):
        try:
            shards, idx_p, cfg, idx_meta = discover_safetensors_target(p)
            return "safetensors", shards, idx_p, cfg, idx_meta
        except FileNotFoundError:
            gguf_p = _find_gguf_in_dir(p)
            if gguf_p is not None:
                cfg = _read_dir_companion_config(os.path.dirname(gguf_p)) or _read_dir_companion_config(p)
                return "gguf", [gguf_p], None, cfg, {}
            raise FileNotFoundError(
                f"Could not locate `.gguf`, `.safetensors`, or `.safetensors.index.json` inside directory {p!r}"
            ) from None

    raise FileNotFoundError(f"Checkpoint path does not exist: {p!r}")


def _classify_dit_or_custom_layout(
    keys: Sequence[str],
    *,
    arch_hint: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, str]:
    """Distinguishes recognized 12-family DiT layouts (`diffusers`/`comfy`) from arbitrary standalone `nn.Module`s."""
    hint_norm = (arch_hint or "").strip().lower()
    if hint_norm in ("custom", "standalone"):
        return "custom", "custom"
    hint_is_known_family = hint_norm in _FAMILY_INSTALLERS

    clean_keys = [strip_dit_prefix(k) for k in keys]
    dit_markers = (
        "double_blocks.",
        "single_blocks.",
        "transformer_blocks.",
        "single_transformer_blocks.",
        "joint_blocks.",
        "blocks.",
        "layers.",
        "patch_embed",
        "x_embedder",
        "img_in.",
        "txt_in.",
        "time_in.",
        "time_text_embed.",
        "adaln",
        "adaLN",
    )
    cfg_cls = str((config or {}).get("_class_name", "")).lower()
    if not cfg_cls and isinstance(config, Mapping):
        for sub_k in ("transformer", "diffusion_model", "unet"):
            sub_c = config.get(sub_k)
            if isinstance(sub_c, Mapping) and "_class_name" in sub_c:
                cfg_cls = str(sub_c["_class_name"]).lower()
                break

    has_dit_structure = (
        hint_is_known_family
        or any(
            tok in cfg_cls
            for tok in (
                "transformer",
                "flux",
                "wan",
                "ltx",
                "hunyuan",
                "sd3",
                "cogvideo",
                "moss",
                "zimage",
                "qwen",
                "krea",
                "minimax",
            )
        )
        or any(ck.startswith(dit_markers) or ".attn" in ck or ".self_attn" in ck for ck in clean_keys)
    )
    if not has_dit_structure:
        return "custom", "custom"
    info = detect_gguf_dit_layout(
        clean_keys,
        arch_hint=(arch_hint if hint_is_known_family else None),
        config=config,
    )
    return info.family, info.dialect


def _inspect_gguf_reader_info(
    rdr: RayGGUFReader,
    *,
    companion_config: Optional[Dict[str, Any]] = None,
) -> QuantizedCheckpointInfo:
    qtype_counts: Counter[str] = Counter()
    plain_counts: Counter[str] = Counter()
    gran_set: set[str] = set()
    num_quant = 0

    for ti in rdr.tensors:
        qt = ti.qtype
        if len(ti.orig_shape) >= 2 and ggml_is_quantized(qt):
            num_quant += 1
            qtype_counts[qt.name] += 1
            if qt.name.endswith("_K") or qt.name.startswith(("IQ", "TQ")):
                gran_set.add("superblock")
            else:
                gran_set.add("block32")
        elif len(ti.orig_shape) >= 2:
            plain_counts[qt.name] += 1

    if qtype_counts:
        dominant_qt = qtype_counts.most_common(1)[0][0]
    elif plain_counts:
        dominant_qt = plain_counts.most_common(1)[0][0]
    else:
        dominant_qt = "F32"

    gran = (
        next(iter(gran_set))
        if len(gran_set) == 1
        else ("mixed" if len(gran_set) > 1 else "none")
    )
    merged_cfg: Optional[Dict[str, Any]] = None
    if companion_config is not None:
        merged_cfg = dict(companion_config)
    if rdr.config is not None:
        merged_cfg = dict(merged_cfg or {})
        merged_cfg.update(rdr.config)

    meta_str: Dict[str, str] = {str(k): str(f.value) for k, f in rdr.fields.items() if k != "general.architecture"}
    if rdr.architecture:
        meta_str["general.architecture"] = str(rdr.architecture)

    fam, l_dial = _classify_dit_or_custom_layout(
        [ti.orig_name for ti in rdr.tensors],
        arch_hint=rdr.architecture,
        config=merged_cfg,
    )
    src_p = os.path.abspath(str(rdr.path))
    return QuantizedCheckpointInfo(
        format="gguf",
        backend="gguf",
        dialect=dominant_qt,
        granularity=gran,
        source_path=src_p,
        shard_paths=(src_p,),
        num_shards=1,
        num_tensors=len(rdr.tensors),
        num_quantized_layers=num_quant if num_quant > 0 else sum(plain_counts.values()),
        family=fam,
        layout_dialect=l_dial,
        config=merged_cfg,
        metadata=meta_str,
    )


def _inspect_safetensors_reader_info(rdr: RaySafetensorsReader) -> QuantizedCheckpointInfo:
    q_meta: Dict[str, Dict[str, Any]] = {}
    for sh_m in rdr.shard_metadata:
        if "_quantization_metadata" in sh_m:
            try:
                q_meta.update(parse_quantization_metadata(sh_m["_quantization_metadata"]))
            except Exception:
                pass
    inline_cq: Dict[str, Dict[str, Any]] = {}
    for cq_k, cq_b in rdr._inline_u8_blobs.items():
        if cq_k.endswith(".comfy_quant"):
            try:
                inline_cq[cq_k[: -len(".comfy_quant")]] = parse_comfy_quant_bytes(cq_b)
            except Exception:
                pass

    tmap = rdr.tensor_map
    has_scaled_fp8_marker = ("scaled_fp8" in tmap) or any(k.endswith(".scaled_fp8") for k in tmap.keys())

    int8_layers = 0
    convrot_true_layers = 0
    fp8_layers = 0
    fp8_e4m3_layers = 0
    fp8_e5m2_layers = 0
    fp8_dialects: set[str] = set()
    fp8_grans: set[str] = set()
    float_dtypes: Counter[torch.dtype] = Counter()
    logical_keys: List[str] = []

    sidecar_suffixes = (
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

    for t_name, t_info in tmap.items():
        if t_name == "scaled_fp8" or t_name.endswith(".scaled_fp8") or t_name.endswith(sidecar_suffixes):
            continue
        logical_keys.append(t_name)
        if not t_name.endswith(".weight") or len(t_info.shape) != 2:
            continue
        pfx = t_name[:-7]
        dt = t_info.torch_dtype
        rows = int(t_info.shape[0])

        if dt == torch.int8 and (f"{pfx}.weight_scale" in tmap or pfx in inline_cq or pfx in q_meta):
            int8_layers += 1
            spec_d = inline_cq.get(pfx) or q_meta.get(pfx) or {}
            if bool(spec_d.get("convrot", False)):
                convrot_true_layers += 1
        elif is_fp8_dtype(dt):
            fp8_layers += 1
            if dt == torch.float8_e5m2:
                fp8_e5m2_layers += 1
            else:
                fp8_e4m3_layers += 1

            sc_inv_k = (
                f"{pfx}.weight_scale_inv"
                if f"{pfx}.weight_scale_inv" in tmap
                else (f"{pfx}.scale_weight_inv" if f"{pfx}.scale_weight_inv" in tmap else None)
            )
            sc_comfy_k = f"{pfx}.scale_weight" if f"{pfx}.scale_weight" in tmap else None
            sc_ck_k = f"{pfx}.weight_scale" if f"{pfx}.weight_scale" in tmap else None

            if sc_inv_k is not None:
                sc_inf = tmap[sc_inv_k]
                fp8_dialects.add("blockwise")
                if sc_inf.numel == 1:
                    fp8_grans.add("tensorwise")
                elif sc_inf.numel == rows and (len(sc_inf.shape) == 1 or sc_inf.shape == (rows, 1)):
                    fp8_grans.add("channelwise")
                else:
                    fp8_grans.add("blockwise")
            elif sc_comfy_k is not None:
                sc_inf = tmap[sc_comfy_k]
                fp8_dialects.add("comfy_scaled")
                if sc_inf.numel == 1:
                    fp8_grans.add("tensorwise")
                elif sc_inf.numel == rows and (len(sc_inf.shape) == 1 or sc_inf.shape == (rows, 1)):
                    fp8_grans.add("channelwise")
                else:
                    fp8_grans.add("blockwise")
            elif sc_ck_k is not None:
                sc_inf = tmap[sc_ck_k]
                if sc_inf.numel == 1:
                    fp8_dialects.add("comfy_kitchen")
                    fp8_grans.add("tensorwise")
                elif sc_inf.numel == rows and (len(sc_inf.shape) == 1 or sc_inf.shape == (rows, 1)):
                    fp8_dialects.add("comfy_kitchen")
                    fp8_grans.add("channelwise")
                else:
                    fp8_dialects.add("blockwise")
                    fp8_grans.add("blockwise")
            else:
                fp8_grans.add("unscaled")
                if has_scaled_fp8_marker:
                    fp8_dialects.add("comfy_scaled")
                elif f"{pfx}.comfy_quant" in tmap or pfx in inline_cq or pfx in q_meta:
                    fp8_dialects.add("comfy_kitchen")
                else:
                    fp8_dialects.add("unscaled")
        elif dt is not None and dt.is_floating_point:
            float_dtypes[dt] += 1

    fam, l_dial = _classify_dit_or_custom_layout(logical_keys, config=rdr.config)
    clean_meta = {str(k): str(v) for k, v in rdr.metadata.items() if k != "_quantization_metadata"}
    shards_tup = tuple(rdr.shard_paths)

    if int8_layers > 0 and int8_layers >= fp8_layers:
        dial = "convrot" if convrot_true_layers > 0 else "int8_tensorwise"
        return QuantizedCheckpointInfo(
            format="int8_convrot",
            backend="convrot",
            dialect=dial,
            granularity="channelwise",
            source_path=rdr.source_path,
            shard_paths=shards_tup,
            num_shards=rdr.num_shards,
            num_tensors=len(tmap),
            num_quantized_layers=int8_layers,
            family=fam,
            layout_dialect=l_dial,
            config=dict(rdr.config) if rdr.config is not None else None,
            metadata=clean_meta,
        )

    if fp8_layers > 0 or has_scaled_fp8_marker:
        fp8_dial = (
            next(iter(fp8_dialects))
            if len(fp8_dialects) == 1
            else ("mixed" if len(fp8_dialects) > 1 else ("comfy_scaled" if has_scaled_fp8_marker else "unscaled"))
        )
        fp8_gran = (
            next(iter(fp8_grans))
            if len(fp8_grans) == 1
            else ("mixed" if len(fp8_grans) > 1 else "unscaled")
        )
        is_unscaled_only = (fp8_dial == "unscaled") and (fp8_gran == "unscaled") and not has_scaled_fp8_marker
        if is_unscaled_only:
            fmt = "fp8_e5m2" if (fp8_e5m2_layers > 0 and fp8_e4m3_layers == 0) else "fp8_e4m3fn"
        else:
            fmt = "fp8_e4m3fn_scaled"
        return QuantizedCheckpointInfo(
            format=fmt,
            backend="fp8",
            dialect=fp8_dial,
            granularity=fp8_gran,
            source_path=rdr.source_path,
            shard_paths=shards_tup,
            num_shards=rdr.num_shards,
            num_tensors=len(tmap),
            num_quantized_layers=fp8_layers,
            family=fam,
            layout_dialect=l_dial,
            config=dict(rdr.config) if rdr.config is not None else None,
            metadata=clean_meta,
        )

    dom_dt = float_dtypes.most_common(1)[0][0] if float_dtypes else torch.bfloat16
    dt_name = {
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
        torch.float32: "float32",
        torch.float64: "float64",
    }.get(dom_dt, str(dom_dt).replace("torch.", ""))
    return QuantizedCheckpointInfo(
        format="float",
        backend="float",
        dialect=dt_name,
        granularity="none",
        source_path=rdr.source_path,
        shard_paths=shards_tup,
        num_shards=rdr.num_shards,
        num_tensors=len(tmap),
        num_quantized_layers=0,
        family=fam,
        layout_dialect=l_dial,
        config=dict(rdr.config) if rdr.config is not None else None,
        metadata=clean_meta,
    )


def detect_quantized_checkpoint(
    source: Union[
        str,
        os.PathLike[str],
        Sequence[Union[str, os.PathLike[str]]],
        RayGGUFReader,
        RaySafetensorsReader,
    ],
) -> QuantizedCheckpointInfo:
    """Header-only (`< 5 ms`, `0 B` weight bytes read) checkpoint format detector across:
      - `.gguf` (`v2`/`v3`, detected by 4-byte `b"GGUF"` magic or `.gguf` extension) -> `format="gguf"`
      - `.comfy_quant` / `_quantization_metadata` `INT8 ConvRot` `.safetensors` -> `format="int8_convrot"`
      - Unscaled `F8_E4M3` / `F8_E5M2` `.safetensors` -> `format="fp8_e4m3fn"` / `"fp8_e5m2"`
      - Scaled `FP8` `.safetensors` (`comfy_scaled`, `comfy_kitchen`, `128x128` `blockwise`) -> `format="fp8_e4m3fn_scaled"`
      - Standard `BF16` / `FP16` / `FP32` `.safetensors` -> `format="float"`
    """
    if isinstance(source, RayGGUFReader):
        return _inspect_gguf_reader_info(source)
    if isinstance(source, RaySafetensorsReader):
        return _inspect_safetensors_reader_info(source)

    kind, shards, _idx_p, comp_cfg, _idx_meta = discover_checkpoint_target(source)
    if kind == "gguf":
        with open_gguf(shards[0]) as g_rdr:
            return _inspect_gguf_reader_info(g_rdr, companion_config=comp_cfg)

    target_arg: Any = source if isinstance(source, (str, os.PathLike)) else shards
    with RaySafetensorsReader(target_arg, max_open_shards=2, inline_u8_suffix=".comfy_quant") as st_rdr:
        return _inspect_safetensors_reader_info(st_rdr)


# ==============================================================================
# 2. Pure-PyTorch `Q8_0` GGUF Block Compressor (`34 B` / `32` Elements, `0` 3rd-Party Deps)
# ==============================================================================


def quantize_gguf_q8_0(
    weight: torch.Tensor,
    *,
    name: str = "",
    device: Optional[Union[str, torch.device]] = None,
) -> GGUFCompressedTensor:
    """Compresses a `>= 2D` floating-point weight tensor (`cols % 32 == 0`) into exact GGML `Q8_0` blocks
    (`2 B` IEEE-754 `float16` scale `d` + `32 x int8` quants = `34 B` per `32` elements) on GPU or CPU."""
    if weight.ndim < 2:
        raise ValueError(f"quantize_gguf_q8_0 expects a >= 2D weight tensor, got shape {tuple(weight.shape)}")
    orig_shape = tuple(int(d) for d in weight.shape)
    cols = orig_shape[-1]
    if cols % 32 != 0:
        raise ValueError(f"quantize_gguf_q8_0 requires innermost dim divisible by 32, got {cols}")
    rows = 1
    for d in orig_shape[:-1]:
        rows *= d

    q_dev = torch.device(device) if device is not None else weight.device
    w_f32 = weight.detach().to(device=q_dev, dtype=torch.float32).reshape(-1, 32)
    amax = w_f32.abs().amax(dim=1, keepdim=True)
    d_f16 = (amax * (1.0 / 127.0)).to(dtype=torch.float16)
    d_rec = d_f16.to(dtype=torch.float32)
    inv_d = torch.where(d_rec > 0.0, 1.0 / d_rec, torch.zeros_like(d_rec))
    qs_i8 = torch.clamp(torch.round(w_f32 * inv_d), -127.0, 127.0).to(dtype=torch.int8)

    d_u8 = d_f16.contiguous().view(torch.uint8)  # [num_blocks, 2] (LE on x86_64 / aarch64)
    qs_u8 = qs_i8.contiguous().view(torch.uint8)  # [num_blocks, 32]
    packed_2d = torch.cat([d_u8, qs_u8], dim=1).contiguous().reshape(rows, (cols // 32) * 34)
    return GGUFCompressedTensor(
        name=str(name),
        qweight=packed_2d,
        qtype=GGMLQuantizationType.Q8_0,
        shape=orig_shape,
    )


# ==============================================================================
# 3. Unified Zero-Merge LoRA API (`attach_lora`, `detach_lora`, `set_lora_*`)
# ==============================================================================


def _sync_active_lora_aliases(model: nn.Module, last_act: Optional[ActiveLoRA]) -> None:
    reg = getattr(model, "_gguf_active_loras", None)
    if reg:
        model._convrot_active_loras = reg  # type: ignore[attr-defined]
        model._fp8_active_loras = reg  # type: ignore[attr-defined]
        model._quant_active_loras = reg  # type: ignore[attr-defined]
        eff_last = last_act if last_act is not None else next(reversed(reg.values()))
        model._gguf_active_lora = eff_last  # type: ignore[attr-defined]
        model._convrot_active_lora = eff_last  # type: ignore[attr-defined]
        model._fp8_active_lora = eff_last  # type: ignore[attr-defined]
        model._quant_active_lora = eff_last  # type: ignore[attr-defined]
    else:
        for attr_n in (
            "_gguf_active_loras",
            "_gguf_active_lora",
            "_convrot_active_loras",
            "_convrot_active_lora",
            "_fp8_active_loras",
            "_fp8_active_lora",
            "_quant_active_loras",
            "_quant_active_lora",
        ):
            if hasattr(model, attr_n):
                delattr(model, attr_n)


def attach_lora(
    model: nn.Module,
    lora_source: Union[
        str,
        os.PathLike[str],
        Mapping[str, torch.Tensor],
        Sequence[Union[str, os.PathLike[str], Mapping[str, torch.Tensor]]],
    ],
    *,
    strength: Union[float, Sequence[float]] = 1.0,
    adapter_name: Optional[Union[str, Sequence[str]]] = None,
    key_map: Optional[Mapping[str, str]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    adaln_t_table: Optional[Union[str, os.PathLike[str], torch.Tensor]] = None,
    swap_swiglu_halves: Optional[bool] = None,
    append: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Union[ActiveLoRA, List[ActiveLoRA]]:
    """Attaches one or more zero-merge `BF16`/`FP16` LoRA adapters (`.safetensors`, sharded `.index.json`,
    `.gguf`, or `state_dict` `Mapping`) onto ANY `GGUF`, `INT8 ConvRot`, `FP8`, `Diffusers`, `ComfyUI`,
    or standalone `torch.nn.Module` (`nn.Linear`) model with **`0.000 MiB` (`0 B`) VRAM detach residue**."""
    is_multi = not isinstance(lora_source, (str, bytes, os.PathLike, Mapping)) and isinstance(lora_source, Sequence)
    if not is_multi:
        if isinstance(strength, Sequence) and not isinstance(strength, (str, bytes)):
            raise TypeError("Scalar `lora_source` expects a float `strength`, not a sequence.")
        eff_name = str(adapter_name) if isinstance(adapter_name, str) and adapter_name else "default"
        act = attach_gguf_lora(
            model,
            lora_source,  # type: ignore[arg-type]
            strength=float(strength),  # type: ignore[arg-type]
            adapter_name=eff_name,
            key_map=key_map,
            metadata=metadata,
            adaln_t_table=adaln_t_table,
            swap_swiglu_halves=swap_swiglu_halves,
            append=append,
            device=device,
            dtype=dtype,
        )
        _sync_active_lora_aliases(model, act)
        return act

    sources_list = list(lora_source)  # type: ignore[arg-type]
    if not sources_list:
        return []
    if isinstance(strength, (int, float)):
        strengths_list = [float(strength)] * len(sources_list)
    else:
        strengths_list = [float(s) for s in strength]
        if len(strengths_list) != len(sources_list):
            raise ValueError(
                f"`strength` length ({len(strengths_list)}) != `lora_source` length ({len(sources_list)})"
            )
    if adapter_name is None:
        names_list = ["default" if idx == 0 and not append else f"lora_{idx}" for idx in range(len(sources_list))]
    elif isinstance(adapter_name, str):
        names_list = [adapter_name if len(sources_list) == 1 else f"{adapter_name}_{idx}" for idx in range(len(sources_list))]
    else:
        names_list = [str(n) for n in adapter_name]
        if len(names_list) != len(sources_list):
            raise ValueError(
                f"`adapter_name` length ({len(names_list)}) != `lora_source` length ({len(sources_list)})"
            )

    attached: List[ActiveLoRA] = []
    for idx, (src_i, str_i, name_i) in enumerate(zip(sources_list, strengths_list, names_list)):
        act_i = attach_gguf_lora(
            model,
            src_i,
            strength=str_i,
            adapter_name=name_i,
            key_map=key_map,
            metadata=metadata if idx == 0 else None,
            adaln_t_table=adaln_t_table if idx == 0 else None,
            swap_swiglu_halves=swap_swiglu_halves,
            append=(append or idx > 0),
            device=device,
            dtype=dtype,
        )
        attached.append(act_i)
    _sync_active_lora_aliases(model, attached[-1])
    return attached


def detach_lora(
    model: Optional[nn.Module],
    adapter_name: Optional[str] = None,
) -> int:
    """Detaches active LoRA side-branches, `nn.Linear` forward hooks, and `adaLN` tables with `0 B` VRAM residue."""
    if model is None:
        return 0
    count = detach_gguf_lora(model, adapter_name=adapter_name)
    _sync_active_lora_aliases(model, None)
    return count


def set_lora_strength(
    model: nn.Module,
    strength: float,
    adapter_name: Optional[str] = None,
) -> None:
    """Rescales an attached LoRA adapter (`Ray*Linear` side-branches, `nn.Linear` hooks, `adaLN` curves, & `.diff`s) in-place."""
    set_gguf_lora_strength(model, strength, adapter_name=adapter_name)


def set_lora_timestep(
    model: nn.Module,
    timesteps: Optional[Union[float, int, torch.Tensor]],
    adapter_name: Optional[str] = None,
) -> None:
    """Updates the active continuous diffusion timestep `t in [0, 1]` for `adaln_t_table` curve LoRAs (`pi-H3`)."""
    set_gguf_lora_timestep(model, timesteps, adapter_name=adapter_name)


# ==============================================================================
# 4. Unified One-Call Checkpoint Loader (`load_quantized_dit`)
# ==============================================================================


def _resolve_load_args(
    checkpoint_or_model: Any,
    model: Any,
) -> Tuple[Any, Any]:
    if isinstance(checkpoint_or_model, nn.Module):
        if model is None or isinstance(model, nn.Module):
            raise ValueError(
                "When the first argument to `load_quantized_dit` is an `nn.Module`, the second argument must be "
                "the checkpoint path, directory, shard list, or reader."
            )
        return model, checkpoint_or_model
    if model is None:
        raise ValueError(
            "`load_quantized_dit` requires `model` (an `nn.Module` on `meta`/CPU/GPU or a `Callable` model class/builder)."
        )
    return checkpoint_or_model, model


def _normalize_load_format_override(fmt: str) -> str:
    f = fmt.strip().lower()
    if f in ("", "auto"):
        return "auto"
    if f in ("gguf", "ggml"):
        return "gguf"
    if f in ("int8_convrot", "convrot", "int8_tensorwise", "int8", "comfy_quant"):
        return "convrot"
    if f in (
        "fp8",
        "fp8_e4m3fn",
        "fp8_e4m3fn_scaled",
        "fp8_scaled",
        "fp8_unscaled",
        "fp8_blockwise",
        "fp8_comfy_kitchen",
        "fp8_e5m2",
        "comfy_scaled",
        "comfy_kitchen",
        "blockwise",
        "unscaled",
    ):
        return "fp8"
    if f in ("float", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"):
        return "float"
    raise ValueError(f"Unsupported checkpoint `format` override {fmt!r}")


def _maybe_install_attention(
    dit: nn.Module,
    *,
    install_attention: Union[bool, str],
    family: Optional[str],
    detected_family: str,
    preset: str,
    adaptive_heads: bool,
    engine: Optional[Any],
    scheduler: Optional[Any],
    dense_blocks: Optional[Iterable[int]],
    attention_kwargs: Optional[Mapping[str, Any]],
) -> bool:
    mode = install_attention.strip().lower() if isinstance(install_attention, str) else bool(install_attention)
    if mode is False or mode in ("false", "0", "none", "off"):
        return False
    if mode not in (True, "true", "1", "on", "auto"):
        raise ValueError(f"`install_attention` must be True, False, or 'auto', got {install_attention!r}")

    eff_fam = (family or detected_family or "").strip().lower()
    if mode == "auto" and (not eff_fam or eff_fam == "custom" or eff_fam not in _FAMILY_INSTALLERS):
        return False

    try:
        install_dit_attention(
            dit,
            family=eff_fam if eff_fam and eff_fam != "custom" else family,
            preset=preset,
            adaptive_heads=adaptive_heads,
            engine=engine,
            scheduler=scheduler,
            dense_blocks=dense_blocks,
            **(dict(attention_kwargs) if attention_kwargs else {}),
        )
        return True
    except ValueError:
        if mode == "auto":
            return False
        raise


def load_quantized_dit(
    checkpoint_or_model: Union[
        str,
        os.PathLike[str],
        Sequence[Union[str, os.PathLike[str]]],
        RayGGUFReader,
        RayConvRotSafetensorsReader,
        RayFP8SafetensorsReader,
        nn.Module,
    ],
    model: Optional[
        Union[
            nn.Module,
            Callable[..., nn.Module],
            str,
            os.PathLike[str],
            Sequence[Union[str, os.PathLike[str]]],
            RayGGUFReader,
            RayConvRotSafetensorsReader,
            RayFP8SafetensorsReader,
        ]
    ] = None,
    *,
    format: str = "auto",
    config: Optional[Mapping[str, Any]] = None,
    family: Optional[str] = None,
    direction: str = "auto",
    device: Union[str, torch.device] = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_mode: str = "auto",
    cache_quantized_weight: bool = False,
    keep_fp32: bool = True,
    keep_fp32_patterns: Sequence[str] = (),
    preserve_checkpoint_fp32: bool = True,
    split_hints: Optional[Mapping[str, Sequence[int]]] = None,
    swap_minimax_swiglu: bool = True,
    swap_final_adaln_halves: Optional[bool] = None,
    require_256_multiple: bool = True,
    bind_qkv_hooks: bool = True,
    bind_ffn_hooks: bool = True,
    wrap_ffn_forward: bool = True,
    stage_c_fp8_to_out: bool = True,
    install_attention: Union[bool, str] = "auto",
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    dense_blocks: Optional[Sequence[int]] = None,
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
    quantize_on_load: Optional[str] = None,
    strict: bool = False,
    return_report: bool = False,
) -> Union[nn.Module, Tuple[nn.Module, QuantizedLoadReport]]:
    """Universal header-auto-detected loader for `.gguf`, `.comfy_quant` `INT8 ConvRot`, `fp8_e4m3fn`,
    `fp8_e4m3fn_scaled` (`comfy_scaled`, `comfy_kitchen`, `128x128` `blockwise`), and float `.safetensors`:

      1. Accepts either `(checkpoint, model_or_builder)` or `(model_instance, checkpoint)` argument order.
      2. Instantiates `Callable` classes/builders on `torch.device("meta")` (`0 B` host RAM spike), merging
         any companion `config.json` / embedded GGUF metadata with explicit `config=...`.
      3. Auto-detects the checkpoint format strictly from file headers (`< 5 ms`, `0 B` weight reads) and streams
         tensors directly from `mmap` into `RayGGUFLinear`, `RayConvRotLinear`, `RayFP8Linear`, & `RayFP32Linear`
         with bidirectional `ComfyUI <-> Diffusers` zero-dequantization QKV/SwiGLU slicing & concatenation.
      4. Works identically across all 12 `Diffusers` & `ComfyUI` DiT families (`install_attention="auto"` wires
         Ray Attention automatically) AND standalone arbitrary `torch.nn.Module` models (`install_attention="auto"`
         cleanly skips DiT-only attention patchers while still mounting quantized linears, shared QKV/FFN hooks,
         zero-merge LoRAs, and async block prefetchers).
    """
    src_arg, dit_arg = _resolve_load_args(checkpoint_or_model, model)
    info = detect_quantized_checkpoint(src_arg)
    fmt_override = _normalize_load_format_override(format)
    backend = info.backend if fmt_override == "auto" else fmt_override

    eff_fam_arg: Optional[str] = family
    if eff_fam_arg is None and info.family == "custom":
        eff_fam_arg = None

    # Resolve single-file path when a directory containing a `.gguf` was passed
    resolved_src: Any = src_arg
    if backend == "gguf" and not isinstance(src_arg, RayGGUFReader):
        resolved_src = info.shard_paths[0]
    elif backend in ("convrot", "fp8", "float") and not isinstance(
        src_arg, (str, os.PathLike, RayConvRotSafetensorsReader, RayFP8SafetensorsReader)
    ):
        # Sequence of shard files -> pass parent dir or first shard index
        resolved_src = info.source_path

    if backend == "gguf":
        eff_vram_gib = vram_budget_gib
        if eff_vram_gib is None and vram_budget_bytes is not None:
            eff_vram_gib = float(vram_budget_bytes) / float(1024**3)

        # Merge companion `config.json` + explicit `config` when instantiating a `Callable` builder on `meta`
        dit_for_gguf: Any = dit_arg
        if callable(dit_arg) and not isinstance(dit_arg, nn.Module) and (config is not None or info.config is not None):
            merged_cfg = dict(info.config or {})
            if config is not None:
                merged_cfg.update(config)
            from ._safetensors import instantiate_model_on_meta

            dit_for_gguf = instantiate_model_on_meta(dit_arg, merged_cfg)

        dit_out, g_rep = load_gguf_dit(
            resolved_src,
            dit_for_gguf,
            family=eff_fam_arg,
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
            install_attention=False,
            bind_qkv_hooks=bind_qkv_hooks,
            lora_paths=None,
            vram_budget_gib=eff_vram_gib,
            num_resident_blocks=num_resident_blocks,
            return_report=True,
        )
        assert isinstance(g_rep, GGUFMountReport)
        n_loras = 0
        if lora_paths is not None:
            res_l = attach_lora(
                dit_out,
                lora_paths,
                strength=lora_strengths,
                adaln_t_table=adaln_t_table_path,
                device=device,
                dtype=compute_dtype,
            )
            n_loras = len(res_l) if isinstance(res_l, list) else 1

        pref_g = getattr(dit_out, "_ray_gguf_prefetcher", None)
        if pref_g is not None:
            dit_out._ray_quant_prefetcher = pref_g  # type: ignore[attr-defined]

        attn_ok = _maybe_install_attention(
            dit_out,
            install_attention=install_attention,
            family=family,
            detected_family=(info.family if info.family == "custom" else g_rep.family),
            preset=preset,
            adaptive_heads=adaptive_heads,
            engine=engine,
            scheduler=scheduler,
            dense_blocks=dense_blocks,
            attention_kwargs=attention_kwargs,
        )
        u_rep = QuantizedLoadReport(
            format="gguf",
            backend="gguf",
            dialect=info.dialect,
            granularity=info.granularity,
            family=(info.family if info.family == "custom" and family is None else g_rep.family),
            direction=g_rep.direction,
            num_shards=1,
            mounted_quant_linears=g_rep.mounted_linears,
            mounted_fp32_linears=0,
            mounted_dense_linears=0,
            mounted_tensors=g_rep.mounted_parameters,
            zero_dequant_splits=g_rep.zero_dequant_splits,
            zero_dequant_swaps=int(getattr(g_rep, "zero_dequant_swaps", 0) or 0),
            zero_dequant_concats=int(getattr(g_rep, "zero_dequant_concats", 0) or 0),
            resident_blocks=int(getattr(pref_g, "num_resident_blocks", 0) or 0),
            offloaded_blocks=int(getattr(pref_g, "num_offloaded_blocks", 0) or 0),
            pinned_cpu_bytes=int(getattr(pref_g, "cpu_pinned_bytes", 0) or 0),
            staging_vram_bytes=int(getattr(pref_g, "vram_staging_bytes", 0) or 0),
            attention_installed=attn_ok,
            attached_loras=n_loras,
            missing_keys=list(g_rep.missing_keys),
            unexpected_keys=list(g_rep.unexpected_keys),
            backend_report=g_rep,
        )

    elif backend == "convrot":
        dit_out, c_rep = load_convrot_dit(
            resolved_src,
            dit_arg,
            config=config,
            family=eff_fam_arg,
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
            bind_qkv_hooks=bind_qkv_hooks,
            bind_ffn_hooks=bind_ffn_hooks,
            wrap_ffn_forward=wrap_ffn_forward,
            lora_paths=lora_paths,
            lora_strengths=lora_strengths,
            adaln_t_table_path=adaln_t_table_path,
            vram_budget_bytes=vram_budget_bytes,
            vram_budget_gib=vram_budget_gib,
            num_resident_blocks=num_resident_blocks,
            install_attention=False,
            return_report=True,
        )
        assert isinstance(c_rep, ConvRotMountReport)
        _sync_active_lora_aliases(dit_out, None)
        pref_c = getattr(dit_out, "_ray_convrot_prefetcher", None)
        if pref_c is not None:
            dit_out._ray_quant_prefetcher = pref_c  # type: ignore[attr-defined]

        attn_ok = _maybe_install_attention(
            dit_out,
            install_attention=install_attention,
            family=family,
            detected_family=(info.family if info.family == "custom" else c_rep.family),
            preset=preset,
            adaptive_heads=adaptive_heads,
            engine=engine,
            scheduler=scheduler,
            dense_blocks=dense_blocks,
            attention_kwargs=attention_kwargs,
        )
        active_reg = getattr(dit_out, "_quant_active_loras", None)
        u_rep = QuantizedLoadReport(
            format="int8_convrot",
            backend="convrot",
            dialect=info.dialect,
            granularity=info.granularity,
            family=(info.family if info.family == "custom" and family is None else c_rep.family),
            direction=c_rep.direction,
            num_shards=c_rep.num_shards,
            mounted_quant_linears=c_rep.mounted_convrot_linears,
            mounted_fp32_linears=c_rep.mounted_fp32_linears,
            mounted_dense_linears=c_rep.mounted_dense_linears,
            mounted_tensors=c_rep.mounted_parameters,
            zero_dequant_splits=c_rep.zero_dequant_splits,
            zero_dequant_swaps=c_rep.zero_dequant_swaps,
            zero_dequant_concats=c_rep.zero_dequant_concats,
            resident_blocks=int(getattr(pref_c, "num_resident_blocks", 0) or 0),
            offloaded_blocks=int(getattr(pref_c, "num_offloaded_blocks", 0) or 0),
            pinned_cpu_bytes=int(getattr(pref_c, "cpu_pinned_bytes", 0) or 0),
            staging_vram_bytes=int(getattr(pref_c, "vram_staging_bytes", 0) or 0),
            attention_installed=attn_ok,
            attached_loras=len(active_reg) if active_reg else 0,
            missing_keys=list(c_rep.missing_keys),
            unexpected_keys=list(c_rep.unexpected_keys),
            backend_report=c_rep,
        )

    else:
        # `backend in ("fp8", "float")`: streams all 4 wild FP8 dialects AND float checkpoints!
        dit_out, f_rep = load_fp8_dit(
            resolved_src,
            dit_arg,
            family=eff_fam_arg,
            direction=direction,
            device=device,
            compute_dtype=compute_dtype,
            keep_fp32=keep_fp32,
            keep_fp32_patterns=keep_fp32_patterns,
            preserve_checkpoint_fp32=preserve_checkpoint_fp32,
            split_hints=split_hints,
            swap_minimax_swiglu=swap_minimax_swiglu,
            swap_final_adaln_halves=swap_final_adaln_halves,
            config=config,
            install_attention=False,
            bind_qkv_hooks=(bind_qkv_hooks and backend == "fp8"),
            bind_ffn_hooks=(bind_ffn_hooks and backend == "fp8"),
            wrap_ffn_forward=wrap_ffn_forward,
            stage_c_fp8_to_out=stage_c_fp8_to_out,
            lora_paths=(lora_paths if quantize_on_load is None else None),
            lora_strengths=lora_strengths,
            adaln_t_table_path=adaln_t_table_path,
            vram_budget_bytes=(vram_budget_bytes if quantize_on_load is None else None),
            vram_budget_gib=(vram_budget_gib if quantize_on_load is None else None),
            num_resident_blocks=(num_resident_blocks if quantize_on_load is None else None),
            strict=strict,
            return_report=True,
        )
        assert isinstance(f_rep, FP8MountReport)

        eff_fmt = info.format
        eff_backend = backend
        eff_dialect = info.dialect if backend == "float" else f_rep.checkpoint_dialect
        eff_gran = info.granularity

        if quantize_on_load is not None:
            quantize_dit(
                dit_out,
                format=quantize_on_load,
                device=device,
                compute_dtype=compute_dtype,
                keep_fp32=keep_fp32,
                keep_fp32_patterns=keep_fp32_patterns,
                bind_qkv_hooks=bind_qkv_hooks,
                bind_ffn_hooks=bind_ffn_hooks,
                wrap_ffn_forward=wrap_ffn_forward,
                install_attention=False,
            )
            eff_fmt = getattr(dit_out, "_ray_quant_format", quantize_on_load)
            eff_backend = getattr(dit_out, "_ray_quant_backend", eff_backend)
            eff_dialect = getattr(dit_out, "_ray_quant_dialect", eff_dialect)
            eff_gran = getattr(dit_out, "_ray_quant_granularity", eff_gran)
            if lora_paths is not None:
                attach_lora(
                    dit_out,
                    lora_paths,
                    strength=lora_strengths,
                    adaln_t_table=adaln_t_table_path,
                    device=device,
                    dtype=compute_dtype,
                )

        _sync_active_lora_aliases(dit_out, None)
        pref_f = getattr(dit_out, "_ray_fp8_prefetcher", None)
        if pref_f is not None:
            dit_out._ray_quant_prefetcher = pref_f  # type: ignore[attr-defined]

        attn_ok = _maybe_install_attention(
            dit_out,
            install_attention=install_attention,
            family=family,
            detected_family=(info.family if info.family == "custom" else f_rep.family),
            preset=preset,
            adaptive_heads=adaptive_heads,
            engine=engine,
            scheduler=scheduler,
            dense_blocks=dense_blocks,
            attention_kwargs=attention_kwargs,
        )
        active_reg = getattr(dit_out, "_quant_active_loras", None)
        u_rep = QuantizedLoadReport(
            format=eff_fmt,
            backend=eff_backend,
            dialect=eff_dialect,
            granularity=eff_gran,
            family=(info.family if info.family == "custom" and family is None else f_rep.family),
            direction=f_rep.direction,
            num_shards=f_rep.num_shards,
            mounted_quant_linears=f_rep.mounted_fp8_linears,
            mounted_fp32_linears=f_rep.mounted_fp32_linears,
            mounted_dense_linears=f_rep.mounted_dense_linears,
            mounted_tensors=f_rep.mounted_parameters,
            zero_dequant_splits=f_rep.zero_dequant_splits,
            zero_dequant_swaps=f_rep.zero_dequant_swaps,
            zero_dequant_concats=f_rep.zero_dequant_concats,
            resident_blocks=f_rep.resident_blocks,
            offloaded_blocks=f_rep.offloaded_blocks,
            pinned_cpu_bytes=f_rep.pinned_cpu_bytes,
            staging_vram_bytes=f_rep.staging_vram_bytes,
            attention_installed=attn_ok,
            attached_loras=len(active_reg) if active_reg else 0,
            missing_keys=list(f_rep.missing_keys),
            unexpected_keys=list(f_rep.unexpected_keys),
            backend_report=f_rep,
        )

    dit_out._ray_quant_format = u_rep.format  # type: ignore[attr-defined]
    dit_out._ray_quant_backend = u_rep.backend  # type: ignore[attr-defined]
    dit_out._ray_quant_dialect = u_rep.dialect  # type: ignore[attr-defined]
    dit_out._ray_quant_granularity = u_rep.granularity  # type: ignore[attr-defined]
    dit_out._ray_quant_family = u_rep.family  # type: ignore[attr-defined]
    dit_out._ray_quant_report = u_rep  # type: ignore[attr-defined]
    dit_out.eval()
    if return_report:
        return dit_out, u_rep
    return dit_out


# ==============================================================================
# 5. Unified In-Place & Streaming Checkpoint Quantizer (`quantize_dit`)
# ==============================================================================


def _resolve_target_quant_spec(
    format_str: str,
    output_path: Optional[Union[str, os.PathLike[str]]],
    *,
    dialect: Optional[str],
    granularity: Optional[str],
    fp8_dtype: Optional[torch.dtype],
    convrot: Optional[bool],
    gguf_qtype: Optional[str],
) -> Tuple[str, str, str, torch.dtype, bool, str]:
    """Normalizes `(format, output_path, ...)` into `(canonical_format, backend, dialect, granularity_or_qtype, fp8_dt, use_convrot)`."""
    raw = (format_str or "auto").strip().lower()
    if raw == "auto":
        if output_path is not None:
            out_l = os.fspath(output_path).lower()
            if out_l.endswith(".gguf"):
                raw = "gguf"
            elif "convrot" in out_l:
                raw = "int8_convrot"
            elif "int8" in out_l:
                raw = "int8_tensorwise"
            elif "blockwise" in out_l or "128x128" in out_l:
                raw = "fp8_blockwise"
            elif "comfy_kitchen" in out_l or "kitchen" in out_l:
                raw = "fp8_comfy_kitchen"
            elif out_l.endswith("_fp8_e4m3fn.safetensors") or ("unscaled" in out_l and "fp8" in out_l):
                raw = "fp8_e4m3fn"
            elif "e5m2" in out_l:
                raw = "fp8_e5m2"
            else:
                raw = "fp8_e4m3fn_scaled"
        else:
            raw = "fp8_e4m3fn_scaled"

    if raw in ("gguf", "gguf_q8_0", "q8_0", "gguf_bf16", "gguf_f16", "gguf_f32"):
        qt_tag = (
            gguf_qtype.strip().upper()
            if gguf_qtype
            else {
                "gguf": "Q8_0",
                "gguf_q8_0": "Q8_0",
                "q8_0": "Q8_0",
                "gguf_bf16": "BF16",
                "gguf_f16": "F16",
                "gguf_f32": "F32",
            }[raw]
        )
        return "gguf", "gguf", qt_tag, torch.float8_e4m3fn, False, qt_tag

    if raw in ("int8_convrot", "convrot"):
        use_cr = True if convrot is None else bool(convrot)
        return (
            "int8_convrot",
            "convrot",
            "convrot" if use_cr else "int8_tensorwise",
            torch.float8_e4m3fn,
            use_cr,
            granularity or "channelwise",
        )

    if raw in ("int8_tensorwise", "int8"):
        use_cr = False if convrot is None else bool(convrot)
        return (
            "int8_convrot",
            "convrot",
            "convrot" if use_cr else "int8_tensorwise",
            torch.float8_e4m3fn,
            use_cr,
            granularity or "channelwise",
        )

    if raw in ("fp8_e4m3fn", "fp8_unscaled", "unscaled"):
        eff_dt = fp8_dtype or torch.float8_e4m3fn
        return (
            "fp8_e5m2" if eff_dt == torch.float8_e5m2 else "fp8_e4m3fn",
            "fp8",
            dialect or "unscaled",
            eff_dt,
            False,
            granularity or "unscaled",
        )

    if raw in ("fp8_e4m3fn_scaled", "fp8_scaled", "comfy_scaled", "fp8"):
        eff_dt = fp8_dtype or torch.float8_e4m3fn
        eff_dial = dialect or "comfy_scaled"
        default_gran = (
            "unscaled"
            if eff_dial == "unscaled"
            else ("blockwise" if eff_dial == "blockwise" else "channelwise")
        )
        eff_gran = granularity or default_gran
        canon = "fp8_e4m3fn" if (eff_dial == "unscaled" and eff_gran == "unscaled") else "fp8_e4m3fn_scaled"
        return canon, "fp8", eff_dial, eff_dt, False, eff_gran

    if raw in ("fp8_blockwise", "blockwise"):
        eff_dt = fp8_dtype or torch.float8_e4m3fn
        return "fp8_e4m3fn_scaled", "fp8", dialect or "blockwise", eff_dt, False, granularity or "blockwise"

    if raw in ("fp8_comfy_kitchen", "comfy_kitchen"):
        eff_dt = fp8_dtype or torch.float8_e4m3fn
        return "fp8_e4m3fn_scaled", "fp8", dialect or "comfy_kitchen", eff_dt, False, granularity or "tensorwise"

    if raw == "fp8_e5m2":
        eff_dial = dialect or "unscaled"
        eff_gran = granularity or ("unscaled" if eff_dial == "unscaled" else "channelwise")
        canon = "fp8_e5m2" if eff_dial == "unscaled" else "fp8_e4m3fn_scaled"
        return canon, "fp8", eff_dial, torch.float8_e5m2, False, eff_gran

    raise ValueError(
        f"Unsupported quantization `format` {format_str!r}; expected one of {QUANTIZE_TARGET_FORMATS}"
    )


def _iter_checkpoint_tensors_streaming(
    source_path: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
    *,
    stream_device: Union[str, torch.device] = "cpu",
) -> Tuple[Optional[Dict[str, Any]], Dict[str, str], Iterable[Tuple[str, torch.Tensor]]]:
    """Streams logical `(name, tensor)` pairs one tensor at a time from `.gguf` or `.safetensors`/`.index.json`/dir."""
    info = detect_quantized_checkpoint(source_path)
    dev = torch.device(stream_device)

    if info.backend == "gguf":
        gguf_file = info.shard_paths[0]

        def _gen_gguf() -> Iterable[Tuple[str, torch.Tensor]]:
            with open_gguf(gguf_file) as rdr:
                for ti in rdr.tensors:
                    loaded = rdr.load_gguf_parameter(ti, device=dev, compute_dtype=torch.bfloat16)
                    if isinstance(loaded, GGUFCompressedTensor):
                        yield ti.orig_name, loaded.unpack(torch.bfloat16)
                    else:
                        yield ti.orig_name, loaded

        return info.config, dict(info.metadata), _gen_gguf()

    if info.backend == "convrot":

        def _gen_cr() -> Iterable[Tuple[str, torch.Tensor]]:
            with open_convrot_safetensors(info.source_path) as rdr:
                for k in rdr.logical_weight_keys():
                    pfx = k[:-7] if k.endswith(".weight") else ""
                    if pfx and pfx in rdr.layer_specs:
                        lin = rdr.stream_convrot_linear(pfx, device=dev, compute_dtype=torch.bfloat16)
                        yield k, lin.unpack_weight(torch.bfloat16)
                        del lin
                    else:
                        yield k, rdr.stream_tensor(k, device="cpu")

        return info.config, dict(info.metadata), _gen_cr()

    if info.backend == "fp8":

        def _gen_fp8() -> Iterable[Tuple[str, torch.Tensor]]:
            with open_fp8_safetensors(info.source_path) as rdr:
                for k in rdr.logical_weight_keys():
                    pfx = k[:-7] if k.endswith(".weight") else ""
                    if pfx and pfx in rdr.layer_specs:
                        lin = rdr.stream_fp8_linear(pfx, device=dev, compute_dtype=torch.bfloat16)
                        yield k, lin.unpack_weight(torch.bfloat16)
                        del lin
                    else:
                        yield k, rdr.stream_tensor(k, device="cpu")

        return info.config, dict(info.metadata), _gen_fp8()

    # Pure float `.safetensors` / `.index.json` / directory
    target_arg: Any = source_path if isinstance(source_path, (str, os.PathLike)) else list(info.shard_paths)

    def _gen_float() -> Iterable[Tuple[str, torch.Tensor]]:
        with open_safetensors(target_arg) as rdr:
            for k, t_inf in rdr.tensor_map.items():
                use_dev = dev if (k.endswith(".weight") and len(t_inf.shape) == 2) else torch.device("cpu")
                yield k, rdr.stream_tensor(k, device=use_dev)

    return info.config, dict(info.metadata), _gen_float()


def _extract_linear_float_weight_and_bias(
    sub_m: nn.Module,
    *,
    target_device: torch.device,
    compute_dtype: torch.dtype,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if isinstance(sub_m, RayFP32Linear):
        return None
    if isinstance(sub_m, nn.Linear):
        w = sub_m.weight.detach()
        b = sub_m.bias.detach() if sub_m.bias is not None else None
        return w, b
    if isinstance(sub_m, (RayFP8Linear, RayConvRotLinear, RayGGUFLinear)):
        w = sub_m.unpack_weight(dtype=torch.float32).to(device=target_device)
        b_raw = getattr(sub_m, "bias", None)
        b = b_raw.detach().to(device=target_device, dtype=compute_dtype) if isinstance(b_raw, torch.Tensor) else None
        return w, b
    return None


def _quantize_module_in_place(
    model: nn.Module,
    *,
    canon_fmt: str,
    backend: str,
    eff_dialect: str,
    fp8_dt: torch.dtype,
    use_convrot: bool,
    eff_gran: str,
    block_size: Tuple[int, int],
    default_groupsize: int,
    input_scale: Optional[Union[float, torch.Tensor]],
    input_scales: Optional[Mapping[str, Union[float, torch.Tensor]]],
    quant_mode: str,
    cache_quantized_weight: bool,
    device: Optional[Union[str, torch.device]],
    compute_dtype: torch.dtype,
    keep_fp32: bool,
    keep_fp32_patterns: Sequence[str],
    skip_patterns: Optional[Sequence[str]],
    bind_qkv_hooks: bool,
    bind_ffn_hooks: bool,
    wrap_ffn_forward: bool,
    stage_c_fp8_to_out: bool,
    install_attention: Union[bool, str],
    family: Optional[str],
    preset: str,
    adaptive_heads: bool,
    engine: Optional[Any],
    scheduler: Optional[Any],
    dense_blocks: Optional[Sequence[int]],
    attention_kwargs: Optional[Mapping[str, Any]],
) -> nn.Module:
    # Unbind any previously bound quantized QKV/FFN hooks before replacing linear submodules
    unbind_all_quant_hooks(model)

    eff_skip: Tuple[str, ...]
    if skip_patterns is not None:
        eff_skip = tuple(s.lower() for s in skip_patterns)
    elif backend == "convrot":
        eff_skip = tuple(s.lower() for s in SENSITIVE_CONVROT_PATTERNS)
    else:
        eff_skip = tuple(s.lower() for s in SENSITIVE_FP8_PATTERNS)

    seen_ids: set[int] = set()
    alias_replacements: Dict[int, nn.Module] = {}

    # Collect snapshot list of `(mod_name, sub_m)` before mutating module tree
    named_mods = list(model.named_modules())
    for mod_name, sub_m in named_mods:
        if not mod_name:
            continue
        obj_id = id(sub_m)
        if obj_id in alias_replacements:
            _replace_submodule(model, mod_name, alias_replacements[obj_id])
            continue
        if obj_id in seen_ids:
            continue
        seen_ids.add(obj_id)

        if isinstance(sub_m, RayFP32Linear):
            continue
        if not isinstance(sub_m, (nn.Linear, RayFP8Linear, RayConvRotLinear, RayGGUFLinear)):
            continue

        mod_dev = (
            torch.device(device)
            if device is not None
            else (
                sub_m.weight.device
                if isinstance(sub_m, nn.Linear)
                else getattr(sub_m, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            )
        )
        low_name = mod_name.lower()
        is_fp32_keep = keep_fp32 and (
            should_keep_fp32_parameter(f"{mod_name}.weight", keep_fp32_patterns)
            or (isinstance(sub_m, nn.Linear) and sub_m.weight.dtype == torch.float32 and any(p in low_name for p in eff_skip))
        )
        is_skip = is_fp32_keep or any(pat in low_name for pat in eff_skip)

        if is_skip:
            if keep_fp32 and isinstance(sub_m, nn.Linear) and is_fp32_keep:
                new_fp32 = RayFP32Linear(
                    int(sub_m.in_features),
                    int(sub_m.out_features),
                    sub_m.weight.detach().to(device=mod_dev, dtype=torch.float32),
                    sub_m.bias.detach().to(device=mod_dev, dtype=torch.float32) if sub_m.bias is not None else None,
                    compute_dtype=compute_dtype,
                )
                _replace_submodule(model, mod_name, new_fp32)
                alias_replacements[obj_id] = new_fp32
            elif device is not None and isinstance(sub_m, nn.Linear):
                sub_m.to(device=mod_dev)
            continue

        wb = _extract_linear_float_weight_and_bias(sub_m, target_device=mod_dev, compute_dtype=compute_dtype)
        if wb is None:
            continue
        w_src, b_src = wb
        w_dev = w_src.to(device=mod_dev)
        b_dev = b_src.to(device=mod_dev) if b_src is not None else None

        new_mod: Optional[nn.Module] = None
        if backend == "fp8":
            in_sc = (
                input_scales[mod_name]
                if (input_scales is not None and mod_name in input_scales)
                else input_scale
            )
            if eff_dialect in ("unscaled", "blockwise"):
                in_sc = None
            new_mod = RayFP8Linear.from_float(
                w_dev,
                bias=b_dev,
                granularity=eff_gran,
                block_size=block_size,
                fp8_dtype=fp8_dt,
                dialect=eff_dialect,
                input_scale=in_sc,
                compute_dtype=compute_dtype,
                stage_c_fp8_fusion=stage_c_fp8_to_out,
            )
        elif backend == "convrot":
            gs_sel = _select_convrot_groupsize_for_dim(int(w_dev.shape[1]), preferred=default_groupsize) if use_convrot else 0
            if not use_convrot or gs_sel is not None:
                eff_cr = bool(use_convrot and gs_sel is not None)
                new_mod = RayConvRotLinear.from_float(
                    w_dev,
                    bias=b_dev,
                    convrot=eff_cr,
                    convrot_groupsize=int(gs_sel or 256),
                    compute_dtype=compute_dtype,
                )
        elif backend == "gguf":
            cols = int(w_dev.shape[1])
            if eff_dialect == "Q8_0" and cols % 32 == 0:
                comp = quantize_gguf_q8_0(w_dev, name=f"{mod_name}.weight", device=mod_dev)
                new_mod = RayGGUFLinear.from_compressed(
                    comp,
                    bias=b_dev.to(dtype=compute_dtype) if b_dev is not None else None,
                    compute_dtype=compute_dtype,
                    quant_mode=quant_mode,
                    cache_quantized_weight=cache_quantized_weight,
                )
            elif eff_dialect in ("BF16", "F16", "F32"):
                plain_dt = {
                    "BF16": torch.bfloat16,
                    "F16": torch.float16,
                    "F32": torch.float32,
                }[eff_dialect]
                new_lin = nn.Linear(cols, int(w_dev.shape[0]), bias=(b_dev is not None), device=mod_dev, dtype=plain_dt)
                with torch.no_grad():
                    new_lin.weight.copy_(w_dev.to(dtype=plain_dt))
                    if b_dev is not None and new_lin.bias is not None:
                        new_lin.bias.copy_(b_dev.to(dtype=plain_dt))
                new_mod = new_lin

        del w_src, b_src, w_dev, b_dev
        if new_mod is not None:
            # Release original weight immediately before continuing to next layer (`0` `2x` VRAM peak!)
            if isinstance(sub_m, nn.Linear):
                sub_m._parameters["weight"] = nn.Parameter(
                    torch.empty(0, dtype=compute_dtype, device="meta"), requires_grad=False
                )
            _replace_submodule(model, mod_name, new_mod)
            alias_replacements[obj_id] = new_mod

    if device is not None:
        tgt_dev = torch.device(device)
        for sub_m in model.modules():
            for p_k, p_v in list(sub_m._parameters.items()):
                if p_v is not None and not p_v.is_meta and p_v.device != tgt_dev:
                    sub_m._parameters[p_k] = nn.Parameter(p_v.to(device=tgt_dev), requires_grad=p_v.requires_grad)
            for b_k, b_v in list(sub_m._buffers.items()):
                if b_v is not None and not b_v.is_meta and b_v.device != tgt_dev:
                    sub_m._buffers[b_k] = b_v.to(device=tgt_dev)

    if backend == "fp8" and (bind_qkv_hooks or bind_ffn_hooks):
        bind_all_fp8_hooks(model, bind_qkv=bind_qkv_hooks, bind_ffn=bind_ffn_hooks, wrap_ffn_forward=wrap_ffn_forward)
    elif backend == "convrot" and (bind_qkv_hooks or bind_ffn_hooks):
        bind_all_convrot_hooks(model, bind_qkv=bind_qkv_hooks, bind_ffn=bind_ffn_hooks, wrap_ffn_forward=wrap_ffn_forward)
    elif backend == "gguf" and bind_qkv_hooks:
        bind_all_gguf_qkv_hooks(model)

    fam_det, _ = _classify_dit_or_custom_layout([k for k, _ in model.named_parameters()], arch_hint=family)
    _maybe_install_attention(
        model,
        install_attention=install_attention,
        family=family,
        detected_family=fam_det,
        preset=preset,
        adaptive_heads=adaptive_heads,
        engine=engine,
        scheduler=scheduler,
        dense_blocks=dense_blocks,
        attention_kwargs=attention_kwargs,
    )

    model._ray_quant_format = canon_fmt  # type: ignore[attr-defined]
    model._ray_quant_backend = backend  # type: ignore[attr-defined]
    model._ray_quant_dialect = eff_dialect  # type: ignore[attr-defined]
    model._ray_quant_granularity = eff_gran  # type: ignore[attr-defined]
    model._ray_quant_family = family or fam_det  # type: ignore[attr-defined]
    return model


def _export_gguf_checkpoint(
    source: Union[nn.Module, Mapping[str, torch.Tensor], str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
    output_path: Union[str, os.PathLike[str]],
    *,
    qtype_tag: str,
    skip_patterns: Sequence[str],
    keep_fp32_patterns: Sequence[str],
    device: Optional[Union[str, torch.device]],
    architecture: Optional[str],
    config: Optional[Mapping[str, Any]],
    metadata: Optional[Mapping[str, Any]],
) -> str:
    out_p = os.path.abspath(os.fspath(output_path))
    if out_p.endswith(os.sep) or os.path.isdir(out_p):
        out_p = os.path.join(out_p, "diffusion_pytorch_model.gguf")

    q_dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_low = tuple(s.lower() for s in skip_patterns)

    eff_cfg: Optional[Mapping[str, Any]] = config
    eff_meta: Dict[str, Any] = dict(metadata) if metadata else {}

    if isinstance(source, nn.Module):
        raw_items_list: List[Tuple[str, torch.Tensor]] = []
        handled: set[str] = set()
        seen_m: set[int] = set()
        for m_name, sub_m in source.named_modules():
            if not m_name or id(sub_m) in seen_m:
                continue
            seen_m.add(id(sub_m))
            if isinstance(sub_m, (RayFP8Linear, RayConvRotLinear, RayGGUFLinear)):
                raw_items_list.append((f"{m_name}.weight", sub_m.unpack_weight(torch.bfloat16).cpu()))
                b_t = getattr(sub_m, "bias", None)
                if isinstance(b_t, torch.Tensor):
                    raw_items_list.append((f"{m_name}.bias", b_t.detach().cpu()))
                handled.update(
                    {
                        f"{m_name}.weight",
                        f"{m_name}.qweight",
                        f"{m_name}.weight_scale",
                        f"{m_name}.input_scale",
                        f"{m_name}.bias",
                        f"{m_name}.w_row_amax",
                    }
                )
        for p_n, p_v in source.named_parameters():
            if p_n not in handled:
                raw_items_list.append((p_n, p_v.detach().cpu()))
        for b_n, b_v in source.named_buffers():
            if b_n not in handled:
                mod_p, _, loc_b = b_n.rpartition(".")
                owner = source.get_submodule(mod_p) if mod_p else source
                if loc_b in getattr(owner, "_non_persistent_buffers_set", set()):
                    continue
                raw_items_list.append((b_n, b_v.detach().cpu()))
        fam_auto, _ = _classify_dit_or_custom_layout([k for k, _ in raw_items_list], arch_hint=architecture, config=eff_cfg)
        arch_use = architecture or fam_auto
        tensor_iter: Iterable[Tuple[str, torch.Tensor]] = raw_items_list
    elif isinstance(source, Mapping):
        fam_auto, _ = _classify_dit_or_custom_layout(list(source.keys()), arch_hint=architecture, config=eff_cfg)
        arch_use = architecture or fam_auto
        tensor_iter = source.items()
    else:
        src_cfg, src_meta, stream_it = _iter_checkpoint_tensors_streaming(source, stream_device=q_dev)
        if eff_cfg is None and src_cfg is not None:
            eff_cfg = src_cfg
        for mk, mv in src_meta.items():
            eff_meta.setdefault(mk, mv)
        fam_auto_s = detect_quantized_checkpoint(source).family
        arch_use = architecture or str(src_meta.get("general.architecture", "")) or fam_auto_s
        tensor_iter = stream_it

    writer = RayGGUFWriter(out_p, architecture=arch_use, version=3, alignment=GGUF_PREFERRED_ALIGNMENT)
    if eff_cfg is not None:
        writer.add_config(eff_cfg)
    for mk, mv in eff_meta.items():
        if mk == "general.architecture":
            continue
        if isinstance(mv, (bool, int, float, str)):
            if isinstance(mv, bool):
                writer.add_bool(mk, mv)
            elif isinstance(mv, int):
                writer.add_uint32(mk, mv) if 0 <= mv <= 0xFFFFFFFF else writer.add_int64(mk, mv)
            elif isinstance(mv, float):
                writer.add_float32(mk, mv)
            else:
                writer.add_string(mk, mv)

    plain_dt_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
    }

    for k, v in tensor_iter:
        if k == "scaled_fp8" or k.endswith((".comfy_quant", ".scaled_fp8")):
            continue
        low_k = k.lower()
        keep_32 = should_keep_fp32_parameter(k, keep_fp32_patterns) or any(p in low_k for p in skip_low)
        if (
            qtype_tag == "Q8_0"
            and k.endswith(".weight")
            and v.ndim == 2
            and v.is_floating_point()
            and not keep_32
            and int(v.shape[1]) % 32 == 0
        ):
            comp = quantize_gguf_q8_0(v.to(device=q_dev), name=k, device=q_dev)
            writer.add_raw_tensor(
                k,
                comp.shape,
                GGMLQuantizationType.Q8_0,
                comp.qweight.detach().cpu().contiguous().reshape(-1),
            )
            del comp
        elif qtype_tag in plain_dt_map and k.endswith(".weight") and v.ndim == 2 and v.is_floating_point() and not keep_32:
            tgt_dt = plain_dt_map[qtype_tag]
            writer.add_tensor(k, v.detach().to(device="cpu", dtype=tgt_dt).contiguous())
        else:
            out_t = v.detach().cpu()
            if out_t.dtype == torch.float64:
                out_t = out_t.to(dtype=torch.float32)
            elif is_fp8_dtype(out_t.dtype):
                out_t = out_t.to(dtype=torch.bfloat16)
            elif keep_32 and out_t.is_floating_point() and out_t.dtype != torch.float32 and v.dtype == torch.float32:
                out_t = out_t.to(dtype=torch.float32)
            writer.add_tensor(k, out_t.contiguous())

    writer.write()
    if eff_cfg is not None:
        cfg_file = os.path.join(os.path.dirname(out_p), "config.json")
        if not os.path.exists(cfg_file):
            with open(cfg_file, "w", encoding="utf-8") as cf:
                json.dump(dict(eff_cfg), cf, indent=2)
    return out_p


def _export_convrot_from_checkpoint_stream(
    source_path: Union[str, os.PathLike[str], Sequence[Union[str, os.PathLike[str]]]],
    output_path: Union[str, os.PathLike[str]],
    *,
    convrot: bool,
    default_groupsize: int,
    skip_patterns: Sequence[str],
    include_comfy_quant_tensors: bool,
    include_quantization_metadata: bool,
    max_shard_size_bytes: Optional[int],
    device: Optional[Union[str, torch.device]],
    metadata: Optional[Mapping[str, str]],
    config: Optional[Mapping[str, Any]],
) -> str:
    """Streams a checkpoint on disk (`1` tensor at a time through GPU `quantize_convrot_weight`) into `INT8 ConvRot` `.safetensors`."""
    q_dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src_cfg, src_meta, stream_it = _iter_checkpoint_tensors_streaming(source_path, stream_device=q_dev)
    eff_cfg = config if config is not None else src_cfg
    eff_meta: Dict[str, str] = {}
    for mk, mv in src_meta.items():
        if mk != "_quantization_metadata":
            eff_meta[str(mk)] = str(mv)
    if metadata:
        for mk, mv in metadata.items():
            eff_meta[str(mk)] = str(mv)

    skip_low = tuple(s.lower() for s in skip_patterns)
    prequant_sd: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for k, v in stream_it:
        if k.endswith(".weight") and v.ndim == 2 and v.is_floating_point():
            low_k = k.lower()
            is_skip = any(pat in low_k for pat in skip_low)
            gs_sel = _select_convrot_groupsize_for_dim(int(v.shape[1]), preferred=default_groupsize) if convrot else 0
            if not is_skip and (not convrot or gs_sel is not None):
                eff_cr = bool(convrot and gs_sel is not None)
                pfx = k[:-7]
                bundle = quantize_convrot_weight(
                    v.to(device=q_dev),
                    convrot=eff_cr,
                    convrot_groupsize=int(gs_sel or 256),
                )
                prequant_sd[k] = bundle.weight.detach().cpu()
                prequant_sd[f"{pfx}.weight_scale"] = bundle.weight_scale.detach().cpu()
                if include_comfy_quant_tensors:
                    prequant_sd[f"{pfx}.comfy_quant"] = bundle.comfy_quant.detach().cpu()
                del bundle, v
                continue
        prequant_sd[k] = v.detach().cpu()
        del v

    return export_convrot_safetensors(
        prequant_sd,
        output_path,
        max_shard_size_bytes=max_shard_size_bytes,
        default_groupsize=default_groupsize,
        convrot=convrot,
        skip_patterns=skip_patterns,
        include_comfy_quant_tensors=include_comfy_quant_tensors,
        include_quantization_metadata=include_quantization_metadata,
        metadata=eff_meta,
        config=eff_cfg,
    )


def quantize_dit(
    source: Union[
        nn.Module,
        Mapping[str, torch.Tensor],
        str,
        os.PathLike[str],
        Sequence[Union[str, os.PathLike[str]]],
    ],
    output_path: Optional[Union[str, os.PathLike[str]]] = None,
    *,
    format: str = "auto",
    dialect: Optional[str] = None,
    granularity: Optional[str] = None,
    block_size: Tuple[int, int] = (128, 128),
    fp8_dtype: Optional[torch.dtype] = None,
    convrot: Optional[bool] = None,
    default_groupsize: int = 256,
    gguf_qtype: Optional[str] = None,
    architecture: Optional[str] = None,
    input_scale: Optional[Union[float, torch.Tensor]] = None,
    input_scales: Optional[Mapping[str, Union[float, torch.Tensor]]] = None,
    quant_mode: str = "auto",
    cache_quantized_weight: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    keep_fp32: bool = True,
    keep_fp32_patterns: Sequence[str] = (),
    skip_patterns: Optional[Sequence[str]] = None,
    include_scaled_fp8_marker: bool = True,
    include_comfy_quant_tensors: bool = True,
    include_quantization_metadata: bool = True,
    scalar_tensorwise_scale: bool = False,
    max_shard_size_bytes: Optional[int] = None,
    bind_qkv_hooks: bool = True,
    bind_ffn_hooks: bool = True,
    wrap_ffn_forward: bool = True,
    stage_c_fp8_to_out: bool = True,
    install_attention: Union[bool, str] = False,
    family: Optional[str] = None,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    dense_blocks: Optional[Sequence[int]] = None,
    attention_kwargs: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Union[nn.Module, "OrderedDict[str, torch.Tensor]", str]:
    """Unified framework-neutral model & checkpoint quantizer:

      - **In-Place Module Quantization (`output_path=None`, `source` is `nn.Module` -> `nn.Module`):**
        Converts eligible `nn.Linear`s (or re-quantizes `Ray*Linear`s) into `RayFP8Linear`, `RayConvRotLinear`,
        or `RayGGUFLinear` (`Q8_0`) one layer at a time (`0` `2x` VRAM peak), preserves sensitive `keep_fp32`
        layers as `RayFP32Linear`, preserves submodule aliases, and binds shared `QKV` / `FFN` hooks.
      - **In-Memory `state_dict` Quantization (`output_path=None`, `source` is `Mapping` -> `OrderedDict`):**
        Quantizes 2D floating-point `.weight` tensors on GPU/CPU into the target `FP8`, `ConvRot`, or `Q8_0` representation.
      - **Streaming Checkpoint / Module / `state_dict` Export (`output_path != None` -> `str` path):**
        Streams from an `nn.Module`, `state_dict`, OR any `.safetensors` / `.index.json` / directory / `.gguf`
        checkpoint on disk (`< 256 MiB` GPU VRAM!) and writes single-file `.safetensors`, sharded `.safetensors.index.json`,
        or `64`-byte-aligned `.gguf` (`Q8_0` / `BF16` / `F16` / `F32`).
    """
    canon_fmt, backend, eff_dialect, eff_fp8_dt, use_convrot, eff_gran = _resolve_target_quant_spec(
        format,
        output_path,
        dialect=dialect,
        granularity=granularity,
        fp8_dtype=fp8_dtype,
        convrot=convrot,
        gguf_qtype=gguf_qtype,
    )

    # ------------------------------------------------------------------
    # Mode A: `output_path is None` (In-Place `nn.Module` or In-Memory `state_dict`)
    # ------------------------------------------------------------------
    if output_path is None:
        if isinstance(source, nn.Module):
            return _quantize_module_in_place(
                source,
                canon_fmt=canon_fmt,
                backend=backend,
                eff_dialect=eff_dialect,
                fp8_dt=eff_fp8_dt,
                use_convrot=use_convrot,
                eff_gran=eff_gran,
                block_size=block_size,
                default_groupsize=default_groupsize,
                input_scale=input_scale,
                input_scales=input_scales,
                quant_mode=quant_mode,
                cache_quantized_weight=cache_quantized_weight,
                device=device,
                compute_dtype=compute_dtype,
                keep_fp32=keep_fp32,
                keep_fp32_patterns=keep_fp32_patterns,
                skip_patterns=skip_patterns,
                bind_qkv_hooks=bind_qkv_hooks,
                bind_ffn_hooks=bind_ffn_hooks,
                wrap_ffn_forward=wrap_ffn_forward,
                stage_c_fp8_to_out=stage_c_fp8_to_out,
                install_attention=install_attention,
                family=family,
                preset=preset,
                adaptive_heads=adaptive_heads,
                engine=engine,
                scheduler=scheduler,
                dense_blocks=dense_blocks,
                attention_kwargs=attention_kwargs,
            )

        if isinstance(source, Mapping):
            if backend == "fp8":
                eff_skip_f = tuple(skip_patterns) if skip_patterns is not None else SENSITIVE_FP8_PATTERNS
                res_sd = quantize_fp8_scaled(
                    source,
                    None,
                    granularity=eff_gran,
                    block_size=block_size,
                    fp8_dtype=eff_fp8_dt,
                    dialect=eff_dialect,
                    skip_patterns=eff_skip_f,
                    device=device,
                )
                assert isinstance(res_sd, OrderedDict)
                return res_sd

            if backend == "convrot":
                eff_skip_c = tuple(s.lower() for s in (skip_patterns if skip_patterns is not None else SENSITIVE_CONVROT_PATTERNS))
                q_dev = torch.device(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
                out_sd: "OrderedDict[str, torch.Tensor]" = OrderedDict()
                for k, v in source.items():
                    if k.endswith(".weight") and v.ndim == 2 and v.is_floating_point():
                        gs_sel = _select_convrot_groupsize_for_dim(int(v.shape[1]), preferred=default_groupsize) if use_convrot else 0
                        if not any(p in k.lower() for p in eff_skip_c) and (not use_convrot or gs_sel is not None):
                            eff_cr = bool(use_convrot and gs_sel is not None)
                            bnd = quantize_convrot_weight(
                                v.detach().to(device=q_dev),
                                convrot=eff_cr,
                                convrot_groupsize=int(gs_sel or 256),
                            )
                            pfx = k[:-7]
                            out_sd[k] = bnd.weight
                            out_sd[f"{pfx}.weight_scale"] = bnd.weight_scale
                            if include_comfy_quant_tensors:
                                out_sd[f"{pfx}.comfy_quant"] = bnd.comfy_quant
                            continue
                    out_sd[k] = v.detach()
                return out_sd

            # `backend == "gguf"` in-memory `OrderedDict`
            eff_skip_g = tuple(s.lower() for s in (skip_patterns if skip_patterns is not None else SENSITIVE_FP8_PATTERNS))
            q_dev_g = torch.device(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
            out_gguf_sd: "OrderedDict[str, Any]" = OrderedDict()
            for k, v in source.items():
                if (
                    eff_dialect == "Q8_0"
                    and k.endswith(".weight")
                    and v.ndim == 2
                    and v.is_floating_point()
                    and not should_keep_fp32_parameter(k, keep_fp32_patterns)
                    and not any(p in k.lower() for p in eff_skip_g)
                    and int(v.shape[1]) % 32 == 0
                ):
                    out_gguf_sd[k] = quantize_gguf_q8_0(v.to(device=q_dev_g), device=q_dev_g)
                else:
                    out_gguf_sd[k] = v.detach()
            return out_gguf_sd  # type: ignore[return-value]

        raise ValueError("Provide `output_path` when `source` is a filesystem checkpoint path or shard list.")

    # ------------------------------------------------------------------
    # Mode B: `output_path is not None` (Streaming Disk Export)
    # ------------------------------------------------------------------
    if backend == "gguf":
        eff_skip_gg = tuple(skip_patterns) if skip_patterns is not None else SENSITIVE_FP8_PATTERNS
        return _export_gguf_checkpoint(
            source,
            output_path,
            qtype_tag=eff_dialect,
            skip_patterns=eff_skip_gg,
            keep_fp32_patterns=keep_fp32_patterns,
            device=device,
            architecture=architecture or family,
            config=config,
            metadata=metadata,
        )

    if backend == "convrot":
        eff_skip_cr = tuple(skip_patterns) if skip_patterns is not None else SENSITIVE_CONVROT_PATTERNS
        if isinstance(source, (nn.Module, Mapping)):
            # If `source` is an `nn.Module` holding `RayFP8Linear` or `RayGGUFLinear`, unpack layer-by-layer safely
            if isinstance(source, nn.Module) and any(isinstance(m, (RayFP8Linear, RayGGUFLinear)) for m in source.modules()):
                tmp_sd: "OrderedDict[str, torch.Tensor]" = OrderedDict()
                handled_p: set[str] = set()
                for m_n, m_v in source.named_modules():
                    if isinstance(m_v, (RayFP8Linear, RayGGUFLinear)):
                        tmp_sd[f"{m_n}.weight"] = m_v.unpack_weight(torch.bfloat16)
                        if isinstance(getattr(m_v, "bias", None), torch.Tensor):
                            tmp_sd[f"{m_n}.bias"] = m_v.bias.detach()  # type: ignore[union-attr]
                        handled_p.update(
                            {f"{m_n}.qweight", f"{m_n}.weight_scale", f"{m_n}.input_scale", f"{m_n}.bias", f"{m_n}.w_row_amax"}
                        )
                for p_n, p_v in source.named_parameters():
                    if p_n not in handled_p:
                        tmp_sd[p_n] = p_v.detach()
                for b_n, b_v in source.named_buffers():
                    if b_n not in handled_p:
                        tmp_sd[b_n] = b_v.detach()
                return export_convrot_safetensors(
                    tmp_sd,
                    output_path,
                    max_shard_size_bytes=max_shard_size_bytes,
                    default_groupsize=default_groupsize,
                    convrot=use_convrot,
                    skip_patterns=eff_skip_cr,
                    include_comfy_quant_tensors=include_comfy_quant_tensors,
                    include_quantization_metadata=include_quantization_metadata,
                    metadata=metadata,
                    config=config,
                )
            return export_convrot_safetensors(
                source,
                output_path,
                max_shard_size_bytes=max_shard_size_bytes,
                default_groupsize=default_groupsize,
                convrot=use_convrot,
                skip_patterns=eff_skip_cr,
                include_comfy_quant_tensors=include_comfy_quant_tensors,
                include_quantization_metadata=include_quantization_metadata,
                metadata=metadata,
                config=config,
            )

        return _export_convrot_from_checkpoint_stream(
            source,
            output_path,
            convrot=use_convrot,
            default_groupsize=default_groupsize,
            skip_patterns=eff_skip_cr,
            include_comfy_quant_tensors=include_comfy_quant_tensors,
            include_quantization_metadata=include_quantization_metadata,
            max_shard_size_bytes=max_shard_size_bytes,
            device=device,
            metadata=metadata,
            config=config,
        )

    # `backend == "fp8"`
    eff_skip_fp8 = tuple(skip_patterns) if skip_patterns is not None else SENSITIVE_FP8_PATTERNS
    if isinstance(source, (str, os.PathLike)) or (
        not isinstance(source, (bytes, Mapping, nn.Module)) and isinstance(source, Sequence)
    ):
        src_info = detect_quantized_checkpoint(source)
        if src_info.backend in ("gguf", "convrot") or not isinstance(source, (str, os.PathLike)):
            # Stream `1` tensor at a time from `.gguf` / `ConvRot` / shard-list into FP8 archive
            q_dev_f = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            src_cfg, src_meta, stream_it = _iter_checkpoint_tensors_streaming(source, stream_device=q_dev_f)
            eff_cfg_f = config if config is not None else src_cfg
            eff_meta_f: Dict[str, str] = {
                str(mk): str(mv) for mk, mv in src_meta.items() if mk != "_quantization_metadata"
            }
            if metadata:
                for mk, mv in metadata.items():
                    eff_meta_f[str(mk)] = str(mv)
            skip_low_f = tuple(s.lower() for s in eff_skip_fp8)
            fp8_sd: "OrderedDict[str, torch.Tensor]" = OrderedDict()
            for k, v in stream_it:
                if k.endswith(".weight") and v.ndim == 2 and v.is_floating_point() and not any(p in k.lower() for p in skip_low_f):
                    pfx = k[:-7]
                    in_sc = (
                        input_scales[pfx]
                        if (input_scales is not None and pfx in input_scales)
                        else input_scale
                    )
                    if eff_dialect in ("unscaled", "blockwise"):
                        in_sc = None
                    bnd = quantize_fp8_weight(
                        v.to(device=q_dev_f),
                        granularity=eff_gran,
                        block_size=block_size,
                        fp8_dtype=eff_fp8_dt,
                        dialect=eff_dialect,
                        input_scale=in_sc,
                        device=q_dev_f,
                        include_comfy_quant=(include_comfy_quant_tensors and eff_dialect == "comfy_kitchen"),
                    )
                    for sk, sv in bnd.as_state_dict(
                        prefix=pfx,
                        dialect=eff_dialect,
                        include_bias=False,
                        include_comfy_quant=include_comfy_quant_tensors,
                        scalar_tensorwise_scale=scalar_tensorwise_scale,
                    ).items():
                        fp8_sd[sk] = sv.detach().cpu()
                    del bnd, v
                else:
                    fp8_sd[k] = v.detach().cpu()
                    del v
            return export_fp8_safetensors(
                fp8_sd,
                output_path,
                dialect=eff_dialect,
                granularity=eff_gran,
                block_size=block_size,
                fp8_dtype=eff_fp8_dt,
                skip_patterns=eff_skip_fp8,
                max_shard_size_bytes=max_shard_size_bytes,
                include_scaled_fp8_marker=include_scaled_fp8_marker,
                include_comfy_quant_tensors=include_comfy_quant_tensors,
                include_quantization_metadata=include_quantization_metadata,
                scalar_tensorwise_scale=scalar_tensorwise_scale,
                device=device,
                metadata=eff_meta_f,
                config=eff_cfg_f,
            )

    if isinstance(source, nn.Module) and any(isinstance(m, (RayConvRotLinear, RayGGUFLinear)) for m in source.modules()):
        tmp_sd_f: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        handled_f: set[str] = set()
        for m_n, m_v in source.named_modules():
            if isinstance(m_v, (RayConvRotLinear, RayGGUFLinear)):
                tmp_sd_f[f"{m_n}.weight"] = m_v.unpack_weight(torch.bfloat16)
                if isinstance(getattr(m_v, "bias", None), torch.Tensor):
                    tmp_sd_f[f"{m_n}.bias"] = m_v.bias.detach()  # type: ignore[union-attr]
                handled_f.update(
                    {f"{m_n}.qweight", f"{m_n}.weight_scale", f"{m_n}.bias", f"{m_n}.w_row_amax"}
                )
        for p_n, p_v in source.named_parameters():
            if p_n not in handled_f:
                tmp_sd_f[p_n] = p_v.detach()
        for b_n, b_v in source.named_buffers():
            if b_n not in handled_f:
                tmp_sd_f[b_n] = b_v.detach()
        source = tmp_sd_f

    return export_fp8_safetensors(
        source,  # type: ignore[arg-type]
        output_path,
        dialect=eff_dialect,
        granularity=eff_gran,
        block_size=block_size,
        fp8_dtype=eff_fp8_dt,
        skip_patterns=eff_skip_fp8,
        input_scale=input_scale,
        input_scales=input_scales,
        max_shard_size_bytes=max_shard_size_bytes,
        include_scaled_fp8_marker=include_scaled_fp8_marker,
        include_comfy_quant_tensors=include_comfy_quant_tensors,
        include_quantization_metadata=include_quantization_metadata,
        scalar_tensorwise_scale=scalar_tensorwise_scale,
        device=device,
        metadata=metadata,
        config=config,
    )


# ==============================================================================
# 6. Universal Hook Unbinding & Zero-Residue VRAM Release (`release_model_vram`)
# ==============================================================================


def unbind_all_quant_hooks(model: nn.Module) -> int:
    """Cleanly removes all bound `GGUF`, `INT8 ConvRot`, and `FP8` shared `QKV` / `FFN` hooks on `model`."""
    removed = 0
    removed += int(unbind_all_fp8_hooks(model))
    removed += int(unbind_all_convrot_hooks(model))
    for sub_m in model.modules():
        for attr_n in ("project_qkv", "project_added_qkv"):
            fn = getattr(sub_m, attr_n, None)
            if fn is not None and getattr(fn, "_is_ray_bound_qkv", False):
                delattr(sub_m, attr_n)
                removed += 1
    return removed


def release_model_vram(
    model: Optional[nn.Module],
    *,
    release_engine_workspace: bool = True,
) -> int:
    """Universal zero-residue GPU & pinned-CPU teardown across `GGUF`, `INT8 ConvRot`, `FP8`, `Diffusers`,
    `ComfyUI`, and standalone `torch.nn.Module` models:
      1. Closes and frees any active `GGUFBlockPrefetcher`, `ConvRotBlockPrefetcher`, or `FP8BlockPrefetcher`
         (`256 B`-aligned pinned-CPU slabs + GPU staging slots + `cudaStream`s/`cudaEvent`s).
      2. Detaches all active LoRA side-branches, `nn.Linear` hooks, and `adaLN` tables (`detach_lora`).
      3. Uninstalls Ray Attention adapters (`uninstall_dit_attention`) & unbinds shared `QKV` / `FFN` hooks.
      4. Clears per-layer `Ray*Linear` caches, `.grad` buffers, and replaces all CUDA parameters/buffers with
         `0 B` `device="meta"` placeholders (`0.000 MiB` GPU VRAM residue).
    """
    if model is None:
        return 0

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
    else:
        before = 0

    seen_prefs: set[int] = set()
    for pref_attr in (
        "_ray_quant_prefetcher",
        "_ray_fp8_prefetcher",
        "_ray_convrot_prefetcher",
        "_ray_gguf_prefetcher",
    ):
        pref = getattr(model, pref_attr, None)
        if pref is not None:
            if id(pref) not in seen_prefs:
                seen_prefs.add(id(pref))
                try:
                    pref.close(restore_to_gpu=False)
                except Exception:
                    pass
            try:
                delattr(model, pref_attr)
            except AttributeError:
                pass

    try:
        detach_lora(model)
    except Exception:
        pass

    uninstall_dit_attention(model)
    unbind_all_quant_hooks(model)

    for sub_m in model.modules():
        if isinstance(sub_m, RayGGUFLinear):
            sub_m.clear_loras()
            sub_m.clear_weight_cache()
            sub_m._prefetched_qweight = None
            sub_m._offloaded_exec_device = None
        elif isinstance(sub_m, RayConvRotLinear):
            sub_m.clear_loras()
            sub_m._prefetched_qweight = None
            sub_m._offloaded_exec_device = None
        elif isinstance(sub_m, RayFP8Linear):
            sub_m.clear_loras()
            sub_m._cached_bias_dt.clear()
            sub_m._prefetched_qweight = None
            sub_m._offloaded_exec_device = None

        for p_name, p_val in list(sub_m._parameters.items()):
            if p_val is not None:
                if p_val.grad is not None:
                    p_val.grad = None
                if p_val.is_cuda:
                    sub_m._parameters[p_name] = nn.Parameter(
                        torch.empty(0, dtype=p_val.dtype, device="meta"),
                        requires_grad=False,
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
    "QUANTIZED_CHECKPOINT_FORMATS",
    "QUANTIZE_TARGET_FORMATS",
    "ActiveLoRA",
    "QuantizedCheckpointInfo",
    "QuantizedLoadReport",
    "discover_checkpoint_target",
    "detect_quantized_checkpoint",
    "quantize_gguf_q8_0",
    "load_quantized_dit",
    "quantize_dit",
    "attach_lora",
    "detach_lora",
    "set_lora_strength",
    "set_lora_timestep",
    "unbind_all_quant_hooks",
    "release_model_vram",
]
