import inspect
from typing import Any, Callable, Dict, Iterable, Optional

import torch.nn as nn

from .cogvideox import (
    RayCogVideoXAttnProcessor,
    install_cogvideox_attention,
    set_cogvideox_step_sigma,
    uninstall_cogvideox_attention,
)
from .diffusers_mmdit import (
    RayFluxQwenJointProcessor,
    install_flux_attention,
    uninstall_flux_attention,
)
from .flux2 import (
    install_flux2_attention,
    install_klein_attention,
    uninstall_flux2_attention,
    uninstall_klein_attention,
)
from .hunyuan import (
    RayHunyuanAttnProcessor,
    install_hunyuan_attention,
    set_hunyuan_step_sigma,
    uninstall_hunyuan_attention,
)
from .krea import install_krea_attention, uninstall_krea_attention
from .ltx import install_ltx_attention, uninstall_ltx_attention
from .minimaxh3 import (
    RayMiniMaxH3AttnProcessor,
    install_minimaxh3_attention,
    set_minimaxh3_step_sigma,
    uninstall_minimaxh3_attention,
)
from .moss import (
    install_moss_attention,
    set_moss_step_sigma,
    uninstall_moss_attention,
)
from .qwen_image import (
    install_qwen_image21_attention,
    install_qwen_image_attention,
    uninstall_qwen_image21_attention,
    uninstall_qwen_image_attention,
)
from .sd3 import install_sd3_attention, uninstall_sd3_attention
from .wan import install_wan_attention, set_wan_step_sigma, uninstall_wan_attention
from .zimage import install_zimage_attention, uninstall_zimage_attention

_FAMILY_INSTALLERS: Dict[str, Callable[..., Any]] = {
    "flux": install_flux_attention,
    "flux1": install_flux_attention,
    "flux.1": install_flux_attention,
    "flux2": install_flux2_attention,
    "flux.2": install_flux2_attention,
    "klein": install_flux2_attention,
    "sd3": install_sd3_attention,
    "sd3.5": install_sd3_attention,
    "sd35": install_sd3_attention,
    "wan": install_wan_attention,
    "wan21": install_wan_attention,
    "wan22": install_wan_attention,
    "wan2.1": install_wan_attention,
    "wan2.2": install_wan_attention,
    "hunyuan_video": install_hunyuan_attention,
    "hunyuan": install_hunyuan_attention,
    "hunyuanvideo": install_hunyuan_attention,
    "hunyuan_video_15": install_hunyuan_attention,
    "minimax_h3": install_minimaxh3_attention,
    "minimaxh3": install_minimaxh3_attention,
    "h3": install_minimaxh3_attention,
    "ltxv": install_ltx_attention,
    "ltx": install_ltx_attention,
    "ltx2": install_ltx_attention,
    "ltx_video": install_ltx_attention,
    "ltxav": install_ltx_attention,
    "zimage": install_zimage_attention,
    "z_image": install_zimage_attention,
    "lumina2": install_zimage_attention,
    "cogvideox": install_cogvideox_attention,
    "cogvideo": install_cogvideox_attention,
    "cogvideox_1_5": install_cogvideox_attention,
    "qwen_image": install_qwen_image_attention,
    "qwenimage": install_qwen_image_attention,
    "qwen_image21": install_qwen_image21_attention,
    "qwenimage21": install_qwen_image21_attention,
    "krea": install_krea_attention,
    "krea2": install_krea_attention,
    "moss": install_moss_attention,
    "moss_image": install_moss_attention,
    "mossimage": install_moss_attention,
}

_ALL_UNINSTALLERS: tuple[Callable[[nn.Module], Any], ...] = (
    uninstall_flux2_attention,
    uninstall_flux_attention,
    uninstall_sd3_attention,
    uninstall_wan_attention,
    uninstall_hunyuan_attention,
    uninstall_minimaxh3_attention,
    uninstall_ltx_attention,
    uninstall_zimage_attention,
    uninstall_cogvideox_attention,
    uninstall_qwen_image_attention,
    uninstall_krea_attention,
    uninstall_moss_attention,
)


def install_dit_attention(
    model: nn.Module,
    *,
    family: Optional[str] = None,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    dense_blocks: Optional[Iterable[int]] = None,
    **kwargs: Any,
) -> Any:
    """Universal family-auto-detected Ray Attention installer across all 12 DiT model families."""
    fam = (
        family
        or getattr(model, "_ray_fp8_family", None)
        or getattr(model, "_ray_convrot_family", None)
        or getattr(model, "_ray_gguf_family", None)
        or ""
    ).strip().lower()
    if not fam:
        from ..gguf_remap import detect_gguf_dit_layout

        fam = detect_gguf_dit_layout(model).family.strip().lower()

    installer = _FAMILY_INSTALLERS.get(fam)
    if installer is None:
        raise ValueError(
            f"Unknown DiT family {fam!r}; expected one of {sorted(set(_FAMILY_INSTALLERS.keys()))}"
        )

    call_kwargs: Dict[str, Any] = {
        "preset": preset,
        "adaptive_heads": adaptive_heads,
        "engine": engine,
        "scheduler": scheduler,
        "dense_blocks": dense_blocks,
    }
    call_kwargs.update(kwargs)

    sig = inspect.signature(installer)
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not has_varkw:
        accepted = {
            name
            for name, param in sig.parameters.items()
            if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            and name not in ("model", "dit", "mmdit", "transformer")
        }
        call_kwargs = {k: v for k, v in call_kwargs.items() if k in accepted}

    return installer(model, **call_kwargs)


def uninstall_dit_attention(model: nn.Module) -> nn.Module:
    """Cleanly uninstalls any active Ray Attention hooks/processors across all 12 DiT adapters."""
    for fn in _ALL_UNINSTALLERS:
        fn(model)
    return model


__all__ = [
    "install_dit_attention",
    "uninstall_dit_attention",
    "install_flux_attention",
    "uninstall_flux_attention",
    "install_ltx_attention",
    "uninstall_ltx_attention",
    "install_wan_attention",
    "uninstall_wan_attention",
    "set_wan_step_sigma",
    "install_hunyuan_attention",
    "uninstall_hunyuan_attention",
    "set_hunyuan_step_sigma",
    "RayHunyuanAttnProcessor",
    "install_cogvideox_attention",
    "uninstall_cogvideox_attention",
    "set_cogvideox_step_sigma",
    "RayCogVideoXAttnProcessor",
    "install_sd3_attention",
    "uninstall_sd3_attention",
    "install_krea_attention",
    "uninstall_krea_attention",
    "install_flux2_attention",
    "uninstall_flux2_attention",
    "install_klein_attention",
    "uninstall_klein_attention",
    "install_qwen_image_attention",
    "uninstall_qwen_image_attention",
    "install_qwen_image21_attention",
    "uninstall_qwen_image21_attention",
    "install_zimage_attention",
    "uninstall_zimage_attention",
    "install_moss_attention",
    "uninstall_moss_attention",
    "set_moss_step_sigma",
    "install_minimaxh3_attention",
    "uninstall_minimaxh3_attention",
    "set_minimaxh3_step_sigma",
    "RayMiniMaxH3AttnProcessor",
    "RayFluxQwenJointProcessor",
]
