"""
Step-Aware Dynamic Trajectory & Sensitivity-Ranked Block Scheduler (`RayStepScheduler`).

Zero external dependencies (pure Python `math` + `typing`):
  1. Calibrates phase transitions (`High-Noise Dense Symmetry Breaking` -> `Mid-Trajectory Structural
     Formation` -> `Late High-SNR Detail Refinement`) directly against **physical pixel noise `sigma`**
     with sub-linear resolution scaling (`4 MP` `16,384`-patch grids shift physical brick-SNR elbows
     smoothly from `0.72 -> 0.915` on `Flux2/Klein` and `0.920` on `Krea 2`, preventing premature
     multipole averaging of `>92%` Gaussian white noise).
  2. Replaces arbitrary evenly-spaced `dense_blocks` guesses with empirically Jacobian-ranked
     structural anchor blocks per model family (`Klein / FLUX.2`, `Krea 2`, `SD 3.5`, `LTX-2.5`),
     verified via end-to-end velocity perturbation scans.
  3. Enforces sublinear Barnes-Hut active-brick ceilings on `4 MP+` images and long 3D video.
"""

import math
from typing import FrozenSet, Iterable, NamedTuple, Optional, Set, Tuple


class RayBlockPlan(NamedTuple):
    dense_mode: bool
    radius_t: int
    radius_h: int
    radius_w: int
    sem_margin: float
    max_active_bricks: int


def compute_phase_sigma_cuts(
    family: str,
    is_qual: bool,
    img_seq_len: int,
) -> Tuple[float, float]:
    """
    Return `(dense_sigma_cut, mid_sigma_cut)` in physical Rectified Flow `sigma in [0, 1]`.

    Why physical `sigma` (with sub-linear `4 MP` scaling) rather than fully unshifted `u`:
      In Rectified Flow `x_sigma = (1 - sigma) * x_0 + sigma * eps`, local `8x8` brick SNR
      is governed by `(1 - sigma) / sigma` times `sqrt(brick_correlation)`. At `sigma >= 0.92`,
      latents are `>92%` uncorrelated white noise even if Möbius time-shifting places `sigma = 0.92`
      midway through the step list. Sub-linear interpolation between `1 MP` (`4,096` patches)
      and `4 MP` (`16,384` patches) matches the empirical `CosSim > 0.95` elbow on both resolutions.
    """
    fam = family.strip().lower()
    seq = max(256, int(img_seq_len))
    scale_4mp = max(0.0, min(1.0, (float(seq) - 4096.0) / (16384.0 - 4096.0)))

    if fam in ("flux2", "klein"):
        if is_qual:
            return (0.720 + 0.195 * scale_4mp, 0.450 + 0.330 * scale_4mp)
        return (0.820 + 0.130 * scale_4mp, 0.500 + 0.320 * scale_4mp)

    if fam == "krea":
        if is_qual:
            return (0.880 + 0.040 * scale_4mp, 0.650 + 0.150 * scale_4mp)
        return (0.940 + 0.035 * scale_4mp, 0.700 + 0.180 * scale_4mp)

    if fam == "krea_raw":
        if is_qual:
            return (0.880 + 0.040 * scale_4mp, 0.650 + 0.150 * scale_4mp)
        return (0.900 + 0.040 * scale_4mp, 0.660 + 0.150 * scale_4mp)

    if fam in ("zimage", "lumina2"):
        # Z-Image uses high-frequency ROPE_THETA=256.0 with fixed shift=3.0 (no dynamic shifting at 4MP);
        # Steps 0..2 (>=0.85, Quality) / Steps 0..1 (>=0.92, Fast) run Dense, remaining steps Sparse+Anchors.
        if is_qual:
            return (0.820 + 0.030 * scale_4mp, 0.520)
        return (0.900 + 0.020 * scale_4mp, 0.580)

    if fam in ("qwen_image", "qwen_image21", "qwen"):
        # Qwen-Image 2.1 (Turbo front-loaded sigmas [1.0, 0.978, 0.954, 0.927, 0.895, 0.845, 0.705, 0.415]
        # & Base dynamic exp-shift alpha=2.00 at 1K -> 3.72 at 2K):
        if is_qual:
            return (0.910 + 0.030 * scale_4mp, 0.700 + 0.080 * scale_4mp)
        return (0.920 + 0.030 * scale_4mp, 0.750 + 0.080 * scale_4mp)

    if fam in ("moss", "moss_image"):
        # MOSS-Image Base & SFT (FlowMatchEulerDiscreteScheduler with canonical `shift = 5.0`,
        # `sigma = 5u / (1 + 4u)`): under `shift = 5.0`, `u = 0.65` (`35%` into schedule) still sits at
        # `sigma = 0.903` (`>90%` Gaussian noise, where layout & bilingual text placement crystallize).
        # Keeping `sigma >= 0.895` (`Quality` @ 4MP) / `>= 0.925` (`Fast` @ 4MP) in DenseMMA prevents
        # early text-region bifurcation while leaving >88% of `d_sigma` in Sparse + Jacobian Anchors.
        if is_qual:
            return (0.880 + 0.015 * scale_4mp, 0.620 + 0.040 * scale_4mp)
        return (0.910 + 0.015 * scale_4mp, 0.660 + 0.040 * scale_4mp)

    if fam in ("sd3", "sd35", "flux1"):
        if is_qual:
            return (0.940 + 0.025 * scale_4mp, 0.680 + 0.100 * scale_4mp)
        return (0.965 + 0.015 * scale_4mp, 0.700 + 0.100 * scale_4mp)

    if fam in ("ltx", "video3d"):
        # LTX-2.5 8-step Stage-1 schedule: [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.90938, 0.725, 0.42188];
        # Steps 0..3 only advance sigma by 0.025 (1.0 -> 0.975); Step 4 (0.975 -> 0.9094, d_sigma = 0.0656)
        # is the first large structural leap where multi-shot transitions partition the timeline.
        # Stage-2 upscale schedule: [0.85, 0.725, 0.4219] (or 4-step [0.85, 0.7563, 0.5734, 0.3164]).
        # `dense_cut = 0.970` (Quality) includes Step 4 (`0.975`) while keeping Stage-2 (`0.85`) 100% Sparse+Anchors.
        return (0.970, 0.800) if is_qual else (0.980, 0.800)

    if fam in ("wan", "wan21", "wan22"):
        # Wan 2.1 / 2.2 FlowMatchEulerDiscreteScheduler (shift=3.0 at 480p, shift=5.0 at 720p):
        # High-noise symmetry breaking >= 0.960 (Quality) / >= 0.975 (Fast), mid structural phase >= 0.750.
        return (0.960, 0.750) if is_qual else (0.975, 0.780)

    if fam in ("hunyuan", "hunyuan15", "hunyuan_video"):
        # HunyuanVideo 1.0 / 1.5 FlowMatchDiscreteScheduler (flow_shift = 7.0, ROPE_THETA = 256.0):
        # Under shift = 7.0 (`sigma = 7u / (1 + 6u)`), `u >= 0.60` (`40%` into schedule) still sits at
        # `sigma >= 0.913` (`>91%` uncorrelated Gaussian white noise). Keeping `sigma >= 0.910` (Quality) /
        # `>= 0.940` (Fast) in DenseMMA protects 3D symmetry breaking, while mid `[0.700, 0.910)` and late
        # `< 0.700` (covering >64% of total `d_sigma`) run Sparse + Empirical Jacobian Anchors.
        return (0.910, 0.700) if is_qual else (0.940, 0.740)

    if fam in ("cogvideox", "cogvideo", "cogvideox15"):
        # CogVideoX 2B / 5B / 1.5-5B DDIM / DPM zero-SNR v-prediction (`timestep / 1000` uniform in `[1 -> 0]`):
        # High-noise 3D symmetry breaking >= 0.800 (Quality, top 20% steps) / >= 0.860 (Fast, top 14% steps),
        # mid structural formation >= 0.450 / 0.500, and late detail refinement below mid_cut.
        return (0.800, 0.450) if is_qual else (0.860, 0.500)

    if fam in ("minimaxh3", "minimax_h3", "minimax"):
        # MiniMax-H3 33.2B 3D Audio-Video DiT (`video_shift = 12.0`, `sigma = 12u / (1 + 11u)`):
        # Under `shift = 12.0`, `u = 0.85` sits at `sigma = 0.9855` and `u = 0.50` sits at `sigma = 0.9231`,
        # while `pi-H3` 4-step LoRA evaluates `[0.99654, 0.96445, 0.89930, 0.69565]`.
        # Keeping `sigma >= 0.985` (Quality) / `>= 0.992` (Fast) in DenseMMA locks Step-0 global audio-video
        # symmetry breaking (including `pi-H3` Step 0 `0.99654`), while `mid_cut = 0.895 / 0.910` runs
        # >80-90% of trajectory steps (`Steps 1..3` of `pi-H3`) in SparseMMA + Empirical Jacobian Anchors.
        return (0.985, 0.895) if is_qual else (0.992, 0.910)

    return (0.850, 0.500) if is_qual else (0.920, 0.600)


# Backward-compatible helper alias
def unshift_flow_sigma(sigma: float, img_seq_len: int, family: str = "generic") -> float:
    s = float(max(0.0, min(1.0, sigma)))
    if s <= 0.0 or s >= 0.999999:
        return s
    fam = family.strip().lower()
    seq = max(256, int(img_seq_len))
    if fam in ("flux2", "klein"):
        mu = (0.00016927 * float(seq) + 0.45666666) if seq > 4300 else (1.92 + 0.000056 * float(seq))
        alpha = math.exp(min(6.0, mu))
    elif fam == "krea":
        slope = (1.15 - 0.50) / (6400.0 - 256.0)
        mu = slope * float(seq) + (0.50 - slope * 256.0)
        alpha = math.exp(min(6.0, mu))
    elif fam in ("sd3", "sd35", "flux1"):
        alpha = max(1.0, 3.0 * math.sqrt(float(seq) / 4096.0))
    else:
        return s
    return max(0.0, min(1.0, s / (alpha * (1.0 - s) + s + 1e-12)))


def resolve_flux2_anchors(
    n_double: int,
    n_single: int,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `FLUX.2` / `FLUX.2 [klein]` (`4B`, `9B`, `Full`).
    Calibrated via empirical Jacobian velocity sensitivity scans:
      - `Klein 9B` (`8` double + `24` single = `32` blocks):
        `Blocks {0, 1, 5, 6, 7, 8, 12, 13}`, whereas late `single[60%..100%]` (`Blocks 22..31`) drop `6x-7x` lower.
      - `Klein 4B` & `Base 4B` (`5` double + `20` single = `25` blocks @ `2048^2`):
        Joint Distilled + Base (`CFG=4.0`) peaks at `B0(D0)=38.5%/19.9%, B1(D1)=30.5%/17.1%, B5(S0)=22.8%/14.8%,
        B2(D2)=15.7%/13.2%, B4(D4)=16.0%/11.0%, B18(S13)=9.3%/13.8%, B17(S12)=11.7%/11.2%, B14(S9)=15.0%/6.5%`,
        whereas tail `Blocks 20..24` drop up to `8.5x` lower (`B24=2.38%, B22=4.46%`).
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    total = n_double + n_single
    if total <= 0:
        return frozenset(), frozenset()

    if n_double == 8 and n_single == 24:
        if is_qual:
            return frozenset({0, 1, 5, 6, 7, 8, 12, 13}), frozenset({0, 1, 6, 7, 8, 12, 13})
        return frozenset({0, 1, 5, 7, 12, 13}), frozenset({0, 1, 7, 12})

    if n_double == 5 and n_single == 20:
        if is_qual:
            return frozenset({0, 1, 2, 4, 5, 6, 14, 17, 18}), frozenset({0, 1, 2, 4, 5, 14, 17, 18})
        return frozenset({0, 1, 2, 4, 5, 18}), frozenset({0, 1, 5, 18})

    mid_s: Set[int] = {0}
    late_s: Set[int] = {0}
    if n_double > 0:
        mid_s.add(n_double - 1)
        late_s.add(n_double - 1)
        if n_double >= 4:
            mid_s.add(1)
            late_s.add(1)
            if is_qual:
                mid_s.add(max(0, n_double - 2))
                if n_double >= 7:
                    mid_s.add(max(0, n_double - 3))
    if n_single > 0:
        s_peak = n_double + min(n_single - 1, max(0, int(round(0.18 * n_single))))
        mid_s.add(s_peak)
        late_s.add(s_peak)
        s_peak2 = min(total - 1, s_peak + 1)
        mid_s.add(s_peak2)
        if is_qual:
            mid_s.add(n_double)
            late_s.add(s_peak2)
    return frozenset(mid_s), frozenset(late_s)


def resolve_krea_anchors(
    n_blocks: int,
    preset: str = "Quality",
    is_raw: bool = False,
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `Krea 2 SingleStreamDiT` (`28` blocks).
    Calibrated via 28-block Jacobian velocity sensitivity scans:
      - `Krea 2 Turbo` (unguided): `{10, 18, 19, 20}`.
      - `Krea 2 Raw` (guided `CFG=4.5`): `{0, 7, 9, 10, 18, 20}`.
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    if n_blocks <= 0:
        return frozenset(), frozenset()

    if n_blocks == 28:
        if is_raw:
            if is_qual:
                return frozenset({0, 7, 9, 10, 18, 20}), frozenset({0, 7, 10, 18, 20})
            return frozenset({0, 7, 10, 18}), frozenset({7, 10, 18})
        if is_qual:
            return frozenset({10, 18, 19, 20}), frozenset({10, 18, 19, 20})
        return frozenset({10, 18, 20}), frozenset({10, 20})

    c1 = min(n_blocks - 1, max(0, int(round(0.36 * n_blocks))))
    c2 = min(n_blocks - 1, max(0, int(round(0.65 * n_blocks))))
    c3 = min(n_blocks - 1, max(0, int(round(0.71 * n_blocks))))
    if is_qual:
        c4 = min(n_blocks - 1, max(0, int(round(0.68 * n_blocks))))
        return frozenset({c1, c2, c4, c3}), frozenset({c1, c2, c4, c3})
    return frozenset({c1, c2, c3}), frozenset({c1, c3})


def resolve_zimage_anchors(
    n_noise_refiner: int = 2,
    n_layers: int = 30,
    preset: str = "Quality",
    flow_shift: float = 3.0,
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` over spatial blocks `[0..n_noise_refiner-1]` (`noise_refiner`)
    + `[n_noise_refiner..n_noise_refiner+n_layers-1]` (`layers`) for `Z-Image` (`6B`, `30:30` MHA, `D=128`).
    Calibrated via 32-block Jacobian velocity sensitivity scans:
      - `Z-Image-Turbo` (`flow_shift=3.0`, unguided): `{0, 1, 12, 20..24}`.
      - `Z-Image-Base` (`flow_shift=6.0`, guided `CFG=4.0`): `{0, 19, 20..24, 28}`.
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    total = n_noise_refiner + n_layers
    if total <= 0:
        return frozenset(), frozenset()

    if n_noise_refiner == 2 and n_layers == 30:
        if float(flow_shift) >= 4.5:
            if is_qual:
                return frozenset({0, 19, 20, 21, 22, 23, 24, 28}), frozenset({20, 21, 22, 23, 24, 28})
            return frozenset({20, 21, 22, 23, 28}), frozenset({21, 22, 23})
        if is_qual:
            return frozenset({0, 1, 12, 20, 21, 22, 23, 24}), frozenset({0, 1, 20, 21, 22, 23})
        return frozenset({0, 1, 21, 22, 23}), frozenset({1, 22, 23})

    base_r = set(range(max(0, n_noise_refiner)))
    if n_layers <= 0:
        return frozenset(base_r), frozenset(base_r)
    p1 = n_noise_refiner + min(n_layers - 1, int(round(0.34 * n_layers)))
    p2 = n_noise_refiner + min(n_layers - 1, int(round(0.63 * n_layers)))
    p3 = n_noise_refiner + min(n_layers - 1, int(round(0.67 * n_layers)))
    p4 = n_noise_refiner + min(n_layers - 1, int(round(0.70 * n_layers)))
    if is_qual:
        p5 = n_noise_refiner + min(n_layers - 1, int(round(0.73 * n_layers)))
        return frozenset(base_r | {p1, p2, p3, p4, p5}), frozenset(base_r | {p2, p3, p4})
    return frozenset(base_r | {p3, p4}), frozenset({max(0, n_noise_refiner - 1), p3, p4})


def resolve_qwen_image_anchors(
    n_blocks: int = 32,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `Qwen-Image 2.1` (`32` single-stream blocks, `D=128`).
    Calibrated via 32-block Jacobian velocity sensitivity scans:
      - Sensitivity concentrates sharply in mid-early ridge `Blocks 9..16` + `Block 2` (`1.26%..2.08%`),
        while late `Blocks 21..31` drop `4x` lower (`0.45%..0.54%`).
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    if n_blocks <= 0:
        return frozenset(), frozenset()

    if n_blocks == 32:
        if is_qual:
            return frozenset({0, 2, 9, 10, 11, 12, 13, 14, 15, 16}), frozenset({2, 9, 11, 12, 13, 14, 15})
        return frozenset({9, 11, 12, 13, 14, 15}), frozenset({9, 11, 12, 14})

    b0 = min(n_blocks - 1, max(0, int(round(0.06 * n_blocks))))
    b1 = min(n_blocks - 1, max(0, int(round(0.28 * n_blocks))))
    b2 = min(n_blocks - 1, max(0, int(round(0.38 * n_blocks))))
    b3 = min(n_blocks - 1, max(0, int(round(0.44 * n_blocks))))
    if is_qual:
        b4 = min(n_blocks - 1, max(0, int(round(0.50 * n_blocks))))
        return frozenset({b0, b1, b2, b3, b4}), frozenset({b0, b1, b2, b3})
    return frozenset({b1, b2, b3}), frozenset({b1, b2})


def resolve_moss_anchors(
    n_blocks: int = 42,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `MOSS-Image` (`Base` & `SFT`, `42` single-stream blocks, `D=128`).
    Calibrated via joint 42-block empirical Jacobian velocity sensitivity scans across `MOSS-Image-SFT`
    and `MOSS-Image-Base` at `2048x2048` (`CFG=3.0`, `skip_layers=(22,)`):
      - Sensitivity concentrates in an upper-mid structural ridge `Blocks {21, 23, 24, 26, 27, 28, 30, 32}`
        plus early spatial registration `Block 3` & `Block 17` (`B24=12.48%, B21=12.14%, B23=11.20%,
        B28=11.19%, B27=10.51%, B3=10.29%, B26=10.10%, B17=10.09%, B30=10.06%, B32=10.02%`),
        while `Block 22` sits in a local valley (`6.70%`) and tail `Blocks 38..41` drop up to `6.3x`
        lower (`B41=2.16%, B40=4.13%, B38=5.45%`).
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    if n_blocks <= 0:
        return frozenset(), frozenset()

    if n_blocks == 42:
        if is_qual:
            return (
                frozenset({3, 11, 17, 21, 23, 24, 26, 27, 28, 30, 31, 32}),
                frozenset({3, 17, 21, 23, 24, 27, 28, 30, 32}),
            )
        return (
            frozenset({3, 17, 21, 23, 24, 27, 28, 32}),
            frozenset({3, 21, 23, 24, 27, 28}),
        )

    b0 = min(n_blocks - 1, max(0, int(round(0.07 * n_blocks))))
    b1 = min(n_blocks - 1, max(0, int(round(0.50 * n_blocks))))
    b2 = min(n_blocks - 1, max(0, int(round(0.57 * n_blocks))))
    b3 = min(n_blocks - 1, max(0, int(round(0.67 * n_blocks))))
    if is_qual:
        b4 = min(n_blocks - 1, max(0, int(round(0.76 * n_blocks))))
        return frozenset({b0, b1, b2, b3, b4}), frozenset({b0, b1, b2, b3})
    return frozenset({b0, b2, b3}), frozenset({b2, b3})


def resolve_sd3_anchors(
    n_blocks: int,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    if n_blocks <= 0:
        return frozenset(), frozenset()
    b0 = 0
    b1 = min(n_blocks - 1, int(round(0.25 * n_blocks)))
    b2 = min(n_blocks - 1, int(round(0.50 * n_blocks)))
    b3 = min(n_blocks - 1, int(round(0.72 * n_blocks)))
    if is_qual:
        return frozenset({b0, b1, b2, b3}), frozenset({b0, b1, b2})
    return frozenset({b0, b2}), frozenset({b0})


def resolve_ltx_anchors(
    n_blocks: int,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `LTX-Video` / `LTX-2.5 22B` (`48` AV blocks, `D=128`).
    Calibrated via 48-block empirical Jacobian velocity sensitivity scan (`sigma = 0.9094`):
      - Sensitivity concentrates in two sharp ridges: input spatiotemporal registration `Blocks 0..2`
        (`B0=3.09%, B1=2.00%, B2=1.53%`) and mid-spine audio-visual core `Blocks 23..30`
        (`B24=1.55%, B27=1.49%, B23=1.46%, B26=1.36%, B28=1.36%, B30=1.34%`),
        while tail `Blocks 38..47` drop `6x-12x` lower (`0.25%..0.50%`).
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    if n_blocks <= 0:
        return frozenset(), frozenset()
    if n_blocks == 48:
        if is_qual:
            return frozenset({0, 1, 2, 23, 24, 26, 27, 28, 30}), frozenset({0, 1, 23, 24, 27, 28})
        return frozenset({0, 1, 2, 24, 27, 28}), frozenset({0, 1, 24, 27})
    b1 = min(n_blocks - 1, max(1, int(round(0.02 * n_blocks))))
    b2 = min(n_blocks - 1, int(round(0.50 * n_blocks)))
    b3 = min(n_blocks - 1, int(round(0.56 * n_blocks)))
    return (frozenset({0, b1, b2, b3}), frozenset({0, b1, b2})) if is_qual else (frozenset({0, b1, b2}), frozenset({0, b2}))


def resolve_wan_anchors(
    n_blocks: int = 30,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `Wan 2.1 / Wan 2.2` (`1.3B` 30-block, `5B` 30-block, `14B` 40-block, `D=128`).
    Calibrated via empirical 30-block Jacobian velocity sensitivity scan on `Wan 2.1 1.3B` (`sigma = 0.85`):
      - Sensitivity concentrates in `Blocks {0, 25, 1, 15, 19, 10, 12, 7}` (`B0=3.86%, B25=1.27%, B1=1.23%,
        B15=1.17%, B19=1.11%, B10=1.07%, B12=1.06%, B7=1.06%`), while tail `Blocks 26..29` drop `3x-9x`
        lower (`B26=0.66%, B27=0.49%, B29=0.45%, B28=0.40%`).
      - `Wan 14B / A14B` (`40` blocks): proportional structural ridge mapping across `40` blocks.
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    if n_blocks <= 0:
        return frozenset(), frozenset()
    if n_blocks == 30:
        if is_qual:
            return frozenset({0, 1, 7, 10, 12, 15, 19, 25}), frozenset({0, 1, 10, 15, 19, 25})
        return frozenset({0, 1, 10, 15, 19, 25}), frozenset({0, 1, 15, 19, 25})
    if n_blocks == 40:
        if is_qual:
            return frozenset({0, 1, 9, 13, 16, 20, 26, 33, 34}), frozenset({0, 1, 13, 20, 26, 34})
        return frozenset({0, 1, 13, 20, 26, 34}), frozenset({0, 1, 20, 26, 34})
    b1 = min(n_blocks - 1, max(1, int(round(0.04 * n_blocks))))
    b2 = min(n_blocks - 1, int(round(0.50 * n_blocks)))
    b3 = min(n_blocks - 1, int(round(0.63 * n_blocks)))
    b4 = min(n_blocks - 1, int(round(0.83 * n_blocks)))
    return (
        (frozenset({0, b1, b2, b3, b4}), frozenset({0, b1, b2, b3, b4}))
        if is_qual
        else (frozenset({0, b1, b2, b4}), frozenset({0, b2, b4}))
    )


def resolve_hunyuan_anchors(
    n_double: int = 54,
    n_single: int = 0,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `HunyuanVideo`:
      - `HunyuanVideo 1.5` (`54` dual-stream blocks, `0` single-stream blocks, `H=16, D=128`):
        Calibrated via 54-block empirical Jacobian velocity sensitivity scan on `8.3B`
        `HunyuanVideo-1.5` (`720p_t2v`, `sigma = 0.85`):
          Top-16: `B2=29.24%, B20=17.63%, B11=15.94%, B4=13.74%, B35=12.98%, B19=12.94%, B3=12.31%,
          B6=11.33%, B23=11.04%, B26=10.54%, B22=9.77%, B15=9.70%, B39=9.64%, B25=9.64%, B18=9.58%, B13=9.57%`,
          whereas tail `Blocks 45..53` drop up to `14.4x` lower (`B53=2.04%, B49=2.28%, B52=2.82%`).
      - `HunyuanVideo 1.0 / I2V` (`20` dual-stream + `40` single-stream = `60` blocks, `H=24, D=128`):
        Proportional early dual registration + dual-to-single transition + mid-core structural anchors.
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    total = int(n_double) + int(n_single)
    if total <= 0:
        return frozenset(), frozenset()

    # HunyuanVideo 1.5 (`54` pure dual-stream MMDiT blocks — empirically Jacobian-calibrated)
    if n_double == 54 and n_single == 0:
        if is_qual:
            return (
                frozenset({0, 2, 3, 4, 6, 11, 13, 15, 18, 19, 20, 22, 23, 25, 26, 35, 39}),
                frozenset({2, 3, 4, 6, 11, 15, 19, 20, 22, 23, 26, 35}),
            )
        return (
            frozenset({2, 3, 4, 6, 11, 19, 20, 23, 26, 35}),
            frozenset({2, 4, 11, 19, 20, 35}),
        )

    # HunyuanVideo 1.0 (`20` dual-stream + `40` single-stream = `60` hybrid blocks)
    if n_double == 20 and n_single == 40:
        if is_qual:
            return (
                frozenset({0, 2, 3, 4, 6, 11, 18, 19, 20, 22, 26, 35, 39}),
                frozenset({2, 3, 4, 11, 19, 20, 26, 35}),
            )
        return (
            frozenset({2, 4, 11, 19, 20, 26, 35}),
            frozenset({2, 4, 19, 20, 26}),
        )

    # Generic proportional anchors for custom depth variants
    mid_s: Set[int] = {0}
    late_s: Set[int] = {0}
    if total >= 2:
        mid_s.add(1)
        late_s.add(1)
    if n_single > 0 and n_double > 0:
        mid_s.add(n_double - 1)
        late_s.add(n_double - 1)
        mid_s.add(n_double)
        late_s.add(n_double)
        s_peak = n_double + min(n_single - 1, int(round(0.20 * n_single)))
        mid_s.add(s_peak)
        if is_qual:
            late_s.add(s_peak)
            mid_s.add(min(total - 1, int(round(0.50 * n_double))))
            mid_s.add(n_double + min(n_single - 1, int(round(0.45 * n_single))))
    else:
        for frac in (0.45, 0.63, 0.78, 0.90):
            idx = min(total - 1, int(round(frac * total)))
            mid_s.add(idx)
        for frac in ((0.45, 0.63, 0.85) if is_qual else (0.50, 0.80)):
            late_s.add(min(total - 1, int(round(frac * total))))
    return frozenset(mid_s), frozenset(late_s)


def resolve_cogvideox_anchors(
    n_blocks: int = 42,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `CogVideoX`:
      - `CogVideoX-5B` / `CogVideoX1.5-5B` (`42` joint `[text, video]` blocks, `H=48, D=64`):
        Calibrated via 42-block empirical Jacobian velocity sensitivity scan on
        `CogVideoX1.5-5B` (`t = 600, S_vid = 15,840`):
          Top-12: `B1=7.12%, B0=3.41%, B11=2.05%, B10=1.92%, B16=1.87%, B13=1.79%, B14=1.66%,
          B17=1.62%, B15=1.61%, B9=1.52%, B12=1.52%, B19=1.45%`, whereas upper-half `Blocks 32..40`
          drop up to `20.1x` lower (`B35=0.355%, B40=0.361%, B34=0.364%, B36=0.366%`).
      - `CogVideoX-2B` (`30` joint `[text, video]` blocks, `H=30, D=64`):
        Proportional input registration `{0, 1}` + `[21%..45%]` joint cross-modal spine.
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    if n_blocks <= 0:
        return frozenset(), frozenset()

    if n_blocks == 42:
        if is_qual:
            return (
                frozenset({0, 1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19}),
                frozenset({0, 1, 10, 11, 13, 14, 16, 17}),
            )
        return (
            frozenset({0, 1, 10, 11, 13, 16, 17}),
            frozenset({0, 1, 10, 11, 16}),
        )

    if n_blocks == 30:
        if is_qual:
            return (
                frozenset({0, 1, 7, 8, 9, 10, 11, 12, 14}),
                frozenset({0, 1, 7, 8, 10, 11}),
            )
        return (
            frozenset({0, 1, 7, 8, 11}),
            frozenset({0, 1, 8, 11}),
        )

    b1 = min(n_blocks - 1, max(1, int(round(0.03 * n_blocks))))
    b2 = min(n_blocks - 1, int(round(0.24 * n_blocks)))
    b3 = min(n_blocks - 1, int(round(0.32 * n_blocks)))
    b4 = min(n_blocks - 1, int(round(0.40 * n_blocks)))
    return (
        (frozenset({0, b1, b2, b3, b4}), frozenset({0, b1, b2, b3}))
        if is_qual
        else (frozenset({0, b1, b2, b4}), frozenset({0, b2, b4}))
    )


def resolve_minimaxh3_anchors(
    n_blocks: int = 50,
    preset: str = "Quality",
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """
    Returns `(mid_anchors, late_anchors)` for `MiniMax-H3` (`33.2B`, `50` 3D Audio-Video DiT blocks, `H=56, D=128`).
    Calibrated via 50-block empirical Jacobian velocity sensitivity scan on `MiniMax-H3` (`33.2B`,
    `sigma_vid = 0.9231, sigma_aud = 0.7500, S = 17,038` `[text | audio | video]`):
      - Sensitivity concentrates in three distinct multimodal ridges:
          1) Early audio-text-video registration `Blocks {0, 1, 2, 15}` (`B2=2.76%` [#1 Audio `3.67%`],
             `B0=2.66%` [`v=2.73%, a=2.48%`], `B1=2.46%`, `B15=2.34%` [#2 Audio `2.76%`]),
          2) Upper-mid cross-shot AV synchronization spine `Blocks {27, 29, 30, 32, 33, 35, 37, 38}`
             (`B33=2.79%` [`v=2.84%, a=2.66%`], `B38=2.78%` [#2 Video `3.23%`], `B35=2.57%`,
             `B37=2.56%` [#3 Video `2.93%`], `B30=2.56%`, `B27=2.55%` [#3 Audio `2.68%`], `B32=2.53%`, `B29=2.46%`),
          3) Pre-output video velocity projection peak `Block 47` (`B47=2.89%` [#1 Video `3.69%`, #1 Joint]),
        whereas mid/tail valleys (`B22=1.90%, B24=1.91%, B45=1.73%, B49=1.78% [aud=0.35%]`) sit `1.6x-2.1x` lower.
    """
    p = preset.strip().lower()
    is_qual = p in ("quality", "mid", "auto")
    if n_blocks <= 0:
        return frozenset(), frozenset()
    if n_blocks == 50:
        if is_qual:
            return (
                frozenset({0, 1, 2, 15, 27, 29, 30, 32, 33, 35, 37, 38, 47}),
                frozenset({0, 2, 27, 30, 33, 35, 37, 38, 47}),
            )
        return (
            frozenset({0, 2, 27, 33, 35, 38, 47}),
            frozenset({0, 2, 33, 38, 47}),
        )
    b1 = min(n_blocks - 1, max(1, int(round(0.04 * n_blocks))))
    b2 = min(n_blocks - 1, int(round(0.54 * n_blocks)))
    b3 = min(n_blocks - 1, int(round(0.66 * n_blocks)))
    b4 = min(n_blocks - 1, int(round(0.76 * n_blocks)))
    b5 = min(n_blocks - 1, int(round(0.94 * n_blocks)))
    return (
        (frozenset({0, b1, b2, b3, b4, b5}), frozenset({0, b1, b3, b4, b5}))
        if is_qual
        else (frozenset({0, b1, b3, b4, b5}), frozenset({0, b3, b5}))
    )


class RayStepScheduler:
    """
    Step-aware & Jacobian-anchor-calibrated routing policy for 2D Image and 3D Video DiTs.
    """

    def __init__(
        self,
        family: str = "flux2",
        preset: str = "Quality",
        mid_anchors: Optional[Iterable[int]] = None,
        late_anchors: Optional[Iterable[int]] = None,
        is_3d: bool = False,
        auto_dense_max_bricks: int = 24,
        max_dense_anchor_bricks: int = 384,
        flow_shift: Optional[float] = None,
    ) -> None:
        self.family = family.strip().lower()
        self.preset = preset.strip().lower()
        self.is_all_dense = self.preset in ("dense", "densemma", "exact")
        self.is_qual = self.preset in ("quality", "mid", "auto")
        self.is_auto = self.preset == "auto"
        self.is_3d = bool(is_3d)
        self.auto_dense_max_bricks = int(auto_dense_max_bricks)
        self.max_dense_anchor_bricks = int(max_dense_anchor_bricks)
        self.flow_shift: Optional[float] = float(flow_shift) if flow_shift is not None else None

        self.mid_anchors: FrozenSet[int] = frozenset(mid_anchors) if mid_anchors is not None else frozenset()
        self.late_anchors: FrozenSet[int] = (
            frozenset(late_anchors) if late_anchors is not None else self.mid_anchors
        )

    @classmethod
    def for_flux2(
        cls,
        n_double: int,
        n_single: int,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_flux2_anchors(n_double, n_single, preset=preset)
        is_q = preset.strip().lower() in ("quality", "mid", "auto")
        return cls(
            family="flux2",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=False,
            auto_dense_max_bricks=76 if is_q else 28,
            max_dense_anchor_bricks=384,
        )

    @classmethod
    def for_krea(
        cls,
        n_blocks: int = 28,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
        is_raw: bool = False,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_krea_anchors(n_blocks, preset=preset, is_raw=is_raw)
        is_q = preset.strip().lower() in ("quality", "mid", "auto")
        return cls(
            family="krea_raw" if is_raw else "krea",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=False,
            auto_dense_max_bricks=80 if is_q else 28,
            max_dense_anchor_bricks=320,
        )

    @classmethod
    def for_zimage(
        cls,
        n_noise_refiner: int = 2,
        n_layers: int = 30,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
        flow_shift: float = 3.0,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_zimage_anchors(
                n_noise_refiner, n_layers, preset=preset, flow_shift=flow_shift
            )
        is_q = preset.strip().lower() in ("quality", "mid", "auto")
        return cls(
            family="zimage",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=False,
            auto_dense_max_bricks=76 if is_q else 28,
            max_dense_anchor_bricks=320,
            flow_shift=flow_shift,
        )

    @classmethod
    def for_qwen_image(
        cls,
        n_blocks: int = 32,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_qwen_image_anchors(n_blocks, preset=preset)
        is_q = preset.strip().lower() in ("quality", "mid", "auto")
        return cls(
            family="qwen_image",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=False,
            auto_dense_max_bricks=76 if is_q else 28,
            max_dense_anchor_bricks=320,
        )

    @classmethod
    def for_moss(
        cls,
        n_blocks: int = 42,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
        flow_shift: float = 5.0,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_moss_anchors(n_blocks, preset=preset)
        is_q = preset.strip().lower() in ("quality", "mid", "auto")
        return cls(
            family="moss",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=False,
            auto_dense_max_bricks=76 if is_q else 28,
            max_dense_anchor_bricks=320,
            flow_shift=flow_shift,
        )

    @classmethod
    def for_sd3(
        cls,
        n_blocks: int = 38,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_sd3_anchors(n_blocks, preset=preset)
        return cls(
            family="sd3",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=False,
            auto_dense_max_bricks=28,
            max_dense_anchor_bricks=192,
        )

    @classmethod
    def for_ltx(
        cls,
        n_blocks: int = 48,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_ltx_anchors(n_blocks, preset=preset)
        return cls(
            family="ltx",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=True,
            auto_dense_max_bricks=32,
            max_dense_anchor_bricks=384,
        )

    @classmethod
    def for_wan(
        cls,
        n_blocks: int = 30,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_wan_anchors(n_blocks, preset=preset)
        return cls(
            family="wan",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=True,
            auto_dense_max_bricks=32,
            max_dense_anchor_bricks=384,
        )

    @classmethod
    def for_hunyuan(
        cls,
        n_double: int = 54,
        n_single: int = 0,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_hunyuan_anchors(n_double, n_single, preset=preset)
        return cls(
            family="hunyuan15" if n_single == 0 else "hunyuan",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=True,
            auto_dense_max_bricks=32,
            max_dense_anchor_bricks=384,
            flow_shift=7.0,
        )

    @classmethod
    def for_cogvideox(
        cls,
        n_blocks: int = 42,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_cogvideox_anchors(n_blocks, preset=preset)
        return cls(
            family="cogvideox",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=True,
            auto_dense_max_bricks=32,
            max_dense_anchor_bricks=384,
        )

    @classmethod
    def for_minimaxh3(
        cls,
        n_blocks: int = 50,
        preset: str = "Quality",
        dense_blocks: Optional[Iterable[int]] = None,
        flow_shift: float = 12.0,
    ) -> "RayStepScheduler":
        if dense_blocks is not None:
            mid_a = frozenset(int(x) for x in dense_blocks)
            late_a = mid_a
        else:
            mid_a, late_a = resolve_minimaxh3_anchors(n_blocks, preset=preset)
        return cls(
            family="minimaxh3",
            preset=preset,
            mid_anchors=mid_a,
            late_anchors=late_a,
            is_3d=True,
            auto_dense_max_bricks=32,
            max_dense_anchor_bricks=768,
            flow_shift=flow_shift,
        )

    def resolve_2d(
        self,
        block_idx: int,
        sigma: float,
        num_bricks: int,
        img_seq_len: int,
    ) -> RayBlockPlan:
        """Resolve 2D Image DiT block execution plan `(dense_mode, 0, rh, rw, margin, cap)`."""
        n_brk = int(num_bricks)
        if self.is_all_dense or n_brk <= self.auto_dense_max_bricks:
            return RayBlockPlan(True, 0, 1, 1, 1.40, 0)

        if self.is_auto and int(img_seq_len) <= 4352:
            return RayBlockPlan(True, 0, 1, 1, 1.40, 0)

        raw_sig = float(sigma)
        sig = raw_sig
        if (
            self.family in ("zimage", "lumina2")
            and self.flow_shift is not None
            and self.flow_shift > 0.0
            and abs(self.flow_shift - 3.0) > 1e-4
            and 0.0 < raw_sig < 0.999999
        ):
            # Möbius inverse from arbitrary `flow_shift` (e.g. Base `6.0`) onto canonical `shift_ref = 3.0`:
            #   u = sigma / (alpha - (alpha - 1) * sigma)  =>  sigma_3 = 3 * sigma / (alpha + (3 - alpha) * sigma)
            alpha = self.flow_shift
            sig = max(0.0, min(1.0, (3.0 * raw_sig) / max(1e-12, alpha + (3.0 - alpha) * raw_sig)))
        elif (
            self.family in ("moss", "moss_image")
            and self.flow_shift is not None
            and self.flow_shift > 0.0
            and abs(self.flow_shift - 5.0) > 1e-4
            and 0.0 < raw_sig < 0.999999
        ):
            # Möbius inverse from arbitrary `flow_shift` onto MOSS-Image canonical `shift_ref = 5.0`:
            alpha = self.flow_shift
            sig = max(0.0, min(1.0, (5.0 * raw_sig) / max(1e-12, alpha + (5.0 - alpha) * raw_sig)))

        dense_cut, mid_cut = compute_phase_sigma_cuts(self.family, self.is_qual, img_seq_len)
        can_dense_anchor = (n_brk <= self.max_dense_anchor_bricks)

        # Stage A: High-noise symmetry-breaking
        if sig >= dense_cut or raw_sig >= 0.995:
            return RayBlockPlan(True, 0, 1, 1, 1.40, 0)

        is_mid = (sig >= mid_cut)
        anchors = self.mid_anchors if is_mid else self.late_anchors
        if block_idx in anchors:
            if can_dense_anchor:
                return RayBlockPlan(True, 0, 1, 1, 1.40, 0)
            cap_anc = min(n_brk, min(160, max(64, int(round(0.50 * n_brk)))))
            return RayBlockPlan(False, 0, 2, 2, 1.45, cap_anc)

        if self.is_qual:
            if self.family in ("krea", "krea_raw"):
                margin = 1.36 if is_mid else 1.18
                cap = min(n_brk, min(144, max(44, int(round(0.35 * n_brk)))))
                return RayBlockPlan(False, 0, 2, 2, margin, cap)

            if self.family in ("zimage", "lumina2"):
                margin = 1.38 if is_mid else 1.22
                cap = min(n_brk, min(136, max(40, int(round((0.40 if is_mid else 0.30) * n_brk)))))
                return RayBlockPlan(False, 0, 2, 2, margin, cap)

            if self.family in ("qwen_image", "qwen_image21", "qwen"):
                margin = 1.36 if is_mid else 1.20
                cap = min(n_brk, min(140, max(42, int(round((0.42 if is_mid else 0.32) * n_brk)))))
                return RayBlockPlan(False, 0, 2, 2, margin, cap)

            if self.family in ("moss", "moss_image"):
                margin = 1.40 if is_mid else 1.25
                cap = min(n_brk, min(152 if is_mid else 120, max(48, int(round((0.48 if is_mid else 0.36) * n_brk)))))
                return RayBlockPlan(False, 0, 2, 2, margin, cap)

            rh = 2 if (n_brk >= 64 or self.family in ("flux2", "klein")) else 1
            rw = rh
            margin = 1.42 if is_mid else 1.28
            frac = 0.60 if is_mid else 0.48
            ceil_cap = 136 if is_mid else 108
            cap = min(n_brk, min(ceil_cap, max(36, int(round(frac * n_brk)))))
            return RayBlockPlan(False, 0, rh, rw, margin, cap)

        # ---- Preset: "Fast" ----
        if self.family == "krea_raw":
            rh_kr = 2 if is_mid else 1
            margin = 1.20 if is_mid else 1.04
            cap = min(n_brk, min(112, max(32, int(round(0.26 * n_brk)))))
            return RayBlockPlan(False, 0, rh_kr, rh_kr, margin, cap)

        if self.family == "krea":
            margin = 1.08 if is_mid else 0.88
            cap = min(n_brk, min(96, max(28, int(round(0.21 * n_brk)))))
            return RayBlockPlan(False, 0, 1, 1, margin, cap)

        if self.family in ("zimage", "lumina2"):
            margin = 1.15 if is_mid else 1.00
            cap = min(n_brk, min(80, max(28, int(round((0.24 if is_mid else 0.18) * n_brk)))))
            return RayBlockPlan(False, 0, 1, 1, margin, cap)

        if self.family in ("qwen_image", "qwen_image21", "qwen"):
            margin = 1.22 if is_mid else 1.06
            cap = min(n_brk, min(92, max(32, int(round((0.26 if is_mid else 0.20) * n_brk)))))
            return RayBlockPlan(False, 0, 1, 1, margin, cap)

        if self.family in ("moss", "moss_image"):
            rh_m = 2 if is_mid else 1
            margin = 1.26 if is_mid else 1.08
            cap = min(n_brk, min(112 if is_mid else 84, max(34, int(round((0.32 if is_mid else 0.22) * n_brk)))))
            return RayBlockPlan(False, 0, rh_m, rh_m, margin, cap)

        rh = 2 if is_mid else 1
        rw = rh
        margin = 1.28 if is_mid else 1.12
        frac = 0.46 if is_mid else 0.35
        ceil_cap = 96 if is_mid else 68
        cap = min(n_brk, min(ceil_cap, max(26, int(round(frac * n_brk)))))
        return RayBlockPlan(False, 0, rh, rw, margin, cap)

    def resolve_3d(
        self,
        block_idx: int,
        sigma: float,
        num_bricks: int,
        seq_len: int,
        grid_t: int = 1,
        num_sun_bricks: int = 0,
    ) -> RayBlockPlan:
        """Resolve 3D Video DiT block execution plan `(dense_mode, rt, rh, rw, margin, cap)`."""
        n_brk = int(num_bricks)
        if self.is_all_dense or n_brk <= self.auto_dense_max_bricks:
            return RayBlockPlan(True, 1, 1, 1, 1.40, 0)

        raw_sig = float(sigma)
        sig = raw_sig
        gt = max(1, int(grid_t))
        fam_3d = (
            self.family
            if self.family
            in (
                "ltx",
                "video3d",
                "wan",
                "wan21",
                "wan22",
                "hunyuan",
                "hunyuan15",
                "hunyuan_video",
                "cogvideox",
                "cogvideo",
                "cogvideox15",
                "minimaxh3",
                "minimax_h3",
                "minimax",
            )
            else "ltx"
        )
        is_minimaxh3 = fam_3d in ("minimaxh3", "minimax_h3", "minimax")
        if (
            is_minimaxh3
            and self.flow_shift is not None
            and self.flow_shift > 0.0
            and abs(self.flow_shift - 12.0) > 1e-4
            and 0.0 < raw_sig < 0.999999
        ):
            # Möbius inverse from custom `flow_shift` onto canonical MiniMax-H3 `video_shift = 12.0`:
            alpha = self.flow_shift
            sig = max(0.0, min(1.0, (12.0 * raw_sig) / max(1e-12, alpha + (12.0 - alpha) * raw_sig)))

        if is_minimaxh3:
            dense_cut, mid_cut = compute_phase_sigma_cuts("minimaxh3", self.is_qual, seq_len)
            if sig >= dense_cut or raw_sig >= 0.995:
                return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
            is_mid = (sig >= mid_cut)
            anchors = self.mid_anchors if is_mid else self.late_anchors
            if block_idx in anchors:
                if n_brk <= self.max_dense_anchor_bricks:
                    return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
                sun_b_anc = max(0, int(num_sun_bricks))
                vid_b_anc = max(1, n_brk - sun_b_anc)
                cap_anc = min(n_brk, sun_b_anc + min(512, max(128, int(round(0.45 * vid_b_anc)))))
                return RayBlockPlan(False, 2, 2, 1, 1.48, cap_anc)

            # Separate global Sun prefix bricks (`[text | keyframe_cond | audio]`, always in `must_keep`)
            # from 3D `(2, 4, 8)` target video bricks so `eff_cap - must_keep` never starves semantic routing!
            sun_b = max(0, int(num_sun_bricks))
            vid_b = max(1, n_brk - sun_b)
            if self.is_qual:
                rt_q = 2 if (is_mid and gt >= 16) else 1
                rh_q = 2
                margin_q = 1.48 if is_mid else 1.34
                frac_q = 0.36 if is_mid else 0.28
                vid_cap_q = min(vid_b, min(512 if is_mid else 416, max(96, int(round(frac_q * vid_b)))))
                return RayBlockPlan(False, rt_q, rh_q, 1, margin_q, min(n_brk, sun_b + vid_cap_q))

            rt_f = 1
            margin_f = 1.32 if is_mid else 1.18
            frac_f = 0.22 if is_mid else 0.16
            vid_cap_f = min(vid_b, min(320 if is_mid else 240, max(56, int(round(frac_f * vid_b)))))
            return RayBlockPlan(False, rt_f, 1, 1, margin_f, min(n_brk, sun_b + vid_cap_f))

        is_hunyuan = fam_3d in ("hunyuan", "hunyuan15", "hunyuan_video")
        is_cogvideo = fam_3d in ("cogvideox", "cogvideo", "cogvideox15")
        is_iso_rh2 = is_hunyuan or is_cogvideo
        use_own_fast_anc = fam_3d in (
            "wan",
            "wan21",
            "wan22",
            "hunyuan",
            "hunyuan15",
            "hunyuan_video",
            "cogvideox",
            "cogvideo",
            "cogvideox15",
        )
        dense_cut, mid_cut = compute_phase_sigma_cuts(fam_3d, self.is_qual, seq_len)
        is_mid = (sig >= mid_cut)

        # 1. Long-horizon low/mid-res Pass 1 (`grid_t >= 25` & `seq_len <= 40960`, e.g. Two-Pass Pass 1
        #    `672x384` up to 50s or `960x544` up to 25s):
        #    Pass 1 determines 100% of global shot transitions and 3D character turns at 1/16th the
        #    attention FLOPs of full-res Pass 2. Never misroute long low-res timelines into short-clip caps!
        if gt >= 25 and seq_len <= 40960:
            if self.is_qual:
                if seq_len <= 32768 or sig >= 0.900:
                    return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
                if block_idx in self.mid_anchors:
                    return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
                cap_p1 = min(n_brk, max(128, int(round(0.42 * n_brk))))
                return RayBlockPlan(False, 4, 2 if is_hunyuan else 1, 1, 1.46, cap_p1)
            if sig >= dense_cut:
                return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
            fast_p1_anc = (self.mid_anchors if is_mid else self.late_anchors) if use_own_fast_anc else (
                frozenset({0, 1, 24, 27}) if is_mid else frozenset({0, 1, 24})
            )
            if block_idx in fast_p1_anc:
                return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
            rt_p1 = 3 if is_mid else 2
            margin_p1 = 1.35 if is_mid else 1.20
            cap_p1_f = min(n_brk, max(96, int(round((0.30 if is_mid else 0.24) * n_brk))))
            return RayBlockPlan(False, rt_p1, 1, 1, margin_p1, cap_p1_f)

        # 2. Short standard clips (`grid_t < 25` & `seq_len <= 24576`, e.g. 1s..7.5s @ 1344x768)
        if seq_len <= 24576 and gt < 25:
            if sig >= dense_cut:
                return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
            anchors = self.mid_anchors if is_mid else self.late_anchors
            if block_idx in anchors:
                return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
            if self.is_qual:
                rt_s = 2 if (is_mid and gt >= 10) else 1
                rh_s = 2 if is_iso_rh2 else 1
                margin = 1.48 if (is_iso_rh2 and is_mid) else (1.44 if is_mid else 1.28)
                frac_s = (0.38 if is_mid else 0.32) if is_iso_rh2 else (0.34 if is_mid else 0.28)
                cap = min(n_brk, min(224 if is_mid else 176, max(72, int(round(frac_s * n_brk)))))
                return RayBlockPlan(False, rt_s, rh_s, 1, margin, cap)
            rt = 1 if (is_mid or is_iso_rh2) else 0
            margin = 1.32 if is_mid else 1.16
            frac_f = (0.26 if is_mid else 0.20) if is_iso_rh2 else (0.24 if is_mid else 0.18)
            cap = min(n_brk, min(144 if is_mid else 108, max(48, int(round(frac_f * n_brk)))))
            return RayBlockPlan(False, rt, 1, 1, margin, cap)

        # 3. Long & Ultra-Long full-context video (`seq_len > 24576` or `grid_t >= 25`, e.g. 8s..35s+ @ 1344x768 / FHD,
        #    or HunyuanVideo 1.5 / CogVideoX 1.5 high-res 720p/768p):
        if sig >= dense_cut:
            return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
        if self.is_qual:
            long_anc = self.mid_anchors if is_mid else self.late_anchors
            if block_idx in long_anc:
                return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
            rt_q = 3 if (is_mid and gt >= 25) else (2 if (is_mid or gt >= 25) else 1)
            # For `(2, 4, 8)` bricks, `rh = 2, rw = 1` gives an isotropic `20 x 24` spatial fine window (`5*4` rows x `3*8` cols).
            rh_q = 2 if is_iso_rh2 else 1
            margin_q = (1.52 if is_mid else 1.38) if is_iso_rh2 else (1.50 if is_mid else 1.34)
            frac_q = (0.38 if is_mid else 0.30) if is_iso_rh2 else (0.32 if is_mid else 0.26)
            ceil_q = 640 if is_iso_rh2 else 576
            cap_q = min(n_brk, min(ceil_q, max(112, int(round(frac_q * n_brk)))))
            return RayBlockPlan(False, rt_q, rh_q, 1, margin_q, cap_q)

        fast_anc = (self.mid_anchors if is_mid else self.late_anchors) if use_own_fast_anc else (
            frozenset({0, 1, 24, 27}) if is_mid else frozenset({0, 1, 24})
        )
        if block_idx in fast_anc:
            return RayBlockPlan(True, 1, 1, 1, 1.40, 0)
        rt_f = 2 if (is_mid and gt >= 25) else 1
        margin_f = (1.38 if is_mid else 1.22) if is_iso_rh2 else (1.35 if is_mid else 1.18)
        frac_f = (0.26 if is_mid else 0.20) if is_iso_rh2 else (0.22 if is_mid else 0.16)
        ceil_f = 448 if is_iso_rh2 else 384
        cap_f = min(n_brk, min(ceil_f, max(72, int(round(frac_f * n_brk)))))
        return RayBlockPlan(False, rt_f, 1, 1, margin_f, cap_f)
