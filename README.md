# Ray Attention (`ray_attn`)

**Spatiotemporal Block-Multipole Tensor-Core Attention (`INT8` / `WHT-FP8` / `SM120a WHT-NVFP4` / `SM100a tcgen05` QK + `FP8 E4M3` / `NVFP4` / `SM80 BF16` PV + Optional `WHT-FP8` Backward, `D ∈ {64, 96, 128, 256}`, Packed `cu_seqlens` & 32-Region Masks) for 2D Image & 3D Video Diffusion Transformers**

`ray_attn` combines **3D `(2, 4, 8)` / 2D `(1, 8, 8)` geometric brick tiling**, **Adaptive Per-Head Tensor-Core routing**, **100% Softmax-mass-conserving 2-Tier Barnes-Hut Multipoles**, and **end-to-end fused `RMSNorm + RoPE + Gate + Scatter` kernels** across NVIDIA **`SM80+` (Ampere `A100` / `RTX 30`-series, Ada `RTX 40`-series, Hopper `H100`, Data-Center Blackwell `SM100a` `B200`/`B300`, and Consumer Blackwell `SM120a` `RTX 50`-series)** GPUs.

---

## LTX-2.5 Video Generation Speed Comparison

Measured end-to-end on **`LTX-2.5 22B`** (`INT8 ConvRot` DiT, `48` Transformer blocks, `H = 32`, `D = 128`, `BF16` activations) generating **`1344 × 768` (`768p` widescreen) @ `25 fps`** across `5s` (`129f` / `17.1K` tokens), `20s` (`497f` / `63.5K` tokens), `30s` (`753f` / `95.8K` tokens, `8` Euler steps), and **`30s` Two-Pass** (`672 × 384` [`8` steps] → `2×` Latent Upscale → `1344 × 768` [`3` steps]):

- **Test System:** **NVIDIA GeForce RTX 5090** (`32 GB GDDR7`, Blackwell `SM120a`), **CUDA `13.2`**, **PyTorch `2.13.0+cu132`**, **Python `3.13.14`**
- **Backends Compared:**
  - **`SDPA`** — PyTorch Native `scaled_dot_product_attention` (`cuDNN 9` Blackwell backend)
  - **`FLASH`** — FlashAttention-2 (`flash-attn 2.8.4`)
  - **`SAGE`** — SageAttention (`2.2`)
  - **`CK`** — Comfy Kitchen (`int8_attention`)
  - **`RAY-D`** — Ray Attention (`preset="Dense"` — 100% dense Tensor-Core MMA)
  - **`RAY-Q`** — Ray Attention (`preset="Quality"` — dense warmup + 2-Tier Barnes-Hut Multipoles)
  - **`RAY-S`** — Ray Attention (`preset="Fast"` — sparse + multipole cone for maximum throughput)

### Drop-In Attention Benchmark

Pure functional `ray_attention(...)` replacement (swapping only the attention operator with zero model/block hooks, identical to `SDPA`, `FLASH`, `SAGE`, and `CK`):

| Workload (`1344 × 768` @ `25 fps`) | `SDPA` | `FLASH` | `SAGE` | `CK` | `RAY-D` | **`RAY-Q`** | **`RAY-S`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5s` Video** (`129f`, `8` st) | `18.26 s` | `16.71 s` | `11.43 s` | `11.68 s` | `11.85 s` | **`11.35 s`** | `11.36 s` |
| **`20s` Video** (`497f`, `8` st) | `143.11 s` | `146.26 s` | `73.73 s` | `74.26 s` | `76.08 s` | **`67.84 s`** | `68.04 s` |
| **`30s` Video** (`753f`, `8` st) | `302.13 s` | `310.97 s` | `242.58 s` | `239.56 s` | `155.04 s` | `128.73 s` | **`128.72 s`** |
| **`30s` Two-Pass** (`672×384` → `1344×768`) | `178.94 s` | `229.05 s` | `107.35 s` | `124.47 s` | `81.06 s` | `49.14 s` | **`49.12 s`** |
| **`30s` Peak DiT VRAM** | `28.07 GiB` | `28.07 GiB` | `28.79 GiB` | `28.07 GiB` | `28.14 GiB` | `28.18 GiB` | `28.18 GiB` |

### Model Integrated Benchmark

One-line `install_ltx_attention(...)` DiT integration (fusing `RMSNorm + 3D RoPE + Gate`, pre-packing 6D `FP32` RoPE, protecting Jacobian structural anchor blocks in `RAY-Q`, and applying `RayStepScheduler` active-brick caps in `RAY-S`):

| Workload (`1344 × 768` @ `25 fps`) | `SDPA` | `FLASH` | `SAGE` | `CK` | `RAY-D` | **`RAY-Q`** | **`RAY-S`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5s` Video** (`129f`, `8` st) | `18.26 s` | `16.71 s` | `11.43 s` | `11.68 s` | `11.78 s` | `11.40 s` | **`11.08 s`** |
| **`20s` Video** (`497f`, `8` st) | `143.11 s` | `146.26 s` | `73.73 s` | `74.26 s` | `76.07 s` | **`69.33 s`** | **`63.89 s`** |
| **`30s` Video** (`753f`, `8` st) | `302.13 s` | `310.97 s` | `242.58 s` | `239.56 s` | `154.47 s` | **`136.28 s`** | **`122.96 s`** |
| **`30s` Two-Pass** (`672×384` → `1344×768`) | `178.94 s` | `229.05 s` | `107.35 s` | `124.47 s` | `77.20 s` | **`58.91 s`** | **`51.34 s`** |
| **`20s` Self-Attn Kernel** (`63.5K` tok) | `288.70 ms` | `302.10 ms` | `116.56 ms` | `113.45 ms` | `119.47 ms` | **`38.08 ms`** | **`35.62 ms`** |
| **`30s` Peak DiT VRAM** | `28.07 GiB` | `28.07 GiB` | `28.79 GiB` | `28.07 GiB` | **`26.31 GiB`** | **`26.36 GiB`** | **`26.36 GiB`** |

> **Notes:** On RTX 5090 (`SM120a`) with `CUDA 13.2` / `PyTorch 2.13.0+cu132`, `SDPA` dispatches native `cuDNN 9` Blackwell FMHA (`288.70 ms` at `S = 63,504`; PyTorch's fallback `EFFICIENT_ATTENTION` takes `723.59 ms`), while `flash-attn 2.8.4` runs `SM80`/`SM89` PTX compatibility kernels (`302.10 ms`). At **`30s` (`95.8K` tokens)**, non-integrated `28.1–28.8 GiB` allocations push `SDPA`, `FLASH`, `SAGE`, and `CK` against the `32 GB` GDDR7 WDDM boundary, whereas **`RAY-Q` / `RAY-S`** finish **`30s` Two-Pass in `49.1–58.9 s`** (**`3.0×–3.6×` faster than `SDPA`**, **`1.8×–2.2×` faster than `SAGE`**, and **`2.1×–2.5×` faster than `CK`**) while **Model Integrated** saves **`-1.8 to -2.4 GiB`** of peak DiT VRAM (`26.36 GiB`).

---

## Requirements

- **GPU:** NVIDIA Ampere (`SM80`/`SM86`, A100 / RTX 30-series), Ada Lovelace (`SM89`, RTX 40-series), Hopper (`SM90`, H100), or Blackwell (`SM100a` B200/B300 & `SM120a` RTX 50-series)
- **Software:** Python `>= 3.10`, PyTorch `>= 2.2` with CUDA `>= 12.1` (`>= 12.8` for `SM100a`/`SM120a`), and `nvcc` + C++20 compiler (MSVC `>= 19.38` on Windows or GCC `>= 11` on Linux)

---

## Installation (Two Ways)

### Option A: Zero-Install Drop-In (Copy / Submodule Directly Into Any Project)
No `pip install` step is required. Simply clone or copy this repository into your project (e.g. `third_party/ray_attn` or `vendor/ray_attn`), add its root folder to `sys.path`, and `import ray_attn`. On first call, `ray_attn` automatically compiles and caches a native `.pyd`/`.so` inside `ray_attn/_bin/` (auto-discovering `CUDA_HOME` / `CUDA_PATH` / `nvcc` and standard C++20 compiler toolchains).

### Option B: Pre-Built `cp310-abi3` CUDA Wheel or Ahead-of-Time `pip` Install
A single PEP-384 Stable-ABI (`cp310-abi3`) wheel (`ray_attn-<ver>+cu<CUDA>torch<TORCH>-cp310-abi3-<platform>.whl`) runs across **Python `3.10`, `3.11`, `3.12`, `3.13`, and `3.14+`** without recompiling (`0` `pybind11` / `libtorch_python` coupling):
```bash
# Build a local cp310-abi3 +cu<CUDA>torch<TORCH> wheel (Windows PowerShell or Linux Bash):
./scripts/build_wheel.ps1          # Windows -> dist/ray_attn-1.0.0+cu130torch2.14-cp310-abi3-win_amd64.whl
./scripts/build_wheel.sh           # Linux   -> dist/ray_attn-1.0.0+cu130torch2.14-cp310-abi3-linux_x86_64.whl

# Or editable install directly from source:
pip install --no-build-isolation -e .
```
*(To install pure-Python files only and defer CUDA compilation to first runtime import, set `RAY_ATTN_SKIP_CUDA_BUILD=1 pip install --no-build-isolation -e .`.)*

---

## Quickstart Usage

### 1. Drop-In Functional Attention (`NHD` or `HND`, 2D Images or 3D Video)
```python
import torch
from ray_attn import ray_attention

# 3D Video: [B, S, H, D] ("NHD", zero-copy) or [B, H, S, D] ("HND")
q = torch.randn(1, 17 * 24 * 42, 32, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)

out = ray_attention(q, k, v, grid_size=(17, 24, 42), tensor_layout="NHD")

# Autoregressive / Block-Causal 3D Video (e.g. CausVid / Streaming DMD / MAGI, B_f = 3 latent frames):
out_causal = ray_attention(q, k, v, grid_size=(17, 24, 42), causal_block_frames=3)

# 2D Image (4 MP = 128x128 patches, with 4:1 GQA and 48 prefix text tokens):
q_img = torch.randn(1, 48 + 128 * 128, 48, 128, device="cuda", dtype=torch.bfloat16)
k_img = torch.randn(1, 48 + 128 * 128, 12, 128, device="cuda", dtype=torch.bfloat16)
v_img = torch.randn_like(k_img)

out_img = ray_attention(
    q_img, k_img, v_img,
    grid_hw=(128, 128),
    num_sink_tokens=-48,  # negative = prefix Sun tokens; positive = suffix Sun tokens
)

# Extended Head Dimensions (D=64, 96, 128, 256), Native WHT+FP8 QK, & Fused FP8 Epilogue:
q_256 = torch.randn(1, 16 * 32 * 32, 16, 256, device="cuda", dtype=torch.bfloat16)
out_fp8, out_scale = ray_attention(
    q_256, q_256, q_256,
    grid_size=(16, 32, 32),
    qk_fp8=True,       # Native WHT_D + FP8 E4M3 Q @ K^T Tensor-Core inner loop
    return_fp8=True,   # Fused Stage-C float8_e4m3fn + float32 [B, S, H] scale epilogue
)

# High-Resolution 4 MP & Long-Video LoRA Training with WHT + FP8 Backward GEMMs:
q_lora = torch.randn(1, 128 * 128, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k_lora = torch.randn_like(q_lora, requires_grad=True)
v_lora = torch.randn_like(q_lora, requires_grad=True)
loss = ray_attention(q_lora, k_lora, v_lora, grid_hw=(128, 128), qk_fp8=True, bwd_fp8=True).pow(2).mean()
loss.backward()

# Packed Variable-Length Multi-Resolution Batching + 32-Region Prompt Masking:
from ray_attn import build_regional_allow_mask, ray_varlen_attention

cu_seqlens = torch.tensor([0, 32 * 32, 32 * 32 + 64 * 64], device="cuda", dtype=torch.int32)
q_pack = torch.randn(int(cu_seqlens[-1]), 24, 128, device="cuda", dtype=torch.bfloat16)
out_pack = ray_varlen_attention(
    q_pack, q_pack, q_pack,
    cu_seqlens=cu_seqlens,
    grid_sizes=[(1, 32, 32), (1, 64, 64)],
    max_active_bricks=64,
)

# Compositional Regional Masking (Region 0 = global base, Regions 1..31 = isolated subjects):
region_ids = torch.zeros((1, 128 * 128), device="cuda", dtype=torch.int32)
region_ids[:, : 64 * 128] = 1
region_ids[:, 64 * 128 :] = 2
allow_mask = build_regional_allow_mask(num_regions=3, base_bidirectional=True, self_attend=True, device="cuda")
out_reg = ray_attention(q_lora, k_lora, v_lora, grid_hw=(128, 128), region_ids=region_ids, region_allow_mask=allow_mask)

# Blackwell SM120a WHT-NVFP4 (`OMMA.SF.16864`) Inner Loop with Outlier Compensation:
out_pv_fp4 = ray_attention(q, k, v, grid_size=(17, 24, 42), pv_fp4=True)  # WHT-INT8 QK + NVFP4 PV
out_nvfp4  = ray_attention(q, k, v, grid_size=(17, 24, 42), nvfp4=True)   # 4-Stage TMA WHT-NVFP4 QK + NVFP4 PV
```

### 2. One-Line Model Integrations (`FLUX.2 / Klein`, `MOSS-Image`, `Qwen-Image`, `Z-Image`, `LTX-2.5`, `Wan 2.1 / 2.2`, `HunyuanVideo 1.0 / 1.5`, `CogVideoX`, `MiniMax-H3`, `SD 3.5`, `Krea 2`)
```python
from ray_attn import (
    install_cogvideox_attention,
    install_flux2_attention,
    install_hunyuan_attention,
    install_krea_attention,
    install_ltx_attention,
    install_minimaxh3_attention,
    install_moss_attention,
    install_qwen_image_attention,
    install_sd3_attention,
    install_wan_attention,
    install_zimage_attention,
)

# 1. FLUX.2 & FLUX.2 [klein] 4B / 9B (`D=128`, Hybrid Double+Single Stream)
install_flux2_attention(flux2_dit, preset="Quality")

# 2. MOSS-Image Base & SFT (`42`-Block Single-Stream Joint `[image, text]`, `D=128`, `shift=5.0`)
install_moss_attention(moss_pipe.transformer, preset="Quality")

# 3. Qwen-Image 2.1 Turbo / Base (`7B`, Prefix-KV Single-Stream) & Qwen-Image 1.0 (`20B`, Dual-Stream)
install_qwen_image_attention(qwen_dit, preset="Quality")

# 4. Z-Image Turbo / Base (`6B`, `30:30` MHA, `D=128`, Suffix-Sun Caption Routing)
install_zimage_attention(zimage_dit, preset="Quality")

# 5. LTX-Video / LTX-2.5 22B (`preset`: "Quality" | "Fast" | "Dense")
install_ltx_attention(ltx_transformer, preset="Quality")

# 6. Wan 2.1 / Wan 2.2 (`1.3B`, `5B`, `14B`, `A14B` — Diffusers, DiffSynth, or Official Wan-AI; optional `causal_block_frames=3`)
install_wan_attention(wan_transformer, preset="Quality")

# 7. HunyuanVideo 1.0 (T2V / I2V) & HunyuanVideo 1.5 (T2V / I2V / SR) — Diffusers or ComfyUI
install_hunyuan_attention(hunyuan_transformer, preset="Quality")

# 8. CogVideoX 2B / 5B / 1.5-5B (T2V / I2V, `D=64`) — Diffusers or ComfyUI
install_cogvideox_attention(cogvideox_transformer, preset="Quality")

# 9. MiniMax-H3 33.2B 3D Audio-Video DiT (`T2VA` / `I2VA` / `FL2VA` / `Ref2VA`, `H=56, D=128`, Partial-96 3D RoPE)
install_minimaxh3_attention(minimaxh3_transformer, preset="Quality")

# 10. Diffusers Stable Diffusion 3 / 3.5 (`D=64`, works with `fuse_qkv_projections()`)
sd3_transformer.fuse_qkv_projections()
install_sd3_attention(sd3_transformer, preset="Quality")  # or "Dense" for <=1024x1024

# 11. Krea 2 SingleStreamDiT (`12.82B`, `4:1` GQA, `D=128`)
install_krea_attention(krea_mmdit, preset="Quality")
```

### 3. Out-of-Core `100K – 300K+` Token Streaming from Pinned CPU RAM
```python
from ray_attn import ray_out_of_core_attention

# Full Q, K, V live in pinned CPU RAM; only ~1.1 GB of GPU VRAM is used!
out_cpu = ray_out_of_core_attention(
    q_cpu_pinned, k_cpu_pinned, v_cpu_pinned,
    grid_size=(160, 24, 42),
    query_slabs=8,
    halo_pad_slabs=2,
)
```

### 4. Zero-Dependency GGUF `v2`/`v3` Runtime, One-Call `load_gguf_dit`, Zero-Merge LoRA, & `GGUFBlockPrefetcher`
```python
import torch
from ray_attn import (
    GGUFBlockPrefetcher,
    RayGGUFLinear,
    attach_gguf_lora,
    detach_gguf_lora,
    forward_to_out_stage_c_fp8,
    load_gguf_dit,
    mount_gguf_into_dit,
    open_gguf,
    project_shared_gguf,
    ray_attention,
    release_gguf_dit_vram,
    set_gguf_lora_timestep,
)

# One-call GGUF loader: instantiates DiT on `meta` (`0 B` host RAM spike), mounts compressed `RayGGUFLinear`s
# (ComfyUI-GGUF or Diffusers), attaches `.safetensors` LoRA + async prefetcher, & installs Ray Attention!
dit = load_gguf_dit(
    "flux-2-klein-9b-Q4_K_M.gguf",
    Flux2Transformer2DModel,
    preset="Quality",
    lora_paths="style_rank16.safetensors",
    vram_budget_gib=12.0,
)

# Or mount into an already-constructed meta/CPU/GPU DiT with zero-dequant super-block slicing:
report = mount_gguf_into_dit(dit_model, "flux-2-klein-9b-Q4_K_M.gguf", device="cuda")

# Or stream individual layers (`auto` -> MXFP8 on SM120a / FP8 on SM89+ / BF16 on SM80)
with open_gguf("model-Q4_K_M.gguf") as rdr:
    to_q   = RayGGUFLinear.from_gguf(rdr, "blocks.0.attn.to_q.weight", device="cuda")
    to_k   = RayGGUFLinear.from_gguf(rdr, "blocks.0.attn.to_k.weight", device="cuda")
    to_v   = RayGGUFLinear.from_gguf(rdr, "blocks.0.attn.to_v.weight", device="cuda")
    to_out = RayGGUFLinear.from_gguf(rdr, "blocks.0.attn.to_out.0.weight", device="cuda")

# Hot-attach distilled / style .safetensors LoRAs (standard, fused-QKV, & adaLN curve tables; 0.000 MiB detach residue)
active_lora = attach_gguf_lora(dit_model, "pi_h3_4step_rank64.safetensors", strength=1.0)
set_gguf_lora_timestep(dit_model, timesteps=0.65)

# Optional VRAM-budgeted pinned-CPU block offloading + double-buffered CUDA prefetch stream (12-16 GB GPUs, 0 WDDM spill)
with GGUFBlockPrefetcher(dit_model, vram_budget_gib=12.0):
    q, k, v = project_shared_gguf(x, (to_q, to_k, to_v))
    out_fp8, out_scale = ray_attention(q.view(B, S, H, D), k.view(B, S, H, D), v.view(B, S, H, D), grid_hw=(64, 64), return_fp8=True)
    attn_out = forward_to_out_stage_c_fp8(to_out, out_fp8, out_scale)

detach_gguf_lora(dit_model)      # Restores bit-identical base model with 0 B VRAM residue
release_gguf_dit_vram(dit)       # Deterministic teardown of prefetcher, LoRAs, Ray Attention, & compressed weights
```

### 5. Native Zero-Dependency `INT8 ConvRot` (`W8A8` Kronecker-Hadamard) Loader, LoRA, Prefetcher, & Stage-C Fusion
```python
from ray_attn import (
    ConvRotBlockPrefetcher,
    RayConvRotLinear,
    attach_convrot_lora,
    detach_convrot_lora,
    export_convrot_safetensors,
    forward_to_out_stage_c_convrot,
    load_convrot_dit,
    ray_attention,
    release_convrot_dit_vram,
    set_convrot_lora_timestep,
)

# One-call zero-RAM-spike streaming loader across single `.safetensors`, `.safetensors.index.json`, or model directories
# (streams overflow qweights directly to CPU under `vram_budget_gib`, attaches zero-merge LoRA + `ConvRotBlockPrefetcher`):
dit = load_convrot_dit(
    "models/MiniMaxH3",
    MiniMaxH3Transformer3DModel,
    lora_paths="models/lora/minimaxh3/minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors",
    vram_budget_gib=16.0,
    preset="Quality",
)
set_convrot_lora_timestep(dit, 0.65)  # Continuous `[1025, 8]` `adaln_t_table` curve interpolation (`pi-H3`)

# Zero-BF16 Stage-C `return_fp8=True -> to_out` (`RayConvRotLinear`) fusion (`0` intermediate BF16 HBM):
q, k, v = attn.project_qkv(hidden_states)  # 1-pass shared ConvRot + INT8 + shared `lora_a` `h_cache`
out_fp8, out_scale = ray_attention(q.view(B, S, H, D), k.view(B, S, H, D), v.view(B, S, H, D), grid_hw=(64, 64), return_fp8=True)
attn_out = forward_to_out_stage_c_convrot(attn.to_out, out_fp8, out_scale)

# Hot-detach LoRA (`0.000 MiB` VRAM residue) or export sharded `.comfy_quant` `.safetensors`:
detach_convrot_lora(dit)
export_convrot_safetensors(float_dit, "out/MiniMaxH3_ConvRot", max_shard_size_bytes=4 * 1024**3)
release_convrot_dit_vram(dit)  # Deterministic `0 B` VRAM teardown of prefetcher, LoRAs, & hooks
```

### 6. Multi-Dialect `fp8_e4m3fn` / `fp8_e4m3fn_scaled` Runtime, Bidirectional `ComfyUI`/`Kijai` $\leftrightarrow$ `Diffusers` Remapper, & Stage-C Fusion
```python
from ray_attn import (
    attach_fp8_lora,
    detect_fp8_checkpoint_dialect,
    detect_fp8_dit_layout,
    export_fp8_safetensors,
    forward_to_out_stage_c_fp8_linear,
    load_fp8_dit,
    quantize_fp8_scaled,
    ray_attention,
    release_fp8_dit_vram,
    remap_fp8_safetensors,
)

# Offline on-GPU quantizer -> per-channel `[N, 1]` `fp8_e4m3fn_scaled.safetensors` (`0` 3rd-party serializer deps):
quantize_fp8_scaled("models/flux2_bf16.safetensors", "out/flux2_fp8_e4m3fn_scaled.safetensors")

# Or stream-convert ComfyUI / Kijai (`dit.*`) <-> Diffusers `.safetensors` (single or sharded) with ZERO dequantization:
remap_fp8_safetensors("models/comfy_flux2_fp8_scaled.safetensors", "out/diffusers_flux2_sharded", max_shard_size_bytes=4 * 1024**3)
print(detect_fp8_dit_layout("models/comfy_flux2_fp8_scaled.safetensors"))  # FP8LayoutInfo(family='flux2', dialect='comfy', ...)

# Auto-detects `"unscaled"`, `"comfy_scaled"`, `"comfy_kitchen"`, or `"blockwise"` (`128x128` `weight_scale_inv`),
# streams into `1-byte` `RayFP8Linear` GPU buffers (`0` BF16 expansion, direct `mmap -> CPU` overflow under
# `vram_budget_gib` / `num_resident_blocks`), binds 1-pass shared `QKV`/`SwiGLU` hooks + optional `FP8BlockPrefetcher`,
# attaches zero-merge `BF16` LoRAs (`0 B` detach residue), and fuses Stage-C `return_fp8=True -> attn.to_out`:
print(detect_fp8_checkpoint_dialect("out/flux2_fp8_e4m3fn_scaled.safetensors"))  # "comfy_scaled"
dit = load_fp8_dit(
    "out/flux2_fp8_e4m3fn_scaled.safetensors",
    Flux2Transformer2DModel,
    preset="Quality",
    lora_paths="hyper_flux_4step_rank64.safetensors",
    vram_budget_gib=16.0,  # Double-buffered pinned-CPU `FP8BlockPrefetcher` (`0` WDDM spill)
)

# Standalone Stage-C `return_fp8=True -> to_out` (`0` intermediate BF16 HBM writes; `0`-kernel view when D=128 blockwise!):
out_fp8, out_scale = ray_attention(q, k, v, grid_hw=(128, 128), return_fp8=True)
attn_out = forward_to_out_stage_c_fp8_linear(attn.to_out, out_fp8, out_scale)

attach_fp8_lora(dit, "style_rank16.safetensors", strength=0.85, adapter_name="style", append=True)
release_fp8_dit_vram(dit)
```

### 7. Zero-Dependency `.safetensors` `mmap` Views & `torch.device("meta")` Instantiation
```python
from ray_attn import (
    init_empty_on_meta,
    inspect_safetensors_header,
    instantiate_model_on_meta,
    materialize_meta_buffers,
    open_safetensors,
    write_safetensors_file,
    write_sharded_safetensors,
)

# 1. Inspect headers (`< 1 ms`, `0 B` weight reads) or take zero-copy `mmap` views (`FP8`/`BF16`/`INT8`/`UINT8`):
tensor_map, meta = inspect_safetensors_header("models/Qwen3-8B-FP8")
with open_safetensors("models/Qwen3-8B-FP8", max_open_shards=2) as sf:
    w_fp8_view = sf.get_view("model.layers.0.self_attn.q_proj.weight")          # 0-copy CPU mmap view!
    w_row_tile = sf.get_slice("model.layers.0.self_attn.q_proj.weight")[0:128]  # safe_open-compatible slice
    w_gpu      = sf.stream_tensor("model.layers.0.self_attn.q_proj.weight", device="cuda")

# 2. Zero-RAM model instantiation (`with torch.device("meta"):` + `reset_parameters()` elision, `0` accelerate dep):
with init_empty_on_meta():
    empty_dit = MyDiTModel(hidden_size=4096, num_layers=32)  # 0 B host RAM & 0 B GPU VRAM!
# Or instantiate via config dict / `.from_config()` and materialize computed RoPE `inv_freq` buffers on GPU:
empty_dit = instantiate_model_on_meta(MyDiTModel, {"hidden_size": 4096, "num_layers": 32})
materialize_meta_buffers(empty_dit, device="cuda")

# 3. Serialize single-file or multi-shard `.safetensors` + `.safetensors.index.json` (`0` safetensors/numpy deps):
write_safetensors_file("out/adapter.safetensors", {"lora_a": a_bf16, "lora_b": b_bf16}, metadata={"format": "pt"})
write_sharded_safetensors("out/sharded_ckpt", state_dict, max_shard_size_bytes=4 * 1024**3)
```

---

## Repository Structure

```text
ray_attn/
├── .github/workflows/           # Automated CI & multi-platform CUDA wheel release matrix (ci.yml, release.yml)
├── csrc/                        # Modular C++/CUDA extension sources (39-way parallel Ninja build: 8 .cpp + 31 .cu)
│   ├── ray_attn_ext.cpp         # Stable-ABI (cp310-abi3) TORCH_LIBRARY root, codebase map, & workspace singletons
│   ├── ray_attn_bind_*.cpp      # 7 parallel TORCH_LIBRARY binding TUs (topo_stream, fwd, bwd_core, bwd_fused, gguf, convrot, fp8_linear)
│   ├── ray_attn_kernels.h       # Shared extern "C" host launcher ABI contract
│   ├── ray_attn_*.cu            # 23 parallel core attention CUDA TUs (rope_norm, bricks_router, fwd_{mma,nvfp4,sm100,sm80}_d{64,96,128,256}, bwd_prep, bwd_{bf16,fp8}_{dq,dkv})
│   ├── host/                    # Modular C++ host headers (workspace, topology_rope, fwd_host, stream_host, bwd_core_host, bwd_fused_host, gguf_host, convrot_host, fp8_linear_host)
│   └── cuda/                    # Modular device headers + 8 parallel GGUF/ConvRot/FP8 .cu TUs (ray_attn_gguf_{unpack,amax,act_epilogue}.cu, ray_attn_convrot_{quant,gemm_epilogue}.cu, ray_attn_fp8_{unpack_quant,gemm,epilogue}.cu)
├── ray_attn/                    # Portable Python package (`dependencies = ["torch>=2.2.0"]`, `stdlib + torch` only, 0 Triton)
│   ├── _ops.py                  # Wheel / cached binary / cross-platform JIT loader
│   ├── _safetensors.py          # Pure-Python .safetensors v1 mmap reader/writer, zero-copy views, & meta instantiation
│   ├── quant.py                 # Unified host-agnostic load_quantized_dit, quantize_dit, attach_lora, & release_model_vram
│   ├── custom_ops.py            # First-class torch.library.custom_op + register_fake + register_autograd ops (torch.compile & CUDAGraphs)
│   ├── convrot.py               # Self-contained zero-spill INT8 ConvRot quantizer, W8A8 Tensor-Core RayConvRotLinear, & .comfy_quant exporter
│   ├── fp8_linear.py            # Multi-dialect fp8_e4m3fn / fp8_e4m3fn_scaled / 128x128 blockwise streamer, RayFP8Linear, & exporter
│   ├── gguf.py                  # Zero-dependency mmap GGUF/.safetensors reader, 35-format unpack, RayGGUFLinear, LoRA, & Prefetcher
│   ├── gguf_remap.py            # Bidirectional ComfyUI-GGUF <-> Diffusers remapper, zero-dequant slicer, & load_gguf_dit API
│   ├── scheduler.py             # RayStepScheduler (physical brick-SNR phase cuts + Jacobian-ranked model anchors)
│   ├── autograd.py              # Differentiable torch.autograd.Function bridges for Sparse + Multipole attention
│   ├── core.py                  # RayBrickTopology, RayVarlenTopology, RayStreamingSession, RayAttentionEngine
│   ├── functional.py            # ray_attention, ray_varlen_attention, ray_mmdit_joint_attention, ray_single_stream_attention, ray_ltx_fused_attention
│   └── integrations/            # Zero-dependency model patchers (flux2.py, moss.py, qwen_image.py, zimage.py, ltx.py, wan.py, hunyuan.py, cogvideox.py, minimaxh3.py, sd3.py, krea.py, diffusers_mmdit.py)
├── scripts/                     # Standalone AST/hygiene auditor & reproducible wheel builders (audit_standalone.py, build_wheel.{ps1,sh}, install_cuda_windows.py)
├── tests/
│   └── smoke_test.py            # Standalone CUDA & headless CPU --no-deps verification suite
├── .gitattributes               # Cross-platform LF/CRLF & binary normalization rules
├── .gitignore                   # Build, cache, wheel, checkpoint, & secret exclusion rules
├── LICENSE                      # Apache License, Version 2.0
├── NOTICE                       # Mandatory downstream attribution notice (Apache-2.0 Section 4d)
├── pyproject.toml               # PEP 517 / PEP 639 SPDX build configuration
└── setup.py                     # CUDAExtension packaging script
```

---

## Verification

```bash
# Pure-stdlib standalone AST import, packaging, & zero-coupling hygiene audit:
python scripts/audit_standalone.py

# Standalone verification suite (full CUDA suite, or --ci-auto on CPU runners):
python tests/smoke_test.py
python tests/smoke_test.py --ci-auto --no-deps-quarantine
```

---

## License

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE)).
