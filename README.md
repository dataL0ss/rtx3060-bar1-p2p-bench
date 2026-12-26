# 3× RTX 3060 Local AI Systems & Benchmark Suite (`bench`)

End-to-end GPU systems and local AI inference engineering on a single **3× RTX 3060 12 GB** workstation (`i9-7900X`, `125 GiB` DDR4, Linux) — spanning Linux kernel BAR1-P2P patches, Tensor Core rate unlocks, bare-metal Rust GPU driver validation, custom CUDA collectives, 9 multi-engine LLM optimization campaigns, 9.5-second CUDA process checkpoint hot-swapping, and multi-GPU image/video generation.

---

## Where This Machine Is Today (Dec 25, 2026)

Starting from two stock RTX 3060s with disabled PCIe P2P (`4.06 GB/s` host bounce) and `51.7 tok/s` baseline LLM decode, this single 3× RTX 3060 12 GB (36 GiB VRAM) box now runs:

- **Two flagship uncensored Vision LLMs** with tool-calling & `89K–131K` context, serving **two concurrent users (`max_num_seqs=2`)**:
  - **`Gemma-4-26B-A4B Heretic` (Tri-GPU F1, DSpark `K=7`):** **`333.6–367.7 tok/s`** (`c=1` med, **`481.6`** peak) · **`444.9–496.5 agg tok/s`** (`c=2`, 2 users) · **`98K–131K` BF16 KV** · Native SigLIP Vision **`7/7`** on GPU 2.
  - **`Qwen4-35B-A3B Heretic` (Tri-GPU F1, DFlash2-Agent `K=7`):** **`307.4–332.8 tok/s`** (`c=1` med, **`412.3`** JSON) · **`408.0–465.6 agg tok/s`** (`c=2`, 2 users) · **`89K` FP8 KV** · Native Qwen3-VL Vision **`7/7 @ 393–410 tok/s`** (`266 ms` TTFT) — operating at **~95–100% of the physical GA106 bandwidth ceiling**.
- **~9.5–11.6s real-time hot-swapping inside Hermes at 0 MiB VRAM standby (`hermes-local-swap`):** Bypasses vLLM's `CuMemAllocator` (`VLLM_CUDA_CKPT_NO_CUMEM=1`) and drives NVIDIA's native `libcuda.so.1` CUDA Process Checkpointing (`cuCheckpointProcessLock` / `Checkpoint` / `Restore` / `Unlock`) + `ncclCommSuspend` in parallel across all TP worker PIDs via `ThreadPoolExecutor`. Both flagship models (`~28.1 GiB` + `~28.5 GiB` VRAM images + `20.5 GiB` Qwen4 PLE table) stay warm-parked in 125 GiB DDR4 RAM (**6.5–9.3× faster** than cold restarts, 100% of KV & prefix caches intact, **`34.6 GiB` free VRAM** in 6s, strictly process-tree isolated from Wayland/ComfyUI). Switching `/model` mid-session in Hermes transparently drains in-flight streams, checkpoints the active model to DDR4, restores the target model in `3.45–5.9s`, and streams tokens at `438–492 tok/s` — full technical deep dive in [`reports/cuda-checkpoint-hot-swap-and-studio.md`](reports/cuda-checkpoint-hot-swap-and-studio.md).
- **Unified Multi-GPU Image & Video Studio (`studio-3060`):** Shares the same 3× RTX 3060 rig via `llm-switch` (auto-checkpoints the active LLM in 6s, runs ComfyUI + Raylight BAR1-P2P + SageAttention for **Z-Image Turbo** in `14.8s` or 3× parallel `batch3`, **Chroma1-HD**, and **Wan2.2 14B T2V/I2V** in `96–143s`, then wakes the LLM back in `3.4–5.9s`).
- **Dual-Unlocked Persistent Driver Stack:** Patched NVIDIA open kernel modules (`620.85.02`, **`3×3 OK` BAR1-P2P**, `10.25 GB/s` symmetric `0↔1`, auto-rebuilt on kernel updates via pacman hook) + `gpu-unlock 2.0.0` (**`144.9 TFLOPS`** 3× BF16 GEMM `+81.9%`, **`112.4 TFLOPS`** BF16 SDPA `+54.6%`, 0% P2P regression).

---

## Lab Notes & Technical Reports Index

### Phase 2 & 3 — Local LLM Optimization, Custom CUDA Collectives, Hot-Swap & Diffusion Studio (Dec 9 – Dec 25)
- **[`reports/hardware-and-evolution-timeline.md`](reports/hardware-and-evolution-timeline.md)** — Full 24-day chronological lab notebook from Day 1 (`2× 3060`, `4.06 GB/s` P2P, `51.7 tok/s`) to the dual-Vision, 2-user, hot-swapping workstation.
- **[`reports/llm-inference-hillclimb-ledger.md`](reports/llm-inference-hillclimb-ledger.md)** — Complete 9-campaign multi-engine optimization ledger across **vLLM**, **ExLlamaV3** (custom 531-line `libp2p_ar.so` CUDA BAR1-P2P collective), **custom `llama.cpp`** (+1,299 LOC `GGML_CUDA_AR_P2P` / `CWGRAPH` / `LLAMA_META_BS`), and **Strata** (1× RTX 3060 beating RTX 5070 by +32% at `x8`), including dead ends & ceiling math.
- **[`reports/tri-gpu-f1-architecture.md`](reports/tri-gpu-f1-architecture.md)** — Deep dive into the asymmetric Tri-GPU "F1" serving architecture (GPU-2 dedicated Vision + `6.95 µs` CUDA-Graph BAR1-P2P UVA BF16 `embed_tokens` + K-padded Marlin `1056→1088` + lossless pruned 124K draft `lm_head`) powering both live Vision models for 2 concurrent users.
- **[`reports/cuda-checkpoint-hot-swap-and-studio.md`](reports/cuda-checkpoint-hot-swap-and-studio.md)** — 9.5s multi-GPU CUDA process checkpointing (`hermes-local-swap`), unified ComfyUI/Raylight image & video studio (`studio-3060`), and planned WRX80 4×3060 upgrade path.

### Phase 1 — BAR1-P2P Kernel Patch, `gpu-unlock`, `nvdriver` & Benchmark Paper (Dec 2 – Dec 19)
- 📄 **4-Page Paper:** [`paper/paper.pdf`](paper/paper.pdf) · [`paper/paper.md`](paper/paper.md) · [`paper/paper.tex`](paper/paper.tex) · [`paper/paper.typ`](paper/paper.typ)
- **[`reports/bar1-p2p-plus-gpu-unlock.md`](reports/bar1-p2p-plus-gpu-unlock.md)** — Stacking BAR1-P2P (`620.85.02`) + [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) (`2.0.0`): **`144.86 TFLOPS`** 3× BF16 (`+81.9%`), **`112.36 TFLOPS`** SDPA (`+54.6%`), **`6,201.5 tok/s`** 72K prefill (`+37.6%`), 0% P2P regression.
- **[`reports/triple-3060-x16-x16-x8.md`](reports/triple-3060-x16-x16-x8.md)** — Adding a 3rd RTX 3060 as dedicated Wayland display: `3×3 OK` P2P matrix, `9.45 GB/s` NCCL BusBW, `384.7 tok/s` vLLM `c=8` (`+19.5%`).
- **[`reports/x16-x16-i9-7900x.md`](reports/x16-x16-i9-7900x.md)** — 28-lane `i7-7820X` (`x8+x16`) → 44-lane `i9-7900X` (`x16+x16`): `10.25 GB/s` symmetric direct P2P (Skylake-X IIO ceiling).
- **[`reports/nvdriver-ga106-r620.md`](reports/nvdriver-ga106-r620.md)** — Bare-metal Rust [`nvdriver`](https://github.com/nvdriver/nvdriver) (`nvidia_rs.ko`) validation on isolated GA106 GPU 0: 8/8 CUDA smoke, 1.00× perf parity vs stock `620.73.04`, 2 R620 userspace ABI bugs found & patched.

---

## Multi-Engine Local LLM Highlights (3× RTX 3060 12 GB)

| Model & Engine | Topology | `c=1` Med (Peak) | `c=2` / Multi Agg | Context & KV | Vision |
|---|---|---:|---:|---|---|
| **Gemma-4-26B-A4B Heretic** (vLLM Tri-GPU F1 + DSpark `K=7`) | `TP=2` (`0,1`) + GPU 2 Vis/Embed | **`367.7`** (`481.6`) [`e5b`] / **`333.6`** [`e8`] | **`496.5`** / **`444.9`** (`c=2`) | `131K` / `98K` BF16 | **Live (`7/7`)** |
| **Qwen4-35B-A3B Heretic** (vLLM Tri-GPU F1 + DFlash2-Agent `K=7`) | `TP=2` (`0,1`) + GPU 2 Vis/Embed/CB | **`307.4–332.8`** (`412.3` JSON) | **`408.0–465.6`** (`c=2`) | `89K` FP8 | **Live (`7/7 @ 410`)** |
| **Cascade-3 30B-A3B NVFP4** (vLLM + MLX→Marlin MTP `K=1`) | `TP=2` (`0,1`), GPU 2 free | **`256.5`** (`274.0`) | **`376.6`** (`c=2`) | `64K` BF16 | No |
| **Qwen4-35B-A3B EXL3 3.05bpw** (ExLlamaV3 + custom `libp2p_ar.so`) | `TP=2` (`0,1`) + GPU 2 ViT | **`204.1`** (`242.8`) | **`254.3`** (`c=2`) | `131K` `q8` | **Live (GPU 2)** |
| **Qwen4-35B-A3B Heretic GGUF** (Custom `llama.cpp` P2P/CWGRAPH/Meta-BS) | 2-GPU `-sm tensor` / 3-GPU `-sm layer` | **`204.0`** (`206.5`) / `180.6` | `188.0` (`c=2`, 3-GPU) | `64K` / `262K` `q8_0` | **Live (3-GPU)** |
| **Qwen4-35B-A3B GSQ-IQ2_S** (Strata `0.1.89`, **1× GPU 0 only**) | Single RTX 3060 (`+2400 MHz` OC) | **`156.6`** (`188.3` T2) | **`97.0`** (`x8`, **+32% vs RTX 5070**) | `256K` INT8 | No |
| **Qwen4-35B-A3B W4A16** (vLLM `PP=3` 3-round climb + MTP `K=3`) | `PP=3` (`1,2,0`) | **`165.3–171.7`** (`208`) | `299.6` (`c=2`) | `131K` FP8 (`240.8K`) | Yes |
| **Inkling-2-Mini NVFP4/MXFP8** (vLLM + `w8_marlin` + DSpark `K=2`) | `TP=2` (`0,1`), GPU 2 free | **`127.1`** (`161.9`) | `199.4` (`c=2`) | `131K` FP8 | Text-only |

---

## Phase 1 Headline Results: BAR1-P2P Unlock (`620.73.04` / `620.85.02`) + `gpu-unlock`

- `nvidia-smi topo -p2p r` / `w`: **`GNS` → `OK`** (`3×3 OK` across all 3 RTX 3060s)
- `torch.cuda.can_device_access_peer`: **`False` → `True`**
- NCCL (`NCCL_P2P_LEVEL=SYS`): host `SHM` → **`via P2P/CUMEM`**
- vLLM `TP=2` all-reduce backend: `['PYNCCL']` → **`['CUSTOM', 'PYNCCL']`**

| Benchmark | Stock No-P2P (`7820X`, `x8+x16`) | BAR1-P2P (`7820X`, `x8+x16`) | BAR1-P2P (`7900X`, `x16+x16`) | Total Gain vs Stock |
|---|---:|---:|---:|---:|
| Direct copy `GPU0 → GPU1` (128 MiB) | 4.06 GB/s | 6.59 GB/s | **10.23 GB/s** | **2.52×** |
| Direct copy `GPU1 → GPU0` (128 MiB) | 3.95 GB/s | 5.20 GB/s | **10.24 GB/s** | **2.59×** |
| Simultaneous bidirectional `0 ↔ 1` (128 MiB × 2) | 4.02 GB/s | 5.80 GB/s | **10.24 GB/s** | **2.55×** |
| NCCL FP16 `AllReduce` 64 KiB latency | 51.3 µs | 34.6 µs | **33.2 µs** | **1.55× faster** |
| NCCL FP16 `AllReduce` 256 MiB BusBW | 4.11 GB/s | 5.01 GB/s | **9.25 GB/s** (`9.48` 3-card) | **2.25–2.30×** |
| vLLM `TP=2` `Qwen2.5-14B-Instruct-AWQ` — `c=1` (512→256) | 59.7 tok/s | 62.5 tok/s | **63.1 tok/s** | **+5.6%** |
| vLLM `TP=2` `Qwen2.5-14B-Instruct-AWQ` — `c=8` (512→256) | 321.9 tok/s | 359.4 tok/s | **383.1 tok/s** (`384.7` 3-card) | **+19.0–19.5%** |
| vLLM `TP=2` `Qwen2.5-14B-Instruct-AWQ` — `c=4` (2048→64, total) | 3,136.8 tok/s | 3,372.2 tok/s | **3,622.4 tok/s** | **+15.5%** |

![Stacking BAR1-P2P + gpu-unlock on 3× RTX 3060](paper/figures/fig5_bar1_p2p_plus_gpu_unlock.png)
![PCIe Lane Scaling: x8+x16 vs x16+x16](paper/figures/fig4_x8_vs_x16_scaling.png)
![Direct GPU-to-GPU Copy Bandwidth](paper/figures/fig1_p2p_bandwidth.png)
![NCCL AllReduce](paper/figures/fig2_nccl_allreduce.png)
![vLLM TP=2 Throughput](paper/figures/fig3_vllm_tp2.png)

---

## Hardware & Software Testbed

- **GPUs:** 3× NVIDIA GeForce RTX 3060 12 GB LHR (`GA106`, `sm_86`, PCI ID `0x250410DE`, `16 GiB` ReBAR1 each, 36 GiB total VRAM; `+2000/+2000/+1800 MHz` 24/7 GDDR6 OC)
- **Platform:** Intel Core i9-7900X (10C/20T Skylake-X, 44 PCIe 3.0 lanes; upgraded from i7-7820X), ASUS TUF X299 MARK 1, 125 GiB quad-channel DDR4-2400, IOMMU off
- **Topology:** `NODE` across three CPU root complexes — GPU 0 (`x16`, headless) + GPU 1 (`x16`, headless) + GPU 2 (`x8`, Wayland/Hyprland display + Vision/Embed co-processor)
- **Driver Stack:** Upstream `NVIDIA/open-gpu-kernel-modules` (`620.73.04` → `620.85.02`) + BAR1-P2P patch (ported from [`QuixiAI/open-gpu-kernel-modules`](https://github.com/QuixiAI/open-gpu-kernel-modules)) + [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) `2.0.0` DKMS
- **Software:** Omarchy Linux (`7.3.6` → `7.3.10`), CUDA `13.0`, NCCL `2.30.7`, PyTorch `2.14.0+cu130`, vLLM `0.34–0.35`, ExLlamaV3 `1.7.5`, custom `llama.cpp`, Strata `0.1.89`, ComfyUI + Raylight + SageAttention, Hermes Agent

---

## Repository Layout

```text
.
├── paper/
│   ├── paper.pdf                 # Compiled 4-page two-column BAR1-P2P paper
│   ├── paper.md                  # Full Markdown paper with Mermaid topology diagram
│   ├── paper.tex                 # Two-column LaTeX source
│   ├── paper.typ                 # Typst source
│   ├── generate_figures.py       # Reproducible matplotlib figure generator (fig1–fig4)
│   ├── generate_fig5.py          # Reproducible matplotlib generator for stacked gpu-unlock (fig5)
│   └── figures/                  # 300 DPI PNG + vector PDF figures (fig1–fig5)
├── patch/
│   ├── nvidia-open-620.73.04-bar1-p2p.patch   # Surgical 10-file BAR1-P2P patch for 620.73.04
│   └── nvidia-open-620.85.02-bar1-p2p.patch   # Ported BAR1-P2P patch for 620.85.02
├── scripts/
│   ├── bench_p2p.py              # CUDA direct copy (unidir + bidir) benchmark
│   ├── bench_nccl.py             # PyTorch/NCCL FP16 AllReduce sweep
│   ├── bench_vllm.py             # Deterministic vLLM TP=2 serving benchmark
│   ├── bench_gpu_unlock_stack.py # Stacked BAR1-P2P + gpu-unlock 5-stage suite
│   ├── dashboard.py              # Live dark-mode SSE telemetry & A/B HUD (port 8787)
│   ├── compare.py                # BEFORE vs AFTER markdown comparison generator
│   ├── install_patched_modules.sh
│   └── revert_stock_modules.sh
├── results/
│   ├── before/ & after/          # Stock vs Patched 620.73.04 raw JSONs (i7-7820X, x8+x16)
│   ├── verify_7.3.6-11/          # Post-kernel-update reproduction raw JSONs
│   ├── i9-7900x-x16x16/          # 44-lane i9-7900X (x16+x16) BAR1-P2P JSONs
│   ├── triple-3060-headless/     # 3× RTX 3060 (x16/x16/x8) headless TP=2 + PP=3 JSONs
│   ├── gpu-unlock-stacked/       # Stacked BAR1-P2P (620.85.02) + gpu-unlock (2.0.0) JSONs
│   ├── nvdriver_ga106/           # Bare-metal nvdriver vs stock GPU 0 JSONs + R620 patch
│   └── comparison.md             # Full side-by-side tables
└── reports/
    ├── hardware-and-evolution-timeline.md     # Full 24-day chronological lab notebook
    ├── llm-inference-hillclimb-ledger.md      # 9-campaign multi-engine LLM optimization ledger
    ├── tri-gpu-f1-architecture.md             # Asymmetric Tri-GPU F1 Vision + 2-user serving
    ├── cuda-checkpoint-hot-swap-and-studio.md # 9.5s CUDA checkpoint hot-swap + ComfyUI studio
    ├── bar1-p2p-plus-gpu-unlock.md            # Stacking BAR1-P2P (620.85.02) + gpu-unlock (2.0.0)
    ├── x16-x16-i9-7900x.md                    # 28-lane (x8+x16) vs 44-lane (x16+x16) scaling
    ├── triple-3060-x16-x16-x8.md              # Triple RTX 3060 3×3 P2P, headless TP=2 & PP=3
    └── nvdriver-ga106-r620.md                 # Bare-metal nvdriver (nvidia_rs.ko) GA106 report
```

---

## Quick Reproduction (BAR1-P2P Kernel Patch)

### Prerequisites
1. Enable **Above 4G Decoding** and **Resizable BAR** in UEFI (verify full-VRAM BAR1 via `nvidia-smi -q | grep -A3 "BAR1 Memory"`).
2. Disable IOMMU or boot with `iommu=pt`.
3. Install kernel headers matching your running kernel and userspace `nvidia-utils` matching your build tag (`620.73.04` or `620.85.02`).

### Build & Apply Patch
```bash
git clone --depth 1 --branch 620.85.02 https://github.com/NVIDIA/open-gpu-kernel-modules.git
cd open-gpu-kernel-modules
git apply /path/to/patch/nvidia-open-620.85.02-bar1-p2p.patch
make modules -j"$(nproc)" SYSSRC="/lib/modules/$(uname -r)/build"
```
Install the built `.ko` modules into your distribution's module directory, rebuild your initramfs/UKI if your OS early-loads `nvidia*`, and reboot.

### Run Benchmarks
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python vllm matplotlib

# Export NCCL_P2P_LEVEL=SYS so NCCL enables P2P across CPU root complexes (NODE topology)
.venv/bin/python scripts/bench_p2p.py results/after/p2p.json
NCCL_P2P_LEVEL=SYS .venv/bin/python scripts/bench_nccl.py results/after/nccl.json
NCCL_P2P_LEVEL=SYS .venv/bin/python scripts/bench_vllm.py results/after/vllm.json
.venv/bin/python scripts/compare.py
```

---

## Credits

- BAR1-P2P kernel patch derived from [`QuixiAI/open-gpu-kernel-modules`](https://github.com/QuixiAI/open-gpu-kernel-modules) (building on [`tinygrad/open-gpu-kernel-modules`](https://github.com/tinygrad/open-gpu-kernel-modules)).
- Tensor Core rate unlock via [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock).
- Inspired by [`@swarogan`](https://x.com/swarogan/status/2127485909033472503)'s question on real-world dual-RTX 3060 tensor-parallel P2P gains.
