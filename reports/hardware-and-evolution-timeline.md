# Full Chronological Lab Notebook (Dec 2 – Dec 25, 2026)

> **Overview:** Independent empirical systems engineering on a single X299 workstation over 24 days — stripping away artificial consumer driver locks, profiling every millisecond against hardware ceilings, and measuring every change end-to-end.

---

## Arc Overview: Where We Started vs. Where We Landed

| Dimension | Dec 2, 2026 (Day 1) | Dec 25, 2026 (Current State) | Gain |
|---|---|---|---|
| **GPUs & PCIe** | 2× RTX 3060 12 GB (`i7-7820X`, `x8+x16`, 24 GiB) | 3× RTX 3060 12 GB (`i9-7900X`, `x16/x16/x8`, 36 GiB) | +50% VRAM, full `x16+x16` compute |
| **GPU-to-GPU P2P** | Disabled (`GNS`, `4.06 GB/s` host bounce) | **`3×3 OK` BAR1-P2P** (`10.25 GB/s` `0↔1`, `9.48 GB/s` NCCL) | **2.55×** P2P · **2.30×** NCCL |
| **BF16 Compute (3×)** | `79.6 TFLOPS` (consumer Tensor Core rate cap) | **`144.9 TFLOPS`** BF16 / **`112.4 TFLOPS`** SDPA (`gpu-unlock 2.0.0`) | **+81.9%** GEMM · **+54.6%** SDPA |
| **Flagship LLM Speed** | `51.7 tok/s` (`Qwen4-35B` baseline) | **`333–482 tok/s`** (`c=1`) · **`408–496 tok/s`** (`c=2`, 2 users) | **6.4–9.3×** faster |
| **Model Switching** | Manual `67–108s` cold vLLM restart | **`9.5–11.6 s`** real-time CUDA checkpoint hot-swap (`0 MiB` standby) | **6.5–9.3×** faster swap |
| **Capabilities** | Single text-only model | **2 uncensored Vision LLMs (2 concurrent users) + Multi-GPU Image/Video Studio** | Unified local AI workstation |

---

## Day-by-Day Timeline

### Phase 1: Unlocking the Hardware & Kernel Stack (Dec 2 – Dec 19)
- **Dec 2–3 — BAR1-P2P Kernel Patch & First vLLM Climb:**
  - Ported QuixiAI's BAR1-P2P patch to upstream `NVIDIA/open-gpu-kernel-modules` (`620.73.04`).
  - Flipped `nvidia-smi topo -p2p` from `GNS → OK`, `can_device_access_peer` `False → True`, NCCL `SHM → P2P/CUMEM` (discovering `NCCL_P2P_LEVEL=SYS` is mandatory on Skylake-X `NODE` topology).
  - Wrote the 4-page two-column benchmark paper ([`paper/paper.pdf`](../paper/paper.pdf)) and ran the first `Qwen3-30B-A3B` vLLM climb (`140.1 → 148.2 tok/s` `c=1`, `341.5` `c=4`).
- **Dec 7 — Bare-Metal Rust `nvdriver` (`nvidia_rs.ko`) Validation:**
  - Isolated GPU 0 on `pci-stub` via early `mkinitcpio` hook while keeping Wayland alive on GPU 1.
  - Verified `nvidia_rs.ko` on `GA106` / Linux `7.3.6`: `2,023/2,023` unit tests, `8/8` CUDA smoke pass, **1.00× performance parity** vs stock `620.73.04`.
  - Found and patched two R620 userspace ABI bugs (`RM_ALLOC` 368B vs 376B struct copy; `UVM_FREE` 24B R580 vs 16B R615+/R620+ struct). See [`nvdriver-ga106-r620.md`](nvdriver-ga106-r620.md).
- **Dec 8–9 — 44-Lane CPU Upgrade (`i9-7900X`) + 3rd RTX 3060:**
  - Upgraded from 28-lane `i7-7820X` (`x8+x16`) to 44-lane `i9-7900X` (`x16+x16`), raising direct P2P from `6.59 → 10.25 GB/s` symmetric (hitting the Skylake-X IIO mesh ceiling). See [`x16-x16-i9-7900x.md`](x16-x16-i9-7900x.md).
  - Added a 3rd RTX 3060 (`PCIe 3.0 x8`) as dedicated Wayland display, unlocking a full `3×3 OK` P2P matrix and headless `x16+x16` compute on GPUs 0 & 1. See [`triple-3060-x16-x16-x8.md`](triple-3060-x16-x16-x8.md).
- **Dec 16–19 — Stacking BAR1-P2P (`620.85.02`) + `gpu-unlock 2.0.0`:**
  - Ported the BAR1-P2P patch to `620.85.02` and added an auto-rebuild pacman hook (`89-nvidia-open-p2p.hook`) so kernel updates never lose P2P.
  - Stacked `Zagitta/gpu-unlock 2.0.0` (early-boot initramfs Tensor Core 2× unlock) ahead of `nvidia.ko`: **+81.9% BF16 GEMM (`79.6 → 144.9 TFLOPS`)**, **+54.6% BF16 SDPA**, **+37.6% cold 72K prefill (`4,505 → 6,202 tok/s`)**, with **0% P2P/NCCL regression**. See [`bar1-p2p-plus-gpu-unlock.md`](bar1-p2p-plus-gpu-unlock.md).

### Phase 2: Multi-Engine LLM Hill-Climbing & Custom CUDA Collectives (Dec 9 – Dec 24)
- **Dec 9–14 — `Qwen4-35B-A3B` 3-Round vLLM Climb & Community PRs:**
  - Climbed `51.7 → 75.4 → 112.8 → 145.8 → 165.3–171.7 tok/s` (`c=1`), `299.6` (`c=2`), `240.8K` FP8 KV via custom all-linear quantization, pruned 64K draft `lm_head`, and fused Ampere `qsa_prepare`. Prepared reproducible PRs for `local-ai-registry` and `inference-optimisation-skill`.
- **Dec 14 — `Inkling-2-Mini` Looped MoE:**
  - Climbed `81.3 → 127.1 tok/s` (`199.4` `c=2`, `132.3K` FP8 KV) on 2× GPUs using `w8_marlin.py`, TP-local `markov_argmax`, Humming Stream-K, and short-block DSpark `K=2`.
- **Dec 21 — `Cascade-3 30B-A3B` Hybrid Mamba-2+Attn+MoE:**
  - Grafted a KL-distilled MLX MTP shard into vLLM Marlin INT4 + on-the-fly Mamba/Attn quant, climbing **`64.9 → 256.5 tok/s`** (`3.95×` gain, `376.6` `c=2`, GPU 2 free).
- **Dec 21–22 — Single-GPU `Strata` Challenge vs RTX 5070:**
  - On **1× RTX 3060** (`256K` INT8 KV), hit **`156.6`** med / **`188.3`** T2 / **`97.0 agg tok/s` at `x8` parallel** — beating published RTX 5070 12 GB `x8` throughput (`73.5`) by **+32%**.
- **Dec 22 — `ExLlamaV3` + Custom CUDA `libp2p_ar.so` Collective:**
  - Wrote a 531-line `cudaIpcOpenMemHandle` BAR1-P2P AllReduce/Broadcast/Gather library (`st.global.wt.v4.u32` + `ld.acquire.sys`/`st.release.sys`) + GPU-2 live ViT, climbing `91.0 → 204.1` med (`242.8` peak, `54.5 ms` warm OCR).
- **Dec 24 — Custom `llama.cpp` CUDA BAR1-P2P Engineering:**
  - Authored +1,299 LOC in `llama.cpp` (`GGML_CUDA_AR_P2P`, `GGML_CUDA_AR_NOSYNC`, `CWGRAPH` chunked multi-GPU CUDA graphs, `GGML_META_EVENTS`, `LLAMA_META_BS` GPU backend sampling), hitting **`204–206.5 tok/s`** (2-GPU `-sm tensor`, `5.3s` startup) and **`180.6 tok/s`** (3-GPU `-sm layer`, `262K` KV, live Vision).

### Phase 3: Tri-GPU F1 Vision Stack, 9.5s CUDA Checkpointing & Diffusion Studio (Dec 24 – Dec 25)
- **Dec 24 — Tri-GPU F1 `Gemma-4-26B-A4B Heretic` Breakthrough:**
  - Invented the asymmetric Tri-GPU F1 layout (GPU-2 dedicated SigLIP Vision + `6.95 µs` CUDA-Graph BAR1-P2P UVA BF16 `embed_tokens` + K-padded Marlin `1056→1088` + DSpark `K=7`): **`367.7`** med / **`481.6`** peak / **`496.5`** `c=2` (`f1_e5b`, `131K` BF16 KV), and **`333.6`** med / **`444.9`** `c=2` (`f1_e8` INT8 head, `98K` BF16 KV, Vision `7/7`).
- **Dec 25 — Tri-GPU F1 `Qwen4-35B-A3B Heretic` Breakthrough:**
  - Ported F1 to Qwen4 + added GPU-2 BAR1-P2P DFlash2 selector codebooks + 100% lossless pruned `124,160` INT4 draft `lm_head`: **`307.4–332.8`** med / **`412.3`** JSON / **`408.0–465.6`** `c=2` / Vision **`7/7 @ 393–410 tok/s, 266 ms TTFT`** / `3/3` needles @ `75.6K` — **~95–100% of the physical GA106 ceiling**.
- **Dec 25 — `hermes-local-swap` & `studio-3060`:**
  - Wired NVIDIA `cuCheckpointProcessCheckpoint`/`Restore` + `ncclCommSuspend` into a single-file OpenAI proxy for Hermes Agent: **9.46–11.65s real-time hot-swapping** between both flagship Vision models with **0 MiB VRAM standby** (`34.6 GiB` free in `6.1s`, 100% KV/prefix cache preserved) and **2-user concurrency (`c=2`)**.
  - Added `studio-3060` (ComfyUI + Raylight BAR1-P2P + SageAttention) orchestrated via `llm-switch`, running **Z-Image Turbo** (`14.8s`, or 3× parallel `batch3`), **Chroma1-HD** (`118s`), and **Wan2.2 A14B T2V/I2V** (`96–143s`) on the exact same rig.
