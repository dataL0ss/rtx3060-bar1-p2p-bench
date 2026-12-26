# Asymmetric Tri-GPU "F1" Architecture: Two Frontier-Class Vision Models for Two Concurrent Users on 3× RTX 3060 12 GB

> **Date:** Dec 24 – Dec 25, 2026  
> **Hardware:** 3× RTX 3060 12 GB (`sm_86`, `16 GiB` ReBAR1, BAR1-P2P `620.85.02` `3×3 OK`, `gpu-unlock 2.0.0`, `+2000/+2000/+1800 MHz` OC) · i9-7900X · 125 GiB DDR4  
> **Live Result:** Two fully uncensored, tool-calling, native-Vision models (`Gemma-4-26B-A4B Heretic` and `Qwen4-35B-A3B Heretic`) serving **up to 2 concurrent users (`max_num_seqs=2`)** at **`408–496.5 agg tok/s`** with **`89K–131K` context** — and hot-swapping between each other in **~9.5–11.6 seconds** (see [`cuda-checkpoint-hot-swap-and-studio.md`](cuda-checkpoint-hot-swap-and-studio.md)).

---

## 1. The Core Architectural Idea: Asymmetric Tri-GPU Placement

Consumer 3-GPU rigs on HEDT platforms rarely have three identical PCIe links or three headless cards. On this X299 workstation:
- **GPU 0** (`PCIe 3.0 x16`, headless) and **GPU 1** (`PCIe 3.0 x16`, headless) share a **`10.25 GB/s`** symmetric direct BAR1-P2P link (`12.2 µs` wire RTT) and **`~760 GB/s`** combined GDDR6 bandwidth.
- **GPU 2** (`PCIe 3.0 x8`) drives the Wayland/Hyprland desktop (`~1.1–1.4 GiB` used), leaving **`~10–11 GiB` free** — too small and asymmetric for `TP=3` (which is also mathematically blocked on Gemma-4's 2 global KV heads), and bottlenecked if put in a `PP=3` pipeline.

Instead of wasting GPU 2 or slowing down GPUs 0 & 1, the **Tri-GPU F1** design turns GPU 2 into a **zero-overhead Vision & Embedding Co-Processor** accessed over BAR1-P2P:

```text
                ┌──────────────────────────────────────────────────────┐
                │  GPU 2 (PCIe 3.0 x8 · Wayland Display + Co-Processor)│
                │  • Full BF16 Vision / OCR Tower (SigLIP / Qwen3-VL)  │
                │  • Bit-Exact BF16 embed_tokens (970–1,408 MiB)       │
                │  • DFlash2 Selector Codebooks (Qwen4, +242 MiB/GPU)  │
                │  • ~4.8–5.5 GiB total used (leaves ~6.5 GiB free)    │
                └──────────────────────────┬───────────────────────────┘
                                           │ BAR1-P2P UVA Triton Gather
                                           │ (6.95 µs/call inside CUDA Graph!)
                       ┌───────────────────┴───────────────────┐
                       ▼                                       ▼
      ┌─────────────────────────────────┐     ┌─────────────────────────────────┐
      │   GPU 0 (PCIe 3.0 x16 Headless) │◄───►│   GPU 1 (PCIe 3.0 x16 Headless) │
      │   • TP=2 MoE + Attn + Drafter   │10.25│   • TP=2 MoE + Attn + Drafter   │
      │   • 0 MiB Vision / 0 MiB Embed  │GB/s │   • 0 MiB Vision / 0 MiB Embed  │
      │   • 89K FP8 / 98–131K BF16 KV   │ P2P │   • 89K FP8 / 98–131K BF16 KV   │
      │   • ~11.6–11.7 GiB / 12 GiB     │     │   • ~11.6–11.7 GiB / 12 GiB     │
      └─────────────────────────────────┘     └─────────────────────────────────┘
```

### Why This Unlocks Everything
1. **CUDA-Graph-Safe BAR1-P2P UVA `embed_tokens` (`6.95 µs/call`):** A custom `@torch.library.custom_op` Triton kernel gathers bit-exact BF16 token embeddings directly from `cuda:2` over BAR1-P2P inside captured CUDA graphs (storing the peer tensor in a global dict to avoid `torch.compile` FakeTensor cross-device errors). That immediately frees **`704–970 MiB/GPU`** on GPUs 0 & 1 with virtually zero latency cost.
2. **Dedicated GPU-2 Vision Tower (`0 MiB` on GPUs 0 & 1):** Both Gemma-4's SigLIP tower (`1,092.5 MiB` BF16) and Qwen4's Qwen3-VL ViT (`852 MiB` BF16) live exclusively on GPU 2 (`VLLM_*_VISION_DEVICE=cuda:2`, `--mm-encoder-tp-mode data`), leaving every byte of compute-GPU VRAM for decode weights and long-context KV cache.
3. **2 Concurrent Users (`max_num_seqs=2`) with Full Context:** Because GPUs 0 & 1 no longer carry Vision or BF16 embeddings, each model holds **`89K` FP8 KV** (Qwen4) or **`98K–131K` BF16 KV** (Gemma-4) alongside `K=7` speculative decoding and power-of-2 CUDA graphs (`[1, 2, 4, 8, 16]` — covering `c=1` at batch 8 and `c=2` at batch 16).

---

## 2. Side-by-Side: The Two Live Flagship Vision Models

| Metric | Flagship #1: **Gemma-4-26B-A4B Heretic** (`f1_e8` live / `f1_e5b` max) | Flagship #2: **Qwen4-35B-A3B Heretic** (`q4_f1_champ_e8_80k` live) |
|---|---|---|
| **Target Weights** | `gemma-4-26B-A4B-heretic-AWQ` (INT4 `g32`, uncensored) | `Qwen4-35B-A3B-Heretic-W4A16` (GPTQ INT4 experts + Marlin INT4/8 dense, uncensored) |
| **Speculative Drafter** | `gemma4-26b-a4b-dspark-shared-embed` (5L DSpark, `K=7`, 32K vocab) | `Qwen4-35B-A3B-DFlash2-Agent` (5L DFlash2, `K=7`, lossless pruned 124K INT4 head) |
| **VRAM (GPU 0 / 1 / 2)** | `11.6 / 11.6 / 5.4 GiB` (`f1_e8`) | `11.7 / 11.7 / 4.8 GiB` |
| **Context & KV Cache** | **`98,304`** (`f1_e8`) / **`134,784`** (`f1_e5b`) lossless **BF16 KV** | **`89,000`** **FP8 KV** (`81,920` max_model_len) |
| **6-Domain Panel Med (`t=0`)** | **`333.6 tok/s`** (`f1_e8`) · **`367.7 tok/s`** (`f1_e5b`) | **`307.4–332.8 tok/s`** (`309.9` mean, `AL = 3.971`) |
| **Coding / JSON Peaks (`c=1`)** | **`431.4–435.2`** (`f1_e8`) · **`481.6` py / `451.2` JSON** (`f1_e5b`) | **`326.8` py / `360.0` Rust / `412.3` JSON** |
| **2 Concurrent Users (`c=2` Agg)** | **`444.9 tok/s`** (`f1_e8`) · **`496.5 tok/s`** (`f1_e5b`) | **`408.0–465.6 tok/s`** |
| **Native Vision OCR (GPU 2)** | **`7/7` verbatim @ `294.3–337.8 tok/s`** (`548 ms` TTFT) | **`7/7` verbatim @ `393.1–410.0 tok/s`** (**`266–276 ms` TTFT**, 2× faster!) |
| **Long-Context Needle Retrieval** | **`3/3` @ `127,025` tok** (`1,299 tok/s` prefill) | **`3/3` @ `51K` (`3,780` pref) & `75.6K` (`3,712` pref)** |
| **Tool Calling & Uncensored** | `gemma4` parser **PASS** · Heretic **PASS** (`0` refusals) | `qwen4` parser **PASS** · Thinking `392.8` · Heretic **PASS** |
| **Hot-Swap Wake from 0 MiB** | **`3.45 s`** (full swap from Qwen4: **`9.46 s`**) | **`5.4–5.9 s`** (full swap from Gemma-4: **`11.65 s`**) |

---

## 3. Model-Specific Engineering Breakthroughs

### Gemma-4-26B-A4B Heretic (`hillclimb-gemma4`)
1. **K-Padded Marlin INT4 (`VLLM_GEMMA4_PAD_K=1`):** Zero-padded `K: 1056 → 1088` (`1088 % 64 == 0`), unlocking Marlin INT4 on all `30×` target + `5×` DSpark `mlp.down_proj` layers that previously fell back to BF16 (`+142 MiB/GPU` freed, `-0.41 ms/round`).
2. **Decoupled Marlin `lm_head` (`4`-bit or `8`-bit):** Re-tied outer `ParallelLMHead` so the old `704 MiB` BF16 head is actually released (`→ 202 MiB` INT4 in `f1_e5b` for max speed, or `358 MiB` INT8 in `f1_e8` for `>0.9999` cosine logit fidelity).
3. **Upstream Multimodal + DSpark Bug Fix:** Prevented `Qwen3DSparkModel` from inheriting `is_mm_prefix_lm=True` from `Gemma4ForConditionalGeneration`, restoring `FLASH_ATTN` on DSpark's 5 causal layers and eliminating FlashInfer's ~450 MiB workspace overhead and `kv_len=1` CUDA graph crash.
4. **Progression:** `258.3` (text-only 64K baseline) → `343.4` (`f1_e2g`) → `357.7` (`f1_e3b`) → `362.4` (`f1_e4`, `K=7`) → **`367.7` med / `481.6` peak** (`f1_e5b`, `fuse_allreduce_rms` + `qk_norm_rope` + `MB=2048`).

### Qwen4-35B-A3B Heretic (`hillclimb-qwen4-heretic-f1`)
1. **GPU-2 BAR1-P2P DFlash2 Selector Codebooks (`e4`):** Moved DFlash2's candidate selector codebooks onto GPU 2 alongside Vision and `embed_tokens`, freeing **`+242 MiB/GPU`** on GPUs 0 & 1 and expanding FP8 KV capacity by **+72% (`53.6K → 92.0K` tokens)**.
2. **100% Lossless Pruned `124,160`-Token INT4 Draft `lm_head` (`e5`):** Kept the full 248K INT8 target `lm_head` for exact verification while pruning the draft `lm_head` to `124,160` INT4 `g32` (`64 MiB/GPU`) — adding **`+14.3 tok/s` mean** (`412.3` JSON, `410.0` OCR). Pruning further to `65,536` (`e9`) dropped 1.14% of code/SQL tokens and hurt acceptance (`3.957 → 3.792`), so `124,160` was kept.
3. **Mixed-Precision DFlash2 (`e8`, `fc=8, attn=8, mlp=4`):** Outperformed both all-4-bit (`4/4/4`) and all-8-bit (`8/8/8`) drafters, reaching **`332.8 tok/s`** 6p median and `AL = 3.971`.
4. **Preserved BF16 Fused Triton Hyper-Connections + Host-RAM PLE:** Kept all 81 GatedResidual Hyper-Connections in fused BF16 and the 20.5 GB FP8 PLE n-gram table in host DDR4 with Transparent Huge Pages (`engram_config: {cpu_offload: true, use_thp: true}`).
5. **Physical Ceiling Reached:** At `~3.45 GiB/round/GPU` across `TP=2` (`360 GB/s` effective) + `2.1 ms` for 80× BAR1-P2P AllReduce + `0.75 ms` DFlash2 overhead (`~12.6–13.0 ms/round`), `AL = 3.971` gives a physical ceiling of `~305–315 tok/s` mean (`330–415` on high-acceptance code/JSON/OCR) — meaning `q4_f1_champ_e8_80k` operates at **~95–100% of the GA106 hardware limit**.
