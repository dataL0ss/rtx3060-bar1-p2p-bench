# Multi-Engine Local LLM Inference Optimization Ledger (3× RTX 3060 12 GB)

> **Period:** Dec 2 – Dec 25, 2026  
> **Hardware:** 3× NVIDIA GeForce RTX 3060 12 GB LHR (`GA106`, `sm_86`, 36 GiB VRAM total) · Intel Core i9-7900X (10C/20T, 44 PCIe 3.0 lanes) · 125 GiB quad-channel DDR4-2400 · Omarchy Linux (`7.3.10`)  
> **Unlocked Driver Stack:** BAR1-P2P patched NVIDIA open kernel modules (`620.85.02`, `3×3 OK`, `10.25 GB/s` symmetric `GPU0 ↔ GPU1`) + `gpu-unlock 2.0.0` (`144.9 TFLOPS` 3× BF16 GEMM, `112.4 TFLOPS` BF16 SDPA) + 24/7 GDDR6 OC (`+2000/+2000/+1800 MHz`, `~380–393 GB/s` D2D on compute GPUs).

This ledger documents every local LLM optimization campaign run on this rig across **four inference engines** (`vLLM`, `ExLlamaV3`, `llama.cpp`, and `Strata` / `Betelgeuse`), including both the breakthroughs and the dead ends. Every experiment followed noise-controlled A/B benchmarking with quality, tool-calling, long-context needle retrieval, and repeatability gates.

---

## Master Comparison Table (Best Qualified Config per Campaign)

| Campaign | Date | Model | Engine & Topology | `c=1` Med (Peak) | `c=2` / Multi Agg | Prefill | Context & KV | Vision | Notes |
|---|---|---|---|---:|---:|---:|---|---|---|
| **1. `hillclimb-3060`** | Dec 2–3 | Qwen3-30B-A3B AWQ | vLLM `0.34` `TP=2` (`0,1`) | `148.2` | `341.5` (`c=4`) | `3,674` (4K) | 16K FP16 | No | First BAR1-P2P climb (`140.1 → 148.2`) |
| **2. `hillclimb-qwen4`** | Dec 9–14 | Qwen4-35B-A3B W4A16 | vLLM `0.35` `PP=3` (`1,2,0`) + MTP `K=3` | `165.3–171.7` (`208`) | `235.8–299.6` (`c=2`) | `4,905` (54K) | 131K FP8 (`240.8K`) | Yes | 3-round climb (`51.7 → 171.7`, **3.3×**); upstream PRs submitted |
| **3. `hillclimb-inkling2`** | Dec 14 | Inkling-2-Mini NVFP4/MXFP8 | vLLM `0.35` `TP=2` (`0,1`) + DSpark `K=2` | `127.1` (`161.9`) | `199.4` (`c=2`) | `1,918` (23K) | 131K FP8 (`132.3K`) | Text-only | 24→48L looped MoE; GPU 2 free |
| **4. `hillclimb-cascade3`** | Dec 21 | Cascade-3 30B-A3B NVFP4 | vLLM `0.35` `TP=2` (`0,1`) + MTP `K=1` | `256.5` (`274.0`) | `376.6` (`c=2`) | `3,522` (27K) | 64K BF16 (`163–200K`) | No | Hybrid Mamba-2+Attn+MoE (`64.9 → 256.5`, **3.95×**) |
| **5. `hillclimb-strata-3060`** | Dec 21–22 | Qwen4-35B-A3B GSQ-IQ2_S | Strata `0.1.89` **1× GPU 0** + MTP `K=8` | `156.6` (`188.3` T2) | **`97.0`** (`x8`) / `143.7` (`x4`) | `2,627` (16K) | 256K INT8 | No | **1× RTX 3060 beat RTX 5070 at `x8` (+32%)** |
| **6. `qwen4-fresh-300`** | Dec 22 | Qwen4-35B-A3B EXL3 3.05bpw | ExLlamaV3 `1.7.5` `TP=2` + DFlash2 + GPU 2 ViT | `204.1` (`242.8`) | `254.3` (`c=2`) | `2,844` (32K) | 131K `q8` | **Live (GPU 2)** | Custom `libp2p_ar.so` CUDA P2P collective (`91.0 → 204.1`) |
| **7. `3060sudoingX`** | Dec 24 | Qwen4-35B-A3B Heretic GGUF | Custom `llama.cpp` `-sm tensor` (2 GPU) / `-sm layer` (3 GPU) | `204.0` (`206.5` 2-GPU) / `180.6` (3-GPU) | `188.0` (`c=2`, 3-GPU) | `2,061` (16K) | 64K (2-GPU) / 262K `q8_0` (3-GPU) | **Live (3-GPU)** | +1,299 LOC custom CUDA BAR1-P2P AR / CWGRAPH / Meta-BS |
| **8. `hillclimb-gemma4` (F1)** | Dec 24 | **Gemma-4-26B-A4B Heretic AWQ** | **vLLM `0.35` `TP=2` + DSpark `K=7` + GPU 2 Vis/Embed** | **`367.7`** (`481.6`) [`e5b`] / **`333.6`** (`435.2`) [`e8`] | **`496.5`** [`e5b`] / **`444.9`** [`e8`] (`c=2`) | `1,299` (127K) | **131K / 98K BF16** | **Live (GPU 2, 7/7)** | **LIVE FLAGSHIP #1** (2 concurrent users) |
| **9. `hillclimb-qwen4-heretic-f1`** | Dec 25 | **Qwen4-35B-A3B Heretic W4A16** | **vLLM `0.35` `TP=2` + DFlash2-Agent `K=7` + GPU 2 Vis/Embed** | **`307.4–332.8`** (`412.3` JSON) | **`408.0–465.6`** (`c=2`) | **`3,712–3,780`** (51–76K) | **89K FP8** | **Live (GPU 2, 7/7 @ `393–410`)** | **LIVE FLAGSHIP #2** (~95–100% of GA106 ceiling) |

---

## Campaign-by-Campaign Breakdown

### 1. `hillclimb-3060` — Qwen3-30B-A3B AWQ (Dec 2–3)
- **Goal:** First real-world LLM serving climb immediately after unlocking BAR1-P2P on dual RTX 3060s (`i7-7820X` era).
- **What worked:** `FULL_DECODE_ONLY` CUDA graphs `[1, 2, 4, 8, 16]`, `fuse_allreduce_rms`, and `max-num-batched-tokens 4096` pushed `c=1` from `140.1` → **`148.2 tok/s`**, `c=4` aggregate to **`341.5 tok/s`**, and 4K prefill to **`3,674 tok/s`**.
- **Legacy:** Established the shared GPU ops scripts (`apply_gpu_oc.sh`, `gpu_fancurve.py`, `gpu_memclk_follow.py`, live telemetry HUD) reused by every subsequent campaign.

### 2. `hillclimb-qwen4` & Community Submissions — Qwen4-35B-A3B (Dec 9–14)
- **Goal:** Fit and accelerate Qwen4-35B-A3B (256-expert MoE + GDN linear attention + QSA sparse self-attention + 20.5 GB PLE n-gram table) at 128K+ context on 3× RTX 3060s.
- **3-Round Progression:**
  1. Baseline (`PP=3`, no MTP): `51.7 tok/s`
  2. Stock MTP `K=2`: `75.4 tok/s`
  3. Custom all-linear quantization (`build_tp2_quant.py`: AWQ INT4 experts + MSE INT4 GDN/shared/MTP + MSE INT8 QSA/`lm_head`, PLE in host DDR4 with THP): `112.8 tok/s`
  4. Pruned 64K INT4 draft `lm_head`: `145.8 tok/s`
  5. Fused Ampere software-E4M3 `qsa_prepare` + `PP=3 (15,12,13)` on `CUDA_VISIBLE_DEVICES=1,2,0` + `VLLM_MARLIN_USE_ATOMIC_ADD=1` + GDDR6 OC: **`165.3–171.7 tok/s`** (`208` peak), `235.8–299.6` `c=2`, `4,905 tok/s` 54K prefill, `240.8K` FP8 KV.
  - Also achieved **`158.9 tok/s`** headless `TP=2` (`HC8` hyper-connections quantized to MSE INT8, saving `1.16 GiB` VRAM + UVA `embed_tokens`).
- **Key Gotcha Discovered & Documented:** Setting `cudagraph_capture_sizes: [1]` with `MTP K=3` silently forces 4-token verify steps onto eager execution (`85.7 → 33.5 tok/s`). Capture sizes `[1, 2, 4]` (or power-of-2 covering `K+1`) are mandatory.
- **Community Contributions (`sybil-submit`):** Packaged reproducible recipe & 6/6 gate proof (`106.3K` needle in `23.6s` = `4,503 tok/s`) for `local-ai-registry` and `inference-optimisation-skill`.

### 3. `hillclimb-inkling2` — Inkling-2-Mini Looped MoE (Dec 14)
- **Challenge:** 24→48L looped MoE (`NVFP4` L0–19, `MXFP8` L20–23) with a bundled 3L DSpark drafter on 2× RTX 3060 (`GPU 2` left free).
- **What worked (`w8_marlin.py` + Ampere patch):**
  - On-the-fly INT8 `g128` Marlin quantization for BF16 attention, `lm_head`, and DSpark MLP.
  - Bit-exact TP-local `markov_argmax` + Humming `Stream-K`.
  - **Short-block DSpark `K=2`:** Default `K=7` caused massive expert-union bandwidth amplification across the looped MoE layers; dropping to `K=2` lifted decode from `81.3` → **`127.1 tok/s`** (`161.9` peak), **`199.4`** `c=2`, `132.3K` FP8 KV.

### 4. `hillclimb-cascade3` — Nemotron Cascade-3 30B-A3B NVFP4 (Dec 21)
- **Challenge:** 52-layer hybrid Mamba-2 + Attention + MoE (ModelOpt NVFP4) would not fit KV blocks in `TP=2` unquantized, and had no native vLLM MTP drafter.
- **What worked (**`3.95×` gain: `64.9 → 256.5 tok/s`**):**
  - `cascade3_marlin.py` on-the-fly Marlin quant (Mamba `in/out_proj` + shared experts INT4 `g32`; Attn INT8 `g128`; `lm_head` INT8/INT4) unlocked `TP=2` (`64.9 → 200.5` stock → `217.5–227.1` OC).
  - Converted an MLX 4-bit `g64` KL-distilled MTP shard into `compressed-tensors` INT4 `g32` Marlin (`Cascade-3-MTP-W4A16`).
  - Pruned 32K INT4 draft `lm_head` + `TRITON_ATTN` + BF16 KV hit **`256.5 tok/s`** `c=1` (`274.0` peak), **`376.6 tok/s`** `c=2`, `75–85 ms` TTFT, `3/3` needles @ 27K, with GPU 2 completely free.
- **Dead Ends:** `MTP K=3` (`141–152 tok/s`), `MTP K=2` (`239.1 tok/s`), unpruned 131K draft `lm_head` (`210.6 tok/s`).

### 5. `hillclimb-strata-3060` — Single-GPU (1× RTX 3060) vs RTX 5070 (Dec 21–22)
- **Goal:** Challenge published RTX 5070 12 GB Strata benchmarks (`174.8 tok/s` decode, `73.5 tok/s` at `x8` parallel) using **only GPU 0** (`+2400 MHz` OC = `388.6 GB/s` D2D) at `256K` context.
- **What worked:** Strata `v0.2.37` (Engine `0.1.89`) on `Qwen4-35B-A3B GSQ-RCO-IQ2_S` with `--vram-reserve-mib 64 --kv-grow --kv int8 --ple-io ram --spec 8` + `STRATA_SPEC_COST=1`, `STRATA_KQP_PARALLEL=0`, `STRATA_ROUTE_TAIL_SKIP=7`, `STRATA_EXPERT_V2=1`, `STRATA_QFUSE=1`, `STRATA_HC_Q8_TC=1`:
  - **`156.6 tok/s`** custom median (`176.5` peak), `standard-v1` **`153.7`** short / **`188.3`** T2 / `2,627` 16K prefill.
  - **`97.0 agg tok/s` at `x8` parallel — +32% faster than the RTX 5070's `73.5 tok/s`** on a 5-year-old 12 GB GA106 card!
- **Dead Ends:** Betelgeuse `0.10.1` plateaued at `69.16 tok/s` (PCIe 3.0 miss stalls); `Compact.strata` (`68.8–82.1`); `Q4_K_S` (`110.6`); `+2600 MHz` OC regressed from GDDR6 error retries.

### 6. `qwen4-fresh-300` — ExLlamaV3 + Custom CUDA BAR1-P2P Collective (`libp2p_ar.so`) (Dec 22)
- **Goal:** Push ExLlamaV3 `1.7.5` (`Qwen4-35B-A3B-EXL3-3.05bpw` + `DFlash2-exl3-4.0bpw`, `b=7`, `131K q8` KV) past `200 tok/s` with live Vision on GPU 2.
- **Custom CUDA Engineering:**
  - Wrote a 531-line CUDA BAR1-P2P collective (`libp2p_ar.so`): `cudaIpcOpenMemHandle` 8-block AllReduce using `st.global.wt.v4.u32` peer stores and 128B-isolated `ld.acquire.sys` / `st.release.sys` sync flags, plus Broadcast & Gather (`EXL3_TP_P2P_{AR,BC,GA}=1`).
  - Split all 10 QSA layers across `TP=2`, FP16-first `topk`, direct `cuda:0` 122K draft `lm_head`, 64B greedy `OutputGather`, and a 650-line Hermes-ready FastAPI server.
- **Result:** Baseline `90.99` → **`204.12 tok/s`** median (`242.8` Python, `242.6` math, `232.9` JSON, `~20.2 ms/round`), **`254.33`** `c=2`, `2,844` 32K prefill (`30.7×` prefix cache), live GPU-2 Vision OCR (`54.5 ms` warm), `3/3` needles @ 58.7K & 107.6K.
- **Dead Ends:** `tp_backend=nccl` (`-20%`), `TP=3` (`183.5`), `LS=2` (`104.8`), `dynamic_draft=True` (`37–57`), `32K` draft vocab (dropped Python acceptance `4.92 → 4.00`).

### 7. `3060sudoingX` — Custom `llama.cpp` CUDA BAR1-P2P Engineering (Dec 24)
- **Goal:** Bring BAR1-P2P AllReduce, multi-GPU CUDA graphs, and GPU backend sampling to `llama.cpp` (`rtx3060-p2p-wild` branch, **+1,299 / -91 LOC across 6 files**) for `Qwen4-35B-A3B-Uncensored-Heretic-v3` GGUF.
- **Custom C++/CUDA Patches:**
  - `ggml-cuda/allreduce.{cu,cuh}` (+960 LOC): Direct BAR1-P2P VRAM all-reduce (`GGML_CUDA_AR_P2P=1`), zero-host-sync mode (`GGML_CUDA_AR_NOSYNC=1`), fast F32/BF16 P2P kernels, 2-GPU & 3-GPU graph all-reduce.
  - `ggml-cuda/ggml-cuda.cu` (+299 LOC): Chunked multi-GPU whole-pass CUDA graph capture (`CWGRAPH`).
  - `ggml-backend-meta.cpp` (+122 LOC): `GGML_META_EVENTS=1` (keeps `h_nextn_dev` in VRAM with zero CPU bounce).
  - `llama-{context,model}.cpp`: `LLAMA_META_BS=1` (GPU backend sampling on `-sm tensor` Meta backend, which alone added **`+25.5 tok/s`**, `23.6 → 18.5 ms/round`) + `LLAMA_DRAFT_LAYER_TYPE=q4_0`.
- **Results (47-row ledger, 97 runs):**
  - **2× RTX 3060 (`0,1`, `-sm tensor`, GPU 2 free):** Probe median **`204.00 tok/s`** (`206.46` peak), 6-prompt panel `175.21` (Math `207.8`, Python `202.7`, JSON `189.5`), 16K prefill `2,060.9 tok/s`, **`5.3–5.9s` cold startup**.
  - **3× RTX 3060 (`2,1,0`, `-sm layer`, `262K q8_0` KV, live Vision):** Probe **`180.63 tok/s`**, Panel `168.20`, `c=2` **`188.0`**, 6/6 quality, Vision OCR `0.94s`, `3/3` needles @ 57.7K & 105.7K.

### 8 & 9. Tri-GPU "F1" Architecture — Gemma-4-26B-A4B & Qwen4-35B-A3B Heretic (Dec 24–25)
These two campaigns represent the culmination of the entire rig's engineering — pushing both flagship uncensored Vision models into the **`333–482 tok/s` (`c=1`)** and **`408–496 tok/s` (`c=2`)** regime with live Vision and `89K–131K` context. See the dedicated architecture deep dive in [`tri-gpu-f1-architecture.md`](tri-gpu-f1-architecture.md).

---

## Cross-Campaign Lessons Learned

1. **Quantize dense/head layers carefully — acceptance length (`AL`) is king under speculative decoding:**
   - On Qwen4-35B, dropping target `lm_head` or `QSA` from INT8 → INT4 cut draft acceptance length (`3.97 → 3.69` / `3.75`) and lost net throughput despite saving bandwidth.
   - Keeping **target `lm_head` & QSA in INT8** while pruning the **draft `lm_head` to 100% lossless 124,160-token INT4** gave the best of both worlds (`+14.3 tok/s` mean, zero quality loss).
2. **Power-of-2 CUDA Graph alignment (`K+1 = 8`) matters:**
   - Both Gemma-4 (`DSpark K=7`) and Qwen4 (`DFlash2 K=7`) peaked at `K=7` (`K+1=8`), cleanly matching power-of-2 CUDA graph capture buckets (`[1, 2, 4, 8, 16]`) for both `c=1` (`8`) and `c=2` (`16`).
3. **Asymmetric 3-GPU topology beats symmetric `PP=3` on `x16 / x16 / x8` hardware:**
   - Treating GPU 2 (`PCIe 3.0 x8`, display card) as a **dedicated co-processor** (Vision tower + BAR1-P2P BF16 `embed_tokens` + DFlash2 selector codebooks) keeps GPUs 0 & 1 (`x16 + x16`, `10.25 GB/s` P2P) 100% focused on `TP=2` decode/verify + large KV caches.
4. **Always compute the physical bandwidth ceiling first:**
   - On Qwen4-35B F1 (`~3.45 GiB/round/GPU` @ `360 GB/s` effective + `2.1 ms` 80× P2P AllReduce + `0.75 ms` DFlash2 = `~12.6–13.0 ms/round`, `AL = 3.971`), the physical ceiling is `~305–315 tok/s` mean (`~330–415` on code/JSON/OCR). Reaching `307–333` med / `412` JSON proved we hit **~95–100% of the GA106 silicon ceiling** and knew exactly when to stop climbing.
