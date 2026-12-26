# Stacking BAR1-P2P (`620.85.02`) + `gpu-unlock` (`2.0.0`) on 3× RTX 3060 12 GB

This follow-up stacks two orthogonal consumer-GeForce unlocks on the same **3× NVIDIA GeForce RTX 3060 12 GB LHR (`GA106`, `10de:2504`)** Linux workstation (`i9-7900X`, `x16 / x16 / x8`, 125 GiB DDR4, Linux `7.3.6-17`):

1. **BAR1-P2P Kernel Module Patch (`NVIDIA Open 620.85.02`):** [`patch/nvidia-open-620.85.02-bar1-p2p.patch`](../patch/nvidia-open-620.85.02-bar1-p2p.patch) — restores full **`3×3 OK`** direct PCIe Peer-to-Peer transfers (`10.25 GB/s` `0↔1`, `9.48 GB/s` NCCL AllReduce BusBW).
2. **[`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) (`v2.0.0`, DKMS + initramfs):** lifts NVIDIA's half-rate FP32-accumulated Tensor Core cap (`FP16`, `BF16`, `TF32`) in early boot *before* `nvidia.ko` binds by programming `ss0=0x88888888`, `ss1=0x8` and issuing an FLR across all three GPUs concurrently (~1 s total, including the Wayland display card on GPU 2).

Because `gpu_unlock.ko` completes its FLR and handoff in `initramfs` immediately ahead of `nvidia.ko` (via `/etc/mkinitcpio.conf.d/zz-gpu-unlock.conf`), **both unlocks compose cleanly with zero driver conflict and zero P2P/NCCL regression**.

![Stacking BAR1-P2P + gpu-unlock on 3× RTX 3060](../paper/figures/fig5_bar1_p2p_plus_gpu_unlock.png)

---

## Boot Verification (Kernel `7.3.6-17`)

- **Initramfs load order:** `zz-gpu-unlock.conf` inserts `gpu_unlock` directly before `nvidia` in `MODULES`; kernel cmdline appends `gpu_unlock.targets=all`.
- **Kernel log (`journalctl -k -b | grep gpu_unlock`):** all three `GA106` cards (`0000:17:00.0`, `0000:65:00.0`, `0000:b3:00.0`) completed `claim → layout → dma → gfw → fwsec → publish → host (ss0=0x88888888 ss1=0x8) → flr → handoff (ret=0, retained=0) → unlocked`.
- **BAR1-P2P verification (`nvidia-smi topo -p2p r`):** **`3×3 OK`** across `GPU0`, `GPU1`, and `GPU2` on patched `620.85.02`.

---

## Full A/B Benchmark Results (`BEFORE` = BAR1-P2P only vs. `AFTER` = BAR1-P2P + `gpu-unlock 2.0.0`)

Raw JSONs: [`results/gpu-unlock-stacked/`](../results/gpu-unlock-stacked/) (`before.json`, `after.json`, `comparison.json`). Same kernel (`7.3.6-17`), same driver (`620.85.02`), same clocks/power limits, same PyTorch `2.14.0+cu130` / vLLM `0.35.0rc1` stack. Every vLLM cold prefill prompt used a unique per-size salt and verified `cached_tokens = 0`.

### 1. Tensor Core Compute (`8192³` GEMM & Causal BF16 SDPA)

| Benchmark (3× Simultaneous Aggregate) | BEFORE (BAR1-P2P only) | AFTER (BAR1-P2P + `gpu-unlock`) | Gain |
|---|---:|---:|---:|
| **BF16 GEMM (FP32 acc)** | 79.64 TFLOPS (`26.98 / 27.43 / 25.23`) | **144.86 TFLOPS** (`49.24 / 50.02 / 45.61`) | **+81.9% (`1.82×`)** |
| **FP16 GEMM (FP32 acc)** | 80.01 TFLOPS (`26.97 / 27.28 / 25.76`) | **133.80 TFLOPS** (`47.90 / 48.39 / 37.51`) | **+67.2% (`1.67×`)** |
| **TF32 GEMM (FP32 acc)** | 38.94 TFLOPS (`13.42 / 13.60 / 11.93`) | **68.56 TFLOPS** (`23.99 / 24.21 / 20.37`) | **+76.1% (`1.76×`)** |
| **FP16 GEMM (FP16 acc)** | 78.25 TFLOPS (`26.79 / 27.10 / 24.35`) | **139.43 TFLOPS** (`47.37 / 47.83 / 44.23`) | **+78.2% (`1.78×`)** |
| **SDPA / FlashAttention (BF16 Causal)** | 72.69 TFLOPS (`24.85 / 25.16 / 22.68`) | **112.36 TFLOPS** (`38.52 / 38.76 / 35.08`) | **+54.6% (`1.55×`)** |

### 2. Multi-GPU Fabric (BAR1-P2P & NCCL — Zero Regression Confirmed)

| Benchmark | BEFORE (BAR1-P2P only) | AFTER (BAR1-P2P + `gpu-unlock`) | Delta |
|---|---:|---:|---:|
| **BAR1-P2P `0 ↔ 1` (512 MiB unidir)** | 10.25 GB/s | **10.25 GB/s** | **0.0%** |
| **BAR1-P2P `0 ↔ 1` (128 MiB bidir agg)** | 10.23 GB/s | **10.23 GB/s** | **0.0%** |
| **BAR1-P2P 3×3 Matrix (128 MiB)** | `0↔1`: 10.24 · `0/1→2`: 5.16 · `2→0/1`: 6.58 | **`0↔1`: 10.25 · `0/1→2`: 5.17 · `2→0/1`: 6.58** | **identical** |
| **NCCL FP16 AllReduce (GPUs `0,1` `x16+x16`, 256 MiB BusBW)** | 9.46 GB/s | **9.48 GB/s** | **+0.2%** |

### 3. Real-World LLM Serving — vLLM `Qwen4-35B-A3B` (`PP=3` `14,14,12` + `MTP K=3` + 64K Pruned Draft)

| Metric (`c=1`, `temperature=0.0`, thinking off) | BEFORE (BAR1-P2P only) | AFTER (BAR1-P2P + `gpu-unlock`) | Gain |
|---|---:|---:|---:|
| **Cold Prefill 4K (`4,734` tok, `cached=0`)** | 3,924.7 tok/s (`1.21 s`) | **5,387.7 tok/s (`0.88 s`)** | **+37.3% (`−27.3%` TTFT)** |
| **Cold Prefill 16K (`19,678` tok, `cached=0`)** | 4,458.9 tok/s (`4.41 s`) | **6,135.8 tok/s (`3.21 s`)** | **+37.6% (`−27.2%` TTFT)** |
| **Cold Prefill 32K (`39,436` tok, `cached=0`)** | 4,506.5 tok/s (`8.75 s`) | **6,212.6 tok/s (`6.35 s`)** | **+37.9% (`−27.4%` TTFT)** |
| **Cold Prefill 58K (`72,277` tok, `cached=0`)** | 4,505.4 tok/s (`16.04 s`) | **6,201.5 tok/s (`11.65 s`)** | **+37.6% (`−27.4%` TTFT)** |
| **Decode `c=1` (6-prompt median)** | 155.38 tok/s (`191.7` JSON / `168.0` Python) | **150.06 tok/s** (`189.7` JSON / `169.2` Python) | ~flat (VRAM-BW bound) |

---

## Key Takeaway

Stacking `BAR1-P2P` with `gpu-unlock` attacks **both** halves of the consumer-GeForce AI bottleneck on three `$200` Ampere cards:
- **BAR1-P2P** removes the multi-GPU PCIe transfer wall (`2.5×` P2P, `2.3×` NCCL AllReduce, faster `TP`/`PP` collectives).
- **`gpu-unlock`** removes the half-rate Tensor Core cap (**`144.9 TFLOPS`** aggregate BF16, **`+54.6%`** FlashAttention/SDPA, and **`+37.6%` real-world vLLM cold prefill** — ingesting **72,277 tokens in 11.65 s** at **`6,202 tok/s`** while keeping `10.25 GB/s` P2P and `>150–190 tok/s` single-user decode completely intact).
