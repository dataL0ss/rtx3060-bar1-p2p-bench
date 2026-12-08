# Unlocking PCIe BAR1 Peer-to-Peer Communication on Consumer Dual-RTX 3060 Hardware: Kernel Analysis and Empirical Tensor-Parallel LLM Serving Evaluation

**Date:** December 2, 2026  
**Platform:** Dual NVIDIA GeForce RTX 3060 12 GB (GA106) · Intel Core i7-7820X (X299) · Linux 7.3.6 · NVIDIA Open Kernel Modules 620.73.04

---

## Abstract

Modern NVIDIA Linux drivers ship a complete, production-grade PCIe Base Address Register 1 (BAR1) peer-to-peer (P2P) transport inside the open GPU kernel modules, yet artificially disable it on consumer GeForce SKUs and non-allowlisted host chipsets. On multi-GPU consumer workstations running tensor-parallel large language model (LLM) inference, this software restriction forces inter-GPU communication through host system memory staging and disables high-performance collective backends such as NCCL's `P2P/CUMEM` transport and vLLM's custom P2P `AllReduce` kernels.

In this paper, we port a surgical 10-file kernel patch derived from `QuixiAI/open-gpu-kernel-modules` onto upstream NVIDIA Open GPU Kernel Modules **620.73.04** running on Linux **7.3.6** with unmodified userspace libraries (`CUDA 13.0`, `NCCL 2.30.7`, `PyTorch 2.14.0`, `vLLM 0.34.0`) and a live desktop compositor (Hyprland/Wayland) active on GPU 1. We evaluate the end-to-end impact on a consumer **dual-RTX 3060 12 GB (GA106)** workstation (Intel Core i7-7820X, ASUS TUF X299 MARK 1, 16 GiB Resizable BAR enabled on both cards, PCIe 3.0 x8 + x16 asymmetric topology). Unlocking BAR1 P2P flips `nvidia-smi topo -p2p` from `GNS` to `OK`, activates NCCL `P2P/CUMEM` and vLLM's `CUSTOM` P2P `AllReduce` backend, raises direct unidirectional GPU-to-GPU bandwidth from **4.06 GB/s to 6.59 GB/s (1.62×)** (reaching the physical PCIe 3.0 x8 ceiling), raises bidirectional aggregate bandwidth from **4.02 GB/s to 5.80 GB/s (1.44×)**, cuts 64 KiB NCCL `AllReduce` latency by **1.48×** (51.3 µs → 34.6 µs), and yields end-to-end throughput gains of **+4.7%** (single-stream decode), **+11.7%** (batch-8 decode), and **+7.5%** (prefill-heavy) when serving `Qwen/Qwen2.5-14B-Instruct-AWQ` with two-way tensor parallelism (`TP=2`). We further dissect the hardware roofline imposed by PCIe 3.0 x8 and Skylake-X cross-root-complex IIO routing, explaining why two-GPU consumer gains are bounded below larger PCIe 4.0 x16 clusters while remaining a zero-cost, display-safe performance win.

---

## 1. Introduction

Consumer GPUs such as the NVIDIA GeForce RTX 3060 12 GB (`GA106`) remain among the most cost-effective hardware options for local AI inference due to their high VRAM-per-dollar ratio (24 GB combined VRAM and 720 GB/s aggregate memory bandwidth in a two-card configuration). However, serving models whose weights and KV caches span multiple consumer cards using **Tensor Parallelism (TP)** requires two blocking `AllReduce` synchronizations per transformer layer—96 collective operations per generated token for a 48-layer model such as Qwen2.5-14B.

On datacenter GPUs, inter-GPU collectives operate over NVLink or direct PCIe P2P DMA. On consumer GeForce cards, NVIDIA's stock Linux driver rejects P2P initialization with `NV0000_P2P_CAPS_STATUS_GPU_NOT_SUPPORTED` (`GNS`), forcing:
1. CUDA peer copies (`cudaMemcpyPeerAsync`) to fall back to double-hop host RAM staging (`GPU0 → pinned host buffer → GPU1`);
2. NCCL to fall back from direct `P2P/CUMEM` to shared-memory (`SHM`) host transport; and
3. Inference engines such as vLLM to disable low-latency custom P2P `AllReduce` kernels (`custom_all_reduce.py`), leaving only host-staged `PYNCCL`.

Recent open-source driver work—including `tinygrad/open-gpu-kernel-modules`, `QuixiAI/open-gpu-kernel-modules`, `EKI-INDRADI/open-gpu-kernel-module-ai-patch`, and the clean-room Rust driver `QuixiAI/nvdriver`—demonstrated that NVIDIA's modern 610/620-series open kernel modules already contain a complete, chip-independent **static BAR1 PCIe P2P** implementation originally gated to Hopper/Blackwell and datacenter SKUs. While prior public benchmarks focused predominantly on headless 8× RTX 3090 or 8× Tesla V100 servers over PCIe 4.0 x16, little rigorous before/after data exists for **entry-level dual-GPU consumer desktops** (such as 2× RTX 3060 on PCIe 3.0 with an active desktop compositor).

This work addresses that gap with three concrete contributions:
- **Exact Kernel Port & Display-Safe Deployment:** We port the QuixiAI BAR1-P2P unlock patch onto upstream NVIDIA Open GPU Kernel Modules **620.73.04** for Linux **7.3.6**, verify 1:1 ABI compatibility with unmodified stock `nvidia-utils 620.73.04`, and deploy it inside an early-KMS Unified Kernel Image (UKI) with a live Hyprland/Wayland desktop running on GPU 1.
- **Controlled Multi-Layer A/B Evaluation:** We measure identical workloads before and after the driver change across three layers: (i) raw CUDA unidirectional and bidirectional peer transfers, (ii) NCCL 2.30.7 FP16 `AllReduce` sweeps across decode- and prefill-relevant payload sizes, and (iii) deterministic vLLM `TP=2` serving of `Qwen/Qwen2.5-14B-Instruct-AWQ`.
- **Platform Roofline Analysis:** We explain the observed asymmetric bandwidth (`6.59 GB/s` vs. `5.20 GB/s`) and cross-root-complex bidirectional ceiling (`5.80 GB/s`) in terms of Intel Skylake-X X299 PCIe lane bifurcation (x8 + x16) and IIO mesh peer routing.

---

## 2. Background & Driver Patch Architecture

### 2.1 Why Patched `open-gpu-kernel-modules` over `nvdriver`

Two open-source strategies exist for lifting NVIDIA's P2P restrictions on Linux:
1. **Clean-room Rust kernel driver (`QuixiAI/nvdriver`, `nvidia_rs.ko`):** Replaces `nvidia.ko` with a `#![no_std]` Rust driver. As of December 2026, physical silicon verification is mature on headless Tesla V100 (`GV100`), whereas its documentation explicitly notes that non-Volta GSP-RM and display-attached GPUs remain unvalidated on physical silicon.
2. **Surgical patch on NVIDIA's `open-gpu-kernel-modules`:** Retains NVIDIA's official GSP-RM, display (`nvidia-modeset`, `nvidia-drm`), and UVM (`nvidia-uvm`) subsystems intact while removing the software gates that disable native BAR1 P2P on pre-Hopper GeForce boards and non-allowlisted CPUs.

Because our test workstation runs a live Hyprland/Wayland compositor attached to GPU 1 (`Disp.A: On`), patching NVIDIA's upstream `open-gpu-kernel-modules` tag **`620.73.04`** provides zero-compromise display stability and exact userspace parity with `nvidia-utils 620.73.04-1`.

### 2.2 Anatomy of the BAR1-P2P Unlock Patch

NVIDIA's 620-series open kernel driver already implements the full BAR1 P2P data path (`UVM_GPU_LINK_PCIE_BAR1`, external `SYS_NONCOH` PTE generation, and `NV_P2PAPI_ATTRIBUTES_CONNECTION_TYPE_PCIE_BAR1`). On Ampere `GA106` (RTX 3060) paired with an Intel Skylake-X host, four distinct software gates block this path. Our patch (`quixiai-p2p.patch` + `EnableResizableBar=1`, 10 files, +75/−92 lines) removes each gate cleanly:

| File | Mechanism Unlocked | Relevance to Dual RTX 3060 / X299 |
|---|---|---|
| `src/nvidia/generated/g_kern_bus_nvoc.c` | Routes the `default` (pre-Hopper) `KernelBus` HAL table entries for `kbus*Bar1P2P*` to the chip-independent `*_GH100` implementations. | Enables BAR1 P2P HALs for Turing, **Ampere (`GA106`)**, and Ada instead of `NOT_SUPPORTED` stubs. |
| `src/nvidia/src/kernel/gpu/bus/arch/pascal/kern_bus_gp100.c` | Adds `_PCIE_BAR1` dispatch to `kbusCreateP2PMapping_GP100` and `kbusRemoveP2PMapping_GP100`. | Dispatches Ampere P2P mapping calls into the BAR1 P2P HALs. |
| `src/nvidia/src/kernel/gpu/bus/arch/hopper/kern_bus_gh100.c` | Removes the `PDB_PROP_KBUS_SUPPORT_BAR1_P2P_BY_DEFAULT` SKU gate in `kbusIsPcieBar1P2PMappingSupported_GH100`. | Permits BAR1 P2P whenever static BAR1 is enabled on both GPUs. |
| `src/nvidia/src/kernel/gpu/bif/kernel_bif.c` | Sets default `p2pOverride = 0x11` (read/write enabled, PCIe atomics kept off) and `pcieP2PType = NV_REG_STR_RM_PCIEP2P_TYPE_BAR1`. | Selects BAR1 P2P by default without needing manual regkeys. |
| `src/nvidia/src/kernel/platform/chipset/chipset_pcie.c` | Sets `bPciePeerWriteCapable = bPciePeerReadCapable = NV_TRUE` unconditionally. | Bypasses NVIDIA's host-bridge PCI ID allowlist (`pciePeerAccessCaps`). |
| `src/nvidia/src/kernel/platform/p2p/p2p_caps.c` | Returns `NV0000_P2P_CAPS_STATUS_OK` for both BAR1 P2P read and write in `_p2pCapsGetHostSystemStatusOverPcieBar1`. | Critical on **Intel i7-7820X (Skylake-X)**; stock code only allows `RYZEN`, `XEON_SPR`, or GPUs behind a shared PCIe switch (`CNS` otherwise). |
| `kernel-open/nvidia/nv-reg.h` | Changes `__NV_ENABLE_RESIZABLE_BAR` default from `0` to `1`. | Ensures static full-VRAM BAR1 mapping auto-enables at probe. |
| `kernel_bif_gb202.c`, `kernel_bif_gh100.c`, `kvm.c` | Lifts Hopper/Blackwell GeForce and KVM/VFIO P2P gates (part of upstream QuixiAI patch set). | Retained for parity with upstream patch set; no-op on bare-metal GA106. |

### 2.3 Hardware Prerequisites: Full-VRAM BAR1 and IOMMU

Static BAR1 P2P maps a peer GPU's framebuffer directly into its PCIe BAR1 aperture. If BAR1 remains at the legacy 256 MiB window, NCCL hangs on its first collective when establishing persistent peer mappings. Furthermore, translated IOMMU page tables severely degrade peer DMA throughput. On our test system, UEFI **Above 4G Decoding** and **Resizable BAR** expose full **16,384 MiB BAR1** apertures on both 12 GiB RTX 3060s (`Region 1: [size=16G]`), and the IOMMU is disabled (`no iommu_groups`), eliminating DMA address translation overhead.

---

## 3. Experimental Setup & Methodology

### 3.1 Testbed Specification

```mermaid
flowchart TD
    CPU["Intel Core i7-7820X (Skylake-X, 8C/16T, 28 PCIe 3.0 Lanes)<br/>93 GiB Quad-Channel DDR4 · IOMMU Disabled"]
    RC1["CPU Root Complex 0000:16:00.0<br/>PCIe 3.0 x8 (~7.88 GB/s raw / ~6.9 GB/s payload)"]
    RC2["CPU Root Complex 0000:64:00.0<br/>PCIe 3.0 x16 (~15.75 GB/s raw / ~13.8 GB/s payload)"]
    GPU0["GPU 0: RTX 3060 12 GB (GA106, 0000:17:00.0)<br/>16 GiB BAR1 · Headless Compute"]
    GPU1["GPU 1: RTX 3060 12 GB (GA106, 0000:65:00.0)<br/>16 GiB BAR1 · Active Hyprland Display"]

    CPU --- RC1
    CPU --- RC2
    RC1 --- GPU0
    RC2 --- GPU1
    GPU0 <-. "NODE Topology (Cross-Root-Complex BAR1 P2P)" .-> GPU1
```

| Component | Specification |
|---|---|
| **Motherboard** | ASUS TUF X299 MARK 1 (Intel X299 chipset, UEFI 2.70, Secure Boot disabled) |
| **CPU & Memory** | Intel Core i7-7820X @ 3.60 GHz (8 cores / 16 threads, single NUMA node), 93 GiB RAM |
| **GPUs** | 2× NVIDIA GeForce RTX 3060 12 GB LHR (`GA106`, PCI ID `0x10DE:0x2504`, VBIOS `94.06.25.40.0C`) |
| **PCIe Links & BAR1** | GPU 0 (`0000:17:00.0`): PCIe Gen3 **x8**, 16 GiB BAR1; GPU 1 (`0000:65:00.0`): PCIe Gen3 **x16**, 16 GiB BAR1 |
| **Topology** | `nvidia-smi topo -m`: `NODE` (traversing CPU IIO mesh between two CPU root complexes) |
| **OS & Kernel** | Omarchy Linux (Arch-based), kernel `7.3.6-10-omarchy`, GCC `16.2.1` |
| **Driver (A vs. B)** | **A (Stock):** `linux-omarchy-nvidia-open` `620.73.04` (`EnableResizableBar: 0`)<br>**B (Patched):** `NVIDIA/open-gpu-kernel-modules` `620.73.04` + BAR1-P2P patch (`EnableResizableBar: 1`) |
| **Userspace Stack** | Unmodified `nvidia-utils 620.73.04`, Python `3.12.16`, PyTorch `2.14.0+cu130`, CUDA `13.0`, NCCL `2.30.7`, vLLM `0.34.0`, Transformers `5.22.2` |
| **LLM Workload** | `Qwen/Qwen2.5-14B-Instruct-AWQ` (48 layers, 4-bit AWQ weights, FP16 activations, `TP=2`, `gpu_memory_utilization=0.80`, `max_model_len=4096`) |

### 3.2 Benchmark Protocol

All three benchmark suites were executed identically before (stock driver) and after (patched driver + clean reboot into the rebuilt Omarchy UKI) with `NCCL_P2P_LEVEL=SYS` exported in both runs so NCCL does not artificially restrict P2P across the `NODE` root-complex boundary:

1. **Direct Peer Copy (`bench_p2p.py`):** Measures unidirectional `dst.copy_(src, non_blocking=True)` with CUDA event timing across `4 KiB`–`512 MiB` (20–200 timed iterations after 10 warmups), plus simultaneous bidirectional transfers on independent streams (`16 MiB`, `128 MiB`, `256 MiB` each way, 30 iterations).
2. **NCCL `AllReduce` (`bench_nccl.py`):** Measures FP16 `torch.distributed.all_reduce` across `world_size=2` from `8 KiB` (1-token decode hidden state) to `256 MiB` (large prefill/training payload), reporting latency (µs) and bus bandwidth ($\text{BusBW} = \text{AlgBW} \cdot \frac{2(N-1)}{N} = \text{AlgBW}$ for $N=2$).
3. **End-to-End vLLM `TP=2` Serving (`bench_vllm.py`):** Runs deterministic greedy decoding (`temperature=0.0`, `ignore_eos=True`, CUDA graphs enabled, after an initial warmup generation) across three regimes:
   - `c1_p512_g256` (repeated twice for variance check): single-user decode latency (512 prompt tokens → 256 output tokens; 96 `AllReduce` calls/token).
   - `c8_p512_g256`: batched decode throughput (8 × 512 prompt tokens → 2,048 output tokens).
   - `c4_p2048_g64`: prefill-heavy throughput (4 × 2,048 = 8,192 prompt tokens → 256 output tokens).

---

## 4. Results

### 4.1 Verification of Kernel, CUDA, NCCL, and vLLM Activation

After rebuilding the Omarchy UKI (`omarchy-boot-rebuild`) and rebooting, all four software layers confirmed live BAR1 P2P operation while Hyprland continued rendering normally on GPU 1:

| Verification Check | Stock `620.73.04` | Patched `620.73.04` |
|---|---|---|
| `/proc/driver/nvidia/params` (`EnableResizableBar`) | `0` | **`1`** |
| `nvidia-smi topo -p2p r` / `w` | `GNS` / `GNS` | **`OK` / `OK`** |
| `torch.cuda.can_device_access_peer(0, 1)` & `(1, 0)` | `False` / `False` | **`True` / `True`** |
| `NCCL_DEBUG=INFO` channel transport (`NCCL_P2P_LEVEL=SYS`) | SHM host staging | **`via P2P/CUMEM`** (both directions) |
| vLLM `cuda_communicator.py` active all-reduce backends | `['PYNCCL']` (custom disabled) | **`['CUSTOM', 'PYNCCL']`** |

### 4.2 Direct GPU-to-GPU Transfer Bandwidth and Latency

![Direct GPU-to-GPU Copy Bandwidth](figures/fig1_p2p_bandwidth.png)
*Figure 1: (a) Unidirectional GPU↔GPU copy bandwidth across payload sizes from 4 KiB to 512 MiB. (b) Peak 128 MiB unidirectional and simultaneous bidirectional aggregate throughput.*

| Transfer Size | Stock `0→1` | P2P `0→1` | Speedup | Stock `1→0` | P2P `1→0` | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 0.29 GB/s (13.9 µs) | **0.35 GB/s** (11.7 µs) | 1.19× | 0.27 GB/s (15.2 µs) | **0.39 GB/s** (10.6 µs) | 1.44× |
| 64 KiB | 1.95 GB/s (33.6 µs) | **2.62 GB/s** (25.1 µs) | 1.34× | 1.95 GB/s (33.7 µs) | **2.54 GB/s** (25.8 µs) | 1.30× |
| 1 MiB | 3.95 GB/s (265.7 µs) | **6.04 GB/s** (173.7 µs) | 1.53× | 3.88 GB/s (270.2 µs) | **4.87 GB/s** (215.2 µs) | 1.26× |
| 16 MiB | 4.04 GB/s (4.15 ms) | **6.57 GB/s** (2.55 ms) | **1.62×** | 3.97 GB/s (4.22 ms) | **5.18 GB/s** (3.24 ms) | 1.30× |
| 128 MiB | 4.06 GB/s (33.07 ms) | **6.59 GB/s** (20.37 ms) | **1.62×** | 3.95 GB/s (33.94 ms) | **5.20 GB/s** (25.81 ms) | 1.31× |
| 512 MiB | 4.06 GB/s (132.28 ms) | **6.59 GB/s** (81.45 ms) | **1.62×** | 3.95 GB/s (135.76 ms) | **5.20 GB/s** (103.31 ms) | 1.31× |

**Simultaneous Bidirectional Aggregate (`0↔1`):**

| Size (Each Way) | Stock Aggregate | P2P Aggregate | Speedup |
|---:|---:|---:|---:|
| 16 MiB | 4.01 GB/s (8.36 ms) | **5.78 GB/s** (5.80 ms) | **1.44×** |
| 128 MiB | 4.02 GB/s (66.77 ms) | **5.80 GB/s** (46.26 ms) | **1.44×** |
| 256 MiB | 4.02 GB/s (133.51 ms) | **5.79 GB/s** (92.67 ms) | **1.44×** |

### 4.3 NCCL 2.30.7 FP16 `AllReduce` Sweep

![NCCL AllReduce BusBW and Latency](figures/fig2_nccl_allreduce.png)
*Figure 2: (a) NCCL FP16 AllReduce BusBW across payload sizes from 8 KiB to 256 MiB. (b) Latency comparison across decode-to-prefill payload sizes (log scale).*

| Payload (FP16) | Stock Lat (µs) | P2P Lat (µs) | Lat Speedup | Stock BusBW | P2P BusBW | BW Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 8 KiB | 34.7 | 35.1 | 0.99× | 0.24 GB/s | 0.23 GB/s | 0.99× |
| 16 KiB | 38.6 | 41.3 | 0.93× | 0.42 GB/s | 0.40 GB/s | 0.93× |
| 64 KiB | 51.3 | **34.6** | **1.48×** | 1.28 GB/s | **1.90 GB/s** | **1.48×** |
| 256 KiB | 102.1 | **76.1** | **1.34×** | 2.57 GB/s | **3.45 GB/s** | **1.34×** |
| 1 MiB | 310.9 | **224.7** | **1.38×** | 3.37 GB/s | **4.67 GB/s** | **1.38×** |
| 4 MiB | 1,095.4 | **876.2** | **1.25×** | 3.83 GB/s | **4.79 GB/s** | **1.25×** |
| 16 MiB | 4,224.3 | **3,418.3** | **1.24×** | 3.97 GB/s | **4.91 GB/s** | **1.24×** |
| 64 MiB | 16,735.3 | **13,576.5** | **1.23×** | 4.01 GB/s | **4.94 GB/s** | **1.23×** |
| 256 MiB | 65,375.0 | **53,587.0** | **1.22×** | 4.11 GB/s | **5.01 GB/s** | **1.22×** |

### 4.4 End-to-End vLLM Tensor Parallelism (`TP=2`) Serving

![vLLM TP=2 Serving Throughput](figures/fig3_vllm_tp2.png)
*Figure 3: End-to-end vLLM v0.34.0 TP=2 serving throughput for `Qwen/Qwen2.5-14B-Instruct-AWQ` across single-stream decode, batch-8 decode, and prefill-heavy workloads.*

| Benchmark Case | Stock Wall | P2P Wall | Stock Out (tok/s) | P2P Out (tok/s) | Stock Total (tok/s) | P2P Total (tok/s) | Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c1_p512_g256` (run 1) | 4.29 s | **4.09 s** | 59.65 | **62.52** | 178.95 | **187.56** | **+4.8%** |
| `c1_p512_g256` (run 2) | 4.28 s | **4.10 s** | 59.76 | **62.49** | 179.28 | **187.47** | **+4.6%** |
| `c8_p512_g256` (batch 8) | 6.36 s | **5.70 s** | 321.85 | **359.44** | 965.54 | **1,078.31** | **+11.7%** |
| `c4_p2048_g64` (prefill) | 2.69 s | **2.51 s** | 95.05 | **102.19** | 3,136.79 | **3,372.22** | **+7.5%** |

Repeatability on `c1_p512_g256` was within **0.18%** across back-to-back runs (59.65 vs. 59.76 tok/s stock; 62.52 vs. 62.49 tok/s P2P), confirming that the observed speedups are well above measurement noise.

---

## 5. Discussion & Hardware Roofline Analysis

### 5.1 Why `0→1` Hits 6.59 GB/s While `1→0` Hits 5.20 GB/s and Bidirectional Caps at 5.80 GB/s

Three hardware factors cleanly explain the measured microbenchmark ceilings:
1. **PCIe 3.0 x8 Physical Ceiling:** The Core i7-7820X provides 28 PCIe 3.0 lanes, bifurcating the two primary GPU slots to **x8** (`0000:17:00.0`) and **x16** (`0000:65:00.0`). PCIe 3.0 x8 has a raw line rate of $8 \times 8\text{ GT/s} \times \frac{128}{130} \approx 7.88\text{ GB/s}$ and a practical TLP payload ceiling of **~6.8–7.0 GB/s**. Our `0→1` BAR1 P2P measurement (**6.59 GB/s**) achieves **~95% of physical link efficiency**.
2. **Asymmetric Write Direction & Active Display:** Pushing posted PCIe memory writes (`0→1`) from the x8 endpoint into GPU 1's x16 receiver BAR1 faces zero downstream credit pressure at the x16 sink (`6.59 GB/s`). In the reverse direction (`1→0`), writes from the x16 card funnel down into the x8 endpoint (plus GPU 1 simultaneously services Wayland framebuffer scans), yielding `5.20 GB/s`.
3. **Skylake-X Cross-Root-Complex IIO Arbitration:** Because GPU 0 and GPU 1 sit on separate CPU root complexes (`0000:16` and `0000:64`, reported as `NODE`), simultaneous bidirectional P2P traffic traverses Intel's Skylake-X IIO mesh ring/credit arbitration, capping aggregate bidirectional throughput at **5.80 GB/s** and NCCL `AllReduce` BusBW at **5.01 GB/s** (still **1.44×** and **1.22×–1.48×** faster than stock host-RAM staging).

### 5.2 Why Batch-8 Decode (`+11.7%`) Gains More Than Single-Stream Decode (`+4.7%`)

In `Qwen2.5-14B-Instruct-AWQ` ($d_{\text{model}} = 5120$, 48 layers, FP16 activations):
- At **batch = 1**, each `AllReduce` transfers $1 \times 5120 \times 2\text{ B} = 10\text{ KiB}$. Notice in Figure 2b that plain NCCL at 8–16 KiB shows essentially flat latency (~35–41 µs) due to NCCL kernel launch overhead. Yet vLLM `c=1` still gained **+4.7%** (saving ~200 ms across 256 tokens, i.e., **~8.1 µs saved per `AllReduce`** across $256 \times 96 = 24{,}576$ collectives) specifically because unlocking P2P enabled **vLLM's `CUSTOM` AllReduce** kernel, which performs direct peer BAR1 loads/stores without NCCL's host-coordinated synchronization overhead!
- At **batch = 8**, each `AllReduce` transfers $8 \times 5120 \times 2\text{ B} = 80\text{ KiB}$—landing squarely in the **64–256 KiB sweet spot** where P2P cuts collective latency by **1.34×–1.48×** (Figure 2b) while compute time per step grows only slightly (still memory-bandwidth bound on 4-bit weight reads). Communication therefore represents a larger share of step time, translating directly into an **+11.7% throughput jump** (321.9 → 359.4 tok/s).
- At **prefill (`c=4, 2048 tokens`)**, compute GEMMs dominate total step time, but multi-megabyte activation `AllReduce` payloads benefit from the **1.24×–1.38×** bandwidth increase, delivering **+7.5%** higher total throughput (3,136.8 → 3,372.2 tok/s).

### 5.3 Scaling Implications for Larger Consumer Clusters

On our 2-GPU PCIe 3.0 x8 system, host quad-channel DDR4 bandwidth (~40–50 GB/s) easily absorbs a single 2-GPU host-staged copy at ~4.0 GB/s, limiting the stock-vs-P2P gap to 1.22×–1.62× at the fabric level and +4.7%–+11.7% end-to-end. By contrast, on 4–8 GPU PCIe 4.0 x16 systems (such as QuixiAI's 8× RTX 3090 benchmark), concurrent host-RAM staging collapses to ~2–3 GB/s per GPU while direct BAR1 P2P scales to 23–26 GB/s per link (~9× collective BusBW jump and +36%–+58% LLM serving speedups). Our results establish the **lower-bound consumer baseline**: even on a modest two-card PCIe 3.0 x8 workstation, BAR1 P2P is already measurably faster across every workload with zero hardware cost.

---

## 6. Threats to Validity & Practical Limitations

- **Display Activity on GPU 1:** GPU 1 drove an active Hyprland Wayland desktop (~0.8 GiB VRAM, ~25% idle compositor activity during window updates) in both BEFORE and AFTER runs. While identical across A and B, a fully headless dual-3060 setup could exhibit slightly higher `1→0` bandwidth and lower tail jitter.
- **PCIe Link Asymmetry:** Slot 0 is electrically limited to PCIe 3.0 x8 by the i7-7820X's 28-lane budget. A 44-lane Skylake-X CPU (e.g., i9-7900X) or modern PCIe 4.0 x8/x8 platform (which doubles per-lane rate to ~13–14 GB/s) would yield substantially larger P2P gains on the same two RTX 3060s.
- **Kernel Upgrade Maintenance:** Because patched `.ko.zst` modules replace those owned by `linux-omarchy-nvidia-open`, a subsequent kernel/driver package upgrade will cleanly restore stock modules unless rebuilt via DKMS.
- **Security Trade-off of Disabled/Passthrough IOMMU:** BAR1 P2P requires either disabled IOMMU or `iommu=pt`, relaxing DMA isolation against untrusted PCIe devices.

---

## 7. Conclusion

We demonstrated that unlocking NVIDIA's dormant native **BAR1 PCIe P2P** transport on consumer **dual-RTX 3060 12 GB (GA106)** hardware requires only a minimal 10-file patch on upstream `open-gpu-kernel-modules 620.73.04`, preserves full Wayland desktop stability on a display-attached card, and unlocks both NCCL `P2P/CUMEM` and vLLM's `CUSTOM` P2P `AllReduce` without modifying a single userspace binary. Even under the tightest consumer interconnect constraint—two GPUs bridged across separate Skylake-X root complexes over an asymmetric PCIe 3.0 x8/x16 link—BAR1 P2P delivered **1.62×** peak peer bandwidth, **1.48×** faster 64 KiB `AllReduce` latency, and **+4.7% to +11.7%** higher end-to-end `TP=2` LLM serving throughput on `Qwen/Qwen2.5-14B-Instruct-AWQ`.

---

## Appendix: Reproducibility Artifacts

All scripts, patches, raw JSON measurements, and build/revert helpers are archived in `this repository`:
- Kernel patch: `quixiai-p2p.patch` (applied cleanly to `NVIDIA/open-gpu-kernel-modules` tag `620.73.04`, plus `EnableResizableBar=1` in `kernel-open/nvidia/nv-reg.h`)
- Benchmark suite: `bench_p2p.py`, `bench_nccl.py`, `bench_vllm.py`, `compare.py`
- Raw results: `results/before/{p2p,nccl,vllm}.json` and `results/after/{p2p,nccl,vllm}.json`
- Deployment & rollback: `install_patched_modules.sh` and `revert_stock_modules.sh`

### References

1. NVIDIA Corporation, *NVIDIA Linux Open GPU Kernel Module Source (Release 620.73.04)*, GitHub, 2026. `https://github.com/NVIDIA/open-gpu-kernel-modules`
2. QuixiAI / Eric Hartford, *open-gpu-kernel-modules — P2P for GeForce (BAR1 P2P Fork)*, GitHub, 2026. `https://github.com/QuixiAI/open-gpu-kernel-modules`
3. QuixiAI, *nvdriver: Clean-Room `#![no_std]` Rust Linux Kernel Driver for NVIDIA GPUs*, GitHub, 2026. `https://github.com/QuixiAI/nvdriver`
4. George Hotz / tinygrad, *open-gpu-kernel-modules (Consumer PCIe P2P Unlock)*, GitHub. `https://github.com/tinygrad/open-gpu-kernel-modules`
5. vLLM Team, *vLLM v0.34.0: High-Throughput and Memory-Efficient Inference and Serving Engine for LLMs*, 2026.
6. Swarogan, *Post on Open-Source NVIDIA Drivers and Consumer RTX P2P Tensor Parallelism*, X/Twitter, Nov. 30, 2026. `https://x.com/swarogan/status/2127485909033472503`
