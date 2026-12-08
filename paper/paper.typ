#set document(
  title: "Unlocking PCIe BAR1 Peer-to-Peer Communication on Consumer Dual-RTX 3060 Hardware",
  date: datetime(year: 2026, month: 12, day: 2),
)

#set page(
  paper: "us-letter",
  margin: (top: 0.72in, bottom: 0.72in, left: 0.68in, right: 0.68in),
  numbering: "1",
  number-align: center,
)

#set text(
  font: ("DejaVu Serif", "Liberation Serif", "New Computer Modern"),
  size: 9.2pt,
  fill: rgb("#111827"),
)

#set par(
  justify: true,
  leading: 0.56em,
  spacing: 0.7em,
)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.8em, weak: true)
  text(font: "DejaVu Sans", size: 10.5pt, weight: "bold", fill: rgb("#0f766e"), it)
  v(0.35em, weak: true)
}
#show heading.where(level: 2): it => {
  v(0.6em, weak: true)
  text(font: "DejaVu Sans", size: 9.4pt, weight: "bold", fill: rgb("#1f2937"), it)
  v(0.25em, weak: true)
}

#show raw.where(block: false): it => box(
  fill: rgb("#f1f5f9"),
  inset: (x: 2.5pt, y: 0pt),
  outset: (y: 1.8pt),
  radius: 2pt,
  text(font: "DejaVu Sans Mono", size: 8.1pt, it),
)

#show table: set text(size: 8.0pt, font: "DejaVu Sans")

// Title Banner (full width)
#align(center)[
  #text(font: "DejaVu Sans", size: 15.5pt, weight: "bold", fill: rgb("#0f172a"))[
    Unlocking PCIe BAR1 Peer-to-Peer Communication on Consumer Dual-RTX 3060 Hardware: Kernel Analysis and Empirical Tensor-Parallel LLM Serving Evaluation
  ]
  #v(0.55em)
  #text(font: "DejaVu Sans", size: 9.2pt, fill: rgb("#475569"))[
    Empirical Systems Study #h(0.6em) $dot.c$ #h(0.6em) December 2, 2026 \
    Dual NVIDIA GeForce RTX 3060 12 GB (GA106) $dot.c$ Intel Core i7-7820X (X299) $dot.c$ Linux 7.3.6 $dot.c$ NVIDIA Open Kernel Modules 620.73.04
  ]
]

#v(0.7em)

// Abstract Box (full width)
#block(
  fill: rgb("#f8fafc"),
  stroke: (left: 2.5pt + rgb("#0f766e"), rest: 0.5pt + rgb("#cbd5e1")),
  inset: 10pt,
  radius: 3pt,
  width: 100%,
)[
  #text(font: "DejaVu Sans", size: 9.2pt, weight: "bold", fill: rgb("#0f766e"))[Abstract.] #h(0.3em)
  Modern NVIDIA Linux drivers ship a complete PCIe Base Address Register 1 (BAR1) peer-to-peer (P2P) transport inside the open GPU kernel modules, yet artificially disable it on consumer GeForce SKUs and non-allowlisted host chipsets. On multi-GPU consumer workstations running tensor-parallel large language model (LLM) inference, this software lock forces inter-GPU transfers through host RAM staging and disables high-performance collective transports such as NCCL `P2P/CUMEM` and vLLM's custom P2P `AllReduce`.

  We port a surgical 10-file kernel patch derived from `QuixiAI/open-gpu-kernel-modules` onto upstream NVIDIA Open GPU Kernel Modules *620.73.04* running on Linux *7.3.6* with unmodified userspace libraries (`CUDA 13.0`, `NCCL 2.30.7`, `PyTorch 2.14.0`, `vLLM 0.34.0`) and a live Wayland desktop compositor active on GPU 1. Evaluated on a consumer *dual-RTX 3060 12 GB (GA106)* workstation (Intel Core i7-7820X, ASUS TUF X299 MARK 1, 16 GiB Resizable BAR on both GPUs, PCIe 3.0 x8 + x16 asymmetric topology), unlocking BAR1 P2P flips `nvidia-smi topo -p2p` from `GNS` to `OK`, activates NCCL `P2P/CUMEM` and vLLM's `CUSTOM` `AllReduce`, increases direct unidirectional GPU-to-GPU bandwidth from *4.06 to 6.59 GB/s (1.62$times$)* (saturating PCIe 3.0 x8), lifts simultaneous bidirectional aggregate throughput from *4.02 to 5.80 GB/s (1.44$times$)*, cuts 64 KiB NCCL `AllReduce` latency by *1.48$times$* (51.3 $arrow$ 34.6 $mu$s), and improves end-to-end `Qwen/Qwen2.5-14B-Instruct-AWQ` (`TP=2`) serving throughput by *+4.7%* (single-stream decode), *+11.7%* (batch-8 decode), and *+7.5%* (prefill-heavy).
]

#v(0.7em)

#columns(2, gutter: 14pt)[

= Introduction

Consumer GPUs such as the NVIDIA GeForce RTX 3060 12 GB (`GA106`) remain among the most cost-effective cards for local AI inference, offering 24 GB of combined VRAM and 720 GB/s of aggregate memory bandwidth in a two-card workstation. Serving models across two cards via *Tensor Parallelism (TP)* requires two blocking `AllReduce` synchronizations per transformer layer—96 collectives per generated token for a 48-layer 14B model.

On datacenter hardware, these collectives execute over NVLink or direct PCIe P2P DMA. On consumer GeForce cards, NVIDIA's stock Linux driver rejects P2P initialization with `GNS` (_GPU Not Supported_), forcing: (1) CUDA peer copies to bounce through pinned host RAM staging; (2) NCCL to fall back to shared-memory (`SHM`) host transport; and (3) inference engines such as vLLM to disable custom low-latency P2P `AllReduce` kernels.

Recent open-source work (`tinygrad`, `QuixiAI/open-gpu-kernel-modules`, `EKI-INDRADI`, and the clean-room Rust driver `QuixiAI/nvdriver`) demonstrated that NVIDIA's 610/620-series open kernel modules already ship a complete, chip-independent *static BAR1 PCIe P2P* implementation originally gated to Hopper/Blackwell and datacenter SKUs. While prior public benchmarks focused on headless 8$times$ RTX 3090 or 8$times$ Tesla V100 servers over PCIe 4.0 x16, this study provides a controlled, display-safe A/B evaluation on an entry-level *dual-RTX 3060* desktop over PCIe 3.0.

= Kernel Patch Architecture

== Why Patched Open Modules over `nvdriver`

Two open-source options exist for lifting NVIDIA's P2P restrictions on Linux:
- *Clean-room Rust driver (`QuixiAI/nvdriver`)*: Live physical silicon verification currently targets headless Tesla V100 (`GV100`); its documentation explicitly flags that non-Volta GSP-RM and display-attached GPUs remain unvalidated on physical silicon.
- *Surgical patch on NVIDIA `open-gpu-kernel-modules`*: Preserves NVIDIA's official GSP-RM, `nvidia-modeset`, `nvidia-drm`, and `nvidia-uvm` modules verbatim while removing software P2P gates.

Because GPU 1 drives a live Wayland compositor (`Disp.A: On`), porting the QuixiAI BAR1-P2P patch directly onto upstream `NVIDIA/open-gpu-kernel-modules` tag *620.73.04* preserves full desktop stability and exact 1:1 ABI parity with unmodified `nvidia-utils 620.73.04`.

== Software Gates Removed

NVIDIA's 620-series driver already contains `UVM_GPU_LINK_PCIE_BAR1`, `SYS_NONCOH` external PTE generation, and `PCIE_BAR1` peer mapping support. Our 10-file patch (+75/$-$92 lines) removes four software locks:

+ *Pre-Hopper HAL Routing* (`g_kern_bus_nvoc.c`, `kern_bus_gp100.c`): Routes the default pre-Hopper `KernelBus` BAR1-P2P function pointers (covering Turing, Ampere `GA106`, and Ada) to the chip-independent `_GH100` BAR1-P2P implementations and dispatches `_PCIE_BAR1` create/remove calls.
+ *GeForce SKU Gate Removal* (`kern_bus_gh100.c`, `kernel_bif.c`): Removes the `PDB_PROP_KBUS_SUPPORT_BAR1_P2P_BY_DEFAULT` SKU check and defaults `p2pOverride = 0x11` (read/write enabled; PCIe atomics disabled) with `pcieP2PType = BAR1`.
+ *Host Chipset/CPU Allowlist Bypass* (`chipset_pcie.c`, `p2p_caps.c`): Unlocks BAR1 P2P read/write on all host CPUs rather than allowlisting only `RYZEN`, `XEON_SPR`, or shared PCIe switches—critical for Intel Skylake-X X299.
+ *Resizable BAR Default* (`kernel-open/nvidia/nv-reg.h`): Defaults `EnableResizableBar = 1` so static full-VRAM BAR1 mapping auto-enables at probe.

*Hardware Prerequisites.* Static BAR1 P2P maps peer VRAM through the peer's BAR1 aperture; without full-VRAM Resizable BAR (16 GiB on 12 GiB RTX 3060s), NCCL hangs on its first persistent peer mapping. Additionally, the IOMMU must be disabled or in passthrough mode (`iommu=pt`) to avoid DMA translation bottlenecks.

= Experimental Setup

Table 1 details the testbed. Both RTX 3060s expose 16,384 MiB BAR1 via UEFI, and IOMMU is disabled. Because the host OS early-loads `nvidia*` inside its Unified Kernel Image (UKI), the compiled `.ko.zst` modules were installed into `/usr/lib/modules/7.3.6-10-omarchy/extramodules/`, followed by `depmod -a` and an initramfs/UKI rebuild before a clean reboot.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    inset: 4.5pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { none },
    [*Component*], [*Specification*],
    [Motherboard], [ASUS TUF X299 MARK 1 (UEFI 2.70, Secure Boot off)],
    [CPU / RAM], [Intel Core i7-7820X (8C/16T, 28 PCIe 3.0 lanes), 93 GiB],
    [GPUs], [2$times$ RTX 3060 12 GB LHR (`GA106`, `0x250410DE`, VBIOS `94.06.25.40.0C`)],
    [PCIe / BAR1], [GPU0: Gen3 x8 (16 GiB BAR1); GPU1: Gen3 x16 (16 GiB BAR1, Wayland display)],
    [Topology], [`NODE` (two CPU root complexes: `0000:16` $arrow.l.r$ `0000:64`, IOMMU off)],
    [OS / Kernel], [Arch-based Linux (`7.3.6-10-omarchy`), GCC `16.2.1`],
    [Driver (A vs B)], [Stock vs. BAR1-P2P patched `open-gpu-kernel-modules 620.73.04`],
    [Userspace], [Unmodified `nvidia-utils 620.73.04`, PyTorch `2.14.0+cu130`, CUDA `13.0`, NCCL `2.30.7`, vLLM `0.34.0`],
    [LLM Workload], [`Qwen/Qwen2.5-14B-Instruct-AWQ` (48 layers, `TP=2`, FP16 acts, `max_model_len=4096`)],
  ),
  caption: [Hardware and software testbed configuration.],
)

All three benchmark suites ran identically before and after reboot with `NCCL_P2P_LEVEL=SYS` exported so NCCL uses P2P across the `NODE` root-complex boundary:
1. *Direct Peer Copy* (`bench_p2p.py`): Unidirectional CUDA event-timed copies (`4 KiB`–`512 MiB`) and simultaneous dual-stream bidirectional copies (`16`–`256 MiB` each way).
2. *NCCL `AllReduce`* (`bench_nccl.py`): FP16 `torch.distributed.all_reduce` across `8 KiB`–`256 MiB`, reporting latency ($mu$s) and BusBW ($= "AlgBW"$ for $N=2$).
3. *vLLM `TP=2` Serving* (`bench_vllm.py`): Deterministic greedy decoding (`temperature=0`, `ignore_eos=True`, CUDA graphs enabled) across single-stream decode (`c1_p512_g256`, repeated twice), batched decode (`c8_p512_g256`), and prefill-heavy (`c4_p2048_g64`).

= Results

== Stack-Wide Activation Verification

After rebooting onto the patched modules, every layer of the software stack verified live BAR1 P2P while the desktop compositor continued running cleanly on GPU 1 (Table 2).

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, center, center),
    inset: 4.5pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { none },
    [*Verification Check*], [*Stock*], [*Patched*],
    [`EnableResizableBar` param], [`0`], [*`1`*],
    [`nvidia-smi topo -p2p r / w`], [`GNS`], [*`OK`*],
    [`can_device_access_peer`], [`False`], [*`True`*],
    [NCCL channel transport], [`SHM`], [*`P2P/CUMEM`*],
    [vLLM `AllReduce` backend], [`PYNCCL`], [*`CUSTOM, PYNCCL`*],
  ),
  caption: [Verification across kernel, CUDA, NCCL, and vLLM.],
)

== Direct Peer Copy Bandwidth

Direct unidirectional `0 -> 1` copy throughput jumped from 4.06 to *6.59 GB/s (1.62$times$)* at 128–512 MiB, reaching $approx 95\%$ of the PCIe 3.0 x8 TLP payload ceiling ($~6.9$ GB/s). Reverse `1 -> 0` transfers rose from 3.95 to *5.20 GB/s (1.31$times$)*, and simultaneous bidirectional transfers rose from 4.02 to *5.80 GB/s (1.44$times$)* aggregate (Figure 1).

#place(
  top,
  scope: "parent",
  float: true,
  figure(
    image("figures/fig1_p2p_bandwidth.png", width: 100%),
    caption: [Direct GPU-to-GPU peer copy performance (stock host-staged vs. patched BAR1 P2P). (a) Unidirectional throughput from 4 KiB to 512 MiB. (b) Peak 128 MiB unidirectional and simultaneous bidirectional aggregate throughput.],
  ),
)

== NCCL FP16 `AllReduce` Sweep

Figure 2 and Table 3 summarize NCCL 2.30.7 FP16 `AllReduce` results. At 8–16 KiB, plain NCCL remains kernel-launch bound ($~35$–41 $mu$s). From 64 KiB through 256 MiB, `P2P/CUMEM` delivers *1.22$times$–1.48$times$* higher bandwidth and lower latency, peaking at *1.48$times$* faster at 64 KiB (51.3 $arrow$ 34.6 $mu$s) and *5.01 GB/s* BusBW at 256 MiB.

#place(
  top,
  scope: "parent",
  float: true,
  figure(
    image("figures/fig2_nccl_allreduce.png", width: 100%),
    caption: [NCCL 2.30.7 FP16 `AllReduce` (`NCCL_P2P_LEVEL=SYS`). (a) Bus bandwidth across 8 KiB–256 MiB. (b) Latency across decode-to-prefill payload sizes (log scale).],
  ),
)

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right),
    inset: 4pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { none },
    [*Size*], [*Stock ($mu$s)*], [*P2P ($mu$s)*], [*Stock GB/s*], [*P2P GB/s*], [*Gain*],
    [8 KiB], [34.7], [35.1], [0.24], [0.23], [0.99$times$],
    [16 KiB], [38.6], [41.3], [0.42], [0.40], [0.93$times$],
    [64 KiB], [51.3], [*34.6*], [1.28], [*1.90*], [*1.48$times$*],
    [256 KiB], [102.1], [*76.1*], [2.57], [*3.45*], [*1.34$times$*],
    [1 MiB], [310.9], [*224.7*], [3.37], [*4.67*], [*1.38$times$*],
    [4 MiB], [1095.4], [*876.2*], [3.83], [*4.79*], [*1.25$times$*],
    [16 MiB], [4224.3], [*3418.3*], [3.97], [*4.91*], [*1.24$times$*],
    [64 MiB], [16735.3], [*13576.5*], [4.01], [*4.94*], [*1.23$times$*],
    [256 MiB], [65375.0], [*53587.0*], [4.11], [*5.01*], [*1.22$times$*],
  ),
  caption: [NCCL 2.30.7 FP16 `AllReduce` sweep (`NCCL_P2P_LEVEL=SYS`).],
)

== End-to-End vLLM `TP=2` Serving

Figure 3 and Table 4 show deterministic vLLM `TP=2` serving throughput on `Qwen/Qwen2.5-14B-Instruct-AWQ`. Back-to-back repeatability on `c1_p512_g256` was within *0.18%* (59.65 vs. 59.76 tok/s stock; 62.52 vs. 62.49 tok/s P2P). Unlocking BAR1 P2P improved throughput across all three regimes: *+4.7%* on single-stream decode, *+11.7%* on batch-8 decode, and *+7.5%* on prefill-heavy prompts.

#place(
  bottom,
  scope: "parent",
  float: true,
  figure(
    image("figures/fig3_vllm_tp2.png", width: 100%),
    caption: [End-to-end vLLM v0.34.0 `TP=2` serving throughput on `Qwen/Qwen2.5-14B-Instruct-AWQ` comparing stock (`PYNCCL` SHM) vs. patched BAR1 P2P (`CUSTOM` + `P2P/CUMEM`).],
  ),
)

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, left, right),
    inset: 4.5pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { none },
    [*Case*], [*Stock*], [*P2P*], [*Metric*], [*Gain*],
    [`c1_p512_g256` (r1)], [59.65], [*62.52*], [out tok/s], [*+4.8%*],
    [`c1_p512_g256` (r2)], [59.76], [*62.49*], [out tok/s], [*+4.6%*],
    [`c8_p512_g256`], [321.85], [*359.44*], [out tok/s], [*+11.7%*],
    [`c4_p2048_g64`], [3136.8], [*3372.2*], [tot tok/s], [*+7.5%*],
  ),
  caption: [vLLM v0.34.0 `TP=2` throughput on `Qwen/Qwen2.5-14B-Instruct-AWQ`.],
)

= Discussion & Hardware Roofline Analysis

== Explaining the PCIe 3.0 x8 and Skylake-X Ceilings

Three platform properties explain the measured ceilings:
1. *PCIe 3.0 x8 Limit*: The Core i7-7820X exposes 28 PCIe 3.0 lanes, wiring GPU 0 at x8 ($7.88$ GB/s raw; $~6.9$ GB/s practical TLP ceiling) and GPU 1 at x16. Our `0 -> 1` transfer (*6.59 GB/s*) achieves $approx 95\%$ physical link efficiency.
2. *Directional Asymmetry*: Posted writes from the x8 card into GPU 1's x16 receiver BAR1 (`0 -> 1`, 6.59 GB/s) avoid downstream receiver credit pressure; reverse `1 -> 0` writes funnel into the x8 endpoint while GPU 1 also drives Wayland display scanout (5.20 GB/s).
3. *Skylake-X IIO Cross-Root-Complex Arbitration*: Because GPU 0 (`0000:16`) and GPU 1 (`0000:64`) sit on separate CPU root complexes (`NODE`), simultaneous bidirectional P2P traverses Skylake-X IIO mesh arbitration, capping bidirectional aggregate throughput at 5.80 GB/s and NCCL BusBW at 5.01 GB/s.

== Why Batch-8 Decode Gains +11.7% vs. +4.7% at Batch 1

For `Qwen2.5-14B-Instruct-AWQ` ($d_"model" = 5120$, 48 layers, FP16 activations):
- At *batch = 1*, each `AllReduce` transfers 10 KiB. Plain NCCL shows flat latency at 8–16 KiB, yet vLLM still improves *+4.7%* (saving $~8.1 mu$s per collective across 24,576 collectives) because unlocking P2P activates *vLLM's `CUSTOM` AllReduce* kernel, which executes direct BAR1 peer memory operations without NCCL launch overhead.
- At *batch = 8*, each `AllReduce` transfers 80 KiB—landing directly in the *64–256 KiB sweet spot* where P2P cuts collective latency by *1.34$times$–1.48$times$* while weight-read compute grows minimally, producing the largest serving speedup (*+11.7%*).
- At *prefill (`c=4, 2048`)*, compute GEMMs dominate runtime, while multi-megabyte `AllReduce` calls benefit from the *1.24$times$–1.38$times$* bandwidth boost (*+7.5%*).

== Scaling & Practical Limitations

On a 2-GPU PCIe 3.0 x8 box, quad-channel DDR4 easily absorbs one host-staged copy at $~4$ GB/s, setting a conservative lower bound on P2P gains. On 4–8 GPU PCIe 4.0 x16 clusters (where host-RAM staging collapses under multi-GPU contention while BAR1 P2P scales to 23–26 GB/s per link), published speedups reach +36% to +58%. Key practical caveats remain: disabled/`iommu=pt` IOMMU relaxes DMA isolation against untrusted PCIe devices, and OS kernel/driver upgrades overwrite custom modules unless maintained via DKMS.

= Conclusion

A surgical 10-file patch on NVIDIA Open GPU Kernel Modules `620.73.04` cleanly unlocks full-VRAM BAR1 PCIe P2P on consumer dual-RTX 3060 hardware while keeping Wayland desktop display intact and userspace unmodified. Even on a constrained asymmetric PCIe 3.0 x8/x16 dual-GPU workstation, lifting NVIDIA's artificial P2P lock saturates the x8 link (6.59 GB/s, 1.62$times$), unlocks NCCL `P2P/CUMEM` and vLLM's `CUSTOM` `AllReduce`, cuts 64 KiB collective latency by 1.48$times$, and delivers *+4.7% to +11.7%* higher end-to-end `TP=2` LLM serving throughput.

= References

#set text(size: 8.1pt)
+ NVIDIA Corp., _open-gpu-kernel-modules (tag 620.73.04)_, GitHub, 2026.
+ QuixiAI / E. Hartford, _open-gpu-kernel-modules: P2P for GeForce_, GitHub, 2026.
+ QuixiAI, _nvdriver: Clean-Room `#![no_std]` Rust Linux Kernel Driver for NVIDIA GPUs_, GitHub, 2026.
+ George Hotz / tinygrad, _open-gpu-kernel-modules (Consumer PCIe P2P)_, GitHub.
+ vLLM Team, _vLLM v0.34.0: High-Throughput LLM Serving Engine_, 2026.
+ Swarogan, _Post on Open-Source NVIDIA Drivers & Consumer RTX P2P_, X, Nov. 30, 2026.

]
