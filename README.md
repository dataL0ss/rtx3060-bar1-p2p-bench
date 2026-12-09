# Dual RTX 3060 BAR1 PCIe P2P Unlock & Tensor-Parallel LLM Benchmark

Empirical A/B study of unlocking NVIDIA's dormant **PCIe BAR1 Peer-to-Peer (P2P)** transport on consumer **2× GeForce RTX 3060 12 GB (`GA106`)** hardware running Linux `7.3.6` and upstream NVIDIA Open GPU Kernel Modules **`620.73.04`** (with unmodified userspace `CUDA 13.0`, `NCCL 2.30.7`, `PyTorch 2.14.0`, `vLLM 0.34.0`, and an active Wayland desktop on GPU 1).

📄 **Read the full paper:** [`paper/paper.pdf`](paper/paper.pdf) · [`paper/paper.md`](paper/paper.md) · [`paper/paper.tex`](paper/paper.tex) · [`paper/paper.typ`](paper/paper.typ)

---

## Headline Results (Stock `620.73.04` vs. BAR1-P2P Patched `620.73.04`)

- `nvidia-smi topo -p2p r` / `w`: **`GNS` → `OK`**
- `torch.cuda.can_device_access_peer`: **`False` → `True`**
- NCCL (`NCCL_P2P_LEVEL=SYS`): host `SHM` → **`via P2P/CUMEM`**
- vLLM `TP=2` all-reduce backend: `['PYNCCL']` → **`['CUSTOM', 'PYNCCL']`**

| Benchmark | Stock No-P2P (`7820X`, `x8+x16`) | BAR1-P2P (`7820X`, `x8+x16`) | BAR1-P2P (`7900X`, `x16+x16`) | Total Gain vs Stock |
|---|---:|---:|---:|---:|
| Direct copy `GPU0 → GPU1` (128 MiB) | 4.06 GB/s | 6.59 GB/s | **10.23 GB/s** | **2.52×** |
| Direct copy `GPU1 → GPU0` (128 MiB) | 3.95 GB/s | 5.20 GB/s | **10.24 GB/s** | **2.59×** |
| Simultaneous bidirectional `0 ↔ 1` (128 MiB × 2) | 4.02 GB/s | 5.80 GB/s | **10.24 GB/s** | **2.55×** |
| NCCL FP16 `AllReduce` 64 KiB latency | 51.3 µs | 34.6 µs | **33.2 µs** | **1.55× faster** |
| NCCL FP16 `AllReduce` 256 MiB BusBW | 4.11 GB/s | 5.01 GB/s | **9.25 GB/s** | **2.25×** |
| vLLM `TP=2` `Qwen2.5-14B-Instruct-AWQ` — `c=1` (512→256) | 59.7 tok/s | 62.5 tok/s | **63.1 tok/s** | **+5.6%** |
| vLLM `TP=2` `Qwen2.5-14B-Instruct-AWQ` — `c=8` (512→256) | 321.9 tok/s | 359.4 tok/s | **383.1 tok/s** | **+19.0%** |
| vLLM `TP=2` `Qwen2.5-14B-Instruct-AWQ` — `c=4` (2048→64, total) | 3,136.8 tok/s | 3,372.2 tok/s | **3,622.4 tok/s** | **+15.5%** |

![PCIe Lane Scaling: x8+x16 vs x16+x16](paper/figures/fig4_x8_vs_x16_scaling.png)
![Direct GPU-to-GPU Copy Bandwidth](paper/figures/fig1_p2p_bandwidth.png)
![NCCL AllReduce](paper/figures/fig2_nccl_allreduce.png)
![vLLM TP=2 Throughput](paper/figures/fig3_vllm_tp2.png)

---

## Hardware & Software Testbed

- **GPUs:** 2× NVIDIA GeForce RTX 3060 12 GB LHR (`GA106`, PCI ID `0x250410DE`, 16 GiB Resizable BAR enabled on both)
- **Platform:** Intel Core i7-7820X (Skylake-X, 28 PCIe 3.0 lanes), ASUS TUF X299 MARK 1, 93 GiB RAM, IOMMU off
- **Topology:** `NODE` across two CPU root complexes (`0000:16` at PCIe 3.0 **x8** ↔ `0000:64` at PCIe 3.0 **x16** driving Wayland)
- **Driver:** Upstream `NVIDIA/open-gpu-kernel-modules` tag `620.73.04` + [`patch/nvidia-open-620.73.04-bar1-p2p.patch`](patch/nvidia-open-620.73.04-bar1-p2p.patch) (ported from [`QuixiAI/open-gpu-kernel-modules`](https://github.com/QuixiAI/open-gpu-kernel-modules))
- **Stack:** Linux `7.3.6`, unmodified `nvidia-utils 620.73.04`, PyTorch `2.14.0+cu130`, CUDA `13.0`, NCCL `2.30.7`, vLLM `0.34.0`

---

## Repository Layout

```text
.
├── paper/
│   ├── paper.pdf                 # Compiled 4-page two-column paper
│   ├── paper.md                  # Full Markdown paper with Mermaid topology diagram
│   ├── paper.tex                 # Two-column LaTeX source
│   ├── paper.typ                 # Typst source
│   ├── generate_figures.py       # Reproducible matplotlib figure generator
│   └── figures/                  # 300 DPI PNG + vector PDF figures
├── patch/
│   └── nvidia-open-620.73.04-bar1-p2p.patch   # Surgical 10-file BAR1-P2P patch for 620.73.04
├── scripts/
│   ├── bench_p2p.py              # CUDA direct copy (unidir + bidir) benchmark
│   ├── bench_nccl.py             # PyTorch/NCCL FP16 AllReduce sweep
│   ├── bench_vllm.py             # Deterministic vLLM TP=2 serving benchmark
│   ├── compare.py                # BEFORE vs AFTER markdown comparison generator
│   ├── install_patched_modules.sh
│   └── revert_stock_modules.sh
├── results/
│   ├── before/                   # Stock 620.73.04 raw JSONs (i7-7820X, x8+x16)
│   ├── after/                    # Patched BAR1-P2P 620.73.04 raw JSONs (i7-7820X, x8+x16)
│   ├── verify_7.3.6-11/          # Post-kernel-update reproduction raw JSONs (Linux 7.3.6-11)
│   ├── i9-7900x-x16x16/          # 44-lane i9-7900X (x16+x16) BAR1-P2P + GPU 0 PCIe JSONs
│   ├── triple-3060-headless/     # 3× RTX 3060 (x16/x16/x8) headless TP=2 + Qwen3-30B-A3B PP=3/EAGLE-3 JSONs
│   ├── nvdriver_ga106/           # Bare-metal nvdriver vs stock 620.73.04 GPU 0 JSONs + R620 patch
│   └── comparison.md             # Full side-by-side tables
└── reports/
    ├── x16-x16-i9-7900x.md       # Follow-up: 28-lane (x8+x16) vs 44-lane (x16+x16) scaling
    ├── triple-3060-x16-x16-x8.md # Triple RTX 3060 (x16/x16/x8) 3×3 P2P, headless TP=2 & PP=3 study
    └── nvdriver-ga106-r620.md    # Companion bare-metal nvdriver (nvidia_rs.ko) GA106 report
```

### Companion Reports & Reproductions
- **Triple RTX 3060 (`x16 / x16 / x8`, 36 GiB VRAM):** Adding a 3rd RTX 3060 as dedicated Wayland display (`boot_vga=1`) unlocks a full **3×3 `OK` BAR1-P2P matrix**, nudges headless `x16+x16` GPUs `0,1` to new highs (**`9.45 GB/s`** NCCL BusBW, **`384.7 tok/s`** vLLM `c=8` `+19.5%`, **`3,631.0 tok/s`** prefill `+15.8%`), and compares `Qwen3-30B-A3B` headless `TP=2` (`121.5 tok/s` @ 64K / `131.9–147.0 tok/s` EAGLE-3 @ 32K) vs 3-card `PP=3` (`66.6K` unquantized FP16 KV @ 64K) — see [`reports/triple-3060-x16-x16-x8.md`](reports/triple-3060-x16-x16-x8.md).
- **44-Lane CPU Upgrade (`i7-7820X x8+x16` → `i9-7900X x16+x16`):** Upgrading to a 44-lane CPU put both RTX 3060s on full PCIe 3.0 x16 links, raising direct P2P to **`10.25 GB/s` symmetric** (hitting the Skylake-X IIO mesh ceiling), NCCL 256 MiB BusBW to **`9.25 GB/s`** (`2.25×` over stock), vLLM `c=8` to **`383.1 tok/s` (`+19.0%`)**, and prefill to **`3,622.4 tok/s` (`+15.5%`)** — see [`reports/x16-x16-i9-7900x.md`](reports/x16-x16-i9-7900x.md).
- **Linux `7.3.6-11` kernel-upgrade verification:** Re-ran CUDA P2P (`6.59 GB/s` 0→1, `5.80 GB/s` bidir), NCCL 2.30.7 (`34.5 µs` @ 16 KiB, `5.08 GB/s` @ 256 MiB), and vLLM TP=2 (`62.50` c1, `359.63` c8, `3,372.94` total tok/s — within 0.03% of the original run). Raw data in [`results/verify_7.3.6-11/`](results/verify_7.3.6-11/).
- **Bare-metal [`nvdriver/nvdriver`](https://github.com/nvdriver/nvdriver) (`nvidia_rs.ko`) on GA106:** Full 8/8 CUDA smoke pass and **1.00× performance parity** vs stock `620.73.04` on isolated GPU 0 (`0000:17:00.0`), plus two R620 userspace bugs identified and patched — see [`reports/nvdriver-ga106-r620.md`](reports/nvdriver-ga106-r620.md).

---

## Quick Reproduction

### Prerequisites
1. Enable **Above 4G Decoding** and **Resizable BAR** in UEFI (verify full-VRAM BAR1 via `nvidia-smi -q | grep -A3 "BAR1 Memory"`).
2. Disable IOMMU or boot with `iommu=pt`.
3. Install kernel headers matching your running kernel and userspace `nvidia-utils` matching your build tag (`620.73.04`).

### Build & Apply Patch
```bash
git clone --depth 1 --branch 620.73.04 https://github.com/NVIDIA/open-gpu-kernel-modules.git
cd open-gpu-kernel-modules
git apply /path/to/patch/nvidia-open-620.73.04-bar1-p2p.patch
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
- Inspired by [`@swarogan`](https://x.com/swarogan/status/2127485909033472503)'s question on real-world dual-RTX 3060 tensor-parallel P2P gains.
