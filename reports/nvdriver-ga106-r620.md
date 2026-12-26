# Bare-Metal `nvdriver` (`nvidia_rs.ko`) Field Report on GeForce RTX 3060 LHR (`GA106`, `10de:2504`)

Companion test of [`nvdriver/nvdriver`](https://github.com/nvdriver/nvdriver) (commit `da35314`, clean-room Rust NVIDIA Linux kernel module) on bare-metal **GPU 0 (`0000:17:00.0`, GA106, PCIe Gen3 x8, 16 GiB Resizable BAR)** isolated at boot via `pci-stub` while GPU 1 (`0000:65:00.0`) ran the active Wayland desktop on NVIDIA `620.73.04`.

## Environment
- **GPU:** NVIDIA GeForce RTX 3060 12 GB LHR (`GA106`, `10de:2504`, subsystem `17aa:2088`, VBIOS `94.06.25.40.0C`)
- **Host:** Linux `7.3.6`, x86_64, Intel Core i7-7820X, X299, IOMMU off, Secure Boot off
- **Userspace:** `nvidia-utils 620.73.04` (CUDA 13.5 UMD), PyTorch `2.14.0+cu130`
- **GSP-RM Firmware:** `580.178.04` `gsp_ga10x.bin` (`driver_version=620.73.04`)

## Offline & Control-Plane Validation (`da35314`)
- `cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
- `cargo test --workspace`: **2,023 passed, 0 failed**
- `tests/offline/test_gsp_firmware_store.py`: **110 passed, 0 failed**
- `tools/check_kernel_module.py`: **19/19 PASS** (`ibt_gate_enforced: true`, `largest_stack: 1000`)
- `tools/check_uvm_symbol_conformance.py`: **79/79 PASS**
- `tools/oracle_gsp_620.py` (against upstream `open-gpu-kernel-modules 620.73.04`): **106/106 fields PASS, 0 diffs**
- `tools/run_live_control.py`: **PASS** (5/5 `compat32` + `live_control_test.py`)

## Bare-Metal Bring-Up & CUDA Smoke Suite
- `fwsec-frts`, `booter-load`, and `GSP-RM` up in **~690 ms** (`result=0`)
- BAR1 1:1 check matched expected magic words (`6a102b1a`, `51de0ba1`)
- `nvidia-smi` (private mount namespace): `NVIDIA GeForce RTX 3060 | 00000000:17:00.0 | 26C | P0 | 0MiB / 12288MiB`
- `hwmon` (`nvdriver`): `28C`, `1777 MHz` GPC, `7500 MHz` mem
- Clean teardown (`fwsec-sb` + `booter-unload` + `rmmod nvidia_rs`), zero kernel warnings/oopses
- `tools/vm/ga10x_cuda_smoke.py`: **8/8 PASS** (`VEC_ADD_D2D_EVENT`, `ATOMIC_SUM`, `PINNED_HOST_ASYNC`, `UVM_MANAGED`, `CUDA_GRAPH`, `CUDA_VMM`, `MULTIPROC_2X` → `GA10X_CUDA_SMOKE_PASS`)

## Head-to-Head Performance (`tools/perf_bench.py --queued-transfers`)
Raw JSONs: [`stock_gpu0_perf.json`](../results/nvdriver_ga106/stock_gpu0_perf.json) vs [`nvdriver_gpu0_perf.json`](../results/nvdriver_ga106/nvdriver_gpu0_perf.json).

| Metric | Stock `620.73.04` | Rust `nvidia_rs.ko` | Ratio |
|---|---:|---:|---:|
| VRAM D2D (GB/s) | 332.79 | 332.78 | **1.00×** |
| STREAM Triad (GB/s) | 336.11 | 335.80 | **1.00×** |
| PCIe H2D sync / queued (GB/s) | 6.17 / 6.17 | 6.16 / 6.16 | **1.00×** |
| PCIe D2H sync / queued (GB/s) | 6.59 / 6.59 | 6.58 / 6.59 | **1.00×** |
| FP16 GEMM (TFLOPS) | 27.03 | 26.96 | **1.00×** |
| FP32 GEMM (TFLOPS) | 9.63 | 9.73 | **1.01×** |
| Eager kernel launch (µs, lower = better) | 5.43 | 5.23 | **1.04×** |
| CUDA Graph 50 ops (µs, lower = better) | 46.47 | 46.37 | **1.00×** |
| Membound LN+GELU (ms, lower = better) | 6.321 | 6.319 | **1.00×** |
| Transformer fwd+bwd (ms, lower = better) | 33.693 | 33.740 | **1.00×** |

## Two R620 Userspace Bugs Identified on `da35314`
Both bugs were triggered by unmodified `libcuda.so.620.73.04` (CUDA 13.5 UMD); minimal verification diff in [`r620_fixes.patch`](../results/nvdriver_ga106/r620_fixes.patch):

1. **`RM_ALLOC` (`0xc56f`) copied 368 B instead of 376 B on second `/dev/nvidiactl` fd** (`src/nvidia/src/rmapi/node.rs:751`): `libcuda.so.620.73.04` runs `NV_ESC_CHECK_VERSION_STR` on fd #1 and then opens a separate `/dev/nvidiactl` fd #2 for RM client/channel allocation without re-running `0xd2`. Because `RM_ALLOC` gated on `userspace_from_r620_for()` (no fallback to `negotiated_major`, unlike `RM_CONTROL`), `gsp_route` received 368 B (`r620_alloc=false`), skipped `channel_alloc_r620_to_580()`, read `hUserdMemory[0]` at `+0x20` (`0`) instead of `+0x24`, and failed `cuCtxCreate_v2` with `NV_ERR_INVALID_ARGUMENT (0x1f)`.
2. **`UVM_FREE` (`0x22`) 24 B vs R615+/R620+ 16 B `UVM_FREE_PARAMS` mismatch** (`src/nvidia/src/uvm/ioctl.rs:164`, `va_space.rs:1557`): R580 `UVM_FREE_PARAMS` is 24 B `{base, length, rmStatus}` (`rmStatus` at `+0x10`), whereas R615+/R620+ dropped `length` to 16 B `{base, rmStatus}` (`rmStatus` at `+0x08`, already recorded in `nvdriver`'s `analysis/driver-profiles/{615.71.09,620.85.02}/uvm.json`). Using the 24 B layout against `620.73.04` userspace read `length=0`, failed every `UVM_FREE` with `INVALID_ADDRESS (0x1e)`, leaked VA ranges (breaking `cuMemSetAccess` and `cuMemAllocHost_v2` with `UVM_ADDRESS_IN_USE 0x68`), and copied 8 B past userspace's struct.
