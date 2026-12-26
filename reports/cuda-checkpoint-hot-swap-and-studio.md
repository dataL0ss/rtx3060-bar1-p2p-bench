# 9.5-Second Multi-GPU Hot-Swapping (`hermes-local-swap`) & Unified Image/Video Studio (`studio-3060`)

> **Date:** Dec 25, 2026  
> **Problem:** Each flagship Tri-GPU F1 Vision model (`Qwen4-35B-A3B Heretic` and `Gemma-4-26B-A4B Heretic`) occupies **~96% of VRAM** on GPUs 0 & 1 (`11.6–11.7 / 12 GiB`) plus `4.9–5.4 GiB` on GPU 2 (`~28.1–28.6 GiB` total across 3 GPUs). Cold-restarting vLLM between models takes **`67–108 seconds`** and destroys all prefix caches. Meanwhile, running local image/video generation (`studio-3060`) requires all **`34.6 GiB`** of usable VRAM free.

---

## 1. Why Standard vLLM Sleep Mode (`CuMemAllocator`) Fails on 12 GB Cards

vLLM's built-in `--enable-sleep-mode` wraps PyTorch allocations inside a custom `CuMemAllocator` (`cuMemCreate` / `cuMemUnmap`) so level-1 sleep can offload weight tensors to CPU RAM. On tight 12 GB consumer cards running `TP=2` + a GPU-2 co-processor, that approach breaks down in three ways:

1. **Non-zero sleeping VRAM:** `CuMemAllocator` leaves CUDA contexts, NCCL buffers, cuBLAS/FlashAttention workspaces, and non-pool allocations resident on each GPU — consuming hundreds of MiB to >1 GiB per card even while "asleep," which is too much when the *other* model needs `11.7 / 12.0 GiB` on GPUs 0 & 1.
2. **Pool fragmentation & KV shrinkage:** Routing all allocations through `CuMemAllocator` adds fragmentation overhead that eats directly into our `1.1–1.4 GiB/GPU` KV budget.
3. **No full-rig vacate for external workloads:** Leaving resident CUDA contexts prevents cleanly handing all 36 GiB VRAM over to ComfyUI / Raylight video generation.

**The solution:** Bypass `CuMemAllocator` (`VLLM_CUDA_CKPT_NO_CUMEM=1`) and use **NVIDIA's native driver-level CUDA Process Checkpointing API** (`cuCheckpointProcess*` in `libcuda.so.1`, driver `550+` / `620+`) paired with vLLM's **`ncclCommSuspend` / `ncclCommResume`** hooks. The NVIDIA kernel driver itself snapshots every single byte of each worker's GPU state — weights, `89K–98K` KV cache, prefix cache, captured CUDA graphs, Vision tower, and `embed_tokens` — directly into host **125 GiB DDR4 RAM**, dropping LLM GPU usage to literally **`0 MiB`** (`16 / 5 MiB` idle driver overhead on GPUs 0 & 1).

---

## 2. Architecture: Live-Swapping Inside Hermes Agent

A single-file Python proxy (`hermes-local-swap`, `FastAPI` + `httpx` + `ctypes` bindings to `libcuda.so.1`) sits on `http://127.0.0.1:8000/v1` at **0 MiB VRAM**. Each model backend runs on its own dedicated localhost port (`:8001` for Qwen4-35B, `:8002` for Gemma-4-26B) in its own OS session (`start_new_session=True`), and is either **`ready`** (resident in VRAM), **`checkpointed`** (frozen in host DDR4 at `0 MiB` VRAM), or **`unloaded`** (not running).

```text
Hermes Agent (/model, TUI, Web UI, Mobile · up to 2 concurrent users)
        │  http://127.0.0.1:8000/v1  (0 MiB VRAM proxy)
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  hermes-local-swap (FastAPI + asyncio.Lock + libcuda.so.1 ctypes)    │
│                                                                      │
│  1. Model Discovery (never 404s, never wakes sleeping GPUs):         │
│     • GET /v1/models       -> advertises ALL configured models       │
│     • GET /v1/models/{id}  -> resolves aliases (qwen, gemma, ...)    │
│     • GET /v1/props        -> fast 404 (prevents spurious wakes)     │
│                                                                      │
│  2. Transparent Live Swap on POST /v1/chat/completions:              │
│     • Parses JSON "model" field; normalizes alias -> canonical ID    │
│     • If target != active_model: acquires asyncio.Lock               │
│     • Waits up to 30s for in_flight SSE streams to drain             │
│     • Suspends active model -> DDR4 (0 MiB VRAM, ~6s)                │
│     • Polls nvidia-smi until compute GPUs < 400 MiB                  │
│     • Restores target model <- DDR4 (~3.4–5.9s)                      │
│     • Forwards request & streams SSE back to Hermes transparently    │
│                                                                      │
│  3. Idle Watchdog & External GPU Coexistence:                        │
│     • Auto-checkpoints to 0 MiB VRAM after idle_sleep_seconds (900s) │
│     • pre_acquire_cmd cleanly stops ComfyUI before waking an LLM     │
└──────────────────┬───────────────────────────────┬───────────────────┘
                   ▼                               ▼
     [ :8001 Qwen4-35B-A3B Heretic ]   [ :8002 Gemma-4-26B-A4B Heretic ]
     • Ready in VRAM (28.1 GiB)        • Ready in VRAM (28.5 GiB)
       OR Checkpointed in DDR4 (0 MiB)   OR Checkpointed in DDR4 (0 MiB)
```

---

## 3. Under the Hood: Exact CUDA Checkpointing Mechanics

### 3.1 The `libcuda.so.1` Driver ABI (`ctypes`)
Rather than shelling out to an external binary, the proxy loads `libcuda.so.1` directly via `ctypes`, calls `cuInit(0)`, and invokes the four process-checkpointing driver entry points against every CUDA worker PID belonging to a model slot:

```python
class _LockArgs(C.Structure):
    _fields_ = [
        ("timeoutMs", C.c_uint),        # 15,000 ms lock acquisition timeout
        ("reserved0", C.c_uint),
        ("reserved1", C.c_uint64 * 7),  # 64-byte ABI struct
    ]
```

**Suspend sequence (VRAM → DDR4, `~6.1s`):**
1. **`POST http://127.0.0.1:<port>/sleep?level=1`** (`~50 ms`): Because `VLLM_CUDA_CKPT_NO_CUMEM=1` is set, this skips `CuMemAllocator` offload and executes **`ncclCommSuspend`**, cleanly detaching active NCCL P2P communicator mappings across GPUs 0 & 1.
2. **`cuCheckpointProcessLock(pid, &_LockArgs(15000))`** (in parallel across all worker PIDs via `ThreadPoolExecutor`): Quiesces every CUDA stream and locks the GPU contexts of that model's workers.
3. **`cuCheckpointProcessCheckpoint(pid, NULL)`** (in parallel across all worker PIDs): The NVIDIA driver DMAs all VRAM allocations for each locked worker out to host DDR4 RAM and frees the physical GPU pages. If any worker fails to checkpoint, all locked PIDs are immediately unlocked (`cuCheckpointProcessUnlock`) and the proxy falls back to a clean shutdown.
4. **VRAM drain verification:** Polls `nvidia-smi --query-gpu=memory.used` on compute GPUs `[0, 1]` every `250 ms` until every card is `< 400 MiB` (in practice `16 MiB` and `5 MiB`).

**Restore sequence (DDR4 → VRAM, `3.45–5.91s`):**
1. **`cuCheckpointProcessRestore(pid, NULL)`** (in parallel across all worker PIDs): DMAs the entire GPU image (weights, KV cache, prefix cache, CUDA graphs, Vision tower, `embed_tokens`) back from DDR4 into physical VRAM across all three PCIe root complexes simultaneously.
2. **`cuCheckpointProcessUnlock(pid, NULL)`** (in parallel): Releases the driver lock so worker CUDA streams can execute again.
3. **`POST http://127.0.0.1:<port>/wake_up`** (`~15 ms`): Runs **`ncclCommResume`**, re-attaching the `TP=2` BAR1-P2P NCCL communicators.
4. **Fallback safety:** If `Restore` fails for any reason (e.g., transient VRAM fragmentation), the proxy reaps the slot and transparently cold-starts it so the Hermes request still succeeds.

### 3.2 Why Specific vLLM & NCCL Flags Are Mandatory for `TP>1`
`cuCheckpointProcessLock` / `Checkpoint` will reject a process (`CUDA_ERROR_NOT_PERMITTED` or hung lock) if it holds un-checkpointable cross-process CUDA IPC handles (`cudaIpcOpenMemHandle`), NVLS multicast handles, or symmetric-memory peer mappings outside NCCL's `CUMEM` path.

When `cuda_checkpoint: true` is enabled in `models.yaml`, the proxy injects `ENABLE_CUDA_CKPT=1` into the model launcher, which sets:

```bash
export VLLM_SERVER_DEV_MODE=1                   # Exposes /sleep and /wake_up endpoints
export VLLM_CUDA_CKPT_NO_CUMEM=1                # Skip CuMemAllocator; only suspend/resume NCCL
export NCCL_CUMEM_ENABLE=1                      # Use driver-checkpointable cuMem NCCL buffers
export NCCL_NVLS_ENABLE=0                       # Disable NVSwitch/NVLS (not present on GA106)
export VLLM_ALLREDUCE_USE_FLASHINFER=0          # Disable FlashInfer IPC allreduce handles
export VLLM_ALLREDUCE_USE_SYMM_MEM=0            # Disable symmetric-memory peer handles
export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0 # Disable raw PCIe IPC handles
export VLLM_USE_NCCL_SYMM_MEM=0                 # Disable NCCL symmetric memory

vllm serve ... \
  --enable-sleep-mode \
  --enable-nccl-comm-suspend \
  --disable-custom-all-reduce
```

*(On single-GPU `TP=1` models, no NCCL suspend or allreduce flags are required.)*

### 3.3 Strict Process-Tree Isolation (`/proc` ∩ `nvidia-smi`)
On a desktop workstation, GPU 2 runs the Wayland/Hyprland compositor and browser, and GPUs 0–2 may run ComfyUI. Checkpointing the wrong PID would freeze the desktop.

`hermes-local-swap` prevents this strictly:
1. Every model backend is spawned with `start_new_session=True`, giving it an isolated process group (`pgid == root_pid`).
2. `_descendant_pids(root_pid)` scans `/proc/*/stat` (parsing `ppid` after `stat.rfind(")")` to handle process names containing spaces/parentheses) to collect the exact descendant tree of that model slot.
3. `_cuda_worker_pids(root_pid)` intersects that descendant set with `nvidia-smi --query-compute-apps=pid`.
4. **Teardown nuance for checkpointed processes:** A process frozen inside `cuCheckpointProcessCheckpoint` cannot process a normal `SIGTERM` without restoring its VRAM first. When unloading a `checkpointed` slot (`POST /admin/unload`), `_kill_slot_locked` sends `SIGKILL` to `os.killpg(pid, SIGKILL)` so the kernel immediately reaps the DDR4 pages without ever touching the GPUs; live `ready` slots still receive a graceful `SIGTERM` first.

---

## 4. RAM & PCIe DMA Budget (125 GiB Quad-Channel DDR4)

### Host RAM Footprint When Both Models Are Warm-Parked in DDR4
| Component | Host RAM Usage | Notes |
|---|---:|---|
| **`Qwen4-35B-A3B Heretic` CUDA Checkpoint** | `~28.1 GiB` | `11.7` (GPU 0) + `11.7` (GPU 1) + `4.8 GiB` (GPU 2) |
| **`Qwen4-35B-A3B` FP8 PLE N-Gram Table** | `~20.5 GiB` | Permanently host-RAM offloaded with THP (`engram_config`) |
| **`Gemma-4-26B-A4B Heretic` CUDA Checkpoint** | `~28.5 GiB` | `11.6` (GPU 0) + `11.6` (GPU 1) + `5.3 GiB` (GPU 2) |
| **Python / vLLM Worker Processes + OS** | `~10–15 GiB` | Both backends stay alive as lightweight waiting processes |
| **Total (Both Models Warm-Parked)** | **`~87–92 GiB / 125 GiB`** | Leaves `~33–38 GiB` free DDR4 (`POST /admin/unload` frees all RAM) |

*(Note: Because both checkpointed LLMs legitimately bring host RAM near ~75–85% utilization, `studio-3060` sets `RAY_memory_usage_threshold=0.98` so Ray's memory monitor doesn't prematurely OOM-kill Wan2.2 video workers while the LLMs are parked in DDR4.)*

### Why Swap Takes ~3.45s (Gemma-4) and ~5.91s (Qwen4)
Parallel `ThreadPoolExecutor` checkpoint/restore drives all three PCIe 3.0 root complexes concurrently (`x16` + `x16` + `x8`, `~11–12 GB/s` practical DMA per `x16` card, backed by quad-channel DDR4-2400 at `~50–60 GB/s`).
- Moving `28.5 GiB` across 3 concurrent PCIe 3.0 links has a theoretical DMA floor of `~2.5–3.0 s`; achieving **`3.45 s`** end-to-end restore on Gemma-4 (including `Unlock` + `ncclCommResume`) puts the swap right against the PCIe 3.0 hardware limit.

### Measured Real-Time Hot-Swap Timings (100% Uncut, 3× RTX 3060 + 125 GiB DDR4)

| Operation | Wall Time | GPU VRAM After (GPU 0 / 1 / 2) | Notes |
|---|---:|---|---|
| **Standby (both models parked in DDR4)** | — | `16 MiB / 5 MiB / 1.35 GiB` | **`34.6 GiB` free VRAM** (`0 MiB` LLM usage) |
| **Wake `Qwen4-35B-A3B` from 0 MiB VRAM** | **`5.4–5.9 s`** (`6.06s` TTFT) | `11.6 / 11.6 / 5.0 GiB` | Restores weights + full `89K` FP8 KV + prefix cache → **`438.7 tok/s`** |
| **Full `Qwen4-35B → Gemma-4-26B` Hot Swap** | **`9.46–10.3 s`** | `11.6 / 11.6 / 5.3 GiB` | **6.5× faster** than `67s` cold restart → **`492.2 tok/s`** Rust |
| **Full `Gemma-4-26B → Qwen4-35B` Hot Swap** | **`11.65 s`** | `11.6 / 11.6 / 5.0 GiB` | **9.3× faster** than `108s` cold restart → **`461.9 tok/s`** JSON |
| **Suspend Active LLM to 0 MiB (`POST /admin/sleep`)** | **`6.1–6.8 s`** | `16 MiB / 5 MiB / 1.34 GiB` | Frees **`34.6 GiB` VRAM** for ComfyUI / Wan2.2; wakes in `3.4–5.9s` |

---

## 5. `studio-3060`: Multi-GPU Local Image & Video Generation on the Same Rig

Because `gpu-unlock 2.0.0` boosts 3× aggregate BF16 GEMM to **`144.9 TFLOPS`** (+81.9%) and BF16 SDPA to **`112.4 TFLOPS`** (+54.6%) — and diffusion is overwhelmingly compute-bound rather than bandwidth-bound — the exact same 3× RTX 3060 rig doubles as a fast local image & video studio.

A unified CLI (`llm-switch {qwen|gemma|studio|batch3|sleep|stop|status}`) orchestrates both stacks:
- Running `llm-switch studio` or `llm-switch batch3` automatically calls `POST /admin/sleep` on `:8000` (checkpointing the active LLM to DDR4 in ~6s) and launches **ComfyUI** (`Python 3.12` venv, `--bf16-unet --bf16-vae --use-sage-attention`, `NCCL_P2P_LEVEL=SYS`, `Raylight` multi-GPU P2P).
- Running `llm-switch qwen` or `llm-switch gemma` cleanly stops ComfyUI (or `pre_acquire_cmd` does it automatically when a Hermes request arrives) and wakes the requested LLM from DDR4 in **`3.4–5.9s`**.

### Measured `studio-3060` Benchmarks (Dec 25, 2026)

| Workload | Resolution / Length | Mode & Topology | Wall Time | Peak GPU Telemetry |
|---|---|---|---:|---|
| **Z-Image Turbo** (8 steps) | `1024×1024` | Single GPU (warm) | **`14.77 s`** (`22.67s` cold) | 1× RTX 3060 |
| **Z-Image Turbo** (8 steps) | `1024×1024` × 3 | **`batch3` 3-GPU Farm** (`:8188,:8189,:8190`) | **`14.75–17.54 s`** (3 images in parallel!) | GPU 0 / 1 / 2 (`2.5G` reserved on GPU 2) |
| **Z-Image Turbo** | `1280×720` | Single GPU (warm) | **`24.58 s`** | 1× RTX 3060 |
| **Chroma1-HD** (25 steps) | `1024×1024` | Interactive P2P | **`118.08 s`** | Multi-GPU |
| **Wan2.2 A14B I2V** (4 steps, 16 fps) | `832×480`, 49 frames | **Raylight BAR1-P2P** (`GPUs 0+1` DiT + `GPU 2` VAE/enc) | **`95.77–137.4 s`** | GPU 0 `9.0G / 63–71°C` · GPU 1 `8.9–9.1G / 78–81°C` |
| **Wan2.2 A14B T2V** (4 steps, 16 fps) | `832×480`, 49 frames | **Raylight BAR1-P2P** (`GPUs 0+1` DiT + `GPU 2` VAE/enc) | **`120.03–143.15 s`** | GPU 0 `9.1G / 67–69°C` · GPU 1 `9.1G / 80–81°C` |

---

## 6. Next Hardware Horizon (Planned Upgrade)

To push past X299's PCIe 3.0 `x16/x16/x8` and 4-channel DDR4 (`76.8 GB/s`) ceilings, the next planned platform step is a **WRX80 Threadripper PRO (`5955WX` / `5975WX`) + 4× RTX 3060 12 GB (48 GiB VRAM)** build:
- **4× PCIe 4.0 x16** links (2× raw link speed per card — cutting CUDA checkpoint/restore swap times roughly in half to **`~2s` wake / `~5s` full swap** and doubling BAR1-P2P AllReduce bandwidth).
- **8-channel DDR4** (`153.6 GB/s` reusing existing `8×16 GiB` UDIMMs, or `204.8 GB/s` with DDR4-3200 ECC RDIMMs) — eliminating host-memory bottlenecks during concurrent multi-GPU checkpoints, PLE lookups, and DiT block-swapping.
- **48 GiB VRAM** — unlocking `TP=4` across 4× headless compute cards or `TP=2` + dedicated co-processor/parallel serving with generous KV headroom.
