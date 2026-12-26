#!/usr/bin/env python3
"""Full stacked BAR1-P2P + gpu-unlock benchmark suite with live dashboard telemetry updates.

Runs CUDA PyTorch benchmarks (Stages 1-3) in a child worker process so 100% of GPU
VRAM/CUDA contexts are released before Stage 4 (NCCL) and Stage 5 (vLLM Qwen4-35B).
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(os.environ.get("BENCH_OUT_DIR", Path(__file__).resolve().parent.parent / "results" / "gpu-unlock-stacked"))
STATE_DIR = BASE_DIR
STATE_DIR.mkdir(parents=True, exist_ok=True)
REPO_SCRIPTS = Path(__file__).resolve().parent
VENV_PY = sys.executable
VLLM_URL = "http://127.0.0.1:8000"


class LiveReporter:
    def __init__(self, phase: str, resume: bool = False):
        self.phase = phase
        self.started_at = time.time()
        self.stage = 0
        self.stage_label = "INITIALIZING"
        self.logs = []
        out_p = STATE_DIR / f"{phase}.json"
        if resume and out_p.exists():
            self.data = json.loads(out_p.read_text(encoding="utf-8"))
            live_p = STATE_DIR / "live_state.json"
            if live_p.exists():
                lv = json.loads(live_p.read_text(encoding="utf-8"))
                self.logs = lv.get("logs", [])[-40:]
        else:
            self.data = {
                "phase": phase,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "kernel": subprocess.check_output(["uname", "-r"], text=True).strip(),
                "driver": subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
                ).strip().splitlines()[0].strip(),
                "gemm": {},
                "sdpa": {},
                "p2p": {},
                "nccl": {},
                "vllm": {},
            }
        self._flush()

    def reload_data(self):
        out_p = STATE_DIR / f"{self.phase}.json"
        if out_p.exists():
            self.data = json.loads(out_p.read_text(encoding="utf-8"))
        live_p = STATE_DIR / "live_state.json"
        if live_p.exists():
            lv = json.loads(live_p.read_text(encoding="utf-8"))
            self.logs = lv.get("logs", [])[-80:]

    def _flush(self):
        live = {
            "phase": self.phase,
            "stage": self.stage,
            "stage_label": self.stage_label,
            "started_at": self.started_at,
            "logs": self.logs[-80:],
        }
        tmp = STATE_DIR / "live_state.json.tmp"
        tmp.write_text(json.dumps(live, indent=2), encoding="utf-8")
        tmp.replace(STATE_DIR / "live_state.json")

        out_p = STATE_DIR / f"{self.phase}.json"
        tmp_d = STATE_DIR / f"{self.phase}.json.tmp"
        tmp_d.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        tmp_d.replace(out_p)

    def set_stage(self, num: int, label: str):
        self.stage = num
        self.stage_label = label
        self.log(f"[STAGE {num}/5] {label}")

    def log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self.logs.append(line)
        self._flush()


def run_cuda_stages(phase: str, only_from: int):
    """Runs inside a clean child process so all CUDA contexts die when it exits."""
    import torch
    import torch.nn.functional as F

    rep = LiveReporter(phase, resume=True)

    def bench_gemm_one(dev, dtype, n, iters, fp16_reduced, allow_tf32):
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = fp16_reduced
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        a = torch.randn((n, n), device=f"cuda:{dev}", dtype=dtype)
        b = torch.randn((n, n), device=f"cuda:{dev}", dtype=dtype)
        for _ in range(8):
            c = a @ b
        torch.cuda.synchronize(dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            c = a @ b
        ev1.record()
        torch.cuda.synchronize(dev)
        ms = ev0.elapsed_time(ev1) / iters
        tflops = (2.0 * (n ** 3)) / (ms * 1e-3) / 1e12
        del a, b, c
        torch.cuda.empty_cache()
        return round(tflops, 2), round(ms, 2)

    def bench_gemm_agg(dtype, n, iters, fp16_reduced, allow_tf32):
        ngpu = torch.cuda.device_count()
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = fp16_reduced
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        results = {}
        barrier = threading.Barrier(ngpu)

        def worker(dev):
            torch.cuda.set_device(dev)
            a = torch.randn((n, n), device=f"cuda:{dev}", dtype=dtype)
            b = torch.randn((n, n), device=f"cuda:{dev}", dtype=dtype)
            for _ in range(6):
                c = a @ b
            torch.cuda.synchronize(dev)
            barrier.wait()
            t0 = time.perf_counter()
            for _ in range(iters):
                c = a @ b
            torch.cuda.synchronize(dev)
            dt = (time.perf_counter() - t0) / iters
            results[dev] = (2.0 * (n ** 3)) / dt / 1e12
            del a, b, c
            torch.cuda.empty_cache()

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(ngpu)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return round(sum(results.values()), 2), {str(k): round(v, 2) for k, v in sorted(results.items())}

    if only_from <= 1:
        rep.set_stage(1, "TENSOR CORE GEMM (8192³ · BF16 / FP16 / TF32)")
        modes = [
            ("bf16_acc32", "BF16 (FP32 acc)", torch.bfloat16, 8192, 30, False, False),
            ("fp16_acc32", "FP16 (FP32 acc)", torch.float16, 8192, 30, False, False),
            ("tf32",       "TF32 (FP32 acc)", torch.float32, 8192, 24, False, True),
            ("fp16_acc16", "FP16 (FP16 acc)", torch.float16, 8192, 40, True,  False),
        ]
        for key, label, dtype, n, iters, red, tf32 in modes:
            per_gpu = {}
            for dev in range(torch.cuda.device_count()):
                tf, ms = bench_gemm_one(dev, dtype, n, iters, red, tf32)
                per_gpu[str(dev)] = tf
                rep.data["gemm"][key] = {"per_gpu": per_gpu, "agg_tflops": round(sum(per_gpu.values()), 2)}
                rep.log(f"  {label:16s} GPU {dev}: {tf:6.2f} TFLOPS ({ms:.2f} ms)")
            agg, simul = bench_gemm_agg(dtype, n, iters, red, tf32)
            rep.data["gemm"][key] = {"per_gpu": per_gpu, "simul_per_gpu": simul, "agg_tflops": agg}
            rep.log(f"  {label:16s} 3× SIMUL AGGREGATE: {agg:6.2f} TFLOPS {simul}")

    if only_from <= 2:
        rep.set_stage(2, "FLASH / SDPA ATTENTION (BF16 · B=4 H=32 S=4096 D=128)")
        B, H, S, D = 4, 32, 4096, 128
        flops = 2.0 * B * H * S * S * D
        iters = 25
        per_gpu = {}
        for dev in range(torch.cuda.device_count()):
            torch.cuda.set_device(dev)
            q = torch.randn((B, H, S, D), device=f"cuda:{dev}", dtype=torch.bfloat16)
            k = torch.randn((B, H, S, D), device=f"cuda:{dev}", dtype=torch.bfloat16)
            v = torch.randn((B, H, S, D), device=f"cuda:{dev}", dtype=torch.bfloat16)
            for _ in range(5):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            ev1.record()
            torch.cuda.synchronize(dev)
            ms = ev0.elapsed_time(ev1) / iters
            tf = round(flops / (ms * 1e-3) / 1e12, 2)
            per_gpu[str(dev)] = tf
            rep.data["sdpa"] = {"per_gpu": per_gpu, "agg_tflops": round(sum(per_gpu.values()), 2)}
            rep.log(f"  SDPA BF16 Causal GPU {dev}: {tf:6.2f} TFLOPS ({ms:.2f} ms)")
            del q, k, v, o
            torch.cuda.empty_cache()

        ngpu = torch.cuda.device_count()
        barrier = threading.Barrier(ngpu)
        simul = {}

        def worker(dev):
            torch.cuda.set_device(dev)
            q = torch.randn((B, H, S, D), device=f"cuda:{dev}", dtype=torch.bfloat16)
            k = torch.randn((B, H, S, D), device=f"cuda:{dev}", dtype=torch.bfloat16)
            v = torch.randn((B, H, S, D), device=f"cuda:{dev}", dtype=torch.bfloat16)
            for _ in range(4):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize(dev)
            barrier.wait()
            t0 = time.perf_counter()
            for _ in range(iters):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize(dev)
            dt = (time.perf_counter() - t0) / iters
            simul[dev] = round(flops / dt / 1e12, 2)
            del q, k, v, o
            torch.cuda.empty_cache()

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(ngpu)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        agg = round(sum(simul.values()), 2)
        rep.data["sdpa"] = {"per_gpu": per_gpu, "simul_per_gpu": {str(k): v for k, v in sorted(simul.items())}, "agg_tflops": agg}
        rep.log(f"  SDPA BF16 3× SIMUL AGGREGATE: {agg:6.2f} TFLOPS {simul}")

    if only_from <= 3:
        rep.set_stage(3, "BAR1-P2P 3×3 DIRECT TRANSFER MATRIX")
        out_json = STATE_DIR / f"p2p_{phase}.json"
        proc = subprocess.run(
            [VENV_PY, str(REPO_SCRIPTS / "bench_p2p.py"), str(out_json)],
            capture_output=True, text=True, check=True,
        )
        for line in proc.stdout.strip().splitlines():
            if any(k in line for k in ("512 MiB", "128 MiB", "Bidirectional")):
                rep.log("  " + line.strip())
        p2p_raw = json.loads(out_json.read_text(encoding="utf-8"))
        uni_01 = None
        for row in p2p_raw.get("unidir_0_to_1", []):
            if row.get("bytes") == 536870912:
                uni_01 = round(row["gbps"], 2)
        bidir_01 = None
        for row in p2p_raw.get("bidir_0_1", []):
            if row.get("bytes") == 134217728:
                bidir_01 = round(row.get("agg_gbps") or row.get("gbps", 0), 2)

        # Full 3x3 128 MiB direct matrix with explicit sync on BOTH src and dst devices
        matrix = {}
        size_bytes = 128 * 1024 * 1024
        elems = size_bytes // 4
        for s in range(3):
            for d in range(3):
                if s == d:
                    continue
                torch.cuda.set_device(d)
                a = torch.empty(elems, dtype=torch.float32, device=f"cuda:{s}")
                b = torch.empty(elems, dtype=torch.float32, device=f"cuda:{d}")
                for _ in range(5):
                    b.copy_(a, non_blocking=False)
                torch.cuda.synchronize(s)
                torch.cuda.synchronize(d)
                t0 = time.perf_counter()
                for _ in range(25):
                    b.copy_(a, non_blocking=False)
                torch.cuda.synchronize(s)
                torch.cuda.synchronize(d)
                gb_s = round((size_bytes * 25) / (time.perf_counter() - t0) / 1e9, 2)
                matrix[f"{s}->{d}"] = gb_s
                del a, b
        torch.cuda.empty_cache()
        if uni_01 is None:
            uni_01 = matrix.get("0->1")
        rep.data["p2p"] = {
            "uni_01_gbs": uni_01,
            "bidir_01_gbs": bidir_01,
            "matrix_128m": matrix,
            "raw": p2p_raw,
        }
        rep.log(f"  BAR1-P2P 3×3 PASS · 0↔1={uni_01} GB/s · Matrix(128M)={matrix}")


def run_stage4_nccl(rep: LiveReporter):
    rep.set_stage(4, "NCCL ALLREDUCE (HEADLESS 0,1 x16+x16)")
    env = os.environ.copy()
    env["NCCL_P2P_LEVEL"] = "SYS"

    out01 = STATE_DIR / f"nccl01_{rep.phase}.json"
    env01 = {**env, "CUDA_VISIBLE_DEVICES": "0,1"}
    subprocess.run(
        [VENV_PY, str(REPO_SCRIPTS / "bench_nccl.py"), str(out01)],
        env=env01, capture_output=True, text=True, check=True,
    )
    raw01 = json.loads(out01.read_text(encoding="utf-8"))
    bus01 = None
    for row in raw01.get("results", []):
        if row.get("bytes") == 268435456:
            bus01 = round(row["bus_bw_gbps"], 2)
    if bus01 is None and raw01.get("results"):
        bus01 = round(raw01["results"][-1]["bus_bw_gbps"], 2)
    rep.data["nccl"]["gpu01_busbw"] = bus01
    rep.data["nccl"]["raw_01"] = raw01
    rep.log(f"  NCCL AllReduce (GPUs 0,1 x16+x16) 256 MiB BusBW: {bus01} GB/s")


def post_json(path: str, payload: dict, timeout: int = 300):
    req = urllib.request.Request(
        VLLM_URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def run_stage5_vllm(rep: LiveReporter, keep_vllm: bool):
    rep.set_stage(5, "vLLM QWEN4-35B-A3B (PP=3 · 4K/16K/32K/58K PREFILL + DECODE)")
    rep.log("  Starting vllm-qwen4-35b.service (all 3 GPUs clean) ...")
    subprocess.run(["systemctl", "--user", "start", "vllm-qwen4-35b.service"], check=True)
    t_boot = time.perf_counter()
    healthy = False
    for _ in range(120):
        try:
            with urllib.request.urlopen(VLLM_URL + "/v1/models", timeout=3) as r:
                if r.status == 200:
                    healthy = True
                    break
        except Exception:
            pass
        time.sleep(2)
    if not healthy:
        rep.log("  ERROR: vLLM failed to become healthy in 240s!")
        return
    boot_s = round(time.perf_counter() - t_boot, 1)
    rep.data["vllm"]["startup_s"] = boot_s
    rep.log(f"  vLLM healthy in {boot_s}s. Warming up CUDA graphs...")

    post_json("/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    })

    prefill_targets = [
        ("4k",  120),
        ("16k", 480),
        ("32k", 960),
        ("58k", 1740),
    ]
    for tag, n_lines in prefill_targets:
        salt = f"{rep.phase}-{tag}-{int(time.time()*1000)}"
        filler = " ".join(
            f"Entry {salt}-{i}: node {(i*13)%97} recorded telemetry checksum {(i*29)%997} on lane {i%16}."
            for i in range(n_lines)
        )
        prompt = filler + "\n\nReply with the single word READY."
        body, dt = post_json("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        ptok = body["usage"]["prompt_tokens"]
        cached = (body["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        tps = round(ptok / dt, 1)
        rep.data["vllm"][f"prefill_{tag}_tokens"] = ptok
        rep.data["vllm"][f"prefill_{tag}_cached"] = cached
        rep.data["vllm"][f"prefill_{tag}_s"] = round(dt, 2)
        rep.data["vllm"][f"prefill_{tag}_tps"] = tps
        rep.log(f"  Qwen4 Cold Prefill {tag.upper():3s} ({ptok:6d} tok, cached={cached}): {tps:7.1f} tok/s ({dt:.2f}s)")

    prompts = [
        ("python",  "Write a complete, well-typed Python implementation of an LRU cache using a doubly linked list and hash map, with docstrings."),
        ("bash",    "Write a thorough Bash script that monitors Linux PCIe link widths, GPU temperatures, and NVMe SMART health with clean logging."),
        ("json",    "Generate a detailed JSON configuration schema for a distributed multi-GPU inference cluster with 6 nodes, health checks, and routing rules."),
        ("systems", "Explain in detail how PCIe Resizable BAR1 peer-to-peer DMA works across PCIe root complexes vs switches on x86-64 Linux."),
        ("math",    "Derive the roofline memory-bandwidth and compute ceilings for Mixture-of-Experts speculative decoding step by step."),
        ("prose",   "Write a vivid, atmospheric technical short story about an engineer waking up three forgotten GPUs in a midnight datacenter."),
    ]
    dec_rates = {}
    for pname, ptext in prompts:
        body, dt = post_json("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": ptext}],
            "max_tokens": 256,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        ctok = body["usage"]["completion_tokens"]
        tps = round(ctok / dt, 2)
        dec_rates[pname] = tps
        vals = sorted(dec_rates.values())
        med = round(vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals)//2 - 1] + vals[len(vals)//2]) / 2, 2)
        rep.data["vllm"]["decode_c1_all"] = dec_rates
        rep.data["vllm"]["decode_c1_med"] = med
        rep.log(f"  Qwen4 Decode c=1 [{pname:7s}]: {tps:6.2f} tok/s ({ctok} tok / {dt:.2f}s) · med={med}")

    if not keep_vllm:
        rep.log("  Stopping vllm-qwen4-35b.service cleanly...")
        subprocess.run(["systemctl", "--user", "stop", "vllm-qwen4-35b.service"], check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["before", "after"])
    ap.add_argument("--keep-vllm", action="store_true")
    ap.add_argument("--only-from", type=int, default=1)
    ap.add_argument("--worker-cuda", action="store_true")
    args = ap.parse_args()

    if args.worker_cuda:
        run_cuda_stages(args.phase, args.only_from)
        return

    rep = LiveReporter(args.phase, resume=(args.only_from > 1))
    if args.only_from == 1:
        rep.log(f"=== STARTING {args.phase.upper()} SUITE (3× RTX 3060 · Driver {rep.data['driver']}) ===")

    if args.only_from <= 3:
        subprocess.run(
            [VENV_PY, str(Path(__file__).resolve()), "--phase", args.phase, "--only-from", str(args.only_from), "--worker-cuda"],
            check=True,
        )
        rep.reload_data()
        time.sleep(1.5)  # let CUDA driver reclaim 100% of VRAM

    if args.only_from <= 4:
        run_stage4_nccl(rep)
        time.sleep(1.0)

    if args.only_from <= 5:
        run_stage5_vllm(rep, keep_vllm=args.keep_vllm)

    rep.phase = "done"
    rep.stage = 6
    rep.stage_label = f"{args.phase.upper()} SUITE COMPLETE"
    rep.log(f"=== {args.phase.upper()} SUITE COMPLETE · saved to state/{args.phase}.json ===")


if __name__ == "__main__":
    main()
