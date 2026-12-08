#!/usr/bin/env python3
"""GPU-to-GPU P2P capability, bandwidth, and latency microbenchmark."""
import json
import os
import subprocess
import sys
import time
import torch


def run_cmd(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def bench_unidirectional(src_dev, dst_dev, nbytes, warmup=10, iters=50):
    n = max(1, nbytes // 4)
    src = torch.empty(n, dtype=torch.float32, device=f"cuda:{src_dev}").normal_()
    dst = torch.empty(n, dtype=torch.float32, device=f"cuda:{dst_dev}")
    torch.cuda.synchronize(src_dev)
    torch.cuda.synchronize(dst_dev)

    for _ in range(warmup):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize(src_dev)
    torch.cuda.synchronize(dst_dev)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(dst_dev):
        start.record()
        for _ in range(iters):
            dst.copy_(src, non_blocking=True)
        end.record()
    torch.cuda.synchronize(src_dev)
    torch.cuda.synchronize(dst_dev)

    ms = start.elapsed_time(end) / iters
    gbps = (nbytes / (ms / 1e3)) / 1e9
    return {"bytes": nbytes, "latency_us": ms * 1e3, "gbps": gbps}


def bench_bidirectional(nbytes, warmup=10, iters=50):
    n = nbytes // 4
    s0 = torch.empty(n, dtype=torch.float32, device="cuda:0").normal_()
    d1 = torch.empty(n, dtype=torch.float32, device="cuda:1")
    s1 = torch.empty(n, dtype=torch.float32, device="cuda:1").normal_()
    d0 = torch.empty(n, dtype=torch.float32, device="cuda:0")

    stream0 = torch.cuda.Stream(device=0)
    stream1 = torch.cuda.Stream(device=1)

    for _ in range(warmup):
        with torch.cuda.stream(stream1):
            d1.copy_(s0, non_blocking=True)
        with torch.cuda.stream(stream0):
            d0.copy_(s1, non_blocking=True)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.cuda.stream(stream1):
            d1.copy_(s0, non_blocking=True)
        with torch.cuda.stream(stream0):
            d0.copy_(s1, non_blocking=True)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    dt = (time.perf_counter() - t0) / iters

    # 2 * nbytes transferred in total across both directions
    agg_gbps = (2 * nbytes / dt) / 1e9
    return {"bytes_each_way": nbytes, "latency_us": dt * 1e6, "agg_gbps": agg_gbps}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    assert torch.cuda.device_count() >= 2, "Need at least 2 GPUs"

    p2p_01 = torch.cuda.can_device_access_peer(0, 1)
    p2p_10 = torch.cuda.can_device_access_peer(1, 0)
    topo_p2p = run_cmd(["nvidia-smi", "topo", "-p2p", "r"])

    print(f"GPU 0: {torch.cuda.get_device_name(0)}")
    print(f"GPU 1: {torch.cuda.get_device_name(1)}")
    print(f"torch.cuda.can_device_access_peer(0, 1) = {p2p_01}")
    print(f"torch.cuda.can_device_access_peer(1, 0) = {p2p_10}")
    print("\n--- nvidia-smi topo -p2p r ---")
    print(topo_p2p)

    sizes = [
        4 * 1024,
        64 * 1024,
        1 * 1024 * 1024,
        16 * 1024 * 1024,
        128 * 1024 * 1024,
        512 * 1024 * 1024,
    ]
    res_01, res_10 = [], []
    print("\n--- Unidirectional Peer Copy (GPU0 -> GPU1 / GPU1 -> GPU0) ---")
    print(f"{'Size':>10} | {'0->1 us':>10} | {'0->1 GB/s':>10} | {'1->0 us':>10} | {'1->0 GB/s':>10}")
    for sz in sizes:
        iters = 200 if sz <= 1024 * 1024 else (50 if sz <= 128 * 1024 * 1024 else 20)
        r01 = bench_unidirectional(0, 1, sz, iters=iters)
        r10 = bench_unidirectional(1, 0, sz, iters=iters)
        res_01.append(r01)
        res_10.append(r10)
        label = f"{sz // 1024} KiB" if sz < 1024 * 1024 else f"{sz // (1024*1024)} MiB"
        print(f"{label:>10} | {r01['latency_us']:10.1f} | {r01['gbps']:10.2f} | {r10['latency_us']:10.1f} | {r10['gbps']:10.2f}")

    bidir = []
    print("\n--- Bidirectional Simultaneous Copy (0<->1) ---")
    for sz in [16 * 1024 * 1024, 128 * 1024 * 1024, 256 * 1024 * 1024]:
        rb = bench_bidirectional(sz, iters=30)
        bidir.append(rb)
        print(f"{sz // (1024*1024):>4} MiB each way | {rb['latency_us']:10.1f} us | Aggregate: {rb['agg_gbps']:6.2f} GB/s")

    data = {
        "gpu0": torch.cuda.get_device_name(0),
        "gpu1": torch.cuda.get_device_name(1),
        "can_access_peer_0_1": p2p_01,
        "can_access_peer_1_0": p2p_10,
        "topo_p2p_r": topo_p2p,
        "unidir_0_to_1": res_01,
        "unidir_1_to_0": res_10,
        "bidir": bidir,
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
