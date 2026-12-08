#!/usr/bin/env python3
"""Compare BEFORE (stock driver) vs AFTER (BAR1 P2P unlocked) benchmark results."""
import json
import os
import sys


def load(path):
    with open(path) as f:
        return json.load(f)


def fmt_size(b):
    return f"{b // 1024} KiB" if b < 1024 * 1024 else f"{b // (1024 * 1024)} MiB"


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    b_dir = os.path.join(base, "results", "before")
    a_dir = os.path.join(base, "results", "after")

    bp = load(os.path.join(b_dir, "p2p.json"))
    ap = load(os.path.join(a_dir, "p2p.json"))

    print("## 1. Peer-to-Peer Access & Direct Copy Bandwidth\n")
    print(f"- Stock `can_device_access_peer(0, 1)`: `{bp['can_access_peer_0_1']}` -> Patched: `{ap['can_access_peer_0_1']}`")
    print(f"- Stock `can_device_access_peer(1, 0)`: `{bp['can_access_peer_1_0']}` -> Patched: `{ap['can_access_peer_1_0']}`\n")

    print("### Unidirectional Copy (GPU0 -> GPU1)")
    print("| Size | Stock (GB/s) | P2P (GB/s) | Speedup | Stock (us) | P2P (us) |")
    print("|---:|---:|---:|---:|---:|---:|")
    for r0, r1 in zip(bp["unidir_0_to_1"], ap["unidir_0_to_1"]):
        sp = r1["gbps"] / r0["gbps"] if r0["gbps"] else 0
        print(f"| {fmt_size(r0['bytes'])} | {r0['gbps']:.2f} | **{r1['gbps']:.2f}** | {sp:.2f}x | {r0['latency_us']:.1f} | {r1['latency_us']:.1f} |")

    print("\n### Bidirectional Simultaneous Copy (GPU0 <-> GPU1 Aggregate)")
    print("| Size (each way) | Stock Agg (GB/s) | P2P Agg (GB/s) | Speedup |")
    print("|---:|---:|---:|---:|")
    for r0, r1 in zip(bp["bidir"], ap["bidir"]):
        sp = r1["agg_gbps"] / r0["agg_gbps"] if r0["agg_gbps"] else 0
        print(f"| {fmt_size(r0['bytes_each_way'])} | {r0['agg_gbps']:.2f} | **{r1['agg_gbps']:.2f}** | **{sp:.2f}x** |")

    bn = load(os.path.join(b_dir, "nccl.json"))
    an = load(os.path.join(a_dir, "nccl.json"))
    print("\n## 2. NCCL AllReduce (FP16, 2 GPUs, `NCCL_P2P_LEVEL=SYS`)\n")
    print("| Size | Stock Lat (us) | P2P Lat (us) | Lat Speedup | Stock BusBW (GB/s) | P2P BusBW (GB/s) | BW Speedup |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r0, r1 in zip(bn["results"], an["results"]):
        lsp = r0["latency_us"] / r1["latency_us"] if r1["latency_us"] else 0
        bsp = r1["bus_bw_gbps"] / r0["bus_bw_gbps"] if r0["bus_bw_gbps"] else 0
        print(
            f"| {fmt_size(r0['bytes'])} | {r0['latency_us']:.1f} | **{r1['latency_us']:.1f}** | {lsp:.2f}x | "
            f"{r0['bus_bw_gbps']:.2f} | **{r1['bus_bw_gbps']:.2f}** | **{bsp:.2f}x** |"
        )

    bv_path = os.path.join(b_dir, "vllm.json")
    av_path = os.path.join(a_dir, "vllm.json")
    if os.path.exists(bv_path) and os.path.exists(av_path):
        bv = load(bv_path)
        av = load(av_path)
        print(f"\n## 3. vLLM Tensor Parallelism (TP=2, `{bv['model']}`)\n")
        print("| Case | Stock Out (tok/s) | P2P Out (tok/s) | Delta | Stock Total (tok/s) | P2P Total (tok/s) | Delta |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for c0, c1 in zip(bv["cases"], av["cases"]):
            od = (c1["output_tok_s"] / c0["output_tok_s"] - 1) * 100
            td = (c1["total_tok_s"] / c0["total_tok_s"] - 1) * 100
            print(
                f"| `{c0['name']}` | {c0['output_tok_s']:.2f} | **{c1['output_tok_s']:.2f}** | **{od:+.1f}%** | "
                f"{c0['total_tok_s']:.2f} | **{c1['total_tok_s']:.2f}** | **{td:+.1f}%** |"
            )


if __name__ == "__main__":
    main()
