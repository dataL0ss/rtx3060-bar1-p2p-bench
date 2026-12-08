#!/usr/bin/env python3
"""2-GPU PyTorch/NCCL AllReduce latency and bandwidth benchmark."""
import json
import os
import sys
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


SIZES = [
    8 * 1024,          # 8 KiB  (1 token x 4096 FP16)
    16 * 1024,         # 16 KiB (1 token x 5120 FP16 / 2 tokens)
    64 * 1024,         # 64 KiB (8 tokens)
    256 * 1024,        # 256 KiB
    1 * 1024 * 1024,   # 1 MiB
    4 * 1024 * 1024,   # 4 MiB
    16 * 1024 * 1024,  # 16 MiB
    64 * 1024 * 1024,  # 64 MiB
    256 * 1024 * 1024, # 256 MiB
]


def worker(rank, world_size, out_path):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29517"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    results = []
    if rank == 0:
        print(f"NCCL version: {torch.cuda.nccl.version()}")
        print(f"NCCL_P2P_LEVEL={os.environ.get('NCCL_P2P_LEVEL', '<unset>')}, "
              f"NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE', '<unset>')}")
        print(f"\n{'Size':>10} | {'Latency us':>11} | {'AlgBW GB/s':>11} | {'BusBW GB/s':>11}")

    for nbytes in SIZES:
        numel = nbytes // 2  # fp16
        tensor = torch.ones(numel, dtype=torch.float16, device=f"cuda:{rank}")
        warmup = 20 if nbytes <= 1024 * 1024 else 10
        iters = 200 if nbytes <= 256 * 1024 else (80 if nbytes <= 16 * 1024 * 1024 else 25)

        for _ in range(warmup):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize(rank)
        dist.barrier()

        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize(rank)
        dt = (time.perf_counter() - t0) / iters

        alg_bw = (nbytes / dt) / 1e9
        bus_bw = alg_bw * (2 * (world_size - 1) / world_size)

        if rank == 0:
            label = f"{nbytes // 1024} KiB" if nbytes < 1024 * 1024 else f"{nbytes // (1024*1024)} MiB"
            print(f"{label:>10} | {dt * 1e6:11.1f} | {alg_bw:11.2f} | {bus_bw:11.2f}")
            results.append({
                "bytes": nbytes,
                "latency_us": dt * 1e6,
                "alg_bw_gbps": alg_bw,
                "bus_bw_gbps": bus_bw,
            })

    if rank == 0 and out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({
                "nccl_version": list(torch.cuda.nccl.version()),
                "nccl_p2p_level": os.environ.get("NCCL_P2P_LEVEL"),
                "results": results,
            }, f, indent=2)
        print(f"\nSaved to {out_path}")

    dist.destroy_process_group()


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    mp.spawn(worker, args=(2, out_path), nprocs=2, join=True)


if __name__ == "__main__":
    main()
