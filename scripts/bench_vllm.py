#!/usr/bin/env python3
"""2-GPU Tensor Parallelism vLLM benchmark (BEFORE vs AFTER BAR1 P2P unlock)."""
import json
import os
import sys
import time

# Recommended by QuixiAI so NCCL uses P2P across root complexes (NODE topology)
os.environ.setdefault("NCCL_P2P_LEVEL", "SYS")

from vllm import LLM, SamplingParams


MODEL = os.environ.get("BENCH_MODEL", "Qwen/Qwen2.5-14B-Instruct-AWQ")


def make_prompt(tokenizer, target_tokens):
    base = (
        "Explain the architecture of modern PCIe peer-to-peer DMA transfers, "
        "GPU memory hierarchies, tensor parallelism all-reduce communication patterns, "
        "and roofline bottlenecks in autoregressive transformer inference. "
    )
    text = base
    while len(tokenizer.encode(text)) < target_tokens:
        text += base
    ids = tokenizer.encode(text)[:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def run_case(llm, name, prompts, max_tokens, warmup=False):
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        ignore_eos=True,
    )
    if warmup:
        llm.generate(prompts[:1], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t0

    prompt_tokens = sum(len(o.prompt_token_ids) for o in outputs)
    output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    out_tps = output_tokens / dt
    tot_tps = (prompt_tokens + output_tokens) / dt
    res = {
        "name": name,
        "batch": len(prompts),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "wall_s": dt,
        "output_tok_s": out_tps,
        "total_tok_s": tot_tps,
    }
    print(
        f"[{name}] batch={len(prompts)} prompt_tok={prompt_tokens} out_tok={output_tokens} "
        f"wall={dt:.2f}s | output={out_tps:.2f} tok/s | total={tot_tps:.2f} tok/s"
    )
    return res


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    print(f"Loading {MODEL} with tensor_parallel_size=2 ...")
    t_load = time.perf_counter()
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=2,
        dtype="half",
        gpu_memory_utilization=0.80,
        max_model_len=4096,
        enforce_eager=False,
    )
    load_s = time.perf_counter() - t_load
    print(f"Model loaded in {load_s:.2f}s")

    tok = llm.get_tokenizer()
    p512 = make_prompt(tok, 512)
    p2048 = make_prompt(tok, 2048)

    # Warmup CUDA graphs / kernels
    run_case(llm, "warmup", [p512], max_tokens=32, warmup=False)

    cases = []
    # 1. Single-stream decode (most sensitive to AllReduce latency: 96 AllReduces/token!)
    cases.append(run_case(llm, "c1_p512_g256", [p512], max_tokens=256))
    # Repeat once to confirm stability
    cases.append(run_case(llm, "c1_p512_g256_run2", [p512], max_tokens=256))
    # 2. Batched decode (concurrency 8)
    cases.append(run_case(llm, "c8_p512_g256", [p512] * 8, max_tokens=256))
    # 3. Prefill-heavy (bandwidth-bound AllReduce)
    cases.append(run_case(llm, "c4_p2048_g64", [p2048] * 4, max_tokens=64))

    data = {
        "model": MODEL,
        "tensor_parallel_size": 2,
        "nccl_p2p_level": os.environ.get("NCCL_P2P_LEVEL"),
        "load_s": load_s,
        "cases": cases,
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
