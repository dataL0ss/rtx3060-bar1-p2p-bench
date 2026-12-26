#!/usr/bin/env python3
"""Generate Figure 5 (BAR1-P2P vs BAR1-P2P + gpu-unlock 2.0.0 on 3x RTX 3060) and comparison.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results" / "gpu-unlock-stacked"
FIGS = REPO / "paper" / "figures"
RES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

before = json.loads((RES / "before.json").read_text(encoding="utf-8"))
after = json.loads((RES / "after.json").read_text(encoding="utf-8"))


def pct(b, a):
    return round((a / b - 1.0) * 100.0, 1)


comp = {
    "hardware": "3x NVIDIA GeForce RTX 3060 12 GB LHR (GA106, x16/x16/x8), i9-7900X, 125 GiB DDR4",
    "driver": f"NVIDIA Open {after['driver']} (BAR1-P2P 3x3 OK) + Zagitta/gpu-unlock 2.0.0 (ss0=0x88888888, ss1=0x8)",
    "kernel": after["kernel"],
    "metrics": {
        "bf16_acc32_3x_tflops": {"before": before["gemm"]["bf16_acc32"]["agg_tflops"], "after": after["gemm"]["bf16_acc32"]["agg_tflops"], "pct": pct(before["gemm"]["bf16_acc32"]["agg_tflops"], after["gemm"]["bf16_acc32"]["agg_tflops"])},
        "fp16_acc32_3x_tflops": {"before": before["gemm"]["fp16_acc32"]["agg_tflops"], "after": after["gemm"]["fp16_acc32"]["agg_tflops"], "pct": pct(before["gemm"]["fp16_acc32"]["agg_tflops"], after["gemm"]["fp16_acc32"]["agg_tflops"])},
        "tf32_3x_tflops": {"before": before["gemm"]["tf32"]["agg_tflops"], "after": after["gemm"]["tf32"]["agg_tflops"], "pct": pct(before["gemm"]["tf32"]["agg_tflops"], after["gemm"]["tf32"]["agg_tflops"])},
        "sdpa_bf16_3x_tflops": {"before": before["sdpa"]["agg_tflops"], "after": after["sdpa"]["agg_tflops"], "pct": pct(before["sdpa"]["agg_tflops"], after["sdpa"]["agg_tflops"])},
        "bar1_p2p_01_gbs": {"before": before["p2p"]["uni_01_gbs"], "after": after["p2p"]["uni_01_gbs"], "pct": pct(before["p2p"]["uni_01_gbs"], after["p2p"]["uni_01_gbs"])},
        "nccl_01_256m_busbw_gbs": {"before": before["nccl"]["gpu01_busbw"], "after": after["nccl"]["gpu01_busbw"], "pct": pct(before["nccl"]["gpu01_busbw"], after["nccl"]["gpu01_busbw"])},
        "qwen4_prefill_4k_tps": {"before": before["vllm"]["prefill_4k_tps"], "after": after["vllm"]["prefill_4k_tps"], "pct": pct(before["vllm"]["prefill_4k_tps"], after["vllm"]["prefill_4k_tps"])},
        "qwen4_prefill_16k_tps": {"before": before["vllm"]["prefill_16k_tps"], "after": after["vllm"]["prefill_16k_tps"], "pct": pct(before["vllm"]["prefill_16k_tps"], after["vllm"]["prefill_16k_tps"])},
        "qwen4_prefill_32k_tps": {"before": before["vllm"]["prefill_32k_tps"], "after": after["vllm"]["prefill_32k_tps"], "pct": pct(before["vllm"]["prefill_32k_tps"], after["vllm"]["prefill_32k_tps"])},
        "qwen4_prefill_58k_tps": {"before": before["vllm"]["prefill_58k_tps"], "after": after["vllm"]["prefill_58k_tps"], "pct": pct(before["vllm"]["prefill_58k_tps"], after["vllm"]["prefill_58k_tps"])},
        "qwen4_decode_c1_med_tps": {"before": before["vllm"]["decode_c1_med"], "after": after["vllm"]["decode_c1_med"], "pct": pct(before["vllm"]["decode_c1_med"], after["vllm"]["decode_c1_med"])},
    },
}
(RES / "comparison.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")

# Publication-grade dark X-ready 2-panel chart
plt.rcParams.update({
    "figure.facecolor": "#07090e",
    "axes.facecolor": "#0d1118",
    "axes.edgecolor": "#243040",
    "axes.labelcolor": "#cbd5e1",
    "xtick.color": "#94a3b8",
    "ytick.color": "#e2e8f0",
    "text.color": "#f1f5f9",
    "font.family": "DejaVu Sans",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=300)
fig.subplots_adjust(left=0.07, right=0.97, top=0.81, bottom=0.14, wspace=0.22)

c_before = "#f59e0b"
c_after = "#00e676"

# Panel A: 3x RTX 3060 Aggregate Tensor Compute (TFLOPS)
labels_a = ["BF16 GEMM\n(FP32 acc)", "FP16 GEMM\n(FP32 acc)", "SDPA Flash\n(BF16 Causal)", "TF32 GEMM\n(FP32 acc)"]
b_a = [
    before["gemm"]["bf16_acc32"]["agg_tflops"],
    before["gemm"]["fp16_acc32"]["agg_tflops"],
    before["sdpa"]["agg_tflops"],
    before["gemm"]["tf32"]["agg_tflops"],
]
a_a = [
    after["gemm"]["bf16_acc32"]["agg_tflops"],
    after["gemm"]["fp16_acc32"]["agg_tflops"],
    after["sdpa"]["agg_tflops"],
    after["gemm"]["tf32"]["agg_tflops"],
]
x = np.arange(len(labels_a))
w = 0.36
rects1 = ax1.bar(x - w/2, b_a, w, label="BEFORE: BAR1-P2P 620.85.02 only", color=c_before, edgecolor="#78350f", linewidth=0.8)
rects2 = ax1.bar(x + w/2, a_a, w, label="AFTER: BAR1-P2P + gpu-unlock 2.0.0", color=c_after, edgecolor="#065f46", linewidth=0.8)

ax1.set_title("A. 3× RTX 3060 Simultaneous Tensor Compute (TFLOPS)", fontsize=12.5, fontweight="bold", pad=12, color="#f8fafc")
ax1.set_ylabel("3-GPU Aggregate TFLOPS", fontsize=10.5, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(labels_a, fontsize=9.8, fontweight="bold")
ax1.set_ylim(0, 172)
ax1.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.7, alpha=0.8)
ax1.set_axisbelow(True)

for r1, r2, bv, av in zip(rects1, rects2, b_a, a_a):
    ax1.text(r1.get_x() + r1.get_width()/2, bv + 2.5, f"{bv:.1f}", ha="center", va="bottom", fontsize=9, color="#fcd34d", fontweight="bold")
    gain = (av / bv - 1) * 100
    ax1.text(r2.get_x() + r2.get_width()/2, av + 2.5, f"{av:.1f}\n(+{gain:.0f}%)", ha="center", va="bottom", fontsize=9, color="#4ade80", fontweight="bold")

# Panel B: Real-World vLLM Qwen4-35B-A3B Cold Prefill (PP=3, cached=0)
labels_b = ["4.7K tok\n(0.88s)", "19.7K tok\n(3.21s)", "39.4K tok\n(6.35s)", "72.3K tok\n(11.65s)"]
b_b = [
    before["vllm"]["prefill_4k_tps"],
    before["vllm"]["prefill_16k_tps"],
    before["vllm"]["prefill_32k_tps"],
    before["vllm"]["prefill_58k_tps"],
]
a_b = [
    after["vllm"]["prefill_4k_tps"],
    after["vllm"]["prefill_16k_tps"],
    after["vllm"]["prefill_32k_tps"],
    after["vllm"]["prefill_58k_tps"],
]
x2 = np.arange(len(labels_b))
r3 = ax2.bar(x2 - w/2, b_b, w, color=c_before, edgecolor="#78350f", linewidth=0.8)
r4 = ax2.bar(x2 + w/2, a_b, w, color=c_after, edgecolor="#065f46", linewidth=0.8)

ax2.set_title("B. Real-World vLLM Qwen4-35B-A3B Cold Prefill (PP=3, cached=0)", fontsize=12.5, fontweight="bold", pad=12, color="#f8fafc")
ax2.set_ylabel("Cold Prompt Ingestion (tok/s)", fontsize=10.5, fontweight="bold")
ax2.set_xticks(x2)
ax2.set_xticklabels(labels_b, fontsize=9.8, fontweight="bold")
ax2.set_ylim(0, 7400)
ax2.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.7, alpha=0.8)
ax2.set_axisbelow(True)

for rb, ra, bv, av in zip(r3, r4, b_b, a_b):
    ax2.text(rb.get_x() + rb.get_width()/2, bv + 110, f"{bv:,.0f}", ha="center", va="bottom", fontsize=9, color="#fcd34d", fontweight="bold")
    gain = (av / bv - 1) * 100
    ax2.text(ra.get_x() + ra.get_width()/2, av + 110, f"{av:,.0f}\n(+{gain:.1f}%)", ha="center", va="bottom", fontsize=9, color="#4ade80", fontweight="bold")

# Header & Footer
fig.suptitle("Stacking BAR1-P2P (620.85.02) + gpu-unlock (2.0.0) on 3× RTX 3060 12 GB (GA106)", fontsize=15.5, fontweight="bold", y=0.955, color="#ffffff")
fig.text(
    0.5, 0.90,
    "Early-boot Tensor Core 2× unlock (ss0=0x88888888, ss1=0x8) stacked with BAR1-P2P 3×3 OK · Zero P2P/NCCL Regression (10.25 GB/s P2P · 9.48 GB/s NCCL)",
    ha="center", fontsize=10.5, color="#38bdf8", fontweight="bold",
)
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, facecolor="#0d1118", edgecolor="#243040", fontsize=10, bbox_to_anchor=(0.5, 0.015))

fig.savefig(FIGS / "fig5_bar1_p2p_plus_gpu_unlock.png", dpi=300)
fig.savefig(FIGS / "fig5_bar1_p2p_plus_gpu_unlock.pdf")
print("Generated fig5_bar1_p2p_plus_gpu_unlock.png/.pdf and comparison.json")
