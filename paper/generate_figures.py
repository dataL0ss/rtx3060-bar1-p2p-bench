#!/usr/bin/env python3
"""Generate publication-grade figures from BEFORE/AFTER benchmark JSONs."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc",
    "figure.dpi": 300,
})

C_STOCK = "#64748b"
C_P2P   = "#0f766e"
C_P2P2  = "#0284c7"
C_ACC   = "#d97706"

def load(rel):
    with open(os.path.join(BASE, rel)) as f:
        return json.load(f)

bp = load("results/before/p2p.json")
ap = load("results/after/p2p.json")
bn = load("results/before/nccl.json")
an = load("results/after/nccl.json")
bv = load("results/before/vllm.json")
av = load("results/after/vllm.json")

def fmt_sz(b):
    return f"{b // 1024}K" if b < 1024 * 1024 else f"{b // (1024 * 1024)}M"

# Figure 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
sizes = [r["bytes"] for r in bp["unidir_0_to_1"]]
x = np.arange(len(sizes))
labels = [fmt_sz(b) for b in sizes]

ax1.plot(x, [r["gbps"] for r in ap["unidir_0_to_1"]], "-o", color=C_P2P, lw=2.2, ms=6, label="BAR1 P2P: GPU0 → GPU1 (x8 → x16)")
ax1.plot(x, [r["gbps"] for r in ap["unidir_1_to_0"]], "-s", color=C_P2P2, lw=2.0, ms=5.5, label="BAR1 P2P: GPU1 → GPU0 (x16 → x8)")
ax1.plot(x, [r["gbps"] for r in bp["unidir_0_to_1"]], "--^", color=C_STOCK, lw=1.8, ms=5.5, label="Stock (Host-Staged): GPU0 → GPU1")
ax1.plot(x, [r["gbps"] for r in bp["unidir_1_to_0"]], ":v", color="#94a3b8", lw=1.6, ms=5, label="Stock (Host-Staged): GPU1 → GPU0")
ax1.axhline(6.9, color=C_ACC, ls=":", lw=1.3, alpha=0.85, label="PCIe 3.0 x8 ~effective ceiling (~6.9 GB/s)")

ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_xlabel("Transfer Size (Bytes)")
ax1.set_ylabel("Throughput (GB/s)")
ax1.set_title("(a) Unidirectional Copy Bandwidth vs. Size")
ax1.set_ylim(0, 7.8)
ax1.legend(loc="lower right", fontsize=8.0)

cats = ["0 → 1\n(128 MiB)", "1 → 0\n(128 MiB)", "Bidirectional\n(128 MiB × 2)"]
stock_vals = [bp["unidir_0_to_1"][4]["gbps"], bp["unidir_1_to_0"][4]["gbps"], bp["bidir"][1]["agg_gbps"]]
p2p_vals   = [ap["unidir_0_to_1"][4]["gbps"], ap["unidir_1_to_0"][4]["gbps"], ap["bidir"][1]["agg_gbps"]]

xi = np.arange(len(cats))
w = 0.35
ax2.bar(xi - w/2, stock_vals, w, color=C_STOCK, label="Stock 620.73.04 (No P2P)")
ax2.bar(xi + w/2, p2p_vals, w, color=C_P2P, label="Patched 620.73.04 (BAR1 P2P)")

for i, (s, p) in enumerate(zip(stock_vals, p2p_vals)):
    ax2.text(xi[i] - w/2, s + 0.14, f"{s:.2f}", ha="center", va="bottom", fontsize=8.5, color="#334155")
    ax2.text(xi[i] + w/2, p + 0.14, f"{p:.2f}\n({p/s:.2f}×)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_P2P)

ax2.set_xticks(xi)
ax2.set_xticklabels(cats)
ax2.set_ylabel("Throughput (GB/s)")
ax2.set_title("(b) Peak Direct Copy & Bidirectional Aggregate")
ax2.set_ylim(0, 8.2)
ax2.legend(loc="upper right", fontsize=8.2)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig1_p2p_bandwidth.{ext}"), bbox_inches="tight")
plt.close(fig)

# Figure 2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
nsizes = [r["bytes"] for r in bn["results"]]
nx = np.arange(len(nsizes))
nlabels = [fmt_sz(b) for b in nsizes]

ax1.plot(nx, [r["bus_bw_gbps"] for r in an["results"]], "-o", color=C_P2P, lw=2.2, ms=6, label="BAR1 P2P (NCCL P2P/CUMEM)")
ax1.plot(nx, [r["bus_bw_gbps"] for r in bn["results"]], "--s", color=C_STOCK, lw=1.9, ms=5.5, label="Stock Driver (NCCL SHM)")
ax1.fill_between(nx, [r["bus_bw_gbps"] for r in bn["results"]], [r["bus_bw_gbps"] for r in an["results"]],
                 where=[a >= b for a, b in zip([r["bus_bw_gbps"] for r in an["results"]], [r["bus_bw_gbps"] for r in bn["results"]])],
                 color=C_P2P, alpha=0.12)
ax1.set_xticks(nx)
ax1.set_xticklabels(nlabels, rotation=20)
ax1.set_xlabel("AllReduce Payload Size (FP16)")
ax1.set_ylabel("Bus Bandwidth (GB/s)")
ax1.set_title("(a) NCCL AllReduce BusBW (NCCL_P2P_LEVEL=SYS)")
ax1.set_ylim(0, 5.8)
ax1.legend(loc="lower right", fontsize=8.5)

ax1.annotate("5.01 vs 4.11 GB/s\n(1.22×)", xy=(8, 5.01), xytext=(5.5, 5.15),
             arrowprops=dict(arrowstyle="->", color=C_P2P, lw=1.2), fontsize=8.5, fontweight="bold", color=C_P2P)
ax1.annotate("4.67 vs 3.37\n(1.38×)", xy=(4, 4.67), xytext=(1.9, 4.85),
             arrowprops=dict(arrowstyle="->", color=C_P2P, lw=1.2), fontsize=8.2, fontweight="bold", color=C_P2P)

sub_idx = [0, 1, 2, 3, 4]
slabs = [fmt_sz(nsizes[i]) for i in sub_idx]
st_lat = [bn["results"][i]["latency_us"] for i in sub_idx]
p2_lat = [an["results"][i]["latency_us"] for i in sub_idx]

sx = np.arange(len(sub_idx))
ax2.bar(sx - w/2, st_lat, w, color=C_STOCK, label="Stock (SHM)")
ax2.bar(sx + w/2, p2_lat, w, color=C_P2P, label="BAR1 P2P (CUMEM)")
ax2.set_yscale("log")
ax2.set_xticks(sx)
ax2.set_xticklabels(slabs)
ax2.set_xlabel("Payload Size (Decode–Prefill Range)")
ax2.set_ylabel("Latency (µs, log scale)")
ax2.set_title("(b) AllReduce Latency (Lower is Better)")
ax2.set_ylim(15, 550)
ax2.legend(loc="upper left", fontsize=8.5)

for i, (s, p) in enumerate(zip(st_lat, p2_lat)):
    ratio = s / p
    if ratio >= 1.15:
        ax2.text(sx[i], max(s, p) * 1.09, f"{ratio:.2f}× faster", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=C_P2P)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig2_nccl_allreduce.{ext}"), bbox_inches="tight")
plt.close(fig)

# Figure 3
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
b_c1 = 0.5 * (bv["cases"][0]["output_tok_s"] + bv["cases"][1]["output_tok_s"])
a_c1 = 0.5 * (av["cases"][0]["output_tok_s"] + av["cases"][1]["output_tok_s"])
b_c8 = bv["cases"][2]["output_tok_s"]
a_c8 = av["cases"][2]["output_tok_s"]
b_c4 = bv["cases"][3]["total_tok_s"]
a_c4 = av["cases"][3]["total_tok_s"]

panels = [
    (axes[0], "Single-Stream Decode\n(c=1, 512→256)", "Output tok/s", b_c1, a_c1, 75),
    (axes[1], "Batched Decode\n(c=8, 512→256)", "Output tok/s", b_c8, a_c8, 430),
    (axes[2], "Prefill-Heavy\n(c=4, 2048→64)", "Total tok/s", b_c4, a_c4, 4000),
]

for ax, title, ylab, bval, aval, ymax in panels:
    delta = (aval / bval - 1.0) * 100.0
    ax.bar([0, 1], [bval, aval], width=0.52, color=[C_STOCK, C_P2P])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Stock\n(PYNCCL SHM)", "BAR1 P2P\n(CUSTOM+P2P)"], fontsize=8.8)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.set_ylim(0, ymax)
    ax.text(0, bval + ymax*0.02, f"{bval:,.1f}", ha="center", va="bottom", fontsize=9.5, color="#334155")
    ax.text(1, aval + ymax*0.02, f"{aval:,.1f}\n(+{delta:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_P2P)

fig.suptitle("vLLM v0.34.0 Tensor Parallelism (TP=2) — Qwen2.5-14B-Instruct-AWQ on 2× RTX 3060 12GB",
             fontsize=11, fontweight="bold", y=1.03)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig3_vllm_tp2.{ext}"), bbox_inches="tight")
plt.close(fig)

# Figure 4: 28-lane (i7-7820X, x8+x16) vs 44-lane (i9-7900X, x16+x16) Scaling
p16_path = os.path.join(BASE, "results/i9-7900x-x16x16/p2p.json")
if os.path.exists(p16_path):
    xp = load("results/i9-7900x-x16x16/p2p.json")
    xn = load("results/i9-7900x-x16x16/nccl.json")
    xv = load("results/i9-7900x-x16x16/vllm.json")

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]})

    # Panel (a): Inter-GPU bandwidth (GB/s)
    ax = axes[0]
    cats = ["0→1\n128M", "1→0\n128M", "Bidir\n128M×2", "NCCL\n256M"]
    s_bw = [
        bp["unidir_0_to_1"][4]["gbps"],
        bp["unidir_1_to_0"][4]["gbps"],
        bp["bidir"][1]["agg_gbps"],
        bn["results"][-1]["bus_bw_gbps"],
    ]
    a_bw = [
        ap["unidir_0_to_1"][4]["gbps"],
        ap["unidir_1_to_0"][4]["gbps"],
        ap["bidir"][1]["agg_gbps"],
        an["results"][-1]["bus_bw_gbps"],
    ]
    x_bw = [
        xp["unidir_0_to_1"][4]["gbps"],
        xp["unidir_1_to_0"][4]["gbps"],
        xp["bidir"][1]["agg_gbps"],
        xn["results"][-1]["bus_bw_gbps"],
    ]
    xi = np.arange(len(cats))
    bw_w = 0.26
    ax.bar(xi - bw_w, s_bw, bw_w, color=C_STOCK, label="Stock (7820X, x8+x16)")
    ax.bar(xi,        a_bw, bw_w, color=C_P2P,   label="BAR1 P2P (7820X, x8+x16)")
    ax.bar(xi + bw_w, x_bw, bw_w, color=C_P2P2,  label="BAR1 P2P (7900X, x16+x16)")
    for i, (sv, av_, xv_) in enumerate(zip(s_bw, a_bw, x_bw)):
        ax.text(xi[i] - bw_w, sv + 0.18, f"{sv:.1f}", ha="center", va="bottom", fontsize=7.5, color="#334155")
        ax.text(xi[i],        av_ + 0.18, f"{av_:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_P2P)
        ax.text(xi[i] + bw_w, xv_ + 0.18, f"{xv_:.1f}\n({xv_/sv:.2f}×)", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color=C_P2P2)
    ax.set_xticks(xi)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.set_title("(a) Inter-GPU P2P & NCCL Bandwidth")
    ax.set_ylim(0, 14.8)
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, columnspacing=0.9, handlelength=1.4)

    # Panel (b): vLLM Batched Decode c=8
    ax = axes[1]
    x_c8 = xv["cases"][2]["output_tok_s"]
    vals_c8 = [b_c8, a_c8, x_c8]
    ax.bar([0, 1, 2], vals_c8, width=0.58, color=[C_STOCK, C_P2P, C_P2P2])
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Stock\nx8+x16", "P2P\nx8+x16", "P2P\nx16+x16"], fontsize=8.5)
    ax.set_ylabel("Output tok/s")
    ax.set_title("(b) vLLM Batched Decode (c=8)")
    ax.set_ylim(0, 460)
    ax.text(0, b_c8 + 8, f"{b_c8:.1f}", ha="center", va="bottom", fontsize=8.5, color="#334155")
    ax.text(1, a_c8 + 8, f"{a_c8:.1f}\n(+{(a_c8/b_c8-1)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, color=C_P2P)
    ax.text(2, x_c8 + 8, f"{x_c8:.1f}\n(+{(x_c8/b_c8-1)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_P2P2)

    # Panel (c): vLLM Prefill c=4
    ax = axes[2]
    x_c4 = xv["cases"][3]["total_tok_s"]
    vals_c4 = [b_c4, a_c4, x_c4]
    ax.bar([0, 1, 2], vals_c4, width=0.58, color=[C_STOCK, C_P2P, C_P2P2])
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Stock\nx8+x16", "P2P\nx8+x16", "P2P\nx16+x16"], fontsize=8.5)
    ax.set_ylabel("Total tok/s")
    ax.set_title("(c) vLLM Prefill (c=4, 2K→64)")
    ax.set_ylim(0, 4350)
    ax.text(0, b_c4 + 75, f"{b_c4:,.0f}", ha="center", va="bottom", fontsize=8.5, color="#334155")
    ax.text(1, a_c4 + 75, f"{a_c4:,.0f}\n(+{(a_c4/b_c4-1)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, color=C_P2P)
    ax.text(2, x_c4 + 75, f"{x_c4:,.0f}\n(+{(x_c4/b_c4-1)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_P2P2)

    fig.suptitle("PCIe Lane Scaling: 28-Lane i7-7820X (x8+x16) vs. 44-Lane i9-7900X (x16+x16) on 2× RTX 3060 12GB",
                 fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig4_x8_vs_x16_scaling.{ext}"), bbox_inches="tight")
    plt.close(fig)

print("Generated all figures in", OUT)
