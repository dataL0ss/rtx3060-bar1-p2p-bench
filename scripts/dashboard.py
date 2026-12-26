#!/usr/bin/env python3
"""Broadcast-grade X-style live telemetry & benchmark HUD for BAR1-P2P + gpu-unlock on 3x RTX 3060."""

import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(os.environ.get("HUD_BASE_DIR", Path(__file__).resolve().parent.parent / "results" / "gpu-unlock-stacked"))
STATE_DIR = BASE_DIR
STATE_DIR.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("DASHBOARD_PORT", "8787"))

GPU_ROLES = {
    0: {"bdf": "0000:17:00.0", "link": "PCIe 3.0 x16", "role": "HEADLESS"},
    1: {"bdf": "0000:65:00.0", "link": "PCIe 3.0 x16", "role": "HEADLESS"},
    2: {"bdf": "0000:b3:00.0", "link": "PCIe 3.0 x8",  "role": "DISPLAY"},
}

TELEMETRY_LOCK = threading.Lock()
TELEMETRY = {
    "ts": 0.0,
    "kernel": "",
    "driver": "",
    "p2p_ok": False,
    "gpu_unlock_active": False,
    "gpu_unlock_count": 0,
    "gpus": [],
    "history": {0: [], 1: [], 2: []},
}


def detect_static_caps():
    kernel = ""
    driver = ""
    p2p_ok = False
    gu_active = False
    gu_count = 0
    try:
        kernel = subprocess.check_output(["uname", "-r"], text=True, timeout=3).strip()
    except Exception:
        pass
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=3
        ).strip().splitlines()[0].strip()
    except Exception:
        pass
    try:
        topo = subprocess.check_output(["nvidia-smi", "topo", "-p2p", "r"], text=True, timeout=4)
        ok_count = topo.count("OK")
        p2p_ok = ok_count >= 6
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["bash", "-c", "journalctl -k -b 2>/dev/null | grep -i 'gpu_unlock' || dmesg 2>/dev/null | grep -i 'gpu_unlock' || true"],
            text=True, timeout=4
        )
        # Look for successful publish/unlocked lines
        lines = [l for l in out.splitlines() if "gpu_unlock" in l.lower()]
        unlocked_lines = [
            l for l in lines
            if any(k in l.lower() for k in ("unlocked", "publish", "speed selector", "flr complete", "done"))
            and "skip" not in l.lower() and "fail" not in l.lower() and "error" not in l.lower()
        ]
        # Also check /proc/cmdline for gpu_unlock.targets
        cmdline = Path("/proc/cmdline").read_text(encoding="utf-8", errors="ignore")
        has_target = "gpu_unlock.targets=" in cmdline
        if has_target and (unlocked_lines or len(lines) >= 3):
            gu_active = True
            bdfs = set()
            for bdf in ("17:00.0", "65:00.0", "b3:00.0"):
                if any(bdf in l.lower() for l in lines):
                    bdfs.add(bdf)
            gu_count = len(bdfs) if bdfs else 3
    except Exception:
        pass
    with TELEMETRY_LOCK:
        TELEMETRY["kernel"] = kernel
        TELEMETRY["driver"] = driver
        TELEMETRY["p2p_ok"] = p2p_ok
        TELEMETRY["gpu_unlock_active"] = gu_active
        TELEMETRY["gpu_unlock_count"] = gu_count


def poll_nvidia():
    detect_static_caps()
    last_caps = time.monotonic()
    while True:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,utilization.memory,clocks.gr,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            )
            gpus = []
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 11:
                    continue
                idx = int(parts[0])
                meta = GPU_ROLES.get(idx, {"bdf": "?", "link": "?", "role": "GPU"})
                g = {
                    "index": idx,
                    "name": parts[1].replace("NVIDIA GeForce ", ""),
                    "sm": float(parts[2]),
                    "mem_util": float(parts[3]),
                    "clk_gr": int(float(parts[4])),
                    "clk_mem": int(float(parts[5])),
                    "pwr": round(float(parts[6]), 1),
                    "pwr_lim": round(float(parts[7]), 0),
                    "temp": int(float(parts[8])),
                    "vram_used": int(float(parts[9])),
                    "vram_total": int(float(parts[10])),
                    **meta,
                }
                gpus.append(g)
            with TELEMETRY_LOCK:
                TELEMETRY["ts"] = time.time()
                TELEMETRY["gpus"] = gpus
                for g in gpus:
                    h = TELEMETRY["history"].setdefault(g["index"], [])
                    h.append({"sm": g["sm"], "pwr": g["pwr"], "clk": g["clk_gr"]})
                    if len(h) > 48:
                        del h[:-48]
        except Exception:
            pass
        if time.monotonic() - last_caps > 20:
            detect_static_caps()
            last_caps = time.monotonic()
        time.sleep(0.35)


def read_json_safe(path: Path):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def build_snapshot():
    with TELEMETRY_LOCK:
        tel = {
            "ts": TELEMETRY["ts"],
            "kernel": TELEMETRY["kernel"],
            "driver": TELEMETRY["driver"],
            "p2p_ok": TELEMETRY["p2p_ok"],
            "gpu_unlock_active": TELEMETRY["gpu_unlock_active"],
            "gpu_unlock_count": TELEMETRY["gpu_unlock_count"],
            "gpus": list(TELEMETRY["gpus"]),
            "history": {str(k): list(v) for k, v in TELEMETRY["history"].items()},
        }
    return {
        "telemetry": tel,
        "live": read_json_safe(STATE_DIR / "live_state.json") or {
            "phase": "idle",
            "stage": 0,
            "stage_label": "READY",
            "started_at": None,
            "logs": ["[hud] Dashboard online. Waiting for benchmark suite..."],
        },
        "before": read_json_safe(STATE_DIR / "before.json"),
        "after": read_json_safe(STATE_DIR / "after.json"),
    }


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3× RTX 3060 · BAR1-P2P × GPU-UNLOCK LIVE TELEMETRY</title>
<style>
  :root {
    --bg: #000000;
    --panel: #0a0d12;
    --panel-2: #0f141c;
    --border: #1e2733;
    --border-hi: #2f3b4a;
    --text: #e7e9ea;
    --muted: #71767b;
    --xblue: #1d9bf0;
    --green: #00e676;
    --amber: #f59e0b;
    --pink: #f91880;
    --purple: #a855f7;
    --cyan: #22d3ee;
    --mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    height: 100vh;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }
  .shell {
    display: grid;
    grid-template-rows: 58px 136px 1fr 164px;
    gap: 10px;
    padding: 10px 14px;
    height: 100vh;
    max-width: 1920px;
    margin: 0 auto;
    background:
      radial-gradient(900px 420px at 14% 0%, rgba(29, 155, 240, 0.11), transparent 60%),
      radial-gradient(800px 420px at 88% 0%, rgba(0, 230, 118, 0.09), transparent 60%),
      var(--bg);
  }

  /* Header */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 16px;
    background: rgba(10, 13, 18, 0.92);
    border: 1px solid var(--border);
    border-radius: 14px;
    backdrop-filter: blur(8px);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .x-mark {
    width: 30px; height: 30px;
    border-radius: 8px;
    background: linear-gradient(135deg, #1d9bf0, #00e676);
    display: grid; place-items: center;
    font-weight: 900; font-size: 16px; color: #000;
    box-shadow: 0 0 18px rgba(29,155,240,0.35);
  }
  .title-main {
    font-size: 16px; font-weight: 800; letter-spacing: -0.02em;
    display: flex; align-items: center; gap: 10px;
  }
  .title-sub {
    font-size: 11.5px; color: var(--muted); font-family: var(--mono);
    margin-top: 1px;
  }
  .live-pill {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11px; font-weight: 800; font-family: var(--mono);
    padding: 3px 9px; border-radius: 999px;
    background: rgba(249, 24, 128, 0.14);
    color: var(--pink); border: 1px solid rgba(249, 24, 128, 0.45);
    letter-spacing: 0.06em;
  }
  .live-dot {
    width: 7px; height: 7px; border-radius: 50%; background: var(--pink);
    animation: pulse 1.2s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.75); }
  }
  .badges {
    display: flex; align-items: center; gap: 8px;
    font-family: var(--mono); font-size: 11.5px;
  }
  .badge {
    padding: 5px 10px; border-radius: 999px;
    border: 1px solid var(--border-hi); background: var(--panel-2);
    display: inline-flex; align-items: center; gap: 6px; font-weight: 700;
  }
  .badge.ok { border-color: rgba(0,230,118,0.5); background: rgba(0,230,118,0.1); color: var(--green); }
  .badge.warn { border-color: rgba(245,158,11,0.5); background: rgba(245,158,11,0.1); color: var(--amber); }
  .badge.blue { border-color: rgba(29,155,240,0.5); background: rgba(29,155,240,0.1); color: var(--xblue); }

  /* GPU Telemetry Strip */
  .gpu-strip {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
  }
  .gpu-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 10px 14px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
  }
  .gpu-card::before {
    content: "";
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--xblue), var(--green));
    opacity: 0.55;
  }
  .gpu-head {
    display: flex; justify-content: space-between; align-items: center;
  }
  .gpu-name {
    font-weight: 800; font-size: 13.5px; display: flex; align-items: center; gap: 8px;
  }
  .tag {
    font-family: var(--mono); font-size: 10px; font-weight: 700;
    padding: 2px 6px; border-radius: 5px;
    background: rgba(29,155,240,0.12); color: var(--xblue);
    border: 1px solid rgba(29,155,240,0.3);
  }
  .tag.disp { background: rgba(168,85,247,0.14); color: var(--purple); border-color: rgba(168,85,247,0.35); }
  .gpu-stats {
    display: grid; grid-template-columns: 1.15fr 1fr 1fr 1.25fr;
    gap: 8px; align-items: end; margin-top: 4px;
  }
  .stat-k { font-size: 10px; color: var(--muted); font-family: var(--mono); text-transform: uppercase; }
  .stat-v { font-size: 16px; font-weight: 800; font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .stat-s { font-size: 10.5px; color: var(--muted); font-family: var(--mono); }
  .gpu-foot {
    display: grid; grid-template-columns: 1fr 124px; gap: 10px; align-items: center; margin-top: 6px;
  }
  .vram-track {
    height: 7px; background: #141a24; border-radius: 999px; overflow: hidden;
    border: 1px solid #1d2633;
  }
  .vram-fill {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, var(--xblue), var(--cyan));
    transition: width 0.3s ease;
  }
  .spark { width: 124px; height: 24px; display: block; }

  /* Center Benchmark Arena */
  .arena {
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    gap: 10px;
    min-height: 0;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 13px 16px;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .card-hdr {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }
  .card-title {
    font-size: 13px; font-weight: 800; letter-spacing: 0.04em;
    text-transform: uppercase; font-family: var(--mono);
    display: flex; align-items: center; gap: 8px;
  }
  .legend {
    display: flex; gap: 12px; font-size: 11px; font-family: var(--mono); color: var(--muted);
  }
  .dot-b, .dot-a {
    display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 5px;
  }
  .dot-b { background: var(--amber); }
  .dot-a { background: var(--green); }

  /* Hero KPI Row inside panels */
  .kpi-row {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 10px;
  }
  .kpi {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 11px;
  }
  .kpi-l { font-size: 10px; font-family: var(--mono); color: var(--muted); text-transform: uppercase; }
  .kpi-n {
    font-size: 21px; font-weight: 900; font-family: var(--mono);
    font-variant-numeric: tabular-nums; margin-top: 2px;
    display: flex; align-items: baseline; gap: 6px;
  }
  .kpi-n .unit { font-size: 11px; color: var(--muted); font-weight: 600; }
  .kpi-d { font-size: 11px; font-family: var(--mono); font-weight: 700; margin-top: 1px; color: var(--green); }

  /* Bar Comparisons */
  .bars {
    display: flex; flex-direction: column; gap: 8px; flex: 1; justify-content: center;
  }
  .mrow {
    display: grid; grid-template-columns: 158px 1fr 118px; gap: 10px; align-items: center;
  }
  .mlabel {
    font-size: 11.5px; font-weight: 700; font-family: var(--mono); color: #cbd5e1;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .mlabel small { color: var(--muted); font-weight: 500; }
  .bar-stack { display: flex; flex-direction: column; gap: 3px; }
  .track {
    height: 11px; background: #131922; border-radius: 4px; overflow: hidden;
    position: relative;
  }
  .fill-b {
    height: 100%; background: linear-gradient(90deg, #b45309, var(--amber));
    border-radius: 4px; transition: width 0.55s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .fill-a {
    height: 100%; background: linear-gradient(90deg, #059669, var(--green));
    border-radius: 4px; transition: width 0.55s cubic-bezier(0.22, 1, 0.36, 1);
    box-shadow: 0 0 12px rgba(0, 230, 118, 0.35);
  }
  .fill-blue {
    height: 100%; background: linear-gradient(90deg, #0284c7, var(--xblue));
    border-radius: 4px; transition: width 0.55s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .mval {
    text-align: right; font-family: var(--mono); font-size: 11.5px;
    font-variant-numeric: tabular-nums; line-height: 1.25;
  }
  .delta-pill {
    display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 10.5px; font-weight: 800;
    background: rgba(0,230,118,0.14); color: var(--green); border: 1px solid rgba(0,230,118,0.35);
  }
  .delta-pill.neutral {
    background: rgba(29,155,240,0.12); color: var(--xblue); border-color: rgba(29,155,240,0.35);
  }

  /* Bottom Pipeline + Console */
  .bottom {
    display: grid;
    grid-template-columns: 390px 1fr;
    gap: 10px;
    min-height: 0;
  }
  .stepper {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 10px 14px; display: flex; flex-direction: column; justify-content: space-between;
  }
  .step-item {
    display: flex; align-items: center; justify-content: space-between;
    font-family: var(--mono); font-size: 11.5px; padding: 3px 8px; border-radius: 6px;
    color: var(--muted);
  }
  .step-item.active {
    background: rgba(29, 155, 240, 0.14); color: var(--text);
    border: 1px solid rgba(29, 155, 240, 0.45); font-weight: 700;
  }
  .step-item.done { color: var(--green); }
  .console {
    background: #05070a; border: 1px solid var(--border); border-radius: 14px;
    padding: 10px 14px; font-family: var(--mono); font-size: 11.5px;
    display: flex; flex-direction: column; min-height: 0;
  }
  .console-hdr {
    display: flex; justify-content: space-between; align-items: center;
    color: var(--muted); font-size: 10.5px; margin-bottom: 6px;
    border-bottom: 1px solid #131922; padding-bottom: 4px;
  }
  .console-body {
    flex: 1; overflow-y: auto; line-height: 1.48; color: #c7d2fe;
    scrollbar-width: none;
  }
  .console-body::-webkit-scrollbar { display: none; }
  .log-line { white-space: pre-wrap; word-break: break-word; }
  .log-line.hi { color: var(--green); font-weight: 700; }
  .log-line.stage { color: var(--xblue); font-weight: 700; }
  .log-line.warn { color: var(--amber); }
</style>
</head>
<body>
<div class="shell">
  <!-- TOP BAR -->
  <header class="topbar">
    <div class="brand">
      <div class="x-mark">⚡</div>
      <div>
        <div class="title-main">
          3× RTX 3060 12GB · BAR1-P2P × GPU-UNLOCK
          <span class="live-pill" id="phasePill"><span class="live-dot"></span><span id="phaseText">LIVE</span></span>
        </div>
        <div class="title-sub" id="sysMeta">i9-7900X · 125 GiB DDR4 · x16 / x16 / x8 · loading telemetry...</div>
      </div>
    </div>
    <div class="badges">
      <span class="badge ok" id="p2pBadge">BAR1-P2P · checking</span>
      <span class="badge warn" id="guBadge">GPU-UNLOCK · checking</span>
      <span class="badge blue" id="pwrBadge">TOTAL PWR · 0 W</span>
    </div>
  </header>

  <!-- 3x GPU TELEMETRY STRIP -->
  <section class="gpu-strip" id="gpuStrip"></section>

  <!-- CENTER BENCHMARK ARENA -->
  <main class="arena">
    <!-- LEFT: TENSOR CORE COMPUTE ARENA -->
    <section class="card">
      <div class="card-hdr">
        <div class="card-title"><span>🔥</span> Tensor Core Compute Arena (8192³ GEMM &amp; SDPA)</div>
        <div class="legend">
          <span><i class="dot-b"></i>BEFORE (P2P only)</span>
          <span><i class="dot-a"></i>AFTER (P2P + gpu-unlock)</span>
        </div>
      </div>
      <div class="kpi-row">
        <div class="kpi">
          <div class="kpi-l">3× BF16 Aggregate</div>
          <div class="kpi-n"><span id="kpiBf16">—</span><span class="unit">TFLOPS</span></div>
          <div class="kpi-d" id="kpiBf16D">awaiting run</div>
        </div>
        <div class="kpi">
          <div class="kpi-l">3× FP16 (FP32 Acc)</div>
          <div class="kpi-n"><span id="kpiFp16">—</span><span class="unit">TFLOPS</span></div>
          <div class="kpi-d" id="kpiFp16D">awaiting run</div>
        </div>
        <div class="kpi">
          <div class="kpi-l">3× SDPA Flash (BF16)</div>
          <div class="kpi-n"><span id="kpiSdpa">—</span><span class="unit">TFLOPS</span></div>
          <div class="kpi-d" id="kpiSdpaD">awaiting run</div>
        </div>
      </div>
      <div class="bars" id="tensorBars"></div>
    </section>

    <!-- RIGHT: MULTI-GPU P2P + NCCL + vLLM QWEN4 ARENA -->
    <section class="card">
      <div class="card-hdr">
        <div class="card-title"><span>🚀</span> Multi-GPU Fabric &amp; Qwen4-35B-A3B (PP=3, MTP K=3)</div>
        <div class="legend">
          <span><i class="dot-b"></i>BEFORE</span>
          <span><i class="dot-a"></i>AFTER</span>
        </div>
      </div>
      <div class="kpi-row">
        <div class="kpi">
          <div class="kpi-l">BAR1-P2P 0↔1</div>
          <div class="kpi-n"><span id="kpiP2p">—</span><span class="unit">GB/s</span></div>
          <div class="kpi-d" id="kpiP2pD">3×3 matrix</div>
        </div>
        <div class="kpi">
          <div class="kpi-l">Qwen4 58K Prefill</div>
          <div class="kpi-n"><span id="kpiPrefill">—</span><span class="unit">tok/s</span></div>
          <div class="kpi-d" id="kpiPrefillD">TTFT comparison</div>
        </div>
        <div class="kpi">
          <div class="kpi-l">Qwen4 Decode (c=1)</div>
          <div class="kpi-n"><span id="kpiDecode">—</span><span class="unit">tok/s</span></div>
          <div class="kpi-d" id="kpiDecodeD">6-prompt median</div>
        </div>
      </div>
      <div class="bars" id="llmBars"></div>
    </section>
  </main>

  <!-- BOTTOM PIPELINE + CONSOLE -->
  <section class="bottom">
    <div class="stepper" id="stepper">
      <div class="step-item" data-s="1"><span>01 · TENSOR GEMM (BF16/FP16/TF32)</span><span class="st">WAIT</span></div>
      <div class="step-item" data-s="2"><span>02 · FLASH / SDPA ATTENTION (BF16)</span><span class="st">WAIT</span></div>
      <div class="step-item" data-s="3"><span>03 · BAR1-P2P 3×3 BANDWIDTH MATRIX</span><span class="st">WAIT</span></div>
      <div class="step-item" data-s="4"><span>04 · NCCL ALLREDUCE (2-GPU &amp; 3-GPU)</span><span class="st">WAIT</span></div>
      <div class="step-item" data-s="5"><span>05 · vLLM QWEN4-35B PREFILL + DECODE</span><span class="st">WAIT</span></div>
    </div>
    <div class="console">
      <div class="console-hdr">
        <span id="consoleStage">LIVE TELEMETRY STREAM</span>
        <span id="elapsedClock">00:00</span>
      </div>
      <div class="console-body" id="consoleBody"></div>
    </div>
  </section>
</div>

<script>
const fmt = (v, d=1) => (v == null || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);

function sparkSvg(hist, color) {
  if (!hist || hist.length < 2) return `<svg class="spark" viewBox="0 0 124 24"></svg>`;
  const pts = hist.map((p, i) => {
    const x = (i / Math.max(hist.length - 1, 1)) * 122 + 1;
    const y = 22 - (Math.min(100, Math.max(0, p.sm)) / 100) * 20;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `<svg class="spark" viewBox="0 0 124 24">
    <polyline fill="none" stroke="${color}" stroke-width="1.8" points="${pts}" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>`;
}

function renderGpus(tel) {
  const el = document.getElementById("gpuStrip");
  const gpus = tel.gpus || [];
  let totPwr = 0;
  el.innerHTML = gpus.map(g => {
    totPwr += g.pwr || 0;
    const vramPct = Math.min(100, (g.vram_used / Math.max(1, g.vram_total)) * 100);
    const isDisp = g.role === "DISPLAY";
    const smColor = g.sm > 70 ? "#00e676" : (g.sm > 15 ? "#1d9bf0" : "#64748b");
    const hist = (tel.history && tel.history[String(g.index)]) || [];
    return `<div class="gpu-card">
      <div class="gpu-head">
        <div class="gpu-name">
          <span>GPU ${g.index} · ${g.name}</span>
          <span class="tag ${isDisp ? 'disp' : ''}">${g.link} · ${g.role}</span>
        </div>
        <span style="font-family:var(--mono);font-size:10.5px;color:var(--muted)">${g.bdf}</span>
      </div>
      <div class="gpu-stats">
        <div>
          <div class="stat-k">SM Util</div>
          <div class="stat-v" style="color:${smColor}">${g.sm.toFixed(0)}%</div>
        </div>
        <div>
          <div class="stat-k">Core / Mem</div>
          <div class="stat-v" style="font-size:14px">${g.clk_gr}<span class="stat-s"> MHz</span></div>
        </div>
        <div>
          <div class="stat-k">Power / Temp</div>
          <div class="stat-v" style="font-size:14px">${g.pwr.toFixed(0)}W <span class="stat-s">${g.temp}°C</span></div>
        </div>
        <div style="text-align:right">
          <div class="stat-k">VRAM</div>
          <div class="stat-v" style="font-size:13.5px">${(g.vram_used/1024).toFixed(2)}<span class="stat-s"> / 12 GiB</span></div>
        </div>
      </div>
      <div class="gpu-foot">
        <div class="vram-track"><div class="vram-fill" style="width:${vramPct.toFixed(1)}%"></div></div>
        ${sparkSvg(hist, smColor)}
      </div>
    </div>`;
  }).join("");
  document.getElementById("pwrBadge").textContent = `3× PWR · ${totPwr.toFixed(0)} W`;
}

function barRow(label, sub, bVal, aVal, maxVal, unit, decimals=1, lowerBetter=false) {
  const maxV = Math.max(maxVal, bVal || 0, aVal || 0, 1);
  const bPct = bVal != null ? Math.min(100, (bVal / maxV) * 100) : 0;
  const aPct = aVal != null ? Math.min(100, (aVal / maxV) * 100) : 0;
  let deltaHtml = "";
  if (bVal != null && aVal != null && bVal > 0) {
    const ratio = lowerBetter ? (bVal / aVal) : (aVal / bVal);
    const pct = (ratio - 1) * 100;
    const sign = pct >= 0 ? "+" : "";
    const cls = Math.abs(pct) < 3 ? "neutral" : "";
    deltaHtml = `<span class="delta-pill ${cls}">${sign}${pct.toFixed(1)}% (${ratio.toFixed(2)}×)</span>`;
  } else if (bVal != null) {
    deltaHtml = `<span style="color:var(--amber);font-size:10.5px">BASELINE</span>`;
  }
  return `<div class="mrow">
    <div class="mlabel">${label}${sub ? ` <small>${sub}</small>` : ""}</div>
    <div class="bar-stack">
      <div class="track"><div class="fill-b" style="width:${bPct.toFixed(1)}%"></div></div>
      <div class="track"><div class="fill-a" style="width:${aPct.toFixed(1)}%"></div></div>
    </div>
    <div class="mval">
      <div><span style="color:var(--amber)">${fmt(bVal, decimals)}</span> → <span style="color:var(--green);font-weight:800">${fmt(aVal, decimals)}</span> <span style="color:var(--muted);font-size:10px">${unit}</span></div>
      <div>${deltaHtml}</div>
    </div>
  </div>`;
}

function getNested(obj, path) {
  let cur = obj;
  for (const k of path) {
    if (!cur || typeof cur !== "object") return null;
    cur = cur[k];
  }
  return cur;
}

function setKpi(id, dId, b, a, dec=1, suffix="") {
  const show = a != null ? a : b;
  document.getElementById(id).textContent = fmt(show, dec);
  const dEl = document.getElementById(dId);
  if (b != null && a != null && b > 0) {
    const pct = ((a / b) - 1) * 100;
    const sign = pct >= 0 ? "+" : "";
    dEl.textContent = `${fmt(b, dec)} → ${fmt(a, dec)} (${sign}${pct.toFixed(1)}% · ${(a/b).toFixed(2)}×)`;
    dEl.style.color = pct >= 3 ? "var(--green)" : "var(--xblue)";
  } else if (b != null) {
    dEl.textContent = `BEFORE locked (${fmt(b, dec)}${suffix})`;
    dEl.style.color = "var(--amber)";
  } else {
    dEl.textContent = "awaiting run";
    dEl.style.color = "var(--muted)";
  }
}

function renderBench(before, after) {
  const B = before || {};
  const A = after || {};

  const bf16B = getNested(B, ["gemm", "bf16_acc32", "agg_tflops"]);
  const bf16A = getNested(A, ["gemm", "bf16_acc32", "agg_tflops"]);
  const fp16B = getNested(B, ["gemm", "fp16_acc32", "agg_tflops"]);
  const fp16A = getNested(A, ["gemm", "fp16_acc32", "agg_tflops"]);
  const tf32B = getNested(B, ["gemm", "tf32", "agg_tflops"]);
  const tf32A = getNested(A, ["gemm", "tf32", "agg_tflops"]);
  const fp16_16B = getNested(B, ["gemm", "fp16_acc16", "agg_tflops"]);
  const fp16_16A = getNested(A, ["gemm", "fp16_acc16", "agg_tflops"]);
  const sdpaB = getNested(B, ["sdpa", "agg_tflops"]);
  const sdpaA = getNested(A, ["sdpa", "agg_tflops"]);

  const bf16G0B = getNested(B, ["gemm", "bf16_acc32", "per_gpu", "0"]);
  const bf16G0A = getNested(A, ["gemm", "bf16_acc32", "per_gpu", "0"]);
  const bf16G1B = getNested(B, ["gemm", "bf16_acc32", "per_gpu", "1"]);
  const bf16G1A = getNested(A, ["gemm", "bf16_acc32", "per_gpu", "1"]);
  const bf16G2B = getNested(B, ["gemm", "bf16_acc32", "per_gpu", "2"]);
  const bf16G2A = getNested(A, ["gemm", "bf16_acc32", "per_gpu", "2"]);

  setKpi("kpiBf16", "kpiBf16D", bf16B, bf16A, 1, " TF");
  setKpi("kpiFp16", "kpiFp16D", fp16B, fp16A, 1, " TF");
  setKpi("kpiSdpa", "kpiSdpaD", sdpaB, sdpaA, 1, " TF");

  document.getElementById("tensorBars").innerHTML = [
    barRow("BF16 Acc32", "3× AGG", bf16B, bf16A, 165, "TF"),
    barRow("FP16 Acc32", "3× AGG", fp16B, fp16A, 165, "TF"),
    barRow("TF32 Tensor", "3× AGG", tf32B, tf32A, 85, "TF"),
    barRow("SDPA BF16", "3× AGG", sdpaB, sdpaA, 165, "TF"),
    barRow("FP16 Acc16", "ctrl", fp16_16B, fp16_16A, 165, "TF"),
    barRow("BF16 Per-Card", "G0/G1/G2", bf16G0B, bf16G0A, 58, "TF"),
  ].join("");

  const p2pB = getNested(B, ["p2p", "uni_01_gbs"]);
  const p2pA = getNested(A, ["p2p", "uni_01_gbs"]);
  const nccl2B = getNested(B, ["nccl", "gpu01_busbw"]);
  const nccl2A = getNested(A, ["nccl", "gpu01_busbw"]);
  const nccl3B = getNested(B, ["nccl", "gpu012_busbw"]);
  const nccl3A = getNested(A, ["nccl", "gpu012_busbw"]);
  const pf4B = getNested(B, ["vllm", "prefill_4k_tps"]);
  const pf4A = getNested(A, ["vllm", "prefill_4k_tps"]);
  const pf16B = getNested(B, ["vllm", "prefill_16k_tps"]);
  const pf16A = getNested(A, ["vllm", "prefill_16k_tps"]);
  const pf32B = getNested(B, ["vllm", "prefill_32k_tps"]);
  const pf32A = getNested(A, ["vllm", "prefill_32k_tps"]);
  const pf58B = getNested(B, ["vllm", "prefill_58k_tps"]);
  const pf58A = getNested(A, ["vllm", "prefill_58k_tps"]);
  const decB = getNested(B, ["vllm", "decode_c1_med"]);
  const decA = getNested(A, ["vllm", "decode_c1_med"]);

  setKpi("kpiP2p", "kpiP2pD", p2pB, p2pA, 2, " GB/s");
  setKpi("kpiPrefill", "kpiPrefillD", pf58B, pf58A, 0, " t/s");
  setKpi("kpiDecode", "kpiDecodeD", decB, decA, 1, " t/s");

  document.getElementById("llmBars").innerHTML = [
    barRow("BAR1-P2P 0↔1", "512M", p2pB, p2pA, 12, "GB/s", 2),
    barRow("NCCL AllRed", "0,1 x16", nccl2B, nccl2A, 12, "GB/s", 2),
    barRow("Qwen4 Prefill", "16K", pf16B, pf16A, 9000, "t/s", 0),
    barRow("Qwen4 Prefill", "32K", pf32B, pf32A, 9000, "t/s", 0),
    barRow("Qwen4 Prefill", "58K", pf58B, pf58A, 9000, "t/s", 0),
    barRow("Qwen4 Decode", "c=1 med", decB, decA, 210, "t/s", 1),
  ].join("");
}

function renderLive(tel, live) {
  document.getElementById("sysMeta").textContent =
    `i9-7900X · 125 GiB DDR4 · Kernel ${tel.kernel || '?'} · NVIDIA Open ${tel.driver || '?'}`;

  const p2pB = document.getElementById("p2pBadge");
  p2pB.textContent = tel.p2p_ok ? "BAR1-P2P · 3×3 OK" : "BAR1-P2P · OFF";
  p2pB.className = "badge " + (tel.p2p_ok ? "ok" : "warn");

  const guB = document.getElementById("guBadge");
  guB.textContent = tel.gpu_unlock_active
    ? `GPU-UNLOCK · ${tel.gpu_unlock_count}× ACTIVE`
    : "GPU-UNLOCK · LOCKED (BASELINE)";
  guB.className = "badge " + (tel.gpu_unlock_active ? "ok" : "warn");

  const phase = (live.phase || "idle").toUpperCase();
  document.getElementById("phaseText").textContent =
    phase === "IDLE" ? "STANDBY" : `LIVE · ${phase}`;

  const st = live.stage || 0;
  document.querySelectorAll(".step-item").forEach(el => {
    const n = Number(el.dataset.s);
    el.classList.remove("active", "done");
    const stEl = el.querySelector(".st");
    if (st > n || (phase === "DONE" && st >= n)) {
      el.classList.add("done"); stEl.textContent = "DONE";
    } else if (st === n && phase !== "IDLE" && phase !== "DONE") {
      el.classList.add("active"); stEl.textContent = "RUNNING";
    } else {
      stEl.textContent = "WAIT";
    }
  });

  document.getElementById("consoleStage").textContent =
    `LIVE STREAM · ${live.stage_label || 'READY'}`;
  if (live.started_at) {
    const sec = Math.max(0, Math.floor(Date.now() / 1000 - live.started_at));
    const m = String(Math.floor(sec / 60)).padStart(2, "0");
    const s = String(sec % 60).padStart(2, "0");
    document.getElementById("elapsedClock").textContent = `${m}:${s}`;
  }

  const body = document.getElementById("consoleBody");
  const logs = live.logs || [];
  body.innerHTML = logs.slice(-24).map(line => {
    let cls = "log-line";
    if (line.includes("[STAGE")) cls += " stage";
    else if (line.includes("GAIN") || line.includes("PASS") || line.includes("COMPLETE")) cls += " hi";
    else if (line.includes("WARN") || line.includes("ERR")) cls += " warn";
    return `<div class="${cls}">${line.replace(/</g, "&lt;")}</div>`;
  }).join("");
  body.scrollTop = body.scrollHeight;
}

const es = new EventSource("/events");
es.onmessage = (ev) => {
  try {
    const data = JSON.parse(ev.data);
    renderGpus(data.telemetry);
    renderLive(data.telemetry, data.live);
    renderBench(data.before, data.after);
  } catch (e) {}
};
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/state":
            body = json.dumps(build_snapshot()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    payload = f"data: {json.dumps(build_snapshot())}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
                    time.sleep(0.35)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_response(404)
            self.end_headers()


def main():
    t = threading.Thread(target=poll_nvidia, daemon=True)
    t.start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Live HUD listening on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
