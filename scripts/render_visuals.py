#!/usr/bin/env python3
"""Render deterministic, clean SVG and PNG visuals for spark-doctor."""
from __future__ import annotations

import pathlib
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
MEDIA_DIR = ROOT / "docs" / "media"


def render_terminal_demo_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" width="820" height="310" viewBox="0 0 820 310">
  <rect width="820" height="310" rx="8" fill="#18181b"/>
  <circle cx="24" cy="22" r="5" fill="#52525b"/>
  <circle cx="42" cy="22" r="5" fill="#52525b"/>
  <circle cx="60" cy="22" r="5" fill="#52525b"/>
  <text x="84" y="26" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" fill="#a1a1aa">spark-doctor --nodes 3</text>
  <g font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="13">
    <text x="24" y="60" fill="#e4e4e7">$ python3 spark_doctor.py --nodes 3</text>
    <text x="24" y="88" fill="#f4f4f5">spark-doctor (NVIDIA DGX Spark / GB10 preflight)</text>
    <text x="24" y="114" fill="#fbbf24">  [INFO] Unified memory: 91.3 GiB available, but only 19.2 GiB uncached free (53.7 GiB page cache)</text>
    <text x="24" y="138" fill="#f87171">  [WARN] Compiler caches: EPHEMERAL_CONTAINER_TRITON_CACHE (pointed at /tmp)</text>
    <text x="24" y="162" fill="#34d399">  [PASS] Multi-Spark RDMA (3 nodes): 4 uverbs devices, memlock ok</text>
    <text x="24" y="196" fill="#d4d4d8">Recommended fixes:</text>
    <text x="24" y="218" fill="#93c5fd">  - Drop model file page cache without sudo: spark-gpu-lease drop-cache /models/model.gguf</text>
    <text x="24" y="240" fill="#93c5fd">  - Mount a persistent host volume and set -e TRITON_CACHE_DIR=/work/.cache/triton</text>
    <text x="24" y="276" fill="#e4e4e7">Summary: WARNINGS FOUND (1 blocking, 1 advisory)  [0.5 ms]</text>
  </g>
</svg>
"""


def render_speedups_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" width="880" height="440" viewBox="0 0 880 440">
  <rect width="880" height="440" fill="#faf9f6"/>

  <!-- Panel 1: 1, 2, 3 Sparks training time -->
  <text x="36" y="42" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="22" font-weight="700" fill="#18181b">Same training job across one, two, and three DGX Sparks</text>
  <text x="36" y="66" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="13.5" fill="#52525b">49M model, 120 steps including startup (lower is faster)</text>

  <text x="36" y="106" font-family="Inter, system-ui, sans-serif" font-size="15" font-weight="600" fill="#18181b">1 Spark</text>
  <rect x="190" y="88" width="520" height="26" rx="3" fill="#2b6e63"/>
  <text x="722" y="106" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="14" font-weight="600" fill="#18181b">102 s</text>

  <text x="36" y="146" font-family="Inter, system-ui, sans-serif" font-size="15" font-weight="600" fill="#18181b">2 Sparks</text>
  <rect x="190" y="128" width="351" height="26" rx="3" fill="#2b6e63"/>
  <text x="553" y="146" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="14" font-weight="600" fill="#18181b">69 s (-33 s)</text>

  <text x="36" y="186" font-family="Inter, system-ui, sans-serif" font-size="15" font-weight="600" fill="#18181b">3 Sparks</text>
  <rect x="190" y="168" width="269" height="26" rx="3" fill="#2b6e63"/>
  <text x="471" y="186" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="14" font-weight="600" fill="#18181b">53 s (-49 s)</text>

  <line x1="36" y1="224" x2="844" y2="224" stroke="#e4e4e7" stroke-width="1"/>

  <!-- Panel 2: Hidden page-cache stall -->
  <text x="36" y="264" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="22" font-weight="700" fill="#18181b">Hidden Linux page cache cuts 3-Spark speed nearly in half</text>
  <text x="36" y="288" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="13.5" fill="#52525b">Compiled 48M model over ConnectX-7 RDMA (higher is faster; both runs showed 91+ GiB MemAvailable)</text>

  <text x="36" y="330" font-family="Inter, system-ui, sans-serif" font-size="15" font-weight="600" fill="#18181b">Clean memory</text>
  <rect x="190" y="312" width="520" height="26" rx="3" fill="#2b6e63"/>
  <text x="722" y="330" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="14" font-weight="600" fill="#18181b">181.7k tok/s</text>

  <text x="36" y="370" font-family="Inter, system-ui, sans-serif" font-size="15" font-weight="600" fill="#18181b">54 GiB cached</text>
  <rect x="190" y="352" width="276" height="26" rx="3" fill="#a1a1aa"/>
  <text x="478" y="370" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="14" font-weight="600" fill="#18181b">96.4k tok/s (19 GiB MemFree)</text>

  <text x="36" y="416" font-family="Inter, system-ui, sans-serif" font-size="12" fill="#71717a">Source: results/multi_spark_scaling.csv (NVIDIA DGX Spark GB10, ConnectX-7 200GbE RoCEv2)</text>
</svg>
"""


def main() -> int:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    term_svg = MEDIA_DIR / "terminal-demo.svg"
    speed_svg = MEDIA_DIR / "spark-speedups.svg"
    speed_png = MEDIA_DIR / "spark-speedups.png"

    term_svg.write_text(render_terminal_demo_svg(), encoding="utf-8")
    speed_svg.write_text(render_speedups_svg(), encoding="utf-8")

    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        subprocess.run([rsvg, "-z", "2", "-o", str(speed_png), str(speed_svg)], check=True)
    else:
        print("Warning: rsvg-convert not found; skipped PNG render")
    print(f"Rendered visuals in {MEDIA_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
