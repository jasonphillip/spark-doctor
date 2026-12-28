#!/usr/bin/env python3
"""Rebuild results/README.md from results/*.csv (and verify with --check)."""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS_DIR / name).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build_markdown() -> str:
    single = _read_csv("single_spark_ablation.csv")
    multi = _read_csv("multi_spark_scaling.csv")
    uma = _read_csv("uma_vllm_headroom.csv")
    doc = _read_csv("doctor_benchmark.csv")

    defects = [r for r in doc if r["is_defect"] == "true"]
    caught = sum(1 for r in defects if r["doctor_flagged"] == "true")
    naive_caught = sum(1 for r in defects if r["naive_flagged"] == "true")

    lines = [
        "# Measured results",
        "",
        "Generated from the CSV files in this folder by `python3 scripts/rebuild_tables.py`.",
        "",
        "## Single-Spark PyTorch training (26 Python repositories, 3 seeds)",
        "",
        "| Arm | Stack | Attention | Steps | Mean train time (s) | Steady tok/s | Speedup | Unseen test BPB |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in single:
        lines.append(
            f"| {r['arm']} | {r['kernel_stack']} | {r['attention_mode']} | {r['steps']} | "
            f"{r['mean_train_sec']} | {int(r['steady_tok_s']):,} | {r['speedup_vs_arm1']}x | {r['unseen_test_bpb']} |"
        )

    lines.extend([
        "",
        "## Multi-Spark scaling and unified-memory page-cache slowdown",
        "",
        "| Study | Params (M) | Sparks | Memory state | Wall time incl. startup (s) | Steady tok/s | Speedup |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ])
    for r in multi:
        wall = r["wall_sec_incl_startup"] if r["wall_sec_incl_startup"] not in ("", "0.0") else "-"
        tok = f"{int(r['steady_tok_s']):,}" if r["steady_tok_s"] else "-"
        lines.append(
            f"| {r['study']} | {r['model_params_m']} | {r['nodes']} | {r['uma_state']} | "
            f"{wall} | {tok} | {r['speedup_vs_1node']}x |"
        )

    lines.extend([
        "",
        "## Unified-memory vLLM headroom (0.78 vs 0.72) and thinking-token budgets (Dec 2026)",
        "",
        "| Model | Engine | Mem cap | Mode | NV_ERR_NO_MEMORY | MemAvailable floor (GiB) | KV cache tokens | Passed | Single tok/s | 4x tok/s |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in uma:
        four = r["four_stream_tok_s"] or "-"
        kv = f"{int(r['kv_cache_tokens']):,}" if r.get("kv_cache_tokens") else "-"
        lines.append(
            f"| {r['model']} | {r['engine']} | {r['gpu_memory_utilization']} | {r['mode']} | "
            f"{r['nv_err_no_memory']} | {r['mem_available_floor_gib']} | {kv} | {r['tasks_passed']} | "
            f"{r['single_p50_tok_s']} | {four} |"
        )

    lines.extend([
        "",
        "## Preflight doctor benchmark (12 cases)",
        "",
        f"Real defects caught: `spark-doctor` caught {caught}/{len(defects)} vs naive `MemAvailable` check {naive_caught}/{len(defects)}.",
        "",
        "| Case | Defect | Naive check | spark-doctor | Category |",
        "| --- | --- | --- | --- | --- |",
    ])
    for r in doc:
        lines.append(
            f"| {r['case_name']} | {r['is_defect']} | {r['naive_flagged']} | {r['doctor_flagged']} | {r['category']} |"
        )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rebuild or verify results/README.md from CSV files.")
    ap.add_argument("--check", action="store_true", help="Exit 1 if results/README.md differs from generated output.")
    args = ap.parse_args(argv)

    out_path = RESULTS_DIR / "README.md"
    content = build_markdown()
    if args.check:
        if not out_path.exists() or out_path.read_text(encoding="utf-8") != content:
            print("results/README.md is out of date. Run: python3 scripts/rebuild_tables.py", file=sys.stderr)
            return 1
        print("results/README.md is up to date.")
        return 0

    out_path.write_text(content, encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
