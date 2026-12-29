#!/usr/bin/env python3
"""Verify README summary figures match results/*.csv and rebuild_tables.py --check passes."""
from __future__ import annotations

import csv
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_results_markdown_matches_csvs() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "rebuild_tables.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_readme_numbers_match_csv_sources() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    with (ROOT / "results" / "single_spark_ablation.csv").open(encoding="utf-8") as fh:
        single = {r["arm"]: r for r in csv.DictReader(fh)}
    assert str(round(float(single["arm1_eager_py"]["mean_train_sec"]))) in readme
    assert str(round(float(single["arm3_compiled_default"]["mean_train_sec"]))) in readme

    with (ROOT / "results" / "multi_spark_scaling.csv").open(encoding="utf-8") as fh:
        multi = list(csv.DictReader(fh))
    assert any(round(float(r["wall_sec_incl_startup"])) == 102 for r in multi if r["wall_sec_incl_startup"])
    assert any(round(float(r["wall_sec_incl_startup"])) == 69 for r in multi if r["wall_sec_incl_startup"])
    assert any(round(float(r["wall_sec_incl_startup"])) == 53 for r in multi if r["wall_sec_incl_startup"])
    assert "102s" in readme and "69s" in readme and "53s" in readme
    assert "182k" in readme and "96k" in readme and "72%" in readme

    clean_48m = next(
        int(r["steady_tok_s"]) for r in multi if r["uma_state"] == "clean_memfree_79gib"
    )
    cached_48m = next(
        int(r["steady_tok_s"]) for r in multi if r["uma_state"].startswith("page_cache_reclaim")
    )
    pct_drop = round((clean_48m - cached_48m) / clean_48m * 100)
    assert f"{pct_drop}%" in readme

    with (ROOT / "results" / "uma_vllm_headroom.csv").open(encoding="utf-8") as fh:
        uma = list(csv.DictReader(fh))
    kv_72 = [
        int(r["kv_cache_tokens"])
        for r in uma
        if r["gpu_memory_utilization"] == "0.72" and r.get("kv_cache_tokens")
    ]
    assert f"{min(kv_72) / 1e6:.2f}M" in readme
    assert f"{max(kv_72) / 1e6:.2f}M" in readme

    with (ROOT / "results" / "cublaslt_nvfp4_gemm.csv").open(encoding="utf-8") as fh:
        cublaslt = list(csv.DictReader(fh))
    assert len(cublaslt) == 7
    wide_rows = [r for r in cublaslt if r["case_role"] == "wide_k"]
    ctrl_rows = [r for r in cublaslt if r["case_role"] == "tall_m_control"]
    assert len(wide_rows) == 6
    assert len(ctrl_rows) == 1

    for r in cublaslt:
        flops = 2.0 * int(r["m"]) * int(r["n"]) * int(r["k"])
        for ms_col, tf_col in (
            ("v13_1_1_3_top1_p50_ms", "v13_1_1_3_top1_tflops"),
            ("v13_1_1_3_alt_p50_ms", "v13_1_1_3_alt_tflops"),
            ("v13_8_1_7_top1_p50_ms", "v13_8_1_7_top1_tflops"),
            ("v13_8_1_7_best_p50_ms", "v13_8_1_7_best_tflops"),
        ):
            calc_tf = flops / (float(r[ms_col]) * 1e9)
            assert abs(calc_tf - float(r[tf_col])) <= 0.06, (r, ms_col, calc_tf)
        ratio_131 = float(r["v13_1_1_3_top1_p50_ms"]) / float(r["v13_1_1_3_alt_p50_ms"])
        assert abs(ratio_131 - float(r["v13_1_1_3_alt_vs_top1_x"])) <= 0.01
        ratio_138 = float(r["v13_8_1_7_top1_p50_ms"]) / float(r["v13_8_1_7_best_p50_ms"])
        assert abs(ratio_138 - float(r["v13_8_1_7_best_vs_top1_x"])) <= 0.01

    c131_h0_tf = [float(r["v13_1_1_3_top1_tflops"]) for r in wide_rows]
    c131_alt_tf = [float(r["v13_1_1_3_alt_tflops"]) for r in wide_rows]
    c131_ratios = [float(r["v13_1_1_3_alt_vs_top1_x"]) for r in wide_rows]
    c138_h0_tf = [float(r["v13_8_1_7_top1_tflops"]) for r in wide_rows]
    c138_best_tf = [float(r["v13_8_1_7_best_tflops"]) for r in wide_rows]

    assert f"{min(c131_h0_tf):.2f}" in readme and f"{max(c131_h0_tf):.2f}" in readme
    assert f"{min(c131_alt_tf):.2f}" in readme and f"{max(c131_alt_tf):.2f}" in readme
    assert f"{min(c131_ratios):.2f}x" in readme and f"{max(c131_ratios):.2f}x" in readme
    assert f"{min(c138_h0_tf):.2f}" in readme and f"{max(c138_h0_tf):.2f}" in readme
    assert f"{max(c138_best_tf):.2f}" in readme
    max_rel_row = max(
        wide_rows,
        key=lambda r: float(r["v13_8_1_7_top1_p50_ms"]) / float(r["v13_8_1_7_best_p50_ms"]),
    )
    max_abs_row = max(wide_rows, key=lambda r: float(r["v13_8_1_7_best_tflops"]))
    assert (max_rel_row["m"], max_rel_row["k"]) != (max_abs_row["m"], max_abs_row["k"])
    assert max_rel_row["v13_8_1_7_best_tflops"] in readme
    assert max_abs_row["v13_8_1_7_best_tflops"] in readme
    assert ctrl_rows[0]["v13_1_1_3_alt_splitk"] == "-2"
    assert f"{float(ctrl_rows[0]['v13_1_1_3_alt_vs_top1_x']):.2f}x" in readme
    assert "13.1.1.3" in readme and "13.8.1.7" in readme


def test_local_markdown_links_resolve() -> None:
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for md_rel in ("README.md", "results/README.md", "docs/recipes-1-2-3-sparks.md", "AGENTS.md"):
        md_path = ROOT / md_rel
        text = md_path.read_text(encoding="utf-8")
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_file = target.split("#", 1)[0]
            if not rel_file:
                continue
            resolved = (md_path.parent / rel_file).resolve()
            assert resolved.exists(), f"Broken local link {target} in {md_rel}"
