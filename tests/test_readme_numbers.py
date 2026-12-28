#!/usr/bin/env python3
"""Verify README summary figures match results/*.csv and rebuild_tables.py --check passes."""
from __future__ import annotations

import csv
import pathlib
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
