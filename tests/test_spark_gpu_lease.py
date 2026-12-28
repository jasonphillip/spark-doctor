#!/usr/bin/env python3
"""Tests for atomic GPU reservations, crash recovery, deferred loading, and drop-cache."""
from __future__ import annotations

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
GPU_LEASE = REPO_DIR / "spark_gpu_lease.py"
PYTHON = sys.executable


def _env(tmp_path: Path, fake_mem_gib: float = 115.0) -> dict[str, str]:
    env = dict(os.environ)
    env["SPARK_GPU_LEASE_DIR"] = str(tmp_path / "leases")
    env["SPARK_GPU_LEASE_AUDIT_LOG"] = str(tmp_path / "events.jsonl")
    env["SPARK_GPU_LEASE_FAKE_MEM_AVAIL_GIB"] = str(fake_mem_gib)
    env["SPARK_GPU_LEASE_SYNC_STANDING"] = "0"
    return env


def _run(
    tmp_path: Path,
    args: list[str],
    fake_mem_gib: float = 115.0,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, str(GPU_LEASE), *args],
        capture_output=True,
        text=True,
        env=_env(tmp_path, fake_mem_gib=fake_mem_gib),
        timeout=timeout,
    )


def test_simultaneous_exclusive_starts_only_one_wins(tmp_path: Path) -> None:
    def attempt(idx: int) -> tuple[int, dict]:
        p = _run(
            tmp_path,
            ["acquire", "--holder", f"vllm-racer-{idx}", "--mode", "exclusive", "--gib", "88", "--ttl", "120"],
        )
        return p.returncode, json.loads(p.stdout)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(8)))

    assert sum(1 for r in results if r[0] == 0) == 1
    assert sum(1 for r in results if r[0] == 75) == 7

    st = json.loads(_run(tmp_path, ["status"]).stdout)
    assert len(st["active_leases"]) == 1
    assert st["leased_gib"] == 88.0


def test_simultaneous_shared_starts_account_for_pending_unmaterialized_uma(tmp_path: Path) -> None:
    def attempt(idx: int) -> int:
        p = _run(
            tmp_path,
            ["acquire", "--holder", f"llama-swap:m{idx}", "--mode", "shared", "--gib", "25", "--ttl", "120"],
            fake_mem_gib=73.0,
        )
        return p.returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        codes = list(pool.map(attempt, range(6)))

    assert codes.count(0) == 2
    assert codes.count(75) == 4


def test_warm_idle_lifetime_and_sigterm_cleanup(tmp_path: Path) -> None:
    env = _env(tmp_path)
    marker = tmp_path / "child_alive.pid"
    child_code = (
        f"import pathlib, time, signal, sys, os\n"
        f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\n"
        f"signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        f"time.sleep(60)\n"
    )
    wrap_proc = subprocess.Popen(
        [
            PYTHON,
            str(GPU_LEASE),
            "wrap",
            "--holder",
            "llama-swap:qwen4",
            "--mode",
            "shared",
            "--gib",
            "25",
            "--ttl",
            "9",
            "--",
            PYTHON,
            "-c",
            child_code,
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 5.0
        while not marker.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert marker.exists()
        child_pid = int(marker.read_text().strip())

        time.sleep(0.3)
        st = json.loads(_run(tmp_path, ["status"]).stdout)
        assert len(st["active_leases"]) == 1
        assert st["active_leases"][0]["child_pid"] == child_pid

        wrap_proc.send_signal(signal.SIGTERM)
        assert wrap_proc.wait(timeout=5.0) == 0
        assert not Path(f"/proc/{child_pid}").exists()
        st2 = json.loads(_run(tmp_path, ["status"]).stdout)
        assert st2["active_leases"] == []
    finally:
        if wrap_proc.poll() is None:
            wrap_proc.kill()


def test_sigkill_crash_recovery_reaps_immediately_and_kills_child(tmp_path: Path) -> None:
    env = _env(tmp_path)
    marker = tmp_path / "crashed_child.pid"
    child_code = (
        f"import pathlib, time, os\n"
        f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\n"
        f"time.sleep(120)\n"
    )
    wrap_proc = subprocess.Popen(
        [
            PYTHON,
            str(GPU_LEASE),
            "wrap",
            "--holder",
            "benchmark",
            "--mode",
            "exclusive",
            "--gib",
            "92",
            "--ttl",
            "1800",
            "--",
            PYTHON,
            "-c",
            child_code,
        ],
        env=env,
    )
    deadline = time.time() + 5.0
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert marker.exists()
    child_pid = int(marker.read_text().strip())
    time.sleep(0.2)

    os.kill(wrap_proc.pid, signal.SIGKILL)
    wrap_proc.wait(timeout=5.0)
    time.sleep(0.2)

    assert not Path(f"/proc/{child_pid}").exists()
    p_next = _run(
        tmp_path,
        ["acquire", "--holder", "training", "--mode", "exclusive", "--gib", "95", "--ttl", "60"],
    )
    assert p_next.returncode == 0
    payload = json.loads(p_next.stdout)
    assert payload["ok"] is True
    assert len(payload["reaped_leases"]) == 1


def test_synchronous_and_queued_deferred_automatic_loading(tmp_path: Path) -> None:
    p_blk = _run(
        tmp_path,
        ["acquire", "--holder", "vllm:worker", "--mode", "exclusive", "--gib", "88", "--ttl", "60", "--lease-id", "blk-1"],
    )
    assert p_blk.returncode == 0

    def_marker = tmp_path / "deferred_ran.txt"
    p_def = _run(
        tmp_path,
        [
            "defer",
            "--holder",
            "embedding",
            "--mode",
            "shared",
            "--gib",
            "18",
            "--wrap",
            "--",
            PYTHON,
            "-c",
            f"import pathlib, time; pathlib.Path({str(def_marker)!r}).write_text('loaded'); time.sleep(1.0)",
        ],
    )
    assert p_def.returncode == 0
    assert json.loads(p_def.stdout)["deferred"] is True

    sync_marker = tmp_path / "sync_loaded.txt"
    sync_proc = subprocess.Popen(
        [
            PYTHON,
            str(GPU_LEASE),
            "wrap",
            "--holder",
            "llama-swap:worker",
            "--mode",
            "shared",
            "--gib",
            "23",
            "--wait",
            "6",
            "--",
            PYTHON,
            "-c",
            f"import pathlib; pathlib.Path({str(sync_marker)!r}).write_text('ok')",
        ],
        env=_env(tmp_path),
    )
    time.sleep(0.5)
    assert not def_marker.exists()
    assert not sync_marker.exists()

    p_rel = _run(tmp_path, ["release", "--lease-id", "blk-1"])
    assert p_rel.returncode == 0
    assert len(json.loads(p_rel.stdout)["deferred_launched"]) == 1

    assert sync_proc.wait(timeout=6.0) == 0
    deadline = time.time() + 4.0
    while not def_marker.exists() and time.time() < deadline:
        time.sleep(0.1)
    assert def_marker.exists() and def_marker.read_text() == "loaded"
    assert sync_marker.exists() and sync_marker.read_text() == "ok"


def test_drop_cache_expands_gguf_and_safetensors_shards(tmp_path: Path) -> None:
    s1 = tmp_path / "demo-00001-of-00002.gguf"
    s2 = tmp_path / "demo-00002-of-00002.gguf"
    st = tmp_path / "model-00001-of-00001.safetensors"
    s1.write_bytes(b"a" * 4096)
    s2.write_bytes(b"b" * 4096)
    st.write_bytes(b"c" * 4096)

    p = _run(tmp_path, ["drop-cache", str(s1), str(st)])
    assert p.returncode == 0
    out = json.loads(p.stdout)
    assert out["ok"] is True
    assert out["files_advised"] == 3


def test_fleet_status_defaults_to_local_host(tmp_path: Path) -> None:
    p = _run(tmp_path, ["fleet-status", "--hosts", "localhost"])
    assert p.returncode == 0
    out = json.loads(p.stdout)
    assert "localhost" in out["nodes"]
    assert "active_leases" in out["nodes"]["localhost"]


def test_status_is_strictly_read_only_and_does_not_launch_deferred_jobs(tmp_path: Path) -> None:
    # 1. Running status on a nonexistent lease directory must not create it.
    fresh_dir = tmp_path / "never_created"
    env_fresh = _env(tmp_path)
    env_fresh["SPARK_GPU_LEASE_DIR"] = str(fresh_dir)
    p_fresh = subprocess.run(
        [PYTHON, str(GPU_LEASE), "status"],
        capture_output=True,
        text=True,
        env=env_fresh,
        timeout=15.0,
    )
    assert p_fresh.returncode == 0
    fresh_out = json.loads(p_fresh.stdout)
    assert fresh_out["read_only"] is True
    assert not fresh_dir.exists()

    # 2. Acquire a short-TTL exclusive blocker and queue a deferred job behind it.
    p_blk = _run(
        tmp_path,
        ["acquire", "--holder", "blocker", "--mode", "exclusive", "--gib", "88", "--ttl", "0.25", "--lease-id", "blk-ro"],
    )
    assert p_blk.returncode == 0

    marker = tmp_path / "deferred_should_not_run_on_status.txt"
    p_def = _run(
        tmp_path,
        [
            "defer",
            "--holder",
            "embedding",
            "--mode",
            "shared",
            "--gib",
            "18",
            "--wrap",
            "--",
            PYTHON,
            "-c",
            f"import pathlib; pathlib.Path({str(marker)!r}).write_text('launched')",
        ],
    )
    assert p_def.returncode == 0
    assert json.loads(p_def.stdout)["deferred"] is True

    # Let the blocker TTL expire so the lease is stale and budget is free.
    time.sleep(0.35)
    lease_files_before = sorted((tmp_path / "leases").glob("*.json"))
    deferred_files_before = sorted((tmp_path / "leases" / "deferred").glob("*.json"))
    assert len(lease_files_before) == 1
    assert len(deferred_files_before) == 1

    # 3. status must be strictly read-only: report stale lease + queued job without reaping or launching.
    p_st = _run(tmp_path, ["status"])
    assert p_st.returncode == 0
    st = json.loads(p_st.stdout)
    assert st["read_only"] is True
    assert st["active_leases"] == []
    assert len(st["stale_leases"]) == 1
    assert st["stale_leases"][0]["lease_id"] == "blk-ro"
    assert len(st["deferred_queue"]) == 1
    assert st["deferred_launched_now"] == []
    assert st["reaped_now"] == []
    assert not marker.exists()
    assert sorted((tmp_path / "leases").glob("*.json")) == lease_files_before
    assert sorted((tmp_path / "leases" / "deferred").glob("*.json")) == deferred_files_before

    # 4. Explicit drain-deferred reaps the stale lease and launches the deferred job.
    p_drain = _run(tmp_path, ["drain-deferred"])
    assert p_drain.returncode == 0
    drained = json.loads(p_drain.stdout)
    assert len(drained["launched"]) == 1

    deadline = time.time() + 4.0
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert marker.exists() and marker.read_text() == "launched"
