#!/usr/bin/env python3
"""spark_gpu_lease.py - Atomic unified-memory GPU lease manager & no-sudo page-cache dropper.

Zero-daemon, pure Python 3.9+ stdlib reservation manager for single-node and
multi-node NVIDIA DGX Spark (128 GB unified memory) systems sharing memory
across vLLM, llama.cpp, llama-swap, embeddings, and PyTorch training.

Key guarantees:
  1. Atomic admission serialized by kernel `fcntl.flock`. Accounts for pending
     (not-yet-materialized) RSS of cold-starting jobs without double-counting
     already-loaded warm models.
  2. Full lifetime coverage in `wrap` mode: puts the child in its own process
     group with Linux `PR_SET_PDEATHSIG(SIGKILL)`, forwards SIGTERM/SIGINT,
     waits for the engine to exit before releasing the lease, and drops the
     kernel flock in 0 ms on `SIGKILL -9`.
  3. Crash recovery: reaps dead/recycled PIDs (via `/proc/<pid>/stat` field 22
     starttime), dropped flocks, stopped Docker containers, inactive systemd
     units, changed boot_id, and expired TTLs.
  4. No-sudo model page-cache cleanup (`drop-cache` subcommand and automatic
     hook inside `wrap`): calls `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`
     on `.gguf` and `.safetensors` shards without wiping unrelated OS caches.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

TOTAL_USABLE_UMA_GIB = float(os.environ.get("SPARK_GPU_LEASE_TOTAL_GIB", "108.0"))
OS_SAFETY_FLOOR_GIB = float(os.environ.get("SPARK_GPU_LEASE_FLOOR_GIB", "13.0"))
PAGE_SIZE_BYTES = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096

DEFAULT_PRIORITIES = {
    "embedding": 100,
    "reranker": 100,
    "llama-swap": 80,
    "vllm": 70,
    "training": 60,
    "batch": 30,
    "benchmark": 20,
}


def _base_holder(holder: str) -> str:
    return holder.split(":", 1)[0].strip()


def resolve_priority(holder: str, explicit: int | None) -> int:
    if explicit is not None:
        return int(explicit)
    if holder in DEFAULT_PRIORITIES:
        return DEFAULT_PRIORITIES[holder]
    return DEFAULT_PRIORITIES.get(_base_holder(holder), 50)


def lease_dir() -> Path:
    override = os.environ.get("SPARK_GPU_LEASE_DIR")
    if override:
        return Path(override)
    uid = os.getuid()
    run_dir = Path(f"/run/user/{uid}")
    if run_dir.exists() and os.access(run_dir, os.W_OK):
        return run_dir / "spark-gpu-leases"
    return Path(f"/tmp/spark-gpu-leases-{uid}")


def deferred_dir(d: Path | None = None) -> Path:
    base = d or lease_dir()
    p = base / "deferred"
    p.mkdir(parents=True, exist_ok=True)
    return p


def audit_log_path() -> Path:
    override = os.environ.get("SPARK_GPU_LEASE_AUDIT_LOG")
    if override:
        return Path(override)
    return Path.home() / ".local/state/spark-gpu-leases/events.jsonl"


def load_protected_unit_specs() -> tuple[dict[str, Any], ...]:
    """Load optional protected systemd services from SPARK_GPU_LEASE_PROTECTED_CONFIG."""
    cfg_env = os.environ.get("SPARK_GPU_LEASE_PROTECTED_CONFIG")
    cfg_path = Path(cfg_env) if cfg_env else (Path.home() / ".config/spark-doctor/protected-services.json")
    if not cfg_path.exists():
        return ()
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return tuple(x for x in raw if isinstance(x, dict) and x.get("unit") and x.get("holder"))
    except Exception:
        pass
    return ()


def log_event(event: str, details: dict[str, Any]) -> None:
    try:
        p = audit_log_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
            "host": socket.gethostname(),
            "event": event,
            **details,
        }
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except Exception:
        pass


def get_boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except Exception:
        return "unknown"


def get_proc_starttime_ticks(pid: int) -> int | None:
    """Read field 22 (starttime in clock ticks since boot) from /proc/<pid>/stat."""
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return None
    try:
        raw = stat_path.read_text(encoding="utf-8")
        rparen = raw.rfind(")")
        if rparen == -1:
            return None
        fields_after_comm = raw[rparen + 2 :].split()
        return int(fields_after_comm[19])
    except Exception:
        return None


def _build_children_map() -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    proc_root = Path("/proc")
    if not proc_root.exists():
        return children
    for entry in proc_root.iterdir():
        name = entry.name
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            raw = (entry / "stat").read_text(encoding="utf-8")
            rparen = raw.rfind(")")
            if rparen == -1:
                continue
            ppid = int(raw[rparen + 2 :].split()[1])
            children.setdefault(ppid, []).append(pid)
        except Exception:
            continue
    return children


def _pid_rss_bytes(pid: int) -> int:
    try:
        parts = Path(f"/proc/{pid}/statm").read_text(encoding="utf-8").split()
        return int(parts[1]) * PAGE_SIZE_BYTES
    except Exception:
        return 0


def proc_tree_rss_gib(root_pid: int, children_map: dict[int, list[int]] | None = None) -> float:
    if root_pid <= 0 or not Path(f"/proc/{root_pid}").exists():
        return 0.0
    cmap = children_map if children_map is not None else _build_children_map()
    seen: set[int] = set()
    stack = [root_pid]
    total_bytes = 0
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_bytes += _pid_rss_bytes(cur)
        stack.extend(cmap.get(cur, ()))
    return round(total_bytes / (1024.0**3), 3)


def unit_main_pid(unit: str, scope: str = "user") -> int | None:
    cmd = (
        ["systemctl", "--user", "show", "-p", "MainPID", "--value", unit]
        if scope == "user"
        else ["systemctl", "show", "-p", "MainPID", "--value", unit]
    )
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0, env=env)
        if p.returncode == 0 and p.stdout.strip().isdigit():
            val = int(p.stdout.strip())
            return val if val > 0 else None
    except Exception:
        pass
    return None


def container_main_pid(name: str) -> int | None:
    try:
        p = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}|{{.State.Pid}}", name],
            capture_output=True,
            text=True,
            timeout=4.0,
        )
        if p.returncode == 0:
            parts = p.stdout.strip().split("|")
            if len(parts) == 2 and parts[0] == "true" and parts[1].isdigit():
                pid = int(parts[1])
                return pid if pid > 0 else None
    except Exception:
        pass
    return None


def is_container_running(name: str) -> bool:
    return container_main_pid(name) is not None


def is_unit_active(unit: str, scope: str = "user") -> bool:
    cmd = ["systemctl", "--user", "is-active", unit] if scope == "user" else ["systemctl", "is-active", unit]
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=4.0, env=env)
        return p.returncode == 0 and p.stdout.strip() == "active"
    except Exception:
        return False


def read_mem_snapshot_gib() -> dict[str, float]:
    out = {"mem_available_gib": TOTAL_USABLE_UMA_GIB, "mem_free_gib": TOTAL_USABLE_UMA_GIB, "cached_gib": 0.0}
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                out["mem_available_gib"] = round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
            elif ln.startswith("MemFree:"):
                out["mem_free_gib"] = round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
            elif ln.startswith("Cached:"):
                out["cached_gib"] = round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return out


def read_mem_available_gib() -> float:
    override = os.environ.get("SPARK_GPU_LEASE_FAKE_MEM_AVAIL_GIB")
    if override:
        try:
            return float(override)
        except ValueError:
            pass
    return read_mem_snapshot_gib()["mem_available_gib"]


def estimate_lease_materialized_gib(lease: dict[str, Any], cmap: dict[int, list[int]]) -> float:
    pids: set[int] = set()
    for k in ("child_pid", "anchor_pid"):
        v = lease.get(k)
        if isinstance(v, int) and v > 0:
            pids.add(v)
    if not pids and lease.get("container_name"):
        cpid = container_main_pid(str(lease["container_name"]))
        if cpid:
            pids.add(cpid)
    if not pids and lease.get("systemd_unit"):
        upid = unit_main_pid(str(lease["systemd_unit"]), str(lease.get("systemd_scope") or "user"))
        if upid:
            pids.add(upid)
    if not pids:
        return 0.0
    if lease.get("anchor_pid") in pids:
        return proc_tree_rss_gib(int(lease["anchor_pid"]), cmap)
    return round(sum(proc_tree_rss_gib(p, cmap) for p in pids), 3)


@contextmanager
def global_mutex():
    d = lease_dir()
    d.mkdir(parents=True, exist_ok=True)
    lock_file = d / ".mutex"
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield d
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def check_lease_dead_reason(lease: dict[str, Any], d: Path) -> str | None:
    now = time.time()
    if lease.get("boot_id") and lease["boot_id"] != get_boot_id():
        return "boot_id_changed"
    exp = float(lease.get("ttl_expires_at") or 0.0)
    if exp > 0 and now > exp:
        return "ttl_expired"

    lid = lease.get("lease_id", "")
    flock_path = d / f"{lid}.flock"
    if lease.get("use_flock"):
        if not flock_path.exists():
            return "flock_file_missing"
        try:
            with flock_path.open("r", encoding="utf-8") as fh:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    return "flock_holder_exited"
                except BlockingIOError:
                    pass
        except FileNotFoundError:
            return "flock_file_missing"
        except Exception:
            pass

    pid = lease.get("anchor_pid")
    expected_ticks = lease.get("proc_starttime_ticks")
    if pid is not None:
        cur_ticks = get_proc_starttime_ticks(int(pid))
        if cur_ticks is None:
            return f"pid_{pid}_dead"
        if expected_ticks is not None and cur_ticks != int(expected_ticks):
            return f"pid_{pid}_recycled"

    cpid = lease.get("child_pid")
    expected_cticks = lease.get("child_starttime_ticks")
    if cpid is not None and lease.get("require_child_alive", False):
        cur_cticks = get_proc_starttime_ticks(int(cpid))
        if cur_cticks is None:
            return f"child_pid_{cpid}_dead"
        if expected_cticks is not None and cur_cticks != int(expected_cticks):
            return f"child_pid_{cpid}_recycled"

    cname = lease.get("container_name")
    if cname and lease.get("require_container_alive", False):
        if not is_container_running(cname):
            return f"container_{cname}_not_running"

    unit = lease.get("systemd_unit")
    if unit:
        scope = lease.get("systemd_scope", "user")
        if not is_unit_active(unit, scope):
            return f"unit_{unit}_inactive"

    return None


def _should_sync_passive() -> bool:
    if os.environ.get("SPARK_GPU_LEASE_SYNC_STANDING") == "0":
        return False
    if os.environ.get("SPARK_GPU_LEASE_SYNC_STANDING") == "1":
        return True
    return "SPARK_GPU_LEASE_DIR" not in os.environ


def sync_passive_services_locked(d: Path, active: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not _should_sync_passive():
        return active
    specs = load_protected_unit_specs()
    if not specs:
        return active

    covered_units = {str(x.get("systemd_unit") or "") for x in active}
    covered_holders = {_base_holder(str(x.get("holder") or "")) for x in active}
    now = time.time()
    boot = get_boot_id()

    for spec in specs:
        unit = str(spec["unit"])
        holder = str(spec["holder"])
        if unit in covered_units or holder in covered_holders:
            continue
        scopes = tuple(spec.get("scopes") or ("user", "system"))
        matched_scope: str | None = None
        for sc in scopes:
            if is_unit_active(unit, str(sc)):
                matched_scope = str(sc)
                break
        if matched_scope:
            lid = str(spec.get("lease_id") or f"standing-{holder}")
            lease_obj = {
                "lease_id": lid,
                "holder": holder,
                "mode": str(spec.get("mode") or "shared"),
                "reserved_gib": float(spec.get("reserved_gib") or 12.0),
                "priority": int(spec.get("priority") or resolve_priority(holder, None)),
                "boot_id": boot,
                "anchor_pid": None,
                "proc_starttime_ticks": None,
                "container_name": None,
                "require_container_alive": False,
                "systemd_unit": unit,
                "systemd_scope": matched_scope,
                "use_flock": False,
                "passive_auto": True,
                "acquired_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
                "acquired_epoch": round(now, 3),
                "ttl_s": 0.0,
                "ttl_expires_at": 0.0,
            }
            (d / f"{lid}.json").write_text(json.dumps(lease_obj, indent=2) + "\n", encoding="utf-8")
            active.append(lease_obj)

    return active


def reap_stale_leases_locked(d: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    active: list[dict[str, Any]] = []
    reaped: list[dict[str, Any]] = []
    for jf in sorted(d.glob("*.json")):
        try:
            lease = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            jf.unlink(missing_ok=True)
            continue
        reason = check_lease_dead_reason(lease, d)
        if reason is not None:
            jf.unlink(missing_ok=True)
            (d / f"{lease.get('lease_id', '')}.flock").unlink(missing_ok=True)
            reaped.append({**lease, "reap_reason": reason})
            log_event(
                "lease_reaped",
                {"lease_id": lease.get("lease_id"), "holder": lease.get("holder"), "reason": reason},
            )
        else:
            active.append(lease)
    active = sync_passive_services_locked(d, active)
    return active, reaped


def _extract_llama_server_port(pid: int) -> int | None:
    cmap = _build_children_map()
    stack = [pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        try:
            raw = Path(f"/proc/{cur}/cmdline").read_bytes().decode("utf-8", errors="replace")
            tokens = [t for t in raw.split("\x00") if t]
            if any("llama-server" in t for t in tokens):
                for idx, tok in enumerate(tokens):
                    if tok == "--port" and idx + 1 < len(tokens) and tokens[idx + 1].isdigit():
                        return int(tokens[idx + 1])
        except Exception:
            pass
        stack.extend(cmap.get(cur, ()))
    return None


def _is_engine_already_materialized(lease: dict[str, Any], now: float) -> bool:
    if lease.get("passive_auto") or lease.get("memory_materialized"):
        return True
    acq_epoch = float(lease.get("acquired_epoch") or 0.0)
    if acq_epoch > 0.0 and (now - acq_epoch) >= 75.0:
        return True
    pid = lease.get("child_pid") or lease.get("anchor_pid")
    if isinstance(pid, int) and pid > 0:
        port = _extract_llama_server_port(pid)
        if port:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.4) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
    return False


def _compute_budgets(active: list[dict[str, Any]]) -> dict[str, float]:
    cmap = _build_children_map()
    mem_avail = read_mem_available_gib()
    raw_hw_free = max(0.0, mem_avail - OS_SAFETY_FLOOR_GIB)
    now = time.time()
    leased_sum = 0.0
    materialized_sum = 0.0
    pending_sum = 0.0
    for x in active:
        res = float(x.get("reserved_gib") or 0.0)
        mat = estimate_lease_materialized_gib(x, cmap)
        x["materialized_rss_gib"] = mat
        leased_sum += res
        materialized_sum += mat
        if not _is_engine_already_materialized(x, now):
            pending_sum += max(0.0, res - mat)
    logical_free = max(0.0, TOTAL_USABLE_UMA_GIB - leased_sum)
    effective_hw_free = max(0.0, raw_hw_free - pending_sum)
    return {
        "mem_available_gib": round(mem_avail, 2),
        "raw_hw_free_gib": round(raw_hw_free, 2),
        "effective_hw_free_gib": round(effective_hw_free, 2),
        "leased_gib": round(leased_sum, 2),
        "materialized_leased_gib": round(materialized_sum, 2),
        "pending_unmaterialized_gib": round(pending_sum, 2),
        "logical_free_gib": round(logical_free, 2),
    }


def _check_admission_locked(
    active: list[dict[str, Any]],
    mode: str,
    reserved_gib: float,
    budgets: dict[str, float],
) -> tuple[bool, str | None]:
    if mode == "exclusive" and active:
        holders_desc = [f"{x['holder']}({x['mode']},{x['reserved_gib']}GiB)" for x in active]
        return False, f"exclusive_blocked_by_active_leases:{','.join(holders_desc)}"
    if any(x.get("mode") == "exclusive" for x in active):
        ex = next(x for x in active if x.get("mode") == "exclusive")
        return False, f"blocked_by_exclusive_holder:{ex['holder']}({ex['lease_id']})"
    if reserved_gib > budgets["logical_free_gib"]:
        return (
            False,
            f"insufficient_lease_budget:need_{reserved_gib}GiB_logical_free_{budgets['logical_free_gib']:.1f}GiB",
        )
    if reserved_gib > budgets["effective_hw_free_gib"]:
        return (
            False,
            f"insufficient_hardware_uma:need_{reserved_gib}GiB_effective_hw_free_{budgets['effective_hw_free_gib']:.1f}GiB"
            f"(MemAvailable={budgets['mem_available_gib']:.1f}GiB,pending={budgets['pending_unmaterialized_gib']:.1f}GiB)",
        )
    return True, None


def is_llama_swap_truly_idle(
    active_leases: list[dict[str, Any]],
    swap_url: str = "http://127.0.0.1:8095",
) -> tuple[bool, str]:
    swap_leases = [x for x in active_leases if _base_holder(str(x.get("holder") or "")) == "llama-swap"]
    if not swap_leases:
        return True, "no_llama_swap_leases"
    now = time.time()
    for sl in swap_leases:
        acq_epoch = float(sl.get("acquired_epoch") or 0.0)
        if acq_epoch > 0 and (now - acq_epoch) < 25.0:
            return False, f"llama_swap_recently_booting:{sl.get('holder')}"
        pid = sl.get("child_pid") or sl.get("anchor_pid")
        if not pid:
            return False, f"llama_swap_missing_pid:{sl.get('lease_id')}"
        port = _extract_llama_server_port(int(pid))
        if not port:
            return False, f"llama_swap_port_unresolved_booting:{sl.get('lease_id')}"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=2.0) as r:
                if r.status != 200:
                    return False, f"slots_http_{r.status}"
                slots = json.loads(r.read().decode("utf-8"))
                if isinstance(slots, list) and any(bool(s.get("is_processing")) for s in slots if isinstance(s, dict)):
                    return False, f"llama_swap_slot_actively_processing:{sl.get('holder')}"
        except Exception as exc:
            return False, f"slots_probe_failed:{exc}"
    return True, "all_llama_swap_models_warm_idle"


def try_evict_idle_llama_swap(swap_url: str = "http://127.0.0.1:8095") -> tuple[bool, str]:
    with global_mutex() as d:
        active, _ = reap_stale_leases_locked(d)
        swap_leases = [x for x in active if _base_holder(str(x.get("holder") or "")) == "llama-swap"]
        if not swap_leases:
            return True, "nothing_to_evict"
        idle_ok, reason = is_llama_swap_truly_idle(active, swap_url=swap_url)
        if not idle_ok:
            return False, reason

    try:
        req = urllib.request.Request(f"{swap_url.rstrip('/')}/unload", method="GET")
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            _ = resp.read()
    except Exception as exc:
        return False, f"unload_http_failed:{exc}"

    deadline = time.time() + 8.0
    while time.time() < deadline:
        with global_mutex() as d:
            active, _ = reap_stale_leases_locked(d)
            if not any(_base_holder(str(x.get("holder") or "")) == "llama-swap" for x in active):
                log_event("idle_llama_swap_evicted", {"swap_url": swap_url})
                return True, "evicted_warm_idle_llama_swap"
        time.sleep(0.25)
    return False, "unload_timed_out_waiting_for_lease_release"


def drain_deferred_queue_locked(d: Path) -> list[dict[str, Any]]:
    ddir = d / "deferred"
    if not ddir.exists():
        return []
    entries: list[tuple[Path, dict[str, Any]]] = []
    now = time.time()
    for jf in sorted(ddir.glob("*.json")):
        try:
            item = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            jf.unlink(missing_ok=True)
            continue
        if float(item.get("expires_at") or 0.0) > 0 and now > float(item["expires_at"]):
            jf.unlink(missing_ok=True)
            log_event("deferred_load_expired", {"defer_id": item.get("defer_id"), "holder": item.get("holder")})
            continue
        entries.append((jf, item))

    if not entries:
        return []

    entries.sort(key=lambda pair: (-int(pair[1].get("priority", 50)), float(pair[1].get("queued_epoch", 0.0))))
    active, _ = reap_stale_leases_locked(d)
    launched: list[dict[str, Any]] = []

    for jf, item in entries:
        budgets = _compute_budgets(active)
        ok, _ = _check_admission_locked(active, item["mode"], float(item["reserved_gib"]), budgets)
        if not ok:
            continue
        cmd = item.get("command") or []
        if not cmd:
            jf.unlink(missing_ok=True)
            continue

        lid = item.get("lease_id") or f"{item['holder']}-deferred-{uuid.uuid4().hex[:8]}"
        lease_mode_wrap = bool(item.get("wrap_command", False))
        jf.unlink(missing_ok=True)

        if lease_mode_wrap:
            wrap_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "wrap",
                "--holder",
                str(item["holder"]),
                "--mode",
                str(item["mode"]),
                "--gib",
                str(item["reserved_gib"]),
                "--ttl",
                str(item.get("ttl_s", 1800.0)),
                "--priority",
                str(item.get("priority", 50)),
                "--lease-id",
                lid,
                "--",
                *cmd,
            ]
            proc = subprocess.Popen(
                wrap_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            launched.append({"defer_id": item["defer_id"], "lease_id": lid, "holder": item["holder"], "pid": proc.pid})
            log_event("deferred_wrap_launched", {"defer_id": item["defer_id"], "lease_id": lid, "holder": item["holder"], "pid": proc.pid})
            active.append(
                {
                    "lease_id": lid,
                    "holder": item["holder"],
                    "mode": item["mode"],
                    "reserved_gib": float(item["reserved_gib"]),
                    "priority": int(item.get("priority", 50)),
                    "anchor_pid": proc.pid,
                }
            )
        else:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            ticks = get_proc_starttime_ticks(proc.pid)
            has_persistent_anchor = bool(item.get("systemd_unit") or item.get("container_name"))
            lease_obj = {
                "lease_id": lid,
                "holder": item["holder"],
                "mode": item["mode"],
                "reserved_gib": round(float(item["reserved_gib"]), 2),
                "priority": int(item.get("priority", 50)),
                "boot_id": get_boot_id(),
                "anchor_pid": None if has_persistent_anchor else proc.pid,
                "proc_starttime_ticks": None if has_persistent_anchor else ticks,
                "container_name": item.get("container_name"),
                "require_container_alive": bool(item.get("require_container_alive", False)),
                "systemd_unit": None,
                "pending_systemd_unit": item.get("systemd_unit"),
                "systemd_scope": item.get("systemd_scope", "user"),
                "use_flock": False,
                "deferred_from": item["defer_id"],
                "acquired_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
                "acquired_epoch": round(time.time(), 3),
                "ttl_s": float(item.get("ttl_s", 1800.0)),
                "ttl_expires_at": round(time.time() + float(item.get("ttl_s", 1800.0)), 3),
            }
            (d / f"{lid}.json").write_text(json.dumps(lease_obj, indent=2) + "\n", encoding="utf-8")
            active.append(lease_obj)
            launched.append({"defer_id": item["defer_id"], "lease_id": lid, "holder": item["holder"], "pid": proc.pid})
            log_event("deferred_load_launched", {"defer_id": item["defer_id"], "lease_id": lid, "holder": item["holder"], "pid": proc.pid})

    return launched


def _acquire_once(
    *,
    holder: str,
    mode: str,
    reserved_gib: float,
    ttl_s: float,
    priority: int,
    anchor_pid: int | None,
    container_name: str | None,
    require_container_alive: bool,
    systemd_unit: str | None,
    systemd_scope: str,
    use_flock: bool,
    lease_id: str,
) -> tuple[bool, dict[str, Any]]:
    with global_mutex() as d:
        active, reaped = reap_stale_leases_locked(d)
        budgets = _compute_budgets(active)
        ok_adm, reason = _check_admission_locked(active, mode, reserved_gib, budgets)
        if not ok_adm:
            return False, {
                "ok": False,
                "reason": reason,
                "active_leases": active,
                "reaped_leases": reaped,
                **budgets,
            }

        ticks = get_proc_starttime_ticks(anchor_pid) if anchor_pid is not None else None
        if anchor_pid is not None and ticks is None:
            return False, {"ok": False, "reason": f"anchor_pid_{anchor_pid}_not_alive"}

        now = time.time()
        lease_obj = {
            "lease_id": lease_id,
            "holder": holder,
            "mode": mode,
            "reserved_gib": round(float(reserved_gib), 2),
            "priority": int(priority),
            "boot_id": get_boot_id(),
            "anchor_pid": anchor_pid,
            "proc_starttime_ticks": ticks,
            "child_pid": None,
            "child_starttime_ticks": None,
            "require_child_alive": False,
            "container_name": container_name,
            "require_container_alive": bool(require_container_alive),
            "systemd_unit": systemd_unit,
            "systemd_scope": systemd_scope,
            "use_flock": bool(use_flock),
            "acquired_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
            "acquired_epoch": round(now, 3),
            "ttl_s": float(ttl_s),
            "ttl_expires_at": round(now + float(ttl_s), 3) if float(ttl_s) > 0 else 0.0,
        }
        (d / f"{lease_id}.json").write_text(json.dumps(lease_obj, indent=2) + "\n", encoding="utf-8")
        log_event(
            "lease_acquired",
            {"lease_id": lease_id, "holder": holder, "mode": mode, "reserved_gib": reserved_gib},
        )
        return True, {"ok": True, "lease": lease_obj, "reaped_leases": reaped, **budgets}


def acquire_lease(
    holder: str,
    mode: str = "exclusive",
    reserved_gib: float = 92.0,
    ttl_s: float = 1800.0,
    priority: int | None = None,
    anchor_pid: int | None = None,
    container_name: str | None = None,
    require_container_alive: bool = False,
    systemd_unit: str | None = None,
    systemd_scope: str = "user",
    use_flock: bool = False,
    lease_id: str | None = None,
    wait_s: float = 0.0,
    evict_idle_swap: bool = False,
    swap_url: str = "http://127.0.0.1:8095",
) -> tuple[bool, dict[str, Any]]:
    prio = resolve_priority(holder, priority)
    lid = lease_id or f"{holder.replace('/', '_').replace(':', '-')}-{uuid.uuid4().hex[:10]}"
    deadline = time.time() + max(0.0, float(wait_s))
    t_start = time.time()

    while True:
        ok, info = _acquire_once(
            holder=holder,
            mode=mode,
            reserved_gib=reserved_gib,
            ttl_s=ttl_s,
            priority=prio,
            anchor_pid=anchor_pid,
            container_name=container_name,
            require_container_alive=require_container_alive,
            systemd_unit=systemd_unit,
            systemd_scope=systemd_scope,
            use_flock=use_flock,
            lease_id=lid,
        )
        if ok:
            info["waited_seconds"] = round(time.time() - t_start, 3)
            return True, info

        if evict_idle_swap:
            evicted, ev_reason = try_evict_idle_llama_swap(swap_url=swap_url)
            if evicted and ev_reason == "evicted_warm_idle_llama_swap":
                continue

        now = time.time()
        if now >= deadline:
            info["waited_seconds"] = round(now - t_start, 3)
            return False, info

        time.sleep(min(1.0, max(0.15, deadline - now)))


def defer_load(
    *,
    holder: str,
    command: list[str],
    mode: str = "shared",
    reserved_gib: float = 18.0,
    ttl_s: float = 1800.0,
    priority: int | None = None,
    max_defer_s: float = 7200.0,
    container_name: str | None = None,
    require_container_alive: bool = False,
    systemd_unit: str | None = None,
    systemd_scope: str = "user",
    wrap_command: bool = False,
) -> dict[str, Any]:
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        return {"ok": False, "reason": "missing_command_for_defer"}

    prio = resolve_priority(holder, priority)
    defer_id = f"defer-{holder.replace(':', '-')}-{uuid.uuid4().hex[:8]}"
    now = time.time()

    with global_mutex() as d:
        ddir = deferred_dir(d)
        entry = {
            "defer_id": defer_id,
            "holder": holder,
            "mode": mode,
            "reserved_gib": round(float(reserved_gib), 2),
            "priority": prio,
            "ttl_s": float(ttl_s),
            "command": command,
            "wrap_command": bool(wrap_command),
            "container_name": container_name,
            "require_container_alive": bool(require_container_alive),
            "systemd_unit": systemd_unit,
            "systemd_scope": systemd_scope,
            "queued_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
            "queued_epoch": round(now, 3),
            "expires_at": round(now + float(max_defer_s), 3) if max_defer_s > 0 else 0.0,
        }
        (ddir / f"{defer_id}.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        log_event("deferred_load_queued", {"defer_id": defer_id, "holder": holder, "mode": mode, "reserved_gib": reserved_gib})
        launched = drain_deferred_queue_locked(d)

    started_now = any(x.get("defer_id") == defer_id for x in launched)
    return {
        "ok": True,
        "defer_id": defer_id,
        "started_immediately": started_now,
        "deferred": not started_now,
        "launched": launched,
    }


def renew_lease(
    lease_id: str,
    ttl_s: float = 1800.0,
    require_container_alive: bool | None = None,
    child_pid: int | None = None,
    require_child_alive: bool | None = None,
    systemd_unit: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    with global_mutex() as d:
        jf = d / f"{lease_id}.json"
        if not jf.exists():
            return False, {"ok": False, "reason": "lease_not_found"}
        lease = json.loads(jf.read_text(encoding="utf-8"))
        lease["ttl_s"] = float(ttl_s)
        lease["ttl_expires_at"] = round(time.time() + float(ttl_s), 3) if float(ttl_s) > 0 else 0.0
        if require_container_alive is not None:
            lease["require_container_alive"] = bool(require_container_alive)
        if child_pid is not None:
            lease["child_pid"] = int(child_pid)
            lease["child_starttime_ticks"] = get_proc_starttime_ticks(int(child_pid))
        if require_child_alive is not None:
            lease["require_child_alive"] = bool(require_child_alive)
        if systemd_unit is not None:
            lease["systemd_unit"] = systemd_unit
            lease.pop("pending_systemd_unit", None)
        jf.write_text(json.dumps(lease, indent=2) + "\n", encoding="utf-8")
        return True, {"ok": True, "lease": lease}


def release_lease(lease_id: str) -> dict[str, Any]:
    with global_mutex() as d:
        jf = d / f"{lease_id}.json"
        existed = jf.exists()
        holder = None
        if existed:
            try:
                holder = json.loads(jf.read_text(encoding="utf-8")).get("holder")
            except Exception:
                pass
        jf.unlink(missing_ok=True)
        (d / f"{lease_id}.flock").unlink(missing_ok=True)
        if existed:
            log_event("lease_released", {"lease_id": lease_id, "holder": holder})
        launched = drain_deferred_queue_locked(d)
        return {"ok": True, "released": existed, "lease_id": lease_id, "deferred_launched": launched}


def _synthesize_passive_services_readonly(active: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not _should_sync_passive():
        return active
    specs = load_protected_unit_specs()
    if not specs:
        return active

    covered_units = {str(x.get("systemd_unit") or "") for x in active}
    covered_holders = {_base_holder(str(x.get("holder") or "")) for x in active}
    now = time.time()
    boot = get_boot_id()
    out = list(active)

    for spec in specs:
        unit = str(spec["unit"])
        holder = str(spec["holder"])
        if unit in covered_units or holder in covered_holders:
            continue
        scopes = tuple(spec.get("scopes") or ("user", "system"))
        matched_scope: str | None = None
        for sc in scopes:
            if is_unit_active(unit, str(sc)):
                matched_scope = str(sc)
                break
        if matched_scope:
            lid = str(spec.get("lease_id") or f"standing-{holder}")
            out.append(
                {
                    "lease_id": lid,
                    "holder": holder,
                    "mode": str(spec.get("mode") or "shared"),
                    "reserved_gib": float(spec.get("reserved_gib") or 12.0),
                    "priority": int(spec.get("priority") or resolve_priority(holder, None)),
                    "boot_id": boot,
                    "anchor_pid": None,
                    "proc_starttime_ticks": None,
                    "container_name": None,
                    "require_container_alive": False,
                    "systemd_unit": unit,
                    "systemd_scope": matched_scope,
                    "use_flock": False,
                    "passive_auto": True,
                    "acquired_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
                    "acquired_epoch": round(now, 3),
                    "ttl_s": 0.0,
                    "ttl_expires_at": 0.0,
                }
            )
    return out


def get_status() -> dict[str, Any]:
    d = lease_dir()
    active: list[dict[str, Any]] = []
    stale: list[dict[str, Any]] = []
    queued: list[dict[str, Any]] = []
    now = time.time()

    def _read_snapshot() -> None:
        if not d.exists():
            return
        for jf in sorted(d.glob("*.json")):
            try:
                lease = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            reason = check_lease_dead_reason(lease, d)
            if reason is not None:
                stale.append({**lease, "stale_reason": reason})
            else:
                active.append(lease)
        ddir = d / "deferred"
        if ddir.exists():
            for jf in sorted(ddir.glob("*.json")):
                try:
                    item = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                exp = float(item.get("expires_at") or 0.0)
                if exp > 0 and now > exp:
                    continue
                queued.append(item)

    mutex_path = d / ".mutex"
    if mutex_path.exists():
        try:
            with mutex_path.open("r", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                try:
                    _read_snapshot()
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except FileNotFoundError:
            _read_snapshot()
    else:
        _read_snapshot()

    active = _synthesize_passive_services_readonly(active)
    budgets = _compute_budgets(active)
    return {
        "host": socket.gethostname(),
        "lease_dir": str(d),
        "read_only": True,
        "total_logical_budget_gib": TOTAL_USABLE_UMA_GIB,
        "hw_safe_budget_gib": budgets["raw_hw_free_gib"],
        **budgets,
        "active_leases": active,
        "stale_leases": stale,
        "deferred_queue": queued,
        "deferred_launched_now": [],
        "reaped_now": [],
    }


def get_fleet_status(hosts: list[str] | None = None, remote_bin: str = "spark-gpu-lease") -> dict[str, Any]:
    """Inspect GPU reservations across local and optional SSH hosts."""
    here = socket.gethostname()
    if not hosts:
        env_hosts = os.environ.get("SPARK_FLEET_HOSTS", "").strip()
        hosts = [h.strip() for h in env_hosts.split(",") if h.strip()] if env_hosts else [here]

    nodes: dict[str, Any] = {}
    for host in hosts:
        if host in (here, "localhost", "127.0.0.1"):
            nodes[host] = get_status()
            continue
        try:
            p = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, f"{remote_bin} status"],
                capture_output=True,
                text=True,
                timeout=12.0,
            )
            if p.returncode == 0 and p.stdout.strip():
                nodes[host] = json.loads(p.stdout)
            else:
                nodes[host] = {"host": host, "error": (p.stderr or p.stdout).strip()[:240], "returncode": p.returncode}
        except Exception as exc:
            nodes[host] = {"host": host, "error": f"{type(exc).__name__}: {exc}"}
    return {"ts": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(), "nodes": nodes}


def _expand_model_paths(raw_paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    seen: set[Path] = set()
    for p in raw_paths:
        candidates: list[Path] = []
        if p.is_dir():
            candidates.extend(sorted(p.glob("*.gguf")))
            candidates.extend(sorted(p.glob("*.safetensors")))
        elif p.exists():
            candidates.append(p)
            m = re.match(r"^(.*)-\d{5}-of-\d{5}\.(gguf|safetensors)$", p.name)
            if m:
                candidates.extend(sorted(p.parent.glob(f"{m.group(1)}-*-of-*.{m.group(2)}")))
        for c in candidates:
            rc = c.resolve()
            if rc not in seen and rc.is_file():
                seen.add(rc)
                expanded.append(rc)
    return expanded


def drop_file_page_cache(paths: list[str | Path]) -> dict[str, Any]:
    """Drop VFS page cache on model files via unprivileged posix_fadvise."""
    before = read_mem_snapshot_gib()
    targets = _expand_model_paths([Path(p) for p in paths])
    dropped: list[str] = []
    errors: list[str] = []
    total_bytes = 0
    supported = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")

    for fp in targets:
        try:
            sz = fp.stat().st_size
            if supported:
                fd = os.open(str(fp), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            dropped.append(str(fp))
            total_bytes += sz
        except Exception as exc:
            errors.append(f"{fp}: {exc}")

    after = read_mem_snapshot_gib()
    return {
        "ok": len(errors) == 0,
        "posix_fadvise_supported": supported,
        "files_advised": len(dropped),
        "total_size_gib": round(total_bytes / (1024.0**3), 3),
        "before": before,
        "after": after,
        "errors": errors,
    }


def _drop_cmd_model_page_cache(cmd: list[str]) -> None:
    paths: list[str] = []
    for idx, tok in enumerate(cmd):
        if tok in ("--model", "-m", "--model-draft", "-md") and idx + 1 < len(cmd):
            paths.append(cmd[idx + 1])
    if paths:
        drop_file_page_cache(paths)


def _child_preexec_set_pgrp_and_pdeathsig() -> None:
    os.setpgrp()
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        except Exception:
            pass


def _terminate_child_group(proc: subprocess.Popen[Any], sig: int = signal.SIGTERM, grace_s: float = 8.0) -> int:
    if proc.poll() is not None:
        return proc.returncode
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        return proc.wait()
    except Exception:
        try:
            proc.send_signal(sig)
        except Exception:
            pass
    deadline = time.time() + grace_s
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            return rc
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    return proc.wait()


def cmd_wrap(args: argparse.Namespace) -> int:
    lid = args.lease_id or f"{args.holder.replace('/', '_').replace(':', '-')}-{uuid.uuid4().hex[:10]}"
    d = lease_dir()
    d.mkdir(parents=True, exist_ok=True)
    flock_file = d / f"{lid}.flock"
    fh = flock_file.open("a+", encoding="utf-8")
    os.set_inheritable(fh.fileno(), False)
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    ok, info = acquire_lease(
        holder=args.holder,
        mode=args.mode,
        reserved_gib=args.gib,
        ttl_s=args.ttl,
        priority=args.priority,
        anchor_pid=os.getpid(),
        container_name=args.container,
        use_flock=True,
        lease_id=lid,
        wait_s=args.wait,
        evict_idle_swap=args.evict_idle_swap,
        swap_url=args.swap_url,
    )
    if not ok:
        flock_file.unlink(missing_ok=True)
        fh.close()
        print(json.dumps(info), file=sys.stderr)
        return 75

    proc: subprocess.Popen[Any] | None = None
    received_sig: list[int] = []

    def _on_signal(signum: int, _frame: Any) -> None:
        received_sig.append(signum)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass

    old_handlers: dict[int, Any] = {}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            old_handlers[sig] = signal.signal(sig, _on_signal)
        except Exception:
            pass

    try:
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            return 0
        _drop_cmd_model_page_cache(cmd)
        proc = subprocess.Popen(cmd, preexec_fn=_child_preexec_set_pgrp_and_pdeathsig)
        renew_lease(lid, ttl_s=args.ttl, child_pid=proc.pid, require_child_alive=True)

        renew_interval = max(2.0, min(60.0, float(args.ttl) / 3.0)) if float(args.ttl) > 0 else 30.0
        while True:
            if received_sig:
                rc = _terminate_child_group(proc, sig=signal.SIGTERM, grace_s=10.0)
                return rc if rc is not None else (128 + received_sig[0])
            try:
                return proc.wait(timeout=renew_interval)
            except subprocess.TimeoutExpired:
                renew_lease(lid, ttl_s=args.ttl, child_pid=proc.pid, require_child_alive=True)
    finally:
        if proc is not None and proc.poll() is None:
            _terminate_child_group(proc, sig=signal.SIGTERM, grace_s=5.0)
        try:
            _drop_cmd_model_page_cache(list(args.command))
        except Exception:
            pass
        for sig, h in old_handlers.items():
            try:
                signal.signal(sig, h)
            except Exception:
                pass
        release_lease(lid)
        try:
            fh.close()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DGX Spark unified-memory GPU lease manager")
    sub = ap.add_subparsers(dest="sub", required=True)

    sub.add_parser("status", help="Inspect active GPU reservations, stale leases, and queued deferred loads (read-only)")

    p_fleet = sub.add_parser("fleet-status", help="Print GPU reservations across local or SSH hosts")
    p_fleet.add_argument("--hosts", default="", help="Comma-separated hostnames (or set SPARK_FLEET_HOSTS).")
    p_fleet.add_argument("--remote-bin", default="spark-gpu-lease", help="Remote command name.")

    sub.add_parser("drain-deferred", help="Reap stale leases and launch any queued deferred loads whose reservation budget is now free")

    p_drop = sub.add_parser("drop-cache", help="Drop Linux page cache for model files without sudo (posix_fadvise)")
    p_drop.add_argument("paths", nargs="+", help="Model files (.gguf, .safetensors) or directories.")

    p_acq = sub.add_parser("acquire", help="Acquire a GPU reservation")
    p_acq.add_argument("--holder", required=True)
    p_acq.add_argument("--mode", choices=("exclusive", "shared"), default="exclusive")
    p_acq.add_argument("--gib", type=float, default=92.0)
    p_acq.add_argument("--ttl", type=float, default=1800.0)
    p_acq.add_argument("--priority", type=int, default=None)
    p_acq.add_argument("--pid", type=int, default=None)
    p_acq.add_argument("--container", default=None)
    p_acq.add_argument("--require-container-alive", action="store_true")
    p_acq.add_argument("--unit", default=None)
    p_acq.add_argument("--scope", choices=("user", "system"), default="user")
    p_acq.add_argument("--lease-id", default=None)
    p_acq.add_argument("--wait", type=float, default=0.0)
    p_acq.add_argument("--evict-idle-swap", action="store_true")
    p_acq.add_argument("--swap-url", default="http://127.0.0.1:8095")

    p_ren = sub.add_parser("renew", help="Renew lease TTL")
    p_ren.add_argument("--lease-id", required=True)
    p_ren.add_argument("--ttl", type=float, default=1800.0)
    p_ren.add_argument("--require-container-alive", action="store_true")
    p_ren.add_argument("--unit", default=None)

    p_rel = sub.add_parser("release", help="Release a GPU reservation and trigger compatible deferred loads")
    p_rel.add_argument("--lease-id", required=True)

    p_wrap = sub.add_parser("wrap", help="Run a command while holding a flock-backed lifetime GPU lease")
    p_wrap.add_argument("--holder", required=True)
    p_wrap.add_argument("--mode", choices=("exclusive", "shared"), default="exclusive")
    p_wrap.add_argument("--gib", type=float, default=92.0)
    p_wrap.add_argument("--ttl", type=float, default=3600.0)
    p_wrap.add_argument("--priority", type=int, default=None)
    p_wrap.add_argument("--container", default=None)
    p_wrap.add_argument("--lease-id", default=None)
    p_wrap.add_argument("--wait", type=float, default=0.0)
    p_wrap.add_argument("--evict-idle-swap", action="store_true")
    p_wrap.add_argument("--swap-url", default="http://127.0.0.1:8095")
    p_wrap.add_argument("command", nargs=argparse.REMAINDER)

    p_def = sub.add_parser("defer", help="Start loader now if free, or defer until blocking lease ends")
    p_def.add_argument("--holder", required=True)
    p_def.add_argument("--mode", choices=("exclusive", "shared"), default="shared")
    p_def.add_argument("--gib", type=float, default=18.0)
    p_def.add_argument("--ttl", type=float, default=1800.0)
    p_def.add_argument("--priority", type=int, default=None)
    p_def.add_argument("--max-defer-s", type=float, default=7200.0)
    p_def.add_argument("--container", default=None)
    p_def.add_argument("--require-container-alive", action="store_true")
    p_def.add_argument("--unit", default=None)
    p_def.add_argument("--scope", choices=("user", "system"), default="user")
    p_def.add_argument("--wrap", action="store_true")
    p_def.add_argument("command", nargs=argparse.REMAINDER)

    args = ap.parse_args(argv)
    if args.sub == "status":
        print(json.dumps(get_status(), indent=2))
        return 0
    if args.sub == "fleet-status":
        host_list = [h.strip() for h in args.hosts.split(",") if h.strip()] if args.hosts else None
        print(json.dumps(get_fleet_status(hosts=host_list, remote_bin=args.remote_bin), indent=2))
        return 0
    if args.sub == "drain-deferred":
        with global_mutex() as d:
            reap_stale_leases_locked(d)
            launched = drain_deferred_queue_locked(d)
        print(json.dumps({"ok": True, "launched": launched}, indent=2))
        return 0
    if args.sub == "drop-cache":
        res = drop_file_page_cache(args.paths)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.sub == "acquire":
        ok, info = acquire_lease(
            holder=args.holder,
            mode=args.mode,
            reserved_gib=args.gib,
            ttl_s=args.ttl,
            priority=args.priority,
            anchor_pid=args.pid,
            container_name=args.container,
            require_container_alive=args.require_container_alive,
            systemd_unit=args.unit,
            systemd_scope=args.scope,
            lease_id=args.lease_id,
            wait_s=args.wait,
            evict_idle_swap=args.evict_idle_swap,
            swap_url=args.swap_url,
        )
        print(json.dumps(info))
        return 0 if ok else 75
    if args.sub == "renew":
        ok, info = renew_lease(
            args.lease_id,
            ttl_s=args.ttl,
            require_container_alive=True if args.require_container_alive else None,
            systemd_unit=args.unit,
        )
        print(json.dumps(info))
        return 0 if ok else 1
    if args.sub == "release":
        res = release_lease(args.lease_id)
        print(json.dumps(res))
        return 0
    if args.sub == "wrap":
        return cmd_wrap(args)
    if args.sub == "defer":
        res = defer_load(
            holder=args.holder,
            command=list(args.command),
            mode=args.mode,
            reserved_gib=args.gib,
            ttl_s=args.ttl,
            priority=args.priority,
            max_defer_s=args.max_defer_s,
            container_name=args.container,
            require_container_alive=args.require_container_alive,
            systemd_unit=args.unit,
            systemd_scope=args.scope,
            wrap_command=args.wrap,
        )
        print(json.dumps(res))
        return 0 if res.get("ok") else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
