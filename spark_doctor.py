#!/usr/bin/env python3
"""spark_doctor.py - Standalone NVIDIA DGX Spark (GB10 sm_121) preflight doctor.

Pure Python 3.9+ stdlib for all static checks (zero external dependencies).
Optional `--bench-gpu` imports `torch` on demand to measure real GB10 kernel
speedups on your current driver and container.

Checks six classes of DGX Spark slowdowns, hangs, and OOM hazards across
1, 2, or 3+ nodes:
  1. 128 GB Unified LPDDR5X Memory (UMA), swap pressure, and hidden Linux page cache
  2. Triton / TorchInductor cache permissions and ephemeral container /tmp mounts
  3. Hugging Face checkpoint inspection (`config.json` + `model.safetensors.index.json`)
     before downloading large weights (offline files or `--fetch-hf org/repo`)
  4. ConnectX-7 200GbE RDMA readiness for 2-Spark direct cable or 3+ Spark rings
  5. Read-only `cuBLASLt` library advisory for GB10 wide-K NVFP4 GEMM heuristics
     (distinguishing host libraries from container or live-PID workload libraries)
  6. Optional live GB10 PyTorch kernel micro-benchmark (`--bench-gpu`)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import resource
import sys
import sysconfig
import time
import urllib.error
import urllib.request
from typing import Any


def parse_meminfo(meminfo_text: str) -> dict[str, float]:
    vals_gib: dict[str, float] = {}
    for ln in meminfo_text.splitlines():
        if ":" not in ln:
            continue
        k, rest = ln.split(":", 1)
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            vals_gib[k.strip()] = int(parts[0]) / (1024.0 * 1024.0)
    return vals_gib


def check_uma_memory(meminfo_text: str | None = None, planned_job_gib: float = 8.0) -> dict[str, Any]:
    if meminfo_text is None:
        meminfo_text = pathlib.Path("/proc/meminfo").read_text(encoding="utf-8")
    m = parse_meminfo(meminfo_text)
    tot = m.get("MemTotal", 0.0)
    avail = m.get("MemAvailable", 0.0)
    free = m.get("MemFree", avail)
    cached = m.get("Cached", 0.0)
    swap_tot = m.get("SwapTotal", 0.0)
    swap_free = m.get("SwapFree", 0.0)
    swap_used = max(0.0, swap_tot - swap_free)

    # Leave at least 10% of total UMA (~12 GiB on 121 GiB GB10) above earlyoom's floor.
    safety_floor_gib = max(12.0, 0.10 * tot)
    safe_budget_gib = max(0.0, avail - safety_floor_gib)
    warnings: list[str] = []
    advisories: list[str] = []
    fixes: list[str] = []

    if avail < safety_floor_gib + planned_job_gib:
        warnings.append(
            f"UMA_CORESIDENCY_CLIFF:MemAvailable={avail:.1f}GiB_needs>={safety_floor_gib + planned_job_gib:.1f}GiB_for_{planned_job_gib:.1f}GiB_job"
        )
        fixes.append(
            "Free memory or pass --gpu-memory-utilization 0.72 in vLLM to keep >= 24 GiB headroom on 128 GB GB10."
        )
    if swap_used > 2.0:
        warnings.append(f"UMA_SWAP_PRESSURE:SwapUsed={swap_used:.1f}GiB_risks_LPDDR5X_reclaim_thrash")
        fixes.append("Stop idle memory-heavy processes before launching GPU jobs to avoid LPDDR5X swap thrash.")
    if free < 28.0 and cached > 30.0:
        advisories.append(
            f"UMA_LOW_MEMFREE_PAGECACHE_RECLAIM_ADVISORY:MemFree={free:.1f}GiB_Cached={cached:.1f}GiB_can_cause_1.9x_DDP_straggler_stall"
        )
        fixes.append(
            "Drop model file page cache without sudo: spark-gpu-lease drop-cache /path/to/model.gguf"
        )

    return {
        "mem_total_gib": round(tot, 2),
        "mem_available_gib": round(avail, 2),
        "mem_free_gib": round(free, 2),
        "page_cache_gib": round(cached, 2),
        "swap_used_gib": round(swap_used, 2),
        "recommended_max_new_gpu_gib": round(safe_budget_gib, 2),
        "recommended_vllm_gpu_memory_utilization": 0.72,
        "warnings": warnings,
        "advisories": advisories,
        "fixes": fixes,
    }


def check_triton_and_inductor_caches(
    triton_dir: pathlib.Path | None = None,
    inductor_dir: pathlib.Path | None = None,
    in_container: bool | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = env if env is not None else dict(os.environ)
    if in_container is None:
        in_container = pathlib.Path("/.dockerenv").exists()

    t_dir = triton_dir or pathlib.Path(env.get("TRITON_CACHE_DIR") or (pathlib.Path.home() / ".triton" / "cache"))
    i_dir = inductor_dir or pathlib.Path(env.get("TORCHINDUCTOR_CACHE_DIR") or "/tmp/torchinductor")

    warnings: list[str] = []
    fixes: list[str] = []
    unwritable: list[str] = []

    for label, d in (("triton", t_dir), ("inductor", i_dir)):
        if d.exists():
            if not os.access(d, os.W_OK | os.X_OK):
                unwritable.append(f"{label}:{d}")
            else:
                count = 0
                for sub in d.iterdir():
                    count += 1
                    if count > 60:
                        break
                    if not os.access(sub, os.W_OK):
                        unwritable.append(f"{label}_subdir:{sub}")
                        break
        else:
            parent = d.parent
            while not parent.exists() and parent != parent.parent:
                parent = parent.parent
            if not os.access(parent, os.W_OK | os.X_OK):
                unwritable.append(f"{label}_parent:{parent}")

    if unwritable:
        warnings.append(f"CACHE_PERMISSION_POISONED:{','.join(unwritable)}")
        fixes.append(
            "Run containers rootless (-u $(id -u):$(id -g)) and fix ownership on ~/.triton/cache."
        )

    if in_container:
        if not env.get("TRITON_CACHE_DIR") or str(t_dir).startswith("/tmp"):
            warnings.append(
                "EPHEMERAL_CONTAINER_TRITON_CACHE:mount_persistent_TRITON_CACHE_DIR_to_avoid_cold_compile_tax"
            )
            fixes.append(
                "Mount a persistent host volume and set -e TRITON_CACHE_DIR=/work/.cache/triton."
            )
        if not env.get("TORCHINDUCTOR_CACHE_DIR") or str(i_dir).startswith("/tmp"):
            warnings.append("EPHEMERAL_CONTAINER_INDUCTOR_CACHE:mount_persistent_TORCHINDUCTOR_CACHE_DIR")
            fixes.append(
                "Mount a persistent host volume and set -e TORCHINDUCTOR_CACHE_DIR=/work/.cache/inductor."
            )

    return {
        "in_container": in_container,
        "triton_cache_dir": str(t_dir),
        "inductor_cache_dir": str(i_dir),
        "warnings": warnings,
        "fixes": fixes,
    }


def check_hf_model_artifacts(
    config_dict: dict[str, Any],
    index_dict: dict[str, Any] | None = None,
    claimed_params_billions: float | None = None,
    installed_transformers: str = "4.57.0",
) -> dict[str, Any]:
    warnings: list[str] = []
    fixes: list[str] = []
    model_type = str(config_dict.get("model_type", "")).lower()
    req_tf = str(config_dict.get("transformers_version", ""))

    if any(k in model_type for k in ("nemotron_h", "mamba", "hybrid", "qwen3_next", "deltanet")):
        warnings.append(f"SM121_HYBRID_MAMBA_KERNEL_TRAP:model_type={model_type}_risks_pure_pytorch_fallback")
        fixes.append(
            "Verify your container ships SM121-compatible hybrid/Mamba kernels before deploying this architecture."
        )

    qcfg = config_dict.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method") or qcfg.get("format") or "").lower()
    if "fp4" in qmethod or "nvfp4" in qmethod:
        warnings.append(f"SM121_NVFP4_TCGEN05_TRAP:quant={qmethod}_datacenter_sm100_cutlass_mismatch_on_gb10")
        fixes.append(
            "Confirm your vLLM or llama.cpp build has GB10 (sm_121) FP4/Marlin support."
        )

    def _ver_tuple(s: str) -> tuple[int, ...]:
        nums: list[int] = []
        for part in s.replace(".dev", ".").split("."):
            digits = "".join(ch for ch in part if ch.isdigit())
            if digits:
                nums.append(int(digits))
        return tuple(nums[:3]) or (0, 0, 0)

    if req_tf and ("dev" in req_tf or _ver_tuple(req_tf) > _ver_tuple(installed_transformers)):
        warnings.append(f"TRANSFORMERS_VERSION_GAP:requires_{req_tf}_installed_{installed_transformers}")
        fixes.append(f"Upgrade transformers (checkpoint declares {req_tf}, installed {installed_transformers}).")

    extra_prefixes = {"visual": 0, "mtp": 0, "audio": 0}
    total_size_gib: float | None = None
    if index_dict:
        meta = index_dict.get("metadata") or {}
        if "total_size" in meta:
            total_size_gib = round(float(meta["total_size"]) / (1024.0**3), 2)
        wmap = index_dict.get("weight_map") or {}
        for tensor_name in wmap:
            tl = tensor_name.lower()
            if "visual" in tl or "vision" in tl:
                extra_prefixes["visual"] += 1
            if "mtp." in tl or "multi_token" in tl:
                extra_prefixes["mtp"] += 1
            if "audio" in tl:
                extra_prefixes["audio"] += 1
        if sum(extra_prefixes.values()) > 0:
            warnings.append(
                f"HIDDEN_EXTRA_TENSORS:visual={extra_prefixes['visual']},mtp={extra_prefixes['mtp']},audio={extra_prefixes['audio']}"
            )
            fixes.append(
                "Account for bundled visual/MTP/audio weights in unified memory sizing before downloading."
            )
        if claimed_params_billions and total_size_gib and total_size_gib > claimed_params_billions * 1.25:
            warnings.append(
                f"SHARD_SIZE_EXCEEDS_FP8_ESTIMATE:total_gib={total_size_gib}_vs_claimed_{claimed_params_billions}B"
            )

    return {
        "model_type": model_type,
        "required_transformers": req_tf,
        "total_shard_gib": total_size_gib,
        "extra_tensor_counts": extra_prefixes,
        "warnings": warnings,
        "fixes": fixes,
    }


def fetch_hf_metadata(repo_id: str, timeout_s: float = 15.0) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Fetch only config.json and optional model.safetensors.index.json from Hugging Face."""
    base = f"https://huggingface.co/{repo_id.strip('/')}/raw/main"
    headers = {"User-Agent": "spark-doctor/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req_cfg = urllib.request.Request(f"{base}/config.json", headers=headers)
    with urllib.request.urlopen(req_cfg, timeout=timeout_s) as resp:
        cfg = json.loads(resp.read().decode("utf-8"))

    idx = None
    try:
        req_idx = urllib.request.Request(f"{base}/model.safetensors.index.json", headers=headers)
        with urllib.request.urlopen(req_idx, timeout=timeout_s) as resp:
            idx = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    return cfg, idx


def _suggest_oob_interfaces(net_states: dict[str, str]) -> list[str]:
    candidates = []
    for name, st in sorted(net_states.items()):
        if name == "lo" or name.startswith(("docker", "br-", "veth")):
            continue
        if st in ("up", "unknown"):
            candidates.append(name)
    return candidates


def _parse_version_tuple(raw: str | tuple[int, ...] | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, tuple):
        return tuple(int(x) for x in raw) if raw else None
    s = str(raw).strip()
    if not s:
        return None
    if s.isdigit():
        val = int(s)
        if val >= 20000:
            return (val // 10000, (val % 10000) // 100, val % 100)
        return (val,)
    parts = [int(p) for p in re.findall(r"\d+", s)]
    return tuple(parts[:3]) if parts else None


def detect_nccl_version(env: dict[str, str] | None = None) -> tuple[int, ...] | None:
    env_map = env if env is not None else os.environ
    for key in ("NCCL_VERSION", "TORCH_NCCL_VERSION"):
        parsed = _parse_version_tuple(env_map.get(key))
        if parsed:
            return parsed

    header_paths = [
        pathlib.Path("/usr/include/nccl.h"),
        pathlib.Path("/usr/local/cuda/include/nccl.h"),
    ]
    purelib = sysconfig.get_path("purelib")
    if purelib:
        header_paths.append(pathlib.Path(purelib) / "nvidia" / "nccl" / "include" / "nccl.h")

    for hp in header_paths:
        if not hp.exists():
            continue
        try:
            with hp.open("r", encoding="utf-8", errors="ignore") as fh:
                chunk = fh.read(8192)
            m_maj = re.search(r"#define\s+NCCL_MAJOR\s+(\d+)", chunk)
            m_min = re.search(r"#define\s+NCCL_MINOR\s+(\d+)", chunk)
            m_pat = re.search(r"#define\s+NCCL_PATCH\s+(\d+)", chunk)
            if m_maj and m_min:
                return (int(m_maj.group(1)), int(m_min.group(1)), int(m_pat.group(1)) if m_pat else 0)
        except Exception:
            continue
    return None


def _read_sysfs_gid_tables(
    sysfs_root: pathlib.Path = pathlib.Path("/sys/class/infiniband"),
) -> dict[str, dict[int, dict[str, str]]]:
    tables: dict[str, dict[int, dict[str, str]]] = {}
    if not sysfs_root.exists():
        return tables
    for hca_dir in sorted(sysfs_root.iterdir()):
        gids_dir = hca_dir / "ports" / "1" / "gids"
        types_dir = hca_dir / "ports" / "1" / "gid_attrs" / "types"
        if not gids_dir.exists():
            continue
        hca_table: dict[int, dict[str, str]] = {}
        for idx in range(16):
            gf = gids_dir / str(idx)
            if not gf.exists():
                continue
            try:
                gid_val = gf.read_text(encoding="utf-8").strip()
            except Exception:
                continue
            tf = types_dir / str(idx)
            type_val = ""
            if tf.exists():
                try:
                    type_val = tf.read_text(encoding="utf-8").strip()
                except Exception:
                    pass
            hca_table[idx] = {"gid": gid_val, "type": type_val}
        if hca_table:
            tables[hca_dir.name] = hca_table
    return tables


def check_cx7_rdma_readiness(
    expect_ddp: bool = False,
    nodes: int = 1,
    env: dict[str, str] | None = None,
    ib_devs: list[str] | None = None,
    net_states: dict[str, str] | None = None,
    memlock_soft_bytes: int | None = None,
    nccl_version: str | tuple[int, ...] | None = None,
    gid_tables: dict[str, dict[int, dict[str, str]]] | None = None,
) -> dict[str, Any]:
    env = env if env is not None else dict(os.environ)
    if nodes < 2 and expect_ddp:
        nodes = 2
    need_rdma = expect_ddp or nodes >= 2

    synthetic_ib = ib_devs is not None
    if ib_devs is None:
        ib_dir = pathlib.Path("/dev/infiniband")
        ib_devs = sorted(p.name for p in ib_dir.iterdir()) if ib_dir.exists() else []
    if gid_tables is None and not synthetic_ib:
        gid_tables = _read_sysfs_gid_tables()
    if net_states is None:
        net_states = {}
        net_root = pathlib.Path("/sys/class/net")
        if net_root.exists():
            for p in sorted(net_root.iterdir()):
                op = p / "operstate"
                if op.exists():
                    net_states[p.name] = op.read_text(encoding="utf-8").strip().lower()
    if memlock_soft_bytes is None:
        memlock_soft_bytes, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)

    ver = _parse_version_tuple(nccl_version)
    if ver is None and (not synthetic_ib or "NCCL_VERSION" in env or "TORCH_NCCL_VERSION" in env):
        ver = detect_nccl_version(env)
    auto_gid_supported = (ver is None) or (ver >= (2, 21))
    raw_gid = env.get("NCCL_IB_GID_INDEX", "").strip()
    gid_mode = "auto" if (not raw_gid or raw_gid.upper() == "AUTO" or raw_gid == "-1") else "explicit"

    warnings: list[str] = []
    fixes: list[str] = []
    uverbs = [d for d in ib_devs if d.startswith("uverbs")]
    suggested_oob = _suggest_oob_interfaces(net_states)
    oob_hint = suggested_oob[0] if suggested_oob else "<active_lan_interface>"

    if need_rdma:
        min_uverbs = 4 if nodes >= 3 else 1
        if len(uverbs) < min_uverbs or "rdma_cm" not in ib_devs:
            warnings.append(
                f"MISSING_INFINIBAND_DEVICES:found={ib_devs}_need_rdma_cm_and_{min_uverbs}_uverbs"
            )
            fixes.append(
                "Expose ConnectX-7 devices to Docker: --device=/dev/infiniband/rdma_cm --device=/dev/infiniband/uverbs0 (add uverbs1..3 for dual-port rings)."
            )
        if memlock_soft_bytes != resource.RLIM_INFINITY and memlock_soft_bytes < 1024 * 1024 * 1024:
            warnings.append(f"LOW_MEMLOCK_ULIMIT:bytes={memlock_soft_bytes}_pass_--ulimit_memlock=-1")
            fixes.append("Raise memlock limit: --ulimit memlock=-1 (or ulimit -l unlimited).")

        oob_if = env.get("NCCL_SOCKET_IFNAME", "")
        if oob_if:
            for iface in oob_if.split(","):
                iface = iface.strip()
                st = net_states.get(iface)
                if st == "down":
                    warnings.append(f"OOB_INTERFACE_DOWN:{iface}_is_DOWN_use_{oob_hint}_for_TCPStore_OOB")
                    fixes.append(f"Set NCCL_SOCKET_IFNAME={oob_hint} (interface {iface} is currently DOWN).")
        else:
            warnings.append(f"MISSING_NCCL_SOCKET_IFNAME:set_NCCL_SOCKET_IFNAME={oob_hint}_for_multi_node_OOB")
            fixes.append(f"Export NCCL_SOCKET_IFNAME={oob_hint} for multi-node bootstrap traffic.")

        if nodes >= 3 and env.get("NCCL_IB_MERGE_NICS") != "0":
            warnings.append("MISSING_NCCL_IB_MERGE_NICS_0:set_NCCL_IB_MERGE_NICS=0_on_dual_port_CX7")
            fixes.append("Export NCCL_IB_MERGE_NICS=0 for switchless dual-port ConnectX-7 rings.")

        if gid_mode == "auto":
            if not auto_gid_supported and ver is not None:
                ver_str = ".".join(map(str, ver))
                warnings.append(
                    f"MISSING_NCCL_IB_GID_INDEX:nccl_{ver_str}_requires_explicit_RoCEv2_NCCL_IB_GID_INDEX"
                )
                fixes.append(
                    "Set NCCL_IB_GID_INDEX to your IPv4 RoCEv2 GID index from show_gids (often 3), or upgrade to NCCL >= 2.21 for automatic GID selection."
                )
        else:
            if not raw_gid.isdigit():
                warnings.append(f"INVALID_NCCL_IB_GID_INDEX:{raw_gid}_must_be_non_negative_integer_or_AUTO")
                fixes.append(
                    "Unset NCCL_IB_GID_INDEX (recommended on NCCL >= 2.21) or pass a valid RoCEv2 GID index from show_gids."
                )
            elif gid_tables:
                idx = int(raw_gid)
                hca_filter = env.get("NCCL_IB_HCA", "").strip()
                checked_hcas = list(gid_tables.keys())
                if hca_filter and not hca_filter.startswith("^"):
                    wanted = [
                        tok.strip().lstrip("=").split(":", 1)[0].strip()
                        for tok in hca_filter.split(",")
                        if tok.strip()
                    ]
                    matched = [h for h in checked_hcas if any(h == w or h.startswith(w) for w in wanted)]
                    if matched:
                        checked_hcas = matched
                bad_hcas: list[str] = []
                for hca in checked_hcas:
                    entry = gid_tables.get(hca, {}).get(idx)
                    if not entry:
                        bad_hcas.append(hca)
                        continue
                    gid_val = str(entry.get("gid", "")).strip()
                    gtype = str(entry.get("type", "")).strip().lower()
                    is_zero = (not gid_val) or (set(gid_val.replace(":", "")) <= {"0"})
                    is_roce_v1 = ("roce v1" in gtype) and ("roce v2" not in gtype)
                    if is_zero or is_roce_v1:
                        bad_hcas.append(hca)
                if bad_hcas:
                    warnings.append(
                        f"INVALID_NCCL_IB_GID_INDEX:index_{idx}_not_valid_RoCEv2_on_{','.join(bad_hcas)}"
                    )
                    fixes.append(
                        "Unset NCCL_IB_GID_INDEX so NCCL >= 2.21 selects the RoCEv2 GID per device automatically, or inspect show_gids across all ports."
                    )

    return {
        "nodes_checked": nodes,
        "uverbs_found": uverbs,
        "memlock_unlimited": memlock_soft_bytes == resource.RLIM_INFINITY or memlock_soft_bytes < 0,
        "suggested_oob_interfaces": suggested_oob,
        "net_states": net_states,
        "nccl_version": ".".join(map(str, ver)) if ver else None,
        "gid_selection_mode": gid_mode,
        "warnings": warnings,
        "fixes": fixes,
    }


MEASURED_CUBLASLT_NVFP4_BUILDS: dict[str, dict[str, Any]] = {
    "13.1.1.3": {
        "recorded_runtime_version": 130101,
        "status": "tested_wide_k_streamk_top1",
        "wide_k_top1_algo": 70,
        "wide_k_top1_splitk": -2,
        "wide_k_within_build_alt_speedup_range": "2.00x-3.00x",
        "summary": (
            "In our 7-case standalone GB10 (sm_121) cuBLASLt NVFP4 (VEC16_UE4M3, TN, 32 MiB workspace) "
            "microbenchmark adapted from NVIDIA/CUDALibrarySamples#401, libcublasLt.so.13.1.1.3 "
            "(recorded cublasLtGetVersion()=130101) ranked Stream-K (algo=70, splitK=-2) first on all 6 "
            "wide-K (K > M) cases (101.53-137.62 TFLOP/s), while the best returned splitK=1 candidate in "
            "the same heuristic call reached 275.70-333.65 TFLOP/s (2.00x-3.00x within 13.1.1.3); on the "
            "tall-M control (32768, 4096, 5376) BF16, Stream-K (#5, splitK=-2) beat #0 (333.66 vs "
            "285.30 TFLOP/s, 1.17x)."
        ),
    },
    "13.8.1.7": {
        "recorded_runtime_version": 130801,
        "status": "tested_wide_k_splitk1_top1",
        "wide_k_top1_algo": 67,
        "wide_k_top1_splitk": 1,
        "wide_k_within_build_alt_speedup_range": "1.00x-1.10x",
        "summary": (
            "On the same 6 tested wide-K GB10 NVFP4 GEMM cases, libcublasLt.so.13.8.1.7 "
            "(recorded cublasLtGetVersion()=130801) ranked algo=67, splitK=1 first at 323.20-348.22 TFLOP/s "
            "(and algo=70, splitK=1 first at 351.61 TFLOP/s on the tall-M control); another returned "
            "splitK=1 candidate still beat #0 on 5 of 6 wide-K cases, gaining up to 9.8% on "
            "(5376, 4096, 16384) BF16 (332.86 to 365.51 TFLOP/s) and reaching up to 368.75 TFLOP/s "
            "peak throughput on (4096, 4096, 14336) BF16 (+5.9%)."
        ),
    },
}

_CUBLASLT_FILE_VER_RE = re.compile(r"libcublasLt\.so\.(\d+\.\d+\.\d+(?:\.\d+)?)$")
_CUBLASLT_DOTTED_VER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?$")


def parse_cublaslt_version(raw: str | None) -> dict[str, Any] | None:
    """Parse a 3/4-part cuBLASLt version string or 6-digit CUBLAS_VERSION integer.

    Static parsing never executes cublasLtGetVersion(): dotted strings yield an
    inferred CUBLAS_VERSION integer (MAJOR*10000 + MINOR*100 + PATCH), while a
    6-digit integer decodes MAJOR.MINOR.PATCH with unknown 4th build digit.
    Rejects 2-part CUDA toolkit versions (e.g. '13.4'), 5-digit cudaRuntimeGetVersion()
    integers (e.g. '13040'), GPU driver versions (e.g. '580.196.07'), and model names.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if s.isdigit():
        if len(s) != 6:
            return None
        val = int(s)
        major = val // 10000
        minor = (val % 10000) // 100
        patch = val % 100
        if not (10 <= major < 100):
            return None
        return {
            "version": f"{major}.{minor}.{patch}",
            "major": major,
            "minor": minor,
            "patch": patch,
            "build": None,
            "inferred_version_int": val,
            "supplied_version_int": val,
            "observed_runtime_version_int": None,
            "observed_runtime_query": False,
            "build_known": False,
            "input_kind": "runtime_integer",
        }
    m = _CUBLASLT_DOTTED_VER_RE.match(s)
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= major < 100 and 0 <= minor < 100 and 0 <= patch < 100):
        return None
    build_s = m.group(4)
    build = int(build_s) if build_s is not None else None
    inferred_int = major * 10000 + minor * 100 + patch
    ver_str = f"{major}.{minor}.{patch}.{build}" if build is not None else f"{major}.{minor}.{patch}"
    return {
        "version": ver_str,
        "major": major,
        "minor": minor,
        "patch": patch,
        "build": build,
        "inferred_version_int": inferred_int,
        "supplied_version_int": None,
        "observed_runtime_version_int": None,
        "observed_runtime_query": False,
        "build_known": build is not None,
        "input_kind": "full_build" if build is not None else "three_part_version",
    }


def _extract_wheel_cublas_version(real_path: pathlib.Path) -> str | None:
    """Resolve version for an unversioned wheel file (e.g. nvidia/cu13/lib/libcublasLt.so.13)
    only when verified against an installed nvidia_cublas*.dist-info/RECORD entry and file size.
    """
    try:
        st_size = real_path.stat().st_size
    except OSError:
        return None
    parents = list(real_path.parents)[:5]
    for site_dir in parents:
        if not site_dir.is_dir():
            continue
        try:
            dist_dirs = sorted(site_dir.glob("nvidia_cublas*.dist-info"))
        except OSError:
            continue
        if not dist_dirs:
            continue
        try:
            rel_posix = real_path.relative_to(site_dir).as_posix()
        except ValueError:
            continue
        for dist_dir in dist_dirs:
            rec_file = dist_dir / "RECORD"
            meta_file = dist_dir / "METADATA"
            if not (rec_file.is_file() and meta_file.is_file()):
                continue
            try:
                rec_lines = rec_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            matched_record = False
            for ln in rec_lines:
                parts = ln.strip().split(",")
                if not parts or parts[0] != rel_posix:
                    continue
                if len(parts) >= 3 and parts[2].strip().isdigit():
                    if int(parts[2].strip()) != st_size:
                        continue
                matched_record = True
                break
            if not matched_record:
                continue
            try:
                with meta_file.open("r", encoding="utf-8", errors="ignore") as fh:
                    meta_head = fh.read(4096)
            except OSError:
                continue
            m_ver = re.search(r"^Version:\s*(\S+)", meta_head, flags=re.MULTILINE)
            if m_ver:
                return m_ver.group(1).strip()
    return None


def inspect_cublaslt_library_file(
    path: pathlib.Path,
    origin: str = "explicit_lib",
) -> dict[str, Any]:
    """Identify a libcublasLt shared object from static filename/wheel metadata without dlopen."""
    req_str = str(path)
    if not os.path.lexists(req_str) or not path.exists():
        return {
            "path": req_str,
            "resolved_path": None,
            "exists": False,
            "valid_elf": False,
            "origin": origin,
            "version": None,
            "inferred_version_int": None,
            "observed_runtime_version_int": None,
            "observed_runtime_query": False,
            "build_known": False,
            "version_source": "missing",
        }
    real_p = pathlib.Path(os.path.realpath(req_str))
    if not real_p.is_file():
        return {
            "path": req_str,
            "resolved_path": str(real_p),
            "exists": False,
            "valid_elf": False,
            "origin": origin,
            "version": None,
            "inferred_version_int": None,
            "observed_runtime_version_int": None,
            "observed_runtime_query": False,
            "build_known": False,
            "version_source": "not_regular_file",
        }
    try:
        with real_p.open("rb") as fh:
            magic = fh.read(4)
    except OSError:
        magic = b""
    valid_elf = magic == b"\x7fELF"
    if not valid_elf:
        return {
            "path": req_str,
            "resolved_path": str(real_p),
            "exists": True,
            "valid_elf": False,
            "origin": origin,
            "version": None,
            "inferred_version_int": None,
            "observed_runtime_version_int": None,
            "observed_runtime_query": False,
            "build_known": False,
            "version_source": "invalid_elf",
        }

    parsed: dict[str, Any] | None = None
    version_source = "unversioned_soname"
    for candidate_name in (real_p.name, path.name):
        m = _CUBLASLT_FILE_VER_RE.search(candidate_name)
        if m:
            parsed = parse_cublaslt_version(m.group(1))
            if parsed:
                version_source = "resolved_filename"
                break

    if parsed is None:
        wheel_ver = _extract_wheel_cublas_version(real_p)
        if wheel_ver:
            parsed = parse_cublaslt_version(wheel_ver)
            if parsed:
                version_source = "wheel_dist_info"

    return {
        "path": req_str,
        "resolved_path": str(real_p),
        "exists": True,
        "valid_elf": True,
        "origin": origin,
        "version": parsed["version"] if parsed else None,
        "inferred_version_int": parsed["inferred_version_int"] if parsed else None,
        "observed_runtime_version_int": None,
        "observed_runtime_query": False,
        "build_known": bool(parsed["build_known"]) if parsed else False,
        "version_source": version_source,
    }


def discover_installed_cublaslt_libraries(
    in_container: bool = False,
    env: dict[str, str] | None = None,
    search_dirs: list[tuple[str, pathlib.Path]] | None = None,
) -> list[dict[str, Any]]:
    """Passively scan standard library locations for installed libcublasLt.so files."""
    env_map = env if env is not None else dict(os.environ)
    if search_dirs is None:
        dirs: list[tuple[str, pathlib.Path]] = []
        ld_path = env_map.get("LD_LIBRARY_PATH", "")
        for raw_d in ld_path.split(":"):
            raw_d = raw_d.strip()
            if raw_d:
                dirs.append(("ld_library_path", pathlib.Path(raw_d)))

        seen_sp: set[str] = set()
        sp_candidates: list[str] = []
        for key in ("purelib", "platlib"):
            sp = sysconfig.get_path(key)
            if sp:
                sp_candidates.append(sp)
        for p_entry in sys.path:
            if p_entry and p_entry.endswith(("site-packages", "dist-packages")):
                sp_candidates.append(p_entry)
        for sp in sp_candidates:
            if sp not in seen_sp:
                seen_sp.add(sp)
                sp_p = pathlib.Path(sp)
                for sub in ("cu13", "cublas", "cu12"):
                    dirs.append(("python_wheel", sp_p / "nvidia" / sub / "lib"))

        sys_origin = "container_system_lib" if in_container else "host_system_lib"
        for arch_dir in ("aarch64-linux-gnu", "x86_64-linux-gnu"):
            base = pathlib.Path("/usr/lib") / arch_dir
            dirs.append((sys_origin, base / "libcublas" / "13"))
            dirs.append((sys_origin, base / "libcublas" / "12"))
            dirs.append((sys_origin, base))

        cuda_origin = "container_cuda" if in_container else "host_cuda"
        cuda_roots = [pathlib.Path("/usr/local/cuda")]
        usr_local = pathlib.Path("/usr/local")
        if usr_local.is_dir():
            try:
                cuda_roots.extend(sorted(usr_local.glob("cuda-*")))
            except OSError:
                pass
        for cr in cuda_roots:
            dirs.append((cuda_origin, cr / "targets" / "sbsa-linux" / "lib"))
            dirs.append((cuda_origin, cr / "targets" / "x86_64-linux" / "lib"))
            dirs.append((cuda_origin, cr / "lib64"))
        search_dirs = dirs

    found: list[dict[str, Any]] = []
    seen_resolved: set[str] = set()
    soname_re = re.compile(r"^libcublasLt\.so(?:\.\d+)*$")
    large_multiarch_names = {"aarch64-linux-gnu", "x86_64-linux-gnu"}
    for origin, d in search_dirs:
        if not d.is_dir():
            continue
        direct_hits = [
            d / name
            for name in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so")
            if os.path.lexists(d / name)
        ]
        if direct_hits or d.name in large_multiarch_names:
            entries = direct_hits
        else:
            try:
                entries = sorted(
                    (p for p in d.iterdir() if soname_re.match(p.name)),
                    key=lambda p: (len(p.name), p.name),
                )
            except OSError:
                continue
        for cand in entries:
            info = inspect_cublaslt_library_file(cand, origin=origin)
            if not info["valid_elf"] or not info["resolved_path"]:
                continue
            if info["resolved_path"] in seen_resolved:
                continue
            seen_resolved.add(info["resolved_path"])
            found.append(info)
    return found


def inspect_proc_maps_cublaslt(
    pid: int,
    proc_root: pathlib.Path = pathlib.Path("/proc"),
    maps_text: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Read /proc/<pid>/maps without touching the process to see mapped libcublasLt files."""
    if maps_text is None:
        maps_file = proc_root / str(pid) / "maps"
        try:
            maps_text = maps_file.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            return [], str(exc)

    mapped_paths: list[tuple[str, bool]] = []
    seen_paths: set[str] = set()
    for ln in maps_text.splitlines():
        parts = ln.strip().split(None, 5)
        if len(parts) < 6:
            continue
        raw_path = parts[5].strip()
        deleted = False
        if raw_path.endswith(" (deleted)"):
            raw_path = raw_path[: -len(" (deleted)")].strip()
            deleted = True
        base_name = pathlib.Path(raw_path).name
        if not base_name.startswith("libcublasLt.so"):
            continue
        if raw_path not in seen_paths:
            seen_paths.add(raw_path)
            mapped_paths.append((raw_path, deleted))

    results: list[dict[str, Any]] = []
    for mp, deleted in mapped_paths:
        origin = f"pid:{pid}"
        inspected: dict[str, Any] | None = None
        if maps_text is not None:
            # Pure text fixture or cross-namespace fallback: inspect only if path does not rely on host '/'.
            proc_ns_candidate = proc_root / str(pid) / "root" / mp.lstrip("/")
            if proc_ns_candidate.exists():
                inspected = inspect_cublaslt_library_file(proc_ns_candidate, origin=origin)
        else:
            proc_ns_candidate = proc_root / str(pid) / "root" / mp.lstrip("/")
            if proc_ns_candidate.exists():
                inspected = inspect_cublaslt_library_file(proc_ns_candidate, origin=origin)
            elif pathlib.Path(mp).exists():
                inspected = inspect_cublaslt_library_file(pathlib.Path(mp), origin=origin)

        if inspected and inspected["valid_elf"]:
            inspected["mapped_path"] = mp
            inspected["deleted"] = deleted
            if not inspected["version"]:
                m = _CUBLASLT_FILE_VER_RE.search(pathlib.Path(mp).name)
                if m:
                    parsed = parse_cublaslt_version(m.group(1))
                    if parsed:
                        inspected["version"] = parsed["version"]
                        inspected["inferred_version_int"] = parsed["inferred_version_int"]
                        inspected["build_known"] = parsed["build_known"]
                        inspected["version_source"] = "proc_maps_filename"
            results.append(inspected)
            continue

        m = _CUBLASLT_FILE_VER_RE.search(pathlib.Path(mp).name)
        parsed = parse_cublaslt_version(m.group(1)) if m else None
        results.append(
            {
                "path": mp,
                "resolved_path": mp,
                "mapped_path": mp,
                "deleted": deleted,
                "exists": False,
                "valid_elf": True,
                "origin": origin,
                "version": parsed["version"] if parsed else None,
                "inferred_version_int": parsed["inferred_version_int"] if parsed else None,
                "observed_runtime_version_int": None,
                "observed_runtime_query": False,
                "build_known": bool(parsed["build_known"]) if parsed else False,
                "version_source": "proc_maps_filename" if parsed else "unversioned_proc_maps_path",
            }
        )
    return results, None


def _classify_cublaslt_build(info: dict[str, Any] | None) -> str:
    if not info or not info.get("version"):
        return "unknown_version"
    ver = str(info["version"])
    rt = info.get("inferred_version_int")
    if info.get("build_known"):
        measured = MEASURED_CUBLASLT_NVFP4_BUILDS.get(ver)
        return str(measured["status"]) if measured else "untested_version"
    if rt == 130101:
        return "runtime_130101_matches_tested_13_1_1_series"
    if rt == 130801:
        return "runtime_130801_matches_tested_13_8_1_series"
    return "untested_version"


def check_cublaslt_nvfp4(
    cublaslt_lib: str = "",
    cublaslt_pid: int = 0,
    cublaslt_version: str = "",
    in_container: bool | None = None,
    env: dict[str, str] | None = None,
    search_dirs: list[tuple[str, pathlib.Path]] | None = None,
    proc_root: pathlib.Path = pathlib.Path("/proc"),
    proc_maps_text: str | None = None,
) -> dict[str, Any]:
    """Read-only GB10 cuBLASLt NVFP4 wide-K heuristic advisory check.

    Distinguishes installed host/container libraries, explicit file paths,
    user-supplied version strings, and /proc/<pid>/maps process mappings.
    Never loads shared objects, never initializes CUDA, never claims that
    static identification proves NVFP4 execution or algorithm selection, and
    never fails a health check (warnings is always empty).
    """
    env_map = env if env is not None else dict(os.environ)
    if in_container is None:
        in_container = pathlib.Path("/.dockerenv").exists()

    installed_libs = discover_installed_cublaslt_libraries(
        in_container=in_container,
        env=env_map,
        search_dirs=search_dirs,
    )

    explicit_lib = cublaslt_lib.strip()
    explicit_ver = cublaslt_version.strip()
    has_pid = cublaslt_pid > 0 or proc_maps_text is not None
    selectors_used = int(bool(explicit_lib)) + int(bool(has_pid)) + int(bool(explicit_ver))

    manual_steps = [
        "Inspect which libcublasLt file a running process actually maps (read-only): python3 spark_doctor.py --cublaslt-pid <PID> (or awk '/libcublasLt/ {print $NF}' /proc/<PID>/maps | sort -u).",
        "Inspect a specific library file or container symlink without starting a GPU job: python3 spark_doctor.py --cublaslt-lib /path/to/libcublasLt.so.13",
        "To observe live cuBLASLt heuristic selection rather than static file metadata, run a single short test call with CUBLASLT_LOG_LEVEL=4 CUBLASLT_LOG_FILE=/tmp/cublaslt.log and check whether wide-K NVFP4 GEMMs invoke cublasLtMatmulAlgoGetHeuristic and pick splitK=-2.",
    ]

    evidence_kind = "container_install_scan" if in_container else "host_install_scan"
    active_lib: dict[str, Any] | None = None
    status = "not_found"
    uncertainty: str | None = None
    advisories: list[str] = []
    fixes: list[str] = []

    if selectors_used > 1:
        evidence_kind = "conflicting_selectors"
        status = "ambiguous"
        uncertainty = (
            "Multiple explicit inputs (--cublaslt-pid, --cublaslt-lib, --cublaslt-version) were "
            "provided at once; pass a single input."
        )
        advisories.append("CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:multiple_explicit_selectors")
    elif has_pid:
        evidence_kind = "process_mapped_library"
        pid_libs, err = inspect_proc_maps_cublaslt(
            cublaslt_pid, proc_root=proc_root, maps_text=proc_maps_text
        )
        if err is not None:
            status = "not_found"
            uncertainty = f"Could not read /proc/{cublaslt_pid}/maps ({err}); mapped cuBLASLt build is unknown."
            advisories.append(f"CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:pid_{cublaslt_pid}_maps_unreadable")
        elif not pid_libs:
            status = "not_found"
            uncertainty = (
                f"Process {cublaslt_pid} currently has no libcublasLt.so entry in /proc/{cublaslt_pid}/maps "
                "(it may not use cuBLASLt or has not loaded it yet)."
            )
            advisories.append(f"CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:pid_{cublaslt_pid}_no_cublaslt_mapped")
        elif len({x.get("version") or x.get("resolved_path") for x in pid_libs}) > 1:
            status = "ambiguous"
            uncertainty = f"Process {cublaslt_pid} maps multiple distinct libcublasLt files."
            advisories.append(f"CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:pid_{cublaslt_pid}_multiple_libs")
        else:
            active_lib = pid_libs[0]
            status = _classify_cublaslt_build(active_lib)
            if status == "unknown_version":
                uncertainty = (
                    f"Process {cublaslt_pid} maps an unversioned SONAME ({active_lib.get('mapped_path')}) "
                    "without verified build metadata; refusing to dlopen unknown binary or infer from CUDA/driver version."
                )
                advisories.append(f"CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:pid_{cublaslt_pid}_unknown_build")
            elif not active_lib.get("build_known"):
                uncertainty = (
                    f"Process {cublaslt_pid} maps 3-part version {active_lib['version']} "
                    f"(inferred CUBLAS_VERSION {active_lib['inferred_version_int']}) without the 4th build digit; "
                    "a mapped library also does not prove the process ran NVFP4 GEMMs."
                )
            else:
                uncertainty = (
                    f"Shows libcublasLt mapped in /proc/{cublaslt_pid}/maps (version inferred from filename/metadata, "
                    "not queried via cublasLtGetVersion()); mapping alone does not prove the process ran NVFP4 GEMMs "
                    "or selected a specific algorithm."
                )
    elif explicit_lib:
        evidence_kind = "explicit_file_path"
        info = inspect_cublaslt_library_file(pathlib.Path(explicit_lib), origin="explicit_lib")
        if not info["exists"]:
            status = "not_found"
            uncertainty = f"Specified cuBLASLt file path does not exist: {explicit_lib}"
            advisories.append("CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:explicit_lib_not_found")
        elif not info["valid_elf"]:
            status = "unknown_version"
            uncertainty = f"Specified path is not a valid ELF shared object: {explicit_lib}"
            advisories.append("CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:explicit_lib_not_elf")
        else:
            active_lib = info
            status = _classify_cublaslt_build(active_lib)
            if status == "unknown_version":
                uncertainty = (
                    f"File {info['resolved_path']} carries only an unversioned SONAME without verified wheel "
                    "RECORD metadata; refusing to dlopen unknown binary or infer from CUDA/driver version."
                )
                advisories.append("CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:explicit_lib_unversioned_soname")
            elif not active_lib.get("build_known"):
                uncertainty = (
                    f"File exposes 3-part version {active_lib['version']} "
                    f"(inferred CUBLAS_VERSION {active_lib['inferred_version_int']}) without the 4th build digit; "
                    "inspecting a file on disk does not show whether a workload loads it or runs NVFP4 GEMMs."
                )
            else:
                uncertainty = (
                    "Version inferred statically from file/wheel metadata without calling cublasLtGetVersion(); "
                    "inspecting a file path does not prove a workload loads this file or runs NVFP4 GEMMs."
                )
    elif explicit_ver:
        evidence_kind = "user_supplied_version"
        parsed = parse_cublaslt_version(explicit_ver)
        if parsed is None:
            status = "unknown_version"
            uncertainty = (
                f"Cannot parse '{explicit_ver}' as a 3/4-part cuBLASLt version or 6-digit CUBLAS_VERSION "
                "integer; refusing to infer a cuBLASLt build from a driver version, 2-part CUDA version, or model name."
            )
            advisories.append("CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY:invalid_explicit_version")
        else:
            src_kind = (
                "user_supplied_runtime_integer"
                if parsed["input_kind"] == "runtime_integer"
                else "user_supplied_version"
            )
            active_lib = {
                "path": None,
                "resolved_path": None,
                "exists": None,
                "valid_elf": None,
                "origin": "user_supplied_version",
                "version": parsed["version"],
                "inferred_version_int": parsed["inferred_version_int"],
                "supplied_version_int": parsed["supplied_version_int"],
                "observed_runtime_version_int": None,
                "observed_runtime_query": False,
                "build_known": parsed["build_known"],
                "version_source": src_kind,
            }
            status = _classify_cublaslt_build(active_lib)
            if not parsed["build_known"]:
                uncertainty = (
                    f"Evaluated user-supplied input '{explicit_ver}' (decoded to {parsed['version']}, "
                    f"CUBLAS_VERSION {parsed['inferred_version_int']}); omits the 4th build digit and does not "
                    "inspect any local file or running process."
                )
            elif parsed["version"] == "13.8.0.1":
                uncertainty = (
                    "Evaluated user-supplied version 13.8.0.1 (inferred CUBLAS_VERSION 130800, untested); note "
                    "that cublasLtGetVersion()=130801 decodes to 13.8.1 (for example libcublasLt.so.13.8.1.7)."
                )
            else:
                uncertainty = (
                    f"Evaluated user-supplied version '{explicit_ver}' without inspecting local files or running "
                    "processes; does not prove a workload loads this build or executes NVFP4 GEMMs."
                )
    else:
        if not installed_libs:
            status = "not_found"
            uncertainty = (
                "No local libcublasLt.so found in standard paths; workload library is unknown because "
                "containers or custom environments may bundle their own copy."
            )
        else:
            distinct_keys = {(x["version"] or f"unknown:{x['resolved_path']}") for x in installed_libs}
            if len(distinct_keys) > 1:
                status = "ambiguous"
                desc = ", ".join(
                    f"{x['version'] or 'unknown'} [{x['origin']}]" for x in installed_libs
                )
                uncertainty = (
                    f"Multiple distinct installed libcublasLt builds found ({desc}), and containers may "
                    "bundle a separate library; host/environment scan cannot tell which library a workload uses."
                )
                if any(
                    x.get("version") == "13.1.1.3" or x.get("inferred_version_int") == 130101
                    for x in installed_libs
                ):
                    advisories.append(
                        "CUBLASLT_NVFP4_AMBIGUOUS_INSTALLED_LIBS_ADVISORY:13.1.1.3_present_among_multiple_local_builds"
                    )
                    fixes.append(
                        "Check which libcublasLt file a running process actually maps (read-only): "
                        "python3 spark_doctor.py --cublaslt-pid <PID> (or inspect a file with --cublaslt-lib /path/to/libcublasLt.so.13)."
                    )
            else:
                active_lib = installed_libs[0]
                status = _classify_cublaslt_build(active_lib)
                if status == "unknown_version":
                    uncertainty = (
                        f"Found {active_lib['resolved_path']} without versioned filename or wheel RECORD metadata; "
                        "refusing to dlopen unknown binary or infer from CUDA/driver version."
                    )
                elif not in_container:
                    uncertainty = (
                        "Host installation scan only (version inferred statically from filename/wheel metadata); "
                        "containers and separate virtualenvs often load their own libcublasLt.so.13, and installation "
                        "alone does not prove a workload runs NVFP4 GEMMs."
                    )
                else:
                    uncertainty = (
                        "Container installation scan only (version inferred statically from filename/wheel metadata); "
                        "pass --cublaslt-pid <PID> to check which library a live process maps."
                    )

    host_workload_disagreement = False
    if selectors_used == 1 and active_lib and active_lib.get("inferred_version_int") is not None and installed_libs:
        if active_lib.get("build_known"):
            installed_vers = [x["version"] for x in installed_libs if x.get("version")]
            host_workload_disagreement = any(v != active_lib["version"] for v in installed_vers)
        else:
            installed_rts = [
                x["inferred_version_int"]
                for x in installed_libs
                if x.get("inferred_version_int") is not None
            ]
            host_workload_disagreement = any(
                rt != active_lib["inferred_version_int"] for rt in installed_rts
            )

    if status in ("tested_wide_k_streamk_top1", "runtime_130101_matches_tested_13_1_1_series"):
        ver_label = active_lib["version"] if active_lib else "13.1.1"
        rt_label = active_lib["inferred_version_int"] if active_lib else 130101
        advisories.append(
            f"CUBLASLT_NVFP4_WIDE_K_STREAMK_ADVISORY:source={evidence_kind}_version={ver_label}_cublas_version={rt_label}_wide_k_top1_splitk=-2_2.00x_to_3.00x_slower_within_13.1.1.3_gemm"
        )
        if evidence_kind in ("host_install_scan", "container_install_scan"):
            fixes.append(
                "Check which libcublasLt file your running process or container actually maps (read-only): "
                "python3 spark_doctor.py --cublaslt-pid <PID> (or inspect a file with --cublaslt-lib /path/to/libcublasLt.so.13)."
            )
        else:
            fixes.append(
                "Identifying cuBLASLt 13.1.1.3 does not by itself prove NVFP4 heuristic use; to inspect live "
                "heuristic selection on a short test call, run with CUBLASLT_LOG_LEVEL=4 "
                "CUBLASLT_LOG_FILE=/tmp/cublaslt.log and check whether wide-K NVFP4 GEMMs pick splitK=-2."
            )

    scope_notes = {
        "host_install_scan": (
            "Host scan shows local library installations only; containers or virtualenvs may load a different "
            "build, and installation does not prove a workload ran NVFP4 GEMMs or experienced a slowdown."
        ),
        "container_install_scan": (
            "Container scan shows installed libraries only; it does not prove a process mapped this file, ran "
            "NVFP4 GEMMs, selected an algorithm, or experienced a slowdown."
        ),
        "user_supplied_version": (
            "Evaluates user-supplied version input only; it does not inspect local processes or prove a workload "
            "loaded this build, ran NVFP4 GEMMs, or experienced a slowdown."
        ),
        "explicit_file_path": (
            "Identifies an explicit library file on disk without loading it; it does not prove a workload mapped "
            "this file, ran NVFP4 GEMMs, selected an algorithm, or experienced a slowdown."
        ),
        "process_mapped_library": (
            "Shows a library mapped in /proc/<PID>/maps by that process; mapping alone does not prove the process "
            "ran NVFP4 GEMMs, called top-1 heuristics, selected a particular algorithm, or experienced a slowdown."
        ),
        "conflicting_selectors": "Conflicting explicit inputs prevented single-target evaluation.",
    }

    if status == "tested_wide_k_streamk_top1":
        explanation = MEASURED_CUBLASLT_NVFP4_BUILDS["13.1.1.3"]["summary"]
    elif status == "runtime_130101_matches_tested_13_1_1_series":
        explanation = (
            "CUBLAS_VERSION 130101 corresponds to cuBLASLt 13.1.1 (4th build digit unknown; tested build was 13.1.1.3). "
            + MEASURED_CUBLASLT_NVFP4_BUILDS["13.1.1.3"]["summary"]
        )
    elif status == "tested_wide_k_splitk1_top1":
        explanation = MEASURED_CUBLASLT_NVFP4_BUILDS["13.8.1.7"]["summary"]
    elif status == "runtime_130801_matches_tested_13_8_1_series":
        explanation = (
            "CUBLAS_VERSION 130801 decodes to cuBLASLt 13.8.1 (not 13.8.0.1, which is 130800; 4th build digit "
            "unknown; tested build was 13.8.1.7). "
            + MEASURED_CUBLASLT_NVFP4_BUILDS["13.8.1.7"]["summary"]
        )
    elif status == "untested_version" and active_lib:
        explanation = (
            f"cuBLASLt {active_lib['version']} (inferred CUBLAS_VERSION {active_lib['inferred_version_int']}) "
            "was not in spark-doctor's GB10 NVFP4 measurement set (only 13.1.1.3 and 13.8.1.7 were tested)."
        )
    elif status == "ambiguous":
        explanation = (
            "Multiple candidate cuBLASLt libraries or inputs exist; inspect a specific running PID or file path."
        )
    elif status == "unknown_version":
        explanation = (
            "Could not determine exact cuBLASLt build metadata statically without loading code or guessing from "
            "CUDA/driver versions."
        )
    else:
        explanation = "No local or target libcublasLt shared library was identified."

    return {
        "evidence_kind": evidence_kind,
        "evidence_scope_note": scope_notes[evidence_kind],
        "in_container": in_container,
        "observed_runtime_query": False,
        "proves_nvfp4_execution": False,
        "proves_algorithm_selection": False,
        "proves_slowdown": False,
        "status": status,
        "active_library": active_lib,
        "discovered_installed_libraries": installed_libs,
        "host_workload_disagreement": host_workload_disagreement,
        "uncertainty": uncertainty,
        "explanation": explanation,
        "manual_verification_steps": manual_steps,
        "warnings": [],
        "advisories": advisories,
        "fixes": fixes,
    }


def run_live_gpu_benchmarks() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        return {"gpu_available": False, "warnings": ["CUDA_UNAVAILABLE"], "fixes": []}

    props = torch.cuda.get_device_properties(0)
    cap = (props.major, props.minor)
    sms = props.multi_processor_count
    warnings: list[str] = []
    if cap == (12, 1) and sms < 80:
        warnings.append(
            f"GB10_SM121_DETECTED:SMs={sms}_Inductor_max_autotune_gemm_disabled_use_torch_compile_mode_default"
        )

    B, L, D, H = 16, 512, 512, 8
    hd = D // H
    x = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    class _PyRMS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(D))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            zf = z.float()
            return (zf * torch.rsqrt(zf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(z.dtype) * self.w

    py_rn = _PyRMS().cuda().bfloat16()
    cpp_rn = nn.RMSNorm(D, eps=1e-6).cuda().bfloat16()

    def _bench(fn, iters: int = 50) -> float:
        for _ in range(8):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    def _step_rn(m: nn.Module) -> None:
        y = m(x)
        y.sum().backward()
        x.grad = None

    t_py = _bench(lambda: _step_rn(py_rn))
    t_cpp = _bench(lambda: _step_rn(cpp_rn))

    q = torch.randn(B, H, L, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H, L, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H, L, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    doc_ids = torch.arange(L, device="cuda").unsqueeze(0).expand(B, L) // 170
    bmask_4d = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)).unsqueeze(1) & torch.tril(
        torch.ones(L, L, device="cuda", dtype=torch.bool)
    ).view(1, 1, L, L)

    def _sdpa_c() -> None:
        F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
        q.grad = k.grad = v.grad = None

    def _sdpa_4d() -> None:
        F.scaled_dot_product_attention(q, k, v, attn_mask=bmask_4d).sum().backward()
        q.grad = k.grad = v.grad = None

    t_sc = _bench(_sdpa_c, 40)
    t_s4 = _bench(_sdpa_4d, 40)

    t_flex: float | None = None
    flex_compile_s: float | None = None
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        t0 = time.perf_counter()
        bm = create_block_mask(
            lambda b, h, qi, kvi: (qi >= kvi) & (doc_ids[b, qi] == doc_ids[b, kvi]),
            B=B,
            H=None,
            Q_LEN=L,
            KV_LEN=L,
            device="cuda",
        )
        fa_c = torch.compile(flex_attention, mode="default")
        fa_c(q, k, v, block_mask=bm).sum().backward()
        torch.cuda.synchronize()
        flex_compile_s = round(time.perf_counter() - t0, 3)
        q.grad = k.grad = v.grad = None

        def _sflex() -> None:
            fa_c(q, k, v, block_mask=bm).sum().backward()
            q.grad = k.grad = v.grad = None

        t_flex = round(_bench(_sflex, 40), 3)
    except Exception as e:
        warnings.append(f"FLEX_ATTENTION_UNAVAILABLE:{e}")

    return {
        "gpu_name": props.name,
        "compute_capability": f"{cap[0]}.{cap[1]}",
        "sm_count": sms,
        "rmsnorm_py_ms": round(t_py, 3),
        "rmsnorm_aten_cpp_ms": round(t_cpp, 3),
        "rmsnorm_cpp_speedup_x": round(t_py / max(t_cpp, 1e-6), 2),
        "sdpa_is_causal_ms": round(t_sc, 3),
        "sdpa_4d_docmask_ms": round(t_s4, 3),
        "sdpa_4d_slowdown_x": round(t_s4 / max(t_sc, 1e-6), 2),
        "flex_attention_docmask_ms": t_flex,
        "flex_compile_sec": flex_compile_s,
        "flex_speedup_vs_4d_x": round(t_s4 / t_flex, 2) if t_flex else None,
        "warnings": warnings,
        "fixes": [],
    }


def run_doctor(args: argparse.Namespace) -> dict[str, Any]:
    uma = check_uma_memory(planned_job_gib=args.planned_job_gib)
    caches = check_triton_and_inductor_caches()
    rdma = check_cx7_rdma_readiness(
        expect_ddp=args.expect_ddp,
        nodes=args.nodes,
        nccl_version=getattr(args, "nccl_version", "") or None,
    )
    cublaslt = check_cublaslt_nvfp4(
        cublaslt_lib=getattr(args, "cublaslt_lib", "") or "",
        cublaslt_pid=int(getattr(args, "cublaslt_pid", 0) or 0),
        cublaslt_version=getattr(args, "cublaslt_version", "") or "",
    )

    hf = None
    if args.fetch_hf:
        cfg, idx = fetch_hf_metadata(args.fetch_hf)
        hf = check_hf_model_artifacts(
            cfg,
            idx,
            claimed_params_billions=args.claimed_params_b or None,
            installed_transformers=args.installed_transformers,
        )
    elif args.check_hf_config:
        cfg = json.loads(pathlib.Path(args.check_hf_config).read_text(encoding="utf-8"))
        idx = (
            json.loads(pathlib.Path(args.check_hf_index).read_text(encoding="utf-8"))
            if args.check_hf_index
            else None
        )
        hf = check_hf_model_artifacts(
            cfg,
            idx,
            claimed_params_billions=args.claimed_params_b or None,
            installed_transformers=args.installed_transformers,
        )

    gpu_bench = run_live_gpu_benchmarks() if args.bench_gpu else None

    all_warnings = (
        uma["warnings"]
        + caches["warnings"]
        + rdma["warnings"]
        + (hf["warnings"] if hf else [])
        + (gpu_bench["warnings"] if gpu_bench else [])
    )
    all_fixes: list[str] = []
    for section in (uma, caches, rdma, cublaslt, hf, gpu_bench):
        if section:
            for fx in section.get("fixes", []):
                if fx not in all_fixes:
                    all_fixes.append(fx)

    blocking = [w for w in all_warnings if not w.startswith("GB10_SM121_DETECTED")]
    advisories = (
        [w for w in all_warnings if w.startswith("GB10_SM121_DETECTED")]
        + uma.get("advisories", [])
        + cublaslt.get("advisories", [])
    )
    return {
        "ok": len(blocking) == 0,
        "blocking_warnings": blocking,
        "advisory_notes": advisories,
        "recommended_fixes": all_fixes,
        "uma_memory": uma,
        "compiler_caches": caches,
        "cx7_rdma": rdma,
        "cublaslt_nvfp4": cublaslt,
        "hf_checkpoint": hf,
        "gpu_microbench": gpu_bench,
    }


def format_human_report(res: dict[str, Any]) -> str:
    uma = res["uma_memory"]
    caches = res["compiler_caches"]
    rdma = res["cx7_rdma"]
    lines = ["spark-doctor (NVIDIA DGX Spark / GB10 preflight)"]

    if uma["warnings"]:
        lines.append(
            f"  [WARN] Unified memory: {uma['mem_available_gib']:.1f} GiB available, "
            f"{uma['mem_free_gib']:.1f} GiB free, {uma['page_cache_gib']:.1f} GiB page cache, "
            f"{uma['swap_used_gib']:.1f} GiB swap used"
        )
    elif uma["advisories"]:
        lines.append(
            f"  [INFO] Unified memory: {uma['mem_available_gib']:.1f} GiB available, "
            f"but only {uma['mem_free_gib']:.1f} GiB uncached free ({uma['page_cache_gib']:.1f} GiB page cache)"
        )
    else:
        lines.append(
            f"  [PASS] Unified memory: {uma['mem_available_gib']:.1f} GiB available "
            f"({uma['mem_free_gib']:.1f} GiB free, safe new GPU budget {uma['recommended_max_new_gpu_gib']:.1f} GiB; "
            f"vLLM cap {uma['recommended_vllm_gpu_memory_utilization']})"
        )

    if caches["warnings"]:
        lines.append(f"  [WARN] Compiler caches: {', '.join(caches['warnings'])}")
    else:
        lines.append(
            f"  [PASS] Compiler caches: writable ({caches['triton_cache_dir']})"
        )

    if rdma["nodes_checked"] >= 2:
        if rdma["warnings"]:
            lines.append(f"  [WARN] Multi-Spark RDMA ({rdma['nodes_checked']} nodes): {', '.join(rdma['warnings'])}")
        else:
            lines.append(
                f"  [PASS] Multi-Spark RDMA ({rdma['nodes_checked']} nodes): "
                f"{len(rdma['uverbs_found'])} uverbs devices, memlock ok"
            )
    else:
        lines.append(
            f"  [INFO] Single-Spark mode ({len(rdma['uverbs_found'])} ConnectX-7 uverbs detected; "
            f"pass --nodes 2 or --nodes 3 for multi-node checks)"
        )

    cb = res.get("cublaslt_nvfp4")
    if cb:
        st = cb["status"]
        ev_kind = cb.get("evidence_kind", "host_install_scan")
        act = cb.get("active_library") or {}
        ver = act.get("version")
        rt = act.get("inferred_version_int")
        vsrc = act.get("version_source", "")
        other_installed = [
            x["version"]
            for x in cb.get("discovered_installed_libraries", [])
            if x.get("version") and x.get("version") != ver
        ]
        diff_note = ""
        if cb.get("host_workload_disagreement") and other_installed:
            diff_note = f"; differs from installed {', '.join(dict.fromkeys(other_installed))}"

        ev_labels = {
            "host_install_scan": "host installation scan",
            "container_install_scan": "container installation scan",
            "user_supplied_version": "user-supplied version",
            "explicit_file_path": "explicit library file",
            "process_mapped_library": "process memory map",
            "conflicting_selectors": "conflicting inputs",
        }
        ev_label = ev_labels.get(ev_kind, ev_kind)

        if vsrc == "user_supplied_runtime_integer":
            ver_desc = f"{ver} (decoded from user-supplied integer {rt}, build digit unknown{diff_note})"
        elif not act.get("build_known"):
            ver_desc = f"{ver} (inferred CUBLAS_VERSION {rt}, build digit unknown{diff_note})"
        else:
            ver_desc = f"{ver} (inferred CUBLAS_VERSION {rt}{diff_note})"

        if st in ("tested_wide_k_splitk1_top1", "runtime_130801_matches_tested_13_8_1_series"):
            lines.append(
                f"  [INFO] cuBLASLt NVFP4 ({ev_label}): {ver_desc} — "
                "ranked splitK=1 first on 6 tested GB10 wide-K NVFP4 cases "
                "(another candidate beat #0 by up to 9.8%; static check does not observe kernel dispatch)"
            )
        elif st in ("tested_wide_k_streamk_top1", "runtime_130101_matches_tested_13_1_1_series"):
            tail = (
                "; containers may load a different build"
                if ev_kind == "host_install_scan"
                else "; static check does not prove NVFP4 execution"
            )
            lines.append(
                f"  [INFO] cuBLASLt NVFP4 ({ev_label}): {ver_desc} — "
                "ranked Stream-K (splitK=-2) first on 6 tested GB10 wide-K NVFP4 cases "
                "(best splitK=1 was 2.00x-3.00x faster within 13.1.1.3"
                + tail
                + ")"
            )
        elif st == "untested_version":
            lines.append(
                f"  [INFO] cuBLASLt NVFP4 ({ev_label}): {ver_desc} — "
                "not in measured GB10 NVFP4 set (only 13.1.1.3 and 13.8.1.7 were tested)"
            )
        elif st == "ambiguous":
            lines.append(
                f"  [INFO] cuBLASLt NVFP4 ({ev_label}, ambiguous): "
                f"{cb.get('uncertainty') or cb.get('explanation')}"
            )
        elif st == "unknown_version":
            lines.append(
                f"  [INFO] cuBLASLt NVFP4 ({ev_label}, unknown build): "
                f"{cb.get('uncertainty') or cb.get('explanation')}"
            )
        else:
            if ev_kind in ("host_install_scan", "container_install_scan"):
                lines.append(
                    f"  [INFO] cuBLASLt NVFP4 ({ev_label}): no local libcublasLt.so found in standard paths — "
                    "workload library unknown (containers or custom paths may bundle their own copy; "
                    "pass --cublaslt-pid <PID> or --cublaslt-lib <PATH>)"
                )
            else:
                lines.append(
                    f"  [INFO] cuBLASLt NVFP4 ({ev_label}, not found): "
                    f"{cb.get('uncertainty') or cb.get('explanation')}"
                )

    hf = res.get("hf_checkpoint")
    if hf:
        if hf["warnings"]:
            lines.append(f"  [WARN] HF checkpoint ({hf['model_type'] or 'unknown'}): {', '.join(hf['warnings'])}")
        else:
            sz = f", {hf['total_shard_gib']} GiB shards" if hf["total_shard_gib"] is not None else ""
            lines.append(f"  [PASS] HF checkpoint ({hf['model_type'] or 'unknown'}{sz})")

    gb = res.get("gpu_microbench")
    if gb and gb.get("gpu_available", True):
        lines.append(
            f"  [PASS] GPU bench ({gb['gpu_name']}, sm_{gb['compute_capability'].replace('.', '')}, "
            f"{gb['sm_count']} SMs): nn.RMSNorm {gb['rmsnorm_cpp_speedup_x']}x vs Python, "
            f"FlexAttention {gb['flex_speedup_vs_4d_x']}x vs 4D SDPA mask"
        )

    if res["recommended_fixes"]:
        lines.append("")
        lines.append("Recommended fixes:")
        for fx in res["recommended_fixes"]:
            lines.append(f"  - {fx}")

    status_word = "OK" if res["ok"] else "WARNINGS FOUND"
    lines.append("")
    lines.append(
        f"Summary: {status_word} ({len(res['blocking_warnings'])} blocking, {len(res['advisory_notes'])} advisory)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DGX Spark (GB10 sm_121) preflight doctor.")
    ap.add_argument("--planned-job-gib", type=float, default=8.0, help="Expected GPU memory needed by next job (GiB).")
    ap.add_argument("--nodes", type=int, default=1, help="Number of Sparks in your job (1, 2, or 3+).")
    ap.add_argument("--expect-ddp", action="store_true", help="Enable multi-node ConnectX-7 RDMA checks.")
    ap.add_argument("--nccl-version", default="", help="Override detected NCCL version (e.g. 2.28.9 or 2.20.5) for RDMA checks.")
    ap.add_argument("--cublaslt-lib", default="", help="Inspect an explicit libcublasLt.so file or symlink path without loading it.")
    ap.add_argument("--cublaslt-pid", type=int, default=0, help="Inspect /proc/<PID>/maps read-only to see which libcublasLt.so a process maps.")
    ap.add_argument("--cublaslt-version", default="", help="Evaluate a user-supplied cuBLASLt build (e.g. 13.1.1.3, 13.8.1.7) or 6-digit CUBLAS_VERSION integer (e.g. 130101, 130801).")
    ap.add_argument("--check-hf-config", default="", help="Path to local Hugging Face config.json.")
    ap.add_argument("--check-hf-index", default="", help="Path to local model.safetensors.index.json.")
    ap.add_argument("--fetch-hf", default="", help="Inspect config/index from huggingface.co/<org/repo> without downloading weights.")
    ap.add_argument("--claimed-params-b", type=float, default=0.0, help="Advertised parameter count in billions (optional).")
    ap.add_argument("--installed-transformers", default="4.57.0", help="Installed transformers version for compatibility check.")
    ap.add_argument("--bench-gpu", action="store_true", help="Run live 10-second PyTorch GB10 kernel micro-benchmark.")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")
    ap.add_argument("--out-json", default="", help="Write JSON report to path.")
    args = ap.parse_args(argv)

    res = run_doctor(args)
    txt_json = json.dumps(res, indent=2)
    if args.out_json:
        p = pathlib.Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt_json + "\n", encoding="utf-8")

    if args.as_json:
        print(txt_json)
    else:
        print(format_human_report(res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
