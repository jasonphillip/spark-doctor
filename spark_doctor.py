#!/usr/bin/env python3
"""spark_doctor.py - Standalone NVIDIA DGX Spark (GB10 sm_121) preflight doctor.

Pure Python 3.9+ stdlib for all static checks (zero external dependencies).
Optional `--bench-gpu` imports `torch` on demand to measure real GB10 kernel
speedups on your current driver and container.

Checks five classes of DGX Spark slowdowns, hangs, and OOM hazards across
1, 2, or 3+ nodes:
  1. 128 GB Unified LPDDR5X Memory (UMA), swap pressure, and hidden Linux page cache
  2. Triton / TorchInductor cache permissions and ephemeral container /tmp mounts
  3. Hugging Face checkpoint inspection (`config.json` + `model.safetensors.index.json`)
     before downloading large weights (offline files or `--fetch-hf org/repo`)
  4. ConnectX-7 200GbE RDMA readiness for 2-Spark direct cable or 3+ Spark rings
  5. Optional live GB10 PyTorch kernel micro-benchmark (`--bench-gpu`)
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
    for section in (uma, caches, rdma, hf, gpu_bench):
        if section:
            for fx in section.get("fixes", []):
                if fx not in all_fixes:
                    all_fixes.append(fx)

    blocking = [w for w in all_warnings if not w.startswith("GB10_SM121_DETECTED")]
    advisories = [w for w in all_warnings if w.startswith("GB10_SM121_DETECTED")] + uma.get("advisories", [])
    return {
        "ok": len(blocking) == 0,
        "blocking_warnings": blocking,
        "advisory_notes": advisories,
        "recommended_fixes": all_fixes,
        "uma_memory": uma,
        "compiler_caches": caches,
        "cx7_rdma": rdma,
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
