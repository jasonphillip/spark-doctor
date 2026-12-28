#!/usr/bin/env python3
"""Unit tests for spark_doctor.py covering all 12 benchmark cases and CLI modes."""
from __future__ import annotations

import csv
import json
import os
import pathlib
import resource
import subprocess
import sys

import spark_doctor


def test_uma_clean_memory_passes() -> None:
    meminfo = (
        "MemTotal: 126877696 kB\n"
        "MemAvailable: 96468992 kB\n"
        "MemFree: 80000000 kB\n"
        "Cached: 12582912 kB\n"
        "SwapTotal: 16777216 kB\n"
        "SwapFree: 16777216 kB\n"
    )
    res = spark_doctor.check_uma_memory(meminfo, planned_job_gib=8.0)
    assert res["warnings"] == []
    assert res["advisories"] == []
    assert res["recommended_vllm_gpu_memory_utilization"] == 0.72


def test_uma_coresidency_cliff_and_swap_pressure() -> None:
    meminfo = (
        "MemTotal: 126877696 kB\n"
        "MemAvailable: 14680064 kB\n"
        "MemFree: 6000000 kB\n"
        "Cached: 83886080 kB\n"
        "SwapTotal: 16777216 kB\n"
        "SwapFree: 12582912 kB\n"
    )
    res = spark_doctor.check_uma_memory(meminfo, planned_job_gib=8.0)
    assert any("UMA_CORESIDENCY_CLIFF" in w for w in res["warnings"])
    assert any("UMA_SWAP_PRESSURE" in w for w in res["warnings"])
    assert any("UMA_LOW_MEMFREE_PAGECACHE_RECLAIM_ADVISORY" in a for a in res["advisories"])


def test_triton_cache_permission_poisoning_and_ephemeral_tmp(tmp_path: pathlib.Path) -> None:
    writable = tmp_path / "clean_cache"
    writable.mkdir(mode=0o755)
    poisoned = tmp_path / "poisoned_cache"
    sub = poisoned / "ro_subdir"
    sub.mkdir(parents=True, mode=0o755)
    os.chmod(sub, 0o555)
    try:
        res_clean = spark_doctor.check_triton_and_inductor_caches(
            writable,
            writable,
            in_container=False,
            env={"TRITON_CACHE_DIR": str(writable), "TORCHINDUCTOR_CACHE_DIR": str(writable)},
        )
        assert res_clean["warnings"] == []

        res_poison = spark_doctor.check_triton_and_inductor_caches(
            poisoned, writable, in_container=False, env={}
        )
        assert any("CACHE_PERMISSION_POISONED" in w for w in res_poison["warnings"])

        res_tmp = spark_doctor.check_triton_and_inductor_caches(
            writable,
            pathlib.Path("/tmp/inductor"),
            in_container=True,
            env={"TRITON_CACHE_DIR": str(writable), "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor"},
        )
        assert any("EPHEMERAL_CONTAINER_INDUCTOR_CACHE" in w for w in res_tmp["warnings"])
        assert any("EPHEMERAL_CONTAINER_TRITON_CACHE" in w for w in res_tmp["warnings"])
    finally:
        os.chmod(sub, 0o755)


def test_hf_checkpoint_inspection_catches_bloat_and_mamba_nvfp4() -> None:
    clean = spark_doctor.check_hf_model_artifacts(
        {"model_type": "qwen3_moe", "transformers_version": "4.52.0"},
        {
            "metadata": {"total_size": int(22.0 * 1024**3)},
            "weight_map": {"model.layers.0.mlp.experts.0.up_proj.weight": "s1"},
        },
        claimed_params_billions=35.0,
        installed_transformers="4.57.0",
    )
    assert clean["warnings"] == []

    bloated = spark_doctor.check_hf_model_artifacts(
        {"model_type": "qwen4_moe", "transformers_version": "5.26.0.dev0"},
        {
            "metadata": {"total_size": int(56.07 * 1024**3)},
            "weight_map": {"model.visual.patch.weight": "s1", "mtp.layers.0.weight": "s2"},
        },
        claimed_params_billions=35.0,
        installed_transformers="4.57.0",
    )
    assert any("TRANSFORMERS_VERSION_GAP" in w for w in bloated["warnings"])
    assert any("HIDDEN_EXTRA_TENSORS" in w for w in bloated["warnings"])
    assert any("SHARD_SIZE_EXCEEDS_FP8_ESTIMATE" in w for w in bloated["warnings"])

    mamba = spark_doctor.check_hf_model_artifacts(
        {
            "model_type": "nemotron_h",
            "transformers_version": "4.53.0",
            "quantization_config": {"quant_method": "nvfp4"},
        }
    )
    assert any("SM121_HYBRID_MAMBA_KERNEL_TRAP" in w for w in mamba["warnings"])
    assert any("SM121_NVFP4_TCGEN05_TRAP" in w for w in mamba["warnings"])


def test_cx7_rdma_supports_two_spark_and_three_spark_configs() -> None:
    # NCCL 2.21+ (and default unspecified GB10 NCCL) allows NCCL_IB_GID_INDEX to remain unset (auto).
    ok_2node_auto = spark_doctor.check_cx7_rdma_readiness(
        nodes=2,
        env={"NCCL_SOCKET_IFNAME": "eth0"},
        ib_devs=["rdma_cm", "uverbs0"],
        net_states={"eth0": "up", "enP7s7": "down"},
        memlock_soft_bytes=resource.RLIM_INFINITY,
        nccl_version="2.28.9",
    )
    assert ok_2node_auto["warnings"] == []
    assert ok_2node_auto["gid_selection_mode"] == "auto"

    ok_3node_auto = spark_doctor.check_cx7_rdma_readiness(
        nodes=3,
        env={"NCCL_SOCKET_IFNAME": "eth0", "NCCL_IB_MERGE_NICS": "0"},
        ib_devs=["rdma_cm", "uverbs0", "uverbs1", "uverbs2", "uverbs3"],
        net_states={"eth0": "up", "enP7s7": "down"},
        memlock_soft_bytes=resource.RLIM_INFINITY,
    )
    assert ok_3node_auto["warnings"] == []
    assert ok_3node_auto["gid_selection_mode"] == "auto"

    # Legacy NCCL < 2.21 still requires explicit NCCL_IB_GID_INDEX.
    legacy_missing_gid = spark_doctor.check_cx7_rdma_readiness(
        nodes=2,
        env={"NCCL_SOCKET_IFNAME": "eth0"},
        ib_devs=["rdma_cm", "uverbs0"],
        net_states={"eth0": "up"},
        memlock_soft_bytes=resource.RLIM_INFINITY,
        nccl_version="2.20.5",
    )
    assert any("MISSING_NCCL_IB_GID_INDEX" in w for w in legacy_missing_gid["warnings"])

    # Explicit NCCL_IB_GID_INDEX=3 passes when all checked HCAs have RoCE v2 at index 3.
    clean_gids = {
        "rocep1s0f0": {
            0: {"gid": "fe80:0000:0000:0000:4ebb:47ff:fe2a:2052", "type": "IB/RoCE v1"},
            3: {"gid": "0000:0000:0000:0000:0000:ffff:0a64:8001", "type": "RoCE v2"},
        },
        "roceP2p1s0f0": {
            0: {"gid": "fe80:0000:0000:0000:4ebb:47ff:fe2a:2056", "type": "IB/RoCE v1"},
            3: {"gid": "0000:0000:0000:0000:0000:ffff:0a64:8101", "type": "RoCE v2"},
        },
    }
    ok_explicit = spark_doctor.check_cx7_rdma_readiness(
        nodes=2,
        env={"NCCL_SOCKET_IFNAME": "eth0", "NCCL_IB_GID_INDEX": "3"},
        ib_devs=["rdma_cm", "uverbs0"],
        net_states={"eth0": "up"},
        memlock_soft_bytes=resource.RLIM_INFINITY,
        nccl_version="2.28.9",
        gid_tables=clean_gids,
    )
    assert ok_explicit["warnings"] == []
    assert ok_explicit["gid_selection_mode"] == "explicit"

    # Explicit index 0 pointing to RoCE v1 is flagged.
    bad_rocev1 = spark_doctor.check_cx7_rdma_readiness(
        nodes=2,
        env={"NCCL_SOCKET_IFNAME": "eth0", "NCCL_IB_GID_INDEX": "0"},
        ib_devs=["rdma_cm", "uverbs0"],
        net_states={"eth0": "up"},
        memlock_soft_bytes=resource.RLIM_INFINITY,
        gid_tables=clean_gids,
    )
    assert any("INVALID_NCCL_IB_GID_INDEX" in w for w in bad_rocev1["warnings"])

    # Dual-HCA drift where one port vacated slot 3 to all-zeros is flagged when pinned to 3.
    drifted_gids = {
        "rocep1s0f0": {
            3: {"gid": "0000:0000:0000:0000:0000:0000:0000:0000", "type": ""},
            4: {"gid": "0000:0000:0000:0000:0000:ffff:0a64:8001", "type": "RoCE v2"},
        },
        "roceP2p1s0f0": {
            3: {"gid": "0000:0000:0000:0000:0000:ffff:0a64:8101", "type": "RoCE v2"},
        },
    }
    bad_drift = spark_doctor.check_cx7_rdma_readiness(
        nodes=3,
        env={"NCCL_SOCKET_IFNAME": "eth0", "NCCL_IB_MERGE_NICS": "0", "NCCL_IB_GID_INDEX": "3"},
        ib_devs=["rdma_cm", "uverbs0", "uverbs1", "uverbs2", "uverbs3"],
        net_states={"eth0": "up"},
        memlock_soft_bytes=resource.RLIM_INFINITY,
        gid_tables=drifted_gids,
    )
    assert any("INVALID_NCCL_IB_GID_INDEX" in w and "rocep1s0f0" in w for w in bad_drift["warnings"])

    bad_down = spark_doctor.check_cx7_rdma_readiness(
        nodes=3,
        env={"NCCL_SOCKET_IFNAME": "enP7s7", "NCCL_IB_GID_INDEX": "0"},
        ib_devs=[],
        net_states={"eth0": "up", "enP7s7": "down"},
        memlock_soft_bytes=65536,
        gid_tables=clean_gids,
    )
    joined = " ".join(bad_down["warnings"])
    assert "MISSING_INFINIBAND_DEVICES" in joined
    assert "LOW_MEMLOCK_ULIMIT" in joined
    assert "OOB_INTERFACE_DOWN" in joined
    assert "MISSING_NCCL_IB_MERGE_NICS_0" in joined
    assert "INVALID_NCCL_IB_GID_INDEX" in joined


def test_doctor_benchmark_csv_matches_live_evaluation(tmp_path: pathlib.Path) -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    with (repo_root / "results" / "doctor_benchmark.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    writable = tmp_path / "clean_cache"
    writable.mkdir(mode=0o755)
    poisoned = tmp_path / "poisoned_cache"
    ro_sub = poisoned / "ro_subdir"
    ro_sub.mkdir(parents=True, mode=0o755)
    os.chmod(ro_sub, 0o555)

    clean_mem = (
        "MemTotal: 126877696 kB\n"
        "MemAvailable: 96468992 kB\n"
        "MemFree: 80000000 kB\n"
        "Cached: 12582912 kB\n"
        "SwapTotal: 16777216 kB\n"
        "SwapFree: 16777216 kB\n"
    )
    low_mem = (
        "MemTotal: 126877696 kB\n"
        "MemAvailable: 14680064 kB\n"
        "MemFree: 6000000 kB\n"
        "Cached: 83886080 kB\n"
        "SwapTotal: 16777216 kB\n"
        "SwapFree: 16777216 kB\n"
    )
    roce_gids = {
        "rocep1s0f0": {
            0: {"gid": "fe80:0000:0000:0000:4ebb:47ff:fe2a:2052", "type": "IB/RoCE v1"},
            3: {"gid": "0000:0000:0000:0000:0000:ffff:0a64:8001", "type": "RoCE v2"},
        }
    }

    try:
        evals: dict[str, tuple[bool, bool]] = {}
        # Helper: naive check only flags if MemAvailable < planned_job_gib (8 GiB)
        def _naive(mem_txt: str, job_gib: float = 8.0) -> bool:
            return spark_doctor.parse_meminfo(mem_txt).get("MemAvailable", 0.0) < job_gib

        persistent_dir = repo_root / ".pytest_cache"
        persistent_dir.mkdir(exist_ok=True)
        evals["valid_single_node_persistent_cache_92gib_free"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_uma_memory(clean_mem, 8.0)["warnings"]
                + spark_doctor.check_triton_and_inductor_caches(
                    persistent_dir, persistent_dir, in_container=True,
                    env={"TRITON_CACHE_DIR": str(persistent_dir), "TORCHINDUCTOR_CACHE_DIR": str(persistent_dir)},
                )["warnings"]
            ),
        )
        evals["valid_multi_spark_cx7_rdma_active_oob"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_cx7_rdma_readiness(
                    nodes=3,
                    env={"NCCL_SOCKET_IFNAME": "eth0", "NCCL_IB_MERGE_NICS": "0"},
                    ib_devs=["rdma_cm", "uverbs0", "uverbs1", "uverbs2", "uverbs3"],
                    net_states={"eth0": "up"},
                    memlock_soft_bytes=resource.RLIM_INFINITY,
                )["warnings"]
            ),
        )
        evals["valid_pure_moe_checkpoint"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_hf_model_artifacts(
                    {"model_type": "qwen3_moe", "transformers_version": "4.52.0"},
                    {"metadata": {"total_size": int(22.0 * 1024**3)}, "weight_map": {"model.layers.0.weight": "s1"}},
                    claimed_params_billions=35.0,
                    installed_transformers="4.57.0",
                )["warnings"]
            ),
        )
        evals["valid_host_dev_session_no_container"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_triton_and_inductor_caches(
                    writable, writable, in_container=False, env={}
                )["warnings"]
            ),
        )
        evals["edge_valid_oneshot_container_tmp_cache"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_triton_and_inductor_caches(
                    writable, pathlib.Path("/tmp/inductor"), in_container=True,
                    env={"TRITON_CACHE_DIR": str(writable), "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor"},
                )["warnings"]
            ),
        )
        evals["defect_root_poisoned_triton_cache_subdir"] = (
            _naive(clean_mem),
            bool(spark_doctor.check_triton_and_inductor_caches(poisoned, writable, in_container=False, env={})["warnings"]),
        )
        evals["defect_uma_coresidency_cliff_14gib_free_for_8gib_job"] = (
            _naive(low_mem),
            bool(spark_doctor.check_uma_memory(low_mem, 8.0)["warnings"]),
        )
        evals["defect_hidden_visual_mtp_and_dev_transformers"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_hf_model_artifacts(
                    {"model_type": "qwen4_moe", "transformers_version": "5.26.0.dev0"},
                    {
                        "metadata": {"total_size": int(56.07 * 1024**3)},
                        "weight_map": {"model.visual.patch.weight": "s1", "mtp.layers.0.weight": "s2"},
                    },
                    claimed_params_billions=35.0,
                    installed_transformers="4.57.0",
                )["warnings"]
            ),
        )
        evals["defect_mamba_and_nvfp4_sm121_trap"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_hf_model_artifacts(
                    {"model_type": "nemotron_h", "transformers_version": "4.53.0", "quantization_config": {"quant_method": "nvfp4"}}
                )["warnings"]
            ),
        )
        evals["defect_down_lan_oob_nic_in_nccl_socket_ifname"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_cx7_rdma_readiness(
                    nodes=3,
                    env={"NCCL_SOCKET_IFNAME": "enP7s7", "NCCL_IB_MERGE_NICS": "0"},
                    ib_devs=["rdma_cm", "uverbs0", "uverbs1", "uverbs2", "uverbs3"],
                    net_states={"eth0": "up", "enP7s7": "down"},
                    memlock_soft_bytes=resource.RLIM_INFINITY,
                )["warnings"]
            ),
        )
        evals["defect_missing_infiniband_uverbs_and_low_memlock"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_cx7_rdma_readiness(
                    nodes=3,
                    env={"NCCL_SOCKET_IFNAME": "eth0", "NCCL_IB_MERGE_NICS": "0"},
                    ib_devs=[],
                    net_states={"eth0": "up"},
                    memlock_soft_bytes=65536,
                )["warnings"]
            ),
        )
        evals["defect_dual_cx7_missing_merge_nics_0_and_rocev1_gid_0"] = (
            _naive(clean_mem),
            bool(
                spark_doctor.check_cx7_rdma_readiness(
                    nodes=3,
                    env={"NCCL_SOCKET_IFNAME": "eth0", "NCCL_IB_GID_INDEX": "0"},
                    ib_devs=["rdma_cm", "uverbs0", "uverbs1", "uverbs2", "uverbs3"],
                    net_states={"eth0": "up"},
                    memlock_soft_bytes=resource.RLIM_INFINITY,
                    gid_tables=roce_gids,
                )["warnings"]
            ),
        )

        assert len(rows) == len(evals)
        for row in rows:
            name = row["case_name"]
            naive_got, doc_got = evals[name]
            assert str(naive_got).lower() == row["naive_flagged"], f"naive mismatch on {name}"
            assert str(doc_got).lower() == row["doctor_flagged"], f"doctor mismatch on {name}"
    finally:
        os.chmod(ro_sub, 0o755)


def test_cli_json_and_human_output_are_well_formed(tmp_path: pathlib.Path) -> None:
    out_json = tmp_path / "doctor.json"
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "spark_doctor.py"), "--json", "--out-json", str(out_json)],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert proc.returncode in (0, 1)
    data = json.loads(proc.stdout)
    assert "uma_memory" in data
    assert out_json.exists()

    proc_human = subprocess.run(
        [sys.executable, str(repo_root / "spark_doctor.py")],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert proc_human.returncode in (0, 1)
    assert "spark-doctor (NVIDIA DGX Spark / GB10 preflight)" in proc_human.stdout
