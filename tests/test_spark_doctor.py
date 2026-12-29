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
    assert "cublaslt_nvfp4" in data
    assert "cuBLASLt NVFP4" in proc_human.stdout


def _make_fake_elf(path: pathlib.Path, extra_bytes: int = 64) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF" + (b"\x00" * extra_bytes))
    return path


def test_cublaslt_version_parsing_distinguishes_build_metadata_and_inferred_vs_runtime_int() -> None:
    p_131 = spark_doctor.parse_cublaslt_version("13.1.1.3")
    assert p_131 is not None
    assert p_131["version"] == "13.1.1.3"
    assert p_131["inferred_version_int"] == 130101
    assert p_131["supplied_version_int"] is None
    assert p_131["observed_runtime_version_int"] is None
    assert p_131["observed_runtime_query"] is False
    assert p_131["build"] == 3
    assert p_131["build_known"] is True

    p_138 = spark_doctor.parse_cublaslt_version("13.8.1.7")
    assert p_138 is not None
    assert p_138["version"] == "13.8.1.7"
    assert p_138["inferred_version_int"] == 130801
    assert p_138["supplied_version_int"] is None
    assert p_138["observed_runtime_query"] is False
    assert p_138["build"] == 7
    assert p_138["build_known"] is True

    # User-supplied integer 130801 decodes to 13.8.1 (build digit unknown), NOT 13.8.0.1 (130800).
    p_rt_138 = spark_doctor.parse_cublaslt_version("130801")
    assert p_rt_138 is not None
    assert p_rt_138["version"] == "13.8.1"
    assert p_rt_138["inferred_version_int"] == 130801
    assert p_rt_138["supplied_version_int"] == 130801
    assert p_rt_138["observed_runtime_query"] is False
    assert p_rt_138["build"] is None
    assert p_rt_138["build_known"] is False

    p_misdecoded = spark_doctor.parse_cublaslt_version("13.8.0.1")
    assert p_misdecoded is not None
    assert p_misdecoded["inferred_version_int"] == 130800
    res_misdecoded = spark_doctor.check_cublaslt_nvfp4(
        cublaslt_version="13.8.0.1", search_dirs=[]
    )
    assert res_misdecoded["status"] == "untested_version"
    assert res_misdecoded["evidence_kind"] == "user_supplied_version"
    assert "130801" in (res_misdecoded["uncertainty"] or "")

    # Never parse 2-part CUDA versions, 5-digit cudaRuntimeGetVersion() ints, driver versions, or model names.
    for invalid in ("13.0", "13.4", "13040", "13000", "580.196.07", "cuda-13.4.0", "Qwen4-35B-NVFP4"):
        assert spark_doctor.parse_cublaslt_version(invalid) is None


def test_cublaslt_provenance_levels_and_measured_builds(tmp_path: pathlib.Path) -> None:
    host_dir = tmp_path / "host_cuda" / "lib"
    real_131 = _make_fake_elf(host_dir / "libcublasLt.so.13.1.1.3")
    (host_dir / "libcublasLt.so.13").symlink_to(real_131.name)

    # 1. Host scan shows an installation only; never proves NVFP4 execution or fails health check.
    passive_131 = spark_doctor.check_cublaslt_nvfp4(
        in_container=False, search_dirs=[("host_cuda", host_dir)]
    )
    assert passive_131["status"] == "tested_wide_k_streamk_top1"
    assert passive_131["evidence_kind"] == "host_install_scan"
    assert "workload_verified" not in passive_131
    assert passive_131["observed_runtime_query"] is False
    assert passive_131["proves_nvfp4_execution"] is False
    assert passive_131["proves_algorithm_selection"] is False
    assert passive_131["proves_slowdown"] is False
    assert passive_131["warnings"] == []
    assert any("CUBLASLT_NVFP4_WIDE_K_STREAMK_ADVISORY" in a for a in passive_131["advisories"])
    assert "containers" in (passive_131["uncertainty"] or "").lower()
    assert "2.00x-3.00x" in passive_131["explanation"]
    assert "tall-M control" in passive_131["explanation"]

    # 2. Explicit path identifies a file without claiming a workload ran NVFP4 or is "fixed".
    cont_dir = tmp_path / "container_lib"
    real_138 = _make_fake_elf(cont_dir / "libcublasLt.so.13.8.1.7")
    link_138 = cont_dir / "libcublasLt.so.13"
    link_138.symlink_to(real_138.name)

    explicit_138 = spark_doctor.check_cublaslt_nvfp4(
        cublaslt_lib=str(link_138),
        in_container=True,
        search_dirs=[("container_system_lib", cont_dir)],
    )
    assert explicit_138["status"] == "tested_wide_k_splitk1_top1"
    assert explicit_138["evidence_kind"] == "explicit_file_path"
    assert explicit_138["proves_nvfp4_execution"] is False
    assert explicit_138["observed_runtime_query"] is False
    assert explicit_138["host_workload_disagreement"] is False
    assert explicit_138["warnings"] == []
    assert explicit_138["advisories"] == []
    assert explicit_138["active_library"]["inferred_version_int"] == 130801
    assert explicit_138["active_library"]["observed_runtime_version_int"] is None
    assert "fixed" not in json.dumps(explicit_138).lower()

    # 3. User-supplied version input is labeled user_supplied_version.
    user_ver = spark_doctor.check_cublaslt_nvfp4(cublaslt_version="130101", search_dirs=[])
    assert user_ver["evidence_kind"] == "user_supplied_version"
    assert user_ver["status"] == "runtime_130101_matches_tested_13_1_1_series"
    assert user_ver["active_library"]["version_source"] == "user_supplied_runtime_integer"
    assert user_ver["proves_nvfp4_execution"] is False

    # Different 4th build digits sharing inferred integer 130101 remain untested_version.
    other_build = _make_fake_elf(tmp_path / "other" / "libcublasLt.so.13.1.1.9")
    res_other = spark_doctor.check_cublaslt_nvfp4(
        cublaslt_lib=str(other_build), search_dirs=[]
    )
    assert res_other["status"] == "untested_version"
    assert res_other["active_library"]["inferred_version_int"] == 130101
    assert res_other["advisories"] == []


def test_cublaslt_untested_versions_and_wheel_record_verification(tmp_path: pathlib.Path) -> None:
    site_pkgs = tmp_path / "site-packages"
    wheel_so = _make_fake_elf(site_pkgs / "nvidia" / "cu13" / "lib" / "libcublasLt.so.13", extra_bytes=120)
    dist_info = site_pkgs / "nvidia_cublas-13.1.0.3.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text("Metadata-Version: 2.4\nName: nvidia-cublas\nVersion: 13.1.0.3\n", encoding="utf-8")
    (dist_info / "RECORD").write_text(
        f"nvidia/cu13/lib/libcublasLt.so.13,sha256=dummy,{wheel_so.stat().st_size}\n",
        encoding="utf-8",
    )

    res_wheel = spark_doctor.check_cublaslt_nvfp4(
        cublaslt_lib=str(wheel_so), search_dirs=[]
    )
    assert res_wheel["status"] == "untested_version"
    assert res_wheel["active_library"]["version"] == "13.1.0.3"
    assert res_wheel["active_library"]["inferred_version_int"] == 130100
    assert res_wheel["active_library"]["version_source"] == "wheel_dist_info"
    assert res_wheel["advisories"] == []

    # If the .so byte size no longer matches RECORD, refuse to trust wheel metadata.
    wheel_so.write_bytes(b"\x7fELF" + (b"\x00" * 32))
    res_tampered = spark_doctor.check_cublaslt_nvfp4(
        cublaslt_lib=str(wheel_so), search_dirs=[]
    )
    assert res_tampered["status"] == "unknown_version"

    # Untested NGC 26.08 build 13.7.0.27 is reported as untested_version without false alarms.
    so_137 = _make_fake_elf(tmp_path / "ngc2608" / "libcublasLt.so.13.7.0.27")
    res_137 = spark_doctor.check_cublaslt_nvfp4(cublaslt_lib=str(so_137), search_dirs=[])
    assert res_137["status"] == "untested_version"
    assert res_137["active_library"]["inferred_version_int"] == 130700
    assert res_137["advisories"] == []


def test_cublaslt_missing_ambiguous_and_refusal_to_infer_from_cuda_or_driver(tmp_path: pathlib.Path) -> None:
    # Machine lacking libcublasLt reports uncertainty explicitly in JSON and human output.
    res_empty = spark_doctor.check_cublaslt_nvfp4(
        in_container=False, search_dirs=[("host_cuda", tmp_path / "none")]
    )
    assert res_empty["status"] == "not_found"
    assert res_empty["evidence_kind"] == "host_install_scan"
    assert "unknown" in (res_empty["uncertainty"] or "").lower()
    assert res_empty["advisories"] == []
    assert res_empty["warnings"] == []

    fake_report = {
        "ok": True,
        "blocking_warnings": [],
        "advisory_notes": [],
        "recommended_fixes": [],
        "uma_memory": {
            "mem_available_gib": 92.0,
            "mem_free_gib": 76.0,
            "page_cache_gib": 12.0,
            "swap_used_gib": 0.0,
            "recommended_max_new_gpu_gib": 80.0,
            "recommended_vllm_gpu_memory_utilization": 0.72,
            "warnings": [],
            "advisories": [],
        },
        "compiler_caches": {"triton_cache_dir": "/tmp/t", "warnings": []},
        "cx7_rdma": {"nodes_checked": 1, "uverbs_found": [], "warnings": []},
        "cublaslt_nvfp4": res_empty,
        "hf_checkpoint": None,
        "gpu_microbench": None,
    }
    rendered_missing = spark_doctor.format_human_report(fake_report)
    assert "workload library unknown" in rendered_missing

    # Unversioned SONAME inside a cuda-13.4 folder with driver/CUDA/model env vars must NOT infer a build.
    unver_dir = tmp_path / "usr" / "local" / "cuda-13.4" / "lib64"
    unver_so = _make_fake_elf(unver_dir / "libcublasLt.so.13")
    res_unver = spark_doctor.check_cublaslt_nvfp4(
        env={
            "CUDA_VERSION": "13.4",
            "NVIDIA_DRIVER_VERSION": "580.196.07",
            "MODEL_PATH": "/models/Qwen4-35B-A3B-NVFP4",
        },
        search_dirs=[("host_cuda", unver_dir)],
    )
    assert res_unver["status"] == "unknown_version"
    assert res_unver["active_library"]["path"] == str(unver_so)
    assert res_unver["active_library"]["version"] is None

    # Explicit invalid driver/CUDA/model strings passed to --cublaslt-version are rejected.
    for bad_input in ("580.196.07", "13.4", "13040", "Qwen4-35B-NVFP4"):
        res_bad = spark_doctor.check_cublaslt_nvfp4(cublaslt_version=bad_input, search_dirs=[])
        assert res_bad["status"] == "unknown_version"
        assert any("CUBLASLT_NVFP4_IDENTIFICATION_UNCERTAIN_ADVISORY" in a for a in res_bad["advisories"])

    # Multiple distinct installed libraries on host (e.g. 13.1.0.3 + 13.1.1.3) -> ambiguous.
    dir_a = tmp_path / "wheel_a"
    _make_fake_elf(dir_a / "libcublasLt.so.13.1.0.3")
    dir_b = tmp_path / "host_b"
    _make_fake_elf(dir_b / "libcublasLt.so.13.1.1.3")
    res_ambig = spark_doctor.check_cublaslt_nvfp4(
        in_container=False,
        search_dirs=[("python_wheel", dir_a), ("host_cuda", dir_b)],
    )
    assert res_ambig["status"] == "ambiguous"
    assert any("CUBLASLT_NVFP4_AMBIGUOUS_INSTALLED_LIBS_ADVISORY" in a for a in res_ambig["advisories"])

    # Conflicting explicit selectors at once -> ambiguous.
    res_conflict = spark_doctor.check_cublaslt_nvfp4(
        cublaslt_lib=str(unver_so), cublaslt_version="13.8.1.7", search_dirs=[]
    )
    assert res_conflict["status"] == "ambiguous"
    assert res_conflict["evidence_kind"] == "conflicting_selectors"


def test_cublaslt_host_container_disagreement_both_directions(tmp_path: pathlib.Path) -> None:
    host_131_dir = tmp_path / "host_131"
    _make_fake_elf(host_131_dir / "libcublasLt.so.13.1.1.3")
    host_138_dir = tmp_path / "host_138"
    _make_fake_elf(host_138_dir / "libcublasLt.so.13.8.1.7")

    # Host has 13.1.1.3, but live container PID maps 13.8.1.7 -> process_mapped_library, no advisory.
    maps_138 = (
        "ffff80000000-ffffa6a00000 r-xp 00000000 00:35 42 "
        "/usr/lib/aarch64-linux-gnu/libcublas/13/libcublasLt.so.13.8.1.7\n"
    )
    res_cont_ok = spark_doctor.check_cublaslt_nvfp4(
        cublaslt_pid=4242,
        in_container=False,
        search_dirs=[("host_cuda", host_131_dir)],
        proc_root=tmp_path / "empty_proc",
        proc_maps_text=maps_138,
    )
    assert res_cont_ok["status"] == "tested_wide_k_splitk1_top1"
    assert res_cont_ok["evidence_kind"] == "process_mapped_library"
    assert res_cont_ok["proves_nvfp4_execution"] is False
    assert res_cont_ok["host_workload_disagreement"] is True
    assert res_cont_ok["advisories"] == []

    # Reverse: environment has 13.8.1.7, but target container/process maps 13.1.1.3 -> advisory fires.
    maps_131 = (
        "ffff80000000-ffffa5800000 r-xp 00000000 08:01 99 "
        "/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcublasLt.so.13.1.1.3\n"
    )
    res_cont_affected = spark_doctor.check_cublaslt_nvfp4(
        cublaslt_pid=5150,
        in_container=False,
        search_dirs=[("host_system_lib", host_138_dir)],
        proc_root=tmp_path / "empty_proc",
        proc_maps_text=maps_131,
    )
    assert res_cont_affected["status"] == "tested_wide_k_streamk_top1"
    assert res_cont_affected["evidence_kind"] == "process_mapped_library"
    assert res_cont_affected["host_workload_disagreement"] is True
    assert any("CUBLASLT_NVFP4_WIDE_K_STREAMK_ADVISORY" in a for a in res_cont_affected["advisories"])


def test_cublaslt_cli_json_and_human_keep_advisory_separate_from_health_failure(
    tmp_path: pathlib.Path,
) -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    fake_131 = _make_fake_elf(tmp_path / "libcublasLt.so.13.1.1.3")

    proc_json = subprocess.run(
        [sys.executable, str(repo_root / "spark_doctor.py"), "--cublaslt-lib", str(fake_131), "--json"],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    data = json.loads(proc_json.stdout)
    assert data["cublaslt_nvfp4"]["status"] == "tested_wide_k_streamk_top1"
    assert data["cublaslt_nvfp4"]["evidence_kind"] == "explicit_file_path"
    assert data["cublaslt_nvfp4"]["observed_runtime_query"] is False
    assert data["cublaslt_nvfp4"]["proves_nvfp4_execution"] is False
    assert "workload_verified" not in data["cublaslt_nvfp4"]
    assert data["cublaslt_nvfp4"]["warnings"] == []
    assert not any("CUBLASLT" in w for w in data["blocking_warnings"])
    assert any("CUBLASLT_NVFP4_WIDE_K_STREAMK_ADVISORY" in a for a in data["advisory_notes"])

    proc_human = subprocess.run(
        [sys.executable, str(repo_root / "spark_doctor.py"), "--cublaslt-lib", str(fake_131)],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert "[INFO] cuBLASLt NVFP4 (explicit library file): 13.1.1.3 (inferred CUBLAS_VERSION 130101" in proc_human.stdout
    assert "workload verified" not in proc_human.stdout.lower()
    assert "[WARN] cuBLASLt" not in proc_human.stdout

    proc_138 = subprocess.run(
        [sys.executable, str(repo_root / "spark_doctor.py"), "--cublaslt-version", "130801"],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert "[INFO] cuBLASLt NVFP4 (user-supplied version): 13.8.1 (decoded from user-supplied integer 130801" in proc_138.stdout
    assert "workload verified" not in proc_138.stdout.lower()
    assert "fixed" not in proc_138.stdout.lower()
