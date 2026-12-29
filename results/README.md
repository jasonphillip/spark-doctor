# Measured results

Generated from the CSV files in this folder by `python3 scripts/rebuild_tables.py`.

## Single-Spark PyTorch training (26 Python repositories, 3 seeds)

| Arm | Stack | Attention | Steps | Mean train time (s) | Steady tok/s | Speedup | Unseen test BPB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| arm1_eager_py | PyRMSNorm + split projections | causal_bleed | 600 | 94.55 | 104,606 | 1.00x | 1.3737 |
| arm2_aten_fused | nn.RMSNorm + fused QKV/GateUp | causal_bleed | 600 | 73.58 | 136,250 | 1.30x | 1.3761 |
| arm3_compiled_default | aten_fused + torch.compile(default) + compiled Muon | causal_bleed | 600 | 47.78 | 241,201 | 2.31x | 1.3709 |
| arm4_sdpa_4d_docmask | aten_fused (eager) | sdpa_4d_docmask | 600 | 76.81 | 130,089 | 1.24x | 1.4015 |
| arm5_flex_docmask | aten_fused + torch.compile(default) + compiled Muon | flex_docmask | 600 | 46.98 | 249,757 | 2.39x | 1.4040 |
| arm6_flex_isotime | aten_fused + torch.compile(default) + compiled Muon | flex_docmask | 1408 | 94.34 | 250,970 | 2.40x | 1.1488 |

## Multi-Spark scaling and unified-memory page-cache slowdown

| Study | Params (M) | Sparks | Memory state | Wall time incl. startup (s) | Steady tok/s | Speedup |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| end_to_end_120steps | 49.0 | 1 | clean | 101.98 | - | 1.00x |
| end_to_end_120steps | 49.0 | 2 | clean | 68.88 | - | 1.48x |
| end_to_end_120steps | 49.0 | 3 | clean | 52.83 | - | 1.93x |
| end_to_end_120steps | 15.0 | 1 | clean | 44.47 | - | 1.00x |
| end_to_end_120steps | 15.0 | 2 | clean | 33.76 | - | 1.32x |
| end_to_end_120steps | 15.0 | 3 | clean | 27.36 | - | 1.63x |
| compiled_ddp_crossover | 14.03 | 1 | clean | - | 247,811 | 1.00x |
| compiled_ddp_crossover | 14.03 | 3 | clean | - | 547,845 | 2.21x |
| compiled_ddp_crossover | 47.79 | 1 | clean | - | 83,423 | 1.00x |
| compiled_ddp_crossover | 47.79 | 3 | page_cache_reclaim_memfree_19gib_cached_54gib | - | 96,354 | 1.16x |
| compiled_ddp_crossover | 47.79 | 3 | clean_memfree_79gib | - | 181,691 | 2.18x |
| compiled_ddp_crossover | 113.27 | 1 | clean | - | 39,556 | 1.00x |
| compiled_ddp_crossover | 113.27 | 3 | clean | - | 85,569 | 2.16x |

## Unified-memory vLLM headroom (0.78 vs 0.72) and thinking-token budgets (Dec 2026)

| Model | Engine | Mem cap | Mode | NV_ERR_NO_MEMORY | MemAvailable floor (GiB) | KV cache tokens | Passed | Single tok/s | 4x tok/s |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B-NVFP4 + MTP-3 | vLLM | 0.78 | original | 1 | 18.1 | 3,598,383 | 5/6 | 81.92 | - |
| Qwen4-35B-A3B-NVFP4 + MTP-3 | vLLM | 0.72 | original | 0 | 26.2 | 3,159,444 | 5/6 | 90.66 | 164.25 |
| Qwen4-35B-A3B-NVFP4 + MTP-3 | vLLM | 0.72 | thinking_disabled | 0 | 26.2 | 3,159,444 | 5/6 | 94.74 | 157.12 |
| Qwen3-Coder-Next-int4 | vLLM | 0.78 | thinking_disabled | 1 | 17.8 | 2,135,312 | 5/6 | 76.78 | 166.60 |
| Qwen3-Coder-Next-int4 | vLLM | 0.72 | thinking_disabled | 0 | 25.5 | 1,834,454 | 4/6 | 77.88 | 161.21 |
| Qwen3.6-35B-A3B-NVFP4 + MTP-3 | vLLM | 0.72 | original_1200cap | 0 | 26.0 | - | 1/6 | 142.63 | 233.67 |
| Qwen3.6-35B-A3B-NVFP4 + MTP-3 | vLLM | 0.72 | thinking_enabled_4096cap | 0 | 26.0 | - | 4/6 | 141.84 | 239.96 |
| Qwen3.6-35B-A3B-NVFP4 + MTP-3 | vLLM | 0.72 | thinking_disabled | 0 | 26.0 | - | 4/6 | 152.81 | 205.61 |
| Nemotron-3.5-Lightning-30B-A3B-NVFP4 | vLLM | 0.72 | original_1200cap | 0 | 26.0 | - | 2/6 | 165.45 | 189.31 |
| Nemotron-3.5-Lightning-30B-A3B-NVFP4 | vLLM | 0.72 | thinking_enabled_4096cap | 0 | 26.0 | - | 5/6 | 196.25 | 186.86 |
| Nemotron-3.5-Lightning-30B-A3B-NVFP4 | vLLM | 0.72 | thinking_disabled | 0 | 26.0 | - | 4/6 | 239.07 | 162.01 |
| Qwen4-35B-A3B Q4_K_M + MTP | llama-swap | n/a | thinking_disabled | 0 | 63.3 | - | 5/6 | 105.13 | 116.23 |

## GB10 cuBLASLt NVFP4 heuristic comparison (13.1.1.3 vs 13.8.1.7, Dec 2026)

Standalone `cuBLASLt` NVFP4 (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`, column-major TN, `32 MiB` workspace, `requestedAlgoCount=16`) microbenchmark on NVIDIA GB10 (`sm_121`, 48 SMs), adapted from [`NVIDIA/CUDALibrarySamples#401`](https://github.com/NVIDIA/CUDALibrarySamples/issues/401) (cross-posted at [`NVIDIA/dgx-spark-playbooks#138`](https://github.com/NVIDIA/dgx-spark-playbooks/issues/138)). Both builds (`libcublasLt.so.13.1.1.3`, runtime `cublasLtGetVersion()=130101`; `libcublasLt.so.13.8.1.7`, runtime `cublasLtGetVersion()=130801`) ran the same compiled binary inside `nvcr.io/nvidia/vllm:26.10-py3` with non-cancelling pseudo-random FP4 nibbles and unit (`1.0`) `UE4M3` block scales (original host-library container mount command not retained). `13.1.1.3 alt / #0` compares the fastest returned `splitK=1` candidate (or fastest overall candidate `#5, splitK=-2` on the tall-`M` control) against `#0` within `13.1.1.3`.

| Role | Col-major `(M, N, K)` | Out | `13.1.1.3` `#0` (`algo`, `splitK`) | `13.1.1.3` `#0` p50 ms (TFLOP/s) | `13.1.1.3` best alt (`#idx`, `splitK`) | `13.1.1.3` alt p50 ms (TFLOP/s) | `13.1.1.3` alt / `#0` | `13.8.1.7` `#0` (`algo`, `splitK`) | `13.8.1.7` `#0` p50 ms (TFLOP/s) | `13.8.1.7` best (`#idx`, `algo`) | `13.8.1.7` best p50 ms (TFLOP/s) |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | --- | ---: | --- | ---: |
| wide-K | `(4096, 4096, 14336)` | BF16 | `algo=70, splitK=-2` | 3.5543 (135.34) | `#2, splitK=1` | 1.4418 (333.65) | 2.47x | `algo=67, splitK=1` | 1.3814 (348.22) | `#2, algo=70` | 1.3045 (368.75) |
| wide-K | `(4096, 4096, 16384)` | BF16 | `algo=70, splitK=-2` | 4.0388 (136.12) | `#2, splitK=1` | 1.6969 (323.98) | 2.38x | `algo=67, splitK=1` | 1.5881 (346.17) | `#2, algo=70` | 1.5789 (348.18) |
| wide-K | `(5120, 4096, 17408)` | BF16 | `algo=70, splitK=-2` | 5.3503 (136.47) | `#2, splitK=1` | 2.3245 (314.11) | 2.30x | `algo=67, splitK=1` | 2.1361 (341.81) | `#1, algo=67` | 2.0809 (350.89) |
| wide-K | `(5376, 4096, 16384)` | BF16 | `algo=70, splitK=-2` | 6.8547 (105.26) | `#3, splitK=1` | 2.2817 (316.24) | 3.00x | `algo=67, splitK=1` | 2.1677 (332.86) | `#1, algo=67` | 1.9741 (365.51) |
| wide-K | `(5376, 4096, 16384)` | FP32 | `algo=70, splitK=-2` | 7.1065 (101.53) | `#4, splitK=1` | 2.5824 (279.41) | 2.75x | `algo=67, splitK=1` | 2.1105 (341.88) | `#0, algo=67` | 2.1105 (341.88) |
| wide-K | `(8192, 4096, 28672)` | BF16 | `algo=70, splitK=-2` | 13.9818 (137.62) | `#2, splitK=1` | 6.9792 (275.70) | 2.00x | `algo=67, splitK=1` | 5.9534 (323.20) | `#2, algo=67` | 5.5531 (346.50) |
| tall-M control | `(32768, 4096, 5376)` | BF16 | `algo=70, splitK=1` | 5.0581 (285.30) | `#5, splitK=-2` | 4.3250 (333.66) | 1.17x | `algo=70, splitK=1` | 4.1043 (351.61) | `#0, algo=70` | 4.1043 (351.61) |

## Preflight doctor benchmark (12 cases)

Real defects caught: `spark-doctor` caught 7/7 vs naive `MemAvailable` check 0/7.

| Case | Defect | Naive check | spark-doctor | Category |
| --- | --- | --- | --- | --- |
| valid_single_node_persistent_cache_92gib_free | false | false | false | valid |
| valid_multi_spark_cx7_rdma_active_oob | false | false | false | valid |
| valid_pure_moe_checkpoint | false | false | false | valid |
| valid_host_dev_session_no_container | false | false | false | valid |
| edge_valid_oneshot_container_tmp_cache | false | false | true | edge_warning |
| defect_root_poisoned_triton_cache_subdir | true | false | true | cache_permissions |
| defect_uma_coresidency_cliff_14gib_free_for_8gib_job | true | false | true | uma_memory |
| defect_hidden_visual_mtp_and_dev_transformers | true | false | true | hf_checkpoint |
| defect_mamba_and_nvfp4_sm121_trap | true | false | true | hf_checkpoint |
| defect_down_lan_oob_nic_in_nccl_socket_ifname | true | false | true | cx7_rdma |
| defect_missing_infiniband_uverbs_and_low_memlock | true | false | true | cx7_rdma |
| defect_dual_cx7_missing_merge_nics_0_and_rocev1_gid_0 | true | false | true | cx7_rdma |
