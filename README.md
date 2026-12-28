# spark-doctor

[![Tests](https://github.com/jasonphillip/spark-doctor/actions/workflows/tests.yml/badge.svg)](https://github.com/jasonphillip/spark-doctor/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Preflight checks, no-sudo page-cache cleanup, and unified-memory GPU leases for NVIDIA DGX Sparks (GB10).**

On a 128 GB unified-memory DGX Spark, standard tools can report 90+ GiB of `MemAvailable` while Linux file cache cuts multi-node speed nearly in half or pushes vLLM into `NV_ERR_NO_MEMORY`. `spark-doctor` checks unified memory, Docker Triton caches, Hugging Face model bloat, and ConnectX-7 RDMA in under a millisecond with pure Python stdlib. `spark-gpu-lease` coordinates shared and exclusive memory across vLLM, `llama.cpp`, `llama-swap`, embeddings, and PyTorch training with no background daemon.

<p align="center">
  <img src="docs/media/terminal-demo.svg" width="820" alt="spark-doctor catching hidden Linux page cache and an ephemeral Docker Triton cache">
</p>

## Quick start

Everything runs on Python 3.9+ standard library with zero external packages. Clone the repository and run the checks directly on your Spark.

```bash
git clone https://github.com/jasonphillip/spark-doctor.git
cd spark-doctor

# Check 1 Spark (pass --nodes 2 or --nodes 3 for multi-Spark ConnectX-7 checks)
python3 spark_doctor.py

# Inspect a Hugging Face model's config and weight shards before downloading 50+ GB
python3 spark_doctor.py --fetch-hf Qwen/Qwen3-32B

# Drop Linux file cache on unloaded GGUF or safetensors shards without sudo
python3 spark_gpu_lease.py drop-cache /path/to/model.gguf

# Wrap any server or training job in a crash-safe unified-memory lease
python3 spark_gpu_lease.py wrap --holder vllm --mode exclusive --gib 88 -- vllm serve ...
```

To measure PyTorch kernel and `FlexAttention` speedups directly on your own driver and container, add `--bench-gpu` (imports `torch` on demand).

```bash
python3 spark_doctor.py --bench-gpu
```

## Pick your setup

| Setup | What this fixes | Start here |
| --- | --- | --- |
| One Spark | Stops `NV_ERR_NO_MEMORY` with `--gpu-memory-utilization 0.72`, catches root-owned or `/tmp` Triton caches, drops model page cache without `sudo`, and coordinates co-resident services | `python3 spark_doctor.py` and [One Spark recipe](docs/recipes-1-2-3-sparks.md#one-spark) |
| Two Sparks | Checks direct ConnectX-7 cable devices, memlock limits, RoCEv2 GID index 3, and dead bootstrap interfaces before launch hangs | `python3 spark_doctor.py --nodes 2` and [Two Sparks recipe](docs/recipes-1-2-3-sparks.md#two-sparks-direct-connectx-7-cable) |
| Three or more Sparks | Validates dual-port ConnectX-7 ring flags (`NCCL_IB_MERGE_NICS=0`), catches single-node page-cache stragglers, and shows when independent 1-Spark queues beat multi-node runs | `python3 spark_doctor.py --nodes 3` and [Three Sparks recipe](docs/recipes-1-2-3-sparks.md#three-or-more-sparks-connectx-7-ring-or-switch) |

## Measured results

All numbers below come from the CSV files in [`results/`](results/README.md), measured on NVIDIA DGX Spark (GB10, kernel 7.0, driver 580.196, `nvcr.io/nvidia/vllm:26.10-py3`) in December 2026.

<p align="center">
  <img src="docs/media/spark-speedups.png" width="840" alt="Measured DGX Spark training times across 1 to 3 nodes and the hidden 54 GiB Linux page-cache slowdown">
</p>

On one Spark, replacing Python `RMSNorm` and split projections with native `nn.RMSNorm`, fused QKV/GateUp, and `torch.compile(mode="default")` cut 600-step training time on 26 Python repositories (3 seeds) from **94.55 s** (`104,606 tok/s`) down to **47.78 s** (`241,201 tok/s`, `1.3709` vs `1.3737` test BPB). Given the same 94 seconds of wall-clock time, the compiled `FlexAttention` stack finished 1,408 steps (`250,970 tok/s`) and dropped unseen-repo test error to `1.1488` BPB.

Lowering `--gpu-memory-utilization` from `0.78` to `0.72` on a 128 GB Spark removed kernel `NV_ERR_NO_MEMORY` warnings (`1` down to `0` on `Qwen4-35B-A3B-NVFP4` and `Qwen3-Coder-Next-int4`), raised the `MemAvailable` floor from `18.1 GiB` to `26.2 GiB`, and lifted `Qwen4-35B-A3B-NVFP4` single-stream decode from `81.9` to `90.7 tok/s` while keeping `3.16M` KV cache tokens.

| Measurement | 1 Spark | 2 Sparks | 3 Sparks | Notes |
| --- | ---: | ---: | ---: | --- |
| 49M model, 120 steps incl. startup (1 run each) | 102 s | 69 s | 53 s | Includes 12 to 16 s container and NCCL startup |
| 48M compiled model, clean memory (`MemFree` 79 GiB) | 83.4k tok/s | - | 181.7k tok/s | 2.18x single-run speedup over ConnectX-7 RDMA |
| 48M compiled model, 54 GiB page cache (`MemFree` 19 GiB) | 83.4k tok/s | - | 96.4k tok/s | Both runs showed 91+ GiB `MemAvailable` |

Full CSVs and the table rebuild script live in [`results/README.md`](results/README.md).

## Use with your coding agent and run tests

Point Claude Code, Codex, Cursor, or Antigravity at this checkout and paste this prompt.

```text
Read AGENTS.md and llms.txt. Run python3 spark_doctor.py for my setup, explain any warnings, and show me the exact commands to fix them.
```

Run the test suite and verify that the tables match the CSV files locally.

```bash
python3 -m pytest -q
python3 scripts/rebuild_tables.py --check
```

## Limits

- `spark-doctor` reads Linux `/proc/meminfo`, `/sys/class/net`, and `/dev/infiniband`. It targets Linux DGX Spark hosts and uses mocked fixtures in CI.
- `spark-gpu-lease drop-cache` calls `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`, which releases clean file-backed page cache only. Dirty pages and active `mlock` mappings stay in memory.
- End-to-end 1 to 3 Spark wall-clock times (`102 s`, `69 s`, `53 s`) are single runs per topology and include container startup. Long-running training benefits more from multi-node RDMA than short sweeps.
- I built and tested this toolkit on my own three DGX Sparks using LLMs to help write scripts and tests, and checked every result against the saved run logs.

**Jason Phillip** · [Website](https://jasonphillip.com) · [GitHub](https://github.com/jasonphillip) · [LinkedIn](https://www.linkedin.com/in/jasonphillip/) · [MIT License](LICENSE)
