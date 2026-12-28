# spark-doctor

[![Tests](https://github.com/jasonphillip/spark-doctor/actions/workflows/tests.yml/badge.svg)](https://github.com/jasonphillip/spark-doctor/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Preflight diagnostics and GPU memory coordination for NVIDIA DGX Spark.

I built these tools while operating three DGX Sparks and investigating memory pressure, compilation overhead, distributed training performance and competing local inference workloads.

During one experiment, a Spark reporting more than 90 GB of available memory experienced enough page-cache pressure to reduce three-node training throughput by 47%.

This repository contains the diagnostic tools, GPU reservation manager, measured results and configuration guidance developed through those experiments.

<p align="center">
  <img src="docs/media/spark-speedups.png" width="840" alt="Measured DGX Spark training times across 1, 2, and 3 Sparks and the 54 GB file-cache slowdown">
</p>

## What it helps with

| Setup | What it fixes for you | Guide |
| --- | --- | --- |
| One Spark | Helps prevent out-of-memory crashes on 30B+ models, keeps Docker compiler caches warm across restarts, requests file-cache release on unloaded model shards without `sudo`, and coordinates shared memory across local servers | [One Spark](docs/recipes-1-2-3-sparks.md#one-spark) |
| Two Sparks | Checks local ConnectX-7 RDMA devices, memory lock limits, RoCEv2 GID configuration, and active bootstrap interfaces before a two-node launch | [Two Sparks](docs/recipes-1-2-3-sparks.md#two-sparks-direct-connectx-7-cable) |
| Three or more Sparks | Catches a single cache-heavy Spark slowing a multi-node job, checks dual-port ConnectX-7 ring flags (`NCCL_IB_MERGE_NICS=0`), and shows when independent single-Spark queues finish more jobs per hour than one combined run | [Three Sparks](docs/recipes-1-2-3-sparks.md#three-or-more-sparks-connectx-7-ring-or-switch) |

## What changed on real runs

On a single Spark, replacing Python `RMSNorm` and split projections with `torch.nn.RMSNorm`, fused projections, `torch.compile(mode="default")`, and a persistent Docker compiler cache cut a 600-step training workload from 95s (94.55s) to 48s (47.78s), raising steady-state throughput 2.31x (104.6k to 241.2k tok/s across 3 seeds). Across multiple machines, a 120-step end-to-end training run (including container and NCCL startup) dropped from 102s on one Spark to 69s on two and 53s on three, with compiled steady-state throughput reaching up to 2.21x on three Sparks. Reclaiming 54 GB of leftover file cache on one node restored three-Spark steady-state throughput from 96k back to 182k tokens per second.

In local LLM serving tests on `Qwen4-35B-A3B-NVFP4` and `Qwen3-Coder-Next-int4`, lowering vLLM's unified memory cap (`--gpu-memory-utilization`) from 78% to 72% eliminated kernel `NV_ERR_NO_MEMORY` warnings while retaining 1.83M to 3.16M KV cache tokens across those tested configurations. Full model tables, raw CSVs, and exact commands live in [`results/`](results/README.md) and [`docs/recipes-1-2-3-sparks.md`](docs/recipes-1-2-3-sparks.md).

## Quick start

Zero external dependencies (Python 3.9+ standard library). Clone the repo and run any check directly on your Spark.

```bash
git clone https://github.com/jasonphillip/spark-doctor.git
cd spark-doctor

python3 spark_doctor.py                           # Check 1 Spark (or --nodes 2 / --nodes 3)
python3 spark_doctor.py --fetch-hf Qwen/Qwen3-32B # Estimate checkpoint size and check GB10 compatibility
python3 spark_doctor.py --bench-gpu               # 10-second live GPU self-test (uses torch)
python3 spark_gpu_lease.py status                 # Read-only view of active GPU leases
python3 spark_gpu_lease.py drop-cache /path/to/model.gguf
```

If you use Claude Code, Codex, Cursor, or Antigravity, point it at this checkout and paste this prompt.

```text
Read AGENTS.md and llms.txt. Run python3 spark_doctor.py for my setup, explain any warnings, and show me the exact commands to fix them.
```

## Limits

- `spark-doctor` inspects local Linux state (`/proc/meminfo`, `/sys/class/net`, `/sys/class/infiniband`, and `/dev/infiniband`), with core offline checks measured at ~0.4–0.5 ms locally. It validates local multi-Spark RDMA readiness rather than physically testing cables or remote peer connectivity, and uses mocked fixtures in CI.
- `drop-cache` invokes `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`, which Linux treats as a best-effort request to discard clean, unmapped file-backed page cache while leaving dirty pages, active mappings, and locked pages untouched. Inspect the JSON `before`/`after` memory fields to verify how much cache was reclaimed.
- Multi-node end-to-end times (`102s`, `69s`, `53s`) are single 120-step runs per topology including container and NCCL startup, and the vLLM headroom results reflect the models and container versions recorded in [`results/uma_vllm_headroom.csv`](results/uma_vllm_headroom.csv).
- I built and tested these tools on my three DGX Sparks, used LLMs to help write scripts and tests, and verified the reported figures against the saved run logs.

**Jason Phillip** · [Website](https://jasonphillip.com) · [GitHub](https://github.com/jasonphillip) · [LinkedIn](https://www.linkedin.com/in/jasonphillip/) · [MIT License](LICENSE)
