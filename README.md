# spark-doctor

[![Tests](https://github.com/jasonphillip/spark-doctor/actions/workflows/tests.yml/badge.svg)](https://github.com/jasonphillip/spark-doctor/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Keep your NVIDIA DGX Spark fast, stop memory crashes, and run multiple AI tools on the same box.**

Unlike a desktop GPU with dedicated VRAM, a DGX Spark shares one 128 GB memory pool between Linux and the GPU. Because of that, your machine can report 90 GB available while old model files left in Linux file cache cut GPU speed nearly in half, or two local AI tools starting together crash the box.

Most Spark tools launch or watch one model at a time, and the usual forum workaround for cache lockups uses `sudo` to wipe the whole machine's disk cache. This repository gives you two small Python tools you would otherwise have to build yourself. `spark-doctor` checks your memory, Docker caches, Hugging Face model files, and multi-Spark cables in under a millisecond before you launch a job. `spark-gpu-lease` drops cache on specific model files without `sudo`, coordinates shared memory across `vLLM`, `llama.cpp`, embeddings, and PyTorch with no background service, and cleans up automatically if a job crashes.

Nothing here is locked to today's models. You can inspect any brand-new Hugging Face model's real memory footprint before downloading 50+ GB of weights, and run a 10-second GPU self-test after any future driver or Docker update to make sure your Spark is still running at full speed.

<p align="center">
  <img src="docs/media/spark-speedups.png" width="840" alt="Measured DGX Spark training times across 1, 2, and 3 Sparks and the 54 GB file-cache slowdown">
</p>

## What it helps with

| Setup | What it fixes for you | Guide |
| --- | --- | --- |
| One Spark | Stops out-of-memory crashes on 30B+ models, keeps Docker compiler caches warm across restarts, clears leftover model file cache without `sudo`, and shares memory safely across local servers | [One Spark](docs/recipes-1-2-3-sparks.md#one-spark) |
| Two Sparks | Checks your ConnectX-7 cable, memory lock limits, and active network ports before a two-node launch hangs | [Two Sparks](docs/recipes-1-2-3-sparks.md#two-sparks-direct-connectx-7-cable) |
| Three or more Sparks | Catches a single cache-heavy Spark dragging the whole cluster down, and shows when separate single-Spark queues finish more jobs per hour than one combined run | [Three Sparks](docs/recipes-1-2-3-sparks.md#three-or-more-sparks-connectx-7-ring-or-switch) |

## What changed on real runs

On a single Spark, fixing two PyTorch defaults and mounting a persistent Docker cache cut a 95-second Python training run down to 48 seconds on the exact same code. Across multiple machines, the same training job dropped from 102s on one Spark to 69s on two and 53s on three. Clearing 54 GB of leftover file cache on one node restored three-Spark speed from 96k back to 182k tokens per second.

For local LLM serving, lowering vLLM's unified memory cap from 78% to 72% stopped kernel out-of-memory warnings on 30B+ models while keeping full decode speed and over 3 million tokens of context cache. Full model tables, raw CSVs, and exact commands live in [`results/`](results/README.md) and [`docs/recipes-1-2-3-sparks.md`](docs/recipes-1-2-3-sparks.md).

## Quick start

Zero external dependencies (Python 3.9+ standard library). Clone the repo and run any check directly on your Spark.

```bash
git clone https://github.com/jasonphillip/spark-doctor.git
cd spark-doctor

python3 spark_doctor.py                           # Check 1 Spark (or --nodes 2 / --nodes 3)
python3 spark_doctor.py --fetch-hf Qwen/Qwen3-32B # Check a model before downloading 50+ GB
python3 spark_doctor.py --bench-gpu               # 10-second live GPU self-test (uses torch)
python3 spark_gpu_lease.py drop-cache /path/to/model.gguf
```

If you use Claude Code, Codex, Cursor, or Antigravity, point it at this checkout and paste this prompt.

```text
Read AGENTS.md and llms.txt. Run python3 spark_doctor.py for my setup, explain any warnings, and show me the exact commands to fix them.
```

## Limits

`spark-doctor` reads Linux `/proc/meminfo`, `/sys/class/net`, and `/dev/infiniband`, so it targets Linux DGX Spark hosts and uses mock fixtures in CI. `drop-cache` releases clean file-backed page cache only, leaving dirty pages and locked mappings untouched. I built and tested this on my own three DGX Sparks using LLMs to help write scripts and tests, and verified every number against the saved run logs.

**Jason Phillip** · [Website](https://jasonphillip.com) · [GitHub](https://github.com/jasonphillip) · [LinkedIn](https://www.linkedin.com/in/jasonphillip/) · [MIT License](LICENSE)
