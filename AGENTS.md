# AGENTS.md - Operating guide for coding agents

This repository provides two zero-dependency Python 3.9+ CLIs for NVIDIA DGX Spark (GB10, 128 GB unified memory):

- `spark_doctor.py` (`spark-doctor`): preflight checks for unified memory, Linux page-cache stalls, Docker Triton/Inductor caches, Hugging Face checkpoint bloat/kernel traps, ConnectX-7 RDMA, read-only `cuBLASLt` NVFP4 heuristic advisories (`--cublaslt-pid`, `--cublaslt-lib`, `--cublaslt-version`), and an optional live `--bench-gpu` micro-benchmark.
- `spark_gpu_lease.py` (`spark-gpu-lease`): lock-file GPU memory reservations (`wrap`, `acquire`, `defer`, `status`, `fleet-status`) and no-`sudo` model page-cache cleanup (`drop-cache`).

## Safe inspection commands

Run these first when asked to diagnose a user's DGX Spark:

```bash
python3 spark_doctor.py --nodes 1
python3 spark_doctor.py --nodes 2          # for two Sparks connected over ConnectX-7
python3 spark_doctor.py --nodes 3          # for three or more Sparks
python3 spark_doctor.py --cublaslt-pid <PID>
python3 spark_doctor.py --fetch-hf org/model
python3 spark_gpu_lease.py status          # strictly read-only inspection
```

## Safe cleanup, queue draining, and test commands

```bash
python3 spark_gpu_lease.py drain-deferred  # reap stale leases and launch eligible deferred jobs
python3 spark_gpu_lease.py drop-cache /path/to/model.gguf
python3 -m pytest -q
python3 scripts/rebuild_tables.py --check
```

## Rules for agents

- Never edit `/proc/sys/vm/drop_caches` or ask for `sudo` when `spark_gpu_lease.py drop-cache <model_file>` can request unprivileged page-cache release on unloaded model files.
- Run GPU containers rootless (`-u $(id -u):$(id -g)`) with host-mounted `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR`.
- Check `docs/recipes-1-2-3-sparks.md` before changing NCCL or vLLM flags.
