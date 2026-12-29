# Setups for one, two, and three or more DGX Sparks

Copy-paste recipes tested on NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5X memory, ConnectX-7 200GbE).

## One Spark

### Run vLLM without `NV_ERR_NO_MEMORY`

On a 128 GB unified-memory Spark, `--gpu-memory-utilization 0.78` left roughly 18 GiB of `MemAvailable` and triggered kernel `NV_ERR_NO_MEMORY` warnings in our tests on `Qwen4-35B-A3B-NVFP4` and `Qwen3-Coder-Next-int4`. Lowering the cap to `0.72` kept `MemAvailable` above 25 GiB, eliminated the allocator warning across those tested configurations, and retained 1.83M to 3.16M KV cache tokens.

```bash
spark-gpu-lease wrap --holder vllm:qwen4 --mode exclusive --gib 88 -- \
  docker run --rm --gpus all -u $(id -u):$(id -g) \
    -v "$PWD/.cache:/work/.cache" \
    -e HOME=/work \
    -e TRITON_CACHE_DIR=/work/.cache/triton \
    -e TORCHINDUCTOR_CACHE_DIR=/work/.cache/inductor \
    nvcr.io/nvidia/vllm:26.10-py3 \
    vllm serve Qwen/Qwen4-35B-A3B-NVFP4 --gpu-memory-utilization 0.72
```

### Share one Spark across multiple local services

When you run `llama-swap`, an embedding service, or a reranker on the same machine, wrap each server in `spark-gpu-lease wrap --mode shared` so two cold starts cannot race into an `earlyoom` kill.

```bash
spark-gpu-lease wrap --holder llama-swap:qwen4 --mode shared --gib 25 -- \
  llama-server -m /models/qwen4-35b-q4_k_m.gguf --port 8096
```

### Drop model file page cache without sudo

Reading a 40 to 60 GB model file fills Linux page cache. Even when `MemAvailable` reads 90+ GiB, low uncached `MemFree` (under 24 GiB) slows down `cudaMalloc` and multi-node training. Request unprivileged page-cache release on unloaded model shards via `posix_fadvise(..., POSIX_FADV_DONTNEED)` (Linux treats this as a best-effort request on clean, unmapped pages and prints `before`/`after` memory snapshots):

```bash
python3 spark_gpu_lease.py drop-cache /models/qwen4-35b-q4_k_m.gguf
```

### Check which `cuBLASLt` library a process or file path resolves to

In standalone GB10 NVFP4 (`VEC16_UE4M3`, `32 MiB` workspace) GEMM benchmarks (see [`results/README.md`](../results/README.md)), `libcublasLt.so.13.1.1.3` ranked a `2.00x–3.00x` slower Stream-K candidate (`splitK=-2`) `#0` on six wide-`K` (`K > M`) cases (while Stream-K won `1.17x` on a tall-`M` control), whereas `libcublasLt.so.13.8.1.7` ranked `algo=67, splitK=1` `#0` on all six wide-`K` cases.

A default host scan only shows what is installed on the host, while containers and virtualenvs often carry a different `libcublasLt.so.13`. Use `--cublaslt-pid` to see which library a live process maps in `/proc/<PID>/maps`, `--cublaslt-lib` to inspect a specific file without loading it, or `--cublaslt-version` to look up a version string:

```bash
python3 spark_doctor.py --cublaslt-pid <WORKLOAD_PID>
python3 spark_doctor.py --cublaslt-lib /usr/local/cuda/lib64/libcublasLt.so.13
python3 spark_doctor.py --cublaslt-version 13.8.1.7
```

Static identification does not prove that a process executed NVFP4 GEMMs, used `requestedAlgoCount=1`, selected a particular algorithm, or experienced a slowdown. To inspect live heuristic calls on a short test request, run with `CUBLASLT_LOG_LEVEL=4 CUBLASLT_LOG_FILE=/tmp/cublaslt.log` and examine the logged heuristic entries.

### Fast single-Spark PyTorch training

1. Replace hand-written Python `RMSNorm` with `torch.nn.RMSNorm` and fuse `QKV` and `GateUp` projections for a 1.30x speedup with zero compile wait.
2. Add `torch.compile(mode="default")` with persistent host-mounted `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` for a 2.31x to 2.40x speedup and ~2 second warm restarts.
3. For document masking, use compiled `torch.nn.attention.flex_attention` with a persistent GPU block-mask builder. Passing a materialized 4D boolean mask to SDPA falls off FlashAttention and runs 1.92x slower.

## Two Sparks (direct ConnectX-7 cable)

Before launching a two-node job, verify local RDMA devices, memlock limits, GID configuration, and active interfaces on each host:

```bash
python3 spark_doctor.py --nodes 2
```

Pass the ConnectX-7 device nodes, unlimited memlock, and an active bootstrap interface (replace `eth0` with your active LAN or overlay interface). On NCCL 2.21+ (shipped in NGC 25.x/26.x containers), leave `NCCL_IB_GID_INDEX` unset so NCCL auto-selects the IPv4 RoCEv2 GID per port (`NCCL_IB_ADDR_FAMILY=AF_INET`, `NCCL_IB_ROCE_VERSION_NUM=2`); only pin `NCCL_IB_GID_INDEX` if an older NCCL `< 2.21` build or custom subnet requires an explicit index from `show_gids`:

```bash
docker run --rm --gpus all --network host -u $(id -u):$(id -g) \
  --device /dev/infiniband/rdma_cm \
  --device /dev/infiniband/uverbs0 \
  --ulimit memlock=-1 \
  -v "$PWD/.cache:/work/.cache" \
  -e HOME=/work \
  -e TRITON_CACHE_DIR=/work/.cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/work/.cache/inductor \
  -e NCCL_SOCKET_IFNAME=eth0 \
  nvcr.io/nvidia/vllm:26.10-py3 ...
```

## Three or more Sparks (ConnectX-7 ring or switch)

Check local RDMA and memory readiness on every node before launching distributed training:

```bash
python3 spark_doctor.py --nodes 3
```

For switchless dual-port ConnectX-7 rings, expose all four `uverbs` devices and disable NIC merging so NCCL routes across the ring. Leaving `NCCL_IB_GID_INDEX` unset on NCCL 2.21+ lets each port pick its own IPv4 RoCEv2 GID (avoiding multi-HCA index drift if one port's GID shifts from index 3 to 4):

```bash
export NCCL_IB_HCA=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1
export NCCL_IB_MERGE_NICS=0
export NCCL_IB_SUBNET_AWARE_ROUTING=1
export NCCL_SOCKET_IFNAME=eth0
```

### When to use 3-Spark DDP vs independent 1-Spark queues

Container and NCCL startup take 12 to 16 seconds per job, and 3-node scaling efficiency on compiled models sits around 72% to 74% (2.16x to 2.21x steady-state speedup).

- **Multi-arm sweeps that fit on one Spark:** run independent 1-Spark queues on each machine to finish 53% to 119% more runs per hour.
- **Single long runs or memory-bound models:** use 3-Spark ConnectX-7 RDMA to reach up to 2.21x measured steady-state throughput on compiled models (1.93x end-to-end wall-clock speedup on a 120-step run including startup). Check `MemFree` on every rank first so one cached node does not drag the ring down.
