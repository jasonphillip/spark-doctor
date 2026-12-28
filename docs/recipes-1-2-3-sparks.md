# Setups for one, two, and three or more DGX Sparks

Copy-paste recipes tested on NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5X memory, ConnectX-7 200GbE).

## One Spark

### Run vLLM without `NV_ERR_NO_MEMORY`

On a 128 GB unified-memory Spark, `--gpu-memory-utilization 0.78` leaves roughly 18 GiB of `MemAvailable` and can trigger kernel `NV_ERR_NO_MEMORY` errors. Lowering the cap to `0.72` keeps `MemAvailable` above 25 GiB, removes the allocator error, and still keeps 1.8M to 3.2M KV cache tokens.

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

Reading a 40 to 60 GB model file fills Linux page cache. Even when `MemAvailable` reads 90+ GiB, low uncached `MemFree` (under 24 GiB) slows down `cudaMalloc` and multi-node training. Drop cache only on the model shards without `sudo`:

```bash
python3 spark_gpu_lease.py drop-cache /models/qwen4-35b-q4_k_m.gguf
```

### Fast single-Spark PyTorch training

1. Replace hand-written Python `RMSNorm` with `torch.nn.RMSNorm` and fuse `QKV` and `GateUp` projections for a 1.30x speedup with zero compile wait.
2. Add `torch.compile(mode="default")` with persistent host-mounted `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` for a 2.31x to 2.40x speedup and ~2 second warm restarts.
3. For document masking, use compiled `torch.nn.attention.flex_attention` with a persistent GPU block-mask builder. Passing a materialized 4D boolean mask to SDPA falls off FlashAttention and runs 1.92x slower.

## Two Sparks (direct ConnectX-7 cable)

Before launching a two-node job, verify RDMA devices, memlock limits, and active interfaces:

```bash
python3 spark_doctor.py --nodes 2
```

Pass the ConnectX-7 device nodes, unlimited memlock, RoCEv2 GID index 3, and an active bootstrap interface (replace `eth0` with your active LAN or overlay interface):

```bash
docker run --rm --gpus all --network host -u $(id -u):$(id -g) \
  --device /dev/infiniband/rdma_cm \
  --device /dev/infiniband/uverbs0 \
  --ulimit memlock=-1 \
  -v "$PWD/.cache:/work/.cache" \
  -e HOME=/work \
  -e TRITON_CACHE_DIR=/work/.cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/work/.cache/inductor \
  -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_SOCKET_IFNAME=eth0 \
  nvcr.io/nvidia/vllm:26.10-py3 ...
```

## Three or more Sparks (ConnectX-7 ring or switch)

Check every node before launching distributed training:

```bash
python3 spark_doctor.py --nodes 3
```

For switchless dual-port ConnectX-7 rings, expose all four `uverbs` devices and disable NIC merging so NCCL routes across the ring:

```bash
export NCCL_IB_HCA=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1
export NCCL_IB_GID_INDEX=3
export NCCL_IB_MERGE_NICS=0
export NCCL_IB_SUBNET_AWARE_ROUTING=1
export NCCL_SOCKET_IFNAME=eth0
```

### When to use 3-Spark DDP vs independent 1-Spark queues

Container and NCCL startup take 12 to 16 seconds per job, and 3-node scaling efficiency on compiled models sits around 72% to 74% (2.16x to 2.21x single-run speedup).

- **Multi-arm sweeps that fit on one Spark:** run independent 1-Spark queues on each machine to finish 53% to 119% more runs per hour.
- **Single long runs or memory-bound models:** use 3-Spark ConnectX-7 RDMA to cut single-run latency by 2.2x to 2.6x. Check `MemFree` on every rank first so one cached node does not drag the ring down.
