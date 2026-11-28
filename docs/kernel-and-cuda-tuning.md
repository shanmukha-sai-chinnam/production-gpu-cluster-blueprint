# Linux Kernel, Networking & CUDA Node Tuning

Default Linux distributions optimize for general-purpose web servers and interactive desktops. GPU compute nodes running CUDA kernels, NCCL AllReduce collectives, and multi-gigabyte `mmap` model loading hit avoidable latency and throughput ceilings without explicit kernel tuning.

## 1. Sysctl Tuning (`system/sysctl/99-ai-gpu-node.conf`)

| Parameter | Default | Tuned Value | Mechanism |
| :--- | :--- | :--- | :--- |
| `net.core.rmem_max` / `wmem_max` | 212 KiB | 128 MiB (`134217728`) | Prevents TCP window starvation on 100GbE/400GbE inter-node NCCL rings |
| `net.ipv4.tcp_congestion_control` | `cubic` | `bbr` + `fq` qdisc | Sustains throughput under micro-burst packet loss during distributed barrier syncs |
| `net.ipv4.tcp_slow_start_after_idle` | `1` | `0` | Prevents cwnd collapse between training iterations or inference bursts |
| `vm.swappiness` | `60` | `1` | Keeps pinned CUDA host buffers and CPU KV-cache offloads resident in RAM |
| `vm.max_map_count` | `65530` | `2097152` | Supports thousands of `mmap` shards from `safetensors` and Ray plasma shared memory |
| `kernel.numa_balancing` | `1` | `0` | Prevents kernel page migration jitter across NUMA sockets during PCIe DMA |

## 2. HugePages & CPU Governor (`system/hugepages/setup-hugepages.sh`)

- **CPU Governor = `performance`**: Eliminates Intel/AMD P-state frequency ramp latency when host threads submit rapid CUDA kernel launches to GPU command queues.
- **THP = `madvise` + `defrag = defer+madvise`**: Disables synchronous background `khugepaged` compaction stalls that spike tail p99 inference latency, while honoring explicit `madvise(MADV_HUGEPAGE)` calls from PyTorch/jemalloc.
- **Explicit 2MiB HugePages (`vm.nr_hugepages = 2048`)**: Reserves 4 GiB of locked 2MiB pages for pinned DMA and RDMA memory regions, reducing TLB miss overhead.

## 3. NVIDIA Container Toolkit & CDI (`system/nvidia-ctk/configure-containerd.sh`)

Modern container runtimes decouple hardware injection from legacy OCI hooks via **Container Device Interface (CDI)** specifications (`/etc/cdi/nvidia.yaml`):

1. `nvidia-ctk runtime configure --runtime=containerd` registers the `nvidia` runtime shim inside `/etc/containerd/config.toml`.
2. `nvidia-ctk cdi generate` inspects host driver libraries and `/dev/nvidia*` character devices, emitting a declarative device spec.
3. Pods request devices cleanly without embedding CUDA driver versions inside application images.

## 4. CUDA 12.9+ (`sm_100` Blackwell), DMA-BUF & HBM Validation (`system/cuda/vector_add.cu`)

Before admitting a new GPU instance family into production scheduling, `cuda_vector_add` (compiled for `sm_80` Ampere, `sm_90` Hopper, and `sm_100` Blackwell in `system/cuda/Dockerfile`) verifies:
- Driver-to-runtime CUDA ABI compatibility (`cudaGetDeviceProperties`).
- ECC memory error flag status (`ECCEnabled`).
- Measured effective HBM memory bandwidth across 64M float elements (`3 * 256 MiB` transfers per iteration).
- Intra-node NVLink vs PCIe topology, MNNVL `ClusterUUID`/`CliqueId`, IMEX channels, EFA libfabric devices, and kernel XID error counters via `system/cuda/audit_gpu_topology.sh`.
- On Linux kernels `>= 5.12` (AL2023 EKS AMIs), GPUDirect RDMA uses kernel **DMA-BUF** rather than legacy out-of-tree `nvidia-peermem`.

## 5. Triton Kernel & Roofline Lab (`system/triton/fused_rmsnorm_rope.py`)

Unfused PyTorch normalization and rotary embedding layers trigger multiple global HBM round-trips for intermediate tensors (`x*x`, `mean`, `rsqrt`, `normed`, `rotated`). Because RMSNorm executes only `4D + 2` FLOPs per token (`AI ~ 1.0 FLOP/byte` in BF16/FP16), it sits far below the A100 (`~153 FLOPs/byte`), H100 (`~295 FLOPs/byte`), and B200 (`~281 FLOPs/byte`) ridge points and is strictly **memory-bandwidth bound**.

`system/triton/fused_rmsnorm_rope.py` provides:
- **Guarded `@triton.jit` Kernels**: `fused_rmsnorm_kernel` and `fused_rmsnorm_rope_kernel` (guarded behind `try: import triton` so CPU-only hosts import and run cleanly) performing single-pass SRAM reductions and half-split RoPE rotations without HBM intermediate writes.
- **Pure-Python Reference & Conservation Checks**: `rmsnorm_ref()`, `apply_rope_ref()`, and `compute_rope_freqs()` verifying unit-RMS scaling and RoPE L2-norm conservation.
- **Roofline Analyzer & CLI**: `compute_rmsnorm_roofline(batch_tokens, hidden_dim, dtype_bytes, hardware)` comparing fused (`(2ND + D) * b` bytes) vs unfused (`(7ND + 4N + D) * b` bytes) traffic across A100, H100, and B200 profiles:
  ```bash
  python3 system/triton/fused_rmsnorm_rope.py --hidden-dim 4096 --tokens 2048 --dtype bf16
  ```
