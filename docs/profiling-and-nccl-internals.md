# GPU Profiling, Roofline Analysis & NCCL Collective Internals

## 1. The Roofline Model (Compute-Bound vs Memory-Bandwidth Bound)

Every GPU kernel sits on one side of the hardware ridge point:

$$\text{Arithmetic Intensity (AI)} = \frac{\text{FLOPs executed}}{\text{Bytes moved between HBM and SRAM}}$$

$$\text{Hardware Ridge Point} = \frac{\text{Peak Tensor Core FLOP/s}}{\text{Peak HBM Bandwidth (bytes/s)}}$$

On NVIDIA H100 SXM (`989 TFLOP/s` FP16/BF16, `3.35 TB/s` HBM3):

$$\text{Ridge Point}_{\text{H100}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295 \text{ FLOPs/byte}$$

On NVIDIA B200 SXM (`2250 TFLOP/s` dense FP16/BF16, `4500 TFLOP/s` dense FP8, `8.0 TB/s` HBM3e):

$$\text{Ridge Point}_{\text{B200 (FP16/BF16)}} = \frac{2250 \times 10^{12}}{8.0 \times 10^{12}} \approx 281 \text{ FLOPs/byte}$$

- **$\text{AI} < 295$ (Memory-Bandwidth Bound)**: Autoregressive LLM decode at small batch sizes, elementwise activation/LayerNorm kernels, un-fused attention. Optimization goal: reduce bytes moved (quantization, operator fusion, FlashAttention tiling in SRAM).
- **$\text{AI} > 295$ (Compute Bound)**: Large-batch GEMMs, LLM prefill on long contexts, FSDP training forward/backward passes. Optimization goal: Tensor Core occupancy, FP8/BF16 mixed precision, eliminating host launch bubbles.

## 2. Profiling Workflow (`nsys` and `ncu`)

1. **System Timeline (`nsys profile`)**: Captures CPU-to-GPU launch latency, CUDA stream gaps, `cudaMemcpy` stalls, and NCCL communication overlap.
   ```bash
   nsys profile -t cuda,nvtx,osrt --cuda-memory-usage=true -o trace_rep python3 train.py
   ```
   Look for idle white space between CUDA kernels on the GPU row (Python CPU bottleneck or DataLoader starvation).
2. **Kernel Micro-Architecture (`ncu`)**: Inspects single-kernel SM occupancy, warp stall reasons (`stall_long_scoreboard` = waiting on HBM reads), and L2/Shared Memory hit rates.

## 3. NCCL 2.23+ Collectives, NVLink 5, EFAv3 & Gang Scheduling (`k8s/kueue-gang-scheduling.yaml`)

- **Ring, Tree & NVLS (NVLink SHARP)**: Ring AllReduce is bandwidth-optimal for large buffers; Tree AllReduce provides $O(\log N)$ latency across nodes; on Hopper NVSwitch and Blackwell NVLink 5 (1.8 TB/s bidirectional per GPU), `NCCL_NVLS_ENABLE=1` offloads reductions directly to NVSwitch hardware (`NCCL_ALGO=Ring,Tree,NVLS`).
- **EFAv3 / GPUDirect RDMA**: `k8s/workloads/nccl-allreduce-test.yaml` enables `FI_PROVIDER=efa`, `FI_EFA_USE_DEVICE_RDMA=1`, `NCCL_NET_GDR_LEVEL=5`, `NCCL_CROSS_NIC=1`, and `IPC_LOCK` capability for zero-copy RDMA pinned memory. On Spectrum-X RoCEv2 Ethernet clusters, switch `FI_PROVIDER=mlx` with hardware PFC/ECN congestion control.
- **Why Kueue Gang Scheduling & TAS Matter**: Standard `kube-scheduler` schedules pods one-by-one. If an 8-worker FSDP job gets 6 pods scheduled and 2 remain `Pending`, those 6 GPUs sit idle holding VRAM forever (`deadlock`). `Kueue` (`k8s/kueue-gang-scheduling.yaml`) queues jobs with priority preemption, DRA quota accounting, and Topology-Aware Scheduling (`nvidia.com/gpu.clique`), admitting all pods atomically only when full quota exists.
