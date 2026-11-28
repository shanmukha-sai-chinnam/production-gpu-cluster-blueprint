# Tutorial 01: Linux Kernel Tuning, First CUDA & Triton Kernels, and Hardware Failure Labs

This Level 1 tutorial takes you from bare-metal Linux host preparation (`sysctl`, HugePages, and Container Device Interface) to compiling your first CUDA C++ kernel (`vector_add.cu`), analyzing a fused `@triton.jit` kernel (`fused_rmsnorm_rope.py`) with the Roofline model, and diagnosing PCIe fallback and thermal/power throttling faults.

---

## 1. Preparing the Linux GPU Host

Default Linux server defaults throttle 100GbE–400GbE NCCL collectives, fragment pinned host memory, and trigger NUMA page-migration jitter during DMA transfers.

### Step 1.1: Kernel Networking & VM Tuning

Inspect [99-ai-gpu-node.conf](../system/sysctl/99-ai-gpu-node.conf) and apply it on GPU worker nodes (or via cloud-init in [gpu-node-pool](../terraform/modules/gpu-node-pool/main.tf)):

```bash
sudo cp system/sysctl/99-ai-gpu-node.conf /etc/sysctl.d/99-ai-gpu-node.conf
sudo sysctl --system
```

Key parameters and why they exist:
- `net.core.rmem_max = 134217728` / `net.core.wmem_max = 134217728`: 128 MiB TCP socket buffers prevent window starvation during inter-node AllReduce rings.
- `net.ipv4.tcp_congestion_control = bbr` + `net.core.default_qdisc = fq`: sustains line rate across micro-burst packet drops at barrier synchronizations.
- `vm.swappiness = 1`: keeps pinned CUDA host memory (`cudaMallocHost`) and KV-cache offloads out of swap.
- `vm.max_map_count = 2097152`: prevents `ENOMEM` when `mmap`-loading sharded `.safetensors` checkpoints or Ray Plasma objects.
- `kernel.numa_balancing = 0`: stops the kernel from migrating pages across NUMA sockets while PCIe/RDMA DMA engines hold physical mappings.

### Step 1.2: CPU Performance Governor & 2 MiB HugePages

Run [setup-hugepages.sh](../system/hugepages/setup-hugepages.sh) to lock the CPU frequency governor to `performance`, switch Transparent Huge Pages (THP) to `madvise` (avoiding synchronous `khugepaged` latency spikes during inference), and pre-allocate 2048 explicit 2 MiB HugePages (4 GiB total) for pinned RDMA/DMA buffers:

```bash
bash -n system/hugepages/setup-hugepages.sh
# On a bare-metal/EC2 Linux GPU node:
sudo bash system/hugepages/setup-hugepages.sh
grep -E "HugePages_Total|Hugepagesize" /proc/meminfo
```

### Step 1.3: Container Device Interface (CDI) for containerd

Instead of baking host driver `.so` versions into container images, modern runtimes use CDI (`/etc/cdi/nvidia.yaml`). Review [configure-containerd.sh](../system/nvidia-ctk/configure-containerd.sh):

```bash
cat system/nvidia-ctk/configure-containerd.sh
# On a node with containerd + NVIDIA driver installed:
sudo bash system/nvidia-ctk/configure-containerd.sh
```

See [Linux Kernel, HugePages & CUDA Tuning](../docs/kernel-and-cuda-tuning.md) for the complete reference table.

---

## 2. Compiling & Running Your First CUDA Kernel (`vector_add.cu`)

[vector_add.cu](../system/cuda/vector_add.cu) validates three production readiness invariants before a GPU node accepts training pods:
1. **Driver/Runtime ABI match**: calls `cudaGetDeviceProperties` and prints compute capability, SM count, VRAM, and ECC state.
2. **Thread/Block/Grid indexing**: executes a grid-stride `vector_add_kernel` across 64M `float` elements (`256 MiB` per array, `3 * 256 MiB` = `768 MiB` per kernel pass).
3. **Effective HBM Bandwidth**: times 20 iterations with `cudaEventElapsedTime` and computes measured `GB/s`.

### Option A: Compile Locally with `nvcc`

```bash
nvcc -O3 -arch=sm_90 system/cuda/vector_add.cu -o /tmp/cuda_vector_add
/tmp/cuda_vector_add
```

### Option B: Multi-Architecture Container Build (`sm_80`, `sm_90`, `sm_100`)

[system/cuda/Dockerfile](../system/cuda/Dockerfile) builds a multi-stage CUDA 12.9 smoke binary targeting Ampere (`sm_80`), Hopper (`sm_90`), and Blackwell (`sm_100`):

```bash
docker build -t gpu-smoke:12.9 -f system/cuda/Dockerfile system/cuda
docker run --rm --gpus all gpu-smoke:12.9
```

Expected healthy bandwidth benchmarks (roughly 75%–90% of theoretical HBM peak for simple streaming kernels):
- **A100 SXM4 (2.04 TB/s peak)**: ~1,550–1,750 GB/s
- **H100 SXM5 (3.35 TB/s peak)**: ~2,600–2,950 GB/s
- **B200 SXM (8.00 TB/s peak)**: ~6,400–7,100 GB/s

---

## 3. Fused Triton Kernel (`fused_rmsnorm_rope.py`) & Roofline Math

Writing raw CUDA C++ for every Transformer operator is slow to iterate on. OpenAI **Triton** compiles Python-like tile programs (`@triton.jit`) into PTX/SASS while letting you control SRAM residency and operator fusion.

### Why Fusion Matters: The Roofline Model

For `N` tokens and hidden dimension `D` in `bf16` (`b = 2` bytes):
- **Unfused eager RMSNorm** performs multiple HBM round-trips for intermediate tensors (`x^2`, `mean`, `rsqrt`, `normed`), moving `(7ND + 4N + D) * b` bytes.
- **Single-pass `fused_rmsnorm_kernel`** keeps intermediates in on-chip SRAM registers, reading `x` and `weight` once and writing `out` once: `(2ND + D) * b` bytes.

Compute the exact Roofline numbers on CPU (zero GPU required) using [fused_rmsnorm_rope.py](../system/triton/fused_rmsnorm_rope.py):

```bash
python3 system/triton/fused_rmsnorm_rope.py --hidden-dim 4096 --tokens 2048 --dtype bf16
python3 system/triton/fused_rmsnorm_rope.py --hidden-dim 8192 --tokens 4096 --dtype bf16 --json
```

Look at the arithmetic intensity (`AI = FLOPs / HBM_bytes`):
- **Fused RMSNorm AI**: `~1.0 FLOP/byte`
- **Hardware Ridge Point (`Peak BF16 TFLOP/s / Peak HBM TB/s`)**:
  - A100: `312 / 2.039 = 153.0 FLOPs/byte`
  - H100: `989 / 3.350 = 295.2 FLOPs/byte`
  - B200: `2250 / 8.000 = 281.2 FLOPs/byte`

Because `AI (~1.0)` is ~300x below the ridge point, normalization and rotary embeddings are strictly **memory-bandwidth bound**. Fusing them cuts HBM traffic by **~71%** and yields a **~3.5x speedup** without changing Tensor Core clock rates.

Verify the pure-Python mathematical reference and conservation laws (unit RMS norm and RoPE L2-norm invariance) via pytest:

```bash
uv run --no-project --with pyyaml --with pytest pytest -v tests/test_triton_kernel.py
```

---

## 4. Failure Labs: Diagnosing PCIe Fallback, Power Throttling & XID Faults

Use the hardware audit script and the local Mock DCGM fault injector to practice triaging real production degradations.

```mermaid
flowchart TD
    S["Symptom: Training step time 2x slower"] --> C1{"Check nvidia-smi topo -m"}
    C1 -->|"SYS or NODE instead of NVn"| F1["PCIe / NUMA Fallback\nCheck NCCL_P2P_LEVEL, ACS, GPU-NIC affinity"]
    C1 -->|"NVLink / NVSwitch healthy"| C2{"Check DCGM_FI_DEV_POWER_USAGE\nand DCGM_FI_DEV_GPU_TEMP"}
    C2 -->|"Temp > 82C or Power at TDP cap"| F2["Thermal / Power Throttling\nSM clock drops below boost MHz"]
    C2 -->|"Normal thermals and power"| C3{"Check DCGM_FI_DEV_XID_ERRORS\nand dmesg NVRM Xid"}
    C3 -->|"XID 79 / 94 / 95 / 119 / 120"| F3["Hardware / GSP Fault\nCordon node via NPD & drain workload"]
```

### Lab A: Hardware Topology & XID Audit

Run [audit_gpu_topology.sh](../system/cuda/audit_gpu_topology.sh) on a GPU node (gracefully exits on CPU-only hosts):

```bash
bash system/cuda/audit_gpu_topology.sh
```

What to inspect:
1. `nvidia-smi topo -m`: Intra-node GPUs should show `NV4`–`NV18` (NVLink/NVSwitch). Seeing `SYS` (cross-NUMA QPI/UPI) or `PHB` between GPUs means NVLink failed or PCIe Access Control Services (ACS) forced P2P traffic through the host root complex.
2. `pcie.link.gen.current` & `pcie.link.width.current`: An H100/A100 dropping from `Gen5 x16` (or `Gen4 x16`) to `x8` or `Gen1` idle state under load indicates riser/PCIe retraining faults.
3. `dmesg` XID scan: Critical codes `79` (GPU fallen off bus), `94`/`95` (contained/uncontained ECC error), `119`/`120` (GSP RPC timeout/fatal error), and `140` (unrecovered ECC/NVLink fault) require immediate node cordon.

### Lab B: Simulate Thermal Spike, VRAM Saturation & XID 79 Locally

Use [exporter.py](../local/mock-dcgm/exporter.py) to inject faults and inspect live Prometheus metrics without GPU hardware:

```bash
# Terminal 1: Start Mock DCGM exporter with thermal spike (88C), XID 79, and 97% VRAM on GPU 0
SIMULATED_GPU_MODEL="NVIDIA H100-SXM5-80GB" \
SIMULATED_FAULT_GPU=0 \
SIMULATED_THERMAL_SPIKE_C=88 \
SIMULATED_XID_ERROR=79 \
SIMULATED_VRAM_PRESSURE=0.97 \
uv run --no-project --with prometheus-client python3 local/mock-dcgm/exporter.py
```

```bash
# Terminal 2: Inspect fault state and Prometheus exposition metrics
curl -s http://localhost:9400/healthz && echo ""
curl -s http://localhost:9400/faults | python3 -m json.tool
curl -s http://localhost:9400/metrics | grep -E "DCGM_FI_DEV_(GPU_TEMP|SM_CLOCK|XID_ERRORS|FB_USED)"
```

Observe how `SIMULATED_THERMAL_SPIKE_C=88` triggers SM clock throttling (`DCGM_FI_DEV_SM_CLOCK` drops) and maps directly to the `HighGPUTemperature` (`> 82C`), `GPUMemorySaturation` (`> 95%`), and `GPUXIDHardwareFault` alerts in [dcgm-servicemonitor.yaml](../k8s/telemetry/dcgm-servicemonitor.yaml).

---

**Next**: Proceed to [Tutorial 02 — Kubernetes GPU Sharing, DRA GA, HAMi & Kueue TAS](02-k8s-gpu-sharing-dra-kueue-tas.md).
