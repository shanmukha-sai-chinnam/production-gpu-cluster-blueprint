# Kubernetes GPU Scheduling Strategies

Selecting the right GPU allocation mode balances utilization efficiency against cross-tenant fault and latency isolation.

## Comparison Matrix

| Mode | Hardware Requirement | Memory Isolation | Compute Isolation | Fault Isolation | Recommended Workload |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exclusive GPU (`nvidia.com/gpu: 1`)** | Any NVIDIA GPU | 100% dedicated VRAM | 100% SMs | Complete | 70B+ LLM serving, FSDP multi-GPU training |
| **MIG (Multi-Instance GPU)** | Ampere (A100/A30) or Hopper (H100/H200) | Dedicated hardware memory controllers & L2 slices | Dedicated Streaming Multiprocessors (SMs) | Complete (XID/OOM contained to slice) | Multi-tenant production inference & embedding services |
| **Time-Slicing** | Any NVIDIA GPU | None (shared global VRAM; OOM risk) | Temporal context switching | None (crash/hang affects co-tenants) | Dev sandboxes, CI smoke tests, low-QPS batch workers |
| **MPS (Multi-Process Service)** | Any NVIDIA GPU (Volta+) | Optional `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` | Spatial SM sharing | Partial (fatal fault resets daemon) | Co-located trusted inference pipelines |

## MIG Profile Geometry (NVIDIA A100-80GB / H100-80GB)

Each A100/H100 exposes 7 compute slices (GPCs) and 8 memory slices (~10 GiB each):

- `1g.10gb`: 1/7th compute, 10 GiB VRAM (max 7 instances per GPU) -> Embedding models, 1B-3B draft models, rerankers.
- `2g.20gb`: 2/7th compute, 20 GiB VRAM (max 3 instances per GPU) -> Quantized 7B-8B models (AWQ/FP8).
- `3g.40gb`: 3/7th compute, 40 GiB VRAM (max 2 instances per GPU) -> FP16 8B-13B inference or LoRA fine-tuning.
- `7g.80gb`: Full GPU -> 70B quantized models or multi-node FSDP shards.

Configurations live in `k8s/mig-config.yaml` (`all-balanced`, `inference-dense`, `training-dual-40g`) and are applied per-node via label:

```bash
kubectl label nodes <gpu-node-name> nvidia.com/mig.config=all-balanced --overwrite
```

## Time-Slicing Configuration

Configured in `k8s/timeslicing-config.yaml` with `failRequestsGreaterThanOne: true`. Setting `failRequestsGreaterThanOne: true` prevents a pod from requesting `nvidia.com/gpu: 2` when virtual replicas are backed by a single physical card, avoiding false multi-GPU assumptions in NCCL.

## Kubernetes 1.34+ DRA GA & NVIDIA ComputeDomain (GB200 NVL72)

Legacy Device Plugins expose GPUs only as opaque integer counts (`nvidia.com/gpu: 8`). **Dynamic Resource Allocation (DRA)**, GA in Kubernetes 1.34+ under `resource.k8s.io/v1` (`k8s/dra-gpu-resourceclaim.yaml`), replaces opaque integers with structured `DeviceClass` and `ResourceClaimTemplate` CEL selectors (`memory >= 80Gi`, `architecture == "Blackwell"`, `cudaComputeCapability.major >= 10`) and `resource.nvidia.com/v1beta1` `GpuConfig` parameters:

- **Topology & Fabric Isolation**: `constraints.matchAttribute: "gpu.nvidia.com/nvlink-domain"` guarantees all GPUs in a claim sit inside the same physical NVSwitch island.
- **Multi-Node NVLink (`ComputeDomain` + IMEX)**: On rack-scale Blackwell systems (GB200 NVL72), the NVIDIA DRA driver provisions an ephemeral `ComputeDomain` (`resource.nvidia.com/v1beta1`, `numNodes: 0` in `driverManaged` mode) that dynamically creates the IMEX `ResourceClaimTemplate` (`blackwell-imex-channel-claim`) and injects `/dev/nvidia-caps-imex-channels/channelN` into pods scheduled within the same `nvidia.com/gpu.clique`.
- **Kueue v0.18+ (`v1beta2`) DRA & Topology-Aware Scheduling**: `k8s/kueue-gang-scheduling.yaml` configures `deviceClassMappings` (`gpu.nvidia.com` -> `nvidia.com/dra-gpu`) with `KueueDRAIntegration` and a `Topology` CRD (`datacenter-nvlink-topology`) so gang-scheduled distributed jobs account for DRA quota and land within a single NVLink clique without deadlocking.
