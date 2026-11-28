# Hands-On GPU Infrastructure Tutorials

Progressive learning path from single-node Linux kernel tuning and first CUDA/Triton kernels to multi-tenant Kubernetes GPU scheduling, high-throughput AI storage, Slurm-on-Kubernetes convergence, and eBPF runtime security failure drills.

```mermaid
flowchart LR
    L1["Level 1: Basics\nLinux Sysctl, HugePages, CDI\nFirst CUDA & Triton Kernels"] --> L2["Level 2: Intermediate\nKind + Mock DCGM, MIG, Time-Slicing\nDRA GA, HAMi vGPU, Kueue TAS"]
    L2 --> L3["Level 3: Advanced + Failure Drills\nGDS cuFile vs 3FS CRAQ/USRBIO\nSlinky Slurm-on-K8s & Tetragon eBPF"]
```

---

## Learning Path Index

| Level | Tutorial | Key Topics | Primary Files Used |
| :--- | :--- | :--- | :--- |
| **Level 1 (Basics)** | [01 — Linux Kernel, CUDA & First Triton Kernel](01-linux-cuda-first-kernel.md) | `sysctl`, 2 MiB HugePages, Container Device Interface (CDI), `vector_add.cu`, `@triton.jit` RMSNorm+RoPE, Roofline math, PCIe/thermal failure labs | [99-ai-gpu-node.conf](../system/sysctl/99-ai-gpu-node.conf), [setup-hugepages.sh](../system/hugepages/setup-hugepages.sh), [configure-containerd.sh](../system/nvidia-ctk/configure-containerd.sh), [vector_add.cu](../system/cuda/vector_add.cu), [fused_rmsnorm_rope.py](../system/triton/fused_rmsnorm_rope.py), [audit_gpu_topology.sh](../system/cuda/audit_gpu_topology.sh) |
| **Level 2 (Intermediate)** | [02 — Kubernetes GPU Sharing, DRA GA, HAMi & Kueue TAS](02-k8s-gpu-sharing-dra-kueue-tas.md) | 3-node Kind cluster, Mock DCGM + Grafana, MIG profiles, 4x/8x Time-Slicing, K8s v1.35+ DRA (`DeviceClass`, `ResourceClaimTemplate`, `ComputeDomain`), HAMi fractional vGPU, Kueue `v1beta2` TAS | [kind-cluster.yaml](../local/kind-cluster.yaml), [daemonset.yaml](../local/mock-dcgm/daemonset.yaml), [mig-config.yaml](../k8s/mig-config.yaml), [timeslicing-config.yaml](../k8s/timeslicing-config.yaml), [dra-gpu-resourceclaim.yaml](../k8s/dra-gpu-resourceclaim.yaml), [hami-vgpu-config.yaml](../k8s/hami-vgpu-config.yaml), [kueue-gang-scheduling.yaml](../k8s/kueue-gang-scheduling.yaml) |
| **Level 3 (Advanced)** | [03 — High-Throughput AI Storage, Slinky, Tetragon eBPF & Chaos Drills](03-storage-slinky-ebpf-failure-labs.md) | GPUDirect Storage (`cuFile` P2P DMA vs UVM/unaligned fallback), DeepSeek 3FS CRAQ/USRBIO vs JuiceFS, Slinky `slurm-operator` Slurm-on-K8s, Cilium Tetragon eBPF GPU/`.safetensors` tracing, production chaos drills | [gds_io_bench.py](../system/storage/gds_io_bench.py), [slinky-slurm-cluster.yaml](../k8s/slinky-slurm-cluster.yaml), [tetragon-gpu-tracing-policy.yaml](../k8s/telemetry/tetragon-gpu-tracing-policy.yaml), [node-problem-detector-gpu.yaml](../k8s/node-problem-detector-gpu.yaml) |

---

## Reference Architecture & Component Map

Before starting Level 2 or deploying to AWS EKS, review the foundational architecture guides and infrastructure definitions:

- **Architecture & Cloud Infrastructure**:
  - [Cluster Architecture & Design Invariants](../docs/architecture.md)
  - [EKS 1.35 Control Plane & OpenTofu Root](../terraform/main.tf) and [Environment Overlays](../terraform/envs/prod.tfvars)
  - [VPC, S3 Gateway & ECR PrivateLink](../terraform/modules/vpc/main.tf) and [GPU Node Pool Launch Template](../terraform/modules/gpu-node-pool/main.tf)
- **Kernel, Scheduling & Profiling Deep-Dives**:
  - [Linux Kernel, HugePages & CUDA Tuning](../docs/kernel-and-cuda-tuning.md)
  - [GPU Scheduling Strategies (Exclusive, MIG, Time-Slicing, DRA)](../docs/gpu-scheduling-strategies.md)
  - [GPU Profiling, Roofline Model & NCCL Internals](../docs/profiling-and-nccl-internals.md)
- **Kubernetes Core & Telemetry Manifests**:
  - [Namespaces & Pod Security Standards](../k8s/namespaces.yaml) and [Tenant PriorityClasses & ResourceQuotas](../k8s/resource-quotas.yaml)
  - [NVIDIA GPU Operator Values](../k8s/nvidia-operator-values.yaml)
  - [DCGM ServiceMonitor & Prometheus Alerts](../k8s/telemetry/dcgm-servicemonitor.yaml) and [Grafana Dashboard](../k8s/telemetry/grafana-gpu-dashboard.json)

---

## Prerequisites & Local Verification

Every Python diagnostic lab, Roofline model, and Kubernetes manifest validation in these tutorials runs cleanly on CPU-only developer laptops or CI runners via `uv` and `bash`:

```bash
# Run all manifest syntax checks and Python unit tests
bash tests/validate_manifests.sh
uv run --no-project --with pyyaml --with prometheus-client --with pytest pytest -v tests/
```
