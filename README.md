# Production GPU Cluster Blueprint

Automated OpenTofu Infrastructure-as-Code, Linux kernel tuning, CUDA verification tooling, and multi-tenant Kubernetes GPU scheduling with DCGM, Prometheus, and Grafana telemetry.

---

## Architecture

```mermaid
flowchart TB
    subgraph Cloud["VPC (10.100.0.0/16)"]
        S3["S3 Gateway VPC Endpoint"]
        SYS["System Pool (m6i.xlarge)\nOperators, Prometheus, Grafana"]
        OND["On-Demand GPU Pool (g5 / p4d)\nnvidia.com/gpu=present:NoSchedule"]
        SPOT["Spot GPU Pool (g5 / p4d)\nnvidia.com/gpu=spot:NoSchedule"]
    end

    subgraph WorkerNode["GPU Worker Node Stack"]
        SYSCTL["Kernel Tuning\nBBR, 128MiB TCP, HugePages"]
        CTK["NVIDIA Container Toolkit\nCDI (/etc/cdi/nvidia.yaml)"]
        OP["NVIDIA GPU Operator\nDriver, Device Plugin, MIG, Kueue"]
        DCGM["DCGM Exporter\n(:9400/metrics)"]
        SYSCTL --> CTK --> OP --> DCGM
    end

    OND --> SYSCTL
    SPOT --> SYSCTL
    DCGM -->|"2s-5s Scrape"| PROM["Prometheus & Alertmanager"]
    PROM --> GRAF["Grafana GPU Dashboard"]
    OND -->|"Zero NAT Egress"| S3
```

---

## Repository Structure

```
production-gpu-cluster-blueprint/
├── docs/
│   ├── architecture.md                     # VPC, S3/ECR endpoints, EFAv3, IRSA/Pod Identity, GPU Operator
│   ├── kernel-and-cuda-tuning.md           # Sysctl network/VM buffers, HugePages, CDI, CUDA sm_80/90/100
│   ├── gpu-scheduling-strategies.md        # Exclusive GPU vs MIG vs Time-Slicing vs K8s 1.34+ DRA GA
│   └── profiling-and-nccl-internals.md     # H100/B200 Roofline, nsys/ncu, NCCL 2.23+ NVLS, Kueue TAS
├── tutorials/
│   ├── README.md                           # Progressive Level 1 -> Level 2 -> Level 3 learning index
│   ├── 01-linux-cuda-first-kernel.md       # Sysctl/HugePages/CDI, CUDA/Triton kernels, Roofline & fault labs
│   ├── 02-k8s-gpu-sharing-dra-kueue-tas.md # Kind + Mock DCGM, MIG/Time-Slicing, DRA GA, HAMi, Kueue TAS
│   └── 03-storage-slinky-ebpf-failure-labs.md # GDS cuFile vs 3FS CRAQ/USRBIO, Slinky, Tetragon & chaos drills
├── system/
│   ├── sysctl/99-ai-gpu-node.conf          # 128MiB socket buffers, BBR, vm.swappiness=1, max_map_count
│   ├── hugepages/setup-hugepages.sh        # CPU performance governor, THP madvise, 2MiB HugePages
│   ├── nvidia-ctk/configure-containerd.sh  # containerd 1.7/2.0 runtime + CDI spec generation
│   ├── storage/
│   │   └── gds_io_bench.py                 # GPUDirect Storage cuFile vs bounce fallback & 3FS CRAQ/USRBIO CLI
│   ├── triton/
│   │   └── fused_rmsnorm_rope.py           # Triton @triton.jit RMSNorm+RoPE lab & A100/H100/B200 Roofline CLI
│   └── cuda/
│       ├── vector_add.cu                   # CUDA kernel + HBM memory bandwidth benchmark
│       ├── Dockerfile                      # Multi-stage sm_80/sm_90/sm_100 CUDA 12.9 smoke image
│       └── audit_gpu_topology.sh           # NVLink/PCIe matrix, MNNVL clique, IMEX, EFA, XID audit
├── terraform/
│   ├── versions.tf                         # OpenTofu >=1.8.0 (use_lockfile) + AWS/K8s/Helm/TLS pins
│   ├── variables.tf                        # Validated EKS 1.35, CIDR, EFAv3, Pod Identity & pool vars
│   ├── main.tf                             # EKS 1.35 (API_AND_CONFIG_MAP), Pod Identity, system + GPU pools
│   ├── irsa.tf                             # Least-privilege IAM Roles for Ray S3 & Cluster Autoscaler
│   ├── outputs.tf                          # Cluster endpoint, OIDC ARN, VPC/subnet/pool/IRSA outputs
│   ├── envs/                               # dev.tfvars and prod.tfvars environment overlays
│   └── modules/
│       ├── vpc/                            # Multi-AZ VPC, HA NAT, S3 Gateway & ECR PrivateLink endpoints
│       ├── irsa-role/                      # Reusable least-privilege OIDC IRSA module
│       └── gpu-node-pool/                  # Launch template (IMDSv2, gp3 6000 IOPS, EFAv3 efa-only, sysctl)
├── k8s/
│   ├── namespaces.yaml                     # gpu-operator, telemetry, workloads-*, ray-system
│   ├── nvidia-operator-values.yaml         # GPU Operator v25.10+ (open modules, CDI, mixed MIG, DCGM)
│   ├── node-problem-detector-gpu.yaml      # NPD v1.37.0 DaemonSet monitoring XID + GSP firmware faults
│   ├── mig-config.yaml                     # A100/H100 MIG profiles (all-balanced, inference-dense, dual-40g)
│   ├── timeslicing-config.yaml             # 4x and 8x virtual GPU time-slicing ConfigMaps
│   ├── resource-quotas.yaml                # PriorityClasses + tenant ResourceQuotas & LimitRanges
│   ├── kueue-gang-scheduling.yaml          # Kueue v1beta2 gang scheduling, TAS Topology & DRA accounting
│   ├── dra-gpu-resourceclaim.yaml          # K8s 1.34+ DRA GA DeviceClass, ComputeDomain & IMEX jobs
│   ├── hami-vgpu-config.yaml               # HAMi fractional vGPU (gpumem/gpucores) & dynamic MIG policy
│   ├── slinky-slurm-cluster.yaml           # Slinky slurm-operator HA Controller, GPU NodeSet & LoginSet
│   ├── workloads/                          # MIG tenant pods, time-sliced sandbox, NCCL 2.23+ & CUDA Jobs
│   └── telemetry/
│       ├── prometheus-values.yaml          # kube-prometheus-stack values + GPU alerting rules
│       ├── dcgm-servicemonitor.yaml        # ServiceMonitor + PrometheusRule (temp, OOM, XID, idle)
│       ├── tetragon-gpu-tracing-policy.yaml # Cilium Tetragon eBPF TracingPolicy (/dev/nvidia*, .safetensors, egress)
│       └── grafana-gpu-dashboard.json      # 7-panel DCGM telemetry dashboard
├── local/
│   ├── kind-cluster.yaml                   # 3-node Kind cluster (1 control-plane + 2 labeled workers)
│   └── mock-dcgm/
│       ├── exporter.py                     # Mock DCGM exporter (11 authentic metrics + /healthz)
│       └── daemonset.yaml                  # Local DaemonSet + Service for Kind
├── tests/
│   ├── test_mock_dcgm.py                   # Unit tests for metric bounds, Prometheus text, Grafana JSON
│   ├── test_k8s_specs.py                   # PriorityClass, quota, time-slicing, and Kueue queue validation
│   ├── test_triton_kernel.py               # RMSNorm/RoPE parity, conservation laws, and Roofline checks
│   ├── test_storage_slinky_ebpf.py         # GDS/3FS CLI, Slinky, HAMi, Tetragon & tutorial checks
│   └── validate_manifests.sh               # OpenTofu fmt, bash -n, YAML parse verification
├── justfile                                # Task runner recipes
└── .github/workflows/ci.yml                # Automated CI validation pipeline
```

---

## Core Capabilities

1. **Modular OpenTofu Provisioning**:
   - Multi-AZ VPC (`terraform/modules/vpc`) with S3 Gateway + optional PrivateLink ECR/STS/Logs endpoints and per-AZ NAT HA in production to eliminate NAT Gateway data-processing charges.
   - Isolated node pools (`terraform/modules/gpu-node-pool`) enforcing IMDSv2 (`hop_limit=2`), 300-500 GiB gp3 NVMe volumes (6000 IOPS, 400 MB/s), EFA/EFAv3 (`efa-only` multi-card) NICs, and boot-time sysctl tuning.
   - EKS `1.35` control plane with `API_AND_CONFIG_MAP` access mode, Pod Identity Agent, reusable `modules/irsa-role`, and OpenTofu native S3 locking (`use_lockfile = true`).

2. **Linux Kernel, CUDA & Triton Verification**:
   - `system/sysctl/99-ai-gpu-node.conf`: Sets 128 MiB socket buffers, `tcp_congestion_control=bbr`, `vm.swappiness=1`, `vm.max_map_count=2097152`, and disables automatic NUMA page migration.
   - `system/cuda/vector_add.cu`: Verifies CUDA compute capability, ECC status, and measures effective HBM bandwidth across 64M elements.
   - `system/triton/fused_rmsnorm_rope.py`: Provides guarded `@triton.jit` fused RMSNorm/RoPE GPU kernels, pure-Python mathematical references, and an A100/H100/B200 HBM Roofline CLI (`--hidden-dim`, `--tokens`, `--dtype`).

3. **Multi-Tenant Kubernetes Scheduling**:
   - **Kubernetes 1.34+ DRA GA & Blackwell MNNVL** (`k8s/dra-gpu-resourceclaim.yaml`): `resource.k8s.io/v1` `DeviceClass` + `ResourceClaimTemplate`, `resource.nvidia.com/v1beta1` `GpuConfig`, and `ComputeDomain` IMEX channel orchestration.
   - **Kueue v0.18+ (`v1beta2`) Gang Scheduling & TAS** (`k8s/kueue-gang-scheduling.yaml`): `Topology`-aware scheduling (`nvidia.com/gpu.clique`) and DRA `deviceClassMappings` quota accounting.
   - **MIG Partitioning & Time-Slicing** (`k8s/mig-config.yaml`, `k8s/timeslicing-config.yaml`): Hardware-isolated `1g.10gb`/`2g.20gb`/`3g.40gb` slices and 4x/8x temporal oversubscription with `failRequestsGreaterThanOne: true`.
   - **HAMi Fractional vGPU & Slinky Slurm-on-K8s** (`k8s/hami-vgpu-config.yaml`, `k8s/slinky-slurm-cluster.yaml`): Fine-grained `nvidia.com/gpumem` + `nvidia.com/gpucores` sharing with dynamic MIG geometry, plus `slinky.slurm.net/v1alpha1` HA `Controller`, GPU `NodeSet`, and `LoginSet` hardened to restricted Pod security defaults.
   - **Tenant Quotas & Preemption** (`k8s/resource-quotas.yaml`): `inference-critical` PriorityClass (`100000`) preempts `batch-training-preemptible` (`1000`).

4. **AI Storage Diagnostics, DCGM Telemetry & Tetragon eBPF Security**:
   - `system/storage/gds_io_bench.py`: Models GPUDirect Storage (`cuFile` P2P DMA vs silent `cudaMallocManaged`/unaligned bounce-buffer fallback), DeepSeek 3FS CRAQ/USRBIO chunk throughput, and checkpoint save times (`HBM -> NVMe/3FS`).
   - `k8s/telemetry/tetragon-gpu-tracing-policy.yaml`: `cilium.io/v1alpha1` `TracingPolicy` auditing `/dev/nvidia*` device opens, unauthorized `.safetensors` writes, and unexpected outbound socket egress.
   - Scrapes 11 DCGM metrics (`DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_GPU_TEMP`, `DCGM_FI_DEV_POWER_USAGE`, `DCGM_FI_DEV_SM_CLOCK`, `DCGM_FI_PROF_PCIE_RX_BYTES`, `DCGM_FI_PROF_PCIE_TX_BYTES`, `DCGM_FI_PROF_NVLINK_TX_BYTES`, `DCGM_FI_DEV_XID_ERRORS`).
   - Prometheus alerts fire on thermal throttling (`>82C`), VRAM saturation (`>95%`), XID hardware faults (`increase(DCGM_FI_DEV_XID_ERRORS[5m]) > 0`), power cap proximity (`>380W`), and idle GPU allocation (`<5%` util for 15m).

---

## Local-First Quickstart (Kind + Mock DCGM)

```bash
# 1. Create local 3-node Kind cluster with telemetry ports mapped
just kind-up

# 2. Deploy namespaces, Mock DCGM DaemonSet, kube-prometheus-stack, and ServiceMonitor
just telemetry-up

# 3. Verify OpenTofu formatting, YAML manifests, shell scripts, and Python tests
just test
```

Endpoints when running locally:
- Grafana: `http://localhost:3000` (import `k8s/telemetry/grafana-gpu-dashboard.json`)
- Prometheus: `http://localhost:9090`

---

## Documentation & Tutorials Index

### Progressive Hands-On Tutorials
- [Tutorials Learning Path (Basics -> Intermediate -> Advanced)](tutorials/README.md)
- [01 — Linux Kernel, CUDA & First Triton Kernel](tutorials/01-linux-cuda-first-kernel.md)
- [02 — Kubernetes GPU Sharing, DRA GA, HAMi & Kueue TAS](tutorials/02-k8s-gpu-sharing-dra-kueue-tas.md)
- [03 — High-Throughput AI Storage, Slinky, Tetragon eBPF & Chaos Drills](tutorials/03-storage-slinky-ebpf-failure-labs.md)

### Architecture & Reference Docs
- [Architecture & Node Pool Design](docs/architecture.md)
- [Linux Kernel, HugePages & CUDA Tuning](docs/kernel-and-cuda-tuning.md)
- [MIG vs Time-Slicing vs Exclusive GPU Scheduling](docs/gpu-scheduling-strategies.md)
- [GPU Profiling, Roofline Model & NCCL Internals](docs/profiling-and-nccl-internals.md)
