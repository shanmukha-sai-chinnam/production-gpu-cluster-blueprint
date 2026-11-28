# Cluster Architecture

`production-gpu-cluster-blueprint` provisions an isolated, multi-tenant Kubernetes GPU cluster split across control/telemetry CPU pools, on-demand inference GPU pools, and preemptible Spot GPU training pools.

## Network & VPC Topology

```
VPC (10.100.0.0/16)
├── Public Subnets (AZ-a, AZ-b, [AZ-c])
│   ├── Internet Gateway
│   └── NAT Gateway (outbound package pulls)
├── Private Subnets (AZ-a, AZ-b, [AZ-c])
│   ├── S3 Gateway VPC Endpoint (zero NAT egress cost for weights & checkpoints)
│   ├── System Node Pool (m6i.xlarge: Prometheus, Grafana, Operators, Ingress)
│   ├── On-Demand GPU Pool (g5/p4d: tainted nvidia.com/gpu=present:NoSchedule)
│   └── Spot GPU Pool (g5/p4d: tainted nvidia.com/gpu=spot:NoSchedule)
└── Security Groups
    └── Intra-VPC full-mesh rule (NCCL AllReduce, Ray GCS/Object Store, Kubelet)
```

### Design Invariants

1. **S3 Gateway & ECR PrivateLink Endpoints**: Model weights (8B-70B+ parameters) and FSDP checkpoints bypass the NAT Gateway via `aws_vpc_endpoint.s3`. In production (`enable_vpc_interface_endpoints = true`), PrivateLink endpoints (`ecr.api`, `ecr.dkr`, `sts`, `logs`) also keep 20+ GiB NGC container image pulls off the NAT Gateway, while `single_nat_gateway = false` provides per-AZ NAT HA.
2. **EKS 1.35 Control Plane, Access Entries & Pod Identity**: Control plane defaults to Kubernetes `1.35` (supporting DRA GA `resource.k8s.io/v1`) with `authentication_mode = "API_AND_CONFIG_MAP"`, `eks-pod-identity-agent`, and reusable least-privilege IRSA roles (`terraform/modules/irsa-role`). OpenTofu S3 state locking uses native conditional writes (`use_lockfile = true`).
3. **Workload Isolation via Taints & Tolerations**:
   - System pods (`kube-prometheus-stack`, KEDA, KubeRay operator, ingress) schedule strictly onto CPU instances (`system-pool`).
   - GPU node pools carry `NoSchedule` taints (`nvidia.com/gpu=present` or `nvidia.com/gpu=spot`), preventing non-GPU pods from consuming host RAM or network bandwidth on GPU nodes.
4. **EFAv3 / EFAv4 & Spectrum-X RoCEv2 Fabrics**: Setting `enable_efa = true` attaches Elastic Fabric Adapter interfaces in `terraform/modules/gpu-node-pool/main.tf`. On single-NIC instances (`g5.12xlarge`, `p4d.24xlarge`), `efa_network_cards = 1` attaches an `efa` primary interface; on multi-card EFAv3/EFAv4 instances (`p5en.48xlarge`, `p6-b200.48xlarge`), card 0 device 0 stays `interface` (ENA) for Kubernetes control-plane traffic and additional cards attach as `efa-only`. For Spectrum-X Ethernet clusters using ConnectX-7/SuperNICs, set `FI_PROVIDER=mlx` with lossless RoCEv2 (PFC/ECN).
5. **IMDSv2 Hop Limit = 2**: Required by containerized `aws-node-termination-handler` pods polling instance spot interruption metadata from inside the pod network namespace.

## NVIDIA GPU Operator Lifecycle

The GPU Operator (`k8s/nvidia-operator-values.yaml`) manages the host software stack declaratively as Kubernetes DaemonSets:

1. **Driver DaemonSet** (`driver.kernelModuleType: "open"`): Loads NVIDIA open kernel modules (`nvidia.ko`, `nvidia-uvm.ko`), supporting Hopper/Blackwell and modern Linux DMA-BUF GPUDirect RDMA.
2. **Container Toolkit (`nvidia-ctk`) & CDI (`cdi.enabled: true`)**: Injects libnvidia-container and generates `/etc/cdi/nvidia.yaml` for containerd.
3. **GPU Feature Discovery (GFD)**: Labels nodes automatically with PCI product IDs, CUDA capability, VRAM size, MNNVL `nvidia.com/gpu.clique`, and active MIG strategy (`nvidia.com/mig.strategy=mixed`).
4. **MIG Manager**: Reconfigures hardware MIG geometry dynamically based on node labels referencing `custom-mig-config`.
5. **Device Plugin & DRA**: Advertises `nvidia.com/gpu` / `nvidia.com/mig-*` extended resources alongside Kubernetes `resource.k8s.io/v1` DRA `ResourceSlice` objects.
6. **DCGM Exporter** (`internalTrafficPolicy: "Local"`): Polls NVML counters at 2-5 second intervals on port `9400` (`/metrics`).
