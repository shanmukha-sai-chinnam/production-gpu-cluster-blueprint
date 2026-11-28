# Tutorial 02: Kubernetes GPU Sharing, DRA GA, HAMi Fractional vGPU & Kueue TAS

This Level 2 tutorial takes you from bootstrapping a local 3-node Kind cluster with Mock DCGM and Grafana telemetry to multi-tenant GPU partitioning (**MIG**, **Time-Slicing**, **HAMi fractional vGPU**), **Kubernetes v1.35+ Dynamic Resource Allocation (DRA GA)** with Blackwell `ComputeDomain` IMEX channels, and **Kueue `v1beta2` Topology-Aware Scheduling (TAS)**.

```mermaid
flowchart TB
    K["Kind 3-Node Cluster\nMock DCGM + Grafana"] --> SH{"Workload Isolation Tier"}
    SH -->|"Hardware Partition"| MIG["MIG Slices\n1g.10gb / 3g.40gb"]
    SH -->|"Dev Oversubscription"| TS["Time-Slicing 4x/8x\nfailRequestsGreaterThanOne"]
    SH -->|"Sub-GPU Soft Quota"| HAMI["HAMi Fractional vGPU\ngpumem + gpucores"]
    SH -->|"K8s 1.35+ Structured Devices"| DRA["DRA GA + ComputeDomain\nCEL Selectors + NVLink IMEX"]
    DRA --> KUEUE["Kueue v1beta2 TAS\nGang Admission + Clique Affinity"]
```

---

## 1. Local 3-Node Kind Cluster & Mock DCGM Grafana Stack

You do not need expensive cloud GPUs to validate scheduling labels, ServiceMonitors, Prometheus alert rules, and Grafana dashboards.

### Step 1.1: Provision Kind & Deploy Telemetry

Inspect [kind-cluster.yaml](../local/kind-cluster.yaml) (1 control-plane + 2 labeled GPU-simulated worker nodes) and [justfile](../justfile):

```bash
# 1. Create the 3-node Kind cluster with ports 3000 (Grafana) and 9090 (Prometheus) exposed
just kind-up

# 2. Deploy namespaces, Mock DCGM DaemonSet, kube-prometheus-stack, and GPU alerts
just telemetry-up
```

Verify the pods and endpoints:

```bash
kubectl get pods -n telemetry
kubectl port-forward -n telemetry svc/mock-dcgm-exporter 9400:9400 &
curl -s http://localhost:9400/metrics | head -n 25
```

- **Prometheus**: `http://localhost:9090` — check `Status -> Rules` to verify `HighGPUTemperature`, `GPUMemorySaturation`, `GPUXIDHardwareFault`, `GPUPowerCapThrottling`, and `GPUIdleWasteWarning` from [dcgm-servicemonitor.yaml](../k8s/telemetry/dcgm-servicemonitor.yaml).
- **Grafana**: `http://localhost:3000` — import [grafana-gpu-dashboard.json](../k8s/telemetry/grafana-gpu-dashboard.json) to visualize all 7 DCGM panels (SM utilization, framebuffer ratio, temperature, power draw, PCIe RX/TX, NVLink throughput, and XID errors).

---

## 2. MIG Hardware Isolation & Time-Slicing

Choose your sharing boundary before picking a Kubernetes plugin (see [GPU Scheduling Strategies](../docs/gpu-scheduling-strategies.md)):

| Strategy | Memory Isolation | Compute Isolation | Fault Isolation | Best Fit |
| :--- | :--- | :--- | :--- | :--- |
| **MIG** | Hardware memory controllers | Dedicated GPCs/SMs | Complete | Multi-tenant production inference |
| **Time-Slicing** | None (shared VRAM) | Temporal context switch | None | Dev notebooks, CI smoke tests |
| **HAMi vGPU** | Enforced VRAM limit (`gpumem`) | Enforced SM % (`gpucores`) | Process-level | Fractional LLM/embedding density |
| **DRA GA** | Dedicated GPU or MIG/ComputeDomain | Dedicated or shared | Hardware/driver | Multi-node NVLink & Blackwell MNNVL |

### Step 2.1: Multi-Instance GPU (MIG) Profiles

Inspect [mig-config.yaml](../k8s/mig-config.yaml) (`all-balanced`, `inference-dense`, `training-dual-40g`) and deploy the tenant pods in [mig-tenant-pods.yaml](../k8s/workloads/mig-tenant-pods.yaml):

```bash
kubectl apply -f k8s/namespaces.yaml
kubectl apply -f k8s/resource-quotas.yaml
kubectl apply -f k8s/mig-config.yaml
kubectl apply -f k8s/workloads/mig-tenant-pods.yaml
```

Notice how [resource-quotas.yaml](../k8s/resource-quotas.yaml) caps `requests.nvidia.com/mig-1g.10gb` in `workloads-inference` while `inference-critical` PriorityClass (`100000`) preempts `batch-training-preemptible` (`1000`).

### Step 2.2: Safe 4x / 8x Time-Slicing

Inspect [timeslicing-config.yaml](../k8s/timeslicing-config.yaml) and [timesliced-dev-deployment.yaml](../k8s/workloads/timesliced-dev-deployment.yaml). Always enforce `failRequestsGreaterThanOne: true` so a single pod cannot request `nvidia.com/gpu: 2` on a virtualized single-GPU node and deadlock NCCL rings:

```bash
kubectl apply -f k8s/timeslicing-config.yaml
kubectl apply -f k8s/workloads/timesliced-dev-deployment.yaml
```

---

## 3. Kubernetes v1.35+ DRA GA (`DeviceClass`, `ResourceClaimTemplate`, `ComputeDomain`)

Legacy device plugins expose GPUs as opaque integers (`nvidia.com/gpu: 8`). **Dynamic Resource Allocation (DRA)**, GA under `resource.k8s.io/v1` (required by [terraform/variables.tf](../terraform/variables.tf) on EKS `1.35`), replaces opaque counts with CEL attribute filters and fabric topology constraints.

Inspect [dra-gpu-resourceclaim.yaml](../k8s/dra-gpu-resourceclaim.yaml):

1. **`DeviceClass` (`gpu.nvidia.com`)**: Matches devices published by the NVIDIA DRA driver (`device.driver == "gpu.nvidia.com"`).
2. **`ResourceClaimTemplate` (`h100-nvlink-8gpu-claim`)**:
   - CEL selector enforces `memory >= 80Gi` and `architecture == "Hopper"`.
   - `constraints.matchAttribute: "gpu.nvidia.com/nvlink-domain"` guarantees all 8 GPUs reside inside the same NVSwitch domain.
3. **`ComputeDomain` (`blackwell-nvl72-domain`, `resource.nvidia.com/v1beta1`)**:
   - For rack-scale GB200 NVL72 Multi-Node NVLink (MNNVL), `numNodes: 0` (`driverManaged` mode) instructs the `compute-domain-controller` to dynamically create `blackwell-imex-channel-claim` and mount `/dev/nvidia-caps-imex-channels/` across pods in the same `nvidia.com/gpu.clique`.

```bash
kubectl apply -f k8s/dra-gpu-resourceclaim.yaml
kubectl get deviceclass,resourceclaimtemplate -n workloads-training
```

---

## 4. HAMi Fractional vGPU & Dynamic MIG Policy

When MIG slices (`1g.10gb`, `2g.20gb`, `3g.40gb`) are too coarse or you run mixed GPU models (e.g., L40S without MIG alongside H100), **HAMi** provides fine-grained fractional VRAM (`nvidia.com/gpumem`) and SM core (`nvidia.com/gpucores`) isolation plus dynamic MIG switching.

Inspect [hami-vgpu-config.yaml](../k8s/hami-vgpu-config.yaml):
- `hami-vgpu-policy` `ConfigMap` sets `deviceSplitCount: 4`, `gpuSchedulerPolicy: binpack`, `nodeSchedulerPolicy: spread`, and `migGeometriesList` for dynamic MIG geometry switching on A100/H100 nodes.
- `hami-fractional-llm-worker` requests `nvidia.com/gpu: "1"`, `nvidia.com/gpumem: "16384"` (16 GiB), and `nvidia.com/gpucores: "50"` (50% SM budget) inside a hardened non-root container (`runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `capabilities.drop: ["ALL"]`).

```bash
kubectl apply -f k8s/hami-vgpu-config.yaml
kubectl get deploy -n workloads-inference hami-fractional-llm-worker
```

---

## 5. Kueue `v1beta2` Gang Scheduling & Topology-Aware Scheduling (TAS)

Without gang scheduling, an 8-pod distributed training job can get 6 pods scheduled and 2 stuck `Pending`, holding 6 GPUs idle indefinitely (`deadlock`).

Inspect [kueue-gang-scheduling.yaml](../k8s/kueue-gang-scheduling.yaml) and [nccl-allreduce-test.yaml](../k8s/workloads/nccl-allreduce-test.yaml):

1. **`kueue-dra-controller-config`**: Enables `KueueDRAIntegration: true` and `TopologyAwareScheduling: true`, mapping `DeviceClass` `gpu.nvidia.com` to quota resource `nvidia.com/dra-gpu`.
2. **`Topology` (`datacenter-nvlink-topology`)**: Defines hierarchy `topology.kubernetes.io/zone` -> `nvidia.com/gpu.clique` -> `kubernetes.io/hostname`.
3. **`ClusterQueue` (`ai-cluster-queue`) & `LocalQueue` (`training-team-queue`)**: Admits multi-pod jobs atomically with priority preemption across Spot (`nvidia-gpu-spot`) and On-Demand (`nvidia-a100-on-demand`) flavors.
4. **Workload Annotation**: [nccl-allreduce-test.yaml](../k8s/workloads/nccl-allreduce-test.yaml) sets `kueue.x-k8s.io/queue-name: training-team-queue` and `kueue.x-k8s.io/podset-preferred-topology: "nvidia.com/gpu.clique"`, alongside `NCCL_NVLS_ENABLE=1` and `FI_PROVIDER=efa`.

```bash
kubectl apply -f k8s/kueue-gang-scheduling.yaml
kubectl apply -f k8s/workloads/nccl-allreduce-test.yaml
```

Verify all Kubernetes scheduling invariants via pytest:

```bash
uv run --no-project --with pyyaml --with pytest pytest -v tests/test_k8s_specs.py
```

---

**Next**: Proceed to [Tutorial 03 — High-Throughput AI Storage, Slinky, Tetragon eBPF & Chaos Drills](03-storage-slinky-ebpf-failure-labs.md).
