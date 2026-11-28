# Tutorial 03: High-Throughput AI Storage, Slinky Slurm-on-K8s, Tetragon eBPF & Chaos Drills

This Level 3 tutorial covers three production-scale infrastructure layers—high-throughput AI storage (**GPUDirect Storage `cuFile`** vs **DeepSeek 3FS** vs **JuiceFS**), **Slurm-on-Kubernetes convergence** (**Slinky `slurm-operator`** / CoreWeave SUNK patterns), and **Cilium Hubble / Tetragon eBPF** GPU security tracing—followed by end-to-end failure drills.

---

## 1. High-Throughput AI Storage: 3FS CRAQ/USRBIO vs JuiceFS vs GPUDirect Storage (`cuFile`)

At 1,000+ GPU scale, checkpoint saves (`140 GB`–`2 TB` optimizer states) and disaggregated KVCache prefix loading bottleneck on POSIX VFS locks and CPU memory bandwidth unless data bypasses the host kernel.

```mermaid
flowchart LR
    NVME["NVMe / RDMA NIC"] -->|"cudaMalloc + O_DIRECT + 4KiB Aligned\ncuFile P2P DMA (Zero CPU Bounce)"| HBM["GPU HBM3 / HBM3e"]
    NVME -->|"cudaMallocManaged or Unaligned\nSilent Bounce Fallback"| DRAM["CPU DRAM + Page Cache"]
    DRAM -->|"Double Copy + Page Faults"| HBM
    USRBIO["3FS USRBIO io_uring Ring\n+ CRAQ Apportioned Read"] -->|"Zero VFS Lock"| HBM
```

### Architecture Comparison

| Storage Stack | Data Path | Consistency / Replication | Best Workload | Key Bottleneck / Pitfall |
| :--- | :--- | :--- | :--- | :--- |
| **GPUDirect Storage (`cuFile`)** | NVMe/RDMA <-> GPU BAR1/DMA-BUF P2P DMA | Local NVMe or parallel FS | Fast single-node / parallel-FS tensor & checkpoint I/O | Silently falls back to CPU bounce buffers on `cudaMallocManaged`, missing `O_DIRECT`, or unaligned offsets |
| **DeepSeek 3FS (`CRAQ` + `USRBIO`)** | Userspace `io_uring` shared-memory ring (`USRBIO`) + RDMA | Chain Replication with Apportioned Queries (`CRAQ`) | Disaggregated KVCache chunk API, random training sample reads, rapid checkpoint dumps | Write throughput scales by `1 / replication_factor`; requires RDMA fabric and custom `USRBIO`/KVCache client |
| **JuiceFS / Lustre POSIX** | FUSE / kernel VFS client + object store (S3) + metadata (Redis/TiKV) | Metadata server + chunk cache | Portable datasets, shared team workspaces, hybrid cloud | FUSE context switches & kernel page cache copying cap per-node checkpoint save speed |

### Lab: Diagnose Silent GDS Bounce-Buffer Fallbacks & Model 3FS Throughput

Run [gds_io_bench.py](../system/storage/gds_io_bench.py) to compare direct P2P DMA against silent fallbacks and DeepSeek 3FS CRAQ/USRBIO:

```bash
# 1. Healthy GPUDirect Storage path: cudaMalloc + O_DIRECT + 4 KiB aligned
./system/storage/gds_io_bench.py --memory-type cudaMalloc --o-direct --aligned --size-gb 140

# 2. Silent UVM fallback: cudaMallocManaged cannot pin BAR1 pages -> CPU bounce!
./system/storage/gds_io_bench.py --memory-type cudaMallocManaged --size-gb 140

# 3. Unaligned O_DIRECT silent fallback -> cuFile compat POSIX bounce mode
./system/storage/gds_io_bench.py --memory-type cudaMalloc --o-direct --no-aligned --size-gb 140 --json
```

Compare the output fields:
- **Healthy (`cudaMalloc` + `O_DIRECT` + `aligned`)**: `direct_dma: true`, `cpu_dram_traffic_gb: 0.0`, `effective_bw_gb_s: 52.0 GB/s`, `140 GB` saved in `2.692 s` (or `1.519 s` over 8-stripe 3FS CRAQ+USRBIO).
- **UVM (`cudaMallocManaged`)**: `bounce_buffer_fallback: true`, `cpu_dram_traffic_gb: 280.0 GB` (double host DRAM traversal), effective bandwidth drops by **72%** (`14.56 GB/s`), and checkpoint save balloons to `9.615 s`.

---

## 2. Slurm-on-Kubernetes Convergence: Slinky `slurm-operator` & SUNK Patterns

Research teams rely on Slurm primitives (`sbatch`, job arrays, fair-share accounting, prolog/epilog health checks), while platform teams standardize on Kubernetes lifecycle, autoscaling, and observability. Solutions like SchedMD **Slinky (`slurm-operator`)** and CoreWeave **SUNK** converge both by running Slurm daemons directly as Kubernetes-managed pods.

Inspect [slinky-slurm-cluster.yaml](../k8s/slinky-slurm-cluster.yaml):

1. **`Controller` (`slurm`, `slinky.slurm.net/v1alpha1`)**: Runs HA `slurmctld` (`replicas: 2`) and `slurmrestd` on `workload-tier: system-pool` CPU nodes.
2. **`NodeSet` (`gpu-h100-nodeset`)**: Manages containerized `slurmd` workers requesting `nvidia.com/gpu: "8"` with read-only `/mnt/3fs` model mounts and NVMe scratch `/var/spool/slurmd`.
3. **`LoginSet` (`slurm-login`)**: Exposes SSH/login entrypoints on system nodes while keeping `slurmd` GPU nodes tainted (`nvidia.com/gpu:NoSchedule`).
4. **Restricted Pod Security**: Every `Controller`, `NodeSet`, and `LoginSet` template enforces `runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `readOnlyRootFilesystem: true`, `capabilities.drop: ["ALL"]`, and `seccompProfile: RuntimeDefault`.

```bash
kubectl apply -f k8s/slinky-slurm-cluster.yaml
kubectl get controller,nodeset,loginset -n slurm
```

---

## 3. Cilium Hubble & Tetragon eBPF GPU / `.safetensors` Security Tracing

Multi-tenant AI clusters face kernel-level threats beyond RBAC: model weight tampering (`.safetensors` overwrite), rogue container escape probing `/dev/nvidia*`, and weight exfiltration over unexpected outbound sockets.

**Cilium Hubble** observes L3/L4/L7 flow telemetry (`hubble observe --namespace workloads-training`), while **Cilium Tetragon** attaches eBPF `kprobes` directly inside the Linux kernel via `cilium.io/v1alpha1` `TracingPolicy`.

Inspect [tetragon-gpu-tracing-policy.yaml](../k8s/telemetry/tetragon-gpu-tracing-policy.yaml):

1. **`security_file_open` on `/dev/nvidia*`**: Audits every GPU character device open inside `workloads-training`, `workloads-inference`, and `serving`.
2. **`security_file_permission` on `*.safetensors` (`MAY_WRITE` bitmask `2`)**: Detects unauthorized write attempts to `.safetensors` model checkpoints from binaries outside `/usr/bin/python3` and `/opt/conda/bin/python3`.
3. **`tcp_connect` (`NotDAddr: 10.100.0.0/16, 127.0.0.1/32`)**: Flags unexpected outbound TCP sockets leaving the cluster VPC CIDR (potential model weight exfiltration).

```bash
kubectl apply -f k8s/telemetry/tetragon-gpu-tracing-policy.yaml
# Stream live kernel events from Tetragon:
kubectl logs -n kube-system -l app.kubernetes.io/name=tetragon -c export-stdout -f
```

---

## 4. Production Chaos Drills

Practice these four high-severity production incidents against the blueprint manifests and diagnostic CLIs:

### Drill 1: Silent Checkpoint Slowdown (GDS Fallback)
- **Symptom**: 140 GB FSDP checkpoint saves jump from ~2s to ~10s and host CPU/DRAM saturation spikes.
- **Triage**: Run `./system/storage/gds_io_bench.py --memory-type cudaMallocManaged --size-gb 140 --json` and check `cuFile` logs for UVM/unaligned fallback.
- **Fix**: Switch checkpoint staging tensor allocation to `cudaMalloc` (or pinned device buffer), enable `O_DIRECT`, and align chunk offsets to 4 KiB.

### Drill 2: XID 79 / XID 119 / XID 140 Hardware Quarantine
- **Symptom**: `GPUXIDHardwareFault` fires in [dcgm-servicemonitor.yaml](../k8s/telemetry/dcgm-servicemonitor.yaml) and [node-problem-detector-gpu.yaml](../k8s/node-problem-detector-gpu.yaml) sets node condition `KernelGPUHardwareError=True`.
- **Triage**: Run `bash system/cuda/audit_gpu_topology.sh` to inspect `dmesg` `NVRM: Xid` codes and `nvidia-smi -q` ECC/MNNVL status.
- **Fix**: Cordon and drain the node, replace the instance via the ASG/EKS managed node group, and restart the Kueue gang job from the latest 3FS/S3 checkpoint.

### Drill 3: Unauthorized `.safetensors` Modification & Egress Spike
- **Symptom**: Tetragon logs `security_file_permission` write events on `/mnt/3fs/model.safetensors` from `/bin/sh` or `curl`, followed by `tcp_connect` outside `10.100.0.0/16`.
- **Triage**: Correlate Tetragon `process_kprobe` JSON with Hubble DNS/TCP flow logs in `workloads-training` / `serving`.
- **Fix**: Enforce `readOnly: true` on shared weight volume mounts (as configured in [slinky-slurm-cluster.yaml](../k8s/slinky-slurm-cluster.yaml)), switch `matchActions` to `Sigkill` in [tetragon-gpu-tracing-policy.yaml](../k8s/telemetry/tetragon-gpu-tracing-policy.yaml), and verify S3/ECR traffic stays on VPC endpoints ([vpc/main.tf](../terraform/modules/vpc/main.tf)).

### Drill 4: Multi-Node NCCL Hangs (EFA / NVLS / Clique Split)
- **Symptom**: Training hangs at `ncclAllReduce` initialization or drops to TCP socket fallback.
- **Triage**: Confirm `FI_PROVIDER=efa`, `NCCL_NVLS_ENABLE=1`, `NCCL_NET_GDR_LEVEL=5`, and `IPC_LOCK` capability in [nccl-allreduce-test.yaml](../k8s/workloads/nccl-allreduce-test.yaml), and verify pods landed inside a single `nvidia.com/gpu.clique` via Kueue TAS ([kueue-gang-scheduling.yaml](../k8s/kueue-gang-scheduling.yaml)).

---

Run the full storage, Slinky, HAMi, Tetragon, and tutorial link validation suite:

```bash
uv run --no-project --with pyyaml --with pytest pytest -v tests/test_storage_slinky_ebpf.py
```
