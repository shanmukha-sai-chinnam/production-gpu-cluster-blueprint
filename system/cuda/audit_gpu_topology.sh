#!/usr/bin/env bash
set -euo pipefail

# Audit GPU interconnect topology (NVLink vs PCIe), NUMA node affinity,
# MIG status, and XID hardware error counters on GPU worker nodes.

echo "=== 1. NVIDIA Driver & GPU Inventory ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[WARN] nvidia-smi not available on this host. Skipping hardware inspection."
  exit 0
fi

nvidia-smi -L

echo ""
echo "=== 2. NVLink / PCIe / NUMA Topology Matrix ==="
nvidia-smi topo -m

echo ""
echo "=== 3. PCIe Link Width & Generation ==="
nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,mig.mode.current --format=csv

echo ""
echo "=== 4. ECC & Thermal Status ==="
nvidia-smi --query-gpu=index,temperature.gpu,power.draw,power.limit,ecc.errors.uncorrected.aggregate.total --format=csv

echo ""
echo "=== 5. MNNVL Clique, IMEX & RDMA/EFA Fabric Check ==="
nvidia-smi -q 2>/dev/null | grep -E "ClusterUUID|CliqueId" || echo "No MNNVL ClusterUUID/CliqueId reported."
if [ -d /dev/nvidia-caps-imex-channels ]; then
  ls -la /dev/nvidia-caps-imex-channels
else
  echo "IMEX channel devices not present (expected outside GB200/MNNVL ComputeDomain)."
fi
if command -v fi_info >/dev/null 2>&1; then
  fi_info -p efa 2>/dev/null | head -n 10 || echo "No EFA libfabric devices detected."
elif command -v ibv_devices >/dev/null 2>&1; then
  ibv_devices || true
fi

echo ""
echo "=== 6. Kernel XID Hardware & GSP Error Scan (dmesg) ==="
if command -v dmesg >/dev/null 2>&1; then
  dmesg -T 2>/dev/null | grep -E "NVRM: Xid .*: (31|43|48|63|64|69|74|79|92|94|95|119|120|140)," | tail -n 20 || echo "No critical NVRM XID errors detected."
fi
