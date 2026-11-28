#!/usr/bin/env bash
set -euo pipefail

# Configure NVIDIA Container Toolkit (nvidia-ctk) with Container Device Interface (CDI)
# and containerd runtime integration for Kubernetes GPU nodes.

CONTAINERD_CONFIG="${CONTAINERD_CONFIG:-/etc/containerd/config.toml}"
CDI_OUTPUT_PATH="${CDI_OUTPUT_PATH:-/etc/cdi/nvidia.yaml}"
DRY_RUN="${DRY_RUN:-false}"

log() {
  echo "[nvidia-ctk] $*"
}

if [ "$DRY_RUN" = "true" ]; then
  log "DRY_RUN=true: Commands to configure containerd + CDI:"
  echo "  nvidia-ctk runtime configure --runtime=containerd --config=${CONTAINERD_CONFIG} --set-as-default"
  echo "  nvidia-ctk cdi generate --output=${CDI_OUTPUT_PATH}"
  echo "  systemctl restart containerd"
  exit 0
fi

if ! command -v nvidia-ctk >/dev/null 2>&1; then
  echo "[nvidia-ctk] ERROR: nvidia-ctk binary not found in PATH." >&2
  exit 1
fi

if [ "$(id -u)" -ne 0 ]; then
  echo "[nvidia-ctk] ERROR: Must run as root to modify ${CONTAINERD_CONFIG}." >&2
  exit 1
fi

log "Configuring containerd runtime (CDI-enabled, containerd 1.7/2.0 compatible) at ${CONTAINERD_CONFIG}..."
nvidia-ctk runtime configure --runtime=containerd --config="${CONTAINERD_CONFIG}" --set-as-default
nvidia-ctk config --in-place --set nvidia-container-runtime.mode=cdi 2>/dev/null || true

log "Generating CDI specification at ${CDI_OUTPUT_PATH}..."
mkdir -p "$(dirname "${CDI_OUTPUT_PATH}")"
nvidia-ctk cdi generate --output="${CDI_OUTPUT_PATH}"

log "Validating generated CDI devices..."
nvidia-ctk cdi list

if command -v systemctl >/dev/null 2>&1; then
  systemctl restart containerd
  log "Restarted containerd daemon."
fi
