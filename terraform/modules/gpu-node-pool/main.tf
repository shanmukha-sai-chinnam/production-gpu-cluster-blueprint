locals {
  node_userdata = base64encode(<<-EOF
MIME-Version: 1.0
Content-Type: multipart/mixed; boundary="==BOUNDARY=="

--==BOUNDARY==
Content-Type: text/x-shellscript; charset="us-ascii"

#!/usr/bin/env bash
set -euo pipefail

# Apply AI/GPU sysctl kernel & network buffer tuning at node boot (mirrors system/sysctl/99-ai-gpu-node.conf)
cat <<'SYSCTL' >/etc/sysctl.d/99-ai-gpu-node.conf
net.core.rmem_max = 134217728
net.core.wmem_max = 134217728
net.core.rmem_default = 16777216
net.core.wmem_default = 16777216
net.ipv4.tcp_rmem = 4096 87380 134217728
net.ipv4.tcp_wmem = 4096 65536 134217728
net.core.netdev_max_backlog = 250000
net.core.somaxconn = 65535
net.ipv4.tcp_max_syn_backlog = 8192
net.core.default_qdisc = fq
net.ipv4.tcp_congestion_control = bbr
net.ipv4.tcp_slow_start_after_idle = 0
vm.swappiness = 1
vm.vfs_cache_pressure = 50
vm.max_map_count = 2097152
fs.file-max = 2097152
fs.inotify.max_user_watches = 1048576
fs.aio-max-nr = 1048576
kernel.numa_balancing = 0
SYSCTL
sysctl --system

# Disable swap and lock CPU scaling governor when exposed
swapoff -a || true
if ls /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1; then
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo "performance" >"$g"
  done
fi

--==BOUNDARY==--
EOF
  )
}

resource "aws_launch_template" "gpu" {
  name_prefix = "${var.cluster_name}-${var.name}-"

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size           = var.volume_size_gb
      volume_type           = "gp3"
      iops                  = 6000
      throughput            = 400
      encrypted             = true
      delete_on_termination = true
    }
  }

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required" # Enforce IMDSv2
    http_put_response_hop_limit = 2          # Required for pod-level metadata / spot handler
  }

  # Primary interface: single-NIC instances use "efa"; multi-card EFAv3/v4 (p5en/p6-b200)
  # keep card 0 device 0 as standard ENA "interface" and attach N "efa-only" cards.
  dynamic "network_interfaces" {
    for_each = var.enable_efa ? [1] : []
    content {
      device_index                = 0
      network_card_index          = 0
      interface_type              = var.efa_network_cards > 1 ? "interface" : "efa"
      associate_public_ip_address = false
      delete_on_termination       = true
      security_groups             = length(var.security_group_ids) > 0 ? var.security_group_ids : null
    }
  }

  # Secondary EFA-only interfaces for multi-card RDMA instances (card 0 dev 1 + cards 1..N-1 dev 0)
  dynamic "network_interfaces" {
    for_each = var.enable_efa && var.efa_network_cards > 1 ? range(var.efa_network_cards) : []
    content {
      device_index                = network_interfaces.value == 0 ? 1 : 0
      network_card_index          = network_interfaces.value
      interface_type              = "efa-only"
      associate_public_ip_address = false
      delete_on_termination       = true
      security_groups             = length(var.security_group_ids) > 0 ? var.security_group_ids : null
    }
  }

  user_data = local.node_userdata

  tag_specifications {
    resource_type = "instance"
    tags = {
      Name        = "${var.cluster_name}-${var.name}"
      Pool        = var.name
      Capacity    = var.capacity_type
      Accelerator = "nvidia-gpu"
    }
  }
}

resource "aws_eks_node_group" "this" {
  cluster_name    = var.cluster_name
  node_group_name = var.name
  node_role_arn   = var.node_role_arn
  subnet_ids      = var.subnet_ids
  ami_type        = var.ami_type
  instance_types  = var.instance_types
  capacity_type   = var.capacity_type

  launch_template {
    id      = aws_launch_template.gpu.id
    version = aws_launch_template.gpu.latest_version
  }

  scaling_config {
    desired_size = var.desired_size
    min_size     = var.min_size
    max_size     = var.max_size
  }

  update_config {
    max_unavailable = 1
  }

  labels = merge(
    {
      "role"                   = var.name
      "accelerator"            = "nvidia-gpu"
      "nvidia.com/gpu.present" = "true"
      "lifecycle"              = lower(var.capacity_type)
    },
    var.extra_labels
  )

  dynamic "taint" {
    for_each = var.taints
    content {
      key    = taint.value.key
      value  = taint.value.value
      effect = taint.value.effect
    }
  }

  lifecycle {
    ignore_changes = [scaling_config[0].desired_size]
  }
}
