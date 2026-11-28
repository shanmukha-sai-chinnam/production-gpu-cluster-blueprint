variable "environment" {
  description = "Deployment environment identifier (dev, staging, production)"
  type        = string
  default     = "production"

  validation {
    condition     = contains(["dev", "staging", "production"], var.environment)
    error_message = "environment must be one of: dev, staging, production."
  }
}

variable "region" {
  description = "Target AWS region for the GPU cluster"
  type        = string
  default     = "us-east-1"
}

variable "cluster_name" {
  description = "Name of the Kubernetes cluster"
  type        = string
  default     = "ai-infra-gpu-cluster"
}

variable "kubernetes_version" {
  description = "Target Kubernetes control plane version (1.34+ required for DRA GA)"
  type        = string
  default     = "1.35"
}

variable "vpc_cidr" {
  description = "CIDR block for the cluster VPC"
  type        = string
  default     = "10.100.0.0/16"

  validation {
    condition     = can(cidrhost(var.vpc_cidr, 0))
    error_message = "vpc_cidr must be a valid IPv4 CIDR block."
  }
}

variable "availability_zone_count" {
  description = "Number of availability zones to span for public/private subnets"
  type        = number
  default     = 2

  validation {
    condition     = var.availability_zone_count >= 2 && var.availability_zone_count <= 4
    error_message = "availability_zone_count must be between 2 and 4."
  }
}

variable "system_instance_types" {
  description = "CPU instance types for control-plane add-ons, Prometheus, and operators"
  type        = list(string)
  default     = ["m6i.xlarge"]
}

variable "gpu_instance_types" {
  description = "On-demand GPU instance types for latency-sensitive inference workloads"
  type        = list(string)
  default     = ["g5.2xlarge", "g5.12xlarge"]
}

variable "spot_gpu_instance_types" {
  description = "Spot GPU instance types for fault-tolerant distributed training and batch jobs"
  type        = list(string)
  default     = ["g5.4xlarge", "g5.12xlarge", "p4d.24xlarge", "p5en.48xlarge"]
}

variable "min_gpu_nodes" {
  description = "Minimum number of on-demand GPU worker nodes"
  type        = number
  default     = 1
}

variable "max_gpu_nodes" {
  description = "Maximum number of on-demand GPU worker nodes"
  type        = number
  default     = 8
}

variable "desired_gpu_nodes" {
  description = "Desired number of on-demand GPU worker nodes at provisioning"
  type        = number
  default     = 1
}

variable "enable_spot_gpu_pool" {
  description = "Provision a separate tainted Spot GPU node pool for training/batch workloads"
  type        = bool
  default     = true
}

variable "max_spot_gpu_nodes" {
  description = "Maximum Spot GPU nodes for burst training"
  type        = number
  default     = 16
}

variable "gpu_volume_size_gb" {
  description = "Root NVMe EBS volume size (GiB) per GPU worker for container images and cached model weights"
  type        = number
  default     = 300
}

variable "enable_efa" {
  description = "Attach Elastic Fabric Adapter (EFA/EFAv3) network interfaces on supported GPU nodes for NCCL/GPUDirect"
  type        = bool
  default     = false
}

variable "efa_network_cards" {
  description = "Number of EFA network cards to attach when enable_efa is true (1 for g5/p4d, up to 16 efa-only cards for p5en/p6-b200)"
  type        = number
  default     = 1

  validation {
    condition     = var.efa_network_cards >= 1 && var.efa_network_cards <= 16
    error_message = "efa_network_cards must be between 1 and 16."
  }
}

variable "enable_pod_identity" {
  description = "Install the Amazon EKS Pod Identity Agent add-on alongside OIDC/IRSA"
  type        = bool
  default     = true
}

variable "single_nat_gateway" {
  description = "Use a single NAT Gateway for cost-capped dev environments (set false in production for per-AZ HA)"
  type        = bool
  default     = true
}

variable "enable_vpc_interface_endpoints" {
  description = "Provision ECR API/DKR, STS, and CloudWatch Logs Interface VPC Endpoints to avoid NAT charges on image pulls"
  type        = bool
  default     = false
}

variable "cluster_endpoint_public_access" {
  description = "Expose EKS Kubernetes API server publicly (disabled by default for zero-trust VPC-only access)"
  type        = bool
  default     = false
}

variable "cluster_endpoint_public_access_cidrs" {
  description = "Allowlisted CIDR blocks permitted to reach the public EKS API endpoint when public access is enabled"
  type        = list(string)
  default     = []
}
