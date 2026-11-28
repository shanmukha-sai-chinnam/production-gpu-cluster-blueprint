provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Environment = var.environment
      ManagedBy   = "OpenTofu"
      Project     = "production-gpu-cluster-blueprint"
    }
  }
}

module "vpc" {
  source = "./modules/vpc"

  cluster_name               = var.cluster_name
  region                     = var.region
  vpc_cidr                   = var.vpc_cidr
  az_count                   = var.availability_zone_count
  single_nat_gateway         = var.single_nat_gateway
  enable_interface_endpoints = var.enable_vpc_interface_endpoints
}

# EKS Control Plane Security Group
resource "aws_security_group" "cluster" {
  name_prefix = "${var.cluster_name}-cp-"
  vpc_id      = module.vpc.vpc_id
  description = "Control plane and inter-node GPU cluster security group"

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = [var.vpc_cidr]
    description = "Intra-VPC cluster, NCCL, and PrivateLink endpoint egress"
  }

  tags = {
    Name = "${var.cluster_name}-cluster-sg"
  }
}

# Allow unrestricted intra-VPC communication for NCCL AllReduce and Ray GCS/Object Store
resource "aws_security_group_rule" "intra_vpc_nccl" {
  type              = "ingress"
  from_port         = 0
  to_port           = 0
  protocol          = "-1"
  cidr_blocks       = [var.vpc_cidr]
  security_group_id = aws_security_group.cluster.id
  description       = "Intra-VPC NCCL, Ray, and Kubelet mesh traffic"
}

# IAM Role for EKS Control Plane
resource "aws_iam_role" "cluster" {
  name = "${var.cluster_name}-cluster-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "eks.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "cluster_policy" {
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy"
  role       = aws_iam_role.cluster.name
}

resource "aws_kms_key" "eks_secrets" {
  description             = "KMS CMK for EKS Kubernetes Secrets envelope encryption"
  deletion_window_in_days = 7
  enable_key_rotation     = true

  tags = {
    Name = "${var.cluster_name}-eks-secrets-kms"
  }
}

resource "aws_eks_cluster" "primary" {
  name     = var.cluster_name
  role_arn = aws_iam_role.cluster.arn
  version  = var.kubernetes_version

  encryption_config {
    provider {
      key_arn = aws_kms_key.eks_secrets.arn
    }
    resources = ["secrets"]
  }

  vpc_config {
    subnet_ids              = concat(module.vpc.public_subnet_ids, module.vpc.private_subnet_ids)
    endpoint_private_access = true
    endpoint_public_access  = var.cluster_endpoint_public_access
    public_access_cidrs     = var.cluster_endpoint_public_access ? var.cluster_endpoint_public_access_cidrs : null
    security_group_ids      = [aws_security_group.cluster.id]
  }

  access_config {
    authentication_mode                         = "API_AND_CONFIG_MAP"
    bootstrap_cluster_creator_admin_permissions = true
  }

  enabled_cluster_log_types = ["api", "audit", "authenticator", "controllerManager", "scheduler"]

  depends_on = [aws_iam_role_policy_attachment.cluster_policy]
}

resource "aws_eks_addon" "pod_identity_agent" {
  count        = var.enable_pod_identity ? 1 : 0
  cluster_name = aws_eks_cluster.primary.name
  addon_name   = "eks-pod-identity-agent"
}

# OIDC Provider for IAM Roles for Service Accounts (IRSA)
data "tls_certificate" "eks_oidc" {
  url = aws_eks_cluster.primary.identity[0].oidc[0].issuer
}

resource "aws_iam_openid_connect_provider" "eks" {
  client_id_list  = ["sts.amazonaws.com"]
  thumbprint_list = [data.tls_certificate.eks_oidc.certificates[0].sha1_fingerprint]
  url             = aws_eks_cluster.primary.identity[0].oidc[0].issuer
}

# Worker Node IAM Role
resource "aws_iam_role" "node" {
  name = "${var.cluster_name}-node-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "ec2.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "worker_node" {
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSWorkerNodePolicy"
  role       = aws_iam_role.node.name
}

resource "aws_iam_role_policy_attachment" "cni" {
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKS_CNI_Policy"
  role       = aws_iam_role.node.name
}

resource "aws_iam_role_policy_attachment" "ecr_ro" {
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
  role       = aws_iam_role.node.name
}

# CPU System Pool (Operators, Ingress, Prometheus, Grafana, KEDA)
resource "aws_eks_node_group" "system_pool" {
  cluster_name    = aws_eks_cluster.primary.name
  node_group_name = "system-pool"
  node_role_arn   = aws_iam_role.node.arn
  subnet_ids      = module.vpc.private_subnet_ids
  instance_types  = var.system_instance_types

  scaling_config {
    desired_size = 2
    min_size     = 2
    max_size     = 4
  }

  labels = {
    role = "system"
  }
}

# On-Demand GPU Pool for SLA-Bound Inference Workloads
module "gpu_on_demand_pool" {
  source = "./modules/gpu-node-pool"

  cluster_name       = aws_eks_cluster.primary.name
  name               = "gpu-pool-on-demand"
  node_role_arn      = aws_iam_role.node.arn
  subnet_ids         = module.vpc.private_subnet_ids
  instance_types     = var.gpu_instance_types
  capacity_type      = "ON_DEMAND"
  desired_size       = var.desired_gpu_nodes
  min_size           = var.min_gpu_nodes
  max_size           = var.max_gpu_nodes
  volume_size_gb     = var.gpu_volume_size_gb
  enable_efa         = var.enable_efa
  efa_network_cards  = var.efa_network_cards
  security_group_ids = [aws_security_group.cluster.id]

  extra_labels = {
    "workload-tier" = "inference-sla"
  }

  taints = [{
    key    = "nvidia.com/gpu"
    value  = "present"
    effect = "NO_SCHEDULE"
  }]
}

# Spot GPU Pool for Fault-Tolerant Distributed Fine-Tuning & Batch Inference
module "gpu_spot_pool" {
  count  = var.enable_spot_gpu_pool ? 1 : 0
  source = "./modules/gpu-node-pool"

  cluster_name       = aws_eks_cluster.primary.name
  name               = "gpu-pool-spot"
  node_role_arn      = aws_iam_role.node.arn
  subnet_ids         = module.vpc.private_subnet_ids
  instance_types     = var.spot_gpu_instance_types
  capacity_type      = "SPOT"
  desired_size       = 0
  min_size           = 0
  max_size           = var.max_spot_gpu_nodes
  volume_size_gb     = var.gpu_volume_size_gb
  enable_efa         = var.enable_efa
  efa_network_cards  = var.efa_network_cards
  security_group_ids = [aws_security_group.cluster.id]

  extra_labels = {
    "workload-tier" = "training-preemptible"
  }

  taints = [{
    key    = "nvidia.com/gpu"
    value  = "spot"
    effect = "NO_SCHEDULE"
  }]
}
