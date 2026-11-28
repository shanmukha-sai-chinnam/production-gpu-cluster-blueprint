output "cluster_name" {
  description = "EKS cluster name"
  value       = aws_eks_cluster.primary.name
}

output "cluster_endpoint" {
  description = "EKS API server endpoint URL"
  value       = aws_eks_cluster.primary.endpoint
}

output "cluster_oidc_issuer_url" {
  description = "OIDC issuer URL for IRSA role binding"
  value       = aws_eks_cluster.primary.identity[0].oidc[0].issuer
}

output "oidc_provider_arn" {
  description = "IAM OIDC provider ARN"
  value       = aws_iam_openid_connect_provider.eks.arn
}

output "vpc_id" {
  description = "VPC identifier"
  value       = module.vpc.vpc_id
}

output "private_subnet_ids" {
  description = "Private subnet IDs hosting worker node groups"
  value       = module.vpc.private_subnet_ids
}

output "gpu_on_demand_node_group_arn" {
  description = "ARN of the on-demand GPU node pool"
  value       = module.gpu_on_demand_pool.node_group_arn
}

output "gpu_spot_node_group_arn" {
  description = "ARN of the Spot GPU node pool if enabled"
  value       = var.enable_spot_gpu_pool ? module.gpu_spot_pool[0].node_group_arn : null
}

output "ray_s3_irsa_role_arn" {
  description = "IRSA role ARN bound to ray-system/ray-gpu-worker for S3 datasets and checkpoints"
  value       = module.ray_s3_irsa.role_arn
}

output "cluster_autoscaler_irsa_role_arn" {
  description = "IRSA role ARN bound to kube-system/cluster-autoscaler"
  value       = module.cluster_autoscaler_irsa.role_arn
}
