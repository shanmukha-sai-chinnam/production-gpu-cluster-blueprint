# IAM Roles for Service Accounts (IRSA) instantiated via reusable irsa-role module

module "ray_s3_irsa" {
  source = "./modules/irsa-role"

  role_name            = "${var.cluster_name}-ray-s3-checkpoint"
  policy_name          = "s3-datasets-checkpoints-rw"
  oidc_provider_arn    = aws_iam_openid_connect_provider.eks.arn
  oidc_issuer_url      = aws_eks_cluster.primary.identity[0].oidc[0].issuer
  namespace            = "ray-system"
  service_account_name = "ray-gpu-worker"

  policy_json = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:AbortMultipartUpload",
          "s3:ListMultipartUploadParts"
        ]
        Resource = [
          "arn:aws:s3:::${var.cluster_name}-datasets/*",
          "arn:aws:s3:::${var.cluster_name}-checkpoints/*",
          "arn:aws:s3:::${var.cluster_name}-model-registry/*"
        ]
      },
      {
        Effect = "Allow"
        Action = ["s3:ListBucket"]
        Resource = [
          "arn:aws:s3:::${var.cluster_name}-datasets",
          "arn:aws:s3:::${var.cluster_name}-checkpoints",
          "arn:aws:s3:::${var.cluster_name}-model-registry"
        ]
      }
    ]
  })
}

module "cluster_autoscaler_irsa" {
  source = "./modules/irsa-role"

  role_name            = "${var.cluster_name}-cluster-autoscaler"
  policy_name          = "eks-gpu-asg-scaling"
  oidc_provider_arn    = aws_iam_openid_connect_provider.eks.arn
  oidc_issuer_url      = aws_eks_cluster.primary.identity[0].oidc[0].issuer
  namespace            = "kube-system"
  service_account_name = "cluster-autoscaler"

  policy_json = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "autoscaling:DescribeAutoScalingGroups",
          "autoscaling:DescribeAutoScalingInstances",
          "autoscaling:DescribeLaunchConfigurations",
          "autoscaling:DescribeScalingActivities",
          "autoscaling:DescribeTags",
          "ec2:DescribeImages",
          "ec2:DescribeInstanceTypes",
          "ec2:DescribeLaunchTemplateVersions",
          "ec2:GetInstanceTypesFromInstanceRequirements",
          "eks:DescribeNodegroup"
        ]
        Resource = ["*"]
      },
      {
        Effect = "Allow"
        Action = [
          "autoscaling:SetDesiredCapacity",
          "autoscaling:TerminateInstanceInAutoScalingGroup"
        ]
        Resource = ["*"]
        Condition = {
          StringEquals = {
            "aws:ResourceTag/k8s.io/cluster-autoscaler/${var.cluster_name}" = "owned"
          }
        }
      }
    ]
  })
}
