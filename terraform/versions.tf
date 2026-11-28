terraform {
  required_version = ">= 1.8.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.33"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.16"
    }
    tls = {
      source  = "hashicorp/tls"
      version = "~> 4.0"
    }
  }

  # Remote S3 state backend template for production environments.
  # OpenTofu >= 1.10 supports native S3 conditional-write locking (use_lockfile = true),
  # eliminating the need for a separate DynamoDB lock table.
  # Initialize locally with: tofu init -backend=false
  # Initialize in prod with:  tofu init -backend-config="bucket=<your-state-bucket>"
  # backend "s3" {
  #   key          = "ai-infra/gpu-cluster/terraform.tfstate"
  #   region       = "us-east-1"
  #   encrypt      = true
  #   use_lockfile = true
  # }
}
