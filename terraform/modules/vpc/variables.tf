variable "cluster_name" {
  type = string
}

variable "region" {
  type = string
}

variable "vpc_cidr" {
  type = string
}

variable "az_count" {
  type = number
}

variable "single_nat_gateway" {
  description = "Provision one shared NAT Gateway instead of one per AZ"
  type        = bool
  default     = true
}

variable "enable_interface_endpoints" {
  description = "Provision PrivateLink Interface VPC Endpoints for ECR, STS, and CloudWatch Logs"
  type        = bool
  default     = false
}
