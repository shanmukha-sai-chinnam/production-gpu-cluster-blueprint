variable "role_name" {
  description = "IAM role name for the service account"
  type        = string
}

variable "policy_name" {
  description = "Inline IAM policy name"
  type        = string
}

variable "oidc_provider_arn" {
  description = "ARN of the EKS OIDC provider"
  type        = string
}

variable "oidc_issuer_url" {
  description = "OIDC issuer URL of the EKS cluster"
  type        = string
}

variable "namespace" {
  description = "Kubernetes namespace bound to the IRSA role"
  type        = string
}

variable "service_account_name" {
  description = "Kubernetes ServiceAccount name bound to the IRSA role"
  type        = string
}

variable "policy_json" {
  description = "JSON IAM policy document attached to the role"
  type        = string
}
