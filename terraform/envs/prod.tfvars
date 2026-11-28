# Production multi-AZ GPU cluster overlay with EFA and Spot training burst
environment             = "production"
region                  = "us-east-1"
cluster_name            = "ai-infra-gpu-prod"
kubernetes_version      = "1.35"
vpc_cidr                = "10.100.0.0/16"
availability_zone_count = 3

system_instance_types   = ["m6i.xlarge"]
gpu_instance_types      = ["g5.12xlarge"]
spot_gpu_instance_types = ["g5.12xlarge", "p4d.24xlarge", "p5en.48xlarge"]

min_gpu_nodes                  = 2
desired_gpu_nodes              = 2
max_gpu_nodes                  = 8
enable_spot_gpu_pool           = true
max_spot_gpu_nodes             = 16
gpu_volume_size_gb             = 500
enable_efa                     = true
efa_network_cards              = 1 # Set to 16 for p5en.48xlarge EFAv3 multi-card instances
single_nat_gateway             = false
enable_vpc_interface_endpoints = true
cluster_endpoint_public_access = false
