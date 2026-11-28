# Cost-capped development overlay (~$1–$3/hr ephemeral validation sprints)
environment             = "dev"
region                  = "us-east-1"
cluster_name            = "ai-infra-gpu-dev"
kubernetes_version      = "1.35"
vpc_cidr                = "10.100.0.0/16"
availability_zone_count = 2

system_instance_types   = ["m6i.large"]
gpu_instance_types      = ["g5.2xlarge"]
spot_gpu_instance_types = ["g5.2xlarge", "g5.4xlarge"]

min_gpu_nodes                  = 0
desired_gpu_nodes              = 1
max_gpu_nodes                  = 2
enable_spot_gpu_pool           = true
max_spot_gpu_nodes             = 2
gpu_volume_size_gb             = 300
enable_efa                     = false
efa_network_cards              = 1
single_nat_gateway             = true
enable_vpc_interface_endpoints = false
