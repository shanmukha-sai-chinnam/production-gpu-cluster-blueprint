set shell := ["bash", "-uc"]

default:
  @just --list

kind-up:
  kind create cluster --config local/kind-cluster.yaml --name ai-infra
  kubectl cluster-info --context kind-ai-infra

kind-down:
  kind delete cluster --name ai-infra

telemetry-up:
  kubectl apply -f k8s/namespaces.yaml
  kubectl apply -f local/mock-dcgm/daemonset.yaml
  helm repo add prometheus-community https://prometheus-community.github.io/helm-charts || true
  helm repo update
  helm upgrade --install prometheus prometheus-community/kube-prometheus-stack \
    --namespace telemetry \
    -f k8s/telemetry/prometheus-values.yaml
  kubectl apply -f k8s/telemetry/dcgm-servicemonitor.yaml

tofu-check:
  tofu -chdir=terraform fmt -check -recursive
  tofu -chdir=terraform init -backend=false
  tofu -chdir=terraform validate

test:
  bash tests/validate_manifests.sh
  uv run --no-project --with pyyaml --with prometheus-client --with pytest pytest -v tests/
