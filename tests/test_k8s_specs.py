from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_priority_classes_and_quotas():
    docs = list(yaml.safe_load_all((ROOT / "k8s" / "resource-quotas.yaml").read_text()))
    priorities = {d["metadata"]["name"]: d["value"] for d in docs if d["kind"] == "PriorityClass"}
    assert priorities["inference-critical"] > priorities["batch-training-preemptible"]

    quotas = {d["metadata"]["name"]: d["spec"]["hard"] for d in docs if d["kind"] == "ResourceQuota"}
    assert "requests.nvidia.com/mig-1g.10gb" in quotas["inference-gpu-quota"]
    assert "requests.nvidia.com/gpu" in quotas["training-gpu-quota"]


def test_timeslicing_safety_flag():
    cfg = yaml.safe_load((ROOT / "k8s" / "timeslicing-config.yaml").read_text())
    any_profile = yaml.safe_load(cfg["data"]["any"])
    assert any_profile["sharing"]["timeSlicing"]["failRequestsGreaterThanOne"] is True
    assert any_profile["sharing"]["timeSlicing"]["resources"][0]["replicas"] == 4


def test_kueue_gang_queue_references():
    docs = list(yaml.safe_load_all((ROOT / "k8s" / "kueue-gang-scheduling.yaml").read_text()))
    flavors = {d["metadata"]["name"] for d in docs if d["kind"] == "ResourceFlavor"}
    topologies = {d["metadata"]["name"] for d in docs if d["kind"] == "Topology"}
    cq = next(d for d in docs if d["kind"] == "ClusterQueue")
    lq = next(d for d in docs if d["kind"] == "LocalQueue")

    assert cq["apiVersion"] == "kueue.x-k8s.io/v1beta2"
    assert lq["apiVersion"] == "kueue.x-k8s.io/v1beta2"
    referenced = {f["name"] for rg in cq["spec"]["resourceGroups"] for f in rg["flavors"]}
    assert referenced.issubset(flavors)
    assert lq["spec"]["clusterQueue"] == cq["metadata"]["name"]
    for rf in (d for d in docs if d["kind"] == "ResourceFlavor"):
        assert rf["spec"]["topologyName"] in topologies

    cm = next(d for d in docs if d["kind"] == "ConfigMap")
    kueue_cfg = yaml.safe_load(cm["data"]["controller_manager_config.yaml"])
    assert kueue_cfg["featureGates"]["KueueDRAIntegration"] is True
    assert kueue_cfg["resources"]["deviceClassMappings"][0]["deviceClassNames"] == [
        "gpu.nvidia.com"
    ]


def test_dra_nvlink_resource_claim_template():
    docs = list(yaml.safe_load_all((ROOT / "k8s" / "dra-gpu-resourceclaim.yaml").read_text()))
    kinds = [d["kind"] for d in docs]
    assert "DeviceClass" in kinds
    assert "ResourceClaimTemplate" in kinds
    assert "ComputeDomain" in kinds
    claim = next(d for d in docs if d["kind"] == "ResourceClaimTemplate")
    req = claim["spec"]["spec"]["devices"]["requests"][0]
    req_spec = req.get("exactly", req)
    assert req_spec["count"] == 8
    constraint = claim["spec"]["spec"]["devices"]["constraints"][0]
    assert constraint["matchAttribute"] == "gpu.nvidia.com/nvlink-domain"

    # ComputeDomain IMEX claim template must be controller-managed (no duplicate user RCT name)
    compute_domain = next(d for d in docs if d["kind"] == "ComputeDomain")
    assert compute_domain["apiVersion"] == "resource.nvidia.com/v1beta1"
    imex_claim_name = compute_domain["spec"]["channel"]["resourceClaimTemplate"]["name"]
    user_rct_names = {
        d["metadata"]["name"] for d in docs if d["kind"] == "ResourceClaimTemplate"
    }
    assert imex_claim_name not in user_rct_names

    # Verify GpuConfig uses resource.nvidia.com/v1beta1
    for rct in (d for d in docs if d["kind"] == "ResourceClaimTemplate"):
        cfg_params = rct["spec"]["spec"]["devices"]["config"][0]["opaque"]["parameters"]
        assert cfg_params["apiVersion"] == "resource.nvidia.com/v1beta1"


def test_node_problem_detector_xid_rules():
    import json

    docs = list(yaml.safe_load_all((ROOT / "k8s" / "node-problem-detector-gpu.yaml").read_text()))
    cm = next(d for d in docs if d["kind"] == "ConfigMap")
    ds = next(d for d in docs if d["kind"] == "DaemonSet")
    cfg = json.loads(cm["data"]["gpu-xid-monitor.json"])
    patterns = " ".join(rule["pattern"] for rule in cfg["rules"])
    for xid in ("79", "94", "95", "119", "120", "140"):
        assert xid in patterns
    assert ":v1.37.0" in ds["spec"]["template"]["spec"]["containers"][0]["image"]


def test_nccl_job_efav3_and_nvls_settings():
    job = yaml.safe_load(
        (ROOT / "k8s" / "workloads" / "nccl-allreduce-test.yaml").read_text()
    )
    container = job["spec"]["template"]["spec"]["containers"][0]
    env = {e["name"]: e["value"] for e in container["env"]}
    assert env["FI_PROVIDER"] == "efa"
    assert env["NCCL_NVLS_ENABLE"] == "1"
    assert env["NCCL_NET_GDR_LEVEL"] == "5"
    assert "IPC_LOCK" in container["securityContext"]["capabilities"]["add"]


def _parse_tfvars(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        parsed[key.strip()] = val.strip()
    return parsed


def test_terraform_env_overlays():
    dev = _parse_tfvars((ROOT / "terraform" / "envs" / "dev.tfvars").read_text())
    prod = _parse_tfvars((ROOT / "terraform" / "envs" / "prod.tfvars").read_text())

    assert dev["environment"] == '"dev"'
    assert int(dev["max_gpu_nodes"]) <= 2
    assert dev["enable_efa"] == "false"

    assert prod["environment"] == '"production"'
    assert int(prod["availability_zone_count"]) >= 3
    assert prod["enable_efa"] == "true"
    assert dev["kubernetes_version"] == '"1.35"'
    assert prod["kubernetes_version"] == '"1.35"'
    assert prod["enable_vpc_interface_endpoints"] == "true"
