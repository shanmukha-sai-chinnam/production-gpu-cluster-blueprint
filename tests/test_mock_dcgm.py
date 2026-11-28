import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local" / "mock-dcgm"))
from exporter import (
    GPU_HARDWARE_PROFILES,
    MODEL_NAME,
    TOTAL_MEMORY_MIB,
    MockDCGMCollector,
)


def test_snapshot_bounds():
    collector = MockDCGMCollector(gpu_count=4, hostname="test-node")
    for idx in range(4):
        snap = collector.compute_snapshot(idx, elapsed_sec=12.5)
        assert 5.0 <= snap.gpu_util <= 98.0
        assert 2.0 <= snap.mem_copy_util <= 90.0
        assert snap.fb_used_mib + snap.fb_free_mib == TOTAL_MEMORY_MIB
        assert 38.0 <= snap.temp_c <= 80.0
        assert 65.0 <= snap.power_w <= 350.0
        assert 1095 <= snap.sm_clock_mhz <= 1410
        assert snap.xid_errors == 0


def test_prometheus_exposition_format():
    collector = MockDCGMCollector(gpu_count=2, hostname="kind-worker-01")
    collector.update(elapsed_sec=0.0)
    output = collector.render_metrics().decode("utf-8")

    expected_metrics = [
        "DCGM_FI_DEV_GPU_UTIL",
        "DCGM_FI_DEV_MEM_COPY_UTIL",
        "DCGM_FI_DEV_FB_USED",
        "DCGM_FI_DEV_FB_FREE",
        "DCGM_FI_DEV_GPU_TEMP",
        "DCGM_FI_DEV_POWER_USAGE",
        "DCGM_FI_DEV_SM_CLOCK",
        "DCGM_FI_PROF_PCIE_RX_BYTES",
        "DCGM_FI_PROF_PCIE_TX_BYTES",
        "DCGM_FI_PROF_NVLINK_TX_BYTES",
        "DCGM_FI_DEV_XID_ERRORS",
    ]
    for metric in expected_metrics:
        assert metric in output
    assert MODEL_NAME in output
    assert 'Hostname="kind-worker-01"' in output


def test_grafana_dashboard_json_valid():
    dashboard_path = (
        Path(__file__).resolve().parents[1] / "k8s" / "telemetry" / "grafana-gpu-dashboard.json"
    )
    data = json.loads(dashboard_path.read_text(encoding="utf-8"))
    assert data["uid"] == "ai-infra-dcgm-gpu"
    assert len(data["panels"]) == 7
    expressions = [t["expr"] for p in data["panels"] for t in p["targets"]]
    assert any("DCGM_FI_DEV_GPU_UTIL" in e for e in expressions)
    assert any("DCGM_FI_DEV_XID_ERRORS" in e for e in expressions)


def test_fault_injection_xid_thermal_and_vram():
    collector = MockDCGMCollector(gpu_count=2, hostname="fault-node")
    collector.inject_fault(1, xid_error=79, temp_c=88.5, vram_ratio=0.97)
    snaps = collector.update(elapsed_sec=10.0)

    assert snaps[0].xid_errors == 0
    assert snaps[1].xid_errors == 79
    assert snaps[1].temp_c == 88.5
    assert snaps[1].fb_used_mib / TOTAL_MEMORY_MIB >= 0.96
    assert snaps[1].sm_clock_mhz < 1095

    collector.clear_faults()
    cleared = collector.update(elapsed_sec=10.0)
    assert cleared[1].xid_errors == 0


def test_hardware_profiles_include_hopper_and_blackwell():
    assert "NVIDIA H200-SXM-141GB" in GPU_HARDWARE_PROFILES
    assert "NVIDIA B200-SXM-192GB" in GPU_HARDWARE_PROFILES
    b200 = GPU_HARDWARE_PROFILES["NVIDIA B200-SXM-192GB"]
    b200_collector = MockDCGMCollector(gpu_count=1, hostname="b200-node", profile=b200)
    snap = b200_collector.compute_snapshot(0, elapsed_sec=5.0)
    assert snap.fb_used_mib + snap.fb_free_mib == b200.total_memory_mib
    assert snap.nvlink_bps > 0


def test_daemonset_inline_script_supports_models_and_healthz():
    import ast
    import re

    import yaml

    ds_path = Path(__file__).resolve().parents[1] / "local" / "mock-dcgm" / "daemonset.yaml"
    docs = list(yaml.safe_load_all(ds_path.read_text(encoding="utf-8")))
    ds = next(d for d in docs if d["kind"] == "DaemonSet")
    container = ds["spec"]["template"]["spec"]["containers"][0]

    env_names = {entry["name"] for entry in container["env"]}
    assert "SIMULATED_GPU_MODEL" in env_names
    assert container["readinessProbe"]["httpGet"]["path"] == "/healthz"
    assert container["livenessProbe"]["httpGet"]["path"] == "/healthz"

    shell_cmd = container["command"][2]
    match = re.search(r"cat << 'EOF' > /app/exporter\.py\n(.*?)\nEOF", shell_cmd, re.DOTALL)
    assert match is not None
    inline_py = match.group(1)
    ast.parse(inline_py)
    assert "/healthz" in inline_py
    assert "SIMULATED_GPU_MODEL" in inline_py
    assert "H200" in inline_py and "144384" in inline_py
    assert "B200" in inline_py and "196608" in inline_py
