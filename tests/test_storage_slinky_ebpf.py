import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "system" / "storage"))

from gds_io_bench import (
    analyze_3fs_craq_usrbio,
    analyze_gds_path,
    compare_checkpoint_save_times,
)


def test_gds_direct_p2p_dma_with_cudamalloc_and_odirect():
    res = analyze_gds_path(
        memory_type="cudaMalloc",
        o_direct=True,
        aligned=True,
        size_gb=140.0,
    )
    assert res.direct_dma is True
    assert res.bounce_buffer_fallback is False
    assert res.cpu_dram_traffic_gb == 0.0
    assert res.bounce_penalty_pct == 0.0
    assert res.effective_bw_gb_s == res.peak_p2p_dma_gb_s
    assert res.warning is None


@pytest.mark.parametrize(
    ("memory_type", "o_direct", "aligned", "expected_token"),
    [
        ("cudaMallocManaged", True, True, "UVM"),
        ("host_malloc", True, True, "host_malloc"),
        ("cudaMalloc", False, True, "O_DIRECT"),
        ("cudaMalloc", True, False, "4 KiB"),
    ],
)
def test_gds_silent_bounce_buffer_fallbacks(
    memory_type: str,
    o_direct: bool,
    aligned: bool,
    expected_token: str,
):
    res = analyze_gds_path(
        memory_type=memory_type,
        o_direct=o_direct,
        aligned=aligned,
        size_gb=140.0,
    )
    assert res.direct_dma is False
    assert res.bounce_buffer_fallback is True
    assert res.effective_bw_gb_s < res.peak_p2p_dma_gb_s
    assert res.cpu_dram_traffic_gb == pytest.approx(280.0)
    assert res.bounce_penalty_pct > 0.0
    assert res.warning is not None
    assert expected_token in res.warning


def test_threefs_craq_usrbio_bandwidth_and_checkpoint_comparison():
    rf3 = analyze_3fs_craq_usrbio(stripe_width=8, craq_replication=3, ring_depth=128)
    rf1 = analyze_3fs_craq_usrbio(stripe_width=8, craq_replication=1, ring_depth=128)

    assert rf3.usrbio_read_gb_s == pytest.approx(rf1.usrbio_read_gb_s)
    assert rf3.craq_write_gb_s == pytest.approx(rf1.craq_write_gb_s / 3.0, abs=0.05)
    assert rf3.kvcache_chunk_read_us < rf3.posix_vfs_chunk_read_us
    assert rf3.kvcache_speedup_vs_posix > 1.5

    gds = analyze_gds_path(memory_type="cudaMalloc", o_direct=True, aligned=True, size_gb=140.0)
    ckpt = compare_checkpoint_save_times(140.0, gds, rf3)
    assert ckpt.gds_cufile_p2p_s < ckpt.posix_buffered_s
    assert ckpt.threefs_usrbio_s < ckpt.juicefs_fuse_s


def test_gds_io_bench_cli_json():
    script = ROOT / "system" / "storage" / "gds_io_bench.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--memory-type",
            "cudaMallocManaged",
            "--o-direct",
            "--aligned",
            "--size-gb",
            "100",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["gds"]["memory_type"] == "cudaMallocManaged"
    assert payload["gds"]["bounce_buffer_fallback"] is True
    assert payload["threefs"]["usrbio_read_gb_s"] > 0
    assert payload["checkpoint_save"]["checkpoint_size_gb"] == 100.0


def test_slinky_slurm_cluster_hardening():
    docs = list(yaml.safe_load_all((ROOT / "k8s" / "slinky-slurm-cluster.yaml").read_text()))
    by_kind = {d["kind"]: d for d in docs}

    assert by_kind["Controller"]["apiVersion"] == "slinky.slurm.net/v1alpha1"
    assert by_kind["Controller"]["spec"]["replicas"] >= 2
    assert by_kind["NodeSet"]["apiVersion"] == "slinky.slurm.net/v1alpha1"
    assert by_kind["LoginSet"]["apiVersion"] == "slinky.slurm.net/v1alpha1"

    for kind, container_keys in [
        ("Controller", ("slurmctld", "reconfigure", "logfile")),
        ("NodeSet", ("slurmd",)),
        ("LoginSet", ("login",)),
    ]:
        spec = by_kind[kind]["spec"]
        pod_sc = spec["template"]["spec"]["securityContext"]
        assert pod_sc["runAsNonRoot"] is True
        assert pod_sc["seccompProfile"]["type"] == "RuntimeDefault"
        for ckey in container_keys:
            csc = spec[ckey]["securityContext"]
            assert csc["allowPrivilegeEscalation"] is False
            assert csc["readOnlyRootFilesystem"] is True
            assert csc["capabilities"]["drop"] == ["ALL"]


def test_hami_vgpu_config_and_hardened_workload():
    docs = list(yaml.safe_load_all((ROOT / "k8s" / "hami-vgpu-config.yaml").read_text()))
    cm = next(d for d in docs if d["kind"] == "ConfigMap")
    dep = next(d for d in docs if d["kind"] == "Deployment")

    hami_cfg = yaml.safe_load(cm["data"]["device-config.yaml"])["nvidia"]
    assert hami_cfg["resourceMemoryName"] == "nvidia.com/gpumem"
    assert hami_cfg["resourceCoresName"] == "nvidia.com/gpucores"
    assert len(hami_cfg["migGeometriesList"]) >= 1

    pod_spec = dep["spec"]["template"]["spec"]
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    container = pod_spec["containers"][0]
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert container["resources"]["limits"]["nvidia.com/gpumem"] == "16384"
    assert container["resources"]["limits"]["nvidia.com/gpucores"] == "50"


def test_tetragon_gpu_tracing_policy():
    policy = yaml.safe_load(
        (ROOT / "k8s" / "telemetry" / "tetragon-gpu-tracing-policy.yaml").read_text()
    )
    assert policy["apiVersion"] == "cilium.io/v1alpha1"
    assert policy["kind"] == "TracingPolicy"

    kprobes = policy["spec"]["kprobes"]
    calls = {k["call"]: k for k in kprobes}
    assert "security_file_open" in calls
    assert "security_file_permission" in calls
    assert "tcp_connect" in calls

    raw_text = (ROOT / "k8s" / "telemetry" / "tetragon-gpu-tracing-policy.yaml").read_text()
    assert "/dev/nvidia" in raw_text
    assert ".safetensors" in raw_text
    assert "workloads-training" in raw_text
    assert "serving" in raw_text


def test_tutorials_links_and_mermaid_syntax():
    tutorials_dir = ROOT / "tutorials"
    md_files = sorted(tutorials_dir.glob("*.md")) + [ROOT / "README.md"]
    assert len(md_files) >= 5

    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    mermaid_re = re.compile(r"```mermaid\n(.*?)```", re.DOTALL)
    # Match unquoted node labels like A[Some (text)] or B{Some (text)}
    unquoted_paren_re = re.compile(r"[\[{][^\"\]\}\n]*[()][^\"\]\}\n]*[\]}]")

    for md_path in md_files:
        content = md_path.read_text(encoding="utf-8")

        for target in link_re.findall(content):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            resolved = (md_path.parent / rel_path).resolve()
            assert resolved.exists(), f"Broken relative link in {md_path.name}: {target}"

        for block in mermaid_re.findall(content):
            assert "<br" not in block.lower(), f"HTML <br> tag found in Mermaid in {md_path.name}"
            assert "<b>" not in block.lower(), f"HTML <b> tag found in Mermaid in {md_path.name}"
            for line in block.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("flowchart", "graph", "subgraph", "end")):
                    continue
                assert not unquoted_paren_re.search(stripped), (
                    f"Unquoted parentheses in Mermaid node label in {md_path.name}: {stripped}"
                )
