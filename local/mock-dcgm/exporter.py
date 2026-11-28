#!/usr/bin/env python3
"""Mock DCGM Prometheus Exporter for Local AI Infrastructure Validation.

Uses a declarative DCGM metric catalog and typed hardware profiles to expose
authentic NVIDIA DCGM telemetry and optional fault injection.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Protocol

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Gauge,
    generate_latest,
)

LABELS = ["gpu", "UUID", "device", "modelName", "Hostname"]


@dataclass(frozen=True)
class GPUHardwareProfile:
    model_name: str
    total_memory_mib: int
    base_temp_c: float
    idle_power_w: float
    dynamic_power_w: float
    base_clock_mhz: int
    boost_clock_delta_mhz: int
    pcie_max_rx_bps: float
    pcie_max_tx_bps: float
    nvlink_max_bps: float


GPU_HARDWARE_PROFILES: dict[str, GPUHardwareProfile] = {
    "NVIDIA A100-SXM4-80GB": GPUHardwareProfile(
        model_name="NVIDIA A100-SXM4-80GB",
        total_memory_mib=81920,
        base_temp_c=38.0,
        idle_power_w=65.0,
        dynamic_power_w=280.0,
        base_clock_mhz=1095,
        boost_clock_delta_mhz=315,
        pcie_max_rx_bps=14.5e9,
        pcie_max_tx_bps=12.0e9,
        nvlink_max_bps=180.0e9,
    ),
    "NVIDIA H100-SXM5-80GB": GPUHardwareProfile(
        model_name="NVIDIA H100-SXM5-80GB",
        total_memory_mib=81920,
        base_temp_c=39.0,
        idle_power_w=85.0,
        dynamic_power_w=540.0,
        base_clock_mhz=1410,
        boost_clock_delta_mhz=420,
        pcie_max_rx_bps=28.0e9,
        pcie_max_tx_bps=24.0e9,
        nvlink_max_bps=450.0e9,
    ),
    "NVIDIA H200-SXM-141GB": GPUHardwareProfile(
        model_name="NVIDIA H200-SXM-141GB",
        total_memory_mib=144384,
        base_temp_c=39.0,
        idle_power_w=95.0,
        dynamic_power_w=605.0,
        base_clock_mhz=1410,
        boost_clock_delta_mhz=570,
        pcie_max_rx_bps=28.0e9,
        pcie_max_tx_bps=24.0e9,
        nvlink_max_bps=450.0e9,
    ),
    "NVIDIA L40S-48GB": GPUHardwareProfile(
        model_name="NVIDIA L40S-48GB",
        total_memory_mib=49152,
        base_temp_c=40.0,
        idle_power_w=45.0,
        dynamic_power_w=260.0,
        base_clock_mhz=1110,
        boost_clock_delta_mhz=1410,
        pcie_max_rx_bps=14.0e9,
        pcie_max_tx_bps=12.0e9,
        nvlink_max_bps=0.0,
    ),
    "NVIDIA B200-SXM-192GB": GPUHardwareProfile(
        model_name="NVIDIA B200-SXM-192GB",
        total_memory_mib=196608,
        base_temp_c=41.0,
        idle_power_w=120.0,
        dynamic_power_w=880.0,
        base_clock_mhz=1500,
        boost_clock_delta_mhz=465,
        pcie_max_rx_bps=56.0e9,
        pcie_max_tx_bps=48.0e9,
        nvlink_max_bps=900.0e9,
    ),
}

MODEL_NAME = os.getenv("SIMULATED_GPU_MODEL", "NVIDIA A100-SXM4-80GB")
DEFAULT_PROFILE = GPU_HARDWARE_PROFILES.get(
    MODEL_NAME, GPU_HARDWARE_PROFILES["NVIDIA A100-SXM4-80GB"]
)
TOTAL_MEMORY_MIB = DEFAULT_PROFILE.total_memory_mib


@dataclass(frozen=True)
class SimulatedDeviceSnapshot:
    gpu_index: int
    gpu_util: float
    mem_copy_util: float
    fb_used_mib: int
    fb_free_mib: int
    temp_c: float
    power_w: float
    sm_clock_mhz: int
    pcie_rx_bps: float
    pcie_tx_bps: float
    nvlink_bps: float
    xid_errors: int


@dataclass(frozen=True)
class MetricSpec:
    prom_name: str
    description: str
    snapshot_attr: str


DCGM_METRIC_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("DCGM_FI_DEV_GPU_UTIL", "GPU utilization (in percent).", "gpu_util"),
    MetricSpec("DCGM_FI_DEV_MEM_COPY_UTIL", "Memory copy utilization (in percent).", "mem_copy_util"),
    MetricSpec("DCGM_FI_DEV_FB_USED", "Framebuffer memory used (in MiB).", "fb_used_mib"),
    MetricSpec("DCGM_FI_DEV_FB_FREE", "Framebuffer memory free (in MiB).", "fb_free_mib"),
    MetricSpec("DCGM_FI_DEV_GPU_TEMP", "GPU temperature (in C).", "temp_c"),
    MetricSpec("DCGM_FI_DEV_POWER_USAGE", "Power draw (in Watts).", "power_w"),
    MetricSpec("DCGM_FI_DEV_SM_CLOCK", "SM clock frequency (in MHz).", "sm_clock_mhz"),
    MetricSpec("DCGM_FI_PROF_PCIE_RX_BYTES", "PCIe receive bytes/sec.", "pcie_rx_bps"),
    MetricSpec("DCGM_FI_PROF_PCIE_TX_BYTES", "PCIe transmit bytes/sec.", "pcie_tx_bps"),
    MetricSpec("DCGM_FI_PROF_NVLINK_TX_BYTES", "NVLink transmit bytes/sec.", "nvlink_bps"),
    MetricSpec(
        "DCGM_FI_DEV_XID_ERRORS",
        "Last observed NVIDIA XID hardware error code (0 = healthy).",
        "xid_errors",
    ),
)


@dataclass(frozen=True)
class FaultOverride:
    xid_error: int = 0
    temp_c: float | None = None
    vram_ratio: float | None = None


class TelemetrySource(Protocol):
    def update(self, elapsed_sec: float) -> list[SimulatedDeviceSnapshot]: ...
    def render_metrics(self) -> bytes: ...
    def active_faults(self) -> dict[int, dict[str, float | int | None]]: ...


class MockDCGMCollector:
    """Computes deterministic, phase-shifted GPU telemetry snapshots and updates Prometheus gauges."""

    def __init__(
        self,
        gpu_count: int = 4,
        hostname: str | None = None,
        registry: CollectorRegistry | None = None,
        profile: GPUHardwareProfile | None = None,
    ) -> None:
        self.gpu_count = gpu_count
        self.hostname = hostname or os.uname().nodename
        self.registry = registry or CollectorRegistry()
        self.profile = profile or DEFAULT_PROFILE
        self._fault_lock = threading.Lock()
        self._faults: dict[int, FaultOverride] = {}
        self._gauges: dict[str, Gauge] = {
            spec.snapshot_attr: Gauge(
                spec.prom_name, spec.description, LABELS, registry=self.registry
            )
            for spec in DCGM_METRIC_SPECS
        }

    def inject_fault(
        self,
        gpu_idx: int,
        *,
        xid_error: int = 0,
        temp_c: float | None = None,
        vram_ratio: float | None = None,
    ) -> None:
        if gpu_idx < 0 or gpu_idx >= self.gpu_count:
            raise ValueError(f"gpu_idx {gpu_idx} out of range [0, {self.gpu_count - 1}]")
        if vram_ratio is not None and not (0.0 <= vram_ratio <= 1.0):
            raise ValueError("vram_ratio must be in [0.0, 1.0]")
        with self._fault_lock:
            self._faults[gpu_idx] = FaultOverride(
                xid_error=xid_error, temp_c=temp_c, vram_ratio=vram_ratio
            )

    def clear_faults(self) -> None:
        with self._fault_lock:
            self._faults.clear()

    def active_faults(self) -> dict[int, dict[str, float | int | None]]:
        with self._fault_lock:
            return {
                idx: {
                    "xid_error": f.xid_error,
                    "temp_c": f.temp_c,
                    "vram_ratio": f.vram_ratio,
                }
                for idx, f in self._faults.items()
            }

    def compute_snapshot(self, gpu_idx: int, elapsed_sec: float) -> SimulatedDeviceSnapshot:
        p = self.profile
        phase = (gpu_idx * math.pi) / 2.0
        util = max(5.0, min(98.0, 50.0 + 40.0 * math.sin(elapsed_sec / 15.0 + phase)))
        mem_util = max(2.0, min(90.0, 40.0 + 35.0 * math.cos(elapsed_sec / 20.0 + phase)))

        used_mem = int((util / 100.0) * p.total_memory_mib * 0.85) + 4096
        temp = p.base_temp_c + (util / 100.0) * 37.0
        power = p.idle_power_w + (util / 100.0) * p.dynamic_power_w
        sm_clock = p.base_clock_mhz + int((util / 100.0) * p.boost_clock_delta_mhz)
        pcie_rx = (util / 100.0) * p.pcie_max_rx_bps
        pcie_tx = (util / 100.0) * p.pcie_max_tx_bps
        nvlink = (util / 100.0) * p.nvlink_max_bps
        xid = 0

        with self._fault_lock:
            fault = self._faults.get(gpu_idx)
        if fault is not None:
            if fault.xid_error:
                xid = fault.xid_error
            if fault.temp_c is not None:
                temp = fault.temp_c
                if temp > 82.0:
                    sm_clock = max(765, sm_clock - 360)
            if fault.vram_ratio is not None:
                used_mem = int(p.total_memory_mib * fault.vram_ratio)

        free_mem = max(0, p.total_memory_mib - used_mem)
        return SimulatedDeviceSnapshot(
            gpu_index=gpu_idx,
            gpu_util=round(util, 2),
            mem_copy_util=round(mem_util, 2),
            fb_used_mib=used_mem,
            fb_free_mib=free_mem,
            temp_c=round(temp, 1),
            power_w=round(power, 2),
            sm_clock_mhz=sm_clock,
            pcie_rx_bps=round(pcie_rx, 2),
            pcie_tx_bps=round(pcie_tx, 2),
            nvlink_bps=round(nvlink, 2),
            xid_errors=xid,
        )

    def update(self, elapsed_sec: float) -> list[SimulatedDeviceSnapshot]:
        snapshots: list[SimulatedDeviceSnapshot] = []
        for gpu_idx in range(self.gpu_count):
            snap = self.compute_snapshot(gpu_idx, elapsed_sec)
            labels = {
                "gpu": str(gpu_idx),
                "UUID": f"GPU-{gpu_idx:08x}-1234-5678-9abc-def012345678",
                "device": f"nvidia{gpu_idx}",
                "modelName": self.profile.model_name,
                "Hostname": self.hostname,
            }
            for attr, gauge in self._gauges.items():
                gauge.labels(**labels).set(getattr(snap, attr))
            snapshots.append(snap)
        return snapshots

    def render_metrics(self) -> bytes:
        return generate_latest(self.registry)


def serve(port: int, collector: TelemetrySource, interval_sec: float) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/healthz":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/faults":
                body = json.dumps(collector.active_faults()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/metrics":
                payload = collector.render_metrics()
                self.send_response(200)
                self.send_header("Content-Type", CONTENT_TYPE_LATEST)
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    def updater() -> None:
        step = 0
        while True:
            collector.update(step * interval_sec)
            step += 1
            time.sleep(interval_sec)

    collector.update(0.0)
    thread = threading.Thread(target=updater, daemon=True)
    thread.start()

    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"[mock-dcgm] Serving {MODEL_NAME} metrics on :{port}/metrics")
    server.serve_forever()


def _configure_env_faults(collector: MockDCGMCollector) -> None:
    xid = int(os.getenv("SIMULATED_XID_ERROR", "0"))
    temp_raw = os.getenv("SIMULATED_THERMAL_SPIKE_C")
    vram_raw = os.getenv("SIMULATED_VRAM_PRESSURE")
    if xid or temp_raw or vram_raw:
        gpu_idx = int(os.getenv("SIMULATED_FAULT_GPU", "0"))
        collector.inject_fault(
            gpu_idx,
            xid_error=xid,
            temp_c=float(temp_raw) if temp_raw else None,
            vram_ratio=float(vram_raw) if vram_raw else None,
        )


def main() -> None:
    port = int(os.getenv("EXPORTER_PORT", "9400"))
    gpu_count = int(os.getenv("SIMULATED_GPU_COUNT", "4"))
    interval = float(os.getenv("UPDATE_INTERVAL_SECONDS", "2.0"))
    collector = MockDCGMCollector(gpu_count=gpu_count)
    _configure_env_faults(collector)
    serve(port, collector, interval)


if __name__ == "__main__":
    main()
