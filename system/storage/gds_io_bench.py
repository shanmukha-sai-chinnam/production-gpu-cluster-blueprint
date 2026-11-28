#!/usr/bin/env python3
"""GPUDirect Storage (cuFile) & DeepSeek 3FS CRAQ/USRBIO I/O Diagnostic CLI.

Pure-Python analytical benchmark and diagnostic tool modeling:
1. GPUDirect Storage (``cuFile``) peer-to-peer DMA (NVMe/RDMA <-> GPU HBM)
   versus silent CPU bounce-buffer fallbacks caused by Unified Virtual Memory
   (``cudaMallocManaged``), pageable host allocations (``host_malloc``),
   missing ``O_DIRECT``, or unaligned 4 KiB I/O offsets/lengths.
2. DeepSeek 3FS (Fire-Flyer File System) CRAQ (Chain Replication with
   Apportioned Queries) + ``USRBIO`` (``io_uring`` userspace ring buffer)
   chunk throughput and KVCache read latency.
3. Checkpoint save-time comparison (``HBM -> Local NVMe`` vs ``HBM -> 3FS`` vs
   buffered POSIX fallback) for large-scale FSDP/Megatron training states.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from typing import Any

MEMORY_TYPES: tuple[str, ...] = ("cudaMalloc", "cudaMallocManaged", "host_malloc")


@dataclass(frozen=True)
class GDSDiagnosticResult:
    """Analytical GPUDirect Storage cuFile vs bounce-buffer I/O assessment."""

    memory_type: str
    o_direct: bool
    aligned: bool
    size_gb: float
    direct_dma: bool
    bounce_buffer_fallback: bool
    io_path: str
    peak_p2p_dma_gb_s: float
    effective_bw_gb_s: float
    cpu_dram_traffic_gb: float
    transfer_time_s: float
    direct_dma_time_s: float
    bounce_penalty_pct: float
    warning: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ThreeFSBenchmarkResult:
    """DeepSeek 3FS CRAQ + USRBIO chunk throughput and KVCache API metrics."""

    chunk_size_mib: float
    stripe_width: int
    craq_replication: int
    ring_depth: int
    nic_bw_gb_s: float
    usrbio_read_gb_s: float
    craq_write_gb_s: float
    kvcache_chunk_read_us: float
    posix_vfs_chunk_read_us: float
    kvcache_speedup_vs_posix: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointSaveComparison:
    """Checkpoint save-time comparison from GPU HBM to NVMe or 3FS."""

    checkpoint_size_gb: float
    gds_cufile_p2p_s: float
    selected_path_s: float
    threefs_usrbio_s: float
    posix_buffered_s: float
    juicefs_fuse_s: float
    fastest_backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_gds_path(
    memory_type: str = "cudaMalloc",
    *,
    o_direct: bool = True,
    aligned: bool = True,
    size_gb: float = 140.0,
    peak_p2p_dma_gb_s: float = 52.0,
) -> GDSDiagnosticResult:
    """Model cuFile P2P DMA vs silent CPU bounce-buffer fallback paths.

    Direct NVMe-to-HBM DMA requires device-pinned ``cudaMalloc`` memory,
    ``O_DIRECT`` to bypass the Linux page cache, and 4 KiB-aligned offsets
    and transfer lengths. Any violation triggers a CPU bounce-buffer fallback.
    """
    if memory_type not in MEMORY_TYPES:
        raise ValueError(
            f"Unsupported memory_type {memory_type!r}; expected one of {MEMORY_TYPES}."
        )
    if size_gb <= 0:
        raise ValueError("size_gb must be positive.")
    if peak_p2p_dma_gb_s <= 0:
        raise ValueError("peak_p2p_dma_gb_s must be positive.")

    warnings: list[str] = []
    penalty_factor = 1.0
    io_path = "cuFile P2P DMA (NVMe/RDMA <-> GPU HBM)"

    if memory_type == "cudaMallocManaged":
        warnings.append(
            "SILENT FALLBACK: cudaMallocManaged (UVM) pages migrate on demand and "
            "cannot be statically pinned in GPU BAR1; cuFile falls back to CPU "
            "bounce buffers with page-fault stalls."
        )
        penalty_factor *= 0.28
        io_path = "UVM CPU bounce-buffer fallback (NVMe -> DRAM -> UVM page fault -> HBM)"
    elif memory_type == "host_malloc":
        warnings.append(
            "CPU BOUNCE PATH: host_malloc allocates pageable host RAM, forcing "
            "pinned staging copies and double PCIe/C2C traversal instead of P2P DMA."
        )
        penalty_factor *= 0.35
        io_path = "Host pageable bounce path (NVMe -> PageCache/DRAM -> cudaMemcpy -> HBM)"

    if not o_direct:
        warnings.append(
            "BUFFERED I/O FALLBACK: O_DIRECT disabled; Linux kernel page cache "
            "intercepts I/O into host DRAM, causing CPU memcpy overhead and memory bloat."
        )
        penalty_factor *= 0.45 if memory_type == "cudaMalloc" else 0.80
        if memory_type == "cudaMalloc":
            io_path = "Kernel page-cache bounce fallback (missing O_DIRECT)"

    if not aligned:
        warnings.append(
            "UNALIGNED O_DIRECT FALLBACK: transfer offset or length is not 4 KiB "
            "aligned; cuFile silently enters POSIX compat bounce-buffer mode."
        )
        penalty_factor *= 0.42 if (memory_type == "cudaMalloc" and o_direct) else 0.85
        if memory_type == "cudaMalloc" and o_direct:
            io_path = "cuFile compat bounce-buffer fallback (unaligned 4 KiB block)"

    direct_dma = memory_type == "cudaMalloc" and o_direct and aligned
    bounce_fallback = not direct_dma
    effective_bw = round(peak_p2p_dma_gb_s * penalty_factor, 2)
    direct_time_s = round(size_gb / peak_p2p_dma_gb_s, 3)
    transfer_time_s = round(size_gb / effective_bw, 3)

    # Zero CPU DRAM traffic on direct P2P DMA; bounce paths stage through host RAM twice
    # (read/write into host bounce buffer + DMA/memcpy to/from GPU).
    cpu_dram_traffic_gb = 0.0 if direct_dma else round(size_gb * 2.0, 2)
    bounce_penalty_pct = (
        0.0
        if direct_dma
        else round(((peak_p2p_dma_gb_s - effective_bw) / peak_p2p_dma_gb_s) * 100.0, 2)
    )

    return GDSDiagnosticResult(
        memory_type=memory_type,
        o_direct=o_direct,
        aligned=aligned,
        size_gb=float(size_gb),
        direct_dma=direct_dma,
        bounce_buffer_fallback=bounce_fallback,
        io_path=io_path,
        peak_p2p_dma_gb_s=round(peak_p2p_dma_gb_s, 2),
        effective_bw_gb_s=effective_bw,
        cpu_dram_traffic_gb=cpu_dram_traffic_gb,
        transfer_time_s=transfer_time_s,
        direct_dma_time_s=direct_time_s,
        bounce_penalty_pct=bounce_penalty_pct,
        warning=" | ".join(warnings) if warnings else None,
    )


def analyze_3fs_craq_usrbio(
    *,
    chunk_size_mib: float = 4.0,
    stripe_width: int = 8,
    craq_replication: int = 3,
    ring_depth: int = 128,
    nic_bw_gb_s: float = 50.0,
    nvme_node_read_gb_s: float = 48.0,
    nvme_node_write_gb_s: float = 36.0,
) -> ThreeFSBenchmarkResult:
    """Model DeepSeek 3FS CRAQ chain replication & USRBIO io_uring chunk bandwidth.

    - CRAQ reads are apportioned across all replicas in the chain, scaling
      linearly across ``stripe_width`` up to the per-node NVMe/NIC ceiling.
    - CRAQ writes traverse the replication chain sequentially, dividing
      pipelined cluster write throughput by ``craq_replication``.
    - USRBIO replaces POSIX VFS syscall/lock overhead with shared-memory
      ``io_uring`` rings, cutting per-chunk KVCache read latency.
    """
    if chunk_size_mib <= 0 or stripe_width <= 0 or craq_replication <= 0 or ring_depth <= 0:
        raise ValueError("chunk_size_mib, stripe_width, craq_replication, and ring_depth must be > 0.")

    # Ring efficiency models io_uring batch submission saturation (approaches 0.96 at depth >= 128)
    ring_efficiency = min(0.96, 0.72 + 0.24 * min(ring_depth, 128) / 128.0)

    per_stripe_read = min(nic_bw_gb_s, nvme_node_read_gb_s)
    usrbio_read_gb_s = round(stripe_width * per_stripe_read * ring_efficiency, 2)

    per_stripe_write = min(nic_bw_gb_s, nvme_node_write_gb_s)
    craq_write_gb_s = round((stripe_width * per_stripe_write * ring_efficiency) / craq_replication, 2)

    chunk_gb = chunk_size_mib / 1024.0
    usrbio_submission_us = 12.0
    posix_vfs_overhead_us = 85.0
    single_stripe_read_gb_s = per_stripe_read * ring_efficiency
    kvcache_chunk_read_us = round(
        usrbio_submission_us + (chunk_gb / single_stripe_read_gb_s) * 1e6, 2
    )
    posix_vfs_chunk_read_us = round(
        posix_vfs_overhead_us + (chunk_gb / (single_stripe_read_gb_s * 0.58)) * 1e6, 2
    )
    speedup = round(posix_vfs_chunk_read_us / kvcache_chunk_read_us, 2)

    return ThreeFSBenchmarkResult(
        chunk_size_mib=float(chunk_size_mib),
        stripe_width=stripe_width,
        craq_replication=craq_replication,
        ring_depth=ring_depth,
        nic_bw_gb_s=round(nic_bw_gb_s, 2),
        usrbio_read_gb_s=usrbio_read_gb_s,
        craq_write_gb_s=craq_write_gb_s,
        kvcache_chunk_read_us=kvcache_chunk_read_us,
        posix_vfs_chunk_read_us=posix_vfs_chunk_read_us,
        kvcache_speedup_vs_posix=speedup,
    )


def compare_checkpoint_save_times(
    size_gb: float,
    gds_result: GDSDiagnosticResult,
    threefs_result: ThreeFSBenchmarkResult,
) -> CheckpointSaveComparison:
    """Compare HBM -> NVMe/3FS checkpoint save durations across storage paths."""
    posix_buffered_bw = round(gds_result.peak_p2p_dma_gb_s * 0.35, 2)
    # JuiceFS FUSE client over S3/Redis metadata typically sees ~12 GB/s per node aggregate
    juicefs_fuse_bw = 12.0

    gds_p2p_s = round(size_gb / gds_result.peak_p2p_dma_gb_s, 3)
    selected_s = gds_result.transfer_time_s
    threefs_s = round(size_gb / threefs_result.craq_write_gb_s, 3)
    posix_s = round(size_gb / posix_buffered_bw, 3)
    juicefs_s = round(size_gb / juicefs_fuse_bw, 3)

    candidates = {
        "3FS CRAQ+USRBIO": threefs_s,
        "Local NVMe GDS (cuFile P2P)": gds_p2p_s,
        "POSIX Buffered": posix_s,
        "JuiceFS FUSE": juicefs_s,
    }
    fastest = min(candidates, key=candidates.__getitem__)

    return CheckpointSaveComparison(
        checkpoint_size_gb=float(size_gb),
        gds_cufile_p2p_s=gds_p2p_s,
        selected_path_s=selected_s,
        threefs_usrbio_s=threefs_s,
        posix_buffered_s=posix_s,
        juicefs_fuse_s=juicefs_s,
        fastest_backend=fastest,
    )


def run_benchmark(
    *,
    memory_type: str = "cudaMalloc",
    o_direct: bool = True,
    aligned: bool = True,
    size_gb: float = 140.0,
    chunk_size_mib: float = 4.0,
    stripe_width: int = 8,
    craq_replication: int = 3,
) -> dict[str, Any]:
    """Execute full GDS + 3FS + Checkpoint comparison diagnostic payload."""
    gds = analyze_gds_path(
        memory_type=memory_type,
        o_direct=o_direct,
        aligned=aligned,
        size_gb=size_gb,
    )
    threefs = analyze_3fs_craq_usrbio(
        chunk_size_mib=chunk_size_mib,
        stripe_width=stripe_width,
        craq_replication=craq_replication,
    )
    checkpoint = compare_checkpoint_save_times(size_gb, gds, threefs)
    return {
        "gds": gds.to_dict(),
        "threefs": threefs.to_dict(),
        "checkpoint_save": checkpoint.to_dict(),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose GPUDirect Storage (cuFile) P2P DMA vs silent bounce-buffer "
            "fallbacks and model DeepSeek 3FS CRAQ/USRBIO checkpoint & KVCache throughput."
        )
    )
    parser.add_argument(
        "--memory-type",
        choices=MEMORY_TYPES,
        default="cudaMalloc",
        help="Buffer allocation type for GPU I/O (default: cudaMalloc).",
    )
    parser.add_argument(
        "--o-direct",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use O_DIRECT to bypass Linux page cache (use --no-o-direct to simulate buffered I/O).",
    )
    parser.add_argument(
        "--aligned",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce 4 KiB NVMe block alignment (use --no-aligned to simulate silent fallback).",
    )
    parser.add_argument(
        "--size-gb",
        type=float,
        default=140.0,
        help="Checkpoint / tensor transfer size in GB (default: 140.0).",
    )
    parser.add_argument(
        "--chunk-mib",
        type=float,
        default=4.0,
        help="3FS USRBIO / KVCache chunk size in MiB (default: 4.0).",
    )
    parser.add_argument(
        "--stripe-width",
        type=int,
        default=8,
        help="Number of 3FS storage targets striped per job (default: 8).",
    )
    parser.add_argument(
        "--craq-replication",
        type=int,
        default=3,
        help="CRAQ chain replication factor (default: 3).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON diagnostics instead of human-readable tables.",
    )
    return parser


def _print_human_report(payload: dict[str, Any]) -> None:
    gds = payload["gds"]
    threefs = payload["threefs"]
    ckpt = payload["checkpoint_save"]

    print("=== GPUDirect Storage (cuFile) Diagnostic ===")
    print(f"Memory Type        : {gds['memory_type']}")
    print(f"O_DIRECT / Aligned : {gds['o_direct']} / {gds['aligned']}")
    print(f"I/O Path           : {gds['io_path']}")
    print(f"Direct P2P DMA     : {gds['direct_dma']}")
    print(f"Bounce Fallback    : {gds['bounce_buffer_fallback']}")
    print(
        f"Effective BW       : {gds['effective_bw_gb_s']} GB/s "
        f"(Peak P2P: {gds['peak_p2p_dma_gb_s']} GB/s, Penalty: {gds['bounce_penalty_pct']}%)"
    )
    print(f"CPU DRAM Traffic   : {gds['cpu_dram_traffic_gb']} GB")
    if gds["warning"]:
        print(f"WARNING            : {gds['warning']}")

    print("\n=== DeepSeek 3FS CRAQ / USRBIO Cluster Model ===")
    print(
        f"Stripe / CRAQ      : {threefs['stripe_width']} targets | "
        f"RF={threefs['craq_replication']} | ring_depth={threefs['ring_depth']}"
    )
    print(f"USRBIO Read BW     : {threefs['usrbio_read_gb_s']} GB/s")
    print(f"CRAQ Write BW      : {threefs['craq_write_gb_s']} GB/s")
    print(
        f"KVCache Chunk Read : {threefs['kvcache_chunk_read_us']} us "
        f"({threefs['kvcache_speedup_vs_posix']}x vs POSIX VFS)"
    )

    print(f"\n=== Checkpoint Save Comparison ({ckpt['checkpoint_size_gb']} GB HBM -> Storage) ===")
    print(f"3FS CRAQ+USRBIO    : {ckpt['threefs_usrbio_s']} s")
    print(f"Local NVMe GDS P2P : {ckpt['gds_cufile_p2p_s']} s")
    print(f"Selected Path      : {ckpt['selected_path_s']} s")
    print(f"POSIX Buffered     : {ckpt['posix_buffered_s']} s")
    print(f"JuiceFS FUSE       : {ckpt['juicefs_fuse_s']} s")
    print(f"Fastest Backend    : {ckpt['fastest_backend']}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        payload = run_benchmark(
            memory_type=args.memory_type,
            o_direct=args.o_direct,
            aligned=args.aligned,
            size_gb=args.size_gb,
            chunk_size_mib=args.chunk_mib,
            stripe_width=args.stripe_width,
            craq_replication=args.craq_replication,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_human_report(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
