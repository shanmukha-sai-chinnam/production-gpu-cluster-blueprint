#!/usr/bin/env python3
"""Fused RMSNorm + RoPE Triton Kernel, Pure-Python Reference & Roofline Analyzer.

Implements:
1. Genuine ``@triton.jit`` fused RMSNorm and fused RMSNorm+RoPE GPU kernels
   guarded behind ``try: import triton`` so CPU-only environments still import
   and execute the reference math, Roofline model, and verification CLI.
2. Pure-Python ``math`` references (``rmsnorm_ref``, ``apply_rope_ref``,
   ``compute_rope_freqs``) with zero mandatory third-party runtime dependencies.
3. Exact HBM traffic & FLOPs Roofline analyzer (``compute_rmsnorm_roofline``)
   across NVIDIA A100, H100, and B200 hardware profiles.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


DTYPE_BYTES_MAP: dict[str, int] = {
    "fp8": 1,
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
}


@dataclass(frozen=True)
class HardwareRooflineProfile:
    """Accelerator compute and HBM bandwidth specifications for Roofline modeling."""

    name: str
    peak_fp16_tflops: float
    peak_fp32_tflops: float
    hbm_bandwidth_tb_s: float

    @property
    def ridge_point_fp16(self) -> float:
        """FP16/BF16 Tensor Core ridge point in FLOPs/byte."""
        return self.peak_fp16_tflops / self.hbm_bandwidth_tb_s

    @property
    def ridge_point_fp32(self) -> float:
        """FP32 SIMT ridge point in FLOPs/byte."""
        return self.peak_fp32_tflops / self.hbm_bandwidth_tb_s


HARDWARE_PROFILES: dict[str, HardwareRooflineProfile] = {
    "A100": HardwareRooflineProfile(
        name="NVIDIA A100-SXM4-80GB",
        peak_fp16_tflops=312.0,
        peak_fp32_tflops=19.5,
        hbm_bandwidth_tb_s=2.039,
    ),
    "H100": HardwareRooflineProfile(
        name="NVIDIA H100-SXM5-80GB",
        peak_fp16_tflops=989.0,
        peak_fp32_tflops=67.0,
        hbm_bandwidth_tb_s=3.35,
    ),
    "B200": HardwareRooflineProfile(
        name="NVIDIA B200-SXM-192GB",
        peak_fp16_tflops=2250.0,
        peak_fp32_tflops=90.0,
        hbm_bandwidth_tb_s=8.0,
    ),
}

_HARDWARE_ALIASES: dict[str, str] = {
    "A100": "A100",
    "NVIDIA A100-SXM4-80GB": "A100",
    "H100": "H100",
    "NVIDIA H100-SXM5-80GB": "H100",
    "B200": "B200",
    "NVIDIA B200-SXM-192GB": "B200",
}


@dataclass(frozen=True)
class RooflineAnalysis:
    """Roofline performance breakdown for fused vs unfused eager RMSNorm."""

    hardware: str
    hardware_key: str
    batch_tokens: int
    hidden_dim: int
    dtype_bytes: int
    total_flops: int
    fused_hbm_bytes: int
    unfused_hbm_bytes: int
    arithmetic_intensity: float
    unfused_arithmetic_intensity: float
    ridge_point: float
    ridge_point_fp32: float
    hbm_bandwidth_tb_s: float
    is_memory_bound: bool
    bottleneck: str
    speedup_vs_unfused: float
    hbm_traffic_reduction_pct: float
    estimated_fused_us: float
    estimated_unfused_us: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


if HAS_TRITON:

    @triton.jit
    def fused_rmsnorm_kernel(
        x_ptr,
        weight_ptr,
        out_ptr,
        stride_x_row,
        stride_out_row,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        """Single-pass fused RMSNorm Triton kernel: 1 HBM read + 1 HBM write per token."""
        row_idx = tl.program_id(0)
        x_row_ptr = x_ptr + row_idx * stride_x_row
        out_row_ptr = out_ptr + row_idx * stride_out_row

        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / n_cols
        rrms = tl.rsqrt(mean_sq + eps)
        y = x * rrms * w

        tl.store(out_row_ptr + cols, y, mask=mask)

    @triton.jit
    def fused_rmsnorm_rope_kernel(
        x_ptr,
        weight_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        stride_x_row,
        stride_out_row,
        stride_cos_row,
        n_cols,
        head_dim: tl.constexpr,
        eps,
        BLOCK_HALF: tl.constexpr,
    ) -> None:
        """Fused RMSNorm + NeoX-style half-split RoPE kernel with zero HBM intermediates."""
        row_idx = tl.program_id(0)
        x_row_ptr = x_ptr + row_idx * stride_x_row
        out_row_ptr = out_ptr + row_idx * stride_out_row

        half_hd: tl.constexpr = head_dim // 2
        half_idx = tl.arange(0, BLOCK_HALF)
        mask = half_idx < (n_cols // 2)

        head_id = half_idx // half_hd
        dim_in_half = half_idx % half_hd
        col1 = head_id * head_dim + dim_in_half
        col2 = col1 + half_hd

        x1 = tl.load(x_row_ptr + col1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_row_ptr + col2, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(weight_ptr + col1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(weight_ptr + col2, mask=mask, other=0.0).to(tl.float32)

        mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / n_cols
        rrms = tl.rsqrt(mean_sq + eps)
        n1 = x1 * rrms * w1
        n2 = x2 * rrms * w2

        cos_val = tl.load(
            cos_ptr + row_idx * stride_cos_row + dim_in_half, mask=mask, other=1.0
        ).to(tl.float32)
        sin_val = tl.load(
            sin_ptr + row_idx * stride_cos_row + dim_in_half, mask=mask, other=0.0
        ).to(tl.float32)

        o1 = n1 * cos_val - n2 * sin_val
        o2 = n2 * cos_val + n1 * sin_val

        tl.store(out_row_ptr + col1, o1, mask=mask)
        tl.store(out_row_ptr + col2, o2, mask=mask)


def fused_rmsnorm_triton(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    """Launch the Triton fused RMSNorm kernel on a 2D CUDA tensor."""
    if not (HAS_TRITON and HAS_TORCH):
        raise RuntimeError("Triton and PyTorch with CUDA are required to launch GPU kernels.")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor (tokens, hidden_dim), got shape {tuple(x.shape)}")
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    block_size = triton.next_power_of_2(n_cols)
    fused_rmsnorm_kernel[(n_rows,)](
        x,
        weight,
        out,
        x.stride(0),
        out.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
    )
    return out


def fused_rmsnorm_rope_triton(
    x: Any,
    weight: Any,
    cos: Any,
    sin: Any,
    head_dim: int = 128,
    eps: float = 1e-6,
) -> Any:
    """Launch the Triton fused RMSNorm + RoPE kernel on a 2D CUDA tensor."""
    if not (HAS_TRITON and HAS_TORCH):
        raise RuntimeError("Triton and PyTorch with CUDA are required to launch GPU kernels.")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor (tokens, hidden_dim), got shape {tuple(x.shape)}")
    n_rows, n_cols = x.shape
    if head_dim <= 0 or head_dim % 2 != 0 or n_cols % head_dim != 0:
        raise ValueError(f"hidden_dim ({n_cols}) must be divisible by even head_dim ({head_dim})")
    out = torch.empty_like(x)
    block_half = triton.next_power_of_2(n_cols // 2)
    fused_rmsnorm_rope_kernel[(n_rows,)](
        x,
        weight,
        cos,
        sin,
        out,
        x.stride(0),
        out.stride(0),
        cos.stride(0),
        n_cols,
        head_dim=head_dim,
        eps=eps,
        BLOCK_HALF=block_half,
    )
    return out


def rmsnorm_ref(
    x: Sequence[Sequence[float]],
    weight: Sequence[float],
    eps: float = 1e-6,
) -> list[list[float]]:
    """Compute exact pure-Python RMSNorm over a 2D ``[tokens, hidden_dim]`` matrix."""
    if not x:
        return []
    hidden_dim = len(weight)
    if hidden_dim == 0:
        raise ValueError("weight must not be empty")

    output: list[list[float]] = []
    for row in x:
        if len(row) != hidden_dim:
            raise ValueError(f"Row width {len(row)} does not match weight length {hidden_dim}")
        mean_sq = sum(val * val for val in row) / hidden_dim
        inv_rms = 1.0 / math.sqrt(mean_sq + eps)
        output.append([val * inv_rms * w for val, w in zip(row, weight)])
    return output


def compute_rope_freqs(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
) -> tuple[list[list[float]], list[list[float]]]:
    """Generate pure-Python ``(cos, sin)`` RoPE frequency tables of shape ``(seq_len, head_dim // 2)``."""
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")

    half = head_dim // 2
    inv_freqs = [1.0 / (base ** ((2 * idx) / head_dim)) for idx in range(half)]
    cos_table: list[list[float]] = []
    sin_table: list[list[float]] = []
    for pos in range(seq_len):
        angles = [pos * inv_freq for inv_freq in inv_freqs]
        cos_table.append([math.cos(angle) for angle in angles])
        sin_table.append([math.sin(angle) for angle in angles])
    return cos_table, sin_table


def apply_rope_ref(
    x: Sequence[Sequence[float]],
    cos: Sequence[Sequence[float]],
    sin: Sequence[Sequence[float]],
    head_dim: int | None = None,
) -> list[list[float]]:
    """Apply pure-Python NeoX/Llama half-split Rotary Position Embedding (RoPE)."""
    if not x:
        return []
    if len(cos) != len(x) or len(sin) != len(x):
        raise ValueError("cos and sin must match the token count of x")

    cos_width = len(cos[0])
    if cos_width == 0:
        raise ValueError("cos/sin width must be positive")
    resolved_head_dim = cos_width * 2 if head_dim is None else head_dim
    if resolved_head_dim <= 0 or resolved_head_dim % 2 != 0:
        raise ValueError("head_dim must be a positive even integer")

    half = resolved_head_dim // 2
    hidden_dim = len(x[0])
    if hidden_dim % resolved_head_dim != 0:
        raise ValueError(
            f"hidden_dim ({hidden_dim}) must be divisible by head_dim ({resolved_head_dim})"
        )
    num_heads = hidden_dim // resolved_head_dim

    output: list[list[float]] = []
    for token_idx, row in enumerate(x):
        if len(row) != hidden_dim:
            raise ValueError("All rows in x must share the same hidden_dim")
        c_row = cos[token_idx]
        s_row = sin[token_idx]
        if len(c_row) != half or len(s_row) != half:
            raise ValueError(f"Expected cos/sin width {half}, got {len(c_row)}/{len(s_row)}")

        rotated = [0.0] * hidden_dim
        for head in range(num_heads):
            offset = head * resolved_head_dim
            for idx in range(half):
                x1 = row[offset + idx]
                x2 = row[offset + half + idx]
                c = c_row[idx]
                s = s_row[idx]
                rotated[offset + idx] = x1 * c - x2 * s
                rotated[offset + half + idx] = x2 * c + x1 * s
        output.append(rotated)
    return output


def _resolve_hardware_profile(hardware: str) -> tuple[str, HardwareRooflineProfile]:
    normalized = hardware.strip().upper()
    for alias, canonical_key in _HARDWARE_ALIASES.items():
        if alias.upper() == normalized:
            return canonical_key, HARDWARE_PROFILES[canonical_key]
    supported = ", ".join(sorted(HARDWARE_PROFILES))
    raise ValueError(f"Unsupported hardware '{hardware}'. Choose from: {supported}")


def compute_rmsnorm_roofline(
    batch_tokens: int,
    hidden_dim: int,
    dtype_bytes: int,
    hardware: str = "H100",
) -> RooflineAnalysis:
    """Calculate exact HBM traffic, FLOPs, arithmetic intensity, and Roofline speedup.

    Fused Triton RMSNorm performs 1 read of ``x``, 1 read of ``weight``, and 1 write
    of ``out``: ``(2 * N * D + D) * dtype_bytes``.
    Unfused eager PyTorch materializes intermediate tensors across 5 kernel launches
    (``x*x``, ``mean``, ``rsqrt``, ``x*rrms``, ``normed*weight``):
    ``(7 * N * D + 4 * N + D) * dtype_bytes``.
    """
    if batch_tokens <= 0 or hidden_dim <= 0 or dtype_bytes <= 0:
        raise ValueError("batch_tokens, hidden_dim, and dtype_bytes must be positive integers")

    hw_key, profile = _resolve_hardware_profile(hardware)

    flops_per_token = 4 * hidden_dim + 2
    total_flops = batch_tokens * flops_per_token

    fused_hbm_bytes = (2 * batch_tokens * hidden_dim + hidden_dim) * dtype_bytes
    unfused_hbm_bytes = (
        7 * batch_tokens * hidden_dim + 4 * batch_tokens + hidden_dim
    ) * dtype_bytes

    arithmetic_intensity = total_flops / fused_hbm_bytes
    unfused_ai = total_flops / unfused_hbm_bytes

    ridge_fp16 = profile.ridge_point_fp16
    ridge_fp32 = profile.ridge_point_fp32
    is_memory_bound = arithmetic_intensity < ridge_fp16
    bottleneck = "memory-bandwidth-bound" if is_memory_bound else "compute-bound"

    hbm_bw_bps = profile.hbm_bandwidth_tb_s * 1e12
    peak_flops_s = (
        profile.peak_fp32_tflops if dtype_bytes >= 4 else profile.peak_fp16_tflops
    ) * 1e12

    attainable_fused = min(peak_flops_s, arithmetic_intensity * hbm_bw_bps)
    attainable_unfused = min(peak_flops_s, unfused_ai * hbm_bw_bps)
    estimated_fused_us = (total_flops / attainable_fused) * 1e6
    estimated_unfused_us = (total_flops / attainable_unfused) * 1e6

    speedup_vs_unfused = estimated_unfused_us / estimated_fused_us
    hbm_traffic_reduction_pct = (1.0 - (fused_hbm_bytes / unfused_hbm_bytes)) * 100.0

    return RooflineAnalysis(
        hardware=profile.name,
        hardware_key=hw_key,
        batch_tokens=batch_tokens,
        hidden_dim=hidden_dim,
        dtype_bytes=dtype_bytes,
        total_flops=total_flops,
        fused_hbm_bytes=fused_hbm_bytes,
        unfused_hbm_bytes=unfused_hbm_bytes,
        arithmetic_intensity=round(arithmetic_intensity, 6),
        unfused_arithmetic_intensity=round(unfused_ai, 6),
        ridge_point=round(ridge_fp16, 2),
        ridge_point_fp32=round(ridge_fp32, 2),
        hbm_bandwidth_tb_s=profile.hbm_bandwidth_tb_s,
        is_memory_bound=is_memory_bound,
        bottleneck=bottleneck,
        speedup_vs_unfused=round(speedup_vs_unfused, 4),
        hbm_traffic_reduction_pct=round(hbm_traffic_reduction_pct, 2),
        estimated_fused_us=round(estimated_fused_us, 4),
        estimated_unfused_us=round(estimated_unfused_us, 4),
    )


def run_numerical_parity(
    tokens: int,
    hidden_dim: int,
    head_dim: int = 128,
    eps: float = 1e-6,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify RMSNorm unit-RMS conservation, RoPE L2-norm conservation, and optional Triton parity."""
    sample_tokens = min(tokens, 16)
    resolved_head_dim = head_dim if hidden_dim % head_dim == 0 else hidden_dim
    if resolved_head_dim % 2 != 0:
        raise ValueError("hidden_dim must be even when not divisible by head_dim")

    rng = random.Random(seed)
    x = [[rng.uniform(-2.0, 2.0) for _ in range(hidden_dim)] for _ in range(sample_tokens)]
    unit_weight = [1.0] * hidden_dim
    rand_weight = [rng.uniform(0.5, 1.5) for _ in range(hidden_dim)]

    norm_unit = rmsnorm_ref(x, unit_weight, eps=eps)
    max_rms_deviation = max(
        abs(math.sqrt(sum(v * v for v in row) / hidden_dim) - 1.0) for row in norm_unit
    )

    normed = rmsnorm_ref(x, rand_weight, eps=eps)
    cos_t, sin_t = compute_rope_freqs(sample_tokens, resolved_head_dim)
    rotated = apply_rope_ref(normed, cos_t, sin_t, head_dim=resolved_head_dim)

    max_rope_norm_error = max(
        abs(
            math.sqrt(sum(v * v for v in before))
            - math.sqrt(sum(v * v for v in after))
        )
        for before, after in zip(normed, rotated)
    )

    result: dict[str, Any] = {
        "sample_tokens": sample_tokens,
        "hidden_dim": hidden_dim,
        "head_dim": resolved_head_dim,
        "max_rms_deviation": max_rms_deviation,
        "max_rope_l2_norm_error": max_rope_norm_error,
        "triton_cuda_parity_checked": False,
        "status": "ok" if max_rms_deviation < 1e-4 and max_rope_norm_error < 1e-9 else "fail",
    }

    if HAS_TRITON and HAS_TORCH and torch.cuda.is_available():
        x_gpu = torch.tensor(x, device="cuda", dtype=torch.float32)
        w_gpu = torch.tensor(rand_weight, device="cuda", dtype=torch.float32)
        c_gpu = torch.tensor(cos_t, device="cuda", dtype=torch.float32)
        s_gpu = torch.tensor(sin_t, device="cuda", dtype=torch.float32)

        triton_rms = fused_rmsnorm_triton(x_gpu, w_gpu, eps=eps).cpu().tolist()
        triton_fused = (
            fused_rmsnorm_rope_triton(
                x_gpu, w_gpu, c_gpu, s_gpu, head_dim=resolved_head_dim, eps=eps
            )
            .cpu()
            .tolist()
        )
        max_triton_rms_diff = max(
            abs(a - b)
            for row_a, row_b in zip(triton_rms, normed)
            for a, b in zip(row_a, row_b)
        )
        max_triton_fused_diff = max(
            abs(a - b)
            for row_a, row_b in zip(triton_fused, rotated)
            for a, b in zip(row_a, row_b)
        )
        result["triton_cuda_parity_checked"] = True
        result["max_triton_rmsnorm_diff"] = max_triton_rms_diff
        result["max_triton_fused_diff"] = max_triton_fused_diff
        if max_triton_rms_diff >= 1e-4 or max_triton_fused_diff >= 1e-4:
            result["status"] = "fail"

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fused RMSNorm + RoPE Triton Kernel & Roofline Analyzer"
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=4096,
        help="Model hidden dimension (default: 4096).",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=2048,
        help="Batch * sequence token count (default: 2048).",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(DTYPE_BYTES_MAP),
        default="bf16",
        help="Activation/weight precision (default: bf16).",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        default=128,
        help="Attention head dimension for RoPE verification (default: 128).",
    )
    parser.add_argument(
        "--hardware",
        default="all",
        help="Target hardware profile (A100, H100, B200, or all; default: all).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dtype_bytes = DTYPE_BYTES_MAP[args.dtype]

    hw_keys = (
        ["A100", "H100", "B200"]
        if args.hardware.strip().lower() == "all"
        else [args.hardware]
    )
    roofline = {
        key: compute_rmsnorm_roofline(
            batch_tokens=args.tokens,
            hidden_dim=args.hidden_dim,
            dtype_bytes=dtype_bytes,
            hardware=key,
        ).to_dict()
        for key in hw_keys
    }
    verification = run_numerical_parity(
        tokens=args.tokens,
        hidden_dim=args.hidden_dim,
        head_dim=args.head_dim,
    )

    payload = {
        "config": {
            "tokens": args.tokens,
            "hidden_dim": args.hidden_dim,
            "head_dim": args.head_dim,
            "dtype": args.dtype,
            "dtype_bytes": dtype_bytes,
            "has_triton": HAS_TRITON,
            "has_torch": HAS_TORCH,
        },
        "roofline": roofline,
        "verification": verification,
    }
    print(json.dumps(payload, indent=2))
    return 0 if verification["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
