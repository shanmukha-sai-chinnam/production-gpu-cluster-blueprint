import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "system" / "triton"))

import fused_rmsnorm_rope as kernel_lab
from fused_rmsnorm_rope import (
    apply_rope_ref,
    compute_rope_freqs,
    fused_rmsnorm_rope_triton,
    fused_rmsnorm_triton,
    rmsnorm_ref,
)

try:
    import torch

    _HAS_TORCH = True
    _CUDA_AVAILABLE = bool(torch.cuda.is_available())
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False
    _CUDA_AVAILABLE = False


@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA GPU hardware not available")
def test_cuda_device_capability() -> None:
    assert _HAS_TORCH and torch is not None
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() >= 1

    major, minor = torch.cuda.get_device_capability(0)
    assert isinstance(major, int) and isinstance(minor, int)
    assert major >= 7

    probe = torch.ones((4, 4), device="cuda", dtype=torch.float32) * 2.0
    assert float(probe.sum().item()) == pytest.approx(32.0, rel=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_CUDA_AVAILABLE and kernel_lab.HAS_TRITON),
    reason="CUDA GPU and Triton are required for GPU kernel parity tests",
)
def test_triton_fused_rmsnorm_and_rope_parity() -> None:
    assert torch is not None
    torch.manual_seed(42)

    tokens, hidden_dim, head_dim = 8, 256, 64
    eps = 1e-6
    x_gpu = torch.randn((tokens, hidden_dim), device="cuda", dtype=torch.float32)
    w_gpu = torch.rand((hidden_dim,), device="cuda", dtype=torch.float32) + 0.5

    x_list = x_gpu.cpu().tolist()
    w_list = w_gpu.cpu().tolist()

    # 1. Fused RMSNorm Triton parity against pure-Python reference & torch.nn.functional.rms_norm
    triton_norm = fused_rmsnorm_triton(x_gpu, w_gpu, eps=eps)
    ref_norm = torch.tensor(
        rmsnorm_ref(x_list, w_list, eps=eps), device="cuda", dtype=torch.float32
    )
    assert torch.allclose(triton_norm, ref_norm, atol=1e-4, rtol=1e-4)

    if hasattr(torch.nn.functional, "rms_norm"):
        torch_norm = torch.nn.functional.rms_norm(
            x_gpu, (hidden_dim,), weight=w_gpu, eps=eps
        )
        assert torch.allclose(triton_norm, torch_norm, atol=1e-4, rtol=1e-4)

    # 2. Fused RMSNorm + RoPE Triton parity against pure-Python reference
    cos_list, sin_list = compute_rope_freqs(tokens, head_dim)
    cos_gpu = torch.tensor(cos_list, device="cuda", dtype=torch.float32)
    sin_gpu = torch.tensor(sin_list, device="cuda", dtype=torch.float32)

    triton_fused = fused_rmsnorm_rope_triton(
        x_gpu, w_gpu, cos_gpu, sin_gpu, head_dim=head_dim, eps=eps
    )
    ref_fused_list = apply_rope_ref(
        rmsnorm_ref(x_list, w_list, eps=eps),
        cos_list,
        sin_list,
        head_dim=head_dim,
    )
    ref_fused = torch.tensor(ref_fused_list, device="cuda", dtype=torch.float32)
    assert torch.allclose(triton_fused, ref_fused, atol=1e-4, rtol=1e-4)
