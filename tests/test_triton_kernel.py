import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "system" / "triton"))

import fused_rmsnorm_rope as kernel_lab
from fused_rmsnorm_rope import (
    HARDWARE_PROFILES,
    apply_rope_ref,
    compute_rmsnorm_roofline,
    compute_rope_freqs,
    rmsnorm_ref,
)


def test_triton_jit_kernel_present_and_guarded():
    src = (ROOT / "system" / "triton" / "fused_rmsnorm_rope.py").read_text(encoding="utf-8")
    assert "@triton.jit" in src
    assert "try:\n    import triton" in src
    assert isinstance(kernel_lab.HAS_TRITON, bool)


def test_rmsnorm_ref_exact_values_and_scale_invariance():
    x = [[1.0, -1.0, 1.0, -1.0]]
    weight = [2.0, 0.5, 1.0, 3.0]
    out = rmsnorm_ref(x, weight, eps=0.0)
    assert out[0] == pytest.approx([2.0, -0.5, 1.0, -3.0], rel=1e-7)

    # Scale invariance for positive scalar k
    scaled = [[val * 7.5 for val in x[0]]]
    out_scaled = rmsnorm_ref(scaled, weight, eps=1e-12)
    assert out_scaled[0] == pytest.approx(out[0], rel=1e-6)


def test_rmsnorm_ref_unit_rms_conservation():
    rng = random.Random(123)
    hidden_dim = 256
    tokens = 8
    x = [[rng.uniform(-4.0, 4.0) for _ in range(hidden_dim)] for _ in range(tokens)]
    unit_weight = [1.0] * hidden_dim

    normed = rmsnorm_ref(x, unit_weight, eps=1e-9)
    for row in normed:
        rms = math.sqrt(sum(v * v for v in row) / hidden_dim)
        assert rms == pytest.approx(1.0, abs=1e-6)


def test_apply_rope_ref_rotation_and_l2_norm_conservation():
    # Orthogonal quarter-turn rotation: cos=0, sin=1 maps [x1, x2] -> [-x2, x1]
    out_rot = apply_rope_ref(
        [[3.0, 4.0]],
        cos=[[0.0]],
        sin=[[1.0]],
        head_dim=2,
    )
    assert out_rot[0] == pytest.approx([-4.0, 3.0], abs=1e-9)

    # Multi-head RoPE preserves per-head and full-vector L2 norm
    rng = random.Random(99)
    seq_len, hidden_dim, head_dim = 6, 128, 32
    x = [[rng.uniform(-3.0, 3.0) for _ in range(hidden_dim)] for _ in range(seq_len)]
    cos_t, sin_t = compute_rope_freqs(seq_len, head_dim)
    rotated = apply_rope_ref(x, cos_t, sin_t, head_dim=head_dim)

    # Position 0 is an identity rotation (cos=1, sin=0)
    assert rotated[0] == pytest.approx(x[0], abs=1e-9)

    for row_in, row_out in zip(x, rotated):
        norm_in = math.sqrt(sum(v * v for v in row_in))
        norm_out = math.sqrt(sum(v * v for v in row_out))
        assert norm_out == pytest.approx(norm_in, rel=1e-9)

        for head_idx in range(hidden_dim // head_dim):
            s = head_idx * head_dim
            e = s + head_dim
            head_in = math.sqrt(sum(v * v for v in row_in[s:e]))
            head_out = math.sqrt(sum(v * v for v in row_out[s:e]))
            assert head_out == pytest.approx(head_in, rel=1e-9)


def test_fused_rmsnorm_plus_rope_conservation():
    rng = random.Random(7)
    seq_len, hidden_dim, head_dim = 4, 64, 16
    x = [[rng.uniform(-2.0, 2.0) for _ in range(hidden_dim)] for _ in range(seq_len)]
    unit_weight = [1.0] * hidden_dim
    cos_t, sin_t = compute_rope_freqs(seq_len, head_dim)

    normed = rmsnorm_ref(x, unit_weight, eps=1e-9)
    rotated = apply_rope_ref(normed, cos_t, sin_t, head_dim=head_dim)

    expected_l2 = math.sqrt(hidden_dim)
    for row in rotated:
        assert math.sqrt(sum(v * v for v in row)) == pytest.approx(expected_l2, rel=1e-6)


@pytest.mark.parametrize("hardware", ["A100", "H100", "B200"])
@pytest.mark.parametrize("dtype_bytes", [1, 2, 4])
def test_roofline_memory_bandwidth_bound(hardware: str, dtype_bytes: int):
    batch_tokens = 2048
    hidden_dim = 4096
    report = compute_rmsnorm_roofline(batch_tokens, hidden_dim, dtype_bytes, hardware)

    assert report.total_flops == batch_tokens * (4 * hidden_dim + 2)
    assert report.fused_hbm_bytes == (2 * batch_tokens * hidden_dim + hidden_dim) * dtype_bytes
    assert report.unfused_hbm_bytes > report.fused_hbm_bytes
    assert report.arithmetic_intensity < report.ridge_point
    assert report.is_memory_bound is True
    assert report.bottleneck == "memory-bandwidth-bound"
    assert report.speedup_vs_unfused > 3.0


def test_roofline_hardware_bandwidth_ordering():
    assert set(HARDWARE_PROFILES) == {"A100", "H100", "B200"}
    a100 = compute_rmsnorm_roofline(4096, 4096, 2, "A100")
    h100 = compute_rmsnorm_roofline(4096, 4096, 2, "H100")
    b200 = compute_rmsnorm_roofline(4096, 4096, 2, "B200")

    assert b200.estimated_fused_us < h100.estimated_fused_us < a100.estimated_fused_us


def test_cli_json_output(capsys: pytest.CaptureFixture[str]):
    exit_code = kernel_lab.main(["--hidden-dim", "512", "--tokens", "64", "--dtype", "bf16"])
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["config"]["hidden_dim"] == 512
    assert payload["config"]["tokens"] == 64
    assert payload["config"]["dtype_bytes"] == 2
    assert payload["verification"]["status"] == "ok"
    for hw in ("A100", "H100", "B200"):
        assert payload["roofline"][hw]["is_memory_bound"] is True
