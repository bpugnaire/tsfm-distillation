import tempfile
from pathlib import Path

import torch

from tinycast.config import StudentConfig
from tinycast.models.student import Student


def _cfg():
    return StudentConfig(arch="patch_transformer_ms", context_length=2048, horizon=64, patch_size=16,
                         fine_len=512, coarse_patch=64, d_model=32, n_layers=1, n_heads=2)  # fmt: skip


def test_multiscale_tokens_and_output():
    m = Student(_cfg()).eval()
    assert m.net.n_coarse == 24 and m.net.n_fine == 32
    x = torch.randn(3, 2048).cumsum(1) + 50
    x[0, :1500] = float("nan")  # short history: coarse part missing
    q = m(x)
    assert q.shape == (3, 13, 64) and torch.isfinite(q).all()
    assert (q.diff(dim=1) >= -1e-5).all()


def test_multiscale_uses_old_history():
    torch.manual_seed(0)
    m = Student(_cfg()).eval()
    x = torch.randn(2, 2048).cumsum(1) + 50
    y = x.clone()
    y[:, :1000] += 30.0  # change only the old part
    assert not torch.allclose(m(x), m(y))


def test_multiscale_onnx_parity():
    from tinycast.export.onnx import export_onnx, parity_report

    m = Student(_cfg()).eval()
    p = Path(tempfile.mkdtemp()) / "ms.onnx"
    export_onnx(m, p)
    assert parity_report(m, p, n=64)["p99_rel_diff"] < 1e-4
