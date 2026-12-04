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


def _mr(segs):
    return StudentConfig(arch="patch_transformer_mr", context_length=2048, horizon=64, patch_size=16,
                         segments=segs, d_model=32, n_layers=1, n_heads=2)  # fmt: skip


def test_multires_three_segments():
    m = Student(_mr([[1536, 64], [448, 16], [64, 4]])).eval()
    assert m.net.n_patches == 24 + 28 + 16
    x = torch.randn(2, 2048).cumsum(1) + 50
    x[0, :1800] = float("nan")
    q = m(x)
    assert q.shape == (2, 13, 64) and torch.isfinite(q).all() and (q.diff(dim=1) >= -1e-5).all()
    y = x.clone()
    y[1, -3:] += 5.0  # the last few steps reach the forecast
    assert not torch.allclose(m(x)[1], m(y)[1])


def test_multires_rejects_bad_segments():
    import pytest

    with pytest.raises(ValueError):
        Student(_mr([[1536, 64], [500, 16]]))


def test_multires_onnx_parity():
    from tinycast.export.onnx import export_onnx, parity_report

    m = Student(_mr([[1536, 64], [384, 16], [128, 8]])).eval()
    p = Path(tempfile.mkdtemp()) / "mr.onnx"
    export_onnx(m, p)
    assert parity_report(m, p, n=64)["p99_rel_diff"] < 1e-4


def test_output_segments():
    c = _cfg()
    c.out_segments = [[16, 4], [48, 16]]
    m = Student(c).eval()
    assert m.net.n_queries == 7 and len(m.net.heads) == 2
    q = m(torch.randn(2, 2048).cumsum(1) + 50)
    assert q.shape == (2, 13, 64) and torch.isfinite(q).all() and (q.diff(dim=1) >= -1e-5).all()


def test_single_resolution_keeps_old_checkpoints():
    import json

    import pytest

    from tinycast.config import StudentConfig, from_dict

    m = Student(_cfg())
    assert hasattr(m.net, "head") and not hasattr(m.net, "heads")
    runs = Path("results/study/stage_c22_longhist/runs.json")
    run = Path(json.loads(runs.read_text())["B_ms_2048"]) if runs.exists() else None
    if run is None or not (run / "best.pt").exists():
        pytest.skip("C22 checkpoint not on this machine (runs/ is not in git)")
    b = Student(from_dict(StudentConfig, json.loads((run / "student_config.json").read_text())))
    b.load_state_dict(
        torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    )  # strict: same keys
