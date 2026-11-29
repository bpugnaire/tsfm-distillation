import torch

from tinycast.config import StudentConfig
from tinycast.models.student import Student


def _cfg(**kw):
    return StudentConfig(arch="patch_transformer_mt", context_length=128, horizon=32, patch_size=16, d_model=32,
                         n_layers=1, n_heads=2, out_patch_size=16, **kw)  # fmt: skip


def test_recent_path_starts_as_identity():
    torch.manual_seed(0)
    a = Student(_cfg())
    torch.manual_seed(0)
    b = Student(_cfg(recent=32))
    b.load_state_dict(a.state_dict(), strict=False)  # same weights except the new (zero) layer
    x = torch.randn(4, 128) * 5 + 50
    a.eval(), b.eval()
    assert torch.allclose(a(x), b(x), atol=1e-6)


def test_recent_path_keeps_quantiles_ordered():
    m = Student(_cfg(recent=32))
    torch.nn.init.normal_(m.net.recent.weight, std=1.0)
    x = torch.randn(8, 128).cumsum(1)
    x[0, -10:] = float("nan")  # missing recent values must not break anything
    q = m.eval()(x)
    assert torch.isfinite(q).all()
    assert (q.diff(dim=1) >= -1e-5).all()
