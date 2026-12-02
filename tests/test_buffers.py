# tests/test_buffers.py
"""The pose polynomial basis and the speed factor must survive save_pretrained -> from_pretrained.
Under transformers 5 non-persistent buffers are materialised uninitialised; this test builds a tiny random
model, round-trips it through disk, and checks both values. CPU, no weights needed."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from badas3 import BADAS3Config, BADAS3Model


def _tiny():
    c = BADAS3Config()
    c.backbone = dict(c.backbone, num_hidden_layers=1)
    return BADAS3Model(c).eval()


def test_pose_basis_and_speed_factor_survive_roundtrip(tmp_path):
    m = _tiny()
    m.save_pretrained(tmp_path)
    r = BADAS3Model.from_pretrained(tmp_path).eval()
    pooled = torch.randn(2, r.config.num_pooled_tokens, r.config.feature_dim)
    with torch.no_grad():
        c = r.pose_head(pooled)
    assert torch.isfinite(c).all() and c.abs().max() < 1e3, "pose controls exploded: basis not initialised"
    assert float(r.speed_factor) == 1.0
    r.set_speed_factor(1.25)
    assert abs(float(r.speed_factor) - 1.25) < 1e-6


def test_pose_basis_values():
    m = _tiny()
    steps = m.config.pose["steps"]
    b = m.pose_head.basis(torch.float32, torch.device("cpu"))
    assert b.shape == (2, steps)
    assert torch.allclose(b[0], torch.ones(steps)) and torch.allclose(b[1], torch.linspace(-1, 1, steps))
