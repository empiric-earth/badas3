"""Parity of badas3.training.targets and losses against the reference repository (CPU).

    BADAS3_TEST_TARGETS_REF=/path/to/reference/src python -m pytest tests/test_training_targets.py -v

Skips when the reference checkout is absent.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
REF = os.environ.get("BADAS3_TEST_TARGETS_REF", "")
if REF:
    sys.path.insert(0, REF)

from badas3.training import targets as T                                                    # noqa: E402
from badas3.training.losses import anchored_multimodal_loss                                 # noqa: E402

ref = pytest.importorskip("badas_autonomy.core.data.representations", reason="reference implementation not available")


def _poses(seed: int):
    rng = np.random.default_rng(seed)
    t = np.concatenate([T.HIST_T, T.FUT_T])
    v = rng.uniform(2, 15)
    omega = rng.uniform(-0.1, 0.1)
    psi = omega * t + 0.01 * np.cumsum(rng.standard_normal(len(t)))
    x = np.cumsum(v * 0.1 * np.cos(psi)) + rng.normal(0, 0.01, len(t))
    y = np.cumsum(v * 0.1 * np.sin(psi)) + rng.normal(0, 0.01, len(t))
    z = 0.02 * t
    roll, pitch = 0.01 * rng.standard_normal(len(t)), 0.02 * rng.standard_normal(len(t))
    cr, sr, cp, sp, cy, sy = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2), np.cos(psi / 2), np.sin(psi / 2)
    q = np.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy], 1)
    P = np.concatenate([np.stack([x, y, z], 1), q], 1)
    P = T.to_oldest_frame(P)
    return P[:20], P[20:]


@pytest.mark.parametrize("seed", range(5))
def test_representations_match_reference(seed):
    present, future = _poses(seed)
    assert np.allclose(T.repr_B_agent_xy(present, future), ref.repr_B_agent_xy(present, future), atol=1e-5)
    assert np.allclose(T.repr_G_se3(present, future), ref.repr_G_se3(present, future), atol=1e-5)
    assert np.allclose(T.repr_Es_unicycle_smooth(present, future), ref.repr_Es_unicycle_smooth(present, future), atol=1e-4)
    tg = T.build_trajectory_targets(present, future)
    assert np.allclose(tg["target_ak"], ref.transform(present, future, "Es")[20:84], atol=1e-4)
    assert abs(float(tg["v0"]) - float(np.linalg.norm(present[-1, :2] - present[-2, :2]) / 0.1)) < 1e-5


def test_anchored_loss_matches_reference():
    anchored = pytest.importorskip("badas_autonomy.core.models.heads.anchored", reason="reference implementation not available")
    g = torch.Generator().manual_seed(0)
    B, K, Tn = 3, 6, 64
    logits = torch.randn(B, K, generator=g)
    trajs = torch.randn(B, K, Tn, 2, generator=g) * torch.tensor([0.5, 0.05])
    gt_xy = torch.cumsum(torch.randn(B, Tn, 2, generator=g), 1)
    v0 = torch.rand(B, generator=g) * 10
    w = torch.ones(B, Tn)
    ours, _ = anchored_multimodal_loss(logits, trajs, gt_xy, v0, 0.1, 0.5, w, 1.0)
    theirs, _ = anchored.anchored_multimodal_loss(logits, trajs, None, cls_weight=0.5, weight=w, gt_xy=gt_xy, v0=v0,
                                                  rep="Es", huber_beta=1.0)
    assert torch.allclose(ours, theirs, atol=1e-5)


def test_integrators_match_shipped_model():
    from badas3 import modeling_badas3 as M
    from badas3.training import losses as L
    g = torch.Generator().manual_seed(1)
    ctl = torch.randn(4, 64, 2, generator=g) * torch.tensor([0.5, 0.05])
    v0 = torch.rand(4, generator=g) * 12
    assert torch.allclose(L.integrate_forward(ctl, v0, 0.1), M.integrate_forward(ctl, v0, 0.1), atol=1e-4)
    a = torch.randn(4, 19, generator=g) * 0.5; k = torch.randn(4, 19, generator=g) * 0.05
    xy, vs = L.integrate_backward(a, k, v0, 0.1)
    xy_m, vs_m = M.integrate_backward(a, k, v0, 0.1)
    assert torch.allclose(xy, xy_m, atol=1e-5) and torch.allclose(vs, vs_m, atol=1e-5)
    a.requires_grad_(True)
    L.integrate_backward(a, k, v0, 0.1)[0].sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
