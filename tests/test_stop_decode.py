"""The stopping decode (3.10.0): the output trajectory holds the speed at zero once a candidate brakes to a stop, the
vectorised form equals the step-by-step recursion, nothing changes for a candidate that never stops, and the selector
still ranks on the unclamped decode, so every pick is the same as in 3.9.0."""
import torch
import torch.nn as nn

from badas3.modeling_badas3 import _integrate_forward_stopping_loop, integrate_forward, integrate_forward_stopping
from test_selector import SELECTOR, _tiny


def _controls(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, 64, generator=g, dtype=torch.float64) * 2 + torch.randn(n, 1, generator=g, dtype=torch.float64) * 2 - 1
    kappa = torch.randn(n, 64, generator=g, dtype=torch.float64) * 0.02
    return torch.stack([a, kappa], -1), torch.rand(n, generator=g, dtype=torch.float64) * 20


def test_vectorised_equals_recursion():
    for seed in range(5):
        c, v = _controls(seed=seed)
        assert torch.allclose(integrate_forward_stopping(c, v, 0.1), _integrate_forward_stopping_loop(c, v, 0.1), atol=1e-9)


def test_never_stopping_candidate_is_unchanged():
    c = torch.stack([torch.full((3, 64), 0.3), torch.full((3, 64), 0.01)], -1)
    v = torch.tensor([2.0, 8.0, 15.0])
    assert torch.allclose(integrate_forward_stopping(c, v, 0.1), integrate_forward(c, v, 0.1))


def test_stopped_candidate_stays_put():
    c = torch.stack([torch.full((1, 64), -3.0), torch.zeros(1, 64)], -1)       # 5 m/s, braking at 3 m/s^2: stopped by 1.7 s
    xy = integrate_forward_stopping(c, torch.tensor([5.0]), 0.1)[0]
    assert torch.all(xy[1:, 0] >= xy[:-1, 0])                                   # never moves backward
    assert torch.equal(xy[20:], xy[19:20].expand(44, 2))                        # parked after the stop
    assert integrate_forward(c, torch.tensor([5.0]), 0.1)[0, -1, 0] < 0         # the unclamped decode rolls back past the origin


def test_selector_picks_unchanged():
    torch.manual_seed(0)
    m, cfg = _tiny(SELECTOR)
    with torch.no_grad():
        for mem in m.trajectory_head.selector.members:
            nn.init.normal_(mem.logit_head.weight, std=1.0)
        h = m.heads(m.encode(torch.randn(2, 3, cfg.num_frames, cfg.image_size, cfg.image_size)), None)
        h["trajectory_controls"][..., 0] -= 4.0                                   # make the candidates brake through zero
        v, _ = m.select_speed(h, "head", None)
        xy_s, l_s = m.rank_modes(h, v)
        xy_u, l_u = m.rank_modes(h, v, stop=False)
    assert torch.equal(l_s, l_u)
    assert not torch.allclose(xy_s, xy_u)
