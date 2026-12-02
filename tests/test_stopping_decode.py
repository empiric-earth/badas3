"""A brake stays a brake: the display decode holds speed at zero instead of rolling the car backward."""
import numpy as np
import torch

from badas3 import integrate_forward, integrate_forward_stopping


def test_a_hard_brake_stops_and_never_reverses():
    T, dt, v0 = 64, 0.1, 5.0
    ctrl = torch.zeros(1, T, 2); ctrl[..., 0] = -5.0                      # constant deceleration, straight
    xy = integrate_forward_stopping(ctrl, torch.tensor([v0]), dt)[0]
    x = xy[:, 0].numpy()
    assert np.all(np.diff(x) >= -1e-6), "x must never decrease"
    assert abs(x[-1] - x[10]) < 1e-4 and 2.0 < x[-1] < 3.0, x[-1]          # stopped after about a second, then held
    plain = integrate_forward(ctrl, torch.tensor([v0]), dt)[0, :, 0].numpy()
    assert np.allclose(x[:8], plain[:8], atol=1e-5), "identical while the car is still moving"
    assert plain[-1] < -5.0, "the unclamped decode is the one that reverses"


def test_without_a_stop_the_two_decodes_agree():
    T, dt = 64, 0.1
    ctrl = torch.zeros(2, T, 2); ctrl[0, :, 0] = 1.0; ctrl[0, :, 1] = 0.05; ctrl[1, :, 0] = -0.5; ctrl[1, :, 1] = -0.02
    v0 = torch.tensor([6.0, 9.0])
    assert torch.allclose(integrate_forward_stopping(ctrl, v0, dt), integrate_forward(ctrl, v0, dt), atol=1e-4)


def test_futures_world_holds_a_stopping_candidate_at_the_stop():
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_overlay import synthetic_session
    s = synthetic_session(v=8.0, yaw_rate=0.0, kappa=0.0)
    s.trajectory_controls[:, 0, :, 0] = -6.0                              # mode 0 brakes hard everywhere
    fut, _ = s.futures_world(ema=0.0)
    psi = np.interp(s.anchor_t, s.trail_times, s.trail_heading)
    for i in range(0, fut.shape[0], 7):
        u = np.array([np.cos(psi[i]), np.sin(psi[i])])
        along = (fut[i, 0] - fut[i, 0, 0]) @ u
        assert np.all(np.diff(along) >= -1e-5), f"anchor {i}: the brake candidate rolled backward"
