"""RiskSmoother time constants in seconds: at the reference rate (BADAS-3.0's 8 Hz window rate, the default) the smoother
is the BADAS-3.0 one bit for bit; at another output rate (BADAS-3.1: 4 Hz) the per-step values come from the same time
constants, so the response in seconds is the same."""
import math

import numpy as np
import pytest

from badas3 import BADAS3Config
from badas3.smoothing import RiskSmoother


def reference_smooth(probs, cfg):
    """BADAS-3.0's smoother as shipped in 3.12.1 (badas3/smoothing.py before rates), written out."""
    c = {"enabled": True, "max_history": 10, "spike_threshold": 0.4, "spike_baseline": 0.3, "spike_dampening": 0.15,
         "alpha_rise": 0.7, "alpha_fall": 0.3, "alpha_normal": 0.2, "max_change": 0.2, **cfg}
    hist, out = [], []
    for i, p in enumerate(probs):
        p = float(p)
        if not c["enabled"] or not hist:
            s = p
        else:
            recent = [h[1] for h in hist[-min(3, len(hist)):]]
            avg = sum(recent) / len(recent)
            spike = (p - avg > c["spike_threshold"]) and (avg < c["spike_baseline"])
            base = avg + c["spike_dampening"] if spike else p
            prev = hist[-1][2]
            if base > prev and base > 0.5:
                a = c["alpha_rise"]
            elif prev > 0.5 and base < prev:
                a = c["alpha_fall"]
            else:
                a = c["alpha_normal"]
            s = a * base + (1 - a) * prev
            s = max(prev - c["max_change"], min(s, prev + c["max_change"]))
        hist.append((i, p, s))
        if len(hist) > c["max_history"]:
            hist.pop(0)
        out.append(s)
    return out


def _probs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    p = np.clip(np.cumsum(rng.normal(0, 0.08, n)) % 1.0, 0, 1)
    p[rng.integers(0, n, 20)] = 0.95                                   # isolated spikes
    return p


@pytest.mark.parametrize("cfg", [{}, BADAS3Config().risk_smoothing, {"enabled": False}, {"max_change": 0.05, "alpha_rise": 0.9}])
def test_badas30_default_is_bit_identical(cfg):
    p = _probs()
    ref = reference_smooth(p, cfg)
    for sm in (RiskSmoother(cfg), RiskSmoother(cfg, rate_hz=8.0)):
        assert [sm.smooth(i, x) for i, x in enumerate(p)] == ref         # exact float equality
        assert sm.lookback == 3


def test_badas30_session_rate_unchanged():
    from badas3.streaming import StreamingSession
    from test_badas31 import tiny_config
    from badas3 import BADAS3Model
    m = BADAS3Model(tiny_config()).eval()
    s = StreamingSession(m, m.config, device="cpu")
    assert s.risk_smoother.rate_hz == 8.0 and s.risk_smoother.alpha_normal == 0.2 and s.risk_smoother.max_change == 0.2


def test_time_constants_are_the_same_in_seconds():
    a, b = RiskSmoother(None), RiskSmoother(None, rate_hz=4.0)
    ta, tb = a.time_constants(), b.time_constants()
    for k in ("tau_rise_s", "tau_fall_s", "tau_normal_s", "max_change_per_s"):
        assert math.isclose(ta[k], tb[k], rel_tol=1e-12), k
    assert b.lookback == 2 and b.max_history == 5 and b.rate_hz == 4.0
    assert math.isclose(b.alpha_normal, 1 - 0.8 ** 2) and math.isclose(b.max_change, 0.4)


def test_step_response_matches_in_seconds():
    """A constant 0.3 after silence (the EMA regime, no clamp, no spike): the 4 Hz smoother equals the 8 Hz one sampled
    once both have seen the input for the same time (a 4 Hz step covers two 8 Hz steps)."""
    p8 = [0.0] * 4 + [0.3] * 40
    s8 = RiskSmoother({"spike_threshold": 1.0}, rate_hz=8.0)
    s4 = RiskSmoother({"spike_threshold": 1.0}, rate_hz=4.0)
    y8 = [s8.smooth(i, x) for i, x in enumerate(p8)]
    y4 = [s4.smooth(i, x) for i, x in enumerate(p8[::2])]
    assert np.allclose(y4[1:], y8[3::2], atol=1e-12)


def test_badas31_session_steps_at_its_output_rate():
    from badas3.streaming import StreamingSession
    from test_badas31 import tiny_config
    from badas3 import BADAS3Model, BADAS31Model
    m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).eval()
    s = StreamingSession(m, m.config, device="cpu", phases=1)
    assert s.risk_smoother.rate_hz == 4.0 and s.risk_smoother.lookback == 2
    s8 = StreamingSession(m, m.config, device="cpu")                       # the default: two instances, 8 Hz
    assert s8.risk_smoother.rate_hz == 8.0 and s8.risk_smoother.lookback == 3
