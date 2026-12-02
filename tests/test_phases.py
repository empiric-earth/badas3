"""BADAS-3.1 at 8 Hz: two one-frame-offset stream instances (`stream.phases` = 2) interleaved by StreamingSession.

  * a push returns a StreamState on every frame from the 16th on (8 Hz), instance 0 on the even offsets and instance 1
    on the odd ones; one phase keeps one output every second frame (4 Hz);
  * every instance's outputs are bit-identical to a one-phase session fed the same frames from that instance's offset
    on (the instances share the weights and the frame ring, nothing else);
  * the risk smoother and the alert rule run once on the interleaved outputs (8 Hz: the configured values as they are);
    MotionStream is fed by instance 0 only (2 Hz, as validated);
  * the loader accepts phases 2 for BADAS-3.1 (each instance is the same architecture) and the session follows it.
Tiny random model, CPU, fp32 (tests/test_badas31.py)."""
import copy
import json

import numpy as np
import pytest
import torch

from badas3 import BADAS3Model, BADAS31Model
from badas3.streaming import StreamingSession
from test_badas31 import tiny_config

FIELDS = ("tokens", "pooled_tokens", "trajectory_logits", "trajectory_base_logits", "trajectory_controls",
          "trajectory_xy", "pose_controls", "pose_xy", "speed_head_mps", "speed_mps", "risk_logit", "risk_prob")


@pytest.fixture(scope="module")
def base():
    torch.manual_seed(0)
    return BADAS3Model(tiny_config()).eval()


@pytest.fixture(scope="module")
def model(base):
    return BADAS31Model.from_badas3(copy.deepcopy(base), active=2).eval()


def _frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (48, 80, 3), dtype=np.uint8) for _ in range(n)]


def _run(session, frames, t0=0):
    return [session.push_frame(f, (t0 + i) / 8.0) for i, f in enumerate(frames)]


def _same(a, b):
    for k in FIELDS:
        x, y = getattr(a, k), getattr(b, k)
        if x is None or y is None:
            assert x is None and y is None, k
        else:
            assert torch.equal(x, y), k


def test_two_phases_give_8hz_interleaved_outputs(model):
    frames = _frames(30)
    two = StreamingSession(model, model.config, device="cpu", phases=2)
    one = StreamingSession(model, model.config, device="cpu", phases=1)
    s2, s1 = _run(two, frames), _run(one, frames)
    out2 = [i for i, s in enumerate(s2) if s is not None]
    out1 = [i for i, s in enumerate(s1) if s is not None]
    assert out2 == list(range(15, 30))                               # every frame from the 16th: 8 Hz
    assert out1 == list(range(15, 30, 2))                            # every second frame: 4 Hz
    assert [s2[i].phase for i in out2] == [k % 2 for k in range(len(out2))]
    assert [s2[i].tick for i in out2] == list(range(len(out2)))      # one tick index over the interleaved stream
    assert np.allclose(np.diff([s2[i].time for i in out2]), 1 / 8.0)
    assert len(two.streamers) == 2 and two.streamer is two.streamers[0] and two.streamers[0] is not two.streamers[1]
    assert len(one.streamers) == 1 and all(s1[i].phase == 0 for i in out1)


def test_each_instance_is_bit_identical_to_a_single_instance(model):
    """Instance p of the 8 Hz system = a one-phase session that starts p frames later, output for output, every field."""
    frames = _frames(31, seed=3)
    s2 = _run(StreamingSession(model, model.config, device="cpu", phases=2), frames)
    for p in (0, 1):
        ref = [s for s in _run(StreamingSession(model, model.config, device="cpu", phases=1), frames[p:], t0=p)
               if s is not None]
        got = [s for s in s2 if s is not None and s.phase == p]
        assert len(got) == len(ref) > 3
        for g, r in zip(got, ref):
            assert g.time == r.time
            _same(g.output, r.output)


def test_smoother_and_alert_run_on_the_interleaved_stream(model):
    two = StreamingSession(model, model.config, device="cpu", phases=2)
    one = StreamingSession(model, model.config, device="cpu", phases=1)
    assert two.risk_smoother.rate_hz == 8.0 and one.risk_smoother.rate_hz == 4.0
    ref = StreamingSession(model, model.config, device="cpu").risk_smoother.__class__(model.config.risk_smoothing)
    assert two.risk_smoother.alpha_rise == ref.alpha_rise and two.risk_smoother.max_change == ref.max_change
    tc2, tc1 = two.risk_smoother.time_constants(), one.risk_smoother.time_constants()
    for k in ("tau_rise_s", "tau_fall_s", "tau_normal_s", "max_change_per_s"):    # the same response in seconds
        assert tc2[k] == pytest.approx(tc1[k])
    states = [s for s in _run(two, _frames(26, seed=5)) if s is not None]
    sm = ref                                                          # one smoother over the interleaved raw risks
    expect = [sm.smooth(k, float(s.output.risk_prob[0])) for k, s in enumerate(states)]
    assert [s.risk_smoothed for s in states] == expect
    thr = model.release.risk.threshold
    assert [s.risk_alert for s in states] == [float(s.output.risk_prob[0]) > thr for s in states]   # 3.1: sustain_k 1


class _EgoStub:
    """Records what the session feeds the long-horizon ego."""
    def __init__(self):
        self.pushed, self.fences, self.resets = [], 0, 0

    def push(self, tokens, t=None, after=None):
        self.pushed.append((float(t), tokens.data_ptr()))

    def fence(self):
        self.fences += 1

    def reset(self):
        self.resets += 1


def test_motionstream_is_fed_by_instance_zero_only(model):
    s = StreamingSession(model, model.config, device="cpu", phases=2, long_ego=False)
    s.long_ego = ego = _EgoStub()
    states = [x for x in _run(s, _frames(28, seed=7)) if x is not None]
    lead = [x for x in states if x.phase == 0]
    assert [t for t, _ in ego.pushed] == [x.time for x in lead]       # 4 Hz into LongEgoPose (it ticks every 2nd: 2 Hz)
    assert ego.fences == len(lead)
    assert {ptr for _, ptr in ego.pushed} == {s.streamers[0].tokens.data_ptr()}   # instance 0's window tokens


def test_reset_restarts_every_instance(model):
    frames = _frames(24, seed=9)
    s = StreamingSession(model, model.config, device="cpu", phases=2)
    first = [x for x in _run(s, frames) if x is not None]
    s.reset()
    assert not any(x.started for x in s.streamers)
    again = [x for x in _run(s, frames, t0=100) if x is not None]
    assert [x.phase for x in again] == [x.phase for x in first]
    for a, b in zip(first, again):
        _same(a.output, b.output)


def test_phases_are_checked(model, base):
    with pytest.raises(ValueError, match="phases 3"):
        StreamingSession(model, model.config, device="cpu", phases=3)
    with pytest.raises(ValueError, match="BADAS-3.1 only"):
        StreamingSession(base, base.config, device="cpu", phases=2)
    with pytest.raises(ValueError, match="distinct streamer"):
        StreamingSession(model, model.config, device="cpu", phases=2, streamer=model.streamer())
    sts = [model.streamer(), model.streamer()]
    s = StreamingSession(model, model.config, device="cpu", phases=2, streamer=sts)
    assert s.streamers == sts


def test_a_two_phase_release_loads_and_the_session_defaults_to_8hz(model, tmp_path):
    model.save_pretrained(str(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["release"]["stream"]["phases"] = 2                           # the 8 Hz deployment (proposed config change)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    m2 = BADAS31Model.from_pretrained(str(tmp_path), dtype=torch.float32).eval()
    assert m2.release.stream.phases == 2
    s = StreamingSession(m2, m2.config, device="cpu")
    assert s.phases == 2 and StreamingSession(model, model.config, device="cpu").phases == 2   # the default and len(s.streamers) == 2
    assert StreamingSession(m2, m2.config, device="cpu", phases=1).phases == 1
    cfg["release"]["stream"]["phases"] = 3                           # 1..tubelet_frames
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="phases 3"):
        BADAS31Model.from_pretrained(str(tmp_path))
