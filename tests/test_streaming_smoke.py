"""StreamingSession smoke test on a reduced (2-layer) random-weight model, GPU 2.

    CUDA_VISIBLE_DEVICES=2 python -m pytest tests/test_streaming_smoke.py -v
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from badas3 import BADAS3Config, BADAS3Model, BADAS3Output    # noqa: E402
from badas3.assembly import AssembledTrajectory                # noqa: E402
from badas3.streaming import StreamingSession, StreamState     # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def model():
    cfg = BADAS3Config()
    cfg.backbone = dict(cfg.backbone, num_hidden_layers=2)
    torch.manual_seed(0)
    return BADAS3Model(cfg).cuda().eval()


def frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(n)]


def test_tick_and_stitch_clocks(model):
    cfg = model.config
    s = StreamingSession(model, cfg)
    fps = cfg.fps
    states = []
    for i, fr in enumerate(frames(40)):
        st = s.push_frame(fr, i / fps)
        if i < cfg.num_frames - 1:
            assert st is None
        else:
            assert isinstance(st, StreamState)
            states.append(st)
    assert len(states) == 40 - 15                                  # one model tick per frame once full
    assert [st.tick for st in states] == list(range(25))
    st = states[0]
    assert isinstance(st.output, BADAS3Output)
    assert st.output.trajectory_xy.shape == (1, 6, 64, 2)
    assert st.output.pose_xy.shape == (1, 20, 2)
    assert 0.0 <= st.risk_smoothed <= 1.0
    # assembler fed every 0.5 s = every 4 ticks at 8 Hz, never at the tick rate
    fed = [st.tick for st in states if st.assembled_now]
    assert fed == [0, 4, 8, 12, 16, 20, 24]
    assert len(s.assembler) == len(fed)
    assert all(isinstance(st.assembled, AssembledTrajectory) for st in states)
    assert states[1].assembled is states[0].assembled              # repeated between pushes
    assert states[-1].assembled.positions.shape[1] == 2
    assert np.all(np.diff(states[-1].assembled.times) > 0)


def test_reset_and_sensor_speed(model):
    cfg = model.config
    s = StreamingSession(model, cfg, speed_source="sensor", stitcher_stride_s=1.0)
    for i, fr in enumerate(frames(20, seed=1)):
        st = s.push_frame(fr, i / cfg.fps, speed_mps=7.0)
    assert st is not None and abs(float(st.output.speed_mps[0]) - 7.0) < 1e-6
    fed = s.tick
    assert fed == 5 and len(s.assembler) == 1                      # 1.0 s stride: only tick 0 fed
    s.reset()
    assert not s.ready and s.tick == 0 and len(s.assembler) == 0
    assert s.push_frame(frames(1)[0], 0.0, speed_mps=7.0) is None


def test_time_must_increase(model):
    s = StreamingSession(model, model.config)
    s.push_frame(frames(1)[0], 0.0)
    with pytest.raises(ValueError):
        s.push_frame(frames(1)[0], 0.0)


def test_callable_runtime_without_stitcher(model):
    """A runtime that is not a BADAS3Model (e.g. TensorRTRuntime) gets no assembler unless one is passed."""
    cfg = model.config
    s = StreamingSession(lambda v, **kw: model(v, **kw), cfg, device="cuda")
    assert s.assembler is None
    st = None
    for i, fr in enumerate(frames(16)):
        st = s.push_frame(fr, i / cfg.fps)
    assert st is not None and st.assembled is None and not st.assembled_now
