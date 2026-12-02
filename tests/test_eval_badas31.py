"""BADAS-3.1 in the evaluation harness, CPU, tiny random weights: a 3.1 checkpoint is picked by its config, the window
forward is the cold-start window, the clip stream ticks every 2 frames, and the motionstream assembly of
ego_pose_long returns a track in the segment's end frame. A BADAS-3.0 directory keeps the BADAS-3.0 path."""
import argparse

import numpy as np
import pytest
import torch

from badas3 import BADAS3Model, BADAS31Model


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from test_badas31 import tiny_config
    torch.manual_seed(0)
    m = BADAS31Model.from_badas3(BADAS3Model(tiny_config()).eval()).eval()
    d = tmp_path_factory.mktemp("b31")
    m.save_pretrained(str(d))
    return str(d), m


def test_runner_loads_badas31_and_forwards_the_cold_window(ckpt):
    from badas3.eval.model import BADAS3Runner
    d, m = ckpt
    r = BADAS3Runner(d, "cpu")
    assert r.streaming and isinstance(r.model, BADAS31Model)
    rng = np.random.default_rng(0)
    win = [rng.integers(0, 255, (48, 80, 3), dtype=np.uint8) for _ in range(16)]
    x = r.pixels([win])
    out = r.forward(x, "head")
    assert r.model.base.risk_head.q.dtype == torch.bfloat16            # the release spec's heads precision
    with torch.no_grad():
        ref = r.model(x)                                              # the model's own per-window forward ("pw")
    assert torch.allclose(out.risk_logit, ref.risk_logit, atol=1e-6)
    assert torch.allclose(out.trajectory_xy, ref.trajectory_xy, atol=1e-5)
    with torch.no_grad():
        fp32 = m(x)                                                   # fp32 heads: the bf16 heads are close, not equal
    assert torch.allclose(out.risk_logit, fp32.risk_logit, atol=0.05)
    px = r.clip_pixels(win + win[:7])
    assert torch.allclose(px[:, :, :16], x)
    ticks = list(r.stream_tokens(px))
    assert [f for f, _ in ticks] == [15, 17, 19, 21]
    assert torch.allclose(ticks[0][1], m.encode(x), atol=1e-5)


def test_runner_keeps_badas30(tmp_path):
    """A BADAS-3.0 directory: the runner's BADAS-3.0 path, no stream."""
    from test_badas31 import tiny_config
    from badas3.eval.model import BADAS3Runner
    torch.manual_seed(0)
    m = BADAS3Model(tiny_config()).eval()
    m.save_pretrained(str(tmp_path))
    from badas3 import BADAS3VideoProcessor
    BADAS3VideoProcessor(m.config).save_pretrained(str(tmp_path))
    r = BADAS3Runner(str(tmp_path), "cpu")
    assert not r.streaming and type(r.model) is BADAS3Model
    with pytest.raises(NotImplementedError):
        next(r.stream_tokens(torch.zeros(1, 3, 16, 64, 64)))


def test_motionstream_assembly(ckpt, tmp_path):
    from badas3.eval.model import BADAS3Runner
    from badas3.eval.tasks.ego_pose import predict_sequence_motionstream
    from badas3.motionstream import MotionStream
    from test_motionstream import SMALL, perturbed
    d, _ = ckpt
    r = BADAS3Runner(d, "cpu")
    ms = perturbed(SMALL)
    rng = np.random.default_rng(0)
    n = 45                                                       # (45 - 16) mod 4 = 1: the stream starts at frame 1
    w = argparse.Namespace(frames=[rng.integers(0, 255, (48, 80, 3), dtype=np.uint8) for _ in range(n)],
                           t=np.arange(n) / 8.0, key="seg")
    pred = predict_sequence_motionstream(r, w, ms)
    assert pred.shape == (n, 2) and np.isfinite(pred).all()
    assert np.allclose(pred[-1], 0.0, atol=1e-6)                 # the end frame is the origin
    assert np.allclose(predict_sequence_motionstream(r, w, ms, k=2.0), 2.0 * pred, atol=1e-6)
    ms.save_pretrained(str(tmp_path / "ms"))
    from badas3.eval.tasks.ego_pose import load_motionstream
    assert isinstance(load_motionstream(str(tmp_path / "ms"), "cpu"), MotionStream)


def test_cli_accepts_the_motionstream_assembly():
    from badas3.eval.run import add_run_args, config_from_args
    ap = argparse.ArgumentParser()
    add_run_args(ap)
    cfg = config_from_args(ap.parse_args(["--model", "m", "--set", "s", "--root", "r", "--out", "o.json", "--task",
                                          "ego_pose_long", "--assembly", "motionstream", "--motionstream", "ms"]))
    assert cfg.assembly == "motionstream" and cfg.motionstream == "ms"
    base = config_from_args(ap.parse_args(["--model", "m", "--set", "s", "--root", "r", "--out", "o.json"]))
    assert base.assembly == "stitcher" and base.motionstream is None                         # defaults unchanged
