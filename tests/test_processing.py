"""Processor contract: shapes, numeric path, save/load round-trip, smoother and calibration."""
import os
import sys

import cv2
import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from badas3 import BADAS3Config, BADAS3VideoProcessor, RiskSmoother, speed_factor_from_examples  # noqa: E402
from badas3.processing_badas3 import FrameRing, preprocess_frame_gpu  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _frames(n=16, h=720, w=1280, seed=0):
    g = np.random.default_rng(seed)
    return [g.integers(0, 256, size=(h, w, 3), dtype=np.uint8) for _ in range(n)]


def _benchmark_path(frames):
    """cv2 INTER_AREA on uint8, then torch ((x / 255 - mean) / std): the pipeline that ran the benchmarks."""
    r = np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in frames])
    x = torch.from_numpy(r).permute(3, 0, 1, 2).float() / 255.0
    return ((x - torch.from_numpy(MEAN).view(3, 1, 1, 1)) / torch.from_numpy(STD).view(3, 1, 1, 1)).numpy()


def test_shapes_and_numeric_path():
    proc = BADAS3VideoProcessor(BADAS3Config())
    frames = _frames()
    out = proc(frames, return_tensors="pt")["pixel_values_videos"]
    assert out.shape == (1, 3, 16, 256, 256) and out.dtype == torch.float32
    assert np.array_equal(out[0].numpy(), _benchmark_path(frames))
    # numpy (16, H, W, 3), torch (16, 3, H, W) uint8, torch (3, 16, H, W) float in [0, 1]: same result
    arr = np.stack(frames)
    assert torch.equal(proc(arr)["pixel_values_videos"], out)
    t = torch.from_numpy(arr).permute(0, 3, 1, 2)
    assert torch.equal(proc(t)["pixel_values_videos"], out)
    assert torch.equal(proc(t.permute(1, 0, 2, 3).float() / 255.0)["pixel_values_videos"], out)
    # batch of two windows
    b = proc([frames, _frames(seed=1)])["pixel_values_videos"]
    assert b.shape == (2, 3, 16, 256, 256) and torch.equal(b[0], out[0])
    assert torch.equal(proc(np.stack([arr, arr]))["pixel_values_videos"][1], out[0])


def test_wrong_frame_count_raises():
    proc = BADAS3VideoProcessor()
    with pytest.raises(ValueError, match="exactly 16 frames"):
        proc(_frames(n=15))


def test_save_load_roundtrip(tmp_path):
    proc = BADAS3VideoProcessor(BADAS3Config(fps=8.0))
    proc.save_pretrained(tmp_path)
    assert (tmp_path / "preprocessor_config.json").exists()
    back = BADAS3VideoProcessor.from_pretrained(tmp_path)
    for k in ("num_frames", "fps", "image_size", "image_mean", "image_std", "resize_mode", "window_anchor"):
        assert getattr(back, k) == getattr(proc, k), k
    frames = _frames(h=64, w=96)
    assert torch.equal(back(frames)["pixel_values_videos"], proc(frames)["pixel_values_videos"])


def test_video_path_end_anchored(tmp_path):
    path = str(tmp_path / "clip.mp4")
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    n = 120                                                      # 4 s at 30 fps
    for i in range(n):
        wr.write(np.full((48, 64, 3), i * 2, np.uint8))         # brightness encodes the frame index
    wr.release()
    proc = BADAS3VideoProcessor()
    x = proc(path)["pixel_values_videos"][0]                     # (3, 16, 256, 256)
    lum = (x * torch.tensor(STD).view(3, 1, 1, 1) + torch.tensor(MEAN).view(3, 1, 1, 1)).mean(dim=(0, 2, 3)) * 255 / 2
    idx = lum.round().numpy()
    assert abs(idx[-1] - (n - 1)) <= 1                           # last model frame is the last video frame
    steps = np.diff(idx)
    assert np.all(steps >= 3) and np.all(steps <= 5)             # 30 / 8 = 3.75 source frames per model frame


def test_gpu_frame_path_and_ring():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = _frames(n=1, h=512, w=512)[0]                            # integer ratio: area interpolation equals cv2
    ref = _benchmark_path([f])[:, 0]
    got = preprocess_frame_gpu(f[..., ::-1].copy(), dev, is_bgr=True).cpu().numpy()
    assert np.abs(got - ref).max() <= 0.5 / 255 / STD.min() + 1e-6   # cv2 rounds the resized frame to uint8
    ring = FrameRing(dev)
    assert not ring.ready
    buf = None
    for i in range(16):
        buf = ring.push(np.full((48, 64, 3), i, np.uint8))
    assert ring.ready and buf.shape == (1, 3, 16, 256, 256)
    lum = (buf[0] * torch.tensor(STD, device=dev).view(3, 1, 1, 1) + torch.tensor(MEAN, device=dev).view(3, 1, 1, 1)).mean(dim=(0, 2, 3)) * 255
    assert np.allclose(lum.cpu().numpy(), np.arange(16), atol=1e-3)   # newest frame last


def test_risk_smoother_matches_reference_logic():
    sm = RiskSmoother(BADAS3Config().risk_smoothing)
    raw = [0.05, 0.08, 0.1, 0.9, 0.12, 0.6, 0.8, 0.9, 0.3, 0.1]
    out = [sm.smooth(i, r) for i, r in enumerate(raw)]
    assert out[0] == raw[0]
    assert out[3] < 0.4                                          # isolated spike is dampened
    for a, b in zip(out[:-1], out[1:]):
        assert abs(b - a) <= 0.2 + 1e-12                         # rate limit
    sm.reset()
    assert sm.history == []
    assert RiskSmoother({"enabled": False}).smooth(0, 0.7) == 0.7


def test_speed_factor_is_the_canonical_rule():
    from badas3.calibration import gated_ratio_k
    with pytest.raises(ValueError, match="at least 10"):
        speed_factor_from_examples([5.0, 10.0], [10.0, 20.0])     # two labelled windows: refused, not fitted
    k = speed_factor_from_examples([5.0, 10.0], [10.0, 20.0], min_pairs=2)   # lowered explicitly: ratio 2, n = 2
    assert k == gated_ratio_k([5.0, 10.0], [10.0, 20.0])["k"] == (2 * 2.0 + 1) / 3
    k2 = speed_factor_from_examples([5.0, 10.0, 0.05], [10.0, 20.0, 0.1], min_pairs=2)   # third pair below thresholds
    assert k2 == k
    p = list(np.linspace(3, 15, 12)); g = [1.3 * x for x in p]
    assert speed_factor_from_examples(torch.tensor(p), np.array(g)) == pytest.approx((12 * 1.3 + 1) / 13)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("size", [(72, 128), (40, 124), (64, 64)])
def test_graphed_ring_equals_eager_ring(size):
    """FrameRing(cuda_graph=True) records the preprocessing, the time roll and the write per staging buffer: the
    buffer after every push is the eager ring's, bit for bit (bf16 as the 3.1 session, fp32 as BADAS-3.0's)."""
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (*size, 3), dtype=np.uint8) for _ in range(12)]
    for dt in (torch.bfloat16, torch.float32):
        a = FrameRing("cuda", num_frames=4, image_size=32, dtype=dt)
        b = FrameRing("cuda", num_frames=4, image_size=32, dtype=dt, cuda_graph=True)
        for rnd in range(2):
            for f in frames:
                assert torch.equal(a.push(f), b.push(f))
            a.reset()
            b.reset()
        assert all(g is not None for g in b._staging["graphs"])
