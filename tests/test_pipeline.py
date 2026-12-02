"""The shared frame pipeline (badas3.pipeline) and `python -m badas3 run`: CPU, a synthetic video and a tiny
random-weight model (one backbone layer, width 64), no download.

Decode once, preprocess once (the ring stores every model frame exactly once and windows reuse it), reference mode
bit-exact with BADAS3VideoProcessor, fast mode equal to the StreamingSession frame ring window for window, smoothing
equal to RiskSmoother, determinism, OverlaySession on the shared pipeline, and the CLI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from badas3 import BADAS3Config, BADAS3Model, BADAS3VideoProcessor, RiskSmoother
from badas3 import pipeline as P
from badas3.processing_badas3 import FrameRing

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    cfg = BADAS3Config()
    cfg.backbone = dict(cfg.backbone, num_hidden_layers=1, hidden_size=64, num_attention_heads=2, intermediate_size=128)
    cfg.feature_dim = 64
    torch.manual_seed(0)
    model = BADAS3Model(cfg).eval()
    d = tmp_path_factory.mktemp("tiny")
    model.save_pretrained(d)
    return model, d


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    import cv2
    p = tmp_path_factory.mktemp("v") / "drive.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    for i in range(30 * 4):                                     # 4 s: 32 model frames, 17 windows
        f = np.roll(base, 3 * i, axis=1).copy()
        cv2.circle(f, (100 + 3 * i, 180), 40, (0, 0, 255), -1)
        w.write(f)
    w.release()
    return p


def plain_model_frames(video):
    """Every model frame by a plain cv2 read (the reference the FrameSource must equal)."""
    import cv2
    from badas3.overlay.video import model_frame_indices, probe
    fps, n, _, _ = probe(video)
    idx = model_frame_indices(n, fps, 8.0)
    cap, frames, i = cv2.VideoCapture(str(video)), {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames[i] = f
        i += 1
    return [frames[j] for j in idx]


# ---- decode ----------------------------------------------------------------------------------------------------------

def test_frame_source_decodes_each_model_frame_once_and_equals_a_plain_read(video):
    ref = plain_model_frames(video)
    for prefetch in (0, 4):
        got = list(P.FrameSource(video, 8.0, prefetch=prefetch))
        assert [k for k, _, _ in got] == list(range(len(ref))) and len(ref) == 32
        assert all(np.array_equal(f, r) for (_, _, f), r in zip(got, ref))
        assert got[-1][1] == pytest.approx(31 / 8)
    idx = [0, 0, 5, 9]                                          # explicit indices, repeats allowed
    got = list(P.FrameSource(video, indices=idx, prefetch=2))
    assert [k for k, _, _ in got] == [0, 1, 2, 3] and np.array_equal(got[0][2], got[1][2])
    assert got[2][1] == pytest.approx(5 / 30)


def test_frame_source_propagates_decoder_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(P.FrameSource(tmp_path / "missing.mp4"))


# ---- preprocess and the ring -------------------------------------------------------------------------------------------

def test_reference_windows_are_bit_exact_with_the_processor(video):
    cfg = BADAS3Config()
    pre = P.FramePreprocessor(cfg, "cpu", "reference")
    frames = plain_model_frames(video)
    ring = P.WindowRing(16 + 3, 16, (3, 256, 256), pre.stored_dtype, "cpu")
    for k, f in enumerate(frames[:19]):
        ring.put(k, pre(f))
    x = pre.normalize(ring.windows([15, 16, 17, 18]))
    proc = BADAS3VideoProcessor(cfg)
    want = proc([[f[:, :, ::-1] for f in frames[a - 15:a + 1]] for a in (15, 16, 17, 18)], return_tensors="pt")
    assert torch.equal(x, want["pixel_values_videos"])


def test_the_ring_stores_each_frame_once_and_windows_share_it(video):
    cfg = BADAS3Config()
    pre = P.FramePreprocessor(cfg, "cpu", "fast")
    frames = plain_model_frames(video)
    ring = P.WindowRing(16 + 7, 16, (3, 256, 256), pre.stored_dtype, "cpu")
    stored = []
    for k, f in enumerate(frames[:23]):
        stored.append(pre(f))
        ring.put(k, stored[-1])
    assert ring.writes == 23
    w = ring.windows(range(15, 23))
    assert w.shape == (8, 3, 16, 256, 256)
    for b, a in enumerate(range(15, 23)):                       # window a = frames a-15..a, newest last
        assert torch.equal(w[b], torch.stack(stored[a - 15:a + 1], 1))
    with pytest.raises(ValueError, match="past the ring"):
        ring.windows([5])
    with pytest.raises(ValueError, match="in order"):
        ring.put(30, stored[0])


def test_fast_windows_equal_the_streaming_frame_ring(video):
    cfg = BADAS3Config()
    pre = P.FramePreprocessor(cfg, "cpu", "fast")
    frames = plain_model_frames(video)
    ring = P.WindowRing(16, 16, (3, 256, 256), pre.stored_dtype, "cpu")
    fr = FrameRing(device="cpu")
    for k, f in enumerate(frames):
        ring.put(k, pre(f))
        buf = fr.push(f)
        if k >= 15:
            assert torch.equal(ring.windows([k]), buf)


def test_fast_is_close_to_reference_on_a_non_integer_downscale(video):
    """640x360 -> 256x256 (2.5 x 1.41) on noise, the worst case: the GPU area resample equals cv2 INTER_AREA up to
    float summation order, at most one grey level on rare pixels (docs/INFERENCE.md measures the model outputs)."""
    cfg = BADAS3Config()
    ref, fast = P.FramePreprocessor(cfg, "cpu", "reference"), P.FramePreprocessor(cfg, "cpu", "fast")
    std = torch.tensor(cfg.image_std).view(3, 1, 1)
    d = []
    for f in plain_model_frames(video)[:8]:
        r = ref.normalize(ref(f)[None, :, None])[0, :, 0]
        d.append(((fast(f) - r) * std * 255).abs())
    d = torch.stack(d)
    assert float(d.max()) <= 1.0 + 1e-4 and float((d > 0.5).float().mean()) < 0.01


# ---- the run -------------------------------------------------------------------------------------------------------------

def test_run_video_is_deterministic_and_smooths_with_the_risk_smoother(tiny, video):
    model, _ = tiny
    a = P.run_video(model, video, mode="reference", batch_size=5)
    b = P.run_video(model, video, mode="reference", batch_size=16)            # batching does not change a window
    assert len(a.anchor) == 17 and list(a.anchor) == list(range(15, 32))
    for f in ("risk_raw", "speed_mps", "trajectory_xy", "trail_positions"):
        assert np.allclose(getattr(a, f), getattr(b, f), atol=1e-5), f
    sm = RiskSmoother(model.config.risk_smoothing)
    assert np.allclose(a.risk, [sm.smooth(int(k), float(r)) for k, r in zip(a.anchor, a.risk_raw)])
    assert a.meta["frames_preprocessed"] == 32 and set(a.alert) <= {"none", "elevated", "high"}
    assert list(a.stitch_index) == [0, 4, 8, 12, 16]                           # every 0.5 s, the last window closes it
    assert a.top.shape == (17, 64, 2) and a.pose_xy.shape[0] == 17


def test_streaming_equals_offline_fast(tiny, video):
    model, _ = tiny
    off = P.run_video(model, video, mode="fast", batch_size=4)
    st = list(P.run_stream(model, str(video)))
    assert [r["window"] for r in st] == list(off.anchor)
    assert np.allclose([r["risk_raw"] for r in st], off.risk_raw, atol=2e-6)
    assert np.allclose([r["risk"] for r in st], off.risk, atol=2e-6)
    assert np.allclose([r["speed_mps"] for r in st], off.speed_mps, atol=1e-3)


def test_streaming_rows_and_trail_match_offline(tiny, video, tmp_path):
    """--stream promises the offline row fields (modes, mode_probs, pose, ...) and the per-video trail: the rows carry
    every offline key, the same values, and the trail written at end of stream equals the offline one."""
    model, _ = tiny
    off = P.run_video(model, video, mode="fast", batch_size=4)
    _, off_trail = off.write(tmp_path / "off.badas3.jsonl")
    trail = P.trail_path(tmp_path / "s.badas3.jsonl")
    st = list(P.run_stream(model, str(video), trail=trail))
    rows = list(off.records("stream"))
    assert set(rows[0]) <= set(st[0]) and len(st) == len(rows)
    for k in ("trajectory", "modes", "pose"):
        assert np.allclose([r[k] for r in st], [r[k] for r in rows], atol=2e-3), k
    assert np.allclose([r["mode_probs"] for r in st], [r["mode_probs"] for r in rows], atol=1e-4)
    read = lambda p: np.loadtxt(p, delimiter=",", skiprows=1)
    a, b = read(trail), read(off_trail)
    assert trail.name == "s.badas3.trail.csv" and a.shape == b.shape and np.allclose(a, b, atol=2e-3)


def test_alert_levels():
    assert P.alert_of(0.49, P.ALERT_LEVELS) == "none" and P.alert_of(0.5, P.ALERT_LEVELS) == "elevated"
    assert P.alert_of(0.8, P.ALERT_LEVELS) == "high"


def test_overlay_session_runs_on_the_shared_pipeline(tiny, video):
    from badas3.overlay import OverlaySession
    model, _ = tiny
    s = OverlaySession.run(model, BADAS3VideoProcessor(model.config), video, device="cpu", progress=None)
    r = P.run_video(model, video, mode="reference")
    assert np.array_equal(s.risk, r.risk) and np.array_equal(s.trail_positions, r.trail_positions)
    assert np.array_equal(s.src_index, r.src_index) and "agreement_future" in s.meta


def test_write_jsonl_parquet_and_trail(tiny, video, tmp_path):
    model, _ = tiny
    r = P.run_video(model, video, mode="fast")
    rows, trail = r.write(tmp_path / "out.jsonl")
    recs = [json.loads(x) for x in rows.read_text().splitlines()]
    assert len(recs) == 17 and len(recs[0]["modes"]) == 6 and len(recs[0]["trajectory"]) == 64
    assert abs(sum(recs[0]["mode_probs"]) - 1) < 1e-3 and trail.name == "out.trail.csv"
    t = [float(x.split(",")[0]) for x in trail.read_text().splitlines()[1:]]
    assert t and t[0] >= 0 and t == sorted(t)                                 # no pre-roll rows before the first frame
    assert r.write(tmp_path / "drive.badas3.jsonl")[1].name == "drive.badas3.trail.csv"   # the CLI's default name
    p, _ = r.write(tmp_path / "out.parquet")
    import pandas as pd
    assert len(pd.read_parquet(p)) == 17


def test_cli_run_stream_and_overlay(tiny, video, tmp_path):
    _, d = tiny
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""}
    run = lambda *a: subprocess.run([sys.executable, "-m", "badas3", "run", str(video), "--model", str(d), *a],
                                    capture_output=True, text=True, env=env, cwd=ROOT)
    r = run("--out", str(tmp_path / "r.jsonl"), "--mode", "reference", "--overlay", str(tmp_path / "o.mp4"))
    assert r.returncode == 0, r.stderr[-1500:]
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 17 and (tmp_path / "r.trail.csv").is_file()
    assert (tmp_path / "o.mp4").stat().st_size > 1000
    r = run("--stream", "--out", str(tmp_path / "s.jsonl"), "--print-every", "0")
    assert r.returncode == 0, r.stderr[-1500:]
    rows = [json.loads(x) for x in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert len(rows) == 17 and {"modes", "mode_probs", "pose"} <= set(rows[0]) and (tmp_path / "s.trail.csv").is_file()


def test_cli_stream_of_a_file_is_named_after_the_video(tiny, video, tmp_path):
    _, d = tiny
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-m", "badas3", "run", str(video), "--model", str(d), "--stream", "--print-every", "0"],
                       capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-1500:]
    out = video.with_name("drive.badas3.jsonl")
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows and {x["clip_id"] for x in rows} == {"drive"} and video.with_name("drive.badas3.trail.csv").is_file()
    assert not (tmp_path / "stream.badas3.jsonl").exists()


def test_a_speed_factor_enters_once(tiny, video, tmp_path):
    """A fixed factor K (`SourceProfile.fixed(K)`, the CLI's --speed-factor K) multiplies the head speed once: the speed
    used is K x head speed and the trail is assembled from exactly that speed, so its length grows about K-fold. (Scaling
    the head speed and then the fused speed again gives K^2: 2.32 x on this clip at K = 1.5.) A `track:stitcher` factor
    takes K's place for the trail, offline and streaming alike."""
    from badas3 import SourceProfile
    model, d = tiny
    K, length = 1.5, lambda r: float(np.linalg.norm(np.diff(r.trail_positions, axis=0), axis=1).sum())
    read = lambda p: np.loadtxt(p, delimiter=",", skiprows=1)
    try:
        r1 = P.run_video(model, video, mode="fast")
        rk = P.run_video(model, video, mode="fast", profile=SourceProfile.fixed(K))
        assert (rk.meta["speed_source"], rk.meta["speed_factor"], rk.meta["trail_factor"]) == ("fewshot", K, None)
        assert np.array_equal(rk.speed_head_mps, r1.speed_head_mps) and np.allclose(rk.speed_mps, K * r1.speed_head_mps, rtol=1e-6)
        ratio = length(rk) / length(r1)
        assert abs(ratio - K) < 0.1 < abs(ratio - K * K), ratio
        _, off = rk.write(tmp_path / "k.badas3.jsonl")
        st = list(P.run_stream(model, str(video), profile=SourceProfile.fixed(K), trail=tmp_path / "ks.trail.csv"))
        assert np.allclose([r["speed_mps"] for r in st], rk.speed_mps, atol=1e-3)
        assert np.allclose(read(tmp_path / "ks.trail.csv"), read(off), atol=2e-3)       # the stream's trail: the same, once
        # the trail's own factor: per-window outputs keep K, the trail is the one a fixed 2.0 gives
        both = SourceProfile.fixed(K).with_fixed(2.0, ("track:stitcher",))
        rb, r2 = P.run_video(model, video, mode="fast", profile=both), P.run_video(model, video, mode="fast", profile=SourceProfile.fixed(2.0))
        assert rb.meta["trail_factor"] == 2.0 and np.array_equal(rb.speed_mps, rk.speed_mps)
        assert np.allclose(rb.trail_positions, r2.trail_positions, atol=1e-6) and not np.allclose(rb.trail_positions, rk.trail_positions, atol=1e-3)
        _, off = rb.write(tmp_path / "b.badas3.jsonl")
        list(P.run_stream(model, str(video), profile=both, trail=tmp_path / "bs.trail.csv"))
        assert np.allclose(read(tmp_path / "bs.trail.csv"), read(off), atol=2e-3)
        # an explicit head run ignores the factors
        assert np.array_equal(P.run_video(model, video, mode="fast", profile=both, speed_source="head").trail_positions, r1.trail_positions)
    finally:
        model.set_speed_factor(1.0)


def test_cli_speed_factor_is_the_fixed_profile(tiny, video, tmp_path):
    _, d = tiny
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""}
    run = lambda *a: subprocess.run([sys.executable, "-m", "badas3", "run", str(video), "--model", str(d), *a],
                                    capture_output=True, text=True, env=env, cwd=ROOT)
    path = lambda p: float(np.abs(np.diff(np.loadtxt(p, delimiter=",", skiprows=1)[:, 1:3], axis=0)).sum())
    assert run("--out", str(tmp_path / "z.jsonl")).returncode == 0
    r = run("--out", str(tmp_path / "k.jsonl"), "--speed-factor", "1.5")
    assert r.returncode == 0, r.stderr[-1500:]
    rows = [json.loads(x) for x in (tmp_path / "k.jsonl").read_text().splitlines()]
    assert all(abs(x["speed_mps"] - 1.5 * x["speed_head_mps"]) < 2e-4 for x in rows)
    ratio = path(tmp_path / "k.trail.csv") / path(tmp_path / "z.trail.csv")
    assert abs(ratio - 1.5) < 0.1, ratio
    from badas3 import SourceProfile
    prof = SourceProfile.fixed(1.5).save(tmp_path / "p.json")
    assert run("--out", str(tmp_path / "p.jsonl"), "--profile", str(prof)).returncode == 0
    read = lambda p: np.loadtxt(p, delimiter=",", skiprows=1)
    assert np.allclose(read(tmp_path / "p.trail.csv"), read(tmp_path / "k.trail.csv"), atol=2e-3)   # one path: the same run
    saved = [json.loads(x) for x in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert np.allclose([x["speed_mps"] for x in saved], [x["speed_mps"] for x in rows], atol=1e-3)
    for bad, msg in ((("--speed-factor", "1.5", "--profile", str(prof)), "drop --speed-factor"), (("--speed-source", "fewshot"), "needs the source's speed factor"),
                     (("--speed-scale", "1.5"), "unrecognized arguments")):
        r = run("--out", str(tmp_path / "x.jsonl"), *bad)
        assert r.returncode != 0 and msg in r.stderr, r.stderr[-500:]
