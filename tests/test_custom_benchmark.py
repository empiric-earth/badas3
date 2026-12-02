"""A custom benchmark end to end on CPU: two synthetic videos with GT poses and labels -> badas3.eval.evaluate (prepare
video, then the risk, trajectory, ego_pose_2s and speed tasks) -> report.json with one cell per task. Tiny model."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from badas3 import BADAS3Config, BADAS3Model, BADAS3VideoProcessor


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    cfg = BADAS3Config()
    cfg.backbone = dict(cfg.backbone, num_hidden_layers=1, hidden_size=64, num_attention_heads=2, intermediate_size=128)
    cfg.feature_dim = 64
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("tiny")
    BADAS3Model(cfg).eval().save_pretrained(d)
    BADAS3VideoProcessor(cfg).save_pretrained(d)
    return d


def write_clip(path, seconds, v):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    rng = np.random.default_rng(int(v))
    base = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
    for i in range(int(seconds * 10)):
        w.write(np.roll(base, i, axis=1))
    w.release()
    with open(path.with_suffix(".poses.csv"), "w") as f:
        f.write("t,x,y,yaw\n")
        for t in np.arange(0, seconds, 0.05):
            f.write(f"{t:.3f},{v * t:.5f},0,0\n")


def test_evaluate_custom_benchmark(tiny, tmp_path, monkeypatch):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    from badas3.eval import evaluate
    from badas3.eval.datasets import encoder
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    monkeypatch.setitem(encoder.FFMPEG_PIN, "sha256", encoder.sha256_file(exe))
    write_clip(tmp_path / "clips" / "a.mp4", 10.0, 8.0)
    write_clip(tmp_path / "clips" / "b.mp4", 10.0, 3.0)
    (tmp_path / "labels.csv").write_text("clip_id,target,time_of_event\na,1,9.0\nb,0,\n")
    rep = evaluate(tmp_path / "clips", tmp_path / "work", tasks=("risk", "trajectory", "ego_pose_2s", "speed"),
                   labels=tmp_path / "labels.csv", model=str(tiny), device="cpu", ffmpeg=exe)
    assert set(rep["cells"]) == {"risk", "trajectory", "ego_pose_2s", "speed"} and not rep["skipped"]
    assert rep["cells"]["risk"]["n_total"] == 2 and "auc_roc" in rep["cells"]["risk"]["metrics"]
    assert rep["cells"]["trajectory"]["n_ok"] == rep["prepare"]["windows"] > 0
    assert json.loads((tmp_path / "work" / "report.json").read_text())["benchmark"] == "custom"
    rep2 = evaluate(tmp_path / "clips" / "a.mp4", tmp_path / "w2", tasks=("risk",), model=str(tiny), device="cpu", ffmpeg=exe)
    assert rep2["cells"] == {} and "labels" in rep2["skipped"]["risk"]
