"""End-to-end smoke test of badas3.training on a synthetic 3-window manifest (GPU 4).

    CUDA_VISIBLE_DEVICES=4 python -m pytest tests/test_training_smoke.py -v

Builds 3 fake 16x256x256 clips + smooth synthetic poses, a random 2-layer-backbone model saved with
save_pretrained, then: feature cache, 3 steps of every trainer, and a from_pretrained reload of each release.
"""
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from badas3 import BADAS3Config, BADAS3Model                                              # noqa: E402
from badas3.training import (TrainConfig, FeatureCache, save_for_release, train_pose_speed, train_risk,   # noqa: E402
                             train_stitcher, train_trajectory)
from badas3.training.configs import DataConfig, PoseSpeedConfig, RiskConfig, StitcherConfig, TrajectoryConfig  # noqa: E402
from badas3.training.data.manifest import V3ManifestDataset, write_clip_mp4, write_manifest  # noqa: E402
from badas3.training.data.stitcher import extract_stitcher_clip                             # noqa: E402
from badas3.training.data.nexar_collision import label_window                              # noqa: E402
from badas3.training.targets import FUT_T, HIST_T, to_oldest_frame                          # noqa: E402
from badas3.training.cli import main as cli_main                                            # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEVICE = "cuda"
SPEEDS = (6.0, 9.0, 12.0)


def _arc_poses(v: float, omega: float, times: np.ndarray) -> np.ndarray:
    """(N, 7) world poses of a constant-speed arc: x, y, z, qx, qy, qz, qw (yaw-only quaternion)."""
    psi = omega * times
    if abs(omega) > 1e-9:
        x, y = v / omega * np.sin(psi), v / omega * (1 - np.cos(psi))
    else:
        x, y = v * times, np.zeros_like(times)
    q = np.stack([np.zeros_like(psi), np.zeros_like(psi), np.sin(psi / 2), np.cos(psi / 2)], 1)
    return np.concatenate([np.stack([x, y, np.zeros_like(x)], 1), q], 1)


def _fake_frames(n: int, rng: np.random.Generator, size: int = 256) -> np.ndarray:
    base = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    return np.stack([np.roll(base, 3 * k, axis=1) for k in range(n)])


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("badas3_training"))
    rng = np.random.default_rng(0)
    clips = os.path.join(root, "clips")
    rows, risk_rows = [], []
    times = np.concatenate([HIST_T, FUT_T]) + 5.0
    for i, v in enumerate(SPEEDS):
        uuid = f"fake{i}"
        name = f"{uuid}_w000.mp4"
        write_clip_mp4(list(_fake_frames(16, rng)), os.path.join(clips, name))
        P = to_oldest_frame(_arc_poses(v, 0.05 * (i - 1), times))
        rows.append({"uuid": uuid, "window_idx": 0, "mp4_path": name, "anchor_time_s": 5.0,
                     "present_pose_ego": P[:20], "future_pose_ego": P[20:]})
        risk_rows.append(f"{uuid}_w000,{i % 2},{uuid}")
    manifest = write_manifest(rows, os.path.join(root, "manifest.parquet"))
    risk_csv = os.path.join(root, "risk_windows.csv")
    with open(risk_csv, "w") as f:
        f.write("wid,target,src\n" + "\n".join(risk_rows) + "\n")
    # stitcher npz clips: 20 windows at 0.5 s over a 12 s arc
    st_dir = os.path.join(root, "stitcher_data")
    os.makedirs(st_dir)
    for j in range(3):
        W = 20
        gt_t = np.arange(0.0, 12.01, 0.1)
        gt = _arc_poses(8.0, 0.08 * (j - 1), gt_t)[:, :3]
        np.savez_compressed(os.path.join(st_dir, f"clip{j}.npz"),
                            feats=rng.standard_normal((W, 128, 1408)).astype(np.float16),
                            ak=(rng.standard_normal((W, 2, 19)) * np.array([0.3, 0.02])[None, :, None]).astype(np.float32),
                            v0=np.full(W, 8.0, np.float32), anchor_t=(1.9 + 0.5 * np.arange(W)).astype(np.float32),
                            gt=gt.astype(np.float32), gt_t=gt_t.astype(np.float32))
    # a 10 s long video at 8 fps for the stitcher extractor
    long_video = os.path.join(root, "long.mp4")
    write_clip_mp4(list(_fake_frames(80, rng)), long_video, fps=8.0)
    return {"root": root, "manifest": manifest, "clips": clips, "risk_csv": risk_csv, "stitcher_dir": st_dir,
            "long_video": long_video}


@pytest.fixture(scope="module")
def base_model_dir(ws):
    cfg = BADAS3Config()
    cfg.backbone = dict(cfg.backbone, num_hidden_layers=2)
    torch.manual_seed(0)
    model = BADAS3Model(cfg)
    return save_for_release(model, os.path.join(ws["root"], "base_model"))


def _cfg(ws, base_model_dir, task, name, **kw) -> TrainConfig:
    return TrainConfig(task=task, model=base_model_dir, out_dir=os.path.join(ws["root"], "runs", name), device=DEVICE,
                       data=DataConfig(manifest=ws["manifest"], clips_root=ws["clips"], val_frac=0.34, batch_size=2, workers=0),
                       **kw)


def _reload_and_forward(release_dir: str) -> BADAS3Model:
    m = BADAS3Model.from_pretrained(release_dir).to(DEVICE).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 16, 256, 256, device=DEVICE))
    for t in (out.trajectory_xy, out.pose_xy, out.speed_mps, out.risk_prob):
        assert torch.isfinite(t).all()
    return m


# ============================================================================ tests
def test_dataset_labels(ws):
    ds = V3ManifestDataset(ws["manifest"], ws["clips"], "all")
    assert len(ds) == 3
    for i, v in enumerate(SPEEDS):
        it = ds[i]
        assert it["video"].shape == (3, 16, 256, 256)
        assert it["target_ak"].shape == (64, 2) and it["gt_xy_future"].shape == (64, 2)
        assert it["past_pose_ego"].shape == (20, 7) and it["past_xy"].shape == (20, 2)
        assert abs(float(it["v0"]) - v) < 0.05                       # anchor speed from the last two present poses
        assert torch.allclose(it["past_xy"][-1], torch.zeros(2), atol=1e-5)   # row 19 is the anchor
        assert abs(float(it["gt_xy_future"][0, 0]) - v * 0.1) < 0.02  # first future step is v * dt ahead
        assert abs(float(it["target_ak"][:, 0].mean())) < 0.2         # constant speed -> a about 0
        assert abs(float(it["past_pose_ego"][-1, 6]) - 1.0) < 1e-5    # cos yaw = 1 at the anchor


def test_label_window_rule():
    assert label_window(18.5, 20.0, 1.5, 5.0) == 1
    assert label_window(20.0, 20.0, 1.5, 5.0) == 1
    assert label_window(14.0, 20.0, 1.5, 5.0) == 0
    assert label_window(17.0, 20.0, 1.5, 5.0) is None                 # ambiguous band
    assert label_window(21.0, 20.0, 1.5, 5.0) is None                 # after the event
    assert label_window(10.0, None, 1.5, 5.0) == 0                    # negative video


def test_feature_cache(ws, base_model_dir):
    model = BADAS3Model.from_pretrained(base_model_dir).to(DEVICE)
    ds = V3ManifestDataset(ws["manifest"], ws["clips"], "all")
    cache = FeatureCache.build(model, ds, os.path.join(ws["root"], "cache"), batch_size=2, workers=0, device=DEVICE)
    assert len(cache) == 3 and len(cache.done_indices()) == 3
    f, v0, pxy, pp = cache.row(1)
    assert f.shape == (128, 1408) and torch.isfinite(f).all() and abs(float(v0) - SPEEDS[1]) < 0.05
    assert pxy.shape == (20, 2) and pp.shape == (20, 7)


def test_train_trajectory(ws, base_model_dir):
    cfg = _cfg(ws, base_model_dir, "trajectory", "traj",
               trajectory=TrajectoryConfig(head_warmup_steps=2, full_ft_steps=1, val_every=1, log_every=1,
                                           val_subsample=2, lr_head=1e-4, lr_backbone=1e-5, early_stop_patience=0))
    res = train_trajectory(cfg)
    assert np.isfinite(res["best_min_ade"]) and len(res["history"]) == 3
    assert all(np.isfinite(h["min_ade"]) for h in res["history"])
    hist = json.load(open(os.path.join(cfg.out_dir, "history.json")))
    assert hist[-1]["phase"] == "B"
    m = _reload_and_forward(os.path.join(cfg.out_dir, "best"))
    assert m.config.lineage["finetune"]["task"] == "trajectory"
    _reload_and_forward(os.path.join(cfg.out_dir, "last"))


def test_train_pose_speed(ws, base_model_dir):
    cfg = _cfg(ws, base_model_dir, "pose_speed", "ps",
               pose_speed=PoseSpeedConfig(cache_dir=os.path.join(ws["root"], "cache"), epochs=3, batch_size=2,
                                          val_min=1, val_frac=0.34, workers=0, log_every=1))
    res = train_pose_speed(cfg)
    assert np.isfinite(res["speed_final_loss"]) and np.isfinite(res["pose_final_loss"])
    assert np.isfinite(res["speed"]["median_rel_err"]) and np.isfinite(res["pose"]["track_err_mean_m"])
    _reload_and_forward(res["out_dir"])


def test_train_risk(ws, base_model_dir):
    cfg = _cfg(ws, base_model_dir, "risk", "risk",
               risk=RiskConfig(windows_csv=ws["risk_csv"], clips_dir=ws["clips"], steps=3, batch_size=2, val_every=3,
                               log_every=1, val_frac_groups=0.34, workers=0, lr_backbone=1e-5))
    res = train_risk(cfg)
    assert len(res["history"]) == 1 and np.isfinite(res["history"][0]["loss"])
    _reload_and_forward(os.path.join(cfg.out_dir, "release"))


def test_train_stitcher(ws, base_model_dir):
    sd = ws["stitcher_dir"]
    cfg = _cfg(ws, base_model_dir, "stitcher", "stitch",
               stitcher=StitcherConfig(train_globs=(os.path.join(sd, "clip0.npz"), os.path.join(sd, "clip1.npz")),
                                       val_globs=(os.path.join(sd, "clip2.npz"),), epochs=1, batch_size=2,
                                       max_steps=3, workers=0, log_every=1, ema_decay=0.9))
    res = train_stitcher(cfg)
    assert np.isfinite(res["best_val_yaw_mae_deg"])
    assert np.isfinite(res["history"][0]["train_loss"])
    _reload_and_forward(res["out_dir"])


def test_extract_stitcher_clip(ws, base_model_dir):
    model = BADAS3Model.from_pretrained(base_model_dir).to(DEVICE).eval()
    gt_t = np.arange(0.0, 10.01, 0.1)
    gt = _arc_poses(8.0, 0.05, gt_t)[:, :3]
    out = extract_stitcher_clip(model, ws["long_video"], gt, gt_t, os.path.join(ws["root"], "extracted", "long.npz"),
                                stride_frames=4, device=DEVICE)
    z = np.load(out)
    W = z["anchor_t"].shape[0]
    assert W == 17 and z["feats"].shape == (W, 128, 1408) and z["ak"].shape == (W, 2, 19) and z["v0"].shape == (W,)
    assert abs(float(z["anchor_t"][0]) - 15 / 8) < 1e-6 and abs(float(z["anchor_t"][1] - z["anchor_t"][0]) - 0.5) < 1e-6
    assert np.isfinite(z["feats"].astype(np.float32)).all()


def test_cli_dump_and_override(ws, base_model_dir, capsys):
    yaml_path = os.path.join(ws["root"], "cfg.yaml")
    _cfg(ws, base_model_dir, "risk", "cli").to_yaml(yaml_path)
    assert cli_main(["risk", "--config", yaml_path, "--set", "risk.lam_distill=0.9", "--set", "risk.steps=7", "--dump"]) == 0
    text = capsys.readouterr().out
    assert "lam_distill: 0.9" in text and "steps: 7" in text
    cfg = TrainConfig.from_yaml(yaml_path)
    cfg.override("trajectory.use_past_pose", "false")
    assert cfg.trajectory.use_past_pose is False
