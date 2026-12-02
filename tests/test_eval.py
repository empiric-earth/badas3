"""badas3.eval against the harnesses that produced the golden files.

Run: CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_eval.py

The tests that need data or code outside this checkout read it from the BADAS3_TEST_* environment variables
below and skip when they are unset; nothing here points at a fixed path on any machine:
  BADAS3_TEST_V3          prepared root holding nuscenes/                          (b)
  BADAS3_TEST_MODEL       from_pretrained directory of the packaged model         (b)
  BADAS3_TEST_GOLD_PRED   the shipped predictions.jsonl of the nuscenes camera-v0 run  (b)
  BADAS3_TEST_RESULTS_LOCAL, BADAS3_TEST_GOLDEN_TRAJ   the results repo's results_local/ and golden.json  (e)
  BADAS3_TEST_DEVKIT, BADAS3_TEST_KITTI_POSES          the KITTI odometry devkit and sequence-03 poses  (a)
  BADAS3_TEST_REF_SRC     the reference stack's src/ holding badas_autonomy      (a)

  a. metrics parity: compute_metrics vs bench.compute_metrics (the vendored
     benchmarks/future_trajectory/harness/upstream/bench.py), window_error vs ego_bench metrics,
     exact; KITTI devkit port vs kitti_odometry (when that repo is present).
  b. run.py trajectory task on the first 8 local nuScenes windows, fp32, head speed: n_ok = 8 and
     every top-mode prediction within 0.7 m of the golden camera-v0 run (bf16 autocast).
  c. WindowWriter round-trip through V3Manifest.
  d. (the PhysicalAI V3 sets are the physicalai adapter's: tests/test_datasets.py)
  e. golden.py reproduces a shipped golden cell from the local result files.
  f. the ncap task: the dump's post-processing and schema against one recorded window, offline
     (tests/data/ncap/); the model itself against the same window when the package and a GPU are there.
"""
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from badas3.eval import metrics as M  # noqa: E402
from badas3.eval import formats as W  # noqa: E402

ROOT = os.path.dirname(HERE)
HARNESS = os.path.join(ROOT, "benchmarks", "future_trajectory", "harness", "upstream")   # the vendored metric
EGO_REF = os.path.join(ROOT, "reference", "ego_bench")
DEVKIT = os.environ.get("BADAS3_TEST_DEVKIT", "")
KITTI_POSES = os.environ.get("BADAS3_TEST_KITTI_POSES", "")
REF_SRC = os.environ.get("BADAS3_TEST_REF_SRC", "")
V3 = os.environ.get("BADAS3_TEST_V3", "")
MODEL = os.environ.get("BADAS3_TEST_MODEL", "")
GOLD_PRED = os.environ.get("BADAS3_TEST_GOLD_PRED", "")
RESULTS_LOCAL = os.environ.get("BADAS3_TEST_RESULTS_LOCAL", "")
GOLDEN_TRAJ = os.environ.get("BADAS3_TEST_GOLDEN_TRAJ", "")


# ============================================================================ a. metrics parity
def test_trajectory_metrics_bit_exact():
    assert os.path.exists(os.path.join(HARNESS, "bench.py")), "the vendored bench.py is part of the checkout"
    sys.dont_write_bytecode = True      # a __pycache__ under upstream/ would fail its MANIFEST.json check
    sys.path.insert(0, HARNESS)
    import bench as ref
    rng = np.random.default_rng(0)
    for _ in range(300):
        K, T = int(rng.integers(1, 8)), int(rng.integers(1, 70))
        pred = rng.normal(size=(K, T, 2)) * 10
        gt = rng.normal(size=(64, 2)) * 10
        for hz in (10.0, 5.0, 2.0):
            assert M.compute_metrics(pred, gt, K, hz) == ref.compute_metrics(pred, gt, K, hz)
    assert M.HORIZON_S == ref.HORIZON_S


def test_ego_metrics_bit_exact():
    if not os.path.exists(os.path.join(EGO_REF, "metrics.py")):
        pytest.skip("reference implementation not available")
    sys.path.insert(0, EGO_REF)
    import metrics as ref
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = int(rng.integers(3, 130))
        p = rng.normal(size=(n, 2)) * 5
        g = rng.normal(size=(n, 2)) * 5 + rng.normal(size=2) * 20
        for mode in ("none", "se3", "sim3"):
            assert M.window_error(p, g, mode) == ref.window_error(p, g, mode)
    rows = [{"k": float(v)} for v in rng.normal(size=50)]
    assert M.aggregate(rows, "k") == ref.aggregate(rows, "k")


def test_kitti_devkit_port():
    poses = KITTI_POSES
    if not (os.path.exists(os.path.join(DEVKIT, "kitti_odometry.py")) and os.path.exists(poses)):
        pytest.skip("devkit or KITTI poses not found")
    sys.path.insert(0, DEVKIT)
    from kitti_odometry import KittiEvalOdom
    rng = np.random.default_rng(2)
    gt = np.loadtxt(poses).reshape(-1, 3, 4)
    pr = gt.copy(); pr[:, :, 3] += np.cumsum(rng.normal(size=(len(gt), 3)) * 0.05, 0)
    ev = KittiEvalOdom()
    d = {i: np.vstack([gt[i], [0, 0, 0, 1]]) for i in range(len(gt))}
    p = {i: np.vstack([pr[i], [0, 0, 0, 1]]) for i in range(len(gt))}
    t, r = ev.compute_overall_err(ev.calc_sequence_errors(d, p))
    mine = M.KittiDevkitScorer().score(gt, pr)
    assert abs(mine["t_rel_pct"] - t * 100) < 1e-9
    assert abs(mine["r_rel_deg_per_100m"] - r / np.pi * 180 * 100) < 1e-9
    assert abs(mine["ate_m"] - ev.compute_ATE(d, p)) < 1e-9


def test_past_pose_history_matches_reference():
    src = REF_SRC
    if not (os.path.exists(src) and os.path.exists(f"{V3}/nuscenes/manifest.parquet")):
        pytest.skip("reference implementation or local data not available")
    sys.path.insert(0, src)
    from badas_autonomy.core.data.representations import repr_G_se3
    m = W.V3Manifest(f"{V3}/nuscenes", limit=8)
    for i in range(len(m)):
        w = m[i]
        assert np.array_equal(w.past_pose_ego, repr_G_se3(w.present, w.future)[:20])
        assert abs(w.v0_sensor - float(np.linalg.norm(w.present[-1, :2] - w.present[-2, :2]) / 0.1)) < 1e-12


# ============================================================================ b. run.py vs golden predictions
@pytest.mark.skipif(not os.path.exists(MODEL) or not os.path.exists(GOLD_PRED), reason="BADAS3_TEST_MODEL or BADAS3_TEST_GOLD_PRED not set")
def test_run_trajectory_matches_golden(tmp_path):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from badas3.eval.run import RunConfig
    from badas3.eval.tasks.trajectory import run_trajectory
    out = tmp_path / "traj.json"
    cfg = RunConfig(model=MODEL, set_name="nuscenes", root=V3, task="trajectory", speed_source="head", out=str(out),
                    limit=8, device="cuda:0", dtype="fp32", batch_size=4)
    summary = run_trajectory(cfg)
    assert summary["n_ok"] == 8 and summary["n_skip"] == 0 and summary["K"] == 6
    assert {"model", "dataset", "K", "n_ok", "n_skip", "elapsed_s", "manifest", "metrics", "skipped"} <= set(summary)
    assert "minade6_6.4s" in summary["metrics"] and "minfde6_1.0s_std" in summary["metrics"]
    gold = {}
    for line in open(GOLD_PRED):
        j = json.loads(line)
        gold[(j["uuid"], j["window_idx"])] = np.asarray(j["modes_xy"], np.float32).reshape(j["K"], j["T"], 2)
    pred_file = tmp_path / "preds_traj" / "predictions.jsonl"
    n = 0
    for line in open(pred_file):
        j = json.loads(line)
        p = np.asarray(j["modes_xy"], np.float32).reshape(j["K"], j["T"], 2)
        assert p.shape == (6, 64, 2)
        g = gold[(j["uuid"], j["window_idx"])]
        assert np.abs(p[0] - g[0]).max() < 0.7, (j["uuid"], np.abs(p[0] - g[0]).max())
        n += 1
    assert n == 8
    ledger = [json.loads(l) for l in open(tmp_path / "traj.jsonl")]
    assert len(ledger) == 8 and all("minade6_6.4s" in r and "uuid" in r for r in ledger)


# ============================================================================ c. WindowWriter round-trip
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_window_writer_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    present = np.zeros((20, 7)); present[:, 6] = 1.0
    present[:, 0] = np.arange(20) * 0.5
    future = np.zeros((64, 7)); future[:, 6] = 1.0
    future[:, 0] = 10.0 + np.arange(1, 65) * 0.5; future[:, 1] = 0.01 * np.arange(1, 65) ** 2
    frames = [rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8) for _ in range(16)]
    with W.WindowWriter(tmp_path / "toy", clip_style="uuid_w") as wr:
        wr.add("abc", 3, frames, present, future, extra={"anchor_s": 5.0})
        assert wr.has("abc", 3) and not wr.has("abc", 4)
        with pytest.raises(ValueError):
            wr.add("bad", 0, frames, present + 1.0, future)             # present[0] not the identity
        with pytest.raises(ValueError):
            wr.add("bad", 1, frames[:15], present, future)             # wrong frame count
    m = W.V3Manifest(tmp_path / "toy")
    assert len(m) == 1 and m.columns[:5] == list(W.BASE_COLS) and "anchor_s" in m.columns
    w = m[0]
    assert w.uuid == "abc" and w.window_idx == 3 and w.row["anchor_s"] == 5.0
    assert w.mp4_path.endswith("clips/abc_w03.mp4") and os.path.exists(w.mp4_path)
    assert np.array_equal(w.present, present) and np.array_equal(w.future, future)
    fr = w.frames()
    assert len(fr) == 16 and fr[0].shape == (256, 256, 3)
    assert np.array_equal(w.gt_xy, future[:, :2])
    # resume: reopening keeps the row and skips the clip
    wr2 = W.WindowWriter(tmp_path / "toy", clip_style="uuid_w")
    assert len(wr2) == 1 and wr2.has("abc", 3)
    rep = W.validate_set(tmp_path / "toy")
    assert rep["n_windows"] == 1 and rep["missing_clips"] == 0 and rep["decoded"][0] == [16, 256, 256]
    # ego-bench view of the same window
    ew = w.ego_window()
    assert ew.t.shape == (16,) and ew.t[-1] == 0.0 and ew.gt_xy.shape == (16, 2)
    assert np.allclose(ew.gt_xy[-1], 0.0)


def test_pose_helpers():
    rng = np.random.default_rng(4)
    yaw = rng.uniform(-np.pi, np.pi, 84)
    q = W.yaw_to_quat(yaw)
    assert np.allclose(W.quat_to_yaw(q), yaw)
    pos = np.cumsum(rng.normal(size=(84, 3)), 0) + 1000.0
    present, future = W.window_poses_from_track(pos, yaw)
    assert present.shape == (20, 7) and future.shape == (64, 7)
    assert np.allclose(present[0], [0, 0, 0, 0, 0, 0, 1])
    poses = np.concatenate([present, future])
    again = W.rebase_se3_to_frame0(poses)
    assert np.allclose(again, poses, atol=1e-9)                       # already in frame 0: a no-op
    ego = W.ego_to_window_frame(np.zeros((6, 64, 2)), present)
    assert np.allclose(ego[:, :, 0], present[-1, 0]) and np.allclose(ego[:, :, 1], present[-1, 1])


# ============================================================================ e. golden assembly
@pytest.mark.skipif(not (os.path.isdir(RESULTS_LOCAL) and os.path.exists(GOLDEN_TRAJ)), reason="BADAS3_TEST_RESULTS_LOCAL or BADAS3_TEST_GOLDEN_TRAJ not set")
def test_golden_reproduces_shipped_cell(tmp_path):
    from badas3.eval.golden import build_golden
    g = build_golden(RESULTS_LOCAL, "future_trajectory", str(tmp_path / "golden.json"))
    ref = json.load(open(GOLDEN_TRAJ))
    mine = g["models"]["badas_f2_camv0"]["results"]["nuscenes"]
    theirs = ref["models"]["BADAS-3.0 video, camera v0"]["results"]["nuscenes"]
    assert mine["metrics"] == theirs["metrics"]
    assert mine["n_ok"] == theirs["n_ok"] and mine["n_windows"] == theirs["n_windows"] and mine["coverage"] == theirs["coverage"]
    assert mine["manifest"] == theirs["manifest"] and mine["source_file"] == theirs["source_file"]
    fs = g["models"]["badas_f2_camv0_fewshot"]["results"]["av2-sensor"]
    assert fs["partial"] is True and fs["n_ok"] == 139                # the 139/150 cell is flagged partial
    assert (tmp_path / "golden.json").exists()


# ============================================================================ f. the ncap task
NCAP_FIX = os.path.join(HERE, "data", "ncap")


def _ncap_fixture():
    """One window of the 75 deg dashcam rig, recorded on the L4 box with the previous dump script
    (redump/dump_hf.py) at badas3 3.2.0 (190525d9): the clip, the manifest row, the commit time, the
    model's raw outputs for the window (K logits, K x 64 x 2 plans in the anchor frame, risk) and the
    plan that script wrote (`pred_xy`, window frame). `fixture.json` is that record."""
    with open(os.path.join(NCAP_FIX, "fixture.json")) as fh:
        return json.load(fh)


def _ncap_manifest(tmp_path, fx):
    import pandas as pd
    man = tmp_path / "dump_manifest.parquet"
    pd.DataFrame([{"uuid": fx["uuid"], "window_idx": fx["window_idx"], "mp4_path": f"x/{fx['uuid']}_c{fx['window_idx']:03d}.mp4",
                   "present_pose_ego": np.asarray(fx["present"]).tolist(), "future_pose_ego": np.asarray(fx["future"]).tolist()}]
                 ).to_parquet(man, index=False)
    clips = tmp_path / "clips"
    clips.mkdir()
    import shutil
    shutil.copy(os.path.join(NCAP_FIX, "window.mp4"), clips / f"{fx['uuid']}_c{fx['window_idx']:03d}.mp4")
    (tmp_path / "windows.csv").write_text(f"uuid,window_idx,commit_time\n{fx['uuid']},{fx['window_idx']},{fx['commit_time']!r}\n")
    return man, clips, tmp_path / "windows.csv"


class _RecordedRunner:
    """Stands in for BADAS3Runner: returns the model outputs recorded for the fixture window."""
    def __init__(self, fx):
        import torch
        self.device = torch.device("cpu")
        self.fx = fx

    def pixels(self, frames):
        import torch
        assert len(frames) == 1 and len(frames[0]) == 16        # the clip decoded to the 16-frame contract
        return torch.zeros(1)

    def forward(self, x, speed_source, speed, past):
        import torch
        from types import SimpleNamespace
        assert speed_source == "sensor"
        assert abs(float(speed[0]) - self.fx["v0"]) < 1e-6 and tuple(past.shape) == (1, 20, 7)
        return SimpleNamespace(trajectory_logits=torch.tensor([self.fx["logits"]], dtype=torch.float32),
                               trajectory_xy=torch.tensor([self.fx["xy"]], dtype=torch.float32),
                               risk_prob=torch.tensor([self.fx["risk"]], dtype=torch.float32))


def test_ncap_dump_postprocessing_matches_recorded_window(tmp_path):
    """Offline: the shipped-schema preds and the plan the previous dump script wrote for this window."""
    from badas3.eval.tasks import ncap
    fx = _ncap_fixture()
    man, clips, wcsv = _ncap_manifest(tmp_path, fx)
    wins = ncap.load_windows(man, clips, wcsv)
    assert len(wins) == 1 and wins[0][1] == fx["commit_time"]
    preds, modes = ncap.dump_windows(_RecordedRunner(fx), wins, "badas3_3_2_0", batch_size=8, log=lambda s: None)
    assert list(preds.columns) == ["uuid", "window_idx", "model", "goal_conditioned", "pred_xy", "commit_time"]
    r = preds.iloc[0]
    assert (r.uuid, r.window_idx, r.model, r.goal_conditioned, r.commit_time) == (
        fx["uuid"], fx["window_idx"], "badas3_3_2_0_argmax", False, fx["commit_time"])
    got = np.asarray(r.pred_xy)
    assert got.shape == (64, 2) and np.array_equal(got, np.asarray(fx["pred_xy"]))       # exact, not close
    assert modes.iloc[0]["argmax"] == int(np.argmax(fx["logits"])) and modes.iloc[0].model == "badas3_3_2_0"
    assert modes.iloc[0].v0 == np.float32(fx["v0"]) and list(modes.columns) == ["uuid", "window_idx", "model", "argmax", "logits", "v0", "risk"]


@pytest.mark.skipif(not os.environ.get("BADAS3_NCAP_MODEL"), reason="BADAS3_NCAP_MODEL (package dir or hub id) not set")
def test_ncap_dump_matches_recorded_window_with_the_model(tmp_path):
    """The package on a GPU against the recorded plan: the same candidate, within the spread two stacks show."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from badas3.eval.tasks import ncap
    from badas3.eval.run import BADAS3Runner
    fx = _ncap_fixture()
    man, clips, wcsv = _ncap_manifest(tmp_path, fx)
    runner = BADAS3Runner(os.environ["BADAS3_NCAP_MODEL"], "cuda:0", "bf16", revision=os.environ.get("BADAS3_NCAP_REVISION"))
    preds, modes = ncap.dump_windows(runner, ncap.load_windows(man, clips, wcsv), "badas3_3_2_0", batch_size=1, log=lambda s: None)
    assert modes.iloc[0]["argmax"] == int(np.argmax(fx["logits"]))
    assert np.abs(np.asarray(preds.iloc[0].pred_xy) - np.asarray(fx["pred_xy"])).max() < 0.5


def test_ncap_scorer_refuses_when_absent(tmp_path):
    from badas3.eval.tasks import ncap
    with pytest.raises(SystemExit) as e:
        ncap.resolve_scorer(str(tmp_path / "nope"))
    assert "vendored scorer" in str(e.value) and "--scorer" in str(e.value) and "checkout" in str(e.value)
    if (ncap.default_scorer() / "MANIFEST.json").is_file():          # a checkout: the default is found
        assert ncap.resolve_scorer(None) == ncap.default_scorer()


def test_ncap_cli_arguments():
    import argparse
    from badas3.eval.run import TASKS, add_run_args, config_from_args
    ap = argparse.ArgumentParser(); add_run_args(ap)
    cfg = config_from_args(ap.parse_args(["--task", "ncap", "--root", "r", "--row", "badas3_3_2_0", "--out", "o"]))
    assert (cfg.model, cfg.dtype, cfg.stages, cfg.revision) == ("nexar-ai/badas-3.0", "bf16", None, None)
    with pytest.raises(SystemExit):
        config_from_args(ap.parse_args(["--task", "ncap", "--root", "r", "--out", "o"]))       # no --row
    # the other tasks keep their contract: --model and --set are required, fp32 by default (trajectory defaults
    # --model to the packaged model, test_trajectory_cli_defaults_to_the_audited_weights)
    with pytest.raises(SystemExit):
        config_from_args(ap.parse_args(["--task", "ego_pose_2s", "--root", "r", "--out", "o", "--set", "s"]))
    with pytest.raises(SystemExit):
        config_from_args(ap.parse_args(["--root", "r", "--out", "o"]))                          # trajectory: no --set
    cfg = config_from_args(ap.parse_args(["--model", "m", "--set", "s", "--root", "r", "--out", "o"]))
    assert (cfg.task, cfg.dtype) == ("trajectory", "fp32") and "ncap" in TASKS


# ============================================================================ g. the trajectory task as the level 2 path
def test_trajectory_cli_defaults_to_the_audited_weights():
    import argparse
    from badas3.eval.run import TRAJECTORY_WEIGHTS_REVISION, add_run_args, config_from_args
    ap = argparse.ArgumentParser(); add_run_args(ap)
    cfg = config_from_args(ap.parse_args(["--set", "nuscenes", "--root", "r", "--out", "o"]))
    assert (cfg.task, cfg.model, cfg.revision) == ("trajectory", "nexar-ai/badas-3.0", "3.10.0")
    assert cfg.revision == TRAJECTORY_WEIGHTS_REVISION
    cfg = config_from_args(ap.parse_args(["--set", "s", "--root", "r", "--out", "o", "--revision", "abc"]))
    assert cfg.revision == "abc"                                    # an explicit revision wins
    cfg = config_from_args(ap.parse_args(["--model", "m", "--set", "s", "--root", "r", "--out", "o"]))
    assert (cfg.model, cfg.revision) == ("m", None)                 # an explicit model is not given a revision
    with pytest.raises(SystemExit):
        config_from_args(ap.parse_args(["--task", "ego_pose_2s", "--set", "s", "--root", "r", "--out", "o"]))   # others still need --model


def test_trajectory_runner_gets_the_revision(monkeypatch, tmp_path):
    """The weights revision reaches BADAS3Runner; the runner passes it to both from_pretrained calls."""
    from badas3.eval import run as R
    from badas3.eval.tasks import trajectory as T
    seen = {}

    class Boom(Exception):
        pass

    def fake_runner(model, device, dtype, tf32, revision=None):
        seen.update(model=model, revision=revision)
        raise Boom

    class FakeManifest:
        dataset, manifest_path = "d", "m"
        def __init__(self, *a, **k): pass
        def __len__(self): return 0

    monkeypatch.setattr(T, "BADAS3Runner", fake_runner)
    monkeypatch.setattr(T, "V3Manifest", FakeManifest)
    cfg = R.RunConfig(model="nexar-ai/badas-3.0", set_name="s", root=str(tmp_path), out=str(tmp_path / "o.json"), revision="abc")
    with pytest.raises(Boom):
        R.TASKS["trajectory"](cfg)
    assert seen == {"model": "nexar-ai/badas-3.0", "revision": "abc"}


def test_trajectory_reads_only_a_prepared_set():
    """No code path of the trajectory task downloads a cut: the fetch stage and the operator repo default are gone."""
    from badas3.eval import run as R
    from badas3.eval.tasks import trajectory as T
    for mod in (R, T):
        assert not hasattr(mod, "fetch_trajectory_set") and not hasattr(mod, "TRAJECTORY_HF_REPO")
    src = open(T.__file__).read() + open(R.__file__).read()
    assert "snapshot(" not in src and "pins.operator" not in src


def test_fewshot_calibration_rules():
    """One helper for every task: N usable pairs in order, errors recorded, partial fits only where asked (the
    estimator itself is covered in tests/test_fewshot.py)."""
    from badas3.eval.tasks import calibrate_fewshot, gated_ratio_k
    head = {0: 10.0, 1: 0.05, 2: 8.0, 3: 12.0, 4: 9.0}       # window 1: head below 0.1 m/s, not used
    sensor = {0: 9.0, 1: 5.0, 2: 0.5, 3: 13.0, 4: 9.0}       # window 2: sensor below 1 m/s, not used
    k, used, fit = calibrate_fewshot(iter(range(5)), head.get, sensor.get, 2)
    assert used == 4 and fit == gated_ratio_k([10.0, 12.0], [9.0, 13.0]) and k == fit["k"]
    errs = []
    def boom(w):
        if w == 0:
            raise RuntimeError("x")
        return head[w]
    k, used, fit = calibrate_fewshot(iter(range(5)), boom, sensor.get, 2, on_error=lambda w, e: errs.append(w))
    assert errs == [0] and used == 5 and fit == gated_ratio_k([12.0, 9.0], [13.0, 9.0])
    assert calibrate_fewshot(iter(range(2)), head.get, sensor.get, 5, fit_partial=False)[:2] == (None, 2)
    assert calibrate_fewshot(iter(range(2)), head.get, sensor.get, 5)[0] == gated_ratio_k([10.0], [9.0])["k"] == 1.0
    it = iter(range(5))
    calibrate_fewshot(it, head.get, sensor.get, 1)
    assert next(it) == 1                                      # the scored windows continue where calibration stopped


def test_cli_run_fails_when_no_window_scored(monkeypatch):
    """A cell where every window errors must not exit 0 with an n_ok=0 summary."""
    import argparse
    from badas3.eval import __main__ as cli
    from badas3.eval import run as run_mod
    monkeypatch.setattr(run_mod, "config_from_args", lambda a: argparse.Namespace(task="trajectory"))
    monkeypatch.setitem(run_mod.TASKS, "trajectory", lambda cfg: {"n_ok": 0, "n_skip": 3, "skipped": [{"uuid": "u", "error": "boom"}]})
    with pytest.raises(SystemExit, match="no window scored"):
        cli.cmd_run(argparse.Namespace())
    monkeypatch.setitem(run_mod.TASKS, "trajectory", lambda cfg: {"n_ok": 5, "n_skip": 0, "skipped": []})
    cli.cmd_run(argparse.Namespace())


def test_the_pinned_weights_are_checked_by_content(tmp_path, monkeypatch):
    """A run at the pinned tag hashes model.safetensors before loading and stops when the tag names other weights;
    any other model or revision is not checked."""
    import hashlib
    import huggingface_hub
    from badas3.eval import model as M
    f = tmp_path / "model.safetensors"
    f.write_bytes(b"weights")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(f))
    monkeypatch.setattr(M, "_verified", {})
    assert M.verify_pinned_weights("some/dir", M.TRAJECTORY_WEIGHTS_REVISION) is None
    assert M.verify_pinned_weights(M.PACKAGE_REPO, "main") is None
    with pytest.raises(RuntimeError, match="no longer names the weights"):
        M.verify_pinned_weights(M.PACKAGE_REPO, M.TRAJECTORY_WEIGHTS_REVISION)
    monkeypatch.setattr(M, "WEIGHTS_SHA256", hashlib.sha256(b"weights").hexdigest())
    assert M.verify_pinned_weights(M.PACKAGE_REPO, M.TRAJECTORY_WEIGHTS_REVISION) == M.WEIGHTS_SHA256
