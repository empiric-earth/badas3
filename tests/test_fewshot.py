"""The few-shot calibration (badas3.eval.tasks): the estimator against its definition, the ego-pose distance pairs with
a stand-in runner, the fixed factor (--speed-factor), and what the result files record. Synthetic, CPU only."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from badas3.eval.tasks import calibrate_fewshot, fewshot_record, gated_ratio_k


def _reference(pred, true, z=2.0):
    """The definition, written out with numpy: (k, k_hat, se, n)."""
    p, g = np.asarray(pred, float), np.asarray(true, float)
    n = len(p)
    k_hat = g.sum() / p.sum()
    se = math.sqrt(n / (n - 1) * np.sum((g - k_hat * p) ** 2)) / p.sum()
    return (1.0 if abs(k_hat - 1) <= z * se else (n * k_hat + 1) / (n + 1)), k_hat, se, n


# ============================================================================ the estimator
def test_one_rule_and_one_fixed_factor_flag():
    import argparse
    from badas3 import calibration as C
    from badas3.eval.run import RunConfig, add_run_args, config_from_args
    assert (C.RULE, C.RULE_VERSION) == ("gated-ratio", 2) and not hasattr(RunConfig(model="m", set_name="s", root="r"), "fewshot_rule")
    fit = gated_ratio_k([2.0, 4.0], [3.0, 6.0])
    assert (fit["rule"], fit["rule_version"]) == (C.RULE, C.RULE_VERSION)
    ap = argparse.ArgumentParser(); add_run_args(ap)
    base = ["--model", "m", "--set", "s", "--root", "r", "--out", "o.json"]
    assert config_from_args(ap.parse_args(base)).speed_factor is None
    assert config_from_args(ap.parse_args(base + ["--speed-source", "fewshot", "--speed-factor", "1.1"])).speed_factor == 1.1
    assert config_from_args(ap.parse_args(base + ["--task", "speed", "--speed-factor", "1.1"])).speed_factor == 1.1
    for extra in (["--speed-factor", "1.1"], ["--speed-source", "fewshot", "--speed-factor", "1.1", "--profile", "p.json"]):
        with pytest.raises(SystemExit, match="speed-factor"):                 # not on a head row; not beside a profile
            config_from_args(ap.parse_args(base + extra))
    for gone in (["--fewshot-rule", "gated-ratio"], ["--fewshot-k", "1.1"]):
        with pytest.raises(SystemExit):
            ap.parse_args(base + gone)


def test_gate_open_applies_the_pseudo_observation():
    rng = np.random.default_rng(0)
    p = rng.uniform(3, 15, 10); g = 1.30 * p + rng.normal(0, 0.3, 10)
    fit = gated_ratio_k(list(p), list(g))
    k, k_hat, se, n = _reference(p, g)
    assert fit["gate_closed"] is False and fit["rule"] == "gated-ratio" and fit["n"] == n == 10
    assert fit["k_hat"] == pytest.approx(k_hat, rel=1e-12) and fit["se"] == pytest.approx(se, rel=1e-12)
    assert fit["k"] == pytest.approx(k, rel=1e-12) == pytest.approx((10 * k_hat + 1) / 11, rel=1e-12)
    assert abs(fit["k"] - 1) < abs(fit["k_hat"] - 1)                 # one pseudo-observation at 1 pulls toward zero-shot


def test_gate_closed_keeps_zero_shot():
    rng = np.random.default_rng(1)
    p = rng.uniform(3, 15, 10); g = 1.01 * p + rng.normal(0, 0.8, 10)
    fit = gated_ratio_k(list(p), list(g))
    _, k_hat, se, _ = _reference(p, g)
    assert abs(k_hat - 1) <= 2 * se and fit["gate_closed"] is True and fit["k"] == 1.0
    assert fit["k_hat"] == pytest.approx(k_hat) and fit["se"] == pytest.approx(se)   # the estimate is still recorded


def test_gate_boundary_and_z():
    p, g = [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.4, 1.4]              # k_hat 1.2, se = sqrt(4/3 * 0.16) / 4 = 0.11547
    fit = gated_ratio_k(p, g)
    assert fit["k_hat"] == pytest.approx(1.2) and fit["se"] == pytest.approx(math.sqrt(4 / 3 * 0.16) / 4)
    assert fit["gate_closed"] is True and fit["k"] == 1.0           # 0.2 <= 2 * 0.1155
    open_ = gated_ratio_k(p, g, z=1.5)
    assert open_["gate_closed"] is False and open_["k"] == pytest.approx((4 * 1.2 + 1) / 5)
    exact = gated_ratio_k([2.0, 4.0], [3.0, 6.0])                    # no residual: se 0, the gate opens on any offset
    assert exact["se"] == 0.0 and exact["gate_closed"] is False and exact["k"] == pytest.approx((2 * 1.5 + 1) / 3)
    same = gated_ratio_k([2.0, 4.0], [2.0, 4.0])                     # k_hat exactly 1: closed (<=), k = 1
    assert same["gate_closed"] is True and same["k"] == 1.0 and same["k_hat"] == 1.0


@pytest.mark.parametrize("pred,true", [([], []), ([5.0], [9.0]), ([0.0, 0.0], [3.0, 4.0])])
def test_fewer_than_two_pairs_or_zero_sum_is_zero_shot(pred, true):
    fit = gated_ratio_k(pred, true)
    assert fit == dict(rule="gated-ratio", rule_version=2, k=1.0, k_hat=None, se=None, n=len(pred), gate_closed=True, min_effect=0.05)
    json.dumps(fit, allow_nan=False)                                 # nothing non-finite reaches a result file


def test_ratio_of_sums_weights_by_speed_not_by_window():
    p = [1.0, 1.0, 20.0]; g = [1.5, 1.5, 20.0]                     # two slow windows read 50 % low, one fast one exact
    fit = gated_ratio_k(p, g, z=0.0)
    assert fit["k_hat"] == pytest.approx(23.0 / 22.0)                # geometric mean of the ratios would be 1.31
    assert math.exp(sum(math.log(b / a) for a, b in zip(p, g)) / 3) == pytest.approx(1.5 ** (2 / 3))


# ============================================================================ the window loop, both rules
HEAD = {0: 10.0, 1: 0.05, 2: 8.0, 3: 12.0, 4: 9.0, 5: 7.0, 6: 11.0}     # window 1: head below 0.1 m/s
SENSOR = {0: 13.0, 1: 5.0, 2: 0.5, 3: 15.5, 4: 11.8, 5: 9.0, 6: 14.4}   # window 2: sensor below 1 m/s


def test_valid_count_collects_usable_pairs_in_order():
    it = iter(range(7))
    k, used, fit = calibrate_fewshot(it, HEAD.get, SENSOR.get, 3)
    ref = _reference([10.0, 12.0, 9.0], [13.0, 15.5, 11.8])
    assert used == 5 and next(it) == 5                               # windows 0-4 consumed, scoring continues at 5
    assert (k, fit["k_hat"], fit["se"], fit["n"]) == pytest.approx(ref) and fit["k"] == k and fit["gate_closed"] is False
    # too few usable windows: a partial fit (trajectory) or None (the ego tasks keep k = 1); the fit is still described
    k, used, fit = calibrate_fewshot(iter(range(4)), HEAD.get, SENSOR.get, 5)
    assert used == 4 and fit["n"] == 2 and k == pytest.approx(_reference([10.0, 12.0], [13.0, 15.5])[0])
    k, used, fit = calibrate_fewshot(iter(range(4)), HEAD.get, SENSOR.get, 5, fit_partial=False)
    assert (k, used, fit["k"], fit["n"]) == (None, 4, None, 2)
    assert calibrate_fewshot(iter(range(1)), HEAD.get, SENSOR.get, 5)[0] == 1.0     # one pair: k = 1
    assert calibrate_fewshot(iter(range(7)), HEAD.get, SENSOR.get, 0)[:2] == (1.0, 0)


def test_windows_count_takes_exactly_the_first_n():
    k, used, fit = calibrate_fewshot(iter(range(7)), HEAD.get, SENSOR.get, 4, count="windows")
    assert used == 4 and fit["n"] == 2 and k == pytest.approx(_reference([10.0, 12.0], [13.0, 15.5])[0])
    k, used, fit = calibrate_fewshot(iter([1, 2]), HEAD.get, SENSOR.get, 2, count="windows")
    assert (k, used, fit["n"], fit["gate_closed"]) == (1.0, 2, 0, True)             # none usable: zero-shot


def test_head_errors_are_recorded_and_skipped():
    errs = []
    def boom(w):
        if w == 0:
            raise RuntimeError("x")
        return HEAD[w]
    k, used, fit = calibrate_fewshot(iter(range(7)), boom, SENSOR.get, 2, on_error=lambda w, e: errs.append(w))
    assert errs == [0] and used == 5 and fit["n"] == 2 and k == pytest.approx(_reference([12.0, 9.0], [15.5, 11.8])[0])
    with pytest.raises(RuntimeError):
        calibrate_fewshot(iter(range(7)), boom, SENSOR.get, 2)


def test_fewshot_record():
    fit = gated_ratio_k([2.0, 4.0], [3.0, 6.0])
    assert fewshot_record(fit["k"], fit) == {**fit, "pairs": "speed"}
    assert fewshot_record(1.0, {**fit, "k": None}, "distance")["k"] == 1.0          # no fit: the k the row ran with


# ============================================================================ the tasks, with stand-in runners
def _arc_window(i, speed):
    """A 16-frame 2 s window (8 Hz) on a 60 m arc at `speed` m/s, ending at the origin."""
    from badas3.eval.formats import Window
    t = np.arange(-15, 1) / 8.0
    a = speed * t / 60.0
    return Window(key=f"w{i:02d}", dataset="s", frames=[np.zeros((4, 4, 3), np.uint8)] * 16, t=t,
                  gt_xy=np.stack([60.0 * np.sin(a), 60.0 * (1 - np.cos(a))], 1))


SPEEDS = [6.0, 0.4, 9.0, 12.0, 5.0, 7.5, 3.0, 10.0, 8.0, 4.0, 11.0] + [6.0, 9.0, 12.0]    # window 1 does not move: unusable
SHORT = 1.25                                                          # the stand-in track is 1.25x too short at k = 1


class _PoseRunner:
    """Stands in for BADAS3Runner: the speed head reads 10 % high everywhere (sensor 8 m/s, see _patch_pose)."""
    def speed_head(self, frames):
        return 1.1 * 8.0


def _pose_cfg(tmp_path, task, **kw):
    from badas3.eval.run import RunConfig
    return RunConfig(model="m", set_name="s", root=str(tmp_path), task=task, speed_source="fewshot",
                     out=str(tmp_path / f"{task}.json"), **kw)


def _patch_pose(monkeypatch, runner):
    from badas3.eval.tasks import ego_pose as E
    wins = [_arc_window(i, v) for i, v in enumerate(SPEEDS)]
    calls = []
    def source(cfg, with_frames=True):
        return iter(wins), "v3"
    def predict(r, w, speed_source, k=1.0, *a):
        calls.append((w.key, speed_source, k))
        return w.gt_xy / SHORT * (k if speed_source == "fewshot" else 1.0)
    monkeypatch.setattr(E, "_ego_source", source)
    monkeypatch.setattr(E, "_sensor_v0", lambda w, j=-1: 8.0)
    for name in ("predict_window_2s", "predict_sequence_chain", "predict_sequence_stitcher"):
        monkeypatch.setattr(E, name, predict)
    return E, calls


@pytest.mark.parametrize("task,assembly", [("ego_pose_2s", "stitcher"), ("ego_pose_long", "stitcher"), ("ego_pose_long", "chain")])
def test_pose_rows_calibrate_on_their_own_zero_shot_track(tmp_path, monkeypatch, task, assembly):
    """gated-ratio: pairs (true path / similarity scale of the row's own k = 1 track, true path), per second."""
    E, calls = _patch_pose(monkeypatch, _PoseRunner())
    run = E.run_ego_pose_2s if task == "ego_pose_2s" else E.run_ego_pose_long
    res = run(_pose_cfg(tmp_path, task, assembly=assembly), runner=_PoseRunner())
    fs = res["_run"]["fewshot"]
    n_cal = res["_run"]["calibration_windows" if task == "ego_pose_2s" else "calibration_segments"]
    assert n_cal == 11 and fs["n"] == 10 and fs["pairs"] == "distance" and (fs["rule"], fs["rule_version"]) == ("gated-ratio", 2)
    assert fs["k_hat"] == pytest.approx(SHORT, rel=1e-9) and fs["se"] == pytest.approx(0.0, abs=1e-9) and fs["gate_closed"] is False
    assert fs["k"] == res["_run"]["fewshot"]["k"] == pytest.approx((10 * SHORT + 1) / 11, rel=1e-9)
    # calibration ran the row's own predictor zero-shot (head, k = 1) on the 11 consumed windows; the other 3 are scored with k
    assert calls[:11] == [(f"w{i:02d}", "head", 1.0) for i in range(11)]
    assert [(c[0], c[1]) for c in calls[11:]] == [(f"w{i:02d}", "fewshot") for i in (11, 12, 13)] and calls[11][2] == fs["k"]
    cell = res["s/badas:stitcher_fewshot" if (task, assembly) == ("ego_pose_long", "stitcher") else "s/badas:fewshot"]
    assert cell["n"] == 3 and cell["scale"]["median"] == pytest.approx(SHORT / fs["k"], rel=1e-6)
    json.loads(json.dumps(res["_run"], allow_nan=False))


def test_pose_gate_closed_and_fixed_k_are_recorded(tmp_path, monkeypatch):
    E, _ = _patch_pose(monkeypatch, _PoseRunner())
    rng = np.random.default_rng(3)
    noise = iter(1.0 + rng.normal(0, 0.2, 100))
    monkeypatch.setattr(E, "predict_window_2s", lambda r, w, src, k=1.0: w.gt_xy * (next(noise) if src == "head" else k))
    res = E.run_ego_pose_2s(_pose_cfg(tmp_path, "ego_pose_2s"), runner=_PoseRunner())
    fs = res["_run"]["fewshot"]
    assert fs["gate_closed"] is True and fs["k"] == res["_run"]["fewshot"]["k"] == 1.0 and abs(fs["k_hat"] - 1) <= 2 * fs["se"]
    res = E.run_ego_pose_2s(_pose_cfg(tmp_path, "ego_pose_2s", speed_factor=1.2), runner=_PoseRunner())
    assert res["_run"]["fewshot"] == {"rule": "fixed", "k": 1.2} and res["_run"]["calibration_windows"] == 0
    cfg = _pose_cfg(tmp_path, "ego_pose_2s"); cfg.speed_source = "head"
    assert E.run_ego_pose_2s(cfg, runner=_PoseRunner())["_run"]["fewshot"] is None


def test_pose_rows_with_too_few_usable_windows_stay_zero_shot(tmp_path, monkeypatch):
    E, _ = _patch_pose(monkeypatch, _PoseRunner())
    res = E.run_ego_pose_2s(_pose_cfg(tmp_path, "ego_pose_2s", fewshot_n=20), runner=_PoseRunner())
    fs = res["_run"]["fewshot"]
    assert res["_run"]["fewshot"]["k"] == fs["k"] == 1.0 and fs["n"] == 13 and res["s/badas:fewshot"]["n"] == 0


def _speed_run(tmp_path, monkeypatch, ratio, **kw):
    from badas3.eval.run import RunConfig
    from badas3.eval.tasks import speed as S
    wins = [SimpleNamespace(key=f"s:{i:02d}", frames=[i] * 16, t=np.array([-0.125, 0.0]),
                            gt_xy=np.array([[-(2.0 + i) * 0.125, 0.0], [0.0, 0.0]])) for i in range(16)]
    wins[2].gt_xy = wins[2].gt_xy * 0.01                             # window 2 does not move: unusable
    monkeypatch.setattr(S, "_ego_windows", lambda cfg, with_frames=True: (iter(wins), "v3"))
    monkeypatch.setattr(S, "bgr_to_rgb", lambda f: f)
    runner = SimpleNamespace(speed_head=lambda frames: (2.0 + frames[0]) / ratio)
    cfg = RunConfig(model="m", set_name="s", root=str(tmp_path), task="speed", out=str(tmp_path / "speed.json"), **kw)
    return S.run_speed(cfg, runner=runner)


def test_speed_task_records_the_fit_and_scores_windows_after_the_first_ten(tmp_path, monkeypatch):
    res = _speed_run(tmp_path, monkeypatch, 1.2)
    cell, fs = res["s/badas:speed_fewshot"], res["_run"]["fewshot"]
    assert fs == cell["fewshot"] and fs["rule"] == "gated-ratio" and fs["pairs"] == "speed" and fs["n"] == 9
    assert fs["k_hat"] == pytest.approx(1.2) and fs["gate_closed"] is False
    assert cell["k"] == res["_run"]["fewshot"]["k"] == fs["k"] == pytest.approx((9 * 1.2 + 1) / 10)
    assert cell["calibration_windows"] == 10 and cell["n"] == 6 and res["s/badas:speed_head"]["n"] == 16
    assert all(r["v0_pred"] == r["v0_pred_zeroshot"] * r["k"] for r in cell["rows"])
    fixed = _speed_run(tmp_path, monkeypatch, 1.2, speed_factor=1.5)
    assert fixed["s/badas:speed_fewshot"]["k"] == 1.5 and fixed["_run"]["fewshot"] == {"rule": "fixed", "k": 1.5}


def test_trajectory_task_records_the_fit(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from badas3.eval.run import RunConfig
    from badas3.eval.tasks import trajectory as T
    gt = np.stack([np.arange(1, 65) * 0.8, np.zeros(64)], 1).astype(np.float32)

    class Win:
        def __init__(self, i):
            self.uuid, self.window_idx, self.key, self.gt_xy = f"u{i:02d}", 0, (f"u{i:02d}", 0), gt
            self.v0_sensor = 0.5 if i == 1 else 6.0 + i              # window 1 is not usable
        def frames(self, rgb=True):
            return self.v0_sensor / 1.3                              # the stand-in head reads 1.3x low
        def to_window_frame(self, xy):
            return xy

    class Manifest:
        dataset, manifest_path = "s", "manifest.parquet"
        def __init__(self, set_dir, limit=None):
            self.w = [Win(i) for i in range(15)]
        def __len__(self):
            return len(self.w)
        def __getitem__(self, i):
            return self.w[i]

    class Runner:
        device = torch.device("cpu")
        model = SimpleNamespace(trajectory_head=SimpleNamespace(selector=None))
        seen = []
        def speed_head(self, v):
            return v
        def pixels(self, frames):
            return torch.zeros(len(frames))
        def forward(self, x, speed_source, speed, past, k):
            self.seen.append((speed_source, k))
            b = len(x)
            return SimpleNamespace(trajectory_logits=torch.arange(6.0).repeat(b, 1), trajectory_base_logits=None,
                                   trajectory_xy=torch.from_numpy(gt).expand(b, 6, 64, 2).clone())

    monkeypatch.setattr(T, "V3Manifest", Manifest)
    out = tmp_path / "t.json"
    r = Runner()
    summary = T.run_trajectory(RunConfig(model="m", set_name="s", root=str(tmp_path), speed_source="fewshot", out=str(out)), runner=r)
    cfg, fs = summary["config"], summary["config"]["fewshot"]
    assert (fs["rule"], fs["rule_version"]) == ("gated-ratio", 2) and fs["pairs"] == "speed" and fs["n"] == 10
    assert cfg["calibration_windows"] == 11 and summary["n_ok"] == 4
    assert fs["k_hat"] == pytest.approx(1.3, rel=1e-6) and fs["gate_closed"] is False
    assert fs["k"] == pytest.approx((10 * 1.3 + 1) / 11, rel=1e-6) and r.seen[0] == ("fewshot", fs["k"])
    assert json.load(open(out))["config"]["fewshot"] == fs
    fixed = T.run_trajectory(RunConfig(model="m", set_name="s", root=str(tmp_path), speed_source="fewshot", out=str(out),
                                       speed_factor=1.1), runner=Runner())
    assert fixed["config"]["fewshot"] == {"rule": "fixed", "k": 1.1} and fixed["config"]["calibration_windows"] == 0
    head = T.run_trajectory(RunConfig(model="m", set_name="s", root=str(tmp_path), out=str(out)), runner=Runner())
    assert head["config"]["fewshot"] is None


# ============================================================================ reproduce
def test_reproduce_fits_with_the_one_rule_and_fixes_only_the_kitti_factor():
    """No reproduce step names a rule (there is one); the only fixed factor is the KITTI full-drive constant."""
    from pathlib import Path
    from badas3.eval import reproduce as RP
    fixed = []
    for arm in RP.ARMS:
        for level in RP.LEVELS:
            ctx = RP.Ctx(raw=Path("/raw"), work=Path("/work"), level=level)
            for st in RP.ARMS[arm].steps[level](ctx, list(RP.ARMS[arm].sets)):
                argv = [str(a) for a in st.argv]
                assert "--fewshot-rule" not in argv and "--fewshot-k" not in argv
                if "--speed-factor" in argv:
                    fixed.append((arm, level, argv[argv.index("--speed-factor") + 1], argv[argv.index("--speed-source") + 1]))
    assert fixed == [("kitti_full", "rerun", RP.KITTI_SPEED_FACTOR, "fewshot")] * 2 and RP.KITTI_SPEED_FACTOR == "1.077"
    root = Path(RP.__file__).resolve().parents[2]
    for sh in ("benchmarks/future_trajectory/rerun/run.sh", "benchmarks/future_trajectory/lens_matched/run.sh"):
        assert "FEWSHOT_RULE" not in (root / sh).read_text() and "--fewshot-rule" not in (root / sh).read_text()


def test_kitti_full_fewshot_needs_a_factor():
    from badas3.eval.tasks import fewshot_factor
    from badas3.profile import SourceProfile
    cfg = SimpleNamespace(task="kitti_full", profile=None, speed_factor=None, fit_only=False)
    with pytest.raises(ValueError, match="--speed-factor"):
        fewshot_factor(cfg, SourceProfile(name="kitti-full"), "track", None)
    cfg.speed_factor, prof = 1.077, SourceProfile(name="kitti-full")
    assert fewshot_factor(cfg, prof, "track", None) == (1.077, 0) and prof.calibration == {"track": {"rule": "fixed", "k": 1.077}}


def test_a_small_factor_is_not_applied_however_precise():
    """min_effect: a factor within 5 % of 1 keeps zero-shot even when it is many standard errors from 1."""
    from badas3.calibration import gated_ratio_k
    pred = [10.0, 12.0, 8.0, 15.0, 9.0, 11.0, 13.0, 7.0, 14.0, 10.0]
    small = gated_ratio_k(pred, [p * 1.04 for p in pred])
    assert small["k_hat"] == pytest.approx(1.04) and small["se"] < 1e-9 and small["gate_closed"] is True and small["k"] == 1.0
    large = gated_ratio_k(pred, [p * 1.06 for p in pred])
    assert large["gate_closed"] is False and large["k"] == pytest.approx((10 * 1.06 + 1) / 11)
    assert gated_ratio_k(pred, [p * 1.04 for p in pred], min_effect=0.0)["gate_closed"] is False
