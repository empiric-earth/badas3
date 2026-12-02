"""The ego-pose and speed tasks: the speed v0 metrics against the reference harness, the two window counts of the few-shot fit, and the re-scoring
of published per-window outputs. Synthetic, CPU only."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from badas3.eval import metrics as M
from badas3.eval.tasks import calibrate_fewshot, gated_ratio_k

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference" / "traj_baselines" / "harness" / "speed_v0" / "speed_v0_bench.py"


def _ref():
    spec = importlib.util.spec_from_file_location("speed_v0_bench", REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(n=40, seed=0):
    rng = np.random.default_rng(seed)
    g = np.abs(rng.normal(6, 4, n)); g[:5] = 0.2
    return [dict(key=f"w{i}", v0_gt=float(g[i]), v0_pred=float(g[i] * 1.1 + rng.normal(0, 0.5))) for i in range(n)]


@pytest.mark.skipif(not REF.is_file(), reason="reference implementation not available")
def test_speed_v0_aggregate_equals_the_reference():
    ref = _ref()
    rows = _rows()
    assert M.speed_v0_aggregate(rows) == ref.aggregate(rows)
    assert M.speed_v0_fd(np.array([[0, 0], [1, 0], [3, 0]]), np.array([-0.2, -0.1, 0.0])) == ref.fd(np.array([[0, 0], [1, 0], [3, 0]]), np.array([-0.2, -0.1, 0.0]), 1)


def test_speed_gt_is_the_last_frame_interval():
    v, dt = M.speed_v0_gt(np.array([[-1.5, 0.0], [-0.9, 0.0], [0.0, 0.0]]), np.array([-0.25, -0.125, 0.0]))
    assert dt == 0.125 and v == pytest.approx(7.2)


def test_the_two_window_counts_differ_as_documented():
    rows = [dict(p=1.0, g=g) for g in (0.5, 2.0, 2.0, 0.5, 2.0)]      # windows 0 and 3 are not usable (g <= 1)
    kv, nv, fv = calibrate_fewshot(iter(rows), lambda r: r["p"], lambda r: r["g"], 2)
    assert nv == 3 and fv["n"] == 2 and kv == gated_ratio_k([1.0, 1.0], [2.0, 2.0])["k"] == pytest.approx(5 / 3)
    kw, nw, fw = calibrate_fewshot(iter(rows), lambda r: r["p"], lambda r: r["g"], 2, count="windows")
    assert nw == 2 and fw["n"] == 1 and kw == 1.0                     # one usable pair among the first two: no fit, k = 1


def test_score_predictions_rescores_against_prepared_gt(tmp_path, monkeypatch):
    from badas3.eval.tasks import speed as S
    wins = [SimpleNamespace(key=f"s:{i}", gt_xy=np.array([[-2.0 * (i + 1) * 0.1, 0], [-(i + 1) * 0.1, 0], [0, 0]]),
                            t=np.array([-0.2, -0.1, 0.0])) for i in range(14)]
    monkeypatch.setattr(S, "_ego_windows", lambda cfg, with_frames=True: (iter(wins), "v3"))
    pred = tmp_path / "xvo__s.json"
    pred.write_text(json.dumps({"method": "xvo", "set": "s", "rows": [{"key": w.key, "v0_pred": float(i + 1), "v0_pred_3": None}
                                                                       for i, w in enumerate(wins)]}))
    cfg = SimpleNamespace(set_name="s", dataset_label=None, out=str(tmp_path / "o.json"))
    res = S.score_predictions(cfg, [pred])["s/xvo"]
    assert res["n"] == 14 and res["mae_mps"] == pytest.approx(0.0, abs=1e-12) and res["on_fewshot_windows"]["n"] == 4
    bad = tmp_path / "xvo__bad.json"
    bad.write_text(json.dumps({"method": "xvo", "set": "s", "rows": [{"key": "nope", "v0_pred": 1.0}]}))
    with pytest.raises(KeyError, match="not a window"):
        S.score_predictions(cfg, [bad])


def test_ego_rows_reaggregate_exactly(tmp_path):
    from badas3.eval.tasks.ego_pose import score_published_rows
    rng = np.random.default_rng(1)
    rows = [{"key": f"k{i}", **{f"ate_{m}": float(v) for m, v in zip(("none", "se3", "sim3"), rng.random(3))}, "scale": 1.0}
            for i in range(25)]
    p = tmp_path / "xvo__kitti.json"
    p.write_text(json.dumps({"method": "xvo", "set": "kitti", "rows": rows}))
    c = score_published_rows([p])["kitti/xvo"]
    v = np.array([r["ate_se3"] for r in rows])
    assert c["ate_se3"] == {"n": 25, "median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90))}
    assert "final_none" not in c                          # a key no row carries is not invented


def test_kitti_chain_and_fusion_integrate_a_straight_drive():
    """A constant 10 m/s straight window track: both assemblies give x = 10 t, y = 0, heading 0 after the first window."""
    from badas3.eval.tasks.ego_pose import TG, kitti_chain, kitti_fusion
    rec = np.stack([10.0 * TG, 0 * TG], 1)                        # the head track: forward, lateral; ending at the origin
    n = 200
    anchors = list(range(19, n, 10)) + [n - 1]
    P, Y = kitti_chain([rec] * len(anchors), anchors, n)
    assert np.allclose(np.diff(P[19:, 0]), 1.0) and np.abs(P[:, 1]).max() < 1e-9 and np.abs(Y).max() < 1e-9
    a5 = list(range(19, n, 5))
    P2, Y2 = kitti_fusion([rec] * len(a5), a5, n, k=1.5)
    assert np.allclose(np.diff(P2[1:, 0]), 1.5) and np.abs(P2[:, 1]).max() < 1e-9   # kappa-preserving scale on v


def test_resizing_frames_once_gives_the_same_pixels():
    """The long and KITTI tasks resize each native frame once and reuse it across overlapping windows: the processor's
    per-frame INTER_AREA squash makes that byte-identical to resizing inside every window (BGR and RGB alike)."""
    from badas3.processing_badas3 import BADAS3VideoProcessor
    proc = BADAS3VideoProcessor()
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (775, 1024, 3), dtype=np.uint8) for _ in range(16)]
    a = proc([[f[:, :, ::-1].copy() for f in frames]], return_tensors="np")["pixel_values_videos"]
    small = [proc.resize_frame(f) for f in frames]
    b = proc([[f[:, :, ::-1].copy() for f in small]], return_tensors="np")["pixel_values_videos"]
    assert np.array_equal(a, b)


def test_rate_fusion_on_a_straight_track_with_a_null_stitcher():
    """No rate correction, no curvature, constant 8 m/s: every frame covered moves 0.8 m, heading stays 0; K scales v."""
    import torch
    from badas3.eval.tasks.ego_pose import kitti_rate_fusion

    class Null(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.w = torch.nn.Parameter(torch.zeros(1))
        def forward(self, A, V, dts, F):
            z = torch.zeros(A.shape[0], A.shape[1], 19)
            return z, z, None
    W, n = 6, 75
    ak = np.zeros((W, 2, 19)); v = np.full(W, 8.0); feats = np.zeros((W, 4, 3))
    P, psi = kitti_rate_fusion(Null(), ak, v, feats, n, k=1.25, device="cpu")
    assert np.allclose(np.diff(P[:69, 0]), 1.0) and np.allclose(np.diff(P[69:, 0]), 0.0) and np.abs(psi).max() == 0.0


def test_ego_arms_plan_both_levels_and_the_manifest_covers_them():
    from badas3.eval.reproduce import ARMS, Ctx, plan
    from badas3.eval.tasks.ego_pose import PREDICTIONS, published_files
    man = json.loads((PREDICTIONS / "manifest.json").read_text())["files"]
    assert len(man) == 139 and all(len(f["sha256"]) == 64 and f["reproduces"] for f in man)
    for arm in ("ego_pose_2s", "ego_pose_full_video", "ego_speed_v0"):
        a = ARMS[arm]
        assert a.status == "ready" and a.compare is not None
        for level in ("rescore", "rerun"):
            steps = plan(a, Ctx(raw=Path("/r"), work=Path("/w"), level=level), list(a.sets))
            assert steps and all(s.argv for s in steps)
            assert any(s.gpu for s in steps) == (level == "rerun")
        have = {(f["method"], f["set"]) for f in man if f["benchmark"] == arm}
        for v in a.published()["models"].values():
            for s in v["results"]:
                if s not in a.sets:                       # published as aggregates only, not gated: no per-window file
                    assert arm in ("ego_pose_2s", "ego_pose_full_video") and s == "gold-eval-644", (arm, s)
                    continue
                assert (v["method"], s) in have, (arm, v["method"], s)
        assert published_files(arm)                       # sha256-checked against the manifest


def test_a_published_cell_reaggregates_to_its_manifest_values():
    from badas3.eval.tasks.ego_pose import PREDICTIONS, published_files, score_published_rows
    f = published_files("ego_pose_2s", "kitti")
    got = score_published_rows(f)
    man = {(m["method"], m["set"]): m for m in json.loads((PREDICTIONS / "manifest.json").read_text())["files"]
           if m["benchmark"] == "ego_pose_2s"}
    for key, c in got.items():
        s, method = key.split("/", 1)
        want = man[(method, s)]["reproduces"]["ate_m"]
        for al in ("none", "se3", "sim3"):
            assert round(c[f"ate_{al}"]["median"], 6) == want[al]["median"], (key, al)


def test_kitti_full_arm_reports_without_gating():
    from badas3.eval.reproduce import ARMS, Ctx, KITTI_RUNS, plan, reported_row, status
    a = ARMS["kitti_full"]
    pub = a.published()["models"]
    assert {v["method"] for v in pub.values()} == {m for *_, m in KITTI_RUNS} and len(pub) == 6
    assert all(v["t_rel_pct"] > 0 and v["ate_m"] > 0 for v in pub.values())
    rerun = plan(a, Ctx(raw=Path("/r"), work=Path("/w"), level="rerun"), ["kitti-full"])
    assert sum(s.gpu for s in rerun) == 6
    assert not any(s.gpu for s in plan(a, Ctx(raw=Path("/r"), work=Path("/w"), level="rescore"), ["kitti-full"]))
    r = reported_row("01-10", "x", "t_rel_pct", 11.7, 11.74, "why")
    assert r.ok is None and status(r) == "REPORTED" and "+0.04" in r.reproduced
    assert reported_row("01-10", "x", "t_rel_pct", 11.7, None, "why").ok is False      # a missing run still fails
    from badas3.eval.reproduce import kitti_compare
    na = kitti_compare(Ctx(raw=Path("/r"), work=Path("/w"), level="rescore"), ["kitti-full"], [])
    assert [status(x) for x in na] == ["N/A"] and not na[0].skipped           # a label, not a skip


def test_speed_rerun_gates_the_means_and_reports_the_order_statistics(tmp_path):
    """Rerun: MAE and RMSE gated at 2 x 0.3 %; median and within-x % shares KNOWN-ND (they move with per-window drift)."""
    from badas3.eval.reproduce import ARMS, SPEED_ORDER, SPEED_REL, Ctx, speed_compare, status
    ctx = Ctx(raw=tmp_path, work=tmp_path, level="rerun")
    pub = {v["method"]: v["results"]["av2-sensor"] for v in ARMS["ego_speed_v0"].published()["models"].values()}
    got = {f"av2-sensor/{m}": {k: c[k] * (1.002 if k in SPEED_REL else 1.04) for k in SPEED_REL + SPEED_ORDER if k in c}
           for m, c in pub.items() if m.startswith("badas")}
    ctx.out("ego_speed_v0").mkdir(parents=True)
    (ctx.out("ego_speed_v0") / "av2-sensor.json").write_text(json.dumps(got))
    rows = speed_compare(ctx, ["av2-sensor"], [])
    assert {status(r) for r in rows if r.metric in SPEED_REL} == {"PASS"}
    assert {status(r) for r in rows if r.metric in SPEED_ORDER} == {"KNOWN-ND"} and "median_ae_mps" in {r.metric for r in rows}


def test_pose_npz_is_read_forward_left_with_the_path_heading(tmp_path):
    """(forward, right, up) -> (forward, left); the altitude column is not a yaw; heading of the 1 s chord, held when stopped."""
    from badas3.eval.formats import _load_clip_gt
    t = np.arange(0, 6, 0.1)
    fwd = np.minimum(t, 3.0) * 10.0                               # 10 m/s for 3 s, then stopped
    gt = np.stack([fwd, 0.2 * fwd, 0.5 * t], 1)                   # drifting right, climbing
    np.savez(tmp_path / "s_pose.npz", gt=gt.astype(np.float32), gt_t=(t + 7.0).astype(np.float32))
    t_tel, xy, yaw = _load_clip_gt(str(tmp_path / "s_pose.npz"))
    assert t_tel[0] == 0.0 and np.allclose(xy[:, 1], -0.2 * xy[:, 0])
    assert np.allclose(yaw, math.atan2(-0.2, 1.0), atol=1e-6)    # right turn -> negative heading, also after the stop


def test_15s_rerun_rows_are_known_nd_with_a_10pct_sanity_gate(tmp_path):
    from badas3.eval.reproduce import ARMS, Ctx, LONG_RUNS, status
    a = ARMS["ego_pose_full_video"]
    pub = {v["method"]: v["results"] for v in a.published()["models"].values()}
    out = tmp_path / "reproduce" / "ego_pose_full_video"
    out.mkdir(parents=True)
    sets = list(a.sets)
    for s in sets:
        for asm, src, method in LONG_RUNS:
            cell = {f"ate_{al}": {"median": pub[method][s]["ate_m"][al]["median"] * 1.01} for al in ("none", "se3", "sim3")}
            (out / f"{s}.{asm}.{src}.json").write_text(json.dumps({f"{s}/{method}": cell}))
    rows = a.compare(Ctx(raw=Path("/r"), work=tmp_path, level="rerun"), sets, [])
    assert len(rows) == 3 * 3 * len(LONG_RUNS) and {status(r) for r in rows} == {"KNOWN-ND"}
    assert all("+1.00 %" in r.reproduced for r in rows)
    cell = {f"ate_{al}": {"median": pub["badas:stitcher"]["waymo-long"]["ate_m"][al]["median"] * 1.74} for al in ("none", "se3", "sim3")}
    (out / "waymo-long.stitcher.head.json").write_text(json.dumps({"waymo-long/badas:stitcher": cell}))   # npz-bug size
    rows = a.compare(Ctx(raw=Path("/r"), work=tmp_path, level="rerun"), ["waymo-long"], [])
    assert sum(status(r) == "FAIL" for r in rows) == 3 and sum(status(r) == "KNOWN-ND" for r in rows) == 15
    (out / "av2-long.chain.head.json").unlink()                                   # a missing run still fails
    rows = a.compare(Ctx(raw=Path("/r"), work=tmp_path, level="rerun"), ["av2-long"], [])
    assert sum(status(r) == "FAIL" for r in rows) == 3
