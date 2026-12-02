"""The public path of the future_trajectory arm: nothing here needs data, a GPU, the network or a token.

Level 1 re-scores the shipped float16 predictions against ground truth the user rebuilt (rescore_check.check_public), the
adapters prepare exactly the published ids (badas3.eval.datasets, recut.py wraps them), tier D falls back to golden.json's cell means when there are no
ledgers (recut_check / recut_measure), and the harness and the launcher read pins.json's `public` block unless --operator.
Synthetic numbers only; numpy and pyarrow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / "benchmarks" / "future_trajectory"
HARNESS = ARM / "harness"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(HARNESS / "upstream"))
sys.path.insert(0, str(ARM / "recut"))
import recut_check  # noqa: E402
import recut_measure  # noqa: E402
import rescore_check as rs  # noqa: E402

from pins_io import load_pins  # noqa: E402

PINS = load_pins(HARNESS)   # pins.json plus pins.operator.json when this checkout has it
ROW, SET, N, T = "BADAS-3.0 + K-way video, sensor v0", "av2-sensor", 12, 64
TOL = 0.002


def _gt(i: int) -> np.ndarray:
    t = np.arange(1, T + 1)[:, None] * 0.1
    return np.concatenate([t * (8.0 + i % 5), 0.05 * i * t, np.zeros((T, 5))], axis=1)   # x, y, then five unused pose columns


def _modes(i: int) -> np.ndarray:
    gt = _gt(i)[:, :2]
    return np.stack([gt + (k - 2) * np.array([0.0, 0.4]) + 0.01 * k for k in range(6)])   # K=6 candidates around the truth


def make_public(tmp: Path, bad_window: int | None = None, tamper_after_sha: bool = False) -> tuple[argparse.Namespace, dict]:
    """A public snapshot (golden.json, one predictions file), a rebuilt root with the set's manifest, and golden's means."""
    snap, rebuilt = tmp / "snap", tmp / "rebuilt"
    (snap / "predictions").mkdir(parents=True)
    (rebuilt / SET).mkdir(parents=True)
    pq.write_table(pa.table({"uuid": [f"u{i}" for i in range(N)], "window_idx": [0] * N,
                             "present_pose_ego": [_gt(i)[:20].tolist() for i in range(N)],
                             "future_pose_ego": [_gt(i).tolist() for i in range(N)]}), rebuilt / SET / "manifest.parquet")
    pred = snap / "predictions" / f"kway_sensor_video_wp_{SET}.jsonl"
    lines = [json.dumps({"uuid": f"u{i}", "window_idx": 0, "K": 6, "T": T,
                         "modes_xy": np.float16(_modes(i)).astype(np.float32).reshape(-1).tolist()}) for i in range(N)]
    pred.write_text("\n".join(lines) + "\n")
    n, means = rs.predictions_means(pred, rebuilt / SET / "manifest.parquet")
    assert n == N
    sha = hashlib.sha256(pred.read_bytes()).hexdigest()
    if bad_window is not None:   # a prediction that is not what was shipped, 5 m off
        r = json.loads(lines[bad_window])
        r["modes_xy"] = [v + 5.0 for v in r["modes_xy"]]
        lines[bad_window] = json.dumps(r)
        pred.write_text("\n".join(lines) + "\n")
        if not tamper_after_sha:
            sha = hashlib.sha256(pred.read_bytes()).hexdigest()   # the sha256 matches, the numbers do not
    cell = {"n_ok": N, "public": True, "metrics": {k: v for k, v in means.items()},
            "hf": {"predictions": f"predictions/kway_sensor_video_wp_{SET}.jsonl", "predictions_sha256": sha}}
    nexar = {"n_ok": 5, "public": False, "metrics": {}, "hf": {"repo": "x"}}
    g = {"rescore": {"predictions_float16_tolerance_m": {ROW: TOL}}, "models": {ROW: {"results": {SET: cell, "nexar_3d_recon": nexar}}}}
    return argparse.Namespace(hf=snap, rebuilt=rebuilt, sets=SET, model=None, json=None), g


def test_public_rescore_passes(tmp_path, capsys):
    a, g = make_public(tmp_path)
    assert rs.check_public(a, g) == 0
    out = capsys.readouterr().out
    assert "1/1 public cells" in out and "nexar" not in out   # the Nexar cell is skipped, not counted


def test_public_rescore_fails_on_a_corrupted_prediction(tmp_path, capsys):
    a, g = make_public(tmp_path, bad_window=3)
    assert rs.check_public(a, g) == 1
    assert "FAIL" in capsys.readouterr().out


def test_public_rescore_fails_when_the_file_is_not_the_recorded_one(tmp_path, capsys):
    a, g = make_public(tmp_path, bad_window=3, tamper_after_sha=True)
    assert rs.check_public(a, g) == 1
    assert "sha256" in capsys.readouterr().out


def test_public_rescore_fails_without_rebuilt_ground_truth(tmp_path, capsys):
    a, g = make_public(tmp_path)
    (a.rebuilt / SET / "manifest.parquet").unlink()
    assert rs.check_public(a, g) == 1
    assert "no rebuilt ground truth" in capsys.readouterr().out


def test_public_rescore_fails_on_a_wrong_window_count(tmp_path, capsys):
    a, g = make_public(tmp_path)
    g["models"][ROW]["results"][SET]["n_ok"] = N + 1
    assert rs.check_public(a, g) == 1
    assert f"n:{N}!={N + 1}" in capsys.readouterr().out


def test_public_rescore_rejects_an_operator_snapshot(tmp_path, capsys):
    a, g = make_public(tmp_path)
    (a.hf / "results.tar").write_bytes(b"")
    assert rs.check_public(a, g) == 2
    assert "--operator" in capsys.readouterr().out


def test_main_is_public_by_default_and_refuses_a_golden_that_is_not_pinned(tmp_path, monkeypatch, capsys):
    a, g = make_public(tmp_path)
    g["hf"] = {"repo": PINS["public"]["hf_repo"], "tag": PINS["public"]["hf_tag"]}
    (a.hf / "golden.json").write_text(json.dumps(g))
    monkeypatch.setattr(sys, "argv", ["rescore_check.py", "--hf", str(a.hf), "--rebuilt", str(a.rebuilt)])
    assert rs.main() == 1
    assert "not the pinned file" in capsys.readouterr().out
    g["hf"]["tag"] = PINS["public"]["hf_tag"] + "x"   # a different release altogether
    (a.hf / "golden.json").write_text(json.dumps(g))
    assert rs.main() == 1
    assert "not the release this checkout pins" in capsys.readouterr().out


def test_rerun_without_recut_is_operator_only(tmp_path, monkeypatch, capsys):
    """Comparing a re-run with shipped ledgers needs the private snapshot; the public golden.json gets there first and stops."""
    g = json.loads(json.dumps({"hf": {"repo": PINS["public"]["hf_repo"], "tag": PINS["public"]["hf_tag"]}, "models": {}}))
    gp = tmp_path / "golden.json"
    gp.write_text(json.dumps(g))
    monkeypatch.setattr(rs, "sha256_file", lambda p: PINS["public"]["files_sha256"]["golden.json"])
    monkeypatch.setattr(sys, "argv", ["rescore_check.py", "--golden", str(gp), "--rerun", str(tmp_path)])
    assert rs.main() == 2
    assert "--operator" in capsys.readouterr().out


# ---- the window adapters with the public ids --------------------------------------------------------------------------

from badas3.eval.datasets import base as B  # noqa: E402
from badas3.eval import formats as FMT  # noqa: E402


def _ident(n):
    p = np.zeros((n, 7)); p[:, 6] = 1.0
    return p


class _Reader(B.SetReader):
    fail = set()

    def verify(self, poses_only=False):
        return {"problems": [], "touched": []}

    def window(self, row):
        if row["uuid"] in self.fail:
            raise ValueError("not a frame of the listing")
        if "t0_s" in row:
            return _ident(16), _ident(64), {"t0_s": row["t0_s"]}, None
        return _ident(20), _ident(64), {}, []


class _Stub(B.WindowAdapter):
    name, sets, reader, t0_sets = "stub", ("av2-sensor", "gold-eval-644.4cam"), _Reader, ("gold-eval-644.4cam",)


def _prepare(tmp_path, rows, set_name="av2-sensor", fail=(), poses_only=True, **kw):
    ids = tmp_path / "ids"
    ids.mkdir(exist_ok=True)
    pq.write_table(pa.table(rows), ids / f"{set_name}.ids.parquet")
    ad = _Stub()
    ad.ids_dir = ids
    _Reader.fail = set(fail)
    return ad.prepare(tmp_path / "up", tmp_path / "out", set_name, poses_only, **kw)


def test_ids_manifest_has_no_shipped_poses(tmp_path):
    ids = tmp_path / "ids.parquet"
    pq.write_table(pa.table({"uuid": ["a", "b"], "window_idx": [0, 1]}), ids)
    rows, pose = B.read_ids(ids)
    assert pose is None and [r["uuid"] for r in rows] == ["a", "b"]
    full = tmp_path / "full.parquet"
    pq.write_table(pa.table({"uuid": ["a"], "window_idx": [0], "present_pose_ego": [[[0.0] * 7]], "future_pose_ego": [[[1.0] * 7]]}), full)
    rows, pose = B.read_ids(full)
    assert pose is not None and "present_pose_ego" not in rows[0] and pose["future_pose_ego"][0][0][0] == 1.0


def test_prepare_from_ids_checks_tier_a_and_reports_tier_b_not_available(tmp_path):
    rep = _prepare(tmp_path, {"uuid": ["a", "b", "c"], "window_idx": [0, 0, 0]})
    disk = json.loads((tmp_path / "out" / "av2-sensor" / "prepare_report.json").read_text())
    assert rep.exact and disk["exact"] and disk["tier_a"]["exact"] and disk["tier_a"]["n_rebuilt"] == 3
    assert disk["tier_b"]["status"] == "not available (commitments deferred)"
    assert disk["encoder"] is None   # poses only: no encoder is touched
    assert recut_check.gate_a(disk["tier_a"])["status"] == recut_check.PASS


def test_prepare_from_ids_still_fails_tier_a_when_a_window_cannot_be_rebuilt(tmp_path):
    rep = _prepare(tmp_path, {"uuid": ["a", "b", "c"], "window_idx": [0, 0, 0]}, fail=["b"])
    assert not rep.exact and not rep.tier_a["exact"] and rep.tier_a["missing"] == ["b:0"]
    assert recut_check.gate_a(rep.tier_a)["status"] == recut_check.FAIL


def test_prepare_compares_poses_when_the_id_list_carries_them(tmp_path):
    ref = tmp_path / "ref.parquet"
    pq.write_table(pa.table({"uuid": ["a"], "window_idx": [0], "present_pose_ego": [_ident(20).tolist()],
                             "future_pose_ego": [(_ident(64) + [0.5, 0, 0, 0, 0, 0, 0]).tolist()]}), ref)
    rep = _prepare(tmp_path, {"uuid": ["a"], "window_idx": [0]}, ids=ref)
    assert rep.tier_b["pos_max_abs_m"] == 0.5 and rep.tier_b["n_bit_identical"] == 0 and rep.ids["path"] == str(ref)


def test_prepare_stops_on_an_upstream_that_does_not_match_its_pins(tmp_path, monkeypatch):
    monkeypatch.setattr(_Reader, "verify", lambda self, poses_only=False: {"problems": ["sha256 x"], "touched": []})
    with pytest.raises(SystemExit, match="nothing cut"):
        _prepare(tmp_path, {"uuid": ["a"], "window_idx": [0]})
    assert not (tmp_path / "out" / "av2-sensor" / "manifest.parquet").exists()
    assert json.loads((tmp_path / "out" / "av2-sensor" / "prepare_report.json").read_text())["verify"]["ok"] is False


def test_gate_b_does_not_fail_when_poses_are_not_available():
    r = recut_check.gate_b({"status": "not available (commitments deferred)", "n": 3}, 1e-12, 1e-12)
    assert r["status"] == recut_check.NA and "not available" in r["text"]
    assert recut_check.gate_b({"pos_max_abs_m": 1.0, "quat_max_abs": 0.0, "n": 1}, 1e-12, 1e-12)["status"] == recut_check.FAIL   # a real miss still fails


# ---- tier D from golden means ---------------------------------------------------------------------------------------------

def _tier_d_inputs(tmp_path, shift):
    fam = recut_check.FAMILY["sensor"]
    ids = [f"u{i}" for i in range(10)]
    metrics = recut_check.GATED + recut_check.TOP1
    rerun = tmp_path / "rerun" / "results_local"
    rerun.mkdir(parents=True)
    (rerun / f"{fam}_{SET}.jsonl").write_text("".join(json.dumps({"uuid": u, "window_idx": 0, **{m: 1.0 + shift for m in metrics}}) + "\n" for u in ids))
    cell = {"n_ok": 10, "metrics": {m: 1.0 for m in metrics}, "hf": {"predictions": "p"}}   # no `ledger`: the public golden.json
    g = {"models": {recut_check.ROWS["sensor"]: {"results": {SET: cell}}}}
    rc = {"tier_d": {"delta_m": {SET: {recut_check.ROWS["sensor"]: 0.01}}}, "tier_d_top1": {"delta_m": {SET: {recut_check.ROWS["sensor"]: 0.01}}}}
    a = argparse.Namespace(rerun=[tmp_path / "rerun"], shipped=None, golden_means=False, row_names=[recut_check.ROWS["sensor"]],
                           revision=None, cache=tmp_path / "cache")
    return a, g, rc


def test_tier_d_from_golden_means_passes_within_delta(tmp_path):
    a, g, rc = _tier_d_inputs(tmp_path, 0.004)
    res = recut_check.tier_d_from_ledgers(a, g, rc, SET)
    assert res["status"] == recut_check.PASS, res
    assert "n/a" in res["rows"][0]["text"]   # no per-window numbers without a ledger


def test_tier_d_from_golden_means_fails_beyond_delta(tmp_path):
    a, g, rc = _tier_d_inputs(tmp_path, 0.02)
    assert recut_check.tier_d_from_ledgers(a, g, rc, SET)["status"] == recut_check.FAIL


def test_tier_d_from_golden_means_fails_on_a_window_count_that_is_not_n_ok(tmp_path):
    a, g, rc = _tier_d_inputs(tmp_path, 0.0)
    g["models"][recut_check.ROWS["sensor"]]["results"][SET]["n_ok"] = 11
    assert recut_check.tier_d_from_ledgers(a, g, rc, SET)["status"] == recut_check.FAIL


def test_tier_d_row_golden_reports_a_missing_ledger(tmp_path):
    a, g, rc = _tier_d_inputs(tmp_path, 0.0)
    row = recut_measure.tier_d_row_golden("head", SET, a.rerun[0], g)
    assert "error" in row


# ---- the defaults -----------------------------------------------------------------------------------------------------------

def test_harness_defaults_to_the_public_block():
    assert rs.PUBLIC == PINS["public"] and rs.OPERATOR == PINS.get("operator")
    assert rs.OPERATOR is None or rs.PUBLIC["hf_repo"] != rs.OPERATOR["hf_repo"]


def test_fetch_defaults_to_public_and_operator_needs_the_flag():
    sys.path.insert(0, str(ROOT))
    from badas3.bench.fetch import pin_for
    assert pin_for("trajectory")["repo"] == PINS["public"]["hf_repo"]
    if "operator" in PINS:
        assert pin_for("trajectory", operator=True)["repo"] == PINS["operator"]["hf_repo"]
    else:
        with pytest.raises(SystemExit, match="pins.operator.json"):
            pin_for("trajectory", operator=True)


def _run_sh(tmp_path, *args):
    return subprocess.run(["bash", str(ARM / "rerun" / "run.sh"), "--python", sys.executable, "--work", str(tmp_path / "work"), *args],
                          capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=60)


def test_run_sh_compare_operator_needs_the_operator_flag(tmp_path):
    r = _run_sh(tmp_path, "--compare", "operator")
    assert r.returncode == 1 and "--compare operator needs --operator" in r.stderr


def test_run_sh_compare_hf_is_public_only(tmp_path):
    r = _run_sh(tmp_path, "--operator", "--compare", "hf")
    assert r.returncode == 1 and "--compare operator" in r.stderr


# ---- CLEANROOM.md is the public protocol ---------------------------------------------------------------------------------

CLEANROOM = (ARM / "CLEANROOM.md").read_text() if (ARM / "CLEANROOM.md").is_file() else ""
README = (ARM / "README.md").read_text()
PRIVATE = PINS["operator"]["hf_repo"] if "operator" in PINS else None


def _section(start: str, end: str) -> str:
    return CLEANROOM[CLEANROOM.index(start):CLEANROOM.index(end)]


def test_cleanroom_challenger_never_needs_the_private_repo_or_operator_flags():
    challenger = _section("## 2. Challenger prompt", "## 3. Auditor prompt")
    assert "--operator" not in challenger.replace("Do not pass `--operator`", "")
    for line in challenger.splitlines():   # the private repo appears only in a prohibition or in the grep that proves it is absent
        if PRIVATE in line:
            assert any(w in line for w in ("not yours", "may not use", "grep -c", "forbidden", "Do not fetch")), line
    assert "rescore_check.py --hf <snapshot> --rebuilt" in challenger and "--poses-only" in challenger
    assert "rerun/run.sh --bench" in challenger and "--compare hf" in challenger


def test_cleanroom_commands_exist_in_the_harness():
    """Every flag the protocol has the challenger run is one the tooling has."""
    rescore = (ARM / "harness" / "rescore_check.py").read_text()
    recut = (ARM / "recut" / "recut.py").read_text()
    prepare = (ROOT / "badas3" / "eval" / "__main__.py").read_text()
    run_sh = (ARM / "rerun" / "run.sh").read_text()
    check = (HARNESS / "recut_check.py").read_text()
    assert '"--rebuilt"' in rescore and '"--operator"' in rescore
    assert '"--poses-only"' in recut and '"--ids"' in recut and '"--poses-only"' in prepare and '"--out"' in prepare
    assert "--compare) COMPARE" in run_sh and "--repeat) REPEAT" in run_sh and "--bench) BENCH" in run_sh
    assert '"--tiers"' in check
    for cmd in ("--tiers ABD", "--repeat nuscenes:head"):
        assert cmd in CLEANROOM


def test_cleanroom_levels_match_the_readme_levels():
    for needle in ("rebuild ground truth", "re-cut", "re-run on the rebuilt cuts", "not available (commitments deferred)"):
        assert needle in CLEANROOM, needle
    assert "84/84" in CLEANROOM and "24 cells" in CLEANROOM
    assert "### Level 1" in README and "### Level 2" in README and "### Level 3" in README


def test_cleanroom_has_no_leftover_todo():
    assert "TODO" not in CLEANROOM


# ---- the t0-anchored 4cam cut of gold-eval-644 (3.8.0) -------------------------------------------------------------------

def _label_bytes(heading_deg: float, speed: float = 3.0, t_start: float = -0.19, t_end: float = 20.0, hz: float = 10.0) -> bytes:
    """An egomotion.parquet that drives a straight line at `speed` m/s along `heading_deg`, quaternions xyzw (yaw only)."""
    import io
    import pandas as pd
    t = np.arange(t_start, t_end, 1 / hz)
    h = np.deg2rad(heading_deg)
    df = pd.DataFrame({"timestamp": (t * 1e6).astype(np.int64), "x": 100 + speed * np.cos(h) * t, "y": -20 + speed * np.sin(h) * t,
                       "z": 0.0 * t, "qx": 0 * t, "qy": 0 * t, "qz": np.sin(h / 2) + 0 * t, "qw": np.cos(h / 2) + 0 * t})
    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


class _Zip:
    def __init__(self, files):
        self.files = files

    def read(self, name):
        return self.files[name]


def _pai(label: bytes):
    import pandas as pd
    pytest.importorskip("scipy")
    from badas3.eval.datasets.physicalai import PhysicalAIT0Set
    a = PhysicalAIT0Set.__new__(PhysicalAIT0Set)
    a._pd = pd
    a.member = {"u1.egomotion.parquet": _Zip({"u1.egomotion.parquet": label})}
    return a


@pytest.mark.parametrize("heading", [0.0, 90.0, 37.0])
def test_t0_window_is_the_recipe_on_a_straight_drive(heading):
    """Constant velocity along any heading: the cubic spline is exact, so every pose is known in closed form in the frame at t0."""
    present, future, extra, frames = _pai(_label_bytes(heading)).window({"uuid": "u1", "window_idx": 0, "t0_s": 5.1})
    assert present.shape == (16, 7) and future.shape == (64, 7) and frames is None
    np.testing.assert_allclose(present[-1], [0, 0, 0, 0, 0, 0, 1], atol=1e-7)          # frame at t0, present[-1] is the identity
    k = np.arange(-15, 65) * 0.1
    got = np.concatenate([present, future])
    np.testing.assert_allclose(got[:, 0], 3.0 * k, atol=2e-5)                             # forward in the t0 frame, 3 m/s
    np.testing.assert_allclose(got[:, 1:3], 0.0, atol=2e-5)
    assert (got[:, 6] >= 0).all() and np.abs(got[:, 3:6]).max() < 1e-6                   # no relative rotation, w >= 0
    assert extra == {"t0_s": 5.1, "label": "egomotion"}


def test_t0_window_uses_the_label_clock_not_the_first_sample():
    """t0 = 5.1 s on the label's own timestamps: the pose at t0 is the label at 5.1, whatever the first sample is."""
    present, future, _, _ = _pai(_label_bytes(0.0, t_start=-0.19)).window({"uuid": "u1", "window_idx": 0, "t0_s": 5.1})
    present2, future2, _, _ = _pai(_label_bytes(0.0, t_start=0.0)).window({"uuid": "u1", "window_idx": 0, "t0_s": 5.1})
    np.testing.assert_allclose(future, future2, atol=1e-5)


def test_t0_window_refuses_a_label_that_does_not_cover_the_window():
    with pytest.raises(ValueError, match="needs the label"):   # t0 + 6.4 s = 11.5 s > 8 s
        _pai(_label_bytes(0.0, t_end=8.0)).window({"uuid": "u1", "window_idx": 0, "t0_s": 5.1})
    with pytest.raises(KeyError):
        _pai(_label_bytes(0.0)).window({"uuid": "nope", "window_idx": 0, "t0_s": 5.1})


def test_t0_writer_holds_16_and_64_poses_in_the_t0_frame(tmp_path):
    w = FMT.WindowWriter(tmp_path / "gold-eval-644.4cam", resume=False, spec=FMT.T0)
    present = np.array([[-0.1 * (15 - i), 0, 0, 0, 0, 0, 1] for i in range(16)])
    w.add_poses_only("u1", 0, present, _ident(64), extra={"t0_s": 5.1})
    w.flush()
    t = pq.read_table(tmp_path / "gold-eval-644.4cam" / "manifest.parquet")
    assert t.num_rows == 1 and t.schema.names == ["uuid", "window_idx", "present_pose_ego", "future_pose_ego", "t0_s"]
    assert not (tmp_path / "gold-eval-644.4cam" / "clips").exists()
    with pytest.raises(ValueError, match="identity"):
        w.add_poses_only("u2", 0, present + 1.0, np.zeros((64, 7)))
    with pytest.raises(ValueError, match="16, 7"):
        w.add_poses_only("u3", 0, np.zeros((20, 7)), np.zeros((64, 7)))


def test_prepare_of_the_t0_set_writes_its_own_dir_poses_only(tmp_path):
    rep = _prepare(tmp_path, {"uuid": ["a", "b"], "window_idx": [0, 0], "t0_s": [5.1, 5.1]}, set_name="gold-eval-644.4cam",
                   poses_only=False)                       # clips asked for: the t0 cut is poses only all the same
    assert rep.exact and rep.poses_only and rep.encoder is None and rep.tier_a["n_rebuilt"] == 2
    out = tmp_path / "out"
    assert (out / "gold-eval-644.4cam" / "manifest.parquet").is_file() and not (out / "gold-eval-644").exists()
    from badas3.eval.datasets.physicalai import PhysicalAI
    pai = PhysicalAI()
    assert pai.source_set("gold-eval-644.4cam") == "gold-eval-644" and "gold-eval-644.4cam" in pai.t0_sets


def test_rescore_scores_each_cell_against_the_manifest_its_ids_name(tmp_path, capsys):
    """A cell with hf.ids = ids/<set>.4cam.ids.parquet is scored against <rebuilt>/<set>.4cam/, a cell with the v3 ids against <rebuilt>/<set>/."""
    a, g = make_public(tmp_path)
    cell = g["models"][ROW]["results"][SET]
    assert rs.rebuilt_dir({}, SET) == SET and rs.rebuilt_dir({"hf": {"ids": f"ids/{SET}.ids.parquet"}}, SET) == SET
    assert rs.rebuilt_dir({"hf": {"ids": f"ids/{SET}.4cam.ids.parquet"}}, SET) == f"{SET}.4cam"
    cell["hf"]["ids"] = f"ids/{SET}.4cam.ids.parquet"
    assert rs.check_public(a, g) == 1                       # no <set>.4cam manifest yet
    out = capsys.readouterr().out
    assert f"{SET}.4cam" in out and f"{SET}.4cam.ids.parquet" in out
    (a.rebuilt / f"{SET}.4cam").mkdir()
    (a.rebuilt / f"{SET}.4cam" / "manifest.parquet").write_bytes((a.rebuilt / SET / "manifest.parquet").read_bytes())
    (a.rebuilt / SET / "manifest.parquet").unlink()          # the v3 manifest must not be what is read
    assert rs.check_public(a, g) == 0


def test_docs_describe_the_4cam_cut_and_have_no_dangling_references():
    recut_readme = (ARM / "recut" / "README.md").read_text()
    assert "t0-anchored 4cam cut" in recut_readme and "gold-eval-644.4cam" in recut_readme
    assert 'Re-cutting from upstream (level 3)' not in recut_readme and "$RECUT_ROOT as in the arm README" not in recut_readme
    assert "gold-eval-644.4cam.ids.parquet" in README and "gold-eval-644.4cam.ids.parquet" in CLEANROOM
    entry = PINS["entrypoints"]
    assert "recut" in entry["level_2"] and "rerun/run.sh --bench" in entry["level_3"]   # public numbering: 2 re-cut, 3 re-run
    rerun_readme = (ARM / "rerun" / "README.md").read_text()
    assert "--bench <bench> --work <scratch>/work --compare hf --repeat nuscenes:head" in rerun_readme   # the verbatim public launch line (M3)


def test_cleanroom_denies_the_mcp_resource_tools_and_gates_on_a_public_rescore():
    for tool in ("ListMcpResourcesTool", "ReadMcpResourceTool", "ReadMcpResourceDirTool"):
        assert tool in CLEANROOM
    gate = _section("## 1. Setup", "On your machine, bundle the tag")
    assert "rescore_check.py --hf <public snapshot> --rebuilt $G" in gate and "gold-eval-644.4cam" in gate
    assert "challenger.stream.jsonl" in CLEANROOM and "-p --model claude-opus-5-5" in CLEANROOM   # the print-mode launch line is recorded (M7)


def test_waymo_fetch_keeps_gcloud_state_in_a_throwaway_config_dir(tmp_path, monkeypatch):
    """M4: gcloud's token cache must not land in the default config directory beside the placed credential."""
    from badas3.eval.datasets import waymo as WY
    home = tmp_path / "home"
    (home / ".config/gcloud").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLOUDSDK_CONFIG", raising=False)
    fake = tmp_path / "gcloud"
    fake.write_text('#!/bin/sh\necho "$CLOUDSDK_CONFIG" >> "$FAKE_LOG"\ntouch "$CLOUDSDK_CONFIG/access_tokens.db"\nprintf x > "$4"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log"))
    ids = tmp_path / "ids"
    ids.mkdir()
    (ids / "waymo.sources.tsv").write_text("segment\tgs_path\tbytes\tmd5_hex\tcrc32c_hex\nseg1\t" + WY.BUCKET_ROOT
                                           + "validation/camera_image/seg1.parquet\t1\tx\ty\n")
    work = tmp_path / "work"
    ad = WY.Waymo()
    ad.ids_dir = ids
    ad.fetch(tmp_path / "up", "waymo", gcloud=str(fake), work=str(work))
    cfg = (tmp_path / "log").read_text().split()[0]
    assert cfg.startswith(str(work)) and not Path(cfg).exists()          # under --work, removed afterwards
    assert not list((home / ".config/gcloud").iterdir())                 # the default location is untouched
    assert (tmp_path / "up" / "validation/camera_image/seg1.parquet").read_bytes() == b"x"
    with pytest.raises(SystemExit, match="RECUT_GCLOUD"):
        monkeypatch.delenv("RECUT_GCLOUD", raising=False)
        ad.fetch(tmp_path / "up", "waymo")


def test_run_sh_public_mode_writes_compare_json():
    """M2: both comparisons write <out>/compare.json, the file the Outputs section of rerun/README.md lists."""
    src = (ARM / "rerun" / "run.sh").read_text()
    hf = src[src.index('if [ "$COMPARE" = hf ]'):src.index('elif [ "$COMPARE" = operator ]')]
    assert '--json "$OUT/compare.json"' in hf and "--recut" in hf


def test_rerun_generic_tolerance_is_reported_within_tolerance(tmp_path, capsys, monkeypatch):
    """golden.json `rerun.tolerance` ({"abs_m": 0.01, "rel": 0.02}): `rescore_check.py --rerun`, which
    `rerun/run.sh --compare operator` calls, reports a cell that is not exact but has every cell mean within 1 cm or 2 % of its
    value as WITHIN TOLERANCE (ok, not exact), names the rule, and fails a cell beyond it."""
    tol = {"abs_m": 0.01, "rel": 0.02}
    gold = {"minade6_1.0s": 0.1, "minade6_6.4s": 1.0, "minade6_6.4s_std": 0.5, "minfde6_6.4s": 2.0, "ade1_base_6.4s": 3.0, "fde1_6.4s": 6.0}
    near = {"minade6_1.0s": 0.109, "minade6_6.4s": 1.019, "minade6_6.4s_std": 0.9, "minfde6_6.4s": 2.039, "ade1_base_6.4s": 3.059, "fde1_6.4s": 6.119}
    name, fam, s = "BADAS-3.0 + K-way video, camera v0", "kway_camv0_video_wp", "nuscenes"
    hf, out = tmp_path / "hf", tmp_path / "out" / "results_local"
    (hf / "results" / "local").mkdir(parents=True)
    out.mkdir(parents=True)
    (hf / "results" / "local" / f"{fam}_{s}.jsonl").write_text("".join(json.dumps({"uuid": f"u{i}", "window_idx": 0, **gold}) + "\n" for i in range(3)))
    g = {"hf": {"tag": "t"}, "rerun": {"tolerance": tol},
         "models": {name: {"config": {"family": fam}, "results": {s: {"metrics": gold, "hf": {"ledger": f"results/local/{fam}_{s}.jsonl"}}}}}}
    monkeypatch.setattr(rs, "_operator", lambda pins: {"hf_repo": "o/p"})

    def run(new):
        (out / f"{fam}_{s}.jsonl").write_text("".join(json.dumps({"uuid": f"u{i}", "window_idx": 0, **new}) + "\n" for i in range(3)))
        (out / f"{fam}_{s}.json").write_text(json.dumps({"metrics": new}))
        a = argparse.Namespace(rerun=tmp_path / "out", model=None, sets=None, revision=None, hf_dir=hf, cache=tmp_path / "c", hf=None,
                               atol=0.0, json=tmp_path / "compare.json")
        return rs.check_rerun(a, g, {}), capsys.readouterr().out, json.loads(a.json.read_text())[0]

    code, text, row = run(gold)
    assert code == 0 and row["exact"] and "tolerance" not in row and "| MATCH |" in text and "more match" not in text
    code, text, row = run(near)
    assert code == 0 and row["ok"] and not row["exact"] and row["tolerance"]["ok"] and "| WITHIN TOLERANCE |" in text
    assert row["tolerance"]["tolerance"] == tol                                             # compare.json records the rule applied
    assert "0/1 re-run cells match" in text
    assert "1/1 more match within golden.json rerun.tolerance (every cell mean within 1 cm or 2 % of its value, whichever is larger" in text
    code, text, row = run({**near, "minade6_1.0s": 0.111})                       # 11 mm on a 0.1 m mean: over the 1 cm floor, and 11 %
    assert code == 1 and not row["ok"] and row["tolerance"]["bad"] == ["minade6_1.0s"] and "| DIFFERS |" in text
    code, text, row = run({**near, "fde1_6.4s": 6.121})                          # 2.02 % of 6 m
    assert code == 1 and row["tolerance"]["bad"] == ["fde1_6.4s"]


def test_public_sets_follow_the_golden_datasets_block():
    """A release without some datasets lists only the others as public; a golden.json with no `datasets` block keeps the six."""
    assert rs.public_sets({}) == rs.KNOWN_SETS
    g = {"datasets": {"av2-sensor": {"public": True}, "av2-tbv": {"public": True}, "waymo": {"public": False}, "nuscenes": {"public": False},
                      "nexar_3d_recon": {"public": False}}}
    assert rs.public_sets(g) == ["av2-sensor", "av2-tbv"]


def test_public_rescore_default_sets_come_from_the_golden(tmp_path, capsys):
    a, g = make_public(tmp_path)
    a.sets = None
    g["datasets"] = {SET: {"public": True}, "waymo": {"public": False}}      # one dataset left out: no cell, no ids, no set
    assert rs.check_public(a, g) == 0
    out = capsys.readouterr().out
    assert "1/1 public cells" in out and f"(sets: {SET})" in out


def test_an_adapter_stops_plainly_for_a_dataset_that_is_not_in_the_release(tmp_path):
    from badas3.eval.datasets.waymo import Waymo
    ad = Waymo()
    ad.ids_dir = tmp_path                     # no waymo.sources.tsv, no ids: the dataset is switched off
    with pytest.raises(B.NotIncluded, match="not included in this release"):
        ad.check(tmp_path, "waymo")
    with pytest.raises(B.NotIncluded, match="not included in this release"):
        ad.prepare(tmp_path, tmp_path / "out", "waymo", poses_only=True)


# CLEANROOM.md and pins.operator.json are operator-side files the public export leaves out: what needs them skips.
if not CLEANROOM:
    import inspect
    for _n, _f in list(globals().items()):
        if _n.startswith("test_") and callable(_f) and ("CLEANROOM" in inspect.getsource(_f) or "_cleanroom_" in inspect.getsource(_f)):
            globals()[_n] = pytest.mark.skip(reason="clean-room protocol not available in this checkout")(_f)


def test_rerun_generic_tolerance_rule():
    """golden.json `rerun.tolerance` (v1.22-cvpr on): |diff| <= max(abs_m, rel x value) for every cell mean."""
    rc = _load("rerun_compare_generic", ARM / "harness" / "rerun_compare.py") if "_load" in globals() else None
    if rc is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("rerun_compare_generic", ARM / "harness" / "rerun_compare.py")
        rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    tol = {"abs_m": 0.01, "rel": 0.02}
    golden = {"minade6_6.4s": 1.0, "minade6_6.4s_std": 5.0, "fde1_6.4s": 9.0, "minade6_1.0s": 0.1}
    ok = rc.compare_means({"minade6_6.4s": 1.019, "fde1_6.4s": 9.17, "minade6_1.0s": 0.109}, golden, tol)
    assert ok["ok"] and not ok["bad"]                                  # 1.9 %, 1.9 %, 9 mm under the 1 cm floor
    bad = rc.compare_means({"minade6_6.4s": 1.021, "fde1_6.4s": 9.0, "minade6_1.0s": 0.111}, golden, tol)
    assert not bad["ok"] and bad["bad"] == ["minade6_1.0s", "minade6_6.4s"]
