"""DCA-Bench twins, CPU only: the pair rule of benchmarks/dca/twins/score_pairs.py, the twin set of
badas3.eval.datasets.dca (metadata rows, roster, twins.json), the dca task on a twin set, and the twin pins."""
import csv
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TWINS = os.path.join(ROOT, "benchmarks", "dca", "twins")
PINS = os.path.join(ROOT, "benchmarks", "dca", "harness", "pins.json")
IDS = os.path.join(ROOT, "badas3", "eval", "datasets", "ids")


def _score_pairs():
    pytest.importorskip("shapely")
    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location("score_pairs", os.path.join(TWINS, "score_pairs.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _line(v0, decel, n=41, dt=0.1):
    """A straight plan at 0, dt, ... (origin first) braking at `decel` from `v0`, stopped at zero."""
    v = np.maximum(v0 - decel * dt * np.arange(n), 0.0)
    x = np.r_[0.0, np.cumsum(v[:-1] * dt)]
    return np.c_[x, np.zeros(n)]


# ============================================================================ the pair rule
def test_constant_speed_has_no_braking():
    sp = _score_pairs()
    assert sp.peak_decel(_line(12.0, 0.0), 12.0) == pytest.approx(0.0, abs=1e-9)


def test_a_full_brake_is_a_false_positive_and_drivable():
    sp = _score_pairs()
    pk = sp.peak_decel(_line(15.0, 6.0), 15.0)
    assert sp.FP_DECEL < pk <= sp.DRIVABLE_DECEL
    assert pk == pytest.approx(6.0, abs=0.7)          # 0.2 s central differences lag the first step


def test_a_plan_slower_than_the_car_is_charged_the_braking():
    """The speed series starts at the car's true speed: a plan cruising at 8 m/s from a car at 15 m/s needs
    14 m/s^2 over the first 0.5 s, above both thresholds."""
    sp = _score_pairs()
    assert sp.peak_decel(_line(8.0, 0.0), 15.0) > sp.DRIVABLE_DECEL
    assert sp.peak_decel(_line(8.0, 0.0), 8.0) == pytest.approx(0.0, abs=1e-9)


def test_thresholds_are_the_papers():
    sp = _score_pairs()
    assert (sp.FP_DECEL, sp.FP_LATERAL_M, sp.DRIVABLE_DECEL, sp.TWIN_HORIZON_S) == (3.5, 2.5, 8.8, 4.0)
    assert [r[0] for r in sp.ROWS][:4] == ["full_brake", "recorded", "badas3_320", "exp002"]
    assert len(sp.ROWS) == 11


# ============================================================================ the twin set
def _twin_rows():
    with open(os.path.join(IDS, "dca_twins.kaggle.tsv"), newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_twin_rows_reuse_the_incident_file_and_camera():
    from badas3.eval.datasets import dca
    inc = {r["uuid"]: r for r in dca.DCA().rows("dca")}
    rows = dca.DCA().rows("dca_twins")
    assert rows and len(rows) == len({r["uuid"] for r in rows})
    for r in rows:
        i = inc[r["uuid"]]
        for k in ("kaggle_id", "kaggle_path", "kaggle_bytes", "kaggle_sha256", "f", "cx", "cy", "k1", "k2", "affine"):
            assert r[k] == i[k], (r["uuid"], k)
        pos = [float(p) for p in r["kaggle_frames"].split(",")]
        assert len(pos) == 16 and pos == sorted(pos) and pos[0] >= 0
        assert all(2 * p == int(2 * p) for p in pos)                       # the half-frame grid
        assert int(r["n_clamped"]) == 0
        assert max(pos) < min(dca.positions(i))                              # the twin is before the incident's input


def test_twin_frames_are_pinned_for_every_row():
    shas = dict(reversed(line.split()) for line in open(os.path.join(IDS, "dca_twins.frames.sha256")))
    assert set(shas) == {r["uuid"] for r in _twin_rows()}


def test_twin_roster_and_marker(tmp_path):
    from badas3.eval.datasets import dca
    from badas3.eval.tasks.dca import twin_set
    rows = dca.DCA().rows("dca_twins")[:3]
    tsv = dca.ids_file("dca_twins.kaggle.tsv")
    dca.write_twin_roster(tmp_path, rows, tsv)
    with open(tmp_path / "roster.csv", newline="") as fh:
        got = list(csv.DictReader(fh))
    assert [g["uuid"] for g in got] == [r["uuid"] for r in rows]
    assert [g["anchor_t"] for g in got] == [r["twin_cut"] for r in rows]
    assert {g["horizon_s"] for g in got} == {"4"}
    marker = twin_set(tmp_path)
    assert marker["clips"] == 3 and marker["set"] == "dca_twins" and marker["dataset_prefix"] == dca.TWINS
    assert twin_set(tmp_path / "nowhere") is None


def test_the_dca_task_dumps_a_twin_set_and_refuses_to_score_it(tmp_path):
    from types import SimpleNamespace
    from badas3.eval.tasks import dca as task
    (tmp_path / "twins.json").write_text(json.dumps({"set": "dca_twins", "clips": 88}))
    (tmp_path / "frames").mkdir()
    cfg = SimpleNamespace(stages="dump,score,row", limit=None, root=str(tmp_path), out=str(tmp_path / "o"),
                          scorer=None, roster=None, hf_repo=None, hf_revision=None, expect_commit=None,
                          model="m", device="cpu", revision=None, cb_python=None)
    with pytest.raises(SystemExit, match="score_pairs"):
        task.run_dca(cfg)


def test_twin_set_is_known_to_the_adapter():
    from badas3.eval.datasets import dca
    assert dca.DCA.sets == ("dca", "dca_twins")
    with pytest.raises(KeyError):
        dca.DCA().check_set("dca_twin")


# ============================================================================ pins
def test_twin_pins_are_well_formed():
    p = json.load(open(PINS))["twins"]
    assert p["prefix"] == "twins_2026-11-18" and p["public_prefix"] == "public_2026-11-18"
    hexes = [p["sums_sha256"], *p["kaggle_labels"]["files_sha256"].values(), *p["outputs"].values()]
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in hexes)
    assert set(p["outputs"]) == {"selection.csv", "per_window.csv", "summary.csv", "summary.json"}
    assert p["kaggle_labels"]["revision"] == __import__("badas3.eval.datasets.dca", fromlist=["x"]).KAGGLE_REVISION


def test_rederive_sh_parses_and_runs_the_twin_scripts():
    sh = os.path.join(ROOT, "benchmarks", "dca", "harness", "rederive.sh")
    subprocess.run(["bash", "-n", sh], check=True)
    s = open(sh).read()
    assert "twins/select_twins.py" in s and "twins/score_pairs.py" in s


@pytest.mark.parametrize("script", ["select_twins.py", "score_pairs.py"])
def test_twin_scripts_have_help(script):
    pytest.importorskip("shapely")
    r = subprocess.run([sys.executable, os.path.join(TWINS, script), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "usage" in r.stdout
