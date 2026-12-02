"""DCA-Bench external planners from the public clips, CPU only: the Kaggle staging rules of
benchmarks/dca/external/stage_kaggle.py, the runner and its pins, the plan converter, and the vendored planning code."""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXT = os.path.join(ROOT, "benchmarks", "dca", "external")


def _stage():
    pytest.importorskip("cv2")
    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location("stage_kaggle", os.path.join(EXT, "stage_kaggle.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_cut_frame_is_badas3s_and_every_instant_is_inside_the_window():
    st = _stage()
    from badas3.eval.datasets import dca
    for set_name in ("dca", "dca_twins"):
        row = dca.DCA().rows(set_name)[0]
        anchor = float(row["twin_cut"]) if set_name == "dca_twins" else -1.0
        pos = dca.positions(row)
        assert st.kaggle_position(row, anchor, anchor) == pos[-1]                        # the cut frame is BADAS-3.0's
        assert st.kaggle_position(row, anchor, anchor - 15 / 8) == pos[0]
        q = [st.kaggle_position(row, anchor, anchor + o) for o in st.QWEN_OFFSETS_S + st.ALPAMAYO_OFFSETS_S]
        assert all(2 * p == int(2 * p) for p in q) and pos[0] <= min(q) and max(q) <= pos[-1]
        a = [st.kaggle_position(row, anchor, anchor + o) for o in st.ALPAMAYO_OFFSETS_S]
        assert a == sorted(a) and len(set(a)) == 4                                        # never one frame twice
        with pytest.raises(ValueError):
            st.kaggle_position(row, anchor, anchor - 2.0)


def test_quat_z_is_scipys_scalar_last_z_rotation():
    st = _stage()
    for a in (-3.0, -0.4, 0.0, 0.7, 2.9):
        q = np.array(st.quat_z(a))
        assert np.isclose(np.linalg.norm(q), 1.0) and q[0] == q[1] == 0.0
        assert np.isclose(2 * np.arctan2(q[2], q[3]), a)
    sp = pytest.importorskip("scipy.spatial.transform")
    for a in (-3.0, 0.7, 2.9):
        assert np.allclose(st.quat_z(a), sp.Rotation.from_euler("z", a).as_quat())


def test_run_sh_parses_and_reads_every_pin():
    sh = os.path.join(EXT, "run.sh")
    subprocess.run(["bash", "-n", sh], check=True)
    s = open(sh).read()
    pins = json.load(open(os.path.join(EXT, "pins.json")))
    for key in ("r1.checkpoint", "r1.revision", "r15.revision", "r15.vlm_revision", "r15.processor_revision",
                "a2s.checkpoint", "a2s.revision", "qwen_drive.checkpoint", "qwen_drive.revision", "simwam.checkpoint",
                "simwam.revision"):
        assert f"pin {key}" in s, key
        d = pins
        for k in key.split("."):
            d = d[k]
        if key.endswith("revision"):
            assert len(d) == 40 and int(d, 16) >= 0
    assert "--seed 0" in s and "--K 6" in s and "--num-inference-steps 20" in s and "--n-cameras 1" in s
    assert set(pins["simwam"]["weights"]) == {"simwam_sft", "simwam_rl"}


def test_env_locks_carry_no_local_path():
    for f in os.listdir(os.path.join(EXT, "env")):
        t = open(os.path.join(EXT, "env", f)).read()
        assert "/home/" not in t and "file://" not in t, f


def test_to_plans_writes_the_dataset_layout(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    rows = []
    for u in ("u1", "u2"):
        for k in range(6):
            rows.append({"uuid": u, "model": f"alpamayo_r1_front_k{k}", "pred_xy": [[float(i + k), 0.0] for i in range(64)]})
        rows.append({"uuid": u, "model": "qwen_drive_sft_argmax", "pred_xy": [[float(i), 1.0] for i in range(50)]})
    d = pd.DataFrame(rows)
    (tmp_path / "dumps").mkdir()
    d[d.model.str.startswith("alpamayo")].to_parquet(tmp_path / "dumps" / "r1.parquet")
    d[d.model.str.startswith("qwen")].to_parquet(tmp_path / "dumps" / "qwen_sft.parquet")
    pd.DataFrame({"uuid": ["u1", "u2"]}).to_csv(tmp_path / "roster.csv", index=False)
    r = subprocess.run([sys.executable, os.path.join(EXT, "to_plans.py"), "--dumps", str(tmp_path / "dumps"), "--roster",
                        str(tmp_path / "roster.csv"), "--out", str(tmp_path / "plans")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    a = np.load(tmp_path / "plans" / "u2" / "alpamayo_r1_front.npy")
    assert a.shape == (6, 40, 2) and a.dtype == np.float64 and a[3, 0, 0] == 3.0
    assert np.load(tmp_path / "plans" / "u1" / "qwen_drive_sft_argmax.npy").shape == (1, 40, 2)


def test_the_vendored_planning_code_matches_its_manifest_and_carries_no_name():
    up = os.path.join(ROOT, "benchmarks", "dca", "harness", "upstream")
    man = json.load(open(os.path.join(up, "MANIFEST.json")))["files"]
    for f in ("scripts/dump_predictions_alpamayo_ncap.py", "scripts/dump_predictions_qwen_drive_ncap.py",
              "scripts/dump_predictions_simwam_ncap.py", "src/badas_autonomy/core/models/adapters/qwen_drive.py"):
        assert f in man
    for f in ("src/badas_autonomy/core/__init__.py", "src/badas_autonomy/core/models/__init__.py",
              "src/badas_autonomy/core/models/adapters/__init__.py", "src/badas_autonomy/viz/__init__.py"):
        assert open(os.path.join(up, f)).read() == ""                  # emptied package markers: no model code loads
    assert "lorenzo" not in open(os.path.join(up, "src/badas_autonomy/core/models/adapters/qwen_drive.py")).read().lower()
