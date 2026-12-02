"""The scenario adapters (datasets.ncap, datasets.dca), the shared scorer wrapper and the fp16 mode of the predictor,
CPU only: published pins, the undistortion geometry, a DCA prepare on a synthetic Kaggle clip, and the dca task reading
the prepared frames."""
import csv
import json
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IDS = os.path.join(ROOT, "badas3", "eval", "datasets", "ids")


def test_both_scenario_adapters_are_registered():
    from badas3.eval.datasets import adapter_for_set, get_adapter
    from badas3.eval.datasets.base import SCENARIO
    for name in ("ncap", "dca"):
        a = get_adapter(name)
        assert a.kind == SCENARIO and a.sets[0] == name and adapter_for_set(name).name == name
        assert a.source and a.access and a.licence
    assert get_adapter("dca").sets == ("dca", "dca_twins") and adapter_for_set("dca_twins").name == "dca"


# ============================================================================ scorers
@pytest.mark.parametrize("arm", ["ncap", "dca"])
def test_the_vendored_scorers_resolve_and_match_their_manifests(arm):
    from badas3.eval import scorers
    up = scorers.resolve(arm)
    assert up == scorers.default_scorer(arm) and up.parts[-3:] == (arm, "harness", "upstream")
    assert scorers.check(arm, up) is not None


def test_scorer_refuses_when_absent(tmp_path):
    from badas3.eval import scorers
    with pytest.raises(SystemExit, match="vendored scorer"):
        scorers.resolve("dca", str(tmp_path))


def test_scorer_run_raises_on_a_failing_script(tmp_path):
    import sys
    from badas3.eval import scorers
    (tmp_path / "s.py").write_text("import sys; print('boom'); sys.exit(3)\n")
    with pytest.raises(SystemExit, match="s.py exited 3"):
        scorers.run("dca", [sys.executable, str(tmp_path / "s.py")])


# ============================================================================ ncap
def test_ncap_sources_pin_the_rig_tars_and_the_scorer_inputs():
    from badas3.eval.datasets.ncap import META, NCAP
    rows = {r["path"]: r for r in csv.DictReader(open(os.path.join(IDS, "ncap.sources.tsv")), delimiter="\t")}
    assert set(META) <= set(rows) and all(len(r["sha256"]) == 64 for r in rows.values())
    a = NCAP()
    only75 = {r["path"] for r in a.rows(["dashcam75"])}
    assert {"data/dashcam75_straight.tar", "data/dashcam75_junction.tar"} <= only75 and "data/dashcam_3cam150.tar" not in only75


def test_ncap_pins_follow_the_arm():
    from badas3.eval.datasets import ncap
    pins = json.load(open(os.path.join(ROOT, "benchmarks", "ncap", "harness", "pins.json")))
    assert pins["inputs"]["ledgers"]["hf_dataset_commit"] == ncap.NCAP_COMMIT


def test_ncap_check_reports_missing_files(tmp_path):
    from badas3.eval.datasets.ncap import NCAP
    v = NCAP().check(tmp_path, rigs=["dashcam_3cam150"])
    assert not v["ok"] and any("data/dashcam_3cam150.tar" in p for p in v["problems"])


# ============================================================================ dca
def test_dca_pins_follow_the_arm():
    from badas3.eval.datasets import dca
    pins = json.load(open(os.path.join(ROOT, "benchmarks", "dca", "harness", "pins.json")))
    assert pins["inputs"]["hf_dataset_commit"] == dca.DCA_COMMIT


def test_dca_id_map_covers_the_roster_once():
    from badas3.eval.datasets.dca import TSV_COLS
    rows = list(csv.DictReader(open(os.path.join(IDS, "dca.kaggle.tsv")), delimiter="\t"))
    assert len(rows) == 100 and len({r["uuid"] for r in rows}) == 100
    assert tuple(rows[0]) == TSV_COLS
    for r in rows:
        f = [float(k) for k in r["kaggle_frames"].split(",")]
        assert all(2 * k == int(2 * k) for k in f)                       # whole or half frame positions
        assert len(f) == 16 and f == sorted(f) and r["kaggle_path"].startswith("test-")
        assert r["kaggle_path"].endswith(f"/{r['kaggle_id']}.mp4") and len(r["kaggle_sha256"]) == 64
    sums = dict(line.split()[::-1] for line in open(os.path.join(IDS, "dca.frames.sha256")))
    assert set(sums) == {r["uuid"] for r in rows}


def test_undistort_maps_are_the_identity_without_distortion():
    from badas3.eval.datasets.dca import undistort_maps
    mx, my = undistort_maps({"f": 600.0, "cx": 32.0, "cy": 18.0, "k1": 0.0, "k2": 0.0}, 64, 36)
    assert np.allclose(mx, np.arange(64)[None, :]) and np.allclose(my, np.arange(36)[:, None])


def test_undistort_maps_pull_from_inside_for_barrel_distortion():
    from badas3.eval.datasets.dca import undistort_maps
    mx, _ = undistort_maps({"f": 600.0, "cx": 640.0, "cy": 360.0, "k1": -0.2, "k2": 0.03})
    assert mx[360, 0] > 0 and mx[360, 1279] < 1279 and abs(mx[360, 640] - 640) < 1e-3


def _video(path, n=40, w=64, h=36):
    cv2 = pytest.importorskip("cv2")
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), (i * 6) % 255, np.uint8))
    vw.release()


def _raw(tmp_path):
    """A one-clip raw tree: a 'Kaggle' video, the snapshot's T, roster, thresholds and SHA256SUMS, and its id files."""
    from badas3.eval.datasets.base import sha256_file
    from badas3.eval.datasets.dca import FINAL, TSV_COLS
    raw, ids = tmp_path / "raw", tmp_path / "ids"
    k = raw / "nexar_collision_prediction" / "test-public" / "positive"
    k.mkdir(parents=True)
    _video(k / "00042.mp4")
    snap = raw / "badas3-bench-dca"
    t = snap / FINAL / "T" / "u1"
    t.mkdir(parents=True)
    ego = [{"image_ref": f"frame_{i:04d}_0.jpg", "timestamp_sec": i / 30.0} for i in range(40)]
    (t / "tier3_export_smoothed.json").write_text(json.dumps({"ego_vehicle": {"trajectory": ego}}))
    (snap / FINAL / "SHA256SUMS").write_text(f"{sha256_file(t / 'tier3_export_smoothed.json')}  T/u1/tier3_export_smoothed.json\n")
    (snap / "roster.csv").write_text("uuid,anchor_t,horizon_s,v0_ms\nu1,1.0,4.0,8.0\n")
    (snap / "frozen_thresholds.json").write_text("{}\n")
    ids.mkdir()
    row = dict(uuid="u1", kaggle_id="00042", kaggle_path="test-public/positive/00042.mp4",
               kaggle_bytes=(k / "00042.mp4").stat().st_size, kaggle_sha256=sha256_file(k / "00042.mp4"),
               f=600.0, cx=32.0, cy=18.0, k1=0.0, k2=0.0, kaggle_frames=",".join(map(str, range(10, 26))),
               psnr_db_min="", psnr_db_mean="")
    with open(ids / "dca.kaggle.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TSV_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    return raw, ids


def test_dca_prepare_cuts_the_frames_from_the_kaggle_clip(tmp_path):
    from badas3.eval.datasets.dca import DCA, frames_sha256
    raw, ids = _raw(tmp_path)
    a = DCA()
    a.ids_dir = ids
    rep = a.prepare(raw, tmp_path / "out")
    z = np.load(tmp_path / "out" / "dca" / "frames" / "u1.npz")
    assert z["frames"].shape == (16, 36, 64, 3) and str(z["kaggle_id"]) == "00042"
    assert abs(int(z["frames"][0].mean()) - 60) <= 3 and abs(int(z["frames"][-1].mean()) - 150) <= 3   # frames 10 and 25
    assert rep.built == 1 and not rep.tier_a["exact"]                     # no frames.sha256 pinned in this tree
    (ids / "dca.frames.sha256").write_text(f"{frames_sha256(z['frames'])}  u1\n")
    assert a.prepare(raw, tmp_path / "out").exact
    for f in ("roster.csv", "frozen_thresholds.json", "T/u1/tier3_export_smoothed.json", "prepare_report.json"):
        assert (tmp_path / "out" / "dca" / f).is_file()


def test_dca_prepare_refuses_a_clip_not_as_pinned(tmp_path):
    from badas3.eval.datasets.dca import DCA
    raw, ids = _raw(tmp_path)
    with open(raw / "nexar_collision_prediction" / "test-public" / "positive" / "00042.mp4", "ab") as fh:
        fh.write(b"x")
    a = DCA()
    a.ids_dir = ids
    with pytest.raises(SystemExit, match="does not match its pins"):
        a.prepare(raw, tmp_path / "out")


def test_dca_task_dumps_the_prepared_frames(tmp_path):
    """tasks.dca on a prepared set reads frames/<uuid>.npz, not a video, through the fp16 preprocessing."""
    from badas3.eval.datasets.dca import DCA
    from badas3.eval.tasks import dca
    from test_dca import _StubModel, _cfg
    raw, ids = _raw(tmp_path)
    a = DCA()
    a.ids_dir = ids
    a.prepare(raw, tmp_path / "set")
    m = _StubModel()
    res = dca.run_dca(_cfg(tmp_path / "set" / "dca", stages="dump", limit=1), model=m)
    info = json.load(open(tmp_path / "set" / "dca" / "out" / "plans" / "u1" / "plan_info.json"))
    assert info["source"] == "public clips (prepare dca)" and info["pick"] == 2 and res["plans"].endswith("plans")
    assert "kaggle" not in json.dumps(info).lower() and info["frames"] == "frames/u1.npz"     # no Kaggle id, no local path
    assert tuple(m.seen.shape) == (1, 3, 16, 32, 32) and str(m.seen.dtype) == "torch.float16"


def test_fp16_pixels_is_the_dca_preprocessing():
    import torch
    from badas3.eval.model import fp16_pixels
    from badas3.processing_badas3 import preprocess_frame_gpu
    from test_dca import _StubModel
    m = _StubModel()
    frames = [np.random.default_rng(i).integers(0, 255, (36, 64, 3), dtype=np.uint8) for i in range(16)]
    x = fp16_pixels(m, frames)
    ref = torch.stack([preprocess_frame_gpu(f, "cpu", True, 32, [0.5] * 3, [0.5] * 3, torch.float16) for f in frames], 0)
    assert x.dtype == torch.float16 and torch.equal(x[0], ref.permute(1, 0, 2, 3))


def test_remap_bilinear_is_explicit_float64_math():
    """The DCA frames are remapped in NumPy, not cv2.remap (whose bytes differ between OpenCV 4.13 and 5.0): identity
    maps return the image, half-pixel maps the mean of the neighbours, outside pixels 0, rounding half up."""
    from badas3.eval.datasets.dca import remap_bilinear, undistort
    img = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    my, mx = np.meshgrid(np.arange(4.0), np.arange(5.0), indexing="ij")
    assert np.array_equal(remap_bilinear(img, mx, my), img.astype(np.float64))
    half = remap_bilinear(img, mx[:, :4] + 0.5, my[:, :4])
    assert np.allclose(half, (img[:, :4].astype(float) + img[:, 1:].astype(float)) / 2)
    assert np.all(remap_bilinear(img, mx - 10, my) == 0)
    one = np.full((2, 2, 3), 0.5)
    cam = {"f": 600.0, "cx": 0.5, "cy": 0.5, "k1": 0.0, "k2": 0.0}
    assert np.all(undistort([one], cam) == 1)                              # 0.5 rounds up, not to even
