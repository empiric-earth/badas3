"""The source profile (badas3.profile): camera -> presentation, calibration factors with provenance, save / load, and
the one path through which prepare, run and the inference pipeline use it. Synthetic, CPU only."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from badas3 import presentation as P
from badas3.calibration import MIN_PAIRS, gated_ratio_k
from badas3.profile import SCHEMA, SourceProfile, validate

sys.path.insert(0, str(Path(__file__).parent))


# ============================================================================ camera -> presentation
def test_builtin_profiles_are_the_shipped_lens_constants():
    for s, want in {"waymo": (1.798, 1.517), "nuscenes": (1.319, 1.319), "av2-sensor": (1.911, 0.814), "av2-tbv": (1.812, 0.771),
                    "waymo-long": (1.798, 1.517), "av2-long": (1.911, 0.814)}.items():
        prof = SourceProfile.for_set(s, 0.60)
        assert (prof.presentation["sx"], prof.presentation["sy"], prof.presentation["rule"]) == (*want, "lens-matched")
        assert prof.presenter() == P.Presentation(*want, 0.60, prof.camera["source"])
    assert SourceProfile.for_set("waymo", None).presentation == {"rule": "squash"}
    assert SourceProfile.for_set("nexar_3d_recon", None).presenter() is None      # no constants needed when off
    with pytest.raises(KeyError):
        SourceProfile.for_set("nexar_3d_recon", 0.60)


def test_presentation_rules_in_order():
    cam = lambda f, w=1920, h=1080: SourceProfile.from_camera("c", fx=f * w, width=w, height=h)
    assert cam(0.60).presentation == {"rule": "in-envelope", "sx": 1.0, "sy": 1.0, "target": 0.60} and cam(0.60).presenter() is None
    assert cam(0.48).presentation["rule"] == "in-envelope"
    n = cam(0.90)                                                    # narrower: canvas width fx / 0.60, 16:9
    assert n.presentation == {"rule": "lens-matched", "sx": 1.5, "sy": 1.5, "target": 0.60}
    assert cam(0.30).presentation["rule"] == "wider" and cam(0.30).presenter() is None    # not validated, unchanged
    tall = cam(0.55, 1440, 1080)                                     # 4:3 inside the envelope: width kept, 16:9 by a crop
    assert tall.presentation["rule"] == "in-envelope" and tall.presentation["sx"] == 1.0 and tall.presentation["sy"] == 0.75
    out = tall.present(np.zeros((1080, 1440, 3), np.uint8))
    assert out.shape == (810, 1440, 3)


def test_generic_presentation_is_a_16_9_canvas_at_the_frame_width():
    g = SourceProfile.from_camera("g", width=1280, height=960)       # nothing known but the size
    assert g.camera == {"width": 1280, "height": 960, "source": "none"}
    assert g.presentation == {"rule": "generic", "sx": 1.0, "sy": 0.75, "target": None}
    f = np.arange(960, dtype=np.uint8)[:, None, None].repeat(1280, 1).repeat(3, 2)
    out = g.present(f)
    assert out.shape == (720, 1280, 3) and (out[:, 0, 0] == f[120:840, 0, 0]).all()          # centre crop
    wide = SourceProfile.from_camera("w", width=1242, height=375)    # 3.3:1: black bars above and below
    out = wide.present(np.full((375, 1242, 3), 9, np.uint8))
    assert out.shape == (round(375 * wide.presentation["sy"]), 1242, 3) and abs(out.shape[1] / out.shape[0] - 16 / 9) < 0.01
    assert out[0].max() == 0 and out[out.shape[0] // 2].min() == 9
    assert SourceProfile.from_camera("s", width=1920, height=1080).presenter() is None       # already 16:9: untouched
    with pytest.raises(ValueError, match="width and height"):
        SourceProfile.from_camera("x")


def test_field_of_view_is_an_alternative_to_the_focal_length():
    h = SourceProfile.from_camera("h", hfov_deg=50.0, width=1920, height=1080)
    fx = 0.5 * 1920 / math.tan(math.radians(25.0))
    assert h.camera["fx"] == pytest.approx(fx) and h.camera["fx_over_w"] == round(fx / 1920, 4) and h.camera["hfov_deg"] == 50.0
    assert h.presentation == SourceProfile.from_camera("f", fx=fx, width=1920, height=1080).presentation
    assert h.presentation["rule"] == "lens-matched" and h.presentation["sx"] == round(fx / 1920 / 0.60, 3)
    assert SourceProfile.from_camera("n", hfov_deg=2 * math.degrees(math.atan(0.5 / 0.60)), width=1920, height=1080).presenter() is None
    with pytest.raises(ValueError):
        P.camera(hfov_deg=50.0)                                      # a field of view needs the image size
    with pytest.raises(ValueError):
        P.camera(hfov_deg=180.0, width=10, height=10)


def test_canvas_on_a_gpu_frame_equals_the_numpy_canvas():
    torch = pytest.importorskip("torch")
    f = np.random.default_rng(0).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    for sx, sy in ((1.798, 1.517), (1.911, 0.814), (1.0, 0.75), (0.8, 1.3), (1.0, 1.0)):
        a = P.canvas(f, sx, sy)
        b = P.canvas(torch.from_numpy(f).permute(2, 0, 1), sx, sy).permute(1, 2, 0).numpy()
        assert a.shape == b.shape and np.array_equal(a, b)


# ============================================================================ the file
def _calibrated():
    prof = SourceProfile.from_camera("cam", hfov_deg=70.0, width=1920, height=1080, source="datasheet")
    p = list(np.linspace(3, 15, 12)); g = [1.2 * x for x in p]
    prof.calibration["speed"] = {**gated_ratio_k(p, g), "rule_version": 1, "pairs": "speed", "windows": [["u", i] for i in range(12)]}
    prof.model, prof.created = {"id": "nexar-ai/badas-3.0", "revision": "3.10.0"}, "2026-11-13"
    return prof


def test_save_load_round_trip_is_exact_and_deterministic(tmp_path):
    prof = _calibrated()
    a = prof.save(tmp_path / "a.json")
    back = SourceProfile.load(a)
    assert back == prof and back.k("speed") == prof.k("speed") == (12 * 1.2 + 1) / 13 and back.k("track") is None
    assert back.save(tmp_path / "b.json").read_bytes() == a.read_bytes()
    d = json.loads(a.read_text())
    assert d["schema"] == SCHEMA and list(d) == sorted(d) and d["calibration"]["speed"]["windows"][0] == ["u", 0]
    assert d["calibration"]["speed"]["gate_closed"] is False and d["model"]["revision"] == "3.10.0"


@pytest.mark.parametrize("edit,msg", [
    (lambda d: d.update(schema="badas3.source_profile/0"), "schema"),
    (lambda d: d.pop("schema"), "schema"),
    (lambda d: d.update(extra=1), "unknown keys"),
    (lambda d: d["presentation"].update(rule="zoom"), "presentation.rule"),
    (lambda d: d["presentation"].pop("sx"), "sx and sy"),
    (lambda d: d["calibration"].update(yaw={"rule": "gated-ratio", "k": 1.0}), "output 'yaw'"),
    (lambda d: d["calibration"]["speed"].update(k=float("nan")), "positive finite"),
    (lambda d: d["calibration"]["speed"].update(k=None), "positive finite"),
    (lambda d: d["calibration"]["speed"].update(rule="median"), "rule must be"),
])
def test_load_validates(tmp_path, edit, msg):
    d = _calibrated().to_dict()
    edit(d)
    (tmp_path / "p.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match=msg):
        SourceProfile.load(tmp_path / "p.json")
    with pytest.raises(ValueError, match="not a valid source profile"):
        validate([1, 2])


def test_a_profile_fitted_with_another_model_revision_warns_or_refuses(tmp_path):
    p = _calibrated().save(tmp_path / "p.json")
    SourceProfile.load(p, model_revision="3.10.0")
    with pytest.warns(UserWarning, match="fitted with model revision 3.10.0"):
        SourceProfile.load(p, model_revision="3.11.0")
    with pytest.raises(ValueError, match="refit"):
        SourceProfile.load(p, model_revision="3.11.0", strict=True)
    bare = SourceProfile.for_set("waymo").save(tmp_path / "bare.json")          # no factors: nothing to mismatch
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SourceProfile.load(bare, model_revision="3.11.0")


# ============================================================================ calibration: one estimator, at least 10 windows
def test_fewer_than_ten_usable_windows_is_refused_unless_lowered():
    from badas3.eval.tasks import calibrate_fewshot
    rows = [(5.0 + i, 1.2 * (5.0 + i)) for i in range(9)] + [(0.01, 5.0)]         # 9 usable, 1 not
    fit = lambda **kw: calibrate_fewshot(iter(rows), lambda r: r[0], lambda r: r[1], 10, key=lambda r: r[0], **kw)
    with pytest.raises(ValueError, match="9 usable labelled windows.*at least 10"):
        fit(min_pairs=MIN_PAIRS)
    k, used, rec = fit(min_pairs=9, fit_partial=False)               # lowered knowingly: the fit stands
    assert used == 10 and rec["n"] == 9 and k == pytest.approx((9 * 1.2 + 1) / 10) and rec["windows"] == [5.0 + i for i in range(9)]
    assert rec["rule_version"] == 2
    assert fit(fit_partial=False)[0] is None                         # the benchmark's ego protocol (min 0): no fit, k = 1


def test_there_is_one_estimator():
    import badas3.calibration as C
    import badas3.eval.run as R
    import badas3.eval.tasks as T
    assert T.gated_ratio_k is C.gated_ratio_k and not any(hasattr(m, n) for m in (C, T, R) for n in ("fewshot_k", "RULES", "FEWSHOT_RULES"))
    src = Path(C.__file__).read_text()
    assert "gated_ratio_k(" in src.split("def speed_factor_from_examples")[1].split("def calibrate_model_speed")[0]
    for mod in ("eval/tasks/__init__.py", "eval/tasks/trajectory.py", "eval/tasks/ego_pose.py", "eval/tasks/speed.py", "profile.py",
                "eval/profile.py", "pipeline.py"):
        assert "math.fsum" not in (Path(C.__file__).parent / mod).read_text(), mod        # no second copy of the arithmetic
    for gone in ("badas3.eval.lens", "badas3.eval.windows"):                               # one module per thing, one name each
        with pytest.raises(ModuleNotFoundError):
            __import__(gone)


# ============================================================================ run: flags construct a profile; --profile reuses one
import test_fewshot as F     # noqa: E402  (the stand-in windows and runners of the few-shot tests)


def _run_pose(tmp_path, monkeypatch, **kw):
    E, calls = F._patch_pose(monkeypatch, F._PoseRunner())
    res = E.run_ego_pose_2s(F._pose_cfg(tmp_path, "ego_pose_2s", **kw), runner=F._PoseRunner())
    return res, calls


def test_flags_and_profile_are_one_path(tmp_path, monkeypatch):
    """--speed-factor K, a profile holding K, and an in-run fit that gives K apply the same factor to the same predictor."""
    fitted, calls = _run_pose(tmp_path, monkeypatch)
    rec = fitted["_run"]["fewshot"]
    assert fitted["_run"]["profile"]["calibration"] == {"track": rec} and fitted["_run"]["profile"]["schema"] == SCHEMA
    assert rec["windows"] == [f"w{i:02d}" for i in range(11) if i != 1] and rec["rule_version"] == 2
    k = rec["k"]
    scored = {r["key"]: r for r in fitted["s/badas:fewshot"]["rows"]}
    prof = SourceProfile.from_dict(fitted["_run"]["profile"])
    path = prof.save(tmp_path / "p.json")
    reused, calls = _run_pose(tmp_path, monkeypatch, profile=str(path))
    assert all(c[1] == "fewshot" and c[2] == k for c in calls) and len(calls) == 14      # no zero-shot pass: nothing fitted
    assert reused["_run"]["calibration_windows"] == 0 and reused["_run"]["fewshot"] == rec and reused["_run"]["profile"] == prof.to_dict()
    rows = {r["key"]: r for r in reused["s/badas:fewshot"]["rows"]}
    assert len(rows) == 14 and all(rows[key] == scored[key] for key in scored)             # same predictions, bit for bit
    fixed, _ = _run_pose(tmp_path, monkeypatch, speed_factor=k)
    assert fixed["_run"]["profile"]["calibration"] == {"track": {"rule": "fixed", "k": k}}
    assert {r["key"]: r for r in fixed["s/badas:fewshot"]["rows"]} == rows


def test_a_profile_without_the_factor_is_an_error_not_a_silent_fit(tmp_path, monkeypatch):
    path = SourceProfile(name="s").save(tmp_path / "bare.json")
    with pytest.raises(ValueError, match="holds no 'track' factor"):
        _run_pose(tmp_path, monkeypatch, profile=str(path))
    cfg = F._pose_cfg(tmp_path, "ego_pose_2s", profile=str(path)); cfg.speed_source = "head"
    E, _ = F._patch_pose(monkeypatch, F._PoseRunner())
    res = E.run_ego_pose_2s(cfg, runner=F._PoseRunner())             # zero-shot with the profile's preprocessing: fine
    assert res["_run"]["fewshot"] is None and res["_run"]["profile"]["name"] == "s"


def test_lens_match_flag_and_profile_present_sequences_identically(tmp_path, monkeypatch):
    from badas3.eval.run import RunConfig
    from badas3.eval.tasks import source_profile
    flag = source_profile(RunConfig(model="m", set_name="waymo-long", root=str(tmp_path), lens_match=0.60), native=True)
    assert flag == SourceProfile.for_set("waymo-long", 0.60) and (flag.presenter().sx, flag.presenter().sy) == (1.798, 1.517)
    path = flag.save(tmp_path / "w.json")
    assert source_profile(RunConfig(model="m", set_name="anything", root=str(tmp_path), profile=str(path)), native=True) == flag
    assert source_profile(RunConfig(model="m", set_name="waymo-long", root=str(tmp_path)), native=True).presenter() is None
    # a window set: --lens-match is not applied at run time (prepare did it), and an unknown set needs no constants
    assert source_profile(RunConfig(model="m", set_name="nexar_3d_recon", root=str(tmp_path), lens_match=0.60), tmp_path).presenter() is None


def test_a_prepared_set_carries_its_presentation_and_a_mismatching_profile_is_refused(tmp_path):
    from badas3.eval.run import RunConfig
    from badas3.eval.tasks import prepared_profile, source_profile
    assert prepared_profile(tmp_path) is None
    (tmp_path / "prepare_report.json").write_text(json.dumps({"notes": {"profile": SourceProfile.for_set("waymo").to_dict()}}))
    got = source_profile(RunConfig(model="m", set_name="waymo", root=str(tmp_path)), tmp_path)
    assert got == SourceProfile.for_set("waymo")                     # what prepare recorded: camera, constants and all
    ok = SourceProfile.for_set("waymo").save(tmp_path / "ok.json")
    assert source_profile(RunConfig(model="m", set_name="waymo", root=str(tmp_path), profile=str(ok)), tmp_path).name == "waymo"
    bad = SourceProfile.for_set("nuscenes").save(tmp_path / "bad.json")
    with pytest.raises(ValueError, match="prepared with presentation"):
        source_profile(RunConfig(model="m", set_name="waymo", root=str(tmp_path), profile=str(bad)), tmp_path)
    (tmp_path / "prepare_report.json").write_text(json.dumps({"notes": {"profile": SourceProfile.for_set("nuscenes").to_dict()}}))
    assert prepared_profile(tmp_path) == SourceProfile.for_set("nuscenes")
    # a poses-only report records no presentation and needs none; a clip set without the record is refused
    (tmp_path / "prepare_report.json").write_text(json.dumps({"poses_only": True, "notes": {}}))
    assert prepared_profile(tmp_path) is None
    (tmp_path / "prepare_report.json").write_text(json.dumps({"poses_only": False, "notes": {}}))
    with pytest.raises(ValueError, match="prepare it again"):
        source_profile(RunConfig(model="m", set_name="waymo", root=str(tmp_path)), tmp_path)


# ============================================================================ prepare, fit and reuse on user videos
from test_eval_framework import ffmpeg, write_video  # noqa: E402,F401


def _speeds(path, seconds, v):
    path.write_text("t,speed_mps\n" + "".join(f"{t:.2f},{v}\n" for t in np.arange(0.0, seconds + 0.01, 0.25)))
    return path


class _HeadRunner:
    """Stands in for BADAS3Runner: the speed head reads every window 1.25x slow (8 m/s on a 10 m/s drive)."""
    def speed_head(self, frames):
        return 8.0


def _fit_args(tmp_path, **kw):
    from badas3.eval.__main__ import main  # noqa: F401  (the parser is built there)
    import argparse
    from badas3.eval.profile import add_commands
    ap = argparse.ArgumentParser(); add_commands(ap.add_subparsers(dest="cmd"))
    argv = ["profile", "fit", "--out", str(tmp_path / "cam.profile.json")]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return ap.parse_args(argv)


def test_fit_a_profile_on_a_video_then_prepare_another_with_it(tmp_path, ffmpeg):
    pytest.importorskip("torch")
    from badas3.eval import profile as EP
    from badas3.eval.datasets import get_adapter
    from badas3.eval.formats import V3Manifest, squash
    v = write_video(tmp_path / "a.mp4", 10.0, 21.0, w=320, h=240)                  # 4:3, 21 s: 13 labelled windows
    _speeds(tmp_path / "a.speeds.csv", 21.0, 10.0)
    prof = EP.fit(_fit_args(tmp_path, video=v, ffmpeg=ffmpeg), runner=_HeadRunner())
    assert prof.presentation == {"rule": "generic", "sx": 1.0, "sy": 0.75, "target": None} and prof.camera["source"] == "none"
    c = prof.calibration["speed"]
    assert c["n"] == 10 and c["k_hat"] == pytest.approx(1.25) and c["gate_closed"] is False and c["pairs"] == "speed"
    assert c["k"] == pytest.approx((10 * 1.25 + 1) / 11) and len(c["windows"]) == 10 and c["windows"][0] == ["a", 0]
    saved = SourceProfile.load(tmp_path / "cam.profile.json")
    assert saved == prof and saved.model["id"] == "nexar-ai/badas-3.0" and saved.created
    assert "k = 1.2273" in EP.describe(saved) and "generic" in EP.describe(saved)
    # the windows were cut through the profile's canvas: the 4:3 frame cropped to 16:9, then squashed
    man = V3Manifest(tmp_path / "cam.profile.work" / "prepared" / "video")
    import cv2
    cap = cv2.VideoCapture(str(v)); ok, f0 = cap.read(); cap.release()
    got = man[0].frames(rgb=False)[0]
    want, plain = squash(prof.present(f0)), squash(f0)
    assert np.abs(got.astype(int) - want.astype(int)).mean() < np.abs(got.astype(int) - plain.astype(int)).mean()
    # another video of the same source: prepared with the saved profile, nothing fitted
    w = write_video(tmp_path / "b.mp4", 10.0, 4.0, w=320, h=240)
    rep = get_adapter("video").prepare_set(w, tmp_path / "o", "video", ffmpeg=ffmpeg, profile=saved)
    assert rep.notes["profile"]["presentation"] == prof.presentation and rep.notes["profile"]["calibration"] == {}
    # too few labelled windows: refused with the count, unless lowered
    s = write_video(tmp_path / "short.mp4", 10.0, 12.0, w=320, h=240)
    _speeds(tmp_path / "short.speeds.csv", 12.0, 10.0)
    with pytest.raises(SystemExit, match="usable labelled windows.*at least 10"):
        EP.fit(_fit_args(tmp_path, video=s, ffmpeg=ffmpeg, work=tmp_path / "w2"), runner=_HeadRunner())
    low = EP.fit(_fit_args(tmp_path, video=s, ffmpeg=ffmpeg, work=tmp_path / "w2", min_windows=3), runner=_HeadRunner())
    assert low.calibration["speed"]["n"] == 4
    with pytest.raises(SystemExit, match="no labels"):
        EP.fit(_fit_args(tmp_path, video=w, ffmpeg=ffmpeg, work=tmp_path / "w3"), runner=_HeadRunner())
    bare = EP.fit(_fit_args(tmp_path, video=w, ffmpeg=ffmpeg, work=tmp_path / "w3", outputs="", hfov_deg=50), runner=_HeadRunner())
    assert bare.calibration == {} and bare.presentation["rule"] == "lens-matched"


# ============================================================================ inference: processor and pipeline
def test_processor_and_frame_preprocessor_present_before_the_resize():
    torch = pytest.importorskip("torch")
    from badas3 import BADAS3Config, BADAS3VideoProcessor
    from badas3.pipeline import FramePreprocessor, apply_profile
    prof = SourceProfile.from_camera("g", width=160, height=120)                    # generic: crop 4:3 to 16:9
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (120, 160, 3), dtype=np.uint8) for _ in range(16)]
    proc = BADAS3VideoProcessor()
    a = proc(frames, profile=prof, return_tensors="np")["pixel_values_videos"]
    b = proc([prof.present(f) for f in frames], return_tensors="np")["pixel_values_videos"]
    assert np.array_equal(a, b) and not np.array_equal(a, proc(frames, return_tensors="np")["pixel_values_videos"])
    cfg = BADAS3Config()
    pre, plain = FramePreprocessor(cfg, "cpu", "reference", presentation=prof.presenter()), FramePreprocessor(cfg, "cpu", "reference")
    assert torch.equal(pre(frames[0]), plain(prof.present(frames[0]))) and not torch.equal(pre(frames[0]), plain(frames[0]))
    # the speed factor: set on the model, the run becomes few-shot unless the caller asked for head or sensor
    model = SimpleNamespace(k=None, set_speed_factor=lambda k: setattr(model, "k", k))
    assert apply_profile(model, None, None) is None and apply_profile(model, prof, None) is None and model.k is None
    cal = _calibrated()
    assert apply_profile(model, cal, "head") == "head" and model.k is None
    assert apply_profile(model, cal, None) == "fewshot" and model.k == cal.k("speed")
