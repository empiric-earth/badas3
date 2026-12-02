"""The evaluation framework layer: the adapter contract of the base class, the `video` adapter (single file and batches,
deterministic bytes), the example adapter of docs/EVALUATION.md (run from the docs), the one CLI (`reproduce --dry-run`
for every arm, the risk / score / predict entries) and `results/build.py --check` over every arm. CPU only, synthetic
data, no network."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from badas3.eval import formats
from badas3.eval.datasets import REGISTRY, get_adapter
from badas3.eval.datasets import base, encoder
from badas3.eval.datasets.video import model_frame_indices, place_windows

ROOT = Path(__file__).resolve().parents[1]


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_video(path: Path, fps: float, seconds: float, w: int = 320, h: int = 180) -> Path:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(round(fps * seconds))):
        f = np.full((h, w, 3), (i * 9) % 255, np.uint8)
        cv2.putText(f, str(i), (10, h // 2), 0, 1.0, (255, 255, 255), 2)
        vw.write(f)
    vw.release()
    return path


def write_track(path: Path, seconds: float, v: float = 10.0) -> Path:
    with open(path, "w") as f:
        f.write("t,x,y,yaw\n")
        for t in np.arange(0.0, seconds, 0.05):
            f.write(f"{t:.3f},{v * t:.6f},{0.1 * t * t:.6f},{0.02 * t:.6f}\n")
    return path


@pytest.fixture
def ffmpeg(monkeypatch):
    exe = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    monkeypatch.setitem(encoder.FFMPEG_PIN, "sha256", encoder.sha256_file(exe))     # whatever build is at hand
    return exe


# ---- the base contract ------------------------------------------------------------------------------------------------

class _VerifyOnly(base.Adapter):
    name, sets, kind, source, access, licence = "t_verify", ("s",), base.CLIP, "x", "x", "x"

    def __init__(self, ok=True):
        self.ok = ok

    def verify(self, raw, set_name, poses_only=False):
        if not self.ok:
            raise ValueError("file differs from its pin")
        return 3


class _CheckOnly(base.Adapter):
    name, sets, kind, source, access, licence = "t_check", ("s",), base.CLIP, "x", "x", "x"

    def check(self, raw, set_name, poses_only=False):
        return {"ok": False, "problems": ["missing a.mp4"], "touched": [{"path": "b.mp4"}], "wall_s": 0.0}

    def prepare(self, raw, out, set_name, poses_only=False, limit=None):
        rep = base.PrepareReport(self.name, set_name, expected=1, built=1, notes={"limit": limit})
        (Path(out) / set_name).mkdir(parents=True, exist_ok=True)
        (Path(out) / set_name / "clips.parquet").write_bytes(b"index")
        rep.write(Path(out) / set_name)
        return rep


def test_check_and_verify_derive_from_each_other():
    v = _VerifyOnly().check("raw", "s")
    assert v["ok"] and base.n_checked(v) == 3
    bad = _VerifyOnly(ok=False).check("raw", "s")
    assert not bad["ok"] and "differs" in bad["problems"][0]
    with pytest.raises(ValueError, match="1 upstream files"):
        _CheckOnly().verify("raw", "s")
    with pytest.raises(NotImplementedError):
        base.Adapter().check("raw", "s")


def test_prepare_set_passes_only_known_options_and_completes_the_report(tmp_path):
    rep = _CheckOnly().prepare_set(tmp_path, tmp_path / "o", "s", limit=5, ffmpeg="/x", overwrite=False, work=None)
    assert rep.notes["limit"] == 5 and rep.notes["options_ignored"] == ["ffmpeg"]
    disk = json.loads((tmp_path / "o" / "s" / "prepare_report.json").read_text())
    assert disk["index"] == {"path": "clips.parquet", "sha256": hashlib.sha256(b"index").hexdigest()}
    assert disk["notes"]["adapter"]["name"] == "t_check" and disk["exact"]
    with pytest.raises(KeyError, match="unknown set"):
        _CheckOnly().prepare_set(tmp_path, tmp_path / "o", "nope")


def test_every_registered_adapter_has_a_check():
    for name in sorted(REGISTRY):
        a = get_adapter(name)
        assert type(a).check is not base.Adapter.check or type(a).verify is not base.Adapter.verify, name
        assert a.describe()["sets"] == list(a.sets)


def test_cli_verify_works_for_a_clip_adapter(tmp_path, capsys):
    """`verify` reads `check`, which the clip adapters inherit from their `verify`."""
    from badas3.eval import __main__ as cli
    with pytest.raises(SystemExit):
        cli.main(["verify", "dad", "--raw", str(tmp_path), "--set", "dad_test"])
    assert "problems" in capsys.readouterr().out


# ---- the video adapter ----------------------------------------------------------------------------------------------------

def test_placement_rule():
    assert model_frame_indices(90, 30.0)[:4] == [0, 4, 8, 11] and len(model_frame_indices(90, 30.0)) == 24
    assert len(model_frame_indices(41, 12.5)) == 26
    assert place_windows(24, 1.0) == [15, 23]
    assert place_windows(24, 0.125) == list(range(15, 24))        # stride one model frame: every window
    assert place_windows(15, 1.0) == []


def test_video_single_file_deterministic(tmp_path, ffmpeg):
    v = write_video(tmp_path / "in" / "drive.mp4", 12.5, 4.0)
    a = get_adapter("video")
    r1 = a.prepare_set(v, tmp_path / "o1", "video", ffmpeg=ffmpeg)
    r2 = a.prepare_set(v, tmp_path / "o2", "video", ffmpeg=ffmpeg)
    n_model = len(model_frame_indices(50, 12.5))
    assert r1.exact and r1.built == len(place_windows(n_model, 1.0)) == 3
    assert r1.index["sha256"] == r2.index["sha256"]
    m = formats.V3Manifest(tmp_path / "o1" / "video")
    rows = m.rows()
    assert [r["window_idx"] for r in rows] == [0, 1, 2] and not any(r["has_gt"] for r in rows)
    assert rows[-1]["clip_frames"][-1] == model_frame_indices(50, 12.5)[-1]
    assert rows[-1]["t0_s"] == pytest.approx(n_model / 8)
    for r in rows:
        p = Path("clips") / f"drive_w{r['window_idx']:02d}.mp4"
        assert sha(tmp_path / "o1" / "video" / p) == sha(tmp_path / "o2" / "video" / p)
    fr = m[0].frames(check=True)
    assert len(fr) == 16 and fr[0].shape == (256, 256, 3)


def test_video_batch_folder_with_poses_and_labels(tmp_path, ffmpeg):
    d = tmp_path / "in"
    write_video(d / "a.mp4", 30.0, 10.0, 640, 360)
    write_track(d / "a.poses.csv", 10.0)
    write_video(d / "sub" / "b.mp4", 10.0, 10.0)
    write_track(d / "sub" / "b.poses.csv", 10.0, v=5.0)
    labels = tmp_path / "labels.csv"
    labels.write_text("clip_id,target,time_of_event\na,1,9.5\nsub/b,0,\n")
    rep = get_adapter("video").prepare_set(d, tmp_path / "o", "video", ffmpeg=ffmpeg, stride=0.5, labels=labels)
    # a window needs [t0 - 1.9, t0 + 6.4] s of track: t0 <= 10 - 0.05 - 6.4, so t0 in [2.0, 3.55]
    assert rep.exact and rep.built > 0 and rep.tier_a["no_gt"]
    m = formats.V3Manifest(tmp_path / "o" / "video")
    rows = m.rows()
    assert all(r["has_gt"] for r in rows) and {r["clip_id"] for r in rows} == {"a", "sub/b"}
    v0 = {r["clip_id"]: m[i].v0_sensor for i, r in enumerate(rows)}
    assert v0["a"] == pytest.approx(10.0 + 0.2 * rows[0]["t0_s"], rel=0.05) and v0["sub/b"] == pytest.approx(5.0, rel=0.1)
    w = m[0]
    assert np.allclose(w.present[0], [0, 0, 0, 0, 0, 0, 1]) and w.future.shape == (64, 7)
    from badas3.eval.datasets.risk_clips import read_clip_set
    clips = read_clip_set(tmp_path / "o" / "video")
    assert [(c["clip_id"], c["target"], c["time_of_event"]) for c in clips] == [("a", 1, 9.5), ("sub/b", 0, None)]
    assert all((tmp_path / "o" / "video" / c["video"]).resolve().is_file() for c in clips)


def test_video_list_file_and_cli(tmp_path, ffmpeg):
    from badas3.eval import __main__ as cli
    write_video(tmp_path / "v" / "x.mp4", 24.0, 3.0)
    write_video(tmp_path / "v" / "y.avi", 15.0, 2.5)
    lst = tmp_path / "list.csv"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "clip_id", "target", "time_of_event"])
        w.writerow(["v/x.mp4", "x", 1, 2.5])
        w.writerow(["v/y.avi", "y", 0, ""])
    cli.main(["prepare", "video", "--raw", str(lst), "--out", str(tmp_path / "o"), "--set", "video", "--ffmpeg", ffmpeg])
    rep = json.loads((tmp_path / "o" / "video" / "prepare_report.json").read_text())
    assert rep["exact"] and rep["ids"]["path"] == "list.csv" and rep["notes"]["labels"] == 2
    assert rep["notes"]["profile"]["presentation"] == {"rule": "squash"}     # recorded when no profile was given, too
    assert [t["clip_id"] for t in rep["sources_touched"]] == ["x", "y"]
    txt = tmp_path / "list.txt"
    txt.write_text("v/x.mp4\n")
    cli.main(["prepare", "video", "--raw", str(txt), "--out", str(tmp_path / "o2"), "--set", "video", "--poses-only"])
    assert json.loads((tmp_path / "o2" / "video" / "prepare_report.json").read_text())["built"] == 2


def test_video_refuses_a_clip_shorter_than_a_window(tmp_path):
    v = write_video(tmp_path / "short.mp4", 30.0, 1.5)
    chk = get_adapter("video").check(v, "video")
    assert not chk["ok"] and "a window needs 16" in chk["problems"][0]


def test_predict_on_a_prepared_video_set(tmp_path, ffmpeg):
    """`predict` with a stand-in runner: one line per window, modes ranked by logit."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from badas3.eval.tasks.predict import run_predict
    v = write_video(tmp_path / "drive.mp4", 10.0, 3.0)
    get_adapter("video").prepare_set(v, tmp_path / "o", "video", ffmpeg=ffmpeg)

    class Runner:
        def pixels(self, wins):
            return torch.zeros(len(wins))

        def forward(self, x, speed_source, speed=None, past_pose=None, speed_factor=1.0):
            b = len(x)
            logits = torch.arange(8, dtype=torch.float32).repeat(b, 1)
            xy = torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1).expand(b, 8, 64, 2)
            v = 3.0 * (speed_factor if speed_source == "fewshot" else 1.0)
            return SimpleNamespace(trajectory_logits=logits, trajectory_xy=xy, risk_prob=torch.full((b,), 0.25),
                                   speed_mps=torch.full((b,), v), speed_head_mps=torch.full((b,), 3.0))

    out = run_predict(tmp_path / "o", "video", tmp_path / "p.jsonl", runner=Runner())
    lines = [json.loads(x) for x in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert out["n_windows"] == len(lines) == 2
    assert lines[0]["clip_id"] == "drive" and lines[0]["risk_prob"] == 0.25
    assert [m[0][0] for m in lines[0]["modes_xy"]] == [7, 6, 5, 4, 3, 2]
    risk = [json.loads(x) for x in (tmp_path / "p.risk.jsonl").read_text().splitlines()]
    assert out["risk_out"].endswith("p.risk.jsonl") and len(risk) == 2
    # the risk task's window: first model frame index, timestamp of the last frame (t0 - 1/8)
    assert risk[-1] == {"clip_id": "drive", "window_index": int(lines[-1]["t0_s"] * 8) - 16,
                        "timestamp": lines[-1]["t0_s"] - 0.125, "probability": 0.25}
    # the speed factor: a number, or a saved profile's (the set was prepared without a presentation: a squash profile fits)
    from badas3 import SourceProfile
    speeds = lambda **kw: [json.loads(x)["speed_mps"] for x in open(run_predict(tmp_path / "o", "video", tmp_path / "q.jsonl", runner=Runner(), **kw)["out"])]
    prof = SourceProfile.fixed(1.5).save(tmp_path / "p.profile.json")
    assert speeds() == [3.0, 3.0] and speeds(speed_factor=1.5) == speeds(profile=str(prof)) == [4.5, 4.5]
    assert speeds(profile=str(prof), speed_source="head") == [3.0, 3.0]
    with pytest.raises(ValueError, match="needs a speed factor"):
        speeds(speed_source="fewshot")
    lensed = SourceProfile.from_camera("c", fx=1920, width=1920, height=1080).save(tmp_path / "lens.profile.json")
    get_adapter("video").prepare_set(v, tmp_path / "o2", "video", ffmpeg=ffmpeg, profile=SourceProfile.load(lensed))
    with pytest.raises(ValueError, match="prepared with presentation"):     # the set's presentation is not the profile's
        run_predict(tmp_path / "o2", "video", tmp_path / "q.jsonl", runner=Runner(), profile=str(prof))


def test_predict_risk_windows_equal_the_risk_protocol_at_stride_one_frame():
    from badas3.eval.datasets.video import model_frame_indices, place_windows
    from badas3.eval.tasks.risk import sliding_windows
    n, fps = 131, 30.0
    idx, ts = sliding_windows(n, fps)
    ends = place_windows(len(model_frame_indices(n, fps)), 0.125)
    assert [e - 15 for e in ends] == list(range(len(idx)))
    assert [round(e / 8, 3) for e in ends] == [round(float(t), 3) for t in ts]


# ---- the example adapter of docs/EVALUATION.md ---------------------------------------------------------------------------

def docs_example() -> str:
    text = (ROOT / "docs" / "EVALUATION.md").read_text()
    m = re.search(r"<!-- example: custom-adapter[^>]*-->\s*```python\n(.*?)```", text, re.S)
    assert m, "the custom-adapter example block is missing from docs/EVALUATION.md"
    return m.group(1)


def test_docs_example_adapter_runs(tmp_path):
    ns: dict = {"__file__": str(tmp_path / "my_clips.py")}                # the example lives in a file of its own
    exec(compile(docs_example(), "docs/EVALUATION.md#custom-adapter", "exec"), ns)
    MyClips = ns["MyClips"]
    raw = tmp_path / "raw"
    v1 = write_video(raw / "videos" / "c1.mp4", 10.0, 2.5)
    v2 = write_video(raw / "videos" / "c2.mp4", 10.0, 2.5)
    pins = tmp_path / "my_test.sources.tsv"
    with open(pins, "w") as f:
        f.write("path\tbytes\tsha256\ttarget\ttime_of_event\n")
        f.write(f"videos/c1.mp4\t{v1.stat().st_size}\t{sha(v1)}\t1\t2.0\n")
        f.write(f"videos/c2.mp4\t{v2.stat().st_size}\t{sha(v2)}\t0\t\n")
    MyClips.pins = pins
    a = MyClips()
    assert a.verify(raw, "my_test") == 2
    rep = a.prepare_set(raw, tmp_path / "o", "my_test")
    assert rep.exact and rep.ids["sha256"] == sha(pins) and rep.index["path"] == "clips.parquet"
    rep2 = a.prepare_set(raw, tmp_path / "o2", "my_test")
    assert rep2.index["sha256"] == rep.index["sha256"]                   # deterministic
    with pytest.raises(NotImplementedError, match="download from"):
        a.fetch(raw, "my_test")
    v1.write_bytes(b"changed")
    with pytest.raises(ValueError, match="not as pinned"):
        a.prepare_set(raw, tmp_path / "o3", "my_test")
    assert not (tmp_path / "o3" / "my_test" / "clips.parquet").exists()   # nothing written


def test_docs_example_adapter_from_the_cli_and_the_risk_task(tmp_path):
    """The example as a file of its own: `module:Class` on the CLI, and its set read by the risk task by name."""
    (tmp_path / "my_clips.py").write_text(docs_example())
    raw = tmp_path / "raw"
    v1 = write_video(raw / "videos" / "c1.mp4", 10.0, 2.5)
    with open(tmp_path / "my_test.sources.tsv", "w") as f:
        f.write(f"path\tbytes\tsha256\ttarget\ttime_of_event\nvideos/c1.mp4\t{v1.stat().st_size}\t{sha(v1)}\t1\t2.0\n")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-m", "badas3.eval", "prepare", "my_clips:MyClips", "--raw", str(raw),
                        "--set", "my_test", "--out", str(tmp_path / "data")], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    from badas3.eval.tasks import risk
    rows = risk.load_rows("my_test", tmp_path / "data")
    assert [(x["clip_id"], x["target"], x["time_of_event"]) for x in rows] == [("c1", 1, 2.0)]
    assert risk.risk_set("my_test").protocol == "sliding"
    with pytest.raises(SystemExit, match="not a published risk set"):
        risk.load_rows("my_tset", tmp_path / "data")
    with pytest.raises(KeyError, match="module:Class"):
        get_adapter("my_clipz")


# ---- the one CLI ---------------------------------------------------------------------------------------------------------

def run_cli(*args):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "badas3.eval", *args], capture_output=True, text=True, env=env, cwd=ROOT)


def test_reproduce_dry_run_prints_the_plan_of_every_arm_offline(tmp_path):
    from badas3.eval.reproduce import ARMS, LEVELS, reproduce
    for name, arm in ARMS.items():
        for level in LEVELS:
            assert reproduce(name, tmp_path / "raw", tmp_path / "work", level, dry_run=True, ffmpeg="/ffmpeg") == 0
            assert not (tmp_path / "work").exists()                       # a dry run writes nothing
    r = run_cli("reproduce", "trajectory", "--dry-run", "--set", "av2-sensor", "--level", "rerun", "--raw", "/R",
                "--work", "/W", "--ffmpeg", "/f")
    assert r.returncode == 0, r.stderr
    assert "prepare av2 --raw /R/av2 --set av2-sensor --out /W/prepared --ffmpeg /f --lens-match 0.60" in r.stdout   # the published cut
    assert r.stdout.count("[GPU]") == 4 and "--revision 3.10.0" in r.stdout
    assert "recut_check.py" in r.stdout and "--tiers AD --golden-means" in r.stdout
    assert "results/kway_history_av2-sensor.json" in r.stdout and "provenance: golden.json recut" in r.stdout
    r = run_cli("reproduce", "trajectory", "--dry-run", "--set", "gold-eval-644", "--raw", "/R", "--work", "/W")
    assert "--set gold-eval-644.4cam" in r.stdout and "rescore_check.py" in r.stdout and "[GPU]" not in r.stdout
    assert "--lens-match" not in r.stdout                                  # poses only, and not a narrow-lens set
    from badas3.eval import reproduce as R
    ctx = R.Ctx(raw=Path("/R"), work=Path("/W"), level="rerun")
    for arm_sets in (R.TRAJ_SETS, R.EGO_2S_SETS, R.EGO_LONG_SETS):         # every arm that prepares clips of the four sets
        for s, (ad, aset) in arm_sets.items():
            prep = R.data_steps(ctx, ad, aset)[-1].argv
            assert ("--lens-match" in prep) == (aset in ("nuscenes", "av2-sensor", "av2-tbv", "waymo")), s
            assert "--lens-match" not in R.data_steps(ctx, ad, aset, poses_only=True)[-1].argv, s
    r = run_cli("reproduce", "risk", "--dry-run", "--raw", "/R", "--work", "/W", "--level", "rerun")
    assert r.stdout.count("prepare nexar_collision") == 1 and r.stdout.count("risk run") == 5
    r = run_cli("reproduce", "--list")
    assert r.returncode == 0 and all(a in r.stdout for a in ARMS)


def test_reproduce_sets_take_commas_and_dca_rerun_is_the_public_path(tmp_path, capsys):
    from badas3.eval import reproduce as R
    assert R.reproduce("trajectory", tmp_path, tmp_path, "rerun", sets=["av2-sensor,av2-tbv"], dry_run=True) == 0
    out = capsys.readouterr().out
    assert "sets av2-sensor, av2-tbv" in out and out.count("[GPU]") == 8
    R.reproduce("dca", tmp_path, tmp_path, "rerun", dry_run=True, bench_python="/cb")
    out = capsys.readouterr().out
    assert "prepare dca" in out and "run --task dca" in out and "redump/run.sh" not in out
    run = tmp_path / "reproduce" / "dca" / "run"
    run.mkdir(parents=True)
    (run / "row.json").write_text(json.dumps({"rows": {"badas3 3.2.0": {"passes": 56}, "exp002": {"passes": 31}}}))
    rows = R.dca_compare(R.Ctx(raw=tmp_path, work=tmp_path, level="rerun"), ["dca"], [])
    assert [(r.published, r.reproduced, r.ok) for r in rows[:2]] == [(56.0, 56, True), (32.0, 31, False)]
    assert len(rows) == 8 and not any(r.ok for r in rows[2:])          # the twins: no pairs/summary.json yet
    # the twins: prepare dca_twins, a dump-only run, and score_pairs.py on both dumps
    assert "--set dca_twins" in out and "--stages dump" in out and "twins/score_pairs.py" in out
    pairs = tmp_path / "reproduce" / "dca" / "pairs"
    pairs.mkdir(parents=True)
    pub = json.load(open(os.path.join(ROOT, "results", "dca.json")))["models"]
    got = {"badas3_320": {k: pub["BADAS-3.0 + K-way video, camera v0"][k] for k in ("incident_pass_drivable", "twin_fp_rate", "pair_pass")},
           "exp002": {k: pub["BADAS-3.0 video, camera v0"][k] for k in ("incident_pass_drivable", "twin_fp_rate", "pair_pass")}}
    got["exp002"]["pair_pass"] += 1.1
    (pairs / "summary.json").write_text(json.dumps({"rows": got}))
    rows = R.dca_compare(R.Ctx(raw=tmp_path, work=tmp_path, level="rerun"), ["dca"], [])
    assert [r.ok for r in rows[2:]] == [True, True, True, True, True, False]


def test_reproduce_refuses_a_clip_prepare_without_an_encoder(tmp_path, monkeypatch):
    """KITTI writes its drives even at rescore: no --ffmpeg / IMAGEIO_FFMPEG_EXE stops before any download."""
    from badas3.eval import reproduce as R
    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
    with pytest.raises(SystemExit, match="kitti write clips or drives"):
        R.reproduce("ego_speed_v0", tmp_path, tmp_path, "rescore", sets=["kitti"])
    with pytest.raises(SystemExit, match="av2-sensor"):
        R.reproduce("trajectory", tmp_path, tmp_path, "rerun", sets=["av2-sensor"])


def test_skipped_steps_report_skipped_not_fail(tmp_path, monkeypatch):
    """--skip run: the rows the run would have produced are SKIPPED, never FAIL, and the exit status is 0."""
    from badas3.eval import reproduce as R
    calls = []
    monkeypatch.setattr(R.subprocess, "run", lambda argv, **kw: calls.append(argv) or type("P", (), {"returncode": 0})())
    rc = R.reproduce("risk", tmp_path, tmp_path, "rerun", sets=["dad_sliding"], skip=["run"])
    assert rc == 0 and not any("risk" in a and "run" in a for a in calls)          # fetch, verify, prepare ran
    rep = json.loads((tmp_path / "reproduce" / "risk.rerun.json").read_text())
    assert {r["status"] for r in rep["rows"]} == {"SKIPPED"} and rep["pass"]
    assert [s["skipped"] for s in rep["steps"]] == [False, False, False, True]
    # a row with a value is never hidden by a skip elsewhere
    row = R.Row("dad_sliding", "BADAS-3.0", "ap", 0.9, 0.5, "+-0.001", False)
    R.mark_skipped([row], [R.Step("run", ["x"], "kaggle_sliding", skipped=True)])
    assert R.status(row) == "FAIL"


def test_skip_run_reports_skipped_on_every_arm(tmp_path, monkeypatch):
    """--skip run on any arm's rerun: no row FAILs for want of the run (the KITTI rows were labelled 01-10, not their set)."""
    from badas3.eval import reproduce as R
    monkeypatch.setattr(R.subprocess, "run", lambda argv, **kw: type("P", (), {"returncode": 0, "stdout": ""})())
    monkeypatch.setenv("RECUT_GCLOUD", sys.executable)                    # any executable: nothing is fetched
    for name in R.ARMS:
        R.reproduce(name, tmp_path / name, tmp_path / name, "rerun", skip=["run"], ffmpeg="/f", bench_python="/b")
        rep = json.loads((tmp_path / name / "reproduce" / f"{name}.rerun.json").read_text())
        assert "FAIL" not in {r["status"] for r in rep["rows"] if r["metric"] != "sha256"}, name


def test_a_previous_runs_output_is_never_credited(tmp_path, monkeypatch):
    """A risk cell left on disk by an earlier run: with --skip run it is SKIPPED, never PASS; when the run fails before
    reaching it, it is not credited either."""
    from badas3.eval import reproduce as R
    cell = R.ARMS["risk"].published()["models"][R.RISK_ROW]["dada2000_sliding"]
    out = tmp_path / "reproduce" / "risk" / "dada2000_sliding"
    out.mkdir(parents=True)
    (out / "cell.json").write_text(json.dumps(cell))                     # exactly the published cell: would PASS
    monkeypatch.setattr(R.subprocess, "run", lambda argv, **kw: type("P", (), {"returncode": 0})())
    R.reproduce("risk", tmp_path, tmp_path, "rerun", sets=["dada2000_sliding"], skip=["run"])
    rep = json.loads((tmp_path / "reproduce" / "risk.rerun.json").read_text())
    assert {r["status"] for r in rep["rows"]} == {"SKIPPED"}
    monkeypatch.setattr(R.subprocess, "run", lambda argv, **kw: type("P", (), {"returncode": 1 if "prepare" in argv else 0})())
    assert R.reproduce("risk", tmp_path, tmp_path, "rerun", sets=["dada2000_sliding"]) == 1
    rep = json.loads((tmp_path / "reproduce" / "risk.rerun.json").read_text())
    assert "PASS" not in {r["status"] for r in rep["rows"]}


def test_skip_fetch_keeps_the_snapshot_fetch(tmp_path, monkeypatch):
    """--skip fetch reuses RAW; golden.json and our predictions (WORK/hf) are still fetched, so the score can run."""
    from badas3.eval import reproduce as R
    calls = []
    monkeypatch.setattr(R.subprocess, "run", lambda argv, **kw: calls.append(argv) or type("P", (), {"returncode": 0})())
    R.reproduce("trajectory", tmp_path, tmp_path, "rescore", sets=["av2-sensor"], skip=["fetch"])
    assert [a[2] for a in calls if a[2] == "badas3.bench.fetch" or a[3:4] == ["fetch"]] == ["badas3.bench.fetch"]


def test_reproduce_refuses_what_it_cannot_run(tmp_path):
    from badas3.eval.reproduce import reproduce
    with pytest.raises(SystemExit, match="unknown set"):
        reproduce("risk", tmp_path, tmp_path, "rescore", sets=["nope"], dry_run=True)
    with pytest.raises(SystemExit, match="--bench-python"):
        reproduce("ncap", tmp_path, tmp_path, "rescore")


def test_reproduce_compares_with_results(tmp_path, monkeypatch):
    """The compare step on a fabricated run output: within tolerance passes, outside fails, missing fails."""
    from badas3.eval import reproduce as R
    pub = json.loads((ROOT / "results" / "risk.json").read_text())["models"]["BADAS-3.0"]["dad_sliding"]["metrics"]
    out = tmp_path / "reproduce" / "risk" / "dad_sliding"
    out.mkdir(parents=True)
    (out / "cell.json").write_text(json.dumps({"metrics": {"auc_roc": pub["auc_roc"] + 0.0005, "ap": pub["ap"] + 0.0015}}))
    ctx = R.Ctx(raw=tmp_path, work=tmp_path, level="rerun")
    rows = {r.metric: r.ok for r in R.risk_compare(ctx, ["dad_sliding"], [])}
    assert rows == {"auc_roc": True, "ap": False, "mtta": False}
    assert R.RISK_TOL["rerun"] == {"auc_roc": 0.0006, "ap": 0.001, "mean_ap": 0.0008, "mtta": 0.04}   # 2 x gate B


def test_trajectory_rerun_reads_the_official_recut_gate(tmp_path):
    """The rerun rows come from recut_check.py's report (tier A, tier-D deltas), not from a tolerance of our own."""
    from badas3.eval import reproduce as R
    out = tmp_path / "reproduce" / "trajectory"
    out.mkdir(parents=True)
    row = "BADAS-3.0 + K-way video, camera v0"
    (out / "recut_check.json").write_text(json.dumps({"ok": False, "sets": [{"set": "nuscenes", "tiers": {
        "A": {"status": "PASS"},
        "D": {"status": "FAIL", "rows": [
            {"row": row, "status": "PASS", "cell_mean_abs_diff_max_m": 0.002, "metric": "minade6_6.4s", "delta_m": 0.005},
            {"row": row + " [top-1]", "status": "FAIL", "cell_mean_abs_diff_max_m": 0.03, "metric": "ade1_6.4s",
             "delta_m": 0.01}]}}}]}))
    rows = R.traj_compare(R.Ctx(raw=tmp_path, work=tmp_path, level="rerun"), ["nuscenes"], [])
    got = [(r.row, r.ok, r.tolerance) for r in rows[1:]]
    assert got == [("window identity", True, "exact"), (row, True, "<= 0.005 m (recut tier D)"),
                   (row + " [top-1]", False, "<= 0.01 m (recut tier D)")]


def test_known_nondeterministic_and_relative_rows():
    from badas3.eval import reproduce as R
    nd = R.known_nd_row("kitti", "badas:camera", "ate median", 3.034, 3.10, "KNOWN-ND")
    assert nd.ok is None and R.status(nd) == "KNOWN-ND" and "delta +0.0660" in nd.reproduced
    assert R.known_nd_row("kitti", "badas:camera", "ate", 3.0, None, "x").ok is False       # missing still fails
    assert R.rel_row("av2-long", "r", "ate", 4.0, 4.02, R.EGO_REL_TOL).ok                    # 0.5 % <= 0.6 %
    assert not R.rel_row("av2-long", "r", "ate", 4.0, 4.03, R.EGO_REL_TOL).ok
    assert set(R.TOLERANCE_PROVENANCE) == set(R.ARMS)


def test_risk_and_score_and_predict_are_on_the_main_cli():
    r = run_cli("risk", "score", "--help")
    assert r.returncode == 0 and "--predictions" in r.stdout and "video" in r.stdout
    r = run_cli("score", "risk", "--help")
    assert r.returncode == 0 and "--store-key" in r.stdout
    r = run_cli("predict", "--help")
    assert r.returncode == 0 and "--speed-source" in r.stdout
    r = subprocess.run([sys.executable, "-m", "badas3.eval.tasks.risk", "score", "--help"], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=ROOT)
    assert r.returncode == 0                                              # the old entry still works


# ---- results/ ------------------------------------------------------------------------------------------------------------

def test_results_cover_every_public_arm():
    spec = importlib.util.spec_from_file_location("results_build", ROOT / "results" / "build.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    assert b.main(["--check"]) == 0
    from badas3.eval.reproduce import ARMS
    for arm in ARMS.values():
        assert (ROOT / "results" / arm.results).is_file(), arm.results
    risk = json.loads((ROOT / "results" / "risk.json").read_text())
    assert set(risk["sets"]) == set(b.RISK_SETS) and risk["models"]["BADAS-3.0"]["kaggle_sliding"]["metrics"]["auc_roc"] > 0
    for f in ("ego_pose_2s.json", "ego_pose_full_video.json", "ego_speed_v0.json", "risk.json"):
        d = json.loads((ROOT / "results" / f).read_text())
        assert not set(d["sets"]) & set(b.INTERNAL_SETS), f
        assert "hf_repo" not in d["source"] and re.fullmatch(r"[0-9a-f]{64}", d["source"]["golden_sha256"])


def test_num_row_treats_undefined_in_both_as_a_match():
    from badas3.eval.reproduce import num_row
    assert num_row("s", "r", "mtta", None, None, 0.005).ok
    assert not num_row("s", "r", "mtta", 1.42, None, 0.005).ok
    assert not num_row("s", "r", "mtta", None, 1.42, 0.005).ok


def test_risk_rescore_defaults_to_the_published_bundle_and_downloads_no_video(tmp_path):
    from badas3.eval import reproduce as R
    steps = R.ARMS["risk"].steps["rescore"](R.Ctx(raw=tmp_path, work=tmp_path, level="rescore"), ["dad_sliding", "kaggle_sliding"])
    scores = [s for s in steps if s.name == "score"]
    assert scores and all("results/predictions/risk" in " ".join(map(str, s.argv)) for s in scores)
    assert {s.name for s in steps} <= {"fetch", "score"}                    # no verify / prepare: no videos
    fetches = [" ".join(map(str, s.argv)) for s in steps if s.name == "fetch"]
    assert len(fetches) == 1 and "solution.csv" in fetches[0]              # Kaggle's own public labels only


def test_risk_rescore_runs_its_whole_plan_including_the_solution_fetch(tmp_path, monkeypatch):
    """Every set of the risk arm at rescore: the plan runs past the pre-flight checks (the 4-argument solution.csv fetch
    once tripped the waymo check, IndexError) and every step is launched."""
    from badas3.eval import reproduce as R
    calls = []
    monkeypatch.setattr(R.subprocess, "run", lambda argv, **kw: calls.append(argv) or type("P", (), {"returncode": 0})())
    R.reproduce("risk", tmp_path, tmp_path, "rescore")
    planned = R.plan(R.ARMS["risk"], R.Ctx(raw=tmp_path, work=tmp_path, level="rescore"), list(R.ARMS["risk"].sets))
    assert len(calls) == len(planned) and any("solution.csv" in " ".join(map(str, a)) for a in calls)
    assert all(not s.adapter for s in planned if s.name == "fetch")      # no adapter fetch, so no waymo pre-flight


def test_known_nd_ego_rows_fail_beyond_the_sanity_bound():
    from badas3.eval.reproduce import EGO_ND_SANITY, known_nd_row, status
    assert status(known_nd_row("av2-long", "r", "ate", 3.454, 3.56, "drift", sanity=EGO_ND_SANITY)) == "KNOWN-ND"   # +3 %
    assert known_nd_row("waymo-long", "r", "ate", 16.53, 28.69, "drift", sanity=EGO_ND_SANITY).ok is False     # npz bug
    assert known_nd_row("x", "r", "ate", 1.0, 1.5, "drift").ok is None                                         # no bound


def test_reproduce_picks_the_managed_environments(tmp_path, monkeypatch):
    """`env build` leaves a marker per environment; reproduce then defaults --python per arm and level (kway for the
    K-way reruns, gpu for ncap and dca reruns) and --bench-python to scorer; an explicit option wins; a stale marker
    (built from other locks) is not used."""
    from badas3.eval import envs
    from badas3.eval import reproduce as R
    monkeypatch.setenv("BADAS3_ENVS", str(tmp_path))
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", "/f")
    for n in ("kway", "gpu", "scorer"):
        (tmp_path / n / "bin").mkdir(parents=True)
        (tmp_path / n / "bin" / "python").write_text("")
        (tmp_path / n / envs.MARKER).write_text(json.dumps({"key": envs._key(n)}))
    assert R.managed_envs("trajectory", "rerun") == {"python": str(tmp_path / "kway/bin/python"),
                                                      "bench_python": str(tmp_path / "scorer/bin/python")}
    assert R.managed_envs("dca", "rerun")["python"] == str(tmp_path / "gpu/bin/python")
    assert "python" not in R.managed_envs("risk", "rerun") and "python" not in R.managed_envs("trajectory", "rescore")
    (tmp_path / "kway" / envs.MARKER).write_text(json.dumps({"key": "built from another lock"}))
    assert "python" not in R.managed_envs("trajectory", "rerun")
    calls = []
    monkeypatch.setattr(R.subprocess, "run", lambda argv, **kw: calls.append(argv) or type("P", (), {"returncode": 0, "stdout": ""})())
    R.reproduce("dca", tmp_path / "r", tmp_path / "w", "rerun", python="/mine")
    assert all(a[0] == "/mine" for a in calls if "badas3.eval" in a)
    with pytest.raises(SystemExit, match="unknown"):
        envs.cmd_env(type("A", (), {"dir": tmp_path, "action": "build", "names": ["kwy"]})())


def test_reproduce_all_runs_every_arm_and_one_failure_does_not_stop_the_rest(tmp_path, monkeypatch):
    import json as _json
    from badas3.eval import reproduce as R
    seen = []

    def fake(name, raw, work, level, sets, dry_run, skip, **kw):
        seen.append(name)
        if name == "ncap":
            raise SystemExit("ncap: pass --bench-python")
        rep = tmp_path / "reproduce" / f"{name}.{level}.json"
        rep.parent.mkdir(parents=True, exist_ok=True)
        ok = name != "risk"
        rows = [{"status": "N/A"}] if name == "kitti_full" else [{"status": "PASS"}, {"status": "PASS" if ok else "FAIL"}]
        rep.write_text(_json.dumps({"rows": rows}))
        return 0 if ok else 1

    monkeypatch.setattr(R, "reproduce", fake)
    assert R.reproduce_all(tmp_path, tmp_path, "rescore") == 1
    assert seen == list(R.ARMS)
    out = _json.loads((tmp_path / "reproduce" / "all.rescore.json").read_text())
    by = {a["arm"]: a for a in out["arms"]}
    assert out["pass"] is False and by["trajectory"]["result"] == "PASS" and by["trajectory"]["status_counts"] == {"PASS": 2}
    assert by["risk"]["result"] == "FAIL" and by["ncap"]["result"] == "FAIL" and "bench-python" in by["ncap"]["reason"]
    assert by["kitti_full"]["result"] == "N/A"                    # no PASS row: the arm's own status, not PASS
    monkeypatch.setattr(R, "reproduce", lambda *a, **k: 0)
    assert R.reproduce_all(tmp_path, tmp_path, "rescore", dry_run=True) == 0
