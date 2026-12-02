"""The dca task, CPU only: the frame selection against shipped plan_info.json files, the plan stage on
a stand-in model, the run.py wiring, compare.py and run.sh's pins."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REDUMP = os.path.join(ROOT, "benchmarks", "dca", "redump")
FIX = os.path.join(HERE, "data", "dca", "frames.json")


def _clips():
    with open(FIX) as fh:
        return json.load(fh)["clips"]


# ============================================================================ frame selection
@pytest.mark.parametrize("clip", _clips(), ids=lambda c: c["uuid"][:8])
def test_input_frames_match_the_shipped_plan_info(clip):
    """16 frames at 8 fps ending at the cut, by time through the reconstruction: the window the pinned
    dca_bench_plans.py recorded in the shipped plan_info.json of nexar-ai/badas3-bench-dca@v1.0-cvpr."""
    from badas3.eval.tasks import dca
    idxs = dca.input_frames(clip["payload"], clip["anchor_t"], 16, 8.0)
    assert idxs == clip["window_frames"]
    assert idxs[-1] == clip["anchor_frame"]


def test_input_frames_follow_the_samples_not_a_clip_wide_fit():
    from badas3.eval.tasks import dca
    # frame 0..9 at 0.1 s, then a 1 s gap: frame 10 is at t = 2.0, not 1.0
    ts = [i * 0.1 for i in range(10)] + [2.0 + i * 0.1 for i in range(10)]
    payload = {"ego_vehicle": {"trajectory": [{"image_ref": f"frame_{i:04d}_0.jpg", "timestamp_sec": t} for i, t in enumerate(ts)]}}
    assert dca.input_frames(payload, 1.4, 1, 10.0) == [9]               # mid-gap: 9.45 between the samples, not a straight-line ~15


def test_video_frame_at_needs_two_indexed_samples():
    from badas3.eval.tasks import dca
    with pytest.raises(ValueError):
        dca.video_frame_at({"ego_vehicle": {"trajectory": [{"image_ref": "frame_0001_0.jpg", "timestamp_sec": 0.0}]}}, 0.0)


# ============================================================================ the plan stage
def _video(path, n=40, w=64, h=48):
    cv2 = pytest.importorskip("cv2")
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), i * 5 % 255, np.uint8))
    vw.release()


class _StubModel:
    """Stands in for BADAS3Model: one fp16 forward on a (1, 3, 16, S, S) clip, with the output fields the task reads."""
    def __init__(self):
        import torch
        self._p = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(image_size=32, image_mean=[0.5] * 3, image_std=[0.5] * 3, dt=0.1,
                                      backbone={"frames_per_clip": 16}, fps=8.0)
        self.seen = None

    def parameters(self):
        return iter([self._p])

    def __call__(self, x):
        import torch
        self.seen = x
        xy = torch.arange(6 * 64 * 2, dtype=torch.float32).reshape(1, 6, 64, 2)
        logits = torch.tensor([[0.0, 0.1, 0.9, 0.2, 0.3, 0.4]])
        base = torch.tensor([[0.5, 0.1, 0.0, 0.2, 0.0, 0.0]])
        return SimpleNamespace(trajectory_xy=xy, trajectory_logits=logits, trajectory_base_logits=base,
                               trajectory_best=xy[:, 2], trajectory_base_best=xy[:, 0],
                               risk_prob=torch.tensor([0.75]), speed_mps=torch.tensor([9.0]))


def test_plan_clip_writes_the_shipped_layout(tmp_path):
    from badas3.eval.tasks import dca
    _video(tmp_path / "v.mp4")
    m = _StubModel()
    out = tmp_path / "plans" / "u"
    info = dca.plan_clip(m, tmp_path / "v.mp4", list(range(10, 26)), out)
    assert sorted(p.name for p in out.iterdir()) == sorted(["badas3_all6.npy", "exp002.npy", "badas3_320.npy", "plan_info.json"])
    assert tuple(m.seen.shape) == (1, 3, 16, 32, 32) and str(m.seen.dtype) == "torch.float16"
    k, b = np.load(out / "badas3_320.npy"), np.load(out / "exp002.npy")
    assert k.shape == b.shape == (40, 2)                                      # 4 s at dt 0.1
    assert k[0, 0] == 2 * 128 and b[0, 0] == 0                                # K-way pick is candidate 2, the head's own is 0
    assert np.load(out / "badas3_all6.npy").shape == (6, 40, 2)
    assert (info["pick"], info["base_pick"], info["anchor_frame"]) == (2, 0, 25)
    assert set(json.load(open(out / "plan_info.json"))) == {
        "video", "anchor_frame", "fps_video", "window_frames", "risk_prob", "speed_mps", "logits",
        "base_logits", "pick", "base_pick", "seconds"}                        # the keys of the shipped plan_info.json


def test_read_frames_refuses_frames_past_the_end(tmp_path):
    from badas3.eval.tasks import dca
    _video(tmp_path / "v.mp4", n=10)
    with pytest.raises(ValueError, match="not in video"):
        dca.read_frames(tmp_path / "v.mp4", [3, 40])


# ============================================================================ the row
def test_make_row_counts_passes(tmp_path):
    import pandas as pd
    from badas3.eval.tasks import dca
    pd.DataFrame({"badas3_320_verdict": ["pass", "pass", "crash", "flag"],
                  "exp002_verdict": ["pass", "crash", "crash", "crash"]}).to_csv(tmp_path / "scores.csv", index=False)
    row = dca.make_row(tmp_path, "nexar-ai/badas-3.0", "abc")
    assert row["rows"]["badas3 3.2.0"]["passes"] == 2 and row["rows"]["exp002"]["passes"] == 1
    assert row["rows"]["exp002"]["clips"] == 4 and row["revision"] == "abc"


# ============================================================================ the scorer
def test_the_default_scorer_is_the_vendored_one_and_matches_its_manifest():
    from badas3.eval.tasks import dca
    up = dca.resolve_scorer(None)
    assert up == (__import__("pathlib").Path(ROOT) / "benchmarks" / "dca" / "harness" / "upstream").resolve()
    assert __import__("badas3.eval.scorers", fromlist=["x"]).load_check_upstream("dca", up).verify(up) == []


def test_scorer_refuses_when_absent(tmp_path):
    from badas3.eval.tasks import dca
    with pytest.raises(SystemExit) as e:
        dca.resolve_scorer(str(tmp_path / "nope"))
    assert "benchmarks/dca/harness/upstream" in str(e.value)


# ============================================================================ the run.py wiring
def test_dca_is_a_task_and_defaults_the_packaged_model():
    from badas3.eval import run
    assert "dca" in run.TASKS
    ap = __import__("argparse").ArgumentParser()
    run.add_run_args(ap)
    cfg = run.config_from_args(ap.parse_args(["--task", "dca", "--root", "r", "--out", "o", "--roster", "x.csv",
                                              "--revision", "abc", "--hf-revision", "v1.0-cvpr"]))
    assert cfg.model == "nexar-ai/badas-3.0" and cfg.task == "dca" and cfg.roster == "x.csv"
    assert (cfg.revision, cfg.hf_revision, cfg.hf_repo) == ("abc", "v1.0-cvpr", None)


def test_dca_needs_no_row_and_ncap_still_does():
    from badas3.eval import run
    ap = __import__("argparse").ArgumentParser()
    run.add_run_args(ap)
    with pytest.raises(SystemExit):
        run.config_from_args(ap.parse_args(["--task", "ncap", "--root", "r", "--out", "o"]))
    run.config_from_args(ap.parse_args(["--task", "dca", "--root", "r", "--out", "o"]))


def _cfg(tmp_path, **kw):
    from badas3.eval import run
    ap = __import__("argparse").ArgumentParser()
    run.add_run_args(ap)
    argv = ["--task", "dca", "--root", str(tmp_path), "--out", str(tmp_path / "out")]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return run.config_from_args(ap.parse_args(argv))


def test_dca_refuses_a_limited_score_and_unknown_stages(tmp_path):
    from badas3.eval.tasks import dca
    with pytest.raises(SystemExit, match="refusing to score a --limit dump"):
        dca.run_dca(_cfg(tmp_path, limit=3))
    with pytest.raises(SystemExit, match="--stages"):
        dca.run_dca(_cfg(tmp_path, stages="dump,bogus"))


def test_dca_refuses_before_the_model_loads_without_the_scorer(tmp_path):
    from badas3.eval.tasks import dca
    with pytest.raises(SystemExit, match="vendored scorer"):
        dca.run_dca(_cfg(tmp_path, stages="score", scorer=tmp_path / "nope"))


def test_dca_dump_checks_the_roster(tmp_path):
    from badas3.eval.tasks import dca
    with pytest.raises(SystemExit, match="no roster"):
        dca.run_dca(_cfg(tmp_path, stages="dump"))
    (tmp_path / "roster.csv").write_text("uuid,anchor_t\nu,-1.0\n")
    with pytest.raises(SystemExit, match="no column"):
        dca.run_dca(_cfg(tmp_path, stages="dump"))


def test_dca_dump_runs_on_a_stand_in_model(tmp_path):
    import pandas as pd
    from badas3.eval.tasks import dca
    final = tmp_path / dca.FINAL
    (final / "videos").mkdir(parents=True)
    _video(final / "videos" / "u1.mp4", n=60)
    (final / "T" / "u1").mkdir(parents=True)
    ego = [{"image_ref": f"frame_{i:04d}_0.jpg", "timestamp_sec": i / 30.0} for i in range(60)]
    (final / "T" / "u1" / "tier3_export_smoothed.json").write_text(json.dumps({"ego_vehicle": {"trajectory": ego}}))
    pd.DataFrame({"uuid": ["u1"], "anchor_t": [1.5], "horizon_s": [4.0], "v0_ms": [8.0]}).to_csv(tmp_path / "roster.csv", index=False)
    res = dca.run_dca(_cfg(tmp_path, stages="dump", limit=1), model=_StubModel())
    info = json.load(open(tmp_path / "out" / "plans" / "u1" / "plan_info.json"))
    assert info["anchor_frame"] == 45 and len(info["window_frames"]) == 16 and res["plans"].endswith("plans")


# ============================================================================ compare.py
def test_compare_passes_only_when_counts_verdicts_and_picks_hold(tmp_path):
    import pandas as pd
    sys.path.insert(0, REDUMP)
    try:
        import compare
    finally:
        sys.path.remove(REDUMP)
    for side in ("new", "old"):
        for u in ("a", "b"):
            d = tmp_path / side / u
            d.mkdir(parents=True)
            for key in ("badas3_320", "exp002"):
                np.save(d / f"{key}.npy", np.zeros((40, 2)))
            json.dump({"pick": 1, "base_pick": 2}, open(d / "plan_info.json", "w"))
    sc = pd.DataFrame({"uuid": ["a", "b"], "badas3_320_verdict": ["pass", "crash"], "exp002_verdict": ["crash", "crash"]})
    sc.to_csv(tmp_path / "old.csv", index=False)
    sc.to_csv(tmp_path / "new.csv", index=False)
    rec, ok = compare.compare(tmp_path / "new", tmp_path / "old", str(tmp_path / "new.csv"), str(tmp_path / "old.csv"))
    assert ok and rec["badas3 3.2.0"]["passes_new"] == 1
    # a swapped verdict with the same pass count still fails the run
    sc2 = pd.DataFrame({"uuid": ["a", "b"], "badas3_320_verdict": ["crash", "pass"], "exp002_verdict": ["crash", "crash"]})
    sc2.to_csv(tmp_path / "new.csv", index=False)
    rec, ok = compare.compare(tmp_path / "new", tmp_path / "old", str(tmp_path / "new.csv"), str(tmp_path / "old.csv"))
    assert not ok and rec["badas3 3.2.0"]["verdicts_changed"] == 2 and rec["badas3 3.2.0"]["passes_new"] == 1
    # a changed pick fails it too
    sc.to_csv(tmp_path / "new.csv", index=False)
    json.dump({"pick": 3, "base_pick": 2}, open(tmp_path / "new" / "a" / "plan_info.json", "w"))
    rec, ok = compare.compare(tmp_path / "new", tmp_path / "old", str(tmp_path / "new.csv"), str(tmp_path / "old.csv"))
    assert not ok and rec["badas3 3.2.0"]["picks_changed"] == 1


# ============================================================================ run.sh
def _run_sh():
    with open(os.path.join(REDUMP, "run.sh")) as fh:
        return fh.read()


def test_run_sh_parses_and_pins_the_weights_the_ncap_redump_pins():
    subprocess.run(["bash", "-n", os.path.join(REDUMP, "run.sh")], check=True)
    from badas3.eval.model import TRAJECTORY_WEIGHTS_REVISION as pin
    assert f"PKG_REV={pin}" in _run_sh()
    with open(os.path.join(ROOT, "benchmarks", "dca", "harness", "pins.json")) as fh:
        assert json.load(fh)["inputs"]["weights_revision"] == pin
    with open(os.path.join(ROOT, "benchmarks", "ncap", "redump", "run.sh")) as fh:
        assert f"PKG_REV={pin}" in fh.read()


def test_run_sh_guards_cudnn_before_the_dump_and_pins_the_dataset_commit():
    text = _run_sh()
    assert "check_cudnn.py" in text and "gpu-venv.lock" in text and "LD_LIBRARY_PATH=" in text
    dump = text[text.index("stage_dump() {"):text.index("stage_score() {")]
    assert dump.index("check_cudnn_pin") < dump.index("dca_task dump")          # the guard runs before the dump
    assert "check_hf_commit" in text and "hf_dataset_commit" in text
    assert "--staged" not in text and "TO_BE_FILLED_AT_CUT" not in text and "--roster) ROSTER" not in text
    assert os.path.isfile(os.path.join(ROOT, "benchmarks", "ncap", "redump", "env", "check_cudnn.py"))
    assert os.path.isfile(os.path.join(ROOT, "benchmarks", "ncap", "redump", "env", "gpu-venv.lock"))
