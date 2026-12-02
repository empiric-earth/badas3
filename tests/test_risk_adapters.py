"""The collision-risk adapters and published label files, CPU only, synthetic data (no upstream download).

Run: CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_risk_adapters.py

  a. label files: counts of the published cells, unique ids, synthetic negatives point at positives of the same set,
     event times on positives only, every upstream file pinned.
  b. the CLIP format: verify / link / clips.parquet round trip on a synthetic release, deterministic across runs;
     a changed file is refused.
  c. nexar_collision rows from a solution.csv, DoTA frame-folder verification; the DoTA encoder refuses an OpenCV
     other than the pinned one, and (BADAS3_TEST_DOTA_ENCODER = a Python with opencv-python-headless==4.10.0.84)
     encodes a frame folder deterministically into the recipe's stream (mp4v, GOP 12, 10 fps).
  d. tasks.risk end to end on a synthetic video with a stand-in scorer: windows, JSONL, cell, resume.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from badas3.eval.datasets import REGISTRY, get_adapter
from badas3.eval.datasets import risk_clips as RC
from badas3.eval.datasets.base import CLIP, NotIncluded

CELLS = {"dad_test": (314, 13, 0), "dota_test": (367, 327, 40), "dada_test": (113, 75, 38)}


# ---------------------------------------------------------------- a. published files
def test_registry():
    for name in ("nexar_collision", "dad", "dota", "dada"):
        assert name in REGISTRY
        a = get_adapter(name)
        assert a.kind == CLIP and a.source.startswith("https://") and a.sets


@pytest.mark.parametrize("set_name", list(CELLS))
def test_label_files(set_name):
    n, pos, synth = CELLS[set_name]
    try:
        rows = RC.read_labels(set_name)
    except NotIncluded:
        pytest.skip(f"{set_name}: dataset not included in this release")
    ids = [r["clip_id"] for r in rows]
    assert len(rows) == n and sum(r["target"] for r in rows) == pos and len(set(ids)) == n
    assert sum(1 for r in rows if r["synth_source"]) == synth
    by_id = {r["clip_id"]: r for r in rows}
    for r in rows:
        assert r["group"] == "ego_involved"
        if r["target"]:
            assert r["time_of_event"] is not None and r["time_of_event"] > 0 and not r["synth_source"]
        else:
            assert r["time_of_event"] is None
        if r["synth_source"]:
            src = by_id[r["synth_source"]]
            assert r["clip_id"] == src["clip_id"] + "_synth_neg" and src["target"] == 1 and r["upstream"] == src["upstream"]
    ups = {r["upstream"] for r in rows if not r["synth_source"]}
    if set_name == "dota_test":
        from badas3.eval.datasets.dota import read_frame_pins
        assert set(read_frame_pins(set_name)) == ups
    else:
        assert set(RC.read_sources(set_name)) == ups
    for _, (size, digest) in (RC.read_sources(set_name).items() if set_name != "dota_test" else []):
        assert size > 0 and len(digest) == 64


def test_kaggle_sources():
    src = RC.read_sources("kaggle_test")
    mp4 = [p for p in src if p.endswith(".mp4")]
    assert len(mp4) == 1344 and "solution.csv" in src
    assert len({Path(p).stem for p in mp4}) == 1344
    assert sum(p.startswith("test-public/") for p in mp4) == 667 and sum(p.startswith("test-private/") for p in mp4) == 677


# ---------------------------------------------------------------- b. CLIP format
def _fake_release(tmp_path):
    raw = tmp_path / "raw"
    files = {"videos/testing/positive/a.mp4": b"aaaa", "videos/testing/negative/b.mp4": b"bbbbbb"}
    for p, b in files.items():
        (raw / p).parent.mkdir(parents=True, exist_ok=True)
        (raw / p).write_bytes(b)
    pins = {p: (len(b), RC.sha256_file(raw / p)) for p, b in files.items()}
    rows = [{"clip_id": "positive/a.mp4", "upstream": "videos/testing/positive/a.mp4", "target": 1, "time_of_event": 2.5,
             "group": "ego_involved", "usage": None, "lead_group": None, "synth_source": None},
            {"clip_id": "negative/b.mp4", "upstream": "videos/testing/negative/b.mp4", "target": 0, "time_of_event": None,
             "group": "ego_involved", "usage": None, "lead_group": None, "synth_source": None},
            {"clip_id": "positive/a.mp4_synth_neg", "upstream": "videos/testing/positive/a.mp4", "target": 0,
             "time_of_event": None, "group": "ego_involved", "usage": None, "lead_group": None, "synth_source": "positive/a.mp4"}]
    return raw, pins, rows


def test_clip_set_round_trip_and_determinism(tmp_path):
    raw, pins, rows = _fake_release(tmp_path)
    assert RC.verify_files(raw, pins) == 2
    out = tmp_path / "out" / "s"
    RC.write_clip_set(out, raw, rows)
    first = RC.read_clip_set(out)
    RC.write_clip_set(out, raw, rows)                      # idempotent: same rows, same links
    again = RC.read_clip_set(out)
    assert first == again
    assert [r["clip_id"] for r in first] == [r["clip_id"] for r in rows]
    assert first[0]["video"] == "upstream/videos/testing/positive/a.mp4" and first[0]["time_of_event"] == 2.5
    assert (out / first[0]["video"]).read_bytes() == b"aaaa"
    assert first[1]["time_of_event"] is None and first[2]["synth_source"] == "positive/a.mp4"


def test_verify_refuses_changed_file(tmp_path):
    raw, pins, _ = _fake_release(tmp_path)
    (raw / "videos/testing/negative/b.mp4").write_bytes(b"bbbbbX")
    with pytest.raises(ValueError, match="sha256"):
        RC.verify_files(raw, pins)
    (raw / "videos/testing/negative/b.mp4").unlink()
    with pytest.raises(FileNotFoundError):
        RC.verify_files(raw, pins)


def test_manual_sources_fetch_explains(tmp_path):
    for name in ("dad", "dota", "dada"):
        with pytest.raises(NotImplementedError, match="--raw"):
            get_adapter(name).fetch(tmp_path, get_adapter(name).sets[0])


def test_manual_fetch_is_a_noop_on_a_pinned_raw(tmp_path, monkeypatch, capsys):
    """`reproduce` runs fetch first: a RAW the user downloaded by hand and that matches the pins must not fail it."""
    a = get_adapter("dad")
    monkeypatch.setattr(type(a), "check", lambda self, raw, s, poses_only=False: {"ok": True, "problems": [], "touched": []})
    a.fetch(tmp_path, "dad_test")
    assert "manual download" in capsys.readouterr().out


# ---------------------------------------------------------------- c. adapters on synthetic releases
def test_nexar_rows_from_solution(tmp_path, monkeypatch):
    from badas3.eval.datasets import nexar_collision as NC
    (tmp_path / "solution.csv").write_text("id,target,Usage,group\n00204,1,Public,0\n7,0,Private,2\n\n")
    monkeypatch.setattr(NC, "read_sources", lambda s: {"test-public/positive/00204.mp4": (1, "x"),
                                                          "test-private/negative/00007.mp4": (1, "y"), "solution.csv": (1, "z")})
    rows = NC.NexarCollision().rows(tmp_path)
    assert [(r["clip_id"], r["upstream"], r["target"], r["usage"], r["lead_group"]) for r in rows] == [
        ("00204", "test-public/positive/00204.mp4", 1, "Public", 0), ("00007", "test-private/negative/00007.mp4", 0, "Private", 2)]


def test_dota_frame_folders(tmp_path, monkeypatch):
    from badas3.eval.datasets import dota as DT
    d = tmp_path / "frames" / "clipA" / "images"
    d.mkdir(parents=True)
    for k in range(3):
        (d / f"{k:06d}.jpg").write_bytes(b"x")
    monkeypatch.setattr(DT, "read_labels", lambda s: [{"clip_id": "clipA.mp4", "upstream": "frames/clipA/images", "target": 1,
                                                      "time_of_event": 1.0, "group": "ego_involved", "usage": None,
                                                      "lead_group": None, "synth_source": None}])
    monkeypatch.setattr(DT, "read_frame_pins", lambda s: {"frames/clipA/images": 3})
    a = DT.DoTA()
    assert a.source_kind(tmp_path) == "frames" and a.verify(tmp_path, "dota_test") == 1
    monkeypatch.setattr(DT, "read_frame_pins", lambda s: {"frames/clipA/images": 4})
    with pytest.raises(ValueError, match="frames"):
        a.verify(tmp_path, "dota_test")


def _frame_release(tmp_path, n=30):
    cv2 = pytest.importorskip("cv2")
    d = tmp_path / "frames" / "clipA" / "images"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)
    for k in range(n):
        cv2.imwrite(str(d / f"{k:06d}.jpg"), np.roll(base, 3 * k, axis=1))
    return d


def test_dota_encoder_refuses_other_opencv(tmp_path):
    pytest.importorskip("cv2")
    from badas3.eval.datasets import dota as DT
    import cv2
    if cv2.__version__ == DT.ENCODER_PIN["cv2"]:
        pytest.skip("this interpreter has the pinned OpenCV")
    d = _frame_release(tmp_path, 3)
    with pytest.raises(SystemExit, match="reference encoding needs"):
        DT.encode_frame_folders([(d, tmp_path / "x.mp4")], sys.executable)


@pytest.mark.skipif(not os.environ.get("BADAS3_TEST_DOTA_ENCODER"), reason="BADAS3_TEST_DOTA_ENCODER not set")
def test_dota_encode_recipe(tmp_path, monkeypatch):
    from badas3.eval.datasets import dota as DT
    d = _frame_release(tmp_path)
    enc = os.environ["BADAS3_TEST_DOTA_ENCODER"]
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    DT.encode_frame_folders([(d, a)], enc)
    DT.encode_frame_folders([(d, b)], enc)
    assert RC.sha256_file(a) == RC.sha256_file(b)                  # deterministic
    data = a.read_bytes()
    assert b"Lavf59.27.100" in data and b"Lavc59.37.100" in data and b"mp4v" in data
    monkeypatch.setattr(DT, "read_labels", lambda s: [{"clip_id": "clipA.mp4", "upstream": "frames/clipA/images", "target": 1,
                                                      "time_of_event": 1.0, "group": "ego_involved", "usage": None,
                                                      "lead_group": None, "synth_source": None}])
    monkeypatch.setattr(DT, "read_frame_pins", lambda s: {"frames/clipA/images": 30})
    monkeypatch.setattr(DT, "read_reference_pins", lambda s: {"videos/clipA.mp4": (len(data), RC.sha256_file(a))})
    rep = DT.DoTA(encoder_python=enc).prepare(tmp_path, tmp_path / "out", "dota_test")
    assert rep.notes["source"] == "frames_encoded" and rep.notes["byte_identical_to_reference"] == 1
    assert RC.read_clip_set(tmp_path / "out" / "dota_test")[0]["video"] == "upstream/videos/clipA.mp4"


# ---------------------------------------------------------------- d. task end to end, stand-in scorer
class _MeanScorer:
    """Probability = mean pixel of the window's last frame / 255 (deterministic, no model)."""
    def __init__(self, *a, **k):
        pass

    def probs(self, windows):
        return [float(w[-1].mean()) / 255.0 for w in windows]


def _write_video(path: Path, n: int, fps: float):
    cv2 = pytest.importorskip("cv2")
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for k in range(n):
        vw.write(np.full((48, 64, 3), int(255 * k / max(1, n - 1)), np.uint8))
    vw.release()


def test_risk_task_end_to_end(tmp_path, monkeypatch):
    from badas3.eval.tasks import risk as R
    raw = tmp_path / "raw"
    (raw / "videos/testing/positive").mkdir(parents=True)
    (raw / "videos/testing/negative").mkdir(parents=True)
    _write_video(raw / "videos/testing/positive/a.avi", 100, 25.0)
    _write_video(raw / "videos/testing/negative/b.avi", 40, 25.0)    # 12 model frames: no window
    rows = [{"clip_id": "positive/a.avi", "upstream": "videos/testing/positive/a.avi", "target": 1, "time_of_event": 3.5,
             "group": "ego_involved", "usage": None, "lead_group": None, "synth_source": None},
            {"clip_id": "negative/b.avi", "upstream": "videos/testing/negative/b.avi", "target": 0, "time_of_event": None,
             "group": "ego_involved", "usage": None, "lead_group": None, "synth_source": None}]
    data = tmp_path / "data"
    RC.write_clip_set(data / "dad_test", raw, rows)
    monkeypatch.setattr(R, "RiskScorer", _MeanScorer)
    args = dict(set="dad_sliding", data=str(data), out=str(tmp_path / "run"), model="x", revision=None, device="cpu",
                dtype="bf16", batch=48, decoders=2, limit=None, shard=0, nshards=1)
    cell = R.cmd_run(SimpleNamespace(**args))
    lines = [json.loads(x) for x in (tmp_path / "run" / "predictions.jsonl").read_text().splitlines()]
    assert len(lines) == 17 and lines[0]["timestamp"] == 1.875 and lines[-1]["timestamp"] == 3.875
    assert all(x["clip_id"] == "positive/a.avi" for x in lines)
    probs = [x["probability"] for x in lines]
    assert probs == sorted(probs) and probs[-1] > 0.9                   # brightness ramps up to the last frame
    assert cell["n_total"] == 2 and cell["metrics"]["auc_roc"] == 1.0
    assert (tmp_path / "run" / "predictions.empty.txt").read_text().split() == ["negative/b.avi"]
    again = R.cmd_run(SimpleNamespace(**args))                          # resume: nothing left to score, same cell
    assert again["metrics"] == cell["metrics"]
    assert len((tmp_path / "run" / "predictions.jsonl").read_text().splitlines()) == 17


def test_decode_frame_folder(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from badas3.eval.tasks import risk as R
    for k in range(20):
        cv2.imwrite(str(tmp_path / f"{k:06d}.jpg"), np.full((72, 128, 3), 10 * k, np.uint8))
    (tmp_path / "notes.txt").write_text("not a frame")
    frames, fps = R.decode(tmp_path)
    assert fps == R.FRAME_FOLDER_FPS == 10.0 and len(frames) == 20
    assert frames[0].shape == (256, 256, 3) and frames[0].dtype == np.uint8
    assert [int(f.mean() // 10) for f in frames[:5]] == [0, 1, 2, 3, 4]       # name order
