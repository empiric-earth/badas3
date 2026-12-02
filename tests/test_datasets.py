"""The dataset adapters (badas3/eval/datasets): the contract, the published pins under ids/, and determinism.

Offline and synthetic: a two-window Argoverse 2 log is written to a temporary raw tree with its own pins, then prepared
twice through the real AV2 adapter; the two manifests (and, with an ffmpeg at hand, the clips) must be byte-identical.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from badas3.eval import formats
from badas3.eval.datasets import REGISTRY, adapter_for_set, base, get_adapter
from badas3.eval.datasets import encoder

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / "benchmarks" / "future_trajectory"
IDS = base.IDS_DIR
SETS = ("av2-sensor", "av2-tbv", "nuscenes", "waymo", "gold-eval-644", "chunk99-eval-100")


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---- the contract -------------------------------------------------------------------------------------------------------

def test_every_adapter_honours_the_contract():
    window = {"av2", "nuscenes", "waymo", "physicalai", "kitti"}
    assert window <= set(REGISTRY)
    seen, seen_window = set(), set()
    for name in sorted(REGISTRY):                    # every adapter, whatever its kind, honours the contract
        a = get_adapter(name)
        assert a.name == name and a.sets and a.kind in (base.WINDOW, base.SEQUENCE, base.CLIP, base.SCENARIO)
        assert a.source and a.access and a.licence, name
        assert set(getattr(a, "sequence_sets", ())) <= set(a.sets) and set(getattr(a, "t0_sets", ())) <= set(a.sets)
        for m in ("fetch", "verify", "prepare", "plan"):
            assert callable(getattr(a, m))
        assert not seen & set(a.sets), name          # a set belongs to one adapter
        seen |= set(a.sets)
        if name in window:
            assert a.kind == base.WINDOW
            seen_window |= set(a.sets)
        with pytest.raises(KeyError, match="unknown set"):
            a.check_set("nope")
    assert seen_window == set(SETS) | {"gold-eval-644.4cam", "av2-long", "waymo-long", "nvidia-native", "kitti", "kitti-full"}
    assert adapter_for_set("av2-tbv").name == "av2" and adapter_for_set("gold-eval-644.4cam").name == "physicalai"


def test_adapters_import_without_torch():
    import subprocess
    import sys
    code = ("import sys; import badas3.eval.datasets as d; [d.get_adapter(n) for n in d.REGISTRY]; "
            "import badas3.eval.__main__; assert 'torch' not in sys.modules, 'torch imported'")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-c", "import builtins; real = builtins.__import__\n"
                        "def imp(n, *a, **k):\n    if n.split('.')[0] == 'torch': raise ModuleNotFoundError(name='torch')\n"
                        "    return real(n, *a, **k)\nbuiltins.__import__ = imp\n" + code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-800:]


# ---- the published pins ---------------------------------------------------------------------------------------------------

def test_every_set_has_its_pins_or_none():
    for s in SETS:
        files = [IDS / f"{s}.ids.parquet", IDS / f"{s}.sources.tsv", IDS / f"{s}.clips.sha256",
                 ARM / "recut" / "measured" / f"{s}.measure.json"]
        present = [p.is_file() for p in files]
        assert all(present) or not any(present), (s, present)   # a dataset left out of the release ships none of them
    if (IDS / "gold-eval-644.ids.parquet").is_file():
        assert (IDS / "gold-eval-644.4cam.ids.parquet").is_file()
    for s in ("av2-sensor", "av2-tbv"):
        if (IDS / f"{s}.ids.parquet").is_file():
            assert (IDS / f"{s}.listings.tsv").is_file()


def test_id_lists_carry_ids_only():
    """Ours to publish: (uuid, window_idx) and the anchors; no poses and no pixels."""
    for p in sorted(IDS.glob("*.ids.parquet")):
        t = pq.read_table(p)
        assert t.num_rows > 0
        assert set(t.schema.names) <= {"uuid", "window_idx", "scene", "t0_cam_us", "clip_frames", "t0_s", "seq", "anchor"}, p.name
        keys = list(zip(t.column("uuid").to_pylist(), t.column("window_idx").to_pylist()))
        assert len(set(keys)) == len(keys), p.name


def test_encoder_pin_matches_the_environment_file():
    pin = json.loads((ARM / "harness" / "env" / "python.json").read_text())["interpreters"]["recut"]["ffmpeg"]["binary"]
    assert encoder.FFMPEG_PIN["sha256"] == pin["sha256"] and encoder.FFMPEG_PIN["target"] == pin["target"]
    assert pin["version"].startswith(encoder.FFMPEG_PIN["version"])
    fp = json.loads(encoder.FINGERPRINT.read_text())
    for s in fp["sets"]:
        x = encoder.x264_settings(s)
        assert x["preset"] in encoder.PRESETS and x["crf"] == 23


def test_encoder_files_name_the_same_mirror_tag():
    assert json.loads(encoder.FINGERPRINT.read_text())["hf_tag"] == json.loads((ARM / "recut" / "encoder_fidelity.json").read_text())["hf_tag"]


def test_no_public_code_path_fetches_our_private_cuts():
    """Third-party cuts live only in the private mirror; nothing outside operator files may download them. The three recut/
    measurement tools (fingerprints, fidelity, framematch) read shipped tars an operator already holds; they fetch nothing."""
    operator_only = {"recut_fingerprints.py", "recut_fidelity.py", "recut_framematch.py"}
    for p in list((ROOT / "badas3").rglob("*.py")) + [p for p in (ARM / "recut").glob("*.py") if p.name not in operator_only] \
            + [ARM / "rerun" / "run.sh"]:
        text = p.read_text()
        for needle in ("data/v3/", "--cut v3", "fetch_trajectory_set", "fetch_shipped"):
            assert needle not in text, f"{p.relative_to(ROOT)} mentions {needle}"


# ---- a synthetic AV2 log through the real adapter ------------------------------------------------------------------------

LOG = "00000000-0000-0000-0000-000000000001"
PREFIX = f"datasets/av2/sensor/val/{LOG}"


def _write_av2(tmp: Path, clips: bool) -> tuple:
    """raw tree + pins for one 20 Hz log of 400 frames driving a gentle curve; two windows (grid0 at frames 2 and 170)."""
    import cv2
    import pyarrow.feather as feather
    raw, ids = tmp / "raw", tmp / "ids"
    cam = raw / PREFIX / "sensors" / "cameras" / "ring_front_center"
    cam.mkdir(parents=True)
    ids.mkdir()
    ts = 315969904000000000 + np.arange(400, dtype=np.int64) * 50_000_000
    t = (ts - ts[0]) / 1e9
    yaw = 0.02 * t
    q = np.stack([np.cos(yaw / 2), 0 * t, 0 * t, np.sin(yaw / 2)], 1)   # wxyz
    feather.write_feather(pa.table({"timestamp_ns": ts, "qw": q[:, 0], "qx": q[:, 1], "qy": q[:, 2], "qz": q[:, 3],
                                    "tx_m": 100 + 8 * t, "ty_m": -5 + 0.1 * t ** 2, "tz_m": 0 * t}),
                          str(raw / PREFIX / "city_SE3_egovehicle.feather"))
    rows = [("av2-sensor", LOG, f"{PREFIX}/city_SE3_egovehicle.feather")]
    names = [f"{int(x)}.jpg" for x in ts]
    (raw / PREFIX / "sensors" / "cameras" / "ring_front_center.names.txt").write_text("".join(n + "\n" for n in sorted(names)))
    if clips:
        rng = np.random.default_rng(0)
        for i, n in enumerate(names):
            img = (rng.integers(0, 255, (48, 64, 3)) // 4 + i % 64).astype(np.uint8)
            cv2.imwrite(str(cam / n), img)
            rows.append(("av2-sensor", LOG, f"{PREFIX}/sensors/cameras/ring_front_center/{n}"))
    lines = ["set\tlog_id\tkey\tbytes\tsha256"] + [f"{s}\t{l}\t{k}\t{(raw / k).stat().st_size}\t{sha256(raw / k)}" for s, l, k in rows]
    (ids / "av2-sensor.sources.tsv").write_text("\n".join(lines) + "\n")
    lst = raw / PREFIX / "sensors" / "cameras" / "ring_front_center.names.txt"
    (ids / "av2-sensor.listings.tsv").write_text("set\tlog_id\tprefix\tn_jpg\tsha256_names\n"
                                                 f"av2-sensor\t{LOG}\t{PREFIX}/sensors/cameras/ring_front_center/\t400\t{sha256(lst)}\n")
    pq.write_table(pa.table({"uuid": [f"av2s:{LOG}:{ts[2]}", f"av2s:{LOG}:{ts[170]}"], "window_idx": [0, 1]}),
                   ids / "av2-sensor.ids.parquet")
    a = get_adapter("av2")
    a.ids_dir = ids
    return a, raw


def test_av2_prepare_poses_only_is_deterministic_and_exact(tmp_path):
    a, raw = _write_av2(tmp_path, clips=False)
    assert a.verify(raw, "av2-sensor", poses_only=True) == 2          # the feather and the listing
    r1 = a.prepare(raw, tmp_path / "o1", "av2-sensor", poses_only=True)
    r2 = a.prepare(raw, tmp_path / "o2", "av2-sensor", poses_only=True)
    assert r1.exact and r2.exact and r1.built == 2
    m1, m2 = tmp_path / "o1" / "av2-sensor" / "manifest.parquet", tmp_path / "o2" / "av2-sensor" / "manifest.parquet"
    assert m1.read_bytes() == m2.read_bytes()
    m = formats.V3Manifest(tmp_path / "o1" / "av2-sensor")
    assert len(m) == 2 and m.columns[:5] == list(formats.BASE_COLS)
    for w in m:
        np.testing.assert_allclose(w.present[0], [0, 0, 0, 0, 0, 0, 1], atol=1e-12)
        assert len(w.row["clip_frame_ns"]) == 16 and 7.5 < w.v0_sensor < 9.0          # 8 m/s plus the curve
    with pytest.raises(ValueError, match="sha256"):
        (raw / PREFIX / "city_SE3_egovehicle.feather").write_bytes(b"x" * (raw / PREFIX / "city_SE3_egovehicle.feather").stat().st_size)
        a.verify(raw, "av2-sensor", poses_only=True)


def test_av2_prepare_refuses_an_id_that_is_not_a_frame(tmp_path):
    a, raw = _write_av2(tmp_path, clips=False)
    pq.write_table(pa.table({"uuid": [f"av2s:{LOG}:1"], "window_idx": [0]}), a.ids_dir / "av2-sensor.ids.parquet")
    rep = a.prepare(raw, tmp_path / "o", "av2-sensor", poses_only=True)
    assert not rep.exact and rep.tier_a["failed"] and "not a ring_front_center frame" in rep.tier_a["failed"][0]


def test_av2_prepare_with_clips_is_deterministic(tmp_path, monkeypatch):
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    monkeypatch.setitem(encoder.FFMPEG_PIN, "sha256", encoder.sha256_file(ffmpeg))   # whatever build is at hand
    a, raw = _write_av2(tmp_path, clips=True)
    r1 = a.prepare(raw, tmp_path / "o1", "av2-sensor", ffmpeg=ffmpeg)
    r2 = a.prepare(raw, tmp_path / "o2", "av2-sensor", ffmpeg=ffmpeg)
    assert r1.exact and r1.tier_c_bytes["n"] == 2 and r1.encoder["sei_options_equal_shipped"] in (True, False)
    for rel in ("manifest.parquet", f"clips/av2s:{LOG}:315969904100000000.mp4"):
        assert (tmp_path / "o1" / "av2-sensor" / rel).read_bytes() == (tmp_path / "o2" / "av2-sensor" / rel).read_bytes(), rel
    fr = formats.V3Manifest(tmp_path / "o1" / "av2-sensor")[0].frames(check=True)
    assert len(fr) == 16 and fr[0].shape == (256, 256, 3)


def test_cli_prepare_and_verify(tmp_path, capsys):
    from badas3.eval import __main__ as cli
    a, raw = _write_av2(tmp_path, clips=False)
    import badas3.eval.datasets.av2 as av2mod
    orig = av2mod.AV2.ids_dir
    av2mod.AV2.ids_dir = a.ids_dir
    try:
        cli.main(["verify", "av2", "--raw", str(raw), "--set", "av2-sensor", "--poses-only"])
        assert "every upstream file matches its pins" in capsys.readouterr().out
        cli.main(["prepare", "av2", "--raw", str(raw), "--out", str(tmp_path / "o"), "--set", "av2-sensor", "--poses-only"])
        rep = json.loads((tmp_path / "o" / "av2-sensor" / "prepare_report.json").read_text())
        assert rep["exact"] and rep["built"] == 2 and rep["adapter"] == "av2"
    finally:
        av2mod.AV2.ids_dir = orig


def test_prepare_reuses_the_verify_stamp_until_a_file_changes(tmp_path, monkeypatch):
    """verify hashes every upstream file once; prepare after it trusts the stamp while the pins and every file's size and
    mtime are unchanged, and hashes again (and fails) when a file changed."""
    a, raw = _write_av2(tmp_path, clips=False)
    calls = []
    real = base.sha256_file
    monkeypatch.setattr(base, "sha256_file", lambda p: calls.append(p) or real(p))
    assert a.check(raw, "av2-sensor", True)["ok"]
    n_first = len(calls)
    v = a.check(raw, "av2-sensor", True)
    assert v["ok"] and "stamp" in v and len(calls) - n_first < n_first      # only the pins are hashed for the key
    f = raw / v["touched"][0]["path"]
    f.write_bytes(f.read_bytes() + b"x")
    assert not a.check(raw, "av2-sensor", True)["ok"]


# ---- the ego-pose and speed id lists ---------------------------------------------------------------------------------------

def test_ego_id_lists_have_the_published_counts():
    counts = {"av2-long": 148, "waymo-long": 100, "nvidia-native": 100, "kitti": 112}
    for name, n in counts.items():
        t = pq.read_table(IDS / f"{name}.ids.parquet")
        assert t.num_rows == n, name
    k = pq.read_table(IDS / "kitti.ids.parquet").to_pylist()
    from badas3.eval.datasets.kitti import WINDOW_SEQS, window_plan
    assert {r["seq"] for r in k} == set(WINDOW_SEQS)
    for r in k:                                          # every published anchor follows the documented rule
        assert r["anchor"] in window_plan(10 ** 6) and r["uuid"] == f"kitti:{r['seq']}:{r['anchor']}"
    w = [r for r in __import__("csv").DictReader(open(IDS / "waymo-long.sources.tsv"), delimiter="\t")]
    assert len(w) == 200 and {r["gs_path"].split("/")[-2] for r in w} == {"camera_image", "vehicle_pose"}


def test_kitti_sequences_follow_the_window_ids():
    from badas3.eval.datasets.kitti import ALL_SEQS, KITTI
    a = KITTI()
    assert [r["uuid"] for r in a.sequence_rows("kitti", a.ids_path("kitti"))] == ["00", "01", "03", "06", "07", "09"]
    assert [r["uuid"] for r in a.sequence_rows("kitti-full", a.ids_path("kitti"))] == list(ALL_SEQS)


def test_group_digest_changes_with_any_file(tmp_path):
    for i in range(3):
        (tmp_path / f"{i}.jpg").write_bytes(bytes([i]) * 10)
    files = sorted(tmp_path.glob("*.jpg"))
    g = base.group_digest(tmp_path, files)
    assert g["n_files"] == 3 and g["bytes"] == 30
    (tmp_path / "1.jpg").write_bytes(b"x" * 10)
    assert base.group_digest(tmp_path, files)["sha256"] != g["sha256"]
    assert base.group_digest(tmp_path, files[:2])["sha256"] != g["sha256"]


def test_the_encoder_defaults_to_imageio_ffmpegs_binary(monkeypatch, tmp_path):
    """No --ffmpeg and no IMAGEIO_FFMPEG_EXE: prepare uses the static ffmpeg imageio-ffmpeg installed, never PATH's."""
    import sys
    import types
    from badas3.eval.datasets import encoder
    exe = tmp_path / "ffmpeg"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", types.SimpleNamespace(get_ffmpeg_exe=lambda: str(exe)))
    assert encoder.ffmpeg_bin() == exe
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)                 # not installed
    with pytest.raises(SystemExit, match="install imageio-ffmpeg"):
        encoder.ffmpeg_bin()
