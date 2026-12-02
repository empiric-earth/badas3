#!/usr/bin/env python3
"""Stage the external planners' DCA-Bench inputs from the public Kaggle clips (incidents or twins).

    python benchmarks/dca/external/stage_kaggle.py --raw RAW --set dca|dca_twins --out STAGE

RAW is what `python -m badas3.eval fetch dca` wrote: RAW/nexar_collision_prediction (the Kaggle test videos) and
RAW/badas3-bench-dca (the reconstructions and the roster). Writes the layout the external planners' dump scripts read
(`upstream/scripts/dump_predictions_*_ncap.py`), the one `dca_bench_external_stage.py` of the pinned planning code
writes from the internal clips:

    STAGE/slice/{roster.csv, manifest.parquet, poses_manifest.parquet, qwen_manifest.parquet}
    STAGE/assets/manifests/{alpamayo_r1,alpamayo2_super,qwen_drive,simwam}/manifest.parquet
    STAGE/assets/frames/<uuid>/r1/front_wide/f_000{0..3}.jpg      Alpamayo: t-0.3 .. t at 10 Hz, 576x320
    STAGE/assets/frames/<uuid>/qwen/FRONT/f_000{0..3}.jpg          Qwen-Drive: t-1.5, -1.0, -0.5, 0 s, 1280x720
    STAGE/assets/manifests/simwam/<uuid>_c000.jpg                   SimWAM: the cut frame, 1280x720
    STAGE/staged.json                                               every frame's Kaggle position and sha256

Frames: the time of each input is mapped to a Kaggle position through the metadata layer's 16 positions of that window
(`ids/dca.kaggle.tsv` for the incidents, `ids/dca_twins.kaggle.tsv` for the twins), which are BADAS-3.0's input frames:
linear interpolation between them, on the half-frame grid. So the cut frame every planner sees is BADAS-3.0's, and
every instant lies inside the window those positions span (Qwen-Drive's earliest, t - 1.5 s, is after its first,
t - 1.875 s). The frames are decoded, blended and undistorted to the reconstruction's camera exactly as `prepare dca`
does (`read_positions`, `undistort`: float64 NumPy), then resized and written as the dump scripts expect (JPEG
quality 95). At 30 fps the four Alpamayo instants, 0.1 s apart, are three frames apart, never one frame twice.

Poses: 16 history poses at 10 Hz ending at the cut and 64 future ones (ground truth for the dump's gt_xy only), from
the reconstruction's ego track in the cut's frame, exactly as the internal staging wrote them.

Runs in the GPU venv of benchmarks/ncap/redump/env (numpy, pandas, pyarrow, OpenCV; no shapely, no scipy).
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "harness" / "upstream" / "src"))
from badas3.eval.datasets import dca as D  # noqa: E402
from badas_autonomy.evaluation.crash import tier3  # noqa: E402

N_HISTORY, N_FUTURE, DT = 16, 64, 0.1
FRAME_W, FRAME_H = 576, 320
SLOT = "front_wide"
QWEN_OFFSETS_S = (-1.5, -1.0, -0.5, 0.0)
QWEN_SLOTS = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT")
ALPAMAYO_OFFSETS_S = (-0.3, -0.2, -0.1, 0.0)
FINAL = "final100_2026-10-08_clean"


def quat_z(a: float) -> list:
    """Scalar-last quaternion of a rotation by `a` about z (scipy Rotation.from_euler('z', a).as_quat())."""
    return [0.0, 0.0, float(np.sin(a / 2)), float(np.cos(a / 2))]


def poses_in_cut_frame(clip, anchor_t: float, offsets) -> np.ndarray:
    """(len(offsets), 7) [x, y, z, qx, qy, qz, qw] of the ego at anchor_t + offsets, in the ego frame at anchor_t."""
    origin, yaw0 = clip.ego_pose_at(anchor_t)
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    rows = []
    for dt in offsets:
        xy, yaw = clip.ego_pose_at(anchor_t + float(dt))
        x, y = np.array([[c, -s], [s, c]]) @ (xy - origin)
        rows.append([x, y, 0.0, *quat_z(yaw - yaw0)])
    return np.asarray(rows, dtype=np.float64)


def kaggle_position(row: dict, anchor_t: float, t: float) -> float:
    """The Kaggle position of tier3 time `t`: linear between the window's 16 positions, on the half-frame grid."""
    tk = anchor_t - np.arange(D.N_FRAMES - 1, -1, -1) / D.FPS_MODEL
    pk = np.array(D.positions(row), dtype=float)
    if not (tk[0] - 1e-9 <= t <= tk[-1] + 1e-9):
        raise ValueError(f"{row['uuid']}: t = {t:.3f} outside the window {tk[0]:.3f} .. {tk[-1]:.3f}")
    return float(np.round(np.interp(t, tk, pk) * 2) / 2)


def write_jpg(path: Path, rgb: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(f"could not encode {path}")
    path.write_bytes(buf.tobytes())
    return hashlib.sha256(buf.tobytes()).hexdigest()


def stage_clip(row: dict, anchor_t: float, raw: Path, assets: Path, rec: dict):
    uuid = row["uuid"]
    snap = raw / "badas3-bench-dca"
    clip = tier3.parse_tier3(str(snap / FINAL / "T" / uuid / "tier3_export_smoothed.json"), uuid=uuid)
    hist_off = np.arange(-(N_HISTORY - 1), 1) * DT
    if clip.ego_t[0] > anchor_t + hist_off[0] + 1e-6:
        raise ValueError(f"ego track starts at {clip.ego_t[0]:.2f}, history needs {anchor_t + hist_off[0]:.2f}")
    present = poses_in_cut_frame(clip, anchor_t, hist_off)
    future = poses_in_cut_frame(clip, anchor_t, np.arange(1, N_FUTURE + 1) * DT)
    if not np.allclose(present[-1], [0, 0, 0, 0, 0, 0, 1], atol=1e-9):
        raise AssertionError(f"{uuid}: the cut pose is not the identity")
    a_pos = [kaggle_position(row, anchor_t, anchor_t + o) for o in ALPAMAYO_OFFSETS_S]
    q_pos = [kaggle_position(row, anchor_t, anchor_t + o) for o in QWEN_OFFSETS_S]
    if len(set(a_pos)) < len(a_pos):
        raise ValueError(f"{uuid}: two Alpamayo slots land on one position {a_pos}")
    want = sorted(set(a_pos + q_pos))
    video = raw / "nexar_collision_prediction" / row["kaggle_path"]
    frames = D.undistort(D.read_positions(video, want), row)                    # uint8 BGR, the reconstruction's camera
    rgb = {q: cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for q, f in zip(want, frames)}
    rec["frames_sha256"] = {f"{q:g}": D.frames_sha256(f[None]) for q, f in zip(want, frames)}
    rec["jpg_sha256"] = {}
    rel_paths = []
    for k, q in enumerate(a_pos):
        small = cv2.resize(rgb[q], (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        rel = Path("frames") / uuid / "r1" / SLOT / f"f_{k:04d}.jpg"
        rec["jpg_sha256"][str(rel)] = write_jpg(assets / rel, small)
        rel_paths.append(str(rel))
    rel = Path("manifests") / "simwam" / f"{uuid}_c000.jpg"
    rec["jpg_sha256"][str(rel)] = write_jpg(assets / rel, rgb[a_pos[-1]])
    q_front = []
    for k, q in enumerate(q_pos):
        rel = Path("frames") / uuid / "qwen" / "FRONT" / f"f_{k:04d}.jpg"
        rec["jpg_sha256"][str(rel)] = write_jpg(assets / rel, rgb[q])
        q_front.append(str(rel))
    render_frame = poses_in_cut_frame(clip, anchor_t + hist_off[0], hist_off - hist_off[0])
    h, w = frames[0].shape[:2]
    qwen_row = dict(source_uuid=uuid, uuid=uuid, window_idx=0, present_pose_ego=render_frame.tolist(),
                    frame_paths=q_front * len(QWEN_SLOTS), slots=list(QWEN_SLOTS), n_timestamps=len(q_front),
                    commit_time_s=anchor_t, frame_idx=q_pos)
    frames_row = dict(source_uuid=uuid, uuid=uuid, window_idx=0, frame_paths=rel_paths, slots=[SLOT],
                      n_timestamps=len(rel_paths), commit_time_s=anchor_t, frame_idx=a_pos,
                      source_width=int(w), source_height=int(h))
    poses_row = dict(uuid=uuid, window_idx=0, anchor_time_s=anchor_t, present_pose_ego=present.tolist(),
                     future_pose_ego=future.tolist(), recon_end_s=float(clip.ego_t[-1]))
    simwam_row = dict(uuid=uuid, window_idx=0, frame=f"{uuid}_c000.jpg", commit_time_s=anchor_t, frame_idx=a_pos[-1])
    rec.update(alpamayo_positions=a_pos, qwen_positions=q_pos)
    return frames_row, poses_row, qwen_row, simwam_row


def windows(raw: Path, set_name: str):
    """(metadata row, anchor_t) per window of the set, in roster order."""
    rows = D.DCA().rows(set_name)
    if set_name == "dca_twins":
        return [(r, float(r["twin_cut"])) for r in rows]
    with open(raw / "badas3-bench-dca" / "roster.csv", newline="") as fh:
        anchor = {r["uuid"]: float(r["anchor_t"]) for r in csv.DictReader(fh)}
    return [(r, anchor[r["uuid"]]) for r in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", required=True, type=Path, help="the fetch dca download (Kaggle videos and the snapshot)")
    ap.add_argument("--set", dest="set_name", required=True, choices=("dca", "dca_twins"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, help="first N windows (a pilot)")
    a = ap.parse_args(argv)
    slice_dir, assets = a.out / "slice", a.out / "assets"
    slice_dir.mkdir(parents=True, exist_ok=True)
    frames, poses, qwen, simwam, recs = [], [], [], [], {}
    win = windows(a.raw, a.set_name)[:a.limit] if a.limit else windows(a.raw, a.set_name)
    for row, anchor_t in win:
        rec = {}
        f, p, q, s = stage_clip(row, anchor_t, a.raw, assets, rec)
        frames.append(f); poses.append(p); qwen.append(q); simwam.append(s)
        recs[row["uuid"]] = rec
    for name in ("alpamayo_r1", "alpamayo2_super"):
        (assets / "manifests" / name).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(frames).to_parquet(assets / "manifests" / name / "manifest.parquet")
    pd.DataFrame(simwam).to_parquet(assets / "manifests" / "simwam" / "manifest.parquet")
    (assets / "manifests" / "qwen_drive").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(qwen).to_parquet(assets / "manifests" / "qwen_drive" / "manifest.parquet")
    pd.DataFrame(qwen).to_parquet(slice_dir / "qwen_manifest.parquet")
    pd.DataFrame(poses).to_parquet(slice_dir / "manifest.parquet")
    pd.DataFrame(poses).to_parquet(slice_dir / "poses_manifest.parquet")
    pd.DataFrame(dict(uuid=[p["uuid"] for p in poses], window_idx=0,
                      commit_time=[p["anchor_time_s"] for p in poses])).to_csv(slice_dir / "roster.csv", index=False)
    with open(a.out / "staged.json", "w") as fh:
        json.dump({"set": a.set_name, "windows": len(recs), "source": "public Kaggle clips (nexar-ai/nexar_collision_prediction)",
                   "clips": recs}, fh, indent=1, sort_keys=True)
    print(f"staged {len(recs)} windows of {a.set_name} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
