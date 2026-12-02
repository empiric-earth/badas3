"""V3 manifest datasets: clip decode + label construction, and the risk clip dataset.

V3 manifest (parquet), one row per 2 s window:

    uuid              str      source clip id (split unit: never put one uuid in both splits)
    window_idx        int      window index inside the clip
    mp4_path          str      clip file; only the basename is used, resolved under clips_root
    present_pose_ego  (20, 7)  world poses at 10 Hz, t = -1.9 .. 0 s, frame of present[0]
    future_pose_ego   (64, 7)  world poses at 10 Hz, t = +0.1 .. +6.4 s, same frame
    anchor_time_s     float    optional, anchor time on the source clip clock

Clip contract (the model's input contract): exactly 16 frames, 256x256, 8 Hz,
end-anchored at the last present pose, plain squash resize. The dataset does NOT
resize; an out-of-contract clip raises.

Risk windows (CSV), one row per 2 s window:

    wid      str    window id; clip at clips_dir/{wid}.mp4
    target   0/1    hard label (collision or near-miss imminent)
    soft     float  optional teacher probability in [0, 1]
    src      str    optional source-video id for the group split; default wid.rsplit("_win", 1)[0]
    split    str    optional 'train' / 'val' (any other value, e.g. 'test', is dropped); read when
                     `read_risk_windows(split_column=...)` names this column, instead of the default
                     random group split
    path     str    optional clip path, overriding the clips_dir/{wid}.mp4 default

`read_risk_windows`'s `split_column` argument names the CSV column above holding the 'train' /
'val' split when the corpus was split ahead of time (e.g. by source video); when it is None
(the default) the split is drawn at random, grouped by `src`.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ...processing_badas3 import BADAS3VideoProcessor
from ..targets import FUTURE_STEPS, PRESENT_STEPS, build_trajectory_targets

CLIP_FRAMES, CLIP_PX, CLIP_FPS = 16, 256, 8.0
POSE_COLUMNS = ["present_pose_ego", "future_pose_ego"]
_PROC = BADAS3VideoProcessor()


# ============================================================================ manifest I/O
def read_manifest(path: str, columns: Optional[Sequence[str]] = None, max_rows: Optional[int] = None) -> dict:
    """Read a V3 manifest into dense arrays: uuid (N,), mp4_path (N,), present (N,20,7), future (N,64,7)."""
    import pyarrow.parquet as pq
    cols = list(columns or ["uuid", "window_idx", "mp4_path"] + POSE_COLUMNS)
    table = pq.read_table(path, columns=cols)
    if max_rows:
        table = table.slice(0, max_rows)
    out = {c: table.column(c).to_pylist() for c in cols if c not in POSE_COLUMNS}
    for c, T in (("present_pose_ego", PRESENT_STEPS), ("future_pose_ego", FUTURE_STEPS)):
        if c in cols:
            out[c] = _flatten_pose_column(table.column(c), T)
    return out


def _flatten_pose_column(col, T: int) -> np.ndarray:
    arr = col.combine_chunks()
    try:                                                    # List[List[double]]
        flat = arr.values.values.to_numpy(zero_copy_only=False)
        return flat.reshape(len(col), T, 7).astype(np.float64)
    except Exception:                                       # fall back to python lists
        return np.asarray([np.asarray(r, dtype=np.float64).reshape(T, 7) for r in col.to_pylist()])


def write_manifest(rows: Iterable[dict], path: str) -> str:
    """Write rows (present_pose_ego / future_pose_ego as (T, 7) arrays or nested lists) to parquet."""
    import pandas as pd
    recs = []
    for r in rows:
        r = dict(r)
        for c in POSE_COLUMNS:
            if c in r:
                r[c] = [list(map(float, p)) for p in np.asarray(r[c])]
        recs.append(r)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pd.DataFrame(recs).to_parquet(path)
    return path


def split_uuids(uuids: Sequence[str], val_frac: float = 0.05, seed: int = 0,
                val_uuids_file: Optional[str] = None) -> set:
    """The validation uuid set: an explicit file, else a seeded random fraction of unique uuids."""
    if val_uuids_file:
        with open(val_uuids_file) as f:
            return set(json.load(f))
    uniq = sorted(set(uuids))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return set(uniq[:max(1, int(round(val_frac * len(uniq))))]) if len(uniq) > 1 else set()


# ============================================================================ clips
def decode_clip(path: str) -> np.ndarray:
    """All frames of an mp4 as (T, H, W, 3) uint8 RGB."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise FileNotFoundError(f"no frames decoded from {path}")
    return np.stack(frames)


def assert_clip_contract(frames: np.ndarray, path: str) -> None:
    t, h, w = frames.shape[:3]
    if (t, h, w) != (CLIP_FRAMES, CLIP_PX, CLIP_PX):
        raise ValueError(f"clip {path} is {t}x{h}x{w}, not {CLIP_FRAMES}x{CLIP_PX}x{CLIP_PX}; "
                         "re-cut the clip, the dataset does not resize")


def normalize_clip(frames_rgb: np.ndarray) -> torch.Tensor:
    """(T, S, S, 3) uint8 -> (3, T, S, S) float32 with the processor's ImageNet normalisation."""
    return torch.from_numpy(_PROC.normalize_np(frames_rgb))


def count_frames(path: str) -> int:
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def write_clip_mp4(frames_rgb: Sequence[np.ndarray], path: str, fps: float = CLIP_FPS) -> str:
    """Write RGB frames as an mp4 (cv2 mp4v, then avc1, then ffmpeg); verifies the frame count."""
    frames_rgb = [np.ascontiguousarray(f) for f in frames_rgb]
    h, w = frames_rgb[0].shape[:2]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for fourcc in ("mp4v", "avc1"):
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if not vw.isOpened():
            continue
        for f in frames_rgb:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        if os.path.exists(path) and count_frames(path) == len(frames_rgb):
            return path
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path]
        subprocess.run(cmd, input=np.stack(frames_rgb).tobytes(), check=True)
        if count_frames(path) == len(frames_rgb):
            return path
    raise RuntimeError(f"could not write a {len(frames_rgb)}-frame clip to {path}")


def sample_window_indices(anchor_s: float, src_fps: float, n_frames: int = CLIP_FRAMES,
                          fps: float = CLIP_FPS) -> list:
    """Source frame indices of an end-anchored window: frame k is at anchor - (n-1-k)/fps."""
    return [int(round((anchor_s - (n_frames - 1 - k) / fps) * src_fps)) for k in range(n_frames)]


# ============================================================================ datasets
class V3ManifestDataset(Dataset):
    """One item = normalised clip + every trajectory / pose / speed label of the window.

    Returns a dict: video (3,16,256,256), target_ak (64,2), weight (64,), v0 (), gt_xy_future (64,2),
    past_pose_ego (20,7), past_xy (20,2), uuid, idx (row index inside this split).
    """

    def __init__(self, manifest: str, clips_root: Optional[str] = None, split: str = "train",
                 val_frac: float = 0.05, seed: int = 0, val_uuids_file: Optional[str] = None,
                 max_rows: Optional[int] = None, check_frame: bool = True):
        m = read_manifest(manifest, max_rows=max_rows)
        uuids = np.asarray(m["uuid"])
        val = split_uuids(uuids, val_frac, seed, val_uuids_file)
        in_val = np.asarray([u in val for u in uuids], dtype=bool)
        keep = {"train": ~in_val, "val": in_val, "all": np.ones(len(uuids), bool)}[split]
        self.orig_indices = np.nonzero(keep)[0]
        self.uuids = uuids[keep].tolist()
        self.present = m["present_pose_ego"][keep]
        self.future = m["future_pose_ego"][keep]
        self.clips_root = clips_root or os.path.join(os.path.dirname(os.path.abspath(manifest)), "clips")
        self.paths = [os.path.join(self.clips_root, os.path.basename(p)) for p in np.asarray(m["mp4_path"])[keep]]
        self.split = split
        if check_frame and len(self.present):
            p0 = self.present[:, 0]
            if np.abs(p0[:, :3]).max() > 1e-3 or np.abs(np.abs(p0[:, 6]) - 1.0).max() > 1e-3:
                raise ValueError("present_pose_ego[0] is not the identity: poses must be in the frame "
                                 "of the oldest present pose")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        frames = decode_clip(self.paths[idx])
        assert_clip_contract(frames, self.paths[idx])
        t = build_trajectory_targets(self.present[idx], self.future[idx])
        return {"video": normalize_clip(frames),
                "target_ak": torch.from_numpy(t["target_ak"]),
                "weight": torch.ones(FUTURE_STEPS),
                "v0": torch.tensor(t["v0"], dtype=torch.float32),
                "gt_xy_future": torch.from_numpy(t["gt_xy_future"]),
                "past_pose_ego": torch.from_numpy(t["past_pose_ego"]),
                "past_xy": torch.from_numpy(t["past_xy"]),
                "uuid": self.uuids[idx], "idx": idx}


class RiskClipDataset(Dataset):
    """(video, hard, soft, ok, idx) over risk windows; ok = 0 masks a clip that failed to decode
    so DDP batch shapes stay static."""

    def __init__(self, rows: Sequence[tuple]):
        self.rows = list(rows)                       # (clip_path, hard, soft)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        path, hard, soft = self.rows[i]
        try:
            frames = decode_clip(path)
            assert_clip_contract(frames, path)
            return normalize_clip(frames), float(hard), float(soft), 1.0, i
        except Exception:
            return torch.zeros(3, CLIP_FRAMES, CLIP_PX, CLIP_PX), 0.0, 0.0, 0.0, i


def read_risk_windows(windows_csv: str, clips_dir: str, teacher_glob: Optional[str] = None,
                      val_frac_groups: float = 0.01, seed: int = 0, split_column: Optional[str] = None):
    """Risk rows. Split by SOURCE VIDEO at random (default) or by an existing `split_column` whose
    values are 'train' / 'val' (rows with any other value, e.g. 'test', are dropped). Returns
    (train_rows, val_rows, info). Without a teacher, soft = hard."""
    import pandas as pd
    df = pd.read_csv(windows_csv)
    df["wid"] = df["wid"].astype(str)
    if "src" not in df.columns:
        df["src"] = df["wid"].str.rsplit("_win", n=1).str[0]
    if teacher_glob:
        teacher: dict = {}
        for p in sorted(glob.glob(teacher_glob)):
            with open(p) as f:
                teacher.update(json.load(f))
        if not teacher:
            raise FileNotFoundError(f"no teacher scores matched {teacher_glob!r}")
        df["soft"] = df["wid"].map(teacher)
        df = df[df["soft"].notna() & (df["soft"] >= 0)]
    elif "soft" not in df.columns:
        df["soft"] = df["target"].astype(float)
    if split_column:
        df = df[df[split_column].isin(["train", "val"])]                # drop test-only rows first ...
        srcs = np.asarray(sorted(df["src"].unique()))                    # ... so n_sources excludes test-only sources
        is_val = df[split_column] == "val"
        val_srcs = set(df.loc[is_val, "src"].unique())
    else:
        srcs = np.asarray(sorted(df["src"].unique()))
        rng = np.random.RandomState(seed)
        n_val = max(1, int(len(srcs) * val_frac_groups)) if len(srcs) > 1 else 0
        val_srcs = set(rng.choice(srcs, size=n_val, replace=False)) if n_val else set()
        is_val = df["src"].isin(val_srcs)

    def rows(d):
        paths = d["path"] if "path" in d.columns else [os.path.join(clips_dir, f"{w}.mp4") for w in d["wid"]]
        return [(p, float(t), float(s)) for p, t, s in zip(paths, d["target"], d["soft"])]
    info = {"n_train": int((~is_val).sum()), "n_val": int(is_val.sum()), "n_sources": len(srcs),
            "val_sources": sorted(val_srcs), "pos_rate": float(df["target"].mean())}
    if split_column:
        info["split_column"] = split_column
    return rows(df[~is_val]), rows(df[is_val]), info


__all__ = ["read_manifest", "write_manifest", "split_uuids", "decode_clip", "assert_clip_contract",
           "normalize_clip", "write_clip_mp4", "count_frames", "sample_window_indices", "V3ManifestDataset",
           "RiskClipDataset", "read_risk_windows", "CLIP_FRAMES", "CLIP_PX", "CLIP_FPS"]
