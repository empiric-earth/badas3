"""Risk windows from the public Nexar Collision Prediction dataset.

Dataset: https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
(Kaggle "Nexar Dashcam Crash Prediction Challenge"). 1,500 training videos,
1280x720 at 30 fps, about 40 s each; 750 positive (collision OR near-miss, both
labelled positive) and 750 negative (regular driving). Layout on the hub:

    train/positive/metadata.csv   file_name, time_of_event, time_of_alert, light_conditions, weather, scene, time_to_accident
    train/positive/*.mp4
    train/negative/metadata.csv   same columns, time_of_event / time_of_alert are NaN
    train/negative/*.mp4

There is no train.csv at the repo root; the labels are the two metadata.csv
files (checked 2026-09-08). `time_of_event` is the collision / near-miss
instant in seconds on the video clock; `time_of_alert` is the earlier instant
an attentive driver could have reacted (mean 1.6 s before the event).

Window label rule (end-anchored 2 s windows, anchor = window end):

    positive video, 0 <= event - anchor <= horizon_s          -> 1  (event imminent)
    positive video, event - anchor > negative_gap_s           -> 0  (event far away)
    positive video, horizon_s < event - anchor <= negative_gap_s
                                                              -> skipped (ambiguous band)
    positive video, anchor > event                            -> skipped (event already visible)
    negative video, every anchor                              -> 0

`horizon_s` defaults to 1.5 s, the longest time-to-accident the challenge test
set evaluates (0.5 / 1.0 / 1.5 s). `event_column="time_of_alert"` labels
relative to the alert instant instead.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .manifest import CLIP_FPS, CLIP_FRAMES, CLIP_PX, sample_window_indices, write_clip_mp4

HF_REPO = "nexar-ai/nexar_collision_prediction"


def select_videos(meta, limit: Optional[int] = None):
    """The first `limit` videos of a metadata frame, half positive and half negative (positives get the odd one), in
    metadata order; all of them without a limit. The same subset for the download and the window build."""
    import pandas as pd
    if not limit:
        return meta
    pos, neg = meta[meta["label"] == 1], meta[meta["label"] == 0]
    return pd.concat([pos.iloc[: (limit + 1) // 2], neg.iloc[: limit // 2]], ignore_index=True)


def download_nexar_collision(root: str, splits: tuple = ("train",), limit: Optional[int] = None) -> str:
    """Fetch the videos + metadata of the given splits into `root` (about 1,500 clips, 25.5 GB, for train). With
    `limit`, the two metadata.csv files first and then only the `limit` videos `select_videos` picks per split."""
    from huggingface_hub import snapshot_download
    extra = ["README.md", "LICENSE"]
    if not limit:
        snapshot_download(HF_REPO, repo_type="dataset", local_dir=root, allow_patterns=[f"{s}/*" for s in splits] + extra)
        return root
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=root,
                      allow_patterns=[f"{s}/{sub}/metadata.csv" for s in splits for sub in ("positive", "negative")] + extra)
    videos = [os.path.relpath(p, root) for s in splits for p in select_videos(load_nexar_metadata(root, s), limit)["path"]]
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=root, allow_patterns=videos)
    return root


def load_nexar_metadata(root: str, split: str = "train"):
    """One DataFrame over positive + negative videos: file_name, label, time_of_event, time_of_alert, path."""
    import pandas as pd
    frames = []
    for label, sub in ((1, "positive"), (0, "negative")):
        d = os.path.join(root, split, sub)
        df = pd.read_csv(os.path.join(d, "metadata.csv"))
        df["label"] = label
        df["path"] = [os.path.join(d, f) for f in df["file_name"]]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def label_window(anchor_s: float, event_s: Optional[float], horizon_s: float, negative_gap_s: float) -> Optional[int]:
    """The rule from the module docstring; None = skip the window."""
    if event_s is None or not np.isfinite(event_s):
        return 0
    lead = event_s - anchor_s
    if lead < 0:
        return None
    if lead <= horizon_s:
        return 1
    if lead > negative_gap_s:
        return 0
    return None


@dataclass
class NexarRiskBuildResult:
    windows_csv: str
    clips_dir: str
    n_windows: int
    n_positive: int
    n_videos: int


def _decode_resized(path: str, size: int = CLIP_PX):
    """Decode a whole video once, squashing each frame to size x size (INTER_AREA); returns (frames, fps)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def build_nexar_risk_windows(root: str, out_dir: str, horizon_s: float = 1.5, negative_gap_s: float = 5.0,
                             stride_s: float = 0.5, first_anchor_s: float = 2.0, negative_stride_s: float = 1.0,
                             event_column: str = "time_of_event", limit: Optional[int] = None,
                             log_every: int = 50) -> NexarRiskBuildResult:
    """Cut labelled 16x256x256 windows and write out_dir/windows.csv (wid, target, src, anchor_s, event_s).
    wid = {pos|neg}_{video stem}_win{k:03d}; src (the group-split unit) is the video: {pos|neg}_{stem}."""
    import pandas as pd
    meta = select_videos(load_nexar_metadata(root), limit)
    clips_dir = os.path.join(out_dir, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    rows = []
    for vi, r in enumerate(meta.itertuples(index=False)):
        frames, fps = _decode_resized(r.path)
        if len(frames) < CLIP_FRAMES:
            continue
        dur = len(frames) / fps
        event = float(getattr(r, event_column)) if r.label == 1 else None
        stride = stride_s if r.label == 1 else negative_stride_s
        stem = ("pos_" if r.label == 1 else "neg_") + os.path.splitext(r.file_name)[0]   # file names may repeat across folders
        k = 0
        anchor = first_anchor_s
        while anchor <= dur:
            label = label_window(anchor, event, horizon_s, negative_gap_s)
            if label is not None:
                idx = sample_window_indices(anchor, fps)
                if idx[0] >= 0 and idx[-1] < len(frames):
                    wid = f"{stem}_win{k:03d}"
                    write_clip_mp4([frames[i] for i in idx], os.path.join(clips_dir, f"{wid}.mp4"), CLIP_FPS)
                    rows.append({"wid": wid, "target": label, "src": stem, "anchor_s": round(anchor, 3),
                                 "event_s": event if event is not None else float("nan"),
                                 "video_label": int(r.label)})
            anchor += stride
            k += 1
        if (vi + 1) % log_every == 0:
            print(f"[nexar-risk] {vi + 1}/{len(meta)} videos, {len(rows)} windows", flush=True)
    df = pd.DataFrame(rows)
    csv = os.path.join(out_dir, "windows.csv")
    df.to_csv(csv, index=False)
    return NexarRiskBuildResult(csv, clips_dir, len(df), int(df["target"].sum()) if len(df) else 0, len(meta))


__all__ = ["HF_REPO", "download_nexar_collision", "load_nexar_metadata", "label_window",
           "build_nexar_risk_windows", "NexarRiskBuildResult"]
