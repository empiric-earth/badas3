"""V3 windows from NVIDIA PhysicalAI-Autonomous-Vehicles (front wide camera + egomotion).

Dataset: https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles
Per 20 s clip (uuid) we use two features, shipped as per-chunk zips on the hub:

    camera/camera_front_wide_120fov/camera_front_wide_120fov.chunk_NNNN.zip
        {uuid}.camera_front_wide_120fov.mp4                  1920x1080, 30 fps, about 605 frames
        {uuid}.camera_front_wide_120fov.timestamps.parquet   one column `timestamp` (microseconds) per frame
    labels/egomotion/egomotion.chunk_NNNN.zip
        {uuid}.egomotion.parquet   timestamp (us), qx, qy, qz, qw, x, y, z   world poses at 10 Hz

Camera timestamps and egomotion timestamps share the clip clock (egomotion
starts at 0, the first camera frame sits about 0.04 s earlier). Quaternions are
xyzw. Poses are the rig pose in a world frame (x forward at t = 0, y left, z up).

Window builder (port of the cluster builders, gold-eval-644 t51 conventions):

    anchors      t0 = first_anchor_s + k * window_stride_s while t0 + 6.4 s <= last egomotion time
    poses        20 present at t0 + HIST_T (-1.9 .. 0) and 64 future at t0 + FUT_T (0.1 .. 6.4), linear
                 position / nearest quaternion, then expressed in the frame of the OLDEST present pose
    frames       the 16 camera frames nearest to t0 - (15 - k) / 8 s, squashed to 256x256 (INTER_AREA),
                 written as an 8 Hz mp4
    manifest     uuid, window_idx, mp4_path, present_pose_ego, future_pose_ego, anchor_time_s

Two on-disk layouts are recognised: per-uuid directories with front_wide.mp4 /
front_wide.timestamps.parquet / egomotion.parquet (extract_physicalai_744 output),
and flat directories of {uuid}.camera_front_wide_120fov.* + {uuid}.egomotion*.parquet.
"""
from __future__ import annotations

import glob
import os
import zipfile
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..targets import FUT_T, HIST_T, resample_poses, to_oldest_frame
from .manifest import CLIP_FPS, CLIP_FRAMES, CLIP_PX, write_clip_mp4, write_manifest

HF_REPO = "nvidia/PhysicalAI-Autonomous-Vehicles"
CAMERA = "camera_front_wide_120fov"
ZIPS = {"camera": f"camera/{CAMERA}/{CAMERA}.chunk_{{chunk:04d}}.zip",
        "egomotion": "labels/egomotion/egomotion.chunk_{chunk:04d}.zip"}


@dataclass
class PhysicalAIClip:
    uuid: str
    video: str
    timestamps: str
    egomotion: str


def find_clips(root: str) -> list:
    """Clips under `root` in either supported layout (see module docstring)."""
    clips = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "front_wide.mp4")):
            clips.append(PhysicalAIClip(os.path.basename(d), os.path.join(d, "front_wide.mp4"),
                                        os.path.join(d, "front_wide.timestamps.parquet"),
                                        os.path.join(d, "egomotion.parquet")))
    for v in sorted(glob.glob(os.path.join(root, f"*.{CAMERA}.mp4"))):
        uuid = os.path.basename(v).split(".")[0]
        ego = [p for p in (os.path.join(root, f"{uuid}.egomotion.offline.parquet"),
                           os.path.join(root, f"{uuid}.egomotion.parquet")) if os.path.exists(p)]
        if ego:
            clips.append(PhysicalAIClip(uuid, v, v.replace(".mp4", ".timestamps.parquet"), ego[0]))
    return clips


def download_physicalai_chunk(root: str, chunk: int, uuids: Optional[set] = None) -> int:
    """Download one chunk's front-wide camera + egomotion zips and extract them into per-uuid dirs."""
    from huggingface_hub import hf_hub_download
    n = 0
    for kind, pattern in ZIPS.items():
        zp = hf_hub_download(HF_REPO, pattern.format(chunk=chunk), repo_type="dataset")
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                uuid = name.split(".")[0]
                if uuids and uuid not in uuids:
                    continue
                if name.endswith(".mp4"):
                    out = "front_wide.mp4"
                elif name.endswith(".timestamps.parquet"):
                    out = "front_wide.timestamps.parquet"
                elif kind == "egomotion" and name.endswith(".parquet"):
                    out = "egomotion.parquet"
                else:
                    continue
                dst = os.path.join(root, uuid, out)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with open(dst, "wb") as f:
                        f.write(zf.read(name))
                    n += 1
    return n


def plan_anchors(ego_t_end: float, cam_t_end: float, window_stride_s: float, first_anchor_s: float) -> np.ndarray:
    """Anchor times: from first_anchor_s (>= 1.9 s of history) while the 6.4 s future is covered."""
    t0 = max(first_anchor_s, 1.9 + 0.05)
    last = min(ego_t_end - FUT_T[-1], cam_t_end)
    if last < t0:
        return np.zeros(0)
    return np.round(np.arange(t0, last + 1e-9, window_stride_s), 3)


def _decode_all_resized(path: str, size: int = CLIP_PX) -> list:
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def build_clip_windows(clip: PhysicalAIClip, clips_dir: str, window_stride_s: float = 1.0,
                       first_anchor_s: float = 2.0) -> list:
    """All V3 rows of one clip; writes the window mp4s under clips_dir."""
    import pandas as pd
    ego = pd.read_parquet(clip.egomotion)
    t_ego = ego["timestamp"].values.astype(np.float64) / 1e6
    xyz = ego[["x", "y", "z"]].values.astype(np.float64)
    quat = ego[["qx", "qy", "qz", "qw"]].values.astype(np.float64)
    t_cam = pd.read_parquet(clip.timestamps)["timestamp"].values.astype(np.float64) / 1e6
    frames = _decode_all_resized(clip.video)
    n = min(len(frames), len(t_cam))
    frames, t_cam = frames[:n], t_cam[:n]
    rows = []
    for w, t0 in enumerate(plan_anchors(t_ego[-1], t_cam[-1], window_stride_s, first_anchor_s)):
        want = t0 - (CLIP_FRAMES - 1 - np.arange(CLIP_FRAMES)) / CLIP_FPS
        idx = np.abs(t_cam[None, :] - want[:, None]).argmin(1)
        if t_cam[idx[0]] < t_ego[0] - 0.1:
            continue
        P = to_oldest_frame(resample_poses(t_ego, xyz, quat, t0 + np.concatenate([HIST_T, FUT_T])))
        name = f"{clip.uuid}_w{w:03d}.mp4"
        write_clip_mp4([frames[i] for i in idx], os.path.join(clips_dir, name), CLIP_FPS)
        rows.append({"uuid": clip.uuid, "window_idx": int(w), "mp4_path": name, "anchor_time_s": float(t0),
                     "present_pose_ego": P[:20], "future_pose_ego": P[20:]})
    return rows


def build_physicalai_windows(root: str, out_dir: str, window_stride_s: float = 1.0, first_anchor_s: float = 2.0,
                             limit: Optional[int] = None, log_every: int = 20) -> str:
    """Build out_dir/manifest.parquet + out_dir/clips for every clip found under root."""
    clips = find_clips(root)
    if limit:
        clips = clips[:limit]
    if not clips:
        raise FileNotFoundError(f"no PhysicalAI clips under {root}")
    clips_dir = os.path.join(out_dir, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    rows = []
    for i, c in enumerate(clips):
        try:
            rows += build_clip_windows(c, clips_dir, window_stride_s, first_anchor_s)
        except Exception as e:                              # one bad clip must not kill the build
            print(f"[physicalai] {c.uuid[:8]} failed: {type(e).__name__}: {e}", flush=True)
        if (i + 1) % log_every == 0:
            print(f"[physicalai] {i + 1}/{len(clips)} clips, {len(rows)} windows", flush=True)
    path = write_manifest(rows, os.path.join(out_dir, "manifest.parquet"))
    print(f"[physicalai] wrote {len(rows)} windows from {len(clips)} clips -> {path}", flush=True)
    return path


__all__ = ["HF_REPO", "CAMERA", "PhysicalAIClip", "find_clips", "download_physicalai_chunk", "plan_anchors",
           "build_clip_windows", "build_physicalai_windows"]
