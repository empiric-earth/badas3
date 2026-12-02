"""Badas-window loader for the Alpamayo-R1 adapter (#76).

Feeds R1 from OUR eval-set layout (manifest.parquet + clips/{uuid}.mp4, the
V3Dataset window format cut by scripts/waymo_perception_cutter.py and the
full_run_v1 converter) instead of NVIDIA's ``load_physical_aiavdataset``.
Returns the exact dict contract of upstream (verified against
NVlabs/alpamayo ``src/alpamayo_r1/load_physical_aiavdataset.py`` @ 2c5e321):

    image_frames        (N_cameras, num_frames, 3, H, W)  uint8
    camera_indices      (N_cameras,)                      int64
    ego_history_xyz     (1, 1, 16, 3)   float32, t0 frame
    ego_history_rot     (1, 1, 16, 3, 3) float32, t0 frame
    ego_future_xyz      (1, 1, 64, 3)   float32, t0 frame
    ego_future_rot      (1, 1, 64, 3, 3) float32, t0 frame
    relative_timestamps / absolute_timestamps  (N_cameras, num_frames)
    t0_us, clip_id

Ticket #76 decisions, resolved here:

* **Camera fill** — R1 was trained on 4 cameras; we have front only.
  ``camera_fill="front-only"`` (default) feeds 1 camera x 4 frames (the chat
  template accepts any N images); ``"replicate"`` copies the front view into
  all four slots [cross_left, front_wide, cross_right, front_tele]. The
  chunk-99 single-camera control run (work item 2) must use the same fill.
* **Resolution** — frames are fed 256x256 as-is. Our clips are already a
  direct squish per the training clip contract; any un-squish/letterbox would
  fabricate pixels, and the VLM processor handles arbitrary input sizes. The
  degraded-path control makes this choice interpretable.
* **History 20 -> 16** — the present poses are a uniform 10 Hz grid ending at
  t0, exactly R1's spacing, so we take the LAST 16 (no resampling).
  Rotation: manifest quats are [qx,qy,qz,qw] (scalar-last, scipy convention);
  everything is rebased from the window-start frame to the t0 frame the same
  way upstream does (R_t0^-1 @ (x - x_t0), R_t0^-1 * R_i).
* **Frame timing** — R1 samples images at [t0-0.3, -0.2, -0.1, 0] s; our
  clips are 16 frames @ 8 fps, so we take the last ``num_frames`` clip
  frames (0.125 s stride vs R1's 0.1 s). The reported timestamps assume the
  NVIDIA/Waymo anchor (last frame at t0-0.125 s); full_run_v1 clips anchor
  at w+1.9 (last frame ~t0-0.025 s), so timestamps are ~0.1 s off there —
  harmless, since the sampling call consumes only tokenized images + ego
  history and the timing enters the model only through image content.

Split discipline: this loader takes whatever manifest it is pointed at and
applies no filtering — the manifest IS the split (declared in the eval set's
split_policy.yaml per AGENTS.md rule 1). The runner asserts the expected
window count.

Dependency note: runs inside the third_party/alpamayo venv, which lacks a
video decoder — ``uv add opencv-python-headless --project third_party/alpamayo``
(pyarrow arrives via physical_ai_av).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

# Upstream camera_name_to_index (load_physical_aiavdataset.py); the default
# 4-camera set arrives sorted as [cross_left=0, front_wide=1, cross_right=2,
# front_tele=6]. Our single real view stands in for front_wide.
_FRONT_WIDE_IDX = 1
_REPLICATE_INDICES = (0, 1, 2, 6)

_N_HISTORY = 16
_N_FUTURE = 64
_DT_S = 0.1
_CLIP_DT_S = 0.125          # 16 frames @ 8 fps (training clip contract)
_CLIP_LAST_OFFSET_S = 0.125  # last clip frame sits at t0 - 0.125 s


def rebase_window_poses_to_t0(
    present: np.ndarray, future: np.ndarray, n_history: int = _N_HISTORY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Manifest poses (window-start frame) -> R1's t0-frame history/future.

    ``present`` (>=n_history, 7) / ``future`` (64, 7) rows are [x,y,z,qx,qy,qz,qw]
    (scalar-last). Takes the LAST ``n_history`` present rows (a uniform 10 Hz
    grid ending at t0 — exactly R1's spacing) and rebases everything to the t0
    frame mirroring upstream: xyz_local = R_t0^-1 @ (xyz - xyz_t0);
    rot_local = R_t0^-1 * R_i. Returns float64
    (hist_xyz (n,3), hist_rot (n,3,3), fut_xyz (64,3), fut_rot (64,3,3)).
    """
    import scipy.spatial.transform as spt

    history = present[-n_history:]
    t0_xyz = history[-1, :3].copy()
    t0_rot_inv = spt.Rotation.from_quat(history[-1, 3:7]).inv()

    hist_xyz = t0_rot_inv.apply(history[:, :3] - t0_xyz)
    fut_xyz = t0_rot_inv.apply(future[:, :3] - t0_xyz)
    hist_rot = (t0_rot_inv * spt.Rotation.from_quat(history[:, 3:7])).as_matrix()
    fut_rot = (t0_rot_inv * spt.Rotation.from_quat(future[:, 3:7])).as_matrix()
    return hist_xyz, hist_rot, fut_xyz, fut_rot


def _read_clip_frames(mp4_path: Path, n_last: int) -> np.ndarray:
    """Decode the last ``n_last`` frames of a clip mp4 -> (n_last, H, W, 3) RGB uint8."""
    try:
        import cv2
    except ImportError as e:
        raise ImportError(
            "cv2 is required to decode clip mp4s. In the alpamayo venv: "
            "`uv add opencv-python-headless --project third_party/alpamayo`"
        ) from e
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < n_last:
        raise ValueError(f"{mp4_path}: decoded {len(frames)} frames, need >= {n_last}")
    return np.stack(frames[-n_last:], axis=0)


class V3WindowLoader:
    """Callable ``loader(uuid) -> dict`` over one eval set's manifest+clips.

    Parameters
    ----------
    data_root : str
        Directory holding ``manifest.parquet`` and ``clips/``
        (e.g. ``/mnt/data/waymo_perception_val_v1`` or the full_run_v1 root).
    camera_fill : "front-only" | "replicate"
        How to populate R1's 4 camera slots from our single front view.
    num_frames : int
        Frames per camera slot (upstream default 4).
    """

    def __init__(self, data_root: str, camera_fill: str = "front-only",
                 num_frames: int = 4):
        if camera_fill not in ("front-only", "replicate"):
            raise ValueError(f"camera_fill {camera_fill!r}; use 'front-only' | 'replicate'")
        self.root = Path(data_root)
        self.camera_fill = camera_fill
        self.num_frames = num_frames

        manifest = self.root / "manifest.parquet"
        if not manifest.exists():
            raise FileNotFoundError(f"no manifest.parquet under {data_root}")
        import pyarrow.parquet as pq
        cols = ["uuid", "mp4_path", "present_pose_ego", "future_pose_ego"]
        t = pq.read_table(manifest, columns=cols)
        self._rows = {
            u: (m, p, f) for u, m, p, f in zip(
                t["uuid"].to_pylist(), t["mp4_path"].to_pylist(),
                t["present_pose_ego"].to_pylist(), t["future_pose_ego"].to_pylist())
        }

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, uuid: str) -> bool:
        return uuid in self._rows

    def uuids(self) -> list[str]:
        return sorted(self._rows)

    def __call__(self, uuid: str) -> dict:
        if uuid not in self._rows:
            raise KeyError(f"uuid {uuid!r} not in {self.root / 'manifest.parquet'}")
        mp4_rel, present, future = self._rows[uuid]

        present = np.asarray(present, dtype=np.float64)   # (20, 7) window-start frame
        future = np.asarray(future, dtype=np.float64)     # (64, 7)
        if present.shape[0] < _N_HISTORY or future.shape[0] != _N_FUTURE:
            raise ValueError(f"{uuid}: pose shapes {present.shape}/{future.shape}, "
                             f"expected (>= {_N_HISTORY}, 7)/({_N_FUTURE}, 7)")

        hist_xyz, hist_rot, fut_xyz, fut_rot = rebase_window_poses_to_t0(
            present, future)

        frames = _read_clip_frames(self.root / mp4_rel, self.num_frames)
        frames_t = torch.from_numpy(frames).permute(0, 3, 1, 2)  # (T, 3, H, W) uint8

        if self.camera_fill == "front-only":
            image_frames = frames_t.unsqueeze(0)                       # (1, T, 3, H, W)
            camera_indices = torch.tensor([_FRONT_WIDE_IDX], dtype=torch.int64)
        else:
            image_frames = frames_t.unsqueeze(0).expand(
                len(_REPLICATE_INDICES), -1, -1, -1, -1).contiguous()  # (4, T, 3, H, W)
            camera_indices = torch.tensor(_REPLICATE_INDICES, dtype=torch.int64)

        # Honest clip-frame timing: last frame at t0 - 0.125 s, 0.125 s stride.
        frame_offsets_s = -_CLIP_LAST_OFFSET_S - _CLIP_DT_S * np.arange(
            self.num_frames - 1, -1, -1)
        t0_us = int(round((present.shape[0] - 1) * _DT_S * 1e6))  # since window start
        abs_ts = torch.from_numpy(
            (t0_us + frame_offsets_s * 1e6).astype(np.int64)
        ).unsqueeze(0).expand(image_frames.shape[0], -1).contiguous()
        rel_ts = (abs_ts - abs_ts.min()).float() * 1e-6

        def _bt(x):  # (T, ...) float64 -> (1, 1, T, ...) float32 tensor
            return torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0)

        return {
            "image_frames": image_frames,
            "camera_indices": camera_indices,
            "ego_history_xyz": _bt(hist_xyz),
            "ego_history_rot": _bt(hist_rot),
            "ego_future_xyz": _bt(fut_xyz),
            "ego_future_rot": _bt(fut_rot),
            "relative_timestamps": rel_ts,
            "absolute_timestamps": abs_ts,
            "t0_us": t0_us,
            "clip_id": uuid,
        }


__all__ = ["V3WindowLoader", "rebase_window_poses_to_t0"]
