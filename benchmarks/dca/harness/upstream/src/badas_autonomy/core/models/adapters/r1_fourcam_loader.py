"""Four-camera Waymo loader for the Alpamayo-R1 adapter (#104).

Feeds R1 all four of its camera slots from the ``waymo_perception_val_4cam_v1``
layout cut by ``scripts/waymo_4cam_cutter.py``:

    data_root/
    ├── manifest.parquet     # uuid, window_idx, frame_paths, present/future_pose_ego
    └── frames/{uuid}/{slot}_{k}.jpg   # 4 slots x 4 frames, 320x576, q95

Slot mapping (#104 decision 1, upstream camera_name_to_index):

    cross_left  (idx 0) <- Waymo FRONT_LEFT
    front_wide  (idx 1) <- Waymo FRONT
    cross_right (idx 2) <- Waymo FRONT_RIGHT
    front_tele  (idx 6) <- central-30 deg crop of Waymo FRONT

Returns the exact ``load_physical_aiavdataset`` dict contract documented in
``v3_window_loader.py``. Unlike the V3 clip path, frames here carry TRUE
0.1 s timing — frame k sits at t0 - (num_frames-1-k) * 0.1 s, the last frame
AT t0 — so the reported timestamps are exact, not the 0.125 s-stride
approximation the 1-cam row carries.

This is a sibling of ``V3WindowLoader``, deliberately NOT a mode of it
(#104 decision 5): the two formats share only the pose math, imported from
``v3_window_loader.rebase_window_poses_to_t0``.

Split discipline: the manifest IS the split (declared in the eval set's
split_policy.yaml per AGENTS.md rule 1); no filtering here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from badas_autonomy.core.models.adapters.v3_window_loader import (
    rebase_window_poses_to_t0,
)

# (slot file-name, upstream camera index), in upstream sorted order.
SLOTS = (("cross_left", 0), ("front_wide", 1), ("cross_right", 2), ("front_tele", 6))
# Alpamayo-2 Super's validated trajectory profile (#431): camera IDs
# [0, 1, 2, 3, 5, 6] in upstream CAMERA_NAMES_TO_INDICES order. Rendered by
# rigs/alpamayo2_super_rig.json into its own store; R1/1.5 never read it.
SIX_SLOTS = (("cross_left", 0), ("front_wide", 1), ("cross_right", 2),
             ("rear_left", 3), ("rear_right", 5), ("front_tele", 6))
SLOT_SETS = {
    1: (SLOTS[1],),
    2: (SLOTS[1], SLOTS[3]),
    4: SLOTS,
    6: SIX_SLOTS,
}

_N_HISTORY = 16
_N_FUTURE = 64
_DT_S = 0.1
_FRAME_DT_S = 0.1           # true R1-native stride (#104 decision 4)
_NUM_FRAMES = 4
_FRAME_H, _FRAME_W = 320, 576


class R1FourCamLoader:
    """Callable ``loader(uuid) -> dict`` over a 4-cam eval set's manifest+frames.

    Parameters
    ----------
    data_root : str
        Directory holding ``manifest.parquet`` and ``frames/``
        (e.g. ``/mnt/data/waymo_perception_val_4cam_v1``).
    """

    def __init__(self, data_root: str, n_cameras: int = 4):
        if n_cameras not in SLOT_SETS:
            raise ValueError(f"n_cameras {n_cameras}; use one of {sorted(SLOT_SETS)}")
        self.root = Path(data_root)
        self.slots = SLOT_SETS[n_cameras]
        manifest = self.root / "manifest.parquet"
        if not manifest.exists():
            raise FileNotFoundError(f"no manifest.parquet under {data_root}")
        import pyarrow.parquet as pq
        cols = ["uuid", "frame_paths", "present_pose_ego", "future_pose_ego"]
        t = pq.read_table(manifest, columns=cols)
        self._rows = {
            u: (fp, p, f) for u, fp, p, f in zip(
                t["uuid"].to_pylist(), t["frame_paths"].to_pylist(),
                t["present_pose_ego"].to_pylist(), t["future_pose_ego"].to_pylist())
        }

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, uuid: str) -> bool:
        return uuid in self._rows

    def uuids(self) -> list[str]:
        return sorted(self._rows)

    def _read_frame(self, rel_path: str) -> np.ndarray:
        try:
            import cv2
        except ImportError as e:
            raise ImportError(
                "cv2 is required to decode frame JPEGs. In the alpamayo venv: "
                "`uv add opencv-python-headless --project third_party/alpamayo`"
            ) from e
        img = cv2.imread(str(self.root / rel_path))
        if img is None:
            raise FileNotFoundError(f"unreadable frame {self.root / rel_path}")
        if img.shape[:2] != (_FRAME_H, _FRAME_W):
            raise ValueError(f"{rel_path}: shape {img.shape[:2]}, "
                             f"expected {(_FRAME_H, _FRAME_W)}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __call__(self, uuid: str) -> dict:
        if uuid not in self._rows:
            raise KeyError(f"uuid {uuid!r} not in {self.root / 'manifest.parquet'}")
        frame_paths, present, future = self._rows[uuid]

        present = np.asarray(present, dtype=np.float64)   # (20, 7) window-start frame
        future = np.asarray(future, dtype=np.float64)     # (64, 7)
        if present.shape[0] < _N_HISTORY or future.shape[0] != _N_FUTURE:
            raise ValueError(f"{uuid}: pose shapes {present.shape}/{future.shape}, "
                             f"expected (>= {_N_HISTORY}, 7)/({_N_FUTURE}, 7)")
        hist_xyz, hist_rot, fut_xyz, fut_rot = rebase_window_poses_to_t0(
            present, future)

        # Slot-major manifest order: [cross_left, front_wide, cross_right,
        # front_tele] x [k=0..3, oldest first]. Verified against the file
        # names so a reordered manifest fails loudly instead of feeding R1
        # the wrong slot.
        if len(frame_paths) != len(SLOTS) * _NUM_FRAMES:
            raise ValueError(f"{uuid}: {len(frame_paths)} frame paths, "
                             f"expected {len(SLOTS) * _NUM_FRAMES}")
        slot_frames = []
        for si, (slot, _) in enumerate(SLOTS):
            per_slot = []
            for k in range(_NUM_FRAMES):
                rel = frame_paths[si * _NUM_FRAMES + k]
                if Path(rel).name != f"{slot}_{k}.jpg":
                    raise ValueError(f"{uuid}: frame_paths[{si * _NUM_FRAMES + k}] "
                                     f"= {rel!r}, expected .../{slot}_{k}.jpg")
                if (slot, SLOTS[si][1]) in self.slots:
                    per_slot.append(self._read_frame(rel))
            if per_slot:
                slot_frames.append(np.stack(per_slot, axis=0))
        return build_r1_inputs(uuid, slot_frames, self.slots, present, hist_xyz,
                               hist_rot, fut_xyz, fut_rot)


def build_r1_inputs(uuid: str, slot_frames: list, slots, present: np.ndarray,
                    hist_xyz: np.ndarray, hist_rot: np.ndarray,
                    fut_xyz: np.ndarray, fut_rot: np.ndarray) -> dict:
    """Assemble the ``load_physical_aiavdataset`` dict R1 consumes.

    Split out of ``R1FourCamLoader.__call__`` so the ncap_bench commit-grid
    loader (#411) builds the identical contract rather than a near-copy of it.
    That loader reads its frames from one manifest and its poses from another
    -- the bench's -- which is why the pose arrays arrive already rebased
    instead of being derived here.
    """
    frames = np.stack(slot_frames, axis=0)            # (N, T, H, W, 3)
    n_frames = frames.shape[1]
    image_frames = torch.from_numpy(frames).permute(0, 1, 4, 2, 3).contiguous()  # (N,T,3,H,W)
    camera_indices = torch.tensor([i for _, i in slots], dtype=torch.int64)

    # True timing: frame k at t0 - (T-1-k) * 0.1 s, last frame AT t0.
    frame_offsets_s = -_FRAME_DT_S * np.arange(n_frames - 1, -1, -1)
    t0_us = round((present.shape[0] - 1) * _DT_S * 1e6)  # since window start
    abs_ts = torch.from_numpy(
        np.round(t0_us + frame_offsets_s * 1e6).astype(np.int64)
    ).unsqueeze(0).expand(len(slots), -1).contiguous()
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


__all__ = ["SLOTS", "SLOT_SETS", "R1FourCamLoader", "build_r1_inputs"]
