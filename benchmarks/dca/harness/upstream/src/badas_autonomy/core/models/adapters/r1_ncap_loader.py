"""Alpamayo-R1 loader for ncap_bench_v3's sliding-commit grid (#411).

A sibling of :class:`R1FourCamLoader`, not a mode of it, for the same reason
#104 kept that one separate from ``V3WindowLoader``: the layout differs in the
two ways that matter.

**It is keyed by (uuid, commit step), not by uuid.** ``R1FourCamLoader`` keeps
the last window per uuid, which is right for an eval set with one window per
clip and wrong for a bench that scores 8,632 windows over 512 scenarios.

**Frames and poses come from different files, on purpose.** The render's own
manifest carries raw esmini world poses; the bench's window manifest carries
the same windows rebased to the scenario start. ``write_prediction_dump``
anchors the plan in whichever frame it is handed, so taking poses from the
render and scoring against the bench puts the plan ~52 m from where the scorer
looks -- which reads as a model that never crashes rather than one that never
brakes (#397 Defect 2). That failure is silent: every other check still passes.
So this loader takes two manifests and asserts they *disagree* about the poses
while *agreeing* about the commit instant.

Frames come from ``ncap_bench_render_r1_frames.py``:

    framestore_root/
    ├── manifests/alpamayo_r1/manifest.parquet
    └── frames/{uuid}/r1/{slot}/f_{NNNN}.jpg     # 576x320, q95

Frame files are shared between commit steps whose input timestamps coincide,
so the manifest names them by relative path rather than by a per-window
``{slot}_{k}.jpg`` convention.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from badas_autonomy.core.models.adapters.r1_fourcam_loader import (
    SLOT_SETS, build_r1_inputs,
)
from badas_autonomy.core.models.adapters.v3_window_loader import (
    rebase_window_poses_to_t0,
)

_N_HISTORY = 16
_N_FUTURE = 64
_FRAME_H, _FRAME_W = 320, 576
_POSE_ATOL = 1e-6

# What the bench's window manifest calls the commit instant. ncap_bench_v3's
# stage/manifest.parquet names it anchor_time_s; other manifests in this repo
# name it commit_time_s. Checked rather than assumed, because a cross-check
# that silently finds neither column is not a cross-check.
POSE_COMMIT_COLS = ("commit_time_s", "anchor_time_s")


class R1NcapCommitLoader:
    """Callable ``loader(uuid, window_idx) -> dict`` over one commit grid.

    Parameters
    ----------
    frames_manifest : str
        ``manifests/alpamayo_r1/manifest.parquet`` from the render pass.
    framestore_root : str
        Directory the manifest's ``frame_paths`` are relative to.
    poses_manifest : str
        The **bench's** own window manifest. Never the render's.
    n_cameras : int
        4 (native), or 1/2 for the documented subsets.
    """

    def __init__(self, frames_manifest: str, framestore_root: str,
                 poses_manifest: str, n_cameras: int = 4):
        if n_cameras not in SLOT_SETS:
            raise ValueError(f"n_cameras {n_cameras}; use one of {sorted(SLOT_SETS)}")
        if Path(frames_manifest).resolve() == Path(poses_manifest).resolve():
            raise ValueError(
                "poses_manifest is the same file as frames_manifest. The render's "
                "manifest carries raw esmini world poses; the bench's window manifest "
                "is rebased. Anchoring in one and scoring in the other scored a "
                "never-braking model as a never-crashing one (#397). Pass the bench's.")
        self.root = Path(framestore_root)
        self.slots = SLOT_SETS[n_cameras]
        self._frames = self._read(frames_manifest,
                                  ["frame_paths", "slots", "n_timestamps",
                                   "commit_time_s", "present_pose_ego"])
        self._poses = self._read(poses_manifest,
                                 ["uuid", "present_pose_ego", "future_pose_ego",
                                  *POSE_COMMIT_COLS])

    @staticmethod
    def _read(path: str, cols: list[str]) -> dict:
        import pyarrow.parquet as pq
        t = pq.read_table(path)
        names = set(t.column_names)
        key_uuid = "source_uuid" if "source_uuid" in names else "uuid"
        have = [c for c in cols if c in names]
        rows = {}
        uuids = t[key_uuid].to_pylist()
        widx = [int(w) for w in t["window_idx"].to_pylist()]
        cols_py = {c: t[c].to_pylist() for c in have}
        for i, key in enumerate(zip(uuids, widx)):
            if key in rows:
                raise ValueError(f"{path}: duplicate rows for window {key}")
            rows[key] = {c: cols_py[c][i] for c in have}
        return rows

    def __len__(self) -> int:
        return len(self._frames)

    def __contains__(self, key) -> bool:
        return tuple(key) in self._frames

    def windows(self) -> list[tuple[str, int]]:
        return sorted(self._frames)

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

    def commit_time(self, uuid: str, window_idx: int) -> float:
        """The instant this window commits at, agreed by both manifests."""
        key = (uuid, int(window_idx))
        frow, prow = self._frames[key], self._poses[key]
        t_frames = float(frow["commit_time_s"])
        for col in POSE_COMMIT_COLS:
            t_poses = prow.get(col)
            if t_poses is not None and not np.isnan(float(t_poses)):
                if abs(t_frames - float(t_poses)) > 1e-6:
                    raise AssertionError(
                        f"{uuid} {window_idx:03d}: frames are for commit_time "
                        f"{t_frames}, poses ({col}) for {float(t_poses)} -- they "
                        f"describe different moments")
                return t_frames
        raise AssertionError(
            f"{uuid} {window_idx:03d}: the pose manifest carries none of "
            f"{POSE_COMMIT_COLS}, so frames and poses cannot be checked for the "
            f"same instant. Two manifests that cannot be cross-checked are the "
            f"setup #397 lost a pilot to; add the column rather than skip it.")

    def tagged_uuid(self, uuid: str, window_idx: int) -> str:
        """The bench manifest's own row id, which the prediction dump keys on."""
        return str(self._poses[(uuid, int(window_idx))]["uuid"])

    def __call__(self, uuid: str, window_idx: int) -> dict:
        key = (uuid, int(window_idx))
        if key not in self._frames:
            raise KeyError(f"{key} has no rendered frames")
        if key not in self._poses:
            raise KeyError(f"{key} is not in the bench's pose manifest")
        frow, prow = self._frames[key], self._poses[key]
        self.commit_time(uuid, window_idx)

        present = np.stack(prow["present_pose_ego"]).astype(np.float64).reshape(-1, 7)
        future = np.stack(prow["future_pose_ego"]).astype(np.float64).reshape(-1, 7)
        if present.shape[0] < _N_HISTORY or future.shape[0] != _N_FUTURE:
            raise ValueError(f"{key}: pose shapes {present.shape}/{future.shape}, "
                             f"expected (>= {_N_HISTORY}, 7)/({_N_FUTURE}, 7)")

        # The two manifests must NOT agree about the poses: they describe the
        # same window in different frames. Identical poses mean the render's
        # own manifest was handed in as the bench's under another path.
        # Compared rather than assumed, so this holds whatever frame the bench
        # manifest is in.
        f_present = frow.get("present_pose_ego")
        if f_present is not None:
            f_present = np.stack(f_present).astype(np.float64).reshape(-1, 7)
            if (f_present.shape == present.shape
                    and np.allclose(f_present, present, atol=_POSE_ATOL)):
                raise AssertionError(
                    f"{key}: the pose manifest's poses are identical to the render "
                    f"manifest's, so the plan would be anchored in the render's frame "
                    f"and scored in the bench's. Pass the bench's own manifest (#397).")

        hist_xyz, hist_rot, fut_xyz, fut_rot = rebase_window_poses_to_t0(
            present, future, n_history=_N_HISTORY)

        slots = list(frow["slots"])
        n_ts = int(frow["n_timestamps"])
        paths = list(frow["frame_paths"])
        if len(paths) != len(slots) * n_ts:
            raise ValueError(f"{key}: {len(paths)} frame paths, expected "
                             f"{len(slots)} slots x {n_ts} timestamps")
        wanted = {name for name, _ in self.slots}
        slot_frames, kept = [], []
        for si, slot in enumerate(slots):
            if slot not in wanted:
                continue
            kept.append(slot)
            per_slot = []
            for k in range(n_ts):
                rel = paths[si * n_ts + k]
                # The render writes r1/<slot>/f_<NNNN>.jpg, so the parent
                # directory carries the slot. A reordered manifest fails here
                # instead of feeding R1 the wrong camera.
                if Path(rel).parent.name != slot:
                    raise ValueError(f"{key}: frame_paths[{si * n_ts + k}] = {rel!r} "
                                     f"is not under a {slot!r} directory")
                per_slot.append(self._read_frame(rel))
            slot_frames.append(np.stack(per_slot, axis=0))
        # build_r1_inputs pairs slot_frames[i] with self.slots[i]'s upstream
        # camera index, so the kept manifest order must BE that order -- not
        # merely the same set. A mismatch would hand R1 the right pixels under
        # the wrong camera index, which nothing downstream would catch.
        if kept != [s for s, _ in self.slots]:
            raise ValueError(f"{key}: manifest slots {slots} filter to {kept}, "
                             f"expected {[s for s, _ in self.slots]} in that order")

        data = build_r1_inputs(self.tagged_uuid(uuid, window_idx), slot_frames,
                               self.slots, present, hist_xyz, hist_rot,
                               fut_xyz, fut_rot)
        data["source_uuid"] = uuid
        data["window_idx"] = int(window_idx)
        data["commit_time_s"] = self.commit_time(uuid, window_idx)
        return data


__all__ = ["R1NcapCommitLoader"]
