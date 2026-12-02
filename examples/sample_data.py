"""A PhysicalAI-AV clip for the example notebooks: frames, timestamps and ego-motion.

The clip is not shipped. Accept the NVIDIA Autonomous Vehicle Dataset License Agreement on the HF page of
`nvidia/PhysicalAI-Autonomous-Vehicles` with your account, then

    python examples/sample_data.py --fetch

reads one clip (the first of chunk99-eval-100, at the revision the benchmark pins) out of the dataset's zips by range
requests, about 15 MB, into `examples/data/physicalai_sample/`; `require_sample()` lists the files. The folder is
git-ignored.

Notebook 01 builds these helpers step by step; notebooks 02 and 03 import them from here so
their code stays about the model. Everything is expressed in the model's frame: x forward,
y left, metres, on a 0.1 s grid.

    clip = SampleClip.load()                  # decodes examples/data/physicalai_sample/front_wide.mp4
    frames = clip.window(8.0)                 # 16 RGB frames at 8 Hz ending at t = 8.0 s
    clip.gt_future(8.0)                       # (64, 2) ground-truth future, t0 + 0.1 .. t0 + 6.4 s
    clip.gt_past(8.0)                         # (20, 2) ground-truth past, t0 - 1.9 .. t0
    clip.gt_speed(8.0)                        # m/s at t0, finite difference over 0.1 s
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(HERE, "data", "physicalai_sample")
SAMPLE_FILES = ("front_wide.mp4", "frame_timestamps.parquet", "egomotion.parquet", "README.json")
MODEL_FPS = 8.0          # the model consumes 16 frames at 8 Hz
NUM_FRAMES = 16
DT = 0.1                 # every model output grid is 10 Hz


def require_sample(root: str = SAMPLE_DIR) -> str:
    """Return the sample folder, or raise with what to put in it if the clip is not there."""
    missing = [f for f in SAMPLE_FILES if not os.path.exists(os.path.join(root, f))]
    if missing:
        raise FileNotFoundError(
            f"{root} is missing {', '.join(missing)}. The NVIDIA clip is not shipped with this repository: accept the "
            "licence of the gated HF dataset nvidia/PhysicalAI-Autonomous-Vehicles with your account and run "
            "`python examples/sample_data.py --fetch`, or put one clip there by hand: its front_wide camera video as "
            "front_wide.mp4, its frame timestamps as "
            "frame_timestamps.parquet (column `timestamp`, microseconds), its egomotion label as egomotion.parquet "
            "(timestamp, x, y, qz, qw), and a README.json whose `source` reads 'clip <uuid>, ...'.")
    return root


@dataclass
class SampleClip:
    frames: np.ndarray        # (N, H, W, 3) uint8 RGB, decoded once
    frame_t: np.ndarray       # (N,) capture time of each frame, seconds
    ego_t: np.ndarray         # (M,) ego-motion timestamps, seconds, same clock as frame_t
    ego_xy: np.ndarray        # (M, 2) ego position in the world frame, metres
    ego_yaw: np.ndarray       # (M,) unwrapped heading, radians, counter-clockwise positive

    @classmethod
    def load(cls, root: str = SAMPLE_DIR) -> "SampleClip":
        require_sample(root)
        frame_t = pd.read_parquet(os.path.join(root, "frame_timestamps.parquet"))["timestamp"].to_numpy() / 1e6
        cap = cv2.VideoCapture(os.path.join(root, "front_wide.mp4"))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = np.empty((len(frame_t), h, w, 3), np.uint8)    # filled in place: 3.5 GB, never held twice
        n = 0
        while n < len(frames):
            ok, bgr = cap.read()
            if not ok:
                break
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=frames[n])
            n += 1
        cap.release()
        ego = pd.read_parquet(os.path.join(root, "egomotion.parquet"))
        yaw = np.unwrap(2.0 * np.arctan2(ego["qz"].to_numpy(), ego["qw"].to_numpy()))   # yaw from the quaternion
        return cls(frames[:n], frame_t[:n], ego["timestamp"].to_numpy() / 1e6,
                   ego[["x", "y"]].to_numpy(), yaw)

    # ------------------------------------------------------------------ video windows
    @property
    def duration(self) -> float:
        return float(self.ego_t[-1])

    def window_indices(self, t0: float) -> np.ndarray:
        """Indices of the 16 frames closest to t0 - 15/8 s ... t0 (end-anchored, newest last)."""
        want = t0 - np.arange(NUM_FRAMES - 1, -1, -1) / MODEL_FPS
        return np.abs(self.frame_t[None, :] - want[:, None]).argmin(1)

    def window(self, t0: float) -> np.ndarray:
        """(16, H, W, 3) uint8 RGB frames for the 2 s window ending at t0."""
        return self.frames[self.window_indices(t0)]

    # ------------------------------------------------------------------ ground truth
    def pose_at(self, t):
        """World-frame (x, y, yaw) interpolated at time(s) t."""
        t = np.asarray(t, dtype=np.float64)
        return (np.interp(t, self.ego_t, self.ego_xy[:, 0]), np.interp(t, self.ego_t, self.ego_xy[:, 1]),
                np.interp(t, self.ego_t, self.ego_yaw))

    def positions_in_frame(self, t, t0: float) -> np.ndarray:
        """Ego positions at time(s) t expressed in the ego frame at t0: x forward, y left."""
        x, y, _ = self.pose_at(t)
        x0, y0, yaw0 = self.pose_at(t0)
        c, s = np.cos(-yaw0), np.sin(-yaw0)
        return np.stack([c * (x - x0) - s * (y - y0), s * (x - x0) + c * (y - y0)], -1)

    def gt_future(self, t0: float, horizon_steps: int = 64) -> np.ndarray:
        """(n, 2) positions at t0 + 0.1 .. t0 + 6.4 s in the frame at t0; shorter near the end of the clip."""
        t = t0 + np.arange(1, horizon_steps + 1) * DT
        return self.positions_in_frame(t[t <= self.duration + 1e-9], t0)

    def gt_past(self, t0: float, steps: int = 19) -> np.ndarray:
        """(20, 2) positions at t0 - 1.9 .. t0 in the frame at t0; row 19 is the origin."""
        return self.positions_in_frame(t0 + np.arange(-steps, 1) * DT, t0)

    def gt_speed(self, t0: float) -> float:
        """Ground-truth speed at t0: distance covered over 0.1 s (the step before t0 at the very end of the clip)."""
        t1 = min(t0 + DT, self.duration)
        p = self.positions_in_frame(np.array([t1 - DT, t1]), t0)
        return float(np.linalg.norm(p[1] - p[0]) / DT)

    def gt_track(self, times: np.ndarray) -> np.ndarray:
        """(n, 2) positions at `times` in the frame of the pose at times[0] (the stitcher's frame)."""
        return self.positions_in_frame(np.asarray(times), float(times[0]))


def displacement_errors(pred_xy: np.ndarray, gt_xy: np.ndarray, horizons_s=(3.0, 6.4)) -> dict:
    """Euclidean error of one predicted future (T, 2) against the ground truth at the given horizons."""
    n = min(len(pred_xy), len(gt_xy))
    err = np.linalg.norm(pred_xy[:n] - gt_xy[:n], axis=-1)
    out = {}
    for h in horizons_s:
        i = int(round(h / DT)) - 1
        out[f"DE@{h:g}s [m]"] = float(err[i]) if i < n else float("nan")
    return out


# the first clip of chunk99-eval-100 (badas3/eval/datasets/ids/chunk99-eval-100.ids.parquet), at the pinned revision
SAMPLE_UUID = "264d5f84-bd90-4666-88f0-f96bc6254051"
REVISION = "33f9bf447ed3bcb7d545ce13f4226f824214fafb"
CAMERA_ZIP = "camera/camera_front_wide_120fov/camera_front_wide_120fov.chunk_0099.zip"
EGO_ZIP = "labels/egomotion.offline/egomotion.offline.chunk_0099.zip"


def fetch_sample(root: str = SAMPLE_DIR, uuid: str = SAMPLE_UUID) -> str:
    """Read one clip's video, frame timestamps and egomotion out of the dataset's zips (range requests, about 15 MB;
    zipfile checks each member's CRC) into `root`, with the README.json the notebooks read the uuid from."""
    import json
    import zipfile
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    base = f"datasets/nvidia/PhysicalAI-Autonomous-Vehicles@{REVISION}"
    want = {CAMERA_ZIP: {f"{uuid}.camera_front_wide_120fov.mp4": "front_wide.mp4",
                         f"{uuid}.camera_front_wide_120fov.timestamps.parquet": "frame_timestamps.parquet"},
            EGO_ZIP: {f"{uuid}.egomotion.offline.parquet": "egomotion.parquet"}}
    os.makedirs(root, exist_ok=True)
    for zpath, members in want.items():
        with fs.open(f"{base}/{zpath}", "rb", block_size=1 << 20) as f, zipfile.ZipFile(f) as z:
            for member, name in members.items():
                with open(os.path.join(root, name), "wb") as out:
                    out.write(z.read(member))
    with open(os.path.join(root, "README.json"), "w") as f:
        json.dump({"source": f"clip {uuid}, nvidia/PhysicalAI-Autonomous-Vehicles@{REVISION}, {CAMERA_ZIP} and {EGO_ZIP}",
                   "license": "NVIDIA Autonomous Vehicle Dataset License Agreement (not redistributable)"}, f, indent=1)
    return require_sample(root)


def ensure_sample(root: str = SAMPLE_DIR) -> str:
    """The sample folder, fetched first (`fetch_sample`) when it is not there yet."""
    try:
        return require_sample(root)
    except FileNotFoundError:
        pass
    try:
        return fetch_sample(root)
    except Exception as e:                    # 401 / 403: no token, or the dataset licence not accepted with it
        raise RuntimeError(
            "Could not download the sample clip from the gated HF dataset nvidia/PhysicalAI-Autonomous-Vehicles. Accept "
            "the NVIDIA Autonomous Vehicle Dataset License Agreement on the dataset's page with the account of your "
            f"Hugging Face token, then run this again. ({type(e).__name__}: {e})") from e


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="the PhysicalAI-AV sample clip of the example notebooks")
    ap.add_argument("--fetch", action="store_true", help="download it into examples/data/physicalai_sample/")
    if ap.parse_args().fetch:
        print(fetch_sample())
    else:
        print(require_sample())


__all__ = ["SampleClip", "displacement_errors", "SAMPLE_DIR", "require_sample", "fetch_sample", "ensure_sample", "DT",
           "MODEL_FPS", "NUM_FRAMES"]
