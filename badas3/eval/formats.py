"""The BADAS on-disk formats: the benchmark window format ("V3") and everything that reads or writes it.

One V3 set is a directory:

    <set>/manifest.parquet     uuid, window_idx, mp4_path, present_pose_ego (20, 7), future_pose_ego (64, 7)
    <set>/clips/<name>.mp4     16 frames at 8 Hz, 256x256, plain squash (cv2 INTER_AREA), h264

Poses are (x, y, z, qx, qy, qz, qw) at 10 Hz in the WINDOW frame: present[0] is the SE(3)
identity, x forward, y left. present[-1] is the anchor t0 (the moment the clip ends);
future[0] is t0 + 0.1 s and future[-1] is t0 + 6.4 s. The clip holds the 2.0 s of pixels
before the anchor sampled at t0 - 2.0 + i / 8 s (the training clip contract).

A second pose layout shares the writer (`WindowSpec`): the t0-anchored cut (`T0`), 16 present and 64 future poses in
the frame at t0 (present[-1] is the identity), no clips. The external planners ran gold-eval-644 on it.

Three readers share this module:
  * `V3Manifest` / `V3Window`: the trajectory harness view (bench.py + bench_adapters/badas.py):
    GT xy in the window frame, the sensor speed rule, the ego-pose history tensor and the
    ego-to-window-frame transform of a prediction.
  * `V3Manifest.ego_windows()` and `ClipWindows`: the ego-pose harness view
    (as in the internal reference harness): a `Window` of 16 native frames with true frame times
    and the GT track in the anchor frame.
  * `WindowWriter`: what every dataset adapter (badas3.eval.datasets) uses to emit a set in the exact contract.
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Union

import cv2
import numpy as np

N_PAST, N_FUTURE = 20, 64
N_POSES = N_PAST + N_FUTURE
DT = 0.1
CLIP_FRAMES, CLIP_FPS, IMAGE_SIZE = 16, 8.0, 256
WINDOW_S = 2.0                     # pixels: [t0 - 2.0 s, t0)
SPAN_S = 1.9                       # the 20 present poses run t0 - 1.9 .. t0
FPS, WIN = CLIP_FPS, CLIP_FRAMES   # ego-bench names
POSE_COLS = ("present_pose_ego", "future_pose_ego")
BASE_COLS = ("uuid", "window_idx", "mp4_path") + POSE_COLS
# native camera rate of each v3 source (ego-bench `_NATIVE_FPS`), for true frame times
NATIVE_FPS = {"av2-sensor": 20.0, "av2-tbv": 20.0, "waymo": 10.0}
PathLike = Union[str, "os.PathLike[str]"]


@dataclass(frozen=True)
class WindowSpec:
    """The pose layout of a window set: present and future pose counts, which present pose is the identity, and whether
    the set has clips (an `mp4_path` column and a clips/ directory)."""
    name: str
    n_past: int
    n_future: int
    identity: int
    clips: bool = True


V3 = WindowSpec("v3", N_PAST, N_FUTURE, 0)
T0 = WindowSpec("t0", 16, 64, -1, clips=False)   # the t0-anchored cut: poses at t0 - 1.5 .. t0 + 6.4 s in the frame at t0


# ============================================================================ quaternions (xyzw)
def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for [qx, qy, qz, qw] quaternions, vectorised."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack([x, y, z, w], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., :3] = -out[..., :3]
    return out


def quat_to_yaw(q: np.ndarray) -> np.ndarray:
    """[qx, qy, qz, qw] -> yaw (radians), the ZYX Tait-Bryan yaw."""
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def quat_to_rpy(q: np.ndarray) -> np.ndarray:
    """[qx, qy, qz, qw] -> (roll, pitch, yaw); pitch clamped at +-pi/2."""
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return np.stack([roll, pitch, yaw], axis=-1)


def yaw_to_quat(yaw: np.ndarray) -> np.ndarray:
    """(N,) yaw -> (N, 4) yaw-only [qx, qy, qz, qw]."""
    yaw = np.asarray(yaw, dtype=np.float64).reshape(-1)
    q = np.zeros((len(yaw), 4))
    q[:, 2] = np.sin(yaw / 2.0)
    q[:, 3] = np.cos(yaw / 2.0)
    return q


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Element-wise slerp between (N, 4) quaternions at fractions u (N,)."""
    q0 = np.asarray(q0, np.float64); q1 = np.asarray(q1, np.float64); u = np.asarray(u, np.float64)[:, None]
    d = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1); d = np.abs(d)
    th = np.arccos(np.clip(d, -1.0, 1.0))
    sin_th = np.sin(th)
    small = sin_th < 1e-9
    w0 = np.where(small, 1.0 - u, np.sin((1.0 - u) * th) / np.where(small, 1.0, sin_th))
    w1 = np.where(small, u, np.sin(u * th) / np.where(small, 1.0, sin_th))
    out = w0 * q0 + w1 * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def interp_poses(t_query: np.ndarray, t: np.ndarray, pos: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Linear positions and slerp rotations at t_query -> (N, 7) world poses."""
    t_query = np.asarray(t_query, np.float64); t = np.asarray(t, np.float64)
    if t_query.min() < t[0] - 1e-9 or t_query.max() > t[-1] + 1e-9:
        raise ValueError("query outside the pose span")
    p = np.column_stack([np.interp(t_query, t, pos[:, i]) for i in range(3)])
    j = np.clip(np.searchsorted(t, t_query, side="right") - 1, 0, len(t) - 2)
    u = (t_query - t[j]) / np.maximum(t[j + 1] - t[j], 1e-12)
    q = quat_slerp(quat_xyzw[j], quat_xyzw[j + 1], np.clip(u, 0.0, 1.0))
    return np.concatenate([p, q], axis=1)


# ============================================================================ frames of reference
def rebase_to_window_start(pos: np.ndarray, yaw: np.ndarray):
    """Yaw-only rebase of (N, 3) positions + (N,) yaw to the FIRST sample (the cutters' rule)."""
    rel = pos - pos[0]
    c0, s0 = np.cos(yaw[0]), np.sin(yaw[0])
    pos_w = np.column_stack([c0 * rel[:, 0] + s0 * rel[:, 1], -s0 * rel[:, 0] + c0 * rel[:, 1], rel[:, 2]])
    dyaw = yaw - yaw[0]
    return pos_w, np.arctan2(np.sin(dyaw), np.cos(dyaw))


def rebase_se3_to_frame0(poses: np.ndarray) -> np.ndarray:
    """Full SE(3) rebase of (N, 7) xyz + xyzw poses to pose 0 (the manifest patch rule)."""
    p = np.asarray(poses, dtype=np.float64)
    q0c = quat_conj(p[:1, 3:])
    v = p[:, :3] - p[:1, :3]
    vq = np.concatenate([v, np.zeros_like(v[:, :1])], axis=-1)
    v_rot = quat_mul(quat_mul(q0c, vq), p[:1, 3:])[:, :3]
    q_rel = quat_mul(q0c, p[:, 3:])
    return np.concatenate([v_rot, q_rel], axis=-1)


def window_poses_from_track(pos: np.ndarray, yaw: np.ndarray):
    """(84, 3) positions + (84,) yaw on the 10 Hz grid -> (present (20, 7), future (64, 7))."""
    pos_w, yaw_w = rebase_to_window_start(np.asarray(pos, np.float64), np.asarray(yaw, np.float64))
    pose = np.concatenate([pos_w, yaw_to_quat(yaw_w)], axis=1)
    return pose[:N_PAST], pose[N_PAST:]


def world_to_agent(xy: np.ndarray, yaw_anchor: float, xy_anchor: np.ndarray) -> np.ndarray:
    c, s = np.cos(-yaw_anchor), np.sin(-yaw_anchor)
    R = np.array([[c, -s], [s, c]])
    return (xy - xy_anchor) @ R.T


def past_pose_history(present: np.ndarray, future: np.ndarray) -> np.ndarray:
    """The model's optional history input, (20, 7) float32 (x, y, z, roll, pitch, sin yaw, cos yaw)
    in the anchor frame: a port of `repr_G_se3(present, future)[:20]`."""
    present = np.asarray(present, np.float64); future = np.asarray(future, np.float64)
    anchor = present[-1]
    all_pose = np.concatenate([present, future], axis=0)
    xy_agent = world_to_agent(all_pose[:, :2], float(quat_to_yaw(anchor[3:])), anchor[:2])
    z_rel = (all_pose[:, 2] - anchor[2])[:, None]
    q_rel = quat_mul(quat_conj(anchor[3:])[None, :], all_pose[:, 3:])
    rpy = quat_to_rpy(q_rel)
    g = np.concatenate([xy_agent, z_rel, rpy[:, :2], np.sin(rpy[:, 2])[:, None], np.cos(rpy[:, 2])[:, None]], axis=1)
    return g.astype(np.float32)[:N_PAST]


def anchor_yaw(present: np.ndarray) -> float:
    """The harness's anchor heading: 2 * atan2(qz, qw) of the last present pose."""
    p = np.asarray(present, dtype=np.float64)[-1]
    return float(2.0 * np.arctan2(p[5], p[6]))


def poses_to_anchor_xy(present: np.ndarray) -> np.ndarray:
    """(N, 7) window-frame poses -> (N, 2) xy in the frame of the LAST pose (x forward, y left)."""
    p = np.asarray(present, dtype=np.float64)
    xy = p[:, :2] - p[-1, :2]
    yaw = anchor_yaw(p)
    c, s = np.cos(-yaw), np.sin(-yaw)
    return np.stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]], 1)


def ego_to_window_frame(pred_xy: np.ndarray, present: np.ndarray) -> np.ndarray:
    """(..., 2) xy in the anchor ego frame -> the window frame the trajectory harness scores in."""
    p = np.asarray(present, dtype=np.float64)[-1]
    yaw = 2.0 * np.arctan2(p[5], p[6])
    c, s = np.cos(yaw), np.sin(yaw)
    pred = np.asarray(pred_xy, dtype=np.float64)
    out = np.empty_like(pred)
    out[..., 0] = pred[..., 0] * c - pred[..., 1] * s + p[0]
    out[..., 1] = pred[..., 0] * s + pred[..., 1] * c + p[1]
    return out.astype(np.float32)


def true_frame_times(dataset: str, row: dict) -> np.ndarray:
    """Capture time of each of the 16 clip frames relative to the anchor (last = 0), ego-bench rule:
    nuScenes filenames carry microsecond timestamps; AV2 and Waymo are reconstructed from the
    native rate (stride round(k * (N - 1) / 15)); otherwise a uniform grid over 1.9 s."""
    cf = row.get("clip_frames")
    if cf is not None and len(cf) == WIN:
        ts = []
        for p in cf:
            m = re.search(r"__(\d{16})\.jpg$", str(p))
            if not m:
                ts = []
                break
            ts.append(int(m.group(1)) / 1e6)
        if len(ts) == WIN:
            t = np.asarray(ts, float)
            return t - t[-1]
    fps = NATIVE_FPS.get(dataset)
    if fps:
        n = int(round(SPAN_S * fps))
        idx = np.round(np.arange(WIN) * n / (WIN - 1)).astype(int)
        return (idx - idx[-1]) / fps
    return np.linspace(-SPAN_S, 0.0, WIN)


# ============================================================================ video io
def read_frames(path: PathLike, idxs: Optional[Sequence[int]] = None, rgb: bool = False) -> Optional[list]:
    """Sequential cv2 decode. All frames when idxs is None, else exactly those indices (None if short)."""
    cap = cv2.VideoCapture(os.fspath(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path!r}")
    out, i, want = {}, 0, (None if idxs is None else set(int(k) for k in idxs))
    mx = None if idxs is None else max(idxs)
    all_frames = []
    while True:
        ok, f = cap.read()
        if not ok or (mx is not None and i > mx):
            break
        if rgb:
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        if want is None:
            all_frames.append(f)
        elif i in want:
            out[i] = f
        i += 1
    cap.release()
    if want is None:
        return all_frames
    return [out[k] for k in idxs] if all(k in out for k in idxs) else None


def video_info(path: PathLike) -> dict:
    cap = cv2.VideoCapture(os.fspath(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path!r}")
    info = {"fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0), "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def squash(frame_bgr: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Plain anisotropic resize to size x size with cv2 INTER_AREA (the model's resize contract)."""
    if frame_bgr.shape[0] == size and frame_bgr.shape[1] == size:
        return frame_bgr
    return cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_AREA)


def encode_mp4(frames_bgr: Sequence[np.ndarray], out_path: PathLike, fps: float = CLIP_FPS,
               size: int = IMAGE_SIZE, crf: int = 23, preset: str = "fast") -> None:
    """Pipe already-resized BGR frames to ffmpeg (libx264, yuv420p, faststart): the cutters' encoder."""
    raw = np.stack([cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_BGR2RGB) for f in frames_bgr])
    if raw.shape[1] != size or raw.shape[2] != size:
        raise ValueError(f"frames must be {size}x{size}, got {raw.shape[1:3]}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.mp4")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size}x{size}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
        input=raw.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg: {proc.stderr.decode(errors='replace')[-300:]}")
    os.replace(tmp, out_path)


def cut_clip_ffmpeg(src_video: PathLike, start_s: float, out_path: PathLike, duration_s: float = WINDOW_S,
                    fps: float = CLIP_FPS, size: int = IMAGE_SIZE, n_frames: int = CLIP_FRAMES) -> int:
    """The mp4-source clip contract (`nexar_video_cut.py` / `build_dataset.py`): ffmpeg seeks to start_s and
    resamples with `fps=8,scale=256:256` for 16 frames. Used where the source is an mp4 (PhysicalAI,
    Nexar). Returns the decoded frame count; the caller drops short clips."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.mp4")
    cmd = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", f"{max(start_s, 0.0):.3f}",
           "-i", os.fspath(src_video), "-t", f"{duration_s:.3f}", "-vf", f"fps={fps:g},scale={size}:{size}",
           "-frames:v", str(n_frames), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-an", str(tmp)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg: {proc.stderr.decode(errors='replace')[-300:]}")
    n = len(read_frames(tmp))
    os.replace(tmp, out_path)
    return n


# ============================================================================ trajectory-harness view
@dataclass
class V3Window:
    """One manifest row, resolved."""
    uuid: str
    window_idx: int
    mp4_path: str                          # absolute
    present: np.ndarray                    # (20, 7) float64, window frame
    future: np.ndarray                     # (64, 7) float64, window frame
    row: dict = field(default_factory=dict, repr=False)
    dataset: str = ""

    @property
    def key(self):
        return (self.uuid, int(self.window_idx))

    @property
    def gt_xy(self) -> np.ndarray:
        """(64, 2) float64 GT future in the window frame: bench.py `extract_gt_xy`."""
        return self.future[:N_FUTURE, :2].astype(np.float64)

    @property
    def v0_sensor(self) -> float:
        """Sensor speed at the anchor: finite difference of the last two present poses at 10 Hz."""
        return float(np.linalg.norm(self.present[-1, :2] - self.present[-2, :2]) / DT)

    @property
    def past_pose_ego(self) -> np.ndarray:
        return past_pose_history(self.present, self.future)

    def to_window_frame(self, pred_xy_ego: np.ndarray) -> np.ndarray:
        """(K, T, 2) predicted in the anchor ego frame -> window frame (float32), as the adapter does."""
        return ego_to_window_frame(pred_xy_ego, self.present)

    def frames(self, rgb: bool = True, check: bool = True) -> List[np.ndarray]:
        """The 16 clip frames. Fails loudly on an out-of-contract clip (V3Dataset's rule)."""
        fr = read_frames(self.mp4_path, rgb=rgb)
        if check and (len(fr) != CLIP_FRAMES or fr[0].shape[0] != IMAGE_SIZE or fr[0].shape[1] != IMAGE_SIZE):
            raise ValueError(f"clip {self.mp4_path} is {len(fr)}x{fr[0].shape[0]}x{fr[0].shape[1]}, not the V3 contract "
                             f"{CLIP_FRAMES}x{IMAGE_SIZE}x{IMAGE_SIZE}")
        return fr

    # ---- ego-bench view of the same row
    def frame_times(self) -> np.ndarray:
        return true_frame_times(self.dataset, self.row)

    def ego_window(self, with_frames: bool = True) -> "Window":
        """The 2 s ego-pose window: 16 BGR frames, true frame times, GT xy at those times in the anchor
        frame (x forward, y left). `with_frames=False` leaves the frames out (scoring published predictions needs only
        the GT, and a poses-only set has no clips)."""
        fr = read_frames(self.mp4_path, list(range(WIN))) if with_frames else []
        if fr is None:
            raise ValueError(f"short clip {self.mp4_path}")
        g20 = poses_to_anchor_xy(self.present)
        t20 = np.arange(-19, 1) * DT
        t16 = self.frame_times()
        gt = np.stack([np.interp(t16, t20, g20[:, 0]), np.interp(t16, t20, g20[:, 1])], 1)
        return Window(key=f"{self.dataset}:{self.uuid}:{self.window_idx}", dataset=self.dataset, frames=fr, t=t16, gt_xy=gt)


def _flatten_pose_col(col, T: int, D: int = 7) -> np.ndarray:
    arr = col.combine_chunks()
    flat = arr.values.values.to_numpy(zero_copy_only=False)
    return flat.reshape(len(col), T, D)


class V3Manifest(Sequence):
    """A V3 set on disk. `root` is the set directory (holding manifest.parquet), or a parent
    directory when `set_name` is given."""

    def __init__(self, root: PathLike, set_name: Optional[str] = None, limit: Optional[int] = None,
                 manifest: Optional[PathLike] = None):
        import pyarrow.parquet as pq
        self.root = Path(root) / set_name if set_name else Path(root)
        self.dataset = set_name or self.root.name
        self.manifest_path = Path(manifest) if manifest else self.root / "manifest.parquet"
        tbl = pq.read_table(str(self.manifest_path))
        self.columns = list(tbl.schema.names)
        for c in BASE_COLS:
            if c not in self.columns:
                raise ValueError(f"{self.manifest_path}: missing column {c!r}")
        n = tbl.num_rows if limit is None else min(limit, tbl.num_rows)
        tbl = tbl.slice(0, n)
        self._present = _flatten_pose_col(tbl.column("present_pose_ego"), N_PAST)
        self._future = _flatten_pose_col(tbl.column("future_pose_ego"), N_FUTURE)
        extra = [c for c in self.columns if c not in POSE_COLS]
        cols = {c: tbl.column(c).to_pylist() for c in extra}
        self._rows = [{c: cols[c][i] for c in extra} for i in range(n)]
        self.index = {(r["uuid"], int(r.get("window_idx", 0))): i for i, r in enumerate(self._rows)}

    def __len__(self) -> int:
        return len(self._rows)

    def resolve_mp4(self, mp4_path: str) -> str:
        if os.path.isabs(mp4_path):
            return mp4_path
        p = self.root / mp4_path
        if not p.exists():
            alt = self.root / "clips" / os.path.basename(mp4_path)
            if alt.exists():
                return str(alt)
        return str(p)

    def __getitem__(self, i: int) -> V3Window:
        r = self._rows[i]
        return V3Window(uuid=r["uuid"], window_idx=int(r.get("window_idx", 0)), mp4_path=self.resolve_mp4(r["mp4_path"]),
                        present=self._present[i], future=self._future[i], row=r, dataset=self.dataset)

    def get(self, uuid: str, window_idx: int = 0) -> Optional[V3Window]:
        i = self.index.get((uuid, int(window_idx)))
        return None if i is None else self[i]

    def rows(self) -> List[dict]:
        """bench.py `load_manifest` view: plain dicts with the pose columns as nested lists."""
        out = []
        for i, r in enumerate(self._rows):
            d = dict(r)
            d["present_pose_ego"] = self._present[i].tolist()
            d["future_pose_ego"] = self._future[i].tolist()
            out.append(d)
        return out

    def ego_windows(self, with_frames: bool = True) -> Iterator["Window"]:
        """ego-bench `V3Windows`: the clip IS the window; short clips are skipped."""
        for i in range(len(self)):
            w = self[i]
            try:
                yield w.ego_window(with_frames)
            except ValueError:
                continue


# ============================================================================ ego-pose-harness view
@dataclass
class Window:
    """16 native BGR frames (or a longer segment), their times relative to the anchor (t[-1] = 0),
    and the GT track at those instants in the anchor frame (x forward, y left for parquet sources)."""
    key: str
    dataset: str
    frames: list
    t: np.ndarray
    gt_xy: np.ndarray
    n_views: int = 1

    @property
    def path_m(self) -> float:
        return float(np.linalg.norm(np.diff(self.gt_xy, axis=0), axis=1).sum())

    @property
    def v_mean(self) -> float:
        return self.path_m / max(self.t[-1] - self.t[0], 1e-6)


def _load_clip_gt(ego_path: str):
    """(t_tel, xy_tel, yaw_tel) from an egomotion parquet or a `_pose.npz` ground truth.

    The npz writers store gt as (forward, right, up) metres from the first pose. It is read as the harness has since
    2026-09-08 (the internal reference harness; every published waymo-long and nexar-long cell): (fwd, right) ->
    (fwd, left), yaw = heading of a 1 s chord (+-5 samples at 10 Hz, clipped at the ends), held at the last moving
    value below 0.5 m/s. The earlier reading (column 2 as yaw, no handedness flip) survives only in the harness's
    *.npzbug.bak.json files."""
    import pandas as pd
    if ego_path.endswith(".npz"):
        z = np.load(ego_path)
        g = np.asarray(z["gt"], dtype=float)
        t_tel = np.asarray(z["gt_t"], dtype=float)
        t_tel = t_tel - t_tel[0]
        xy_tel = np.stack([g[:, 0], -g[:, 1]], 1)
        n_ = len(xy_tel); i0 = np.maximum(np.arange(n_) - 5, 0); i1 = np.minimum(np.arange(n_) + 5, n_ - 1)
        d = xy_tel[i1] - xy_tel[i0]
        yaw_tel = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        dtc = np.maximum(t_tel[i1] - t_tel[i0], 1e-3)
        mv = np.linalg.norm(d, axis=1) / dtc > 0.5
        if mv.any():
            idx = np.maximum.accumulate(np.where(mv, np.arange(n_), 0))
            yaw_tel = yaw_tel[idx]
    else:
        eg = pd.read_parquet(ego_path)
        t_tel = (eg["timestamp"].values - eg["timestamp"].values[0]) / 1e6
        xy_tel = eg[["x", "y"]].values
        yaw_tel = 2.0 * np.arctan2(eg["qz"].values, eg["qw"].values)
    return t_tel, xy_tel, yaw_tel


class ClipWindows:
    """Windows cut from full-length video + a ground-truth track beside it (native resolution).

    `per_clip` two-second windows per clip, or with `seq_s` ONE window of that many seconds per
    clip (the 15 s long-segment protocol). GT is read from `<clip>.egomotion.offline.parquet`
    (timestamp us, x, y, z, qx, qy, qz, qw; used by nvidia-native and av2-long) or from
    `<clip>_pose.npz` (gt (N, 3), gt_t; waymo-long and nexar-long) with `ego_suffix` (read as `_load_clip_gt` says)."""

    def __init__(self, video_glob: str, ego_suffix: str = ".egomotion.offline.parquet", dataset: str = "nvidia-native",
                 per_clip: int = 2, limit: Optional[int] = None, seq_s: Optional[float] = None):
        self.vids = sorted(glob.glob(video_glob))[:limit]
        self.ego_suffix = ego_suffix
        self.dataset = dataset
        self.per_clip = per_clip
        self.seq_s = seq_s

    def __len__(self) -> int:
        return len(self.vids) * (1 if self.seq_s else self.per_clip)

    def __iter__(self) -> Iterator[Window]:
        for v in self.vids:
            cid = os.path.basename(v).split(".")[0]
            ego = os.path.join(os.path.dirname(v), cid + self.ego_suffix)
            if not os.path.exists(ego):
                continue
            t_tel, xy_tel, yaw_tel = _load_clip_gt(ego)
            cap = cv2.VideoCapture(v)
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            dur = min(n / src_fps, t_tel[-1])
            if self.seq_s:
                nf = int(self.seq_s * FPS)
                t0 = min(dur - 0.2, 1.0 + self.seq_s)
                starts, span = [t0], nf
            else:
                starts, span = np.linspace(2.0, max(dur - 2.2, 2.0), self.per_clip), WIN
            for k, t0 in enumerate(starts):
                t16 = t0 + np.arange(-(span - 1), 1) / FPS
                if t16[0] < 0 or t16[-1] > dur:
                    continue
                idxs = [int(round(tt * src_fps)) for tt in t16]
                if max(idxs) >= n:
                    continue
                fr = read_frames(v, idxs)
                if fr is None:
                    continue
                t16 = np.asarray(idxs, float) / src_fps        # score against the frames actually decoded
                x = np.interp(t16, t_tel, xy_tel[:, 0])
                y = np.interp(t16, t_tel, xy_tel[:, 1])
                yaw = np.interp(t16, t_tel, np.unwrap(yaw_tel))
                dx, dy = x - x[-1], y - y[-1]
                c, s = np.cos(-yaw[-1]), np.sin(-yaw[-1])
                gt = np.stack([c * dx - s * dy, s * dx + c * dy], 1)
                yield Window(key=f"{self.dataset}:{cid}:{k}", dataset=self.dataset, frames=fr, t=t16 - t16[-1], gt_xy=gt)


# ============================================================================ writer
class ShortClipError(Exception):
    """A cut clip decoded to fewer than 16 frames."""


class WindowWriter:
    """Emit a window set: `add` one window at a time, `flush` the manifest. Resumable: an existing
    manifest is loaded and windows already present are skipped by `has`.

    clip_style "uuid_w" names clips `<uuid>_w<idx:02d>.mp4` (PhysicalAI, Nexar); "uuid" names
    them `<uuid>.mp4` (nuScenes, AV2, Waymo, whose uuids already encode the window). `spec` is the pose layout
    (V3 by default; T0 writes the t0-anchored cut: no clips, no mp4_path column)."""

    def __init__(self, root: PathLike, clip_style: str = "uuid_w", resume: bool = True, check_frame0: bool = True,
                 spec: WindowSpec = V3):
        self.root = Path(root)
        self.spec = spec
        self.clips = self.root / "clips"
        if spec.clips:
            self.clips.mkdir(parents=True, exist_ok=True)
        else:
            self.root.mkdir(parents=True, exist_ok=True)
        self.clip_style = clip_style
        self.check_frame0 = check_frame0
        self.rows: List[dict] = []
        self.manifest_path = self.root / "manifest.parquet"
        if resume and self.manifest_path.exists():
            import pyarrow.parquet as pq
            tbl = pq.read_table(str(self.manifest_path))
            pres = _flatten_pose_col(tbl.column("present_pose_ego"), spec.n_past)
            fut = _flatten_pose_col(tbl.column("future_pose_ego"), spec.n_future)
            extra = [c for c in tbl.schema.names if c not in POSE_COLS]
            cols = {c: tbl.column(c).to_pylist() for c in extra}
            for i in range(tbl.num_rows):
                r = {c: cols[c][i] for c in extra}
                r["present_pose_ego"] = pres[i].tolist(); r["future_pose_ego"] = fut[i].tolist()
                self.rows.append(r)
        self._keys = {(r["uuid"], int(r["window_idx"])) for r in self.rows}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.flush()

    def __len__(self):
        return len(self.rows)

    def has(self, uuid: str, window_idx: int) -> bool:
        return (uuid, int(window_idx)) in self._keys

    def clip_name(self, uuid: str, window_idx: int) -> str:
        return f"{uuid}_w{int(window_idx):02d}.mp4" if self.clip_style == "uuid_w" else f"{uuid}.mp4"

    def _check_poses(self, present, future):
        sp = self.spec
        present = np.asarray(present, np.float64); future = np.asarray(future, np.float64)
        if present.shape != (sp.n_past, 7) or future.shape != (sp.n_future, 7):
            raise ValueError(f"poses must be ({sp.n_past}, 7) and ({sp.n_future}, 7), got {present.shape} and {future.shape}")
        if not (np.isfinite(present).all() and np.isfinite(future).all()):
            raise ValueError("non-finite pose")
        if self.check_frame0:
            p0 = present[sp.identity]
            if np.abs(p0[:3]).max() > 1e-6 or np.abs(p0[3:6]).max() > 1e-6 or abs(abs(p0[6]) - 1.0) > 1e-6:
                raise ValueError(f"present[{sp.identity}] must be the identity in the {sp.name} frame, got {p0}")
        return present, future

    def _row(self, uuid, window_idx, mp4_rel, present, future, extra):
        row = {"uuid": str(uuid), "window_idx": int(window_idx)}
        if self.spec.clips:
            row["mp4_path"] = mp4_rel
        row.update({"present_pose_ego": present.tolist(), "future_pose_ego": future.tolist()})
        if extra:
            for k, v in extra.items():
                row[k] = v.tolist() if isinstance(v, np.ndarray) else v
        self.rows.append(row)
        self._keys.add((row["uuid"], row["window_idx"]))
        return row

    def add(self, uuid: str, window_idx: int, frames: Sequence[np.ndarray], present, future, extra: Optional[dict] = None,
            clip_name: Optional[str] = None, frames_are_rgb: bool = False, overwrite: bool = False) -> dict:
        """Write 16 frames (any resolution; squashed to 256 here) as a clip and record the row."""
        present, future = self._check_poses(present, future)
        if len(frames) != CLIP_FRAMES:
            raise ValueError(f"a window needs {CLIP_FRAMES} frames, got {len(frames)}")
        name = clip_name or self.clip_name(uuid, window_idx)
        dst = self.clips / name
        if overwrite or not dst.exists():
            bgr = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) if frames_are_rgb else f for f in frames]
            encode_mp4([squash(np.ascontiguousarray(f)) for f in bgr], dst)
        return self._row(uuid, window_idx, f"clips/{name}", present, future, extra)

    def add_cut(self, uuid: str, window_idx: int, src_video: PathLike, anchor_s: float, present, future,
                extra: Optional[dict] = None, clip_name: Optional[str] = None, overwrite: bool = False) -> dict:
        """Cut the [anchor - 2.0 s, anchor) clip from an mp4 with `cut_clip_ffmpeg`."""
        present, future = self._check_poses(present, future)
        name = clip_name or self.clip_name(uuid, window_idx)
        dst = self.clips / name
        if overwrite or not dst.exists():
            n = cut_clip_ffmpeg(src_video, anchor_s - WINDOW_S, dst)
            if n != CLIP_FRAMES:
                dst.unlink(missing_ok=True)
                raise ShortClipError(f"{uuid} w{window_idx}: {n} frames decoded")
        return self._row(uuid, window_idx, f"clips/{name}", present, future, extra)

    def add_poses_only(self, uuid: str, window_idx: int, present, future, extra: Optional[dict] = None,
                       clip_name: Optional[str] = None) -> dict:
        """Record a row without cutting its clip (a poses-only pass, or a spec without clips)."""
        present, future = self._check_poses(present, future)
        name = clip_name or self.clip_name(uuid, window_idx)
        return self._row(uuid, window_idx, f"clips/{name}", present, future, extra)

    def flush(self) -> Path:
        """Write manifest.parquet atomically (zstd), pose columns as List[List[double]]."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        if not self.rows:
            return self.manifest_path
        base = BASE_COLS if self.spec.clips else tuple(c for c in BASE_COLS if c != "mp4_path")
        keys = list(base) + [k for k in self.rows[0] if k not in base]
        cols = {k: [r.get(k) for r in self.rows] for k in keys}
        cols["window_idx"] = pa.array(cols["window_idx"], pa.int64())
        cols["present_pose_ego"] = pa.array(cols["present_pose_ego"], pa.list_(pa.list_(pa.float64())))
        cols["future_pose_ego"] = pa.array(cols["future_pose_ego"], pa.list_(pa.list_(pa.float64())))
        tbl = pa.table(cols)
        tmp = self.manifest_path.with_suffix(".parquet.tmp")
        pq.write_table(tbl, str(tmp), compression="zstd")
        os.replace(tmp, self.manifest_path)
        return self.manifest_path


def validate_set(root: PathLike, n_clips: int = 3) -> dict:
    """Contract check of a V3 set: columns, pose shapes, window frame, clip decode. Raises on failure."""
    m = V3Manifest(root)
    report = {"root": str(m.root), "n_windows": len(m), "columns": m.columns}
    for i in range(len(m)):
        w = m[i]
        if not (np.isfinite(w.present).all() and np.isfinite(w.future).all()):
            raise ValueError(f"row {i}: non-finite pose")
        p0 = w.present[0]
        if np.abs(p0[:3]).max() > 1e-6 or abs(abs(p0[6]) - 1.0) > 1e-6:
            raise ValueError(f"row {i}: present[0] is not the identity")
    missing = [m[i].mp4_path for i in range(len(m)) if not os.path.exists(m[i].mp4_path)]
    report["missing_clips"] = len(missing)
    for i in range(min(n_clips, len(m))):
        fr = m[i].frames(check=True)
        report.setdefault("decoded", []).append([len(fr), fr[0].shape[0], fr[0].shape[1]])
    return report


__all__ = ["V3Manifest", "V3Window", "Window", "ClipWindows", "WindowWriter", "WindowSpec", "V3", "T0", "ShortClipError", "validate_set",
           "encode_mp4", "cut_clip_ffmpeg", "read_frames", "video_info", "squash", "quat_mul", "quat_conj",
           "quat_to_yaw", "quat_to_rpy", "yaw_to_quat", "quat_wxyz_to_xyzw", "quat_slerp", "interp_poses",
           "rebase_to_window_start", "rebase_se3_to_frame0", "window_poses_from_track", "past_pose_history",
           "poses_to_anchor_xy", "ego_to_window_frame", "true_frame_times", "anchor_yaw", "N_PAST", "N_FUTURE",
           "N_POSES", "DT", "CLIP_FRAMES", "CLIP_FPS", "IMAGE_SIZE", "WINDOW_S", "SPAN_S", "NATIVE_FPS"]
