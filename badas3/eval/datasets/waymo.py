"""Waymo Open Dataset (Perception v2, validation) -> `waymo` (404 windows) and `waymo-long` (100 15 s segments): the
dataset knowledge and the adapter.

Official source: gs://waymo_open_dataset_v_2_0_1/validation/camera_image/<segment>.parquet (202 segments, gated: a
Google credential whose account has accepted the Waymo terms on waymo.com/open). ids/waymo.sources.tsv pins every file
(bytes, md5, crc32c); the parquet is read in place.

2 s windows: two per segment at native start frames 0 and 84 (84 native 10 Hz frames = 8.4 s
each, non-overlapping). Poses are the per-image rolling-shutter-corrected
`[CameraImageComponent].pose` dated by `pose_timestamp` (about +51 ms after the frame timestamp),
interpolated linearly (positions) and via sin/cos (yaw) onto the 10 Hz grid anchored at the start
frame's own pose time, yaw-only rebase to the window start; t0 = t_start + 1.9 s. Clip frames are
the nearest native frame (on the pose timeline) to t0 - 2.0 + i / 8 s, squashed to 256x256.
uuid = <segment>:<start_frame>.

Status: code complete, not run end to end here (no credential).
"""
from __future__ import annotations

import hashlib
import importlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..formats import DT, N_PAST, N_POSES, rebase_to_window_start, squash, yaw_to_quat
from .base import SetReader, WindowAdapter, read_ids, read_tsv, say

BUCKET_ROOT = "gs://waymo_open_dataset_v_2_0_1/"
BUCKET = BUCKET_ROOT + "validation"
FRONT_CAMERA_ID = 1
CLIP_FRAMES, CLIP_FPS = 16, 8.0
WINDOW_SPAN_FRAMES = 84
IMG_COL = "[CameraImageComponent].image"
POSE_COL = "[CameraImageComponent].pose.transform"
POSE_TS_COL = "[CameraImageComponent].pose_timestamp"
TS_COL = "key.frame_timestamp_micros"
CAM_COL = "key.camera_name"




def _read_parquet(path, columns=None):
    import pyarrow.parquet as pq
    return pq.read_table(str(path), columns=columns)


def _yaw_from_transform(T: np.ndarray) -> np.ndarray:
    return np.arctan2(T[:, 1, 0], T[:, 0, 0])


class Segment:
    """One segment: sorted FRONT frames, float64 poses on the pose timeline, lazy JPEGs."""

    def __init__(self, cam_path: Path):
        t = _read_parquet(cam_path, columns=[TS_COL, CAM_COL, POSE_TS_COL, POSE_COL])
        cam = np.asarray(t[CAM_COL].to_pylist())
        keep = np.where(cam == FRONT_CAMERA_ID)[0]
        ts = np.asarray(t[TS_COL].to_pylist(), dtype=np.int64)[keep]
        pose_ts = np.asarray(t[POSE_TS_COL].to_pylist(), dtype=np.float64)[keep]
        tf = np.asarray(t[POSE_COL].to_pylist(), dtype=np.float64)[keep].reshape(-1, 4, 4)
        order = np.argsort(ts)
        t0_us = ts[order][0]
        self.segment_id = cam_path.stem.split(".")[0] if cam_path.name != "camera_image_front.parquet" else cam_path.parent.name
        self.t_s = (ts[order] - t0_us) / 1e6
        self.pose_t_s = pose_ts[order] - t0_us / 1e6
        self.transforms = tf[order]
        self._rows = keep[order]
        self._cam_path = cam_path
        self._jpegs = None
        self.yaw = _yaw_from_transform(self.transforms)
        self.pos = self.transforms[:, :3, 3]

    @property
    def n_frames(self) -> int:
        return len(self.t_s)

    def jpeg(self, sorted_idx: int) -> bytes:
        if self._jpegs is None:
            self._jpegs = _read_parquet(self._cam_path, columns=[IMG_COL])[IMG_COL]
        return self._jpegs[int(self._rows[sorted_idx])].as_py()

    def free(self):
        self._jpegs = None


def sample_window_poses(seg: Segment, t_start: float):
    times = t_start + np.arange(N_POSES) * DT
    if times[0] < seg.pose_t_s[0] - 1e-6 or times[-1] > seg.pose_t_s[-1] + 1e-6:
        raise ValueError(f"window [{times[0]:.2f}, {times[-1]:.2f}] outside pose span")
    pos = np.column_stack([np.interp(times, seg.pose_t_s, seg.pos[:, i]) for i in range(3)])
    yaw = np.arctan2(np.interp(times, seg.pose_t_s, np.sin(seg.yaw)), np.interp(times, seg.pose_t_s, np.cos(seg.yaw)))
    pos, yaw = rebase_to_window_start(pos, yaw)
    pose = np.concatenate([pos, yaw_to_quat(yaw)], axis=1)
    return pose[:N_PAST], pose[N_PAST:]


def clip_frame_indices(seg: Segment, t0: float) -> list:
    want = t0 - 2.0 + np.arange(CLIP_FRAMES) / CLIP_FPS
    return [int(np.argmin(np.abs(seg.pose_t_s - w))) for w in want]


def decode_squish(jpeg: bytes, presentation=None) -> np.ndarray:
    import cv2
    from ...presentation import present
    return squash(present(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), presentation))

class WaymoSet(SetReader):
    """uuid = <segment>:<start frame> (0 or 84) fixes the window; poses and clip frames come from Segment over the
    provider's camera_image parquet, through sample_window_poses, clip_frame_indices and decode_squish."""

    def rows(self) -> list:
        return read_tsv(self.sources)

    def rel(self, r: dict) -> str:
        return r["gs_path"][len(BUCKET_ROOT):]   # validation/camera_image/<segment>.parquet

    def copy_command(self, gcloud: Path, gs_path: str, tmp: Path, config_dir: Path = None) -> tuple:
        """The copy command and child environment. `gcloud storage cp` is the only route: gsutil ignores the
        placed application-default credential and runs anonymously, so it is not a fallback. The binary is the
        pinned one, never the one on PATH. gcloud reads the placed file only through
        CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE, so set it from the default location when the caller has not. The file is
        never opened or printed here. config_dir, when given, becomes CLOUDSDK_CONFIG, so gcloud keeps its own state
        (token cache, properties) there and not beside the credential."""
        env = dict(os.environ)
        if config_dir is not None:
            env["CLOUDSDK_CONFIG"] = str(config_dir)
        cmd = [str(gcloud), "storage", "cp", gs_path, str(tmp)]
        adc = Path(os.environ.get("HOME", "~")).expanduser() / ".config/gcloud/application_default_credentials.json"
        if "CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE" not in env and adc.is_file():
            env["CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE"] = str(adc)
        if not getattr(self, "_said_route", False):
            say(f"waymo fetch via {gcloud}")
            self._said_route = True
        return cmd, env

    def fetch(self, poses_only: bool = False, gcloud: str = None, work: str = None, **opts) -> None:
        gcloud = gcloud_bin(gcloud)   # before any fetch
        # gcloud writes its token cache and properties into CLOUDSDK_CONFIG: a throwaway directory, removed afterwards,
        # so nothing lands in the default $HOME/.config/gcloud beside the placed credential.
        work = Path(work or self.raw.parent)
        work.mkdir(parents=True, exist_ok=True)
        config_dir = Path(tempfile.mkdtemp(prefix="gcloud-config-", dir=work))
        try:
            for r in self.rows():
                dst = self.raw / self.rel(r)
                if dst.exists() and dst.stat().st_size == int(r["bytes"]):
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                cmd, env = self.copy_command(gcloud, r["gs_path"], tmp, config_dir)
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                if proc.returncode != 0:
                    raise SystemExit(f"{' '.join(cmd[:3])} {r['gs_path']}: {proc.stderr[-300:]} (needs a credential that has "
                                     f"accepted the Waymo terms, placed at $HOME/.config/gcloud/application_default_credentials.json "
                                     f"or named by CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE)")
                os.replace(tmp, dst)
        finally:
            shutil.rmtree(config_dir, ignore_errors=True)

    def verify(self, poses_only: bool = False) -> dict:
        crc_mod = None
        for mod in ("google_crc32c", "crc32c"):
            try:
                crc_mod = importlib.import_module(mod)
                break
            except ImportError:
                pass
        bad, touched = [], []
        for r in self.rows():
            p = self.raw / self.rel(r)
            if not p.exists():
                bad.append(f"missing {self.rel(r)}")
                continue
            if p.stat().st_size != int(r["bytes"]):
                bad.append(f"size {self.rel(r)}: {p.stat().st_size} != {r['bytes']}")
                continue
            md5, sha, crc = hashlib.md5(), hashlib.sha256(), 0
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    md5.update(b)
                    sha.update(b)
                    if crc_mod is not None:
                        crc = crc_mod.extend(crc, b) if hasattr(crc_mod, "extend") else crc_mod.crc32c(b, crc)
            if md5.hexdigest() != r["md5_hex"]:
                bad.append(f"md5 {self.rel(r)}: {md5.hexdigest()} != {r['md5_hex']}")
            if crc_mod is not None and f"{crc:08x}" != r["crc32c_hex"]:
                bad.append(f"crc32c {self.rel(r)}: {crc:08x} != {r['crc32c_hex']}")
            touched.append({"path": self.rel(r), "bytes": int(r["bytes"]), "md5": md5.hexdigest(), "sha256": sha.hexdigest(),
                            "crc32c": f"{crc:08x}" if crc_mod is not None else "not checked (no crc32c module)"})
        return {"files": len(self.rows()), "problems": bad, "touched": touched}

    def open(self, work: Path, clips: bool = True) -> None:
        self._seg = (None, None)

    def segment(self, seg_id: str) -> Segment:
        if self._seg[0] != seg_id:
            if self._seg[1] is not None:
                self._seg[1].free()
            self._seg = (seg_id, Segment(self.raw / "validation" / "camera_image" / f"{seg_id}.parquet"))
        return self._seg[1]

    def window(self, row: dict):
        seg_id, start = row["uuid"].rsplit(":", 1)
        start = int(start)
        seg = self.segment(seg_id)
        if start + WINDOW_SPAN_FRAMES > seg.n_frames:
            raise ValueError(f"{row['uuid']}: {seg.n_frames} frames, short for a window at {start}")
        t_win = float(seg.pose_t_s[start])
        present, future = sample_window_poses(seg, t_win)
        idx = clip_frame_indices(seg, t_win + (N_PAST - 1) * DT)
        return present, future, {"segment": seg_id, "start_frame": start, "clip_frame_idx": idx}, (seg_id, idx)

    def frames(self, frame_ids) -> list:
        seg_id, idx = frame_ids
        seg = self.segment(seg_id)
        return [decode_squish(seg.jpeg(i), self.presentation) for i in idx]


def gcloud_bin(exe: str = None) -> Path:
    """The pinned gcloud, from the argument or RECUT_GCLOUD. PATH is never searched, as for ffmpeg."""
    from ..envs import gcloud
    exe = exe or os.environ.get("RECUT_GCLOUD") or gcloud()
    hint = ("python -m badas3.eval env build gcloud installs the pinned Cloud SDK (harness/env/python.json \"cloudsdk\")")
    if not exe:
        raise SystemExit(f"no gcloud: pass --opt gcloud=<the pinned SDK's bin/gcloud> or set RECUT_GCLOUD (the PATH gcloud "
                         f"is never used); {hint}")
    p = Path(exe)
    if not p.is_absolute() or not p.is_file() or not os.access(p, os.X_OK):
        raise SystemExit(f"gcloud must be an absolute path to an executable file, got {exe!r}; {hint}")
    return p


class WaymoLongSet(WaymoSet):
    """waymo-long (SEQUENCE, the 15 s ego-pose set): the 100 segments of ids/waymo-long.ids.parquet (the first 100 of the
    validation camera_image listing when the set was made), each as <segment>.mp4 (the FRONT JPEGs at their true mean
    rate, about 10 Hz, x264 preset fast crf 20, yuv420p) and <segment>_pose.npz: gt (N, 3) = (forward, right, up) of the
    vehicle_pose track relative to the first pose, gt_t seconds from the first pose. Reads
    validation/{camera_image,vehicle_pose}/<segment>.parquet in place; ids/waymo-long.sources.tsv pins them (same columns
    as waymo.sources.tsv). Code complete; not run end to end here."""

    def rows(self) -> list:
        want = {r["uuid"] for r in read_ids(self.adapter.ids_path(self.set_name))[0]}
        return [r for r in read_tsv(self.sources) if r["gs_path"].rsplit("/", 1)[-1][:-len(".parquet")] in want]

    def sequence(self, row: dict, set_dir: Path, exe: Path, overwrite: bool = False) -> None:
        import pandas as pd
        seg = row["uuid"]
        mp4, npz = set_dir / f"{seg}.mp4", set_dir / f"{seg}_pose.npz"
        if mp4.exists() and npz.exists() and not overwrite:
            return
        ci = pd.read_parquet(self.raw / "validation" / "camera_image" / f"{seg}.parquet", columns=[TS_COL, CAM_COL, IMG_COL])
        ci = ci[ci[CAM_COL] == FRONT_CAMERA_ID].sort_values(TS_COL)
        vp = pd.read_parquet(self.raw / "validation" / "vehicle_pose" / f"{seg}.parquet").sort_values(TS_COL)
        T = np.stack([np.array(x, dtype=np.float64).reshape(4, 4) for x in vp["[VehiclePoseComponent].world_from_vehicle.transform"]])
        ts = vp[TS_COL].to_numpy() / 1e6
        d = (T[:, :3, 3] - T[0, :3, 3]) @ T[0, :3, :3]
        np.savez(npz, gt=np.stack([d[:, 0], -d[:, 1], d[:, 2]], 1).astype(np.float32), gt_t=(ts - ts[0]).astype(np.float32))
        fps = 1.0 / np.median(np.diff(ci[TS_COL].to_numpy() / 1e6))
        tmp = mp4.with_name(mp4.name + ".tmp.mp4")
        p = subprocess.Popen([str(exe), "-y", "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-framerate", f"{fps:.3f}",
                              "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", str(tmp)],
                             stdin=subprocess.PIPE)
        for img in ci[IMG_COL]:
            p.stdin.write(img)
        p.stdin.close(); p.wait()
        if p.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {seg}")
        os.replace(tmp, mp4)


class Waymo(WindowAdapter):
    name = "waymo"
    sets = ("waymo", "waymo-long")
    sequence_sets = ("waymo-long",)
    reader = {"waymo": WaymoSet, "waymo-long": WaymoLongSet}
    source = "Waymo Open Dataset Perception v2.0.1, gs://waymo_open_dataset_v_2_0_1/validation/camera_image"
    access = "a Google credential whose account has accepted the Waymo terms; the pinned gcloud (fetch); about 73 GB (the 202 validation camera_image parquets, also for --poses-only)"
    licence = "Waymo Dataset License Agreement for Non-Commercial Use"


__all__ = ["Waymo", "WaymoSet", "WaymoLongSet", "Segment", "sample_window_poses", "clip_frame_indices", "decode_squish"]
