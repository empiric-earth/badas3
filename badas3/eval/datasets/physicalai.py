"""NVIDIA PhysicalAI-Autonomous-Vehicles -> `gold-eval-644` (644 windows), `chunk99-eval-100` (1200 windows) and
`gold-eval-644.4cam` (644 t0-anchored windows, poses only) and `nvidia-native` (the 100 chunk-99 clips at native
resolution, the ego-pose source): the dataset knowledge and the adapter.

Official source: the HF dataset nvidia/PhysicalAI-Autonomous-Vehicles (gated: the HF account must have accepted the
dataset licence). ids/<set>.sources.tsv pins each file (path, revision, bytes, sha256): the front-wide camera chunk zips
and the egomotion label zips that hold the set's clips. Poses need the camera zips too: t_cam0 is in each clip's
timestamps parquet. The zips are read in place; a clip's mp4 is extracted once into the work directory.

V3 windows (the recipe of benchmarks/future_trajectory/recut/physicalai_gt.json): label = <uuid>.egomotion.offline.parquet,
else <uuid>.egomotion.parquet; pose k of window w at t_cam0 + w + 0.1 k s, t_cam0 = the clip's first camera timestamp,
clamped to the label span; then formats.interp_poses and formats.rebase_se3_to_frame0, cast to float32. Clip frame i is
the camera frame whose timestamp is nearest t_cam0 + w + i / 8 s on the same clock (an exact tie takes the later frame),
decoded with formats.read_frames and resized with formats.squash (INTER_AREA). An anchor at 2.0 + w on the label clock
misses the published grid by 0.07-0.27 s, and an ffmpeg `-ss w, fps=8` cut lands about one source frame late, so
neither is used.

The t0-anchored cut (`gold-eval-644.4cam`, formats.T0; ids with a `t0_s` column): the ONLINE label
`<uuid>.egomotion.parquet`, t0 = t0_s on the label's own clock (timestamp / 1e6, absolute), 16 present poses
(t0 - 1.5 s ... t0) and 64 future poses (t0 + 0.1 s ... t0 + 6.4 s) at 0.1 s, `scipy` CubicSpline (not-a-knot) on
x, y, z and Slerp on the quaternions (physical_ai_av's interpolator), expressed in the frame at t0 (present[-1] =
identity, xyz + quat xyzw, w >= 0), cast to float32. The external planners ran gold-eval-644 at NVIDIA's fixed anchor,
5.1 s, on this cut; no frames are written for it.
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np

from ..formats import (CLIP_FPS, CLIP_FRAMES, DT, N_PAST, N_POSES, T0, ShortClipError, interp_poses, read_frames,
                       rebase_se3_to_frame0, squash)
from .base import SetReader, WindowAdapter, check_file, read_tsv, say

HF_REPO = "nvidia/PhysicalAI-Autonomous-Vehicles"
CAMERA = "camera_front_wide_120fov"
T0_SET = "gold-eval-644.4cam"


class PhysicalAISet(SetReader):
    clip_style = "uuid_w"

    def rows(self) -> list:
        return read_tsv(self.sources)

    def fetch(self, poses_only: bool = False, **opts) -> None:
        from huggingface_hub import hf_hub_download
        for r in self.rows():
            dst = self.raw / r["path"]
            if dst.exists() and dst.stat().st_size == int(r["bytes"]):
                continue
            say(f"fetch: {HF_REPO}@{r['revision'][:8]} {r['path']} ({int(r['bytes']) / 1e9:.2f} GB)")
            hf_hub_download(HF_REPO, r["path"], repo_type="dataset", revision=r["revision"], local_dir=str(self.raw))

    def verify(self, poses_only: bool = False) -> dict:
        bad, touched = [], []
        for r in self.rows():   # poses need the camera zips too: t_cam0 is in each clip's timestamps parquet
            check_file(self.raw, r["path"], r["bytes"], r["sha256"], bad, touched, revision=r["revision"])
        return {"files": len(self.rows()), "problems": bad, "touched": touched}

    def open(self, work: Path, clips: bool = True) -> None:
        import pandas as pd
        self._pd = pd
        self.member = {}
        for r in self.rows():
            if r["kind"] == "camera" or r["kind"].startswith("egomotion"):
                z = zipfile.ZipFile(self.raw / r["path"])
                for n in z.namelist():
                    self.member[n] = z
        self.src_dir = Path(work) / "physicalai" / self.adapter.source_set(self.set_name)
        self.src_dir.mkdir(parents=True, exist_ok=True)
        self._clip = {}

    def _read(self, name: str):
        return self._pd.read_parquet(io.BytesIO(self.member[name].read(name)))

    def _label(self, uuid: str):
        if uuid not in self._clip:
            for sub in ("egomotion.offline", "egomotion"):
                n = f"{uuid}.{sub}.parquet"
                if n in self.member:
                    df = self._read(n).sort_values("timestamp")
                    break
            else:
                raise KeyError(f"{uuid}: no egomotion label in the pinned zips")
            cam_t = self._read(f"{uuid}.{CAMERA}.timestamps.parquet")["timestamp"].to_numpy(np.int64)
            self._clip = {uuid: (sub, cam_t, df["timestamp"].to_numpy(np.float64) / 1e6,
                                 df[["x", "y", "z"]].to_numpy(np.float64), df[["qx", "qy", "qz", "qw"]].to_numpy(np.float64))}
        return self._clip[uuid]

    def window(self, row: dict):
        uuid, wi = row["uuid"], int(row["window_idx"])
        label, cam_t, t, xyz, q = self._label(uuid)
        t_cam0 = int(cam_t[0])
        tq = t_cam0 / 1e6 + wi + DT * np.arange(N_POSES)
        clamped = bool(tq[0] < t[0] or tq[-1] > t[-1])
        poses = rebase_se3_to_frame0(interp_poses(np.clip(tq, t[0], t[-1]), t, xyz, q)).astype(np.float32).astype(np.float64)
        want_us = t_cam0 + wi * 1_000_000 + np.round(np.arange(CLIP_FRAMES) * 1e6 / CLIP_FPS).astype(np.int64)
        # nearest frame; an exact tie goes to the later one, the rule of av2.clip_frame_ts and nuscenes.clip_frames
        j = np.clip(np.searchsorted(cam_t, want_us), 1, len(cam_t) - 1)
        idx = [int(i) for i in np.where(want_us - cam_t[j - 1] < cam_t[j] - want_us, j - 1, j)]
        if len(set(idx)) != CLIP_FRAMES:
            raise ValueError(f"{uuid} w{wi}: duplicate clip frame")
        extra = {"label": label, "t_cam0_us": t_cam0, "clamped": clamped, "clip_frame_idx": idx}
        return poses[:N_PAST], poses[N_PAST:], extra, (uuid, idx)

    def source(self, uuid: str) -> Path:
        name = f"{uuid}.{CAMERA}.mp4"
        src = self.src_dir / name
        if not src.exists():
            tmp = src.with_name(name + ".part")
            with self.member[name].open(name) as f, open(tmp, "wb") as g:
                while b := f.read(1 << 24):
                    g.write(b)
            os.replace(tmp, src)
        return src

    def frames(self, frame_ids) -> list:
        uuid, idx = frame_ids
        fr = read_frames(self.source(uuid), idx)
        if fr is None:
            raise ShortClipError(f"{uuid}: the video ends before frame {max(idx)}")
        return [squash(f) for f in fr]


class PhysicalAIT0Set(PhysicalAISet):
    """The t0-anchored cut (formats.T0): poses only, from the online label (see the module docstring)."""

    def window(self, row: dict):
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import Rotation, Slerp
        uuid, t0 = row["uuid"], float(row["t0_s"])
        name = f"{uuid}.egomotion.parquet"
        if name not in self.member:
            raise KeyError(f"{uuid}: no online egomotion label in the pinned zips")
        df = self._read(name).sort_values("timestamp")
        t = df["timestamp"].to_numpy(np.float64) / 1e6
        ts = t0 + DT * np.arange(-(T0.n_past - 1), T0.n_future + 1)
        if ts[0] < t[0] or ts[-1] > t[-1]:
            raise ValueError(f"{uuid}: t0 {t0} s needs the label over [{ts[0]:.2f}, {ts[-1]:.2f}] s, it spans [{t[0]:.2f}, {t[-1]:.2f}]")
        pos = CubicSpline(t, df[["x", "y", "z"]].to_numpy(np.float64))(ts)
        rot = Slerp(t, Rotation.from_quat(df[["qx", "qy", "qz", "qw"]].to_numpy(np.float64)))(ts)
        r0 = rot[T0.n_past - 1].inv()
        q = (r0 * rot).as_quat()
        q = np.where(q[:, 3:4] < 0, -q, q)
        poses = np.hstack([r0.apply(pos - pos[T0.n_past - 1]), q]).astype(np.float32).astype(np.float64)
        return poses[:T0.n_past], poses[T0.n_past:], {"t0_s": t0, "label": "egomotion"}, None

    def frames(self, frame_ids) -> list:
        raise ValueError(f"{T0_SET}: the 4cam frames are not rebuilt here (poses only)")


class PhysicalAINativeSet(PhysicalAISet):
    """nvidia-native (SEQUENCE): the 100 chunk-99 clips at native 1920x1080 30 fps as <uuid>.mp4 (the provider's file,
    unchanged) beside <uuid>.egomotion.offline.parquet (the offline label, else the online one; the provider's parquet).
    The 2 s ego-pose windows (2 per clip at 2.0 s and dur - 2.2 s) and the 15 s segments are cut at run time by
    formats.ClipWindows. Reads the pinned chunk-99 zips (ids/chunk99-eval-100.sources.tsv)."""

    def sequence(self, row: dict, set_dir: Path, exe: Path, overwrite: bool = False) -> None:
        uuid = row["uuid"]
        for src, dst in ((f"{uuid}.{CAMERA}.mp4", f"{uuid}.mp4"), (None, f"{uuid}.egomotion.offline.parquet")):
            if src is None:
                src = next((n for n in (f"{uuid}.egomotion.offline.parquet", f"{uuid}.egomotion.parquet") if n in self.member), None)
                if src is None:
                    raise KeyError(f"{uuid}: no egomotion label in the pinned zips")
            out = set_dir / dst
            if out.exists() and not overwrite:
                continue
            tmp = out.with_name(out.name + ".part")
            with self.member[src].open(src) as f, open(tmp, "wb") as g:
                while b := f.read(1 << 24):
                    g.write(b)
            os.replace(tmp, out)


class PhysicalAI(WindowAdapter):
    name = "physicalai"
    sets = ("gold-eval-644", "chunk99-eval-100", T0_SET, "nvidia-native")
    t0_sets = (T0_SET,)
    sequence_sets = ("nvidia-native",)
    reader = {"gold-eval-644": PhysicalAISet, "chunk99-eval-100": PhysicalAISet, T0_SET: PhysicalAIT0Set,
              "nvidia-native": PhysicalAINativeSet}
    source = f"HF dataset {HF_REPO} (gated), at the revision ids/<set>.sources.tsv pins"
    access = "an HF account that has accepted the dataset licence (HF_TOKEN or a cached login); about 21 GB of camera zips"
    licence = "NVIDIA Autonomous Vehicle Dataset License Agreement"

    def source_set(self, set_name: str) -> str:
        return {"nvidia-native": "chunk99-eval-100", T0_SET: "gold-eval-644"}.get(set_name, set_name)


__all__ = ["PhysicalAI", "PhysicalAISet", "PhysicalAIT0Set", "PhysicalAINativeSet", "T0_SET"]
