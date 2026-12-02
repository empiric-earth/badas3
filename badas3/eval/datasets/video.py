"""Your own videos -> the BADAS window format: one file, a folder, or a list file, at any frame rate and resolution.

    python -m badas3.eval prepare video --raw clip.mp4      --out OUT --set video --ffmpeg BIN
    python -m badas3.eval prepare video --raw videos/       --out OUT --set video --ffmpeg BIN --stride 0.5
    python -m badas3.eval prepare video --raw batch.csv     --out OUT --set video --ffmpeg BIN --labels labels.csv
    python -m badas3.eval predict --root OUT --set video --out preds.jsonl          # per-window model outputs

Input (`--raw`)
  a video file        one clip; clip_id = the file name without its extension
  a directory         every *.mp4 / *.mov / *.avi / *.mkv / *.m4v below it, sorted by relative path; clip_id = the relative
                      path without its extension
  a list file         .txt: one video path per line; .csv: a `video` column plus the optional columns `clip_id`, `poses`,
                      `target`, `time_of_event`. Relative paths are relative to the list file.

Windows (the deterministic placement rule)
  Model frames are the source frames at index round(k * fps / 8) for k < int(n_frames / fps * 8), fps = the container's
  CAP_PROP_FPS (the risk task's resampling, badas3.eval.tasks.risk). A window is 16 consecutive model frames. The last
  window ends at the last model frame; the others step back by round(stride * 8) model frames (`--stride` seconds,
  default 1.0) while a full window fits. window_idx counts from the earliest window (0). The anchor of a window is
  t0 = (k_last + 1) / 8 s on the video clock, so its pixels span [t0 - 2.0 s, t0) as in every V3 set. Each frame is
  squashed to 256x256 with cv2 INTER_AREA (after the presentation of `--profile`, when one is given: badas3.profile) and
  the 16 are encoded with `encoder.encode_clip` (the pinned ffmpeg and the
  x264 options of the published nuScenes clips): the same bytes the benchmark sets go through.

Ground-truth ego poses (optional: trajectory, ego pose 2 s, speed)
  Per video, a `poses` column of the list file, else a sidecar `<video stem>.poses.csv` or `.poses.parquet` next to the
  video. Columns `t, x, y, yaw` (planar, metres and radians) or `t, x, y, z, qx, qy, qz, qw` (full SE(3)); t in seconds
  on the video clock (frame i is at i / fps), any rate, sorted. Per window the 84 poses at t0 - 1.9 + 0.1 k are
  interpolated (linear positions, slerp rotations) and rebased to the window-start pose with the full SE(3), exactly
  the V3 contract. A file with the columns `t, speed_mps` alone (sidecar `<video stem>.speeds.csv`) is a SPEED LABEL: it is
  read as a straight track at that speed, which gives each window its sensor speed (the speed task, the `speed`
  calibration of a source profile) and nothing else: trajectory and pose scores against it mean nothing. A window whose [t0 - 1.9, t0 + 6.4] s is not covered by the track gets no GT. When any video has poses,
  the manifest holds only the windows with GT (the others are listed in the report); without poses every window is
  written with identity placeholder poses and `has_gt` false, for inference only.

Labels (optional: collision risk)
  `--labels FILE` (CSV: clip_id, target 0/1, time_of_event s or empty) or the list file's `target` / `time_of_event`
  columns. With labels, prepare also writes OUT/<set>/clips.parquet (the CLIP format, linked to your files), so
  `python -m badas3.eval risk run --set video --data OUT --out R` scores them with the published risk protocol.

The report (OUT/<set>/prepare_report.json) pins each input's size and sha256, its fps and frame count, the window
counts and the encoder; the same inputs and binary give a byte-identical manifest and clips.
"""
from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .base import WINDOW, Adapter, PrepareReport, say, sha256_file

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
MODEL_FPS = 8
WIN = 16
X264_FROM = "nuscenes"         # the published set whose x264 options user clips are encoded with


def model_frame_indices(n_frames: int, fps: float) -> List[int]:
    """Source frame index of every model frame: round(k * fps / 8) for k < int(n_frames / fps * 8)."""
    if fps <= 0 or n_frames <= 0:
        return []
    return [int(round(k * fps / MODEL_FPS)) for k in range(int(n_frames / fps * MODEL_FPS))]


def place_windows(n_model: int, stride_s: float = 1.0) -> List[int]:
    """Last model frame of every window, ascending: n_model - 1, n_model - 1 - s, ... while >= 15 (s = round(8 stride))."""
    step = max(1, int(round(stride_s * MODEL_FPS)))
    ends = list(range(n_model - 1, WIN - 2, -step))
    return ends[::-1]


def read_track(path: Path) -> Dict[str, np.ndarray]:
    """A pose file -> {"t", "pos" (N, 3), "quat" (N, 4) xyzw}; planar (t, x, y, yaw) or SE(3) (t, x, y, z, qx..qw)."""
    from .. import formats
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        df = pd.read_parquet(path)
        cols = {c: df[c].to_numpy(np.float64) for c in df.columns}
    else:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"{path}: no poses")
        cols = {c: np.asarray([float(r[c]) for r in rows]) for c in rows[0]}
    if "t" not in cols:
        raise ValueError(f"{path}: needs a column t (seconds on the video clock)")
    t = cols["t"]
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{path}: t must be strictly increasing")
    if "speed_mps" in cols and "x" not in cols:           # a speed label: a straight track at that speed
        x = np.concatenate([[0.0], np.cumsum(0.5 * (cols["speed_mps"][1:] + cols["speed_mps"][:-1]) * np.diff(t))])
        cols.update(x=x, y=np.zeros_like(t), yaw=np.zeros_like(t))
    if all(c in cols for c in ("qx", "qy", "qz", "qw")):
        quat = np.column_stack([cols[c] for c in ("qx", "qy", "qz", "qw")])
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        z = cols.get("z", np.zeros_like(t))
    elif "yaw" in cols:
        quat = formats.yaw_to_quat(cols["yaw"])
        z = cols.get("z", np.zeros_like(t))
    else:
        raise ValueError(f"{path}: needs yaw, or qx, qy, qz, qw")
    return {"t": t, "pos": np.column_stack([cols["x"], cols["y"], z]), "quat": quat}


def window_poses(track: Dict[str, np.ndarray], t0: float):
    """(present (20, 7), future (64, 7)) in the window frame, or None when the track does not cover the window."""
    from .. import formats
    tq = t0 - formats.SPAN_S + formats.DT * np.arange(formats.N_POSES)
    if tq[0] < track["t"][0] - 1e-9 or tq[-1] > track["t"][-1] + 1e-9:
        return None
    pose = formats.rebase_se3_to_frame0(formats.interp_poses(tq, track["t"], track["pos"], track["quat"]))
    pose[0] = [0, 0, 0, 0, 0, 0, 1]                      # exact identity (the rebase leaves float noise)
    return pose[:formats.N_PAST], pose[formats.N_PAST:]


def placeholder_poses():
    from .. import formats
    present = np.zeros((formats.N_PAST, 7)); present[:, 6] = 1.0
    future = np.zeros((formats.N_FUTURE, 7)); future[:, 6] = 1.0
    return present, future


def safe_id(clip_id: str) -> str:
    """A clip_id usable as a file name: path separators become `__`, other unsafe characters `_`."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", clip_id.replace("/", "__"))


def _label(v: Optional[str], cast):
    return None if v in (None, "") else cast(v)


class VideoAdapter(Adapter):
    name = "video"
    sets = ("video",)
    kind = WINDOW
    source = "your own video files (a file, a folder or a list file given as --raw)"
    access = "nothing to download; any fps and resolution cv2 can decode"
    licence = "yours"

    # ------------------------------------------------------------------ inputs
    def inputs(self, raw: Path) -> List[dict]:
        """Rows {clip_id, path, poses, target, time_of_event} in a fixed order (see the module docstring)."""
        raw = Path(raw)
        if raw.is_dir():
            files = sorted(p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT)
            return [{"clip_id": p.relative_to(raw).with_suffix("").as_posix(), "path": p} for p in files]
        if raw.suffix.lower() in VIDEO_EXT:
            return [{"clip_id": raw.stem, "path": raw}]
        if raw.suffix.lower() == ".txt":
            lines = [ln.strip() for ln in raw.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
            return [{"clip_id": Path(ln).with_suffix("").as_posix(), "path": (raw.parent / ln)} for ln in lines]
        if raw.suffix.lower() == ".csv":
            out = []
            with open(raw, newline="") as f:
                for r in csv.DictReader(f):
                    p = raw.parent / r["video"]
                    out.append({"clip_id": r.get("clip_id") or Path(r["video"]).with_suffix("").as_posix(), "path": p,
                                "poses": (raw.parent / r["poses"]) if r.get("poses") else None,
                                "target": _label(r.get("target"), int), "time_of_event": _label(r.get("time_of_event"), float)})
            return out
        raise ValueError(f"{raw}: not a video ({', '.join(VIDEO_EXT)}), a directory, or a .txt / .csv list file")

    @staticmethod
    def pose_file(row: dict) -> Optional[Path]:
        if row.get("poses"):
            return Path(row["poses"])
        for ext in (".poses.csv", ".poses.parquet", ".speeds.csv"):
            p = Path(row["path"]).with_suffix(ext)
            if p.is_file():
                return p
        return None

    @staticmethod
    def read_labels(path: Path) -> Dict[str, dict]:
        with open(path, newline="") as f:
            return {r["clip_id"]: {"target": int(r["target"]), "time_of_event": _label(r.get("time_of_event"), float)}
                    for r in csv.DictReader(f)}

    # ------------------------------------------------------------------ contract
    def fetch(self, raw: Path, set_name: str = "video", poses_only: bool = False, **opts) -> None:
        self.check_set(set_name)
        say("video: your own files, nothing to fetch")

    def check(self, raw: Path, set_name: str = "video", poses_only: bool = False) -> dict:
        """Every input exists, decodes (fps > 0) and is long enough for one window; touched pins its bytes and sha256."""
        from .. import formats
        self.check_set(set_name)
        t = time.time()
        bad, touched = [], []
        try:
            rows = self.inputs(raw)
        except (OSError, ValueError, KeyError) as e:
            return {"problems": [f"{type(e).__name__}: {e}"], "touched": [], "ok": False, "wall_s": 0.0}
        if not rows:
            bad.append(f"no video under {raw}")
        for r in rows:
            p = Path(r["path"])
            if not p.is_file():
                bad.append(f"missing {p}")
                continue
            try:
                info = formats.video_info(p)
            except FileNotFoundError as e:
                bad.append(str(e))
                continue
            n_model = len(model_frame_indices(info["n_frames"], info["fps"]))
            if n_model < WIN:
                bad.append(f"{r['clip_id']}: {n_model} model frames at 8 fps, a window needs {WIN} (2.0 s)")
            pf = self.pose_file(r)
            touched.append({"clip_id": r["clip_id"], "path": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p),
                            **info, "poses": None if pf is None else {"path": pf.name, "sha256": sha256_file(pf)}})
        return {"problems": bad, "touched": touched, "ok": not bad, "wall_s": round(time.time() - t, 1)}

    def prepare(self, raw: Path, out: Path, set_name: str = "video", poses_only: bool = False, ffmpeg: Optional[str] = None,
                stride: float = 1.0, labels: Optional[Path] = None, limit: Optional[int] = None,
                overwrite: bool = False, profile=None, **_) -> PrepareReport:
        """Check the inputs, then write OUT/<set>/manifest.parquet + clips/ (V3) and, with labels, clips.parquet (CLIP)."""
        import cv2
        from .. import formats
        from . import encoder
        from .risk_clips import write_clip_set
        self.check_set(set_name)
        t_start = time.time()
        raw, out = Path(raw), Path(out)
        set_dir = out / set_name
        stride = float(stride)
        rows = self.inputs(raw)[:limit] if limit else self.inputs(raw)
        rep = PrepareReport(self.name, set_name, expected=0, poses_only=poses_only)
        if raw.is_file() and raw.suffix.lower() in (".txt", ".csv"):
            rep.pin_ids(raw)
        v = self.check(raw, set_name)
        rep.verify = {k: v[k] for k in v if k != "touched"}
        rep.sources_touched, rep.verified_sources = v["touched"], len(v["touched"])
        if not v["ok"]:
            rep.write(set_dir)
            raise SystemExit(f"video: {len(v['problems'])} inputs unusable: " + "; ".join(v["problems"][:5]))
        exe = x264 = None
        if not poses_only:
            exe = encoder.ffmpeg_bin(ffmpeg)
            x264 = encoder.x264_settings(X264_FROM)
            try:
                pin = encoder.encoder_pin(exe)
            except SystemExit as e:          # your clips have no published bytes to match: record, do not stop
                pin = {"sha256": sha256_file(exe), "matches_pin": False, "note": str(e)[:200]}
            rep.encoder = {"ffmpeg": exe.name, **pin, "version": encoder.ffmpeg_version(exe),
                           "x264": {k: v for k, v in x264.items() if k != "sei_expected"}}
        lab = self.read_labels(Path(labels)) if labels else {}
        tracks = {r["clip_id"]: self.pose_file(r) for r in rows}
        gt_mode = any(p is not None for p in tracks.values())
        say(f"video: {len(rows)} inputs, stride {stride} s, " + ("GT poses given: windows with GT only" if gt_mode else
                                                                  "no GT poses: placeholder poses, inference only"))
        writer = formats.WindowWriter(set_dir, clip_style="uuid_w", resume=False)
        from ...profile import SourceProfile
        profile = profile if profile is not None else SourceProfile(name=set_name)         # none given: the plain squash
        pres = profile.presenter()
        per_video, no_gt, clip_rows = [], [], []
        for r in rows:
            p = Path(r["path"])
            info = formats.video_info(p)
            idx = model_frame_indices(info["n_frames"], info["fps"])
            ends = place_windows(len(idx), stride)
            rep.expected += len(ends)
            track = read_track(tracks[r["clip_id"]]) if tracks[r["clip_id"]] is not None else None
            plan = []
            for j, k_last in enumerate(ends):
                t0 = (k_last + 1) / MODEL_FPS
                poses = window_poses(track, t0) if track is not None else None
                if gt_mode and poses is None:
                    no_gt.append(f"{r['clip_id']}:{j}")
                    continue
                plan.append((j, k_last, t0, poses))
            frames = self._model_frames(p, sorted({idx[k] for _, kl, _, _ in plan for k in range(kl - WIN + 1, kl + 1)}),
                                        cv2, pres) if (plan and exe is not None) else {}
            uid = safe_id(r["clip_id"])
            for j, k_last, t0, poses in plan:
                present, future = poses if poses is not None else placeholder_poses()
                src = [idx[k] for k in range(k_last - WIN + 1, k_last + 1)]
                extra = {"clip_id": r["clip_id"], "t0_s": t0, "clip_frames": src, "has_gt": poses is not None,
                         "source_fps": info["fps"]}
                row = writer.add_poses_only(uid, j, present, future, extra=extra)
                if exe is not None:
                    dst = set_dir / row["mp4_path"]
                    if overwrite or not dst.exists():
                        encoder.encode_clip([frames[i] for i in src], dst, exe, x264)
            per_video.append({"clip_id": r["clip_id"], "fps": info["fps"], "n_frames": info["n_frames"],
                              "width": info["width"], "height": info["height"], "n_model_frames": len(idx),
                              "windows": len(ends), "written": len(plan), "poses": tracks[r["clip_id"]] is not None})
            y = r if r.get("target") is not None else lab.get(r["clip_id"])
            if y is not None:
                clip_rows.append({"clip_id": r["clip_id"], "upstream": uid + p.suffix.lower(), "path": p,
                                  "target": int(y["target"]), "time_of_event": y.get("time_of_event"), "group": None,
                                  "usage": None, "lead_group": None, "synth_source": None})
        writer.flush()
        if clip_rows:
            if len(clip_rows) != len(rows):
                raise SystemExit(f"video: labels for {len(clip_rows)} of {len(rows)} clips; label every clip or none")
            inputs = set_dir / "_inputs"                 # one link per input, so the CLIP links resolve to your files
            inputs.mkdir(parents=True, exist_ok=True)
            for c in clip_rows:
                link = inputs / c["upstream"]
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(Path(c.pop("path")).resolve())
            write_clip_set(set_dir, inputs, clip_rows)
        rep.built = len(writer.rows)
        rep.tier_a = {"rule": "windows per the placement rule; with GT poses only the windows the track covers",
                      "n_planned": rep.expected, "n_written": rep.built, "no_gt": no_gt, "exact": True}
        if gt_mode and rep.built:                     # a window the track does not cover is not a failure of the inputs
            rep.expected = rep.built
        rep.notes = {"profile": {**profile.to_dict(), "calibration": {}}, "stride_s": stride, "placement": "last window ends at the last model frame; step round(8 stride)",
                     "gt_poses": gt_mode, "labels": len(clip_rows), "videos": per_video}
        rep.wall_s = round(time.time() - t_start, 1)
        rep.write(set_dir)
        say(f"video: {rep.built} windows from {len(rows)} videos" + (f", {len(no_gt)} without GT" if no_gt else "")
            + (f", {len(clip_rows)} labelled clips" if clip_rows else ""))
        return rep

    @staticmethod
    def _model_frames(path: Path, want: List[int], cv2, presentation=None) -> Dict[int, np.ndarray]:
        """The wanted source frames, decoded once by the shared frame pipeline (badas3.pipeline.FrameSource: sequential
        grab / retrieve, the same frames as a plain cv2 read), presented when the profile asks, and squashed to 256x256
        with INTER_AREA (BGR)."""
        from ...pipeline import FrameSource
        from ...presentation import present
        from ..formats import squash
        order = sorted(set(want))
        need = set(order)
        got = {order[k]: squash(present(f, presentation)) for k, _, f in FrameSource(path, indices=order, backend="cv2", prefetch=8)}
        short = need - set(got)
        if short:
            raise ValueError(f"{path}: frames {sorted(short)[:3]} not decodable (the container reports more frames than it has)")
        return got
