"""Argoverse 2 -> `av2-sensor` (150 windows) and `av2-tbv` (532 windows): the dataset knowledge and the adapter.

Official source: the public bucket s3://argoverse (anonymous, us-west-2). `fetch` downloads exactly the files
ids/<set>.sources.tsv pins (the pose feather of each log and the ring_front_center JPEGs the clips use; --poses-only: the
feathers) and writes each log's camera listing (`ring_front_center.names.txt`, sorted JPEG basenames) beside the camera
directory, which ids/<set>.listings.tsv pins: the window grid needs every frame timestamp, not just the clip frames.

2 s windows (per log, deterministic, non-overlapping; `place_windows` is the rule the published ids were made with):
  * the 10 Hz pose grid is every 2nd ring_front_center frame (exact 20.000 fps); every grid
    timestamp must have an EXACT city_SE3_egovehicle row (never interpolated);
  * window slots start at cam_ts[2] + w * 8.4 s snapped to the nearest frame; 84 grid poses,
    yaw-only rebase to the window start; uuid = <av2s|tbv>:<log>:<grid0_ns>, so grid0 fixes the window;
  * clip frames: nearest native frame to t0 - 2.0 + i / 8 s (alternating 3/2 stride, max snap
    25 ms), full 1550x2048 portrait frame squashed to 256x256 (`stretch_full`, the benchmark
    mode; `center_crop_1550` is the other mode the reference produced).
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..formats import N_PAST, N_POSES, rebase_to_window_start, squash, yaw_to_quat
from .base import SetReader, WindowAdapter, check_file, group_digest, read_tsv, say, sha256_file

BUCKET = "argoverse"
CAMERA = "ring_front_center"
FRAME_NS = 50_000_000
DT_FRAMES = 2
CLIP_FRAMES, CLIP_FPS = 16, 8.0
FIRST_GRID_IDX = 2
STRIDE_FRAMES = 168
DATASETS = {"sensor": ("datasets/av2/sensor/val", "av2_sensor_val_logs.txt", "av2s", "av2-sensor"),
            "tbv": ("datasets/av2/tbv", "av2_tbv_val_logs.txt", "tbv", "av2-tbv")}


def s3_client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED, max_pool_connections=32))


def s3_get(s3, key: str) -> bytes:
    return s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()


def list_camera_ts(s3, log_prefix: str) -> np.ndarray:
    ts, token = [], None
    prefix = f"{log_prefix}/sensors/cameras/{CAMERA}/"
    while True:
        kw = {"Bucket": BUCKET, "Prefix": prefix, "MaxKeys": 1000}
        if token:
            kw["ContinuationToken"] = token
        r = s3.list_objects_v2(**kw)
        ts += [int(o["Key"].rsplit("/", 1)[-1][:-4]) for o in r.get("Contents", []) if o["Key"].endswith(".jpg")]
        if not r.get("IsTruncated"):
            break
        token = r["NextContinuationToken"]
    return np.sort(np.asarray(ts, dtype=np.int64))


def quat_yaw_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


class LogPoses:
    """Deduped city_SE3_egovehicle with exact-timestamp lookup (float64)."""

    def __init__(self, table):
        t = {c: np.asarray(table[c].to_pylist(), dtype=np.float64) for c in ("qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m")}
        ts = np.asarray(table["timestamp_ns"].to_pylist(), dtype=np.int64)
        order = np.argsort(ts, kind="stable")
        ts = ts[order]
        keep = np.concatenate([[True], np.diff(ts) > 0])
        self.ts = ts[keep]
        self.q = np.column_stack([t[c][order][keep] for c in ("qw", "qx", "qy", "qz")])
        self.pos = np.column_stack([t[c][order][keep] for c in ("tx_m", "ty_m", "tz_m")])
        self._idx = {int(v): i for i, v in enumerate(self.ts)}

    def exact(self, ts_ns: np.ndarray):
        idx = np.asarray([self._idx[int(t)] for t in ts_ns])
        return self.pos[idx], quat_yaw_wxyz(self.q[idx])

    def has(self, ts_ns: int) -> bool:
        return int(ts_ns) in self._idx


def place_windows(cam_ts: np.ndarray):
    span_ns = (N_POSES - 1) * DT_FRAMES * FRAME_NS
    starts, w = [], 0
    while True:
        target = cam_ts[FIRST_GRID_IDX] + w * STRIDE_FRAMES * FRAME_NS
        j = int(np.argmin(np.abs(cam_ts - target)))
        if cam_ts[j] + span_ns > cam_ts[-1] or j < FIRST_GRID_IDX:
            break
        starts.append(j)
        w += 1
    return starts


def window_grid(cam_ts: np.ndarray, j: int) -> np.ndarray:
    want = cam_ts[j] + np.arange(N_POSES, dtype=np.int64) * DT_FRAMES * FRAME_NS
    idx = np.clip(np.searchsorted(cam_ts, want), 1, len(cam_ts) - 1)
    left_closer = (want - cam_ts[idx - 1]) < (cam_ts[idx] - want)
    grid = cam_ts[np.where(left_closer, idx - 1, idx)]
    if np.abs(grid - want).max() > 1_000_000:
        raise ValueError(f"grid frame missing/off-raster at start {j}")
    return grid


def clip_frame_ts(cam_ts: np.ndarray, t0_ns: int) -> np.ndarray:
    want = t0_ns - 2_000_000_000 + (np.arange(CLIP_FRAMES) * 1e9 / CLIP_FPS)
    idx = np.clip(np.searchsorted(cam_ts, want), 1, len(cam_ts) - 1)
    left_closer = (want - cam_ts[idx - 1]) < (cam_ts[idx] - want)
    got = cam_ts[np.where(left_closer, idx - 1, idx)]
    snap = np.abs(got - want)
    if len(np.unique(got)) != CLIP_FRAMES or snap.max() > 25_000_000:
        raise ValueError(f"clip frame missing near t0={t0_ns}: max snap {snap.max() / 1e6:.1f} ms")
    return got


def decode_frame(jpeg: bytes, mode: str, presentation=None) -> np.ndarray:
    import cv2
    from ...presentation import present
    img = present(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), presentation)
    if mode == "center_crop_1550":
        h, w = img.shape[:2]
        top = (h - w) // 2
        img = img[top:top + w]
    return squash(img)


LISTING = CAMERA + ".names.txt"   # beside the camera directory: sorted JPEG basenames, as listings.tsv hashes them


class AV2Set(SetReader):
    """The published id carries uuid = <prefix>:<log>:<grid0_ns> and window_idx only; grid0 fixes the window. The 84-pose
    grid and the 16 clip frames follow from grid0 and the camera listing through window_grid and clip_frame_ts."""

    def listings(self) -> list:
        return read_tsv(self.pin(".listings.tsv"))

    def listing_path(self, prefix: str) -> Path:
        return self.raw / prefix.rstrip("/").rsplit("/", 1)[0] / LISTING

    def fetch(self, poses_only: bool = False, **opts) -> None:
        s3 = s3_client()
        rows = read_tsv(self.sources)
        if poses_only:   # the feathers only: about 0.07 GB for both sets; the listings below are still written
            rows = [r for r in rows if not r["key"].endswith(".jpg")]

        def get(r):
            dst = self.raw / r["key"]
            if dst.exists() and dst.stat().st_size == int(r["bytes"]):
                return 0
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            s3.download_file(BUCKET, r["key"], str(tmp))
            os.replace(tmp, dst)
            return 1
        with ThreadPoolExecutor(32) as pool:
            n = sum(pool.map(get, rows))
        say(f"fetch: {n} of {len(rows)} objects downloaded from s3://{BUCKET} (anonymous)")
        for r in self.listings():
            prefix = r["prefix"].rstrip("/")
            names = [f"{int(t)}.jpg" for t in list_camera_ts(s3, prefix.rsplit("/", 3)[0])]
            p = self.listing_path(r["prefix"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(n + "\n" for n in sorted(names)))
        say(f"fetch: {len(self.listings())} camera listings written as <log>/sensors/cameras/{LISTING}")

    def verify(self, poses_only: bool = False) -> dict:
        rows, bad, touched = read_tsv(self.sources), [], []
        if poses_only:
            rows = [r for r in rows if not r["key"].endswith(".jpg")]
        for r in rows:
            check_file(self.raw, r["key"], r["bytes"], r["sha256"], bad, touched)
        for r in self.listings():
            p = self.listing_path(r["prefix"])
            if not p.exists():
                bad.append(f"missing listing {p.relative_to(self.raw)}")
                continue
            got = sha256_file(p)
            n = sum(1 for _ in open(p))
            if got != r["sha256_names"] or n != int(r["n_jpg"]):
                bad.append(f"listing {r['prefix']}: {n} names, sha256 {got}; pinned {r['n_jpg']}, {r['sha256_names']}")
            touched.append({"path": str(p.relative_to(self.raw)), "kind": "listing", "n_jpg": n, "sha256": got})
        return {"files": len(rows), "listings": len(self.listings()), "problems": bad, "touched": touched}

    def open(self, work: Path, clips: bool = True) -> None:
        self.prefix = DATASETS[SET_DATASET[self.set_name]][0]
        self._cam, self._poses = {}, {}

    def log(self, log_id: str):
        """(camera timestamps, LogPoses) of one log, from the local listing and feather."""
        if log_id not in self._cam:
            import pyarrow.feather as feather
            lp = self.raw / self.prefix / log_id
            names = (lp / "sensors" / "cameras" / LISTING).read_text().split()
            self._cam[log_id] = np.sort(np.asarray([int(n[:-4]) for n in names], dtype=np.int64))
            self._poses[log_id] = LogPoses(feather.read_table(lp / "city_SE3_egovehicle.feather"))
        return self._cam[log_id], self._poses[log_id]

    def window(self, row: dict):
        _, log_id, grid0 = row["uuid"].split(":")
        cam_ts, poses = self.log(log_id)
        hit = np.flatnonzero(cam_ts == int(grid0))
        if len(hit) != 1:
            raise ValueError(f"{row['uuid']}: grid0 {grid0} is not a {CAMERA} frame of the listing")
        grid = window_grid(cam_ts, int(hit[0]))
        pos, yaw = poses.exact(grid)
        t0 = int(grid[N_PAST - 1])
        need = clip_frame_ts(cam_ts, t0)
        pos_w, yaw_w = rebase_to_window_start(pos, yaw)
        pose = np.concatenate([pos_w, yaw_to_quat(yaw_w)], axis=1)
        frame_ids = [f"{self.prefix}/{log_id}/sensors/cameras/{CAMERA}/{int(t)}.jpg" for t in need]
        return pose[:N_PAST], pose[N_PAST:], {"log_id": log_id, "t0_ns": t0, "clip_frame_ns": [int(t) for t in need]}, frame_ids

    def frames(self, frame_ids) -> list:
        return [decode_frame((self.raw / k).read_bytes(), "stretch_full", self.presentation) for k in frame_ids]


SET_DATASET = {"av2-sensor": "sensor", "av2-tbv": "tbv"}


class AV2LongSet(SetReader):
    """av2-long: the 148 Sensor val logs of the published list (ids/av2-long.ids.parquet, uuid = log id; the 150 val logs
    less two, one of the 148 is 15.2 s after exact-pose matching: the list decides, no duration rule), every
    ring_front_center frame at native 20 Hz and resolution as <log>.mp4 (x264 preset fast, crf 20, yuv420p, image2pipe of
    the JPEGs at their mean rate), plus <log>.egomotion.offline.parquet with timestamp (us from the first frame), qx, qy,
    qz, qw, x, y, z: the exact-match poses of the frames rebased yaw-only to the first frame. ids/av2-long.sources.tsv pins
    every log as one group pin (`write_pins`, maintainer only)."""

    def log_ids(self) -> list:
        from .base import read_ids
        return [r["uuid"] for r in read_ids(self.adapter.ids_path(self.set_name))[0]]

    def fetch(self, poses_only: bool = False, **opts) -> None:
        s3 = s3_client()
        prefix = DATASETS["sensor"][0]
        keys = []
        for log_id in self.log_ids():
            keys.append(f"{prefix}/{log_id}/city_SE3_egovehicle.feather")
            if not poses_only:
                keys += [f"{prefix}/{log_id}/sensors/cameras/{CAMERA}/{int(t)}.jpg" for t in list_camera_ts(s3, f"{prefix}/{log_id}")]

        def get(k):
            dst = self.raw / k
            if dst.exists():
                return 0
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            s3.download_file(BUCKET, k, str(tmp))
            os.replace(tmp, dst)
            return 1
        with ThreadPoolExecutor(32) as pool:
            n = sum(pool.map(get, keys))
        say(f"fetch: {n} of {len(keys)} objects downloaded from s3://{BUCKET} (anonymous)")

    def files(self, log_id: str) -> list:
        d = self.raw / DATASETS["sensor"][0] / log_id
        return [d / "city_SE3_egovehicle.feather"] + sorted((d / "sensors" / "cameras" / CAMERA).glob("*.jpg"))

    def write_pins(self) -> Path:
        """Maintainer: write ids/av2-long.sources.tsv, one row per log: its feather and every ring_front_center JPEG as one
        group pin (base.group_digest)."""
        lines = ["set\tlog_id\tn_files\tbytes\tsha256"]
        for log_id in self.log_ids():
            g = group_digest(self.raw, self.files(log_id))
            lines.append(f"av2-long\t{log_id}\t{g['n_files']}\t{g['bytes']}\t{g['sha256']}")
        dst = (self.adapter.ids_dir or Path(__file__).resolve().parent / "ids") / "av2-long.sources.tsv"
        dst.write_text("\n".join(lines) + "\n")
        return dst

    def verify(self, poses_only: bool = False) -> dict:
        bad, touched = [], []
        for r in read_tsv(self.sources):
            files = self.files(r["log_id"])
            if not files[0].exists():
                bad.append(f"missing {r['log_id']}")
                continue
            if poses_only:
                files = files[:1]
                touched.append({"path": str(files[0].relative_to(self.raw)), "sha256": sha256_file(files[0])})
                continue
            g = group_digest(self.raw, files)
            if (g["n_files"], g["bytes"], g["sha256"]) != (int(r["n_files"]), int(r["bytes"]), r["sha256"]):
                bad.append(f"{r['log_id']}: {g['n_files']} files, {g['bytes']} bytes, {g['sha256']}; pinned {r['n_files']}, "
                           f"{r['bytes']}, {r['sha256']}")
            touched.append({"path": r["log_id"], **g})
        return {"files": sum(int(r["n_files"]) for r in read_tsv(self.sources)), "problems": bad, "touched": touched}

    def sequence(self, row: dict, set_dir: Path, exe: Path, overwrite: bool = False) -> None:
        import subprocess
        import pandas as pd
        import pyarrow.feather as feather
        log_id = row["uuid"]
        mp4, pq_path = set_dir / f"{log_id}.mp4", set_dir / f"{log_id}.egomotion.offline.parquet"
        if mp4.exists() and pq_path.exists() and not overwrite:
            return
        d = self.raw / DATASETS["sensor"][0] / log_id
        poses = LogPoses(feather.read_table(d / "city_SE3_egovehicle.feather"))
        cam = d / "sensors" / "cameras" / CAMERA
        cam_ts = np.sort(np.asarray([int(p.stem) for p in cam.glob("*.jpg")], dtype=np.int64))
        cam_ts = np.asarray([t for t in cam_ts if poses.has(t)], dtype=np.int64)
        if len(cam_ts) < 2:
            raise ValueError(f"{log_id}: no camera frame with an exact pose")
        pos, yaw = poses.exact(cam_ts)
        pos_w, yaw_w = rebase_to_window_start(pos, yaw)
        q = yaw_to_quat(yaw_w)
        df = pd.DataFrame({"timestamp": np.round((cam_ts - cam_ts[0]) / 1e3).astype(np.int64),
                           "qx": q[:, 0], "qy": q[:, 1], "qz": q[:, 2], "qw": q[:, 3],
                           "x": pos_w[:, 0], "y": pos_w[:, 1], "z": pos_w[:, 2]})
        fps = 1e9 / np.median(np.diff(cam_ts))
        tmp = mp4.with_name(mp4.name + ".tmp.mp4")
        p = subprocess.Popen([str(exe), "-y", "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-framerate", f"{fps:.3f}",
                              "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                              "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
        for t in cam_ts:
            p.stdin.write((cam / f"{int(t)}.jpg").read_bytes())
        p.stdin.close(); p.wait()
        if p.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {log_id}")
        os.replace(tmp, mp4)
        df.to_parquet(pq_path, index=False)


class AV2(WindowAdapter):
    name = "av2"
    sets = ("av2-sensor", "av2-tbv", "av2-long")
    sequence_sets = ("av2-long",)
    reader = {"av2-sensor": AV2Set, "av2-tbv": AV2Set, "av2-long": AV2LongSet}
    source = "Argoverse 2 Sensor and TbV val, s3://argoverse (anonymous, us-west-2)"
    access = "network only, no account; about 0.7 GB (av2-sensor), 0.8 GB (av2-tbv), 15 GB (av2-long); --poses-only about 0.07 GB"
    licence = "CC BY-NC-SA 4.0 (Argoverse 2 terms of use)"


__all__ = ["AV2", "AV2Set", "AV2LongSet", "LogPoses", "place_windows", "window_grid", "clip_frame_ts", "decode_frame", "DATASETS"]
