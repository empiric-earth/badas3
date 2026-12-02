"""KITTI odometry -> `kitti` (the 112 published 2 s windows) and `kitti-full` (whole drives 00-10): the dataset knowledge
and the adapter.

Official source: the KITTI odometry benchmark zips on s3.eu-central-1.amazonaws.com/avg-kitti (public, CC BY-NC-SA 3.0):
data_odometry_poses.zip and data_odometry_calib.zip (downloaded whole, pinned by sha256) and data_odometry_color.zip
(65 GB; only the left colour PNGs of the sequences a set needs are read, by HTTP range requests against the zip's central
directory; ids/kitti.sources.tsv pins each drive's PNGs as one group, base.group_digest). The raw tree keeps the zip member paths:
`dataset/sequences/<seq>/image_2/<frame>.png`, `dataset/poses/<seq>.txt`, `dataset/sequences/<seq>/{calib,times}.txt`.

`prepare` writes the layout the ego-pose readers take, per sequence (formats.read_frames reads the mp4):

    <out>/<set>/dataset/sequences/<seq>/image_2.mp4     10 Hz CFR, x264 crf 18, yuv420p (the reference encode)
    <out>/<set>/dataset/sequences/<seq>/{calib,times}.txt
    <out>/<set>/dataset/poses/<seq>.txt                   official GT (cam0, 3x4 per line)

The 2 s windows are the published ids (ids/kitti.ids.parquet: seq, anchor; uuid kitti:<seq>:<anchor>): sequences 00, 01,
03, 06, 07, 09, anchors 19, 99, 179, ... (8.0 s stride, at most 40 per sequence; `window_plan` is the rule they were made
with); 16 frames at indices a - 19 + round(k * 19 / 15), k = 0..15; GT xy at those frames in the anchor camera frame,
(forward, left) = (z, -x) of R_anchor^T (t - t_anchor). Frames go to the model at native 1241x376.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

from ..formats import Window, read_frames
from .base import SetReader, WindowAdapter, check_file, group_digest, read_ids, read_tsv, say, sha256_file

URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
ZIP_COLOR, ZIP_POSES, ZIP_CALIB = "data_odometry_color.zip", "data_odometry_poses.zip", "data_odometry_calib.zip"
ALL_SEQS = tuple(f"{i:02d}" for i in range(11))
WINDOW_SEQS = ("00", "01", "03", "06", "07", "09")
PER_SEQ, STRIDE_S = 40, 8.0
WIN_IDX = np.round(np.arange(16) * 19 / 15).astype(int)


def window_plan(gt_len: int, per_seq: int = PER_SEQ, stride_s: float = STRIDE_S) -> np.ndarray:
    """Anchor frame indices for one sequence with n frames: the rule the published ids were made with (maintainer)."""
    return np.arange(19, gt_len - 1, int(stride_s * 10))[:per_seq]


def window_gt(gt: np.ndarray, idxs: np.ndarray) -> np.ndarray:
    """(16, 2) (forward, left) GT at frame idxs in the anchor (last) camera frame."""
    a = int(idxs[-1])
    g = gt[idxs, :, 3]
    d = (g - g[-1]) @ gt[a, :3, :3]
    return np.stack([d[:, 2], -d[:, 0]], 1)


def kitti_windows(root, ids: Optional[Path] = None, limit: Optional[int] = None, with_frames: bool = True) -> Iterator[Window]:
    """The published 2 s windows (native frames, BGR) as ego-bench Windows, in id order, from a prepared `kitti` set."""
    root = Path(root)
    rows = read_ids(ids or KITTI().ids_path("kitti"))[0]
    frames, gt, n_out = {}, {}, 0
    for r in rows:
        seq, a = r["seq"], int(r["anchor"])
        if seq not in frames:
            frames.clear(); gt.clear()
            gt[seq] = np.loadtxt(root / "dataset" / "poses" / f"{seq}.txt").reshape(-1, 3, 4)
            frames[seq] = read_frames(root / "dataset" / "sequences" / seq / "image_2.mp4") if with_frames else None
        idxs = a - 19 + WIN_IDX
        yield Window(key=f"kitti:{seq}:{a}", dataset="kitti", frames=[frames[seq][i] for i in idxs] if with_frames else [],
                     t=(idxs - idxs[-1]) / 10.0, gt_xy=window_gt(gt[seq], idxs))
        n_out += 1
        if limit and n_out >= limit:
            return


class _RangeFile(io.RawIOBase):
    """A seekable read-only file over HTTP range requests with a read-ahead buffer (enough for zipfile)."""

    def __init__(self, url: str, block: int = 4 << 20):
        self.url, self.block, self.pos, self.buf, self.buf_at = url, block, 0, b"", -1
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.buf_at <= self.pos and self.pos + n <= self.buf_at + len(self.buf)):
            want = max(n, self.block)
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{min(self.pos + want, self.size) - 1}"})
            for attempt in range(5):   # a stalled range request is retried, never waited on forever
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        self.buf, self.buf_at = r.read(), self.pos
                    break
                except OSError:
                    if attempt == 4:
                        raise
        out = self.buf[self.pos - self.buf_at:self.pos - self.buf_at + n]
        self.pos += len(out)
        return out


class KittiSet(SetReader):
    """Both sets read the same pinned files; `kitti` needs the six window sequences, `kitti-full` all eleven."""

    def seqs(self) -> Sequence[str]:
        return WINDOW_SEQS if self.set_name == "kitti" else ALL_SEQS

    def rows(self) -> list:
        return [r for r in read_tsv(self.sources) if r["seq"] in ("*",) + tuple(self.seqs())]

    def pngs(self, seq: str) -> list:
        return sorted((self.raw / "dataset" / "sequences" / seq / "image_2").glob("*.png"))

    def fetch(self, poses_only: bool = False, workers: str = "32", **opts) -> None:
        for name in (ZIP_POSES, ZIP_CALIB):
            dst = self.raw / "_zips" / name
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(URL + name, str(dst) + ".part")
                os.replace(str(dst) + ".part", dst)
            with zipfile.ZipFile(dst) as z:
                for m in z.namelist():
                    if m.endswith((".txt",)) and not (self.raw / m).exists():
                        z.extract(m, self.raw)
        if poses_only:
            return
        local = threading.local()

        def zf():
            if not hasattr(local, "z"):
                local.z = zipfile.ZipFile(_RangeFile(URL + ZIP_COLOR))
            return local.z
        names = [m for m in zf().namelist() if m.endswith(".png") and m.split("/")[2] in self.seqs()
                 and m.split("/")[3] == "image_2"]

        def get(m):
            dst = self.raw / m
            if dst.exists() and dst.stat().st_size == zf().getinfo(m).file_size:
                return 0
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            tmp.write_bytes(zf().read(m))
            os.replace(tmp, dst)
            return 1
        with ThreadPoolExecutor(int(workers)) as pool:
            n = sum(pool.map(get, names))
        say(f"fetch: {n} of {len(names)} PNGs read from {ZIP_COLOR} by range requests")

    def write_pins(self) -> Path:
        """Maintainer: write ids/kitti.sources.tsv (seq, path, n_files, bytes, sha256): the two small zips whole (seq '*')
        and, per drive 00-10, its image_2 PNGs as one group pin (base.group_digest)."""
        lines = ["seq\tpath\tn_files\tbytes\tsha256"]
        for name in (ZIP_POSES, ZIP_CALIB):
            p = self.raw / "_zips" / name
            lines.append(f"*\t_zips/{name}\t1\t{p.stat().st_size}\t{sha256_file(p)}")
        for seq in ALL_SEQS:
            g = group_digest(self.raw, self.pngs(seq))
            lines.append(f"{seq}\tdataset/sequences/{seq}/image_2\t{g['n_files']}\t{g['bytes']}\t{g['sha256']}")
        dst = (self.adapter.ids_dir or Path(__file__).resolve().parent / "ids") / "kitti.sources.tsv"
        dst.write_text("\n".join(lines) + "\n")
        return dst

    def verify(self, poses_only: bool = False) -> dict:
        rows, bad, touched = self.rows(), [], []
        for r in rows:
            if r["seq"] == "*":
                check_file(self.raw, r["path"], r["bytes"], r["sha256"], bad, touched)
            elif not poses_only:
                g = group_digest(self.raw, self.pngs(r["seq"]))
                if (g["n_files"], g["bytes"], g["sha256"]) != (int(r["n_files"]), int(r["bytes"]), r["sha256"]):
                    bad.append(f"drive {r['seq']}: {g['n_files']} PNGs, {g['bytes']} bytes, {g['sha256']}; pinned {r['n_files']}, "
                               f"{r['bytes']}, {r['sha256']}")
                touched.append({"path": r["path"], **g})
        return {"files": len(rows), "problems": bad, "touched": touched}

    def sequence(self, row: dict, set_dir: Path, exe: Path, overwrite: bool = False) -> None:
        seq = row["uuid"]
        src, dst = self.raw / "dataset", set_dir / "dataset"
        (dst / "poses").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "poses" / f"{seq}.txt", dst / "poses" / f"{seq}.txt")
        out = dst / "sequences" / seq
        out.mkdir(parents=True, exist_ok=True)
        for f in ("calib.txt", "times.txt"):
            shutil.copyfile(src / "sequences" / seq / f, out / f)
        mp4 = out / "image_2.mp4"
        if mp4.exists() and not overwrite:
            return
        tmp = out / "image_2.tmp.mp4"
        r = subprocess.run([str(exe), "-y", "-hide_banner", "-loglevel", "error", "-framerate", "10", "-i",
                            str(src / "sequences" / seq / "image_2" / "%06d.png"), "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {seq}: {r.stderr[-300:]}")
        os.replace(tmp, mp4)


class KITTI(WindowAdapter):
    """Both sets are prepared as sequences (one mp4 per drive); the `kitti` id list then names the 2 s windows in them."""
    name = "kitti"
    sets = ("kitti", "kitti-full")
    sequence_sets = ("kitti", "kitti-full")
    reader = KittiSet
    source = "KITTI odometry benchmark zips, s3.eu-central-1.amazonaws.com/avg-kitti (public)"
    access = "network only, no account; PNGs read by range requests: about 9 GB (kitti), 22 GB (kitti-full)"
    licence = "CC BY-NC-SA 3.0"

    def source_set(self, set_name: str) -> str:
        return "kitti"

    def ids_path(self, set_name: str) -> Path:
        return super().ids_path("kitti")

    def sequence_rows(self, set_name: str, ids: Path) -> list:
        """`kitti`: the drives the window ids name; `kitti-full`: every drive 00-10."""
        seqs = ALL_SEQS if set_name == "kitti-full" else sorted({r["seq"] for r in read_ids(ids)[0]})
        return [{"uuid": s, "window_idx": 0} for s in seqs]


__all__ = ["KITTI", "KittiSet", "kitti_windows", "window_plan", "window_gt", "WIN_IDX", "WINDOW_SEQS", "ALL_SEQS"]
