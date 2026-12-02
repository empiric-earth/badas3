"""Video I/O for the overlay: sequential decoding and an H.264 writer.

Only OpenCV is required. `decord` is used for decoding when installed (faster batch reads);
the writer pipes raw frames to ffmpeg (system binary or `imageio_ffmpeg`), which yields
H.264 / yuv420p / faststart files that every player opens; without ffmpeg it falls back to
OpenCV's writer.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_PathLike = "os.PathLike[str] | str"


def probe(path) -> Tuple[float, int, int, int]:
    """(fps, n_frames, height, width) of a video file, via OpenCV."""
    cap = cv2.VideoCapture(os.fspath(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path!r}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    return float(fps), n, h, w


def model_frame_indices(n_frames: int, src_fps: float, model_fps: float) -> np.ndarray:
    """Source-frame index of every model frame: model frame k is source frame round(k / model_fps * src_fps).
    The number of model frames covers the clip: floor((n - 1) / fps * model_fps) + 1."""
    n_model = int(np.floor((n_frames - 1) / src_fps * model_fps)) + 1
    return np.clip(np.round(np.arange(n_model) / model_fps * src_fps).astype(int), 0, n_frames - 1)


def iter_frames(path, indices: Optional[Sequence[int]] = None, bgr: bool = True) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (source_index, frame) sequentially; with `indices` (sorted) only those frames are yielded.
    Sequential reads make the result independent of container seeking accuracy."""
    want = None if indices is None else set(int(i) for i in indices)
    last = None if indices is None else max(want)
    cap = cv2.VideoCapture(os.fspath(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path!r}")
    i = 0
    try:
        while True:
            if last is not None and i > last:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if want is None or i in want:
                yield i, (frame if bgr else frame[:, :, ::-1])
            i += 1
    finally:
        cap.release()


def read_frames(path, indices: Sequence[int], bgr: bool = True) -> List[np.ndarray]:
    """The frames at `indices` (any order), decoded sequentially; uses decord when available."""
    idx = [int(i) for i in indices]
    try:
        import decord  # type: ignore
        vr = decord.VideoReader(os.fspath(path))
        arr = vr.get_batch(idx).asnumpy()                      # RGB
        return [a[:, :, ::-1] if bgr else a for a in arr]
    except Exception:
        got = dict(iter_frames(path, sorted(set(idx)), bgr=bgr))
        return [got[i] for i in idx]


class VideoWriter:
    """H.264 (libx264, yuv420p, +faststart) through an ffmpeg pipe; OpenCV mp4v fallback."""

    def __init__(self, path, width: int, height: int, fps: float, crf: int = 18, preset: str = "medium"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h, self.fps = int(width), int(height), float(fps)
        self._p = None
        self._cv = None
        exe = shutil.which("ffmpeg")
        if exe is None:
            try:
                import imageio_ffmpeg  # type: ignore
                exe = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                exe = None
        if exe is not None:
            self._p = subprocess.Popen(
                [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{self.w}x{self.h}",
                 "-pix_fmt", "bgr24", "-r", f"{self.fps:.6f}", "-i", "-", "-an", "-vcodec", "libx264", "-preset", preset,
                 "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE)
        else:
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (self.w, self.h))

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[0] != self.h or frame_bgr.shape[1] != self.w:
            raise ValueError(f"frame is {frame_bgr.shape[1]}x{frame_bgr.shape[0]}, writer expects {self.w}x{self.h}")
        if self._p is not None:
            self._p.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        else:
            self._cv.write(frame_bgr)

    def close(self) -> None:
        if self._p is not None:
            self._p.stdin.close()
            self._p.wait()
            self._p = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


__all__ = ["probe", "model_frame_indices", "iter_frames", "read_frames", "VideoWriter"]
