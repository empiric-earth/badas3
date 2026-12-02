"""BADAS-3.0 video processor: frames in, `pixel_values_videos` out.

The model's input contract (every head shares it):

  * 16 RGB frames sampled at 8 Hz, END-anchored: the last frame is "now" and the
    window covers the preceding 1.875 s.
  * each frame squashed to 256x256 with cv2 INTER_AREA (plain resize, aspect
    ratio not preserved, no letterbox, no crop),
  * x / 255, then (x - mean) / std per channel with the ImageNet statistics,
  * tensor layout (B, 3, 16, 256, 256) float32.

This reproduces the benchmark pipeline exactly: cv2 INTER_AREA on uint8 frames
followed by torch ((x / 255 - mean) / std). Float inputs in [0, 1] are rounded
back to uint8 first so every input takes the same numeric path.
"""
from __future__ import annotations

import os
from collections import deque
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature

from ._streams import graph_capture, new_stream
from .configuration_badas3 import BADAS3Config

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_PathLike = Union[str, "os.PathLike[str]"]


class BADAS3VideoProcessor(BaseImageProcessor):
    """Turns a 16-frame window (or a batch of windows) into `pixel_values_videos`.

    Construct from a `BADAS3Config` or from keyword arguments. Plain python
    attributes only, so `save_pretrained` / `from_pretrained` round-trip through
    preprocessor_config.json.
    """

    model_input_names = ["pixel_values_videos"]

    def __init__(
        self,
        config: Optional[BADAS3Config] = None,
        num_frames: int = 16,
        fps: float = 8.0,
        image_size: int = 256,
        image_mean: Sequence[float] = _IMAGENET_MEAN,
        image_std: Sequence[float] = _IMAGENET_STD,
        resize_mode: str = "squash_area",
        window_anchor: str = "end",
        **kwargs: Any,
    ):
        if config is not None:
            num_frames, fps, image_size = config.num_frames, config.fps, config.image_size
            image_mean, image_std = config.image_mean, config.image_std
            resize_mode, window_anchor = config.resize_mode, config.window_anchor
        super().__init__(**kwargs)
        if resize_mode != "squash_area":
            raise ValueError(f"only resize_mode='squash_area' is supported, got {resize_mode!r}")
        if window_anchor != "end":
            raise ValueError(f"only window_anchor='end' is supported, got {window_anchor!r}")
        self.num_frames = int(num_frames)
        self.fps = float(fps)
        self.image_size = int(image_size)
        self.image_mean = [float(x) for x in image_mean]
        self.image_std = [float(x) for x in image_std]
        self.resize_mode = resize_mode
        self.window_anchor = window_anchor

    # ------------------------------------------------------------------ public API
    def __call__(self, frames: Any, return_tensors: str = "pt", **kwargs: Any) -> BatchFeature:
        """Preprocess one window or a batch of windows.

        `frames` may be:
          * a list / array of `num_frames` HxWx3 uint8 RGB frames,
          * a numpy array (16, H, W, 3) uint8 (or float in [0, 1]),
          * a torch tensor (16, 3, H, W) or (3, 16, H, W), uint8 or float in [0, 1],
          * a path to a video file: the LAST 16 frames sampled at 8 Hz relative to
            the final frame are used (windows are END-anchored),
          * a list of any of the above (a batch), or a 5-D array / tensor with a
            leading batch dimension.
        `profile=` (a badas3.profile.SourceProfile): each frame is presented as the source's profile says before
        the resize (lens-matched or generic canvas); without it the frame goes straight to the square.
        Returns a `BatchFeature` with `pixel_values_videos` of shape
        (B, 3, num_frames, image_size, image_size) float32.
        """
        windows = self._as_window_list(frames)
        pres = kwargs["profile"].presenter() if kwargs.get("profile") is not None else None
        out = np.stack([self._preprocess_window(w, pres) for w in windows], 0)  # (B, 3, T, S, S)
        return BatchFeature(data={"pixel_values_videos": out}, tensor_type=return_tensors)

    def preprocess(self, images: Any, **kwargs: Any) -> BatchFeature:  # BaseImageProcessor hook
        return self.__call__(images, **kwargs)

    # ------------------------------------------------------------------ numeric core
    def normalize_np(self, video_uint8: np.ndarray) -> np.ndarray:
        """(T, S, S, 3) uint8 RGB, already resized -> (3, T, S, S) float32 normalised."""
        x = torch.from_numpy(np.ascontiguousarray(video_uint8)).permute(3, 0, 1, 2).float().div_(255.0)
        mean = torch.tensor(self.image_mean, dtype=torch.float32).view(3, 1, 1, 1)
        std = torch.tensor(self.image_std, dtype=torch.float32).view(3, 1, 1, 1)
        return x.sub_(mean).div_(std).numpy()

    def resize_frame(self, frame_hwc_uint8: np.ndarray) -> np.ndarray:
        """HxWx3 uint8 -> SxSx3 uint8 with cv2 INTER_AREA (the model's resize contract)."""
        s = self.image_size
        if frame_hwc_uint8.shape[0] == s and frame_hwc_uint8.shape[1] == s:
            return frame_hwc_uint8
        return cv2.resize(frame_hwc_uint8, (s, s), interpolation=cv2.INTER_AREA)

    def _preprocess_window(self, window: Any, presentation=None) -> np.ndarray:
        frames = self._window_to_uint8_frames(window)                 # list of HxWx3 uint8 RGB
        if presentation is not None:
            frames = [presentation.apply(f) for f in frames]
        if len(frames) != self.num_frames:
            raise ValueError(f"a window must have exactly {self.num_frames} frames, got {len(frames)}")
        resized = np.stack([self.resize_frame(f) for f in frames], 0)
        return self.normalize_np(resized)

    # ------------------------------------------------------------------ input parsing
    def _as_window_list(self, frames: Any) -> list:
        if isinstance(frames, (str, os.PathLike)):
            return [frames]
        if isinstance(frames, torch.Tensor):
            if frames.ndim == 5:
                return list(frames)
            return [frames]
        if isinstance(frames, np.ndarray):
            if frames.ndim == 5:
                return list(frames)
            return [frames]
        if isinstance(frames, (list, tuple)):
            if len(frames) == 0:
                raise ValueError("empty input")
            first = frames[0]
            if isinstance(first, (str, os.PathLike)):
                return list(frames)
            if isinstance(first, (list, tuple)):
                return list(frames)
            if isinstance(first, (np.ndarray, torch.Tensor)):
                if first.ndim == 3:                                       # a list of frames: one window
                    return [frames]
                return list(frames)                                       # a list of windows
        raise TypeError(f"unsupported input type {type(frames)!r}")

    def _window_to_uint8_frames(self, window: Any) -> list:
        if isinstance(window, (str, os.PathLike)):
            return self.read_video_window(window)
        if isinstance(window, (list, tuple)):
            return [self._frame_to_uint8_hwc(f) for f in window]
        if isinstance(window, torch.Tensor):
            window = window.detach().cpu()
            if window.ndim != 4:
                raise ValueError(f"expected a 4-D video tensor, got shape {tuple(window.shape)}")
            if window.shape[0] == 3 and window.shape[1] != 3:             # (3, T, H, W) -> (T, 3, H, W)
                window = window.permute(1, 0, 2, 3)
            if window.shape[1] == 3:                                      # (T, 3, H, W) -> (T, H, W, 3)
                window = window.permute(0, 2, 3, 1)
            window = self._to_uint8(window).numpy()
            return [window[i] for i in range(window.shape[0])]
        if isinstance(window, np.ndarray):
            if window.ndim != 4:
                raise ValueError(f"expected a 4-D video array, got shape {window.shape}")
            if window.shape[-1] != 3:
                if window.shape[0] == 3:
                    window = window.transpose(1, 2, 3, 0)
                elif window.shape[1] == 3:
                    window = window.transpose(0, 2, 3, 1)
                else:
                    raise ValueError(f"cannot find the RGB channel axis in shape {window.shape}")
            window = self._to_uint8(torch.from_numpy(np.ascontiguousarray(window))).numpy()
            return [window[i] for i in range(window.shape[0])]
        raise TypeError(f"unsupported window type {type(window)!r}")

    @staticmethod
    def _to_uint8(x: torch.Tensor) -> torch.Tensor:
        """uint8 stays; floats in [0, 1] are scaled by 255 and rounded (exact inverse of x / 255)."""
        if x.dtype == torch.uint8:
            return x
        if x.is_floating_point():
            if float(x.max()) > 1.0 + 1e-6:
                raise ValueError("float frames must be in [0, 1]; pass uint8 for 0..255 data")
            return x.mul(255.0).round().clamp_(0, 255).to(torch.uint8)
        return x.clamp(0, 255).to(torch.uint8)

    def _frame_to_uint8_hwc(self, frame: Any) -> np.ndarray:
        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu()
            if frame.ndim == 3 and frame.shape[0] == 3 and frame.shape[-1] != 3:
                frame = frame.permute(1, 2, 0)
            return self._to_uint8(frame).numpy()
        frame = np.asarray(frame)
        if frame.ndim != 3:
            raise ValueError(f"a frame must be HxWx3, got shape {frame.shape}")
        if frame.shape[-1] != 3 and frame.shape[0] == 3:
            frame = frame.transpose(1, 2, 0)
        if frame.dtype != np.uint8:
            frame = self._to_uint8(torch.from_numpy(np.ascontiguousarray(frame))).numpy()
        return np.ascontiguousarray(frame)

    # ------------------------------------------------------------------ video decoding
    def read_video_window(self, path: _PathLike) -> list:
        """Decode a video with cv2 and return the last `num_frames` RGB frames sampled at
        `fps` Hz counting back from the final frame (END-anchored: the last decoded frame
        is the window's anchor, "now"). Frames are read sequentially and only the tail is
        kept, so the result does not depend on container seeking accuracy."""
        cap = cv2.VideoCapture(os.fspath(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {path!r}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or self.fps
        if not np.isfinite(src_fps) or src_fps <= 0:
            src_fps = self.fps
        step = src_fps / self.fps                                        # source frames per model frame
        keep = int(np.ceil((self.num_frames - 1) * step)) + 1
        tail: deque = deque(maxlen=keep)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            tail.append(bgr)
        cap.release()
        if len(tail) == 0:
            raise ValueError(f"no frames decoded from {path!r}")
        tail_list = list(tail)
        last = len(tail_list) - 1
        idx = [last - int(round(k * step)) for k in range(self.num_frames - 1, -1, -1)]
        if idx[0] < 0:
            raise ValueError(f"video {path!r} is shorter than one {self.num_frames / self.fps:.3f} s window")
        return [cv2.cvtColor(tail_list[i], cv2.COLOR_BGR2RGB) for i in idx]

    # ------------------------------------------------------------------ misc
    def to_dict(self) -> dict:
        d = super().to_dict()
        d.pop("_processor_class", None)
        return d


# ============================================================================ streaming helpers
_AREA_WEIGHTS: dict = {}


def area_weights(n_in: int, n_out: int, device, dtype=torch.float32) -> torch.Tensor:
    """(n_out, n_in) matrix of cv2 INTER_AREA downscaling along one axis: output pixel i averages the input
    interval [i * s, (i + 1) * s), s = n_in / n_out, each input pixel weighted by its overlap with it. A frame
    resized as Wy @ x @ Wx^T is cv2's area resample in float; for an upscale (n_in < n_out) the rows are the
    bilinear weights, which is what INTER_AREA does there too."""
    key = (int(n_in), int(n_out), str(device), dtype)
    w = _AREA_WEIGHTS.get(key)
    if w is not None:
        return w
    m = np.zeros((n_out, n_in), np.float64)
    if n_in >= n_out:
        s = n_in / n_out
        for i in range(n_out):
            a, b = i * s, (i + 1) * s
            for j in range(int(np.floor(a)), min(int(np.ceil(b)), n_in)):
                m[i, j] = (min(b, j + 1) - max(a, j)) / s
    else:
        s = n_in / n_out
        for i in range(n_out):
            x = (i + 0.5) * s - 0.5
            j0 = int(np.floor(x)); f = x - j0
            m[i, min(max(j0, 0), n_in - 1)] += 1 - f
            m[i, min(max(j0 + 1, 0), n_in - 1)] += f
    w = torch.from_numpy(m).to(device=device, dtype=dtype)
    _AREA_WEIGHTS[key] = w
    return w


def resize_area_gpu(x: torch.Tensor, size: int, round_to_uint8: bool = True) -> torch.Tensor:
    """(3, H, W) float in 0..255 -> (3, size, size): cv2 INTER_AREA as two matmuls on the frame's device, rounded
    to whole grey levels like cv2's uint8 output (round half to even, as cv2's cvRound) unless round_to_uint8=False."""
    wy = area_weights(x.shape[1], size, x.device)
    wx = area_weights(x.shape[2], size, x.device)
    y = torch.matmul(torch.matmul(wy, x), wx.t())
    return y.round().clamp_(0, 255) if round_to_uint8 else y


def preprocess_frame_gpu(
    frame: Union[np.ndarray, torch.Tensor],
    device: Union[str, torch.device],
    is_bgr: bool = True,
    image_size: int = 256,
    image_mean: Sequence[float] = _IMAGENET_MEAN,
    image_std: Sequence[float] = _IMAGENET_STD,
    dtype: torch.dtype = torch.float32,
    resize: str = "interpolate",
) -> torch.Tensor:
    """One HxWx3 uint8 frame -> (3, S, S) normalised tensor on `device`, all in torch.

    resize="area": `resize_area_gpu`, cv2 INTER_AREA as matmuls, rounded to grey levels: equal to the CPU
    processor up to float summation order (StreamingSession and `python -m badas3 run --mode fast` use it).
    resize="interpolate" (the default, the DCA fp16 dump's path) is described below.

    Resizing uses F.interpolate(mode="area"), which matches cv2 INTER_AREA up to uint8
    rounding (cv2 rounds the resized frame to 0..255, this path keeps floats: at most
    half a grey level apart) when the source size is an integer multiple of `image_size`,
    and is a close approximation otherwise. Use `BADAS3VideoProcessor` when bit-exact parity with the benchmark
    pipeline matters; use this in a streaming loop where the frame is already on the GPU
    or where the upload is cheaper than the CPU resize.
    """
    if isinstance(frame, np.ndarray):
        x = torch.from_numpy(np.ascontiguousarray(frame))
    else:
        x = frame
    x = x.to(device, non_blocking=True)
    if x.ndim != 3:
        raise ValueError(f"expected an HxWx3 frame, got shape {tuple(x.shape)}")
    if resize not in ("area", "interpolate"):
        raise ValueError(f"resize must be 'area' or 'interpolate', got {resize!r}")
    if x.shape[-1] == 3:
        x = x.permute(2, 0, 1)                                            # (3, H, W)
    if resize == "area" and x.shape[1:] != (image_size, image_size):
        # the full frame as a contiguous float (3, H, W) in one converting copy, in the source channel order: the
        # resize matmuls read it as it is (no float transposed copy of the frame) and the channel flip moves to the
        # (3, S, S) result. Channels never mix, so the values are the same, bit for bit.
        f = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        f.copy_(x)
        f = resize_area_gpu(f, image_size)
        if is_bgr:
            f = f.flip(0)
        mean, std = _norm_constants(image_mean, image_std, f.device)
        return f.div_(255.0).sub_(mean).div_(std).to(dtype)
    if is_bgr:
        x = x.flip(0)
    x = x.float()
    if x.shape[1] != image_size or x.shape[2] != image_size:
        if resize == "area":
            x = resize_area_gpu(x, image_size)
        elif resize == "interpolate":
            x = F.interpolate(x[None], size=(image_size, image_size), mode="area")[0]
        else:
            raise ValueError(f"resize must be 'area' or 'interpolate', got {resize!r}")
    mean, std = _norm_constants(image_mean, image_std, x.device)
    return x.div_(255.0).sub_(mean).div_(std).to(dtype)


_NORM_CACHE: dict = {}


def _norm_constants(image_mean, image_std, device):
    """The (3, 1, 1) float32 mean/std on `device`, built once per (values, device): the same values as building them per
    frame, without a small host-to-device copy that waits for the queued work on every call."""
    key = (tuple(float(v) for v in image_mean), tuple(float(v) for v in image_std), str(device))
    hit = _NORM_CACHE.get(key)
    if hit is None:
        hit = _NORM_CACHE[key] = (torch.tensor(image_mean, dtype=torch.float32, device=device).view(3, 1, 1),
                                  torch.tensor(image_std, dtype=torch.float32, device=device).view(3, 1, 1))
    return hit


class FrameRing:
    """Rolling (1, 3, num_frames, S, S) GPU buffer for streaming inference.

    `push(frame)` preprocesses the frame, rolls the buffer one step back in time and
    writes the new frame into the LAST slot (newest frame last, matching the end-anchored
    window contract), then returns the buffer. The first push fills every slot with that
    frame so the buffer is always a valid still window; `ready` turns True once
    `num_frames` real frames have been pushed.
    """

    def __init__(
        self,
        device: Union[str, torch.device] = "cuda",
        num_frames: int = 16,
        image_size: int = 256,
        image_mean: Sequence[float] = _IMAGENET_MEAN,
        image_std: Sequence[float] = _IMAGENET_STD,
        dtype: torch.dtype = torch.float32,
        is_bgr: bool = True,
        resize: str = "area",
        cuda_graph: bool = False,
    ):
        self.device = torch.device(device)
        self.resize = resize
        # CUDA, host uint8 frames of one size: the preprocessing, the time roll and the write of a frame recorded as one
        # CUDA graph per staging buffer (the same kernels, launched at once). Off by default (the BADAS-3.0 session).
        self.cuda_graph = bool(cuda_graph) and self.device.type == "cuda"
        self.num_frames, self.image_size = int(num_frames), int(image_size)
        self.image_mean, self.image_std = list(image_mean), list(image_std)
        self.dtype, self.is_bgr = dtype, is_bgr
        self.buffer = torch.zeros(1, 3, self.num_frames, self.image_size, self.image_size,
                                  device=self.device, dtype=dtype)
        self.count = 0
        self._staging = None          # CUDA: two pinned host buffers and two device buffers, used in turn (`_upload`)

    @classmethod
    def from_processor(cls, processor: BADAS3VideoProcessor, device="cuda", dtype=torch.float32,
                       is_bgr: bool = True) -> "FrameRing":
        return cls(device, processor.num_frames, processor.image_size, processor.image_mean,
                   processor.image_std, dtype, is_bgr)

    @property
    def ready(self) -> bool:
        return self.count >= self.num_frames

    def reset(self) -> None:
        self.buffer.zero_()
        self.count = 0

    def _roll_in(self, src) -> None:
        """Preprocess `src` and write it as the newest frame, the older ones rolled back one step (count >= 1)."""
        x = preprocess_frame_gpu(src, self.device, self.is_bgr, self.image_size, self.image_mean, self.image_std,
                                 self.dtype, self.resize)
        self.buffer[:, :, :-1] = self.buffer[:, :, 1:].clone()
        self.buffer[0, :, -1] = x

    def _graphed_roll_in(self, i: int) -> bool:
        """Replay the recorded `_roll_in` of staging buffer i (recorded at its second use: the first ran it eagerly, which
        set up the resize weights and the cuBLAS handle). False when not recorded yet."""
        st = self._staging
        g = st["graphs"][i]
        if g is None:
            st["uses"][i] += 1
            if st["uses"][i] < 2:
                return False
            g = torch.cuda.CUDAGraph()
            cap = st.get("capture") or st.setdefault("capture", new_stream(self.device))   # kept: the graphs live on
            with graph_capture(g, pool=st["pool"], stream=cap):
                self._roll_in(st["dev"][i])
            st["pool"] = g.pool()
            st["graphs"][i] = g
        g.replay()
        return True

    def _upload(self, frame: np.ndarray) -> torch.Tensor:
        """A host frame to the device without a blocking pageable copy: into a pinned buffer, then copied
        asynchronously on a side stream that the compute stream waits on. Two buffers are used in turn: a pinned buffer
        is refilled once its previous copy has finished (host waits on that copy only, not on queued compute), a device
        buffer once the preprocessing that read it has run (the side stream waits on that event only, so one frame's
        copy overlaps the previous frame's preprocessing). The bytes are the frame's: the preprocessing is unchanged."""
        st = self._staging
        if st is None or st["shape"] != frame.shape:
            pin = [torch.empty(frame.shape, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            dev = [torch.empty(frame.shape, dtype=torch.uint8, device=self.device) for _ in range(2)]
            st = self._staging = {"shape": frame.shape, "pin": pin, "dev": dev, "i": 0, "copied": [None, None],
                                  "read": [None, None], "stream": new_stream(self.device),
                                  "graphs": [None, None], "uses": [0, 0], "pool": None}
        i = st["i"]
        st["i"] = 1 - i
        if st["copied"][i] is not None:
            st["copied"][i].synchronize()                        # the pinned buffer's previous copy has finished
        st["pin"][i].copy_(torch.from_numpy(frame))             # torch's threaded host copy (numpy's is ~4x slower)
        cur = torch.cuda.current_stream(self.device)
        side = st["stream"]
        if st["read"][i] is not None:
            side.wait_event(st["read"][i])                       # the device buffer's previous reader has run
        else:
            side.wait_stream(cur)
        with torch.cuda.stream(side):
            st["dev"][i].copy_(st["pin"][i], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(side)
        st["copied"][i] = ev
        cur.wait_event(ev)
        st["pending"] = i
        return st["dev"][i]

    def _uploaded_read(self) -> None:
        """Mark the device buffer just handed out as read (its preprocessing is queued on the compute stream)."""
        st = self._staging
        i = st.pop("pending", None)
        if i is not None:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            st["read"][i] = ev

    @torch.no_grad()
    def push(self, frame: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        staged = isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and self.device.type == "cuda"
        if staged:
            frame = self._upload(np.ascontiguousarray(frame))
        if self.count == 0:
            x = preprocess_frame_gpu(frame, self.device, self.is_bgr, self.image_size, self.image_mean,
                                     self.image_std, self.dtype, self.resize)
            self.buffer[0] = x[:, None]                                   # broadcast over time
        elif not (staged and self.cuda_graph and self._graphed_roll_in(self._staging["pending"])):
            self._roll_in(frame)
        if self._staging is not None and "pending" in self._staging:
            self._uploaded_read()
        self.count += 1
        return self.buffer


__all__ = ["BADAS3VideoProcessor", "preprocess_frame_gpu", "resize_area_gpu", "area_weights", "FrameRing"]
