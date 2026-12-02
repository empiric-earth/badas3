"""The one frame pipeline behind every video entry point: decode once, preprocess once, batch windows on the GPU.

    from badas3.pipeline import load, run_video
    model, engine = load("empiricearth/badas-3.0", device="cuda", engine="eager")       # or "compile", "tensorrt"
    result = run_video(model, "drive.mp4", engine=engine, mode="fast")            # RunResult
    result.write("drive.badas3.jsonl")                                             # per window; + drive.badas3.trail.csv
    result.to_overlay_session()                                                    # badas3.overlay.render_video input

    python -m badas3 run drive.mp4 --out drive.badas3.jsonl --overlay drive_overlay.mp4

Flow, per video. `FrameSource` decodes every source frame once (OpenCV `grab` for the frames the model does not
use, `retrieve` only for the model frames; torchcodec on the GPU when installed and asked for) on a prefetch
thread, and yields the model frames at `config.fps` (8 Hz): model frame k is source frame round(k / 8 * fps), the
OverlaySession rule. `FramePreprocessor` turns each model frame into its 256x256 form exactly once, and
`WindowRing` keeps those on the device: window k is the 16 frames ending at model frame k, so the 16 windows that
contain a frame share its one preprocessed tensor; a batch of windows is one gather from the ring. The engine runs
the batch (backbone under bf16 autocast, heads in fp32, the harness precision split; or a TensorRT engine), the
risk smoother runs causally over the windows, and the stitcher assembles the long trajectory from every
`stitcher.stride_s` (0.5 s) window, as `StreamingSession` and `OverlaySession` do.

Two preprocessing modes:

  reference  cv2 INTER_AREA on the uint8 RGB frame on the CPU, uploaded through pinned memory as uint8, then
             x / 255, (x - mean) / std in float32 on the device. Bit-exact with BADAS3VideoProcessor and the
             benchmark pipeline (the published numbers); the default of `prepare` and benchmark reproduction.
  fast       the frame is uploaded once (or decoded on the GPU) and resized there: cv2's INTER_AREA written as two
             matmuls with the exact overlap weights, rounded to grey levels (`resize_area_gpu`, the StreamingSession /
             FrameRing path). Equal to reference up to float summation order (a pixel off by one grey level now and
             then); docs/INFERENCE.md has the measured agreement of the model outputs. The default for
             `python -m badas3 run` on user videos.

`--stream` (`run_stream`) feeds the same frames through `StreamingSession` one tick at a time: causal, the
production path for a live camera or RTSP stream, and identical to the offline fast mode window for window.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .configuration_badas3 import BADAS3Config
from .processing_badas3 import preprocess_frame_gpu
from .smoothing import RiskSmoother

MODES = ("reference", "fast")
ENGINES = ("eager", "compile", "tensorrt")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")
# alert levels on the smoothed risk (the production thresholds; config.risk_alert_thresholds overrides)
ALERT_LEVELS = {"elevated": 0.5, "high": 0.8}


def alert_levels(config) -> Dict[str, float]:
    return dict(getattr(config, "risk_alert_thresholds", None) or ALERT_LEVELS)


def alert_of(risk: float, levels: Dict[str, float]) -> str:
    """"high" / "elevated" / "none" for one smoothed risk value."""
    for name, thr in sorted(levels.items(), key=lambda kv: -kv[1]):
        if risk >= thr:
            return name
    return "none"


# ============================================================================ decode
def model_frame_indices(n_frames: int, src_fps: float, model_fps: float) -> np.ndarray:
    """Source-frame index of every model frame (the OverlaySession rule; see overlay.video)."""
    from .overlay.video import model_frame_indices as _m
    return _m(n_frames, src_fps, model_fps)


def _is_live(src) -> bool:
    return isinstance(src, int) or (isinstance(src, str) and (src.isdigit() or "://" in src))


class FrameSource:
    """Model-rate frames of one video file, camera or stream, decoded once, on a prefetch thread.

    Iterating yields (k, t_seconds, frame): k the model-frame index, t its time (k / model_fps for a file, the
    capture clock for a live source), frame HxWx3 uint8 BGR (numpy) or, with backend "torchcodec", a (3, H, W)
    uint8 RGB tensor on the GPU. `indices` replaces the model-frame rule with explicit source indices (sorted,
    repeats allowed); then t = index / fps. Backends: "cv2" (default; sequential grab/retrieve, so the result does
    not depend on container seeking), "torchcodec" (GPU decode when the package is installed), "auto" (cv2).
    """

    def __init__(self, src, model_fps: float = 8.0, indices: Optional[Sequence[int]] = None, backend: str = "auto",
                 prefetch: int = 32, device: Optional[str] = None):
        self.src, self.model_fps, self.backend, self.prefetch = src, float(model_fps), backend, int(prefetch)
        self.device = device
        self.live = _is_live(src)
        if self.live:
            self.fps, self.n_frames, self.height, self.width = float("nan"), -1, 0, 0
            self.indices = None
            return
        from .overlay.video import probe
        self.fps, self.n_frames, self.height, self.width = probe(src)
        self.indices = (np.asarray(indices, int) if indices is not None
                        else model_frame_indices(self.n_frames, self.fps, self.model_fps))
        self.explicit = indices is not None

    # ------------------------------------------------------------------ backends
    def _cv2_file(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        import cv2
        want = self.indices
        cap = cv2.VideoCapture(str(self.src))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {self.src!r}")
        try:
            i, k = 0, 0
            while k < len(want):
                if want[k] != i:
                    if not cap.grab():                      # decoded, never converted: a frame the model skips
                        return
                    i += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    return                                  # the container reported more frames than it holds
                while k < len(want) and want[k] == i:       # a source frame used by several model frames
                    yield k, (want[k] / self.fps if self.explicit else k / self.model_fps), frame
                    k += 1
                i += 1
        finally:
            cap.release()

    def _torchcodec_file(self) -> Iterator[Tuple[int, float, torch.Tensor]]:
        from torchcodec.decoders import VideoDecoder           # optional dependency
        dec = VideoDecoder(str(self.src), device=self.device or "cuda")
        want = self.indices
        for s in range(0, len(want), 64):
            batch = dec.get_frames_at([int(i) for i in want[s:s + 64]]).data     # (B, 3, H, W) uint8 RGB
            for j in range(batch.shape[0]):
                k = s + j
                yield k, (want[k] / self.fps if self.explicit else k / self.model_fps), batch[j]

    def _cv2_live(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        import cv2
        src = int(self.src) if isinstance(self.src, str) and self.src.isdigit() else self.src
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open stream {self.src!r}")
        t_start, k, next_t = time.monotonic(), 0, 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                t = ms / 1000.0 if ms and ms > 0 else time.monotonic() - t_start
                if t + 1e-6 < next_t:                       # resample the camera to the model rate
                    continue
                yield k, t, frame
                k += 1
                next_t = max(next_t + 1.0 / self.model_fps, t + 0.5 / self.model_fps)
        finally:
            cap.release()

    def _frames(self):
        if self.live:
            return self._cv2_live()
        if self.backend == "torchcodec":
            return self._torchcodec_file()
        if self.backend not in ("auto", "cv2"):
            raise ValueError(f"unknown decode backend {self.backend!r}")
        return self._cv2_file()

    def __iter__(self):
        """Decode on a background thread, `prefetch` model frames ahead of the consumer."""
        if self.prefetch <= 0:
            yield from self._frames()
            return
        q: "queue.Queue" = queue.Queue(maxsize=self.prefetch)
        done, stop = object(), threading.Event()

        def work():
            try:
                for item in self._frames():
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
                q.put(done)
            except BaseException as e:  # noqa: BLE001 (re-raised in the consumer)
                q.put(e)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is done:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()


# ============================================================================ preprocess
class FramePreprocessor:
    """One model frame -> its 256x256 device tensor, once. See the module docstring for the two modes.

    reference: (3, S, S) uint8 on the device (normalised per batch by `normalize`, float32, the processor's ops).
    fast: (3, S, S) normalised float32 (`preprocess_frame_gpu(resize="area")`, what FrameRing stores)."""

    def __init__(self, config: BADAS3Config, device, mode: str = "fast", pin_memory: bool = True, presentation=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode, self.device = mode, torch.device(device)
        self.presentation = presentation                     # a source profile's canvas, applied before the resize
        self.size, self.mean, self.std = int(config.image_size), list(config.image_mean), list(config.image_std)
        self.pin = bool(pin_memory) and self.device.type == "cuda"
        self._mean = torch.tensor(self.mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1, 1)
        self._std = torch.tensor(self.std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1, 1)

    @property
    def stored_dtype(self) -> torch.dtype:
        return torch.uint8 if self.mode == "reference" else torch.float32

    def __call__(self, frame, is_bgr: bool = True) -> torch.Tensor:
        if self.presentation is not None:
            frame = self.presentation.apply(frame)
        if self.mode == "fast":
            return preprocess_frame_gpu(frame, self.device, is_bgr, self.size, self.mean, self.std, torch.float32, "area")
        import cv2
        if isinstance(frame, torch.Tensor):                  # a GPU-decoded (3, H, W) RGB frame
            frame, is_bgr = frame.permute(1, 2, 0).cpu().numpy(), False
        rgb = frame[:, :, ::-1] if is_bgr else frame
        s = self.size
        small = rgb if rgb.shape[:2] == (s, s) else cv2.resize(np.ascontiguousarray(rgb), (s, s), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.ascontiguousarray(small))
        if self.pin:
            x = x.pin_memory()
        return x.to(self.device, non_blocking=True).permute(2, 0, 1)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, T, S, S) as gathered from the ring -> the normalised float32 model input."""
        if self.mode == "fast":
            return x
        return (x.float().div_(255.0) - self._mean) / self._std


class WindowRing:
    """The last `capacity` preprocessed model frames on the device, addressed by model-frame index; a batch of
    16-frame windows is one gather, so overlapping windows reuse every frame tensor."""

    def __init__(self, capacity: int, num_frames: int, shape: Tuple[int, int, int], dtype, device):
        self.capacity, self.num_frames = int(capacity), int(num_frames)
        self.frames = torch.zeros((self.capacity,) + tuple(shape), dtype=dtype, device=device)
        self.newest = -1
        self.writes = 0                                       # frames stored (each is preprocessed exactly once)

    def put(self, k: int, x: torch.Tensor) -> None:
        if k != self.newest + 1:
            raise ValueError(f"model frames must arrive in order: {k} after {self.newest}")
        self.frames[k % self.capacity] = x
        self.newest = k
        self.writes += 1

    def windows(self, anchors: Sequence[int]) -> torch.Tensor:
        """(B, 3, T, S, S): window a = the frames a - T + 1 .. a, all still in the ring."""
        a = torch.as_tensor(list(anchors), dtype=torch.long)
        if a.min() - self.num_frames + 1 <= self.newest - self.capacity:
            raise ValueError("a window reaches past the ring; raise the capacity")
        idx = (a[:, None] - self.num_frames + 1 + torch.arange(self.num_frames)[None]) % self.capacity
        return self.frames[idx.to(self.frames.device)].permute(0, 2, 1, 3, 4)


# ============================================================================ engines
class Engine:
    """The per-batch forward: the model (eager or with a compiled encoder) under the harness precision split, or a
    TensorRT engine. Returns the BADAS3Output fields as float32 tensors."""

    FIELDS = ("trajectory_logits", "trajectory_controls", "trajectory_xy", "pose_controls", "pose_xy", "speed_head_mps",
              "speed_mps", "risk_prob", "pooled_tokens")

    def __init__(self, model, kind: str = "eager", runtime=None, autocast_dtype: Optional[torch.dtype] = torch.bfloat16):
        if kind not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}, got {kind!r}")
        if kind == "tensorrt" and runtime is None:
            raise ValueError("engine 'tensorrt' needs a TensorRTRuntime (load(..., plan=PATH))")
        self.model, self.kind, self.runtime, self.autocast_dtype = model, kind, runtime, autocast_dtype
        if is_streaming_model(model):
            if kind == "tensorrt":
                raise ValueError("a streaming model (BADAS-3.1) has no TensorRT engine")
        elif kind == "compile" and getattr(model, "_compiled", None) is None:
            model._compiled = torch.compile(model.encoder, mode="max-autotune")
        self.batch_size = int(getattr(runtime, "batch_size", 0) or 0) if runtime is not None else 0

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, speed_source: str, speed_mps: Optional[torch.Tensor] = None):
        from types import SimpleNamespace
        kw = {"speed_source": speed_source}
        if speed_mps is not None:
            kw["speed_mps"] = speed_mps
        if self.runtime is not None:
            from .overlay.session import _run_runtime
            o = _run_runtime(self.runtime, x, kw)
            xy = [getattr(o, "trajectory_xy", None)]
            return o if xy[0] is not None else _complete(o, self.model.config, kw)
        x = x.to(self.dtype)
        use = x.device.type == "cuda" and self.autocast_dtype is not None
        with torch.autocast(x.device.type, dtype=self.autocast_dtype or torch.bfloat16, enabled=use):
            tokens = self.model.encode(x)
        o = self.model.from_tokens(tokens.float(), **kw)
        return SimpleNamespace(**{f: getattr(o, f).float() for f in self.FIELDS})


def _complete(o, config, kw):
    """A runtime output without trajectory_xy / pose_xy (the overlay's minimal fields): integrate them here."""
    from .modeling_badas3 import integrate_backward, integrate_forward_stopping
    c = o.trajectory_controls
    B, K, T, _ = c.shape
    o.trajectory_xy = integrate_forward_stopping(c.reshape(B * K, T, 2), o.speed_mps.repeat_interleave(K), config.dt).view(B, K, T, 2)
    o.pose_xy, _ = integrate_backward(o.pose_controls[:, 0], o.pose_controls[:, 1], o.speed_mps, config.dt)
    return o


def load(model_id: str = "empiricearth/badas-3.0", revision: Optional[str] = None, device: Optional[str] = None,
         engine: str = "eager", plan: Optional[str] = None, trust_remote_code: bool = False):
    """(model, Engine) from a hub id or a local directory (`from_pretrained`, at `revision`). engine "tensorrt"
    needs `plan`, a serialised engine built by badas3.export.build_tensorrt_engine on this GPU. A BADAS-3.1 checkpoint
    (config.json with the `b31` field) loads as a BADAS31Model, a streaming model: `run_stream` runs it ("compile":
    its streamer compiled and CUDA-graphed); there is no TensorRT path for it."""
    from .modeling_badas3 import BADAS3Model
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"revision": revision} if revision else {}
    if is_badas31(model_id, revision):
        from .modeling_badas31 import BADAS31Model
        if engine == "tensorrt":
            raise ValueError("BADAS-3.1 has no TensorRT engine: use --engine eager or compile")
        if torch.device(device).type == "cpu":
            # the release configuration (bf16 trunk and heads) is validated on the GPU; on a CPU without bf16 matrix
            # units it is ~2.5x slower than fp32 (3.6 vs 1.5 s per tick, 16 threads), so the CPU runs fp32
            import warnings
            warnings.warn("BADAS-3.1 on the CPU runs in fp32: the release configuration (bf16) is validated on CUDA "
                          "GPUs only, and CPU outputs are not a validated release configuration", RuntimeWarning,
                          stacklevel=2)
            kw["dtype"] = torch.float32
        model = BADAS31Model.from_pretrained(model_id, **kw).to(device).eval()
        return model, Engine(model, engine)
    if trust_remote_code:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=torch.float32, **kw)
    else:
        model = BADAS3Model.from_pretrained(model_id, dtype=torch.float32, **kw)
    model = model.to(device).eval()
    runtime = None
    if engine == "tensorrt":
        if not plan:
            raise ValueError("--engine tensorrt needs --plan PATH (badas3.export.build_tensorrt_engine)")
        from .export import TensorRTRuntime
        runtime = TensorRTRuntime(plan, model.config, device=str(device) if ":" in str(device) else "cuda:0")
    return model, Engine(model, engine, runtime)


def is_badas31(model_id, revision: Optional[str] = None) -> bool:
    """True when `model_id` (a local directory or a hub id) is a BADAS-3.1 checkpoint: its config.json has `b31`."""
    import os
    p = os.path.join(str(model_id), "config.json")
    try:
        if not os.path.isfile(p):
            if os.path.isdir(str(model_id)):
                return False
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(str(model_id), "config.json", revision=revision)
        with open(p) as f:
            return isinstance(json.load(f).get("b31"), dict)
    except Exception:                                   # unreachable hub, no such file: the BADAS-3.0 loader reports it
        return False


def is_streaming_model(model) -> bool:
    """A model whose stream ticks once per tubelet (BADAS-3.1): it runs through `run_stream`, not `run_video`."""
    return int(getattr(model, "frames_per_step", 1) or 1) > 1


def apply_profile(model, profile, speed_source: Optional[str] = None, runtime=None) -> Optional[str]:
    """Put a source profile's `speed` factor on the model (and a TensorRT runtime) and return the speed source to run
    with: "fewshot" when the profile is calibrated and none was asked for, else `speed_source` unchanged. A profile
    without a speed factor, or an explicit "head" / "sensor", leaves the predictions zero-shot / on the sensor."""
    k = None if profile is None else profile.k("speed")
    if k is None or speed_source in ("head", "sensor"):
        return speed_source
    for m in (model, runtime):
        if m is not None:
            m.set_speed_factor(k)
    return "fewshot"


def trail_factor(profile, speed_source: str) -> Optional[float]:
    """The factor of the assembled trail's own fit, the profile's `track:stitcher`, on a few-shot run: the trail is then
    assembled from head speed x that factor. None (no profile, no such factor, or a head / sensor run): the trail is
    assembled from the speed used, which already carries the `speed` factor. Either way one factor, applied once, to
    the anchor speed each window hands the assembler; offline (`run_video`) and streaming (`run_stream`) alike."""
    return profile.k("track:stitcher") if (profile is not None and speed_source == "fewshot") else None


# ============================================================================ results
def window_fields(logits, xy, pose, modes: int = 6) -> dict:
    """The per-window trajectory fields of a results row, the same offline and streaming: `trajectory` (the model's
    pick), `modes` and `mode_probs` (the `modes` best candidates by logit, softmax over all K) and `pose` (the recovered
    past 1.9 s). logits (K,), xy (K, T, 2), pose (20, 2); numpy or torch."""
    logits, xy, pose = (np.asarray(x.detach().float().cpu() if isinstance(x, torch.Tensor) else x, np.float64)
                        for x in (logits, xy, pose))
    e = np.exp(logits - logits.max())
    probs = e / e.sum()
    order = np.argsort(-logits)[:modes]
    return {"trajectory": np.round(xy[int(logits.argmax())], 3).tolist(), "modes": np.round(xy[order], 3).tolist(),
            "mode_probs": [round(float(p), 5) for p in probs[order]], "pose": np.round(pose, 3).tolist()}


def trail_records(t0: float, dt: float, positions, heading, speed, yaw_rate) -> Iterator[dict]:
    """The assembled trajectory on the 0.1 s grid, from the video's first frame on: the grid can start up to one step
    before t = 0 (the first window's past reaches back 1.9 s from its anchor), and those pre-roll rows are dropped."""
    for j in range(len(positions)):
        t = round(t0 + j * dt, 4)
        if t < 0:
            continue
        yield {"t": t, "x": round(float(positions[j, 0]), 4), "y": round(float(positions[j, 1]), 4),
               "heading": round(float(heading[j]), 6), "speed_mps": round(float(speed[j]), 4),
               "yaw_rate": round(float(yaw_rate[j]), 6)}


def trail_path(results_path) -> Path:
    """drive.badas3.jsonl -> drive.badas3.trail.csv: the results file's name with .trail.csv for its suffix."""
    p = Path(results_path)
    return p.with_name(p.with_suffix("").name + ".trail.csv")


def write_trail(path, records) -> Path:
    path = Path(path)
    with open(path, "w") as f:
        f.write("t,x,y,heading,speed_mps,yaw_rate\n")
        for r in records:
            f.write(",".join(str(r[k]) for k in ("t", "x", "y", "heading", "speed_mps", "yaw_rate")) + "\n")
    return path


@dataclass
class RunResult:
    """Per-window outputs of one video (N windows, one per model frame from the 16th on) plus the assembled
    trajectory. Arrays are numpy; `write` saves them, `to_overlay_session` hands them to the overlay renderer."""
    video: str
    fps: float
    n_frames: int
    model_fps: float
    dt: float
    src_index: np.ndarray            # (M,) source frame of every model frame
    anchor: np.ndarray               # (N,) model-frame index of each window's last frame
    t: np.ndarray                    # (N,) seconds (k / model_fps for a file)
    risk_raw: np.ndarray             # (N,)
    risk: np.ndarray                 # (N,) RiskSmoother, causal
    alert: List[str]                 # (N,) "none" / "elevated" / "high" on `risk`
    speed_mps: np.ndarray            # (N,) the speed the futures were integrated with
    speed_head_mps: np.ndarray       # (N,)
    trajectory_logits: np.ndarray    # (N, K) ranked as the model ranks (K-way selector when present)
    trajectory_controls: np.ndarray  # (N, K, T, 2)
    trajectory_xy: np.ndarray        # (N, K, T, 2) metres, anchor frame, x forward, y left
    pose_controls: np.ndarray        # (N, 2, 19)
    pose_xy: np.ndarray              # (N, 20, 2) the recovered past ego path, anchor frame
    stitch_index: np.ndarray         # (W,) windows fed to the stitcher
    trail_t0: float
    trail_positions: np.ndarray      # (n, 2) assembled, world frame of the first window
    trail_heading: np.ndarray
    trail_speed: np.ndarray
    trail_yaw_rate: np.ndarray
    meta: Dict = field(default_factory=dict)

    @property
    def top(self) -> np.ndarray:
        """(N, T, 2) the model's pick per window."""
        return self.trajectory_xy[np.arange(len(self.anchor)), self.trajectory_logits.argmax(1)]

    def records(self, clip_id: Optional[str] = None, modes: int = 6) -> Iterator[dict]:
        cid = clip_id or Path(self.video).stem
        for i in range(len(self.anchor)):
            yield {"clip_id": cid, "window": int(self.anchor[i]), "t": round(float(self.t[i]), 4),
                   "risk_raw": round(float(self.risk_raw[i]), 6), "risk": round(float(self.risk[i]), 6),
                   "alert": self.alert[i], "speed_mps": round(float(self.speed_mps[i]), 4),
                   "speed_head_mps": round(float(self.speed_head_mps[i]), 4),
                   **window_fields(self.trajectory_logits[i], self.trajectory_xy[i], self.pose_xy[i], modes)}

    def trail_records(self) -> Iterator[dict]:
        return trail_records(self.trail_t0, self.dt, self.trail_positions, self.trail_heading, self.trail_speed,
                             self.trail_yaw_rate)

    def write(self, path, clip_id: Optional[str] = None) -> Tuple[Path, Path]:
        """Per-window rows to `path` (.jsonl or .parquet) and the assembled trajectory beside it, named after `path` with
        .trail.csv for its suffix (drive.badas3.jsonl -> drive.badas3.trail.csv)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(self.records(clip_id))
        if path.suffix == ".parquet":
            import pandas as pd
            pd.DataFrame(rows).to_parquet(path, index=False)
        else:
            with open(path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
        trail = trail_path(path)
        write_trail(trail, self.trail_records())
        return path, trail

    def to_overlay_session(self):
        from .overlay.session import OverlaySession
        return OverlaySession(fps=self.fps, n_frames=self.n_frames, model_fps=self.model_fps, dt=self.dt,
                              src_index=self.src_index, anchor_t=self.t, trajectory_logits=self.trajectory_logits,
                              trajectory_controls=self.trajectory_controls, pose_controls=self.pose_controls,
                              speed_head_mps=self.speed_head_mps, speed_mps=self.speed_mps, risk_raw=self.risk_raw,
                              risk=self.risk, stitch_index=self.stitch_index, trail_t0=self.trail_t0,
                              trail_positions=self.trail_positions, trail_heading=self.trail_heading,
                              trail_speed=self.trail_speed, trail_yaw_rate=self.trail_yaw_rate, meta=dict(self.meta))


# ============================================================================ offline run
@torch.inference_mode()
def run_video(model, video, engine: Optional[Engine] = None, mode: str = "fast", device=None, batch_size: int = 16,
              speed_source: Optional[str] = None, speed_mps: Optional[Callable[[float], float]] = None,
              stitch_stride_s: Optional[float] = None, risk_smoother: Optional[RiskSmoother] = None,
              backend: str = "auto", prefetch: int = 32, progress: Optional[Callable[[str], None]] = None,
              source: Optional[FrameSource] = None, profile=None) -> RunResult:
    """Every window of a video file (one per model frame from the 16th), batched; see the module docstring.

    speed_source: "head" | "sensor" | "fewshot" (default config.speed_default_source); "sensor" needs
    speed_mps(t) -> m/s; "fewshot" is head speed x the model's speed factor (`model.set_speed_factor`).
    `engine` defaults to Engine(model) (eager). `source` replaces the FrameSource built from `video`.
    `profile` (badas3.profile.SourceProfile: SourceProfile.load(path), or SourceProfile.fixed(k) for a known factor):
    every frame is presented as it says before the resize; its `speed` factor k is set on the model and the run is
    "fewshot" unless `speed_source` says head or sensor. The factor enters once, in the speed used (k x head speed):
    trajectories, pose track and trail are integrated from it; a `track:stitcher` factor, when the profile holds one,
    takes k's place for the assembled trail (`trail_factor`)."""
    if is_streaming_model(model):
        raise ValueError("run_video batches independent windows; BADAS-3.1 is a streaming model: use run_stream "
                         "(python -m badas3 run --stream)")
    cfg = model.config
    device = torch.device(device) if device is not None else next(model.parameters()).device
    engine = engine or Engine(model)
    speed_source = apply_profile(model, profile, speed_source, engine.runtime)
    src = speed_source or cfg.speed_default_source
    if src == "sensor" and speed_mps is None:
        raise ValueError("speed_source='sensor' needs speed_mps(t) -> m/s")
    log = progress or (lambda s: None)
    t_all = time.time()
    fs = source or FrameSource(video, cfg.fps, backend=backend, prefetch=prefetch, device=str(device))
    pre = FramePreprocessor(cfg, device, mode, presentation=None if profile is None else profile.presenter())
    bs = max(1, int(batch_size))
    T = int(cfg.num_frames)
    ring = WindowRing(T + bs - 1, T, (3, cfg.image_size, cfg.image_size), pre.stored_dtype, device)
    stride_s = float(cfg.stitcher["stride_s"] if stitch_stride_s is None else stitch_stride_s)
    stitch_every = max(1, int(round(stride_s * cfg.fps)))
    cols: Dict[str, list] = {f: [] for f in Engine.FIELDS if f != "pooled_tokens"}
    anchors, times, toks, stitch_sel = [], [], [], []
    frame_t: List[float] = []
    pending: List[int] = []
    t_model = 0.0
    last = {}                                                 # the newest window's pooled tokens (closes the trail)

    def flush():
        nonlocal t_model
        if not pending:
            return
        t0 = time.time()
        x = pre.normalize(ring.windows(pending))
        kw = {}
        if src == "sensor":
            kw["speed_mps"] = torch.tensor([float(speed_mps(frame_t[a])) for a in pending], device=device)
        n_real = len(pending)
        if engine.kind == "compile" and n_real < bs:           # a compiled graph is per batch shape: pad the last batch
            x = torch.cat([x, x[-1:].expand(bs - n_real, *x.shape[1:])], 0)
            if "speed_mps" in kw:
                kw["speed_mps"] = torch.cat([kw["speed_mps"], kw["speed_mps"][-1:].expand(bs - n_real)])
        o = engine(x, src, **kw)
        if x.shape[0] != n_real:
            from types import SimpleNamespace
            o = SimpleNamespace(**{f: getattr(o, f)[:n_real] for f in Engine.FIELDS})
        for f in cols:
            cols[f].append(getattr(o, f).cpu().numpy())
        pooled = o.pooled_tokens
        last["pooled"] = pooled[-1].half().cpu().numpy()
        for j, a in enumerate(pending):
            n = len(anchors)
            anchors.append(a)
            times.append(frame_t[a])
            if n % stitch_every == 0:
                stitch_sel.append(n)
                toks.append(pooled[j].half().cpu().numpy())
        t_model += time.time() - t0
        pending.clear()

    t_dec = time.time()
    for k, t, frame in fs:
        ring.put(k, pre(frame, is_bgr=not isinstance(frame, torch.Tensor)))
        frame_t.append(t)
        if k >= T - 1:
            pending.append(k)
            if len(pending) == bs:
                flush()
    flush()
    M = len(frame_t)
    if M < T:
        raise ValueError(f"video shorter than one {cfg.num_frames / cfg.fps:.2f} s window ({M} model frames)")
    out = {f: np.concatenate(v, 0) for f, v in cols.items()}
    N = len(anchors)
    if stitch_sel[-1] != N - 1:                               # the last window always closes the trail
        stitch_sel.append(N - 1)
        toks.append(last["pooled"])
    log(f"[run] {M} model frames, {N} windows in {time.time() - t_dec:.1f} s (model {t_model:.1f} s), "
        f"{ring.writes} frames preprocessed once ({mode})")

    from .assembly import assemble_trajectory
    sel = np.array(stitch_sel)
    t_arr = np.asarray(times, np.float64)
    k_trail = trail_factor(profile, src)
    v_trail = out["speed_mps"][sel] if k_trail is None else out["speed_head_mps"][sel] * np.float32(k_trail)
    P, psi, t0, v_f, w_f = assemble_trajectory(model.stitcher, out["pose_controls"][sel], v_trail, t_arr[sel],
                                               np.stack(toks), device=device,
                                               standstill_gate_mps=cfg.standstill_gate_mps, dt=cfg.dt,
                                               context=cfg.stitcher["context_windows"], return_rates=True)
    sm = risk_smoother if risk_smoother is not None else RiskSmoother(cfg.risk_smoothing)
    sm.reset()
    risk = np.array([sm.smooth(int(anchors[i]), float(out["risk_prob"][i])) for i in range(N)], np.float32)
    levels = alert_levels(cfg)
    meta = dict(model=getattr(cfg, "_name_or_path", "") or "badas3", speed_source=src,
                speed_factor=float((engine.runtime or model).speed_factor) if src == "fewshot" else None,
                trail_factor=k_trail, stitch_stride_s=stride_s, mode=mode, engine=engine.kind, batch_size=bs, model_seconds=t_model,
                total_seconds=time.time() - t_all, video=str(video), alert_levels=levels,
                frames_preprocessed=ring.writes, decode_backend=fs.backend,
                **({} if profile is None else {"profile": profile.to_dict()}))
    src_index = fs.indices[:M] if fs.indices is not None else np.arange(M)
    return RunResult(video=str(video), fps=fs.fps if not fs.live else float(cfg.fps), n_frames=fs.n_frames,
                     model_fps=float(cfg.fps), dt=float(cfg.dt), src_index=np.asarray(src_index), anchor=np.asarray(anchors),
                     t=t_arr, risk_raw=out["risk_prob"].astype(np.float32), risk=risk,
                     alert=[alert_of(float(r), levels) for r in risk], speed_mps=out["speed_mps"],
                     speed_head_mps=out["speed_head_mps"], trajectory_logits=out["trajectory_logits"],
                     trajectory_controls=out["trajectory_controls"], trajectory_xy=out["trajectory_xy"],
                     pose_controls=out["pose_controls"], pose_xy=out["pose_xy"], stitch_index=sel, trail_t0=float(t0),
                     trail_positions=P, trail_heading=psi, trail_speed=v_f, trail_yaw_rate=w_f, meta=meta)


# ============================================================================ streaming
def run_stream(model, source, runtime=None, speed_source: Optional[str] = None, speed_mps: Optional[Callable[[float], float]] = None,
               backend: str = "auto", on_state: Optional[Callable] = None, max_frames: Optional[int] = None,
               clip_id: str = "stream", trail=None, profile=None, compile: bool = False,
               phases: Optional[int] = None) -> Iterator[dict]:
    """Causal per-tick records from `StreamingSession` (one model tick per 8 Hz frame once 16 are in): a live camera
    index, an RTSP / HTTP URL, or a file played as a stream. `runtime` replaces the model forward (a TensorRTRuntime);
    `on_state(state, frame)` sees every StreamState (an overlay hook). Each row has the offline row's fields
    (`window_fields`) plus `assembled_xy` (the assembled position now) on the ticks that fed the assembler. With
    `trail` (a path), the stream's last window closes the assembly when it ends, as the offline run does, and the
    assembled trajectory is written there in the offline trail format. `profile`: as `run_video` (presentation, the
    `speed` factor, and the trail's own `track:stitcher` factor when the profile holds one). A BADAS-3.1 model ticks
    once per 2-frame tubelet per stream instance: `phases` (None: 2, the deployment) one-frame-offset
    instances, 2 = a record on every frame (8 Hz, each record's `phase` names its instance), 1 = a record every second
    frame (4 Hz); `compile` compiles its streamers with CUDA graphs."""
    from .streaming import StreamingSession
    cfg = model.config
    speed_source = apply_profile(model, profile, speed_source, runtime)
    pres = None if profile is None else profile.presenter()
    session = StreamingSession(runtime or model, cfg, speed_source=speed_source,
                               assembler=None if runtime is None else _assembler(model),
                               trail_factor=trail_factor(profile, speed_source or cfg.speed_default_source),
                               compile=compile, phases=phases)
    fs = source if isinstance(source, FrameSource) else FrameSource(source, cfg.fps, backend=backend)
    levels = alert_levels(cfg)
    for k, t, frame in fs:
        if max_frames is not None and k >= max_frames:
            break
        v = None if speed_mps is None else float(speed_mps(t))
        if pres is not None:
            frame = pres.apply(frame)
        if isinstance(frame, torch.Tensor):
            frame = frame.permute(1, 2, 0).flip(-1)             # GPU RGB (3, H, W) -> HxWx3 BGR, stays on the GPU
        st = session.push_frame(frame, t, speed_mps=v)
        if st is None:
            continue
        if on_state is not None:
            on_state(st, frame)
        o = st.output
        rec = {"clip_id": clip_id, "window": k, "t": round(float(t), 4), "risk_raw": round(float(o.risk_prob[0]), 6),
               "risk": round(float(st.risk_smoothed), 6), "alert": alert_of(float(st.risk_smoothed), levels),
               "speed_mps": round(float(o.speed_mps[0]), 4), "speed_head_mps": round(float(o.speed_head_mps[0]), 4),
               **window_fields(o.trajectory_logits[0], o.trajectory_xy[0], o.pose_xy[0])}
        if session.phases > 1:
            rec["phase"] = st.phase
        if st.assembled_now and st.assembled is not None:
            p = st.assembled.anchor_position if hasattr(st.assembled, "anchor_position") else None
            rec["assembled_xy"] = None if p is None else np.round(np.asarray(p), 3).tolist()
        yield rec
    if trail is not None and session.assembler is not None and session.last_state is not None:
        a = session.close_trail()                                 # the last window always closes the trail
        write_trail(trail, trail_records(a.t0, float(cfg.dt), a.positions, a.heading, a.speed, a.yaw_rate))


def _assembler(model):
    from .assembly import TrajectoryAssembler
    c = model.config
    return TrajectoryAssembler(model.stitcher, context=c.stitcher["context_windows"], dt=c.dt,
                               standstill_gate_mps=c.standstill_gate_mps, device=next(model.parameters()).device)


def inputs(spec) -> List[Tuple[str, str]]:
    """(clip_id, path) of a video file, a folder (every video below it, sorted) or a .txt / .csv list (as the
    `video` dataset adapter reads them)."""
    p = Path(spec)
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXT)
        return [(f.relative_to(p).with_suffix("").as_posix(), str(f)) for f in files]
    if p.suffix.lower() in (".txt", ".csv"):
        from .eval.datasets.video import VideoAdapter
        return [(r["clip_id"], str(r["path"])) for r in VideoAdapter().inputs(p)]
    return [(p.stem, str(p))]


__all__ = ["FrameSource", "FramePreprocessor", "WindowRing", "Engine", "RunResult", "load", "run_video", "run_stream",
           "is_badas31", "is_streaming_model",
           "inputs", "apply_profile", "trail_factor", "alert_of", "alert_levels", "window_fields", "trail_records", "trail_path", "write_trail",
           "ALERT_LEVELS", "MODES", "ENGINES"]
