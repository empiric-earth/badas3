"""Frame-by-frame streaming inference: one call per camera frame, one model tick per frame.

    from badas3 import BADAS3Model
    from badas3.streaming import StreamingSession

    model = BADAS3Model.from_pretrained("empiricearth/badas-3.0").warmup("cuda")
    session = StreamingSession(model, model.config)          # or StreamingSession(TensorRTRuntime(...), config)
    for t, frame_bgr in frames_at_8hz:                       # HxWx3 uint8, resampled to config.fps
        state = session.push_frame(frame_bgr, t)
        if state is None:                                    # ring not full yet (first 15 frames)
            continue
        state.output.trajectory_best, state.risk_smoothed, state.assembled

BADAS-3.1 (`BADAS31Model`) runs in the same session, one call per frame. One stream instance ticks once per 2-frame
tubelet (4 Hz). The session runs `phases` one-frame-offset instances of it (the release's `stream.phases`, or the
`phases` argument; default 2): with phases=2, the 8 Hz deployment and the default, instance 0 ticks on frames 16, 18, 20, ... and instance 1 on
frames 17, 19, 21, ..., so a push returns a StreamState on every frame from the 16th on (8 Hz, `StreamState.phase`
says which instance produced it). With phases=1 a push returns a StreamState on every second frame (4 Hz; None in
between). Each instance's first tick is the cold-start window over the 16 frames that end at its first tick; every
later tick advances that instance's active-block stream (`model.streamer()`, badas3/streaming31.py, its own K/V cache)
by its newest two frames instead of re-running the window. The instances share the weights and the frame ring and
nothing else: each instance's outputs are bit-identical to a one-phase session fed the same frames from that
instance's offset on (tests/test_phases.py). The outputs are BADAS-3.0's (same BADAS3Output fields).

What runs on the interleaved output stream and what runs per instance (phases=2):
  * the risk smoother and the sustained-alert rule run once, on the interleaved outputs (8 Hz). The smoother's time
    constants are in seconds; at 8 Hz the configured values apply as they are (BADAS-3.0's rate, bit for bit); with
    one phase the session steps it at 4 Hz with per-step values derived from the same constants
    (badas3/smoothing.py). `risk.sustain_k` counts interleaved outputs (3.1: k = 1, so one output above the
    threshold, as with one phase).
  * MotionStream (the long-horizon ego) is fed by instance 0 only: one MotionStream tick every second instance-0
    output, 2 Hz (0.5 s), exactly the cadence it was trained and validated at; `past_path` reads it.
  * memory: one K/V cache and one set of static buffers (and, compiled, one set of CUDA graphs) per instance; the
    weights are shared.

Timing contract. Frames must arrive at the model rate (config.fps, 8 Hz): the ring holds the
last 16 frames and every push once the ring is full runs the model on it, so the model ticks
at the frame rate. The trajectory assembler is a different clock: it is fed every
`stitcher_stride_s` seconds (config.stitcher["stride_s"], 0.5 s) and never at the 8 Hz tick
rate. The stitcher was trained on 0.5 s strides; pushing every tick would hand it 60 ms
strides it has never seen, and the fused trajectory would drift. Between assembler pushes,
`StreamState.assembled` repeats the last assembled trajectory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch

from .configuration_badas3 import BADAS3Config
from .modeling_badas3 import BADAS3Model, BADAS3Output
from .modeling_badas31 import BADAS31Model, LongEgoUnavailable
from .multiview import fuse_views
from .presentation import CameraMeta, crop_columns, multiview_columns, plan_presentation
from .processing_badas3 import FrameRing
from .assembly import AssembledTrajectory, TrajectoryAssembler
from .release import SustainedAlert
from .smoothing import RiskSmoother

DEPLOY_PHASES_31 = 2        # BADAS-3.1 deploys as two one-frame-offset stream instances (8 Hz)


@dataclass
class StreamState:
    """What the session knows after one model tick."""
    time: float                                   # anchor time of this window (the pushed frame's t_seconds)
    tick: int                                     # 0-based model tick index
    output: BADAS3Output                          # raw + integrated outputs, batch 1
    risk_smoothed: float                          # RiskSmoother output (equals risk_prob when smoothing is off)
    assembled: Optional[AssembledTrajectory]      # trajectory so far; None until the first assembler push
    assembled_now: bool = False                   # True on the ticks where the assembler was fed
    risk_alert: Optional[bool] = None             # a model with a release spec (BADAS-3.1): its sustained-alert rule
    phase: int = 0                                # BADAS-3.1: the stream instance (one-frame offset) that produced it


class StreamingSession:
    """Owns a GPU frame ring, a runtime, a risk smoother and a trajectory assembler.

    runtime_or_model: a BADAS3Model (eager, or after .warmup()) or a badas3.export.TensorRTRuntime;
        anything callable as fn(video, speed_mps=..., speed_source=...) -> BADAS3Output works.
    device: inferred from the model or runtime when None.
    stitcher_stride_s: assembler feed period; None uses config.stitcher["stride_s"].
    risk_smoother: a RiskSmoother; None builds one from config.risk_smoothing (a no-op smoother
        when config disables smoothing).
    assembler: a TrajectoryAssembler; None builds one from the model's own stitcher when a
        BADAS3Model is given. A TensorRTRuntime carries no stitcher, so pass an assembler
        explicitly (built from BADAS3Model.stitcher) or leave `assembled` as None.
    speed_source / speed_mps: mirror BADAS3Model.forward; with "sensor", pass the current speed
        to every push_frame call.
    trail_factor: None, the assembler is fed the speed used (with "fewshot": head speed x the model's speed
        factor). A number: the assembled trail's own factor (a source profile's `track:stitcher`), and the
        assembler is fed head speed x that factor instead. One factor either way, applied once.
    is_bgr: frames are OpenCV BGR by default; pass False for RGB frames.
    camera: BADAS-3.1 only: the camera (with its horizontal FOV, a camera wider than the release's `wide_camera.hfov_ref`
        is streamed as three views, fused and risk-gated; badas3.multiview); the camera (`badas3.presentation.CameraMeta`) for the release's presentation policy; None
        reads it from the first frame's size (no FOV: the pixel aspect). The policy decides the transform (identity for
        16:9, the bounded side pad for a portrait / narrow camera); there is no presentation option.
    streamer: BADAS-3.1 only: the model's runtime (`model.streamer(compile=..., cuda_graph=...)`), or one per phase (a
        list); None builds them, eager. `compile` builds them compiled with CUDA graphs (on a CUDA device).
    phases: BADAS-3.1 only: the number of one-frame-offset stream instances, 2 (8 Hz, the deployment mode, the default
        when None) or 1 (one instance, 4 Hz). The v3.1.0 config.json still records `stream.phases` 1, which predates the
        8 Hz deployment decision; the session does not read it (a config change to 2 is proposed).
    long_ego: BADAS-3.1 only: its long-horizon ego is the release's MotionStream (`release.long_ego`), not a stitcher:
        the session runs it on every output (a MotionStream tick every second output, graphed on CUDA) when the release
        ships it, and `past_path(horizon_s)` reads it; `assembled` stays None. False: no long-horizon ego.
    """
    def __init__(self, runtime_or_model, config: BADAS3Config, device: Optional[Union[str, torch.device]] = None,
                 stitcher_stride_s: Optional[float] = None, risk_smoother: Optional[RiskSmoother] = None,
                 assembler: Optional[TrajectoryAssembler] = None, speed_source: Optional[str] = None,
                 is_bgr: bool = True, trail_factor: Optional[float] = None, streamer=None, compile: bool = False,
                 camera=None, long_ego: bool = True, phases: Optional[int] = None):
        self.runtime = runtime_or_model
        self.config = config
        self.speed_source = speed_source or config.speed_default_source
        self.trail_factor = None if trail_factor is None else float(trail_factor)
        self.streamer = None
        self.streamers = []                                 # BADAS-3.1: one stream instance per phase
        self.phases = 1
        self.camera = camera
        self.plan = None                                    # the presentation policy's transform (BADAS-3.1)
        self.alert = None
        self.views = None                                   # wide camera: the multi-view column ranges (badas3.multiview)
        if isinstance(runtime_or_model, BADAS31Model):     # BADAS-3.1: the session drives the model's stream
            dev = device if device is not None else runtime_or_model.trunk.embed.weight.device
            cuda = torch.device(dev).type == "cuda"
            wide = runtime_or_model.release.wide_camera
            if wide is not None and camera is not None:      # a camera wider than the reference: three views (batch 3)
                self.views = multiview_columns(camera, wide.hfov_ref, wide.multiview)
            self.phases = int(DEPLOY_PHASES_31 if phases is None else phases)
            if not 1 <= self.phases <= runtime_or_model.frames_per_step:
                raise ValueError(f"phases {self.phases}: 1..{runtime_or_model.frames_per_step} one-frame-offset streams")
            if streamer is None:
                self.streamers = [runtime_or_model.streamer(3 if self.views else 1, dev, compile=compile and cuda,
                                                            cuda_graph=compile and cuda) for _ in range(self.phases)]
            else:
                self.streamers = list(streamer) if isinstance(streamer, (list, tuple)) else [streamer]
                if len(self.streamers) != self.phases or len({id(x) for x in self.streamers}) != self.phases:
                    raise ValueError(f"{self.phases} phase(s) need {self.phases} distinct streamer(s), got "
                                     f"{len(self.streamers)}")
            self.streamer = self.streamers[0]               # phase 0 (feeds MotionStream)
        elif phases not in (None, 1):
            raise ValueError("phases: BADAS-3.1 only (BADAS-3.0 ticks on every frame)")
        is_model = isinstance(runtime_or_model, (BADAS3Model, BADAS31Model))
        if device is None:
            if is_model:
                device = next(runtime_or_model.parameters()).device
            elif hasattr(runtime_or_model, "device"):
                device = runtime_or_model.device
            else:
                device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        dtype = next(runtime_or_model.parameters()).dtype if is_model else torch.float32
        # BADAS-3.1 with a graphed streamer: the frame preprocessing is recorded too (FrameRing cuda_graph)
        graphed = self.streamer is not None and getattr(self.streamer, "_graph_wanted", False)
        self.ring = FrameRing(device=self.device, num_frames=config.num_frames, image_size=config.image_size,
                              image_mean=config.image_mean, image_std=config.image_std, dtype=dtype, is_bgr=is_bgr,
                              cuda_graph=graphed)
        self.view_rings = None
        if self.views:                                      # one ring per view; `ring` keeps the frame count
            self.view_rings = [FrameRing(device=self.device, num_frames=config.num_frames, image_size=config.image_size,
                                         image_mean=config.image_mean, image_std=config.image_std, dtype=dtype,
                                         is_bgr=is_bgr, cuda_graph=graphed) for _ in self.views]
        self.stitcher_stride_s = float(config.stitcher["stride_s"] if stitcher_stride_s is None else stitcher_stride_s)
        if self.stitcher_stride_s <= 0:
            raise ValueError("stitcher_stride_s must be positive")
        # the smoother's time constants are in seconds: it is stepped at the output rate (BADAS-3.0, and BADAS-3.1 with
        # two phases: config.fps, the reference rate, so its configured values as they are; BADAS-3.1 with one phase:
        # one tick per tubelet, config.fps / 2)
        steps = int(getattr(runtime_or_model, "frames_per_step", 1) or 1) if self.streamer is not None else 1
        out_rate = float(config.fps) * self.phases / steps
        self.risk_smoother = risk_smoother if risk_smoother is not None else RiskSmoother(
            config.risk_smoothing, rate_hz=None if out_rate == float(config.fps) else out_rate)
        self.long_ego = None
        if self.streamer is not None:                       # BADAS-3.1: MotionStream, never a stitcher trail
            if assembler is not None:
                raise ValueError("BADAS-3.1's long-horizon ego is MotionStream (release.long_ego); a stitcher assembler "
                                 "is BADAS-3.0's")
            if long_ego and runtime_or_model.release.long_ego.family == "motionstream":
                from .motionstream import LongEgoPose
                self.long_ego = LongEgoPose.for_model(runtime_or_model)
                self.long_ego.prepare(self.streamer.tokens[:1])     # its CUDA tick recorded now, not at the first output
        elif assembler is None and is_model and hasattr(runtime_or_model, "stitcher"):
            assembler = TrajectoryAssembler(runtime_or_model.stitcher, context=config.stitcher["context_windows"],
                                            dt=config.dt, standstill_gate_mps=config.standstill_gate_mps,
                                            device=self.device)
        self.assembler = assembler
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Forget every frame, tick, smoothed risk and assembled window. Call at a stream cut."""
        self.ring.reset()
        self.risk_smoother.reset()
        if self.assembler is not None:
            self.assembler.reset()
        if self.long_ego is not None:
            self.long_ego.reset()
        if self.streamer is not None:
            for s in self.streamers:
                s.reset()
            for r in self.view_rings or ():
                r.reset()
            self.alert = SustainedAlert(self.runtime.release.risk)
        self.tick = 0
        self.last_time: Optional[float] = None
        self.last_stitch_time: Optional[float] = None
        self.assembled: Optional[AssembledTrajectory] = None
        self.last_state: Optional[StreamState] = None

    @property
    def ready(self) -> bool:
        return self.ring.ready

    # ------------------------------------------------------------------ main loop
    @torch.inference_mode()
    def push_frame(self, frame_uint8_hwc: Union[np.ndarray, torch.Tensor], t_seconds: float,
                   speed_mps: Optional[float] = None) -> Optional[StreamState]:
        """Preprocess one frame, roll it into the ring and, once 16 frames are present, run one model tick.

        Returns None while the ring is filling (BADAS-3.1 with one phase: also between tubelets), else the StreamState
        for the window ending at t_seconds. t_seconds must increase across calls."""
        t = float(t_seconds)
        if self.last_time is not None and t <= self.last_time:
            raise ValueError(f"t_seconds must increase: {t} after {self.last_time}")
        self.last_time = t
        if self.view_rings is not None:                    # a wide camera: three crops at the reference FOV
            for r, cols in zip(self.view_rings, self.views):
                r.push(crop_columns(frame_uint8_hwc, cols))
            self.ring.count += 1
        elif self.streamer is not None:                    # BADAS-3.1: the release's presentation policy
            if self.plan is None:
                if isinstance(frame_uint8_hwc, np.ndarray):
                    h, w = frame_uint8_hwc.shape[:2]
                else:                                       # an HxWxC tensor (run_stream's GPU frames)
                    h, w = frame_uint8_hwc.shape[0], frame_uint8_hwc.shape[1]
                pres = self.runtime.release.presentation
                self.plan = plan_presentation(self.camera or CameraMeta(int(w), int(h)), pres.a_lo, pres.a_hi)
            if not self.plan.identity:
                if isinstance(frame_uint8_hwc, np.ndarray):
                    frame_uint8_hwc = self.plan.apply(frame_uint8_hwc)
                else:
                    frame_uint8_hwc = self.plan.apply(frame_uint8_hwc.permute(2, 0, 1)).permute(1, 2, 0)
        video = self.ring.push(frame_uint8_hwc) if self.view_rings is None else None
        if not self.ring.ready:
            return None
        kw = {"speed_source": self.speed_source}
        if speed_mps is not None:
            kw["speed_mps"] = torch.as_tensor([float(speed_mps)], device=self.device)
        phase = 0
        if self.streamer is not None:
            phase = (self.ring.count - self.config.num_frames) % self.runtime.frames_per_step
            if phase >= self.phases:                        # BADAS-3.1, one phase: between two tubelets
                return None
            stream = self.streamers[phase]                  # the instance whose tubelet ends at this frame
            lead = phase == 0                               # instance 0 feeds MotionStream
            if self.view_rings is not None:
                video = torch.cat([r.buffer for r in self.view_rings], 0)
                if "speed_mps" in kw:
                    kw["speed_mps"] = kw["speed_mps"].expand(len(self.view_rings))
                kw["gate"] = False                          # the gate acts on the fused output
            if self.long_ego is not None and lead:         # its last tick has copied the window tokens it read
                self.long_ego.fence()
            if not stream.started:
                out = stream.start(video, **kw)             # the cold-start window
            else:
                out = stream.step(video[:, :, -self.runtime.frames_per_step:], **kw)
            if self.long_ego is not None and lead:         # queued beside the heads (from the trunk's event) before
                tok = stream.tokens                        # the host read below; the centre view of a wide camera
                self.long_ego.push(tok[1:2] if self.view_rings is not None else tok, t, after=stream.tokens_ready)
            if self.view_rings is not None:                 # fused, then the risk gate
                out = self.runtime.apply_risk_gate(fuse_views(out))
        else:
            out = self.runtime(video, **kw)
        p = float(out.risk_prob[0])                    # the only host read of the tick
        risk = self.risk_smoother.smooth(self.tick, p)
        alert = None if self.alert is None else self.alert.push(p)
        stitched = False
        if self.assembler is not None and self._stitch_due(t):  # queued after that read, without a host sync: the
            self._assemble(out, t)                             # stitcher runs on the GPU after the output is ready
            stitched = True
        state = StreamState(time=t, tick=self.tick, output=out, risk_smoothed=risk, assembled=self.assembled, risk_alert=alert,
                            assembled_now=stitched, phase=phase)
        self.tick += 1
        self.last_state = state
        return state

    def _assemble(self, out: BADAS3Output, t: float) -> None:
        # kept on the device (a float32 0-d tensor, the same value the host float had); read when the trail is
        if self.trail_factor is None:
            v = out.speed_mps[0].float().clone()
        else:                                          # float32, as the offline run multiplies it
            dev = out.speed_head_mps.device
            f = getattr(self, "_trail_factor_t", None)
            if f is None or f.device != dev:
                f = self._trail_factor_t = torch.tensor(np.float32(self.trail_factor), device=dev)
            v = out.speed_head_mps[0].float() * f
        self.assembler.add(out.pooled_tokens[0], out.pose_controls[0], v, t)
        self.assembled = self.assembler.lazy_trajectory()     # fused and integrated when the trail is read
        self.last_stitch_time = t

    def past_path(self, horizon_s: Optional[float] = None):
        """BADAS-3.1: the long-horizon past path (MotionStream, `LongEgoPose.past_path`): (Q + 1, 3) of (x forward,
        y left, yaw) every 0.5 s back from the newest MotionStream tick, in the current vehicle frame; None before the
        first tick. Raises LongEgoUnavailable when the session runs no long-horizon ego."""
        if self.long_ego is None:
            raise LongEgoUnavailable("this session runs no long-horizon ego (BADAS-3.0 sessions use `assembled`; a "
                                     "BADAS-3.1 release without long_ego, or long_ego=False)")
        return self.long_ego.past_path(horizon_s)

    def close_trail(self) -> Optional[AssembledTrajectory]:
        """At the end of a stream: feed the newest window to the assembler when its tick did not (the last window
        always closes the trail, as the offline run does) and return the assembled trajectory."""
        last = self.last_state
        if self.assembler is not None and last is not None and not last.assembled_now:
            self._assemble(last.output, last.time)
            last.assembled, last.assembled_now = self.assembled, True
        return self.assembled

    def _stitch_due(self, t: float) -> bool:
        if self.last_stitch_time is None:
            return True
        # half a frame of slack so 0.5 s strides sampled on an 8 Hz grid do not skip a beat
        return t - self.last_stitch_time >= self.stitcher_stride_s - 0.5 / self.config.fps


__all__ = ["StreamingSession", "StreamState"]
