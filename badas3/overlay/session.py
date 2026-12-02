"""The inference stage of the overlay: one video -> every per-window output -> one assembled trajectory.

    from badas3 import BADAS3Model, BADAS3VideoProcessor
    from badas3.overlay import OverlaySession

    model = BADAS3Model.from_pretrained("empiricearth/badas-3.0").to("cuda")
    processor = BADAS3VideoProcessor.from_pretrained("empiricearth/badas-3.0")
    session = OverlaySession.run(model, processor, "drive.mp4")     # ~1 min per 3 min of video on an A100
    session.save("drive.badas3.npz")                                 # the renderer never runs the model

What it does, in order (the same rules as the streaming session, applied to a whole file):
  1. decode the video once, sequentially; keep the model frames (k / 8 s -> source frame round(k / 8 * fps)),
     each resized by the processor's contract (256x256 INTER_AREA, RGB, ImageNet mean/std);
  2. END-anchored windows: anchor k (k >= 15) is model frames k-15..k, anchor time k / 8 s; the encoder runs
     batched under bf16 autocast, the heads in float32 on the tokens (`BADAS3Model.from_tokens`);
  3. the trajectory assembler (the exp005 stitcher) runs on every `stitch_stride_s` = 0.5 s anchor plus the
     last one, the stride it was trained at; it yields positions, heading, fused speed and yaw rate on a 0.1 s
     grid from anchor_t[0] - 1.9 s to the last anchor;
  4. the production risk smoother runs causally over the raw per-window probabilities;
  5. a frame-convention self-check: sign agreement of the yaw rate between the assembled trail, the chosen
     future's first 0.5 s and the pose head, over windows where both exceed 0.05 rad/s. Expect >= 0.95 on any
     clip with turns; a low value means a sign convention broke somewhere upstream.

Speed: `speed_source` "head" (video only, default), "fewshot" (head x the model's speed factor), or "sensor" with a
`speed_mps(t)` callable. `profile` (badas3.profile.SourceProfile) carries the source's presentation and speed factor,
as in `badas3.pipeline.run_video`.

Offline note. The trail is the final assembly, so at time t its newest 1.9 s already uses windows anchored up
to 1.9 s later. Right for a processed video; `badas3.overlay.streaming` is the causal form.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from typing import Callable, Dict, Optional

import numpy as np
import torch

from ..modeling_badas3 import BADAS3Model, integrate_forward_stopping
from ..processing_badas3 import BADAS3VideoProcessor
from ..smoothing import RiskSmoother


def _run_runtime(runtime, x: torch.Tensor, kw: dict):
    """Run `runtime` over the batch `x` in chunks of its batch size (1 for a TensorRT engine) and return
    an object carrying the fields OverlaySession reads, concatenated along the batch."""
    from types import SimpleNamespace
    bs = int(getattr(runtime, "batch_size", 1) or 1)
    outs = []
    for j in range(0, x.shape[0], bs):
        kwj = dict(kw)
        if "speed_mps" in kwj:
            kwj["speed_mps"] = kwj["speed_mps"][j:j + bs]
        outs.append(runtime(x[j:j + bs], **kwj))
    fields = ("trajectory_logits", "trajectory_controls", "pose_controls", "speed_head_mps", "speed_mps", "risk_prob", "pooled_tokens")
    return SimpleNamespace(**{f: torch.cat([getattr(o, f).float() for o in outs], 0) for f in fields})


@dataclass
class OverlaySession:
    """Per-window outputs for a whole clip plus the assembled trajectory. Save/load as .npz."""
    # clip
    fps: float                                  # source frame rate
    n_frames: int                               # source frames
    model_fps: float
    dt: float
    src_index: np.ndarray                       # (M,) source frame index of every model frame
    # per anchor (N = M - 15)
    anchor_t: np.ndarray                        # (N,) seconds
    trajectory_logits: np.ndarray               # (N, K)
    trajectory_controls: np.ndarray             # (N, K, T, 2) (a, kappa)
    pose_controls: np.ndarray                   # (N, 2, 19)
    speed_head_mps: np.ndarray                  # (N,)
    speed_mps: np.ndarray                       # (N,) the speed used for this window
    risk_raw: np.ndarray                        # (N,)
    risk: np.ndarray                            # (N,) smoothed
    # assembled trajectory on the dt grid
    stitch_index: np.ndarray                    # (W,) anchors fed to the stitcher
    trail_t0: float
    trail_positions: np.ndarray                 # (n, 2) world, forward/left of the first window
    trail_heading: np.ndarray                   # (n,) CCW+
    trail_speed: np.ndarray                     # (n,) m/s (fused)
    trail_yaw_rate: np.ndarray                  # (n,) rad/s
    # bookkeeping
    meta: Dict = field(default_factory=dict)    # model id, speed_source, speed_factor, agreement stats, timings

    # ------------------------------------------------------------------ derived
    @property
    def trail_times(self) -> np.ndarray:
        return self.trail_t0 + np.arange(len(self.trail_positions)) * self.dt

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps

    def pose_at(self, t: float):
        """(position (2,), heading, speed) on the trail at time t, linearly interpolated, clamped to the grid."""
        tg = self.trail_times
        tc = float(np.clip(t, tg[0], tg[-1]))
        P = self.trail_positions
        return (np.array([np.interp(tc, tg, P[:, 0]), np.interp(tc, tg, P[:, 1])]),
                float(np.interp(tc, tg, self.trail_heading)), float(np.interp(tc, tg, self.trail_speed)))

    def trail_until(self, t: float) -> np.ndarray:
        """Trail points up to time t, closed at the interpolated position."""
        tg = self.trail_times
        k = int(np.searchsorted(tg, min(max(t, tg[0]), tg[-1]), side="right"))
        pos, _, _ = self.pose_at(t)
        return np.concatenate([self.trail_positions[:k], pos[None]], 0) if k > 0 else pos[None]

    def risk_at(self, t: float) -> float:
        return float(np.interp(t, self.anchor_t, self.risk))

    def futures_world(self, ema: float = 0.5, v0_from_trail: bool = True):
        """Per-anchor candidate futures in world coordinates and mode probabilities.

        ema: exponential smoothing in CONTROL space across consecutive anchors (mode k is the same
        fixed anchor every window, so smoothing the controls of mode k is well defined); 0 disables.
        v0_from_trail: decode each future with the assembled trail's fused speed at the anchor instead of
        the window's own speed, so the future leaves the trail at the speed the trail was drawn with.
        Returns futures (N, K, T, 2), probs (N, K)."""
        N, K, T, _ = self.trajectory_controls.shape
        tg = self.trail_times
        ctrl = np.array(self.trajectory_controls, dtype=np.float64)
        lg = np.array(self.trajectory_logits, dtype=np.float64)
        if ema > 0:
            for i in range(1, N):
                ctrl[i] = ema * ctrl[i - 1] + (1 - ema) * ctrl[i]
                lg[i] = ema * lg[i - 1] + (1 - ema) * lg[i]
        v0 = np.interp(self.anchor_t, tg, self.trail_speed) if v0_from_trail else self.speed_mps
        # display decode: a braking candidate stops where the brake stops the car (integrate_forward_stopping)
        xy = integrate_forward_stopping(torch.from_numpy(ctrl.reshape(N * K, T, 2)).float(),
                                        torch.from_numpy(np.repeat(v0, K)).float(), self.dt).view(N, K, T, 2).numpy()
        X = np.stack([np.interp(self.anchor_t, tg, self.trail_positions[:, 0]),
                      np.interp(self.anchor_t, tg, self.trail_positions[:, 1])], 1)          # (N, 2)
        psi = np.interp(self.anchor_t, tg, self.trail_heading)
        c, s = np.cos(psi), np.sin(psi)
        uf = np.stack([c, s], 1)[:, None, None, :]                                           # forward unit vector
        ul = np.stack([-s, c], 1)[:, None, None, :]                                          # left unit vector
        fut = X[:, None, None, :] + xy[..., :1] * uf + xy[..., 1:2] * ul
        e = np.exp(lg - lg.max(1, keepdims=True))
        return fut, e / e.sum(1, keepdims=True)

    # ------------------------------------------------------------------ io
    def save(self, path) -> None:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "meta"}
        import json
        np.savez_compressed(path, meta=np.array(json.dumps(self.meta)), **d)

    @classmethod
    def load(cls, path) -> "OverlaySession":
        import json
        z = np.load(path, allow_pickle=False)
        kw = {}
        for f in fields(cls):
            if f.name == "meta":
                kw["meta"] = json.loads(str(z["meta"]))
            else:
                v = z[f.name]
                kw[f.name] = v.item() if v.ndim == 0 else v
        return cls(**kw)

    # ------------------------------------------------------------------ inference
    @classmethod
    @torch.inference_mode()
    def run(cls, model: BADAS3Model, processor: BADAS3VideoProcessor, video, device=None, batch_size: int = 16,
            speed_source: Optional[str] = None, speed_mps: Optional[Callable[[float], float]] = None,
            stitch_stride_s: Optional[float] = None, autocast_dtype=torch.bfloat16,
            risk_smoother: Optional[RiskSmoother] = None, progress: Optional[Callable[[str], None]] = print,
            runtime=None, profile=None) -> "OverlaySession":
        """Run the model over a whole video file. See the module docstring for the steps.

        `runtime`: a badas3.export.TensorRTRuntime (or any callable fn(video, speed_source=..., speed_mps=...)
        -> BADAS3Output) that replaces the per-window forward; `model` still supplies the config and the
        stitcher. An engine is static batch 1 unless exported otherwise, so windows are run one at a time
        up to `runtime.batch_size` when it has one."""
        from ..pipeline import Engine, run_video
        cfg = model.config
        device = torch.device(device) if device is not None else next(model.parameters()).device
        log = progress or (lambda s: None)
        t_all = time.time()
        # 1-4. decode once, preprocess once (reference: the processor's INTER_AREA), batched windows, assembled
        # trajectory, causal risk smoothing: the shared frame pipeline
        engine = Engine(model, "tensorrt" if runtime is not None else "eager", runtime, autocast_dtype)
        r = run_video(model, video, engine, mode="reference", device=device, batch_size=batch_size,
                      speed_source=speed_source, speed_mps=speed_mps, stitch_stride_s=stitch_stride_s,
                      risk_smoother=risk_smoother, progress=log, profile=profile)
        N, anchor_t, P, psi, w_f = len(r.anchor), r.t, r.trail_positions, r.trail_heading, r.trail_yaw_rate
        t0, length = r.trail_t0, float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        out = dict(trajectory_logits=r.trajectory_logits, trajectory_controls=r.trajectory_controls,
                   pose_controls=r.pose_controls, speed_mps=r.speed_mps)
        src, stride_s, t_model = r.meta["speed_source"], r.meta["stitch_stride_s"], r.meta["model_seconds"]
        log(f"[assemble] {len(r.stitch_index)} windows -> {len(P)} grid steps; path {length:.0f} m, "
            f"net heading {np.degrees(psi[-1]):.0f} deg")

        # 5. convention self-check
        tg = t0 + np.arange(len(P)) * cfg.dt
        w_trail = np.interp(anchor_t, tg, w_f)
        best = out["trajectory_logits"].argmax(1)
        w_future = np.array([out["trajectory_controls"][i, best[i], :5, 1].mean() for i in range(N)]) * out["speed_mps"]
        w_pose = out["pose_controls"][:, 1, -1] * out["speed_mps"]
        def agree(a, b):
            m = (np.abs(a) > 0.05) & (np.abs(b) > 0.05)
            return (float(np.mean(np.sign(a[m]) == np.sign(b[m]))) if m.any() else float("nan")), int(m.sum())
        af, nf = agree(w_trail, w_future); ap, npo = agree(w_trail, w_pose)
        log(f"[convention] yaw-rate sign agreement trail vs future {af:.2f} (n={nf}), trail vs pose head {ap:.2f} (n={npo})")

        meta = dict(model=getattr(cfg, "_name_or_path", "") or "badas3", speed_source=src, speed_factor=r.meta["speed_factor"],
                    trail_factor=r.meta["trail_factor"], stitch_stride_s=stride_s, agreement_future=af, agreement_future_n=nf, agreement_pose=ap, agreement_pose_n=npo,
                    path_length_m=length, net_heading_deg=float(np.degrees(psi[-1])), model_seconds=t_model,
                    total_seconds=time.time() - t_all, video=str(video))
        session = r.to_overlay_session()
        session.meta = meta
        return session


__all__ = ["OverlaySession"]
