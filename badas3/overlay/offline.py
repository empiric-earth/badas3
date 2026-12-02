"""Offline overlay: a finished `OverlaySession` + the source video -> an mp4 at the source frame rate.

    from badas3.overlay import OverlaySession, render_video, render_overlay

    render_video(session, "drive.mp4", "drive_overlay.mp4")                 # from a saved / computed session
    render_overlay(model, processor, "drive.mp4", "drive_overlay.mp4")     # infer + render in one call

Per display frame at time t the ego pose, trail and speed are interpolated from the assembled 0.1 s
grid, so the car moves continuously at the source frame rate; the futures refresh at the model's 8 Hz
and are linearly blended between consecutive anchors so they never snap. The BEV scale is fitted once
per clip (`BevGeometry.fit`): p95 forward reach of the chosen future, never closer than 20 m, never
wider than 60 m.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Iterator, Optional, Tuple

import numpy as np

from .draw import BevGeometry, OverlayStyle, camera_width, render_frame
from .session import OverlaySession
from .state import OverlayState
from .video import VideoWriter, iter_frames, probe


def fit_geometry(session: OverlaySession, style: OverlayStyle, futures: Optional[np.ndarray] = None,
                 probs: Optional[np.ndarray] = None, cam_aspect: float = 16 / 9) -> BevGeometry:
    """Fit the page to this clip: the p95 forward reach of the chosen future (map scale), the peak speed
    (rail range) and the camera aspect (the panel row)."""
    if futures is None or probs is None:
        futures, probs = session.futures_world()
    best = probs.argmax(1)
    reach = [np.max(np.linalg.norm(futures[i, best[i]] - futures[i, best[i], :1], axis=1)) for i in range(len(best))]
    return BevGeometry.fit(style, float(np.percentile(reach, 95)) if reach else style.min_reach_m,
                           float(session.trail_speed.max()), cam_aspect=cam_aspect)


def blended_futures(session: OverlaySession, futures: np.ndarray, probs: np.ndarray, t: float) -> Tuple[np.ndarray, np.ndarray]:
    """Futures and probabilities at display time t: the latest anchor n <= t blended into anchor n - 1
    by w = (t - t_n) / (t_n - t_{n-1}) (per mode, world coordinates), so an update does not snap."""
    at = session.anchor_t
    n = max(int(np.searchsorted(at, t, side="right")) - 1, 0)
    if n >= 1:
        w = float(np.clip((t - at[n]) / (at[n] - at[n - 1]), 0.0, 1.0))
        return (1 - w) * futures[n - 1] + w * futures[n], (1 - w) * probs[n - 1] + w * probs[n]
    return futures[n], probs[n]


def iter_states(session: OverlaySession, video, style: Optional[OverlayStyle] = None, ema: float = 0.5,
                t_start: Optional[float] = None, t_end: Optional[float] = None, out_fps: Optional[float] = None,
                blend: bool = True, label: Optional[str] = None,
                time_overrides: Optional[Dict[int, float]] = None) -> Iterator[Tuple[OverlayState, BevGeometry]]:
    """Yield (state, geometry) per display frame. `out_fps` steps the source rate down by an integer factor.

    `time_overrides` maps a source frame index to the display time its state is evaluated at, in place of
    frame / fps. A narrator freezing on a window's anchor frame passes the window's exact anchor time, so the
    frozen picture is the nearest frame while every readout (risk, speed, pose, futures, cursor) is the
    window's own value rather than an interpolation at the frame's time."""
    style = style or OverlayStyle()
    futures, probs = session.futures_world(ema=ema)
    fps, n_src, h, w = probe(video)
    geo = fit_geometry(session, style, futures, probs, cam_aspect=w / max(h, 1))
    step = 1 if not out_fps else max(1, int(round(fps / out_fps)))
    i0 = 0 if t_start is None else max(0, int(t_start * fps))
    i1 = n_src if t_end is None else min(n_src, int(t_end * fps))
    ids = list(range(i0, i1, step))
    t_end_display = max(n_src - 1, 1) / fps                 # the time the cursor reaches the right edge
    overrides = time_overrides or {}
    for i, cam in iter_frames(video, ids, bgr=True):
        t = float(overrides.get(i, i / fps))
        ready = t >= session.anchor_t[0]
        st = OverlayState(t=t, camera_bgr=cam, ready=ready, risk_history=session.risk, risk_history_t=session.anchor_t,
                          speed_history=getattr(session, "speed_mps", None),
                          timeline_end=t_end_display, progress=min(t / t_end_display, 1.0), label=label)
        if ready:
            st.position, st.heading, st.speed_mps = session.pose_at(t)
            st.trail = session.trail_until(t)
            st.futures, st.probs = blended_futures(session, futures, probs, t) if blend else \
                (futures[max(int(np.searchsorted(session.anchor_t, t, side="right")) - 1, 0)],
                 probs[max(int(np.searchsorted(session.anchor_t, t, side="right")) - 1, 0)])
            st.risk = session.risk_at(t)
        yield st, geo


def render_video(session: OverlaySession, video, out, style: Optional[OverlayStyle] = None, ema: float = 0.5,
                 t_start: Optional[float] = None, t_end: Optional[float] = None, out_fps: Optional[float] = None,
                 blend: bool = True, label: Optional[str] = None, crf: int = 18,
                 progress: Optional[Callable[[str], None]] = print) -> str:
    """Render the overlay mp4 for `session` over `video`. Returns the output path."""
    style = style or OverlayStyle()
    fps, n_src, h, w = probe(video)
    step = 1 if not out_fps else max(1, int(round(fps / out_fps)))
    cam_w = camera_width(h, w, style.panel_h)
    log = progress or (lambda s: None)
    t_run = time.time()
    n = 0
    with VideoWriter(out, cam_w, style.panel_h, fps / step, crf=crf) as wr:
        for st, geo in iter_states(session, video, style, ema, t_start, t_end, out_fps, blend, label):
            wr.write(render_frame(st, geo, style, cam_w=cam_w))
            n += 1
            if n % 600 == 0:
                log(f"  render {n} frames ({time.time() - t_run:.0f} s)")
    log(f"[render] {out}: {n} frames at {fps / step:.3g} fps, {cam_w}x{style.panel_h}, in {time.time() - t_run:.0f} s")
    return str(out)


def render_overlay(model, processor, video, out, session_path=None, style: Optional[OverlayStyle] = None,
                   ema: float = 0.5, out_fps: Optional[float] = None, t_start: Optional[float] = None,
                   t_end: Optional[float] = None, **run_kwargs) -> OverlaySession:
    """One call: run the model over `video` (or load `session_path` if it exists), render to `out`.
    `run_kwargs` go to `OverlaySession.run` (speed_source, speed_mps, profile, batch_size, ...)."""
    import os
    if session_path is not None and os.path.exists(session_path):
        session = OverlaySession.load(session_path)
    else:
        session = OverlaySession.run(model, processor, video, **run_kwargs)
        if session_path is not None:
            session.save(session_path)
    render_video(session, video, out, style=style, ema=ema, out_fps=out_fps, t_start=t_start, t_end=t_end)
    return session


__all__ = ["fit_geometry", "blended_futures", "iter_states", "render_video", "render_overlay"]
