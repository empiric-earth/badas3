"""Causal overlay for a live stream: the same drawing code fed by `badas3.streaming.StreamingSession`.

    from badas3 import BADAS3Model
    from badas3.overlay.streaming import StreamingOverlay

    model = BADAS3Model.from_pretrained("empiricearth/badas-3.0").warmup("cuda")
    ov = StreamingOverlay(model, model.config, camera_shape=(1080, 1920))
    for t, frame_bgr in camera_at_8_hz:
        composed = ov.push_frame(frame_bgr, t)          # a full overlay frame every tick, causal

Differences from the offline renderer, all consequences of causality:
  * the trail is the assembler's trajectory so far; its newest 1.9 s (`provisional_from_index`) still
    overlaps windows that have not arrived and is drawn thinner, it firms up as later windows land;
  * the BEV scale is fixed up front (`reach_m`, `v_max_mps`) instead of fitted to the clip, and the risk
    timeline strip shows the history so far, growing to the right;
  * futures are the latest window's, decoded with the window's own speed, not blended between ticks
    (there is no next tick yet). Pass a display tick between model ticks through `render_at(t, frame)` to
    draw an interpolated ego pose on the last trajectory.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..configuration_badas3 import BADAS3Config
from ..streaming import StreamingSession, StreamState
from .draw import BevGeometry, OverlayStyle, camera_width, render_frame
from .state import OverlayState


class StreamingOverlay:
    """Owns a StreamingSession and renders one composed frame per pushed camera frame."""

    def __init__(self, runtime_or_model, config: BADAS3Config, camera_shape: Tuple[int, int], style: Optional[OverlayStyle] = None,
                 reach_m: float = 60.0, v_max_mps: float = 33.0, label: Optional[str] = None, **session_kwargs):
        self.style = style or OverlayStyle()
        self.session = StreamingSession(runtime_or_model, config, **session_kwargs)
        self.config = config
        self.geo = BevGeometry.fit(self.style, reach_m, v_max_mps, cam_aspect=camera_shape[1] / max(camera_shape[0], 1))
        self.cam_w = camera_width(camera_shape[0], camera_shape[1], self.style.panel_h)
        self.label = label
        self.reset()

    def reset(self) -> None:
        self.session.reset()
        self.risk_history: list = []
        self.t_first: Optional[float] = None
        self.last: Optional[StreamState] = None

    @property
    def frame_size(self) -> Tuple[int, int]:
        """(width, height) of the composed frames."""
        return self.cam_w, self.style.panel_h

    # ------------------------------------------------------------------ main loop
    def push_frame(self, frame_bgr: np.ndarray, t_seconds: float, speed_mps: Optional[float] = None) -> np.ndarray:
        """Feed one camera frame at the model rate; return the composed overlay frame for time t."""
        if self.t_first is None:
            self.t_first = float(t_seconds)
        state = self.session.push_frame(frame_bgr, t_seconds, speed_mps=speed_mps)
        if state is not None:
            self.last = state
            self.risk_history.append(state.risk_smoothed)
        return self.render_at(float(t_seconds), frame_bgr)

    def render_at(self, t: float, frame_bgr: np.ndarray) -> np.ndarray:
        """Compose a frame for display time t from the latest model state (t may sit between ticks)."""
        st = OverlayState(t=t - (self.t_first or 0.0), camera_bgr=frame_bgr, ready=self.last is not None,
                          risk_history=np.asarray(self.risk_history, float) if self.risk_history else None, progress=1.0, label=self.label)
        if self.last is not None:
            out = self.last.output
            asm = self.last.assembled
            if asm is not None and len(asm.positions) >= 2:
                tg = asm.times
                tc = float(np.clip(t, tg[0], tg[-1]))
                pos = np.array([np.interp(tc, tg, asm.positions[:, 0]), np.interp(tc, tg, asm.positions[:, 1])])
                psi = float(np.interp(tc, tg, asm.heading))
                k = int(np.searchsorted(tg, tc, side="right"))
                st.trail = np.concatenate([asm.positions[:k], pos[None]], 0)
                st.trail_provisional_from = min(asm.provisional_from_index, len(st.trail) - 1)
                st.position, st.heading = pos, psi
                st.speed_mps = float(np.interp(tc, tg, asm.speed)) if asm.speed is not None else float(out.speed_mps[0])
            else:                                             # before the first assembler push: ego at the origin
                st.position, st.heading, st.speed_mps = np.zeros(2), 0.0, float(out.speed_mps[0])
            xy = out.trajectory_xy[0].float().cpu().numpy()                       # (K, T, 2) ego frame at the last tick
            c, s = np.cos(st.heading), np.sin(st.heading)
            uf, ul = np.array([c, s]), np.array([-s, c])
            st.futures = st.position + xy[..., :1] * uf + xy[..., 1:2] * ul
            lg = out.trajectory_logits[0].float().cpu().numpy()
            e = np.exp(lg - lg.max()); st.probs = e / e.sum()
            st.risk = float(self.last.risk_smoothed)
        return render_frame(st, self.geo, self.style, cam_w=self.cam_w)


__all__ = ["StreamingOverlay"]
