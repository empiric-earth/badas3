"""The per-frame state an overlay frame is drawn from.

`render_frame(state, geometry, style)` in `badas3.overlay.draw` is a pure function of an
`OverlayState`. The offline renderer builds one state per display frame from an
`OverlaySession` (a finished clip); the streaming renderer builds one from the live
`StreamingSession`. Both feed the same drawing code, so the two outputs share one look.

Frame conventions (the model's): positions in metres, x forward, y LEFT, heading psi
counter-clockwise positive. World coordinates below are the stitcher's world frame, the ego
frame of the first window; the drawing code re-expresses everything in the ego frame of the
current display frame (heading-up bird's-eye view).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class OverlayState:
    """Everything one composed frame needs. Arrays are numpy, world frame, metres / radians / seconds."""
    t: float                                        # display time, seconds from the clip start
    camera_bgr: np.ndarray                          # the source frame at native resolution, BGR uint8
    ready: bool                                     # False while the first 2 s window is still filling
    position: np.ndarray = field(default_factory=lambda: np.zeros(2))   # ego position now (2,)
    heading: float = 0.0                            # ego heading now, CCW+
    speed_mps: float = 0.0                          # ego speed now (the speed the trail was integrated with)
    risk: Optional[float] = None                    # smoothed collision-risk probability now, None before ready
    trail: Optional[np.ndarray] = None              # (n, 2) ego path from the clip start to now
    trail_provisional_from: Optional[int] = None    # index into trail from which points may still move (streaming)
    futures: Optional[np.ndarray] = None            # (K, T, 2) candidate futures in world coordinates
    probs: Optional[np.ndarray] = None              # (K,) mode probabilities
    risk_history: Optional[np.ndarray] = None       # (N,) whole-clip smoothed risk, for the timeline strip
    risk_history_t: Optional[np.ndarray] = None     # (N,) display times of risk_history; None -> strip indexed by sample
    speed_history: Optional[np.ndarray] = None      # (N,) whole-clip speed in m/s at risk_history_t, for the speed strip
    timeline_end: Optional[float] = None            # display time at progress 1.0 (the strip's right edge)
    progress: float = 0.0                           # position of the timeline cursor in [0, 1]
    label: Optional[str] = None                     # bottom-left caption; None -> the style's default

    @property
    def best_mode(self) -> Optional[int]:
        return None if self.probs is None else int(np.argmax(self.probs))


__all__ = ["OverlayState"]
