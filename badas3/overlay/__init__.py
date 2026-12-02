"""Video overlay: camera | heading-up bird's-eye view with the assembled ego trail, the K candidate
futures, speed and collision risk, from a single BADAS-3.0 pass over a video.

Two stages, one drawing code:

    OverlaySession.run(model, processor, video)   video -> per-window outputs + assembled trail (.npz)
    render_video(session, video, out.mp4)         session + video -> overlay at the source frame rate
    render_overlay(model, processor, video, out)  both in one call
    python -m badas3.overlay video.mp4 --out overlay.mp4

`render_frame(state, geometry, style)` is a pure function of an `OverlayState`; the offline renderer and
`badas3.overlay.streaming.StreamingOverlay` (causal, for live cameras) both feed it. Style is code
(`OverlayStyle`), so every overlay made with this package looks the same; the few knobs that are meant to
vary per clip are the parameters of `render_video` (panel height, smoothing, output rate, time range).
"""
from .draw import FOCUS_MODES, BevGeometry, OverlayStyle, render_bev, render_frame
from .offline import fit_geometry, iter_states, render_overlay, render_video
from .session import OverlaySession
from .state import OverlayState
from .video import VideoWriter

__all__ = ["OverlaySession", "OverlayState", "OverlayStyle", "BevGeometry", "FOCUS_MODES", "render_frame", "render_bev",
           "render_video", "render_overlay", "iter_states", "fit_geometry", "VideoWriter"]
