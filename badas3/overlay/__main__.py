"""Command line: python -m badas3.overlay VIDEO --out OUT.mp4 [--model empiricearth/badas-3.0] [--session cache.npz]

Runs the model over the video (or reuses a saved session), then renders the overlay.
"""
from __future__ import annotations

import argparse
import os
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m badas3.overlay", description="BADAS-3.0 video overlay: camera | heading-up BEV with the assembled ego trail, K futures, speed and collision risk.")
    ap.add_argument("video", help="input video (any container OpenCV opens)")
    ap.add_argument("--out", required=True, help="output mp4")
    ap.add_argument("--model", default="empiricearth/badas-3.0", help="HF id or local directory of the model (and processor)")
    ap.add_argument("--session", help="npz cache of the inference stage; reused if it exists, written otherwise")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--profile", help="the source's saved profile (python -m badas3.eval profile fit): presentation and speed factor")
    ap.add_argument("--speed-factor", type=float, metavar="K", help="a known speed factor instead of a profile: speed used = K x head speed")
    ap.add_argument("--panel-h", type=int, default=1080, help="output frame height; the camera is scaled to it at native aspect")
    ap.add_argument("--ema", type=float, default=0.5, help="control-space smoothing of the futures across windows (0 = off)")
    ap.add_argument("--no-blend", action="store_true", help="do not blend futures between consecutive 8 Hz updates")
    ap.add_argument("--out-fps", type=float, default=None, help="step the source frame rate down to about this (integer factor)")
    ap.add_argument("--t-start", type=float); ap.add_argument("--t-end", type=float)
    ap.add_argument("--label", default=None, help="caption text (default: the style's)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--render-only", action="store_true", help="only render from --session (no model load)")
    a = ap.parse_args(argv)

    from .draw import OverlayStyle
    from .offline import render_video
    from .session import OverlaySession
    style = OverlayStyle(panel_h=a.panel_h)
    if a.render_only or (a.session and os.path.exists(a.session)):
        if not a.session or not os.path.exists(a.session):
            print("--render-only needs an existing --session file", file=sys.stderr); return 2
        session = OverlaySession.load(a.session)
    else:
        import torch
        from ..modeling_badas3 import BADAS3Model
        from ..processing_badas3 import BADAS3VideoProcessor
        device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = BADAS3Model.from_pretrained(a.model).to(device).eval()
        processor = BADAS3VideoProcessor.from_pretrained(a.model)
        from ..profile import SourceProfile
        if a.profile and a.speed_factor is not None:
            print("--profile carries the speed factor; drop --speed-factor", file=sys.stderr); return 2
        profile = (SourceProfile.load(a.profile) if a.profile
                   else SourceProfile.fixed(a.speed_factor) if a.speed_factor is not None else None)
        session = OverlaySession.run(model, processor, a.video, device=device, batch_size=a.batch_size, profile=profile)
        if a.session:
            session.save(a.session); print(f"[session] saved {a.session}")
    render_video(session, a.video, a.out, style=style, ema=a.ema, t_start=a.t_start, t_end=a.t_end, out_fps=a.out_fps,
                 blend=not a.no_blend, label=a.label, crf=a.crf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
