#!/usr/bin/env python3
"""Time `badas3.overlay.draw.render_frame` at the worker's 1080p output size and split the time by section.

    OMP_NUM_THREADS=1 python scripts/bench_render_frame.py --frames 60

Synthetic session, no model, no GPU. Pass 1 times the unwrapped function (median of --repeat runs). Pass 2 wraps
Text.commit, Text.width, render_trace, dashed_polyline and numpy.full with a nesting-aware timer (exclusive time, so
nothing is counted twice) and prints the split. Set OMP_NUM_THREADS yourself for a repeatable run; --threads sets
the OpenCV thread count for the run and restores it afterwards (default: unchanged, as in the worker).
"""
import argparse
import os
import platform
import statistics
import sys
import time
from contextlib import contextmanager

import cv2
import numpy as np
import PIL
from PIL import features

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from test_overlay import synthetic_session  # noqa: E402

from badas3.overlay import OverlayState, OverlayStyle, draw, fit_geometry, render_frame  # noqa: E402

SECTIONS = ("text.commit", "text.width", "np.full calls", "trace", "dashed", "rest")


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _states(n, panel_h):
    s = synthetic_session(seconds=20.0, fps=30.0, kappa=0.02, v=10.0, yaw_rate=0.2)
    style = OverlayStyle(panel_h=panel_h)
    fut, pr = s.futures_world()
    geo = fit_geometry(s, style, fut, pr)
    cam = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    out = []
    for i in range(n):
        t = 2.5 + i * (15.0 / n)
        k = min(len(fut) - 1, int((t - 1.875) * 8))
        pos, hd, sp = s.pose_at(t)
        out.append(OverlayState(t=t, camera_bgr=cam, ready=True, position=pos, heading=hd, speed_mps=sp,
                                risk=float(s.risk[k]), trail=s.trail_until(t), futures=fut[k], probs=pr[k],
                                risk_history=s.risk, progress=t / 20.0, timeline_end=20.0))
    return out, geo, style


class _Timer:
    """Exclusive time per bucket: a wrapped call's time minus the time of wrapped calls nested inside it."""

    def __init__(self):
        self.t = {k: 0.0 for k in SECTIONS}
        self.n = {k: 0 for k in SECTIONS}
        self._stack = []

    def wrap(self, fn, bucket):
        def inner(*a, **kw):
            self._stack.append(0.0)
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                dt = time.perf_counter() - t0
                child = self._stack.pop()
                self.t[bucket] += dt - child
                self.n[bucket] += 1
                if self._stack:
                    self._stack[-1] += dt
        return inner


@contextmanager
def _wrapped(timer):
    saved = [(draw.Text, "commit", draw.Text.__dict__["commit"]), (draw.Text, "width", draw.Text.__dict__["width"]),
             (draw, "render_trace", draw.render_trace), (draw, "dashed_polyline", draw.dashed_polyline), (np, "full", np.full)]
    draw.Text.commit = timer.wrap(draw.Text.commit, "text.commit")
    draw.Text.width = staticmethod(timer.wrap(draw.Text.width, "text.width"))
    draw.render_trace = timer.wrap(draw.render_trace, "trace")
    draw.dashed_polyline = timer.wrap(draw.dashed_polyline, "dashed")
    np.full = timer.wrap(np.full, "np.full calls")
    try:
        yield
    finally:
        for owner, name, orig in saved:
            setattr(owner, name, orig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--repeat", type=int, default=3, help="timed runs of pass 1; the median is reported")
    ap.add_argument("--threads", type=int, default=None, help="OpenCV threads during the run (default: leave as is)")
    ap.add_argument("--panel-h", type=int, default=1080)
    a = ap.parse_args(argv)
    cv_threads = cv2.getNumThreads()
    torch = sys.modules.get("torch")
    torch_threads = torch.get_num_threads() if torch else None
    if a.threads is not None:
        cv2.setNumThreads(a.threads)
    try:
        states, geo, style = _states(a.frames, a.panel_h)
        ref = [render_frame(st, geo, style) for st in states[:2]]                      # warm fonts / lockup caches
        runs = []
        for _ in range(max(a.repeat, 1)):
            t0 = time.perf_counter()
            for st in states:
                render_frame(st, geo, style)
            runs.append((time.perf_counter() - t0) / len(states))
        timer = _Timer()
        with _wrapped(timer):
            t0 = time.perf_counter()
            got = [render_frame(st, geo, style) for st in states]
            total = (time.perf_counter() - t0) / len(states)
        assert all(np.array_equal(r, g) for r, g in zip(ref, got)), "wrapped render differs from the unwrapped one"
        ms = statistics.median(runs) * 1000
        print(f"CPU: {_cpu_model()}   OpenCV threads: {cv2.getNumThreads()}   OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
        print(f"Python {platform.python_version()}  Pillow {PIL.__version__}  FreeType {features.version('freetype2')}  "
              f"raqm {bool(features.check('raqm'))}  OpenCV {cv2.__version__}  numpy {np.__version__}")
        print(f"render_frame {frame_desc(got[0], a)}: {ms:.1f} ms/frame (median of {len(runs)} x {len(states)} frames)")
        per = {k: timer.t[k] / len(states) * 1000 for k in SECTIONS if k != "rest"}
        total_ms = total * 1000
        per["rest"] = total_ms - sum(per.values())
        print(f"{'section':<16}{'ms/frame':>10}{'%':>8}   (wrapped pass: {total_ms:.1f} ms/frame)")
        for k in SECTIONS:
            print(f"{k:<16}{per[k]:>10.2f}{per[k] / total_ms * 100:>8.1f}")
        print(f"{'total':<16}{total_ms:>10.2f}{100.0:>8.1f}")
        calls = timer.n["np.full calls"] // len(states)
        print(f"np.full calls per frame: {calls}")
    finally:
        cv2.setNumThreads(cv_threads)
        if torch:
            torch.set_num_threads(torch_threads)


def frame_desc(frame, a):
    return f"{frame.shape[1]}x{frame.shape[0]} (panel_h={a.panel_h})"


if __name__ == "__main__":
    main()
