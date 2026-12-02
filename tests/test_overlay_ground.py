"""The frame's ground (#137): one fresh image of the style's background, filled by row broadcast, not np.full."""
import numpy as np

from badas3.overlay import OverlayStyle, render_frame
from badas3.overlay import draw
from test_overlay_golden import _states


def test_render_frame_fills_no_ground_per_frame(monkeypatch):
    _, _, st, geo = _states()["all_low"]
    calls = []
    real = np.full
    monkeypatch.setattr(np, "full", lambda *a, **k: calls.append(a) or real(*a, **k))
    render_frame(st, geo, OverlayStyle())
    assert calls == []


def test_ground_is_fresh_and_filled():
    bg = OverlayStyle().bg
    a = draw._ground(1080, 1920, bg)
    b = draw._ground(1080, 1920, bg)
    assert np.array_equal(a, np.full((1080, 1920, 3), bg, np.uint8))
    for g in (a, b):
        assert g.dtype == np.uint8 and g.flags.writeable and g.flags.c_contiguous
    assert not np.shares_memory(a, b)
    _, _, st, geo = _states()["all_high_provisional"]
    f1, f2 = render_frame(st, geo, OverlayStyle()), render_frame(st, geo, OverlayStyle())
    for f in (f1, f2):
        assert f.flags.writeable and f.flags.c_contiguous
    assert not np.shares_memory(f1, f2)


def test_ground_follows_the_style_colour():
    _, _, st, geo = _states()["all_low"]
    for bg in (OverlayStyle().bg, (0, 0, 255)):
        style = OverlayStyle(bg=bg)
        frame = render_frame(st, geo, style)
        assert tuple(frame[0, 0]) == bg
        bev = draw.render_bev(st, geo, style)
        assert tuple(bev[0, 0]) == bg
    assert tuple(bev[geo.map_y0, 0]) == bg
    assert tuple(bev[geo.map_h - 1, 0]) == bg


def test_ground_wraps_out_of_range_colours_like_np_full():
    for bg in ((300, -1, 5), (1.5, 2.7, 255)):
        assert np.array_equal(draw._ground(4, 5, bg), np.full((4, 5, 3), bg, np.uint8))
