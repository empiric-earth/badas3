"""Text drawing (#136): measure each glyph once, draw into the string's own box, reuse boxes that repeat.

`_reference_commit` is the full-frame `Text.commit` of 3.14.1 (the PIL round trip over the whole image). The
equivalence test holds the per-box commit to it pixel for pixel, whatever Pillow resolves here.
"""
import dataclasses
import unicodedata

import numpy as np
import PIL.Image
import PIL.ImageFont
import pytest
from PIL import Image, ImageDraw

from badas3.overlay import OverlayStyle, render_frame
from badas3.overlay import draw
from test_overlay_golden import _states

FACES = ["sans", "sans-medium", "mono", "mono-medium", "measure", "stix", "stix-italic"]
SIZES = [9, 10, 11, 12, 13, 16, 20, 64, 72]
TRACKINGS = [0.0, 0.035, 0.05, 0.1, 0.2, 0.3]
ANCHORS = ["ls", "rs", "ms", "la", "ra", "md"]
STRINGS = ["Collision risk", "p = 0.60", "17 km/h", "t = 104.0 s", "ƒ·%=", "0123456789", "WAVE Ty", " ", ""]
# decomposed (NFD) labels: the combining marks are drawn as lone glyphs and reach outside the string's own box
NFD_STRINGS = [unicodedata.normalize("NFD", "Café São Paulo - Ação"), "x\u0303\u0301"]
H, W = 300, 400


@pytest.fixture(autouse=True)
def _cold_caches():
    """Each test starts cold: another test's frames must not answer for this one."""
    for name in ("_advance", "_text_extent", "_text_sprite"):
        fn = getattr(draw, name, None)  # absent on the base commit: the tests then fail by assertion, not in setup
        if fn is not None:
            fn.cache_clear()


def _reference_commit(img, ops):
    """Verbatim `Text.commit` of 3.14.1 (draw.py:131-152), with `Text.width` as the reference measure."""
    f_len = lambda f, s: f.getlength(s)
    pil = Image.fromarray(img[..., ::-1])
    d = ImageDraw.Draw(pil)
    for s, x, y, face, size, color, tracking, anchor in ops:
        f = draw._font(face, size)
        rgb = (color[2], color[1], color[0])
        if not tracking:
            d.text((x, y), s, font=f, fill=rgb, anchor=anchor)
            continue
        total = sum(f_len(f, ch) for ch in s) + tracking * size * max(len(s) - 1, 0)
        if anchor[0] == "m":
            x -= total / 2
        elif anchor[0] == "r":
            x -= total
        for ch in s:
            d.text((x, y), ch, font=f, fill=rgb, anchor="l" + anchor[1])
            x += f_len(f, ch) + tracking * size
    img[:] = np.asarray(pil)[..., ::-1]


def _ground(kind, seed=0):
    if kind == "flat":
        return np.full((H, W, 3), (40, 30, 20), np.uint8)
    return np.random.default_rng(seed).integers(0, 256, (H, W, 3), dtype=np.uint8)


def _both(ops, kind):
    ref = _ground(kind)
    got = ref.copy()
    _reference_commit(ref, ops)
    t = draw.Text(got)
    for op in ops:
        t._ops.append(op)
    t.commit()
    return ref, got


def _op(s, x, y, face="sans", size=16, color=(233, 165, 58), tracking=0.0, anchor="ls"):
    return (s, float(x), float(y), face, size, color, float(tracking), anchor)


def _grid():
    """Every face, size, tracking and anchor at least once, strings and positions rotating through the grid."""
    pos = [(150.3, 120.7), (0.0, 20.0), (2.4, 150.5), (W - 3.2, 100.6), (200.5, 8.0), (199.9, H - 2.5),
           (-6.5, 60.2), (120.2, -3.5), (W + 4.0, 50.0), (60.0, H + 6.0), (W / 2, H / 2)]
    i = 0
    for face in FACES:
        for size in SIZES:
            for tracking in TRACKINGS:
                for anchor in ANCHORS:
                    i += 1
                    x, y = pos[i % len(pos)]
                    yield _op(STRINGS[i % len(STRINGS)], x, y, face, size, tracking=tracking, anchor=anchor)


def test_text_width_measures_each_glyph_once(monkeypatch):
    calls = []
    real = PIL.ImageFont.FreeTypeFont.getlength
    monkeypatch.setattr(PIL.ImageFont.FreeTypeFont, "getlength", lambda self, *a, **k: calls.append(a) or real(self, *a, **k))
    first = draw.Text.width("COLLISION RISK", "mono", 10, 0.3)
    n = len(calls)
    assert n > 0
    assert draw.Text.width("COLLISION RISK", "mono", 10, 0.3) == first
    assert len(calls) == n, "the second measure of the same string must come from the cache"


def test_text_commit_never_converts_the_whole_frame(monkeypatch):
    name, (style, _, st, geo) = next(iter(_states().items()))
    shapes = []
    real = PIL.Image.fromarray
    monkeypatch.setattr(PIL.Image, "fromarray", lambda a, *x, **k: shapes.append(a.shape[:2]) or real(a, *x, **k))
    out = render_frame(st, geo, OverlayStyle(**style))
    assert out.shape[:2] == (1080, 1920)
    assert shapes, "text was drawn"
    assert (1080, 1920) not in shapes


@pytest.mark.parametrize("kind", ["noise", "flat"])
def test_text_commit_matches_the_full_frame_reference(kind):
    # twice: the second pass answers from the sprite cache and must still match
    for _ in range(2):
        for i, op in enumerate(_grid()):
            ref, got = _both([op], kind)
            assert np.array_equal(ref, got), f"op {i}: {op}"


@pytest.mark.parametrize("kind", ["noise", "flat"])
def test_text_commit_combining_marks_match_the_reference(kind):
    for s in NFD_STRINGS:
        for face in ("sans", "stix-italic", "mono"):
            for size in (12, 20, 72):
                for anchor in ("ls", "ms", "rs", "la", "md"):
                    op = _op(s, 150.3, 120.7, face, size, tracking=0.05, anchor=anchor)
                    ref, got = _both([op], kind)
                    assert np.array_equal(ref, got), f"{op}"


def test_label_nfd_frame_matches_the_reference_at_2160(monkeypatch):
    """The user label is drawn tracked: a whole frame with a decomposed label equals the full-frame reference."""
    style, _, st, geo = next(v for k, v in _states().items() if k == "all_low")
    st = dataclasses.replace(st, label=NFD_STRINGS[0])
    style = OverlayStyle(**{**style, "panel_h": 2160})
    got = render_frame(st, geo, style)

    def reference(self):
        _reference_commit(self._img, self._ops)
        self._ops.clear()

    monkeypatch.setattr(draw.Text, "commit", reference)
    assert np.array_equal(got, render_frame(st, geo, style))


def test_text_commit_overlapping_ops_keep_draw_order():
    ops = [_op("OVERLAP", 100.5, 100.2, "stix-italic", 64, (10, 200, 30)),
           _op("lap", 110.0, 105.0, "sans", 40, (255, 255, 255), 0.1),
           _op("OVER", 105.5, 95.5, "mono", 72, (0, 0, 255), 0.05, "ms")]
    for kind in ("noise", "flat"):
        ref, got = _both(ops, kind)
        assert np.array_equal(ref, got)


def test_static_strings_reuse_their_sprite():
    states = list(_states().values())
    draw._text_sprite.cache_clear()
    render_frame(states[1][2], states[1][3], OverlayStyle(**states[1][0]))
    before = draw._text_sprite.cache_info().hits
    render_frame(states[2][2], states[2][3], OverlayStyle(**states[2][0]))
    assert draw._text_sprite.cache_info().hits - before >= 10


def test_sprite_follows_the_ground():
    op = _op("COLLISION RISK", 50.5, 60.0, "mono", 10, (233, 165, 58), 0.3)
    a, b = _ground("noise", 1), _ground("noise", 2)
    draw._text_sprite.cache_clear()

    def run(ground):
        ref = ground.copy()
        _reference_commit(ref, [op])
        got = ground.copy()
        t = draw.Text(got)
        t._ops.append(op)
        t.commit()
        assert np.array_equal(ref, got)
        return got

    first = run(a)
    second = run(b)
    assert not np.array_equal(first, second)
    hits = draw._text_sprite.cache_info().hits
    assert np.array_equal(run(a), first)
    assert draw._text_sprite.cache_info().hits > hits
    box = np.zeros((4, 4, 3), np.uint8)
    assert not draw._text_sprite("x", "sans", 10, (1, 2, 3), 0.0, "ls", 1.0, 8.0, 4, 4, box.tobytes()).flags.writeable


def test_negative_x_callout_keeps_the_sprite_box_on_the_label(monkeypatch):
    """render_bev's forecast callout sits at x < 0 on this state at 2160. Only the left edge is pinned to 0 there: the
    box must not grow up to row 0, and the picture must still equal the full-frame reference."""
    style, _, st, geo = next(v for k, v in _states().items() if k == "all_stopped")
    style = OverlayStyle(**{**style, "panel_h": 2160})
    negative, boxes = [], []
    real_put, real_sprite = draw.Text.put, draw._text_sprite

    def put(self, s, x, y, *a, **k):
        if x < 0:
            negative.append(s)
        return real_put(self, s, x, y, *a, **k)

    def sprite(s, *args):
        boxes.append((s, args[-3], args[-2]))  # the string, the box height, the box width
        return real_sprite(s, *args)

    monkeypatch.setattr(draw.Text, "put", put)
    monkeypatch.setattr(draw, "_text_sprite", sprite)
    got = draw.render_bev(st, geo, style)
    assert negative, "the state must put a label at x < 0"
    assert max(h for s, h, w in boxes if s in negative) <= 4 * 20  # a label's own box, not a column down from row 0
    monkeypatch.undo()

    def reference(self):
        _reference_commit(self._img, self._ops)
        self._ops.clear()

    monkeypatch.setattr(draw.Text, "commit", reference)
    assert np.array_equal(got, draw.render_bev(st, geo, style))


@pytest.mark.parametrize("kind", ["noise", "flat"])
def test_tracked_label_above_the_top_edge_matches_the_reference(kind):
    """y < 0 with x >= 0: the box's left edge stays at 0 here too, as in 3.14.1. Starting the pen at the box's own
    left edge instead moves the tracked glyph advances' rounding (133 px on this label)."""
    op = _op("MM", 128.0, -1.0, "sans", 16, tracking=0.0307617, anchor="la")
    ref, got = _both([op], kind)
    assert np.array_equal(ref, got)
    assert not np.array_equal(got, _ground(kind)), "the label was drawn"


def test_label_above_the_top_edge_keeps_its_pen_at_the_frame_x(monkeypatch):
    """The 133 px difference reported against 3.14.1 does not reproduce with Pillow here, so pin the cause: with
    y < 0 the sprite is drawn at the label's own x (box left edge 0), as the old `x < 0 or y < 0` condition did."""
    pens = []
    real = draw._text_sprite

    def sprite(s, face, size, color, tracking, anchor, x, y, *rest):
        pens.append(x)
        return real(s, face, size, color, tracking, anchor, x, y, *rest)

    monkeypatch.setattr(draw, "_text_sprite", sprite)
    t = draw.Text(_ground("flat"))
    t._ops.append(_op("MM", 128.0, -1.0, "sans", 16, tracking=0.0307617, anchor="la"))
    t.commit()
    assert pens == [128.0]


@pytest.mark.parametrize("kind", ["noise", "flat"])
@pytest.mark.parametrize("op", [
    _op("line one\nline two", 40.5, 60.2),
    _op("line one\nline two", 200.0, 120.0, "mono", 20, anchor="ms"),
    _op("i" * 24, 150.3, 120.7, "sans", 16, tracking=-0.5),
    _op("i" * 24, 300.0, 100.0, "mono", 12, tracking=-0.5, anchor="rs"),
    _op("COLLISION RISK", 120.0, 80.0, "mono", 10, tracking=-0.1, anchor="ms"),
])
def test_multiline_and_negative_tracking_match_the_reference(kind, op):
    """The per-label box measures one line and a pen that moves right. A string with a line break, or a label with
    negative tracking, keeps the full-frame result of 3.14.1, byte for byte."""
    ref, got = _both([op], kind)
    assert np.array_equal(ref, got), op
    assert not np.array_equal(got, _ground(kind)), "the label was drawn"


def test_multiline_among_boxed_ops_keeps_draw_order():
    ops = [_op("below", 100.0, 100.0, "sans", 40, (10, 200, 30)),
           _op("line one\nline two", 105.0, 95.0, "sans", 40, (255, 255, 255)),
           _op("above", 110.0, 110.0, "mono", 20, (0, 0, 255), 0.05)]
    for kind in ("noise", "flat"):
        ref, got = _both(ops, kind)
        assert np.array_equal(ref, got)
