"""`dashed_polyline` draws all dashes in one `cv2.polylines` call and matches the per-point reference byte for byte.

`_reference` is the implementation before #138 (one `searchsorted` per sample, one `polylines` per dash). The
golden frames never reach `alpha < 1` (both callers pass 1.0), so the alpha cases are pinned here.
"""
import cv2
import numpy as np
import pytest

from badas3.overlay import draw


def _reference(img, pts_px, color, thickness, alpha, dash=9.0, gap=7.0):
    pts = np.asarray(pts_px, float)
    if len(pts) < 2:
        return
    seg = np.diff(pts, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    total = float(seg_len.sum())
    if total <= 0:
        return
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])

    def at(s):
        i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1))
        f = 0.0 if seg_len[i] == 0 else (s - cum[i]) / seg_len[i]
        return pts[i] + f * seg[i]

    overlay = img.copy() if alpha < 1.0 else img
    s = 0.0
    while s < total:
        e = min(s + dash, total)
        n = max(2, int((e - s) / 4) + 2)
        piece = np.array([at(v) for v in np.linspace(s, e, n)])
        cv2.polylines(overlay, [np.round(piece).astype(int).reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)
        s = e + gap
    if alpha < 1.0:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _cases():
    rng = np.random.default_rng(138)
    cases = []
    for k in range(40):
        n = int(rng.integers(2, 30))
        pts = np.cumsum(rng.normal(0, 25, (n, 2)), axis=0) + 150
        if k % 4 == 1:  # zero-length segments in the middle
            pts[n // 2:] = pts[n // 2]
            pts[-1] += 40
        if k % 4 == 2:  # collapsed tail
            pts = np.vstack([pts, np.repeat(pts[-1:], 3, axis=0)])
        if k % 4 == 3:  # repeated points
            pts = np.repeat(pts, 2, axis=0)
        cases.append(pts)
    cases.append(np.array([[10.0, 10.0], [14.0, 12.0]]))  # shorter than one dash
    cases.append(np.array([[10.0, 10.0], [290.0, 190.0]]))  # single segment
    return cases


@pytest.mark.parametrize("alpha", [1.0, 0.5, 0.25])
@pytest.mark.parametrize("dash,gap", [(9.0, 7.0), (20.0, 16.0), (3.3, 0.5)])
def test_dashed_polyline_matches_reference(alpha, dash, gap):
    for pts in _cases():
        want = np.full((300, 300, 3), 40, np.uint8)
        got = want.copy()
        _reference(want, pts, (200, 120, 60), 3, alpha, dash, gap)
        draw.dashed_polyline(got, pts, (200, 120, 60), 3, alpha, dash, gap)
        assert want.any() and np.array_equal(want, got)


@pytest.mark.parametrize("pts", [np.zeros((0, 2)), np.array([[5.0, 5.0]]), np.array([[5.0, 5.0]] * 4)])
def test_dashed_polyline_early_returns_leave_image(pts):
    img = np.full((50, 50, 3), 7, np.uint8)
    draw.dashed_polyline(img, pts, (1, 2, 3), 2, 1.0)
    assert (img == 7).all()


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_dashed_polyline_one_polylines_call(monkeypatch, alpha):
    calls = []
    real = cv2.polylines
    monkeypatch.setattr(draw.cv2, "polylines", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    pts = np.array([[10.0, 10.0], [290.0, 20.0], [290.0, 280.0]])
    draw.dashed_polyline(np.zeros((300, 300, 3), np.uint8), pts, (255, 255, 255), 2, alpha)
    assert len(calls) == 1


def test_dashed_polyline_no_runtime_warning_on_zero_length_segment():
    pts = np.array([[10.0, 10.0], [10.0, 10.0], [100.0, 60.0], [100.0, 60.0]])
    with np.errstate(all="raise"):
        draw.dashed_polyline(np.zeros((100, 120, 3), np.uint8), pts, (255, 255, 255), 2, 1.0)


@pytest.mark.parametrize("pts", [
    [[0.0, 0.0], [np.nan, 5.0], [20.0, 20.0]],
    [[np.nan, np.nan], [10.0, 10.0]],
    [[5.0, 5.0]],
    [[5.0, 5.0]] * 3,
    np.zeros((0, 2)),
])
@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_dashed_polyline_degenerate_input_matches_reference(pts, alpha):
    want = np.full((50, 50, 3), 7, np.uint8)
    got = want.copy()
    _reference(want, np.asarray(pts, float), (1, 2, 3), 2, alpha)
    draw.dashed_polyline(got, np.asarray(pts, float), (1, 2, 3), 2, alpha)
    assert np.array_equal(want, got)


def test_dashed_polyline_inf_point_draws_nothing_and_returns():
    # The reference raises cv2.error here; the vectorised form must not loop forever on an infinite length.
    img = np.full((50, 50, 3), 7, np.uint8)
    draw.dashed_polyline(img, np.array([[0.0, 0.0], [np.inf, 5.0], [20.0, 20.0]]), (1, 2, 3), 2, 1.0)
    assert (img == 7).all()
