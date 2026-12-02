"""Drawing: the composed overlay frame, in the Empiric Earth design language.

The frame is a piece of the site's model section: the same dark ground, the same evidence cards
(square corners, a hairline border, a grey uppercase tab hanging above the corner, an italic equation
in the corner), the same record-style callouts (a square marker, a hairline leader, a bordered mono
label) and the same hung statistics (STIX italic in Atmospheric Blue over a mono caption).

    +------------------------------------------------------------------------------+
    | lockup                                                          [ BADAS 3.0 ] |
    | CAMERA · FORWARD                                                              |
    | +---------------------------------------------+   [ EGO-POSE · FUTURES ]     |
    | | the picture, rule on top past caution       |        · · · · · ·           |
    | |                                             |      FORECAST ┐   ·          |
    | |                                             |     ·   · · ·  ╲ ·           |
    | |                                             |   · · EGO · NOW ■ · ·        |
    | |                                  t = 104.0 s|       · ·  │  · ·            |
    | +---------------------------------------------+     MEASURED ┘   10 m        |
    | COLLISION RISK      SPEED               TIMELINE                              |
    | +-------------+   +-------------+   +------------------------------------+   |
    | | 60%  ■ Elev.|   | 17 km/h     |   | ====|==========================    |   |
    | |   p = 0.60  |   |  v = 17 km/h|   |                                    |   |
    | +-------------+   +-------------+   +------------------------------------+   |
    +------------------------------------------------------------------------------+

Rules followed (the house design system): the ten palette colours and the two
data colours and nothing else; Fired Earth as a sliver (the chosen future, the alert rule, the risk
datum) and never a field; Geist for language, Geist Mono for bracketed eyebrows and micro-labels,
Source Serif 4 for measured values inside motion and video; the drawn lockup and never the name as
text; the grammar of change: the measured trail is solid, the assumed futures are dashed, the
segment that moves carries the accent. Instrument chrome is real (the clock is clip time) and quiet.

Handedness: the model frame is forward / LEFT. `world_to_px` handles that directly: a left
turn draws to the left of the ego marker. Do not negate y here.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .state import OverlayState

BGR = Tuple[int, int, int]

# ============================================================================ brand
# brand/palette/tokens.json, as BGR for OpenCV. These are the only colours the overlay uses.
OBSIDIAN: BGR = (17, 20, 21)            # #151411 primary dark ground
BASALT: BGR = (46, 49, 52)              # #34312E panels, hairlines on dark
QUARTZ: BGR = (242, 243, 241)           # #F1F3F2 light ink on dark
LIMESTONE: BGR = (214, 219, 225)        # #E1DBD6
WEATHERED_SLATE: BGR = (105, 110, 116)  # #746E69 muted labels, eyebrows, readouts
SEDIMENT: BGR = (168, 175, 185)         # #B9AFA8 body text on dark
ATMOSPHERIC_BLUE: BGR = (163, 145, 120) # #7891A3 depth and signal
FIRED_EARTH: BGR = (61, 111, 216)       # #D86F3D the accent: a sliver, never a field
WARM_SANDSTONE: BGR = (94, 143, 197)    # #C58F5E
SUNLIT_GOLD: BGR = (58, 165, 233)       # #E9A53A
GREEN: BGR = (49, 146, 18)              # #129231 data and status only
DEEP_BLUE: BGR = (121, 65, 19)          # #134179 data and status only

_BRAND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brand")
_FACES = {
    "sans": "Geist-Regular.ttf",              # language
    "sans-medium": "Geist-Medium.ttf",        # language, emphasis
    "mono": "GeistMono-Regular.ttf",          # eyebrows, micro-labels
    "mono-medium": "GeistMono-Medium.ttf",
    "measure": "SourceSerif4Variable-Roman.ttf",  # measured values in motion and video
    "stix": "STIXTwoText-Roman.ttf",              # statistics, numbered sequences
    "stix-italic": "STIXTwoText-Italic.ttf",      # the Signal stat, equations, the italic phrase
}
_LOCKUP_WHITE = "EE_FULL_LENGTH_LOGO_white.png"     # exported from the SVG master; white on dark grounds


@lru_cache(maxsize=None)
def _font(face: str, size: int):
    """The brand face at `size` px (Pillow). The files ship with the package under their OFL licences."""
    from PIL import ImageFont
    return ImageFont.truetype(os.path.join(_BRAND_DIR, _FACES[face]), int(size))


@lru_cache(maxsize=None)
def _lockup(width: int) -> Tuple[np.ndarray, np.ndarray]:
    """(BGR, alpha) of the white full-length lockup at `width` px. Scaled proportionally, nothing else."""
    from PIL import Image
    path = os.path.join(_BRAND_DIR, _LOCKUP_WHITE)
    if os.path.isfile(path):
        im = Image.open(path).convert("RGBA")
        h = max(1, int(round(im.height * width / im.width)))
        im = im.resize((int(width), h), Image.LANCZOS)
    else:
        # The logo is a brand asset and is not part of every distribution (the public repo leaves it out): a plain
        # white wordmark in the brand face, fitted to the same width.
        from PIL import ImageDraw, ImageFont
        size = 64
        f = ImageFont.truetype(os.path.join(_BRAND_DIR, _FACES["sans-medium"]), size)
        text = "BADAS-3.0"
        box = f.getbbox(text)
        canvas = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), (255, 255, 255, 0))
        ImageDraw.Draw(canvas).text((-box[0], -box[1]), text, font=f, fill=(255, 255, 255, 255))
        h = max(1, int(round(canvas.height * width / canvas.width)))
        im = canvas.resize((int(width), h), Image.LANCZOS)
    a = np.asarray(im)
    return np.ascontiguousarray(a[..., :3][..., ::-1]), a[..., 3].copy()


@lru_cache(maxsize=4096)
def _advance(face: str, size: int, s: str) -> float:
    """Advance of `s` in the brand face. The RAQM layout is the slow part of text, and the same few strings repeat."""
    return _font(face, size).getlength(s)


@lru_cache(maxsize=4096)
def _text_extent(s: str, face: str, size: int, tracking: float, anchor: str) -> Tuple[float, float, float, float]:
    """(left, top, right, bottom) of `s` relative to its anchor point. Tracked strings are bounded by their advance plus
    one em each side (the italic overhang), which is more than any glyph ink."""
    f = _font(face, size)
    if not tracking:
        return f.getbbox(s, anchor=anchor)
    total = Text.width(s, face, size, tracking)
    dx = -total / 2 if anchor[0] == "m" else (-total if anchor[0] == "r" else 0.0)
    v = "l" + anchor[1]
    # Each code point is drawn alone, so a lone combining mark sits where the whole string's box does not reach.
    boxes = [f.getbbox(s, anchor=v)] + [f.getbbox(ch, anchor=v) for ch in set(s)]
    top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
    return dx - size, top, dx + total + size, bottom


def _ground(h: int, w: int, color: BGR) -> np.ndarray:
    """A fresh h x w BGR image of `color`. np.full writes the colour pixel by pixel (about 6 ms at 1080p);
    filling one row and broadcasting it down the image is a row copy per line (under 0.1 ms)."""
    row = np.empty((w, 3), np.uint8)
    np.copyto(row, color, casting="unsafe")  # unsafe: wraps out-of-range values exactly like np.full
    img = np.empty((h, w, 3), np.uint8)
    img[:] = row
    return img


@lru_cache(maxsize=256)
def _text_sprite(s: str, face: str, size: int, color: BGR, tracking: float, anchor: str, x: float, y: float,
                 h: int, w: int, ground: bytes) -> np.ndarray:
    """The BGR box `h` x `w` that results from drawing `s` at (x, y) over the box `ground`. Pillow blends the glyph
    with the pixels under it, so the ground is part of the key: the same label over another picture is another sprite.
    The result is read-only."""
    from PIL import Image, ImageDraw
    pil = Image.fromarray(np.frombuffer(ground, np.uint8).reshape(h, w, 3)[..., ::-1])
    d = ImageDraw.Draw(pil)
    f = _font(face, size)
    rgb = (color[2], color[1], color[0])
    if not tracking:
        d.text((x, y), s, font=f, fill=rgb, anchor=anchor)
    else:
        x -= Text.width(s, face, size, tracking) * {"l": 0.0, "m": 0.5, "r": 1.0}[anchor[0]]
        for ch in s:
            d.text((x, y), ch, font=f, fill=rgb, anchor="l" + anchor[1])
            x += _advance(face, size, ch) + tracking * size
    out = np.ascontiguousarray(np.asarray(pil)[..., ::-1])
    out.setflags(write=False)
    return out


class Text:
    """Batched text on one BGR image. Labels are recorded as they are placed and drawn at `commit`,
    after every OpenCV primitive, so lines and fills drawn in between are never painted over."""

    def __init__(self, img: np.ndarray):
        self._img = img
        self._ops: list = []

    @staticmethod
    def width(s: str, face: str, size: int, tracking: float = 0.0) -> float:
        if not tracking:
            return _advance(face, size, s)
        return sum(_advance(face, size, ch) for ch in s) + tracking * size * max(len(s) - 1, 0)

    def put(self, s: str, x: float, y: float, face: str, size: int, color: BGR, tracking: float = 0.0,
            anchor: str = "ls") -> float:
        """Place `s` with its `anchor` (Pillow anchors: l/m/r + a/s/d) at (x, y); returns the advance.
        `tracking` is letter spacing in em, the way the eyebrows are set."""
        self._ops.append((s, float(x), float(y), face, int(size), color, float(tracking), anchor))
        return self.width(s, face, size, tracking)

    def commit(self) -> None:
        """Draw the labels in order, each into the box of the frame it covers (not a copy of the whole frame), so a
        label placed later blends with what an earlier one drew. A box that repeats over the same picture is reused."""
        img = self._img
        fh, fw = img.shape[:2]
        for op in self._ops:
            s, x, y, face, size, color, tracking, anchor = op
            if tracking < 0 or (not tracking and "\n" in s):
                # A box is measured for one line and a pen that moves right: these draw outside it. The whole frame is
                # what the box path stands in for, so use it.
                self._commit_full_frame(op)
                continue
            left, top, right, bottom = _text_extent(s, face, size, tracking, anchor)
            x0 = max(0, min(int(x), math.floor(x + left) - 2))
            y0 = max(0, min(int(y), math.floor(y + top) - 2))
            x1 = min(fw, math.ceil(x + right) + 2)
            y1 = min(fh, math.ceil(y + bottom) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            if x < 0 or y < 0:
                x0 = 0  # Pillow truncates the position toward zero: never shift a label across that
            box = img[y0:y1, x0:x1]
            box[:] = _text_sprite(s, face, size, tuple(color), tracking, anchor, x - x0, y - y0,
                                  y1 - y0, x1 - x0, box.tobytes())
        self._ops.clear()

    def _commit_full_frame(self, op) -> None:
        """One label drawn over the whole frame (the round trip `commit` avoids), for what a box cannot hold."""
        from PIL import Image, ImageDraw
        s, x, y, face, size, color, tracking, anchor = op
        pil = Image.fromarray(self._img[..., ::-1])
        d = ImageDraw.Draw(pil)
        f = _font(face, size)
        rgb = (color[2], color[1], color[0])
        if not tracking:
            d.text((x, y), s, font=f, fill=rgb, anchor=anchor)
        else:
            x -= self.width(s, face, size, tracking) * {"l": 0.0, "m": 0.5, "r": 1.0}[anchor[0]]
            for ch in s:
                d.text((x, y), ch, font=f, fill=rgb, anchor="l" + anchor[1])
                x += _advance(face, size, ch) + tracking * size
        self._img[:] = np.asarray(pil)[..., ::-1]


def mix(color: BGR, ground: BGR, alpha: float) -> BGR:
    """`color` at `alpha` over a flat `ground`: what an alpha-blended line would look like there, without
    copying the canvas to blend it."""
    a = float(np.clip(alpha, 0.0, 1.0))
    return tuple(int(round(g + (c - g) * a)) for c, g in zip(color, ground))


# ============================================================================ style
# One output per frame. "all" is the combined overlay; each other value draws the picture beside that
# output alone, with its own readouts, so a gallery can show what each head returns.
FOCUS_MODES = ("all", "risk", "trajectory", "ego_pose", "speed")
FOCUS_CAPTIONS = {"all": "[ BADAS 3.0 ]", "risk": "[ BADAS 3.0 · COLLISION RISK ]",
                  "trajectory": "[ BADAS 3.0 · FUTURE TRAJECTORY ]", "ego_pose": "[ BADAS 3.0 · EGO POSE ]",
                  "speed": "[ BADAS 3.0 · SPEED ]"}


@dataclass
class OverlayStyle:
    """Sizes, thresholds and the brand palette in its roles. BGR tuples (OpenCV). Style is code, so
    every overlay made with this package looks the same; the knobs meant to vary per clip are the
    parameters of `render_video`. Layout and type were drawn for a 1080 px frame and scale with it."""
    panel_h: int = 1080                      # height of the composed frame; the width follows 16:9
    frame_aspect: float = 16 / 9
    margin: int = 72                         # page margin, at 1080
    top_h: int = 68                          # the lockup row
    tab_h: int = 26                          # the grey tab above an evidence card
    row_h: int = 176                         # the bottom row of stat cards, tabs included
    gutter: int = 56                         # between the picture and the trace
    camera_w: int = 1104                     # the picture's evidence card, at 1080
    trace_header_h: int = 40
    trace_footer_h: int = 36
    camera_tab: str = "CAMERA · FORWARD"
    supersample: int = 2                     # the trace is drawn at this scale and averaged down
    ego_y_frac: float = 0.66                 # ego marker sits this far down the card's map area
    grid_m: float = 10.0                     # world grid spacing
    min_reach_m: float = 20.0                # the map never zooms in past this forward reach
    max_width_m: float = 60.0                # nor out past this visible width
    alt_prob_floor: float = 0.02             # alternates below this probability are not drawn
    caution: float = 0.5                     # risk bands (production thresholds)
    danger: float = 0.8
    timeline_h: int = 6
    caption: str = "[ BADAS 3.0 ]"
    focus: str = "all"                       # one of FOCUS_MODES; the caption follows unless set explicitly
    horizon_s: float = 6.4                   # the trajectory head's horizon, named on the trajectory card
    lockup_w: int = 232                      # the full-length lockup at 1080; never under 120 px
    # palette roles
    bg: BGR = OBSIDIAN                       # page ground
    card: BGR = BASALT                       # panels and dark cards
    grid: BGR = BASALT                       # hairlines on the page
    dots: BGR = SEDIMENT                     # the dot field inside the card (drawn at low alpha)
    text: BGR = QUARTZ                       # primary ink on dark
    text_dim: BGR = SEDIMENT                 # secondary
    label: BGR = WEATHERED_SLATE             # micro-labels, captions, readouts
    heading: BGR = FIRED_EARTH               # the section eyebrows
    stat: BGR = FIRED_EARTH                  # the hung statistics
    dim: BGR = BASALT
    trail: BGR = ATMOSPHERIC_BLUE            # the measured past: solid
    forecast: BGR = FIRED_EARTH              # the chosen future: the segment that moves, a sliver
    alternate: BGR = WEATHERED_SLATE         # other futures: assumed, dashed
    car_light: BGR = QUARTZ
    car_dark: BGR = SEDIMENT
    car_edge: BGR = BASALT
    glass: BGR = ATMOSPHERIC_BLUE
    risk_low: BGR = GREEN                    # data and status colours
    risk_mid: BGR = SUNLIT_GOLD
    risk_high: BGR = FIRED_EARTH
    timeline_low: BGR = GREEN
    timeline_mid: BGR = SUNLIT_GOLD
    timeline_high: BGR = FIRED_EARTH
    timeline_unknown: BGR = BASALT
    dial_steps: Sequence[Tuple[int, int]] = field(default_factory=lambda: ((10, 2), (20, 5), (30, 5), (60, 10), (90, 15), (120, 20), (160, 20)))

    def __post_init__(self) -> None:
        if self.focus not in FOCUS_MODES:
            raise ValueError(f"focus must be one of {FOCUS_MODES}, got {self.focus!r}")
        if self.caption == FOCUS_CAPTIONS["all"]:
            self.caption = FOCUS_CAPTIONS[self.focus]

    @property
    def shows_trail(self) -> bool:
        return self.focus in ("all", "ego_pose")

    @property
    def shows_futures(self) -> bool:
        return self.focus in ("all", "trajectory")

    @property
    def shows_trace(self) -> bool:
        return self.focus in ("all", "ego_pose", "trajectory")

    @property
    def scale(self) -> float:
        return self.panel_h / 1080.0

    def px(self, v: float) -> int:
        """A 1080-frame measurement scaled to this frame, in whole pixels."""
        return int(round(v * self.scale))

    def pt(self, v: float) -> int:
        """A line width: scaled like px, never under one pixel."""
        return max(1, self.px(v))

    def risk_color(self, r: float) -> BGR:
        if r < self.caution:
            return self.risk_low
        return self.risk_mid if r < self.danger else self.risk_high

    def risk_band(self, r: float) -> str:
        return "Low" if r < self.caution else ("Elevated" if r < self.danger else "High")

    def dial(self, v_peak_kmh: float) -> Tuple[int, int]:
        """(rail max, tick step) in km/h for a clip whose peak speed is v_peak_kmh."""
        for m, st in self.dial_steps:
            if m >= v_peak_kmh * 1.15:
                return m, st
        return self.dial_steps[-1]


# ============================================================================ geometry
@dataclass
class BevGeometry:
    """Pixel geometry of the bird's-eye card, fitted once per clip so every frame shares one scale."""
    bev_w: int                                # card width
    bev_h: int                                # card height
    map_h: int                                # bottom of the map area inside the card
    map_y0: int                               # top of the map area (under the card header)
    ego_y: int
    ppm: float                                # pixels per metre
    v_max_kmh: int
    tick_kmh: int
    sprite: np.ndarray
    sprite_alpha: np.ndarray

    cam_aspect: float = 16 / 9

    @classmethod
    def fit(cls, style: OverlayStyle, forward_reach_m: float, v_peak_mps: float, cam_aspect: float = 16 / 9) -> "BevGeometry":
        """forward_reach_m: how far ahead the map must show (e.g. the p95 reach of the chosen future);
        v_peak_mps: the clip's peak speed, sets the rail range; cam_aspect: the camera's width / height,
        which sets the panel row's height (the picture is shown whole, at native aspect)."""
        P = style.px
        W = camera_width(0, 0, style.panel_h)
        cam_w = P(style.camera_w)
        bev_w = W - 2 * P(style.margin) - P(style.gutter) - cam_w
        row_max = style.panel_h - P(style.margin) - P(style.top_h) - P(style.tab_h) - P(style.row_h) - P(52)
        bev_h = int(min(row_max, cam_w / max(float(cam_aspect), 0.2)))
        map_y0 = P(style.trace_header_h)
        map_h = bev_h - P(style.trace_footer_h)
        ego_y = map_y0 + int((map_h - map_y0) * style.ego_y_frac)
        ppm = min((bev_w - P(120)) / style.max_width_m, (ego_y - map_y0 - P(40)) / max(float(forward_reach_m), style.min_reach_m))
        v_max, tick = style.dial(float(v_peak_mps) * 3.6)
        sprite, alpha = car_sprite(ppm * style.supersample, style)
        g = cls(bev_w, bev_h, map_h, map_y0, ego_y, ppm, v_max, tick, sprite, alpha)
        g.cam_aspect = float(cam_aspect)
        return g

    def world_to_px(self, pts_world: np.ndarray, position: np.ndarray, heading: float) -> np.ndarray:
        """(N, 2) world points -> (N, 2) card pixels in the ego frame at (position, heading), heading up."""
        d = np.atleast_2d(pts_world) - position
        c, sn = np.cos(heading), np.sin(heading)
        fwd = d[:, 0] * c + d[:, 1] * sn
        left = -d[:, 0] * sn + d[:, 1] * c
        return np.stack([self.bev_w / 2 - left * self.ppm, self.ego_y - fwd * self.ppm], 1)


# ============================================================================ primitives
def polyline(img: np.ndarray, pts_px: np.ndarray, color: BGR, thickness: int, alpha: float) -> None:
    """Anti-aliased polyline with alpha."""
    pts = np.round(pts_px).astype(int).reshape(-1, 1, 2)
    if len(pts) < 2:
        return
    if alpha >= 1.0:
        cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)
        return
    overlay = img.copy()
    cv2.polylines(overlay, [pts], False, color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def dashed_polyline(img: np.ndarray, pts_px: np.ndarray, color: BGR, thickness: int, alpha: float,
                    dash: float = 9.0, gap: float = 7.0) -> None:
    """The assumed, in the grammar of change: a dashed line, resampled along arc length."""
    pts = np.asarray(pts_px, float)
    if len(pts) < 2:
        return
    seg = np.diff(pts, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    total = float(seg_len.sum())
    if not 0 < total < np.inf:  # empty, NaN or infinite: nothing to draw (and the dash loop would never end)
        return
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])

    starts, ends = [], []
    s = 0.0
    while s < total:
        e = min(s + dash, total)
        starts.append(s)
        ends.append(e)
        s = e + gap
    samples = [np.linspace(s, e, max(2, int((e - s) / 4) + 2)) for s, e in zip(starts, ends)]
    v = np.concatenate(samples)
    i = np.clip(np.searchsorted(cum, v, side="right") - 1, 0, len(seg) - 1)
    f = np.divide(v - cum[i], seg_len[i], out=np.zeros_like(v), where=seg_len[i] != 0)
    xy = np.round(pts[i] + f[:, None] * seg[i]).astype(int)
    pieces = [p.reshape(-1, 1, 2) for p in np.split(xy, np.cumsum([len(x) for x in samples])[:-1])]
    overlay = img.copy() if alpha < 1.0 else img
    cv2.polylines(overlay, pieces, False, color, thickness, cv2.LINE_AA)
    if alpha < 1.0:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def car_sprite(px_per_m: float, style: OverlayStyle) -> Tuple[np.ndarray, np.ndarray]:
    """The ego marker (heading up) as a BGR sprite plus an alpha mask: a quartz capsule with a basalt
    edge and a short heading notch. A marker, not a footprint: clamped to a legible minimum size."""
    L = max(int(4.6 * px_per_m), style.px(44))
    W = max(int(1.9 * px_per_m), style.px(19))
    pad = 6
    h, w = L + 2 * pad, W + 2 * pad
    img = np.zeros((h, w, 3), np.uint8)
    a = np.zeros((h, w), np.uint8)
    x0, y0 = pad, pad
    r = W // 2
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (x0, y0 + r), (x0 + W - 1, y0 + L - r - 1), 255, -1)
    cv2.circle(mask, (x0 + r, y0 + r), r, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (x0 + r, y0 + L - r - 1), r, 255, -1, cv2.LINE_AA)
    img[mask > 0] = style.car_light
    a[:] = mask
    notch = np.zeros_like(mask)
    cv2.rectangle(notch, (x0 + W // 2 - max(1, W // 8), y0 + r // 2), (x0 + W // 2 + max(1, W // 8), y0 + r + r // 2), 255, -1)
    img[notch > 0] = style.glass
    edge = cv2.Canny(mask, 50, 150)
    edge = cv2.dilate(edge, np.ones((2, 2), np.uint8))
    img[edge > 0] = style.car_edge
    a[edge > 0] = 255
    return img, a


def paste_sprite(canvas: np.ndarray, sprite: np.ndarray, alpha: np.ndarray, cx: float, cy: float, heading: float = 0.0) -> None:
    """Alpha-paste the heading-up sprite rotated to `heading` (CCW+, so a left turn noses left) at (cx, cy)."""
    h, w = sprite.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), np.degrees(heading), 1.0)
    rs = cv2.warpAffine(sprite, M, (w, h), flags=cv2.INTER_LINEAR)
    ra = cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_LINEAR)
    _alpha_paste(canvas, rs, ra, int(round(cx - w / 2)), int(round(cy - h / 2)))


def _alpha_paste(canvas: np.ndarray, rgb: np.ndarray, alpha: np.ndarray, x0: int, y0: int) -> None:
    h, w = rgb.shape[:2]
    x1, y1 = x0 + w, y0 + h
    if x0 < 0 or y0 < 0 or x1 > canvas.shape[1] or y1 > canvas.shape[0]:
        return
    roi = canvas[y0:y1, x0:x1]
    af = (alpha.astype(np.float32) / 255.0)[..., None]
    roi[:] = (rgb * af + roi * (1 - af)).astype(np.uint8)


def world_grid(img: np.ndarray, geo: BevGeometry, position: np.ndarray, heading: float, style: OverlayStyle,
               radius_m: float = 120.0, y_offset: int = 0, scale: float = 1.0) -> None:
    """A world-fixed dot field every style.grid_m metres; it rotates and slides with the ego so motion
    is visible without a wire grid. `y_offset` is subtracted when the map is drawn on its own canvas;
    `scale` is the supersampling factor of that canvas."""
    step = style.grid_m
    gx = np.arange(np.floor((position[0] - radius_m) / step) * step, position[0] + radius_m + step, step)
    gy = np.arange(np.floor((position[1] - radius_m) / step) * step, position[1] + radius_m + step, step)
    pts = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    px = (geo.world_to_px(pts, position, heading) - np.array([0.0, float(y_offset)])) * scale
    H, W = img.shape[:2]
    keep = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    rad = max(1, int(round(1.6 * scale * style.scale)))
    col = mix(style.dots, style.bg, 0.22)
    for x, y in np.round(px[keep]).astype(int):
        cv2.circle(img, (int(x), int(y)), rad, col, -1, cv2.LINE_AA)


def faded_polyline(img: np.ndarray, pts_px: np.ndarray, color: BGR, thickness: int, ground: BGR, a0: float = 0.3,
                   a1: float = 1.0, chunks: int = 14) -> None:
    """The measured trail: solid, but the far past fades so the eye lands on the present. Drawn opaque
    in colours mixed towards the card ground, which is what alpha would give on a flat ground."""
    pts = np.asarray(pts_px, float)
    n = len(pts)
    if n < 2:
        return
    edges = np.linspace(0, n - 1, min(chunks, n - 1) + 1).astype(int)
    for i in range(len(edges) - 1):
        seg = pts[edges[i]:edges[i + 1] + 1]
        a = a0 + (a1 - a0) * (i + 1) / (len(edges) - 1)
        polyline(img, seg, mix(color, ground, a), thickness, 1.0)


# ============================================================================ the site's parts
def hairline(c: BGR, ground: BGR = OBSIDIAN) -> BGR:
    """The site's card border: a light hairline at about half strength on the dark ground."""
    return mix(c, ground, 0.55)


def evidence_card(frame: np.ndarray, txt: Text, box, tab: str, style: OverlayStyle, fill: Optional[BGR] = None) -> None:
    """An evidence card: square corners, a hairline border, and the grey uppercase tab hanging above
    its top-left corner."""
    P = style.px
    x, y, w, h = box
    if fill is not None:
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), fill, -1)
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), hairline(style.text_dim, style.bg), 1)
    th = P(style.tab_h)
    tw = int(Text.width(tab, "sans", P(12), 0.035) + 2 * P(12))
    cv2.rectangle(frame, (x, y - th), (x + tw, y - 1), style.label, -1)
    txt.put(tab, x + P(12), y - th + P(17), "sans", P(12), style.text, tracking=0.035)


def equation(txt: Text, x_right: int, y_base: int, text: str, style: OverlayStyle, size: int = 20) -> None:
    """The italic serif equation the site puts in a card's corner (Δt = 0.8 s)."""
    txt.put(text, x_right, y_base, "stix-italic", style.px(size), style.label, anchor="rs")


def callout(frame: np.ndarray, txt: Text, anchor, label: str, style: OverlayStyle, dx: int, dy: int,
            filled: bool = False, marker: Optional[BGR] = None) -> None:
    """A record-style callout: a small square marker on the thing, a hairline leader, a bordered mono
    label; the filled variant (quartz on obsidian) marks the one that matters now."""
    P = style.px
    ax, ay = int(round(anchor[0])), int(round(anchor[1]))
    mk = marker or style.text_dim
    m = P(4)
    cv2.rectangle(frame, (ax - m, ay - m), (ax + m, ay + m), mk, -1)
    lx, ly = ax + dx, ay + dy
    cv2.line(frame, (ax, ay), (lx, ly), hairline(style.text_dim, style.bg), 1, cv2.LINE_AA)
    size = P(10)
    tw = int(Text.width(label, "mono", size, 0.3) + 2 * P(10))
    th = P(22)
    bx = lx if dx >= 0 else lx - tw
    by = ly - th // 2
    if filled:
        cv2.rectangle(frame, (bx, by), (bx + tw, by + th), style.text, -1)
        txt.put(label, bx + P(10), by + P(15), "mono", size, style.bg, tracking=0.3)
    else:
        cv2.rectangle(frame, (bx, by), (bx + tw, by + th), hairline(style.text_dim, style.bg), 1)
        txt.put(label, bx + P(10), by + P(15), "mono", size, style.text_dim, tracking=0.3)


def leader(frame: np.ndarray, a, b, style: OverlayStyle, steps: int = 24) -> None:
    """The thin line the site draws between its cards, fading in from nothing along its length."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    for i in range(steps):
        p0 = a + (b - a) * i / steps
        p1 = a + (b - a) * (i + 1) / steps
        col = mix(style.label, style.bg, 0.15 + 0.6 * (i + 1) / steps)
        cv2.line(frame, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), col, 1, cv2.LINE_AA)


def stat(txt: Text, x: int, y_base: int, value: str, caption: str, style: OverlayStyle, unit: Optional[str] = None,
         size: int = 72) -> float:
    """A hung statistic: STIX italic in the stat colour (Fired Earth), a mono caption underneath. Returns the value's
    advance so a band word can follow it."""
    P = style.px
    adv = txt.put(value, x, y_base, "stix-italic", P(size), style.stat)
    if unit:
        txt.put(unit, x + adv + P(10), y_base, "mono", P(12), style.text_dim, tracking=0.1)
    txt.put(caption, x, y_base + P(26), "mono", P(10), style.label, tracking=0.3)
    return adv


def draw_speedometer(frame: np.ndarray, txt: Text, cx: int, cy: int, R: int, v_kmh: float, v_max: float, tick_step: int,
                     style: OverlayStyle) -> None:
    """The speedometer, in the site's vocabulary: a 240 degree hairline track, the value as a Fired
    Earth arc (the sliver), quiet mono figures at the major ticks, a quartz needle on a square hub."""
    P, T = style.px, style.pt
    A0, A1 = 150.0, 390.0
    frac = float(np.clip(v_kmh / max(v_max, 1e-6), 0.0, 1.0))
    track = hairline(style.text_dim, style.card)
    cv2.ellipse(frame, (cx, cy), (R, R), 0, A0, A1, track, T(2), cv2.LINE_AA)
    if frac > 0:
        cv2.ellipse(frame, (cx, cy), (R, R), 0, A0, A0 + (A1 - A0) * frac, style.stat, T(4), cv2.LINE_AA)
    for tv in range(0, int(v_max) + 1, tick_step):
        ang = np.radians(A0 + (A1 - A0) * tv / v_max)
        c, sn = np.cos(ang), np.sin(ang)
        major = tv % (2 * tick_step) == 0
        r0 = R - P(10 if major else 6)
        cv2.line(frame, (int(round(cx + r0 * c)), int(round(cy + r0 * sn))), (int(round(cx + (R - P(3)) * c)), int(round(cy + (R - P(3)) * sn))),
                 style.label, 1, cv2.LINE_AA)
        if major and (tv == 0 or tv == int(v_max) or tv * 2 == int(v_max)):
            rl = R - P(22)
            txt.put(str(tv), cx + rl * c, cy + rl * sn + P(4), "mono", P(9), style.label, anchor="ms")
    ang = np.radians(A0 + (A1 - A0) * frac)
    tip = (int(round(cx + (R - P(14)) * np.cos(ang))), int(round(cy + (R - P(14)) * np.sin(ang))))
    cv2.line(frame, (cx, cy), tip, style.text, T(2), cv2.LINE_AA)
    m = P(4)
    cv2.rectangle(frame, (cx - m, cy - m), (cx + m, cy + m), style.text, -1)


def risk_timeline(width: int, risks: Optional[np.ndarray], style: OverlayStyle, times: Optional[np.ndarray] = None,
                  t_end: Optional[float] = None) -> np.ndarray:
    """Whole-clip risk history as a colour strip (band colours), so the viewer sees where the
    dangerous stretches are before reaching them.

    With `times` and `t_end` the strip is a time axis: column x stands for display time x / (width - 1) * t_end
    and carries `interp(t, times, risks)`, the same value `OverlaySession.risk_at` gives the alert rule and the
    risk statistic, so the column under the cursor always agrees with the readout; columns before the first
    sample (the window still filling) stay in the unknown colour. Without `times` the samples are stretched
    evenly across the width (the streaming renderer, whose cursor sits at the newest sample)."""
    strip = np.empty((style.timeline_h, width, 3), np.uint8)
    strip[:] = style.timeline_unknown
    if risks is None or len(risks) == 0 or width <= 1:
        return strip
    r = np.nan_to_num(np.asarray(risks, float), nan=0.0)
    if times is not None and t_end is not None and len(times) == len(r) and t_end > 0:
        t = np.arange(width) / (width - 1) * float(t_end)
        p = np.interp(t, np.asarray(times, float), r)
        known = t >= float(times[0])
    else:
        idx = np.clip((np.arange(width) / (width - 1) * (len(r) - 1)).round().astype(int), 0, len(r) - 1)
        p = r[idx]
        known = np.ones(width, bool)
    cols = np.empty((width, 3), np.uint8)
    cols[:] = style.timeline_unknown
    cols[known & (p < style.caution)] = style.timeline_low
    cols[known & (p >= style.caution) & (p < style.danger)] = style.timeline_mid
    cols[known & (p >= style.danger)] = style.timeline_high
    strip[:] = cols[np.newaxis, :]
    return strip


def alert_rule(frame: np.ndarray, risk: Optional[float], style: OverlayStyle, box=None) -> None:
    """A rule along the top edge of the picture in the band colour once risk passes caution: the one
    sliver of colour on the picture. `box` = (x, y, w, h) of the picture; the whole frame when None."""
    if risk is None or risk < style.caution:
        return
    x, y, w, _h = box if box is not None else (0, 0, frame.shape[1], frame.shape[0])
    cv2.rectangle(frame, (x, y), (x + w, y + max(3, style.px(4))), style.risk_color(risk), -1)


alert_bar = alert_rule           # older name


# ============================================================================ the frame
def camera_width(cam_h: int, cam_w: int, panel_h: int, bev_w: int = 0) -> int:
    """Width of the composed frame: 16:9 at `panel_h`, nudged even (H.264 needs it). The camera's own
    aspect only decides how it sits inside its card; `cam_h`, `cam_w`, `bev_w` are accepted for older
    callers."""
    w = int(round(panel_h * OverlayStyle(panel_h=panel_h).frame_aspect))
    return w + (w % 2)


def frame_layout(style: OverlayStyle, geo: BevGeometry, W: int, H: int):
    """Pixel boxes of the page: (picture, trace region, y of the bottom row's tabs). The picture card
    is `camera_w` wide at the camera's aspect; the trace takes the column beside it."""
    P = style.px
    M = P(style.margin)
    top = M + P(style.top_h) + P(style.tab_h)
    cam = (M, top, P(style.camera_w), geo.bev_h)
    trace = (W - M - geo.bev_w, top, geo.bev_w, geo.bev_h)
    return cam, trace, top + geo.bev_h + P(52) + P(style.tab_h)


def band_top(style: OverlayStyle, geo: BevGeometry, H: int) -> int:
    return frame_layout(style, geo, camera_width(0, 0, H), H)[2]


def timeline_box(style: OverlayStyle, geo: BevGeometry, W: int, H: int) -> Tuple[int, int, int, int]:
    """(x, y, w, h) of the timeline strip itself, so a reader (or a test) can sample the column under
    the cursor without knowing the row's layout."""
    P = style.px
    M = P(style.margin)
    row_y = band_top(style, geo, H)
    card_w = P(400)
    x0 = M + 2 * (card_w + P(28))
    w = W - M - x0
    inner = P(24)
    return x0 + inner, row_y + P(72), w - 2 * inner, style.pt(6)


def render_trace(frame: np.ndarray, txt: Text, state: OverlayState, geo: BevGeometry, style: OverlayStyle, box) -> Optional[Tuple[int, int]]:
    """The bird's-eye view drawn straight on the ground as a trace, the way the record section annotates
    a picture: a faint dot field, the measured trail (solid, fading with age), the chosen future (accent),
    the other futures (dashed), the ego marker, then callouts on the three things that matter. Returns
    the ego marker's frame position for the leader from the picture."""
    P, T = style.px, style.pt
    S = style.supersample
    x, y, w, h = box
    header = {"ego_pose": "[ EGO-POSE ]", "trajectory": "[ FUTURES ]"}.get(style.focus, "[ EGO-POSE · FUTURES ]")
    txt.put(header, x, y + P(14), "mono-medium", P(11), style.heading, tracking=0.3)
    mh = geo.map_h - geo.map_y0
    mp = _ground(mh * S, w * S, style.bg)
    off = np.array([0.0, geo.map_y0])
    ego_frame = (x + w // 2, y + geo.ego_y)
    anchors = {}
    if state.ready:
        pos, psi = np.asarray(state.position, float), float(state.heading)

        def px(pts):
            return (geo.world_to_px(pts, pos, psi) - off) * S

        world_grid(mp, geo, pos, psi, style, y_offset=geo.map_y0, scale=S)
        if style.shows_trail and state.trail is not None and len(state.trail) >= 2:
            trail = np.asarray(state.trail, float)
            k = state.trail_provisional_from
            if k is not None and 0 < k < len(trail):
                faded_polyline(mp, px(trail[:k + 1]), style.trail, T(5) * S, style.bg)
                dashed_polyline(mp, px(trail[k:]), mix(style.trail, style.bg, 0.8), T(3) * S, 1.0, dash=T(10) * S, gap=T(8) * S)
            else:
                faded_polyline(mp, px(trail), style.trail, T(5) * S, style.bg)
            tail = px(trail[:1])[0] / S
            if 0 <= tail[0] < w and 0 <= tail[1] < mh:
                anchors["measured"] = (x + tail[0], y + geo.map_y0 + tail[1])
        if style.shows_futures and state.futures is not None and state.probs is not None:
            pr = np.asarray(state.probs, float)
            best = int(pr.argmax())
            for k in np.argsort(pr):
                if k == best or pr[k] < style.alt_prob_floor:
                    continue
                dashed_polyline(mp, px(state.futures[k]), mix(style.alternate, style.bg, 0.5 + 0.4 * float(pr[k])),
                                T(2) * S, 1.0, dash=T(10) * S, gap=T(8) * S)
            polyline(mp, px(state.futures[best]), style.forecast, T(4) * S, 1.0)
            head = px(state.futures[best][-1:])[0] / S
            if 0 <= head[0] < w and 0 <= head[1] < mh:
                anchors["forecast"] = (x + head[0], y + geo.map_y0 + head[1])
    paste_sprite(mp, geo.sprite, geo.sprite_alpha, w * S / 2, (geo.ego_y - geo.map_y0) * S, 0.0)
    frame[y + geo.map_y0:y + geo.map_h, x:x + w] = cv2.resize(mp, (w, mh), interpolation=cv2.INTER_AREA)
    # callouts: the ego is the filled one; the other two are outlined and placed away from it
    ex, ey = ego_frame
    callout(frame, txt, (ex, ey), "EGO · NOW" if state.ready else "EGO · FILLING 2 S", style, P(52), P(6), filled=True,
            marker=style.forecast)
    if "measured" in anchors and not (abs(anchors["measured"][1] - ey) < P(90) and abs(anchors["measured"][0] - ex) < P(140)):
        ax, ay = anchors["measured"]
        callout(frame, txt, (ax, ay), "MEASURED", style, -P(44) if ax > x + w * 0.45 else P(44), P(22))
    if "forecast" in anchors:
        ax, ay = anchors["forecast"]
        near_ego = abs(ay - ey) < P(90) and abs(ax - ex) < P(140)
        dx = -P(44) if (ax > x + w * 0.55 or near_ego) else P(44)
        dy = -P(60) if near_ego else -P(22)
        callout(frame, txt, (ax, ay), "FORECAST · +6.4 S", style, dx, dy)
    if "measured" in anchors and abs(anchors["measured"][1] - ey) < P(90) and abs(anchors["measured"][0] - ex) < P(140):
        pass  # the trail tail sits under the ego when the car is stopped; its label went out with the ego's
    # footer: scale bar, and the equation of the moment
    fy = y + h - P(8)
    bar = int(round(style.grid_m * geo.ppm))
    cv2.line(frame, (x, fy - P(6)), (x + bar, fy - P(6)), style.text_dim, 1, cv2.LINE_AA)
    for xx in (x, x + bar):
        cv2.line(frame, (xx, fy - P(11)), (xx, fy - P(1)), style.text_dim, 1, cv2.LINE_AA)
    txt.put(f"{style.grid_m:.0f} M", x + bar + P(10), fy - P(3), "mono", P(10), style.label, tracking=0.2)
    if state.ready and state.speed_mps is not None and style.focus == "all":
        equation(txt, x + w, fy - P(2), f"v = {float(state.speed_mps) * 3.6:.0f} km/h", style, 18)
    return ego_frame


def speed_strip(width: int, height: int, speeds: Optional[np.ndarray], times: Optional[np.ndarray], t_end: Optional[float],
                v_max_kmh: float, style: OverlayStyle) -> np.ndarray:
    """Speed over the clip as a filled line on the card ground, 0 at the foot and the dial's rail at the top."""
    img = np.full((height, width, 3), style.card, np.uint8)
    if speeds is None or len(speeds) == 0:
        return img
    v = np.asarray(speeds, float) * 3.6
    if times is not None and t_end:
        xs = np.clip(np.asarray(times, float) / float(t_end), 0, 1) * (width - 1)
    else:
        xs = np.linspace(0, width - 1, len(v))
    ys = (height - 1) - np.clip(v / max(v_max_kmh, 1e-6), 0, 1) * (height - 1)
    pts = np.stack([xs, ys], 1).astype(np.int32)
    poly = np.concatenate([[[int(xs[0]), height - 1]], pts, [[int(xs[-1]), height - 1]]], 0)
    cv2.fillPoly(img, [poly], mix(style.trail, style.card, 0.25))
    cv2.polylines(img, [pts], False, style.trail, max(1, height // 40), cv2.LINE_AA)
    return img


def _focus_card(frame: np.ndarray, txt: Text, state: OverlayState, geo: BevGeometry, style: OverlayStyle, box) -> None:
    """The column beside the picture when the focus is a scalar output: one large reading of it."""
    P = style.px
    x, y, w, h = box
    evidence_card(frame, txt, box, "COLLISION RISK" if style.focus == "risk" else "SPEED", style, style.card)
    cx = x + P(32)
    if style.focus == "risk":
        risk = state.risk if state.ready else None
        if risk is None:
            txt.put("filling the 2 s window", cx, y + P(120), "sans", P(18), style.text_dim)
        else:
            stat(txt, cx, y + P(150), f"{risk * 100:.0f}%", "COLLISION RISK, NOW", style, size=120)
            col = style.risk_color(risk)
            cv2.rectangle(frame, (cx, y + P(196)), (cx + P(14), y + P(210)), col, -1)
            txt.put(style.risk_band(risk), cx + P(24), y + P(210), "sans", P(20), style.text)
            equation(txt, x + w - P(20), y + h - P(18), f"p = {risk:.2f}", style, 18)
        txt.put("PROBABILITY OF A COLLISION IN THE", cx, y + h - P(84), "mono", P(11), style.label, tracking=0.2)
        txt.put("SECONDS AHEAD, SMOOTHED ACROSS WINDOWS", cx, y + h - P(64), "mono", P(11), style.label, tracking=0.2)
    else:
        v = float(state.speed_mps) * 3.6 if state.ready else 0.0
        R = min(P(150), (w - P(64)) // 2, (h - P(200)) // 2)
        draw_speedometer(frame, txt, x + w // 2, y + P(60) + R, R, v, geo.v_max_kmh, geo.tick_kmh, style)
        stat(txt, cx, y + P(90) + 2 * R + P(70), f"{v:.0f}", "SPEED, MEASURED FROM VIDEO", style, unit="KM/H", size=72)
        equation(txt, x + w - P(20), y + h - P(18), f"v = {v:.0f} km/h", style, 18)
        txt.put("METRIC SPEED OF THE CAMERA, NO SENSOR,", cx, y + h - P(84), "mono", P(11), style.label, tracking=0.2)
        txt.put("ONE READING PER TWO-SECOND WINDOW", cx, y + h - P(64), "mono", P(11), style.label, tracking=0.2)


def _focus_row(frame: np.ndarray, txt: Text, state: OverlayState, geo: BevGeometry, style: OverlayStyle,
               W: int, H: int, row_y: int) -> None:
    """The bottom row for a focused frame: the output's own history or its own numbers, nothing else."""
    P, T = style.px, style.pt
    M = P(style.margin)
    row_h = P(style.row_h) - P(style.tab_h)
    base = row_y + P(86)
    card_w, gap = P(400), P(28)
    end = state.timeline_end
    if style.focus in ("risk", "speed"):
        bx, tw = M, W - 2 * M
        tab = "TIMELINE" if style.focus == "risk" else "SPEED OVER THE CLIP"
        evidence_card(frame, txt, (bx, row_y, tw, row_h), tab, style, style.card)
        inner = P(24)
        sx, sw = bx + inner, tw - 2 * inner
        if style.focus == "risk":
            sy, sh = row_y + P(72), style.pt(6)
            tl = risk_timeline(sw, state.risk_history, style, state.risk_history_t, end)
            frame[sy:sy + sh, sx:sx + sw] = cv2.resize(tl, (sw, sh), interpolation=cv2.INTER_NEAREST)
            txt.put("COLLISION RISK OVER THE CLIP", sx, sy - P(24), "mono", P(10), style.label, tracking=0.3)
            label_y = sy + sh + P(28)
            equation(txt, bx + tw - P(16), row_y + row_h - P(14), f"T = {end:.0f} s" if end else "T = XX", style, 16)
        else:
            sy, sh = row_y + P(46), P(44)
            frame[sy:sy + sh, sx:sx + sw] = speed_strip(sw, sh, state.speed_history, state.risk_history_t, end, geo.v_max_kmh, style)
            txt.put(f"{geo.v_max_kmh:.0f} KM/H AT THE TOP", sx + sw, sy - P(8), "mono", P(10), style.label, tracking=0.2, anchor="rs")
            label_y = sy + sh + P(22)
        cx = sx + int(round(float(np.clip(state.progress, 0, 1)) * (sw - 1)))
        cv2.line(frame, (cx, sy - P(10)), (cx, sy + sh + P(10)), style.text, T(2), cv2.LINE_AA)
        txt.put("0", sx, label_y, "mono", P(10), style.label)
        if end:
            txt.put(f"{end:.0f} S", sx + sw, label_y, "mono", P(10), style.label, tracking=0.2, anchor="rs")
        return
    if style.focus == "ego_pose":
        dist = 0.0
        if state.ready and state.trail is not None and len(state.trail) >= 2:
            tr = np.asarray(state.trail, float)
            dist = float(np.sum(np.linalg.norm(np.diff(tr, axis=0), axis=1)))
        heading_deg = float(np.degrees(state.heading)) if state.ready else 0.0
        bx = M
        evidence_card(frame, txt, (bx, row_y, card_w, row_h), "DISTANCE TRAVELLED", style, style.card)
        stat(txt, bx + P(24), base, f"{dist:.0f}", "SINCE THE CLIP STARTED", style, unit="M")
        equation(txt, bx + card_w - P(16), row_y + row_h - P(14), f"s = {dist:.1f} m", style, 16)
        bx = M + card_w + gap
        evidence_card(frame, txt, (bx, row_y, card_w, row_h), "HEADING", style, style.card)
        stat(txt, bx + P(24), base, f"{heading_deg:+.0f}", "TURNED SINCE THE START", style, unit="DEG")
        equation(txt, bx + card_w - P(16), row_y + row_h - P(14), f"ψ = {heading_deg:.1f}°", style, 16)
        bx = M + 2 * (card_w + gap)
        tw = W - M - bx
        evidence_card(frame, txt, (bx, row_y, tw, row_h), "EGO POSE", style, style.card)
        for i, line in enumerate(("THE CAMERA'S OWN MOTION FOR EVERY TWO-SECOND WINDOW,",
                                  "POSITION AND HEADING IN METRES AND RADIANS,",
                                  "CHAINED INTO THE PATH DRAWN BEHIND THE CAR.")):
            txt.put(line, bx + P(24), row_y + P(60) + i * P(26), "mono", P(11), style.label, tracking=0.2)
        return
    if style.focus == "trajectory":
        pr = np.asarray(state.probs, float) if (state.ready and state.probs is not None) else None
        bx = M
        evidence_card(frame, txt, (bx, row_y, card_w, row_h), "HORIZON", style, style.card)
        stat(txt, bx + P(24), base, f"{style.horizon_s:.1f}", "SECONDS AHEAD", style, unit="S")
        equation(txt, bx + card_w - P(16), row_y + row_h - P(14), f"T = {style.horizon_s:.1f} s", style, 16)
        bx = M + card_w + gap
        evidence_card(frame, txt, (bx, row_y, card_w, row_h), "CHOSEN FUTURE", style, style.card)
        if pr is None:
            txt.put("filling the 2 s window", bx + P(24), base - P(10), "sans", P(16), style.text_dim)
        else:
            stat(txt, bx + P(24), base, f"{float(pr.max()) * 100:.0f}%", f"LIKELIHOOD, {len(pr)} CANDIDATES", style)
            equation(txt, bx + card_w - P(16), row_y + row_h - P(14), f"p = {float(pr.max()):.2f}", style, 16)
        bx = M + 2 * (card_w + gap)
        tw = W - M - bx
        evidence_card(frame, txt, (bx, row_y, tw, row_h), "CANDIDATE LIKELIHOODS", style, style.card)
        if pr is not None:
            order = np.argsort(-pr)
            n = len(order)
            bar_x0, bar_x1 = bx + P(24), bx + tw - P(24)
            slot = (row_h - P(74)) // max(n, 1)
            for j, k in enumerate(order):
                yy = row_y + P(40) + j * slot
                ww = int((bar_x1 - bar_x0) * float(pr[k]))
                col = style.forecast if j == 0 else style.alternate
                cv2.rectangle(frame, (bar_x0, yy), (bar_x0 + max(ww, T(2)), yy + max(T(4), slot - P(6))), col, -1)
            txt.put("BRIGHT: THE ONE THE SELECTOR PICKS", bar_x0, row_y + row_h - P(12), "mono", P(10), style.label, tracking=0.2)


def render_bev(state: OverlayState, geo: BevGeometry, style: OverlayStyle) -> np.ndarray:
    """The trace alone on its own ground (bev_h x bev_w BGR), for callers that want just the map."""
    img = _ground(geo.bev_h, geo.bev_w, style.bg)
    txt = Text(img)
    render_trace(img, txt, state, geo, style, (0, 0, geo.bev_w, geo.bev_h))
    txt.commit()
    return img


def render_frame(state: OverlayState, geo: BevGeometry, style: OverlayStyle, cam_w: Optional[int] = None) -> np.ndarray:
    """Compose the frame as a piece of the site: ground, lockup and eyebrow, the picture as an evidence
    card, the trace beside it with its callouts, and the row of stat cards. Pure: same state, same pixels."""
    P, T = style.px, style.pt
    H = style.panel_h
    W = cam_w or camera_width(0, 0, H)
    frame = _ground(H, W, style.bg)
    M = P(style.margin)
    cam_box, trace_box, row_y = frame_layout(style, geo, W, H)
    txt = Text(frame)
    # the lockup row
    lw = max(120, P(232))
    rgb, a = _lockup(lw)
    _alpha_paste(frame, rgb, a, M, M + P(4))
    txt.put(state.label or style.caption, W - M, M + P(20), "mono", P(13), style.heading, tracking=0.05, anchor="rs")
    # the picture as an evidence card
    x, y, w, h = cam_box
    cam = state.camera_bgr
    pic = cv2.resize(cam, (w, h), interpolation=cv2.INTER_AREA)
    frame[y:y + h, x:x + w] = pic
    evidence_card(frame, txt, cam_box, style.camera_tab, style)
    risk = state.risk if state.ready else None
    if style.focus in ("all", "risk"):
        alert_rule(frame, risk, style, cam_box)
    equation(txt, x + w, y + h + P(30), f"t = {state.t:.1f} s", style, 20)
    # the trace beside it, or the focused output's own card
    if style.shows_trace:
        render_trace(frame, txt, state, geo, style, trace_box)
    else:
        _focus_card(frame, txt, state, geo, style, trace_box)
    if style.focus != "all":
        _focus_row(frame, txt, state, geo, style, W, H, row_y)
        txt.commit()
        return frame
    # the bottom row: three stat cards
    card_w = P(400)
    gap = P(28)
    row_h = P(style.row_h) - P(style.tab_h)
    base = row_y + P(86)
    fill = style.card
    # collision risk
    bx = M
    evidence_card(frame, txt, (bx, row_y, card_w, row_h), "COLLISION RISK", style, fill)
    if risk is None:
        txt.put("filling the 2 s window", bx + P(24), base - P(10), "sans", P(16), style.text_dim)
    else:
        adv = stat(txt, bx + P(24), base, f"{risk * 100:.0f}%", "COLLISION RISK, NOW", style)
        col = style.risk_color(risk)
        mx = bx + P(24) + int(adv) + P(20)
        cv2.rectangle(frame, (mx, base - P(22)), (mx + P(10), base - P(12)), col, -1)
        txt.put(style.risk_band(risk), mx + P(18), base - P(12), "sans", P(16), style.text)
        equation(txt, bx + card_w - P(16), row_y + row_h - P(14), f"p = {risk:.2f}", style, 16)
    # speed: the speedometer, and its reading beside it
    bx = M + card_w + gap
    evidence_card(frame, txt, (bx, row_y, card_w, row_h), "SPEED", style, fill)
    v = float(state.speed_mps) * 3.6 if state.ready else 0.0
    R = P(54)
    draw_speedometer(frame, txt, bx + P(24) + R, row_y + P(24) + R, R, v, geo.v_max_kmh, geo.tick_kmh, style)
    stat(txt, bx + P(24) + 2 * R + P(28), base, f"{v:.0f}", "SPEED, MEASURED", style, unit="KM/H", size=64)
    equation(txt, bx + card_w - P(16), row_y + row_h - P(14), f"v = {v:.0f} km/h", style, 16)
    # timeline
    bx = M + 2 * (card_w + gap)
    tw = W - M - bx
    evidence_card(frame, txt, (bx, row_y, tw, row_h), "TIMELINE", style, fill)
    sx, sy, sw, sh = timeline_box(style, geo, W, H)
    tl = risk_timeline(sw, state.risk_history, style, state.risk_history_t, state.timeline_end)
    frame[sy:sy + sh, sx:sx + sw] = cv2.resize(tl, (sw, sh), interpolation=cv2.INTER_NEAREST)
    cx = sx + int(round(float(np.clip(state.progress, 0, 1)) * (sw - 1)))
    cv2.line(frame, (cx, sy - P(10)), (cx, sy + sh + P(10)), style.text, T(2), cv2.LINE_AA)
    txt.put("0", sx, sy + sh + P(28), "mono", P(10), style.label)
    end = state.timeline_end
    if end:
        txt.put(f"{end:.0f} S", sx + sw, sy + sh + P(28), "mono", P(10), style.label, tracking=0.2, anchor="rs")
    txt.put("COLLISION RISK OVER THE CLIP", sx, sy - P(24), "mono", P(10), style.label, tracking=0.3)
    equation(txt, bx + tw - P(16), row_y + row_h - P(14), f"T = {end:.0f} s" if end else "T = XX", style, 16)
    txt.commit()
    return frame


__all__ = ["OverlayStyle", "BevGeometry", "FOCUS_MODES", "FOCUS_CAPTIONS", "render_frame", "render_bev", "render_trace", "frame_layout", "polyline",
           "dashed_polyline", "faded_polyline", "car_sprite", "paste_sprite", "world_grid", "evidence_card", "callout",
           "leader", "stat", "equation", "draw_speedometer", "band_top", "timeline_box", "alert_rule", "alert_bar", "risk_timeline",
           "camera_width", "Text", "mix", "OBSIDIAN", "BASALT", "QUARTZ", "LIMESTONE", "WEATHERED_SLATE", "SEDIMENT",
           "ATMOSPHERIC_BLUE", "FIRED_EARTH", "WARM_SANDSTONE", "SUNLIT_GOLD", "GREEN", "DEEP_BLUE"]
