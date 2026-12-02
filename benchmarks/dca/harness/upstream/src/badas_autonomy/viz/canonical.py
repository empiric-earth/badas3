"""The canonical render — the one trajectory video (see CONTEXT.md, ADR-0001).

Pure core: consumes camera frames + trajectory layers as plain arrays and
emits the canonical mp4. No model, no dataset, no S3 knowledge — adapters
(`badas_autonomy.viz.adapters`) do the plumbing.

Style is code, not configuration: colors, layout, and the BEV frame are
fixed here so every video ever produced is comparable at a glance. The
layout is frozen (2026-08-03): camera and a square BEV panel side by side.

Conventions
-----------
- Time is seconds relative to the prediction anchor (t=0). Past < 0.
- Trajectory arrays are (N, 2) in the anchor frame: column 0 = forward
  meters, column 1 = right meters (matches the BEV axes).
- Camera frames are BGR uint8 (cv2 convention).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Literal, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- style ----
# Palette: the dataviz reference categorical palette, dark-mode steps
# (slots 1-3 validate all-pairs CVD + normal-vision on the dark surface).
# The rule (ADR-0001): blue = what the model saw, orange = what actually
# happened, anything else = what a model predicted.
COLOR_PAST = (229, 135, 57)      # BGR — #3987e5 blue
COLOR_GT = (38, 89, 217)         # BGR — #d95926 orange
PREDICTION_PALETTE = [           # BGR, assigned to prediction layers in order
    (112, 158, 25),              # #199e70 aqua
    (129, 81, 213),              # #d55181 magenta
    (233, 133, 144),             # #9085e9 violet
    (0, 133, 201),               # #c98500 yellow
]
SURFACE = (22, 19, 12)           # BGR — #0c1316, the one surface token
                                 # (BEV panel, banner card, identity chip)
PANEL_FILL = SURFACE
TEXT_PRIMARY = (239, 236, 232)   # BGR — #e8ecef
TEXT_SECONDARY = (196, 190, 184)  # BGR — #b8bec4
TEXT_MUTED = (139, 132, 124)      # BGR — #7c848b
GRID = (41, 41, 35)               # BGR — #232929 recessive major grid
GRID_ZERO = (71, 67, 60)          # BGR — #3c4347 the two zero lines
GRID_BORDER = (80, 77, 70)        # BGR — #464d50 plot boundary
# Banner phase colors: brighter steps of the series hues — pure text on the
# dark card needs more lightness than a 2px line does
BANNER_PAST = (240, 169, 90)      # BGR — #5aa9f0
BANNER_GT = (51, 122, 255)        # BGR — #ff7a33
# Agent boxes (the crash bench's tracked rectangles, #193): deliberately
# neutral so they never read as a trajectory role. Ghost = the track is not
# alive at this timestep (the pose shown is its nearest alive one) — watching
# a ghost appear is watching the track die, the #192 dominant failure mode.
AGENT_FILL = (75, 67, 58)         # BGR — #3a434b slate
AGENT_OUTLINE = (144, 135, 124)   # BGR — #7c878f
AGENT_GHOST = (94, 86, 77)        # BGR — #4d565e
AGENT_FILL_ALPHA = 0.55
# Verdict colors (crash check, #193). Pass/flagged reuse palette hues but only
# ever color a verdict word, never a line, so the roles stay unambiguous.
VERDICT_COLORS = {
    "crash": (77, 72, 229),       # BGR — #e5484d red
    "pass": (112, 158, 25),       # BGR — #199e70 aqua
    "flagged": (0, 133, 201),     # BGR — #c98500 yellow
}
PANEL_ALPHA = 0.94               # panel opacity over the camera
# Map underlay fills (BGR). Muted on purpose: ground, not another series.
CONTEXT_DRIVABLE = (92, 84, 74)   # cool slate — the union DAC is scored against
CONTEXT_ROUTE = (120, 104, 78)    # slightly lifted — the on-route lane subset

MARGIN = 16                      # one safe margin for every floating element
RADIUS = 8                       # one corner radius for panel and cards
FPS = 10.0                       # canonical playback rate
DWELL_S = 1.0                    # hold on the anchor frame (#203): the last
                                 # frame the model saw stays up this long
                                 # before the predicted future plays
BORDER_PX = 6                    # phase border around the camera panel (#203)
TIME_MARKER_EVERY_S = 1.0        # dots along the future, one per second

# The BEV frame is chosen per video from these fixed ladders: the smallest
# entry that contains every layer, so nothing ever clips but two videos with
# similar geometry still share a frame. Never auto-scaled continuously.
LATERAL_LADDER = (5.0, 10.0, 20.0, 40.0, 80.0)
FORWARD_LADDER = (25.0, 50.0, 100.0, 150.0, 250.0)
FORWARD_DEFAULT = 100.0          # frame used when there is nothing to fit
MAX_ASPECT = 4.0                 # forward span : lateral span, at most (#206: no squished BEV)
FORWARD_BACK = 14.0              # meters of context shown behind the ego
                                 # (enough headroom that the t=0 marker at the
                                 # past/future joint never touches the frame)

Role = Literal["past", "gt", "prediction"]


@dataclass(frozen=True)
class TrajectoryLayer:
    """One named trajectory in a canonical render.

    ``goal_conditioned`` marks a prediction that was handed the goal/endpoint.
    Visually it earns the terminal ring (the ring means "this endpoint was
    given, not earned"); GT always wears it — GT's endpoint *is* the goal.
    """

    name: str
    role: Role
    xy: np.ndarray          # (N, 2) forward/right meters in the anchor frame
    times: np.ndarray       # (N,) seconds relative to the anchor
    goal_conditioned: bool = False
    # (N, 4, 2) ego rectangle corners per timestep, anchor frame. A crash
    # verdict depends on the ego box's pose, not the path centreline, so a
    # scored plan carries its footprint (built by the adapter from the same
    # geometry the check scored) and the render draws it at the current time.
    footprint_corners: np.ndarray | None = None
    # "solid" (default) or "dashed" -- ONLY changes how a "past"-role layer's
    # own line is drawn (a "gt"/"prediction" layer is already dashed by role
    # and ignores this). ADR-0001 fixes colour by role, not layer identity,
    # so two "past" layers (e.g. the crash bench's recorded past and the
    # counterfactual bench's reconstruction-past, #245) are both COLOR_PAST;
    # this is the one allowed way to still tell them apart on screen without
    # a colour that would read as a different role.
    style: Literal["solid", "dashed"] = "solid"
    # ADR-0001 fixes colour by ROLE, not by layer identity, and that stays the
    # default: `color=None` reproduces the palette exactly. This override exists
    # for one narrow case the rule does not serve -- a side-by-side of several
    # MODELS, where the audience is being asked to tell the models apart rather
    # than to read past/GT/prediction. Every prediction layer would otherwise
    # draw from the same palette in list order, which says nothing about which
    # model is which. Set it only when a legend names the models on screen.
    color: tuple[int, int, int] | None = None      # BGR

    def __post_init__(self) -> None:
        xy = np.asarray(self.xy, dtype=np.float64)
        times = np.asarray(self.times, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] == 0:
            raise ValueError(f"layer {self.name!r}: xy must be (N, 2) with N >= 1, got {xy.shape}")
        if times.shape != (xy.shape[0],):
            raise ValueError(
                f"layer {self.name!r}: times {times.shape} must match xy rows {xy.shape[0]}"
            )
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "times", times)
        if self.footprint_corners is not None:
            fc = np.asarray(self.footprint_corners, dtype=np.float64)
            if fc.shape != (xy.shape[0], 4, 2):
                raise ValueError(
                    f"layer {self.name!r}: footprint_corners must be "
                    f"({xy.shape[0]}, 4, 2), got {fc.shape}"
                )
            object.__setattr__(self, "footprint_corners", fc)


@dataclass(frozen=True)
class BoxLayer:
    """One tracked agent rectangle over time (crash bench, #193).

    Corners come from the adapter, built with the same ``evaluation.crash
    .check.rect`` geometry the verdict scored, so the picture and the verdict
    agree by construction. ``valid`` marks the timesteps the track was alive;
    at the others the box renders as a ghost outline at its nearest alive pose.
    """

    name: str
    corners: np.ndarray     # (N, 4, 2) rectangle corners, anchor frame
    times: np.ndarray       # (N,) seconds relative to the anchor
    valid: np.ndarray       # (N,) bool — track alive at this timestep

    def __post_init__(self) -> None:
        corners = np.asarray(self.corners, dtype=np.float64)
        times = np.asarray(self.times, dtype=np.float64)
        valid = np.asarray(self.valid, dtype=bool)
        if corners.ndim != 3 or corners.shape[1:] != (4, 2) or corners.shape[0] == 0:
            raise ValueError(
                f"box {self.name!r}: corners must be (N, 4, 2) with N >= 1, "
                f"got {corners.shape}")
        n = corners.shape[0]
        if times.shape != (n,) or valid.shape != (n,):
            raise ValueError(
                f"box {self.name!r}: times {times.shape} and valid "
                f"{valid.shape} must both be ({n},)")
        object.__setattr__(self, "corners", corners)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "valid", valid)


@dataclass(frozen=True)
class ImpactZoneMark:
    """Where and when the label says the recorded crash happened, for the BEV.

    ``polygon`` is the zone's outline (the recorded ego footprint at the event
    grown by the contact radius), already in the anchor frame. The outline
    brightens while the clock is inside the accepted time band.
    """

    polygon: np.ndarray     # (M, 2) closed-ish outline, anchor frame
    t_s: float              # the labelled event, seconds after the anchor
    window_s: float         # accepted |t - t_s| band

    def __post_init__(self) -> None:
        poly = np.asarray(self.polygon, dtype=np.float64)
        if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3:
            raise ValueError(f"impact zone polygon must be (M >= 3, 2), got {poly.shape}")
        object.__setattr__(self, "polygon", poly)

    def active(self, t: float) -> bool:
        return abs(float(t) - self.t_s) <= self.window_s


@dataclass(frozen=True)
class VerdictRow:
    """One scored plan's crash-check outcome, shown in the verdict card."""

    name: str
    verdict: str                       # "crash" | "pass" | "flagged"
    first_contact_s: float | None = None
    min_distance_m: float | None = None

    def detail(self) -> str:
        parts = []
        if self.first_contact_s is not None:
            parts.append(f"contact t=+{self.first_contact_s:.1f} s")
        if self.min_distance_m is not None:
            parts.append(f"min gap {self.min_distance_m:.2f} m")
        return "  ·  ".join(parts)


@dataclass(frozen=True)
class ContextGeometry:
    """Map polygons under one window's BEV, in the same anchor frame as the layers.

    Added by a deliberate revision of ADR-0001 (2026-08-12) — the ADR froze the
    BEV to trajectory layers, and this widens it. See docs/adr/0001-canonical-render.md.

    Each entry is a list of (N, 2) rings in (forward, right) metres. ``drivable``
    is the union DAC is scored against; ``route`` is the on-route lane subset.
    Both carry geometry only: the fills are fixed in `_draw_context`, so there is
    still no styling flag anywhere in this module.
    """

    drivable: Sequence[np.ndarray] = ()
    route: Sequence[np.ndarray] = ()


@dataclass(frozen=True)
class RenderMeta:
    """Identity stamped on the video (top-right)."""

    clip_id: str
    # whole numbers are manifest windows; a fractional index is a sub-grid
    # anchor between two of them (crash_bench_reanchor --anchor-step)
    window_idx: float | None = None
    anchor_s: float | None = None
    # one short free-text line appended to the identity chip (#245): e.g. the
    # counterfactual bench's own Sim(3) scale-fit residual/scale, so the
    # reconstruction-past layer's "two lines that should overlay" check has a
    # number next to it instead of only an eyeball read. Generic and
    # per-caller, not counterfactual-specific — canonical.py does not know
    # what a caller puts here.
    note: str | None = None

    def label(self) -> str:
        parts = [self.clip_id if len(self.clip_id) <= 20 else self.clip_id[:17] + "…"]
        if self.window_idx is not None:
            w = float(self.window_idx)
            parts.append(f"w{int(w):02d}" if w.is_integer() else f"w{w:.1f}")
        if self.anchor_s is not None:
            parts.append(f"anchor {self.anchor_s:.1f}s")
        if self.note:
            parts.append(self.note)
        return "  ·  ".join(parts)


# ------------------------------------------------------------- palette -----


def layer_color(layer: TrajectoryLayer, prediction_rank: int) -> tuple[int, int, int]:
    """Fixed color rule: role decides, predictions draw from a stable palette.

    A layer with an explicit ``color`` overrides it -- see ``TrajectoryLayer``
    for the one case that is for."""
    if layer.color is not None:
        return layer.color
    if layer.role == "past":
        return COLOR_PAST
    if layer.role == "gt":
        return COLOR_GT
    return PREDICTION_PALETTE[prediction_rank % len(PREDICTION_PALETTE)]


def assign_colors(layers: Sequence[TrajectoryLayer]) -> list[tuple[int, int, int]]:
    """Colors for each layer, prediction palette assigned in list order."""
    colors, rank = [], 0
    for layer in layers:
        colors.append(layer_color(layer, rank))
        if layer.role == "prediction":
            rank += 1
    return colors


# --------------------------------------------------------------- phases ----


def phase_for(t: float) -> Literal["input", "predict"]:
    """Two-phase timeline: INPUT while t < 0, PREDICT from the anchor on.
    The anchor frame itself is t = 0 up to float noise from the grid arithmetic."""
    return "input" if t < -1e-6 else "predict"


# ----------------------------------------------------------------- text ----

_FONT_CANDIDATES = [
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_FONT_BOLD_CANDIDATES = [
    ("/System/Library/Fonts/HelveticaNeue.ttc", 12),   # index 12 = Bold
    ("/System/Library/Fonts/Helvetica.ttc", 1),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
]


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if bold:
        for path, index in _FONT_BOLD_CANDIDATES:
            try:
                return ImageFont.truetype(path, size, index=index)
            except OSError:
                continue
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _rgb(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return (bgr[2], bgr[1], bgr[0])


class _TextPass:
    """Collects text/pill draw calls, rendered in one PIL pass per frame."""

    def __init__(self) -> None:
        self._calls: list = []

    def card(self, rect: tuple[int, int, int, int], radius: int = RADIUS) -> None:
        """Translucent rounded card behind subsequent text (drawn first)."""
        self._calls.append(("card", rect, radius))

    def stroke(self, rect: tuple[int, int, int, int], radius: int = RADIUS) -> None:
        """Light inner stroke only (the BEV panel already has its own fill)."""
        self._calls.append(("stroke", rect, radius))

    def line(self, seg: tuple[int, int, int, int], color_bgr, alpha: int = 20,
             width: int = 1) -> None:
        self._calls.append(("line", seg, color_bgr, alpha, width))

    def text(self, xy: tuple[int, int], text: str, size: int, color_bgr,
             bold=False, anchor="la") -> None:
        self._calls.append(("text", xy, text, size, color_bgr, bold, anchor))

    def swatch(self, xy: tuple[int, int], color_bgr, dashed: bool,
               ring: bool = False) -> None:
        """A 24x3 line swatch matching the plot's line style (y = center);
        ``ring`` appends the goal ring the layer wears in the plot."""
        self._calls.append(("swatch", xy, color_bgr, dashed, ring))

    def measure(self, text: str, size: int, bold=False) -> tuple[int, int]:
        font = _font(size, bold)
        l, t, r, b = font.getbbox(text)
        return r - l, b - t

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        if not self._calls:
            return bgr
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA))
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for call in self._calls:
            if call[0] == "card":
                _, rect, radius = call
                x0, y0, x1, y1 = rect
                # elevation: soft shadow below, then fill, then light inner stroke
                draw.rounded_rectangle((x0, y0 + 2, x1, y1 + 2), radius=radius,
                                       fill=(0, 0, 0, 64))
                draw.rounded_rectangle(
                    rect, radius=radius, fill=(*_rgb(SURFACE), 240),
                    outline=(255, 255, 255, 26), width=1,
                )
            elif call[0] == "stroke":
                _, rect, radius = call
                draw.rounded_rectangle(rect, radius=radius, fill=None,
                                       outline=(255, 255, 255, 26), width=1)
            elif call[0] == "line":
                _, (xa, ya, xb, yb), color, alpha_, width_ = call
                draw.line((xa, ya, xb, yb), fill=(*_rgb(color), alpha_), width=width_)
            elif call[0] == "swatch":
                _, (x, y), color, dashed, ring = call
                fill = (*_rgb(color), 255)
                segs = ((0, 6), (9, 15)) if ring and dashed else \
                       ((0, 6), (9, 15), (18, 24)) if dashed else ((0, 24),)
                if ring and not dashed:
                    segs = ((0, 17),)
                for sx, ex in segs:
                    draw.line((x + sx, y, x + ex, y), fill=fill, width=3)
                if ring:
                    draw.ellipse((x + 18, y - 3, x + 24, y + 3), outline=fill, width=2)
            else:
                _, (x, y), text, size, color, bold, anchor = call
                fill = (*_rgb(color), 255)
                # bold via a 1px same-color stroke — face-index bold in .ttc
                # files silently falls back to Regular on some systems
                draw.text((x, y), text, font=_font(size, bold), fill=fill,
                          anchor=anchor, stroke_width=1 if bold else 0,
                          stroke_fill=fill if bold else None)
        out = Image.alpha_composite(img, overlay)
        return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGBA2BGR)


# ------------------------------------------------------------------ BEV ----


def _nice_step(span: float) -> float:
    """A pleasant grid step giving 4-6 major lines across `span`."""
    for step in (1, 2, 5, 10, 20, 25, 50, 100):
        if span / step <= 6:
            return float(step)
    return float(span / 5)


@dataclass(frozen=True)
class BevFrame:
    """Maps anchor-frame meters to (sub)pixel coordinates of the BEV panel."""

    size_px: tuple[int, int]                       # (width, height)
    forward_range: tuple[float, float] = (-FORWARD_BACK, FORWARD_DEFAULT)
    lateral_range: tuple[float, float] = (-LATERAL_LADDER[0], LATERAL_LADDER[0])
    # margins leave room for tick labels + axis titles
    margin_l: int = 46
    margin_r: int = 16
    margin_t: int = 34
    margin_b: int = 52

    @classmethod
    def fit(cls, layers: Sequence[TrajectoryLayer], size_px: tuple[int, int],
            boxes: Sequence["BoxLayer"] = (),
            zone: "ImpactZoneMark | None" = None) -> "BevFrame":
        """Smallest ladder frame containing every finite point — never clips,
        still discrete so similar windows share a frame. Agent boxes (their
        alive corners) and the impact zone count as points too."""
        lat = LATERAL_LADDER[0]
        fwd = FORWARD_DEFAULT
        pts = [l.xy[np.isfinite(l.xy).all(axis=1)] for l in layers]
        pts += [l.footprint_corners.reshape(-1, 2) for l in layers
                if l.footprint_corners is not None]
        pts += [b.corners[b.valid].reshape(-1, 2) for b in boxes]
        if zone is not None:
            pts.append(zone.polygon)
        pts = [p[np.isfinite(p).all(axis=1)] for p in pts]
        pts = [p for p in pts if len(p)]
        if pts:
            allp = np.concatenate(pts)
            max_lat = float(np.abs(allp[:, 1]).max())
            max_fwd = float(allp[:, 0].max())
            lat = next((s for s in LATERAL_LADDER if max_lat <= s * 0.95), LATERAL_LADDER[-1])
            fwd = next((s for s in FORWARD_LADDER if max_fwd <= s * 0.95), FORWARD_LADDER[-1])
        # keep the panel readable: a tall frame widens to at most MAX_ASPECT:1
        min_lat = (fwd + FORWARD_BACK) / MAX_ASPECT / 2.0
        lat = next((s for s in LATERAL_LADDER if s >= min(lat, LATERAL_LADDER[-1]) and s >= min_lat),
                   LATERAL_LADDER[-1])
        return cls(size_px=size_px, forward_range=(-FORWARD_BACK, fwd),
                   lateral_range=(-lat, lat))

    def plot_rect(self) -> tuple[int, int, int, int]:
        w, h = self.size_px
        return self.margin_l, self.margin_t, w - self.margin_r, h - self.margin_b

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        """(N,2) forward/right meters -> (N,2) float pixel coords.

        Forward is up (decreasing row), right is +x (increasing column).
        """
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        x0, y0, x1, y1 = self.plot_rect()
        f0, f1 = self.forward_range
        l0, l1 = self.lateral_range
        px = x0 + (xy[:, 1] - l0) / (l1 - l0) * (x1 - x0)
        py = y1 - (xy[:, 0] - f0) / (f1 - f0) * (y1 - y0)
        return np.stack([px, py], axis=1)


def _resample_arclength(pts: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Resample a polyline to ~uniform arc-length steps (pixels)."""
    seg = np.diff(pts, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    total = seglen.sum()
    if total <= 1e-6:
        return pts[:1]
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    s = np.arange(0.0, total + step / 2, step)
    return np.stack(
        [np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], axis=1
    )


def _dashed_polyline(img, pts, color, thickness, dash=7.0, gap=5.0, trim_end=0.0):
    """Arc-length dashing (uniform 1px resample) so the dash rhythm is even
    regardless of input point spacing; curves dash as evenly as straights."""
    if len(pts) < 2:
        return
    r = _resample_arclength(pts)
    total = float(len(r) - 1)
    if trim_end > 0:
        total = max(total - trim_end, 0.0)
    s = 0.0
    while s < total:
        e = min(s + dash, total)
        a, b = r[int(s)], r[int(e)]
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
                 color, thickness, cv2.LINE_AA)
        s = e + gap


def _draw_context(plot: np.ndarray, frame: BevFrame, off: np.ndarray,
                  context: "ContextGeometry") -> None:
    """Fill the map underlay: drivable area, then on-route lanes on top.

    Style is fixed here, not passed in (ADR-0001). Both are flat translucent
    fills under everything else, so the eye reads them as ground rather than as
    another series — a map that competes with the trajectories defeats the point.
    """
    for rings, color, alpha in ((context.drivable, CONTEXT_DRIVABLE, 0.30),
                                (context.route, CONTEXT_ROUTE, 0.22)):
        polys = [np.round(frame.to_px(r) - off).astype(np.int32)
                 for r in rings if len(r) >= 3]
        if not polys:
            continue
        overlay = plot.copy()
        cv2.fillPoly(overlay, polys, color, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, plot, 1.0 - alpha, 0.0, dst=plot)

def _nearest_idx(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))


def _draw_boxes(plot: np.ndarray, boxes: Sequence[BoxLayer], t: float,
                frame: BevFrame, off: np.ndarray) -> None:
    """Agent rectangles at time t: filled while the track is alive, a ghost
    outline at the nearest alive pose while it is not."""
    fills, ghosts = [], []
    for b in boxes:
        if not b.valid.any():
            continue
        # boxes exist only on their own timeline: during the camera lead-in
        # (t before the window) drawing the t=0 pose as alive would assert a
        # box the footage does not show yet — and a ghost would falsely read
        # as "track died", so outside the band the box is simply absent
        if not (b.times.min() - 0.2 <= t <= b.times.max() + 0.2):
            continue
        i = _nearest_idx(b.times, t)
        alive = bool(b.valid[i])
        if not alive:
            alive_idx = np.flatnonzero(b.valid)
            i = int(alive_idx[np.argmin(np.abs(b.times[alive_idx] - t))])
        corners = b.corners[i]
        if not np.isfinite(corners).all():
            continue
        pts = np.round(frame.to_px(corners) - off).astype(int).reshape(-1, 1, 2)
        (fills if alive else ghosts).append(pts)
    if fills:
        overlay = plot.copy()
        cv2.fillPoly(overlay, fills, AGENT_FILL, cv2.LINE_AA)
        cv2.addWeighted(overlay, AGENT_FILL_ALPHA, plot, 1 - AGENT_FILL_ALPHA,
                        0, dst=plot)
        for pts in fills:
            cv2.polylines(plot, [pts], True, AGENT_OUTLINE, 1, cv2.LINE_AA)
    for pts in ghosts:
        cv2.polylines(plot, [pts], True, AGENT_GHOST, 1, cv2.LINE_AA)


def _draw_zone(plot: np.ndarray, zone: ImpactZoneMark, t: float,
               frame: BevFrame, off: np.ndarray) -> None:
    """The labelled impact point: a small crosshair with a thin ring at the
    zone's centre, brighter while the clock is inside the accepted time band.
    Drawn as a marker, not an outline — the zone is where the recorded crash
    happened, not an obstacle, and an outline read as one (#206)."""
    if not np.isfinite(zone.polygon).all():
        return
    c = frame.to_px(zone.polygon.mean(axis=0))[0] - off
    cx, cy = int(round(c[0])), int(round(c[1]))
    color = VERDICT_COLORS["crash"]
    if not zone.active(t):
        color = tuple(int(v * 0.55) for v in color)
    r = 9
    cv2.circle(plot, (cx, cy), r, color, 1, lineType=cv2.LINE_AA)
    cv2.circle(plot, (cx, cy), 2, color, -1, lineType=cv2.LINE_AA)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(plot, (cx + dx * (r - 3), cy + dy * (r - 3)),
                 (cx + dx * (r + 4), cy + dy * (r + 4)), color, 1, lineType=cv2.LINE_AA)


def render_bev_panel(
    layers: Sequence[TrajectoryLayer],
    t: float,
    size_px: tuple[int, int],
    frame: BevFrame | None = None,
    context: "ContextGeometry | None" = None,
    boxes: Sequence[BoxLayer] = (),
    zone: ImpactZoneMark | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The BEV panel at time t.

    Returns (bgr, alpha) — alpha carries the rounded corners + translucency
    so the caller can composite over the camera or a solid background.

    ``context`` is the optional map underlay (ADR-0001 revision 2026-08-12). It
    does NOT take part in ``BevFrame.fit``: the frame is still fitted to the
    trajectories alone, so adding a map never changes how a window is framed and
    a video with one stays comparable to a video without. Polygons are clipped by
    the same plot sub-image as every other mark.
    """
    w, h = size_px
    if frame is None:
        frame = BevFrame.fit(layers, size_px, boxes=boxes, zone=zone)
    img = np.full((h, w, 3), PANEL_FILL, dtype=np.uint8)
    text = _TextPass()
    _draw_grid(img, frame, text)

    # All series ink is drawn on a sub-image view of the plot rect, so it is
    # hard-clipped — a trajectory can never run over ticks, titles, or edges.
    x0, y0, x1, y1 = frame.plot_rect()
    plot = img[y0:y1, x0:x1]
    off = np.array([x0, y0], dtype=np.float64)

    if context is not None:
        _draw_context(plot, frame, off, context)
    # area marks first, ink on top: agent boxes, then the impact zone
    _draw_boxes(plot, boxes, t, frame, off)
    if zone is not None:
        _draw_zone(plot, zone, t, frame, off)

    colors = assign_colors(layers)
    for layer, color in zip(layers, colors):
        finite = np.isfinite(layer.xy).all(axis=1) & np.isfinite(layer.times)
        if not finite.any():
            continue
        if not finite.all():
            fc = (layer.footprint_corners[finite]
                  if layer.footprint_corners is not None else None)
            layer = TrajectoryLayer(layer.name, layer.role, layer.xy[finite],
                                    layer.times[finite], layer.goal_conditioned,
                                    footprint_corners=fc, style=layer.style)
        pts = frame.to_px(layer.xy) - off
        dark = tuple(int(v * 0.7) for v in color)
        if layer.role == "past":
            if layer.style == "dashed":
                _dashed_polyline(plot, pts, color, 1, dash=5.0, gap=4.0)
            else:
                cv2.polylines(plot, [np.round(pts).astype(int).reshape(-1, 1, 2)], False,
                              color, 2, cv2.LINE_AA)
        else:
            # the terminal ring means "this endpoint was given, not earned":
            # GT wears it (its endpoint IS the goal), and so do goal-
            # conditioned predictions; unconditioned ones just end
            ring = layer.role == "gt" or layer.goal_conditioned
            # dash stops short of the terminal ring so they never collide
            _dashed_polyline(plot, pts, color, 2, trim_end=8.0 if ring else 0.0)
            end = np.round(pts[-1]).astype(int)
            # time markers: a dot each second, outlined so they read as beats;
            # dots within 12px of the terminal ring are suppressed
            for tm in np.arange(TIME_MARKER_EVERY_S, layer.times.max() + 1e-9,
                                TIME_MARKER_EVERY_S):
                idx = int(np.argmin(np.abs(layer.times - tm)))
                if ring and np.hypot(*(pts[idx] - pts[-1])) < 12:
                    continue
                c = tuple(np.round(pts[idx]).astype(int))
                cv2.circle(plot, c, 3, color, -1, cv2.LINE_AA)
                cv2.circle(plot, c, 3, dark, 1, cv2.LINE_AA)
            if ring:
                cv2.circle(plot, tuple(end), 5, PANEL_FILL, -1, cv2.LINE_AA)
                cv2.circle(plot, tuple(end), 5, color, 2, cv2.LINE_AA)

    # ego footprints at the current time, over the lines: the verdict is about
    # the rectangle's pose, so the centreline alone cannot explain a contact
    for layer, color in zip(layers, colors):
        if layer.footprint_corners is None:
            continue
        if not (layer.times.min() - 0.2 <= t <= layer.times.max() + 0.2):
            continue
        corners = layer.footprint_corners[_nearest_idx(layer.times, t)]
        if not np.isfinite(corners).all():
            continue
        pts = np.round(frame.to_px(corners) - off).astype(int).reshape(-1, 1, 2)
        cv2.polylines(plot, [pts], True, color, 2, cv2.LINE_AA)

    # ego chip at the origin, over the lines
    o = np.round(frame.to_px(np.zeros((1, 2)))[0] - off).astype(int)
    tri = np.array([[o[0], o[1] - 9], [o[0] - 7, o[1] + 6], [o[0] + 7, o[1] + 6]])
    cv2.polylines(plot, [tri.reshape(-1, 1, 2)], True, PANEL_FILL, 3, cv2.LINE_AA)
    cv2.fillPoly(plot, [tri], (255, 255, 255), cv2.LINE_AA)

    # current-time marker, one design for every layer: white ring, panel-fill
    # gap, layer-color core. Drawn last, on the full panel (only the lines are
    # clipped) with a center-in-bounds test, so the ring is never cut by the
    # plot edge.
    for layer, color in zip(layers, colors):
        if layer.times.min() - 0.2 <= t <= layer.times.max() + 0.2:
            idx = int(np.argmin(np.abs(layer.times - t)))
            p = frame.to_px(layer.xy[idx : idx + 1])[0]
            if np.isfinite(p).all() and x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                c = tuple(np.round(p).astype(int))
                cv2.circle(img, c, 8, PANEL_FILL, -1, cv2.LINE_AA)
                cv2.circle(img, c, 6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(img, c, 3, color, -1, cv2.LINE_AA)

    img = text.apply(img)

    # rounded-corner alpha mask
    alpha = np.zeros((h, w), dtype=np.uint8)
    r = RADIUS
    cv2.rectangle(alpha, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(alpha, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(alpha, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return img, alpha


def _draw_grid(img: np.ndarray, frame: BevFrame, text: _TextPass) -> None:
    x0, y0, x1, y1 = frame.plot_rect()
    f0, f1 = frame.forward_range
    l0, l1 = frame.lateral_range

    # major grid — recessive; the axis-minimum labels are suppressed so the
    # two axes never collide in the bottom-left corner
    fstep = _nice_step(f1 - f0)
    for fm in np.arange(np.ceil(f0 / fstep) * fstep, f1 + 1e-9, fstep):
        p = frame.to_px(np.array([[fm, l0]]))[0]
        y = int(round(p[1]))
        color = GRID_ZERO if abs(fm) < 1e-9 else GRID
        cv2.line(img, (x0, y), (x1, y), color, 1, cv2.LINE_AA)
        if fm > f0 + fstep * 0.5:
            text.text((x0 - 8, y), f"{fm + 0.0:.0f}".replace("-0", "0"), 12,
                      TEXT_MUTED, anchor="rm")
    lstep = _nice_step(l1 - l0)
    for lm in np.arange(np.ceil(l0 / lstep) * lstep, l1 + 1e-9, lstep):
        p = frame.to_px(np.array([[f0, lm]]))[0]
        x = int(round(p[0]))
        color = GRID_ZERO if abs(lm) < 1e-9 else GRID
        cv2.line(img, (x, y0), (x, y1), color, 1, cv2.LINE_AA)
        if lm > l0 + lstep * 0.5:
            label = "0" if abs(lm) < 1e-9 else f"{lm:+.0f}"
            text.text((x, y1 + 6), label, 12, TEXT_MUTED, anchor="ma")

    # frame border above grid, one step brighter than the zero lines
    cv2.rectangle(img, (x0, y0), (x1, y1), GRID_BORDER, 1)

    # axis titles: both left-aligned to the plot, muted — they read as units
    text.text((x0, y0 - 21), "forward (m)", 12, TEXT_MUTED)
    text.text((x0, y1 + 26), "lateral (m, right +)", 12, TEXT_MUTED)

    # light inner stroke so the panel silhouette holds over dark footage
    w, h = frame.size_px
    text.stroke((0, 0, w - 1, h - 1))


# ------------------------------------------------------------- compose -----


def compose_frame(
    t: float,
    camera_bgr: np.ndarray,
    layers: Sequence[TrajectoryLayer],
    meta: RenderMeta,
    bev_frame: BevFrame | None = None,
    context: ContextGeometry | None = None,
    boxes: Sequence[BoxLayer] = (),
    zone: ImpactZoneMark | None = None,
    verdicts: Sequence[VerdictRow] = (),
    hold: bool = False,
    camera_text: str | None = None,
) -> np.ndarray:
    """One canonical video frame at time t: camera and a square BEV panel
    side by side (the frozen layout). Camera stays clean (ADR-0001); all
    geometry — including agent boxes and the impact zone — lives in the BEV
    panel; verdicts get a card of their own. ``hold`` marks the dwell on the
    anchor frame (#203): the banner names it as the model's last frame.
    ``camera_text`` (#245), when given, is a short line drawn on a card at the
    TOP-RIGHT of the CAMERA panel only, inside the phase border — the banner
    sits top-left, the identity chip top-right of the whole CANVAS (over the
    BEV side, a different x than the camera panel's own right edge, so the
    two never collide), and a verdict card, when present, sits bottom-left;
    camera_text claims the one corner none of those do. Sized a step above
    the legend text (the banner clock's own size) so it reads at a glance —
    a bottom-left card was found to sit under a video player's on-screen
    controls in practice. It exists so a caller whose camera frames carry a
    per-frame number (e.g. a risk score for that render) can show it without
    a new panel type; the caller decides the text per frame, this only draws
    it."""
    cam = camera_bgr
    ch = cam.shape[0]
    bev, _ = render_bev_panel(layers, t, (ch, ch), frame=bev_frame,
                              context=context, boxes=boxes, zone=zone)
    canvas = np.concatenate([cam, bev], axis=1)
    _draw_phase_border(canvas, cam.shape[1], t, hold=hold)

    text = _TextPass()
    _draw_banner(text, canvas.shape[1], t, layers, meta, has_boxes=bool(boxes),
                 hold=hold)
    if verdicts:
        _draw_verdicts(text, canvas.shape[0], verdicts)
    if camera_text:
        _draw_camera_text(text, cam.shape[1], camera_text)
    return text.apply(canvas)


def _draw_camera_text(text: _TextPass, cam_width: int, s: str) -> None:
    """The camera-panel overlay card (#245): top-right of the CAMERA panel
    (``cam_width``, not the full canvas), a single line. Sized at 17px, the
    banner clock's own size ("t = +x.x s") — a step above the 14px legend
    text — so a per-frame number reads at a glance."""
    size = 17
    tw, th = text.measure(s, size, bold=True)
    card_w = 16 + tw + 16
    card_h = th + 22
    x1 = cam_width - MARGIN
    x0 = x1 - card_w
    y0 = MARGIN
    text.card((x0, y0, x1, y0 + card_h))
    text.text((x0 + 16, y0 + card_h // 2), s, size, TEXT_PRIMARY, bold=True,
              anchor="lm")


def _draw_phase_border(canvas: np.ndarray, cam_width: int, t: float,
                       hold: bool = False) -> None:
    """A frame around the camera panel in the phase colour — blue while the
    footage is the model's input, orange once it is the future the model had
    to predict (#203). It sits on the panel's edge, never over the footage, so
    the clean-camera rule (ADR-0001) holds; the banner word alone was too easy
    to miss on the phase cut. The held anchor frame is still input, so it
    keeps the blue."""
    color = BANNER_PAST if hold or phase_for(t) == "input" else BANNER_GT
    h = canvas.shape[0]
    # the stroke is centred on the rectangle, so inset by half of it: the
    # border then stays inside the camera panel and off the BEV's first columns
    i = BORDER_PX // 2
    cv2.rectangle(canvas, (i, i), (cam_width - 1 - i, h - 1 - i), color, BORDER_PX)


def _draw_verdicts(text: _TextPass, height: int,
                   verdicts: Sequence[VerdictRow]) -> None:
    """The verdict card, bottom-left: one row per scored plan — the verdict
    word, first-contact time, and the min box distance over the horizon."""
    rows = []
    for v in verdicts:
        word = v.verdict.upper()
        detail = v.detail()
        rows.append((v.name, word, VERDICT_COLORS.get(v.verdict, TEXT_PRIMARY),
                     detail))
    name_w = max(text.measure(r[0], 14)[0] for r in rows)
    word_w = max(text.measure(r[1], 14, bold=True)[0] for r in rows)
    detail_w = max(text.measure(r[3], 13)[0] for r in rows)
    card_w = 16 + name_w + 14 + word_w + 14 + detail_w + 16
    card_h = 40 + 22 * len(rows)
    x0 = MARGIN
    y0 = height - MARGIN - card_h
    text.card((x0, y0, x0 + card_w, y0 + card_h))
    text.text((x0 + 16, y0 + 14), "CRASH CHECK", 12, TEXT_MUTED, bold=True)
    y = y0 + 40 + 11 - 22   # first row center
    for name, word, color, detail in rows:
        y += 22
        text.text((x0 + 16, y), name, 14, TEXT_SECONDARY, anchor="lm")
        text.text((x0 + 16 + name_w + 14, y), word, 14, color, bold=True,
                  anchor="lm")
        text.text((x0 + 16 + name_w + 14 + word_w + 14, y), detail, 13,
                  TEXT_MUTED, anchor="lm")


def _draw_banner(text: _TextPass, width: int, t: float,
                 layers: Sequence[TrajectoryLayer], meta: RenderMeta,
                 has_boxes: bool = False, hold: bool = False) -> None:
    # one card carries the phase, clock, and legend so it stays readable over
    # sky; fixed width so the card does not jitter on the phase cut
    phase = phase_for(t)
    if hold:
        word, hcolor = "ANCHOR", BANNER_PAST
        sub = "last frame the model saw — its knowledge ends here"
    elif phase == "input":
        word, sub, hcolor = "INPUT", "what the model sees", BANNER_PAST
    else:
        preds = [l for l in layers if l.role == "prediction"]
        has_gt = any(l.role == "gt" for l in layers)
        word, hcolor = "PREDICT", BANNER_GT
        # A model-vs-model cut drops the GT layer, and the subtitle has to
        # follow it: claiming "ground truth" on a panel that draws none is the
        # kind of caption that outlives the render.
        sub = ("ground truth + predictions" if preds and has_gt
               else "predictions" if preds else "ground truth")
    clock = f"t = {t:+.1f} s"

    rows = [
        (lc, layer.role != "past", layer.role == "gt" or layer.goal_conditioned,
         layer.name + {"past": " (input)", "gt": " (ground truth)", "prediction": ""}[layer.role])
        for layer, lc in zip(layers, assign_colors(layers))
    ]
    if has_boxes:
        rows.append((AGENT_OUTLINE, False, False, "tracked agents (reconstruction)"))
    row_w = max((text.measure(r[3], 14)[0] for r in rows), default=0) + 40
    # the hold subtitle is the longest header line; size for it in every
    # phase so the card does not jitter on the cut
    hold_w = text.measure("last frame the model saw — its knowledge ends here",
                          13)[0] + 32
    card_w = max(340, row_w + 64, hold_w)
    x0, y0 = MARGIN, MARGIN
    card_h = 92 + 22 * len(rows)
    text.card((x0, y0, x0 + card_w, y0 + card_h))
    # phase word and clock share one baseline
    text.text((x0 + 16, y0 + 38), word, 24, hcolor, bold=True, anchor="ls")
    text.text((x0 + card_w - 16, y0 + 38), clock, 17, TEXT_PRIMARY, anchor="rs")
    text.text((x0 + 16, y0 + 46), sub, 13, TEXT_MUTED)
    # divider separates header from legend
    text.line((x0 + 16, y0 + 70, x0 + card_w - 16, y0 + 70), (255, 255, 255))
    y = y0 + 86
    for lc, dashed, ring, label in rows:
        text.swatch((x0 + 16, y), lc, dashed, ring)
        text.text((x0 + 52, y), label, 14, TEXT_SECONDARY, anchor="lm")
        y += 22

    # identity chip, top-right
    label = meta.label()
    lw, _ = text.measure(label, 13)
    text.card((width - MARGIN - lw - 28, MARGIN, width - MARGIN, MARGIN + 28))
    text.text((width - MARGIN - 14, MARGIN + 14), label, 13, TEXT_MUTED, anchor="rm")


# -------------------------------------------------------------- render -----


def render_canonical(
    frames: Iterable[tuple[float, np.ndarray]],
    layers: Sequence[TrajectoryLayer],
    meta: RenderMeta,
    out_path: str | Path,
    context: ContextGeometry | None = None,
    boxes: Sequence[BoxLayer] = (),
    zone: ImpactZoneMark | None = None,
    verdicts: Sequence[VerdictRow] = (),
    dwell_s: float = 0.0,
    fit_boxes: Sequence[BoxLayer] | None = None,
    fit_layers: Sequence[TrajectoryLayer] | None = None,
    camera_text_at: Callable[[float], str | None] | None = None,
) -> Path:
    """Render the canonical video.

    ``fit_boxes`` (default: ``boxes``) and ``fit_layers`` (default: ``layers``)
    are what the BEV frame must contain; the rest still draw, clipped at the
    panel edge. The crash render
    passes only the boxes near the impact so a parked car 40 m away does not
    zoom the plans into a corner (#206).

    ``frames`` yields (t_rel_anchor_seconds, BGR image) in time order —
    typically the window's own frames, past through future. ``dwell_s`` > 0
    holds the anchor frame (the one nearest t = 0) for that long before the
    future plays, banner reading ANCHOR (#203); the held frames are extra, so
    the clock still advances one step per source frame afterwards. The held
    frame is the first with t >= 0 (on the canonical 10 Hz grid that is the
    anchor frame); a stream that never reaches t = 0 gets no hold.

    ``camera_text_at`` (#245), when given, is called with each frame's own
    ``t`` and its return value (or ``None`` to draw nothing that frame) is
    drawn on the camera panel via :func:`compose_frame`'s ``camera_text`` —
    the general hook a per-frame camera-panel number (e.g. a risk score)
    needs, without a new panel type.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None
    bev_frame: BevFrame | None = None
    n_hold = int(round(dwell_s * FPS))
    held = False
    try:
        for t, cam in frames:
            if bev_frame is None:
                ch = cam.shape[0]
                bev_frame = BevFrame.fit(layers if fit_layers is None else fit_layers,
                                         (ch, ch), zone=zone,
                                         boxes=boxes if fit_boxes is None else fit_boxes)
            ctext = camera_text_at(t) if camera_text_at is not None else None
            frame = compose_frame(t, cam, layers, meta, bev_frame=bev_frame,
                                  boxes=boxes, zone=zone, verdicts=verdicts,
                                  context=context, camera_text=ctext)
            if n_hold and not held and t >= -1e-6:
                held = True
                hold_frame = compose_frame(t, cam, layers, meta, bev_frame=bev_frame,
                                           boxes=boxes, zone=zone,
                                           verdicts=verdicts, hold=True,
                                           context=context, camera_text=ctext)
                frames_out = [hold_frame] * n_hold + [frame]
            else:
                frames_out = [frame]
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(out_path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (w, h)
                )
                if not writer.isOpened():
                    writer = cv2.VideoWriter(
                        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h)
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"no usable mp4 codec (avc1/mp4v) for {out_path}")
            for f in frames_out:
                writer.write(f)
        if writer is None:
            raise ValueError("no frames supplied")
    finally:
        if writer is not None:
            writer.release()
    return out_path
