"""tier3 reconstruction exports -> crash-bench window geometry (#192, spec #189).

The reconstruction pipeline already minted what an open-loop collision check
needs: ``undistorted/tier3_export_smoothed.json`` per clip carries the ego
trajectory and Kalman-smoothed tracked 3D agent boxes, all in one local ENU
frame with per-class dimensions and timestamps. This module turns that payload
into the *window planning frame* the bench scores in — the frame a model's
prediction lives in.

Conventions, all verified against real payloads:

- ``timestamp_sec`` has **two time bases across the corpus** and the payload
  does not say which one it is using. Most clips are event-relative (t = 0 is
  ``ev_time``); others are video-relative (t = 0 is the first video frame, so
  the series runs 0 .. clip length). Reading a video-relative clip as
  event-relative silently anchors the window in the wrong place, so the base is
  detected per clip from the frame indices in ``image_ref`` —
  :func:`detect_time_base` and :meth:`Tier3Clip.anchor_time` — and never
  assumed. The observed marker is a payload whose ``video_id`` is the literal
  string ``"undistorted"`` (an older pipeline version writing the parent
  directory name), but the detection does not rely on that.
- ``heading_deg`` / ``heading_deg_smoothed`` are **compass** degrees (0 = north,
  clockwise). :func:`compass_to_enu_yaw` converts to the maths convention
  (0 = +x = east, counter-clockwise) the rest of the repo uses.
- Positions and headings come from the ``_smoothed`` variants where present and
  fall back to the raw fields; the smoothed fields are what the pipeline
  publishes as its product.
- The window frame matches ``core.data.representations`` representation B and
  the manifest window frame: origin at the anchor pose, **x forward, y left**.

Ego and agent samples arrive at ~30 Hz over each track's own lifetime; the
window resamples both onto a 10 Hz grid and carries a per-timestep validity
mask rather than extrapolating a box past the end of its track.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# Scoring grid. 10 Hz matches the manifest's future cadence (64 steps @ 0.1 s).
DT = 0.1
HORIZON_S = 4.0

# Fallback agent footprint when neither the track nor the class table has one.
DEFAULT_AGENT_LENGTH_M = 4.5
DEFAULT_AGENT_WIDTH_M = 1.8

# Ego samples further apart than this count as a gap: real clips carry
# multi-second frame drops, and a window straddling one is not trustworthy.
GAP_TOLERANCE_S = 0.2

# Where video frame 0 sits in the label's clip-seconds base. Nominally 0, but
# the corpus carries a systematic offset of up to ~2 s on some clips — the same
# offset the render convention records as `anchor_time_s - 1.9` into the source
# video. A candidate time base is accepted only if it puts frame 0 in this
# range; anything else is refused rather than guessed at.
VIDEO_START_RANGE_S = (-0.6, 2.6)

TIME_BASE_EVENT = "event"      # timestamp_sec = 0 at ev_time
TIME_BASE_VIDEO = "video"      # timestamp_sec = 0 at the first video frame
ANCHOR_BASE_CLIP = "clip"      # anchor on the label table's clock (ev_time's)
ANCHOR_BASE_VIDEO = "video"    # anchor in source-video seconds (V3 manifest: w + 1.9)

_FRAME_RE = re.compile(r"frame_(\d+)_")


class Tier3Error(Exception):
    """Malformed or unusable tier3 payload."""


class Tier3CoverageError(Tier3Error):
    """The requested window is not covered by the clip's ego trajectory."""


class Tier3TimeBaseError(Tier3Error):
    """The payload's time base matches neither candidate — anchoring a window in
    it would be a guess."""


# ---------------------------------------------------------------------------
# time bases and headings
# ---------------------------------------------------------------------------

def clip_to_tier3(t_clip: float, ev_time: float) -> float:
    """Clip seconds (outcome-label ``anchor`` base) -> tier3 ``timestamp_sec``."""
    return float(t_clip) - float(ev_time)


def tier3_to_clip(t_tier3: float, ev_time: float) -> float:
    """tier3 ``timestamp_sec`` -> clip seconds."""
    return float(t_tier3) + float(ev_time)


def compass_to_enu_yaw(heading_deg: float | np.ndarray) -> np.ndarray | float:
    """Compass degrees (0 = north, clockwise) -> ENU yaw in radians (0 = east,
    counter-clockwise)."""
    return np.radians(90.0 - np.asarray(heading_deg, dtype=float))


def _interp_angle(t: np.ndarray, tp: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Interpolate an angle series the short way round the circle."""
    cos = np.interp(t, tp, np.cos(yaw))
    sin = np.interp(t, tp, np.sin(yaw))
    return np.arctan2(sin, cos)


def frame_index(image_ref: str) -> int | None:
    """Video frame number out of an ``image_ref`` like
    ``frame_0324_1738076283600.jpg``."""
    m = _FRAME_RE.search(image_ref or "")
    return int(m.group(1)) if m else None


def frame_zero_time(frames: np.ndarray, t: np.ndarray) -> float:
    """``timestamp_sec`` of video frame 0, from a least-squares fit of timestamp
    against frame index. Robust to the multi-second frame gaps real clips carry,
    which a first-sample-only reading is not."""
    if len(frames) < 2:
        return float(t[0])
    slope, intercept = np.polyfit(frames.astype(float), t.astype(float), 1)
    return float(intercept)


def detect_time_base(frame0_t: float, ev_time: float | None,
                     video_start_range_s: tuple[float, float] = VIDEO_START_RANGE_S
                     ) -> str:
    """Which base a payload's ``timestamp_sec`` is expressed in.

    Each candidate base implies a clip-seconds position for video frame 0:
    ``frame0_t`` itself under the video-relative base, ``frame0_t + ev_time``
    under the event-relative one. Exactly one of those normally lands in the
    plausible video-start range; that base wins. Neither landing there, or both,
    means the clip is refused — a window anchored in the wrong base is wrong
    everywhere downstream and silently so. ("Both" needs an ``ev_time`` inside
    the range itself, which no candidate window has, since anchors start at
    1.9 s.)
    """
    if ev_time is None:
        raise Tier3TimeBaseError(
            "cannot detect the time base without the clip's ev_time")
    lo, hi = video_start_range_s
    as_video = float(frame0_t)
    as_event = float(frame0_t) + float(ev_time)
    video_ok = lo <= as_video <= hi
    event_ok = lo <= as_event <= hi
    if video_ok and not event_ok:
        return TIME_BASE_VIDEO
    if event_ok and not video_ok:
        return TIME_BASE_EVENT
    raise Tier3TimeBaseError(
        f"video frame 0 lands at timestamp_sec {frame0_t:.2f} with ev_time "
        f"{float(ev_time):.2f}, putting the video start at {as_video:.2f} s "
        f"(video base) or {as_event:.2f} s (event base); "
        + ("both are" if video_ok else "neither is")
        + f" a plausible video start ({lo} .. {hi} s), so the base is "
        "ambiguous")


# ---------------------------------------------------------------------------
# parsed payload
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Dims:
    length: float
    width: float
    height: float = 1.5


@dataclass(frozen=True)
class AgentTrack:
    """One tracked agent over its own lifetime, in the clip's ENU frame."""
    track_id: int
    class_label: str
    length: float
    width: float
    t: np.ndarray            # (M,) tier3 seconds, ascending
    xy: np.ndarray           # (M, 2) ENU east/north
    yaw: np.ndarray          # (M,) radians, ENU maths convention


@dataclass(frozen=True)
class AgentWindowTrack:
    """One agent resampled onto a window's 10 Hz grid, in the window frame."""
    track_id: int
    class_label: str
    length: float
    width: float
    xy: np.ndarray           # (T, 2) window frame, x forward / y left
    yaw: np.ndarray          # (T,) radians relative to the anchor heading
    valid: np.ndarray        # (T,) bool — the track was alive at this timestep
    # (T,) bool — this step is *inferred*, not observed: the track had already
    # died and the box was carried forward (:func:`extrapolate_dying_tracks`).
    # None on every window built from a reconstruction, which is the point: a
    # verdict resting on inferred steps has to be able to say so.
    inferred: np.ndarray | None = None

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def n_inferred(self) -> int:
        return 0 if self.inferred is None else int(self.inferred.sum())


@dataclass(frozen=True)
class CrashWindow:
    """A frozen scoring window: recorded ego path plus agent boxes, all in the
    window planning frame."""
    uuid: str
    anchor_t: float          # tier3 seconds of the anchor
    t: np.ndarray            # (T,) seconds since the anchor, 0 .. horizon
    ego_xy: np.ndarray       # (T, 2) recorded ego path, window frame
    ego_yaw: np.ndarray      # (T,) recorded ego heading, window frame
    agents: list[AgentWindowTrack]
    origin_enu: np.ndarray   # (2,) anchor position in ENU
    anchor_yaw_enu: float    # anchor heading in ENU radians
    max_gap_s: float         # worst ego sampling gap inside the window
    window_idx: int | None = None
    ev_time: float | None = None      # the event, in clip seconds (provenance)
    event_t: float | None = None      # the event, in seconds after the anchor
    time_base: str | None = None      # which payload base the window came from

    @property
    def dt(self) -> float:
        """Grid spacing in seconds."""
        return float(self.t[1] - self.t[0]) if len(self.t) > 1 else DT

    @property
    def horizon_s(self) -> float:
        return float(self.t[-1])

    @property
    def tier3_t(self) -> np.ndarray:
        """The window grid expressed in tier3 seconds."""
        return self.t + self.anchor_t

    def to_window_frame(self, xy_enu: np.ndarray) -> np.ndarray:
        """ENU xy -> window frame (x forward, y left)."""
        c, s = math.cos(-self.anchor_yaw_enu), math.sin(-self.anchor_yaw_enu)
        R = np.array([[c, -s], [s, c]])
        return (np.asarray(xy_enu, dtype=float) - self.origin_enu) @ R.T


@dataclass(frozen=True)
class Tier3Clip:
    """A parsed ``tier3_export_smoothed.json``."""
    video_id: str
    ego_dims: Dims
    ego_t: np.ndarray        # (N,) tier3 seconds, ascending
    ego_xy: np.ndarray       # (N, 2) ENU
    ego_yaw: np.ndarray      # (N,) radians, ENU
    tracks: list[AgentTrack] = field(default_factory=list)
    quality_summary: dict[str, Any] = field(default_factory=dict)
    frame0_t: float = 0.0    # timestamp_sec of video frame 0

    # -- time base -------------------------------------------------------
    def time_base(self, ev_time: float | None,
                  video_start_range_s: tuple[float, float] = VIDEO_START_RANGE_S
                  ) -> str:
        return detect_time_base(self.frame0_t, ev_time, video_start_range_s)

    def anchor_time(self, anchor: float, ev_time: float,
                    video_start_range_s: tuple[float, float] = VIDEO_START_RANGE_S,
                    base: str | None = None,
                    anchor_base: str = ANCHOR_BASE_CLIP) -> float:
        """The window anchor expressed in this payload's own ``timestamp_sec``.

        ``anchor_base`` says which clock ``anchor`` is on. ``"clip"`` is the
        label table's clock (the one ``ev_time`` is on). ``"video"`` is the
        source video's: the V3 manifest's anchor is ``window_idx + 1.9`` s
        *of video*, which is where a model's input window ends, and the video
        starts up to ~2 s into clip time. Staging a model-facing window with
        the video-time anchor read as clip time misplaces it by that offset
        (found in #199 through the manifest-GT bridge check). Video seconds
        map onto the payload through ``frame0_t`` in either time base.
        Pass ``base`` to reuse an already-resolved time base."""
        if anchor_base == ANCHOR_BASE_VIDEO:
            return float(self.frame0_t) + float(anchor)
        if anchor_base != ANCHOR_BASE_CLIP:
            raise ValueError(f"anchor_base {anchor_base!r}; use 'clip' | 'video'")
        base = base or self.time_base(ev_time, video_start_range_s)
        return float(anchor) if base == TIME_BASE_VIDEO else clip_to_tier3(anchor, ev_time)

    def event_time(self, ev_time: float,
                   video_start_range_s: tuple[float, float] = VIDEO_START_RANGE_S,
                   base: str | None = None) -> float:
        """``ev_time`` expressed in this payload's own ``timestamp_sec``."""
        base = base or self.time_base(ev_time, video_start_range_s)
        return float(ev_time) if base == TIME_BASE_VIDEO else 0.0

    # -- ego -------------------------------------------------------------
    def ego_pose_at(self, t: float) -> tuple[np.ndarray, float]:
        """Linearly interpolated (xy, yaw) at tier3 time ``t``."""
        xy = np.array([np.interp(t, self.ego_t, self.ego_xy[:, 0]),
                       np.interp(t, self.ego_t, self.ego_xy[:, 1])])
        yaw = float(_interp_angle(np.array([t]), self.ego_t, self.ego_yaw)[0])
        return xy, yaw

    def covers(self, t0: float, horizon_s: float) -> bool:
        return bool(self.ego_t[0] <= t0 and self.ego_t[-1] >= t0 + horizon_s)

    def max_gap_s(self, t0: float, horizon_s: float) -> float:
        """Worst gap between consecutive ego samples touching [t0, t0+horizon]."""
        t1 = t0 + horizon_s
        d = np.diff(self.ego_t)
        if d.size == 0:
            return 0.0
        # a gap counts if the interval it spans overlaps the window
        starts, ends = self.ego_t[:-1], self.ego_t[1:]
        touching = (ends >= t0) & (starts <= t1)
        return float(d[touching].max()) if touching.any() else 0.0

    # -- windows ---------------------------------------------------------
    def window_at(self, anchor_t: float, horizon_s: float = HORIZON_S,
                  dt: float = DT, uuid: str | None = None,
                  window_idx: int | None = None,
                  ev_time: float | None = None,
                  event_t: float | None = None,
                  time_base: str | None = None) -> CrashWindow:
        """Freeze the scoring window whose anchor sits at ``anchor_t`` in this
        payload's own ``timestamp_sec``.

        ``event_t`` is where the recorded crash falls, in seconds after the
        anchor. Prefer :meth:`window_for`, which derives both from the label's
        clip-seconds ``anchor``/``ev_time`` and the detected time base — the
        event's offset cannot be inferred from ``anchor_t`` alone, because that
        holds only for event-relative payloads.
        """
        if not self.covers(anchor_t, horizon_s):
            raise Tier3CoverageError(
                f"{self.video_id}: ego trajectory spans "
                f"[{self.ego_t[0]:.2f}, {self.ego_t[-1]:.2f}] s, which does not "
                f"cover the window [{anchor_t:.2f}, {anchor_t + horizon_s:.2f}] s")

        n = int(round(horizon_s / dt)) + 1
        t = np.arange(n) * dt
        tier3_t = t + anchor_t

        origin, anchor_yaw = self.ego_pose_at(anchor_t)
        c, s = math.cos(-anchor_yaw), math.sin(-anchor_yaw)
        R = np.array([[c, -s], [s, c]])

        ego_enu = np.stack([np.interp(tier3_t, self.ego_t, self.ego_xy[:, 0]),
                            np.interp(tier3_t, self.ego_t, self.ego_xy[:, 1])], axis=1)
        ego_xy = (ego_enu - origin) @ R.T
        ego_yaw = _interp_angle(tier3_t, self.ego_t, self.ego_yaw) - anchor_yaw
        ego_yaw = np.arctan2(np.sin(ego_yaw), np.cos(ego_yaw))

        agents: list[AgentWindowTrack] = []
        for tr in self.tracks:
            valid = (tier3_t >= tr.t[0]) & (tier3_t <= tr.t[-1])
            if not valid.any():
                continue
            enu = np.stack([np.interp(tier3_t, tr.t, tr.xy[:, 0]),
                            np.interp(tier3_t, tr.t, tr.xy[:, 1])], axis=1)
            yaw = _interp_angle(tier3_t, tr.t, tr.yaw) - anchor_yaw
            agents.append(AgentWindowTrack(
                track_id=tr.track_id,
                class_label=tr.class_label,
                length=tr.length,
                width=tr.width,
                xy=(enu - origin) @ R.T,
                yaw=np.arctan2(np.sin(yaw), np.cos(yaw)),
                valid=valid,
            ))

        return CrashWindow(
            uuid=uuid or self.video_id,
            anchor_t=float(anchor_t),
            t=t,
            ego_xy=ego_xy,
            ego_yaw=ego_yaw,
            agents=agents,
            origin_enu=origin,
            anchor_yaw_enu=float(anchor_yaw),
            max_gap_s=self.max_gap_s(anchor_t, horizon_s),
            window_idx=window_idx,
            ev_time=ev_time,
            event_t=event_t,
            time_base=time_base,
        )


    def window_for(self, anchor: float, ev_time: float,
                   horizon_s: float = HORIZON_S, dt: float = DT,
                   uuid: str | None = None, window_idx: int | None = None,
                   video_start_range_s: tuple[float, float] = VIDEO_START_RANGE_S,
                   anchor_base: str = ANCHOR_BASE_CLIP,
                   ) -> CrashWindow:
        """Freeze the window a label row describes: ``ev_time`` in clip seconds
        and ``anchor`` on ``anchor_base``'s clock (see :meth:`anchor_time`),
        both translated through this payload's detected time base."""
        base = self.time_base(ev_time, video_start_range_s)
        anchor_t = self.anchor_time(anchor, ev_time, base=base,
                                    anchor_base=anchor_base)
        event_t = self.event_time(ev_time, base=base) - anchor_t
        return self.window_at(anchor_t, horizon_s=horizon_s, dt=dt, uuid=uuid,
                              window_idx=window_idx, ev_time=ev_time,
                              event_t=event_t, time_base=base)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------

def _pos(d: dict, key: str = "position_enu") -> list[float] | None:
    p = d.get(f"{key}_smoothed") or d.get(key)
    if p is None or len(p) < 2:
        return None
    return p


def _yaw(d: dict) -> float | None:
    h = d.get("heading_deg_smoothed")
    if h is None:
        h = d.get("heading_deg")
    return None if h is None else float(compass_to_enu_yaw(h))


def _samples(entries: Iterable[dict], with_frames: bool = False):
    """(t, xy, yaw[, frames]) from a detection / ego-trajectory list, sorted,
    unusable samples dropped."""
    t, xy, yaw, frames = [], [], [], []
    for e in entries:
        ts, p, y = e.get("timestamp_sec"), _pos(e), _yaw(e)
        if ts is None or p is None or y is None:
            continue
        t.append(float(ts))
        xy.append([float(p[0]), float(p[1])])
        yaw.append(y)
        frames.append(frame_index(e.get("image_ref", "")))
    if not t:
        empty = (np.empty(0), np.empty((0, 2)), np.empty(0))
        return (*empty, np.empty(0)) if with_frames else empty
    order = np.argsort(t, kind="stable")
    out = (np.asarray(t)[order], np.asarray(xy)[order], np.asarray(yaw)[order])
    if not with_frames:
        return out
    fr = np.array([-1 if f is None else f for f in frames])[order]
    return (*out, fr)


def _dims(track: dict, class_dims: dict[str, Any]) -> tuple[float, float]:
    d = track.get("dimensions") or class_dims.get(track.get("class_label", "")) or {}
    return (float(d.get("length", DEFAULT_AGENT_LENGTH_M)),
            float(d.get("width", DEFAULT_AGENT_WIDTH_M)))


def parse_tier3(source: str | Path | dict, uuid: str | None = None) -> Tier3Clip:
    """Parse a ``tier3_export_smoothed.json`` path or already-loaded payload.

    ``uuid`` supplies the clip id for payloads whose ``video_id`` field holds a
    directory name rather than the clip's uuid.
    """
    if isinstance(source, (str, Path)):
        with open(source) as fh:
            payload = json.load(fh)
    else:
        payload = source

    coordsys = (payload.get("coordsys") or {}).get("name", "enu")
    if coordsys != "enu":
        raise Tier3Error(f"unexpected coordinate system {coordsys!r}; expected 'enu'")

    ego = payload.get("ego_vehicle") or {}
    ego_t, ego_xy, ego_yaw, ego_frames = _samples(ego.get("trajectory") or [],
                                                  with_frames=True)
    if ego_t.size < 2:
        raise Tier3Error("ego trajectory has fewer than two usable samples")
    known = ego_frames >= 0
    if not known.any():
        raise Tier3Error(
            "no parseable frame index in image_ref, so the payload's time base "
            "cannot be established")
    frame0_t = frame_zero_time(ego_frames[known], ego_t[known])

    ed = ego.get("dimensions") or {}
    ego_dims = Dims(length=float(ed.get("length", DEFAULT_AGENT_LENGTH_M)),
                    width=float(ed.get("width", DEFAULT_AGENT_WIDTH_M)),
                    height=float(ed.get("height", 1.5)))

    class_dims = payload.get("class_dimensions") or {}
    tracks: list[AgentTrack] = []
    for tr in payload.get("tracks") or []:
        t, xy, yaw = _samples(tr.get("detections") or [])
        if t.size == 0:
            continue
        length, width = _dims(tr, class_dims)
        tracks.append(AgentTrack(
            track_id=int(tr.get("track_id", -1)),
            class_label=str(tr.get("class_label", "unknown")),
            length=length, width=width, t=t, xy=xy, yaw=yaw))

    video_id = str(payload.get("video_id") or "")
    # older payloads write the parent directory name instead of the clip id
    if video_id in ("", "undistorted", "distorted"):
        video_id = str(uuid or "unknown")

    return Tier3Clip(
        video_id=video_id,
        ego_dims=ego_dims,
        ego_t=ego_t, ego_xy=ego_xy, ego_yaw=ego_yaw,
        tracks=tracks,
        quality_summary=payload.get("quality_summary") or {},
        frame0_t=frame0_t,
    )


# ---------------------------------------------------------------------------
# staging: frozen windows on disk
# ---------------------------------------------------------------------------
# A staged window is a few kB; the tier3 payload it came from is ~6 MB. Freezing
# the window once means thresholds can be re-tuned, and the self-test re-run,
# without pulling ~3 GB back out of S3.

WINDOW_FORMAT = 1


def window_tag(window_idx) -> str:
    """Filename tag for a window. Mined windows are whole numbers and keep the
    ``w05`` form the roster and renders already use; a sub-grid anchor between
    them gets ``w14p5`` so the two can never collide on disk.

    The fraction is encoded to milli-window precision and trimmed, so ``16.5``
    stays ``w16p5`` while ``16.05`` becomes ``w16p05`` — a single decimal digit
    would collide these two, and ``--anchor-step`` takes an arbitrary float.

    Lives here because it names the files ``save_window`` writes: a second
    implementation elsewhere got the zero-padding wrong (``w8p5`` for a scene
    on disk as ``w08p5``) and silently dropped a clip from a render tranche.
    """
    w = float(window_idx)
    if w.is_integer():
        return f"w{int(w):02d}"
    milli = round((w - int(w)) * 1000)
    if milli >= 1000:
        # 16.9995 rounds the fraction to 1000, and trimming that gave "1" —
        # the same tag as 16.1. Carry into the integer part instead, which is
        # where a fraction of one whole window belongs.
        return f"w{int(w) + 1:02d}"
    frac = f"{milli:03d}".rstrip("0")
    return f"w{int(w):02d}p{frac}"


def save_window(path: str | Path, window: CrashWindow) -> None:
    """Write a frozen window to a compressed ``.npz``."""
    meta = {
        "format": WINDOW_FORMAT,
        "uuid": window.uuid,
        "anchor_t": window.anchor_t,
        "window_idx": window.window_idx,
        "ev_time": window.ev_time,
        "event_t": window.event_t,
        "time_base": window.time_base,
        "origin_enu": window.origin_enu.tolist(),
        "anchor_yaw_enu": window.anchor_yaw_enu,
        "max_gap_s": window.max_gap_s,
        "agents": [{"track_id": a.track_id, "class_label": a.class_label,
                    "length": a.length, "width": a.width} for a in window.agents],
    }
    arrays: dict[str, np.ndarray] = {
        "t": window.t,
        "ego_xy": window.ego_xy,
        "ego_yaw": window.ego_yaw,
    }
    for i, a in enumerate(window.agents):
        arrays[f"agent{i}_xy"] = a.xy
        arrays[f"agent{i}_yaw"] = a.yaw
        arrays[f"agent{i}_valid"] = a.valid
        if a.inferred is not None:
            arrays[f"agent{i}_inferred"] = a.inferred
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_window(path: str | Path) -> CrashWindow:
    """Read back a window written by :func:`save_window`."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("format") != WINDOW_FORMAT:
            raise Tier3Error(
                f"{path}: staged window format {meta.get('format')!r}, "
                f"expected {WINDOW_FORMAT}")
        agents = [AgentWindowTrack(
            track_id=int(a["track_id"]), class_label=a["class_label"],
            length=float(a["length"]), width=float(a["width"]),
            xy=z[f"agent{i}_xy"], yaw=z[f"agent{i}_yaw"],
            valid=z[f"agent{i}_valid"].astype(bool),
            inferred=(z[f"agent{i}_inferred"].astype(bool)
                      if f"agent{i}_inferred" in z else None),
        ) for i, a in enumerate(meta["agents"])]
        return CrashWindow(
            uuid=meta["uuid"],
            anchor_t=float(meta["anchor_t"]),
            t=z["t"], ego_xy=z["ego_xy"], ego_yaw=z["ego_yaw"],
            agents=agents,
            origin_enu=np.asarray(meta["origin_enu"], dtype=float),
            anchor_yaw_enu=float(meta["anchor_yaw_enu"]),
            max_gap_s=float(meta["max_gap_s"]),
            window_idx=meta.get("window_idx"),
            ev_time=meta.get("ev_time"),
            event_t=meta.get("event_t"),
            time_base=meta.get("time_base"),
        )


# ---------------------------------------------------------------------------
# partner models: what the recorded agents do after the recorded impact
# ---------------------------------------------------------------------------
# The check replays every agent's recorded track non-reactively, which is
# NavSim's convention and fine up to the recorded impact. Past it the recording
# is no longer a scene the ego can be scored against: the partner has already
# been struck, so its recorded motion is the *collision's* motion. At the #206
# anchors a plan can arrive after ``event_t`` and meet a partner that has been
# shoved out of the way — d8aedd84's pickup jumps 33 m -> 37 m in the 0.6 s
# after the labelled impact, so a plan that would have hit it in the scene
# passes on the recording (#207).
#
# Two ways out, both measurable against the untouched replay:
#   - freeze the agents at their pre-impact pose (:func:`freeze_agents_after`),
#   - stop scoring at the impact plus the label's band (:func:`truncate_window`).
# Neither is the default; the scorer opts in, so every ledger row says which
# partner model produced it.
#
# The freeze comes in two widths, and the narrow one is the right default when
# freezing at all. Only the *struck* vehicle's recorded motion is corrupted by
# the crash; a car two lanes over was never hit, so its recording is good
# evidence of where it went and freezing it invents a stationary obstacle for
# nothing. ``freeze_contact`` therefore holds the collision partner alone.
# ``freeze_all`` holds every agent — kept because it is what was measured first,
# not because it is defensible.

PARTNER_REPLAY = "replay"                  # the recorded track, untouched (#189)
PARTNER_FREEZE_CONTACT = "freeze_contact"  # the collision partner alone
PARTNER_FREEZE_ALL = "freeze_all"          # every agent in the window
# ordered least to most intervention — the scorer's --partner-model choices
PARTNER_MODELS = (PARTNER_REPLAY, PARTNER_FREEZE_CONTACT, PARTNER_FREEZE_ALL)


def freeze_agents_after(window: CrashWindow, t_freeze: float,
                        hold_valid: bool = False,
                        track_ids: Sequence[int] | None = None) -> CrashWindow:
    """Hold agents at their pose at ``t_freeze`` for the rest of the window.

    ``track_ids`` restricts the freeze to those tracks — pass the collision
    partner's id to leave uninvolved traffic replaying its recording, which is
    what the recording is actually good for. ``None`` freezes every agent.

    ``t_freeze`` is seconds after the anchor, on the window's own grid; the held
    pose is the last *valid* sample at or before it. A track with no valid
    sample by then is left alone — it was never part of the pre-impact scene, so
    freezing it would invent geometry rather than preserve it.

    ``hold_valid`` also keeps the frozen box alive to the end of the horizon. A
    partner whose track dies at the impact is exactly the #192 failure mode, and
    holding it says "the wreck is still there"; leaving it dead says "we only
    score what the reconstruction saw". The default is the second, conservative
    reading — a frozen box that never existed cannot manufacture a crash.
    """
    k = int(np.searchsorted(window.t, t_freeze, side="right")) - 1
    if k < 0:
        raise ValueError(
            f"freeze time {t_freeze} s is before the window start ({window.t[0]} s)")
    if k >= len(window.t) - 1:
        return window                      # nothing after it to freeze
    wanted = None if track_ids is None else set(int(i) for i in track_ids)
    agents = []
    for a in window.agents:
        if wanted is not None and a.track_id not in wanted:
            agents.append(a)
            continue
        alive = np.flatnonzero(a.valid[:k + 1])
        if not len(alive):
            agents.append(a)
            continue
        j = int(alive[-1])
        xy = a.xy.copy()
        yaw = a.yaw.copy()
        xy[k + 1:] = a.xy[j]
        yaw[k + 1:] = a.yaw[j]
        valid = a.valid.copy()
        if hold_valid:
            valid[k + 1:] = True
        agents.append(AgentWindowTrack(track_id=a.track_id,
                                       class_label=a.class_label,
                                       length=a.length, width=a.width,
                                       xy=xy, yaw=yaw, valid=valid,
                                       inferred=a.inferred))
    return replace(window, agents=agents)


def truncate_window(window: CrashWindow, horizon_s: float) -> CrashWindow:
    """The same window with its grid cut at ``horizon_s`` seconds."""
    n = int(np.searchsorted(window.t, horizon_s, side="right"))
    if n < 2:
        raise ValueError(f"horizon {horizon_s} s leaves fewer than two steps")
    if n >= len(window.t):
        return window
    agents = [AgentWindowTrack(track_id=a.track_id, class_label=a.class_label,
                               length=a.length, width=a.width,
                               xy=a.xy[:n], yaw=a.yaw[:n], valid=a.valid[:n],
                               inferred=(None if a.inferred is None
                                         else a.inferred[:n]))
              for a in window.agents]
    return replace(window, t=window.t[:n], ego_xy=window.ego_xy[:n],
                   ego_yaw=window.ego_yaw[:n], agents=agents)


# ---------------------------------------------------------------------------
# dying-track extrapolation: inferred geometry, opt-in (#212, decision #198)
# ---------------------------------------------------------------------------
# A single forward camera cannot see the vehicle it is about to hit: at contact
# the partner fills or leaves the frame, the detector has nothing to detect and
# the track dies. 173 of the 217 no-crash clips have a track dying within 1.5 s
# of the labelled impact and 142 of those were closing on the ego, so the
# partner is not missing from the scene — it is missing from the last second,
# which is the only second the crash check reads.
#
# Carrying a dying track forward from its last observed state puts a box back
# where the vehicle physically must have been. That scores a plan against
# *inferred* rather than observed geometry, which changes what a crash verdict
# means, so nothing here is on by default and every extrapolated step is marked
# in ``AgentWindowTrack.inferred`` for the ledger and the render to pick up.

EXTRAP_CONSTANT_VELOCITY = "cv"
EXTRAP_CONSTANT_ACCEL = "ca"
EXTRAP_MODELS = (EXTRAP_CONSTANT_VELOCITY, EXTRAP_CONSTANT_ACCEL)

# How much of the track's tail the velocity fit reads. Reconstruction boxes
# jitter 1-2 m, so a two-sample difference is mostly noise; half a second of
# tail is enough to average it out and short enough to still be the *dying*
# motion rather than the whole track's average.
EXTRAP_FIT_SPAN_S = 0.5

# A track needs at least this many valid samples in the fit span to extrapolate.
EXTRAP_MIN_FIT_SAMPLES = 3

# Speed is never carried upward past this multiple of the observed tail speed,
# and never below zero. Constant acceleration on a noisy tail otherwise
# accelerates a dying box into the ego and manufactures the contact it was
# supposed to recover.
EXTRAP_MAX_SPEEDUP = 1.5


def _tail_kinematics(t: np.ndarray, xy: np.ndarray, valid: np.ndarray, j: int,
                     fit_span_s: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Velocity and acceleration of a track's last ``fit_span_s`` before ``j``.

    Returns ``None`` when the tail carries too few valid samples to fit. Both
    are least-squares fits over the *valid* samples only, so a track with a hole
    in its tail is fitted from what was actually seen rather than interpolated.
    """
    lo = float(t[j]) - fit_span_s
    sel = np.flatnonzero(valid & (t >= lo) & (t <= t[j]))
    if len(sel) < EXTRAP_MIN_FIT_SAMPLES:
        return None
    ts = t[sel] - t[j]
    # quadratic fit per axis: xy ~ p0 + v*ts + 0.5*a*ts^2
    deg = 2 if len(sel) >= 4 else 1
    vel = np.zeros(2)
    acc = np.zeros(2)
    for axis in range(2):
        coef = np.polyfit(ts, xy[sel, axis], deg)
        if deg == 2:
            acc[axis] = 2.0 * coef[0]
            vel[axis] = coef[1]
        else:
            vel[axis] = coef[0]
    return vel, acc


def _robust_tail_speed(t: np.ndarray, xy: np.ndarray, valid: np.ndarray, j: int,
                       fit_span_s: float) -> float:
    """Median step speed over a track's tail.

    The cap on a carried box exists because the tail is noisy, so deriving it
    from the same least-squares fit the noise corrupts gives no protection: a
    single 1.2 m jitter on the last sample pulls the fitted velocity to ~7 m/s
    and the cap rises with it. A median over the tail's own steps is not moved
    by one bad sample.
    """
    lo = float(t[j]) - fit_span_s
    sel = np.flatnonzero(valid & (t >= lo) & (t <= t[j]))
    if len(sel) < 2:
        return 0.0
    d = np.linalg.norm(np.diff(xy[sel], axis=0), axis=1)
    gaps = np.diff(t[sel])
    good = gaps > 1e-9
    if not good.any():
        return 0.0
    return float(np.median(d[good] / gaps[good]))


def _carry_constant_accel(vel: np.ndarray, acc: np.ndarray, dt: np.ndarray,
                          grid_dt: float, v_ref: float) -> np.ndarray:
    """Carry a box under constant acceleration, without letting it reverse.

    Integrating ``v + a t`` directly is wrong for the ordinary case this is
    meant to serve — a braking track. Once ``v + a t`` crosses zero the box
    drives *backwards* through and past the position where the track died,
    which is not a worse estimate of where the vehicle went, it is a different
    vehicle. A car that runs out of speed stops.

    So the speed profile is clamped to ``[0, EXTRAP_MAX_SPEEDUP * v_ref]`` and
    integrated on the window's own grid: zero means "stopped here", the ceiling
    means "no faster than it was observed going". ``v_ref`` is the robust tail
    speed, not the fitted one — see :func:`_robust_tail_speed`.
    """
    v_max = EXTRAP_MAX_SPEEDUP * max(v_ref, 0.0)
    speed0 = float(np.linalg.norm(vel))
    if speed0 < 1e-9:
        return np.zeros((len(dt), 2))
    dir_ = vel / speed0
    # signed speed along the tail heading; the lateral part of a tail fit is
    # noise on a dying track, so the carry follows the heading it was last seen on
    a_along = float(acc @ dir_)
    v = speed0 + a_along * dt
    v = np.clip(v, 0.0, v_max if v_max > 0 else speed0)
    # trapezoid on the grid, so the first step starts from the observed speed
    v_prev = np.concatenate([[speed0], v[:-1]])
    dist = np.cumsum(0.5 * (v_prev + v) * grid_dt)
    return dist[:, None] * dir_[None, :]


def extrapolate_dying_tracks(window: CrashWindow,
                             max_carry_s: float,
                             model: str = EXTRAP_CONSTANT_VELOCITY,
                             fit_span_s: float = EXTRAP_FIT_SPAN_S,
                             ) -> CrashWindow:
    """Carry every dying track forward from its last observed state.

    A track "dies" when its last valid sample falls before the end of the
    window. From that sample the box is carried forward for at most
    ``max_carry_s`` seconds under ``model`` — constant velocity, or constant
    acceleration fitted on the same tail — and those steps are marked valid so
    the check can score against them.

    Heading is **held**, not extrapolated. A dying track's last headings are the
    noisiest part of it (the box is leaving the frame), so rotating the carried
    box on that estimate spins geometry the reconstruction never saw. Holding
    the last observed yaw keeps the inference to one quantity: where the vehicle
    went, not which way it turned.

    The carried steps are recorded in ``AgentWindowTrack.inferred``. Nothing
    downstream should report a verdict resting on those steps without saying so
    — that is the whole content of the #198 decision.
    """
    if model not in EXTRAP_MODELS:
        raise ValueError(f"unknown extrapolation model {model!r}; "
                         f"expected one of {EXTRAP_MODELS}")
    if max_carry_s <= 0:
        return window
    t = window.t
    last = len(t) - 1
    agents = []
    for a in window.agents:
        alive = np.flatnonzero(a.valid)
        if not len(alive) or int(alive[-1]) >= last:
            agents.append(a)                  # never seen, or survived to the end
            continue
        j = int(alive[-1])
        fit = _tail_kinematics(t, a.xy, a.valid, j, fit_span_s)
        if fit is None:
            agents.append(a)                  # too little tail to infer from
            continue
        vel, acc = fit
        if model == EXTRAP_CONSTANT_VELOCITY:
            acc = np.zeros(2)
        k_end = int(np.searchsorted(t, t[j] + max_carry_s, side="right")) - 1
        if k_end <= j:
            agents.append(a)
            continue
        dt = (t[j + 1:k_end + 1] - t[j])[:, None]
        if model == EXTRAP_CONSTANT_VELOCITY:
            step = vel[None, :] * dt
        else:
            step = _carry_constant_accel(vel, acc, dt[:, 0], window.dt,
                                         _robust_tail_speed(t, a.xy, a.valid,
                                                            j, fit_span_s))
        xy = a.xy.copy()
        yaw = a.yaw.copy()
        valid = a.valid.copy()
        inferred = (a.inferred.copy() if a.inferred is not None
                    else np.zeros(len(t), dtype=bool))
        xy[j + 1:k_end + 1] = a.xy[j] + step
        yaw[j + 1:k_end + 1] = a.yaw[j]
        valid[j + 1:k_end + 1] = True
        inferred[j + 1:k_end + 1] = True
        agents.append(AgentWindowTrack(
            track_id=a.track_id, class_label=a.class_label,
            length=a.length, width=a.width,
            xy=xy, yaw=yaw, valid=valid, inferred=inferred))
    return replace(window, agents=agents)


def dying_track_report(window: CrashWindow, event_t: float | None = None,
                       within_s: float = 1.5) -> dict:
    """What a window's dying tracks look like, before any extrapolation.

    Describes the population #198 is arguing about: how many tracks die inside
    the window, how many die near the labelled impact, and how many of those
    were closing on the ego when they died.
    """
    t = window.t
    last = len(t) - 1
    n_dying = n_near = n_closing = 0
    gaps: list[float] = []
    for a in window.agents:
        alive = np.flatnonzero(a.valid)
        if not len(alive) or int(alive[-1]) >= last:
            continue
        j = int(alive[-1])
        n_dying += 1
        near = (event_t is not None and abs(float(t[j]) - event_t) <= within_s)
        if near:
            n_near += 1
        gap = float(np.linalg.norm(a.xy[j] - window.ego_xy[j]))
        gaps.append(gap)
        prev = alive[alive < j]
        if len(prev):
            i = int(prev[-1])
            gap_prev = float(np.linalg.norm(a.xy[i] - window.ego_xy[i]))
            if gap < gap_prev and near:
                n_closing += 1
    return {"n_dying": n_dying, "n_dying_near_event": n_near,
            "n_dying_near_event_closing": n_closing,
            "median_gap_at_death_m": float(np.median(gaps)) if gaps else None}
