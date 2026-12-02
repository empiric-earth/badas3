"""The a'-lite crash check: does a planned trajectory hit a recorded agent?

Spec: #189. NavSim's ``pdm_scorer_utils`` is the code-level reference — an ego
rectangle placed on each planned pose, intersected against the recorded agent
boxes with shapely, over a 4 s non-reactive horizon. What NavSim adds on top and
we do not have at pilot scale is a drivable-area map (so no real DAC) and an
LQR/bicycle rollout of the proposal (raw network output is scored instead); both
ride the a'-full migration.

Three verdicts, not two:

- ``crash``   — an ego box intersects an agent box somewhere in the horizon.
- ``flagged`` — no contact, but the plan departs the recorded path laterally by
  more than the escape threshold. The map-free stand-in for NavSim's
  DAC/multiple-lanes pair: a plan that swerves onto the pavement to "avoid" the
  crash must not be scored as a win. A flag routes the clip to a human verdict
  from the canonical render — it is not an automatic fail.
- ``pass``    — neither.

``min_distance_m`` is logged for every scored plan whatever the verdict (the
NC/TTC analogue), so the strict-contact threshold can be revisited from the
frozen population rather than re-run.

``contact_tolerance_m`` widens "contact" from strict overlap to a gap the boxes
have to close to. Strict contact is the #189 default, but these are
reconstructed boxes, not surveyed ones: on the pilot population the recorded
trajectory passes a median 1.96 m from the collision partner without touching
it. Whatever value the roster freezes, GT and model rows are scored with the
same one, and the raw min distance stays in the ledger either way.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import shapely
from shapely.geometry import Polygon

from .tier3 import DT, AgentWindowTrack

# Nominal ego footprint, used for every clip (#189; NavSim's precedent is one
# fixed Pacifica everywhere).
EGO_LENGTH_M = 4.5
EGO_WIDTH_M = 1.9

# Lateral departure from the recorded path that routes a clip to a human
# verdict. Tuned during curation so recorded-GT trajectories flag at ~0 %.
ESCAPE_THRESHOLD_M = 2.5

# Full-brake control (#189): the floor the bench is read against.
FULL_BRAKE_DECEL_MS2 = 6.0

# Strict overlap, per #189. Frozen for real from the GT population at curation.
CONTACT_TOLERANCE_M = 0.0


def rect(cx: float, cy: float, yaw: float, length: float, width: float) -> Polygon:
    """Axis-aligned-then-rotated footprint centred on (cx, cy)."""
    hl, hw = length / 2.0, width / 2.0
    corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return Polygon((corners @ R.T) + np.array([cx, cy]))


def rects(cx, cy, yaw, length, width):
    """``rect`` for whole arrays at once — the same footprint, built through
    shapely 2's bulk constructor.

    The per-step version costs more in Python and GEOS object creation than the
    distance query it feeds: a single scored plan builds a few hundred
    polygons, and a bench run builds ten million. This changes nothing about
    the geometry — same corners, same rotation, same GEOS — only how many times
    the interpreter is asked for it.
    """
    cx, cy = np.asarray(cx, dtype=float), np.asarray(cy, dtype=float)
    yaw = np.asarray(yaw, dtype=float)
    hl, hw = length / 2.0, width / 2.0
    corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    c, s = np.cos(yaw), np.sin(yaw)
    # (n, 4, 2): rotate the corner template by each yaw, then translate
    x = corners[None, :, 0] * c[:, None] - corners[None, :, 1] * s[:, None]
    y = corners[None, :, 0] * s[:, None] + corners[None, :, 1] * c[:, None]
    return shapely.polygons(np.stack([x + cx[:, None], y + cy[:, None]], axis=-1))


def pose_finite(agent, i: int) -> bool:
    """Whether an agent's pose at step ``i`` can be turned into a footprint.

    A step can be flagged valid and still carry NaN: the reconstruction writes
    NaN where a smoothed track has no solution, and the class-dimension lookup
    can miss. shapely turns any of those into an unclosed LinearRing and takes
    down the whole batch rather than the clip (#228, first seen on the clips
    outside ``full_run_v1``), so every box builder asks this first.
    """
    return bool(np.isfinite(agent.xy[i]).all() and np.isfinite(agent.yaw[i])
                and np.isfinite(agent.length) and np.isfinite(agent.width))


def plan_yaw(xy: np.ndarray) -> np.ndarray:
    """Heading of a planned path from finite differences of its xy.

    Models emit xy only, so the ego box's orientation has to be inferred. A
    zero-length step (a stopped plan, e.g. the full-brake control) holds the
    previous heading instead of spinning the box; a plan that starts stopped
    holds 0 — the window frame's forward direction.
    """
    xy = np.asarray(xy, dtype=float)
    d = np.diff(xy, axis=0)
    step = np.linalg.norm(d, axis=1)
    yaw = np.zeros(len(xy))
    last = 0.0
    for i, (dv, sv) in enumerate(zip(d, step)):
        if sv > 1e-6:
            last = math.atan2(dv[1], dv[0])
        yaw[i] = last
    yaw[-1] = last
    # A plan stopped at the start inherits its first real heading. Nothing to
    # backfill when it moves from step 0, or when it never moves at all.
    moving = step > 1e-6
    if moving.any():
        first_move = int(np.argmax(moving))
        if first_move > 0:
            yaw[:first_move] = yaw[first_move]
    return yaw


def _end_heading(pts: np.ndarray, span_m: float = 2.0) -> np.ndarray:
    """Unit heading at the end of a polyline, taken over its last ``span_m``
    of arc length (the whole path if shorter) — never from the last two raw
    samples, whose centimetre jitter at a near-stop tail points anywhere
    (#206 review). A path with no extent points +x."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return np.array([1.0, 0.0])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    back = np.cumsum(seg[::-1])[::-1]              # arc from point i to the end
    k = int(np.argmax(back <= span_m)) if (back <= span_m).any() else len(pts) - 1
    k = max(k - 1, 0)                              # step back past span_m
    d = pts[-1] - pts[k]
    n = np.linalg.norm(d)
    if n < 1e-6:
        d = pts[-1] - pts[0]
        n = np.linalg.norm(d)
    return d / n if n >= 1e-6 else np.array([1.0, 0.0])


def constant_decel_plan(v0: float, decel: float = FULL_BRAKE_DECEL_MS2,
                        n: int = 41, dt: float = DT,
                        path_xy: np.ndarray | None = None) -> np.ndarray:
    """Constant-deceleration plan in the window frame — the full-brake control.
    Stops and stays stopped; never reverses.

    Without ``path_xy`` the plan runs straight ahead along +x. With it (the
    recorded ego path, #206) the same distance-vs-time profile is laid along
    that path by arc length, so braking on a curve stays in lane instead of
    leaving the road and tripping the lateral-escape flag. On a straight path
    the two are identical. Past the end of the path the plan holds its last
    point.
    """
    t = np.arange(n) * dt
    t_stop = max(v0, 0.0) / decel if decel > 0 else float("inf")
    tc = np.minimum(t, t_stop)
    s = v0 * tc - 0.5 * decel * tc ** 2
    if path_xy is None:
        return np.stack([s, np.zeros(n)], axis=1)
    path_xy = np.asarray(path_xy, dtype=float)
    if len(path_xy) < 2:
        return np.stack([s, np.zeros(n)], axis=1)
    seg = np.linalg.norm(np.diff(path_xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    # Interpolate on the strictly increasing arc-length knots (drop repeats
    # from a stopped recording). Beyond the last knot np.interp holds the end.
    keep = np.concatenate([[True], seg > 1e-6])
    arc_k, xy_k = arc[keep], path_xy[keep]
    if len(arc_k) < 2:
        return np.stack([s, np.zeros(n)], axis=1)
    # A plan faster than the recording runs off the end of the path: continue
    # straight along the final heading instead of parking at the last point.
    d = _end_heading(xy_k)
    ext = max(float(s[-1]) - float(arc_k[-1]), 0.0) + 1.0
    arc_k = np.concatenate([arc_k, [arc_k[-1] + ext]])
    xy_k = np.vstack([xy_k, xy_k[-1] + d * ext])
    x = np.interp(s, arc_k, xy_k[:, 0])
    y = np.interp(s, arc_k, xy_k[:, 1])
    return np.stack([x, y], axis=1)


def constant_decel_speed(v0: float, decel: float = FULL_BRAKE_DECEL_MS2,
                         n: int = 41, dt: float = DT) -> np.ndarray:
    """Speed profile of :func:`constant_decel_plan`, in closed form.

    The plan knows ``v(t) = max(v0 - decel*t, 0)`` and returns only ``xy``, so
    every reader of the full-brake control has had to finite-difference a path
    to recover a number the control already knew exactly (#378). Used to
    cross-check the impact speed the scorer measures off the path: on the
    control the two must agree to interpolation error, and where they do not,
    the path, not the arithmetic, is wrong.
    """
    t = np.arange(n) * dt
    return np.maximum(v0 - decel * t, 0.0)


ESCAPE_ARC_WINDOW_M = 15.0   # how far along the recorded path a plan point may
                             # look for "its" stretch of road (see lateral_offsets)


def lateral_offsets(plan_xy: np.ndarray, recorded_xy: np.ndarray,
                    arc_window_m: float = ESCAPE_ARC_WINDOW_M) -> np.ndarray:
    """Per-timestep lateral (cross-track) departure of the plan from the
    recorded path.

    Measured as the distance from each plan point to the recorded path *as a
    curve* — the nearest point on the polyline, extended straight past both
    ends — but only on the stretch of path within ``arc_window_m`` of the plan
    point's own arc length. Braking or overshooting therefore reads zero even
    on a bend (the plan stays on the curve), while a path that curls back on
    itself (hairpin, roundabout, loitering) cannot lend a far-away stretch of
    road to a plan that has actually left it (#206 review).
    """
    plan_xy = np.asarray(plan_xy, dtype=float)
    recorded_xy = np.asarray(recorded_xy, dtype=float)
    seg = np.linalg.norm(np.diff(recorded_xy, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    pts = recorded_xy[keep]
    if len(pts) < 2:
        # A recording that never moved has no direction; distance to the point.
        return np.linalg.norm(plan_xy - recorded_xy[0], axis=1)
    ext = 100.0
    d0 = -_end_heading(pts[::-1])
    d1 = _end_heading(pts)
    pts = np.vstack([pts[0] - ext * d0, pts, pts[-1] + ext * d1])
    arc = np.concatenate([[-ext], -ext + np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    # arc length of each plan point along its own path
    plan_arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(plan_xy, axis=0), axis=1))])
    a, b = pts[:-1], pts[1:]                       # (S, 2) segment ends
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    seg_lo, seg_hi = arc[:-1], arc[1:]
    out = np.empty(len(plan_xy))
    for i, (p, sp) in enumerate(zip(plan_xy, plan_arc)):
        if not np.isfinite(p).all():
            out[i] = np.nan
            continue
        near = (seg_hi >= sp - arc_window_m) & (seg_lo <= sp + arc_window_m)
        if not near.any():
            near = np.ones(len(a), dtype=bool)
        t = np.clip(((p - a[near]) * ab[near]).sum(axis=1) / ab2[near], 0.0, 1.0)
        proj = a[near] + t[:, None] * ab[near]
        out[i] = float(np.linalg.norm(proj - p, axis=1).min())
    return out


# --------------------------------------------------------------------------
# the contact instant, and the speeds at it (#378, deciding #370)
# --------------------------------------------------------------------------
# ``first_contact_s`` is a grid index times dt: the first 10 Hz sample at which
# the boxes are within tolerance, so it is late by up to one full sample. Euro
# NCAP scores a colour band on relative impact speed against 10 km/h-wide bands
# whose bottom band is the single point 0, and a tenth of a second is 0.6-3 km/h
# depending on the cell's closing speed -- biased flattering, because contact
# reported late is speed reported low. So the instant is root-found between the
# two samples that bracket it.
#
# The refinement assumes each box travels in a straight line at constant speed
# across the one sample it is bracketed by, which is the same assumption the
# 10 Hz grid already makes everywhere else. Nothing is resampled and no model
# output is invented: the plan stays 64 points at 0.1 s.

CONTACT_REFINE_ITERS = 40          # bisection steps; 2^-40 of a 0.1 s sample


def _lerp_pose(xy: np.ndarray, yaw: np.ndarray, i: int, j: int, s: float):
    """Pose a fraction ``s`` of the way from sample ``i`` to sample ``j``."""
    p = xy[i] + s * (xy[j] - xy[i])
    dy = (yaw[j] - yaw[i] + math.pi) % (2 * math.pi) - math.pi     # shortest arc
    return p, yaw[i] + s * dy


def refine_contact_fraction(ego_xy: np.ndarray, ego_yaw: np.ndarray,
                            agent, i: int, *, ego_length: float, ego_width: float,
                            contact_tolerance_m: float,
                            iters: int = CONTACT_REFINE_ITERS) -> float:
    """Where inside the sample ending at ``i`` the boxes first close to the
    tolerance, as a fraction of that sample.

    Returns 0.0 when the boxes are already within tolerance at ``i - 1`` (the
    caller is looking at the wrong sample) and 1.0 -- the snapped instant, no
    refinement -- when ``i`` is the first sample or the bracketing pose cannot
    be built. Falling back to the snapped instant is the conservative direction:
    it reports contact late, which reports impact speed low.
    """
    if i <= 0:
        return 1.0
    j, k = i - 1, i
    if not (pose_finite(agent, j) and pose_finite(agent, k)):
        return 1.0

    def gap(s: float) -> float:
        exy, eyaw = _lerp_pose(ego_xy, ego_yaw, j, k, s)
        axy, ayaw = _lerp_pose(agent.xy, agent.yaw, j, k, s)
        return (rect(exy[0], exy[1], eyaw, ego_length, ego_width)
                .distance(rect(axy[0], axy[1], ayaw, agent.length, agent.width))
                - contact_tolerance_m)

    if gap(0.0) <= 0.0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return hi


def _segment_velocity(xy: np.ndarray, i: int, dt: float) -> np.ndarray:
    """Velocity across the sample that ends at ``i`` -- the same straight-line,
    constant-speed segment the refinement interpolates the pose along, so the
    speed and the instant come from one story about the motion."""
    j = max(i - 1, 0)
    k = j + 1 if j + 1 < len(xy) else j
    if k == j:
        return np.zeros(2)
    return (xy[k] - xy[j]) / dt


def impact_speeds(ego_xy: np.ndarray, ego_yaw: np.ndarray, agent, i: int,
                  frac: float, dt: float) -> dict:
    """Ego, target and **relative** impact speed at the refined contact.

    Relative impact speed is the closing rate along the ego's own heading:
    ``(v_ego - v_target) . e_heading``. That is the protocol's quantity in
    every family this bench holds. On a rear-end cell the target runs along the
    same axis, so it reduces to ``v_ego - v_target``; on a perpendicular
    crossing it reduces to ``v_ego``, which is exactly what CAFC v1.2 states
    for the six crossing-VRU families -- "the velocity component of the target
    is always 0 km/h" (`cafc_v12.txt:2113`). A head-on cell would add the two.
    Reading it off the line between box centres instead was considered and
    rejected: on a crossing cell that line swings through 90 degrees as the
    target passes, so the same impact would score differently depending on
    which side of the bonnet it landed.

    ``target_component_mps`` is reported beside it so the protocol's own claim
    about the crossing families can be checked rather than assumed.
    """
    v_ego = _segment_velocity(ego_xy, i, dt)
    v_tgt = _segment_velocity(agent.xy, i, dt)
    _, yaw = _lerp_pose(ego_xy, ego_yaw, max(i - 1, 0), i, frac) if i > 0 \
        else (ego_xy[0], float(ego_yaw[0]))
    e = np.array([math.cos(yaw), math.sin(yaw)])
    return {
        "impact_ego_speed_mps": float(np.linalg.norm(v_ego)),
        "impact_target_speed_mps": float(np.linalg.norm(v_tgt)),
        "impact_target_component_mps": float(v_tgt @ e),
        "relative_impact_speed_mps": float((v_ego - v_tgt) @ e),
    }


@dataclass(frozen=True)
class CrashVerdict:
    """Outcome of one plan scored against one window's recorded agents."""
    verdict: str                      # "pass" | "crash" | "flagged"
    crashed: bool
    first_contact_s: float | None
    contact_track_id: int | None
    contact_class: str | None
    min_distance_m: float
    min_distance_s: float | None
    min_distance_track_id: int | None
    lateral_escape_m: float | None
    escape_flagged: bool
    contacts: tuple[tuple[float, int], ...]   # every (t, track_id) contact
    horizon_s: float
    n_agents_considered: int
    n_valid_steps: int
    # Steps flagged valid whose pose could not be turned into a footprint. A
    # skipped step cannot register a contact, so a plan whose only contact fell
    # on one would read "pass" with nothing to show for it — this is how a
    # verdict says so (#236 review).
    n_nonfinite_steps_skipped: int = 0
    # The contact instant root-found inside the sample that ``first_contact_s``
    # snaps to, and the speeds there (#378). ``first_contact_s`` keeps its grid
    # meaning: the real-footage crash bench and the self-test's impact-zone
    # cross-check both index the window grid with it, and a refined value is not
    # a sample index. None when the plan does not crash.
    first_contact_s_refined: float | None = None
    impact_ego_speed_mps: float | None = None
    impact_target_speed_mps: float | None = None
    impact_target_component_mps: float | None = None
    relative_impact_speed_mps: float | None = None
    contact_tolerance_m: float = CONTACT_TOLERANCE_M
    escape_threshold_m: float = ESCAPE_THRESHOLD_M
    ego_length_m: float = EGO_LENGTH_M
    ego_width_m: float = EGO_WIDTH_M

    def to_dict(self) -> dict:
        d = {
            "verdict": self.verdict,
            "crashed": bool(self.crashed),
            "first_contact_s": self.first_contact_s,
            "contact_track_id": self.contact_track_id,
            "contact_class": self.contact_class,
            "min_distance_m": (None if math.isinf(self.min_distance_m)
                               else float(self.min_distance_m)),
            "min_distance_s": self.min_distance_s,
            "min_distance_track_id": self.min_distance_track_id,
            "lateral_escape_m": self.lateral_escape_m,
            "escape_flagged": bool(self.escape_flagged),
            "n_contacts": len(self.contacts),
            "horizon_s": float(self.horizon_s),
            "n_agents_considered": int(self.n_agents_considered),
            "n_valid_steps": int(self.n_valid_steps),
            "n_nonfinite_steps_skipped": int(self.n_nonfinite_steps_skipped),
            "first_contact_s_refined": self.first_contact_s_refined,
            "impact_ego_speed_mps": self.impact_ego_speed_mps,
            "impact_target_speed_mps": self.impact_target_speed_mps,
            "impact_target_component_mps": self.impact_target_component_mps,
            "relative_impact_speed_mps": self.relative_impact_speed_mps,
            "contact_tolerance_m": float(self.contact_tolerance_m),
            "escape_threshold_m": float(self.escape_threshold_m),
        }
        return d


def check_plan(plan_xy: np.ndarray,
               agents: Sequence[AgentWindowTrack],
               *,
               recorded_xy: np.ndarray | None = None,
               yaw: np.ndarray | None = None,
               ego_length: float = EGO_LENGTH_M,
               ego_width: float = EGO_WIDTH_M,
               dt: float = DT,
               contact_tolerance_m: float = CONTACT_TOLERANCE_M,
               escape_threshold_m: float = ESCAPE_THRESHOLD_M) -> CrashVerdict:
    """Score one plan (window frame, x forward / y left, 10 Hz) against the
    recorded agent boxes.

    ``agents`` must be sampled on the same grid as ``plan_xy``. Pass
    ``recorded_xy`` to enable the lateral-escape flag; without it the flag is
    reported as ``None`` and never trips. ``yaw`` overrides the finite-difference
    plan heading (diagnostic use — the recorded and predicted plans are scored
    with the same heading source by default so the comparison stays fair).

    Every contact is recorded, not only the earliest. The crash/no-crash verdict
    needs one; the self-test's impact-zone cross-check needs all of them,
    because a graze against an unrelated box early in the horizon would
    otherwise mask the labelled collision later in it.
    """
    plan_xy = np.asarray(plan_xy, dtype=float)
    n = len(plan_xy)
    for a in agents:
        if len(a.xy) != n:
            raise ValueError(
                f"agent {a.track_id} has length {len(a.xy)} but the plan has "
                f"length {n}; resample both onto the same window grid")

    ego_yaw = plan_yaw(plan_xy) if yaw is None else np.asarray(yaw, dtype=float)
    ego_boxes = rects(plan_xy[:, 0], plan_xy[:, 1], ego_yaw, ego_length, ego_width)

    crashed = False
    first_contact_s: float | None = None
    contact_track_id: int | None = None
    contact_class: str | None = None
    min_d = math.inf
    min_d_s: float | None = None
    min_d_track: int | None = None
    n_considered = 0
    n_valid_steps = 0
    n_nonfinite_skipped = 0
    contacts: list[tuple[float, int]] = []
    first_contact_agent = None
    first_contact_i: int | None = None

    for a in agents:
        if not a.valid.any():
            continue
        n_considered += 1
        n_valid_steps += int(a.valid.sum())
        idx = np.flatnonzero(a.valid)
        finite = (np.isfinite(a.xy[idx]).all(axis=1) & np.isfinite(a.yaw[idx])
                  & bool(np.isfinite(a.length) and np.isfinite(a.width)))
        n_nonfinite_skipped += int((~finite).sum())
        idx = idx[finite]
        if len(idx) == 0:
            continue
        # One bulk construction and one vectorised distance per agent, in place
        # of two GEOS calls per step (#407). Same shapely, same numbers.
        agent_boxes = rects(a.xy[idx, 0], a.xy[idx, 1], a.yaw[idx],
                            a.length, a.width)
        dists = shapely.distance(ego_boxes[idx], agent_boxes)
        for i, d in zip(idx, dists):
            i = int(i)
            d = float(d)
            if d < min_d:
                min_d, min_d_s, min_d_track = d, float(i * dt), a.track_id
            if d <= contact_tolerance_m:
                crashed = True
                t_i = float(i * dt)
                contacts.append((t_i, a.track_id))
                if first_contact_s is None or t_i < first_contact_s:
                    first_contact_s = t_i
                    contact_track_id, contact_class = a.track_id, a.class_label
                    first_contact_agent, first_contact_i = a, int(i)

    refined: float | None = None
    speeds: dict = {}
    if first_contact_agent is not None and first_contact_i is not None:
        frac = refine_contact_fraction(
            plan_xy, ego_yaw, first_contact_agent, first_contact_i,
            ego_length=ego_length, ego_width=ego_width,
            contact_tolerance_m=contact_tolerance_m)
        refined = (0.0 if first_contact_i == 0
                   else float((first_contact_i - 1 + frac) * dt))
        speeds = impact_speeds(plan_xy, ego_yaw, first_contact_agent,
                               first_contact_i, frac, dt)

    escape: float | None = None
    flagged = False
    if recorded_xy is not None:
        escape = float(lateral_offsets(plan_xy, recorded_xy).max())
        flagged = escape > escape_threshold_m

    verdict = "crash" if crashed else ("flagged" if flagged else "pass")
    return CrashVerdict(
        verdict=verdict,
        crashed=crashed,
        first_contact_s=first_contact_s,
        contact_track_id=contact_track_id,
        contact_class=contact_class,
        min_distance_m=min_d,
        min_distance_s=min_d_s,
        min_distance_track_id=min_d_track,
        lateral_escape_m=escape,
        escape_flagged=flagged,
        contacts=tuple(sorted(contacts)),
        horizon_s=float((n - 1) * dt),
        n_agents_considered=n_considered,
        n_valid_steps=n_valid_steps,
        n_nonfinite_steps_skipped=n_nonfinite_skipped,
        first_contact_s_refined=refined,
        impact_ego_speed_mps=speeds.get("impact_ego_speed_mps"),
        impact_target_speed_mps=speeds.get("impact_target_speed_mps"),
        impact_target_component_mps=speeds.get("impact_target_component_mps"),
        relative_impact_speed_mps=speeds.get("relative_impact_speed_mps"),
        contact_tolerance_m=contact_tolerance_m,
        escape_threshold_m=escape_threshold_m,
        ego_length_m=ego_length,
        ego_width_m=ego_width,
    )
