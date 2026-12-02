"""The GT-must-crash self-test — the gate on the tier3 route (#192 step 3, #189).

Before any model is scored, the *recorded* trajectory has to score "crash"
against the tier3 tracks on every candidate clip. Where it does not, the
reconstruction is missing the collision partner (broken track, detector miss,
box drift) and the clip cannot carry a crash verdict for anything else either.

Two agreements are required, not one:

1. The recorded ego box intersects some agent box inside the horizon.
2. That contact matches the label-derived impact zone — radius
   ``IMPACT_RADIUS_M`` around the recorded ego *pose* at ``ev_time``, active
   ``ev_time`` +/- ``IMPACT_WINDOW_S``. Both sides of the spatial test are
   footprints, not centres: the zone is grown from the recorded ego rectangle
   and matched against the contacted agent's rectangle. Two vehicles in contact
   sit a half-length-plus-half-length apart centre to centre, so a
   centre-to-centre disc of 2 m would reject every genuine crash.

A clip failing either agreement is flagged for hand-correction or a drop at
curation; it is never silently kept. The pass rate over the 510 candidates is
the number #189 gates the whole route on.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, asdict

import numpy as np
from shapely.geometry import Point, Polygon

from . import check as ck
from .tier3 import CrashWindow

IMPACT_RADIUS_M = 2.0
IMPACT_WINDOW_S = 0.5

STATUS_PASS = "pass"
STATUS_NO_CRASH = "no_crash"
STATUS_OFF_ZONE = "crash_off_zone"
STATUS_ERROR = "error"


@dataclass(frozen=True)
class ImpactZone:
    """Where and when the label says the recorded crash happened, expressed in
    the window's own frame and clock."""
    xy: np.ndarray            # recorded ego centre at the event, window frame
    t_s: float                # seconds after the anchor
    radius_m: float
    window_s: float
    in_horizon: bool
    ego_box: Polygon          # recorded ego footprint at the event

    def accepts_time(self, t_s: float) -> bool:
        return abs(float(t_s) - self.t_s) <= self.window_s

    def accepts_geometry(self, geom) -> bool:
        """``geom`` is a shapely geometry (the contacted agent's box) or an xy
        pair; either way the distance is taken from the recorded ego footprint."""
        if not hasattr(geom, "distance"):
            xy = np.asarray(geom, dtype=float)
            geom = Point(float(xy[0]), float(xy[1]))
        return bool(geom.distance(self.ego_box) <= self.radius_m)

    def accepts(self, t_s: float, geom) -> bool:
        return self.in_horizon and self.accepts_time(t_s) and self.accepts_geometry(geom)

    def clearance(self, geom) -> float:
        """Gap between the recorded ego footprint at the event and ``geom``."""
        return float(geom.distance(self.ego_box))


def nearest_agent_at_event(window: CrashWindow, zone: ImpactZone
                           ) -> tuple[float, int | None]:
    """Gap between the recorded ego footprint at the event and the nearest agent
    box at that same instant.

    The single most diagnostic number when the self-test fails: ~0 means the
    reconstruction did put a box where the label says the crash was and the
    verdict turns on thresholds, while a large value means the collision partner
    is simply not in the tracks and no threshold will recover it.
    """
    if not zone.in_horizon or len(window.t) < 2:
        return math.inf, None
    i = min(max(int(round(zone.t_s / window.dt)), 0), len(window.t) - 1)
    best, best_id = math.inf, None
    for a in window.agents:
        if not a.valid[i] or not ck.pose_finite(a, i):
            continue
        box = ck.rect(a.xy[i, 0], a.xy[i, 1], a.yaw[i], a.length, a.width)
        d = zone.clearance(box)
        if d < best:
            best, best_id = d, a.track_id
    return best, best_id


def impact_zone(window: CrashWindow, radius_m: float = IMPACT_RADIUS_M,
                window_s: float = IMPACT_WINDOW_S,
                ego_length: float = ck.EGO_LENGTH_M,
                ego_width: float = ck.EGO_WIDTH_M) -> ImpactZone:
    """The label's impact zone for ``window``, read off the window's own
    ``event_t`` — the payload's time base was already resolved when the window
    was frozen, and re-deriving the event from ``anchor_t`` here would silently
    reintroduce the event-relative assumption."""
    if window.event_t is None:
        raise ValueError(
            f"{window.uuid}: window has no event_t, so the impact zone is "
            "unknown; freeze it with Tier3Clip.window_for(...)")
    t_event = float(window.event_t)
    in_horizon = 0.0 <= t_event <= window.horizon_s
    xy = np.array([np.interp(t_event, window.t, window.ego_xy[:, 0]),
                   np.interp(t_event, window.t, window.ego_xy[:, 1])])
    yaw = float(np.interp(t_event, window.t, np.unwrap(window.ego_yaw)))
    return ImpactZone(xy=xy, t_s=float(t_event), radius_m=radius_m,
                      window_s=window_s, in_horizon=in_horizon,
                      ego_box=ck.rect(xy[0], xy[1], yaw, ego_length, ego_width))


@dataclass(frozen=True)
class SelfTestResult:
    """Per-clip self-test outcome, one row of the gating report."""
    status: str
    gt_crashed: bool
    contact_in_zone: bool
    contact_in_time: bool
    first_contact_s: float | None
    n_contacts: int
    zone_contact_s: float | None
    zone_contact_track_id: int | None
    nearest_contact_dt_s: float | None
    contact_track_id: int | None
    contact_class: str | None
    min_distance_m: float
    min_distance_s: float | None
    impact_t_s: float
    impact_in_horizon: bool
    n_agents: int
    n_tracks_total: int
    n_agents_at_event: int
    nearest_agent_at_event_m: float
    nearest_agent_at_event_track_id: int | None
    horizon_s: float
    max_gap_s: float
    contact_tolerance_m: float = ck.CONTACT_TOLERANCE_M
    lateral_escape_m: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["min_distance_m"] = (None if math.isinf(self.min_distance_m)
                               else float(self.min_distance_m))
        d["nearest_agent_at_event_m"] = (
            None if math.isinf(self.nearest_agent_at_event_m)
            else float(self.nearest_agent_at_event_m))
        return d


def gt_self_test(window: CrashWindow,
                 *,
                 radius_m: float = IMPACT_RADIUS_M,
                 window_s: float = IMPACT_WINDOW_S,
                 ego_length: float = ck.EGO_LENGTH_M,
                 ego_width: float = ck.EGO_WIDTH_M,
                 contact_tolerance_m: float = ck.CONTACT_TOLERANCE_M
                 ) -> SelfTestResult:
    """Score the recorded trajectory against its own clip's agent boxes.

    The recorded path is scored exactly as a model plan would be — heading from
    finite differences of xy, same ego footprint — so the self-test and the
    scored rows are commensurable. ``recorded_xy`` is deliberately not passed:
    the lateral-escape flag measures departure *from* this path, and the path
    cannot depart from itself.
    """
    verdict = ck.check_plan(window.ego_xy, window.agents,
                            ego_length=ego_length, ego_width=ego_width,
                            contact_tolerance_m=contact_tolerance_m,
                            dt=window.dt)
    zone = impact_zone(window, radius_m=radius_m, window_s=window_s,
                       ego_length=ego_length, ego_width=ego_width)

    dt = window.dt
    by_id = {a.track_id: a for a in window.agents}

    in_time = False
    in_zone = False
    zone_contact_s: float | None = None
    zone_contact_track_id: int | None = None
    nearest_dt: float | None = None

    # every contact is a candidate for "this is the labelled crash", not only
    # the earliest — a graze against an unrelated box early in the horizon must
    # not mask the real collision later in it
    for t_c, track_id in verdict.contacts:
        gap = abs(t_c - zone.t_s)
        if nearest_dt is None or gap < nearest_dt:
            nearest_dt = gap
        if not (zone.in_horizon and zone.accepts_time(t_c)):
            continue
        in_time = True
        agent = by_id.get(track_id)
        if agent is None:
            continue
        i = min(max(int(round(t_c / dt)), 0), len(agent.xy) - 1)
        if not ck.pose_finite(agent, i):
            continue
        box = ck.rect(agent.xy[i, 0], agent.xy[i, 1], agent.yaw[i],
                      agent.length, agent.width)
        if zone.accepts_geometry(box):
            in_zone = True
            zone_contact_s, zone_contact_track_id = t_c, track_id
            break

    near_m, near_id = nearest_agent_at_event(window, zone)
    i_event = min(max(int(round(zone.t_s / dt)), 0), len(window.t) - 1)
    n_at_event = sum(1 for a in window.agents if a.valid[i_event])

    if not verdict.crashed:
        status = STATUS_NO_CRASH
    elif in_zone:
        status = STATUS_PASS
    else:
        status = STATUS_OFF_ZONE

    return SelfTestResult(
        status=status,
        gt_crashed=verdict.crashed,
        contact_in_zone=in_zone,
        contact_in_time=in_time,
        first_contact_s=verdict.first_contact_s,
        n_contacts=len(verdict.contacts),
        zone_contact_s=zone_contact_s,
        zone_contact_track_id=zone_contact_track_id,
        nearest_contact_dt_s=nearest_dt,
        contact_track_id=verdict.contact_track_id,
        contact_class=verdict.contact_class,
        min_distance_m=verdict.min_distance_m,
        min_distance_s=verdict.min_distance_s,
        impact_t_s=zone.t_s,
        impact_in_horizon=zone.in_horizon,
        n_agents=verdict.n_agents_considered,
        n_tracks_total=len(window.agents),
        n_agents_at_event=n_at_event,
        nearest_agent_at_event_m=near_m,
        nearest_agent_at_event_track_id=near_id,
        horizon_s=verdict.horizon_s,
        max_gap_s=window.max_gap_s,
        contact_tolerance_m=contact_tolerance_m,
        lateral_escape_m=verdict.lateral_escape_m,
    )


def summarise(rows) -> dict:
    """Population summary of self-test rows — the gating number, plus the same
    number restricted to the in-band cohort the pilot roster is frozen from."""
    rows = list(rows)
    by_status = dict(Counter(r["status"] for r in rows))
    in_spec = [r for r in rows if r.get("in_spec")]

    def block(rs: list[dict]) -> dict:
        n = len(rs)
        n_pass = sum(1 for r in rs if r["status"] == STATUS_PASS)
        return {"n": n, "n_pass": n_pass,
                "pass_rate": (n_pass / n) if n else None,
                "by_status": dict(Counter(r["status"] for r in rs))}

    out = block(rows)
    out["by_status"] = by_status
    out["in_spec"] = block(in_spec)
    return out
