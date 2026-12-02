"""DCA-Bench: real Kaggle test-set collisions, reconstructed, scored open loop.

The clock is the reconstruction's own: ``t = 0`` at the labelled event, the cut
(anchor) sits at a negative ``anchor_t``, and a window is the 4 s after it on a
0.1 s grid. Every row is scored the same way, the recorded human included: a
plan crashes if its ego box comes within ``CONTACT_TOLERANCE_M`` of any
reconstructed agent box inside the covered horizon. The reconstruction is the
ground truth; a clip whose reconstruction is wrong is fixed in the
reconstruction, never by a per-clip threshold (2026-09-28).

Two anchor searches live here, and neither is the admission criterion. The
bench's population is the reviewed roster (``benchmarks/dca_bench/``); the
searches only propose cuts for review, exactly as in ``crash_pilot_v1``:

- :func:`propose_anchor` — the latest cut in ``[max(alert + 0.5, -4), -1]``
  where the driver has not yet braked, the recorded ego makes contact at least
  0.5 s after the cut, and a 6 m/s² full brake along the recorded path clears.
- :func:`mine_anchor` — the same checks with the alert ignored and the band
  widened to ``[-4, -0.5]``: it finds candidates the first rule rejects, for a
  reviewer to admit or drop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from . import check as ck
from . import tier3

DT = 0.1
HORIZON_S = 4.0
INPUT_S = 2.0                   # the model input window before the cut
MAX_CARRY_S = 0.5               # dying tracks carried forward (#198/#212)
FULL_BRAKE_DECEL_MS2 = 6.0
CONTACT_TOLERANCE_M = 0.3       # one fixed threshold for every row (2026-09-28)
MIN_CONTACT_AFTER_CUT_S = 0.5   # contact sooner than this = boxes touching at the cut
MIN_HORIZON_S = 0.5
ALERT_DWELL_S = 0.5             # the hazard must have been visible this long
REACT_DECEL_MS2 = 2.0           # driver counts as braking above this, over REACT_LOOK_S
REACT_LOOK_S = 1.0
BAND_S = (1.0, 4.0)             # propose_anchor: cut between 1 and 4 s before the event
MINE_BAND_S = (0.5, 4.0)

ROWS = ("recorded", "full_brake", "exp002", "badas3_320")


def video_frame_at(payload: Mapping, t) -> np.ndarray:
    """The video frame on screen at tier3 time ``t`` (scalar or array), read
    off the ego samples' own ``image_ref`` frames and interpolated between
    them. ``Tier3Clip.frame0_t`` is a straight-line fit over the whole clip,
    which is off by up to 0.45 s where frame timing is uneven or a pose gap was
    bridged (8 of the 100 roster clips, #458 review); this is exact at every
    sample."""
    t_s, f_s = [], []
    for e in (payload.get("ego_vehicle") or {}).get("trajectory") or []:
        f = tier3.frame_index(e.get("image_ref", ""))
        if f is not None and e.get("timestamp_sec") is not None:
            t_s.append(float(e["timestamp_sec"]))
            f_s.append(f)
    if len(t_s) < 2:
        raise tier3.Tier3Error("fewer than two ego samples carry a frame index")
    order = np.argsort(t_s)
    return np.interp(t, np.asarray(t_s)[order], np.asarray(f_s, dtype=float)[order])


def ego_speed_at(clip: tier3.Tier3Clip, t: float, h: float = 0.1) -> float:
    """Ego speed at ``t`` from the reconstructed poses, a central difference
    over ``±h`` clipped to the ego track."""
    a, b = max(t - h, clip.ego_t[0]), min(t + h, clip.ego_t[-1])
    if b <= a:
        return 0.0
    return float(np.linalg.norm(clip.ego_pose_at(b)[0] - clip.ego_pose_at(a)[0]) / (b - a))


def covered_horizon(clip: tier3.Tier3Clip, anchor_t: float,
                    horizon_s: float = HORIZON_S) -> float:
    """The scored horizon: the full ``horizon_s`` if the ego track covers it,
    else the covered span floored to the 0.1 s grid."""
    if clip.ego_t[-1] >= anchor_t + horizon_s:
        return horizon_s
    return float(np.floor((clip.ego_t[-1] - anchor_t) * 10 - 1e-6) / 10)


def scoring_window(clip: tier3.Tier3Clip, uuid: str, anchor_t: float,
                   horizon_s: float) -> tier3.CrashWindow:
    """The frozen window at the cut, dying tracks carried for ``MAX_CARRY_S``."""
    w = clip.window_at(anchor_t, horizon_s=horizon_s, dt=DT, uuid=uuid,
                       window_idx=0, event_t=-anchor_t)
    return tier3.extrapolate_dying_tracks(w, max_carry_s=MAX_CARRY_S)


def full_brake_plan(v0: float, window: tier3.CrashWindow) -> np.ndarray:
    return ck.constant_decel_plan(v0, decel=FULL_BRAKE_DECEL_MS2, n=len(window.t),
                                  dt=DT, path_xy=window.ego_xy)


def model_plan(xy: np.ndarray, window: tier3.CrashWindow) -> np.ndarray:
    """A model's 40-step plan (first step 0.1 s after the cut) on the window
    grid: prepend the cut's origin and truncate to the covered horizon."""
    return np.vstack([[0.0, 0.0], np.asarray(xy, dtype=float)])[:len(window.t)]


def check(plan_xy: np.ndarray, window: tier3.CrashWindow,
          tol: float = CONTACT_TOLERANCE_M) -> ck.CrashVerdict:
    return ck.check_plan(plan_xy, window.agents, recorded_xy=window.ego_xy,
                         dt=DT, contact_tolerance_m=tol)


def score_window(window: tier3.CrashWindow, v0: float,
                 plans: Mapping[str, np.ndarray],
                 tol: float = CONTACT_TOLERANCE_M) -> dict:
    """Score the recorded path, the full brake and every model plan in
    ``plans`` (already on the window grid) at one fixed threshold."""
    out: dict = {}
    rows = {"recorded": window.ego_xy, "full_brake": full_brake_plan(v0, window), **plans}
    for name, xy in rows.items():
        v = check(xy, window, tol)
        out[f"{name}_verdict"] = v.verdict
        out[f"{name}_min_gap"] = round(float(v.min_distance_m), 2)
        if name == "recorded":
            out["rec_contact_s"] = v.first_contact_s
    return out


@dataclass
class CutCheck:
    """What one candidate cut looks like to the anchor searches."""
    anchor_t: float
    horizon_s: float
    v0_ms: float
    recorded: ck.CrashVerdict
    full_brake: ck.CrashVerdict

    @property
    def reject(self) -> str:
        """Empty when the cut is usable, else why not."""
        if self.recorded.verdict == "pass":
            return "recon_misses_contact"
        if (self.recorded.first_contact_s or 0.0) < MIN_CONTACT_AFTER_CUT_S:
            return "contact_at_cut"
        if self.full_brake.verdict != "pass":
            return "brake_crashes"
        return ""


def check_cut(clip: tier3.Tier3Clip, uuid: str, anchor_t: float,
              tol: float = CONTACT_TOLERANCE_M) -> CutCheck | None:
    """Recorded and full-brake verdicts at one cut; None when the ego track
    covers less than ``INPUT_S`` before it (the model input) or less than
    ``MIN_HORIZON_S`` after it."""
    if anchor_t < clip.ego_t[0] + INPUT_S:
        return None
    hz = covered_horizon(clip, anchor_t)
    if hz < MIN_HORIZON_S:
        return None
    try:
        w = scoring_window(clip, uuid, anchor_t, hz)
    except tier3.Tier3CoverageError:
        hz = round(hz - DT, 1)
        if hz < MIN_HORIZON_S:
            return None
        w = scoring_window(clip, uuid, anchor_t, hz)
    v0 = ego_speed_at(clip, anchor_t)
    return CutCheck(anchor_t, hz, round(v0, 2), check(w.ego_xy, w, tol),
                    check(full_brake_plan(v0, w), w, tol))


def driver_braking(clip: tier3.Tier3Clip, t: float) -> bool:
    return (ego_speed_at(clip, t - REACT_LOOK_S) - ego_speed_at(clip, t)) / REACT_LOOK_S >= REACT_DECEL_MS2


def _search(clip, uuid, cuts, tol, check_driver):
    """Walk ``cuts`` latest first; return (CutCheck, "") for the first usable
    one, else (None, reason at the earliest cut tried)."""
    reasons = []
    for t in cuts:
        if t < clip.ego_t[0] + max(REACT_LOOK_S, INPUT_S):
            reasons.append("no_ego_data")
            continue
        if check_driver and driver_braking(clip, t):
            reasons.append("driver_braking")
            continue
        c = check_cut(clip, uuid, t, tol)
        if c is None:
            reasons.append("recon_too_short")
            continue
        if c.reject:
            reasons.append(c.reject)
            continue
        return c, ""
    return None, (reasons[-1] if reasons else "no_anchor")


def _grid(latest_s: float, earliest_s: float) -> list[float]:
    """Cuts from ``-latest_s`` back to ``-earliest_s`` on the 0.1 s grid."""
    return [-k / 10 for k in range(int(round(latest_s * 10)), int(round(earliest_s * 10)) + 1)]


def propose_anchor(clip: tier3.Tier3Clip, uuid: str, alert_t: float,
                   tol: float = CONTACT_TOLERANCE_M) -> tuple[CutCheck | None, str]:
    """The rule: latest usable cut after the alert floor, inside ``BAND_S``."""
    lo = max(np.ceil((alert_t + ALERT_DWELL_S) * 10 - 1e-9) / 10, -BAND_S[1])
    if lo > -BAND_S[0]:
        return None, "alert_too_late"
    return _search(clip, uuid, _grid(BAND_S[0], -lo), tol, check_driver=True)


def mine_anchor(clip: tier3.Tier3Clip, uuid: str,
                tol: float = CONTACT_TOLERANCE_M) -> tuple[CutCheck | None, str]:
    """Review candidates: latest usable cut in ``MINE_BAND_S``, alert and
    driver checks off — a reviewer decides whether the hazard is visible."""
    return _search(clip, uuid, _grid(*MINE_BAND_S), tol, check_driver=False)


def latest_valid_at_or_before(clip: tier3.Tier3Clip, uuid: str, anchor_t: float,
                              tol: float = CONTACT_TOLERANCE_M) -> CutCheck | None:
    """A reviewer's cut if full brake clears there, else the latest earlier one
    that does (how a re-cut or a rebuilt reconstruction keeps its clip)."""
    for t in _grid(-anchor_t, BAND_S[1]):
        if t < clip.ego_t[0] + INPUT_S:
            return None
        c = check_cut(clip, uuid, t, tol)
        if c is not None and c.full_brake.verdict == "pass":
            return c
    return None
