"""Score plans against staged crash windows — the model side of the bench (#199).

The self-test (:mod:`selftest`) asks whether the *recorded* trajectory crashes.
This module asks the same question of any other plan — a model's dumped
prediction, or a kinematic control — and keeps ADE beside the verdict so every
row of the bench table is commensurable with the ADE grid.

Two contracts meet here and must agree on a frame:

* the staged :class:`~.tier3.CrashWindow`: x forward / y left, origin at the
  anchor pose, 10 Hz grid ``t = 0 .. horizon``;
* the prediction dump written by ``viz.adapters.write_prediction_dump``:
  64 anchor-frame steps at ``t = 0.1 .. 6.4`` stored in the manifest's
  window-start frame. :func:`plan_from_dump` undoes that with the manifest's
  own ``present`` poses, so the transform composes with the writer's inverse
  by construction, and prepends the anchor point so the plan sits on the
  window grid.

The metric table is a registry, not a fixed set: every entry takes
``(plan_xy, window, **thresholds)`` and returns a flat dict of columns, so a
new NavSim-style metric (time-to-impact, comfort, drivable area once a map
exists) is one more function.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Sequence

import numpy as np

from . import check as ck
from .tier3 import CrashWindow, DT

DUMP_LEN = 64            # steps in a prediction dump, 0.1 .. 6.4 s
DUMP_DT = 0.1

# --------------------------------------------------------------------------
# plans
# --------------------------------------------------------------------------


def initial_speed(window: CrashWindow) -> float:
    """Speed at the anchor from the recorded path's first step — the same
    estimate the self-test's full-brake control uses."""
    if len(window.t) < 2:
        return 0.0
    return float(np.linalg.norm(window.ego_xy[1] - window.ego_xy[0]) / window.dt)


def plan_recorded(window: CrashWindow) -> np.ndarray:
    return np.asarray(window.ego_xy, dtype=float)


def plan_full_brake(window: CrashWindow,
                    decel: float = ck.FULL_BRAKE_DECEL_MS2) -> np.ndarray:
    return ck.constant_decel_plan(initial_speed(window), decel=decel,
                                  n=len(window.t), dt=window.dt,
                                  path_xy=window.ego_xy)


def plan_constant_velocity(window: CrashWindow) -> np.ndarray:
    """Along the recorded path at the anchor speed — zero deceleration."""
    return ck.constant_decel_plan(initial_speed(window), decel=0.0,
                                  n=len(window.t), dt=window.dt,
                                  path_xy=window.ego_xy)


def _quat_to_yaw(q: np.ndarray) -> float:
    qx, qy, qz, qw = (float(v) for v in q[:4])
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def window_start_to_anchor(xy_window_start: np.ndarray,
                           present: np.ndarray) -> np.ndarray:
    """Inverse of ``viz.adapters.prediction_to_window_start``: strip the t0 pose
    (``present[-1]``, quaternion ``[qx, qy, qz, qw]``) back off a window-start
    trajectory, leaving anchor-frame x forward / y left."""
    xy = np.asarray(xy_window_start, dtype=np.float64)
    pres = np.asarray(present, dtype=np.float64)
    yaw = _quat_to_yaw(pres[-1, 3:7])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return (xy - pres[-1, :2]) @ R


def continue_at_final_velocity(xy: np.ndarray, n_target: int,
                               tail_span_m: float = 2.0) -> np.ndarray:
    """Extend a ``(K, 2)`` path to ``n_target`` points by holding its final
    speed and heading (the same convention ``check.constant_decel_plan`` uses
    to run a kinematic control off the end of the recorded path).

    The heading is read from the path's last ``tail_span_m`` of arc length (or
    the whole path if shorter) rather than the last two raw samples, so a
    near-stationary tail's centimetre jitter does not send the continuation
    sideways. A path shorter than 2 points, or one with no extent, continues
    at its last point (zero speed).
    """
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) >= n_target:
        return xy[:n_target]
    if len(xy) == 0:
        return np.zeros((n_target, 2))
    if len(xy) == 1:
        return np.vstack([xy, np.tile(xy[-1], (n_target - 1, 1))])
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    back = np.cumsum(seg[::-1])[::-1]
    k = int(np.argmax(back <= tail_span_m)) if (back <= tail_span_m).any() else len(xy) - 1
    k = max(min(k, len(xy) - 2), 0)
    step = (xy[-1] - xy[k]) / max(len(xy) - 1 - k, 1)   # per-sample velocity over the tail
    extra = np.arange(1, n_target - len(xy) + 1)[:, None] * step + xy[-1]
    return np.vstack([xy, extra])


def anchor_steps_to_window(xy_anchor: np.ndarray, window: CrashWindow,
                           step_dt: float = DUMP_DT,
                           continue_past_end: bool = False) -> np.ndarray:
    """Put a ``(K, 2)`` anchor-frame trajectory sampled at ``step_dt``
    (first sample at ``t = step_dt``) onto the window's grid, which starts at
    the anchor itself.

    A window horizon longer than the trajectory reaches is, by default,
    refused — a stretched out-of-band window cannot be scored from a 6.4 s
    dump. Pass ``continue_past_end`` (the sliding-commit protocol's "impact
    plus 1.5 s" horizon, #278) to continue the plan at its final speed and
    heading instead, matching how the kinematic controls already run off the
    end of the recorded path.
    """
    xy = np.asarray(xy_anchor, dtype=np.float64)
    n = len(window.t)
    if abs(window.dt - step_dt) > 1e-9:
        raise ValueError(
            f"{window.uuid}: window grid {window.dt:.3f} s does not match the "
            f"trajectory's {step_dt:.3f} s step; resample before scoring")
    if len(xy) < n - 1:
        if not continue_past_end:
            raise ValueError(
                f"{window.uuid}: window horizon {window.horizon_s:.1f} s needs "
                f"{n - 1} steps but the trajectory has {len(xy)} "
                f"({len(xy) * step_dt:.1f} s)")
        xy = continue_at_final_velocity(xy, n - 1)
    return np.vstack([np.zeros((1, 2)), xy[:n - 1]])


def plan_from_dump(pred_xy_window_start: np.ndarray, present: np.ndarray,
                   window: CrashWindow, continue_past_end: bool = False) -> np.ndarray:
    """A dumped prediction, on the window grid in the window frame."""
    return anchor_steps_to_window(
        window_start_to_anchor(pred_xy_window_start, present), window,
        continue_past_end=continue_past_end)


def plan_from_manifest_gt(present: np.ndarray, future: np.ndarray,
                          window: CrashWindow,
                          continue_past_end: bool = False) -> np.ndarray:
    """The manifest's own recorded future, framed the way a dump would be.

    A control on the *bridge*, not on any model: if this differs from the
    staged ``window.ego_xy`` by more than reconstruction smoothing, the dump
    frame and the tier3 window frame disagree and every model row is wrong."""
    from badas_autonomy.core.data.representations import repr_B_agent_xy
    xy = repr_B_agent_xy(np.asarray(present, dtype=np.float64),
                         np.asarray(future, dtype=np.float64))
    return anchor_steps_to_window(xy[len(present):], window,
                                  continue_past_end=continue_past_end)


# --------------------------------------------------------------------------
# metrics — each: (plan_xy, window, **thresholds) -> flat dict
# --------------------------------------------------------------------------

Metric = Callable[..., dict]


def metric_crash(plan_xy: np.ndarray, window: CrashWindow, *,
                 contact_tolerance_m: float = ck.CONTACT_TOLERANCE_M,
                 escape_threshold_m: float = ck.ESCAPE_THRESHOLD_M,
                 ego_length_m: float = ck.EGO_LENGTH_M,
                 ego_width_m: float = ck.EGO_WIDTH_M,
                 is_recorded: bool = False, **_) -> dict:
    """NavSim's no-collision test over the recorded agent boxes, plus the
    lateral-escape flag measured from the recorded path. The recorded path
    itself gets no escape flag — it cannot depart from itself."""
    v = ck.check_plan(np.asarray(plan_xy, dtype=float), window.agents,
                      recorded_xy=None if is_recorded else window.ego_xy,
                      ego_length=ego_length_m, ego_width=ego_width_m,
                      dt=window.dt, contact_tolerance_m=contact_tolerance_m,
                      escape_threshold_m=escape_threshold_m)
    return v.to_dict()


def metric_ade(plan_xy: np.ndarray, window: CrashWindow, **_) -> dict:
    """Displacement from the recorded path on the window's own grid (the
    anchor point is shared, so it is left out of the mean)."""
    d = np.linalg.norm(np.asarray(plan_xy, dtype=float) - window.ego_xy, axis=1)
    out = {"ade_m": float(d[1:].mean()) if len(d) > 1 else 0.0,
           "fde_m": float(d[-1])}
    for sec in (1.0, 2.0, 3.0):
        k = int(round(sec / window.dt))
        if k < len(d):
            out[f"ade_{sec:g}s_m"] = float(d[1:k + 1].mean())
    return out


def metric_time_to_impact(plan_xy: np.ndarray, window: CrashWindow, **_) -> dict:
    """Where the plan is when the label says the recorded crash happened."""
    if window.event_t is None:
        return {"event_t_s": None}
    return {"event_t_s": float(window.event_t)}


METRICS: dict[str, Metric] = {
    "crash": metric_crash,
    "ade": metric_ade,
    "event": metric_time_to_impact,
}


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------


def score_plan(name: str, plan_xy: np.ndarray, window: CrashWindow,
               thresholds: dict | None = None,
               metrics: Sequence[str] | None = None,
               is_recorded: bool = False) -> dict:
    """One ledger row: every registered metric's columns for one plan on one
    window, prefixed with the identifiers the table joins on."""
    thr = dict(thresholds or {})
    row = {"uuid": window.uuid, "window_idx": window.window_idx, "plan": name,
           "horizon_s": float(window.horizon_s)}
    for m in (metrics or METRICS):
        row.update(METRICS[m](plan_xy, window, is_recorded=is_recorded, **thr))
    return row


def summarise(rows: Sequence[dict]) -> list[dict]:
    """Per-plan table: crash rate, flag rate, mean ADE, mean min distance."""
    by_plan: dict[str, list[dict]] = {}
    for r in rows:
        by_plan.setdefault(r["plan"], []).append(r)
    out = []
    for plan, rs in by_plan.items():
        n = len(rs)
        verdicts = Counter(r.get("verdict") for r in rs)
        dmin = [r["min_distance_m"] for r in rs if r.get("min_distance_m") is not None]
        out.append({
            "plan": plan, "n": n,
            "n_crash": verdicts.get("crash", 0),
            "n_pass": verdicts.get("pass", 0),
            "n_flagged": verdicts.get("flagged", 0),
            "crash_rate": verdicts.get("crash", 0) / n if n else None,
            "no_crash_rate": (n - verdicts.get("crash", 0)) / n if n else None,
            "ade_m": float(np.mean([r["ade_m"] for r in rs])) if n else None,
            "fde_m": float(np.mean([r["fde_m"] for r in rs])) if n else None,
            "min_distance_m_median": float(np.median(dmin)) if dmin else None,
        })
    return out
