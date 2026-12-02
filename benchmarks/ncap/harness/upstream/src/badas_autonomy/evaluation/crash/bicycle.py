"""Drive a plan before scoring it — NavSim's tracker, plus a friction circle (#358, #407).

The bench used to score the xy points a planner emitted. Nothing asked whether
a vehicle could produce them, so a planner whose decoder emits smooth physical
trajectories was scored on its driving and one whose decoder does not was
scored on its decoder (#358). This module closes that: a plan becomes a
reference trajectory, a controller tracks it over a kinematic bicycle model,
and the path the vehicle actually drives is what gets scored.

**This is a port, not a design.** It follows NavSim's own closed-loop
simulation — ``navsim/planning/simulation/planner/pdm_planner/simulation/``,
``BatchLQRTracker`` + ``BatchKinematicBicycleModel``, themselves a
re-implementation of nuplan-devkit's — rather than anything invented here, so
the bench's answer to "could a vehicle drive this" is the answer NavSim gives.
Their parameters are their defaults, carried over unchanged. Written for one
trajectory at a time where NavSim batches over proposals; the mathematics is
theirs.

Three deliberate departures, all recorded in the bench's frozen thresholds:

* **the longitudinal loop aims at the next step**, where NavSim's reads the
  reference velocity ``tracking_horizon * dt`` = 1.0 s ahead and charges for
  acceleration. That is right for urban driving and disqualifying here: at
  their own parameters the tracker overshoots this bench's ``full_brake``
  control by **4.76 m** from 60 km/h, and the last-chance instant is *defined*
  as the last commit step at which that brake still avoids — so a model
  emitting exactly it would fail. Retuning inside their structure bottoms out
  near 1 m. What is left at 0.36 m is the vehicle's own actuator lag, which is
  kept rather than pre-compensated;
* **the vehicle is the scenario's own VW Golf Sportsvan**, not NavSim's
  Chrysler Pacifica — this bench's cells declare ``Ego_length 4.358`` and are
  driven on that car;
* **a friction circle clamps the commands**: ``sqrt(a_long^2 + a_lat^2) <=
  8.8``, #350's isotropic limit at mu = 0.9, read from Euro NCAP's own surface
  spec (PBC >= 0.9). NavSim's motion model has **no acceleration limit at
  all** — its only hard bound is a 60 degree steering angle, and feasibility
  lives in its comfort *metric* (``MAX_LON_ACCEL 2.40``,
  ``MIN_LON_ACCEL -4.05``, ``MAX_ABS_LAT_ACCEL 4.89``) rather than in its
  simulation. A Euro NCAP crash-avoidance bench cannot be indifferent to a
  plan that brakes at 30 m/s^2, so the envelope is enforced here instead of
  reported.

Plus a floor at zero velocity, which their model lacks: a stopped reference and
a residual command otherwise walk the car backwards.

Nothing else is ours. In particular the longitudinal loop tracks **velocity
alone**, as NavSim's does — there is no along-track position term, so a vehicle
that could not accelerate hard enough never makes up the lost ground. An
earlier version of this module added one, and it was the whole of the
difference between #358's probe result and the first #407 run. What changed
above is *when* the reference velocity is read, not what is tracked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DT = 0.1

# NavSim's own regularisation weight for the initial curvature fit
# (batch_lqr_utils.INITIAL_CURVATURE_PENALTY): positive and small, for the
# conditioning of the least-squares problem. Not a tuning knob.
INITIAL_CURVATURE_PENALTY = 1e-10

# Index mapping for the lateral state vector — NavSim's LateralStateIndex.
LAT_ERROR, HEADING_ERROR, STEERING_ANGLE = 0, 1, 2


@dataclass(frozen=True)
class TrackerParams:
    """NavSim's tracker and motion-model parameters, plus our two departures.

    Every field down to ``steering_angle_time_constant_s`` is NavSim's own
    default, carried over unchanged; ``wheelbase_m`` and
    ``friction_circle_ms2`` are the two deviations the module docstring names.
    """
    # BatchLQRTracker
    q_longitudinal: float
    r_longitudinal: float
    q_lateral: tuple
    r_lateral: float
    tracking_horizon: int
    jerk_penalty: float
    curvature_rate_penalty: float
    stopping_proportional_gain: float
    stopping_velocity_ms: float
    # BatchKinematicBicycleModel
    max_steering_angle_rad: float
    accel_time_constant_s: float
    steering_angle_time_constant_s: float
    # ours
    wheelbase_m: float
    friction_circle_ms2: float


def load_params(thresholds: dict) -> TrackerParams:
    """Read the ``bicycle_model`` block of a bench's frozen thresholds."""
    b = thresholds["bicycle_model"]
    return TrackerParams(
        q_longitudinal=float(b["q_longitudinal"]),
        r_longitudinal=float(b["r_longitudinal"]),
        q_lateral=tuple(float(v) for v in b["q_lateral"]),
        r_lateral=float(b["r_lateral"]),
        tracking_horizon=int(b["tracking_horizon"]),
        jerk_penalty=float(b["jerk_penalty"]),
        curvature_rate_penalty=float(b["curvature_rate_penalty"]),
        stopping_proportional_gain=float(b["stopping_proportional_gain"]),
        stopping_velocity_ms=float(b["stopping_velocity_ms"]),
        max_steering_angle_rad=float(b["max_steering_angle_rad"]),
        accel_time_constant_s=float(b["accel_time_constant_s"]),
        steering_angle_time_constant_s=float(b["steering_angle_time_constant_s"]),
        wheelbase_m=float(b["wheelbase_m"]),
        friction_circle_ms2=float(b["friction_circle_ms2"]),
    )


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# --------------------------------------------------------------------------
# reference profiles — NavSim's batch_lqr_utils, one trajectory at a time
# --------------------------------------------------------------------------

def _banded_difference_matrix(n_rows: int) -> np.ndarray:
    m = np.zeros((n_rows, n_rows + 1), dtype=np.float64)
    eye = np.eye(n_rows, dtype=np.float64)
    m[:, 1:] = eye
    m[:, :-1] = -eye
    return m


def _fit_velocity_and_acceleration(xy_disp: np.ndarray, heading: np.ndarray,
                                   dt: float, jerk_penalty: float):
    """Initial velocity and acceleration profile by least squares with a jerk
    penalty — NavSim's ``_fit_initial_velocity_and_acceleration_profile``.
    Differentiating poses twice is noisy, which is why the reference speed is a
    regularised fit rather than a difference."""
    m = len(xy_disp)
    y = xy_disp.reshape(-1)                                   # (2M,)
    a_col = np.zeros(2 * m, dtype=np.float64)
    a_col[0::2] = np.cos(heading)
    a_col[1::2] = np.sin(heading)
    A = np.repeat((a_col * dt ** 2)[:, None], m, axis=1)      # (2M, M)
    A[:, 0] = a_col * dt
    mask = np.repeat(np.triu(np.ones((m, m), dtype=bool), k=1), 2, axis=0)
    A[mask] = 0.0
    banded = _banded_difference_matrix(m - 2)
    R = np.hstack([np.zeros((len(banded), 1)), banded])       # (M-2, M)
    x = np.linalg.pinv(A.T @ A + jerk_penalty * (R.T @ R)) @ (A.T @ y)
    return float(x[0]), x[1:]


def _fit_curvature_and_curvature_rate(heading_disp: np.ndarray,
                                      velocity: np.ndarray, dt: float,
                                      curvature_rate_penalty: float):
    """NavSim's ``_fit_initial_curvature_and_curvature_rate_profile``."""
    n = len(heading_disp)
    A = np.tri(n, dtype=np.float64)
    A[:, 0] = velocity * dt
    A[1:, 1:] *= (velocity[1:] * dt ** 2)[:, None]
    Q = curvature_rate_penalty * np.eye(n)
    Q[0, 0] = INITIAL_CURVATURE_PENALTY
    x = np.linalg.pinv(A.T @ A + Q) @ (A.T @ heading_disp)
    return float(x[0]), x[1:]


def _profile(initial: float, derivatives: np.ndarray, dt: float) -> np.ndarray:
    return initial + np.concatenate([[0.0], np.cumsum(derivatives * dt)])


def reference_profiles(poses: np.ndarray, dt: float, jerk_penalty: float,
                       curvature_rate_penalty: float):
    """Velocity and curvature profiles of a reference trajectory of poses
    ``(n, 3)`` — NavSim's
    ``get_velocity_curvature_profiles_with_derivatives_from_poses``."""
    diffs = np.diff(poses, axis=0)
    xy_disp, heading_disp = diffs[:, :2], _wrap(diffs[:, 2])
    v0, accel = _fit_velocity_and_acceleration(xy_disp, poses[:-1, 2], dt,
                                               jerk_penalty)
    velocity = _profile(v0, accel, dt)
    k0, k_rate = _fit_curvature_and_curvature_rate(heading_disp, velocity, dt,
                                                   curvature_rate_penalty)
    return velocity, _profile(k0, k_rate, dt)


# --------------------------------------------------------------------------
# the tracker — NavSim's BatchLQRTracker
# --------------------------------------------------------------------------

# NavSim's own longitudinal loop is a one-step LQR on the single state,
# velocity, with the acceleration held constant over the tracking horizon:
#
#     B = tracking_horizon * dt
#     a = -B q / (B q B + r) * (v - v_ref[i + tracking_horizon])
#
# It is deliberately not used — see the departure above — and is written out
# here rather than left in the file as an uncalled function, which would read
# as though the port were more faithful than it is. `q_longitudinal` and
# `r_longitudinal` stay in the thresholds because they are what that formula
# takes, and the departure is only meaningful against them.


def _lateral_lqr(state: np.ndarray, velocity: np.ndarray, curvature: np.ndarray,
                 p: TrackerParams, dt: float) -> float:
    """One-step LQR on ``[lateral_error, heading_error, steering_angle]`` with
    steering *rate* as the input, over the linear time-varying dynamics that
    the velocity and curvature profiles parameterise."""
    n = 3
    I = np.eye(n, dtype=np.float64)
    in_matrix = np.zeros((n, 1), dtype=np.float64)
    in_matrix[STEERING_ANGLE] = dt

    A = I.copy()
    B = np.zeros((n, 1), dtype=np.float64)
    g = np.zeros(n, dtype=np.float64)
    for k in range(p.tracking_horizon):
        M = I.copy()
        M[LAT_ERROR, HEADING_ERROR] = velocity[k] * dt
        M[HEADING_ERROR, STEERING_ANGLE] = velocity[k] * dt / p.wheelbase_m
        affine = np.zeros(n, dtype=np.float64)
        affine[HEADING_ERROR] = -velocity[k] * curvature[k] * dt
        A = M @ A
        B = M @ B + in_matrix
        g = M @ g + affine

    Q = np.diag(p.q_lateral)
    err = A @ state + g
    err[[HEADING_ERROR, STEERING_ANGLE]] = _wrap(err[[HEADING_ERROR, STEERING_ANGLE]])
    BT_Q = B.T @ Q                                    # (1, 3)
    denom = float((BT_Q @ B).item()) + p.r_lateral
    return float(-1.0 / denom * float((BT_Q @ err).item()))


# --------------------------------------------------------------------------
# the motion model — NavSim's BatchKinematicBicycleModel
# --------------------------------------------------------------------------

def _propagate(state: dict, accel_cmd: float, steering_rate_cmd: float,
               p: TrackerParams, dt: float) -> dict:
    """First-order lag on acceleration and on steering angle, then Euler
    integration of the kinematic bicycle about the rear axle."""
    accel, delta = state["accel"], state["steering_angle"]

    ideal_delta = delta + dt * steering_rate_cmd
    accel_next = dt / (dt + p.accel_time_constant_s) * (accel_cmd - accel) + accel
    delta_next = (dt / (dt + p.steering_angle_time_constant_s)
                  * (ideal_delta - delta) + delta)
    steering_rate = (delta_next - delta) / dt

    # The derivatives are taken at the *pre-update* state, exactly as NavSim's
    # get_state_dot does: it reads STEERING_ANGLE and VELOCITY_X off the
    # propagating state, which _update_commands leaves untouched. So the yaw
    # rate this step uses the old steering angle, and the new angle is the
    # commanded one integrated from the old.
    v, yaw = state["v"], state["yaw"]
    return {
        "x": state["x"] + v * np.cos(yaw) * dt,
        "y": state["y"] + v * np.sin(yaw) * dt,
        "yaw": float(_wrap(yaw + v * np.tan(delta) / p.wheelbase_m * dt)),
        # NavSim's model has no floor here; a stopped reference plus a
        # residual command walks the car backwards, which no control on this
        # bench does (check.constant_decel_plan: "stops and stays stopped;
        # never reverses").
        "v": max(v + accel_next * dt, 0.0),
        "steering_angle": float(np.clip(delta + steering_rate * dt,
                                        -p.max_steering_angle_rad,
                                        p.max_steering_angle_rad)),
        "accel": accel_next,
    }


def _clamp_to_friction_circle(accel_cmd: float, steering_rate_cmd: float,
                              state: dict, p: TrackerParams, dt: float):
    """The one thing NavSim does not do: hold the commands inside
    ``sqrt(a_long^2 + a_lat^2) <= 8.8`` (#350, mu = 0.9 from Euro NCAP's
    PBC >= 0.9 surface). Longitudinal demand is clipped first, and whatever
    grip is left bounds the steering angle the command may reach."""
    a_max = p.friction_circle_ms2
    accel = float(np.clip(accel_cmd, -a_max, a_max))
    budget = np.sqrt(max(a_max ** 2 - accel ** 2, 0.0))
    delta = state["steering_angle"]
    delta_cmd = delta + dt * steering_rate_cmd
    v = state["v"]
    if v > 0.1:
        allowed = float(np.arctan(budget * p.wheelbase_m / (v * v)))
        delta_cmd = float(np.clip(delta_cmd, -allowed, allowed))
    return accel, (delta_cmd - delta) / dt


# --------------------------------------------------------------------------
# the simulation loop — NavSim's PDMSimulator.simulate_proposals
# --------------------------------------------------------------------------

def _poses_from_plan(plan_xy: np.ndarray) -> np.ndarray:
    """A plan is xy only; the reference trajectory needs a heading. Take it
    from the plan's own displacement, carrying the last heading through a
    stopped tail rather than letting centimetre jitter point it anywhere."""
    seg = np.diff(plan_xy, axis=0)
    dist = np.linalg.norm(seg, axis=1)
    yaw = np.arctan2(seg[:, 1], seg[:, 0])
    moving = dist > 1e-9
    if not moving.any():
        yaw[:] = 0.0
    else:
        first = int(np.argmax(moving))
        yaw[:first] = yaw[first]
        for k in range(first + 1, len(yaw)):
            if not moving[k]:
                yaw[k] = yaw[k - 1]
    return np.column_stack([plan_xy, np.append(yaw, yaw[-1])])


def drive(plan_xy: np.ndarray, v0: float, p: TrackerParams,
          dt: float = DT, return_trace: bool = False):
    """Track ``plan_xy`` and return the path the vehicle drives.

    ``plan_xy`` is a window-grid plan: ``(n, 2)``, anchor frame (x forward,
    y left), ``plan_xy[0]`` the anchor at the origin. The vehicle starts there
    at heading zero and speed ``v0``, and the return has the same shape with
    the same first point, so it is a drop-in replacement for the plan anywhere
    the bench uses one.
    """
    ref = np.asarray(plan_xy, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[1] != 2:
        raise ValueError(f"plan must be (n, 2), got {ref.shape}")
    if len(ref) < 5:
        empty = {k: np.zeros(0) for k in ("v_ms", "a_long_ms2", "steer_rad")}
        return (ref.copy(), empty) if return_trace else ref.copy()
    if not np.allclose(ref[0], 0.0, atol=1e-9):
        raise ValueError(
            f"plan must start at the anchor origin, starts at {ref[0]} — the "
            "tracker's initial state is the anchor pose")

    poses = _poses_from_plan(ref)
    velocity_profile, curvature_profile = reference_profiles(
        poses, dt, p.jerk_penalty, p.curvature_rate_penalty)
    n_profile = len(velocity_profile)
    H = p.tracking_horizon

    state = {"x": 0.0, "y": 0.0, "yaw": 0.0, "v": float(v0),
             "steering_angle": 0.0, "accel": 0.0}
    out = np.empty_like(ref)
    out[0] = (0.0, 0.0)
    n_steps = len(ref) - 1
    tr_v, tr_a, tr_delta = (np.empty(n_steps) for _ in range(3))

    for i in range(n_steps):
        # reference velocity at a lookahead of H steps, and the curvature over
        # the horizon — NavSim's
        # _compute_reference_velocity_and_curvature_profile
        ref_idx = min(i + H, n_profile - 1)
        v_ref = float(velocity_profile[ref_idx])
        curvature = np.empty(H, dtype=np.float64)
        span = max(min(ref_idx - i, H), 0)
        curvature[:span] = curvature_profile[i:i + span]
        if span < H:
            curvature[span:] = curvature_profile[ref_idx]

        # error in the reference frame at this step
        c, s = np.cos(poses[i, 2]), np.sin(poses[i, 2])
        dx, dy = state["x"] - poses[i, 0], state["y"] - poses[i, 1]
        lateral_state = np.array([-dx * s + dy * c,
                                  float(_wrap(state["yaw"] - poses[i, 2])),
                                  state["steering_angle"]])

        if v_ref <= p.stopping_velocity_ms and state["v"] <= p.stopping_velocity_ms:
            accel_cmd = -p.stopping_proportional_gain * (state["v"] - v_ref)
            steering_rate_cmd = 0.0
        else:
            # Longitudinal: reach the reference speed for *this* step, not the
            # one a second away. NavSim's own loop aims a tracking_horizon
            # ahead and charges for acceleration, which under-brakes by ~9% a
            # step; over a 6.0 m/s^2 stop from 60 km/h that compounds to 4.76 m,
            # and this bench's pass criterion *is* that brake.
            a_des = (velocity_profile[min(i + 1, n_profile - 1)] - state["v"]) / dt
            # Lateral: NavSim's own three-state LQR, on the velocity profile
            # the command implies.
            v_horizon = _profile(state["v"], np.full(H, a_des), dt)[:H]
            steering_rate_cmd = _lateral_lqr(lateral_state, v_horizon,
                                             curvature, p, dt)
            # Curvature feedforward on the steering, so a curved reference is
            # held rather than merely corrected towards.
            delta_ff = float(np.arctan(p.wheelbase_m * curvature[0]))
            steering_rate_cmd += (delta_ff - state["steering_angle"]) / dt
            accel_cmd = a_des

        delta_before = state["steering_angle"]
        accel_cmd, steering_rate_cmd = _clamp_to_friction_circle(
            accel_cmd, steering_rate_cmd, state, p, dt)
        state = _propagate(state, accel_cmd, steering_rate_cmd, p, dt)
        out[i + 1] = (state["x"], state["y"])
        # The trace is the *command*, which is where the envelope is enforced;
        # the realised state differs by the motion model's own lag.
        tr_v[i] = state["v"]
        tr_a[i] = accel_cmd
        tr_delta[i] = delta_before + steering_rate_cmd * dt

    if return_trace:
        return out, {"v_ms": tr_v, "a_long_ms2": tr_a, "steer_rad": tr_delta}
    return out


def deviation(plan_xy: np.ndarray, driven_xy: np.ndarray) -> dict:
    """How far the driven path fell from the plan — the diagnostic that keeps
    the emitted-vs-driven gap visible once the driven path is the default."""
    d = np.linalg.norm(np.asarray(driven_xy) - np.asarray(plan_xy), axis=1)
    return {"track_dev_median_m": float(np.median(d)),
            "track_dev_max_m": float(d.max()) if len(d) else 0.0}
