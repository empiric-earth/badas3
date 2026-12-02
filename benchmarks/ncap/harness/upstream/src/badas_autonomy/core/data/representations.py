"""Trajectory representations and target-set slicing.

Convert v3 manifest poses (present 20 frames + future 64 frames @ 10 Hz) into
one of several candidate trajectory representations:

  A — (x, y) in absolute world frame
  B — (x, y) in agent frame (anchored at last present frame)
  C — (x, y, ẋ, ẏ) phase-space in agent frame
  E — (a, κ) unicycle controls from raw numerical differentiation
  Es — (a, κ) unicycle from Tikhonov-smoothed xy (Alpamayo-R1 / π0.5 style)
  El — (a, κ) unicycle from a smoothing-spline LSQ fit
  F — (x, y, sin yaw, cos yaw) agent frame
  G — full SE(3) in agent frame: (x, y, z, roll, pitch, sin yaw, cos yaw)

Plus `TARGET_SETS` (V1-V4) declaring which of the 84 joint timesteps the loss
runs over. `transform(present, future, rep)` returns the (T, D) tensor.

Native implementation — no legacy `stage2.*` imports.
"""
from __future__ import annotations
import numpy as np


def _quat_to_yaw(q: np.ndarray) -> np.ndarray:
    """Quaternion [qx,qy,qz,qw] → yaw (radians). Vectorized over leading dims."""
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return np.arctan2(siny, cosy)


def _quat_to_rpy(q: np.ndarray) -> np.ndarray:
    """Quaternion [qx,qy,qz,qw] → ZYX Tait-Bryan (roll, pitch, yaw) in radians.
    Returns shape (..., 3). Pitch is clamped to avoid singularity at +/- pi/2.
    """
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr, cosr)
    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny, cosy)
    return np.stack([roll, pitch, yaw], axis=-1)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 for [qx,qy,qz,qw] convention. Vectorized."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack([x, y, z, w], axis=-1)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., :3] = -out[..., :3]
    return out


def _world_to_agent(xy: np.ndarray, yaw_anchor: float, xy_anchor: np.ndarray) -> np.ndarray:
    """Rotate xy from world frame into agent frame anchored at xy_anchor with heading yaw_anchor."""
    c, s = np.cos(-yaw_anchor), np.sin(-yaw_anchor)
    R = np.array([[c, -s], [s, c]])
    return (xy - xy_anchor) @ R.T


def repr_A_world_xy(present: np.ndarray, future: np.ndarray) -> np.ndarray:
    """A: (x, y) in absolute world frame. Shape (84, 2)."""
    p_xy = present[:, :2]
    f_xy = future[:, :2]
    return np.concatenate([p_xy, f_xy], axis=0).astype(np.float32)


def repr_B_agent_xy(present: np.ndarray, future: np.ndarray) -> np.ndarray:
    """B: (x, y) in agent frame (anchored at last present, x = forward)."""
    anchor = present[-1]  # t=0
    xy_anchor = anchor[:2]
    yaw_anchor = _quat_to_yaw(anchor[3:])
    all_xy = np.concatenate([present[:, :2], future[:, :2]], axis=0)
    return _world_to_agent(all_xy, yaw_anchor, xy_anchor).astype(np.float32)


def repr_C_agent_xy_vxy(present: np.ndarray, future: np.ndarray, dt: float = 0.1) -> np.ndarray:
    """C: (x, y, ẋ, ẏ) in agent frame. Phase-space."""
    xy = repr_B_agent_xy(present, future)            # (84, 2)
    vxy = np.gradient(xy, dt, axis=0).astype(np.float32)
    return np.concatenate([xy, vxy], axis=1)         # (84, 4)


def repr_E_unicycle(present: np.ndarray, future: np.ndarray, dt: float = 0.1) -> np.ndarray:
    """E: (a, κ) unicycle controls. Alpamayo-style.
    a = longitudinal acceleration; κ = curvature (= ψ̇ / v).
    """
    xy = repr_B_agent_xy(present, future)            # (84, 2)
    # speed v[t] from per-step xy delta
    dxy = np.gradient(xy, dt, axis=0)
    v = np.linalg.norm(dxy, axis=1) + 1e-6
    a = np.gradient(v, dt, axis=0)
    # heading from xy gradient
    psi = np.arctan2(dxy[:, 1], dxy[:, 0])
    # unwrap heading to avoid discontinuities
    psi = np.unwrap(psi)
    psi_dot = np.gradient(psi, dt, axis=0)
    kappa = psi_dot / v
    return np.stack([a, kappa], axis=1).astype(np.float32)  # (84, 2)


# Cache the Tikhonov smoother factorization keyed by (T, lam). The matrix is
# the same for every clip of a given length so we factorize once.
_TIKH_CACHE = {}


def _tikh_smooth_1d(x: np.ndarray, lam: float) -> np.ndarray:
    """Tikhonov-smoothed signal: argmin_y ||y - x||^2 + lam * ||D2 y||^2,
    where D2 is the second-difference matrix. Closed form:
        y = (I + lam * D2^T D2)^{-1} x
    Returns shape == x.shape (works on 1-D arrays; vectorize externally).
    """
    T = len(x)
    key = (T, float(lam))
    if key not in _TIKH_CACHE:
        from scipy.linalg import cho_factor
        # D2 is (T-2) x T, second-difference operator
        D2 = np.zeros((T - 2, T), dtype=np.float64)
        for i in range(T - 2):
            D2[i, i]     =  1.0
            D2[i, i + 1] = -2.0
            D2[i, i + 2] =  1.0
        A = np.eye(T) + lam * D2.T @ D2
        _TIKH_CACHE[key] = cho_factor(A)
    from scipy.linalg import cho_solve
    return cho_solve(_TIKH_CACHE[key], x.astype(np.float64)).astype(x.dtype)


def repr_El_unicycle_spline(present: np.ndarray, future: np.ndarray,
                            dt: float = 0.1, smooth: float = 0.5,
                            v_floor: float = 0.5, kappa_max: float = 0.5,
                            a_max: float = 5.0) -> np.ndarray:
    """El: (a, κ) unicycle controls via smoothing-spline fit to xy.

    This is the closer match to Alpamayo's "least-squares with Tikhonov
    regularization": fit a smoothing spline x(t), y(t) (penalize roughness
    via the s parameter of scipy.UnivariateSpline), then derive
        v(t) = sqrt(x'² + y'²)
        ψ(t) = atan2(y', x')
        a(t) = v'(t)
        κ(t) = (x' y'' - y' x'') / v³           (signed-curvature formula)
    All derivatives come from the spline ANALYTICALLY — no numerical
    differentiation of noisy samples. Same downstream stabilization as Es
    (v_floor, κ clip, a clip).
    """
    from scipy.interpolate import UnivariateSpline
    xy = repr_B_agent_xy(present, future)  # (84, 2)
    T = len(xy); t = np.arange(T) * dt
    # Smoothing spline parameter s sets the L2 fit error budget. With T=84
    # points and ~10 cm typical noise, s ~ T*(0.1)^2 = 0.84 is a starting
    # point; tunable. We use `smooth` as a multiplier.
    s_param = max(smooth * T * (0.1 ** 2), 1e-4)
    sx = UnivariateSpline(t, xy[:, 0], k=4, s=s_param)
    sy = UnivariateSpline(t, xy[:, 1], k=4, s=s_param)
    xd  = sx.derivative(1)(t);  yd  = sy.derivative(1)(t)
    xdd = sx.derivative(2)(t);  ydd = sy.derivative(2)(t)
    v = np.sqrt(xd * xd + yd * yd)
    # Acceleration from time-derivative of speed (chain rule via spline).
    a = (xd * xdd + yd * ydd) / np.maximum(v, v_floor)
    # Signed curvature, standard formula.
    kappa = (xd * ydd - yd * xdd) / (np.maximum(v, v_floor) ** 3)
    # Stabilization (same as Es): clip extreme controls; saturation is rare
    # when targets come from spline fit but we keep it as a safety net.
    kappa = np.clip(kappa, -kappa_max, kappa_max)
    a = np.clip(a, -a_max, a_max)
    return np.stack([a, kappa], axis=1).astype(np.float32)


def repr_Es_unicycle_smooth(present: np.ndarray, future: np.ndarray,
                            dt: float = 0.1, lam: float = 5.0,
                            v_floor: float = 0.5, kappa_max: float = 0.5,
                            a_max: float = 5.0
                            ) -> np.ndarray:
    """Es: (a, κ) unicycle controls derived from Tikhonov-SMOOTHED xy.

    The Alpamayo-R1 / π0.5 papers explicitly switch to smoothed control
    targets because raw numerical differentiation of (x, y) — what
    repr_E_unicycle does — amplifies high-frequency sensor/label noise that
    a velocity-field model (Flow Matching) then has to memorize.

    Two stabilization layers beyond raw E:
      (1) Tikhonov-smooth xy / v / ψ before differentiating (λ controls
          strength; λ=5 trades a ~3 cm xy fit error for much smoother
          controls).
      (2) κ-stabilization: κ = ψ̇ / v blows up at v ≈ 0 (parked/slow vehicle).
          We floor the divisor at v_floor m/s and clip κ to ±kappa_max
          (= 0.5 corresponds to a 2 m turn radius — already tighter than
          any realistic vehicle). Without this stats showed std(κ) ~ 876
          across the training set, dominated by stopped-vehicle frames;
          after clipping it drops to O(0.05) and FM can actually learn it.
    """
    xy = repr_B_agent_xy(present, future)            # (84, 2)
    # Smooth each axis independently
    xy_s = np.stack([_tikh_smooth_1d(xy[:, 0], lam),
                     _tikh_smooth_1d(xy[:, 1], lam)], axis=1)
    dxy = np.gradient(xy_s, dt, axis=0)
    v = np.linalg.norm(dxy, axis=1)
    # Smooth v before differentiating again (the double-gradient is the
    # noisiest part in the raw version).
    v_s = _tikh_smooth_1d(v, lam)
    a = np.gradient(v_s, dt, axis=0)
    psi = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
    psi_s = _tikh_smooth_1d(psi, lam)
    psi_dot = np.gradient(psi_s, dt, axis=0)
    # κ stabilization (see docstring)
    v_safe = np.maximum(v_s, v_floor)
    kappa = np.clip(psi_dot / v_safe, -kappa_max, kappa_max)
    a = np.clip(a, -a_max, a_max)
    return np.stack([a, kappa], axis=1).astype(np.float32)  # (84, 2)


def repr_F_agent_xy_yaw(present: np.ndarray, future: np.ndarray) -> np.ndarray:
    """F: (x, y, sin(yaw_rel), cos(yaw_rel)) in agent frame.

    Yaw is encoded as (sin, cos) to avoid the ±pi wrap-around discontinuity —
    earlier (x,y,yaw) version was *worse than random init* (ADE > 14 m at step
    10k) because the model paid a huge L1 penalty whenever target and pred
    straddled the wrap point.
    """
    anchor = present[-1]
    yaw_anchor = _quat_to_yaw(anchor[3:])
    xy = repr_B_agent_xy(present, future)            # (84, 2)
    all_yaw = _quat_to_yaw(np.concatenate([present[:, 3:], future[:, 3:]], axis=0))
    yaw_rel = all_yaw - yaw_anchor                    # raw (may exceed pi, fine for sin/cos)
    sin_y = np.sin(yaw_rel)
    cos_y = np.cos(yaw_rel)
    return np.concatenate([xy, sin_y[:, None], cos_y[:, None]],
                          axis=1).astype(np.float32)   # (84, 4)


def repr_G_se3(present: np.ndarray, future: np.ndarray) -> np.ndarray:
    """G: (x, y, z, roll, pitch, sin_yaw, cos_yaw) — full SE(3) in agent frame.

    Yaw is encoded as (sin, cos) to avoid the ±pi wrap-around (same fix as F).
    Roll/pitch are tiny for normal driving and don't wrap in practice, so they
    stay as raw angles. Total D = 7.
    """
    anchor = present[-1]
    xy_anchor = anchor[:2]
    z_anchor = anchor[2]
    yaw_anchor = _quat_to_yaw(anchor[3:])
    q_anchor = anchor[3:]

    all_pose = np.concatenate([present, future], axis=0)               # (84, 7)
    xy_agent = _world_to_agent(all_pose[:, :2], yaw_anchor, xy_anchor)  # (84, 2)
    z_rel = (all_pose[:, 2] - z_anchor)[:, None]                       # (84, 1)

    q_world = all_pose[:, 3:]                                          # (84, 4)
    q_rel = _quat_mul(_quat_conj(q_anchor)[None, :], q_world)           # (84, 4)
    rpy = _quat_to_rpy(q_rel)                                          # (84, 3) raw r, p, y
    rp = rpy[:, :2]                                                    # (84, 2)
    sin_y = np.sin(rpy[:, 2])[:, None]
    cos_y = np.cos(rpy[:, 2])[:, None]
    return np.concatenate([xy_agent, z_rel, rp, sin_y, cos_y],
                          axis=1).astype(np.float32)                    # (84, 7)


REPRESENTATIONS = {
    "A": (repr_A_world_xy,    2, "(x,y) world"),
    "B": (repr_B_agent_xy,    2, "(x,y) agent"),
    "C": (repr_C_agent_xy_vxy, 4, "(x,y,vx,vy) agent"),
    "E": (repr_E_unicycle,    2, "(a,kappa) unicycle"),
    "Es": (repr_Es_unicycle_smooth, 2, "(a,kappa) unicycle, Tikhonov-smoothed targets"),
    "El": (repr_El_unicycle_spline, 2, "(a,kappa) via smoothing-spline LSQ"),
    "F": (repr_F_agent_xy_yaw, 4, "(x,y,sin_yaw,cos_yaw) agent"),
    "G": (repr_G_se3,         7, "(x,y,z,roll,pitch,sin_yaw,cos_yaw) agent SE(3)"),
}

# Target-set slicing: which timesteps of the (84, D) joint tensor contribute to loss
TARGET_SETS = {
    "V1": {"slice": slice(0, 84),  "present_w": 1.0, "future_w": 1.0, "desc": "joint present+future"},
    "V2": {"slice": slice(20, 84), "present_w": 0.0, "future_w": 1.0, "desc": "future-only"},
    "V3": {"slice": slice(0, 84),  "present_w": 0.1, "future_w": 1.0, "desc": "future + present aux"},
    "V4": {"slice": slice(0, 20),  "present_w": 1.0, "future_w": 0.0, "desc": "present-only"},
}


def transform(present: np.ndarray, future: np.ndarray, rep: str) -> np.ndarray:
    """Apply chosen representation. Returns (84, D)."""
    fn, _, _ = REPRESENTATIONS[rep]
    return fn(present, future)


def target_dim(rep: str) -> int:
    return REPRESENTATIONS[rep][1]


__all__ = [
    "REPRESENTATIONS", "TARGET_SETS", "transform", "target_dim",
    "repr_A_world_xy", "repr_B_agent_xy", "repr_C_agent_xy_vxy",
    "repr_E_unicycle", "repr_Es_unicycle_smooth", "repr_El_unicycle_spline",
    "repr_F_agent_xy_yaw", "repr_G_se3",
]
