"""Label construction from V3 manifest poses (faithful port of representations.py).

A V3 manifest row carries two pose arrays at 10 Hz, both (x, y, z, qx, qy, qz, qw)
with the quaternion in xyzw order:

    present_pose_ego  (20, 7)   t = -1.9 .. 0.0 s, row 19 is the anchor ("now")
    future_pose_ego   (64, 7)   t = +0.1 .. +6.4 s

Both are expressed in the SE(3) frame of the OLDEST present pose, so
present[0] == (0, 0, 0, 0, 0, 0, 1) exactly (the builders enforce it; the dataset
asserts it). Everything below re-anchors at present[-1] internally, so labels
are independent of that choice, but goal poses read raw from the manifest are not.

Labels produced from one row (see build_trajectory_targets):

    target_ak        (64, 2)  (a, kappa) unicycle controls on the future grid, from
                              Tikhonov-smoothed xy ("Es"); a in m/s^2, kappa in 1/m
    v0               ()       anchor speed, |present[-1] - present[-2]| / 0.1, m/s
    gt_xy_future     (64, 2)  future xy in the anchor frame, metres, x forward, y left
    past_pose_ego    (20, 7)  (x, y, z, roll, pitch, sin yaw, cos yaw) in the anchor frame
    past_xy          (20, 2)  the first two columns of past_pose_ego, row 19 = (0, 0)

The frame is forward-left-up with counter-clockwise positive yaw, matching
BADAS3Config.frame == "forward_left".
"""
from __future__ import annotations

import numpy as np

DT = 0.1
PRESENT_STEPS = 20
FUTURE_STEPS = 64
HIST_T = np.arange(-1.9, 0.0 + 1e-9, 0.1)          # 20 present pose times relative to the anchor
FUT_T = np.arange(0.1, 6.4 + 1e-9, 0.1)            # 64 future pose times


# ============================================================================ quaternions (xyzw)
def quat_to_yaw(q: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def quat_to_rpy(q: np.ndarray) -> np.ndarray:
    """ZYX Tait-Bryan (roll, pitch, yaw); pitch clipped away from the +-pi/2 singularity."""
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return np.stack([roll, pitch, yaw], axis=-1)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2, xyzw."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                     w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = np.array(q, copy=True)
    out[..., :3] = -out[..., :3]
    return out


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ============================================================================ representations
def world_to_agent(xy: np.ndarray, yaw_anchor: float, xy_anchor: np.ndarray) -> np.ndarray:
    """Rotate xy into the frame heading yaw_anchor at xy_anchor (x forward, y left)."""
    c, s = np.cos(-yaw_anchor), np.sin(-yaw_anchor)
    R = np.array([[c, -s], [s, c]])
    return (xy - xy_anchor) @ R.T


def repr_B_agent_xy(present: np.ndarray, future: np.ndarray) -> np.ndarray:
    """(84, 2) xy in the frame of present[-1]."""
    anchor = present[-1]
    all_xy = np.concatenate([present[:, :2], future[:, :2]], axis=0)
    return world_to_agent(all_xy, quat_to_yaw(anchor[3:]), anchor[:2]).astype(np.float32)


def repr_G_se3(present: np.ndarray, future: np.ndarray) -> np.ndarray:
    """(84, 7) (x, y, z, roll, pitch, sin yaw, cos yaw) relative to present[-1]."""
    anchor = present[-1]
    all_pose = np.concatenate([present, future], axis=0)
    xy = world_to_agent(all_pose[:, :2], quat_to_yaw(anchor[3:]), anchor[:2])
    z_rel = (all_pose[:, 2] - anchor[2])[:, None]
    q_rel = quat_mul(quat_conj(anchor[3:])[None, :], all_pose[:, 3:])
    rpy = quat_to_rpy(q_rel)
    return np.concatenate([xy, z_rel, rpy[:, :2], np.sin(rpy[:, 2:3]), np.cos(rpy[:, 2:3])],
                          axis=1).astype(np.float32)


_TIKH_CACHE: dict = {}


def tikhonov_smooth(x: np.ndarray, lam: float) -> np.ndarray:
    """argmin_y ||y - x||^2 + lam ||D2 y||^2 with D2 the second difference; closed form."""
    T = len(x)
    key = (T, float(lam))
    if key not in _TIKH_CACHE:
        D2 = np.zeros((T - 2, T))
        for i in range(T - 2):
            D2[i, i], D2[i, i + 1], D2[i, i + 2] = 1.0, -2.0, 1.0
        _TIKH_CACHE[key] = np.linalg.inv(np.eye(T) + lam * D2.T @ D2)
    return (_TIKH_CACHE[key] @ x.astype(np.float64)).astype(x.dtype)


def repr_Es_unicycle_smooth(present: np.ndarray, future: np.ndarray, dt: float = DT, lam: float = 5.0,
                            v_floor: float = 0.5, kappa_max: float = 0.5, a_max: float = 5.0) -> np.ndarray:
    """(84, 2) (a, kappa) from Tikhonov-smoothed xy; kappa floored at v_floor and clipped."""
    xy = repr_B_agent_xy(present, future)
    xy_s = np.stack([tikhonov_smooth(xy[:, 0], lam), tikhonov_smooth(xy[:, 1], lam)], axis=1)
    dxy = np.gradient(xy_s, dt, axis=0)
    v_s = tikhonov_smooth(np.linalg.norm(dxy, axis=1), lam)
    a = np.gradient(v_s, dt, axis=0)
    psi_s = tikhonov_smooth(np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0])), lam)
    kappa = np.clip(np.gradient(psi_s, dt, axis=0) / np.maximum(v_s, v_floor), -kappa_max, kappa_max)
    return np.stack([np.clip(a, -a_max, a_max), kappa], axis=1).astype(np.float32)


def v0_from_present(present: np.ndarray, dt: float = DT) -> float:
    """Anchor speed: displacement between the last two present poses over 0.1 s."""
    return float(np.linalg.norm(present[-1, :2] - present[-2, :2]) / dt)


def build_trajectory_targets(present: np.ndarray, future: np.ndarray) -> dict:
    """All labels of one manifest row (see module docstring)."""
    present = np.asarray(present, dtype=np.float64)
    future = np.asarray(future, dtype=np.float64)
    if present.shape != (PRESENT_STEPS, 7) or future.shape != (FUTURE_STEPS, 7):
        raise ValueError(f"pose shapes {present.shape} / {future.shape} are not (20, 7) / (64, 7)")
    g = repr_G_se3(present, future)
    return {
        "target_ak": repr_Es_unicycle_smooth(present, future)[PRESENT_STEPS:],
        "v0": np.float32(v0_from_present(present)),
        "gt_xy_future": repr_B_agent_xy(present, future)[PRESENT_STEPS:],
        "past_pose_ego": g[:PRESENT_STEPS],
        "past_xy": g[:PRESENT_STEPS, :2].copy(),
    }


# ============================================================================ pose resampling (builders)
def resample_poses(t_s: np.ndarray, xyz: np.ndarray, quat: np.ndarray, times: np.ndarray) -> np.ndarray:
    """World poses at arbitrary times: linear position, nearest-neighbour unit quaternion.
    Identical to the gold-eval-644 builder (recut_gold644_t51.poses_at)."""
    out = np.empty((len(times), 7))
    for j, s in enumerate(times):
        i = int(np.clip(np.searchsorted(t_s, s), 1, len(t_s) - 1))
        a = (s - t_s[i - 1]) / max(t_s[i] - t_s[i - 1], 1e-9)
        q = quat[i] if a > 0.5 else quat[i - 1]
        out[j, :3] = xyz[i - 1] * (1 - a) + xyz[i] * a
        out[j, 3:] = q / np.linalg.norm(q)
    return out


def to_oldest_frame(P: np.ndarray) -> np.ndarray:
    """Express (N, 7) world poses in the frame of P[0]; P[0] becomes the identity, qw >= 0."""
    p0, q0 = P[0, :3], P[0, 3:7]
    R0, qi = quat_to_matrix(q0), quat_conj(q0)
    out = np.empty_like(P)
    for k, row in enumerate(P):
        q = quat_mul(qi, row[3:7])
        q = q / np.linalg.norm(q)
        if q[3] < 0:
            q = -q
        out[k, :3] = R0.T @ (row[:3] - p0)
        out[k, 3:] = q
    return out


# ============================================================================ anchors
def integrate_ak_numpy(ak: np.ndarray, v0: float, dt: float = DT) -> np.ndarray:
    """(N, T, 2) controls -> (N, T, 2) xy, same unicycle as modeling_badas3.integrate_forward."""
    N, T, _ = ak.shape
    x = np.zeros(N); y = np.zeros(N); psi = np.zeros(N); v = np.full(N, float(v0))
    out = np.zeros((N, T, 2), dtype=np.float32)
    for t in range(T):
        x = x + v * np.cos(psi) * dt
        y = y + v * np.sin(psi) * dt
        psi = psi + v * ak[:, t, 1] * dt
        v = v + ak[:, t, 0] * dt
        out[:, t, 0], out[:, t, 1] = x, y
    return out


def compute_xy_anchors(ak: np.ndarray, K: int = 6, v0_ref: float = 10.0, seed: int = 0) -> np.ndarray:
    """K anchor (a, kappa) sequences by k-means on xy roll-outs at a fixed v0 (compute_anchors_xy port).
    Each cluster contributes the member closest to its centroid; sorted by mean kappa."""
    from sklearn.cluster import KMeans
    xy = integrate_ak_numpy(ak.astype(np.float64), v0_ref).reshape(len(ak), -1)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(xy)
    picks = []
    for k in range(K):
        members = np.nonzero(km.labels_ == k)[0]
        d = np.linalg.norm(xy[members] - km.cluster_centers_[k], axis=1)
        picks.append(ak[members[int(d.argmin())]])
    picks = np.stack(picks).astype(np.float32)
    return picks[np.argsort(picks[:, :, 1].mean(1))]


__all__ = ["DT", "PRESENT_STEPS", "FUTURE_STEPS", "HIST_T", "FUT_T", "quat_to_yaw", "quat_to_rpy", "quat_mul",
           "quat_conj", "quat_to_matrix", "world_to_agent", "repr_B_agent_xy", "repr_G_se3", "tikhonov_smooth",
           "repr_Es_unicycle_smooth", "v0_from_present", "build_trajectory_targets", "resample_poses",
           "to_oldest_frame", "integrate_ak_numpy", "compute_xy_anchors"]
