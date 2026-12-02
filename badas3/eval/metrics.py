"""Benchmark metrics: three ports, kept bit-exact with the harnesses that produced the golden files.

  * trajectory: `compute_metrics` (harness/bench_argmax/bench.py). Oracle minADE/minFDE over K
    modes at 1.0 / 3.0 / 4.0 / 5.0 / 6.4 s on the 10 Hz GT grid; the best mode is picked ONCE
    by full-horizon ADE and reused at every horizon; ade1/fde1 score mode 0 (the argmax mode).
  * ego pose: `window_error` (as in the internal reference harness). ATE (RMS), mean and endpoint
    error after none / se3 / sim3 (Umeyama) alignment; `aggregate` gives median / mean / p90.
  * KITTI full drives: `KittiDevkitScorer`, the community devkit (kitti_odometry.py, Zhan 2019)
    reduced to what the benchmark quotes: t_rel percent, r_rel deg per 100 m over segment
    lengths 100..800 m at a 10-frame step, and raw ATE.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

DT = 0.1
N_FUTURE = 64
HORIZON_S = [1.0, 3.0, 4.0, 5.0, 6.4]
HORIZONS = [(s, int(round(s * 10))) for s in HORIZON_S]
ALIGNMENTS = ("none", "se3", "sim3")


# ============================================================================ trajectory
def compute_metrics(pred_xy: np.ndarray, gt_xy: np.ndarray, K: int, rate_hz: float = 10.0) -> dict:
    """Oracle minADE/minFDE with full-horizon mode selection (bit-exact port of bench.compute_metrics).

    pred_xy (K, T, 2), gt_xy (T, 2) both in the window frame. Key names use K: minade{K}_{h}s,
    minfde{K}_{h}s, ade1_{h}s, fde1_{h}s. A prediction at a rate other than 10 Hz is compared
    against the GT samples on its own timestamps."""
    if abs(rate_hz - 10.0) > 1e-9:
        step = 10.0 / float(rate_hz)
        idx = np.round((np.arange(pred_xy.shape[1]) + 1) * step).astype(int) - 1
        idx = idx[idx < gt_xy.shape[0]]
        gt_xy = gt_xy[idx]
        pred_xy = pred_xy[:, :len(idx)]
    T = min(pred_xy.shape[1], gt_xy.shape[0])
    if T == 0:
        return {}
    diff = np.linalg.norm(pred_xy[:, :T].astype(np.float64) - gt_xy[None, :T].astype(np.float64), axis=-1)
    best_k = int(diff.mean(axis=1).argmin())
    m = {}
    for sec in HORIZON_S:
        t = int(round(sec * rate_hz))
        if t > T or t < 1:
            continue
        m[f"minade{K}_{sec}s"] = float(diff[best_k, :t].mean())
        m[f"minfde{K}_{sec}s"] = float(diff[best_k, t - 1])
        m[f"ade1_{sec}s"] = float(diff[0, :t].mean())
        m[f"fde1_{sec}s"] = float(diff[0, t - 1])
    return m


def extract_gt_xy(row: dict) -> np.ndarray:
    """(64, 2) float64 GT future xy in the window frame from a manifest row."""
    return np.array(row["future_pose_ego"], dtype=np.float64)[:N_FUTURE, :2]


def summarize_trajectory(records: Sequence[dict]) -> Dict[str, float]:
    """bench.write_summary's aggregate: mean and std of every metric key over the ledger.

    bench.py kept only the oracle keys (minade/minfde); the top-1 keys (ade1/fde1, the error of the
    mode the model ranks first, the one the car drives) were in every ledger but never summarised.
    They are the metric a selector moves, so they are summarised here too, along with the
    `*_base_*` keys the runner writes for the head's own ranking when the model ships a selector."""
    agg: Dict[str, List[float]] = {}
    for rec in records:
        for key, val in rec.items():
            if key.startswith(("minade", "minfde", "ade1", "fde1")) and isinstance(val, (int, float)):
                agg.setdefault(key, []).append(val)
    metrics = {}
    for key in sorted(agg):
        arr = np.array(agg[key])
        metrics[key] = float(arr.mean())
        metrics[f"{key}_std"] = float(arr.std())
    return metrics


# ============================================================================ ego pose
def _umeyama(A: np.ndarray, B: np.ndarray, with_scale: bool):
    """R, t, s minimising |s R A + t - B| (Umeyama 1991). A, B: (N, D)."""
    mu_a, mu_b = A.mean(0), B.mean(0)
    A0, B0 = A - mu_a, B - mu_b
    C = (B0.T @ A0) / len(A)
    U, D, Vt = np.linalg.svd(C)
    S = np.eye(A.shape[1])
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    s = (np.trace(np.diag(D) @ S) / max(A0.var(0).sum(), 1e-12)) if with_scale else 1.0
    t = mu_b - s * R @ mu_a
    return R, t, float(s)


def align(pred: np.ndarray, gt: np.ndarray, mode: str):
    """none: as delivered. se3: rigid (scale 1). sim3: similarity (scale fitted). Returns (aligned, scale)."""
    if mode == "none":
        return pred, 1.0
    if mode not in ("se3", "sim3"):
        raise ValueError(f"unknown alignment {mode!r}")
    R, t, s = _umeyama(pred, gt, with_scale=(mode == "sim3"))
    return (s * (R @ pred.T).T + t), s


def window_error(pred_xy: np.ndarray, gt_xy: np.ndarray, mode: str = "none") -> dict:
    """ATE (RMS), mean and endpoint Euclidean error over a window after `mode` alignment."""
    p = np.asarray(pred_xy, float)[:, :2]
    g = np.asarray(gt_xy, float)[:, :2]
    n = min(len(p), len(g))
    p, g = p[:n], g[:n]
    pa, s = align(p, g, mode)
    d = np.linalg.norm(pa - g, axis=1)
    return dict(ate=float(np.sqrt(np.mean(d ** 2))), mean=float(d.mean()), final=float(d[-1]), scale=s)


def aggregate(rows: Sequence[dict], key: str) -> dict:
    """median / mean / p90 of `key` over the finite per-window values."""
    v = np.array([r[key] for r in rows if np.isfinite(r[key])])
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), median=float(np.median(v)), mean=float(v.mean()), p90=float(np.percentile(v, 90)))


def score_ego_window(pred_xy: np.ndarray, gt_xy: np.ndarray, key: str, path_m: float, v_mean: float) -> dict:
    """One ego-bench ledger row: ate_/final_ under the three alignments plus the sim3 scale."""
    r = dict(key=key, path_m=path_m, v_mean=v_mean)
    for mode in ALIGNMENTS:
        e = window_error(pred_xy, gt_xy, mode)
        r[f"ate_{mode}"] = e["ate"]
        r[f"final_{mode}"] = e["final"]
        if mode == "sim3":
            r["scale"] = e["scale"]
    return r


def summarize_ego(rows: Sequence[dict], sec_per_window: float, metric: bool = True) -> dict:
    """The ego-bench result cell: n, timing, aggregates of every ate_/final_/scale key, the rows."""
    return dict(n=len(rows), sec_per_window=sec_per_window, metric=metric,
                **{k: aggregate(rows, k) for k in ("ate_none", "ate_se3", "ate_sim3", "final_none", "scale")},
                rows=list(rows))


# ============================================================================ speed v0
def speed_v0_gt(gt_xy: np.ndarray, t: np.ndarray) -> tuple:
    """(v0, dt): the GT displacement over the last frame interval of a window divided by that interval (speed_v0_bench)."""
    dt = float(t[-1] - t[-2])
    return float(np.linalg.norm(np.asarray(gt_xy[-1]) - np.asarray(gt_xy[-2])) / dt), dt


def speed_v0_fd(P, t, k: int = 1):
    """speed from the k-th last point of a predicted track to the last: |P[-1] - P[-1-k]| / (t[-1] - t[-1-k])."""
    if P is None or len(P) <= k:
        return None
    dt = float(t[-1] - t[-1 - k])
    return float(np.linalg.norm(np.asarray(P[-1]) - np.asarray(P[-1 - k])) / dt) if dt > 1e-6 else None


def speed_v0_aggregate(rows: Sequence[dict]) -> dict:
    """Port of speed_v0_bench.aggregate over rows with v0_gt and v0_pred (m/s): MAE, median AE, RMSE, bias, Pearson r over
    all windows; median relative error, scale bias (exp median log ratio) and the within-10 / 20 % shares over moving
    windows (gt > 1 m/s)."""
    g = np.array([r["v0_gt"] for r in rows]); p = np.array([r["v0_pred"] for r in rows], dtype=float)
    ok = np.isfinite(p); g, p = g[ok], p[ok]
    if len(g) == 0:
        return {"n": 0}
    e = p - g; mv = g > 1.0
    out = {"n": int(len(g)), "mae_mps": float(np.mean(np.abs(e))), "median_ae_mps": float(np.median(np.abs(e))),
           "rmse_mps": float(np.sqrt(np.mean(e ** 2))), "bias_mps": float(np.mean(e)), "gt_mean_mps": float(g.mean()),
           "pearson_r": float(np.corrcoef(g, p)[0, 1]) if len(g) > 2 and g.std() > 0 and p.std() > 0 else None,
           "n_moving": int(mv.sum())}
    if mv.any():
        r = p[mv] / g[mv]
        out.update({"median_rel_err": float(np.median(np.abs(r - 1))), "scale_bias": float(np.exp(np.median(np.log(np.clip(r, 1e-3, None))))),
                    "within_10pct": float(np.mean(np.abs(r - 1) <= 0.10)), "within_20pct": float(np.mean(np.abs(r - 1) <= 0.20))})
    return out


SPEED_V0_METRICS = ("n", "n_moving", "gt_mean_mps", "mae_mps", "median_ae_mps", "rmse_mps", "bias_mps", "median_rel_err",
                    "scale_bias", "within_10pct", "within_20pct", "pearson_r")


# ============================================================================ KITTI devkit
@dataclass
class KittiDevkitScorer:
    """Port of kitti_odometry.KittiEvalOdom's scoring path (no plots, no files).

    Poses are (N, 3, 4) or (N, 4, 4) camera-to-world matrices in KITTI's cam0 frame (x right,
    y down, z forward). `score` returns t_rel in percent, r_rel in degrees per 100 m and the
    unaligned ATE in metres, exactly as kitti_chain2.score reported them."""
    lengths: Sequence[int] = (100, 200, 300, 400, 500, 600, 700, 800)
    step_size: int = 10

    @staticmethod
    def load_poses_txt(path) -> np.ndarray:
        """Official 12-number-per-line pose file -> (N, 3, 4)."""
        return np.loadtxt(path).reshape(-1, 3, 4)

    @staticmethod
    def _to_4x4(poses: np.ndarray) -> np.ndarray:
        p = np.asarray(poses, dtype=np.float64)
        if p.shape[1:] == (4, 4):
            return p
        out = np.tile(np.eye(4), (len(p), 1, 1))
        out[:, :3, :] = p
        return out

    @staticmethod
    def trajectory_distances(poses: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(d)])

    @staticmethod
    def rotation_error(pose_error: np.ndarray) -> float:
        d = 0.5 * (pose_error[0, 0] + pose_error[1, 1] + pose_error[2, 2] - 1.0)
        return float(np.arccos(max(min(d, 1.0), -1.0)))

    @staticmethod
    def translation_error(pose_error: np.ndarray) -> float:
        return float(np.linalg.norm(pose_error[:3, 3]))

    @staticmethod
    def last_frame_from_segment_length(dist: np.ndarray, first_frame: int, length: float) -> int:
        for i in range(first_frame, len(dist), 1):
            if dist[i] > (dist[first_frame] + length):
                return i
        return -1

    def sequence_errors(self, gt: np.ndarray, pred: np.ndarray) -> List[list]:
        """[first_frame, r_err / len, t_err / len, len, speed] per (start, length) segment."""
        gt, pred = self._to_4x4(gt), self._to_4x4(pred)
        n = min(len(gt), len(pred))
        dist = self.trajectory_distances(gt)
        err = []
        for first in range(0, len(gt), self.step_size):
            for length in self.lengths:
                last = self.last_frame_from_segment_length(dist, first, length)
                if last == -1 or last >= n or first >= n:
                    continue
                d_gt = np.linalg.inv(gt[first]) @ gt[last]
                d_pr = np.linalg.inv(pred[first]) @ pred[last]
                pe = np.linalg.inv(d_pr) @ d_gt
                num_frames = last - first + 1.0
                err.append([first, self.rotation_error(pe) / length, self.translation_error(pe) / length, length,
                            length / (0.1 * num_frames)])
        return err

    @staticmethod
    def overall(seq_err: Sequence[Sequence[float]]):
        """(t_rel fraction, r_rel rad per metre): means over the segment table."""
        if not len(seq_err):
            return 0.0, 0.0
        a = np.asarray(seq_err, dtype=np.float64)
        return float(a[:, 2].mean()), float(a[:, 1].mean())

    def ate(self, gt: np.ndarray, pred: np.ndarray) -> float:
        """Unaligned RMS position error over the predicted frames."""
        gt, pred = self._to_4x4(gt), self._to_4x4(pred)
        n = min(len(gt), len(pred))
        e = np.linalg.norm(gt[:n, :3, 3] - pred[:n, :3, 3], axis=1)
        return float(np.sqrt(np.mean(e ** 2)))

    def score(self, gt: np.ndarray, pred: np.ndarray) -> dict:
        t, r = self.overall(self.sequence_errors(gt, pred))
        return {"t_rel_pct": t * 100.0, "r_rel_deg_per_100m": r / np.pi * 180.0 * 100.0, "ate_m": self.ate(gt, pred),
                "n_frames": int(min(len(gt), len(pred)))}


def to_kitti_poses(P: np.ndarray, psi: np.ndarray, ysign: float = 1.0, lsign: float = 1.0) -> np.ndarray:
    """(N, 2) forward/left positions + (N,) heading -> KITTI cam0 3x4 poses (x right, y down, z forward).
    A handedness flip is one mirror, so ysign and lsign must be pinned together (see `pin_signs`)."""
    out = np.zeros((len(P), 3, 4))
    for i, ((x, y), th) in enumerate(zip(P, psi)):
        a = ysign * th
        c, s = np.cos(a), np.sin(a)
        out[i, :3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        out[i, :, 3] = [lsign * y, 0.0, x]
    return out


def pin_signs(P: np.ndarray, psi: np.ndarray, gt: np.ndarray, n_check: Optional[int] = None) -> float:
    """The mirror sign (+1 or -1) whose positions agree with GT (mean position error); kitti_chain2.best_signs."""
    n = len(P) if n_check is None else min(n_check, len(P))
    best = None
    for sgn in (1.0, -1.0):
        kp = to_kitti_poses(P[:n], psi[:n], sgn, sgn)
        m = min(len(kp), len(gt))
        e = float(np.linalg.norm(kp[:m, :, 3] - np.asarray(gt)[:m, :, 3], axis=1).mean())
        if best is None or e < best[0]:
            best = (e, sgn)
    return best[1]


__all__ = ["speed_v0_gt", "speed_v0_fd", "speed_v0_aggregate", "SPEED_V0_METRICS", "compute_metrics", "extract_gt_xy", "summarize_trajectory", "align", "window_error", "aggregate",
           "score_ego_window", "summarize_ego", "KittiDevkitScorer", "to_kitti_poses", "pin_signs", "HORIZON_S",
           "HORIZONS", "ALIGNMENTS", "DT", "N_FUTURE"]
