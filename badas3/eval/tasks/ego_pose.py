"""The ego-pose tasks: 2 s windows (`ego_pose_2s`), 15 s segments (`ego_pose_long`) and whole KITTI drives (`kitti_full`).

Ports of ego_bench/run.py + adapters/badas.py (2 s), the stitcher and chain assemblies (15 s) and kitti_bench.py (full
drives); see docs/EVALUATION.md section 4. Each reads a locally prepared set: V3 windows (`--source v3`), native clips
with their GT track (`--source clips`, formats.ClipWindows) or the KITTI drives of the kitti adapter (`--source kitti`).
The few-shot factor is tasks.calibrate_fewshot's (windows in order until N usable pairs; segments for the long task),
fitted on distance pairs, the row's own zero-shot track against the true track (`_fewshot_pairs`). With --profile the
row takes its `track` factor (15 s: `track:<assembly>`) from the profile, with --speed-factor the number given, and
nothing is fitted. Whole KITTI drives have no fit: their few-shot rows need one of the two. The factor and the profile
are recorded in `_run`.
Result JSON: {"<set>/<method>": {n, sec_per_window, metric, ate_none, ate_se3, ate_sim3, final_none, scale,
rows}}, the ego-bench schema.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from ...assembly import assemble_trajectory
from ..formats import DT, ClipWindows, V3Manifest, Window
from ..metrics import KittiDevkitScorer, pin_signs, score_ego_window, summarize_ego, to_kitti_poses, window_error
from ..model import BADAS3Runner, bgr_to_rgb as _bgr_to_rgb
from . import batched as _batched, calibrate_fewshot, fewshot_factor, fewshot_note, resolve_set, source_profile

WIN = 16
METHOD_NAMES = {"head": "badas:camera", "sensor": "badas:oracle", "fewshot": "badas:fewshot"}
STITCHER_NAMES = {"head": "badas:stitcher", "sensor": "badas:stitcher_oracle", "fewshot": "badas:stitcher_fewshot"}
MOTIONSTREAM_NAMES = {"head": "badas:motionstream", "fewshot": "badas:motionstream_fewshot"}


# ============================================================================ ego pose, 2 s
def _ego_source(cfg, with_frames: bool = True):
    set_dir = resolve_set(cfg.root, cfg.set_name)
    src = cfg.source
    if src == "auto":
        src = "kitti" if cfg.set_name == "kitti" else ("v3" if (set_dir / "manifest.parquet").exists() else "clips")
    if src == "v3":
        return V3Manifest(set_dir, limit=cfg.limit).ego_windows(with_frames), "v3"
    if src == "kitti":
        from ..datasets.kitti import kitti_windows
        return kitti_windows(set_dir, limit=cfg.limit, with_frames=with_frames), "kitti"
    glob_ = cfg.clip_glob or str(set_dir / "*.mp4")
    return ClipWindows(glob_, ego_suffix=cfg.ego_suffix, dataset=cfg.set_name, per_clip=cfg.per_clip, limit=cfg.limit,
                       seq_s=cfg.seq_s), "clips"


def _dt_at(t: np.ndarray, j: int) -> float:
    if t is None or len(t) < 2:
        return 1.0 / 8.0
    j = int(j) % len(t)
    j = 1 if j == 0 else j
    d = float(t[j] - t[j - 1])
    return d if d > 1e-6 else 1.0 / 8.0


def _sensor_v0(w: Window, j: int = -1) -> float:
    """GT speed at frame j from the window's own track over the REAL gap between frames (adapter rule)."""
    j = len(w.gt_xy) - 1 if j < 0 else min(max(j, 1), len(w.gt_xy) - 1)
    return float(np.linalg.norm(w.gt_xy[j] - w.gt_xy[j - 1]) / _dt_at(w.t, j))


def _fewshot_pairs(predict) -> tuple:
    """(pred(w), true(w)): the calibration pair of a pose row for tasks.calibrate_fewshot, distances, the quantity the
    row is scored on. pred = the distance per second travelled by the row's OWN zero-shot track on the window or segment
    (`predict(w)`, k = 1): the true path over the similarity-fit scale of that track (the `scale` score_ego_window
    reports), divided by the duration; true = w.v_mean, the true path over the duration, so the 0.1 and 1.0 m/s
    thresholds apply unchanged."""
    return (lambda w: w.v_mean / max(window_error(predict(w), w.gt_xy, "sim3")["scale"], 1e-3)), (lambda w: w.v_mean)


def predict_window_2s(runner: BADAS3Runner, w: Window, speed_source: str, k: float = 1.0) -> np.ndarray:
    """(N, 2) predicted track at w.t in the anchor frame (x forward, y left)."""
    frames = w.frames[-WIN:]
    x = runner.pixels([_bgr_to_rgb(frames)])
    speed = torch.tensor([_sensor_v0(w)], dtype=torch.float32) if speed_source == "sensor" else None
    p = runner.forward(x, speed_source, speed, None, k).pose_xy[0].cpu().numpy().astype(np.float64)   # (20, 2)
    t20 = np.arange(-19, 1) * DT
    return np.stack([np.interp(w.t, t20, p[:, 0]), np.interp(w.t, t20, p[:, 1])], 1)


def run_ego_pose_2s(cfg, runner: Optional[BADAS3Runner] = None) -> dict:
    windows, src = _ego_source(cfg)
    runner = runner or BADAS3Runner(cfg.model, cfg.device, cfg.dtype, cfg.tf32, cfg.revision)
    method = METHOD_NAMES[cfg.speed_source]
    dataset = cfg.dataset_label or cfg.set_name
    rows, k, t0, n_cal = [], 1.0, time.time(), 0
    windows = iter(windows)
    prof = source_profile(cfg, resolve_set(cfg.root, cfg.set_name) if src == "v3" else None)
    if cfg.speed_source == "fewshot":
        p_of, g_of = _fewshot_pairs(lambda w: predict_window_2s(runner, w, "head"))
        k, n_cal = fewshot_factor(cfg, prof, "track", lambda: calibrate_fewshot(
            windows, p_of, g_of, cfg.fewshot_n, fit_partial=False, min_pairs=cfg.fewshot_min,
            key=lambda w: w.key), "distance")
        print(f"    [fewshot] {dataset}: k = {k:.3f} ({fewshot_note(prof.calibration['track'])}) from {n_cal} windows", flush=True)
        if cfg.fit_only:
            return prof
    for w in windows:
        try:
            pred = predict_window_2s(runner, w, cfg.speed_source, k)
        except Exception as e:  # noqa: BLE001
            print(f"  ! failed on {w.key}: {type(e).__name__} {e}", flush=True)
            continue
        rows.append(score_ego_window(pred, w.gt_xy, w.key, w.path_m, w.v_mean))
        if len(rows) % 50 == 0:
            print(f"  [{dataset}/{method}] {len(rows)} windows, sim3 median so far "
                  f"{np.median([x['ate_sim3'] for x in rows]):.3f}", flush=True)
    cell = summarize_ego(rows, (time.time() - t0) / max(len(rows), 1))
    result = {f"{dataset}/{method}": cell,
              "_run": {**asdict(cfg), "source": src, "fewshot": prof.calibration.get("track") if cfg.speed_source == "fewshot" else None,
                       "profile": prof.to_dict(), "calibration_windows": n_cal, "package": "badas3.eval"}}
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(cfg.out, "w"), indent=1)
    print(f"[run] {dataset}/{method}: n={cell['n']} ATE none {cell['ate_none'].get('median', float('nan')):.3f} "
          f"se3 {cell['ate_se3'].get('median', float('nan')):.3f} sim3 {cell['ate_sim3'].get('median', float('nan')):.3f} "
          f"-> {cfg.out}", flush=True)
    return result


# ============================================================================ ego pose, long segments
def _anchor_end_flu(P: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Re-express an assembled track in its last pose's frame: (forward, left), end at the origin."""
    d = P - P[-1]
    c, s = np.cos(psi[-1]), np.sin(psi[-1])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)


def _window_outputs(runner: BADAS3Runner, w: Window, anchors: Sequence[int], speed_source: str, k: float,
                    batch_size: int):
    """Per anchor: pooled tokens (128, 1408), pose controls (2, 19), pose xy (20, 2), speed used.

    Each native frame is resized once (the processor's own per-frame INTER_AREA squash, so the windows' pixels are
    byte-identical to resizing inside every window); overlapping windows then reuse it."""
    small = [runner.proc.resize_frame(f) for f in w.frames]
    toks, aks, xys, vs = [], [], [], []
    for batch in _batched(list(anchors), batch_size):
        frames = [_bgr_to_rgb(small[i - WIN + 1:i + 1]) for i in batch]
        speed = torch.tensor([_sensor_v0(w, i) for i in batch], dtype=torch.float32) if speed_source == "sensor" else None
        out = runner.forward(runner.pixels(frames), speed_source, speed, None, k)
        toks.append(out.pooled_tokens.float().cpu().numpy()); aks.append(out.pose_controls.cpu().numpy())
        xys.append(out.pose_xy.cpu().numpy()); vs.append(out.speed_mps.cpu().numpy())
    return np.concatenate(toks), np.concatenate(aks), np.concatenate(xys), np.concatenate(vs)


def predict_sequence_stitcher(runner: BADAS3Runner, w: Window, speed_source: str, k: float = 1.0,
                              stride_frames: int = 4, batch_size: int = 8) -> np.ndarray:
    """adapters/stitcher.py: windows at `stride_frames` (0.5 s) plus the last frame, assembled by the stitcher."""
    n = len(w.frames)
    anchors = list(range(WIN - 1, n, stride_frames))
    if anchors[-1] != n - 1:
        anchors.append(n - 1)
    tok, ak, _, v0 = _window_outputs(runner, w, anchors, speed_source, k, batch_size)
    t = np.asarray(w.t, dtype=np.float64)
    P, psi, t0 = assemble_trajectory(runner.model.stitcher, ak.astype(np.float32), v0.astype(np.float32),
                                     t[anchors], tok, device=runner.device,
                                     standstill_gate_mps=runner.cfg.standstill_gate_mps, dt=runner.cfg.dt,
                                     context=runner.cfg.stitcher["context_windows"])
    tr = _anchor_end_flu(P, psi)
    tg = t0 + np.arange(len(P)) * runner.cfg.dt
    return np.stack([np.interp(t, tg, tr[:, 0]), np.interp(t, tg, tr[:, 1])], 1)


def predict_sequence_chain(runner: BADAS3Runner, w: Window, speed_source: str, k: float = 1.0,
                           batch_size: int = 8) -> np.ndarray:
    """adapters/badas.py `_predict_sequence`: a window at every frame, chained by rigid alignment of the
    1.875 s overlap between consecutive 20-pose reconstructions (the live viewer's trail logic)."""
    n = len(w.frames)
    anchors = list(range(WIN - 1, n))
    _, _, pasts, _ = _window_outputs(runner, w, anchors, speed_source, k, batch_size)
    tg = np.arange(-19, 1) * DT
    X, psi = np.zeros(2), 0.0
    trail, prev = [X.copy()], None
    for p in pasts:                                  # p: (20, 2) forward/left; the adapter chains in forward/right
        if prev is not None:
            ts = tg[1:]
            P = np.stack([prev[1:, 0], -prev[1:, 1]], 1)
            Q = np.stack([np.interp(ts - 0.125, tg, p[:, 0]), -np.interp(ts - 0.125, tg, p[:, 1])], 1)
            Pm, Qm = P.mean(0), Q.mean(0)
            U, _, Vt = np.linalg.svd((P - Pm).T @ (Q - Qm))
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[-1] *= -1
                R = Vt.T @ U.T
            tt = Qm - R @ Pm
            psi -= float(np.arctan2(R[1, 0], R[0, 0]))
            uf = np.array([np.cos(psi), np.sin(psi)]); ul = np.array([-np.sin(psi), np.cos(psi)])
            X = X - (tt[0] * uf + tt[1] * ul)
            trail.append(X.copy())
        prev = p
    tr = np.asarray(trail)
    pad = n - len(tr)
    if pad > 0:                                      # lead frames from the first window's own reconstruction
        t_lead = np.arange(-pad, 0) / 8.0
        lead = np.stack([np.interp(t_lead, tg, pasts[0][:, 0]), -np.interp(t_lead, tg, pasts[0][:, 1])], 1)
        tr = np.concatenate([lead, tr])
    c, s_ = np.cos(-psi), np.sin(-psi)
    d = tr - tr[-1]
    fwd = c * d[:, 0] - s_ * d[:, 1]
    left = s_ * d[:, 0] + c * d[:, 1]
    return np.stack([fwd, -left], 1)                 # back to the head's forward/left convention


def predict_sequence_motionstream(runner: BADAS3Runner, w: Window, ms, k: float = 1.0, chunk: int = 8) -> np.ndarray:
    """BADAS-3.1 + MotionStream on one segment (`--assembly motionstream`; the runner must hold a BADAS-3.1 model).

    The stream starts at frame s0 = (n - 16) mod 4, so that a MotionStream tick (every second stream tick, every 4 frames
    from the first output at s0 + 15) lands on the segment's last frame; the prediction is the online past path read
    there over every tick since the first, in the last frame's (forward, left) frame. Frames between ticks are linear
    in time; the frames more than 0.5 s before the first tick take the first window's own 2 s pose track (as the chain
    assembly's lead frames), placed with the first tick's pose. `k` multiplies every translation (the few-shot row: MotionStream's
    scalar output calibration; its speed input is not where the camera's scale enters)."""
    from ...motionstream import LongEgoPose
    n = len(w.frames)
    if n < WIN:
        raise ValueError(f"{w.key}: {n} frames, a segment needs at least {WIN}")
    s0 = (n - WIN) % 4
    x = runner.clip_pixels(_bgr_to_rgb([runner.proc.resize_frame(f) for f in w.frames[s0:]]))
    ego = LongEgoPose(ms, runner.model)
    tick_frames, first_pose = [], None
    for f, tok in runner.stream_tokens(x, chunk):
        if first_pose is None:
            with torch.inference_mode():
                first_pose = runner.model.from_tokens(tok).pose_xy[0].float().cpu().numpy().astype(np.float64)
        if ego.push(tok):
            tick_frames.append(s0 + f)
    assert tick_frames and tick_frames[-1] == n - 1, (tick_frames[-1:], n)
    P = ego.past_path(None).astype(np.float64)                    # (Q + 1, 3), row q = 0.5 q s before the last tick
    t = np.asarray(w.t, np.float64)
    rows = np.asarray(tick_frames[::-1] + [tick_frames[0] - 4])   # frame of each row (the last: 0.5 s before tick 0)
    ts, xy = t[rows[::-1]], P[::-1, :2]                          # oldest first
    pred = np.stack([np.interp(t, ts, xy[:, 0]), np.interp(t, ts, xy[:, 1])], 1)
    lead = t < ts[0]
    if lead.any():                                               # before that: the first window's own track
        x0, y0, yaw0 = P[-2]                                     # the first tick's pose, its window's anchor
        tg = np.arange(-19, 1) * DT
        dt_ = t[lead] - t[tick_frames[0]]
        lx, ly = np.interp(dt_, tg, first_pose[:, 0]), np.interp(dt_, tg, first_pose[:, 1])
        c, sn = np.cos(yaw0), np.sin(yaw0)
        pred[lead] = np.stack([x0 + c * lx - sn * ly, y0 + sn * lx + c * ly], 1)
    return pred * float(k)


def load_motionstream(path: str, device):
    """MotionStream weights for the long task: a `save_pretrained` directory (or hub repo) or a training checkpoint."""
    from ...motionstream import MotionStream
    import os
    m = MotionStream.from_checkpoint(path) if os.path.isfile(path) else MotionStream.from_pretrained(path)
    return m.to(device).eval()


def _present_policy(w: Window) -> Window:
    """BADAS-3.1's joint presentation policy (badas3.presentation.plan_presentation) on a segment's native frames, the
    camera read from the frame size (no FOV metadata in the sets): a portrait / narrow camera gets the bounded side pad,
    every other one is left as its benchmark presents it."""
    from ...presentation import CameraMeta, plan_presentation
    if w.frames:
        h, wd = w.frames[0].shape[:2]
        plan = plan_presentation(CameraMeta(wd, h))
        if not plan.identity:
            w.frames = [plan.apply(f) for f in w.frames]
    return w


def _present_window(w: Window, pres) -> Window:
    """The window with each native frame lens-matched (badas3.presentation); poses and timing untouched."""
    w.frames = [pres.apply(f) for f in w.frames]
    return w


def run_ego_pose_long(cfg, runner: Optional[BADAS3Runner] = None) -> dict:
    if cfg.seq_s is None:
        cfg.seq_s = 15.0
    cfg.per_clip = 1
    windows, src = _ego_source(cfg)
    runner = runner or BADAS3Runner(cfg.model, cfg.device, cfg.dtype, cfg.tf32, cfg.revision)
    ms = None
    if getattr(runner, "streaming", False) and cfg.assembly != "motionstream":
        raise SystemExit("BADAS-3.1's long-horizon ego is MotionStream (its release's long_ego): --assembly motionstream "
                         "(the stitcher assemblies are BADAS-3.0's)")
    if cfg.assembly == "motionstream":
        if not getattr(runner, "streaming", False):
            raise SystemExit("--assembly motionstream runs on a BADAS-3.1 model (--model with a `b31` config)")
        if cfg.speed_source == "sensor":
            raise SystemExit("--assembly motionstream: head or fewshot (MotionStream reads scale from the video; the "
                             "few-shot row scales its output)")
        if getattr(cfg, "motionstream", None):
            ms = load_motionstream(cfg.motionstream, runner.device)
        else:                                           # the release's own: long_ego/ beside the checkpoint
            ms = runner.model.load_long_ego().to(runner.device).eval()
    names = {"stitcher": STITCHER_NAMES, "motionstream": MOTIONSTREAM_NAMES}.get(cfg.assembly, METHOD_NAMES)
    method = names[cfg.speed_source]
    dataset = cfg.dataset_label or cfg.set_name
    rows, k, t0, n_cal, output = [], 1.0, time.time(), 0, f"track:{cfg.assembly}"

    def predict(w, src=cfg.speed_source, k=1.0):
        if cfg.assembly == "motionstream":
            return predict_sequence_motionstream(runner, w, ms, k)
        if cfg.assembly == "stitcher":
            return predict_sequence_stitcher(runner, w, src, k, cfg.stride_frames, cfg.batch_size)
        return predict_sequence_chain(runner, w, src, k, cfg.batch_size)
    windows = iter(windows)
    prof = source_profile(cfg, native=True)          # native frames: the profile's presentation is applied here
    pres = prof.presenter()
    if getattr(runner, "streaming", False):            # BADAS-3.1: the joint presentation policy, after any profile
        windows = (_present_policy(w) for w in windows)
    if pres is not None:
        print(f"    [lens-match] {dataset}: {pres.describe()}", flush=True)
        windows = (_present_window(w, pres) for w in windows)
    if cfg.speed_source == "fewshot":
        p_of, g_of = _fewshot_pairs(lambda w: predict(w, "head"))
        k, n_cal = fewshot_factor(cfg, prof, output, lambda: calibrate_fewshot(
            windows, p_of, g_of, cfg.fewshot_n, fit_partial=False, min_pairs=cfg.fewshot_min,
            key=lambda w: w.key), "distance")
        print(f"    [fewshot] {dataset}: k = {k:.3f} ({fewshot_note(prof.calibration[output])}) from {n_cal} segments", flush=True)
        if cfg.fit_only:
            return prof
    for w in windows:
        try:
            pred = predict(w, k=k)
        except Exception as e:  # noqa: BLE001
            print(f"  ! failed on {w.key}: {type(e).__name__} {e}", flush=True)
            continue
        rows.append(score_ego_window(pred, w.gt_xy, w.key, w.path_m, w.v_mean))
        if len(rows) % 10 == 0:
            print(f"  [{dataset}/{method}] {len(rows)} segments, none median so far "
                  f"{np.median([x['ate_none'] for x in rows]):.3f}", flush=True)
    cell = summarize_ego(rows, (time.time() - t0) / max(len(rows), 1))
    result = {f"{dataset}/{method}": cell,
              "_run": {**asdict(cfg), "source": src, "fewshot": prof.calibration.get(output) if cfg.speed_source == "fewshot" else None,
                       "profile": prof.to_dict(), "calibration_segments": n_cal, "package": "badas3.eval"}}
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(cfg.out, "w"), indent=1)
    print(f"[run] {dataset}/{method}: n={cell['n']} ATE none {cell['ate_none'].get('median', float('nan')):.3f} "
          f"se3 {cell['ate_se3'].get('median', float('nan')):.3f} sim3 {cell['ate_sim3'].get('median', float('nan')):.3f} "
          f"-> {cfg.out}", flush=True)
    return result


# ============================================================================ KITTI full drives
KITTI_TRAIN_AR = 1920 / 1080


def pad_to_training_aspect(frame_bgr: np.ndarray, ar: float = KITTI_TRAIN_AR) -> np.ndarray:
    """kitti_bench.load_seq (KITTI_PAD=1): KITTI is 3.3:1; the square squash compresses it about 1.9x
    relative to training and the speed head reads 1.46x slow. Replicate-pad top and bottom to the
    training aspect first (no synthetic content). Used for the full-drive rows only."""
    import cv2
    h, w = frame_bgr.shape[:2]
    if w / h > ar:
        nh = int(round(w / ar)); d = (nh - h) // 2
        return cv2.copyMakeBorder(frame_bgr, d, nh - h - d, 0, 0, cv2.BORDER_REPLICATE)
    return frame_bgr


TG = np.arange(-19, 1) * DT           # the 20-pose track's times, s, relative to the window end
FUSION_STRIDE = 5                     # kitti_chain2: windows every 5 native frames, more votes per step
CHAIN_STRIDE = 10                     # kitti_bench: anchors every 10 native frames


def _kitti_window_outputs(runner, frames, anchors, speed_source, k, gt_speed, batch_size):
    """Per anchor: the pose head's 20-pose track at TG exactly as the reference harness read it (`rec`; kitti_bench and
    kitti_chain2 treat its second column as rightward and negate it), pose controls, speed used, pooled tokens."""
    from ..datasets.kitti import WIN_IDX
    recs, toks, aks, vs = [], [], [], []
    for batch in _batched(list(anchors), batch_size):
        fr = [_bgr_to_rgb([frames[i - 19 + j] for j in WIN_IDX]) for i in batch]
        speed = torch.tensor([gt_speed[max(i - 1, 0)] for i in batch], dtype=torch.float32) if speed_source == "sensor" else None
        out = runner.forward(runner.pixels(fr), speed_source, speed, None, k)
        recs.append(out.pose_xy.cpu().numpy().astype(np.float64))      # (B, 20, 2): the reference's `rec`, bit-identical
        toks.append(out.pooled_tokens.float().cpu().numpy()); aks.append(out.pose_controls.cpu().numpy())
        vs.append(out.speed_mps.cpu().numpy())
    return np.concatenate(recs), np.concatenate(toks), np.concatenate(aks), np.concatenate(vs)


def kitti_chain(recs, anchors, n):
    """kitti_bench.chain: one pose per native frame. Anchors are chained by the window's own path tangents (heading
    change between the window end and dt earlier, from points 0.2 s apart) and its displacement over the step, rotated
    into the world at the new heading; the frames between anchors take their pose from the newest window's own
    reconstruction. Returns (P (n, 2) forward/left, heading (n,))."""
    def tangent(track, t_at, e=0.2):
        p1 = np.array([np.interp(t_at - e, TG, track[:, 0]), -np.interp(t_at - e, TG, track[:, 1])])
        p2 = np.array([np.interp(t_at, TG, track[:, 0]), -np.interp(t_at, TG, track[:, 1])])
        d = p2 - p1
        return np.arctan2(d[1], d[0]) if np.linalg.norm(d) > 0.05 else None
    X, psi = np.zeros(2), 0.0
    P, Y = np.zeros((n, 2)), np.zeros(n)
    prev_i = None
    for rec, i in zip(recs, anchors):
        if prev_i is not None:
            dt = (i - prev_i) / 10.0
            h_end, h_prev = tangent(rec, 0.0), tangent(rec, -dt)
            dpsi = (h_end - h_prev) if (h_end is not None and h_prev is not None) else 0.0
            psi += float(np.arctan2(np.sin(dpsi), np.cos(dpsi)))
            px = np.array([np.interp(-dt, TG, rec[:, 0]), -np.interp(-dt, TG, rec[:, 1])])
            disp = -px
            uf, ul = np.array([np.cos(psi), np.sin(psi)]), np.array([-np.sin(psi), np.cos(psi)])
            X = X + disp[0] * uf + disp[1] * ul
        P[i] = X; Y[i] = psi
        uf, ul = np.array([np.cos(psi), np.sin(psi)]), np.array([-np.sin(psi), np.cos(psi)])
        for j in range(0 if prev_i is None else prev_i + 1, i):
            tj = (j - i) / 10.0
            if tj < TG[0]:
                continue
            P[j] = X + np.interp(tj, TG, rec[:, 0]) * uf - np.interp(tj, TG, rec[:, 1]) * ul
            Y[j] = psi
        prev_i = i
    return P, Y


def window_controls(rec):
    """(20, 2) (forward, right) track at 10 Hz -> per-step v_i (m/s) and w_i (rad/s), i = 1..19 (kitti_chain2)."""
    p = np.stack([rec[:, 0], -rec[:, 1]], 1)
    d = np.diff(p, axis=0)
    v = np.linalg.norm(d, axis=1) / DT
    w = np.zeros_like(v)
    w[1:] = np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))) / DT
    w[0] = w[1]
    return v, w


def kitti_fusion(recs, anchors, n, k: float = 1.0):
    """kitti_chain2 control-space fusion (the C2 record, c2_run.py): every window's track becomes per-step (v, w); the
    windows covering a global step vote by median; the fused controls are integrated ONCE with a kappa-preserving scale
    (v' = k v, w' = k w). Returns (P (n, 2) forward/left, heading (n,))."""
    V, W = [[] for _ in range(n)], [[] for _ in range(n)]
    for a, rec in zip(anchors, recs):
        v, w = window_controls(rec)
        for j in range(19):
            t = a - 19 + 1 + j
            if 0 < t < n:
                V[t].append(v[j]); W[t].append(w[j])
    v = np.array([np.median(x) if x else 0.0 for x in V])
    w = np.array([np.median(x) if x else 0.0 for x in W])
    P, psi = np.zeros((n, 2)), np.zeros(n)
    for t in range(1, n):
        psi[t] = psi[t - 1] + k * w[t] * DT
        P[t] = P[t - 1] + k * v[t] * DT * np.array([np.cos(psi[t]), np.sin(psi[t])])
    return P, psi


def kitti_rate_fusion(stitcher, ak, v_head, feats, n, k: float = 1.0, v_fuse=None, context: int = 8, gamma: float = 1.0,
                      stop_mps: float = 0.5, device=None):
    """kitti_fast_eval.py's stitcher assembly (the published stitcher rows; stitcher_v1.0 == the package stitcher):
    windows every 10 frames (anchors 19, 29, ...), the stitcher run causally over the last `context` windows (unit anchor
    gaps, the first 0) on the pose controls, the head speed (always the head: the rates were cached with it) and the pooled
    tokens rounded to float16 as cached; then per frame, over the windows covering it, the yaw rate
    v_t kappa_t + gamma dr_t fused with weights exp(-2 log sigma) and the speed averaged; v' = k v_fused, yaw rate zeroed
    where v' < 0.5 m/s, one rollout. `v_fuse` (W,) replaces the anchor speed in the fusion only (the sensor row).
    Returns (P (n, 2), heading (n,))."""
    import torch
    from ...assembly import _float32_stitcher
    W = len(ak)
    st = _float32_stitcher(stitcher, device)
    dev = next(st.parameters()).device
    A = torch.from_numpy(np.asarray(ak, np.float32)); V = torch.from_numpy(np.asarray(v_head, np.float32))
    Fe = torch.from_numpy(np.asarray(feats, np.float16).astype(np.float32))
    dr = np.zeros((W, 19), np.float32); ls = np.zeros((W, 19), np.float32)
    with torch.inference_mode():
        for i in range(W):
            lo = max(0, i - context + 1)
            dts = torch.ones(1, i - lo + 1, device=dev); dts[:, 0] = 0.0
            o = st(A[None, lo:i + 1].to(dev), V[None, lo:i + 1].to(dev), dts, Fe[None, lo:i + 1].to(dev))
            dr[i] = o[0][0, -1].cpu().numpy(); ls[i] = o[1][0, -1].cpu().numpy()
    Vf = np.asarray(v_head if v_fuse is None else v_fuse, np.float64)
    anchors = 19 + 10 * np.arange(W)
    acc, wnum, vs_sum, vs_num = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for si, a0 in enumerate(anchors):
        a_, kap = ak[si][0], ak[si][1]
        vv, vs = float(Vf[si]), []
        for t in range(18, -1, -1):
            vv = max(vv - a_[t] * DT, 0.0); vs.append(vv)
        vs = np.array(vs[::-1])
        rate = vs * kap + gamma * dr[si]
        wgt = np.exp(-2 * ls[si])
        for t in range(19):
            fr = a0 - 19 + t
            if 0 <= fr < n:
                acc[fr] += rate[t] * wgt[t]; wnum[fr] += wgt[t]; vs_sum[fr] += vs[t]; vs_num[fr] += 1
    w_ = np.where(wnum > 0, acc / np.maximum(wnum, 1e-9), 0.0)
    v_ = k * np.where(vs_num > 0, vs_sum / np.maximum(vs_num, 1), 0.0)
    w_ = np.where(v_ < stop_mps, 0.0, w_)
    P, psi = np.zeros((n, 2)), np.zeros(n)
    for t in range(1, n):
        psi[t] = psi[t - 1] + w_[t] * DT
        P[t] = P[t - 1] + v_[t] * DT * np.array([np.cos(psi[t]), np.sin(psi[t])])
    return P, psi


def _pin_signs_chain(P, Y, gt, n_check=300):
    """kitti_bench's sign pinning: yaw and lateral signs searched independently on the first 300 frames by the mean
    unaligned position error, first best kept."""
    best = None
    for ys in (1.0, -1.0):
        for ls in (1.0, -1.0):
            kp = to_kitti_poses(P[:n_check], Y[:n_check], ys, ls)
            m = min(len(kp), len(gt))
            e = float(np.linalg.norm(kp[:m, :, 3] - gt[:m, :, 3], axis=1).mean())
            if best is None or e < best[2]:
                best = (ys, ls, e)
    return best[0], best[1]


def run_kitti_full(cfg, runner: Optional[BADAS3Runner] = None) -> dict:
    """Whole KITTI drives, poses at every native frame in the devkit format, devkit scores (t_rel, r_rel, ATE), mean over
    the drives (01-10 by default). Frames are padded to 16:9 unless --no-kitti-pad. Three assemblies (--assembly):

      stitcher  windows every `kitti_stride` frames (1.0 s), one stitcher assembly per drive (badas:stitcher[_oracle|_fewshot])
      chain     kitti_bench.chain: anchors every 10 frames chained by path tangents (badas:camera / oracle / fewshot)
      fusion    kitti_chain2 / c2_run: windows every 5 frames, median per-step (v, w), one kappa-preserving rollout
                with the few-shot k (the published "C2 calibrated" row)
      rate_fusion  kitti_fast_eval: the stitcher's rates fused per frame (the published stitcher rows; see
                kitti_rate_fusion)

    The few-shot rows take their factor from --speed-factor (the published rows: 1.077, `reproduce.KITTI_SPEED_FACTOR`) or from
    the `track` factor of --profile; nothing is fitted on whole drives. It is applied where the reference applied it:
    chain in the window's v0; fusion in control space (v and w); stitcher and rate_fusion on the fused speed only
    (kitti_fast_eval's K: the headings stay the zero-shot ones and the positions scale by k)."""
    from ..formats import read_frames
    root = resolve_set(cfg.root, cfg.set_name)
    runner = runner or BADAS3Runner(cfg.model, cfg.device, cfg.dtype, cfg.tf32, cfg.revision)
    if getattr(runner, "streaming", False):
        raise SystemExit("kitti_full runs BADAS-3.0's stitcher / chain assemblies; BADAS-3.1's long-horizon ego is "
                         "MotionStream (--task ego_pose_long --assembly motionstream)")
    scorer = KittiDevkitScorer()
    out_dir = Path(cfg.out).with_suffix(""); out_dir.mkdir(parents=True, exist_ok=True)
    prof, k, n_cal = source_profile(cfg), 1.0, 0
    if cfg.speed_source == "fewshot":
        k, n_cal = fewshot_factor(cfg, prof, "track", None)
        print(f"[kitti] few-shot k = {k:.4f} ({fewshot_note(prof.calibration['track'])})", flush=True)
    assembly = cfg.assembly
    names = STITCHER_NAMES if assembly in ("stitcher", "rate_fusion") else METHOD_NAMES
    seqs = [s.strip() for s in cfg.kitti_seqs.split(",") if s.strip()]
    results = {}
    for seq in seqs:
        gt = np.loadtxt(root / "dataset" / "poses" / f"{seq}.txt").reshape(-1, 3, 4)
        frames = read_frames(root / "dataset" / "sequences" / seq / "image_2.mp4")
        if cfg.kitti_pad:
            frames = [pad_to_training_aspect(f) for f in frames]
        frames = [runner.proc.resize_frame(f) for f in frames]           # once per frame, byte-identical to per window
        gt_speed = np.linalg.norm(np.diff(gt[:, :, 3], axis=0), axis=1) * 10.0
        if assembly == "stitcher":
            n = min(len(frames), len(gt))
            anchors = list(range(19, n, cfg.kitti_stride))
            if anchors[-1] != n - 1:
                anchors.append(n - 1)
            # the fast evaluator's K path: the stitcher reads the head speed at k = 1 and K scales the fused speed only,
            # so the headings are those of the zero-shot assembly and the positions scale by K
            src = "head" if cfg.speed_source == "fewshot" else cfg.speed_source
            _, tok, ak, v0 = _kitti_window_outputs(runner, frames, anchors, src, 1.0, gt_speed, cfg.batch_size)
            at = np.asarray(anchors, dtype=np.float64) / 10.0
            P, psi, t0 = assemble_trajectory(runner.model.stitcher, ak.astype(np.float32), v0.astype(np.float32), at, tok,
                                             device=runner.device, standstill_gate_mps=runner.cfg.standstill_gate_mps,
                                             dt=runner.cfg.dt, context=runner.cfg.stitcher["context_windows"])
            tg = t0 + np.arange(len(P)) * runner.cfg.dt
            tf = np.arange(n) / 10.0
            Pf = np.stack([np.interp(tf, tg, P[:, 0]), np.interp(tf, tg, P[:, 1])], 1)
            psif = np.interp(tf, tg, psi)
            Pf -= Pf[0]; psif -= psif[0]                                   # KITTI poses start at the identity
            Pf *= k                                                        # 1.0 unless few-shot
            sgn = pin_signs(Pf, psif, gt, n_check=300)
            kp, signs = to_kitti_poses(Pf, psif, sgn, sgn), (sgn, sgn)
        elif assembly == "chain":
            n = len(frames)
            anchors = list(range(19, n, CHAIN_STRIDE))
            if anchors[-1] != n - 1:
                anchors.append(n - 1)
            recs, *_ = _kitti_window_outputs(runner, frames, anchors, cfg.speed_source, k, gt_speed, cfg.batch_size)
            P, Y = kitti_chain(recs, anchors, n)
            signs = _pin_signs_chain(P, Y, gt)
            kp = to_kitti_poses(P, Y, *signs)
        elif assembly == "fusion":
            n = len(gt)
            anchors = list(range(19, len(frames), FUSION_STRIDE))
            src = "sensor" if cfg.speed_source == "sensor" else "head"
            recs, *_ = _kitti_window_outputs(runner, frames, anchors, src, 1.0, gt_speed, cfg.batch_size)
            P, Y = kitti_fusion(recs, anchors, n, k)
            sgn = pin_signs(P, Y, gt)
            kp, signs = to_kitti_poses(P, Y, sgn, sgn), (sgn, sgn)
        elif assembly == "rate_fusion":
            n = min(len(frames), len(gt))
            anchors = list(range(19, n, 10))
            _, tok, ak, v0 = _kitti_window_outputs(runner, frames, anchors, "head", 1.0, gt_speed, cfg.batch_size)
            v_fuse = (np.array([np.linalg.norm(gt[a, :, 3] - gt[a - 1, :, 3]) / DT for a in anchors])
                      if cfg.speed_source == "sensor" else None)
            P, Y = kitti_rate_fusion(runner.model.stitcher, ak, v0, tok, n, k, v_fuse,
                                     context=runner.cfg.stitcher["context_windows"], device=runner.device)
            sgn = pin_signs(P, Y, gt)
            kp, signs = to_kitti_poses(P, Y, sgn, sgn), (sgn, sgn)
        else:
            raise ValueError(f"kitti_full: --assembly is stitcher, chain, fusion or rate_fusion, got {assembly!r}")
        with open(out_dir / f"{seq}.txt", "w") as fh:
            for row in kp:
                fh.write(" ".join(f"{x:.6e}" for x in row.reshape(-1)) + "\n")
        results[seq] = {**scorer.score(gt[:len(kp)], kp[:len(gt)]), "sign": list(signs), "n_windows": len(anchors)}
        print(f"[kitti] {seq}: t_rel {results[seq]['t_rel_pct']:.2f}%  r_rel {results[seq]['r_rel_deg_per_100m']:.2f}  "
              f"ATE {results[seq]['ate_m']:.1f} m", flush=True)
    a = np.array([[results[s]["t_rel_pct"], results[s]["r_rel_deg_per_100m"], results[s]["ate_m"]] for s in results])
    summary = {"method": names[cfg.speed_source], "assembly": assembly, "sequences": results,
               "mean": {"t_rel_pct": float(a[:, 0].mean()), "r_rel_deg_per_100m": float(a[:, 1].mean()), "ate_m": float(a[:, 2].mean())},
               "poses_dir": str(out_dir), "_run": {**asdict(cfg), "fewshot": prof.calibration.get("track") if cfg.speed_source == "fewshot" else None,
                        "profile": prof.to_dict(), "calibration_windows": n_cal, "package": "badas3.eval"}}
    json.dump(summary, open(cfg.out, "w"), indent=1)
    print(f"[kitti] mean over {list(results)}: t_rel {summary['mean']['t_rel_pct']:.2f}%  "
          f"r_rel {summary['mean']['r_rel_deg_per_100m']:.2f}  ATE {summary['mean']['ate_m']:.1f} -> {cfg.out}", flush=True)
    return summary


# ============================================================================ our published per-window outputs
PREDICTIONS = Path(__file__).resolve().parents[3] / "results" / "predictions" / "ego"   # in the checkout, with manifest.json


def read_published(path) -> dict:
    """One published cell: {"method", "set", ..., "rows": [...]} from a results/predictions/ego file (gzipped JSONL, line 1
    {"header": {...}}, then one window per line) or a plain JSON cell."""
    import gzip
    path = Path(path)
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt") as f:
            head = json.loads(f.readline())["header"]
            return {**head, "rows": [json.loads(line) for line in f if line.strip()]}
    return json.load(open(path))


def published_files(benchmark: str, set_name: Optional[str] = None, root: Path = PREDICTIONS) -> list:
    """The manifest's files of one benchmark (ego_pose_2s, ego_pose_full_video, ego_speed_v0), sha256-checked."""
    import hashlib
    man = json.load(open(Path(root) / "manifest.json"))
    out = []
    for f in man["files"]:
        if f["benchmark"] != benchmark or (set_name and f["set"] != set_name):
            continue
        p = Path(root) / f["file"]
        if hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]:
            raise SystemExit(f"{p}: not the published bytes (manifest.json sha256 {f['sha256'][:12]})")
        out.append(p)
    return out


def score_published_rows(predictions) -> dict:
    """The ego-pose cells of published per-window results ({"method", "set", "rows": [{key, ate_*, final_*, scale}]}).

    The runs kept per-window errors, not trajectories, so a cell is re-aggregated from its published rows (median / mean /
    p90, metrics.aggregate), not re-scored against rebuilt ground truth."""
    from ..metrics import aggregate
    out = {}
    for p in predictions:
        d = read_published(p)
        rows = d["rows"]
        cell = dict(n=len(rows), sec_per_window=d.get("sec_per_window"), metric=d.get("metric", True),
                    **{k: aggregate([r for r in rows if k in r], k) for k in ("ate_none", "ate_se3", "ate_sim3", "final_none", "scale")
                       if any(k in r for r in rows)}, rows=rows)
        out[f"{d['set']}/{d['method']}"] = cell
    return out
