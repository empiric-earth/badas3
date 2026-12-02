"""Stitcher training data: per-window model outputs over long clips + the GT track.

One npz per long clip (the contract of ego_bench/stitcher_extract.py):

    feats     (W, 128, 1408) float16   pooled backbone tokens of every window
    ak        (W, 2, 19)     float32   pose-head (a, kappa) sampled on the 19 past steps
    v0        (W,)           float32   speed used for that window (head or sensor), m/s
    anchor_t  (W,)           float32   anchor time of each window, seconds on the clip clock
    gt        (N, 2 or 3)    float32   GT ego position track (x, y[, z]) in a fixed ground frame
    gt_t      (N,)           float32   GT sample times, same clock as anchor_t

Windows are extracted every `stride_frames` frames at 8 Hz (4 = 0.5 s); the
trainer takes every `window_stride`-th one (2 = 1 s anchor stride, S = 8 windows
= 9 s of context). GT y sign: badas3 is forward-left (FLU); a legacy
forward-right corpus needs StitcherConfig.gt_y_sign = -1.

`extract_stitcher_clip` produces such a file from a long video with the model
itself, so new cameras can be added without the reference repositories.
"""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..targets import DT


# ============================================================================ dataset
def gt_heading(gt: np.ndarray, gt_t: np.ndarray, t0: float, T: int, y_sign: float = 1.0):
    """GT position, unwrapped heading, speed and climb rate on the sample's 10 Hz grid."""
    ts = t0 + np.arange(T) * DT
    gx = np.interp(ts, gt_t, gt[:, 0]); gy = np.interp(ts, gt_t, y_sign * gt[:, 1])
    gz = np.interp(ts, gt_t, gt[:, 2]) if gt.shape[1] > 2 else np.zeros(T)
    dx, dy = np.gradient(gx), np.gradient(gy)
    sp = np.hypot(dx, dy) / DT
    h = np.arctan2(dy, dx)
    h[sp < 0.5] = np.nan                                   # heading undefined at stops: forward-fill
    for i in range(1, T):
        if np.isnan(h[i]):
            h[i] = h[i - 1]
    h[np.isnan(h)] = 0.0
    return np.stack([gx, gy], -1), np.unwrap(h), sp, np.gradient(gz) / DT


class StitcherClips(Dataset):
    """Fixed-length chunks of S windows from npz clips. Item: feats (S,128,1408) f32, ak (S,2,19),
    v0 (S,), dts (S,), gxy (T,2), gh (T,), gsp (T,), gcz (T,), T."""

    def __init__(self, files, S: int = 8, window_stride: int = 2, chunk_step: int = 2, y_sign: float = 1.0):
        self.S, self.y_sign = S, y_sign
        self.samples, self.turn_mag = [], []
        for f in files:
            z = np.load(f)
            W = len(z["anchor_t"])
            idxs = np.arange(0, W, window_stride)
            g, gt_t = z["gt"], z["gt_t"].astype(np.float64)
            d = np.diff(g[:, :2], axis=0)
            sp = np.linalg.norm(d, axis=1) / np.maximum(np.diff(gt_t), 1e-6)
            h = np.arctan2(y_sign * d[:, 1], d[:, 0])
            for i in range(1, len(h)):
                if sp[i] < 0.5:
                    h[i] = h[i - 1]
            hat = np.interp(z["anchor_t"][idxs], gt_t[1:], np.unwrap(h))
            for s0 in range(0, len(idxs) - S + 1, chunk_step):
                self.samples.append((f, idxs[s0:s0 + S]))
                self.turn_mag.append(float(np.abs(np.diff(hat[s0:s0 + S])).max()) if S > 1 else 0.0)
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        f, wi = self.samples[i]
        if f not in self._cache:
            if len(self._cache) > 40:
                self._cache.clear()
            self._cache[f] = dict(np.load(f))
        z = self._cache[f]
        at = z["anchor_t"][wi].astype(np.float64)
        dts = np.diff(at, prepend=at[0])
        t0 = at[0] - 1.9
        T = int(round((at[-1] - t0) / DT)) + 1
        gxy, gh, gsp, gcz = gt_heading(z["gt"], z["gt_t"].astype(np.float64), t0, T, self.y_sign)
        return (torch.from_numpy(z["feats"][wi].astype(np.float32)), torch.from_numpy(z["ak"][wi]),
                torch.from_numpy(z["v0"][wi]), torch.from_numpy(dts.astype(np.float32)),
                torch.from_numpy(gxy.astype(np.float32)), torch.from_numpy(gh.astype(np.float32)),
                torch.from_numpy(gsp.astype(np.float32)), torch.from_numpy(gcz.astype(np.float32)), T)


def collate_stitcher(batch):
    """Truncate every GT track to the shortest T in the batch and stack."""
    T = min(b[-1] for b in batch)
    out = []
    for j in range(8):
        out.append(torch.stack([b[j][:T] if j >= 4 else b[j] for b in batch]))
    return out + [T]


# ============================================================================ extraction
def load_gt_track(path: str):
    """GT (N, 3) xyz + times from an egomotion parquet (timestamp us, x, y, z) or an npz (gt, gt_t)."""
    if path.endswith(".npz"):
        z = np.load(path)
        g = np.asarray(z["gt"], dtype=np.float64)
        t = np.asarray(z["gt_t"], dtype=np.float64)
        if g.shape[1] == 2:
            g = np.concatenate([g, np.zeros((len(g), 1))], 1)
        return g[:, :3], t - t[0]
    import pandas as pd
    eg = pd.read_parquet(path)
    t = eg["timestamp"].values.astype(np.float64) / 1e6
    return eg[["x", "y", "z"]].values.astype(np.float64), t - t[0]


@torch.inference_mode()
def extract_stitcher_clip(model, video: str, gt_xyz: np.ndarray, gt_t: np.ndarray, out_npz: str,
                          stride_frames: int = 4, device: str = "cuda", speed_source: str = "head",
                          sensor_speed_fn=None, amp: bool = True) -> Optional[str]:
    """Run the model over a long video at 8 Hz and write the npz described in the module docstring.
    Frame k of the 8 Hz grid is the source frame nearest to k / 8 s. v0 comes from the speed head
    unless speed_source == "sensor", in which case sensor_speed_fn(anchor_t) supplies it."""
    from ...processing_badas3 import BADAS3VideoProcessor
    proc = BADAS3VideoProcessor(model.config)
    cap = cv2.VideoCapture(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(bgr, (proc.image_size, proc.image_size),
                                              interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return None
    n_src = len(frames)
    dur = min((n_src - 1) / src_fps, float(gt_t[-1]))
    t8 = np.arange(0.0, dur + 1e-9, 1.0 / proc.fps)
    idx8 = np.clip(np.round(t8 * src_fps).astype(int), 0, n_src - 1)
    feats, aks, v0s, at = [], [], [], []
    i = proc.num_frames - 1
    dtype = torch.bfloat16 if amp else torch.float32
    while i < len(t8):
        clip = np.stack([frames[idx8[j]] for j in range(i - proc.num_frames + 1, i + 1)])
        x = torch.from_numpy(proc.normalize_np(clip))[None].to(device)
        kw = {}
        if speed_source == "sensor":
            kw = {"speed_source": "sensor", "speed_mps": torch.tensor([float(sensor_speed_fn(t8[i]))], device=device)}
        with torch.autocast("cuda", dtype=dtype, enabled=amp and device.startswith("cuda")):
            out = model(x, **kw)
        feats.append(out.pooled_tokens[0].half().cpu().numpy())
        aks.append(out.pose_controls[0].float().cpu().numpy().astype(np.float32))
        v0s.append(float(out.speed_mps[0]))
        at.append(float(t8[i]))
        i += stride_frames
    if not at:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez_compressed(out_npz, feats=np.stack(feats), ak=np.stack(aks), v0=np.array(v0s, np.float32),
                        anchor_t=np.array(at, np.float32), gt=gt_xyz.astype(np.float32), gt_t=gt_t.astype(np.float32))
    return out_npz


__all__ = ["gt_heading", "StitcherClips", "collate_stitcher", "load_gt_track", "extract_stitcher_clip"]
