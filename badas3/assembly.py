"""Trajectory assembly: many 2 s windows -> one long ego trajectory, no alignment step.

Per window the pose head gives (a, kappa) on 19 past steps and the speed head gives
the anchor speed v0. The `Stitcher` reads a causal context of the last `context`
windows (pooled backbone tokens + controls + v0 + window spacing) and emits, for the
newest window, a per-step yaw-rate correction and a per-step log sigma. Overlapping
windows are fused per 0.1 s grid step by inverse variance (exp(-2 log sigma)), rates
are zeroed where the fused speed is below the standstill gate, and one integration of
the fused rates and speeds gives the trajectory.

Conventions (must hold or the output is mirrored):
  * positions in FLU: x forward, y left, metres; heading psi counter-clockwise positive
  * windows are END-anchored: a window at anchor time t covers [t - 1.9 s, t]
  * a window's 19 rate steps land on grid indices anchor-19 .. anchor-1

`assemble_trajectory` is a bit-exact port of the exp005 reference; `TrajectoryAssembler`
is the streaming form (push one window at a time, get the trajectory so far).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

ArrayLike = Union[np.ndarray, torch.Tensor, Sequence[float]]


def window_step_speeds(a: np.ndarray, v0: float, dt: float = 0.1) -> np.ndarray:
    """Backward-integrated per-step speeds (19,) from the accel curve and anchor v0.
    Identical to the pose head's decode (speeds clamp at 0)."""
    vv = float(v0)
    vs = []
    for t in range(len(a) - 1, -1, -1):
        vv = max(vv - a[t] * dt, 0.0)
        vs.append(vv)
    return np.array(vs[::-1])


def _grid_span(steps: int, dt: float) -> float:
    """steps * dt without float drift (19 * 0.1 is 1.9 exactly, as in the reference)."""
    return round(steps * dt, 9)


def _fuse_and_integrate(ak: np.ndarray, v0: np.ndarray, anchor_t: np.ndarray, dr: np.ndarray, ls: np.ndarray,
                        standstill_gate_mps: float, dt: float, steps: int):
    """Inverse-variance fusion of per-window rates on the dt grid, then one integration."""
    W = len(anchor_t)
    t0 = float(anchor_t[0]) - _grid_span(steps, dt)
    n = int(round((anchor_t[-1] - t0) / dt)) + 1
    acc = np.zeros(n); wn = np.zeros(n); vsum = np.zeros(n); vn = np.zeros(n)
    for s in range(W):
        vs = window_step_speeds(ak[s, 0], v0[s], dt)
        rate = vs * ak[s, 1] + dr[s]
        wgt = np.exp(-2 * ls[s])
        a0 = int(round((anchor_t[s] - t0) / dt))
        for t in range(steps):
            fr = a0 - steps + t
            if 0 <= fr < n:
                acc[fr] += rate[t] * wgt[t]; wn[fr] += wgt[t]
                vsum[fr] += vs[t]; vn[fr] += 1
    w_ = np.where(wn > 0, acc / np.maximum(wn, 1e-9), 0.0)
    v_ = np.where(vn > 0, vsum / np.maximum(vn, 1), 0.0)
    w_ = np.where(v_ < standstill_gate_mps, 0.0, w_)        # standstill gate
    P = np.zeros((n, 2)); psi = np.zeros(n)
    for t in range(1, n):
        psi[t] = psi[t - 1] + w_[t] * dt
        P[t] = P[t - 1] + v_[t] * dt * np.array([np.cos(psi[t]), np.sin(psi[t])])
    return P, psi, t0, n, v_, w_


def _float32_stitcher(stitcher: nn.Module, device=None) -> nn.Module:
    """The stitcher always runs in float32 (that is how it was validated, bit-exact against the
    reference). A model loaded in bf16/fp16 carries a low-precision stitcher, so return a float32
    copy in that case (10.7M parameters, negligible); otherwise the module itself, moved and eval'd."""
    import copy
    st = stitcher
    if device is not None:
        st = st.to(device)
    if next(st.parameters()).dtype != torch.float32:
        st = copy.deepcopy(st).float()
    return st.eval()


@torch.inference_mode()
def assemble_trajectory(
    stitcher_module: nn.Module,
    ak: ArrayLike,
    v0: ArrayLike,
    anchor_t: ArrayLike,
    tok: ArrayLike,
    device: Optional[Union[str, torch.device]] = None,
    standstill_gate_mps: float = 0.5,
    dt: float = 0.1,
    context: int = 8,
    return_rates: bool = False,
):
    """One clip -> one trajectory (offline form).

    ak (W, 2, 19) pose-head controls per window; v0 (W,) anchor speeds in m/s, the speed used for each
    window (a source's speed factor is already in it: `BADAS3Output.speed_mps`);
    anchor_t (W,) window anchor times in seconds (increasing); tok (W, 128, 1408)
    pooled backbone tokens. `device` defaults to the stitcher's own device.
    Returns P (n, 2) positions in FLU metres on the dt grid, heading psi (n,) CCW+,
    and the grid start time t0 = anchor_t[0] - 1.9 s. With return_rates=True also the fused
    per-step speed (n,) m/s and yaw rate (n,) rad/s that were integrated (what an overlay
    shows on its speed gauge).
    """
    st = _float32_stitcher(stitcher_module, device)
    device = next(st.parameters()).device
    steps = int(getattr(st, "steps", 19))
    ak_np = np.asarray(ak.detach().cpu().numpy() if isinstance(ak, torch.Tensor) else ak)
    v0_np = np.asarray(v0.detach().cpu().numpy() if isinstance(v0, torch.Tensor) else v0)
    anchor_np = np.asarray(anchor_t.detach().cpu().numpy() if isinstance(anchor_t, torch.Tensor) else anchor_t)
    W = len(anchor_np)
    A = torch.from_numpy(np.asarray(ak_np, np.float32))[None].to(device)
    V = torch.from_numpy(np.asarray(v0_np, np.float32))[None].to(device)
    if isinstance(tok, torch.Tensor):
        Fe = tok.to(device=device, dtype=torch.float32)[None]
    else:
        Fe = torch.from_numpy(np.asarray(tok, np.float32))[None].to(device)
    dr = np.zeros((W, steps)); ls = np.zeros((W, steps))
    for s in range(W):                                        # causal: the last `context` windows end at s
        lo = max(0, s - context + 1)
        dts = torch.from_numpy(np.diff(anchor_np[lo:s + 1], prepend=anchor_np[lo])).float()[None].to(device)
        d, l, _ = st(A[:, lo:s + 1], V[:, lo:s + 1], dts, Fe[:, lo:s + 1])
        dr[s] = d[0, -1].cpu().numpy()
        ls[s] = l[0, -1].cpu().numpy()
    P, psi, t0, _, v_f, w_f = _fuse_and_integrate(ak_np, v0_np, anchor_np, dr, ls, standstill_gate_mps, dt, steps)
    if return_rates:
        return P, psi, t0, v_f, w_f
    return P, psi, t0


def to_forward_right(P: np.ndarray) -> np.ndarray:
    """Model frame is forward/left (FLU, y left, yaw CCW+). Many renderers and BEV tools
    use forward/right (y right, yaw CW+). This negates the second column; do the same to
    any heading you draw from psi."""
    Q = np.array(P, copy=True)
    Q[..., 1] = -Q[..., 1]
    return Q


@dataclass
class AssembledTrajectory:
    """Trajectory so far on the dt grid. Steps at index >= provisional_from_index still
    overlap windows that have not arrived yet and will move on later pushes."""
    positions: np.ndarray          # (n, 2) metres, forward/left
    heading: np.ndarray            # (n,) radians, CCW+
    t0: float                      # time of grid index 0, seconds
    times: np.ndarray              # (n,) seconds
    provisional_from_index: int
    speed: Optional[np.ndarray] = None       # (n,) fused speed m/s that was integrated
    yaw_rate: Optional[np.ndarray] = None    # (n,) fused yaw rate rad/s

    @property
    def anchor_position(self) -> np.ndarray:
        return self.positions[-1]


def _to_device(x: torch.Tensor, device) -> torch.Tensor:
    """A small host tensor to `device` through pinned memory, so the copy does not make the host wait for queued work."""
    device = torch.device(device)
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True)
    return x.to(device)


def _dev_f32(v, device) -> torch.Tensor:
    """One window speed as a 0-d float32 on `device` (a host float rounded to float32, as the stitcher input always was)."""
    if isinstance(v, torch.Tensor):
        return v
    return _to_device(torch.tensor(v, dtype=torch.float32), device)


class LazyAssembledTrajectory(AssembledTrajectory):
    """An AssembledTrajectory computed on first read (`TrajectoryAssembler.trajectory` at the time it was made): the
    streaming session hands one out per assembler push, so a tick only pays for the fuse-and-integrate when the trail
    is read. The same values as an eager one."""

    _FIELDS = ("positions", "heading", "t0", "times", "provisional_from_index", "speed", "yaw_rate")

    def __init__(self, compute):
        object.__setattr__(self, "_compute", compute)
        object.__setattr__(self, "_value", None)

    def resolve(self) -> AssembledTrajectory:
        v = object.__getattribute__(self, "_value")
        if v is None:
            v = object.__getattribute__(self, "_compute")()
            object.__setattr__(self, "_value", v)
            object.__setattr__(self, "_compute", None)
        return v

    def __getattribute__(self, name):
        if name in LazyAssembledTrajectory._FIELDS:
            return getattr(LazyAssembledTrajectory.resolve(self), name)
        return object.__getattribute__(self, name)


class TrajectoryAssembler:
    """Streaming trajectory assembly. Push one window per model call; read the trajectory.

    The stitcher output for a window depends only on that window and the `context - 1`
    before it, so each push runs the stitcher once on the last `context` windows and
    caches the newest correction. The fusion and integration are recomputed over all
    pushed windows (cheap numpy over a few hundred windows), which makes the streaming
    result identical to `assemble_trajectory` on the same windows.
    """

    def __init__(
        self,
        stitcher: nn.Module,
        context: int = 8,
        dt: float = 0.1,
        standstill_gate_mps: float = 0.5,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.stitcher = _float32_stitcher(stitcher, device)
        self.device = next(self.stitcher.parameters()).device
        self.context = int(context)
        self.dt = float(dt)
        self.standstill_gate_mps = float(standstill_gate_mps)
        self.steps = int(getattr(self.stitcher, "steps", 19))
        self.reset()

    def reset(self) -> None:
        self._ak: List[np.ndarray] = []           # (2, 19) float32 each
        self._v0: List = []                         # host floats, or 0-d float32 device tensors
        self._anchor: List[float] = []
        self._dr: List[np.ndarray] = []           # (19,) yaw-rate correction per window
        self._ls: List[np.ndarray] = []           # (19,) log sigma per window
        self._ctx_tok: Deque[torch.Tensor] = deque(maxlen=self.context)   # (128, 1408) float32 on device

    def __len__(self) -> int:
        return len(self._anchor)

    @torch.inference_mode()
    def add(self, pooled_tokens: ArrayLike, pose_controls: ArrayLike, speed_mps: float, anchor_t: float) -> None:
        """Push one window without assembling: the stitcher runs on the causal context ending at it and its outputs
        stay on the device. pooled_tokens (128, 1408) from `BADAS3Output.pooled_tokens[b]`; pose_controls (2, 19)
        from `BADAS3Output.pose_controls[b]`; speed_mps the speed used for this window;
        anchor_t the window's end time in seconds (must increase)."""
        if isinstance(pooled_tokens, torch.Tensor):
            tok = pooled_tokens.detach().to(device=self.device, dtype=torch.float32)
        else:
            tok = torch.from_numpy(np.asarray(pooled_tokens, np.float32)).to(self.device)
        if tok.ndim == 3 and tok.shape[0] == 1:
            tok = tok[0]
        if isinstance(pose_controls, torch.Tensor):
            ak = pose_controls.detach().float().to(self.device)          # stays on the device (no host sync)
        else:
            ak = torch.from_numpy(np.ascontiguousarray(np.asarray(pose_controls, np.float32))).to(self.device)
        if ak.ndim == 3 and ak.shape[0] == 1:
            ak = ak[0]
        if tuple(ak.shape) != (2, self.steps):
            raise ValueError(f"pose_controls must be (2, {self.steps}), got {tuple(ak.shape)}")
        anchor_t = float(anchor_t)
        if self._anchor and anchor_t <= self._anchor[-1]:
            raise ValueError(f"anchor_t must increase: {anchor_t} after {self._anchor[-1]}")
        if isinstance(speed_mps, torch.Tensor):       # a device speed: read on the host only when the trail is assembled
            v0 = speed_mps.detach().reshape(()).to(device=self.device, dtype=torch.float32)
        else:
            v0 = float(speed_mps)
        self._ak.append(ak); self._v0.append(v0); self._anchor.append(anchor_t)
        self._ctx_tok.append(tok)
        # stitcher on the causal context ending at this window
        lo = len(self._anchor) - len(self._ctx_tok)
        anchors = np.asarray(self._anchor[lo:], dtype=np.float64)
        A = torch.stack(self._ak[lo:], 0)[None]
        V = torch.stack([_dev_f32(v, self.device) for v in self._v0[lo:]])[None]
        dts = _to_device(torch.from_numpy(np.diff(anchors, prepend=anchors[0])).float()[None], self.device)
        Fe = torch.stack(list(self._ctx_tok), 0)[None]
        d, l, _ = self.stitcher(A, V, dts, Fe)
        self._dr.append(d[0, -1]); self._ls.append(l[0, -1])              # on the device until `trajectory` reads them

    @torch.inference_mode()
    def push(self, pooled_tokens: ArrayLike, pose_controls: ArrayLike, speed_mps: float,
             anchor_t: float) -> AssembledTrajectory:
        """`add` one window, then the trajectory so far (`trajectory`)."""
        self.add(pooled_tokens, pose_controls, speed_mps, anchor_t)
        return self.trajectory()

    def trajectory(self) -> AssembledTrajectory:
        """Fuse and integrate everything pushed so far."""
        if not self._anchor:
            raise RuntimeError("no windows pushed yet")
        return self._assemble(list(self._ak), list(self._v0), list(self._anchor), list(self._dr), list(self._ls))

    def lazy_trajectory(self) -> "LazyAssembledTrajectory":
        """`trajectory` as of now, computed when first read (the windows pushed so far are captured, not copied)."""
        if not self._anchor:
            raise RuntimeError("no windows pushed yet")
        snap = (list(self._ak), list(self._v0), list(self._anchor), list(self._dr), list(self._ls))
        return LazyAssembledTrajectory(lambda: self._assemble(*snap))

    def _assemble(self, ak_l, v0_l, anchor_l, dr_l, ls_l) -> AssembledTrajectory:
        ak = torch.stack(ak_l, 0).cpu().numpy(); v0 = np.asarray([float(v) for v in v0_l], np.float64)
        anchor = np.asarray(anchor_l, np.float64)
        dr = torch.stack(dr_l, 0).cpu().numpy(); ls = torch.stack(ls_l, 0).cpu().numpy()
        P, psi, t0, n, v_f, w_f = _fuse_and_integrate(ak, v0, anchor, dr, ls, self.standstill_gate_mps,
                                                      self.dt, self.steps)
        times = t0 + np.arange(n) * self.dt
        return AssembledTrajectory(P, psi, t0, times, max(0, n - self.steps), v_f, w_f)


__all__ = ["assemble_trajectory", "window_step_speeds", "to_forward_right", "AssembledTrajectory",
           "LazyAssembledTrajectory", "TrajectoryAssembler"]
