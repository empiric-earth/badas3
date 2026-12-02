"""MotionStream: long-horizon ego pose on a BADAS-3.1 stream (optional component; replaces the 15 s stitcher).

    from badas3 import BADAS31Model
    from badas3.motionstream import MotionStream, LongEgoPose

    model = BADAS31Model.from_pretrained("<a BADAS-3.1 checkpoint directory>").warmup("cuda")
    ms = MotionStream.from_pretrained("path/to/motionstream").to("cuda").eval()
    stream, ego = model.streamer(), LongEgoPose(ms, model)
    out = stream.start(frames16); ego.push(stream.tokens)            # every trunk tick: push its window tokens
    out = stream.step(frames2);   ego.push(stream.tokens)
    path = ego.past_path(30.0)        # (Q + 1, 3) (x, y, yaw), row 0 = now, row q = q / 2 s ago, current vehicle frame

What it is. A streaming head on the BADAS-3.1 trunk. Every second trunk tick (2 Hz, 0.5 s; the first is the stream's
first output) it reads that tick's features (`tick_features`: window and newest-tubelet token means, the pose and speed
heads' pooled features, the pose controls, the head speed and the tick's own pose-head increment `cinc`) and emits
  * the tick's own SE(2) motion increment over the last 0.5 s: the pose head's chain increment plus a learned residual
    (increment j = pose of tick j - 1 in the frame of tick j; once emitted it never changes);
  * a history correction from its context (log speed scale, yaw-rate bias), applied at read-out to every increment of
    the requested horizon (a calibration learnt from the drive itself; bounded to +-0.15 and +-0.02 rad/s in the
    shipped configuration).
The online past path at any horizon (15 s, 30 s, a whole drive) is the composition of the corrected increments, so the
per-tick cost does not grow with the horizon. Context: a GRU state (unbounded memory) feeding a causal transformer over
the last W ticks (W = 120 = 60 s, 4 layers, d = 256) with a K/V cache in deployment (`MotionStreamState`).

Per-camera mode. (1) Presentation: a camera that is not 16:9 is replicate-padded to 16:9 on both sides before the
square resize (`badas3.presentation.pad_to_aspect`; KITTI gets top / bottom bands, Waymo 3:2 and portrait cameras
left / right). (2) Output calibration (`OutputCalibration`, `fit_output_calibration`): from a few clips of the target
camera with ground-truth speed, v(u) = identity, a robust scalar or a linear map of the model's OWN speed (newest
increment length / 0.5 s), selected by leave-one-clip-out on the path-length ratio; every increment's translation is
multiplied by f(v) / v. The model reads scale from the visual features, so a calibrated speed as input has no effect:
calibrate the output.

Equivalence: the deployed tick (`step`, K/V cache, tick by tick) equals the batched training forward (`forward`) to
float rounding (tests/test_motionstream.py). Weights are not part of the package (`from_pretrained`, `from_checkpoint`).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TICK_S = 0.5                    # MotionStream tick period: every second BADAS-3.1 tick (2 tubelets = 4 frames at 8 Hz)
INPUTS = ("feat", "pose_feat", "speed_feat", "pose_controls", "speed_raw", "cinc")
# A trunk-agnostic tick may give the two pooled head features as one `aux` row instead of pose_feat / speed_feat.
# The shipped configuration ("hyb_bounded"): step mode (no look-ahead), GRU + attention over the last 60 s, bounded
# history corrections.
DEFAULT_CONFIG = {"d": 256, "layers": 4, "heads": 8, "W": 120, "ctx": "hybrid", "gru_hid": 512, "gru_layers": 2,
                  "scale_mode": "bounded", "dropout": 0.1, "ref_layers": 2,
                  "scale_bound": 0.15,  # bounded mode: |log speed scale| <= scale_bound (the yaw-rate bias stays 0.02)
                  "residual": "free",   # the per-tick refinement of the chain step: "free" (additive, may rescale it)
                                        # or "rot" (rotates it, never rescales: the step length is the chain's)
                  # input widths (every one config-driven; these defaults are BADAS-3.1's and load its weights):
                  "feat_dim": 1408,   # width of each token-mean row of `feat` (the trunk's hidden size)
                  "n_vec": 8,         # rows of `feat` (window mean, newest-tubelet mean, its 2 x 3 grid of means)
                  "vec_dim": 64,      # each row's projection before the mix
                  "aux_dim": 512,     # `aux` = [pose_feat, speed_feat], the pose / speed heads' pooled features
                  "ctrl_dim": 43,     # control row: 2 x pose steps (a, 20 kappa) + speed_raw + v/10 + cinc (3) = 2 S + 5
                  "pose_dt": 0.1}     # the pose controls' time step (the chain increment when `cinc` is not given)
WEIGHTS = "model.safetensors"
CONFIG = "config.json"


# ============================================================================ geometry (SE(2), forward-left, yaw CCW)
def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def compose_increments(inc: torch.Tensor) -> torch.Tensor:
    """inc (B, Q, 3) -> path (B, Q + 1, 3): path[:, 0] = identity, path[:, q + 1] = path[:, q] o inc[:, q]."""
    th1 = torch.cumsum(inc[..., 2], 1)                       # heading of pose q + 1
    th0 = th1 - inc[..., 2]                                  # heading of pose q
    c, s = torch.cos(th0), torch.sin(th0)
    dx = c * inc[..., 0] - s * inc[..., 1]
    dy = s * inc[..., 0] + c * inc[..., 1]
    path = torch.stack([torch.cumsum(dx, 1), torch.cumsum(dy, 1), th1], -1)
    return torch.cat([path.new_zeros(path.size(0), 1, 3), path], 1)


def integrate_backward_pose(a, kappa, v0, dt: float = 0.1) -> np.ndarray:
    """`modeling_badas3.integrate_backward` in float64 that also returns the heading: a, kappa (N, T), v0 (N,) ->
    (N, T + 1, 3) (x, y, psi), row T = the anchor (0, 0, 0)."""
    a = np.asarray(a, np.float64)
    k = np.asarray(kappa, np.float64)
    N, T = a.shape
    x = np.zeros(N); y = np.zeros(N); psi = np.zeros(N)
    v = np.asarray(v0, np.float64).reshape(-1).copy()
    out = [np.stack([x, y, psi], -1)]
    for t in range(T - 1, -1, -1):
        x = x - v * np.cos(psi) * dt
        y = y - v * np.sin(psi) * dt
        psi = psi - v * k[:, t] * dt
        v = np.maximum(v - a[:, t] * dt, 0.0)
        out.append(np.stack([x, y, psi], -1))
    return np.stack(out[::-1], 1)


def chain_increment(pose_controls, speed_mps, dt: float = 0.1) -> np.ndarray:
    """The tick's own pose-head increment `cinc`: its window's past track decoded at `speed_mps`, the pose 0.5 s before
    the anchor in the anchor frame. pose_controls (N, 2, 19), speed (N,) -> (N, 3) float32."""
    pc = np.asarray(pose_controls, np.float64)
    P = integrate_backward_pose(pc[:, 0], pc[:, 1], speed_mps, dt)
    return P[:, P.shape[1] - 1 - int(round(TICK_S / dt))].astype(np.float32)


def chain_increment_device(pose_controls: torch.Tensor, speed_raw: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
    """`chain_increment` on the tensors' own device (graph-safe, float64 as trained): pose_controls (N, 2, S), the
    head's raw speed (N,) -> (N, 3) float32. The head speed is max(exp(raw) - 0.1, 0) in float64. On the GPU the
    float64 cos / sin can differ from the host's by float rounding (well below float32)."""
    a = pose_controls[:, 0].double()
    k = pose_controls[:, 1].double()
    v = (torch.exp(speed_raw.reshape(-1).double()) - 0.1).clamp_min(0.0)
    T = a.shape[1]
    x = torch.zeros_like(v)
    y = torch.zeros_like(v)
    psi = torch.zeros_like(v)
    keep = int(round(TICK_S / dt))                    # steps back from the anchor
    for i, t in enumerate(range(T - 1, -1, -1)):
        x = x - v * torch.cos(psi) * dt
        y = y - v * torch.sin(psi) * dt
        psi = psi - v * k[:, t] * dt
        v = (v - a[:, t] * dt).clamp_min(0.0)
        if i + 1 == keep:
            break
    return torch.stack([x, y, psi], -1).float()


# ============================================================================ features of a BADAS-3.1 tick
@torch.no_grad()
def tick_features(model, tokens: torch.Tensor, streams: Optional[Sequence] = None) -> Dict[str, torch.Tensor]:
    """A BADAS-3.1 (or 3.0) window's tokens (B, 2048, D) -> MotionStream's per-tick inputs (B, ...), computed in fp32
    and stored as during training: `feat` (B, 8, D) the window-token mean, the newest-tubelet mean and its 2 x 3 grid of
    means (fp16); `pose_feat`, `speed_feat` (B, 256) the pose / speed heads' pooled features (fp16); `pose_controls`
    (B, 2, 19); `speed_raw` (B,); `cinc` (B, 3) the chain increment at the head speed. `streams` (CUDA, two): the
    token means and the speed head run beside the pose head, each on its own stream (the same ops, the same values)."""
    base = getattr(model, "base", model)
    cur = torch.cuda.current_stream() if streams is not None else None
    with torch.autocast(tokens.device.type, enabled=False):
        dt = base.risk_head.q.dtype
        tok = tokens.to(dt)
        B, N, D = tok.shape
        T, gh, gw = model.config.token_grid
        pooled = base.pool(tok)
        ph, sh = base.pose_head, base.speed_head
        if streams is not None:
            for st in streams:
                st.wait_stream(cur)
        with torch.cuda.stream(streams[0]) if streams is not None else _nullctx():
            new = tok[:, -gh * gw:].reshape(B, gh, gw, D)
            grid = F.adaptive_avg_pool2d(new.permute(0, 3, 1, 2), (2, 3)).flatten(2).transpose(1, 2)    # (B, 6, D)
            feat = torch.cat([tok.mean(1, keepdim=True), new.mean((1, 2))[:, None], grid], 1)
        with torch.cuda.stream(streams[1]) if streams is not None else _nullctx():
            sf = sh.trunk(pooled)
            sr = sh.out(sf).squeeze(-1)
        pf = ph.trunk(pooled)
        pc = ph.out(pf).view(-1, 2, ph.n_coef) @ ph.basis(pf.dtype, pf.device)
        if streams is not None:
            for st in streams:
                cur.wait_stream(st)
    cinc = chain_increment_device(pc.float(), sr.float(), float(model.config.dt))      # on the device, float64
    return {"feat": feat.half(), "pose_feat": pf.half(), "speed_feat": sf.half(), "pose_controls": pc.float(),
            "speed_raw": sr.float(), "cinc": cinc}


def _nullctx():
    import contextlib
    return contextlib.nullcontext()


# ============================================================================ modules
class TickEncoder(nn.Module):
    """Per-tick embedding: n_vec token means, the pose / speed pooled features (`aux`), the controls, the head speed and
    cinc. Every width comes from the config (DEFAULT_CONFIG)."""

    def __init__(self, d: int, n_vec: int = 8, feat_dim: int = 1408, aux_dim: int = 512, vec_dim: int = 64,
                 ctrl_dim: int = 43):
        super().__init__()
        self.n_vec, self.feat_dim, self.aux_dim, self.ctrl_dim = n_vec, feat_dim, aux_dim, ctrl_dim
        self.vec_norm = nn.LayerNorm(feat_dim)
        self.vec_proj = nn.Linear(feat_dim, vec_dim)
        self.vec_mix = nn.Linear(n_vec * vec_dim, d)
        self.aux = nn.Sequential(nn.LayerNorm(aux_dim), nn.Linear(aux_dim, d))
        self.ctrl = nn.Sequential(nn.Linear(ctrl_dim, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, feat, aux, pose_controls, speed_raw, cinc):
        """feat (..., n_vec, feat_dim), aux (..., aux_dim), pose_controls (..., 2, S), speed_raw (...), cinc (..., 3)."""
        if feat.shape[-2:] != (self.n_vec, self.feat_dim) or aux.shape[-1] != self.aux_dim:
            raise ValueError(f"MotionStream inputs: feat {tuple(feat.shape[-2:])} / aux {aux.shape[-1]}, the config says "
                             f"({self.n_vec}, {self.feat_dim}) / {self.aux_dim}")
        if 2 * pose_controls.shape[-1] + 5 != self.ctrl_dim:
            raise ValueError(f"MotionStream inputs: {pose_controls.shape[-1]} pose steps give a control row of "
                             f"{2 * pose_controls.shape[-1] + 5}, the config's ctrl_dim is {self.ctrl_dim}")
        v = self.vec_proj(self.vec_norm(feat.float())).flatten(-2)
        x = self.vec_mix(v) + self.aux(aux.float())
        vh = (torch.exp(speed_raw.float()) - 0.1).clamp_min(0.0)
        ci = cinc.float()
        c = torch.cat([pose_controls[..., 0, :].float(), 20.0 * pose_controls[..., 1, :].float(), speed_raw.float()[..., None],
                       vh[..., None] / 10.0, ci[..., :1] / 5.0, ci[..., 1:2], 20.0 * ci[..., 2:3]], -1)
        return self.norm(x + self.ctrl(c))


class LocalAttnLayer(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.n2(x)))


class LocalCausalTF(nn.Module):
    """Causal attention over the last W ticks (i - W < j <= i) with a learned bias per head and distance."""

    def __init__(self, d: int, layers: int, heads: int, W: int, dropout: float):
        super().__init__()
        self.W, self.heads = W, heads
        self.layers = nn.ModuleList([LocalAttnLayer(d, heads, dropout) for _ in range(layers)])
        self.rel = nn.Parameter(torch.zeros(heads, W))
        self.norm = nn.LayerNorm(d)

    def bias(self, valid: torch.Tensor) -> torch.Tensor:
        B, T = valid.shape
        i = torch.arange(T, device=valid.device)
        dist = i[:, None] - i[None]                                                    # (T, T) i - j
        ok = (dist >= 0) & (dist < self.W)
        b = self.rel[:, dist.clamp(0, self.W - 1)]                                     # (H, T, T)
        ok = ok[None] & valid[:, None, :]
        ok = ok | torch.eye(T, dtype=torch.bool, device=valid.device)[None]            # a padded query attends itself
        return torch.where(ok[:, None], b[None], torch.full_like(b[None], float("-inf")))

    def forward(self, x, valid):
        bias = self.bias(valid)
        for layer in self.layers:
            x = layer(x, bias)
        return self.norm(x)


class GRUContext(nn.Module):
    """A stacked GRU memory updated once per tick (unbounded horizon, O(1) state)."""

    def __init__(self, d: int, hid: int, layers: int, dropout: float):
        super().__init__()
        self.inp = nn.Linear(d, hid)
        self.gru = nn.GRU(hid, hid, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Linear(hid, d), nn.LayerNorm(d))
        self.skip = nn.Linear(d, d)

    def forward(self, x, valid):
        h, _ = self.gru(self.inp(x))           # padded ticks only trail a stream: a plain scan is exact for valid ones
        return self.out(h) + self.skip(x)


class HybridContext(nn.Module):
    """The GRU state feeding the sliding-window causal transformer."""

    def __init__(self, d, hid, gru_layers, layers, heads, W, dropout):
        super().__init__()
        self.gruc = GRUContext(d, hid, gru_layers, dropout)
        self.att = LocalCausalTF(d, layers, heads, W, dropout)

    def forward(self, x, valid):
        return self.att(self.gruc(x, valid), valid)


HIST_COLS = 6                   # a history row: the increment (3), the correction (2), the output calibration ratio (1)


class TickHistory:
    """The per-tick history the read-out composes, as one float32 device buffer (capacity, B, 6) grown geometrically:
    a tick costs one row write instead of three small tensors kept in Python lists (whose allocations and objects grew
    with the stream). Rows are in tick order; `rows(Q)` gives the newest Q, newest first."""

    def __init__(self, batch_size: int, device=None, capacity: int = 256):
        self.buf = torch.zeros(max(1, int(capacity)), int(batch_size), HIST_COLS, device=device)
        self.n = 0

    def __len__(self) -> int:
        return self.n

    def clear(self) -> None:
        self.n = 0

    def next_row(self) -> torch.Tensor:
        """The (B, 6) row of the next tick (grown first when full); `commit` makes it count."""
        if self.n == self.buf.size(0):
            grown = self.buf.new_zeros(2 * self.buf.size(0), *self.buf.shape[1:])
            grown[:self.n].copy_(self.buf)
            self.buf = grown
        return self.buf[self.n]

    def commit(self) -> None:
        self.n += 1

    def append(self, R: torch.Tensor, corr: torch.Tensor, ratio: torch.Tensor) -> None:
        row = self.next_row()
        row[:, 0:3].copy_(R)
        row[:, 3:5].copy_(corr)
        row[:, 5].copy_(ratio)
        self.commit()

    def rows(self, Q: Optional[int] = None) -> torch.Tensor:
        """(B, Q, 6): the newest Q ticks (default all), newest first (contiguous)."""
        Q = self.n if Q is None else Q
        return self.buf[self.n - Q:self.n].flip(0).transpose(0, 1).contiguous()

    def column(self, lo: int, hi: int) -> List[torch.Tensor]:
        return [self.buf[i, :, lo:hi] for i in range(self.n)]


@dataclass
class MotionStreamState:
    """Deployment state of `batch` streams: the GRU state, the attention K/V of the last W ticks per layer, which of
    those slots hold a tick, and the per-tick history (`history`: each tick's increment, correction and output
    calibration ratio). `R`, `corr`, `ratio` read the history as per-tick lists (B, 3) / (B, 2) / (B,)."""
    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None
    ok: Optional[torch.Tensor] = None
    s: Optional[torch.Tensor] = None
    history: Optional[TickHistory] = None
    members: Optional[list] = None                            # an ensemble: each member's own state

    @property
    def ticks(self) -> int:
        return 0 if self.history is None else len(self.history)

    @property
    def R(self) -> List[torch.Tensor]:
        return [] if self.history is None else self.history.column(0, 3)

    @property
    def corr(self) -> List[torch.Tensor]:
        return [] if self.history is None else self.history.column(3, 5)

    @property
    def ratio(self) -> List[torch.Tensor]:
        return [] if self.history is None else [r[:, 0] for r in self.history.column(5, 6)]

    def nbytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in (self.k, self.v, self.s) if t is not None)

    def reset_(self) -> None:
        """Back to a fresh stream, in place: the same tensors (a recorded graph that reads them stays valid), zeroed
        as `init_state` makes them, and an empty history."""
        for st in (self.members or []) + [self]:
            for t in (st.k, st.v, st.ok, st.s):
                if t is not None:
                    t.zero_()
            if st.history is not None:
                st.history.clear()


def record_tick(state: MotionStreamState, R: torch.Tensor, corr: torch.Tensor,
                calibration: "Optional[OutputCalibration]" = None) -> None:
    """Append one tick to the history the read-out composes: its increment, its correction, its output calibration."""
    if state.history is None:
        state.history = TickHistory(R.size(0), R.device)
    if calibration is None:
        ratio = torch.ones(R.size(0), device=R.device)
    else:
        ratio = calibration.ratio(R[:, :2].norm(dim=-1) * torch.exp(corr[:, 0]) / TICK_S)   # its own speed
    state.history.append(R, corr, ratio)


def state_tensors(state: MotionStreamState) -> list:
    """The tensors a tick advances in place (a single model's or every ensemble member's)."""
    sts = state.members if state.members is not None else [state]
    return [t for st in sts for t in (st.k, st.v, st.ok, st.s) if t is not None]


class MotionStream(nn.Module):
    """The module (module docstring). `config`: DEFAULT_CONFIG keys (ctx: attn | gru | hybrid; scale_mode: free |
    bounded). Only the step mode (each tick's increment from its own features and its past; no look-ahead) is part
    of the library."""

    def __init__(self, config: Optional[dict] = None):
        super().__init__()
        c = {**DEFAULT_CONFIG, **(config or {})}
        if c.get("mode", "step") != "step" or int(c.get("L", 1)) != 1:
            raise ValueError("MotionStream: only the step mode (L = 1) is part of the library")
        if c["ctx"] not in ("attn", "gru", "hybrid") or c["scale_mode"] not in ("free", "bounded"):
            raise ValueError(f"MotionStream: ctx {c['ctx']!r} / scale_mode {c['scale_mode']!r} not supported")
        if c["residual"] not in ("free", "rot") or not float(c["scale_bound"]) > 0:
            raise ValueError(f"MotionStream: residual {c['residual']!r} (free | rot) / scale_bound {c['scale_bound']!r} (> 0)")
        self.config = c
        d, heads, W, dropout = int(c["d"]), int(c["heads"]), int(c["W"]), float(c["dropout"])
        self.d, self.W, self.ctx, self.scale_mode = d, W, c["ctx"], c["scale_mode"]
        self.scale_bound, self.residual = float(c["scale_bound"]), c["residual"]
        self.tick = TickEncoder(d, n_vec=int(c["n_vec"]), feat_dim=int(c["feat_dim"]), aux_dim=int(c["aux_dim"]),
                                vec_dim=int(c["vec_dim"]), ctrl_dim=int(c["ctrl_dim"]))
        if self.ctx == "attn":
            self.tf = LocalCausalTF(d, int(c["layers"]), heads, W, dropout)
        elif self.ctx == "gru":
            self.tf = GRUContext(d, int(c["gru_hid"]), int(c["gru_layers"]), dropout)
        else:
            self.tf = HybridContext(d, int(c["gru_hid"]), int(c["gru_layers"]), int(c["layers"]), heads, W, dropout)
        self.glob = nn.Linear(d, 2)
        nn.init.normal_(self.glob.weight, std=1e-3)
        nn.init.zeros_(self.glob.bias)
        self.lag = nn.Parameter(torch.randn(1, d) * 0.02)
        self.newest = nn.Linear(d, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.ref = nn.TransformerEncoder(enc, int(c["ref_layers"]), enable_nested_tensor=False)
        self.ref_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))
        nn.init.normal_(self.ref_out[1].weight, std=1e-3)
        nn.init.zeros_(self.ref_out[1].bias)

    # ------------------------------------------------------------------ inputs
    def tick_inputs(self, x: Dict[str, torch.Tensor]):
        """A tick dict -> (feat, aux, pose_controls, speed_raw, cinc). `aux` may be given whole or as pose_feat +
        speed_feat (concatenated in that order); `cinc` (the chain increment) is derived from the pose controls at the
        head speed when absent (`chain_increment`, pose_dt). Any trunk whose features have the config's widths works."""
        aux = x["aux"] if "aux" in x else torch.cat([x["pose_feat"], x["speed_feat"]], -1)
        cinc = x.get("cinc")
        if cinc is None:
            pc, sr = x["pose_controls"], x["speed_raw"]
            lead = pc.shape[:-2]
            cinc = chain_increment_device(pc.float().reshape(-1, 2, pc.shape[-1]), sr.float().reshape(-1),
                                          float(self.config["pose_dt"])).view(*lead, 3)
        return x["feat"], aux, x["pose_controls"], x["speed_raw"], cinc

    # ------------------------------------------------------------------ parts
    def _rec(self):
        return self.tf if self.ctx == "gru" else (self.tf.gruc if self.ctx == "hybrid" else None)

    def _att(self):
        return None if self.ctx == "gru" else (self.tf.att if self.ctx == "hybrid" else self.tf)

    def correction(self, g: torch.Tensor) -> torch.Tensor:
        """(..., 2) raw global output -> (log speed scale, yaw-rate bias rad/s)."""
        if self.scale_mode == "free":
            return torch.stack([g[..., 0], 0.1 * g[..., 1]], -1)
        b = self.scale_bound
        return torch.stack([b * torch.tanh(g[..., 0] / b), 0.02 * torch.tanh(0.1 * g[..., 1] / 0.02)], -1)

    def _increment(self, h: torch.Tensor, cinc: torch.Tensor) -> torch.Tensor:
        """Context h (..., d) and chain increment (..., 3) -> the tick's increment (..., 3)."""
        lead = h.shape[:-1]
        tok = (h + self.lag[0] + self.newest(h)).reshape(-1, 1, self.d)
        r = self.ref_out(self.ref(tok)).float().view(*lead, 3)
        ci = cinc.float()
        if self.residual == "rot":                     # rotate the chain step by 0.1 r1 rad: its length stays the chain's
            th = 0.1 * r[..., 1]
            c_, s_ = torch.cos(th), torch.sin(th)
            return torch.stack([c_ * ci[..., 0] - s_ * ci[..., 1], s_ * ci[..., 0] + c_ * ci[..., 1],
                                ci[..., 2] + 0.05 * r[..., 2]], -1)
        return torch.stack([ci[..., 0] + 0.5 * r[..., 0], ci[..., 1] + 0.2 * r[..., 1], ci[..., 2] + 0.05 * r[..., 2]], -1)

    # ------------------------------------------------------------------ batched (training) form
    def forward(self, x: Dict[str, torch.Tensor], valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """x[k] (B, T, ...) per tick, oldest first; valid (B, T) (padded ticks only at the end of a stream) ->
        {"R": (B, T, 3) each tick's increment before the history correction, "corr": (B, T, 2)}."""
        ins = self.tick_inputs(x)
        e = self.tick(*ins)
        if valid is None:
            valid = torch.ones(e.shape[:2], dtype=torch.bool, device=e.device)
        h = self.tf(e, valid)
        return {"R": self._increment(h, ins[-1]), "corr": self.correction(self.glob(h).float())}

    # ------------------------------------------------------------------ deployment form
    def init_state(self, batch_size: int = 1, device=None) -> MotionStreamState:
        device = device or next(self.parameters()).device
        st = MotionStreamState()
        att, rec = self._att(), self._rec()
        if att is not None:
            nl, H = len(att.layers), att.heads
            st.k = torch.zeros(nl, batch_size, H, self.W, self.d // H, device=device)
            st.v = torch.zeros_like(st.k)
            st.ok = torch.zeros(self.W, dtype=torch.bool, device=device)
        if rec is not None:
            g = rec.gru
            st.s = torch.zeros(g.num_layers, batch_size, g.hidden_size, device=device)
        st.history = TickHistory(batch_size, device)
        return st

    @torch.no_grad()
    def tick_once(self, xi: Dict[str, torch.Tensor], state: MotionStreamState):
        """One tick's (increment (B, 3), corr (B, 2)) from its inputs; the state's tensors advance in place (the attention
        keys / values of the last W ticks, which slots hold a tick, the GRU state), so the tick can be recorded as a CUDA
        graph. The history is not touched (`step` records it)."""
        att, rec = self._att(), self._rec()
        ins = self.tick_inputs(xi)
        e = self.tick(*(t[:, None] for t in ins)).float()                               # (B, 1, d)
        B, d = e.size(0), self.d
        h = e
        if rec is not None:
            o, hn = rec.gru(rec.inp(e), state.s)
            state.s.copy_(hn.float())
            h = rec.out(o) + rec.skip(e)
        if att is not None:
            H = att.heads
            state.ok.copy_(torch.cat([state.ok[1:], torch.ones(1, dtype=torch.bool, device=state.ok.device)]))
            bias = torch.where(state.ok, att.rel.flip(-1), torch.full_like(att.rel, float("-inf")))[None, :, None]
            for li, layer in enumerate(att.layers):
                q, k, v = layer.qkv(layer.n1(h)).view(B, 1, 3, H, d // H).permute(2, 0, 3, 1, 4)
                kc = torch.cat([state.k[li][:, :, 1:], k.float()], 2)
                vc = torch.cat([state.v[li][:, :, 1:], v.float()], 2)
                state.k[li].copy_(kc)
                state.v[li].copy_(vc)
                a = F.scaled_dot_product_attention(q, kc.to(q.dtype), vc.to(q.dtype), attn_mask=bias.to(q.dtype))
                h = h + layer.o(a.transpose(1, 2).reshape(B, 1, d))
                h = h + layer.mlp(layer.n2(h))
            h = att.norm(h)
        h = h.float()[:, 0]
        return self._increment(h, ins[-1].to(h.device)), self.correction(self.glob(h).float())

    @torch.no_grad()
    def step(self, xi: Dict[str, torch.Tensor], state: MotionStreamState, calibration: "Optional[OutputCalibration]" = None):
        """One tick: xi[k] (B, ...) this tick's inputs (`tick_features`) -> (increment (B, 3), corr (B, 2)); the state
        advances (`tick_once`) and records the tick in its history."""
        R, corr = self.tick_once(xi, state)
        record_tick(state, R, corr, calibration)
        return R, corr

    @staticmethod
    def read_out(state: MotionStreamState, horizon_ticks: Optional[int] = None, use_corr: bool = True,
                 corr_mode: str = "commit") -> torch.Tensor:
        """The online past path at the newest tick over `horizon_ticks` ticks (default: every tick so far) ->
        (B, Q + 1, 3), row q = the pose of the tick q ticks back in the current frame (row 0 the identity).
        corr_mode "commit" (the default, the shipped read-out): each increment keeps the correction of the tick that
        emitted it (applied once, never revised), so the past path does not move between ticks; "retro" (the research
        read-out, kept for parity checks): the newest tick's history correction rescales every increment of the
        horizon."""
        n = state.ticks
        if n == 0:
            raise ValueError("no MotionStream tick yet")
        Q = n if horizon_ticks is None else max(1, min(int(horizon_ticks), n))
        h = state.history.rows(Q)                                                       # (B, Q, 6), newest first
        R = h[..., 0:3]
        r = h[..., 5]                                                                   # (B, Q)
        R = torch.cat([R[..., :2] * r[..., None], R[..., 2:]], -1)
        if use_corr:
            if corr_mode == "commit":
                c = h[..., 3:5]                                                         # (B, Q, 2), each increment's own
                R = torch.cat([R[..., :2] * torch.exp(c[..., :1]), R[..., 2:] + TICK_S * c[..., 1:2]], -1)
            elif corr_mode == "retro":
                c = h[:, 0, 3:5]
                R = torch.cat([R[..., :2] * torch.exp(c[:, None, :1]), R[..., 2:] + TICK_S * c[:, None, 1:2]], -1)
            else:
                raise ValueError(f"corr_mode {corr_mode!r}: retro or commit")
        return compose_increments(R)

    # ------------------------------------------------------------------ checkpoints
    def save_pretrained(self, save_directory: str) -> None:
        from safetensors.torch import save_file
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, CONFIG), "w") as f:
            json.dump({"model_type": "badas31_motionstream", "motionstream": self.config}, f, indent=2, sort_keys=True)
        save_file({k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()},
                  os.path.join(save_directory, WEIGHTS), metadata={"format": "pt", "model": "badas31_motionstream"})

    @classmethod
    def from_pretrained(cls, path_or_repo: str, revision: Optional[str] = None, subfolder: str = "", **hub) -> "MotionStream":
        """A directory (or hub repo / subfolder) with config.json {"motionstream": {...}} and model.safetensors."""
        from safetensors.torch import load_file
        from .modeling_badas31 import _resolve
        d = _resolve(path_or_repo, revision=revision, subfolder=subfolder, **hub)
        with open(os.path.join(d, CONFIG)) as f:
            cfg = json.load(f).get("motionstream", {})
        m = cls(cfg)
        m.load_state_dict(load_file(os.path.join(d, WEIGHTS)), strict=True)
        return m.eval()

    @classmethod
    def from_checkpoint(cls, path: str, config: Optional[dict] = None) -> "MotionStream":
        """A raw training checkpoint (a torch file with the state dict under "model", or the state dict itself). The
        configuration comes from, in order: `config` given here, a config stored in the checkpoint ("config" /
        "motionstream", or architecture keys of "args"), and the widths and sizes read from the weights themselves
        (`config_from_state_dict`), over DEFAULT_CONFIG. Any value that disagrees with the weights raises, so a
        checkpoint of another trunk (badas-3-edge: feat_dim 384) loads with its own widths or not at all. The weights
        do not determine scale_mode, scale_bound or residual: give them (`config`) for a checkpoint trained with
        non-default values (e.g. {"scale_bound": 0.6, "residual": "rot"}) unless the checkpoint stores them."""
        import argparse
        with torch.serialization.safe_globals([argparse.Namespace]):
            ck = torch.load(path, map_location="cpu", weights_only=True)
        sd = ck
        if isinstance(ck, dict):
            for key in ("model", "state_dict"):
                if isinstance(ck.get(key), dict):
                    sd = ck[key]
                    break
        stored = {}
        if isinstance(ck, dict) and sd is not ck:
            for key in ("config", "motionstream"):
                if isinstance(ck.get(key), dict):
                    stored.update(ck[key].get("motionstream", ck[key]))
            args = ck.get("args")
            args = vars(args) if isinstance(args, argparse.Namespace) else (args if isinstance(args, dict) else {})
            stored.update({k: v for k, v in args.items() if k in DEFAULT_CONFIG and k not in stored})
        inferred = config_from_state_dict(sd)
        cfg = {**DEFAULT_CONFIG, **inferred, **stored, **(config or {})}
        bad = {k: (cfg[k], v) for k, v in inferred.items() if cfg[k] != v}
        if bad:
            raise ValueError("MotionStream.from_checkpoint: the configuration disagrees with the weights in " + str(path)
                             + ": " + ", ".join(f"{k} = {a!r} but the weights say {b!r}" for k, (a, b) in bad.items()))
        m = cls(cfg)
        m.load_state_dict(sd, strict=True)
        return m.eval()


def config_from_state_dict(sd: Dict[str, torch.Tensor]) -> dict:
    """The MotionStream configuration values a state dict determines: the input widths (feat_dim from vec_proj's input,
    vec_dim its output, n_vec from vec_mix, aux_dim from the aux LayerNorm, ctrl_dim from the control Linear's input),
    d, the context type and its sizes (gru_hid, gru_layers, layers, heads and W from the relative-position table), and
    ref_layers. scale_mode, scale_bound, residual, dropout and pose_dt are not in the weights."""
    def has(prefix):
        return any(k.startswith(prefix) for k in sd)

    def count(prefix):
        return len({k[len(prefix):].split(".")[0] for k in sd if k.startswith(prefix)})
    need = ("tick.vec_proj.weight", "tick.vec_mix.weight", "tick.aux.0.weight", "tick.ctrl.0.weight", "tick.norm.weight")
    missing = [k for k in need if k not in sd]
    if missing:
        raise ValueError(f"not a MotionStream state dict: missing {missing}")
    vp = sd["tick.vec_proj.weight"]
    c = {"feat_dim": int(vp.shape[1]), "vec_dim": int(vp.shape[0]), "aux_dim": int(sd["tick.aux.0.weight"].shape[0]),
         "ctrl_dim": int(sd["tick.ctrl.0.weight"].shape[1]), "d": int(sd["tick.norm.weight"].shape[0])}
    mix_in = int(sd["tick.vec_mix.weight"].shape[1])
    if mix_in % c["vec_dim"]:
        raise ValueError(f"vec_mix input {mix_in} is not a multiple of vec_dim {c['vec_dim']}")
    c["n_vec"] = mix_in // c["vec_dim"]
    if has("tf.gruc.") and has("tf.att."):
        c["ctx"], gru, att = "hybrid", "tf.gruc.", "tf.att."
    elif has("tf.gru."):
        c["ctx"], gru, att = "gru", "tf.", None
    elif has("tf.rel"):
        c["ctx"], gru, att = "attn", None, "tf."
    else:
        raise ValueError("MotionStream state dict: unknown context (no tf.gruc / tf.att, tf.gru or tf.rel weights)")
    if gru is not None:
        c["gru_hid"] = int(sd[gru + "gru.weight_hh_l0"].shape[1])
        c["gru_layers"] = sum(1 for k in sd if k.startswith(gru + "gru.weight_hh_l"))
    if att is not None:
        heads, W = sd[att + "rel"].shape
        c["heads"], c["W"], c["layers"] = int(heads), int(W), count(att + "layers.")
    c["ref_layers"] = count("ref.layers.")
    return c


class MotionStreamEnsemble(nn.Module):
    """A per-tick ensemble of MotionStream members (the research ENS: every member ticks on its own state; the mean of
    their increments and the mean of their history corrections are what is read out). Same interface as MotionStream:
    `forward`, `init_state`, `step`; `MotionStream.read_out` reads its state."""

    def __init__(self, members: Sequence[MotionStream]):
        super().__init__()
        if not members:
            raise ValueError("an ensemble needs at least one member")
        self.members = nn.ModuleList(members)
        m0 = members[0]
        if any(m.config != m0.config for m in members[1:]):
            raise ValueError("ensemble members must share one configuration")
        self.config = dict(m0.config)

    def tick_inputs(self, x):
        return self.members[0].tick_inputs(x)

    def forward(self, x: Dict[str, torch.Tensor], valid: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        outs = [m(x, valid) for m in self.members]
        return {"R": torch.stack([o["R"].float() for o in outs]).mean(0),
                "corr": torch.stack([o["corr"].float() for o in outs]).mean(0)}

    def init_state(self, batch_size: int = 1, device=None) -> MotionStreamState:
        st = MotionStreamState()
        st.members = [m.init_state(batch_size, device) for m in self.members]
        for m in st.members:                       # the ensemble's mean is what is recorded: one history, on the ensemble
            m.history = None
        st.history = TickHistory(batch_size, device or next(self.parameters()).device)
        return st

    @torch.no_grad()
    def tick_once(self, xi: Dict[str, torch.Tensor], state: MotionStreamState, streams: Optional[Sequence] = None):
        """Every member ticks on its own state (in place); -> the mean increment and the mean correction. `streams` (CUDA,
        one per member): the members run side by side, each on its own stream after the current one, joined before
        the mean (the same kernels on the same inputs: the same values; how `LongEgoPose` records its graph)."""
        if streams is None:
            outs = [m.tick_once(xi, s) for m, s in zip(self.members, state.members)]
        else:
            cur = torch.cuda.current_stream()
            outs = []
            for m, s, br in zip(self.members, state.members, streams):
                br.wait_stream(cur)
                with torch.cuda.stream(br):
                    outs.append(m.tick_once(xi, s))
            for br in streams:
                cur.wait_stream(br)
        return torch.stack([o[0] for o in outs]).mean(0), torch.stack([o[1] for o in outs]).mean(0)

    @torch.no_grad()
    def step(self, xi: Dict[str, torch.Tensor], state: MotionStreamState, calibration: "Optional[OutputCalibration]" = None):
        R, corr = self.tick_once(xi, state)
        record_tick(state, R, corr, calibration)
        return R, corr

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        for i, m in enumerate(self.members):
            m.save_pretrained(os.path.join(save_directory, f"seed{i}"))
        with open(os.path.join(save_directory, CONFIG), "w") as f:
            json.dump({"model_type": "badas31_motionstream_ensemble", "members": [f"seed{i}" for i in range(len(self.members))]},
                      f, indent=2)


def load_long_ego(path: str):
    """A long_ego/ directory: one MotionStream (config.json "motionstream" + model.safetensors) or an ensemble
    (config.json "members": sub-directories, each one MotionStream)."""
    with open(os.path.join(path, CONFIG)) as f:
        cfg = json.load(f)
    if "members" in cfg:
        return MotionStreamEnsemble([MotionStream.from_pretrained(os.path.join(path, d)) for d in cfg["members"]]).eval()
    return MotionStream.from_pretrained(path)


def online_paths(R: torch.Tensor, corr: torch.Tensor, horizon_ticks: int, ticks: Optional[torch.Tensor] = None,
                 use_corr: bool = True, ratio: Optional[torch.Tensor] = None, corr_mode: str = "commit") -> torch.Tensor:
    """Batched read-out of `forward`: R (B, T, 3), corr (B, T, 2) -> (B, n, Q + 1, 3), the online past path at each tick
    of `ticks` (default all) over Q = horizon_ticks ticks (rows that reach before the stream's first tick repeat it:
    mask them). `ratio` (B, T): the output calibration per tick. `corr_mode` as MotionStream.read_out."""
    B, T, _ = R.shape
    if ticks is None:
        ticks = torch.arange(T, device=R.device)
    if ratio is not None:
        R = torch.cat([R[..., :2] * ratio[..., None], R[..., 2:]], -1)
    q = torch.arange(horizon_ticks, device=R.device)
    jq = (ticks[:, None] - q[None]).clamp(0, T - 1)                                    # (n, Q)
    inc = R[:, jq]                                                                     # (B, n, Q, 3)
    if use_corr and corr_mode == "commit":
        c = corr[:, jq]                                                                # (B, n, Q, 2): each increment's own
        inc = torch.cat([inc[..., :2] * torch.exp(c[..., :1]), inc[..., 2:] + TICK_S * c[..., 1:2]], -1)
    elif use_corr:
        if corr_mode != "retro":
            raise ValueError(f"corr_mode {corr_mode!r}: retro or commit")
        c = corr[:, ticks]
        inc = torch.cat([inc[..., :2] * torch.exp(c[..., :1])[:, :, None], inc[..., 2:] + TICK_S * c[..., 1:2][:, :, None]], -1)
    n = inc.size(1)
    return compose_increments(inc.reshape(B * n, horizon_ticks, 3)).view(B, n, horizon_ticks + 1, 3)


# ============================================================================ per-camera output calibration (R3)
@dataclass
class OutputCalibration:
    """v(u) = identity | scalar c u | linear (a + b u) u, on the model's own speed u (m/s). `ratio(u)` = f(u) / u
    multiplies each increment's translation at its own tick."""
    kind: str = "identity"
    params: Dict[str, float] = field(default_factory=dict)
    info: Dict = field(default_factory=dict)

    def f(self, u):
        u = np.asarray(u, np.float64) if not isinstance(u, torch.Tensor) else u
        if self.kind == "identity":
            return u
        if self.kind == "scalar":
            return self.params["c"] * u
        if self.kind == "linear":
            return (self.params["a"] + self.params["b"] * u) * u
        raise ValueError(f"unknown calibration {self.kind!r}")

    def ratio(self, u: torch.Tensor) -> torch.Tensor:
        u = u.float()
        return torch.where(u > 1e-3, self.f(u) / u.clamp_min(1e-3), torch.ones_like(u))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "OutputCalibration":
        return cls(d.get("kind", "identity"), dict(d.get("params", {})), dict(d.get("info", {})))


def fit_output_calibration(clips: Sequence[tuple]) -> OutputCalibration:
    """BADAS-VO protocol R3. `clips`: per shot clip of the target camera, (u, g) arrays per MotionStream tick: u the
    model's own speed (`model_speed`), g the true speed. Candidates identity / robust scalar (median g / u) / linear
    (a + b u) u (kept only with 0.7 < a < 1.4 and |b| < 0.02), on ticks with u > 0.1 and g > 1 m/s; the one with the
    smallest leave-one-clip-out error |sum f(u) / sum g - 1| is refitted on every clip. One clip: the scalar."""
    cs = []
    for u, g in clips:
        u, g = np.asarray(u, np.float64), np.asarray(g, np.float64)
        ok = np.isfinite(u) & np.isfinite(g)
        if ok.sum() >= 4:
            cs.append((u[ok], g[ok]))

    def fit(kind, sub):
        if kind == "identity":
            return OutputCalibration("identity")
        u = np.concatenate([c[0] for c in sub]); g = np.concatenate([c[1] for c in sub])
        m = (u > 0.1) & (g > 1.0)
        if m.sum() < 3:
            return None
        if kind == "scalar":
            return OutputCalibration("scalar", {"c": float(np.median(g[m] / u[m]))})
        A = np.stack([u[m], u[m] ** 2], 1)
        a, b = np.linalg.lstsq(A, g[m], rcond=None)[0]
        if not (0.7 < a < 1.4 and abs(b) < 0.02):
            return None
        return OutputCalibration("linear", {"a": float(a), "b": float(b)})

    cv = {}
    if len(cs) <= 1:
        sel = "scalar"
    else:
        for kind in ("identity", "scalar", "linear"):
            es = []
            for i in range(len(cs)):
                cal = fit(kind, cs[:i] + cs[i + 1:])
                if cal is None:
                    es = None
                    break
                es.append(abs(float(np.sum(cal.f(cs[i][0]))) / max(float(cs[i][1].sum()), 1e-6) - 1.0))
            if es is not None:
                cv[kind] = float(np.mean(es))
        sel = min(cv, key=cv.get) if cv else "identity"
    cal = (fit(sel, cs) if cs else None) or OutputCalibration("identity")
    cal.info = {"selected": cal.kind, "cv_err": cv, "n_clips": len(cs), "rule": "R3 leave-one-clip-out"}
    return cal


def model_speed(R: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
    """The speed implied by MotionStream's own output at each tick: |increment| x exp(log scale) / 0.5 s."""
    return R[..., :2].norm(dim=-1) * torch.exp(corr[..., 0]) / TICK_S


# ============================================================================ online use on a BADAS-3.1 stream
class LongEgoPose:
    """MotionStream driven by a stream of trunk ticks. Call `push_features(features)` after every trunk tick that has
    an output, with that tick's inputs (any trunk: `feat` (B, n_vec, feat_dim), `aux` (B, aux_dim) or pose_feat +
    speed_feat, `pose_controls` (B, 2, S), `speed_raw` (B,), and optionally `cinc` (B, 3), the chain step); every second
    call, starting with the first, is a MotionStream tick. With a BADAS-3.1 model, `push(tokens)` does the same from the
    window tokens (`tick_features`). `past_path(seconds)` reads the online past path at the newest MotionStream tick
    (None before the first).

    On CUDA a tick is one recorded graph (the features, every ensemble member side by side, the mean), recorded once per
    LongEgoPose and kept across `reset` (the state is reset in place). It is replayed on a side stream after the input
    copy, so the caller's next work (the next frame) is not queued behind it; `past_path` and `reset` wait for it."""

    def __init__(self, motionstream: MotionStream, model=None, batch_size: int = 1,
                 calibration: Optional[OutputCalibration] = None, corr_mode: str = "commit"):
        self.ms, self.model, self.calibration = motionstream, model, calibration
        if corr_mode not in ("retro", "commit"):
            raise ValueError(f"corr_mode {corr_mode!r}: retro or commit")
        self.corr_mode = corr_mode                               # read-out of the history correction (MotionStream.read_out)
        self.batch_size = int(batch_size)
        self.device = next(self.ms.parameters()).device
        self.state = self.ms.init_state(self.batch_size, self.device)
        self._graph = None                       # the recorded tick (CUDA): inputs -> features -> members -> mean
        self._side = self._branches = self._done = self._consumed = None
        self.outputs = 0
        self.times: List[float] = []

    @classmethod
    def for_model(cls, model, batch_size: int = 1, calibration: Optional[OutputCalibration] = None) -> "LongEgoPose":
        """The model's shipped long-ego component (its release spec `long_ego`: a MotionStream ensemble with the commit
        read-out), on the model's device."""
        ms = model.load_long_ego()
        return cls(ms.to(next(model.parameters()).device).eval(), model, batch_size, calibration,
                   model.release.long_ego.readout)

    @property
    def _cuda(self) -> bool:
        return self.device.type == "cuda"

    def _join(self) -> None:
        """The current stream waits for the last queued tick (no host synchronisation)."""
        if self._done is not None:
            torch.cuda.current_stream(self.device).wait_event(self._done)

    def reset(self) -> None:
        """Forget the stream: the state is zeroed in place (as `init_state` makes it), the history emptied; a recorded
        tick graph stays valid."""
        if self._cuda:
            self._join()
            self.fence()
        self.state.reset_()
        self.outputs = 0
        self.times = []

    def _core(self, inp, streams=None):
        """One tick's (R, corr) from the static input: window tokens (with a model) or a feature dict. `streams`: the
        ensemble members' streams (CUDA); the first two also carry the feature branches."""
        if torch.is_tensor(inp):
            feats = tick_features(self.model, inp, streams=None if streams is None else streams[:2])
        else:
            feats = inp
        if streams is not None:
            return self.ms.tick_once(feats, self.state, streams=streams)
        return self.ms.tick_once(feats, self.state)

    def _graphed(self, inp):
        """(B, HIST_COLS) of one tick from the recorded graph: R, corr and a ratio of 1. Records the graph on first use
        (three warm-up ticks and the capture, the state saved and restored around them: recording does not advance
        the stream)."""
        g = self._graph
        if g is None:
            static = inp.clone() if torch.is_tensor(inp) else {k: v.clone() for k, v in inp.items()}
            ens = isinstance(self.ms, MotionStreamEnsemble)
            from ._streams import graph_capture, new_stream
            self._branches = [new_stream(self.device) for _ in self.ms.members] if ens else None
            self._side = new_stream(self.device)
            self._cap_stream = new_stream(self.device)          # kept: the graph lives on
            ts = state_tensors(self.state)
            snap = [t.clone() for t in ts]
            cur = torch.cuda.current_stream(self.device)
            self._side.wait_stream(cur)
            with torch.cuda.stream(self._side):
                for _ in range(3):
                    self._core(static, self._branches)
            cur.wait_stream(self._side)
            graph = torch.cuda.CUDAGraph()
            # its own capture stream (and so its own cuBLAS workspace): the tick replays on a side stream, concurrently
            # with the trunk's next graphs
            with graph_capture(graph, stream=self._cap_stream):
                R, corr = self._core(static, self._branches)
                out = torch.cat([R, corr, torch.ones_like(R[:, :1])], -1)
            for t, v in zip(ts, snap):
                t.copy_(v)
            del snap
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()                  # the warm-up's blocks, cached for a side stream not used again
            g = self._graph = {"graph": graph, "in": static, "out": out}
        return g

    def prepare(self, example) -> "LongEgoPose":
        """Record the CUDA tick graph now (from an input of the right shape: window tokens or a feature dict), so that
        the first output of the first stream does not pay for it. The stream is not advanced."""
        if self._cuda and self._graph is None:
            self._graphed(example)
        return self

    def _copy_in(self, g, inp) -> None:
        if torch.is_tensor(inp):
            g["in"].copy_(inp)
        else:
            for k, v in inp.items():
                g["in"][k].copy_(v)

    def fence(self) -> None:
        """The current stream waits until the last tick pushed with `after` has copied its input: call it before the
        input (the streamer's window tokens) is overwritten. No host synchronisation."""
        if self._consumed is not None:
            torch.cuda.current_stream(self.device).wait_event(self._consumed)
            self._consumed = None

    def _tick(self, inp, t, after=None) -> None:
        if self._cuda:
            g = self._graphed(inp)
            cur = torch.cuda.current_stream(self.device)
            hist = self.state.history
            side = self._side
            grows = len(hist) == hist.buf.size(0)
            if grows:                                            # the buffer grows on this stream, after the ticks
                self._join()                                     # that wrote it
            row = hist.next_row()
            if grows:                                            # and this tick's row is written (side stream) after
                side.wait_stream(cur)                            # the new buffer's fill and copy (`after` alone does
                hist.buf.record_stream(side)                     # not order them); the buffer is used there too
            if after is None:                                    # in stream order: copied here, then the side stream
                self._join()                                     # the previous tick has finished reading the input
                self._copy_in(g, inp)
                side.wait_stream(cur)
            else:                                                # from `after` (the input is final): copied on the
                side.wait_event(after)                           # side stream; `fence` guards the input
                with torch.cuda.stream(side):
                    self._copy_in(g, inp)
                    self._consumed = torch.cuda.Event()
                    self._consumed.record(side)
            with torch.cuda.stream(side):                        # the side stream runs the ticks in order: a tick's
                g["graph"].replay()                              # input copy follows the previous tick's replay
                row.copy_(g["out"])
                if self.calibration is not None:
                    R, corr = row[:, 0:3], row[:, 3:5]
                    row[:, 5].copy_(self.calibration.ratio(R[:, :2].norm(dim=-1) * torch.exp(corr[:, 0]) / TICK_S))
                ev = torch.cuda.Event()
                ev.record(self._side)
            self._done = ev
            hist.commit()
        else:
            R, corr = self._core(inp)
            record_tick(self.state, R, corr, self.calibration)
        self.times.append(float("nan") if t is None else float(t))

    @torch.no_grad()
    def push(self, tokens: torch.Tensor, t: Optional[float] = None, after=None) -> bool:
        """One BADAS-3.1 output, its window tokens (B, 2048, D): `push_features(tick_features(model, tokens))`. Returns
        True when it was a MotionStream tick. `after` (CUDA): an event recorded when `tokens` are final (the streamer's
        `tokens_ready`, right after the trunk): the tick then starts from it on the side stream, beside the heads that
        are still running, and the caller calls `fence()` before `tokens` are overwritten. Without it the tick follows
        the work already queued on the current stream."""
        if self.model is None:
            raise ValueError("push(tokens) needs the trunk's model; give a trunk-agnostic tick to push_features")
        k = self.outputs
        self.outputs += 1
        if k % 2:                                                # not a MotionStream tick: no features needed
            return False
        self._tick(tokens, t, after)
        return True

    @torch.no_grad()
    def push_features(self, features: Dict[str, torch.Tensor], t: Optional[float] = None) -> bool:
        """One trunk output as MotionStream's per-tick inputs (class docstring). Returns True when it was a MotionStream
        tick."""
        k = self.outputs
        self.outputs += 1
        if k % 2:
            return False
        self._tick({key: val.to(self.device) for key, val in features.items()}, t)
        return True

    def past_path(self, horizon_s: Optional[float] = None, use_corr: bool = True) -> Optional[np.ndarray]:
        """(Q + 1, 3) for batch 1, else (B, Q + 1, 3): (x forward, y left, yaw CCW) of the MotionStream ticks back from
        the newest, every 0.5 s, in the current vehicle frame; `horizon_s` None = since the stream started."""
        if self.state.ticks == 0:
            return None
        if self._cuda:
            self._join()
        Q = None if horizon_s is None else int(math.ceil(float(horizon_s) / TICK_S - 1e-9))
        P = MotionStream.read_out(self.state, Q, use_corr, self.corr_mode).float().cpu().numpy()
        return P[0] if self.batch_size == 1 else P


__all__ = ["MotionStream", "MotionStreamEnsemble", "config_from_state_dict", "load_long_ego", "MotionStreamState", "LongEgoPose", "OutputCalibration", "fit_output_calibration",
           "tick_features", "online_paths", "model_speed", "compose_increments", "chain_increment", "chain_increment_device",
           "record_tick", "DEFAULT_CONFIG",
           "TICK_S"]
