"""BADAS-3.0: one video backbone, four driving tasks, one forward pass.

    model = BADAS3Model.from_pretrained("empiricearth/badas-3.0").cuda().eval()
    out = model(pixel_values_videos)                 # (B, 3, 16, 256, 256), see BADAS3VideoProcessor
    out.trajectory_xy   (B, 6, 64, 2)  metres, forward/left, 0.1 s grid, 6.4 s
    out.pose_xy         (B, 20, 2)     the last 1.9 s of ego motion, row 19 = now
    out.speed_mps       (B,)           ego speed now
    out.risk_prob       (B,)           collision risk in this window

Every head reads the same backbone tokens; the pose, speed and stitcher heads
read a 4x4 spatially pooled copy (128 tokens). Speed can come from the model's
own head (deployment), a sensor, or the head scaled by a per-camera few-shot
constant; the trajectory heads integrate (a, kappa) controls with whichever
speed is selected, so the switch is explicit and auditable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence


def _preload_wheel_cudnn() -> None:
    """A system cuDNN on LD_LIBRARY_PATH shadows the torch wheel's and the first convolution fails
    (CUDNN_STATUS_SUBLIBRARY_*). Preloading the wheel's sublibraries with RTLD_GLOBAL, in dependency order and before
    the first convolution, makes cuDNN reuse them. A self-contained copy of badas3/_cudnn.py's preload, because this
    file also runs from the Hub root (`trust_remote_code`) without the package; a no-op without a foreign cuDNN or
    without the nvidia-cudnn wheel, and never raises."""
    import ctypes, importlib.util, os
    from pathlib import Path
    try:
        spec = importlib.util.find_spec("nvidia.cudnn")
        own = next((Path(p, "lib").resolve() for p in ((spec.submodule_search_locations or []) if spec else [])
                    if any(Path(p, "lib").glob("libcudnn*.so*"))), None)
        foreign = [e for e in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
                   if e and os.path.isdir(e) and any(Path(e).glob("libcudnn*.so*")) and Path(e).resolve() != own]
        if own is None or not foreign:
            return
        for name in ("libcudnn_graph", "libcudnn_engines_precompiled", "libcudnn_engines_runtime_compiled",
                     "libcudnn_heuristic", "libcudnn_ops", "libcudnn_cnn", "libcudnn_adv", "libcudnn"):
            for f in sorted(own.glob(f"{name}.so*"))[:1]:
                ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
    except Exception:                       # pragma: no cover  (the package's import warns; never break loading)
        pass


_preload_wheel_cudnn()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformers import PreTrainedModel  # noqa: E402
from transformers.utils import ModelOutput  # noqa: E402

from .configuration_badas3 import BADAS3Config  # noqa: E402


# ============================================================================ output
@dataclass
class BADAS3Output(ModelOutput):
    tokens: Optional[torch.Tensor] = None              # (B, 2048, 1408) backbone tokens
    pooled_tokens: Optional[torch.Tensor] = None       # (B, 128, 1408)
    trajectory_logits: Optional[torch.Tensor] = None   # (B, K) mode logits the car drives on (K-way selector when shipped)
    trajectory_base_logits: Optional[torch.Tensor] = None  # (B, K) the head's own linear classifier, before the selector
    trajectory_controls: Optional[torch.Tensor] = None # (B, K, 64, 2) (a, kappa)
    trajectory_xy: Optional[torch.Tensor] = None       # (B, K, 64, 2) metres, forward/left
    pose_controls: Optional[torch.Tensor] = None       # (B, 2, 19) (a, kappa) on the past grid
    pose_xy: Optional[torch.Tensor] = None             # (B, 20, 2) metres, row 19 = anchor
    speed_head_mps: Optional[torch.Tensor] = None      # (B,) the speed head's estimate
    speed_mps: Optional[torch.Tensor] = None           # (B,) the speed actually used
    risk_logit: Optional[torch.Tensor] = None          # (B,)
    risk_prob: Optional[torch.Tensor] = None           # (B,)

    @property
    def trajectory_best(self) -> torch.Tensor:
        """(B, 64, 2): the mode with the highest logit (the selector's ranking when the model ships one)."""
        k = self.trajectory_logits.argmax(-1)
        return self.trajectory_xy[torch.arange(k.numel(), device=k.device), k]

    @property
    def trajectory_base_best(self) -> torch.Tensor:
        """(B, 64, 2): the mode the head's own linear classifier ranks first (the ablation arm)."""
        k = self.trajectory_base_logits.argmax(-1)
        return self.trajectory_xy[torch.arange(k.numel(), device=k.device), k]


# ============================================================================ blocks
class TokenPool(nn.Module):
    """(B, T'*H'*W', D) -> (B, T'*(H'/p)*(W'/p), D) by p x p spatial mean."""
    def __init__(self, grid: Sequence[int], pool: int):
        super().__init__()
        self.t, self.h, self.w = grid
        self.p = pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d = x.shape
        x = x.view(b, self.t, self.h // self.p, self.p, self.w // self.p, self.p, d).mean(dim=(3, 5))
        return x.reshape(b, -1, d)


class QueryTrunk(nn.Module):
    """One learned query, `depth` cross-attention blocks over the tokens."""
    def __init__(self, depth: int, dim: int, hid: int, heads: int = 8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, hid) * 0.02)
        self.proj = nn.Linear(dim, hid)
        self.attn = nn.ModuleList([nn.MultiheadAttention(hid, heads, batch_first=True) for _ in range(depth)])
        self.n1 = nn.ModuleList([nn.LayerNorm(hid) for _ in range(depth)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(hid, hid * 4), nn.GELU(), nn.Linear(hid * 4, hid))
                                 for _ in range(depth)])
        self.n2 = nn.ModuleList([nn.LayerNorm(hid) for _ in range(depth)])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        m = self.proj(tokens)
        q = self.q.expand(m.size(0), -1, -1)
        for a, n1, ff, n2 in zip(self.attn, self.n1, self.ff, self.n2):
            q = n1(q + a(q, m, m)[0])
            q = n2(q + ff(q))
        return q.squeeze(1)


class SpeedHead(nn.Module):
    """log(v0 + 0.1) from pooled tokens."""
    def __init__(self, dim: int, depth: int, hid: int):
        super().__init__()
        self.trunk = QueryTrunk(depth, dim, hid)
        self.out = nn.Linear(hid, 1)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.out(self.trunk(pooled)).squeeze(-1)


class PoseHead(nn.Module):
    """Degree-`degree` polynomial (a, kappa) over the past window, sampled on 19 steps.

    The polynomial basis is recomputed from `steps` on every call instead of living in a
    non-persistent buffer: transformers >= 5 materialises non-persistent buffers uninitialised
    after `from_pretrained` (the meta-device load path never runs __init__'s value)."""
    def __init__(self, dim: int, depth: int, degree: int, hid: int, steps: int = 19):
        super().__init__()
        self.trunk = QueryTrunk(depth, dim, hid)
        self.n_coef = degree + 1
        self.steps = steps
        self.out = nn.Linear(hid, 2 * self.n_coef)

    def basis(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        t = torch.linspace(-1, 1, self.steps, dtype=torch.float32, device=device)
        return torch.stack([t ** k for k in range(self.n_coef)], 0).to(dtype)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        c = self.out(self.trunk(pooled)).view(-1, 2, self.n_coef)
        return c @ self.basis(c.dtype, c.device)                # (B, 2, 19): [a, kappa]


class RiskHead(nn.Module):
    """Learned query over the full tokens -> LayerNorm -> MLP -> one logit."""
    def __init__(self, dim: int, hidden: int, heads: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.attn(self.q.expand(tokens.size(0), -1, -1), tokens, tokens)
        return self.mlp(self.norm(pooled.squeeze(1))).squeeze(-1)


class TrajectoryEncoder1D(nn.Module):
    """One (T, 2) xy trajectory -> a fixed vector: eight hand-crafted kinematic features (endpoint,
    displacement, path length, final heading, mean curvature, mean step) through an MLP, beside a
    LayerNorm -> Conv1d(k=5) -> attention-pooled branch. Port of the selector members' encoder
    (the reference training code's `heads/classifier_transformer.py`); the two halves are concatenated."""
    N_HAND = 8

    def __init__(self, out_dim: int = 128, kernel_size: int = 5):
        super().__init__()
        half = out_dim // 2
        self.hand_proj = nn.Sequential(nn.Linear(self.N_HAND, half), nn.GELU(), nn.Identity(), nn.Linear(half, half))
        self.norm = nn.LayerNorm(2)
        self.conv = nn.Sequential(nn.Conv1d(2, half, kernel_size=kernel_size, padding=kernel_size // 2), nn.GELU())
        self.attn_pool_query = nn.Parameter(torch.randn(1, half) * 0.02)

    @staticmethod
    def atan2(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """torch.atan2 with (0, 0) mapped to atan2(0, 1): the same 0 PyTorch returns, on every path.
        A stationary candidate (the car stopped) makes every segment (0, 0). PyTorch's atan2 handles that;
        the ONNX decomposition of atan2 divides y by x and selects, and TensorRT propagates the 0/0 through
        the select, so an engine returned NaN mode logits on every window with a stopped candidate."""
        degenerate = (x == 0) & (y == 0)
        return torch.atan2(y, torch.where(degenerate, torch.ones_like(x), x))

    @classmethod
    def hand_features(cls, traj: torch.Tensor) -> torch.Tensor:
        end_xy, start_xy = traj[..., -1, :], traj[..., 0, :]
        seg = traj[..., 1:, :] - traj[..., :-1, :]
        seg_len = seg.norm(dim=-1)
        path_len = seg_len.sum(dim=-1, keepdim=True)
        speed_mean = seg_len.mean(dim=-1, keepdim=True)
        heading_end = cls.atan2(traj[..., -1, 1] - traj[..., -2, 1], traj[..., -1, 0] - traj[..., -2, 0]).unsqueeze(-1)
        hd = cls.atan2(seg[..., 1], seg[..., 0])
        dh = torch.remainder(hd[..., 1:] - hd[..., :-1] + math.pi, 2 * math.pi) - math.pi
        curv = dh.abs().mean(dim=-1, keepdim=True)
        return torch.cat([end_xy, end_xy - start_xy, path_len, heading_end, curv, speed_mean], dim=-1)

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        """traj (B, K, T, 2) -> (B, K, out_dim)."""
        B, K, T, C = traj.shape
        hand = self.hand_proj(self.hand_features(traj))
        conv = self.conv(self.norm(traj).reshape(B * K, T, C).transpose(1, 2)).transpose(1, 2)   # (B*K, T, half)
        q = self.attn_pool_query.expand(B * K, 1, -1)
        w = (torch.matmul(q, conv.transpose(-1, -2)) / math.sqrt(conv.size(-1))).softmax(dim=-1)
        pooled = torch.matmul(w, conv).squeeze(1).reshape(B, K, -1)
        return torch.cat([hand, pooled], dim=-1)


class _SelfAttentionBlock(nn.Module):
    """Pre-LN self-attention over the K mode tokens, then an FFN."""
    def __init__(self, D: int, num_heads: int, ffn_mult: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(D)
        # indices 0 and 3 carry the weights, matching the reference `Linear, GELU, Dropout, Linear, Dropout`
        self.ffn = nn.ModuleDict({"net": nn.Sequential(nn.Linear(D, D * ffn_mult), nn.GELU(), nn.Identity(),
                                                       nn.Linear(D * ffn_mult, D))})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(h, h, h)[0]          # default need_weights path: the one the 3.0.0 ONNX export already exercises
        return x + self.ffn["net"](self.ln2(x))


class SelectorMember(nn.Module):
    """One member of the K-way selector: fuses each mode's decoder feature with the embedding of its
    xy trajectory, adds a per-anchor identity, runs `block_schedule` self-attention blocks over the K
    mode tokens and emits one residual logit per mode. Port of `ClassifierTransformerHead` with the
    past-pose channel off; `scene_proj` is kept so the shipped tensors load strictly, but the members
    were fitted with an empty scene context and never read it."""
    def __init__(self, d_dec: int, d_scene: int, K: int, D: int, num_heads: int, traj_emb_dim: int, ffn_mult: int,
                 block_schedule: Sequence[str]):
        super().__init__()
        if any(t != "self" for t in block_schedule):
            raise ValueError(f"the packaged selector supports self-attention blocks only, got {list(block_schedule)}")
        self.traj_encoder = TrajectoryEncoder1D(traj_emb_dim)
        self.mode_mlp = nn.Sequential(nn.Linear(d_dec + traj_emb_dim, D * 2), nn.GELU(), nn.Identity(), nn.Linear(D * 2, D))
        self.scene_proj = nn.Linear(d_scene, D)
        self.blocks = nn.ModuleList([_SelfAttentionBlock(D, num_heads, ffn_mult) for _ in block_schedule])
        self.anchor_id = nn.Parameter(torch.randn(K, D) * 0.02)
        self.final_ln = nn.LayerNorm(D)
        self.logit_head = nn.Linear(D, 1)

    def forward(self, h: torch.Tensor, trajs_xy: torch.Tensor) -> torch.Tensor:
        x = self.mode_mlp(torch.cat([h, self.traj_encoder(trajs_xy)], dim=-1)) + self.anchor_id.unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        return self.logit_head(self.final_ln(x)).squeeze(-1)


class KWaySelector(nn.Module):
    """The K-way selector (BADAS-3.0 final model): one ranking over the
    head's K candidates. logits = cls_head(h) + mean_i member_i(h ++ risk, xy) + slow_bias on the slow
    anchor; the car drives the argmax. No threshold anywhere.

    One rater and one risk head (3.2.0): `base_logits` are the head's own linear classifier, passed in,
    and the risk FEATURE is the package's `risk_head` logit (exp005, the same tensor behind `risk_prob`),
    passed in and standardised with the fit's mean and std. The selector owns only its members and three
    constants. 3.1.0 carried a copy of the classifier (`base_cls`) and a second, exp002 risk head; those
    weights do not load here (the config refuses them)."""
    def __init__(self, hidden: int, d_scene: int, K: int, n_members: int, member: dict, slow_index: int,
                 slow_bias: float, risk_mean_logit: float, risk_std_logit: float):
        super().__init__()
        self.K, self.slow_index = int(K), int(slow_index)
        self.register_buffer("slow_bias", torch.tensor(float(slow_bias)))
        self.register_buffer("risk_mu", torch.tensor(float(risk_mean_logit)))
        self.register_buffer("risk_sd", torch.tensor(float(risk_std_logit)))
        d_dec = hidden + 1                                   # decoder feature ++ the standardised risk logit
        self.members = nn.ModuleList([
            SelectorMember(d_dec, d_scene, K, member["D"], member.get("num_heads", 4), member.get("traj_emb_dim", 128),
                           member.get("ffn_mult", 4), member.get("block_schedule", ["self"]))
            for _ in range(n_members)])

    def forward(self, h: torch.Tensor, trajs_xy: torch.Tensor, base_logits: torch.Tensor,
                risk_logit: torch.Tensor) -> torch.Tensor:
        """h (B, K, hidden) decoder mode features; trajs_xy (B, K, T, 2) the candidates in metres, integrated with
        the speed in use; base_logits (B, K) the head's own classifier; risk_logit (B,) the package risk head."""
        # heads() hands over fp32 features whatever the model dtype; run in the selector's own dtype
        # (bf16 after warmup()) and return fp32 like every other head output
        dt = self.members[0].logit_head.weight.dtype
        h, trajs_xy = h.to(dt), trajs_xy.to(dt)
        r = (risk_logit.float().reshape(-1) - self.risk_mu) / self.risk_sd
        x = torch.cat([h, r.to(dt).view(-1, 1, 1).expand(-1, h.shape[1], 1)], dim=-1)
        delta = torch.stack([mem(x, trajs_xy) for mem in self.members], 0).mean(0)
        z = base_logits.float() + delta.float()
        bias = torch.zeros_like(z)
        bias[:, self.slow_index] = self.slow_bias.float()
        return z + bias


class TrajectoryHead(nn.Module):
    """Anchored multimodal head: K fixed (a, kappa) anchors + per-mode delta + mode logit.

    Optional ego-pose history: (B, past_pose_len, 7) tokens prepended to the memory.
    Without it, a learned null block takes their place (the weights were trained with
    50 percent history dropout, so both paths are in-distribution).

    `selector`: when the config carries `trajectory["selector"]`, a `KWaySelector` re-ranks the K
    candidates from their xy trajectories; it needs the integrated candidates and therefore runs in
    `BADAS3Model.rank_modes`, after the speed is chosen, not here. `forward` returns the head's own
    linear logits (the base ranking), the controls and the decoder features the selector reads."""
    def __init__(self, in_dim: int, num_modes: int, horizon_steps: int, control_dim: int,
                 hidden: int, num_heads: int, num_layers: int, past_pose_len: int, past_pose_dim: int,
                 selector: Optional[dict] = None):
        super().__init__()
        self.T, self.out_dim, self.n_modes = horizon_steps, control_dim, num_modes
        self.register_buffer("anchors", torch.zeros(num_modes, horizon_steps, control_dim))
        self.mode_queries = nn.Parameter(torch.randn(num_modes, hidden) * 0.02)
        self.in_proj = nn.Linear(in_dim, hidden)
        layer = nn.TransformerDecoderLayer(d_model=hidden, nhead=num_heads, dim_feedforward=hidden * 4,
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.cls_head = nn.Linear(hidden, 1)
        self.delta_head = nn.Linear(hidden, horizon_steps * control_dim)
        self.past_pose_proj = nn.Sequential(nn.Linear(past_pose_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.past_pose_pos = nn.Parameter(torch.randn(past_pose_len, hidden) * 0.02)
        self.past_pose_null = nn.Parameter(torch.randn(past_pose_len, hidden) * 0.02)
        self.selector: Optional[KWaySelector] = None
        if selector:
            if selector.get("kind", "ensemble_residual") != "ensemble_residual":
                raise ValueError(f"unknown trajectory selector kind {selector.get('kind')!r}")
            foreign = [k for k in ("use_risk_feature", "risk_hidden", "risk_num_heads") if k in selector]
            if foreign:
                raise ValueError(f"trajectory selector config carries 3.1.0 keys {foreign}: that layout shipped its own "
                                 "risk head and a copy of the classifier and does not load in 3.2.0; use the 3.2.0 weights")
            self.selector = KWaySelector(hidden, in_dim, num_modes, selector["n_members"], selector["member"],
                                         selector["slow_index"], selector["slow_bias"],
                                         selector["risk_mean_logit"], selector["risk_std_logit"])

    def forward(self, tokens: torch.Tensor, past_pose: Optional[torch.Tensor] = None):
        """-> (base logits (B, K), controls (B, K, T, 2), decoder features (B, K, hidden))."""
        B = tokens.size(0)
        m = self.in_proj(tokens)
        # a float32 history into a warmed-up (bf16) model: the side input follows the head's dtype and device
        pp = (self.past_pose_null.unsqueeze(0).expand(B, -1, -1) if past_pose is None
              else self.past_pose_proj(past_pose.to(self.past_pose_pos)) + self.past_pose_pos)
        m = torch.cat([pp, m], dim=1)
        h = self.decoder(tgt=self.mode_queries.unsqueeze(0).expand(B, -1, -1), memory=m)
        logits = self.cls_head(h).squeeze(-1)
        delta = self.delta_head(h).view(B, self.n_modes, self.T, self.out_dim)
        return logits, self.anchors.unsqueeze(0) + delta, h


class Stitcher(nn.Module):
    """Trajectory-assembly transformer over the last S windows (variant c2)."""
    def __init__(self, dim: int, width: int, num_layers: int, num_heads: int, steps: int = 19):
        super().__init__()
        self.steps = steps
        self.ctrl = nn.Linear(2 * steps + 2, width)
        self.fq = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.fattn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.fproj = nn.Linear(dim, width)
        enc = nn.TransformerEncoderLayer(width, num_heads, 4 * width, batch_first=True, norm_first=True, dropout=0.1)
        self.tf = nn.TransformerEncoder(enc, num_layers, enable_nested_tensor=False)   # norm_first layers never use the nested fast path; silences the warning
        self.out = nn.Linear(width, steps * 3)

    def forward(self, ak: torch.Tensor, v0: torch.Tensor, dts: torch.Tensor, tok: torch.Tensor):
        """ak (B,S,2,19), v0 (B,S), dts (B,S) seconds since the previous window, tok (B,S,128,1408).
        Returns (d_yaw_rate, log_sigma, pitch_rate), each (B,S,19); row S-1 is the newest window."""
        B, S_ = ak.shape[:2]
        x = self.ctrl(torch.cat([ak.flatten(2), v0[..., None], dts[..., None]], -1))
        tt = tok.flatten(0, 1)
        p, _ = self.fattn(self.fq.expand(tt.size(0), -1, -1), tt, tt)
        x = x + self.fproj(p[:, 0]).view(B, S_, -1)
        mask = torch.triu(torch.ones(S_, S_, device=x.device, dtype=torch.bool), 1)
        # the mask is causal by construction: saying so skips torch's per-call check (a device comparison and a host
        # sync) whose answer is this same True, so the layers run exactly as before
        o = self.out(self.tf(x, mask=mask, is_causal=True)).view(B, S_, self.steps, 3)
        return o[..., 0], o[..., 1].clamp(-4, 2), o[..., 2]


# ============================================================================ geometry
def integrate_forward(controls: torch.Tensor, v0: torch.Tensor, dt: float) -> torch.Tensor:
    """Unicycle roll-out from (0, 0, heading 0, v0). controls (B, T, 2) = (a, kappa) -> xy (B, T, 2).
    Identical to the training/evaluation integration (pose advances with the current state,
    then the state takes the current control)."""
    # Closed form of the sequential roll-out (no per-step clamp in the forward direction):
    #   v_prev[t]   = v0 + dt * sum_{s<t} a_s          speed entering step t
    #   psi_prev[t] = dt * sum_{s<t} v_prev[s] kappa_s heading entering step t
    #   x[t]        = dt * sum_{s<=t} v_prev[s] cos(psi_prev[s])
    # Vectorised with cumsums: 3 kernels instead of 64 x 6 launches (11 ms -> <0.5 ms per window).
    a, kappa = controls[..., 0], controls[..., 1]
    v0 = v0.to(controls.dtype).reshape(-1, 1)
    v_prev = v0 + dt * (torch.cumsum(a, 1) - a)
    w = v_prev * kappa * dt
    psi_prev = torch.cumsum(w, 1) - w
    x = dt * torch.cumsum(v_prev * torch.cos(psi_prev), 1)
    y = dt * torch.cumsum(v_prev * torch.sin(psi_prev), 1)
    return torch.stack([x, y], -1)


def integrate_forward_stopping(controls: torch.Tensor, v0: torch.Tensor, dt: float) -> torch.Tensor:
    """The trajectory the model outputs (3.10.0): `integrate_forward` with the speed held at zero once it reaches zero.
    The head emits acceleration and curvature; a braking candidate whose acceleration stays negative past the stop
    means "stay stopped", which the unclamped decode would instead roll backward along its line. Identical to
    `integrate_forward` for any candidate whose speed never reaches zero.

    The training loss and the K-way selector read the unclamped decode they were trained with (`integrate_forward`);
    `BADAS3Model.rank_modes` ranks on it and outputs this one, so every pick is unchanged and only the geometry of a
    candidate that comes to a stop differs. Vectorised: the clamped speed is the Lindley recursion
    v_t = max(0, v_{t-1} + a dt), whose closed form is S_t - min(0, min_{s<=t} S_s) with S the unclamped speed."""
    a, kappa = controls[..., 0], controls[..., 1]
    v0 = v0.to(controls.dtype).reshape(-1, 1)
    s_prev = v0 + dt * (torch.cumsum(a, 1) - a)                                  # unclamped speed entering step t
    v_prev = s_prev - torch.clamp(torch.cummin(s_prev, 1).values, max=0.0)       # held at zero once it reaches zero
    w = v_prev * kappa * dt
    psi_prev = torch.cumsum(w, 1) - w
    x = dt * torch.cumsum(v_prev * torch.cos(psi_prev), 1)
    y = dt * torch.cumsum(v_prev * torch.sin(psi_prev), 1)
    return torch.stack([x, y], -1)


def _integrate_forward_stopping_loop(controls: torch.Tensor, v0: torch.Tensor, dt: float) -> torch.Tensor:
    """Step-by-step reference of `integrate_forward_stopping` (tests)."""
    a, kappa = controls[..., 0], controls[..., 1]
    B, T = a.shape
    v = v0.to(controls.dtype).reshape(-1).clone()
    psi = torch.zeros_like(v)
    x = torch.zeros_like(v); y = torch.zeros_like(v)
    xs, ys = [], []
    for t in range(T):
        x = x + dt * v * torch.cos(psi); y = y + dt * v * torch.sin(psi)
        xs.append(x); ys.append(y)
        psi = psi + dt * v * kappa[:, t]
        v = torch.clamp(v + dt * a[:, t], min=0.0)
    return torch.stack([torch.stack(xs, 1), torch.stack(ys, 1)], -1)


def integrate_backward(a: torch.Tensor, kappa: torch.Tensor, v0: torch.Tensor, dt: float):
    """Roll the unicycle BACKWARD from the anchor (0, 0, 0, v0). a, kappa (B, 19) -> xy (B, 20, 2),
    speeds (B, 20); row 19 is the anchor. Identical to the pose head's training decode."""
    # The per-step clamp of the speed has no closed form, so this stays sequential. For the
    # small tensors involved (B x 19) the loop runs on the CPU: 19 steps of tiny CUDA kernels
    # cost ~4 ms per window, the same arithmetic on the host well under a millisecond.
    dev = a.device
    a_, k_, v_ = a.detach().float().cpu(), kappa.detach().float().cpu(), v0.detach().float().cpu().reshape(-1)
    B, T = a_.shape
    x = torch.zeros(B); y = torch.zeros(B); psi = torch.zeros(B); v = v_.clone()
    out = [torch.stack([x, y], -1)]; vs = [v.clone()]
    for t in range(T - 1, -1, -1):
        x = x - v * torch.cos(psi) * dt
        y = y - v * torch.sin(psi) * dt
        psi = psi - v * k_[:, t] * dt
        v = (v - a_[:, t] * dt).clamp_min(0.0)
        out.append(torch.stack([x, y], -1)); vs.append(v.clone())
    xy = torch.stack(out[::-1], 1).to(device=dev, dtype=a.dtype)
    return xy, torch.stack(vs[::-1], 1).to(device=dev, dtype=a.dtype)


# ============================================================================ model
def _is_badas31_checkpoint(name_or_path, kwargs) -> bool:
    """True when the checkpoint's config (given, or its config.json) carries BADAS-3.1's `b31` field."""
    cfg = kwargs.get("config")
    if cfg is not None and not isinstance(cfg, (str, bytes)):
        return isinstance(getattr(cfg, "b31", None), dict)
    import json
    import os
    try:
        p = os.path.join(str(name_or_path), kwargs.get("subfolder", "") or "", "config.json")
        if not os.path.isfile(p):
            if os.path.isdir(str(name_or_path)):
                return False
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(str(name_or_path), "config.json", subfolder=kwargs.get("subfolder") or None,
                                revision=kwargs.get("revision"), token=kwargs.get("token"),
                                cache_dir=kwargs.get("cache_dir"), local_files_only=bool(kwargs.get("local_files_only")))
        with open(p) as f:
            return isinstance(json.load(f).get("b31"), dict)
    except Exception:                               # unreachable hub, no config: transformers' own loader reports it
        return False


class BADAS3PreTrainedModel(PreTrainedModel):
    config_class = BADAS3Config
    base_model_prefix = "badas3"
    main_input_name = "pixel_values_videos"
    supports_gradient_checkpointing = False
    _no_split_modules = ["VJEPA2Layer"]

    def _init_weights(self, module):
        # transformers >= 5 calls this on EVERY module after the checkpoint is loaded and marks loaded
        # parameters with `_is_hf_initialized`; touching them here would silently overwrite the weights
        # (808 of 852 tensors, no warning). transformers 4 only calls it for missing modules, where the
        # flag is absent and every parameter is fresh.
        def fresh(p):
            return p is not None and not getattr(p, "_is_hf_initialized", False)
        if isinstance(module, (nn.Linear,)):
            if fresh(module.weight):
                module.weight.data.normal_(mean=0.0, std=0.02)
            if fresh(module.bias):
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            if fresh(module.bias):
                module.bias.data.zero_()
            if fresh(module.weight):
                module.weight.data.fill_(1.0)


class BADAS3Model(BADAS3PreTrainedModel):
    def __init__(self, config: BADAS3Config):
        super().__init__(config)
        from transformers import VJEPA2Config
        from transformers.models.vjepa2.modeling_vjepa2 import VJEPA2Encoder
        bb = config.backbone
        vcfg = VJEPA2Config(hidden_size=bb["hidden_size"], num_hidden_layers=bb["num_hidden_layers"],
                            num_attention_heads=bb["num_attention_heads"], mlp_ratio=bb["mlp_ratio"],
                            crop_size=bb["crop_size"], frames_per_clip=bb["frames_per_clip"],
                            patch_size=bb["patch_size"], tubelet_size=bb["tubelet_size"], in_chans=bb["in_chans"],
                            qkv_bias=bb["qkv_bias"], layer_norm_eps=bb["layer_norm_eps"], hidden_act=bb["hidden_act"],
                            attn_implementation=bb.get("attn_implementation", "sdpa"))
        self.encoder = VJEPA2Encoder(vcfg)                       # the predictor is never used: not shipped
        D = config.feature_dim
        self.pool = TokenPool(config.token_grid, config.pool)
        t = config.trajectory
        self.trajectory_head = TrajectoryHead(D, t["num_modes"], t["horizon_steps"], t["control_dim"], t["hidden"],
                                              t["num_heads"], t["num_layers"], t["past_pose_len"], t["past_pose_dim"],
                                              selector=t.get("selector"))
        p = config.pose
        self.pose_head = PoseHead(D, p["depth"], p["degree"], p["hidden"], p["steps"])
        s = config.speed
        self.speed_head = SpeedHead(D, s["depth"], s["hidden"])
        r = config.risk
        self.risk_head = RiskHead(D, r["hidden"], r["num_heads"])
        st = config.stitcher
        self.stitcher = Stitcher(D, st["width"], st["num_layers"], st["num_heads"], p["steps"])
        # the speed factor of the video source (set_speed_factor); a plain float, not a buffer (see PoseHead docstring)
        self._speed_factor = 1.0
        self._compiled = None
        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        """transformers' `from_pretrained`, except for a BADAS-3.1 checkpoint (config.json with the `b31` field), which
        is a different model (a streamed trunk, no V-JEPA2 encoder): it loads as `BADAS31Model` in its release
        configuration. Without this, `AutoModel` and this class would build BADAS-3.0's encoder, find none of its
        weights and initialise it at random."""
        if cls is BADAS3Model and _is_badas31_checkpoint(pretrained_model_name_or_path, kwargs):
            try:                                       # importlib, not `from .modeling_badas31 import`: transformers
                import importlib                       # refuses a Hub file whose source names a sibling module the
                BADAS31Model = importlib.import_module(  # model repo root does not carry
                    ".modeling_badas31", __package__).BADAS31Model
            except ImportError as e:                   # the Hub copy of this file (trust_remote_code) has no 3.1 class
                raise ValueError(f"{pretrained_model_name_or_path} is a BADAS-3.1 checkpoint: load it with the badas3 "
                                 f"package, badas3.BADAS31Model.from_pretrained") from e
            hub = {k: kwargs[k] for k in ("revision", "token", "cache_dir", "local_files_only", "subfolder", "device_map")
                   if k in kwargs}
            return BADAS31Model.from_pretrained(pretrained_model_name_or_path,
                                                dtype=kwargs.get("dtype", kwargs.get("torch_dtype")), **hub)
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

    @property
    def speed_factor(self) -> torch.Tensor:
        return torch.tensor(self._speed_factor, dtype=torch.float32)

    # ------------------------------------------------------------------ pieces
    def encode(self, pixel_values_videos: torch.Tensor) -> torch.Tensor:
        """(B, 3, 16, 256, 256) normalised video -> (B, 2048, 1408) tokens."""
        x = pixel_values_videos.permute(0, 2, 1, 3, 4).contiguous()      # VJEPA2 wants (B, T, C, H, W)
        return self.encoder(pixel_values_videos=x).last_hidden_state

    def speed_from_head(self, raw: torch.Tensor) -> torch.Tensor:
        return (torch.exp(raw.float()) - 0.1).clamp_min(0.0)

    def heads(self, tokens: torch.Tensor, past_pose: Optional[torch.Tensor] = None):
        """All raw head outputs from the tokens. Returns a dict of float32 tensors.

        `trajectory_base_logits` is the head's own linear classifier. The logits the car drives on
        come from `rank_modes`, which needs the integrated candidates and therefore the speed: there is
        deliberately no `trajectory_logits` key here, so a caller cannot take the base ranking for the
        shipped one by mistake."""
        pooled = self.pool(tokens)
        base_logits, controls, feats = self.trajectory_head(tokens, past_pose)
        return {"pooled_tokens": pooled, "trajectory_base_logits": base_logits.float(),
                "trajectory_controls": controls.float(), "trajectory_features": feats.float(),
                "pose_controls": self.pose_head(pooled).float(), "speed_raw": self.speed_head(pooled).float(),
                "risk_logit": self.risk_head(tokens).float()}

    def select_speed(self, h: dict, speed_source: Optional[str], speed_mps: Optional[torch.Tensor]):
        """The speed the trajectories are integrated with: -> (speed used (B,), the speed head's estimate (B,))."""
        src = speed_source or self.config.speed_default_source
        v_head = self.speed_from_head(h["speed_raw"])
        if src == "sensor":
            if speed_mps is None:
                raise ValueError("speed_source='sensor' needs speed_mps")
            v = speed_mps.to(v_head.dtype).reshape(-1).to(v_head.device)
        elif src == "fewshot":
            v = v_head * self._speed_factor
        elif src == "head":
            v = v_head
        else:
            raise ValueError(f"unknown speed_source {src!r}")
        return v, v_head

    def rank_modes(self, h: dict, v: torch.Tensor, base_only: bool = False, stop: bool = True):
        """Integrate the K candidates with speed `v` and rank them: -> (xy (B, K, T, 2), logits (B, K)).

        The returned xy is the stopping decode (`integrate_forward_stopping`, 3.10.0): a candidate that brakes to a
        stop stays stopped instead of rolling backward. The selector still reads the unclamped decode it was trained
        on, so the logits, and every pick, are the same as in 3.9.0. `stop=False` returns the unclamped xy (the
        3.9.0 output; also the ONNX export path, which keeps only the logits).

        Without a selector the logits are the head's own (`trajectory_base_logits`). With the K-way
        selector they are its ranking over the candidates AS INTEGRATED WITH `v`: the selector reads the
        trajectories in metres, so the speed source is part of what it sees. The benchmark rows were
        scored with the sensor speed; deployment with the head speed is the same weights on a slightly
        different input. The selector also reads `h["risk_logit"]`, the package risk head (3.2.0).
        `base_only=True` is the debug / ablation path: the head's own classifier ranks, selector ignored."""
        controls = h["trajectory_controls"]
        B, K, T, _ = controls.shape
        # expand_as instead of repeat_interleave(K): under ONNX tracing K is a CPU shape tensor and index_select fails on GPU
        v_k = v.reshape(-1, 1).expand_as(controls[:, :, 0, 0]).reshape(-1)
        flat = controls.reshape(B * K, T, 2)
        xy_u = integrate_forward(flat, v_k, self.config.dt).view(B, K, T, 2)             # the decode the selector was trained on
        xy = integrate_forward_stopping(flat, v_k, self.config.dt).view(B, K, T, 2) if stop else xy_u
        sel = self.trajectory_head.selector
        if sel is None or base_only:
            return xy, h["trajectory_base_logits"]
        return xy, sel(h["trajectory_features"], xy_u, h["trajectory_base_logits"], h["risk_logit"])

    # ------------------------------------------------------------------ forward
    def forward(self, pixel_values_videos: torch.Tensor, past_pose: Optional[torch.Tensor] = None,
                speed_mps: Optional[torch.Tensor] = None, speed_source: Optional[str] = None,
                return_tokens: bool = False, **kwargs) -> BADAS3Output:
        """pixel_values_videos: (B, 3, 16, 256, 256) from BADAS3VideoProcessor.
        past_pose: optional (B, 20, 7) ego history (x, y, z, roll, pitch, sin yaw, cos yaw) in the anchor frame.
        speed_mps: optional (B,) sensor speed; required when speed_source="sensor".
        speed_source: "head" (default, the model's own speed), "sensor", or "fewshot" (head x speed_factor)."""
        tokens = self.encode(pixel_values_videos)
        return self.from_tokens(tokens, past_pose=past_pose, speed_mps=speed_mps, speed_source=speed_source,
                                return_tokens=return_tokens)

    def from_tokens(self, tokens: torch.Tensor, past_pose: Optional[torch.Tensor] = None,
                    speed_mps: Optional[torch.Tensor] = None, speed_source: Optional[str] = None,
                    return_tokens: bool = False) -> BADAS3Output:
        """Everything after the backbone: heads, speed selection, integration. `tokens` (B, 2048, 1408)
        from `encode` (any dtype; the heads run in the tokens' dtype). Lets callers run the encoder under
        their own autocast / batching and reuse one set of tokens (the overlay session and the eval harness do)."""
        h = self.heads(tokens, past_pose)
        v, v_head = self.select_speed(h, speed_source, speed_mps)
        xy, logits = self.rank_modes(h, v)
        pose_xy, _ = integrate_backward(h["pose_controls"][:, 0], h["pose_controls"][:, 1], v, self.config.dt)
        return BADAS3Output(tokens=tokens if return_tokens else None, pooled_tokens=h["pooled_tokens"],
                            trajectory_logits=logits, trajectory_base_logits=h["trajectory_base_logits"],
                            trajectory_controls=h["trajectory_controls"],
                            trajectory_xy=xy, pose_controls=h["pose_controls"], pose_xy=pose_xy,
                            speed_head_mps=v_head, speed_mps=v, risk_logit=h["risk_logit"],
                            risk_prob=torch.sigmoid(h["risk_logit"]))

    # ------------------------------------------------------------------ deployment helpers
    def set_speed_factor(self, k: float) -> None:
        """The source's speed factor k (speed_source="fewshot": head speed x k); see badas3.profile.SourceProfile."""
        self._speed_factor = float(k)

    def warmup(self, device=None, dtype=torch.bfloat16, compile: bool = True, iters: int = 3) -> "BADAS3Model":
        """Prepare for repeated batch-1 inference: move, cast, optionally torch.compile the encoder
        (max-autotune) and run `iters` forwards so every later call runs at steady-state latency
        (measured on an A100, batch 1, bf16: 36 ms per window after compile, 122 ms eager; the
        compile itself takes two to three minutes once per process). Returns self."""
        device = device or next(self.parameters()).device
        self.to(device=device, dtype=dtype).eval()
        if compile and self._compiled is None:
            self._compiled = torch.compile(self.encoder, mode="max-autotune")
        x = torch.zeros(1, 3, self.config.num_frames, self.config.image_size, self.config.image_size,
                        device=device, dtype=dtype)
        # only the warm-up forwards run in inference mode: moving the parameters inside it would turn
        # them into inference tensors and make every later grad-enabled call fail
        with torch.inference_mode():
            for _ in range(iters):
                self(x)
        if torch.cuda.is_available() and torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        return self

    def encoder_forward(self, x):
        # `if ... is not None`, never truthiness: from torch 2.14 bool(OptimizedModule) raises
        # (no __bool__, and __len__ forwards to a module that has none).
        enc = self._compiled if self._compiled is not None else self.encoder
        return enc(pixel_values_videos=x).last_hidden_state


# once warmup() compiled the encoder, encode() uses it
def _encode_maybe_compiled(self, pixel_values_videos):
    x = pixel_values_videos.permute(0, 2, 1, 3, 4).contiguous()
    return self.encoder_forward(x)
BADAS3Model.encode = _encode_maybe_compiled


__all__ = ["BADAS3Model", "BADAS3Output", "BADAS3PreTrainedModel", "KWaySelector", "SelectorMember",
           "TrajectoryEncoder1D", "integrate_forward", "integrate_forward_stopping", "integrate_backward"]
