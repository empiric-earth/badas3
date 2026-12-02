"""Wide cameras (release spec `wide_camera`): multi-view fusion and the risk gate.

A camera whose horizontal FOV exceeds the reference (120 degrees, the training camera) is seen as three overlapping
crops at the reference FOV (`badas3.presentation.multiview_columns`), each resized to the model input and streamed side
by side (batch 3). The views' outputs (not gated) are fused into one (`fuse_views`):
  trajectory_logits, trajectory_base_logits   the mean over the views
  risk_logit                                  the max over the views
  every other output (candidates, pose, speed, pooled tokens)   the centre view's
The risk gate (`apply_risk_gate`, release spec `risk_gate`) applies to EVERY camera's output (the fused one for a wide
camera): when sigmoid(risk_logit) > threshold (the risk logit already carries the release's offset), the K-way pick is
the candidate whose integrated displacement at t_brake_s is the shortest (the most protective); otherwise the selector's
pick; the head's own (base) pick is not gated. At or below the reference FOV there is one view, the unchanged frame.
"""
from __future__ import annotations

from typing import Dict

import torch

from .modeling_badas3 import BADAS3Output, integrate_forward

GATE_BONUS = 1.0e4           # added to the protective candidate's logit when the gate fires (it becomes the argmax)
CENTER = 1                   # views are (left, centre, right)


def risk_gate(logits: torch.Tensor, controls: torch.Tensor, speed: torch.Tensor, risk_logit: torch.Tensor,
              threshold: float = 0.75, t_brake_s: float = 3.0, dt: float = 0.1):
    """logits (B, K), the candidates' controls (B, K, T, 2) and the speed they are integrated with (B,), the risk logit
    with its offset (B,) -> (gated logits (B, K), fired (B,) bool). The displacement of candidate k is
    ||integrate_forward(controls_k, speed)[t_brake]|| (the unclamped decode, the one the selector reads)."""
    B, K, T, _ = controls.shape
    v = speed.float().reshape(-1, 1).expand(B, K).reshape(-1)
    xy_u = integrate_forward(controls.reshape(B * K, T, 2).float(), v, float(dt)).view(B, K, T, 2)
    i = int(round(float(t_brake_s) / float(dt))) - 1
    d = xy_u[:, :, i].norm(dim=-1)                                                     # (B, K)
    fired = torch.sigmoid(risk_logit.float().reshape(-1)) > float(threshold)
    oh = torch.nn.functional.one_hot(d.argmin(-1), K).to(logits.dtype)
    return logits.float() + (fired.to(logits.dtype) * GATE_BONUS).unsqueeze(-1) * oh, fired


def fuse_views(views: BADAS3Output) -> BADAS3Output:
    """The three views' outputs (batch 3: left, centre, right; not gated) -> one output (batch 1): the mean of the K-way and
    base logits, the max of the risk logit, every other output the centre view's."""
    c = slice(CENTER, CENTER + 1)
    mean3 = lambda t: ((t[0] + t[1] + t[2]) / 3.0)[None]                              # noqa: E731  (left to right)
    risk = views.risk_logit.float().max(0, keepdim=True).values
    return BADAS3Output(pooled_tokens=views.pooled_tokens[c], trajectory_logits=mean3(views.trajectory_logits.float()),
                        trajectory_base_logits=mean3(views.trajectory_base_logits.float()),
                        trajectory_controls=views.trajectory_controls[c], trajectory_xy=views.trajectory_xy[c],
                        pose_controls=views.pose_controls[c], pose_xy=views.pose_xy[c],
                        speed_head_mps=views.speed_head_mps[c], speed_mps=views.speed_mps[c], risk_logit=risk,
                        risk_prob=torch.sigmoid(risk))


def apply_risk_gate(out: BADAS3Output, gate, dt: float = 0.1) -> BADAS3Output:
    """The release's risk gate (a `RiskGateSpec` or a dict with threshold, t_brake_s) on an output whose risk logit carries
    the release's offset: the K-way logits become the gated ones (`trajectory_best` is then the protective candidate when
    the gate fires); the base logits are not gated. Sets `out.risk_gate_fired` (B,)."""
    g = gate if isinstance(gate, dict) else {"threshold": gate.threshold, "t_brake_s": gate.t_brake_s}
    logits, fired = risk_gate(out.trajectory_logits, out.trajectory_controls, out.speed_mps, out.risk_logit,
                              g.get("threshold", 0.75), g.get("t_brake_s", 3.0), dt)
    if out.trajectory_base_logits is None:
        out["trajectory_base_logits"] = out.trajectory_logits
    out["trajectory_logits"] = logits
    out.risk_gate_fired = fired
    return out


__all__ = ["risk_gate", "fuse_views", "apply_risk_gate", "GATE_BONUS"]
