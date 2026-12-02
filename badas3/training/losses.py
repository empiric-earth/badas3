"""Losses of the four heads and the stitcher, ported from the reference trainers.

    trajectory   anchored_multimodal_loss  per-mode Huber on integrated xy, best mode by error,
                                            classifier CE on the best mode (heads/anchored.py, xy mode)
    speed        speed_loss                Huber(head_raw, log(v0 + 0.1))       (train_heads_cached.py)
    pose         pose_loss                 Huber(integrate_backward xy, past_xy) (train_heads_cached.py)
    risk         risk_loss                 (1 - lam) BCE(hard) + lam BCE(soft), masked by ok (risk_task.py)
    stitcher     stitcher_loss             wrapped cumulative-yaw Huber at 5 horizons + SE(2) rollout
                                            + sigma NLL + residual L2 + climb rate (stitcher_train.py)
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

DT = 0.1


# ============================================================================ differentiable unicycle
# The shipped modeling_badas3 integrators are inference-oriented (integrate_backward detaches and
# runs on the host). Training needs gradients through the roll-out, so the sequential reference
# arithmetic lives here; tests/test_training_targets.py checks numerical parity with the shipped ones.
def integrate_forward(controls: torch.Tensor, v0: torch.Tensor, dt: float = DT) -> torch.Tensor:
    """(B, T, 2) (a, kappa) from (0, 0, heading 0, v0) -> (B, T, 2) xy; pose advances with the current
    state, then the state takes the current control (badas_autonomy integration.to_xy)."""
    B, T, _ = controls.shape
    a, kappa = controls[..., 0], controls[..., 1]
    x = controls.new_zeros(B); y = controls.new_zeros(B); psi = controls.new_zeros(B); v = v0.to(controls.dtype).reshape(-1)
    xs, ys = [], []
    for t in range(T):
        x = x + v * torch.cos(psi) * dt
        y = y + v * torch.sin(psi) * dt
        psi = psi + v * kappa[:, t] * dt
        v = v + a[:, t] * dt
        xs.append(x); ys.append(y)
    return torch.stack([torch.stack(xs, 1), torch.stack(ys, 1)], -1)


def integrate_backward(a: torch.Tensor, kappa: torch.Tensor, v0: torch.Tensor, dt: float = DT):
    """a, kappa (B, 19) -> xy (B, 20, 2), speeds (B, 20) rolled BACKWARD from the anchor (0, 0, 0, v0);
    row 19 is the anchor. Speed is clamped at 0 (train_heads_cached.integrate_backward)."""
    B, T = a.shape
    x = a.new_zeros(B); y = a.new_zeros(B); psi = a.new_zeros(B); v = v0.to(a.dtype).reshape(-1)
    out = [torch.stack([x, y], -1)]; vs = [v]
    for t in range(T - 1, -1, -1):
        x = x - v * torch.cos(psi) * dt
        y = y - v * torch.sin(psi) * dt
        psi = psi - v * kappa[:, t] * dt
        v = (v - a[:, t] * dt).clamp_min(0.0)
        out.append(torch.stack([x, y], -1)); vs.append(v)
    return torch.stack(out[::-1], 1), torch.stack(vs[::-1], 1)


# ============================================================================ trajectory
def _classifier_loss(err_per_k: torch.Tensor, logits: torch.Tensor, distill_temp: Optional[float]):
    best_k = err_per_k.argmin(dim=1)
    if distill_temp is not None and distill_temp > 0:
        soft = F.softmax(-err_per_k.detach() / distill_temp, dim=-1)
        return F.kl_div(F.log_softmax(logits, dim=-1), soft, reduction="batchmean"), best_k
    return F.cross_entropy(logits, best_k), best_k


def anchored_multimodal_loss(logits: torch.Tensor, controls: torch.Tensor, gt_xy: torch.Tensor, v0: torch.Tensor,
                             dt: float = DT, cls_weight: float = 0.5, weight: Optional[torch.Tensor] = None,
                             huber_beta: float = 1.0, distill_temp: Optional[float] = None):
    """xy-mode loss of the anchored head.

    logits (B, K); controls (B, K, T, 2) (a, kappa); gt_xy (B, T, 2) metres; v0 (B,) m/s;
    weight (B, T) optional per-step weights. Every mode is integrated with the unicycle
    (integrate_forward), per-step Huber(beta) against gt_xy gives the per-mode error, the
    best mode's Huber is the regression term, and cross-entropy on the best mode's index
    (or KL to softmax(-err / distill_temp)) is the classifier term. Returns (loss, parts)."""
    B, K, T, _ = controls.shape
    xy = integrate_forward(controls.reshape(B * K, T, 2), v0.repeat_interleave(K), dt).view(B, K, T, 2)
    per_step = F.smooth_l1_loss(xy, gt_xy.unsqueeze(1).expand_as(xy), reduction="none", beta=huber_beta)
    err_per_k = per_step.mean(dim=(-2, -1))                                     # (B, K)
    cls_loss, best_k = _classifier_loss(err_per_k, logits, distill_temp)
    chosen = per_step[torch.arange(B, device=controls.device), best_k].mean(dim=-1)   # (B, T)
    if weight is not None:
        reg = ((chosen * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)).mean()
    else:
        reg = chosen.mean()
    return reg + cls_weight * cls_loss, {"reg_loss": reg.detach(), "cls_loss": cls_loss.detach(), "best_k": best_k}


def anchored_multimodal_loss_controls(logits: torch.Tensor, controls: torch.Tensor, target_ak: torch.Tensor,
                                      cls_weight: float = 0.5, weight: Optional[torch.Tensor] = None,
                                      distill_temp: Optional[float] = None):
    """(a, kappa)-space L1 variant (the reference's default mode; NOT the one that trained the shipped head)."""
    B = controls.size(0)
    err_per_k = (controls - target_ak.unsqueeze(1)).abs().mean(dim=(-2, -1))
    cls_loss, best_k = _classifier_loss(err_per_k, logits, distill_temp)
    err = (controls[torch.arange(B, device=controls.device), best_k] - target_ak).abs().mean(-1)
    reg = ((err * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)).mean() if weight is not None else err.mean()
    return reg + cls_weight * cls_loss, {"reg_loss": reg.detach(), "cls_loss": cls_loss.detach(), "best_k": best_k}


@torch.no_grad()
def trajectory_metrics(logits: torch.Tensor, controls: torch.Tensor, gt_xy: torch.Tensor, v0: torch.Tensor,
                       dt: float = DT) -> dict:
    """Oracle minADE (best of K by full-horizon L2), top-1 ADE (argmax logit) and FDE, metres, summed over B."""
    B, K, T, _ = controls.shape
    xy = integrate_forward(controls.reshape(B * K, T, 2), v0.repeat_interleave(K), dt).view(B, K, T, 2)
    err = torch.linalg.norm(xy - gt_xy.unsqueeze(1), dim=-1)                   # (B, K, T)
    ade_k = err.mean(-1)
    best = ade_k.argmin(1)
    top1 = logits.argmax(1)
    ar = torch.arange(B, device=controls.device)
    return {"min_ade_sum": ade_k[ar, best].sum(), "top1_ade_sum": ade_k[ar, top1].sum(),
            "min_fde_sum": err[ar, best, -1].sum(), "n": torch.tensor(float(B), device=controls.device)}


# ============================================================================ speed / pose
def speed_target(v0: torch.Tensor) -> torch.Tensor:
    return torch.log(v0 + 0.1)


def speed_loss(head_raw: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
    """Huber between the head output and log(v0 + 0.1); v0 in m/s."""
    return F.huber_loss(head_raw, speed_target(v0))


def pose_loss(pose_controls: torch.Tensor, v0: torch.Tensor, past_xy: torch.Tensor, dt: float = DT) -> torch.Tensor:
    """pose_controls (B, 2, 19) (a, kappa) -> backward roll-out from (0, 0, 0, v0) -> Huber vs past_xy (B, 20, 2)."""
    xy, _ = integrate_backward(pose_controls[:, 0], pose_controls[:, 1], v0, dt)
    return F.huber_loss(xy, past_xy)


def pose_track_error(pose_controls: torch.Tensor, v0: torch.Tensor, past_xy: torch.Tensor, dt: float = DT):
    """Per-window mean L2 track error (B,) and step-to-step speed jitter RMS (B,)."""
    xy, _ = integrate_backward(pose_controls[:, 0], pose_controls[:, 1], v0, dt)
    err = (xy - past_xy).norm(dim=-1).mean(-1)
    s = (xy[:, 1:] - xy[:, :-1]).norm(dim=-1) / dt
    jitter = (s[:, 1:] - s[:, :-1]).pow(2).mean(-1).sqrt()
    return err, jitter


# ============================================================================ risk
def risk_loss(logit: torch.Tensor, hard: torch.Tensor, soft: torch.Tensor, ok: torch.Tensor, lam: float) -> torch.Tensor:
    """(1 - lam) BCE(logit, hard) + lam BCE(logit, soft), each weighted by ok (0 masks a bad clip)."""
    l_hard = F.binary_cross_entropy_with_logits(logit, hard, weight=ok)
    l_soft = F.binary_cross_entropy_with_logits(logit, soft, weight=ok)
    return (1.0 - lam) * l_hard + lam * l_soft


def average_precision(scores, labels) -> float:
    """Binary AP (area under the precision-recall step curve), numpy, no sklearn dependency."""
    import numpy as np
    s = np.asarray(scores, float); y = np.asarray(labels, float)
    if len(s) == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    o = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[o]); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y[o]).sum() / y.sum())


# ============================================================================ stitcher
def stitcher_step_speeds(a: torch.Tensor, v0: torch.Tensor, dt: float = DT) -> torch.Tensor:
    """a (..., 19), v0 (...) -> speeds at the 19 steps by backward integration (the pose head's decode)."""
    vs, vv = [], v0
    for t in range(18, -1, -1):
        vv = (vv - a[..., t] * dt).clamp_min(0.0)
        vs.append(vv)
    return torch.stack(vs[::-1], -1)


def stitcher_assemble(ak, v0, dts, drate, lsig, T: int, prate=None, speed_factor: float = 1.0, dt: float = DT):
    """Fuse per-window step rates into per-frame yaw rate, speed (and pitch rate) on a T-frame 10 Hz grid.
    Window s covers frames [off_s, off_s + 19) with off from the cumulative dts; rates fuse by
    inverse variance exp(-2 log sigma), speeds by mean; rates are zeroed where speed < 0.5 m/s."""
    B, S = ak.shape[:2]
    dev = ak.device
    off = torch.cumsum(torch.cat([torch.zeros(B, 1, device=dev), dts[:, 1:]], 1), 1)
    off = (off / dt).round().long()
    wsum = torch.zeros(B, T, device=dev); wnum = torch.zeros(B, T, device=dev)
    vsum = torch.zeros(B, T, device=dev); vnum = torch.zeros(B, T, device=dev)
    psum = torch.zeros(B, T, device=dev)
    for s in range(S):
        vs = stitcher_step_speeds(ak[:, s, 0], v0[:, s], dt)               # (B, 19)
        rate = vs * ak[:, s, 1] + drate[:, s]
        wgt = torch.exp(-2 * lsig[:, s])
        for t in range(19):
            fr = (off[:, s] + t).clamp(0, T - 1)[:, None]
            wsum.scatter_add_(1, fr, (rate[:, t] * wgt[:, t])[:, None])
            wnum.scatter_add_(1, fr, wgt[:, t][:, None])
            vsum.scatter_add_(1, fr, vs[:, t][:, None])
            vnum.scatter_add_(1, fr, torch.ones(B, 1, device=dev))
            if prate is not None:
                psum.scatter_add_(1, fr, (prate[:, s, t] * wgt[:, t])[:, None])
    w = wsum / wnum.clamp_min(1e-6)
    v = speed_factor * vsum / vnum.clamp_min(1e-6)
    still = v < 0.5
    w = torch.where(still, torch.zeros_like(w), w)
    if prate is None:
        return w, v
    ph = torch.where(still, torch.zeros_like(psum), psum / wnum.clamp_min(1e-6))
    return w, v, ph


def stitcher_rollout(w: torch.Tensor, v: torch.Tensor, dt: float = DT):
    psi = torch.cumsum(w * dt, 1)
    x = torch.cumsum(v * dt * torch.cos(psi), 1)
    y = torch.cumsum(v * dt * torch.sin(psi), 1)
    return torch.stack([x, y], -1), psi


def stitcher_loss(stitcher: nn.Module, batch, cfg, dt: float = DT):
    """One batch from data.stitcher.collate_stitcher -> (loss, psi, dpsi_gt). cfg is a StitcherConfig."""
    feats, ak, v0, dts, gxy, gh, gsp, gcz, T = batch
    dev = next(stitcher.parameters()).device
    feats, ak, v0, dts = feats.to(dev), ak.to(dev), v0.to(dev), dts.to(dev)
    gxy, gh, gsp, gcz = gxy.to(dev), gh.to(dev), gsp.to(dev), gcz.to(dev)
    drate, lsig, prate = stitcher(ak, v0, dts, feats)
    w, v, ph = stitcher_assemble(ak, v0, dts, drate, lsig, T, prate, cfg.speed_factor, dt)
    xy, psi = stitcher_rollout(w, v, dt)
    dpsi_g = gh - gh[:, :1]
    tw = 1.0 + cfg.turn_weight * (torch.rad2deg(dpsi_g.abs().amax(1)) > 10).float()
    L = torch.zeros((), device=dev)
    for h_s in cfg.horizons_s:
        h = int(round(h_s / dt))
        if h >= T:
            continue
        e = torch.atan2(torch.sin(psi[:, h] - dpsi_g[:, h]), torch.cos(psi[:, h] - dpsi_g[:, h]))
        L = L + (tw * F.huber_loss(e, torch.zeros_like(e), delta=cfg.huber_delta_yaw, reduction="none")).mean()
    if cfg.rate_weight > 0:
        gt_rate = (dpsi_g[:, 1:] - dpsi_g[:, :-1]) / dt
        re = (w[:, 1:] - gt_rate) * (gsp[:, 1:] > 0.5).float()
        L = L + cfg.rate_weight * F.huber_loss(re, torch.zeros_like(re), delta=0.3)
    gxy0 = gxy - gxy[:, :1]                                                    # GT in the rollout's initial heading frame
    c0, s0 = torch.cos(gh[:, 0]), torch.sin(gh[:, 0])
    gx = c0[:, None] * gxy0[..., 0] + s0[:, None] * gxy0[..., 1]
    gy = -s0[:, None] * gxy0[..., 0] + c0[:, None] * gxy0[..., 1]
    L = L + cfg.xy_weight * F.huber_loss(xy, torch.stack([gx, gy], -1), delta=1.0)
    L = L + cfg.nll_weight * (lsig.mean() + (drate.pow(2) * torch.exp(-2 * lsig)).mean())
    L = L + cfg.residual_reg * drate.pow(2).mean()
    if cfg.pitch_weight > 0 and gcz.abs().sum() > 0:
        L = L + cfg.pitch_weight * F.huber_loss(v * ph, gcz, delta=0.5)      # small angle: climb = v * pitch
    return L, psi, dpsi_g


__all__ = ["integrate_forward", "integrate_backward", "anchored_multimodal_loss", "anchored_multimodal_loss_controls", "trajectory_metrics", "speed_target",
           "speed_loss", "pose_loss", "pose_track_error", "risk_loss", "average_precision", "stitcher_step_speeds",
           "stitcher_assemble", "stitcher_rollout", "stitcher_loss"]
