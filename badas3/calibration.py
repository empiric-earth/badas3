"""Per-source calibration: one scalar factor k per calibrated output, `value_used = k * value_predicted`.

The speed head is trained on one camera population; a different lens, mount height or field of view rescales its
estimate by a roughly constant factor. There is one estimator, the same for every dataset, task and deployment: the
gated ratio of sums with one pseudo-observation at k = 1 (`gated_ratio_k`, rule "gated-ratio", `RULE_VERSION`), on at
least `MIN_PAIRS` usable labelled pairs (pred_i, true_i), usable when pred > 0.1 m/s and true > 1.0 m/s:

    k_hat = sum(true) / sum(pred)
    se    = sqrt(n / (n - 1) * sum((true - k_hat * pred)^2)) / sum(pred)
    k     = 1                          if |k_hat - 1| <= max(2 se, 0.05)   (gate closed: zero-shot kept)
            (n k_hat + 1) / (n + 1)    otherwise

What the pairs are, per output (badas3.profile.SourceProfile.calibration):

  speed   (head speed, sensor speed) at the window anchor.
  track   (distance per second of the model's own zero-shot track, of the true track) over a window or segment; one
          factor per way of building the track: `track` (the 2 s pose head), `track:chain`, `track:stitcher`.

How a factor enters the predictions, the same for every output and for a fixed factor (`SourceProfile.fixed(k)`): the
head speed is multiplied by k, once (`model.set_speed_factor(k)` with `speed_source="fewshot"`), and the trajectory
candidates, the pose track and the assembled trail are integrated from that speed.

The fit with its provenance is stored, saved and reused by `badas3.profile.SourceProfile`; the benchmark protocol
(which windows) is `badas3.eval.tasks.calibrate_fewshot`. docs/INFERENCE.md, "The source profile".
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Union

RULE = "gated-ratio"                    # the estimator's name in a fit record
RULE_VERSION = 2                        # the 5 % minimum effect
GATE_Z = 2.0
MIN_EFFECT = 0.05                       # a factor within 5 % of 1 is not applied: inside the noise of a ten-window fit
MIN_PAIRS = 10                          # labelled windows a fit needs, unless the caller lowers it explicitly
MIN_PRED, MIN_TRUE = 0.1, 1.0           # m/s: below them a ratio carries no scale information


def usable(pred: float, true: float, min_pred: float = MIN_PRED, min_true: float = MIN_TRUE) -> bool:
    return pred > min_pred and true > min_true


def gated_ratio_k(pred: Sequence[float], true: Sequence[float], z: float = GATE_Z, min_effect: float = MIN_EFFECT) -> dict:
    """The calibration estimator on the usable pairs (pred_i, true_i): a gated ratio of sums with one
    pseudo-observation at k = 1.

        k_hat = sum(true) / sum(pred)
        se    = sqrt(n / (n - 1) * sum((true - k_hat * pred)^2)) / sum(pred)
        k     = 1                          if |k_hat - 1| <= max(z * se, min_effect)   (gate closed: zero-shot kept)
                (n * k_hat + 1) / (n + 1)  otherwise

    The gate closes when the factor is not distinguishable from 1 (z standard errors) or is small (min_effect): a
    correction of a few percent is inside the noise of a ten-window fit. Fewer than 2 pairs, or sum(pred) <= 0: k = 1
    with k_hat and se None. Returns {rule, rule_version, k, k_hat, se, n, gate_closed, min_effect}."""
    n, sp = len(pred), math.fsum(pred)
    fit = dict(rule=RULE, rule_version=RULE_VERSION, k=1.0, k_hat=None, se=None, n=n, gate_closed=True, min_effect=min_effect)
    if n < 2 or not sp > 0.0:
        return fit
    k_hat = math.fsum(true) / sp
    se = math.sqrt(n / (n - 1.0) * math.fsum((g - k_hat * p) ** 2 for p, g in zip(pred, true))) / sp
    closed = abs(k_hat - 1.0) <= max(z * se, min_effect)
    fit.update(k=1.0 if closed else (n * k_hat + 1.0) / (n + 1.0), k_hat=k_hat, se=se, gate_closed=closed)
    return fit


def require_pairs(n: int, min_pairs: int = MIN_PAIRS) -> None:
    if n < min_pairs:
        raise ValueError(f"{n} usable labelled windows (predicted > {MIN_PRED} m/s, true > {MIN_TRUE} m/s): a calibration "
                         f"needs at least {min_pairs}; label more windows, or lower the minimum explicitly")


def speed_factor_from_examples(pred_speeds: Union[Sequence[float], Any], true_speeds: Union[Sequence[float], Any],
                              min_pred: float = MIN_PRED, min_true: float = MIN_TRUE, min_pairs: int = MIN_PAIRS) -> float:
    """The speed factor k (`model.set_speed_factor`, `SourceProfile.fixed`) from predicted and true speeds (sequences,
    arrays or tensors, m/s): `gated_ratio_k` on the pairs above both thresholds. Fewer than `min_pairs` such pairs:
    ValueError."""
    import numpy as np
    arr = lambda x: np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, np.float64).reshape(-1)
    p, g = arr(pred_speeds), arr(true_speeds)
    if p.shape != g.shape:
        raise ValueError(f"pred_speeds and true_speeds must match in length, got {p.shape} vs {g.shape}")
    keep = [usable(a, b, min_pred, min_true) and math.isfinite(a) and math.isfinite(b) for a, b in zip(p.tolist(), g.tolist())]
    require_pairs(sum(keep), min_pairs)
    return gated_ratio_k(p[keep].tolist(), g[keep].tolist())["k"]


def calibrate_model_speed(model: Any, processor: Any, windows: Sequence[Any], true_speeds: Sequence[float],
                          device: Optional[Any] = None, batch_size: int = 4, min_pred: float = MIN_PRED,
                          min_true: float = MIN_TRUE, min_pairs: int = MIN_PAIRS) -> float:
    """Run `model` on `windows` (anything `processor` accepts, one window each), read the
    speed head, compute k against `true_speeds` (m/s, one per window) and store it with
    `model.set_speed_factor(k)`. At least ten usable labelled windows per source.

    The factor is applied only when the forward pass is asked for it:
    `model(pixel_values_videos, speed_source="fewshot")`. Returns k."""
    import torch
    if len(windows) != len(true_speeds):
        raise ValueError("one true speed per window is required")
    param = next(model.parameters())
    device = torch.device(device) if device is not None else param.device
    preds = []
    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            batch = list(windows[i:i + batch_size])
            x = processor(batch, return_tensors="pt")["pixel_values_videos"].to(device=device, dtype=param.dtype)
            preds.append(model(pixel_values_videos=x).speed_head_mps.detach().float().cpu())
    k = speed_factor_from_examples(torch.cat(preds, 0), list(true_speeds), min_pred, min_true, min_pairs)
    model.set_speed_factor(k)
    return k


__all__ = ["speed_factor_from_examples", "calibrate_model_speed", "gated_ratio_k", "usable", "require_pairs",
           "RULE", "RULE_VERSION", "MIN_PAIRS"]
