"""Causal temporal smoothing of the per-window collision-risk probability.

Port of the BADAS-2.0 TemporalSmoother: spike detection and dampening (a single
high window after a quiet stretch is pulled down), an adaptive EMA whose alpha
depends on whether risk is rising above or falling from 0.5, and a per-step rate
limit. Streaming-safe: `smooth` only looks backward.

Time constants are defined in seconds. The configured values (`BADAS3Config.risk_smoothing`) are per step at the
reference rate `reference_rate_hz` (8 Hz: BADAS-3.0's window rate, where they were tuned); `rate_hz` is the rate the
smoother is actually stepped at, and the per-step values are derived from the same time constants:
  EMA alpha        alpha' = 1 - (1 - alpha) ** (reference / rate)   (the same exponential decay per second)
  rate limit       max_change' = max_change x reference / rate      (the same change per second)
  spike look-back  the last 3 steps at the reference rate (0.375 s): max(1, round(3 x rate / reference)) steps
  history          max_history x rate / reference steps (at least the look-back)
At the reference rate (the default, BADAS-3.0) the configured values are used as they are, bit for bit. BADAS-3.1
ticks once per 2-frame tubelet, so its session steps the smoother at 4 Hz.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

_DEFAULTS: Dict[str, Any] = {
    "enabled": True, "max_history": 10, "spike_threshold": 0.4, "spike_baseline": 0.3,
    "spike_dampening": 0.15, "alpha_rise": 0.7, "alpha_fall": 0.3, "alpha_normal": 0.2,
    "max_change": 0.2, "reference_rate_hz": 8.0,
}
LOOKBACK = 3                     # spike detection: the mean of the last 3 steps at the reference rate


class RiskSmoother:
    """Smooths a stream of raw risk probabilities. Configure with `BADAS3Config.risk_smoothing`."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, rate_hz: Optional[float] = None):
        cfg = dict(_DEFAULTS)
        cfg.update(config or {})
        unknown = set(cfg) - set(_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown risk_smoothing keys: {sorted(unknown)}")
        self.enabled = bool(cfg["enabled"])
        self.max_history = int(cfg["max_history"])
        self.spike_threshold = float(cfg["spike_threshold"])
        self.spike_baseline = float(cfg["spike_baseline"])
        self.spike_dampening = float(cfg["spike_dampening"])
        self.alpha_rise = float(cfg["alpha_rise"])
        self.alpha_fall = float(cfg["alpha_fall"])
        self.alpha_normal = float(cfg["alpha_normal"])
        self.max_change = float(cfg["max_change"])
        self.reference_rate_hz = float(cfg["reference_rate_hz"])
        self.rate_hz = self.reference_rate_hz if rate_hz is None else float(rate_hz)
        if self.rate_hz <= 0 or self.reference_rate_hz <= 0:
            raise ValueError("risk smoother rates must be positive")
        self.lookback = LOOKBACK
        if self.rate_hz != self.reference_rate_hz:            # the same time constants at another step rate
            r = self.reference_rate_hz / self.rate_hz
            self.alpha_rise, self.alpha_fall, self.alpha_normal = (
                1.0 - (1.0 - a) ** r for a in (self.alpha_rise, self.alpha_fall, self.alpha_normal))
            self.max_change = self.max_change * r
            self.lookback = max(1, int(round(LOOKBACK / r)))
            self.max_history = max(self.lookback, int(round(self.max_history / r)))
        self.history: List[Tuple[int, float, float]] = []      # (window_end_index, raw, smoothed)

    def time_constants(self) -> Dict[str, float]:
        """The smoother in seconds: EMA time constants (s), the rate limit (per s), the spike look-back (s)."""
        tau = lambda a: 0.0 if a >= 1.0 else (math.inf if a <= 0.0 else -1.0 / (self.rate_hz * math.log(1.0 - a)))  # noqa: E731
        return {"tau_rise_s": tau(self.alpha_rise), "tau_fall_s": tau(self.alpha_fall),
                "tau_normal_s": tau(self.alpha_normal), "max_change_per_s": self.max_change * self.rate_hz,
                "lookback_s": self.lookback / self.rate_hz, "rate_hz": self.rate_hz}

    def reset(self) -> None:
        self.history.clear()

    def smooth(self, window_end_index: int, raw_prob: float) -> float:
        """Return the smoothed probability for the window ending at `window_end_index`."""
        raw_prob = float(raw_prob)
        if not self.enabled or not self.history:
            self._record(window_end_index, raw_prob, raw_prob)
            return raw_prob
        recent = [h[1] for h in self.history[-min(self.lookback, len(self.history)):]]
        recent_avg = sum(recent) / len(recent)
        is_spike = (raw_prob - recent_avg > self.spike_threshold) and (recent_avg < self.spike_baseline)
        base = recent_avg + self.spike_dampening if is_spike else raw_prob
        prev = self.history[-1][2]
        if base > prev and base > 0.5:
            alpha = self.alpha_rise
        elif prev > 0.5 and base < prev:
            alpha = self.alpha_fall
        else:
            alpha = self.alpha_normal
        smoothed = alpha * base + (1 - alpha) * prev
        smoothed = max(prev - self.max_change, min(smoothed, prev + self.max_change))
        self._record(window_end_index, raw_prob, smoothed)
        return smoothed

    def _record(self, window_end_index: int, raw: float, smoothed: float) -> None:
        self.history.append((int(window_end_index), raw, smoothed))
        if len(self.history) > self.max_history:
            self.history.pop(0)


__all__ = ["RiskSmoother"]
