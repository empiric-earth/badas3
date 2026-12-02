"""Plotting helpers shared by the example notebooks (matplotlib only).

Every function takes plain numpy arrays in the model's frame (x forward, y left, metres)
and returns the matplotlib Axes it drew on, so notebooks can compose figures. Colours,
fonts and axis conventions are set once here so all notebooks look the same.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

# ---- palette: one accent for BADAS, muted greys for context, a distinct colour for ground truth
ACCENT = "#0F6E56"        # BADAS predictions
ACCENT_SOFT = "#9CD1C1"   # alternative modes
GT = "#B54708"            # ground truth / sensor
RISK = "#B42318"          # collision risk
GRID = "#E6E4DF"
INK = "#1F2A37"
MUTED = "#6B7280"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "axes.labelsize": 10.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def _bev(ax: Axes, title: Optional[str] = None, span: Optional[float] = None) -> Axes:
    """Bird's-eye axes: forward is UP, left is LEFT (the model frame rotated so the car drives up the page)."""
    ax.set_aspect("equal")
    ax.set_xlabel("left  <-  y [m]  ->  right")
    ax.set_ylabel("x forward [m]")
    ax.invert_xaxis()                                   # y (left) increases to the LEFT of the page
    if title:
        ax.set_title(title)
    if span:
        ax.set_xlim(span, -span); ax.set_ylim(-span * 0.25, span * 1.75)
    ax.plot(0, 0, marker=(3, 0, 0), color=INK, markersize=11, zorder=5)     # the car at the anchor
    return ax


def _finish_bev(ax: Axes, legend: bool = True) -> Axes:
    """Give a bird's-eye panel a readable width (a 6 s future is tall and thin) and put the legend
    outside, to the right, so it never covers a trajectory."""
    ax.relim(); ax.autoscale_view()
    y0, y1 = ax.get_ylim(); x0, x1 = ax.get_xlim()
    half = max(abs(x0), abs(x1), 0.3 * (y1 - y0), 8.0)
    ax.set_xlim(half, -half)                                               # keeps the inverted (left-positive) axis
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, fontsize=8.5)
    return ax


def plot_trajectory_modes(xy_modes: np.ndarray, logits: np.ndarray, ax: Optional[Axes] = None,
                          gt_xy: Optional[np.ndarray] = None, title: str = "Future trajectory, 6.4 s",
                          horizon_ticks: Sequence[float] = (1.0, 3.0, 6.4), dt: float = 0.1) -> Axes:
    """K candidate futures (K, T, 2), coloured by mode probability; the best mode in the accent colour."""
    ax = _bev(ax or plt.gca(), title)
    p = np.exp(logits - logits.max()); p = p / p.sum()
    order = np.argsort(-p)
    for k in order[::-1]:
        best = k == order[0]
        ax.plot(xy_modes[k, :, 1], xy_modes[k, :, 0], color=ACCENT if best else ACCENT_SOFT,
                lw=2.4 if best else 1.4, alpha=1.0 if best else 0.5 + 0.5 * p[k] / p.max(), zorder=4 if best else 3,
                label=f"mode {k}  p={p[k]:.2f}" + ("  (best)" if best else ""))
        for h in horizon_ticks:
            i = int(round(h / dt)) - 1
            if 0 <= i < xy_modes.shape[1]:
                ax.plot(xy_modes[k, i, 1], xy_modes[k, i, 0], "o", color=ACCENT if best else ACCENT_SOFT, ms=4 if best else 2.5, zorder=4)
    if gt_xy is not None:
        ax.plot(gt_xy[:, 1], gt_xy[:, 0], color=GT, lw=2, ls="--", label="ground truth", zorder=6)
    return _finish_bev(ax)


def plot_pose(pose_xy: np.ndarray, ax: Optional[Axes] = None, gt_xy: Optional[np.ndarray] = None,
              title: str = "Ego pose, last 1.9 s") -> Axes:
    """The past 2 s track (20, 2), row 19 is the anchor at the origin."""
    ax = _bev(ax or plt.gca(), title)
    ax.plot(pose_xy[:, 1], pose_xy[:, 0], color=ACCENT, lw=2.4, marker="o", ms=3, label="BADAS pose head")
    if gt_xy is not None:
        ax.plot(gt_xy[:, 1], gt_xy[:, 0], color=GT, lw=2, ls="--", label="ground truth")
    return _finish_bev(ax)


def plot_track(positions: np.ndarray, ax: Optional[Axes] = None, gt: Optional[np.ndarray] = None,
               provisional_from: Optional[int] = None, title: str = "Assembled trajectory") -> Axes:
    """A long trajectory (n, 2) in the frame of its first pose; provisional tail drawn dashed."""
    ax = ax or plt.gca()
    ax.set_aspect("equal"); ax.set_xlabel("y left [m]"); ax.set_ylabel("x forward [m]"); ax.invert_xaxis()
    if title: ax.set_title(title)
    if provisional_from is None or provisional_from >= len(positions):
        ax.plot(positions[:, 1], positions[:, 0], color=ACCENT, lw=2.2, label="BADAS + stitcher")
    else:
        ax.plot(positions[:provisional_from + 1, 1], positions[:provisional_from + 1, 0], color=ACCENT, lw=2.2, label="BADAS + stitcher")
        ax.plot(positions[provisional_from:, 1], positions[provisional_from:, 0], color=ACCENT, lw=2.2, ls=":", label="provisional (last 1.9 s)")
    if gt is not None:
        ax.plot(gt[:, 1], gt[:, 0], color=GT, lw=1.8, ls="--", label="ground truth")
    ax.plot(positions[0, 1], positions[0, 0], "o", color=INK, ms=5)
    ax.legend(fontsize=8.5)
    return ax


def plot_risk_timeline(t: np.ndarray, raw: np.ndarray, smoothed: Optional[np.ndarray] = None,
                       event_t: Optional[float] = None, alert_t: Optional[float] = None,
                       ax: Optional[Axes] = None, title: str = "Collision risk") -> Axes:
    ax = ax or plt.gca()
    ax.plot(t, raw, color=MUTED, lw=1.2, alpha=0.8, label="raw, per window")
    if smoothed is not None:
        ax.plot(t, smoothed, color=RISK, lw=2.2, label="smoothed (production)")
    if event_t is not None:
        ax.axvline(event_t, color=INK, lw=1, ls="--"); ax.text(event_t, 1.02, " event", color=INK, fontsize=9, va="bottom")
    if alert_t is not None:
        ax.axvline(alert_t, color=MUTED, lw=1, ls=":"); ax.text(alert_t, 1.02, "alert ", color=MUTED, fontsize=9, va="bottom", ha="right")
    ax.set_ylim(0, 1.08); ax.set_xlabel("time in clip [s]"); ax.set_ylabel("P(collision)"); ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8.5)
    return ax


def show_frame(frame_rgb: np.ndarray, ax: Optional[Axes] = None, title: Optional[str] = None) -> Axes:
    ax = ax or plt.gca()
    ax.imshow(frame_rgb); ax.set_axis_off(); ax.grid(False)
    if title: ax.set_title(title)
    return ax


def frame_and_bev(frame_rgb: np.ndarray, xy_modes: np.ndarray, logits: np.ndarray, pose_xy: Optional[np.ndarray] = None,
                  speed_mps: Optional[float] = None, risk: Optional[float] = None, gt_xy: Optional[np.ndarray] = None,
                  figsize=(13, 5)):
    """The canonical two-panel figure: the current frame on the left, the bird's-eye prediction on the right."""
    fig, (a, b) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.25, 1]})
    show_frame(frame_rgb, a, title="input window, last frame")
    plot_trajectory_modes(xy_modes, logits, b, gt_xy=gt_xy, title="prediction, bird's eye")
    if pose_xy is not None:
        b.plot(pose_xy[:, 1], pose_xy[:, 0], color=INK, lw=1.6, alpha=0.7, label="past 1.9 s (pose head)")
        _finish_bev(b)
    txt = []
    if speed_mps is not None: txt.append(f"speed {speed_mps:.1f} m/s  ({speed_mps * 3.6:.0f} km/h)")
    if risk is not None: txt.append(f"risk {risk:.2f}")
    if txt:
        a.text(0.01, 0.02, "   ".join(txt), transform=a.transAxes, color="white", fontsize=10.5,
               bbox=dict(facecolor=INK, alpha=0.75, boxstyle="round,pad=0.3"))
    fig.tight_layout()
    return fig


# ---- speed sources (notebook 02): one fixed colour per source, never cycled
SOURCE_COLORS = {"head": ACCENT, "sensor": "#1F4E9E", "fewshot": "#7C9FD9"}
SOURCE_STYLES = {"head": "-", "sensor": "-.", "fewshot": ":"}


def plot_futures(futures: dict, gt_xy: Optional[np.ndarray] = None, ax: Optional[Axes] = None,
                 title: str = "Best mode per speed source", horizon_ticks: Sequence[float] = (3.0, 6.4),
                 dt: float = 0.1) -> Axes:
    """Several single futures {label: (T, 2)} on one bird's-eye view, e.g. one per speed source.
    Labels found in SOURCE_COLORS keep their fixed colour; others fall back to the accent."""
    ax = _bev(ax or plt.gca(), title)
    for label, xy in futures.items():
        c = SOURCE_COLORS.get(label, ACCENT)
        ax.plot(xy[:, 1], xy[:, 0], color=c, lw=2.2, ls=SOURCE_STYLES.get(label, "-"), label=label, zorder=4)
        for h in horizon_ticks:
            j = int(round(h / dt)) - 1
            if 0 <= j < len(xy):
                ax.plot(xy[j, 1], xy[j, 0], "o", color=c, ms=4.5, zorder=4)
    if gt_xy is not None:
        ax.plot(gt_xy[:, 1], gt_xy[:, 0], color=GT, lw=2, ls="--", label="ground truth", zorder=6)
    return _finish_bev(ax)


def plot_speed_scatter(head_mps: np.ndarray, sensor_mps: np.ndarray, k: Optional[float] = None,
                       fitted_mask: Optional[np.ndarray] = None, ax: Optional[Axes] = None,
                       title: str = "Speed head vs sensor") -> Axes:
    """Head speed against sensor speed for many windows, with the identity line and, if given,
    the few-shot scale k (sensor = k x head). `fitted_mask` marks the windows k was fitted on."""
    ax = ax or plt.gca()
    head_mps, sensor_mps = np.asarray(head_mps), np.asarray(sensor_mps)
    lo = float(max(0.0, min(head_mps.min(), sensor_mps.min()) * 0.85))
    hi = float(max(head_mps.max(), sensor_mps.max()) * 1.08)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", label="sensor = head")
    if k is not None:
        ax.plot([lo, hi], [lo, k * hi], color=SOURCE_COLORS["fewshot"], lw=1.8, label=f"sensor = {k:.3f} x head")
    if fitted_mask is not None and fitted_mask.any():
        ax.scatter(head_mps[fitted_mask], sensor_mps[fitted_mask], s=42, facecolors="none", edgecolors=GT, lw=1.4,
                   label="calibration windows", zorder=4)
    ax.scatter(head_mps, sensor_mps, s=22, color=SOURCE_COLORS["head"], alpha=0.85, label="windows", zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("speed head [m/s]"); ax.set_ylabel("sensor speed [m/s]"); ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8.5)
    return ax


def plot_loss_curve(steps: Sequence[int], loss: Sequence[float], ax: Optional[Axes] = None,
                    title: str = "Training loss", epoch_len: Optional[int] = None) -> Axes:
    """Per-step training loss on a log axis; faint vertical lines mark epoch boundaries when epoch_len is given."""
    ax = ax or plt.gca()
    ax.plot(steps, loss, color=ACCENT, lw=1.8, marker="o", ms=3)
    if epoch_len:
        for e in range(epoch_len, int(max(steps)) + 1, epoch_len):
            ax.axvline(e + 0.5, color=MUTED, lw=0.8, ls=":", alpha=0.7)
    ax.set_yscale("log"); ax.set_xlabel("optimizer step"); ax.set_ylabel("Huber loss (log speed)"); ax.set_title(title)
    return ax


def plot_latency_bars(labels: Sequence[str], median_ms: Sequence[float], p95_ms: Optional[Sequence[float]] = None,
                      ax: Optional[Axes] = None, title: str = "Latency per window, batch 1") -> Axes:
    """Horizontal bars of median latency, with a thin marker at p95 when given."""
    ax = ax or plt.gca()
    y = np.arange(len(labels))
    ax.barh(y, median_ms, color=ACCENT, height=0.6)
    if p95_ms is not None:
        ax.scatter(p95_ms, y, marker="|", color=INK, s=200, zorder=3)
    for yi, m in zip(y, median_ms):
        ax.text(m, yi, f"  {m:.0f} ms", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("milliseconds  (bar: median, tick: p95)" if p95_ms is not None else "milliseconds")
    ax.set_title(title); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(max(median_ms), max(p95_ms) if p95_ms is not None else 0) * 1.25)
    return ax


def plot_speed_compare(t: np.ndarray, sensor: np.ndarray, heads: dict, ax: Optional[Axes] = None,
                       title: str = "Speed: sensor vs speed head", shade_from: Optional[float] = None) -> Axes:
    """Sensor speed (ground truth colour) against one or more speed-head series {label: values} over time."""
    ax = ax or plt.gca()
    ax.plot(t, sensor, color=GT, lw=2.2, ls="--", marker="o", ms=3.5, label="sensor (egomotion)")
    styles = [dict(color=MUTED, lw=1.6), dict(color=ACCENT, lw=2.2)]
    for (label, v), st in zip(heads.items(), styles + [dict(color=ACCENT_SOFT, lw=1.6)] * max(0, len(heads) - 2)):
        ax.plot(t, v, marker="o", ms=3.5, label=label, **st)
    if shade_from is not None:
        ax.axvspan(shade_from, float(np.max(t)) + 0.25, color=GRID, alpha=0.6, lw=0, label="held out")
    ax.set_xlabel("anchor time in clip [s]"); ax.set_ylabel("speed [m/s]"); ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8.5)
    return ax
