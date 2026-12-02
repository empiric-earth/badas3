"""Collision-risk metrics: a bit-exact port of the scorer behind every published risk number.

The reference is the BADAS-2.0 paper evaluator (`Evaluator.compute_metrics` with `inference_mode="sliding"` or
`"single_window"`, `dataset_format="testset"` or `"kaggle"`, threshold 0.75, max_gap_frames 8, Brier bins 1.0 s,
event band [-2.0, +1.0] s) plus the synthetic-negative step applied to DoTA and DADA-2000 before it. Every rounding
of the reference is kept (4 decimals, mTTA 2 decimals) so a re-score prints the published cells exactly.

Inputs
  predictions   {clip_id: [{"timestamp": s, "probability": p, ...}, ...]}, windows in time order (the order a sliding
                run emits them); `load_predictions` also reads the per-window JSONL of `badas3.eval.tasks.risk`.
  labels        rows {"clip_id", "target" (0/1), "time_of_event" (s or None), "group"} in label-file order; Kaggle rows
                also carry "usage" (Public / Private) and "lead_group" (0 / 1 / 2 = event 0.5 / 1.0 / 1.5 s after the end).

Metrics (per group and OVERALL)
  auc_roc, ap       clip level, clip score = max window probability (0.0 for a clip with no window; testset only)
  precision, recall, f1, accuracy, fpr   at the threshold, prediction = score >= threshold
  brier             binned Brier, mean over clips: 1 s bins from the first window timestamp, bin target 1 iff the
                    clip is positive and the bin centre is in [event - 2.0, event + 1.0], squared error of the bin's
                    mean probability (sliding only)
  mtta, mtta_std    over positives with an event time and windows: event time minus the start of the first sustained
                    alert before the event (probability >= threshold, up to 8 consecutive windows below tolerated),
                    kept when > 0; population std (sliding only)
  early_warning_recall, n_with_alert    the share and count of those positives with such an alert (sliding only)
  mean_ap, ap_0.5s, ap_1.0s, ap_1.5s     Kaggle: AP on each lead-time group (its positives and negatives), each rounded
                    to 4 decimals, then their mean (NaN-skipping) rounded again; clips without windows are dropped

AUC and AP are numpy ports of scikit-learn's `roc_auc_score` / `average_precision_score` (tie-aware: one curve point per
distinct score), so scikit-learn is not a dependency; tests/test_risk_metrics.py checks them against it when present.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

THRESHOLD = 0.75
MAX_GAP_FRAMES = 8
BRIER_BIN_S = 1.0
BRIER_BEFORE_S = 2.0
BRIER_AFTER_S = 1.0
SYNTH_NEG_CUTOFF_S = 4.0       # windows with timestamp <= this form the synthetic negative
SYNTH_NEG_ALERT_S = 4.5        # source positives: consensus Time-of-alert strictly later than this
SYNTH_NEG_SUFFIX = "_synth_neg"
KAGGLE_LEADS = {0: "0.5s", 1: "1.0s", 2: "1.5s"}
NAN = float("nan")

CLASSIFICATION_KEYS = ["auc_roc", "ap", "precision", "recall", "f1", "accuracy", "fpr"]


# ============================================================================ ranking (scikit-learn ports)
def _binary_clf_curve(labels, scores):
    """(fps, tps, thresholds) at each distinct score, descending (sklearn.metrics._ranking._binary_clf_curve)."""
    y = np.asarray(labels) == 1
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")[::-1]
    s, y = s[order], y[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, y.size - 1]
    tps = np.cumsum(y, dtype=np.float64)[idx]
    fps = 1 + idx - tps
    return fps, tps, s[idx]


def roc_auc(labels, scores) -> float:
    """sklearn.metrics.roc_auc_score for binary labels: trapezoid under roc_curve(drop_intermediate=True)."""
    if len(np.unique(np.asarray(labels))) != 2:
        return NAN
    fps, tps, _ = _binary_clf_curve(labels, scores)
    if fps.shape[0] > 2:
        keep = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        fps, tps = fps[keep], tps[keep]
    fpr = np.r_[0.0, fps] / fps[-1]
    tpr = np.r_[0.0, tps] / tps[-1]
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def average_precision(labels, scores) -> float:
    """sklearn.metrics.average_precision_score for binary labels: sum over distinct thresholds of dR * P."""
    fps, tps, _ = _binary_clf_curve(labels, scores)
    ps = tps + fps
    precision = np.divide(tps, ps, out=np.zeros_like(tps), where=(ps != 0))
    recall = np.ones_like(tps) if tps[-1] == 0 else tps / tps[-1]
    precision = np.r_[precision[::-1], 1.0]
    recall = np.r_[recall[::-1], 0.0]
    return float(max(0.0, -np.sum(np.diff(recall) * precision[:-1])))


# ============================================================================ clip level
def classification_metrics(scores: Sequence[float], labels: Sequence[int], threshold: float = THRESHOLD) -> Dict[str, float]:
    """AUC, AP and the thresholded counts, rounded to 4 decimals; NaN when one class is missing (accuracy excepted)."""
    if len(scores) == 0:
        return {k: NAN for k in CLASSIFICATION_KEYS}
    y = np.asarray(labels)
    s = np.asarray(scores)
    pred = (s >= threshold).astype(int)
    both = len(np.unique(y)) > 1
    out = {"auc_roc": round(roc_auc(y, s), 4) if both else NAN,
           "ap": round(average_precision(y, s), 4) if both else NAN,
           "accuracy": round(float(np.mean(pred == y)), 4)}
    if both:
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        out["precision"] = round(tp / (tp + fp), 4) if tp + fp > 0 else NAN
        out["recall"] = round(tp / (tp + fn), 4) if tp + fn > 0 else NAN
        out["fpr"] = round(fp / (fp + tn), 4) if fp + tn > 0 else NAN
        out["f1"] = round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn > 0 else NAN
    else:
        out.update(precision=NAN, recall=NAN, fpr=NAN, f1=NAN)
    return {k: out[k] for k in CLASSIFICATION_KEYS}


def clip_score(windows: Sequence[dict]) -> float:
    return max(w["probability"] for w in windows) if windows else 0.0


# ============================================================================ temporal (sliding only)
def _valid_event(t: Optional[float]) -> bool:
    return t is not None and bool(np.isfinite(t)) and t > 0


def sustained_alert(windows: Sequence[dict], event_s: float, threshold: float = THRESHOLD,
                    max_gap: int = MAX_GAP_FRAMES) -> Optional[float]:
    """Timestamp where the first sustained alert before `event_s` starts (windows in emitted order), or None."""
    start, gap = None, 0
    for w in windows:
        if w["timestamp"] >= event_s:
            break
        if w["probability"] >= threshold:
            if start is None:
                start = w["timestamp"]
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                start, gap = None, 0
    return start


def time_to_alert(rows: Iterable[dict], preds: Dict[str, list], threshold: float = THRESHOLD,
                  max_gap: int = MAX_GAP_FRAMES) -> Dict[str, float]:
    leads, n_pos = [], 0
    for r in rows:
        w = preds.get(r["clip_id"], [])
        t = r.get("time_of_event")
        if not (r["target"] and _valid_event(t)) or not w:
            continue
        n_pos += 1
        a = sustained_alert(w, t, threshold, max_gap)
        if a is not None and t - a > 0:
            leads.append(t - a)
    return {"mtta": round(float(np.mean(leads)), 2) if leads else NAN,
            "mtta_std": round(float(np.std(leads)), 2) if leads else NAN,
            "early_warning_recall": round(len(leads) / n_pos, 4) if n_pos > 0 else NAN,
            "n_with_alert": len(leads)}


def clip_brier(windows: Sequence[dict], target: bool, event_s: Optional[float]) -> Optional[float]:
    if not windows or (target and not _valid_event(event_s)):
        return None
    ts = [w["timestamp"] for w in windows]
    edges = np.arange(min(ts), max(ts) + BRIER_BIN_S, BRIER_BIN_S)
    if len(edges) - 1 <= 0:
        return None
    lo, hi = (event_s - BRIER_BEFORE_S, event_s + BRIER_AFTER_S) if target else (None, None)
    total, n = 0.0, 0
    for i in range(len(edges) - 1):
        p = [w["probability"] for w in windows if edges[i] <= w["timestamp"] < edges[i + 1]]
        if not p:
            continue
        c = (edges[i] + edges[i + 1]) / 2.0
        y = 1.0 if (target and lo <= c <= hi) else 0.0
        total += (float(np.mean(p)) - y) ** 2
        n += 1
    return total / n if n > 0 else None


def brier(rows: Iterable[dict], preds: Dict[str, list]) -> Dict[str, float]:
    v = [b for r in rows if (b := clip_brier(preds.get(r["clip_id"], []), bool(r["target"]), r.get("time_of_event"))) is not None]
    return {"brier": round(float(np.mean(v)), 4) if v else NAN}


# ============================================================================ synthetic negatives
def add_synthetic_negatives(preds: Dict[str, list], source_ids: Iterable[str],
                            cutoff_s: float = SYNTH_NEG_CUTOFF_S) -> Dict[str, list]:
    """`<id>_synth_neg` = the windows of positive `<id>` with timestamp <= cutoff (its first window if none is)."""
    out = dict(preds)
    for cid in source_ids:
        if cid not in preds:
            continue
        early = [w for w in preds[cid] if w.get("timestamp", 999) <= cutoff_s]
        if not early and preds[cid]:
            early = preds[cid][:1]
        out[cid + SYNTH_NEG_SUFFIX] = early
    return out


# ============================================================================ set level
def score_testset(preds: Dict[str, list], rows: List[dict], sliding: bool = True,
                  threshold: float = THRESHOLD) -> List[dict]:
    """Groups in first-appearance order, then OVERALL (Evaluator.compute_metrics, dataset_format="testset")."""
    groups = list(dict.fromkeys(r["group"] for r in rows if r.get("group") not in (None, "")))
    out = []
    for g in groups + [None]:
        sub = rows if g is None else [r for r in rows if r.get("group") == g]
        labels = [int(bool(r["target"])) for r in sub]
        scores = [clip_score(preds.get(r["clip_id"], [])) for r in sub]
        m = {"group": "OVERALL" if g is None else g, "n_total": len(labels), "n_positive": sum(labels),
             "n_negative": len(labels) - sum(labels), **classification_metrics(scores, labels, threshold)}
        if sliding:
            m.update(brier(sub, preds))
            m.update(time_to_alert(sub, preds, threshold))
        out.append(m)
    return out


def score_kaggle(preds: Dict[str, list], rows: List[dict], threshold: float = THRESHOLD) -> List[dict]:
    """Public, Private, OVERALL (Evaluator._compute_kaggle_metrics); clips without windows are dropped."""
    scores = {cid: max(w["probability"] for w in ws) for cid, ws in preds.items() if ws}
    have = [r for r in rows if r["clip_id"] in scores]
    out = []
    for name, sub in (("Public", [r for r in have if r.get("usage") == "Public"]),
                      ("Private", [r for r in have if r.get("usage") == "Private"]), ("OVERALL", have)):
        if not sub:
            continue
        labels = [int(r["target"]) for r in sub]
        s = [scores[r["clip_id"]] for r in sub]
        m = {"group": name, "n_total": len(sub), "n_positive": sum(labels), "n_negative": labels.count(0),
             **classification_metrics(s, labels, threshold)}
        aps = {}
        for gi, lbl in KAGGLE_LEADS.items():
            g = [(y, x) for r, y, x in zip(sub, labels, s) if r.get("lead_group") == gi]
            if g and len({y for y, _ in g}) > 1:
                aps[lbl] = round(average_precision([y for y, _ in g], [x for _, x in g]), 4)
            else:
                aps[lbl] = NAN
        m["mean_ap"] = round(float(np.nanmean(list(aps.values()))), 4)
        m.update({f"ap_{k}": v for k, v in aps.items()})
        out.append(m)
    return out


def overall(table: List[dict]) -> dict:
    return next(r for r in table if r["group"] == "OVERALL")


# ============================================================================ io
def load_predictions(path) -> Dict[str, list]:
    """A prediction store: JSON {clip_id: [window, ...]} or JSONL with one window per line ({"clip_id", "timestamp",
    "probability", ...}), windows kept in file order; either may be gzipped (`.json.gz`, `.jsonl.gz`)."""
    import gzip
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    if p.name.endswith((".jsonl", ".jsonl.gz")):
        out: Dict[str, list] = {}
        with opener(p, "rt") as f:
            for line in f:
                if line.strip():
                    w = json.loads(line)
                    out.setdefault(w["clip_id"], []).append(w)
        return out
    with opener(p, "rt") as f:
        return json.load(f)


def clean(table: List[dict]) -> List[dict]:
    """NaN -> None, numpy scalars -> python, for JSON."""
    def c(v):
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else float(v)
        if isinstance(v, np.integer):
            return int(v)
        return v
    return [{k: c(v) for k, v in r.items()} for r in table]


__all__ = ["THRESHOLD", "roc_auc", "average_precision", "classification_metrics", "sustained_alert", "time_to_alert",
           "clip_brier", "brier", "add_synthetic_negatives", "score_testset", "score_kaggle", "overall",
           "load_predictions", "clean"]
