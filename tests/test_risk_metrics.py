"""badas3.eval.metrics_risk on synthetic inputs: hand-computed values, scikit-learn parity, the window protocol.

Run: CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_risk_metrics.py   (CPU, no data)
"""
import math

import numpy as np
import pytest

from badas3.eval import metrics_risk as M
from badas3.eval.tasks import risk as R


def w(*pairs):
    return [{"timestamp": t, "probability": p} for t, p in pairs]


# ---------------------------------------------------------------- ranking ports
def test_auc_ap_known_values():
    y = [0, 0, 1, 1]
    s = [0.1, 0.4, 0.35, 0.8]
    assert M.roc_auc(y, s) == pytest.approx(0.75)
    assert M.average_precision(y, s) == pytest.approx(0.8333333333333333)
    assert M.roc_auc([1, 1, 0], [0.9, 0.8, 0.1]) == 1.0
    assert M.average_precision([1, 0, 1], [0.5, 0.5, 0.5]) == pytest.approx(2 / 3)      # one tied threshold
    assert math.isnan(M.roc_auc([1, 1], [0.2, 0.3]))


@pytest.mark.parametrize("seed", range(6))
def test_auc_ap_match_sklearn_bit_for_bit(seed):
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(seed)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    s = np.round(rng.random(n) * 0.5 + 0.5 * y * rng.random(n), 2)     # rounded: many ties, as stored predictions are
    assert M.roc_auc(y, s) == float(sk.roc_auc_score(y, s))
    assert M.average_precision(y, s) == float(sk.average_precision_score(y, s))


# ---------------------------------------------------------------- clip level
def test_classification_metrics_counts():
    m = M.classification_metrics([0.9, 0.8, 0.2, 0.76, 0.1], [1, 1, 1, 0, 0], threshold=0.75)
    # tp 2, fn 1, fp 1, tn 1
    assert m["precision"] == round(2 / 3, 4) and m["recall"] == round(2 / 3, 4)
    assert m["fpr"] == 0.5 and m["accuracy"] == 0.6 and m["f1"] == round(4 / 6, 4)
    one = M.classification_metrics([0.9, 0.1], [1, 1])
    assert math.isnan(one["auc_roc"]) and math.isnan(one["precision"]) and one["accuracy"] == 0.5


# ---------------------------------------------------------------- temporal
def test_sustained_alert_gap_tolerance():
    ws = w((1.0, 0.8), *[(1.0 + 0.125 * k, 0.1) for k in range(1, 9)], (2.25, 0.9), (3.0, 0.9))
    assert M.sustained_alert(ws, 5.0) == 1.0                    # 8 windows below: still the same alert
    ws2 = w((1.0, 0.8), *[(1.0 + 0.125 * k, 0.1) for k in range(1, 10)], (2.5, 0.9))
    assert M.sustained_alert(ws2, 5.0) == 2.5                   # 9 below: broken, the next alert starts it
    assert M.sustained_alert(w((1.0, 0.1), (2.0, 0.9)), 2.0) is None   # alerts at or after the event do not count


def test_time_to_alert_and_ewr():
    rows = [{"clip_id": "a", "target": 1, "time_of_event": 3.0}, {"clip_id": "b", "target": 1, "time_of_event": 3.0},
            {"clip_id": "c", "target": 1, "time_of_event": None}, {"clip_id": "d", "target": 0, "time_of_event": None},
            {"clip_id": "e", "target": 1, "time_of_event": 3.0}]
    preds = {"a": w((1.0, 0.9), (2.0, 0.9)), "b": w((2.5, 0.8)), "c": w((1.0, 0.9)), "d": w((1.0, 0.9)), "e": w((1.0, 0.1))}
    m = M.time_to_alert(rows, preds)
    assert m["n_with_alert"] == 2 and m["mtta"] == 1.25 and m["mtta_std"] == 0.75
    assert m["early_warning_recall"] == round(2 / 3, 4)         # a, b alerted; e not; c has no event time


def test_clip_brier_bins():
    ws = w((1.875, 0.2), (2.0, 0.4), (2.875, 1.0), (3.5, 0.0))
    # bins [1.875, 2.875) and [2.875, 3.875); centres 2.375 and 3.375; event 4.0 -> band [2.0, 5.0]
    assert M.clip_brier(ws, True, 4.0) == pytest.approx(((0.3 - 1) ** 2 + (0.5 - 1) ** 2) / 2)
    assert M.clip_brier(ws, False, None) == pytest.approx((0.3 ** 2 + 0.5 ** 2) / 2)
    assert M.clip_brier(ws, True, None) is None
    assert M.clip_brier(w((2.0, 0.5)), False, None) is None          # one window: no complete 1 s bin


def test_synthetic_negatives():
    preds = {"x": w((1.875, 0.1), (4.0, 0.2), (4.125, 0.9)), "y": w((5.0, 0.3)), "z": []}
    out = M.add_synthetic_negatives(preds, ["x", "y", "z", "missing"])
    assert [v["timestamp"] for v in out["x_synth_neg"]] == [1.875, 4.0]
    assert out["y_synth_neg"] == preds["y"][:1]                  # no early window: its first one
    assert out["z_synth_neg"] == [] and "missing_synth_neg" not in out


# ---------------------------------------------------------------- set level
def test_score_testset_groups_and_missing_clip():
    rows = [{"clip_id": "p1", "target": 1, "time_of_event": 3.0, "group": "g"},
            {"clip_id": "n1", "target": 0, "time_of_event": None, "group": "g"},
            {"clip_id": "n2", "target": 0, "time_of_event": None, "group": "h"}]
    preds = {"p1": w((2.0, 0.9)), "n1": w((2.0, 0.5))}            # n2 has no windows: score 0.0, kept
    t = M.score_testset(preds, rows)
    assert [r["group"] for r in t] == ["g", "h", "OVERALL"]
    o = M.overall(t)
    assert o["n_total"] == 3 and o["auc_roc"] == 1.0 and o["fpr"] == 0.0 and o["mtta"] == 1.0


def test_score_kaggle_leads_and_drops():
    rows = []
    for usage in ("Public", "Private"):
        for g in (0, 1, 2):
            rows += [{"clip_id": f"{usage}{g}p", "target": 1, "usage": usage, "lead_group": g},
                     {"clip_id": f"{usage}{g}n", "target": 0, "usage": usage, "lead_group": g}]
    preds = {r["clip_id"]: w((1.0, 0.9 if r["target"] else 0.1)) for r in rows}
    preds["Public0n"] = w((1.0, 0.95))                           # one inversion in the Public 0.5 s group
    preds["Private2n"] = []                                       # no window: dropped
    t = {r["group"]: r for r in M.score_kaggle(preds, rows)}
    assert t["Public"]["ap_0.5s"] == 0.5 and t["Public"]["ap_1.0s"] == 1.0
    assert t["Public"]["mean_ap"] == round((0.5 + 1 + 1) / 3, 4)
    assert t["Private"]["n_total"] == 5 and t["OVERALL"]["n_total"] == 11


# ---------------------------------------------------------------- window protocol
def test_sliding_windows_rule():
    idx, ts = R.sliding_windows(300, 30.0)                        # 10 s at 30 fps -> 80 model frames, 65 windows
    assert len(idx) == 65 and ts[0] == 1.875 and ts[-1] == 79 / 8
    assert idx[0] == [round(i * 30 / 8) for i in range(16)]
    assert idx[1][0] == 4 and idx[-1][-1] == round(79 * 30 / 8)
    idx25, _ = R.sliding_windows(100, 25.0)                       # DAD: 4 s at 25 fps -> 32 model frames, 17 windows
    assert len(idx25) == 17 and idx25[0][1] == 3                  # round(3.125)
    assert R.sliding_windows(59, 30.0) == ([], [])                # under 16 model frames


def test_single_window_rule():
    idx, ts = R.single_window(289, 30.0)
    assert idx == [[288 - 4 * k for k in range(16)][::-1]] and ts == [288 / 30]
    idx, _ = R.single_window(10, 30.0)
    assert idx[0][:7] == [0] * 7 and idx[0][-1] == 9


def test_round_trip_jsonl(tmp_path):
    p = tmp_path / "predictions.jsonl"
    p.write_text('{"clip_id": "a", "window_index": 0, "timestamp": 1.875, "probability": 0.5}\n'
                 '{"clip_id": "a", "window_index": 1, "timestamp": 2.0, "probability": 0.7}\n')
    assert [x["probability"] for x in M.load_predictions(p)["a"]] == [0.5, 0.7]


def test_round_trip_gzip(tmp_path):
    import gzip
    p = tmp_path / "predictions.jsonl.gz"
    with gzip.open(p, "wt") as f:
        f.write('{"clip_id": "a", "timestamp": 1.875, "probability": 0.5}\n{"clip_id": "b", "timestamp": 1.875, "probability": 0.25}\n')
    assert {k: [x["probability"] for x in v] for k, v in M.load_predictions(p).items()} == {"a": [0.5], "b": [0.25]}
    q = tmp_path / "store.json.gz"
    with gzip.open(q, "wt") as f:
        f.write('{"a": [{"timestamp": 2.0, "probability": 0.1}]}')
    assert M.load_predictions(q)["a"][0]["probability"] == 0.1
