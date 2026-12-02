#!/usr/bin/env python3
"""Measure a re-cut set against the shipped one: tiers A-D and the two diagnostic scorings.

    python benchmarks/future_trajectory/harness/recut_measure.py <set> --rebuilt <bench root> --shipped <mirror dir> --rerun <kway out> \
        [--compare <compare.json>] [--golden golden.json] --report <out.json>

Inputs, all produced by other tools:

  --rebuilt   the root `python -m badas3.eval prepare` wrote (its --out): <root>/<set>/{manifest.parquet,clips/,prepare_report.json}
  --shipped   (operator; without it tier D reads golden.json's cell means and the diagnostics are skipped)
              an unpacked copy of the HF mirror at the released tag, as scripts/hf/fetch.py leaves it under
              <bench>/_hf/<operator-repo>, with results.tar and predictions.tar extracted in place:
              data/v3/<set>.manifest.parquet, results/local/<family>_<set>.jsonl, predictions/local/preds_*/predictions.jsonl
  --rerun     what benchmarks/future_trajectory/rerun/run.sh --bench <prepared root> wrote (<work>/out): the four K-way rows run on
              the rebuilt clips and scored on the rebuilt ground truth
  --compare   recut.py compare --report output (decoded-frame fidelity, tier C pixels); optional

What it reports, per set:

  tier_a, tier_b, tier_c_bytes, encoder   copied from the prepare report (window identity, poses, clip sha256s)
  tier_c_pixels                           the compare report's summary
  tier_d                                  per K-way row: cell means of every metric, shipped vs rebuilt and the
                                          difference; the per-window |diff| distribution of minADE6/minFDE6 at each
                                          horizon with the worst window; the rebuilt summary against golden.json;
                                          best-mode changes (oracle best mode on each side's own GT; ranked-first candidate), reported not gated.
                                          Not recut_check.py's "windows with a changed base pick", which counts tier-D ledger windows
  diagnostics                             a 2x2 grid per row, every cell re-scored from float16 predictions with
                                          bench.compute_metrics so the four are comparable:
                                            shipped predictions x shipped GT   (the shipped cell, re-scored)
                                            shipped predictions x rebuilt GT   (tier B alone: what the GT drift costs)
                                            rebuilt predictions x shipped GT   (tier C alone: what the clip drift costs)
                                            rebuilt predictions x rebuilt GT   (the re-run, re-scored)
                                          The float16 re-score itself moves a cell mean by up to golden.json
                                          rescore.predictions_float16_tolerance_m (about 1-2 mm); differences below
                                          that are noise.

Exit status 0 if every input was found and tier A is exact; 1 otherwise. Nothing here is a gate: #119's recut_check.py
reads the tolerances this measures. Needs numpy and pyarrow (env/recut-venv.lock has both).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True   # a __pycache__ under upstream/ would fail the manifest check
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream"))
from bench import compute_metrics, extract_gt_xy, load_manifest  # noqa: E402
from rerun_compare import FAMILY, compare_summary, load_ledger  # noqa: E402

NOT_METRICS = ("window_idx", "elapsed_s", "base_pick_differs")
GATED = [f"{m}_{h}s" for m in ("minade6", "minfde6") for h in ("1.0", "3.0", "4.0", "5.0", "6.4")]
NAMES = {"head": "BADAS-3.0 + K-way video, camera v0", "fewshot": "BADAS-3.0 + K-way video, few-shot v0",
         "sensor": "BADAS-3.0 + K-way video, sensor v0", "history": "BADAS-3.0 + K-way video + ego history, sensor v0"}


def q(a: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "p50": float(np.quantile(a, .5)), "p90": float(np.quantile(a, .9)),
            "p99": float(np.quantile(a, .99)), "max": float(a.max()), "n_zero": int((a == 0).sum())}


def load_preds(path: Path) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                key = (r["uuid"], r.get("window_idx", 0))
                if key not in out:
                    out[key] = np.array(r["modes_xy"], dtype=np.float32).reshape(r["K"], r["T"], 2)
    return out


def gt_table(manifest: Path) -> dict:
    return {(r["uuid"], r.get("window_idx", 0)): extract_gt_xy(r) for r in load_manifest(manifest)}


def best_mode(xy: np.ndarray, gt: np.ndarray) -> int:
    T = min(xy.shape[1], gt.shape[0])
    d = np.linalg.norm(xy[:, :T].astype(np.float64) - gt[None, :T].astype(np.float64), axis=-1)
    return int(d.mean(axis=1).argmin())


def score(preds: dict, gt: dict) -> tuple[dict, dict]:
    """Per-window metrics (bench.compute_metrics) and their means, over the windows both sides hold."""
    per = {}
    for key in sorted(set(preds) & set(gt)):
        per[key] = compute_metrics(preds[key], gt[key], preds[key].shape[0])
    agg = defaultdict(list)
    for m in per.values():
        for k, v in m.items():
            agg[k].append(v)
    return per, {k: float(np.mean(v)) for k, v in agg.items()}


def mean_diffs(new: dict, old: dict) -> dict:
    keys = sorted(set(new) & set(old))
    return {k: {"shipped": old[k], "rebuilt": new[k], "diff": new[k] - old[k]} for k in keys}


def tier_d_row(row: str, set_name: str, shipped: Path, rerun: Path, golden: dict | None) -> dict:
    fam = FAMILY[row]
    out = {"row": NAMES[row], "family": fam}
    old_p = shipped / "results" / "local" / f"{fam}_{set_name}.jsonl"
    new_p = next((p for p in (rerun / "results_local" / f"{fam}_{set_name}.jsonl",
                              rerun / "results" / f"kway_{row}_{set_name}.jsonl") if p.exists()), None)
    if not old_p.exists() or new_p is None:
        out["error"] = f"missing ledger: {'shipped ' + str(old_p) if not old_p.exists() else 'rebuilt ' + str(rerun)}"
        return out
    old, new = load_ledger(old_p), load_ledger(new_p)
    common = sorted(set(old) & set(new))
    out["windows"] = {"shipped": len(old), "rebuilt": len(new), "common": len(common)}
    mets = sorted({k for w in old.values() for k, v in w.items() if isinstance(v, (int, float)) and k not in NOT_METRICS})
    out["cell_means"] = {}
    out["per_window_abs_diff"] = {}
    for m in mets:
        a = np.array([new[k][m] for k in common], dtype=np.float64)
        b = np.array([old[k][m] for k in common], dtype=np.float64)
        out["cell_means"][m] = {"shipped": float(b.mean()), "rebuilt": float(a.mean()), "diff": float(a.mean() - b.mean())}
        if m in GATED:
            d = np.abs(a - b)
            w = int(d.argmax()) if d.size else None
            out["per_window_abs_diff"][m] = {**q(d), "worst_window": f"{common[w][0]}:{common[w][1]}" if w is not None else None,
                                             "worst_shipped": float(b[w]) if w is not None else None,
                                             "worst_rebuilt": float(a[w]) if w is not None else None}
    gated = {m: out["cell_means"][m]["diff"] for m in GATED if m in out["cell_means"]}
    worst = max(gated, key=lambda k: abs(gated[k]), default=None)
    out["cell_mean_abs_diff_max"] = {"metric": worst, "value": abs(gated[worst]) if worst else None}
    out["per_window_abs_diff_max"] = max((v["max"] for v in out["per_window_abs_diff"].values() if v.get("n")), default=None)
    if "base_pick_differs" in next(iter(old.values()), {}):
        out["base_pick_differs"] = {"shipped": int(sum(old[k]["base_pick_differs"] for k in common)),
                                    "rebuilt": int(sum(new[k].get("base_pick_differs", 0) for k in common)),
                                    "changed": int(sum(old[k]["base_pick_differs"] != new[k].get("base_pick_differs") for k in common))}
    if golden is not None:
        cell = golden["models"].get(NAMES[row], {}).get("results", {}).get(set_name)
        summ = next((p for p in (rerun / "results_local" / f"{fam}_{set_name}.json",
                                 rerun / "results" / f"kway_{row}_{set_name}.json") if p.exists()), None)
        if cell and summ:
            out["summary_vs_golden"] = compare_summary(json.load(open(summ))["metrics"], cell["metrics"])
            out["summary_vs_golden"]["shipped_ledger_mean_equals_golden"] = all(
                abs(out["cell_means"][m]["shipped"] - cell["metrics"][m]) < 1e-9 for m in GATED if m in cell["metrics"])
    return out


def tier_d_row_golden(row: str, set_name: str, rerun: Path, golden: dict) -> dict:
    """tier_d_row without shipped ledgers (the public repo has none): the re-run ledger's cell means against the cell's golden.json means.
    Same shape, so recut_check.gate_d reads it. A golden mean is the shipped ledger's mean (to the 3 dp the table prints and
    beyond: golden.json stores full precision), so the deltas of recut.tier_d, which were derived against ledger means, stay valid.
    No per-window distribution and no pick changes: those need the shipped per-window ledger, and are the operator's."""
    fam = FAMILY[row]
    out = {"row": NAMES[row], "family": fam, "reference": "golden.json cell means (no shipped ledger)"}
    cell = golden["models"].get(NAMES[row], {}).get("results", {}).get(set_name)
    new_p = next((p for p in (rerun / "results_local" / f"{fam}_{set_name}.jsonl",
                              rerun / "results" / f"kway_{row}_{set_name}.jsonl") if p.exists()), None)
    if cell is None or new_p is None:
        out["error"] = f"missing: {'golden.json cell ' + NAMES[row] + ' | ' + set_name if cell is None else 'rebuilt ledger in ' + str(rerun)}"
        return out
    new = load_ledger(new_p)
    # n equals golden's n_ok or the windows differ; there is no key list to intersect with
    out["windows"] = {"shipped": cell["n_ok"], "rebuilt": len(new), "common": len(new) if len(new) == cell["n_ok"] else min(len(new), cell["n_ok"])}
    mets = sorted({k for w in new.values() for k, v in w.items() if isinstance(v, (int, float)) and k not in NOT_METRICS})
    out["cell_means"] = {}
    for m in mets:
        if m not in cell["metrics"]:
            continue
        a = float(np.mean([w[m] for w in new.values()]))
        b = float(cell["metrics"][m])
        out["cell_means"][m] = {"shipped": b, "rebuilt": a, "diff": a - b}
    gated = {m: out["cell_means"][m]["diff"] for m in GATED if m in out["cell_means"]}
    worst = max(gated, key=lambda k: abs(gated[k]), default=None)
    out["cell_mean_abs_diff_max"] = {"metric": worst, "value": abs(gated[worst]) if worst else None}
    out["per_window_abs_diff"] = {}
    out["per_window_abs_diff_max"] = None
    return out


def diagnostics_row(row: str, set_name: str, shipped: Path, rerun: Path, gt_s: dict, gt_r: dict) -> dict:
    fam = FAMILY[row]
    short = fam[:-3]   # kway_camv0_video_wp -> kway_camv0_video
    out = {"row": NAMES[row], "family": fam}
    ps_p = shipped / "predictions" / "local" / f"preds_{short}_{set_name}" / "predictions.jsonl"
    pr_p = next((p for p in (rerun / "results_local" / f"preds_{short}_{set_name}" / "predictions.jsonl",
                             rerun / "results" / f"preds_kway_{row}_{set_name}" / "predictions.jsonl") if p.exists()), None)
    if not ps_p.exists() or pr_p is None:
        out["error"] = f"missing predictions: {'shipped ' + str(ps_p) if not ps_p.exists() else 'rebuilt ' + str(rerun)}"
        return out
    ps, pr = load_preds(ps_p), load_preds(pr_p)
    common = sorted(set(ps) & set(pr) & set(gt_s) & set(gt_r))
    out["windows"] = {"shipped_predictions": len(ps), "rebuilt_predictions": len(pr), "common": len(common)}
    ps, pr = {k: ps[k] for k in common}, {k: pr[k] for k in common}
    gs, gr = {k: gt_s[k] for k in common}, {k: gt_r[k] for k in common}
    per_ss, m_ss = score(ps, gs)
    per_sr, m_sr = score(ps, gr)
    per_rs, m_rs = score(pr, gs)
    per_rr, m_rr = score(pr, gr)
    out["grid"] = {"shipped_preds_shipped_gt": m_ss, "shipped_preds_rebuilt_gt": m_sr,
                   "rebuilt_preds_shipped_gt": m_rs, "rebuilt_preds_rebuilt_gt": m_rr}
    out["tier_b_effect"] = {"what": "shipped predictions, rebuilt GT minus shipped GT: the cost of the ground-truth drift alone",
                            "cell_mean_diff": {m: m_sr[m] - m_ss[m] for m in GATED if m in m_ss},
                            "per_window_abs_diff": {m: q([abs(per_sr[k][m] - per_ss[k][m]) for k in common]) for m in ("minade6_6.4s", "minfde6_6.4s")}}
    out["tier_c_effect"] = {"what": "shipped GT, rebuilt predictions minus shipped predictions: the cost of the clip drift alone (model run on rebuilt clips)",
                            "cell_mean_diff": {m: m_rs[m] - m_ss[m] for m in GATED if m in m_ss},
                            "per_window_abs_diff": {m: q([abs(per_rs[k][m] - per_ss[k][m]) for k in common]) for m in ("minade6_6.4s", "minfde6_6.4s")}}
    out["total_effect"] = {"what": "rebuilt predictions on rebuilt GT minus shipped predictions on shipped GT, both re-scored from float16",
                           "cell_mean_diff": {m: m_rr[m] - m_ss[m] for m in GATED if m in m_ss}}
    # best-mode changes (not recut_check's base_pick_differs): the oracle best mode on each side's own GT, and whether the ranked-first candidate changed at all
    oracle = sum(best_mode(ps[k], gs[k]) != best_mode(pr[k], gr[k]) for k in common)
    rank1 = sum(not np.array_equal(ps[k][0], pr[k][0]) for k in common)
    ident = sum(np.array_equal(ps[k], pr[k]) for k in common)
    out["flips"] = {"oracle_best_mode_changed": int(oracle), "ranked_first_candidate_changed": int(rank1),
                    "predictions_bit_identical": int(ident), "n": len(common)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set")
    ap.add_argument("--rebuilt", type=Path, required=True, help="the prepared root holding <set>/ (prepare --out)")
    ap.add_argument("--shipped", type=Path, help="operator: unpacked mirror dir (data/v3, results/local, predictions/local). Without it "
                                                "(public): tier D is the re-run's cell means against golden.json's, and the diagnostics are skipped")
    ap.add_argument("--rerun", type=Path, required=True, help="rerun/run.sh's <work>/out for the rebuilt bench")
    ap.add_argument("--compare", type=Path, help="recut.py compare --report JSON")
    ap.add_argument("--hf", type=Path, help="a snapshot of the HF dataset at pins.json hf_dataset_commit; its golden.json is read")
    ap.add_argument("--golden", type=Path, help="golden.json (default: <--hf>/golden.json)")
    ap.add_argument("--rows", default="head sensor fewshot history")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    s = a.set
    rep = {"set": s, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "inputs": {
        "rebuilt": str(a.rebuilt), "shipped": str(a.shipped) if a.shipped else None, "rerun": str(a.rerun), "compare": str(a.compare) if a.compare else None}}
    problems = []

    br = a.rebuilt / s / "prepare_report.json"
    if br.exists():
        b = json.load(open(br))
        for k in ("ids", "encoder", "verify", "tier_a", "tier_b", "tier_c_bytes", "wall_s"):
            if b.get(k) is not None:
                rep[k] = b[k]
        if not (b.get("tier_a") or {}).get("exact"):
            problems.append("tier A not exact")
    else:
        problems.append(f"no prepare report {br}")
    if a.compare and a.compare.exists():
        c = json.load(open(a.compare))
        rep["tier_c_pixels"] = {"decoder": c.get("decoder"), "decoder_pin": c.get("decoder_pin"), **c.get("summary", {})}
        worst = [x for x in c.get("clips", []) if "error" not in x and x.get("psnr_min") is not None]
        worst.sort(key=lambda x: x["psnr_min"])
        rep["tier_c_pixels"]["worst_clips"] = worst[:5]
    elif a.compare:
        problems.append(f"no compare report {a.compare}")

    if a.golden is None and a.hf is not None:
        a.golden = a.hf / "golden.json"
    golden = json.load(open(a.golden)) if a.golden and a.golden.exists() else None
    rows = a.rows.split()
    if a.shipped is None:   # public: no shipped ledgers, manifests or predictions
        if golden is None:
            ap.error("without --shipped, give --hf <public snapshot> or --golden (tier D reads golden.json's cell means)")
        rep["tier_d"] = [tier_d_row_golden(r, s, a.rerun, golden) for r in rows]
        problems += [f"tier D {r['family']}: {r['error']}" for r in rep["tier_d"] if "error" in r]
        man_s = man_r = None
    else:
        man_s, man_r = a.shipped / "data" / "v3" / f"{s}.manifest.parquet", a.rebuilt / s / "manifest.parquet"
        rep["tier_d"] = [tier_d_row(r, s, a.shipped, a.rerun, golden) for r in rows]
        problems += [f"tier D {r['family']}: {r['error']}" for r in rep["tier_d"] if "error" in r]
    if man_s is None:
        rep["diagnostics_note"] = "skipped: no shipped ledgers, manifests or predictions (public path)"
    elif man_s.exists() and man_r.exists():
        gt_s, gt_r = gt_table(man_s), gt_table(man_r)
        rep["gt_windows"] = {"shipped": len(gt_s), "rebuilt": len(gt_r), "common": len(set(gt_s) & set(gt_r))}
        rep["diagnostics"] = [diagnostics_row(r, s, a.shipped, a.rerun, gt_s, gt_r) for r in rows]
        problems += [f"diagnostics {r['family']}: {r['error']}" for r in rep["diagnostics"] if "error" in r]
    else:
        problems.append(f"missing manifest: {man_s if not man_s.exists() else man_r}")

    rep["tier_d_summary"] = {
        "cell_mean_abs_diff_max_m": max((r["cell_mean_abs_diff_max"]["value"] for r in rep["tier_d"] if r.get("cell_mean_abs_diff_max", {}).get("value") is not None), default=None),
        "per_window_abs_diff_max_m": max((r["per_window_abs_diff_max"] for r in rep["tier_d"] if r.get("per_window_abs_diff_max") is not None), default=None),
        "rows_bit_identical": [r["family"] for r in rep["tier_d"] if r.get("per_window_abs_diff_max") == 0.0]}
    rep["problems"] = problems
    rep["measure_wall_s"] = round(time.time() - t0, 1)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(rep, indent=1) + "\n")

    ta, tb = rep.get("tier_a", {}), rep.get("tier_b", {})
    tier_b = (f"tier B {tb['status']}" if tb.get("status") else
              f"tier B max {tb.get('pos_max_abs_m', float('nan')):.3g} m ({tb.get('n_bit_identical')}/{tb.get('n')} bit-identical)")
    print(f"{s}: tier A {'exact' if ta.get('exact') else 'DIFFERS'} ({ta.get('n_rebuilt')}/{ta.get('n_shipped')}); {tier_b}; "
          f"clips sha256-equal {rep.get('tier_c_bytes', {}).get('n_sha256_equal')}/{rep.get('tier_c_bytes', {}).get('n')}")
    if "tier_c_pixels" in rep:
        p = rep["tier_c_pixels"]
        print(f"  tier C pixels: {p.get('clips_identical')}/{p.get('clips')} clips identical, {p.get('frames_identical')}/{p.get('frames')} frames; "
              f"min PSNR over differing clips {p.get('per_clip_min_psnr_db_over_differing_clips', {}).get('min')}")
    for r in rep["tier_d"]:
        if "error" in r:
            print(f"  tier D {r['family']}: {r['error']}")
            continue
        g = r.get("summary_vs_golden", {})
        print(f"  tier D {r['family']:26s} windows {r['windows']['common']}/{r['windows']['shipped']}  "
              f"cell-mean |diff| max {r['cell_mean_abs_diff_max']['value']:.3e} m ({r['cell_mean_abs_diff_max']['metric']})  "
              + (f"per-window |diff| max {r['per_window_abs_diff_max']:.3e} m" if r["per_window_abs_diff_max"] is not None else "per-window n/a (no shipped ledger)")
              + (f"  rebuilt summary vs golden: {g['keys_match']}/{g['keys']}" if g else ""))
    for r in rep.get("diagnostics", []):
        if "error" in r:
            print(f"  diag {r['family']}: {r['error']}")
            continue
        b6, c6 = r["tier_b_effect"]["cell_mean_diff"].get("minade6_6.4s"), r["tier_c_effect"]["cell_mean_diff"].get("minade6_6.4s")
        print(f"  diag   {r['family']:26s} minADE6@6.4s: GT drift {b6:+.3e} m, clip drift {c6:+.3e} m; "
              f"oracle best-mode changed {r['flips']['oracle_best_mode_changed']}, ranked-first candidate changed {r['flips']['ranked_first_candidate_changed']}, "
              f"predictions identical {r['flips']['predictions_bit_identical']}/{r['flips']['n']}")
    print(f"report: {a.report}" + (f"\nPROBLEMS: {'; '.join(problems)}" if problems else ""))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
