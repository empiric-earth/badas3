#!/usr/bin/env python3
"""Acceptance check for a re-cut of the public future_trajectory v3 sets (level 3).

    python benchmarks/future_trajectory/harness/recut_check.py <rebuilt-root> [--shipped <mirror dir>] [--rerun <kway out> ...] [--json out.json]
    python benchmarks/future_trajectory/harness/recut_check.py --measure <set>.measure.json ...      # same gates, from recut_measure.py reports
    python benchmarks/future_trajectory/harness/recut_check.py --derive  <set>.measure.json ...      # print the tier-D deltas (minADE6/minFDE6, and the top-1 block) the rule gives
    python benchmarks/future_trajectory/harness/recut_check.py --measure <set>.measure.json ... --derive   # the same, with the files given to --measure

The tolerances are golden.json `recut` (the rule text is there too). Per set, four tiers:

  A  window identity   prepare_report.json tier_a.exact, and as many windows as the id list.
  B  ground truth      prepare_report.json tier_b: max abs position difference <= the set's epsilon (1e-12 m for AV2, nuScenes,
                       Waymo; 1e-4 m for the two PhysicalAI sets, float32 by recipe), and the quaternion likewise.
  C  pixels            (gold-eval-644: see below) every differing decoded frame's PSNR >= the set's floor; every clip of the set compared. The number of
                       clips that decode identically and that are sha256-equal to <set>.clips.sha256 is reported, not gated.
                       The pinned encoder and decoder must be the ones that were measured (matches_pin on Linux x86_64).
  D  scores            per K-way row, the cell mean of the shipped ledger (public repo: the cell's golden.json mean, which is the same number;
                       no ledger is shipped there, so per-window |diff| and pick changes are not reported) vs the ledger of the re-run on the rebuilt cut:
                       |diff| of minADE6 and minFDE6 at every horizon <= the cell's delta, and |diff| of the top-1 ade1 and ade1_base at
                       6.4 s <= the cell's recut.tier_d_top1 delta (reported as a second row, "<row> [top-1]"). Per-window |diff| distribution and
                       window pick changes (base_pick_differs: windows whose base pick, the best of the K modes by full-horizon ADE, differs
                       between the shipped and the re-run ledger) are reported, not gated. Not the same count as recut_measure.py's
                       oracle best-mode changes, which re-picks on each side's own GT.

  C, best_match      a set whose golden.json recut.tier_c.mode is best_match (gold-eval-644, H6: its shipped frame pick is not
                       reproducible from upstream) is gated on scripts/hf/recut_framematch.py's report instead: every clip
                       matched, max |offset| of the best-matching upstream frame <= offset_max_ms, per-clip min best-match PSNR
                       >= psnr_min_db. The same-index compare PSNR is then reported, not gated. No report: PENDING.

Inputs for the directory mode, all written by the other tools:

  <rebuilt-root>   `python -m badas3.eval prepare`'s --out: <root>/<set>/prepare_report.json. The sets checked are those with a
                   report (or --sets). A set named but not built fails.
  tier C           a `recut.py compare --report` file, read from --compare (a file, or a directory holding <set>.compare.json),
                   else <root>/<set>/compare.json, else <root>/../reports/<set>.compare.json. With --run-compare --ffmpeg
                   <pinned> --shipped-clips <shipped v3 root> (operator) the check runs `recut.py compare` itself (every clip) and
                   keeps the report at <root>/<set>/compare.json.
  tier D           --rerun <dir> ... (rerun/run.sh's <work>/out; several after one flag, and repeatable; a set's ledgers are looked up in each) and the
                   shipped ledgers: <--shipped>/results/local/<family>_<set>.jsonl. Without --shipped the results tar is
                   downloaded at golden.json's hf.tag through rescore_check.Mirror (needs huggingface_hub and a token).

A tier asked for (--tiers, default ABCD) with an input missing fails. A tolerance that is null in golden.json (the set was not
measured yet, "pending") is reported PENDING and fails unless --allow-pending is given. Exit status 0 only if every tier of every
set passes (or is PENDING under --allow-pending); 1 otherwise; 2 on a usage error.
Standard library, numpy and pyarrow, so it runs in env/recut-venv.lock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rerun_compare import FAMILY  # noqa: E402

HARNESS = Path(__file__).resolve().parent
RECUT = HARNESS.parent / "recut" / "recut.py"
REPORT = "prepare_report.json"   # what `python -m badas3.eval prepare` writes beside the set's manifest
SETS = ["nuscenes", "av2-sensor", "av2-tbv", "waymo", "gold-eval-644", "chunk99-eval-100"]
ROWS = {"head": "BADAS-3.0 + K-way video, camera v0", "fewshot": "BADAS-3.0 + K-way video, few-shot v0",
        "sensor": "BADAS-3.0 + K-way video, sensor v0", "history": "BADAS-3.0 + K-way video + ego history, sensor v0"}
CROSS_GEN = HARNESS / "cross_generation.json"   # measured top-1 cell-mean differences between GPU generations, per set and row
GATED = [f"{m}_{h}s" for m in ("minade6", "minfde6") for h in ("1.0", "3.0", "4.0", "5.0", "6.4")]
TOP1 = ["ade1_6.4s", "ade1_base_6.4s"]   # golden.json recut.tier_d_top1.metrics: the K-way pick and the base pick at 6.4 s
TOP1_TAG = " [top-1]"
PASS, FAIL, PENDING, NA = "PASS", "FAIL", "PENDING", "N/A"   # N/A: not checkable from what the public repo ships; never fails


def load(p) -> dict:
    with open(p) as f:
        return json.load(f)


def tier(status: str, text: str, **detail) -> dict:
    return {"status": status, "text": text, **detail}


# ---- the gates: plain dicts in, a verdict out (shared by the directory mode and the --measure mode) -----------------------

def gate_a(ta: dict | None) -> dict:
    if not ta:
        return tier(FAIL, "no tier_a in the report")
    n_r, n_s = ta.get("n_rebuilt"), ta.get("n_shipped")
    bad = [k for k in ("missing", "extra", "t0_mismatch", "frame_ids_mismatch", "failed") if ta.get(k)]
    ok = ta.get("exact") is True and n_r == n_s and not bad
    return tier(PASS if ok else FAIL, f"{n_r}/{n_s} windows, {'exact' if ok else 'differs: ' + (', '.join(bad) or 'not exact')}")


def gate_b(tb: dict | None, eps_pos, eps_quat) -> dict:
    if not tb:
        return tier(FAIL, "no tier_b in the report")
    if tb.get("status", "").startswith("not available"):   # an ids-only build: no shipped poses to compare with (commitments deferred)
        return tier(NA, tb["status"] + "; the rebuilt poses are what the level-1 re-score is scored against")
    if eps_pos is None or eps_quat is None:
        return tier(PENDING, "epsilon is null in golden.json recut", measured_m=tb.get("pos_max_abs_m"))
    pos, quat = tb.get("pos_max_abs_m"), tb.get("quat_max_abs")
    ok = pos is not None and quat is not None and pos <= eps_pos and quat <= eps_quat
    return tier(PASS if ok else FAIL,
                f"position max {pos:.3g} m vs {eps_pos:g} m, quaternion max {quat:.3g} vs {eps_quat:g} "
                f"({tb.get('n_bit_identical')}/{tb.get('n')} windows bit-identical)" if pos is not None and quat is not None
                else "tier_b has no pos_max_abs_m / quat_max_abs",
                pos_max_abs_m=pos, quat_max_abs=quat, epsilon_pos_m=eps_pos, epsilon_quat=eps_quat)


def pixels_from_compare(c: dict) -> dict:
    """The per-clip list is the source, not its `summary`: errored clips and the worst PSNR are recomputed here."""
    clips = c.get("clips", [])
    ok = [x for x in clips if "error" not in x]
    ps = [x["psnr_min"] for x in ok if x.get("psnr_min") is not None]
    return {"clips": len(clips), "errored": len(clips) - len(ok), "identical": sum(x["frames_identical"] == x["frames"] for x in ok),
            "frames": sum(x["frames"] for x in ok), "frames_identical": sum(x["frames_identical"] for x in ok),
            "min_psnr_db": min(ps) if ps else None, "decoder_pin": c.get("decoder_pin") or {}}


def pixels_from_measure(m: dict) -> dict | None:
    p = m.get("tier_c_pixels")
    if not p:
        return None
    lo = p.get("per_clip_min_psnr_db_over_differing_clips", {}).get("min")
    return {"clips": p.get("clips"), "errored": p.get("clips_errored", 0), "identical": p.get("clips_identical"),
            "frames": p.get("frames"), "frames_identical": p.get("frames_identical"),
            "min_psnr_db": None if lo is None or not math.isfinite(lo) else lo, "decoder_pin": p.get("decoder_pin") or {}}


def gate_c(px: dict | None, n_set: int | None, bytes_: dict | None, enc: dict | None, floor) -> dict:
    if px is None:
        return tier(FAIL, "no compare report (recut.py compare --report), see --compare / --run-compare")
    sha = (bytes_ or {}).get("n_sha256_equal")
    why = []
    if floor is None:
        return tier(PENDING, "PSNR floor is null in golden.json recut")
    if px["errored"]:
        why.append(f"{px['errored']} clips could not be compared")
    if n_set is not None and px["clips"] != n_set:
        why.append(f"compared {px['clips']} of {n_set} clips (use compare --n large)")
    for who, pin in (("encoder", enc or {}), ("decoder", px["decoder_pin"])):
        if pin.get("pinned") and not pin.get("matches_pin"):
            why.append(f"{who} is not the pinned binary")
    lo = px["min_psnr_db"]
    if lo is not None and lo < floor:
        why.append(f"under the {floor:g} dB floor")
    worst = "all frames identical" if lo is None else f"worst differing frame {lo:.2f} dB vs floor {floor:g} dB"
    return tier(FAIL if why else PASS,
                f"{px['identical']}/{px['clips']} clips and {px['frames_identical']}/{px['frames']} frames decode identical, "
                f"{sha}/{(bytes_ or {}).get('n')} clips sha256-equal; {worst}" + ("; " + "; ".join(why) if why else ""),
                clips=px["clips"], clips_identical=px["identical"], frames=px["frames"], frames_identical=px["frames_identical"],
                clips_sha256_equal=sha, min_psnr_db=lo, floor_db=floor)


def gate_c_best_match(fm: dict | None, px: dict | None, n_set: int | None, bytes_: dict | None, enc: dict | None, spec: dict | None) -> dict:
    """gold-eval-644 (H6): the shipped frames came from a cutter whose frame pick upstream does not reproduce, so tier C gates the
    best match of each shipped frame among the upstream frames (recut_framematch.py) instead of the same-index PSNR. The compare
    PSNR and the identical counts are reported."""
    if not spec:
        return tier(PENDING, "tier_c.best_match has no entry for this set in golden.json recut")
    if fm is None:
        return tier(PENDING, "no frame-match report (scripts/hf/recut_framematch.py --report), see --framematch")
    s = fm.get("summary", fm)   # the tool's report, or the summary alone (recut/measured/<set>.framediag.json)
    off, bp = s.get("abs_offset_ms", {}).get("max"), s.get("per_clip_min_best_match_psnr_db", {}).get("min")
    why = []
    if s.get("errors"):
        why.append(f"{s['errors']} clips could not be matched")
    if n_set is not None and s.get("clips") != n_set:
        why.append(f"matched {s.get('clips')} of {n_set} clips")
    if (enc or {}).get("pinned") and not (enc or {}).get("matches_pin"):
        why.append("encoder is not the pinned binary")
    if off is None or bp is None:
        why.append("report has no offset or PSNR summary")
    else:
        if off > spec["offset_max_ms"]:
            why.append(f"|offset| max {off:.1f} ms > {spec['offset_max_ms']:g} ms")
        if bp < spec["psnr_min_db"]:
            why.append(f"best-match PSNR {bp:.2f} dB < {spec['psnr_min_db']:g} dB")
    rep_ = (f"; same-index compare (reported): {px['identical']}/{px['clips']} clips identical, worst {px['min_psnr_db']:.1f} dB" if px and px["min_psnr_db"] is not None else "")
    return tier(FAIL if why else PASS,
                (f"best match: |offset| max {off:.1f} ms vs {spec['offset_max_ms']:g} ms, per-clip min PSNR {bp:.2f} dB vs {spec['psnr_min_db']:g} dB, "
                 f"{s.get('non_static_clips')}/{s.get('clips')} clips non-static" if off is not None and bp is not None else "best match: incomplete report")
                + rep_ + ("; " + "; ".join(why) if why else ""),
                abs_offset_ms_max=off, best_match_psnr_min_db=bp, offset_max_ms=spec["offset_max_ms"], psnr_min_db=spec["psnr_min_db"])


def gate_d_row(row: dict, delta, metrics: list[str] = GATED, tag: str = "") -> dict:
    """row: recut_measure.tier_d_row's shape (windows, cell_means, per_window_abs_diff, base_pick_differs) or {error}."""
    name = row.get("row")
    if "error" in row:
        return {"row": (name or "") + tag, "status": FAIL, "text": row["error"]}
    w = row["windows"]
    diffs = {m: abs(row["cell_means"][m]["diff"]) for m in metrics if m in row["cell_means"]}
    miss = [m for m in metrics if m not in diffs]
    worst = max(diffs, key=diffs.get, default=None)
    top = diffs[worst] if worst else None
    pw = max((v["max"] for v in row.get("per_window_abs_diff", {}).values() if v.get("n")), default=None)
    out = {"row": (name or "") + tag, "windows": w, "cell_mean_abs_diff_max_m": top, "metric": worst, "delta_m": delta,
           "per_window_abs_diff_max_m": pw, "per_window_abs_diff": row.get("per_window_abs_diff"),
           "base_pick_differs": row.get("base_pick_differs")}
    why = []
    if not (w["shipped"] == w["rebuilt"] == w["common"]):
        why.append(f"windows differ (shipped {w['shipped']}, rebuilt {w['rebuilt']}, common {w['common']})")
    if miss:
        why.append(f"no cell mean for {', '.join(miss)}")
    if delta is None:
        out.update(status=PENDING, text=f"delta is null in golden.json recut; measured {top:.3g} m ({worst})" if top is not None else "delta is null")
        if why:
            out.update(status=FAIL, text="; ".join(why))
        return out
    if top is not None and top > delta:
        why.append(f"{worst} cell mean moved {top:.3g} m > delta {delta:g} m")
    out.update(status=FAIL if why else PASS,
               text=(f"cell-mean |diff| max {top * 1000:.2f} mm ({worst}) vs delta {delta * 1000:g} mm; per-window max "
                     f"{'n/a' if pw is None else format(pw, '.3g') + ' m'}; windows with a changed base pick {row['base_pick_differs']['changed'] if row.get('base_pick_differs') else 'n/a'}"
                     if top is not None else "no gated metric") + ("; " + "; ".join(why) if why else ""))
    return out


def gate_d(rows: list[dict], deltas: dict, top1: dict | None = None) -> dict:
    """Every row against its minADE6/minFDE6 delta and, when golden.json has recut.tier_d_top1 (top1 = its delta_m[set]), against its
    top-1 delta on ade1 and ade1_base at 6.4 s, reported as a second row named '<row> [top-1]'."""
    res = [gate_d_row(r, deltas.get(r.get("row"))) for r in rows]
    if top1 is not None:
        res += [gate_d_row(r, top1.get(r.get("row")), TOP1, TOP1_TAG) for r in rows]
    if not res:
        return tier(FAIL, "no K-way row to check")
    st = FAIL if any(r["status"] == FAIL for r in res) else PENDING if any(r["status"] == PENDING for r in res) else PASS
    return {"status": st, "text": f"{sum(r['status'] == PASS for r in res)}/{len(res)} rows within delta", "rows": res}


# ---- tier D from ledgers ---------------------------------------------------------------------------------------------------

def tier_d_rows(set_name: str, shipped: Path | None, reruns: list[Path], names: list[str], golden: dict | None = None) -> list[dict]:
    """shipped: the unpacked operator mirror (cell means from its ledgers); None: golden's cell means (the public repo has no ledgers)."""
    from recut_measure import tier_d_row, tier_d_row_golden  # numpy + pyarrow (bench)
    inv = {v: k for k, v in ROWS.items()}
    out = []
    for n in names:
        r = inv[n]
        for d in reruns:
            row = tier_d_row(r, set_name, shipped, d, None) if shipped is not None else tier_d_row_golden(r, set_name, d, golden)
            if "error" not in row:
                break
        out.append(row)
    return out


def shipped_dir(args, golden: dict, set_name: str) -> Path:
    if args.shipped:
        return args.shipped
    from pins_io import operator
    from rescore_check import _PINS, Mirror
    cell = next(c for m in golden["rerun"]["rows"] if (c := golden["models"][m]["results"].get(set_name)))
    mir = Mirror(operator(_PINS)["hf_repo"], args.revision or golden["hf"]["tag"], None, args.cache)
    mir.path(cell["hf"]["ledger"])
    return mir.root


# ---- the two front ends -----------------------------------------------------------------------------------------------------

def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_compare(a, root: Path, s: str) -> Path | None:
    cands = []
    if a.compare:
        cands += [a.compare / f"{s}.compare.json"] if a.compare.is_dir() else [a.compare]
    cands += [root / s / "compare.json", root.parent / "reports" / f"{s}.compare.json"]
    return next((p for p in cands if p.is_file()), None)


def framematch_candidates(a, s: str, *beside: Path) -> list[Path]:
    """Where the frame-match report may be: --framematch first, then <set>.framematch.json and the shipped <set>.framediag.json summary in each directory given."""
    cands = []
    if a.framematch:
        cands += [a.framematch / f"{s}.framematch.json"] if a.framematch.is_dir() else [a.framematch]
    for d in beside:
        cands += [d / f"{s}.framematch.json", d / f"{s}.framediag.json"]
    return cands


def find_framematch(a, root: Path, s: str) -> Path | None:
    cands = framematch_candidates(a, s, root.parent / "reports")
    cands.insert(len(cands) - 2, root / s / "framematch.json")
    return next((p for p in cands if p.is_file()), None)


def run_compare(a, root: Path, s: str) -> Path:
    out = root / s / "compare.json"
    cmd = [sys.executable, str(RECUT), "compare", s,
           "--shipped", str(a.shipped_clips / s), "--rebuilt", str(root / s), "--n", "1000000",
           "--report", str(out)] + (["--ffmpeg", a.ffmpeg] if a.ffmpeg else [])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return out


def check_dir(a, g: dict, rc: dict, s: str) -> dict:
    root = a.root
    res = {"set": s, "tiers": {}}
    brp = root / s / REPORT
    if not brp.is_file():
        res["tiers"] = {t: tier(FAIL, f"no {brp}") for t in a.tiers}
        return res
    b = load(brp)
    if a.shipped and (mp := a.shipped / "data" / "v3" / f"{s}.manifest.parquet").is_file():
        got, want = sha256_of(mp), (b.get("ids") or {}).get("sha256")
        res["shipped_manifest_sha256_equal"] = got == want
        if got != want:
            res["tiers"]["A"] = tier(FAIL, "the set was prepared against a different id list than the shipped manifest --shipped holds")
    if "A" in a.tiers and "A" not in res["tiers"]:
        res["tiers"]["A"] = gate_a(b.get("tier_a"))
    if "B" in a.tiers:
        res["tiers"]["B"] = gate_b(b.get("tier_b"), rc["tier_b"]["epsilon_pos_m"].get(s), rc["tier_b"]["epsilon_quat"].get(s))
    if "C" in a.tiers:
        mode = rc["tier_c"].get("mode", {}).get(s, "psnr")
        if mode == "best_match":
            cp = find_compare(a, root, s)
            fp = find_framematch(a, root, s)
            res["tiers"]["C"] = gate_c_best_match(load(fp) if fp else None, pixels_from_compare(load(cp)) if cp else None,
                                                  b.get("tier_c_bytes", {}).get("n"), b.get("tier_c_bytes"), b.get("encoder"),
                                                  rc["tier_c"].get("best_match", {}).get(s))
        else:
            cp = run_compare(a, root, s) if a.run_compare else find_compare(a, root, s)
            px = pixels_from_compare(load(cp)) if cp else None
            res["tiers"]["C"] = gate_c(px, b.get("tier_c_bytes", {}).get("n"), b.get("tier_c_bytes"), b.get("encoder"),
                                       rc["tier_c"]["psnr_floor_db"].get(s))
    if "D" in a.tiers:
        res["tiers"]["D"] = tier_d_from_ledgers(a, g, rc, s)
    return res


def tier_d_from_ledgers(a, g: dict, rc: dict, s: str) -> dict:
    if not a.rerun:
        return tier(FAIL, "no --rerun directory")
    try:
        names = [n for n in ROWS.values() if s in g["models"].get(n, {}).get("results", {}) and n in a.row_names]
        golden_means = getattr(a, "golden_means", False) or (a.shipped is None and not any(
            "ledger" in c.get("hf", {}) for m in names if (c := g["models"][m]["results"].get(s))))
        rows = tier_d_rows(s, None if golden_means else shipped_dir(a, g, s), a.rerun, names, g)
    except Exception as e:  # a missing mirror or download refusal is a failed tier, not a crash
        return tier(FAIL, f"tier D inputs: {repr(e)[:200]}")
    top1, notes = cross_generation_top1(s, top1_deltas(rc, s), getattr(a, "gpu", None))
    res = gate_d(rows, rc["tier_d"]["delta_m"].get(s, {}), top1)
    for r in res.get("rows", []):
        base = r.get("row", "")[: -len(TOP1_TAG)] if r.get("row", "").endswith(TOP1_TAG) else None
        if base in notes:
            r["cross_generation"] = notes[base]
            r["text"] = r.get("text", "") + "; " + notes[base]
    return res


def gpu_name(explicit: str | None = None) -> str | None:
    """The GPU the re-run used: --gpu, else the first visible device as nvidia-smi names it (None when there is none)."""
    if explicit:
        return explicit
    import os
    try:
        names = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                               timeout=30).stdout.strip().splitlines()
    except Exception:
        return None
    if not names:
        return None
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return names[int(vis)].strip() if vis.isdigit() and int(vis) < len(names) else names[0].strip()


def gpu_class(name: str | None) -> str | None:
    n = (name or "").upper()
    return "B200" if "B200" in n else "A100" if "A100" in n else (n or None)


def cross_generation_top1(s: str, top1: dict | None, gpu: str | None, cg: dict | None = None) -> tuple[dict | None, dict]:
    """golden.json's top-1 deltas for set s, widened for a re-run on another GPU class than the cell's machine of record to the
    cross-generation delta measured for that pair of classes (cross_generation.json: same clips, same K-way environment, the same
    headroom-2 rule golden.json states). On the machine of record nothing changes. Returns (deltas, {row: note})."""
    if top1 is None or not gpu:
        return top1, {}
    cg = cg if cg is not None else (load(CROSS_GEN) if CROSS_GEN.is_file() else {})
    here, out, notes = gpu_class(gpu), dict(top1), {}
    for row, rec in cg.get("of_record", {}).get(s, {}).items():
        d = cg.get("top1_delta_m", {}).get(s, {}).get(row)
        if d is None or gpu_class(rec) == here or {here, gpu_class(rec)} != set(cg.get("classes", [])):
            continue
        out[row] = max(out.get(row) or 0.0, d)
        notes[row] = (f"cross-generation: run on {here}, cell of record on {gpu_class(rec)}; top-1 delta {out[row] * 1000:g} mm "
                      f"(cross_generation.json, measured {here} vs {gpu_class(rec)})")
    return out, notes


def top1_deltas(rc: dict, s: str) -> dict | None:
    t = rc.get("tier_d_top1")
    return None if t is None else t["delta_m"].get(s, {})


def check_measure(a, rc: dict, path: Path) -> dict:
    m = load(path)
    s = m["set"]
    res = {"set": s, "from": str(path), "tiers": {}}
    if "A" in a.tiers:
        res["tiers"]["A"] = gate_a(m.get("tier_a"))
    if "B" in a.tiers:
        res["tiers"]["B"] = gate_b(m.get("tier_b"), rc["tier_b"]["epsilon_pos_m"].get(s), rc["tier_b"]["epsilon_quat"].get(s))
    if "C" in a.tiers:
        if rc["tier_c"].get("mode", {}).get(s, "psnr") == "best_match":
            fp = next((c for c in framematch_candidates(a, s, path.parent) if c.is_file()), None)
            res["tiers"]["C"] = gate_c_best_match(load(fp) if fp else None, pixels_from_measure(m),
                                                  (m.get("tier_c_bytes") or {}).get("n"), m.get("tier_c_bytes"), m.get("encoder"),
                                                  rc["tier_c"].get("best_match", {}).get(s))
        else:
            res["tiers"]["C"] = gate_c(pixels_from_measure(m), (m.get("tier_c_bytes") or {}).get("n"), m.get("tier_c_bytes"),
                                       m.get("encoder"), rc["tier_c"]["psnr_floor_db"].get(s))
    if "D" in a.tiers:
        rows = [r for r in m.get("tier_d", []) if r.get("row") in a.row_names]
        res["tiers"]["D"] = gate_d(rows, rc["tier_d"]["delta_m"].get(s, {}), top1_deltas(rc, s))
    return res


def derive(a, rc: dict) -> int:
    """The tier-D rule applied to measure reports: ceil(headroom x max cell-mean |diff|) to the rounding step, at least the floor."""
    out = {}
    for key, metrics in (("tier_d", GATED), ("tier_d_top1", rc["tier_d_top1"]["metrics"] if "tier_d_top1" in rc else TOP1)):
        d = rc["tier_d"] if key == "tier_d" else rc.get(key, rc["tier_d"])
        res = {}
        for p in a.measure:
            m = load(p)
            rows = {}
            for r in m["tier_d"]:
                top = max(abs(r["cell_means"][k]["diff"]) for k in metrics if k in r["cell_means"])
                step = d["round_up_to_m"]
                rows[r["row"]] = round(max(d["min_delta_m"], math.ceil(d["headroom"] * top / step - 1e-9) * step), 6)
            res[m["set"]] = rows
        out[key] = res
    print(json.dumps(out, indent=1))
    return 0


def render(res: dict) -> str:
    lines = [res["set"]]
    for t in "ABCD":
        v = res["tiers"].get(t)
        if v is None:
            continue
        lines.append(f"  {t}  {v['status']:7s} {v['text']}")
        for r in v.get("rows", []):
            lines.append(f"       {r['status']:7s} {r['row']}: {r['text']}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="*", type=Path, help="prepared root: <root>/<set>/prepare_report.json; with --derive and no --measure, the "
                                                       "<set>.measure.json files")
    ap.add_argument("--shipped", type=Path, help="unpacked HF mirror (data/v3, results/local); default: download results.tar")
    ap.add_argument("--rerun", type=Path, nargs="+", action="extend", help="one or more K-way re-run directories (<work>/out); repeatable")
    ap.add_argument("--compare", type=Path, help="recut.py compare --report file, or a directory of <set>.compare.json")
    ap.add_argument("--run-compare", action="store_true", help="run recut.py compare on every clip instead of reading a report")
    ap.add_argument("--shipped-clips", type=Path, help="with --run-compare: the shipped v3 root (operator)")
    ap.add_argument("--ffmpeg", help="with --run-compare: the pinned binary (default $IMAGEIO_FFMPEG_EXE)")
    ap.add_argument("--framematch", type=Path, help="recut_framematch.py report (or a directory of <set>.framematch.json) for the "
                                                    "sets whose golden.json recut.tier_c.mode is best_match (gold-eval-644)")
    ap.add_argument("--measure", type=Path, nargs="+", help="gate recut_measure.py reports instead of a directory")
    ap.add_argument("--derive", action="store_true", help="print the tier-D deltas the golden.json rule gives, from the measure files given as positionals or to --measure")
    ap.add_argument("--sets", help=f"comma-separated (default: the sets with a build report; all of {','.join(SETS)} if none)")
    ap.add_argument("--tiers", default="ABCD")
    ap.add_argument("--rows", default=" ".join(ROWS), help="tier-D rows (head sensor fewshot history)")
    ap.add_argument("--golden-means", action="store_true", help="tier D against golden.json's cell means instead of the shipped ledgers "
                                                                "(automatic without --shipped when golden.json's cells cite no ledger, as in the public repo)")
    ap.add_argument("--allow-pending", action="store_true", help="a null tolerance is reported, not failed")
    ap.add_argument("--hf", type=Path, help="a snapshot of the HF dataset at pins.json hf_dataset_commit; its golden.json is read")
    ap.add_argument("--golden", type=Path, help="golden.json (default: <--hf>/golden.json)")
    ap.add_argument("--revision", help="HF revision for the shipped ledgers (default golden.json hf.tag)")
    ap.add_argument("--cache", type=Path, default=Path("~/badas3_bench/_rescore").expanduser())
    ap.add_argument("--gpu", help="the GPU the re-run used (default: nvidia-smi's name of the first visible device); a run on another "
                                  "GPU class than a cell's machine of record is gated on the measured cross-generation top-1 delta")
    ap.add_argument("--json", type=Path, help="write the full report here")
    a = ap.parse_args()
    a.tiers = a.tiers.upper()
    a.row_names = [ROWS[r] for r in a.rows.split()]
    a.gpu = gpu_name(a.gpu) if "D" in a.tiers else None
    if a.golden is None:
        if a.hf is None:
            ap.error("give --hf <snapshot> (or --golden)")
        a.golden = a.hf / "golden.json"
    g = load(a.golden)
    rc = g.get("recut")
    if not rc:
        print(f"{a.golden} has no `recut` block", file=sys.stderr)
        return 2
    if a.derive and not a.measure and a.root and all(str(p).endswith(".measure.json") for p in a.root):
        a.measure, a.root = a.root, []
    if len(a.root) > 1:
        ap.error("unrecognized arguments: " + " ".join(map(str, a.root[1:])))
    a.root = a.root[0] if a.root else None
    if a.derive:
        if not a.measure:
            ap.error("--derive needs measure files: --derive <set>.measure.json ... or --measure <set>.measure.json ... --derive")
        return derive(a, rc)
    if a.measure:
        results = [check_measure(a, rc, p) for p in a.measure]
    elif a.root:
        if a.run_compare and not a.shipped_clips:
            ap.error("--run-compare needs --shipped-clips")
        a.root = a.root.expanduser()
        sets = a.sets.split(",") if a.sets else [s for s in SETS if (a.root / s / REPORT).is_file()] or SETS
        results = [check_dir(a, g, rc, s) for s in sets]
    else:
        ap.error("give <rebuilt-root> or --measure")
    for r in results:
        print(render(r))
    sts = [v["status"] for r in results for v in r["tiers"].values()]
    fails, pend = sts.count(FAIL), sts.count(PENDING)
    ok = not fails and (not pend or a.allow_pending)
    print(f"\n{'PASS' if ok else 'FAIL'}: {len(results)} sets, {len(sts)} tier checks, {fails} failed, {pend} pending"
          f"{' (allowed)' if pend and a.allow_pending else ''}")
    if a.json:
        a.json.write_text(json.dumps({"ok": ok, "golden": str(a.golden), "sets": results}, indent=1, default=str) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
