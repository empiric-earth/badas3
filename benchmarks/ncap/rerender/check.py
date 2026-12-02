#!/usr/bin/env python3
"""How far a fresh CARLA render is from the shipped frame stores.

The last stage of `run.sh` (this folder), which calls it as

    check.py --repo <the tree harness/check_upstream.py --tree built> --work <run.sh --work> \
        --shipped-store <work>/shipped --fixed-commit-dir <hf>/results/fixed_commit \
        --out <work>/rerender_check.json

Two questions, one per half of the output:

* **pixels**: every frame the fresh render wrote for the sample, against the
  shipped frame at the same path. Mean absolute error on 0-255 and PSNR per
  frame, as a distribution per rig and per resolution.
* **score**: each row's sampled pairs scored at the fixed commit, exactly as
  the pinned `ncap_bench_fixed_commit.py` scores them, on the fresh ledger and
  on the shipped one. Per pair: the step picked, the crash twin's sub-score,
  the no-crash twin's false-positive flag, the pass verdict. Per row: the
  table mean with the sampled pairs' shipped rows replaced by the fresh ones,
  beside the shipped mean.

`--self-test` points the fresh side at the shipped side and fails unless every
delta is zero and every verdict agrees: the check must not report drift where
there is none.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OFFSETS = (0.5, 0.25, 0.0)
ROWS = {"badas3_3_2_0": "dashcam 75°", "badas3_3_2_0_3cam150": "dashcam 3cam150"}
CONTROL = "badas3_3_2_0"   # dumped again on the SHIPPED 75° clips
MANIFEST = Path(__file__).resolve().parents[1] / "harness/upstream/MANIFEST.json"
# comparison -> (fresh store, shipped store, frame subdirs: the model's input first, then the native frame)
STORES = {
    "dashcam 75°": ("framestore", "framestore", ("dashcam_256", "dashcam")),
    # the scored 150° pass: placed from the SHIPPED 75° record, as the shipped store was
    "dashcam 3cam150": ("dashcam_3cam150_framestore", "dashcam_3cam150_framestore", ("dashcam_3cam150",)),
    # pixels only: the whole chain again, placed from the FRESH 75° record
    "dashcam 3cam150, placed from the fresh 75° record": (
        "dashcam_3cam150_framestore_freshspawn", "dashcam_3cam150_framestore", ("dashcam_3cam150",)),
}


# stores a render must have finished, whatever else exists: the two the score reads
REQUIRED_STORES = ("framestore", "dashcam_3cam150_framestore")


def missing_renders(fresh: Path, uuids: list[str]) -> list[str]:
    """What a render that was cut short leaves out: for every sampled window, the
    ``grid.json`` the renderer commits and at least one frame of the model's input.
    The renderer skips a window it cannot finish and exits 0, so only the store
    shows it. A store that exists is held to the same rule even when optional."""
    problems = []
    for label, (store, _, subdirs) in STORES.items():
        if store not in REQUIRED_STORES and not (fresh / store).exists():
            continue
        absent = [u for u in uuids
                  if not (fresh / store / "frames" / u / "grid.json").is_file()
                  or not any((fresh / store / "frames" / u / subdirs[0]).glob("f_*.jpg"))]
        if absent:
            problems.append(f"{label}: {len(absent)} of {len(uuids)} sampled windows not rendered "
                            f"in {store}/ ({', '.join(absent[:3])}{', ...' if len(absent) > 3 else ''})")
    return problems


def frame_delta(a: np.ndarray, b: np.ndarray) -> dict:
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(d * d))
    return dict(mae=float(np.mean(np.abs(d))), max_abs=float(np.max(np.abs(d))),
                psnr=float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse)))


def dist(v: list[float]) -> dict:
    a = np.asarray(v, dtype=float)
    fin = a[np.isfinite(a)]
    q = (lambda p: float(np.percentile(fin, p))) if fin.size else (lambda p: None)
    return dict(n=int(a.size), n_inf=int(a.size - fin.size), min=q(0), p50=q(50), p90=q(90),
                p99=q(99), max=q(100), mean=float(fin.mean()) if fin.size else None)


def pixel_check(shipped: Path, fresh: Path, uuids: list[str], subdirs: tuple[str, ...]) -> dict:
    import cv2
    out = {}
    for sub in subdirs:
        rows, missing, not_shipped = [], [], []
        for u in uuids:
            fs = {f.name for f in (fresh / "frames" / u / sub).glob("f_*.jpg")}
            ss = {f.name for f in (shipped / "frames" / u / sub).glob("f_*.jpg")}
            if not ss:
                # the shipped store kept only the model's input for this window
                not_shipped.append(u)
                continue
            if fs != ss:
                missing.append(f"{u}/{sub}: {len(fs - ss)} frames only fresh, {len(ss - fs)} only shipped")
            for name in sorted(fs & ss):
                f, s = fresh / "frames" / u / sub / name, shipped / "frames" / u / sub / name
                a, b = cv2.imread(str(f)), cv2.imread(str(s))
                if a.shape != b.shape:
                    missing.append(f"{u}/{sub}/{f.name}: shape {a.shape} vs {b.shape}")
                    continue
                rows.append(dict(uuid=u, frame=name, identical=bool(np.array_equal(a, b)),
                                 **frame_delta(a, b)))
        df = pd.DataFrame(rows)
        worst = df.sort_values("mae", ascending=False).head(5) if len(df) else df
        out[sub] = dict(
            n_windows=len(uuids) - len(not_shipped), windows_not_in_shipped_store=not_shipped,
            n_frames=len(df), n_identical=int(df.identical.sum()) if len(df) else 0,
            mae=dist(df.mae.tolist() if len(df) else []),
            psnr_db=dist(df.psnr.tolist() if len(df) else []),
            max_abs=dist(df.max_abs.tolist() if len(df) else []),
            per_window_mae_max={u: float(g.mae.max()) for u, g in df.groupby("uuid")} if len(df) else {},
            worst=worst[["uuid", "frame", "mae", "psnr"]].to_dict("records"),
            problems=missing)
    return out


def spawn_check(shipped: Path, fresh: Path, uuids: list[str]) -> dict:
    """The placement each window rendered at: the one thing the 150° rig reads
    from the 75° store, and the first place a fresh render could drift."""
    moved = {}
    for u in uuids:
        a = json.loads((fresh / "frames" / u / "grid.json").read_text()).get("spawn")
        b = json.loads((shipped / "frames" / u / "grid.json").read_text()).get("spawn")
        if a is None or b is None or not np.allclose(a, b, atol=1e-6):
            moved[u] = dict(fresh=a, shipped=b)
    return dict(n=len(uuids), n_moved=len(moved), moved=moved,
                record_frame_dirs=dict(fresh=record_frame_dirs(fresh, uuids),
                                       shipped=record_frame_dirs(shipped, uuids)))


def record_frame_dirs(store: Path, uuids: list[str]) -> list[str]:
    """The frame directories each window's grid.json says it wrote: which
    renderer path made a store, as the store itself records it."""
    dirs = set()
    for u in uuids:
        g = json.loads((store / "frames" / u / "grid.json").read_text())
        paths = g.get("paths") or g.get("dash_paths") or "[]"
        paths = paths if isinstance(paths, list) else __import__("ast").literal_eval(paths)
        dirs |= {p.split("/")[0] for p in paths}
    return sorted(dirs)


def pair_verdicts(led: pd.DataFrame, plan: str, offset: float, pairs: list[str], nbs, fc) -> dict:
    """The per-pair half of the pinned ``score_plan``: the same step, the same
    band, the same flag, kept per pair instead of summed."""
    g = led[led.plan == plan]
    out = {}
    for p in pairs:
        crp = g[(g.pair == p) & (g.twin == "crash")].sort_values("commit_time")
        ncp = g[(g.pair == p) & (g.twin == "nocrash")]
        lc = float(crp.last_chance_instant_s.iloc[0])
        t, short = fc.commit_step_at(crp.commit_time.to_numpy(), lc, offset)
        steps, nsteps = crp[np.isclose(crp.commit_time, t)], ncp[np.isclose(ncp.commit_time, t)]
        if steps.empty or nsteps.empty:
            raise SystemExit(f"{plan}: pair {p} has no scored step at {t:.2f} s")
        sub = float(nbs.cell_band(steps, float(crp.ego_kph.iloc[0]), str(crp.scenario.iloc[0]))["cell_subscore"])
        fp = bool(nsteps.intervened.any())
        out[p] = dict(t=t, short=bool(short), subscore=sub, fp=fp, passed=sub == 1.0 and not fp)
    return out


def score_check(row: str, shipped_led: pd.DataFrame, fresh_led: pd.DataFrame, pairs: list[str],
                nbs, ng, fc, matched, grid, inframe) -> dict:
    plan = fc.ROWS_PLANS[row][0]
    spliced = pd.concat([shipped_led[~shipped_led.pair.isin(pairs)], fresh_led[fresh_led.pair.isin(pairs)]])
    by_offset, agree_all, n_all = {}, 0, 0
    for off in OFFSETS:
        s = pair_verdicts(shipped_led, plan, off, pairs, nbs, fc)
        f = pair_verdicts(fresh_led, plan, off, pairs, nbs, fc)
        full_s = fc.score_plan(shipped_led, plan, off, nbs, ng, matched, grid, inframe)
        full_f = fc.score_plan(spliced, plan, off, nbs, ng, matched, grid, inframe)
        diff = [dict(pair=p, shipped=s[p], fresh=f[p]) for p in pairs
                if (s[p]["passed"], s[p]["subscore"], s[p]["fp"]) != (f[p]["passed"], f[p]["subscore"], f[p]["fp"])]
        agree = sum(s[p]["passed"] == f[p]["passed"] for p in pairs)
        agree_all += agree
        n_all += len(pairs)
        by_offset[f"lc{off:g}"] = dict(
            step_moved=[p for p in pairs if not np.isclose(s[p]["t"], f[p]["t"])],
            verdict_agree=agree, n_pairs=len(pairs),
            subscore_equal=sum(s[p]["subscore"] == f[p]["subscore"] for p in pairs),
            fp_equal=sum(s[p]["fp"] == f[p]["fp"] for p in pairs),
            sample_subscore_mean=dict(shipped=float(np.mean([s[p]["subscore"] for p in pairs])),
                                      fresh=float(np.mean([f[p]["subscore"] for p in pairs]))),
            sample_pairs_passed=dict(shipped=sum(s[p]["passed"] for p in pairs),
                                     fresh=sum(f[p]["passed"] for p in pairs)),
            table_norm=dict(shipped=full_s["norm"], spliced=full_f["norm"],
                            delta=full_f["norm"] - full_s["norm"]),
            table_fp=dict(shipped=full_s["fp"], spliced=full_f["fp"]),
            disagreements=diff)
    mean_s = float(np.mean([v["table_norm"]["shipped"] for v in by_offset.values()]))
    mean_f = float(np.mean([v["table_norm"]["spliced"] for v in by_offset.values()]))
    return dict(plan=plan, verdict_agree=agree_all, n_verdicts=n_all,
                table_mean=dict(shipped=mean_s, spliced=mean_f, delta=mean_f - mean_s),
                by_offset=by_offset)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo",
                    help="the pinned upstream scorer as harness/check_upstream.py --tree lays it out")
    ap.add_argument("--work", required=True, help="run.sh work dir")
    ap.add_argument("--shipped-store", help="dir holding the shipped framestore/ and dashcam_3cam150_framestore/")
    ap.add_argument("--sample", default=str(Path(__file__).with_name("sample.json")))
    ap.add_argument("--out")
    ap.add_argument("--fixed-commit-dir",
                    help="<hf>/results/fixed_commit: the shipped side must reproduce it")
    ap.add_argument("--self-test", action="store_true",
                    help="compare the shipped side against itself; every delta must be zero")
    ap.add_argument("--render-complete", action="store_true",
                    help="only check that every sampled window was rendered into --work, then exit")
    a = ap.parse_args()

    if a.render_complete:
        problems = missing_renders(Path(a.work), json.loads(Path(a.sample).read_text())["uuids"])
        if problems:
            print("RENDER INCOMPLETE:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 1
        print("render complete: every sampled window is in every store")
        return 0
    for name in ("repo", "shipped_store", "out", "fixed_commit_dir"):
        if getattr(a, name) is None:
            ap.error(f"--{name.replace('_', '-')} is required")

    W, R, S = Path(a.repo), Path(a.work), Path(a.shipped_store)
    sys.path.insert(0, str(W / "scripts"))
    sys.path.insert(0, str(W / "src"))
    import ncap_bench_fixed_commit as fc  # noqa: E402  (the pinned scorer, vendored)
    import ncap_bench_score as nbs  # noqa: E402
    from badas_autonomy.evaluation.crash import ncap_grid as ng  # noqa: E402

    sample = json.loads(Path(a.sample).read_text())
    pairs, uuids = sample["pairs"], sample["uuids"]
    # a partial render would score fewer pairs and still print a table
    if not a.self_test:
        problems = missing_renders(R, uuids)
        if problems:
            raise SystemExit("render incomplete, nothing scored:\n  " + "\n  ".join(problems))
    grid = ng.load_grid(str(W / "docs/protocol/cafc_v12/ncap_certification_grid.csv"))
    matched, _ = ng.match_cells(ng.load_cells(str(W / "benchmarks/ncap_bench_v3/cells.json")), grid)
    rig = pd.read_csv(W / "benchmarks/ncap_bench_v3/rig_observability.csv")
    inframe = set(rig[rig.framed_frames >= rig.history_frames].pair)

    fresh_store = S if a.self_test else R
    shipped_led = {r: pd.read_json(R / "shipped/rows" / r / "score/ledger.jsonl", lines=True) for r in ROWS}
    fresh_led = shipped_led if a.self_test else {
        r: pd.read_json(R / "rows" / r / "score/ledger.jsonl", lines=True) for r in ROWS}

    out = dict(
        what="#16: a fresh CARLA render of the sampled pairs on both dashcam rigs, with the pinned "
             "renderer, against the shipped frame stores in pixels and, dumped for 3.2.0 through the "
             "HF package, in fixed-commit score",
        self_test=a.self_test, repo_commit=json.loads(MANIFEST.read_text())["upstream"]["commit"],
        sample=dict(seed=sample["seed"], per_family=sample["per_family"], n_pairs=len(pairs),
                    n_junction=sample["n_junction"], file="rerender/sample.json"),
        rigs={}, rows={})
    # Which windows the pinned 75° renderer placed somewhere other than the shipped
    # store did: every per-window number below is split on it.
    moved = set(spawn_check(S / "framestore", fresh_store / "framestore", uuids)["moved"])
    same = [u for u in uuids if u not in moved]
    for label, (fresh_dir, shipped_dir, subdirs) in STORES.items():
        if not (fresh_store / fresh_dir).exists():
            continue
        print(f"[pixels] {label}", flush=True)
        f, s = fresh_store / fresh_dir, S / shipped_dir
        out["rigs"][label] = dict(
            fresh_store=fresh_dir, shipped_store=shipped_dir, spawn=spawn_check(s, f, uuids),
            frames=pixel_check(s, f, uuids, subdirs),
            frames_same_75_placement=pixel_check(s, f, same, subdirs[:1]),
            frames_moved_75_placement=pixel_check(s, f, sorted(moved), subdirs[:1]) if moved else None)
    for row in ROWS:
        print(f"[score] {row}", flush=True)
        moved_pairs = sorted({u.rsplit("-", 1)[0] for u in moved})
        out["rows"][row] = dict(rig=ROWS[row], **score_check(
            row, shipped_led[row], fresh_led[row], pairs, nbs, ng, fc, matched, grid, inframe))
        if ROWS[row] == "dashcam 75°":
            # a pair counts as moved when either twin is; the 150° rows read the shipped placement
            out["rows"][row]["pairs_with_moved_75_placement"] = moved_pairs
            for v in out["rows"][row]["by_offset"].values():
                v["verdict_agree_same_placement"] = len(pairs) - len(moved_pairs) - sum(
                    d["pair"] not in moved_pairs and d["shipped"]["passed"] != d["fresh"]["passed"]
                    for d in v["disagreements"])
                v["n_pairs_same_placement"] = len(pairs) - len(moved_pairs)
    # The shipped side is only a baseline if it IS the published table.
    unrepro = []
    for off in OFFSETS:
        csv = pd.read_csv(Path(a.fixed_commit_dir) / f"fixed_commit_lc{off:g}.csv").set_index("row")
        for row, v in out["rows"].items():
            if not np.isclose(v["by_offset"][f"lc{off:g}"]["table_norm"]["shipped"], csv.loc[row, "norm"], rtol=0, atol=1e-12):
                unrepro.append(f"{row} lc{off:g}")
    if unrepro:
        raise SystemExit(f"shipped ledgers do not reproduce the committed fixed-commit norm: {unrepro}")
    ctrl = R / "control" / CONTROL / "score/ledger.jsonl"
    if not a.self_test and ctrl.exists():
        print(f"[score] control: {CONTROL} re-dumped on the shipped 75° clips", flush=True)
        out["control_redump_on_shipped_frames"] = dict(
            what=f"{CONTROL} dumped again on the SHIPPED 75° clips through the HF package: any delta here "
                 "is the dump (the package-path noise redump/ measures on all 356 pairs), not the render",
            row=CONTROL,
            **score_check(CONTROL, shipped_led[CONTROL], pd.read_json(ctrl, lines=True),
                          pairs, nbs, ng, fc, matched, grid, inframe))

    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {a.out}")
    if a.self_test:
        bad = [f"{r}/{s}: {v['n_identical']}/{v['n_frames']} identical"
               for r, x in out["rigs"].items() for s, v in x["frames"].items()
                  if v["n_identical"] != v["n_frames"] or v["n_frames"] == 0 or v["problems"]]
        # the model's input must be in the shipped store for every sampled window
        bad += [f"{r}/{STORES[r][2][0]}: {x['frames'][STORES[r][2][0]]['n_windows']}/{len(uuids)} windows"
                for r, x in out["rigs"].items()
                if x["frames"][STORES[r][2][0]]["n_windows"] != len(uuids)]
        bad += [f"{r}: {v['verdict_agree']}/{v['n_verdicts']} verdicts, mean delta {v['table_mean']['delta']}"
                for r, v in out["rows"].items()
                if v["verdict_agree"] != v["n_verdicts"] or v["table_mean"]["delta"] != 0]
        if bad:
            print("SELF-TEST FAILED:\n  " + "\n  ".join(bad))
            return 1
        print("self-test: zero drift reported on identical inputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
