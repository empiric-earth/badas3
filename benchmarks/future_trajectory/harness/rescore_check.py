#!/usr/bin/env python3
"""Re-score every future_trajectory cell from the files golden.json cites on the HF mirror.

Two paths. The public one is the default and needs the public dataset repo (pins.json "public") plus ground truth
you prepared yourself from upstream (`python -m badas3.eval prepare <adapter> --poses-only`); the operator one (--operator) reads the private repo (pins.json
"operator") and its per-window ledgers.

PUBLIC (default). golden.json cells carry no ledger. For each public cell, re-score the shipped float16 predictions,
<snapshot>/predictions/<family>_<set>.jsonl, against the ground truth in the rebuilt manifest
<rebuilt>/<stem of the cell's hf.ids>/manifest.parquet (python -m badas3.eval prepare <adapter> --set <set> --poses-only --raw RAW
--out <rebuilt>, from the id list shipped in badas3/eval/datasets/ids/; the three external planners on gold-eval-644 name
ids/gold-eval-644.4cam.ids.parquet, which is the physicalai adapter's set gold-eval-644.4cam: <rebuilt>/gold-eval-644.4cam/)
with bench.py's compute_metrics. Pass per cell: window count equals n_ok, the predictions file matches the sha256
golden.json records, and every metric is within golden `rescore.predictions_float16_tolerance_m[row]` of the golden
mean. Cells with `public: false` are skipped and the covered count is printed (84/84 for the six sets).

    python benchmarks/future_trajectory/harness/rescore_check.py --hf <public snapshot> --rebuilt <prepare out> [--sets av2-sensor,av2-tbv]

OPERATOR (--operator). For each model row and set, read the per-window metric ledger the cell names
(`hf.ledger`, the `.jsonl` bench.py writes beside its summary, inside results.tar
or predictions.tar),
average it the way bench.py's write_summary does, and compare every metric in
the cell with golden.json at the precision the README prints (3 decimals).
Window count must equal `n_ok`.

With --predictions, also re-score the cell's float16 predictions
(`hf.predictions_in_predictions_tar`) against the ground truth in the cell's
manifest with bench.py's compute_metrics, and report the worst deviation from
golden. That is the tolerance the README states for that path; the ledger is
the path that must match exactly.

With --rerun DIR, check a re-run of the four K-way rows instead (level 2): DIR is what
benchmarks/future_trajectory/rerun/run.sh writes. Each re-run ledger is compared with the shipped
ledger the cell's hf.ledger names, every window and every metric, and each re-run
summary with the cell's metrics in golden.json, every key; both exact unless --atol is
given. In the shipped environment, on the GPU class a cell was run on, a re-run is
bit-identical (golden.json `rerun`). A cell that is not exact still matches when every
cell mean is within golden.json `rerun.tolerance` over the same windows: 1 cm or 2 % of
the cell mean, whichever is larger (one generic rule; the same environment on another GPU
generation). It is reported as WITHIN TOLERANCE, not as exact. Anything else is not a
match. Cells are the K-way cells DIR holds, or the ones --model and --sets name.

    python benchmarks/future_trajectory/harness/rescore_check.py --operator --hf <snapshot>       # six public sets, from the snapshot
    python benchmarks/future_trajectory/harness/rescore_check.py --operator --hf <snapshot> --predictions   # + float16 prediction re-score (~800 MB)
    python benchmarks/future_trajectory/harness/rescore_check.py --operator --golden golden.json --per-cell-tag   # downloads each cell at its own hf.tag
    python benchmarks/future_trajectory/harness/rescore_check.py --operator --hf-dir <unpacked copy> --golden golden.json
    python benchmarks/future_trajectory/harness/rescore_check.py --operator --hf <snapshot> --rerun kway_traj/out   # a K-way re-run, exact
    python benchmarks/future_trajectory/harness/rescore_check.py --hf <public snapshot> --rerun kway_traj/out --recut   # a re-run on a re-cut: golden.json recut tier D, from golden means

With --operator --hf <snapshot> (a snapshot_download of the private dataset at pins.operator.json's commit), golden.json is
<snapshot>/golden.json, results.tar and predictions.tar are unpacked from the snapshot into --cache, and nothing
is downloaded. Without --hf-dir and --hf, the tars a cell needs (and, with --predictions, its manifest) are
downloaded at golden.json's top-level `hf.tag` into --cache and unpacked there. Exit status 0 only if every
ledger matches. The operator path needs numpy, pyarrow, huggingface_hub and an HF token with read
access to the private dataset repo (pins.operator.json); the public path needs numpy and pyarrow only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True   # a __pycache__ under upstream/ would fail the manifest check
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream"))
from bench import compute_metrics, extract_gt_xy, load_manifest  # noqa: E402
import rerun_compare  # noqa: E402
import check_upstream  # noqa: E402
from pins_io import load_pins, operator as _operator  # noqa: E402

HARNESS = Path(__file__).resolve().parent
KNOWN_SETS = ["nuscenes", "av2-sensor", "av2-tbv", "waymo", "gold-eval-644", "chunk99-eval-100"]   # what this code can rebuild
PUBLIC_SETS = KNOWN_SETS   # the six sets of the full release; a release without some datasets lists fewer in its golden.json


def public_sets(g: dict) -> list:
    """The sets this release publishes: golden.json's `datasets` entries with public true (a dataset left out of the release
    is not there). A golden.json without a `datasets` block keeps the six."""
    ds = g.get("datasets")
    return [s for s in KNOWN_SETS if ds.get(s, {}).get("public")] if ds else list(KNOWN_SETS)
PRINTED_DP = 3
# The ledgers, manifests and tars are in the private dataset repo; a cell's hf.repo is the name it was released under.
_PINS = load_pins(HARNESS)
OPERATOR = _PINS.get("operator")   # None in the public repo: pins.operator.json is not shipped; the operator path stops with a message
PUBLIC = _PINS["public"]


def printed(v: float) -> str:
    return f"{v:.{PRINTED_DP}f}"


class Mirror:
    """Files of one HF revision, from a local unpacked copy or downloaded on demand."""

    def __init__(self, repo: str, rev: str, hf_dir: Path | None, cache: Path, snapshot: Path | None = None):
        self.repo, self.rev = repo, rev
        self.snapshot = snapshot
        self.root = hf_dir if hf_dir else cache / rev
        self.local = hf_dir is not None
        self.unpacked: set[str] = set()

    def _download(self, name: str) -> Path:
        if self.snapshot is not None:   # a snapshot is all there is: no network
            p = self.snapshot / name
            if not p.is_file():
                raise FileNotFoundError(f"{name} is not in the snapshot {self.snapshot}")
            return p
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(self.repo, name, repo_type="dataset", revision=self.rev,
                                    local_dir=str(self.root)))

    def path(self, rel: str) -> Path:
        """rel is a path inside results.tar / predictions.tar, or a repo file such as a manifest."""
        p = self.root / rel
        if p.exists() or self.local:
            return p
        tar = {"results": "results.tar", "predictions": "predictions.tar"}.get(rel.split("/", 1)[0])
        if tar is None:
            return self._download(rel)
        if tar not in self.unpacked:
            with tarfile.open(self._download(tar)) as t:
                t.extractall(self.root, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
            self.unpacked.add(tar)
        return p


def ledger_means(path: Path) -> tuple[int, dict[str, float]]:
    """Window count and per-key means, as bench.py's write_summary computes them."""
    recs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            recs[(r["uuid"], r.get("window_idx", 0))] = r
    agg: dict[str, list[float]] = defaultdict(list)
    for r in recs.values():
        for k, v in r.items():
            if isinstance(v, (int, float)) and k not in ("window_idx", "elapsed_s"):
                agg[k].append(v)
    return len(recs), {k: float(np.mean(v)) for k, v in agg.items()}


def predictions_means(pred_path: Path, manifest_path: Path, rate_hz: float = 10.0) -> tuple[int, dict[str, float]]:
    gt = {(r["uuid"], r.get("window_idx", 0)): extract_gt_xy(r) for r in load_manifest(manifest_path)}
    agg: dict[str, list[float]] = defaultdict(list)
    seen = set()
    with open(pred_path) as f:
        for line in f:
            r = json.loads(line)
            key = (r["uuid"], r.get("window_idx", 0))
            if key in seen or key not in gt:
                continue
            seen.add(key)
            xy = np.array(r["modes_xy"], dtype=np.float32).reshape(r["K"], r["T"], 2)
            for k, v in compute_metrics(xy, gt[key], r["K"], rate_hz=rate_hz).items():
                agg[k].append(v)
    return len(seen), {k: float(np.mean(v)) for k, v in agg.items()}


def compare(golden: dict, got: dict) -> tuple[list[str], float]:
    """Keys whose printed value differs, and the worst absolute deviation over golden's keys."""
    bad, worst = [], 0.0
    for k, v in golden.items():
        if k.endswith("_std"):
            continue
        if k not in got:
            bad.append(f"{k}:absent")
            continue
        worst = max(worst, abs(got[k] - v))
        if printed(got[k]) != printed(v):
            bad.append(f"{k}:{printed(got[k])}!={printed(v)}")
    return bad, worst


def compare_tol(golden: dict, got: dict, tol: float) -> tuple[list[str], float]:
    """Metrics of golden that differ from got by more than tol (metres), and the worst absolute deviation over golden's keys.
    A key the re-score does not produce (a ledger-only metric) is not compared; the caller reports how many keys were."""
    bad, worst = [], 0.0
    for k, v in golden.items():
        if k.endswith("_std") or k not in got:
            continue
        d = abs(got[k] - v)
        worst = max(worst, d)
        if d > tol + 1e-9:
            bad.append(f"{k}:{got[k]:.4f} vs {v:.4f} (|d| {d * 1000:.2f} mm)")
    return bad, worst


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def rebuilt_dir(cell: dict, set_name: str) -> str:
    """The directory of the rebuilt manifest a cell is scored against: the stem of its own ids file (`hf.ids`), which is the
    set name for the v3 windows and `<set>.4cam` for the t0-anchored cut (the physicalai adapter's set gold-eval-644.4cam,
    prepared into <out>/gold-eval-644.4cam/). Cells without `hf.ids` use the set name."""
    ids = cell.get("hf", {}).get("ids")
    return Path(ids).name.removesuffix(".ids.parquet") if ids else set_name


def check_public(a, g: dict) -> int:
    """The public path: golden.json and the predictions from the public snapshot, ground truth from the user's own rebuild."""
    if a.hf is None or a.rebuilt is None:
        print("the public path needs --hf <public snapshot> and --rebuilt <prepare --out root> (--operator for the private path)")
        return 2
    if (a.hf / "results.tar").exists():
        print(f"{a.hf} holds results.tar: that is the operator snapshot, pass --operator")
        return 2
    tol = g.get("rescore", {}).get("predictions_float16_tolerance_m", {})
    sets = (a.sets or ",".join(public_sets(g))).split(",")
    rows = a.model or list(g["models"])
    report, fails, expected = [], 0, 0
    keys_skipped = set()
    for m in rows:
        for d in sets:
            cell = g["models"][m]["results"].get(d)
            if cell is None or not cell.get("public"):
                continue   # Nexar sets: not reproducible, not in the public repo
            expected += 1
            out = {"model": m, "set": d, "n_ok": cell["n_ok"], "tolerance_m": tol.get(m)}
            try:
                hf = cell["hf"]
                pred = a.hf / hf["predictions"]
                if tol.get(m) is None:
                    raise KeyError(f"golden.json rescore has no tolerance for the row {m!r}")
                if sha256_file(pred) != hf["predictions_sha256"]:
                    raise ValueError(f"{hf['predictions']} does not match the sha256 golden.json records")
                gt_dir = rebuilt_dir(cell, d)
                man = a.rebuilt / gt_dir / "manifest.parquet"
                if not man.is_file():
                    raise FileNotFoundError(f"no rebuilt ground truth {man} (python -m badas3.eval prepare <adapter> --set {gt_dir} "
                                            f"--poses-only --raw RAW --out {a.rebuilt}; ids: {hf.get('ids', f'ids/{d}.ids.parquet')})")
                n, got = predictions_means(pred, man)
                bad, worst = compare_tol(cell["metrics"], got, tol[m])
                keys_skipped |= {k for k in cell["metrics"] if not k.endswith("_std") and k not in got}
                if n != cell["n_ok"]:
                    bad.insert(0, f"n:{n}!={cell['n_ok']}")
                out.update(n=n, worst_m=worst, bad=bad, ok=not bad)
            except Exception as e:  # missing file or a mismatch: a failed cell, not a crash
                out.update(ok=False, bad=[f"{type(e).__name__}: {e}"])   # whole message: it names the file and the fix
            fails += not out["ok"]
            report.append(out)
            line = f"{'MATCH' if out['ok'] else 'FAIL '}  {m} | {d} | n={out.get('n', '-')}"
            if "worst_m" in out:
                line += f" | worst {out['worst_m'] * 1000:.2f} mm of {tol[m] * 1000:.1f} mm"
            if not out["ok"]:
                line += "  " + "; ".join(out["bad"][:3])
            print(line, flush=True)
    if keys_skipped:
        print(f"\nnot re-scorable from predictions (ledger-only, not compared): {', '.join(sorted(keys_skipped))}")
    ok_n = expected - fails
    print(f"\n{ok_n}/{expected} public cells re-score within tolerance of golden.json from the shipped predictions "
          f"against the rebuilt ground truth (sets: {', '.join(sets)})")
    if a.json:
        a.json.write_text(json.dumps(report, indent=1))
    return 1 if fails or not expected else 0


def check_rerun(a, g: dict, mirrors: dict[str, Mirror]) -> int:
    """--rerun: the K-way cells of the re-run directory against the shipped ledgers and golden.json."""
    rows = []
    # golden `rerun.tolerance` ({"abs_m", "rel"}: 1 cm or 2 % of the cell mean); a golden without it is compared exactly
    tol = g.get("rerun", {}).get("tolerance")
    tol = tol if isinstance(tol, dict) and a.atol == 0 else None
    for m, model in g["models"].items():
        fam = model["config"].get("family")
        if fam not in rerun_compare.ROW or (a.model and m not in a.model):
            continue
        for d, cell in model["results"].items():
            new_led = rerun_compare.find(a.rerun, fam, d, ".jsonl")
            if (a.sets and d not in a.sets.split(",")) or (not a.sets and new_led is None):
                continue
            row = {"name": m, "set": d}
            try:
                if new_led is None:
                    raise FileNotFoundError(f"no {fam}_{d}.jsonl in {a.rerun}")
                rev = a.revision or g["hf"]["tag"]
                mir = mirrors.setdefault(rev, Mirror(_operator(_PINS)["hf_repo"], rev, a.hf_dir, a.cache, a.hf))
                old = mir.path(cell["hf"]["ledger"])
                if not old.exists():
                    raise FileNotFoundError(f"{cell['hf']['ledger']} not in the tars @ {rev}")
                row["ledger"] = rerun_compare.compare_ledgers(rerun_compare.load_ledger(new_led),
                                                              rerun_compare.load_ledger(old), a.atol)
                new_sum = rerun_compare.find(a.rerun, fam, d, ".json")
                new_metrics = json.load(open(new_sum))["metrics"] if new_sum else None
                row["summary"] = (rerun_compare.compare_summary(new_metrics, cell["metrics"], a.atol)
                                  if new_sum else {"keys": len(cell["metrics"]), "keys_match": 0, "bad": ["no summary"],
                                                   "max_abs_diff": float("inf"), "worst": None, "ok": False})
                led = row["ledger"]
                if tol and new_sum and not (led["ok"] and row["summary"]["ok"]) and led["windows_new"] == led["windows_common"] == led["windows"]:
                    row["tolerance"] = rerun_compare.compare_means(new_metrics, cell["metrics"], tol)   # golden.json rerun.tolerance
            except Exception as e:  # missing file or download refused: a failed cell, not a crash
                row["error"] = repr(e)[:200]
            row["exact"] = "error" not in row and row["ledger"]["ok"] and row["summary"]["ok"]
            row["ok"] = row["exact"] or ("error" not in row and row.get("tolerance", {}).get("ok", False))
            rows.append(row)
    if not rows:
        print(f"no K-way cell in {a.rerun} (expected <family>_<set>.jsonl, as rerun/run.sh writes)")
        return 1
    print(rerun_compare.table(rows))
    fails = sum(not r["ok"] for r in rows)
    exact = sum(r["exact"] for r in rows)
    print(f"\n{exact}/{len(rows)} re-run cells match the shipped ledgers and golden.json "
          f"{'exactly' if a.atol == 0 else f'within {a.atol} m'}, every window, metric and summary key")
    if len(rows) - fails - exact:
        print(f"{len(rows) - fails - exact}/{len(rows)} more match within golden.json {rerun_compare.tolerance_text(tol)}; "
              f"same windows): the K-way environment on another GPU generation")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1, default=str))
    return 1 if fails else 0


def check_recut(a, g: dict) -> int:
    """--rerun --recut: level 3. The re-run on a re-cut is gated by golden.json `recut` tier D (cell-mean |diff| <= delta per
    set and row), not by the exact level-2 rule. The whole acceptance, tiers A-D, is recut_check.py."""
    import argparse as _ap
    import recut_check
    rcb = g.get("recut")
    if not rcb:
        print("golden.json has no `recut` block")
        return 1
    sets = a.sets.split(",") if a.sets else [s for s in public_sets(g) if any(
        rerun_compare.find(a.rerun, fam, s, ".jsonl") for fam in rerun_compare.FAMILY.values())]
    ns = _ap.Namespace(rerun=[a.rerun], shipped=a.hf_dir, revision=a.revision, cache=a.cache, golden_means=not a.operator,
                       row_names=a.model or list(recut_check.ROWS.values()))
    fails = 0
    for s in sets:
        res = recut_check.tier_d_from_ledgers(ns, g, rcb, s)
        print(recut_check.render({"set": s, "tiers": {"D": res}}))
        fails += res["status"] != recut_check.PASS
    print(f"\n{len(sets) - fails}/{len(sets)} sets re-score within golden.json recut tier-D deltas")
    return 1 if fails or not sets else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--operator", action="store_true", help="the private path: ledgers from results.tar in the private repo of pins.json's "
                                                           "operator block (read access required). Without it: the public path")
    ap.add_argument("--rebuilt", type=Path, help="public path: the root `python -m badas3.eval prepare` wrote (its --out), holding <set>/manifest.parquet "
                                                 "(the ground truth rebuilt from upstream)")
    ap.add_argument("--hf", type=Path, help="a snapshot of the HF dataset at pins.json's public (default) or operator (--operator) commit; "
                                           "public: golden.json, predictions/; operator: golden.json, results.tar, "
                                           "predictions.tar, and data/<cut>/<set>.manifest.parquet for --predictions; no downloads")
    ap.add_argument("--golden", type=Path, help="golden.json (default: <--hf>/golden.json)")
    ap.add_argument("--sets", help=f"comma-separated (default: the public sets of golden.json, all of {','.join(PUBLIC_SETS)} in the full release; with --rerun, the sets the directory holds)")
    ap.add_argument("--model", action="append", help="row name as in golden.json, repeatable (default: every row)")
    ap.add_argument("--hf-dir", type=Path, help="an unpacked copy of the HF repo (results/, predictions/, data/); "
                                               "skips downloads and ignores the cells' tags")
    ap.add_argument("--revision", help="HF revision to read (default: golden.json's top-level hf.tag)")
    ap.add_argument("--per-cell-tag", action="store_true", help="read each cell at its own hf.tag instead")
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("BADAS_BENCH_ROOT", "~/badas3_bench")).expanduser() / "_rescore")
    ap.add_argument("--predictions", action="store_true", help="also re-score the float16 predictions")
    ap.add_argument("--rerun", type=Path, help="a K-way re-run directory (rerun/run.sh's <work>/out): "
                                              "check it against the shipped ledgers and golden.json, exact")
    ap.add_argument("--atol", type=float, default=0.0, help="with --rerun: allowed |diff| in metres (default 0, the level-2 rule)")
    ap.add_argument("--recut", action="store_true", help="with --rerun: the re-run is on a re-cut (level 3); gate by golden.json "
                                                         "recut.tier_d deltas instead of exact (recut_check.py has tiers A-C too)")
    ap.add_argument("--json", type=Path, help="write the per-cell report here")
    a = ap.parse_args()

    if a.golden is None and a.hf is None:
        ap.error("give --hf <snapshot> (or --golden)")
    bad = check_upstream.verify(HARNESS / "upstream")
    if bad:
        print("vendored scorer does not match upstream/MANIFEST.json: " + "; ".join(bad))
        return 1
    g = json.load(open(a.golden or a.hf / "golden.json"))
    if not a.operator:
        if g["hf"]["tag"] != PUBLIC["hf_tag"] or g["hf"]["repo"] != PUBLIC["hf_repo"]:
            print(f"golden.json is {g['hf']['repo']}@{g['hf']['tag']}, pins.json public is {PUBLIC['hf_repo']}@{PUBLIC['hf_tag']}: "
                  "not the release this checkout pins (--operator reads the private one)")
            return 1
        want = PUBLIC["files_sha256"]["golden.json"]
        if (a.hf or a.golden) is not None and sha256_file(a.golden or a.hf / "golden.json") != want:
            print(f"golden.json is not the pinned file (pins.json public files_sha256, {want[:16]})")
            return 1
        print(f"public {PUBLIC['hf_repo']}@{PUBLIC['hf_tag']} ({PUBLIC['hf_dataset_commit'][:8]}), golden.json matches pins.json")
        if a.rerun and a.recut:
            return check_recut(a, g)
        if a.rerun:
            print("--rerun without --recut compares with the shipped ledgers, which only the operator snapshot has: pass --operator, "
                  "or --recut to gate a re-run on a re-cut by golden means")
            return 2
        return check_public(a, g)
    pins = json.load(open(HARNESS / "pins.json"))["inputs"]
    if g["hf"]["tag"] != _operator(_PINS)["hf_tag"]:
        print(f"golden.json is at {g['hf']['tag']}, pins.json operator at {_operator(_PINS)['hf_tag']}: not the release this checkout pins")
        return 1
    if a.hf is not None:   # the snapshot must be the pinned files, not just the pinned tag
        for name, want in pins["files_sha256"].items():
            p = a.hf / name
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(1 << 24), b""):
                    h.update(blk)
            if h.hexdigest() != want:
                print(f"{name} in the snapshot is {h.hexdigest()[:16]}, pins.json says {want[:16]}: not the pinned release")
                return 1
        print(f"snapshot matches pins.json ({', '.join(pins['files_sha256'])}), {_operator(_PINS)['hf_tag']} @ {_operator(_PINS)['hf_dataset_commit'][:8]}")
    mirrors: dict[str, Mirror] = {}
    if a.rerun and a.recut:
        return check_recut(a, g)
    if a.rerun:
        return check_rerun(a, g, mirrors)
    sets = (a.sets or ",".join(PUBLIC_SETS)).split(",")
    rows = a.model or list(g["models"])
    report, fails = [], 0

    for m in rows:
        for d in sets:
            cell = g["models"][m]["results"].get(d)
            if cell is None:
                continue
            hf = cell["hf"]
            rev = hf["tag"] if a.per_cell_tag else (a.revision or g["hf"]["tag"])
            mir = mirrors.setdefault(rev, Mirror(_operator(_PINS)["hf_repo"], rev, a.hf_dir, a.cache, a.hf))
            out = {"model": m, "set": d, "rev": rev, "n_ok": cell["n_ok"]}
            led = hf.get("ledger")
            try:
                if not led:
                    raise FileNotFoundError("cell cites no ledger")
                p = mir.path(led)
                if not p.exists():
                    raise FileNotFoundError(f"{led} not in the tars @ {rev}")
                n, got = ledger_means(p)
                bad, worst = compare(cell["metrics"], got)
                if n != cell["n_ok"]:
                    bad.insert(0, f"n:{n}!={cell['n_ok']}")
                out.update(ledger=led, n=n, ledger_ok=not bad, ledger_worst_m=worst, ledger_bad=bad)
            except Exception as e:  # missing file or download refused: a failed cell, not a crash
                out.update(ledger=led, ledger_ok=False, ledger_bad=[repr(e)[:200]])
            fails += not out["ledger_ok"]
            if a.predictions and hf.get("predictions_in_predictions_tar"):
                try:
                    n, got = predictions_means(mir.path(hf["predictions_in_predictions_tar"]), mir.path(hf["manifest"]))
                    bad, worst = compare(cell["metrics"], got)
                    out.update(pred_n=n, pred_worst_m=worst, pred_bad_keys=len(bad))
                except Exception as e:
                    out.update(pred_error=repr(e)[:200])
            report.append(out)
            line = f"{'MATCH' if out['ledger_ok'] else 'FAIL '}  {m} | {d} | n={out.get('n', '-')} | {led}"
            if not out["ledger_ok"]:
                line += "  " + "; ".join(out["ledger_bad"][:4])
            if "pred_worst_m" in out:
                line += f"  | float16 predictions: worst {out['pred_worst_m'] * 1000:.2f} mm, {out['pred_bad_keys']} keys differ at .3f"
            print(line, flush=True)

    print(f"\n{len(report) - fails}/{len(report)} cells re-score to golden.json at {PRINTED_DP} dp from their ledgers")
    if a.json:
        a.json.write_text(json.dumps(report, indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
