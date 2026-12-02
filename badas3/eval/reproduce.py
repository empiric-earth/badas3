"""`reproduce`: from the official download to a PASS / FAIL table against the published numbers, one arm at a time.

    python -m badas3.eval reproduce --list
    python -m badas3.eval reproduce trajectory --raw RAW --work WORK --level rescore [--set av2-sensor] [--dry-run]
    python -m badas3.eval reproduce risk       --raw RAW --work WORK --level rerun --set dad_sliding
    python -m badas3.eval reproduce ncap       --work WORK --level rescore --bench-python <crashbench venv>/bin/python

An arm is one benchmark table of results/ (`results/<arm>.json`, generated from the pinned golden by results/build.py).
`reproduce` chains, per set of the arm:

    fetch     python -m badas3.eval fetch <adapter> --raw RAW/<adapter> --set S         (official source -> RAW)
    verify    python -m badas3.eval verify <adapter> ...                                 (every file against its pins)
    prepare   python -m badas3.eval prepare <adapter> ... --out WORK/prepared            (the BADAS format)
    run       rescore: our published predictions, scored against the GT you prepared (CPU, no weights)
              rerun:   the model on the clips you prepared (one GPU)
    score     the arm's metric on the outputs
    compare   each reproduced number against results/<arm>.json, within the arm's documented tolerance

and prints one table (set, row, metric, published, reproduced, tolerance, PASS / FAIL / KNOWN-ND / REPORTED / SKIPPED), also written to
WORK/reproduce/<arm>.<level>.json. Every step is an ordinary command of this CLI or of the arm's harness under
benchmarks/; `--dry-run` prints them without running anything (no network, no GPU) and is the plan a user can run by
hand. Steps whose output already exists are not skipped: fetch is idempotent, prepare overwrites its set.

No tolerance is a free choice. Each is the arm's official gate (trajectory rerun: golden.json `recut` tier A and the
per-cell tier-D deltas, through benchmarks/future_trajectory/harness/recut_check.py; golden.json `rerun.tolerance`,
1 cm or 2 % of a cell mean, whichever is larger, is the rule for the same clips on another GPU generation) or derived from a measured,
documented run-to-run spread with the trajectory rule (2 x the largest measured |diff|, rounded up to the stored
precision); `TOLERANCE_PROVENANCE` names the measurement. A published number known not to be bit-reproducible (the
BADAS 2 s and 15 s ego-pose cells, docs/EVALUATION.md section 7) is reported with its delta as KNOWN-ND, neither PASS nor FAIL;
the exit status is 0 when no row FAILs.

`--level rescore` needs no GPU and no model weights: the published predictions (trajectory: the predictions files of
the public bench repo; ncap, dca: the shipped plans and ledgers) are scored against ground truth prepared from the
official data (trajectory: `prepare --poses-only`), or re-derived byte for byte (ncap, dca). `--level rerun` runs the
model (`nexar-ai/badas-3.0` at the revision the arm pins) on the clips prepared from the official data. The clips of
nuscenes, av2-sensor, av2-tbv and waymo are prepared lens-matched (`prepare --lens-match 0.60`, the published cut from
v1.20-cvpr on).

Adding an arm is one `Arm(...)` entry in ARMS: its sets (adapter, adapter set), a step builder per level, a compare
function and the tolerance text the docs quote. The ego-pose and speed arms rescore from our per-window outputs in
results/predictions/ego (the runs kept per-window errors for ego pose, so that level re-aggregates; speed v0 is scored
against the GT you prepare), and rerun the BADAS rows.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

CHECKOUT = Path(__file__).resolve().parents[2]       # results/ and benchmarks/ live in the checkout, not the wheel
RESULTS = CHECKOUT / "results"
LEVELS = ("rescore", "rerun")
MODEL = "nexar-ai/badas-3.0"
# the Hub tag of the weights every published BADAS row ran, with their sha256 (checked by the run before loading)
WEIGHTS_REVISION = "3.10.0"
WEIGHTS_SHA256 = "ef0e12517cbea460e644e8aa6153f52923306b1cc7651fc74ed5551688c011c7"


@dataclass
class Ctx:
    """Everything a step builder needs; paths are absolute."""
    raw: Path
    work: Path
    level: str
    python: str = sys.executable
    bench_python: Optional[str] = None     # the scorer env of ncap / dca (numpy, pandas, scipy, shapely)
    ffmpeg: Optional[str] = field(default_factory=lambda: os.environ.get("IMAGEIO_FFMPEG_EXE"))
    model: str = MODEL
    revision: str = WEIGHTS_REVISION
    device: str = "cuda:0"
    predictions: Optional[Path] = None     # risk rescore: a user store instead of results/predictions/risk

    @property
    def prepared(self) -> Path:
        return self.work / "prepared"

    def out(self, arm: str) -> Path:
        return self.work / "reproduce" / arm

    def hf(self, bench: str) -> Path:
        return self.work / "hf" / bench


@dataclass
class Step:
    name: str                      # fetch, verify, prepare, run, score, compare
    argv: List[str]
    set_name: str = ""
    gpu: bool = False
    note: str = ""
    returncode: Optional[int] = None
    skipped: bool = False
    adapter: str = ""              # the dataset adapter a fetch/verify/prepare step of data_steps runs; "" otherwise

    def line(self) -> str:
        return " ".join(shlex.quote(str(a)) for a in self.argv)


@dataclass
class Row:
    set_name: str
    row: str
    metric: str
    published: object
    reproduced: object
    tolerance: str
    ok: Optional[bool]             # None: known non-deterministic, the delta is reported, not gated
    skipped: bool = False          # its producing step was skipped (--skip): reported, never a failure
    label: str = ""                # overrides the None label (REPORTED: no measured spread to gate on)


@dataclass
class Arm:
    name: str
    title: str
    results: Optional[str]                              # results/<file>, the published numbers
    sets: Dict[str, Tuple[str, str]]                    # published set -> (adapter, adapter set)
    steps: Dict[str, Callable[[Ctx, List[str]], List[Step]]] = field(default_factory=dict)
    compare: Optional[Callable[[Ctx, List[str], List[Step]], List[Row]]] = None
    tolerance: Dict[str, str] = field(default_factory=dict)
    status: str = "ready"                               # ready | hook
    note: str = ""

    def published(self) -> dict:
        return json.loads((RESULTS / self.results).read_text()) if self.results and (RESULTS / self.results).is_file() else {}


def _m(*args) -> List[str]:
    return ["{python}", "-m", "badas3.eval", *map(str, args)]


NO_ENCODER = ("nexar_collision", "dad", "dota", "dada", "ncap", "dca")   # adapters whose prepare writes no video
# the narrow-lens window sets: their published clips are lens-matched (golden.json `cuts`, v1.20-cvpr on; docs/EVALUATION.md)
LENS_MATCHED_SETS = ("nuscenes", "av2-sensor", "av2-tbv", "waymo")
LENS_MATCH = "0.60"                                                       # focal / width of the training camera


def data_steps(ctx: Ctx, adapter: str, aset: str, poses_only: bool = False, fetch_opts: Sequence[str] = (),
               extra_prepare: Sequence[str] = ()) -> List[Step]:
    """fetch, verify, prepare of one adapter set into WORK/prepared/<set>/. When clips are prepared, the four narrow-lens
    window sets are lens-matched (`--lens-match 0.60`), whichever arm asks: the arms share WORK/prepared/<set>/."""
    raw = ctx.raw / adapter
    po = ["--poses-only"] if poses_only else []
    prep = _m("prepare", adapter, "--raw", raw, "--set", aset, "--out", ctx.prepared, *po, *extra_prepare)
    if not poses_only and ctx.ffmpeg and adapter not in NO_ENCODER:
        prep += ["--ffmpeg", ctx.ffmpeg]
    if not poses_only and aset in LENS_MATCHED_SETS:
        prep += ["--lens-match", LENS_MATCH]
    return [Step("fetch", _m("fetch", adapter, "--raw", raw, "--set", aset, *po, *fetch_opts), aset, adapter=adapter),
            Step("verify", _m("verify", adapter, "--raw", raw, "--set", aset, *po), aset, adapter=adapter),
            Step("prepare", prep, aset, adapter=adapter)]


from .._cudnn import clean_env  # noqa: E402  (the steps run without a system cuDNN on LD_LIBRARY_PATH)


def is_snapshot(step: Step) -> bool:
    """A fetch of our published snapshot (golden.json, predictions, ledgers) into WORK/hf, not of a dataset into RAW."""
    return step.name == "fetch" and step.argv[2:3] == ["badas3.bench.fetch"]


def sha256(path: Path) -> Optional[str]:
    if not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def golden_identity(arm: Arm, snapshot: Path) -> Row:
    """The snapshot's golden.json is the one results/<arm>.json was extracted from (same sha256)."""
    want = arm.published().get("source", {}).get("golden_sha256")
    got = sha256(Path(snapshot) / "golden.json")
    return Row("*", "golden.json", "sha256", (want or "")[:16], (got or "missing")[:16], "exact", bool(want) and got == want)


def verdict_rows(steps: List[Step], names: Sequence[str], what: str) -> List[Row]:
    """One row per harness step whose exit status is the verdict (byte comparisons the harness makes itself)."""
    out = []
    for s in steps:
        if s.name in names:
            rc = s.returncode
            out.append(Row(s.set_name or "*", what, s.note or s.name, "exit 0",
                           "not run" if rc is None else f"exit {rc}", "exact", rc == 0))
    return out


def num_row(set_name: str, row: str, metric: str, published, reproduced, tol: float, digits: int = 4) -> Row:
    if published is None and reproduced is None:     # undefined in both (e.g. mTTA of a row that never alerts): a match
        return Row(set_name, row, metric, None, None, "undefined in both", True)
    ok = published is not None and reproduced is not None and abs(float(reproduced) - float(published)) <= tol + 1e-12
    r = None if reproduced is None else round(float(reproduced), digits)
    return Row(set_name, row, metric, published, r, f"+-{tol:g}", ok)


def rel_row(set_name: str, row: str, metric: str, published, reproduced, rel_tol: float, digits: int = 4) -> Row:
    """|reproduced / published - 1| <= rel_tol."""
    ok = (published not in (None, 0) and reproduced is not None
          and abs(float(reproduced) / float(published) - 1.0) <= rel_tol + 1e-12)
    r = None if reproduced is None else round(float(reproduced), digits)
    return Row(set_name, row, metric, published, r, f"+-{100 * rel_tol:g} %", ok)


# Sanity bound on KNOWN-ND ego-pose ATE medians: the largest legitimate move measured is 5.8 % (2 s, av2-sensor few-shot)
# and 3.9 % (15 s, nvidia-native few-shot), EVALUATION.md section 7; a gross error is far outside it (the stale npz
# reader gave 28.69 for 16.53 on waymo-long). Beyond 10 % a KNOWN-ND row FAILs.
EGO_ND_SANITY = 0.10


def known_nd_row(set_name: str, row: str, metric: str, published, reproduced, why: str, digits: int = 4,
                 sanity: Optional[float] = None) -> Row:
    """A published number known not to be bit-reproducible: the delta is reported, never PASS. FAIL when missing, or
    when `sanity` is set and the relative delta exceeds it (a gross error, not run-to-run drift)."""
    if reproduced is None or published is None:
        return Row(set_name, row, metric, published, None, why, False)
    d = float(reproduced) - float(published)
    rel = f", {100 * d / float(published):+.2f} %" if float(published) else ""
    shown = f"{round(float(reproduced), digits)} (delta {d:+.{digits}f}{rel})"
    if sanity is not None and float(published) and abs(d / float(published)) > sanity:
        return Row(set_name, row, metric, published, shown, f"{why}; beyond the {100 * sanity:g} % sanity bound", False)
    return Row(set_name, row, metric, published, shown, why, None)


def status(r: Row) -> str:
    return "SKIPPED" if r.skipped else (r.label or "KNOWN-ND") if r.ok is None else "PASS" if r.ok else "FAIL"


def is_failure(r: Row) -> bool:
    return r.ok is False and not r.skipped


def mark_skipped(rows: List[Row], steps: List[Step]) -> List[Row]:
    """A row whose run or score step (its set's, or a step for every set) did not execute in this invocation, skipped
    with --skip or never reached, is SKIPPED: whatever its file on disk holds came from an earlier run, so it is never
    credited, whether it would PASS or FAIL."""
    for r in rows:
        mine = [s for s in steps if s.name in ("run", "score") and s.set_name in (r.set_name, "", "*")]
        if any(s.returncode is None for s in mine):
            r.skipped = True
    return rows


def reported_row(set_name: str, row: str, metric: str, published, reproduced, why: str, digits: int = 2) -> Row:
    """A published number with no measured run-to-run spread: shown with its absolute and relative delta, REPORTED."""
    if reproduced is None or published is None:
        return Row(set_name, row, metric, published, None, why, False)
    d = float(reproduced) - float(published)
    rel = f", {100 * d / float(published):+.1f} %" if float(published) else ""
    return Row(set_name, row, metric, published, f"{round(float(reproduced), digits)} (delta {d:+.{digits}f}{rel})", why, None,
               label="REPORTED")


# ============================================================================ trajectory
TRAJ_SETS = {"nuscenes": ("nuscenes", "nuscenes"), "av2-sensor": ("av2", "av2-sensor"), "av2-tbv": ("av2", "av2-tbv"),
             "waymo": ("waymo", "waymo"), "gold-eval-644": ("physicalai", "gold-eval-644"),
             "chunk99-eval-100": ("physicalai", "chunk99-eval-100")}
# the four K-way rows a re-run reproduces: (published row, run flags)
TRAJ_ROWS = (("BADAS-3.0 + K-way video, camera v0", ["--speed-source", "head"]),
             ("BADAS-3.0 + K-way video, few-shot v0", ["--speed-source", "fewshot"]),
             ("BADAS-3.0 + K-way video, sensor v0", ["--speed-source", "sensor"]),
             ("BADAS-3.0 + K-way video + ego history, sensor v0", ["--speed-source", "sensor", "--past-pose"]))
TRAJ_ROW_KEY = {"BADAS-3.0 + K-way video, camera v0": "head", "BADAS-3.0 + K-way video, few-shot v0": "fewshot",
                "BADAS-3.0 + K-way video, sensor v0": "sensor", "BADAS-3.0 + K-way video + ego history, sensor v0": "history"}
RECUT_CHECK = "benchmarks/future_trajectory/harness/recut_check.py"


def traj_steps(ctx: Ctx, sets: List[str]) -> List[Step]:
    rescore = ctx.level == "rescore"
    steps = []
    for s in sets:
        ad, aset = TRAJ_SETS[s]
        steps += data_steps(ctx, ad, aset, poses_only=rescore)
        if s == "gold-eval-644" and rescore:      # the external planners' t0-anchored windows (poses only)
            steps += data_steps(ctx, ad, "gold-eval-644.4cam", poses_only=True)[1:]
    out = ctx.out("trajectory")
    if rescore:
        hf = ctx.hf("trajectory")
        steps += [Step("fetch", ["{python}", "-m", "badas3.bench.fetch", "trajectory", "--meta-only", "--local-dir", hf],
                       note="our published predictions and golden.json"),
                  Step("score", ["{python}", "benchmarks/future_trajectory/harness/rescore_check.py", "--hf", hf,
                                 "--rebuilt", ctx.prepared, "--sets", ",".join(sets), "--json", out / "rescore_check.json"],
                       note="rescore_check")]
        return steps
    hf = ctx.hf("trajectory")
    steps.append(Step("fetch", ["{python}", "-m", "badas3.bench.fetch", "trajectory", "--meta-only", "--local-dir", hf],
                      note="golden.json: the cell means and the recut tolerances"))
    for s in sets:
        for row, flags in TRAJ_ROWS:
            # results/kway_<row>_<set>.json(l): the ledger name recut_check.py's tier D looks up in a --rerun directory
            steps.append(Step("run", _m("run", "--task", "trajectory", "--model", ctx.model, "--revision", ctx.revision,
                                        "--set", s, "--root", ctx.prepared, *flags, "--dtype", "bf16", "--device", ctx.device,
                                        "--out", out / "rerun" / "results" / f"kway_{TRAJ_ROW_KEY[row]}_{s}.json"),
                              s, gpu=True, note=row))
    steps.append(Step("score", ["{python}", RECUT_CHECK, ctx.prepared, "--hf", hf, "--tiers", "AD", "--golden-means",
                                "--rerun", out / "rerun", "--sets", ",".join(sets), "--json", out / "recut_check.json"],
                      note="recut_check (golden.json recut: tier A, tier-D deltas per cell)"))
    return steps


def traj_compare(ctx: Ctx, sets: List[str], steps: List[Step]) -> List[Row]:
    arm = ARMS["trajectory"]
    pub = arm.published().get("models", {})
    out = ctx.out("trajectory")
    if ctx.level == "rescore":
        rows = [golden_identity(arm, ctx.hf("trajectory"))]
        rep = out / "rescore_check.json"
        cells = json.loads(rep.read_text()) if rep.is_file() else []
        for c in cells:
            rows.append(Row(c.get("set", "?"), c.get("model", "?"), "all metrics, float16 predictions",
                            f"n {c.get('n_ok')}", "-" if c.get("worst_m") is None else f"worst {c['worst_m'] * 1000:.2f} mm",
                            f"+-{(c.get('tolerance_m') or 0) * 1000:.1f} mm", bool(c.get("ok"))))
        return rows or verdict_rows(steps, ("score",), "rescore_check")
    rows = [golden_identity(arm, ctx.hf("trajectory"))]
    rep = out / "recut_check.json"
    if not rep.is_file():
        return rows + verdict_rows(steps, ("score",), "recut_check")
    for res in json.loads(rep.read_text()).get("sets", []):
        s = res.get("set", "?")
        ta = res.get("tiers", {}).get("A")
        if ta:
            rows.append(Row(s, "window identity", "tier A", "exact", ta.get("status"), "exact", ta.get("status") == "PASS"))
        td = res.get("tiers", {}).get("D", {})
        for d in td.get("rows") or [{"row": "tier D", "status": td.get("status"), "text": td.get("text")}]:
            top, delta = d.get("cell_mean_abs_diff_max_m"), d.get("delta_m")
            pub_v = pub.get(d.get("row", "").replace(" [top-1]", ""), {}).get(s, {}).get("metrics", {}).get(d.get("metric") or "")
            rows.append(Row(s, d.get("row", "?"), f"max cell-mean |diff| ({d.get('metric') or '-'})",
                            pub_v if pub_v is not None else "-", "-" if top is None else f"{top:.4f}",
                            "pending" if delta is None else f"<= {delta:g} m (recut tier D)", d.get("status") == "PASS"))
    return rows


# ============================================================================ collision risk
RISK_SETS = {"kaggle_single_window": ("nexar_collision", "kaggle_test"), "kaggle_sliding": ("nexar_collision", "kaggle_test"),
             "dad_sliding": ("dad", "dad_test"), "dota_sliding": ("dota", "dota_test"), "dada2000_sliding": ("dada", "dada_test")}
RISK_METRICS = {"kaggle": ("auc_roc", "ap", "mean_ap"), "testset": ("auc_roc", "ap", "mtta")}
# rescore: the stored precision of the cells (4 decimals; mTTA 2); rerun: bf16 run-to-run noise (tasks/risk.py table)
# rerun: the gate-B run of 2026-10-29 (tasks/risk.py docstring table: fetch -> prepare -> run on one A100, bf16, the five
# sets against golden) moved AUC by at most 0.0003, AP 0.0005, mAP@TTA 0.0004 (kaggle_sliding) and mTTA 0.02 s
# (dad_sliding); per-window |dp| median 0.0008, p95 0.015. Tolerance = 2 x that maximum (the recut rule's headroom),
# at the stored precision. rescore: half a unit of the stored precision (4 decimals; mTTA 2).
RISK_GATE_B_MAX = {"auc_roc": 0.0003, "ap": 0.0005, "mean_ap": 0.0004, "mtta": 0.02}
HEADROOM = 2
RISK_TOL = {"rescore": {"auc_roc": 5e-5, "ap": 5e-5, "mean_ap": 5e-5, "mtta": 0.005},
            "rerun": {k: round(HEADROOM * v, 4) for k, v in RISK_GATE_B_MAX.items()}}
RISK_ROW = "BADAS-3.0"


def risk_steps(ctx: Ctx, sets: List[str]) -> List[Step]:
    steps, done = [], set()
    out = ctx.out("risk")
    for s in sets:
        ad, aset = RISK_SETS[s]
        if ctx.level == "rescore" and not ctx.predictions:
            pass                                               # labels: ids/risk (ours) or solution.csv below; no videos
        elif aset not in done:
            steps += data_steps(ctx, ad, aset)
            done.add(aset)
        lab = []
        if ctx.level == "rescore" and not ctx.predictions and s.startswith("kaggle"):
            sol = ctx.raw / "nexar_collision" / "solution.csv"
            if "solution" not in done:                          # the dataset's own public labels, at the pinned revision
                steps.append(Step("fetch", ["{python}", "-c", "from badas3.eval.datasets.nexar_collision import HF_REPO, "
                                            "HF_REVISION; from huggingface_hub import hf_hub_download as d; import sys; "
                                            "d(HF_REPO, 'solution.csv', repo_type='dataset', revision=HF_REVISION, "
                                            "local_dir=sys.argv[1])", ctx.raw / "nexar_collision"], s,
                                  note="solution.csv only (no videos)"))
                done.add("solution")
            lab = ["--solution", sol]
        if ctx.level == "rescore" and ctx.predictions:          # a user store: {model: {set: ...}}, the BADAS row
            steps.append(Step("score", _m("risk", "score", "--set", s, "--predictions", ctx.predictions, "--store-key",
                                          RISK_ROW, "--data", ctx.prepared, "--out", out / f"{s}.cell.json"), s,
                              note="published predictions -> cell"))
        elif ctx.level == "rescore":                           # default: every published row, from results/predictions/risk
            for f in risk_bundle_files(s):
                steps.append(Step("score", _m("risk", "score", "--set", s, "--predictions", RISK_BUNDLE / f["file"],
                                              *lab, "--out", out / f"{_risk_cell(f)}"), s,
                                  note=f"{f['model']}: published predictions -> cell"))
        else:
            steps.append(Step("run", _m("risk", "run", "--set", s, "--data", ctx.prepared, "--out", out / s,
                                        "--device", ctx.device), s, gpu=True, note="model -> predictions -> cell"))
    return steps


RISK_BUNDLE = RESULTS / "predictions" / "risk"   # our published predictions: one .jsonl.gz per (model row, public set)


def risk_bundle_files(set_name: str) -> List[dict]:
    """The bundle's files for one set, from its manifest (file, model, set, sha256, the golden values it reproduces)."""
    m = json.loads((RISK_BUNDLE / "manifest.json").read_text())
    return [f for f in m["files"] if f["set"] == set_name]


def _risk_cell(f: dict) -> str:
    return f["file"].replace(".jsonl.gz", ".cell.json")


def risk_compare(ctx: Ctx, sets: List[str], steps: List[Step]) -> List[Row]:
    pub = ARMS["risk"].published().get("models", {}).get(RISK_ROW, {})
    out = ctx.out("risk")
    rows = []
    if ctx.level == "rescore" and not ctx.predictions:    # every published row against the values its file reproduces
        for s in sets:
            for f in risk_bundle_files(s):
                c = out / _risk_cell(f)
                got = json.loads(c.read_text())["metrics"] if c.is_file() else {}
                want = f["reproduces"]["OVERALL"]
                for k in RISK_METRICS["kaggle" if s.startswith("kaggle") else "testset"]:
                    if k in want:
                        rows.append(num_row(s, f["model"], k, want.get(k), got.get(k), RISK_TOL[ctx.level][k]))
        return rows
    for s in sets:
        f = out / f"{s}.cell.json" if ctx.level == "rescore" else out / s / "cell.json"
        got = json.loads(f.read_text())["metrics"] if f.is_file() else {}
        want = pub.get(s, {}).get("metrics", {})
        for k in RISK_METRICS["kaggle" if s.startswith("kaggle") else "testset"]:
            rows.append(num_row(s, RISK_ROW, k, want.get(k), got.get(k), RISK_TOL[ctx.level][k]))
    return rows


# ============================================================================ ncap, dca (the arms' own harnesses)
def _bench(ctx: Ctx) -> str:
    return ctx.bench_python or "{bench_python}"


def ncap_steps(ctx: Ctx, sets: List[str]) -> List[Step]:
    hf, work = ctx.hf("ncap"), ctx.out("ncap")
    if ctx.level == "rescore":
        return [Step("fetch", ["{python}", "-m", "badas3.bench.fetch", "ncap", "--meta-only", "--local-dir", hf],
                     note="the shipped ledgers and golden.json"),
                Step("score", ["bash", "benchmarks/ncap/harness/rederive.sh", "--hf", hf, "--python", _bench(ctx),
                               "--work", work / "rederive"], note="rederive.sh (fixed-commit CSVs, byte for byte)")]
    return [Step("fetch", ["{python}", "-m", "badas3.bench.fetch", "ncap", "--meta-only", "--local-dir", hf],
                 note="the stage and the shipped rows"),
            Step("run", ["bash", "benchmarks/ncap/redump/run.sh", "--hf", hf, "--work", work / "redump", "--gpu-python",
                         "{python}", "--cb-python", _bench(ctx), "--strict"], gpu=True,
                 note="redump/run.sh (both rows, against envelope.json)")]


def dca_steps(ctx: Ctx, sets: List[str]) -> List[Step]:
    hf, work = ctx.hf("dca"), ctx.out("dca")
    if ctx.level == "rescore":
        return [Step("fetch", ["{python}", "-m", "badas3.bench.fetch", "dca", "--meta-only", "--local-dir", hf],
                     note="the shipped plans, tracks and golden.json"),
                Step("score", ["bash", "benchmarks/dca/harness/rederive.sh", "--hf", hf, "--python", _bench(ctx),
                               "--work", work / "rederive", "--kaggle", ctx.raw / "dca" / "nexar_collision_prediction"],
                     note="rederive.sh (five result files and the twins' four, byte for byte)")]
    # the published rows (56 and 32 of 100) come from the public Kaggle clips + our metadata layer
    # (benchmarks/dca/public/README.md); the hosted-NRE redump (54 / 32, the golden) is operator-only. The twins
    # (benchmarks/dca/twins/) are cut from the same Kaggle clips; the pairs pair the two dumps and the shipped plans.
    return data_steps(ctx, "dca", "dca") + data_steps(ctx, "dca", "dca_twins") + [
        Step("run", _m("run", "--task", "dca", "--model", ctx.model, "--revision", ctx.revision, "--root",
                       ctx.prepared / "dca", "--out", work / "run", "--cb-python", _bench(ctx), "--device", ctx.device),
             "dca", gpu=True, note="dump (fp16), score, row"),
        Step("run", _m("run", "--task", "dca", "--model", ctx.model, "--revision", ctx.revision, "--root",
                       ctx.prepared / "dca_twins", "--out", work / "run_twins", "--stages", "dump", "--device", ctx.device),
             "dca_twins", gpu=True, note="dump (fp16) of the twins"),
        Step("fetch", ["{python}", "-m", "badas3.bench.fetch", "dca", "--meta-only", "--local-dir", hf],
             note="the tracks, the external rows' plans and the twin selection"),
        Step("score", [_bench(ctx), "benchmarks/dca/twins/score_pairs.py", "--hf", hf, "--badas-incidents",
                       work / "run" / "plans", "--badas-twins", work / "run_twins" / "plans", "--out", work / "pairs"],
             "dca_twins", note="score_pairs.py (every row on its incidents and twins)")]


DCA_ROWS = {"BADAS-3.0 + K-way video, camera v0": "badas3 3.2.0", "BADAS-3.0 video, camera v0": "exp002"}


def dca_compare(ctx: Ctx, sets: List[str], steps: List[Step]) -> List[Row]:
    if ctx.level == "rescore":
        return scenario_compare("dca")(ctx, sets, steps)
    pub = ARMS["dca"].published().get("models", {})
    f = ctx.out("dca") / "run" / "row.json"
    got = json.loads(f.read_text())["rows"] if f.is_file() else {}
    rows = [num_row("dca", row, "passes / 100", pub.get(row, {}).get("passes"), got.get(key, {}).get("passes"), 0, 0)
            for row, key in DCA_ROWS.items()]
    f = ctx.out("dca") / "pairs" / "summary.json"
    pairs = json.loads(f.read_text())["rows"] if f.is_file() else {}
    for row, key in DCA_TWIN_KEYS.items():
        for metric in ("incident_pass_drivable", "twin_fp_rate", "pair_pass"):
            rows.append(num_row("dca_twins", row, metric, pub.get(row, {}).get(metric),
                                pairs.get(key, {}).get(metric), 0, 4))
    return rows


DCA_TWIN_KEYS = {"BADAS-3.0 + K-way video, camera v0": "badas3_320", "BADAS-3.0 video, camera v0": "exp002"}


def scenario_compare(name: str) -> Callable:
    def compare(ctx: Ctx, sets: List[str], steps: List[Step]) -> List[Row]:
        arm = ARMS[name]
        rows = [golden_identity(arm, ctx.hf(name))]
        what = "rederive (byte for byte)" if ctx.level == "rescore" else "redump (plans and verdicts)"
        return rows + verdict_rows(steps, ("score", "run"), what)
    return compare


# ============================================================================ ego pose, speed v0
SRC = {"head": "badas:camera", "sensor": "badas:oracle", "fewshot": "badas:fewshot"}
LONG_RUNS = [("stitcher", "head", "badas:stitcher"), ("stitcher", "sensor", "badas:stitcher_oracle"),
             ("stitcher", "fewshot", "badas:stitcher_fewshot"), ("chain", "head", "badas:camera"),
             ("chain", "sensor", "badas:oracle"), ("chain", "fewshot", "badas:fewshot")]
EXACT = 5e-7                              # results/ stores 6 decimals
EGO_ATE = [(al, q) for al in ("none", "se3", "sim3") for q in ("median", "mean", "p90")]
SPEED_METRICS = ("mae_mps", "median_ae_mps", "rmse_mps", "bias_mps", "median_rel_err", "within_10pct", "within_20pct",
                 "pearson_r")
SPEED_REL = ("mae_mps", "rmse_mps")                     # means: gated at rerun
SPEED_ORDER = ("median_ae_mps", "median_rel_err", "within_10pct", "within_20pct")   # order statistics: KNOWN-ND at rerun


def _published_by_method(arm: str) -> dict:
    """method -> (display row, {set: cell}) from results/<arm>.json."""
    return {v["method"]: (k, v["results"]) for k, v in ARMS[arm].published().get("models", {}).items()}


def _model_args(ctx: Ctx) -> List[str]:
    return ["--model", ctx.model, "--revision", ctx.revision, "--dtype", "bf16", "--device", ctx.device]


def _ego_data(ctx: Ctx, sets_map: dict, s: str, poses_only: bool) -> List[Step]:
    ad, aset = sets_map[s]
    po = poses_only and ad not in ("kitti", "physicalai")      # KITTI drives and the native clips carry the frame timing
    return data_steps(ctx, ad, aset, poses_only=po)


def ego2s_steps(ctx: Ctx, sets: List[str]) -> List[Step]:
    out = ctx.out("ego_pose_2s")
    if ctx.level == "rescore":
        return [Step("score", _m("score", "ego_pose", "--benchmark", "ego_pose_2s",
                                 "--out", out / "rescore.json"), note="results/predictions/ego, re-aggregated")]
    steps = []
    for s in sets:
        steps += _ego_data(ctx, EGO_2S_SETS, s, poses_only=False)
        for src in SRC:
            steps.append(Step("run", _m("run", "--task", "ego_pose_2s", "--set", EGO_2S_SETS[s][1], "--dataset-label", s,
                                        "--root", ctx.prepared, "--speed-source", src, *_model_args(ctx),
                                        "--out", out / f"{s}.{src}.json"), s, gpu=True))
    return steps


def ego2s_compare(ctx: Ctx, sets: List[str], steps: List[Step]) -> List[Row]:
    pub, out, rows = _published_by_method("ego_pose_2s"), ctx.out("ego_pose_2s"), []
    if ctx.level == "rescore":
        f = out / "rescore.json"
        got = json.loads(f.read_text()) if f.is_file() else {}
        for method, (disp, res) in pub.items():
            for s in sets:
                if s not in res:
                    continue
                c = got.get(f"{s}/{method}", {})
                for al, q in EGO_ATE:
                    rows.append(num_row(s, disp, f"ate_{al}_{q}", res[s]["ate_m"][al][q], c.get(f"ate_{al}", {}).get(q), EXACT, 6))
        return rows
    for s in sets:
        for src, method in SRC.items():
            disp, res = pub[method]
            f = out / f"{s}.{src}.json"
            c = json.loads(f.read_text()).get(f"{s}/{method}", {}) if f.is_file() else {}
            for al in ("none", "se3", "sim3"):
                rows.append(known_nd_row(s, disp, f"ate_{al}_median", res.get(s, {}).get("ate_m", {}).get(al, {}).get("median"),
                                         c.get(f"ate_{al}", {}).get("median"), EGO_2S_RERUN, sanity=EGO_ND_SANITY))
    return rows


def speed_steps(ctx: Ctx, sets: List[str]) -> List[Step]:
    out, steps = ctx.out("ego_speed_v0"), []
    for s in sets:
        steps += _ego_data(ctx, EGO_2S_SETS, s, poses_only=ctx.level == "rescore")
        aset = EGO_2S_SETS[s][1]
        if ctx.level == "rescore":
            steps.append(Step("score", _m("score", "speed", "--set", s, "--root", ctx.prepared / aset, "--out",
                                          out / f"{s}.rescore.json"), s,
                              note="our published v0 predictions against the GT you prepared"))
        else:
            steps.append(Step("run", _m("run", "--task", "speed", "--set", aset, "--dataset-label", s, "--root", ctx.prepared,
                                        *_model_args(ctx), "--out", out / f"{s}.json"), s, gpu=True))
    return steps


def speed_compare(ctx: Ctx, sets: List[str], steps: List[Step]) -> List[Row]:
    pub, out, rows = _published_by_method("ego_speed_v0"), ctx.out("ego_speed_v0"), []
    for s in sets:
        f = out / (f"{s}.rescore.json" if ctx.level == "rescore" else f"{s}.json")
        got = json.loads(f.read_text()) if f.is_file() else {}
        for method, (disp, res) in pub.items():
            if s not in res or (ctx.level == "rerun" and not method.startswith("badas")):
                continue
            c = got.get(f"{s}/{method}", {})
            for k in (SPEED_METRICS if ctx.level == "rescore" else SPEED_REL + SPEED_ORDER):
                if k not in res[s]:
                    continue
                rows.append(num_row(s, disp, k, res[s][k], c.get(k), EXACT, 6) if ctx.level == "rescore"
                            else known_nd_row(s, disp, k, res[s][k], c.get(k), SPEED_ORDER_RERUN) if k in SPEED_ORDER
                            else rel_row(s, disp, k, res[s][k], c.get(k), EGO_REL_TOL))
    return rows


def long_steps(ctx: Ctx, sets: List[str]) -> List[Step]:
    out = ctx.out("ego_pose_full_video")
    if ctx.level == "rescore":
        return [Step("score", _m("score", "ego_pose", "--benchmark", "ego_pose_full_video", "--out", out / "rescore.json"),
                     note="results/predictions/ego, re-aggregated")]
    steps = []
    for s in sets:
        steps += _ego_data(ctx, EGO_LONG_SETS, s, poses_only=False)
        aset = EGO_LONG_SETS[s][1]
        suffix = ["--ego-suffix", "_pose.npz"] if s == "waymo-long" else []
        for asm, src, _ in LONG_RUNS:
            steps.append(Step("run", _m("run", "--task", "ego_pose_long", "--set", aset, "--dataset-label", s, "--root",
                                        ctx.prepared, "--source", "clips", "--clip-glob", ctx.prepared / aset / "*.mp4",
                                        *suffix, "--assembly", asm, "--speed-source", src, *_model_args(ctx),
                                        "--out", out / f"{s}.{asm}.{src}.json"), s, gpu=True))
    return steps


def long_compare(ctx: Ctx, sets: List[str], steps: List[Step]) -> List[Row]:
    pub, out, rows = _published_by_method("ego_pose_full_video"), ctx.out("ego_pose_full_video"), []
    if ctx.level == "rescore":
        f = out / "rescore.json"
        got = json.loads(f.read_text()) if f.is_file() else {}
        for method, (disp, res) in pub.items():
            for s in sets:
                if s in res:
                    c = got.get(f"{s}/{method}", {})
                    for al, q in EGO_ATE:
                        rows.append(num_row(s, disp, f"ate_{al}_{q}", res[s]["ate_m"][al][q], c.get(f"ate_{al}", {}).get(q), EXACT, 6))
        return rows
    for s in sets:
        for asm, src, method in LONG_RUNS:
            disp, res = pub[method]
            f = out / f"{s}.{asm}.{src}.json"
            c = json.loads(f.read_text()).get(f"{s}/{method}", {}) if f.is_file() else {}
            for al in ("none", "se3", "sim3"):
                rows.append(known_nd_row(s, disp, f"ate_{al}_median", res.get(s, {}).get("ate_m", {}).get(al, {}).get("median"),
                                         c.get(f"ate_{al}", {}).get("median"), EGO_15S_RERUN, sanity=EGO_ND_SANITY))
    return rows


# ============================================================================ KITTI full drives
# The six published rows (results/kitti_full.json, from the ego_pose_full_video golden's protocol): means over drives 01-10
# of the devkit t_rel and ATE. No per-drive predictions were saved, so there is no rescore level; the rerun is the six
# commands (docs/EVALUATION.md, KITTI full drives). There is no measured run-to-run spread to gate on, so every row is
# REPORTED with its delta, not PASS / FAIL; the C2 row's drive 02 is flagged when its handedness pick is a near-tie.
# The two few-shot rows run with a fixed factor: the value the reference harness obtained once from the first ten
# windows of drive 00 (a drive that is not scored) and used as a constant from then on. Nothing is fitted on whole drives.
KITTI_SPEED_FACTOR = "1.077"
KITTI_RUNS = [("rate_fusion", "head", None, "badas:stitcher"), ("rate_fusion", "sensor", None, "badas:stitcher_oracle"),
              ("rate_fusion", "fewshot", KITTI_SPEED_FACTOR, "badas:stitcher_fewshot"), ("chain", "head", None, "badas:camera"),
              ("chain", "sensor", None, "badas:oracle"), ("fusion", "fewshot", KITTI_SPEED_FACTOR, "badas:fewshot")]
KITTI_REPORTED = "REPORTED: no measured run-to-run spread for KITTI full drives; delta shown, not gated"
KITTI_TIE = 0.01                         # mirror images whose mean position errors are within 1 %: the pick can flip


def kitti_steps(ctx: Ctx, sets: List[str]) -> List[Step]:
    if ctx.level == "rescore":
        return [Step("note", ["true"], "kitti-full", note="no per-drive predictions were saved: KITTI full drives have no "
                                                          "rescore level (use --level rerun)")]
    out = ctx.out("kitti_full")
    steps = data_steps(ctx, "kitti", "kitti-full")
    for asm, src, k, method in KITTI_RUNS:
        kk = ["--speed-factor", k] if k else []
        steps.append(Step("run", _m("run", "--task", "kitti_full", "--set", "kitti-full", "--root", ctx.prepared,
                                    "--assembly", asm, "--speed-source", src, *kk, *_model_args(ctx),
                                    "--out", out / f"{method.replace(':', '_')}.json"), "kitti-full", gpu=True))
    return steps


def kitti_tie(poses_dir: Path, gt_dir: Path, seq: str) -> Optional[float]:
    """Relative gap between the mean position errors of a drive's written poses and their lateral mirror."""
    import numpy as np
    p, g = Path(poses_dir) / f"{seq}.txt", Path(gt_dir) / f"{seq}.txt"
    if not (p.is_file() and g.is_file()):
        return None
    kp = np.loadtxt(p).reshape(-1, 3, 4)[:, :, 3]; gt = np.loadtxt(g).reshape(-1, 3, 4)[:, :, 3]
    n = min(len(kp), len(gt)); m = kp[:n].copy(); m[:, 0] *= -1
    a, b = np.linalg.norm(kp[:n] - gt[:n], axis=1).mean(), np.linalg.norm(m - gt[:n], axis=1).mean()
    return abs(a - b) / max(a, b)


def kitti_compare(ctx: Ctx, sets: List[str], steps: List[Step]) -> List[Row]:
    if ctx.level == "rescore":
        return [Row("kitti-full", "*", "rescore", "n/a", "n/a", "no per-drive predictions were saved", None, label="N/A")]
    pub = {v["method"]: (k, v) for k, v in ARMS["kitti_full"].published().get("models", {}).items()}
    out, rows = ctx.out("kitti_full"), []
    for asm, src, k, method in KITTI_RUNS:
        disp, want = pub[method]
        f = out / f"{method.replace(':', '_')}.json"
        got = json.loads(f.read_text()) if f.is_file() else {}
        mean = got.get("mean", {})
        rows.append(reported_row("kitti-full", disp, "t_rel_pct", want["t_rel_pct"], mean.get("t_rel_pct"), KITTI_REPORTED))
        rows.append(reported_row("kitti-full", disp, "ate_m", want["ate_m"], mean.get("ate_m"), KITTI_REPORTED, 1))
        for seq, cell in (got.get("sequences") or {}).items():
            tie = kitti_tie(got.get("poses_dir", ""), ctx.prepared / "kitti-full" / "dataset" / "poses", seq)
            if tie is not None and tie < KITTI_TIE:
                rows.append(Row("kitti-full", disp, f"handedness, drive {seq}", "-", f"mirror images within {100 * tie:.1f} %: t_rel {cell['t_rel_pct']:.2f}",
                                "the sign pick of this drive can flip (docs/EVALUATION.md)", None, label="TIE"))
    return rows


# ego rerun (docs/EVALUATION.md section 7, measured 2026-10-29/30): the BADAS 2 s ego-pose cells are not bit-reproducible
# (per-window ATE a median 1.4 to 2.6 % off, max 0.30 m, also between two runs of the original harness), so they are
# reported KNOWN-ND with their delta (known_nd_row); the speed v0 cells reproduce to 0.1 to 0.3 %, gated at 2 x 0.3 %
# relative (rel_row). The 15 s cells (medians of per-segment ATE) drift the same way as the 2 s ones: joined segment by
# segment, per-segment ATE is a median 0.1 to 4 % off per row on all three sets, almost no segment exact, and the
# medians move up to 3.9 % (our reruns are deterministic), so they are KNOWN-ND too, with a sanity gate: a cell more
# than 10 % off (2.5 x that largest legitimate move) FAILs; the npz-reader bug moved cells 70 to 550 %.
EGO_REL_MEASURED = 0.003
EGO_REL_TOL = HEADROOM * EGO_REL_MEASURED
EGO_2S_RERUN = ("BADAS rows: KNOWN-ND, delta reported (not bit-reproducible: per-window ATE a median 1.4 to 2.6 % off, "
                f"docs/EVALUATION.md section 7); FAIL beyond {100 * EGO_ND_SANITY:g} %")
EGO_15S_SANITY = EGO_ND_SANITY                       # one bound for every KNOWN-ND ego-pose median
EGO_15S_RERUN = ("BADAS rows: KNOWN-ND, delta reported (not bit-reproducible: per-segment ATE a median 0.1 to 4 % off, "
                 f"docs/EVALUATION.md section 7); FAIL beyond {100 * EGO_15S_SANITY:g} % (2.5 x the largest measured cell move, 3.9 %)")
SPEED_ORDER_RERUN = ("order statistics (median, within-x % shares): KNOWN-ND, delta reported, not gated (per-window v0 "
                     "|dv| median 0.33 %, p95 3.4 %, max 6.5 % on av2-sensor, docs/EVALUATION.md section 7)")
SPEED_RERUN = (f"MAE and RMSE within {100 * EGO_REL_TOL:g} % relative (2 x the measured 0.1 to 0.3 %); " + SPEED_ORDER_RERUN)
TOLERANCE_PROVENANCE = {   # arm -> level -> where the gate comes from
    "trajectory": {"rescore": "golden.json rescore.predictions_float16_tolerance_m, benchmarks/future_trajectory/harness/rescore_check.py",
                   "rerun": "golden.json recut (tier A, tier-D deltas from the full upstream rebuild), benchmarks/future_trajectory/harness/recut_check.py; "
                            "golden.json rerun.tolerance (one generic rule, 1 cm or 2 % of a cell mean, whichever is larger; the largest cell-mean "
                            "|diff| between the reference GPU class and one B200 in the K-way environment on the same clips, nuscenes camera v0, "
                            "2026-11-12, is 1.0 %)"},
    "risk": {"rescore": "the stored precision of the published cells",
             "rerun": "the 2026-10-29 gate-B run, badas3/eval/tasks/risk.py docstring table"},
    "ncap": {"rescore": "benchmarks/ncap/harness/rederive.sh (byte comparison)", "rerun": "benchmarks/ncap/redump/envelope.json"},
    "dca": {"rescore": "benchmarks/dca/harness/rederive.sh (byte comparison)",
            "rerun": "benchmarks/dca/public (the published run on the public clips, exact pass counts)"},
    "ego_pose_2s": {"rescore": "the stored precision", "rerun": "docs/EVALUATION.md section 7 (2 s drift note)"},
    "ego_pose_full_video": {"rescore": "the stored precision", "rerun": "docs/EVALUATION.md section 7 (15 s per-segment joins and determinism check, 2026-10-30; sanity gate 2.5 x 3.9 %)"},
    "ego_speed_v0": {"rescore": "the stored precision",
                     "rerun": "docs/EVALUATION.md section 7 (speed v0 MAE and RMSE 0.1 to 0.3 %; per-window drift of the "
                              "2026-10-30 clean run for the order statistics)"},
    "kitti_full": {"rescore": "n/a: no per-drive predictions were saved",
                   "rerun": "none: no measured run-to-run spread for KITTI full drives; rows are REPORTED with their delta"}}


KWAY_ENV = ("the pinned K-way environment: CPython 3.10.12 (harness/env/python.json \"kway\") + "
            "benchmarks/future_trajectory/harness/env/kway-venv.lock (torch 2.10.0+cu128), passed as --python")
KWAY_PIN = ("3.10.12", "2.10.0+cu128")          # (python, torch) of that environment
ENVIRONMENTS = {   # arm -> level -> the environment its gate was measured in; rescore runs anywhere
    "trajectory": {"rerun": KWAY_ENV}, "ego_pose_2s": {"rerun": KWAY_ENV}, "ego_pose_full_video": {"rerun": KWAY_ENV},
    "ego_speed_v0": {"rerun": KWAY_ENV}, "kitti_full": {"rerun": KWAY_ENV},
    "risk": {"rerun": "the documented install (pip install -e \".[eval]\"); the gate-B run used torch 2.15"},
    "ncap": {"rerun": "--python: the GPU venv of benchmarks/ncap/redump/env/install_gpu_venv.sh; --bench-python: the scorer env"},
    "dca": {"rerun": "--python: the GPU venv of benchmarks/ncap/redump/env/install_gpu_venv.sh; --bench-python: the scorer env"}}


def environment(arm: str, level: str) -> str:
    return ENVIRONMENTS.get(arm, {}).get(level, "the documented install (pip install -e \".[eval]\")")


def _own_ffmpeg() -> Optional[str]:
    """The ffmpeg imageio-ffmpeg bundles in this interpreter (`pip install -e ".[eval,video]"`), if installed."""
    from .datasets.encoder import bundled_ffmpeg
    return bundled_ffmpeg()


def managed_envs(arm: str, level: str) -> dict:
    """The environments `python -m badas3.eval env build` made, as the defaults of --python, --bench-python, --ffmpeg:
    kway for the K-way-gated reruns, gpu for the ncap and dca reruns, scorer as the bench python, the main env's pinned
    ffmpeg when IMAGEIO_FFMPEG_EXE is unset. An option given on the command line always wins."""
    from . import envs
    want = "kway" if environment(arm, level) == KWAY_ENV else "gpu" if level == "rerun" and arm in ("ncap", "dca") else None
    out = {"python": envs.python_for(want) if want else None, "bench_python": envs.python_for("scorer"),
           "ffmpeg": None if os.environ.get("IMAGEIO_FFMPEG_EXE") else _own_ffmpeg() or envs.ffmpeg()}
    return {k: v for k, v in out.items() if v is not None}


def env_mismatch(arm: str, level: str, python: str) -> Optional[str]:
    """A warning when a K-way-pinned rerun runs in another interpreter or torch (the gate was measured in that env)."""
    if environment(arm, level) != KWAY_ENV:
        return None
    r = subprocess.run([python, "-c", "import sys, torch; print(sys.version.split()[0], torch.__version__)"],
                       capture_output=True, text=True)
    got = tuple(r.stdout.split()) if r.returncode == 0 else ("?", "?")
    if got != KWAY_PIN:
        return (f"{arm} --level {level}: the gate was measured in CPython {KWAY_PIN[0]} + torch {KWAY_PIN[1]}, this --python has "
                f"{' + torch '.join(got)}; expect drift beyond the gate (docs/EVALUATION.md, From a clean machine)")
    return None


def provenance(arm: str, level: str) -> str:
    return TOLERANCE_PROVENANCE.get(arm, {}).get(level, "not registered")


EGO_2S_SETS = {"nuscenes": ("nuscenes", "nuscenes"), "av2-sensor": ("av2", "av2-sensor"), "av2-tbv": ("av2", "av2-tbv"),
               "waymo": ("waymo", "waymo"), "kitti": ("kitti", "kitti"), "nvidia-native": ("physicalai", "nvidia-native")}
EGO_LONG_SETS = {"nvidia-native": ("physicalai", "nvidia-native"), "av2-long": ("av2", "av2-long"),
                 "waymo-long": ("waymo", "waymo-long")}

ARMS: Dict[str, Arm] = {
    "trajectory": Arm("trajectory", "Future trajectory (minADE6 / minFDE6 / top-1)", "trajectory.json", TRAJ_SETS,
                      {"rescore": traj_steps, "rerun": traj_steps}, traj_compare,
                      {"rescore": "every metric of every public cell within the row's float16 tolerance of golden.json "
                                  "(rescore.predictions_float16_tolerance_m, 0.9 to 11.0 mm), window count exact",
                       "rerun": "golden.json `recut` through recut_check.py --tiers AD: tier A exact, and per set and "
                                "K-way row the cell means of minADE6/minFDE6 (1.0 to 6.4 s) and of top-1 ade1/ade1_base "
                                "(6.4 s) within the cell's tier-D delta (rule: 2 x the measured rebuild |diff|, at least "
                                "golden's min_delta_m: 5 cm, top-1 10 cm, from v1.22-cvpr on; 5 mm before). The published cells follow golden.json `rerun`: on the GPU "
                                "class a cell was run on the K-way environment reproduces it bit for bit; on another GPU "
                                "generation every cell mean is within rerun.tolerance: 1 cm or 2 % of the cell mean, "
                                "whichever is larger. nuscenes, av2-sensor, av2-tbv and waymo are "
                                "prepared lens-matched (--lens-match 0.60)"}),
    "risk": Arm("risk", "Collision risk (AUC, AP, mAP@TTA, mTTA)", "risk.json", RISK_SETS,
                {"rescore": risk_steps, "rerun": risk_steps}, risk_compare,
                {"rescore": "exact at the stored precision (4 decimals; mTTA 2)",
                 "rerun": "AUC 0.0006, AP 0.001, mAP@TTA 0.0008, mTTA 0.04 s: 2 x the largest |diff| of the 2026-10-29 "
                          "gate-B run (five sets from the official download vs golden; per-window |dp| median 0.0008, "
                          "p95 0.015)"},
                note="rescore scores every published row from results/predictions/risk (no video download); "
                     "--predictions FILE scores a {model: {set: ...}} store instead (the BADAS-3.0 row)"),
    "ncap": Arm("ncap", "Euro NCAP crash avoidance", "ncap.json", {"ncap": ("ncap", "ncap")},
                {"rescore": ncap_steps, "rerun": ncap_steps}, scenario_compare("ncap"),
                {"rescore": "the fixed-commit CSVs byte-identical to the shipped ones",
                 "rerun": "plans and verdicts within benchmarks/ncap/redump/envelope.json"}),
    "dca": Arm("dca", "DCA-Bench", "dca.json", {"dca": ("dca", "dca")},
               {"rescore": dca_steps, "rerun": dca_steps}, dca_compare,
               {"rescore": "the five result files byte-identical to the shipped ones",
                "rerun": "both BADAS rows' pass counts equal to the published ones (56 and 32 of 100, public clips), and "
                         "their drivable passes, twin false-positive rates and pair pass rates equal to the published ones "
                         "(public clips; summary.json stores 4 decimals)"}),
    "ego_pose_2s": Arm("ego_pose_2s", "Ego pose, 2 s windows (ATE)", "ego_pose_2s.json", EGO_2S_SETS,
                       {lv: ego2s_steps for lv in LEVELS}, ego2s_compare,
                       tolerance={"rescore": "exact at the stored precision (our published per-window errors re-aggregated)",
                                  "rerun": EGO_2S_RERUN}),
    "ego_pose_full_video": Arm("ego_pose_full_video", "Ego pose, 15 s segments (ATE)", "ego_pose_full_video.json",
                               EGO_LONG_SETS, {lv: long_steps for lv in LEVELS}, long_compare,
                               tolerance={"rescore": "exact at the stored precision",
                                          "rerun": EGO_15S_RERUN}),
    "ego_speed_v0": Arm("ego_speed_v0", "Speed v0 (MAE)", "ego_speed_v0.json", EGO_2S_SETS,
                        {lv: speed_steps for lv in LEVELS}, speed_compare,
                        tolerance={"rescore": "exact at the stored precision", "rerun": SPEED_RERUN}),
    "kitti_full": Arm("kitti_full", "KITTI full drives (devkit t_rel / ATE, drives 01-10)", "kitti_full.json",
                      {"kitti-full": ("kitti", "kitti-full")}, {lv: kitti_steps for lv in LEVELS}, kitti_compare,
                      {"rescore": "n/a: no per-drive predictions were saved",
                       "rerun": KITTI_REPORTED + "; drives whose handedness is a near-tie (mirror images within 1 %) are flagged"}),
}


# ============================================================================ driver
def plan(arm: Arm, ctx: Ctx, sets: List[str]) -> List[Step]:
    steps = arm.steps[ctx.level](ctx, sets)
    sub = {"{python}": ctx.python, "{bench_python}": ctx.bench_python or "{bench_python}"}
    for s in steps:
        s.argv = [sub.get(str(a), str(a)) for a in s.argv]
    return steps


def print_table(rows: List[Row]) -> None:
    head = ("set", "row", "metric", "published", "reproduced", "tolerance", "status")
    cells = [head] + [(r.set_name, r.row, r.metric, str(r.published), str(r.reproduced), r.tolerance, status(r))
                      for r in rows]
    w = [max(len(c[i]) for c in cells) for i in range(len(head))]
    for i, c in enumerate(cells):
        print("  ".join(x.ljust(w[j]) for j, x in enumerate(c)).rstrip())
        if i == 0:
            print("  ".join("-" * n for n in w))


def reproduce(arm_name: str, raw: Path, work: Path, level: str = "rescore", sets: Optional[Sequence[str]] = None,
              dry_run: bool = False, skip: Sequence[str] = (), **ctx_opts) -> int:
    """Run (or print) the arm's chain; returns 0 when every compared number passes."""
    if arm_name not in ARMS:
        raise SystemExit(f"unknown arm {arm_name!r}; arms: {', '.join(ARMS)}")
    arm = ARMS[arm_name]
    if level not in LEVELS:
        raise SystemExit(f"--level takes {' or '.join(LEVELS)}")
    sets = [x for s in (sets or arm.sets) for x in str(s).split(",") if x]       # --set a,b or --set a --set b
    unknown = [s for s in sets if s not in arm.sets]
    if unknown:
        raise SystemExit(f"{arm_name}: unknown set(s) {', '.join(unknown)}; sets: {', '.join(arm.sets)}")
    ctx_opts = {**managed_envs(arm.name, level), **{k: v for k, v in ctx_opts.items() if v is not None}}
    ctx = Ctx(raw=Path(raw).expanduser().absolute(), work=Path(work).expanduser().absolute(), level=level, **ctx_opts)
    steps = plan(arm, ctx, sets)
    print(f"== reproduce {arm.name} ({arm.title}), level {level}, sets {', '.join(sets)}"
          + ("" if arm.status == "ready" else f"  [{arm.status}]"))
    print(f"   tolerance: {arm.tolerance.get(level, 'not registered')}")
    print(f"   provenance: {provenance(arm.name, level)}")
    print(f"   environment: {environment(arm.name, level)}")
    print(f"   using: --python {ctx.python}" + (f", --bench-python {ctx.bench_python}" if ctx.bench_python else "")
          + (f", --ffmpeg {ctx.ffmpeg}" if ctx.ffmpeg else ""))
    if arm.note:
        print(f"   note: {arm.note}")
    for i, s in enumerate(steps, 1):
        tag = " [GPU]" if s.gpu else ""
        print(f"{i:3d}. {s.name:<8}{tag} {s.line()}" + (f"    # {s.note}" if s.note else ""))
    if dry_run:
        return 0
    if arm.status != "ready":
        raise SystemExit(f"{arm.name}: a registered hook; its steps are not filled in yet")
    encodes = [s for s in steps if s.name == "prepare" and s.adapter and "--poses-only" not in s.argv
               and s.adapter not in NO_ENCODER]
    if encodes and not ctx.ffmpeg:            # KITTI and nvidia-native write videos even at rescore
        raise SystemExit(f"{arm.name}: {', '.join(sorted({s.set_name for s in encodes}))} write clips or drives: pass "
                         "--ffmpeg, set IMAGEIO_FFMPEG_EXE or run `python -m badas3.eval env build main` (the pinned static ffmpeg)")
    if "fetch" not in skip and any(s.name == "fetch" and s.adapter == "waymo" for s in steps):
        from .datasets.waymo import gcloud_bin
        gcloud_bin()                          # the pinned gcloud (RECUT_GCLOUD), checked before any download
    warn = env_mismatch(arm.name, level, ctx.python)
    if warn:
        print(f"   WARNING: {warn}", flush=True)
    if any("{bench_python}" in s.argv for s in steps):
        raise SystemExit(f"{arm.name}: pass --bench-python or run `python -m badas3.eval env build scorer` (the scorer env)")
    ctx.out(arm.name).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    failed = None
    for i, s in enumerate(steps, 1):
        if s.name in skip and not is_snapshot(s):   # --skip fetch reuses RAW; our snapshots under WORK/hf still come
            s.skipped = True
            continue
        print(f"\n== [{i}/{len(steps)}] {s.name} {s.set_name}".rstrip(), flush=True)
        rc = subprocess.run(s.argv, cwd=CHECKOUT, env=clean_env(for_other_python=True)).returncode
        s.returncode = rc
        if rc != 0 and s.name in ("fetch", "verify", "prepare", "run"):
            failed = s
            print(f"== step failed (exit {rc}): {s.line()}", flush=True)
            break
    rows = mark_skipped(arm.compare(ctx, sets, steps) if arm.compare else [], steps)
    if failed is not None:
        rows.insert(0, Row(failed.set_name or "*", "chain", f"{failed.name} step", "exit 0", f"exit {failed.returncode}",
                           "exact", False))
    other = {}
    for r in rows:
        if r.ok is None or r.skipped:
            other[status(r)] = other.get(status(r), 0) + 1
    print(f"\n== {arm.name}, level {level}: {sum(status(r) == 'PASS' for r in rows)}/{len(rows)} PASS"
          + "".join(f", {n} {lab}" for lab, n in sorted(other.items())) + f" ({time.time() - t0:.0f} s)\n")
    print_table(rows)
    rep = ctx.out(arm.name).parent / f"{arm.name}.{level}.json"
    rep.write_text(json.dumps({"arm": arm.name, "level": level, "sets": sets, "tolerance": arm.tolerance.get(level),
                               "steps": [{"name": s.name, "set": s.set_name, "argv": s.argv,
                                          "returncode": s.returncode, "skipped": s.skipped} for s in steps],
                               "rows": [{**r.__dict__, "status": status(r)} for r in rows],
                               "pass": bool(rows) and not any(is_failure(r) for r in rows),
                               "provenance": provenance(arm.name, level), "environment": environment(arm.name, level),
                               "environment_warning": warn},
                              indent=1, default=str) + "\n")
    print(f"\n-> {rep}")
    return 0 if rows and not any(is_failure(r) for r in rows) else 1


def reproduce_all(raw: Path, work: Path, level: str = "rescore", dry_run: bool = False, skip: Sequence[str] = (),
                  **ctx_opts) -> int:
    """Every arm in turn, each on all its sets; one arm failing or stopping does not stop the others. Prints one
    table (arm, result, PASS count) and writes WORK/reproduce/all.<level>.json; returns 0 only when every arm does."""
    t0, summary = time.time(), []
    for name in ARMS:
        start = time.time()
        rep = Path(work).expanduser().absolute() / "reproduce" / f"{name}.{level}.json"
        before = rep.stat().st_mtime_ns if rep.is_file() else None      # credit only a report this run wrote
        try:
            rc, reason = reproduce(name, raw, work, level, None, dry_run, skip, **ctx_opts), ""
        except SystemExit as e:             # a missing env or flag stops this arm only
            rc, reason = (e.code if isinstance(e.code, int) else 1), ("" if isinstance(e.code, int) else str(e.code))
        fresh = not dry_run and rep.is_file() and rep.stat().st_mtime_ns != before
        rows = json.loads(rep.read_text())["rows"] if fresh else []
        counts = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        result = ("DRY-RUN" if dry_run else "FAIL" if rc else
                  "PASS" if counts.get("PASS") else next(iter(counts), "PASS"))   # an arm with no PASS row shows its status (N/A, ...)
        summary.append({"arm": name, "returncode": rc, "result": result,
                        "rows": len(rows), "status_counts": counts, "reason": reason,
                        "report": str(rep) if rows else None, "seconds": round(time.time() - start)})
    print(f"\n== reproduce all, level {level} ({time.time() - t0:.0f} s)\n")
    print(f"{'arm':<22}{'result':<9}{'rows':>6}  detail")
    for s in summary:
        detail = ", ".join(f"{n} {k}" for k, n in sorted(s["status_counts"].items())) or s["reason"]
        print(f"{s['arm']:<22}{s['result']:<9}{s['rows']:>6}  {detail}")
    ok = all(s["returncode"] == 0 for s in summary)
    if not dry_run:
        out = Path(work).expanduser().absolute() / "reproduce" / f"all.{level}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"level": level, "pass": ok, "arms": summary}, indent=1) + "\n")
        print(f"\n-> {out}")
    return 0 if ok else 1


def list_arms() -> None:
    for a in ARMS.values():
        print(f"{a.name}{'' if a.status == 'ready' else '  [' + a.status + ']'}: {a.title}")
        print(f"  results/{a.results}; sets: {', '.join(a.sets)}")
        for lv in LEVELS:
            print(f"  {lv}: {a.tolerance.get(lv, 'not registered')} (provenance: {provenance(a.name, lv)})")
        print()


# ============================================================================ CLI
SCORE_TASKS = ("risk", "trajectory", "ncap", "dca", "speed", "ego_pose")


def cmd_reproduce(a) -> None:
    if a.list or not a.arm:
        list_arms()
        return
    if not a.dry_run and (a.raw is None or a.work is None):
        raise SystemExit("reproduce: --raw and --work are required (or --dry-run)")
    if a.arm == "all":
        if a.set:
            raise SystemExit("reproduce all: --set names one arm's sets; run that arm instead")
        rc = reproduce_all(a.raw or Path("RAW"), a.work or Path("WORK"), a.level, a.dry_run, a.skip or (),
                           python=a.python, bench_python=a.bench_python, ffmpeg=a.ffmpeg, model=a.model,
                           revision=a.revision, device=a.device, predictions=a.predictions)
        if rc:
            raise SystemExit(rc)
        return
    rc = reproduce(a.arm, a.raw or Path("RAW"), a.work or Path("WORK"), a.level, a.set, a.dry_run, a.skip or (),
                   python=a.python, bench_python=a.bench_python, ffmpeg=a.ffmpeg, model=a.model, revision=a.revision,
                   device=a.device, predictions=a.predictions)
    if rc:
        raise SystemExit(rc)


def cmd_risk(a) -> None:
    from .tasks.risk import main as risk_main
    risk_main(a.rest)


def score_ego(task: str, argv: Sequence[str]) -> dict:
    """score speed: our published per-window v0 predictions against the GT of the windows you prepared;
    score ego_pose: our published per-window errors re-aggregated (the runs kept errors, not trajectories).
    The files default to results/predictions/ego (manifest.json, sha256-checked); --predictions names others."""
    import argparse
    from .tasks.ego_pose import PREDICTIONS, published_files
    ap = argparse.ArgumentParser(prog=f"python -m badas3.eval score {task}")
    ap.add_argument("--benchmark", choices=["ego_pose_2s", "ego_pose_full_video"], default="ego_pose_2s", help="ego_pose only")
    ap.add_argument("--set", help="speed: the set whose prepared windows hold the GT (ego_pose: only this set's files)")
    ap.add_argument("--root", help="speed: the prepared root")
    ap.add_argument("--source", choices=["auto", "v3", "clips", "kitti"], default="auto")
    ap.add_argument("--predictions", nargs="+", type=Path, help=f"other files (default: {PREDICTIONS.relative_to(CHECKOUT)})")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(list(argv))
    files = a.predictions or published_files("ego_speed_v0" if task == "speed" else a.benchmark, a.set)
    if task == "speed":
        from .run import RunConfig
        from .tasks.speed import score_predictions
        if not (a.set and a.root):
            raise SystemExit("score speed: --set and --root are required (the GT is the windows you prepared)")
        res = score_predictions(RunConfig(model="", set_name=a.set, root=str(a.root), task="speed", out=a.out, source=a.source), files)
    else:
        from .tasks.ego_pose import score_published_rows
        res = score_published_rows(files)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print(f"[score] {k}: n={v.get('n')}")
    return res


def cmd_score(a) -> None:
    """One entry to every arm's level-1 scorer; the arguments after the task go to it unchanged."""
    if a.task == "risk":
        from .tasks.risk import main as risk_main
        risk_main(["score", *a.rest])
    elif a.task in ("speed", "ego_pose"):
        score_ego(a.task, a.rest)
    elif a.task == "trajectory":
        raise SystemExit(subprocess.run([sys.executable, "benchmarks/future_trajectory/harness/rescore_check.py", *a.rest],
                                        cwd=CHECKOUT).returncode)
    else:
        raise SystemExit(subprocess.run(["bash", f"benchmarks/{a.task}/harness/rederive.sh", *a.rest], cwd=CHECKOUT).returncode)


def cmd_predict(a) -> None:
    from .tasks.predict import run_predict
    if a.profile and a.speed_factor is not None:
        raise SystemExit("predict: --profile carries the speed factor; drop --speed-factor")
    run_predict(a.root, a.set, a.out, a.model, a.revision, a.device, a.dtype, a.speed_source, a.batch_size, a.limit,
                profile=a.profile, speed_factor=a.speed_factor)


def add_commands(sub) -> None:
    """Register reproduce, risk, score and predict on the `python -m badas3.eval` parser."""
    import argparse
    p = sub.add_parser("reproduce", help="fetch -> verify -> prepare -> run -> score -> compare with results/, one arm or all")
    p.add_argument("arm", nargs="?", choices=[*ARMS, "all"], help="one arm, or all: every arm in turn, one summary")
    p.add_argument("--list", action="store_true", help="the arms, their sets, results files and tolerances")
    p.add_argument("--level", choices=LEVELS, default="rescore",
                   help="rescore: published predictions vs GT you prepared (CPU); rerun: the model on your clips (GPU)")
    p.add_argument("--set", action="append", help="sets of the arm, comma-separated or repeated (default every set)")
    p.add_argument("--raw", type=Path, help="official downloads, one directory per adapter (RAW/<adapter>)")
    p.add_argument("--work", type=Path, help="prepared sets, snapshots, outputs and the report")
    p.add_argument("--dry-run", action="store_true", help="print the steps, run nothing (no network, no GPU)")
    p.add_argument("--skip", action="append", choices=["fetch", "verify", "prepare", "run", "score"],
                   help="skip every step of this kind (e.g. fetch when RAW is already downloaded; our published "
                        "snapshots under WORK/hf are fetched all the same, from the HF cache)")
    p.add_argument("--python", help="interpreter for the steps (default this one)")
    p.add_argument("--bench-python", help="ncap, dca: the scorer env (benchmarks/ncap/harness/env/crashbench-venv.lock)")
    p.add_argument("--ffmpeg", help="the pinned encoder for clips (default $IMAGEIO_FFMPEG_EXE)")
    p.add_argument("--model", help=f"model id or directory (default {MODEL})")
    p.add_argument("--revision", help=f"model revision (default {WEIGHTS_REVISION}, the Hub tag of the weights every published "
                   "row ran, sha256-checked)")
    p.add_argument("--device", help="rerun: torch device (default cuda:0)")
    p.add_argument("--predictions", type=Path, help="risk rescore: a {model: {set: ...}} store to score instead of results/predictions/risk")
    p.set_defaults(fn=cmd_reproduce)

    r = sub.add_parser("risk", help="collision risk: fetch | prepare | run | score (badas3.eval.tasks.risk)",
                       add_help=False)       # its own parser: every argument after `risk`, --help included, goes to it
    r.add_argument("rest", nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_risk)

    s = sub.add_parser("score", help="an arm's level-1 scorer on published predictions: score <task> ARGS")
    s.add_argument("task", choices=SCORE_TASKS)
    s.add_argument("rest", nargs=argparse.REMAINDER, help="the scorer's own arguments (score <task> --help lists them)")
    s.set_defaults(fn=cmd_score)

    d = sub.add_parser("predict", help="per-window model outputs on a prepared set (your own videos: prepare video)")
    d.add_argument("--root", required=True, type=Path, help="the prepare --out root (or the set directory)")
    d.add_argument("--set", default="video")
    d.add_argument("--out", required=True, type=Path, help="predictions JSONL")
    d.add_argument("--model", default=MODEL)
    d.add_argument("--revision")
    d.add_argument("--device", help="default cuda:0 when a GPU is visible, else cpu")
    d.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="bf16 autocast on CUDA; cpu runs fp32")
    d.add_argument("--speed-source", choices=["head", "sensor", "fewshot"],
                   help="default head; fewshot (head x the speed factor) with --profile or --speed-factor")
    d.add_argument("--profile", help="the source's saved profile (profile fit): its `speed` factor scales the head speed; "
                                      "the set must have been prepared with its presentation (prepare --profile)")
    d.add_argument("--speed-factor", type=float, metavar="K", help="a known speed factor instead of a profile (not with --profile)")
    d.add_argument("--batch-size", type=int, default=8)
    d.add_argument("--limit", type=int)
    d.set_defaults(fn=cmd_predict)


__all__ = ["ARMS", "Arm", "Ctx", "Step", "Row", "LEVELS", "TOLERANCE_PROVENANCE", "reproduce", "reproduce_all", "plan", "add_commands",
           "data_steps", "num_row", "rel_row", "known_nd_row", "status"]
