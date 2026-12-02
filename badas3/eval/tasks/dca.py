"""The `dca` task: the two BADAS rows of DCA-Bench, on the public clips (the published numbers).

    python -m badas3.eval prepare dca --raw RAW --out OUT --set dca          # the public Kaggle clips + our metadata layer
    python -m badas3.eval run --task dca --root OUT/dca --out <dir>          # the published rows

The twins (benchmarks/dca/twins/): `prepare dca --set dca_twins` writes the twin set (89 windows of normal driving cut
from the same Kaggle clips before the hazard is visible, `twins.json` marking it); `run --task dca --stages dump` on it
writes the twin plans, and `benchmarks/dca/twins/score_pairs.py` scores every row on its incidents and twins. The
score and row stages refuse a twin set.

`--root` is the set `datasets.dca` prepared: `frames/` (the 16 input frames per clip, cut from the Kaggle test videos of
nexar-ai/nexar_collision_prediction and brought to the reconstruction's camera by the published metadata), `T/`,
`roster.csv`. Operator only: `--root` may also be a snapshot of the private dca mirror (`final100_*/videos`, the internal
NRE clips the golden's plans were made from), which is what `benchmarks/dca/redump/run.sh` runs; it reproduces the
golden's 54 and 32, not the published public-path rows.

DCA-Bench is 100 real dashcam collisions, each cut where a 6 m/s^2 full brake along the recorded path
still avoids the crash. The model sees the 2 s before the cut, emits a 4 s plan, and the plan passes when
the ego box stays 0.3 m clear of every reconstructed agent. The task gives the two BADAS rows: K-way pick 56 and the
trajectory head's own pick 32 of 100 from the public clips (published), 54 and 32 from the internal clips.

Stages (`--stages`, default `dump,score,row`; `fetch` is opt-in):

  fetch  the dataset files the other stages read, from the HF dataset repo at `--hf-revision`, into `--root`
  dump   one forward per roster clip: `dca_bench_plans.py` of the upstream scorer (pinned, vendored with sha256 manifests under
         `benchmarks/dca/harness/upstream/scripts/`), through the package. The 16 frames at 8 fps that end at the cut
         are chosen by time (`input_frames`), the frame on screen at `anchor_t - k/8` s read off the
         reconstruction's own `image_ref` frames, not from a clip-wide frame-rate fit. Each is
         resized by `preprocess_frame_gpu` to fp16, the model runs `.half()` (pure fp16: this is the one
         task that does not use bf16 autocast, the shipped plans are 3.2.0's fp16 plans), one clip per
         forward. Writes `<out>/plans/<uuid>/{badas3_320.npy, exp002.npy, badas3_all6.npy, plan_info.json}`,
         the shipped layout: `trajectory_best` (the K-way selector's pick) is `badas3_320`,
         `trajectory_base_best` (the head's own pick) is `exp002`.
  score  the vendored scorer (`dca_bench_score.py`, checked against its MANIFEST.json) on the plans, under
         `--cb-python` (it needs numpy, pandas and shapely, which the model environment need not have):
         `<out>/score/{scores.csv, summary.csv, summary.json}`.
  row    `<out>/row.json`: the two BADAS rows' pass counts.

The roster (uuid, anchor_t, horizon_s, v0_ms) is `<root>/roster.csv` unless `--roster` names it. The scorer
is vendored, not packaged: `--scorer DIR` names its `upstream/` directory and defaults to the
repo-relative one, so a pip install without a checkout refuses and says so.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .. import scorers

HF_REPO = "nexar-ai/badas3-bench-dca"
FINAL = "final100_2026-10-08_clean"
ROWS = (("badas3_320", "badas3 3.2.0", "BADAS-3.0 + K-way, video, camera v0"),
        ("exp002", "exp002", "BADAS-3.0, video, camera v0 (the head's own pick)"))
EXPECTED_CLIPS = 100
HORIZON_S = 4.0
_FRAME_RE = re.compile(r"frame_(\d+)_")           # badas_autonomy.evaluation.crash.tier3, verbatim


# ============================================================================ the frames of a clip
def frame_index(image_ref: str) -> Optional[int]:
    """Video frame number out of an `image_ref` like `frame_0324_1738076283600.jpg`."""
    m = _FRAME_RE.search(image_ref or "")
    return int(m.group(1)) if m else None


def video_frame_at(payload: dict, t) -> np.ndarray:
    """The video frame on screen at tier3 time `t` (scalar or array), read off the ego samples' own
    `image_ref` frames and interpolated between them. `dca_bench.video_frame_at` of the pinned scorer."""
    t_s, f_s = [], []
    for e in (payload.get("ego_vehicle") or {}).get("trajectory") or []:
        f = frame_index(e.get("image_ref", ""))
        if f is not None and e.get("timestamp_sec") is not None:
            t_s.append(float(e["timestamp_sec"]))
            f_s.append(f)
    if len(t_s) < 2:
        raise ValueError("fewer than two ego samples carry a frame index")
    order = np.argsort(t_s)
    return np.interp(t, np.asarray(t_s)[order], np.asarray(f_s, dtype=float)[order])


def input_frames(payload: dict, anchor_t: float, n: int, fps_m: float) -> List[int]:
    """The `n` video frames on screen at `anchor_t - k / fps_m` s, k = n-1..0, oldest first
    (`input_frames` of `dca_bench_plans.py`)."""
    ts = [anchor_t - k / fps_m for k in range(n - 1, -1, -1)]
    return [int(round(f)) for f in video_frame_at(payload, np.asarray(ts))]


def read_frames(video: Path, idxs: Sequence[int]) -> list:
    """BGR frames `idxs` of `video`, in the order asked (`read_frames` of `dca_bench_plans.py`)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    out, want, i, j = {}, sorted(set(idxs)), 0, 0
    while j < len(want):
        ok, frame = cap.read()
        if not ok:
            break
        if i == want[j]:
            out[i] = frame
            j += 1
        i += 1
    cap.release()
    missing = [k for k in idxs if k not in out]
    if missing:
        raise ValueError(f"frames not in video: {missing}")
    return [out[k] for k in idxs]


# ============================================================================ the snapshot
def read_roster(path: Path):
    import pandas as pd
    if not path.is_file():
        raise SystemExit(f"dca: no roster at {path} (the dataset snapshot ships roster.csv; or pass --roster)")
    r = pd.read_csv(path)
    missing = {"uuid", "anchor_t", "horizon_s", "v0_ms"} - set(r.columns)
    if missing:
        raise SystemExit(f"dca: {path} has no column {sorted(missing)}")
    return r


def fetch(root: Path, repo: str, revision: str, expect_commit: Optional[str] = None, log=print) -> None:
    """The roster's inputs and the shipped plans from the dataset repo into `root` (private: needs a token).

    The commit is resolved, checked against `expect_commit` and downloaded by `badas3.bench.fetch.snapshot`."""
    from badas3.bench.fetch import snapshot
    log(f"[dca] {repo}@{revision} -> {root}")
    snapshot(repo, revision, expect_commit, root,
             allow=[f"{FINAL}/T/**", f"{FINAL}/videos/**", f"{FINAL}/plans/**",
                    f"{FINAL}/SHA256SUMS", "roster.csv", "roster_freeze.json",
                    "frozen_thresholds.json", "results/**", "pins.json"],
             log=lambda m: log(f"[dca] {m}"))


# ============================================================================ dump
def plan_clip(model, video: Path, idxs: Sequence[int], out: Path, horizon_s: float = HORIZON_S) -> dict:
    """One fp16 forward on the window `idxs` of `video`; writes the clip's plans and `plan_info.json`.
    `plan()` of `dca_bench_plans.py`."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return plan_frames(model, read_frames(video, idxs), out, horizon_s,
                       dict(video=str(video), anchor_frame=idxs[-1], fps_video=fps_v, window_frames=list(idxs)))


def plan_frames(model, frames: Sequence[np.ndarray], out: Path, horizon_s: float = HORIZON_S,
                info: Optional[dict] = None) -> dict:
    """One fp16 forward (`model.fp16_pixels` + the plain model forward, the runner's fp16 mode) on 16 BGR frames;
    writes `badas3_320.npy` (K-way pick), `exp002.npy` (the head's own pick), `badas3_all6.npy`, `plan_info.json`."""
    import torch
    from ..model import fp16_pixels
    t0 = time.time()
    cfg = model.config
    x = fp16_pixels(model, frames)                                                 # (1, 3, T, S, S)
    with torch.inference_mode():
        o = model(x)
    steps = int(round(horizon_s / float(cfg.dt)))
    best = o.trajectory_best[0, :steps].float().cpu().numpy()
    base = o.trajectory_base_best[0, :steps].float().cpu().numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "badas3_320.npy", best)
    np.save(out / "exp002.npy", base)
    np.save(out / "badas3_all6.npy", o.trajectory_xy[0, :, :steps].float().cpu().numpy())
    info = dict(info or {})
    info.update(risk_prob=float(o.risk_prob[0]),
                speed_mps=float(o.speed_mps[0]) if getattr(o, "speed_mps", None) is not None else None,
                logits=o.trajectory_logits[0].float().cpu().tolist(),
                base_logits=o.trajectory_base_logits[0].float().cpu().tolist(),
                pick=int(o.trajectory_logits[0].argmax()), base_pick=int(o.trajectory_base_logits[0].argmax()),
                seconds=round(time.time() - t0, 1))
    with open(out / "plan_info.json", "w") as fh:
        json.dump(info, fh, indent=1)
    return info


def dump_plans(model, roster, final: Path, out: Path, limit: Optional[int] = None, log=print) -> List[str]:
    """Plans for every roster clip not yet in `out` (a clip whose plan_info.json exists is skipped).
    Returns the uuids that failed; one bad video does not stop the batch."""
    n = int(model.config.backbone["frames_per_clip"])
    fps_m = float(model.config.fps)
    failed, rows = [], list(roster.itertuples())
    if limit:
        rows = rows[:limit]
    for r in rows:
        if (out / r.uuid / "plan_info.json").exists():
            continue
        try:
            prepared = final / "frames" / f"{r.uuid}.npz"
            if prepared.is_file():                      # datasets.dca: the 16 frames, selected and undistorted
                with np.load(prepared) as z:
                    frames = list(z["frames"])
                if len(frames) != n:
                    raise ValueError(f"{prepared.name}: {len(frames)} frames, the model reads {n}")
                # no Kaggle clip id and no local path: plan_info.json is shipped in the dataset repo, whose files
                # carry no Kaggle id (golden.json governance); the clip is the uuid's row of the metadata layer
                info = plan_frames(model, frames, out / r.uuid, info=dict(source="public clips (prepare dca)",
                                                                           frames=f"frames/{prepared.name}"))
            else:
                with open(final / "T" / r.uuid / "tier3_export_smoothed.json") as fh:
                    payload = json.load(fh)
                idxs = input_frames(payload, float(r.anchor_t), n, fps_m)
                info = plan_clip(model, final / "videos" / f"{r.uuid}.mp4", idxs, out / r.uuid)
            log(f"{r.uuid} risk {info['risk_prob']:.3f} {info['seconds']} s")
        except Exception as e:
            failed.append(r.uuid)
            print(r.uuid, "FAILED", e, file=sys.stderr, flush=True)
    return failed


# ============================================================================ score
def default_scorer() -> Path:
    """benchmarks/dca/harness/upstream/ of the checkout this package sits in."""
    return scorers.default_scorer("dca")


def resolve_scorer(scorer: Optional[str]) -> Path:
    return scorers.resolve("dca", scorer)


def score_plans(final: Path, plans: Path, roster: Path, out: Path, scorer: Path, cb_python: str) -> Path:
    """The vendored `dca_bench_score.py` on `plans` against the shipped tracks -> `<out>/score/`."""
    scorers.check("dca", scorer)                          # the harness's own check, the one rederive.sh runs
    shim = out / "shim"                      # the scorer reads <inputs>/T/<uuid>/ and <inputs>/plans/<uuid>/
    shim.mkdir(parents=True, exist_ok=True)
    for name, target in (("T", final / "T"), ("plans", plans)):
        link = shim / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target.resolve(), target_is_directory=True)
    score = out / "score"
    cmd = [cb_python, str(scorer / "scripts" / "dca_bench_score.py"), "--roster", str(roster),
           "--inputs", str(shim), "--out-dir", str(score)]
    scorers.run("dca", cmd)
    return score


# ============================================================================ the row
def make_row(score: Path, model: str, revision: Optional[str]) -> dict:
    """The two BADAS rows' pass counts out of `<score>/scores.csv`."""
    import pandas as pd
    d = pd.read_csv(score / "scores.csv")
    rows = {}
    for key, label, what in ROWS:
        rows[label] = dict(passes=int((d[f"{key}_verdict"] == "pass").sum()), clips=int(len(d)), what=what)
    return dict(task="dca", model=model, revision=revision, rows=rows)


# ============================================================================ the task
def twin_set(root: Path) -> Optional[dict]:
    """The twins.json `prepare dca --set dca_twins` writes (the twin set: its clip count), or None for the incidents."""
    p = Path(root).expanduser() / "twins.json"
    return json.loads(p.read_text()) if p.is_file() else None


def run_dca(cfg, model=None) -> dict:
    """`--task dca`. `cfg` is a `RunConfig`; `model` stands in for the loaded package (tests). Returns the paths written."""
    stages = [s for s in (cfg.stages or "dump,score,row").split(",") if s]
    if not stages or any(s not in ("fetch", "dump", "score", "row") for s in stages):
        raise SystemExit(f"dca: --stages takes fetch, dump, score, row, comma-separated; got {cfg.stages!r}")
    if cfg.limit and ("score" in stages or "row" in stages):
        raise SystemExit("dca: refusing to score a --limit dump (a smoke run, never a row); use --stages dump")
    root, out = Path(cfg.root).expanduser(), Path(cfg.out).expanduser()
    final = root if (root / "frames").is_dir() else root / FINAL      # a prepared set, or the mirror's snapshot
    twins = twin_set(root)
    if twins is not None and any(s in stages for s in ("score", "row")):
        raise SystemExit("dca: the twin set is dumped here (--stages dump) and scored with its incidents by "
                         "benchmarks/dca/twins/score_pairs.py (benchmarks/dca/twins/README.md)")
    if final is not root and "dump" in stages:
        print("[dca] operator path: the internal NRE clips of the dca mirror, not the published public-path rows", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    result = {"out": str(out), "stages": stages}
    scorer = resolve_scorer(cfg.scorer) if "score" in stages else None     # refuse before the GPU run, not after

    if "fetch" in stages:
        fetch(root, cfg.hf_repo or HF_REPO, cfg.hf_revision or "main", cfg.expect_commit)
    roster_path = Path(cfg.roster).expanduser() if cfg.roster else root / "roster.csv"
    plans = out / "plans"

    if "dump" in stages:
        roster = read_roster(roster_path)
        expected = EXPECTED_CLIPS if twins is None else int(twins["clips"])
        if len(roster) != expected and not cfg.limit:
            raise SystemExit(f"dca: {roster_path} has {len(roster)} clips, expected {expected}")
        if not (final / "videos").is_dir() and not (final / "frames").is_dir():
            raise SystemExit(f"dca: no {final}/videos or {root}/frames (prepare the set with `python -m badas3.eval "
                             f"prepare dca`, or run the fetch stage on a snapshot of the dca dataset repo)")
        if model is None:
            from ..model import BADAS3Runner
            model = BADAS3Runner(cfg.model, cfg.device, "fp16", revision=cfg.revision).model
            print(f"[dca] {cfg.model}{'@' + cfg.revision if cfg.revision else ''}: fp16, "
                  f"selector {'K-way' if model.trajectory_head.selector is not None else 'none'}", flush=True)
        t0 = time.time()
        failed = dump_plans(model, roster, final, plans, cfg.limit, log=lambda s: print(s, flush=True))
        print(f"[dca] {len(roster) if not cfg.limit else cfg.limit} clips, {len(failed)} failed, {time.time() - t0:.0f}s", flush=True)
        if cfg.limit:
            print(f"   LIMITED dump ({cfg.limit} clips): a smoke run, not a row", flush=True)
        if failed:
            raise SystemExit(f"dca: {len(failed)} clips failed: {failed}")
        result["plans"] = str(plans)

    if "score" in stages:
        if not plans.is_dir():
            raise SystemExit(f"dca: no plans at {plans} (run the dump stage)")
        print("[dca] score", flush=True)
        result["score"] = str(score_plans(final, plans, roster_path, out, scorer, cfg.cb_python or sys.executable))

    if "row" in stages:
        score = out / "score"
        if not (score / "scores.csv").is_file():
            raise SystemExit(f"dca: no scores at {score} (run the score stage)")
        row = make_row(score, cfg.model, cfg.revision)
        with open(out / "row.json", "w") as fh:
            json.dump(row, fh, indent=1)
        for label, r in row["rows"].items():
            print(f"[dca] {label}: {r['passes']} of {r['clips']}", flush=True)
        result["row"] = str(out / "row.json")
    return result
