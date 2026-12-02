"""The `ncap` task: the BADAS rows of the Euro NCAP crash-avoidance bench, on a set prepared by `datasets.ncap` or the HF
snapshot itself.

    python -m badas3.eval prepare ncap --raw RAW --out OUT --set ncap          # stage/, clips/<rig>/, the scorer inputs
    python -m badas3.eval run --task ncap --root OUT/ncap --row badas3_3_2_0 --out <dir>

`--root` is either the prepared set (it has stage/roster.csv and clips/<rig>/) or a snapshot of the HF dataset repo, from
which the stage and the clips are extracted into `--work`.

Two stages, both on by default (`--stages dump,score`):

  dump   one forward per commit-step window of the shipped stage (12,892 per rig) on the shipped
         clips, the model as the HF package ships it. This is the upstream `dump_predictions_v3.py`,
         through the package: the backbone under bf16 autocast with fp32 heads
         (`BADAS3Runner`, the harness precision split), the sensor speed from the poses
         (`V3Window.v0_sensor`), the GT ego history as the head's past-pose input
         (`V3Window.past_pose_ego`), the argmax of the K-way selector's logits as the plan (rows exp002*: the head's own logits), written
         in the anchor frame and moved to the window-start frame through the anchor pose.
         Writes `<out>/preds.parquet` (uuid, window_idx, model `<row>_argmax`, goal_conditioned,
         pred_xy, commit_time) and `<out>/modes.parquet` (every window's K logits, the pick, the
         speed, the risk) for the comparison with the shipped dump.
  score  the vendored scorer and protocol scorer (`benchmarks/ncap/harness/upstream/`, pinned
         upstream scorer, checked against its MANIFEST.json) on the dump: `<out>/score/` with
         ledger.jsonl, pairs.csv, summary.csv and the protocol outputs.

The scorer is vendored, not packaged: `--scorer DIR` names its `upstream/` directory and
defaults to the repo-relative one, so a pip install without a checkout refuses and says so. The
scorer needs numpy, pandas, scipy and shapely, which the model environment need not have, so its
scripts run under `--cb-python` (default: this interpreter).
"""
from __future__ import annotations

import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import scorers
from ..formats import V3Window, ego_to_window_frame

# row -> the rig whose clips it runs on
ROW_RIG = {"badas3_3_2_0": "dashcam75", "badas3_3_2_0_3cam150": "dashcam_3cam150",
           "exp002": "dashcam75", "exp002_3cam150": "dashcam_3cam150"}
# rows whose plan is the trajectory head's own pick (`trajectory_base_logits`), not the K-way selector's: the
# "BADAS-3.0 video + ego history, sensor v0" row of models.json, the same forward
BASE_ROWS = {"exp002", "exp002_3cam150"}
# rig -> [(tar name, member prefix, clips dir inside the store)]
RIG_TARS = {
    "dashcam75": [("dashcam75_straight", "ncap-twins/v3/framestore/", "manifests/ours_clips/"),
                  ("dashcam75_junction", "ncap-twins/v3/junction_scp/", "manifests/ours_clips/")],
    "dashcam_3cam150": [("dashcam_3cam150", "ncap-twins/v3/dashcam_3cam150_framestore/",
                         "manifests/ours_clips_3cam150/")],
}
EXPECTED_WINDOWS = 12892
EXPECTED_STAGE = (356, 712, EXPECTED_WINDOWS)     # pairs, uuids, windows of stage/roster.csv


# ============================================================================ the snapshot's stage and clips
def extract_stage(root: Path, work: Path) -> Path:
    """`<root>/scenarios/stage.tar` -> `<work>/bench/ncap-twins/v3/stage` (skipped when already there)."""
    stage = work / "bench" / "ncap-twins" / "v3" / "stage"
    if (stage / "roster.csv").is_file() and (stage / "windows.csv").is_file():
        return stage
    tar = root / "scenarios" / "stage.tar"
    if not tar.is_file():
        raise SystemExit(f"ncap: no stage at {stage} and no {tar} to extract it from")
    (work / "bench").mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as t:
        try:
            t.extractall(work / "bench", filter="data")
        except TypeError:                              # interpreters without extraction filters
            t.extractall(work / "bench")
    return stage


def extract_clips(root: Path, out: Path, rigs: Sequence[str], expect: int = EXPECTED_WINDOWS) -> None:
    """The commit-step mp4s of each rig out of the framestore tars, streamed, nothing else extracted.

    The 75 deg store ships as two tars and lands in `<out>/dashcam75/`; the 150 deg store is one tar
    and lands in `<out>/dashcam_3cam150/`. A store may hold more than `expect` clips, since the render
    grid runs past the last-chance instant (0 skips the check)."""
    for rig in rigs:
        dst = out / rig
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for tar, prefix, clips in RIG_TARS[rig]:
            path = root / "data" / f"{tar}.tar"
            if not path.is_file():
                raise SystemExit(f"ncap: no clips for {rig} at {dst} and no {path} to extract them from")
            with tarfile.open(path, mode="r|") as t:      # streaming: one pass, no index
                for m in t:
                    if not m.isfile() or not m.name.startswith(prefix + clips):
                        continue
                    name = m.name[len(prefix) + len(clips):]
                    if "/" in name or name in ("", ".", "..") or not name.endswith(".mp4"):
                        continue
                    if (dst / name).exists():
                        raise SystemExit(f"{tar}: {name} is already in {dst} (two tars ship the same clip?)")
                    (dst / name).write_bytes(t.extractfile(m).read())
                    n += 1
            print(f"   {tar}.tar -> {dst}: {n} clips so far", flush=True)
        if expect and n < expect:
            raise SystemExit(f"{rig}: {n} clips, expected at least {expect}")


def load_windows(manifest: Path, clips: Path, windows_csv: Path) -> List[Tuple[V3Window, float]]:
    """The manifest's windows with their clip and their commit time, in manifest order."""
    man = pd.read_parquet(manifest, columns=["uuid", "window_idx", "mp4_path", "present_pose_ego", "future_pose_ego"])
    ct = pd.read_csv(windows_csv)
    commit = {(r.uuid, int(r.window_idx)): float(r.commit_time) for r in ct.itertuples(index=False)}
    out = []
    for r in man.itertuples(index=False):
        key = (r.uuid, int(r.window_idx))
        if key not in commit:
            raise SystemExit(f"{key} is in the manifest but not in {windows_csv}")
        mp4 = clips / Path(r.mp4_path).name
        if not mp4.is_file():
            raise SystemExit(f"no clip for {key}: {mp4}")
        present = np.asarray(list(r.present_pose_ego), dtype=np.float64).reshape(-1, 7)
        future = np.asarray(list(r.future_pose_ego), dtype=np.float64).reshape(-1, 7)
        out.append((V3Window(uuid=r.uuid, window_idx=int(r.window_idx), mp4_path=str(mp4),
                             present=present, future=future), commit[key]))
    missing = set(commit) - {(w.uuid, w.window_idx) for w, _ in out}
    if missing:
        raise SystemExit(f"{len(missing)} windows of {windows_csv} are not in the manifest")
    return out


# ============================================================================ dump
def dump_windows(runner, wins: Sequence[Tuple[V3Window, float]], row: str, batch_size: int = 8,
                 log=print) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One forward per window -> (preds, modes) frames. `runner` is a `BADAS3Runner`."""
    import torch
    plan = f"{row}_argmax"
    rows, modes = [], []
    t0 = time.time()
    for i in range(0, len(wins), batch_size):
        batch = wins[i:i + batch_size]
        frames = [w.frames(rgb=True) for w, _ in batch]
        x = runner.pixels(frames)
        speed = torch.tensor([w.v0_sensor for w, _ in batch], dtype=torch.float32)   # forward() moves it to the device
        past = torch.from_numpy(np.stack([w.past_pose_ego for w, _ in batch])).to(runner.device)
        out = runner.forward(x, "sensor", speed, past)
        logits = (out.trajectory_base_logits if row in BASE_ROWS else out.trajectory_logits).float().cpu().numpy()
        xy = out.trajectory_xy.float().cpu().numpy().astype(np.float64)   # (B, K, 64, 2), anchor frame
        for b, (w, ct) in enumerate(batch):
            k = int(logits[b].argmax())
            ws = ego_to_window_frame(xy[b, k], w.present).astype(np.float64)
            rows.append({"uuid": w.uuid, "window_idx": w.window_idx, "model": plan,
                         "goal_conditioned": False, "pred_xy": ws.tolist(), "commit_time": ct})
            modes.append({"uuid": w.uuid, "window_idx": w.window_idx, "model": row,
                          "argmax": k, "logits": logits[b].tolist(), "v0": float(speed[b]),
                          "risk": float(out.risk_prob[b])})
        if (i // batch_size) % 50 == 0:
            done = i + len(batch)
            log(f"[ncap] {done}/{len(wins)}  {(time.time() - t0) / done * 1000:.0f} ms/window")
    return pd.DataFrame(rows), pd.DataFrame(modes)


# ============================================================================ score
def default_scorer() -> Path:
    """benchmarks/ncap/harness/upstream/ of the checkout this package sits in."""
    return scorers.default_scorer("ncap")


def resolve_scorer(scorer: Optional[str]) -> Path:
    return scorers.resolve("ncap", scorer)


def score_row(root: Path, stage: Path, out: Path, work: Path, scorer: Path, cb_python: str, workers: int,
              manifest: Optional[Path] = None) -> None:
    """The vendored scorer and protocol scorer on `<out>/preds.parquet` -> `<out>/score/`."""
    preds = out / "preds.parquet"
    if not preds.is_file():
        raise SystemExit(f"ncap: no dump at {preds} (run the dump stage)")
    cu = scorers.check("ncap", scorer)
    res = root / "results"
    score = out / "score"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="tree-") as tmp:
        tree = Path(tmp) / "tree"
        cu.build_tree(scorer, tree, root)
        if score.exists():
            import shutil
            shutil.rmtree(score)
        scorers.run("ncap", [cb_python, str(tree / "scripts" / "ncap_bench_score.py"),
               "--stage-dir", str(stage), "--roster", str(stage / "roster.csv"),
               "--thresholds", str(res / "frozen_thresholds.json"),
               "--manifest", str(manifest or root / "predictions" / "dump_manifest.parquet"),
               "--control-cache", str(work / "control_cache.json"), "--workers", str(workers),
               "--preds", str(preds), "--out-dir", str(score)], tail=12)
        print("[ncap] protocol", flush=True)
        scorers.run("ncap", [cb_python, str(tree / "scripts" / "ncap_bench_protocol_score.py"),
               "--pairs", str(score / "pairs.csv"), "--summary", str(score / "summary.csv"),
               "--cells", str(res / "cells.json"),
               "--grid", str(tree / "docs" / "protocol" / "cafc_v12" / "ncap_certification_grid.csv"),
               "--rig-observability", str(res / "rig_observability.csv"), "--out", str(score)], tail=6)


# ============================================================================ the task
def run_ncap(cfg, runner=None) -> dict:
    """`--task ncap`: dump and score one BADAS row. `cfg` is a `RunConfig`; returns the paths written.

    `--manifest`, `--windows` and `--clips` override the snapshot's dump manifest, the stage's windows
    and the rig's clips, which is how the re-render audit dumps its fresh frames; an arbitrary `--row`
    name is accepted when `--clips` is given."""
    if cfg.row not in ROW_RIG and not cfg.clips:
        raise SystemExit(f"ncap: unknown --row {cfg.row!r} (rows: {', '.join(ROW_RIG)}), or name its clips with --clips")
    stages = [s for s in (cfg.stages or "dump,score").split(",") if s]
    if not stages or any(s not in ("dump", "score") for s in stages):
        raise SystemExit(f"ncap: --stages takes dump, score or dump,score, got {cfg.stages!r}")
    if cfg.limit and "score" in stages:
        raise SystemExit("ncap: refusing to score a --limit dump (a smoke run, never a row); use --stages dump")
    root, out = Path(cfg.root).expanduser(), Path(cfg.out).expanduser()
    work = Path(cfg.work).expanduser() if cfg.work else out / "work"
    rig = ROW_RIG.get(cfg.row)
    manifest = Path(cfg.manifest).expanduser() if cfg.manifest else root / "predictions" / "dump_manifest.parquet"
    if not manifest.is_file():
        raise SystemExit(f"ncap: no dump manifest at {manifest} ({root} is not a snapshot of the ncap dataset repo?)")
    scorer = resolve_scorer(cfg.scorer) if "score" in stages else None     # refuse before the GPU run, not after
    prepared = root / "stage" / "roster.csv"                # a set prepared by datasets.ncap (stage/, clips/<rig>/)
    stage = Path(cfg.stage).expanduser() if cfg.stage else (root / "stage" if prepared.is_file() else extract_stage(root, work))
    out.mkdir(parents=True, exist_ok=True)
    result = {"row": cfg.row, "rig": rig, "out": str(out), "stages": stages}

    if "dump" in stages:
        clips = Path(cfg.clips).expanduser() if cfg.clips else (
            root / "clips" / rig if (root / "clips" / rig).is_dir() else work / "clips" / rig)
        if not clips.is_dir():
            if not cfg.clips:
                extract_clips(root, clips.parent, [rig])
            else:
                raise SystemExit(f"ncap: no clips at {clips}")
        windows_csv = Path(cfg.windows).expanduser() if cfg.windows else stage / "windows.csv"
        wins = load_windows(manifest, clips, windows_csv)
        if cfg.limit:
            wins = wins[:cfg.limit]
        print(f"[ncap] {cfg.row}: {len(wins)} windows, clips under {clips}", flush=True)
        if runner is None:
            from ..model import BADAS3Runner
            runner = BADAS3Runner(cfg.model, cfg.device, cfg.dtype, cfg.tf32, revision=cfg.revision)
            sel = runner.model.trajectory_head.selector
            print(f"[ncap] {cfg.model}{'@' + cfg.revision if cfg.revision else ''}: "
                  f"selector {'K-way' if sel is not None else 'none (base classifier)'}, dtype {cfg.dtype}", flush=True)
        t0 = time.time()
        preds, modes = dump_windows(runner, wins, cfg.row, cfg.batch_size, log=lambda s: print(s, flush=True))
        preds.to_parquet(out / "preds.parquet", index=False)
        modes.to_parquet(out / "modes.parquet", index=False)
        print(f"[ncap] wrote {out / 'preds.parquet'} ({len(preds)} rows) in {time.time() - t0:.0f}s", flush=True)
        if cfg.limit:
            print(f"   LIMITED dump ({cfg.limit} windows): a smoke run, not a row", flush=True)
        result["preds"] = str(out / "preds.parquet")

    if "score" in stages:
        print(f"[ncap] score {cfg.row}", flush=True)
        score_row(root, stage, out, work, scorer, cfg.cb_python or sys.executable, cfg.workers, manifest)
        result["score"] = str(out / "score")
    return result
