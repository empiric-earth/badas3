"""Collision risk: BADAS-3.0 over the prepared clip sets, per-window predictions, the published cells.

    python -m badas3.eval.tasks.risk fetch   --set kaggle_sliding --raw RAW
    python -m badas3.eval.tasks.risk prepare --set kaggle_sliding --raw RAW --data DATA
    python -m badas3.eval.tasks.risk run     --set kaggle_sliding --data DATA --out OUT [--model nexar-ai/badas-3.0]
    python -m badas3.eval.tasks.risk score   --set dad_sliding --predictions P [--data DATA] --out OUT/cell.json

Sets (adapter, adapter set, protocol, scorer)
  kaggle_single_window   nexar_collision kaggle_test   single window   Kaggle (Public / Private, AP per lead time)
  kaggle_sliding         nexar_collision kaggle_test   sliding         Kaggle
  dad_sliding            dad             dad_test      sliding         testset (ego_involved)
  dota_sliding           dota            dota_test     sliding         testset, 40 synthetic negatives
  dada2000_sliding       dada            dada_test     sliding         testset, 38 synthetic negatives
  video                  video           video         sliding         testset (your labelled videos, not published)

Protocol (the one behind every published risk number)
  decode      every frame of the clip with cv2 (fps = CAP_PROP_FPS; a DoTA frame folder is read in name order at
              10 fps), each squashed to 256x256 with cv2 INTER_AREA, BGR -> RGB
  sliding     model frames at index round(i * fps / 8) for i < int(n_frames / fps * 8); every 16-frame window at
              stride 1 model frame; timestamp of window i = (i + 15) / 8 s (its last frame); clips shorter than 16
              model frames have no window
  single      the 16 frames ending at the clip's last frame, stepping back by max(1, round(fps / 8)); timestamp =
              (n_frames - 1) / fps
  model       x / 255, ImageNet mean / std, encoder under bf16 autocast, risk head in fp32 on the fp32 tokens,
              sigmoid; windows of one clip in batches of 48; probability rounded to 4 decimals, timestamp to 3
              (the stored precision of the published predictions)
  scoring     badas3.eval.metrics_risk: clip score = max window probability, threshold 0.75, no smoothing

`run` writes OUT/predictions.jsonl (one window per line: clip_id, window_index, timestamp, probability; resumable,
clips already in the file are skipped) and OUT/cell.json (metrics per group and OVERALL, provenance). `score` builds
the same cell from any prediction store (this task's JSONL or a {clip_id: [windows]} JSON), so the published
baseline rows re-score from their published predictions; external-set labels come from the package
(`ids/risk/`), Kaggle labels from the prepared set (`--data`) or `--solution`.

Reproduction (2026-10-29, one A100-80GB, torch 2.15, bf16, weights with the golden's encoder and risk head)
  `score` on the published prediction stores reproduces every golden value of all 12 model rows on the five sets
  (1,902 values, exact). `fetch` -> `prepare` -> `run` from the upstream files reproduces the BADAS-3.0 cells to bf16
  run-to-run noise (per-window |delta p| median 0.0008, p95 0.015 against the stored run):

    set                    metric     golden   reproduced
    kaggle_single_window   AUC        0.9483   0.9483
                           AP         0.9429   0.9430
                           mAP@TTA    0.9490   0.9492
    kaggle_sliding         AUC        0.9070   0.9067
                           AP         0.8978   0.8973
                           mAP@TTA    0.8923   0.8919
    dad_sliding            AUC / AP   0.9946 / 0.9159   0.9946 / 0.9159
                           mTTA s     0.94     0.96
    dota_sliding           AUC / AP   0.9907 / 0.9988   0.9908 / 0.9989    (reference 10 fps MPEG-4 encoding)
                           mTTA s     1.42     1.42
    dada2000_sliding       AUC / AP   0.9909 / 0.9956   0.9909 / 0.9956
                           mTTA s     1.59     1.59
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import metrics_risk as M

MODEL_FPS = 8.0
WIN = 16
SIZE = 256
BATCH = 48
FRAME_FOLDER_FPS = 10.0          # DoTA's official frames
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_MODEL = "nexar-ai/badas-3.0"


@dataclass(frozen=True)
class RiskSet:
    adapter: str
    adapter_set: str
    protocol: str                 # "sliding" | "single"
    scorer: str                   # "kaggle" | "testset"


RISK_SETS: Dict[str, RiskSet] = {
    "kaggle_single_window": RiskSet("nexar_collision", "kaggle_test", "single", "kaggle"),
    "kaggle_sliding": RiskSet("nexar_collision", "kaggle_test", "sliding", "kaggle"),
    "dad_sliding": RiskSet("dad", "dad_test", "sliding", "testset"),
    "dota_sliding": RiskSet("dota", "dota_test", "sliding", "testset"),
    "dada2000_sliding": RiskSet("dada", "dada_test", "sliding", "testset"),
    "video": RiskSet("video", "video", "sliding", "testset"),     # your own labelled videos (datasets/video.py)
}


def risk_set(name: str) -> RiskSet:
    """A published set, else a labelled clip set of your own (DATA/<name>/clips.parquet, as a custom adapter's prepare
    writes it), scored like the external sets: sliding windows, the test-set scorer."""
    return RISK_SETS.get(name) or RiskSet("", name, "sliding", "testset")


# ============================================================================ frames and windows
def decode(path) -> tuple:
    """All frames of a video file (cv2) or a frame folder (name order), squashed to SIZE x SIZE RGB uint8 -> (frames, fps)."""
    import cv2
    p = Path(path)

    def prep(bgr):
        return np.ascontiguousarray(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[:, :, ::-1])

    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        return [prep(cv2.imread(str(f), cv2.IMREAD_COLOR)) for f in files], FRAME_FOLDER_FPS
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(prep(f))
    cap.release()
    return frames, fps


def sliding_windows(n_frames: int, fps: float) -> tuple:
    """([16 frame indices] per window, [timestamp s]); the 8 fps resample at stride 1 model frame."""
    n8 = int(n_frames / fps * MODEL_FPS)
    if n8 < WIN:
        return [], []
    idx = np.clip(np.round(np.arange(n8) * fps / MODEL_FPS).astype(int), 0, n_frames - 1)
    return ([idx[i:i + WIN].tolist() for i in range(n8 - WIN + 1)],
            [(i + WIN - 1) / MODEL_FPS for i in range(n8 - WIN + 1)])


def single_window(n_frames: int, fps: float) -> tuple:
    """The official Kaggle window: the last 16 frames stepping back max(1, round(fps / 8)) from the final frame."""
    step = max(1, round(fps / MODEL_FPS))
    idx = [max(0, n_frames - 1 - i * step) for i in range(WIN)][::-1]
    return [idx], [(n_frames - 1) / fps]


# ============================================================================ model
class RiskScorer:
    """BADAS-3.0 risk probability per 16-frame window: bf16 encoder, fp32 risk head, sigmoid."""

    def __init__(self, model: str = DEFAULT_MODEL, revision: Optional[str] = None, device: str = "cuda:0",
                 bf16: bool = True, batch: int = BATCH):
        import torch
        from ...modeling_badas3 import BADAS3Model
        self.torch = torch
        self.dev = torch.device(device)
        from ..model import verify_pinned_weights
        kw = {"revision": revision} if revision else {}
        verify_pinned_weights(model, revision)
        self.m = BADAS3Model.from_pretrained(model, dtype=torch.float32, **kw).to(self.dev).eval()
        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1).to(self.dev)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1).to(self.dev)
        self.bf16, self.batch = bf16, batch
        self.model_id, self.revision = model, revision

    def probs(self, windows: Sequence[np.ndarray]) -> List[float]:
        """windows: (16, 256, 256, 3) RGB uint8 each -> probabilities, `batch` windows per forward."""
        torch = self.torch
        out: List[float] = []
        with torch.inference_mode():
            for s0 in range(0, len(windows), self.batch):
                v = torch.from_numpy(np.ascontiguousarray(np.stack(windows[s0:s0 + self.batch])))
                v = v.permute(0, 4, 1, 2, 3).float().div_(255.0).to(self.dev)
                v = (v - self.mean) / self.std
                with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.bf16):
                    tok = self.m.encode(v).float()
                out.extend(torch.sigmoid(self.m.risk_head(tok).float()).cpu().tolist())
        return out


def predict_clip(scorer, video, protocol: str, decoded: Optional[tuple] = None) -> List[dict]:
    """Per-window predictions of one clip; `decoded` = decode(video) when already done (prefetch)."""
    frames, fps = decoded if decoded is not None else decode(video)
    if len(frames) < 2:
        return []
    idx, ts = (single_window if protocol == "single" else sliding_windows)(len(frames), fps)
    if not idx:
        return []
    pr = scorer.probs([np.stack([frames[j] for j in w]) for w in idx])
    return [{"window_index": k, "timestamp": round(float(t), 3), "probability": round(float(p), 4)}
            for k, (p, t) in enumerate(zip(pr, ts))]


# ============================================================================ labels
def load_rows(set_name: str, data: Optional[Path] = None, solution: Optional[Path] = None) -> List[dict]:
    """The clip rows of a set: the prepared clips.parquet when `data` is given, else the published labels (external
    sets) or a Kaggle `solution.csv`."""
    rs = risk_set(set_name)
    if data is not None and (Path(data) / rs.adapter_set / "clips.parquet").exists():
        from ..datasets.risk_clips import read_clip_set
        return read_clip_set(Path(data) / rs.adapter_set)
    if set_name not in RISK_SETS:
        raise SystemExit(f"{set_name}: not a published risk set ({', '.join(RISK_SETS)}) and no "
                         f"{data}/{set_name}/clips.parquet")
    if rs.scorer == "kaggle":
        if solution is None:
            raise SystemExit(f"{set_name}: pass --data (a prepared set) or --solution (the dataset's solution.csv)")
        with open(solution, newline="") as f:
            return [{"clip_id": f"{int(r['id']):05d}", "target": int(r["target"]), "time_of_event": None, "group": None,
                     "usage": r["Usage"], "lead_group": int(r["group"]), "synth_source": None}
                    for r in csv.DictReader(f) if r.get("id")]
    from ..datasets.risk_clips import read_labels
    return read_labels(rs.adapter_set)


def score_predictions(set_name: str, preds: Dict[str, list], rows: List[dict]) -> List[dict]:
    rs = risk_set(set_name)
    if rs.scorer == "kaggle":
        return M.clean(M.score_kaggle(preds, rows))
    preds = M.add_synthetic_negatives(preds, [r["synth_source"] for r in rows if r.get("synth_source")])
    return M.clean(M.score_testset(preds, rows, sliding=rs.protocol == "sliding"))


def build_cell(set_name: str, table: List[dict], provenance: dict) -> dict:
    o = M.overall(table)
    return {"task": "risk", "set": set_name, "protocol": risk_set(set_name).protocol, "threshold": M.THRESHOLD,
            "n_total": o["n_total"], "n_positive": o["n_positive"], "n_negative": o["n_negative"],
            "metrics": {k: v for k, v in o.items() if k not in ("group", "n_total", "n_positive", "n_negative")},
            "groups": {r["group"]: {k: v for k, v in r.items() if k != "group"} for r in table if r["group"] != "OVERALL"},
            "provenance": provenance, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _sha16(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


# ============================================================================ commands
def cmd_fetch(a) -> None:
    from ..datasets import get_adapter
    rs = risk_set(a.set)
    get_adapter(rs.adapter).fetch(Path(a.raw), rs.adapter_set)


def cmd_prepare(a) -> None:
    from ..datasets import get_adapter
    rs = risk_set(a.set)
    if getattr(a, "encoder_python", None):            # DoTA: the interpreter holding the pinned OpenCV encoder
        os.environ["BADAS3_DOTA_ENCODER_PYTHON"] = a.encoder_python
    rep = get_adapter(rs.adapter).prepare(Path(a.raw), Path(a.data), rs.adapter_set)
    print(json.dumps({"set": rs.adapter_set, "built": rep.built, "expected": rep.expected, "exact": rep.exact,
                      "verified_sources": rep.verified_sources, **rep.notes}))


def cmd_run(a) -> dict:
    from ..model import TRAJECTORY_WEIGHTS_REVISION
    if a.revision is None and a.model == DEFAULT_MODEL:   # the pinned weights, recorded in the cell's provenance
        a.revision = TRAJECTORY_WEIGHTS_REVISION
    rs = risk_set(a.set)
    set_dir = Path(a.data) / rs.adapter_set
    rows = load_rows(a.set, Path(a.data))
    todo = [r for r in rows if not r.get("synth_source")]
    if a.limit:
        todo = todo[: a.limit]
    todo = [r for i, r in enumerate(todo) if i % a.nshards == a.shard]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jl = out / ("predictions.jsonl" if a.nshards == 1 else f"predictions.part{a.shard}.jsonl")
    done = set(M.load_predictions(jl)) if jl.exists() else set()
    # a clip with no window leaves no line: record it in a side list so a resume skips it too
    empty_f = jl.with_suffix(".empty.txt")
    done |= set(empty_f.read_text().split()) if empty_f.exists() else set()
    todo = [r for r in todo if r["clip_id"] not in done]
    print(f"[risk {a.set}] {len(todo)} clips to score ({len(done)} done) -> {jl}", flush=True)
    if todo:
        scorer = RiskScorer(a.model, a.revision, a.device, bf16=a.dtype == "bf16", batch=a.batch)
        t0 = time.time()

        def safe_decode(r):
            try:
                return decode(set_dir / r["video"])
            except Exception as e:                          # an unreadable clip scores as no window, as published
                return e

        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=a.decoders)
        ahead = [pool.submit(safe_decode, r) for r in todo[: a.decoders + 1]]
        with open(jl, "a") as f, open(empty_f, "a") as fe:
            for i, r in enumerate(todo, 1):
                dec = ahead.pop(0).result()
                if i + a.decoders < len(todo):
                    ahead.append(pool.submit(safe_decode, todo[i + a.decoders]))
                try:
                    if isinstance(dec, Exception):
                        raise dec
                    ws = predict_clip(scorer, set_dir / r["video"], rs.protocol, decoded=dec)
                except Exception as e:                      # an unreadable clip scores as no window, as published
                    print(f"  ERR {r['clip_id']}: {str(e)[:120]}", flush=True)
                    ws = []
                for w in ws:
                    f.write(json.dumps({"clip_id": r["clip_id"], **w}) + "\n")
                if not ws:
                    fe.write(r["clip_id"] + "\n")
                f.flush(); fe.flush()
                if i % 25 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  {i}/{len(todo)} clips  {el / i:.2f} s/clip  eta {(len(todo) - i) * el / i / 60:.1f} min", flush=True)
        pool.shutdown()
    if a.nshards != 1:
        return {}
    preds = M.load_predictions(jl)
    table = score_predictions(a.set, preds, rows)
    prov = {"predictions": jl.name, "predictions_sha256_16": _sha16(jl), "model": a.model, "revision": a.revision,
            "dtype": a.dtype, "batch": a.batch, "clips_with_windows": len(preds), "data": str(set_dir.name)}
    cell = build_cell(a.set, table, prov)
    (out / "cell.json").write_text(json.dumps(cell, indent=1) + "\n")
    _print(cell)
    return cell


def cmd_score(a) -> dict:
    rows = load_rows(a.set, Path(a.data) if a.data else None, Path(a.solution) if a.solution else None)
    p = Path(a.predictions)
    preds = M.load_predictions(p)
    if a.store_key:                                   # a multi-model store: {model: {set: {clip_id: [...]}}}
        preds = preds[a.store_key][a.set]
    cell = build_cell(a.set, score_predictions(a.set, preds, rows),
                      {"predictions": p.name, "predictions_sha256_16": _sha16(p), "store_key": a.store_key,
                       "clips_with_windows": sum(1 for v in preds.values() if v)})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(cell, indent=1) + "\n")
    _print(cell)
    return cell


def _print(cell: dict) -> None:
    m = cell["metrics"]
    keys = ["auc_roc", "ap", "mean_ap", "ap_0.5s", "ap_1.0s", "ap_1.5s", "f1", "fpr", "brier", "mtta", "early_warning_recall"]
    print(f"{cell['set']}: n={cell['n_total']} pos={cell['n_positive']}  " +
          "  ".join(f"{k}={m[k]}" for k in keys if k in m), flush=True)


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(prog="python -m badas3.eval risk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "prepare", "run", "score"):
        p = sub.add_parser(name)
        p.add_argument("--set", required=True, **({"choices": list(RISK_SETS)} if name in ("fetch", "prepare") else
                       {"help": f"{', '.join(RISK_SETS)}, or a clip set of your own prepared under --data"}))
        if name in ("fetch", "prepare"):
            p.add_argument("--raw", required=True, help="the official download (see the adapter's docstring for its layout)")
        if name in ("prepare", "run"):
            p.add_argument("--data", required=True, help="where prepare writes <adapter set>/clips.parquet")
        if name == "prepare":
            p.add_argument("--encoder-python", default=None,
                           help="dota_sliding: a Python with opencv-python-headless==4.10.0.84, to encode the official "
                                "frames with the recipe of the published DoTA cells (see datasets/dota.py)")
        if name == "run":
            p.add_argument("--out", required=True)
            p.add_argument("--model", default=DEFAULT_MODEL, help="from_pretrained directory or hub id")
            p.add_argument("--revision", default=None, help="model revision (default: the pinned weights tag for "
                           f"{DEFAULT_MODEL}, none for any other model)")
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"], help="encoder precision (bf16 = published)")
            p.add_argument("--batch", type=int, default=BATCH)
            p.add_argument("--decoders", type=int, default=3, help="clips decoded ahead of the model, in threads")
            p.add_argument("--limit", type=int, default=None)
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--nshards", type=int, default=1)
        if name == "score":
            p.add_argument("--predictions", required=True, help="predictions.jsonl of `run`, or a {clip_id: [windows]} JSON")
            p.add_argument("--store-key", default=None, help="model key inside a {model: {set: ...}} store")
            p.add_argument("--data", default=None)
            p.add_argument("--solution", default=None, help="Kaggle solution.csv when --data is not given")
            p.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    return {"fetch": cmd_fetch, "prepare": cmd_prepare, "run": cmd_run, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
