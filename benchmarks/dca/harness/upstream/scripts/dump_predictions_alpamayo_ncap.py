#!/usr/bin/env python3
"""Dump Alpamayo-R1 trajectories for ncap_bench_v3's commit grid (#411).

Separate from ``dump_predictions_alpamayo.py`` (#90/#104), which dumps one
window per uuid from an eval set's own manifest. This bench scores 8,632
windows over 512 scenarios on a 0.25 s sliding-commit grid, and its frames and
its poses live in two different manifests -- see
``badas_autonomy.core.models.adapters.r1_ncap_loader`` for why that separation
is the point rather than an inconvenience.

**Every sample is dumped.** ``write_prediction_dump`` takes one (64, 2)
trajectory per model name, so the K samples go in as ``<label>_k0 ..
<label>_k{K-1}``. ``_k0`` is the single-shot row; the per-pair best across all
K is the safety-oracle upper bound. #411 reports both and neither alone: the
oracle flatters the model (nothing picks that sample at runtime) and the
single shot understates a sampler the paper never claims is a planner.

Settings default to NVIDIA's own -- ``temperature`` 0.6, ``top_p`` 0.98, K 6,
``max_generation_length`` 256, reasoning on -- from NVlabs/alpamayo's
inference notebook, since the paper (arXiv 2511.00088) pins none. The point of
this row is that it cannot be dismissed as a badly-run baseline.

Runs in the alpamayo venv (Python 3.12 / torch 2.8 / transformers 4.57.1):

    PYTHONPATH=src uv run --project third_party/alpamayo python \\
        scripts/dump_predictions_alpamayo_ncap.py \\
        --manifest /opt/dlami/nvme/ncap_v3/r1_framestore/manifests/alpamayo_r1/manifest.parquet \\
        --framestore-root /opt/dlami/nvme/ncap_v3/r1_framestore \\
        --poses-manifest /opt/dlami/nvme/ncap_v3/stage/manifest.parquet \\
        --roster /opt/dlami/nvme/ncap_v3/stage/roster.csv \\
        --pilot benchmarks/ncap_bench_v3/pilot_r1_16.csv \\
        --out preds_r1_pilot_seed0.parquet --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from badas_autonomy.core.models.adapters.alpamayo_r1 import (  # noqa: E402
    AlpamayoR1Adapter, DEFAULT_CKPT,
)
from badas_autonomy.core.models.adapters.r1_ncap_loader import (  # noqa: E402
    R1NcapCommitLoader,
)
from badas_autonomy.viz.adapters import write_prediction_dump  # noqa: E402

FUTURE_LEN = 64


def _jsonable(obj):
    """json.dumps default for whatever R1 puts in a chain-of-causation trace.

    The traces are model output, not a schema we control -- they have carried
    numpy arrays and scalars. Anything else falls back to its repr rather than
    raising, because this file is for reading, not for scoring.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    return repr(obj)


def pair_of(uuid: str) -> str:
    """``ncap-ccrs-30kph-ov0-crash`` -> ``ncap-ccrs-30kph-ov0``."""
    for suffix in ("-crash", "-nocrash"):
        if uuid.endswith(suffix):
            return uuid[: -len(suffix)]
    return uuid


def load_resume(path: str | None, keys: list[tuple[str, int]]):
    """Windows an earlier, interrupted job already dumped (#431).

    A dump checkpoints its parquet every ``--checkpoint-every`` windows, so a
    shard that dies keeps what it had. Passing that parquet here removes its
    windows from ``keys`` and carries its rows into this run's output
    untouched. Because the seed is reset per window, a window dumped by the
    earlier job is bit-for-bit what this job would have produced on the same
    hardware, so the resumed parquet equals an uninterrupted one. A missing
    file means nothing to resume, which is what a shard that never wrote one
    needs.
    """
    if not path or not Path(path).exists():
        if path:
            print(f"[dump] resume: {path} does not exist, starting fresh", flush=True)
        return keys, None
    prev = pd.read_parquet(path)
    done = set(zip(prev["uuid"], prev["window_idx"].astype(int)))
    left = [(u, int(w)) for u, w in keys if (u, int(w)) not in done]
    print(f"[dump] resume: {len(prev)} rows / {len(done)} windows from {path}; "
          f"{len(left)} of {len(keys)} windows left to dump", flush=True)
    return left, prev


def roster_keys(roster_path: str, pilot_path: str | None) -> list[tuple[str, int]]:
    roster = pd.read_csv(roster_path)
    if "include" in roster.columns:
        roster = roster[roster["include"].astype(bool)]
    if pilot_path:
        with open(pilot_path, newline="") as fh:
            pairs = {row["pair"] for row in csv.DictReader(fh)}
        before = len(roster)
        roster = roster[roster["uuid"].map(pair_of).isin(pairs)]
        if roster.empty:
            raise SystemExit(f"--pilot {pilot_path}: none of its pairs are in the roster")
        print(f"[dump] pilot: {len(pairs)} pairs -> {len(roster)} of {before} windows",
              flush=True)
    return list(roster[["uuid", "window_idx"]].drop_duplicates()
                .itertuples(index=False, name=None))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True,
                    help="manifests/alpamayo_r1/manifest.parquet -- frames")
    ap.add_argument("--framestore-root", required=True)
    ap.add_argument("--poses-manifest", required=True,
                    help="the BENCH's own window manifest, never the render's (#397)")
    ap.add_argument("--roster", required=True)
    ap.add_argument("--pilot", default=None,
                    help="benchmarks/ncap_bench_v3/pilot_r1_16.csv -- restrict to its pairs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-cameras", type=int, default=4, choices=[1, 2, 4, 6],
                    help="6 = Alpamayo-2 Super's trajectory profile (#431)")
    ap.add_argument("--model", default="r1", choices=["r1", "r15", "a2super"],
                    help="r15 = Alpamayo 1.5 through its adapter (#429); same loader, "
                         "same slots, same sampling call")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="R1 checkpoint (repo id)")
    # Alpamayo 1.5 pins (the SageMaker entrypoint resolves them to local snapshots).
    ap.add_argument("--checkpoint", help="Alpamayo 1.5 / 2 Super snapshot dir or repo id")
    ap.add_argument("--revision", help="Alpamayo 1.5 / 2 Super checkpoint commit SHA")
    ap.add_argument("--diffusion-steps", type=int, default=10,
                    help="Alpamayo-2 Super diffusion expert steps (upstream default 10)")
    ap.add_argument("--vlm-checkpoint", help="pinned Qwen3-VL config snapshot")
    ap.add_argument("--vlm-revision")
    ap.add_argument("--processor-checkpoint", help="pinned Qwen3-VL processor snapshot")
    ap.add_argument("--processor-revision")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default="alpamayo_r1_4cam")
    # NVIDIA's own inference defaults; see the module docstring.
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--max-generation-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", default=None, metavar="I/N")
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--resume-from", default=None,
                    help="an earlier job's parquet for this same shard: its windows are "
                         "skipped and its rows carried into --out (see load_resume)")
    ap.add_argument("--timing-out", default=None)
    ap.add_argument("--cot-out", default=None,
                    help="JSONL of the chain-of-causation trace per window; the "
                         "reasoning is the model's stated case for the plan and is "
                         "worth keeping when a row disagrees with ours")
    args = ap.parse_args()

    keys = roster_keys(args.roster, args.pilot)
    if args.shard:
        i_s, n_s = (int(x) for x in args.shard.split("/"))
        if not (0 <= i_s < n_s):
            raise SystemExit(f"--shard {args.shard}: need 0 <= I < N")
        keys = keys[i_s::n_s]
        print(f"[dump] shard {i_s}/{n_s}: {len(keys)} windows", flush=True)
    keys, resumed = load_resume(args.resume_from, keys)

    loader = R1NcapCommitLoader(args.manifest, args.framestore_root,
                               args.poses_manifest, n_cameras=args.n_cameras)
    common = dict(K=args.K, top_p=args.top_p, temperature=args.temperature,
                  max_generation_length=args.max_generation_length, device=args.device,
                  seed=args.seed)
    r15_opts = (args.checkpoint, args.revision, args.vlm_checkpoint, args.vlm_revision,
                args.processor_checkpoint, args.processor_revision, args.local_files_only)
    if args.model == "r15":
        from badas_autonomy.core.models.adapters.alpamayo_r15 import AlpamayoR15Adapter
        r15 = dict(n_cameras=args.n_cameras, revision=args.revision,
                   vlm_checkpoint=args.vlm_checkpoint, vlm_revision=args.vlm_revision,
                   processor_checkpoint=args.processor_checkpoint,
                   processor_revision=args.processor_revision,
                   local_files_only=args.local_files_only, external_inputs=True)
        if args.checkpoint is not None:
            r15["ckpt"] = args.checkpoint
        adapter = AlpamayoR15Adapter(**common, **r15)
    elif args.model == "a2super":
        # #431: the same commit grid through Alpamayo-2 Super, six cameras.
        from badas_autonomy.core.models.adapters.alpamayo2_super import (
            Alpamayo2SuperNcapAdapter,
        )
        if args.n_cameras not in (1, 6):
            ap.error("--model a2super runs the validated six-camera trajectory "
                     "profile (camera IDs [0, 1, 2, 3, 5, 6], --n-cameras 6) or front "
                     "only (--n-cameras 1, #459)")
        if any((args.vlm_checkpoint, args.vlm_revision, args.processor_checkpoint,
                args.processor_revision)):
            ap.error("Alpamayo-2 Super packages its own processor; the --vlm-*/--processor-* "
                     "pins apply only to --model r15")
        a2s = dict(revision=args.revision, local_files_only=args.local_files_only,
                   diffusion_steps=args.diffusion_steps, n_cameras=args.n_cameras)
        if args.checkpoint is not None:
            a2s["ckpt"] = args.checkpoint
        adapter = Alpamayo2SuperNcapAdapter(**common, **a2s)
    else:
        if any(r15_opts):
            ap.error("the pinned checkpoint options apply only to --model r15/a2super")
        adapter = AlpamayoR1Adapter(ckpt=args.ckpt, **common)
    adapter._ensure_loaded()
    print(f"[dump] {args.label} model={args.model} K={args.K} temp={args.temperature} "
          f"top_p={args.top_p} seed={args.seed} cams={args.n_cameras}", flush=True)

    out_rows: list[dict] = []
    timings: list[dict] = []
    cots: list[dict] = []
    tagged_to_source: dict[str, str] = {}

    def _flush(tag: str) -> None:
        if not out_rows:
            if resumed is not None:
                # Every window was already dumped: the output IS the resumed parquet.
                resumed.to_parquet(args.out)
                print(f"[dump] {tag}: wrote {args.out} ({len(resumed)} resumed rows, "
                      f"nothing new)", flush=True)
            else:
                print(f"[dump] {tag}: nothing to write yet", flush=True)
            return
        write_prediction_dump(args.out, out_rows, args.poses_manifest)
        # write_prediction_dump keys rows by the manifest's own (tagged) uuid;
        # the scorer's roster is keyed by the source scenario uuid.
        dfp = pd.read_parquet(args.out)
        dfp["uuid"] = dfp["uuid"].map(lambda u: tagged_to_source.get(u, u))
        if resumed is not None:
            dfp = pd.concat([resumed[dfp.columns], dfp], ignore_index=True)
        dfp.to_parquet(args.out)
        print(f"[dump] {tag}: wrote {args.out} ({len(out_rows)} new rows"
              f"{'' if resumed is None else f' + {len(resumed)} resumed'})", flush=True)

    t_start = time.time()
    n_missing = 0
    for i, (uuid, widx) in enumerate(keys, 1):
        widx = int(widx)
        key = (uuid, widx)
        if key not in loader:
            n_missing += 1
            print(f"[dump] [{i}/{len(keys)}] {uuid} c{widx:03d}: no rendered frames, skip",
                  flush=True)
            continue
        t0 = time.time()
        data = loader(uuid, widx)            # asserts commit_time and pose provenance
        out = adapter.sample_trajectories_from_inputs(data)
        elapsed = time.time() - t0

        tagged = str(data["clip_id"])
        tagged_to_source[tagged] = uuid
        pred = np.asarray(out["pred_xy"], dtype=np.float64)   # (K, 64, 2)
        if pred.shape[1:] != (FUTURE_LEN, 2):
            raise AssertionError(f"{key}: pred_xy {pred.shape}, expected (K, {FUTURE_LEN}, 2)")
        for k in range(pred.shape[0]):
            out_rows.append({
                "uuid": tagged, "window_idx": widx, "model": f"{args.label}_k{k}",
                "xy_anchor": pred[k], "goal_conditioned": False,
                "commit_time": data["commit_time_s"],
            })
        timings.append({"uuid": uuid, "window_idx": widx, "elapsed_s": elapsed,
                        "split": bool(out.get("split", False))})
        if args.cot_out:
            cots.append({"uuid": uuid, "window_idx": widx, "cot": out.get("cot", [])})
        print(f"[dump] [{i}/{len(keys)}] {uuid} c{widx:03d}: {elapsed:.2f}s", flush=True)
        if args.checkpoint_every and i % args.checkpoint_every == 0:
            _flush(f"checkpoint {i}/{len(keys)}")

    _flush("final")
    total_s = time.time() - t_start
    per = [t["elapsed_s"] for t in timings] or [0.0]
    n_split = sum(t["split"] for t in timings)
    print(f"[dump] {args.label}: {len(timings)} windows x {args.K} samples "
          f"({n_missing} unrendered skipped), {total_s:.1f}s total, "
          f"{sum(per) / len(per):.2f}s/window mean, {n_split} OOM-split windows", flush=True)

    if args.timing_out:
        Path(args.timing_out).write_text(json.dumps({
            "label": args.label, "seed": args.seed, "K": args.K,
            "n_windows": len(timings), "n_split_windows": n_split, "total_s": total_s,
            "resumed_from": args.resume_from if resumed is not None else None,
            "n_resumed_rows": 0 if resumed is None else int(len(resumed)),
            "mean_s_per_window": sum(per) / len(per), "per_window": timings,
        }, indent=2))
        print(f"[dump] wrote timing to {args.timing_out}", flush=True)
    if args.cot_out:
        # Never let an optional debug artefact fail a job whose real output is
        # already written. The first run of this script dumped all 83 windows,
        # wrote the parquet, and then exited 1 here because R1's traces carry
        # numpy arrays -- an hour of L40S time thrown away at the last line for
        # a file nothing scores.
        try:
            with open(args.cot_out, "w") as fh:
                for row in cots:
                    fh.write(json.dumps(row, default=_jsonable) + "\n")
            print(f"[dump] wrote {len(cots)} reasoning traces to {args.cot_out}",
                  flush=True)
        except Exception as exc:  # noqa: BLE001 -- deliberately everything
            print(f"[dump] reasoning traces NOT written ({exc!r}); the predictions "
                  f"parquet is unaffected", flush=True)


if __name__ == "__main__":
    main()
