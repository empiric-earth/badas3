"""Score BADAS-3.0 on a benchmark set, writing result files in the harness schemas.

    python -m badas3.eval run --set nuscenes --root OUT --task trajectory --speed-source head --out results/traj_head_nuscenes.json

Every task reads a set prepared locally (`python -m badas3.eval prepare`); nothing third-party is downloaded here.

Tasks
  trajectory    badas3.eval.tasks.trajectory: K=6 futures per V3 window, modes ordered by logit, transformed
                to the window frame, oracle minADE/minFDE; writes <out>.json (summary), <out>.jsonl
                (per-window ledger) and predictions.jsonl. Level 2 of benchmarks/future_trajectory/;
                --model defaults to nexar-ai/badas-3.0 at tag 3.10.0 (--revision; model.safetensors sha256-checked), run by this checkout's code.
  ego_pose_2s   ego_bench/run.py + adapters/badas.py on 2 s windows (V3 sets, ClipWindows sources,
                KITTI): the pose head's 20-pose track interpolated at the true frame times, ATE under
                none / se3 / sim3; writes {"<set>/<method>": {...}} like the harness.
  ego_pose_long ego_bench 15 s segments: end-anchored 2 s windows at 0.5 s stride assembled by the
                stitcher (adapters/stitcher.py) or by rigid overlap chaining (adapters/badas.py); with a BADAS-3.1
                model only `--assembly motionstream` (the segment streamed, MotionStream's online past path;
                badas3/motionstream.py; the release's long_ego, or --motionstream PATH).
  ncap          the Euro NCAP crash-avoidance bench: the BADAS row's plans on the shipped twin windows,
                scored with the vendored scorer (benchmarks/ncap/). `--root` is the HF snapshot, `--out` a
                directory; see tasks/ncap.py and docs/EVALUATION.md.
  dca           DCA-Bench: the two BADAS rows' plans (K-way pick, head's own pick) on 100 real collisions,
                one fp16 forward per clip, scored with the vendored scorer (benchmarks/dca/). `--root` is the
                HF snapshot or the set `prepare dca` wrote, `--out` a directory; see tasks/dca.py.
  speed         badas3.eval.tasks.speed: v0 at the anchor of every 2 s ego-pose window, the speed head zero-shot
                (badas:speed_head) and few-shot (badas:speed_fewshot, k from the first 10 windows); MAE, scale
                bias and the rest of metrics.speed_v0_aggregate. Baselines: `python -m badas3.eval score`.
  kitti_full    full KITTI drives: stitcher assembly over the whole sequence, poses written in the
                devkit's 3x4 format and scored with the devkit port (t_rel, r_rel, ATE).

Speed source (the BADAS ladder): head = the model's own speed (badas:camera, camera v0);
sensor = finite difference of the last two GT poses (badas:oracle, sensor v0); fewshot = head
scaled by one factor k. By default k is fitted on the first N = 10 usable windows of the set (tasks.calibrate_fewshot,
badas3.calibration.gated_ratio_k); those windows are not scored. The pairs are (head speed, sensor speed) at the anchor
for the speed and trajectory tasks and (distance of the row's own zero-shot track, true distance) for the ego-pose
tasks. `--speed-factor K` gives k as a number, and `--profile P.json` (a saved badas3.profile.SourceProfile,
`profile fit`) supplies it from a file: nothing is fitted and no window is set aside. Every way goes through one
object, the source profile of the run (tasks.source_profile, tasks.fewshot_factor), which every result records whole,
with the factor's record (rule, k, k_hat, se, n, gate_closed, pairs, windows; or rule "fixed").
`--past-pose` feeds the 20-pose ego history (the "video + ego history" row).

Precision: fp32 by default. `--dtype bf16` runs the backbone under bf16 autocast with fp32 heads,
which is how every golden BADAS row was produced.

BADAS-3.1: `--model` given a BADAS-3.1 checkpoint (config.json with the `b31` field) runs every task with it; a window
is the stream's cold-start window over its 16 frames (BADAS-3.0's window forward with the 3.1 weights). See
docs/EVALUATION.md, "BADAS-3.1".
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Sequence

from .model import PACKAGE_REPO, TRAJECTORY_WEIGHTS_REVISION, BADAS3Runner  # noqa: F401  (the runner, for callers of the tasks)
from .tasks.ego_pose import run_ego_pose_2s, run_ego_pose_long, run_kitti_full
from .tasks.speed import run_speed
from .tasks.trajectory import run_trajectory


@dataclass
class RunConfig:
    model: str
    set_name: str
    root: str
    task: str = "trajectory"
    speed_source: str = "head"
    past_pose: bool = False
    out: str = "result.json"
    limit: Optional[int] = None
    device: str = "cuda:0"
    dtype: str = "fp32"
    batch_size: int = 8
    fewshot_n: int = 10
    source: str = "auto"                     # v3 | clips | kitti | auto
    clip_glob: Optional[str] = None
    ego_suffix: str = ".egomotion.offline.parquet"
    per_clip: int = 2
    seq_s: Optional[float] = None
    assembly: str = "stitcher"               # stitcher | chain | motionstream (long task)
    motionstream: Optional[str] = None       # long task, assembly motionstream: its weights (directory or checkpoint)
    stride_frames: int = 4                   # anchors every 0.5 s at 8 Hz (stitcher recipe)
    predictions_dir: Optional[str] = None
    resume: bool = False
    dataset_label: Optional[str] = None
    kitti_seqs: str = "01,02,03,04,05,06,07,08,09,10"
    kitti_stride: int = 10                   # anchors every 1.0 s at 10 Hz (the golden full-drive recipe)
    kitti_pad: bool = True                   # replicate-pad KITTI's 3.3:1 frames to 16:9 before the squash
    lens_match: Optional[float] = None       # sequence sets (ego_pose_long): lens-matched presentation of the native frames
    speed_factor: Optional[float] = None     # fewshot: a known factor instead of a fit (recorded as rule "fixed")
    fewshot_min: int = 0                     # usable pairs a fit needs (0: the benchmark protocol; profile fit: 10)
    profile: Optional[str] = None            # a saved source profile: its presentation and factors, nothing is fitted
    fit_only: bool = False                   # stop after the calibration and return the profile (profile fit)
    tf32: bool = False
    # ncap task only
    row: Optional[str] = None                # badas3_3_2_0 | badas3_3_2_0_3cam150
    revision: Optional[str] = None           # HF revision of the model package
    scorer: Optional[str] = None             # the vendored scorer's upstream/ directory
    cb_python: Optional[str] = None          # interpreter for the scorer scripts
    stages: Optional[str] = None             # dump,score
    work: Optional[str] = None
    clips: Optional[str] = None
    stage: Optional[str] = None
    manifest: Optional[str] = None
    windows: Optional[str] = None
    workers: int = 4
    # dca task only
    roster: Optional[str] = None             # roster.csv (default <root>/roster.csv)
    hf_repo: Optional[str] = None            # fetch stage: the dataset repo
    hf_revision: Optional[str] = None        # fetch stage: its tag or commit
    expect_commit: Optional[str] = None      # trajectory fetch stage: the commit hf_revision must resolve to


# ============================================================================ CLI
def run_ncap(cfg: RunConfig) -> dict:
    from .tasks.ncap import run_ncap as _run
    return _run(cfg)


def run_dca(cfg: RunConfig) -> dict:
    from .tasks.dca import run_dca as _run
    return _run(cfg)


TASKS = {"trajectory": run_trajectory, "ego_pose_2s": run_ego_pose_2s, "ego_pose_long": run_ego_pose_long,
         "kitti_full": run_kitti_full, "speed": run_speed, "ncap": run_ncap, "dca": run_dca}


def add_run_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", help="from_pretrained directory or hub id (required; ncap, dca: nexar-ai/badas-3.0; "
                                    "trajectory: nexar-ai/badas-3.0 at tag 3.10.0 when omitted)")
    ap.add_argument("--set", dest="set_name", help="benchmark set name, directory under --root (required except for ncap and dca)")
    ap.add_argument("--root", required=True, help="root holding <set>/ (or the set directory itself); ncap, dca: the HF snapshot")
    ap.add_argument("--task", choices=sorted(TASKS), default="trajectory")
    ap.add_argument("--speed-source", choices=["head", "sensor", "fewshot"], default="head",
                    help="head (the model's own speed), sensor (from the GT poses), or fewshot (head x one factor: fitted "
                         "on the first --fewshot-n usable windows, or --speed-factor, or the factor of --profile)")
    ap.add_argument("--past-pose", action="store_true", help="feed the 20-pose ego history (trajectory task)")
    ap.add_argument("--out", required=True, help="result JSON (ncap, dca: an output directory)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], help="default fp32; bf16 for ncap, the harness precision")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--fewshot-n", type=int, default=10, help="fewshot: usable calibration windows to fit on (10; not scored)")
    ap.add_argument("--speed-factor", type=float, metavar="K",
                    help="fewshot: a known speed factor instead of a fit: speed used = K x head speed; nothing is fitted "
                         "and no window is set aside (not with --profile)")
    ap.add_argument("--profile", help="a saved source profile (python -m badas3.eval profile fit): the presentation and the "
                                      "few-shot factors come from it, nothing is fitted and no window is set aside")
    ap.add_argument("--source", choices=["auto", "v3", "clips", "kitti"], default="auto")
    ap.add_argument("--clip-glob", help="ClipWindows video glob (default <root>/<set>/*.mp4)")
    ap.add_argument("--ego-suffix", default=".egomotion.offline.parquet", help="GT file suffix beside each clip (_pose.npz for waymo/nexar long)")
    ap.add_argument("--per-clip", type=int, default=2)
    ap.add_argument("--seq-s", type=float, help="long task: segment length (default 15)")
    ap.add_argument("--assembly", choices=["stitcher", "chain", "fusion", "rate_fusion", "motionstream"], default="stitcher",
                    help="long task: stitcher, chain or motionstream (BADAS-3.1 + --motionstream); kitti_full: stitcher "
                         "(package assembler), chain (kitti_bench), fusion (control-space, C2) or rate_fusion "
                         "(kitti_fast_eval, the published stitcher rows)")
    ap.add_argument("--motionstream", metavar="PATH", help="long task, --assembly motionstream: MotionStream weights "
                                                           "(a save_pretrained directory, hub repo or checkpoint file); "
                                                           "default: the release's long_ego beside the checkpoint")
    ap.add_argument("--stride-frames", type=int, default=4)
    ap.add_argument("--predictions-dir")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dataset-label")
    ap.add_argument("--kitti-seqs", default="01,02,03,04,05,06,07,08,09,10")
    ap.add_argument("--kitti-stride", type=int, default=10)
    ap.add_argument("--no-kitti-pad", dest="kitti_pad", action="store_false", help="feed the raw 3.3:1 squash instead of the 16:9 padded frames")
    ap.add_argument("--lens-match", type=float, metavar="TARGET", help="ego_pose_long on a native-resolution sequence set: present each frame "
                    "lens-matched (focal / width = TARGET, 0.60) before the resize; window sets are lens-matched by `prepare` instead")
    ap.add_argument("--tf32", action="store_true")
    g = ap.add_argument_group("ncap task")
    g.add_argument("--row", help="badas3_3_2_0 (dashcam 75 deg) or badas3_3_2_0_3cam150 (150 deg)")
    g.add_argument("--revision", help="HF revision of the model package (tag or commit)")
    g.add_argument("--scorer", help="the vendored scorer's upstream/ directory (default: benchmarks/ncap/harness/upstream/ of the checkout)")
    g.add_argument("--cb-python", dest="cb_python", help="interpreter for the scorer scripts (numpy, pandas, scipy, shapely; default this one)")
    g.add_argument("--stages", help="dump, score or dump,score (default both)")
    g.add_argument("--work", help="scratch for the extracted stage and clips, and the control cache (default <out>/work)")
    g.add_argument("--clips", help="the directory of the row's clips (default <work>/clips/<rig>, extracted from the snapshot's tars when absent)")
    g.add_argument("--manifest", help="dump manifest (default <root>/predictions/dump_manifest.parquet)")
    g.add_argument("--windows", help="windows.csv with the commit times (default <stage>/windows.csv)")
    g.add_argument("--stage", help="the stage directory (default extracted from the snapshot's stage.tar into <work>)")
    g.add_argument("--workers", type=int, default=4, help="scorer processes")
    d = ap.add_argument_group("dca task (also --revision, --scorer, --cb-python, --stages, --limit; stages fetch,dump,score,row)")
    d.add_argument("--roster", help="roster.csv with uuid, anchor_t, horizon_s, v0_ms (default <root>/roster.csv)")
    d.add_argument("--hf-repo", dest="hf_repo", help="fetch stage: the dataset repo (default nexar-ai/badas3-bench-dca)")
    d.add_argument("--hf-revision", dest="hf_revision", help="fetch stage: its tag or commit (dca default main)")
    d.add_argument("--expect-commit", dest="expect_commit", metavar="40-HEX",
                   help="fetch stage (dca): exit before any download unless --hf-revision resolves to this commit")


def config_from_args(a: argparse.Namespace) -> RunConfig:
    fields = set(RunConfig.__dataclass_fields__)
    kw = {k: v for k, v in vars(a).items() if k in fields}
    ncap = kw.get("task") in ("ncap", "dca")        # both default to the packaged model and need no --set
    if kw.get("model") is None:
        if kw.get("task") == "trajectory":          # the audit path: the packaged model at the weights the K-way rows ran
            kw["model"] = PACKAGE_REPO
            kw["revision"] = kw.get("revision") or TRAJECTORY_WEIGHTS_REVISION
        elif not ncap:
            raise SystemExit("error: --model is required")
        else:
            kw["model"] = PACKAGE_REPO
    if kw.get("set_name") is None:
        if not ncap:
            raise SystemExit("error: --set is required")
        kw["set_name"] = kw["task"]
    if kw.get("dtype") is None:
        kw["dtype"] = "bf16" if kw.get("task") == "ncap" else "fp32"
    if kw.get("task") == "ncap" and kw.get("row") is None:
        raise SystemExit("error: --row is required for --task ncap")
    if kw.get("speed_factor") is not None:
        if kw.get("profile"):
            raise SystemExit("error: --profile carries the factors; drop --speed-factor")
        if kw.get("speed_source") != "fewshot" and kw.get("task") != "speed":   # speed: both rows in one run
            raise SystemExit("error: --speed-factor is the factor of --speed-source fewshot")
    return RunConfig(**kw)


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_args(ap)
    cfg = config_from_args(ap.parse_args(argv))
    return TASKS[cfg.task](cfg)


if __name__ == "__main__":
    main()
