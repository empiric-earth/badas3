"""CLI: python -m badas3.eval {datasets,fetch,verify,prepare,run,risk,score,predict,golden,reproduce,...} ...

    python -m badas3.eval fetch   av2 --raw RAW --set av2-tbv [--poses-only]        # official source -> RAW
    python -m badas3.eval prepare av2 --raw RAW --out OUT --set av2-tbv --ffmpeg BIN  # RAW + published ids -> OUT/av2-tbv
    python -m badas3.eval run --task trajectory --set av2-tbv --root OUT --out r.json # score the prepared set
    python -m badas3.eval reproduce trajectory --raw RAW --work WORK --level rescore  # the whole chain vs results/

    python -m badas3.eval score speed --set av2-tbv --root OUT --out s.json             # our published v0 predictions vs your GT
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence


def _path(s: str):
    from pathlib import Path
    return Path(s).expanduser().absolute()


def _kv(items: Optional[Sequence[str]]) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--opt expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def _adapter(name: str):
    from .datasets import get_adapter
    try:
        return get_adapter(name)
    except KeyError as e:
        raise SystemExit(e.args[0])


def _adapter_sets(a: argparse.Namespace):
    ad = _adapter(a.adapter)
    sets = [a.set] if a.set else list(ad.sets)
    for s in sets:
        ad.check_set(s)
    return ad, sets


def cmd_fetch(a: argparse.Namespace) -> None:
    ad, sets = _adapter_sets(a)
    for s in sets:
        try:
            ad.fetch(a.raw, s, a.poses_only, **_kv(a.opt))
        except NotImplementedError as e:    # a manual download: the instructions, not a traceback
            raise SystemExit(str(e))


def cmd_verify(a: argparse.Namespace) -> None:
    ad, sets = _adapter_sets(a)
    ok = True
    for s in sets:
        v = ad.check(a.raw, s, a.poses_only)
        for p in v["problems"][:20]:
            print(f"   {p}")
        print(f"{s}: {'every upstream file matches its pins' if v['ok'] else str(len(v['problems'])) + ' problems'} "
              f"({len(v['touched'])} checked, {v['wall_s']} s)")
        if a.report:
            json.dump(v, open(a.report, "w"), indent=1)
        ok &= v["ok"]
    if not ok:
        raise SystemExit(1)


def cmd_prepare(a: argparse.Namespace) -> None:
    if a.profile and a.lens_match is not None:
        raise SystemExit("prepare: --lens-match (the set's built-in profile) and --profile both name the presentation; give one")
    opts = dict(ffmpeg=a.ffmpeg, ids=a.ids, limit=a.limit, work=a.work, overwrite=a.overwrite,
                reference=a.reference,                                   # dca: the clips to report PSNR against
                stride=a.stride, labels=a.labels,                        # video: window stride, risk labels
                lens_match=a.lens_match)                                 # window sets: the built-in profile at this target
    if a.profile:                                                        # a saved source profile: its presentation
        from ..profile import SourceProfile
        opts["profile"] = SourceProfile.load(a.profile)
    rep = _adapter(a.adapter).prepare_set(a.raw, a.out, a.set, a.poses_only, **opts)
    if not rep.exact:
        raise SystemExit(f"prepare {a.set}: {rep.built}/{rep.expected} windows; not exact (see {a.out}/{a.set}/prepare_report.json)")


def cmd_datasets(a: argparse.Namespace) -> None:
    from .datasets import REGISTRY, get_adapter
    for name in sorted(REGISTRY):
        ad = get_adapter(name)
        print(f"{name}: sets {', '.join(ad.sets)}\n  source: {ad.source}\n  access: {ad.access}\n  licence: {ad.licence}\n")


def cmd_run(a: argparse.Namespace) -> None:
    from .run import TASKS, config_from_args
    cfg = config_from_args(a)
    summary = TASKS[cfg.task](cfg)
    if isinstance(summary, dict):   # a run in which no window scored is a failure, not a result
        n = summary.get("n_ok", summary.get("n_windows_scored"))
        if n is not None and int(n) == 0:
            skipped = summary.get("skipped") or []
            raise SystemExit(f"run {cfg.task}: no window scored (n_skip={summary.get('n_skip', len(skipped))}); "
                             f"first error: {skipped[0] if skipped else 'none recorded'}")


def cmd_golden(a: argparse.Namespace) -> None:
    from .golden import build_golden
    datasets = json.load(open(a.datasets)) if a.datasets else None
    models_config = json.load(open(a.models_config)) if a.models_config else None
    g = build_golden(a.results, a.benchmark, a.out, datasets, models_config)
    print(f"[golden] {len(g['models'])} models, {sum(len(v['results']) for v in g['models'].values())} cells -> {a.out}")


def cmd_validate(a: argparse.Namespace) -> None:
    from .formats import validate_set
    print(json.dumps(validate_set(a.root, a.n_clips), indent=1))


def cmd_kitti_score(a: argparse.Namespace) -> None:
    """Score KITTI pose files (<seq>.txt, devkit format) against the official poses."""
    import os
    import numpy as np
    from .metrics import KittiDevkitScorer
    sc = KittiDevkitScorer()
    res = {}
    for f in sorted(os.listdir(a.pred)):
        if not f.endswith(".txt"):
            continue
        seq = f[:-4]
        gt = sc.load_poses_txt(os.path.join(a.gt, f))
        pr = sc.load_poses_txt(os.path.join(a.pred, f))
        res[seq] = sc.score(gt, pr)
        print(f"{seq}: t_rel {res[seq]['t_rel_pct']:.2f}%  r_rel {res[seq]['r_rel_deg_per_100m']:.2f} deg/100m  ATE {res[seq]['ate_m']:.1f} m")
    if res:
        m = np.array([[r["t_rel_pct"], r["r_rel_deg_per_100m"], r["ate_m"]] for r in res.values()])
        print(f"mean: t_rel {m[:, 0].mean():.2f}%  r_rel {m[:, 1].mean():.2f}  ATE {m[:, 2].mean():.1f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m badas3.eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    from .datasets import REGISTRY as ADAPTERS
    for cmd, fn, hlp in (("fetch", cmd_fetch, "download a dataset's pinned files from its official source"),
                         ("verify", cmd_verify, "check the downloaded files against the published pins"),
                         ("prepare", cmd_prepare, "verify, then write the BADAS format for a published id list")):
        p = sub.add_parser(cmd, help=hlp)
        p.add_argument("adapter", help=f"{', '.join(sorted(ADAPTERS))}, or your own adapter as module:Class")
        p.add_argument("--raw", required=True, type=_path, help="the upstream files, laid out as the provider names them")
        p.add_argument("--set", required=cmd == "prepare", help="one set of the adapter (fetch, verify: default every set)")
        p.add_argument("--poses-only", action="store_true", help="only what the poses need: no clip frames, no clips")
        if cmd == "fetch":
            p.add_argument("--opt", action="append", metavar="KEY=VALUE",
                           help="adapter option: nuscenes kinds=meta,blobs_camera; waymo gcloud=<pinned bin/gcloud>, work=DIR")
        if cmd == "verify":
            p.add_argument("--report", help="write the result as JSON here")
        if cmd == "prepare":
            p.add_argument("--out", required=True, type=_path, help="output root; the set is written to <out>/<set>/")
            p.add_argument("--ffmpeg", help="the encoder binary (default $IMAGEIO_FFMPEG_EXE, else imageio-ffmpeg's; never PATH); "
                                                         "not needed with --poses-only")
            p.add_argument("--work", type=_path, help="scratch for indices and extracted sources (default <out>/_work)")
            p.add_argument("--ids", type=_path, help="another id list (default the published ids/<set>.ids.parquet); one with "
                                                      "present_pose_ego/future_pose_ego columns is also compared pose for pose")
            p.add_argument("--limit", type=int, help="first N ids only (smoke runs)")
            p.add_argument("--overwrite", action="store_true", help="re-encode clips that already exist")
            p.add_argument("--lens-match", type=float, metavar="TARGET",
                           help="present each frame lens-matched before the square resize: 16:9 canvas with focal / width = TARGET "
                                "(0.60, the Nexar training camera; the set's built-in source profile). Default: off, the plain squash")
            p.add_argument("--profile", type=_path, help="a saved source profile (profile fit): present each frame as it says")
            p.add_argument("--reference", type=_path, help="dca: the mirror's NRE clips (videos/), to report PSNR against")
            p.add_argument("--stride", type=float, help="video: seconds between windows, the last ending at the last frame (1.0)")
            p.add_argument("--labels", type=_path, help="video: clip_id,target,time_of_event CSV (enables the risk task)")
        p.set_defaults(fn=fn)
    sub.add_parser("datasets", help="describe every dataset adapter: sets, official source, access, licence").set_defaults(fn=cmd_datasets)

    r = sub.add_parser("run", help="score a model on a set")
    try:
        from .run import add_run_args
    except ModuleNotFoundError as e:   # fetch and prepare run without torch; run needs it
        missing = e.name
        r.add_argument("rest", nargs=argparse.REMAINDER)
        r.set_defaults(fn=lambda a: sys.exit(f"run needs {missing}, which is not installed in this interpreter"))
    else:
        add_run_args(r)
        r.set_defaults(fn=cmd_run)

    g = sub.add_parser("golden", help="assemble golden.json from result files")
    g.add_argument("--results", required=True)
    g.add_argument("--benchmark", choices=["future_trajectory", "ego_pose_2s", "ego_pose_full_video"], required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--datasets")
    g.add_argument("--models-config")
    g.set_defaults(fn=cmd_golden)

    v = sub.add_parser("validate", help="check a V3 set against the window contract")
    v.add_argument("root")
    v.add_argument("--n-clips", type=int, default=3)
    v.set_defaults(fn=cmd_validate)

    k = sub.add_parser("kitti-score", help="devkit-score KITTI pose files")
    k.add_argument("--pred", required=True, help="directory of <seq>.txt predicted poses")
    k.add_argument("--gt", required=True, help="directory of official <seq>.txt poses")
    k.add_argument("--out")
    k.set_defaults(fn=cmd_kitti_score)

    from .profile import add_commands as add_profile_commands
    add_profile_commands(sub)
    from .reproduce import add_commands, cmd_risk     # reproduce, risk, score, predict
    add_commands(sub)
    from .envs import add_commands as add_env_commands
    add_env_commands(sub)

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["risk"]:            # argparse.REMAINDER does not take a leading option (risk --help)
        return cmd_risk(argparse.Namespace(rest=argv[1:]))
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
