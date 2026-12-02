#!/usr/bin/env python3
"""Table of the cells written by run.sh: trajectory minADE6 / minFDE6 / top-1 ADE at 6.4 s, speed v0 MAE, 2 s ego-pose ATE.

    python summarize.py WORK/runs_lens_matched        prints the table and writes summary.json beside the cells
"""
import glob
import json
import os
import sys


def trajectory_rows(out):
    for path in sorted(glob.glob(f"{out}/trajectory_*_*.json")):
        row, set_name = os.path.basename(path)[len("trajectory_"):-len(".json")].split("_", 1)
        cell = json.load(open(path))
        m = cell["metrics"]
        yield (set_name, f"trajectory, {row}", cell["n_ok"],
               f"minADE6 {m['minade6_6.4s']:.3f} m  minFDE6 {m['minfde6_6.4s']:.3f} m  top-1 ADE {m['ade1_6.4s']:.3f} m")


def speed_rows(out):
    for path in sorted(glob.glob(f"{out}/speed_*.json")):
        for key, v in json.load(open(path)).items():
            if not key.startswith("_"):
                set_name, method = key.split("/")
                yield set_name, method, v["n"], f"MAE {v['mae_mps']:.3f} m/s  scale {v['scale_bias']:.3f}"


def ego_rows(out):
    for path in sorted(glob.glob(f"{out}/ego_pose_2s_*.json")):
        for key, v in json.load(open(path)).items():
            if not key.startswith("_"):
                set_name, method = key.split("/")
                yield (set_name, f"ego pose 2 s, {method}", v["n"],
                       f"median ATE {v['ate_none']['median']:.3f} m  (se3 {v['ate_se3']['median']:.3f}, sim3 {v['ate_sim3']['median']:.4f})")


def main(out):
    rows = sorted([*trajectory_rows(out), *speed_rows(out), *ego_rows(out)])
    for set_name, row, n, text in rows:
        print(f"{set_name:11s} {row:32s} n={n:4d}  {text}")
    with open(f"{out}/summary.json", "w") as f:
        json.dump([dict(set=s, row=r, n=n, text=t) for s, r, n, t in rows], f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
