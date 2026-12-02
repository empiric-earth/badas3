#!/usr/bin/env python3
"""Re-derive the "cameras" block of badas3/eval/datasets/data/lens_match.json from each dataset's own calibration.

    python derive_constants.py --nuscenes-meta RAW/nuscenes/meta/v1.0-trainval --av2 RAW/av2 --waymo-calibration DIR

Per set: the median, over the set's windows, of fx / width and fy / height of the front camera (pinhole; lens
distortion ignored).

  nuscenes   calibrated_sensor of CAM_FRONT of each window's scene (the metadata the benchmark fetch already holds)
  av2-*      <log>/calibration/intrinsics.feather, ring_front_center. Not part of the benchmark fetch: anonymous
             s3://argoverse, under the same log prefix
  waymo      validation/camera_calibration/<segment>.parquet, camera 1 (FRONT). Not part of the benchmark fetch: same
             bucket and credential as camera_image

A set whose calibration is not given is skipped. Prints the JSON block; compare it with the shipped file.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from badas3.eval.datasets import base

WAYMO = "[CameraCalibrationComponent]."


def window_ids(set_name):
    return [r["uuid"] for r in pq.read_table(str(base.ids_file(f"{set_name}.ids.parquet"))).to_pylist()]


def median(values):
    return round(float(np.median(values)), 4)


def nuscenes(meta_dir):
    def load(name):
        return json.load(open(Path(meta_dir) / f"{name}.json"))
    channel = {s["token"]: s["channel"] for s in load("sensor")}
    front = {c["token"]: c for c in load("calibrated_sensor") if channel[c["sensor_token"]] == "CAM_FRONT"}
    first_sample = {s["name"]: s["first_sample_token"] for s in load("scene")}
    by_sample = {}
    for sd in load("sample_data"):
        if sd["is_key_frame"] and sd["calibrated_sensor_token"] in front:
            by_sample.setdefault(sd["sample_token"], (front[sd["calibrated_sensor_token"]]["camera_intrinsic"], sd["width"], sd["height"]))
    cams = [by_sample[first_sample[u.split(":")[1]]] for u in window_ids("nuscenes")]
    return dict(camera="CAM_FRONT", w=cams[0][1], h=cams[0][2], fx_over_w=median([k[0][0] / w for k, w, _ in cams]),
                fy_over_h=median([k[1][1] / h for k, _, h in cams]), n=len(cams))


def av2(root, set_name):
    import pyarrow.feather as feather
    cams = []
    for uuid in window_ids(set_name):
        found = glob.glob(str(Path(root) / "**" / uuid.split(":")[1] / "calibration" / "intrinsics.feather"), recursive=True)
        if found:
            cams.append(next(r for r in feather.read_table(found[0]).to_pylist() if r["sensor_name"] == "ring_front_center"))
    if not cams:
        return None
    return dict(camera="ring_front_center", w=cams[0]["width_px"], h=cams[0]["height_px"],
                fx_over_w=median([c["fx_px"] / c["width_px"] for c in cams]),
                fy_over_h=median([c["fy_px"] / c["height_px"] for c in cams]), n=len(cams))


def waymo(calibration_dir):
    cams = []
    for uuid in window_ids("waymo"):
        rows = pq.read_table(os.path.join(calibration_dir, uuid.rsplit(":", 1)[0] + ".parquet")).to_pylist()
        cams.append(next(r for r in rows if r["key.camera_name"] == 1))
    return dict(camera="FRONT", w=cams[0][WAYMO + "width"], h=cams[0][WAYMO + "height"],
                fx_over_w=median([c[WAYMO + "intrinsic.f_u"] / c[WAYMO + "width"] for c in cams]),
                fy_over_h=median([c[WAYMO + "intrinsic.f_v"] / c[WAYMO + "height"] for c in cams]), n=len(cams))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nuscenes-meta", help="RAW/nuscenes/meta/v1.0-trainval")
    ap.add_argument("--av2", help="a directory holding <log>/calibration/intrinsics.feather")
    ap.add_argument("--waymo-calibration", help="a directory of validation/camera_calibration/<segment>.parquet")
    a = ap.parse_args()
    out = {}
    if a.nuscenes_meta:
        out["nuscenes"] = nuscenes(a.nuscenes_meta)
    if a.av2:
        for set_name in ("av2-sensor", "av2-tbv"):
            cam = av2(a.av2, set_name)
            if cam:
                out[set_name] = cam
    if a.waymo_calibration:
        out["waymo"] = waymo(a.waymo_calibration)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
