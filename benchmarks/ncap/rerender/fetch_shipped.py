#!/usr/bin/env python3
"""The shipped frames and clips of the sampled windows, out of the HF mirror's tars.

    python benchmarks/ncap/rerender/fetch_shipped.py \
        --hf <snapshot of nexar-ai/badas3-bench-ncap-crash-avoidance@v1.6-cvpr> --out <work>/shipped

The 75 deg store ships as two tars: `dashcam75_straight` (prefix `framestore/`, the 256 straight
pairs) and `dashcam75_junction` (prefix `junction_scp/`, the 100 CCCscp/CMCscp pairs). Both land in
`<out>/framestore/`, beside `<out>/dashcam_3cam150_framestore/`, which is the layout `check.py` and
the control in `run.sh`'s dump stage read. Per sampled window: its `frames/<uuid>/` (without the
physicalai and simwam rigs, which no row here reads) and, from the 75 deg store, its
`manifests/ours_clips/` mp4s.
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

TARS = {"dashcam75_straight": ("framestore", "framestore"),
        "dashcam75_junction": ("junction_scp", "framestore"),
        "dashcam_3cam150": ("dashcam_3cam150_framestore", "dashcam_3cam150_framestore")}
SKIP = ("physicalai", "simwam_384x672")


def wanted(parts: list[str], uuids: set[str]) -> bool:
    """parts: the member path after `ncap-twins/v3/<store>/`."""
    if parts[0] == "frames":
        return len(parts) > 2 and parts[1] in uuids and parts[2] not in SKIP
    if parts[:2] == ["manifests", "ours_clips"] and len(parts) == 3:
        return parts[2].rsplit("_c", 1)[0] in uuids
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hf", required=True, type=Path, help="local snapshot of the ncap HF repo")
    ap.add_argument("--sample", type=Path, default=Path(__file__).with_name("sample.json"))
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    uuids = set(json.loads(a.sample.read_text())["uuids"])
    for tar, (src, dst) in TARS.items():
        prefix = f"ncap-twins/v3/{src}/"
        n = 0
        with tarfile.open(a.hf / "data" / f"{tar}.tar") as t:
            for m in t:
                if not m.isfile() or not m.name.startswith(prefix):
                    continue
                parts = m.name[len(prefix):].split("/")
                if any(p in ("", ".", "..") for p in parts):
                    raise SystemExit(f"{tar}: refusing member {m.name!r}")
                if not wanted(parts, uuids):
                    continue
                target = a.out / dst / Path(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(t.extractfile(m).read())
                n += 1
        print(f"{tar}: {n} files -> {a.out / dst}")
    for store in sorted({dst for _, dst in TARS.values()}):
        frames = a.out / store / "frames"
        missing = sorted(uuids - ({p.name for p in frames.iterdir()} if frames.exists() else set()))
        if missing:
            raise SystemExit(f"{store}: {len(missing)} sampled windows not in the tars: {missing[:5]}")


if __name__ == "__main__":
    main()
