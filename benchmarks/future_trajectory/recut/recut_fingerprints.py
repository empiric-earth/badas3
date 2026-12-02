#!/usr/bin/env python3
"""Operator only (reads the shipped clips of the private mirror). Fingerprint the shipped future_trajectory v3 cut: per-member sha256 tables and the encoder of every clip.

    # operator only: the shipped tars of the private mirror (data/v3/<set>.tar), fetched by hand
    python benchmarks/future_trajectory/recut/recut_fingerprints.py bench/_hf/<operator-repo>/data/v3           # write
    python benchmarks/future_trajectory/recut/recut_fingerprints.py bench/_hf/<operator-repo>/data/v3 --check   # compare, exit 1 on a difference

Reads <set>.tar and <set>.manifest.parquet for the six public sets without unpacking and writes, under
badas3/eval/datasets/ids/: <set>.clips.sha256 (every regular tar member, `sha256sum -c` format, paths as
in the tar) and encoder_fingerprint.json (the distinct container encoder tags, codecs and x264 SEI strings per set).
The mp4 parse is pure Python: no ffmpeg is called, so the answer cannot depend on the local ffmpeg build.
"""
import argparse, collections, hashlib, json, os, sys, tarfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from badas3.eval.datasets.encoder import mp4_fingerprint  # noqa: E402  (pure Python, no torch)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "badas3", "eval", "datasets", "ids")
HF_TAG = json.load(open(os.path.join(OUT, "encoder_fingerprint.json")))["hf_tag"]   # the mirror the tars were fetched from
SETS = ["nuscenes", "av2-sensor", "av2-tbv", "waymo", "gold-eval-644", "chunk99-eval-100"]
def sha_size(path):
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c); n += len(c)
    return h.hexdigest(), n


def fingerprint_set(data, s):
    lines, fp = [], collections.Counter()
    with tarfile.open(os.path.join(data, f"{s}.tar")) as t:
        for m in t:
            if not m.isfile(): continue
            b = t.extractfile(m).read()
            lines.append(f"{hashlib.sha256(b).hexdigest()}  {m.name}\n")
            if m.name.endswith(".mp4"): fp[json.dumps(mp4_fingerprint(b), sort_keys=True)] += 1
    lines.sort(key=lambda l: l[66:])
    values = [dict(json.loads(k), n_clips=v) for k, v in sorted(fp.items(), key=lambda kv: -kv[1])]
    return "".join(lines), {"n_clips": sum(fp.values()), "distinct": values}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="directory holding <set>.tar and <set>.manifest.parquet (data/v3 of the HF repo)")
    ap.add_argument("--check", action="store_true", help="compare with the committed files instead of writing them")
    a = ap.parse_args()
    bad, fps = [], {}
    for s in SETS:
        table, fps[s] = fingerprint_set(a.data, s)
        path = os.path.join(OUT, f"{s}.clips.sha256")
        if a.check:
            if not os.path.exists(path) or open(path).read() != table: bad.append(f"{path} differs from {s}.tar")
        else:
            os.makedirs(OUT, exist_ok=True); open(path, "w").write(table)
        print(s, fps[s]["n_clips"], "clips,", len(fps[s]["distinct"]), "distinct fingerprint(s)")
    doc = json.dumps({"hf_tag": HF_TAG, "sets": fps}, indent=1) + "\n"
    path = os.path.join(OUT, "encoder_fingerprint.json")
    if a.check:
        if not os.path.exists(path) or open(path).read() != doc: bad.append(f"{path} differs from the tars")
    else: open(path, "w").write(doc)
    for m in bad: print("MISMATCH", m)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
