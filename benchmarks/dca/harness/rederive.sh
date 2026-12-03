#!/usr/bin/env bash
# Re-score every DCA-Bench row from the shipped plans and annotated tracks and
# compare the five result files, byte for byte, with pins.json and with the ones
# the HF snapshot carries.
#
#   benchmarks/dca/harness/rederive.sh --hf <snapshot> --python <venv>/bin/python
#
# No GPU and no video: the two controls are computed from the roster and the
# tracks, and every model row is a plan array already in the snapshot. Every
# input comes from the snapshot of nexar-ai/badas3-bench-dca at the tag and
# commit pins.json names (fetch without the videos, about 300 MB): roster.csv,
# roster_freeze.json and frozen_thresholds.json at the top level, the tracks and
# plans under final100_2026-10-08_clean/ and external_2026-10-08/, checked one
# by one against final100_2026-10-08_clean/SHA256SUMS and the top-level external_plans_SHA256SUMS, and
# the shipped results/. The scorer is the pinned upstream scorer, vendored
# verbatim under upstream/ and checked against upstream/MANIFEST.json. The
# environment is the ncap harness's (referenced, not copied; see pins.json).
# Runs anywhere with this checkout and the snapshot; no other repo, no S3, no
# environment variable.
#
# Options:
#   --hf DIR        the snapshot of the mirror (required)
#   --python PATH   the interpreter the ncap env lock describes (python3)
#   --work DIR      scratch for the run tree and the output (~/dca_rederive)
#   --keep          leave the regenerated files in place after the comparison
#   --kaggle DIR    the Kaggle download holding test-*/positive/metadata.csv (the
#                   hazard labels the twin selection reads); a file it lacks (or
#                   no --kaggle at all) is fetched from nexar-ai/nexar_collision_prediction at
#                   the pinned revision (gated: accept the Nexar Open Data License)
#
# Twins (benchmarks/dca/twins/README.md): when pins.json has a `twins` section the
# script also re-derives the twin selection from the tracks and the Kaggle labels,
# re-scores every row on its incidents and twins, and compares selection.csv,
# per_window.csv, summary.csv and summary.json byte for byte.
#
# DCA_REDERIVE_WORK and DCA_REDERIVE_PYTHON set the --work and --python defaults.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1   # keep upstream/ exactly what MANIFEST.json lists

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PINS=$HERE/pins.json
ENVDIR=$HERE/../../ncap/harness/env
EXT_ROWS=(alpamayo_r1_front alpamayo2_super_front qwen_drive_rl_argmax qwen_drive_sft_argmax
          simwam_sft_argmax alpamayo_15_front simwam_rl_argmax)

WORK=${DCA_REDERIVE_WORK:-$HOME/dca_rederive}
HF=; KEEP=0; KAGGLE=
PY=${DCA_REDERIVE_PYTHON:-python3}
while [ $# -gt 0 ]; do
  case $1 in
    --hf) HF=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --python) PY=$2; shift 2;;
    --keep) KEEP=1; shift;;
    --kaggle) KAGGLE=$2; shift 2;;
    -h|--help) sed -n '2,30p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
say() { printf '== %s\n' "$*"; }
die() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }

[ -n "$HF" ] || { echo "--hf is required: the snapshot of nexar-ai/badas3-bench-dca (see README.md)" >&2; exit 2; }
[ -f "$HF/roster.csv" ] && [ -d "$HF/results" ] || die "$HF is not a snapshot of the dca mirror at the cut (no roster.csv or results/); it needs the v1.2-cvpr tag or later"
HF=$(cd -- "$HF" && pwd)
[ -x "$PY" ] || PY=$(command -v "$PY") || die "no interpreter $PY (pass --python; see $ENVDIR/crashbench-venv.lock)"

# --- the pins ----------------------------------------------------------------
# Python reads pins.json once; the rest of the script takes the values from here.
PINVARS=$("$PY" - "$PINS" <<'PYEOF'
import json, shlex, sys
p = json.load(open(sys.argv[1]))
i = p["inputs"]
for k, v in (("HF_REPO", i["hf_repo"]), ("HF_TAG", i["hf_tag"]), ("HF_COMMIT", i["hf_dataset_commit"]),
             ("FINAL", i["prefixes"]["final100"]), ("EXTERNAL", i["prefixes"]["external"])):
    print(f"{k}={shlex.quote(v)}")
PYEOF
) || die "cannot read $PINS"
eval "$PINVARS"
# The tag must resolve to the pinned commit before anything else runs: a deleted and recut tag stops
# here. Standard library only (the scorer venv has no huggingface_hub). A token, if one is set, is HF_TOKEN, or
# the file huggingface_hub writes (HF_HOME/token, ~/.cache/huggingface/token); it is never printed.
say "dataset tag $HF_TAG resolves to the pinned commit"
"$PY" -I - "$HF_REPO" "$HF_TAG" "$HF_COMMIT" <<'PYEOF' || die "dataset tag $HF_TAG does not resolve to $HF_COMMIT (see above)"
import json, os, re, sys, urllib.error, urllib.request
repo, tag, want = sys.argv[1:]
if not re.fullmatch(r"[0-9a-f]{40}", want):
    sys.exit(f"pins.json hf_dataset_commit {want!r} is not a 40-hex commit")
tok = os.environ.get("HF_TOKEN")
if not tok:
    for f in (os.environ.get("HF_TOKEN_PATH", ""), os.path.join(os.environ.get("HF_HOME", ""), "token"), os.path.expanduser("~/.cache/huggingface/token")):
        if os.path.isfile(f):
            tok = open(f).read().strip()
            break
req = urllib.request.Request(f"https://huggingface.co/api/datasets/{repo}/revision/{tag}")
if tok:
    req.add_header("Authorization", "Bearer " + tok)
try:
    got = json.load(urllib.request.urlopen(req, timeout=60))["sha"]
except urllib.error.HTTPError as e:
    sys.exit(f"HF answered {e.code} for {repo}@{tag} (check repo and tag; HF_TOKEN or a huggingface-cli login if the Hub asks for one)")
except Exception as e:
    sys.exit(f"cannot reach HF for {repo}@{tag}: {type(e).__name__}")
if got != want:
    sys.exit(f"{repo}@{tag} resolves to {got}, expected {want}")
print(f"   {repo}@{tag} = {got}")
PYEOF

# --- the environment ---------------------------------------------------------
say "environment"
"$PY" - "$ENVDIR/python.json" "$ENVDIR/crashbench-venv.lock" <<'PYEOF' || die "the interpreter does not match the ncap env pins (pass --python)"
import json, re, sys
py_pin, lockfile = sys.argv[1], sys.argv[2]
want_py = json.load(open(py_pin))["version"]
got_py = sys.version.split()[0]
if got_py != want_py:
    sys.exit(f"python {got_py} != pinned {want_py} ({py_pin})")
import numpy, pandas, shapely
got = {"numpy": numpy.__version__, "pandas": pandas.__version__, "shapely": shapely.__version__}
want = {}
for line in open(lockfile):
    m = re.match(r"([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
    if m:
        want[m.group(1).lower()] = m.group(2)
bad = [f"{k} {v} != pinned {want.get(k)}" for k, v in got.items() if v != want.get(k)]
if bad:
    sys.exit("; ".join(bad))
print(f"   python {got_py}  numpy {got['numpy']}  pandas {got['pandas']}  shapely {got['shapely']}")
PYEOF

# --- the scorer --------------------------------------------------------------
TREE=$WORK/tree
OUT=$WORK/out
mkdir -p "$WORK"
say "scorer"
trap 'rm -rf "$TREE"' EXIT
if ! out=$("$PY" "$HERE/check_upstream.py" --tree "$TREE" 2>&1); then
  printf '%s\n' "$out" | sed 's/^/   /'
  die "the scorer does not match upstream/MANIFEST.json"
fi
printf '%s\n' "$out" | sed 's/^/   /'
[ -f "$TREE/scripts/dca_bench_score.py" ] || die "the scorer check failed"

# --- the inputs --------------------------------------------------------------
say "checking the snapshot against pins.json and the SHA256SUMS lists"
"$PY" - "$PINS" "$HF" <<'PYEOF' || die "an input does not match its pinned sha256"
import hashlib, json, sys
from pathlib import Path
pins, hf = json.load(open(sys.argv[1])), Path(sys.argv[2])
inp = pins["inputs"]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"
bad = []
for rel, want in inp["files_sha256"].items():
    got = sha(hf / rel)
    if got != want:
        bad.append(f"{rel}: {got[:16]}, pins.json says {want[:16]}")
n = 0
for sums, base, skip in ((inp["prefixes"]["final100"] + "/SHA256SUMS", inp["prefixes"]["final100"], "videos/"),
                         ("external_plans_SHA256SUMS", inp["prefixes"]["external"], None)):
    for line in open(hf / sums):
        h, rel = line.split(None, 1)
        rel = rel.strip()
        if skip and rel.startswith(skip):
            continue
        got = sha(hf / base / rel)
        n += 1
        if got != h:
            bad.append(f"{base}/{rel}: {got[:16]}, {sums} says {h[:16]}")
print(f"   5 pinned files and {n} listed inputs checked, {len(bad)} differ")
for b in bad[:10]:
    print("   " + b)
sys.exit(1 if bad else 0)
PYEOF

# --- rescore -----------------------------------------------------------------
rm -rf "$OUT"; mkdir -p "$OUT/external"
say "rescoring the controls and the badas3 rows"
"$PY" "$TREE/scripts/dca_bench_score.py" --roster "$HF/roster.csv" \
  --inputs "$HF/$FINAL" --out-dir "$OUT" | sed 's/^/   /'
say "rescoring the seven external rows"
"$PY" "$TREE/scripts/dca_bench_sampled_rows.py" score --roster "$HF/roster.csv" \
  --inputs "$HF/$FINAL" --plans "$HF/$EXTERNAL/plans" --rows "${EXT_ROWS[@]}" \
  --out-dir "$OUT/external" | sed 's/^/   /'

# --- compare -----------------------------------------------------------------
say "comparing with pins.json and $HF/results"
set +e
"$PY" - "$PINS" "$OUT" "$HF/results" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
pins, out, shipped = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"
bad = 0
for rel, want in pins["outputs"]["files"].items():
    got, ship = sha(out / rel), sha(shipped / rel)
    ok = got == want and ship == want
    why = "" if ok else f"  new {got[:12]} snapshot {ship[:12]} pinned {want[:12]}"
    print(f"   {rel:24s} {'identical' if ok else 'DIFFERS'}{why}")
    bad |= not ok
sys.exit(bad)
PYEOF
bad=$?
set -e
[ "$KEEP" = 1 ] || rm -rf "$OUT"
[ "$bad" = 0 ] || die "the re-score does not reproduce the pinned files byte for byte"
say "all five result files are byte-identical: eleven rows over 100 clips"

# --- twins -------------------------------------------------------------------
HAS_TWINS=$("$PY" -c 'import json,sys; print(int("twins" in json.load(open(sys.argv[1]))))' "$PINS")
[ "$HAS_TWINS" = 1 ] || exit 0
TW=$WORK/twins
rm -rf "$TW"; mkdir -p "$TW/kaggle"
say "twins: the inputs against pins.json and the twins SHA256SUMS list"
"$PY" - "$PINS" "$HF" "$TW/kaggle" "${KAGGLE:-}" <<'PYEOF' || die "a twin input does not match its pinned sha256"
import hashlib, json, os, shutil, sys, urllib.request
from pathlib import Path
pins, hf, dst, src = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
tw = pins["twins"]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"
bad, n = [], 0
for line in open(hf / tw["sums"]):
    h, rel = line.split(None, 1)
    rel = rel.strip(); n += 1
    if sha(hf / rel) != h:
        bad.append(f"{rel}: {sha(hf / rel)[:16]}, {tw['sums']} says {h[:16]}")
if sha(hf / tw["sums"]) != tw["sums_sha256"]:
    bad.append(f"{tw['sums']}: not the pinned list")
lab = tw["kaggle_labels"]
tok = os.environ.get("HF_TOKEN")
for f in (os.environ.get("HF_TOKEN_PATH", ""), os.path.join(os.environ.get("HF_HOME", ""), "token"), os.path.expanduser("~/.cache/huggingface/token")):
    if not tok and os.path.isfile(f):
        tok = open(f).read().strip()
for rel, want in lab["files_sha256"].items():
    out = dst / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    if src and (Path(src) / rel).is_file():   # a local Kaggle download that holds the file; otherwise fetch it
        shutil.copyfile(Path(src) / rel, out)
    else:
        req = urllib.request.Request(f"https://huggingface.co/datasets/{lab['repo']}/resolve/{lab['revision']}/{rel}")
        if tok:
            req.add_header("Authorization", "Bearer " + tok)
        out.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    if sha(out) != want:
        bad.append(f"{lab['repo']}/{rel}: {sha(out)[:16]}, pins.json says {want[:16]}")
print(f"   {n} twin inputs and {len(lab['files_sha256'])} Kaggle label files checked, {len(bad)} differ")
for b in bad[:10]:
    print("   " + b)
sys.exit(1 if bad else 0)
PYEOF
TWINS_PREFIX=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["twins"]["prefix"])' "$PINS")
say "twins: re-deriving the selection from the tracks and the Kaggle labels"
"$PY" "$HERE/../twins/select_twins.py" --hf "$HF" --kaggle "$TW/kaggle" --out "$TW/out/selection.csv" | sed 's/^/   /'
say "twins: re-scoring every row on its incidents and its twins"
"$PY" "$HERE/../twins/score_pairs.py" --hf "$HF" --selection "$TW/out/selection.csv" --out "$TW/out" | sed 's/^/   /'
say "twins: comparing with pins.json and $HF/results/twins"
set +e
"$PY" - "$PINS" "$TW/out" "$HF/results/twins" "$HF/$TWINS_PREFIX/selection.csv" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
pins, out, shipped, sel = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"
bad = 0
for rel, want in pins["twins"]["outputs"].items():
    got = sha(out / rel)
    ship = sha(sel) if rel == "selection.csv" else sha(shipped / rel)
    ok = got == want and ship == want
    why = "" if ok else f"  new {got[:12]} snapshot {ship[:12]} pinned {want[:12]}"
    print(f"   {rel:24s} {'identical' if ok else 'DIFFERS'}{why}")
    bad |= not ok
sys.exit(bad)
PYEOF
bad=$?
set -e
[ "$KEEP" = 1 ] || rm -rf "$TW"
[ "$bad" = 0 ] || die "the twins do not reproduce the pinned files byte for byte"
say "twins: all four files are byte-identical"
