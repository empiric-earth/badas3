#!/usr/bin/env bash
# Re-derive the ncap v3 fixed-commit CSVs from the shipped scoring ledgers and
# compare them, byte for byte, with the ones the HF snapshot carries.
#
#   benchmarks/ncap/harness/rederive.sh --hf <snapshot> --python <venv>/bin/python
#
# Nothing is re-simulated and no GPU is touched: every row's ledger already
# holds one scored plan per commit step, and the fixed-commit rule only picks
# the step at last chance minus the offset. Every input comes from the snapshot
# of nexar-ai/badas3-bench-ncap-crash-avoidance (python -m badas3.bench.fetch ncap --meta-only, then
# results/<row>/score/ledger.jsonl, 1.84 GB, for the twelve rows): the ledgers,
# checked one by one against results/s3_file_sha256.txt; cells.json and
# rig_observability.csv from results/; the rig files from scenarios/rigs/; and
# the shipped CSVs in results/fixed_commit/. The scorer is the pinned
# upstream scorer, vendored verbatim under upstream/ and checked against
# upstream/MANIFEST.json. Runs anywhere with this checkout and the snapshot.
#
# Options:
#   --hf DIR        the snapshot of the mirror (required)
#   --python PATH   the interpreter env/crashbench-venv.lock describes (python3)
#   --work DIR      scratch for the run tree and the output (~/ncap_rederive)
#   --ledgers DIR   the ledger tree, laid out <row>/score/ledger.jsonl
#                   (default <snapshot>/results)
#   --keep          leave the regenerated CSVs in place after the comparison
#
# NCAP_REDERIVE_WORK and NCAP_REDERIVE_PYTHON set the --work and --python
# defaults for a shell that runs this often.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1   # keep upstream/ exactly what MANIFEST.json lists

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
UPSTREAM=$HERE/upstream
ENTRYPOINT=scripts/ncap_bench_fixed_commit.py
OFFSETS=(0.5 0.25 0)
ROWS=(full_brake badas3_3_2_0 badas3_3_2_0_3cam150 exp002 exp002_3cam150
      alpamayo2_super_6cam alpamayo_15_4cam alpamayo_r1_4cam
      qwen_drive_sft_3cam qwen_drive_rl_3cam simwam_sft simwam_rl)

WORK=${NCAP_REDERIVE_WORK:-$HOME/ncap_rederive}
HF=; LEDGERS=; KEEP=0
PY=${NCAP_REDERIVE_PYTHON:-python3}
while [ $# -gt 0 ]; do
  case $1 in
    --hf) HF=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --ledgers) LEDGERS=$2; shift 2;;
    --python) PY=$2; shift 2;;
    --keep) KEEP=1; shift;;
    -h|--help) sed -n '2,28p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ -n "$HF" ] || { echo "--hf is required: the snapshot from python -m badas3.bench.fetch ncap --meta-only (see README.md)" >&2; exit 2; }
[ -d "$HF/results" ] && [ -d "$HF/scenarios/rigs" ] || { echo "$HF is not a snapshot of the ncap mirror (no results/ or scenarios/rigs/)" >&2; exit 2; }
HF=$(cd -- "$HF" && pwd)
RESULTS=$HF/results
S3SHA=$RESULTS/s3_file_sha256.txt
FIXED_COMMIT=$RESULTS/fixed_commit
LEDGERS=${LEDGERS:-$RESULTS}
TREE=$WORK/tree
OUT=$WORK/out
mkdir -p "$WORK"

if command -v sha256sum >/dev/null; then sha() { sha256sum "$1" | cut -d' ' -f1; }
else sha() { shasum -a 256 "$1" | cut -d' ' -f1; }; fi
say() { printf '== %s\n' "$*"; }
die() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }

# --- the environment ---------------------------------------------------------
# Fails loudly on a version mismatch rather than printing whatever python3 is on
# PATH and moving on: a clean-room user who doesn't pass --python would find out
# only at the byte comparison, if at all.
say "environment"
[ -x "$PY" ] || PY=$(command -v "$PY") || die "no interpreter $PY (pass --python; see env/crashbench-venv.lock)"
"$PY" - "$HERE/env/python.json" "$HERE/env/crashbench-venv.lock" <<'EOF' || die "the interpreter does not match env/python.json or env/crashbench-venv.lock (pass --python)"
import json, re, sys
py_pin, lockfile = sys.argv[1], sys.argv[2]
want_py = json.load(open(py_pin))["version"]
got_py = sys.version.split()[0]
if got_py != want_py:
    sys.exit(f"python {got_py} != pinned {want_py} ({py_pin})")
import numpy, pandas, scipy, shapely
got = {"numpy": numpy.__version__, "pandas": pandas.__version__,
       "scipy": scipy.__version__, "shapely": shapely.__version__}
want = {}
for line in open(lockfile):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    m = re.match(r"([A-Za-z0-9_.\-]+)==(\S+)", line)
    if m:
        want[m.group(1).lower()] = m.group(2)
bad = [f"{k} {v} != pinned {want[k]} ({lockfile})" for k, v in got.items() if k in want and v != want[k]]
if bad:
    sys.exit("; ".join(bad))
print(f"   python {got_py}  numpy {got['numpy']}  pandas {got['pandas']}  "
      f"scipy {got['scipy']}  shapely {got['shapely']}")
EOF

# --- the scorer --------------------------------------------------------------
# upstream/ carries the pinned upstream scorer files at their upstream paths.
# Every one of them is checked against MANIFEST.json; a missing or edited file
# stops the run. check_upstream.py also assembles cells.json, rig_observability.csv
# and rigs/ from the snapshot at the paths the scorer expects.
say "scorer"
trap 'rm -rf "$TREE"' EXIT
if ! out=$("$PY" "$HERE/check_upstream.py" --tree "$TREE" --hf "$HF" 2>&1); then
  printf '%s\n' "$out" | sed 's/^/   /'
  die "the scorer check failed (see above; not necessarily the manifest)"
fi
printf '%s\n' "$out" | sed 's/^/   /'

# --- the ledgers -------------------------------------------------------------
say "ledgers, twelve rows"
for row in "${ROWS[@]}"; do
  f=$LEDGERS/$row/score/ledger.jsonl
  [ -s "$f" ] || die "no ledger for $row at $f"
  want=$(awk -v k="rows/$row/score/ledger.jsonl" '$2==k {print $1}' "$S3SHA")
  [ -n "$want" ] || die "no sha256 for $row in $S3SHA"
  got=$(sha "$f")
  [ "$got" = "$want" ] || die "$row: ledger sha256 $got, inventory says $want"
  printf '   %-24s %s\n' "$row" "${want:0:16}"
done

# --- rescore -----------------------------------------------------------------
rm -rf "$OUT"; mkdir -p "$OUT"
for off in "${OFFSETS[@]}"; do
  say "rescoring at lc -$off s"
  "$PY" "$TREE/$ENTRYPOINT" --repo "$TREE" --rows-dir "$LEDGERS" \
    --offset "$off" --out-dir "$OUT" | sed 's/^/   /'
done

# --- compare -----------------------------------------------------------------
say "comparing with $FIXED_COMMIT"
set +e
report=$("$PY" "$HERE/compare.py" --new "$OUT" --shipped "$FIXED_COMMIT" 2>&1); bad=$?
set -e
printf '%s\n' "$report" | sed 's/^/   /'
[ "$KEEP" = 1 ] || rm -rf "$OUT"
[ "$bad" = 0 ] || die "the re-derivation does not reproduce the shipped files byte for byte"
say "all six outputs are byte-identical: twelve rows at three offsets"
