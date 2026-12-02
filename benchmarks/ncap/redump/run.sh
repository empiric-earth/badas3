#!/usr/bin/env bash
# Re-dump BADAS-3.0 (3.2.0) on the shipped ncap frames and check the result against the
# shipped ledgers: the plans, the pair verdicts and the two rows of the fixed-commit table.
#
#   benchmarks/ncap/redump/run.sh --gpu-python <venv>/bin/python --cb-python <venv>/bin/python
#
# The frames, the stage and the shipped predictions and scores come from the HF mirror at
# the tag below; the model comes from the HF package nexar-ai/badas-3.0 at the pinned
# revision, run by this checkout's badas3.eval (put on PYTHONPATH ahead of whatever badas3 the
# GPU venv has installed); the scorer is the pinned upstream scorer vendored under
# ../harness/upstream/.
# Nothing is cloned. Needs one GPU for the dump, about 25 GB of disk while the tars are
# down, and access to the Hugging Face Hub.
#
# Stages, in order; name some to run only those (all by default):
#   fetch    the mirror files, the stage, the commit-step clips of both dashcam rigs
#   dump     `python -m badas3.eval run --task ncap`, dump stage: one preds.parquet per row
#   score    the same task, score stage: the vendored scorer and protocol scorer on each dump:
#            ledger, pairs, summary
#   fixed    the vendored fixed-commit scorer on the new ledgers, the two rows only
#   compare  compare.py -> <work>/redump_check.json, against every committed record (this
#            repo's redump_check.json, plus run records under runs/ where present), naming the one that
#            matches; then envelope.py: each field against the observed spread in
#            envelope.json, which decides pass/fail
#
# Options:
#   --work DIR          scratch                                 (NCAP_REDUMP_WORK, ~/ncap_redump)
#   --hf DIR            snapshot of the mirror (default <work>/hf, downloaded)
#   --gpu-python P      python with torch (CUDA), badas3 and its deps (GPU_PY, python3)
#   --cb-python P       the scorer's python, ../harness/env/crashbench-venv.lock (CB_PY, python3)
#   --rows A,B          comma-separated (badas3_3_2_0,badas3_3_2_0_3cam150)
#   --workers N         scorer processes (4)
#   --limit N           dump the first N windows only: a smoke run, the score stage refuses it
#   --drop-tars         delete each framestore tar once its clips are out
#   --strict            exit 1 when the compare stage finds a field outside envelope.json
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ARM=$(cd -- "$HERE/.." && pwd)
REPO=$(cd -- "$ARM/../.." && pwd)
HARNESS=$ARM/harness
HF_REPO=nexar-ai/badas3-bench-ncap-crash-avoidance
HF_TAG=v1.6-cvpr
PKG=nexar-ai/badas-3.0
PKG_REV=3.10.0   # the Hub tag of the weights the shipped rows ran (sha256 in ../harness/pins.json, checked before loading); rerender/run.sh pins it too
declare -A RIG=([badas3_3_2_0]=dashcam75 [badas3_3_2_0_3cam150]=dashcam_3cam150 [exp002]=dashcam75 [exp002_3cam150]=dashcam_3cam150)

WORK=${NCAP_REDUMP_WORK:-$HOME/ncap_redump}
HF=; GPU_PY=${GPU_PY:-python3}; CB_PY=${CB_PY:-python3}; WORKERS=4; LIMIT=; DROP=0; STRICT=
ROWS=(badas3_3_2_0 badas3_3_2_0_3cam150); STAGES=()
while [ $# -gt 0 ]; do
  case $1 in
    --work) WORK=$2; shift 2;;
    --hf) HF=$2; shift 2;;
    --gpu-python) GPU_PY=$2; shift 2;;
    --cb-python) CB_PY=$2; shift 2;;
    --rows) IFS=, read -r -a ROWS <<< "$2"; shift 2;;
    --workers) WORKERS=$2; shift 2;;
    --limit) LIMIT=$2; shift 2;;
    --drop-tars) DROP=1; shift;;
    --strict) STRICT=--strict; shift;;
    fetch|dump|score|fixed|compare) STAGES+=("$1"); shift;;
    -h|--help) sed -n '2,30p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ ${#STAGES[@]} -gt 0 ] || STAGES=(fetch dump score fixed compare)
HF=${HF:-$WORK/hf}
RES=$HF/results                       # the snapshot's metadata layer: cells.json, thresholds, sha list, fixed_commit/
STAGE=$WORK/bench/ncap-twins/v3/stage
TREE=$WORK/tree
mkdir -p "$WORK/logs"
for r in "${ROWS[@]}"; do [ -n "${RIG[$r]:-}" ] || { echo "unknown row $r (rows: ${!RIG[*]})" >&2; exit 2; }; done

if command -v sha256sum >/dev/null; then sha() { sha256sum "$1" | cut -d' ' -f1; }
else sha() { shasum -a 256 "$1" | cut -d' ' -f1; }; fi
say() { printf '== %s %s\n' "$*" "$(date -u +%FT%TZ)"; }
die() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }
pyx() { [ -x "$1" ] || command -v "$1" >/dev/null || die "no interpreter $1"; }

# The tag must still resolve to the commit pins.json names; a deleted and recut tag stops here.
# (dataset_info(...).sha is the commit; list_repo_refs gives the annotated-tag object id instead.)
check_hf_commit() {  # <python with huggingface_hub>
  "$1" - "$HF_REPO" "$HF_TAG" "$HARNESS/pins.json" <<'EOF' || die "dataset tag $HF_TAG does not resolve to hf_dataset_commit in harness/pins.json"
import json, sys
from huggingface_hub import HfApi
repo, tag, pins = sys.argv[1:]
want = json.load(open(pins))["inputs"]["ledgers"]["hf_dataset_commit"]
got = HfApi().dataset_info(repo, revision=tag).sha
if got != want:
    sys.exit(f"{repo}@{tag} resolves to {got}, pins.json hf_dataset_commit is {want}")
print(f"   {repo}@{tag} = {got}, as pins.json")
EOF
}

# The GPU python loads the cuDNN the lock pins (nvidia-cudnn-cu12 in the venv), not whichever one the
# loader finds first: LD_LIBRARY_PATH outranks the venv's RUNPATH, and a login shell on the DLAMI
# (/etc/profile.d/dlami.sh) puts /usr/local/cuda-*/lib, a newer cuDNN, on it. So the GPU python
# always runs with LD_LIBRARY_PATH set to the venv's own nvidia/*/lib and nothing else, and
# check_cudnn_pin refuses to dump unless torch reports the lock's cuDNN from inside the venv.
gpu_ld() { "$GPU_PY" -I -c 'import glob, sysconfig; print(":".join(sorted(glob.glob(sysconfig.get_paths()["purelib"] + "/nvidia/*/lib"))))'; }
check_cudnn_pin() {
  say "cuDNN pin (redump/env/gpu-venv.lock), loaded by $GPU_PY"
  GPU_LD=$(gpu_ld)
  LD_LIBRARY_PATH=$GPU_LD "$GPU_PY" -I "$ARM/redump/env/check_cudnn.py" --lock "$ARM/redump/env/gpu-venv.lock" --json "$WORK/cudnn.json" ||
    die "the GPU python does not load the cuDNN gpu-venv.lock pins; stopping before any dump or score (details above)"
}

stage_fetch() {
  pyx "$GPU_PY"
  say "mirror $HF_REPO@$HF_TAG -> $HF"
  local pats=(scenarios/stage.tar predictions/dump_manifest.parquet "results/cells.json" "results/rig_observability.csv" "results/s3_file_sha256.txt" "results/frozen_thresholds.json" "results/fixed_commit/*" "scenarios/rigs/*")
  local rigs=(); for r in "${ROWS[@]}"; do pats+=("predictions/$r/preds.parquet" "results/$r/score/*"); rigs+=("${RIG[$r]}"); done
  local need=(); for g in $(printf '%s\n' "${rigs[@]}" | sort -u); do
    case $g in dashcam75) need+=(dashcam75_straight dashcam75_junction);; dashcam_3cam150) need+=(dashcam_3cam150);; esac; done
  for t in "${need[@]}"; do [ -f "$HF/data/$t.tar" ] || [ -d "$WORK/clips" ] || pats+=("data/$t.tar"); done
  local inc=(); for p in "${pats[@]}"; do inc+=(--include "$p"); done
  PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} "$GPU_PY" -m badas3.bench.fetch ncap --revision "$HF_TAG" --local-dir "$HF" "${inc[@]}"
  check_hf_commit "$GPU_PY"
  say "shipped ledgers, sha-checked against $RES/s3_file_sha256.txt"
  for r in "${ROWS[@]}"; do
    want=$(awk -v p="rows/$r/score/ledger.jsonl" '$2 == p {print $1}' "$RES/s3_file_sha256.txt")
    [ -n "$want" ] && [ "$(sha "$HF/results/$r/score/ledger.jsonl")" = "$want" ] || die "$r ledger sha256"
    printf '   %-24s %s\n' "$r" "${want:0:16}"
  done
  say "stage"
  mkdir -p "$WORK/bench"; tar -xf "$HF/scenarios/stage.tar" -C "$WORK/bench"
  # The scorer reads --thresholds, results/frozen_thresholds.json (the v3 protocol,
  # what the shipped rows were scored with). The stage carries an older copy from the staging
  # run, on the retired v2 speed-ratio rule, which nothing on this path reads; say so.
  if [ "$(sha "$STAGE/frozen_thresholds.json")" != "$(sha "$RES/frozen_thresholds.json")" ]; then
    echo "   note: stage/frozen_thresholds.json is not results/'s ($(sha "$STAGE/frozen_thresholds.json" | cut -c1-16) vs $(sha "$RES/frozen_thresholds.json" | cut -c1-16)); the scorer reads results/'s"
  fi
  "$GPU_PY" - "$STAGE/roster.csv" <<'EOF'
import sys, pandas as pd
r = pd.read_csv(sys.argv[1]); got = (r.pair.nunique(), r.uuid.nunique(), len(r))
assert got == (356, 712, 12892), f"stage is {got}, expected (356, 712, 12892) pairs/uuids/windows"
print(f"   {got[0]} pairs, {got[1]} uuids, {got[2]} windows")
EOF
  say "commit-step clips"
  local todo=(); for g in $(printf '%s\n' "${rigs[@]}" | sort -u); do [ -d "$WORK/clips/$g" ] || todo+=("$g"); done
  if [ ${#todo[@]} -gt 0 ]; then
    PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} "$GPU_PY" "$HERE/extract_clips.py" --hf "$HF" --out "$WORK/clips" --rigs "${todo[@]}"
    if [ "$DROP" = 1 ]; then rm -f "$HF"/data/*.tar; fi
  fi
  echo "   clips under $WORK/clips"
}

# One call of the ncap task per row and stage. The task runs under the GPU python (it imports
# torch); the scorer's scripts it starts run under $CB_PY.
ncap_task() {   # <row> <stages>
  LD_LIBRARY_PATH=${GPU_LD:-$(gpu_ld)} PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} "$GPU_PY" -m badas3.eval run --task ncap \
    --root "$HF" --row "$1" --out "$WORK/rows/$1" --stages "$2" --work "$WORK" --clips "$WORK/clips/${RIG[$1]}" \
    --model "$PKG" --revision "$PKG_REV" --cb-python "$CB_PY" --workers "$WORKERS" ${LIMIT:+--limit "$LIMIT"}
}

stage_dump() {
  pyx "$GPU_PY"
  check_cudnn_pin
  for r in "${ROWS[@]}"; do
    say "dump $r on ${RIG[$r]}"
    ncap_task "$r" dump
  done
  [ -n "$LIMIT" ] && echo "   LIMITED dump ($LIMIT windows): a smoke run, not a row" || true
}

stage_score() {
  pyx "$GPU_PY"; pyx "$CB_PY"
  check_cudnn_pin
  [ -z "$LIMIT" ] || die "refusing to score a --limit dump"
  for r in "${ROWS[@]}"; do
    [ -f "$WORK/rows/$r/preds.parquet" ] || die "no dump for $r (run the dump stage)"
    say "score $r"
    ncap_task "$r" score
  done
}

stage_fixed() {
  pyx "$CB_PY"
  say "fixed-commit table, ${ROWS[*]}"
  # always re-verified: a tree left by an interrupted run is not trusted
  trap 'rm -rf "$TREE"' EXIT
  "$CB_PY" "$HARNESS/check_upstream.py" --tree "$TREE" --hf "$HF" || die "harness/upstream/ differs from its MANIFEST.json"
  rm -rf "$WORK/fixed"; mkdir -p "$WORK/fixed"
  for off in 0.5 0.25 0; do
    "$CB_PY" "$TREE/scripts/ncap_bench_fixed_commit.py" --repo "$TREE" --rows-dir "$WORK/rows" \
      --rows "${ROWS[@]}" --offset "$off" --out-dir "$WORK/fixed" | sed 's/^/   /'
  done
}

stage_compare() {
  pyx "$CB_PY"
  say "compare"
  "$CB_PY" "$HERE/compare.py" --rows "${ROWS[@]}" --new "$WORK/rows" --shipped "$HF" \
    --fixed-new "$WORK/fixed" --fixed-shipped "$RES/fixed_commit" --out "$WORK/redump_check.json"
  # Compare against every committed redump_check.json (the first redump, and each
  # run record under runs/, internal), and name the one that matches: only checking the
  # first redump prints a false "differs" even when a later committed run is byte-identical.
  local matched=
  for c in "$HERE/redump_check.json" "$HERE"/runs/*/redump_check.json; do
    [ -f "$c" ] || continue
    if cmp -s "$WORK/redump_check.json" "$c"; then
      say "redump_check.json identical to the committed ${c#"$HERE"/}"
      matched=1
    fi
  done
  [ -n "$matched" ] || say "redump_check.json differs from every committed record (redump_check.json, plus run records under runs/ where present); this is expected -- envelope.py below is the pass/fail criterion, not a byte match"
  say "envelope"
  "$CB_PY" "$HERE/envelope.py" "$WORK/redump_check.json" $STRICT
}

for s in "${STAGES[@]}"; do
  log=$WORK/logs/$s.log
  say "stage $s (log $log)"
  "stage_$s" > >(tee "$log") 2>&1
done
say "done"
