#!/usr/bin/env bash
# Re-dump BADAS-3.0 (3.2.0) on the shipped DCA-Bench videos and check the result against the shipped
# plans and verdicts: the K-way row (54 of 100) and the head's own pick (32 of 100).
#
#   benchmarks/dca/redump/run.sh --gpu-python <venv>/bin/python --cb-python <venv>/bin/python
#
# The videos, the reconstructions and the shipped plans come from the HF mirror at the tag below; the
# model comes from the HF package nexar-ai/badas-3.0 at the pinned revision, run by this checkout's
# badas3.eval (put on PYTHONPATH ahead of whatever badas3 the GPU venv has installed); the scorer is the
# pinned upstream scorer vendored under ../harness/upstream/. Nothing is cloned. Needs one GPU, about 2 GB
# of disk, and access to the Hugging Face Hub.
#
# Stages, in order; name some to run only those (all by default):
#   fetch    the mirror's inputs: the tracks, the videos, the shipped plans
#   dump     `python -m badas3.eval run --task dca --stages dump`: one fp16 forward per clip
#   score    the same task, score and row stages: the vendored scorer on the new plans
#   compare  compare.py -> <work>/redump_check.json against the shipped plans and verdicts. Pass rule: both
#            rows' pass counts equal, every verdict and every pick unchanged. Exit 1 otherwise.
#
# Options:
#   --work DIR            scratch                                  (DCA_REDUMP_WORK, ~/dca_redump)
#   --hf DIR              snapshot of the mirror (default <work>/hf, downloaded)
#   --gpu-python P        python with torch (CUDA), badas3 and its deps (GPU_PY, python3); build it with
#                         ../../ncap/redump/env/install_gpu_venv.sh
#   --cb-python P         the scorer's python: numpy, pandas, shapely (CB_PY, python3)
#   --shipped-scores FILE the shipped scores.csv; default <hf>/results/scores.csv
#   --limit N             dump the first N clips only: a smoke run, the score stage refuses it
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ARM=$(cd -- "$HERE/.." && pwd)
REPO=$(cd -- "$ARM/../.." && pwd)
ENVDIR=$REPO/benchmarks/ncap/redump/env     # the GPU venv's lock and cuDNN check, shared with the ncap arm
HARNESS=$ARM/harness
SCORER=$HARNESS/upstream
HF_REPO=nexar-ai/badas3-bench-dca
# The dataset tag and its commit are harness/pins.json's.
FINAL=final100_2026-10-08_clean
PKG=nexar-ai/badas-3.0
PKG_REV=3.10.0   # the Hub tag of the weights the shipped rows ran (sha256 in ../harness/pins.json, checked before loading); the ncap redump pins it too

WORK=${DCA_REDUMP_WORK:-$HOME/dca_redump}
HF=; GPU_PY=${GPU_PY:-python3}; CB_PY=${CB_PY:-python3}; SHIPPED=; LIMIT=; STAGES=()
while [ $# -gt 0 ]; do
  case $1 in
    --work) WORK=$2; shift 2;;
    --hf) HF=$2; shift 2;;
    --gpu-python) GPU_PY=$2; shift 2;;
    --cb-python) CB_PY=$2; shift 2;;
    --shipped-scores) SHIPPED=$2; shift 2;;
    --limit) LIMIT=$2; shift 2;;
    fetch|dump|score|compare) STAGES+=("$1"); shift;;
    -h|--help) sed -n '2,26p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ ${#STAGES[@]} -gt 0 ] || STAGES=(fetch dump score compare)
HF=${HF:-$WORK/hf}
ROWS=$WORK/rows
mkdir -p "$WORK/logs"

# The pins, read before anything runs.
pin() { "$GPU_PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["inputs"][sys.argv[2]])' "$HARNESS/pins.json" "$1"; }
HF_TAG=$(pin hf_tag); HF_COMMIT=$(pin hf_dataset_commit)
if command -v sha256sum >/dev/null; then sha() { sha256sum "$1" | cut -d' ' -f1; }
else sha() { shasum -a 256 "$1" | cut -d' ' -f1; }; fi
say() { printf '== %s %s\n' "$*" "$(date -u +%FT%TZ)"; }
die() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }
pyx() { [ -x "$1" ] || command -v "$1" >/dev/null || die "no interpreter $1"; }
roster() { printf '%s' "$HF/roster.csv"; }

# The tag must still resolve to the commit named above; a deleted and recut tag stops here.
check_hf_commit() {  # <python with huggingface_hub>; needs network and the read token
  "$1" - "$HF_REPO" "$HF_TAG" "$HF_COMMIT" <<'PYEOF' || die "dataset tag $HF_TAG does not resolve to $HF_COMMIT"
import sys
from huggingface_hub import HfApi
repo, tag, want = sys.argv[1:]
got = HfApi().dataset_info(repo, revision=tag).sha
if got != want:
    sys.exit(f"{repo}@{tag} resolves to {got}, expected {want}")
print(f"   {repo}@{tag} = {got}")
PYEOF
}

# The GPU python loads the cuDNN the lock pins (nvidia-cudnn-cu12 in the venv), not whichever one the
# loader finds first: LD_LIBRARY_PATH outranks the venv's RUNPATH, and a login shell on the DLAMI puts
# /usr/local/cuda-*/lib, a newer cuDNN, on it. So the GPU python always runs with LD_LIBRARY_PATH set
# to the venv's own nvidia/*/lib and nothing else, and check_cudnn_pin refuses to dump unless torch
# reports the lock's cuDNN from inside the venv.
gpu_ld() { "$GPU_PY" -I -c 'import glob, sysconfig; print(":".join(sorted(glob.glob(sysconfig.get_paths()["purelib"] + "/nvidia/*/lib"))))'; }
check_cudnn_pin() {
  say "cuDNN pin (ncap/redump/env/gpu-venv.lock), loaded by $GPU_PY"
  GPU_LD=$(gpu_ld)
  LD_LIBRARY_PATH=$GPU_LD "$GPU_PY" -I "$ENVDIR/check_cudnn.py" --lock "$ENVDIR/gpu-venv.lock" --json "$WORK/cudnn.json" ||
    die "the GPU python does not load the cuDNN gpu-venv.lock pins; stopping before any dump (details above)"
}

# One call of the dca task per stage group. The task runs under the GPU python (it imports torch); the
# scorer script it starts runs under $CB_PY.
dca_task() {   # <stages> [extra args]
  local st=$1; shift
  LD_LIBRARY_PATH=${GPU_LD:-$(gpu_ld)} PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} "$GPU_PY" -m badas3.eval run --task dca \
    --root "$HF" --roster "$(roster)" --out "$ROWS" --stages "$st" --model "$PKG" --revision "$PKG_REV" \
    --scorer "$SCORER" --cb-python "$CB_PY" "$@"
}

stage_fetch() {
  pyx "$GPU_PY"
  say "mirror $HF_REPO@$HF_TAG -> $HF"
  PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} "$GPU_PY" -m badas3.bench.fetch dca --revision "$HF_TAG" --expect-commit "$HF_COMMIT" --local-dir "$HF" \
      --include "$FINAL/T/**" --include "$FINAL/videos/**" --include "$FINAL/plans/**" --include "$FINAL/SHA256SUMS" \
      --include roster.csv --include results/scores.csv
  say "inputs against $FINAL/SHA256SUMS"
  "$GPU_PY" -I - "$HF/$FINAL" <<'PYEOF' || die "an input does not match its pinned sha256"
import hashlib, sys
from pathlib import Path
base = Path(sys.argv[1])
lines = [l.split(None, 1) for l in open(base / "SHA256SUMS") if l.strip()]
bad = [rel.strip() for h, rel in lines if hashlib.sha256((base / rel.strip()).read_bytes()).hexdigest() != h]
print(f"   {len(lines)} files checked, {len(bad)} differ")
sys.exit(1 if bad else 0)
PYEOF
  [ -f "$(roster)" ] || die "no roster at $(roster)"
  local got want; got=$(sha "$(roster)")
  want=$("$GPU_PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["inputs"]["files_sha256"]["roster.csv"])' "$HARNESS/pins.json")
  echo "   roster ${got:0:12} (pins.json: ${want:0:12})"
  [ "$got" = "$want" ] || die "the roster is not the frozen one (harness/pins.json files_sha256)"
}

stage_dump() {
  pyx "$GPU_PY"
  check_cudnn_pin
  say "dump: one forward per clip"
  dca_task dump ${LIMIT:+--limit "$LIMIT"}
}

stage_score() {
  pyx "$GPU_PY"; pyx "$CB_PY"
  [ -z "$LIMIT" ] || die "refusing to score a --limit dump"
  [ -d "$ROWS/plans" ] || die "no plans (run the dump stage)"
  say "score and row"
  dca_task score,row
}

stage_compare() {
  pyx "$CB_PY"
  local shipped=${SHIPPED:-$HF/results/scores.csv}
  [ -f "$shipped" ] || die "no shipped scores.csv at $shipped"
  say "compare with the shipped plans and verdicts ($shipped)"
  "$CB_PY" "$HERE/compare.py" --new-plans "$ROWS/plans" --shipped-plans "$HF/$FINAL/plans" \
    --new-scores "$ROWS/score/scores.csv" --shipped-scores "$shipped" --out "$WORK/redump_check.json"
}

# Before any stage, so a dump or a compare on an old snapshot stops too.
pyx "$GPU_PY"
say "dataset tag"
check_hf_commit "$GPU_PY"

for s in "${STAGES[@]}"; do
  log=$WORK/logs/$s.log
  say "stage $s (log $log)"
  "stage_$s" > >(tee "$log") 2>&1
done
say "done"
