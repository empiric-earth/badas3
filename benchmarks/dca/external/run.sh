#!/usr/bin/env bash
# Run the seven external planners of DCA-Bench on a staged set (stage_kaggle.py) and write their plans.
#
#   bash benchmarks/dca/external/run.sh --stage STAGE --out OUT [--rows "r1 r15 a2s qwen_sft qwen_rl simwam_sft simwam_rl"] \
#        --alpamayo-python P --a2s-python P --a2s-src DIR --qwen-python P --simwam-python P --models DIR
#
# The planners' own environments are not part of badas3: env/<name>.lock lists each as it ran, and README.md says how to
# build them. Every checkpoint is fetched from the Hugging Face Hub at the commit pins.json names; SimWAM's Wan base
# models go under --models (DiffSynth-Studio's layout). The code that drives them is
# the pinned planning code vendored under ../harness/upstream (checked against its MANIFEST.json before anything runs).
# Settings are those of every published external DCA row: one front camera, seed 0; Alpamayo six samples (K = 6);
# SimWAM 20 inference steps; Qwen-Drive direct planning with SDPA attention.
#
# One GPU, visible as the only device (CUDA_VISIBLE_DEVICES). Writes OUT/dumps/<row>.parquet, OUT/logs/<row>.log, then
# OUT/plans/<uuid>/<row id>.npy (draws, 40, 2) with to_plans.py. A row whose parquet exists is not run again.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROWS="r1 r15 a2s qwen_sft qwen_rl simwam_sft simwam_rl"
STAGE=; OUT=; AP=; A2P=; A2SRC=; QP=; SP=; MODELS=
while [ $# -gt 0 ]; do
  case $1 in
    --stage) STAGE=$2; shift 2;; --out) OUT=$2; shift 2;; --rows) ROWS=$2; shift 2;;
    --alpamayo-python) AP=$2; shift 2;; --a2s-python) A2P=$2; shift 2;; --a2s-src) A2SRC=$2; shift 2;;
    --qwen-python) QP=$2; shift 2;; --simwam-python) SP=$2; shift 2;; --models) MODELS=$2; shift 2;;
    -h|--help) sed -n '2,17p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ -n "$STAGE" ] && [ -n "$OUT" ] || { echo "--stage and --out are required" >&2; exit 2; }
STAGE=$(cd "$STAGE" && pwd); mkdir -p "$OUT/dumps" "$OUT/logs"; OUT=$(cd "$OUT" && pwd)
PINS=$HERE/pins.json
pin() { python3 -c 'import json,sys; d=json.load(open(sys.argv[1]));
for k in sys.argv[2].split("."): d=d[k]
print(d)' "$PINS" "$1"; }

TREE=$(mktemp -d "$OUT/tree.XXXXXX")       # one per invocation: several rows may run at once on one OUT
trap 'rm -rf "$TREE"' EXIT
python3 "$HERE/../harness/check_upstream.py" --tree "$TREE/t" | sed 's/^/   /'
TREE=$TREE/t
S=$STAGE
COMMON_A="--manifest $S/assets/manifests/alpamayo_r1/manifest.parquet --framestore-root $S/assets --poses-manifest $S/slice/manifest.parquet --roster $S/slice/roster.csv --n-cameras 1 --K 6 --seed 0"

snapshot() {   # snapshot <python> <repo> <revision>: the local snapshot of a Hub repo at a commit (downloads if needed)
  "$1" -c 'import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], revision=sys.argv[2]))' "$2" "$3"
}

run_row() {    # run_row <row> <command...>
  local row=$1; shift
  if [ -f "$OUT/dumps/$row.parquet" ]; then echo "== $row: already dumped"; return 0; fi
  echo "== $row"
  # the dump checkpoints into its --out file as it goes: only a finished dump is renamed to <row>.parquet
  ( cd "$TREE" && "$@" --out "$OUT/dumps/$row.partial.parquet" ) > "$OUT/logs/$row.log" 2>&1 || { echo "FAILED: $row (see $OUT/logs/$row.log)" >&2; return 1; }
  mv "$OUT/dumps/$row.partial.parquet" "$OUT/dumps/$row.parquet"
  tail -1 "$OUT/logs/$row.log" | sed 's/^/   /'
}

for row in $ROWS; do
  case $row in
    r1)
      [ -n "$AP" ] || { echo "--alpamayo-python is required for r1" >&2; exit 2; }
      CK=$(snapshot "$AP" "$(pin r1.checkpoint)" "$(pin r1.revision)")
      run_row r1 env PYTHONPATH=src "$AP" scripts/dump_predictions_alpamayo_ncap.py $COMMON_A --model r1 --label alpamayo_r1_front --ckpt "$CK";;
    r15)
      [ -n "$AP" ] || { echo "--alpamayo-python is required for r15" >&2; exit 2; }
      CK=$(snapshot "$AP" "$(pin r15.checkpoint)" "$(pin r15.revision)")
      VL=$(snapshot "$AP" "$(pin r15.vlm_checkpoint)" "$(pin r15.vlm_revision)")
      PR=$(snapshot "$AP" "$(pin r15.processor_checkpoint)" "$(pin r15.processor_revision)")
      run_row r15 env PYTHONPATH=src "$AP" scripts/dump_predictions_alpamayo_ncap.py $COMMON_A --model r15 --label alpamayo_15_front \
        --checkpoint "$CK" --revision "$(pin r15.revision)" --vlm-checkpoint "$VL" --vlm-revision "$(pin r15.vlm_revision)" \
        --processor-checkpoint "$PR" --processor-revision "$(pin r15.processor_revision)";;
    a2s)
      [ -n "$A2P" ] && [ -n "$A2SRC" ] || { echo "--a2s-python and --a2s-src are required for a2s" >&2; exit 2; }
      run_row a2s env PYTHONPATH="src:$A2SRC/src" "$A2P" scripts/dump_predictions_alpamayo_ncap.py \
        --manifest $S/assets/manifests/alpamayo2_super/manifest.parquet --framestore-root $S/assets \
        --poses-manifest $S/slice/manifest.parquet --roster $S/slice/roster.csv --n-cameras 1 --K 6 --seed 0 \
        --model a2super --label alpamayo2_super_front --checkpoint "$(pin a2s.checkpoint)" --revision "$(pin a2s.revision)";;
    qwen_sft|qwen_rl)
      [ -n "$QP" ] || { echo "--qwen-python is required for $row" >&2; exit 2; }
      QCK=$(snapshot "$QP" "$(pin qwen_drive.checkpoint)" "$(pin qwen_drive.revision)")
      run_row $row env PYTHONPATH=src "$QP" scripts/dump_predictions_qwen_drive_ncap.py \
        --manifest $S/slice/qwen_manifest.parquet --framestore-root $S/assets --poses-manifest $S/slice/poses_manifest.parquet \
        --roster $S/slice/roster.csv --planner ${row#qwen_} --ckpt "$QCK" --attn sdpa --seed 0 --mode direct_planning;;
    simwam_sft|simwam_rl)
      [ -n "$SP" ] && [ -n "$MODELS" ] || { echo "--simwam-python and --models are required for $row" >&2; exit 2; }
      SW=$(snapshot "$SP" "$(pin simwam.checkpoint)" "$(pin simwam.revision)")
      mkdir -p "$MODELS"
      "$SP" - "$MODELS" "$PINS" <<'PYEOF'           # SimWAM's Wan base models, DiffSynth-Studio's layout, at the pinned commits
import json, sys
from huggingface_hub import snapshot_download
base, pins = sys.argv[1], json.load(open(sys.argv[2]))["simwam"]["base"]
for repo, rev in pins.items():
    allow = ["google/umt5-xxl/*"] if repo.endswith("Wan2.1-T2V-1.3B") else None
    snapshot_download(repo, revision=rev, local_dir=f"{base}/{repo}", allow_patterns=allow)
PYEOF
      run_row $row env PYTHONPATH=src DIFFSYNTH_MODEL_BASE_PATH="$MODELS" "$SP" scripts/dump_predictions_simwam_ncap.py \
        --frames-root $S/assets/manifests/simwam --poses-manifest $S/slice/manifest.parquet --roster $S/slice/roster.csv \
        --ckpt "$SW/$(pin simwam.weights.$row)" --seed 0 --num-inference-steps 20;;
    *) echo "unknown row $row" >&2; exit 2;;
  esac
done
HP=${AP:-${QP:-${SP:-$A2P}}}          # any planner env has numpy, pandas and pyarrow
"$HP" "$HERE/to_plans.py" --dumps "$OUT/dumps" --roster "$S/slice/roster.csv" --out "$OUT/plans"
