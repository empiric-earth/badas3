#!/usr/bin/env bash
# Lens-matched BADAS-3 rows on the four narrow-lens sets, from the official upstream data.
#
#   RAW=/data/raw WORK=/data/work benchmarks/future_trajectory/lens_matched/run.sh [set ...]
#
# Per set: fetch (idempotent) -> verify against the pins -> prepare --lens-match 0.60 -> the four trajectory rows,
# speed v0 and the 2 s ego pose. The same commands without --lens-match give the squashed cut and the published rows.
# Sets: nuscenes av2-sensor av2-tbv waymo (default: all four). Access and sizes: docs/EVALUATION.md, "Datasets".
# Env: PY (interpreter, default python), TARGET (default 0.60), GPU (default 0), SKIP_FETCH=1 when RAW is already staged.
set -euo pipefail
: "${RAW:?set RAW to the upstream root}" "${WORK:?set WORK to a scratch directory}"
PY=${PY:-python}; TARGET=${TARGET:-0.60}; export CUDA_VISIBLE_DEVICES=${GPU:-0}
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(nuscenes av2-sensor av2-tbv waymo)
PREP=$WORK/prepared_lens_matched; OUT=$WORK/runs_lens_matched; mkdir -p "$PREP" "$OUT"
for S in "${SETS[@]}"; do
  case $S in av2-*) A=av2;; *) A=$S;; esac
  [ "${SKIP_FETCH:-0}" = 1 ] || $PY -m badas3.eval fetch "$A" --raw "$RAW/$A" --set "$S"
  $PY -m badas3.eval prepare "$A" --raw "$RAW/$A" --set "$S" --out "$PREP" --lens-match "$TARGET"
  for ROW in camera fewshot sensor history; do
    case $ROW in camera) ARGS="--speed-source head";; fewshot) ARGS="--speed-source fewshot";; sensor) ARGS="--speed-source sensor";;
                 history) ARGS="--speed-source sensor --past-pose";; esac
    [ -f "$OUT/trajectory_${ROW}_$S.json" ] || $PY -m badas3.eval run --task trajectory --set "$S" --root "$PREP" $ARGS \
      --model nexar-ai/badas-3.0 --revision 3.10.0 --dtype bf16 --batch-size 8 \
      --predictions-dir "$OUT/preds_trajectory_${ROW}_$S" --out "$OUT/trajectory_${ROW}_$S.json"
  done
  for T in speed ego_pose_2s; do
    [ -f "$OUT/${T}_$S.json" ] || $PY -m badas3.eval run --task $T --set "$S" --root "$PREP" --model nexar-ai/badas-3.0 --revision 3.10.0 --out "$OUT/${T}_$S.json"
  done
done
$PY "$(dirname "$0")/summarize.py" "$OUT"
