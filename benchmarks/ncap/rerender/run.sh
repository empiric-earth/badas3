#!/usr/bin/env bash
# The re-render check, end to end: render the sampled pairs fresh in CARLA with the
# pinned renderer, dump and score BADAS-3.0 3.2.0 on them, and compare the frames and
# the fixed-commit verdicts with the shipped stores.
#
#   benchmarks/ncap/rerender/run.sh --carla /path/to/CARLA_0.9.16 \
#       --carla-python <carla venv>/bin/python --gpu-python <torch venv>/bin/python --cb-python <crashbench venv>/bin/python
#
# Every input comes from the HF mirror (tag below), the HF model package (revision below),
# this repo (the renderer and the scorer vendored under ../harness/upstream/, checked against
# their manifest before anything runs) and one public git repo at a pinned commit: Vector's
# OSC-NCAP-scenarios, the junction road the junction cells are anchored on. Needs a CARLA
# 0.9.16 install, one GPU for the dump, and access to the Hugging Face Hub. Nothing is written
# anywhere but --work.
#
# Stages run in this order; name some to run only those (all by default):
#   fetch    Vector's repo, the mirror snapshot, the shipped frames and ledgers of the
#            sample, the stage and the dump manifest restricted to the sample
#   render   the 75 deg pass, then the 150 deg pass twice: placed from the shipped
#            75 deg record (the one dumped, as the shipped store was made) and
#            from the fresh one (pixels only). One CARLA session per pass group:
#            repeated load_world segfaults the server.
#   dump     `python -m badas3.eval run --task ncap` (dump stage): 3.2.0 on the fresh 75 deg and 150 deg clips, and the control:
#            3.2.0 on the SHIPPED 75 deg clips, which separates render drift from dump drift
#   score    the vendored scorer and protocol scorer on the three dumps
#   check    check.py, then its self-test, then envelope.py: each field against the
#            observed spread in envelope.json
#
# Options (all optional except --carla for render):
#   --work DIR          scratch for everything          (NCAP_RERENDER_WORK, default ~/ncap_rerender16)
#   --hf DIR            snapshot of the mirror at the tag    (default <work>/hf, downloaded)
#   --carla DIR         CARLA 0.9.16 root                    (CARLA_ROOT)
#   --carla-python P    python with the carla 0.9.16 wheel, env/carla-venv.lock   (NCAP_CARLA_PYTHON, default python3)
#   --gpu-python P      python with torch (CUDA) and badas3, ../redump/env/gpu-venv.lock,   (GPU_PY, default python3)
#                        built by ../redump/env/install_gpu_venv.sh
#   --cb-python P       the scorer's python, ../harness/env/crashbench-venv.lock    (CB_PY, default python3)
#   --port N            CARLA RPC port                       (default 2016)
#   --carla-gpu N        Vulkan adapter index CarlaUE4.sh renders on, passed as
#                        -graphicsadapter=N (NCAP_CARLA_GPU). The dump stages already follow
#                        CUDA_VISIBLE_DEVICES; CARLA does not, and without this it renders on
#                        whatever adapter Vulkan picks by default, which is not necessarily the
#                        GPU the operator reserved. Each CARLA session prints the GPU
#                        UUID it actually lands on (from nvidia-smi, best-effort) so a mismatch
#                        is visible even when --carla-gpu is left unset.
#   --sample FILE       the sampled pairs                    (default sample.json here)
#   --workers N         scorer processes                     (default 4)
#   --strict            exit 1 when the check stage finds a field outside envelope.json
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ARM=$(cd -- "$HERE/.." && pwd)
REPO=$(cd -- "$ARM/../.." && pwd)
HARNESS=$ARM/harness
HF_REPO=nexar-ai/badas3-bench-ncap-crash-avoidance
HF_TAG=v1.6-cvpr
PKG=nexar-ai/badas-3.0
PKG_REV=3.10.0   # the Hub tag of the weights the shipped rows ran (sha256 in ../harness/pins.json, checked before loading); ../redump/run.sh pins it too
VECTOR=(https://github.com/vectorgrp/OSC-NCAP-scenarios.git 15365d18bd7d1d6aff46c75938eddaf4325ac8f3)
ROWS=(badas3_3_2_0 badas3_3_2_0_3cam150)
CONTROL=badas3_3_2_0

WORK=${NCAP_RERENDER_WORK:-$HOME/ncap_rerender16}
HF=; CARLA=${CARLA_ROOT:-}; PORT=2016; SAMPLE=$HERE/sample.json; WORKERS=4
CARLA_PY=${NCAP_CARLA_PYTHON:-python3}; GPU_PY=${GPU_PY:-python3}; CB_PY=${CB_PY:-python3}; STRICT=
CARLA_GPU=${NCAP_CARLA_GPU:-}
STAGES=()
while [ $# -gt 0 ]; do
  case $1 in
    --work) WORK=$2; shift 2;;
    --hf) HF=$2; shift 2;;
    --carla) CARLA=$2; shift 2;;
    --carla-python) CARLA_PY=$2; shift 2;;
    --gpu-python) GPU_PY=$2; shift 2;;
    --cb-python) CB_PY=$2; shift 2;;
    --port) PORT=$2; shift 2;;
    --carla-gpu) CARLA_GPU=$2; shift 2;;
    --sample) SAMPLE=$2; shift 2;;
    --workers) WORKERS=$2; shift 2;;
    --strict) STRICT=--strict; shift;;
    fetch|render|dump|score|check) STAGES+=("$1"); shift;;
    -h|--help) sed -n '2,40p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ ${#STAGES[@]} -gt 0 ] || STAGES=(fetch render dump score check)
HF=${HF:-$WORK/hf}
RES=$HF/results                       # the snapshot's metadata layer: cells.json, thresholds, sha list, fixed_commit/
V3=$WORK/bench/ncap-twins/v3          # the mirror's tars unpack here
CELLS=$V3/catalogue/cells_rerender/cells.json
TREE=$WORK/tree
STAGE=$WORK/stage
mkdir -p "$WORK/logs"
# CARLA 0.9.16 dlopens libvulkan.so.1 and does not ship it: env/system.json pins the loader, README.md
# "The Vulkan loader" unpacks it under <work>/sys without root.
VKLIB=$WORK/sys/usr/lib/x86_64-linux-gnu
[ -d "$VKLIB" ] && export LD_LIBRARY_PATH=$VKLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

if command -v sha256sum >/dev/null; then sha() { sha256sum "$1" | cut -d' ' -f1; }
else sha() { shasum -a 256 "$1" | cut -d' ' -f1; }; fi
say() { printf '== %s %s\n' "$*" "$(date -u +%FT%TZ)"; }
die() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }
pyx() { [ -x "$1" ] || command -v "$1" >/dev/null || die "no interpreter $1"; }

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
uuids() { "$CB_PY" -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['uuids']))" "$SAMPLE"; }
# Before any download: a box without the loader or the NVIDIA ICD would otherwise render nothing
# and say so only when the RPC client times out.
preflight() {
  pyx "$CARLA_PY"
  "$CARLA_PY" -c 'import ctypes; ctypes.CDLL("libvulkan.so.1")' 2>/dev/null ||
    die "libvulkan.so.1 does not load: CARLA 0.9.16 needs the Vulkan loader (libvulkan1 1.3.204.1-2, env/system.json); unpack it under $WORK/sys as README.md 'The Vulkan loader' says"
  local icd
  for icd in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json; do [ -f "$icd" ] && return 0; done
  die "no NVIDIA Vulkan ICD (/etc/vulkan/icd.d/nvidia_icd.json): the driver provides it, README.md 'The Vulkan loader'"
}
carla_alive() {  # <pid> <log>: the CarlaUE4.sh we started is still running, else die with why
  kill -0 "$1" 2>/dev/null && return 0
  local rc=0; wait "$1" || rc=$?
  kill -- "-$1" 2>/dev/null || true
  tail -n 20 "$WORK/logs/carla_$2.log" | sed 's/^/   carla: /' >&2
  die "CarlaUE4.sh exited with code $rc (log $WORK/logs/carla_$2.log, last 20 lines above); code 1 with no Unreal log lines after the banner is usually a missing libvulkan.so.1, README.md 'The Vulkan loader'"
}
clone_at() {  # <url> <commit> <dir>
  if [ ! -e "$3/.git" ]; then git clone --quiet --no-checkout "$1" "$3"; git -C "$3" checkout --quiet --detach "$2"; fi
  [ "$(git -C "$3" rev-parse HEAD)" = "$2" ] || die "$3 is not at $2"
  [ -z "$(git -C "$3" status --porcelain --untracked-files=no)" ] || die "$3 has local modifications"
}
# The pinned code, assembled fresh from ../harness/upstream/ after the manifest check. Every
# stage that runs it rebuilds it: a tree left by an interrupted run is not trusted.
build_tree() {
  pyx "$CB_PY"
  "$CB_PY" "$HARNESS/check_upstream.py" --tree "$TREE" --hf "$HF" || die "harness/upstream/ differs from its MANIFEST.json"
}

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

stage_fetch() {
  pyx "$GPU_PY"; pyx "$CB_PY"
  say "Vector's OSC-NCAP-scenarios at ${VECTOR[1]}"
  clone_at "${VECTOR[0]}" "${VECTOR[1]}" "$WORK/OSC-NCAP-scenarios"

  say "mirror $HF_REPO@$HF_TAG -> $HF"
  local inc=(); for p in "data/dashcam*" predictions/dump_manifest.parquet results/cells.json results/rig_observability.csv results/s3_file_sha256.txt results/frozen_thresholds.json "results/fixed_commit/*" "scenarios/rigs/*" scenarios/catalogue.tar scenarios/stage.tar; do inc+=(--include "$p"); done
  for r in "${ROWS[@]}"; do inc+=(--include "results/$r/score/*"); done
  PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} "$GPU_PY" -m badas3.bench.fetch ncap --revision "$HF_TAG" --local-dir "$HF" "${inc[@]}"
  check_hf_commit "$GPU_PY"
  mkdir -p "$WORK/bench"
  for t in catalogue stage; do tar -xf "$HF/scenarios/$t.tar" -C "$WORK/bench"; done

  say "shipped frames and clips of the sample"
  "$CB_PY" "$HERE/fetch_shipped.py" --hf "$HF" --sample "$SAMPLE" --out "$WORK/shipped"
  say "shipped ledgers, sha-checked against $RES/s3_file_sha256.txt"
  for r in "${ROWS[@]}"; do
    rel=rows/$r/score/ledger.jsonl
    want=$(awk -v p="$rel" '$2 == p {print $1}' "$RES/s3_file_sha256.txt")
    [ -n "$want" ] && [ "$(sha "$HF/results/$r/score/ledger.jsonl")" = "$want" ] || die "$r ledger sha256"
    mkdir -p "$WORK/shipped/rows/$r/score"; ln -sfn "$HF/results/$r/score/ledger.jsonl" "$WORK/shipped/$rel"
  done

  # The renderer resolves a cell's esmini csv relative to the directory cells.json
  # sits in, and reads the junction road from `xodr`: point both at the fetched
  # copies. Every other field is the pinned cells.json unchanged; `xosc` keeps the
  # path it was generated from, which nothing in the render, dump or score path reads.
  say "cells.json on the fetched catalogue"
  "$CB_PY" - "$RES/cells.json" "$CELLS" "$WORK/OSC-NCAP-scenarios" <<'EOF'
import json, sys
from pathlib import Path
src, out, vector = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cells = json.loads(src.read_text())
for c in cells:
    d = "esmini382" if Path(c["csv"]).parent.name == "esmini382" else "esmini_all"
    c["csv"] = f"{d}/{Path(c['csv']).name}"
    if not (out.parent.parent / c["csv"]).exists():
        raise SystemExit(f"{c['uuid']}: {c['csv']} not in the fetched catalogue")
    if c.get("xodr"):
        c["xodr"] = str(vector / c["xodr"].split("/OSC-NCAP-scenarios/", 1)[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cells, indent=1) + "\n")
print(f"   {len(cells)} cells -> {out}")
EOF

  # The sample-restricted stage and dump manifest the dump and the scorer read. The
  # thresholds are the snapshot's v3 protocol, what the shipped rows were scored with; the copy
  # in the mirror's stage.tar at this tag is an older file nothing on this path reads.
  say "stage for the sample"
  mkdir -p "$STAGE" "$WORK/rows" "$WORK/control"
  ln -sfn "$V3/stage/scenes" "$STAGE/scenes"
  cp "$RES/frozen_thresholds.json" "$STAGE/"
  "$CB_PY" - "$V3/stage" "$HF/predictions/dump_manifest.parquet" "$WORK" $(uuids) <<'EOF'
import sys
import pandas as pd
stage, man, work, *u = sys.argv[1:]
u = set(u)
for f in ("roster.csv", "windows.csv"):
    d = pd.read_csv(f"{stage}/{f}"); d[d.uuid.isin(u)].to_csv(f"{work}/stage/{f}", index=False)
d = pd.read_parquet(f"{stage}/manifest.parquet"); d[d.uuid.isin(u)].to_parquet(f"{work}/stage/manifest.parquet")
d = pd.read_parquet(man); d = d[d.uuid.isin(u)]
for rows in ("rows", "control"):
    d.to_parquet(f"{work}/{rows}/dump_manifest.parquet")
print(f"   {d.uuid.nunique()} uuids, {len(d)} windows")
EOF
}

carla_session() {  # <log> <pass>...
  local log=$1; shift
  [ -x "$CARLA/CarlaUE4.sh" ] || die "no CARLA at '$CARLA' (pass --carla)"
  local adapter=()
  [ -n "$CARLA_GPU" ] && adapter=(-graphicsadapter="$CARLA_GPU")
  set -m   # its own process group, so the teardown below kills this CARLA and nothing else
  "$CARLA/CarlaUE4.sh" -RenderOffScreen -nosound -carla-rpc-port="$PORT" "${adapter[@]}" > "$WORK/logs/carla_$log.log" 2>&1 < /dev/null &
  local pid=$!
  set +m
  local up=
  for _ in $(seq 90); do carla_alive "$pid" "$log"; (echo > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && { up=1; break; }; sleep 2; done; carla_alive "$pid" "$log"
  if [ -z "$up" ]; then
    kill -- "-$pid" 2>/dev/null || true
    tail -n 20 "$WORK/logs/carla_$log.log" | sed 's/^/   carla: /' >&2
    die "CarlaUE4.sh (pid $pid) is running but RPC port $PORT did not open in 180 s (log $WORK/logs/carla_$log.log, last 20 lines above)"
  fi
  sleep 10
  carla_report_gpu "$log" "$pid"
  local rc=0
  for p in "$@"; do run_watched "$pid" "$log" "$p" || { rc=1; break; }; done   # a later pass reads an earlier one's record
  # CARLA logs "Exiting abnormally (error code: 143)" for this SIGTERM, the same line an outside kill leaves.
  # A session that died on its own never reaches this line.
  say "carla ($log): stopping pid $pid after its passes"
  kill -- "-$pid" 2>/dev/null || true
  return $rc
}

carla_report_gpu() {  # <log> <shell wrapper pid> -- best-effort, never fails the run
  local log=$1 wrapper=$2
  command -v nvidia-smi >/dev/null || { say "carla ($log): nvidia-smi not found, GPU landed on not checked"; return 0; }
  # Only this session's CARLA: the wrapper pid run.sh holds and its descendants. A
  # pgrep by name would also find another session's CARLA on a shared box.
  local pids="$wrapper" kids
  kids=$(pgrep -P "$wrapper" 2>/dev/null || true)
  while [ -n "$kids" ]; do
    pids="$pids $kids"
    kids=$(for k in $kids; do pgrep -P "$k" 2>/dev/null || true; done)
  done
  local apps uuid found=
  apps=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null || true)
  for p in $pids; do
    uuid=$(printf '%s\n' "$apps" | awk -F', *' -v p="$p" '$1==p {print $2}' | head -1)
    if [ -n "$uuid" ]; then
      say "carla ($log): landed on GPU $uuid (pid $p)${CARLA_GPU:+, requested -graphicsadapter=$CARLA_GPU}"
      found=1
      break
    fi
  done
  [ -n "$found" ] || say "carla ($log): could not resolve a GPU UUID from nvidia-smi for pid(s) [$pids]${CARLA_GPU:+; requested -graphicsadapter=$CARLA_GPU}"
}
. "$HERE/watch.sh"
pass_75() {
  local R=$TREE/scripts/ncap_bench_render_frames.py
  say "dashcam 75 deg"
  "$CARLA_PY" "$R" --cells "$CELLS" --out "$WORK/framestore" --port "$PORT" \
      --junction-anchor Town05:1574:0 --only $(uuids) &&
  "$CARLA_PY" "$R" --cells "$CELLS" --out "$WORK/framestore" --commit-manifests --only $(uuids)
}
pass_150() {  # <out store> <placed from store>
  local R=$TREE/scripts/ncap_bench_render_cyl_frames.py
  say "dashcam 3cam150 -> $1, placed from $2"
  "$CARLA_PY" "$R" --cells "$CELLS" --out "$1" --port "$PORT" --spawn-from "$2" --only $(uuids) &&
  "$CARLA_PY" "$R" --cells "$CELLS" --out "$1" --commit-manifests --only $(uuids)
}
pass_150_shipped() { pass_150 "$WORK/dashcam_3cam150_framestore" "$WORK/shipped/framestore"; }
pass_150_fresh() { pass_150 "$WORK/dashcam_3cam150_framestore_freshspawn" "$WORK/framestore"; }

stage_render() {
  pyx "$CARLA_PY"; build_tree
  export PYTHONNOUSERSITE=1
  rm -f "$WORK/render.done"
  carla_session a pass_75 pass_150_fresh
  carla_session b pass_150_shipped
  "$CB_PY" "$HERE/check.py" --work "$WORK" --sample "$SAMPLE" --render-complete || die "the render left sampled windows out (above)"
  touch "$WORK/render.done"
}

stage_dump() {
  pyx "$GPU_PY"
  [ -f "$WORK/render.done" ] || die "no finished render in $WORK (run the render stage)"
  check_cudnn_pin
  rm -f "$WORK/dump.done"
  dump() {  # <rows dir> <row> <clips dir>
    say "dump $2 on $3"
    rm -f "$1/$2/preds.parquet"
    LD_LIBRARY_PATH=$GPU_LD PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} "$GPU_PY" -m badas3.eval run --task ncap --stages dump \
      --root "$HF" --row "$2" --manifest "$1/dump_manifest.parquet" --clips "$3" --stage "$STAGE" \
      --out "$1/$2" --work "$WORK" --model "$PKG" --revision "$PKG_REV"
  }
  dump "$WORK/rows" badas3_3_2_0 "$WORK/framestore/manifests/ours_clips"
  dump "$WORK/rows" badas3_3_2_0_3cam150 "$WORK/dashcam_3cam150_framestore/manifests/ours_clips_3cam150"
  dump "$WORK/control" "$CONTROL" "$WORK/shipped/framestore/manifests/ours_clips"
  touch "$WORK/dump.done"
}

stage_score() {
  build_tree
  [ -f "$WORK/dump.done" ] || die "no finished dump in $WORK (run the dump stage)"
  score() {  # <rows dir> <row>
    local dir=$1/$2
    [ -f "$dir/preds.parquet" ] || die "no dump at $dir"
    say "score $2 in $1"
    rm -rf "$dir/score"
    "$CB_PY" "$TREE/scripts/ncap_bench_score.py" --stage-dir "$STAGE" --roster "$STAGE/roster.csv" \
      --thresholds "$RES/frozen_thresholds.json" --manifest "$1/dump_manifest.parquet" \
      --control-cache "$WORK/control_cache.json" --workers "$WORKERS" \
      --preds "$dir/preds.parquet" --out-dir "$dir/score" 2>&1 | tail -12 | sed 's/^/   /'
    say "protocol $2"
    "$CB_PY" "$TREE/scripts/ncap_bench_protocol_score.py" \
      --pairs "$dir/score/pairs.csv" --summary "$dir/score/summary.csv" \
      --cells "$RES/cells.json" --grid "$TREE/docs/protocol/cafc_v12/ncap_certification_grid.csv" \
      --rig-observability "$RES/rig_observability.csv" --out "$dir/score" 2>&1 | tail -6 | sed 's/^/   /'
  }
  for r in "${ROWS[@]}"; do score "$WORK/rows" "$r"; done
  score "$WORK/control" "$CONTROL"
  touch "$WORK/score.done"
}

stage_check() {
  build_tree
  # a stage killed half way leaves outputs a later check would read as a full run
  [ -f "$WORK/score.done" ] && [ "$WORK/score.done" -nt "$WORK/render.done" ] \
    || die "no score finished after the last render in $WORK (run render, dump and score)"
  local args=(--repo "$TREE" --work "$WORK" --shipped-store "$WORK/shipped" --sample "$SAMPLE"
              --fixed-commit-dir "$RES/fixed_commit")
  "$CB_PY" "$HERE/check.py" "${args[@]}" --out "$WORK/rerender_check.json"
  "$CB_PY" "$HERE/check.py" "${args[@]}" --out "$WORK/selftest.json" --self-test
  if cmp -s "$WORK/rerender_check.json" "$HERE/rerender_check.json"; then
    say "rerender_check.json identical to the committed one"
  else
    say "rerender_check.json differs from the committed one: diff $WORK/rerender_check.json $HERE/rerender_check.json"
  fi
  say "envelope"
  "$CB_PY" "$HERE/envelope.py" "$WORK/rerender_check.json" $STRICT
}

case " ${STAGES[*]} " in *" render "*) preflight;; esac
for s in "${STAGES[@]}"; do
  log=$WORK/logs/$s.log
  say "stage $s (log $log)"
  # not `stage | tee`: errexit is off inside a function whose status is tested
  "stage_$s" > >(tee "$log") 2>&1
done
say "done"
