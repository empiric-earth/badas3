#!/usr/bin/env bash
# Level 2: re-run the four "BADAS-3.0 + K-way" rows of the future_trajectory arm with this checkout's
# `python -m badas3.eval run --task trajectory` and check them against the shipped ledgers and predictions.
#
#   PATH=<kway python dir>:/usr/bin:/bin benchmarks/future_trajectory/rerun/run.sh \
#       --python <venv-kway>/bin/python --bench <prepare out> --compare hf                     # public
#   PATH=<kway python dir>:/usr/bin:/bin benchmarks/future_trajectory/rerun/run.sh \
#       --python <venv-kway>/bin/python --bench <prepare out> --operator --compare operator    # operator: our ledgers
#
# The sets are always prepared locally from the official sources (`python -m badas3.eval prepare <adapter> --set <set>
# --out <prepare out>`, with clips); nothing third-party is downloaded here. Public (default) reads the `public` block of
# ../harness/pins.json and --compare hf gates every cell by golden.json `recut` tier D (cell means against golden's
# means, delta per cell), not bit for bit. --operator reads the `operator` block (the private repo) for the comparison
# only: --compare operator checks ledgers and summaries exact and predictions.jsonl byte for byte against the private
# snapshot; a cell that is not exact still matches when every cell mean is within golden.json `rerun.tolerance` (1 cm or
# 2 % of the cell mean, whichever is larger: the same environment on another GPU generation than the cell's), and its
# predictions are then not required to be byte-identical.
#
# The code is this checkout. The weights are the HF package nexar-ai/badas-3.0 at the revision in
# ../harness/pins.json (tag 3.10.0, the weights the shipped rows ran, sha256-checked below), fetched and loaded through
# `--revision`. Nothing is read from a results-repo checkout, a release index or S3.
#
# The interpreter must be the K-way environment: ../harness/env/python.json "kway" (CPython 3.10.12) with
# ../harness/env/kway-venv.lock installed (README.md, "Environment"). Every package the lock names is checked
# against it, and then the cuDNN torch loads against the one the lock pins, from inside the venv, before any
# GPU work. In that environment the cells reproduce bit for bit on the GPU class they were run on (golden.json
# `rerun.machines`) and within `rerun.tolerance` on another; in another environment per-window minADE6 drifts by up
# to 0.5 m. LD_LIBRARY_PATH and LD_PRELOAD are unset for everything below, so a login profile's cuDNN cannot be
# picked up (benchmarks/ncap/redump/env/check_cudnn.py measures which libcudnn files are mapped).
#
# Options (all optional; the defaults are the six public sets and the four rows):
#   --work DIR      scratch: weights cache, the HF snapshot, outputs                  (KWAY_TRAJ_WORK, ~/kway_traj)
#   --bench DIR     the prepare --out root holding <set>/ (BADAS_BENCH_ROOT); a set not prepared there is an error
#   --python PATH   the K-way venv's interpreter                                       (KWAY_TRAJ_PYTHON, python3)
#   --sets "A B"    sets to run (nuscenes av2-sensor av2-tbv waymo gold-eval-644 chunk99-eval-100); the two internal
#                   Nexar sets only when --bench already holds them
#   --rows "A B"    head (camera v0), fewshot (few-shot v0), sensor (sensor v0), history (ego history, sensor v0)
#   --operator      read the private repo of pins.operator.json (operator-only, not in the public repo) for --compare operator
#   --compare X     hf (public): every cell's mean against the public golden.json, within recut tier D's deltas (rescore_check.py
#                   --rerun --recut; no ledgers, so no per-window or byte comparison);
#                   operator (needs --operator): check every cell against the pinned private snapshot (golden.json, results.tar,
#                   predictions.tar): ledgers and summary metrics exact (rescore_check.py --operator --rerun), predictions byte for byte;
#                   a cell that is not exact passes within golden.json rerun.tolerance (every cell mean within 1 cm or 2 %);
#                   DIR: a directory of shipped ledgers, <family>_<set>.jsonl, ledgers only (rerun_compare.py)
#   --repeat S:R    run cell set S, row R a second time and require max |diff| 0 and identical predictions
#   --fetch-only    check the dataset tag against its pinned commit, check the sets are prepared and, with --compare, fetch the
#                   comparison snapshot, and stop: no environment check, weights, GPU or model. --python then only needs
#                   huggingface_hub (read access to the repo the mode names)
#
# Needs one CUDA GPU (the one CUDA_VISIBLE_DEVICES leaves as cuda:0) and the Hugging Face Hub (operator mode: HF_TOKEN,
# HF_TOKEN_PATH or a cached login); the token is never printed. TMPDIR and CUDA_VISIBLE_DEVICES, when set, are
# recorded in <work>/out/environment.json.
#
# Outputs: <work>/out/results/kway_<row>_<set>.{json,jsonl} and preds_kway_<row>_<set>/, as badas3.eval writes
# them; <work>/out/results_local/ with the names golden.json cites; <work>/out/environment.json; with --compare
# hf, <work>/out/compare.json; with --repeat, <work>/out/repeat.json.
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ARM=$(cd -- "$HERE/.." && pwd)
REPO=$(cd -- "$ARM/../.." && pwd)
HARNESS=$ARM/harness
ENV_DIR=$HARNESS/env
CUDNN_CHECK=$REPO/benchmarks/ncap/redump/env/check_cudnn.py
PKG=nexar-ai/badas-3.0
WEIGHTS_SHA=ef0e12517cbe          # model.safetensors, golden.json hf_weights

LAUNCH="$0 $*"
STARTED=$(date -u +%FT%TZ)
WORK=${KWAY_TRAJ_WORK:-$HOME/kway_traj}
PY=${KWAY_TRAJ_PYTHON:-python3}
BENCH=${BADAS_BENCH_ROOT:-}
SETS="nuscenes av2-sensor av2-tbv waymo gold-eval-644 chunk99-eval-100"
ROWS="head sensor fewshot history"
COMPARE=; REPEAT=; FETCH_ONLY=0; OPERATOR=0
while [ $# -gt 0 ]; do
  case $1 in
    --work) WORK=$2; shift 2;;
    --bench) BENCH=$2; shift 2;;
    --python) PY=$2; shift 2;;
    --sets) SETS=$2; shift 2;;
    --rows) ROWS=$2; shift 2;;
    --compare) COMPARE=$2; shift 2;;
    --repeat) REPEAT=$2; shift 2;;
    --fetch-only) FETCH_ONLY=1; shift;;
    --operator) OPERATOR=1; shift;;
    -h|--help) sed -n "2,56p" "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done

say() { printf '== %s %s\n' "$(date -u +%T)" "$*"; }
die() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }

# Every path below is absolute, whatever the caller passed.
absdir() { mkdir -p -- "$1" && (cd -- "$1" && pwd); }
WORK=$(absdir "$WORK")
BENCH=$(absdir "${BENCH:-$WORK/bench}")
case $COMPARE in
  operator) [ "$OPERATOR" = 1 ] || die "--compare operator needs --operator (it reads the private snapshot)";;
  hf) [ "$OPERATOR" = 0 ] || die "--compare hf is the public comparison (golden means); with --operator use --compare operator";;
esac
if [ -n "$COMPARE" ] && [ "$COMPARE" != hf ] && [ "$COMPARE" != operator ]; then
  [ -d "$COMPARE" ] || die "no directory $COMPARE (--compare)"
  COMPARE=$(cd -- "$COMPARE" && pwd)
fi
if [[ $PY == */* ]]; then [ -x "$PY" ] || die "no interpreter $PY (--python)"; PY=$(cd -- "$(dirname -- "$PY")" && pwd)/$(basename -- "$PY")
else PY=$(command -v "$PY") || die "no interpreter $PY on PATH (--python)"; fi
OUT=$WORK/out
mkdir -p "$OUT/results" "$OUT/results_local"
cd "$WORK"

# The login profile of a DLAMI puts /usr/local/cuda-*/lib, a newer cuDNN, on LD_LIBRARY_PATH. Nothing
# below may see it; the check after the environment check proves which cuDNN torch loaded.
if [ -n "${LD_LIBRARY_PATH:-}${LD_PRELOAD:-}" ]; then
  echo "   note: LD_LIBRARY_PATH/LD_PRELOAD were set; unset for this run (launch with 'bash --noprofile --norc -c', README.md)"
fi
unset LD_LIBRARY_PATH LD_PRELOAD
# The weights cache stays under the work directory; the token path is left where the caller has it.
export HF_HUB_CACHE=${HF_HUB_CACHE:-$WORK/hf_cache}
export PYTHONPATH=$REPO

# The pins, read before anything runs (stdlib only, under the K-way interpreter).
pin() { "$PY" -I -c 'import json, sys; v = json.load(open(sys.argv[1]))[sys.argv[3]]; print(v[sys.argv[2]])' "${PINS_FILE:-$HARNESS/pins.json}" "$1" "${2:-inputs}"; }
if [ "$OPERATOR" = 1 ]; then
  [ -f "$HARNESS/pins.operator.json" ] || die "--operator needs harness/pins.operator.json, which is not in this checkout (it is not part of the public repo)"
  HF_REPO=$(PINS_FILE=$HARNESS/pins.operator.json pin hf_repo operator); HF_TAG=$(PINS_FILE=$HARNESS/pins.operator.json pin hf_tag operator)
  HF_COMMIT=$(PINS_FILE=$HARNESS/pins.operator.json pin hf_dataset_commit operator); PKG_REV=$(pin weights_revision)
else
  HF_REPO=$(pin hf_repo public); HF_TAG=$(pin hf_tag public); HF_COMMIT=$(pin hf_dataset_commit public); PKG_REV=$(pin weights_revision)
fi
family() {  # row -> the family golden.json and results.tar name
  case $1 in
    head) echo kway_camv0_video_wp;; fewshot) echo kway_camv0fs_video_wp;;
    sensor) echo kway_sensor_video_wp;; history) echo kway_sensor_pose_wp;;
    *) die "unknown row $1";;
  esac
}
rowname() {  # row -> the name golden.json gives the row
  case $1 in
    head) echo "BADAS-3.0 + K-way video, camera v0";; fewshot) echo "BADAS-3.0 + K-way video, few-shot v0";;
    sensor) echo "BADAS-3.0 + K-way video, sensor v0";; history) echo "BADAS-3.0 + K-way video + ego history, sensor v0";;
    *) die "unknown row $1";;
  esac
}
rowargs() {
  case $1 in
    head) echo "--speed-source head";; sensor) echo "--speed-source sensor";;
    fewshot) echo "--speed-source fewshot";; history) echo "--speed-source sensor --past-pose";;
    *) die "unknown row $1";;
  esac
}
for ROW in $ROWS; do family "$ROW" >/dev/null; done

check_tag() {
say "dataset tag $HF_REPO@$HF_TAG"
"$PY" -I - "$HF_REPO" "$HF_TAG" "$HF_COMMIT" <<'EOF' || die "dataset tag $HF_TAG does not resolve to $HF_COMMIT"
import sys
from huggingface_hub import HfApi
repo, tag, want = sys.argv[1:]
got = HfApi().dataset_info(repo, revision=tag).sha
if got != want:
    sys.exit(f"{repo}@{tag} resolves to {got}, expected {want}")
print(f"   {got}")
EOF
}
fetch_sets() {
for SET in $SETS; do
  [ -f "$BENCH/$SET/manifest.parquet" ] && continue
  die "no $BENCH/$SET/manifest.parquet: prepare it from the official source (python -m badas3.eval prepare <adapter> --set $SET --raw RAW --out $BENCH --ffmpeg <pinned>) and pass --bench <that --out>; to run only some sets pass --sets (a dataset left out of the release has no ids to prepare from)"
done
}
fetch_comparison() {
  say "comparison snapshot: $HF_REPO@${HF_COMMIT:0:8}"
  if [ "$OPERATOR" = 1 ]; then
    "$PY" -m badas3.bench.fetch trajectory --operator --revision "$HF_TAG" --expect-commit "$HF_COMMIT" --local-dir "$SHIPPED" \
        --include golden.json --include results.tar --include predictions.tar | sed 's/^/   /'
  else
    "$PY" -m badas3.bench.fetch trajectory --revision "$HF_TAG" --expect-commit "$HF_COMMIT" --local-dir "$SHIPPED" \
        --include golden.json | sed 's/^/   /'
  fi
}
if [ "$FETCH_ONLY" = 1 ]; then
  check_tag
  fetch_sets
  if [ "$COMPARE" = hf ] || [ "$COMPARE" = operator ]; then SHIPPED=$WORK/shipped; fetch_comparison; fi
  say "fetch only: stopped before the environment check, the weights and every model step"
  exit 0
fi

# --- the environment ---------------------------------------------------------
say "environment: $PY"
"$PY" -I - "$ENV_DIR/python.json" "$ENV_DIR/kway-venv.lock" <<'EOF' || die "the interpreter is not the K-way environment of harness/env/python.json \"kway\" and kway-venv.lock (--python)"
import json, re, sys
py_pin, lockfile = sys.argv[1:]
want_py = json.load(open(py_pin))["interpreters"]["kway"]["version"]
got_py = sys.version.split()[0]
if got_py != want_py:
    sys.exit(f"python {got_py} != pinned {want_py} ({py_pin})")
from importlib.metadata import PackageNotFoundError, version
bad, n = [], 0
for line in open(lockfile):
    m = re.match(r"([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
    if not m:
        continue
    n += 1
    try:
        got = version(m.group(1))
    except PackageNotFoundError:
        got = "missing"
    if got != m.group(2):
        bad.append(f"{m.group(1)} {got} != {m.group(2)}")
if bad:
    sys.exit(f"{len(bad)} of {n} packages differ from {lockfile}: " + "; ".join(bad[:12]) + (" ..." if len(bad) > 12 else ""))
print(f"   python {got_py}, {n} packages equal {lockfile.rsplit('/', 1)[-1]}")
EOF
say "cuDNN pin (kway-venv.lock), loaded by $PY"
"$PY" -I "$CUDNN_CHECK" --lock "$ENV_DIR/kway-venv.lock" --json "$WORK/cudnn.json" ||
  die "torch does not load the cuDNN kway-venv.lock pins from inside the venv; stopping before any GPU work (details above)"
WHERE=$("$PY" -c 'import badas3, os, sys; f = os.path.realpath(badas3.__file__); r = os.path.realpath(sys.argv[1]); sys.exit(0 if f.startswith(r + os.sep) else f"badas3 imports from {f}, not the checkout {r}")' "$REPO" 2>&1) || die "$WHERE"

# --- the pins and the weights ------------------------------------------------
check_tag
say "$PKG@${PKG_REV:0:8}"
"$PY" -I - "$PKG" "$PKG_REV" "$WEIGHTS_SHA" <<'EOF' || die "could not fetch $PKG@$PKG_REV, or model.safetensors is not the shipped one"
import hashlib, sys
from huggingface_hub import snapshot_download
repo, rev, want = sys.argv[1:]
snap = snapshot_download(repo, revision=rev)
h = hashlib.sha256()
with open(snap + "/model.safetensors", "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
print(f"   model.safetensors {h.hexdigest()}")
if not h.hexdigest().startswith(want):
    sys.exit(f"model.safetensors sha256 {h.hexdigest()}, golden.json says {want}...")
EOF

# --- the environment record --------------------------------------------------
"$PY" -I - "$ENV_DIR" "$REPO" "$WORK/cudnn.json" "$OUT/environment.json" "$PKG_REV" "$HF_REPO" "$HF_TAG" "$HF_COMMIT" "$LAUNCH" "$STARTED" <<'EOF'
import hashlib, json, os, subprocess, sys
env_dir, repo, cudnn_json, out, pkg_rev, hf_repo, hf_tag, hf_commit, launch, started = sys.argv[1:]
ld = os.environ.get("LD_LIBRARY_PATH")      # before cv2: importing it appends its own lib64 to LD_LIBRARY_PATH
import cv2, numpy, safetensors, torch, transformers
def run(*a):
    try:
        return subprocess.run(a, capture_output=True, text=True, cwd=repo).stdout.strip() or None
    except OSError:
        return None
smi = run("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0")
lock = open(env_dir + "/kway-venv.lock", "rb").read()
import re
version = re.search(r'^version\s*=\s*"([^"]+)"', open(repo + "/pyproject.toml").read(), re.M).group(1)
rec = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
       "cudnn": json.load(open(cudnn_json))["cudnn"], "cudnn_check": "cudnn.json beside this file's run record",
       "transformers": transformers.__version__, "opencv-python-headless": cv2.__version__, "numpy": numpy.__version__,
       "safetensors": safetensors.__version__, "gpu": torch.cuda.get_device_name(0), "driver": smi,
       "lock": "harness/env/kway-venv.lock", "lock_sha256": hashlib.sha256(lock).hexdigest(),
       "badas3_checkout": {"version": version, "describe": run("git", "describe", "--tags", "--always", "--dirty"),
                           "commit": run("git", "rev-parse", "HEAD")},
       "weights": {"repo": "nexar-ai/badas-3.0", "revision": pkg_rev},
       "dataset": {"repo": hf_repo, "tag": hf_tag, "commit": hf_commit},
       "TMPDIR": os.environ.get("TMPDIR"), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
       "LD_LIBRARY_PATH": ld, "PATH": os.environ.get("PATH"), "launch": launch, "started_utc": started}
json.dump(rec, open(out, "w"), indent=1)
print("   " + "  ".join(f"{k} {rec[k]}" for k in ("python", "torch", "cuda", "cudnn", "transformers", "gpu", "driver")))
EOF
cp "$WORK/cudnn.json" "$OUT/cudnn.json"

# --- the sets ----------------------------------------------------------------
fetch_sets

# --- the runs ----------------------------------------------------------------
run_cell() {  # <set> <row> <results dir>
  local SET=$1 ROW=$2 D=$3 F
  F=$D/kway_${ROW}_${SET}.json
  [ -f "$F" ] && { say "skip $F"; return 0; }
  mkdir -p "$D"
  say "$SET $ROW"
  # shellcheck disable=SC2046
  "$PY" -m badas3.eval run --model "$PKG" --revision "$PKG_REV" --set "$SET" --root "$BENCH" --task trajectory \
      $(rowargs "$ROW") --dtype bf16 --batch-size 8 --out "$F" > "${F%.json}.log" 2>&1 \
    || { tail -20 "${F%.json}.log" >&2; die "badas3.eval failed on $SET $ROW (${F%.json}.log)"; }
  grep -E "^\[run\]" "${F%.json}.log" | tail -1 | sed 's/^/   /'
}
for SET in $SETS; do for ROW in $ROWS; do run_cell "$SET" "$ROW" "$OUT/results"; done; done

# --- the names golden.json cites ---------------------------------------------
say "results_local"
for SET in $SETS; do
  for ROW in $ROWS; do
    fam=$(family "$ROW")
    cp "$OUT/results/kway_${ROW}_${SET}.jsonl" "$OUT/results_local/${fam}_${SET}.jsonl"
    mkdir -p "$OUT/results_local/preds_${fam%_wp}_${SET}"
    cp "$OUT/results/preds_kway_${ROW}_${SET}/predictions.jsonl" "$OUT/results_local/preds_${fam%_wp}_${SET}/"
    "$PY" -I - "$OUT/results/kway_${ROW}_${SET}.json" "$OUT/results_local/${fam}_${SET}.json" "$OUT/environment.json" "$PKG_REV" "$(rowname "$ROW")" <<'EOF'
import json, sys
src, dst, env, rev, name = sys.argv[1:]
j = json.load(open(src))
e = json.load(open(env))
j["model_run"] = j["model"]; j["model"] = name
j["package"] = f"badas3 {e['badas3_checkout']['describe'] or e['badas3_checkout']['version']} (this checkout) on nexar-ai/badas-3.0 @ {rev[:8]} (weights)"
j["environment"] = e
json.dump(j, open(dst, "w"), indent=1)
m = j["metrics"]
print(f'   {j["model"]:50s} {j["dataset"]:18s} n={j["n_ok"]:5d} minade6@6.4s={m["minade6_6.4s"]:.4f} ade1@6.4s={m["ade1_6.4s"]:.4f}')
EOF
  done
done

# --- the comparison ----------------------------------------------------------
STATUS=0
SETS_CSV=$(echo $SETS | tr ' ' ,)
if [ "$COMPARE" = hf ]; then
  SHIPPED=$WORK/shipped
  fetch_comparison
  say "cell means against golden.json (public: tier D deltas of golden.json recut)"
  MODELS=()
  for ROW in $ROWS; do MODELS+=(--model "$(rowname "$ROW")"); done
  "$PY" "$HARNESS/rescore_check.py" --hf "$SHIPPED" --cache "$WORK/_rescore" --rerun "$OUT" --recut --sets "$SETS_CSV" "${MODELS[@]}" \
      --json "$OUT/compare.json" | sed 's/^/   /' || STATUS=1
elif [ "$COMPARE" = operator ]; then
  SHIPPED=$WORK/shipped
  fetch_comparison
  say "ledgers and summaries against golden.json and results.tar"
  MODELS=()
  for ROW in $ROWS; do MODELS+=(--model "$(rowname "$ROW")"); done
  "$PY" "$HARNESS/rescore_check.py" --operator --hf "$SHIPPED" --cache "$WORK/_rescore" --rerun "$OUT" --sets "$SETS_CSV" "${MODELS[@]}" \
      --json "$OUT/compare.json" | sed 's/^/   /' || STATUS=1
  say "predictions byte for byte against predictions.tar"
  mkdir -p "$WORK/_shipped_preds"
  tar -xf "$SHIPPED/predictions.tar" -C "$WORK/_shipped_preds" --wildcards 'predictions/local/preds_kway_*'
  NP=0; BADP=0; TOLP=0
  for SET in $SETS; do
    for ROW in $ROWS; do
      fam=$(family "$ROW"); d=preds_${fam%_wp}_${SET}
      NP=$((NP + 1))
      if ! cmp -s "$OUT/results_local/$d/predictions.jsonl" "$WORK/_shipped_preds/predictions/local/$d/predictions.jsonl"; then
        # a cell that matched within golden.json rerun.tolerance (not exact) is not expected to be byte-identical
        if "$PY" -I -c 'import json, sys; sys.exit(0 if any(r["name"] == sys.argv[2] and r["set"] == sys.argv[3] and r["ok"] and not r["exact"] for r in json.load(open(sys.argv[1]))) else 1)' \
            "$OUT/compare.json" "$(rowname "$ROW")" "$SET" 2>/dev/null; then
          echo "   differs (the cell matched within rerun.tolerance, not bit for bit): $d/predictions.jsonl"; TOLP=$((TOLP + 1))
        else
          echo "   DIFFERS: $d/predictions.jsonl"; BADP=$((BADP + 1))
        fi
      fi
    done
  done
  echo "   $((NP - BADP - TOLP))/$NP predictions.jsonl files byte-identical to the shipped ones"
  [ "$TOLP" -eq 0 ] || echo "   $TOLP/$NP differ in cells that matched within golden.json rerun.tolerance (1 cm or 2 % of a cell mean)"
  [ "$BADP" -eq 0 ] || STATUS=1
elif [ -n "$COMPARE" ]; then
  say "per-window comparison with $COMPARE (ledgers only)"
  "$PY" "$HARNESS/rerun_compare.py" "$OUT/results_local" "$COMPARE" --sets "$SETS" --rows "$ROWS" | sed 's/^/   /' || STATUS=1
fi

# --- the repeat --------------------------------------------------------------
if [ -n "$REPEAT" ]; then
  RSET=${REPEAT%%:*}; RROW=${REPEAT##*:}
  [ -f "$OUT/results/kway_${RROW}_${RSET}.jsonl" ] || die "--repeat $REPEAT: that cell is not among --sets and --rows"
  say "repeat $RSET $RROW"
  rm -rf "$OUT/repeat"
  run_cell "$RSET" "$RROW" "$OUT/repeat"
  "$PY" -I - "$HARNESS" "$OUT" "$RSET" "$RROW" <<'EOF' || STATUS=1
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import rerun_compare as rc
out, s, r = sys.argv[2:]
out = Path(out)
a = rc.compare_ledgers(rc.load_ledger(out / "repeat" / f"kway_{r}_{s}.jsonl"), rc.load_ledger(out / "results" / f"kway_{r}_{s}.jsonl"))
same = (out / "repeat" / f"preds_kway_{r}_{s}" / "predictions.jsonl").read_bytes() == (out / "results" / f"preds_kway_{r}_{s}" / "predictions.jsonl").read_bytes()
rec = {"cell": f"{rc.FAMILY[r]}_{s}", "windows": a["windows"], "windows_match": a["windows_match"], "metrics": a["metrics"],
       "max_abs_diff": a["max_abs_diff"], "predictions_byte_identical": same}
json.dump(rec, open(out / "repeat.json", "w"), indent=1)
print(f"   {rec['cell']}: {a['windows_match']}/{a['windows']} windows equal, max |diff| {a['max_abs_diff']}, predictions byte-identical: {same}")
sys.exit(0 if a["ok"] and a["max_abs_diff"] == 0 and same else 1)
EOF
fi

[ "$STATUS" -eq 0 ] || die "the re-run does not reproduce the shipped rows (details above)"
say "done: $OUT/results_local"
