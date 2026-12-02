#!/usr/bin/env bash
# Build the GPU venv redump/run.sh's dump stage (and rerender/run.sh's --gpu-python) runs in:
# gpu-venv.lock's pinned versions from PyPI, then the HF package `nexar-ai/badas-3.0` at the
# revision below, installed --no-deps. gpu-venv.lock is a `pip freeze` capture, not a
# `pip install -r` target on its own (see the comment at its top); this script is that target.
#
#   benchmarks/ncap/redump/env/install_gpu_venv.sh <venv dir>
#
# The package repo is public: no HF token is needed (one in HF_TOKEN is used if set, never
# printed or logged). python3.10 on the
# PATH (the venv the lock was captured from; ../../harness/env/python.json pins the 3.10.12
# build); torch is pinned to a cu124 build, which is not
# on plain PyPI, so its index is passed explicitly. pip, setuptools and wheel are pinned by
# this script (below), not by gpu-venv.lock: `pip freeze` never lists pip itself, and the
# badas3 snapshot is installed --no-build-isolation against the setuptools/wheel pinned here,
# so nothing pulls an unpinned build backend from PyPI.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LOCK=$HERE/gpu-venv.lock
PKG=nexar-ai/badas-3.0
PKG_REV=3.10.0   # the Hub tag; redump/run.sh and rerender/run.sh pin the same revision

# Rule 2 (clean-room challenge): public installs only at pinned versions. pip itself is
# excluded from `pip freeze` (so it never appears in gpu-venv.lock), and the badas3 snapshot's
# build backend (pyproject.toml [build-system]: setuptools>=68, wheel) is otherwise fetched
# unpinned, at whatever PyPI serves that day, into pip's isolated build environment.
# Pin all three here instead:
PIP_VERSION=26.2.1
SETUPTOOLS_VERSION=84.0.0
WHEEL_VERSION=0.48.0

[ $# -eq 1 ] || { echo "usage: $0 <venv dir>" >&2; exit 2; }
VENV=$1

command -v python3.10 >/dev/null || { echo "python3.10 not found on PATH: install CPython 3.10.12 from the tarball and sha256 pinned in harness/env/python.json (steps in harness/README.md)" >&2; exit 1; }

[ -e "$VENV" ] && { echo "$VENV already exists; remove it or set VENV" >&2; exit 1; }

echo "== venv -> $VENV"
python3.10 -m venv "$VENV"
PY=$VENV/bin/python
PIP=$VENV/bin/pip

echo "== pip install -r ${LOCK#"$HERE"/}"
"$PIP" install --upgrade "pip==$PIP_VERSION" >/dev/null
"$PIP" install "setuptools==$SETUPTOOLS_VERSION" "wheel==$WHEEL_VERSION"
"$PIP" install -r "$LOCK" --extra-index-url https://download.pytorch.org/whl/cu124

echo "== snapshot_download $PKG@$PKG_REV"
SNAP=$("$PY" - "$PKG" "$PKG_REV" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1:]
# HF_TOKEN, if set, is picked up from the environment by huggingface_hub itself; never
# passed on the command line or printed here.
path = snapshot_download(
    repo, revision=rev,
    allow_patterns=["*.py", "*.md", "*.json", "*.toml", "LICENSE"],
)
print(path)
EOF
)

echo "== pip install --no-deps --no-build-isolation $SNAP"
# --no-build-isolation: build against the setuptools/wheel just pinned above, in this venv,
# instead of letting pip fetch pyproject.toml's build-system requires into a fresh, unpinned
# build environment.
"$PIP" install --no-deps --no-build-isolation "$SNAP"

echo "== verify installed version"
EXPECTED_PKG_VERSION=3.10.0
# The distribution version (from pyproject.toml, via importlib.metadata) is the source of
# truth and is gated on. badas3.__version__ is printed as informational only and is NOT
# gated on (-I: the checkout's own badas3/ must not shadow the installed one, nor get a __pycache__).
# The dump itself runs this checkout's badas3 (redump/run.sh puts it on PYTHONPATH first); the installed
# package only has to be importable.
"$PY" -I - "$EXPECTED_PKG_VERSION" <<'EOF'
import sys
from importlib.metadata import version

expected = sys.argv[1]
dist_version = version("badas3")
if dist_version != expected:
    sys.exit(
        f"badas3 distribution version {dist_version!r} != expected {expected!r}"
    )
print(f"   badas3 distribution version: {dist_version}")

try:
    import badas3
    module_version = getattr(badas3, "__version__", None)
except Exception as exc:  # pragma: no cover - import failure is reported, not gated on
    module_version = None
    print(f"   warning: could not import badas3 to read __version__ ({exc})")

if module_version is not None:
    print(f"   badas3.__version__ (informational only): {module_version}")
    if module_version != dist_version:
        print(
            f"   warning: badas3.__version__ ({module_version!r}) differs from the "
            f"distribution version ({dist_version!r})"
        )
EOF

echo "== verify the cuDNN the lock pins is the one torch loads"
# Run the way run.sh runs the GPU python: LD_LIBRARY_PATH is the venv's own nvidia/*/lib. Needs a GPU
# (a conv2d forces the libraries to load); without one the check is skipped, not passed.
NVLIBS=$("$PY" -I -c 'import glob, sysconfig; print(":".join(sorted(glob.glob(sysconfig.get_paths()["purelib"] + "/nvidia/*/lib"))))')
# CUDA_VISIBLE_DEVICES set and empty hides every GPU from torch even when nvidia-smi lists some: skip, as without one
if [ "${CUDA_VISIBLE_DEVICES-unset}" != "" ] && command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
  LD_LIBRARY_PATH=$NVLIBS "$PY" -I "$HERE/check_cudnn.py" --lock "$LOCK" ||
    { echo "cuDNN check failed: torch does not load the cuDNN $LOCK pins" >&2; exit 1; }
  # What a login shell would do to it: informational, not gating. redump/run.sh and rerender/run.sh scrub it.
  if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    echo "   note: this shell has LD_LIBRARY_PATH=$LD_LIBRARY_PATH; launch the runs with 'bash --noprofile --norc -c'"
  fi
else
  echo "   no GPU visible: cuDNN check skipped; redump/run.sh and rerender/run.sh run it before any dump"
fi

echo "== done: $VENV"
