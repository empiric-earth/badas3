"""badas — Trajectory prediction and closed-loop driving stack.

Top-level package. The three user-facing pipelines (training, evaluation,
closed_loop) build on a shared `core` module containing data, models,
configs, and metrics.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path

# During Phase 2 migration we re-export the legacy implementations from
# `backbones.py`, `stage2/`, and `stage3/` at the repo root. Make those
# importable when `badas` is imported. Goes away in Phase 6 once everything
# is properly under `src/badas_autonomy/`.
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

__version__ = "0.1.0"
