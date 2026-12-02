"""BADAS-3.0 evaluation: prepare the benchmark sets from their official sources, score a model, assemble the golden file.

    python -m badas3.eval prepare <adapter> --set S --raw RAW --out OUT # official source -> V3 windows (datasets/)
    python -m badas3.eval run --set S --root OUT --task trajectory ... # score BADAS-3.0
    python -m badas3.eval golden --results DIR --out golden.json       # results -> golden.json

The window format, metrics and result schemas are ports of the harness that produced the published results, so result
files written here are consumed by the same golden builder. See docs/EVALUATION.md.
"""
from .formats import (V3Manifest, V3Window, Window, ClipWindows, WindowWriter, N_PAST, N_FUTURE, DT,
                      CLIP_FRAMES, CLIP_FPS, IMAGE_SIZE)
from .metrics import compute_metrics, window_error, align, aggregate, HORIZON_S, KittiDevkitScorer
from .custom import evaluate

__all__ = ["evaluate", "V3Manifest", "V3Window", "Window", "ClipWindows", "WindowWriter", "compute_metrics", "window_error",
           "align", "aggregate", "HORIZON_S", "KittiDevkitScorer", "N_PAST", "N_FUTURE", "DT", "CLIP_FRAMES",
           "CLIP_FPS", "IMAGE_SIZE"]
