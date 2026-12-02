"""Open-loop evaluation.

A `Bench` runs a `Model` over a benchmark dataset and emits metrics + per-clip
records for later analysis (paired-bootstrap CI, stratification by maneuver
type, etc.). Phase 2 ports `stage3/bench_*.py` here.

`Bench`, `Evaluation` and the bench registry are resolved on first attribute
access rather than at import time. Reaching them pulls in torch and the model
registry; the pure-geometry submodules (`crash`, `benches.vru`) deliberately do
not, so they stay importable on a machine with numpy and shapely and nothing
else — the same property `benches/__init__.py` protects for the bench registry.
"""
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:                                    # pragma: no cover
    from badas_autonomy.evaluation.protocols import Bench
    from badas_autonomy.evaluation.evaluation import Evaluation

_LAZY = {
    "Bench": ("badas_autonomy.evaluation.protocols", "Bench"),
    "Evaluation": ("badas_autonomy.evaluation.evaluation", "Evaluation"),
    "benches": ("badas_autonomy.evaluation.benches", None),
}

__all__ = ["Bench", "Evaluation", "benches"]


def __getattr__(name: str):
    try:
        module, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}") from None
    obj = import_module(module)
    if attr is not None:
        obj = getattr(obj, attr)
    globals()[name] = obj
    return obj


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
