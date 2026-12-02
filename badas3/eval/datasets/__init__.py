"""Dataset adapters: one per upstream dataset, registered by name (see base.py for the contract)."""
from __future__ import annotations

import importlib
from typing import Dict, Tuple

from .base import Adapter, NotIncluded, PrepareReport, WindowAdapter, ids_file  # noqa: F401

REGISTRY: Dict[str, Tuple[str, str]] = {   # name -> (module, class); imported on use
    "av2":             ("badas3.eval.datasets.av2", "AV2"),
    "nuscenes":        ("badas3.eval.datasets.nuscenes", "NuScenes"),
    "waymo":           ("badas3.eval.datasets.waymo", "Waymo"),
    "physicalai":      ("badas3.eval.datasets.physicalai", "PhysicalAI"),
    "kitti":           ("badas3.eval.datasets.kitti", "KITTI"),
    "ncap":            ("badas3.eval.datasets.ncap", "NCAP"),
    "dca":             ("badas3.eval.datasets.dca", "DCA"),
    "nexar_collision": ("badas3.eval.datasets.nexar_collision", "NexarCollision"),
    "dad":             ("badas3.eval.datasets.dad", "DAD"),
    "dota":            ("badas3.eval.datasets.dota", "DoTA"),
    "dada":            ("badas3.eval.datasets.dada", "DADA"),
    "video":           ("badas3.eval.datasets.video", "VideoAdapter"),     # your own files, not a published set
}


def get_adapter(name: str) -> Adapter:
    """A registered adapter by name, or your own as `module:Class` (importable from the current directory or
    PYTHONPATH), so a dataset of your own needs no change to the package."""
    if ":" in name:
        module, cls = name.split(":", 1)
    elif name in REGISTRY:
        module, cls = REGISTRY[name]
    else:
        raise KeyError(f"unknown dataset adapter {name!r}; available: {', '.join(sorted(REGISTRY))}, or module:Class")
    return getattr(importlib.import_module(module), cls)()


def adapter_for_set(set_name: str) -> Adapter:
    """The adapter that holds a set (e.g. av2-tbv -> av2)."""
    for name in sorted(REGISTRY):
        a = get_adapter(name)
        if set_name in a.sets:
            return a
    raise KeyError(f"no adapter holds set {set_name!r}")
