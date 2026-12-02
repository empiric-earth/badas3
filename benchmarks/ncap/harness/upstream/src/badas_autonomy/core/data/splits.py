"""Split-policy authority.

WHY THIS FILE EXISTS: in the V/S/T/U-series, training launchers silently
defaulted `--val-uuids-file=None`. The dataset then fell back to a random
5% UUID split, which put 92 of 100 chunk-99 UUIDs INTO TRAINING. Every
chunk-99 benchmark we reported was leaked.

The fix is structural: declare the split explicitly, every time. There is
no default. Pass an explicit `SplitPolicy(...)` or the constructor refuses
to instantiate. Pipelines (training/eval/closed_loop) all consult this
authority — never inline the random split themselves.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SplitPolicy:
    """Explicit train/val split. Either by UUID file or by random fraction.

    Examples
    --------
    >>> SplitPolicy(name="chunk99_holdout",
    ...             val_uuid_file=Path("dataset/hf_upload/alpamayo_chunk99_uuids_in_our_manifest.json"),
    ...             val_frac=None, seed=0)
    >>> SplitPolicy(name="random5pct", val_uuid_file=None, val_frac=0.05, seed=0)
    """
    name: str
    val_uuid_file: Path | None
    val_frac: float | None
    seed: int

    def __post_init__(self):
        if (self.val_uuid_file is None) == (self.val_frac is None):
            raise ValueError(
                f"SplitPolicy '{self.name}' must declare EXACTLY ONE of "
                "val_uuid_file or val_frac — got "
                f"val_uuid_file={self.val_uuid_file!r}, val_frac={self.val_frac!r}"
            )
        if self.val_frac is not None and not (0 < self.val_frac < 1):
            raise ValueError(f"val_frac must be in (0, 1), got {self.val_frac}")


def apply_split(
    uuids: list[str],
    policy: SplitPolicy,
    split: str,
) -> np.ndarray:
    """Return a boolean mask over `uuids` selecting rows for the requested split.

    Parameters
    ----------
    uuids   : list[str] — per-row UUIDs from a manifest
    policy  : SplitPolicy
    split   : "train" | "val" | "all"
    """
    if split == "all":
        return np.ones(len(uuids), dtype=bool)

    if policy.val_uuid_file is not None:
        with open(policy.val_uuid_file) as f:
            val_set = set(json.load(f))
    else:
        unique = sorted(set(uuids))
        rng = np.random.default_rng(policy.seed)
        rng.shuffle(unique)
        n_val = max(1, int(round(policy.val_frac * len(unique))))
        val_set = set(unique[:n_val])

    in_val = np.fromiter((u in val_set for u in uuids), dtype=bool, count=len(uuids))
    if split == "val":
        return in_val
    if split == "train":
        return ~in_val
    raise ValueError(f"split must be train|val|all, got {split!r}")
