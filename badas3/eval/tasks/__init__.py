"""Task runners: each reads one locally prepared set (badas3.eval.formats), runs the one predictor (badas3.eval.model)
and writes result files in the harness schemas: `tasks.trajectory`, `tasks.ego_pose` (2 s windows, 15 s segments, whole
KITTI drives), `tasks.speed`, `tasks.risk`, `tasks.predict`, and the scenario tasks `tasks.ncap` and `tasks.dca` (their
vendored scorers through `badas3.eval.scorers`).

The helpers here are shared by every task: the set directory under --root, batching, the source profile of the run
(`source_profile`: --profile, or built from --lens-match / --speed-factor) and the benchmark's few-shot protocol
(`calibrate_fewshot`: which windows; the estimator is badas3.calibration.gated_ratio_k).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence, Tuple

from ...calibration import gated_ratio_k, require_pairs, usable
from ...profile import SourceProfile


def resolve_set(root, set_name: str) -> Path:
    """<root>/<set> when it holds the set, else root itself (the set directory given directly)."""
    root = Path(os.path.expanduser(root))
    if (root / set_name / "manifest.parquet").exists() or (root / set_name).is_dir():
        return root / set_name
    return root


def batched(seq: Sequence, n: int):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def calibrate_fewshot(windows: Iterator, head_speed: Callable, sensor_speed: Callable, n: int,
                      on_error: Optional[Callable] = None, fit_partial: bool = True, count: str = "valid",
                      min_pairs: int = 0, key: Optional[Callable] = None) -> Tuple[Optional[float], int, dict]:
    """The few-shot factor from the usable calibration pairs (pred, true) = (head_speed(w), sensor_speed(w)), usable
    when pred > 0.1 m/s and true > 1.0 m/s, with badas3.calibration.gated_ratio_k. The consumed windows are not scored.
    The callables give the quantity the row is scored on: the head and sensor speed at the anchor (speed, trajectory),
    or the travelled distance per second of the row's own zero-shot track and of the true track (tasks.ego_pose).

    count="valid" (trajectory, ego pose): consume `windows` in order until `n` usable pairs are collected. When the
    windows run out first, k is fitted on the pairs there are (fit_partial, the trajectory task) or None (the ego tasks,
    which then keep k = 1; with a `min_pairs` that is met, the fit stands).
    count="windows" (speed v0): consume exactly the first `n` windows and fit the usable ones.

    Returns (k, windows consumed, fit); fit = {rule, rule_version, k, k_hat, se, n, gate_closed, min_effect, windows}
    is what the result files and a saved profile record (windows: `key(w)` of the usable ones, when `key` is given).
    `min_pairs`: fewer usable pairs is a ValueError (0, the benchmark protocol: fit what there is; `profile fit`:
    badas3.calibration.MIN_PAIRS). `on_error(w, exc)` records a window whose head speed fails and moves on
    (count="valid"); without it the error propagates."""
    pairs, used, keys = [], 0, []
    for w in windows if n > 0 else ():
        used += 1
        try:
            p = head_speed(w)
        except Exception as e:  # noqa: BLE001
            if on_error is None or count == "windows":
                raise
            on_error(w, e)
            continue
        g = sensor_speed(w)
        if usable(p, g):
            pairs.append((p, g))
            keys.append(key(w) if key else None)
        if (used if count == "windows" else len(pairs)) >= n:
            break
    require_pairs(len(pairs), min_pairs)
    fit = gated_ratio_k([p for p, _ in pairs], [g for _, g in pairs])
    if count != "windows" and len(pairs) < n and not fit_partial and not min_pairs:
        fit["k"] = None
    if key:
        fit["windows"] = keys
    return fit["k"], used, fit


def fewshot_record(k: float, fit: dict, pairs: str = "speed") -> dict:
    """The `fewshot` entry of a fitted few-shot result's `_run` / config: the fit as applied ({rule, rule_version, k,
    k_hat, se, n, gate_closed, min_effect, pairs[, windows]}; pairs = speed | distance). A fit that returned no k (too
    few usable windows, the ego tasks) is recorded with the k = 1 the row then ran with."""
    return {**fit, "k": float(k), "pairs": pairs}


def fewshot_note(fit: dict) -> str:
    """One line for the run log: the rule and, for a fit, k_hat, its standard error, n and the gate."""
    if fit.get("se") is None:
        return fit["rule"] + (f", n {fit['n']}" if "n" in fit else "")
    return (f"{fit['rule']}: k_hat {fit['k_hat']:.3f}, se {fit['se']:.3f}, n {fit['n']}, "
            f"gate {'closed' if fit['gate_closed'] else 'open'}")


# ============================================================================ the source profile of a run
def source_profile(cfg, set_dir=None, native: bool = False) -> SourceProfile:
    """The profile a run works with. --profile: loaded, validated, checked against the model revision and, for a prepared
    window set (`set_dir`), against the presentation `prepare` applied to it. Else the one the flags describe: for a
    window set the presentation its prepare_report.json records; for a task that reads native frames (`native`: the
    sequence sets) --lens-match, the set's built-in camera at that target; --speed-factor enters in `fewshot_factor`."""
    applied = prepared_profile(set_dir) if set_dir is not None else None
    if not getattr(cfg, "profile", None):
        return applied or SourceProfile.for_set(cfg.set_name, getattr(cfg, "lens_match", None) if native else None)
    prof = SourceProfile.load(cfg.profile, model_revision=cfg.revision)
    canvas = lambda p: (p.get("sx", 1.0), p.get("sy", 1.0))
    if applied is not None and canvas(applied.presentation) != canvas(prof.presentation):
        raise ValueError(f"{set_dir} was prepared with presentation {applied.presentation}, the profile {cfg.profile} says "
                         f"{prof.presentation}: prepare the set with this profile (prepare --profile)")
    return prof


def prepared_profile(set_dir) -> Optional[SourceProfile]:
    """The camera and presentation `prepare` recorded for a window set (prepare_report.json, `notes.profile`; written for
    every set prepared with clips). None for a directory without a report, or a poses-only one. A clip set whose report
    records no profile was prepared by a release before the source profile: ValueError, prepare it again."""
    import json
    rep = Path(set_dir) / "prepare_report.json"
    if not rep.is_file():
        return None
    d = json.loads(rep.read_text())
    notes = d.get("notes") or {}
    if "profile" in notes:
        return SourceProfile.from_dict(notes["profile"])
    if d.get("poses_only"):
        return None
    raise ValueError(f"{rep} records no presentation (notes.profile): the set was prepared by an earlier badas3; "
                     f"prepare it again (python -m badas3.eval prepare)")


def fewshot_factor(cfg, prof: SourceProfile, output: str, fit: Optional[Callable], pairs: str = "speed") -> Tuple[float, int]:
    """(k, windows consumed) of a few-shot row, and `prof.calibration[output]` set to the record of what was applied.
    The one place a factor is chosen: the profile's own (--profile: reused, nothing is fitted, no window is consumed),
    --speed-factor (fixed: `SourceProfile.with_fixed`), or `fit()` -> (k, windows consumed, fit), the benchmark protocol
    (also what `profile fit` runs). `fit` None: the task has no fit of its own and needs one of the first two."""
    used = 0
    if getattr(cfg, "profile", None) and not cfg.fit_only:
        if output not in prof.calibration:
            raise ValueError(f"the profile {cfg.profile} holds no '{output}' factor (it has: {sorted(prof.calibration) or 'none'}); "
                             f"fit it (python -m badas3.eval profile fit --outputs {output}) or run without --speed-source fewshot")
    elif getattr(cfg, "speed_factor", None) is not None and not cfg.fit_only:
        prof.with_fixed(cfg.speed_factor, (output,))
    elif fit is None:
        raise ValueError(f"--task {cfg.task} --speed-source fewshot fits no factor of its own: give --speed-factor K, or "
                         f"--profile with a '{output}' factor")
    else:
        k, used, rec = fit()
        prof.calibration[output] = fewshot_record(1.0 if k is None else k, rec, pairs)
    return float(prof.calibration[output]["k"]), used


__all__ = ["resolve_set", "batched", "gated_ratio_k", "calibrate_fewshot", "fewshot_record", "fewshot_note",
           "source_profile", "fewshot_factor", "prepared_profile"]
