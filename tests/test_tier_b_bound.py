"""Checks the README tier-B bound (README.md or recut/README.md) against the shipped recut/measured/*.measure.json.

    python -m pytest tests/test_tier_b_bound.py

The README says the shipped predictions on rebuilt ground truth differ from the shipped scores by under 1e-15 m on the AV2,
nuScenes and Waymo sets and under 3e-8 m on the two PhysicalAI sets. This reads the max |tier_b_effect.cell_mean_diff| per set
and fails if a measure file breaks its bound or the README text drifts. Standard library only.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ARM = Path(__file__).resolve().parents[1] / "benchmarks" / "future_trajectory"
MEASURED = ARM / "recut" / "measured"
BOUNDS = {"av2-sensor": 1e-15, "av2-tbv": 1e-15, "nuscenes": 1e-15, "waymo": 1e-15,
          "gold-eval-644": 3e-8, "chunk99-eval-100": 3e-8}


def max_effect(name: str) -> float:
    d = json.loads((MEASURED / f"{name}.measure.json").read_text())
    return max(abs(v) for g in d["diagnostics"] for v in g["tier_b_effect"]["cell_mean_diff"].values())


need_measured = unittest.skipUnless(MEASURED.is_dir(), "recut/measured/ is not in this checkout yet")


@need_measured
class TierBBound(unittest.TestCase):
    def test_per_set_bound(self):
        present = sorted(p.name.removesuffix(".measure.json") for p in MEASURED.glob("*.measure.json"))
        self.assertTrue(set(present) <= set(BOUNDS), present)   # a release without some datasets ships only the others' measurements
        for name in present:
            with self.subTest(set=name):
                self.assertLess(max_effect(name), BOUNDS[name])

    def test_readme_states_the_bounds(self):
        text = "".join(p.read_text() for p in (ARM / "README.md", ARM / "recut" / "README.md") if p.is_file())   # level 3 prose lives in either
        self.assertIn("under 1e-15 m on the AV2, nuScenes and Waymo sets and under 3e-8 m on the two PhysicalAI sets", text)
        self.assertNotIn("under 1e-8 m on every set", text)

