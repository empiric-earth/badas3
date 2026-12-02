"""Join our own cells to the CAFC v1.2 certification grid, and score in points.

Two things live here, both of which the colour-band scorer needs and neither of
which is about colour bands:

1. **Which protocol cell one of ours is.** The grid
   (``docs/protocol/cafc_v12/ncap_certification_grid.csv``, extracted by #365)
   is keyed by family and by whichever parameters vary inside that family. The
   key construction is #372's, which established that all 256 of our cells are
   real CAFC v1.2 cells and all sit in the Standard Range; it is lifted here
   from that ticket's ``sort_ours_vs_grid.py`` so the join is a library function
   with a test rather than a script run once.

2. **What a family's cell is worth.** ``score_standard_pts`` in the CSV is a
   **family total repeated on every row** (#367): the 27 unique values sum to
   exactly 48.00, which is 80% of the 60-point Frontal total. So a cell is worth
   ``family_points / family_standard_cells``, and that ratio varies elevenfold
   across families -- which is why a raw ``n/256`` count misrepresents coverage
   by about a factor of two, and why every number here is in points.

The two headline numbers (#370 decision 3):

``protocol_subscore_normalised``
    the protocol's own formula with a smaller denominator -- only the cells we
    actually hold. Moves when the model improves, not when the catalogue grows.
``protocol_points_absolute``
    the same earned points over the full 48.00 Standard-range total, so the
    catalogue gap stays visible. All-Green on today's population reads 17.41.

Both are always reported; neither is folded into the other.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

# Columns that can distinguish two cells of the same family.
CANDIDATE_DIMS = ("vut_speed_kph", "impact_location_pct", "target_speed_kph",
                  "turn_side", "test_function")
# Families the protocol scores as separate day and night sub-scenarios.
DAY_NIGHT = ("CPLA", "CPNA", "CPFA", "CPNCO")
TOTAL_STANDARD_POINTS = 48.00      # 80% of the 60-point Frontal Collisions total


def load_grid(path: str | Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def key_dims(grid: list[dict]) -> dict[str, set[str]]:
    """Per family, the columns that actually vary -- the cell's identity.

    Speed and impact location are always part of the key even where a family
    happens to hold one value of them, so a family that gains a row upstream
    cannot silently start matching two of our cells to one grid cell.
    """
    rows = defaultdict(list)
    for r in grid:
        rows[r["family"]].append(r)
    out = {}
    for fam, rs in rows.items():
        dims = {c for c in CANDIDATE_DIMS if len({r[c] for r in rs}) > 1}
        dims |= {"vut_speed_kph", "impact_location_pct"}
        out[fam] = dims
    return out


def grid_key(row: dict, dims: dict[str, set[str]]) -> tuple:
    fam = row["family"]
    return (fam,) + tuple(row[c] for c in sorted(dims[fam]))


def our_family(cell: dict) -> str:
    """The grid's family name for one of our cells -- day/night suffixed."""
    fam = cell["scenario"]
    if fam in DAY_NIGHT:
        night = cell.get("params", {}).get("LightingConditions") == "Night"
        return fam + ("night" if night else "day")
    return fam


def _our_target_speed(cell: dict):
    p = cell.get("params", {})
    for k in ("Target_init_speed_kph", "VRU_finalSpeed_kph", "Target_final_speed_kph"):
        if p.get(k) is not None:
            return p[k]
    return None


def our_key(cell: dict, dims: dict[str, set[str]]) -> tuple:
    """The same key, built from one of our ``cells.json`` entries."""
    fam = our_family(cell)
    p = cell["params"]
    out = [fam]
    for c in sorted(dims[fam]):
        if c == "vut_speed_kph":
            out.append(str(int(p["Ego_speed_kph"])))
        elif c == "impact_location_pct":
            # #381: the turning families have no impact-location axis; the
            # grid prints that column blank for them.
            out.append(f"{int(p['ImpactLocation'])}%" if p.get("ImpactLocation") is not None else "")
        elif c == "target_speed_kph":
            t = _our_target_speed(cell)
            out.append("" if t is None else str(int(float(t))))
        elif c == "test_function":
            # The FCW-only variants were dropped from our population (#363), so
            # every cell we hold is the AEB row of its family.
            out.append("AEB")
        else:
            out.append("")
    return tuple(out)


def match_cells(cells: list[dict], grid: list[dict]) -> tuple[dict, list[dict]]:
    """``{crash-twin uuid: grid row}`` for every cell that is a protocol cell,
    plus the list of cells that are not. An unmatched cell is contamination --
    something we built that the protocol does not specify -- and #372 found
    none, so a non-empty second return value is news."""
    dims = key_dims(grid)
    index = {grid_key(r, dims): r for r in grid}
    if len(index) != len(grid):
        raise ValueError("grid keys are not unique; the CSV or the key dims changed")
    matched, unmatched = {}, []
    for c in cells:
        if c.get("twin") != "crash":
            continue                      # one grid cell per pair, not per twin
        row = index.get(our_key(c, dims))
        if row is None:
            unmatched.append(c)
        else:
            matched[c["uuid"]] = row
    return matched, unmatched


def family_totals(grid: list[dict]) -> dict[str, dict]:
    """Per family: its Standard-range points and how many Standard cells share
    them. ``score_standard_pts`` is a family total repeated per row (#367), so
    it is read once and checked for agreement across the family's rows."""
    out: dict[str, dict] = {}
    for r in grid:
        fam = r["family"]
        pts = float(r["score_standard_pts"])
        e = out.setdefault(fam, {"points": pts, "standard_cells": 0})
        if abs(e["points"] - pts) > 1e-9:
            raise ValueError(f"{fam}: score_standard_pts is not constant across "
                             f"the family ({e['points']} vs {pts})")
        if r["range"] == "Standard":
            e["standard_cells"] += 1
    return out


def protocol_score(subscores: dict[str, float], matched: dict[str, dict],
                   grid: list[dict]) -> dict:
    """The two headline numbers, from one sub-score per held crash twin.

    ``subscores`` maps the crash twin's uuid to its colour's sub-score
    (1.00 Green .. 0.00 Red). Cells we do not hold contribute nothing to the
    numerator and nothing to the held denominator -- they are a catalogue gap,
    visible in the absolute number and deliberately invisible in the normalised
    one.
    """
    fams = family_totals(grid)
    earned = defaultdict(float)
    held = defaultdict(int)
    # #382: several of our cells may sit on ONE grid cell -- Vector runs each
    # crossing cell from the nearside and the farside, and the protocol's grid
    # cell is the speed pair. A grid cell counts once and takes the mean of its
    # variants, so points held cannot exceed the family's total.
    by_row = defaultdict(list)
    dims = key_dims(grid)
    for uuid, row in matched.items():
        if row["range"] != "Standard":
            continue          # Extended cells are not scored here (#366/#372)
        by_row[grid_key(row, dims)].append((uuid, row))
    for key, ours in by_row.items():
        fam = ours[0][1]["family"]
        held[fam] += 1
        earned[fam] += sum(float(subscores.get(u, 0.0)) for u, _ in ours) / len(ours)

    points_earned = 0.0
    points_available = 0.0
    per_family = {}
    for fam, n_held in held.items():
        pts, n_std = fams[fam]["points"], fams[fam]["standard_cells"]
        fam_earned = pts * earned[fam] / n_std
        fam_available = pts * n_held / n_std
        points_earned += fam_earned
        points_available += fam_available
        per_family[fam] = {
            "cells_held": n_held, "cells_standard": n_std,
            "family_points": pts,
            "points_available": fam_available, "points_earned": fam_earned,
            "mean_subscore": earned[fam] / n_held if n_held else None,
        }
    return {
        "protocol_points_earned": points_earned,
        "protocol_points_available_held": points_available,
        "protocol_points_total_standard": TOTAL_STANDARD_POINTS,
        "protocol_subscore_normalised": (points_earned / points_available
                                         if points_available else None),
        "protocol_points_absolute": points_earned / TOTAL_STANDARD_POINTS,
        "cells_held": sum(held.values()),
        "by_family": per_family,
    }


def load_cells(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())
