"""Euro NCAP CAFC v1.2 colour bands: what a cell's result is (#378, deciding #370).

A cell's result is not avoided/not-avoided. It is a **colour band**, and the
colour carries a sub-score that is summed over the cells of a family and
normalised by the family's cell count (`cafc_v12.txt:2479-2538`). A row that
reads ``120/256`` is the **Green count and nothing else**: every partial
mitigation the bench has ever achieved was scored identically to not braking.

Section 5.2 (`cafc_v12.txt:2100-2130`) maps each family to one of four criteria:

======================  ===========================================
criterion               families
======================  ===========================================
``Vrel_impact``         CCRs CCRm CCRb CMRs CMRb, CPLA(AEB) CBLA(AEB),
                        CPNA CPFA CPNCO CBNA CBFA CBNAO   -> Figure 5-1
``Vreduction``          CCFhos CCFhol                      -> Figure 5-2
``Vimpact``             CCFtap CMFtap CCCscp CMCscp, CPTA CBTA
                        -> binary, Green at 0 and Red above it
``FCW_TTC``             CPLA(FCW) CBLA(FCW) -> Green at >= 1.7 s
======================  ===========================================

**Only Figure 5-1 has any cells today.** All thirteen families in the current
population take ``Vrel_impact``; every family on the other three criteria is one
of #372's four zero clusters, or an FCW-only variant #363 dropped. The other
three tables are here because they are cheap and because #367's junction build
lands cells on two of them.

Provenance: the bands are printed **only as figures** -- no prose, no table.
``docs/protocol/cafc_v12/extract_bands.py`` reads them off the figures' vector
fill rects and writes ``ncap_colour_bands.csv``; the tables below are that CSV,
and ``test_ncap_bands.py`` asserts they still agree with it. The one worked
prose example the protocol prints -- the 60 km/h CMRs impact-speed tolerance
table at `cafc_v12.txt:1900` -- reproduces the 60 km/h row exactly.

**The low-speed rows are not a truncation of the high-speed ones.** Below
50 km/h the figure drops the *high-value* bands, so the same absolute impact
speed is scored harder at a lower test speed: 5 km/h of relative impact speed is
Yellow (0.75) at 50 km/h and above, Orange (0.50) at 40, and Brown (0.25) at 30.
At 10 and 20 km/h there is no partial credit at all -- Green or Red. A large
part of our own population sits in exactly those rows.
"""
from __future__ import annotations

SUBSCORES = {"Green": 1.00, "Yellow": 0.75, "Orange": 0.50, "Brown": 0.25, "Red": 0.00}

# Figure 5-1, by VUT test speed. Each entry is (band, lo_kph, hi_kph) with lo
# exclusive and hi inclusive, except Green, which is the single point 0.
# The top row is "">= 80 km/h"": every test speed at or above 80 reads it.
VREL_IMPACT_BANDS: dict[int, tuple[tuple[str, float, float], ...]] = {
    80: (("Green", 0.0, 0.0), ("Yellow", 0.0, 10.0), ("Orange", 10.0, 20.0),
         ("Brown", 20.0, 30.0), ("Red", 30.0, float("inf"))),
    70: (("Green", 0.0, 0.0), ("Yellow", 0.0, 10.0), ("Orange", 10.0, 20.0),
         ("Brown", 20.0, 30.0), ("Red", 30.0, float("inf"))),
    60: (("Green", 0.0, 0.0), ("Yellow", 0.0, 10.0), ("Orange", 10.0, 20.0),
         ("Brown", 20.0, 30.0), ("Red", 30.0, float("inf"))),
    50: (("Green", 0.0, 0.0), ("Yellow", 0.0, 10.0), ("Orange", 10.0, 20.0),
         ("Brown", 20.0, 30.0), ("Red", 30.0, float("inf"))),
    40: (("Green", 0.0, 0.0), ("Orange", 0.0, 10.0), ("Brown", 10.0, 20.0),
         ("Red", 20.0, float("inf"))),
    30: (("Green", 0.0, 0.0), ("Brown", 0.0, 10.0), ("Red", 10.0, float("inf"))),
    20: (("Green", 0.0, 0.0), ("Red", 0.0, float("inf"))),
    10: (("Green", 0.0, 0.0), ("Red", 0.0, float("inf"))),
}

# Figure 5-2, speed reduction, Car-to-Car Front only. Note the shape: too much
# reduction is Red again (`cafc_v12.txt:2159`), so over-braking is penalised
# like under-braking. No cells today (#372's zero cluster).
VREDUCTION_BANDS: dict[int, tuple[tuple[str, float, float], ...]] = {
    speed: (("Red", 0.0, 10.0), ("Orange", 10.0, 20.0), ("Green", 20.0, 35.0),
            ("Red", 35.0, float("inf")))
    for speed in (80, 70, 60, 50, 40)
}
VREDUCTION_BANDS[30] = (("Red", 0.0, 10.0), ("Orange", 10.0, 20.0),
                        ("Green", 20.0, float("inf")))

FCW_TTC_GREEN_S = 1.7          # `cafc_v12.txt:2181`: Green at >= 1.7 s, else Red

# Which criterion each family is scored on (s5.2). Keyed by the scenario names
# this bench uses, which drop the day/night and fs/ns suffixes the protocol's
# grid carries -- the criterion does not vary across them.
CRITERION = {
    "CCRs": "Vrel_impact", "CCRm": "Vrel_impact", "CCRb": "Vrel_impact",
    "CMRs": "Vrel_impact", "CMRb": "Vrel_impact",
    "CPLA": "Vrel_impact", "CBLA": "Vrel_impact",
    "CPNA": "Vrel_impact", "CPFA": "Vrel_impact", "CPNCO": "Vrel_impact",
    "CBNA": "Vrel_impact", "CBFA": "Vrel_impact", "CBNAO": "Vrel_impact",
    "CCFhos": "Vreduction", "CCFhol": "Vreduction",
    "CCFtap": "Vimpact", "CMFtap": "Vimpact",
    "CCCscp": "Vimpact", "CMCscp": "Vimpact",
    "CPTA": "Vimpact", "CBTA": "Vimpact",
}

# "For CPNA, CPFA, CPNCO, CBNA, CBFA, CBNAO, the velocity component of the
# target is always 0 km/h" (`cafc_v12.txt:2113`). The scorer measures the
# component rather than assuming it, and asserts it against this set: a
# crossing target whose measured component is not ~0 means the geometry, not
# the arithmetic, has moved.
ZERO_TARGET_COMPONENT = frozenset({"CPNA", "CPFA", "CPNCO", "CBNA", "CBFA", "CBNAO"})


def band_row(vut_speed_kph: float, table: dict) -> tuple[tuple[str, float, float], ...]:
    """The figure row a test speed reads.

    At or above 80 km/h the top row applies (it is printed "">= 80 km/h""); our
    own population runs to 130. A speed the figure does not print -- 15 and
    25 km/h exist in the CAFC grid, in families we hold no cells of -- raises
    rather than borrowing a neighbouring row, because which way to round is a
    protocol question nobody has answered.
    """
    v = float(vut_speed_kph)
    if v >= 80:
        return table[80]
    key = int(round(v))
    if key not in table or abs(v - key) > 1e-6:
        raise ValueError(
            f"VUT speed {vut_speed_kph} km/h has no row in this figure "
            f"(printed rows: {sorted(table)}); the protocol does not say which "
            f"row an unprinted speed reads")
    return table[key]


# Band edges are printed in whole km/h and several families are *scripted* to
# close at exactly one of them: CCRm runs a 20 km/h target at VUT 30/40/50, so
# an unbraked impact closes at exactly 10.0, 20.0 and 30.0 km/h -- the upper
# edge of Brown in each of those rows. Measured off a finite-differenced trace
# those come out 3e-5 km/h under the edge, and the opposite rounding would flip
# 15 of our 256 cells from Brown to Red on floating-point noise alone. So a
# value this close to an edge is treated as being *on* it, which is also the
# side the protocol's own "<=" puts it (`cafc_v12.txt:1900`).
BAND_EDGE_SNAP_KPH = 0.01


def band_for_vrel(vrel_kph: float, vut_speed_kph: float) -> str:
    """Figure 5-1 colour for a relative impact speed at a test speed.

    Green is the single point 0: anything above it, however small, is the next
    band up -- except within ``BAND_EDGE_SNAP_KPH``, where a value is taken to
    be on the edge it is sitting on rather than a hair past it. A negative
    relative impact speed (the ego slower than the target it is struck by,
    which the bench can produce on a braking-target cell) is Green -- there is
    no contact energy to band.
    """
    if vrel_kph <= BAND_EDGE_SNAP_KPH:
        return "Green"
    for band, lo, hi in band_row(vut_speed_kph, VREL_IMPACT_BANDS):
        if band == "Green":
            continue
        if lo < vrel_kph <= hi + BAND_EDGE_SNAP_KPH:
            return band
    return "Red"


def band_for_vreduction(reduction_kph: float, vut_speed_kph: float) -> str:
    """Figure 5-2 colour for a speed reduction (Car-to-Car Front)."""
    for band, lo, hi in band_row(vut_speed_kph, VREDUCTION_BANDS):
        below = (reduction_kph >= lo) if lo == 0.0 else (reduction_kph > lo)
        if below and reduction_kph <= hi:
            return band
    return "Red"


def band_for_vimpact(vimpact_kph: float) -> str:
    """The binary table: Green at 0, Red above it (turning and crossing)."""
    return "Green" if vimpact_kph <= 0.0 else "Red"


def band_for_fcw_ttc(ttc_s: float) -> str:
    return "Green" if ttc_s >= FCW_TTC_GREEN_S else "Red"


def subscore(band: str) -> float:
    return SUBSCORES[band]
