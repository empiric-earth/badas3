"""The pilot risky-scenario crash bench (#192; spec in #183 + #189).

Open-loop crash/no-crash scoring over Nexar `collision_front` EVENT clips: the
recorded world is replayed non-reactively and a planned trajectory is scored
by whether its ego box touches a recorded agent box inside a 4 s horizon.

Layout:

- `tier3`    — parse the reconstruction's `tier3_export_smoothed.json` and
               freeze a scoring window in the planning frame.
- `check`    — the a'-lite check itself (shapely boxes, escape flag, min
               distance) plus the full-brake control.
- `roster`   — pick one frozen window per candidate clip from the outcome
               labels.
- `selftest` — the GT-must-crash gate the whole route depends on.

`check` and `selftest` need shapely (`pip install -e '.[crash]'`); `roster` and
`tier3` need only numpy and pandas. A submodule whose optional dependency is
absent is skipped with a warning rather than breaking the others — the same
tolerance `benches/__init__.py` gives the bench registry, so the roster can be
built on a machine that cannot do geometry.
"""
import importlib
import warnings

_SUBMODULES = ["tier3", "roster", "check", "selftest"]

__all__ = list(_SUBMODULES)

for _name in _SUBMODULES:
    try:
        globals()[_name] = importlib.import_module(f"{__name__}.{_name}")
    except ImportError as e:
        warnings.warn(
            f"crash submodule '{_name}' not available (missing dependency): {e}",
            stacklevel=2,
        )
