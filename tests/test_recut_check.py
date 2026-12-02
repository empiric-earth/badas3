"""Self-test for recut_check.py: a synthetic av2-sensor re-cut that passes, and one miss per tier that must exit 1.

    TRAJ_HF_SNAPSHOT=<snapshot> python -m pytest tests/test_recut_check.py

golden.json is not in this repo: it is read from the HF snapshot TRAJ_HF_SNAPSHOT names (or the file TRAJ_GOLDEN
names), and the tests that need it skip without one. The tests that read recut/measured/ skip until that folder is in
the checkout.

Builds <tmp>/{out,shipped,rerun}: out/<set>/prepare_report.json (what `python -m badas3.eval prepare` writes and recut_check.py
reads) and out/<set>/compare.json, shipped and re-run ledgers for the four K-way rows, with numbers inside golden.json `recut`'s
tolerances (checked against the operator mirror's golden.json at v1.26-cvpr). Each case then breaks one thing. Standard library plus numpy and pyarrow.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import shutil
import sys
import tempfile
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / "benchmarks" / "future_trajectory"
sys.path.insert(0, str(ARM / "harness"))
import recut_check as rc  # noqa: E402


def _golden() -> Path | None:
    for p in (os.environ.get("TRAJ_GOLDEN"), os.environ.get("TRAJ_HF_SNAPSHOT") and f"{os.environ['TRAJ_HF_SNAPSHOT']}/golden.json"):
        if p and Path(p).is_file():
            return Path(p)
    return None


GOLDEN = _golden()
MEASURED_DIR = ARM / "recut" / "measured"
_main = rc.main


def _main_with_golden() -> int:
    """recut_check.main reads golden.json from --golden or --hf; the tests give the snapshot's unless they pass their own."""
    if "--golden" not in sys.argv and "--hf" not in sys.argv:
        sys.argv = [*sys.argv, "--golden", str(GOLDEN)]
    return _main()


rc.main = _main_with_golden
need_golden = unittest.skipUnless(GOLDEN, "no golden.json: set TRAJ_HF_SNAPSHOT to an HF snapshot")
need_measured = unittest.skipUnless(MEASURED_DIR.is_dir(), "recut/measured/ is not in this checkout yet")

SET, N = "av2-sensor", 20
PIN = {"pinned": True, "matches_pin": True}
METRICS = rc.GATED + rc.TOP1


def write_jsonl(p: Path, recs: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))


def build(tmp: Path, *, ta_exact=True, pos=4e-14, psnr=40.0, clips=N, shift=0.0005, rerun_windows=N, top1_shift=0.0) -> dict:
    out, ship, rerun = tmp / "out", tmp / "shipped", tmp / "rerun"
    d = out / SET
    d.mkdir(parents=True, exist_ok=True)
    (d / rc.REPORT).write_text(json.dumps({
        "tier_a": {"exact": ta_exact, "n_shipped": N, "n_rebuilt": N, "missing": [], "extra": [], "t0_mismatch": [],
                   "frame_ids_mismatch": [], "failed": []},
        "tier_b": {"pos_max_abs_m": pos, "quat_max_abs": 4e-16, "n_bit_identical": 3, "n": N},
        "tier_c_bytes": {"n_sha256_equal": 0, "n": N}, "encoder": PIN, "manifest": {"sha256": "x"}}))
    cl = [{"clip": f"c{i}.mp4", "frames": 16, "frames_identical": 16 if i else 8, "psnr_min": None if i else psnr,
           "max_abs_diff": 0, "mean_abs_diff": 0.0} for i in range(clips)]
    (d / "compare.json").write_text(json.dumps({"set": SET, "decoder_pin": PIN, "clips": cl}))
    for row, fam in rc.FAMILY.items():
        old = [{"uuid": f"u{i}", "window_idx": 0, **{m: 1.0 + i * 0.01 for m in METRICS}, "base_pick_differs": 0} for i in range(N)]
        new = [{**r, **{m: r[m] + (shift if r["uuid"] == "u0" else 0.0) * N for m in rc.GATED}, **{m: r[m] + (top1_shift if r["uuid"] == "u0" else 0.0) * N for m in rc.TOP1}} for r in old[:rerun_windows]]
        write_jsonl(ship / "results" / "local" / f"{fam}_{SET}.jsonl", old)
        write_jsonl(rerun / "results_local" / f"{fam}_{SET}.jsonl", new)
    return {"out": out, "ship": ship, "rerun": rerun}


def run(p: dict, *extra: str) -> tuple[int, str]:
    gpu = () if "--gpu" in extra else ("--gpu", "NVIDIA B200")   # the machine of record of the lens-matched sets: the exact gate
    argv = ["recut_check.py", str(p["out"]), "--shipped", str(p["ship"]), "--rerun", str(p["rerun"]), "--sets", SET, *gpu, *extra]
    buf = io.StringIO()
    old, sys.argv = sys.argv, argv
    try:
        with contextlib.redirect_stdout(buf):
            code = rc.main()
    finally:
        sys.argv = old
    return code, buf.getvalue()


@need_golden
class RecutCheck(unittest.TestCase):
    def case(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            return run(build(Path(t), **kw), *kw.pop("extra", ()))

    def test_pass(self):
        code, out = self.case()
        self.assertEqual(code, 0, out)
        self.assertIn("PASS: 1 sets, 4 tier checks, 0 failed", out)

    def test_tier_a_not_exact(self):
        code, out = self.case(ta_exact=False)
        self.assertEqual(code, 1)
        self.assertIn("A  FAIL", out)

    def test_tier_b_over_epsilon(self):
        code, out = self.case(pos=2e-12)
        self.assertEqual(code, 1)
        self.assertIn("B  FAIL", out)

    def test_tier_c_psnr_under_floor(self):
        floor = rc.load(GOLDEN)["recut"]["tier_c"]["psnr_floor_db"][SET]   # av2-sensor: 33 dB from v1.22-cvpr on (31 dB before)
        code, out = self.case(psnr=floor - 0.5)
        self.assertEqual(code, 1)
        self.assertIn(f"under the {floor:g} dB floor", out)
        code, out = self.case(psnr=floor + 0.5)
        self.assertEqual(code, 0, out)

    def test_tier_c_partial_compare(self):
        code, out = self.case(clips=N - 1)
        self.assertEqual(code, 1)
        self.assertIn(f"compared {N - 1} of {N} clips", out)

    def test_tier_d_over_delta(self):
        delta = max(rc.load(GOLDEN)["recut"]["tier_d"]["delta_m"][SET].values())   # av2-sensor: 0.05 m, the floor, from v1.22-cvpr on
        code, out = self.case(shift=delta + 0.01)  # u0 moves N x that, so every gated cell mean moves 1 cm past the delta
        self.assertEqual(code, 1)
        self.assertIn("D  FAIL", out)
        code, out = self.case(shift=delta - 0.01)
        self.assertEqual(code, 0, out)

    def test_tier_d_top1_over_delta(self):
        delta = rc.load(GOLDEN)["recut"]["tier_d_top1"]["delta_m"][SET][rc.ROWS["head"]]   # av2-sensor camera v0: 0.1 m, the top-1 floor, from v1.22-cvpr on
        code, out = self.case(top1_shift=delta - 0.01)
        self.assertEqual(code, 0, out)
        code, out = self.case(top1_shift=delta + 0.01)  # u0 moves N x that, so the ade1 cell mean moves 1 cm past the delta
        self.assertEqual(code, 1)
        self.assertIn(f"FAIL    {rc.ROWS['head']}{rc.TOP1_TAG}", out)
        self.assertIn("ade1_6.4s cell mean moved", out)

    def test_tier_d_missing_window(self):
        code, out = self.case(rerun_windows=N - 1)
        self.assertEqual(code, 1)
        self.assertIn("windows differ", out)

    def test_pending_delta(self):
        g = rc.load(GOLDEN)
        g["recut"]["tier_d"]["delta_m"][SET][rc.ROWS["head"]] = None
        with tempfile.TemporaryDirectory() as t:
            gp = Path(t) / "golden.json"
            gp.write_text(json.dumps(g))
            p = build(Path(t))
            code, out = run(p, "--golden", str(gp))
            self.assertEqual(code, 1)
            self.assertIn("PENDING", out)
            code, out = run(p, "--golden", str(gp), "--allow-pending")
            self.assertEqual(code, 0, out)

    def test_golden_rule_matches_derive(self):
        """The stored deltas are what the stated rule gives for the stored measurements, every set and row (at v1.22-cvpr the
        floor is 5 cm, so the four lens-matched sets, measured 0, sit exactly on it)."""
        rcb = rc.load(GOLDEN)["recut"]
        d = rcb["tier_d"]
        for s, rows in rcb["measured"].items():
            if "pending" in rows:
                self.assertTrue(all(v is None for v in d["delta_m"][s].values()))
                continue
            for r, top in rows["tier_d_cell_mean_abs_diff_max_m"].items():
                import math
                want = max(d["min_delta_m"], math.ceil(d["headroom"] * top / d["round_up_to_m"] - 1e-6) * d["round_up_to_m"])
                self.assertAlmostEqual(d["delta_m"][s][r], want, places=6, msg=f"{s} {r}")

    # ---- the committed measurements (recut/measured/) pass the stated tolerances, and gold-eval-644's best-match gate
    MEASURED = MEASURED_DIR

    def measure(self, *extra):
        buf = io.StringIO()
        old, sys.argv = sys.argv, ["recut_check.py", "--measure", *map(str, sorted(self.MEASURED.glob("*.measure.json"))), *extra]
        try:
            with contextlib.redirect_stdout(buf):
                code = rc.main()
        finally:
            sys.argv = old
        return code, buf.getvalue()

    @need_measured
    def test_committed_measurements_pass(self):
        code, out = self.measure("--framematch", str(self.MEASURED / "gold-eval-644.framediag.json"))
        self.assertEqual(code, 0, out)
        self.assertIn("PASS: 6 sets, 24 tier checks, 0 failed, 0 pending", out)

    @need_measured
    def test_top1_gated_next_to_tier_d(self):
        """Every committed measure file also passes its tier_d_top1 delta, as a second '[top-1]' row per K-way row."""
        code, out = self.measure("--framematch", str(self.MEASURED / "gold-eval-644.framediag.json"))
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count(rc.TOP1_TAG + ":"), 24, out)   # 6 sets x 4 rows

    @need_measured
    def test_top1_over_delta_fails(self):
        """A rebuilt ade1 cell mean that moves past the top-1 delta fails tier D although minADE6/minFDE6 are untouched."""
        g = rc.load(GOLDEN)
        row = rc.ROWS["head"]
        m = rc.load(self.MEASURED / "nuscenes.measure.json")
        delta = g["recut"]["tier_d_top1"]["delta_m"]["nuscenes"][row]
        for r in m["tier_d"]:
            if r["row"] == row:
                r["cell_means"]["ade1_6.4s"]["diff"] = delta + 0.001
        with tempfile.TemporaryDirectory() as t:
            mp = Path(t) / "nuscenes.measure.json"
            mp.write_text(json.dumps(m))
            buf, old = io.StringIO(), sys.argv
            sys.argv = ["recut_check.py", "--measure", str(mp), "--tiers", "D"]
            try:
                with contextlib.redirect_stdout(buf):
                    code = rc.main()
            finally:
                sys.argv = old
        self.assertEqual(code, 1, buf.getvalue())
        self.assertIn(f"FAIL    {row}{rc.TOP1_TAG}", buf.getvalue())
        self.assertIn("ade1_6.4s cell mean moved", buf.getvalue())
        self.assertNotIn(f"FAIL    {row}:", buf.getvalue())   # the minADE6/minFDE6 row is unchanged

    @need_measured
    def test_golden_top1_matches_derive(self):
        """--derive on the committed measure files reproduces both blocks of golden.json."""
        g = rc.load(GOLDEN)["recut"]
        buf, old = io.StringIO(), sys.argv
        sys.argv = ["recut_check.py", "--derive", "--measure", *map(str, sorted(self.MEASURED.glob("*.measure.json")))]
        try:
            with contextlib.redirect_stdout(buf):
                self.assertEqual(rc.main(), 0)
        finally:
            sys.argv = old
        got = json.loads(buf.getvalue())
        for key in ("tier_d", "tier_d_top1"):
            for s, rows in g[key]["delta_m"].items():
                for r, want in rows.items():
                    self.assertAlmostEqual(got[key][s][r], want, places=6, msg=f"{key} {s} {r}")

    def derive(self, *args):
        buf, old = io.StringIO(), sys.argv
        sys.argv = ["recut_check.py", *args]
        try:
            with contextlib.redirect_stdout(buf):
                code = rc.main()
        finally:
            sys.argv = old
        return code, buf.getvalue()

    @need_measured
    def test_derive_positional_form(self):
        """The documented `--derive <set>.measure.json ...` form exits 0 and prints the 48 golden.json tier_d and tier_d_top1 deltas."""
        g = rc.load(GOLDEN)["recut"]
        files = [str(p) for p in sorted(self.MEASURED.glob("*.measure.json"))]
        code, out = self.derive("--derive", *files)
        self.assertEqual(code, 0, out)
        got, n = json.loads(out), 0
        for key in ("tier_d", "tier_d_top1"):
            for s, rows in g[key]["delta_m"].items():
                for r, want in rows.items():
                    self.assertAlmostEqual(got[key][s][r], want, places=6, msg=f"{key} {s} {r}")
                    n += 1
        self.assertEqual(n, 48)
        self.assertEqual(self.derive("--measure", *files, "--derive"), (0, out))   # both forms print the same

    @need_measured
    def test_rerun_takes_several_directories(self):
        """`--rerun a b` (a shell glob) parses, as does `--rerun a --rerun b`; neither exits 2."""
        files = [str(p) for p in sorted(self.MEASURED.glob("*.measure.json"))]
        _, want = self.derive("--derive", *files)
        for rr in (["--rerun", "a", "b"], ["--rerun", "a", "--rerun", "b"], ["--rerun", "a"]):
            self.assertEqual(self.derive(*rr, "--derive", *files), (0, want))

    @need_measured
    def test_derive_positional_needs_measure_files(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (["--derive"], ["--derive", "somewhere"], ["a", "b"]):
                with self.assertRaises(SystemExit) as e:
                    self.derive(*args)
                self.assertEqual(e.exception.code, 2)

    @need_measured
    def test_top1_gap_caveat_cells(self):
        """The top-1 caveat: where ade1 minus ade1_base at 6.4 s (shipped ledgers' cell means; the gap is the same in shipped and
        rebuilt up to the diff) is inside the cell's top-1 delta, level 3 does not resolve whether the K-way pick beats the base
        pick. With the 10 cm top-1 floor of v1.22-cvpr that is every cell but av2-sensor few-shot v0 (gap 0.231 m). Under the
        5 mm floor of v1.20-cvpr and v1.21-cvpr it was gold-eval-644, chunk99-eval-100 without camera v0, nuscenes ego history
        and av2-tbv few-shot; on the squash cut, av2-sensor camera v0 instead of the last two."""
        g = rc.load(GOLDEN)["recut"]["tier_d_top1"]["delta_m"]
        outside = [("av2-sensor", rc.ROWS["fewshot"])]
        n = 0
        for s in g:
            m = rc.load(self.MEASURED / f"{s}.measure.json")
            for row in rc.ROWS.values():
                c = next(r for r in m["tier_d"] if r["row"] == row)["cell_means"]
                gap = abs(c["ade1_6.4s"]["shipped"] - c["ade1_base_6.4s"]["shipped"])
                if (s, row) in outside:
                    self.assertGreater(gap, g[s][row], f"{s} {row}")
                else:
                    self.assertLessEqual(gap, g[s][row], f"{s} {row}: gap {gap:.4f} m vs delta {g[s][row]} m")
                n += 1
        self.assertEqual(n, 24)

    def run_measure(self, path):
        buf = io.StringIO()
        old, sys.argv = sys.argv, ["recut_check.py", "--measure", str(path)]
        try:
            with contextlib.redirect_stdout(buf):
                code = rc.main()
        finally:
            sys.argv = old
        return code, buf.getvalue()

    @need_measured
    def test_best_match_report_absent_is_pending(self):
        """With no report beside the measure file and no --framematch, tier C stays pending and the exit is 1."""
        with tempfile.TemporaryDirectory() as t:
            mp = Path(t) / "gold-eval-644.measure.json"
            shutil.copy(self.MEASURED / "gold-eval-644.measure.json", mp)
            code, out = self.run_measure(mp)
        self.assertEqual(code, 1)
        self.assertIn("PENDING no frame-match report", out)

    @need_measured
    def test_bare_measure_form_passes_on_committed_files(self):
        """The documented form with no --framematch finds <set>.framediag.json beside the measure file: 6 sets, 24 of 24."""
        code, out = self.measure()
        self.assertEqual(code, 0, out)
        self.assertIn("6 sets, 24 tier checks, 0 failed, 0 pending", out)

    @need_measured
    def test_measure_finds_framematch_beside_the_file(self):
        fm = rc.load(self.MEASURED / "gold-eval-644.framediag.json")
        with tempfile.TemporaryDirectory() as t:
            mp = Path(t) / "gold-eval-644.measure.json"
            shutil.copy(self.MEASURED / "gold-eval-644.measure.json", mp)
            (Path(t) / "gold-eval-644.framematch.json").write_text(json.dumps(fm))
            code, out = self.run_measure(mp)
            self.assertEqual(code, 0, out)
            self.assertNotIn("PENDING", out)
            (Path(t) / "gold-eval-644.framematch.json").write_text(json.dumps({**fm, "abs_offset_ms": {"max": 250.0}}))
            code, out = self.run_measure(mp)
            self.assertEqual(code, 1)
            self.assertIn("> 200 ms", out)

    @need_measured
    def test_best_match_over_offset_or_under_psnr(self):
        fm = rc.load(self.MEASURED / "gold-eval-644.framediag.json")
        for key, val, msg in (("abs_offset_ms", {"max": 250.0}, "> 200 ms"),
                              ("per_clip_min_best_match_psnr_db", {"min": 27.0}, "< 28 dB"), ("errors", 2, "could not be matched"),
                              ("clips", 600, "matched 600 of 644")):
            with tempfile.TemporaryDirectory() as t:
                bad = Path(t) / "fm.json"
                bad.write_text(json.dumps({**fm, key: val}))
                code, out = self.measure("--framematch", str(bad))
                self.assertEqual(code, 1, key)
                self.assertIn(msg, out)

    def test_framematch_summary(self):
        tool = next((d for d in (ARM / "recut", ARM / "recut" / "tools", ARM / "harness") if (d / "recut_framematch.py").is_file()), None)
        if tool is None:
            self.skipTest("recut_framematch.py is not in this checkout yet")
        sys.path.insert(0, str(tool))
        import numpy as np
        import recut_framematch as fm
        ts = np.arange(0, 3_000_000, 33_333, dtype=np.int64)   # 30 Hz camera
        want, pick = fm.wanted_pick(ts, 0)
        self.assertEqual(len(pick), 16)
        self.assertTrue(np.all(np.abs(ts[pick] - want) <= 16_667))   # nearest frame, tie to the later
        row = lambda name, off, psnr, static=False: {"clip": name, "off_frames": off, "off_ms": [o * 33.3 for o in off], "best_psnr": psnr,
                                                     "static_clip": static}
        s = fm.summarise([row("a", [2] * 16, [36.0] * 16), row("b", [0] * 8 + [4] * 8, [30.0] * 16), row("c", [0] * 16, [50.0] * 16, True),
                          {"clip": "d", "error": "x"}])
        self.assertEqual((s["clips"], s["errors"], s["non_static_clips"]), (4, 1, 2))
        self.assertEqual(s["offset_frames_histogram"], {"0": 8, "2": 16, "4": 8})
        self.assertEqual(s["offset_constant_per_1s_segment"]["constant"], 4)
        self.assertEqual(s["clips_one_offset_all_16_frames"], 1)
        self.assertAlmostEqual(s["per_clip_min_best_match_psnr_db"]["min"], 30.0)
        self.assertAlmostEqual(s["abs_offset_ms"]["max"], 4 * 33.3)



class CrossGeneration(unittest.TestCase):
    """A re-run on another GPU class than the cell's machine of record is gated on the measured cross-generation top-1 delta;
    on the machine of record golden.json's delta stands."""
    CG = {"classes": ["A100", "B200"], "of_record": {"av2-sensor": {"r": "NVIDIA B200"}}, "top1_delta_m": {"av2-sensor": {"r": 0.25}}}

    def test_machine_of_record_keeps_golden_delta(self):
        d, notes = rc.cross_generation_top1("av2-sensor", {"r": 0.1}, "NVIDIA B200", self.CG)
        self.assertEqual(d, {"r": 0.1})
        self.assertEqual(notes, {})

    def test_other_generation_takes_the_measured_delta(self):
        d, notes = rc.cross_generation_top1("av2-sensor", {"r": 0.1}, "NVIDIA A100-SXM4-80GB", self.CG)
        self.assertEqual(d, {"r": 0.25})
        self.assertIn("cross-generation", notes["r"])

    def test_never_narrower_than_golden(self):
        d, _ = rc.cross_generation_top1("av2-sensor", {"r": 0.4}, "NVIDIA A100-SXM4-80GB", self.CG)
        self.assertEqual(d, {"r": 0.4})

    def test_unmeasured_class_or_set_unchanged(self):
        self.assertEqual(rc.cross_generation_top1("av2-sensor", {"r": 0.1}, "NVIDIA H100", self.CG)[0], {"r": 0.1})
        self.assertEqual(rc.cross_generation_top1("waymo", {"r": 0.1}, "NVIDIA A100-SXM4-80GB", self.CG)[0], {"r": 0.1})

    def test_shipped_file_is_consistent(self):
        """cross_generation.json: every delta is the golden rule (max(floor, ceil_mm(2 x measured))) of the measurement it ships."""
        cg = rc.load(rc.CROSS_GEN)
        for s, rows in cg["top1_delta_m"].items():
            for row, d in rows.items():
                m = cg["measured"][s][row]["top1_cell_mean_abs_diff_max_m"]
                want = max(cg["rule"]["min_delta_m"], math.ceil(cg["rule"]["headroom"] * m / cg["rule"]["round_up_to_m"] - 1e-6) * cg["rule"]["round_up_to_m"])
                self.assertAlmostEqual(d, want, places=9, msg=(s, row))
