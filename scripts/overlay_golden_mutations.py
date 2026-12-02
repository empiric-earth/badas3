#!/usr/bin/env python3
"""Mutation check for the overlay golden frames: does each change to `badas3/overlay/` turn a named golden frame red?

    python scripts/overlay_golden_mutations.py            # run every mutation
    python scripts/overlay_golden_mutations.py --list     # print the table
    python scripts/overlay_golden_mutations.py --only band --jobs 8

Each mutation replaces one exact string in one source file, in a throwaway copy of `badas3/`, `tests/` and `scripts/`
(the checkout is never touched), and runs the golden frames plus the reused-history test there. The suite runs once
unmutated first, in its own copy; each mutation is judged against that baseline, so only what a mutation turns red
beyond the baseline counts (a state already red at baseline is not "caught"). A mutation names the tests that must turn
red (`exp`; a golden state by its name, the reused-history test as `reused_history`):
  non-empty set  every named test must be newly red                                      -> PASS / FAIL
  empty set      nothing may go newly red: the arm is not taken by any state (documented gap) -> UNTAKEN / TAKEN
  None           informational, the newly failing tests are printed
A named test that is already red at baseline cannot be judged and is reported as BASELINE-RED.
A string that does not occur exactly once is reported as SKIP with the count (the source moved). A run that exits
non-zero without a pytest summary (an OOM kill, a crash) is reported as ERROR, never as a verdict.
Exit status 1 on any FAIL, TAKEN, BASELINE-RED or ERROR, and 2 when the baseline itself is unusable (no summary, a
skipped or errored golden frame).

Mutations come in three groups: the per-arm table (what each branch of `render_frame` must show), the band-edge,
cache and buffer mutations that a state with its own picture and histories must catch, and the interpolation and
dash-end and lockup-resample mutations of the states added for those paths.
"""
import argparse
import concurrent.futures as cf
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUITE = ["tests/test_overlay_golden.py", "-q", "-p", "no:cacheprovider", "-k", "golden_frame or reused_history"]
REUSED = "reused_history"
SUMMARY = re.compile(r"\b\d+ (?:passed|failed|skipped|errors?)\b")
RED = re.compile(r"(?:FAILED|ERROR) tests/test_overlay_golden.py::(\w+)(?:\[(\w+)\])?")
DRAW = "badas3/overlay/draw.py"
OFFLINE = "badas3/overlay/offline.py"

# (name, old, new, exp) on draw.py: one mutation per arm of what the frames show
ARMS = [
 ("631 header ego_pose", '"[ EGO-POSE ]"', '"[ EGO-POSEX ]"', {"ego_pose_ready"}),
 ("631 header trajectory", '"[ FUTURES ]"', '"[ FUTURESX ]"', {"trajectory_ready"}),
 ("631 header default", '"[ EGO-POSE · FUTURES ]"', '"[ EGO-POSE · FUTURESX ]"', {"all_low"}),
 ("672 ego NOW", '"EGO · NOW" if', '"EGO · NOX" if', {"all_low"}),
 ("672 ego FILLING", '"EGO · FILLING 2 S"', '"EGO · FILLING 2 Z"', {"all_filling"}),
 ("676 MEASURED dx -P44", '"MEASURED", style, -P(44) if', '"MEASURED", style, -P(45) if', None),
 ("676 MEASURED dx +P44", 'x + w * 0.45 else P(44), P(22))', 'x + w * 0.45 else P(45), P(22))', None),
 ("680 FORECAST dx -P44", 'dx = -P(44) if (ax > x + w * 0.55', 'dx = -P(45) if (ax > x + w * 0.55', {"all_stopped"}),
 ("680 FORECAST dx +P44", 'or near_ego) else P(44)', 'or near_ego) else P(45)', {"all_low"}),
 ("681 FORECAST dy near", 'dy = -P(60) if near_ego', 'dy = -P(61) if near_ego', {"all_stopped"}),
 ("681 FORECAST dy far", 'if near_ego else -P(22)', 'if near_ego else -P(23)', {"all_low"}),
 ("720 card tab risk", '"COLLISION RISK" if style.focus == "risk" else "SPEED"', '"COLLISION RISKX" if style.focus == "risk" else "SPEED"', {"risk_ready"}),
 ("720 card tab speed", '"COLLISION RISK" if style.focus == "risk" else "SPEED"', '"COLLISION RISK" if style.focus == "risk" else "SPEEDX"', {"speed_ready"}),
 ("723 focus risk set", '        risk = state.risk if state.ready else None', '        risk = state.risk * 0.5 if state.ready else None', {"risk_ready"}),
 ("723 focus risk None", 'txt.put("filling the 2 s window", cx, y + P(120)', 'txt.put("filling the 2 s window", cx, y + P(121)', {"risk_filling"}),
 ("735 focus v measured", 'v = float(state.speed_mps) * 3.6 if state.ready else 0.0\n        R = min', 'v = float(state.speed_mps) * 3.7 if state.ready else 0.0\n        R = min', {"speed_ready"}),
 ("735 focus v 0.0", 'v = float(state.speed_mps) * 3.6 if state.ready else 0.0\n        R = min', 'v = float(state.speed_mps) * 3.6 if state.ready else 1.0\n        R = min', {"speed_filling"}),
 ("755 row tab risk", 'tab = "TIMELINE" if', 'tab = "TIMELINEX" if', {"risk_ready"}),
 ("755 row tab speed", 'else "SPEED OVER THE CLIP"', 'else "SPEED OVER THE CLIPX"', {"speed_ready"}),
 ("765 row T=end", 'f"T = {end:.0f} s" if end else "T = XX", style, 16)\n        else:', 'f"T = {end:.0f} z" if end else "T = XX", style, 16)\n        else:', {"risk_ready"}),
 ("765 row T=XX", 'f"T = {end:.0f} s" if end else "T = XX", style, 16)\n        else:', 'f"T = {end:.0f} s" if end else "T = XY", style, 16)\n        else:', {"risk_filling"}),
 ("911 frame T=end", 'f"T = {end:.0f} s" if end else "T = XX", style, 16)\n    txt.commit()', 'f"T = {end:.0f} z" if end else "T = XX", style, 16)\n    txt.commit()', {"all_low"}),
 ("911 frame T=XX", 'f"T = {end:.0f} s" if end else "T = XX", style, 16)\n    txt.commit()', 'f"T = {end:.0f} s" if end else "T = XY", style, 16)\n    txt.commit()', {"all_high_provisional"}),
 ("779 dist ready", 'dist = float(np.sum(', 'dist = 1.0 + float(np.sum(', {"ego_pose_ready"}),
 ("779 dist not ready", 'dist = 0.0\n', 'dist = 1.0\n', {"ego_pose_filling"}),
 ("782 heading ready", 'heading_deg = float(np.degrees(state.heading)) if state.ready', 'heading_deg = float(np.degrees(state.heading)) + 5.0 if state.ready', {"ego_pose_ready"}),
 ("782 heading not ready", 'heading_deg = float(np.degrees(state.heading)) if state.ready else 0.0', 'heading_deg = float(np.degrees(state.heading)) if state.ready else 1.0', {"ego_pose_filling"}),
 ("800 traj pr array", 'f"LIKELIHOOD, {len(pr)} CANDIDATES"', 'f"LIKELIHOOD, {len(pr)} CANDIDATEZ"', {"trajectory_ready"}),
 ("800 traj pr None", 'txt.put("filling the 2 s window", bx + P(24), base - P(10), "sans", P(16), style.text_dim)\n        else:\n            stat(txt, bx + P(24), base, f"{float(pr.max())', 'txt.put("filling the 2 s windoz", bx + P(24), base - P(10), "sans", P(16), style.text_dim)\n        else:\n            stat(txt, bx + P(24), base, f"{float(pr.max())', {"trajectory_filling"}),
 ("823 bar forecast j=0", 'col = style.forecast if j == 0 else style.alternate', 'col = style.alternate if j == 0 else style.alternate', {"trajectory_ready"}),
 ("823 bar alternate j>0", 'col = style.forecast if j == 0 else style.alternate', 'col = style.forecast if j == 0 else style.forecast', {"trajectory_ready"}),
 ("858 frame risk ready", '    risk = state.risk if state.ready else None\n    if style.focus', '    risk = state.risk * 0.5 if state.ready else None\n    if style.focus', {"all_low"}),
 ("858 frame risk None", 'txt.put("filling the 2 s window", bx + P(24), base - P(10), "sans", P(16), style.text_dim)\n    else:', 'txt.put("filling the 2 s windoz", bx + P(24), base - P(10), "sans", P(16), style.text_dim)\n    else:', {"all_filling"}),
 ("892 frame v ready", 'v = float(state.speed_mps) * 3.6 if state.ready else 0.0\n    R = P(54)', 'v = float(state.speed_mps) * 3.7 if state.ready else 0.0\n    R = P(54)', {"all_low"}),
 ("892 frame v 0.0", 'v = float(state.speed_mps) * 3.6 if state.ready else 0.0\n    R = P(54)', 'v = float(state.speed_mps) * 3.6 if state.ready else 1.0\n    R = P(54)', {"all_filling"}),
 ("554 risk_timeline early return", 'if risks is None or len(risks) == 0 or width <= 1:\n        return strip', 'if risks is None or len(risks) == 0 or width <= 1:\n        strip[:] = 7\n        return strip', {"all_filling", "risk_filling"}),
 ("558 axis time", 'known = t >= float(times[0])', 'known = t >= -1.0', {"all_low", "risk_ready"}),
 ("558 axis sample index", 'known = np.ones(width, bool)', 'known = np.zeros(width, bool)', {"all_high_provisional"}),
 ("567 band low", '(p < style.caution)] = style.timeline_low', '(p < style.caution)] = style.timeline_mid', {"all_low"}),
 ("568 band mid", '(p < style.danger)] = style.timeline_mid', '(p < style.danger)] = style.timeline_high', {"all_low"}),
 ("569 band high", '(p >= style.danger)] = style.timeline_high', '(p >= style.danger)] = style.timeline_mid', {"all_low"}),
 ("701 speed_strip None", 'if speeds is None or len(speeds) == 0:\n        return img', 'if speeds is None or len(speeds) == 0:\n        img[:] = 7\n        return img', {"speed_streaming"}),
 ("701 speed_strip set", 'mix(style.trail, style.card, 0.25)', 'mix(style.trail, style.card, 0.30)', {"speed_ready"}),
 ("704 x axis times", 'xs = np.clip(np.asarray(times, float) / float(t_end), 0, 1) * (width - 1)', 'xs = np.clip(np.asarray(times, float) / float(t_end), 0, 1) * (width - 2)', {"speed_ready"}),
 ("704 x axis linspace (listed untaken)", 'xs = np.linspace(0, width - 1, len(v))', 'xs = np.linspace(0, width - 2, len(v))', set()),
 ("774 row end set", 'txt.put(f"{end:.0f} S", sx + sw, label_y', 'txt.put(f"{end:.0f} Z", sx + sw, label_y', {"speed_ready"}),
 ("774 row end None", 'if end:\n            txt.put(f"{end:.0f} S", sx + sw, label_y', 'if True:\n            txt.put(f"{end} S", sx + sw, label_y', {"speed_streaming"}),
 ("908 frame end set", 'txt.put(f"{end:.0f} S", sx + sw, sy + sh', 'txt.put(f"{end:.0f} Z", sx + sw, sy + sh', {"all_low"}),
 ("908 frame end None", 'if end:\n        txt.put(f"{end:.0f} S", sx + sw, sy + sh', 'if True:\n        txt.put(f"{end} S", sx + sw, sy + sh', {"all_high_provisional"}),
 ("577 alert return", 'if risk is None or risk < style.caution:\n        return', 'if risk is None or risk < style.caution:\n        frame[0:2, 0:2] = 7\n        return', {"all_low"}),
 ("577 alert draw", 'y + max(3, style.px(4))', 'y + max(3, style.px(5))', {"all_caution"}),
 ("579 alert box None (listed untaken)", 'else (0, 0, frame.shape[1], frame.shape[0])', 'else (0, 0, frame.shape[1] - 1, frame.shape[0])', set()),
 ("260 risk_color low", 'return self.risk_low', 'return self.risk_mid', {"all_low"}),
 ("260 risk_color mid", 'return self.risk_mid if r < self.danger else self.risk_high', 'return self.risk_low if r < self.danger else self.risk_high', {"all_caution"}),
 ("260 risk_color high", 'return self.risk_mid if r < self.danger else self.risk_high', 'return self.risk_mid if r < self.danger else self.risk_low', {"all_high_provisional"}),
 ("263 risk_band Low", 'return "Low" if', 'return "Lowx" if', {"all_low"}),
 ("263 risk_band Elevated", '"Elevated"', '"Elevatedx"', {"all_caution"}),
 ("263 risk_band High", 'else "High")', 'else "Highx")', {"all_high_provisional"}),
 ("349 dashed zero seg (arm not taken by any state)", 'f = 0.0 if seg_len[i] == 0 else', 'f = float("nan") if seg_len[i] == 0 else', set()),
 ("349 dashed nonzero seg", '(s - cum[i]) / seg_len[i]', '(s - cum[i]) / seg_len[i] * 0.9', {"all_low"}),
 ("352 dashed alpha<1 (no caller passes it)", '    if alpha < 1.0:\n        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)\n\n\ndef car_sprite', '    if alpha < 1.0:\n        cv2.addWeighted(overlay, alpha * 0.5, img, 1 - alpha * 0.5, 0, img)\n\n\ndef car_sprite', set()),
 ("482 callout dx>=0", 'bx = lx if dx >= 0 else lx - tw', 'bx = lx + 1 if dx >= 0 else lx - tw', {"all_low"}),
 ("482 callout dx<0", 'bx = lx if dx >= 0 else lx - tw', 'bx = lx if dx >= 0 else lx - tw - 1', {"all_stopped"}),
 ("529 tick major", 'r0 = R - P(10 if major else 6)', 'r0 = R - P(11 if major else 6)', {"all_low"}),
 ("529 tick minor", 'r0 = R - P(10 if major else 6)', 'r0 = R - P(10 if major else 7)', {"all_low"}),
 ("144 commit anchor m (arm not taken by any state)", 'x -= total / 2', 'x -= total / 2.5', set()),
 ("146 commit anchor r", '                x -= total\n', '                x -= total + 3\n', None),
]

# (name, file, old, new, exp)
EXTRA = [
 # a risk strip cached on the identity of the history array: the streaming renderer frees and rebuilds that array
 # every frame, so an id comes back with other contents; no two golden states share an array, so only the
 # reused-history test sees it
 ("cache risk strip by id(history)", DRAW, "    strip[:] = cols[np.newaxis, :]\n    return strip",
  "    key = (id(risks), width)\n    cache = globals().setdefault('_STRIP_ID', {})\n    if key in cache:\n        return cache[key]\n"
  "    strip[:] = cols[np.newaxis, :]\n    cache[key] = strip\n    return strip",
  {REUSED}),
 # a risk exactly on a band edge belongs to the higher band
 ("band caution < -> <= (alert rule)", DRAW, "if risk is None or risk < style.caution:\n        return\n    x, y, w, _h",
  "if risk is None or risk <= style.caution:\n        return\n    x, y, w, _h", {"all_band_caution_edge"}),
 ("band caution < -> <= (risk_color)", DRAW, "        if r < self.caution:\n            return self.risk_low",
  "        if r <= self.caution:\n            return self.risk_low", {"all_band_caution_edge"}),
 ("band danger < -> <= (risk_color)", DRAW, "return self.risk_mid if r < self.danger else self.risk_high",
  "return self.risk_mid if r <= self.danger else self.risk_high", {"all_band_danger_edge"}),
 ("band caution < -> <= (risk_band label)", DRAW, 'return "Low" if r < self.caution else', 'return "Low" if r <= self.caution else',
  {"all_band_caution_edge"}),
 ("band danger < -> <= (risk_band label)", DRAW, '("Elevated" if r < self.danger else "High")', '("Elevated" if r <= self.danger else "High")',
  {"all_band_danger_edge"}),
 ("band mid >= -> > (timeline strip)", DRAW, "cols[known & (p >= style.caution) & (p < style.danger)]",
  "cols[known & (p > style.caution) & (p < style.danger)]", {"all_band_caution_edge"}),
 ("band high >= -> > (timeline strip)", DRAW, "cols[known & (p >= style.danger)] = style.timeline_high",
  "cols[known & (p > style.danger)] = style.timeline_high", {"all_band_danger_edge"}),
 # a cache keyed on part of what the output depends on must show another state's picture
 ("cache camera by (w, h, shape)", DRAW, "pic = cv2.resize(cam, (w, h), interpolation=cv2.INTER_AREA)",
  "pic = globals().setdefault('_CAM', {}).setdefault((w, h, cam.shape), cv2.resize(cam, (w, h), interpolation=cv2.INTER_AREA))",
  {"all_low", "all_caution", "risk_ready", "speed_ready"}),
 ("cache risk strip by (width, len, t_end)", DRAW, "    strip[:] = cols[np.newaxis, :]\n    return strip",
  "    key = (width, len(r), t_end)\n    cache = globals().setdefault('_STRIP', {})\n    if key in cache:\n        return cache[key]\n"
  "    strip[:] = cols[np.newaxis, :]\n    cache[key] = strip\n    return strip",
  {"all_caution", "all_stopped"}),            # the first state to fill the cache still matches its own golden
 ("render_frame refills one module-level buffer", DRAW,
  'f"T = {end:.0f} s" if end else "T = XX", style, 16)\n    txt.commit()\n    return frame',
  'f"T = {end:.0f} s" if end else "T = XX", style, 16)\n    txt.commit()\n'
  '    buf = globals().setdefault(\'_BUF\', np.empty_like(frame))\n    buf[:] = frame\n    return buf',
  {"all_low", "all_caution"}),
 # a worker state that is not ready yet still carries the clip's times
 ("bottom row end label only when ready", DRAW, '    if end:\n        txt.put(f"{end:.0f} S", sx + sw, sy + sh',
  '    if end and state.ready:\n        txt.put(f"{end:.0f} S", sx + sw, sy + sh', {"all_filling_worker"}),
 ("bottom row T = end only when ready", DRAW, 'f"T = {end:.0f} s" if end else "T = XX", style, 16)\n    txt.commit()\n    return frame',
  'f"T = {end:.0f} s" if end and state.ready else "T = XX", style, 16)\n    txt.commit()\n    return frame', {"all_filling_worker"}),
 # a display time between two anchors blends the neighbours
 ("blend weight w -> 1 - w", OFFLINE, "return (1 - w) * futures[n - 1] + w * futures[n], (1 - w) * probs[n - 1] + w * probs[n]",
  "return w * futures[n - 1] + (1 - w) * futures[n], w * probs[n - 1] + (1 - w) * probs[n]", {"all_between_anchors"}),
 ("blend off (latest anchor only)", OFFLINE, "w = float(np.clip((t - at[n]) / (at[n] - at[n - 1]), 0.0, 1.0))",
  "w = 1.0", {"all_between_anchors"}),
 ("blend off (previous anchor only)", OFFLINE, "w = float(np.clip((t - at[n]) / (at[n] - at[n - 1]), 0.0, 1.0))",
  "w = 0.0", {"all_between_anchors"}),
 # a dashed future that ends inside the card: the last dash is cut at the end of the line
 ("dash end past the line end", DRAW, "        e = min(s + dash, total)\n", "        e = s + dash\n", {"all_alt_ends_inside"}),
 ("drop the last short dash", DRAW, "    while s < total:\n        e = min(s + dash, total)", "    while s + dash < total:\n        e = min(s + dash, total)",
  {"all_alt_ends_inside"}),
 # the lockup drawn from an image file is scaled with LANCZOS (the wordmark fallback has its own resize line)
 ("lockup PNG resample LANCZOS -> BILINEAR", DRAW, "im = im.resize((int(width), h), Image.LANCZOS)",
  "im = im.resize((int(width), h), Image.BILINEAR)", {"all_png_lockup"}),
]


def verdict(exp, red, baseline):
    """`red` is what failed with the mutation, `baseline` what failed without it."""
    caught = red - baseline
    if exp is None:
        return "INFO"
    if exp & baseline:
        return f"BASELINE-RED {sorted(exp & baseline)}"
    if not exp:
        return "UNTAKEN" if not caught else "TAKEN"
    return "PASS" if exp <= caught else f"FAIL missing={sorted(exp - caught)}"


def table():
    return [(n, DRAW, a, b, e) for n, a, b, e in ARMS] + EXTRA


def run_suite(work, python):
    """Run the suite in `work`; return (red ids, summary line or None, exit code, stdout)."""
    r = subprocess.run([python, "-m", "pytest", *SUITE], cwd=work, capture_output=True, text=True)
    red = {m.group(2) if m.group(1) == "test_golden_frame" else REUSED for m in RED.finditer(r.stdout)}
    lines = [ln for ln in r.stdout.strip().splitlines() if SUMMARY.search(ln)]
    return red, (lines[-1] if lines else None), r.returncode, r.stdout


def copy_tree(work):
    for sub in ("badas3", "tests", "scripts"):
        shutil.copytree(ROOT / sub, work / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def baseline(python):
    """Unmutated run. Returns the failing ids, or None when it cannot serve as a baseline."""
    with tempfile.TemporaryDirectory(prefix="overlay-base-") as d:
        work = pathlib.Path(d)
        copy_tree(work)
        red, last, rc, out = run_suite(work, python)
    if last is None:
        print(f"baseline: no pytest summary (exit {rc}); cannot judge any mutation", file=sys.stderr)
        return None
    if "skipped" in last or "error" in last:
        print(f"baseline: {last}: the golden frames did not run here (font stack differs, or a collection error)",
              file=sys.stderr)
        return None
    print(f"baseline: {last}; red at baseline: {sorted(red)}")
    return red


def run_one(entry, python, base):
    name, rel, old, new, exp = entry
    n = (ROOT / rel).read_text().count(old)
    if n != 1:
        return f"SKIP | {name} | source string occurs {n} times in {rel}, expected exactly 1 (the source moved)"
    with tempfile.TemporaryDirectory(prefix="overlay-mut-") as d:
        work = pathlib.Path(d)
        copy_tree(work)
        f = work / rel
        f.write_text(f.read_text().replace(old, new, 1))
        red, last, rc, out = run_suite(work, python)
    if last is None:
        return f"ERROR | {name} | exit {rc} with no pytest summary (killed or crashed), no verdict"
    return f"{verdict(exp, red, base)} | {name} | {last} | newly red={sorted(red - base)}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="print the mutation names and the states they must turn red")
    ap.add_argument("--only", help="run the mutations whose name contains this text")
    ap.add_argument("--jobs", type=int, default=4, help="parallel pytest runs (default 4)")
    args = ap.parse_args(argv)
    entries = [e for e in table() if not args.only or args.only in e[0]]
    if args.list:
        for name, rel, _a, _b, exp in entries:
            print(f"{name} | {rel} | {sorted(exp) if exp is not None else 'info'}")
        return 0
    base = baseline(sys.executable)
    if base is None:
        return 2
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        lines = list(ex.map(lambda e: run_one(e, sys.executable, base), entries))
    print("\n".join(lines))
    bad = [ln for ln in lines if ln.startswith(("FAIL", "TAKEN", "BASELINE-RED", "ERROR"))]
    skipped = sum(ln.startswith("SKIP") for ln in lines)
    print(f"{len(lines)} mutations, {len(bad)} unexpected, {skipped} skipped")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
