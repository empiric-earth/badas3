"""The re-render run's two guards: run.sh stops a pass the moment its CARLA dies, and check.py
refuses a render that left sampled windows out. Neither needs CARLA or a GPU: the watchdog runs
against a stand-in process, the render check against a store of empty files."""
import importlib.util
import subprocess
import sys
import time
from pathlib import Path


RERENDER = Path(__file__).resolve().parents[1] / "benchmarks" / "ncap" / "rerender"


def _load_check():
    spec = importlib.util.spec_from_file_location("rerender_check_mod", RERENDER / "check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check = _load_check()
UUIDS = ["a-0", "a-1", "b-0"]


def _render(work: Path, store: str, uuids, sub: str):
    for u in uuids:
        d = work / store / "frames" / u
        (d / sub).mkdir(parents=True)
        (d / sub / "f_000.jpg").write_bytes(b"")
        (d / "grid.json").write_text("{}")


def _full_work(tmp_path: Path) -> Path:
    _render(tmp_path, "framestore", UUIDS, "dashcam_256")
    _render(tmp_path, "dashcam_3cam150_framestore", UUIDS, "dashcam_3cam150")
    return tmp_path


# ============================================================================ partial-render guard
def test_a_full_render_passes(tmp_path):
    assert check.missing_renders(_full_work(tmp_path), UUIDS) == []


def test_a_window_without_grid_json_is_missing(tmp_path):
    work = _full_work(tmp_path)
    (work / "framestore" / "frames" / "a-1" / "grid.json").unlink()
    (problem,) = check.missing_renders(work, UUIDS)
    assert "1 of 3" in problem and "a-1" in problem and "framestore/" in problem


def test_a_window_without_frames_is_missing(tmp_path):
    work = _full_work(tmp_path)
    (work / "dashcam_3cam150_framestore" / "frames" / "b-0" / "dashcam_3cam150" / "f_000.jpg").unlink()
    (problem,) = check.missing_renders(work, UUIDS)
    assert "dashcam 3cam150" in problem and "b-0" in problem


def test_a_store_that_was_never_started_is_missing(tmp_path):
    _render(tmp_path, "framestore", UUIDS, "dashcam_256")
    (problem,) = check.missing_renders(tmp_path, UUIDS)
    assert "3 of 3" in problem


def test_the_optional_store_is_held_to_the_rule_only_when_present(tmp_path):
    work = _full_work(tmp_path)
    assert check.missing_renders(work, UUIDS) == []
    _render(work, "dashcam_3cam150_framestore_freshspawn", UUIDS[:1], "dashcam_3cam150")
    (problem,) = check.missing_renders(work, UUIDS)
    assert "2 of 3" in problem and "freshspawn" in problem


def _cli(work: Path, tmp_path: Path):
    sample = tmp_path / "sample.json"
    sample.write_text('{"uuids": %s}' % str(UUIDS).replace("'", '"'))
    return subprocess.run([sys.executable, str(RERENDER / "check.py"), "--render-complete", "--work", str(work),
                           "--sample", str(sample)], capture_output=True, text=True)


def test_render_complete_flag_exit_codes(tmp_path):
    work = _full_work(tmp_path / "w")
    assert _cli(work, tmp_path).returncode == 0
    (work / "framestore" / "frames" / "a-0" / "grid.json").unlink()
    r = _cli(work, tmp_path)
    assert r.returncode == 1 and "RENDER INCOMPLETE" in r.stderr


# ============================================================================ CARLA watchdog
def _watched(tmp_path: Path, carla: str, pass_body: str):
    """run_watched against a stand-in CARLA started as run.sh starts the real one."""
    script = f"""
set -euo pipefail
WORK={tmp_path}; mkdir -p "$WORK/logs"
die() {{ printf 'FAIL: %s\\n' "$*" >&2; exit 1; }}
. {RERENDER}/watch.sh
export WATCH_POLL=0.1
set -m; {carla} > "$WORK/logs/carla_a.log" 2>&1 & pid=$!; set +m
mypass() {{ {pass_body}; }}
run_watched "$pid" a mypass
echo "pass returned $?"
kill -- "-$pid" 2>/dev/null || true
"""
    t = time.time()
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    return r, time.time() - t


def test_a_pass_that_finishes_while_carla_lives_returns_its_status(tmp_path):
    r, _ = _watched(tmp_path, "sleep 30", "sleep 0.3")
    assert r.returncode == 0 and "pass returned 0" in r.stdout


def test_a_failing_pass_status_is_passed_on(tmp_path):
    r, _ = _watched(tmp_path, "sleep 30", "sleep 0.2; return 7")
    assert r.returncode == 7


def test_carla_dying_mid_pass_fails_the_run_and_stops_the_pass(tmp_path):
    marker = tmp_path / "pass_survived"
    carla = "bash -c 'echo Unreal went away; sleep 0.5; exit 3'"
    r, took = _watched(tmp_path, carla, f"sleep 20; touch {marker}")
    assert r.returncode == 1
    assert "FAIL:" in r.stderr and "exited with code 3" in r.stderr and "Unreal went away" in r.stderr
    assert took < 15, "the pass ran on after CARLA was gone"
    time.sleep(0.2)
    assert not marker.exists()
