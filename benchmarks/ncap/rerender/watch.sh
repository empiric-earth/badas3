# Sourced by run.sh. Runs one render pass while watching the CARLA that serves it.
#
# The renderer catches each window's RuntimeError as SKIPPED and exits 0, so a CARLA that
# dies mid-pass costs one 180 s timeout per remaining window and then looks like a finished
# pass. run_watched polls the pid instead, and stops the pass the moment CARLA is gone.
#
#   run_watched <carla pid> <log name> <pass function>
#
# Needs say and die from run.sh, and $WORK/logs/carla_<log name>.log. Returns the pass's
# status; dies with CARLA's exit code and log tail when CARLA goes first. WATCH_POLL (s)
# is how often the pid is checked.
run_watched() {
  local pid=$1 log=$2 pass=$3 pp rc=0
  set -m   # the pass gets its own process group, so a stop reaches the renderer under it
  "$pass" &
  pp=$!
  set +m
  while kill -0 "$pp" 2>/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then
      kill -- "-$pp" 2>/dev/null || true
      wait "$pp" 2>/dev/null || true
      carla_died "$pid" "$log" "during $pass"
    fi
    sleep "${WATCH_POLL:-2}"
  done
  wait "$pp" || rc=$?
  return "$rc"
}
carla_died() {  # <pid> <log name> <where>: CARLA exited on its own, which is never the normal teardown
  local rc=0; wait "$1" 2>/dev/null || rc=$?
  kill -- "-$1" 2>/dev/null || true
  tail -n 20 "$WORK/logs/carla_$2.log" | sed 's/^/   carla: /' >&2
  die "CarlaUE4.sh (pid $1) exited with code $rc $3, not stopped by run.sh (log $WORK/logs/carla_$2.log, last 20 lines above); the pass is incomplete, run again from a fresh --work and port"
}
