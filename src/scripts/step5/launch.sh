#!/usr/bin/env bash
# Step 5's chain (Ali's STEP 5 of 2026-12-17): ONE UNIT. Run the snapshot
# (results/raw/script_snapshots/step5/; MODE after: script_snapshots/step5_after/),
# never this file. Usage: launch.sh MODE NAME
#   MODE: smoke (three tau files, never a test file), full, or after (the scorers
#   written after the data, on full's outputs); NAME: a unit of the order.
# In order: the board routine (board.txt), with, before any unit that reads a
# test file, the check that the registration is pushed; the driver in its own
# session under the thermal watchdog, PROVEN attached; the after-run checks and
# the unmask (after.txt); the unit's line in chain.log; the next unit of the
# order, started as its own transient user unit in twl.slice whatever this
# one's outcome (an EXIT trap does the last two even if this script fails). A
# failed or invalid unit writes abort.txt and is FLAGGED; nothing is rerun.
# Resume by hand from a unit U (the chain's one manual command; for MODE after,
# read script_snapshots/step5_after for script_snapshots/step5 below):
#   systemd-run --user --slice=twl.slice --unit=twl-s5-U-MODE --collect \
#     --working-directory=/home/ali/think-while-listening /bin/bash -c \
#     "exec bash results/raw/script_snapshots/step5/launch.sh MODE U \
#      >> results/raw/run_logs/step5_MODE/U/launch.log 2>&1 < /dev/null"
set -u
cd /home/ali/think-while-listening
MODE=${1:?smoke or full}; NAME=${2:?unit}
SNAP=results/raw/script_snapshots/step5
[ "$MODE" = after ] && SNAP=results/raw/script_snapshots/step5_after  # the chain's own stays as run
R=results/raw/run_logs/step5_${MODE}; L=$R/$NAME
mkdir -p "$L"; rm -f "$L/armed" "$L/driver.rc"
TS() { date '+%Y-%m-%d %H:%M:%S'; }
T0=$(TS); flag="the launcher ended before its outcome (see launch.log)"; done_line=""
finish() {  # the unit's line and the next unit, whatever happened above
  local T1 next="" i k
  T1=$(TS)
  if [ -z "$done_line" ]; then
    if [ -n "$flag" ]; then echo "UNIT $NAME FLAGGED $T1: $flag" >> "$R/chain.log"
    else echo "UNIT $NAME OK $T1$extra" >> "$R/chain.log"; fi
    done_line=1
  fi
  if ! declare -p ORDER > /dev/null 2>&1; then
    echo "CHAIN BROKEN: $NAME could not read the order ($(TS))" >> "$R/chain.log"; return
  fi
  local found=0
  for i in "${!ORDER[@]}"; do
    [ "${ORDER[$i]}" = "$NAME" ] && { found=1; next=${ORDER[$((i + 1))]:-}; }
  done
  if [ "$found" = 0 ]; then
    echo "CHAIN BROKEN: $NAME is not in ORDER_$MODE of $SNAP/order.sh ($(TS))" >> "$R/chain.log"; return
  fi
  if [ -z "$next" ]; then echo "CHAIN END $MODE $(TS)" >> "$R/chain.log"; return; fi
  mkdir -p "$R/$next"
  for k in 1 2 3; do
    if systemd-run --user --slice=twl.slice --unit="twl-s5-$next-$MODE" --collect \
      --working-directory=/home/ali/think-while-listening /bin/bash -c \
      "exec bash $SNAP/launch.sh $MODE $next >> $R/$next/launch.log 2>&1 < /dev/null"; then
      echo "UNIT $next STARTED BY $NAME $(TS)" >> "$R/chain.log"; return
    fi
    sleep 20
  done
  echo "CHAIN BROKEN: twl-s5-$next-$MODE did not start after 3 tries $(TS)" >> "$R/chain.log"
}
extra=""
trap finish EXIT
echo "UNIT $NAME START $T0 (twl-s5-$NAME-$MODE)" >> "$R/chain.log"
source "$SNAP/order.sh"  # ORDER_full, ORDER_smoke, TAU_UNITS, LAUNCH_BUILD
eval "ORDER=(\"\${ORDER_${MODE}[@]}\")"
flag=""
G=(git --no-optional-locks)
# ---- THE BOARD, before the driver (board.txt)
{
  echo "BOARD $NAME $(TS)"
  ok=1
  if systemctl --user is-active --quiet twl-llama || pgrep -f llama-server > /dev/null; then
    echo "BOARD FAIL: twl-llama or a llama-server process is running (it stays stopped)"; ok=0
  else echo "BOARD twl-llama stopped, no llama-server process"; fi
  used=-1
  for k in 1 2 3; do
    if sudo -n /sbin/swapoff -a && sudo -n /sbin/swapon -a; then
      used=$(awk 'NR > 1 {s += $4} END {print s + 0}' /proc/swaps)
      echo "BOARD swap cleared (swapoff -a, swapon -a; try $k): $used kB used after it"
      [ "$used" = 0 ] && break
    else echo "BOARD FAIL: swap not cleared (try $k)"; ok=0; break; fi
  done
  [ "$used" != 0 ] && echo "BOARD swap NOT 0 after the routine: $used kB used, recorded (the clock is simulated: swap enters no number)"
  if grep -q zram /proc/swaps; then echo "BOARD FAIL: zram in /proc/swaps"; ok=0; else echo "BOARD zram off"; fi
  sed 's/^/BOARD swaps: /' /proc/swaps
  if sudo -n /bin/systemctl mask --now fwupd-refresh.timer fwupd.service > /dev/null 2>&1; then echo "BOARD fwupd masked"
  else echo "BOARD FAIL: fwupd not masked"; ok=0; fi
  tj() { PYTHONPATH=src ~/.venvs/twl-learn/bin/python -c 'from twl.telemetry import read_tj_c; print(f"{read_tj_c():.1f}")' 2>/dev/null; }
  isnum() { [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; }
  t=$(tj); waited=0
  while isnum "$t" && awk -v t="$t" 'BEGIN{exit !(t >= 62.0)}' && [ "$waited" -lt 3600 ]; do
    sleep 30; waited=$((waited + 30)); t=$(tj)
  done
  if ! isnum "$t"; then echo "BOARD FAIL: tj unreadable ($t)"; ok=0
  else
    echo "BOARD tj $t C after a wait of $waited s (the wait ends below 62 C, or at 3600 s)"
    if awk -v t="$t" 'BEGIN{exit !(t >= 65.0)}'; then echo "BOARD FAIL: tj $t C at or above the ceiling 65 C"; ok=0; fi
  fi
  head=$("${G[@]}" rev-parse HEAD)
  if [ -n "$("${G[@]}" status --porcelain)" ] || [ "$head" != "${LAUNCH_BUILD:-unset}" ]; then
    echo "BOARD FAIL: the tree is dirty or HEAD $head is not the launch build ${LAUNCH_BUILD:-unset}"; ok=0
  else echo "BOARD tree clean at the launch build $LAUNCH_BUILD"; fi
  # THE PUSH, before any unit that reads a test file (Ali's one stop)
  is_tau=0; for u in "${TAU_UNITS[@]}"; do [ "$u" = "$NAME" ] && is_tau=1; done
  if [ "$is_tau" = 0 ]; then
    if [ -e "$R/pushed" ]; then echo "BOARD the registration is pushed ($(cat "$R/pushed"))"
    else
      if [ "$MODE" = full ] && ! "${G[@]}" show "$LAUNCH_BUILD:results/NOTES.md" | grep -q "PRE-REGISTRATION: step 5,"; then
        echo "BOARD FAIL: the launch build's NOTES holds no step-5 PRE-REGISTRATION"; ok=0
      elif [ "$MODE" = after ] && ! "${G[@]}" show "$LAUNCH_BUILD:results/NOTES.md" | grep -q "AFTER THE RUN: step 5's chain ended"; then
        echo "BOARD FAIL: the launch build's NOTES holds no step-5 after-run entry"; ok=0
      else
        pushed=""
        for k in $(seq 10); do
          "${G[@]}" fetch -q origin main 2>/dev/null
          remote=$("${G[@]}" ls-remote origin refs/heads/main 2>/dev/null | cut -f1)
          if [ -n "$remote" ] && { [ "$remote" = "$LAUNCH_BUILD" ] || "${G[@]}" merge-base --is-ancestor "$LAUNCH_BUILD" "$remote" 2>/dev/null; }; then
            pushed="origin main at $remote, the launch build $LAUNCH_BUILD its ancestor or itself, $(TS)"; break
          fi
          [ -n "$remote" ] && "${G[@]}" push -q origin "$LAUNCH_BUILD:refs/heads/main" 2>&1 | head -3
          sleep 60
        done
        if [ -n "$pushed" ]; then echo "$pushed" > "$R/pushed"; echo "BOARD the registration is pushed ($pushed)"
        else echo "BOARD FAIL: the launch build is not on origin main after 10 tries; no test file is read"; ok=0; fi
      fi
    fi
  fi
  echo "BOARD spotifyd $(systemctl --user is-active spotifyd 2>/dev/null || true) (recorded, not acted on)"
  [ "$ok" = 1 ] && echo "BOARD OK" || echo "BOARD NOT OK"
} > "$L/board.txt" 2>&1
if ! grep -q "^BOARD OK" "$L/board.txt"; then
  flag="the board routine failed ($(grep -m1 'BOARD FAIL' "$L/board.txt"))"
  echo "ABORT $NAME $(TS): $flag; the driver did not start" | tee -a "$L/abort.txt"
else
  # ---- THE DRIVER under the watchdog, proven attached
  setsid bash "$SNAP/driver.sh" "$MODE" "$NAME" >> "$L/driver.log" 2>&1 < /dev/null &
  DRV=$!
  PYTHONPATH=src ~/.venvs/twl/bin/python src/scripts/thermal_watchdog.py \
    --pid "$DRV" --log "$L/watchdog.log" --summary "$L/watchdog.json" &
  WD=$!
  echo "$WD" > "$L/watchdog.pid"
  watched=""
  for _ in $(seq 20); do
    watched=$(grep -oE "guarding pid [0-9]+" "$L/watchdog.log" 2>/dev/null | tail -1 | awk '{print $3}')
    [ -n "$watched" ] && break
    sleep 1
  done
  cmd=$(tr '\0' ' ' < "/proc/$DRV/cmdline" 2>/dev/null)
  pgid=$(ps -o pgid= -p "$DRV" | tr -d ' ')
  echo "driver pid $DRV pgid $pgid cmd [$cmd]; watchdog pid $WD watches [$watched]"
  if [ "$watched" = "$DRV" ] && [ "$pgid" = "$DRV" ] && [[ "$cmd" == *driver.sh* ]]; then
    echo "$DRV" > "$L/armed"; echo "ARMED $(date -Is)"
    wait "$WD"; wrc=$?; echo "watchdog exit $wrc $(date -Is)"
  else
    echo "NOT ARMED: stopping both" >&2
    kill -TERM -- "-$DRV" 2>/dev/null; kill "$WD" 2>/dev/null; wrc=9
  fi
  rc=$(cat "$L/driver.rc" 2>/dev/null || echo "none")
  if [ "$rc" != 0 ]; then
    flag="the driver's exit $rc, the watchdog's $wrc"
    echo "ABORT $NAME $(TS): $flag" | tee -a "$L/abort.txt"
  fi
fi
T1=$(TS)
# ---- AFTER THE RUN (after.txt), then the unmask
{
  echo "AFTER $NAME $T1; window $T0 to $T1"
  echo "--- driver.rc $(cat "$L/driver.rc" 2>/dev/null || echo none); $(grep -h '^ARMED\|^watchdog exit\|^NOT ARMED' "$L/launch.log" 2>/dev/null | tr '\n' ' ')"
  f=$L/driver_py.log
  [ -f "$f" ] && echo "--- counts in $f: VALIDITY $(grep -c '^VALIDITY' "$f"); STOP $(grep -c '^STOP' "$f"); DONE $(grep -c '^DONE' "$f"); ABORTED $(grep -c '^ABORTED' "$f"); Traceback $(grep -c Traceback "$f")"
  [ -f "$f" ] && grep -h '^DONE' "$f" | sed 's/^/--- /'
  echo "--- driver.log"; sed 's/ orin / [host] /' "$L/driver.log" 2>/dev/null | tail -25
  echo "--- kernel journal in the window"
  journalctl -k --no-pager -o short-iso --since "$T0" --until "$T1" 2>/dev/null | sed 's/ orin / [host] /' | tail -40
  n_oom=$(journalctl -k --no-pager --since "$T0" --until "$T1" 2>/dev/null | grep -ciE 'out of memory|oom-kill|throttl')
  echo "AFTER kernel lines naming OOM or throttling in the window: $n_oom"
  echo "--- system journal in the window, by identifier"
  journalctl --system --no-pager -o json --since "$T0" --until "$T1" 2>/dev/null | ~/.venvs/twl-learn/bin/python -I -c 'import sys,json,collections; c=collections.Counter(json.loads(l).get("SYSLOG_IDENTIFIER","?") for l in sys.stdin); print(dict(c))'
  echo "--- swaps now"; cat /proc/swaps
  echo "AFTER swap used now: $(awk 'NR > 1 {s += $4} END {print s + 0}' /proc/swaps) kB"
  echo "--- tree"; "${G[@]}" status --short | head; "${G[@]}" rev-parse HEAD
  if sudo -n /bin/systemctl unmask fwupd-refresh.timer fwupd.service > /dev/null 2>&1; then echo "UNMASK fwupd unmasked $(TS)"
  else echo "UNMASK FAIL: fwupd still masked $(TS)"; fi
} > "$L/after.txt" 2>&1
n=$(grep -oE 'OOM or throttling in the window: [0-9]+' "$L/after.txt" | awk '{print $NF}')
[ "${n:-0}" != 0 ] && extra=" (after.txt: $n kernel lines naming OOM or throttling)"
exit 0
