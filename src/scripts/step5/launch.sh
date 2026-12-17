#!/usr/bin/env bash
# Step 5's chain (Ali's STEP 5 of 2026-12-17): ONE UNIT. Run the snapshot
# (results/raw/script_snapshots/step5/), never this file. Usage: launch.sh MODE NAME
#   MODE: smoke (three tau files, never a test file) or full; NAME: a unit of $ORDER.
# In order: the board routine (board.txt); the driver in its own session under
# the thermal watchdog, PROVEN attached (as every unit since 2026-11-25); the
# after-run checks and the unmask (after.txt); the unit's line in chain.log;
# then the next unit of ORDER is started as its own transient user unit in
# twl.slice, whatever this one's outcome: a failed or invalid unit writes its
# abort record and is FLAGGED, and nothing is rerun.
set -u
cd /home/ali/think-while-listening
MODE=${1:?smoke or full}; NAME=${2:?unit}
SNAP=results/raw/script_snapshots/step5
R=results/raw/run_logs/step5_${MODE}; L=$R/$NAME
mkdir -p "$L"; rm -f "$L/armed" "$L/driver.rc"
source "$SNAP/order.sh"  # ORDER_full, ORDER_smoke, LAUNCH_BUILD
eval "ORDER=(\"\${ORDER_${MODE}[@]}\")"
TS() { date '+%Y-%m-%d %H:%M:%S'; }
T0=$(TS)
echo "UNIT $NAME START $T0 (twl-s5-$NAME-$MODE)" >> "$R/chain.log"
flag=""
# ---- THE BOARD, before the driver (board.txt)
{
  echo "BOARD $NAME $(TS)"
  ok=1
  if systemctl --user is-active --quiet twl-llama || pgrep -f llama-server > /dev/null; then
    echo "BOARD FAIL: twl-llama or a llama-server process is running (it stays stopped)"; ok=0
  else echo "BOARD twl-llama stopped, no llama-server process"; fi
  if sudo -n /sbin/swapoff -a && sudo -n /sbin/swapon -a; then echo "BOARD swap cleared (swapoff -a, swapon -a)"
  else echo "BOARD FAIL: swap not cleared"; ok=0; fi
  if grep -q zram /proc/swaps; then echo "BOARD FAIL: zram in /proc/swaps"; ok=0; else echo "BOARD zram off"; fi
  cat /proc/swaps | sed 's/^/BOARD swaps: /'
  if sudo -n /bin/systemctl mask --now fwupd-refresh.timer fwupd.service > /dev/null 2>&1; then echo "BOARD fwupd masked"
  else echo "BOARD FAIL: fwupd not masked"; ok=0; fi
  tj() { PYTHONPATH=src ~/.venvs/twl-learn/bin/python -c 'from twl.telemetry import read_tj_c; print(f"{read_tj_c():.1f}")'; }
  t=$(tj); waited=0
  while awk -v t="$t" 'BEGIN{exit !(t >= 62.0)}' && [ "$waited" -lt 3600 ]; do sleep 30; waited=$((waited + 30)); t=$(tj); done
  echo "BOARD tj $t C after a wait of $waited s (the wait ends below 62 C, or at 3600 s)"
  if awk -v t="$t" 'BEGIN{exit !(t >= 65.0)}'; then echo "BOARD FAIL: tj $t C at or above the ceiling 65 C"; ok=0; fi
  head=$(git rev-parse HEAD)
  if [ -n "$(git status --porcelain)" ] || [ "$head" != "$LAUNCH_BUILD" ]; then
    echo "BOARD FAIL: the tree is dirty or HEAD $head is not the launch build $LAUNCH_BUILD"; ok=0
  else echo "BOARD tree clean at the launch build $LAUNCH_BUILD"; fi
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
  for f in "$L"/driver_py.log; do
    [ -f "$f" ] && echo "--- counts in $f: VALIDITY $(grep -c '^VALIDITY' "$f"); STOP $(grep -c '^STOP' "$f"); DONE $(grep -c '^DONE' "$f"); ABORTED $(grep -c '^ABORTED' "$f"); Traceback $(grep -c Traceback "$f")"
  done
  echo "--- driver.log"; sed 's/ orin / [host] /' "$L/driver.log" 2>/dev/null | tail -25
  echo "--- kernel journal in the window"
  journalctl -k --no-pager -o short-iso --since "$T0" --until "$T1" 2>/dev/null | sed 's/ orin / [host] /' | tail -40
  echo "--- system journal in the window, by identifier"
  journalctl --system --no-pager -o json --since "$T0" --until "$T1" 2>/dev/null | ~/.venvs/twl-learn/bin/python -I -c 'import sys,json,collections; c=collections.Counter(json.loads(l).get("SYSLOG_IDENTIFIER","?") for l in sys.stdin); print(dict(c))'
  echo "--- swaps now"; cat /proc/swaps
  echo "--- tree"; git --no-optional-locks status --short | head; git --no-optional-locks rev-parse HEAD
  if sudo -n /bin/systemctl unmask fwupd-refresh.timer fwupd.service > /dev/null 2>&1; then echo "UNMASK fwupd unmasked $(TS)"
  else echo "UNMASK FAIL: fwupd still masked $(TS)"; fi
} > "$L/after.txt" 2>&1
if [ -n "$flag" ]; then echo "UNIT $NAME FLAGGED $T1: $flag" >> "$R/chain.log"
else echo "UNIT $NAME OK $T1" >> "$R/chain.log"; fi
# ---- THE NEXT UNIT, whatever this one's outcome
next=""; for i in "${!ORDER[@]}"; do [ "${ORDER[$i]}" = "$NAME" ] && next=${ORDER[$((i + 1))]:-}; done
if [ -n "$next" ]; then
  mkdir -p "$R/$next"
  systemd-run --user --slice=twl.slice --unit="twl-s5-$next-$MODE" --collect \
    --working-directory=/home/ali/think-while-listening /bin/bash -c \
    "exec bash $SNAP/launch.sh $MODE $next >> $R/$next/launch.log 2>&1 < /dev/null" \
    && echo "UNIT $next STARTED BY $NAME $(TS)" >> "$R/chain.log" \
    || echo "CHAIN BROKEN: twl-s5-$next-$MODE did not start $(TS)" >> "$R/chain.log"
else
  echo "CHAIN END $MODE $(TS)" >> "$R/chain.log"
fi
