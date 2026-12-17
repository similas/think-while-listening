#!/usr/bin/env bash
# Step 5's progress, read-only: the chain's log, the running unit, its last progress line.
cd /home/ali/think-while-listening
M=${1:-full}; R=results/raw/run_logs/step5_$M
cat "$R/chain.log" 2>/dev/null || echo "no chain.log in $R"
systemctl --user list-units --all --no-legend 'twl-s5-*' 2>/dev/null
u=$(grep '^UNIT .* START' "$R/chain.log" 2>/dev/null | tail -1 | awk '{print $2}')
[ -n "$u" ] && { echo "--- $u, last lines:"; tail -n 3 "$R/$u/driver_py.log" 2>/dev/null | cut -c1-200; }
