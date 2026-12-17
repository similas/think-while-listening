#!/usr/bin/env bash
# Step 5's chain: ONE UNIT'S WORK, started by launch.sh under the thermal
# watchdog (run the snapshot only). Usage: driver.sh MODE NAME. It writes its
# exit code to driver.rc; the python's lines go to driver_py.log.
# A RESTART (a unit started again by hand): commit_labels.py resumes from its
# checkpoint; a relabel or a loop does not resume, so its earlier partial
# output is moved aside and it starts over, and says so.
set -u
cd /home/ali/think-while-listening
MODE=${1:?smoke or full}; NAME=${2:?unit}
R=results/raw/run_logs/step5_${MODE}; L=$R/$NAME
for _ in $(seq 60); do [ -e "$L/armed" ] && break; sleep 1; done
if [ ! -e "$L/armed" ] || [ "$(cat "$L/armed")" != "$$" ]; then
  echo "REFUSING: the watchdog is not armed on pid $$" >&2; echo 3 > "$L/driver.rc"; exit 3
fi
if [ -n "$(git status --porcelain)" ]; then echo "REFUSING: tree is dirty" >&2; echo 1 > "$L/driver.rc"; exit 1; fi
echo "=== step 5 $MODE $NAME $(date -Is) build $(git rev-parse HEAD) pid $$ ==="
WD0=$(cat "$L/watchdog.pid" 2>/dev/null)
( while kill -0 "$WD0" 2>/dev/null; do sleep 10; done
  echo "STOP: the watchdog (pid $WD0) is gone ($(date -Is))"; kill -TERM -- "-$$" ) &
PY=(env PYTHONPATH=src ~/.venvs/twl-learn/bin/python)
GO="Ali's STEP 5 of 2026-12-17: \"Standing GO for everything below: the corpus downloads (about 1 GB), runs over 30 minutes, and the registration.\""
M1=results/raw/step2/v3_m1; M2=results/raw/step2/v3_m2; CFG=L15_R600_text
if [ "$MODE" = smoke ]; then
  export TWL_STEP5=smoke
  CL=results/raw/commit_labels/step5_smoke; OUT=results/raw/step5_smoke
  mkdir -p "$OUT"
  TAUSET=$OUT/smoke-tau3.json; DCSET=$TAUSET; DOSET=$TAUSET
  DCLAB=$CL/tau; DOLAB=$CL/tau; DCANCH=$R/anchors-tau.log; DOANCH=$R/anchors-tau.log
  if [ ! -e "$TAUSET" ]; then  # the tau set's first three files: never a test file
    "${PY[@]}" -c 'import json,sys; d=json.load(open(sys.argv[1])); d["set"]="smoke-tau3"; d["held_out"]=d["held_out"][:3]; open(sys.argv[2],"w").write(json.dumps(d, indent=1)+"\n")' results/step5/sets/tau-dev-clean.json "$TAUSET"
  fi
else
  CL=results/raw/commit_labels/step5; OUT=results/raw/step5
  TAUSET=results/step5/sets/tau-dev-clean.json
  DCSET=results/step5/sets/test-dev-clean.json; DOSET=results/step5/sets/test-dev-other.json
  DCLAB=$CL/test-dev-clean; DOLAB=$CL/test-dev-other
  DCANCH=$R/anchors-dc.log; DOANCH=$R/anchors-do.log
fi
mkdir -p "$OUT"
tau_of() { awk -v s="s$1" '$1 == s {print $2}' "$OUT/tau.txt" 2>/dev/null; }
aside() {  # a relabel's or loop's earlier output: moved, never resumed
  local f
  for f in "$@"; do
    if [ -e "$f" ]; then
      mv "$f" "$f.aborted-$(date +%Y%m%d%H%M%S)"
      echo "RESTART: $f existed (an earlier attempt); moved aside; this unit starts over"
    fi
  done
}
loop() {  # loop SET LABELS ANCHORS SEED OUTDIR
  local t; t=$(tau_of "$4")
  if [ -z "$t" ]; then echo "STOP: no tau for seed $4 in $OUT/tau.txt"; return 4; fi
  aside "$5/closed_loop.jsonl"
  "${PY[@]}" src/scripts/step2_closed_loop.py --models "$M2" --config "$CFG" --seed "$4" \
    --tau "$t" --v3 --anchors "$3" --tau-log "$R/tau.log" \
    --train-log results/raw/run_logs/20261209_v3_fit2/train.log \
    --set "$1" --labels "$2" --out "$5" --log "$L/closed_loop.log"
}
score() {  # score SET LABELS ANCHORS LOG RUN...
  local set=$1 lab=$2 anch=$3 log=$4; shift 4
  "${PY[@]}" src/scripts/step2_v2_score.py --v3 --set "$set" --labels "$lab" --runs "$@" \
    --tau-log "$R/tau.log" --anchors "$anch" --log "$log"
}
run() {
  case "$NAME" in
    labels-tau) "${PY[@]}" src/scripts/commit_labels.py --corpus librispeech-dev-clean \
        --set "$TAUSET" --out "$CL/tau" --approved "$GO" ;;
    anchors-tau) "${PY[@]}" src/scripts/step2_anchors.py --labels "$CL/tau" \
        --corpus librispeech-dev-clean --held-out "$TAUSET" --log "$R/anchors-tau.log" ;;
    relabel-tau)
      aside "$CL/tau_onpolicy"
      "${PY[@]}" src/scripts/step2_relabel.py --models "$M1" --config "$CFG" --seed 0 --tau 0.51 \
        --v3 --tau-log results/raw/run_logs/20261209_v3_tau2/tau.log \
        --train-log results/raw/run_logs/20261209_v3_fit1/train.log \
        --set "$TAUSET" --labels "$CL/tau" --out "$CL/tau_onpolicy" --log "$L/relabel.log" ;;
    tau)
      rm -f "$OUT/tau.txt"
      "${PY[@]}" src/scripts/step2_v2_tau.py --models "$M2" --config "$CFG" --seeds 0 1 2 \
        --stream "$CL/tau_onpolicy" librispeech-dev-clean.onpolicy --set "$TAUSET" \
        --anchors "$R/anchors-tau.log" --v3 --log "$R/tau.log" || return $?
      # THE VALUE, written before the first test loop: each seed's TAU line, copied
      grep -oE "^TAU ${CFG}_s[0-9]+: tau [0-9.]+" "$R/tau.log" \
        | sed -E "s/^TAU ${CFG}_(s[0-9]+): tau /\1 /" > "$OUT/tau.txt"
      echo "TAU FILE $OUT/tau.txt:"; cat "$OUT/tau.txt"
      [ -n "$(tau_of 0)" ] ;;
    labels-dc) "${PY[@]}" src/scripts/commit_labels.py --corpus librispeech-dev-clean \
        --set "$DCSET" --out "$DCLAB" --approved "$GO" ;;
    labels-do) "${PY[@]}" src/scripts/commit_labels.py --corpus librispeech-dev-other \
        --set "$DOSET" --out "$DOLAB" --approved "$GO" ;;
    anchors-dc) "${PY[@]}" src/scripts/step2_anchors.py --labels "$DCLAB" \
        --corpus librispeech-dev-clean --held-out "$DCSET" --log "$DCANCH" ;;
    anchors-do) "${PY[@]}" src/scripts/step2_anchors.py --labels "$DOLAB" \
        --corpus librispeech-dev-other --held-out "$DOSET" --log "$DOANCH" ;;
    loop-dc-s[0-2]) loop "$DCSET" "$DCLAB" "$DCANCH" "${NAME: -1}" "$OUT/loop-dc-s${NAME: -1}" ;;
    loop-do-s[0-2]) loop "$DOSET" "$DOLAB" "$DOANCH" "${NAME: -1}" "$OUT/loop-do-s${NAME: -1}" ;;
    score-primary)
      local rc=0
      score "$DCSET" "$DCLAB" "$DCANCH" "$R/score-dc-primary.log" "$OUT/loop-dc-s0/closed_loop.jsonl" || rc=$?
      if [ "$MODE" = full ]; then
        score "$DOSET" "$DOLAB" "$DOANCH" "$R/score-do-primary.log" "$OUT/loop-do-s0/closed_loop.jsonl" || rc=$?
      fi
      "${PY[@]}" src/scripts/step5_report.py --out "$OUT/PRIMARY.md" \
        --title "Step 5 PRIMARY ($MODE): v3 (M'(2) seed 0) against LA-2, per set" \
        --set dev-clean "$R/score-dc-primary.log" "$DCANCH" \
        --set dev-other "$R/score-do-primary.log" "$DOANCH" > /dev/null || rc=$?
      return $rc ;;
    score-robust)
      local rc=0 k
      score "$DCSET" "$DCLAB" "$DCANCH" "$R/score-dc-robust.log" \
        $(for k in 0 1 2; do echo "$OUT/loop-dc-s$k/closed_loop.jsonl"; done) || rc=$?
      score "$DOSET" "$DOLAB" "$DOANCH" "$R/score-do-robust.log" \
        $(for k in 0 1 2; do echo "$OUT/loop-do-s$k/closed_loop.jsonl"; done) || rc=$?
      "${PY[@]}" src/scripts/step5_report.py --out "$OUT/ROBUSTNESS.md" \
        --title "Step 5 ROBUSTNESS ($MODE): M'(2) seeds 0, 1 and 2 (seed 0 the verdict's; 1 and 2 do not enter it)" \
        --set dev-clean "$R/score-dc-robust.log" "$DCANCH" \
        --set dev-other "$R/score-do-robust.log" "$DOANCH" > /dev/null || rc=$?
      return $rc ;;
    *) echo "REFUSING: unit $NAME"; return 2 ;;
  esac
}
run >> "$L/driver_py.log" 2>&1 &
GEN=$!
if [ "$(ps -o pgid= -p "$GEN" | tr -d ' ')" != "$$" ]; then
  echo "STOP: driver $GEN is not in process group $$"; kill "$GEN"; echo 5 > "$L/driver.rc"; exit 5
fi
echo "step 5 $NAME: work pid $GEN, pgid $$ ($(date -Is))"
wait "$GEN"; rc=$?
grep -E "^VALIDITY|^STOP|^DONE|^SMOKE|^ABORTED|^RESTART|^TAU|^LABELS|^COST|Traceback" "$L/driver_py.log" | tail -14
echo "$rc" > "$L/driver.rc"
if [ "$rc" -ne 0 ]; then echo "STOP: the work exited $rc ($(date -Is))"; exit "$rc"; fi
echo "=== done $(date -Is) ==="
