---
name: run
description: "Use only when Ali says GO for a measured run (Ali starts it with /run; on a GO given in words, read this file before acting), meaning a run whose numbers can enter NOTES, a score or a claim (file-playback passes, live-mic passes, soaks). Covers the preconditions, the fence, the driver, the checks after the run and the void rule. Never for offline scripts that only read existing logs."
disable-model-invocation: true
---

# Run a measured pass

GO is given per run. A run longer than 30 minutes needs Ali's approval first
(CLAUDE.md §6).

## Standing state (check NOTES for anything later)

- MEASUREMENT IS FROZEN since 2026-10-13 13:03 ("PASS 1r SCORED: ... MEASUREMENT
  FROZEN"): no further claim-bearing run. Pass 9 (live mic, descriptive) is the
  approved exception. Any other measured run needs Ali to lift the freeze for
  it, recorded in NOTES, before launch.
- Pass 9 is paused at Ali's instruction of 2026-11-18 (recorded under
  "2026-11-16 — Half-duplex TEST runs (unscored): the second passes; pass 9
  paused before run 1"). It restarts at run 1, NOPARTIAL, block A, under the
  half-duplex amendment, when Ali says so.

## Before launch: every box ticked, or do not launch

- The pass is registered (`preregister` skill), committed and pushed, with its
  scorer committed if it has one.
- The tree is clean and `make check` is green on the build that will run. The
  driver refuses a dirty tree. Record the build's commit.
- Nothing else is running: no `run_reactive.py`, no soak. The backup timer
  skips itself during a run. `results/raw/.run.lock` is free.
- The board: tj < 65 C (a soak refuses to start above that), power mode
  MAXN_SUPER, `--clocks` on the command line, no swap in use.
- The run is a systemd user unit (below), never a process of a session or of
  a harness background task: lingering is on, so it outlives a dropped
  session (the 2026-11-24 relabel was killed by a session teardown).
- The box routine below is done: twl-llama, the swap routine, the fwupd mask.
- Live mic only: Ali is at the box with the room quiet. The noise floor is
  logged once. The config sets the room speaker (`pulse_sink`) and
  `half_duplex_tail_ms: 500`. Ali has the reading sheet
  (`results/pass9_reading_sheet.txt` for pass 9).

## The driver: snapshot, then exec

Never run a long script from `src/`. Copy the driver into
`results/raw/script_snapshots/` and run the copy: bash reads a script by byte
offset, and an edit to the running file executes fragments of lines (the
96.8 C incident, 2026-09-15). Every soak runs under
`src/scripts/thermal_watchdog.py`, started before the load and guarding by pid.

The shape of a measured driver, from `results/raw/script_snapshots/day9_common.sh`,
with the log directory moved under `results/raw/` so it survives a reboot:

```bash
set -u
cd /home/ali/think-while-listening
COMMIT=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain)" ]; then echo "REFUSING: tree is dirty" >&2; exit 1; fi
LOG=results/raw/run_logs/<YYYYMMDD>
mkdir -p "$LOG"
go() {  # tag, then run_reactive args
  local tag=$1; shift
  echo "=== $tag $(date -Is) build $COMMIT ==="
  PYTHONPATH=src ~/.venvs/twl/bin/python src/scripts/run_reactive.py \
    --watchdog --clocks --yes --warmup-turns 0 --gate-quiet-ms 3000 "$@" \
    --notes "<day> $tag build $COMMIT" > "$LOG/$tag.log" 2>&1
  grep -E "^run dir:|^turns:|VAD SPLITS|ABORTING|RUN INVALID|Traceback" "$LOG/$tag.log" || true
}
```

Launch it in the background. For a live run, "pipeline is now ready" in the
log is the moment to tell Ali to start: that one line is read once, as part
of the launch (Ali, 2026-11-30, (a)). Then the one message (below) and
silence.

## Launching as a user unit (since 3b05cd8)

A gitignored launcher/driver snapshot pair in `results/raw/script_snapshots/`
(copied from the last run's pair, its diff read before launch). The launcher
arms `thermal_watchdog.py` on the driver's pid, writes `ARMED`, starts the
driver with `setsid`, and restarts twl-llama after a full run that stopped it.
A smoke first, waited on and read after its unit exits (its VALIDITY lines, no
STOP line, its header); then the full run, not waited on:

```bash
L=results/raw/run_logs/<name>_smoke; mkdir -p "$L"
systemd-run --user --slice=twl.slice --unit=twl-<name>-smoke --collect --wait \
  --working-directory=/home/ali/think-while-listening \
  /bin/bash -c "exec bash results/raw/script_snapshots/<name>_launch.sh smoke >> $L/launch.log 2>&1 < /dev/null"
```

A driver monitor's "STOP: the watchdog ... is gone" after "=== done" is the
monitor's poll during the twl-llama start: expected, it stops nothing.

## The box routine, before the smoke (every measured run)

- twl-llama (the thesis's server, :8093) stopped: `bash src/scripts/llama_server.sh stop`.
- THE SWAP ROUTINE (Ali's GO of 97628c5): tell Ali "Clear swap now"; he runs
  `sudo swapoff -a && sudo swapon -a`, and the smoke follows his "swap
  cleared". Read: `/proc/swaps` shows 0 used; `swapon --show` lists only
  `/swapfile` (zram off); the kernel journal's "Adding ... swap on
  /swapfile" at his time is its only swap line.
- THE FWUPD MASK (Ali's HARDEN 4, NOTES "2026-12-03 — DECISIONS on 02cc328
  (Ali)", reading 2): with the swap routine Ali runs
  `sudo systemctl mask --now fwupd-refresh.timer fwupd.service`; the board
  reads both "masked" (`systemctl is-enabled`) and fwupd.service inactive.
  After the run's checks he unmasks them
  (`sudo systemctl unmask fwupd-refresh.timer fwupd.service`). The OS's
  firmware-metadata refresh started inside three measured runs (247e022),
  and its daemon stays resident; it is D-Bus-activated, so a stop without the
  mask lasts only until a client calls it.
- The run lock free (`flock -n results/raw/.run.lock`), spotifyd up, tj below
  65 C, the tree clean at the launch build with `make check` green.
- The message's HH:MM: the launch plus the expected run time plus the
  twl-llama start, rounded up to the minute.

## The fence — "NO WRITES TO THE REPO AND NO PROCESSES, until run_complete is written"

From launch to teardown, nothing else runs on the box: no edits under the
repository, no builds, no tests, no git, no analysis, no "quick" parse.
- A change to code or config, or a process, under a running arm VOIDS that run
  (2026-10-06 — P5 RUN VOIDED BY MY OWN COMPUTE ON THE BOX).
- A lesser breach is reported with the run. The headline is the
  fence-compliant figure, with the affected repetition dropped; the full pass
  is the sensitivity line ('CORRECTION to "PASS 1r SCORED"', 2026-10-13).
Neither is ever hidden.

Ali's standing rule, effective 2026-11-30 (NOTES, 3d493e0): "during a
measured run you do nothing on the box and nothing in the repository or the
scratchpad — no reads, no edits, no drafts. One message "running until
HH:MM", then silence until the unit exits." As recorded there:
- No wait process either: after the launch message, end the turn. (The
  rule's consequence: every read, check and draft is done before the full
  run's launch.)
- If Ali writes before HH:MM, answer without touching the box. After HH:MM,
  the first act is to read whether the unit has exited; if it has not, say
  so and stop.
- The time cannot be read without touching the box. A message from Ali
  asking for the result is his word that HH:MM has passed (his 2 (b),
  2026-12-01): the after-run checks begin on it, the first act as above. Any
  other message is answered without touching the box, as before (its time
  cannot be read).
- The launcher's ARMED line is read with the after-run checks, once the
  unit has exited (the launcher stops both processes itself if the watchdog
  is not armed).

## After the run

THE FENCE CHECK (since f6f2ac8). Its window runs from the full run's launch to
the watchdog's exit. Each read is marked "read by hand" in the entry.
- Before any git command: `stat -c '%y' .git` (the driver's start touches it).
- `find . -path ./.git -prune -o -type f -newermt START ! -newermt END -print`
  lists only the run's own logs and output and the run lock; after the window,
  only the watchdog's files, `launch.log` and `results/raw/llama-server.log`
  (the twl-llama start), until the checks.
- `find .git -newermt START ! -newermt END` lists only `.git` itself;
  `.git/index` and `HEAD` predate the launch.
- The scratchpad: no file newer than the launch.
- The journals over the window: the kernel's (no OOM, throttle or swap
  line); the user journal (the unit's start and its sudo lines only); the
  system journal counted by identifier (no extension, login-session or fwupd
  line: the mask held);
  the unit's "Consumed ... CPU time" line.
- `/proc/swaps`; `ps` for the driver's process group; the output's header,
  line count and sha256.
Anything else that changed in the window is reported with the run, as the
fence rule says.


- Read the driver's grep lines: `run dir`, `turns`, `VAD SPLITS`, `ABORTING`,
  `RUN INVALID`, any traceback.
- Turns are checked against the files' ground truth, not the pipeline's count.
  A turn mismatch, swap activity, an OOM or a thermal throttle makes the run
  INVALID.
- Every run with partials reports its in-flight-at-endpoint rate.
- A live half-duplex run writes `half_duplex.json`. "RUN INVALID" there means
  replies played and no mute interval was recorded.

## Void runs

A run voided by an invariant is reported with its cause and NOT re-run unless
the registration or an amendment says so. Its directory stays in
`results/raw`, labelled void in NOTES. No number from it enters any analysis.
The NOTES heading (the `notes` skill):

```
## YYYY-MM-DD — PASS N RUN M VOID (<cause, in words>)
```

## Record

Every run's id goes into NOTES the same day: arm, set, reps, build, time span,
turns and invalid turns. Then the `score` skill, once, as registered.
