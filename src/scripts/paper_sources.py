"""Where every number in the paper comes from: one registry, read by the tables
and by results/RESULTS.md.

A SOURCE is one scorer invocation over named runs, run as a subprocess exactly
as a reader would type it. A CLAIM is one line of that scorer's output, found
by a pattern that must match exactly once, plus the NOTES heading that records
it. Nothing here computes a number: a claim's value is the scorer's own line,
quoted. A pattern that stops matching, or matches twice, is an error -- the
paper must not silently cite a line that has moved.

Run ids are those NOTES gives for each pass; every invocation below was checked
to reproduce the headline its entry records (2026-10-13).
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = "results/raw/reactive"
MULTI = "results/raw/spoken_mqa/multi_step_reasoning-seed20260922"
DEV = "results/raw/audio/sixteen"


# The learned committer (thesis chapter 6): step 1's anchors, step 2's loops and
# v2's and v3's three verdict loops, each scorer invoked as its NOTES entry records it,
# without --log, so a regeneration never rewrites a recorded log.
STEP2 = "results/raw/step2"
LABELS = "results/raw/commit_labels"
ANCHORS = "results/raw/run_logs/20261124_step2_anchors/anchors.log"
TAU4 = "results/raw/run_logs/20261201_v2_tau4/tau.log"
HELD_OUT = f"{STEP2}/retrained/manifest.json"
ONPOL = "librispeech-test-clean.onpolicy"
TAU3 = "results/raw/run_logs/20261209_v3_tau3/tau.log"
V3LOGS = "results/raw/run_logs/20261209_v3"


def _runs(*ids: str) -> tuple[str, ...]:
    return tuple(f"{RAW}/reactive-{i}" for i in ids)


@dataclass(frozen=True)
class Source:
    script: str
    args: tuple[str, ...] = ()
    # The scorer's interpreter: ~/.venvs/<venv>/bin/python when set, else the one
    # running this registry. The learned committer's scorers need twl-learn's
    # pyarrow and lightgbm, which the paper's venv does not carry.
    venv: str = ""
    # results/raw paths the scorer reads through its inputs' headers or manifests (a run's
    # model file, a model's lineage of label streams) or by a default argument, not on its
    # command line. The release manifest lists them with the command line's inputs.
    reads: tuple[str, ...] = ()

    @property
    def runs(self) -> tuple[str, ...]:
        return tuple(Path(a).name for a in self.args if a.startswith(RAW))

    def command(self) -> str:
        cmd = shlex.join(["src/scripts/" + self.script, *self.args])
        return f"PYTHONPATH=src ~/.venvs/{self.venv}/bin/python {cmd}" if self.venv else cmd


P2K_MULTI_STOP = _runs("20261008-103300-abd218", "20261008-121644-d2b5ad", "20261008-125425-f94b44")
P2K_MULTI_NOP = _runs("20261008-110545-1f7989", "20261008-114351-9ae173", "20261008-132718-54285c")
P2K_DEV_STOP = _runs("20261008-113854-585574", "20261008-125153-9aab0d", "20261008-140024-eda306")
P2K_DEV_NOP = _runs("20261008-114121-6c121f", "20261008-124928-58fcc2", "20261008-140252-12b836")
PASS6 = _runs("20261009-120309-a4f48d")
PASS8 = _runs("20261009-105401-6ac01d", "20261009-112837-d4ef5e")

SOURCES: dict[str, Source] = {
    "figs": Source("paper_figures.py", ("--only", "1,2", "--print-only")),
    # Step 2's retrained model, its guarded closed loop (NOTES 2026-11-25, a6ac6d5).
    "step2_loop": Source(
        "step2_closed_loop_score.py",
        (
            "--run",
            f"{STEP2}/closed_loop_retrained/closed_loop.jsonl",
            "--score",
            "results/raw/run_logs/20261125_step2_score_retrained/step2_score.log",
            "--anchors",
            ANCHORS,
            "--retrained",
        ),
        venv="twl-learn",
        reads=(f"{STEP2}/retrained", f"{LABELS}/num"),
    ),
    # Run (2)'s P and stop records, read (NOTES 2026-11-30).
    "stop_reading": Source(
        "step2_stop_reading.py",
        (
            "--run2",
            f"{STEP2}/closed_loop_rerun/closed_loop.jsonl",
            "results/raw/run_logs/20261127_closed_loop_rerun_full/driver.log",
            "--segments",
            f"{STEP2}/closed_loop_segments/closed_loop.jsonl",
        ),
        venv="twl-learn",
        # run (2)'s header names the loop it reproduces
        reads=(f"{STEP2}/closed_loop_retrained/closed_loop.jsonl",),
    ),
    # v2's three verdict loops, scored as 3e24303 fixed it (NOTES 2026-12-02, 02cc328).
    "v2_score": Source(
        "step2_v2_score.py",
        (
            "--runs",
            f"{STEP2}/v2_loop_s0/closed_loop.jsonl",
            f"{STEP2}/v2_loop_s1/closed_loop.jsonl",
            f"{STEP2}/v2_loop_s2/closed_loop.jsonl",
            "--tau-log",
            TAU4,
            "--anchors",
            ANCHORS,
        ),
        venv="twl-learn",
        # each loop's model file, M(3)'s lineage (the models before it and their streams),
        # and the selection set's label files (--labels' default)
        reads=(
            f"{LABELS}/num",
            f"{STEP2}/v2_m3",
            f"{STEP2}/v2_m2",
            f"{STEP2}/v2_m1",
            f"{STEP2}/retrained",
            f"{LABELS}/onpolicy",
            f"{LABELS}/v2_s1",
            f"{LABELS}/v2_s2",
            f"{LABELS}/v2_s3",
        ),
    ),
    # v2's convergence on |gap|, as 3e24303 fixed it (NOTES 2026-12-02, 02cc328).
    "v2_conv": Source(
        "step2_v2_convergence.py",
        (
            "--config",
            "L15_R600_text",
            "--held-out",
            HELD_OUT,
            "--gap",
            "M(0)",
            f"{STEP2}/retrained",
            "0",
            f"{LABELS}/num",
            "librispeech-test-clean",
            f"{LABELS}/v2_s1",
            "--gap",
            "M(1)",
            f"{STEP2}/v2_m1",
            "0",
            f"{LABELS}/v2_s1",
            ONPOL,
            f"{LABELS}/v2_s2",
            "--gap",
            "M(2)",
            f"{STEP2}/v2_m2",
            "0",
            f"{LABELS}/v2_s2",
            ONPOL,
            f"{LABELS}/v2_s3",
            "--gap",
            "M(3)",
            f"{STEP2}/v2_m3",
            "2",
            f"{LABELS}/v2_s3",
            ONPOL,
            f"{LABELS}/v2_s4",
        ),
        venv="twl-learn",
    ),
    # v3's three verdict loops, scored as 03f7e55 records (NOTES 2026-12-09, V3 SCORED).
    "v3_score": Source(
        "step2_v2_score.py",
        (
            "--v3",
            "--runs",
            f"{STEP2}/v3_loop_s0/closed_loop.jsonl",
            f"{STEP2}/v3_loop_s1/closed_loop.jsonl",
            f"{STEP2}/v3_loop_s2/closed_loop.jsonl",
            "--tau-log",
            TAU3,
            "--anchors",
            ANCHORS,
        ),
        venv="twl-learn",
        # each loop's model file and its fit's train log, M'(2)'s lineage (M'(1), M'(0) =
        # v2's M(3), their relabels S'(1), S'(2) and the train logs those name), M(3)'s
        # on-policy rows M'(2) was fit on, and the selection set's label files (--labels'
        # default)
        reads=(
            f"{LABELS}/num",
            f"{STEP2}/v3_m2",
            f"{STEP2}/v3_m1",
            f"{STEP2}/v2_m3",
            f"{LABELS}/onpolicy",
            f"{LABELS}/v2_s1",
            f"{LABELS}/v2_s2",
            f"{LABELS}/v2_s3",
            f"{LABELS}/v3_s1",
            f"{LABELS}/v3_s2",
            f"{V3LOGS}_fit1/train.log",
            f"{V3LOGS}_fit2/train.log",
        ),
    ),
    # v3's convergence on |gap|, as 03f7e55 records (NOTES 2026-12-09, V3 SCORED).
    "v3_conv": Source(
        "step2_v2_convergence.py",
        (
            "--v3",
            "--held-out",
            HELD_OUT,
            "--gap",
            "M'(0)",
            f"{STEP2}/v2_m3",
            "1",
            f"{LABELS}/v2_s3",
            ONPOL,
            f"{LABELS}/v3_s1",
            "--gap",
            "M'(1)",
            f"{STEP2}/v3_m1",
            "0",
            f"{LABELS}/v3_s1",
            ONPOL,
            f"{LABELS}/v3_s2",
            "--gap",
            "M'(2)",
            f"{STEP2}/v3_m2",
            "0",
            f"{LABELS}/v3_s2",
            ONPOL,
            f"{LABELS}/v3_s3",
        ),
        venv="twl-learn",
        # the tau logs and train logs the relabels' headers name, and M(3)'s on-policy
        # rows each model's manifest lists
        reads=(
            "results/raw/run_logs/20261208_v3_tau1/tau.log",
            f"{V3LOGS}_tau2/tau.log",
            TAU3,
            f"{V3LOGS}_fit1/train.log",
            f"{V3LOGS}_fit2/train.log",
            f"{LABELS}/onpolicy",
            f"{LABELS}/v2_s1",
            f"{LABELS}/v2_s2",
        ),
    ),
    # v3's attribution loops A1-A3 against its verdict loop, run on 34c4925 as 9bb42b8
    # records (NOTES 2026-12-10, V3 ATTRIBUTION SCORED); descriptive, no prediction.
    "v3_attr": Source(
        "v3_attribution_score.py",
        (
            "--comparator",
            f"{STEP2}/v3_loop_s0/closed_loop.jsonl",
            "--lookback",
            f"{STEP2}/v3_attr_lookback/closed_loop.jsonl",
            "--prompt",
            f"{STEP2}/v3_attr_prompt/closed_loop.jsonl",
            "--dedup",
            f"{STEP2}/v3_attr_dedup/closed_loop.jsonl",
            "--repro-smoke",
            f"{STEP2}/v3_attr_repro_smoke/closed_loop.jsonl",
            "--comparator-smoke",
            f"{STEP2}/v3_loop_s0_smoke/closed_loop.jsonl",
            "--tau-log",
            TAU3,
            "--anchors",
            ANCHORS,
            "--score-log",
            "results/raw/run_logs/20261209_v3_score/score.log",
        ),
        venv="twl-learn",
        # as v3_score's: the comparator's model file and its fit's train log, M'(2)'s lineage
        # (its models, relabels and their train logs), and the selection set's label files
        reads=(
            f"{LABELS}/num",
            f"{STEP2}/v3_m2",
            f"{STEP2}/v3_m1",
            f"{STEP2}/v2_m3",
            f"{LABELS}/onpolicy",
            f"{LABELS}/v2_s1",
            f"{LABELS}/v2_s2",
            f"{LABELS}/v2_s3",
            f"{LABELS}/v3_s1",
            f"{LABELS}/v3_s2",
            f"{V3LOGS}_fit1/train.log",
            f"{V3LOGS}_fit2/train.log",
        ),
    ),
    "tax": Source("occupancy_tax.py"),
    "worker": Source("worker_memory.py"),
    "alloc": Source("allocator_decisions.py", PASS6),
    # Post-hoc sensitivity: the claims whose population held a turn the pre-roll
    # audit flagged, re-scored without those turns (NOTES 2026-11-22).
    # P4 under both scorers, pass 2 on all four sets and pass 2k (NOTES 2026-11-23).
    "p4num": Source("p4_rescore.py"),
    "preroll_sens": Source(
        "preroll_sensitivity.py",
        ("--audit", "results/raw/run_logs/20261122_preroll_audit/turns.jsonl"),
    ),
    # Phase 3-4 value side (thesis chapter 5): the seeded replication, scored one
    # file per source so every printed line is unique (NOTES 2026-09-22).
    "probe_sampled": Source(
        "score_prefix_probe.py",
        (
            "--probe",
            "results/raw/spoken_mqa/prefix_probe_seedA.json",
            "--items",
            "results/raw/spoken_mqa/multi_step_reasoning-seed20260922.json",
        ),
    ),
    "probe_greedy": Source(
        "score_prefix_probe.py",
        (
            "--probe",
            "results/raw/spoken_mqa/prefix_probe_seedB.json",
            "--items",
            "results/raw/spoken_mqa/multi_step_reasoning-seed20260922.json",
        ),
    ),
    "trigger": Source("trigger_auc.py"),
    # Provenance gaps closed 2026-10-14 (NOTES "PROVENANCE GAPS CLOSED for the thesis").
    "attr": Source("stt_attribution_paired_score.py"),
    "thpmit": Source("thp_mitigation_score.py"),
    "pg": Source(
        "pg_prediction_score.py",
        (
            "--reactive",
            *_runs("20260917-200223-dea8c4"),
            "--pg",
            *_runs("20260918-095453-dd2a79"),
            "--cont",
            *_runs("20260918-095658-7c38fb"),
        ),
    ),
    "blocked": Source(
        "arm_compare.py",
        _runs("20260918-161707-78504b", "20260918-162406-e3c290", "20260918-163057-ef8422"),
    ),
    "carry": Source("arm_compare.py", _runs("20260918-101854-158018", "20260918-102424-da35bc")),
    "p6pass2": Source(
        "pass2_p6_score.py",
        (
            "--set",
            "multi_step",
            *_runs("20261005-145416-dac216", "20261005-153526-e45863", "20261005-161631-1f1168"),
        ),
    ),
    "pass2dev": Source(
        "pass2_score.py",
        (
            *("--set", "sixteen", "--set-dir", DEV, "--base"),
            *_runs("20261002-103129-d917b8", "20261002-111217-ca59d8", "20261002-115311-72786f"),
            "--test",
            *_runs("20261005-144439-089fb9", "20261005-152547-ac8aac", "20261005-160652-523169"),
        ),
    ),
    "p9": Source(
        "p9_score.py",
        _runs(
            "20261006-122533-90e1ca",
            "20261006-123127-3473c1",
            "20261006-123652-0ed456",
            "20261006-124247-5f382b",
            "20261006-124807-e2f290",
            "20261006-125404-a6d9a6",
        ),
    ),
    "onset": Source("onset_grid_penalties.py"),
    "twoeng": Source("two_engine_lead.py", ("--section", "both")),
    "epa": Source(
        "epa_wallclock.py",
        (
            "--log",
            "results/raw/triggers/epa_wallclock/epa_run.log",
            "--scored",
            "results/raw/triggers/epa_scored_raw.json",
        ),
    ),
    # Pinned to the runs started up to the measurement freeze (2026-10-13 13:03),
    # so post-freeze runs (pass 9) cannot move the cited decode rate.
    "audit": Source("audit_gpu_offload.py", ("--until", "2026-10-13T13:04:00-04:00")),
    # The calibrated planner simulation: fill p 0.1 is the only setting that
    # matches both measured commit fractions (NOTES, CORRECTION to "LEVEL-2
    # PLANNER, SIMULATED"). Writes the DP policy table, which fill does not change.
    "planner": Source("planner_sim.py", ("--reps", "40", "--fill", "--fill-p", "0.1")),
    "p2": Source("p2_score.py"),
    "overlap": Source("overlap_penalties.py"),
    "p2k": Source(
        "p2k_score.py",
        (
            *("--set", "multi_step", MULTI, *P2K_MULTI_STOP, *P2K_MULTI_NOP),
            *("--set", "dev", DEV, *P2K_DEV_STOP, *P2K_DEV_NOP),
        ),
    ),
    "pass2": Source(
        "pass2_score.py",
        (
            *("--set", "multi_step", "--set-dir", MULTI, "--base"),
            *_runs("20261002-104047-106290", "20261002-112138-a6c31a", "20261002-120244-4be4d4"),
            "--test",
            *_runs("20261005-145416-dac216", "20261005-153526-e45863", "20261005-161631-1f1168"),
        ),
    ),
    "p9c": Source(
        "p9c_score.py",
        _runs(
            "20261007-190211-8058b3",
            "20261007-191402-ee2912",
            "20261007-192552-827254",
            "20261007-190807-fdf53c",
            "20261007-191955-5cd9f4",
            "20261007-193147-91df38",
        ),
    ),
    "fstar": Source("fstar_score.py", (*PASS8, "--p8", *PASS6, *P2K_MULTI_NOP)),
    "p7": Source("p7_score.py", (*_runs("20261009-141221-943340"), MULTI)),
    # 1r: the fence-compliant headline drops rep U1 (eecf2d); the full pass is
    # the sensitivity. The run-level memory figure the CORRECTION cites came from
    # the full pass; since Ali's decision 4 (b) on 6259b4c (U1 VOID) it is taken on
    # the five compliant runs (NOTES "2026-12-04 — DECISIONS on 6259b4c (Ali)").
    "p1r": Source(
        "p1r_score.py",
        (
            DEV,
            *_runs(
                "20261013-125053-6884cf",
                "20261013-125318-3e3ca7",
                "20261013-125544-291019",
                "20261013-125815-414699",
                "20261013-130040-def96a",
            ),
        ),
    ),
    "p1r_full": Source(
        "p1r_score.py",
        (
            DEV,
            *_runs(
                "20261013-124828-eecf2d",
                "20261013-125053-6884cf",
                "20261013-125318-3e3ca7",
                "20261013-125544-291019",
                "20261013-125815-414699",
                "20261013-130040-def96a",
            ),
        ),
    ),
}


@cache
def output(key: str) -> str:
    src = SOURCES[key]
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    exe = str(Path.home() / ".venvs" / src.venv / "bin/python") if src.venv else sys.executable
    if not Path(exe).exists():
        raise RuntimeError(f"{src.command()}: no interpreter at {exe}")
    res = subprocess.run(
        [exe, str(REPO / "src/scripts" / src.script), *src.args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"{src.command()} exited {res.returncode}:\n{res.stderr[-2000:]}")
    return res.stdout


def line(key: str, pattern: str) -> re.Match[str]:
    """The one output line of SOURCES[key] matching pattern; error otherwise."""
    hits = [m for ln in output(key).splitlines() if (m := re.search(pattern, ln))]
    if len(hits) != 1:
        raise LookupError(f"{key}: {pattern!r} matched {len(hits)} lines, need exactly 1")
    return hits[0]


@dataclass(frozen=True)
class Claim:
    key: str
    statement: str
    source: str
    pattern: str
    notes: str  # the NOTES heading that records it, without "## "

    def quote(self) -> str:
        return line(self.source, self.pattern).string.strip()


H_P4NUM = (
    "2026-11-23 — P4 RE-SCORED under the number-normalized scorer (post-hoc sensitivity): sign "
    "and bar outcome unchanged on multi_step in pass 2 and pass 2k, the other sets inert; "
    "PROVENANCE GAP closed (pass 2's P4 mean); step 1's LABELS table regenerated"
)
H_PREROLL = (
    "2026-11-22 — PRE-ROLL DEFECT found by the label replay: content audit (3 stale turns in "
    "P2a's population; P2a and pass 6 qualified; no re-scored verdict changes), fix, pre-roll "
    "logged; DECISIONS on 7257b7f (Ali): sealed 80, LA-3, comparator, off-policy, Pareto, "
    "selection set, runaway guard, oracle ceiling, order"
)
H_P1N = (
    "2026-10-02 — PASS 1n COMPLETE. The partial-decode cost is real, smaller than predicted, "
    "and scales with in-flight rate"
)
H_ATTR = "2026-10-13 — THE OCCUPANCY TAX, PAIRED: intervals for the 2026-09-16 medians"
H_THP = H_ATTR
H_THP0 = "2026-09-16 — The sub-mechanism: THP fallback, not reclaim"
H_PLANNER = 'CORRECTION to "LEVEL-2 PLANNER, SIMULATED" (reviewer, 6 findings)'
H_DECODE_FITS = (
    "2026-12-03 — THE DECODE FITS WITH INTERVALS, for the paper's φ0 and φ1: tiny 754 + "
    "45.0 ms/s, base 1284 + 68.2 ms/s within item (planner_sim.py's calibration, CIs over "
    "items); the simulation unchanged"
)
H_REVIEW = "2026-10-13 — PAPER TABLES REVIEWED: corrections to the tables and the tax entry"
TAX_BALLAST = (
    "Occupancy tax: STT final decode with an inert process that only holds pages "
    "co-resident, minus the recognizer alone, paired per turn"
)
TAX_FULL = (
    "Occupancy tax: STT final decode with the full pipeline co-resident, minus the "
    "recognizer alone, paired per turn"
)

H_GAPS = (
    "2026-10-14 — PROVENANCE GAPS CLOSED for the thesis: thirteen numbers, scripted or corrected"
)
H_GAPS2 = '2026-10-14 — CORRECTION to "PROVENANCE GAPS CLOSED": carry-over not established'
H_ATTR09 = "2026-09-16 — STT inflation attributed: page reclaim, not GPU, not storage"
H_THPMIT = "2026-09-16 — THP mitigation: both levers fail. The tax is a platform property."
H_PG = "SPEC-ALWAYS-PG vs SPEC-CONTINUE: the prediction scored (2026-09-18)"
H_BLOCK = "Blocked design: arms re-measured, washout inconclusive (2026-09-18)"
H_CARRY = "Policy carry-over is REAL: speculation costs the turn that FOLLOWS it"
H_PASS2 = "2026-10-06 — PASS 2 SCORED. P3 FAILS, P7 FALSIFIED, P4 PASSES, P6 NOT MET ON TWO SETS"
H_P9 = "2026-10-06 — P9 FALSIFIED AS RUN. The run tested my respawn bug, not the kill"
H_ONSET = "Onset prediction test: PARTIALLY confirmed. Overlap is a factor, not the only one"
H_TWO = "Two-engine STT, live (B1). Shared cores PASS the T-EPA standard; split FAILS"
H_EPA0 = "EPA (acoustic trigger): AUC 0.531. Neither trigger predicts the window"

H_STEP2_LOOP = (
    "2026-11-25 — STEP 2, THE RETRAINED MODEL'S CLOSED LOOP SCORED: NOT MET ON PRECISION "
    "(false-commit rate 0.0572 [0.0500, 0.0651], entirely above LA-2's 0.0458); g_cl = -0.1539 "
    "[-0.2437, -0.0689]; BELOW its off-policy CI, so a tail guard is the next declared change"
)
H_STOPS = (
    "2026-11-30 — STEP 2, THE STOP READING (descriptive): Ali's item-9 hypothesis NOT SUPPORTED "
    "(not computable), as only 10 offers follow a commit ending at a segment end; after any "
    "commit the prefix stops at its first word in 0.5714 of offers, against 0.1945 from the "
    "open; the step-2 branch CLOSED as registered"
)
H_REG = (
    "2026-12-03 — THE CLAIM REGISTRY CARRIES THE LEARNED COMMITTER: four scorers, their "
    "recorded invocations without --log, in twl-learn; v2's LOOP and GAP lines quoted"
)
H_V2 = (
    "2026-12-02 — V2 SCORED: FALSIFIED (the median loop's g_cl 0.1083 [0.0263, 0.1881], "
    "entirely below 0.25), the precision bar met; the mechanism NOT FALSIFIED, its fall to 0.30 "
    "not reached; the convergence NOT FALSIFIED, at or below 0.05, not monotone; lag and "
    "calibration MET"
)

H_V3 = (
    "2026-12-09 — V3 SCORED: HOLDS (the median loop's g_cl 0.5861 [0.5410, 0.6289], "
    "entirely above 0.5), the precision bar met; the mechanism NOT FALSIFIED, its fall to "
    "0.30 reached; lag and calibration MET; the convergence NOT FALSIFIED, at or below "
    "0.05, |gap(1)| above |gap(2)| not shown, pending Ali's ruling on relabel 3"
)
H_V3ATTR = (
    "2026-12-10 — V3 ATTRIBUTION SCORED (descriptive; no prediction, no verdict word): A1 (the "
    "lookback, with the two parts that act only through it) Δg_cl +0.4519 [+0.3705, +0.5297], "
    "the CI entirely above 0; A2 (the prompt's cut) Δg_cl +0.1621 [+0.1152, +0.2118], the CI "
    "entirely above 0; A3 (the dedup) Δg_cl +0.0018 [-0.0006, +0.0060], the CI includes 0; "
    "paired by file on all 574 files, the comparator v3's verdict loop 1, g_cl 0.5861 "
    "[0.5410, 0.6289]"
)

CLAIMS: tuple[Claim, ...] = (
    Claim(
        "alloc_counts",
        "The allocator's decisions in one multi-step run, by reason, with its break-even",
        "alloc",
        r"^ALLOCATOR decisions",
        "2026-10-09 — PASS 8 (f*), PASS 6 (ALLOCATOR), P8. Scored once, as registered in "
        "71d1612 + amendments",
    ),
    Claim(
        "p9_items",
        "Kill and respawn (P9): items scored per arm",
        "p9",
        r"^reps: KILL",
        H_P9,
    ),
    Claim(
        "attr_paired",
        "Recognizer final decode, pipeline minus isolation, paired per segment",
        "attr",
        r"^paired pipeline - isolation: median",
        H_GAPS,
    ),
    Claim(
        "thp_m0",
        "Huge pages kept by the recognizer, control (LLM loaded first)",
        "thpmit",
        r"M0_control anon_huge_mb",
        H_THPMIT,
    ),
    Claim(
        "thp_m1",
        "Huge pages kept, recognizer loaded first",
        "thpmit",
        r"M1_stt_first anon_huge_mb",
        H_THPMIT,
    ),
    Claim(
        "thp_m2",
        "Huge pages kept, MADV_HUGEPAGE on the recognizer's buffers",
        "thpmit",
        r"M2_madvise anon_huge_mb",
        H_THPMIT,
    ),
    Claim(
        "thp_m3",
        "Huge pages kept, both levers",
        "thpmit",
        r"M3_both anon_huge_mb",
        H_THPMIT,
    ),
    Claim(
        "pg_first",
        "Restarting drafts: first sentence matching the final reply's",
        "pg",
        r"SPEC-ALWAYS-PG: first-sentence EXACT",
        H_PG,
    ),
    Claim(
        "pg_survival",
        "Restarting drafts: tokens surviving from one candidate to the next",
        "pg",
        r"SPEC-ALWAYS-PG: survived",
        H_PG,
    ),
    Claim(
        "pg_blocked",
        "Restarting drafts vs REACTIVE, TTFA, blocked design",
        "blocked",
        r"spec_always_pg:\s+[+-]\d+ ms",
        H_BLOCK,
    ),
    Claim(
        "carry",
        "Carry-over: TTFA of the turn after a SPEC-CONTINUE turn vs after REACTIVE "
        "(two-sample bootstrap)",
        "carry",
        r"two-sample bootstrap, after spec_continue",
        H_GAPS2,
    ),
    Claim(
        "p6_pass2",
        "Ungated listener (pass 2): final over the solo model of its tail, multi-step",
        "p6pass2",
        r"^P6 multi_step",
        H_PASS2,
    ),
    Claim(
        "pass2_dev",
        "Ungated listener (pass 2) on the development set: TTFA reduction",
        "pass2dev",
        r"^\s*ttfa_ms\s*:",
        H_PASS2,
    ),
    Claim(
        "p9_kill",
        "Kill and respawn (P9): final over the solo model, KILL and RACE",
        "p9",
        r"^\s+ratio\s+",
        H_P9,
    ),
    Claim(
        "onset_c96",
        "Contended, B=96: penalty for drafts finished / still running at the endpoint",
        "onset",
        r"^\s+cont\s+96",
        H_ONSET,
    ),
    Claim(
        "onset_c64",
        "Contended, B=64: penalty for drafts finished / still running at the endpoint",
        "onset",
        r"^\s+cont\s+64",
        H_ONSET,
    ),
    Claim(
        "lead_one",
        "Anticipation lead, one engine, pooled",
        "twoeng",
        r"POOLED lead, one engine",
        H_TWO,
    ),
    Claim(
        "lead_shared",
        "Anticipation lead, two engines on shared cores, pooled",
        "twoeng",
        r"POOLED lead, shared",
        H_TWO,
    ),
    Claim(
        "lead_cs_shared",
        "Anticipation lead, two engines, on the utterances both configurations covered",
        "twoeng",
        r"COMMON SUPPORT lead, shared",
        H_GAPS,
    ),
    Claim(
        "lead_new",
        "Anticipation lead, two engines, on the newly covered utterances",
        "twoeng",
        r"NEWLY COVERED lead, shared",
        H_GAPS,
    ),
    Claim(
        "epa_wall",
        "Acoustic trigger: wall clock per segment (logged mean)",
        "epa",
        r"logged mean over all",
        H_GAPS,
    ),
    Claim(
        "epa_rtf",
        "Acoustic trigger: real-time factor, ratio of totals",
        "epa",
        r"ratio of totals, mean wall / mean audio",
        H_GAPS,
    ),
    Claim(
        "residency_full",
        "Residency, full pass including the repetition run during the fence breach (sensitivity)",
        "p1r_full",
        r"^PAIRED TTFA",
        '2026-10-13 — CORRECTION to "PASS 1r SCORED" (reviewer, 4 findings)',
    ),
    Claim(
        "probe_greedy_075",
        "Greedy draft usable at three-quarters of the utterance (registered test vs break-even)",
        "probe_greedy",
        r"^\s+0\.75\s+\d+/80 = ",
        "2026-09-22 — Replication and greedy on the seeded 80. The pre-registered test FALSIFIES",
    ),
    Claim(
        "probe_greedy_090",
        "Greedy draft usable at 0.90 of the utterance (exploratory)",
        "probe_greedy",
        r"^\s+0\.90\s+\d+/80 = ",
        "2026-09-22 — Replication and greedy on the seeded 80. The pre-registered test FALSIFIES",
    ),
    Claim(
        "probe_greedy_050",
        "Greedy draft usable at half the utterance",
        "probe_greedy",
        r"^\s+0\.50\s+\d+/80 = ",
        "2026-09-22 — Replication and greedy on the seeded 80. The pre-registered test FALSIFIES",
    ),
    Claim(
        "probe_greedy_gate",
        "Gold accuracy from the full transcript, greedy (the probe's gate)",
        "probe_greedy",
        r"<- GATE",
        "2026-09-22 — Replication and greedy on the seeded 80. The pre-registered test FALSIFIES",
    ),
    Claim(
        "probe_sampled_gate",
        "Gold accuracy from the full transcript, T=0.5 (the probe's gate)",
        "probe_sampled",
        r"<- GATE",
        "2026-09-22 — Replication and greedy on the seeded 80. The pre-registered test FALSIFIES",
    ),
    Claim(
        "probe_sampled_075",
        "T=0.5 draft usable at three-quarters of the utterance",
        "probe_sampled",
        r"^\s+0\.75\s+\d+/80 = ",
        "2026-09-22 — Replication and greedy on the seeded 80. The pre-registered test FALSIFIES",
    ),
    Claim(
        "trigger_tsem",
        "Semantic trigger: AUC for more than 900 ms of speech remaining",
        "trigger",
        r"T-SEM \(semantic\)",
        "CORRECTION (2026-09-21) to the EPA entry above. Original text left unedited",
    ),
    Claim(
        "trigger_epa",
        "Acoustic endpoint-anticipation trigger: AUC for the same",
        "trigger",
        r"EPA \(acoustic\)\s+0",
        "CORRECTION (2026-09-21) to the EPA entry above. Original text left unedited",
    ),
    Claim(
        "trigger_points",
        "Trigger evaluation: decision points, utterances, runs",
        "trigger",
        r"^decision points:",
        "CORRECTION (2026-09-21) to the EPA entry above. Original text left unedited",
    ),
    Claim(
        "llm_rate",
        "Language-model decode rate on the device, per token",
        "audit",
        r"with a rate: \d+ runs",
        "CORRECTION (2026-09-21c) to the CPU-fallback audit above. Outcome holds, two of "
        "its three legs do not",
    ),
    Claim(
        "p4_ci",
        "dWER mean, multi_step, pass 2k: interval and worse/better counts",
        "p2k",
        r"\[report\] dWER mean CI \[-",
        '2026-10-08 — CORRECTION to "PASS 2k: P3 HOLDS" (reviewer, 7 findings)',
    ),
    Claim(
        "fig2_alone",
        "Recognizer alone: final decode, THP fallback and huge pages (run 5d30c2, condition B)",
        "figs",
        r"Fig2 B: recognizer alone",
        H_THP0,
    ),
    Claim(
        "fig2_ballast",
        "Inert ballast co-resident: final decode, THP fallback and huge pages (run 5d30c2)",
        "figs",
        r"Fig2 C': inert ballast",
        H_THP0,
    ),
    Claim(
        "planner_calibration",
        "Planner calibration, multi_step: the endpoint buffer's median and both decode fits "
        "(tiny's partial, base's final within item)",
        "planner",
        r"^items \d+; E median",
        "2026-10-13 — " + H_PLANNER,
    ),
    Claim(
        "decode_fits",
        "The decode fits F(a) = phi0 + phi1 a with 95% CIs over items: tiny's partial and "
        "base's final (the paper's phi0 and phi1)",
        "planner",
        r"^\s*\[report\] decode fits",
        H_DECODE_FITS,
    ),
    Claim(
        "planner_validation",
        "Planner simulator, validation: simulated STOP+gate vs NOPARTIAL (measured +351 on "
        "these items)",
        "planner",
        r"simulated TTFA reduction, NOPARTIAL - STOP\+gate",
        "2026-10-13 — " + H_PLANNER,
    ),
    Claim(
        "planner_dp",
        "Level-2 planner (DP, the gate's duty bound) over STOP+gate, simulated: the gate is "
        "within this of the DP's optimum",
        "planner",
        r"^  DP \(duty 0\.6\)",
        "2026-10-13 — " + H_PLANNER,
    ),
    Claim(
        "planner_noduty",
        "DP without the duty bound over STOP+gate, simulated (the gain of back-to-back decoding)",
        "planner",
        r"^  DP \(no duty bound\)",
        "2026-10-13 — " + H_PLANNER,
    ),
    Claim(
        "p2a_pop",
        "P2a population: turns and runs (CI resamples runs)",
        "p2",
        r"^P2a population",
        '2026-10-13 — CORRECTION to "P2a AND P2b SCORED"',
    ),
    Claim(
        "stale_net",
        "Stale decodes, net energy: mean and total (the median alone understates it)",
        "p2k",
        r"\[report\] stale net:",
        '2026-10-08 — CORRECTION to "PASS 2k: P3 HOLDS" (reviewer, 7 findings)',
    ),
    Claim(
        "worker_memory",
        "The listener's live memory: the decoding hypothesis worker process at spawn",
        "worker",
        r"^HYPOTHESIS WORKER",
        H_REVIEW,
    ),
    Claim(
        "p3",
        "Listener speculation (COMMIT-WL-STOP + feasibility gate): median paired per-item TTFA "
        "reduction on multi_step against REACTIVE-NOPARTIAL",
        "p2k",
        r"^\s*P3 TTFA reduction",
        "2026-10-08 — PASS 2k: P3 HOLDS. +357 ms on multi_step, inside the predicted "
        "bracket; the gate abstains on dev",
    ),
    Claim(
        "p3_dev",
        "On dev (short utterances) the gate abstains: no detectable TTFA cost",
        "p2k",
        r"^\s*DEV TTFA NOPARTIAL-STOP",
        "2026-10-08 — PASS 2k: P3 HOLDS. +357 ms on multi_step, inside the predicted "
        "bracket; the gate abstains on dev",
    ),
    Claim(
        "p4",
        "Accuracy cost of speculative commitment on multi_step (dWER), bounded, not shown absent",
        "p2k",
        r"^\s*P4 dWER STOP-NOPARTIAL: .* n=70",
        "2026-10-08 — PASS 2k: P3 HOLDS. +357 ms on multi_step, inside the predicted "
        "bracket; the gate abstains on dev",
    ),
    Claim(
        "p6",
        "The final decode after a committed prefix is no slower than a solo decode of its tail",
        "p2k",
        r"^\s*P6 STOP final / solo model: .* n=70",
        "2026-10-08 — PASS 2k: P3 HOLDS. +357 ms on multi_step, inside the predicted "
        "bracket; the gate abstains on dev",
    ),
    Claim(
        "energy_listener",
        "Listener speculation's energy per turn, net of the board floor (multi_step)",
        "p2k",
        r"paired energy per turn STOP - NOPARTIAL j_net: .* n=70",
        '2026-10-08 — CORRECTION to "PASS 2k: P3 HOLDS" (reviewer, 7 findings)',
    ),
    Claim(
        "p7_jms",
        "Energy price of the latency saved, net (P7)",
        "p2k",
        r"^\s*P7 j_net:",
        '2026-10-08 — CORRECTION to "PASS 2k: P3 HOLDS" (reviewer, 7 findings)',
    ),
    Claim(
        "stale",
        "Cost of the preemption design: resumed-and-discarded stale decodes",
        "p2k",
        r"^\s*STALE DECODE COST:",
        "2026-10-08 — PASS 2k: P3 HOLDS. +357 ms on multi_step, inside the predicted "
        "bracket; the gate abstains on dev",
    ),
    Claim(
        "pass2",
        "Unconditional listener speculation (pass 2, COMMIT-WL vs NOPARTIAL) does not cut "
        "TTFA on multi_step",
        "pass2",
        r"^\s*ttfa_ms\s*:",
        "2026-10-06 — PASS 2 SCORED. P3 FAILS, P7 FALSIFIED, P4 PASSES, P6 NOT MET ON TWO SETS",
    ),
    Claim(
        "p9c",
        "Freezing the orphaned hypothesis decode at the endpoint (SIGSTOP) saves TTFA",
        "p9c",
        r"^PRIMARY:",
        "2026-10-08 — P9c HOLDS. Freezing the orphan at the endpoint saves 462 ms of TTFA, "
        "all of it in the final",
    ),
    Claim(
        "listener_c",
        "Listener overlap penalty c: final-decode ms per second of endpoint overlap (P2a)",
        "p2",
        r"^\s*final_ms = a \+ b\*audio_s \+ c\*overlap_s",
        '2026-10-13 — CORRECTION to "P2a AND P2b SCORED"',
    ),
    Claim(
        "p2a",
        "P2a verdict",
        "p2",
        r"^\s*P2a \(c in",
        '2026-10-13 — CORRECTION to "P2a AND P2b SCORED"',
    ),
    Claim(
        "p2b",
        "P2b verdict",
        "p2",
        r"^\s*P2b: NOT TESTABLE",
        '2026-10-13 — CORRECTION to "P2a AND P2b SCORED"',
    ),
    Claim(
        "listener_intervention",
        "Removing partial decodes on dev (canonical REACTIVE - REACTIVE-NOPARTIAL, pass 1n)",
        "overlap",
        r"^\s*\+[0-9.]+ ms \[.*\] n=15$",
        "2026-10-13 — PROVENANCE GAP closed: two claim-bearing numbers had no script",
    ),
    Claim(
        "thinker_overlap",
        "Thinker overlap penalty: TTFA when a draft is still decoding at the endpoint",
        "overlap",
        r"decode still running at the endpoint:",
        "2026-10-13 — PROVENANCE GAP closed: two claim-bearing numbers had no script",
    ),
    Claim(
        "thinker_finished",
        "Thinker: no detectable penalty in the blocked policy runs when the draft finished first",
        "overlap",
        r"decode finished\s+at the endpoint:",
        "2026-10-13 — PROVENANCE GAP closed: two claim-bearing numbers had no script",
    ),
    Claim(
        "fstar",
        "f*, the last utterance fraction at which a draft still fits, on the buffer clock "
        "(predicted 0.858)",
        "fstar",
        r"clock=buffer emitted_only=False",
        '2026-10-09 — CORRECTION to "PASS 8 (f*), PASS 6, P8": pass 8\'s f* was on mixed '
        "clocks. Corrected, it lands on the prediction",
    ),
    Claim(
        "p8_listener",
        "Share of words the listener commits before the endpoint (P8, expected >= 0.60)",
        "fstar",
        r"^P8 LISTENER",
        '2026-10-09 — CORRECTION to "PASS 8 (f*), PASS 6, P8": pass 8\'s f* was on mixed '
        "clocks. Corrected, it lands on the prediction",
    ),
    Claim(
        "spec_ttfa",
        "Thinker speculation (SPEC-CONTINUE) vs REACTIVE, TTFA (pass 7, descriptive)",
        "p7",
        r"TTFA SPEC - REACTIVE",
        '2026-10-13 — CORRECTION to "PASS 7 SCORED" (reviewer, 4 findings)',
    ),
    Claim(
        "spec_energy",
        "Thinker speculation's energy per turn, net (pass 7, descriptive)",
        "p7",
        r"J/turn net SPEC - REACTIVE",
        '2026-10-13 — CORRECTION to "PASS 7 SCORED" (reviewer, 4 findings)',
    ),
    Claim(
        "spec_survival",
        "Thinker draft survival: tokens accepted of tokens produced (pass 7)",
        "p7",
        r"SPEC-CONTINUE within arm:",
        '2026-10-13 — CORRECTION to "PASS 7 SCORED" (reviewer, 4 findings)',
    ),
    Claim(
        "residency",
        "Keeping the second STT engine resident costs no detectable TTFA (pass 1r, U1 dropped)",
        "p1r",
        r"^PAIRED TTFA",
        '2026-10-13 — CORRECTION to "PASS 1r SCORED" (reviewer, 4 findings)',
    ),
    Claim(
        "residency_memory",
        "Memory of the resident, never-decoding tiny engine, run level (pass 1r, U1 dropped)",
        "p1r",
        r"^RUN-LEVEL agent RSS delta",
        # Ali's decision 4 (b): U1 VOID, the memory recomputed on the five compliant runs
        "2026-12-04 — DECISIONS on 6259b4c (Ali): item 9 by option (e), Fig. 1's n named, "
        "the committer's arc as written, U1 VOID, the DISCARDED and SMOKE runs marked, the "
        "llama-server stopped until v3; ITEM 9 APPLIED, the page is the CI compile's to measure",
    ),
    Claim(
        "stages_dev",
        "Stage decomposition, REACTIVE-NOPARTIAL, dev (16)",
        "figs",
        r"Fig1 dev \(16\):",
        H_P1N,
    ),
    Claim(
        "stages_short_digit",
        "Stage decomposition, REACTIVE-NOPARTIAL, short_digit (20)",
        "figs",
        r"Fig1 short_digit \(20\):",
        H_P1N,
    ),
    Claim(
        "stages_long_digit",
        "Stage decomposition, REACTIVE-NOPARTIAL, long_digit (20)",
        "figs",
        r"Fig1 long_digit \(20\):",
        H_P1N,
    ),
    Claim(
        "stages_multi_step",
        "Stage decomposition, REACTIVE-NOPARTIAL, multi_step (80)",
        "figs",
        r"Fig1 multi_step \(80\):",
        H_P1N,
    ),
    Claim(
        "stages_longest",
        "Stage decomposition, REACTIVE-NOPARTIAL, 20 longest (20)",
        "figs",
        r"Fig1 20 longest \(20\):",
        H_P1N,
    ),
    Claim(
        "tax_ballast_7dc19e",
        TAX_BALLAST,
        "tax",
        r"TAX C' inert ballast - B.*105309-7dc19e$",
        H_ATTR,
    ),
    Claim(
        "tax_ballast_ace562",
        TAX_BALLAST,
        "tax",
        r"TAX C' inert ballast - B.*120043-ace562$",
        H_THP,
    ),
    Claim(
        "tax_full_37443c",
        TAX_FULL,
        "tax",
        r"TAX D full pipeline - B.*110333-37443c$",
        H_ATTR,
    ),
    Claim(
        "tax_full_74e10a",
        TAX_FULL,
        "tax",
        r"TAX D full pipeline - B.*121140-74e10a$",
        H_THP,
    ),
    Claim(
        "p2a_pop_preroll",
        "P2a population without the turns the pre-roll audit flagged (post-hoc sensitivity)",
        "preroll_sens",
        r"^SENS p2a_pop \(",
        H_PREROLL,
    ),
    Claim(
        "p2a_preroll",
        "P2a verdict without the flagged turns (post-hoc sensitivity)",
        "preroll_sens",
        r"^SENS p2a \(",
        H_PREROLL,
    ),
    Claim(
        "listener_c_preroll",
        "Listener overlap penalty c without the flagged turns (post-hoc sensitivity)",
        "preroll_sens",
        r"^SENS listener_c \(",
        H_PREROLL,
    ),
    Claim(
        "stages_multi_step_preroll",
        "Stage decomposition, multi_step, without the flagged turns (post-hoc sensitivity)",
        "preroll_sens",
        r"^SENS stages_multi_step \(",
        H_PREROLL,
    ),
    Claim(
        "stages_longest_preroll",
        "Stage decomposition, 20 longest, without the flagged turns (post-hoc sensitivity)",
        "preroll_sens",
        r"^SENS stages_longest \(",
        H_PREROLL,
    ),
    Claim(
        "stale_preroll",
        "Stale decode cost without the decodes of flagged turns (post-hoc sensitivity)",
        "preroll_sens",
        r"^SENS stale \(",
        H_PREROLL,
    ),
    Claim(
        "stale_net_preroll",
        "Stale decodes, net energy, without the decodes of flagged turns (post-hoc sensitivity)",
        "preroll_sens",
        r"^SENS stale_net \(",
        H_PREROLL,
    ),
    Claim(
        "alloc_counts_preroll",
        "Allocator decisions without the flagged turn (post-hoc sensitivity)",
        "preroll_sens",
        r"^SENS alloc_counts \(",
        H_PREROLL,
    ),
    Claim(
        "p4_pass2_mean",
        "Pass 2 P4 on multi_step: mean dWER, registered scorer",
        "p4num",
        r"^P4 PASS2 multi_step wer:",
        H_P4NUM,
    ),
    Claim(
        "p4_pass2_num",
        "Pass 2 P4 on multi_step under the number-normalized scorer (post-hoc sensitivity)",
        "p4num",
        r"^P4 PASS2 multi_step wer_num:",
        H_P4NUM,
    ),
    Claim(
        "p4_pass2_short_digit",
        "Pass 2 P4 on short_digit: dWER, registered scorer (inert: no commits)",
        "p4num",
        r"^P4 PASS2 short_digit wer:",
        H_P4NUM,
    ),
    Claim(
        "p4_pass2_short_digit_num",
        "Pass 2 P4 on short_digit under the number-normalized scorer (inert)",
        "p4num",
        r"^P4 PASS2 short_digit wer_num:",
        H_P4NUM,
    ),
    Claim(
        "p4_pass2_long_digit",
        "Pass 2 P4 on long_digit: dWER, registered scorer (inert: no commits)",
        "p4num",
        r"^P4 PASS2 long_digit wer:",
        H_P4NUM,
    ),
    Claim(
        "p4_pass2_long_digit_num",
        "Pass 2 P4 on long_digit under the number-normalized scorer (inert)",
        "p4num",
        r"^P4 PASS2 long_digit wer_num:",
        H_P4NUM,
    ),
    Claim(
        "p4_pass2k_num",
        "Pass 2k P4 on multi_step under the number-normalized scorer (post-hoc sensitivity)",
        "p4num",
        r"^P4 PASS2K multi_step wer_num:",
        H_P4NUM,
    ),
    Claim(
        "step2_coverage",
        "The selection set: 574 single_step files and their scored final words",
        "step2_loop",
        r"^VALIDITY coverage:",
        H_STEP2_LOOP,
    ),
    Claim(
        "step2_offline_g",
        "Step 2's retrained model, offline (in-sample, off-policy): g on the selection set",
        "step2_loop",
        r"^OFF-POLICY g of this model",
        H_STEP2_LOOP,
    ),
    Claim(
        "step2_loop_verdict",
        "Step 2's retrained model in its guarded closed loop: g_cl, the model on its own "
        "stream against LA-2 and the oracle on step 1's",
        "step2_loop",
        r"^VERDICT \(AMENDMENT 2026-11-24",
        H_STEP2_LOOP,
    ),
    Claim(
        "step2_loop_precision",
        "Step 2's retrained model in closed loop: false-commit rate against LA-2's",
        "step2_loop",
        r"^PRECISION BAR:",
        H_STEP2_LOOP,
    ),
    Claim(
        "step2_loop_closed",
        "Step 2's retrained model in closed loop: its correct-committed fraction on its own stream",
        "step2_loop",
        r"^CLOSED LOOP \(guarded",
        H_STEP2_LOOP,
    ),
    Claim(
        "step2_loop_offci",
        "Step 2's retrained model off-policy at its tau: the correct-committed CI the "
        "loop is compared with",
        "step2_loop",
        r"^OFF-POLICY CI at tau",
        H_STEP2_LOOP,
    ),
    Claim(
        "step2_loop_gap",
        "Step 2's off-policy to on-policy gap on the selection set: the closed loop's "
        "correct-committed fraction against the off-policy CI",
        "step2_loop",
        r"^COMPARISON \(decision 8",
        H_STEP2_LOOP,
    ),
    Claim(
        "step2_gap_testclean",
        "Step 2's retrained model (M(0)) under the v2 rule at tau 0.52, on test-clean's "
        "271 held-out files: off-policy on step 1's stream against its closed loop (v2's "
        "relabel 1), paired by file",
        "v2_conv",
        r"^GAP M\(0\)",
        H_REG,
    ),
    Claim(
        "run2_stops",
        "Run (2), after a commit: the share of offers whose prefix stops at its first "
        "word, and first-word survival",
        "stop_reading",
        r"^GROUP run \(2\) AFTER A COMMIT:",
        H_STOPS,
    ),
    Claim(
        "run2_open",
        "Run (2), from the turn's open: the share of offers whose prefix stops at its first word, "
        "and first-word survival",
        "stop_reading",
        r"^GROUP run \(2\) FROM THE OPEN:",
        H_STOPS,
    ),
    Claim(
        "run2_diff",
        "Run (2): the first-word stop share after a commit minus from the open",
        "stop_reading",
        r"^DIFFERENCE run \(2\) R1 START share",
        H_STOPS,
    ),
    Claim(
        "v2_anchors",
        "Step 1's anchors on its own stream: LA-2's commits, its correct-committed words "
        "and the oracle's, and LA-2's false-commit rate",
        "step2_loop",
        r"^VALIDITY anchors:",
        H_STEP2_LOOP,
    ),
    Claim(
        "v2_loop_s0",
        "v2, seed 0 at tau 0.56: g_cl and false-commit rate",
        "v2_score",
        r"^LOOP L15_R600_text_s0 ",
        H_REG,
    ),
    Claim(
        "v2_loop_s1",
        "v2, seed 1 at tau 0.54 (the median, scored): g_cl and false-commit rate",
        "v2_score",
        r"^LOOP L15_R600_text_s1 ",
        H_REG,
    ),
    Claim(
        "v2_loop_s2",
        "v2, seed 2 at tau 0.54: g_cl and false-commit rate",
        "v2_score",
        r"^LOOP L15_R600_text_s2 ",
        H_REG,
    ),
    Claim(
        "v2_verdict",
        "v2's verdict: the median loop's g_cl against the registered bounds",
        "v2_score",
        r"^VERDICT \(v2, 4f473db",
        H_V2,
    ),
    Claim(
        "v2_precision",
        "v2's precision bar: the scored loop's false-commit rate against LA-2's",
        "v2_score",
        r"^PRECISION BAR \(carried",
        H_V2,
    ),
    Claim(
        "v2_mechanism",
        "v2's mechanism: after a commit, offers stopping at the first word",
        "v2_score",
        r"^MECHANISM \(Ali's",
        H_V2,
    ),
    Claim(
        "v2_mechanism_beside",
        "v2's mechanism, beside: the P-stop-only share and the guard-emptied share",
        "v2_score",
        r"^MECHANISM BESIDE:",
        H_V2,
    ),
    Claim(
        "v2_lag",
        "v2's lag: median, earlier than LA-2, on words both credit",
        "v2_score",
        r"^SECONDARY LAG:",
        H_V2,
    ),
    Claim(
        "v2_ece",
        "v2's calibration: ECE from the loop's recorded P",
        "v2_score",
        r"^SECONDARY CALIBRATION:",
        H_V2,
    ),
    Claim(
        "v2_gap_m1",
        "v2's convergence, round 1: M(1)'s off-policy and closed-loop fractions, gap and "
        "|gap|, on test-clean's held-out files",
        "v2_conv",
        r"^GAP M\(1\)",
        H_REG,
    ),
    Claim(
        "v2_gap_m2",
        "v2's convergence, round 2: M(2)'s |gap|",
        "v2_conv",
        r"^GAP M\(2\)",
        H_REG,
    ),
    Claim(
        "v2_gap_m3",
        "v2's convergence, round 3: M(3)'s off-policy and closed-loop fractions and |gap|",
        "v2_conv",
        r"^GAP M\(3\)",
        H_REG,
    ),
    Claim(
        "v2_convergence",
        "v2's convergence reading: |gap(3)| against 0.10 and 0.05, and monotonicity",
        "v2_conv",
        r"^READING \(convergence",
        H_V2,
    ),
    Claim(
        "v3_loop_s0",
        "v3, seed 0 at tau 0.52 (the median, scored): g_cl and false-commit rate",
        "v3_score",
        r"^LOOP L15_R600_text_s0 ",
        H_V3,
    ),
    Claim(
        "v3_loop_s1",
        "v3, seed 1 at tau 0.51: g_cl and false-commit rate",
        "v3_score",
        r"^LOOP L15_R600_text_s1 ",
        H_V3,
    ),
    Claim(
        "v3_loop_s2",
        "v3, seed 2 at tau 0.51: g_cl and false-commit rate",
        "v3_score",
        r"^LOOP L15_R600_text_s2 ",
        H_V3,
    ),
    Claim(
        "v3_verdict",
        "v3's verdict: the median loop's g_cl against the registered bounds",
        "v3_score",
        r"^VERDICT \(v3, the v3 PRE-REGISTRATION",
        H_V3,
    ),
    Claim(
        "v3_precision",
        "v3's precision bar: the scored loop's false-commit rate against LA-2's",
        "v3_score",
        r"^PRECISION BAR \(carried",
        H_V3,
    ),
    Claim(
        "v3_mechanism",
        "v3's mechanism: after a commit, offers stopping at the first word",
        "v3_score",
        r"^MECHANISM \(Ali's",
        H_V3,
    ),
    Claim(
        "v3_mechanism_beside",
        "v3's mechanism, beside: the P-stop-only share and the guard-emptied share",
        "v3_score",
        r"^MECHANISM BESIDE:",
        H_V3,
    ),
    Claim(
        "v3_lag",
        "v3's lag: median, earlier than LA-2, on words both credit",
        "v3_score",
        r"^SECONDARY LAG:",
        H_V3,
    ),
    Claim(
        "v3_ece",
        "v3's calibration: ECE from the loop's recorded P",
        "v3_score",
        r"^SECONDARY CALIBRATION:",
        H_V3,
    ),
    Claim(
        "v3_unguarded",
        "v3 without the runaway guard (sensitivity): off-policy g on step 1's stream at "
        "the scored loop's tau",
        "v3_score",
        r"^UNGUARDED \(sensitivity\), at the scored loop's tau",
        H_V3,
    ),
    Claim(
        "v3_guarded_beside",
        "v3 with the runaway guard, beside the sensitivity: off-policy g on step 1's "
        "stream at the same tau",
        "v3_score",
        r"^GUARDED \(beside\)",
        H_V3,
    ),
    Claim(
        "v3_gap_m0",
        "v3's convergence, round 0 (descriptive): M'(0)'s off-policy and closed-loop "
        "fractions and |gap|, a v2 stream against a v3 one",
        "v3_conv",
        r"^GAP M'\(0\)",
        H_V3,
    ),
    Claim(
        "v3_gap_m1",
        "v3's convergence, round 1: M'(1)'s off-policy and closed-loop fractions, gap "
        "and |gap|, on test-clean's held-out files",
        "v3_conv",
        r"^GAP M'\(1\)",
        H_V3,
    ),
    Claim(
        "v3_gap_m2",
        "v3's convergence, round 2: M'(2)'s off-policy and closed-loop fractions, gap and |gap|",
        "v3_conv",
        r"^GAP M'\(2\)",
        H_V3,
    ),
    Claim(
        "v3_convergence",
        "v3's convergence reading: |gap(2)| against 0.10 and 0.05, and |gap(1)| against |gap(2)|",
        "v3_conv",
        r"^READING \(convergence",
        H_V3,
    ),
    Claim(
        "v3_arm_lookback",
        "v3 without the lookback, with the two parts that act only through it (descriptive): "
        "g_cl, false-commit rate and the mechanism share",
        "v3_attr",
        r"^ARM lookback \(",
        H_V3ATTR,
    ),
    Claim(
        "v3_attr_lookback",
        "v3's attribution, the lookback, with the two parts that act only through it "
        "(descriptive): the verdict loop minus the loop without it, "
        "paired by file",
        "v3_attr",
        r"^ATTRIBUTION lookback:",
        H_V3ATTR,
    ),
    Claim(
        "v3_beside_lookback",
        "v3's attribution, the lookback, with the two parts that act only through it, beside: the "
        "paired differences in false-commit rate and "
        "mechanism share",
        "v3_attr",
        r"^BESIDE lookback: Delta",
        H_V3ATTR,
    ),
    Claim(
        "v3_arm_prompt",
        "v3 without the prompt's cut (descriptive): g_cl, false-commit rate and the mechanism "
        "share",
        "v3_attr",
        r"^ARM prompt \(",
        H_V3ATTR,
    ),
    Claim(
        "v3_attr_prompt",
        "v3's attribution, the prompt's cut (descriptive): the verdict loop minus the loop "
        "without it, "
        "paired by file",
        "v3_attr",
        r"^ATTRIBUTION prompt:",
        H_V3ATTR,
    ),
    Claim(
        "v3_beside_prompt",
        "v3's attribution, the prompt's cut, beside: the paired differences in false-commit rate "
        "and "
        "mechanism share",
        "v3_attr",
        r"^BESIDE prompt: Delta",
        H_V3ATTR,
    ),
    Claim(
        "v3_arm_dedup",
        "v3 without the dedup (descriptive): g_cl, false-commit rate and the mechanism share",
        "v3_attr",
        r"^ARM dedup \(",
        H_V3ATTR,
    ),
    Claim(
        "v3_attr_dedup",
        "v3's attribution, the dedup (descriptive): the verdict loop minus the loop without it, "
        "paired by file",
        "v3_attr",
        r"^ATTRIBUTION dedup:",
        H_V3ATTR,
    ),
    Claim(
        "v3_beside_dedup",
        "v3's attribution, the dedup, beside: the paired differences in false-commit rate and "
        "mechanism share",
        "v3_attr",
        r"^BESIDE dedup: Delta",
        H_V3ATTR,
    ),
)
