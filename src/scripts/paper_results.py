"""Tables 1-3 and results/RESULTS.md, from the claim registry, the ledger and the
pass 6 decision log. `make results` runs it.

Table 1  where to speculate: listener vs thinker, every cell a scorer line.
Table 2  the allocator's decisions by reason (pass 6), from the decision records.
Table 3  the pre-registration ledger: each prediction, its registration commit,
         its scoring commit, its verdict as it stands, and correction commits.
RESULTS  one page: every claim the paper makes, quoted from its scorer, with the
         runs, the command and the NOTES entry. The paper is written from it.

Commits are resolved from git (the first commit whose NOTES diff adds the
heading), never typed. The ledger's verdict lines are curated from NOTES
(src/scripts/paper_ledger.json); every one names the heading it summarises, so
each can be checked against the entry.
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import paper_sources as ps

REPO = ps.REPO
TABLES = REPO / "results/tables"
LEDGER = Path(__file__).with_name("paper_ledger.json")
NOTES = "results/NOTES.md"


@cache
def commit_of(heading: str) -> str:
    out = subprocess.run(
        ["git", "log", "-S", heading, "--reverse", "--format=%h %ad", "--date=short", "--", NOTES],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    if not out:
        raise LookupError(f"no commit adds the NOTES heading {heading!r}")
    return out[0]


def claim(key: str) -> ps.Claim:
    hits = [c for c in ps.CLAIMS if c.key == key]
    if len(hits) != 1:
        raise LookupError(key)
    return hits[0]


def grab(key: str, pattern: str) -> str:
    """Group 1 of pattern in claim key's quoted line."""
    m = re.search(pattern, claim(key).quote())
    if not m:
        raise LookupError(f"{key}: {pattern!r} not in {claim(key).quote()!r}")
    return m.group(1)


CI = r"([+-]?[0-9.]+ (?:ms|J|J/ms|ms/s)? ?\[[^\]]+\])"


# ------------------------------------------------------------------ Table 1 --
def table1_rows() -> list[tuple[str, str, str]]:
    return [
        (
            "Survival: how much of the speculation is kept",
            "words committed before the endpoint: "
            + grab("p8_listener", r"median (\S+ \[[^\]]+\] n=\d+)")
            + " items (gated listener)",
            grab("spec_survival", r"per turn median (\d+)")
            + " draft tokens per turn; per-item median share accepted "
            + grab("spec_survival", r"accepted/produced median (\S+ \(n=\d+ items\))"),
        ),
        (
            "Value: TTFA, paired per item, multi-step",
            "difference vs the reactive pipeline without partial decodes "
            + flipped(grab("p3", r"(\+\d+ ms \[[^\]]+\])"))
            + " n="
            + grab("p3", r"n=(\d+)"),
            "difference vs the reactive pipeline "
            + formatted("SpecTTFAr")
            + " n="
            + grab("spec_ttfa", r"n=(\d+)")
            + ": no saving detected (descriptive; specific to this implementation)",
        ),
        (
            "Overlap cost: a decode in flight at the endpoint",
            "final decode +"
            + grab("listener_c", r"c (\d+ ms/s \[[^\]]+\])")
            + " per s of overlap; "
            + grab("p2a_pop", r"(\d+ turns, \d+ runs)")
            + ", CI over runs; arms whose partial decodes run past the endpoint (not the "
            "gated arm, which freezes them). Ungated partial decodes in the reactive pipeline "
            "add "
            + grab("listener_intervention", r"(\+[0-9.]+ ms \[[^\]]+\] n=\d+)")
            + " to TTFA on the development set",
            "TTFA +"
            + grab("thinker_overlap", r"endpoint: \+([0-9.]+ ms \[[^\]]+\] n=\d+)")
            + " when the draft is still decoding; "
            + grab("thinker_finished", r"endpoint: (\+[0-9.]+ ms \[[^\]]+\] n=\d+)")
            + " when it finished (policy runs blocked by item; an onset test found a "
            "finished-draft penalty in one contended condition)",
        ),
        (
            "Energy per turn, net of the board floor",
            "vs the reactive pipeline without partial decodes "
            + grab("energy_listener", r"j_net: (\+[0-9.]+ J \[[^\]]+\] n=\d+)")
            + "; "
            + grab("p7_jms", r"medians (\+[0-9.]+ J/ms \[[^\]]+\])")
            + " per ms saved; frozen decodes resumed and discarded "
            + grab("stale_net", r"(mean [0-9.]+ J, total [0-9.]+ J)")
            + " net over "
            + grab("stale", r"(\d+) measured")
            + " decodes",
            "vs the reactive pipeline "
            + formatted("SpecEnergyr")
            + " n="
            + grab("spec_energy", r"n=(\d+)")
            + " (descriptive)",
        ),
        (
            "Memory",
            "the hypothesis worker process: "
            + grab("worker_memory", r"(PSS median [0-9.]+ MB)")
            + ", available memory "
            + grab("worker_memory", r"pool spawn median (-?[0-9.]+ MB)")
            + " lower (at spawn). Keeping an idle second recognizer resident: "
            + grab("residency_memory", r"medians\): (\+[0-9.]+ MB)")
            + " RSS, n="
            + grab("residency_memory", r"n=(\d+)/\d+ runs")
            + " resident and "
            + grab("residency_memory", r"n=\d+/(\d+) runs")
            + " unloaded runs"
            + ", no detectable TTFA cost "
            + grab("residency", r"(\+[0-9.]+ ms \[[^\]]+\] n=\d+)"),
            "no second model: drafts run in the reply model's single slot (one parallel slot, "
            "fixed context); not measured separately",
        ),
    ]


def table1() -> str:
    rows = table1_rows()
    out = [
        "# Table 1. Where to speculate: the listener against the thinker",
        "",
        "Generated by src/scripts/paper_results.py. Each cell quotes a scorer line;",
        "RESULTS.md names the scorer, its runs and its NOTES entry.",
        "",
        "| | Listener (COMMIT-WL-STOP + feasibility gate) | Thinker (SPEC-CONTINUE) |",
        "|---|---|---|",
    ]
    out += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    out += [
        "",
        "Sources: survival P8 (fstar_score.py) and pass 7 (p7_score.py); value pass 2k",
        "(p2k_score.py) and pass 7; overlap cost P2a (p2_score.py) and overlap_penalties.py;",
        "energy pass 2k and pass 7; memory and residency pass 1r (p1r_score.py).",
        "Pass 7 is descriptive, its scorer post hoc and its interleave design compromised",
        "(NOTES 2026-10-13).",
    ]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ Table 2 --
def table2() -> str:
    (run,) = ps.PASS6
    recs = [
        json.loads(x)
        for x in (REPO / run / "turns.jsonl").read_text().splitlines()
        if '"decision_record"' in x
    ]
    by: dict[str, list[dict]] = defaultdict(list)
    issued: Counter = Counter()
    for r in recs:
        reason = r["decision"]["inputs"]["reason"]
        if r["decision"]["reason"] != f"allocator: {reason}":
            raise ValueError(f"reason mismatch in turn {r['turn']}")
        by[reason].append(r)
        issued[(reason, r.get("outcome"))] += 1

    def rng(v: list[float], fmt: str) -> str:
        return (
            f"{format(statistics.median(v), fmt)} ({format(min(v), fmt)} to {format(max(v), fmt)})"
        )

    out = [
        "# Table 2. The allocator's decisions by reason (pass 6)",
        "",
        f"Run {Path(run).name}, multi_step, COMMIT-WL-STOP + gate, allocator policy.",
        f"{len(recs)} decision records over {len({r['turn'] for r in recs})} turns. Cells: median",
        "(min to max). Generated by src/scripts/paper_results.py from the decision records.",
        "",
        "| reason | decisions | turns | f_hat | p_usable_hat | feasible budget (tokens) "
        "| remaining (ms) | budget spent | drafts issued |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for reason in sorted(by, key=lambda k: -len(by[k])):
        rs = by[reason]
        inp = [r["decision"]["inputs"] for r in rs]
        spent = sum(1 for r in rs if r["decision"]["budget_tokens"] > 0)
        drafts = sum(n for (rr, o), n in issued.items() if rr == reason and o != "not issued")
        out.append(
            f"| {reason} | {len(rs)} | {len({r['turn'] for r in rs})} "
            f"| {rng([i['f_hat'] for i in inp], '.3f')} "
            f"| {rng([i['p_usable_hat'] for i in inp], '.3f')} "
            f"| {rng([i['feasible_budget'] for i in inp], '.0f')} "
            f"| {rng([i['remaining_ms'] for i in inp], '.0f')} | {spent} | {drafts} |"
        )
    be = {r["decision"]["inputs"]["break_even"] for r in recs}
    rate = {r["decision"]["inputs"]["ms_per_token"] for r in recs}
    out += [
        "",
        f"Break-even p_usable {sorted(be)}; decode rate {sorted(rate)} ms/token on every",
        "decision. Every record carries its inputs and every reason matches them",
        "(NOTES 2026-10-09, PASS 8 (f*), PASS 6 (ALLOCATOR), P8).",
    ]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ Table 3 --
def table3() -> str:
    ledger = json.loads(LEDGER.read_text())
    out = [
        "# Table 3. The pre-registration ledger",
        "",
        "Every registered prediction: the commit that registered its bar, the commit",
        "that scored it, its verdict as it stands after every correction, and the",
        "commits of the corrections. Commits are resolved from git by the NOTES",
        "heading each entry carries. Generated by src/scripts/paper_results.py from",
        "src/scripts/paper_ledger.json.",
        "",
        "| # | prediction | registered | scored | verdict as it stands | corrections |",
        "|---|---|---|---|---|---|",
    ]
    for i, e in enumerate(ledger, 1):
        reg = commit_of(e["registered"])
        if e.get("registered_original"):
            reg = f"{commit_of(e['registered_original'])}; as amended {reg}"
        sc = commit_of(e["scored"]) if e.get("scored") else "not scored"
        corr = ", ".join(commit_of(h).split()[0] for h in e.get("corrections", [])) or "none"
        pred = e["prediction"].replace("|", r"\|")
        verdict = e["verdict"].replace("|", r"\|")
        if e.get("notes"):
            verdict += " *Note: " + e["notes"].replace("|", r"\|") + "*"
        out.append(f"| {i} | **{e['id']}**: {pred} | {reg} | {sc} | {verdict} | {corr} |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ RESULTS --
SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Where the silence goes (Fig 1)",
        (
            "stages_dev",
            "stages_short_digit",
            "stages_long_digit",
            "stages_multi_step",
            "stages_longest",
        ),
    ),
    (
        "The occupancy tax (Fig 2)",
        (
            "fig2_alone",
            "fig2_ballast",
            "tax_ballast_7dc19e",
            "tax_ballast_ace562",
            "tax_full_37443c",
            "tax_full_74e10a",
        ),
    ),
    (
        "Two overlap penalties (Fig 3)",
        (
            "thinker_overlap",
            "thinker_finished",
            "listener_c",
            "p2a_pop",
            "p2a",
            "p2b",
            "listener_intervention",
            "p9c",
        ),
    ),
    ("When a draft still fits (Fig 4), and who survives", ("fstar", "p8_listener", "alloc_counts")),
    (
        "Listener speculation, gated (Fig 5)",
        (
            "p3",
            "p3_dev",
            "p4",
            "p4_ci",
            "p6",
            "energy_listener",
            "p7_jms",
            "stale",
            "stale_net",
            "pass2",
        ),
    ),
    ("Thinker speculation (Table 1)", ("spec_ttfa", "spec_energy", "spec_survival")),
    ("Residency and memory", ("residency", "residency_memory", "worker_memory")),
    (
        "Thesis only: value side, triggers and the device",
        (
            "probe_greedy_050",
            "probe_greedy_075",
            "probe_greedy_090",
            "probe_greedy_gate",
            "probe_sampled_gate",
            "probe_sampled_075",
            "trigger_points",
            "trigger_tsem",
            "trigger_epa",
            "epa_wall",
            "epa_rtf",
            "llm_rate",
        ),
    ),
    (
        "Thesis only: provenance gaps closed 2026-10-14",
        (
            "attr_paired",
            "thp_m0",
            "thp_m1",
            "thp_m2",
            "thp_m3",
            "pg_first",
            "pg_survival",
            "pg_blocked",
            "carry",
            "p6_pass2",
            "pass2_dev",
            "p9_kill",
            "onset_c96",
            "onset_c64",
            "lead_one",
            "lead_shared",
            "lead_cs_shared",
            "lead_new",
            "residency_full",
        ),
    ),
    (
        "The decode fits F(a) = phi0 + phi1 a, the paper's phi0 and phi1 (NOTES 2026-12-03)",
        ("planner_calibration", "decode_fits"),
    ),
    (
        "The Level-2 planner, simulated (no measured run)",
        ("planner_validation", "planner_dp", "planner_noduty"),
    ),
    (
        "P4 under the number-normalized scorer: post-hoc sensitivity (NOTES 2026-11-23)",
        (
            "p4_pass2_mean",
            "p4_pass2_num",
            "p4_pass2_short_digit",
            "p4_pass2_short_digit_num",
            "p4_pass2_long_digit",
            "p4_pass2_long_digit_num",
            "p4_pass2k_num",
        ),
    ),
    (
        "Pre-roll defect: post-hoc sensitivity, beside the registered values (NOTES 2026-11-22)",
        (
            "p2a_pop_preroll",
            "p2a_preroll",
            "listener_c_preroll",
            "stages_multi_step_preroll",
            "stages_longest_preroll",
            "stale_preroll",
            "stale_net_preroll",
            "alloc_counts_preroll",
        ),
    ),
    (
        "The learned committer (thesis chapter 6; the paper's Limitations cites only v3's verdict)",
        (
            "step2_coverage",
            "v2_anchors",
            "step2_offline_g",
            "step2_loop_closed",
            "step2_loop_offci",
            "step2_loop_gap",
            "step2_loop_verdict",
            "step2_loop_precision",
            "step2_gap_testclean",
            "run2_stops",
            "run2_open",
            "run2_diff",
            "v2_loop_s0",
            "v2_loop_s1",
            "v2_loop_s2",
            "v2_verdict",
            "v2_precision",
            "v2_mechanism",
            "v2_mechanism_beside",
            "v2_lag",
            "v2_ece",
            "v2_gap_m1",
            "v2_gap_m2",
            "v2_gap_m3",
            "v2_convergence",
            "v3_loop_s0",
            "v3_loop_s1",
            "v3_loop_s2",
            "v3_verdict",
            "v3_precision",
            "v3_mechanism",
            "v3_mechanism_beside",
            "v3_lag",
            "v3_ece",
            "v3_unguarded",
            "v3_guarded_beside",
            "v3_gap_m0",
            "v3_gap_m1",
            "v3_gap_m2",
            "v3_convergence",
            "v3_arm_lookback",
            "v3_attr_lookback",
            "v3_beside_lookback",
            "v3_arm_prompt",
            "v3_attr_prompt",
            "v3_beside_prompt",
            "v3_arm_dedup",
            "v3_attr_dedup",
            "v3_beside_dedup",
        ),
    ),
)

RUN2_DESCRIPTIVE = (
    "Descriptive: the stop reading's own READING line says \"Not a verdict; the association is "
    'not the cause".'
)
V2_ACROSS = (
    "Across streams: the model on its own stream, LA-2 and the oracle on step 1's. In-sample and "
    "informed on the 574 (v2's registration, WHAT V2 CAN AND CANNOT SHOW)."
)
V3_ACROSS = (
    "Across streams: the model on its own stream, LA-2 and the oracle on step 1's. In-sample and "
    "informed on the 574 (v3's registration, WHAT V3 CAN AND CANNOT SHOW)."
)
V3_REL3 = (
    "gap(2) rests on relabel 3's stream S'(3), whose run carries an extra process 5 s after its "
    "launch, a lesser breach by Ali's decision, the run standing (NOTES, V3 RELABEL 3 DONE; "
    "DECISIONS on e3d830c)."
)
V3_ATTR = (
    "Descriptive: no prediction and no verdict word (NOTES 2026-12-10, V3 ATTRIBUTION SCORED). "
    "M'(2) seed 0 at tau 0.52 on the 574 selection files, in-sample; a simulated clock. The "
    "lookback arm drops the two parts that act only through it."
)
CAVEATS = {
    "step2_loop_gap": "A point against a CI, not a CI of a difference: the closed loop's "
    "correct-committed point (on its own stream) against the off-policy CI, which is in-sample "
    "(tau* chosen on the same 574 files) and on step 1's stream.",
    "step2_gap_testclean": "Not step 2's rule: M(0) under v2's rule (the tail guard) at tau 0.52; "
    "its closed loop is v2's relabel 1. Read beside v2's convergence, descriptive. Its "
    "off-policy side is in-sample for tau: 0.52 was chosen on the same 271 files and stream.",
    "run2_stops": RUN2_DESCRIPTIVE,
    "run2_open": RUN2_DESCRIPTIVE,
    "run2_diff": RUN2_DESCRIPTIVE,
    "v2_verdict": V2_ACROSS + " One verdict on the combined rule, attribution not shown.",
    "v2_loop_s0": V2_ACROSS,
    "v2_loop_s1": V2_ACROSS,
    "v2_loop_s2": V2_ACROSS,
    "v2_lag": V2_ACROSS,
    "v2_ece": "In-sample and informed on the 574 (v2's registration, WHAT V2 CAN AND CANNOT SHOW).",
    "v2_mechanism_beside": "The P-stop-only share has run (2)'s definition; compared across runs, "
    "not paired. guard-emptied only counts offers where the guard was first without a P-stop at "
    "the first word; offers where both held count as P-stops.",
    "v2_convergence": "|gap| is biased away from 0 near 0: M(1)'s |gap| CI excludes 0 while its "
    "signed gap's includes it.",
    "v3_verdict": V3_ACROSS + " One verdict on the rule as a whole (the lookback, the prompt and "
    "the dedup); its attribution was measured after it, descriptive (NOTES 2026-12-10, V3 "
    "ATTRIBUTION SCORED). A simulated clock; three seeds of one fit. Repeated out of sample on "
    "LibriSpeech dev-clean and dev-other (step 5, NOTES 2026-12-18): B1, g_cl's CI above 0, "
    "HOLDS on both (dev-clean 0.6132 [0.5882, 0.6378] clears 0.5; dev-other 0.4460 [0.4196, "
    "0.4722] lies entirely below it); B2 MET on both; B3, the WER of the text handed on, v3 "
    "minus LA-2, DOES NOT HOLD on both (+0.0137 [-0.0004, +0.0280]; +0.0191 [+0.0078, "
    "+0.0278]; each CI's upper end above +0.005); so step 5 DOES NOT HOLD on either set. The "
    "sealed 80 not read.",
    "v3_loop_s0": V3_ACROSS,
    "v3_loop_s1": V3_ACROSS,
    "v3_loop_s2": V3_ACROSS,
    "v3_lag": V3_ACROSS,
    "v3_ece": "In-sample and informed on the 574 (v3's registration, WHAT V3 CAN AND CANNOT SHOW).",
    "v3_mechanism_beside": "The P-stop-only share has run (2)'s definition; compared across runs, "
    "not paired. guard-emptied only counts offers where the guard was first without a P-stop at "
    "the first word; offers where both held count as P-stops.",
    **{
        k: V3_ATTR
        for k in (
            "v3_arm_lookback",
            "v3_attr_lookback",
            "v3_beside_lookback",
            "v3_arm_prompt",
            "v3_attr_prompt",
            "v3_beside_prompt",
            "v3_arm_dedup",
            "v3_attr_dedup",
            "v3_beside_dedup",
        )
    },
    "v3_unguarded": "Off-policy on step 1's stream, not a closed loop; a sensitivity with no "
    "verdict (v3's registration). Its comparators are LA-2's and the oracle's unguarded totals.",
    "v3_guarded_beside": "Off-policy on step 1's stream, printed beside the unguarded sensitivity "
    "at the same tau; not the verdict, which is the closed loop's.",
    "v3_gap_m0": "Descriptive, beside the reading: M'(0) is v2's M(3); its off-policy side is on a "
    "v2 stream (S(3)) and its closed loop on a v3 one (S'(1)), so the gap mixes the two rules.",
    "v3_gap_m2": V3_REL3,
    "v3_convergence": "|gap| is biased away from 0 near 0: M'(2)'s |gap| CI excludes 0 while its "
    "signed gap's includes it. " + V3_REL3,
    "stages_dev": "P1 (share rises with duration) is FALSIFIED as registered (Table 3); "
    "what stands is that the final decode is the largest stage on every set.",
    "tax_ballast_7dc19e": "Paired per turn position by occupancy_tax.py (2026-10-13, existing "
    "logs), CI resampling the 16 files. One run per condition, run after B: time order "
    "is confounded with condition.",
    "tax_ballast_ace562": "Run 5d30c2 is not a plain replicate: it added vmstat/smaps "
    "sampling around every decode. The two runs disagree on size and on the ordering "
    "of conditions; both exclude 0.",
    "thinker_overlap": "Reproduces the 2026-09-21 figure (+100.3 [+78.0, +123.9] n=130), "
    "which had no script; the paper cites this one.",
    "listener_c": "Below the registered band [500, 1500] ms/s; separate-arm coding (added "
    "post hoc, conditioned interval) gives 576 [518, 638]. Scorer written after the data.",
    "listener_intervention": "Reproduces pass 1n's +315 [+188, +453] n=16 (no script); one "
    "item dropped by the reference-match filter.",
    "p9c": "The P9b-b CI's lower end (+57 ms) lies below its 150 ms bar. Under the "
    "original check 2 (3894a8c) this result would be NOT TESTABLE; it holds under the "
    "amendment (4184a7d), and it is conditional on the 3 s post-reply quiet period.",
    "thinker_finished": "Not a general zero: the 2026-09-21 onset test found +128.8 ms "
    "[+57.6, +155.7] for finished drafts at B=64 contended (Table 3).",
    "worker_memory": "At spawn, before any decode; the per-decode working set is not logged.",
    "p2a_pop": "The bootstrap resamples the runs.",
    "carry": "The interval spans zero: carry-over is NOT established. The registered "
    "interval (+65, +1204) held the reference median fixed; this one resamples both groups.",
    "attr_paired": "Not detectable; the earlier difference-of-medians estimate lies just "
    "above the interval's upper end.",
    "onset_c96": "Timed from speech onset (tts_first_audio), not from the endpoint.",
    "onset_c64": "Timed from speech onset. Under this re-score the uncontended B=96 "
    "finished-draft interval also excludes zero.",
    "lead_cs_shared": "Both runs per configuration; NOTES's 1701 came from one run each.",
    "pass2_dev": "Pass 2's baseline (10-02) and treatment (10-05) ran on different days.",
    "epa_rtf": "Replaces the withdrawn 4.8x (11.5 / 2.4).",
    "planner_validation": "Simulation from logs, not a measurement. Its interval excludes "
    "the measured +351 on these items (it overlaps pass 2k's [+294, +412]). The final's slope is "
    "fitted largely from the contrast this line reproduces; the committed fraction is the "
    "real check (gate 0.40, ungated 0.44 simulated; measured 0.40-0.43 and 0.42-0.46).",
    "planner_dp": "Decision on f5e1b8f: no live pass; the gate is near-optimal under the "
    "measured cost model. Fill p 0.1 is the calibrated setting; with no fill the DP gains "
    "+0 [+0, +0]; richer fills raise it (+20, +23, +39 at p 0.2, 0.3, 0.57) and a "
    "steeper final slope (95.6 vs 68.2 ms/s) would scale it. Mean +92 ms, 15/70 items >= 100 "
    "ms. The adaptive-prior hypothesis is unsimulated.",
    "planner_noduty": "Decoding back to back, not planning; the duty bound is a harness "
    "constant equal across arms.",
    "stale_net": "Per-decode median 0.60 J understates the cost; mean and total are the "
    "figures to quote. Some stale decodes drew 15-17 W, unexplained (Limitations).",
    "fstar": "As registered (mixed clocks) the estimate was 0.895 [0.891, 0.901]; 0.861 is "
    "the clock-consistent correction and the figure cited. Predicted 0.858.",
    "p8_listener": "Expectation >= 0.60 not met. The thinker half is a curve value, greedy "
    "p_usable ~0.15 at the corrected f* (expectation <= 0.10).",
    "p3": "THE CI's LOWER END (+294 ms) LIES BELOW THE 300 ms BAR; reported beside the bar "
    "every time the number appears (decision on abb44e6).",
    "p4": "Mean dWER CI [-0.0039, +0.0135]; 14 items worse, 8 better.",
    "energy_listener": "Net is the like-for-like figure: the energy window ends at first "
    "audio, which STOP moves earlier.",
    "stale": "Raw figures; the net mean and total are the next claim.",
    "pass2": "Unconditional ablation: speculating on every turn, without the gate or the "
    "SIGSTOP preemption. paired = NOPARTIAL - COMMIT-WL, a reduction: -155 ms means "
    "COMMIT-WL was slower; the CI includes 0. P3 FAILS on this pass (Table 3).",
    "spec_ttfa": "Descriptive; scorer post hoc; interleave design broke at the first split "
    "(NOTES 2026-10-13). Effects below ~90 ms are not excluded.",
    "residency": "Fence-compliant headline (rep U1 dropped); full pass +12.1 [-31.1, +39.1].",
    "residency_memory": "Idle, never-decoding tiny engine: isolates residency, not the "
    "two-engine design's live memory (~+121 MB, not re-measured).",
}


def results_page() -> str:
    out = [
        "# RESULTS",
        "",
        "Every claim the paper makes, in paper order, then the thesis's learned-committer",
        "claims, of which the paper cites v3's verdict alone. Each is the scorer's own output",
        "line, quoted; the command reproduces it from results/raw; the NOTES entry",
        "records it, with the commit that added the entry. Generated by",
        "src/scripts/paper_results.py (`make results`). The paper is written from this",
        "page, not from the notebook. Verdicts of every registered prediction: Table 3",
        "(results/tables/paper_table3_ledger.md). Medians with 95% bootstrap CIs and n",
        "as the scorers print them; where a line carries a range, a count or a ratio",
        "instead, that is all its scorer measures, and the caveat says so.",
        "",
        "Measurement froze 2026-10-13 13:03 with pass 1r. Pass 9 (live microphone) is",
        "the approved post-freeze exception: descriptive, no claim; PENDING. The runs",
        "the learned committer's claims rest on (2026-11-19 to 2026-12-09) came after the",
        "freeze, each under Ali's GO recorded in NOTES before it, the scored ones also",
        "under their registrations.",
        "",
    ]
    for title, keys in SECTIONS:
        out += [f"## {title}", ""]
        for k in keys:
            c = claim(k)
            src = ps.SOURCES[c.source]
            runs = ", ".join(src.runs) or "see the scorer's run list"
            cmd = src.command()
            if len(cmd) < 160:
                command = [f"- command: `{cmd}`"]
            elif src.runs:
                n = len(src.runs)
                command = [f"- command: `src/scripts/{src.script}` with the {n} runs below"]
            else:
                # No run ids to point at: the inputs are on the command line, so print it whole.
                command = ["- command:", "", "  ```", f"  {cmd}", "  ```", ""]
            out += [
                f"### {c.statement}",
                "",
                "```",
                c.quote(),
                "```",
                "",
                *command,
                f"- runs: {runs}"
                if src.runs or len(cmd) < 160
                else "- runs: none; the inputs are on the command line",
                f'- NOTES: "{c.notes}" ({commit_of(c.notes)})',
            ]
            if k in CAVEATS:
                out.append(f"- caveat: {CAVEATS[k]}")
            out.append("")
    return "\n".join(out)


# ------------------------------------------------------------ paper numbers --
# Every number the paper's prose cites, as a LaTeX macro taken from a claim's
# quoted line. main.tex types no number of its own.
NUMBERS: tuple[tuple[str, str, str], ...] = (
    ("PthreeRed", "p3", r"(\+\d+ ms \[[^\]]+\])"),
    ("PthreeN", "p3", r"n=(\d+)"),
    ("DevTTFA", "p3_dev", r"(\+?-?\d+ ms \[[^\]]+\])"),
    ("TTFAMulti", "stages_multi_step", r"TTFA median (\d+) ms"),
    # The thesis's Chapter 1 states the multi-step wait and shares with n and interval.
    ("TTFAMultiCI", "stages_multi_step", r"TTFA median \d+ ms (\[[^\]]+\])"),
    ("SttShareMultiCI", "stages_multi_step", r"= [0-9.]+% (\[[^\]]+\]) of the stage"),
    ("LlmShareMultiCI", "stages_multi_step", r"LLM first token \d+ ms = [0-9.]+% (\[[^\]]+\])"),
    ("TTFAMultiN", "stages_multi_step", r"TTFA median \d+ ms \[[^\]]+\] over (\d+) turns"),
    (
        "TTFAMultiItems",
        "stages_multi_step",
        r"TTFA median \d+ ms \[[^\]]+\] over \d+ turns on (\d+) items",
    ),
    ("StagesMultiN", "stages_multi_step", r", n=(\d+) turns on"),
    ("StagesMultiItems", "stages_multi_step", r", n=\d+ turns on (\d+) items"),
    ("ThinkerOverlap", "thinker_overlap", r"endpoint: (\+[0-9.]+ ms \[[^\]]+\])"),
    ("ThinkerOverlapN", "thinker_overlap", r"n=(\d+)"),
    ("ListenerC", "listener_c", r"c (\d+) ms/s"),
    ("ListenerCCI", "listener_c", r"c \d+ ms/s (\[[^\]]+\])"),
    ("PartialsDev", "listener_intervention", r"(\+[0-9.]+ ms \[[^\]]+\])"),
    ("TaxBallastA", "tax_ballast_7dc19e", r"(\+\d+ ms \[[^\]]+\])"),
    ("TaxBallastB", "tax_ballast_ace562", r"(\+\d+ ms \[[^\]]+\])"),
    ("TaxBallastAN", "tax_ballast_7dc19e", r"\] n=(\d+);"),
    ("TaxBallastBN", "tax_ballast_ace562", r"\] n=(\d+);"),
    ("TaxFullA", "tax_full_37443c", r"(\+\d+ ms \[[^\]]+\])"),
    ("WordsCommitted", "p8_listener", r"median (\S+ \[[^\]]+\])"),
    ("EnergyListener", "energy_listener", r"j_net: (\+[0-9.]+ J \[[^\]]+\])"),
    ("SpecEnergy", "spec_energy", r"net SPEC - REACTIVE: (\+[0-9.]+ \[[^\]]+\])"),
    ("SpecTTFA", "spec_ttfa", r"\(ms\): (\S+ \[[^\]]+\])"),
    ("SpecTokens", "spec_survival", r"per turn median (\d+)"),
    ("Fstar", "fstar", r"f\* ([0-9.]+ \[[^\]]+\])"),
    ("PnineTTFA", "p9c", r"P9b-b paired TTFA (\+\d+ ms \[[^\]]+\])"),
    ("ResidencyTTFA", "residency", r"(\+[0-9.]+ ms \[[^\]]+\])"),
    ("WorkerPSS", "worker_memory", r"PSS median ([0-9.]+) MB"),
    ("PtwoTTFA", "pass2", r"paired\s+(-?[0-9.]+)\s+CI"),
    ("PlannerDP", "planner_dp", r"(\+\d+ ms \[[^\]]+\])"),
    ("PlannerNoDuty", "planner_noduty", r"(\+\d+ ms \[[^\]]+\])"),
    ("StaleMean", "stale_net", r"mean ([0-9.]+) J"),
    ("StaleN", "stale", r"(\d+) measured"),
    ("PfourMean", "p4", r"mean (\+[0-9.]+)"),
    ("PsixRatio", "p6", r"item-median ([0-9.]+x \[[^\]]+\])"),
    ("SevenJms", "p7_jms", r"medians (\+[0-9.]+ J/ms \[[^\]]+\])"),
    ("ResidencyMem", "residency_memory", r"medians\): \+([0-9.]+) MB"),
    ("PfourCI", "p4_ci", r"CI (\[[^\]]+\])"),
    ("PfourWorse", "p4_ci", r"worse (\d+)"),
    ("PfourBetter", "p4_ci", r"better (\d+)"),
    ("FstarUsable", "fstar", r"p_usable there ([0-9.]+)"),
    ("FstarN", "fstar", r"n=(\d+)"),
    ("WordsN", "p8_listener", r"n=(\d+)"),
    ("StaleTotal", "stale_net", r"total ([0-9.]+) J"),
    ("AloneSTT", "fig2_alone", r"STT final (\d+ ms \[[^\]]+\])"),
    ("AloneFallback", "fig2_alone", r"thp_fault_fallback (\d+)/decode"),
    ("AloneHuge", "fig2_alone", r"AnonHugePages (\d+) MB"),
    ("BallastFallback", "fig2_ballast", r"thp_fault_fallback (\d+)/decode"),
    ("BallastHuge", "fig2_ballast", r"AnonHugePages (\d+) MB"),
    ("TaxFullB", "tax_full_74e10a", r"(\+\d+ ms \[[^\]]+\])"),
    ("PnineRatio", "p9c", r"P9b-a STOP ratio ([0-9.]+x \[[^\]]+\])"),
    ("PnineN", "p9c", r"paired TTFA [^n]*n=(\d+)"),
    ("PnineRatioN", "p9c", r"STOP ratio [^n]*n=(\d+)"),
    ("PnineKillN", "p9_items", r"common (\d+)"),
    ("DevTTFAN", "p3_dev", r"n=(\d+)"),
    ("PfourN", "p4", r"n=(\d+)"),
    ("PsixN", "p6", r"n=(\d+)"),
    ("EnergyListenerN", "energy_listener", r"n=(\d+)"),
    ("SevenJmsN", "p7_jms", r"\] n=(\d+);"),
    ("SpecEnergyN", "spec_energy", r"n=(\d+)"),
    ("PlannerN", "planner_dp", r"n=(\d+)"),
    ("WorkerN", "worker_memory", r"n=(\d+) spawns"),
    ("ResidencyN", "residency", r"n=(\d+)"),
    ("ResidencyFullN", "residency_full", r"n=(\d+)"),
    # resident (NOPARTIAL) and unloaded runs: unequal since U1 is VOID (decision 4 (b))
    ("ResidencyMemRunsRes", "residency_memory", r"n=(\d+)/\d+ runs"),
    ("ResidencyMemRunsUnl", "residency_memory", r"n=\d+/(\d+) runs"),
    ("PartialsDevN", "listener_intervention", r"n=(\d+)"),
    ("ThinkerFinished", "thinker_finished", r"endpoint: (\+[0-9.]+ ms \[[^\]]+\])"),
    ("ThinkerFinishedN", "thinker_finished", r"n=(\d+)"),
    ("SpecN", "spec_ttfa", r"n=(\d+)"),
    ("SpecItems", "spec_survival", r"n=(\d+) items"),
    ("SpecAccepted", "spec_survival", r"accepted/produced median ([0-9.]+)"),
    ("GreedySeventyFiveK", "probe_greedy_075", r"(\d+/80)"),
    ("TriggerPoints", "trigger_points", r"decision points: (\d+)"),
    ("TriggerUtts", "trigger_points", r"utterances: (\d+)"),
    ("LlmRate", "llm_rate", r"median ([0-9.]+) ms/token"),
    ("PtwoaPop", "p2a_pop", r"(\d+ turns, \d+ runs)"),
    ("AttrN", "attr_paired", r"n=(\d+)"),
    ("ThpMZero", "thp_m0", r"median (\d+)\.\d MB"),
    ("ThpMOne", "thp_m1", r"median (\d+)\.\d MB"),
    ("ThpMTwo", "thp_m2", r"median (\d+)\.\d MB"),
    ("ThpMThree", "thp_m3", r"median (\d+)\.\d MB"),
    ("PgFirst", "pg_first", r"EXACT (\d+/\d+)"),
    ("PgSurvival", "pg_survival", r"survived ([0-9.]+%)"),
    ("PgSurvivalCI", "pg_survival", r"CI over turns (\[[^\]]+\])"),
    ("PgSurvivalN", "pg_survival", r"n=(\d+) turns"),
    ("PgBlockedN", "pg_blocked", r"n=\s*(\d+)"),
    ("CarryN", "carry", r"n=(\d+)/"),
    ("PtwoSixN", "p6_pass2", r"n=(\d+)"),
    ("PtwoDevN", "pass2_dev", r"n=(\d+)"),
    ("OnsetNinetySixRun", "onset_c96", r"\| (\+[0-9.]+) \["),
    ("OnsetNinetySixRunCI", "onset_c96", r"\| \+[0-9.]+ (\[[^\]]+\])"),
    ("OnsetNinetySixRunN", "onset_c96", r"\| \S+ \[[^\]]+\] n=(\d+)"),
    ("OnsetSixtyFourFin", "onset_c64", r"32\s+(\+[0-9.]+) \["),
    ("OnsetSixtyFourFinCI", "onset_c64", r"32\s+\+[0-9.]+ (\[[^\]]+\])"),
    ("OnsetSixtyFourFinN", "onset_c64", r"\] n=(\d+) \|"),
    ("LeadOneN", "lead_one", r"n=(\d+)"),
    ("LeadSharedN", "lead_shared", r"n=(\d+)"),
    ("LeadNewN", "lead_new", r"n=(\d+)"),
    ("EpaWall", "epa_wall", r"over all \d+: ([0-9.]+) s/segment"),
    ("EpaN", "epa_wall", r"n=(\d+)"),
    ("EpaRtf", "epa_rtf", r":\s+([0-9.]+)x"),
    ("ResidencyFull", "residency_full", r"(\+[0-9.]+ ms \[[^\]]+\])"),
    ("TriggerUnindexed", "trigger_points", r"no utterance index: (\d+)"),
    ("PlannerVal", "planner_validation", r"(\+\d+ ms \[[^\]]+\])"),
    ("PtwoN", "pass2", r"n=(\d+)"),
    # The decode fits F(a) = phi0 + phi1 a (paper item 4).
    ("PhiZeroTiny", "decode_fits", r"partial \(tiny\) (\d+ ms \[[^\]]+\])"),
    (
        "PhiOneTiny",
        "decode_fits",
        r"partial \(tiny\) \d+ ms \[[^\]]+\] \+ ([0-9.]+ ms/s \[[^\]]+\])",
    ),
    ("PhiTinyN", "decode_fits", r"n=(\d+) decodes"),
    ("PhiZeroBase", "decode_fits", r"final \(base\) (\d+ ms \[[^\]]+\])"),
    ("PhiOneBase", "decode_fits", r"final \(base\) \d+ ms \[[^\]]+\] \+ ([0-9.]+ ms/s \[[^\]]+\])"),
    ("PhiBaseN", "decode_fits", r"n=(\d+) turns"),
    ("PhiItems", "decode_fits", r"(\d+) items$"),
    ("EndpointBuffer", "planner_calibration", r"E median ([0-9.]+) s"),
    ("EndpointBufferN", "planner_calibration", r"items (\d+); E median"),
    ("ResidencyMemRange", "residency_memory", r"range over run pairs (\+[0-9.]+ to \+[0-9.]+) MB"),
    # The learned committer (thesis chapter 6).
    ("SelFiles", "step2_coverage", r"coverage: (\d+) files"),
    ("SelWords", "step2_coverage", r"(\d+) scored final words"),
    ("LaTwoCommits", "v2_anchors", r"LA-2 commits (\d+)"),
    ("LaTwoCc", "v2_anchors", r"correct-committed (\d+)"),
    ("OracleCc", "v2_anchors", r"the oracle (\d+)"),
    ("LaTwoFcr", "v2_anchors", r"false-commit rate ([0-9.]+);"),
    ("StepTwoOfflineG", "step2_offline_g", r": ([0-9.]+ \[[^\]]+\])$"),
    ("StepTwoLoopCc", "step2_loop_closed", r"correct-committed ([0-9.]+ \[[^\]]+\])"),
    ("StepTwoOffCc", "step2_loop_offci", r"correct-committed (\[[^\]]+\])"),
    ("StepTwoGcl", "step2_loop_verdict", r"g_cl = (-?[0-9.]+ \[[^\]]+\])"),
    ("StepTwoFcr", "step2_loop_precision", r"false-commit rate ([0-9.]+ \[[^\]]+\])"),
    ("StepTwoGapOff", "step2_gap_testclean", r"off-policy ([0-9.]+ \[[^\]]+\])"),
    ("StepTwoGapCl", "step2_gap_testclean", r"closed-loop ([0-9.]+ \[[^\]]+\])"),
    ("StepTwoGap", "step2_gap_testclean", r"; gap ([+-][0-9.]+ \[[^\]]+\])"),
    ("HeldFiles", "step2_gap_testclean", r"\((\d+) files"),
    ("HeldWords", "step2_gap_testclean", r"files, (\d+) words"),
    ("RunTwoOffers", "run2_stops", r"COMMIT: (\d+) offers"),
    ("RunTwoStart", "run2_stops", r"START \d+ = ([0-9.]+ \[[^\]]+\])"),
    ("RunTwoSurvive", "run2_stops", r"survives \d+ = ([0-9.]+ \[[^\]]+\])"),
    ("RunTwoOpenOffers", "run2_open", r"OPEN: (\d+) offers"),
    ("RunTwoOpenStart", "run2_open", r"START \d+ = ([0-9.]+ \[[^\]]+\])"),
    ("RunTwoOpenSurvive", "run2_open", r"survives \d+ = ([0-9.]+ \[[^\]]+\])"),
    ("RunTwoStartDiff", "run2_diff", r": ([+-][0-9.]+ \[[^\]]+\])$"),
    ("VtwoGclSzero", "v2_loop_s0", r"g_cl = (-?[0-9.]+ \[[^\]]+\])"),
    ("VtwoGclStwo", "v2_loop_s2", r"g_cl = (-?[0-9.]+ \[[^\]]+\])"),
    ("VtwoFcrSzero", "v2_loop_s0", r"false-commit rate ([0-9.]+ \[[^\]]+\])"),
    ("VtwoFcrStwo", "v2_loop_s2", r"false-commit rate ([0-9.]+ \[[^\]]+\])"),
    ("VtwoModelCc", "v2_loop_s1", r"\(model (\d+) on its own stream"),
    ("VtwoCommits", "v2_loop_s1", r"\((\d+) commits[,)]"),
    ("VtwoGcl", "v2_verdict", r"g_cl = ([0-9.]+ \[[^\]]+\])"),
    ("VtwoFcr", "v2_precision", r"false-commit rate ([0-9.]+ \[[^\]]+\])"),
    ("VtwoMech", "v2_mechanism", r": ([0-9.]+ \[[^\]]+\]) ->"),
    ("VtwoMechStops", "v2_mechanism", r"after a commit, (\d+) of"),
    ("VtwoMechOffers", "v2_mechanism", r"of (\d+) offers"),
    ("VtwoGuardOnly", "v2_mechanism_beside", r"guard-emptied only (\d+)"),
    ("VtwoLag", "v2_lag", r"median (\+[0-9.]+ s \[[^\]]+\])"),
    ("VtwoLagN", "v2_lag", r"(\d+) words both credit"),
    ("VtwoEce", "v2_ece", r"ECE ([0-9.]+ \[[^\]]+\])"),
    ("VtwoEceN", "v2_ece", r"over (\d+) words"),
    ("VtwoBrier", "v2_ece", r"Brier model ([0-9.]+)"),
    ("VtwoBrierConst", "v2_ece", r"constant predictor ([0-9.]+)"),
    ("VtwoGapOne", "v2_gap_m1", r"\|gap\| ([0-9.]+ \[[^\]]+\])"),
    ("VtwoOffOne", "v2_gap_m1", r"off-policy ([0-9.]+ \[[^\]]+\])"),
    ("VtwoClOne", "v2_gap_m1", r"closed-loop ([0-9.]+ \[[^\]]+\])"),
    ("VtwoSignedGapOne", "v2_gap_m1", r"; gap ([+-][0-9.]+ \[[^\]]+\])"),
    ("VtwoGapTwo", "v2_gap_m2", r"\|gap\| ([0-9.]+ \[[^\]]+\])"),
    ("VtwoGapThree", "v2_gap_m3", r"\|gap\| ([0-9.]+ \[[^\]]+\])"),
    ("VtwoOffThree", "v2_gap_m3", r"off-policy ([0-9.]+ \[[^\]]+\])"),
    ("VtwoClThree", "v2_gap_m3", r"closed-loop ([0-9.]+ \[[^\]]+\])"),
    ("VthreeTau", "v3_loop_s0", r"\(tau ([0-9.]+)\)"),
    ("VthreeGclSone", "v3_loop_s1", r"g_cl = (-?[0-9.]+ \[[^\]]+\])"),
    ("VthreeGclStwo", "v3_loop_s2", r"g_cl = (-?[0-9.]+ \[[^\]]+\])"),
    ("VthreeFcrSone", "v3_loop_s1", r"false-commit rate ([0-9.]+ \[[^\]]+\])"),
    ("VthreeFcrStwo", "v3_loop_s2", r"false-commit rate ([0-9.]+ \[[^\]]+\])"),
    ("VthreeModelCc", "v3_loop_s0", r"\(model (\d+) on its own stream"),
    ("VthreeCommits", "v3_loop_s0", r"\((\d+) commits[,)]"),
    ("VthreeGcl", "v3_verdict", r"g_cl = ([0-9.]+ \[[^\]]+\])"),
    ("VthreeFcr", "v3_precision", r"false-commit rate ([0-9.]+ \[[^\]]+\])"),
    ("VthreeMech", "v3_mechanism", r": ([0-9.]+ \[[^\]]+\]) ->"),
    ("VthreeMechStops", "v3_mechanism", r"after a commit, (\d+) of"),
    ("VthreeMechOffers", "v3_mechanism", r"of (\d+) offers"),
    ("VthreeGuardOnly", "v3_mechanism_beside", r"guard-emptied only (\d+)"),
    ("VthreeLag", "v3_lag", r"median (\+[0-9.]+ s \[[^\]]+\])"),
    ("VthreeLagN", "v3_lag", r"(\d+) words both credit"),
    ("VthreeEce", "v3_ece", r"ECE ([0-9.]+ \[[^\]]+\])"),
    ("VthreeEceN", "v3_ece", r"over (\d+) words"),
    ("VthreeBrier", "v3_ece", r"Brier model ([0-9.]+)"),
    ("VthreeBrierConst", "v3_ece", r"constant predictor ([0-9.]+)"),
    ("VthreeUnguardedG", "v3_unguarded", r"g = ([0-9.]+ \[[^\]]+\])"),
    ("VthreeGuardedG", "v3_guarded_beside", r"g = ([0-9.]+ \[[^\]]+\])"),
    ("VthreeGapZero", "v3_gap_m0", r"\|gap\| ([0-9.]+ \[[^\]]+\])"),
    ("VthreeOffZero", "v3_gap_m0", r"off-policy ([0-9.]+ \[[^\]]+\])"),
    ("VthreeClZero", "v3_gap_m0", r"closed-loop ([0-9.]+ \[[^\]]+\])"),
    ("VthreeGapOne", "v3_gap_m1", r"\|gap\| ([0-9.]+ \[[^\]]+\])"),
    ("VthreeSignedGapOne", "v3_gap_m1", r"; gap ([+-][0-9.]+ \[[^\]]+\])"),
    ("VthreeGapTwo", "v3_gap_m2", r"\|gap\| ([0-9.]+ \[[^\]]+\])"),
    ("VthreeSignedGapTwo", "v3_gap_m2", r"; gap ([+-][0-9.]+ \[[^\]]+\])"),
    ("VthreeOffTwo", "v3_gap_m2", r"off-policy ([0-9.]+ \[[^\]]+\])"),
    ("VthreeClTwo", "v3_gap_m2", r"closed-loop ([0-9.]+ \[[^\]]+\])"),
    ("VthreeAttrLookback", "v3_attr_lookback", r"Delta g_cl = ([+-][0-9.]+ \[[^\]]+\])"),
    ("VthreeAttrPrompt", "v3_attr_prompt", r"Delta g_cl = ([+-][0-9.]+ \[[^\]]+\])"),
    ("VthreeAttrDedup", "v3_attr_dedup", r"Delta g_cl = ([+-][0-9.]+ \[[^\]]+\])"),
    ("VthreeArmLookbackGcl", "v3_arm_lookback", r"g_cl = ([0-9.]+ \[[^\]]+\])"),
    ("VthreeArmPromptGcl", "v3_arm_prompt", r"g_cl = ([0-9.]+ \[[^\]]+\])"),
    ("VthreeArmDedupGcl", "v3_arm_dedup", r"g_cl = ([0-9.]+ \[[^\]]+\])"),
    ("VthreeArmLookbackMech", "v3_arm_lookback", r"first word: ([0-9.]+ \[[^\]]+\])"),
    (
        "VthreeAttrLookbackMech",
        "v3_beside_lookback",
        r"Delta mechanism share ([+-][0-9.]+ \[[^\]]+\])",
    ),
    ("VthreeAttrDedupFcr", "v3_beside_dedup", r"Delta false-commit rate ([+-][0-9.]+ \[[^\]]+\])"),
)


# Numbers that need rounding: the groups are floats, formatted as given.
FORMATTED: tuple[tuple[str, str, str, str], ...] = (
    # Fig 1's shares print to one decimal beside their intervals; the paper states
    # them as whole percents.
    ("SttShareMulti", "stages_multi_step", r"= ([0-9.]+)% \[[^\]]+\] of the stage", "{0:.0f}"),
    ("LlmShareMulti", "stages_multi_step", r"LLM first token \d+ ms = ([0-9.]+)%", "{0:.0f}"),
    ("SttShareDev", "stages_dev", r"= ([0-9.]+)% \[[^\]]+\] of the stage", "{0:.0f}"),
    ("SttShareShort", "stages_short_digit", r"= ([0-9.]+)% \[[^\]]+\] of the stage", "{0:.0f}"),
    ("SttShareLong", "stages_long_digit", r"= ([0-9.]+)% \[[^\]]+\] of the stage", "{0:.0f}"),
    (
        "AttrPaired",
        "attr_paired",
        r"median ([+-][0-9.]+) ms, 95% CI \[([+-][0-9.]+), ([+-][0-9.]+)\]",
        "{0:+.1f} ms [{1:+.1f}, {2:+.1f}]",
    ),
    (
        "PgBlocked",
        "pg_blocked",
        r"spec_always_pg:\s+([+-]\d+) ms\s+95% CI \[([+-]\d+), ([+-]\d+)\]",
        "{0:+.0f} ms [{1:+.0f}, {2:+.0f}]",
    ),
    (
        "Carry",
        "carry",
        r":\s+([+-]\d+) ms \[([+-]\d+), ([+-]\d+)\]",
        "{0:+.0f} ms [{1:+.0f}, {2:+.0f}]",
    ),
    (
        "PtwoSix",
        "p6_pass2",
        r"median ([0-9.]+)x CI \[([0-9.]+), ([0-9.]+)\]",
        "{0:.2f}x [{1:.2f}, {2:.2f}]",
    ),
    (
        "PtwoDev",
        "pass2_dev",
        r"paired\s+(-?[0-9.]+)\s+CI \[(-?[0-9.]+), \+?(-?[0-9.]+)\]",
        "{0:+.0f} ms [{1:+.0f}, {2:+.0f}]",
    ),
    (
        "PnineKill",
        "p9_kill",
        r"ratio\s+([0-9.]+)x \[([0-9.]+)x, ([0-9.]+)\]",
        "{0:.2f}x [{1:.2f}, {2:.2f}]",
    ),
    (
        "LeadOne",
        "lead_one",
        r"median\s+([0-9.]+) ms\s+95% CI \[\s*([0-9.]+),\s+([0-9.]+)\]",
        "{0:.0f} ms [{1:.0f}, {2:.0f}]",
    ),
    (
        "LeadShared",
        "lead_shared",
        r"median\s+([0-9.]+) ms\s+95% CI \[\s*([0-9.]+),\s+([0-9.]+)\]",
        "{0:.0f} ms [{1:.0f}, {2:.0f}]",
    ),
    (
        "LeadSharedCS",
        "lead_cs_shared",
        r"median\s+([0-9.]+) ms\s+95% CI \[\s*([0-9.]+),\s+([0-9.]+)\]",
        "{0:.0f} ms [{1:.0f}, {2:.0f}]",
    ),
    (
        "LeadNew",
        "lead_new",
        r"median\s+([0-9.]+) ms\s+95% CI \[\s*([0-9.]+),\s+([0-9.]+)\]",
        "{0:.0f} ms [{1:.0f}, {2:.0f}]",
    ),
    (
        "GreedySeventyFive",
        "probe_greedy_075",
        r"= ([0-9.]+)\s+\[([0-9.]+), ([0-9.]+)\]",
        "{0:.3f} [{1:.3f}, {2:.3f}]",
    ),
    (
        "GreedyNinety",
        "probe_greedy_090",
        r"= ([0-9.]+)\s+\[([0-9.]+), ([0-9.]+)\]",
        "{0:.3f} [{1:.3f}, {2:.3f}]",
    ),
    (
        "GreedyFifty",
        "probe_greedy_050",
        r"= ([0-9.]+)\s+\[([0-9.]+), ([0-9.]+)\]",
        "{0:.3f} [{1:.3f}, {2:.3f}]",
    ),
    (
        "SampledSeventyFive",
        "probe_sampled_075",
        r"= ([0-9.]+)\s+\[([0-9.]+), ([0-9.]+)\]",
        "{0:.3f} [{1:.3f}, {2:.3f}]",
    ),
    (
        "GreedyGate",
        "probe_greedy_gate",
        r"\s([0-9.]+)\s+80\s+\[([0-9.]+), ([0-9.]+)\]",
        "{0:.3f} [{1:.3f}, {2:.3f}]",
    ),
    (
        "SampledGate",
        "probe_sampled_gate",
        r"\s([0-9.]+)\s+80\s+\[([0-9.]+), ([0-9.]+)\]",
        "{0:.3f} [{1:.3f}, {2:.3f}]",
    ),
    (
        "TsemAUC",
        "trigger_tsem",
        r"(0\.\d+)\s+\[([0-9.]+), ([0-9.]+)\]",
        "{0:.3f} [{1:.3f}, {2:.3f}]",
    ),
    ("EpaAUC", "trigger_epa", r"(0\.\d+)\s+\[([0-9.]+), ([0-9.]+)\]", "{0:.3f} [{1:.3f}, {2:.3f}]"),
    (
        "PtwoCI",
        "pass2",
        r"paired\s+(-?[0-9.]+)\s+CI \[(-?[0-9.]+), \+?(-?[0-9.]+)\]",
        "{0:+.0f} ms [{1:+.0f}, {2:+.0f}]",
    ),
    (
        "SpecTTFAr",
        "spec_ttfa",
        r"\(ms\): (\S+) \[(\S+), (\S+)\]",
        "{0:+.0f} ms [{1:+.0f}, {2:+.0f}]",
    ),
    (
        "SpecEnergyr",
        "spec_energy",
        r"REACTIVE: (\S+) \[(\S+), (\S+)\]",
        "{0:+.1f} J [{1:+.1f}, {2:+.1f}]",
    ),
    (
        "EnergyListenerr",
        "energy_listener",
        r"j_net: (\S+) J \[(\S+), (\S+)\]",
        "{0:+.1f} J [{1:+.1f}, {2:+.1f}]",
    ),
)


def formatted(macro: str) -> str:
    """The FORMATTED value of macro, rounded as the paper prints it."""
    for name, key, pat, fmt in FORMATTED:
        if name == macro:
            m = re.search(pat, claim(key).quote())
            if not m:
                raise LookupError(f"{key}: {pat!r}")
            return fmt.format(*(float(g) for g in m.groups())).replace("+-", "-")
    raise LookupError(macro)


# One sign convention (Ali's paper item 5, 2026-12-03): every difference the paper
# prints is treatment minus baseline, so a negative TTFA difference is a saving. These
# macros restate scorer lines printed as reductions (baseline minus treatment). The
# reduction macros stay for the thesis until its rewrite.
FLIPPED: tuple[tuple[str, str], ...] = (
    ("PthreeDiff", "PthreeRed"),
    ("DevTTFADiff", "DevTTFA"),
    ("PtwoDiff", "PtwoCI"),
    ("PnineDiff", "PnineTTFA"),
    ("PlannerDPDiff", "PlannerDP"),
    ("PlannerNoDutyDiff", "PlannerNoDuty"),
    ("PlannerValDiff", "PlannerVal"),
)


def flipped(value: str) -> str:
    """'+357 ms [+294, +412]' -> '-357 ms [-412, -294]': the same interval for the
    difference taken the other way. A zero prints unsigned."""
    m = re.fullmatch(r"([+-]?[0-9.]+)( \S+)? \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]", value)
    if not m:
        raise ValueError(f"not a value with an interval: {value!r}")
    v, unit, lo, hi = m.groups()

    def neg(x: str) -> str:
        if float(x) == 0:
            return x.lstrip("+-")
        return "+" + x[1:] if x.startswith("-") else "-" + x.lstrip("+")

    return f"{neg(v)}{unit or ''} [{neg(hi)}, {neg(lo)}]"


def macro_value(macro: str) -> str:
    """A NUMBERS or FORMATTED macro's value, as numbers.tex writes it."""
    for name, key, pat in NUMBERS:
        if name == macro:
            return grab(key, pat)
    return formatted(macro)


# The paper states battery charge at a lithium-ion cell's nominal 3.7 V. The board's
# energy is integrated from its input rail in mW, so this conversion is an assumption
# the paper states with the number, not a measurement.
NOMINAL_CELL_V = 3.7


def derived_numbers() -> dict[str, str]:
    """Numbers the paper states that are arithmetic on claim lines, done here."""
    out = {m: flipped(macro_value(src)) for m, src in FLIPPED}
    out["ListenerCeiling"] = listener_ceiling(
        claim("decode_fits").quote(), float(grab("planner_calibration", r"E median ([0-9.]+) s"))
    )
    out.update(listener_charge(claim("energy_listener").quote()))
    out["NominalCellV"] = f"{NOMINAL_CELL_V:.1f}"
    return out


def listener_ceiling(decode_fits_line: str, buffer_s: float) -> str:
    """Base's phi1 times the median buffer at the endpoint: the most of the final that
    committing all of it removes under this fit, since phi0 is paid whatever is
    committed. The interval is the slope's, scaled; the buffer enters as a point."""
    m = re.search(
        r"final \(base\) \d+ ms \[[^\]]+\] \+ ([0-9.]+) ms/s \[([0-9.]+), ([0-9.]+)\]",
        decode_fits_line,
    )
    if not m:
        raise LookupError(f"no base slope in {decode_fits_line!r}")
    b, blo, bhi = map(float, m.groups())
    return f"{b * buffer_s:.0f} ms [{blo * buffer_s:.0f}, {bhi * buffer_s:.0f}]"


def listener_charge(energy_line: str) -> dict[str, str]:
    """The listener's net energy per turn as charge from a cell at NOMINAL_CELL_V
    (1 mAh is 3.6 C), and the turns one ampere-hour pays it for."""
    m = re.search(r"j_net: \+([0-9.]+) J \[\+([0-9.]+), \+([0-9.]+)\]", energy_line)
    if not m:
        raise LookupError(f"no net energy in {energy_line!r}")
    j, jlo, jhi = map(float, m.groups())

    def mah(joules: float) -> float:
        return joules / NOMINAL_CELL_V / 3.6

    return {
        "EnergyListenerMah": f"{mah(j):.2f} mAh [{mah(jlo):.2f}, {mah(jhi):.2f}]",
        "ListenerTurnsPerAh": f"{1000 / mah(j):.0f}",
    }


def pass6_numbers() -> dict[str, str]:
    """Table 2's counts, from the registered alloc_counts claim."""
    return {
        "AllocDecisions": grab("alloc_counts", r"decisions (\d+)"),
        "AllocBelow": grab("alloc_counts", r"below_break_even (\d+)"),
        "AllocInfeasible": grab("alloc_counts", r"infeasible (\d+)"),
        "AllocSpends": grab("alloc_counts", r"spends (\d+)"),
        "BreakEven": grab("alloc_counts", r"; break_even ([0-9.]+)"),
    }


# Macros whose value prints the same in text and in math mode: a true minus sign and the
# spaces kept, as \ensuremath{+0.0018\ [-0.0006,\ +0.0060]}.
MATH_SAFE = frozenset(
    {
        "VthreeAttrLookback",
        "VthreeAttrPrompt",
        "VthreeAttrDedup",
        "VthreeArmLookbackGcl",
        "VthreeArmPromptGcl",
        "VthreeArmDedupGcl",
        "VthreeArmLookbackMech",
        "VthreeAttrLookbackMech",
        "VthreeAttrDedupFcr",
    }
)


def math_safe(val: str) -> str:
    return r"\ensuremath{" + val.replace(" ", "\\ ") + "}"


def numbers_tex() -> str:
    out = ["% Generated by src/scripts/paper_results.py from the claim registry.", "% Do not edit."]
    for macro, key, pat in NUMBERS:
        val = grab(key, pat).replace("%", r"\%")
        if macro in MATH_SAFE:
            val = math_safe(val)
        out.append(f"\\newcommand{{\\{macro}}}{{{val}}}  % {key}")
    for macro, key, _pat, _fmt in FORMATTED:
        val = formatted(macro)
        out.append(f"\\newcommand{{\\{macro}}}{{{val}}}  % {key}")
    for macro, val in pass6_numbers().items():
        out.append(f"\\newcommand{{\\{macro}}}{{{val}}}  % alloc_counts")
    for macro, val in derived_numbers().items():
        out.append(f"\\newcommand{{\\{macro}}}{{{val}}}  % derived in paper_results.py")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------ LaTeX tables --
def tex(x: str) -> str:
    x = re.sub(
        r"[\\{}]", lambda m: {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}"}[m.group()], x
    )
    for a_, b_ in (
        ("|", r"\textbar{}"),
        ("~", r"\textasciitilde{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
        (">=", r"$\ge$"),
        ("<=", r"$\le$"),
        ("->", r"$\to$"),
        ("--parallel", r"\texttt{-{}-parallel}"),
    ):
        x = x.replace(a_, b_)
    x = re.sub(r"(?<![A-Za-z])'([^']+)'(?![A-Za-z])", r"`\1'", x)
    # A double quote opens at the start or after whitespace or an opening
    # bracket, and closes anywhere else, so nested quotes (a CORRECTION that
    # quotes a heading quoting another) keep their direction.
    x = re.sub(r'(^|[\s(\[])"', r"\1``", x)
    return x.replace('"', "''")


def table1_tex() -> str:
    out = [
        "% Generated by src/scripts/paper_results.py. Do not edit.",
        r"\begin{table*}[t]",
        r"\centering\footnotesize",
        r"\caption{Where to speculate: the listener against the thinker on this device. "
        r"Every cell is a scorer's output. Differences are treatment minus baseline: "
        r"negative is faster or cheaper.}",
        r"\label{tab:where}",
        r"\begin{tabular}{p{0.15\textwidth}p{0.42\textwidth}p{0.36\textwidth}}",
        r"\toprule",
        r" & Listener (gated, orphan frozen) & Thinker (draft continued) \\",
        r"\midrule",
    ]
    out += [f"{tex(a_)} & {tex(b_)} & {tex(c_)} \\\\" for a_, b_, c_ in table1_rows()]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(out) + "\n"


# Table 2's columns as the paper prints them; the markdown keeps the record's names.
_TWO_ROWS = r"\begin{tabular}[b]{@{}r@{}}%s\\%s\end{tabular}"
TABLE2_HEAD = {
    "reason": "reason",
    "decisions": "decisions",
    "turns": "turns",
    "f_hat": r"$\hat f$",
    "p_usable_hat": r"$\hat p_{\mathrm{usable}}$",
    "feasible budget (tokens)": _TWO_ROWS % ("feasible budget", "(tokens)"),
    "remaining (ms)": _TWO_ROWS % ("remaining", "(ms)"),
    "budget spent": "budget spent",
    "drafts issued": "drafts issued",
}


TABLE2_REASON = {"below_break_even": "below break-even"}


def table2_tex() -> str:
    md = [ln for ln in table2().splitlines() if ln.startswith("| ") and "---" not in ln]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in md]
    head, body = rows[0], rows[1:]
    # A column that is 0 on every row is said once, in the caption.
    zero = [k for k in range(len(head)) if body and all(r[k] == "0" for r in body)]
    keep = [k for k in range(len(head)) if k not in zero]
    said = " and ".join(TABLE2_HEAD[head[k]] for k in zero)
    note = f" {said[0].upper() + said[1:]}: 0 for every reason." if zero else ""
    out = [
        "% Generated by src/scripts/paper_results.py. Do not edit.",
        r"\begin{table*}[t]",
        r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\caption{The allocator's decisions in one multi-step run, by reason: median "
        r"(min to max) of the inputs each decision logged." + tex(note) + "}",
        r"\label{tab:allocator}",
        r"\begin{tabular}{l" + "r" * (len(keep) - 1) + "}",
        r"\toprule",
        " & ".join(TABLE2_HEAD[head[k]] for k in keep) + r" \\",
        r"\midrule",
    ]
    for r in body:
        cells = [TABLE2_REASON.get(r[k], r[k]) if k == 0 else r[k] for k in keep]
        out.append(" & ".join(tex(c) for c in cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(out) + "\n"


def table3_tex() -> str:
    ledger = json.loads(LEDGER.read_text())
    out = [
        "% Generated by src/scripts/paper_results.py. Do not edit.",
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\caption{Every pre-registered prediction: the commit that registered it, the "
        r"commit that scored it, and its verdict as it stands after all corrections. The "
        r"full ledger, with bars, figures and notes, is in the supplementary material.}",
        r"\label{tab:ledger}",
        r"\begin{tabular}{lllp{0.25\textwidth}p{0.36\textwidth}}",
        r"\toprule",
        r"prediction & registered & scored & verdict as it stands & qualifier \\",
        r"\midrule",
    ]
    for e in ledger:
        reg = commit_of(e["registered"]).split()[0]
        sc = commit_of(e["scored"]).split()[0] if e.get("scored") else "--"
        head = e["verdict"].split(":")[0].strip()
        q = tex(e.get("qualifier", ""))
        out.append(
            f"{tex(e['id'])} & \\texttt{{{reg}}} & \\texttt{{{sc}}} & {tex(head)} & {q} \\\\"
        )
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(out) + "\n"


# The Interspeech paper's Table 3: six rows (Ali, decision on 917c10f), each the
# ledger's verdict head and one qualifier; the full ledger is the extended version.
SUMMARY: tuple[tuple[str, str, str, str], ...] = (
    (
        "final's share",
        "P1",
        "final's share of TTFA >= 50% at every length, rising with length",
        "the final is still the largest stage on every set; its share is not monotone in length",
    ),
    (
        "listener overlap cost",
        "P2a",
        "listener overlap cost 0.5 to 1.5 s of final per s of overlap",
        "scorer written after the data",
    ),
    (
        "gated listener",
        "P3 (pass 2k)",
        "gated listener saves >= 300 ms of median TTFA on multi-step",
        "the interval includes savings smaller than the 300 ms bar; the ungated, unfrozen "
        "test FAILED",
    ),
    (
        "accuracy cost",
        "P4",
        "WER difference <= +0.020 on every set",
        "the selection-set estimate did not carry; also holds with the gate",
    ),
    (
        "listener energy",
        "P7",
        "listener energy per turn no higher than reactive",
        "restated per ms saved, with the gate",
    ),
    (
        "freezing the orphan",
        "P9c",
        "freezing the orphan saves >= 150 ms of TTFA",
        "the interval includes savings smaller than the bar; holds under a pre-run amendment; "
        "needs the 3 s quiet period",
    ),
)


def table3_summary_tex() -> str:
    ledger = {e["id"]: e for e in json.loads(LEDGER.read_text())}
    out = [
        "% Generated by src/scripts/paper_results.py. Do not edit.",
        r"\begin{table*}[t]",
        r"\centering\footnotesize",
        r"\caption{Six of the " + str(len(ledger)) + r" entries of the pre-registration "
        r"ledger, with their verdicts as they stand and one qualifier each. The full ledger, with "
        r"registration and scoring commits, is in the appendix of the paper's extended "
        r"version and in the thesis.}",
        r"\label{tab:ledger}",
        r"\begin{tabular}{p{0.11\textwidth}p{0.27\textwidth}p{0.2\textwidth}p{0.32\textwidth}}",
        r"\toprule",
        r"prediction & predicted & verdict & qualifier \\",
        r"\midrule",
    ]
    for label, key, pred, q in SUMMARY:
        head = ledger[key]["verdict"].split(":")[0].strip()
        # The extended build's full ledger lists rows by id, so its summary shows them.
        name = f"{tex(label)}\\ifextended{{}} [{tex(key)}]\\fi{{}}"
        out.append(f"{name} & {tex(pred)} & {tex(head)} & {tex(q)} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(out) + "\n"


# ------------------------------------------------------- thesis appendices --
def ledger_full_tex() -> str:
    """Appendix: the whole ledger, every field, as a longtable."""
    ledger = json.loads(LEDGER.read_text())
    out = [
        "% Generated by src/scripts/paper_results.py. Do not edit.",
        r"\begin{footnotesize}",
        r"\begin{longtable}{p{0.13\textwidth}p{0.26\textwidth}p{0.11\textwidth}p{0.4\textwidth}}",
        r"\caption{The pre-registration ledger: every entry, its registration and "
        r"scoring commits, its verdict as it stands, corrections and notes. Verdict "
        r"text is quoted from the notebook entries named, not regenerated by a scorer.}"
        r"\label{tab:ledger-full}\\",
        r"\toprule",
        r"entry & prediction & commits & verdict, corrections, notes \\",
        r"\midrule\endfirsthead",
        r"\toprule entry & prediction & commits & verdict, corrections, notes \\ "
        r"\midrule\endhead",
        r"\bottomrule\endfoot",
    ]
    for e in ledger:
        reg = commit_of(e["registered"]).split()
        commits = f"reg.\\ \\texttt{{{reg[0]}}} ({reg[1]})"
        if e.get("registered_original"):
            commits = (
                f"orig.\\ \\texttt{{{commit_of(e['registered_original']).split()[0]}}}; " + commits
            )
        if e.get("scored"):
            commits += f"; scored \\texttt{{{commit_of(e['scored']).split()[0]}}}"
        cell = tex(e["verdict"])
        corr = [commit_of(h).split()[0] for h in e.get("corrections", [])]
        if corr:
            cell += r" \emph{Corrections:} " + ", ".join(f"\\texttt{{{c}}}" for c in corr) + "."
        for k in ("qualifier", "notes"):
            if e.get(k):
                cell += r" \emph{" + k.capitalize() + ":} " + tex(e[k])
        out.append(f"{tex(e['id'])} & {tex(e['prediction'])} & {commits} & {cell} \\\\")
    out += [r"\end{longtable}", r"\end{footnotesize}"]
    return "\n".join(out) + "\n"


RETRACTION = re.compile(r"CORRECTION|RETRACTION|WITHDRAWN|\bVOID\b|VOIDED|PROVENANCE GAP")
NOT_RETRACTION = re.compile(r"EXPECTED TO VOID|RE-RUN: check 1 voids")


def retractions_tex() -> str:
    """Appendix: every notebook entry that corrects, retracts, voids or closes a
    provenance gap, in order, with the commit that added it."""
    heads = [
        ln[3:].strip()
        for ln in (REPO / NOTES).read_text().splitlines()
        if ln.startswith("## ") and RETRACTION.search(ln) and not NOT_RETRACTION.search(ln)
    ]
    out = [
        "% Generated by src/scripts/paper_results.py. Do not edit.",
        r"\begin{footnotesize}",
        r"\begin{longtable}{p{0.1\textwidth}p{0.72\textwidth}l}",
        r"\caption{Retractions log: every notebook entry whose heading marks a "
        r"correction, a retraction, a withdrawal or a voided run, in order, with the "
        r"commit that added it. The corrected entries stand unedited beside them; "
        r"retractions stated inside other entries are recorded in the ledger's "
        r"notes.}\label{tab:retractions}\\",
        r"\toprule",
        r"\# & notebook entry & commit \\",
        r"\midrule\endfirsthead",
        r"\toprule \# & notebook entry & commit \\ \midrule\endhead",
        r"\bottomrule\endfoot",
    ]
    for i, h in enumerate(heads, 1):
        c = commit_of(h).split()
        out.append(f"{i} & {tex(h)} & \\texttt{{{c[0]}}} {c[1]} \\\\")
    out += [r"\end{longtable}", r"\end{footnotesize}"]
    return "\n".join(out) + "\n"


def md_to_tex(md: str) -> str:
    """Markdown tables and paragraphs (as make_tables.py writes them) to LaTeX."""
    out: list[str] = ["% Generated by src/scripts/paper_results.py from a make_tables.py output."]
    rows: list[list[str]] = []

    def flush() -> None:
        if not rows:
            return
        cols = len(rows[0])
        out.append(r"\begin{center}\footnotesize")
        out.append(r"\begin{tabular}{" + "l" * cols + "}")
        out.append(r"\toprule")
        out.append(" & ".join(tex(c) for c in rows[0]) + r" \\")
        out.append(r"\midrule")
        out.extend(" & ".join(tex(c) for c in r) + r" \\" for r in rows[1:])
        out.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
        rows.clear()

    for ln in md.splitlines():
        if ln.startswith("|"):
            if set(ln.replace("|", "").strip()) <= set("-: "):
                continue
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
            continue
        flush()
        if ln.startswith("#"):
            title = ln.lstrip("#").strip()
            if ln.startswith("# "):
                continue  # the appendix supplies its own title
            out.append(r"\subsection*{" + tex(title) + "}")
        elif ln.strip():
            out.append(tex(ln.lstrip("- ").strip().replace("`", "")) + "\n")
    flush()
    return "\n".join(out) + "\n"


ABSTRACT_MAX_CHARS = 1000  # Interspeech 2027 (Ali, 2026-11-18)


def abstract_chars(numbers_tex_text: str) -> int:
    """The paper abstract's length as rendered: macros expanded, LaTeX markup removed."""
    vals = {
        m.group(1): m.group(2).replace("\\%", "%")
        for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}  %", numbers_tex_text)
    }
    tex = (REPO / "paper/main.tex").read_text()
    body = tex[
        tex.index(r"\begin{abstract}") + len(r"\begin{abstract}") : tex.index(r"\end{abstract}")
    ]
    body = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("%"))
    t = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: vals.get(m.group(1), m.group(0)), body)
    t = t.replace("\\%", "%").replace("$", "").replace("\\,", " ").replace("~", " ")
    unknown = sorted(set(re.findall(r"\\[A-Za-z]+", t)))
    if unknown:
        raise SystemExit(f"abstract uses macros the checker cannot expand: {unknown}")
    return len(" ".join(t.split()))


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, fn in (
        ("paper_table1_where_to_speculate.md", table1),
        ("paper_table2_allocator.md", table2),
        ("paper_table3_ledger.md", table3),
    ):
        (TABLES / name).write_text(fn())
        print(f"  wrote results/tables/{name}")
    (REPO / "results/RESULTS.md").write_text(results_page())
    print("  wrote results/RESULTS.md")
    for gdir in ("paper/generated", "thesis/generated"):
        gen = REPO / gdir
        gen.mkdir(parents=True, exist_ok=True)
        _write_generated(gen)
    print("  wrote paper/generated and thesis/generated")
    # The thesis's appendices; the paper's extended (arXiv) build uses them too.
    appendices = {
        "ledger_full.tex": ledger_full_tex(),
        "retractions.tex": retractions_tex(),
        "capture_hazards.tex": md_to_tex((REPO / "results/tables/capture_hazards.md").read_text()),
    }
    for gdir in ("thesis/generated", "paper/generated"):
        for name, body in appendices.items():
            (REPO / gdir / name).write_text(body)
    print("  wrote the appendix tables to thesis/generated and paper/generated")
    n = abstract_chars((REPO / "paper/generated/numbers.tex").read_text())
    print(f"  paper abstract: {n} characters as rendered (limit {ABSTRACT_MAX_CHARS})")
    if n > ABSTRACT_MAX_CHARS:
        raise SystemExit(f"paper abstract is {n} characters; the limit is {ABSTRACT_MAX_CHARS}")


def _write_generated(gen: Path) -> None:
    (gen / "numbers.tex").write_text(numbers_tex())
    for name, fn in (
        ("table1.tex", table1_tex),
        ("table2.tex", table2_tex),
        ("table3.tex", table3_tex),
        ("table3_summary.tex", table3_summary_tex),
    ):
        (gen / name).write_text(fn())


if __name__ == "__main__":
    main()
