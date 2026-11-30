"""v2: the verdict loops, scored (PRE-REGISTRATION 2026-11-30, 4f473db).

Three guarded closed loops over the 574 selection files (Q4 (a)), one per seed
of M(3), each at its own tau (step2_v2_tau.py's on S(3)), under the v2 rule
(step2_closed_loop.py --v2). Committed before the first loop.

PER LOOP (as step2_closed_loop_score.py counts a loop): count_turn on each
turn as the loop recorded it, decide = the fresh indices the model committed,
guarded, with memory; LA-2 and the oracle per file on step 1's stream
(step2_score's load and counts_file; checked against --anchors' guarded
ANCHORS line). g_cl = (model - LA-2) / (oracle - LA-2) in correct-committed
words, the false-commit rate (twl.step2_rules.rate), each with a 95 %
percentile bootstrap CI over files (2000 resamples, seed 0; one set of draws,
the files in step 1's order, for every line of every loop).

THE VERDICT (Ali's words; E (a)): the scored loop is the one whose g_cl point
is the median of the three; its CI is the verdict's (twl.step2_rules.verdict:
HOLDS, MEETS, BELOW PREDICTION, NOT FALSIFIED, FALSIFIED); THE PRECISION BAR,
carried from d8797b2: NOT MET ON PRECISION if its false-commit rate's CI lies
entirely above LA-2's rate on step 1's stream (0.0458, recomputed and
checked), whatever g_cl. The other two loops are printed beside.

THE MECHANISM (Ali's; C (b)), on the scored loop: among the offers AFTER A
COMMIT (twl.step2_stops: an offered, guard-kept hypothesis with a scored
fresh word, the context from the turn's latest earlier commit), the share
whose prefix stops at the first word: its stop is START (P < tau at the first
scored word) OR the tail guard is first (guard_first). FALSIFIED if its CI
lies entirely above 0.45; otherwise NOT FALSIFIED, the point against 0.30
(at or below: the predicted fall reached). Beside: the P-stop-only share
(comparable with run (2)'s 0.5714) and the guard-emptied share. F (a): if
the verdict is HOLDS or MEETS while the mechanism's point is above 0.30, the
line says the gain came from somewhere else.

SECONDARIES (Q6 (a)), on the scored loop:
- LAG, as the closed-loop scorer's LAG line: on the final units both the
  loop's model and LA-2 (on step 1's stream) credit, per word, LA-2's lag
  minus the model's (the issue time of the hypothesis that completes the
  unit minus the end of its last word), paired by file; MET if the median's
  CI lies entirely above 1.0 s, otherwise NOT MET.
- CALIBRATION: ECE from the loop's recorded P over every scored fresh word
  of every offered, guard-kept hypothesis with label_num 0 or 1 (its number
  unit aligns to a final unit, as twl.survival_labels.num_labels labels it;
  twl.step2_count.prepare_turn's alignment), 10 equal-width bins, weighted by
  count (twl.step2_rules.ece); MET if the CI lies entirely at or below 0.05,
  otherwise NOT MET. Beside: the base rate and the Brier score of the model
  and of a constant predictor at it.

VALIDITY, before any number: the fit is M(3) of the registered lineage
(step2_v2_tau.lineage); each run's header (a clean build; v2 true; no
segment rule, no reproduction, not a smoke run; the replay's tail guard 0.3 s
and the runaway guard on; the model file's sha256; its tau the tau log's for
its seed, chosen on S(3), the model's latest on-policy stream); the three
runs share --models and the configuration, their seeds 0, 1 and 2; every
turn's records follow the v2 rule (twl.step2_v2.check_turn); each run covers
574 files and 15220 scored final words.

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    step2_v2_score.py --runs RUN_S0 RUN_S1 RUN_S2 --tau-log TAU_LOG
        --anchors results/raw/run_logs/20261124_step2_anchors/anchors.log
        [--labels results/raw/commit_labels/num] [--log FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from scripts.la_operating_point import BOOT
from scripts.step2_closed_loop_score import FILES, WORDS, recorded
from scripts.step2_score import SEL, SELECTION_FROM, counts_file, g_of, load, sha
from scripts.step2_v2_tau import chosen_tau, lineage
from twl.step2_count import Counts, count_turn, la2_decide, oracle_decide, prepare_turn
from twl.step2_rules import ece, quantile, rate, verdict
from twl.step2_stops import offers_of_turn
from twl.step2_v2 import GUARD_S, check_turn

LAG_BAR_S, ECE_BAR, BINS = 1.0, 0.05, 10
MECH_BOUND, MECH_VALUE = 0.45, 0.30


def pct(vals: list[float]) -> tuple[float, float]:
    v = sorted(x for x in vals if x == x)
    if not v:
        return float("nan"), float("nan")
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def arg(header: dict[str, Any], flag: str) -> str:
    a = [str(x) for x in header["args"]]
    return a[a.index(flag) + 1]


def calib_bins(turn: dict[str, Any]) -> tuple[list[list[float]], float, float, int]:
    """One turn's calibration: per bin (count, sum p, sum y), and sum (p-y)^2,
    sum y and n, over the scored fresh words with a P and label_num 0 or 1 of
    its offered, guard-kept hypotheses."""
    prep = prepare_turn(turn, guarded=True)
    recs: dict[int, dict[str, Any]] = {}
    h = 0
    for hyp in turn["hyps"]:
        if not hyp["frozen"]:
            h += 1
            recs[h] = hyp
    b = [[0.0, 0.0, 0.0] for _ in range(BINS)]
    se = sy = 0.0
    n = 0
    for hh, _iss, _ce, fresh, units, aligned in prep.hyps:
        p = recs[hh]["p"]
        if len(p) != len(fresh):
            raise ValueError(f"hypothesis {hh}: {len(p)} P for {len(fresh)} fresh words")
        for k, (idx, toks) in enumerate(units):
            if not toks:
                continue  # label_num -1: a unit with no token
            y = int(aligned[k] is not None)
            for i in idx:
                if p[i] is None:
                    continue
                q = float(p[i])
                j = min(BINS - 1, int(q * BINS))
                b[j][0] += 1
                b[j][1] += q
                b[j][2] += y
                se += (q - y) ** 2
                sy += y
                n += 1
    return b, se, sy, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs=3, required=True)
    ap.add_argument("--tau-log", type=Path, required=True, help="step2_v2_tau.py's on S(3)")
    ap.add_argument("--anchors", type=Path, required=True, help="step2_anchors.py's log")
    ap.add_argument("--labels", type=Path, default=Path("results/raw/commit_labels/num"))
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    build = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if args.log and build.endswith("-dirty"):
        raise SystemExit(f"build {build} is dirty: a logged run needs a clean tree")
    lines = [f"# step2_v2_score.py build {build}; {' '.join(sys.argv[1:])}"]

    def say(line: str) -> None:
        lines.append(line)
        print(line, flush=True)

    # ---- VALIDITY: the runs
    runs: list[dict[str, Any]] = []
    for path in args.runs:
        recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        h, files = recs[0]["header"], recs[1:]
        st = h["settings"]
        if (
            not h.get("v2")
            or h.get("snap") is not False
            or h.get("segments")
            or h.get("reproduce")
            or h.get("limit")
            or str(h["build"]).endswith("-dirty")
            or float(st["tail_guard_s"]) != GUARD_S
            or not st.get("runaway_guard")
        ):
            raise SystemExit(f"{path}: not a clean, full, guarded v2 loop without snapping")
        mf = Path(h["model_file"])
        if hashlib.sha256(mf.read_bytes()).hexdigest() != h["model_sha256"]:
            raise SystemExit(f"{mf}: sha256 differs from the run's")
        models, config, seed = Path(arg(h, "--models")), arg(h, "--config"), int(arg(h, "--seed"))
        tau = float(h["tau"])
        if Path(arg(h, "--tau-log")).resolve() != args.tau_log.resolve():
            raise SystemExit(f"{path}: its tau log is not {args.tau_log}")
        tau_c, sd, ss = chosen_tau(args.tau_log, models, config, seed)
        if tau_c != tau:
            raise SystemExit(f"{path}: tau {tau}, the tau log's {tau_c}")
        for r in files:
            for k, t in enumerate(r["turns"]):
                try:
                    check_turn(t, tau, GUARD_S, guarded=True)
                except ValueError as e:
                    raise SystemExit(f"{path}: {r['utt']} turn {k}: not the v2 rule's: {e}") from e
        runs.append(
            {"path": path, "models": models, "config": config, "seed": seed, "tau": tau,
             "files": files, "stream": f"{sd}/{ss}", "build": str(h["build"])[:7]}
        )  # fmt: skip
    if len({(r["models"].resolve(), r["config"]) for r in runs}) != 1:
        raise SystemExit("the three runs are not of one fit and configuration")
    if sorted(r["seed"] for r in runs) != [0, 1, 2]:
        raise SystemExit(f"the runs' seeds are {[r['seed'] for r in runs]}, not 0, 1, 2")
    chain = lineage(runs[0]["models"], 3, runs[0]["config"])
    say(
        f"VALIDITY lineage: {runs[0]['models']} is M(3), fit on 65d5683's on-policy rows and "
        f"S(1), S(2), S(3) = {', '.join(str(x) for x in chain)}, each a clean v2 relabel by "
        "the round before's model"
    )
    for r in runs:
        say(
            f"VALIDITY {r['config']}_s{r['seed']}: {r['path']} (build {r['build']}, clean; v2; "
            f"guarded; tail guard {GUARD_S} s); tau {r['tau']:.2f} as {args.tau_log} chose it on "
            f"{r['stream']}; every turn follows the v2 rule (check_turn)"
        )

    # ---- step 1's anchors, per file, in step 1's order
    anchors = args.anchors.read_text().splitlines()
    for p in (args.labels / f"{SEL}.parquet", args.labels / f"{SEL}.utterances.parquet"):
        if f"# sha256 {sha(p)} {p}" not in anchors:
            raise SystemExit(f"{p}: sha256 not the anchors log's")
    step1, _ = load(args.labels, SEL, SELECTION_FROM)
    order = [f.utt for f in step1]
    la2 = [counts_file(f, True, lambda k, f=f: la2_decide(f.la2[True][k])) for f in step1]
    orc = [counts_file(f, True, lambda k: oracle_decide(), memory=False) for f in step1]
    la_tot, orc_tot = Counts(), Counts()
    for a, o in zip(la2, orc, strict=True):
        la_tot.add(a)
        orc_tot.add(o)
    line = next((x for x in anchors if x.startswith("ANCHORS guarded (scored):")), "")
    ma = re.search(r"LA-2 commits (\d+) \(correct (\d+);", line)
    mw = re.search(r"LA-2 correct committed (\d+)/(\d+) = \S+ \[[^\]]+\]; oracle (\d+)/(\d+)", line)
    if ma is None or mw is None:
        raise SystemExit("the anchors log has no guarded ANCHORS line")
    got_a = (la_tot.commits, la_tot.correct_commits, la_tot.correct_words, orc_tot.correct_words)
    want_a = (int(ma.group(1)), int(ma.group(2)), int(mw.group(1)), int(mw.group(3)))
    if got_a != want_a:
        raise SystemExit(f"step 1's anchors {got_a}, not the anchors log's {want_a}")
    limit = rate(la_tot.correct_commits, la_tot.commits)
    say(
        f"VALIDITY anchors: on step 1's stream, LA-2 commits {got_a[0]} (correct {got_a[1]}), "
        f"correct-committed {got_a[2]}, the oracle {got_a[3]}: the anchors log's totals; "
        f"LA-2's false-commit rate {limit:.4f}"
    )
    rng = random.Random(0)
    dr = [[rng.randrange(len(order)) for _ in order] for _ in range(BOOT)]
    la_cw = [c.correct_words for c in la2]
    orc_cw = [c.correct_words for c in orc]

    # ---- each loop: counts in step 1's order, g_cl, the false-commit rate
    for r in runs:
        by_utt = {str(x["utt"]): x for x in r["files"]}
        if sorted(by_utt) != sorted(order):
            raise SystemExit(f"{r['path']}: its files are not step 1's selection set")
        per = []
        for u in order:
            c = Counts()
            for k, t in enumerate(by_utt[u]["turns"]):
                tc = count_turn(t, la2_decide(recorded(t)), guarded=True, memory=True)
                c.add(tc)
                c.credited_at.update({(k, j): v for j, v in tc.credited_at.items()})  # type: ignore[dict-item]
            per.append(c)
        words = sum(c.words for c in per)
        if (len(per), words) != (FILES, WORDS):
            raise SystemExit(f"{r['path']}: {len(per)} files, {words} words")
        m_cw = [c.correct_words for c in per]
        cc = [c.correct_commits for c in per]
        cm = [c.commits for c in per]
        r["per"] = per
        r["g"] = g_of(sum(m_cw), sum(la_cw), sum(orc_cw))
        r["g_ci"] = pct(
            [
                g_of(sum(m_cw[i] for i in d), sum(la_cw[i] for i in d), sum(orc_cw[i] for i in d))
                for d in dr
            ]
        )
        r["fcr"] = rate(sum(cc), sum(cm))
        r["fcr_ci"] = pct([rate(sum(cc[i] for i in d), sum(cm[i] for i in d)) for d in dr])
        say(
            f"LOOP {r['config']}_s{r['seed']} (tau {r['tau']:.2f}): g_cl = {r['g']:.4f} "
            f"[{r['g_ci'][0]:.4f}, {r['g_ci'][1]:.4f}] (model {sum(m_cw)} on its own stream; "
            f"LA-2 {sum(la_cw)}, oracle {sum(orc_cw)} on step 1's; of {words} words); "
            f"false-commit rate {r['fcr']:.4f} [{r['fcr_ci'][0]:.4f}, {r['fcr_ci'][1]:.4f}] "
            f"({sum(cm)} commits)"
        )

    # ---- THE VERDICT: the median loop
    ranked = sorted(runs, key=lambda x: (x["g"], x["seed"]))
    s = ranked[1]
    g_lo, g_hi = s["g_ci"]
    bar_broken = s["fcr_ci"][0] > limit
    word = "NOT MET ON PRECISION" if bar_broken else verdict(s["g"], g_lo, g_hi)
    say(
        f"VERDICT (v2, 4f473db; the median of three seeds' g_cl, E (a): {s['config']}_s"
        f"{s['seed']}): g_cl = {s['g']:.4f} [{g_lo:.4f}, {g_hi:.4f}] -> {word}"
    )
    say(
        f"PRECISION BAR (carried from d8797b2): the scored loop's false-commit rate "
        f"{s['fcr']:.4f} [{s['fcr_ci'][0]:.4f}, {s['fcr_ci'][1]:.4f}] "
        + ("lies" if bar_broken else "does not lie")
        + f" entirely above LA-2's {limit:.4f} (step 1's stream)"
        + ("; NOT MET ON PRECISION" if bar_broken else "; the bar is met")
    )
    say(
        "BESIDE (the other two seeds): "
        + "; ".join(
            f"s{x['seed']} g_cl {x['g']:.4f} [{x['g_ci'][0]:.4f}, {x['g_ci'][1]:.4f}], "
            f"false-commit rate {x['fcr']:.4f}"
            for x in (ranked[0], ranked[2])
        )
    )

    # ---- THE MECHANISM, on the scored loop
    by_utt = {str(x["utt"]): x for x in s["files"]}
    after: list[int] = []
    either: list[int] = []
    pstop: list[int] = []
    gonly: list[int] = []
    for u in order:
        offers = [o for t in by_utt[u]["turns"] for o in offers_of_turn(t, s["tau"])]
        a = [o for o in offers if o.context != "OPEN"]
        after.append(len(a))
        either.append(sum(1 for o in a if o.stop == "START" or o.guard_first))
        pstop.append(sum(1 for o in a if o.stop == "START"))
        gonly.append(sum(1 for o in a if o.guard_first and o.stop != "START"))

    def share(num: list[int], ix: list[int]) -> float:
        den = sum(after[i] for i in ix)
        return sum(num[i] for i in ix) / den if den else float("nan")

    every = list(range(len(order)))
    m_pt = share(either, every)
    m_lo, m_hi = pct([share(either, d) for d in dr])
    empty = sum(1 for d in dr if not sum(after[i] for i in d))
    falsified = m_lo > MECH_BOUND
    say(
        f"MECHANISM (Ali's; C (b)): after a commit, {sum(either)} of {sum(after)} offers stop at "
        f"the first word (P-stop or guard first): {m_pt:.4f} [{m_lo:.4f}, {m_hi:.4f}]"
        + (f"; {empty} resamples hold no such offer" if empty else "")
        + " -> "
        + ("FALSIFIED (the CI lies entirely above 0.45)" if falsified else "NOT FALSIFIED")
        + f"; the point {'at or below' if m_pt <= MECH_VALUE else 'above'} 0.30 (the predicted "
        + ("fall reached)" if m_pt <= MECH_VALUE else "fall not reached)")
    )
    ps_lo, ps_hi = pct([share(pstop, d) for d in dr])
    say(
        f"MECHANISM BESIDE: P-stop only {sum(pstop)} = {share(pstop, every):.4f} "
        f"[{ps_lo:.4f}, {ps_hi:.4f}] (comparable with run (2)'s 0.5714); guard-emptied only "
        f"{sum(gonly)} = {share(gonly, every):.4f}"
    )
    if word in ("HOLDS", "MEETS") and m_pt > MECH_VALUE:
        say(
            "F (a): the primary is " + word + " while the mechanism's point is above 0.30: the "
            "gain came from somewhere else"
        )

    # ---- SECONDARIES, on the scored loop
    lags: list[list[float]] = []
    for mc, oc in zip(s["per"], la2, strict=True):
        dl: list[float] = []
        for key, (m_issue, m_end, n) in mc.credited_at.items():
            if key in oc.credited_at:
                o_issue, o_end, _ = oc.credited_at[key]
                dl += [(o_issue - o_end) - (m_issue - m_end)] * n
        lags.append(dl)
    allv = [x for v in lags for x in v]
    if allv:
        med = quantile(allv, 0.5)
        mlo, mhi = pct([quantile([x for i in d for x in lags[i]], 0.5) for d in dr])
        say(
            f"SECONDARY LAG: {len(allv)} words both credit; median {med:+.3f} s [{mlo:+.3f}, "
            f"{mhi:+.3f}] earlier than LA-2 -> {'MET' if mlo > LAG_BAR_S else 'NOT MET'} (MET if "
            "the CI lies entirely above 1.0 s)"
        )
    else:
        say("SECONDARY LAG: no unit credited by both -> NOT MET (no words)")
    bins_f: list[list[list[float]]] = []
    brier_f: list[tuple[float, float, int]] = []
    for u in order:
        b = [[0.0, 0.0, 0.0] for _ in range(BINS)]
        se = sy = 0.0
        nn = 0
        for t in by_utt[u]["turns"]:
            tb, tse, tsy, tn = calib_bins(t)
            for j in range(BINS):
                for c in range(3):
                    b[j][c] += tb[j][c]
            se, sy, nn = se + tse, sy + tsy, nn + tn
        bins_f.append(b)
        brier_f.append((se, sy, nn))

    def ece_of(ix: list[int]) -> float:
        tot_b = [tuple(sum(bins_f[i][j][c] for i in ix) for c in range(3)) for j in range(BINS)]
        return ece(tot_b)  # type: ignore[arg-type]

    e = ece_of(every)
    elo, ehi = pct([ece_of(d) for d in dr])
    n_rows = sum(x[2] for x in brier_f)
    base = sum(x[1] for x in brier_f) / n_rows
    brier = sum(x[0] for x in brier_f) / n_rows
    say(
        f"SECONDARY CALIBRATION: ECE {e:.4f} [{elo:.4f}, {ehi:.4f}] over {n_rows} words -> "
        f"{'MET' if ehi <= ECE_BAR else 'NOT MET'} (MET if the CI lies entirely at or below "
        f"0.05); base rate {base:.4f}; Brier model {brier:.4f}, constant predictor "
        f"{base * (1 - base):.4f}"
    )
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
