"""The v3 attribution loops, scored (REGISTRATION 2026-12-10, "the v3 attribution loops";
DESCRIPTIVE: no prediction, no verdict word). Committed before the first loop.

THE LOOPS: three guarded closed loops over the 574 selection files
(step2_closed_loop.py --v3 --drop PART), each of M'(2) L15_R600_text seed 0 at
tau 0.52 under v3's rule with one part dropped (scripts/v3_pilot_plan.DROPS):
A1 the lookback (the v2 rule), A2 the prompt's cut (v2's prompt), A3 the dedup.
THE COMPARATOR: v3 verdict loop 1 (the same model and tau, the v3 rule), the
scored median loop.

PER LOOP, as step2_v2_score.py counts a loop: count_turn on each turn as the
loop recorded it, guarded, with memory, by centre when its rule has a
lookback (A2, A3, the comparator) and by start without one (A1); LA-2 and the
oracle per file on step 1's stream (checked against --anchors' guarded
ANCHORS line). Per loop: g_cl = (model - LA-2) / (oracle - LA-2) in
correct-committed words, the false-commit rate, and the mechanism's share
(among the offers after a commit, those whose prefix stops at the first word:
P-stop or guard first; twl.step2_stops), each with a 95 % percentile
bootstrap CI over files (2000 resamples, seed 0: the draws the v3 verdict
used, the files in step 1's order).

THE NUMBER SCORED, per arm: ATTRIBUTION <part>: the comparator minus the arm,
Delta g_cl, on the same draws (paired by file), with its CI and one of three
mechanical readings (the CI entirely above 0, entirely below 0, or including
0: not detectable at n = 574 files). A1's reading names the lookback with the
two parts that act only with it. Beside, paired: the differences in the
false-commit rate and in the mechanism's share. Beside A1, descriptive: its
records counted by centre too, and whether that count equals its count by
start (expected: without a lookback every decode starts at the committed end).

VALIDITY, before any number:
- the reproduction smoke (--repro-smoke, without --drop) equals the
  comparator's smoke (--comparator-smoke) word for word, every recorded field
  but the wall clock (v3_pilot_plan.loop_record_difference), with the same
  arguments but its outputs and --limit;
- the builds (AMENDMENT 2026-12-10): the comparator's smoke ran on the
  comparator's build with its arguments, model, tau and replay settings;
  the reproduction smoke ran on another build; each arm's arguments (but
  its outputs and --drop), model, tau and replay settings are the
  comparator's, and its build has the reproduction smoke's src/ (git diff
  --quiet over the top-level src/);
- each header: a clean, full, guarded loop without snapping, the tail guard
  0.3 s, v3, its part and rule (v3_pilot_plan.drop_of); the arms' model file
  (sha256), configuration, seed and tau the comparator's; the tau the tau
  log's, chosen on S'(2); the configuration the fit's CHOSEN CONFIG; the fit
  M'(2) of the v3 lineage;
- every turn of every loop follows its own rule (twl.step2_v2.check_turn);
- 574 files and 15220 scored final words per loop;
- the comparator's LOOP line and its mechanism equal the v3 score log's
  LOOP and MECHANISM lines (--score-log).
Any failure in the --repro comparison, or anywhere in scoring, prints a STOP
line (and writes the log, with --log). A missing, conflicting or non-file
argument, a dirty build with --log, or a score log that is not
step2_v2_score.py --v3's stops the scorer without one.

WITH --repro NEW --against OLD --comparator RUN (before A1's launch, the
registration's check as amended): the comparison, the two smokes on two
builds, the comparator a clean, full, guarded v3 loop, and the comparator's
smoke checked against it; a REPRODUCED line or a STOP line (exit 1).

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    v3_attribution_score.py --repro NEW_SMOKE --against OLD_SMOKE --comparator RUN [--log FILE]
    v3_attribution_score.py --comparator RUN --lookback RUN --prompt RUN --dedup RUN
        --repro-smoke NEW_SMOKE --comparator-smoke OLD_SMOKE --tau-log TAU_LOG
        --anchors ANCHORS --score-log SCORE_LOG [--labels DIR] [--log FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

from scripts.la_operating_point import BOOT
from scripts.step2_closed_loop_score import FILES, WORDS, recorded
from scripts.step2_score import SEL, SELECTION_FROM, counts_file, g_of, load, sha
from scripts.step2_v2_score import arg, pct
from scripts.step2_v2_tau import chosen_tau, lineage_v3, train_choice
from scripts.v3_attribution import (
    NAMES,
    PARTS,
    Stopped,
    builds,
    header_refusal,
    read_run,
    reading,
    repro,
    repro_check,
    stopping,
)
from scripts.v3_pilot_plan import DROPS, RULES
from twl.step2_count import Counts, count_turn, la2_decide, oracle_decide
from twl.step2_rules import rate
from twl.step2_stops import offers_of_turn
from twl.step2_v2 import GUARD_S, check_turn

MECH = re.compile(
    r"^MECHANISM .*after a commit, (\d+) of (\d+) offers stop at the first word "
    r"\(P-stop or guard first\): (\S+) \[(\S+), (\S+)\]"
)


def check_run(path: Path, part: str | None, tau_log: Path) -> dict[str, Any]:
    """One loop, validated: its header, its lineage and every turn under its rule."""
    h, files = read_run(path)
    st = h["settings"]
    why = header_refusal(h, part)
    if why is not None:
        raise SystemExit(f"{path}: {why}")
    mf = Path(h["model_file"])
    if hashlib.sha256(mf.read_bytes()).hexdigest() != h["model_sha256"]:
        raise SystemExit(f"{mf}: sha256 differs from the run's")
    models, config, seed = Path(arg(h, "--models")), arg(h, "--config"), int(arg(h, "--seed"))
    tau = float(h["tau"])
    if Path(arg(h, "--tau-log")).resolve() != tau_log.resolve():
        raise SystemExit(f"{path}: its tau log is not {tau_log}")
    tau_c, sd, ss = chosen_tau(tau_log, models, config, seed, v3=True)
    if tau_c != tau:
        raise SystemExit(f"{path}: tau {tau}, the tau log's {tau_c}")
    fit_config, _median = train_choice(Path(str(h["train_log"])), models)
    if fit_config != config:
        raise SystemExit(f"{path}: {h['train_log']} chose {fit_config}, not {config}")
    rule = RULES["v3"] if part is None else DROPS[part]
    kw: dict[str, Any] = {
        "lookback_s": rule.lookback_s,
        "initial_prompt": bool(st["use_initial_prompt"]),
        "prompt_before_start": rule.prompt_before_start,
        "dedup_max_n": rule.dedup_max_n,
    }
    for r in files:
        for k, t in enumerate(r["turns"]):
            try:
                check_turn(t, tau, GUARD_S, guarded=True, **kw)
            except ValueError as e:
                raise SystemExit(f"{path}: {r['utt']} turn {k}: not its rule's: {e}") from e
    return {
        "path": path, "part": part, "models": models, "config": config, "seed": seed,
        "tau": tau, "sha": h["model_sha256"], "files": files, "stream": f"{sd}/{ss}",
        "build": str(h["build"]), "by_centre": rule.lookback_s > 0, "header": h,
    }  # fmt: skip


def per_file(run: dict[str, Any], order: list[str], by_centre: bool) -> list[Counts]:
    """The loop's counts per file, in step 1's order (step2_v2_score.py's count)."""
    by_utt = {str(x["utt"]): x for x in run["files"]}
    if sorted(by_utt) != sorted(order):
        raise SystemExit(f"{run['path']}: its files are not step 1's selection set")
    per = []
    for u in order:
        c = Counts()
        for t in by_utt[u]["turns"]:
            c.add(
                count_turn(
                    t, la2_decide(recorded(t)), guarded=True, memory=True, by_centre=by_centre
                )
            )
        per.append(c)
    words = sum(c.words for c in per)
    if (len(per), words) != (FILES, WORDS):
        raise SystemExit(f"{run['path']}: {len(per)} files, {words} words")
    return per


def mechanism(
    run: dict[str, Any], order: list[str], by_centre: bool
) -> tuple[list[int], list[int]]:
    """Per file: the offers after a commit, and those that stop at the first word."""
    by_utt = {str(x["utt"]): x for x in run["files"]}
    after: list[int] = []
    first: list[int] = []
    for u in order:
        offers = [o for t in by_utt[u]["turns"] for o in offers_of_turn(t, run["tau"], by_centre)]
        a = [o for o in offers if o.context != "OPEN"]
        after.append(len(a))
        first.append(sum(1 for o in a if o.stop == "START" or o.guard_first))
    return after, first


def score(
    args: argparse.Namespace,
    score_log: str,
    say: Callable[[str], None],
    stop: Callable[[str], NoReturn],
    write_log: Callable[[], None],
) -> None:
    """The scoring mode: the VALIDITY lines, then the COMPARATOR, ARM, ATTRIBUTION and
    BESIDE lines."""
    # ---- VALIDITY
    try:
        say(f"VALIDITY {repro(args.repro_smoke, args.comparator_smoke)}")
    except Stopped:
        raise
    except SystemExit as e:
        stop(f"the reproduction smoke: {e}")
    comp = check_run(args.comparator, None, args.tau_log)
    arms = {p: check_run(getattr(args, p), p, args.tau_log) for p in PARTS}
    arm_h = {p: {**r["header"], "path": r["path"]} for p, r in arms.items()}
    say(
        builds(
            read_run(args.repro_smoke)[0], read_run(args.comparator_smoke)[0], comp["header"], arm_h
        )
    )
    chain = lineage_v3(comp["models"], 2)
    say(
        f"VALIDITY lineage: {comp['models']} is M'(2) of the v3 lineage, its streams "
        f"{', '.join(str(x) for x in chain)}; {comp['config']}_s{comp['seed']} at tau "
        f"{comp['tau']:.2f}, as {args.tau_log} chose it on {comp['stream']}"
    )
    for r in (comp, *arms.values()):
        rule = RULES["v3"] if r["part"] is None else DROPS[r["part"]]
        name = "the v3 rule" if r["part"] is None else f"v3 without {NAMES[r['part']]}"
        unchecked = ""
        if not rule.lookback_s:  # the registration's A1: the replay records no prompt
            unchecked = (
                "; no prompt recorded (without a lookback the replay records none: v2's "
                "prompt holds by its code path, unchecked here)"
            )
        say(
            f"VALIDITY {name}: {r['path']} (build {str(r['build'])[:7]}, clean; guarded; tail "
            f"guard {GUARD_S} s); lookback {rule.lookback_s} s, prompt before the decode start "
            f"{rule.prompt_before_start}, dedup up to {rule.dedup_max_n}; every turn follows "
            f"its rule (check_turn); counted by {'centre' if r['by_centre'] else 'start'}"
            f"{unchecked}"
        )

    # ---- step 1's anchors, per file, in step 1's order (step2_v2_score.py's)
    anchors = args.anchors.read_text().splitlines()
    for f in (args.labels / f"{SEL}.parquet", args.labels / f"{SEL}.utterances.parquet"):
        if f"# sha256 {sha(f)} {f}" not in anchors:
            stop(f"{f}: sha256 not the anchors log's")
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
        stop("the anchors log has no guarded ANCHORS line")
    got_a = (la_tot.commits, la_tot.correct_commits, la_tot.correct_words, orc_tot.correct_words)
    want_a = (int(ma.group(1)), int(ma.group(2)), int(mw.group(1)), int(mw.group(3)))
    if got_a != want_a:
        stop(f"step 1's anchors {got_a}, not the anchors log's {want_a}")
    say(
        f"VALIDITY anchors: on step 1's stream, LA-2 commits {got_a[0]} (correct {got_a[1]}), "
        f"correct-committed {got_a[2]}, the oracle {got_a[3]}: the anchors log's totals"
    )
    rng = random.Random(0)
    dr = [[rng.randrange(len(order)) for _ in order] for _ in range(BOOT)]
    la_cw = [c.correct_words for c in la2]
    orc_cw = [c.correct_words for c in orc]
    every = list(range(len(order)))

    def g_at(m: list[int], ix: list[int]) -> float:
        return g_of(sum(m[i] for i in ix), sum(la_cw[i] for i in ix), sum(orc_cw[i] for i in ix))

    def stats(r: dict[str, Any], by_centre: bool) -> dict[str, Any]:
        per = per_file(r, order, by_centre)
        m = [c.correct_words for c in per]
        cc = [c.correct_commits for c in per]
        cm = [c.commits for c in per]
        after, first = mechanism(r, order, by_centre)

        def share(ix: list[int]) -> float:
            den = sum(after[i] for i in ix)
            return sum(first[i] for i in ix) / den if den else float("nan")

        def fcr(ix: list[int]) -> float:
            return rate(sum(cc[i] for i in ix), sum(cm[i] for i in ix))

        return {
            "m": m, "cm": cm, "after": after, "first": first,
            "g": g_at(m, every), "g_d": [g_at(m, d) for d in dr],
            "f": fcr(every), "f_d": [fcr(d) for d in dr],
            "s": share(every), "s_d": [share(d) for d in dr],
        }  # fmt: skip

    def loop_line(r: dict[str, Any], s: dict[str, Any]) -> str:
        lo, hi = pct(s["g_d"])
        flo, fhi = pct(s["f_d"])
        return (
            f"LOOP {r['config']}_s{r['seed']} (tau {r['tau']:.2f}): g_cl = {s['g']:.4f} "
            f"[{lo:.4f}, {hi:.4f}] (model {sum(s['m'])} on its own stream; LA-2 {sum(la_cw)}, "
            f"oracle {sum(orc_cw)} on step 1's; of {WORDS} words); false-commit rate "
            f"{s['f']:.4f} [{flo:.4f}, {fhi:.4f}] ({sum(s['cm'])} commits)"
        )

    def mech_text(s: dict[str, Any]) -> str:
        lo, hi = pct(s["s_d"])
        return (
            f"after a commit, {sum(s['first'])} of {sum(s['after'])} offers stop at the first "
            f"word: {s['s']:.4f} [{lo:.4f}, {hi:.4f}]"
        )

    cs = stats(comp, True)
    want = loop_line(comp, cs)
    if want not in score_log.splitlines():
        stop(f"the comparator's LOOP line is not {args.score_log}'s: {want}")
    say(f"VALIDITY comparator: its LOOP line equals {args.score_log}'s: {want}")
    mlo, mhi = pct(cs["s_d"])
    mine = (
        str(sum(cs["first"])),
        str(sum(cs["after"])),
        f"{cs['s']:.4f}",
        f"{mlo:.4f}",
        f"{mhi:.4f}",
    )
    logged = [m.groups() for m in map(MECH.match, score_log.splitlines()) if m]
    if logged != [mine]:
        stop(f"the comparator's mechanism {mine}, not {args.score_log}'s {logged}")
    say(f"VALIDITY mechanism: the comparator's ({mech_text(cs)}) equals {args.score_log}'s")
    say(f"COMPARATOR (the v3 rule): {want}; mechanism {mech_text(cs)}")

    def paired(a: list[float], b: list[float]) -> tuple[float, float]:
        return pct([x - y for x, y in zip(a, b, strict=True)])

    def arm_lines(r: dict[str, Any], s: dict[str, Any], label: str) -> None:
        part = r["part"]
        lo, hi = pct(s["g_d"])
        flo, fhi = pct(s["f_d"])
        say(
            f"{label}: g_cl = {s['g']:.4f} [{lo:.4f}, {hi:.4f}] (model {sum(s['m'])}); "
            f"false-commit rate {s['f']:.4f} [{flo:.4f}, {fhi:.4f}] ({sum(s['cm'])} commits); "
            f"mechanism {mech_text(s)}"
        )
        dlo, dhi = paired(cs["g_d"], s["g_d"])
        say(
            f"ATTRIBUTION {part}: the comparator minus the loop without {NAMES[part]}, "
            f"paired by file: Delta g_cl = "
            f"{cs['g'] - s['g']:+.4f} [{dlo:+.4f}, {dhi:+.4f}] -> {reading(dlo, dhi, part, FILES)}"
        )
        flo2, fhi2 = paired(cs["f_d"], s["f_d"])
        slo, shi = paired(cs["s_d"], s["s_d"])
        say(
            f"BESIDE {part}: Delta false-commit rate {cs['f'] - s['f']:+.4f} [{flo2:+.4f}, "
            f"{fhi2:+.4f}]; Delta mechanism share {cs['s'] - s['s']:+.4f} [{slo:+.4f}, "
            f"{shi:+.4f}] (the comparator minus the loop)"
        )

    by_start: dict[str, Any] = {}
    for p in PARTS:
        r = arms[p]
        s = stats(r, r["by_centre"])
        if p == "lookback":
            by_start = s
        arm_lines(r, s, f"ARM {p} (v3 without {NAMES[p]})")
    write_log()  # the registered lines are kept whatever the descriptive count does
    r = arms["lookback"]
    try:
        s = stats(r, True)
    except Stopped:
        raise
    except (SystemExit, ValueError) as e:
        say(f"BESIDE lookback, by centre (descriptive): not counted: {e}")
    else:
        lo, hi = pct(s["g_d"])
        dlo, dhi = paired(cs["g_d"], s["g_d"])
        same = all(s[k] == by_start[k] for k in ("m", "cm", "after", "first"))
        say(
            f"BESIDE lookback, by centre (descriptive): g_cl = {s['g']:.4f} [{lo:.4f}, {hi:.4f}] "
            f"(model {sum(s['m'])}); Delta g_cl = {cs['g'] - s['g']:+.4f} [{dlo:+.4f}, "
            f"{dhi:+.4f}]; per file, "
            + (
                "the same counts as by start (expected: without a lookback every decode starts "
                "at the committed end, so by start and by centre take the same fresh words)"
                if same
                else "counts that differ from those by start"
            )
        )
    write_log()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--repro", type=Path, default=None, help="the reproduction smoke (alone)")
    ap.add_argument("--against", type=Path, default=None, help="the comparator's smoke (alone)")
    ap.add_argument("--comparator", type=Path, default=None)
    for part in PARTS:
        ap.add_argument(
            f"--{part}", type=Path, default=None, help=f"the loop without {NAMES[part]}"
        )
    ap.add_argument("--repro-smoke", type=Path, default=None)
    ap.add_argument("--comparator-smoke", type=Path, default=None)
    ap.add_argument("--tau-log", type=Path, default=None)
    ap.add_argument("--anchors", type=Path, default=None)
    ap.add_argument("--score-log", type=Path, default=None, help="step2_v2_score.py --v3's log")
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
    files = ("repro", "against", "comparator", *PARTS, "repro_smoke", "comparator_smoke",
             "tau_log", "anchors", "score_log")  # fmt: skip
    absent = [n for n in files if getattr(args, n) is not None and not getattr(args, n).is_file()]
    if absent:  # an argument error, before any VALIDITY line: no STOP line
        raise SystemExit(f"not a file: {', '.join('--' + n.replace('_', '-') for n in absent)}")
    lines = [f"# v3_attribution_score.py build {build}; {' '.join(sys.argv[1:])}"]

    def say(line: str) -> None:
        lines.append(line)
        print(line, flush=True)

    def write_log() -> None:
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            args.log.write_text("\n".join(lines) + "\n")

    def stop(why: str) -> NoReturn:
        say(f"STOP: {why}")
        write_log()
        raise Stopped(1)

    if args.repro or args.against:
        if not (args.repro and args.against and args.comparator) or any(
            getattr(args, p) for p in PARTS
        ):
            raise SystemExit("--repro takes --against and --comparator, and nothing to score")

        stopping(lambda: say(repro_check(args.repro, args.against, args.comparator)), stop)
        write_log()
        return
    need = (
        "comparator",
        *PARTS,
        "repro_smoke",
        "comparator_smoke",
        "tau_log",
        "anchors",
        "score_log",
    )
    missing = [n for n in need if getattr(args, n) is None]
    if missing:
        raise SystemExit(f"scoring needs {', '.join('--' + m.replace('_', '-') for m in missing)}")
    score_log = args.score_log.read_text()
    if not score_log.startswith("# step2_v2_score.py") or "--v3" not in score_log.splitlines()[0]:
        raise SystemExit(f"{args.score_log}: not step2_v2_score.py --v3's log")

    stopping(lambda: score(args, score_log, say, stop, write_log), stop)


if __name__ == "__main__":
    main()
