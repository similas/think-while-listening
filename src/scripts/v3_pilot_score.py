"""The v3 lookback pilot's four numbers, v2 rule and v3 rule side by side (descriptive).

Ali, 2026-12-03: "Report the four numbers side by side. If first-word survival
and stops don't move, say so and v3 stops there." No registration and no
hypothesis test; the one decision is the GO line, Ali's rule of 2026-12-08:
"GO if first-word survival after a commit rises by ≥ 5 points and stops at
the first word fall", applied to the pooled shares, exactly (``go_line``).
Reads the two arms v3_pilot.py wrote, on the same 20 files, and prints for
each arm, over the offers AFTER A COMMIT (twl.step2_stops: an offered
hypothesis the runaway guard keeps, with a scored fresh word, after the model
committed earlier in its turn):
- FIRST-WORD SURVIVAL: the share whose first scored fresh word survives:
  its number unit aligns to a final unit (twl.step2_stops.Offer.
  survives_first) that no earlier commit in the turn reached (not
  taken_first; under v3 the last committed word, decoded again with its
  centre past the committed end, would otherwise "survive").
- FIRST-WORD P: the median P of that word.
- STOPS AT THE FIRST WORD: the share whose prefix stops there, by a P below
  tau or by the tail guard (v2's mechanism, Ali's C (b): START or guard
  first).
and, over the files' final scored words, the CORRECT-COMMITTED FRACTION of
the arm's own loop (twl.step2_count.count_turn on the recorded commits,
guarded, with memory, as the closed-loop scorer counts a loop). On the v3
arm a word is fresh by its centre (by_centre), as the v3 rule selects it.

Each with a 95 % percentile bootstrap CI over the 20 files (2000 resamples,
seed 0, one set of draws for every number and both arms), and the paired
difference v3 - v2 with its CI over the same draws. A resample with no offer
after a commit in an arm has no share or median there: a NOTE line counts
such resamples, and the CI is over the rest. Beside, per arm, no CI: the
offers, the first words whose final unit was taken and the three offer
numbers without those offers (EXCLUDED), the commits and their false-commit
rate, duplicates, unaligned and pending commits, the first words with no
number token, the words the v3 rule discarded and deduped, and the audio
decoded (the offered hypotheses' spans; a frozen one is never decoded). Under
v3 a record's buffer_s is the decoded span, from the decode start.

VALIDITY: both headers name the same clean build, model file (sha256), tau,
settings and files, the arm's rule (v3_pilot_plan.RULES) and no --limit; the
files are pilot_files of the model's manifest; both arms hold the same files
in the same order with the same turns and finals; every turn follows its
arm's rule (twl.step2_v2.check_turn).

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    v3_pilot_score.py --v2 results/raw/step2/v3_pilot_v2/pilot.jsonl
        --v3 results/raw/step2/v3_pilot_v3/pilot.jsonl [--log FILE]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import statistics
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from scripts.v3_pilot_plan import RULES, Rule, pilot_files
from twl.step2_count import Counts, count_turn, la2_decide
from twl.step2_stops import Offer, offers_of_turn
from twl.step2_v2 import check_turn

SEED = 0
BOOT = 2000  # resamples, as every step-2 scorer (scripts.la_operating_point.BOOT)


def recorded(turn: dict[str, Any]) -> set[tuple[int, int]]:
    """(h, i) of the model's commits, h counting the offered (not frozen)
    hypotheses: step2_closed_loop_score.recorded, which imports pyarrow."""
    out: set[tuple[int, int]] = set()
    h = 0
    for hyp in turn["hyps"]:
        if hyp["frozen"]:
            continue
        h += 1
        out |= {(h, int(i)) for i in hyp.get("committed_idx", [])}
    return out


@dataclass(frozen=True)
class FileStats:
    """One file's offers after a commit and its loop's counts, for one arm."""

    after: list[Offer]
    counts: Counts
    offers: int  # every offer, from the open or after a commit
    decoded_s: float  # audio decoded: the offered hypotheses' spans (frozen: never decoded)
    discarded: int = 0  # words the v3 rule discarded (centre before the committed end)
    deduped: int = 0  # words its dedup dropped


def file_stats(
    rec: dict[str, Any], tau: float, rule: Rule, guard_s: float, initial_prompt: bool = True
) -> FileStats:
    """A file's stats under its arm's rule; raises if a turn breaks the rule."""
    by_centre = rule.lookback_s > 0
    after: list[Offer] = []
    counts = Counts()
    offers, decoded, discarded, deduped = 0, 0.0, 0, 0
    for turn in rec["turns"]:
        check_turn(
            turn,
            tau,
            guard_s,
            True,
            lookback_s=rule.lookback_s,
            initial_prompt=initial_prompt,
            prompt_before_start=rule.prompt_before_start,
            dedup_max_n=rule.dedup_max_n,
        )
        offs = offers_of_turn(turn, tau, by_centre=by_centre)
        offers += len(offs)
        after += [o for o in offs if o.context != "OPEN"]
        counts.add(
            count_turn(
                turn, la2_decide(recorded(turn)), guarded=True, memory=True, by_centre=by_centre
            )
        )
        live = [h for h in turn["hyps"] if not h["frozen"]]
        decoded += sum(float(h["buffer_s"]) for h in live)
        discarded += sum(len(h.get("discarded_words", [])) for h in live)
        deduped += sum(len(h.get("deduped_words", [])) for h in live)
    return FileStats(after, counts, offers, decoded, discarded, deduped)


def read_arm(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return lines[0]["header"], lines[1:]


def check_headers(h2: dict[str, Any], h3: dict[str, Any], files: list[str]) -> None:
    """Raise SystemExit unless the two arms are the pilot's, as VALIDITY says."""
    for rule, h in (("v2", h2), ("v3", h3)):
        want = dataclasses.asdict(RULES[rule])
        if h["rule"] != rule or h["lookback_s"] != RULES[rule].lookback_s:
            raise SystemExit(f"--{rule}: rule {h['rule']}, lookback {h['lookback_s']}")
        if h["rule_options"] != want:
            raise SystemExit(f"--{rule}: options {h['rule_options']}, the plan's {want}")
        if str(h["build"]).endswith("-dirty") or h["limit"]:
            raise SystemExit(f"--{rule}: a dirty build or a smoke run")
        if h["files"] != files:
            raise SystemExit(f"--{rule}: its files are not the pilot's")
    same = ("build", "model_file", "model_sha256", "tau", "settings", "config", "seed")
    differ = [k for k in same if h2[k] != h3[k]]
    if differ:
        raise SystemExit(f"the arms differ in {differ}")


def check_records(r2: list[dict[str, Any]], r3: list[dict[str, Any]], files: list[str]) -> None:
    """Raise SystemExit unless both arms hold the files with the same turns and finals."""
    for rule, recs in (("v2", r2), ("v3", r3)):
        if sorted(r["utt"] for r in recs) != files:
            raise SystemExit(f"--{rule}: its records are not the pilot's files")
    by2 = {r["utt"]: r for r in r2}
    for r in r3:
        t2, t3 = by2[r["utt"]]["turns"], r["turns"]
        keys = ("origin_s", "opens_s", "endpoint_s", "final_words")
        same = len(t2) == len(t3) and all(
            a[k] == b[k] for a, b in zip(t2, t3, strict=True) for k in keys
        )
        if not same:
            raise SystemExit(f"{r['utt']}: the arms' turns or finals differ")


def pct(vals: Sequence[float]) -> tuple[float, float]:
    v = sorted(x for x in vals if x == x)
    if not v:
        return float("nan"), float("nan")
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


Stat = Callable[[Sequence[FileStats]], float]


def share(pick: Callable[[Offer], bool]) -> Stat:
    """The share of offers after a commit that `pick` holds for; NaN if none."""

    def f(fs: Sequence[FileStats]) -> float:
        offs = [o for s in fs for o in s.after]
        return sum(map(pick, offs)) / len(offs) if offs else float("nan")

    return f


def survives(o: Offer) -> bool:
    """The first word survives, into a final unit no earlier commit reached."""
    return o.survives_first and not o.taken_first


def median_p(fs: Sequence[FileStats]) -> float:
    ps = [o.p_first for s in fs for o in s.after]
    return statistics.median(ps) if ps else float("nan")


def fraction(fs: Sequence[FileStats]) -> float:
    words = sum(s.counts.words for s in fs)
    return sum(s.counts.correct_words for s in fs) / words


def stops(o: Offer) -> bool:
    return o.stop == "START" or o.guard_first


GO_RULE = (
    'Ali, 2026-12-08: "GO if first-word survival after a commit rises by ≥ 5 points and stops '
    'at the first word fall"'
)
GO_RISE = Fraction(5, 100)


def pooled(pick: Callable[[Offer], bool], fs: Sequence[FileStats]) -> tuple[int, int]:
    """The offers after a commit that `pick` holds for, and all of them."""
    offs = [o for s in fs for o in s.after]
    return sum(map(pick, offs)), len(offs)


def go_line(v2: Sequence[FileStats], v3: Sequence[FileStats]) -> str:
    """Ali's go/no-go on the pooled shares' differences, v3 - v2, as exact
    fractions, so no rounding decides it: GO iff survival rises by at least
    0.05 and the stops at the first word fall. An arm with no offer after a
    commit has no share: STOP."""
    (k2, n2), (k3, n3) = pooled(survives, v2), pooled(survives, v3)
    (j2, _), (j3, _) = pooled(stops, v2), pooled(stops, v3)
    if not (n2 and n3):
        return f"STOP, {GO_RULE}: an arm has no offer after a commit (v2 {n2}, v3 {n3})"
    ds = Fraction(k3, n3) - Fraction(k2, n2)
    dt = Fraction(j3, n3) - Fraction(j2, n2)
    go = ds >= GO_RISE and dt < 0
    return (
        f"{'GO' if go else 'STOP'}, {GO_RULE}: first-word survival v3 - v2 = {k3}/{n3} - "
        f"{k2}/{n2} = {float(ds):+.6f}, at least +0.05: {ds >= GO_RISE}; stops at the first "
        f"word v3 - v2 = {j3}/{n3} - {j2}/{n2} = {float(dt):+.6f}, below 0: {dt < 0}"
    )


NUMBERS: list[tuple[str, Stat]] = [
    ("FIRST-WORD SURVIVAL after a commit", share(survives)),
    ("FIRST-WORD P after a commit (median)", median_p),
    ("STOPS AT THE FIRST WORD after a commit (P-stop or guard first)", share(stops)),
    ("CORRECT-COMMITTED FRACTION", fraction),
]


def side_by_side(
    v2: Sequence[FileStats], v3: Sequence[FileStats], draws: Sequence[Sequence[int]]
) -> list[str]:
    """The four numbers' lines: each arm's point and CI, and v3 - v2 paired."""
    out = []
    for name, stat in NUMBERS:
        p2, p3 = stat(v2), stat(v3)
        b2 = [stat([v2[i] for i in d]) for d in draws]
        b3 = [stat([v3[i] for i in d]) for d in draws]
        bd = [y - x for x, y in zip(b2, b3, strict=True)]
        lo2, hi2 = pct(b2)
        lo3, hi3 = pct(b3)
        lod, hid = pct(bd)
        out.append(
            f"{name}: v2 {p2:.4f} [{lo2:.4f}, {hi2:.4f}]; v3 {p3:.4f} [{lo3:.4f}, {hi3:.4f}]; "
            f"v3 - v2 {p3 - p2:+.4f} [{lod:+.4f}, {hid:+.4f}]"
        )
        gone = sum(1 for x in bd if x != x)
        if gone:
            out.append(f"  NOTE: {gone} of {len(draws)} resamples have no value in an arm")
    return out


def excluded(rule: str, fs: Sequence[FileStats]) -> str:
    """One arm's three offer numbers without the offers whose first word's
    final unit was taken, no CI."""
    kept = [
        FileStats([o for o in s.after if not o.taken_first], s.counts, s.offers, s.decoded_s)
        for s in fs
    ]
    n = sum(len(s.after) for s in kept)
    return (
        f"EXCLUDED {rule}: without the {sum(len(s.after) for s in fs) - n} offers whose first "
        f"word's final unit was taken, {n} offers after a commit: survival "
        f"{NUMBERS[0][1](kept):.4f}, median P {NUMBERS[1][1](kept):.4f}, stops at the first "
        f"word {NUMBERS[2][1](kept):.4f}"
    )


def beside(rule: str, fs: Sequence[FileStats]) -> str:
    """One arm's counts, no CI."""
    c = Counts()
    for s in fs:
        c.add(s.counts)
    after = [o for s in fs for o in s.after]
    rate = 1 - c.correct_commits / c.commits if c.commits else float("nan")
    return (
        f"ARM {rule}: {sum(s.offers for s in fs)} offers, {len(after)} after a commit "
        f"({sum(map(survives, after))} first words survive, "
        f"{sum(o.taken_first for o in after)} whose final unit was taken, "
        f"{sum(o.stop == 'START' for o in after)} P-stops at the first word, "
        f"{sum(o.guard_first and o.stop != 'START' for o in after)} guard-first without one, "
        f"{sum(not o.token_first for o in after)} first words with no number token); "
        f"{c.words} final scored words, {c.correct_words} correct-committed; {c.commits} "
        f"commits, {c.correct_commits} correct, false-commit rate {rate:.4f}; duplicate "
        f"{c.duplicate}, unaligned {c.unaligned}, pending {c.pending_left}, blocked "
        f"{c.blocked}; words discarded {sum(s.discarded for s in fs)}, deduped "
        f"{sum(s.deduped for s in fs)}; decoded audio {sum(s.decoded_s for s in fs):.1f} s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--v2", type=Path, required=True, help="the v2 arm's pilot.jsonl")
    ap.add_argument("--v3", type=Path, required=True, help="the v3 arm's pilot.jsonl")
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    lines: list[str] = []

    def say(line: str) -> None:
        print(line, flush=True)
        lines.append(line)
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            args.log.write_text("\n".join(lines) + "\n")

    build = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    say(f"# v3_pilot_score.py build {build}; {' '.join(sys.argv[1:])}")
    h2, r2 = read_arm(args.v2)
    h3, r3 = read_arm(args.v3)
    models = Path(h2["model_file"]).parent.parent
    files = pilot_files(json.loads((models / "manifest.json").read_text())["held_out"])
    check_headers(h2, h3, files)
    check_records(r2, r3, files)
    guard_s = float(h2["settings"]["tail_guard_s"])
    prompt = bool(h2["settings"]["use_initial_prompt"])
    by2 = {r["utt"]: r for r in r2}
    by3 = {r["utt"]: r for r in r3}
    s2 = [file_stats(by2[f], h2["tau"], RULES["v2"], guard_s, prompt) for f in files]
    s3 = [file_stats(by3[f], h3["tau"], RULES["v3"], guard_s, prompt) for f in files]
    say(
        f"VALIDITY: both arms build {h2['build'][:12]} (clean), {h2['model_file']} (sha256 "
        f"{h2['model_sha256'][:12]}...), tau {h2['tau']}, the same settings; rule v2 "
        f"{h2['rule_options']}, v3 {h3['rule_options']}; the pilot's {len(files)} files with "
        "the same turns and finals; every turn follows its arm's rule"
    )
    rng = random.Random(SEED)
    draws = [[rng.randrange(len(files)) for _ in files] for _ in range(BOOT)]
    say(
        f"FILES {len(files)}; CIs: 95 % percentile bootstrap over files, {BOOT} resamples, "
        f"seed {SEED}, one set of draws for every number and both arms"
    )
    for line in side_by_side(s2, s3, draws):
        say(line)
    say(beside("v2", s2))
    say(beside("v3", s3))
    say(excluded("v2", s2))
    say(excluded("v3", s3))
    say(go_line(s2, s3))
    say(
        "DESCRIPTIVE: no registration and no hypothesis test; the one decision is the GO line, "
        "Ali's rule"
    )


if __name__ == "__main__":
    main()
