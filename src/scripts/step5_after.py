"""Step 5's scorers written after the data (the PRE-REGISTRATION of 35bbc6d).

Scorer written after the data. The registration named them before any test
file was read, kept Ali's definitions, and said the loop does not log what
B3 needs: "the final pass after the committed end is never decoded". Every
line that reports a number scored here, the VERDICT included, carries the
flag "Scorer written after the data"; the VALIDITY lines are checks.

Per set, on the verdict's loop (M'(2) seed 0) against LA-2 (its guarded
commits on step 1's stream), each arm on its own stream, paired by file, the
CIs percentile bootstrap over the set's files in step 1's order, 2000 draws,
seed 0 (the scorer's draws, step2_v2_score.py's):

- THE COMMITS of an arm in a turn: the words its committer commits, in
  order, counted by twl.step2_count's one counting function (the v3 loop's
  recorded commits with v3's fresh words by centre; LA-2's
  simulated_commits on step 1's stream). Checked against the set's scorer
  log, before any number: v3's correct-committed words, commits and false
  commits and LA-2's correct-committed words are its LOOP line's. HOLES,
  descriptive: the scored final words an arm neither commits nor hands to
  its tail (its stream ran past its own commits, then it committed again;
  guarded LA-2 after a runaway hypothesis).
- B3 (Ali: "WER against the corpus reference (wer_num) of the text the
  system hands on (committed words, then the final pass after the committed
  end): v3 minus LA-2, CI upper end at most +0.005"): per turn and arm, THE
  TEXT HANDED ON is the committed words joined as the live committer joins
  them (twl.commit's committed_text), then the decode of the turn's audio
  from the arm's committed end (the end of its last committed word; the
  turn's origin if it committed nothing) to the turn's endpoint, decoded as
  the live final decodes (src/twl/stt.py, "THE FINAL DECODES ONLY WHAT IS
  UNCOMMITTED": the config's model, no prompt, beam 1, temperature 0, the
  VAD filter, segments with no_speech_prob below 0.6). A file's turns
  joined in order; errors from twl.wer.wer_num against step 1's reference
  column, pooled over the set (errors over reference words). B3 HOLDS if
  the CI's upper end is at most +0.005; a failure with its point at or below
  +0.005 reads "not shown within the margin". Beside, labelled an
  approximation: the same with step 1's whole-turn final's words whose
  centre lies after the committed end (at or after: twl.survival_labels.
  is_fresh by centre, the v3 rule's) in place of the decode.
- WORD FINALISATION LATENCY: per scored word of a turn's final (the units
  g_cl counts), the time the commit that completes its final unit takes
  effect (the completing hypothesis's issue time plus its modelled decode
  time, the replay's `done`) minus the word's end; a word never committed
  (its final unit never credited to the arm, including a unit it committed
  wrongly or in part) takes the turn's endpoint (DECISION 5). Median and p95 (nearest rank,
  twl.step2_rules.quantile's) over words, pooled per set. Beside, the same on
  issue times.
- COMMITTED BEFORE END OF SPEECH: the share of those words whose commit
  takes effect at or before the turn's end of speech (step 1's speech_end_s).
- FIRST-WORD STALL RATE, one definition for both arms: among the offers
  after a commit (an offered, guard-kept hypothesis with a scored fresh
  word, after the arm's first commit in the turn: twl.step2_stops's offer
  set), the share at which the arm commits no fresh word. The v3 loop's
  count of such offers is checked against twl.step2_stops.offers_of_turn's
  and the scorer's MECHANISM line.
- THE VERDICT on a set: HOLDS only if B1, B2 (read off the set's scorer log
  as step5_report.py reads them) and B3 all hold there.

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    step5_after.py decode --set SET --labels LABELS --run LOOP_S0 --out TAILS
    step5_after.py score --name NAME --set SET --labels LABELS --run LOOP_S0
        --tails TAILS --score-log SCORE_LOG --log LOG
    step5_after.py report --out AFTER.md LOG...
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from scripts.commit_labels import CONFIG, SR, open_corpus, turn_audio, verify_files
from scripts.la_operating_point import BOOT
from scripts.step2_closed_loop_score import recorded
from scripts.step2_score import SELECTION_FROM, load
from scripts.step2_v2_score import pct
from scripts.step5_common import read_set
from scripts.step5_report import LOOP, bar1
from twl.commit import Word
from twl.config import load_config
from twl.step2_count import (
    Counts,
    Decide,
    Prepared,
    count_prepared,
    la2_decide,
    prepare_turn,
    words_of,
)
from twl.step2_rules import quantile
from twl.step2_stops import offers_of_turn
from twl.survival_labels import is_fresh, is_scored, num_units
from twl.wer import normalize_num, wer_num

FLAG = "Scorer written after the data"
B3_MARGIN = 0.005
ARMS = ("v3", "LA-2")


# ------------------------------------------------------------------ one turn, one arm
@dataclass
class ArmTurn:
    """One arm's commits in one turn, as the counting function made them."""

    counts: Counts
    committed: list[Word]  # in commit order
    commits_at: list[
        tuple[int, int, bool]
    ]  # per counted hypothesis: (h, words committed, scored fresh)

    @property
    def end_s(self) -> float:
        """The committed end: the end of the last committed word; 0 (the
        turn's origin, in turn time) if it committed nothing."""
        return max((w.end_s for w in self.committed), default=0.0)

    def text(self) -> str:
        """The committed words as twl.commit's committed_text joins them."""
        return " ".join(w.text for w in self.committed).strip()


def arm_turn(prep: Prepared, decide: Decide) -> ArmTurn:
    """count_prepared on the turn, recording what the decide commits."""
    committed: list[Word] = []
    at: list[tuple[int, int, bool]] = []

    def recording(h: int, fresh, eligible, units, aligned) -> set[int]:  # type: ignore[no-untyped-def]
        out = decide(h, fresh, eligible, units, aligned)
        committed.extend(fresh[i] for i in sorted(out))
        at.append((h, len(out), any(is_scored(w) for w in fresh)))
        return out

    return ArmTurn(count_prepared(prep, recording), committed, at)


def stall_counts(arm: ArmTurn) -> tuple[int, int]:
    """(offers after the arm's first commit in the turn, those it commits no
    fresh word at): an offer is a counted hypothesis with a scored fresh word."""
    offers = stalls = 0
    before = False
    for _h, n, scored in arm.commits_at:
        if scored and before:
            offers += 1
            stalls += n == 0
        before = before or n > 0
    return offers, stalls


def hole_words(arm: ArmTurn, turn: dict[str, Any]) -> int:
    """Scored words of the turn's final that the arm neither commits nor hands
    to its tail: those whose centre lies between the arm's own committed end
    and its stream's (the hypothesis's committed_end_s) at a hypothesis where
    the arm commits again, so its committed end passes them."""
    per_h: dict[int, list[Word]] = {}
    i = 0
    for h, n, _scored in arm.commits_at:
        per_h[h] = arm.committed[i : i + n]
        i += n
    own, gaps, h = 0.0, [], 0
    for hyp in turn["hyps"]:
        if hyp["frozen"]:
            continue
        h += 1
        new = per_h.get(h, [])
        if new:
            ce = float(hyp["committed_end_s"])
            if ce > own + 1e-6:
                gaps.append((own, ce))
            own = max(own, max(w.end_s for w in new))
    return sum(
        1
        for w in words_of(turn["final_words"])
        if is_scored(w) and any(a <= (w.start_s + w.end_s) / 2 < b for a, b in gaps)
    )


def b3_word(point: float, hi: float) -> str:
    """The registration's B3: HOLDS if the CI's upper end is at most the
    margin; a failure with its point at or below it is not shown within the
    margin, never worse."""
    if hi <= B3_MARGIN:
        return "HOLDS"
    return "NOT SHOWN WITHIN THE MARGIN" if point <= B3_MARGIN else "DOES NOT HOLD"


def word_times(
    arm: ArmTurn, turn: dict[str, Any], endpoint_t: float, speech_end_t: float
) -> list[tuple[float, float, bool]]:
    """Per scored word of the turn's final, in order: (latency to the commit's
    effect, latency to the completing hypothesis's issue, effect at or before
    the end of speech). Uncommitted: the endpoint, twice, and False. Times are
    turn times (from the turn's origin)."""
    final = words_of(turn["final_words"])
    done_of: dict[float, float] = {}
    for hyp in turn["hyps"]:
        if hyp["frozen"]:
            continue
        issued = float(hyp["issued_s"])
        if issued in done_of:
            raise ValueError(f"two offered hypotheses issued at {issued}")
        done_of[issued] = issued + float(hyp["modelled_ms"]) / 1000.0
    out: list[tuple[float, float, bool]] = []
    for j, (idx, _tokens) in enumerate(num_units([w.text for w in final])):
        got = arm.counts.credited_at.get(j)
        for i in idx:
            if not is_scored(final[i]):
                continue
            end = final[i].end_s
            if got is None:
                out.append((endpoint_t - end, endpoint_t - end, False))
            else:
                issued = got[0]
                done = done_of[issued]
                out.append((done - end, issued - end, done <= speech_end_t))
    return out


def approx_text(arm: ArmTurn, turn: dict[str, Any]) -> str:
    """The approximation beside B3: the committed words, then step 1's
    whole-turn final's words whose centre lies at or after the committed end."""
    rest = [w.text for w in words_of(turn["final_words"]) if is_fresh(w, arm.end_s, True)]
    return " ".join([arm.text(), *rest]).strip()


def errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(word errors, reference words), twl.wer.wer_num's."""
    n = len(normalize_num(reference))
    return round(wer_num(reference, hypothesis) * n), n


def tail_key(utt: str, k: int, end_s: float) -> str:
    return f"{utt}|{k}|{int(end_s * SR)}"


# ------------------------------------------------------------------ a set's arms
@dataclass
class FileArms:
    utt: str
    reference: str
    turns: list[dict[str, Any]]  # step 1's
    loop_turns: list[dict[str, Any]]
    arms: dict[str, list[ArmTurn]] = field(default_factory=dict)


def read_loop(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return recs[0]["header"], {str(r["utt"]): r for r in recs[1:]}


def set_arms(set_path: Path, labels: Path, run: Path) -> tuple[str, dict[str, Any], list[FileArms]]:
    """The set's files in step 1's order, each with both arms' turns."""
    corpus, uids, _sha = read_set(set_path)
    header, by_utt = read_loop(run)
    if int(header["args"][header["args"].index("--seed") + 1]) != 0 or not header["v3"]:
        raise SystemExit(f"{run}: not a v3 seed-0 loop")
    if Path(header["set"][0]).resolve() != set_path.resolve():
        raise SystemExit(f"{run}: its set is {header['set'][0]}, not {set_path}")
    step1, _ = load(labels, corpus, SELECTION_FROM, set(uids))
    utts = pq.read_table(
        labels / f"{corpus}.utterances.parquet", columns=["utt", "reference", "turns"]
    ).to_pylist()
    raw = {str(u["utt"]): u for u in utts}
    if sorted(by_utt) != sorted(f.utt for f in step1):
        raise SystemExit(f"{run}: its files are not step 1's set")
    out = []
    for f in step1:
        u, lr = raw[f.utt], by_utt[f.utt]
        if len(u["turns"]) != len(lr["turns"]):
            raise SystemExit(f"{f.utt}: the loop's turns are not step 1's")
        for a, b in zip(u["turns"], lr["turns"], strict=True):
            if (a["origin_s"], a["endpoint_s"]) != (b["origin_s"], b["endpoint_s"]):
                raise SystemExit(f"{f.utt}: a loop turn's origin or endpoint is not step 1's")
        fa = FileArms(f.utt, str(u["reference"]), u["turns"], lr["turns"])
        fa.arms["v3"] = [
            arm_turn(prepare_turn(t, guarded=True, by_centre=True), la2_decide(recorded(t)))
            for t in lr["turns"]
        ]
        fa.arms["LA-2"] = [
            arm_turn(prep, la2_decide(f.la2[True][k])) for k, prep in enumerate(f.prep[True])
        ]
        out.append(fa)
    return corpus, header, out


# ------------------------------------------------------------------ decode
def decode(args: argparse.Namespace) -> None:
    from twl.stt_engine import NO_SPEECH_MAX, _segments, load_pinned

    corpus, _header, files = set_arms(args.set, args.labels, args.run)
    if args.limit:  # a smoke: the set's first files, its own output
        files = files[: args.limit]
    cfg = load_config(CONFIG)
    want: dict[str, tuple[str, int, float]] = {}
    for fa in files:
        for k in range(len(fa.turns)):
            for arm in ARMS:
                end = fa.arms[arm][k].end_s
                want[tail_key(fa.utt, k, end)] = (fa.utt, k, end)
    head = {
        "set": str(args.set),
        "run": str(args.run),
        "model": cfg.stt.model,
        "compute_type": cfg.stt.compute_type,
        "language": cfg.stt.language,
        "limit": args.limit,
        "settings": "the live final's (src/twl/stt.py _transcribe): no prompt, beam 1, "
        f"temperature 0, VAD filter, no_speech_prob < {NO_SPEECH_MAX}",
    }
    done: set[str] = set()
    if args.out.exists():
        lines = args.out.read_text().splitlines()
        good = []
        for x in lines:
            try:
                good.append(json.loads(x))
            except json.JSONDecodeError:
                print(f"RESTART: dropped a line cut short in {args.out}")
        if not good or good[0].get("header") != head:
            raise SystemExit(f"{args.out}: another run's tails")
        done = {str(r["key"]) for r in good[1:]}
        args.out.write_text("".join(json.dumps(r) + "\n" for r in good))
        print(f"RESTART: {len(done)} tails already in {args.out}")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"header": head}) + "\n")
    cpus = list(cfg.stt.partial_cpus or cfg.stt.cpu_affinity)
    model = load_pinned(cfg.stt.model, cfg.stt.cpu_threads, cpus, cfg.stt.compute_type)
    verify_files(args.corpora, open_corpus(corpus, args.corpora).files)
    print(f"VALIDITY corpus: {corpus}'s files' sha256 verified")
    print(
        f"{FLAG}: {len(want)} tails over {len(files)} files ({sum(len(f.turns) for f in files)} "
        f"turns, the two arms' committed ends; one decode where they share one); "
        f"{len(want) - len(done & set(want))} to decode"
    )
    turns_of = {f.utt: f.turns for f in files}
    by_utt: dict[str, list[tuple[str, int, float]]] = defaultdict(list)
    for key, (u, k, end) in sorted(want.items()):
        if key not in done:
            by_utt[u].append((key, k, end))
    t0, n = time.perf_counter(), 0
    with args.out.open("a") as fh:
        for u, pcm in open_corpus(corpus, args.corpora).stream(set(by_utt)):
            for key, k, end in by_utt[u]:
                t = turns_of[u][k]
                audio = turn_audio(pcm, float(t["origin_s"]), float(t["endpoint_s"]))
                tail = audio[int(end * SR) :]
                w0 = time.perf_counter()
                text = ""
                if len(tail):
                    segs = _segments(
                        model, tail, language=cfg.stt.language, initial_prompt="", want_words=False
                    )
                    text = " ".join(
                        s.text.strip()
                        for s in segs
                        if s.no_speech_prob < NO_SPEECH_MAX and s.text.strip()
                    ).strip()
                rec = {
                    "key": key,
                    "utt": u,
                    "turn": k,
                    "from_s": end,
                    "audio_s": len(tail) / SR,
                    "wall_ms": (time.perf_counter() - w0) * 1000,
                    "text": text,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                n += 1
                if n % 200 == 0:
                    print(f"  {n} decoded in {time.perf_counter() - t0:.0f} s", flush=True)
    have = {json.loads(x).get("key") for x in args.out.read_text().splitlines()[1:]}
    missing = set(want) - have
    if missing:
        raise SystemExit(f"STOP: {len(missing)} tails not decoded")
    print(f"DONE: {n} tails decoded in {time.perf_counter() - t0:.0f} s; {len(want)} in {args.out}")


# ------------------------------------------------------------------ score
ci = pct  # step2_v2_score.py's percentile CI


def qsorted(v: npt.NDArray[np.float64], q: float) -> float:
    """twl.step2_rules.quantile on an already sorted array: the median (the
    mean of the middle two when even), else the nearest rank."""
    n = len(v)
    if n == 0:
        return float("nan")
    if q == 0.5:
        return float(v[n // 2]) if n % 2 else float((v[n // 2 - 1] + v[n // 2]) / 2)
    return float(v[max(0, math.ceil(q * n) - 1)])


def score(args: argparse.Namespace) -> None:
    lines: list[str] = []

    def say(x: str) -> None:
        print(x, flush=True)
        lines.append(x)

    args.log.unlink(missing_ok=True)  # a log is this run's or none (report checks it)
    corpus, header, files = set_arms(args.set, args.labels, args.run)
    tails = [json.loads(x) for x in args.tails.read_text().splitlines() if x.strip()]
    th = tails[0]["header"]
    if (
        Path(th["set"]).resolve() != args.set.resolve()
        or Path(th["run"]).resolve() != args.run.resolve()
        or th.get("limit") != 0
        or th["model"] != load_config(CONFIG).stt.model
    ):
        raise SystemExit(f"{args.tails}: not this set's and loop's full tails")
    tail_of = {str(r["key"]): str(r["text"]) for r in tails[1:]}
    s_log = args.score_log.read_text().splitlines()
    loop_m = next((m for x in s_log if (m := LOOP.search(x)) and m.group(1).endswith("_s0")), None)
    pbar = next((x for x in s_log if x.startswith("PRECISION BAR")), "")
    mech = next((x for x in s_log if x.startswith("MECHANISM (")), "")
    if loop_m is None or not pbar or not mech:
        raise SystemExit(f"{args.score_log}: no seed-0 LOOP, PRECISION BAR or MECHANISM line")
    say(f"# {args.name}: {FLAG} (the registration, 35bbc6d); {len(files)} files of {corpus}")
    say(f"VALIDITY loop: {args.run} (seed 0, tau {header['tau']}, build {header['build'][:7]})")
    # ---- the counting, checked against the scorer's LOOP line
    tot = {a: Counts() for a in ARMS}
    for fa in files:
        for a in ARMS:
            for at in fa.arms[a]:
                tot[a].add(at.counts)
    want = (
        int(loop_m.group(6)),
        int(loop_m.group(7)),
        int(loop_m.group(13)),
        int(loop_m.group(14)),
    )
    got = (
        tot["v3"].correct_words,
        tot["LA-2"].correct_words,
        tot["v3"].commits,
        tot["v3"].commits - tot["v3"].correct_commits,
    )
    if got != want:
        raise SystemExit(f"the arms' counts {got} are not {args.score_log}'s LOOP line's {want}")
    say(
        f"VALIDITY counts: correct-committed v3 {got[0]}, LA-2 {got[1]}; v3 commits {got[2]} "
        f"({got[3]} false): {args.score_log}'s seed-0 LOOP line"
    )
    tau = float(header["tau"])
    v3_offers = sum(
        sum(1 for o in offers_of_turn(t, tau, by_centre=True) if o.context != "OPEN")
        for fa in files
        for t in fa.loop_turns
    )
    mm = re.search(r"after a commit, (\d+) of (\d+) offers", mech)
    mine = sum(stall_counts(at)[0] for fa in files for at in fa.arms["v3"])
    if mm is None or not (mine == v3_offers == int(mm.group(2))):
        raise SystemExit(f"v3's offers after a commit: {mine}, step2_stops' {v3_offers}, {mech}")
    say(
        f"VALIDITY offers: v3's offers after a commit {mine}: step2_stops' and the MECHANISM line's"
    )
    missing = [
        tail_key(fa.utt, k, fa.arms[a][k].end_s)
        for fa in files
        for k in range(len(fa.turns))
        for a in ARMS
        if tail_key(fa.utt, k, fa.arms[a][k].end_s) not in tail_of
    ]
    if missing:
        raise SystemExit(f"{len(missing)} tails missing from {args.tails}")
    say(f"VALIDITY tails: every turn's two tails in {args.tails} ({len(tail_of)} decodes)")

    rng = random.Random(0)
    dr = [[rng.randrange(len(files)) for _ in files] for _ in range(BOOT)]

    # ---- B3 and its approximation
    def wer_lines(
        label: str, text_of: Callable[[FileArms, str, int], str]
    ) -> tuple[float, float, float]:
        e = {a: [0] * len(files) for a in ARMS}
        nref = [0] * len(files)
        for i, fa in enumerate(files):
            for a in ARMS:
                hyp = " ".join(t for k in range(len(fa.turns)) if (t := text_of(fa, a, k))).strip()
                e[a][i], nref[i] = errors(fa.reference, hyp)
        rate = {a: sum(e[a]) / sum(nref) for a in ARMS}
        rci = {a: ci([sum(e[a][i] for i in d) / sum(nref[i] for i in d) for d in dr]) for a in ARMS}
        diffs = [sum(e["v3"][i] - e["LA-2"][i] for i in d) / sum(nref[i] for i in d) for d in dr]
        dpt = rate["v3"] - rate["LA-2"]
        lo, hi = ci(diffs)
        say(
            f"{label}: WER v3 {rate['v3']:.4f} [{rci['v3'][0]:.4f}, {rci['v3'][1]:.4f}] "
            f"({sum(e['v3'])} errors of {sum(nref)} reference words); LA-2 {rate['LA-2']:.4f} "
            f"[{rci['LA-2'][0]:.4f}, {rci['LA-2'][1]:.4f}] ({sum(e['LA-2'])} errors); "
            f"v3 minus LA-2 {dpt:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        )
        return dpt, lo, hi

    def handed(fa: FileArms, a: str, k: int) -> str:
        at = fa.arms[a][k]
        return " ".join(x for x in (at.text(), tail_of[tail_key(fa.utt, k, at.end_s)]) if x)

    dpt, lo, hi = wer_lines(f"B3 ({FLAG}), the text handed on", handed)
    b3 = b3_word(dpt, hi)
    say(
        f"B3 ({FLAG}): v3 minus LA-2 {dpt:+.4f} [{lo:+.4f}, {hi:+.4f}]; the CI's upper end "
        f"{'at or below' if hi <= B3_MARGIN else 'above'} +{B3_MARGIN} -> {b3}"
    )
    wer_lines(
        f"B3 APPROXIMATION, BESIDE ({FLAG}; step 1's final's words after the committed end in "
        "place of the decode)",
        lambda fa, a, k: approx_text(fa.arms[a][k], fa.turns[k]),
    )
    holes = {
        a: [hole_words(fa.arms[a][k], t if a == "LA-2" else fa.loop_turns[k])
            for fa in files for k, t in enumerate(fa.turns)]
        for a in ARMS
    }  # fmt: skip
    say(
        f"HOLES ({FLAG}; descriptive): scored final words an arm neither commits nor hands to "
        "its tail (its stream ran past its own commits, then it committed again): "
        + "; ".join(
            f"{a} {sum(holes[a])} words in {sum(1 for x in holes[a] if x)} turns" for a in ARMS
        )
    )

    # ---- latency and committed before end of speech
    lat: dict[str, list[list[tuple[float, float, bool]]]] = {a: [] for a in ARMS}
    for fa in files:
        for a in ARMS:
            v: list[tuple[float, float, bool]] = []
            for k, t in enumerate(fa.turns):
                o = float(t["origin_s"])
                v += word_times(
                    fa.arms[a][k],
                    t if a == "LA-2" else fa.loop_turns[k],
                    float(t["endpoint_s"]) - o,
                    float(t["speech_end_s"]) - o,
                )
            lat[a].append(v)
    if [len(v) for v in lat["v3"]] != [len(v) for v in lat["LA-2"]]:
        raise SystemExit("the arms' finals differ in scored words")
    every = list(range(len(files)))
    for col, name in ((0, "the commit's effect"), (1, "the issue, beside")):
        arr = {a: [np.array([x[col] for x in v]) for v in lat[a]] for a in ARMS}
        whole = np.concatenate(arr["v3"])
        if qsorted(np.sort(whole), 0.95) != quantile(whole.tolist(), 0.95):
            raise SystemExit("qsorted is not twl.step2_rules.quantile")
        # per draw: one sorted pool, its median and p95, then dropped (memory)
        qs: dict[str, list[tuple[float, float]]] = {a: [] for a in ARMS}
        for d in [every, *dr]:
            for a in ARMS:
                v = np.sort(np.concatenate([arr[a][i] for i in d]))
                qs[a].append((qsorted(v, 0.5), qsorted(v, 0.95)))
        for qi, qn in ((0, "median"), (1, "p95")):
            pt = {a: qs[a][0][qi] for a in ARMS}
            bs = {a: [x[qi] for x in qs[a][1:]] for a in ARMS}
            dl, dh = ci([x - y for x, y in zip(bs["v3"], bs["LA-2"], strict=True)])
            say(
                f"LATENCY {qn} ({FLAG}; to {name}): v3 {pt['v3']:.3f} s "
                f"[{ci(bs['v3'])[0]:.3f}, {ci(bs['v3'])[1]:.3f}], LA-2 {pt['LA-2']:.3f} s "
                f"[{ci(bs['LA-2'])[0]:.3f}, {ci(bs['LA-2'])[1]:.3f}]; v3 minus LA-2 "
                f"{pt['v3'] - pt['LA-2']:+.3f} s [{dl:+.3f}, {dh:+.3f}]"
            )
    nw = sum(len(v) for v in lat["v3"])
    say(
        f"LATENCY words ({FLAG}): {nw} scored final words; never credited (their unit never "
        "committed whole and right: the endpoint): "
        f"v3 {nw - tot['v3'].correct_words}, LA-2 {nw - tot['LA-2'].correct_words}"
    )
    bef = {a: [sum(x[2] for x in v) for v in lat[a]] for a in ARMS}
    nwf = [len(v) for v in lat["v3"]]
    share = {a: sum(bef[a]) / nw for a in ARMS}
    sci = {a: ci([sum(bef[a][i] for i in d) / sum(nwf[i] for i in d) for d in dr]) for a in ARMS}
    sdl, sdh = ci(
        [sum(bef["v3"][i] - bef["LA-2"][i] for i in d) / sum(nwf[i] for i in d) for d in dr]
    )
    say(
        f"BEFORE END OF SPEECH ({FLAG}): v3 {sum(bef['v3'])}/{nw} = {share['v3']:.4f} "
        f"[{sci['v3'][0]:.4f}, {sci['v3'][1]:.4f}]; LA-2 {sum(bef['LA-2'])}/{nw} = "
        f"{share['LA-2']:.4f} [{sci['LA-2'][0]:.4f}, {sci['LA-2'][1]:.4f}]; v3 minus LA-2 "
        f"{share['v3'] - share['LA-2']:+.4f} [{sdl:+.4f}, {sdh:+.4f}]"
    )

    # ---- first-word stall
    off = {a: [sum(stall_counts(at)[0] for at in fa.arms[a]) for fa in files] for a in ARMS}
    stl = {a: [sum(stall_counts(at)[1] for at in fa.arms[a]) for fa in files] for a in ARMS}

    def rate_ci(a: str) -> tuple[float, float]:
        return ci([sum(stl[a][i] for i in d) / max(1, sum(off[a][i] for i in d)) for d in dr])

    srate = {a: sum(stl[a]) / max(1, sum(off[a])) for a in ARMS}
    fdl, fdh = ci(
        [
            sum(stl["v3"][i] for i in d) / max(1, sum(off["v3"][i] for i in d))
            - sum(stl["LA-2"][i] for i in d) / max(1, sum(off["LA-2"][i] for i in d))
            for d in dr
        ]
    )
    say(
        f"FIRST-WORD STALL ({FLAG}): v3 {sum(stl['v3'])} of {sum(off['v3'])} offers after a "
        f"commit = {srate['v3']:.4f} [{rate_ci('v3')[0]:.4f}, {rate_ci('v3')[1]:.4f}]; LA-2 "
        f"{sum(stl['LA-2'])} of {sum(off['LA-2'])} = {srate['LA-2']:.4f} "
        f"[{rate_ci('LA-2')[0]:.4f}, {rate_ci('LA-2')[1]:.4f}]; v3 minus LA-2 "
        f"{srate['v3'] - srate['LA-2']:+.4f} [{fdl:+.4f}, {fdh:+.4f}]"
    )
    say(f"FIRST-WORD STALL BESIDE ({FLAG}; v3's registered mechanism, copied): {mech}")

    # ---- the verdict
    g, glo, ghi = float(loop_m.group(3)), float(loop_m.group(4)), float(loop_m.group(5))
    b1, half = bar1(glo, ghi, g)
    b2 = "MET" if "the bar is met" in pbar else "NOT MET"
    holds = b1 == "HOLDS" and b2 == "MET" and b3 == "HOLDS"
    say(f"COPIED: {loop_m.group(0)}")
    say(f"COPIED: {pbar}")
    say(
        f"VERDICT {args.name} ({FLAG}: B3): {'HOLDS' if holds else 'DOES NOT HOLD'} "
        f"(B1 {b1}, g_cl {g:.4f} "
        f"[{glo:.4f}, {ghi:.4f}], {half}; B2 {b2}; B3 {b3}, {dpt:+.4f} [{lo:+.4f}, {hi:+.4f}])"
    )
    args.log.write_text("\n".join(lines) + "\n")


def report(args: argparse.Namespace) -> None:
    out = [
        "# Step 5 AFTER THE DATA: B3, the latency, committed before end of speech, the "
        "first-word stall, and the verdict per set",
        "",
        f"{FLAG} (the registration, 35bbc6d). Glue: every line is copied from the logs below.",
        "",
    ]
    for log in args.logs:
        body = log.read_text().splitlines() if log.is_file() else []
        if not any(x.startswith("VERDICT ") for x in body):
            raise SystemExit(f"{log}: missing, or no VERDICT line")
        out += [f"Log: {log}", "", "```", *body, "```", ""]
    args.out.write_text("\n".join(out))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    s = sub.add_parser("score")
    for q in (d, s):
        q.add_argument("--set", type=Path, required=True)
        q.add_argument("--labels", type=Path, required=True)
        q.add_argument("--run", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--corpora", type=Path, default=Path.home() / "corpora")
    d.add_argument("--limit", type=int, default=0, help="a smoke: the first N files only")
    s.add_argument("--name", required=True)
    s.add_argument("--tails", type=Path, required=True)
    s.add_argument("--score-log", type=Path, required=True)
    s.add_argument("--log", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("logs", type=Path, nargs="+")
    args = p.parse_args()
    {"decode": decode, "score": score, "report": report}[args.cmd](args)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
