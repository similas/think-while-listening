"""The v3 lookback (Ali, 2026-12-03): decode from before the committed end, keep by centre.

twl.label_replay.replay's lookback_s and its two options (the prompt before
the decode start, the dedup), twl.survival_labels.is_fresh,
twl.closed_loop.ModelCommitter's fresh_by_centre, twl.step2_v2.check_turn's
lookback_s, twl.step2_count's and twl.step2_stops' by_centre (and an offer's
taken_first); and the pilot's file draw (scripts.v3_pilot_plan) and scorer
(scripts.v3_pilot_score), on loops replayed with the shifting decoder.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import random

import numpy as np
import numpy.typing as npt
import pytest

from scripts.v3_pilot_plan import CORPUS, HELD_OUT, N_FILES, RULES, Rule, pilot_files
from scripts.v3_pilot_score import (
    NUMBERS,
    FileStats,
    check_headers,
    excluded,
    file_stats,
    go_line,
    recorded,
    side_by_side,
    survives,
)
from twl.closed_loop import ModelCommitter
from twl.commit import Word
from twl.label_replay import ReplaySettings, replay
from twl.step2_count import Counts, count_turn, la2_decide
from twl.step2_stops import Offer, offers_of_turn
from twl.step2_v2 import check_turn, prompt_text, repeated_prefix
from twl.survival_labels import HypWord, fresh_words, is_fresh

SR = 16000
SETTINGS = ReplaySettings(
    duty_max=0.6,
    min_uncommitted_s=1.0,
    agreement_n=2,
    tail_guard_s=0.3,
    use_initial_prompt=True,
    poll_s=0.05,
    min_decode_s=0.2,
    stop_secs=0.8,
)
TRUTH = [Word(f"w{i}", 0.5 * i, 0.5 * i + 0.4) for i in range(24)]
EP = 11.9 + 0.8
AUDIO_S = 12.0
LOOKBACK = 1.0


class Shifting:
    """Every word overlapping the buffer, clipped to it; every other decode
    places the words ``shift`` s off (0.15 s early by default), so a word can
    straddle the committed end. Records each decode's start, length and
    prompt."""

    def __init__(self, shift: float = -0.15) -> None:
        self.shift = shift
        self.calls: list[tuple[float, float]] = []
        self.prompts: list[str] = []

    def __call__(
        self, buf: npt.NDArray[np.float32], base_s: float, prompt: str
    ) -> tuple[list[HypWord], int]:
        end = base_s + len(buf) / SR
        self.calls.append((base_s, len(buf) / SR))
        self.prompts.append(prompt)
        shift = self.shift if len(self.calls) % 2 == 0 else 0.0
        out = []
        for w in TRUTH:
            s0, s1 = max(base_s, w.start_s + shift), min(end, w.end_s + shift)
            if s1 > s0:
                out.append(HypWord(Word(w.text, s0, s1), 0.9, -0.1, 0.01, segment=0))
        return out, 0


def pcm(seconds: float) -> npt.NDArray[np.float32]:
    return np.zeros(int(seconds * SR), np.float32)


def v3_model(p: float = 1.0) -> ModelCommitter:
    return ModelCommitter(
        predict=lambda rows: [p] * len(rows),
        tau=0.5,
        tail_guard_s=0.3,
        tail_cut=True,
        fresh_by_centre=True,
    )


def v3_turn(
    shift: float = -0.15, prompt_before_start: bool = False, dedup_max_n: int = 0
) -> tuple[dict[str, object], ModelCommitter, Shifting]:
    dec, m = Shifting(shift), v3_model()
    out = replay(
        pcm(AUDIO_S),
        TRUTH,
        dec,
        SETTINGS,
        EP,
        model=m,
        lookback_s=LOOKBACK,
        prompt_before_start=prompt_before_start,
        dedup_max_n=dedup_max_n,
    )
    final = [{"text": w.text, "start_s": w.start_s, "end_s": w.end_s} for w in TRUTH]
    return {"hyps": out.hyps, "final_words": final}, m, dec


def test_a_word_is_fresh_by_its_start_or_by_its_centre() -> None:
    straddler = Word("x", 1.85, 2.25)  # centre 2.05
    assert not is_fresh(straddler, 1.9)
    assert is_fresh(straddler, 1.9, by_centre=True)
    before = Word("y", 1.5, 2.2)  # centre 1.85
    assert not is_fresh(before, 1.9) and not is_fresh(before, 1.9, by_centre=True)
    hyp = [HypWord(w, 0.9, -0.1, 0.01) for w in (before, straddler)]
    assert [h.word.text for h in fresh_words(hyp, 1.9, by_centre=True)] == ["x"]


def test_each_decode_starts_a_lookback_before_the_committed_end() -> None:
    turn, _, dec = v3_turn()
    hyps = turn["hyps"]
    assert isinstance(hyps, list)
    decoded = [h for h in hyps if not h["frozen"]]
    assert len(decoded) == len(dec.calls) >= 3
    for h, (base, length) in zip(decoded, dec.calls, strict=True):
        assert h["decode_start_s"] == max(0.0, h["committed_end_s"] - LOOKBACK) == base
        assert h["buffer_s"] == pytest.approx(length, abs=1 / SR)
    assert any(h["decode_start_s"] > 0 for h in decoded)  # a lookback after a commit
    check_turn(turn, 0.5, lookback_s=LOOKBACK)


def words(raw: list[dict[str, object]]) -> list[Word]:
    return [Word(str(w["text"]), float(str(w["start_s"])), float(str(w["end_s"]))) for w in raw]


def test_words_whose_centre_lies_before_the_committed_end_are_discarded() -> None:
    turn, _, _ = v3_turn()
    hyps = turn["hyps"]
    assert isinstance(hyps, list)
    straddled = discarded = 0
    for h in hyps:
        if h["frozen"]:
            continue
        ce = h["committed_end_s"]
        kept, gone = words(h["words"]), words(h["discarded_words"])
        assert all(is_fresh(w, ce, by_centre=True) for w in kept)  # the record holds no other
        assert not any(is_fresh(w, ce, by_centre=True) for w in gone)
        assert len(h["p"]) == len(kept) and "deduped_words" not in h
        straddled += any(w.start_s < ce - 1e-9 for w in kept)
        discarded += len(gone)
    assert straddled and discarded  # the shifting decoder makes words straddle it


def test_with_an_earlier_shift_no_word_is_committed_twice() -> None:
    _, m, _ = v3_turn(shift=-0.15)
    texts = [w.text for w in m.committed]
    assert len(set(texts)) == len(texts)


def test_a_later_shift_commits_a_word_again_and_its_offer_is_taken_first() -> None:
    # 0.25 s late, the last committed word (0.4 s long) has its centre past
    # the committed end: it is kept, comes first, and P = 1 commits it again
    turn, m, _ = v3_turn(shift=0.25)
    texts = [w.text for w in m.committed]
    assert len(set(texts)) < len(texts)
    c = count_turn(turn, la2_decide(recorded(turn)), guarded=True, memory=True, by_centre=True)
    assert c.duplicate > 0 and c.commits == len(m.committed)
    offers = offers_of_turn(turn, 0.5, by_centre=True)
    taken = [o for o in offers if o.taken_first]
    assert taken and all(o.survives_first and not survives(o) for o in taken)
    assert not any(o.taken_first for o in offers_of_turn(v3_turn()[0], 0.5, by_centre=True))


def test_the_dedup_drops_a_repeated_committed_word() -> None:
    turn, m, _ = v3_turn(shift=0.25, dedup_max_n=5)
    texts = [w.text for w in m.committed]
    assert len(set(texts)) == len(texts)
    hyps = turn["hyps"]
    assert isinstance(hyps, list)
    assert any(h.get("deduped_words") for h in hyps)
    check_turn(turn, 0.5, lookback_s=LOOKBACK, dedup_max_n=5)
    with pytest.raises(ValueError, match="deduped without the dedup"):
        check_turn(turn, 0.5, lookback_s=LOOKBACK)
    with pytest.raises(ValueError, match="no deduped_words recorded"):
        check_turn(v3_turn(shift=0.25)[0], 0.5, lookback_s=LOOKBACK, dedup_max_n=5)
    c = count_turn(turn, la2_decide(recorded(turn)), guarded=True, memory=True, by_centre=True)
    assert c.duplicate == 0


def test_repeated_prefix_is_whisper_streamings_dedup() -> None:
    done = [Word("a", 0.0, 0.4), Word("b", 0.5, 0.9), Word("c", 1.0, 1.4)]
    new = [Word("c", 1.1, 1.5), Word("d", 1.6, 1.9)]
    assert repeated_prefix(done, new, 1.4, 0.4, 5) == 1
    assert repeated_prefix(done, [Word("b", 1.0, 1.2), Word("c", 1.3, 1.6)], 1.4, 0.4, 5) == 2
    assert repeated_prefix(done, new, 1.4, 0.4, 0) == 0
    assert repeated_prefix(done, new, 1.4, 1.4, 5) == 0  # no committed word inside the audio
    late = [Word("c", 2.5, 2.9)]
    assert repeated_prefix(done, late, 1.4, 0.4, 5) == 0  # not within 1 s of the committed end


def test_the_prompt_is_the_committed_text_or_the_text_before_the_decode_start() -> None:
    done = [Word("a", 0.0, 0.4), Word("b", 0.5, 0.9)]
    assert prompt_text(done) == "a b" and prompt_text(done, before_s=0.6) == "a"
    assert prompt_text([Word("x" * 150, 0, 1), Word("y" * 100, 1, 2)]) == (
        "x" * 99 + " " + "y" * 100
    )
    turn, m, dec = v3_turn()
    decoded = [h for h in turn["hyps"] if not h["frozen"]]  # type: ignore[attr-defined]
    assert [h["prompt"] for h in decoded] == dec.prompts
    assert dec.prompts[-1] and dec.prompts[-1] in prompt_text(m.committed)
    turn_b, _, dec_b = v3_turn(prompt_before_start=True)
    assert dec_b.prompts != dec.prompts
    check_turn(turn_b, 0.5, lookback_s=LOOKBACK, prompt_before_start=True)
    with pytest.raises(ValueError, match="prompt"):
        check_turn(turn_b, 0.5, lookback_s=LOOKBACK)
    with pytest.raises(ValueError, match="prompt"):
        check_turn(turn, 0.5, lookback_s=LOOKBACK, initial_prompt=False)


def test_the_counts_and_the_offers_read_the_records_by_centre() -> None:
    turn, m, _ = v3_turn()
    commits: set[tuple[int, int]] = set()
    h = 0
    for hyp in turn["hyps"]:  # type: ignore[attr-defined]
        if hyp["frozen"]:
            continue
        h += 1
        commits |= {(h, int(i)) for i in hyp.get("committed_idx", [])}
    c = count_turn(turn, la2_decide(commits), guarded=True, memory=True, by_centre=True)
    assert c.commits == len(m.committed) and c.correct_commits == c.commits
    offers = offers_of_turn(turn, 0.5, by_centre=True)
    assert offers and all(o.survives_first for o in offers)
    assert any(o.context != "OPEN" for o in offers)


def test_check_turn_holds_the_lookback_rule() -> None:
    turn, _, _ = v3_turn()
    with pytest.raises(ValueError, match="without a lookback"):
        check_turn(turn, 0.5)  # a v2 check of a v3 record
    bad = copy.deepcopy(turn)
    first = next(h for h in bad["hyps"] if h["decode_start_s"] > 0)  # type: ignore[attr-defined]
    first["decode_start_s"] += 0.1
    with pytest.raises(ValueError, match="decoded from"):
        check_turn(bad, 0.5, lookback_s=LOOKBACK)


def test_a_lookback_needs_a_model_that_selects_by_centre() -> None:
    with pytest.raises(ValueError, match="fresh_by_centre"):
        replay(pcm(AUDIO_S), TRUTH, Shifting(), SETTINGS, EP, lookback_s=LOOKBACK)
    plain = ModelCommitter(predict=lambda rows: [1.0] * len(rows), tau=0.5, tail_guard_s=0.3)
    with pytest.raises(ValueError, match="fresh_by_centre"):
        replay(pcm(AUDIO_S), TRUTH, Shifting(), SETTINGS, EP, model=plain, lookback_s=LOOKBACK)
    with pytest.raises(ValueError, match="fresh_by_centre"):
        replay(pcm(AUDIO_S), TRUTH, Shifting(), SETTINGS, EP, model=v3_model(), lookback_s=-0.5)
    for opt in ({"prompt_before_start": True}, {"dedup_max_n": 5}):
        with pytest.raises(ValueError, match="need a lookback"):
            replay(pcm(AUDIO_S), TRUTH, Shifting(), SETTINGS, EP, model=v3_model(), **opt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="need a lookback"):
            check_turn(v3_turn()[0], 0.5, **opt)  # type: ignore[arg-type]


def test_without_a_lookback_the_records_are_v2s() -> None:
    m = ModelCommitter(
        predict=lambda rows: [1.0] * len(rows), tau=0.5, tail_guard_s=0.3, tail_cut=True
    )
    dec = Shifting()
    out = replay(pcm(AUDIO_S), TRUTH, dec, SETTINGS, EP, model=m)
    assert not any("decode_start_s" in h for h in out.hyps)
    decoded = [h for h in out.hyps if not h["frozen"]]
    assert [base for base, _ in dec.calls] == [h["committed_end_s"] for h in decoded]


def keys(n: int) -> list[str]:
    return [f"{CORPUS}:{i:04d}" for i in range(n)]


def test_the_files_are_20_of_the_271_held_out_drawn_by_seed_0() -> None:
    held = [*keys(HELD_OUT), "mqa-single_step:7", "peoples-speech:x"]
    random.Random(5).shuffle(held)  # the manifest's order does not matter
    files = pilot_files(held)
    assert len(files) == N_FILES == len(set(files)) and files == sorted(files)
    assert all(f.startswith(f"{CORPUS}:") for f in files)
    assert files == sorted(random.Random(0).sample(sorted(keys(HELD_OUT)), N_FILES))
    with pytest.raises(SystemExit, match="270 held-out"):
        pilot_files(keys(HELD_OUT - 1))


def arm(
    rule: str, p: float = 1.0, shift: float = -0.15, r: Rule | None = None
) -> dict[str, object]:
    """One file's record under the rule (RULES[rule], or r), as v3_pilot.py writes it."""
    r = r or RULES[rule]
    lookback = r.lookback_s
    m = (
        v3_model(p)
        if lookback
        else ModelCommitter(
            predict=lambda rows: [p] * len(rows), tau=0.5, tail_guard_s=0.3, tail_cut=True
        )
    )
    dec = Shifting(shift)
    out = replay(
        pcm(AUDIO_S), TRUTH, dec, SETTINGS, EP, model=m, lookback_s=lookback,
        prompt_before_start=r.prompt_before_start, dedup_max_n=r.dedup_max_n,
    )  # fmt: skip
    final = [{"text": w.text, "start_s": w.start_s, "end_s": w.end_s} for w in TRUTH]
    turn = {"origin_s": 0.0, "opens_s": 0.2, "endpoint_s": EP, "final_words": final}
    return {"utt": f"{CORPUS}:0", "turns": [{**turn, "hyps": out.hyps}]}


def stats(rule: str) -> FileStats:
    return file_stats(arm(rule), 0.5, RULES[rule], 0.3)


def test_each_arm_is_read_under_its_own_rule() -> None:
    s2, s3 = stats("v2"), stats("v3")
    for s in (s2, s3):
        assert s.after and s.counts.words == len(TRUTH) and s.counts.commits
    assert s3.decoded_s > s2.decoded_s  # the lookback decodes more audio
    assert s3.discarded > 0 and s2.discarded == 0 and s3.deduped == 0
    with pytest.raises(ValueError, match="without a lookback"):
        file_stats(arm("v3"), 0.5, RULES["v2"], 0.3)
    with pytest.raises(ValueError, match="no deduped_words recorded"):
        file_stats(arm("v3", r=Rule(1.0)), 0.5, Rule(1.0, dedup_max_n=5), 0.3)
    # v3's records under the bare lookback, then under the lookback with the dedup only
    with pytest.raises(ValueError, match=r"^hypothesis \d+: words deduped without the dedup$"):
        file_stats(arm("v3"), 0.5, Rule(1.0), 0.3)
    with pytest.raises(ValueError, match=r"^hypothesis \d+: prompt '.*', the rule's '.*'$"):
        file_stats(arm("v3"), 0.5, Rule(1.0, dedup_max_n=5), 0.3)


def pooled_arm(n: int, survive: int, stop: int) -> list[FileStats]:
    """One file whose n offers after a commit have `survive` first words that
    survive and `stop` prefixes stopped at the first word."""
    offs = [
        Offer("START" if i < stop else "END", "after", 0.5, False, False, i < survive)
        for i in range(n)
    ]
    return [FileStats(offs, Counts(), n, 0.0)]


def test_go_line_is_ali_s_rule_exactly() -> None:
    v2 = pooled_arm(20, 6, 8)
    # 7/20 - 6/20 is 0.05 exactly, though 0.35 - 0.30 < 0.05 in floats
    assert 7 / 20 - 6 / 20 < 0.05
    assert go_line(v2, pooled_arm(20, 7, 7)).startswith("GO, ")
    assert go_line(v2, pooled_arm(20, 7, 8)).startswith("STOP, ")  # the stops did not fall
    assert go_line(v2, pooled_arm(21, 7, 7)).startswith("STOP, ")  # 7/21 - 6/20 < 0.05
    assert go_line(v2, pooled_arm(0, 0, 0)).startswith("STOP, ")
    assert "at least +0.05: True; " in go_line(v2, pooled_arm(20, 7, 8))


def test_decoded_audio_leaves_out_frozen_hypotheses() -> None:
    rec = arm("v3")
    hyps = rec["turns"][0]["hyps"]  # type: ignore[index]
    live = sum(h["buffer_s"] for h in hyps)
    last = hyps[-1]
    ce = max([last["committed_end_s"]] + [last["words"][i]["end_s"] for i in last["committed_idx"]])
    hyps.append(  # a hypothesis frozen at the endpoint, as replay records it: never decoded
        {"issued_s": EP - 0.1, "committed_end_s": ce, "buffer_s": 5.0, "modelled_ms": 900.0,
         "wall_ms": None, "frozen": True, "words": [], "decode_start_s": max(0.0, ce - LOOKBACK)}
    )  # fmt: skip
    assert file_stats(rec, 0.5, RULES["v3"], 0.3).decoded_s == pytest.approx(live)


def test_survival_and_the_excluded_line_leave_out_taken_first_words() -> None:
    # 0.25 s late, committed words come back first and are committed again (no dedup)
    bare = Rule(1.0)
    s = file_stats(arm("v3", shift=0.25, r=bare), 0.5, bare, 0.3)
    taken = sum(o.taken_first for o in s.after)
    assert taken > 0
    line = excluded("v3", [s])
    assert line.startswith(
        f"EXCLUDED v3: without the {taken} offers whose first word's final unit was taken, "
        f"{len(s.after) - taken} offers after a commit: "
    )
    plain = sum(o.survives_first for o in s.after) / len(s.after)
    assert NUMBERS[0][1]([s]) < plain  # survival does not count the taken ones


def test_the_four_numbers_side_by_side_with_paired_differences() -> None:
    v2, v3 = [stats("v2")] * 3, [stats("v3")] * 3
    draws = [[0, 1, 2], [2, 2, 2], [1, 0, 0]]
    lines = side_by_side(v2, v3, draws)
    assert [ln.split(":")[0] for ln in lines] == [name for name, _ in NUMBERS]
    for (_, stat), line in zip(NUMBERS, lines, strict=True):
        p2, p3 = stat(v2), stat(v3)
        assert f"v2 {p2:.4f} [{p2:.4f}, {p2:.4f}]" in line  # identical files: no spread
        assert f"v3 - v2 {p3 - p2:+.4f}" in line


def test_a_resample_with_no_offer_after_a_commit_is_noted() -> None:
    v2, v3 = [stats("v2"), stats("v2")], [stats("v3"), stats("v3")]
    empty = FileStats(after=[], counts=v2[0].counts, offers=0, decoded_s=0.0)
    lines = side_by_side([v2[0], empty], [v3[0], empty], [[0, 1], [1, 1]])
    assert "  NOTE: 1 of 2 resamples have no value in an arm" in lines
    assert math.isnan(NUMBERS[0][1]([empty]))


def test_recorded_counts_offered_hypotheses_only() -> None:
    turn = {
        "hyps": [
            {"frozen": False, "committed_idx": [0, 1]},
            {"frozen": True},
            {"frozen": False, "committed_idx": []},
            {"frozen": False, "committed_idx": [2]},
        ]
    }
    assert recorded(turn) == {(1, 0), (1, 1), (3, 2)}


def test_the_headers_must_be_the_pilots_two_arms() -> None:
    files = pilot_files(keys(HELD_OUT))
    base = {
        "build": "a" * 40,
        "limit": 0,
        "files": files,
        "model_file": "m",
        "model_sha256": "s",
        "tau": 0.54,
        "settings": {},
        "config": "c",
        "seed": 1,
    }
    h2 = {**base, "rule": "v2", "lookback_s": 0.0, "rule_options": dataclasses.asdict(RULES["v2"])}
    h3 = {**base, "rule": "v3", "lookback_s": 1.0, "rule_options": dataclasses.asdict(RULES["v3"])}
    check_headers(h2, h3, files)
    with pytest.raises(SystemExit, match="smoke"):
        check_headers(h2, {**h3, "limit": 2}, files)
    with pytest.raises(SystemExit, match="rule v2"):
        check_headers(h2, h2, files)
    with pytest.raises(SystemExit, match="differ in"):
        check_headers(h2, {**h3, "tau": 0.55}, files)
    other = dataclasses.asdict(Rule(1.0, dedup_max_n=5))
    with pytest.raises(SystemExit, match="the plan's"):
        check_headers(h2, {**h3, "rule_options": other}, files)
