"""Step 5's scorers written after the data (src/scripts/step5_after.py)."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pytest

pytest.importorskip("pyarrow")  # the scorer reads parquet: the learning venv's

from scripts.step5_after import (
    approx_text,
    arm_turn,
    b3_word,
    errors,
    hole_words,
    qsorted,
    stall_counts,
    tail_key,
    word_times,
)
from twl.step2_count import la2_decide, prepare_turn
from twl.step2_rules import quantile


def w(text: str, a: float, b: float) -> dict[str, Any]:
    return {"text": text, "start_s": a, "end_s": b}


def turn() -> dict[str, Any]:
    """A final of three words; hypothesis 1 holds the first two, 2 the third,
    a frozen one between them that is never counted."""
    return {
        "final_words": [w("hello", 0.0, 0.4), w("big", 0.5, 0.8), w("world", 0.9, 1.3)],
        "hyps": [
            {"frozen": False, "issued_s": 1.0, "modelled_ms": 500.0, "committed_end_s": 0.0,
             "words": [w("hello", 0.0, 0.4), w("big", 0.5, 0.8)]},
            {"frozen": True, "issued_s": 1.6, "modelled_ms": 900.0, "words": []},
            {"frozen": False, "issued_s": 2.0, "modelled_ms": 400.0, "committed_end_s": 0.8,
             "words": [w("world", 0.9, 1.3)]},
        ],
    }  # fmt: skip


def test_commits_recorded_in_order_with_their_end() -> None:
    a = arm_turn(prepare_turn(turn(), guarded=True), la2_decide({(1, 0), (1, 1)}))
    assert [x.text for x in a.committed] == ["hello", "big"]
    assert a.end_s == 0.8 and a.text() == "hello big"
    assert a.counts.correct_words == 2 and a.counts.commits == 2


def test_nothing_committed_ends_at_the_origin() -> None:
    a = arm_turn(prepare_turn(turn(), guarded=True), la2_decide(set()))
    assert a.end_s == 0.0 and a.text() == "" and not a.committed


def test_stall_counts_offers_after_the_first_commit_only() -> None:
    a = arm_turn(prepare_turn(turn(), guarded=True), la2_decide({(1, 0), (1, 1)}))
    assert stall_counts(a) == (1, 1)  # hypothesis 2 offers "world" after a commit; none taken
    b = arm_turn(prepare_turn(turn(), guarded=True), la2_decide({(1, 0), (1, 1), (2, 0)}))
    assert stall_counts(b) == (1, 0)
    c = arm_turn(prepare_turn(turn(), guarded=True), la2_decide({(2, 0)}))
    assert stall_counts(c) == (0, 0)  # no commit before hypothesis 2: an open offer


def test_word_times_effect_issue_and_the_endpoint() -> None:
    a = arm_turn(prepare_turn(turn(), guarded=True), la2_decide({(1, 0), (1, 1)}))
    got = word_times(a, turn(), endpoint_t=2.1, speech_end_t=1.4)
    # hello and big: hypothesis 1's effect 1.0 + 0.5 = 1.5, after the end of speech 1.4
    assert np.allclose([g[0] for g in got], [1.1, 0.7, 0.8])
    assert np.allclose([g[1] for g in got], [0.6, 0.2, 0.8])  # world: never committed
    assert [g[2] for g in got] == [False, False, False]
    assert [g[2] for g in word_times(a, turn(), 2.1, 1.5)] == [True, True, False]


def test_approximation_takes_the_final_after_the_committed_end() -> None:
    a = arm_turn(prepare_turn(turn(), guarded=True), la2_decide({(1, 0)}))
    assert approx_text(a, turn()) == "hello big world"  # big's centre 0.65 >= 0.4
    b = arm_turn(prepare_turn(turn(), guarded=True), la2_decide({(1, 0), (1, 1)}))
    assert approx_text(b, turn()) == "hello big world"
    c = arm_turn(prepare_turn(turn(), guarded=True), la2_decide(set()))
    assert approx_text(c, turn()) == "hello big world"


def test_errors_count_words_of_wer_num() -> None:
    assert errors("hello big world", "hello world") == (1, 3)
    assert errors("hello big world", "hello big world") == (0, 3)


def test_qsorted_is_the_rules_quantile() -> None:
    rng = random.Random(0)
    for n in (1, 2, 3, 10, 101):
        v = [rng.uniform(-1, 4) for _ in range(n)]
        s = np.sort(np.array(v))
        for q in (0.5, 0.95):
            assert qsorted(s, q) == quantile(v, q)


def test_tail_key_by_sample() -> None:
    assert tail_key("u", 2, 0.8) == "u|2|12800" and tail_key("u", 0, 0.0) == "u|0|0"


def test_b3_word_at_the_margin() -> None:
    assert b3_word(0.001, 0.005) == "HOLDS"  # the upper end exactly at the margin
    assert b3_word(-0.002, 0.0051) == "NOT SHOWN WITHIN THE MARGIN"
    assert b3_word(0.005, 0.009) == "NOT SHOWN WITHIN THE MARGIN"  # the point at the margin
    assert b3_word(0.0051, 0.009) == "DOES NOT HOLD"


def test_by_centre_arm_commits_a_word_starting_before_the_end() -> None:
    t = turn()
    # hypothesis 2 re-decodes "big" from 0.7 s (before the committed end 0.8, centre after it)
    t["hyps"][2]["words"] = [w("big", 0.7, 0.95), w("world", 1.0, 1.3)]
    t["hyps"][2]["committed_end_s"] = 0.8
    prep = prepare_turn(t, guarded=True, by_centre=True)
    assert [x.text for x in prep.hyps[1][3]] == ["big", "world"]  # both fresh by centre
    a = arm_turn(prep, la2_decide({(1, 0), (2, 1)}))
    assert [x.text for x in a.committed] == ["hello", "world"] and a.end_s == 1.3
    assert prepare_turn(t, guarded=True).hyps[1][3][0].text != "big"  # by start: not fresh


def test_hole_words_where_the_stream_ran_past_the_arm() -> None:
    t = turn()
    t["hyps"][2]["committed_end_s"] = 0.85  # the stream's end passed the arm's 0.4
    a = arm_turn(prepare_turn(t, guarded=True), la2_decide({(1, 0), (2, 0)}))
    assert [x.text for x in a.committed] == ["hello", "world"]
    assert hole_words(a, t) == 1  # "big" (centre 0.65): neither committed nor in the tail
    b = arm_turn(prepare_turn(turn(), guarded=True), la2_decide({(1, 0), (1, 1), (2, 0)}))
    assert hole_words(b, turn()) == 0
