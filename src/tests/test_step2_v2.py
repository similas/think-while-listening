"""v2's commit rule (twl.step2_v2, twl.closed_loop, twl.label_replay; 4f473db)."""

from __future__ import annotations

import copy

import numpy as np
import numpy.typing as npt
import pytest

from twl.closed_loop import ModelCommitter
from twl.commit import Word
from twl.label_replay import ReplaySettings, replay
from twl.step2_count import count_turn, prefix_decide
from twl.step2_v2 import check_turn, choose_tau, guard_index, snap_point, v2_decide
from twl.survival_labels import HypWord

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
# words with gaps of 0.1 s between them, so a snap point differs from an end
TRUTH = [Word(f"w{i}", 0.5 * i, 0.5 * i + 0.4) for i in range(10)]
EP = 4.9 + 0.8


def heard(buf: npt.NDArray[np.float32], base_s: float, prompt: str) -> tuple[list[HypWord], int]:
    """Every word starting in the buffer, its end clipped to the buffer's end."""
    end = base_s + len(buf) / SR
    words = [
        HypWord(Word(w.text, w.start_s, min(w.end_s, end)), 0.9, -0.1, 0.01)
        for w in TRUTH
        if base_s - 1e-9 <= w.start_s < end
    ]
    return words, 0


def pcm(seconds: float) -> npt.NDArray[np.float32]:
    return np.zeros(int(seconds * SR), np.float32)


def v2_model(p: float, tau: float = 0.5) -> ModelCommitter:
    return ModelCommitter(
        predict=lambda rows: [p] * len(rows), tau=tau, tail_guard_s=0.3, tail_cut=True, snap=True
    )


def test_the_guard_index_and_the_snap_point() -> None:
    assert guard_index([0.4, 0.9, 1.4], 1.5, 0.3) == 2  # 1.4 > 1.2
    assert guard_index([0.4, 0.9], 1.5, 0.3) == -1
    fresh = [Word("a", 0.0, 0.4), Word("b", 0.5, 0.9), Word("c", 0.85, 1.2)]
    assert snap_point(fresh, 0) == pytest.approx(0.45)  # midpoint of 0.4 and 0.5
    assert snap_point(fresh, 1) == 0.9  # "c" starts before "b" ends: never before the end
    assert snap_point(fresh, 2) == 1.2  # no next word


def test_the_loop_cuts_at_the_guard_snaps_and_its_records_check() -> None:
    m = v2_model(1.0)
    out = replay(pcm(5.0), TRUTH, heard, SETTINGS, EP, model=m)
    offered = [h for h in out.hyps if not h["frozen"] and not h["runaway"]]
    assert offered
    cut = 0
    for h in offered:
        issued = float(h["issued_s"])
        fresh = [w for w in h["words"] if w["start_s"] >= h["committed_end_s"] - 1e-9]
        # nothing committed ends within 0.3 s of the buffer's end
        assert all(fresh[i]["end_s"] <= issued - 0.3 for i in h["committed_idx"])
        cut += h["guard"] >= 0
    assert cut  # the clipped last word is always within the guard
    check_turn({"hyps": out.hyps}, 0.5, snap=True)
    # the v2 rule as amended (snap off) reads these snapped records as a departure
    with pytest.raises(ValueError):
        check_turn({"hyps": out.hyps}, 0.5)
    # snapping: words sit 0.1 s apart, so a buffer after a commit followed by
    # a next word starts 0.05 s past the committed word's end, not at it
    ends = [w.end_s for w in m.committed]
    starts = [float(h["committed_end_s"]) for h in out.hyps[1:]]
    assert any(abs(c - (e + 0.05)) < 1e-9 for c in starts for e in ends)
    assert not any(c in ends for c in starts if c > 0)


def test_without_the_v2_flags_the_loop_is_as_before() -> None:
    m = ModelCommitter(predict=lambda rows: [1.0] * len(rows), tau=0.5, tail_guard_s=0.3)
    out = replay(pcm(5.0), TRUTH, heard, SETTINGS, EP, model=m)
    offered = [h for h in out.hyps if not h["frozen"] and not h["runaway"]]
    assert all(h["guard"] == -1 for h in offered)
    assert m.committed_end_s == m.committed[-1].end_s


def test_check_turn_raises_on_any_departure() -> None:
    out = replay(pcm(5.0), TRUTH, heard, SETTINGS, EP, model=v2_model(1.0))
    turn = {"hyps": out.hyps}
    check_turn(turn, 0.5, snap=True)
    k = next(i for i, h in enumerate(out.hyps) if h.get("committed_idx"))
    for change in (
        lambda h: h.update(committed_idx=h["committed_idx"] + [len(h["p"])]),
        lambda h: h.update(stop=0),
        lambda h: h.update(guard=-1),
        lambda h: h.pop("guard"),
    ):
        bad = copy.deepcopy(turn)
        change(bad["hyps"][k])
        with pytest.raises(ValueError):
            check_turn(bad, 0.5, snap=True)
    bad = copy.deepcopy(turn)
    nxt = next(h for h in bad["hyps"][k + 1 :])
    nxt["committed_end_s"] = float(nxt["committed_end_s"]) + 0.01  # not the snap point
    with pytest.raises(ValueError):
        check_turn(bad, 0.5, snap=True)


def test_v2_decide_is_the_prefix_cut_at_the_guard() -> None:
    final = [{"text": w.text, "start_s": w.start_s, "end_s": w.end_s} for w in TRUTH[:4]]
    hyp = {
        "frozen": False,
        "committed_end_s": 0.0,
        "issued_s": 1.5,
        "words": [{"text": w.text, "start_s": w.start_s, "end_s": w.end_s} for w in TRUTH[:3]],
    }
    turn = {"final_words": final, "hyps": [hyp]}
    one = prefix_decide(lambda h, i: 1.0, 0.5)
    cut = v2_decide(lambda h, i: 1.0, 0.5, lambda h: 1.5, 0.3)
    # w2 ends 1.4 > 1.5 - 0.3: the v2 rule commits w0 and w1 only
    assert count_turn(turn, one, guarded=True).commits == 3
    assert count_turn(turn, cut, guarded=True).commits == 2


def test_check_turn_on_frozen_and_guard_dropped_hypotheses() -> None:
    # h1 commits w0 and w1 (w2 ends 1.4 > 1.5 - 0.3: the guard's cut);
    # the stream then starts at the snap point 0.95 (midpoint of 0.9 and 1.0)
    def ws(n0, n1):  # type: ignore[no-untyped-def]
        return [{"text": w.text, "start_s": w.start_s, "end_s": w.end_s} for w in TRUTH[n0:n1]]

    h1 = {"frozen": False, "runaway": None, "committed_end_s": 0.0, "issued_s": 1.5,
          "words": ws(0, 3), "p": [1.0, 1.0, 1.0], "stop": 3, "guard": 2,
          "committed_idx": [0, 1]}  # fmt: skip
    h2 = {"frozen": False, "runaway": "repeat", "committed_end_s": 0.95, "issued_s": 2.0,
          "words": ws(2, 4), "committed_idx": []}  # fmt: skip
    h3 = {"frozen": True, "committed_end_s": 0.95, "issued_s": 2.5, "words": []}
    turn = {"hyps": [h1, h2, h3]}
    check_turn(turn, 0.5, snap=True)
    bad = copy.deepcopy(turn)
    bad["hyps"][1]["committed_idx"] = [0]  # a dropped hypothesis cannot commit
    with pytest.raises(ValueError):
        check_turn(bad, 0.5, snap=True)
    with pytest.raises(ValueError):  # unguarded, h2 is an offer and needs its records
        check_turn(turn, 0.5, guarded=False, snap=True)
    bad = copy.deepcopy(turn)
    bad["hyps"][2]["committed_end_s"] = 0.9  # the end, not the snap point
    with pytest.raises(ValueError):
        check_turn(bad, 0.5, snap=True)
    # without snapping (the v2 rule as amended), 0.9, w1's end, is the stream's end
    unsnapped = copy.deepcopy(turn)
    for h in unsnapped["hyps"][1:]:
        h["committed_end_s"] = 0.9
    check_turn(unsnapped, 0.5)
    with pytest.raises(ValueError):
        check_turn(turn, 0.5)  # the snapped 0.95 is a departure once snap is off


def test_choose_tau_takes_the_largest_fraction_within_the_limit() -> None:
    pts = [(0.5, 0.40, 0.08), (0.6, 0.35, 0.04), (0.7, 0.35, 0.03), (0.8, 0.30, 0.02)]
    assert choose_tau(pts, 0.0473) == 0.7  # 0.6 and 0.7 tie at 0.35: the higher tau
    assert choose_tau(pts, 0.01) is None  # none meets it: the round stops
    # a tau that commits nothing has no rate (NaN) and meets no limit
    assert choose_tau([(0.9, 0.0, float("nan")), *pts[:1]], 0.0473) is None


def test_the_amended_v2_loop_without_snapping_checks() -> None:
    # tail_cut on, snap off (the AMENDMENT of 2026-11-30): each next buffer starts
    # at the last committed word's end
    m = ModelCommitter(
        predict=lambda rows: [1.0] * len(rows), tau=0.5, tail_guard_s=0.3, tail_cut=True
    )
    out = replay(pcm(5.0), TRUTH, heard, SETTINGS, EP, model=m)
    check_turn({"hyps": out.hyps}, 0.5)
    assert m.committed and m.committed_end_s == m.committed[-1].end_s
