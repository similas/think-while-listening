"""v2's commit rule: the tail guard's cut (4f473db; snapping dropped by amendment).

PRE-REGISTRATION 2026-11-30 (4f473db), THE V2 COMMIT RULE, per offered
hypothesis: the longest prefix of the eligible fresh words with P(survive)
>= tau (step 2's rule, twl.step2_count.prefix_stop; its stop recorded as
now), with two changes:
- TAIL GUARD: the P-prefix is cut before the first fresh word (scored or
  not) that ends after the buffer's end minus 0.3 s (end_s > issued_s - 0.3),
  as LA-2 cuts its agreed prefix (twl.commit, tail_guard_s 0.3). The cut is
  recorded beside the stop ("guard": that word's fresh index, -1 if none).
- WORD-BOUNDARY SNAPPING (Ali's Q2 (a)): after a commit, the next buffer
  starts at max(w.end_s, (w.end_s + v.start_s) / 2), w the last committed
  word and v the hypothesis's next fresh word after w (scored or not); at
  w.end_s if there is no v.
SNAPPING WAS DROPPED by the AMENDMENT of 2026-11-30 (Ali's (c)): the
decoder's word times abut, so the snap point is the committed word's end
almost everywhere; v2 runs with snap off, and check_turn's snap=False (the
default) checks that. snap_point and ModelCommitter's snap stay, off, for
the record of relabel 1's first smoke, which ran with it on.
The loop applies them in twl.closed_loop.ModelCommitter (tail_cut, snap);
off-policy, v2_decide applies the cut (snapping is a property of a stream,
so it does not enter an off-policy count). check_turn checks a loop's
records against the rule (the registration's VALIDITY).

THE V3 LOOKBACK (Ali, 2026-12-03; a descriptive pilot, not registered):
check_turn's ``lookback_s`` checks a loop whose hypotheses decode from
max(0, committed end - L) and keep only the words whose centre lies at or
after the committed end (twl.label_replay.replay;
src/tests/test_v3_lookback.py). Two options of that rule, off unless Ali
chooses them, are defined here once for the replay and the check:
prompt_text's ``before_s`` (the prompt is the committed text before the
decode start) and repeated_prefix (whisper_streaming's dedup of new words
that repeat the last committed ones).

Invariants, tested in src/tests/test_step2_v2.py: the cut and the snap point
as defined; v2_decide is prefix_decide cut at the guard; check_turn passes
the records the loop writes and raises on any departure.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from twl.commit import Word
from twl.step2_count import Decide, prefix_stop, words_of
from twl.survival_labels import is_fresh, is_scored

GUARD_S = 0.3  # LA-2's tail_guard_s, the registration's 0.3 s
PROMPT_CHARS = 200  # the prompt's tail (twl.commit.LocalAgreementCommitter.prompt)
DEDUP_WINDOW_S = 1.0  # whisper_streaming's: the first new word within 1 s of the committed end


def guard_index(ends: Sequence[float], issued_s: float, guard_s: float) -> int:
    """The first fresh index whose word ends after issued_s - guard_s; -1 if none."""
    return next((i for i, e in enumerate(ends) if e > issued_s - guard_s), -1)


def snap_point(fresh: Sequence[Word], last: int) -> float:
    """Where the next buffer starts once fresh[last] is the last word committed."""
    w = fresh[last]
    if last + 1 < len(fresh):
        return max(w.end_s, (w.end_s + fresh[last + 1].start_s) / 2)
    return w.end_s


def prompt_text(
    committed: Sequence[Word], before_s: float | None = None, max_chars: int = PROMPT_CHARS
) -> str:
    """The decoder's prompt: the tail of the committed text, as
    LocalAgreementCommitter.prompt. With ``before_s`` (a v3 option), of the
    committed words ending at or before it only: the committed text before
    the decode start, as whisper_streaming's prompt() takes the committed
    text before its buffer."""
    words = [w for w in committed if before_s is None or w.end_s <= before_s + 1e-9]
    return " ".join(w.text for w in words).strip()[-max_chars:]


def repeated_prefix(
    committed: Sequence[Word],
    new: Sequence[Word],
    committed_end_s: float,
    decode_start_s: float,
    max_n: int,
) -> int:
    """How many of the first new words repeat committed ones (a v3 option).

    whisper_streaming's HypothesisBuffer.insert: when the first new word
    starts within DEDUP_WINDOW_S of the committed end, the smallest n in
    1..max_n for which the last n committed words still inside the decoded
    audio (ending after its start) are the first n new words; 0 if none.
    Words are compared by Word.key, where whisper_streaming compares their
    text.
    """
    inside = [w for w in committed if w.end_s > decode_start_s]
    if not inside or not new or abs(new[0].start_s - committed_end_s) >= DEDUP_WINDOW_S:
        return 0
    for n in range(1, min(len(inside), len(new), max_n) + 1):
        if [w.key for w in inside[-n:]] == [w.key for w in new[:n]]:
            return n
    return 0


def v2_decide(
    p: Callable[[int, int], float | None],
    tau: float,
    issued_of: Callable[[int], float],
    guard_s: float = GUARD_S,
) -> Decide:
    """The v2 rule off-policy: prefix_decide's prefix, cut at the guard index.
    issued_of(h) is hypothesis h's issue time (the buffer's end)."""

    def decide(h: int, fresh, eligible, units, aligned) -> set[int]:  # type: ignore[no-untyped-def]
        kept, _stop = prefix_stop(p, tau, h, fresh, eligible)
        g = guard_index([w.end_s for w in fresh], issued_of(h), guard_s)
        return {i for i in kept if g < 0 or i < g}

    return decide


def choose_tau(points: Sequence[tuple[float, float, float]], limit: float) -> float | None:
    """Step 2's rule over (tau, correct-committed fraction, false-commit rate):
    the largest correct-committed fraction whose false-commit rate is at most
    the limit, a tie to the higher tau; None if no tau meets the limit (the
    round stops: Ali's D (a))."""
    ok = [(c, t) for t, c, r in points if r <= limit]
    return max(ok)[1] if ok else None


def _prefix(p: Sequence[float | None], tau: float) -> tuple[list[int], int]:
    """offer_rows' prefix and stop from the recorded P (all fresh words eligible)."""
    keep: list[int] = []
    for i, q in enumerate(p):
        if q is None:
            continue
        if q < tau:
            return keep, i
        keep.append(i)
    return keep, len(p)


def check_turn(
    turn: dict[str, Any],
    tau: float,
    guard_s: float = GUARD_S,
    guarded: bool = True,
    snap: bool = False,
    lookback_s: float = 0.0,
    initial_prompt: bool = True,
    prompt_before_start: bool = False,
    dedup_max_n: int = 0,
) -> None:
    """Raise unless the turn's records follow the v2 rule at tau.

    With ``lookback_s`` > 0, the v3 lookback's rule (Ali, 2026-12-03): the
    v2 rule, each hypothesis decoded from max(0, committed end - lookback_s)
    (its recorded ``decode_start_s``), its recorded words only those whose
    centre lies at or after the committed end (twl.survival_labels.is_fresh;
    the others in ``discarded_words``, which must lie before it), and its
    recorded ``prompt`` the rule's: prompt_text of the words committed so
    far, before the decode start with ``prompt_before_start``, or "" without
    ``initial_prompt`` (the replay's use_initial_prompt). With
    ``dedup_max_n``, its ``deduped_words`` are the repeated_prefix of its
    kept words; without, it has none.

    For a v2 loop's records: the tail guard's cut on and snapping off
    (dropped by the AMENDMENT of 2026-11-30; the ``snap`` parameter stays,
    default False), the runaway guard as ``guarded`` says (on in every v2
    run); its caller checks the run's header for these, and that the run's
    tail_guard_s is guard_s.

    Per hypothesis, in order: its recorded committed end is the stream's as
    the rule leaves it (0.0 at the turn's start; after a commit, the larger
    of the previous end and the last committed word's end, or the snap
    point with snap); on an offered hypothesis the
    guard keeps, the recorded P covers its fresh words, a scored fresh word
    has one, the recorded stop and guard index are the rule's, and the
    committed indices are the P-prefix cut at the guard (so no committed
    word ends after issued_s - guard_s); a hypothesis the guard drops
    commits nothing.
    """
    v3 = lookback_s > 0
    if (prompt_before_start or dedup_max_n) and not v3:
        raise ValueError("the prompt before the decode start and the dedup need a lookback")
    ce = 0.0
    committed: list[Word] = []  # the rule's commits so far, for the prompt and the dedup
    for k, hyp in enumerate(turn["hyps"], 1):
        rec = float(hyp["committed_end_s"])
        if rec != ce:
            raise ValueError(f"hypothesis {k}: committed end {rec}, the rule's {ce}")
        if v3 and "decode_start_s" not in hyp:
            raise ValueError(f"hypothesis {k}: no decode start recorded")
        if v3 and float(hyp["decode_start_s"]) != max(0.0, ce - lookback_s):
            raise ValueError(
                f"hypothesis {k}: decoded from {hyp['decode_start_s']}, "
                f"the rule's {max(0.0, ce - lookback_s)}"
            )
        if not v3 and "decode_start_s" in hyp:
            raise ValueError(f"hypothesis {k}: a decode start recorded without a lookback")
        if hyp["frozen"]:
            continue
        if v3:
            _check_v3_hyp(k, hyp, ce, committed, initial_prompt, prompt_before_start, dedup_max_n)
        done = [int(i) for i in hyp.get("committed_idx") or []]
        if guarded and hyp.get("runaway"):
            if done:
                raise ValueError(f"hypothesis {k}: dropped by the guard, yet commits {done}")
            continue
        fresh = [w for w in words_of(hyp["words"]) if is_fresh(w, ce, v3)]
        if "p" not in hyp or "stop" not in hyp or "guard" not in hyp:
            raise ValueError(f"hypothesis {k}: no P, stop or guard recorded")
        p = [None if q is None else float(q) for q in hyp["p"]]
        if len(p) != len(fresh):
            raise ValueError(f"hypothesis {k}: {len(p)} P for {len(fresh)} fresh words")
        if any(q is None and is_scored(w) for q, w in zip(p, fresh, strict=True)):
            raise ValueError(f"hypothesis {k}: a scored fresh word has no P")
        keep, stop = _prefix(p, tau)
        g = guard_index([w.end_s for w in fresh], float(hyp["issued_s"]), guard_s)
        if int(hyp["stop"]) != stop or int(hyp["guard"]) != g:
            raise ValueError(
                f"hypothesis {k}: stop {hyp['stop']}, guard {hyp['guard']}; the rule's {stop}, {g}"
            )
        want = [i for i in keep if g < 0 or i < g]
        if done != want:
            raise ValueError(f"hypothesis {k}: committed {done}, the rule's {want}")
        if done:
            j = max(done)
            ce = max(ce, snap_point(fresh, j) if snap else fresh[j].end_s)
            committed += [fresh[i] for i in done]


def _check_v3_hyp(
    k: int,
    hyp: dict[str, Any],
    ce: float,
    committed: Sequence[Word],
    initial_prompt: bool,
    prompt_before_start: bool,
    dedup_max_n: int,
) -> None:
    """check_turn's v3 checks on one decoded hypothesis (see check_turn)."""
    need = ("prompt", "discarded_words") + (("deduped_words",) if dedup_max_n else ())
    missing = [key for key in need if key not in hyp]
    if missing:
        raise ValueError(f"hypothesis {k}: no {', '.join(missing)} recorded")
    start = float(hyp["decode_start_s"])
    words = words_of(hyp["words"])
    if not all(is_fresh(w, ce, True) for w in words):
        raise ValueError(f"hypothesis {k}: a word whose centre lies before {ce} was kept")
    if any(is_fresh(w, ce, True) for w in words_of(hyp["discarded_words"])):
        raise ValueError(f"hypothesis {k}: a discarded word's centre lies at or after {ce}")
    want = prompt_text(committed, start if prompt_before_start else None) if initial_prompt else ""
    if hyp["prompt"] != want:
        raise ValueError(f"hypothesis {k}: prompt {hyp['prompt']!r}, the rule's {want!r}")
    if not dedup_max_n:
        if "deduped_words" in hyp:
            raise ValueError(f"hypothesis {k}: words deduped without the dedup")
        return
    deduped = words_of(hyp["deduped_words"])
    n = repeated_prefix(committed, deduped + words, ce, start, dedup_max_n)
    if n != len(deduped):
        raise ValueError(f"hypothesis {k}: {len(deduped)} words deduped, the rule's {n}")


__all__ = [
    "DEDUP_WINDOW_S",
    "GUARD_S",
    "PROMPT_CHARS",
    "check_turn",
    "choose_tau",
    "guard_index",
    "prompt_text",
    "repeated_prefix",
    "snap_point",
    "v2_decide",
]
