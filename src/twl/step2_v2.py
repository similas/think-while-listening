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

Invariants, tested in src/tests/test_step2_v2.py: the cut and the snap point
as defined; v2_decide is prefix_decide cut at the guard; check_turn passes
the records the loop writes and raises on any departure.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from twl.commit import Word
from twl.step2_count import FRESH_EPS, Decide, prefix_stop, words_of
from twl.survival_labels import is_scored

GUARD_S = 0.3  # LA-2's tail_guard_s, the registration's 0.3 s


def guard_index(ends: Sequence[float], issued_s: float, guard_s: float) -> int:
    """The first fresh index whose word ends after issued_s - guard_s; -1 if none."""
    return next((i for i, e in enumerate(ends) if e > issued_s - guard_s), -1)


def snap_point(fresh: Sequence[Word], last: int) -> float:
    """Where the next buffer starts once fresh[last] is the last word committed."""
    w = fresh[last]
    if last + 1 < len(fresh):
        return max(w.end_s, (w.end_s + fresh[last + 1].start_s) / 2)
    return w.end_s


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
) -> None:
    """Raise unless the turn's records follow the v2 rule at tau.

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
    ce = 0.0
    for k, hyp in enumerate(turn["hyps"], 1):
        rec = float(hyp["committed_end_s"])
        if rec != ce:
            raise ValueError(f"hypothesis {k}: committed end {rec}, the rule's {ce}")
        if hyp["frozen"]:
            continue
        done = [int(i) for i in hyp.get("committed_idx") or []]
        if guarded and hyp.get("runaway"):
            if done:
                raise ValueError(f"hypothesis {k}: dropped by the guard, yet commits {done}")
            continue
        fresh = [w for w in words_of(hyp["words"]) if w.start_s >= ce - FRESH_EPS]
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


__all__ = ["GUARD_S", "check_turn", "choose_tau", "guard_index", "snap_point", "v2_decide"]
