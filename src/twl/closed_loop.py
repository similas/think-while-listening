"""The learned committer inside the replay: step 2's closed loop (decision 8).

PRE-REGISTRATION 2026-11-24 (345efad), CLOSED LOOP: "one guarded replay of the
selection set at tau*, the model committing; its correct-committed fraction
and precision on its own stream (the denominator and every
trimming-dependent feature computed on that stream)". twl.label_replay.replay
takes a ModelCommitter in place of LocalAgreement-2.

THE MODEL COMMITS as it was scored off-policy (decision 3; twl.step2_count.
prefix_decide): per offered hypothesis, the longest prefix of the fresh words
with P(survive) >= tau, passing over an unscored word that has no row (only
those have none), with no tail guard. With ``segments`` (the AMENDMENT of
2026-11-26, item 2), that prefix is cut back to its last segment boundary,
as twl.step2_count.segment_prefix_decide counts it off-policy; the offer
records where the prefix stopped and where the cut fell (item 8). With
``tail_cut`` and ``snap`` (the v2 PRE-REGISTRATION, 4f473db;
twl.step2_v2), the prefix is cut before the first fresh word ending within
the tail guard of the buffer's end (recorded as ``last_guard``), and the
next buffer starts at the snap point after the last committed word. With
``fresh_by_centre`` (the v3 lookback, Ali's of 2026-12-03), a word is
fresh by its centre, as the replay selects it when it decodes from before
the committed end (twl.label_replay.replay's ``lookback_s``). Its
commits trim the stream: the next buffer starts at its committed end (the
snap point under ``snap``), and the prompt is its committed text.

THE FEATURES are the label rows' (twl.survival_labels.rows), computed on this
stream: the buffer, the position from its end, the time since the model's
last commit, the agreement with the previous remainder, and LA-2's
would-commit flag. LA-2 runs in SHADOW on the model's stream: on each offered
hypothesis, the agreed prefix of its fresh words with the previous offered
hypothesis's remainder (the words beyond the stream's committed end), cut at
the tail guard, as LocalAgreementCommitter.offer computes it; it never commits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from twl.commit import Word
from twl.step2_segments import segment_cut
from twl.step2_v2 import PROMPT_CHARS, guard_index, prompt_text, snap_point
from twl.survival_labels import HypWord, is_fresh, is_scored

Row = dict[str, float | int | str]


@dataclass
class ModelCommitter:
    """The learned committer at a fixed tau, with LA-2 in shadow."""

    predict: Callable[[Sequence[Row]], Sequence[float]]  # P(survive) per row, in order
    tau: float
    tail_guard_s: float  # LA-2's, for the shadow's would-commit count only
    committed: list[Word] = field(default_factory=list)
    committed_end_s: float = 0.0
    # The shadow LA-2's remainder: the last offered hypothesis's fresh words
    # beyond the stream's committed end (LA-2's agreement window, n = 2).
    _prev: list[Word] | None = field(default=None, repr=False)
    last_idx: list[int] = field(default_factory=list)  # fresh indices committed by the last offer
    last_p: dict[int, float] = field(default_factory=dict)  # fresh index -> P, the last offer
    # AMENDMENT 2026-11-26 (segment boundaries): the prefix is cut back to its
    # last segment boundary (twl.step2_segments.segment_cut; item 2)
    segments: bool = False
    last_stop: int = -1  # where the longest-prefix rule stopped, the last offer
    last_cut: int = -1  # the segment cut's index (-1: none, or the rule is off)
    # the v2 PRE-REGISTRATION (4f473db): the tail guard's cut; snapping, dropped
    # by the AMENDMENT of 2026-11-30 (every v2 run passes snap=False)
    tail_cut: bool = False
    snap: bool = False
    last_guard: int = -1  # the first fresh index past the tail guard (-1: none, or off)
    # the v3 lookback (Ali, 2026-12-03): a word is fresh by its centre
    # (twl.survival_labels.is_fresh); twl.label_replay.replay requires it with
    # a lookback
    fresh_by_centre: bool = False

    @property
    def pending_agreement(self) -> int:
        """LA-2's agreement window as the issuer reads it (its gate is off)."""
        return 0 if self._prev is None else 1

    def shadow_would_commit(self, fresh: Sequence[HypWord], buffer_end_s: float) -> int:
        """How many of these fresh words LA-2 would commit on this stream."""
        if self._prev is None:
            return 0
        others = [w.key for w in self._prev]
        n = 0
        for i, h in enumerate(fresh):
            if i >= len(others) or others[i] != h.word.key:
                break
            if h.word.end_s > buffer_end_s - self.tail_guard_s:
                break
            n += 1
        return n

    def offer_rows(
        self, fresh: Sequence[HypWord], rows: Sequence[Row], buffer_end_s: float | None = None
    ) -> list[Word]:
        """Commit the longest prefix with P >= tau; return the words committed.
        buffer_end_s (the issue time) is required under ``tail_cut``."""
        p = dict(
            zip((int(r["word_index"]) for r in rows), map(float, self.predict(rows)), strict=True)
        )
        keep: list[int] = []
        stop = len(fresh)
        for i, h in enumerate(fresh):
            q = p.get(i)
            if q is None:
                if is_scored(h.word):
                    raise ValueError(f"scored fresh word {i} ({h.word.text!r}) has no row")
                continue
            if q < self.tau:
                stop = i
                break
            keep.append(i)
        self.last_stop, self.last_cut = stop, -1
        if self.segments:
            cut_keep, self.last_cut = segment_cut(keep, stop, [h.segment for h in fresh])
            keep = sorted(cut_keep)
        self.last_guard = -1
        if self.tail_cut:
            if buffer_end_s is None:
                raise ValueError("the tail guard's cut needs the buffer's end")
            words = [h.word for h in fresh]
            g = guard_index([w.end_s for w in words], buffer_end_s, self.tail_guard_s)
            self.last_guard = g
            keep = [i for i in keep if g < 0 or i < g]
        kept = [fresh[i].word for i in keep]
        if kept:
            self.committed.extend(kept)
            end = kept[-1].end_s
            if self.snap:
                end = snap_point([h.word for h in fresh], keep[-1])
            self.committed_end_s = max(self.committed_end_s, end)
        self.last_idx, self.last_p = keep, p
        return kept

    def note_offered(self, fresh: Sequence[HypWord]) -> None:
        """LA-2's remainder rule on this stream, after the model's commit."""
        self._prev = [
            h.word for h in fresh if is_fresh(h.word, self.committed_end_s, self.fresh_by_centre)
        ]

    def committed_text(self) -> str:
        return " ".join(w.text for w in self.committed).strip()

    def prompt(self, max_chars: int = PROMPT_CHARS, before_s: float | None = None) -> str:
        """The tail of the committed text, as LocalAgreementCommitter.prompt;
        with ``before_s``, of the words ending by then (twl.step2_v2.prompt_text)."""
        return prompt_text(self.committed, before_s, max_chars)
