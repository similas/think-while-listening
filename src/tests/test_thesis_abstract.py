"""The thesis abstract's word count as rendered (scripts/thesis_abstract_words.py)."""

from __future__ import annotations

import pytest

from scripts.thesis_abstract_words import LIMIT, REPO, abstract_words

NUMBERS = "\\newcommand{\\Diff}{-357 ms [-412, -294]}  % p3\n"


def _main(body: str) -> str:
    head = "\\begin{center}Title\\end{center}\n% At most 250 words.\n"
    return f"{head}{body}\n\\chapter*{{Acknowledgements}}\n"


def test_words_are_counted_as_rendered() -> None:
    body = (
        "It changes TTFA by \\Diff{} ($n=70$; 62\\% of pre-registered\n"
        "% a comment\nagent's 0.5861)."
    )
    assert abstract_words(_main(body), NUMBERS) == [
        "It", "changes", "TTFA", "by", "357", "ms", "412", "294",
        "n", "70", "62", "of", "pre-registered", "agent's", "0.5861",
    ]  # fmt: skip


def test_an_unknown_macro_or_a_missing_marker_stops_the_count() -> None:
    with pytest.raises(SystemExit, match="no value"):
        abstract_words(_main("\\Unknown{} words"), NUMBERS)
    with pytest.raises(SystemExit, match="markers"):
        abstract_words("no abstract", NUMBERS)
    swapped = "\\chapter*{Acknowledgements}\nwords\n% At most 250 words.\n"
    with pytest.raises(SystemExit, match="out of order"):
        abstract_words(swapped, NUMBERS)


def test_the_committed_thesis_abstract_is_within_its_limit() -> None:
    words = abstract_words(
        (REPO / "thesis/main.tex").read_text(),
        (REPO / "thesis/generated/numbers.tex").read_text(),
    )
    assert 0 < len(words) <= LIMIT
