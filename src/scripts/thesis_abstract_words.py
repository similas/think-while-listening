"""The thesis abstract's length in words, as rendered (thesis/main.tex: "At most 250 words").

The abstract is the text between its "% At most 250 words." comment and
"\\chapter*{Acknowledgements}", comment lines dropped. Each macro defined in
thesis/generated/numbers.tex is replaced by its value. A word is a run of
letters or digits, joined across an inner hyphen, apostrophe, period or comma
("pre-registered", "agent's", "0.5861", "1,000"), so "($n=574$" counts n
and 574, a percent sign or a bracket counts nothing, and "-357 ms [-412,
-294]" counts four. The make check test (src/tests/test_thesis_abstract.py)
holds it at or under 250.

    python src/scripts/thesis_abstract_words.py
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIMIT = 250
START = "% At most 250 words."
END = "\\chapter*{Acknowledgements}"
WORD = re.compile(r"[A-Za-z0-9]+(?:['.,\-][A-Za-z0-9]+)*")


def abstract_words(main_tex: str, numbers_tex: str) -> list[str]:
    """The abstract's words, as rendered.

    Raises:
        SystemExit: the abstract's markers are missing or out of order, or a
            macro has no value.
    """
    if main_tex.count(START) != 1 or main_tex.count(END) != 1:
        raise SystemExit("the abstract's markers are not in main.tex once each")
    if main_tex.index(START) > main_tex.index(END):
        raise SystemExit("the abstract's markers are out of order")
    body = main_tex[main_tex.index(START) : main_tex.index(END)]
    body = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("%"))
    vals = {
        m.group(1): m.group(2)
        for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}  %", numbers_tex)
    }
    t = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: vals.get(m.group(1), m.group(0)), body)
    unknown = sorted(set(re.findall(r"\\[A-Za-z]+", t)))
    if unknown:
        raise SystemExit(f"the abstract uses macros with no value: {unknown}")
    t = t.replace("\\%", "%").replace("\\,", " ").replace("~", " ").replace("$", " ")
    return WORD.findall(t)


def main() -> None:
    words = abstract_words(
        (REPO / "thesis/main.tex").read_text(),
        (REPO / "thesis/generated/numbers.tex").read_text(),
    )
    print(f"thesis abstract: {len(words)} words as rendered (limit {LIMIT})")


if __name__ == "__main__":
    main()
