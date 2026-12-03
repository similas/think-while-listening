"""Summarize one LaTeX build for the box: its page count, warnings and errors.

The CI compile (.github/workflows/compile.yml; Ali's decision 1 (c) of
2026-12-03) runs latexmk on paper/ and thesis/ in a pinned TeX Live image and
calls this once per document. It reads the document's main.tex for its
build switches ("\\extendedfalse") and three logs of its directory: main.log
(the final pdflatex pass's log, which latexmk leaves), main.blg (bibtex's) and
latexmk.out (latexmk's own output, which the workflow captures). The summary
goes to the compile-reports branch with those logs, so every number in it can
be checked against the log it came from.

    python3 src/scripts/compile_summary.py --doc paper --exit 0 --max-print-line 1000000

TeX wraps its log at max_print_line characters, and a message that follows a
line wrapped at exactly that width starts with no break of its own, so no
parser can find it reliably. The workflow sets max_print_line far above any
line's length (kpathsea reads it from the environment), and the BUILD line
counts the lines that reach it: 0 means none was wrapped.

The first output line is "BUILD <doc>: ..." with every count; the lines under
it list the errors, missing files, overfull and underfull boxes and the
warnings, then latexmk's last lines. Standard library only: the runner has
python3 but not the project's environment. A log that is absent is reported,
never treated as clean.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# How many distinct lines of each list are printed before "... N more".
LIST_CAP = 40

_PAGES = re.compile(r"^Output written on (\S+) \((\d+) pages?, \d+ bytes\)\.")
_ENGINE = re.compile(r"^This is (.*?\(TeX Live (\d{4})\))")
_MISSING = re.compile(r"^! LaTeX Error: File `([^']+)' not found\.")
_WARNING = re.compile(r"^(LaTeX|Package \S+|Class \S+|LaTeX Font|pdfTeX) warning", re.IGNORECASE)
_CONTINUED = re.compile(r"^\([^)\s]*\)\s+(\S.*)$")
_LINE_NO = re.compile(r" on input line \d+\.?$")
# A build switch set at the top level of main.tex, e.g. "\extendedfalse".
_SWITCH = re.compile(r"^(\\[A-Za-z]+(?:true|false))\s*(?:%.*)?$")


@dataclass
class Build:
    """What one document's logs say about its build."""

    doc: str
    exit_code: int
    engine: str | None = None
    tex_live: str | None = None
    pdf: str | None = None
    pages: int | None = None
    errors: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    overfull: list[str] = field(default_factory=list)
    underfull: list[str] = field(default_factory=list)
    warnings: Counter[str] = field(default_factory=Counter)
    bibtex_warnings: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    at_width: int = 0  # main.log lines as long as max_print_line: possibly wrapped


def read_log(build: Build, lines: list[str]) -> None:
    """Fill `build` from the final pass's main.log."""
    for i, line in enumerate(lines):
        if build.engine is None and (m := _ENGINE.match(line)):
            build.engine, build.tex_live = m.group(1), m.group(2)
        if m := _PAGES.match(line):
            build.pdf, build.pages = m.group(1), int(m.group(2))
        if m := _MISSING.match(line):
            build.missing.append(m.group(1))
        if line.startswith("! "):
            build.errors.append(line)
        if line.startswith(("Overfull \\hbox", "Overfull \\vbox")):
            build.overfull.append(line)
        if line.startswith(("Underfull \\hbox", "Underfull \\vbox")):
            build.underfull.append(line)
        if _WARNING.match(line):
            # A warning continues on lines that start with its source in
            # parentheses, "(hyperref)   ..."; the input line number is
            # dropped so that repeats count as one.
            text = line
            for nxt in lines[i + 1 :]:
                if not (m := _CONTINUED.match(nxt)):
                    break
                text += " " + m.group(1)
            build.warnings[_LINE_NO.sub("", text)] += 1


def read_blg(build: Build, lines: list[str]) -> None:
    """Fill `build` from bibtex's main.blg."""
    build.bibtex_warnings = [s for s in lines if s.startswith("Warning--")]


def summarize(
    directory: Path, doc: str, exit_code: int, tail: int, max_print_line: int
) -> list[str]:
    """The summary lines for one document built in `directory`.

    Args:
        directory: the document's directory, holding main.tex, main.log, main.blg
            and latexmk.out.
        doc: the document's name, printed on every BUILD line.
        exit_code: latexmk's exit status, as the workflow recorded it.
        tail: how many of latexmk's last output lines to print.
        max_print_line: the width TeX wrapped the log at (the workflow sets
            it far above any line's length, so no message is wrapped).

    Returns:
        The lines, without newlines.
    """
    build = Build(doc=doc, exit_code=exit_code)
    tex = directory / "main.tex"
    switches = [m.group(1) for s in tex.read_text().splitlines() if (m := _SWITCH.match(s))]
    files = {name: directory / name for name in ("main.log", "main.blg", "latexmk.out")}
    text: dict[str, list[str]] = {}
    for name, path in files.items():
        if path.is_file():
            # "\n" only: str.splitlines also breaks at bytes such as 0x85,
            # which a UTF-8 character read as latin-1 can hold
            text[name] = [
                s.removesuffix("\r") for s in path.read_bytes().decode("latin-1").split("\n")
            ]
        else:
            build.absent.append(name)
    if "main.log" in text:
        read_log(build, text["main.log"])
        build.at_width = sum(1 for s in text["main.log"] if len(s) >= max_print_line)
    if "main.blg" in text:
        read_blg(build, text["main.blg"])

    pages = "no PDF" if build.pages is None else f"{build.pages} pages ({build.pdf})"
    out = [
        f"BUILD {doc}: latexmk exit {exit_code}; "
        f"TeX Live {build.tex_live or 'unknown'}; {pages}; "
        f"errors {len(build.errors)}; missing files {len(build.missing)}; "
        f"overfull {len(build.overfull)}; underfull {len(build.underfull)}; "
        f"warnings {sum(build.warnings.values())} ({len(build.warnings)} distinct); "
        f"bibtex warnings {len(build.bibtex_warnings)}; "
        f"absent logs {', '.join(build.absent) or 'none'}; "
        f"max_print_line {max_print_line}, lines at that width {build.at_width}",
        f"  engine: {build.engine or 'not found in main.log'}; "
        f"switches in main.tex: {' '.join(switches) or 'none'}",
    ]
    out += _listing("errors", build.errors)
    out += _listing("missing files", build.missing)
    out += _listing("overfull boxes", build.overfull)
    out += _listing("underfull boxes", build.underfull)
    out += _listing("warnings", [f"{n}x {w}" for w, n in build.warnings.most_common()])
    out += _listing("bibtex warnings", build.bibtex_warnings)
    last = text.get("latexmk.out", [])[-tail:] if tail > 0 else []
    out.append(f"  latexmk.out, last {len(last)} lines:")
    out += [f"    {s}" for s in last]
    return out


def _listing(title: str, items: list[str]) -> list[str]:
    """A titled, capped list; nothing when empty."""
    if not items:
        return []
    shown = items[:LIST_CAP]
    lines = [f"  {title}:"] + [f"    {s}" for s in shown]
    if len(items) > len(shown):
        lines.append(f"    ... {len(items) - len(shown)} more")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--doc", required=True, help="the document's directory: paper or thesis")
    ap.add_argument("--exit", type=int, required=True, dest="exit_code", help="latexmk's status")
    ap.add_argument("--tail", type=int, default=30, help="latexmk.out lines to print")
    ap.add_argument(
        "--max-print-line", type=int, required=True, help="the width TeX wrapped the log at"
    )
    args = ap.parse_args()
    lines = summarize(Path(args.doc), args.doc, args.exit_code, args.tail, args.max_print_line)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
