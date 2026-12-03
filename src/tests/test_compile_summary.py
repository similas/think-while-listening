"""compile_summary: page count, warnings and errors from hand-written logs."""

from __future__ import annotations

from pathlib import Path

from scripts.compile_summary import summarize

WIDTH = 4000  # the workflow's max_print_line

LOG = """\
This is pdfTeX, Version 3.141592653-2.6-1.40.28 (TeX Live 2026) (preloaded format=pdflatex)
entering extended mode
Overfull \\hbox (12.5pt too wide) in paragraph at lines 120--125
[]\\OT1/cmr/m/n/10 text
Underfull \\vbox (badness 10000) has occurred while \\output is active []
Package hyperref Warning: Token not allowed in a PDF string (Unicode):
(hyperref)                removing `math shift' on input line 45.
Package hyperref Warning: Token not allowed in a PDF string (Unicode):
(hyperref)                removing `math shift' on input line 61.
LaTeX Warning: Reference `sec:x' on page 3 undefined on input line 120.
Output written on main.pdf (9 pages, 412345 bytes).
"""


RUN1_TAIL = (  # paper/latexmk.out, lines 322-345, run 47163926070
    "Running 'bibtex  \"main.aux\"'",
    "------------",
    "3 is a bad bad",
    "Latexmk: Summary of warnings from last run of *latex:",
    "  Latex failed to resolve 19 reference(s)",
    "  Latex failed to resolve 48 citation(s)",
    "Latexmk: Errors, so I did not complete making targets",
    "Latexmk: ====Problematic refs and citations with line #s in .tex file:",
    "  Citation `stivers2009universals' on page 1 undefined on input line 95",
    "  Reference `fig:stages' on page 1 undefined on input line 99",
    "  Citation `predgen2025' on page 1 undefined on input line 103",
    "  Citation `ltsvoiceagent2026' on page 1 undefined on input line 103",
    "  Citation `epa2026' on page 1 undefined on input line 103",
    "  Citation `livemind2024' on page 1 undefined on input line 103",
    "  Citation `shanks2025' on page 1 undefined on input line 105",
    " And 60 more --- see log file 'main.log'",
    "Collected error summary (may duplicate other messages):",
    "Latexmk: Sometimes, the -f option can be used to get latexmk",
    "  to try to force complete processing.",
    "  But normally, you will need to correct the file(s) that caused the",
    "  error, and then rerun latexmk.",
    "  In some cases, it is best to clean out generated files before rerunning",
    "  latexmk after you've corrected the files.",
    "  bibtex main: Could not open bibtex log file for 'main'",
)


def _doc(tmp_path: Path, log: str | None, blg: str | None, out: str | None) -> Path:
    d = tmp_path / "paper"
    d.mkdir()
    (d / "main.tex").write_text("\\newif\\ifextended\n\\extendedfalse\n  \\anonymoustrue\n")
    for name, text in (("main.log", log), ("main.blg", blg), ("latexmk.out", out)):
        if text is not None:
            (d / name).write_text(text, encoding="latin-1")
    return d


def test_a_clean_log_gives_its_pages_and_every_count(tmp_path: Path) -> None:
    out = "\n".join(f"line {i}" for i in range(50))
    d = _doc(tmp_path, LOG, "Warning--empty year in smith2020\nDone.\n", out)
    lines = summarize(d, "paper", 0, tail=3, max_print_line=WIDTH)
    assert lines[0] == (
        "BUILD paper: latexmk exit 0, its error lines 0; TeX Live 2026; 9 pages (main.pdf); "
        "errors 0; "
        "missing files 0; overfull 1; underfull 1; warnings 3 (2 distinct); "
        "bibtex warnings 1; absent logs none; max_print_line 4000, lines at that width 0"
    )
    assert lines[1].endswith("; switches in main.tex: \\extendedfalse")
    # the two hyperref warnings differ only in their input line: one, twice
    assert (
        "    2x Package hyperref Warning: Token not allowed in a PDF string (Unicode): "
        "removing `math shift'"
    ) in lines
    assert lines[-4:] == [
        "  latexmk.out, last 3 lines:",
        "    line 47",
        "    line 48",
        "    line 49",
    ]


def test_a_missing_package_is_an_error_and_a_missing_file_and_no_pdf(tmp_path: Path) -> None:
    log = (
        "This is pdfTeX, Version 3.14 (TeX Live 2026) (preloaded format=pdflatex)\n"
        "! LaTeX Error: File `pdfx.sty' not found.\n"
    )
    lines = summarize(_doc(tmp_path, log, None, None), "paper", 12, tail=30, max_print_line=WIDTH)
    assert lines[0].startswith(
        "BUILD paper: latexmk exit 12, its error lines 0; TeX Live 2026; no PDF; errors 1;"
    )
    assert "missing files 1;" in lines[0]
    assert "; absent logs main.blg, latexmk.out;" in lines[0]
    assert "    pdfx.sty" in lines


def test_absent_logs_are_named_never_read_as_clean(tmp_path: Path) -> None:
    line = summarize(_doc(tmp_path, None, None, None), "thesis", 1, tail=30, max_print_line=WIDTH)[
        0
    ]
    assert "TeX Live unknown; no PDF;" in line
    assert "; absent logs main.log, main.blg, latexmk.out;" in line


def test_a_message_right_after_a_full_width_line_is_still_read(tmp_path: Path) -> None:
    # TeX starts a message on the next line with no break of its own when the
    # line before ended exactly at max_print_line: it must not be glued on
    full = "(/usr/share/texlive/fonts/type1/public/amsfonts/cm/cmr10.pfb)" + "x" * 18
    assert len(full) == 79
    log = LOG.replace("Output written", full + "\nOutput written")
    lines = summarize(_doc(tmp_path, log, None, None), "paper", 0, tail=0, max_print_line=79)
    assert "; 9 pages (main.pdf);" in lines[0]
    # counted: the full line and the banner, which is longer than 79 here
    assert lines[0].endswith("max_print_line 79, lines at that width 2")


def test_logs_split_at_newlines_only(tmp_path: Path) -> None:
    # 0x85 is NEL to str.splitlines; in a UTF-8 log read as latin-1 it is
    # half of a character such as "\u0105"
    log = LOG.replace("Reference `sec:x'", "Reference `sec:\u0105'")
    d = _doc(tmp_path, None, None, None)
    (d / "main.log").write_bytes(log.encode("utf-8"))
    lines = summarize(d, "paper", 0, tail=0, max_print_line=WIDTH)
    assert "warnings 3 (2 distinct)" in lines[0]


def test_a_failure_outside_pdflatex_shows_on_the_build_line(tmp_path: Path) -> None:
    # run 47163926070: bibtex stopped ("3 is a bad bad"), main.log has no "! "
    # line, and latexmk exited 12; its own error lines say so
    d = _doc(tmp_path, LOG, None, "\n".join(RUN1_TAIL) + "\n")
    lines = summarize(d, "paper", 12, tail=0, max_print_line=WIDTH)
    assert lines[0].startswith("BUILD paper: latexmk exit 12, its error lines 2; ")
    assert "; errors 0; " in lines[0]
    i = lines.index("  latexmk error lines:")
    assert lines[i + 1 : i + 4] == [
        "    Latexmk: Errors, so I did not complete making targets",
        "      bibtex main: Could not open bibtex log file for 'main'",
        "  overfull boxes:",
    ]  # latexmk's advice ("  latexmk after you've corrected the files.") is not one


def test_a_pdflatex_failure_is_a_latexmk_error_line(tmp_path: Path) -> None:
    out = (
        "Latexmk: Errors, so I did not complete making targets\n"
        "Collected error summary (may duplicate other messages):\n"
        "  pdflatex: Command for 'pdflatex' gave return code 1\n"
        "      Refer to 'main.log' and/or above output for details\n"
    )
    lines = summarize(_doc(tmp_path, LOG, None, out), "paper", 12, tail=0, max_print_line=WIDTH)
    assert lines[0].startswith("BUILD paper: latexmk exit 12, its error lines 2; ")
    assert "      pdflatex: Command for 'pdflatex' gave return code 1" in lines
