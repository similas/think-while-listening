"""The VOID and TEST runs make_tables marks, checked against NOTES (Ali's decision 3 (a)
on d7b91a4): each registry entry names a NOTES heading that exists, and in that entry
the words naming the run sit within a stated number of lines of words stating its
status. Pass 1's runs, named by set and rep only, are tied to phase1.md's run order
and turn counts."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from twl.run_status import PASS1_VOID, RUN_STATUS

REPO = Path(__file__).resolve().parents[2]
NOTES = (REPO / "results" / "NOTES.md").read_text(encoding="utf-8").split("\n")


def _entry(heading: str) -> list[str]:
    """The lines of the NOTES entry under a heading line, up to the next heading."""
    starts = [i for i, line in enumerate(NOTES) if line == heading]
    assert len(starts) == 1, f"heading found {len(starts)} times: {heading}"
    i = starts[0]
    j = next((k for k in range(i + 1, len(NOTES)) if NOTES[k].startswith("## ")), len(NOTES))
    return NOTES[i:j]


def _phase1_runs() -> list[tuple[str, int]]:
    """phase1.md's REACTIVE rows in order: run id (mark stripped) and turn count."""
    text = (REPO / "results" / "tables" / "phase1.md").read_text(encoding="utf-8")
    return [
        (m.group(1), int(m.group(2)))
        for m in re.finditer(r"^\| (reactive-\S+)(?: \((?:VOID|TEST)\))? \| (\d+) \|", text, re.M)
    ]


@pytest.mark.parametrize("run", sorted(RUN_STATUS))
def test_the_declaring_entry_names_the_run_beside_its_status(run: str) -> None:
    status, heading, named_as, status_as, near = RUN_STATUS[run]
    assert re.fullmatch(r"reactive-\d{8}-\d{6}-[0-9a-f]{6}", run)
    assert status in ("VOID", "TEST")
    other = "TEST" if status == "VOID" else "VOID"
    assert status in status_as.upper() and other not in status_as.upper()
    lines = _entry(heading)
    named = [k for k, line in enumerate(lines) if named_as in line]
    stated = [k for k, line in enumerate(lines) if status_as in line]
    assert named and stated
    assert min(abs(a - b) for a in named for b in stated) <= near


def test_a_suffix_names_its_own_run() -> None:
    # where the entry names a run by its suffix (the last 6-hex group), it is this run's
    for run, entry in RUN_STATUS.items():
        groups = re.findall(r"\b[0-9a-f]{6}\b", entry.named_as)
        if groups:
            assert groups[-1] == run[-6:], run


def test_pass_1s_abort_rows_are_the_days_runs_at_their_table_places() -> None:
    # The entry lists the day's first eight runs in start order, by set and rep; its
    # ABORT rows are named so, with their turn counts. phase1.md lists runs in start order.
    lines = _entry(PASS1_VOID)
    table = [line for line in lines if re.match(r"    \w+ +rep\d ", line)]
    assert len(table) == 8
    day = [(r, n) for r, n in _phase1_runs() if r.startswith("reactive-20261001-")][:8]
    marked = {r: e for r, e in RUN_STATUS.items() if e.heading == PASS1_VOID}
    assert len(marked) == 3
    for run, entry in marked.items():
        place = next(k for k, line in enumerate(table) if entry.named_as in line)
        assert day[place][0] == run
        turns = re.search(r"(\d+) turns", entry.named_as)
        assert turns and int(turns.group(1)) == day[place][1]


def _make_tables():
    scripts = REPO / "src" / "scripts"
    spec = importlib.util.spec_from_file_location("make_tables", scripts / "make_tables.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run_label_marks_a_declared_run_only() -> None:
    mt = _make_tables()
    assert mt.run_label("reactive-20261116-185503-6ca93d") == (
        "reactive-20261116-185503-6ca93d (VOID)"
    )
    assert mt.run_label("reactive-20261116-191345-f45b03") == (
        "reactive-20261116-191345-f45b03 (TEST)"
    )
    assert mt.run_label("reactive-20261008-114351-9ae173") == "reactive-20261008-114351-9ae173"


def test_the_reactive_table_carries_the_mark(tmp_path: Path) -> None:
    mt = _make_tables()
    for name in ("reactive-20261116-185503-6ca93d", "reactive-20261008-114351-9ae173"):
        d = tmp_path / "reactive" / name
        d.mkdir(parents=True)
        recs = [
            {"kind": "run_meta"},
            {
                "kind": "turn_record",
                "turn": 1,
                "valid": True,
                "invalid_reason": "",
                "stages_ms": {"speech_end_est": 0.0, "audio_out_first": 3000.0},
                "transcript": "x",
            },
        ]
        (d / "turns.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    out: list[str] = []
    mt.table_reactive(tmp_path, out)
    rows = [line for line in out if line.startswith("| reactive-")]
    assert rows[0].startswith("| reactive-20261008-114351-9ae173 | ")
    assert rows[1].startswith("| reactive-20261116-185503-6ca93d (VOID) | ")
