"""Runs that results/NOTES.md declares VOID, TEST, DISCARDED or SMOKE. make_tables
marks them.

Ali's decision 3 (a) on d7b91a4 (NOTES "2026-12-03 — DECISIONS on d7b91a4 (Ali)"),
VOID and TEST; decisions 4 (b) and 5 (b) on 6259b4c (NOTES "2026-12-04 — DECISIONS
on 6259b4c (Ali)"), pass 1r's rep U1 VOID and the DISCARDED and SMOKE runs.
Each run maps to its status, the heading of the NOTES entry that declares it, the
words in that entry that name the run, the words that state its status, and how many
lines apart the two may be. src/tests/test_run_status.py checks it against NOTES: a
typo, or a status word not within `near` lines of the run's name, fails make check;
whether the words apply to the run is read in review.
"""

from __future__ import annotations

from typing import NamedTuple

STATUSES = ("VOID", "TEST", "DISCARDED", "SMOKE")


class RunStatus(NamedTuple):
    status: str  # one of STATUSES
    heading: str  # the declaring NOTES entry's heading line, whole
    named_as: str  # words in that entry that name the run
    status_as: str  # words in that entry that state the status
    near: int  # most lines between a named_as line and a status_as line


LISTENER_PENALTY = "## 2026-09-22 — The LISTENER has an overlap penalty too: +690 ms [526, 989]"
POST_MORTEM_0922 = "## 2026-09-22 — POST-MORTEM of reactive-20260922-130314-6a8b26 (run 3, VOID)"
PASS1_VOID = (
    "## 2026-10-01 — PASS 1 VOID (3 runs). The cause is a VAD split, and the invariant was wrong"
)
P5_VOID = "## 2026-10-06 — P5 RUN VOIDED BY MY OWN COMPUTE ON THE BOX. Cause, scope, and the fence"
P9B_KILL_VOID = (
    '## 2026-10-06 — CORRECTION to "P9b HOLDS": validity check 1 FAILED in every KILL run'
)
P9B_RERUN_VOIDS = (
    "## 2026-10-06 — P9b RE-RUN: check 1 voids 2 of 3 KILL runs again. "
    "Design not met; decision to the user"
)
PASS9_RUN1_VOID = (
    "## 2026-11-16 — PASS 9 RUN 1 VOID (the system answered itself); "
    "AMENDMENT: half-duplex live input, before any further pass 9 run"
)
P9B_SMOKES = (
    "## 2026-10-07 — P9b final attempt: BUILD GREEN. Awaiting the A2 decision before the run"
)
DECISIONS_6259B4C = (
    "## 2026-12-04 — DECISIONS on 6259b4c (Ali): item 9 by option (e), Fig. 1's n named, "
    "the committer's arc as written, U1 VOID, the DISCARDED and SMOKE runs marked, the "
    "llama-server stopped until v3; ITEM 9 APPLIED, the page is the CI compile's to measure"
)
PASS9_TESTS = (
    "## 2026-11-16 — Half-duplex TEST runs (unscored): the second passes; "
    "pass 9 paused before run 1"
)

# Pass 1's first attempt: its four completed runs are DISCARDED (they ran under a
# different harness build), named by set and rep in the entry's table; the
# DISCARDED line is 45 to 50 lines below it.
RUN_STATUS: dict[str, RunStatus] = {
    "reactive-20261001-133232-0a4f19": RunStatus(
        "DISCARDED", PASS1_VOID, "sixteen     rep1  OK     16 turns", "are DISCARDED", 50
    ),
    "reactive-20261001-133522-28b694": RunStatus(
        "DISCARDED", PASS1_VOID, "short_digit rep1  OK     20 turns", "are DISCARDED", 49
    ),
    "reactive-20261001-134429-3347a9": RunStatus(
        "DISCARDED", PASS1_VOID, "sixteen     rep2  OK", "are DISCARDED", 46
    ),
    "reactive-20261001-134642-6b7c5d": RunStatus(
        "DISCARDED", PASS1_VOID, "short_digit rep2  OK", "are DISCARDED", 45
    ),
    "reactive-20260922-114950-c676ba": RunStatus(
        "VOID", LISTENER_PENALTY, "c676ba", "three of the 13 runs are VOID", 0
    ),
    "reactive-20260922-121855-5cd956": RunStatus(
        "VOID", LISTENER_PENALTY, "5cd956", "three of the 13 runs are VOID", 0
    ),
    "reactive-20260922-130314-6a8b26": RunStatus(
        "VOID", POST_MORTEM_0922, "reactive-20260922-130314-6a8b26", "(run 3, VOID)", 0
    ),
    "reactive-20261001-133850-60eec5": RunStatus(
        "VOID", PASS1_VOID, "long_digit  rep1  ABORT   3 turns", "PASS 1 VOID (3 runs)", 4
    ),
    "reactive-20261001-133918-c86109": RunStatus(
        "VOID", PASS1_VOID, "multi_step  rep1  ABORT  16 turns", "PASS 1 VOID (3 runs)", 5
    ),
    "reactive-20261001-135008-775fb9": RunStatus(
        "VOID", PASS1_VOID, "long_digit  rep2  ABORT   3 turns", "PASS 1 VOID (3 runs)", 8
    ),
    "reactive-20261006-103658-98d000": RunStatus(
        "VOID", P5_VOID, "reactive-...98d000", "P5 IS VOID", 11
    ),
    "reactive-20261006-104837-5e3a27": RunStatus(
        "VOID", P5_VOID, "reactive-...5e3a27", "P5 IS VOID", 10
    ),
    "reactive-20261006-140054-ab1376": RunStatus(
        "VOID", P9B_KILL_VOID, "KILL ab1376", "ALL THREE KILL RUNS ARE VOID", 17
    ),
    "reactive-20261006-141127-236c6f": RunStatus(
        "VOID", P9B_KILL_VOID, "KILL 236c6f", "ALL THREE KILL RUNS ARE VOID", 16
    ),
    "reactive-20261006-142155-b1ac96": RunStatus(
        "VOID", P9B_KILL_VOID, "KILL b1ac96", "ALL THREE KILL RUNS ARE VOID", 15
    ),
    "reactive-20261006-151951-091fee": RunStatus(
        "VOID", P9B_RERUN_VOIDS, "KILL 091fee", "-> VOID", 0
    ),
    "reactive-20261006-154048-40cce7": RunStatus(
        "VOID", P9B_RERUN_VOIDS, "KILL 40cce7", "-> VOID", 0
    ),
    "reactive-20261007-184113-660b26": RunStatus(
        "SMOKE", P9B_SMOKES, "660b26", "SMOKES, MECHANICS ONLY", 4
    ),
    "reactive-20261007-184248-33b737": RunStatus(
        "SMOKE", P9B_SMOKES, "33b737", "SMOKES, MECHANICS ONLY", 11
    ),
    "reactive-20261007-184410-4c830a": RunStatus(
        "SMOKE", P9B_SMOKES, "4c830a", "SMOKES, MECHANICS ONLY", 14
    ),
    "reactive-20261013-124828-eecf2d": RunStatus(
        "VOID", DECISIONS_6259B4C, "run U1 (eecf2d, pass 1r) is VOID", "is VOID", 0
    ),
    "reactive-20261116-185503-6ca93d": RunStatus(
        "VOID", PASS9_RUN1_VOID, "reactive-20261116-185503-6ca93d", "IS VOID", 1
    ),
    "reactive-20261116-191345-f45b03": RunStatus(
        "TEST", PASS9_TESTS, "reactive-20261116-191345-f45b03", "TEST 1", 0
    ),
    "reactive-20261116-192626-98e4de": RunStatus(
        "TEST", PASS9_TESTS, "reactive-20261116-192626-98e4de", "TEST 2", 0
    ),
}
