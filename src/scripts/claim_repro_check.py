"""Check that claims' lines in RESULTS.md reproduce their recorded log lines.

A claim's scorer, re-run by paper_results.py, prints its line into RESULTS.md
under "### <statement>" (a blank line, a fence, the line). For each claim whose
source is named with --log, this compares that line with the one line of the
recorded log the claim's pattern matches, both stripped of surrounding space.

    PYTHONPATH=src python src/scripts/claim_repro_check.py \\
        --log v2_score results/raw/run_logs/20261202_v2_score/score.log ...

Prints a header (the arguments, the build, RESULTS.md's sha256), each differing
claim with both lines, then "REPRODUCTION: N of M claim lines identical to their
recorded log lines; K differ". Exits 1 if any differ; stops if a heading or a
log line is not found exactly once.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shlex
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from scripts.paper_sources import CLAIMS, Claim
from twl.provenance import git_commit


def quoted_line(results: list[str], claim: Claim) -> str:
    """The line RESULTS.md quotes under the claim's heading."""
    head = f"### {claim.statement}"
    at = [i for i, s in enumerate(results) if s == head]
    if len(at) != 1:
        raise SystemExit(f"{claim.key}: heading found {len(at)} times in RESULTS.md")
    i = at[0]
    if results[i + 2] != "```":
        raise SystemExit(f"{claim.key}: no fenced line under its heading")
    return results[i + 3].strip()


def recorded_line(log: list[str], claim: Claim) -> str:
    """The one line of the recorded log the claim's pattern matches."""
    hits = [s.strip() for s in log if re.search(claim.pattern, s)]
    if len(hits) != 1:
        raise SystemExit(f"{claim.key}: pattern matches {len(hits)} lines of its log")
    return hits[0]


def check(
    results: list[str], logs: Mapping[str, list[str]], claims: Iterable[Claim]
) -> tuple[int, list[tuple[str, str, str]]]:
    """(identical, [(key, now, recorded)] for each that differs) over the logged sources."""
    same, differ = 0, []
    for c in claims:
        if c.source not in logs:
            continue
        now, rec = quoted_line(results, c), recorded_line(logs[c.source], c)
        if now == rec:
            same += 1
        else:
            differ.append((c.key, now, rec))
    return same, differ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results/RESULTS.md"))
    ap.add_argument("--log", nargs=2, action="append", required=True, metavar=("SOURCE", "PATH"))
    args = ap.parse_args()
    raw = args.results.read_bytes()
    print(
        f"# {shlex.join(sys.argv)}; build {git_commit()}; "
        f"{args.results} sha256 {hashlib.sha256(raw).hexdigest()}"
    )
    logs = {src: Path(p).read_text().splitlines() for src, p in args.log}
    same, differ = check(raw.decode().split("\n"), logs, CLAIMS)
    for key, now, rec in differ:
        print(f"DIFF {key}\n  now: {now}\n  log: {rec}")
    n = same + len(differ)
    print(
        f"REPRODUCTION: {same} of {n} claim lines identical to their recorded log lines; "
        f"{len(differ)} differ"
    )
    sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
