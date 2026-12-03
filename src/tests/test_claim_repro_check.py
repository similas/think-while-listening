import pytest

from scripts.claim_repro_check import check
from scripts.paper_sources import Claim

A = Claim("a", "Claim A", "s", r"^LOOP s0:", "h")
B = Claim("b", "Claim B", "s", r"^LOOP s1:", "h")
OTHER = Claim("c", "Claim C", "t", r"^X", "h")
RESULTS = [
    "### Claim A",
    "",
    "```",
    "LOOP s0: 0.1 ",
    "```",
    "### Claim B",
    "",
    "```",
    "LOOP s1: 0.3",
    "```",
]


def test_identical_and_differing_lines_are_counted_and_unlogged_sources_skipped() -> None:
    log = ["# args", "LOOP s0: 0.1", "LOOP s1: 0.2"]
    same, differ = check(RESULTS, {"s": log}, [A, B, OTHER])
    assert same == 1
    assert differ == [("b", "LOOP s1: 0.3", "LOOP s1: 0.2")]


def test_a_pattern_matching_twice_stops() -> None:
    with pytest.raises(SystemExit, match="matches 2 lines"):
        check(RESULTS, {"s": ["LOOP s0: 0.1", "LOOP s0: 0.1"]}, [A])
