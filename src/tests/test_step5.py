"""Step 5's glue (Ali's STEP 5 of 2026-12-17): the set files and the report's bar reading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.step5_common import read_set
from scripts.step5_report import bar1, section


def _set(tmp: Path, corpus: str, keys: list[str]) -> Path:
    p = tmp / "s.json"
    p.write_text(json.dumps({"corpus": corpus, "held_out": keys}))
    return p


def test_read_set_returns_corpus_and_uids_in_order(tmp_path: Path) -> None:
    p = _set(
        tmp_path, "librispeech-dev-clean", ["librispeech-dev-clean:b", "librispeech-dev-clean:a"]
    )
    corpus, uids, h = read_set(p)
    assert (corpus, uids, len(h)) == ("librispeech-dev-clean", ["b", "a"], 64)


@pytest.mark.parametrize(
    "keys",
    [[], ["librispeech-dev-other:a"], ["librispeech-dev-clean:a", "librispeech-dev-clean:a"]],
)
def test_read_set_refuses_an_empty_foreign_or_repeated_list(
    tmp_path: Path, keys: list[str]
) -> None:
    with pytest.raises(SystemExit):
        read_set(_set(tmp_path, "librispeech-dev-clean", keys))


def test_bar1_reads_the_ci_against_0_and_beside_it_0_5() -> None:
    assert bar1(0.01, 0.2, 0.1)[0] == "HOLDS"
    assert bar1(0.0, 0.2, 0.1)[0] == "DOES NOT HOLD"
    assert bar1(-0.1, 0.2, 0.1)[0] == "DOES NOT HOLD"
    assert bar1(0.51, 0.7, 0.6)[1].startswith("clears 0.5")
    assert "includes it" in bar1(0.4, 0.6, 0.5)[1]
    assert "entirely below" in bar1(0.1, 0.4, 0.2)[1]


LOOP = (
    "LOOP L15_R600_text_s0 (tau 0.52): g_cl = {g} [{lo}, {hi}] (model 10 on its own stream; "
    "LA-2 5, oracle 20 on step 1's; of 30 words); false-commit rate 0.0400 [0.0300, 0.0500] "
    "(100 commits, 4 false)"
)
ANCH = (
    "ANCHORS guarded (scored): files 3; finals' scored words 30; LA-2 commits 50 (correct 48; "
    "...); LA-2 false-commit rate 2/50 = 0.0400 [0.0100, 0.0800]; LA-2 correct committed ..."
)


def _logs(tmp: Path, loop: str, bar: str) -> tuple[Path, Path]:
    s, a = tmp / "score.log", tmp / "anchors.log"
    s.write_text(loop + "\n" + bar + "\n")
    a.write_text(ANCH + "\n")
    return s, a


def test_section_pending_b3_when_b1_and_b2_hold(tmp_path: Path) -> None:
    s, a = _logs(
        tmp_path,
        LOOP.format(g="0.3333", lo="0.1000", hi="0.5000"),
        "PRECISION BAR ...; the bar is met",
    )
    text = "\n".join(section("dev-clean", s, a))
    assert "VERDICT: PENDING B3 on dev-clean (B1 HOLDS, B2 MET)" in text
    assert "4 false of 100 commits" in text


def test_section_does_not_hold_when_b1_fails(tmp_path: Path) -> None:
    s, a = _logs(
        tmp_path,
        LOOP.format(g="0.0100", lo="-0.0500", hi="0.0700"),
        "PRECISION BAR ...; the bar is met",
    )
    assert "VERDICT: DOES NOT HOLD on dev-clean" in "\n".join(section("dev-clean", s, a))


def test_section_says_a_missing_or_stopped_log(tmp_path: Path) -> None:
    assert any(x.startswith("MISSING") for x in section("x", tmp_path / "no", tmp_path / "no"))
    s, a = _logs(tmp_path, "STOP: something", "")
    assert any(x.startswith("STOPPED") for x in section("x", s, a))


def test_section_robust_gives_no_verdict_and_reads_each_seed(tmp_path: Path) -> None:
    loop1 = LOOP.format(g="0.3333", lo="0.1000", hi="0.5000").replace("_s0", "_s1")
    s, a = _logs(tmp_path, loop1, "PRECISION BAR ...; the bar is met")
    text = "\n".join(section("dev-clean", s, a, robust=True))
    assert "VERDICT" not in text and "L15_R600_text_s1" in text
    assert "(read off the rounded values)" in text


def test_section_refuses_a_primary_log_without_seed_0(tmp_path: Path) -> None:
    loop1 = LOOP.format(g="0.3333", lo="0.1000", hi="0.5000").replace("_s0", "_s1")
    s, a = _logs(tmp_path, loop1, "PRECISION BAR ...; the bar is met")
    assert any(x.startswith("INCOMPLETE") for x in section("dev-clean", s, a))
