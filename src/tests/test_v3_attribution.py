"""The v3 attribution loops (REGISTRATION 2026-12-10 and its AMENDMENT): v3's
rule with one part dropped (v3_pilot_plan.DROPS, rule_of, rule_name), each arm's
records read under its own rule, a loop header's part (drop_of), the
reproduction smoke's comparison (loop_record_difference, repro), the smokes tied
to the loops' builds (builds), the mechanical reading, and the scorer's STOP
line on a failure."""

from __future__ import annotations

import copy
import dataclasses
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts.v3_attribution import (
    PARTS,
    Stopped,
    builds,
    header_refusal,
    reading,
    repro,
    repro_check,
    shared_args,
    smoke_of,
    src_differs,
    stopping,
)
from scripts.v3_pilot_plan import (
    DROP_NAMES,
    DROPS,
    RULES,
    VOLATILE,
    drop_of,
    loop_record_difference,
    rule_name,
    rule_of,
)
from scripts.v3_pilot_score import file_stats
from tests.test_v3_lookback import arm


def test_each_arm_drops_one_part_of_v3() -> None:
    v3 = dataclasses.asdict(RULES["v3"])
    for part, field in (("prompt", "prompt_before_start"), ("dedup", "dedup_max_n")):
        got = dataclasses.asdict(DROPS[part])
        assert [k for k in v3 if got[k] != v3[k]] == [field]
    # without the lookback the other two act on nothing, and the replay takes neither
    assert DROPS["lookback"] == RULES["v2"]
    assert (DROPS["prompt"].prompt_before_start, DROPS["dedup"].dedup_max_n) == (False, 0)


def test_each_arm_is_read_under_its_own_rule_and_not_under_v3s() -> None:
    for part, r in DROPS.items():
        s = file_stats(arm("v3", r=r), 0.5, r, 0.3)
        assert s.counts.words and s.counts.commits, part
    with pytest.raises(ValueError, match="decode start"):
        file_stats(arm("v3", r=DROPS["lookback"]), 0.5, RULES["v3"], 0.3)
    with pytest.raises(ValueError, match=r"prompt '.*', the rule's '.*'"):
        file_stats(arm("v3", r=DROPS["prompt"]), 0.5, RULES["v3"], 0.3)


def _header(part: str | None, **kw: Any) -> dict[str, Any]:
    rule = RULES["v3"] if part is None else DROPS[part]
    h: dict[str, Any] = {"v3": True, "v2": False, "rule": dataclasses.asdict(rule)}
    if part is not None:
        h["drop"] = part
    return {**h, **kw}


def test_drop_of_reads_the_part_and_checks_its_rule() -> None:
    assert drop_of(_header(None)) is None  # the comparator: no drop recorded
    for part in DROPS:
        assert drop_of(_header(part)) == part
    with pytest.raises(SystemExit, match="not a v3 loop"):
        drop_of(_header(None, v3=False))
    with pytest.raises(SystemExit, match="not one of"):
        drop_of(_header(None, drop="guard"))
    with pytest.raises(SystemExit, match=r"drop prompt\)$"):  # v3's rule, labelled a drop
        drop_of(_header("prompt", rule=dataclasses.asdict(RULES["v3"])))
    with pytest.raises(SystemExit, match=r"drop None\)$"):  # a drop's rule, unlabelled
        drop_of(_header(None, rule=dataclasses.asdict(DROPS["dedup"])))


def test_the_comparison_ignores_only_the_wall_clock() -> None:
    rec = arm("v3")
    other = copy.deepcopy(rec)
    for t in other["turns"]:  # type: ignore[attr-defined]
        for h in t["hyps"]:
            h["wall_ms"] = 1e9
    assert loop_record_difference(rec, other) is None
    other["turns"][0]["hyps"][1]["prompt"] = "elsewhere"  # type: ignore[index]
    assert loop_record_difference(rec, other) == (
        f"{rec['utt']} turn 0 hypothesis 2: prompt "
        f"{rec['turns'][0]['hyps'][1]['prompt']!r}, earlier 'elsewhere'"  # type: ignore[index]
    )
    fewer = copy.deepcopy(rec)
    fewer["turns"][0]["hyps"].pop()  # type: ignore[index]
    assert "hypotheses, earlier" in str(loop_record_difference(fewer, rec))
    moved = copy.deepcopy(rec)
    moved["turns"][0]["endpoint_s"] += 0.01  # type: ignore[index]
    assert loop_record_difference(moved, rec) == f"{rec['utt']} turn 0: endpoint_s differs"


def test_the_comparison_catches_every_field_but_the_wall_clock() -> None:
    rec = arm("v3")
    turn = rec["turns"][0]  # type: ignore[index]
    for key in turn:
        if key == "hyps":
            continue
        other = copy.deepcopy(rec)
        other["turns"][0][key] = "perturbed"  # type: ignore[index]
        assert loop_record_difference(other, rec) == f"{rec['utt']} turn 0: {key} differs"
    fields = sorted({f for h in turn["hyps"] for f in h})
    assert "wall_ms" in fields and "deduped_words" in fields
    for f in fields:
        other = copy.deepcopy(rec)
        h = next(h for h in other["turns"][0]["hyps"] if f in h)  # type: ignore[index]
        h[f] = "perturbed"
        got = loop_record_difference(other, rec)
        assert (got is None) == (f in VOLATILE), (f, got)
    other = copy.deepcopy(rec)
    other["turns"][0]["hyps"][0]["extra"] = 1  # type: ignore[index]
    assert str(loop_record_difference(other, rec)).endswith("fields differ: ['extra']")


def test_the_dedup_arm_differs_where_the_dedup_fires() -> None:
    v3, a3 = arm("v3", shift=0.25), arm("v3", shift=0.25, r=DROPS["dedup"])
    assert any(h.get("deduped_words") for h in v3["turns"][0]["hyps"])  # type: ignore[index]
    assert loop_record_difference(a3, v3) is not None
    s = file_stats(a3, 0.5, DROPS["dedup"], 0.3)
    assert s.counts.duplicate > 0  # without the dedup a committed word is committed again
    assert file_stats(v3, 0.5, RULES["v3"], 0.3).counts.duplicate == 0
    with pytest.raises(ValueError, match="no deduped_words recorded"):
        file_stats(a3, 0.5, RULES["v3"], 0.3)


def test_rule_of_and_rule_name() -> None:
    assert (rule_of(True, None), rule_name(True, None)) == (RULES["v3"], "v3")
    assert (rule_of(False, None), rule_name(False, None)) == (RULES["v2"], "v2")
    for part, name in DROP_NAMES.items():
        assert (rule_of(True, part), rule_name(True, part)) == (DROPS[part], f"v3 without {name}")
    with pytest.raises(SystemExit, match="--drop takes --v3"):
        rule_of(False, "dedup")


def test_reading_has_three_branches() -> None:
    assert reading(0.01, 0.05, "dedup", 574).startswith("the CI lies entirely above 0")
    assert "with the dedup than" in reading(0.01, 0.05, "dedup", 574)
    assert reading(-0.05, -0.01, "prompt", 574).startswith("the CI lies entirely below 0")
    assert reading(0.0, 0.05, "dedup", 574) == (
        "the CI includes 0: not detectable at n = 574 files (the paired 95 % CI spans "
        "[+0.0000, +0.0500])"
    )
    assert "the lookback (and so the prompt's cut and the dedup, which act only with it)" in (
        reading(0.01, 0.05, "lookback", 574)
    )


ARGS = ["--models", "m", "--seed", "0", "--v3", "--anchors", "a"]
SETTINGS = {"tail_guard_s": 0.3, "runaway_guard": True}


def _head(**kw: Any) -> dict[str, Any]:
    """A clean, full v3 loop's header (the comparator's shape)."""
    return {
        "build": "c" * 40, "args": [*ARGS, "--out", "o", "--log", "l"], "v3": True, "v2": False,
        "rule": dataclasses.asdict(RULES["v3"]), "model_sha256": "s", "tau": 0.52,
        "settings": SETTINGS, "limit": 0, "files": 574, "snap": False, "segments": False,
        "reproduce": None, **kw,
    }  # fmt: skip


def _smoke(path: Path, **kw: Any) -> Path:
    h = _head(build="a" * 40, args=[*ARGS, "--limit", "3", "--out", str(path)], limit=3, files=1)
    h.update(kw)
    path.write_text(json.dumps({"header": h}) + "\n" + json.dumps(arm("v3")) + "\n")
    return path


def test_header_refusal_names_what_is_not_a_clean_full_guarded_loop() -> None:
    assert header_refusal(_head(), None) is None
    for part in DROPS:
        assert header_refusal(_head(drop=part, rule=dataclasses.asdict(DROPS[part])), part) is None
    assert header_refusal(_head(), "dedup") == "not a clean, full, guarded v3 loop dropping dedup"
    bad: list[dict[str, Any]] = [
        {"snap": True}, {"segments": True}, {"reproduce": "x"}, {"limit": 3},
        {"build": "c" * 40 + "-dirty"}, {"settings": {**SETTINGS, "tail_guard_s": 0.5}},
        {"settings": {**SETTINGS, "runaway_guard": False}},
    ]  # fmt: skip
    for kw in bad:
        assert header_refusal(_head(**kw), None) == (
            "not a clean, full, guarded v3 loop dropping None"
        ), kw
    assert header_refusal(_head(v3=False), None) == "not a v3 loop"


def test_repro_compares_the_two_smokes(tmp_path: Path) -> None:
    old = _smoke(tmp_path / "old.jsonl")
    assert repro(_smoke(tmp_path / "new.jsonl", build="b" * 40), old).startswith(
        f"REPRODUCED: {tmp_path / 'new.jsonl'} (build bbbbbbb) equals"
    )
    bad = {
        "one build": ({"build": "a" * 40}, "the two smokes ran on one build, aaaaaaa"),
        "limit": ({"limit": 0}, r"differ in \['limit'\]"),
        "drop": ({"drop": "dedup", "rule": dataclasses.asdict(DROPS["dedup"])}, "without --drop"),
        "dirty": ({"build": "b" * 40 + "-dirty"}, "not a clean"),
        "tau": ({"tau": 0.5}, r"\['tau'\]"),
        "args": ({"args": [*ARGS, "--seed", "1"]}, r"\['args'\]"),
    }
    for name, (kw, msg) in bad.items():
        new = _smoke(tmp_path / f"{name}.jsonl", **{"build": "b" * 40, **kw})
        with pytest.raises(SystemExit, match=msg):
            repro(new, old)
    zero = _smoke(tmp_path / "zero_old.jsonl", limit=0)
    with pytest.raises(SystemExit, match=r"differ in \[\] \(limit 0\)"):
        repro(_smoke(tmp_path / "zero_new.jsonl", build="b" * 40, limit=0), zero)
    new = _smoke(tmp_path / "new.jsonl", build="b" * 40)
    rec = arm("v3")
    rec["turns"][0]["hyps"][0]["p"] = [0.0]  # type: ignore[index]
    h = json.loads(new.read_text().splitlines()[0])
    new.write_text(json.dumps(h) + "\n" + json.dumps(rec) + "\n")
    with pytest.raises(SystemExit, match=r"not reproduced: .* hypothesis 1: p"):
        repro(new, old)


def test_the_check_before_a1_needs_the_comparator_itself(tmp_path: Path) -> None:
    old, new = _smoke(tmp_path / "old.jsonl"), _smoke(tmp_path / "new.jsonl", build="b" * 40)
    comp = tmp_path / "comp.jsonl"
    comp.write_text(json.dumps({"header": _head(build="a" * 40)}) + "\n")
    line = repro_check(new, old, comp)
    assert line.startswith(f"REPRODUCED: {new} (build bbbbbbb) equals {old} (build aaaaaaa)")
    assert line.endswith(
        "the comparator's smoke ran on the comparator's build aaaaaaa with its arguments, model, "
        "tau and replay settings"
    )
    with pytest.raises(SystemExit, match="the two smokes ran on one build, aaaaaaa"):
        repro_check(old, old, comp)  # repro's refusal, through the check
    with pytest.raises(SystemExit, match=r"old\.jsonl: not a clean, full, guarded v3 loop"):
        repro_check(new, old, old)  # the comparator's smoke given as the comparator


def test_the_comparators_smoke_is_the_comparators() -> None:
    comp = _head()
    smoke = _head(args=[*ARGS, "--limit", "3", "--out", "s"], limit=3, files=3)
    assert smoke_of(smoke, comp).startswith("the comparator's smoke ran on the comparator's build")
    for kw, what in (
        ({"build": "d" * 40}, "build"),
        ({"model_sha256": "t"}, "model_sha256"),
        ({"tau": 0.5}, "tau"),
        ({"settings": {**SETTINGS, "x": 1}}, "settings"),
        ({"args": [*ARGS, "--seed", "1"]}, "args"),
    ):
        with pytest.raises(SystemExit, match=f"its {what} not the comparator's"):
            smoke_of({**smoke, **kw}, comp)


def test_builds_ties_the_smokes_and_the_arms_to_the_comparator() -> None:
    comp = _head()
    smoke = _head(args=[*ARGS, "--limit", "3", "--out", "s"], limit=3, files=3)
    rep = {"build": "r" * 40}
    arms = {
        p: _head(path=p, build="r" * 40 if p == "lookback" else "d" * 40,
                 args=[*ARGS, "--drop", p, "--out", p, "--log", p])
        for p in PARTS
    }  # fmt: skip
    same, other = (lambda a, b: False), (lambda a, b: True)
    assert builds(rep, smoke, comp, arms, same).startswith(
        "VALIDITY builds: the comparator's smoke ran on the comparator's build ccccccc"
    )
    with pytest.raises(SystemExit, match="the comparator's smoke: its build"):
        builds(rep, {**smoke, "build": "d" * 40}, comp, arms, same)
    with pytest.raises(SystemExit, match="ran on the comparator's build"):
        builds({"build": "c" * 40}, smoke, comp, arms, same)
    for kw, what in (({"tau": 0.5}, "tau"), ({"args": [*ARGS, "--seed", "1"]}, "args")):
        moved = {**arms, "prompt": {**arms["prompt"], **kw}}
        with pytest.raises(SystemExit, match=f"prompt: its {what} not the comparator's"):
            builds(rep, smoke, comp, moved, same)
    with pytest.raises(SystemExit, match="the arm lookback ran other code"):
        builds(rep, smoke, comp, arms, other)
    assert shared_args({"args": [*ARGS, "--drop", "dedup", "--out", "o", "--log", "l"]}) == ARGS


def _have(*commits: str) -> bool:
    return all(
        subprocess.run(["git", "cat-file", "-e", f"{c}^{{commit}}"], capture_output=True).returncode
        == 0
        for c in commits
    )


@pytest.mark.skipif(not _have("8e89649", "1312520", "bb0b4ef"), reason="the commits are absent")
def test_src_differs_reads_the_top_level_src_from_anywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    for where in (".", "src", "src/scripts"):
        monkeypatch.chdir(Path(__file__).resolve().parents[2] / where)
        assert not src_differs("8e89649", "1312520")  # two freeze-lift commits: NOTES only
        assert src_differs("8e89649", "bb0b4ef")  # bb0b4ef adds a script under src/


def test_a_failure_ends_in_a_stop_line() -> None:
    said: list[str] = []

    def stop(why: str) -> Any:
        said.append(why)
        raise Stopped(1)

    def boom() -> None:
        raise ValueError("boom")

    def refused() -> None:
        raise SystemExit("a refusal")

    def stopped() -> None:
        stop("its own")

    for body in (boom, refused, stopped):
        with pytest.raises(Stopped):
            stopping(body, stop)
    assert said == ["ValueError: boom", "a refusal", "its own"]  # its own STOP once
    stopping(lambda: None, stop)
    assert len(said) == 3
