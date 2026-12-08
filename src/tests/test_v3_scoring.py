"""The v3 PRE-REGISTRATION's scoring paths (2026-12-08): the by-centre
eligibility on a v2 stream (tau'(1)'s count), the configuration choice, the
train log, the tau log's rule and the v3 lineage.

The script-level tests need pyarrow and lightgbm (twl-learn); make check's
venv has neither, so they skip there."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from twl.step2_count import count_prepared, prepare_turn


def _w(text: str, s: float, e: float) -> dict[str, Any]:
    return {"text": text, "start_s": s, "end_s": e}


def _turn() -> dict[str, Any]:
    """Two offers from a committed end of 0: the second re-times "cat" to start
    0.05 s before the end of "the", the word the committer took from the first."""
    hyp = {"frozen": False, "committed_end_s": 0.0}
    return {
        "final_words": [_w("the", 0.0, 0.5), _w("cat", 0.5, 1.0)],
        "hyps": [
            dict(hyp, issued_s=1.0, words=[_w("the", 0.0, 0.5), _w("cat", 0.5, 1.0)]),
            dict(hyp, issued_s=1.5, words=[_w("the", 0.0, 0.5), _w("cat", 0.45, 1.0)]),
        ],
    }


def _commit_the_then_cat(h: int, fresh, eligible, units, aligned) -> set[int]:  # type: ignore[no-untyped-def]
    return {0} if h == 1 else {1}


def test_on_a_v2_stream_the_fresh_words_stay_by_start_and_eligibility_is_by_centre() -> None:
    by_start = prepare_turn(_turn(), True, False)
    counted = dataclasses.replace(by_start, by_centre=True)  # load_stream's count_v3
    # the fresh words, which index the stream's rows, are the stream's own
    assert [[w.text for w in f] for _h, _i, _c, f, _u, _a in counted.hyps] == [
        ["the", "cat"],
        ["the", "cat"],
    ]
    # by start, "cat" (0.45 s) lies before the committer's own end (0.5 s)
    with pytest.raises(ValueError, match="ineligible"):
        count_prepared(by_start, _commit_the_then_cat)
    # by centre (0.725 s) it is eligible: the one place the two counts differ on S(3)
    c = count_prepared(counted, _commit_the_then_cat)
    assert (c.commits, c.correct_words) == (2, 2)


# ---- the scripts (twl-learn)


@pytest.fixture
def tau_mod():  # type: ignore[no-untyped-def]
    pytest.importorskip("pyarrow")
    pytest.importorskip("lightgbm")
    from scripts import step2_v2_tau

    return step2_v2_tau


def test_chosen_config_is_the_lowest_mean_a_tie_to_the_first(tau_mod) -> None:  # type: ignore[no-untyped-def]
    from scripts.step2_train import chosen_config, median_seed

    ll = {"A_s0": 0.25, "A_s1": 0.75, "B_s0": 0.5, "B_s1": 0.5, "C_s0": 0.125, "C_s1": 1.0}
    assert chosen_config(ll, ["A", "B", "C"], (0, 1)) == ("A", {"A": 0.5, "B": 0.5, "C": 0.5625})
    assert chosen_config(ll, ["B", "A", "C"], (0, 1))[0] == "B"
    assert median_seed({0: 0.5, 1: 0.4, 2: 0.6}) == 0
    assert median_seed({0: 0.5, 1: 0.5, 2: 0.5}) == 1


def _train_log(path: Path, out: Path, extra: str = "", build: str = "abc") -> Path:
    path.write_text(
        f"# step2_train.py build {build}; --out {out} --seeds 0 1 2{extra}\n"
        "CHOSEN CONFIG L63_R200_text; the lowest held-out log-loss ...\n"
        "MEDIAN SEED 2; ...\n"
    )
    return path


def test_train_choice_reads_a_fit_of_every_configuration(tau_mod, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    m = tmp_path / "m"
    assert tau_mod.train_choice(_train_log(tmp_path / "a.log", m), m) == ("L63_R200_text", 2)
    for bad in (
        _train_log(tmp_path / "b.log", m, " --configs L63_R200_text"),
        _train_log(tmp_path / "c.log", tmp_path / "other"),
        _train_log(tmp_path / "d.log", m, build="abc-dirty"),
    ):
        with pytest.raises(SystemExit):
            tau_mod.train_choice(bad, m)


def _tau_log(path: Path, models: Path, stream: Path, v3: bool) -> Path:
    path.write_text(
        f"# step2_v2_tau.py build abc; --models {models} --config X --seeds 1 --stream "
        f"{stream} librispeech-test-clean.onpolicy{' --v3' if v3 else ''}\n"
        "TAU X_s1: tau 0.55; correct-committed ...\n"
    )
    return path


def test_chosen_tau_takes_only_the_asked_rule(tau_mod, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    models, stream = tmp_path / "m", tmp_path / "s"
    models.mkdir()
    (models / "manifest.json").write_text(json.dumps({"onpolicy": [{"dir": str(stream)}]}))
    v3_log = _tau_log(tmp_path / "v3.log", models, stream, True)
    v2_log = _tau_log(tmp_path / "v2.log", models, stream, False)
    got = tau_mod.chosen_tau(v3_log, models, "X", 1, v3=True)
    assert got == (0.55, stream, "librispeech-test-clean.onpolicy")
    assert tau_mod.chosen_tau(v2_log, models, "X", 1)[0] == 0.55
    with pytest.raises(SystemExit, match="counted under v3"):
        tau_mod.chosen_tau(v3_log, models, "X", 1)
    with pytest.raises(SystemExit, match="counted under v2"):
        tau_mod.chosen_tau(v2_log, models, "X", 1, v3=True)


def _lineage(tau_mod, tmp_path: Path, **header: Any) -> tuple[Path, Path]:  # type: ignore[no-untyped-def]
    """M'(0) (the base, two on-policy directories), S'(1) by its seed 1 and
    M'(1) fit on them; header overrides S'(1)'s relabel header."""
    from scripts.v3_pilot_plan import RULES

    m0, m1, s1 = tmp_path / "m0", tmp_path / "m1", tmp_path / "s1"
    for d in (m0 / "models", m1, s1):
        d.mkdir(parents=True)
    mf = m0 / "models" / "L15_R600_text_s1.txt"
    mf.write_text("tree")
    base = [{"dir": str(tmp_path / "d0")}, {"dir": str(tmp_path / "d1")}]
    (m0 / "manifest.json").write_text(json.dumps({"onpolicy": base}))
    (m1 / "manifest.json").write_text(json.dumps({"onpolicy": [*base, {"dir": str(s1)}]}))
    h = {
        "args": ["--models", str(m0), "--config", "L15_R600_text", "--seed", "1"],
        "config": "L15_R600_text",
        "seed": 1,
        "v2": False,
        "v3": True,
        "rule": dataclasses.asdict(RULES["v3"]),
        "snap": False,
        "build": "abc",
        "limit": 0,
        "train_log": None,
        "model_sha256": hashlib.sha256(mf.read_bytes()).hexdigest(),
    }
    h.update(header)
    (s1 / "librispeech-test-clean.onpolicy.jsonl").write_text(json.dumps({"header": h}) + "\n")
    return m0, m1


def test_lineage_v3_takes_a_clean_v3_relabel_by_m0(tau_mod, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    m0, m1 = _lineage(tau_mod, tmp_path)
    monkeypatch.setattr(tau_mod, "M0_V3_DIR", m0)
    monkeypatch.setattr(tau_mod, "M0_V3", (m0, "L15_R600_text", 1))
    assert tau_mod.lineage_v3(m0, 0) == []
    assert tau_mod.lineage_v3(m1, 1) == [tmp_path / "s1"]  # as recorded, not resolved
    with pytest.raises(SystemExit, match="is not M'\\(0\\)"):
        tau_mod.lineage_v3(m1, 0)
    with pytest.raises(SystemExit, match="not M\\(3\\)'s then"):
        tau_mod.lineage_v3(m1, 2)


@pytest.mark.parametrize(
    "header",
    [
        {"v2": True},
        {"v3": False},
        {"rule": {"lookback_s": 0.0, "prompt_before_start": False, "dedup_max_n": 0}},
        {"build": "abc-dirty"},
        {"limit": 5},
        {"seed": 0},
        {"config": "L63_R200_text"},
        {"snap": True},
        {"model_sha256": "0" * 64},
        {"train_log": "fit.log"},
    ],
)
def test_lineage_v3_refuses_any_other_relabel(tau_mod, tmp_path, monkeypatch, header) -> None:  # type: ignore[no-untyped-def]
    m0, m1 = _lineage(tau_mod, tmp_path, **header)
    monkeypatch.setattr(tau_mod, "M0_V3_DIR", m0)
    monkeypatch.setattr(tau_mod, "M0_V3", (m0, "L15_R600_text", 1))
    with pytest.raises(SystemExit):
        tau_mod.lineage_v3(m1, 1)


def _round2(tau_mod, tmp_path: Path, monkeypatch, order: str = "12", **header: Any):  # type: ignore[no-untyped-def]
    """M'(2): M'(1) (as _lineage) fit and chosen by its train log
    (L63_R200_text, median seed 2), S'(2) by that model, and M'(2) fit on
    M(3)'s directories then S'(1), S'(2) in ``order``."""
    from scripts.v3_pilot_plan import RULES

    m0, m1 = _lineage(tau_mod, tmp_path)
    monkeypatch.setattr(tau_mod, "M0_V3_DIR", m0)
    monkeypatch.setattr(tau_mod, "M0_V3", (m0, "L15_R600_text", 1))
    (m1 / "models").mkdir()
    mf = m1 / "models" / "L63_R200_text_s2.txt"
    mf.write_text("tree 1")
    fit = _train_log(tmp_path / "fit1.log", m1)
    s1, s2, m2 = tmp_path / "s1", tmp_path / "s2", tmp_path / "m2"
    s2.mkdir()
    m2.mkdir()
    h = {
        "args": ["--models", str(m1), "--config", "L63_R200_text", "--seed", "2"],
        "config": "L63_R200_text",
        "seed": 2,
        "v2": False,
        "v3": True,
        "rule": dataclasses.asdict(RULES["v3"]),
        "snap": False,
        "build": "abc",
        "limit": 0,
        "train_log": str(fit),
        "model_sha256": hashlib.sha256(mf.read_bytes()).hexdigest(),
    }
    h.update(header)
    (s2 / "librispeech-test-clean.onpolicy.jsonl").write_text(json.dumps({"header": h}) + "\n")
    base = json.loads((m0 / "manifest.json").read_text())["onpolicy"]
    v3s = [{"dir": str(s1)}, {"dir": str(s2)}]
    if order == "21":
        v3s.reverse()
    (m2 / "manifest.json").write_text(json.dumps({"onpolicy": [*base, *v3s]}))
    return m0, m1, m2


def test_lineage_v3_takes_two_rounds_each_by_its_fit_s_choice(
    tau_mod, tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    m0, m1, m2 = _round2(tau_mod, tmp_path, monkeypatch)
    assert tau_mod.lineage_v3(m2, 2) == [tmp_path / "s1", tmp_path / "s2"]
    assert [tau_mod.v3_round(m) for m in (m0, m1, m2)] == [0, 1, 2]


@pytest.mark.parametrize(
    ("order", "header"),
    [
        ("12", {"seed": 0}),  # not the fit's median seed
        ("12", {"config": "L15_R600_text"}),  # not the fit's chosen configuration
        ("12", {"train_log": None}),  # no train log for M'(1)
        ("21", {}),  # S'(2) before S'(1)
    ],
)
def test_lineage_v3_refuses_a_second_round_off_its_fit(  # type: ignore[no-untyped-def]
    tau_mod, tmp_path, monkeypatch, order, header
) -> None:
    _m0, _m1, m2 = _round2(tau_mod, tmp_path, monkeypatch, order, **header)
    with pytest.raises(SystemExit):
        tau_mod.lineage_v3(m2, 2)


def test_lineage_v3_refuses_a_fit_written_elsewhere(tau_mod, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    other = _train_log(tmp_path / "other.log", tmp_path / "elsewhere")
    _m0, _m1, m2 = _round2(tau_mod, tmp_path, monkeypatch, train_log=str(other))
    with pytest.raises(SystemExit, match="not a fit of every configuration"):
        tau_mod.lineage_v3(m2, 2)


def _stream(d: Path) -> None:
    """A two-file stream: "a" (one turn: an offer, a re-timed offer from a
    committed end of 0.5, a runaway offer) and "b"; one row per file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.step2_train import COLUMNS, LABEL

    def hyp(ce: float, issued: float, words: list[dict[str, Any]]) -> dict[str, Any]:
        return {"frozen": False, "committed_end_s": ce, "issued_s": issued, "words": words}

    turn = {
        "final_words": [_w("the", 0.0, 0.5), _w("cat", 0.5, 1.0)],
        "hyps": [
            hyp(0.0, 1.0, [_w("the", 0.0, 0.5), _w("cat", 0.5, 1.0)]),
            hyp(0.5, 1.5, [_w("cat", 0.45, 1.0)]),
            hyp(0.5, 2.0, [_w("la", 0.5 + 0.1 * i, 0.6 + 0.1 * i) for i in range(6)]),
        ],
    }
    pq.write_table(
        pa.Table.from_pylist([{"utt": "a", "turns": [turn]}, {"utt": "b", "turns": [turn]}]),
        d / "x.utterances.parquet",
    )
    row = {c: 0.0 for c in COLUMNS}
    row.update({"turn": 0, "hyp_index": 1, "word_index": 0, LABEL: 1, "text_hash": 7})
    pq.write_table(pa.Table.from_pylist([dict(row, utt="a"), dict(row, utt="b")]), d / "x.parquet")


def test_load_stream_keeps_the_stream_s_fresh_words_and_the_asked_guard(tau_mod, tmp_path) -> None:  # type: ignore[no-untyped-def]
    _stream(tmp_path)
    load = tau_mod.load_stream
    order, prep, rows = load(tmp_path, "x", {"a"})
    assert order == ["a"] and list(rows["utt"]) == ["a"]
    v2 = prep["a"][0]
    assert not v2.by_centre and v2.skipped == {3}
    assert [len(f) for _h, _i, _c, f, _u, _a in v2.hyps] == [2]  # "cat" starts before 0.5
    _o, prep, _r = load(tmp_path, "x", {"a"}, fresh_by_centre=False, count_v3=True)
    counted = prep["a"][0]  # tau'(1)'s count on S(3): fresh by start, eligible by centre
    assert counted.by_centre and [len(f) for *_x, f, _u, _a in counted.hyps] == [2]
    _o, prep, _r = load(tmp_path, "x", {"a"}, fresh_by_centre=True, count_v3=True)
    assert [len(f) for *_x, f, _u, _a in prep["a"][0].hyps] == [2, 1]  # a v3 stream's
    _o, prep, _r = load(tmp_path, "x", {"a"}, count_v3=True, guarded=False)
    unguarded = prep["a"][0]  # the unguarded sensitivity's
    assert unguarded.skipped == set() and [h for h, *_r in unguarded.hyps] == [1, 3]
    with pytest.raises(TypeError):
        load(tmp_path, "x", {"a"}, False, True)  # the switches are keyword-only
