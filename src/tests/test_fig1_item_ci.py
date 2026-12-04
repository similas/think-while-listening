"""Fig 1's statistics and its item bootstrap (paper_figures.fig1_stats, fig1_item_ci),
and the thesis figure's item check (thesis_figures.item_check), on made-up turns."""

from __future__ import annotations

import importlib.util
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pf = _load("paper_figures")
STAMPS = (
    "speech_end_est",
    "vad_user_stopped",
    "stt_final",
    "llm_first_token",
    "tts_first_audio",
    "audio_out_first",
)


def _turn(turn: int, stt_ms: float, drop: tuple[str, ...] = ()) -> dict:
    # stages: VAD 800, STT stt_ms, LLM 200, TTS 600, audio out 0
    at, marks = 10_000.0, {}
    for name, step in zip(STAMPS, (0.0, 800.0, stt_ms, 200.0, 600.0, 0.0), strict=True):
        at += step
        marks[name] = at
    for k in drop:
        marks.pop(k)
    return {
        "turn": turn,
        "stages_ms": marks,
        "stt_audio_s": 9.0 + turn,
        "transcript": f"item {turn}",
    }


def _set(items: int = 12, reps: int = 3) -> list[dict]:
    return [_turn(i, 2000.0 + 100.0 * i) for _ in range(reps) for i in range(1, items + 1)]


def test_fig1_stats_takes_each_stage_over_the_turns_that_carry_it() -> None:
    ts = [*_set(), _turn(99, 9000.0, drop=("speech_end_est",))]
    ttfa, meds = pf.fig1_stats(ts)
    # the turn without speech_end_est adds to the STT stage, not to the TTFA or VAD
    assert meds[0] == 800.0
    assert meds[2] == 200.0 and meds[3] == 600.0 and meds[4] == 0.0
    assert ttfa == statistics.median([800 + 2000 + 100 * i + 800 for i in range(1, 13)] * 3)


def test_the_item_bootstrap_counts_items_and_brackets_its_point() -> None:
    ts = _set()
    (t_ci, s_ci, _l_ci), items = pf.fig1_item_ci(ts)
    assert items == 12
    ttfa, meds = pf.fig1_stats(ts)
    share = meds[1] / sum(meds) * 100
    assert t_ci[0] <= ttfa <= t_ci[1] and t_ci[0] < t_ci[1]
    assert s_ci[0] <= share <= s_ci[1]
    assert pf.fig1_item_ci(ts) == pf.fig1_item_ci(ts)  # seeded


def test_each_resample_takes_items_whole(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # an item enters a resample with all its reps: every index appears a multiple of 3 times
    real, whole = pf.fig1_stats, []

    def spy(pool: list[dict]) -> tuple[float, list[float]]:
        counts = Counter(t["turn"] for t in pool)
        whole.append(all(c % 3 == 0 for c in counts.values()) and sum(counts.values()) == 36)
        return real(pool)

    monkeypatch.setattr(pf, "fig1_stats", spy)
    monkeypatch.setattr(pf, "FIG1_BOOT", 200)
    pf.fig1_item_ci(_set())
    assert len(whole) == 200 and all(whole)


def test_the_item_check_reads_each_index_across_reps() -> None:
    tf = _load("thesis_figures")
    ts = _set(items=4)
    assert tf.item_check(ts, 3) == (
        "4 turn indices, 4 scored in all 3 reps; decoded audio length differs across "
        "reps by at most 0.00 s; transcripts identical across reps in 4 of 4"
    )
    ts[0] = dict(ts[0], transcript="something else", stt_audio_s=ts[0]["stt_audio_s"] + 0.5)
    assert tf.item_check(ts[1:] + ts[:1], 3).endswith(
        "at most 0.50 s; transcripts identical across reps in 3 of 4"
    )


def test_no_share_a_macro_rounds_ends_in_a_half() -> None:
    # The paper's whole-percent share macros (\SttShareDev, \SttShareShort,
    # \SttShareLong, \SttShareMulti, \LlmShareMulti) round Fig 1's one-decimal print
    # (paper_results.py FORMATTED). A print ending in .5 could round the other way
    # from the full value; this fails so the print gets another decimal first.
    text = (SCRIPTS.parents[1] / "results" / "RESULTS.md").read_text(encoding="utf-8")
    line = {x.split(":")[0]: x for x in text.splitlines() if x.startswith("Fig1 ")}
    rounded = [
        re.search(r"STT final \d+ ms = ([0-9.]+)%", line[f"Fig1 {name}"]).group(1)  # type: ignore[union-attr]
        for name in ("dev (16)", "short_digit (20)", "long_digit (20)", "multi_step (80)")
    ]
    rounded.append(
        re.search(r"LLM first token \d+ ms = ([0-9.]+)%", line["Fig1 multi_step (80)"]).group(1)  # type: ignore[union-attr]
    )
    assert len(rounded) == 5
    assert not [v for v in rounded if v.endswith(".5")]
