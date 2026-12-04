"""The paper's five figures, rebuilt from raw logs by `make figures`.

Every plotted number is computed here from results/raw/, or by a named script
in src/scripts/ that this file imports; run ids are listed below, each with the
NOTES heading it belongs to. Nothing is typed in except the registered
PREDICTIONS (marked as such) and the probe's measured p_usable curve, which
lives in twl.policies with its citation.

    Fig 1  stage decomposition of TTFA, five sets, REACTIVE-NOPARTIAL
    Fig 2  the occupancy tax and its mechanism (THP fallback)
    Fig 3  the two overlap penalties on one axis
    Fig 4  p_usable(f) against window(f); f* predicted and measured
    Fig 5  pass 2k against NOPARTIAL, with pass 2 as the unconditional ablation

Style: vector PDF + PNG, Okabe-Ito colours, units on every axis, n on every bar.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from twl.policies import (
    BREAK_EVEN_P_USABLE,
    MULTI_STEP_GREEDY_P_USABLE,
    window_model_ms,
)
from twl.records import endpoint_after_final

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "results/raw/reactive"
SPOKEN = REPO / "results/raw/spoken_mqa"
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]

# Print sizes (Ali's decision 7 (a), NOTES "2026-12-03 -- DECISIONS on d7b91a4"). The
# paper's class (article, a4paper, 10pt, twocolumn) has 221 pt columns and a 452 pt
# text width (LaTeX's classes.dtx; main.tex types both into the compile log). Each
# figure is drawn at the width it prints, so its 7-8 pt text prints at that size.
COLUMN_IN = 221 / 72.27
TEXT_IN = 452 / 72.27
plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
    }
)


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def boot(v: list[float], reps: int = 4000, seed: int = 0) -> tuple[float, float]:
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    m = sorted(statistics.median([v[rng.randrange(len(v))] for _ in v]) for _ in range(reps))
    return m[int(0.025 * reps)], m[int(0.975 * reps) - 1]


def turns_of(run: str) -> list[dict]:
    return [
        json.loads(x)
        for x in (RAW / run / "turns.jsonl").read_text().splitlines()
        if x.strip() and '"turn_record"' in x
    ]


def scored(turns: list[dict]) -> list[dict]:
    """Valid, not split, not endpoint_after_final (the standing exclusions)."""
    return [
        t
        for t in turns
        if t.get("valid")
        and "vad_split" not in (t.get("invalid_reason") or "")
        and not endpoint_after_final(t.get("stages_ms") or {})
    ]


def mean_ci(v: list[float], reps: int = 4000, seed: int = 0) -> tuple[float, float, float, int]:
    """Mean with a percentile bootstrap CI: for dWER, whose median is 0 by
    construction (most items transcribe identically) and would hide the rest."""
    if len(v) < 2:
        return (float("nan"), float("nan"), float("nan"), len(v))
    rng = random.Random(seed)
    ms = sorted(statistics.fmean(v[rng.randrange(len(v))] for _ in v) for _ in range(reps))
    return statistics.fmean(v), ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1], len(v)


PRINT_ONLY = False  # --print-only: report the plotted values, write no file


def clipped(fig: Any) -> list[str]:
    """The panels, figure-level texts and figure legends drawn even partly outside the figure: a
    title, label or tick label the canvas cuts off (round 143 found Fig. 2's panel (c)
    title cut). A panel's tight box counts only what is drawn, so ticks outside the
    axis limits, which matplotlib keeps but does not draw, do not count."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox

    def out_of(e: Any) -> bool:
        return (
            e.x0 < box.x0 - 0.5 or e.y0 < box.y0 - 0.5 or e.x1 > box.x1 + 0.5 or e.y1 > box.y1 + 0.5
        )

    cut = []
    for k, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        # A panel's tight box trims an axis label to the panel's length; each axis's
        # own box keeps the whole label (a y label taller than the panel).
        boxes = [ax.get_tightbbox(renderer)]
        if ax.axison:  # an axis turned off draws no label or tick, though it has a box
            boxes += [ax.xaxis.get_tightbbox(renderer), ax.yaxis.get_tightbbox(renderer)]
        if any(b is not None and out_of(b) for b in boxes):
            cut.append(f"panel {k} ({ax.get_title()!r})")
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip() and out_of(t.get_window_extent(renderer)):
            cut.append(repr(t.get_text()))
    for lg in fig.legends:  # fig.legend(): in neither fig.axes nor fig.texts (round 144)
        if lg.get_visible() and out_of(lg.get_window_extent(renderer)):
            cut.append("figure legend")
    return cut


def save(fig: Any, out: Path, name: str) -> None:
    cut = clipped(fig)
    if cut:
        raise RuntimeError(f"{name}: text outside the figure: {', '.join(cut)}")
    if PRINT_ONLY:
        plt.close(fig)
        return
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"  wrote {name}.pdf/.png")


# ---------------------------------------------------------------- Fig 1 ----
# REACTIVE-NOPARTIAL. Four sets from pass 1n (NOTES "PRE-REGISTRATION
# 2026-10-01e -- pass 1n"); the fifth, the 20 longest multi_step items, from the
# P5 rerun's NOPARTIAL arm (NOTES "P5 SCORED AND FAILED"), since no NOPARTIAL
# run exists on the selection set.
FIG1_SETS = {
    "dev (16)": (
        "reactive-20261002-103129-d917b8",
        "reactive-20261002-111217-ca59d8",
        "reactive-20261002-115311-72786f",
    ),
    "short_digit (20)": (
        "reactive-20261002-103332-b34440",
        "reactive-20261002-111420-86da6c",
        "reactive-20261002-115514-ed6f32",
    ),
    "long_digit (20)": (
        "reactive-20261002-103659-426fbe",
        "reactive-20261002-111804-8a8ad0",
        "reactive-20261002-115855-7562bf",
    ),
    "multi_step (80)": (
        "reactive-20261002-104047-106290",
        "reactive-20261002-112138-a6c31a",
        "reactive-20261002-120244-4be4d4",
    ),
    "20 longest (20)": ("reactive-20261006-110228-2e8de2",),
}
STAGES = (
    ("VAD settle", "speech_end_est", "vad_user_stopped"),
    ("STT final", "vad_user_stopped", "stt_final"),
    ("LLM first token", "stt_final", "llm_first_token"),
    ("TTS first chunk", "llm_first_token", "tts_first_audio"),
    ("audio out", "tts_first_audio", "audio_out_first"),
)


# The sets as the paper names them; the keys stay as the claim registry quotes them.
FIG1_DISPLAY = {
    "dev (16)": "dev.\n(16)",
    "short_digit (20)": "short\ndigit (20)",
    "long_digit (20)": "long\ndigit (20)",
    "multi_step (80)": "multi-\nstep (80)",
    "20 longest (20)": "20\nlongest",
}


def fig1_stats(ts: list[dict]) -> tuple[float, list[float]]:
    """The median TTFA of the turns, and the median of each stage over the turns that
    carry both its stamps."""
    stage_meds = []
    for _lab, a, b in STAGES:
        v = [
            t["stages_ms"][b] - t["stages_ms"][a]
            for t in ts
            if a in t["stages_ms"] and b in t["stages_ms"]
        ]
        stage_meds.append(statistics.median(v) if v else 0.0)
    ttfa = [
        t["stages_ms"]["audio_out_first"] - t["stages_ms"]["speech_end_est"]
        for t in ts
        if has_ttfa(t)
    ]
    return statistics.median(ttfa), stage_meds


FIG1_BOOT = 4000  # p1_score's BOOT, seed 0


def has_ttfa(t: dict) -> bool:
    return "audio_out_first" in t["stages_ms"] and "speech_end_est" in t["stages_ms"]


def fig1_item_ci(ts: list[dict]) -> tuple[list[tuple[float, float]], int]:
    """95% percentile-bootstrap intervals over items for the median TTFA and for the STT
    final's and the LLM first token's shares (%) of the stage-median sum, with the
    number of items. An item is a turn index, resampled whole with all its reps: the
    runs of a set play the same files and split them alike, so a turn index is the
    same file in every rep (p1_score's item_files locates and checks most indices;
    thesis_figures.py prints a check of the multi-step set's)."""
    items: dict[int, list[dict]] = defaultdict(list)
    for t in ts:
        items[int(t["turn"])].append(t)
    groups = list(items.values())
    rng = random.Random(0)
    draws = []
    for _ in range(FIG1_BOOT):
        pool = [t for _ in groups for t in groups[rng.randrange(len(groups))]]
        ttfa, meds = fig1_stats(pool)
        draws.append((ttfa, meds[1] / sum(meds) * 100, meds[2] / sum(meds) * 100))
    cis = []
    for k in range(3):
        d = sorted(x[k] for x in draws)
        cis.append((d[int(0.025 * FIG1_BOOT)], d[int(0.975 * FIG1_BOOT) - 1]))
    return cis, len(groups)


def fig1(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.85))
    labels, bottoms = [], None
    rows = []
    for name, runs in FIG1_SETS.items():
        ts = [t for r in runs for t in scored(turns_of(r))]
        ttfa, stage_meds = fig1_stats(ts)
        speech = statistics.median(
            t["stages_ms"]["speech_end_est"] for t in ts if "speech_end_est" in t["stages_ms"]
        )
        rows.append((name, stage_meds, ttfa, len(ts), speech / 1000))
        (t_lo, t_hi), (s_lo, s_hi), (l_lo, l_hi) = (cis := fig1_item_ci(ts))[0]
        with_ttfa = [t for t in ts if has_ttfa(t)]
        print(
            f"  Fig1 {name}: TTFA median {ttfa:.0f} ms [{t_lo:.0f}, {t_hi:.0f}] over "
            f"{len(with_ttfa)} turns on {len({t['turn'] for t in with_ttfa})} items, STT final "
            f"{stage_meds[1]:.0f} ms = {stage_meds[1] / sum(stage_meds) * 100:.1f}% "
            f"[{s_lo:.1f}, {s_hi:.1f}] of the stage sum, LLM first token {stage_meds[2]:.0f} "
            f"ms = {stage_meds[2] / sum(stage_meds) * 100:.1f}% [{l_lo:.1f}, {l_hi:.1f}], "
            f"n={len(ts)} turns on {cis[1]} items, {len(runs)} runs (95% CI: bootstrap over items)"
        )
    x = range(len(rows))
    bottoms = [0.0] * len(rows)
    for k, (lab, _a, _b) in enumerate(STAGES):
        vals = [r[1][k] for r in rows]
        ax.bar(x, vals, bottom=bottoms, color=OKABE[k], label=lab, width=0.62)
        bottoms = [b + v for b, v in zip(bottoms, vals, strict=True)]
    for i, r in enumerate(rows):
        stt_share = r[1][1] / sum(r[1]) * 100
        # offset in points, not data units: the gap holds at any figure height
        ax.annotate(
            f"{r[2]:.0f}\n{stt_share:.0f}%\nn={r[3]}",
            (i, bottoms[i]),
            xytext=(0, 1.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
            linespacing=1.0,
        )
        # The median of speech_end_est: the speech length the voice-activity detector
        # measured, shorter than the files, which carry leading and trailing silence.
        labels.append(f"{FIG1_DISPLAY[r[0]]}\n{r[4]:.1f} s")
    ax.set_xticks(list(x), labels, fontsize=7, linespacing=1.0)
    ax.set_xlabel("set (items) and its median VAD speech length")
    ax.set_ylabel("median (ms)")  # the caption says what: stage times after speech
    ax.set_ylim(0, max(bottoms) * 1.6)  # room for the three-line labels
    ax.legend(
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        frameon=False,
        handlelength=1.0,
        columnspacing=0.8,
        borderaxespad=0.1,
    )
    fig.tight_layout(pad=0.3)
    save(fig, out, "paper_fig1_stage_decomposition")


# ---------------------------------------------------------------- Fig 2 ----
# The six per-condition runs of stt-attribution-20260916-115211-5d30c2 (NOTES
# "2026-09-16 -- The sub-mechanism: THP fallback, not reclaim").
FIG2_CONDITIONS = (
    ("B: recognizer alone", "reactive-20260916-115218-058b62"),
    ("C': inert ballast", "reactive-20260916-120043-ace562"),
    ("C''b: llama, no CUDA", "reactive-20260916-120813-52c75a"),
    ("C: llama idle", "reactive-20260916-115628-2f3a6e"),
    ("C''a: CUDA ctx, ngl 0", "reactive-20260916-120420-ba6fc4"),
    ("D: full pipeline", "reactive-20260916-121140-74e10a"),
)


# The conditions as the paper names them; the labels above stay as the registry quotes them.
# Short: the figure prints one column wide (Ali's decision 1 (e), NOTES
# "2026-12-04 -- DECISIONS on 6259b4c (Ali)").
FIG2_DISPLAY = {
    "B: recognizer alone": "recognizer alone",
    "C': inert ballast": "inert ballast",
    "C''b: llama, no CUDA": "LLM server, no CUDA",
    "C: llama idle": "LLM server idle",
    "C''a: CUDA ctx, ngl 0": "LLM server, 0 GPU layers",
    "D: full pipeline": "full pipeline",
}


def fig2(out: Path) -> None:
    rows = []
    for label, run in FIG2_CONDITIONS:
        ts = [t for t in turns_of(run) if t.get("valid")]
        stt = [
            t["stages_ms"]["stt_final"] - t["stages_ms"]["vad_user_stopped"]
            for t in ts
            if "stt_final" in t["stages_ms"] and "vad_user_stopped" in t["stages_ms"]
        ]
        fb = [float((t.get("vmstat_delta") or {}).get("thp_fault_fallback", 0)) for t in ts]
        huge = [
            float(t.get("anon_huge_after_mb", -1))
            for t in ts
            if t.get("anon_huge_after_mb", -1) >= 0
        ]
        rows.append(
            (
                label,
                statistics.median(stt),
                boot(stt),
                statistics.median(fb),
                statistics.median(huge),
                len(stt),
            )
        )
        r = rows[-1]
        print(
            f"  Fig2 {label}: STT final {r[1]:.0f} ms [{r[2][0]:.0f}, {r[2][1]:.0f}] n={r[5]}; "
            f"thp_fault_fallback {r[3]:.0f}/decode; AnonHugePages {r[4]:.0f} MB; run {run}"
        )
    fig, axes = plt.subplots(
        1, 3, figsize=(COLUMN_IN, 1.5), sharey=True, gridspec_kw={"width_ratios": [1.3, 1, 1.1]}
    )
    y = list(range(len(rows)))[::-1]  # the recognizer alone on top
    colors = [OKABE[2]] + [OKABE[5]] * (len(rows) - 1)
    # Points with intervals, not bars: the axis does not start at zero, so a bar's
    # length would not encode the median (round 142).
    for yy, r, c in zip(y, rows, colors, strict=True):
        axes[0].errorbar(
            r[1],
            yy,
            xerr=[[r[1] - r[2][0]], [r[2][1] - r[1]]],
            fmt="o",
            ms=3,
            color=c,
            elinewidth=0.8,
            capsize=1.5,
        )
    lo, hi = min(r[2][0] for r in rows), max(r[2][1] for r in rows)
    pad = 0.1 * (hi - lo)
    axes[0].set_xlim(lo - pad, hi + pad)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    axes[0].set_xticks([1500, 2000])
    ns = {r[5] for r in rows}
    # n once in the title when every condition has the same; otherwise beside each point
    n_title = f"; n={ns.pop()}" if len(ns) == 1 else ""
    axes[0].set_title(f"(a) final decode\n(median, ms{n_title})", fontsize=6)
    if not n_title:
        for yy, r in zip(y, rows, strict=True):
            axes[0].text(r[2][1], yy, f" n={r[5]}", ha="left", va="center", fontsize=5.5)
    axes[1].barh(y, [r[4] for r in rows], color=colors, height=0.7)
    axes[1].set_xticks([0, 200])
    axes[1].set_title("(b) huge pages\nheld (MB)", fontsize=6)
    axes[2].barh(y, [r[3] for r in rows], color=colors, height=0.7)
    axes[2].set_xticks([0, 200])
    axes[2].set_title("(c) fallbacks\nper decode", fontsize=6)
    axes[0].set_yticks(y, [FIG2_DISPLAY[r[0]] for r in rows], fontsize=6)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=6.5, pad=1.5)
    fig.tight_layout(pad=0.2, w_pad=0.7)
    save(fig, out, "paper_fig2_occupancy_tax")


# ---------------------------------------------------------------- Fig 3 ----
def fig3(out: Path) -> None:
    op = _script("overlap_penalties")
    import csv

    with open(REPO / "results/raw/audio/sixteen/manifest.csv", encoding="utf-8") as fh:
        refs = [r["transcript"] for r in csv.DictReader(fh)]
    th = op.thinker(RAW, op.POLICY_RUNS, refs)
    can = op.per_item_ttfa(RAW, op.CANONICAL_DEV, refs)
    nop = op.per_item_ttfa(RAW, op.NOPARTIAL_DEV, refs)
    interv = [can[i] - nop[i] for i in sorted(set(can) & set(nop))]
    bars = [
        (
            "thinker: draft\nfinished before\nthe endpoint",
            statistics.median(th["finished"]),
            boot(th["finished"]),
            len(th["finished"]),
            "TTFA",
            OKABE[1],
        ),
        (
            "thinker: draft\nstill running at\nthe endpoint",
            statistics.median(th["still running"]),
            boot(th["still running"]),
            len(th["still running"]),
            "TTFA",
            OKABE[4],
        ),
        (
            "listener: ungated\npartial decodes\n(development)",
            statistics.median(interv),
            boot(interv),
            len(interv),
            "TTFA",
            OKABE[5],
        ),
    ]
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.7))
    x = list(range(len(bars)))
    ax.bar(
        x,
        [b_[1] for b_ in bars],
        yerr=[[b_[1] - b_[2][0] for b_ in bars], [b_[2][1] - b_[1] for b_ in bars]],
        color=[b_[5] for b_ in bars],
        capsize=3,
    )
    ax.axhline(0, color="black", lw=0.6)
    for i, b_ in enumerate(bars):
        ax.text(
            i,
            b_[2][1] + 15,
            f"{b_[1]:+.0f} ms\nn={b_[3]}",
            ha="center",
            fontsize=7,
            linespacing=1.0,
        )
    ax.set_xticks(x, [b_[0] for b_ in bars], fontsize=7, linespacing=1.0)
    ax.set_ylabel("added TTFA (ms, 95% CI)")
    ax.set_ylim(min(0, min(b_[2][0] for b_ in bars)) - 50, max(b_[2][1] for b_ in bars) * 1.35)
    fig.tight_layout(pad=0.3)
    save(fig, out, "paper_fig3_overlap_penalties")


# ---------------------------------------------------------------- Fig 4 ----
# Pass 8 (NOTES "PASS 8 (f*) ..." and its CORRECTION): reactive_mqa.yaml, two reps.
FIG4_RUNS = ("reactive-20261009-105401-6ac01d", "reactive-20261009-112837-d4ef5e")
FSTAR_PREDICTED = 0.858  # REGISTERED 2026-09-22d, a prediction, not a measurement


def fig4(out: Path) -> None:
    fs = _script("fstar_score")
    pts: list[tuple[float, float]] = []
    for run in FIG4_RUNS:
        lines = [
            json.loads(x) for x in (RAW / run / "turns.jsonl").read_text().splitlines() if x.strip()
        ]
        good = fs.scored_turns(lines)
        for p in (r for r in lines if r["kind"] == "partial_record" and r["turn"] in good):
            d = good[p["turn"]]["stages_ms"].get("speech_end_est")
            if not d or p.get("decode_done_ms", -1) < 0 or p.get("issued_ms", -1) < 0:
                continue
            lead = p["offset_s"] * 1000 - p["issued_ms"]
            pts.append((p["offset_s"] * 1000 / (d + lead), d - p["decode_done_ms"]))
    measured = []
    for run_f in ("buffer",):
        per: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for run in FIG4_RUNS:
            res, _ = fs.fstar_of_run(RAW / run, run_f, False)
            for u, v in res.items():
                per[u].append(v)
        items = [
            (statistics.median(x[0] for x in v), statistics.median(x[1] for x in v))
            for v in per.values()
        ]
        ds = sorted(d for _, d in items)
        q1, q3 = ds[len(ds) // 4], ds[(3 * len(ds)) // 4]
        measured = [f for f, d in items if q1 <= d <= q3]
    m = statistics.median(measured)
    mlo, mhi = boot(measured)
    bins: dict[float, list[float]] = defaultdict(list)
    for f, w in pts:
        if 0 <= f <= 1.05:
            bins[round(f * 20) / 20].append(w)
    bx = sorted(k for k, v in bins.items() if len(v) >= 5)
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.1))
    ax2 = ax.twinx()
    fx = [p[0] for p in MULTI_STEP_GREEDY_P_USABLE]
    fy = [p[1] for p in MULTI_STEP_GREEDY_P_USABLE]
    ax.plot(fx, fy, "o-", color=OKABE[4], label=r"$p_{\mathrm{usable}}$ (offline probe)")
    ax.axhline(BREAK_EVEN_P_USABLE, color=OKABE[4], ls=":", lw=1)
    ax.text(
        0.20,
        BREAK_EVEN_P_USABLE + 0.005,
        f"break-even {BREAK_EVEN_P_USABLE:.3f}",
        color=OKABE[4],
        fontsize=7,
    )
    grid = [i / 100 for i in range(20, 101)]
    ax2.plot(
        grid,
        [window_model_ms(f, 15.4) for f in grid],
        color=OKABE[5],
        lw=1.2,
        label="window, model (D=15.4 s)",
    )
    ax2.plot(
        bx,
        [statistics.median(bins[k]) for k in bx],
        "s",
        color=OKABE[5],
        ms=3,
        label=f"window, measured (n={len(pts)})",
    )
    ax2.axhline(590, color=OKABE[5], ls=":", lw=1)
    ax2.text(0.20, 480, "590 ms: one 10-token draft", color=OKABE[5], fontsize=7, va="top")
    ax.axvline(
        FSTAR_PREDICTED, color="black", ls="--", lw=1, label=f"f* predicted {FSTAR_PREDICTED}"
    )
    ax.axvspan(mlo, mhi, color="grey", alpha=0.5)
    ax.axvline(m, color="black", lw=1, label=f"f* measured {m:.3f}")
    ax.set_xlim(0.18, 1.0)  # the first measured bin, f 0.20, sits off the spine
    ax2.set_ylim(-1500, 11000)
    ax.set_xlabel("fraction f of the utterance heard")
    ax.set_ylabel(r"$p_{\mathrm{usable}}$", color=OKABE[4])
    ax2.set_ylabel("window (ms)", color=OKABE[5])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    # Below the axes: inside, it covers the measured points or the f* lines.
    fig.legend(
        h1[:1] + h2 + h1[1:],
        l1[:1] + l2 + l1[1:],
        loc="lower center",
        ncol=2,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.0,
        borderaxespad=0.2,
    )
    ax.set_ylim(0, 0.30)
    fig.tight_layout(pad=0.3, rect=(0, 0.2, 1, 1))
    save(fig, out, "paper_fig4_usable_vs_window")


# ---------------------------------------------------------------- Fig 5 ----
# Pass 2k (NOTES "PASS 2k: P3 HOLDS" and its CORRECTION) and pass 2 (NOTES
# "PASS 2 SCORED"), each against its own NOPARTIAL.
P2K = {
    "multi_step": (
        (
            "reactive-20261008-103300-abd218",
            "reactive-20261008-121644-d2b5ad",
            "reactive-20261008-125425-f94b44",
        ),
        (
            "reactive-20261008-110545-1f7989",
            "reactive-20261008-114351-9ae173",
            "reactive-20261008-132718-54285c",
        ),
    ),
    "dev": (
        (
            "reactive-20261008-113854-585574",
            "reactive-20261008-125153-9aab0d",
            "reactive-20261008-140024-eda306",
        ),
        (
            "reactive-20261008-114121-6c121f",
            "reactive-20261008-124928-58fcc2",
            "reactive-20261008-140252-12b836",
        ),
    ),
}
P2 = {
    "multi_step": (
        (
            "reactive-20261005-145416-dac216",
            "reactive-20261005-153526-e45863",
            "reactive-20261005-161631-1f1168",
        ),
        FIG1_SETS["multi_step (80)"],
    ),
    "dev": (
        (
            "reactive-20261005-144439-089fb9",
            "reactive-20261005-152547-ac8aac",
            "reactive-20261005-160652-523169",
        ),
        FIG1_SETS["dev (16)"],
    ),
}
SET_DIRS = {
    "multi_step": SPOKEN / "multi_step_reasoning-seed20260922",
    "dev": REPO / "results/raw/audio/sixteen",
}


# The two passes as the paper names them. Every panel is treatment minus its own
# baseline without partial decodes: negative is faster, more accurate or cheaper.
FIG5_DISPLAY = {"pass 2k": "gated, orphan frozen", "pass 2": "ungated, not frozen"}


def fig5(out: Path) -> None:
    p2k, p2 = _script("p2k_score"), _script("pass2_score")
    res: dict[str, dict[str, dict[str, tuple[float, float, float, int]]]] = {
        "pass 2k": {},
        "pass 2": {},
    }
    for s, (stop, nop) in P2K.items():
        refs = p2k.references(SET_DIRS[s])
        med = p2k.item_medians([p2k.read_run(RAW / r, refs) for r in stop + nop])
        out_s = {}
        for key, sign, name in (("ttfa", -1, "ttfa"), ("wer", -1, "wer"), ("j_raw", -1, "j")):
            b_, lo, hi, n, d = p2k.paired(med, key, sign)
            out_s[name] = mean_ci(d) if name == "wer" else (b_, lo, hi, n)
        res["pass 2k"][s] = out_s
    for s, (test, base) in P2.items():
        bm, _ = p2.arm_items([RAW / r for r in base], SET_DIRS[s])
        tm, _ = p2.arm_items([RAW / r for r in test], SET_DIRS[s])
        common = sorted(set(bm) & set(tm))
        out_s = {}
        for key, sign, name in (("ttfa_ms", -1, "ttfa"), ("wer", -1, "wer"), ("energy_j", -1, "j")):
            d = [sign * (bm[u][key] - tm[u][key]) for u in common if key in bm[u] and key in tm[u]]
            lo, hi = boot(d)
            out_s[name] = mean_ci(d) if name == "wer" else (statistics.median(d), lo, hi, len(d))
        res["pass 2"][s] = out_s
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_IN, 1.55))
    titles = {
        "ttfa": "(a) TTFA (ms, median)",
        "wer": "(b) word-error rate (mean)",
        "j": "(c) energy per turn (J, raw)",
    }
    for ax, metric in zip(axes, ("ttfa", "wer", "j"), strict=True):
        xs, labels = [], []
        ns: dict[str, list[int]] = defaultdict(list)
        for k, (passname, color) in enumerate((("pass 2k", OKABE[2]), ("pass 2", OKABE[6]))):
            shown = FIG5_DISPLAY[passname]
            for j, s in enumerate(("multi_step", "dev")):
                b_, lo, hi, n = res[passname][s][metric]
                xpos = j * 2.6 + k
                ax.bar(
                    xpos,
                    b_,
                    yerr=[[b_ - lo], [hi - b_]],
                    color=color,
                    capsize=3,
                    label=shown if j == 0 else None,
                )
                ns[s].append(n)
                xs.append(xpos)
                labels.append(s)
        ax.axhline(0, color="black", lw=0.6)
        if metric == "ttfa":
            ax.axhline(-300, color="grey", ls=":", lw=1)
            ax.text(
                3.7,
                -320,
                "registered bar",
                fontsize=7,
                color="grey",
                ha="right",
                va="top",
            )
        ax.set_xticks(
            [0.5, 3.1],
            [
                f"{name}\nn={', '.join(str(v) for v in ns[s])}"
                for name, s in (("multi-step", "multi_step"), ("development", "dev"))
            ],
            fontsize=7,
            linespacing=1.0,
        )
        ax.set_title(titles[metric])
        ax.margins(y=0.08)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, handlelength=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.9))
    save(fig, out, "paper_fig5_pass2k")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/figures")
    ap.add_argument("--only", default="", help="comma-separated figure numbers")
    ap.add_argument("--print-only", action="store_true", help="report values, write no file")
    a = ap.parse_args()
    global PRINT_ONLY
    PRINT_ONLY = a.print_only
    a.out_dir.mkdir(parents=True, exist_ok=True)
    figs = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}
    for k in a.only.split(",") if a.only else figs:
        print(f"Fig {k}")
        figs[k](a.out_dir)
    _ = Counter


if __name__ == "__main__":
    main()
