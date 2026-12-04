"""The thesis's own figures, those the paper does not draw (`make figures`).

Chapter 1's: one median turn of the multi-step set, after the user stops. Each
segment is the median of one stage over the scored turns of paper Fig. 1's
multi-step bar (the same three pass 1n runs, the same exclusions, the same stages),
so the segments are paper Fig. 1's multi-step bar laid on its side. The last stage,
handing the first audio to the speaker, has a median under 5 ms and is not drawn;
its value is printed with the others. Every value drawn is printed below. Chapter
1's prose takes its numbers from macros, not from this figure.

Chapter 2's: three schematics (the cascade and its TTFA, huge pages beside a
co-resident process, a speculative decode that fits or overruns), which draw no
measured quantity, and a worked example of local agreement from one real turn, whose
every value is printed and written to thesis/generated/ch2_example.tex for the prose.

The thesis prints at a text width of 6.5 in (letter, 1 in margins), so the figures
are drawn 6.5 in wide with 9 pt text and print at that size.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
THESIS_TEXT_IN = 6.5


def _paper_figures():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("paper_figures", SCRIPTS / "paper_figures.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pf = _paper_figures()
plt = pf.plt

# Each stage in plain words, for a reader who has not met the terms (Chapter 2 does).
PLAIN = {
    "VAD settle": "making sure the\nuser has stopped",
    "STT final": "transcribing the whole utterance",
    "LLM first token": "the reply's\nfirst word",
    "TTS first chunk": "synthesizing the\nfirst piece of speech",
    "audio out": "to the speaker",
}
# Where each label goes: below the bar, inside it, or above it.
PLACE = {"VAD settle": "below", "STT final": "inside", "LLM first token": "above"}
SHOWN_SPEECH_S = 2.0  # the part of the user's speech drawn, before the end of speech


def item_check(ts: list[dict], reps: int) -> str:
    """The check behind paper_figures' item bootstrap for this set: a turn index is
    the same file in every rep, read from what each rep recorded for it (the audio
    length the recognizer decoded and the transcript)."""
    by: dict[int, list[dict]] = {}
    for t in ts:
        by.setdefault(int(t["turn"]), []).append(t)
    full = sum(len(v) == reps for v in by.values())
    spread = max(
        max(t["stt_audio_s"] for t in v) - min(t["stt_audio_s"] for t in v) for v in by.values()
    )
    same = sum(len({t["transcript"].strip().lower() for t in v}) == 1 for v in by.values())
    return (
        f"{len(by)} turn indices, {full} scored in all {reps} reps; decoded audio length "
        f"differs across reps by at most {spread:.2f} s; transcripts identical across reps "
        f"in {same} of {len(by)}"
    )


def ch1_one_turn(out: Path) -> None:
    runs = pf.FIG1_SETS["multi_step (80)"]
    ts = [t for r in runs for t in pf.scored(pf.turns_of(r))]
    ttfa, meds_ms = pf.fig1_stats(ts)
    meds = [m / 1000 for m in meds_ms]
    speech = (
        statistics.median(
            t["stages_ms"]["speech_end_est"] for t in ts if "speech_end_est" in t["stages_ms"]
        )
        / 1000
    )
    print(
        f"  Ch1 multi_step: speech {speech:.1f} s; "
        + ", ".join(
            f"{lab} {m * 1000:.0f} ms" for (lab, _a, _b), m in zip(pf.STAGES, meds, strict=True)
        )
        + f"; stage sum {sum(meds) * 1000:.0f} ms; TTFA median {ttfa:.0f} ms; "
        f"n={len(ts)} turns, {len(runs)} runs"
    )
    print(f"  Ch1 items: {item_check(ts, len(runs))}")
    with plt.rc_context({"font.size": 9, "xtick.labelsize": 8.5, "axes.labelsize": 9}):
        fig, ax = plt.subplots(figsize=(THESIS_TEXT_IN, 1.9))
        ax.barh(0, SHOWN_SPEECH_S, left=-SHOWN_SPEECH_S, height=0.5, color="#BBBBBB")
        ax.text(
            -SHOWN_SPEECH_S / 2,
            0,
            "the user speaks",
            ha="center",
            va="center",
            fontsize=8.5,
        )
        ax.text(
            -SHOWN_SPEECH_S / 2,
            -0.55,
            f"median {speech:.1f} s in all;\nthe last {SHOWN_SPEECH_S:.0f} s shown",
            ha="center",
            va="top",
            fontsize=8.5,
        )
        x = 0.0
        for k, ((lab, _a, _b), m) in enumerate(zip(pf.STAGES, meds, strict=True)):
            if m < 0.005:
                continue
            ax.barh(0, m, left=x, height=0.5, color=pf.OKABE[k])
            text = f"{PLAIN[lab]}\n{m:.1f} s"
            place = PLACE.get(lab, "below")
            if place == "inside":
                ax.text(x + m / 2, 0, text, ha="center", va="center", fontsize=8.5)
            else:
                up = place == "above"
                ax.annotate(
                    text,
                    xy=(x + m / 2, 0.25 if up else -0.25),
                    xytext=(x + m / 2, 0.55 if up else -0.55),
                    ha="center",
                    va="bottom" if up else "top",
                    fontsize=8.5,
                    arrowprops={"arrowstyle": "-", "lw": 0.6},
                )
            x += m
        # from just below the bar to the top label, clear of the labels under the bar
        ax.vlines(0, -0.3, 1.0, color="black", lw=0.8, ls="--")
        # beside the dashed line, not across it
        ax.text(-0.06, 1.05, "the user stops", ha="right", va="bottom", fontsize=8.5)
        ax.annotate(
            "",
            xy=(0, 0.42),
            xytext=(x, 0.42),
            arrowprops={"arrowstyle": "<->", "lw": 0.6, "shrinkA": 0, "shrinkB": 0},
        )
        ax.text(x / 2 - 0.6, 0.5, "silence", ha="center", va="bottom", fontsize=8.5)
        ax.set_xlim(-SHOWN_SPEECH_S, x + 0.3)
        ax.set_ylim(-1.45, 1.45)
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("seconds after the user stops speaking (medians)")
        fig.tight_layout(pad=0.3)
        pf.save(fig, out, "thesis_fig_ch1_one_turn")


# --- Chapter 2 -------------------------------------------------------------------
# The worked example: one turn of pass 2k's gated listener (COMMIT-WL-STOP+GATE) on the
# multi-step set (paper_sources.P2K_MULTI_STOP's first run). Chosen because two commits
# happen in it and its hypotheses read as English; nothing is computed over it.
EX_RUN = "reactive-20261008-103300-abd218"
EX_TURN = 3
_SENT = re.compile(r"(?<=[.?!])\s+")


def _first_sentence(text: str) -> str:
    return _SENT.split(text.strip(), maxsplit=1)[0]


def ch2_example(raw: Path) -> dict[str, Any]:
    """The turn's records: its hypotheses (text, the audio they decoded) and its
    commits (the committed end and the segments committed, from the hypothesis
    records), its final and its reply. Prints every value the chapter uses."""
    recs = [
        json.loads(line)
        for line in (raw / EX_RUN / "turns.jsonl").read_text().splitlines()
        if line.strip()
    ]
    mine = [r for r in recs if r.get("turn") == EX_TURN]
    parts = [r for r in mine if r["kind"] == "partial_record"]
    hyps = [r for r in mine if r["kind"] == "hypothesis_record"]
    (turn,) = [r for r in mine if r["kind"] == "turn_record"]
    if len(parts) != len(hyps):
        raise ValueError(f"{len(parts)} partial records, {len(hyps)} hypothesis records")
    rows = []
    start = 0.0
    for p, h in zip(parts, hyps, strict=True):
        # the hypothesis decoded audio[committed end before it : its buffer end]
        if abs(p["offset_s"] - (start + h["buffer_s"])) > 0.011:
            raise ValueError(f"offset {p['offset_s']} != {start} + {h['buffer_s']}")
        rows.append(
            {
                "from_s": start,
                "to_s": p["offset_s"],
                "text": p["text"],
                "committed_end_s": h["committed_end_s"],
                "committed": h["committed_words"],
            }
        )
        start = h["committed_end_s"]
    commits = [r for r in rows if r["committed"] > 0]
    if len(commits) != 2 or any(r["committed"] != 1 for r in commits):
        raise ValueError(f"expected two commits of one segment each: {commits}")
    final = turn["transcript"]
    seg = []
    for c in commits:
        i = rows.index(c)
        prev = rows[i - 1]
        s1, s0 = _first_sentence(c["text"]), _first_sentence(prev["text"])
        if s0 != s1:
            raise ValueError(f"the agreeing pair does not share its first sentence: {s0!r} {s1!r}")
        seg.append(s1)
    if not final.startswith(f"{seg[0]} {seg[1]}"):
        raise ValueError("the final does not begin with the two committed sentences")
    tail_text = final[len(f"{seg[0]} {seg[1]}") :].strip()
    ex = {
        "run": EX_RUN,
        "turn": EX_TURN,
        "rows": rows,
        "pairs": [(rows[rows.index(c) - 1], c) for c in commits],
        "segments": seg,
        "final": final,
        "tail_text": tail_text,
        "tail_s": turn["final_tail_s"],
        "held_s": commits[-1]["committed_end_s"] + turn["final_tail_s"],
        "reply": turn["reply"],
        "valid": turn["valid"],
    }
    if not ex["valid"]:
        raise ValueError("the example turn is not valid")
    print(f"  Ch2 example: run {EX_RUN} turn {EX_TURN}, {len(rows)} hypotheses")
    for r in rows:
        print(
            f"    hypothesis on {r['from_s']:.2f}-{r['to_s']:.2f} s: {r['text']!r}; "
            f"committed end after it {r['committed_end_s']:.2f} s, segments committed "
            f"{r['committed']}"
        )
    print(
        f"    final tail {ex['tail_s']:.2f} s ({tail_text!r}); held at the endpoint "
        f"{ex['held_s']:.2f} s (committed end + final tail); reply {ex['reply']!r}"
    )
    return ex


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("$", r"\$")
    )


def ch2_example_render(ex: dict[str, Any]) -> str:
    """The worked example's macros, as thesis/generated/ch2_example.tex holds them."""
    (a1, b1), (a2, b2) = ex["pairs"]
    macros = {
        "ExRun": ex["run"],
        "ExTurn": str(ex["turn"]),
        "ExTranscript": _tex_escape(ex["final"]),
        "ExReply": _tex_escape(ex["reply"]),
        "ExHypAS": f"{a1['to_s']:.2f}",
        "ExHypBS": f"{b1['to_s']:.2f}",
        "ExSegOne": _tex_escape(ex["segments"][0]),
        "ExCommitOneS": f"{b1['committed_end_s']:.1f}",
        "ExHypCS": f"{a2['to_s']:.2f}",
        "ExHypDS": f"{b2['to_s']:.2f}",
        "ExSegTwo": _tex_escape(ex["segments"][1]),
        "ExCommitTwoS": f"{b2['committed_end_s']:.1f}",
        "ExHeldS": f"{ex['held_s']:.1f}",
        "ExTailS": f"{ex['tail_s']:.1f}",
        "ExTailText": _tex_escape(ex["tail_text"]),
    }
    lines = [
        "% Generated by src/scripts/thesis_figures.py (Chapter 2's worked example). Do not edit."
    ]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    return "\n".join(lines) + "\n"


EXAMPLE_TEX = REPO / "thesis/generated/ch2_example.tex"
FIGURES = REPO / "results/figures"


def example_tex_path(out_dir: Path) -> Path:
    """Where a run writes the example's macros: thesis/generated only with the
    default figure directory; a run into another directory writes them there."""
    return EXAMPLE_TEX if out_dir.resolve() == FIGURES.resolve() else out_dir / EXAMPLE_TEX.name


GREY = "#BBBBBB"


def _bare(ax: Any) -> None:
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)


def ch2_cascade(out: Path) -> None:
    """Schematic: the four programs in a chain, and the TTFA as a sum of stages. No
    measured value is drawn; the widths are not to scale."""
    with plt.rc_context({"font.size": 9}):
        fig, (top, bot) = plt.subplots(
            2, 1, figsize=(THESIS_TEXT_IN, 2.6), gridspec_kw={"height_ratios": [1, 1.25]}
        )
        boxes = [
            ("microphone", GREY),
            ("voice-activity\ndetector", pf.OKABE[0]),
            ("speech\nrecognizer", pf.OKABE[1]),
            ("language\nmodel", pf.OKABE[2]),
            ("speech\nsynthesizer", pf.OKABE[3]),
            ("speaker", GREY),
        ]
        w, gap = 1.25, 0.45
        for i, (lab, col) in enumerate(boxes):
            x = i * (w + gap)
            top.add_patch(plt.Rectangle((x, 0.15), w, 0.7, color=col, alpha=0.85, lw=0))
            top.text(x + w / 2, 0.5, lab, ha="center", va="center", fontsize=8.5)
            if i:
                top.annotate(
                    "",
                    xy=(x, 0.5),
                    xytext=(x - gap, 0.5),
                    arrowprops={"arrowstyle": "->", "lw": 0.8},
                )
        top.set_xlim(-0.05, len(boxes) * (w + gap) - gap + 0.05)
        top.set_ylim(0, 1)
        top.axis("off")
        # the timeline: speech, then the five stages of Equation (ttfa)
        stages = [
            ("$s$\nsettle", 0.8, pf.OKABE[0]),
            ("$F(D-C)$\nfinal decode", 2.6, pf.OKABE[1]),
            ("$L$\nfirst\ntoken", 0.75, pf.OKABE[2]),
            ("$S$\nfirst\nchunk", 0.75, pf.OKABE[3]),
            ("$O$", 0.25, pf.OKABE[4]),
        ]
        bot.barh(0, 2.0, left=-2.0, height=0.45, color=GREY)
        bot.text(-1.0, 0, "the user speaks", ha="center", va="center", fontsize=8.5)
        x = 0.0
        for lab, dx, col in stages:
            bot.barh(0, dx, left=x, height=0.45, color=col)
            bot.text(x + dx / 2, -0.32, lab, ha="center", va="top", fontsize=8.5)
            x += dx
        bot.vlines(0, -0.3, 0.75, color="black", lw=0.8, ls="--")
        bot.text(0, 0.8, "end of speech", ha="center", va="bottom", fontsize=8.5)
        bot.vlines(0.8, -0.25, 0.3, color="black", lw=0.8)
        bot.text(0.8, 0.32, "endpoint", ha="left", va="bottom", fontsize=8.5)
        bot.annotate(
            "",
            xy=(0, 0.52),
            xytext=(x, 0.52),
            arrowprops={"arrowstyle": "<->", "lw": 0.7, "shrinkA": 0, "shrinkB": 0},
        )
        bot.text(x / 2 + 0.4, 0.58, "TTFA", ha="center", va="bottom", fontsize=8.5)
        bot.text(x + 0.08, 0, "first audio", ha="left", va="center", fontsize=8.5)
        bot.set_xlim(-2.05, x + 1.25)
        bot.set_ylim(-1.05, 1.15)
        bot.axis("off")
        fig.tight_layout(pad=0.3, h_pad=0.2)
        pf.save(fig, out, "thesis_fig_ch2_cascade")


def ch2_agreement(ex: dict[str, Any], out: Path) -> None:
    """The worked example's hypotheses and commits, every value from the records."""
    rows = ex["rows"]
    agreed = {id(b) for _a, b in ex["pairs"]} | {id(a) for a, _b in ex["pairs"]}
    n = len(rows) + 1
    with plt.rc_context({"font.size": 9}):
        fig, ax = plt.subplots(figsize=(THESIS_TEXT_IN, 0.42 * n + 0.55))
        for k, r in enumerate(rows):
            y = n - 1 - k
            ax.barh(y, r["to_s"] - r["from_s"], left=r["from_s"], height=0.3, color=pf.OKABE[1])
            first = _first_sentence(r["text"])
            if id(r) in agreed and r["text"].startswith(first) and first != r["text"]:
                t1 = ax.text(
                    0,
                    y - 0.22,
                    first,
                    ha="left",
                    va="top",
                    fontsize=7.5,
                    fontweight="bold",
                )
                ax.annotate(
                    " " + r["text"][len(first) :].strip(),
                    xy=(1, 0),
                    xycoords=t1,
                    ha="left",
                    va="bottom",
                    fontsize=7.5,
                )
            else:
                ax.text(0, y - 0.22, r["text"], ha="left", va="top", fontsize=7.5)
            if r["committed"]:
                ax.text(
                    r["to_s"] + 0.08,
                    y,
                    f"commits one segment, to {r['committed_end_s']:.1f} s",
                    ha="left",
                    va="center",
                    fontsize=7.5,
                )
        c = ex["pairs"][-1][1]["committed_end_s"]
        ax.barh(0, ex["tail_s"], left=c, height=0.3, color=pf.OKABE[4])  # the larger model
        ax.text(
            c + ex["tail_s"] + 0.08,
            0,
            "the final, at the endpoint",
            ha="left",
            va="center",
            fontsize=7.5,
        )
        ax.text(0, -0.22, ex["tail_text"], ha="left", va="top", fontsize=7.5)
        # each commit's point, as a tick on the bars that start there
        for k, r in enumerate(rows):
            if r["from_s"] > 0:
                ax.vlines(r["from_s"], n - 1 - k - 0.22, n - 1 - k + 0.22, color="black", lw=0.9)
        ax.vlines(c, -0.22, 0.22, color="black", lw=0.9)
        ax.set_xlim(0, ex["held_s"] + 3.2)
        ax.set_ylim(-0.75, n - 0.6)
        _bare(ax)
        ax.set_xlabel("seconds of the turn's audio")
        fig.tight_layout(pad=0.3)
        pf.save(fig, out, "thesis_fig_ch2_agreement")


def ch2_hugepages(out: Path) -> None:
    """Schematic: free memory in whole 2 MB blocks, alone and beside a co-resident
    process whose pages are scattered. No measured quantity is drawn."""
    blocks, cells = 6, 12
    # cells held by others (alone: two blocks; beside: a few cells in every block)
    alone_other = {(b, c) for b in (0, 3) for c in range(cells)}
    beside_other = alone_other | {(b, c) for b in range(blocks) for c in (2, 7, 10)}
    with plt.rc_context({"font.size": 9}):
        fig, axes = plt.subplots(2, 1, figsize=(THESIS_TEXT_IN, 2.3))
        for ax, other, title, gets in (
            (axes[0], alone_other, "without the co-resident process", "huge"),
            (axes[1], beside_other, "beside a co-resident process", "base"),
        ):
            free_blocks = [
                b for b in range(blocks) if not any((b, c) in other for c in range(cells))
            ]
            taken = 0
            for b in range(blocks):
                x0 = b * (cells + 1.5)
                for c in range(cells):
                    if (b, c) in other:
                        col = pf.OKABE[6]
                    elif gets == "huge" and b in free_blocks[:2]:
                        col = pf.OKABE[1]
                    elif (
                        gets == "base"
                        and taken < 2 * cells // 2
                        and (b, c) not in other
                        and c % 2 == 0
                    ):
                        col = pf.OKABE[1]
                        taken += 1
                    else:
                        col = "white"
                    ax.add_patch(
                        plt.Rectangle(
                            (x0 + c, 0), 0.92, 1, facecolor=col, edgecolor="#777777", lw=0.4
                        )
                    )
                ax.add_patch(
                    plt.Rectangle(
                        (x0 - 0.1, -0.1), cells + 0.12, 1.2, fill=False, edgecolor="black", lw=0.8
                    )
                )
            ax.set_xlim(-0.5, blocks * (cells + 1.5))
            ax.set_ylim(-0.4, 1.6)
            ax.axis("off")
            how = (
                "whole blocks are free, and the recognizer's faults get huge pages"
                if gets == "huge"
                else "no block is wholly free, and its faults fall back to base pages"
            )
            ax.text(0, 1.3, f"{title}: {how}", ha="left", va="bottom", fontsize=8.5)
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=pf.OKABE[6], edgecolor="#777777", lw=0.4),
            plt.Rectangle((0, 0), 1, 1, facecolor=pf.OKABE[1], edgecolor="#777777", lw=0.4),
            plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#777777", lw=0.4),
            plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="black", lw=0.8),
        ]
        fig.legend(
            handles,
            [
                "held by other processes",
                "the recognizer's new memory",
                "free 4 KB page",
                "one 2 MB block",
            ],
            loc="lower center",
            ncol=2,
            fontsize=8,
            frameon=False,
        )
        fig.tight_layout(pad=0.3, rect=(0, 0.16, 1, 1))
        pf.save(fig, out, "thesis_fig_ch2_hugepages")


def ch2_speculation(out: Path) -> None:
    """Schematic: a speculative decode that finishes inside its window, and one still
    running at the endpoint, which stretches the final decode. Not to scale."""
    D, s = 8.0, 0.8  # D here is the utterance's length, U in Equation 2.3
    with plt.rc_context({"font.size": 9}):
        fig, ax = plt.subplots(figsize=(THESIS_TEXT_IN, 2.4))
        ax.barh(3, D, left=0, height=0.4, color=GREY)
        ax.text(D / 2, 3, "the user speaks", ha="center", va="center", fontsize=8.5)
        ax.barh(3, s, left=D, height=0.4, color=pf.OKABE[0])
        ax.text(D + s / 2, 3.32, "$s$", ha="center", va="bottom", fontsize=8.5)
        for x in (D, D + s):  # the end of speech and the endpoint
            ax.vlines(x, -0.6, 3.45, color="black", lw=0.7, ls="--")
        ax.text(D, 3.55, "end of speech", ha="right", va="bottom", fontsize=8.5)
        ax.text(D + s, 3.55, "endpoint", ha="left", va="bottom", fontsize=8.5)
        for y, f, dur, lab in ((2, 0.35, 2.2, "fits"), (1, 0.8, 2.4, "overruns")):
            heard = f * D
            dh = 0.6
            ax.barh(y, dh, left=heard, height=0.32, color=pf.OKABE[1])
            ax.barh(y, dur, left=heard + dh, height=0.32, color=pf.OKABE[2])
            ax.vlines(heard, y - 0.25, y + 0.25, color="black", lw=0.7)
            ax.text(heard - 0.1, y, f"$f={f:g}$ heard", ha="right", va="center", fontsize=8)
            ax.annotate(
                "",
                xy=(heard + dh, y - 0.3),
                xytext=(D, y - 0.3),
                arrowprops={"arrowstyle": "<->", "lw": 0.6, "shrinkA": 0, "shrinkB": 0},
            )
            ax.text(
                (heard + dh + D) / 2, y - 0.33, f"$w({f:g})$", ha="center", va="top", fontsize=8
            )
            ax.text(heard + dh + dur + 0.1, y, f"draft {lab}", ha="left", va="center", fontsize=8.5)
        # the final decode, and its stretch where the late draft overlaps it
        over = 0.8 * D + 0.6 + 2.4 - (D + s)
        base_f = 2.0
        ax.barh(0, base_f, left=D + s, height=0.32, color=pf.OKABE[1])
        ax.barh(0, over * 0.5, left=D + s + base_f, height=0.32, color=pf.OKABE[5])
        ax.text(D + s + base_f / 2, -0.3, "final decode", ha="center", va="top", fontsize=8)
        ax.text(
            D + s + base_f + over * 0.5 + 0.1,
            0,
            "overlap penalty",
            ha="left",
            va="center",
            fontsize=8.5,
        )
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=pf.OKABE[1]),
            plt.Rectangle((0, 0), 1, 1, color=pf.OKABE[2]),
        ]
        ax.legend(
            handles,
            ["the recognizer decoding (before a draft, $d(fU)$)", "the reply draft"],
            loc="lower left",
            fontsize=8,
            frameon=False,
            bbox_to_anchor=(0, 0),
        )
        ax.set_xlim(-0.2, D + s + 5.0)
        ax.set_ylim(-0.9, 4.0)
        ax.set_xticks([])
        _bare(ax)
        ax.spines["bottom"].set_visible(False)
        fig.tight_layout(pad=0.3)
        pf.save(fig, out, "thesis_fig_ch2_speculation")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=FIGURES)
    p.add_argument(
        "--check",
        action="store_true",
        help="compare the worked example's macros with the committed file only; draw nothing",
    )
    args = p.parse_args()
    tex_out = example_tex_path(args.out_dir)
    if args.check:
        same = EXAMPLE_TEX.exists() and EXAMPLE_TEX.read_text() == ch2_example_render(
            ch2_example(REPO / "results/raw/reactive")
        )
        print("ch2_example.tex: up to date" if same else "ch2_example.tex: STALE")
        sys.exit(0 if same else 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("Ch1")
    ch1_one_turn(args.out_dir)
    print("Ch2")
    ex = ch2_example(REPO / "results/raw/reactive")
    tex_out.write_text(ch2_example_render(ex))
    print(f"  wrote {tex_out}")
    ch2_cascade(args.out_dir)
    ch2_agreement(ex, args.out_dir)
    ch2_hugepages(args.out_dir)
    ch2_speculation(args.out_dir)


if __name__ == "__main__":
    main()
