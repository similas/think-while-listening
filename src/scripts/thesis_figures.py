"""The thesis's own figures, those the paper does not draw (`make figures`).

Chapter 1's: one median turn of the multi-step set, after the user stops. Each
segment is the median of one stage over the scored turns of paper Fig. 1's
multi-step bar (the same three pass 1n runs, the same exclusions, the same stages),
so the segments are paper Fig. 1's multi-step bar laid on its side. The last stage,
handing the first audio to the speaker, has a median under 5 ms and is not drawn;
its value is printed with the others. Every value drawn is printed below. Chapter
1's prose takes its numbers from macros, not from this figure.

The thesis prints at a text width of 6.5 in (letter, 1 in margins), so the figure is
drawn 6.5 in wide with 9 pt text and prints at that size.
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path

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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=REPO / "results/figures")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("Ch1")
    ch1_one_turn(args.out_dir)


if __name__ == "__main__":
    main()
