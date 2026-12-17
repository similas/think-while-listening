"""Step 5's PRIMARY.md and ROBUSTNESS.md from the scorer's logs (Ali's STEP 5, 2026-12-17).

Glue: no number is computed here. Each line is copied from a log
(step2_v2_score.py --set, step2_anchors.py --held-out SET) and the registered
bars are read off it:
- B1: g_cl's CI entirely above 0 (the LOOP line); beside, whether it clears
  0.5 (the CI entirely above 0.5) or not;
- B2: the PRECISION BAR line (the v3 precision bar on that set's LA-2 rate);
- B3: written after the data (the registration), so PENDING here.
A set's verdict: HOLDS only if B1, B2 and B3 all hold there. So with B3
pending, a set reads DOES NOT HOLD if B1 or B2 fails, and PENDING B3
otherwise; the verdict's loop is seed 0's. With --robust (seeds 1 and 2),
no verdict: each seed's B1, and its B2 read off its LOOP line's rounded
values against LA-2's rounded rate, descriptive. The copied MECHANISM,
SECONDARY and V3 RULE lines carry v3's registered bars, printed beside;
they are not step 5's. A missing or stopped log is said, never filled.

    step5_report.py --out FILE --title TEXT --set NAME SCORE_LOG ANCHORS_LOG [--set ...]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

LOOP = re.compile(
    r"^LOOP (\S+) \(tau ([0-9.]+)\): g_cl = (-?[0-9.]+) \[(-?[0-9.]+), (-?[0-9.]+)\] "
    r"\(model (\d+) on its own stream; LA-2 (\d+), oracle (\d+) on step 1's; of (\d+) words\); "
    r"false-commit rate ([0-9.na]+) \[([0-9.na]+), ([0-9.na]+)\] \((\d+) commits, (\d+) false\)"
)
ANCH = re.compile(
    r"^ANCHORS guarded \(scored\): files (\d+);.*?LA-2 false-commit rate (\d+)/(\d+) = (\S+) "
    r"(\[[^\]]+\])"
)


def bar1(lo: float, hi: float, g: float) -> tuple[str, str]:
    held = "HOLDS" if lo > 0 else "DOES NOT HOLD"
    if lo > 0.5:
        half = "clears 0.5 (the CI entirely above it)"
    elif hi < 0.5:
        half = "does not clear 0.5 (the CI entirely below it)"
    else:
        half = f"does not clear 0.5 (the CI includes it; the point {g:.4f})"
    return held, half


def section(name: str, score: Path, anchors: Path, robust: bool = False) -> list[str]:
    out = [f"## {name}", ""]
    if not score.is_file() or not anchors.is_file():
        return [*out, f"MISSING: {score if not score.is_file() else anchors}; nothing scored", ""]
    s = score.read_text().splitlines()
    a = anchors.read_text().splitlines()
    stops = [x for x in s if x.startswith("STOP")]
    if stops:
        return [*out, f"STOPPED ({score}): {stops[0]}", ""]
    ma = next((m for x in a if (m := ANCH.search(x))), None)
    loops = [m for x in s if (m := LOOP.search(x))]
    pbar = next((x for x in s if x.startswith("PRECISION BAR")), "")
    if ma is None or not loops or not pbar:
        return [
            *out,
            f"INCOMPLETE: {score} or {anchors} lacks its LOOP, PRECISION BAR or ANCHORS line",
            "",
        ]
    if not robust and not any(m.group(1).endswith("_s0") for m in loops):
        return [*out, f"INCOMPLETE: {score} holds no seed-0 LOOP line, the verdict's", ""]
    out.append(f"Logs: {score}; {anchors}. Lines copied:")
    out += ["", "```"] + [
        x
        for x in s
        if x.startswith(
            ("VALIDITY set", "LOOP", "PRECISION BAR", "MECHANISM", "SECONDARY", "V3 RULE")
        )
    ]
    out += [x for x in a if x.startswith("ANCHORS guarded")] + ["```", ""]
    out.append(
        f"LA-2 on step 1's stream: false-commit rate {ma.group(4)} {ma.group(5)} "
        f"({ma.group(2)} false of {ma.group(3)} commits), {ma.group(1)} files."
    )
    out.append("")
    for m in loops:
        g, lo, hi = float(m.group(3)), float(m.group(4)), float(m.group(5))
        b1, half = bar1(lo, hi, g)
        scored = not robust and m.group(1).endswith("_s0")
        la2 = float(ma.group(4))
        f_lo = float(m.group(11)) if m.group(11) != "nan" else float("nan")
        # the scored loop's B2 is the scorer's PRECISION BAR line; another seed's, read off
        # its LOOP line the same way (the CI's lower end against LA-2's rate), descriptive
        b2 = (
            ("MET" if "the bar is met" in pbar else "NOT MET")
            if scored
            else ("NOT MET" if f_lo > la2 else "MET") + " (read off the rounded values)"
        )
        head = f"{m.group(1)} at tau {m.group(2)}" + (" (the verdict's model)" if scored else "")
        out.append(
            f"- {head}: n = {m.group(9)} scored final words; g_cl {g:.4f} [{lo:.4f}, {hi:.4f}]"
        )
        out.append(
            f"  - false-commit rate {m.group(10)} [{m.group(11)}, {m.group(12)}] "
            f"({m.group(14)} false of {m.group(13)} commits); correct-committed words: model "
            f"{m.group(6)}, LA-2 {m.group(7)}, oracle {m.group(8)}"
        )
        out.append(f"  - B1 (g_cl's CI entirely above 0): {b1} ({lo:.4f} > 0: {lo > 0}); {half}")
        out.append(
            f"  - B2 (the precision bar on this set: NOT MET if the false-commit rate's CI lies "
            f"entirely above LA-2's {la2:.4f}): {b2}"
        )
        if scored:
            out.append(
                "  - B3 (WER, v3 minus LA-2, CI upper end at most +0.005): PENDING, its scorer "
                "is written after the data (the registration)"
            )
            out.append(
                "  - latency median and p95, committed before end of speech, first-word stall "
                "against LA-2: PENDING, after the data (the registration); v3's MECHANISM line "
                "above is its first-word stop share"
            )
            if b1 != "HOLDS" or b2 != "MET":
                v = f"DOES NOT HOLD on {name} (B1 {b1}; B2 {b2}; B3 not needed)"
            else:
                v = f"PENDING B3 on {name} (B1 HOLDS, B2 MET)"
            out.append(f"  - VERDICT: {v}")
    return [*out, ""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--robust", action="store_true", help="seeds 1 and 2: no verdict")
    ap.add_argument(
        "--set", nargs=3, action="append", required=True, metavar=("NAME", "SCORE", "ANCHORS")
    )
    args = ap.parse_args()
    lines = [f"# {args.title}", "", __doc__.split("\n\n")[1], ""]
    for name, score, anchors in args.set:
        lines += section(name, Path(score), Path(anchors), args.robust)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
