"""The v3 lookback pilot's fixed plan: its files and its two rules.

Shared by the driver (v3_pilot.py) and the scorer (v3_pilot_score.py), and
standard library only, so that both, and the tests, read one definition.
Ali, 2026-12-03: "20 held-out test-clean files, M(3) seed 1 at τ 0.54, v2
rule vs v3 rule, same files"; the v3 rule's L = 1.0 s. Two options of the
v3 rule are Ali's to choose (the prompt over the lookback, and whisper_streaming's
dedup; twl.step2_v2.prompt_text and repeated_prefix): RULES holds Ali's answer,
4 (b) and 5 (b), both on (NOTES, "2026-12-03 — DECISIONS on d7b91a4 (Ali)").

THE FILES (``pilot_files``): of the held-out keys of M(3)'s training
manifest, the 271 test-clean ones, sorted; a sample of 20 drawn by
random.Random(0); sorted again.
"""

from __future__ import annotations

import dataclasses
import random
from dataclasses import dataclass
from typing import Any

CORPUS = "librispeech-test-clean"
N_FILES, FILES_SEED, HELD_OUT = 20, 0, 271  # Ali's 20, of the 271 held-out test-clean files


@dataclass(frozen=True)
class Rule:
    """One arm's rule: twl.label_replay.replay's v3 arguments, which
    twl.step2_v2.check_turn checks."""

    lookback_s: float
    prompt_before_start: bool = False  # the prompt: the committed text before the decode start
    dedup_max_n: int = 0  # whisper_streaming's dedup of 1 to n repeated committed words


# Ali's L = 1.0 s; Ali's 4 (b) and 5 (b) of 2026-12-03 ("DECISIONS on d7b91a4"), applied when
# v3 starts (2026-12-08): the prompt before the decode start, whisper_streaming's dedup of 1 to 5
RULES = {"v2": Rule(0.0), "v3": Rule(1.0, prompt_before_start=True, dedup_max_n=5)}
LOOKBACK_S = {k: r.lookback_s for k, r in RULES.items()}


# The v3 attribution loops (REGISTRATION 2026-12-10, "the v3 attribution loops"): v3's rule
# with one part dropped. Without a lookback the prompt's cut and the dedup act on nothing
# (twl.step2_v2.prompt_text keeps every committed word at the committed end; repeated_prefix
# compares only committed words ending after the decode start), and twl.label_replay.replay
# takes neither without one: the arm that drops the lookback is the v2 rule.
DROPS = {
    "lookback": Rule(0.0),
    "prompt": dataclasses.replace(RULES["v3"], prompt_before_start=False),
    "dedup": dataclasses.replace(RULES["v3"], dedup_max_n=0),
}
DROP_NAMES = {"lookback": "the lookback", "prompt": "the prompt's cut", "dedup": "the dedup"}
# A loop's hypotheses' fields that its replay does not determine: the wall clock.
VOLATILE = ("wall_ms",)


def rule_of(v3: bool, drop: str | None) -> Rule:
    """A loop's rule: v2's, v3's, or v3's with one part dropped (--drop).

    Raises:
        SystemExit: a part dropped from a loop that is not v3's.
    """
    if drop is not None:
        if not v3:
            raise SystemExit("--drop takes --v3")
        return DROPS[drop]
    return RULES["v3"] if v3 else RULES["v2"]


def rule_name(v3: bool, drop: str | None) -> str:
    """The rule's name in a loop's RULE and STOP lines."""
    rule_of(v3, drop)
    if drop is not None:
        return f"v3 without {DROP_NAMES[drop]}"
    return "v3" if v3 else "v2"


def drop_of(header: dict[str, Any]) -> str | None:
    """The part a v3 loop's header says it dropped (None: the v3 rule itself).

    Raises:
        SystemExit: not a v3 loop, an unknown part, or a rule that is not the part's.
    """
    part = header.get("drop")
    if not header.get("v3") or header.get("v2"):
        raise SystemExit("not a v3 loop")
    if part is not None and part not in DROPS:
        raise SystemExit(f"drop {part!r}: not one of {sorted(DROPS)}")
    rule = RULES["v3"] if part is None else DROPS[part]
    if header.get("rule") != dataclasses.asdict(rule):
        raise SystemExit(f"rule {header.get('rule')}, not {dataclasses.asdict(rule)} (drop {part})")
    return part


def loop_record_difference(mine: dict[str, Any], theirs: dict[str, Any]) -> str | None:
    """Where one file's loop record first differs from another's, or None.

    Every recorded field is compared exactly, the hypotheses' VOLATILE fields
    (the wall clock) aside: the turns' origin, open, endpoint, final words
    and rows, and per hypothesis its words, times, prompt, discarded and
    deduped words, P, stop, cut, guard and the indices committed.
    """
    if mine.get("utt") != theirs.get("utt"):
        return f"file {mine.get('utt')!r}, earlier {theirs.get('utt')!r}"
    ta, tb = mine["turns"], theirs["turns"]
    if len(ta) != len(tb):
        return f"{mine['utt']}: {len(ta)} turns, earlier {len(tb)}"
    for k, (a, b) in enumerate(zip(ta, tb, strict=True)):
        if set(a) != set(b):
            return f"{mine['utt']} turn {k}: fields {sorted(a)}, earlier {sorted(b)}"
        for key in sorted(a):
            if key == "hyps":
                continue
            if a[key] != b[key]:
                return f"{mine['utt']} turn {k}: {key} differs"
        if len(a["hyps"]) != len(b["hyps"]):
            return f"{mine['utt']} turn {k}: {len(a['hyps'])} hypotheses, earlier {len(b['hyps'])}"
        for h, (x, y) in enumerate(zip(a["hyps"], b["hyps"], strict=True), 1):
            xs = {f: v for f, v in x.items() if f not in VOLATILE}
            ys = {f: v for f, v in y.items() if f not in VOLATILE}
            if set(xs) != set(ys):
                return (
                    f"{mine['utt']} turn {k} hypothesis {h}: fields differ: "
                    f"{sorted(set(xs) ^ set(ys))}"
                )
            for f in sorted(xs):
                if xs[f] != ys[f]:
                    return (
                        f"{mine['utt']} turn {k} hypothesis {h}: {f} {xs[f]!r}, earlier {ys[f]!r}"
                    )
    return None


def pilot_files(held_out: list[str]) -> list[str]:
    """The pilot's files: 20 of the held-out test-clean keys, drawn by seed 0, sorted.

    Raises:
        SystemExit: the manifest does not hold the 271 held-out test-clean keys.
    """
    keys = sorted(k for k in held_out if k.startswith(f"{CORPUS}:"))
    if len(keys) != HELD_OUT:
        raise SystemExit(f"{len(keys)} held-out {CORPUS} keys, not {HELD_OUT}")
    return sorted(random.Random(FILES_SEED).sample(keys, N_FILES))
