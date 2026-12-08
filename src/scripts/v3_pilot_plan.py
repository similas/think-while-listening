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

import random
from dataclasses import dataclass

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


def pilot_files(held_out: list[str]) -> list[str]:
    """The pilot's files: 20 of the held-out test-clean keys, drawn by seed 0, sorted.

    Raises:
        SystemExit: the manifest does not hold the 271 held-out test-clean keys.
    """
    keys = sorted(k for k in held_out if k.startswith(f"{CORPUS}:"))
    if len(keys) != HELD_OUT:
        raise SystemExit(f"{len(keys)} held-out {CORPUS} keys, not {HELD_OUT}")
    return sorted(random.Random(FILES_SEED).sample(keys, N_FILES))
