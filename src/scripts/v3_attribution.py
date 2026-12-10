"""The v3 attribution loops' checks that need no model or parquet (REGISTRATION
2026-12-10, "the v3 attribution loops", and its AMENDMENT): a loop header's
refusals (header_refusal), the reproduction smoke against the comparator's
smoke (repro) and the comparator's smoke against the comparator (smoke_of), the
arms tied to the comparator and to the reproduction smoke's src/ (builds), an
ATTRIBUTION line's mechanical reading (reading), and the STOP line for any
failure (stopping). v3_attribution_score.py prints them; make check tests them
(src/tests/test_v3_attribution.py).
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

from scripts.v3_pilot_plan import DROP_NAMES, DROPS, drop_of, loop_record_difference
from twl.step2_v2 import GUARD_S

PARTS = ("lookback", "prompt", "dedup")  # the run order, A1 to A3
NAMES = DROP_NAMES
assert set(PARTS) == set(DROPS), "PARTS names every part of DROPS"
# The arguments that name a loop's outputs, a smoke's size and an arm's part:
# outside them, two loops of one design have the same arguments.
OWN = ("--out", "--log", "--limit", "--drop")


class Stopped(SystemExit):
    """The scorer's own STOP, already printed and logged."""


def read_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return recs[0]["header"], recs[1:]


def shared_args(header: dict[str, Any]) -> list[str]:
    """A loop's arguments without its OWN ones (each takes a value)."""
    a = [str(x) for x in header["args"]]
    out: list[str] = []
    i = 0
    while i < len(a):
        if a[i] in OWN:
            i += 2
            continue
        out.append(a[i])
        i += 1
    return out


# The design's fields a smoke or an arm shares with the comparator, beside its arguments.
DESIGN = ("model_sha256", "tau", "settings")


def header_refusal(h: dict[str, Any], part: str | None) -> str | None:
    """Why a loop's header is not a clean, full, guarded v3 loop dropping `part`, or None."""
    try:
        got = drop_of(h)
    except SystemExit as e:
        return str(e)
    st = h["settings"]
    if (
        got != part
        or h.get("snap") is not False
        or h.get("segments")
        or h.get("reproduce")
        or h.get("limit")
        or str(h["build"]).endswith("-dirty")
        or float(st["tail_guard_s"]) != GUARD_S
        or not st.get("runaway_guard")
    ):
        return f"not a clean, full, guarded v3 loop dropping {part}"
    return None


def src_differs(a: str, b: str) -> bool:
    """Whether two builds' src/ (the code and its configurations) differ.

    The pathspec is the repository's top-level src/, wherever this runs from.
    """
    r = subprocess.run(["git", "diff", "--quiet", a, b, "--", ":(top)src"], check=False)
    if r.returncode not in (0, 1):
        raise SystemExit(f"git diff {a[:7]} {b[:7]} -- src failed (exit {r.returncode})")
    return r.returncode == 1


def repro(new: Path, old: Path) -> str:
    """The reproduction smoke against the comparator's smoke: the REPRODUCED line.

    Raises:
        SystemExit: a header or a record that differs (the STOP line's text).
    """
    hn, fn = read_run(new)
    ho, fo = read_run(old)
    for h, name in ((hn, "the reproduction smoke"), (ho, "the comparator's smoke")):
        if drop_of(h) is not None or str(h["build"]).endswith("-dirty"):
            raise SystemExit(f"{name}: not a clean v3 loop without --drop")
    if hn["build"] == ho["build"]:
        raise SystemExit(f"the two smokes ran on one build, {str(hn['build'])[:7]}")
    keys = ("model_sha256", "tau", "settings", "rule", "limit", "files", "snap")
    diff = [k for k in keys if hn.get(k) != ho.get(k)]
    if shared_args(hn) != shared_args(ho):
        diff.append("args")
    if diff or not hn.get("limit"):
        raise SystemExit(f"the two smokes' headers differ in {diff} (limit {hn.get('limit')})")
    if [r["utt"] for r in fn] != [r["utt"] for r in fo]:
        raise SystemExit("the two smokes' files differ")
    for a, b in zip(fn, fo, strict=True):
        d = loop_record_difference(a, b)
        if d is not None:
            raise SystemExit(f"not reproduced: {d}")
    turns = sum(len(r["turns"]) for r in fn)
    hyps = sum(len(t["hyps"]) for r in fn for t in r["turns"])
    return (
        f"REPRODUCED: {new} (build {str(hn['build'])[:7]}) equals {old} (build "
        f"{str(ho['build'])[:7]}) on {len(fn)} files, {turns} turns, {hyps} hypotheses, every "
        "recorded field but the wall clock"
    )


def smoke_of(comp_smoke_h: dict[str, Any], comp_h: dict[str, Any]) -> str:
    """The comparator's smoke against the comparator: the clause that says so.

    Raises:
        SystemExit: not the comparator's build, arguments (but its OWN), model,
            tau or replay settings.
    """
    differ = [k for k in ("build", *DESIGN) if comp_smoke_h.get(k) != comp_h.get(k)]
    if shared_args(comp_smoke_h) != shared_args(comp_h):
        differ.append("args")
    if differ:
        raise SystemExit(f"the comparator's smoke: its {', '.join(differ)} not the comparator's")
    return (
        f"the comparator's smoke ran on the comparator's build {str(comp_h['build'])[:7]} with "
        "its arguments, model, tau and replay settings"
    )


def repro_check(new: Path, old: Path, comp: Path) -> str:
    """The check before A1 (--repro): the REPRODUCED line, with the comparator's smoke
    checked against the comparator, itself a clean, full, guarded v3 loop.

    Raises:
        SystemExit: the comparator is not such a loop, or repro or smoke_of refuses.
    """
    comp_h = read_run(comp)[0]
    why = header_refusal(comp_h, None)
    if why is not None:
        raise SystemExit(f"{comp}: {why}")
    return f"{repro(new, old)}; {smoke_of(read_run(old)[0], comp_h)}"


def builds(
    repro_h: dict[str, Any],
    comp_smoke_h: dict[str, Any],
    comp_h: dict[str, Any],
    arms: dict[str, dict[str, Any]],
    differs: Callable[[str, str], bool] = src_differs,
) -> str:
    """The smokes and the arms tied to the comparator: the VALIDITY builds line.

    Each arm is a loop's header with its "path".

    Raises:
        SystemExit: the comparator's smoke is not the comparator's (smoke_of),
            the reproduction smoke ran on the comparator's build, an arm's
            arguments (but its OWN), model, tau or replay settings are not the
            comparator's, or an arm's src/ is not the reproduction smoke's.
    """
    said = smoke_of(comp_smoke_h, comp_h)
    cb, rb = str(comp_h["build"]), str(repro_h["build"])
    if rb == cb:
        raise SystemExit(f"the reproduction smoke ran on the comparator's build {cb[:7]}")
    for p, h in arms.items():
        differ = [k for k in DESIGN if h.get(k) != comp_h.get(k)]
        if shared_args(h) != shared_args(comp_h):
            differ.append("args")
        if differ:
            raise SystemExit(f"{h['path']}: its {', '.join(differ)} not the comparator's")
        if differs(rb, str(h["build"])):
            raise SystemExit(
                f"{h['path']}: its build {str(h['build'])[:7]}'s src/ is not the reproduction "
                f"smoke's ({rb[:7]}): the arm {p} ran other code"
            )
    each = ", ".join(f"{p} {str(h['build'])[:7]}" for p, h in arms.items())
    return (
        f"VALIDITY builds: {said}; the reproduction smoke ran on {rb[:7]}; each arm's arguments "
        f"(but --out, --log, --drop), model, tau and replay settings are the comparator's, and "
        f"its build has the reproduction smoke's src/ ({each})"
    )


def stopping(body: Callable[[], None], stop: Callable[[str], NoReturn]) -> None:
    """Runs body; any failure in it but the scorer's own STOP ends in a STOP line."""
    try:
        body()
    except Stopped:
        raise
    except (SystemExit, Exception) as e:
        stop(str(e) if type(e) is SystemExit else f"{type(e).__name__}: {e}")


def reading(lo: float, hi: float, part: str, n: int) -> str:
    """An ATTRIBUTION line's mechanical reading of its paired CI [lo, hi]."""
    what = NAMES[part]
    if part == "lookback":  # A1's Delta is the three parts together (the registration)
        what += " (and so the prompt's cut and the dedup, which act only with it)"
    if lo > 0:
        return (
            f"the CI lies entirely above 0: on this model at this tau, the comparator closes more "
            f"of LA-2's gap to the oracle with {what} than without it"
        )
    if hi < 0:
        return (
            f"the CI lies entirely below 0: on this model at this tau, the comparator closes less "
            f"of LA-2's gap to the oracle with {what} than without it"
        )
    return (
        f"the CI includes 0: not detectable at n = {n} files (the paired 95 % CI spans "
        f"[{lo:+.4f}, {hi:+.4f}])"
    )
