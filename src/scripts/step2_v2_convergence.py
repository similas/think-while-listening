"""v2: the convergence across rounds, scored (PRE-REGISTRATION 2026-11-30, 4f473db).

Ali's prediction, as registered: "Across rounds, the gap between each round's
off-policy correct-committed fraction and its closed-loop fraction on
test-clean shrinks monotonically and is ≤ 0.05 by round 3; falsified if the
round-3 gap's CI lies entirely above 0.10. Descriptive beyond that." With
his answers A (a) and B (b), the definitions:
- ROUND r'S OFF-POLICY fraction, r = 1, 2, 3: M(r) at tau(r+1) on S(r), the
  stream tau(r+1) was chosen on (step2_v2_tau.stream_of), counted off-policy
  under the v2 rule's tail guard (step2_v2_tau.counts_at, as the tau choice
  counts); ITS CLOSED-LOOP fraction: M(r) at tau(r+1) on S(r+1), its own
  stream (the next relabel, run by M(r) at tau(r+1); for M(3), the fourth),
  counted from the commits the relabel recorded (decide = its committed
  indices, guarded, with memory, as the closed-loop scorer counts a loop).
  Both over the 271 held-out test-clean files and their finals' scored
  words.
- THE GAP(r) = off-policy - closed-loop, paired by file, with its 95 %
  percentile bootstrap CI over the 271 files (2000 resamples, seed 0, one
  set of draws for every gap). Beside, descriptive: M(0)'s gap (S(0)
  against S(1)).

THE READING, on |gap| (the AMENDMENT of 2026-11-30, Ali's 2 (a)): FALSIFIED
if the CI of |gap(3)| (|gap| taken in each resample) lies entirely above
0.10; otherwise NOT FALSIFIED, with |gap(3)|'s point against 0.05 (at or
below: the predicted value reached) and whether |gap(1)| > |gap(2)| >
|gap(3)|. The signed gap's reading is printed beside, descriptive. gap(3)
is M(3)'s log-loss-median seed's (the fourth relabel's model).

VALIDITY, per gap: the next relabel's header (its jsonl's first line) is a
clean, full v2 run of this model file (sha256) and seed, and its tau is the
gap's; the off-policy stream is the one the registration names for the
model; both sides hold the 271 held-out files and the same finals' scored
words; the models' held-out files are the split's.

WITH --v3 (the v3 PRE-REGISTRATION, 2026-12-08; R = 2): gap(r) = M'(r) at
tau'(r+1), off-policy on S'(r) minus closed loop on S'(r+1), r = 1, 2 (the
--gap names M'(1) and M'(2); beside, descriptive, M'(0): S(3) against S'(1)).
Each model counted as v3's committer, eligible by centre, the off-policy
stream's fresh words by its own rule (S(3)'s by start, a v3 stream's by
centre) and the closed-loop side's by centre (twl.step2_count's by_centre);
the lineage step2_v2_tau.lineage_v3; the next relabel's header v3 with the
rule RULES["v3"]; the configuration and seed its own (no --config): M'(0)'s
L15_R600_text seed 1, after it the fit's CHOSEN CONFIG and MEDIAN SEED; its
tau from a --v3 tau log. THE READING on |gap(2)|, with |gap(1)| > |gap(2)|.

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    step2_v2_convergence.py --config L15_R600_text
        --held-out results/raw/step2/retrained/manifest.json
        --gap "M(0)" results/raw/step2/retrained 0 results/raw/commit_labels/num
              librispeech-test-clean DIR_S1
        --gap "M(1)" MODELS_1 SEED STREAM_DIR STREAM_STEM DIR_S2   (and M(2), M(3))
        [--log FILE]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import pyarrow.parquet as pq

from scripts.la_operating_point import BOOT, provenance
from scripts.step2_closed_loop_score import recorded
from scripts.step2_v2_tau import (
    CORPUS,
    M0,
    M0_V3,
    ONPOLICY_STEM,
    chosen_tau,
    counts_at,
    lineage,
    lineage_v3,
    load_stream,
    logged_args,
    predict_p,
    sha,
    stream_of,
    train_choice,
)
from scripts.v3_pilot_plan import RULES
from twl.step2_count import Counts, count_turn, la2_decide

REGISTERED_V2 = ("M(1)", "M(2)", "M(3)")
REGISTERED_V3 = ("M'(1)", "M'(2)")
BOUND, VALUE = 0.10, 0.05


def pct(vals: list[float]) -> tuple[float, float]:
    v = sorted(x for x in vals if x == x)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None, help="v2's one configuration (not with --v3)")
    ap.add_argument("--v3", action="store_true", help="v3's rounds (R = 2)")
    ap.add_argument("--held-out", type=Path, required=True)
    ap.add_argument(
        "--gap",
        nargs=6,
        action="append",
        required=True,
        metavar=("NAME", "MODELS", "SEED", "STREAM_DIR", "STREAM_STEM", "NEXT_DIR"),
    )
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    build = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if args.log and build.endswith("-dirty"):
        raise SystemExit(f"build {build} is dirty: a logged run needs a clean tree")
    lines = [f"# step2_v2_convergence.py build {build}; {' '.join(sys.argv[1:])}"]

    def say(line: str) -> None:
        lines.append(line)
        print(line, flush=True)

    if args.v3 == (args.config is not None):
        raise SystemExit("--config with v2's rounds, and not with --v3")
    registered = REGISTERED_V3 if args.v3 else REGISTERED_V2
    names = [g[0] for g in args.gap]
    if [n for n in names if n in registered] != list(registered) or len(set(names)) != len(names):
        raise SystemExit(f"--gap names {names}: {', '.join(registered)} in order, each once")
    held_all = json.loads(args.held_out.read_text())["held_out"]
    held = {str(x).split(":", 1)[1] for x in held_all if str(x).startswith(f"{CORPUS}:")}
    rng = random.Random(0)
    draws: list[list[int]] | None = None
    gaps: dict[str, tuple[float, list[float]]] = {}
    words_ref: int | None = None
    for name, models_s, seed_s, sdir, sstem, ndir in args.gap:
        models, seed, d, nd = Path(models_s), int(seed_s), Path(sdir), Path(ndir)
        r_idx = int(name[name.index("(") + 1 : -1])  # "M(r)" or "M'(r)"
        if args.v3:
            lineage_v3(models, r_idx)
        else:
            lineage(models, r_idx, args.config)
        manifest = json.loads((models / "manifest.json").read_text())
        if sorted(manifest["held_out"]) != sorted(held_all):
            raise SystemExit(f"{name}: {models}'s held-out files are not the split's")
        want = stream_of(models)
        if (d.resolve(), sstem) != (want[0].resolve(), want[1]):
            raise SystemExit(f"{name}: off-policy on {d}/{sstem}, not on {want}")
        jl = nd / f"{ONPOLICY_STEM}.jsonl"
        with jl.open() as fh:
            h = json.loads(fh.readline())["header"]
        config = str(h["config"]) if args.v3 else args.config
        model_file = models / "models" / f"{config}_s{seed}.txt"
        if args.v3:
            ruled = (
                bool(h.get("v3"))
                and not h.get("v2")
                and h.get("rule") == dataclasses.asdict(RULES["v3"])
            )
            if r_idx == 0:
                want_cs = (M0_V3[1], M0_V3[2])
                if models.resolve() != M0_V3[0].resolve() or h.get("train_log"):
                    raise SystemExit(f"{name}: not M'(0), {M0_V3[0]}, run without a train log")
            else:
                want_cs = train_choice(Path(str(h["train_log"])), models)
            if (config, seed) != want_cs:
                raise SystemExit(f"{name}: {config}_s{seed}, not the fit's {want_cs}")
        else:
            ruled = bool(h.get("v2")) and not h.get("v3")
        if (
            not ruled
            or str(h["build"]).endswith("-dirty")
            or h.get("limit")
            or h["model_sha256"] != sha(model_file)
            or int(h["seed"]) != seed
            or h["config"] != config
        ):
            rname = "v3" if args.v3 else "v2"
            raise SystemExit(f"{name}: {jl} is not a clean, full {rname} relabel by {model_file}")
        tau = float(h["tau"])
        # the registration's VALIDITY: tau reproduced from its log (on the stream the
        # registration names), the seed the round's model
        tau_c, _sd, _ss = chosen_tau(Path(str(h["tau_log"])), models, config, seed, v3=args.v3)
        if tau_c != tau:
            raise SystemExit(f"{name}: the relabel's tau {tau}, its tau log's {tau_c}")
        if args.v3:
            pass  # the configuration and seed checked above (train_choice, or M'(0)'s)
        elif h.get("train_log"):
            trl = Path(str(h["train_log"])).read_text()
            ms = re.search(r"^MEDIAN SEED (\d+);", trl, re.M)
            targ = logged_args(trl, "step2_train.py")
            if ms is None or int(ms.group(1)) != seed or "--out" not in targ:
                raise SystemExit(f"{name}: {h['train_log']} does not name seed {seed}")
        elif (models.resolve(), seed) != (M0[0].resolve(), M0[2]):
            raise SystemExit(f"{name}: no train log, and not M(0)")
        # the off-policy side: M at tau on the stream tau was chosen on
        stream_v3 = bool((provenance(d / f"{sstem}.parquet").get("onpolicy") or {}).get("v3"))  # type: ignore[union-attr]
        if stream_v3 and not args.v3:
            raise SystemExit(f"{name}: {d}/{sstem} is a v3 stream")
        order, prep, rows = load_stream(d, sstem, held, fresh_by_centre=stream_v3, count_v3=args.v3)
        cfg = next(c for c in manifest["configs"] if c["name"] == config)
        p = predict_p(models, config, seed, rows, bool(cfg["text"]))
        off = counts_at(order, prep, p, tau)
        # the closed-loop side: the next relabel's recorded commits, on the same files
        turns = {
            str(u["utt"]): u["turns"]
            for u in pq.read_table(
                nd / f"{ONPOLICY_STEM}.utterances.parquet", columns=["utt", "turns"]
            ).to_pylist()
            if str(u["utt"]) in held
        }
        if sorted(turns) != order or len(order) != len(held):
            raise SystemExit(f"{name}: the two streams do not hold the same {len(held)} files")
        cl = []
        for u in order:
            c = Counts()
            for t in turns[u]:
                c.add(
                    count_turn(
                        t, la2_decide(recorded(t)), guarded=True, memory=True, by_centre=args.v3
                    )
                )
            cl.append(c)
        w_off, w_cl = sum(c.words for c in off), sum(c.words for c in cl)
        if w_off != w_cl or (words_ref is not None and w_off != words_ref):
            raise SystemExit(f"{name}: finals' scored words {w_off} and {w_cl} differ")
        words_ref = w_off
        if draws is None:
            draws = [[rng.randrange(len(order)) for _ in order] for _ in range(BOOT)]

        def frac(cs: list[Counts], ix: list[int]) -> float:
            return sum(cs[i].correct_words for i in ix) / sum(cs[i].words for i in ix)

        every = list(range(len(order)))
        o_pt, c_pt = frac(off, every), frac(cl, every)
        o_ci = pct([frac(off, dd) for dd in draws])
        c_ci = pct([frac(cl, dd) for dd in draws])
        g_draws = [frac(off, dd) - frac(cl, dd) for dd in draws]
        g_ci = pct(g_draws)
        a_ci = pct([abs(x) for x in g_draws])
        gaps[name] = (o_pt - c_pt, g_draws)
        say(
            f"GAP {name} ({config}_s{seed}, tau {tau:.2f}; off-policy on {d}/{sstem}, "
            f"closed loop {nd}): off-policy {o_pt:.4f} [{o_ci[0]:.4f}, {o_ci[1]:.4f}]; "
            f"closed-loop {c_pt:.4f} [{c_ci[0]:.4f}, {c_ci[1]:.4f}]; gap {o_pt - c_pt:+.4f} "
            f"[{g_ci[0]:+.4f}, {g_ci[1]:+.4f}]; |gap| {abs(o_pt - c_pt):.4f} [{a_ci[0]:.4f}, "
            f"{a_ci[1]:.4f}] ({len(order)} files, {w_off} words"
            + ("; beside, descriptive)" if name not in registered else ")")
        )
    last = len(registered)
    gl, dl = gaps[registered[-1]]
    al_lo, _al_hi = pct([abs(x) for x in dl])
    apts = [abs(gaps[n][0]) for n in registered]
    pts = [gaps[n][0] for n in registered]
    chain = " > ".join(f"|gap({i})|" for i in range(1, last + 1))
    schain = " > ".join(f"gap({i})" for i in range(1, last + 1))
    amono = all(a > b for a, b in pairwise(apts))
    smono = all(a > b for a, b in pairwise(pts))
    falsified = al_lo > BOUND
    source = "the v3 PRE-REGISTRATION" if args.v3 else "the AMENDMENT of 2026-11-30"
    say(
        f"READING (convergence, on |gap|: {source}): |gap({last})| {abs(gl):.4f}, "
        f"CI lower end {al_lo:.4f} -> "
        + ("FALSIFIED (the CI lies entirely above 0.10)" if falsified else "NOT FALSIFIED")
        + f"; the point {'at or below' if abs(gl) <= VALUE else 'above'} 0.05 (the predicted "
        + ("value reached" if abs(gl) <= VALUE else "value not reached")
        + f"); {chain}: {'yes' if amono else 'no'} "
        f"({', '.join(f'{x:.4f}' for x in apts)})"
    )
    s_lo, _s_hi = pct(dl)
    say(
        f"BESIDE (the signed gap, descriptive): gap({last}) {gl:+.4f}, CI lower end "
        f"{s_lo:+.4f}; {schain}: {'yes' if smono else 'no'} "
        f"({', '.join(f'{x:+.4f}' for x in pts)})"
    )
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
