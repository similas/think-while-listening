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
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

from scripts.la_operating_point import BOOT
from scripts.step2_closed_loop_score import recorded
from scripts.step2_v2_tau import (
    CORPUS,
    M0,
    ONPOLICY_STEM,
    chosen_tau,
    counts_at,
    lineage,
    load_stream,
    logged_args,
    predict_p,
    sha,
    stream_of,
)
from twl.step2_count import Counts, count_turn, la2_decide

REGISTERED = ("M(1)", "M(2)", "M(3)")
BOUND, VALUE = 0.10, 0.05


def pct(vals: list[float]) -> tuple[float, float]:
    v = sorted(x for x in vals if x == x)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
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

    names = [g[0] for g in args.gap]
    if [n for n in names if n in REGISTERED] != list(REGISTERED) or len(set(names)) != len(names):
        raise SystemExit(f"--gap names {names}: M(1), M(2), M(3) in order, each once")
    held_all = json.loads(args.held_out.read_text())["held_out"]
    held = {str(x).split(":", 1)[1] for x in held_all if str(x).startswith(f"{CORPUS}:")}
    rng = random.Random(0)
    draws: list[list[int]] | None = None
    gaps: dict[str, tuple[float, list[float]]] = {}
    words_ref: int | None = None
    for name, models_s, seed_s, sdir, sstem, ndir in args.gap:
        models, seed, d, nd = Path(models_s), int(seed_s), Path(sdir), Path(ndir)
        r_idx = int(name[2:-1])  # "M(r)"
        lineage(models, r_idx, args.config)
        manifest = json.loads((models / "manifest.json").read_text())
        if sorted(manifest["held_out"]) != sorted(held_all):
            raise SystemExit(f"{name}: {models}'s held-out files are not the split's")
        want = stream_of(models)
        if (d.resolve(), sstem) != (want[0].resolve(), want[1]):
            raise SystemExit(f"{name}: off-policy on {d}/{sstem}, not on {want}")
        model_file = models / "models" / f"{args.config}_s{seed}.txt"
        jl = nd / f"{ONPOLICY_STEM}.jsonl"
        with jl.open() as fh:
            h = json.loads(fh.readline())["header"]
        if (
            not h.get("v2")
            or str(h["build"]).endswith("-dirty")
            or h.get("limit")
            or h["model_sha256"] != sha(model_file)
            or int(h["seed"]) != seed
            or h["config"] != args.config
        ):
            raise SystemExit(f"{name}: {jl} is not a clean, full v2 relabel by {model_file}")
        tau = float(h["tau"])
        # the registration's VALIDITY: tau reproduced from its log (on the stream the
        # registration names), the seed the round's model
        tau_c, _sd, _ss = chosen_tau(Path(str(h["tau_log"])), models, args.config, seed)
        if tau_c != tau:
            raise SystemExit(f"{name}: the relabel's tau {tau}, its tau log's {tau_c}")
        if h.get("train_log"):
            trl = Path(str(h["train_log"])).read_text()
            ms = re.search(r"^MEDIAN SEED (\d+);", trl, re.M)
            targ = logged_args(trl, "step2_train.py")
            if ms is None or int(ms.group(1)) != seed or "--out" not in targ:
                raise SystemExit(f"{name}: {h['train_log']} does not name seed {seed}")
        elif (models.resolve(), seed) != (M0[0].resolve(), M0[2]):
            raise SystemExit(f"{name}: no train log, and not M(0)")
        # the off-policy side: M at tau on the stream tau was chosen on
        order, prep, rows = load_stream(d, sstem, held)
        cfg = next(c for c in manifest["configs"] if c["name"] == args.config)
        p = predict_p(models, args.config, seed, rows, bool(cfg["text"]))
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
                c.add(count_turn(t, la2_decide(recorded(t)), guarded=True, memory=True))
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
            f"GAP {name} ({args.config}_s{seed}, tau {tau:.2f}; off-policy on {d}/{sstem}, "
            f"closed loop {nd}): off-policy {o_pt:.4f} [{o_ci[0]:.4f}, {o_ci[1]:.4f}]; "
            f"closed-loop {c_pt:.4f} [{c_ci[0]:.4f}, {c_ci[1]:.4f}]; gap {o_pt - c_pt:+.4f} "
            f"[{g_ci[0]:+.4f}, {g_ci[1]:+.4f}]; |gap| {abs(o_pt - c_pt):.4f} [{a_ci[0]:.4f}, "
            f"{a_ci[1]:.4f}] ({len(order)} files, {w_off} words"
            + ("; beside, descriptive)" if name not in REGISTERED else ")")
        )
    g3, d3 = gaps["M(3)"]
    a3_lo, _a3_hi = pct([abs(x) for x in d3])
    apts = [abs(gaps[n][0]) for n in REGISTERED]
    amono = apts[0] > apts[1] > apts[2]
    falsified = a3_lo > BOUND
    say(
        f"READING (convergence, on |gap|: the AMENDMENT of 2026-11-30): |gap(3)| {abs(g3):.4f}, "
        f"CI lower end {a3_lo:.4f} -> "
        + ("FALSIFIED (the CI lies entirely above 0.10)" if falsified else "NOT FALSIFIED")
        + f"; the point {'at or below' if abs(g3) <= VALUE else 'above'} 0.05 (the predicted "
        + ("value reached" if abs(g3) <= VALUE else "value not reached")
        + f"); |gap(1)| > |gap(2)| > |gap(3)|: {'yes' if amono else 'no'} "
        f"({', '.join(f'{x:.4f}' for x in apts)})"
    )
    pts = [gaps[n][0] for n in REGISTERED]
    s_lo, _s_hi = pct(d3)
    say(
        f"BESIDE (the signed gap, descriptive): gap(3) {g3:+.4f}, CI lower end {s_lo:+.4f}; "
        f"gap(1) > gap(2) > gap(3): {'yes' if pts[0] > pts[1] > pts[2] else 'no'} "
        f"({', '.join(f'{x:+.4f}' for x in pts)})"
    )
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
