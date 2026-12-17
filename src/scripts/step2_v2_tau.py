"""v2: choose tau off-policy on a test-clean stream's 271 held-out files (4f473db).

PRE-REGISTRATION 2026-11-30 (4f473db), tau, with Ali's answers Q1b (a), Q3
(a), A (a) and D (a):
- EACH RELABEL'S: tau(r) is chosen for M(r-1) off-policy on S(r-1)'s 271
  held-out test-clean files, under the v2 rule's tail guard (snapping is a
  property of a stream, so it does not enter an off-policy count), by step
  2's rule: on the grid 0.50, 0.51, ..., 0.99, the largest correct-committed
  fraction whose false-commit rate is at most THE LIMIT, a tie to the higher
  tau. If no tau meets it, the round stops and it goes to Ali.
- THE VERDICT'S: for each of M(3)'s three seeds, its tau chosen the same way
  on S(3)'s 271 held-out files.
- THE LIMIT: LA-2's guarded false-commit rate on the 271 files under step
  2's counting, read from the held-out anchors log (step2_anchors.py
  --corpus librispeech-test-clean --held-out ...; 90/1901 there).

COUNTING: twl.step2_count, as step 2 counts (guarded, with memory, whole
units), the model deciding by twl.step2_v2.v2_decide: its P-prefix cut at the
first fresh word ending after the hypothesis's issue time minus the tail
guard (0.3 s, asserted equal to the stream's replay setting). P is the
model's prediction on the stream's own rows (step2_train.py's features);
an unscored word has no row and no P.

A STREAM is a label directory and a file stem: S(0), step 1's test-clean,
is results/raw/commit_labels/num and librispeech-test-clean; S(r), a v2
relabel's output DIR and librispeech-test-clean.onpolicy.

VALIDITY, before any P is computed: the model's manifest's held-out files
equal --held-out's (so no fit on that split trained on the 271); the anchors
log is the held-out run over the same manifest (its sha256) and 271 files;
the stream holds the 271 files; the stream's tail guard is 0.3 s; the
stream's two label files are among those the model was fit with (its
manifest's sha256), so tau(r) is computed on S(r-1), the stream M(r-1) knows;
each seed's P on the stream's rows of the 271 files reproduces its own
held-out predictions (heldout/<config>_s<seed>.parquet, the rows of the
stream's source, to 1e-12).

Lines: per seed, the PARETO on the grid (correct-committed fraction, false-
commit rate, commits), then the TAU line: the tau chosen, its correct-
committed fraction and false-commit rate with 95 % percentile bootstrap CIs
over the 271 files (2000 resamples, seed 0), or a STOP line (exit 1).

WITH --v3 (the v3 PRE-REGISTRATION, 2026-12-08): the model is counted as the
v3 rule's committer, its eligibility by a word's centre (twl.step2_count's
by_centre: fresh and eligible when the centre lies at or after the later of
the recorded committed end and its own last commit's end). The fresh words
are the stream's own, by the rule the stream was recorded under, so that
they index its rows: by centre on a v3 stream (its header's v3 true), by
start on S(3), the v2 stream tau'(1) is chosen on for M'(0). A v3 stream is
counted only with --v3, and with --v3 a v2 stream only for M'(0)
(results/raw/step2/v2_m3). The COUNTING line states both.

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    step2_v2_tau.py --models DIR --config L15_R600_text --seeds 0 [1 2]
        --stream DIR STEM --held-out results/raw/step2/retrained/manifest.json
        --anchors results/raw/run_logs/20261130_step2_anchors_test_clean_heldout/anchors.log
        [--log FILE]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

from scripts.la_operating_point import BOOT, provenance
from scripts.step2_train import features, read_rows
from scripts.step5_common import read_set
from scripts.v3_pilot_plan import RULES
from twl.step2_count import Counts, Prepared, count_prepared, prepare_turn
from twl.step2_rules import rate
from twl.step2_v2 import GUARD_S, choose_tau, v2_decide

CORPUS = "librispeech-test-clean"
GRID = [round(0.50 + 0.01 * k, 2) for k in range(50)]
# 4f473db: M(0), the retrained model, unrefit; S(0), step 1's test-clean stream
M0 = (Path("results/raw/step2/retrained"), "L15_R600_text", 0)
S0 = (Path("results/raw/commit_labels/num"), CORPUS)
ONPOLICY_STEM = f"{CORPUS}.onpolicy"
# the v3 PRE-REGISTRATION: M'(0), v2's M(3) seed 1, whose tau'(1) is chosen on S(3)
M0_V3_DIR = Path("results/raw/step2/v2_m3")
M0_V3 = (M0_V3_DIR, "L15_R600_text", 1)
# v2's verdict taus for M(3), the pilot's 0.54 among them (seed 1)
V2_TAU_LOG = Path("results/raw/run_logs/20261201_v2_tau4/tau.log")
# Ali's STEP 5 (2026-12-17): tau re-chosen on the tau set's stream, v3's relabel 2 (M'(1) at
# tau'(2)) run on the set's files; the set and the stream as the registration names them
# (the smoke, TWL_STEP5=smoke: three tau files, its own directories; never scored)
_SMOKE = os.environ.get("TWL_STEP5") == "smoke"
STEP5_TAU_SET = Path(
    "results/raw/step5_smoke/smoke-tau3.json" if _SMOKE else "results/step5/sets/tau-dev-clean.json"
)
# the stream's maker (DECISION 4 of the step-5 registration): M'(1) seed 0 at its tau'(2)
STEP5_TAU_MAKER = (Path("results/raw/step2/v3_m1"), "L15_R600_text", 0)
STEP5_TAU_MAKER_LOG = Path("results/raw/run_logs/20261209_v3_tau2/tau.log")
STEP5_TAU_STREAM = (
    Path(f"results/raw/commit_labels/{'step5_smoke' if _SMOKE else 'step5'}/tau_onpolicy"),
    "librispeech-dev-clean.onpolicy",
)


def logged_args(text: str, script: str) -> list[str]:
    """The argv a script's log records in its first line; stops on a dirty build."""
    head = text.splitlines()[0] if text else ""
    prefix = f"# {script} build "
    if not head.startswith(prefix):
        raise SystemExit(f"not {script}'s log: {head[:60]!r}")
    build, rest = head[len(prefix) :].split("; ", 1)
    if build.endswith("-dirty"):
        raise SystemExit(f"{script}'s log is of a dirty build {build}")
    return rest.split("; ")[0].split()


def flag(argv: list[str], name: str) -> list[str]:
    """The values after --name in argv, up to the next flag."""
    if name not in argv:
        return []
    i = argv.index(name) + 1
    out = []
    while i < len(argv) and not argv[i].startswith("--"):
        out.append(argv[i])
        i += 1
    return out


def stream_of(models: Path) -> tuple[Path, str]:
    """The stream a model's tau is chosen on (4f473db): S(0) for M(0); for M(r),
    r >= 1, its latest on-policy directory, S(r)."""
    if models.resolve() == M0[0].resolve():
        return S0
    ops = json.loads((models / "manifest.json").read_text()).get("onpolicy") or []
    ops = [ops] if isinstance(ops, dict) else ops
    if not ops:
        raise SystemExit(f"{models}: no on-policy directory, and not M(0)")
    return Path(str(ops[-1]["dir"])), ONPOLICY_STEM


def relabel_header(d: Path) -> dict[str, object]:
    """A relabel's header: its jsonl's first line."""
    with (d / f"{ONPOLICY_STEM}.jsonl").open() as fh:
        h: dict[str, object] = json.loads(fh.readline())["header"]
    return h


def lineage(models: Path, r: int, config: str) -> list[Path]:
    """Stop unless models is M(r), the registered rounds' fit (4f473db): M(0) is
    the retrained model; M(r), r >= 1, was fit on M(0)'s on-policy directory
    (65d5683's) and S(1), ..., S(r) in that order, each S(j) a clean, full v2
    relabel by M(j-1)'s model file, M(j-1) itself of this lineage. Returns
    [S(1), ..., S(r)]."""
    if r == 0:
        if models.resolve() != M0[0].resolve():
            raise SystemExit(f"{models} is not M(0), {M0[0]}")
        return []
    ops = json.loads((models / "manifest.json").read_text()).get("onpolicy") or []
    ops = [ops] if isinstance(ops, dict) else ops
    dirs = [Path(str(o["dir"])) for o in ops]
    op0 = json.loads((M0[0] / "manifest.json").read_text())["onpolicy"]["dir"]
    if len(dirs) != r + 1 or dirs[0].resolve() != Path(str(op0)).resolve():
        raise SystemExit(f"{models}: on-policy directories {dirs}, not 65d5683's then S(1..{r})")
    for j, sj in enumerate(dirs[1:], 1):
        h = relabel_header(sj)
        argv = [str(x) for x in h["args"]]  # type: ignore[attr-defined]
        prev = Path(flag(argv, "--models")[0])
        seed = int(str(h["seed"]))
        mf = prev / "models" / f"{config}_s{seed}.txt"
        if (
            not h.get("v2")
            or h.get("snap") is not False  # the AMENDMENT of 2026-11-30
            or str(h["build"]).endswith("-dirty")
            or h.get("limit")
            or h.get("config") != config
            or h["model_sha256"] != sha(mf)
        ):
            raise SystemExit(f"S({j}) {sj}: not a clean, full v2 relabel by {mf}")
        if lineage(prev, j - 1, config) != dirs[1:j]:
            raise SystemExit(f"S({j}) {sj}: its model {prev} is not M({j - 1}) of this lineage")
    return dirs[1:]


def train_choice(train_log: Path, models: Path) -> tuple[str, int]:
    """A v3 round's fit (step2_train.py over every configuration, --out
    models): its CHOSEN CONFIG and MEDIAN SEED. Stops otherwise."""
    text = train_log.read_text()
    argv = logged_args(text, "step2_train.py")
    mc = re.search(r"^CHOSEN CONFIG (\S+);", text, re.M)
    ms = re.search(r"^MEDIAN SEED (\d+);", text, re.M)
    if (
        [Path(x).resolve() for x in flag(argv, "--out")] != [models.resolve()]
        or flag(argv, "--configs") != []
        or mc is None
        or ms is None
    ):
        raise SystemExit(f"{train_log}: not a fit of every configuration into {models}")
    return mc.group(1), int(ms.group(1))


def _onpolicy_dirs(m: Path) -> list[Path]:
    ops = json.loads((m / "manifest.json").read_text()).get("onpolicy") or []
    ops = [ops] if isinstance(ops, dict) else ops
    return [Path(str(o["dir"])) for o in ops]  # as recorded (relative): logs carry no home path


def v3_round(models: Path) -> int:
    """r for a model of the v3 lineage: 0 for M'(0), else the number of its
    on-policy directories past M(3)'s (lineage_v3 checks them)."""
    if models.resolve() == M0_V3_DIR.resolve():
        return 0
    return len(_onpolicy_dirs(models)) - len(_onpolicy_dirs(M0_V3_DIR))


def lineage_v3(models: Path, r: int) -> list[Path]:
    """Stop unless models is M'(r), the v3 rounds' fit (the v3 PRE-REGISTRATION,
    2026-12-08): M'(0) is v2's M(3) (results/raw/step2/v2_m3; its seed 1 runs);
    M'(r), r >= 1, was fit on M(3)'s on-policy directories in M(3)'s order and
    then S'(1), ..., S'(r), each S'(j) a clean, full v3 relabel (the rule
    RULES["v3"]) by M'(j-1)'s model file: for j = 1 M'(0)'s L15_R600_text seed
    1; after, the configuration and seed its train log chose (CHOSEN CONFIG,
    MEDIAN SEED), M'(j-1) itself of this lineage. Returns [S'(1), ..., S'(r)]."""
    if r == 0:
        if models.resolve() != M0_V3_DIR.resolve():
            raise SystemExit(f"{models} is not M'(0), {M0_V3_DIR}")
        return []

    base, dirs = _onpolicy_dirs(M0_V3_DIR), _onpolicy_dirs(models)
    if len(dirs) != len(base) + r or [x.resolve() for x in dirs[: len(base)]] != [
        x.resolve() for x in base
    ]:
        raise SystemExit(f"{models}: on-policy directories {dirs}, not M(3)'s then S'(1..{r})")
    v3s = dirs[len(base) :]
    rule = dataclasses.asdict(RULES["v3"])
    for j, sj in enumerate(v3s, 1):
        h = relabel_header(sj)
        argv = [str(x) for x in h["args"]]  # type: ignore[attr-defined]
        prev = Path(flag(argv, "--models")[0])
        config, seed = str(h["config"]), int(str(h["seed"]))
        if j == 1:
            want = (M0_V3[1], M0_V3[2])
            if h.get("train_log"):
                raise SystemExit(f"S'(1) {sj}: a train log; M'(0) is not refit")
        else:
            if not h.get("train_log"):
                raise SystemExit(f"S'({j}) {sj}: no train log for M'({j - 1})")
            want = train_choice(Path(str(h["train_log"])), prev)
        mf = prev / "models" / f"{config}_s{seed}.txt"
        if (
            not h.get("v3")
            or h.get("v2")
            or h.get("rule") != rule
            or h.get("snap") is not False
            or str(h["build"]).endswith("-dirty")
            or h.get("limit")
            or (config, seed) != want
            or h["model_sha256"] != sha(mf)
        ):
            raise SystemExit(f"S'({j}) {sj}: not a clean, full v3 relabel by {mf}")
        if [x.resolve() for x in lineage_v3(prev, j - 1)] != [x.resolve() for x in v3s[: j - 1]]:
            raise SystemExit(f"S'({j}) {sj}: its model {prev} is not M'({j - 1}) of this lineage")
    return v3s


def chosen_tau(
    tau_log: Path,
    models: Path,
    config: str,
    seed: int,
    v3: bool = False,
    step5: tuple[Path, tuple[Path, str]] | None = None,
) -> tuple[float, Path, str]:
    """A clean step2_v2_tau.py log's tau for config_s{seed}, checked: the same
    --models (resolved), no STOP line, chosen on the stream the registration
    names for that model (stream_of), and counted under the asked rule (--v3 in
    the log's arguments if and only if ``v3``). Returns the tau and that stream.
    ``step5`` (the set file, the stream): step 5's tau log, chosen with --set
    that file on that stream, in place of the model's latest on-policy one."""
    text = tau_log.read_text()
    argv = logged_args(text, "step2_v2_tau.py")
    if ("--v3" in argv) != v3:
        raise SystemExit(f"{tau_log}: counted under {'v3' if '--v3' in argv else 'v2'}, not asked")
    if [Path(x).resolve() for x in flag(argv, "--models")] != [models.resolve()]:
        raise SystemExit(f"{tau_log}: its --models is not {models}")
    if re.search(r"^STOP", text, re.M):
        raise SystemExit(f"{tau_log}: a STOP line; no tau")
    st = flag(argv, "--stream")
    want = stream_of(models) if step5 is None else step5[1]
    if step5 is not None and [Path(x).resolve() for x in flag(argv, "--set")] != [
        step5[0].resolve()
    ]:
        raise SystemExit(f"{tau_log}: not chosen with --set {step5[0]}")
    if len(st) != 2 or (Path(st[0]).resolve(), st[1]) != (want[0].resolve(), want[1]):
        raise SystemExit(f"{tau_log}: tau chosen on {st}, not on {want}")
    m = re.search(rf"^TAU {re.escape(config)}_s{seed}: tau ([0-9.]+);", text, re.M)
    if m is None:
        raise SystemExit(f"{tau_log}: no TAU line for {config}_s{seed}")
    return float(m.group(1)), want[0], want[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(vals: list[float]) -> tuple[float, float]:
    v = sorted(x for x in vals if x == x)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def load_stream(
    d: Path,
    stem: str,
    held: set[str],
    *,
    fresh_by_centre: bool = False,
    count_v3: bool = False,
    guarded: bool = True,
) -> tuple[list[str], dict[str, list[Prepared]], dict[str, np.ndarray]]:
    """A stream's held-out files: their utt ids in order, their prepared turns
    (guarded, unless ``guarded`` is False: the v3 unguarded sensitivity, on
    step 1's unguarded stream) and their rows. ``fresh_by_centre``: the
    stream's own rule for its fresh words (a v3 stream's), so that they index
    its rows; ``count_v3``: the counted committer is v3's, eligible by centre
    (Prepared.by_centre)."""
    utts = [
        u
        for u in pq.read_table(
            d / f"{stem}.utterances.parquet", columns=["utt", "turns"]
        ).to_pylist()
        if str(u["utt"]) in held
    ]
    prep = {
        str(u["utt"]): [
            dataclasses.replace(prepare_turn(t, guarded, fresh_by_centre), by_centre=count_v3)
            for t in u["turns"]
        ]
        for u in utts
    }
    r = read_rows(d, stem)
    keep = np.array([str(u) in held for u in r["utt"]], dtype=bool)
    return sorted(prep), prep, {k: v[keep] for k, v in r.items()}


def predict_p(
    models: Path, config: str, seed: int, rows: dict[str, np.ndarray], text: bool
) -> dict[str, dict[tuple[int, int, int], float]]:
    """The model's P on the rows, by utt and (turn, hyp_index, word_index)."""
    booster = lgb.Booster(model_file=str(models / "models" / f"{config}_s{seed}.txt"))
    pr = booster.predict(features(rows, text))
    p: dict[str, dict[tuple[int, int, int], float]] = defaultdict(dict)
    for u, k, h, i, q in zip(
        rows["utt"], rows["turn"], rows["hyp_index"], rows["word_index"], pr, strict=True
    ):
        p[str(u)][(int(k), int(h), int(i))] = float(q)
    return p


def counts_at(
    order: list[str],
    prep: dict[str, list[Prepared]],
    p: dict[str, dict[tuple[int, int, int], float]],
    tau: float,
) -> list[Counts]:
    """Per file, in order: the v2 rule off-policy at tau (v2_decide), counted as
    step 2 counts (with memory; guarded as the prepared turns are)."""
    out = []
    for u in order:
        c = Counts()
        for k, pt in enumerate(prep[u]):
            issued = {h: iss for h, iss, _ce, _f, _un, _al in pt.hyps}
            dec = v2_decide(
                lambda h, i, u=u, k=k: p[u].get((k, h, i)),
                tau,
                lambda h, issued=issued: issued[h],
                GUARD_S,
            )
            c.add(count_prepared(pt, dec))
        out.append(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", type=Path, required=True, help="step2_train.py's output")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--stream", nargs=2, required=True, metavar=("DIR", "STEM"))
    ap.add_argument("--held-out", type=Path, default=None, help="the split's manifest.json")
    ap.add_argument(
        "--set",
        type=Path,
        default=None,
        help="step 5 (Ali, 2026-12-17): the tau set's file, in place of --held-out; out of sample",
    )
    ap.add_argument("--anchors", type=Path, required=True, help="the held-out anchors log")
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--v3", action="store_true", help="count as the v3 rule's committer")
    args = ap.parse_args()
    build = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if args.log and build.endswith("-dirty"):
        raise SystemExit(f"build {build} is dirty: a logged run needs a clean tree")
    lines = [f"# step2_v2_tau.py build {build}; {' '.join(sys.argv[1:])}"]

    def say(line: str) -> None:
        lines.append(line)
        print(line, flush=True)

    def finish(code: int = 0) -> None:
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            args.log.write_text("\n".join(lines) + "\n")
        raise SystemExit(code)

    # ---- VALIDITY
    if (args.set is None) == (args.held_out is None):
        raise SystemExit("give --held-out (the split's) or --set (step 5's), one of them")
    corpus = CORPUS
    if args.set is not None:  # step 5: the set's files; the anchors log was run over the set
        corpus, set_uids, _set_sha = read_set(args.set)
        held = set(set_uids)
        args.held_out = args.set
    else:
        held_all = json.loads(args.held_out.read_text())["held_out"]
        mine = json.loads((args.models / "manifest.json").read_text())["held_out"]
        if sorted(mine) != sorted(held_all):
            raise SystemExit(f"{args.models}: its held-out files are not {args.held_out}'s")
        held = {str(x).split(":", 1)[1] for x in held_all if str(x).startswith(f"{CORPUS}:")}
    text = args.anchors.read_text()
    m = re.search(
        r"^ANCHORS guarded \(scored\): files (\d+);.*?LA-2 false-commit rate (\d+)/(\d+) = ",
        text,
        re.M,
    )
    if (
        m is None
        or int(m.group(1)) != len(held)
        or f"# sha256 {sha(args.held_out)} {args.held_out}" not in text
        or f"# corpus {corpus}: {len(held)} files, held out in {args.held_out}" not in text
    ):
        raise SystemExit(f"{args.anchors}: not the held-out anchors over {args.held_out}")
    bad, n = int(m.group(2)), int(m.group(3))
    limit = bad / n
    d, stem = Path(args.stream[0]), args.stream[1]
    rows_path, utts_path = d / f"{stem}.parquet", d / f"{stem}.utterances.parquet"
    replay = provenance(rows_path)["settings"]["replay"]  # type: ignore[index]
    if float(replay["tail_guard_s"]) != GUARD_S:  # type: ignore[index]
        raise SystemExit(f"the stream's tail guard is {replay['tail_guard_s']}, not {GUARD_S}")  # type: ignore[index]
    manifest = json.loads((args.models / "manifest.json").read_text())
    for f in (rows_path, utts_path, args.held_out):
        say(f"# sha256 {sha(f)} {f}")
    if args.set is not None:  # step 5: the set's relabel, never among the fit's files
        with (d / f"{stem}.jsonl").open() as fh:
            hd = json.loads(fh.readline())["header"]
        fit = set(manifest["sha256"].values())
        if (
            (d.resolve(), stem) != (STEP5_TAU_STREAM[0].resolve(), STEP5_TAU_STREAM[1])
            or args.set.resolve() != STEP5_TAU_SET.resolve()
            or hd.get("set") != [str(args.set), sha(args.set)]
            or sha(rows_path) in fit
            or sha(utts_path) in fit
            or corpus in manifest.get("corpora", [])
        ):
            raise SystemExit(f"{d}/{stem}: not step 5's tau stream of {args.set}, out of sample")
        mk_dir, mk_cfg, mk_seed = STEP5_TAU_MAKER
        mk_file = mk_dir / "models" / f"{mk_cfg}_s{mk_seed}.txt"
        mk_tau, _md, _ms = chosen_tau(STEP5_TAU_MAKER_LOG, mk_dir, mk_cfg, mk_seed, v3=True)
        if (
            hd.get("model_sha256") != sha(mk_file)
            or float(str(hd.get("tau"))) != mk_tau
            or not hd.get("v3")
        ):
            raise SystemExit(
                f"{d}/{stem}: not made by {mk_file} at {mk_tau} under v3 (its header: "
                f"{hd.get('model_file')}, tau {hd.get('tau')}, v3 {hd.get('v3')})"
            )
        say(
            f"VALIDITY (step 5) the stream's maker: {mk_file} (sha256 {sha(mk_file)}) at tau "
            f"{mk_tau}, as {STEP5_TAU_MAKER_LOG} chose it, under v3 (the relabel's header)"
        )
    else:
        for f in (rows_path, utts_path):
            if manifest["sha256"].get(str(f)) != sha(f):
                raise SystemExit(f"{f}: not among the files {args.models} was fit with")
    ops = manifest.get("onpolicy") or []
    ops = [ops] if isinstance(ops, dict) else ops
    source = next((str(o["source"]) for o in ops if Path(str(o["dir"])) == d), "step1")
    st_header = provenance(rows_path).get("onpolicy") or {}
    stream_v3 = bool(st_header.get("v3"))  # type: ignore[union-attr]
    if stream_v3 and not args.v3:
        raise SystemExit(f"{d}/{stem}: a v3 stream, counted only with --v3")
    if args.v3 and not stream_v3 and args.models.resolve() != M0_V3_DIR.resolve():
        raise SystemExit(f"--v3 on a v2 stream is for M'(0) ({M0_V3_DIR}) only")
    if args.v3:  # v2's tau logs carry no such line
        say(
            "COUNTING: v3, eligible by centre; the stream's fresh words by "
            f"{'centre' if stream_v3 else 'start'}, as it was recorded"
        )
    order, prep, rows = load_stream(d, stem, held, fresh_by_centre=stream_v3, count_v3=args.v3)
    if len(order) != len(held):
        raise SystemExit(f"the stream holds {len(order)} of the {len(held)} held-out files")
    if args.set is not None:
        say(
            f"VALIDITY (step 5): {len(order)} {corpus} files of {args.set} in the stream "
            f"{d}/{stem}, the set's relabel (its header names the set and its sha256); the "
            f"stream's label files and corpus are not among {args.models}'s; THE LIMIT, LA-2 on "
            f"them (step 1's stream, {args.anchors}): {bad}/{n} = {limit:.4f}; tail guard "
            f"{GUARD_S} s"
        )
    else:
        say(
            f"VALIDITY: {args.models}'s held-out files are {args.held_out}'s; {len(order)} "
            f"held-out {CORPUS} files in the stream {d}/{stem}; THE LIMIT, LA-2 on them (step "
            f"1's stream, {args.anchors}): {bad}/{n} = {limit:.4f}; tail guard {GUARD_S} s"
        )

    cfg = next(c for c in manifest["configs"] if c["name"] == args.config)
    rng = random.Random(0)
    dr = [[rng.randrange(len(order)) for _ in order] for _ in range(BOOT)]
    for seed in args.seeds:
        p = predict_p(args.models, args.config, seed, rows, bool(cfg["text"]))
        if args.set is not None:  # step 5: no held-out predictions exist for these files
            mf = args.models / "models" / f"{args.config}_s{seed}.txt"
            say(
                f"VALIDITY {args.config}_s{seed} (step 5): {mf} (sha256 {sha(mf)}); P by "
                "predict_p, the path every v3 tau log used; no held-out prediction to reproduce"
            )
        else:
            ho = [
                r
                for r in pq.read_table(
                    args.models / "heldout" / f"{args.config}_s{seed}.parquet"
                ).to_pylist()
                # the first model's held-out files predate the source column: step 1's rows only
                if r.get("source", "step1") == source and str(r["key"]).split(":", 1)[1] in held
            ]
            worst = max(
                (
                    abs(
                        float(r["p"])
                        - p[str(r["key"]).split(":", 1)[1]][
                            (int(r["turn"]), int(r["hyp_index"]), int(r["word_index"]))
                        ]
                    )
                    for r in ho
                ),
                default=0.0,
            )
            if not ho or worst > 1e-12:
                raise SystemExit(f"seed {seed}: P differs from its held-out predictions by {worst}")
            say(
                f"VALIDITY {args.config}_s{seed}: the stream's files are among those it was fit "
                f"with (source {source}); its P on the stream reproduces its {len(ho)} held-out "
                f"predictions of that source (largest difference {worst:.1e})"
            )
        per_tau: dict[float, list[Counts]] = {}
        points = []
        for tau in GRID:
            per_file = counts_at(order, prep, p, tau)
            per_tau[tau] = per_file
            words = sum(c.words for c in per_file)
            corr = sum(c.correct_words for c in per_file)
            com = sum(c.commits for c in per_file)
            cc = sum(c.correct_commits for c in per_file)
            # no commits: the rate is undefined (NaN) and meets no limit (step 2's rule)
            ccf, fcr = corr / words, rate(cc, com)
            points.append((tau, ccf, fcr))
            say(
                f"PARETO {args.config}_s{seed} tau {tau:.2f}: correct-committed {corr}/{words} = "
                f"{ccf:.4f}; false-commit rate {com - cc}/{com} = {fcr:.4f}"
            )
        tau_star = choose_tau(points, limit)
        if tau_star is None:
            say(
                f"STOP {args.config}_s{seed}: no tau on the grid meets THE LIMIT {limit:.4f}; "
                "the round stops and it goes to Ali (D (a))"
            )
            finish(1)
        fc = per_tau[tau_star]  # type: ignore[index]
        ccf_b = [
            sum(fc[i].correct_words for i in dd) / max(1, sum(fc[i].words for i in dd)) for dd in dr
        ]
        fcr_b = [
            1 - sum(fc[i].correct_commits for i in dd) / sum(fc[i].commits for i in dd)
            if sum(fc[i].commits for i in dd)
            else float("nan")
            for dd in dr
        ]
        t, ccf, fcr = next(x for x in points if x[0] == tau_star)
        (c_lo, c_hi), (f_lo, f_hi) = pct(ccf_b), pct(fcr_b)
        com = sum(c.commits for c in fc)
        say(
            f"TAU {args.config}_s{seed}: tau {t:.2f}; correct-committed {ccf:.4f} [{c_lo:.4f}, "
            f"{c_hi:.4f}]; false-commit rate {fcr:.4f} [{f_lo:.4f}, {f_hi:.4f}] ({com} commits); "
            f"THE LIMIT {limit:.4f}; {len(order)} files"
        )
        if args.v3 and not stream_v3:
            v2_tau, _sd, _ss = chosen_tau(V2_TAU_LOG, args.models, args.config, seed)
            say(
                f"BESIDE {args.config}_s{seed}: the pilot's tau {v2_tau:.2f}, chosen with v2's "
                f"counting ({V2_TAU_LOG}); tau'(1) is the TAU line's"
            )
    finish(0)


if __name__ == "__main__":
    main()
