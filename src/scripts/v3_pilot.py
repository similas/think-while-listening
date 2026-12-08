"""The v3 lookback pilot: one closed loop over 20 held-out test-clean files, one rule.

Ali, 2026-12-03 (NOTES "2026-12-03 — DECISIONS on 02cc328 (Ali)"): "Pilot
first, no registration needed, descriptive: 20 held-out test-clean files, M(3)
seed 1 at τ 0.54, v2 rule vs v3 rule, same files". THE V3 RULE: "each
hypothesis decodes from max(0, committed_end - L), L = 1.0 s; words whose
centre lies before committed_end are discarded; the tail guard stays;
everything else as v2." (Ali's minus sign written "-"). A measured run under
the freeze-lift entry that names it; the run skill's launcher, the box quiet.
Each arm is one invocation: ``--rule v2``, then ``--rule v3``, the order
that entry fixes.

THE FILES: v3_pilot_plan.pilot_files, 20 of the 271 held-out test-clean
files of M(3)'s training manifest, drawn by seed 0. ``--list-files`` prints
them and exits, running nothing.

What it does, per file and per turn as step 1 recorded it (the same origin,
open, endpoint and final, read from step 1's label file, reused, not
re-decoded): the live hypothesis path replayed (twl.label_replay.replay, the
deployed settings, the runaway guard on), with M(3) committing under the v2
rule at tau (twl.closed_loop.ModelCommitter, tail_cut on, snap off) and, for
v3, the lookback (replay's lookback_s = 1.0, ModelCommitter's
fresh_by_centre) with the options v3_pilot_plan.RULES sets. tiny decodes through
twl.stt_engine.transcribe_words_segmented, as the v2 loops did, so each word
carries its segment for the offers' contexts (twl.step2_stops). Each turn's
records are checked against the arm's rule as it is decoded
(twl.step2_v2.check_turn, with the lookback for v3); the first departure
stops the run (a STOP line, exit 1).

THE BOARD and the abort record as in step2_closed_loop.py: tj, swap used, the
power mode and the clocks at the start; tj and the swap traffic on every
progress line; the totals at the end; no start at tj 65 C or above. The
replay's clock is simulated, so wall time, clocks and swap enter no number.

VALIDITY, before the first decode: a clean build; tau is the one
step2_v2_tau.py's log chose for this model (as the v2 loops checked it); the
replay settings and the hypothesis model are step 1's for test-clean, with
the guard on, and the tail guard the v2 rule's 0.3 s; step 1's label files
for test-clean have the sha256 M(3)'s training manifest records; the model
reproduces its scored P on every selection-set row through this script's
feature path; the 20 files are held out and in step 1's label file; the
corpus files' sha256.

Writes --out/pilot.jsonl: a header (its rule, lookback, options and files),
then one record per file (its turns, every hypothesis with its words, P,
stop, guard and committed indices, under v3 its decode start, prompt and
discarded and deduped words, and the final's words). v3_pilot_score.py
reads both arms.

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    v3_pilot.py --models results/raw/step2/v2_m3 --config L15_R600_text --seed 1
        --tau 0.54 --tau-log results/raw/run_logs/20261201_v2_tau4/tau.log
        --rule v2 --out results/raw/step2/v3_pilot_v2 [--log FILE] [--limit N]
    v3_pilot.py --models results/raw/step2/v2_m3 --list-files
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import pyarrow.parquet as pq

from scripts.commit_labels import (
    CONFIG,
    REPO,
    RUN_LOCK,
    hold_run_lock,
    model_identity,
    open_corpus,
    replay_settings,
    turn_audio,
    verify_files,
)
from scripts.la_operating_point import provenance
from scripts.step2_closed_loop import predictor, sha
from scripts.step2_v2_tau import chosen_tau
from scripts.v3_pilot_plan import CORPUS, FILES_SEED, RULES, pilot_files
from twl import clocks
from twl.closed_loop import ModelCommitter
from twl.commit import Word
from twl.config import load_config
from twl.label_replay import replay
from twl.provenance import nvpmodel_mode
from twl.step2_v2 import GUARD_S, check_turn
from twl.stt_engine import load_pinned, transcribe_words_segmented
from twl.survival_labels import HypWord
from twl.telemetry import read_swaps, read_tj_c, read_vmstat

SEL = "mqa-single_step"
SELECTION_FROM = 20
LABELS = Path("results/raw/commit_labels/num")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--list-files", action="store_true", help="print the 20 files and exit")
    p.add_argument("--config")
    p.add_argument("--seed", type=int)
    p.add_argument("--tau", type=float)
    p.add_argument("--tau-log", type=Path)
    p.add_argument("--rule", choices=sorted(RULES))
    p.add_argument("--out", type=Path)
    p.add_argument("--corpora", type=Path, default=Path.home() / "corpora")
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--limit", type=int, default=0, help="the first N files only: a smoke test")
    args = p.parse_args()
    manifest = json.loads((args.models / "manifest.json").read_text())
    files = pilot_files(manifest["held_out"])
    if args.list_files:
        print("\n".join(files))
        return
    needed = ("config", "seed", "tau", "tau_log", "rule", "out")
    if any(getattr(args, k) is None for k in needed):
        raise SystemExit(f"a run needs --{', --'.join(k.replace('_', '-') for k in needed)}")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    build = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if build.endswith("-dirty"):
        raise SystemExit(f"build {build} is dirty: a measured run needs a clean tree")
    out_file = args.out / "pilot.jsonl"
    if out_file.exists():
        raise SystemExit(f"{out_file} exists: a pilot arm is not repeated or resumed")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("")

    def say(line: str) -> None:
        print(line, flush=True)
        if args.log:
            with args.log.open("a") as fh:
                fh.write(line + "\n")

    def stop(why: str) -> None:
        say(f"STOP: {why}")
        raise SystemExit(1)

    def swap_io() -> tuple[int, int]:
        vm = read_vmstat(("pswpin", "pswpout"))
        return vm.get("pswpin", 0), vm.get("pswpout", 0)

    rule = RULES[args.rule]
    lookback = rule.lookback_s
    say(f"# v3_pilot.py build {build}; {' '.join(sys.argv[1:])}")
    tj0 = read_tj_c()
    si0, so0 = swap_io()
    say(
        f"BOARD start: tj {tj0:.1f} C; swap used {sum(read_swaps().used_mb.values()):.0f} MB; "
        f"{nvpmodel_mode()}; clocks {'pinned' if clocks.pinned() else 'not pinned'}; the "
        "replay's clock is simulated, so wall time, clocks and swap enter no number"
    )
    if tj0 >= 65.0:
        stop(f"tj {tj0:.1f} C at the start (the limit is 65 C)")
    lock_fd = hold_run_lock(REPO / RUN_LOCK)  # the fence, both ways

    # ---- VALIDITY, before the first decode
    tau_c, st_dir, st_stem = chosen_tau(args.tau_log, args.models, args.config, args.seed)
    if tau_c != args.tau:
        stop(f"{args.tau_log} chose tau {tau_c} for {args.config}_s{args.seed}, not {args.tau}")
    say(
        f"VALIDITY tau: {args.tau_log} chose {tau_c} for {args.config}_s{args.seed} on "
        f"{st_dir}/{st_stem}"
    )
    cfg = load_config(CONFIG)
    settings = dataclasses.replace(replay_settings(cfg), runaway_guard=True)
    rows_path, utts_path = LABELS / f"{CORPUS}.parquet", LABELS / f"{CORPUS}.utterances.parquet"
    prov = provenance(rows_path)
    mine = {k: v for k, v in dataclasses.asdict(settings).items() if k != "runaway_guard"}
    theirs = {k: v for k, v in prov["settings"]["replay"].items() if k != "runaway_guard"}  # type: ignore[index,union-attr]
    if mine != theirs:
        stop(f"replay settings {mine} differ from step 1's {theirs}")
    tiny_name = cfg.stt.partial_model or "tiny"
    if model_identity(tiny_name) != prov["settings"]["models"]["hypothesis"]:  # type: ignore[index]
        stop("tiny is not the model step 1 used")
    if settings.tail_guard_s != GUARD_S:
        stop(f"the replay's tail guard {settings.tail_guard_s} is not the v2 rule's {GUARD_S}")
    say(f"VALIDITY replay: step 1's {CORPUS} settings and hypothesis model, guard on: {mine}")
    source_sha = {str(f): sha(f) for f in (rows_path, utts_path)}
    for f, h in source_sha.items():
        if manifest["sha256"].get(f) != h:
            stop(f"{f}: sha256 {h}, not the {manifest['sha256'].get(f)} the model trained on")
    say("VALIDITY step 1's label files: the sha256 the training manifest records")
    cfg_of = {c["name"]: c for c in manifest["configs"]}
    if args.config not in cfg_of or args.seed not in manifest["seeds"]:
        stop(f"{args.config} seed {args.seed} is not in the manifest")
    model_file = args.models / "models" / f"{args.config}_s{args.seed}.txt"
    booster = lgb.Booster(model_file=str(model_file))
    predict = predictor(booster, bool(cfg_of[args.config]["text"]))
    sel_rows = [
        r
        for r in pq.read_table(LABELS / f"{SEL}.parquet").to_pylist()
        if int(str(r["utt"]).split(":")[-1]) >= SELECTION_FROM
    ]
    scored = {
        (str(r["utt"]), int(r["turn"]), int(r["hyp_index"]), int(r["word_index"])): float(r["p"])
        for r in pq.read_table(
            args.models / "preds" / f"{args.config}_s{args.seed}.parquet"
        ).to_pylist()
        if r["corpus"] == SEL
    }
    worst = max(
        abs(q - scored[(str(r["utt"]), int(r["turn"]), int(r["hyp_index"]), int(r["word_index"]))])
        for r, q in zip(sel_rows, predict(sel_rows), strict=True)
    )
    if worst > 1e-9:
        stop(f"the model's P through this feature path differs from its scored P by {worst}")
    say(
        f"VALIDITY model: {model_file} (sha256 {sha(model_file)}) reproduces its scored P on "
        f"{len(sel_rows)} selection-set rows (largest difference {worst:.1e})"
    )
    utts = {
        f"{CORPUS}:{u['utt']}": u
        for u in pq.read_table(utts_path, columns=["utt", "turns"]).to_pylist()
    }
    missing = [k for k in files if k not in utts]
    if missing:
        stop(f"not in step 1's label file: {missing}")
    say(f"VALIDITY files: {len(files)} held-out {CORPUS} files (seed {FILES_SEED}): {files}")
    corpus = open_corpus(CORPUS, args.corpora)
    verify_files(args.corpora, corpus.files)
    say("VALIDITY corpus: the files' sha256 verified")
    if args.limit:
        files = files[: args.limit]
        say(f"SMOKE: the first {len(files)} files only; the scorer refuses this run")
    by_uid = {str(utts[k]["utt"]): utts[k] for k in files}

    # ---- THE RUN
    cpus = list(cfg.stt.partial_cpus or cfg.stt.cpu_affinity)
    tiny = load_pinned(tiny_name, cfg.stt.partial_cpu_threads, cpus, cfg.stt.compute_type)
    lang = cfg.stt.language

    def decode_hyp(buf, base_s, prompt):  # type: ignore[no-untyped-def]
        seg, wordless = transcribe_words_segmented(
            tiny, buf, language=lang, base_s=base_s, initial_prompt=prompt
        )
        return [
            HypWord(Word(t, s0, s1), pr, alp, nsp, segment=k) for t, s0, s1, pr, alp, nsp, k in seg
        ], wordless

    args.out.mkdir(parents=True, exist_ok=True)
    header = {
        "build": build,
        "args": sys.argv[1:],
        "rule": args.rule,
        "lookback_s": lookback,
        "rule_options": dataclasses.asdict(rule),
        "corpus": CORPUS,
        "files": files,
        "limit": args.limit,
        "settings": dataclasses.asdict(settings),
        "model_file": str(model_file),
        "model_sha256": sha(model_file),
        "config": args.config,
        "seed": args.seed,
        "tau": args.tau,
        "tau_log": str(args.tau_log),
        "snap": False,
        "label_files_sha256": source_sha,
    }
    say(
        f"RULE {args.rule}: lookback {lookback} s; prompt before the decode start "
        f"{rule.prompt_before_start}; dedup up to {rule.dedup_max_n} words; tail guard "
        f"{GUARD_S} s; tau {args.tau}"
    )
    t_run = time.monotonic()
    tj_max, done = tj0, 0
    try:
        with out_file.open("w") as fh:
            fh.write(json.dumps({"header": header}) + "\n")
            for uid, pcm in corpus.stream(set(by_uid)):
                u = by_uid[uid]
                turn_recs = []
                for k, t in enumerate(u["turns"]):
                    final = [
                        Word(str(w["text"]), float(w["start_s"]), float(w["end_s"]))
                        for w in t["final_words"]
                    ]
                    m = ModelCommitter(
                        predict=predict,
                        tau=args.tau,
                        tail_guard_s=settings.tail_guard_s,
                        tail_cut=True,
                        snap=False,
                        fresh_by_centre=lookback > 0,
                    )
                    res = replay(
                        turn_audio(pcm, float(t["origin_s"]), float(t["endpoint_s"])),
                        final,
                        decode_hyp,
                        settings,
                        float(t["endpoint_s"]) - float(t["origin_s"]),
                        open_s=float(t["opens_s"]) - float(t["origin_s"]),
                        model=m,
                        lookback_s=lookback,
                        prompt_before_start=rule.prompt_before_start,
                        dedup_max_n=rule.dedup_max_n,
                    )
                    try:  # the arm's rule, per turn as it is decoded
                        check_turn(
                            {"hyps": res.hyps},
                            args.tau,
                            settings.tail_guard_s,
                            settings.runaway_guard,
                            lookback_s=lookback,
                            initial_prompt=settings.use_initial_prompt,
                            prompt_before_start=rule.prompt_before_start,
                            dedup_max_n=rule.dedup_max_n,
                        )
                    except ValueError as e:
                        stop(f"{uid} turn {k}: not the {args.rule} rule's: {e}")
                    turn_recs.append(
                        {
                            "origin_s": t["origin_s"],
                            "opens_s": t["opens_s"],
                            "endpoint_s": t["endpoint_s"],
                            "final_words": t["final_words"],
                            "hyps": res.hyps,
                            "rows": len(res.rows),
                        }
                    )
                fh.write(json.dumps({"utt": f"{CORPUS}:{uid}", "turns": turn_recs}) + "\n")
                fh.flush()
                done += 1
                tj = read_tj_c()
                tj_max = max(tj_max, tj)
                si, so = swap_io()
                say(
                    f"  {done}/{len(files)} files in {time.monotonic() - t_run:.0f} s; tj "
                    f"{tj:.1f} C (max {tj_max:.1f}); swap traffic pswpin +{si - si0}, "
                    f"pswpout +{so - so0}"
                )
    except BaseException as e:  # the abort record before the abort
        if not (isinstance(e, SystemExit) and e.code == 1):  # a STOP line is its own record
            say(f"ABORTED: {type(e).__name__}: {e}; files written so far are in {out_file}")
        raise
    tj1 = read_tj_c()
    si1, so1 = swap_io()
    say(
        f"DONE: {done} files, rule {args.rule}, in {time.monotonic() - t_run:.0f} s; tj max "
        f"{max(tj_max, tj1):.1f} C, now {tj1:.1f} C; swap used "
        f"{sum(read_swaps().used_mb.values()):.0f} MB; swap traffic since the start pswpin "
        f"+{si1 - si0}, pswpout +{so1 - so0}; {out_file}"
    )
    del lock_fd


if __name__ == "__main__":
    main()
