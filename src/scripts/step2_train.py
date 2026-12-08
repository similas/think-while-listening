"""Step 2: train the learned committer (Model B, gradient-boosted trees): primary or secondary.

PRE-REGISTRATION 2026-11-24 (345efad), AMENDMENT 2439df4: every choice here is
declared there, before any fit.
- Training corpora (Ali's text, the primary model): librispeech-test-clean,
  librispeech-test-other and peoples-speech label rows (results/raw/
  commit_labels/num), label_num 0 or 1, the guard's hypotheses dropped
  (decision 5: twl.runaway on the hypothesis's words, h counted over the
  offered hypotheses as twl.step2_count does).
- Held-out split (amendment item 1): ids f"{corpus}:{utt}" for every distinct
  utt in the three label-row files; held = random.Random(0).sample(sorted(ids),
  round(0.1 * n)); every configuration and seed trains on the rest.
- Configurations (amendment item 4): the 2 x 2 x 2 grid of num_leaves 15 or
  63, 200 or 600 rounds, and the word's text (text_hash % 1024, floor modulo,
  categorical) as a feature or not; learning rate 0.05, min_data_in_leaf 200,
  feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, lambda_l2 1.0,
  deterministic, force_col_wise, 4 threads; seeds 0, 1, 2; the last
  checkpoint (a fixed number of rounds, no early stopping).
- Predictions (amendment item 5): the held-out training files, the selection
  set (single_step items 20 and up) and the digit sets; none on multi_step.
- The retrained model (AMENDMENT 2026-11-24, "the retrained model's verdict is
  decided by one guarded closed loop", item 1), with --onpolicy DIR: the
  on-policy rows of LibriSpeech test-clean (step2_relabel.py's
  librispeech-test-clean.onpolicy.parquet and .utterances.parquet in DIR) are
  added to all the rows above, label 0/1, the guard's hypotheses dropped
  (guarded_out on the relabel's utterances file), keyed as
  f"librispeech-test-clean:{utt}". They add no file to the split: a file
  outside step 1's test-clean stops the fit. Their rows of held-out files are
  held out. Their sha256 enter the manifest with the others. Until the first
  commit in either stream the two streams coincide, so some on-policy rows
  duplicate step 1's test-clean rows (NOTES, RECORDED BEFORE ANY RETRAINED
  FIT): the DUPLICATES line counts them (twl.step2_rows.duplicates), all and
  held out, and any with the same inputs but another label, before the fit;
  they are kept, as decision 2 (b) (i) adds the rows to all of step 1's.
- The secondary model (AMENDMENT 2026-11-24, c0c9c32, items 1, 2 and 4), with
  --secondary: the three corpora above plus mqa-multi_step's label rows, the
  1322 unsealed files, keyed f"mqa-multi_step:{utt}". Before any row is read,
  every multi_step file is checked against the seal (results/raw/spoken_mqa/
  multi_step_fresh80-seed20261118.json, twl.seal): one of the sealed 80
  stops the fit. Everything else is the primary's: the configurations,
  seeds, features and settings, the guard's hypotheses dropped, and the
  split rule, now over the four corpora. Held-out predictions include the
  held-out multi_step files (item 4); none is written on the sealed 80. Not
  with --onpolicy.

- v2's rounds (PRE-REGISTRATION 2026-11-30, 4f473db, Q1 (a) and A (a)):
  --onpolicy may be given more than once, each DIR a relabel's output (the
  retrained model's, 65d5683, then each v2 round's), all added, each read as
  above (no file added to the split; its held-out files' rows held out), its
  rows' source "onpolicy" for the first DIR and "onpolicy<j>" for the j-th
  after it; --configs NAME fits only the named configurations (v2: the
  configuration fixed at L15_R600_text); --split-of MANIFEST stops the fit
  unless its held-out files equal MANIFEST's (v2: the retrained model's, so
  the 271 held-out test-clean files stay held out). With one configuration,
  each seed's held-out log-loss over every held-out row is printed, and the
  MEDIAN SEED line names the seed whose log-loss is the median of the three
  (M(r), the round's model). REPEATED (Ali's 3 (a), 2026-11-30;
  descriptive): per on-policy DIR, how many of its kept rows equal, at the
  same position (utt, turn, hyp_index, word_index), a kept row of an EARLIER
  source of test-clean (step 1's rows, or an earlier DIR), with the same
  label, text_hash and every feature bit for bit (twl.step2_rows.duplicates
  against each earlier source in turn), all and held out: the rows that
  recur round after round before a turn's first commit, and so weigh more.

- v3's rounds (PRE-REGISTRATION of v3, 2026-12-08; Ali's "configuration by
  held-out log-loss"): the same, but every declared configuration is fit
  (no --configs), and the CHOSEN CONFIG line names the one with the lowest
  held-out log-loss averaged over its three seeds, a tie to the first
  declared (step 2's rule, its AMENDMENT of 2026-11-24, item 1); the MEDIAN
  SEED line then names that configuration's median seed (M'(r)). With one
  configuration there is no CHOSEN CONFIG line, as in v2. The fits of every
  configuration made before v3 (step 2's, the retrained model's) logged
  neither line; a rerun of one now prints both.

Writes, under --out: manifest.json; models/<config>_s<seed>.txt;
heldout/<config>_s<seed>.parquet (source, key, turn, hyp_index, word_index,
label, p; source "step1" or "onpolicy", since the two share keys);
preds/<config>_s<seed>.parquet (corpus, utt, turn, hyp_index, word_index, p).

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    step2_train.py --out results/raw/step2/primary
                   [--labels results/raw/commit_labels/num] [--onpolicy DIR ...]
                   [--configs NAME ...] [--split-of MANIFEST] [--log FILE]
    step2_train.py --out results/raw/step2/secondary --secondary [--log FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from twl.runaway import runaway_reason
from twl.seal import check_unsealed, sealed_indices
from twl.step2_count import words_of
from twl.step2_rows import duplicates

TRAIN = ("librispeech-test-clean", "librispeech-test-other", "peoples-speech")
SEL = "mqa-single_step"
SELECTION_FROM = 20
DIGITS = ("mqa-short_digit", "mqa-long_digit")
ONPOLICY = "librispeech-test-clean"  # the relabelled corpus (Ali's decision 2 on 54fce21)
ONPOLICY_STEM = f"{ONPOLICY}.onpolicy"
MULTI = "mqa-multi_step"  # the secondary's in-domain corpus (c0c9c32 item 1)
SEAL_FILE = Path("results/raw/spoken_mqa/multi_step_fresh80-seed20261118.json")
SEAL_PREFIX = "multi_step_reasoning"
LABEL = "label_num"
NUMERIC = (
    "pos_from_end_s",
    "word_dur_s",
    "logprob",
    "no_speech_prob",
    "partials_seen",
    "agreed_prev",
    "la2_commit",
    "buffer_s",
    "since_commit_s",
    "seg_avg_logprob",
    "num_unit",
)
TEXT_BUCKETS = 1024
SEEDS = (0, 1, 2)
BASE_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}
CONFIGS = [
    {
        "name": f"L{leaves}_R{rounds}_{'text' if text else 'notext'}",
        "num_leaves": leaves,
        "rounds": rounds,
        "text": text,
    }
    for leaves in (15, 63)
    for rounds in (200, 600)
    for text in (False, True)
]
COLUMNS = ["utt", "turn", "hyp_index", "word_index", LABEL, "text_hash", *NUMERIC]


def chosen_config(
    logloss: dict[str, float], names: list[str], seeds: tuple[int, ...] | list[int]
) -> tuple[str, dict[str, float]]:
    """The configuration with the lowest held-out log-loss averaged over its
    seeds, a tie to the first in `names` (step 2's rule, its AMENDMENT of
    2026-11-24, item 1; v3's rounds re-choose it each fit)."""
    means = {n: sum(logloss[f"{n}_s{sd}"] for sd in seeds) / len(seeds) for n in names}
    best = min(means.values())
    return next(n for n in names if means[n] == best), means


def median_seed(ll: dict[int, float]) -> int:
    """The seed whose held-out log-loss is the median of the three (a tie by seed)."""
    ranked = sorted(ll, key=lambda sd: (ll[sd], sd))
    return ranked[len(ranked) // 2]


def guarded_out(labels: Path, corpus: str) -> set[tuple[str, int, int]]:
    """(utt, turn, h) of the hypotheses the runaway guard discards."""
    out = set()
    for u in pq.read_table(
        labels / f"{corpus}.utterances.parquet", columns=["utt", "turns"]
    ).to_pylist():
        for k, t in enumerate(u["turns"]):
            h = 0
            for hyp in t["hyps"]:
                if hyp["frozen"]:
                    continue
                h += 1
                if runaway_reason(words_of(hyp["words"])):
                    out.add((str(u["utt"]), k, h))
    return out


def read_rows(labels: Path, corpus: str) -> dict[str, np.ndarray]:
    t = pq.read_table(labels / f"{corpus}.parquet", columns=COLUMNS)
    return {c: t.column(c).to_numpy(zero_copy_only=False) for c in COLUMNS}


def features(r: dict[str, np.ndarray], text: bool) -> np.ndarray:
    cols = [r[c].astype(np.float64) for c in NUMERIC]
    if text:
        cols.append(np.mod(r["text_hash"].astype(np.int64), TEXT_BUCKETS).astype(np.float64))
    return np.column_stack(cols)


def take(r: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {c: v[mask] for c, v in r.items()}


def concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}


def read_onpolicy(
    d: Path, ids: set[str], source: str = "onpolicy"
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """The relabel's rows, kept as the others are, keyed as step 1's test-clean files.

    Stops if a row's file is not among ids (the split's files): the on-policy
    rows add no file to the split (AMENDMENT 2026-11-24, item 1).
    """
    r = read_rows(d, ONPOLICY_STEM)
    key = np.array([f"{ONPOLICY}:{u}" for u in r["utt"]], dtype=object)
    outside = set(key.tolist()) - ids
    if outside:
        raise SystemExit(
            f"on-policy rows of {len(outside)} files outside the split: {sorted(outside)[:3]}"
        )
    drop = guarded_out(d, ONPOLICY_STEM)
    keep = np.array(
        [
            lab in (0, 1) and (str(u), int(k), int(h)) not in drop
            for lab, u, k, h in zip(r[LABEL], r["utt"], r["turn"], r["hyp_index"], strict=True)
        ]
    )
    r["key"] = key
    r["source"] = np.array([source] * len(key), dtype=object)
    info: dict[str, object] = {
        "dir": str(d),
        "source": source,
        "files": len(set(key.tolist())),
        "label_rows": len(keep),
        "kept": int(keep.sum()),
    }
    return take(r, keep), info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=Path("results/raw/commit_labels/num"))
    p.add_argument(
        "--onpolicy", type=Path, action="append", default=[], help="a relabel's output (repeatable)"
    )
    p.add_argument("--configs", nargs="+", default=None, help="fit only these configurations")
    p.add_argument("--split-of", type=Path, default=None, help="a manifest whose split must recur")
    p.add_argument("--secondary", action="store_true", help="add mqa-multi_step's unsealed files")
    p.add_argument("--log", type=Path, default=None)
    args = p.parse_args()
    if args.secondary and args.onpolicy:
        raise SystemExit("--secondary trains on step 1's rows only: not with --onpolicy")
    corpora = (*TRAIN, MULTI) if args.secondary else TRAIN
    names = [c["name"] for c in CONFIGS]
    if args.configs and set(args.configs) - set(names):
        raise SystemExit(f"unknown configurations {sorted(set(args.configs) - set(names))}")
    configs = [c for c in CONFIGS if not args.configs or c["name"] in args.configs]
    build = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if args.log and build.endswith("-dirty"):
        raise SystemExit(f"build {build} is dirty: a logged run needs a clean tree")
    lines = [
        f"# step2_train.py build {build}; {' '.join(sys.argv[1:])}; lightgbm {lgb.__version__}"
    ]

    def say(line: str) -> None:
        lines.append(line)
        print(line, flush=True)

    seal: dict[str, object] | None = None
    if args.secondary:
        # the seal before any row: no sealed multi_step file may be read
        sealed = sealed_indices(SEAL_FILE.read_text())
        n_multi = {}
        for suffix in (".parquet", ".utterances.parquet"):
            t = pq.read_table(args.labels / f"{MULTI}{suffix}", columns=["utt"])
            n_multi[suffix] = check_unsealed(
                set(map(str, t.column("utt").to_pylist())), sealed, SEAL_PREFIX
            )
        seal = {
            "file": str(SEAL_FILE),
            "sha256": hashlib.sha256(SEAL_FILE.read_bytes()).hexdigest(),
            "sealed": len(sealed),
            "files_checked": n_multi[".utterances.parquet"],
        }
        say(
            f"SEAL: the {MULTI} files, {n_multi['.utterances.parquet']} in its utterances file "
            f"and {n_multi['.parquet']} in its rows file, are none of the sealed {len(sealed)} "
            f"({SEAL_FILE})"
        )
    sha = {}
    for c in (*corpora, SEL, *DIGITS):
        for suffix in (".parquet", ".utterances.parquet"):
            f = args.labels / f"{c}{suffix}"
            sha[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
            say(f"# sha256 {sha[str(f)]} {f}")
    for d in args.onpolicy:
        for suffix in (".parquet", ".utterances.parquet"):
            f = d / f"{ONPOLICY_STEM}{suffix}"
            sha[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
            say(f"# sha256 {sha[str(f)]} {f}")

    # the training rows: label 0/1, the guard's hypotheses dropped, keyed by file
    parts, ids = [], set()
    for c in corpora:
        r = read_rows(args.labels, c)
        ids |= {f"{c}:{u}" for u in set(r["utt"].tolist())}
        drop = guarded_out(args.labels, c)
        key = np.array([f"{c}:{u}" for u in r["utt"]], dtype=object)
        keep = np.array(
            [
                lab in (0, 1) and (str(u), int(k), int(h)) not in drop
                for lab, u, k, h in zip(r[LABEL], r["utt"], r["turn"], r["hyp_index"], strict=True)
            ]
        )
        r["key"] = key
        r["source"] = np.array(["step1"] * len(key), dtype=object)
        parts.append(take(r, keep))
        say(
            f"ROWS {c}: {len(keep)} label rows; kept {int(keep.sum())} (label 0/1, guard's dropped)"
        )
    infos: list[dict[str, object]] = []
    dup_masks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    step1_clean = parts[TRAIN.index(ONPOLICY)]
    earlier: list[dict[str, np.ndarray]] = [step1_clean]
    repeated: list[np.ndarray] = []
    for j, d in enumerate(args.onpolicy):
        op, info = read_onpolicy(d, ids, "onpolicy" if j == 0 else f"onpolicy{j}")
        dup_masks.append((*duplicates(step1_clean, op, LABEL, NUMERIC), op["key"]))
        rep = np.zeros(len(op[LABEL]), dtype=bool)
        for src in earlier:  # Ali's 3 (a): equal to a row of any earlier source
            rep |= duplicates(src, op, LABEL, NUMERIC)[1]
        repeated.append(rep)
        earlier.append(op)
        parts.append(op)
        infos.append(info)
        say(
            f"ROWS {ONPOLICY_STEM} ({d}): {info['label_rows']} label rows of {info['files']} "
            f"files; kept {info['kept']} (label 0/1, guard's dropped); no file added to the "
            "split"
        )
    rows = concat(parts)
    n = len(ids)
    held = set(random.Random(0).sample(sorted(ids), round(0.1 * n)))
    is_held = np.array([k in held for k in rows["key"]])
    rows_line = (
        f"files {n}, held out {len(held)}; training rows {int((~is_held).sum())}, "
        f"held-out rows {int(is_held.sum())}"
    )
    say(f"SPLIT: {rows_line}")
    if args.split_of is not None:
        theirs = json.loads(args.split_of.read_text())["held_out"]
        if sorted(held) != sorted(theirs):
            raise SystemExit(f"the split's held-out files are not {args.split_of}'s")
        n_clean = sum(1 for k in held if k.startswith(f"{ONPOLICY}:"))
        say(
            f"VALIDITY split: the held-out files equal {args.split_of}'s ({len(held)}; "
            f"{n_clean} of {ONPOLICY})"
        )
    for info, rep, (_sp, _sa, _co, op_keys) in zip(infos, repeated, dup_masks, strict=True):
        rep_held = np.array([k in held for k in op_keys], dtype=bool)
        info["repeated"] = {"kept": len(rep), "repeated": int(rep.sum()),
                            "held_out": int((rep & rep_held).sum())}  # fmt: skip
        say(
            f"REPEATED {ONPOLICY_STEM} ({info['dir']}; descriptive, Ali's 3 (a)): of {len(rep)} "
            f"kept rows, {int(rep.sum())} equal a kept row of an earlier test-clean source at "
            f"the same position (label, text_hash, every feature bit for bit); held out "
            f"{int((rep & rep_held).sum())}"
        )
    for info, (same_pos, same, conflict, op_keys) in zip(infos, dup_masks, strict=True):
        op_held = np.array([k in held for k in op_keys], dtype=bool)
        dup = {
            "kept": len(same),
            "same_position": int(same_pos.sum()),
            "identical": int(same.sum()),
            "conflicting": int(conflict.sum()),
            "kept_held_out": int(op_held.sum()),
            "identical_held_out": int((same & op_held).sum()),
        }
        info["duplicates"] = dup
        say(
            f"DUPLICATES {ONPOLICY_STEM} ({info['dir']}): of {dup['kept']} kept rows, "
            f"{dup['same_position']} "
            "share a kept step-1 row's position (file, turn, hypothesis, word) and "
            f"{dup['identical']} equal it (label, text_hash, every feature bit for bit), "
            f"{dup['conflicting']} with the same inputs but another label; held out: "
            f"{dup['identical_held_out']} identical of {dup['kept_held_out']} kept. All "
            "stay, so the identical rows weigh twice (decision 2 (b) (i))"
        )
    tr, ho = take(rows, ~is_held), take(rows, is_held)

    # the evaluation rows: the selection set (items 20 and up) and the digit sets
    evals = []
    for c in (SEL, *DIGITS):
        r = read_rows(args.labels, c)
        item = np.array([int(str(u).split(":")[-1]) for u in r["utt"]])
        r = take(r, item >= (SELECTION_FROM if c == SEL else 0))
        r["corpus"] = np.array([c] * len(r["utt"]), dtype=object)
        evals.append(r)
        say(f"PREDICT {c}: {len(r['utt'])} rows")
    ev = concat(evals)

    for d in ("models", "heldout", "preds"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    logloss: dict[str, float] = {}
    for cfg in configs:
        for seed in SEEDS:
            name = f"{cfg['name']}_s{seed}"
            params = {**BASE_PARAMS, "num_leaves": cfg["num_leaves"], "seed": seed}
            x = features(tr, cfg["text"])
            cat = [x.shape[1] - 1] if cfg["text"] else "auto"
            t0 = time.monotonic()
            ds = lgb.Dataset(x, label=tr[LABEL].astype(np.float64), categorical_feature=cat)
            model = lgb.train(params, ds, num_boost_round=cfg["rounds"])
            model.save_model(str(args.out / "models" / f"{name}.txt"))
            ph = model.predict(features(ho, cfg["text"]))
            y = ho[LABEL].astype(np.float64)
            q = np.clip(ph, 1e-15, 1 - 1e-15)
            logloss[name] = float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
            pq.write_table(
                pa.table(
                    {
                        "source": ho["source"].astype(str),
                        "key": ho["key"].astype(str),
                        "turn": ho["turn"],
                        "hyp_index": ho["hyp_index"],
                        "word_index": ho["word_index"],
                        "label": ho[LABEL].astype(np.int8),
                        "p": ph,
                    }
                ),
                args.out / "heldout" / f"{name}.parquet",
            )
            pe = model.predict(features(ev, cfg["text"]))
            pq.write_table(
                pa.table(
                    {
                        "corpus": ev["corpus"].astype(str),
                        "utt": ev["utt"].astype(str),
                        "turn": ev["turn"],
                        "hyp_index": ev["hyp_index"],
                        "word_index": ev["word_index"],
                        "p": pe,
                    }
                ),
                args.out / "preds" / f"{name}.parquet",
            )
            say(
                f"FIT {name}: {cfg['rounds']} rounds, {time.monotonic() - t0:.0f} s; held-out "
                f"log-loss {logloss[name]:.6f} over {len(ph)} rows"
            )
    names = [str(c["name"]) for c in configs]
    if len(configs) > 1:
        cname, means = chosen_config(logloss, names, SEEDS)
        say(
            f"CHOSEN CONFIG {cname}; the lowest held-out log-loss averaged over seeds "
            f"{', '.join(map(str, SEEDS))}, a tie to the first declared: "
            + ", ".join(f"{n} {means[n]:.6f}" for n in names)
        )
    else:
        cname = names[0]
    ll = {sd: logloss[f"{cname}_s{sd}"] for sd in SEEDS}
    per_seed = ", ".join(f"s{sd} {ll[sd]:.6f}" for sd in SEEDS)
    say(f"MEDIAN SEED {median_seed(ll)}; held-out log-loss, {cname}: {per_seed}")
    manifest = {
        "build": build,
        "lightgbm": lgb.__version__,
        "configs": configs,
        "seeds": list(SEEDS),
        "params": BASE_PARAMS,
        "features": [*NUMERIC, f"text_hash % {TEXT_BUCKETS} (text configurations)"],
        "rows_line": rows_line,
        "held_out": sorted(held),
        "sha256": sha,
        "onpolicy": infos[0] if len(infos) == 1 else (infos or None),
        "corpora": list(corpora),
        "secondary": bool(args.secondary),
        "seal": seal,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
