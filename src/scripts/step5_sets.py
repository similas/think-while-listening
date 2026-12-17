"""Step 5's file lists and leak check (Ali's STEP 5 of 2026-12-17). Glue: no metric.

THE SOURCES, every file any label or training file came from, the 574 and the
sealed 80: the corpora step 1 labelled (commit_labels.py's CORPORA before
step 5: LibriSpeech test-clean and test-other, People's Speech, the four
Spoken-MQA splits; the on-policy relabels are test-clean subsets), each read
whole. The 574 are single_step items 20 and up; the sealed 80 are the
multi_step rows twl.seal filters out.

THE CANDIDATES: LibriSpeech dev-clean and dev-other. Ali's named test sets,
test-clean and test-other, are sources themselves: for each of the fit's
corpora (--manifest, M'(2)'s), the lines count its files in the label file
the fit read (its sha256 checked against the manifest's), and how many of
them the fit held out (configuration choice, tau, convergence) rather than
trained on.

A candidate OVERLAPS a source file when any of these equal:
- AUDIO, encoded: the sha256 of its bytes as stored (a flac file; a parquet
  cell's bytes). The sealed 80 are compared this way only: their bytes pass
  through the parquet reader undecoded (the seal);
- AUDIO, decoded: the sha256 of its 16 kHz float32 PCM (commit_labels' own
  decode), against every unsealed source file;
- TRANSCRIPT: the reference normalised by twl.wer.normalize, joined by spaces
  (an empty one matches nothing).
An overlapping candidate is dropped and listed with what it matched.

THE TAU SET: 271 dev-clean files, speaker-disjoint from the clean test set:
dev-clean's speakers (the uid's first field) sorted, shuffled by
random.Random(SEED), taken in that order until their kept files number at
least 271; then 271 of those files drawn with the same generator
(rng.sample over them in corpus order). Every other speaker's kept dev-clean
files are the clean test set; dev-other's kept files are the other test set.
Each list is in corpus order.

Writes OUT/sets/{tau-dev-clean,test-dev-clean,test-dev-other}.json, each
with the keys "corpus:uid" under "held_out" (the shape step2_anchors.py's
--held-out reads), and OUT/leak_check.txt, the lines printed. No model reads
any file here.

Run in ~/.venvs/twl-learn with PYTHONPATH=src, from the repository root:

    step5_sets.py [--corpora ~/corpora] [--out results/step5]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from scripts.commit_labels import MQA_SPLITS, _pcm, file_sha256, open_corpus
from twl.wer import normalize

SEED = 20261217
TAU_N = 271
SOURCES = (
    "librispeech-test-clean",
    "librispeech-test-other",
    "peoples-speech",
    *MQA_SPLITS,
)
CANDIDATES = ("librispeech-dev-clean", "librispeech-dev-other")
PARQUET = {  # as commit_labels.open_corpus reads them: glob, audio, reference, id, prefix
    "peoples-speech": ("peoples_speech/clean-test-*.parquet", "audio", "text", "id", "ps"),
    **{
        name: (f"spoken_mqa/{split}-*.parquet", "context", "context_transcript", None, split)
        for name, split in MQA_SPLITS.items()
    },
}


def encoded(name: str, corpora: Path) -> Iterator[tuple[str, bytes]]:
    """(uid, the audio's bytes as stored), every row or file of the corpus, sealed or
    not; uids as commit_labels' readers make them."""
    if name.startswith("librispeech-"):
        root = corpora / "librispeech" / "LibriSpeech" / name.removeprefix("librispeech-")
        for trans in sorted(root.glob("*/*/*.trans.txt")):
            for line in trans.read_text().splitlines():
                uid = line.split(" ", 1)[0]
                yield uid, (trans.parent / f"{uid}.flac").read_bytes()
        return
    glob, audio_col, _ref, id_col, prefix = PARQUET[name]
    row = 0
    for f in sorted(corpora.glob(glob)):
        cols = [audio_col] + ([id_col] if id_col else [])
        for batch in pq.ParquetFile(f).iter_batches(batch_size=32, columns=cols):
            d = batch.to_pydict()
            for i, audio in enumerate(d[audio_col]):
                uid = f"{prefix}:{d[id_col][i]}" if id_col else f"{prefix}:{row + i}"
                yield uid, audio["bytes"]
            row += batch.num_rows


def all_refs(name: str, corpora: Path) -> dict[str, str]:
    """Every row's reference, the sealed ones included (text only)."""
    if name.startswith("librispeech-") or name == "peoples-speech":
        return dict(open_corpus(name, corpora).refs)
    glob, _audio, ref_col, _id, prefix = PARQUET[name]
    out: dict[str, str] = {}
    row = 0
    for f in sorted(corpora.glob(glob)):
        for x in pq.read_table(f, columns=[ref_col]).column(ref_col).to_pylist():
            out[f"{prefix}:{row}"] = str(x)
            row += 1
    return out


def fingerprints(job: tuple[str, str]) -> tuple[str, dict[str, list[str]], set[str], list[str]]:
    """(name, {uid: [encoded sha256, PCM sha256 or "" if sealed, transcript]}, the
    sealed uids, the corpus files' sha256)."""
    name, corpora_s = job
    corpora = Path(corpora_s)
    c = open_corpus(name, corpora)  # for multi_step: the seal checked and applied
    unsealed = {u for u, _ in c.refs}
    refs = all_refs(name, corpora)
    out: dict[str, list[str]] = {}
    for uid, raw in encoded(name, corpora):
        pcm = hashlib.sha256(_pcm(raw).tobytes()).hexdigest() if uid in unsealed else ""
        out[uid] = [hashlib.sha256(raw).hexdigest(), pcm, " ".join(normalize(refs[uid]))]
    sealed = set(out) - unsealed
    if set(out) != set(refs) or not unsealed <= set(out):
        raise SystemExit(f"{name}: {len(out)} audio rows, {len(refs)} references")
    return name, out, sealed, [f"{file_sha256(f)} {f.name}" for f in c.files]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--corpora", type=Path, default=Path.home() / "corpora")
    ap.add_argument("--out", type=Path, default=Path("results/step5"))
    ap.add_argument("--manifest", type=Path, default=Path("results/raw/step2/v3_m2/manifest.json"))
    args = ap.parse_args()
    build = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    names = SOURCES + CANDIDATES
    jobs = [(n, str(args.corpora)) for n in names]
    with ProcessPoolExecutor(max_workers=4) as ex:
        got = {n: (fp, sealed, files) for n, fp, sealed, files in ex.map(fingerprints, jobs)}
    lines = [f"# step5_sets.py build {build}"]

    def say(line: str) -> None:
        lines.append(line)
        print(line, flush=True)

    by_enc: dict[str, str] = {}
    by_pcm: dict[str, str] = {}
    by_text: dict[str, str] = {}
    for n in SOURCES:
        fp, sealed, files = got[n]
        say(
            f"SOURCE {n}: {len(fp)} files ({len(sealed)} sealed: encoded bytes and transcript "
            f"only); {'; '.join(files)}"
        )
        for uid, (enc, pcm, text) in fp.items():
            key = f"{n}:{uid}" + (" (sealed)" if uid in sealed else "")
            by_enc.setdefault(enc, key)
            if pcm:
                by_pcm.setdefault(pcm, key)
            if text:
                by_text.setdefault(text, key)
    manifest = json.loads(args.manifest.read_text())
    held = {str(x) for x in manifest["held_out"]}
    for n in manifest["corpora"]:
        lab = Path(f"results/raw/commit_labels/num/{n}.utterances.parquet")
        if manifest["sha256"].get(str(lab)) != file_sha256(lab):
            raise SystemExit(f"{lab}: not the label file {args.manifest} records")
        utts = set(pq.read_table(lab, columns=["utt"]).column("utt").to_pylist())
        corpus = set(got[n][0]) if n in got else set()
        h = sum(1 for u in utts if f"{n}:{u}" in held)
        say(
            f"FIT SOURCE {n}: {len(utts)} files in {lab} (sha256 as {args.manifest} records), "
            f"{len(utts & corpus)} of the corpus's {len(corpus)}; {len(utts) - h} trained on, "
            f"{h} held out"
        )
    kept: dict[str, list[str]] = {}
    for n in CANDIDATES:
        fp, _sealed, files = got[n]
        dropped: list[tuple[str, list[str]]] = []
        for uid, (enc, pcm, text) in fp.items():
            why = [
                f"{kind} of {src[x]}"
                for kind, src, x in (
                    ("encoded audio", by_enc, enc),
                    ("decoded audio", by_pcm, pcm),
                    ("transcript", by_text, text),
                )
                if x and x in src
            ]
            if why:
                dropped.append((uid, why))
        gone = {u for u, _ in dropped}
        kept[n] = [u for u in fp if u not in gone]
        say(
            f"CANDIDATE {n}: {len(fp)} files; {len(dropped)} overlap a source and are dropped; "
            f"{len(kept[n])} kept; {'; '.join(files)}"
        )
        for uid, why in dropped:
            say(f"DROPPED {n}:{uid}: {'; '.join(why)}")
    dc = kept["librispeech-dev-clean"]
    speakers = sorted({u.split("-")[0] for u in dc})
    rng = random.Random(SEED)
    rng.shuffle(speakers)
    taken: list[str] = []
    for s in speakers:
        if sum(1 for u in dc if u.split("-")[0] in taken) >= TAU_N:
            break
        taken.append(s)
    pool = [u for u in dc if u.split("-")[0] in taken]
    tau = set(rng.sample(pool, TAU_N))
    rule = " ".join(__doc__.split("THE TAU SET: ")[1].split("\n\n")[0].split())
    sets = {
        "tau-dev-clean": ("librispeech-dev-clean", [u for u in dc if u in tau]),
        "test-dev-clean": (
            "librispeech-dev-clean",
            [u for u in dc if u.split("-")[0] not in taken],
        ),
        "test-dev-other": ("librispeech-dev-other", kept["librispeech-dev-other"]),
    }
    (args.out / "sets").mkdir(parents=True, exist_ok=True)
    for name, (corpus, uids) in sets.items():
        doc = {
            "set": name,
            "corpus": corpus,
            "seed": SEED,
            "rule": rule,
            "build": build,
            "held_out": [f"{corpus}:{u}" for u in uids],
        }
        p = args.out / "sets" / f"{name}.json"
        p.write_text(json.dumps(doc, indent=1) + "\n")
        say(
            f"SET {name}: {len(uids)} files of {corpus}; sha256 "
            f"{hashlib.sha256(p.read_bytes()).hexdigest()} {p}"
        )
    say(
        f"TAU SPEAKERS: {len(taken)} of {len(speakers)} dev-clean speakers ({', '.join(taken)}), "
        f"{len(pool)} kept files; the clean test set holds none of them"
    )
    (args.out / "leak_check.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
