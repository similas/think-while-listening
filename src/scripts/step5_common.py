"""Step 5's set files (Ali's STEP 5 of 2026-12-17): results/step5/sets/*.json, written by
step5_sets.py. Glue: which files a step-5 run reads, nothing else."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def read_set(path: Path) -> tuple[str, list[str], str]:
    """(corpus, the files' uids in the set's order, the set file's sha256)."""
    doc = json.loads(path.read_text())
    corpus = str(doc["corpus"])
    keys = [str(k) for k in doc["held_out"]]
    if not keys or any(not k.startswith(f"{corpus}:") for k in keys) or len(set(keys)) != len(keys):
        raise SystemExit(f"{path}: not a step-5 set of {corpus}")
    return corpus, [k.split(":", 1)[1] for k in keys], hashlib.sha256(path.read_bytes()).hexdigest()
