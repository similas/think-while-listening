"""TTFA offset: the logged end of speech against Silero replayed over the files.

Decision 1 (b) of 2026-12-08 (Ali): "measure the offset offline (Silero over
the files vs the recorded endpoint per turn, per arm) — a script over recorded
audio, no live run; register what it will report before it runs". REGISTERED
in results/NOTES.md, "2026-12-08 — REGISTRATION: the TTFA offset, the logged
end of speech against Silero replayed over the files", committed before this
script first ran on real data.

WHAT IT MEASURES. Every TTFA in the paper is audio_out_first - speech_end_est,
and speech_end_est = vad_user_stopped - stop_secs (src/twl/observer.py). Both
VAD marks are stamped on the wall clock when the observer first sees the VAD's
frame. If that handling runs late at the endpoint, the logged end of speech is
late and the measured TTFA short by as much. The file harness fed each WAV's
PCM to the VAD in 20 ms chunks (transport.FileFrameSource), so the live
detector saw the file's samples. This replays pipecat's SileroVADAnalyzer (the
version every run recorded, with each run's own VAD parameters) over the same
files on the audio's own clock, and compares per turn:

    offset = vad_user_stopped (logged; vad_user_started = 0 on the turn clock)
             - (QUIET entry - SPEAKING entry) in the replay, in ms of audio

The reference end of speech is the replay's: where Silero at the live settings
ends the speech. The detector's own placement against the acoustic end of
speech is in both and cancels; it stays unmeasured. The onset is the shared
zero: its own lag is not observable. So the offset is the handling lag at the
endpoint minus the handling lag at the onset. offset > 0 means the logged end
of speech is later than the replayed one, and the measured TTFA shorter by
offset than a TTFA from the replayed end:

    TTFA from the replayed end = logged TTFA + offset.

THE REPLAY, PRIMARY: the live condition. FileFrameSource sends every chunk to
the VAD from the stream's start and nothing while the turn gate waits, so the
512-sample window sits where the file's start chunk puts it (start_chunk * 320
mod 512 samples): the replay's lead silence, 1000 ms plus 20 ms per window
phase, is chosen congruent with it. Silero's state resets every 5 s of wall
clock (pipecat.audio.vad.silero reads time.time(), which the replay points at
the audio clock); the gate's wait (the reply, then its quiet) puts the first
reset on the file's first window, and the replay does so, then every 5 s of
audio. Tail silence 2000 ms; a fresh analyzer. A file counts if this variant
finds exactly one speech region (SPEAKING entry to QUIET entry).
SENSITIVITY: the 8 x 5 grid, every window phase with the clock starting at 0,
1, 2, 3 or 4 s, so that the first reset falls 4, 3, 2, 1 or 0 s into the file
(less 20 ms per window phase); per file, the median of QUIET - SPEAKING over
the grid's one-region variants and its spread (max - min). A file with no
one-region variant has no spread; its turns are counted apart and left out of
the spread's median.

MAPPING. Runs on code from 8bac0aa on carry the playing file's 1-based index in
"utterance"; earlier code wrote another number there, so those runs are aligned
by transcript (pass2_score.align: monotone, minimum WER, keyed by position). A
timeline position that produced more than one turn in a run (a live split) is
excluded in that run.

COMPARISONS, treatment - baseline, from the claims' own run lists
(paper_sources, overlap_penalties): p3_multi and p3_dev (STOP - NOPARTIAL,
pass 2k), pass2 (COMMIT-WL - NOPARTIAL), p9c (STOP - RACE), residency and
residency_full (RESIDENT - UNLOADED; p1r_score calls the resident arm
NOPARTIAL), partials_dev (CANONICAL - NOPARTIAL), and thinker (speculating
turns with tokens, still running / finished at the endpoint - the same item's
reactive turns in the same run). Items are files. Per arm and item the median
over turns; paired over common items; median with a 95% percentile bootstrap
over items (4000, seed 0; overlap_penalties.boot). Thinker: per turn,
bootstrap over turns.

FIDELITY. A turn agrees with the replay when its logged number of resumptions
(vad_resumed marks) equals the primary replay's. Below 80% agreement in a
comparison, its offset is reported as NOT MEASURED. A median per-turn grid
spread above 64 ms (two windows), or no turn with a spread, flags it IMPRECISE.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import statistics
import subprocess
import wave
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import overlap_penalties as op
import paper_sources as ps
import yaml
from pass2_score import align, load_refs

REPO = Path(__file__).resolve().parents[2]
SAMPLE_RATE = 16000
CHUNK_MS = 20
CHUNK_BYTES = SAMPLE_RATE * CHUNK_MS // 1000 * 2
WINDOW_MS = 32  # pipecat's 512-sample window at 16 kHz
LEAD_CHUNKS = 50  # 1000 ms
TAIL_CHUNKS = 100  # 2000 ms
WINDOW_PHASES = 8  # gcd(320, 512) = 64 samples: 512 / 64 window positions
RESET_MS = 5000  # pipecat.audio.vad.silero._MODEL_RESET_STATES_TIME, checked
GRID_T0_MS = (0, 1000, 2000, 3000, 4000)  # the clock at stream chunk 0
# The commit from which turn_record "utterance" is the playing file's 1-based
# index (src/twl/turns.py, "Supply the playing file's 1-based index").
FILE_INDEX_COMMIT = "8bac0aa"
AGREE_MIN = 0.80
SPREAD_MAX_MS = 64.0
VERSIONS = {"pipecat-ai": "0.0.108", "onnxruntime": "1.23.2", "numpy": "2.2.6"}


@dataclass(frozen=True)
class VadParams:
    confidence: float
    start_secs: float
    stop_secs: float
    min_volume: float


@dataclass(frozen=True)
class Region:
    onset: int  # chunk index of the SPEAKING entry
    quiet: int  # chunk index of the QUIET entry
    last_stop: int  # chunk index of the last STOPPING entry
    resumed: int  # STOPPING -> SPEAKING inside the region


@dataclass(frozen=True)
class FileReplay:
    """The primary replay of one file at one window phase."""

    ok: bool
    reason: str  # "" when ok
    r_ms: float = 0.0  # QUIET - SPEAKING
    h_ms: float = 0.0  # hangover, QUIET - last STOPPING
    resumed: int = 0


@dataclass(frozen=True)
class Grid:
    """The 8 x 5 sensitivity grid of one file."""

    n: int
    n_ok: int  # variants with exactly one complete region
    r_med_ms: float  # median QUIET - SPEAKING over those
    spread_ms: float  # max - min over those


@dataclass
class TurnRow:
    run: str
    turn: int
    item: str
    arm: str
    offset: float
    offset_grid: float
    ttfa: float
    agree: bool
    spread: float
    hang_lag: float
    spec: dict[str, Any]


def _name(state: Any) -> str:
    return str(getattr(state, "name", state))


def regions(states: list[Any]) -> tuple[list[Region], bool]:
    """Speech regions in a per-chunk state sequence; True when none is left open."""
    out: list[Region] = []
    cur: dict[str, int] | None = None
    prev = "QUIET"
    for i, s in enumerate(map(_name, states)):
        if s != prev:
            if s == "SPEAKING" and prev != "STOPPING":
                cur = {"onset": i, "last_stop": -1, "resumed": 0}
            elif cur is not None and s == "SPEAKING":
                cur["resumed"] += 1
            elif cur is not None and s == "STOPPING":
                cur["last_stop"] = i
            elif cur is not None and s == "QUIET" and prev == "STOPPING":
                out.append(Region(cur["onset"], i, cur["last_stop"], cur["resumed"]))
                cur = None
        prev = s
    return out, cur is None


class AudioClock:
    """Stands in for the time module inside pipecat.audio.vad.silero."""

    def __init__(self) -> None:
        self.t = 0.0

    def time(self) -> float:
        return self.t


@contextlib.contextmanager
def audio_clock() -> Iterator[AudioClock]:
    import pipecat.audio.vad.silero as silero

    if silero._MODEL_RESET_STATES_TIME * 1000 != RESET_MS:
        raise SystemExit(f"pipecat resets Silero every {silero._MODEL_RESET_STATES_TIME} s")
    clock, saved = AudioClock(), silero.time
    silero.time = clock  # type: ignore[assignment]
    try:
        yield clock
    finally:
        silero.time = saved


def silero_factory(p: VadParams) -> Any:
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams

    a = SileroVADAnalyzer(
        sample_rate=SAMPLE_RATE,
        params=VADParams(
            confidence=p.confidence,
            start_secs=p.start_secs,
            stop_secs=p.stop_secs,
            min_volume=p.min_volume,
        ),
    )
    a.set_sample_rate(SAMPLE_RATE)
    return a


def window_phase(start_chunk: int) -> int:
    """The lead's extra chunks that put the window where the live stream had it:
    LEAD_CHUNKS + phase = start_chunk (mod 8), as 320 * 8 = 5 * 512."""
    return (start_chunk - LEAD_CHUNKS) % WINDOW_PHASES


def primary_t0_ms(phase: int) -> int:
    """Clock at stream chunk 0 such that the first reset falls on the file's
    first window: 5 s are first reached at the file's first chunk."""
    return RESET_MS - CHUNK_MS * (LEAD_CHUNKS + phase)


def replay_variant(
    chunks: list[bytes], analyzer: Any, clock: AudioClock, phase: int, t0_ms: int
) -> tuple[list[Region], bool]:
    """One variant; region indices are chunks from the file's first chunk.
    The clock reads t0_ms + 20 ms per chunk; the analyzer's last reset is 0."""
    silence = b"\x00" * CHUNK_BYTES
    lead = LEAD_CHUNKS + phase
    stream = [silence] * lead + chunks + [silence] * TAIL_CHUNKS
    states = []
    for i, c in enumerate(stream):
        clock.t = (t0_ms + i * CHUNK_MS) / 1000.0
        states.append(analyzer._run_analyzer(c))
    regs, complete = regions(states)
    shifted = [Region(r.onset - lead, r.quiet - lead, r.last_stop - lead, r.resumed) for r in regs]
    return shifted, complete


def read_chunks(path: Path) -> list[bytes]:
    """The file as FileFrameSource delivered it: 20 ms chunks, the last padded."""
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: need mono 16-bit {SAMPLE_RATE} Hz")
        data = bytearray(w.readframes(w.getnframes()))
    if len(data) % CHUNK_BYTES:
        data.extend(b"\x00" * (CHUNK_BYTES - len(data) % CHUNK_BYTES))
    return [bytes(data[i : i + CHUNK_BYTES]) for i in range(0, len(data), CHUNK_BYTES)]


@functools.cache
def n_chunks_of(path: str) -> int:
    return len(read_chunks(REPO / path))


Factory = Callable[[VadParams], Any]


def replay_primary(
    chunks: list[bytes], params: VadParams, phase: int, factory: Factory = silero_factory
) -> FileReplay:
    with audio_clock() as clock:
        regs, complete = replay_variant(chunks, factory(params), clock, phase, primary_t0_ms(phase))
    if not complete:
        return FileReplay(False, "replay incomplete")
    if len(regs) != 1:
        return FileReplay(False, "replay split")
    r = regs[0]
    return FileReplay(
        True, "", (r.quiet - r.onset) * CHUNK_MS, (r.quiet - r.last_stop) * CHUNK_MS, r.resumed
    )


def replay_grid(chunks: list[bytes], params: VadParams, factory: Factory = silero_factory) -> Grid:
    rs: list[float] = []
    n = 0
    with audio_clock() as clock:
        for wp in range(WINDOW_PHASES):
            for t0 in GRID_T0_MS:
                n += 1
                regs, complete = replay_variant(chunks, factory(params), clock, wp, t0)
                if complete and len(regs) == 1:
                    rs.append((regs[0].quiet - regs[0].onset) * CHUNK_MS)
    if not rs:
        return Grid(n, 0, float("nan"), float("nan"))
    return Grid(n, len(rs), statistics.median(rs), max(rs) - min(rs))


Job = tuple[str, str, VadParams, int]  # kind, path, params, phase (-1 for the grid)


def _replay_job(job: Job) -> tuple[Job, FileReplay | Grid]:
    from loguru import logger

    logger.disable("pipecat")
    kind, path, params, phase = job
    chunks = read_chunks(REPO / path)
    if kind == "grid":
        return job, replay_grid(chunks, params)
    return job, replay_primary(chunks, params, phase)


# ---------------------------------------------------------------- runs


@dataclass
class Run:
    name: str
    meta: dict[str, Any]
    turns: list[dict[str, Any]]
    stages: dict[int, list[tuple[str, float]]]
    arms: dict[int, str]
    timeline: list[list[Any]]


def load_run(d: Path) -> Run:
    rows = [json.loads(x) for x in (d / "turns.jsonl").read_text().splitlines() if x.strip()]
    stages: dict[int, list[tuple[str, float]]] = defaultdict(list)
    arms: dict[int, str] = {}
    for r in rows:
        if r["kind"] == "stage_event":
            stages[r["turn"]].append((r["stage"], float(r["t_ms"])))
        elif r["kind"] == "decision_record":
            arms[r["turn"]] = str(r.get("arm"))
    return Run(
        d.name,
        next(r for r in rows if r["kind"] == "run_meta"),
        sorted((r for r in rows if r["kind"] == "turn_record"), key=lambda t: t["turn"]),
        stages,
        arms,
        json.loads((d / "playback_timeline.json").read_text()),
    )


def _git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True)


def _commit(meta_commit: str) -> str:
    """A run recorded on a dirty tree carries "-dirty"; its config is checked
    against the run's config_hash instead (vad_params)."""
    return meta_commit.removesuffix("-dirty")


def vad_params(meta: dict[str, Any]) -> VadParams:
    show = _git("show", f"{_commit(meta['git_commit'])}:{meta['config_path']}")
    if show.returncode:
        raise SystemExit(f"cannot read {meta['config_path']} at {meta['git_commit']}")
    if "config_hash" in meta and hashlib.sha256(show.stdout).hexdigest() != meta["config_hash"]:
        raise SystemExit(f"{meta['config_path']} at {meta['git_commit']}: not the run's config")
    v = yaml.safe_load(show.stdout)["vad"]
    p = VadParams(
        float(v["confidence"]),
        float(v["start_secs"]),
        float(v["stop_secs"]),
        float(v["min_volume"]),
    )
    # regions() needs STOPPING between SPEAKING and QUIET: stop frames >= 2
    if round(p.stop_secs * 1000 / WINDOW_MS) < 2:
        raise SystemExit(f"stop_secs {p.stop_secs}: under two windows")
    return p


def has_file_index(commit: str) -> bool:
    return _git("merge-base", "--is-ancestor", FILE_INDEX_COMMIT, _commit(commit)).returncode == 0


def map_turns(run: Run, file_index: bool) -> dict[int, int]:
    """{turn: 0-based timeline position}; unmapped turns are absent."""
    n = len(run.timeline)
    if file_index:
        return {
            t["turn"]: t["utterance"] - 1
            for t in run.turns
            if isinstance(t.get("utterance"), int) and 1 <= t["utterance"] <= n
        }
    refs = dict(load_refs(REPO / Path(run.timeline[0][0]).parent))
    order = [str(i) for i in range(n)]
    keyed = {str(i): refs[Path(e[0]).name] for i, e in enumerate(run.timeline)}
    return {turn: int(k) for turn, k in align(run.turns, order, keyed).items()}


def ttfa(t: dict[str, Any]) -> float | None:
    v = op.ttfa(t)
    return None if v is None else float(v)


def turn_rows(
    run: Run,
    arm_of: Callable[[Run, dict[str, Any]], str | None],
    pos: dict[int, int],
    replays: dict[tuple[str, VadParams, int], FileReplay],
    grids: dict[tuple[str, VadParams], Grid],
    params: VadParams,
    excluded: Counter[str],
) -> list[TurnRow]:
    per_pos = Counter(pos.values())
    rows = []
    for t in run.turns:
        st = t.get("stages_ms") or {}
        if not t.get("valid") or t.get("warmup") or t.get("washout"):
            excluded["invalid or warm-up"] += 1
            continue
        tt = ttfa(t)
        if "vad_user_stopped" not in st or tt is None:
            excluded["missing marks"] += 1
            continue
        p = pos.get(t["turn"])
        if p is None:
            excluded["unmapped"] += 1
            continue
        if per_pos[p] > 1:
            excluded["live split"] += 1
            continue
        path, start, n_chunks = run.timeline[p]
        if n_chunks_of(path) != n_chunks:
            excluded["file changed"] += 1
            continue
        fr = replays[(path, params, window_phase(int(start)))]
        if not fr.ok:
            excluded[fr.reason] += 1
            continue
        arm = arm_of(run, t)
        if arm is None:
            excluded["no arm"] += 1
            continue
        g = grids[(path, params)]
        logged = float(st["vad_user_stopped"])
        marks = [m for m in run.stages.get(t["turn"], []) if 0.0 <= m[1] <= logged]
        resumed = sum(1 for s, _ in marks if s == "vad_resumed")
        stops = [ms for s, ms in marks if s == "vad_stopping"]
        hang = (logged - max(stops)) if stops else float("nan")
        rows.append(
            TurnRow(
                run.name,
                t["turn"],
                Path(path).name,
                arm,
                logged - fr.r_ms,
                logged - g.r_med_ms,
                tt,
                resumed == fr.resumed,
                g.spread_ms,
                hang - fr.h_ms,
                t.get("spec") or {},
            )
        )
    return rows


# ---------------------------------------------------------------- comparisons


def _cfg(run: Run) -> str:
    return Path(str(run.meta.get("config_path", ""))).name


def _by_cfg(word: str, yes: str, no: str) -> Callable[[Run, dict[str, Any]], str]:
    return lambda run, _t: yes if word in _cfg(run) else no


def _raw_names(args: tuple[str, ...]) -> list[str]:
    return [Path(a).name for a in args if a.startswith(ps.RAW)]


@dataclass
class Comparison:
    key: str
    treat: str
    base: str
    runs: list[str]
    arm_of: Callable[[Run, dict[str, Any]], str | None]
    bears_on: str


def comparisons() -> list[Comparison]:
    p2k = ps.SOURCES["p2k"].args
    sets: dict[str, list[str]] = defaultdict(list)
    cur = ""
    for i, a in enumerate(p2k):
        if a == "--set":
            cur = p2k[i + 1]
        elif a.startswith(ps.RAW):
            sets[cur].append(Path(a).name)
    p2 = ps.SOURCES["pass2"].args
    base = _raw_names(p2[p2.index("--base") + 1 : p2.index("--test")])
    test = _raw_names(p2[p2.index("--test") + 1 :])
    stop = _by_cfg("stop", "STOP", "NOPARTIAL")
    res = _by_cfg("unloaded", "UNLOADED", "RESIDENT")
    canon, nop = set(op.CANONICAL_DEV), set(op.NOPARTIAL_DEV)

    def pass2_arm(run: Run, _t: dict[str, Any]) -> str | None:
        return "COMMIT-WL" if run.name in test else "NOPARTIAL" if run.name in base else None

    def partials_arm(run: Run, _t: dict[str, Any]) -> str | None:
        return "CANONICAL" if run.name in canon else "NOPARTIAL" if run.name in nop else None

    def thinker_arm(run: Run, t: dict[str, Any]) -> str | None:
        return run.arms.get(t["turn"])

    return [
        Comparison("p3_multi", "STOP", "NOPARTIAL", sets["multi_step"], stop, "PthreeDiff"),
        Comparison("p3_dev", "STOP", "NOPARTIAL", sets["dev"], stop, "DevTTFADiff"),
        Comparison("pass2", "COMMIT-WL", "NOPARTIAL", test + base, pass2_arm, "PtwoDiff"),
        Comparison(
            "p9c",
            "STOP",
            "RACE",
            _raw_names(ps.SOURCES["p9c"].args),
            _by_cfg("stop", "STOP", "RACE"),
            "PnineDiff",
        ),
        Comparison(
            "residency",
            "RESIDENT",
            "UNLOADED",
            _raw_names(ps.SOURCES["p1r"].args),
            res,
            "ResidencyTTFA",
        ),
        Comparison(
            "residency_full",
            "RESIDENT",
            "UNLOADED",
            _raw_names(ps.SOURCES["p1r_full"].args),
            res,
            "ResidencyFull",
        ),
        Comparison(
            "partials_dev",
            "CANONICAL",
            "NOPARTIAL",
            [*op.CANONICAL_DEV, *op.NOPARTIAL_DEV],
            partials_arm,
            "PartialsDev",
        ),
        Comparison(
            "thinker",
            "speculating",
            "reactive",
            list(op.POLICY_RUNS),
            thinker_arm,
            "ThinkerOverlap, ThinkerFinished",
        ),
    ]


# ---------------------------------------------------------------- statistics


def ci(v: list[float]) -> str:
    lo, hi = op.boot(v)
    return f"{statistics.median(v):+.1f} ms [{lo:+.1f}, {hi:+.1f}]"


def item_medians(rows: list[TurnRow], value: Callable[[TurnRow], float]) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        acc[r.item].append(value(r))
    return {k: statistics.median(v) for k, v in acc.items()}


def paired(
    treat: list[TurnRow], base: list[TurnRow], value: Callable[[TurnRow], float]
) -> list[float]:
    mt, mb = item_medians(treat, value), item_medians(base, value)
    return [mt[k] - mb[k] for k in sorted(set(mt) & set(mb))]


def fidelity(rows: list[TurnRow]) -> tuple[float, float, float, int, str]:
    """Agreement share, the grid spread's median and p90 over the turns that
    have one, the count of turns without one, and the verdict."""
    share = sum(r.agree for r in rows) / len(rows)
    spreads = sorted(r.spread for r in rows if r.spread == r.spread)
    no_spread = len(rows) - len(spreads)
    med = statistics.median(spreads) if spreads else float("nan")
    p90 = spreads[min(len(spreads) - 1, int(0.9 * len(spreads)))] if spreads else float("nan")
    verdict = (
        "NOT MEASURED (the replay does not reproduce the live detector)"
        if share < AGREE_MIN
        else "IMPRECISE (grid spread)"
        if not spreads or med > SPREAD_MAX_MS
        else "ok"
    )
    return share, med, p90, no_spread, verdict


def thinker_penalties(
    rows: list[TurnRow], value: Callable[[TurnRow], float]
) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {"still running": [], "finished": []}
    by_run: dict[str, list[TurnRow]] = defaultdict(list)
    for r in rows:
        by_run[r.run].append(r)
    for rs in by_run.values():
        react: dict[str, list[float]] = defaultdict(list)
        for r in rs:
            if r.arm == "reactive":
                react[r.item].append(value(r))
        for r in rs:
            if r.arm == "reactive" or not react.get(r.item) or not r.spec.get("tokens_produced"):
                continue
            key = "still running" if r.spec.get("cancelled") else "finished"
            out[key].append(value(r) - statistics.median(react[r.item]))
    return out


def file_ttfa(r: TurnRow) -> float:
    return r.ttfa + r.offset


def _grid_offset(r: TurnRow) -> float:
    return r.offset_grid


def report(c: Comparison, rows: list[TurnRow], excluded: Counter[str]) -> None:
    k = f"[{c.key}]"
    print(f"{k} bears on \\{c.bears_on}; runs {len(c.runs)}; included turns {len(rows)}")
    print(
        f"{k} excluded: " + (", ".join(f"{r} {n}" for r, n in sorted(excluded.items())) or "none")
    )
    if not rows:
        return
    share, med, p90, no_spread, verdict = fidelity(rows)
    print(
        f"{k} fidelity: resumptions equal to the primary replay's {sum(r.agree for r in rows)}/"
        f"{len(rows)} ({100 * share:.0f}%); per-turn grid spread median {med:.0f} ms, "
        f"p90 {p90:.0f} ms, {no_spread} turns without one; {verdict}"
    )
    if c.key == "thinker":
        for name, value in (
            ("offset", lambda r: r.offset),
            ("TTFA logged", lambda r: r.ttfa),
            ("TTFA from the replayed end", file_ttfa),
            ("offset, grid sensitivity", _grid_offset),
        ):
            pen = thinker_penalties(rows, value)
            for key in ("still running", "finished"):
                v = [x for x in pen[key] if x == x]
                if len(v) >= 2:
                    print(f"{k} {key} - reactive, {name}: {ci(v)} n={len(v)} turns")
        return
    for arm in (c.treat, c.base):
        ar = [r for r in rows if r.arm == arm]
        if len(ar) < 2:
            print(f"{k} {arm}: turns={len(ar)}")
            continue
        im = list(item_medians(ar, lambda r: r.offset).values())
        hang = [r.hang_lag for r in ar if r.hang_lag == r.hang_lag]
        hl = f"{statistics.median(hang):+.1f} ms" if hang else "n/a"
        print(
            f"{k} {arm}: turns={len(ar)} items={len(im)} offset {ci(im)}; "
            f"hangover lag (diagnostic) median {hl}"
        )
    tr = [r for r in rows if r.arm == c.treat]
    br = [r for r in rows if r.arm == c.base]
    d_off = paired(tr, br, lambda r: r.offset)
    if len(d_off) < 2:
        print(f"{k} paired: fewer than 2 common items")
        return
    n = len(d_off)
    print(f"{k} paired offset {c.treat} - {c.base}: {ci(d_off)} n={n} items")
    print(
        f"{k} paired TTFA {c.treat} - {c.base}: logged {ci(paired(tr, br, lambda r: r.ttfa))}; "
        f"from the replayed end {ci(paired(tr, br, file_ttfa))} n={n} items"
    )
    g = [x for x in paired(tr, br, _grid_offset) if x == x]
    if len(g) >= 2:
        print(f"{k} sensitivity, paired offset on the grid's median: {ci(g)} n={len(g)} items")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=REPO / ps.RAW)
    ap.add_argument("--jobs", type=int, default=4, help="replay processes")
    a = ap.parse_args()

    from importlib import metadata

    have = {k: metadata.version(k) for k in VERSIONS}
    if have != VERSIONS:
        raise SystemExit(f"the replay needs {VERSIONS}; installed {have}")
    comps = comparisons()
    runs: dict[str, Run] = {}
    params: dict[str, VadParams] = {}
    index: dict[str, bool] = {}
    for c in comps:
        for name in c.runs:
            if name in runs:
                continue
            run = load_run(a.raw / name)
            sw = run.meta.get("software") or {}
            if {k: sw.get(k) for k in VERSIONS} != VERSIONS:
                raise SystemExit(f"{name}: recorded {[sw.get(k) for k in VERSIONS]}")
            runs[name], params[name] = run, vad_params(run.meta)
            index[name] = has_file_index(run.meta["git_commit"])
    jobs: set[Job] = set()
    for n, r in runs.items():
        for path, start, _n in r.timeline:
            jobs.add(("primary", str(path), params[n], window_phase(int(start))))
            jobs.add(("grid", str(path), params[n], -1))
    ordered = sorted(jobs, key=lambda j: (j[0], j[1], j[3], j[2].stop_secs))
    n_files = len({j[1] for j in ordered})
    head = _git("rev-parse", "HEAD").stdout.decode().strip()
    dirty = "-dirty" if _git("status", "--porcelain").stdout.strip() else ""
    print(f"# ttfa_offset.py build {head}{dirty}; --jobs {a.jobs}; --raw {a.raw}")
    print("TTFA OFFSET: the logged end of speech against Silero replayed over the files")
    print(
        f"replay: {', '.join(f'{k} {v}' for k, v in VERSIONS.items())}; primary: the window "
        f"phase from the timeline, the first reset on the file's first window; grid: "
        f"{WINDOW_PHASES} window phases x {len(GRID_T0_MS)} reset phases; lead "
        f"{LEAD_CHUNKS * CHUNK_MS} ms, tail {TAIL_CHUNKS * CHUNK_MS} ms; {n_files} files, "
        f"{sum(j[0] == 'primary' for j in ordered)} primary replays; runs {len(runs)}; "
        f"VAD parameters {sorted({str(p) for p in params.values()})}"
    )
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        done = dict(ex.map(_replay_job, ordered))
    replays = {(j[1], j[2], j[3]): v for j, v in done.items() if isinstance(v, FileReplay)}
    grids = {(j[1], j[2]): v for j, v in done.items() if isinstance(v, Grid)}
    bad = Counter(fr.reason for fr in replays.values() if not fr.ok)
    print(
        f"primary replays: {len(replays)}; one region {len(replays) - sum(bad.values())}"
        + "".join(f"; {r} {n}" for r, n in sorted(bad.items()))
        + f"; grid: files with a variant not one region "
        f"{sum(g.n_ok < g.n for g in grids.values())} of {len(grids)}"
    )
    mapping = Counter("file index" if index[n] else "transcript alignment" for n in runs)
    print("mapping: " + ", ".join(f"{m} {n} runs" for m, n in sorted(mapping.items())))
    every: dict[tuple[str, int], float] = {}
    for c in comps:
        rows: list[TurnRow] = []
        excluded: Counter[str] = Counter()
        for name in c.runs:
            run = runs[name]
            pos = map_turns(run, index[name])
            rows += turn_rows(run, c.arm_of, pos, replays, grids, params[name], excluded)
        report(c, rows, excluded)
        for r in rows:
            every[(r.run, r.turn)] = r.offset
    v = sorted(every.values())
    print(
        f"ALL included turns, distinct: n={len(v)} turns in {len({k[0] for k in every})} runs; "
        f"offset median {statistics.median(v):+.1f} ms, p10 {v[int(0.1 * len(v))]:+.1f}, "
        f"p90 {v[int(0.9 * len(v))]:+.1f}"
    )


if __name__ == "__main__":
    main()
