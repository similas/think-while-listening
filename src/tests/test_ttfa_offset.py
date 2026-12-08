"""src/scripts/ttfa_offset.py on synthetic inputs: the replay's regions, its
audio clock, the offset's sign, the exclusions, the mapping, the pairing and
the fidelity gate. No test replays recorded audio: the registration comes
before the script's first run on real data."""

from __future__ import annotations

import importlib.util
import sys
import wave
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "src" / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


to = _load("ttfa_offset")
P = to.VadParams(0.7, 0.2, 0.8, 0.6)


def test_regions_one_region_with_a_resumption() -> None:
    s = ["QUIET", "STARTING", "STARTING", "SPEAKING", "SPEAKING", "STOPPING"]
    s += ["SPEAKING", "STOPPING", "STOPPING", "QUIET", "QUIET"]
    regs, complete = to.regions(s)
    assert complete
    assert regs == [to.Region(onset=3, quiet=9, last_stop=7, resumed=1)]


def test_regions_aborted_start_and_an_open_region() -> None:
    s = ["STARTING", "QUIET", "STARTING", "SPEAKING", "STOPPING", "QUIET"]
    s += ["STARTING", "SPEAKING", "STOPPING"]
    regs, complete = to.regions(s)
    assert regs == [to.Region(3, 5, 4, 0)]
    assert not complete


class Stub:
    """Scripted analyzer: state by stream index; records the silero clock."""

    def __init__(self, onset: int, stop: int, quiet: int, second: bool = False) -> None:
        self.onset, self.stop, self.quiet, self.second = onset, stop, quiet, second
        self.i = 0
        self.times: list[float] = []

    def _run_analyzer(self, _chunk: bytes) -> str:
        import pipecat.audio.vad.silero as silero

        self.times.append(silero.time.time())
        i, self.i = self.i, self.i + 1
        if self.i == 1:  # a reset phase shifts this stub's end by whole seconds
            self.quiet += int(self.times[0]) * 4
        if self.second and self.quiet + 10 <= i < self.quiet + 20:
            return "SPEAKING" if i < self.quiet + 15 else "STOPPING"
        if self.second and i >= self.quiet + 20:
            return "QUIET"
        if i < self.onset:
            return "QUIET"
        if i < self.stop:
            return "SPEAKING"
        return "STOPPING" if i < self.quiet else "QUIET"


def test_replay_variant_runs_on_the_audio_clock() -> None:
    import pipecat.audio.vad.silero as silero

    real = silero.time
    stub = Stub(onset=60, stop=70, quiet=90)
    chunks = [b"\x01" * to.CHUNK_BYTES] * 10
    with to.audio_clock() as clock:
        regs, complete = to.replay_variant(chunks, stub, clock, 3, 1000)
    assert silero.time is real
    assert len(stub.times) == to.LEAD_CHUNKS + 3 + 10 + to.TAIL_CHUNKS
    assert stub.times[0] == 1.0 and abs(stub.times[5] - 1.1) < 1e-9
    lead = to.LEAD_CHUNKS + 3
    # t0 = 1 s: the stub's QUIET moves by 4 chunks
    assert complete and regs == [to.Region(60 - lead, 94 - lead, 70 - lead, 0)]


def test_the_primary_window_phase_and_first_reset_are_the_live_streams() -> None:
    # 320 * k samples put the window at the same offset when k agrees mod 8
    for start in (0, 7, 99, 1234):
        lead = to.LEAD_CHUNKS + to.window_phase(start)
        assert (lead * 320) % 512 == (start * 320) % 512
    # the clock reaches the reset period exactly at the file's first chunk
    for wp in range(to.WINDOW_PHASES):
        t0 = to.primary_t0_ms(wp)
        assert t0 + to.CHUNK_MS * (to.LEAD_CHUNKS + wp) == to.RESET_MS
        assert t0 + to.CHUNK_MS * (to.LEAD_CHUNKS + wp - 1) < to.RESET_MS


def test_the_primary_replay_resets_silero_on_the_files_first_window() -> None:
    """Real Silero: after the replay, its last reset is the file's first window."""
    a = to.silero_factory(P)
    with to.audio_clock() as clock:
        to.replay_variant([b"\x00" * to.CHUNK_BYTES] * 10, a, clock, 2, to.primary_t0_ms(2))
    first_window = to.RESET_MS / 1000.0
    assert first_window <= a._last_reset_time <= first_window + to.CHUNK_MS / 1000.0


def test_replay_primary_one_variant() -> None:
    fr = to.replay_primary([b"\x00" * to.CHUNK_BYTES] * 10, P, 0, lambda _p: Stub(60, 70, 90))
    # primary t0 = 4.0 s at phase 0: this stub's QUIET moves by 4 * 4 chunks
    assert fr == to.FileReplay(True, "", (90 + 16 - 60) * 20, (90 + 16 - 70) * 20, 0)


def test_replay_grid_medians_and_spread_over_variants() -> None:
    g = to.replay_grid([b"\x00" * to.CHUNK_BYTES] * 10, P, lambda _p: Stub(60, 70, 90))
    # the clock starting at 0..4 s moves this stub's QUIET by 0, 4, .., 16 chunks
    assert (g.n, g.n_ok) == (40, 40)
    assert g.r_med_ms == (90 + 8 - 60) * 20 and g.spread_ms == 16 * 20


def test_replays_exclude_a_split_or_an_open_region() -> None:
    chunks = [b"\x00" * to.CHUNK_BYTES] * 10
    split = to.replay_primary(chunks, P, 0, lambda _p: Stub(60, 70, 90, second=True))
    assert (split.ok, split.reason) == (False, "replay split")
    late = to.replay_primary(chunks, P, 0, lambda _p: Stub(60, 70, 10_000))
    assert (late.ok, late.reason) == (False, "replay incomplete")
    g = to.replay_grid(chunks, P, lambda _p: Stub(60, 70, 10_000))
    assert g.n_ok == 0 and g.r_med_ms != g.r_med_ms


def _wav(path: Path, n_samples: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * n_samples)


def _run(tmp: Path, turns: list[dict[str, Any]], stages: dict[int, Any], start: int = 0) -> Any:
    wav = tmp / "a.wav"
    _wav(wav, 16000)  # 1 s: 50 chunks
    return to.Run(
        "r1", {"config_path": "x/commit_wl_stop.yaml"}, turns, stages, {}, [[str(wav), start, 50]]
    )


def _turn(n: int, stopped: float = 1500.0) -> dict[str, Any]:
    st = {"vad_user_started": 0.0, "vad_user_stopped": stopped, "speech_end_est": stopped - 800}
    st["audio_out_first"] = stopped + 1200
    return {"turn": n, "valid": True, "stages_ms": st, "spec": {}}


def _grids(path: str) -> dict[Any, Any]:
    return {(path, P): to.Grid(40, 40, 1380.0, 40.0)}


def test_offset_sign_file_ttfa_fidelity_and_hangover(tmp_path: Path) -> None:
    run = _run(
        tmp_path,
        [_turn(1)],
        {1: [("vad_stopping", 740.0), ("vad_resumed", 760.0), ("vad_stopping", 800.0)]},
        start=53,  # window phase 3
    )
    path = run.timeline[0][0]
    replays = {(path, P, 3): to.FileReplay(True, "", 1400.0, 690.0, 1)}
    ex: Counter[str] = Counter()
    rows = to.turn_rows(run, lambda _r, _t: "STOP", {1: 0}, replays, _grids(path), P, ex)
    (r,) = rows
    # logged end 100 ms later than the replay's: measured TTFA 100 ms short
    assert r.offset == 100.0 and r.offset_grid == 120.0
    assert r.ttfa == 2000.0 and to.file_ttfa(r) == 2100.0
    assert r.agree and r.spread == 40.0
    assert r.hang_lag == (1500.0 - 800.0) - 690.0
    assert r.item == "a.wav" and not ex
    other = {(path, P, 3): to.FileReplay(True, "", 1400.0, 690.0, 0)}
    (r0,) = to.turn_rows(run, lambda _r, _t: "STOP", {1: 0}, other, _grids(path), P, ex)
    assert not r0.agree  # one resumption logged, none replayed


def test_exclusions_are_counted(tmp_path: Path) -> None:
    bad = _turn(4)
    del bad["stages_ms"]["audio_out_first"]
    turns = [_turn(1), _turn(2), {**_turn(3), "valid": False}, bad, _turn(5)]
    run = _run(tmp_path, turns, {})
    path = run.timeline[0][0]
    ok = {(path, P, to.window_phase(0)): to.FileReplay(True, "", 1400.0, 700.0, 0)}
    ex: Counter[str] = Counter()
    pos = {1: 0, 2: 0, 4: 0}  # turns 1 and 2 share the file: a live split
    assert to.turn_rows(run, lambda _r, _t: "STOP", pos, ok, _grids(path), P, ex) == []
    assert ex == Counter(
        {"live split": 2, "invalid or warm-up": 1, "missing marks": 1, "unmapped": 1}
    )
    ex2: Counter[str] = Counter()
    split = {(path, P, to.window_phase(0)): to.FileReplay(False, "replay split")}
    to.turn_rows(run, lambda _r, _t: "STOP", {1: 0}, split, _grids(path), P, ex2)
    assert ex2["replay split"] == 1


def test_file_changed_since_the_run_is_excluded(tmp_path: Path) -> None:
    run = _run(tmp_path, [_turn(1)], {})
    run.timeline[0][2] = 49
    ex: Counter[str] = Counter()
    rows = to.turn_rows(run, lambda _r, _t: "STOP", {1: 0}, {}, {}, P, ex)
    assert rows == [] and ex == Counter({"file changed": 1})


def _manifest(tmp: Path, names: list[str], refs: list[str]) -> None:
    (tmp / "manifest.csv").write_text(
        "file,turn,transcript\n"
        + "".join(f"{n},{i},{t}\n" for i, (n, t) in enumerate(zip(names, refs, strict=True)))
    )


def test_map_turns_by_file_index_and_by_alignment(tmp_path: Path) -> None:
    names = ["f1.wav", "f2.wav", "f3.wav"]
    refs = ["what is two plus two", "name a colour of the sky", "count to three please"]
    _manifest(tmp_path, names, refs)
    tl = [[str(tmp_path / n), 0, 1] for n in names]
    utt = [{"turn": k, "utterance": u} for k, u in ((1, 1), (2, 2), (3, 2), (4, 3), (5, 9))]
    run = to.Run("r", {}, utt, {}, {}, tl)
    assert to.map_turns(run, True) == {1: 0, 2: 1, 3: 1, 4: 2}
    said = [refs[0], "name a colour", "of the sky", refs[2]]
    run2 = to.Run(
        "r", {}, [{"turn": k + 1, "transcript": s} for k, s in enumerate(said)], {}, {}, tl
    )
    assert to.map_turns(run2, False) == {1: 0, 2: 1, 3: 1, 4: 2}


def test_a_file_played_twice_is_two_positions_not_a_live_split(tmp_path: Path) -> None:
    names = ["f1.wav", "f2.wav"]
    refs = ["what is two plus two", "name a colour of the sky"]
    _manifest(tmp_path, names, refs)
    for n in names:
        _wav(tmp_path / n, 16000)
    tl = [[str(tmp_path / n), 0, 50] for n in ("f1.wav", "f2.wav", "f1.wav")]
    turns = [{**_turn(k + 1), "transcript": refs[i]} for k, i in enumerate((0, 1, 0))]
    run = to.Run("r", {}, turns, {}, {}, tl)
    pos = to.map_turns(run, False)
    assert pos == {1: 0, 2: 1, 3: 2}
    f1, f2 = str(tmp_path / "f1.wav"), str(tmp_path / "f2.wav")
    wp = to.window_phase(0)
    reps = {(f, P, wp): to.FileReplay(True, "", 1400.0, 700.0, 0) for f in (f1, f2)}
    grids = {(f, P): to.Grid(40, 40, 1400.0, 0.0) for f in (f1, f2)}
    ex: Counter[str] = Counter()
    rows = to.turn_rows(run, lambda _r, _t: "reactive", pos, reps, grids, P, ex)
    assert [r.item for r in rows] == ["f1.wav", "f2.wav", "f1.wav"] and not ex


def _row(item: str, arm: str, offset: float, ttfa: float = 1000.0, **kw: Any) -> Any:
    base = {"agree": True, "spread": 0.0, "hang_lag": 0.0, "spec": {}, "run": "r", "turn": 0}
    base["offset_grid"] = offset
    return to.TurnRow(item=item, arm=arm, offset=offset, ttfa=ttfa, **{**base, **kw})


def test_paired_over_common_items_by_item_medians() -> None:
    t = [_row("a", "T", 10), _row("a", "T", 30), _row("b", "T", 5), _row("c", "T", 99)]
    b = [_row("a", "B", 0), _row("b", "B", 15)]
    assert to.paired(t, b, lambda r: r.offset) == [20.0, -10.0]


def test_fidelity_gate() -> None:
    rows = [_row("a", "T", 0, agree=i < 7) for i in range(10)]
    assert to.fidelity(rows)[4].startswith("NOT MEASURED")
    rows = [_row("a", "T", 0, agree=i < 9, spread=80.0) for i in range(10)]
    assert to.fidelity(rows)[4].startswith("IMPRECISE")
    rows = [_row("a", "T", 0, spread=40.0) for _ in range(10)]
    assert to.fidelity(rows)[4] == "ok"
    # a turn without a grid spread is counted apart, not read as a small spread
    rows = [_row("a", "T", 0, spread=40.0)] * 9 + [_row("a", "T", 0, spread=float("nan"))]
    _share, med, _p90, no_spread, verdict = to.fidelity(rows)
    assert (med, no_spread, verdict) == (40.0, 1, "ok")
    nan = [_row("a", "T", 0, spread=float("nan")) for _ in range(3)]
    assert to.fidelity(nan)[3:] == (3, "IMPRECISE (grid spread)")


def test_thinker_penalties_against_same_item_reactive_in_run() -> None:
    rows = [
        _row("a", "reactive", 10),
        _row("a", "reactive", 30),
        _row("a", "spec_continue", 50, spec={"tokens_produced": 3, "cancelled": True}),
        _row("a", "spec_continue", 5, spec={"tokens_produced": 3, "cancelled": False}),
        _row("a", "spec_continue", 70, spec={"tokens_produced": 0, "cancelled": True}),
        _row("b", "spec_continue", 70, spec={"tokens_produced": 2, "cancelled": True}),
    ]
    pen = to.thinker_penalties(rows, lambda r: r.offset)
    assert pen == {"still running": [30.0], "finished": [-15.0]}


def test_comparisons_follow_the_claims_run_lists() -> None:
    c = {x.key: x for x in to.comparisons()}
    sizes = {k: len(v.runs) for k, v in c.items()}
    assert sizes == {
        "p3_multi": 6,
        "p3_dev": 6,
        "pass2": 6,
        "p9c": 6,
        "residency": 5,
        "residency_full": 6,
        "partials_dev": 6,
        "thinker": 11,
    }

    def arm(key: str, cfg: str) -> Any:
        return c[key].arm_of(to.Run("x", {"config_path": f"src/configs/{cfg}"}, [], {}, {}, []), {})

    assert arm("p3_multi", "commit_wl_stop_gate.yaml") == "STOP"
    assert arm("p3_dev", "reactive_nopartial.yaml") == "NOPARTIAL"
    assert arm("p9c", "commit_wl_proc1.yaml") == "RACE"
    assert arm("residency", "reactive_nopartial_unloaded.yaml") == "UNLOADED"
    assert arm("residency_full", "reactive_nopartial.yaml") == "RESIDENT"


def test_vad_params_and_the_file_index_from_the_runs_commit() -> None:
    meta = {"git_commit": "35c26f8", "config_path": "src/configs/reactive.yaml"}
    assert to.vad_params(meta) == P
    assert to.has_file_index("a30db4a") and not to.has_file_index("35c26f8")


def test_vad_params_of_a_dirty_tree_run_check_the_config_hash() -> None:
    import hashlib
    import subprocess

    import pytest

    cfg = "src/configs/reactive.yaml"
    raw = subprocess.run(["git", "show", f"35c26f8:{cfg}"], cwd=REPO, capture_output=True).stdout
    meta = {"git_commit": "35c26f8-dirty", "config_path": cfg}
    assert to.vad_params({**meta, "config_hash": hashlib.sha256(raw).hexdigest()}) == P
    with pytest.raises(SystemExit, match="not the run's config"):
        to.vad_params({**meta, "config_hash": "0" * 64})
    assert not to.has_file_index("35c26f8-dirty") and to.has_file_index("a30db4a-dirty")


def test_replay_primary_starts_the_clock_at_its_phases_t0() -> None:
    stubs: list[Stub] = []

    def make(_p: Any) -> Stub:
        stubs.append(Stub(60, 70, 90))
        return stubs[-1]

    to.replay_primary([b"\x00" * to.CHUNK_BYTES] * 10, P, 3, make)
    assert stubs[0].times[0] == to.primary_t0_ms(3) / 1000.0
    assert len(stubs[0].times) == to.LEAD_CHUNKS + 3 + 10 + to.TAIL_CHUNKS


def test_vad_params_refuses_a_hangover_under_two_windows(monkeypatch: Any) -> None:
    import subprocess

    import pytest

    cfg = b"vad:\n  confidence: 0.7\n  start_secs: 0.2\n  stop_secs: 0.03\n  min_volume: 0.6\n"
    done = subprocess.CompletedProcess(["git"], 0, stdout=cfg, stderr=b"")
    monkeypatch.setattr(to, "_git", lambda *_a: done)
    with pytest.raises(SystemExit, match="under two windows"):
        to.vad_params({"git_commit": "x", "config_path": "c.yaml"})
