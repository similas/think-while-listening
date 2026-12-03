# Project constitution — think-while-listening

You are working on Ali Salimi Sadr's M.Sc. thesis project at Concordia University:
**resource-budgeted think-while-listening for on-device cascaded voice agents**.
Read `RESEARCH_BRIEF_v3.md` (GOVERNING: the window allocator — what is being
built, the order of work, the approval gates), `RESEARCH_BRIEF_v2.md` (§0–§5
positioning, competitors, systems bridge, threats to novelty, metrics; v3
supersedes its §6–§9 and §11) and `RESEARCH_BRIEF.md` (v1; authoritative for the
Concordia thesis format §9 and the presentation §10) before any design or writing
decision. Where they disagree: v3 > v2 > v1. When a brief and your instincts
disagree, the brief wins; if a brief is wrong, say so and propose an edit rather
than silently deviating.

## 1. Authorship and version control — non-negotiable

- Every commit is authored by Ali Salimi Sadr. Never add `Co-Authored-By`,
  `Generated with`, `Signed-off-by`, or any tool/assistant attribution to any
  commit message, file header, docstring, README, paper, thesis, or slide.
  `includeCoAuthoredBy` is disabled in `.claude/settings.json`; do not override it.
- Never mention the name of any AI assistant, model, or vendor anywhere in the
  repository. If you would write it, write nothing instead.
  ONE EXCEPTION (Ali, 2026-10-13): the generative-AI disclosure sections of
  the paper and the thesis are the only places the assistant is named; required
  by venue and university policy.
- Commit messages: imperative mood, one line, ≤ 60 characters, self-contained,
  no trailing period, no body unless a body is strictly necessary to explain a
  non-obvious decision (then ≤ 3 short lines). Examples:
  `add streaming stt with partial-transcript events`,
  `measure stt latency under concurrent decode`,
  `fix energy integration off-by-one at turn boundary`.
- Commit small and often (one logical change each). Push after every commit:
  `git push origin main`. If push fails, stop and report; never force-push.
- Never rewrite history. Never commit secrets, model weights, or raw audio
  containing real people other than Ali. `.gitignore` these and keep them under
  `results/raw/` locally. ONE EXCEPTION (Ali, 2026-11-18): the third-party
  corpora of the learned-committer phase live in `~/corpora`, outside the
  repository and the deposit, fetched by `src/scripts/fetch_corpora.sh` (pinned
  revisions and sha256s); every label file cites their `SHA256SUMS`.
- NO CREDENTIAL IS EVER ECHOED OR PASTED INSIDE A SESSION (Ali, 2026-11-18):
  not printed, not typed into a prompt, not on a command line, not in a URL. A
  credential goes into its file by hand, outside any session. The coding tool's
  home, `~/.claude` (session logs and settings), is never deposited and is
  excluded from any archive of the home directory.

## 2. Scientific integrity — non-negotiable

- Never fabricate, estimate, extrapolate, or "fill in" a number. Every figure,
  table cell, and quantitative claim in `paper/`, `thesis/`, `presentation/`,
  and `README.md` must be produced by a script in `src/` from a log in
  `results/raw/`, and must be reproducible by `make results`.
- Every results artifact records the git commit hash, config hash, timestamp,
  device power mode, and software versions that produced it.
- Report medians and p95 with bootstrap 95% confidence intervals over ≥ 3
  independent runs (different seeds and shuffled item order). State n everywhere.
- Prefer a smaller honest claim over a larger unsupported one. If an experiment
  fails or a hypothesis is refuted, that is a result — record and report it.
- Never report an agreement, accuracy, or firing statistic without its MARGINAL
  RATES: fires/total per arm, positives/total, or the equivalent base rate. A
  statistic computed over a constant is degenerate and must be flagged as such,
  never reported as a result. (2026-09-16: the two-engine evaluation reported
  100% T-SEM agreement between engines; neither engine had fired once, because
  the trigger was dead on punctuated partials. The marginal rate would have
  shown it immediately.)
- NEVER compare absolute cache_n (or any absolute prefix-reuse count) across
  arms whose system prompts differ: the constant head dominates it. Report
  RE-EVALUATED TOKENS AS A FRACTION OF PROMPT LENGTH. (2026-09-17: speculative
  cache_n 46 against REACTIVE's 31 looked like reuse; the PREDGEN head alone is
  45 tokens and the PLAIN head 25, so the whole difference was head size.)
- COMMON SUPPORT. When a configuration changes which items it covers, report
  paired deltas on the COMMON-SUPPORT set and on the newly covered set
  SEPARATELY. Never pool them: a pooled mean compares different populations and
  can invert the sign of the effect. (2026-09-17: two-engine STT appeared to
  reduce anticipation lead 897 -> 561 ms pooled; on the six utterances both
  configurations covered it RAISED it 897 -> 1685 ms, and the nine newly covered
  utterances simply had shorter leads.)
- Do not rename baselines or metrics to obscure comparison with prior work. Use
  the metric names and definitions in `RESEARCH_BRIEF_v2.md` §5.
- When you are uncertain whether a package, model, or dependency exists or works
  on aarch64/JetPack 6, check on the machine before asserting it. Do not plan
  around unverified claims.

## 3. Engineering standard

Write as a principal engineer whose code will be read by strangers for years.

- Python ≥ 3.10, one package under `src/twl/`, `pyproject.toml` with
  `ruff` (lint+format), `mypy --strict` on `src/twl`, `pytest` with coverage.
  `make check` must pass (secret scan, ruff, mypy, pytest) before every commit that
  touches `src/`. `make hooks`, once per clone, installs the secret-scan hooks
  (pre-commit, pre-merge-commit, pre-push).
- Full type hints; `dataclass(frozen=True)`/`pydantic` for configs; no `Any` in
  public signatures; no bare `except`; no global mutable state; no print — use
  `structlog`/`logging` with structured JSON lines.
- Every module has a docstring stating its responsibility and its invariants.
  Every non-trivial function has a docstring with Args/Returns/Raises. Comments
  explain *why*, never *what*.
- Deterministic where possible: seeds threaded through configs; nondeterminism
  (GPU, timing) is measured, not hidden.
- Configuration is data: YAML under `src/configs/`, validated at load; the CLI
  (`typer`) takes a config path plus overrides. No magic constants in code.
- Timing is first-class: use `time.perf_counter_ns()`; one clock; all timestamps
  in a turn share an origin; log every stage boundary.
- Small, composable functions; explicit interfaces (`Protocol`) between stages
  (transport, VAD, STT, trigger, LLM, TTS, controller, telemetry) so any stage
  can be swapped or mocked in tests.
- Tests: unit tests for the controller math and metric computations with
  hand-checked fixtures; an integration test that runs the pipeline on a 5-second
  synthetic turn end-to-end with mocked models; a smoke test that runs the real
  models on one utterance. Tests must run on the Jetson in < 5 minutes.
- Errors are loud, early, and specific. Fail fast on misconfiguration.
- No dead code, no commented-out code, no TODOs without an issue-style note and
  owner in `results/NOTES.md`.

## 4. Repository layout (exactly this; do not add top-level folders)

    README.md  CLAUDE.md  RESEARCH_BRIEF.md  RESEARCH_BRIEF_v2.md  RESEARCH_BRIEF_v3.md
    LICENSE  .gitignore  Makefile  pyproject.toml
    src/            package `twl/`, `configs/`, `scripts/`, `tests/`
    results/        raw/ (jsonl logs, gitignored if large) · tables/ · figures/ · NOTES.md
    paper/          LaTeX (Interspeech/ISCA style + extended arXiv version) · figures symlinked from results/figures
    presentation/   LaTeX Beamer (metropolis, 16:9) + speaker notes
    thesis/         LaTeX, Concordia format (RESEARCH_BRIEF.md §9), PDF/A output

Root-level files are allowed; no other top-level folders. ONE EXCEPTION,
following Ali's decision of 2026-12-03 to compile in CI (his decision 1 (c)):
`.github/workflows/compile.yml`, where GitHub requires a workflow to live.

## 5. The machine (facts — do not assume otherwise)

- NVIDIA Jetson Orin Nano Super Developer Kit, 8 GB unified CPU/GPU memory
  (≈7.6 GB usable, ≈5.5–6 GB after OS). JetPack 6.2.1 / L4T 36.4.4. Ampere GPU,
  6× Cortex-A78AE. Power mode MAXN_SUPER (`nvpmodel -m 2`); `jetson_clocks` does
  not persist across reboots — set it explicitly in every experiment script and
  record it. Root on NVMe. Headless (`multi-user.target`) is preferred; an 8 GB swap
  file on NVMe exists as an OOM cushion, not as working memory — any experiment
  that swaps is invalid and must be flagged.
- The box has OOM-frozen several times under full model load and has shown
  memory creep across turns with the same stack running. Treat memory as the
  first-class constraint. Log free memory per turn.
- Installed and working: `faster-whisper` (CTranslate2), `llama-server`
  (llama.cpp) serving a quantized Gemma, Piper TTS (CPU), Pipecat 0.0.108
  (pinned — later versions hit an aarch64 wheel wall), `onnxruntime` 1.23.2
  with **CPU and Azure providers only — there is no CUDA execution provider**.
  Kokoro-GPU and Piper `use_cuda` are therefore not available.
- **PyTorch is not installed**, deliberately (≈2–2.5 GB). Anything requiring
  torch (NeMo, the Mimi codec behind the EPA checkpoint, most HF pipelines)
  is a decision point, not a default: propose it, state the memory cost, and
  wait for approval. Prefer torch-free paths (llama.cpp, CTranslate2, ONNX-CPU).
- Audio (verified on the box 2026-09-15): capture is a **reSpeaker XVF3800
  4-Mic Array** (Seeed, USB 2886:001a, firmware bcdDevice 2.0a) running in
  **USB-audio mode**, presenting a DSP-processed **2-channel 16 kHz S16_LE**
  stream — beamforming, on-chip AEC and de-reverb are applied upstream of us,
  and the raw 4-mic signal is NOT exposed. Playback is a **Jieli UACDemoV1.0
  USB sink** (`alsa_output.usb-Jieli_Technology_UACDemoV1.0_...`). The EMEET
  webcam/mic is **absent** (not in `lsusb`, no `/dev/video*`). Because the
  front-end is a DSP, every perception result is a property of the pipeline
  *behind this firmware*: `twl.audio_device.capture_path_info()` records the
  firmware revision, USB-audio channel count, ALSA format and negotiated
  PipeWire node in every run header, and the paper's setup section reports
  them. Query devices with `wpctl status` / `arecord -l`; never hard-code.
- Telemetry: `tegrastats` / `jtop` expose VDD_IN power, GPU/CPU utilization,
  memory, and temperatures. Energy per turn = ∫ VDD_IN dt over the turn window,
  sampled at ≥ 10 Hz. Report idle baseline power so per-turn energy is net of idle.
- Remote access is over Tailscale; sessions drop. Always work inside `tmux`.
  Long experiments must be resumable and checkpoint progress to `results/raw/`.

## 6. Working rules

- Work in the phases defined in the kickoff prompt. Do not start a phase until
  the previous phase's acceptance criteria are met, committed, and pushed, and
  the user has said "go".
- Before installing anything heavy (> 200 MB or torch-adjacent), before any
  experiment expected to run > 30 minutes, and before any design decision that
  changes the research claims, metrics, or benchmarks: stop and ask.
- **Before any gate report, DECISION, or pre-registration, run the reviewer
  subagent (`.claude/agents/reviewer.md`) on the draft and resolve every
  finding or state why not. Only findings that survive come to the user.**
  Every report carries a one-line footer: `reviewer: N findings, M resolved`,
  or `reviewer: no findings`.
- On every commit, the reviewer also reads the staged diff for secrets (its
  item 13; Ali, 2026-11-18).
- **PROJECT SKILLS ARE MANDATORY FOR THEIR STEPS** (Ali, 2026-11-18). Each
  skill in `.claude/skills/` holds the procedure and the templates for one step.
  Use it before and during that step:
  `preregister`, `run`, `score`, `notes`, `claim`, `report`, `overleaf`,
  `release`, `labels` and `review`. Ali starts `run`, `overleaf` and `release`
  with `/run`, `/overleaf` and `/release`; they are never loaded on their own,
  so on a GO or a request given in words, read that SKILL.md before acting.
  Where a skill disagrees with this file or with a committed NOTES decision
  of Ali's, those win, and the skill is corrected in the same commit that
  finds it.
- Keep `results/NOTES.md` as a dated lab notebook: what was run, what was
  observed, what surprised you, what is unresolved. Terse. Facts only.
- Any run with swap activity, an OOM, or a thermal-throttle event is recorded
  and flagged invalid — never silently dropped or quietly rerun.
- **A corpus-dependent constant in the harness is a bug waiting for a new
  corpus.** Anything whose correct value depends on how long the utterances or
  the replies are must be DERIVED FROM THE CORPUS at run time, or replaced by
  waiting for the event it was standing in for. A constant calibrated on one
  set and carried to another fails silently, because the run still completes
  and still prints numbers. Two failed this way on 2026-09-22:
    - `gap_ms = 1500`, the silence between files, calibrated on 1.6-3.8 s dev
      utterances with one-sentence replies. On 15.4 s utterances the reply tail
      is 7.0 s (p95 9.5), so the next utterance began 5.5 s before the reply
      finished and 80 files became 94 turns. REPLACED by a gate that waits for
      observed silence; `gap_ms` is now only the pause after the reply.
    - the partial cadence, set from tiny's OFFLINE decode (median 759 ms)
      when the in-pipeline figure is 1294 ms (p95 1958). The failure is a DUTY
      CYCLE on shared cores, not a queue: the partial loop awaits each decode,
      so decodes never overlap each other and nothing backs up. What varies is
      the fraction of wall time the recognizer holds cores 3-5.
          1.0 s cadence: decode 1294 ms / achieved 1346 ms = duty 0.96 -> the
            VAD was starved and 80 files became 94 turns
          2.5 s cadence: decode 1599 ms / achieved 2490 ms = duty 0.64 -> held
      DERIVED from the in-pipeline measurement now, and recorded in the config
      with its n.
  Where neither is possible, the run must assert the constant still holds and
  abort if it does not.

- **`results/raw/` is the only copy of every measurement** and is gitignored by
  §1, so it is backed up nightly to the Mac — storage only, never compute:

      src/scripts/backup_results.sh          # push-only rsync of results/raw/
      ~/.config/systemd/user/twl-backup.timer   # 04:30 nightly, Persistent=true
      TWL_BACKUP_DEST=user@host:/path        # set in ~/.config/twl/backup.env

  Push only, never pull: a pull could overwrite a measurement with a stale copy
  and there is no reconciliation logic. `--append-verify`, not `--delete` — a
  file that vanishes locally is not deleted remotely, which is the case this
  exists for. It skips itself while `run_reactive.py` is in flight, because
  rsync competes for the SD card and the cores the recognizer is timed on.
  Nothing in the repo reads from the backup and no analysis runs on the Mac.
- **RULES ADOPTED FROM `RESEARCH_BRIEF_v3.md` §9** (three void runs in one day,
  three proxies):
  - A harness waits for the **event** it depends on, never a proxy (a count, a
    silence, a clock).
  - Every turn outside a VAD split pair that has a VAD stop, in file playback,
    is checked against **its own file's end of speech**, not the pipeline's
    opinion: the file's end is looked up by the file index read at the
    turn's open (from b5bea37, 2026-11-24), and one divergence outside a
    split pair voids the run. Before that, runs were checked live only up to
    their first split; the cited runs' later turns were checked post hoc from
    the playback timeline, 80 of them not located (NOTES 2026-11-24).
  - The abort record is written **before** the abort.
  - A shared-core penalty is a penalty whether or not a lock is held. Every run
    with partials reports the in-flight-at-endpoint rate.
  - A constant that depends on the corpus is derived at run time or asserted at
    start.

- **Never edit a script that is executing.** bash reads a script incrementally
  by byte offset, so editing the source shifts the interpreter's position and
  it will execute fragments of lines. On 2026-09-15 that restarted a thermal
  soak on an already-hot board and drove tj to 96.8 C, past the 95 C hardware
  trip. Long-running scripts therefore SNAPSHOT THEMSELVES into
  `results/raw/script_snapshots/` and exec the copy; the file under `src/` is
  never the file being executed. Edit freely — the running copy is immune.
- **Every soak runs under the independent watchdog**
  (`src/scripts/thermal_watchdog.py`), started before the load, guarding by
  pid, sharing no control flow with what it guards: it kills the load and runs
  `jetson_clocks --restore` on breach even if the load has wedged.
- **Thermal ceilings and preconditions.** tj trips: 74 C active throttle,
  95 C hardware throttle, 104.5 C shutdown. A soak REFUSES to start above
  65 C (never stack a soak on a hot board) and ABORTS above 85 C. The target
  is "throttle active" (tj >= 74 C held for a minute), not maximum
  temperature: the pipeline alone reaches 73 C, so the state needs a nudge,
  not a furnace.
- The user is a senior ML engineer with production voice-agent experience and
  an expert on this specific machine. When they correct you about the machine,
  they are usually right; update the relevant brief and say so.