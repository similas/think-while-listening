---
name: overleaf
description: "Use only when Ali asks to push the paper or the thesis to Overleaf or to bring Ali's Overleaf edits back into the repository. Covers the bundle, the pull-before-push rule, the commit and the token's handling. LaTeX is never compiled on the box."
disable-model-invocation: true
---

# Overleaf

The repository is the source of truth. Overleaf holds a BUILT BUNDLE of the
paper, so it can compile there and Ali can read and edit it. The direction is
one way, repository → Overleaf. Ali's edits on Overleaf come back into the
repository before the next push, so they are never overwritten.

| | |
|---|---|
| project | `https://www.overleaf.com/project/6afe31243c10ba01d9ef5ec7` (paper only) |
| git remote | `https://git.overleaf.com/6afe31243c10ba01d9ef5ec7`, user `git` |
| local clone | `~/.cache/twl-overleaf/paper`, user name and email from this repository's git config |
| hooks | `make hooks` writes secret-scan stubs into the clone's `.git/hooks` (pre-commit, pre-merge-commit, pre-push), calling this repository's `src/scripts/hooks`: its commits and pushes are scanned |
| token | `~/.config/overleaf/credentials`, mode 600, read by `credential.https://git.overleaf.com.helper=store --file ...` in `~/.gitconfig` |
| bundle | `dist/overleaf/paper/` (gitignored) |

THE TOKEN: never print it, paste it, put it in a URL, a command line, a commit,
a NOTES entry or a report. No credential is ever echoed or pasted inside a
session (CLAUDE.md §1). If it is ever seen in a session, Ali revokes it and
writes a new one into the credentials file by hand, outside any session. The
one exception: the token seen on 2026-11-18 stays, as Ali's accepted risk
(NOTES "2026-11-18 — DECISIONS on 7642e87 (Ali): token risk accepted,
credentials, corpora, labels, venv").

## 1. Pull first, always, and bring Ali's edits back

```bash
O=~/.cache/twl-overleaf/paper
git -C $O pull --ff-only
# the last commit we pushed names the repository commit it was built from
LAST=$(git -C $O log --format=%H --grep='^Paper: .* from [0-9a-f]\{7,\}' -1)
LAST=${LAST:-947b699}                      # the first push predates the "from <sha>" message
git -C $O log --oneline $LAST..HEAD        # anything here is an Overleaf edit
git -C $O diff $LAST..HEAD -- main.tex refs.bib > /tmp/overleaf-edits.patch
if [ -s /tmp/overleaf-edits.patch ]; then
  git apply --check --directory=paper /tmp/overleaf-edits.patch && git apply --directory=paper /tmp/overleaf-edits.patch
else
  echo "no Overleaf edits"
fi
```

Overleaf's own commit message for Ali's edits is "Update on Overleaf.". The
diff runs from our last push to Overleaf's head, so it holds only Ali's edits;
it never reverts repository work done since. A hunk that does not apply is
resolved by hand. Commit the edits in this repository before anything else.
An edit that types a number is not taken as is: the number goes back through
the `claim` skill. Files under `generated/` and `figures/` are never edited on
Overleaf. They are regenerated from the repository. The first push,
947b699 on 2026-11-18 ("Paper: sources, generated tables and figures from the
repository"), predates the "from <sha>" convention, hence the fallback.

## 2. Build the bundle

Real files, not the repository's symlink (`paper/figures → ../results/figures`):

```bash
rm -rf dist/overleaf/paper && mkdir -p dist/overleaf/paper/{generated,figures}
cp paper/main.tex paper/refs.bib dist/overleaf/paper/
cp paper/generated/*.tex dist/overleaf/paper/generated/
cp results/figures/paper_fig[1-5]_*.pdf dist/overleaf/paper/figures/
```

The build switches stay as committed (`\anonymous`, `\extended`; see the
header of `main.tex`). The anonymous submission is never pushed with author
metadata (`paper/INTERSPEECH_KIT_NOTES.md`, item 16).

## 3. Commit and push to Overleaf

```bash
diff -rq --exclude=.git dist/overleaf/paper $O | grep "^Only in $O"   # files only Overleaf has: Ali's; ask before removing
rsync -a --exclude .git dist/overleaf/paper/ $O/
git -C $O add -A
git -C $O commit -m "Paper: <what changed>, from $(git rev-parse --short HEAD)"
git -C $O push
```

The message must end "from <repository sha>": step 1 finds the last push by
it. Keep the subject within 60 characters, as for the repository's commits
(b0b762b's ran to 80). No attribution lines. Then report the repository sha pushed and what
changed.

## Compiling

LaTeX is never compiled on the box. Ali's step 7 (2026-11-18) asks for a
compile of the paper and the thesis after every change to a figure, table or
macro, reporting the page count under `\extendedfalse` and any overfull-box or
missing-package warnings. Overleaf compiles in Ali's browser, and its log and
page count are not readable from here. HOW (Ali, 2026-12-03, decision 1 (c)
with (a) now; NOTES "2026-12-03 — DECISIONS on 71f5031 (Ali)"):

- THE CI COMPILE, `.github/workflows/compile.yml`, on GitHub Actions, which
  Ali enables. On each push to `main` that touches `paper/`, `thesis/`,
  `presentation/`, `results/figures/`, the summary script or the workflow, it
  compiles the paper, the thesis and the slides (decision 5 (a), 2026-12-08) in
  the pinned TeX Live image and commits `compile/<commit>/summary.txt` and the
  gzipped logs (`<doc>.main.log.gz`, `<doc>.main.blg.gz`,
  `<doc>.latexmk.out.gz`) to the branch `compile-reports`. A second job
  (Ali, 2026-12-10) compiles the extended paper from a copy of `paper/` with
  `\extendedtrue` (the committed switches unchanged) and commits
  `compile/<commit>/summary-extended.txt` and `paper-extended.*.gz` beside
  them, after the first job. On a commit that has the second job (6b05f1f is the first), an absent
  `summary-extended.txt` means that job stopped before its push (its copy
  step checks the one switch line it changes); the run's log on GitHub says
  why, and the extended compile is reported as owed. At most one run
  per push, for its head commit; a run still pending when a newer push
  arrives is cancelled. Read it over SSH:

  ```bash
  git fetch origin compile-reports
  # HEAD's report, or its nearest ancestor's when no compiled source changed since
  c=""
  for x in $(git rev-list -n 50 HEAD); do
    git cat-file -e "origin/compile-reports:compile/$x/summary.txt" 2>/dev/null && { c=$x; break; }
  done
  if [ -n "$c" ] && git diff --quiet "$c" HEAD -- paper thesis results/figures \
       src/scripts/compile_summary.py .github/workflows/compile.yml; then
    git show "origin/compile-reports:compile/$c/summary.txt"
    git show "origin/compile-reports:compile/$c/summary-extended.txt" 2>/dev/null \
      || echo "no extended report"  # since 2026-12-10
    git show "origin/compile-reports:compile/$c/paper.main.log.gz" | zcat | grep -n 'Output written'
  else
    echo "no report covers HEAD's sources: the compile is owed"
  fi
  ```

  A report quotes its `BUILD` lines by script (copied, never retyped), with
  the commit it covers. The paper's page count is "under `\extendedfalse`"
  only when its switches line shows `\extendedfalse`: CI compiles whatever
  main.tex sets. A BUILD line with "lines at that width" above 0 means the
  log was wrapped and the counts may miss a message; "its error lines"
  above 0 means latexmk itself failed (they are listed under the line). A commit with no
  covering report is reported as owed. The image's TeX Live year must match
  the Overleaf projects' "TeX Live version" setting; a change of either is
  recorded in NOTES.
- OVERLEAF, for b0b762b (Ali's (a), 2026-12-03): Ali compiles it there and
  sends the page count and the warnings; they are compared with the CI's
  count for the same sources.
- THE THESIS compiles in CI as above, and on its own Overleaf project
  (section 4).

Until a report exists for a change, say that its compile is owed, and never
claim one happened.

## 4. The thesis (project 6b11a638efdc2df451aff338)

Ali's order of 2026-12-03 (audit/ali_msg_20261203b.txt): push the thesis to
this project after each chapter is rewritten and reviewed.

| | |
|---|---|
| project | `https://www.overleaf.com/project/6b11a638efdc2df451aff338` |
| git remote | `https://git.overleaf.com/6b11a638efdc2df451aff338`, user `git`, the same credential helper |
| local clone | `~/.cache/twl-overleaf/thesis`; then `make hooks OVERLEAF_CLONE=~/.cache/twl-overleaf/thesis` |
| bundle | `dist/overleaf/thesis/` (gitignored) |

Pull first, as for the paper, with `T=~/.cache/twl-overleaf/thesis` and the
last push found by `--grep='^Thesis: .* from [0-9a-f]\{7,\}'`. Ali's edits to
`main.tex` or `chapters/*.tex` come back with `--directory=thesis`, after
main.tex's hunk has its bibliography line put back to `../paper/refs`; an
edit to `refs.bib` goes to `paper/refs.bib`. Before the first push there is
no such commit: whatever the project holds is Overleaf's template or Ali's,
and it is listed and shown to Ali, never overwritten unread.

Bundle (real files; main.tex's `\bibliography{../paper/refs}` cannot reach out
of an Overleaf project, so the bundle carries refs.bib and points at it):

```bash
rm -rf dist/overleaf/thesis && mkdir -p dist/overleaf/thesis/{chapters,generated,figures}
sed 's#\\bibliography{../paper/refs}#\\bibliography{refs}#' thesis/main.tex > dist/overleaf/thesis/main.tex
grep -q '\\bibliography{refs}' dist/overleaf/thesis/main.tex   # the rewrite happened
cp thesis/main.xmpdata paper/refs.bib dist/overleaf/thesis/
cp thesis/chapters/*.tex dist/overleaf/thesis/chapters/
cp thesis/generated/*.tex dist/overleaf/thesis/generated/
# every figure a chapter includes, and no other
grep -ho 'includegraphics\(\[[^]]*\]\)\?{[^}]*}' thesis/chapters/*.tex thesis/main.tex \
  | sed 's/.*{\(.*\)}/\1/' | sort -u | while read f; do cp "results/figures/$f" dist/overleaf/thesis/figures/; done
```

Commit and push as in section 3, with the bundle and clone above and the
message "Thesis: <chapter or what>, from <repository sha>".
