# AGENTS.md — C17 Self-Supervised Real-World Image Denoising

Instructions for every coding agent (Codex, Claude Code, others) working in this repo.
`CLAUDE.md` imports this file, so keep shared rules **here** only.

## Project in one paragraph

CSE681 team project C17: denoise real smartphone noise (SIDD sRGB) **without clean training
targets**, and compare against classical filters (BM3D, NLM) and a supervised DnCNN if time permits. M1 and
M2 are submitted; we are now doing **M3**: final model, full SIDD + DND table, ablation,
final LaTeX report, slides, and **double-click executables the instructor runs himself**.
The plan and task board is `docs/M3_PLAN.md` — read it before starting any task.
The course rules are in `../project-instructions-reduced-edited.md` (§7.3 = M3 rubric).

## Commands

```powershell
# setup (Windows; Python 3.12 is the target)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r m2/requirements-m2.txt  # current CPU baseline only
# tests (must stay < 1 min on CPU)
.venv\Scripts\python.exe -m unittest discover -s tests -v
# M2 evidence checks (stdlib only) — run after changing any results folder
python scripts/review_m2_baselines.py
python scripts/review_mennatalla_run.py
```

The `c17` CLI (`python -m c17 ...`) is being built in Phase 1; update this section as
subcommands land.

## Repository facts

Milestones use m1/, m2/ and m3/ with their own report/, notebooks/ and results/ folders. Shared data notebooks live in data-preparation/. Run python RUN_C17.py from the root to verify saved results. Keep archive/ snapshots intact.

- Code: `src/c17/`. Metrics live only in `src/c17/metrics.py` (RGB PSNR, Gaussian SSIM
  11 px / σ 1.5, 4-px border, clipped [0,1]). Never write a second metric implementation.
- Split: scene-level 6/2/2 with `SEED = 681`; train scenes 001,003,005,008,009,010 (364
  crops, **no clean targets used for self-supervised training**), val 002,004 (120 crops,
  calibration/model selection only), test 006,007 (156 crops, final numbers only).
  Four fixed non-overlapping 256×256 crops per capture at the quarter points.
- Data is never in git (`data/`, `runs/` are ignored). SIDD-Small comes from the Kaggle
  mirror `rajat95gupta/smartphone-image-denoising-dataset` via kagglehub.
- `m2/results/m2_baselines/**`, `m2/results/mennatalla_m2_2026_11_22/**`,
  `data-preparation/verification/**` are **hashed evidence** (`-text` in `.gitattributes`). Do not
  edit, reformat or re-save them. Moving them is allowed only with `git mv`.
- The path to this repo contains an apostrophe (`CSE Master's`) and spaces. Always quote
  paths; prefer paths relative to the repo root in code and scripts.

## Hard rules (academic integrity — course §9.1)

1. **Never invent, edit, round or "fix" a reported number.** Numbers in README, report,
   slides and tables must come from a results file written by a script in this repo.
2. Agents may run smoke tests and small runs. **Headline experiments** (final training,
   full evaluation) are run by a team member; agents prepare the command and say so.
3. Do not import code, checkpoints or numbers from `../Previous Iteration/c17-denoising/`, `../ignore/` or
   `../Previous Iteration/`. They use a different protocol and are not team-verified. If something
   there looks useful, propose it in the task board instead.
4. A DND score may be reported only with its submission ID, produced from a checkpoint in
   this repo. Agents never submit to DND and never redistribute DND data.
5. Clean SIDD images are used for training **only** by the clearly labelled supervised
   baseline (DnCNN). Any self-supervised code path that touches a clean image outside
   evaluation is a bug.
6. Report limitations and negative results honestly (e.g. a model below BM3D).

## Git rules

- Never commit or push to `main` directly or force-push. Work on `m3/<short-name>` and open a PR. A remote branch may be retired only after explicit user approval and the ancestry checks in `docs/M3_PLAN.md` §2.4. Never rewrite a remote branch or tag.
- Commit history is evidence of individual contribution: keep commits small and
  descriptive; never squash away another person's commits; merge unrelated histories with
  `--allow-unrelated-histories`, not by copying files.
- Don't commit: data, `runs/`, `.venv`, LaTeX build files (`*.aux *.log *.bbl *.blg
  *.out *.synctex*`), notebooks with huge outputs. Checkpoints only if < 50 MB, together
  with a `SHA256SUMS` entry.

## M3 release checks

- Preserve the M1 plain N2V and neighbour-average comparison. Keep test scenes out of selection.
- Check sample redistribution permissions before bundling. Separate live measurements from
  archived results. Never show PSNR/SSIM without a paired reference.
- Verify the CPU demo offline after setup, twice, from a quoted path on a clean machine.
  Document runtime prerequisites and test the portable build separately if provided.
- Compare report hashes before consolidation. Preserve distinct versions until the team
  identifies the submission. Never reorganize the course workspace without approval.

## Code conventions

- Python 3.12, type hints, `pathlib`, no hard-coded absolute paths, no notebook as the
  source of truth (notebooks import from `src/c17`).
- Every stochastic run takes `--seed` (default 681) and seeds Python, NumPy and torch.
- Every run writes to a new folder and never overwrites: `config.json`, environment
  (versions, device), per-crop CSV, summary JSON.
- CPU must work for demo/evaluation; GPU (`cuda` if available) is optional and logged.
- Blind-spot models must pass the invariance test (output at a pixel does not depend on
  that pixel's input value).

## Working together (Claude Code + Codex + humans)

- **Task board = `docs/M3_PLAN.md` §4.** Before starting, pick one unchecked item, put your
  name after it (`— in progress: codex, m3/<branch>`), and work on that branch only.
- **One writer per file set.** If a task needs files another open task is changing, wait
  or coordinate in the plan file; do not edit the same files on two branches at once.
  Use a separate git worktree per agent when both work at the same time.
- **Handoff note**: every PR description says what changed, how it was tested (exact
  commands + result), what is left, and anything the next agent must know.
- When you finish, tick the item only after the PR is merged; if blocked, write
  `BLOCKED: <reason>` next to it.
- Items tagged **[human]** need a team member — do not do them; prepare everything so
  they're one command.
- Keep this file and `docs/M3_PLAN.md` current when commands, layout or decisions change.
