# C17 — Milestone 3 Plan (final report, repo, demo)

Planning snapshot based on local Git refs. Check remote tips before integration.
Use §4 as the shared task board. Paths below are relative to the repository root. The course source is `../project-instructions-reduced-edited.md`.

**First working demo** → one local example through the existing metrics and NLM, then add a
frozen Noise2Void checkpoint. Build this before adding more models. The commands in §3.4
are proposed interfaces. No M3 launcher exists on the reviewed main commit `d3c086a`.

## Current layout

The [final submission](../m3/final/C17/README.md) includes the report, slides, saved demo, results and original manifest. From the repository root run `python m3/final/C17/RUN_C17.py check` for the submission and `python RUN_C17.py` for the original classical checks.

Use data-preparation/ for shared notebooks and verification, archive/ for historical copies, and m1/, m2/ and m3/ for milestone reports, notebooks and results. Run python RUN_C17.py from the root. The earlier branch survey and proposed layout below are historical. See README.md for current paths.

## 1. What M3 must deliver

From `project-instructions-reduced-edited.md` (§4, §7.3, §9.4) and the C17 catalog row:

| # | Deliverable | Rubric weight |
|---|---|---|
| D1 | Final classical baseline (BM3D + NLM) and, if time, a **supervised DnCNN** baseline | part of "Quantitative comparison" (20) |
| D2 | **Final self-supervised model**, fully described and reproducible | "Technical correctness" (20) |
| D3 | **Full SIDD + DND comparison table**, fair documented protocol | "Quantitative comparison" (20) |
| D4 | **≥1 ablation** isolating the main design choice | "Ablation" (15) |
| D5 | Public repo: README, fixed seeds, environment file, hyperparameters | "Reproducibility" (10) |
| D6 | Final report: LaTeX **and** PDF, template §6.3, honest limitations, contributions | "Writing" (15) + "Contributions" (10) |
| D7 | 8–10 min slides + live demo or ≤5 min recorded demo | "Presentation / demo" (10) |
| D8 | **Doctor-runnable executables** that reproduce results on his machine | (instructor's explicit request) |

M3 is 50% of the project grade. Deadline confirmed by Hossam: Monday, 21 December 2026 (exact submission time unknown).

---

## 2. Where things stand today (survey findings)

### 2.1 Repository `self-supervised-image-denoising` (GitHub `hosseldin/...`)

| Branch | What it holds | Relation to `main` | Action |
|---|---|---|---|
| `main` | M1 notebook + clean M2 classical-baseline package: `src/c17/{data,baseline_data,baselines,metrics}.py`, `scripts/run_m2_baselines.py`, tests, saved hashed results | — | **Keep. Base for M3.** |
| `menna-m2-review` | 14 commits by Mennatalla (Dec 4): refactored `baselines.py`, new `m2/results/m2_classical_2026_12_04/`, `docs/DATA_PROVENANCE.txt` | Branched from `main` before its last merge; not merged | Review changes and test on an integration branch before PR |
| `m2_n2n_n2v` | ZS-N2N + N2V notebooks (Malak/Hossam), M2 report LaTeX + figures. **Unrelated git history** (no common ancestor with `main`) | Not merged | **Integrate on a separate branch with `--allow-unrelated-histories`** so authorship history is kept (history is contribution evidence, §9.3), then move files into the new layout |
| `n2n_m2_malak` | Older state of the same work | Fully contained in `m2_n2n_n2v` | Retire branch reference after §2.4 checks and approval |
| `feature/m1-baseline` | M1 work | Fully contained in `main` | Retire branch reference after §2.4 checks and approval |
| local `refs/agents/*` | Checkpoint refs left by earlier AI-agent sessions | Local only, not on GitHub | Leave untouched |

M2 continuity targets (confirm the submitted PDF against the branch source):
ZS-N2N and N2V as the self-supervised methods, BM3D/NLM as the classical comparator,
a matched neural-vs-classical comparison on a common crop list, saved checkpoints, a
neighbour-average control, and an official DND evaluation in M3.

Known technical debt carried into M3:

- Neural methods live only in notebooks; no exported checkpoints; N2V has no torch seed.
- M2 branch report records masked inference and a weak single-crop N2V result. Audit training
  replacements independently of the inference fix. One crop cannot establish the cause.
- ZS-N2N optimizes per image. Time a pilot before scheduling all 156 crops.

- Two `requirements*.txt` files with conflicting pins (Py 3.14 vs Py 3.12/3.13).
- `README.md` is long and baseline-only; no single "run everything" entry point.

### 2.2 Folders outside the repo

| Folder / file | What it is | Recommendation |
|---|---|---|
| `../Previous Iteration/report/m1/c17-report.pdf` | Identical to the original `archive/original-m1/report/m1/c17-report.pdf` (Git blob prefix 74ad4cc0) | Keep the repo copy canonical. Outer copy now preserved in Previous Iteration. |
| `../Previous Iteration/Docs/report.pdf` | Matches neural branch `m1/alternative-report/report.pdf` (04c7f166), differs from main | Retain as a separate version. |
| `../Previous Iteration/Docs/M1.pdf` | Distinct (d38e21c8) | Confirm provenance before archiving. |
| `../Previous Iteration/C17 - Progress Report.pdf` | 06c11834 differs from neural branch `m2/report/report.pdf` (ae155015) | Check submission receipt. Different bytes alone do not prove different content. Preserve both until resolved. |
| `../Course Material/Lectures/`, `../ignore/`, `../Previous Iteration/c17-denoising/` | Excluded | Leave in place. |
| Course PDFs, assignments, older instructions | Course material | Course material is organized under `../Course Material/`; project instructions remain at workspace root. |

Workspace organization is now in place. The user moved earlier project work, including the M2 progress PDF, into `Previous Iteration/`. Keep all versions; index verified submissions, source commits and build commands in `archive/README.md`. Preserve submitted PDFs byte for byte even if a rebuild differs. No further external moves are planned.

### 2.3 Local readiness

Python 3.13.1 on Windows. Both saved M2 review scripts passed on main. Unit test discovery
stopped on missing NumPy. These checks did not rerun denoising. Validate a fresh environment,
torch device and memory before estimating training time.

### 2.4 GitHub consolidation — main as the only permanent branch

Goal: One branch on GitHub (`main`) after integration and final release. The existing
branches and current local planning work are preserved until their contributions are
reachable from main and the user explicitly authorizes retirement of branch references.

| Branch | Local remote-tracking tip | Verified relationship | Action |
|---|---|---|---|
| `main` | `d3c086a` | Central history | Keep as default and protected branch. |
| `feature/m1-baseline` | `6afdd06` | Already ancestor of main | Eligible for retirement after refresh and final approval. |
| `menna-m2-review` | `55ea83d` | 14 commits unique to review; 3 unique to main | Integrate classical improvements and verify evidence. |
| `m2_n2n_n2v` | `e0a44ee` | No common ancestor; 18 commits on neural side | Merge unrelated histories on an integration branch after reviewing history. |
| `n2n_m2_malak` | `fa40142` | Ancestor of neural tip | Covered by the neural merge; verify independently. |
| local `m3/plan-review` | `d3c086a` plus untracked AGENTS.md, CLAUDE.md, M3_PLAN.md | Planning work | Review and commit these documents before integration. |

Snapshot from local refs; refresh from GitHub before performing any repository changes.

1. Coordinate a short freeze of old branch updates with teammates. Record exact remote heads, current default branch and open PRs. Make a local backup outside the working tree with `git bundle create <backup-path> --all` and verify it. Save untracked planning files separately (bundles contain only Git objects and refs).
2. Publish the planning docs through a reviewed M3 PR. Keep main stable throughout.
3. From refreshed main, create `m3/integrate-classical`; merge `origin/menna-m2-review` preserving history. Resolve conflicts, check requirements and metric parity, run tests and both M2 evidence review scripts. Merge the PR using a merge commit so all authorship remains reachable.
4. From updated main, create `m3/integrate-neural`. Review neural history for restricted datasets, credentials and other files before making it reachable from main. Integrate via `git merge --no-ff --allow-unrelated-histories origin/m2_n2n_n2v` after resolving any publication blocker. Preserve original notebooks, verified reports and evidence. Resolve tree conflicts deliberately and keep both different report versions. Run tests and evidence reviews before merging the PR via a merge commit.
5. Complete normal M3 development through PRs. Clean up the working tree by documenting and consolidating paths with review, retaining existing evidence and avoiding file deletion. Verify a fresh clone, runnable demo and release documentation. Tag the tested release (`v3.0`) once ready.
6. Fetch current tips again. For every old remote branch, run `git merge-base --is-ancestor origin/<branch> origin/main` and require exit code 0. Also verify no open PR, late commit or pending work remains. Record each tip and its ancestry result. If a check fails, integrate and retest before retiring that branch.
7. Request explicit approval to remove the verified merged remote branch references (including completed M3 PR branches). After that approval, use GitHub branch deletion or `git push origin --delete <branch>` for only the verified names; recheck remote tips immediately before deletion. All merged commits and file history remain reachable through main. Keep the backup. Verify `git ls-remote --heads origin` lists only `refs/heads/main`. Local merged branches can be retired separately after approval.

Never squash these integration PRs, force-push, rewrite main, or delete unmerged branches. If history contains data that cannot be published, stop publication of that history and resolve provenance with the team before proceeding. Branch retirement is a release step and may be postponed if it would jeopardize Monday's submission.

## 3. Technical decisions (recommended)

### 3.1 Final self-supervised method

The M1 MVP (`m1/report/report.tex`, lines 305–320) is **plain Noise2Void (N2V)** on
noisy training crops, compared with neighbour-average and the classical methods. Deliver
that first. Train a small RGB U-Net using masked MSE, replacing selected pixels from
unmasked neighbours only. Predict disjoint masks in passes and stitch only held-out
predictions. Record mask schedule, boundaries, architecture, optimizer, epochs and seed.
Select the checkpoint by validation only. Keep ZS-N2N as a separate per-image comparator.
Plan supervised DnCNN if time permits. Only that training path may use paired targets.

### 3.2 Ablation (D4)

Test the M1 hypothesis that spacing neighbours helps under correlated noise. Compare
the same N2V with pixel-shuffle downsampling stride 1 versus 2. Rearrange into spatial
subimages, process separately and invert before scoring. Test exact round-trip and mask
coverage. Match scene IDs, optimizer, steps, pixels per update, seed 681, selection rule
and metric border. Report paired PSNR/SSIM differences and time, including failures.
If the transform is infeasible, preselect a mask replacement radius comparison (1 vs 3)
instead before opening test results. Repeat with 682 and 683 if affordable, keeping
the split fixed. Defer a separate BSN architecture and R3 until core deliverables pass.

### 3.3 Evaluation protocol (D3)

Single metric implementation: `src/c17/metrics.py` (RGB PSNR, Gaussian SSIM, 4-px border).

| Benchmark | Data | Notes |
|---|---|---|
| SIDD local test | 156 fixed crops, test scenes 006/007 (M1 split, seed 681) | Main table, all methods |
| SIDD validation | 120 fixed crops, scenes 002/004 | Calibration / model selection only |
| SIDD official validation blocks *(stretch)* | 1280 × 256² blocks from the SIDD site | Comparable to literature; note possible scene overlap with SIDD-Small |
| DND | 50 images / 1000 crops, server-scored | **Human submits** (account + limited submissions). Submit: BM3D, ours, (DnCNN if time) |

Rows include noisy, neighbour-average, NLM, BM3D, N2V and its ablation, plus ZS-N2N
and supervised DnCNN where run. Show crop count, PSNR, SSIM, params, training and
inference time, including per-image fitting. Compare only identical IDs. If the projected
ZS-N2N cost exceeds budget, predeclare a seeded subset across both scenes and rerun
comparators on those IDs in a separate table. Keep DND server scores in distinct columns
with submission IDs. Missing scores stay explicitly pending or unavailable.

### 3.4 Instructor executable contract (D8)

The course instructions (§7.3, §9.4) specify a working demo (live or recorded, ≤5 minutes), README and public repo. No executable format is specified. Target Windows CPU first. Use RUN_DEMO.bat as the single entry point with automatic first-run setup and frozen weights. If feasible by Sunday, include a tested portable runtime bundle with the same entry point for a PC without Python. A standalone EXE is optional.
Keep the source route reproducible through `python -m c17` after package installation.

| Proposed entry | Behaviour |
|---|---|
| `SETUP.bat` | Source route only. Check Python, create isolated environment, install pinned dependencies and package, verify checkpoint SHA-256, run `check`. Document network needs. |
| `RUN_DEMO.bat` | Automatically invoke setup when needed. Offline after setup. Run frozen N2V and fast controls on a small fixed sample. Open a local HTML comparison with noisy, denoised, reference and measured PSNR/SSIM where paired. Target under five minutes on CPU. |
| `DENOISE_MY_IMAGE.bat` | Drag a PNG/JPEG onto it. Save a new image, preserve original size and input. Omit reference metrics for unpaired photos. |
| `RUN_FULL_EVALUATION.bat` | Check local SIDD path, manifest and weights, then recompute the test table. Document separate data preparation and server-scored DND steps. |
| `python -m c17 train` | Team training from a versioned config. Never triggered by the demo. |

Use a team-owned example with permission or verify redistribution terms before shipping
any paired crops. Label synthetic samples explicitly and exclude them from benchmark claims.
Each run creates a fresh writable output folder with config, versions, hashes, images,
CSV/JSON and HTML as applicable. Show its path and preserve errors on screen.
Resolve files relative to the launcher. Test spaces and apostrophes, no CUDA, no network,
a second run, missing weights, corrupt input and odd image sizes. Compare demo metrics
against a team-verified fixture within a documented tolerance. Never present cached
tables as live output.

### 3.5 Target repository layout

```text
self-supervised-image-denoising/
├── README.md                 # 1 page: what, results table, 3 commands, links
├── AGENTS.md / CLAUDE.md
├── RUN_DEMO.bat  DENOISE_MY_IMAGE.bat  RUN_FULL_EVALUATION.bat  SETUP.bat
├── pyproject.toml            # package c17, entry point `c17`
├── requirements.txt          # ONE pinned env (Py 3.12); torch install note for CUDA
├── configs/                  # one YAML per method/ablation run
├── src/c17/
│   ├── data.py  metrics.py  baselines.py      # existing, kept
│   ├── models/  n2v.py  zsn2n.py  dncnn.py
│   ├── train.py  evaluate.py  demo.py  dnd.py  cli.py  __main__.py
├── checkpoints/              # frozen M3 weights + SHA256SUMS
├── demo_data/                # permitted sample and notices
├── notebooks/                # M1, M2 notebooks kept as history; M3 notebook imports src/
├── results/  <existing evidence>/  m3/   # curated, committed; runs/ is gitignored scratch
├── report/   m1/  m2/  m3/  slides/   references.bib (shared)
├── docs/M3_PLAN.md
├── docs/     PROTOCOL.md  DATA.md
└── tests/
```

---

## 4. Phased plan & task board

Owner tags: **[human]** = a team member must do it · **[agent]** = Claude or Codex ·
**[any]**. Mark `[x]` when merged to `main`. One branch per task: `m3/<short-name>`.

- [x] [agent] Organize milestone folders and verify relative paths - merged in PR #2.
- [x] [agent] Organize root files and check shared paths - merged in PR #3.
- [x] [agent] Integrate and verify the final submission - merged in PR #4.
- [ ] [agent] Add Windows launchers for the saved demo, checks and report - codex, m3/windows-launchers (ready for review)

### Phase 0 — Baseline and integration (first session)

- [ ] [agent] Review rubric, reports and release plan — in progress: codex, m3/plan-review (ready for review)
- [x] [human] Confirm deadline (Monday, 21 December 2026).
- [ ] [human] Confirm platform, submitted PDFs and owners. Start DND registration and data access now. Check server requirements and dataset terms.
- [ ] [agent] Refresh branch tips before integration. Inspect history for restricted data and credentials before publication. Review the classical changes on an integration branch, compare settings and run tests before PR.
- [ ] [agent] Integrate neural history on a second branch from updated main. Resolve README, requirements and ignore rules. Preserve notebooks, reports and figures, exclude LaTeX build debris. Require tests and both evidence checks before PR. Follow §2.4 to retire merged branch references after approval. Workspace organization is complete.

### Phase 1 — First working demo (first quarter of available time)

- [ ] [agent] Reconcile pins in clean Python 3.12, document legacy environment, install src package via pyproject.toml. Run tests and both reviews.
- [ ] [agent] Build check, prepare, demo and evaluate. Validate disjoint scenes, counts, pair alignment and crop IDs. Run noisy and NLM through metrics.py into HTML via RUN_DEMO.bat. Prototype portable packaging only after the source demo works.
- [ ] [agent] Keep CPU tests under one minute covering split, metrics, CLI errors and output isolation.

### Phase 2 — Freeze the model (by halfway)

- [ ] [agent] Port N2V and ZS-N2N from reviewed notebooks. Add neighbour-average, seeding, checkpoint reload and §3.2 ablation. Test excluded targets, centre invariance with fixed masks, complete coverage and absence of clean inputs. Smoke-test training.
- [ ] [human] Lock configs and manifest. Run training and validation. Record pilot timings and hashes. Freeze model selection before test. Add DnCNN if feasible.
- [ ] [agent] Connect frozen weights to demo and custom image launchers. Validate dnd-export against the official kit.

### Phase 3 — Evaluation (allow server turnaround)

- [ ] [human] Submit classical and selected neural DND outputs early. Save receipts, IDs, commit, settings and hashes in m3/results/. If blocked, document attempts and consult instructor about the missing requirement.
- [ ] [agent] Generate comparison and ablation tables from per-crop records. Reject duplicate, missing or mismatched IDs. Save versions, device, timings, seed and checkpoint identity.
- [ ] [human] Run full SIDD evaluation and ablation. Independently verify aggregates, inspect successes and failures and freeze m3/results/.

### Phase 4 — Release rehearsal (last quarter)

- [ ] [agent] Finish §3.4 launchers and README with setup, expected outputs, data preparation, training, evaluation, hardware, measured runtimes, notices and troubleshooting.
- [ ] [human] Follow only README on a clean Windows PC or account. Test offline CPU demo twice and process a new photo. Record timing, verify outputs and retest fixes.

### Phase 5 — Submission (outline early)

- [ ] [agent] Scaffold §6.3 LaTeX, script-generated tables and figures including ablation and failure case.
- [ ] [human] Write and verify abstract, introduction, related work, method, setup, results, discussion, limitations, conclusion, citations, dataset terms, AI disclosure and individual contributions matching peer evaluation. Compile from clean checkout.
- [ ] [human] Submit LaTeX + PDF, public repo link, README, pinned environment, slide deck and live or ≤5-minute recorded demo. Rehearse 8–10 minutes plus 5 minutes unscripted Q&A. Verify public access and tag tested release.

## Deadline schedule

- Saturday Dec 19: integrate reviewed work, set up environment, run existing checks and first CPU demo. Prepare dataset access and DND registration. Begin training/validation as soon as model checks pass.
- Sunday Dec 20: complete training and ablation, freeze checkpoints, run matched evaluation and submit DND as early as practical. Finish launcher and report/slides with verified results. Rehearse on clean machine.
- Monday Dec 21: final verification and submission buffer. Exact cutoff still unknown, so target Sunday night for the finished package. Prioritize N2V + classical comparison, one ablation and a runnable demo; extra model variants and standalone EXE packaging are optional. Report DND availability honestly.

## 5. Scope and ownership

Suggested M3 lead contribution: CLI, reproducible evaluation, ablation, Windows package and
rehearsal. Ask the classical author to check metric parity and the neural author to review
masking and checkpoint selection. Record actual contributions with PRs and run IDs.
Everyone should explain the pipeline. Cut extra architectures, additional seeds and cloud
wrappers first. Preserve the comparison, ablation, DND effort and demo even if N2V loses.

## 6. Decisions still open

Confirm exact Monday submission time, instructor OS, DND access, sample permissions and submitted M2 PDF. Standalone EXE is optional. Explicit approval of merged remote branch retirement remains pending.
