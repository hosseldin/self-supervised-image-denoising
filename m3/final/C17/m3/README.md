# C17 — Milestone 3

This package continues the team's M1 scene split and M2 implementations. The
learned methods are Malak's Noise2Void-style U-Net and zero-shot Noise2Noise
(ZS-N2N) residual CNN. BM3D and NLM are classical comparison methods.

Start with `report/report.pdf`, then `demo/index.html`. The report and viewer
are generated from verified SIDD measurements. DND status is recorded separately.
Read `docs/TEAM_HANDOFF_AR.txt` for ownership and upload steps.

[M3 delivery folder](https://drive.google.com/drive/folders/1gGaBCZe9MVqKaDLCL0mSmZBZyhpKXVyI)
contains the report, presentation and member packages.
[Reproduction assets](https://drive.google.com/drive/folders/1GEh8Oy4DnSu7kIYHK6ZRVbla2IqGOuwO)
contain the independent ZIP parts, model weights, predictions and input crops.
Check both links with the intended grader account before submission.

## What continues from M1 and M2

- Same 640 SIDD-Small sRGB crops, scene split and seed 681: 364 train,
  120 validation and 156 test crops. Training rows have no clean-target paths.
- Same RGB PSNR/SSIM protocol and BM3D/NLM settings. Historical results are
  preserved in the earlier milestone folders rather than overwritten.
- Same M2 U-Net and ZS-N2N architectures. The original M2 notebook code and
  outputs are retained in `reference_m2/`, including their limited scope.
- M3 fixes simultaneous masking so one hidden target cannot enter another
  target's replacement. It trains a new U-Net checkpoint on all training crops.
- The M1 proposed pixel-shuffle strides 1, 2 and 5 and neighbour-average control
  are included. The optional supervised DnCNN stretch baseline is not trained.

`docs/EXPERIMENT_PLAN.json` and `docs/M1_CONTINUITY_ADDENDUM.json` record these
choices before new test scoring. The old compact-CNN follow-up is not substituted
for Malak's U-Net, and older DND scores do not belong to the new checkpoint.

## Environment

The recorded runs use Python **3.12.16**, PyTorch **2.6.0 CPU** and seed **681**.
Earlier M3 runs request two PyTorch/OMP/MKL/OpenBLAS threads; the full N2N extension
requests four and uses channels-last tensors. Exact versions and OS are saved per
run. BM3D may manage workers separately. Timings across these settings do not
establish a controlled speed improvement.

From this folder, create a Python 3.12 environment and install the pinned files:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -v
```

For Linux, use `python3.12 -m venv .venv` and `.venv/bin/python` in place of the
Windows Python path. A different Python or package version is a new execution
environment; retain its versions rather than claiming exact timing reproduction.
The CPU wheel command follows the [official PyTorch 2.6 installation archive](https://pytorch.org/get-started/previous-versions/#v260).

## Data

Obtain the licensed SIDD source through the locations in
`docs/DATA_PROVENANCE.txt`. The Drive archives `C17_M3_SIDD_Train.zip` and
`C17_M3_SIDD_Evaluation.zip` contain the exact cropped data and provenance.
Extract both beside the `m3` directory created by the reproduction archives;
their common `m3/data/m1/` root puts every file in its expected location.
Do not upload raw images, data archives or the
Python environment to GitHub. Public code includes the split and source records.

The original preparation function remains available in `src/c17/data.py`. It
expects the exact recorded source archive hash and does not silently accept a
different mirror release. To recreate the fixed crops from that archive:

```powershell
$env:PYTHONPATH = 'src'
.venv\Scripts\python -c "from c17.data import prepare; prepare('PATH_TO_SIDD_ARCHIVE.tar', 'data/m1')"
```

## Read the saved results

Download every `C17_M3_Reproduction_XX.zip` in Drive's `Reproduction_Assets`
folder and extract all of them into the same destination. Each is a normal ZIP
with a common `m3/` root. Open that `m3` directory before running commands.

```powershell
.venv\Scripts\python scripts/verify_m3.py
```

This checks the scene split, ordered crop IDs, summary means and medians,
checkpoint identities and saved prediction files. It does not rerun denoising.

With the cropped evaluation images available, also check that every saved
prediction reproduces its recorded PSNR/SSIM:

```powershell
.venv\Scripts\python scripts/verify_prediction_scores.py --data data/m1
```

This recalculates the metrics from the predictions; it does not run the filters
or train a network. The delivered receipt is `docs/PREDICTION_SCORE_CHECK.json`.

The main comparison covers the same 156 test crops for noisy input, BM3D, NLM,
neighbour mean, the frozen U-Net and ZS-N2N. The full N2N run is in
`results/test_n2n_full`; its global settings are recorded in
`results/n2n_calibration/selected_config.json`. The original 3,000-step run is
preserved in `results/test_n2n_three_crops` as a separate three-crop experiment.
Each scored run has per-crop values, summary, protocol and float32 predictions.
Do not compare a three-image average to a 156-image average as a matched result.

During the second crop of the original three-crop N2N run, the laptop entered sleep. Its elapsed time remains
unchanged in the raw CSV and saved summary. The report marks N2N timing with an
asterisk and computes that displayed median from the two uninterrupted crops;
quality scores still use all three. `results/TIMING_NOTES.json` documents the
exclusion. The new full N2N table keeps all measured times; long steps and resumed
crops are recorded rather than silently removed. Its HTML viewer uses the new
selected N2N predictions for the same three predeclared example IDs.
`docs/N2N_TIMING_NOTES.json` lists unusually long measured steps in the full run,
including extended pauses; their cause is not inferred from elapsed time alone.

## Full N2N extension and selection

`docs/N2N_EXTENSION_PLAN.json` declares the search before calibration. Twelve
validation crops (indices 0,10,...,110) compare the original full-crop recipe with
random 64-pixel patches and phase-separation strides 1, 2 and 4. Each is checked
at 500, 1,500 and 3,000 steps with single inference or eight-transform averaging:
24 global candidates. The architecture and original two-view loss are unchanged.

All adaptation gradients use noisy pixels only. Clean validation references are
used afterward to select the highest mean PSNR, with a 0.01 dB tie resolved by
lower median adaptation-plus-inference time. This is clean-reference parameter
calibration, unlike N2V checkpoint selection by noisy masked loss. The winner is
frozen before all 156 test crops; no test-based tuning or per-image PSNR stopping
is performed. Validation improvement is selection-set evidence, not a guaranteed
test improvement. The original recipe was not rerun on all 156 test crops.

The files `candidate_summaries.json` and `per_crop_candidates.json` retain all
candidates. The complete reproduction archives include every saved checkpoint,
prediction and input/source hash. Independently rescore the 288 validation
predictions and 156 test predictions with:

```powershell
.venv\Scripts\python scripts/verify_n2n_extension.py --data data/m1
```

The delivered receipt is `docs/N2N_EXTENSION_SCORE_CHECK.json`. This command checks
the selection rule, frozen configuration, crop IDs and metrics, without retraining.

## Run a fresh experiment

For a complete rerun, first create a new workspace with source and the fixed
manifest. This keeps the delivered weights and measurements intact. Choose a
destination that does not already exist:

```powershell
.venv\Scripts\python scripts/create_fresh_workspace.py --destination ..\m3_rerun
```

Open `m3_rerun` and create its Python environment using the Environment section.
The input ZIPs have a fixed `m3/data/m1/` root: extract them in a separate folder,
then copy that `data/m1` directory into `m3_rerun/data/m1`. Alternatively, replace
`data/m1` below with the absolute path to the original cropped data. Do not leave
the input nested at `m3_rerun/m3/data/m1`. The following commands create fresh
result directories:

```powershell
.venv\Scripts\python scripts/run_m3.py train --data data/m1 --output checkpoints/n2v_m3_seed681 --epochs 30
.venv\Scripts\python scripts/finish_sidd_experiments.py --data data/m1
.venv\Scripts\python scripts/run_pd_ablation.py --data data/m1
.venv\Scripts\python scripts/resume_n2n_extended.py --data data/m1 --threads 4
.venv\Scripts\python scripts/verify_m3.py
.venv\Scripts\python scripts/build_n2n_extension_materials.py --data data/m1
.venv\Scripts\python scripts/build_demo.py --data data/m1
```

N2V training and checkpoint selection read only noisy images. Evaluation reads each
clean reference after inference or per-image adaptation. The selected N2V checkpoint
is `checkpoints/n2v_m3_seed681/best.pt`; selection minimizes fixed noisy masked
validation MSE. Neither test metrics nor ablation scores select that checkpoint.

The N2N extension uses clean validation scores only for its declared global search.
Use `resume_n2n_extended.py` to continue an interrupted extension: before selection
it resumes calibration, and after selection it resumes full testing without
rewriting the frozen configuration. Atomic progress checkpoints every 250 steps
retain model, optimizer, scheduler and random state. Do not edit the declared
training sources or input images during a run. To try a different protocol, use a
new workspace instead of mixing configurations in the delivered result folders.

For a short **fresh inference demo**, retain the supplied checkpoint and run:

```powershell
.venv\Scripts\python scripts/run_m3.py evaluate --data data/m1 --method n2v --split test --indices 0 --checkpoint checkpoints/n2v_m3_seed681/best.pt --output results/demo_fresh
```

The one-crop demo can run directly in the delivered project. Use a new output
directory for each repetition. The offline HTML demo displays
saved predictions, and is labelled accordingly; it does not claim to train or
run a model in the browser.

## Ablations

- `ablation_pd1`, `ablation_pd2`, `ablation_pd5`: same U-Net, 20 epochs, one
  48-pixel patch per training crop per epoch, seed and 12 validation crop IDs.
- `ablation_stride4`, `ablation_stride8`: same frozen headline checkpoint and
  12 validation crops; only the inference mask stride changes.

The ablation training schedule differs from the 30-epoch headline schedule.
Results are labelled separately. Validation includes the old calibration subset;
it is not an untouched held-out benchmark. Test scenes were held out from training
but were already inspected in earlier milestones.

## DND

The DND server evaluated all 1,000 sRGB crops from the recorded M3 **N2V U-Net** checkpoint
in private submission **12551**, completed on 8 December 2026:
**27.9929 dB PSNR and 0.6815 SSIM**. See
`results/dnd_export/official_result.json` and `official_receipt.txt` for the
official source and checkpoint identity. This is a separate benchmark from
the local SIDD split; the result remains below the published BM3D reference.
The selected **ZS-N2N** recipe was also evaluated on all 1,000 official crops in private submission **12562**: **35.8381 dB PSNR / 0.9045 SSIM**. Its separate receipt and export audit are in `results/dnd_n2n_gpu_export/`. The settings were frozen from SIDD validation; no DND scores selected the recipe. Each crop has independent noisy-only adaptation. Twenty models execute together on a Tesla T4 without sharing parameters. Median batch training-plus-inference time divided by 20 is **2.518 seconds per crop**; this is throughput, not single-crop latency. It excludes input/output and checkpoints and is not a controlled comparison with the SIDD CPU timings.
The [Drive prediction manifest](https://drive.google.com/file/d/1c_bjpXRCxkv1j3ncoyE7YHOwazUI-Kw8/view)
links every preserved bundle to its file size and hashes. Do not resubmit the
recorded request. The commands below are for a new reproduction of the export.

Download the official sRGB test images and `info.mat` from the DND website using
your own account. Keep `images_srgb/` and `info.mat` in one directory, then run:

```powershell
.venv\Scripts\python scripts/export_dnd_m3.py --data PATH_TO_DND
```

The exporter processes all 1,000 official crops independently and saves 50 MAT
bundles. It resumes only bundles matching the same checkpoint and data hashes.
Its CPU export path folds evaluation BatchNorm, uses channels-last layout and
equivalent separable box averages. It checks the actual checkpoint against reference
inference and records the floating-point tolerance. SIDD timing uses the unchanged
reference path, so export timing is labelled separately.

The M3 export can also use an Intel GPU with the optional backend below. It
retains float32 weights and inference and uses the same masking and phase
assembly. The exporter compares the full output of a 512-pixel probe with the
reference PyTorch implementation before writing any DND bundle, and records the
backend, device and maximum difference. This changes export speed, not the
training recipe or recorded SIDD timings.

```powershell
.venv\Scripts\python -m pip install -r requirements-dnd.txt
.venv\Scripts\python scripts/export_dnd_m3.py --data PATH_TO_DND --backend openvino_gpu
```

An installed compatible Intel graphics driver is required. Use the CPU command
if OpenVINO does not list a GPU. See the [official OpenVINO installation guide](https://docs.openvino.ai/2025/get-started/install-openvino/install-openvino-pip.html).

`results/dnd_export/export_status.json` states export progress. An official score
is valid only when a server receipt for this checkpoint is saved in
`official_result.json`, including the submission ID and source URL. A completed
export alone is not an official evaluation. Never copy an older model's score.

### Reproducing the N2N DND export

Use your own authorized DND download. Input crops stay private. The recorded GPU
backend and precision are in `docs/N2N_DND_GPU_BACKEND.json`; CUDA is required for
this exporter. A different device or software version is a new reproduction,
not the original scored run. Keep its output separate:

```text
python scripts/prepare_dnd_n2n_inputs.py --data PATH_TO_DND --output PRIVATE_INPUT_DIR
python scripts/export_dnd_n2n_gpu.py --inputs PRIVATE_INPUT_DIR --output results/dnd_n2n_reproduction
python scripts/verify_dnd_n2n.py --folder results/dnd_n2n_reproduction
```

The export contains 50 MAT bundles, each with 20 RGB crops, and 1,000 independent
model states. Saved checkpoints permit resume only with matching inputs, code,
settings and GPU environment. The integrity audit does not calculate DND PSNR
or SSIM: only the official server has the clean references. Do not resubmit the
already scored request. The serial CPU exporter is retained as an alternative
implementation, but it did not produce this official GPU result.

The recorded N2N DND predictions are available in the [50-bundle folder](https://drive.google.com/drive/folders/134XvKjuYZN_Xc-j5UbX9T-7zLOpD_2iT). The [part 13 model archive](https://drive.google.com/file/d/1C99IrjZDw09RO7c8y9W6KswzdEVYO9vr/view?usp=drivesdk) contains all 1,000 independent model states. Both use the existing project link-sharing permissions. Extract part 13 with the other reproduction parts; see `docs/N2N_DND_REPRODUCTION.txt` for the MAT destination. The public code ZIP contains receipts and audits, while these binary assets remain on Drive. Original private copies are preserved.

## Report, presentation and submission

Compile `report/report.tex` with its shared `references.bib` and generated figures.
The Drive folder provides the PDF and the native Google Slides presentation.
The oral presentation is 8–10 minutes; `docs/PRESENTATION_CUES.txt` gives timing
and a short live demo sequence. The LMS requests one final-report PDF per team.

The M3 code must be integrated into the public team repository, with its final
commit/link recorded before submission. This preparation does not publish or
submit to the LMS automatically. Team members still need to review their parts,
practice the demo and complete the required instructor-provided peer evaluation.
`docs/M3_REQUIREMENTS_CHECK.txt` maps the official rubric to the files and
identifies the remaining team actions.

## Attribution and execution provenance

Menna owns data and classical baselines; Malak owns the learned-model component;
Hossam owns evaluation and integration. AI assistance was used for M3 code
adaptation, execution, verification and documentation. New numerical results come
from the saved executed artifacts, not invented examples. Component ownership is
not a claim that each team member independently ran every new experiment.
