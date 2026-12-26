# C17 | Self-supervised real-world image denoising

**One entry point for M1, M2 and M3.** Extract the complete archive, open a terminal inside `C17`, and use Python 3.12. This folder is independent of the previously submitted directories.

```sh
python RUN_C17.py
python RUN_C17.py demo
```

The default command uses only the Python standard library. It checks the package against `SHA256.json`, runs both M2 review scripts, recomputes M3 means from the per-crop rows, and checks the recorded DND receipts. It also checks that the adapted notebook cells compile. The second command opens the [saved comparison demo](m3/demo/index.html) in a browser. Both commands work offline. For training or fresh inference, use the commands below.

## Read the results

| Stage | Evidence | Scope |
| --- | --- | --- |
| [M1 report](history/report/m1/c17-report.pdf) | [Scene split](history/results/split.json) · [test scores](history/results/test_results.json) | SIDD Small, 364 training crops, 120 validation crops, 156 test crops. Calibration used 24 validation crops. |
| [M2 report](history/report/m2/report.pdf) | [ZS-N2N](history/notebooks/m2_n2n.ipynb) · [N2V](history/notebooks/m2_n2v.ipynb) · [Colab baselines](history/results/mennatalla_m2_2026_11_22/comparison.csv) | Neural examples cover one crop each. The classical validation results cover 120 crops. The original report contains two N2V figures for the score. Table 3 describes the corrected masked-inference result. |
| [M3 final report](m3/report/report.pdf) | [Slides](presentation/C17_M3_Final.pdf) · [PowerPoint](presentation/C17_M3_Final.pptx) · [reproduction notes](m3/README.md) | Six methods on the same 156 held-out SIDD crops and two separate official DND submissions. |
| [Four-crop study](pilot/m3-report/m3/report.pdf) | [Pilot results](pilot/m3-results/sidd/results.json) · [notebooks](pilot/notebooks/) | A separate GitHub experiment with a loss ablation and a DND example. Its averages are excluded from the final table. |

### M3 final measurements

| Method | SIDD test PSNR (dB) | SIDD SSIM | DND sRGB PSNR (dB) | DND SSIM |
| --- | ---: | ---: | ---: | ---: |
| Noisy input | 28.1664 | 0.50960 | — | — |
| BM3D | 38.4405 | 0.93600 | — | — |
| NLM | 36.7172 | 0.92476 | — | — |
| Neighbor mean | 36.5254 | 0.91887 | — | — |
| N2V | 28.6396 | 0.58237 | 27.9929 | 0.6815 |
| ZS-N2N | 36.5966 | 0.87826 | 35.8381 | 0.9045 |

BM3D had the highest mean SIDD score. ZS-N2N was the stronger of the two learned methods. DND has hidden references. Each official score covers 50 images and 1,000 crops. See [N2V submission 12551](m3/results/dnd_export/official_result.json) and [ZS-N2N submission 12562](m3/results/dnd_n2n_gpu_export/official_result.json). The launcher never logs in to DND or submits data.

## Run experiments

Use a clean Python 3.12 environment. The recorded CPU dependencies are in [m3/requirements.txt](m3/requirements.txt). For each run choose a **new** output directory outside `C17`. Existing destinations are rejected to preserve the evidence.

```sh
python -m pip install -r m3/requirements.txt
```

### Recompute scores from saved predictions

Download [the 15 ZIP files](ASSETS.md) individually. Place them together in a sibling folder called `archives`, retaining their filenames. Keep them zipped. The launcher checks every archive, unpacks them together and recomputes PSNR and SSIM. The 444 measurements in the second check include the same 156 test predictions covered by the first check.

```sh
python RUN_C17.py verify --archives ../archives --work ../verified
python RUN_C17.py smoke --assets ../verified --work ../example
```

The first command produces `predictions.json`, `n2n.json` and `sidd_test.csv`. The second runs BM3D and NLM on one validation example, then the noisy control, BM3D, NLM, N2V and ZS-N2N on the first test crop. It loads the N2V checkpoint and the matching per-crop ZS-N2N weights. These examples have a different scope from the full table.

### Rerun from the original images

Obtain the [SIDD Small sRGB mirror](https://www.kaggle.com/datasets/rajat95gupta/smartphone-image-denoising-dataset) used for this project. Follow the [data terms](history/docs/SIDD_LICENSE.txt). Pass the extracted `Data` directory containing 160 capture folders, or a local `SIDD_Small.tar` with that hierarchy. The prepared crop ZIPs above support verification and examples. The early notebooks require the full-resolution source frames.

```sh
python RUN_C17.py full --sidd "../SIDD_Small_sRGB_Only/Data" --work ../new_run --with-pilot
```

1. The launcher prepares the fixed 640-crop manifest, runs the original M1 calibration and test, and executes both original M2 neural notebooks. Inspect the separate logs and `early/results` for the new outputs.
2. It reruns the M2 classical comparison on 120 validation crops, then creates a fresh M3 workspace. It trains N2V for 30 epochs, evaluates the controls and ablations, selects the ZS-N2N configuration on validation crops and evaluates all 156 test crops. This can take many hours on a CPU.
3. It verifies the new predictions and writes `sidd_test.csv`. The optional `--with-pilot` also runs the four-crop GitHub experiment in its own directory. Run just that study with `python RUN_C17.py pilot --sidd "../SIDD_Small_sRGB_Only/Data" --work ../pilot_run`.
4. For optional CPU exports, append `--dnd "../DND"` to the full command. That directory must contain the licensed `info.mat` and `images_srgb` files. The separate pilot accepts `--pilot-dnd-zip "../dnd_2017.zip"` for its one-crop example. New exports require separate evaluation by the DND server. Official numbers in the distributed reports belong to the archived weights only.

The launcher supplies local paths instead of notebook downloads, skips interactive installation cells, saves plots without a GUI, and copies M1 crop slices to release full-resolution image buffers. The seed is 681. Environment differences and randomness can change new measurements. Original report text, tables and outputs remain archived. New runs do not edit the original reports.

## Provenance and handoff

- [M1 and classical M2 snapshot](https://github.com/hosseldin/self-supervised-image-denoising/tree/55ea83d309a2dc00bafc6753293f4529e1cdaecc) and [M2 neural snapshot](https://github.com/hosseldin/self-supervised-image-denoising/tree/e0a44eed623bd1b1f877fad1bb7061f3e2939066) are grouped under `history`. M2 report files come from the saved submission archive.
- [GitHub pilot revision](https://github.com/hosseldin/self-supervised-image-denoising/tree/ae2e28ae6b49e4be52aff25418f23ba7e3742f09) is represented by selected notebooks, outputs and report under `pilot`. Its original README refers to its branch layout. The launcher provides the shared M2 N2N notebook and M1 results in a separate working folder.
- The [M3 delivery](https://drive.google.com/drive/folders/1gGaBCZe9MVqKaDLCL0mSmZBZyhpKXVyI) supplies the full results, code and slides. Use this top-level guide for integration. Earlier instructions inside the archived folders refer to the original deliveries.
- AI assistance was used for integration, implementation support, verification and documentation. The upload groups describe handoff responsibilities. They do not establish individual authorship or independent peer review.
