# C17 | Self-supervised real-world image denoising

This folder brings together our work from M1, M2 and M3. The commands below need the complete project archive, including all the files listed in `SHA256.json`. Extract the archive, open a terminal inside `C17` and use Python 3.12.

```sh
python RUN_C17.py
python RUN_C17.py demo
```

The first command runs five checks.

- It compares the files with `SHA256.json`
- It runs both M2 review scripts
- It recalculates the M3 means from the per-crop rows
- It checks the saved DND results
- It checks that the adapted notebook cells compile

The second command opens the [saved comparison demo](m3/demo/index.html) in a browser. Both work offline, and the first one doesn't need any extra packages.

## Read the results

| Stage | Evidence | Scope |
| --- | --- | --- |
| [M1 report](history/report/m1/c17-report.pdf) | [Scene split](history/results/split.json) · [test scores](history/results/test_results.json) | SIDD Small has 364 training crops, 120 validation crops and 156 test crops. Calibration used 24 validation crops. |
| [M2 report](history/report/m2/report.pdf) | [ZS-N2N](history/notebooks/m2_n2n.ipynb) · [N2V](history/notebooks/m2_n2v.ipynb) · [Colab baselines](history/results/mennatalla_m2_2026_11_22/comparison.csv) | One crop for each neural example, and 120 validation crops for the classical methods. The original report has two different N2V scores. Table 3 has the corrected masked-inference result. |
| [M3 final report](m3/report/report.pdf) | [Slides](presentation/C17_M3_Final.pdf) · [PowerPoint](presentation/C17_M3_Final.pptx) · [reproduction notes](m3/README.md) | Six methods on the same 156 SIDD test crops, and two official DND submissions. |
| [Four-crop study](pilot/m3-report/m3/report.pdf) | [Pilot results](pilot/m3-results/sidd/results.json) · [notebooks](pilot/notebooks/) | A separate GitHub experiment with a loss ablation and a DND example. Not included in the final table. |

## M3 final measurements

| Method | SIDD test PSNR (dB) | SIDD SSIM | DND sRGB PSNR (dB) | DND SSIM |
| --- | --- | --- | --- | --- |
| Noisy input | 28.1664 | 0.50960 | — | — |
| BM3D | 38.4405 | 0.93600 | — | — |
| NLM | 36.7172 | 0.92476 | — | — |
| Neighbor mean | 36.5254 | 0.91887 | — | — |
| N2V | 28.6396 | 0.58237 | 27.9929 | 0.6815 |
| ZS-N2N | 36.5966 | 0.87826 | 35.8381 | 0.9045 |

BM3D got the best SIDD results. ZS-N2N was better than N2V on both datasets.

The DND scores come from the official website because the clean images are not public. Each score is for 50 images and 1,000 crops. See [N2V submission 12551](m3/results/dnd_export/official_result.json) and [ZS-N2N submission 12562](m3/results/dnd_n2n_gpu_export/official_result.json). Our code doesn't log in to DND or submit anything.

## Run experiments

Create a new Python 3.12 environment. The CPU packages are in [m3/requirements.txt](m3/requirements.txt).

```sh
python -m pip install -r m3/requirements.txt
```

Use a new output folder outside `C17` for every run. The code won't write to a folder that already exists.

### Recompute scores from saved predictions

Download the [15 ZIP files](ASSETS.md) and put them in a folder called `archives` next to `C17`. Don't rename or extract them.

```sh
python RUN_C17.py verify --archives ../archives --work ../verified
python RUN_C17.py smoke --assets ../verified --work ../example
```

- `verify` checks and extracts the ZIP files, then calculates PSNR and SSIM again. It saves `predictions.json`, `n2n.json` and `sidd_test.csv`. The ZS-N2N check covers 444 predictions. These include 24 settings on 12 validation crops each and the same 156 test predictions checked in the first pass.
- `smoke` runs BM3D and NLM on one validation example, then the noisy input, BM3D, NLM, N2V and ZS-N2N on the first test crop using the saved weights. These scores describe individual crops. The table shows averages across all 156 test crops.

### Rerun from the original images

This needs the full-size images from the [SIDD Small sRGB mirror](https://www.kaggle.com/datasets/rajat95gupta/smartphone-image-denoising-dataset), not the crop ZIP files. Use the `Data` folder with the 160 capture folders, or a `SIDD_Small.tar` with the same structure. Please follow the [data terms](history/docs/SIDD_LICENSE.txt).

```sh
python RUN_C17.py full --sidd "../SIDD_Small_sRGB_Only/Data" --work ../new_run --with-pilot
```

1. Prepares the 640 crops, then runs the M1 calibration and test and both M2 neural notebooks. The new results are in `early/results`.
2. Runs the M2 classical comparison on 120 validation crops.
3. Trains N2V for 30 epochs, runs the controls and ablations, chooses the ZS-N2N settings on the validation crops, then tests on all 156 test crops.
4. Checks the new predictions and saves `sidd_test.csv`.

This can take many hours on a CPU.

`--with-pilot` is optional and also runs the four-crop experiment in its own folder. Use this command to run just that study.

```sh
python RUN_C17.py pilot --sidd "../SIDD_Small_sRGB_Only/Data" --work ../pilot_run
```

To also create DND output files, add `--dnd "../DND"` to the `full` command. The folder must have `info.mat` and `images_srgb`. The separate pilot uses `--pilot-dnd-zip "../dnd_2017.zip"` for its one-crop example. New outputs have to be submitted to the DND website to get a score. The official scores above are only for our saved weights.

To run the notebooks locally, the code uses local data paths, skips the install cells, saves plots to files and copies the M1 crops to use less memory. The seed is 681, but new results can change a little because of randomness and package versions. New runs don't change the original reports.

## Provenance and handoff

- [M1 and classical M2 snapshot](https://github.com/hosseldin/self-supervised-image-denoising/tree/55ea83d309a2dc00bafc6753293f4529e1cdaecc) and [M2 neural snapshot](https://github.com/hosseldin/self-supervised-image-denoising/tree/e0a44eed623bd1b1f877fad1bb7061f3e2939066) are in `history`. The M2 report files come from our saved submission.
- [GitHub pilot revision](https://github.com/hosseldin/self-supervised-image-denoising/tree/ae2e28ae6b49e4be52aff25418f23ba7e3742f09) is in `pilot`, with selected notebooks, outputs and the report. Its README describes the original branch, so some paths are different here.
- [M3 delivery](https://drive.google.com/drive/folders/1gGaBCZe9MVqKaDLCL0mSmZBZyhpKXVyI) has the full results, code and slides.

Use this README to run the project. The older instructions inside the folders were written for the original submissions.

The upload groups show who was responsible for reviewing and uploading each part. AI tools were used to help with integration, implementation, checking and documentation.
