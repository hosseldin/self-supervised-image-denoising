# C17 - SIDD classical baselines

This folder has the M3 test results for the noisy input, BM3D and NLM. All three were run on the same 156 SIDD Small sRGB test crops, listed in the [manifest](results/verification/manifest.csv).

The data is split by scene (seed 681), so images of the same scene are never in two different sets:

- Train: 364 crops
- Validation: 120 crops
- Test: 156 crops

Note: the M2 results are on the validation set and the M3 results are on the test set, so the numbers can't be compared directly.

## Check the saved results

Run this from the main project folder (Python 3.12):

```sh
python RUN_C17.py
```

[RUN_C17.py](../../RUN_C17.py) prints the M1 test results, runs the two M2 validation checks, then checks the M3 results: the split, input images, crop order, mean PSNR/SSIM and median time. It only reads the saved files, so you don't need to download the images. It doesn't cover the neural models or DND.

| Method | Settings | Results |
| --- | --- | --- |
| Noisy | No filter | [Summary](results/test_noisy/summary.json) · [Per crop](results/test_noisy/per_crop.csv) |
| BM3D | `sigma_psd = 0.20` | [Summary](results/test_bm3d/summary.json) · [Per crop](results/test_bm3d/per_crop.csv) |
| NLM | `h = 0.08`, patch size 7, search distance 11 | [Summary](results/test_nlm/summary.json) · [Per crop](results/test_nlm/per_crop.csv) |

Each folder also has a `protocol.json` file with the settings, environment and file hashes of the original run.

The clean images are only used to calculate the scores, not in the filtering. The [metrics code](../../src/c17/metrics.py) clips the RGB values to [0, 1] and ignores a 4-pixel border. Running time depends on the machine.

## Run the evaluation again

1. Create a new Python 3.12 environment.
2. Download SIDD Small sRGB (link in [DATA_PROVENANCE.txt](docs/DATA_PROVENANCE.txt)) and find the `Data` folder, which has 160 capture folders.
3. Keep the images and the new results outside the repo.

Then prepare the data and try one crop:

```sh
python -m pip install -r requirements-m2.txt
python scripts/run_m2_baselines.py prepare --sidd-dir "../SIDD_Small_sRGB_Only/Data" --output ../prepared
python RUN_C17.py --data ../prepared --output ../example --limit 1
```

For all 156 pairs, run `python RUN_C17.py --data ../prepared --output ../full_baselines`.
Use a new output folder each time.

Different PNG encoders can save the same crop with different file hashes.
The runner first checks each file against the recorded SHA-256. If it differs,
the decoded 256 × 256 RGB pixels must match the [reference hashes](results/verification/test_rgb_sha256.csv)
for that crop and role. These hashes cover the raw 8-bit RGB bytes in row order,
from the 312 original PNGs verified against the saved measurements.
The run records how many files matched by pixels in `config.json`.
