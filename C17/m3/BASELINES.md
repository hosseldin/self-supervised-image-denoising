# C17 · SIDD classical baselines

The three test folders contain measurements for the same 156 SIDD Small sRGB crops, in [manifest order](results/verification/manifest.csv). The split uses seed 681 and keeps every capture of a scene in the same partition. The training, validation and test sets contain 364, 120 and 156 crops respectively. M2 validation means and M3 test means describe different images.

## Check the recorded measurements

From the repository root, run this command with Python 3.12.

```sh
python RUN_C17.py
```

The [runner](../../RUN_C17.py) prints the M1 test means, runs both M2 validation checks, then verifies the M3 split, input hashes across methods, crop order, mean PSNR, mean SSIM and median time. This mode reads saved files and needs no image downloads. Neural models and DND are separate evaluations.

| Method | Setting | Test records |
| --- | --- | --- |
| Noisy | Unfiltered input | [Summary](results/test_noisy/summary.json) · [Per crop](results/test_noisy/per_crop.csv) |
| BM3D | `sigma_psd = 0.20` | [Summary](results/test_bm3d/summary.json) · [Per crop](results/test_bm3d/per_crop.csv) |
| Non-local means | `h = 0.08`, patch size 7, search distance 11 | [Summary](results/test_nlm/summary.json) · [Per crop](results/test_nlm/per_crop.csv) |

Each folder also includes the original `protocol.json` with the environment and source fingerprints of the archived full run. The clean references enter scoring after filtering. The shared [metric code](../../src/c17/metrics.py) clips RGB values to [0, 1] and discards a four-pixel border. Timings depend on hardware.

## Evaluate the images again

Use a clean Python 3.12 environment. Download SIDD Small sRGB from the [recorded source](docs/DATA_PROVENANCE.txt) and locate the `Data` directory with 160 capture folders. Keep image data and fresh output outside the repository.

```sh
python -m pip install -r requirements-m2.txt
python scripts/run_m2_baselines.py prepare --sidd-dir "../SIDD_Small_sRGB_Only/Data" --output ../prepared
python RUN_C17.py --data ../prepared --output ../example --limit 1
```

The example processes the first test crop. For all 156 crops, run the next command with a new destination.

```sh
python RUN_C17.py --data ../prepared --output ../full_baselines
```

A fresh run writes `config.json`, `per_crop.csv` and `summary.json`. The runner checks the exact PNG file hashes before evaluation. If a hash differs, check the dataset version and preparation environment. The [source notes](docs/DATA_PROVENANCE.txt), [original dataset description](docs/SIDD_ORIGINAL_README.txt) and [license](docs/SIDD_LICENSE.txt) are included for reference.
