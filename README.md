# Self-Supervised Real-World Image Denoising Without Paired Data

**Project 17**, CSE 681 Digital Image Processing team project.

Self-supervised denoising of real camera noise on SIDD and DND, compared with classical
filtering. The final report is [`m3-report/m3/report.pdf`](m3-report/m3/report.pdf).

The Milestone 3 code and report are on the
[`m3_dnd_n2n`](https://github.com/hosseldin/self-supervised-image-denoising/tree/m3_dnd_n2n)
branch.

## Milestones

| Milestone | Work | Report | Notebooks |
|---|---|---|---|
| M1 | scene split, BM3D and NLM baselines | [PDF](m1-report/m1/c17-report.pdf) | `m1_baselines.ipynb` |
| M2 | Zero-Shot Noise2Noise and Noise2Void | [PDF](m2-report/m2/report.pdf) | `m2_n2n.ipynb`, `m2_n2v.ipynb` |
| M3 | comparison with BM3D, loss ablation, DND crop, final report | [PDF](m3-report/m3/report.pdf) | `m3_sidd_comparison.ipynb`, `m3_n2n_dnd.ipynb` |

## Methods

- **BM3D and non-local means** (baselines), calibrated on the SIDD validation split.
- **Zero-Shot Noise2Noise**, a 22k-parameter network fitted to the single noisy image.
- **Noise2Void**, a small U-Net trained on noisy patches with hidden pixels.

## Results

![M3 comparison on the four SIDD test crops](m3-report/m3/figures/sidd_comparison.png)

Mean over the four 256x256 crops of the first SIDD test capture
([`m3_sidd_comparison.ipynb`](notebooks/m3_sidd_comparison.ipynb)):

| Method | PSNR (dB) | SSIM | Runtime per crop (s) |
|---|---|---|---|
| Noisy input | 32.395 | 0.6771 | |
| BM3D | 43.883 | 0.9822 | 16.7 |
| Noise2Void | 30.067 | 0.6387 | 109 |
| Zero-Shot Noise2Noise | 34.191 | 0.7676 | 1797 |

Zero-Shot Noise2Noise without the consistency loss reaches 33.504 dB and 0.7375.

Classical filters on all 156 SIDD test crops
([`m1_baselines.ipynb`](notebooks/m1_baselines.ipynb)):

| Method | Parameter | PSNR (dB) | SSIM |
|---|---|---|---|
| Noisy input | | 28.166 | 0.5096 |
| NLM | `h` = 0.08 | 36.717 | 0.9248 |
| BM3D | `sigma_psd` = 0.20 | 38.440 | 0.9360 |

## Setup

Developed with Python 3.14.6 on Windows 11, CPU only.

```bash
git clone -b m3_dnd_n2n https://github.com/hosseldin/self-supervised-image-denoising
cd self-supervised-image-denoising
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
```

## Data

- **SIDD-Small sRGB** (about 6.2 GB), MIT License
  ([project page](https://abdokamel.github.io/sidd/), checked 1 November 2026). The
  notebooks download it from a
  [Kaggle mirror](https://www.kaggle.com/datasets/rajat95gupta/smartphone-image-denoising-dataset)
  through `kagglehub`, which needs a free Kaggle account.
- **DND** (about 12 GB zip). Download with a registered account from the
  [DND website](https://noise.visinf.tu-darmstadt.de/) and save it as
  `../dnd_data-local/dnd_2017.zip`, next to the repository folder. The notebook reads it
  without extracting.

## Reproducing the report

Run the notebooks from the `notebooks/` folder.

| Notebook | Produces |
|---|---|
| `save_sidd.ipynb` | SIDD download |
| `m1_baselines.ipynb` | scene split, BM3D and NLM calibration and scores |
| `m2_n2n.ipynb` | Zero-Shot Noise2Noise |
| `m2_n2v.ipynb` | Noise2Void |
| `m3_sidd_comparison.ipynb` | comparison table, ablation and figures (about 2 hours on CPU) |
| `m3_n2n_dnd.ipynb` | Zero-Shot Noise2Noise on DND; set `cropsThisRun` for the number of crops |

The seed is 681 throughout. SIDD is split by scene, so no scene appears in two splits:

| Split | Scenes | Captures |
|---|---|---|
| train | 001, 003, 005, 008, 009, 010 | 91 |
| validation | 002, 004 | 30 |
| test | 006, 007 | 39 |

PSNR and SSIM are computed on RGB values in [0, 1] with a 4-pixel border removed. SSIM
uses an 11-pixel Gaussian window, sigma 1.5 and population covariance.

To build the report, from `m3-report/m3/`:

```bash
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

## Layout

```
notebooks/      one or more notebooks per milestone
m1-results/     saved M1 scores and figures
m3-results/     M3 scores
m1-report/  m2-report/  m3-report/    LaTeX sources
requirements.txt
```

## AI-tool usage

An AI assistant was used for code scaffolding, debugging and drafting report text. All
reported numbers come from executed notebooks in this repository.
