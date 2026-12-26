# M2 and M3 file guide

This integration originally preserved every path on main at f95e2cc. Matching files share one path. When two files differ, the table below links to the alternate copy. Archived ignore rules use a .txt suffix so they cannot hide files.

## Where to start

- For saved classical results run `python RUN_C17.py` from the repository root. It checks the M2 validation runs and M3 test summaries. It does not rerun denoising.
- The [M3 classical notes](../m3/BASELINES.md) cover 156 SIDD test crops. The [neural pilot](../m3/results/sidd/results.json) covers four crops. Keep their averages separate.
- The [M2 report](../m2/report/report.pdf) is the version from e0a44ee. The table links to the other PDF from ae2e28a. The submitted version is unconfirmed.
- The [M3 pilot source](../m3/report/report.tex) shows an omission notice unless a local DND figure is available. The crop and rendered PDF remain outside this integration. The [DND notebook](../m3/notebooks/m3_n2n_dnd.ipynb) retains its cell sources with outputs cleared. See the [dataset license](https://noise.visinf.tu-darmstadt.de/license/).
- The [final-review snapshot](m3/final-review/C17/) from bec67c2 stays separate from the root runner. Only 97 of 282 files in its manifest are present. Its demo, slides and official DND receipts are missing. Treat the README as a draft. Its data preparation code and provenance documents differ from the [classical branch files](../m3/).

## Original M1 copies

The [proposal](original-m1/report/m1/c17-report.pdf) and [results](original-m1/results/) preserve their original relative layout. For the working versions see [M1](../m1/).

## Alternate files

| Working path | Archived copy |
| --- | --- |
| [.gitignore](../.gitignore) | [m2/malak-n2n/.gitignore.txt](m2/malak-n2n/.gitignore.txt) |
| [.gitignore](../.gitignore) | [m2/n2n-n2v/.gitignore.txt](m2/n2n-n2v/.gitignore.txt) |
| [.gitignore](../.gitignore) | [m3/malak-n2n-dnd/.gitignore.txt](m3/malak-n2n-dnd/.gitignore.txt) |
| [README.md](../README.md) | [m2/malak-n2n/README.md](m2/malak-n2n/README.md) |
| [README.md](../README.md) | [m2/menna-baselines/README.md](m2/menna-baselines/README.md) |
| [README.md](../README.md) | [m2/n2n-n2v/README.md](m2/n2n-n2v/README.md) |
| [README.md](../README.md) | [m3/malak-n2n-dnd/README.md](m3/malak-n2n-dnd/README.md) |
| [m2/report/report.pdf](../m2/report/report.pdf) | [m3/malak-n2n-dnd/m2-report/m2/report.pdf](m3/malak-n2n-dnd/m2-report/m2/report.pdf) |
| [m1/notebooks/m1_baselines.ipynb](../m1/notebooks/m1_baselines.ipynb) | [m2/malak-n2n/notebooks/m1_baselines.ipynb](m2/malak-n2n/notebooks/m1_baselines.ipynb) |
| [m1/notebooks/m1_baselines.ipynb](../m1/notebooks/m1_baselines.ipynb) | [m2/n2n-n2v/notebooks/m1_baselines.ipynb](m2/n2n-n2v/notebooks/m1_baselines.ipynb) |
| [m1/notebooks/m1_baselines.ipynb](../m1/notebooks/m1_baselines.ipynb) | [m3/malak-n2n-dnd/notebooks/m1_baselines.ipynb](m3/malak-n2n-dnd/notebooks/m1_baselines.ipynb) |
| [m2/notebooks/m2_baselines_run.ipynb](../m2/notebooks/m2_baselines_run.ipynb) | [m2/menna-baselines/notebooks/m2_baselines_run.ipynb](m2/menna-baselines/notebooks/m2_baselines_run.ipynb) |
| [m2/notebooks/m2_n2v.ipynb](../m2/notebooks/m2_n2v.ipynb) | [m3/malak-n2n-dnd/notebooks/m2_n2v.ipynb](m3/malak-n2n-dnd/notebooks/m2_n2v.ipynb) |
| [data-preparation/sidd.ipynb](../data-preparation/sidd.ipynb) | [m2/malak-n2n/notebooks/sidd.ipynb](m2/malak-n2n/notebooks/sidd.ipynb) |
| [requirements.txt](../requirements.txt) | [m2/malak-n2n/requirements.txt](m2/malak-n2n/requirements.txt) |
| [requirements.txt](../requirements.txt) | [m2/n2n-n2v/requirements.txt](m2/n2n-n2v/requirements.txt) |
| [requirements.txt](../requirements.txt) | [m3/malak-n2n-dnd/requirements.txt](m3/malak-n2n-dnd/requirements.txt) |
| [scripts/run_m2_baselines.py](../scripts/run_m2_baselines.py) | [m2/menna-baselines/scripts/run_m2_baselines.py](m2/menna-baselines/scripts/run_m2_baselines.py) |
| [src/c17/baselines.py](../src/c17/baselines.py) | [m2/menna-baselines/src/c17/baselines.py](m2/menna-baselines/src/c17/baselines.py) |
