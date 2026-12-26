"""Copy source and the fixed manifest into a new workspace for a full rerun."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def create(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Choose a new, nonexistent directory: {destination}')
    if destination.is_relative_to(ROOT):
        raise ValueError('The new workspace must be outside the existing project.')
    destination.mkdir(parents=True)
    for name in ('src', 'scripts', 'tests', 'reference_m2', 'docs'):
        shutil.copytree(ROOT / name, destination / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc',
                            'PREDICTION_SCORE_CHECK.json', 'N2N_EXTENSION_SCORE_CHECK.json', 'N2N_TIMING_NOTES.json', 'FINAL_STATUS_AR.txt',
                            'DND_SUBMISSION_DETAILS.txt', 'N2N_DND_EXPORT_CHECK.json'))
    for name in ('README.md', 'requirements.txt', 'requirements-dnd.txt', '.gitignore'):
        shutil.copy2(ROOT / name, destination / name)
    shutil.copytree(ROOT / 'results/verification', destination / 'results/verification')
    (destination / 'report/figures').mkdir(parents=True)
    for name in ('report.tex', 'references.bib'):
        shutil.copy2(ROOT / 'report' / name, destination / 'report' / name)
    shutil.copy2(ROOT / 'report/figures/architecture.png',
                 destination / 'report/figures/architecture.png')
    print(f'Created source-only rerun workspace: {destination}')
    print('No trained weights, scored predictions or result summaries were copied.')
    print('Use the existing SIDD directory as --data, or copy data/m1 from the extracted input archives.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    create(parser.parse_args().destination)
