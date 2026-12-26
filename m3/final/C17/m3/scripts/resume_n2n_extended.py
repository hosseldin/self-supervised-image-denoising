"""Run or resume the N2N extension without replacing a frozen selection."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--seed', type=int, default=681)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    selection = ROOT / 'results/n2n_calibration/selected_config.json'
    if selection.exists():
        saved = json.loads(selection.read_text(encoding='utf-8'))
        if saved['status'] != 'frozen_before_full_test':
            raise ValueError('Unexpected selection status; inspect the saved experiment before continuing.')
        command = 'evaluate'
    else:
        command = 'all'
    # The runner validates source, input and configuration hashes on resume.
    subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/run_n2n_extended.py'), command,
                    '--data', args.data, '--seed', str(args.seed), '--threads', str(args.threads)], check=True)


if __name__ == '__main__':
    main()
