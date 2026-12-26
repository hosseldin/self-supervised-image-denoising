"""Extend the M3 report using the completed, validation-selected N2N run."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from build_report_materials import ROOT, REPORT, FIGURES, LABELS, table, figure, tex, image
from verify_m3 import MAIN, check_run, load_rows
from verify_n2n_extension import verify as verify_extension

RECIPE_LABELS = {
    'original_full': 'Full crop, PD1',
    'patch64_pd1': '64-pixel patch, PD1',
    'patch64_pd2': '64-pixel patch, PD2',
    'patch64_pd4': '64-pixel patch, PD4',
}
VISUAL_NOTES = {
    1: 'The selected N2N output suppresses much of the coloured noise, but fine residual texture remains in the dark foreground. BM3D produces smoother flat regions. N2V retains stronger coloured noise and a warmer background.',
    2: 'The selected N2N output shows more of the surface pattern than BM3D and NLM, which smooth this area strongly. N2V shows a regular grid and a colour shift. The small N2N advantage on this example does not extend to the full-test mean.',
    3: 'N2N reduces the coloured speckle visible in the noisy input and N2V output, while some granular texture remains in the brown region. BM3D and NLM smooth this region more strongly; all methods retain the main dark outlines.',
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_tex(name, text):
    (REPORT / name).write_text(text + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    args = parser.parse_args()
    verify_extension()
    # The original builder supplies unchanged N2V, DND and historical evidence.
    subprocess.run([sys.executable, str(ROOT / 'scripts/build_report_materials.py'),
                    '--data', args.data], check=True)
    selected = read(ROOT / 'results/n2n_calibration/selected_config.json')
    winner = selected['selected']
    reference = selected['baseline_validation']
    candidates = read(ROOT / 'results/n2n_calibration/candidate_summaries.json')
    plan = read(ROOT / 'docs/N2N_EXTENSION_PLAN.json')
    manifest = load_rows(ROOT / 'results/verification/manifest.csv')
    tests = [r for r in manifest if r['split'] == 'test']
    ids = [r['id'] for r in tests]
    runs = {m: check_run(ROOT / 'results' / ('test_n2n_full' if m == 'n2n' else 'test_' + m), ids)
            for m in (*MAIN, 'n2n')}
    values = read(ROOT / 'results/report_values.json')
    lookup = {m: {r['id']: r for r in rows} for m, (rows, _) in runs.items()}
    n = runs['n2n'][1]
    u = runs['n2v'][1]
    b = runs['bm3d'][1]
    noisy = runs['noisy'][1]
    best = max(runs, key=lambda m: runs[m][1]['psnr_db'])
    ensemble = 'eight-transform averaging' if winner['ensemble'] else 'single-pass inference'
    recipe = selected['recipe']
    settings = (f"{RECIPE_LABELS[winner['recipe']]}, {winner['steps']:,} steps, "
                f"{'D4 averaging' if winner['ensemble'] else 'single pass'}")
    full_rows = []
    for method, (rows, summary) in runs.items():
        full_rows.append([LABELS[method], f"{summary['psnr_db']:.3f}", f"{summary['ssim']:.4f}",
                          f"{np.std([float(r['psnr_db']) for r in rows], ddof=1):.3f}",
                          f"{summary['median_seconds']:.3f}"])
    output = table(['Method', 'PSNR (dB)', 'SSIM', 'PSNR SD', 'Median s/crop'], full_rows,
                   'Matched evaluation on all 156 fixed SIDD test crops. ZS-N2N uses one globally '
                   'frozen validation-selected recipe; its time includes per-image adaptation on four CPU threads. '
                   'Earlier methods requested two threads. SD describes crop dispersion, not independent-scene uncertainty.',
                   'tab:main')
    scene_rows = []
    for scene in ('006', '007'):
        for method, (rows, _) in runs.items():
            group = [r for r in rows if r['scene'] == scene]
            scene_rows.append([scene, LABELS[method], len(group),
                               f"{mean(float(r['psnr_db']) for r in group):.3f}",
                               f"{mean(float(r['ssim']) for r in group):.4f}"])
    output += table(['Scene', 'Method', 'Crops', 'PSNR (dB)', 'SSIM'], scene_rows,
                    'The same full comparison separated by test scene. Only two test scenes are represented.', 'tab:scenes')
    original = (REPORT / 'results_tables.tex').read_text(encoding='utf-8')
    marker = '\\caption{Matched three-crop comparison'
    start = original.rfind('\\begin{table}', 0, original.index(marker))
    historical = original[start:]
    historical = historical.replace('Matched three-crop comparison', 'Historical original-recipe three-crop comparison', 1)
    output += historical
    save_tex('results_tables.tex', output)

    # Show the best quality candidate within each recipe, plus the fixed original
    # reference. All 24 candidates and all 288 per-crop scores remain in JSON/CSV.
    displayed = []
    for item in plan['recipes']:
        group = [r for r in candidates if r['recipe'] == item['name']]
        displayed.append(max(group, key=lambda r: r['psnr_db']))
    display_keys = {(r['recipe'], r['steps'], r['ensemble']) for r in displayed}
    for row in (reference, winner):
        key = (row['recipe'], row['steps'], row['ensemble'])
        if key not in display_keys:
            displayed.append(row)
            display_keys.add(key)
    cal_rows = [[RECIPE_LABELS[r['recipe']], r['steps'], 'Yes' if r['ensemble'] else 'No',
                 f"{r['psnr_db']:.3f}", f"{r['ssim']:.4f}"] for r in displayed]
    cal_text = table(['Recipe', 'Steps', 'D4', 'PSNR (dB)', 'SSIM'], cal_rows,
                     'N2N parameter calibration on 12 fixed validation crops: best-PSNR candidate per recipe, '
                     'plus the original 3,000-step single-pass reference and selected candidate if distinct. '
                     'D4 averages eight rotated/flipped predictions. These are validation means, not test results.',
                     'tab:n2n-calibration')
    cal_text += (f"The selected configuration is {tex(settings)}. Its validation mean is "
                 f"{winner['psnr_db']:.3f} dB / {winner['ssim']:.4f} SSIM; the original full-crop, "
                 f"3,000-step, single-pass reference obtains {reference['psnr_db']:.3f} dB / "
                 f"{reference['ssim']:.4f}. The matched validation PSNR difference is "
                 f"{winner['psnr_db'] - reference['psnr_db']:+.3f} dB. This difference is measured on the "
                 "selection set and is not an unbiased estimate of improvement on unseen data. "
                 "The selected settings are then fixed for all 156 test crops. We do not have an original-recipe "
                 "156-crop run, so we do not claim a matched full-test improvement over that recipe.\n")
    save_tex('n2n_calibration.tex', cal_text)
    with (ROOT / 'results/n2n_calibration/comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)

    method = (
        "The later M3 extension keeps this network and both losses, while testing the adaptation and inference "
        "settings declared in \\texttt{docs/N2N\\_EXTENSION\\_PLAN.json}. Calibration uses 12 fixed validation "
        "crops (manifest indices 0,10,\\ldots,110), four recipes, checkpoints at 500/1,500/3,000 steps and "
        "single-pass/eight-transform inference: 24 candidates in total. The recipes are original full-crop "
        "adaptation and random $64\\times64$ patches with pixel-shuffle strides 1, 2 or 4. A stride $s$ "
        "separates the image into $s^2$ RGB phase views without mixing channels. Patch recipes sample one phase "
        "and one patch per step with random rotations and flips. Predictions are interleaved back into the "
        "original image. Optional D4 inference reverses each of eight rotations/flips and averages the outputs "
        "before clipping. These changes are an extension of the M2 implementation, not an exact reproduction "
        "of a published PD method.\n\n"
        "All gradients and per-image adaptation use noisy data only. Clean validation references are used "
        "after candidate predictions are complete to select global settings by mean PSNR. Candidates within "
        "0.01 dB of the maximum are resolved by lower median adaptation-plus-inference time. This is "
        "clean-reference hyperparameter calibration, unlike the U-Net's noisy-only checkpoint selection. "
        "The chosen recipe, checkpoint step and inference option are frozen before the full-test run; "
        "there is no per-test-image PSNR-based stopping or configuration selection.\n\n"
        f"The resulting full-test recipe is {tex(settings)}, with seed 681 and four CPU threads. "
        f"The adaptation learning rate remains $10^{{-3}}$, halved every 1,000 steps. The output uses {ensemble}. "
        "Optimization checkpoints every 250 steps preserve model, optimizer, scheduler and random state for "
        "exact continuation after interruption. The recorded source/input hashes prevent mixing different runs.\n"
    )
    save_tex('n2n_extension_method.tex', method)

    old_n2n, _ = check_run(ROOT / 'results/test_n2n_three_crops', [ids[i] for i in (0, 78, 155)])
    old_mean = mean(float(r['psnr_db']) for r in old_n2n)
    new_three = mean(float(lookup['n2n'][ids[i]]['psnr_db']) for i in (0, 78, 155))
    beats_noisy = sum(float(r['psnr_db']) > float(lookup['noisy'][r['id']]['psnr_db']) for r in runs['n2n'][0])
    beats_bm3d = sum(float(r['psnr_db']) > float(lookup['bm3d'][r['id']]['psnr_db']) for r in runs['n2n'][0])
    long_steps = sum(int(r['long_step_count']) for r in runs['n2n'][0])
    resumed = sum(int(r['resumes']) > 0 for r in runs['n2n'][0])
    long_step_records = []
    for row in runs['n2n'][0]:
        record = read(ROOT / 'results/test_n2n_full/adaptation' / row['id'] / 'complete.json')
        long_step_records.extend(dict(crop_id=row['id'], **step) for step in record['long_steps'])
    longest_step = max((step['seconds'] for step in long_step_records), default=0.)
    timing_notes = {
        'scope': 'full 156-crop N2N extension',
        'timing': 'All recorded adaptation plus inference times are retained; the summary is their median.',
        'long_step_threshold_seconds': 30,
        'long_steps': long_step_records,
        'largest_step_seconds': longest_step,
        'crops_reloaded_from_progress_checkpoints': resumed,
        'cause': 'Not inferred. Long elapsed intervals can include system suspension or contention.',
        'effect_on_scores': 'The same fixed number of optimizer steps is completed; no crop is omitted.',
        'historical_three_crop_exception': 'See results/TIMING_NOTES.json; its exclusion does not apply to this full run.',
    }
    (ROOT / 'docs/N2N_TIMING_NOTES.json').write_text(json.dumps(timing_notes, indent=2), encoding='utf-8')
    discussion = (
        f"{LABELS[best]} has the highest mean PSNR on the matched 156-crop test split. The selected "
        f"ZS-N2N configuration obtains {n['psnr_db']:.3f} dB / {n['ssim']:.4f}, changing mean PSNR by "
        f"{n['psnr_db'] - noisy['psnr_db']:+.3f} dB relative to noisy input, "
        f"{n['psnr_db'] - b['psnr_db']:+.3f} dB relative to BM3D and "
        f"{n['psnr_db'] - u['psnr_db']:+.3f} dB relative to N2V. It exceeds noisy-input PSNR on "
        f"{beats_noisy}/156 crops and BM3D on {beats_bm3d}/156. These crop counts are descriptive and "
        "do not establish significance across independent scenes.\n\n"
        f"On the original three displayed crops, the new N2N recipe averages {new_three:.3f} dB "
        f"versus {old_mean:.3f} dB for the archived original recipe. Both use those same three crop IDs; "
        "the contrast changes multiple declared settings and is a small-sample check, not a full-test "
        "estimate of the original recipe or an isolated causal attribution.\n\n"
        f"The N2V checkpoint changes mean PSNR by {u['psnr_db'] - noisy['psnr_db']:+.3f} dB relative "
        f"to noisy input, and by {u['psnr_db'] - runs['neighbor_mean'][1]['psnr_db']:+.3f} dB relative "
        "to its untrained neighbour-average control. Its improvement over noisy input alone therefore "
        "does not establish a benefit from learning beyond that interpolation control. The visible grid "
        "in the labelled N2V failure remains a limitation of that model.\n\n"
        "N2N selection used a small, previously used validation subset. The calibration difference can "
        "overestimate generalization; the full-test table reports the frozen recipe without further tuning. "
        f"The full N2N run records {long_steps} optimization steps over 30 seconds "
        f"(the longest is {longest_step:,.1f} seconds); {resumed} crops were reloaded from progress checkpoints. "
        "All measured times remain in the median; long steps are not automatically attributed to sleep. "
        "The new four-thread timing is not a controlled speed comparison with the original two-thread run.\n"
    )
    save_tex('measured_discussion.tex', discussion)
    headline = (f"On the same 156 test crops, ZS-N2N obtains {n['psnr_db']:.3f} dB, N2V "
                f"{u['psnr_db']:.3f} dB and BM3D {b['psnr_db']:.3f} dB. {LABELS[best]} leads this "
                "comparison. The N2N configuration is chosen on validation data and frozen before test scoring.\n")
    save_tex('headline_findings.tex', headline)
    official = values.get('official_dnd')
    dnd_sentence = (f"The frozen N2V checkpoint receives {official['psnr_db']:.3f} dB PSNR and "
                    f"{official['ssim']:.5f} SSIM on the official 1,000-crop DND sRGB evaluation. "
                    "No N2N DND score is claimed." if official else "Official DND status is reported separately for N2V.")
    if values.get('official_dnd_n2n'):
        n2n_dnd=values['official_dnd_n2n']
        dnd_sentence=(f"Official DND evaluation on 1,000 sRGB crops gives ZS-N2N "
                      f"{n2n_dnd['psnr_db']:.3f} dB/{n2n_dnd['ssim']:.4f} SSIM and N2V "
                      f"{official['psnr_db']:.3f} dB/{official['ssim']:.4f} SSIM.")
    abstract = (
        "We study real-world denoising without clean training targets, continuing our M1 fixed SIDD split "
        "and both learned methods implemented in M2: zero-shot Noise2Noise (ZS-N2N) and a Noise2Void-style "
        "U-Net. M3 fixes target leakage in simultaneous U-Net masking, trains on patches from all 364 training "
        "crops and selects its checkpoint by noisy masked validation loss. We extend ZS-N2N from three "
        "examples to all 156 test crops. A declared search over patch adaptation, pixel-shuffle stride, step "
        "count and transform averaging selects one global configuration on 12 validation crops using clean "
        "reference PSNR; clean images never enter its adaptation loss. Settings are frozen before test scoring. "
        f"On the same test images, ZS-N2N obtains {n['psnr_db']:.3f} dB mean PSNR and {n['ssim']:.4f} "
        f"mean SSIM; N2V obtains {u['psnr_db']:.3f} dB, noisy input {noisy['psnr_db']:.3f} dB and BM3D "
        f"{b['psnr_db']:.3f} dB. {LABELS[best]} leads this matched comparison. Controlled U-Net ablations "
        "and an untrained interpolation control are retained separately. " + dnd_sentence + " "
        "Saved predictions, per-crop measurements, weights and source identities support reproduction. "
        "One seed, two test scenes and reuse of validation data limit generalization claims."
    )
    if not 150 <= len(abstract.split()) <= 250:
        raise ValueError(f'Abstract word count outside rubric: {len(abstract.split())}')
    save_tex('abstract.tex', abstract)
    conclusion = (f"Both learned methods now have a matched 156-crop SIDD comparison. ZS-N2N obtains "
                  f"{n['psnr_db']:.3f} dB / {n['ssim']:.4f}, N2V {u['psnr_db']:.3f} dB / "
                  f"{u['ssim']:.4f}, and BM3D {b['psnr_db']:.3f} dB / {b['ssim']:.4f}. "
                  f"{LABELS[best]} has the highest mean PSNR. The N2N extension makes the comparison "
                  "complete while retaining the original evidence and declaring validation-based selection. "
                  + dnd_sentence + " Repeated seeds, broader scene coverage and correlation-aware objectives "
                  "remain future work.\n")
    save_tex('conclusion.tex', conclusion)

    # Rebuild only the N2N-containing panels. Keep the separately labelled N2V failure.
    old_qualitative = (REPORT / 'qualitative.tex').read_text(encoding='utf-8')
    failure_start = old_qualitative.rfind('\\begin{figure}')
    qualitative = ''
    for number, index in enumerate((0, 78, 155), 1):
        row = tests[index]
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.9), layout='constrained')
        for ax, method in zip(axes.ravel(), ('noisy', 'bm3d', 'nlm', 'n2v', 'n2n')):
            folder = 'test_n2n_full' if method == 'n2n' else 'test_' + method
            with np.load(ROOT / 'results' / folder / 'predictions' / f"{row['id']}.npz") as saved:
                ax.imshow(saved['image'].clip(0, 1))
            record = lookup[method][row['id']]
            label = 'ZS-N2N (selected)' if method == 'n2n' else LABELS[method]
            ax.set_title(f"{label}\n{float(record['psnr_db']):.3f} dB / {float(record['ssim']):.4f}", fontsize=13)
            ax.axis('off')
        axes.ravel()[-1].imshow(image(Path(args.data) / row['clean']))
        axes.ravel()[-1].set_title('Clean reference\nEvaluation only', fontsize=13)
        axes.ravel()[-1].axis('off')
        fig.savefig(FIGURES / f'example_{number}.png', dpi=160, bbox_inches='tight', pad_inches=.1)
        plt.close(fig)
        delta = float(lookup['n2n'][row['id']]['psnr_db']) - float(lookup['bm3d'][row['id']]['psnr_db'])
        qualitative += figure(f'example_{number}.png',
                              f'Predeclared test example {number} (index {index}): ' + tex(row['id']) +
                              '. The N2N panel uses the frozen full-test recipe. Identical display scale and four-pixel scoring border apply. '
                              f'The N2N-minus-BM3D PSNR difference on this crop is {delta:+.3f} dB; these scores are not full-test means. '
                              + VISUAL_NOTES[number])
    qualitative += old_qualitative[failure_start:]
    save_tex('qualitative.tex', qualitative)
    values.update(main={m: s for m, (_, s) in runs.items()}, per_scene=scene_rows,
                  n2n_extension={'selected': selected, 'calibration_candidates': candidates,
                                 'original_three_psnr': old_mean, 'selected_three_psnr': new_three,
                                 'beats_noisy_crops': beats_noisy, 'beats_bm3d_crops': beats_bm3d,
                                 'long_step_count': long_steps, 'resumed_crops': resumed},
                  abstract=abstract, abstract_word_count=len(abstract.split()))
    (ROOT / 'results/report_values.json').write_text(json.dumps(values, indent=2), encoding='utf-8')
    document = (REPORT / 'report.tex').read_text(encoding='utf-8')
    today = datetime.now().strftime('%d %B %Y').lstrip('0')
    document = re.sub(r'Milestone 3, \d+ \w+ \d{4}', 'Milestone 3, ' + today, document, count=1)
    (REPORT / 'report.tex').write_text(document, encoding='utf-8')
    print(f'Full N2N report inputs built from 156 verified crops. Abstract: {len(abstract.split())} words.')


if __name__ == '__main__':
    main()
