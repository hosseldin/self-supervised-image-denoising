"""Refresh delivery prose only after an audited official N2N DND receipt exists."""
import json
from pathlib import Path
from statistics import median
from dnd_n2n_receipt import load_official

ROOT = Path(__file__).resolve().parents[1]


def replace(path, old, new):
    file = ROOT / path
    text = file.read_text(encoding='utf-8')
    if new in text:
        return
    if text.count(old) != 1:
        raise ValueError(f'Expected one prose anchor in {path}: {old[:60]}')
    file.write_text(text.replace(old, new), encoding='utf-8')


def main():
    loaded = load_official()
    if loaded is None:
        raise ValueError('No official N2N DND receipt; do not mark evaluation complete')
    result, state = loaded
    submitted = json.loads((ROOT / 'results/dnd_n2n_gpu_export/submission.json').read_text())
    sid = result['submission_id']
    score = f"{result['psnr_db']:.4f} dB PSNR / {result['ssim']:.4f} SSIM"
    throughput = median(r['throughput_seconds_per_crop'] for r in state['bundles'].values())
    replace('report/report.tex',
            'No N2N DND submission or score is claimed in this extension.',
            'The selected ZS-N2N recipe is evaluated separately on the same 1,000 official crops, with independent noisy-only adaptation per crop and the GPU protocol described below.')
    replace('report/report.tex',
            'Further work should test repeated seeds, more scenes, N2N on DND and camera-specific noise correlations.',
            'Further work should test repeated seeds, more scenes and camera-specific noise correlations.')
    replace('README.md',
            'The N2N extension has no DND submission or official score; the N2V result must not\nbe attributed to it.',
            f'The selected **ZS-N2N** recipe was also evaluated on all 1,000 official crops in private submission **{sid}**: **{score}**. '
            'Its separate receipt and export audit are in `results/dnd_n2n_gpu_export/`. '
            'The settings were frozen from SIDD validation; no DND scores selected the recipe. '
            'Each crop has independent noisy-only adaptation. Twenty models execute together on a Tesla T4 without sharing parameters. '
            f'Median batch training-plus-inference time divided by 20 is **{throughput:.3f} seconds per crop**; this is throughput, not single-crop latency. '
            'It excludes input/output and checkpoints and is not a controlled comparison with the SIDD CPU timings.')
    readme = ROOT / 'README.md'
    text = readme.read_text(encoding='utf-8')
    heading = '### Reproducing the N2N DND export'
    if heading not in text:
        section = '''### Reproducing the N2N DND export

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

'''
        text = text.replace('## Report, presentation and submission', section + '## Report, presentation and submission')
        readme.write_text(text, encoding='utf-8')
    replace('docs/M3_REQUIREMENTS_CHECK.txt',
            '  COMPLETE for N2V U-Net only:', '  COMPLETE for N2V U-Net:')
    replace('docs/M3_REQUIREMENTS_CHECK.txt',
            '  No official N2N DND result is claimed.',
            f'  COMPLETE separately for ZS-N2N: private request {sid}, 1000 sRGB crops; {score}.\n'
            '  See results/dnd_n2n_gpu_export/official_result.json, official_receipt.txt and\n'
            '  export_verification.json. The recipe is frozen from SIDD validation.\n'
            '  GPU batch throughput is labelled separately from serial SIDD CPU timing.')
    replace('docs/CHANGES_FROM_M1_M2_AR.txt',
            'لا توجد نتيجة DND لـN2N في هذه التوسعة، ولا نعيد استخدام نتائج التقديمات القديمة.',
            f'اكتمل أيضًا تقييم N2N منفصلًا في الطلب الخاص {sid}: ‏{score} على نفس 1000 crop. '
            'كل crop له نموذج مستقل، والإعدادات ثابتة من SIDD validation. التشغيل على T4 يجمع 20 نموذجًا مستقلًا للتسريع؛ '
            'لا نعيد استخدام درجات التقديمات القديمة ولا نقارن زمن الـGPU مباشرة بزمن CPU.')
    replace('docs/PRESENTATION_CUES.txt',
            '6:10–6:50  Hossam: official private DND request 12551 for N2V only: 27.9929 dB / 0.6815 SSIM on 1000 sRGB crops. N2N has no official DND score. Published references have different training protocols; do not mix these scores with local SIDD averages.',
            f'6:10–6:50  Hossam: official private DND scores on the same 1000 sRGB crops: N2V request 12551, 27.9929 dB / 0.6815 SSIM; N2N request {sid}, {score}. '
            'N2N uses independent noisy-only adaptation; N2V uses its frozen checkpoint. GPU throughput differs from serial CPU latency. Published references have different training protocols; do not mix DND with local SIDD averages.')
    replace('docs/TEAM_HANDOFF_AR.txt',
            'اكتمل DND لأوزان N2V U-Net في الطلب الخاص 12551: ‏27.9929 dB وSSIM ‏0.6815 على 1000 crop. إيصال الموقع محفوظ في official_receipt.txt ومعه official_result.json؛ لا تخلطيه بنتائج النماذج القديمة أو تنسبيه إلى N2N.',
            f'اكتمل DND لكل من N2V (الطلب 12551: ‏27.9929 dB و0.6815 SSIM) وN2N (الطلب {sid}: ‏{score}) على 1000 crop. '
            'لكل نموذج إيصال مستقل في مجلد نتائجه. يراجع حسام ربط الإيصال بالتوقعات والأوزان، وتراجع ملك استقلال نماذج N2N وإعداداتها الثابتة. لا تُنسب نتيجة نموذج إلى الآخر.')
    info = (
        f'DND private submission {sid} — M3 ZS-N2N\n\n'
        'Submitted name: C17 M3 ZS-N2N PD4 D4 seed 681\n'
        'Track: sRGB; no variance-stabilizing transform.\n'
        'Scope: 50 official source images, 20 crops each, 1000 independent noisy-only models.\n'
        'Selection: frozen SIDD validation recipe; patch 64, PD stride 4, 3000 steps,\n'
        'Adam 0.001, StepLR(1000, 0.5), eight D4 transforms, seed 681.\n'
        'Backend: Colab Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.16, two CPU threads,\n'
        'float32; TF32 and mixed precision disabled. Twenty independent grouped models;\n'
        'no shared parameters, training examples or optimizer moments.\n'
        f'Official result: {score}.\nSource: {result["source_url"]}\n'
        f'Export identity: {result["export_fingerprint_sha256"]}\n'
        f'Median batch-compute/20: {throughput:.6f} seconds per crop.\n'
        f'The required submission form recorded {submitted["submitted_runtime_seconds"]:.6f} seconds\n'
        f'from the first {submitted["runtime_basis_crops"]} crops available at request creation.\n'
        'The report median above instead includes all 1000 crops.\n'
        'This includes adaptation plus inference, excludes loading/checkpoint/MAT writing,\n'
        'and is throughput-normalized, not single-crop latency or a CPU speedup claim.\n'
        'The source, all MAT pixel hashes and all independent model states were audited.\n'
        'Audit integrity is distinct from the official server quality score.\n'
    )
    (ROOT / 'docs/N2N_DND_SUBMISSION_DETAILS.txt').write_text(info, encoding='utf-8')
    backend = ROOT / 'docs/N2N_DND_GPU_BACKEND.json'
    data = json.loads(backend.read_text())
    data['official_result'] = result
    backend.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print('Updated report prose, README and team notes from the verified official receipt.')


if __name__ == '__main__':
    main()
