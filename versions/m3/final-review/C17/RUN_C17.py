"""C17 project entry point. By default, audit saved outputs offline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import statistics
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / 'history'
M3 = ROOT / 'm3'
METHODS = ('noisy', 'bm3d', 'nlm', 'neighbor_mean', 'n2v', 'n2n_full')
EARLY = ('m1_baselines', 'm2_n2n', 'm2_n2v')
sys.dont_write_bytecode = True

# The release ZIPs retain the original documentation. Verify the project
# files against SHA256.json and the archived versions against their own hashes.
ARCHIVED_DOC_SHA256 = {
    'm3/team/Mennatalla/OWNERSHIP.json': '471959740c7d1228e404456837867cc22a20466ef42d0c8c2bac870b51abeba3',
    'm3/docs/DATA_PROVENANCE.txt': '8859a0c3f034beefd17f894ee7b2b3245599e43ccd16656396a4ecdc1e949453',
}


def read(file):
    return json.loads(file.read_bytes())


def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(folder, script, *args, log=None):
    cmd = [sys.executable, '-B', '-u', str(folder / 'scripts' / script), *map(str, args)]
    print('>', script, *args, flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               PYTHONUTF8='1', PYTHONOPTIMIZE='0')
    subprocess.run(cmd, check=True, cwd=folder, env=env, stdout=log)


def compare(m3):
    base = m3 / 'results'
    expected = [r['id'] for r in rows(base / 'verification/manifest.csv') if r['split'] == 'test']
    require(len(expected) == len(set(expected)) == 156, 'Unexpected M3 test set')
    scores = []
    print('M3 | SIDD test | 156 crops per method | mean PSNR (dB), mean SSIM')
    for method in METHODS:
        folder = base / ('test_' + method)
        data = rows(folder / 'per_crop.csv')
        summary = read(folder / 'summary.json')
        require([r['id'] for r in data] == expected, f'{method} crop IDs or order changed')
        require(summary['count'] == 156 and summary['split'] == 'test', f'{method} split')
        values = [statistics.mean(float(r[k]) for r in data) for k in ('psnr_db', 'ssim')]
        for key, value in zip(('psnr_db', 'ssim'), values):
            require(abs(value - summary[key]) < 1e-8, f'{method} {key} mismatch')
        scores.append((method, 156, *values))
        print(f'  {method:15} {values[0]:8.4f}  {values[1]:.5f}')
    return scores


def check():
    manifest = read(ROOT / 'SHA256.json')
    invalid = [n for n, h in manifest.items() if not (ROOT / n).is_file() or digest(ROOT / n) != h]
    require(not invalid, f'Missing or changed files ({len(invalid)}). Check the three uploads. First files {invalid[:6]}')
    print('Package verified.', len(manifest), 'files match the distribution.')
    split = read(HISTORY / 'results/split.json')['splits']
    test = read(HISTORY / 'results/test_results.json')
    require([split[x]['crops'] for x in ('train','val','test')] == [364,120,156], 'Unexpected split')
    require(test['n_test_crops'] == 156, 'M1 count')
    print('M1 | SIDD test | 156 crops | saved means')
    for method, r in test['results'].items():
        print(f"  {method:15} {r['psnr']:8.4f}  {r['ssim']:.5f}")
    print('M2 | SIDD validation | earlier baselines, then the Colab rerun')
    for name in ('review_m2_baselines.py', 'review_mennatalla_run.py'):
        run(HISTORY, name)
    print('M2 | The neural notebooks each show one example. See history/report/m2/report.pdf, Table 3.')
    compare(M3)
    sys.path.insert(0, str(M3 / 'scripts'))
    from dnd_n2n_receipt import load_official
    n2n, _ = load_official()
    dnd = M3 / 'results/dnd_export'
    official = read(dnd / 'official_result.json')
    export = read(dnd / 'export_verification.json')
    require(official['crop_count'] == export['complete_crops'] == 1000 and
            len(export['bundles']) == export['complete_images'] == 50 and
            official['checkpoint_sha256'] == export['checkpoint_sha256'] ==
            read(dnd / 'export_status.json')['signature']['checkpoint_sha256'], 'N2V export mismatch')
    for label, result, sid in [('N2V', official, 12551), ('ZS-N2N', n2n, 12562)]:
        require(result and int(result['submission_id']) == sid and
                result['status'] == 'official_evaluation_complete', label + ' receipt')
        print(f"DND | {label} | stored receipt {sid} | 1000 crops | {result['psnr_db']:.4f} dB, {result['ssim']:.4f} SSIM")
    pilot = read(ROOT / 'pilot/m3-results/sidd/results.json')
    require(len(pilot['noisy']) == 4, 'Pilot sample count')
    print('Separate GitHub pilot | 4 SIDD crops. Excluded from the 156-crop table.')
    for name in EARLY + ('m3_sidd_comparison','m3_n2n_dnd'):
        list(cells(name, Path('Data')))
    adapted_pilot(Path('Data'))
    print('PASS | Offline evidence and notebook syntax checks. No training or DND submission.')


def unpack(archives, work):
    entries = read(ROOT / 'archives.json')
    for n, entry in entries.items():
        src = archives / n
        require(src.is_file() and digest(src) == entry['sha256'], f'Missing or different archive {n}')
    for n in sorted(entries):
        print('Extracting', n, flush=True)
        with zipfile.ZipFile(archives / n) as z:
            for info in z.infolist():
                name = PurePosixPath(info.filename)
                require(name.parts and name.parts[0] == 'm3' and '..' not in name.parts
                        and ':' not in info.filename and '\\' not in info.filename, 'Invalid archive path')
                if info.is_dir():
                    continue
                target = work / name
                target.resolve().relative_to(work)
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src:
                    if target.exists():
                        require(digest(target) == hashlib.sha256(src.read()).hexdigest(), 'Conflicting archive entry')
                    else:
                        with target.open('xb') as out:
                            shutil.copyfileobj(src, out)

    check_extracted_files(work)


def check_extracted_files(work):
    for name, current_hash in read(ROOT / 'SHA256.json').items():
        if name.startswith('m3/'):
            expected = ARCHIVED_DOC_SHA256.get(name, current_hash)
            require(digest(work / name) == expected, f'Archive file differs at {name}')


def verify(work, data):
    m3 = work / 'm3'
    run(m3, 'verify_m3.py')
    for script, report in [('verify_prediction_scores.py','predictions.json'),
                           ('verify_n2n_extension.py','n2n.json')]:
        run(m3, script, '--data', data, '--output', work / report)
    with (work / 'sidd_test.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['method','count','psnr_db','ssim'])
        writer.writerows(compare(m3))


def local_code(name, data, code):
    if 'kagglehub.dataset_download(' in code:
        if name == 'm1_baselines':
            code = f'data_dir = Path({str(data)!r})'
        else:
            code = f'dataDir = Path({str(data)!r})\n' + code[code.index('captures = []'):]
    return '\n'.join(l for l in code.splitlines() if not l.strip().startswith(
        ('%pip ', 'import truststore', 'truststore.inject_into_ssl(', 'import kagglehub',
         'from tqdm.notebook import tqdm')))


def adapted_pilot(data):
    # The pilot imports the newer N2V notebook from its own working directory.
    nb = read(ROOT / 'pilot/notebooks/m2_n2v.ipynb')
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = local_code('m2_n2v', data, ''.join(cell['source']))
            compile(source, f'pilot n2v cell {i}', 'exec')
            cell['source'] = source.splitlines(keepends=True)
            cell['outputs'] = []
    return nb


def cells(name, data):
    # The submitted notebooks stay intact. Only replace the download and
    # interactive setup in memory, and release the full source after cropping.
    base = HISTORY if name in EARLY else ROOT / 'pilot'
    nb = read(base / 'notebooks' / (name + '.ipynb'))
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] != 'code':
            continue
        code = local_code(name, data, ''.join(cell['source']))
        if name == 'm3_n2n_dnd':
            code = code.replace('Path("../../dnd_data-local/dnd_2017.zip")', f'Path({str(data)!r})')
        if name == 'm1_baselines':
            code = code.replace('col : col + CROP_SIZE],', 'col : col + CROP_SIZE].copy(),')
        yield compile(code, f'{name} cell {i}', 'exec')


def notebook(name, data):
    import matplotlib.pyplot as plt
    if name != 'm1_baselines':
        import torch
        torch.manual_seed(681)
    def show(*args, **kwargs):
        for idx in plt.get_fignums():
            path = Path(f'{name}_{len(list(Path.cwd().glob(name + "_*.png"))) + 1}.png')
            plt.figure(idx).savefig(path, dpi=150, bbox_inches='tight')
        plt.close('all')
    plt.show = show
    ns = {'__name__': '__main__'}
    for compiled in cells(name, data):
        exec(compiled, ns)
    show()


def raw_folder(source, work):
    if source.is_dir():
        require(len([d for d in source.iterdir() if d.is_dir()]) == 160,
                'Choose the SIDD Small sRGB Data directory with 160 capture folders.')
        return source
    data = work / 'raw' / 'Data'
    count = 0
    with tarfile.open(source, 'r:*') as archive:
        for item in archive:
            parts = PurePosixPath(item.name).parts
            if not item.isfile() or len(parts) < 3 or parts[-3] != 'Data':
                continue
            if not parts[-1].upper().endswith('.PNG') or not parts[-1].upper().startswith(('GT_SRGB_', 'NOISY_SRGB_')):
                continue
            require(all(':' not in x and '\\' not in x and x != '..' for x in parts[-2:]), 'Unsafe filename')
            path = data.joinpath(*parts[-2:])
            path.resolve().relative_to(data)
            path.parent.mkdir(exist_ok=True, parents=True)
            with archive.extractfile(item) as src, path.open('xb') as out:
                shutil.copyfileobj(src, out)
            count += 1
    require(count == 320, f'Expected 320 PNG files, found {count}')
    return data

def execute_notebook(name, data, cwd, work):
    print('Executing', name, 'in a separate process. See', work / (name + '.log'), flush=True)
    with (work / (name + '.log')).open('x', encoding='utf-8') as log:
        subprocess.run([sys.executable,'-B','-u',str(ROOT / 'RUN_C17.py'),'_cell',name,str(data)],
                       cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1', PYTHONOPTIMIZE='0'))


def pilot(work, raw, dnd_zip):
    cwd = work / 'pilot/notebooks'
    cwd.mkdir(parents=True)
    results = cwd.parent / 'm1-results'
    results.mkdir()
    shutil.copyfile(HISTORY / 'results/test_results.json', results / 'test_results.json')
    shutil.copyfile(HISTORY / 'notebooks/m2_n2n.ipynb', cwd / 'm2_n2n.ipynb')
    (cwd / 'm2_n2v.ipynb').write_text(json.dumps(adapted_pilot(raw)), encoding='utf-8')
    execute_notebook('m3_sidd_comparison', raw, cwd, work)
    if dnd_zip:
        execute_notebook('m3_n2n_dnd', dnd_zip, cwd, work)


def full(work, sidd, dnd, include_pilot, dnd_zip):
    raw = raw_folder(sidd, work)
    early = work / 'early' / 'notebooks'
    early.mkdir(parents=True)
    data = work / 'prepared'
    run(HISTORY, 'run_m2_baselines.py', 'prepare', '--sidd-dir', raw, '--output', data)
    for name in EARLY:
        execute_notebook(name, raw, early, work)
    run(HISTORY, 'run_m2_baselines.py', 'run', '--data', data, '--output', work / 'm2_baselines')
    m3 = work / 'm3'
    run(M3, 'create_fresh_workspace.py', '--destination', m3)
    run(m3, 'run_m3.py', 'train', '--data', data, '--output', m3 / 'checkpoints/n2v_m3_seed681', '--epochs', 30)
    for script in ('finish_sidd_experiments.py','run_pd_ablation.py','resume_n2n_extended.py'):
        run(m3, script, '--data', data)
    verify(work, data)
    if include_pilot:
        pilot(work, raw, dnd_zip)
    if dnd:
        run(m3, 'export_dnd_m3.py', '--data', dnd)
        run(m3, 'export_dnd_n2n.py', '--data', dnd)
        print('Local exports only. New scores require evaluation by the DND server.')


def smoke(work, assets):
    data = assets / 'm3/data/m1'
    checkpoint = assets / 'm3/checkpoints/n2v_m3_seed681/best.pt'
    require(checkpoint.is_file() and (data / 'manifest.csv').is_file(),
            'Use the output directory of a completed verify run for --assets.')
    run(HISTORY, 'run_m2_baselines.py', 'run', '--data', data, '--limit', 1,
        '--output', work / 'm2_first_validation')
    for method in ('noisy','bm3d','nlm','n2v'):
        extra = ['--checkpoint', checkpoint] if method == 'n2v' else []
        run(M3, 'run_m3.py', 'evaluate', '--method', method, '--data', data,
            '--split', 'test', '--indices', 0, '--output', work / method, *extra)
    # Each ZS-N2N crop has its own weights. Match the saved ID before inference.
    import torch
    import numpy as np
    from run_m3 import read_image, tensor, make_n2n, score
    from c17.n2n_extended import predict
    reference = M3 / 'results/test_n2n_full'
    target = rows(reference / 'per_crop.csv')[0]
    item = next(r for r in rows(data / 'manifest.csv') if r['id'] == target['id'])
    choice = read(M3 / 'results/n2n_calibration/selected_config.json')
    winner = choice['selected']
    model_path = (assets / 'm3/results/test_n2n_full/adaptation' / item['id'] /
                  f"model_step{winner['steps']}.pt")
    state = torch.load(model_path, map_location='cpu', weights_only=True)
    require(state['crop_id'] == item['id'] and state['recipe'] == choice['recipe'], 'Wrong N2N weights')
    model = make_n2n().to(memory_format=torch.channels_last)
    model.load_state_dict(state['state_dict'])
    noisy = tensor(read_image(data / item['noisy'])).contiguous(memory_format=torch.channels_last)
    pred = predict(model, noisy, choice['recipe']['pd_stride'], winner['ensemble'])
    image = pred[0].permute(1,2,0).numpy().copy()
    psnr, ssim = score(image, read_image(data / item['clean']))
    output = work / 'n2n_full'
    output.mkdir()
    np.savez_compressed(output / 'prediction.npz', prediction=image)
    summary = dict(id=item['id'], method='n2n', count=1, psnr_db=psnr, ssim=ssim)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('ZS-N2N | first test crop | saved weights, fresh inference', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode')
    sub.add_parser('check', help='Offline saved-result audit (default)')
    sub.add_parser('demo', help='Audit and open the saved local demo')
    for mode, flag, helptext in [
        ('verify','--archives','Verify the 15 archives, unpack and rescore saved predictions'),
        ('smoke','--assets','Run one validation and one test example using an earlier verify output'),
        ('pilot','--sidd','Run the separate four-crop GitHub study only'),
        ('full','--sidd','Rerun M1 to M3 from raw SIDD Small Data or a tar file')]:
        command = sub.add_parser(mode, help=helptext)
        command.add_argument(flag, type=Path, required=True)
        command.add_argument('--work', type=Path, required=True, help='New directory outside C17')
        if mode == 'full':
            command.add_argument('--dnd', type=Path, help='Optional local DND sRGB dataset for CPU exports')
            command.add_argument('--with-pilot', action='store_true', help='Run the four-crop branch separately too')
        if mode in ('full','pilot'):
            command.add_argument('--pilot-dnd-zip', type=Path, help='Optional DND zip for the one-crop pilot')
    a = parser.parse_args()
    check()
    if a.mode == 'demo':
        import webbrowser
        webbrowser.open((M3 / 'demo/index.html').as_uri())
    if a.mode in (None, 'check', 'demo'):
        return
    work = a.work.resolve()
    require(not work.is_relative_to(ROOT) and not work.exists(), 'Use a new output directory outside C17')
    work.mkdir(parents=True)
    if a.mode == 'verify':
        unpack(a.archives.resolve(), work)
        verify(work, work / 'm3/data/m1')
    elif a.mode == 'smoke':
        smoke(work, a.assets.resolve())
    elif a.mode == 'full':
        full(work, a.sidd.resolve(), a.dnd.resolve() if a.dnd else None,
             a.with_pilot or a.pilot_dnd_zip, a.pilot_dnd_zip.resolve() if a.pilot_dnd_zip else None)
    elif a.mode == 'pilot':
        pilot(work, raw_folder(a.sidd.resolve(), work), a.pilot_dnd_zip.resolve() if a.pilot_dnd_zip else None)
    print('Done. Outputs:', work)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '_cell' and sys.argv[2] in EARLY + ('m3_sidd_comparison','m3_n2n_dnd'):
        notebook(sys.argv[2], Path(sys.argv[3]))
    else:
        main()
