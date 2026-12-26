"""Review saved M3 measurements without training or denoising again."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import math

ROOT=Path(__file__).resolve().parents[1]
MAIN=('noisy','bm3d','nlm','neighbor_mean','n2v')


def load_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def check_run(folder, expected_ids):
    protocol=json.loads((folder/'protocol.json').read_text())
    summary=json.loads((folder/'summary.json').read_text())
    rows=load_rows(folder/'per_crop.csv')
    if protocol['status']!='complete':
        raise ValueError(f'Incomplete run: {folder.name}')
    if [r['id'] for r in rows]!=expected_ids or protocol['ids']!=expected_ids:
        raise ValueError(f'Wrong crop IDs/order: {folder.name}')
    if summary['count']!=len(rows) or protocol['count']!=len(rows):
        raise ValueError(f'Wrong count: {folder.name}')
    if summary['method']!=protocol['method'] or summary['split']!=protocol['split']:
        raise ValueError(f'Method/split disagreement: {folder.name}')
    if any(not math.isfinite(float(r['seconds'])) or float(r['seconds'])<0 for r in rows):
        raise ValueError(f'Invalid elapsed time: {folder.name}')
    for field in ('psnr_db','ssim'):
        values=[float(r[field]) for r in rows]
        if not all(math.isfinite(x) for x in values):
            raise ValueError(f'Nonfinite {field}')
        if abs(mean(values)-summary[field])>1e-10:
            raise ValueError(f'Summary disagreement: {folder.name}/{field}')
    if abs(median(float(r['seconds']) for r in rows)-summary['median_seconds'])>1e-10:
        raise ValueError(f'Timing disagreement: {folder.name}')
    if 'checkpoint_sha256' in protocol:
        checkpoint=(ROOT/'checkpoints'/('ablation_pd'+str(protocol['pd_stride']))/'best.pt'
                    if folder.name.startswith('ablation_pd') else ROOT/'checkpoints/n2v_m3_seed681/best.pt')
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=protocol['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed: {folder.name}')
    for r in rows:
        if not (folder/'predictions'/f"{r['id']}.npz").is_file():
            raise ValueError(f'Missing prediction: {r["id"]}')
    return rows,summary


def main():
    snapshot=ROOT/'results/ARTIFACT_SHA256.json'
    if snapshot.exists():
        for relative,expected in json.loads(snapshot.read_text()).items():
            file=(ROOT/relative).resolve()
            if not file.is_relative_to(ROOT.resolve()):
                raise ValueError('Artifact path leaves project folder')
            if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Packaged artifact changed: {relative}')
    manifest=load_rows(ROOT/'results/verification/manifest.csv')
    split={s:[r for r in manifest if r['split']==s] for s in ('train','val','test')}
    if {s:len(r) for s,r in split.items()}!={'train':364,'val':120,'test':156}:
        raise ValueError('Fixed split counts changed')
    scenes={s:{r['scene'] for r in rows} for s,rows in split.items()}
    if scenes['train']&scenes['val'] or scenes['train']&scenes['test'] or scenes['val']&scenes['test']:
        raise ValueError('Scene overlap')
    if any(r['clean'] for r in split['train']):
        raise ValueError('Training manifest contains clean paths')
    test_ids=[r['id'] for r in split['test']]
    validation_ids=[r['id'] for r in split['val']][::10]
    for method in MAIN:
        check_run(ROOT/'results'/f'test_{method}',test_ids)
    check_run(ROOT/'results/test_n2n_three_crops',[test_ids[i] for i in (0,78,155)])
    for name in ('ablation_stride4','ablation_stride8','ablation_pd1','ablation_pd2','ablation_pd5'):
        check_run(ROOT/'results'/name,validation_ids)
    extended=ROOT/'results/test_n2n_full'
    if extended.exists() or (ROOT/'results/n2n_calibration').exists():
        if not (extended/'summary.json').is_file():
            raise ValueError('The N2N extension is still incomplete; do not package it as a finished run.')
        check_run(extended,test_ids)
        from verify_n2n_extension import verify as verify_extension
        verify_extension()
    print('PASS: fixed scene split; every completed M3 run uses its declared crop IDs.')
    print('PASS: CSV means/medians match saved summaries; checkpoint identities and predictions exist.')
    if snapshot.exists():
        print('PASS: artifact bytes match the packaged SHA256 snapshot.')
    print('These checks do not rerun training, establish independent peer review, or validate an official DND score.')


if __name__=='__main__':
    main()
