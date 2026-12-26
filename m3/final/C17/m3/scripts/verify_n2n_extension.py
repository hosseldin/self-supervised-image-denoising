"""Verify the frozen N2N selection and independently rescore its saved images."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from statistics import mean, median
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from c17.metrics import score


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def verify(data=None):
    calibration=ROOT/'results/n2n_calibration';full=ROOT/'results/test_n2n_full'
    selected=read(calibration/'selected_config.json');protocol=read(full/'protocol.json')
    plan=read(ROOT/'docs/N2N_EXTENSION_PLAN.json')
    calibration_protocol=read(calibration/'protocol.json')
    if calibration_protocol['status']!='complete':raise ValueError('Calibration not complete')
    with (ROOT/'results/verification/manifest.csv').open(encoding='utf-8') as f:manifest=list(csv.DictReader(f))
    val=[r for r in manifest if r['split']=='val'];test=[r for r in manifest if r['split']=='test']
    val_ids=[val[i]['id'] for i in plan['calibration_indices']];test_ids=[r['id'] for r in test]
    if set(val_ids)&set(test_ids) or selected['calibration_ids']!=val_ids:raise ValueError('Selection split mismatch')
    if selected['plan_sha256']!=digest(ROOT/'docs/N2N_EXTENSION_PLAN.json'):raise ValueError('Plan changed')
    if selected['candidate_summaries_sha256']!=digest(calibration/'candidate_summaries.json'):raise ValueError('Calibration summary changed')
    if selected['per_crop_candidates_sha256']!=digest(calibration/'per_crop_candidates.json'):raise ValueError('Calibration records changed')
    for relative,expected in selected['source_sha256'].items():
        if digest(ROOT/relative)!=expected:raise ValueError('Adaptation source changed: '+relative)
    candidates=read(calibration/'per_crop_candidates.json');summaries=read(calibration/'candidate_summaries.json')
    expected_keys={(r['name'],s,e) for r in plan['recipes'] for s in plan['checkpoints'] for e in (False,True)}
    actual_keys={(r['recipe'],r['steps'],r['ensemble']) for r in summaries}
    if actual_keys!=expected_keys or len(summaries)!=len(expected_keys):raise ValueError('Wrong calibration candidates')
    if len(candidates)!=len(expected_keys)*len(val_ids):raise ValueError('Wrong calibration row count')
    for row in candidates:
        if not all(math.isfinite(float(row[k])) for k in ('psnr_db','ssim','seconds')):
            raise ValueError('Nonfinite calibration measurement')
        folder=calibration/row['recipe']/row['id']
        record=read(folder/'complete.json')
        if record['signature']['source_sha256']!=selected['source_sha256']:
            raise ValueError('Calibration source identity differs')
        expected_recipe=next(r for r in plan['recipes'] if r['name']==row['recipe'])
        if record['signature']['recipe']!=expected_recipe or record['signature']['seed']!=selected['seed'] or record['signature']['threads']!=selected['threads']:
            raise ValueError('Calibration recipe, seed or thread count differs')
        if digest(folder/row['prediction_file'])!=row['prediction_sha256']:
            raise ValueError('Calibration prediction changed')
        if not (folder/f"model_step{row['steps']}.pt").is_file():
            raise ValueError('Calibration checkpoint missing')
    for summary in summaries:
        group=[r for r in candidates if (r['recipe'],r['steps'],r['ensemble'])==(summary['recipe'],summary['steps'],summary['ensemble'])]
        if [r['id'] for r in group]!=val_ids:raise ValueError('Candidate crop IDs differ')
        if summary['count']!=len(val_ids):raise ValueError('Calibration summary count differs')
        for key in ('psnr_db','ssim'):
            if abs(mean(r[key] for r in group)-summary[key])>1e-10:raise ValueError('Calibration average differs')
        if abs(median(r['seconds'] for r in group)-summary['median_seconds'])>1e-10:raise ValueError('Calibration timing differs')
    best=max(r['psnr_db'] for r in summaries)
    winner=min((r for r in summaries if r['psnr_db']>=best-.01),key=lambda r:r['median_seconds'])
    if selected['selected']!=winner:raise ValueError('Selection does not follow declared rule')
    reference=next(r for r in summaries if r['recipe']=='original_full' and r['steps']==3000 and not r['ensemble'])
    if selected['baseline_validation']!=reference:raise ValueError('Original calibration reference differs')
    if protocol['status']!='complete' or protocol['ids']!=test_ids or protocol['count']!=156:raise ValueError('Full test not complete')
    if protocol['selected_config_sha256']!=digest(calibration/'selected_config.json'):raise ValueError('Full test configuration changed')
    with (full/'per_crop.csv').open(encoding='utf-8') as f:measurements=list(csv.DictReader(f))
    if [r['id'] for r in measurements]!=test_ids:raise ValueError('Full test CSV order differs')
    summary=read(full/'summary.json')
    for key in ('psnr_db','ssim'):
        if abs(mean(float(r[key]) for r in measurements)-summary[key])>1e-10:raise ValueError('Full-test summary differs')
    if abs(median(float(r['seconds']) for r in measurements)-summary['median_seconds'])>1e-10:raise ValueError('Full-test timing differs')
    for row in measurements:
        record=read(full/'adaptation'/row['id']/'complete.json')
        if record['signature']['source_sha256']!=selected['source_sha256']:
            raise ValueError('Full-test adaptation source identity differs')
        expected=record['candidates'][0]
        if record['signature']['recipe']!=selected['recipe'] or expected['steps']!=winner['steps'] or expected['ensemble']!=winner['ensemble']:
            raise ValueError('Per-image settings differ from frozen choice')
        if digest(full/'predictions'/f"{row['id']}.npz")!=row['prediction_sha256'] or expected['prediction_sha256']!=row['prediction_sha256']:
            raise ValueError('Prediction bytes differ')
        if record['signature']['seed']!=selected['seed'] or record['signature']['threads']!=selected['threads']:
            raise ValueError('Per-image seed or thread count changed')
        if not (full/'adaptation'/row['id']/f"model_step{winner['steps']}.pt").is_file():
            raise ValueError('Full-test adaptation checkpoint missing')
    checked=0;largest=0.
    if data is not None:
        data=Path(data);lookup={r['id']:r for r in manifest}
        if digest(data/'manifest.csv')!=digest(ROOT/'results/verification/manifest.csv'):raise ValueError('Input manifest changed')
        files=[(calibration/r['recipe']/r['id']/r['prediction_file'],r) for r in candidates]
        files.extend((full/'predictions'/f"{r['id']}.npz",r) for r in measurements)
        for path,row in files:
            crop_record=read((path.parent/'complete.json') if 'n2n_calibration' in path.parts
                             else full/'adaptation'/row['id']/'complete.json')
            noisy_path=data/lookup[row['id']]['noisy']
            clean_path=data/lookup[row['id']]['clean']
            if digest(noisy_path)!=crop_record['signature']['noisy_sha256']:raise ValueError('Noisy input changed')
            if digest(clean_path)!=crop_record['clean_sha256']:raise ValueError('Reference changed')
            with Image.open(clean_path) as im:reference=np.asarray(im.convert('RGB'),dtype=np.float32)/255.
            with np.load(path,allow_pickle=False) as z:prediction=z['image']
            if prediction.shape!=reference.shape or not np.isfinite(prediction).all():raise ValueError('Invalid prediction')
            actual=score(prediction,reference)
            error=max(abs(float(row[k])-value) for k,value in zip(('psnr_db','ssim'),actual))
            if error>1e-10:raise ValueError('Independent score mismatch')
            largest=max(largest,error);checked+=1
    receipt=dict(status='pass',validation_crops=len(val_ids),calibration_candidates=len(summaries),test_crops=156,
                 predictions_rescored=checked,maximum_score_error=largest,selected=winner,
                 selection_uses_validation_only=True,official_dnd_scope='This verifies SIDD evidence. Official DND scores use separate server receipts; scripts/dnd_n2n_receipt.py validates the N2N receipt against its complete export audit.')
    print(json.dumps(receipt,indent=2));return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data');p.add_argument('--output')
    args=p.parse_args();receipt=verify(args.data)
    if args.output:Path(args.output).write_text(json.dumps(receipt,indent=2),encoding='utf-8')
