"""Recompute saved prediction scores against the fixed evaluation references."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from verify_m3 import ROOT, MAIN, load_rows, main as verify

sys.path.insert(0, str(ROOT / 'src'))
from c17.metrics import score


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', default=str(ROOT/'docs/PREDICTION_SCORE_CHECK.json'))
    args=parser.parse_args()
    verify()
    data=Path(args.data)
    fixed=ROOT/'results/verification/manifest.csv'
    if (data/'manifest.csv').read_bytes()!=fixed.read_bytes():
        raise ValueError('Evaluation data uses a different manifest')
    manifest={r['id']:r for r in load_rows(fixed)}
    names=[f'test_{m}' for m in MAIN]+['test_n2n_three_crops']
    if (ROOT/'results/test_n2n_full/summary.json').exists():
        names.append('test_n2n_full')
    names+=['ablation_pd1','ablation_pd2','ablation_pd5','ablation_stride4','ablation_stride8']
    checked={}
    for name in names:
        folder=ROOT/'results'/name
        largest={'psnr_db':0.,'ssim':0.}
        records=load_rows(folder/'per_crop.csv')
        for record in records:
            row=manifest[record['id']]
            if row['split'] not in ('val','test') or not row['clean']:
                raise ValueError('This check must not load training references')
            reference_path=data/row['clean']
            if record.get('clean_sha256') and hashlib.sha256(reference_path.read_bytes()).hexdigest()!=record['clean_sha256']:
                raise ValueError(f'Clean reference changed: {record["id"]}')
            with Image.open(reference_path) as im:
                reference=np.asarray(im.convert('RGB'),dtype=np.float32)/255.
            with np.load(folder/'predictions'/f'{record["id"]}.npz',allow_pickle=False) as saved:
                prediction=saved['image']
            if prediction.shape!=reference.shape or not np.isfinite(prediction).all():
                raise ValueError(f'Invalid saved prediction: {name}/{record["id"]}')
            actual=score(prediction,reference)
            for field,value in zip(('psnr_db','ssim'),actual):
                difference=abs(value-float(record[field]))
                largest[field]=max(largest[field],difference)
                if not np.isfinite(value) or difference>1e-10:
                    raise ValueError(f'Score disagreement: {name}/{record["id"]}/{field}: {difference}')
        checked[name]={'count':len(records),'maximum_absolute_difference':largest}
        print(f'PASS: {name}: {len(records)} predictions rescored.',flush=True)
    receipt={'status':'pass','scope':'recomputed PSNR/SSIM from saved predictions, not rerun inference',
             'tolerance':1e-10,'manifest_sha256':hashlib.sha256(fixed.read_bytes()).hexdigest(),
             'metric_source_sha256':hashlib.sha256((ROOT/'src/c17/metrics.py').read_bytes()).hexdigest(),
             'total_predictions':sum(item['count'] for item in checked.values()),'runs':checked}
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(f'PASS: {receipt["total_predictions"]} saved predictions match their recorded scores.')


if __name__=='__main__':
    main()
