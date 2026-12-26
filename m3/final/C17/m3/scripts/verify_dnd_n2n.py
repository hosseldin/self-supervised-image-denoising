"""Audit every saved N2N DND bundle and independent model before submission.

This checks exported evidence. DND PSNR/SSIM can only come from the official
server, because the clean references are not supplied with the benchmark.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from c17.selfsup import make_n2n
from export_dnd_n2n_gpu import sha, verify_bundle, now


def audit(folder, require_complete=True, max_images=None):
    folder=Path(folder)
    state=json.loads((folder/'export_status.json').read_text())
    signature=state['signature']
    selection=ROOT/'results/n2n_calibration/selected_config.json'
    assert sha(selection)==signature['selected_config_sha256'], 'Selected recipe changed'
    for name,digest in signature['source_sha256'].items():
        assert sha(ROOT/name)==digest, 'Source differs: '+name
    assert (signature['recipe']['patch_size'],signature['recipe']['pd_stride'],signature['steps'],signature['ensemble'],signature['seed'])==(64,4,3000,True,681)
    assert signature['independent_models_per_batch']==20
    assert signature['precision']=='float32; TF32 and mixed precision disabled'
    names=sorted(state['bundles'])
    if max_images is not None:
        if require_complete or not 1 <= max_images <= 50:
            raise ValueError('An image limit is only valid for a partial audit')
        names=names[:max_images]
    if require_complete:
        assert names==[f'{i:04d}.mat' for i in range(1,51)], 'Missing official source images'
        assert state['complete_images']==50 and state['complete_crops']==1000
        assert state['status'] in ('export_complete_pending_official_evaluation','queued_for_official_evaluation','official_evaluation_complete')
    expected_shapes={key:tuple(value.shape) for key,value in make_n2n().state_dict().items()}
    all_ids=[];sizes=0;weight_count=0;infos=set();export_hashes={}
    for name in names:
        record=state['bundles'][name]
        index=int(Path(name).stem)
        ids=[f'{index:04d}_{j:02d}' for j in range(1,21)]
        assert record['crop_ids']==ids
        assert len(record['noisy_sha256'])==len(record['prediction_sha256'])==20
        target=folder/'bundled'/name
        assert sha(target)==record['sha256'], 'MAT hash changed: '+name
        assert target.stat().st_size==record['bytes']
        verify_bundle(target,record['prediction_sha256'])
        weights=folder/'adaptation'/f'{index:04d}'/'models.pt'
        assert sha(weights)==record['weights_sha256'], 'Model weights changed: '+name
        saved=torch.load(weights,map_location='cpu',weights_only=True)
        assert saved['signature']['run']==signature
        assert saved['signature']['crop_ids']==ids
        assert saved['signature']['input_sha256']==record['input_archive_sha256']
        assert saved['steps']==3000 and len(saved['state_dicts'])==20
        for model in saved['state_dicts']:
            assert set(model)==set(expected_shapes)
            for key,value in model.items():
                assert tuple(value.shape)==expected_shapes[key]
                assert value.dtype==torch.float32 and bool(torch.isfinite(value).all())
            weight_count+=1
        all_ids.extend(ids);sizes+=target.stat().st_size;infos.add(record['input_info_sha256'])
        export_hashes[name]=record['sha256']
        assert record['adaptation_batch_seconds']>0 and record['inference_batch_seconds']>0
        print('PASS',name,flush=True)
    assert len(infos)<=1, 'Different DND info files were mixed'
    assert len(set(all_ids))==len(all_ids)
    receipt=dict(status='passed' if require_complete else 'partial_audit_passed',checked_utc=now(),
        crops=len(all_ids),images=len(names),independent_weights=weight_count,bytes=sizes,
        export_status_sha256=sha(folder/'export_status.json'),bundle_sha256=export_hashes,
        checks=['all MAT shapes/dtypes/ranges/version','all prediction pixel hashes and crop IDs','all 1000 independent weight structures and hashes' if require_complete else 'all available independent weight structures and hashes','frozen recipe and source identities','same official DND info file'],
        limitation='This is a saved-export integrity audit, not a fresh adaptation rerun and not a local PSNR/SSIM evaluation.')
    if require_complete:
        (folder/'export_verification.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',default=str(ROOT/'results/dnd_n2n_gpu_export'))
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--max-images',type=int)
    args=parser.parse_args()
    print(json.dumps(audit(args.folder,not args.partial,args.max_images),indent=2))
