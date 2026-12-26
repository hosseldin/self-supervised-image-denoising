"""Bind a server-reported score to one complete, frozen N2N export."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def fingerprint(state):
    payload={'signature':state['signature'],'bundles':state['bundles']}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load_official(root=ROOT):
    folder=Path(root)/'results/dnd_n2n_gpu_export'
    receipt=folder/'official_result.json'
    if not receipt.exists():
        return None
    state=json.loads((folder/'export_status.json').read_text())
    actual=json.loads(receipt.read_text())
    submitted=json.loads((folder/'submission.json').read_text())
    if str(actual.get('submission_id'))!=str(submitted.get('submission_id')):
        raise ValueError('Official score belongs to a different DND submission')
    if (state['complete_images'],state['complete_crops'])!=(50,1000):
        raise ValueError('An official N2N score requires the complete export')
    if sorted(state['bundles'])!=[f'{i:04d}.mat' for i in range(1,51)]:
        raise ValueError('Official N2N receipt has missing bundles')
    if actual.get('export_fingerprint_sha256')!=fingerprint(state):
        raise ValueError('Official N2N receipt does not identify this export')
    if not actual.get('source_url','').startswith('https://noise.visinf.tu-darmstadt.de/') or not actual.get('submission_id'):
        raise ValueError('Official N2N receipt requires the DND result source')
    if actual.get('count')!=1000 or actual.get('track')!='sRGB':
        raise ValueError('Official result has the wrong benchmark scope')
    if not all(math.isfinite(float(actual[k])) for k in ('psnr_db','ssim')):
        raise ValueError('Invalid official score')
    if not -1 <= float(actual['ssim']) <= 1:
        raise ValueError('Official SSIM is outside its expected range')
    audit=json.loads((folder/'export_verification.json').read_text())
    if audit.get('status')!='passed' or audit.get('crops')!=1000:
        raise ValueError('Official N2N report requires a completed export audit')
    if audit.get('bundle_sha256')!={k:v['sha256'] for k,v in state['bundles'].items()}:
        raise ValueError('Audit does not match the scored files')
    return actual,state
