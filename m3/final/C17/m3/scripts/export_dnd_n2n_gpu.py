"""Run independent frozen N2N models on a GPU and save official DND bundles.

Twenty distinct models share a grouped-convolution launch, not parameters or
training examples. Inputs and persistent outputs must be in a private folder.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from scipy.io import loadmat, savemat
import torch
from c17.selfsup import configure
from c17.n2n_extended import phase_views
from c17.n2n_parallel import IndependentModels, sample_patches, independent_loss, predict_independent


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def image_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()


def write_json(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    tmp.replace(path)


def save_torch(path,value):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def verify_bundle(path, expected):
    mat=loadmat(path)
    cells=mat['Idenoised']
    if cells.shape != (1,20) or cells.dtype != object or bool(mat['israw'].item()):
        raise ValueError('Invalid official sRGB bundle structure')
    if ''.join(mat['eval_version'].ravel()).strip() != '1.0':
        raise ValueError('Wrong DND evaluation version')
    actual=[]
    for x in cells.ravel():
        if x.shape!=(512,512,3) or x.dtype!=np.float32 or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
            raise ValueError('Invalid DND prediction array')
        actual.append(image_sha(x))
    if actual != expected:
        raise ValueError('MAT serialization changed prediction pixels or order')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--max-images',type=int,default=50)
    p.add_argument('--input-wait-minutes',type=int,default=120)
    a=p.parse_args()
    if not 1<=a.max_images<=50:
        p.error('--max-images must be 1..50')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for this explicitly recorded backend')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    selected=ROOT/'results/n2n_calibration/selected_config.json'
    selection=json.loads(selected.read_text())
    if (selection['recipe']['patch_size'],selection['recipe']['pd_stride'],selection['selected']['steps'],selection['selected']['ensemble'],selection['seed'])!=(64,4,3000,True,681):
        raise ValueError('Frozen SIDD recipe changed')
    for name,expected in selection['source_sha256'].items():
        if sha(ROOT/name)!=expected:
            raise ValueError('Frozen original source changed: '+name)
    source_files=[*selection['source_sha256'], 'src/c17/n2n_parallel.py','scripts/export_dnd_n2n_gpu.py']
    signature=dict(source_sha256={f:sha(ROOT/f) for f in source_files},selected_config_sha256=sha(selected),
        recipe=selection['recipe'],steps=3000,ensemble=True,seed=681,independent_models_per_batch=20,
        precision='float32; TF32 and mixed precision disabled',backend='CUDA grouped independent models',
        torch=str(torch.__version__),python=platform.python_version(),cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(0),cpu_threads=2)
    inputs,out=Path(a.inputs),Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    (out/'bundled').mkdir(exist_ok=True)
    (out/'adaptation').mkdir(exist_ok=True)
    status_path=out/'export_status.json'
    if status_path.exists():
        state=json.loads(status_path.read_text())
        if state['signature']!=signature:
            raise ValueError('Cannot mix different code, settings or GPU environments')
    else:
        state=dict(status='running',signature=signature,expected_crops=1000,expected_images=50,
            complete_crops=0,complete_images=0,bundles={},started_utc=now(),official_psnr_db=None,official_ssim=None,
            scope='Independent per-crop noisy-only adaptation; no clean references or DND score tuning; no VST.',
            timing='GPU batch compute includes training and D4 inference, excludes input/output and checkpoint writes. Batch/20 is throughput-normalized, not individual latency.')
        write_json(status_path,state)
    for i in range(1,a.max_images+1):
        name=f'{i:04d}.mat'
        target=out/'bundled'/name
        if name in state['bundles']:
            record=state['bundles'][name]
            if sha(target)!=record['sha256']:
                raise ValueError('Completed MAT changed: '+name)
            verify_bundle(target,record['prediction_sha256'])
            continue
        archive=inputs/f'noisy_{i:04d}.npz'
        receipt=inputs/f'noisy_{i:04d}.json'
        start_wait=time.monotonic()
        if not archive.exists() or not receipt.exists():
            print('WAITING for verified private input',archive.name,flush=True)
        while not archive.exists() or not receipt.exists():
            if time.monotonic()-start_wait>a.input_wait_minutes*60:
                raise TimeoutError('Missing input; completed bundles and progress are saved: '+archive.name)
            time.sleep(15)
        metadata=json.loads(receipt.read_text())
        if sha(archive)!=metadata['archive_sha256']:
            raise ValueError('Input archive checksum mismatch')
        with np.load(archive,allow_pickle=False) as z:
            noisy=z['noisy'].copy()
            embedded=json.loads(str(z['metadata']))
        if noisy.shape!=(20,512,512,3) or noisy.dtype!=np.float32:
            raise ValueError('Wrong noisy input shape or dtype')
        if not np.isfinite(noisy).all() or noisy.min()<0 or noisy.max()>1:
            raise ValueError('Invalid noisy input range')
        ids=[f'{i:04d}_{j+1:02d}' for j in range(20)]
        hashes=[image_sha(x) for x in noisy]
        if metadata['crop_ids']!=ids or embedded['crop_ids']!=ids or hashes!=metadata['noisy_sha256'] or hashes!=embedded['noisy_sha256']:
            raise ValueError('Input crop identity mismatch')
        folder=out/'adaptation'/f'{i:04d}'
        folder.mkdir(exist_ok=True)
        progress=folder/'progress.pt'
        batch_signature=dict(run=signature,input_sha256=metadata['archive_sha256'],crop_ids=ids)
        configure(681,2)
        model=IndependentModels(20).cuda()
        x=torch.from_numpy(noisy.transpose(0,3,1,2).copy()).cuda()
        views,_=phase_views(x,4)
        views=views.reshape(20,16,3,128,128)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,foreach=False)
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=1000,gamma=.5)
        step_start=0; seconds=0.; resumes=0
        if progress.exists():
            saved=torch.load(progress,map_location='cpu',weights_only=True)
            if saved['signature']!=batch_signature:
                raise ValueError('Resume signature changed')
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            torch.set_rng_state(saved['rng'])
            step_start=saved['step'];seconds=saved['seconds'];resumes=saved['resumes']+1
        torch.cuda.synchronize();start=time.perf_counter()
        for step in range(step_start,3000):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss,each=independent_loss(model,sample_patches(views,64))
            loss.backward();optimizer.step();scheduler.step()
            if (step+1)%250==0:
                torch.cuda.synchronize();seconds+=time.perf_counter()-start
                if not bool(torch.isfinite(each).all()):
                    raise ValueError('Non-finite noisy training loss')
                save_torch(progress,dict(signature=batch_signature,model=model.state_dict(),optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),step=step+1,seconds=seconds,resumes=resumes))
                write_json(folder/'progress.json',dict(image=i,step=step+1,losses=each.cpu().tolist(),seconds=seconds,updated_utc=now()))
                print(f'Image {i:02d}/50 | independent crops {ids[0]}..{ids[-1]} | {step+1}/3000 | {seconds:.1f}s',flush=True)
                torch.cuda.synchronize();start=time.perf_counter()
        torch.cuda.synchronize();start=time.perf_counter()
        prediction=predict_independent(model,x,4,True).permute(0,2,3,1).cpu().numpy().copy()
        torch.cuda.synchronize();inference=time.perf_counter()-start
        prediction_hashes=[image_sha(x) for x in prediction]
        cells=np.empty((1,20),dtype=object)
        for j in range(20):
            cells[0,j]=prediction[j]
        tmp=target.with_suffix('.tmp')
        savemat(str(tmp),dict(Idenoised=cells,israw=False,eval_version='1.0'),appendmat=False,do_compression=True)
        verify_bundle(tmp,prediction_hashes)
        tmp.replace(target)
        weights=folder/'models.pt'
        save_torch(weights,dict(signature=batch_signature,state_dicts=[model.single_state(j) for j in range(20)],steps=3000))
        check=torch.load(weights,map_location='cpu',weights_only=True)
        if len(check['state_dicts'])!=20 or check['signature']!=batch_signature:
            raise ValueError('Persistent weights readback failed')
        record=dict(image=i,crop_ids=ids,sha256=sha(target),bytes=target.stat().st_size,prediction_sha256=prediction_hashes,
            input_archive_sha256=metadata['archive_sha256'],input_source_sha256=metadata['source_sha256'],input_info_sha256=metadata['info_sha256'],
            noisy_sha256=hashes,weights_sha256=sha(weights),adaptation_batch_seconds=seconds,inference_batch_seconds=inference,
            throughput_seconds_per_crop=(seconds+inference)/20,resumes=resumes,completed_utc=now())
        write_json(folder/'complete.json',record)
        state['bundles'][name]=record
        state.update(complete_images=len(state['bundles']),complete_crops=20*len(state['bundles']),updated_utc=now())
        write_json(status_path,state)
        progress.unlink(missing_ok=True)
        print(f'VERIFIED AND SAVED TO DRIVE: {name} | {state["complete_crops"]}/1000 crops',flush=True)
        del model,optimizer,scheduler,x,views,prediction,cells,noisy
        torch.cuda.empty_cache()
    if len(state['bundles'])==50:
        state.update(status='export_complete_pending_official_evaluation',completed_utc=now())
        state['total_gpu_batch_compute_seconds']=sum(r['adaptation_batch_seconds']+r['inference_batch_seconds'] for r in state['bundles'].values())
        write_json(status_path,state)
        print('COMPLETE: all 50 verified bundles saved. Official DND score is still pending.',flush=True)


if __name__=='__main__':
    main()
