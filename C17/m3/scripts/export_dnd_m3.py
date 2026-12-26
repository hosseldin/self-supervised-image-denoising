"""Export the frozen M3 U-Net in the official DND sRGB submission schema.

Writes one compressed MAT per source image, avoiding a second 3 GB crop copy.
The dataset's hidden ground truth is never requested or estimated here.
"""
import argparse
import json
from pathlib import Path
import time
from run_m3 import ROOT, sha, write_json, tensor, environment
import h5py
import numpy as np
from scipy.io import loadmat, savemat
import torch
from c17.models import N2VUNet
from c17.selfsup import configure, denoise_n2v
from c17.inference_cpu import prepare, denoise as denoise_fast


def validate_bundle(path):
    data=loadmat(path)
    cells=data['Idenoised']
    if cells.shape!=(1,20) or bool(data['israw'].item()):
        raise ValueError(f'Invalid DND cell dimensions/track: {path}')
    if str(data['eval_version'].item())!='1.0':
        raise ValueError('Wrong DND evaluation version')
    for prediction in cells.ravel():
        if prediction.shape!=(512,512,3) or prediction.dtype!=np.float32:
            raise ValueError('Expected float32 512x512 RGB predictions')
        if not np.isfinite(prediction).all() or prediction.min()<0 or prediction.max()>1:
            raise ValueError('Invalid prediction range')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--checkpoint',default=str(ROOT/'checkpoints/n2v_m3_seed681/best.pt'))
    p.add_argument('--output',default=str(ROOT/'results/dnd_export'))
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--backend',choices=['torch_cpu','openvino_gpu'],default='torch_cpu')
    p.add_argument('--wait-for-ablations',action='store_true')
    args=p.parse_args()
    while args.wait_for_ablations and not (ROOT/'results/ABLATIONS_COMPLETE.json').exists():
        time.sleep(10)
    configure(681,args.threads)
    checkpoint=Path(args.checkpoint)
    data=Path(args.data)
    out=Path(args.output)
    signature=dict(checkpoint_sha256=sha(checkpoint),info_sha256=sha(data/'info.mat'),
                   model='Malak M2 U-Net retrained in M3; corrected masking',mask_stride=4,
                   inference_sha256=sha(ROOT/'src/c17/inference_cpu.py'),backend=args.backend)
    if args.backend=='openvino_gpu':
        signature['gpu_backend_sha256']=sha(ROOT/'src/c17/inference_openvino.py')
    state_path=out/'export_status.json'
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['signature']!=signature:
            raise ValueError('Cannot resume with different checkpoint/dataset/protocol')
    else:
        out.mkdir(parents=True,exist_ok=False)
        state=dict(signature=signature,status='running',complete_images=0,complete_crops=0,
                   official_psnr_db=None,official_ssim=None,environment=environment(args),
                   source_sha256=sha(__file__),bundles={},
                   schema='Idenoised:1x20 cell array of float32 512x512x3; israw:false; eval_version:1.0',
                   format_reference='https://github.com/wooseoklee4/AP-BSN/blob/master/src/util/dnd_submission/bundle_submissions.py',
                   inference_scope='Each official crop processed independently; no test-time training or ground truth')
        write_json(state_path,state)
    (out/'bundled').mkdir(exist_ok=True)
    cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=N2VUNet()
    model.load_state_dict(cp['state_dict'])
    model.eval()
    fast_model=prepare(model)
    if args.backend=='openvino_gpu':
        from c17.inference_openvino import IntelGPUForward
        fast_model=IntelGPUForward(fast_model)
        state['backend_details']=fast_model.metadata
    # Verify the actual checkpoint, not only a randomly initialized test model.
    # This deterministic probe contains no reference image or scoring feedback.
    probe=torch.rand(1,3,512,512) if args.backend=='openvino_gpu' else torch.rand(1,3,65,73)
    reference=denoise_n2v(model,probe,4)
    accelerated=denoise_fast(fast_model,probe,4)
    torch.testing.assert_close(accelerated,reference,atol=3e-6,rtol=1e-5)
    state['inference_equivalence']=dict(max_absolute_difference=float((reference-accelerated).abs().max()),
        probe_shape=list(probe.shape),atol=3e-6,rtol=1e-5,
        changes='eval BatchNorm folding; channels-last memory; separable box averages; optional FP32 OpenVINO forward; same checkpoint and mask phases')
    write_json(state_path,state)
    del model
    timings=[]
    with h5py.File(data/'info.mat','r') as info:
        refs=np.asarray(info['info']['boundingboxes']).reshape(-1)
        if len(refs)!=50:
            raise ValueError('Expected50 DND source images')
        for i,ref in enumerate(refs):
            name=f'{i+1:04d}.mat'
            target=out/'bundled'/name
            if name in state['bundles']:
                if not target.exists() or sha(target)!=state['bundles'][name]['sha256']:
                    raise ValueError(f'Completed bundle changed: {name}')
                timings.extend(state['bundles'][name]['seconds_per_crop'])
                continue
            boxes=np.asarray(info[ref]).T
            if boxes.shape!=(20,4):
                raise ValueError('Expected20 bounding boxes')
            cells=np.empty((1,20),dtype=object)
            crop_times=[]
            image_path=data/'images_srgb'/name
            with h5py.File(image_path,'r') as image:
                source=image['InoisySRGB']
                for j,box in enumerate(boxes):
                    y1,x1,y2,x2=map(int,box)
                    if not (1<=y1<y2<=source.shape[2] and 1<=x1<x2<=source.shape[1]):
                        raise ValueError('DND crop bounds invalid')
                    # HDF5 stores MATLAB dimensions in reverse order. Read only
                    # the specified crop, rather than a full-resolution image.
                    noisy=np.asarray(source[:,x1-1:x2,y1-1:y2],dtype=np.float32).transpose(2,1,0).copy()
                    if noisy.shape!=(512,512,3) or not np.isfinite(noisy).all():
                        raise ValueError('DND crop dimensions/values invalid')
                    x=tensor(noisy)
                    start=time.perf_counter()
                    prediction=denoise_fast(fast_model,x,4)[0].permute(1,2,0).numpy().astype(np.float32)
                    crop_times.append(time.perf_counter()-start)
                    cells[0,j]=prediction
                    if j in (0,9,19):
                        print(f'DND image{i+1}/50 crop{j+1}/20',flush=True)
            temporary=target.with_suffix('.tmp')
            savemat(str(temporary),dict(Idenoised=cells,israw=False,eval_version='1.0'),appendmat=False,do_compression=True)
            validate_bundle(temporary)
            temporary.replace(target)
            state['bundles'][name]=dict(sha256=sha(target),input_sha256=sha(image_path),seconds_per_crop=crop_times)
            timings.extend(crop_times)
            state.update(complete_images=len(state['bundles']),complete_crops=20*len(state['bundles']))
            write_json(state_path,state)
            print(f'SAVED {name}: {state["complete_crops"]}/1000 crops',flush=True)
    state.update(status='export_complete_pending_official_evaluation',median_seconds=float(np.median(timings)),
                 total_inference_seconds=float(np.sum(timings)))
    write_json(state_path,state)
    print('COMPLETE:50 validated MAT files. Official score remains pending until the server returns it.',flush=True)


if __name__=='__main__':
    main()
