"""M1's predeclared pixel-shuffle experiment, using Malak's unchanged M2 U-Net.

All three conditions use 48px patches: a stride-5 view of a 256px crop is only
51 or 52 pixels wide. This avoids padding the training targets to 64 pixels.
"""
import argparse
from pathlib import Path
import sys
import time

from run_m3 import ROOT, rows, read_image, tensor, sha, write_json, environment
import csv
import numpy as np
import torch
from c17.models import N2VUNet
from c17.selfsup import configure, masked_loss, denoise_n2v, grid_mask, mask_input
from c17.metrics import score


@torch.inference_mode()
def predict(model, x, stride):
    # Every original pixel belongs to exactly one downsampled view. There is
    # no interpolation between views when we put the predictions back.
    restored=torch.empty_like(x)
    for y in range(stride):
        for z in range(stride):
            restored[...,y::stride,z::stride]=denoise_n2v(model,x[...,y::stride,z::stride],4)
    return restored


def train_condition(args, stride):
    configure(681,args.threads)
    out=ROOT/'checkpoints'/f'ablation_pd{stride}'
    if (out/'complete.json').exists():
        return out/'best.pt'
    out.mkdir(parents=True,exist_ok=False)
    records=rows(args.data)
    tr=[r for r in records if r['split']=='train']
    vr=[r for r in records if r['split']=='val']
    if any(r['clean'] for r in tr):
        raise ValueError('Clean training paths')
    training=torch.cat([tensor(read_image(Path(args.data)/r['noisy'])) for r in tr])
    validation=[]
    for i,r in enumerate(vr):
        full=tensor(read_image(Path(args.data)/r['noisy']))
        phase=(i+681)%(stride*stride)
        sub=full[...,phase//stride::stride,phase%stride::stride]
        y,z=(sub.shape[-2]-48)//2,(sub.shape[-1]-48)//2
        validation.append(sub[...,y:y+48,z:z+48])
    validation=torch.cat(validation)
    model=N2VUNet()
    optimiser=torch.optim.Adam(model.parameters(),lr=.0004)
    write_json(out/'config.json',dict(pd_stride=stride,epochs=20,patch_size=48,patches_per_crop=1,
        batch_size=16,seed=681,mask_stride=4,replacement_radius=5,adam_lr=.0004,
        train_ids=[r['id'] for r in tr],manifest_sha256=sha(Path(args.data)/'manifest.csv'),
        selection='minimum fixed noisy masked validation MSE; no clean references',
        source_sha256={str(Path(__file__).relative_to(ROOT)):sha(__file__),
                       'src/c17/models.py':sha(ROOT/'src/c17/models.py'),
                       'src/c17/selfsup.py':sha(ROOT/'src/c17/selfsup.py')}))
    write_json(out/'environment.json',environment(args))
    history=[]
    best=float('inf')
    started=time.perf_counter()
    for epoch in range(20):
        model.train()
        order=torch.randperm(len(training))
        total=0.
        for start in range(0,len(order),16):
            batch=[]
            for index in order[start:start+16]:
                a,b=torch.randint(stride,(2,)).tolist()
                view=training[index,:,a::stride,b::stride]
                y=int(torch.randint(view.shape[-2]-48+1,(1,)))
                z=int(torch.randint(view.shape[-1]-48+1,(1,)))
                patch=view[:,y:y+48,z:z+48]
                patch=torch.rot90(patch,int(torch.randint(4,(1,))),(-2,-1))
                if bool(torch.randint(2,(1,))):
                    patch=patch.flip(-1)
                batch.append(patch)
            batch=torch.stack(batch)
            optimiser.zero_grad(set_to_none=True)
            loss=masked_loss(model,batch,torch.randint(16,(len(batch),)))
            loss.backward()
            optimiser.step()
            total+=float(loss.detach())*len(batch)
        model.eval()
        value=0.
        with torch.inference_mode():
            for start in range(0,len(validation),16):
                batch=validation[start:start+16]
                value+=float(masked_loss(model,batch,(torch.arange(start,start+len(batch))+681)%16))*len(batch)
        item=dict(epoch=epoch+1,train_masked_mse=total/len(training),val_masked_mse=value/len(validation),elapsed_seconds=time.perf_counter()-started)
        history.append(item)
        write_json(out/'history.json',history)
        if item['val_masked_mse']<best:
            best=item['val_masked_mse']
            torch.save(dict(state_dict=model.state_dict(),epoch=epoch+1,seed=681,pd_stride=stride),out/'best.pt')
        print(f'PD{stride}: {item}',flush=True)
    write_json(out/'complete.json',dict(status='complete',best_sha256=sha(out/'best.pt')))
    return out/'best.pt'


def evaluate_condition(args, stride, checkpoint=None):
    configure(681,args.threads)
    control=stride==0
    name='test_neighbor_mean' if control else f'ablation_pd{stride}'
    out=ROOT/'results'/name
    if (out/'protocol.json').exists():
        if __import__('json').loads((out/'protocol.json').read_text())['status']=='complete':
            return
        raise RuntimeError(f'Inspect incomplete run {out}')
    out.mkdir(parents=True,exist_ok=False)
    (out/'predictions').mkdir()
    split='test' if control else 'val'
    selected=[r for r in rows(args.data) if r['split']==split]
    if not control:
        selected=selected[::10]
        model=N2VUNet()
        cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(cp['state_dict'])
        model.eval()
    else:
        model=torch.nn.Identity()
    protocol=dict(status='running',method='neighbor_mean' if control else f'n2v_pd{stride}',split=split,
                  ids=[r['id'] for r in selected],count=len(selected),pd_stride=stride,
                  environment=environment(args),manifest_sha256=sha(Path(args.data)/'manifest.csv'),
                  selection='predeclared all test crops or every tenth validation crop',
                  source_sha256=sha(__file__))
    if checkpoint:
        protocol.update(checkpoint_sha256=sha(checkpoint),checkpoint_epoch=cp['epoch'])
    write_json(out/'protocol.json',protocol)
    measured=[]
    for i,r in enumerate(selected):
        noisy=read_image(Path(args.data)/r['noisy'])
        x=tensor(noisy)
        t=time.perf_counter()
        restored=denoise_n2v(model,x,4) if control else predict(model,x,stride)
        restored=restored[0].permute(1,2,0).numpy()
        elapsed=time.perf_counter()-t
        p,s=score(restored,read_image(Path(args.data)/r['clean']))
        measured.append(dict(id=r['id'],scene=r['scene'],psnr_db=p,ssim=s,seconds=elapsed))
        with (out/'per_crop.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(measured[0]))
            writer.writeheader();writer.writerows(measured)
        np.savez_compressed(out/'predictions'/f"{r['id']}.npz",image=restored)
        if i%10==0 or i+1==len(selected):
            print(f'{name} {i+1}/{len(selected)}',flush=True)
    write_json(out/'summary.json',dict(method=protocol['method'],split=split,count=len(measured),
        psnr_db=float(np.mean([r['psnr_db'] for r in measured])),ssim=float(np.mean([r['ssim'] for r in measured])),
        median_seconds=float(np.median([r['seconds'] for r in measured]))))
    protocol['status']='complete'
    write_json(out/'protocol.json',protocol)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--wait-for-sidd',action='store_true')
    args=p.parse_args()
    while args.wait_for_sidd and not (ROOT/'results/SIDD_COMPLETE.json').exists():
        time.sleep(10)
    evaluate_condition(args,0)
    for stride in (1,2,5):
        checkpoint=train_condition(args,stride)
        evaluate_condition(args,stride,checkpoint)
    write_json(ROOT/'results/ABLATIONS_COMPLETE.json',dict(status='complete'))
