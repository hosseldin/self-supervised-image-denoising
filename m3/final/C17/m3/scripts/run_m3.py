"""Train, evaluate and retain evidence for M3. Never overwrites an M1/M2 run."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
from PIL import Image
import torch
from c17.models import N2VUNet
from c17.selfsup import configure, masked_loss, denoise_n2v, make_n2n, downsample_pair, n2n_loss
from c17.metrics import score


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def rows(data):
    with (Path(data)/'manifest.csv').open(encoding='utf-8') as f:
        result = list(csv.DictReader(f))
    with (ROOT/'results/verification/manifest.csv').open(encoding='utf-8') as f:
        if result != list(csv.DictReader(f)):
            raise ValueError('The data does not match the preserved M1/M2 manifest')
    return result


def read_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.float32)/255.


def tensor(image):
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)


def source_hashes():
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in
            [Path(__file__), *sorted((ROOT/'src/c17').glob('*.py'))]}


def environment(args):
    return dict(python=platform.python_version(), platform=platform.platform(),
                torch=torch.__version__, device='cpu', threads=args.threads,
                versions={p:importlib.metadata.version(p) for p in
                          ['numpy','scipy','scikit-image','pillow','matplotlib','bm3d','bm4d']})


def train(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    all_rows = rows(args.data)
    training = [r for r in all_rows if r['split']=='train']
    validation = [r for r in all_rows if r['split']=='val']
    if any(r['clean'] for r in training):
        raise ValueError('Clean training paths are forbidden')
    # Only noisy paths enter these tensors; validation GT is not read.
    x = torch.cat([tensor(read_image(Path(args.data)/r['noisy'])) for r in training])
    v = torch.cat([tensor(read_image(Path(args.data)/r['noisy'])) for r in validation])[:, :, 96:160, 96:160].contiguous()
    model = N2VUNet()
    opt = torch.optim.Adam(model.parameters(), lr=4e-4)
    config = dict(seed=args.seed, epochs=args.epochs, batch_size=16, patches_per_crop=2,
                  patch_size=64, lr=.0004, replacement_radius=5, mask_stride=4,
                  architecture='unchanged Malak M2 N2VUNet base32',
                  parameters=sum(p.numel() for p in model.parameters()),
                  selection='minimum masked MSE on fixed noisy centre patches of all 120 validation crops',
                  selection_clean_images_read=False, test_images_read=False,
                  train_ids=[r['id'] for r in training],
                  manifest_sha256=sha(Path(args.data)/'manifest.csv'), source_sha256=source_hashes())
    write_json(out/'config.json', config)
    write_json(out/'environment.json', environment(args))
    write_json(out/'input_sha256.json', {r['noisy']:sha(Path(args.data)/r['noisy']) for r in training+validation})
    best, history, start_time = float('inf'), [], time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(x)*2) % len(x)
        train_total = 0.
        for start in range(0,len(order),16):
            patches = []
            for index in order[start:start+16]:
                y, z = torch.randint(193,(2,)).tolist()
                patch = x[index,:,y:y+64,z:z+64]
                patch = torch.rot90(patch, int(torch.randint(4,(1,))), (-2,-1))
                if bool(torch.randint(2,(1,))):
                    patch = patch.flip(-1)
                patches.append(patch)
            batch = torch.stack(patches)
            opt.zero_grad(set_to_none=True)
            loss = masked_loss(model,batch,torch.randint(16,(len(batch),)))
            loss.backward()
            opt.step()
            train_total += float(loss.detach())*len(batch)
        model.eval()
        val_total = 0.
        with torch.inference_mode():
            for start in range(0,len(v),16):
                batch = v[start:start+16]
                phases = (torch.arange(start,start+len(batch))+args.seed)%16
                val_total += float(masked_loss(model,batch,phases))*len(batch)
        item = dict(epoch=epoch+1, train_masked_mse=train_total/len(order),
                    val_masked_mse=val_total/len(v), elapsed_seconds=time.perf_counter()-start_time)
        history.append(item)
        write_json(out/'history.json', history)
        checkpoint = dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                          rng_state=torch.get_rng_state(), epoch=epoch+1, seed=args.seed,
                          val_masked_mse=item['val_masked_mse'], architecture='N2VUNet', mask_stride=4)
        torch.save(checkpoint, out/'last.pt')
        if item['val_masked_mse'] < best:
            best = item['val_masked_mse']
            torch.save(checkpoint, out/'best.pt')
        print(json.dumps(item), flush=True)
    write_json(out/'complete.json', dict(status='complete', epochs=args.epochs,
               seconds=time.perf_counter()-start_time, best_sha256=sha(out/'best.pt')))


def evaluate(args):
    all_rows = [r for r in rows(args.data) if r['split']==args.split]
    if args.indices:
        selected = [all_rows[int(i)] for i in args.indices.split(',')]
    else:
        selected = all_rows
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out/'predictions').mkdir()
    method = args.method
    metadata = dict(status='running', method=method, split=args.split,
                    scope='full_split' if len(selected)==len(all_rows) else 'specified_subset',
                    ids=[r['id'] for r in selected], count=len(selected), seed=args.seed,
                    environment=environment(args), source_sha256=source_hashes(),
                    scoring='RGB float64 clipped [0,1], border 4, Gaussian SSIM window11 sigma1.5 population covariance',
                    manifest_sha256=sha(Path(args.data)/'manifest.csv'),
                    timing='denoising call including conversion/clipping; N2N includes 3000 update adaptation; excludes images/metrics/disk I/O')
    if method=='n2v':
        cp = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        model = N2VUNet()
        model.load_state_dict(cp['state_dict'])
        model.eval()
        metadata.update(checkpoint_sha256=sha(args.checkpoint), checkpoint_epoch=cp['epoch'], inference_stride=args.stride)
        # Warm up without examining ground truth.
        denoise_n2v(model,tensor(read_image(Path(args.data)/selected[0]['noisy'])),args.stride)
    elif method in ('bm3d','nlm','noisy'):
        from c17.baselines import denoise
        metadata['filter_settings'] = dict(bm3d_sigma_psd=.20,nlm_h=.08,nlm_patch_size=7,nlm_patch_distance=11)
    write_json(out/'protocol.json', metadata)
    measured = []
    for index,r in enumerate(selected):
        noisy = read_image(Path(args.data)/r['noisy'])
        x = tensor(noisy)
        if method=='n2n':
            configure(args.seed,args.threads)
            model = make_n2n()
            opt = torch.optim.Adam(model.parameters(),lr=.001)
            scheduler = torch.optim.lr_scheduler.StepLR(opt,step_size=1000,gamma=.5)
            a,b = downsample_pair(x)
        start = time.perf_counter()
        if method=='n2v':
            prediction = denoise_n2v(model,x,args.stride)[0].permute(1,2,0).numpy()
        elif method=='n2n':
            for step in range(3000):
                opt.zero_grad(set_to_none=True)
                loss = n2n_loss(model,x,a,b)
                loss.backward()
                opt.step()
                scheduler.step()
                if (step+1)%1000==0:
                    print(f'N2N {index+1}/{len(selected)} step {step+1}/3000 loss {float(loss.detach()):.6f}',flush=True)
            with torch.inference_mode():
                prediction = (x-model(x)).clamp(0,1)[0].permute(1,2,0).numpy()
        else:
            prediction = denoise(noisy,method)
        elapsed = time.perf_counter()-start
        # GT enters only after inference/adaptation has finished.
        clean = read_image(Path(args.data)/r['clean'])
        p,s = score(prediction,clean)
        if not np.isfinite([p,s,elapsed]).all():
            raise ValueError('Non-finite measurement')
        measured.append(dict(id=r['id'],scene=r['scene'],psnr_db=p,ssim=s,seconds=elapsed,
                             noisy_sha256=sha(Path(args.data)/r['noisy']),clean_sha256=sha(Path(args.data)/r['clean'])))
        with (out/'per_crop.csv').open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=list(measured[0]))
            writer.writeheader()
            writer.writerows(measured)
        np.savez_compressed(out/'predictions'/f"{r['id']}.npz",image=prediction)
        if method=='n2n':
            torch.save(dict(state_dict=model.state_dict(),seed=args.seed,steps=3000,crop_id=r['id']),out/f"{r['id']}.pt")
        if index%10==0 or index+1==len(selected):
            print(f'{method} {args.split} {index+1}/{len(selected)} PSNR {p:.3f}',flush=True)
    summary = dict(method=method,split=args.split,count=len(measured),scope=metadata['scope'],
                   psnr_db=float(np.mean([r['psnr_db'] for r in measured])),
                   ssim=float(np.mean([r['ssim'] for r in measured])),
                   median_seconds=float(np.median([r['seconds'] for r in measured])))
    write_json(out/'summary.json',summary)
    metadata['status']='complete'
    write_json(out/'protocol.json',metadata)
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['train','evaluate'])
    p.add_argument('--data',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=681)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--method',choices=['noisy','bm3d','nlm','n2v','n2n'],default='n2v')
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--indices',default='')
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--checkpoint')
    args=p.parse_args()
    configure(args.seed,args.threads)
    if args.command=='train':
        train(args)
    else:
        evaluate(args)


if __name__=='__main__':
    main()
