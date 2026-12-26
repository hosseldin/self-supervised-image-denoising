"""Resumeable validation calibration and full-test ZS-N2N evaluation.

Choose settings on the declared validation subset, freeze them, then evaluate
all test crops. The old three-crop run is never overwritten.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch
from c17.selfsup import configure, make_n2n, downsample_pair, n2n_loss
from c17.n2n_extended import phase_views, sampled_patch, predict
from run_m3 import rows, read_image, tensor, sha, write_json, environment
from c17.metrics import score

PLAN = ROOT/'docs/N2N_EXTENSION_PLAN.json'
CAL = ROOT/'results/n2n_calibration'


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_torch(path, obj):
    temp=path.with_suffix('.tmp')
    torch.save(obj,temp)
    temp.replace(path)


def atomic_npz(path, prediction):
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream, image=prediction)
    path.with_suffix('.tmp').replace(path)


def source_hashes():
    names=['scripts/run_n2n_extended.py','scripts/run_m3.py','src/c17/n2n_extended.py','src/c17/selfsup.py','src/c17/metrics.py']
    return {name:sha(ROOT/name) for name in names}


def adapt_crop(row, args, folder, recipe, steps, checkpoints, modes):
    folder.mkdir(parents=True, exist_ok=True)
    signature=dict(crop_id=row['id'],noisy_sha256=sha(Path(args.data)/row['noisy']),
                   recipe=recipe,steps=steps,checkpoints=checkpoints,modes=modes,
                   seed=args.seed,threads=args.threads,source_sha256=source_hashes())
    signature_path=folder/'signature.json'
    if signature_path.exists():
        if json.loads(signature_path.read_text())!=signature:
            raise ValueError(f'Cannot resume incompatible crop: {folder}')
    else:
        write_json(signature_path,signature)
    if (folder/'complete.json').exists():
        saved=json.loads((folder/'complete.json').read_text())
        for item in saved['candidates']:
            if sha(folder/item['prediction_file'])!=item['prediction_sha256']:
                raise ValueError('A completed prediction changed')
        return saved
    configure(args.seed,args.threads)
    x=tensor(read_image(Path(args.data)/row['noisy'])).contiguous(memory_format=torch.channels_last)
    views,_=phase_views(x,recipe['pd_stride'])
    model=make_n2n().to(memory_format=torch.channels_last)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=1000,gamma=.5)
    start_step=0; adaptation_seconds=0.; gaps=[]; candidates=[]; resumes=0
    progress=folder/'progress.pt'
    if progress.exists():
        saved=torch.load(progress,map_location='cpu',weights_only=True)
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);torch.set_rng_state(saved['rng'])
        start_step=saved['step'];adaptation_seconds=saved['adaptation_seconds']
        gaps=saved['gaps'];candidates=saved['candidates'];resumes=saved['resumes']+1
    original_pair=downsample_pair(views) if not recipe['patch_size'] else None
    for step in range(start_step,steps):
        start=time.perf_counter()
        model.train()
        patch=sampled_patch(views,recipe['patch_size'])
        a,b=original_pair if original_pair is not None else downsample_pair(patch)
        opt.zero_grad(set_to_none=True)
        loss=n2n_loss(model,patch,a,b)
        if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
        loss.backward();opt.step();scheduler.step()
        elapsed=time.perf_counter()-start;adaptation_seconds+=elapsed
        if elapsed>30:
            gaps.append({'step':step+1,'seconds':elapsed,'note':'Long step; cause not inferred'})
        if step+1 in checkpoints:
            for ensemble in modes:
                start=time.perf_counter()
                pred=predict(model,x,recipe['pd_stride'],ensemble)[0].permute(1,2,0).numpy().copy()
                inference_seconds=time.perf_counter()-start
                name=f'step{step+1}_'+('ensemble' if ensemble else 'single')+'.npz'
                atomic_npz(folder/name,pred)
                candidates.append(dict(steps=step+1,ensemble=ensemble,prediction_file=name,
                                       prediction_sha256=sha(folder/name),adaptation_seconds=adaptation_seconds,
                                       inference_seconds=inference_seconds,seconds=adaptation_seconds+inference_seconds))
            atomic_torch(folder/f'model_step{step+1}.pt',{'state_dict':model.state_dict(),'seed':args.seed,'steps':step+1,'crop_id':row['id'],'recipe':recipe})
        if (step+1)%250==0 or step+1==steps:
            atomic_torch(progress,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                         rng=torch.get_rng_state(),step=step+1,adaptation_seconds=adaptation_seconds,
                         gaps=gaps,candidates=candidates,resumes=resumes))
            write_json(folder/'progress.json',dict(crop_id=row['id'],recipe=recipe['name'],step=step+1,total_steps=steps,
                       loss=float(loss.detach()),adaptation_seconds=adaptation_seconds,updated_utc=now()))
            print(json.dumps(dict(crop=row['id'],recipe=recipe['name'],step=step+1,steps=steps,
                                  loss=float(loss.detach()),seconds=adaptation_seconds)),flush=True)
    # Clean references are not opened until every noisy-only candidate is ready.
    reference=read_image(Path(args.data)/row['clean'])
    for item in candidates:
        with np.load(folder/item['prediction_file'],allow_pickle=False) as z:
            prediction=z['image']
        item['psnr_db'],item['ssim']=score(prediction,reference)
    complete=dict(status='complete',crop_id=row['id'],scene=row['scene'],signature=signature,
                  clean_sha256=sha(Path(args.data)/row['clean']),candidates=candidates,
                  long_steps=gaps,resumes=resumes,completed_utc=now())
    write_json(folder/'complete.json',complete)
    # This is a disposable resume checkpoint; permanent step weights remain.
    progress.unlink(missing_ok=True)
    return complete


def calibrate(args):
    plan=json.loads(PLAN.read_text())
    validation=[r for r in rows(args.data) if r['split']=='val']
    selected=[validation[i] for i in plan['calibration_indices']]
    CAL.mkdir(exist_ok=True)
    protocol=dict(status='running',scope='validation_parameter_calibration',ids=[r['id'] for r in selected],
                  plan_sha256=sha(PLAN),source_sha256=source_hashes(),environment=environment(args),
                  threads=args.threads,seed=args.seed,started_utc=now(),clean_targets_used_for_gradients=False)
    prior=CAL/'protocol.json'
    if prior.exists():
        old=json.loads(prior.read_text())
        for key in ('ids','plan_sha256','source_sha256','threads','seed'):
            if old[key]!=protocol[key]:raise ValueError('Calibration resume protocol differs: '+key)
        protocol['started_utc']=old['started_utc']
    write_json(prior,protocol)
    results=[]
    # Interleave recipes so the first completed crop provides a useful progress check.
    for i,row in enumerate(selected):
        for recipe in plan['recipes']:
            crop=adapt_crop(row,args,CAL/recipe['name']/row['id'],recipe,max(plan['checkpoints']),plan['checkpoints'],[False,True])
            for candidate in crop['candidates']:
                results.append(dict(id=row['id'],recipe=recipe['name'],**candidate))
            write_json(CAL/'status.json',dict(status='running',completed_recipe_crops=len(results)//6,
                       total_recipe_crops=len(selected)*len(plan['recipes']),updated_utc=now()))
        print(f'CALIBRATION CROP {i+1}/{len(selected)} COMPLETE',flush=True)
    groups={}
    for r in results:
        groups.setdefault((r['recipe'],r['steps'],r['ensemble']),[]).append(r)
    summaries=[]
    for (recipe,steps,ensemble),items in groups.items():
        if [r['id'] for r in items]!=protocol['ids']:raise ValueError('Calibration IDs differ')
        summaries.append(dict(recipe=recipe,steps=steps,ensemble=ensemble,count=len(items),
                              psnr_db=float(np.mean([r['psnr_db'] for r in items])),
                              ssim=float(np.mean([r['ssim'] for r in items])),
                              median_seconds=float(np.median([r['seconds'] for r in items]))))
    write_json(CAL/'candidate_summaries.json',summaries)
    write_json(CAL/'per_crop_candidates.json',results)
    best=max(r['psnr_db'] for r in summaries)
    winner=min((r for r in summaries if r['psnr_db']>=best-.01),key=lambda r:r['median_seconds'])
    recipe=next(r for r in plan['recipes'] if r['name']==winner['recipe'])
    baseline=next(r for r in summaries if r['recipe']=='original_full' and r['steps']==3000 and not r['ensemble'])
    selection=dict(status='frozen_before_full_test',selected=winner,recipe=recipe,seed=args.seed,threads=args.threads,
                   baseline_validation=baseline,calibration_ids=protocol['ids'],plan_sha256=sha(PLAN),
                   candidate_summaries_sha256=sha(CAL/'candidate_summaries.json'),
                   per_crop_candidates_sha256=sha(CAL/'per_crop_candidates.json'),source_sha256=source_hashes(),
                   rule=plan['selection'],frozen_utc=now())
    write_json(CAL/'selected_config.json',selection)
    protocol['status']='complete';protocol['completed_utc']=now();write_json(prior,protocol)
    write_json(CAL/'status.json',dict(status='complete',selected=winner,completed_recipe_crops=48))
    print(json.dumps(selection,indent=2),flush=True)


def evaluate(args):
    selection=json.loads((CAL/'selected_config.json').read_text())
    if selection['source_sha256']!=source_hashes():raise ValueError('Sources changed after calibration')
    if args.seed!=selection['seed'] or args.threads!=selection['threads']:raise ValueError('Frozen seed/threads mismatch')
    selected=[r for r in rows(args.data) if r['split']=='test']
    out=ROOT/'results/test_n2n_full';out.mkdir(exist_ok=True);(out/'predictions').mkdir(exist_ok=True)
    winner=selection['selected'];recipe=selection['recipe']
    protocol=dict(status='running',method='n2n',split='test',scope='full_split',count=156,
                  ids=[r['id'] for r in selected],selected_config_sha256=sha(CAL/'selected_config.json'),
                  seed=args.seed,environment=environment(args),recipe=recipe,steps=winner['steps'],ensemble=winner['ensemble'],
                  source_sha256=source_hashes(),manifest_sha256=sha(Path(args.data)/'manifest.csv'),
                  timing='Measured adaptation plus selected final inference; excludes I/O, metrics and progress checkpoints. Long steps recorded without inferring cause.',
                  scoring='unchanged M1/M2 RGB PSNR and Gaussian SSIM, 4px border')
    path=out/'protocol.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['selected_config_sha256']!=protocol['selected_config_sha256']:raise ValueError('Cannot mix full-test configurations')
    write_json(path,protocol)
    measured=[]
    for i,row in enumerate(selected):
        crop=adapt_crop(row,args,out/'adaptation'/row['id'],recipe,winner['steps'],[winner['steps']],[winner['ensemble']])
        item=crop['candidates'][0]
        source=out/'adaptation'/row['id']/item['prediction_file']
        dest=out/'predictions'/f"{row['id']}.npz"
        if not dest.exists():dest.write_bytes(source.read_bytes())
        if sha(dest)!=item['prediction_sha256']:raise ValueError('Saved prediction changed')
        measured.append(dict(id=row['id'],scene=row['scene'],psnr_db=item['psnr_db'],ssim=item['ssim'],seconds=item['seconds'],
                             adaptation_seconds=item['adaptation_seconds'],inference_seconds=item['inference_seconds'],
                             noisy_sha256=crop['signature']['noisy_sha256'],clean_sha256=crop['clean_sha256'],
                             prediction_sha256=item['prediction_sha256'],long_step_count=len(crop['long_steps']),resumes=crop['resumes']))
        temporary=out/'per_crop.tmp'
        with temporary.open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(measured[0]));writer.writeheader();writer.writerows(measured)
        temporary.replace(out/'per_crop.csv')
        write_json(out/'status.json',dict(status='running',complete_crops=len(measured),expected_crops=156,updated_utc=now()))
        print(f"FULL TEST {i+1}/156: {row['id']} PSNR={item['psnr_db']:.4f} SSIM={item['ssim']:.5f}",flush=True)
    summary=dict(method='n2n',split='test',scope='full_split',count=len(measured),
                 psnr_db=float(np.mean([r['psnr_db'] for r in measured])),ssim=float(np.mean([r['ssim'] for r in measured])),
                 median_seconds=float(np.median([r['seconds'] for r in measured])))
    write_json(out/'summary.json',summary);protocol['status']='complete';write_json(path,protocol)
    write_json(out/'status.json',dict(status='complete',complete_crops=156,summary=summary,completed_utc=now()))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['calibrate','evaluate','all'])
    p.add_argument('--data',required=True);p.add_argument('--seed',type=int,default=681);p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    if args.command in ('calibrate','all'):calibrate(args)
    if args.command in ('evaluate','all'):evaluate(args)
