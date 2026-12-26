"""Adapt the frozen M3 ZS-N2N recipe to the official DND sRGB crops.

There is no clean-image loader or metric calculation in this exporter.
Each crop gets its own model; completed MAT files are checked before resuming.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import h5py
import numpy as np
from scipy.io import loadmat, savemat
import torch
from c17.selfsup import configure, make_n2n, downsample_pair, n2n_loss
from c17.n2n_extended import phase_views, sampled_patch, predict
from run_m3 import tensor, write_json, environment
from run_n2n_extended import atomic_torch, atomic_npz, now, source_hashes
from export_dnd_m3 import validate_bundle


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def image_sha(image):
    return hashlib.sha256(np.ascontiguousarray(image, dtype='<f4').tobytes()).hexdigest()


def validate_prediction(image):
    if image.shape != (512,512,3) or image.dtype != np.float32:
        raise ValueError('DND requires float32 512x512 RGB predictions')
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('Prediction contains invalid values')


def adapt_noisy(noisy, folder, crop_id, recipe, steps, ensemble, seed, threads,
                signature_extra=None):
    """Save a resumable noisy-only run. The test can use a smaller synthetic crop."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(crop_id=crop_id, noisy_sha256=image_sha(noisy),
                     shape=list(noisy.shape), recipe=recipe, steps=steps,
                     ensemble=ensemble, seed=seed, threads=threads,
                     source_sha256=source_hashes(), extra=signature_extra or {})
    signature_path = folder/'signature.json'
    if signature_path.exists():
        if json.loads(signature_path.read_text()) != signature:
            raise ValueError('Cannot resume changed input, settings or source: '+crop_id)
    else:
        write_json(signature_path, signature)
    complete_path = folder/'complete.json'
    if complete_path.exists():
        record = json.loads(complete_path.read_text())
        if file_sha(folder/'model.pt') != record['model_sha256']:
            raise ValueError('Saved crop weights changed: '+crop_id)
        return record
    configure(seed, threads)
    x = tensor(noisy).contiguous(memory_format=torch.channels_last)
    views, _ = phase_views(x, recipe['pd_stride'])
    model = make_n2n().to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=.5)
    step_start = 0
    adaptation_seconds = 0.
    long_steps = []
    resumes = 0
    progress = folder/'progress.pt'
    if progress.exists():
        saved = torch.load(progress, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError('Resume checkpoint signature differs: '+crop_id)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['rng'])
        step_start = saved['step']
        adaptation_seconds = saved['adaptation_seconds']
        long_steps = saved['long_steps']
        resumes = saved['resumes']+1
    for step in range(step_start, steps):
        start = time.perf_counter()
        model.train()
        patch = sampled_patch(views, recipe['patch_size'])
        a,b = downsample_pair(patch)
        optimizer.zero_grad(set_to_none=True)
        loss = n2n_loss(model, patch, a, b)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss: '+crop_id)
        loss.backward()
        optimizer.step()
        scheduler.step()
        elapsed = time.perf_counter()-start
        adaptation_seconds += elapsed
        if elapsed > 30:
            long_steps.append(dict(step=step+1, seconds=elapsed, note='Long step; cause not inferred'))
        if (step+1)%250 == 0 or step+1 == steps:
            atomic_torch(progress, dict(signature=signature, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         rng=torch.get_rng_state(), step=step+1,
                         adaptation_seconds=adaptation_seconds, long_steps=long_steps, resumes=resumes))
            write_json(folder/'progress.json', dict(crop_id=crop_id, step=step+1,
                       total_steps=steps, loss=float(loss.detach()),
                       adaptation_seconds=adaptation_seconds, updated_utc=now()))
            print(json.dumps(dict(crop=crop_id, step=step+1, steps=steps,
                                  seconds=adaptation_seconds)), flush=True)
    start = time.perf_counter()
    prediction = predict(model, x, recipe['pd_stride'], ensemble)[0].permute(1,2,0).numpy().copy()
    inference_seconds = time.perf_counter()-start
    if not np.isfinite(prediction).all():
        raise ValueError('Non-finite prediction: '+crop_id)
    atomic_npz(folder/'prediction.npz', prediction)
    atomic_torch(folder/'model.pt', dict(state_dict=model.state_dict(), seed=seed,
                 steps=steps, crop_id=crop_id, recipe=recipe, ensemble=ensemble))
    record = dict(status='complete', crop_id=crop_id,
                  prediction_sha256=image_sha(prediction),
                  model_sha256=file_sha(folder/'model.pt'),
                  adaptation_seconds=adaptation_seconds, inference_seconds=inference_seconds,
                  seconds=adaptation_seconds+inference_seconds,
                  long_steps=long_steps, resumes=resumes, completed_utc=now())
    write_json(complete_path, record)
    progress.unlink(missing_ok=True)
    return record


def read_crop(source, box):
    if np.asarray(box).shape != (4,) or not np.isfinite(box).all():
        raise ValueError('Invalid DND box')
    y1,x1,y2,x2 = map(int, box)
    if not np.array_equal(np.asarray(box), [y1,x1,y2,x2]):
        raise ValueError('DND box must contain integer coordinates')
    if not (1 <= y1 < y2 <= source.shape[2] and 1 <= x1 < x2 <= source.shape[1]):
        raise ValueError('DND crop bounds invalid')
    # MATLAB coordinates include the last pixel and start at one. HDF5 axes
    # are reversed; slicing only the crop avoids loading each full image.
    noisy = np.asarray(source[:,x1-1:x2,y1-1:y2], dtype=np.float32).transpose(2,1,0).copy()
    if noisy.shape != (512,512,3) or not np.isfinite(noisy).all():
        raise ValueError('Invalid DND noisy crop')
    if noisy.min() < 0 or noisy.max() > 1:
        raise ValueError('DND sRGB input is outside [0,1]')
    return noisy


def verify_saved_bundle(target, record):
    if file_sha(target) != record['sha256']:
        raise ValueError('Completed MAT changed: '+str(target))
    validate_bundle(target)
    cells = loadmat(target)['Idenoised']
    for j, image in enumerate(cells.ravel()):
        if image_sha(image) != record['crops'][j]['prediction_sha256']:
            raise ValueError('Crop identity differs in completed MAT')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', default=str(ROOT/'results/dnd_n2n_export'))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-new-crops', type=int, default=None,
                        help='Optional work limit; resume with the same output later')
    args = parser.parse_args()
    if args.max_new_crops is not None and args.max_new_crops < 1:
        parser.error('--max-new-crops must be positive')
    selection_path = ROOT/'results/n2n_calibration/selected_config.json'
    selection = json.loads(selection_path.read_text())
    if selection['source_sha256'] != source_hashes():
        raise ValueError('The original calibrated N2N source changed')
    if args.threads != selection['threads']:
        raise ValueError('Use the frozen CPU thread setting')
    recipe, winner, seed = selection['recipe'], selection['selected'], selection['seed']
    if (recipe['patch_size'], recipe['pd_stride'], winner['steps'], winner['ensemble'], seed) != (64,4,3000,True,681):
        raise ValueError('Unexpected frozen configuration')
    data, out = Path(args.data), Path(args.output)
    extra = {'exporter_sha256': file_sha(__file__),
             'selected_config_sha256': file_sha(selection_path),
             'info_sha256': file_sha(data/'info.mat'),
             'bundle_validator_sha256': file_sha(ROOT/'scripts/export_dnd_m3.py')}
    signature = dict(**extra, recipe=recipe, steps=winner['steps'], ensemble=winner['ensemble'],
                     seed=seed, threads=args.threads, source_sha256=source_hashes())
    state_path = out/'export_status.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state['signature'] != signature:
            raise ValueError('Cannot mix DND exports with different settings or sources')
    else:
        out.mkdir(parents=True, exist_ok=False)
        state = dict(status='running', method='ZS-N2N', signature=signature,
                     complete_images=0, complete_crops=0, adapted_crops=0,
                     expected_images=50, expected_crops=1000,
                     official_psnr_db=None, official_ssim=None,
                     environment=environment(args), started_utc=now(), bundles={},
                     timing='Noisy-only adaptation plus selected D4 inference. Excludes I/O, progress checkpoints and MAT writes; long steps retained.',
                     scope='All official sRGB crops independently; seed reset per crop; no clean references, no DND score-based tuning; no VST.',
                     schema='Idenoised:1x20 cell of float32 512x512x3; israw:false; eval_version:1.0')
        write_json(state_path, state)
    (out/'bundled').mkdir(exist_ok=True)
    new_crops = 0
    timings = []
    with h5py.File(data/'info.mat', 'r') as info:
        refs = np.asarray(info['info']['boundingboxes']).reshape(-1)
        if len(refs) != 50:
            raise ValueError('DND must have 50 source images')
        for i, ref in enumerate(refs):
            name = f'{i+1:04d}.mat'
            target = out/'bundled'/name
            source_path = data/'images_srgb'/name
            source_digest = file_sha(source_path)
            if name in state['bundles']:
                bundle = state['bundles'][name]
                if bundle['input_sha256'] != source_digest:
                    raise ValueError('DND input changed: '+name)
                verify_saved_bundle(target, bundle)
                timings.extend(r['seconds'] for r in bundle['crops'])
                continue
            boxes = np.asarray(info[ref]).T
            if boxes.shape != (20,4):
                raise ValueError('DND must provide 20 boxes per source')
            if shutil.disk_usage(out).free < 250*1024*1024:
                raise OSError('Less than 250 MiB free. Progress is saved; free space before resuming.')
            cells = np.empty((1,20), dtype=object)
            crop_records = []
            with h5py.File(source_path, 'r') as image:
                for j, box in enumerate(boxes):
                    crop_id = f'{i+1:04d}_{j+1:02d}'
                    folder = out/'adaptation'/crop_id
                    was_complete = (folder/'complete.json').exists()
                    if not was_complete and args.max_new_crops is not None and new_crops >= args.max_new_crops:
                        print('WORK LIMIT REACHED: progress saved; resume with the same output.', flush=True)
                        return
                    noisy = read_crop(image['InoisySRGB'], box)
                    record = adapt_noisy(noisy, folder, crop_id, recipe, winner['steps'],
                                         winner['ensemble'], seed, args.threads,
                                         dict(**extra, input_sha256=source_digest))
                    with np.load(folder/'prediction.npz', allow_pickle=False) as z:
                        prediction = z['image'].copy()
                    validate_prediction(prediction)
                    if image_sha(prediction) != record['prediction_sha256']:
                        raise ValueError('Temporary crop prediction changed: '+crop_id)
                    cells[0,j] = prediction
                    crop_records.append(record)
                    new_crops += int(not was_complete)
                    state.update(adapted_crops=i*20+j+1, active_crop=crop_id, updated_utc=now())
                    write_json(state_path, state)
                    print(f"DND N2N {i*20+j+1}/1000: {crop_id} {record['seconds']:.2f} seconds", flush=True)
            temporary = target.with_suffix('.tmp')
            savemat(str(temporary), dict(Idenoised=cells, israw=False, eval_version='1.0'),
                    appendmat=False, do_compression=True)
            validate_bundle(temporary)
            bundle = dict(sha256=file_sha(temporary), input_sha256=source_digest,
                          bytes=temporary.stat().st_size, crops=crop_records)
            verify_saved_bundle(temporary, bundle)
            temporary.replace(target)
            state['bundles'][name] = bundle
            timings.extend(r['seconds'] for r in crop_records)
            state.update(complete_images=len(state['bundles']), complete_crops=20*len(state['bundles']),
                         median_seconds=float(np.median(timings)), updated_utc=now())
            write_json(state_path, state)
            # These are temporary duplicate predictions. Permanent weights,
            # hashes, timings and the verified MAT bundle remain available.
            for record in crop_records:
                (out/'adaptation'/record['crop_id']/'prediction.npz').unlink()
            print(f'SAVED {name}: {state["complete_crops"]}/1000 in verified MAT bundles', flush=True)
    state.update(status='export_complete_pending_official_evaluation', completed_utc=now(),
                 median_seconds=float(np.median(timings)), total_adaptation_and_inference_seconds=float(np.sum(timings)))
    write_json(state_path, state)
    print('COMPLETE: 50 validated N2N MAT bundles. Official DND scores remain pending.', flush=True)


if __name__ == '__main__':
    # Keep only this active computation awake. Closing the process releases
    # the request; this does not change Windows power settings or stop a
    # deliberate manual sleep.
    kernel = None
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if kernel is not None:
            kernel.SetThreadExecutionState(0x80000000)
