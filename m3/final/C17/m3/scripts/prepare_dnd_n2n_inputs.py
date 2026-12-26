"""Export exact official DND noisy crops for private remote computation.

The original DND files remain unchanged. This intermediate archive contains
no clean images. Keep it private; the public submission packages exclude it.
"""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from export_dnd_n2n import read_crop, image_sha, file_sha
from run_m3 import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--first',type=int,default=1)
    p.add_argument('--last',type=int,default=50)
    a=p.parse_args()
    if not 1 <= a.first <= a.last <= 50:
        p.error('Image indices must be in 1..50')
    data,out=Path(a.data),Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    with h5py.File(data/'info.mat','r') as info:
        refs=np.asarray(info['info']['boundingboxes']).reshape(-1)
        assert len(refs)==50
        for i in range(a.first-1,a.last):
            target=out/f'noisy_{i+1:04d}.npz'
            receipt=out/f'noisy_{i+1:04d}.json'
            if target.exists() and receipt.exists():
                record=json.loads(receipt.read_text())
                if file_sha(target)==record['archive_sha256']:
                    print('Verified existing',target.name,flush=True)
                    continue
                raise ValueError('Existing input archive changed')
            boxes=np.asarray(info[refs[i]]).T
            assert boxes.shape==(20,4)
            source=data/'images_srgb'/f'{i+1:04d}.mat'
            with h5py.File(source,'r') as f:
                images=np.stack([read_crop(f['InoisySRGB'],b) for b in boxes])
            record=dict(image=i+1,source_sha256=file_sha(source),info_sha256=file_sha(data/'info.mat'),
                        crop_ids=[f'{i+1:04d}_{j+1:02d}' for j in range(20)],
                        noisy_sha256=[image_sha(x) for x in images],boxes=boxes.tolist(),
                        shape=list(images.shape),dtype=str(images.dtype),scope='Private computation inputs; noisy images only')
            tmp=target.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f,noisy=images,metadata=json.dumps(record))
            with np.load(tmp,allow_pickle=False) as z:
                if [image_sha(x) for x in z['noisy']] != record['noisy_sha256']:
                    raise ValueError('Archive round trip changed noisy pixels')
            tmp.replace(target)
            record['archive_sha256']=file_sha(target)
            record['bytes']=target.stat().st_size
            write_json(receipt,record)
            print(json.dumps(dict(file=target.name,bytes=record['bytes'])),flush=True)


if __name__=='__main__':
    main()
