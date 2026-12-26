"""Run the predeclared comparisons after training finishes, one CPU job at a time."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True)
    parser.add_argument('--wait-for-training',action='store_true')
    args=parser.parse_args()
    checkpoint=ROOT/'checkpoints/n2v_m3_seed681/best.pt'
    complete=checkpoint.parent/'complete.json'
    while not complete.exists():
        if not args.wait_for_training:
            raise RuntimeError('Training must finish before the frozen-model comparisons')
        time.sleep(10)
    jobs=[]
    for method in ('n2v','noisy','nlm','bm3d'):
        jobs.append((f'test_{method}', ['--method',method,'--split','test']))
    for stride in (4,8):
        jobs.append((f'ablation_stride{stride}', ['--method','n2v','--split','val','--stride',str(stride),
                     '--indices','0,10,20,30,40,50,60,70,80,90,100,110']))
    jobs.append(('test_n2n_three_crops', ['--method','n2n','--split','test','--indices','0,78,155']))
    for name, extra in jobs:
        folder=ROOT/'results'/name
        if (folder/'protocol.json').exists() and json.loads((folder/'protocol.json').read_text())['status']=='complete':
            print(f'Already complete: {name}',flush=True)
            continue
        if folder.exists():
            raise RuntimeError(f'Inspect incomplete results before resuming: {folder}')
        print(f'START {name}',flush=True)
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/run_m3.py'),'evaluate','--data',args.data,
                        '--output',str(folder),'--checkpoint',str(checkpoint),*extra],check=True,cwd=ROOT)
        print(f'COMPLETE {name}',flush=True)
    (ROOT/'results/SIDD_COMPLETE.json').write_text(json.dumps({'status':'complete','jobs':[n for n,_ in jobs]},indent=2))


if __name__=='__main__':
    main()
