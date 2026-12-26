"""Create an offline, explicitly labelled viewer of verified saved predictions."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from verify_m3 import ROOT, main as verify, load_rows


def png_data(array):
    buffer=io.BytesIO()
    Image.fromarray(np.rint(np.clip(array,0,1)*255).astype('uint8')).save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True)
    args=parser.parse_args()
    verify()
    manifest=[r for r in load_rows(ROOT/'results/verification/manifest.csv') if r['split']=='test']
    names={'noisy':'Noisy input','bm3d':'BM3D','nlm':'NLM','neighbor_mean':'Neighbour mean','n2v':'N2V U-Net','n2n':'ZS-N2N'}
    timing=ROOT/'results/TIMING_NOTES.json'
    excluded=set(json.loads(timing.read_text()).get('excluded_from_runtime_summary_ids',[])) if timing.exists() else set()
    full_n2n=ROOT/'results/test_n2n_full/summary.json'
    extension=full_n2n.exists()
    if extension:
        selection=json.loads((ROOT/'results/n2n_calibration/selected_config.json').read_text())
        winner=selection['selected']
        n2n_folder='test_n2n_full'
        n2n_note=(f"ZS-N2N uses the frozen validation-selected recipe: {winner['recipe']}, "
                  f"{winner['steps']:,} optimization steps per image and "
                  f"{'eight-transform averaging' if winner['ensemble'] else 'single-pass inference'}. "
                  'Time includes adaptation and inference on four CPU threads. All times are retained; '
                  'an asterisk flags an unusually long optimization step without assuming its cause. '
                  'Clean validation scores selected the global settings, but clean images never entered adaptation gradients. ')
    else:
        n2n_folder='test_n2n_three_crops'
        n2n_note=('ZS-N2N time includes 3,000 optimization steps on this noisy image. '
                  'An asterisk marks an elapsed time that includes laptop sleep; that time is excluded '
                  'from the historical report table\'s speed summary. ')
    payload=[]
    for index in (0,78,155):
        row=manifest[index]; item={'id':row['id'],'index':index,'methods':{}}
        for method,label in names.items():
            folder=ROOT/'results'/(n2n_folder if method=='n2n' else 'test_'+method)
            record=next(r for r in load_rows(folder/'per_crop.csv') if r['id']==row['id'])
            with np.load(folder/'predictions'/f"{row['id']}.npz") as data:
                source=png_data(data['image'])
            item['methods'][method]={'label':label,'src':source,'psnr':float(record['psnr_db']),
                                      'ssim':float(record['ssim']),'seconds':float(record['seconds']),
                                      'interrupted':method=='n2n' and (int(record.get('long_step_count',0))>0 if extension else row['id'] in excluded)}
        with Image.open(Path(args.data)/row['clean']) as im:
            item['clean']=png_data(np.asarray(im.convert('RGB'),dtype=float)/255)
        payload.append(item)
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C17 M3 — matched denoising demo</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#172b3a;font:16px/1.5 system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:28px}
h1{font-size:32px;line-height:1.2;margin:8px 0}h2{font-size:19px}p{max-width:950px}.tag{color:#006a70;font-weight:700;letter-spacing:.05em}
.notice{border-left:4px solid #007c83;padding:12px 18px;background:white}.controls{display:flex;gap:24px;flex-wrap:wrap;margin:22px 0}label{font-weight:600}select{display:block;padding:10px;font:inherit;max-width:100%}
.grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:20px}article{background:white;padding:15px;border-radius:8px}img{width:100%;image-rendering:auto;display:block}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;padding:10px;border-bottom:1px solid #ddd}code{font-size:14px}footer{margin-top:30px;color:#52616d}.metric{min-height:50px;font-variant-numeric:tabular-nums}
@media(max-width:760px){.grid{grid-template-columns:1fr}h1{font-size:26px}main{padding:18px}}
</style><main><div class="tag">C17 · MILESTONE 3</div><h1>Same image, different denoisers</h1>
<p class="notice"><strong>Saved-results demo.</strong> This page displays predictions from completed Python runs. It does not train a network or run denoising in your browser. The image previews are 8-bit; all scores below were calculated from the saved floating-point predictions.</p>
<div class="controls"><label>Preselected test crop<select id="crop"></select></label><label>Method<select id="method"></select></label></div>
<div class="grid"><article><h2>Noisy input</h2><img id="noisy" alt="Noisy crop"><p class="metric" id="noisyScore"></p></article><article><h2 id="methodTitle"></h2><img id="restored" alt="Denoised crop"><p class="metric" id="restoredScore"></p></article><article><h2>Clean reference</h2><img id="clean" alt="Clean reference used only for scoring"><p>Evaluation only. Never a training target.</p></article></div>
<h2>All methods on this crop</h2><table><thead><tr><th>Method</th><th>PSNR (dB)</th><th>SSIM</th><th>Time (s)</th></tr></thead><tbody id="scores"></tbody></table>
<p>__N2N_NOTE__N2V time includes the 16 masked inference passes. The clean test reference is used afterward for PSNR/SSIM. These individual scores are not the 156-crop averages.</p>
<h2>Run the live check</h2><p>From the project directory, use the prepared Python environment:</p><pre><code>python scripts/verify_m3.py</code></pre>
<p>For fresh one-crop inference, use the command in README.md and choose a new output folder. The shared M1/M2 scene split, four-pixel scoring border and filter settings remain unchanged.</p>
<footer>Models: Malak's M2 U-Net and zero-shot residual CNN; M3 masking correction and fresh execution. SIDD: Abdelhamed, Lin and Brown. New results and documentation prepared with AI assistance; team review is still required.</footer></main>
<script>const DATA=__DATA__;
const crop=document.querySelector('#crop'),method=document.querySelector('#method');
DATA.forEach((r,i)=>crop.add(new Option((i+1)+'. index '+r.index+' — '+r.id,i)));
Object.entries(DATA[0].methods).forEach(([key,value])=>method.add(new Option(value.label,key)));method.value='n2v';
const timing=r=>r.seconds.toFixed(3)+(r.interrupted?'* (see timing note)':'');
const format=r=>`${r.psnr.toFixed(3)} dB · SSIM ${r.ssim.toFixed(4)} · ${timing(r)} s`;
function render(){const row=DATA[+crop.value],result=row.methods[method.value];document.querySelector('#noisy').src=row.methods.noisy.src;document.querySelector('#restored').src=result.src;document.querySelector('#clean').src=row.clean;document.querySelector('#noisyScore').textContent=format(row.methods.noisy);document.querySelector('#restoredScore').textContent=format(result);document.querySelector('#methodTitle').textContent=result.label;document.querySelector('#scores').replaceChildren(...Object.values(row.methods).map(r=>{const tr=document.createElement('tr');[r.label,r.psnr.toFixed(3),r.ssim.toFixed(4),timing(r)].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});return tr}));}crop.onchange=method.onchange=render;render();</script></html>'''
    html=html.replace('__DATA__',json.dumps(payload).replace('</','<\\/'))
    html=html.replace('__N2N_NOTE__',n2n_note)
    (ROOT/'demo').mkdir(exist_ok=True)
    (ROOT/'demo/index.html').write_text(html,encoding='utf-8')
    print('Saved offline viewer with three matched crops and six methods.')


if __name__=='__main__':
    main()
