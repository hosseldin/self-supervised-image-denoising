"""Build report tables and figures only from complete, verified M3 runs."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from verify_m3 import ROOT, MAIN, check_run, load_rows, main as verify

LABELS=dict(noisy='Noisy input',bm3d='BM3D',nlm='NLM',neighbor_mean='Neighbour mean',n2v='N2V U-Net',n2n='ZS-N2N')
QUALITATIVE_NOTES={
    1: 'Both learned outputs retain visible coloured noise in the dark foreground and background, while BM3D and NLM suppress much of it. The N2V output also shows a brighter, warmer right-hand background than the reference.',
    2: 'BM3D and NLM strongly smooth the patterned surface. ZS-N2N retains more visible fine pattern but also residual grain. The N2V output shows a colour shift and a regular grid pattern, and its PSNR is lower than the noisy input on this crop.',
    3: 'The dark object outlines remain visible across methods. BM3D and NLM smooth much of the fine texture in the large brown region; the learned outputs retain substantial coloured speckle.',
}
REPORT=ROOT/'report'
FIGURES=REPORT/'figures'


def tex(text):
    return str(text).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')


def table(headers, rows, caption, label):
    n=len(headers)
    alignment='l'+'r'*(n-1)
    content='\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)
    return (r'\begin{table}[htbp]\centering\small'+'\n'+r'\caption{'+caption+'}'+r'\label{'+label+'}\n'+
            r'\begin{tabular}{'+alignment+'}\n'+r'\toprule'+'\n'+' & '.join(headers)+r' \\'+'\n'+r'\midrule'+'\n'+
            content+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n')


def figure(name, caption, width='.98'):
    return (r'\begin{figure}[htbp]\centering\includegraphics[width='+width+r'\linewidth]{'+name+'}\n'+
            r'\caption{'+caption+r'}\end{figure}'+'\n')


def image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'),dtype=np.float32)/255.


def prediction(method, crop):
    folder='test_n2n_three_crops' if method=='n2n' else 'test_'+method
    with np.load(ROOT/'results'/folder/'predictions'/f'{crop}.npz') as data:
        return data['image']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True)
    args=parser.parse_args()
    verify()
    FIGURES.mkdir(parents=True,exist_ok=True)
    manifest=load_rows(ROOT/'results/verification/manifest.csv')
    tests=[r for r in manifest if r['split']=='test']
    all_ids=[r['id'] for r in tests]
    runs={m:check_run(ROOT/'results'/f'test_{m}',all_ids) for m in MAIN}
    selected=[tests[i] for i in (0,78,155)]
    subset_ids=[r['id'] for r in selected]
    n2n,n2n_summary=check_run(ROOT/'results/test_n2n_three_crops',subset_ids)
    lookup={m:{r['id']:r for r in rows} for m,(rows,_) in runs.items()}
    lookup['n2n']={r['id']:r for r in n2n}
    core_rows=[]
    for m,(rows,s) in runs.items():
        core_rows.append([LABELS[m],f"{s['psnr_db']:.3f}",f"{s['ssim']:.4f}",
                          f"{np.std([float(r['psnr_db']) for r in rows],ddof=1):.3f}",f"{s['median_seconds']:.3f}"])
    output=table(['Method','PSNR (dB)','SSIM','PSNR SD','Median s/crop'],core_rows,
                 'Matched evaluation on all 156 fixed SIDD test crops. SD is sample dispersion across crops, not uncertainty across independent scenes.', 'tab:main')
    per_scene=[]
    for scene in ('006','007'):
        for m,(rows,_) in runs.items():
            group=[r for r in rows if r['scene']==scene]
            per_scene.append([scene,LABELS[m],len(group),f"{np.mean([float(r['psnr_db']) for r in group]):.3f}",f"{np.mean([float(r['ssim']) for r in group]):.4f}"])
    output+=table(['Scene','Method','Crops','PSNR (dB)','SSIM'],per_scene,
                  'Scene-level breakdown of the same test set; only two test scenes are represented.','tab:scenes')
    small=[]
    timing_path=ROOT/'results/TIMING_NOTES.json'
    timing_notes=json.loads(timing_path.read_text()) if timing_path.exists() else {}
    interrupted=set(timing_notes.get('excluded_from_runtime_summary_ids',[]))
    for m in (*MAIN,'n2n'):
        rr=[lookup[m][i] for i in subset_ids]
        timed=[r for r in rr if m!='n2n' or r['id'] not in interrupted]
        display_time=f"{np.median([float(r['seconds']) for r in timed]):.3f}" if timed else 'Unavailable'
        if m=='n2n' and interrupted:
            display_time+='*'
        small.append([LABELS[m],f"{np.mean([float(r['psnr_db']) for r in rr]):.3f}",f"{np.mean([float(r['ssim']) for r in rr]):.4f}",display_time])
    timing_caption=(' *ZS-N2N timing uses only the two uninterrupted crops: the laptop slept during the other crop. Raw elapsed times remain in the CSV; PSNR and SSIM still average all three crops.' if interrupted else '')
    output+=table(['Method','PSNR (dB)','SSIM','Median s/crop'],small,
                  'Matched three-crop comparison at predeclared test indices 0, 78 and 155. ZS-N2N time includes 3,000 adaptation steps per image. These are not full-test means.'+timing_caption,'tab:three')
    output+=table(['M2 method','PSNR (dB)','SSIM','Scope'],[
        ['ZS-N2N','32.890','0.72109','1 test crop'],['N2V U-Net','27.095','0.54116','1 test crop']],
        'Historical values preserved from Malak\'s executed M2 notebook outputs. The first test crop had noisy PSNR 31.026 dB and SSIM 0.61650. These historical runs differ from M3 and are not pooled with it.','tab:m2')
    (REPORT/'results_tables.tex').write_text(output,encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    qualitative=''
    for number,row in enumerate(selected,1):
        methods=('noisy','bm3d','nlm','n2v','n2n')
        fig,axes=plt.subplots(2,3,figsize=(10,6.9),layout='constrained')
        for ax,m in zip(axes.ravel(),methods):
            ax.imshow(prediction(m,row['id']).clip(0,1))
            record=lookup[m][row['id']]
            ax.set_title(f"{LABELS[m]}\n{float(record['psnr_db']):.3f} dB / {float(record['ssim']):.4f}")
            ax.axis('off')
        axes.ravel()[-1].imshow(image(Path(args.data)/row['clean']))
        axes.ravel()[-1].set_title('Clean reference\nEvaluation only')
        axes.ravel()[-1].axis('off')
        fig.savefig(FIGURES/f'example_{number}.png',dpi=160)
        plt.close(fig)
        qualitative+=figure(f'example_{number}.png',f"Predeclared example {number}: "+tex(row['id'])+'. Scores use the unchanged four-pixel border rule; all images have the same display scale. '+QUALITATIVE_NOTES.get(number,''))
    worst=min(tests,key=lambda r:float(lookup['n2v'][r['id']]['psnr_db'])-float(lookup['noisy'][r['id']]['psnr_db']))
    fig,axes=plt.subplots(1,3,figsize=(10,3.6),layout='constrained')
    for ax,m in zip(axes[:2],('noisy','n2v')):
        ax.imshow(prediction(m,worst['id']).clip(0,1));ax.axis('off')
        ax.set_title(f"{LABELS[m]}\n{float(lookup[m][worst['id']]['psnr_db']):.3f} dB")
    axes[2].imshow(image(Path(args.data)/worst['clean']));axes[2].set_title('Clean reference');axes[2].axis('off')
    fig.savefig(FIGURES/'failure.png',dpi=160);plt.close(fig)
    delta=float(lookup['n2v'][worst['id']]['psnr_db'])-float(lookup['noisy'][worst['id']]['psnr_db'])
    qualitative+=figure('failure.png','Failure inspection: the test crop with the lowest N2V-minus-noisy PSNR difference ('+f'{delta:+.3f} dB'+'), '+tex(worst['id'])+'. Selection is deliberately outcome-based and is not one of the preselected examples. The N2V output introduces a visible regular grid, shifts the colour of the blue and orange regions, and softens the letter edges relative to the reference.')
    (REPORT/'qualitative.tex').write_text(qualitative,encoding='utf-8')
    ablations={name:json.loads((ROOT/'results'/name/'summary.json').read_text()) for name in ['ablation_pd1','ablation_pd2','ablation_pd5','ablation_stride4','ablation_stride8']}
    pdrows=[[str(s),f"{ablations['ablation_pd'+str(s)]['psnr_db']:.3f}",f"{ablations['ablation_pd'+str(s)]['ssim']:.4f}",f"{ablations['ablation_pd'+str(s)]['median_seconds']:.3f}"] for s in (1,2,5)]
    abtext=table(['PD stride','PSNR (dB)','SSIM','Median s/crop'],pdrows,
        'Controlled pixel-shuffle ablation proposed in M1: identical U-Net, 20 epochs, 48-pixel patches, seed and 12 validation crops. These models are separate from the headline checkpoint.','tab:pd')
    abtext+=table(['Mask stride','PSNR (dB)','SSIM','Median s/crop'],[[str(s),f"{ablations['ablation_stride'+str(s)]['psnr_db']:.3f}",f"{ablations['ablation_stride'+str(s)]['ssim']:.4f}",f"{ablations['ablation_stride'+str(s)]['median_seconds']:.3f}"] for s in (4,8)],
        'Inference-only mask ablation: one frozen headline checkpoint and the same 12 validation crops. Stride 4 remains the predeclared test configuration.','tab:mask')
    fig,ax=plt.subplots(figsize=(6.5,3.3),layout='constrained')
    ax.plot([1,2,5],[ablations[f'ablation_pd{s}']['psnr_db'] for s in (1,2,5)],marker='o',color='#007c83')
    ax.set(xlabel='Pixel-shuffle stride',ylabel='Mean validation PSNR (dB)',xticks=[1,2,5]);ax.grid(alpha=.2)
    fig.savefig(FIGURES/'pd_ablation.png',dpi=170);plt.close(fig)
    abtext+=figure('pd_ablation.png','The controlled pixel-shuffle comparison on the declared validation subset. Lines connect tested conditions, not intermediate measurements.','.72')
    (REPORT/'ablation_tables.tex').write_text(abtext,encoding='utf-8')
    n=runs['n2v'][1];b=runs['bm3d'][1];v=runs['noisy'][1];c=runs['neighbor_mean'][1]
    best=max(MAIN,key=lambda m:runs[m][1]['psnr_db'])
    history=json.loads((ROOT/'checkpoints/n2v_m3_seed681/history.json').read_text())
    checkpoint_epoch=min(history,key=lambda r:r['val_masked_mse'])['epoch']
    diff=n['psnr_db']-v['psnr_db']
    abstract=("We study real-world image denoising without clean training targets, extending our M1 fixed SIDD split and the two learned methods implemented in M2: zero-shot Noise2Noise (ZS-N2N) and a Noise2Void-style U-Net. M3 preserves the U-Net architecture, removes all masked targets before constructing replacements, and trains on patches from all 364 training crops. A checkpoint is selected using only noisy masked validation loss. "
              f"On the same 156 test crops, the frozen U-Net obtains {n['psnr_db']:.3f} dB mean PSNR and {n['ssim']:.4f} mean SSIM, compared with {v['psnr_db']:.3f} dB for noisy input, {b['psnr_db']:.3f} dB for BM3D and {c['psnr_db']:.3f} dB for an untrained neighbour-average control. "
              "ZS-N2N retains its original 3,000-step per-image adaptation and is evaluated on three preselected test crops, separately from full-test means. Controlled pixel-shuffle strides 1, 2 and 5 address the ablation proposed in M1; a second comparison varies only the inference mask stride. We retain per-crop measurements, exact settings, source identities and model weights. The limited scene count, spatially correlated noise and one-seed training restrict generalization claims. DND submission status is reported separately; older checkpoints' benchmark scores are not attributed to this model.")
    (REPORT/'abstract.tex').write_text(abstract+'\n',encoding='utf-8')
    pd_best=max((1,2,5),key=lambda s:ablations[f'ablation_pd{s}']['psnr_db'])
    discussion=(f"The frozen N2V checkpoint selected at epoch {checkpoint_epoch} changes mean PSNR by {diff:+.3f} dB relative to noisy input and {n['psnr_db']-b['psnr_db']:+.3f} dB relative to BM3D. {LABELS[best]} has the highest mean PSNR among the full-test methods. The N2V-minus-neighbour-control difference is {n['psnr_db']-c['psnr_db']:+.3f} dB; this control is necessary to distinguish a learned benefit from the local averaging used by the masking procedure. "
        f"Pixel-shuffle stride {pd_best} gives the highest PSNR among the three controlled ablation conditions on these 12 validation crops. That observation does not establish a universal optimum or alter the declared headline checkpoint. "
        "The three-crop ZS-N2N table supports a matched small-sample comparison only. Its original M2 single-image score and the M3 full-test U-Net mean answer different questions and must not be treated as directly competing averages.\n")
    if n['psnr_db']<c['psnr_db']:
        discussion+=("\nThe learned U-Net does not improve on the untrained interpolation control in this experiment. Thus, its improvement over noisy input alone is insufficient evidence that the learned component is beneficial. The visible regular pattern in the failure case also indicates a structured output artifact; the present experiments do not isolate whether mask phases, training coverage or another implementation choice is its dominant cause.\n")
    (REPORT/'measured_discussion.tex').write_text(discussion,encoding='utf-8')
    headline=(f"On the fixed test split, the U-Net obtains {n['psnr_db']:.3f} dB, changing mean PSNR by {diff:+.3f} dB relative to noisy input. BM3D obtains {b['psnr_db']:.3f} dB and the untrained neighbour-average control {c['psnr_db']:.3f} dB. {LABELS[best]} leads the full-test comparison. This result motivates analysing the limitations of this noisy-only setup rather than presenting a benchmark improvement that was not measured.\n")
    (REPORT/'headline_findings.tex').write_text(headline,encoding='utf-8')
    conclusion=(f"We extended the actual M1/M2 pipeline with corrected masking, saved weights, matched baselines and controlled ablations. The frozen U-Net achieves {n['psnr_db']:.3f} dB on 156 test crops, compared with {b['psnr_db']:.3f} dB for BM3D; {LABELS[best]} has the highest mean PSNR in this comparison. The three-crop ZS-N2N result and validation ablations are reported within their separate scopes. Future work should test correlation-aware training, repeated seeds and broader evaluation under the same documented protocol.\n")
    (REPORT/'conclusion.tex').write_text(conclusion,encoding='utf-8')
    dnd_path=ROOT/'results/dnd_export/export_status.json'
    dnd=json.loads(dnd_path.read_text()) if dnd_path.exists() else {'status':'export_not_started','complete_crops':0}
    dnd_text=(f"At this document build, {dnd.get('complete_crops',0)} of 1,000 crops have been exported. The official M3 score is pending; no local PSNR/SSIM is substituted for the benchmark server. ")
    official=ROOT/'results/dnd_export/official_result.json'
    submission_path=ROOT/'results/dnd_export/submission.json'
    if not official.exists() and submission_path.exists():
        submitted=json.loads(submission_path.read_text())
        if submitted.get('status') == 'queued_for_official_evaluation':
            dnd_text+=f"All 50 files were accepted for private submission {submitted['submission_id']}, and the server confirmed that evaluation is queued. A queue confirmation is not an official score. "
        else:
            dnd_text+=f"The export targets private submission {submitted['submission_id']}; creating the request does not establish a completed upload or an official score. "
    dnd_rows=[['M3 N2V U-Net','Pending','Pending'],['BM3D (published)','34.51','0.8507'],['Blind-Spot Guided Diffusion','38.99','0.943']]
    if official.exists():
        actual=json.loads(official.read_text())
        if actual.get('checkpoint_sha256')!=dnd.get('signature',{}).get('checkpoint_sha256') or not actual.get('source_url'):
            raise ValueError('Official DND result lacks matching checkpoint and source')
        if dnd.get('complete_crops')!=1000 or dnd.get('complete_images')!=50:
            raise ValueError('Official DND report requires the complete export')
        abstract=abstract.replace(
            "DND submission status is reported separately; older checkpoints' benchmark scores are not attributed to this model.",
            f"Official DND evaluation of this frozen checkpoint on 1,000 sRGB crops returns {actual['psnr_db']:.3f} dB PSNR and {actual['ssim']:.5f} SSIM.")
        (REPORT/'abstract.tex').write_text(abstract+'\n',encoding='utf-8')
        conclusion+=(f"The same frozen checkpoint receives {actual['psnr_db']:.3f} dB PSNR and {actual['ssim']:.5f} SSIM on the official 1,000-crop DND sRGB evaluation (submission {actual['submission_id']}). This is a separate benchmark population from the local SIDD split.\n")
        (REPORT/'conclusion.tex').write_text(conclusion,encoding='utf-8')
        dnd_text=f"The official server returned {actual['psnr_db']:.3f} dB PSNR and {actual['ssim']:.5f} SSIM for this checkpoint (submission {actual['submission_id']}). Evidence: \\url{{{actual['source_url']}}}. "
        dnd_rows[0]=['M3 N2V U-Net',f"{actual['psnr_db']:.3f}",f"{actual['ssim']:.5f}"]
        dnd_text+=(f"The recorded median export inference time is {dnd['median_seconds']:.3f} seconds per crop on the Intel GPU backend. "
                   "It excludes loading and MAT-file writing, retains all recorded samples, and is not a controlled comparison with the SIDD CPU timings. ")
        if submission_path.exists():
            submitted=json.loads(submission_path.read_text())
            if submitted['submission_id']!=actual['submission_id']:
                raise ValueError('Submission metadata and official result disagree')
            dnd_text+=(f"The submission form recorded {submitted['submitted_runtime_seconds']:.6f} seconds per crop, "
                       "the median of the first 640 crops available when the request was created; "
                       "the export median above uses all 1,000 recorded crops. ")
    from dnd_n2n_receipt import load_official
    n2n_official=load_official()
    if n2n_official:
        result,n2n_state=n2n_official
        dnd_rows.insert(1,['M3 ZS-N2N (selected)',f"{result['psnr_db']:.3f}",f"{result['ssim']:.5f}"])
        batches=list(n2n_state['bundles'].values())
        throughput=float(np.median([r['throughput_seconds_per_crop'] for r in batches]))
        dnd_text+=(f"\n\nThe official server separately returned {result['psnr_db']:.3f} dB PSNR and "
                   f"{result['ssim']:.5f} SSIM for the frozen ZS-N2N recipe on all 1,000 sRGB crops "
                   f"(private submission {result['submission_id']}). Evidence: \\url{{{result['source_url']}}}. "
                   "Each crop receives its own noisy-only model. Twenty independent models are computed together "
                   "with grouped convolutions; weights and optimizer moments are not shared. The GPU backend uses "
                   "Tesla T4, PyTorch 2.14.1+cu130 and Python 3.13.16, float32 with TF32 and mixed precision disabled. "
                   "The architecture, loss, 64-pixel patches, pixel-shuffle stride 4, 3,000 steps, eight D4 transforms "
                   "and seed 681 remain fixed from SIDD validation; DND scores do not select settings. "
                   f"Median batch-compute/20 is {throughput:.3f} seconds per crop, including adaptation and inference. "
                   "This is throughput normalized across independent parallel models, not single-crop latency; "
                   "it excludes loading, progress checkpoints and MAT writes. It is not directly comparable with serial CPU timings. ")
        n2n_submission=json.loads((ROOT/'results/dnd_n2n_gpu_export/submission.json').read_text())
        dnd_text+=(f"The required submission form recorded {n2n_submission['submitted_runtime_seconds']:.6f} seconds "
                   f"from the first {n2n_submission['runtime_basis_crops']} crops available at request creation; "
                   "the median above includes all 1,000 crops. ")
    dnd_text+='\n\n'+table(['DND sRGB method','PSNR (dB)','SSIM'],dnd_rows,
        r'Official project results and external benchmark context. BM3D is the published sRGB row on the official DND website \citep{dndbenchmark2026}, not a rerun of our SIDD-tuned filter. The diffusion value is reported by \citet{cheng2025blindspot}; training recipes and compute differ.','tab:dnd')
    dnd_text+='\n'+r'\FloatBarrier'+'\n\n'
    dnd_text+=(r"For literature context, Blind-Spot Guided Diffusion reports 38.99 dB/0.943 on DND and 37.98 dB/0.944 on the official SIDD benchmark \citep{cheng2025blindspot}. The latter uses a different benchmark population from our local SIDD split and is not a matched comparison. We do not reproduce that method or imply that its training data and compute budget match ours."+'\n')
    (REPORT/'dnd_status.tex').write_text(dnd_text,encoding='utf-8')
    history_fig,ax=plt.subplots(figsize=(7,3.4),layout='constrained')
    ax.plot([r['epoch'] for r in history],[r['train_masked_mse'] for r in history],label='Train masked MSE')
    ax.plot([r['epoch'] for r in history],[r['val_masked_mse'] for r in history],label='Noisy validation masked MSE')
    ax.set(yscale='log',xlabel='Epoch',ylabel='Masked MSE');ax.legend();ax.grid(alpha=.2)
    history_fig.savefig(FIGURES/'training.png',dpi=170);plt.close(history_fig)
    payload=dict(main={m:s for m,(_,s) in runs.items()},matched_three=small,per_scene=per_scene,ablations=ablations,
                 checkpoint_epoch=checkpoint_epoch,failure_id=worst['id'],failure_delta=delta,examples=subset_ids,
                 dnd=dnd,timing_notes=timing_notes,abstract=abstract,abstract_word_count=len(abstract.split()))
    if official.exists():
        payload['official_dnd']=actual
    if n2n_official:
        payload['official_dnd_n2n']=n2n_official[0]
    (ROOT/'results/report_values.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(f'Built verified report inputs. Abstract words: {len(abstract.split())}. DND: {dnd["status"]}.')


if __name__=='__main__':
    main()
