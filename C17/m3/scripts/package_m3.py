"""Package measured results and per-member code without mixing milestone history."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from verify_m3 import ROOT, main as verify

EXCLUDE={'.build','__pycache__','.venv','node_modules'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def eligible(path):
    rel=path.relative_to(ROOT)
    return not (set(rel.parts)&EXCLUDE or path.suffix in {'.pyc','.aux','.bbl','.blg','.log','.out','.gz','.pptx','.tmp'}
                or 'dnd_n2n_export' in rel.parts
                or ('dnd_n2n_gpu_export' in rel.parts and path.name not in {'official_result.json','export_status.json','official_receipt.txt','submission.json','export_verification.json','evaluation_queue_receipt.txt','models.pt','complete.json'})
                or ('dnd_export' in rel.parts and path.name not in {'official_result.json','export_status.json','official_receipt.txt','submission.json','export_verification.json','resume_note.json','evaluation_queue_receipt.txt'})
                or path.name in {'last.pt','progress.pt','latest_deck.json','build_slides.mjs','kernel.errors.txt'})


def public_file(path):
    rel=path.relative_to(ROOT)
    return (eligible(path) and 'predictions' not in rel.parts and 'adaptation' not in rel.parts
            and not ('n2n_calibration' in rel.parts and len(rel.parts)>3)
            and path.suffix not in {'.pt','.npz'}
            and path.name not in {'project-catalog.md','project-instructions-reduced.md'})


def zip_files(target,paths,readme=None):
    temporary=target.with_suffix('.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        # Stable ZIP metadata keeps unchanged artifacts byte-identical on rebuild.
        def add(path, name):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.external_attr=0o100644 << 16
            z.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=1)
        if readme is not None:
            add(readme,'START_HERE.txt')
        for path in sorted(paths):
            add(path,'m3/'+path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(temporary) as z:
        if z.testzip() is not None:
            raise ValueError('Archive CRC failed')
    temporary.replace(target)


def zip_parts(folder,paths):
    # Each ZIP is independently extractable into the same destination. The
    # conservative uncompressed cap also keeps uploads below the 100 MiB limit.
    # Keep mutable source/report metadata in part 01. Frozen weights and
    # predictions then keep stable part boundaries when documentation changes.
    metadata=[p for p in paths if p.suffix not in {'.pt','.npz'}]
    blobs=[p for p in paths if p.suffix in {'.pt','.npz'}]
    extension_names={'n2n_calibration','test_n2n_full'}
    dnd_names={'dnd_n2n_gpu_export'}
    original_blobs=[p for p in blobs if not ((extension_names|dnd_names) & set(p.relative_to(ROOT).parts))]
    extension_blobs=[p for p in blobs if extension_names & set(p.relative_to(ROOT).parts)]
    dnd_blobs=[p for p in blobs if dnd_names & set(p.relative_to(ROOT).parts)]
    cap=94*1024*1024
    if sum(p.stat().st_size for p in metadata)>cap:
        raise ValueError('Metadata part exceeds its upload cap')
    chunks=[metadata]
    # Append new N2N evidence after the original parts, preserving their bytes.
    for group in (original_blobs,extension_blobs,dnd_blobs):
        current=[];size=0
        for path in sorted(group):
            if path.stat().st_size>cap:
                raise ValueError(f'A single artifact exceeds the upload cap: {path}')
            if current and size+path.stat().st_size>cap:
                chunks.append(current);current=[];size=0
            current.append(path);size+=path.stat().st_size
        if current:
            chunks.append(current)
    for index,chunk in enumerate(chunks,1):
        zip_files(folder/f'C17_M3_Reproduction_{index:02d}.zip',chunk)
    (folder/'EXTRACT_ALL_PARTS.txt').write_text(
        'Download every C17_M3_Reproduction_XX.zip and extract each into the SAME folder.\n'
        'They are independent ZIP archives with a shared m3/ root, not numbered fragments of one ZIP.\n'
        'For fresh runs also extract C17_M3_SIDD_Train.zip and C17_M3_SIDD_Evaluation.zip there.\n'
        'Parts 01-12 contain the SIDD code, metadata, models and predictions.\n'
        'Part 13 contains the new N2N DND model states. Its sharing status is recorded in m3/docs/N2N_DND_ASSET_ACCESS.json.\n'
        'N2N DND MAT bundles are stored separately; they are not inside these ZIPs.\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=str(ROOT.parent/'M3_Delivery'))
    args=parser.parse_args()
    verify()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    dndpath=ROOT/'results/dnd_export/export_status.json'
    dnd=json.loads(dndpath.read_text()) if dndpath.exists() else {'status':'not_started','complete_crops':0}
    official=ROOT/'results/dnd_export/official_result.json'
    official_data=json.loads(official.read_text()) if official.exists() else None
    if official_data is not None:
        if (dnd.get('complete_crops')!=1000 or dnd.get('complete_images')!=50
                or official_data.get('checkpoint_sha256')!=dnd.get('signature',{}).get('checkpoint_sha256')
                or not official_data.get('source_url') or not official_data.get('submission_id')):
            raise ValueError('DND receipt must identify this complete export and its official source')
    dnd_note=(f"تم تجهيز {dnd.get('complete_crops',0)} من 1000 crop. التقييم الرسمي لم يُسجّل بعد."
              if official_data is None else
              f"اكتمل تقييم 1000 crop: PSNR {official_data['psnr_db']:.3f} dB وSSIM {official_data['ssim']:.5f}. "
              f"رقم الطلب {official_data['submission_id']}، ورابط المصدر وهوية الأوزان محفوظان في official_result.json.")
    submission_path=ROOT/'results/dnd_export/submission.json'
    if official_data is None and submission_path.exists():
        submission=json.loads(submission_path.read_text())
        if submission.get('status') == 'queued_for_official_evaluation':
            dnd_note+=f" الموقع قبل الملفات الخمسين وأكد دخول الطلب الخاص {submission['submission_id']} لقائمة التقييم. لا تعيدي إنشاء الطلب أو رفع الملفات."
    status_text=(
        'M3 — ما تم وما يحتاجه التيم قبل التسليم\n\n'
        'تم تنفيذ وفحص:\n'
        '- الحفاظ على تقسيم M1/M2: 364 تدريب، 120 validation، 156 test، بدون تداخل مشاهد.\n'
        '- تدريب U-Net الخاص بملك من جديد مع تصحيح masking، وحفظ أفضل أوزان حسب noisy validation فقط.\n'
        '- مقارنة N2V وN2N وBM3D وNLM والصورة المشوشة وneighbour mean على نفس 156 test crop.\n'
        '- اختيار إعداد N2N عالمي من 24 احتمالًا على 12 صورة validation، ثم تثبيته قبل اختبار الـ156 صورة. الصور النظيفة تدخل اختيار الإعدادات وحساب المقاييس فقط، وليس خسارة التدريب.\n'
        '- الحفاظ على تشغيل ZS-N2N الأصلي على 3 صور كمرجع تاريخي منفصل.\n'
        '- ablation لـpixel-shuffle strides 1 و2 و5، وتجربة مستقلة لـmask stride 4 و8.\n'
        '- تقرير LaTeX/PDF وجداول من CSV، و3 أمثلة متطابقة وحالة فشل، وعرض وديمو وخطوات إعادة التشغيل.\n\n'
        'DND يخص N2V U-Net فقط: '+dnd_note+' لا توجد نتيجة DND لـN2N.\n\n'
        'يحتاج إجراء من التيم:\n'
        '1) كل عضو يراجع الجزء المسند إليه ويجرب التشغيل ويفهم النتائج. ملفات التقسيم تحدد مسؤولية المراجعة والرفع، لا تدّعي تشغيلًا شخصيًا لم يحدث.\n'
        '2) دمج ملفات m3 في GitHub ومراجعة الفرع ثم تسجيل رابط commit النهائي. لم ترفع هذه المهمة تغييرات M3 إلى GitHub.\n'
        '3) اختبار روابط الأوزان والنتائج بحساب المصحح، وإضافة الروابط إلى README الرئيسي.\n'
        '4) التدرب على عرض 8–10 دقائق + Q&A، وتشغيل الديمو؛ نسخة HTML تعرض نتائج محفوظة والأمر في README يشغل inference جديدًا.\n'
        '5) رفع PDF النهائي مرة واحدة لكل فريق إلى LMS، واستكمال تقييم الزملاء حسب تعليمات الكلية.\n\n'
        'حدود النتيجة: seed واحد ومشهدان للاختبار. اختيار N2N استعمل 12 صورة validation فقط. لا توجد مقارنة full-test مع إعداد N2N الأصلي على الـ156 صورة؛ الموجود الأصلي 3 صور. لم يُدرّب DnCNN الاختياري، ولم ننسخ أي درجة DND من نموذج قديم.\n'
    )
    n2n_path=ROOT/'results/test_n2n_full/summary.json'
    from dnd_n2n_receipt import load_official
    n2n_official=load_official()
    if n2n_official:
        n2n_receipt,_=n2n_official
        status_text=status_text.replace('DND يخص N2V U-Net فقط: ','نتيجة DND لـN2V U-Net: ')
        status_text=status_text.replace(' لا توجد نتيجة DND لـN2N.',
            f" نتيجة DND الرسمية لـN2N على 1000 crop: {n2n_receipt['psnr_db']:.4f} dB و{n2n_receipt['ssim']:.4f} SSIM، طلب خاص {n2n_receipt['submission_id']}.")
    if n2n_path.exists():
        n2n=json.loads(n2n_path.read_text())
        selection=json.loads((ROOT/'results/n2n_calibration/selected_config.json').read_text())
        picked=selection['selected']
        bm3d=json.loads((ROOT/'results/test_bm3d/summary.json').read_text())
        status_text+=(f"\nنتيجة N2N على نفس 156 test crop: PSNR {n2n['psnr_db']:.3f} dB وSSIM {n2n['ssim']:.4f}. "
                     f"نتيجة BM3D على نفس الصور: {bm3d['psnr_db']:.3f} dB و{bm3d['ssim']:.4f}.\n"
                     f"إعداد N2N: {picked['recipe']}، عدد الخطوات {picked['steps']}، ومتوسط 8 تدويرات/انعكاسات: {picked['ensemble']}.\n"
                     f"الفرق عن الإعداد الأصلي على مجموعة اختيار الإعدادات (12 validation فقط): "
                     f"{picked['psnr_db']-selection['baseline_validation']['psnr_db']:+.3f} dB. "
                     "هذا فرق على validation وليس مقارنة قديم/جديد على كامل test.\n")
    (ROOT/'docs/FINAL_STATUS_AR.txt').write_text(status_text,encoding='utf-8')
    # Measure the result/checkpoint bytes before creating the archives. The
    # manifest is deliberately not treated as a publisher signature.
    artifact_files=[p for base in ('results','checkpoints') for p in (ROOT/base).rglob('*')
                    if p.is_file() and eligible(p) and p.name not in {'ARTIFACT_SHA256.json','report_values.json'}
                    and not ({'dnd_export','dnd_n2n_export','dnd_n2n_gpu_export'} & set(p.relative_to(ROOT).parts))]
    (ROOT/'results/ARTIFACT_SHA256.json').write_text(json.dumps(
        {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(artifact_files)},indent=2),encoding='utf-8')
    ownership={
      'Mennatalla':{'prefixes':['src/c17/data.py','src/c17/baseline_data.py','src/c17/baselines.py',
                               'results/verification/','results/test_noisy/','results/test_bm3d/','results/test_nlm/',
                               'docs/DATA_PROVENANCE.txt','docs/SIDD_'],
                    'intro':'مسؤوليتك: مصدر وتقسيم SIDD ونتائج BM3D/NLM. راجعي إعدادات sigma_psd=0.20 وh=0.08 ونفس الـ156 صورة.'},
      'Malak':{'prefixes':['src/c17/models.py','src/c17/selfsup.py','src/c17/inference_cpu.py','src/c17/inference_openvino.py',
                          'scripts/run_m3.py','scripts/run_pd_ablation.py','scripts/run_n2n_extended.py','scripts/resume_n2n_extended.py','src/c17/n2n_extended.py','src/c17/n2n_parallel.py','docs/N2N_EXTENSION_PLAN.json','tests/',
                          'checkpoints/','reference_m2/','results/test_n2v/','results/test_n2n_three_crops/',
                          'results/test_neighbor_mean/','results/ablation_','results/n2n_calibration/','results/test_n2n_full/'],
               'intro':'مسؤوليتك: شبكتا N2V وZS-N2N، تصحيح masking، التدريب والأوزان والـablations. قارني التعريف بشغلك في M2 وافهمي الفروق؛ الأوزان في حزمة Reproduction على Drive.'},
      'Hossam':{'prefixes':['src/c17/__init__.py','src/c17/metrics.py','scripts/finish_sidd_experiments.py',
                            'scripts/export_dnd_m3.py','scripts/export_dnd_n2n.py','scripts/export_dnd_n2n_gpu.py','scripts/prepare_dnd_n2n_inputs.py','scripts/verify_dnd_n2n.py','scripts/dnd_n2n_receipt.py','docs/N2N_DND_PLAN.json','docs/N2N_DND_GPU_BACKEND.json','docs/N2N_DND_EXPORT_CHECK.json','scripts/verify_m3.py','scripts/verify_prediction_scores.py','scripts/build_report_materials.py',
                            'scripts/build_demo.py','scripts/build_n2n_extension_materials.py','scripts/finalize_n2n_dnd_docs.py','docs/N2N_DND_SUBMISSION_DETAILS.txt','docs/N2N_DND_ASSET_ACCESS.json','docs/N2N_DND_REPRODUCTION.txt','scripts/verify_n2n_extension.py','scripts/draw_architecture.py','scripts/package_m3.py','scripts/create_fresh_workspace.py','report/','demo/',
                            'README.md','requirements.txt','requirements-dnd.txt','.gitignore','docs/TEAM_HANDOFF_AR.txt','docs/FINAL_STATUS_AR.txt',
                            'docs/PRESENTATION_CUES.txt','docs/PREDICTION_SCORE_CHECK.json','docs/N2N_EXTENSION_SCORE_CHECK.json','docs/N2N_TIMING_NOTES.json','docs/M3_REQUIREMENTS_CHECK.txt','docs/EXPERIMENT_PLAN.json','docs/M1_CONTINUITY_ADDENDUM.json','docs/HARDWARE.json','docs/DRIVE_LINKS.json','docs/CHANGES_FROM_M1_M2_AR.txt','docs/DND_SUBMISSION_DETAILS.txt',
                            'docs/project-','results/report_values.json','results/SIDD_COMPLETE.json','results/ABLATIONS_COMPLETE.json','results/TIMING_NOTES.json','results/dnd_references.json',
                            'results/ARTIFACT_SHA256.json','results/dnd_export/','results/dnd_n2n_gpu_export/'],
                'intro':'مسؤوليتك: فحوص المقارنة والمقاييس وتجميع التقرير والعرض والديمو وDND. نتيجة DND لا تُكتب إلا من إيصال الموقع لنفس أوزان M3. ملفات src/c17 المشتركة والـREADME تنسق مرة واحدة مع التيم.'}}
    members=[]
    for name,rule in ownership.items():
        folder=ROOT/'team'/name;folder.mkdir(parents=True,exist_ok=True)
        paths=[p for p in ROOT.rglob('*') if p.is_file() and public_file(p)
               and any(p.relative_to(ROOT).as_posix().startswith(prefix) for prefix in rule['prefixes'])]
        rels=[p.relative_to(ROOT).as_posix() for p in sorted(paths)]
        intro=(rule['intro']+'\n\nدي قائمة ملفات مسؤوليتك داخل m3/ في المستودع، وليست مشروعًا منفصلًا يعمل وحده.\n'
               'للتشغيل نزلي كل C17_M3_Reproduction_XX.zip من Reproduction_Assets وافكيهم في نفس المكان، مع ملفي SIDD، واتبعي README.\n'
               'بعد مراجعتك ارفعي ملفاتك على نفس فرع m3-final المتفق عليه؛ لا تغيّري نتائج M1/M2.\n'
               'لا تكتبي إنك نفذتِ/نفذت تشغيلًا أو مراجعة مستقلة إلا إذا حدث فعلًا.\n\n')
        (folder/'UPLOAD_LIST.txt').write_text(intro+'\n'.join('m3/'+s for s in rels)+'\n',encoding='utf-8')
        (folder/'OWNERSHIP.json').write_text(json.dumps({'member':name,'scope':'review and upload responsibility, not execution authorship','files':rels},indent=2),encoding='utf-8')
        zip_files(out/f'{name}_M3_Upload.zip',paths+[folder/'UPLOAD_LIST.txt',folder/'OWNERSHIP.json'],readme=folder/'UPLOAD_LIST.txt')
        members.append(name)
    paths=[p for p in ROOT.rglob('*') if p.is_file() and eligible(p)]
    zip_parts(out,paths)
    zip_files(out/'C17_M3_GitHub_Code.zip',[p for p in paths if public_file(p)])
    if (ROOT/'report/report.pdf').is_file():
        shutil.copy2(ROOT/'report/report.pdf',out/'C17_M3_Report.pdf')
    shutil.copy2(ROOT/'docs/TEAM_HANDOFF_AR.txt',out/'START_HERE_AR.txt')
    shutil.copy2(ROOT/'docs/FINAL_STATUS_AR.txt',out/'WHAT_IS_DONE_AND_NEXT_AR.txt')
    shutil.copy2(ROOT/'docs/CHANGES_FROM_M1_M2_AR.txt',out/'CHANGES_FROM_M1_M2_AR.txt')
    dndpath=ROOT/'results/dnd_export/export_status.json'
    status=json.loads(dndpath.read_text()) if dndpath.exists() else {'status':'not_started','complete_crops':0}
    metadata={'members':members,'dnd_status':'official_evaluation_complete' if official_data is not None else status.get('status'),'dnd_complete_crops':status.get('complete_crops',0),
              'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in out.iterdir() if p.is_file() and p.name!='DELIVERY_MANIFEST.json'}}
    if official_data is not None:
        metadata['official_dnd']=official_data
    if n2n_official:
        metadata['official_dnd_n2n']=n2n_official[0]
    access=ROOT/'docs/N2N_DND_ASSET_ACCESS.json'
    if access.is_file():
        metadata['n2n_dnd_binary_access']=json.loads(access.read_text())
    (out/'DELIVERY_MANIFEST.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':
    main()
