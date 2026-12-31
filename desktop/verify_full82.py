"""Separate-process real panorama acceptance. Never overwrite an existing delivery."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT
VERSION='cd774feec67772a9fdfb603f47134fdc796a5800'
CASES={
    'auto16':('tiff',16,'srgb','auto'), 'cpu16':('tiff',16,'srgb','cpu'),
    'source16':('tiff',16,'source','auto'), 'tiff8':('tiff',8,'srgb','cpu'),
    'png':('png',8,'srgb','cpu'), 'jpeg':('jpeg',8,'srgb','cpu'),
}


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def originals(doc):
    pano=doc['base']['adopted_pano']
    rows=[row for row in doc['photos'] if row['role']=='pano' and row['enabled']]
    if not rows or [row['id'] for row in rows]!=pano['sources']:raise ValueError('Source order mismatch')
    for row in [*rows,pano,dict(path=pano['geometry'],stamp=pano['geometry_stamp'])]:
        file=Path(row['path']).resolve(strict=True)
        info=file.stat()
        if row['stamp']!=[str(file),info.st_size,info.st_mtime_ns]:raise ValueError(file.name)
    return pano,tuple(Path(row['path']) for row in rows)


def configure(scratch):
    scratch.mkdir(parents=True)
    os.environ.update(METEOR_CACHE_ROOT=str(scratch/'backend'),METEOR_CONFIG_HOME=str(scratch/'config'),
                      METEOR_PROJECT_DATA=str(scratch/'data'),TEMP=str(scratch),TMP=str(scratch),
                      OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',OPENCV_OPENCL_CACHE_ENABLE='0')
    import ctypes
    if os.name=='nt':
        ctypes.WinDLL('msvcp140.dll',winmode=0x0200|0x0800)
        kernel=ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x4000)


def reference(doc,settings,work,directory):
    def git(*args):
        return subprocess.check_output(['git','-c','safe.directory='+BASE.as_posix(),'-C',str(BASE),*args],
                                       creationflags=subprocess.CREATE_NO_WINDOW).strip()
    if git('rev-parse','HEAD').decode()!=VERSION or git('status','--porcelain','--','meteor_align','src'):
        raise ValueError('Expected clean v1.3.1')
    launch=time.perf_counter()
    sys.path[:0]=[str(BASE/'src'),str(BASE)]
    from meteor_align import desktop_stitch as stitch,panorama_output,formal_workspace
    from meteor_align.export_progress import ExportProgress
    if 'local_chart' in sys.modules or Path(stitch.__file__).resolve().parent!=BASE/'meteor_align':
        raise RuntimeError('Engine isolation failed')
    pano,paths=originals(doc)
    data=Path(pano['geometry']).read_bytes()
    native=pano['native']
    options=panorama_output.normalize(settings)
    output=directory/panorama_output.filename(options)
    estimates=stitch.export_requirements(data,native,options)
    progress=[]
    def report(n,total,text):
        progress.append([round(time.perf_counter()-start,3),n,text])
        print(*progress[-1],flush=True)
    timings={}
    from contextlib import nullcontext
    tracing=nullcontext()
    if os.environ.get('MC_EXPORT_PROFILE')=='1':
        sys.path.append(str(ROOT/'desktop'))
        from export_metrics import phases
        tracing=phases(timings)
    with tracing, formal_workspace.workspace(output,work,*estimates) as (folder,stage):
        start=time.perf_counter()
        stitch.render_export(paths,data,native,options,folder,stage,ExportProgress(report),lambda:False,timings=timings)
        end=time.perf_counter()
        originals(doc)
        stage.rename(output)
    timings.update(prepare_s=start-launch,render_s=end-start,total_s=time.perf_counter()-launch)
    return dict(file=str(output),progress=progress,estimates=estimates,timings=timings,options=options)


def lab(doc,settings,work,directory,*,eco=False):
    from types import SimpleNamespace
    bundle=ROOT/'dist'/'MeteorCraft-1.4.0-win64'/'payload'
    packaged=Path(sys.executable).is_relative_to(bundle)
    sys.path.insert(0,str((bundle if packaged else ROOT)/'desktop'))
    import processing,real_export
    if packaged and processing.ENGINE!=bundle/'runtime'/'engine':
        raise RuntimeError('Packaged engine unavailable')
    doc['output'].update(preset=1,include=['base'],scale=2,panorama=settings)
    jobs=[]
    def submit(kind,**kwargs):
        if eco:
            from unittest.mock import patch
            import preferences
            policy=dict(preferences.read(),performance_mode='eco')
            with patch.object(preferences,'read',return_value=policy):
                jobs.append(processing.Job(kind,doc,**kwargs))
        else:
            jobs.append(processing.Job(kind,doc,**kwargs))
    host=SimpleNamespace(doc=doc,task=None,submit=submit,destination=directory,_panorama_work_parent=work)
    launch=time.perf_counter()
    if not real_export.publish_panorama(host):raise ValueError('No panorama')
    job,=jobs
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(int(job.process._handle)),0x4000)
    start=time.perf_counter()
    progress=[]
    while job.process.poll() is None:
        status=job.progress()
        if not progress or status!=progress[-1][-1]:
            progress.append([round(time.perf_counter()-start,3),status])
            print(*progress[-1],flush=True)
        time.sleep(.08)
    end=time.perf_counter()
    print('job',job.id,'worker',round(end-start,3),flush=True)
    result=job.finish()
    finish=time.perf_counter()-end
    if not packaged:
        processing.validate(result)
    record=real_export.panorama_result(result)
    manifest=json.loads((Path(record['directory'])/'manifest.json').read_bytes())
    if record!=dict(manifest,directory=record['directory']):raise ValueError('Manifest mismatch')
    item,=record['files']
    output=Path(record['directory'])/item['path']
    accepted=digest(output)
    if output.parent!=directory/job.id or accepted!=item['sha256'] or output.stat().st_size!=item['bytes']:
        raise ValueError('Published output verification failed')
    originals(result)
    timing=job.folder/'encoding.json'
    timings=json.loads(timing.read_bytes()) if timing.exists() else {}
    if 'start' in timings:
        timings.update(prepare_s=timings.pop('start')-launch, entry_s=timings.pop('entered')-launch,
                       total_s=end+finish-launch)
    return dict(file=str(output),progress=progress,job=job.id,worker_s=round(end-start,3),packaged=packaged,
                finish_s=round(finish,5),retained_ready=(processing.STORE/'runs'/job.id/'ready').exists(),
                timings=timings,
                log=(job.folder/'run.log').read_text(encoding='utf8',errors='replace').splitlines(),
                options=record['options'],sha256=accepted)


def run(source,root,version,case):
    doc=json.loads(source.read_bytes())
    pano,paths=originals(doc)
    fmt,bits,color,accel=CASES[case]
    settings=dict(percent=100,width=None,format=fmt,bits=bits,color=color,acceleration=accel,
                  quality=78 if fmt=='jpeg' else 95,background='#274689' if fmt=='jpeg' else '#000000')
    task=version+'-'+case+'-'+uuid4().hex[:10]
    profile=os.environ.get('MC_EXPORT_PROFILE')=='1'
    local=ROOT/'artifacts'/('speed83' if profile else 'full82')
    if version in ('rv131','rv140'):
        work=root/('work-'+task)
        directory=local/'reverse'/task
    elif version in ('v131','v140','pack','final') or (profile and version.isalnum()):
        work=local/'work'
        directory=root/task
    else:raise ValueError('Unknown version')
    receipts=local/'records'
    work.mkdir(parents=True,exist_ok=True)
    receipts.mkdir(parents=True,exist_ok=True)
    configure(ROOT/'.cache'/local.name/task)
    directory.mkdir(parents=True)
    if directory.resolve()!=directory or directory.stat().st_dev==work.stat().st_dev:raise ValueError('Expected a separate volume')
    print(task,pano['native'],settings,flush=True)
    start=time.perf_counter()
    function=reference if version in ('v131','rv131') or version.startswith('ref83') else lab
    record=function(doc,settings,work,directory,**({'eco':True} if version=='eco83' else {}))
    if version in ('pack','final','rv140') and not record['packaged']:
        raise ValueError('Run with the packaged interpreter')
    record.update(case=case,version=version,seconds=round(time.perf_counter()-start,3),native=pano['native'],
                  geometry=digest(Path(pano['geometry'])),sources=[p.name for p in paths])
    output=Path(record['file'])
    if list(work.iterdir()) or list(directory.glob('*.partial')) or record.get('retained_ready'):
        raise ValueError('Unreleased job staging files')
    record.update(bytes=output.stat().st_size,sha256=record.get('sha256') or digest(output),
                  work=str(work),destination=str(directory),work_device=work.stat().st_dev,
                  output_device=directory.stat().st_dev)
    with (receipts/(task+'.json')).open('x',encoding='utf8') as f:
        json.dump(record,f,ensure_ascii=False,indent=2,default=str)
    print(task,'done',record['seconds'],record['bytes'],record['sha256'],flush=True)
    if profile:print(record['timings'],flush=True)


if __name__=='__main__':
    source,root,version,*cases=sys.argv[1:]
    for case in cases:
        if len(cases)==1:run(Path(source).resolve(strict=True),Path(root).absolute(),version,case)
        else:subprocess.run([sys.executable,'-I','-B','-X','utf8','-u',__file__,source,root,version,case],
                            check=True,creationflags=subprocess.CREATE_NO_WINDOW)
