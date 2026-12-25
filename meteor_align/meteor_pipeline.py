"""Detect first, reuse/solve astrometry, map candidate selections, preserve originals."""
from .i18n import tr
from pathlib import Path
import copy,json,time
import numpy as np,cv2
from PIL import Image,ImageDraw
from .material_usage import enabled
from .project import signature,save_project
from .meteor_detect import detect,VERSION
from .astrometry import model_current,mapping_factory

from .storage import cache_task


@cache_task()
def run(project,out,progress=lambda s:None,cancelled=lambda:False,on_frame=lambda p:None,*,write_previews=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);p=copy.deepcopy(project);started=time.monotonic()
    targets=[i for i in p['sources'] if enabled(i,'meteor')]
    for n,item in enumerate(targets):
        if cancelled():break
        progress(tr("自动标记 {n}/{v1}：{v2}", n=n, v1=len(targets), v2=item['id']))
        try:
            old=item.get('meteor_detection',{})
            if old.get('version')==VERSION and old.get('input_signature')==signature(item['path']) and old.get('status')!='failed':r=old
            else:r=detect(item['path']);item['polygons']=[]
            item['meteor_detection']=r
            from .detail_cache import read_pixels
            data=None
            for c in r['candidates'] if write_previews else ():
                preview=out/(item['id']+'-'+c['id']+'.jpg')
                if c.get('preview') and Path(c['preview']).is_file():continue
                if data is None:data=read_pixels(item['path'])
                q=np.asarray(c['polygon']);lo=np.maximum(0,np.floor(q.min(0)-60).astype(int));hi=np.minimum([data.shape[1],data.shape[0]],np.ceil(q.max(0)+61).astype(int))
                crop=data[lo[1]:hi[1],lo[0]:hi[0],:3];scale=65535 if crop.dtype==np.uint16 else 255
                rgb=np.uint8(np.clip((crop.astype(float)/scale)**.45*255,0,255));im=Image.fromarray(rgb);draw=ImageDraw.Draw(im);poly=[tuple(x) for x in q-lo];draw.line(poly+[poly[0]],fill='#60cdff',width=3);im.thumbnail((900,600));im.save(preview);c['preview']=str(preview.resolve())
        except Exception as e:item['meteor_detection']=dict(status='failed',label=tr('检测失败'),error=str(e),candidates=[])
        save_project(out/'project.json',p);on_frame(copy.deepcopy(p));progress(tr("自动标记 {v0}/{v1} 完成", v0=n + 1, v1=len(targets)))
    if cancelled():return p
    missing=[i for i in targets if i.get('meteor_detection',{}).get('candidates') and not model_current(i.get('astrometry'),i['path'])]
    if missing:
        try:
            from .sky_hint import initial_settings
            from .catalog_solver import run_catalog_job
            solve=copy.deepcopy(p)
            for item in solve['sources']:
                item['enabled']=model_current(item.get('astrometry'),item['path']) or any(i['id']==item['id'] for i in missing)
                if item['enabled'] and item.get('content_role','unclassified')=='unclassified':item['content_role']='sky'
            settings=initial_settings(solve);settings.update(independent=True,reuse_existing=True,batch_neighbors=True,include_mixed=True)
            def receive(index,record,row):
                if index>=0:
                    p['sources'][index]['last_catalog_solve']=row
                    if record:p['sources'][index]['astrometry']=record
                    save_project(out/'project.json',p)
            run_catalog_job(solve,settings,out/'solve',receive,progress,cancelled)
        except Exception as e:
            for item in missing:item['meteor_detection']['alignment_error']=str(e)
    if cancelled():return p
    for item in targets:
        candidates=item.get('meteor_detection',{}).get('candidates',[])
        if not candidates:continue
        try:
            mapper=mapping_factory(p)(item)
            for c in candidates:
                mapped=mapper.forward(c['polygon'])
                if not np.isfinite(mapped).all():raise ValueError(tr('选区映射无效，需重新定位该照片'))
                c['mapped_polygon']=mapped.tolist()
            item['meteor_detection'].pop('alignment_error',None);item['status']=tr('已自动对齐，候选待确认')
        except Exception as e:item['meteor_detection']['alignment_error']=str(e)
    p['meteor_pipeline']=dict(elapsed_seconds=round(time.monotonic()-started,2),version=VERSION,output=str(out.resolve()))
    save_project(out/'project.json',p);on_frame(copy.deepcopy(p));return p

def apply_candidates(project):
    for item in project['sources']:
        if not enabled(item,'meteor'):continue
        r=item.get('meteor_detection',{})
        item['polygons']=[c['polygon'] for c in r.get('candidates',[]) if c.get('status')=='accepted' and not r.get('alignment_error')]
        if r.get('status')=='candidates':r['label']=tr("采用 {v0} 个自动选区", v0=len(item['polygons']))
