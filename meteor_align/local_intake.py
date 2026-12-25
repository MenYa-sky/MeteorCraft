"""自动补齐待分类素材与有种子的缺失校准；无可靠初值时列入人工队列。"""
from .i18n import tr
from pathlib import Path
import copy,json
from .project import load_project,save_project
from .astrometry import model_current
from .batch_solver import frame_metadata
from .auto_classify import classification_for
from .local_prepare import inspect_project


from .storage import cache_task


@cache_task()
def assist(project_path,output,progress=print):
    import time
    started=time.monotonic()
    out=Path(output);out.mkdir(parents=True,exist_ok=True);project=copy.deepcopy(load_project(project_path));notes=[]
    save_project(out/'prepared-input.json',project)
    for position,item in enumerate(project['sources']):
        progress('@@FLOW '+json.dumps(dict(stage=tr('分类'),id=item['id'],state='processing',message=tr('检查分类，疑难项稍后用星表复核'),done=position,total=len(project['sources']),solved=0),ensure_ascii=False))
        if not item.get('enabled',True) or item.get('content_role','unclassified')!='unclassified' or item.get('role_confirmed_by')=='user':continue
        progress(tr('检查待分类素材：')+item['id'])
        try:
            result=classification_for(item);item['classification_suggestion']=result
            role=result['suggested_role'];validation=item.get('astrometry',{}).get('validation',{});seg=result.get('segmentation',{})
            # 已独立检验的真实星表匹配比缩略图亮点计数更强，但仍用区域模型排除地景。
            verified=(model_current(item.get('astrometry'),item['path']) and validation.get('heldout',0)>=30 and validation.get('p95_px',999)<=3 and validation.get('max_px',999)<=8 and validation.get('coverage_fraction',0)>=.3)
            if role=='unclassified' and verified and seg.get('sky_fraction',0)>.005 and seg.get('uncertain_fraction',1)<.15:
                role='sky' if seg['sky_fraction']>.97 and seg['ground_fraction']<.005 else 'mixed'
                result.update(suggested_role=role,confidence='中',reason=result['reason']+tr('；独立星表检验支持含天空，结合区域模型确定地景处理'))
            if role in ('sky','mixed') and result.get('method')=='skyseg-and-stars-v3' and result.get('confidence')=='中' and not result.get('model_error'):
                item['content_role']=role;item['role_confirmed_by']='automatic_intake'
                if result.get('sky_edge_exclusion_suggested'):item['sky_edge_exclusion_required']=True
            else:notes.append(dict(id=item['id'],reason=tr('分类证据不足，保留待确认；不能默认当作纯地景')))
        except (OSError,ValueError) as e:notes.append(dict(id=item['id'],reason=str(e)))
        save_project(out/'prepared-input.json',project)
    progress('@@FLOW '+json.dumps(dict(stage=tr('分类'),id=None,state='completed',message=tr('分类初筛结束，疑难照片继续定位复核'),done=len(project['sources']),total=len(project['sources']),solved=0),ensure_ascii=False))
    provisional=[]
    for item in project['sources']:
        if item.get('enabled',True) and item.get('content_role')=='unclassified' and item.get('role_confirmed_by')!='user':
            evidence=item.get('classification_suggestion',{})
            if not evidence.get('requires_review') and (evidence.get('star_candidates',0)>=3 or evidence.get('segmentation',{}).get('sky_fraction',0)>.005):
                item['content_role']='mixed' if evidence.get('segmentation',{}).get('ground_fraction',0)>.005 else 'sky'
                item['_provisional_sky']=True;provisional.append(item)
    items=[i for i in project['sources'] if i.get('enabled',True) and i.get('content_role') in ('sky','mixed')]
    missing=[i for i in items if not model_current(i.get('astrometry'),i['path'])]
    seed=next((i for i in items if model_current(i.get('astrometry'),i['path']) and i['astrometry'].get('solver_settings')),None)
    settings=None
    if missing:
        from .sky_hint import initial_settings
        try:
            settings=initial_settings(project)
            settings.setdefault('max_centroid_stars',1200)
        except ValueError as error:notes.append(dict(reason=str(error)))
    if missing and settings:
        project['catalog_solver_settings']=settings
        progress(tr('利用有效定位补齐：相邻优先，其余参考备用') if seed else tr('自动定位新素材：先识别初始星场，再匹配相邻照片'))
        from .catalog_solver import run_catalog_job
        def receive(index,record,row):
            project['sources'][index]['last_catalog_solve']=row
            if record is not None:project['sources'][index]['astrometry']=record
            if row['status']!='reused':save_project(out/'prepared-input.json',project)
        report=run_catalog_job(project,settings,out/'solve',receive,progress)
        save_project(out/'calibration-summary.json',report)
    elif missing:notes.append(dict(reason=tr('拍摄参数不全，请补充相机画幅、焦距或日期后继续自动定位；无需导入旧模型。'),ids=[i['id'] for i in missing]))
    for item in provisional:
        item.pop('_provisional_sky',None)
        if model_current(item.get('astrometry'),item['path']):item['role_confirmed_by']='automatic_star_validation'
        else:item['content_role']='unclassified'
    audit=inspect_project(project)
    from .flow_state import identity
    project['auto_last_run']=dict(identity=identity(project),ready=audit['ready'],elapsed_seconds=round(time.monotonic()-started,2))
    save_project(out/'prepared-input.json',project)
    save_project(out/'review-queue.json',dict(rows=[r for r in audit['rows'] if r['problems']],issues=audit['issues'],notes=notes))
    result=dict(status='completed',ready=audit['ready'],project=str((out/'prepared-input.json').resolve()),review_queue=str((out/'review-queue.json').resolve()),scope='automatic classification, offline initial solve and validated neighbor propagation; unresolved items retained')
    save_project(out/'job.json',result);return result
