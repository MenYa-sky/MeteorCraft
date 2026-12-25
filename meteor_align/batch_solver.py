from .i18n import tr
from .image_input import INPUT_VERSION, validate_page
tr("""整批协同定位：复用种子、邻近优先、其他参考、成功后循环传播。""")
from pathlib import Path
from datetime import datetime
import json
import tifffile
from PIL import Image
from .catalog_failure import CatalogSolveFailure
from .project import save_project
from .astrometry import model_current
from .material_roles import role_of
from .sky_region import make_sky_region, calibration_region, limited_sky_notice, RECOVERY_METHOD


# Failure reasons are saved in the project journal and matched by substring, so match both languages.
PRECISION_MARKERS = ('保留星未通过', 'Held-out stars failed')
EDGE_MARKERS = ('广角边缘独立保留星覆盖不足', 'Wide-angle edge held-out coverage insufficient')
OVERLAP_FALLBACK_METHOD = '可靠重叠参考'
OVERLAP_FALLBACK_VERSION = 'wide-overlap-fallback-v1'
PROFILE_FALLBACK_METHOD = '同镜头物理预测'
PROFILE_FALLBACK_VERSION = 'wide-profile-prediction-v1'


def frame_metadata(path):
    with tifffile.TiffFile(path) as image:
        try:meta=json.loads(image.pages[0].description or '{}')
        except (ValueError,TypeError):meta={}
    if not isinstance(meta,dict):meta={}
    if not meta.get('capture_time'):
        with Image.open(path) as image:
            exif=dict(image.getexif());exif.update(image.getexif().get_ifd(34665))
        meta.update(capture_time=str(exif.get(36867,'')),camera=str(exif.get(272,'')),focal_mm=str(exif.get(37386,'')))
    with Image.open(path) as image:
        exif=image.getexif().get_ifd(34665)
        try:
            focal=float(exif.get(37386,meta.get('focal_mm',0)));equiv=float(exif.get(41989,0))
            if focal>0 and equiv>0:meta['sensor_width_mm']=36*focal/equiv
        except (ValueError,TypeError):pass
    try:meta['time_seconds']=datetime.strptime(meta['capture_time'],'%Y:%m:%d %H:%M:%S').timestamp()
    except (ValueError,KeyError):meta['time_seconds']=None
    return meta


def run_batch_job(project,settings,output,on_result,progress,cancelled,solver_class):
    import hashlib,time,copy
    import numpy as np
    from .project import signature
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    items=project['sources'];known={};pending=[];solvers={};masks={};regions={};metadata={};finished=set()
    started=time.monotonic();current={'id':None,'start':started};journal=project.setdefault('auto_attempts_v2',{})
    report=dict(status='running',settings=settings,results=[],attempts=[],cached_attempts=0,timings=[],step_timings=[],started_at=datetime.now().isoformat())
    attempted_references = {}
    total=sum(i.get('enabled',True) and role_of(i) in ('sky','mixed') for i in items)
    def write():save_project(output/'solve-result.json',report)
    last_step={'time':started,'id':None,'message':tr('初始化')}
    def event(message='',state='processing',i=None):
        now=time.monotonic()
        if now-last_step['time']>.01:report['step_timings'].append(dict(id=last_step['id'],step=last_step['message'],seconds=round(now-last_step['time'],3)))
        last_step.update(time=now,id=items[i]['id'] if i is not None else current['id'],message=message)
        progress('@@FLOW '+json.dumps(dict(stage=tr('定位'),id=items[i]['id'] if i is not None else current['id'],state=state,
            message=message,done=len(finished),total=total,solved=len(known),elapsed=round(time.monotonic()-started,1),
            item_elapsed=round(time.monotonic()-current['start'],1)),ensure_ascii=False))
    def check():
        if cancelled():raise InterruptedError(tr('任务已停止，已完成结果保留'))
    def emit(i,record,status,**extra):
        row=dict(id=items[i]['id'],status=status,**extra);report['results'].append(row)
        items[i]['last_catalog_solve']=row;on_result(i,record,row);finished.add(i)
        event({'solved':tr('定位完成'),'reused':tr('已复用有效定位'),'failed':tr('自动处理已结束，需查看原因'),'skipped':tr('等待确认类型')}.get(status,status),status,i);write()
    def accept(i,record,method):
        if i in regions:record['sky_region']=regions[i]
        known[i]=record;items[i]['astrometry']=record
        if items[i].pop('_provisional_sky',False):items[i]['role_confirmed_by']='automatic_star_validation'
        if i in pending:pending.remove(i)
        notice=limited_sky_notice(record.get('sky_region'))
        emit(i,record,'solved',method=method,validation=record.get('validation'),
             **({'reason':notice} if notice else {}))
    def key(i,method,j=None,profile=None):
        local={k:solvers[i].settings.get(k) for k in ('date','focal_mm','sensor_width_mm','max_centroid_stars','centroid_method')}
        from .seed_match import SEED_VERSION
        from .sequence_seed import VERSION
        region=regions.get(i,{})
        source_signature = signature(items[i]['path']) if profile is None else profile.target_signature
        data=['auto-v3',INPUT_VERSION,SEED_VERSION,VERSION,source_signature,region.get('mask_sha256'),method,local]
        version=getattr(solvers[i], 'wide_association_version', None)
        if version:data.append(version)
        if region.get('method')==RECOVERY_METHOD:data.append(RECOVERY_METHOD)
        if j is not None:
            reference_signature = signature(items[j]['path']) if profile is None else profile.reference_signature
            data += [reference_signature, known[j].get('origin'), known[j].get('validation')]
        if method=='地景辅助星表验证':
            from .terrain_seed import VERSION as TERRAIN_VERSION
            data += [TERRAIN_VERSION,sorted((items[k]['id'],v.get('origin')) for k,v in known.items())]
        if method==OVERLAP_FALLBACK_METHOD:
            data += [OVERLAP_FALLBACK_VERSION, known[j].get('payload'), known[j].get('sky_region')]
        if profile is not None:
            data += [PROFILE_FALLBACK_VERSION, known[j].get('payload'), known[j].get('sky_region'),
                     profile.record['image_signature'], profile.record.get('origin'), profile.record['payload']]
        if method=='hint':data += [settings.get('hint_regions'),settings.get('ra_deg'),settings.get('dec_deg'),settings.get('search_radius_deg')]
        return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    def attempt(i,method,action,j=None,profile=None):
        check();token=key(i,method,j,profile)
        if j is not None and method != OVERLAP_FALLBACK_METHOD:
            attempted_references.setdefault(i, set()).add(j)
        if token in journal and journal[token].get('status')=='failed':
            report['cached_attempts']+=1;return False
        title={'blind':tr('自动识别初始星场'),'hint':tr('按新增天区提示搜索')}.get(method,tr(method))
        current.update(id=items[i]['id'],start=time.monotonic());event(tr('正在')+title+(tr('，参考 ')+items[j]['id'] if j is not None else ''),i=i)
        failure_flags = ()
        try:
            record=action(token);accept(i,record,method);status='solved';reason=''
        except InterruptedError:raise
        except Exception as error:
            status='failed';reason=str(error)
            if isinstance(error, CatalogSolveFailure):
                failure_flags = error.flags
        row=dict(input_version=INPUT_VERSION,source=i,reference=j,method=method,status=status,reason=reason,seconds=round(time.monotonic()-current['start'],2))
        if failure_flags:
            row['failure_flags'] = failure_flags
        if profile is not None:
            row['profile_source'] = profile.source_id
        journal[token]=dict(id=items[i]['id'],**row);report['attempts'].append(row);report['timings'].append(row);write()
        # Persist both successes and failures, including cancellation between frames.
        save_project(output/'attempt-state.json',journal)
        if status=='failed':event(tr('等待备用方法：')+reason,'retry',i)
        return status=='solved'
    def rank(i,j):
        a,b=metadata[i],metadata[j]
        dt=abs(a['time_seconds']-b['time_seconds']) if a.get('time_seconds') is not None and b.get('time_seconds') is not None else float('inf')
        return dt,abs(i-j)
    def pair_seed(i, j):
        from .seed_match import match_seed
        relative, match = match_seed(items[i]['path'], items[j]['path'], source_mask=masks.get(i), reference_mask=masks.get(j))
        state = solvers[i].state_from_model(known[j], items[j]['path'], sky_mask=masks.get(j))
        return relative, state, match
    def pair(i,j,method,token,seed=None):
        solver=solvers[i];solver.fixed_profile_record=(known[j],items[j]['path']) if method=='共享镜头精修' else None
        relative,state,_=pair_seed(i,j) if seed is None else seed
        return solver.solve(items[i]['path'],output/token,seed_state=state,reference_path=items[j]['path'],seed_only=True,relative_matrix=relative)[0]
    def propagate():
        # Cheap matching can traverse the graph; expensive precision failures are
        # retried only with a materially different model, never an endless loop.
        while pending:
            changed=False
            for i in list(pending):
                refs=sorted(known,key=lambda j:rank(i,j))
                precision=0
                for j in refs:
                    if attempt(i,'相邻星空匹配',lambda token:pair(i,j,'相邻星空匹配',token),j):changed=True;break
                    last=journal.get(key(i,'相邻星空匹配',j),{})
                    if any(m in last.get('reason','') for m in PRECISION_MARKERS):
                        precision+=1
                        if attempt(i,'共享镜头精修',lambda token:pair(i,j,'共享镜头精修',token),j):changed=True;break
                        if precision>=2:break
            if not changed:break
    def sequence_propagate():
        # Infer regular capture sequences from measured poses, not filenames or a
        # hard-coded angular increment. Every candidate still passes solve().
        from .sequence_seed import hypotheses,refine
        for i in list(pending):
            check()
            for _,anchors,rotation,anchor in hypotheses(items,known,metadata,i):
                solver=solvers[i];solver.fixed_profile_record=None
                def sequence_action(token):
                    state=refine(solver,items[i]['path'],rotation,known[anchor],items[anchor]['path'])
                    record=solver.solve(items[i]['path'],output/token,initial_state=state)[0]
                    record['seed_provenance']=dict(method='measured_sequence',anchors=[items[j]['id'] for j in anchors],scope='candidate only; independently star validated')
                    return record
                if attempt(i,tr('序列姿态候选 ')+','.join(map(str,anchors)),sequence_action,anchor):break
        propagate()
    def overlap_fallback():
        for i in list(pending):
            check()
            if not getattr(solvers[i], 'wide_association_version', None):
                continue
            source = Path(items[i]['path'])
            current.update(id=items[i]['id'], start=time.monotonic())
            event(tr('衡量未尝试参考的天空重叠'), i=i)
            candidates = []
            for j in sorted(known):
                check()
                if j in attempted_references.get(i, ()) or any(
                        key(i, method, j) in journal for method in ('相邻星空匹配', '共享镜头精修')):
                    continue
                record = known[j]
                validation = record.get('validation') or {}
                p95, worst, heldout = (validation.get(key) for key in ('p95_px', 'max_px', 'heldout'))
                if (not all(isinstance(value, (int, float)) and np.isfinite(value) for value in (p95, worst, heldout))
                        or p95 > 3 or worst > 8 or heldout < 12):
                    continue
                try:
                    if source.samefile(items[j]['path']):
                        continue
                    seed = pair_seed(i, j)
                except (OSError, ValueError) as error:
                    evidence = dict(reference=items[j]['id'], reason=str(error))
                    if isinstance(error, CatalogSolveFailure):
                        evidence['failure_flags'] = error.flags
                    candidates.append((j, None, evidence))
                    continue
                score = seed[2]['inliers']
                candidates.append((j, seed, dict(reference=items[j]['id'], inliers=score,
                                                  signature=signature(items[j]['path']), model=record.get('origin'))))
            check()
            candidates.sort(key=lambda row: (-row[2].get('inliers', 0), row[0]))
            selected = candidates[0] if candidates and candidates[0][1] is not None else None
            report.setdefault('overlap_fallback', {})[items[i]['id']] = dict(
                version=OVERLAP_FALLBACK_VERSION, candidates=[row[2] for row in candidates],
                selected=selected[2]['reference'] if selected else None)
            write()
            if selected:
                j, seed, _ = selected
                attempt(i, OVERLAP_FALLBACK_METHOD, lambda token: pair(i,j,OVERLAP_FALLBACK_METHOD,token,seed), j)
    def profile_fallback():
        from .wide_profile import (
            WideProfilePrior, compatible_optics, not_same_source, optical_identity, training_footprint, wide_validated,
        )
        optics, footprints = {}, {}

        def source_optics(index):
            path = items[index]['path']
            before = signature(path)
            if index not in optics or optics[index][0] != before:
                identity = optical_identity(path, metadata[index])
                if signature(path) != before:
                    raise ValueError(tr('读取镜头先验时源图像已变化'))
                optics[index] = (before, identity)
            return optics[index]

        def group(index):
            return items[index].get('group_id') or 'ungrouped'

        for i in list(pending):
            check()
            if not getattr(solvers[i], 'wide_association_version', None):
                continue
            reference = None
            for j in sorted(known, key=lambda j: (*rank(i,j), j)):
                if group(i) != group(j):
                    continue
                check()
                if not wide_validated(known[j]) or not model_current(known[j], items[j]['path']):
                    continue
                try:
                    if not not_same_source(items[i], items[j]):
                        continue
                except OSError:
                    continue
                if any(
                    journal.get(key(i, method, j), {}).get('status') == 'failed'
                    and any(marker in journal[key(i, method, j)]['reason']
                            for marker in PRECISION_MARKERS + EDGE_MARKERS)
                    for method in ('相邻星空匹配', OVERLAP_FALLBACK_METHOD)
                ):
                    reference = j
                    break
            if reference is None:
                continue
            try:
                target_signature, target_optics = source_optics(i)
            except (OSError, TypeError, ValueError):
                continue
            candidates = []
            for j in sorted(known):
                check()
                if group(i) != group(j):
                    continue
                try:
                    if not not_same_source(items[i], items[j]):
                        continue
                    if j not in footprints:
                        footprints[j] = training_footprint(items[j], known[j])
                    footprint = footprints[j]
                    if footprint is None:
                        continue
                    candidate_signature, candidate_optics = source_optics(j)
                    if candidate_signature == known[j]['image_signature'] and compatible_optics(target_optics, candidate_optics):
                        candidates.append((j, footprint))
                except (KeyError, OSError, TypeError, ValueError):
                    continue
            check()
            if not candidates:
                continue
            candidates.sort(key=lambda row: (-row[1], items[row[0]]['id']))
            profile_index = candidates[0][0]
            prior = WideProfilePrior(items[profile_index]['id'], items[profile_index]['path'], known[profile_index],
                                     target_signature, known[reference]['image_signature'])
            report.setdefault('profile_fallback', {})[items[i]['id']] = dict(
                version=PROFILE_FALLBACK_VERSION,
                candidates=[dict(id=items[index]['id'], training_footprint=area) for index, area in candidates],
                selected=items[profile_index]['id'], reference=items[reference]['id'],
                image_signature=prior.record['image_signature'], model=prior.record.get('origin'),
                target_signature=prior.target_signature, reference_signature=prior.reference_signature)
            write()

            def solve_with_profile(token):
                if (signature(items[i]['path']) != prior.target_signature
                        or not model_current(known[reference], items[reference]['path'])
                        or not model_current(prior.record, prior.path)):
                    raise ValueError(tr('同镜头先验验证所需的源图像已变化'))
                relative, state, _ = pair_seed(i, reference)
                check()
                return solvers[i].solve(items[i]['path'], output/token,
                    seed_state=state, reference_path=items[reference]['path'], seed_only=True,
                    relative_matrix=relative, profile_prediction_source=prior)[0]

            attempt(i, PROFILE_FALLBACK_METHOD, solve_with_profile, reference, prior)

    write()
    try:
        for i,item in enumerate(items):
            check()
            if not item.get('enabled',True):continue
            if role_of(item) not in ('sky','mixed'):continue
            current.update(id=item['id'],start=time.monotonic());event(tr('检查已有定位与天空区域'),i=i)
            try:
                with tifffile.TiffFile(item['path']) as image:validate_page(image.pages[0])
                metadata[i]=frame_metadata(item['path'])
                region_input=item.get('calibration_sky_region')
                old=item.get('astrometry') or {}
                if settings.get('reuse_existing',True) and model_current(old,item['path']) and old.get('region_input')==region_input:
                    if (old.get('sky_region') or {}).get('method')==RECOVERY_METHOD:
                        masks[i]=calibration_region(item)
                    known[i]=old
                    notice=limited_sky_notice(old.get('sky_region'))
                    emit(i,old,'reused',**({'reason':notice} if notice else {}));continue
                mixed=role_of(item)=='mixed' or item.get('sky_edge_exclusion_required',False)
                if mixed:
                    masks[i],regions[i]=make_sky_region(item['path'],region_input,
                                                       allow_recovery=not item.get('_provisional_sky',False))
                    if regions[i].get('method')==RECOVERY_METHOD:
                        report.setdefault('sky_region_candidates',{})[item['id']]=regions[i]
                        event(tr('使用顶部连通天空候选，仍需独立星表验证'),i=i)
                local=dict(settings,max_centroid_stars=int(settings.get('max_centroid_stars',1200)))
                if metadata[i].get('time_seconds') is not None:local['date']=metadata[i]['capture_time'][:10].replace(':','-')
                try:local['focal_mm']=float(metadata[i]['focal_mm'])
                except (ValueError,KeyError,TypeError):pass
                solvers[i]=solver_class(local,lambda message:event(message),cancelled);solvers[i].sky_mask=masks.get(i)
                solvers[i].region_input=region_input;pending.append(i)
            except InterruptedError:raise
            except Exception as error:emit(i,None,'failed',reason=str(error))
        # Recovered masks were checked before reuse; load the other regional references as before.
        for j in known:
            if j not in masks and known[j].get('sky_region'):
                masks[j],regions[j]=make_sky_region(items[j]['path'],items[j].get('calibration_sky_region'))
        sequence_propagate()
        seed_attempts=0
        for i in sorted(list(pending),key=lambda j:(role_of(items[j])!='sky',j)):
            if i not in pending:continue
            if seed_attempts>=4:break
            solver=solvers[i];solver.fixed_profile_record=None
            # Separate blind and hinted attempts: supplying a new hint must not
            # cause the previous blind search or neighbor pairs to run again.
            for method in ('hint','blind') if settings.get('hint_search_enabled') else ('blind',):
                if i not in pending:break
                original=solver.settings
                solver.settings=dict(original,blind_enabled=method=='blind',hint_search_enabled=method=='hint')
                try:
                    token=key(i,method)
                    if token not in journal:seed_attempts+=1
                    if attempt(i,method,lambda token:solver.solve(items[i]['path'],output/token)[0]):propagate()
                finally:solver.settings=original
        sequence_propagate()
        for terrain_round in range(2):
            before_terrain=len(known)
            if pending and any(role_of(items[i])=='mixed' for i in known) and any(key(i,'地景辅助星表验证') not in journal for i in pending):
                from .terrain_seed import terrain_states,VERSION as TERRAIN_VERSION
                try:
                    current.update(id=None,start=time.monotonic())
                    event(tr('建立地景重叠辅助定位；仍需星表独立验证'))
                    # Use only the models accepted by this run as orientation anchors.
                    terrain_items=[dict(v,astrometry=known.get(i)) for i,v in enumerate(items)]
                    terrain_key=hashlib.sha256(json.dumps([TERRAIN_VERSION,[(signature(v['path']),v.get('enabled',True),v.get('content_role'),v.get('calibration_sky_region'),(v.get('astrometry') or {}).get('origin')) for v in terrain_items]],sort_keys=True).encode()).hexdigest()
                    cached_terrain=project.get('terrain_seed_cache',{})
                    if cached_terrain.get('key')==terrain_key:
                        states={name:(v[0],np.asarray(v[1])) for name,v in cached_terrain.get('states',{}).items()}
                    else:
                        states=terrain_states(dict(project,sources=terrain_items),output,progress,cancelled)
                        project['terrain_seed_cache']=dict(key=terrain_key,states={name:[v[0],v[1].tolist()] for name,v in states.items()})
                    for i in list(pending):
                        if i not in pending or items[i]['id'] not in states:continue
                        solver=solvers[i];state=states[items[i]['id']];solver.fixed_profile_record=None
                        def solve_terrain(token):
                            return solver.solve(items[i]['path'],output/token,initial_state=state)[0]
                        if attempt(i,'地景辅助星表验证',solve_terrain):propagate()
                except InterruptedError:raise
                except Exception as error:report['terrain_error']=str(error);event(tr('地景辅助未通过：')+str(error))
            if len(known)==before_terrain:break
        overlap_fallback()
        profile_fallback()
        for i in pending:
            reasons=[v['reason'] for v in journal.values() if v.get('id')==items[i]['id'] and v.get('input_version')==INPUT_VERSION and v.get('reason')]
            reason=next((v for v in reversed(reasons) if any(m in v for m in PRECISION_MARKERS)),reasons[-1] if reasons else tr('尚未找到可用定位参考，本轮初始星场搜索已结束；可补充大致天区或指定参考照片'))
            emit(i,None,'failed',reason=reason+tr('；已有方法已尝试，不会在无新信息时重复运行'))
        report['status']='completed_with_failures' if any(r['status']=='failed' for r in report['results']) else 'completed'
    except InterruptedError as error:report.update(status='cancelled',reason=str(error))
    except Exception as error:report.update(status='failed',reason=str(error))
    report['finished_at']=datetime.now().isoformat()
    report['elapsed_seconds']=round(time.monotonic()-started,2);write();return report
