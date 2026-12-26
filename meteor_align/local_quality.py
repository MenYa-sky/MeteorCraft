from .i18n import tr
from .image_input import premultiplied_rgba, read_image
tr("""局部准备的保守地景优化与天空常量颜色协调；不修改星空模型。""")
import copy
from pathlib import Path
import numpy as np,cv2,tifffile
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .scene_graph import camera_rays,angular_errors
from .project import save_project


_GROUND_P95_LIMIT = .18


def _refinement_rule(old, new, converged, shift):
    if not converged or not np.isfinite(shift) or shift > 2:
        return None
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        return None

    previous_failures = old > _GROUND_P95_LIMIT
    current_failures = new > _GROUND_P95_LIMIT
    if np.any(current_failures & ~previous_failures) or np.median(new) > np.median(old):
        return None
    if np.any(new[previous_failures] > old[previous_failures] + 1e-12):
        return None
    if np.max(new) <= max(_GROUND_P95_LIMIT, np.max(old)) and np.all(new <= old + .01):
        return 'per_edge'

    # For a graph with unresolved edges, accept a better overall pose only
    # if its failed edges improve without creating a new or large local error.
    if (
        current_failures.sum() < previous_failures.sum()
        and np.max(new) < np.max(old)
        and np.median(new) < np.median(old)
        and np.all(new[~previous_failures] <= old[~previous_failures] + .03)
    ):
        return 'reduced_conflicts'
    return None


def _refine_rotations(ground,graph):
    result=copy.deepcopy(ground);edges=graph['edges'];ids=sorted({e[k] for e in edges for k in ('source_id','target_id')})
    if not ids:return result,dict(status='skipped',reason=tr('无可优化地景连接'))
    old_checks=ground['checks']
    if [(e['source_id'],e['target_id']) for e in edges]!=[(c['source'],c['target']) for c in old_checks]:
        return result,dict(status='skipped',reason=tr('现有地景保留点与连接顺序不一致'))
    initial={k:np.asarray(ground['poses'][k]) for k in ids};anchor=ground['anchor_id']
    slots={k:i for i,k in enumerate(k for k in ids if k!=anchor)}
    def poses(x):return {k:Rotation.from_rotvec(x[3*slots[k]:3*slots[k]+3]).as_matrix()@r if k in slots else r for k,r in initial.items()}
    degree={k:sum(k in (e['source_id'],e['target_id']) for e in edges) for k in ids}
    def residual(x):
        rr=poses(x);v=[]
        for e in edges:
            weight=np.sqrt(2/max(2,degree[e['source_id']]+degree[e['target_id']]))
            v.extend(weight*Rotation.from_matrix(np.asarray(e['rotation'])@rr[e['source_id']]@rr[e['target_id']].T).as_rotvec())
        # 固定弱先验；只根据训练对应拟合的边旋转优化，不用保留点拟合或调参。
        v.extend(.1*x);return v
    fit=least_squares(residual,np.zeros(3*len(slots)),loss='soft_l1',f_scale=np.deg2rad(.05),max_nfev=100)
    rr=poses(fit.x);checks=[]
    for e in edges:
        errors=angular_errors(camera_rays(e['check_a'],graph['intrinsics']),camera_rays(e['check_b'],graph['intrinsics']),rr[e['target_id']]@rr[e['source_id']].T)
        checks.append(dict(source=e['source_id'],target=e['target_id'],p95_deg=float(np.percentile(errors,95))))
    old=np.array([c['p95_deg'] for c in old_checks])
    new=np.array([c['p95_deg'] for c in checks])
    shift=float(np.rad2deg(np.linalg.norm(fit.x.reshape(-1,3),axis=1)).max())
    rule=_refinement_rule(old,new,fit.success,shift)
    accepted=rule is not None
    published=new if accepted else old
    edge_checks=[
        dict(source=c['source'],target=c['target'],before_p95_deg=float(before),
             candidate_p95_deg=float(candidate),published_p95_deg=float(final))
        for c,before,candidate,final in zip(checks,old,new,published)
    ]
    report=dict(
        status='accepted' if accepted else 'retained_previous',selection_rule=rule,
        max_adjustment_deg=shift,before_max_p95_deg=float(old.max()),after_max_p95_deg=float(new.max()),
        before_median_p95_deg=float(np.median(old)),after_median_p95_deg=float(np.median(new)),
        before_over_018=int((old>_GROUND_P95_LIMIT).sum()),after_over_018=int((new>_GROUND_P95_LIMIT).sum()),
        published_over_018=int((published>_GROUND_P95_LIMIT).sum()),edge_checks=edge_checks,
        scope='fixed training-edge optimization; held-out correspondence acceptance; no stellar calibration changes',
    )
    if accepted:
        result['poses'].update({k:r.tolist() for k,r in rr.items()});result['checks']=checks
    result['refinement']=report
    return result,report


def refine_ground(ground, graph):
    # The previous pose and its publication rule provide the unchanged
    # reference. Only an unresolved graph with complete training is eligible.
    baseline, report = _refine_rotations(ground, graph)
    if report['status'] == 'skipped':
        return baseline, report
    report['rotation_status'] = report['status']
    report['rotation_published_over_018'] = report['published_over_018']
    if not report['published_over_018']:
        report['ray_refinement'] = dict(status='skipped', reason=tr('现有地景检查均已通过'))
        return baseline, report
    edges = graph['edges']
    if not all('train_a' in edge and 'train_b' in edge for edge in edges):
        report['ray_refinement'] = dict(status='skipped', reason=tr('部分连接没有完整的训练对应'))
        return baseline, report

    from .terrain_ray_refinement import fit_terrain_rays
    candidate, detail = fit_terrain_rays(baseline, edges, graph['intrinsics'], _GROUND_P95_LIMIT)
    report['ray_refinement'] = detail
    old = np.asarray([row['p95_deg'] for row in baseline['checks']])
    detail.update(before_over_018=int(np.count_nonzero(old > _GROUND_P95_LIMIT)),
                  before_max_p95_deg=float(old.max()), before_median_p95_deg=float(np.median(old)),
                  published_over_018=int(np.count_nonzero(old > _GROUND_P95_LIMIT)))
    if candidate is None:
        detail['edge_checks'] = [
            dict(source=row['source'], target=row['target'], before_p95_deg=row['p95_deg'],
                 candidate_p95_deg=None, published_p95_deg=row['p95_deg'])
            for row in baseline['checks']
        ]
        return baseline, report
    checks = []
    for edge in edges:
        a, b = edge['source_id'], edge['target_id']
        errors = angular_errors(camera_rays(edge['check_a'], graph['intrinsics']),
                                camera_rays(edge['check_b'], graph['intrinsics']),
                                candidate[b] @ candidate[a].T)
        checks.append(dict(source=a, target=b, p95_deg=float(np.percentile(errors, 95))))
    new = np.asarray([row['p95_deg'] for row in checks])
    converged = detail['converged'] and detail['feasible']
    rule = _refinement_rule(old, new, converged, detail['max_adjustment_deg'])
    # A second refinement cannot compound the pose or per-edge limits
    # already consumed by the rotation-summary stage.
    cumulative = max(
        float(np.rad2deg(Rotation.from_matrix(value @ np.asarray(ground['poses'][name]).T).magnitude()))
        for name, value in candidate.items()
    )
    input_p95 = np.asarray([row['p95_deg'] for row in ground['checks']])
    cumulative_rule = _refinement_rule(input_p95, new, converged, cumulative)
    successful = rule is not None and cumulative_rule is not None
    rejection = (tr('相对于现有发布姿态，完整检查对应未通过原地景发布规则') if rule is None
                 else tr('相对于初始地景姿态，累计改动未通过原地景发布规则'))
    if successful:
        baseline['poses'].update({name: value.tolist() for name, value in candidate.items()})
        baseline['checks'] = checks
        report['status'] = 'accepted'
    published = new if successful else old
    detail.update(
        status='accepted' if successful else 'retained_previous',
        reason=None if successful else detail['reason'] or rejection,
        selection_rule=rule if successful else None,
        cumulative_selection_rule=cumulative_rule, max_cumulative_adjustment_deg=cumulative,
        candidate_over_018=int(np.count_nonzero(new > _GROUND_P95_LIMIT)),
        candidate_max_p95_deg=float(new.max()), candidate_median_p95_deg=float(np.median(new)),
        published_over_018=int(np.count_nonzero(published > _GROUND_P95_LIMIT)),
        edge_checks=[
            dict(source=row['source'], target=row['target'], before_p95_deg=float(before),
                 candidate_p95_deg=float(after), published_p95_deg=float(final))
            for row, before, after, final in zip(checks, old, new, published)
        ],
    )
    for edge_report, final in zip(report['edge_checks'], published):
        edge_report['rotation_published_p95_deg'] = edge_report['published_p95_deg']
        edge_report['published_p95_deg'] = float(final)
    report['published_over_018'] = detail['published_over_018']
    return baseline, report


def sky_offsets(items,canvas,folder,progress=print,ground=None):
    from .astrometry import bound_model
    from .background_balance import solve_offsets
    from .local_matte import sky_matte,strict_sky_sampling
    from .catalog_solver import vectors
    w,h=canvas.size
    yy,xx=np.meshgrid(np.linspace(0,h-1,240),np.linspace(0,w-1,360),indexing='ij')
    sky=canvas.pixel_to_sky_points(np.c_[xx.ravel(),yy.ravel()]);samples=[];masks=[]
    for n,item in enumerate(items):
        progress(tr("{v0}颜色重叠采样 {v1}/{v2}：{v3}", v0=tr('地景') if ground else tr('天空'), v1=n + 1, v2=len(items), v3=item['id']))
        if ground:
            with tifffile.TiffFile(item['path']) as t:sh,sw=t.pages[0].shape[:2]
            from .ground_camera import pixels as ground_pixels
            v=vectors(sky)@np.asarray(ground['poses'][item['id']]).T
            coords=ground_pixels(v,ground,item['id'])
        else:
            model=bound_model(item['astrometry'],item['path']);coords=model.sky_to_pixel_points(sky);sw,sh=model.image_width_px,model.image_height_px
        valid=np.isfinite(coords).all(1)&(coords[:,0]>40)&(coords[:,0]<sw-41)&(coords[:,1]>40)&(coords[:,1]<sh-41)
        coords[~valid]=-1000
        data=read_image(item['path'])
        if data.shape[2] == 4:
            data = premultiplied_rgba(data)
        data=cv2.resize(data,(1200,round(sh*1200/sw)),interpolation=cv2.INTER_AREA);data=cv2.GaussianBlur(data,(0,0),2)
        def sample(a,p):
            values=[]
            for i in range(0,len(p),4096):
                q=p[i:i+4096].astype('float32');v=cv2.remap(a,q[:,0,None],q[:,1,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                values.append(v.reshape(len(q),-1))
            return np.concatenate(values)
        prob=np.load(Path(folder)/(item['id']+'-prob.npy'))
        # 与地物过渡带隔离，避免山体/树木或同源邻近天空成为天空色差样本。
        region=(prob<.2).astype('float32') if ground else sky_matte(prob,item,wide=True)
        m=sample(region,(coords+.5)*np.array(region.shape[::-1])/[sw,sh]-.5)[:,0]
        rgb=sample(data,(coords+.5)*np.array(data.shape[1::-1])/[sw,sh]-.5).astype(float)
        if rgb.shape[1] == 4:
            coverage = rgb[:, 3:]
            valid &= coverage[:, 0] > 0
            rgb = np.divide(rgb[:, :3], coverage, out=rgb[:, :3], where=coverage > 0)
        valid_region=(m>.99) if ground else (m==0 if strict_sky_sampling(item) else m<.01)
        valid&=valid_region&(rgb.min(1)>512)&(rgb.max(1)<62000);samples.append(rgb);masks.append(valid)
    remaining=set(range(len(items)));components=[];offsets=np.zeros((len(items),3))
    while remaining:
        group={min(remaining)};remaining-=group
        while True:
            linked={j for j in remaining if any(np.count_nonzero(masks[i]&masks[j])>=80 for i in group)}
            if not linked:break
            group|=linked;remaining-=linked
        ordered=sorted(group)
        try:
            value,report=solve_offsets([samples[i] for i in ordered],[masks[i] for i in ordered],0)
            offsets[ordered]=value;report['status']='accepted' if len(ordered)>1 else 'isolated'
        except ValueError as error:report=dict(status='skipped',reason=str(error))
        report['ids']=[items[i]['id'] for i in ordered];components.append(report)
    return offsets,dict(components=components,region='ground' if ground else 'sky',scope='bounded constant regional RGB offsets; separate holdout samples; no spatial gradient fit or final colour grading')
