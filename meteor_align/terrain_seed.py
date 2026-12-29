"""Terrain provides an initial orientation only; stars must independently pass."""
import itertools,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .astrometry import model_current
from .batch_solver import frame_metadata
from .catalog_solver import basis
from .scene_graph import image_features,pair_matches,rotation_edge,camera_rays,fit_rotation,angular_errors
from .sky_segment import segment_probability
from .local_scene import solve_ground
from .project import save_project


VERSION = "terrain-denoised-candidates-v3"

def connected_to(anchors, edges):
    connected=set(anchors)
    while True:
        before=len(connected)
        for e in edges:
            if e["source"] in connected or e["target"] in connected:
                connected.update((e["source"],e["target"]))
        if len(connected)==before:return connected

def search_rotation(pair,intrinsics):
    """Coarse search only: never insert this hypothesis into the terrain graph."""
    a=camera_rays(pair['train_a'],intrinsics);b=camera_rays(pair['train_b'],intrinsics)
    r=fit_rotation(a,b)
    for _ in range(3):
        keep=angular_errors(a,b,r)<.5
        if keep.sum()<20:raise ValueError('搜索候选对应支持不足')
        r=fit_rotation(a[keep],b[keep])
    errors=angular_errors(camera_rays(pair['check_a'],intrinsics),camera_rays(pair['check_b'],intrinsics),r)
    score=float(np.percentile(errors,95))
    if len(errors)<6 or not np.isfinite(score) or score>1.:raise ValueError('搜索候选误差过大')
    return r,score

def terrain_states(project,output,progress,cancelled):
    items=project['sources'];features={};intr=[];masks={};anchors=set();diagnostics=[];searches={}
    for i,item in enumerate(items):
        if cancelled():raise InterruptedError('已停止')
        if not item.get('enabled',True):continue
        if model_current(item.get('astrometry'),item['path']):
            if item.get('content_role')=='mixed':anchors.add(i)
            v=item['astrometry']['payload']['camera_calibration_profile']['intrinsics'];intr.append([v['scale_x_px'],v['principal_point_x_px'],v['principal_point_y_px']])
        if item.get('content_role') not in ('mixed','ground'):continue
        try:
            prob=segment_probability(item['path'])
            masks[i]=np.ones_like(prob,dtype='uint8') if item.get('content_role')=='ground' else (prob<.2).astype('uint8')
            features[i]=image_features(item['path'],masks[i])
        except ValueError as error:diagnostics.append(dict(id=item['id'],stage='features',reason=str(error)))
    if not intr or len(masks)<2:return {}
    intrinsics=np.median(intr,axis=0).tolist();edges=[]
    def remember_search(i,j,pair):
        try:r,score=search_rotation(pair,intrinsics)
        except ValueError:return
        for target,ref,relative in ((i,j,r.T),(j,i,r)):
            if target in anchors or ref not in anchors:continue
            if target not in searches or score<searches[target][0]:searches[target]=(score,ref,relative)

    for i,j in sorted(itertools.combinations(features,2),key=lambda ij:abs(ij[0]-ij[1])):
        if cancelled():raise InterruptedError('已停止')
        try:
            pair=pair_matches(features[i],features[j]);remember_search(i,j,pair);rot,validation=rotation_edge(pair,intrinsics)
            edges.append(dict(source=i,target=j,source_id=items[i]['id'],target_id=items[j]['id'],rotation=rot.tolist(),check_a=pair['check_a'].tolist(),check_b=pair['check_b'].tolist(),validation=validation))
        except ValueError as error:diagnostics.append(dict(source=items[i]['id'],target=items[j]['id'],stage='standard',reason=str(error)))
    # A second representation recovers weak/noisy terrain. It is only a seed:
    # the same held-out rotation checks and independent stellar acceptance apply.
    missing=set(masks)-connected_to(anchors,edges)
    if missing:
        progress('地景候选：为未连接照片补充降噪特征')
        refined={}
        for i in masks:
            if cancelled():raise InterruptedError('已停止')
            try:refined[i]=image_features(items[i]['path'],masks[i],width=1200,denoise=True)
            except ValueError as error:diagnostics.append(dict(id=items[i]['id'],stage='denoised_features',reason=str(error)))
        existing={(e['source'],e['target']) for e in edges}
        for i,j in sorted(itertools.combinations(refined,2),key=lambda ij:abs(ij[0]-ij[1])):
            if (i,j) in existing or (i not in missing and j not in missing):continue
            if cancelled():raise InterruptedError('已停止')
            for tolerance in (6.,12.):
                try:
                    pair=pair_matches(refined[i],refined[j],geometric_tolerance=tolerance)
                    remember_search(i,j,pair)
                    rot,validation=rotation_edge(pair,intrinsics)
                    edges.append(dict(source=i,target=j,source_id=items[i]['id'],target_id=items[j]['id'],rotation=rot.tolist(),check_a=pair['check_a'].tolist(),check_b=pair['check_b'].tolist(),validation=validation,method='denoised',geometric_tolerance=tolerance))
                    diagnostics.append(dict(source=items[i]['id'],target=items[j]['id'],stage='denoised',status='accepted',validation=validation))
                    break
                except ValueError as error:diagnostics.append(dict(source=items[i]['id'],target=items[j]['id'],stage='denoised',tolerance=tolerance,reason=str(error)))
    save_project(Path(output)/'terrain-candidates.json',dict(version=VERSION,attempts=diagnostics,unconnected=[items[i]['id'] for i in sorted(set(masks)-connected_to(anchors,edges))]))
    if not edges and not searches:return {}
    from .local_prepare import _save_ground_graph
    graph = dict(intrinsics=intrinsics, edges=edges)
    _save_ground_graph(Path(output) / 'terrain-graph.json', graph, writer=save_project)
    ground=solve_ground(project,graph,output) if edges else dict(anchor_id=items[next(iter(anchors))]['id'],poses={},intrinsics=intrinsics);save_project(Path(output)/'terrain-poses.json',ground)
    t0=frame_metadata(next(i['path'] for i in items if i['id']==ground['anchor_id']))['time_seconds'];states={}
    for item in items:
        if item['id'] not in ground['poses']:continue
        t=frame_metadata(item['path'])['time_seconds']
        if t is None or t0 is None:continue
        rot=np.asarray(ground['poses'][item['id']])@Rotation.from_rotvec([0,0,-2*np.pi*(t-t0)/86164.0905]).as_matrix()
        v=rot[2];center=[float(np.rad2deg(np.arctan2(v[1],v[0]))%360),float(np.rad2deg(np.arcsin(np.clip(v[2],-1,1))))]
        c,e,n=basis(*center);plane=np.vstack((1500*e,-1500*n,c));f,cx,cy=ground['intrinsics'];K=np.array([[f,0,cx],[0,-f,cy],[0,0,1.]])
        states[item['id']]=(center,K@rot@np.linalg.inv(plane))
    search_report=[]
    for i,(score,j,relative) in searches.items():
        if items[i]['id'] in states:continue
        ti=frame_metadata(items[i]['path'])['time_seconds'];tj=frame_metadata(items[j]['path'])['time_seconds']
        if ti is None or tj is None:continue
        rot=relative@np.asarray(items[j]['astrometry']['payload']['frame_pose']['icrs_to_camera'])@Rotation.from_rotvec([0,0,-2*np.pi*(ti-tj)/86164.0905]).as_matrix()
        v=rot[2];center=[float(np.rad2deg(np.arctan2(v[1],v[0]))%360),float(np.rad2deg(np.arcsin(np.clip(v[2],-1,1))))]
        c,e,n=basis(*center);plane=np.vstack((1500*e,-1500*n,c));f,cx,cy=intrinsics;K=np.array([[f,0,cx],[0,-f,cy],[0,0,1.]])
        states[items[i]['id']]=(center,K@rot@np.linalg.inv(plane))
        search_report.append(dict(id=items[i]['id'],reference=items[j]['id'],coarse_p95_deg=score,scope='search hypothesis only; not a terrain pose or accepted stellar calibration'))
    save_project(Path(output)/'terrain-search-hypotheses.json',search_report)
    return states
