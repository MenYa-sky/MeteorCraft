"""从有效逐帧模型取得天球边界；不通过相邻矩阵推算姿态。"""
from .i18n import tr
import numpy as np
import cv2
from .astrometry import bound_model
from .local_matte import restricted_sky


def frame_coverage(item):
    model=bound_model(item.get('astrometry'),item['path'])
    w,h=model.image_width_px,model.image_height_px
    x=np.linspace(0,w-1,33);y=np.linspace(0,h-1,33)
    boundary=np.concatenate([np.column_stack((x,np.zeros(33))),np.column_stack((np.full(33,w-1),y)),np.column_stack((x[::-1],np.full(33,h-1))),np.column_stack((np.zeros(33),y[::-1]))])
    # 混合照片和已排除天空边缘的照片按有效天空区域确定范围。
    regional = item.get('content_role')=='mixed' or restricted_sky(item)
    if regional:
        from .sky_region import rendering_region
        mask=rendering_region(item)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        if not contours:
            center=model.pixel_to_sky((w-1)/2,(h-1)/2)
            if not np.isfinite(center).all():raise ValueError(tr('天球中心含无效坐标'))
            return dict(id=item['id'],status='solved',center_icrs_deg=list(center),boundary_icrs_deg=[],
                        validation=item['astrometry'].get('validation'),reason=tr('已通过定位验证，暂无可渲染的可信天空区域'))
        outlines=[c.reshape(-1,2) for c in contours if len(c)>=3]
        if outlines:
            points=np.concatenate(outlines)
        else:
            # A strict region can be just a few cells; use the actual cell extents.
            cells=np.concatenate([c.reshape(-1,2) for c in contours])
            points=(cells[:,None,:]+[[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]]).reshape(-1,2)
        boundary=(points+.5)*[w/mask.shape[1],h/mask.shape[0]]-.5
        if len(boundary)>2048:boundary=boundary[np.linspace(0,len(boundary)-1,2048).astype(int)]
    sky=model.pixel_to_sky_points(boundary)
    center=model.pixel_to_sky((w-1)/2,(h-1)/2)
    if regional:
        center=model.pixel_to_sky(*boundary.mean(axis=0))
    if not np.isfinite(sky).all() or not np.isfinite(center).all():
        raise ValueError(tr('天球边界或中心含无效坐标'))
    return dict(id=item['id'],status='solved',center_icrs_deg=list(center),boundary_icrs_deg=sky.tolist(),validation=item['astrometry'].get('validation'))


def project_coverage(project):
    rows=[]
    for item in project['sources']:
        if not item.get('enabled',True):continue
        try:rows.append(frame_coverage(item))
        except (ValueError,KeyError,OSError) as error:
            rows.append(dict(id=item['id'],status='unsolved',reason=str(error)))
    return dict(frame='ICRS',scope='model footprints only; not a full-field accuracy or complete-sky coverage guarantee',frames=rows)


def spherical_coverage(project,width=720):
    """全赤经／赤纬网格近似覆盖；面积按纬度权重，不推断当地地平线。"""
    from .panorama import SphericalCanvas,source_pixels
    from .material_roles import require_sky
    from .project import signature
    canvas=SphericalCanvas(width);w,h=canvas.size
    yy,xx=np.mgrid[:h,:w]
    sky=canvas.pixel_to_sky_points(np.column_stack((xx.ravel(),yy.ravel())))
    items=[i for i in project['sources'] if i.get('enabled',True)]
    require_sky(items)
    if not items:raise ValueError(tr('没有已启用星空素材'))
    signatures=[signature(i['path']) for i in items]
    footprints=[]
    for item in items:
        model=bound_model(item.get('astrometry'),item['path'])
        coords=source_pixels(model,sky)
        valid=np.isfinite(coords).all(axis=1)&(coords[:,0]>=0)&(coords[:,0]<=model.image_width_px-1)&(coords[:,1]>=0)&(coords[:,1]<=model.image_height_px-1)
        from .sky_region import rendering_region,region_contains
        valid &= region_contains(coords,(model.image_width_px,model.image_height_px),rendering_region(item))
        footprints.append(valid.reshape(h,w))
    counts=np.sum(footprints,axis=0,dtype=np.uint16)
    # 每行的球面面积与 sin(dec_top)-sin(dec_bottom) 成正比。
    edges=np.deg2rad(np.linspace(90,-90,h+1))
    weights=np.broadcast_to((np.sin(edges[:-1])-np.sin(edges[1:]))[:,None],(h,w))
    def fraction(mask):return float(weights[mask].sum()/weights.sum())
    links=[]
    for i in range(len(items)):
        for j in range(i+1,len(items)):
            overlap=footprints[i]&footprints[j]
            if overlap.any():links.append(dict(source=items[i]['id'],target=items[j]['id'],sample_cells=int(overlap.sum()),sphere_fraction=fraction(overlap)))
    if signatures!=[signature(i['path']) for i in items]:raise ValueError(tr('覆盖检查期间素材变化'))
    report=dict(frame='ICRS',grid_size=[w,h],source_ids=[i['id'] for i in items],covered_sphere_fraction=fraction(counts>0),overlap_sphere_fraction=fraction(counts>1),uncovered_sphere_fraction=fraction(counts==0),overlap_pairs=links,source_signatures=signatures,scope='sampled full celestial sphere (4pi), not local visible sky; half-degree grid at width 720; no horizon closure or sub-grid hole guarantee')
    report['excluded_sources']=[dict(id=i['id'],reason=i.get('last_catalog_solve',{}).get('reason') or i.get('status','未启用')) for i in project['sources'] if not i.get('enabled',True)]
    return counts,report
