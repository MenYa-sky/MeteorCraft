from .i18n import tr
from .image_input import normalize, validate_page
tr("""局部天空与地景：独立姿态、完整覆盖及透明输出。""")
from pathlib import Path
import json
import numpy as np
import cv2,tifffile
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .astrometry import bound_model,model_current
from .catalog_solver import vectors
from .batch_solver import frame_metadata
from .scene_graph import camera_rays,angular_errors
from .panorama import StereoCanvas,source_pixels
from .project import save_project,signature
from .sky_coverage import frame_coverage
from .sky_region import recovered_sky_region, rendering_region, region_contains
from .multiband import MultiBand
from .blend_weights import feather_weights


def solve_ground(project, graph, probabilities):
    items=project['sources'];indices={v['id']:i for i,v in enumerate(items)}
    shapes=set();equipment=set()
    for item in items:
        with tifffile.TiffFile(item['path']) as image:shapes.add(tuple(image.pages[0].shape[:2]))
        metadata=frame_metadata(item['path']);equipment.add((metadata.get('camera'),metadata.get('focal_mm')))
    if len(shapes)!=1 or len(equipment)!=1:
        raise ValueError(tr('当前局部地景求解需同相机、同焦距、同尺寸素材；多镜头请先分别建立镜头模型'))
    known={i for i,v in enumerate(items) if model_current(v.get('astrometry'),v['path']) and v['content_role']=='mixed'}
    if not known:raise ValueError(tr('需要至少一份已校准的混合照片作为地景朝向参考'))
    edges=graph['edges'];degree={i:sum(e['source']==i or e['target']==i for e in edges) for i in known}
    anchor=max(known,key=lambda i:degree[i]);t0=frame_metadata(items[anchor]['path'])['time_seconds']
    priors={}
    for i in known:
        t=frame_metadata(items[i]['path'])['time_seconds']
        if t is None or t0 is None:raise ValueError(tr('地景时刻统一需要同一相机有效拍摄时间'))
        earth=Rotation.from_rotvec([0,0,2*np.pi*(t-t0)/86164.0905]).as_matrix()
        priors[i]=np.array(items[i]['astrometry']['payload']['frame_pose']['icrs_to_camera'])@earth
    reflection=np.diag([1.,1.,-1.]) if np.linalg.det(priors[anchor])<0 else np.eye(3)
    priors={i:r@reflection for i,r in priors.items()};poses={i:r.copy() for i,r in priors.items()}
    while True:
        changed=False
        for e in edges:
            i,j=e['source'],e['target'];r=np.asarray(e['rotation'])
            if i in poses and j not in poses:poses[j]=r@poses[i];changed=True
            if j in poses and i not in poses:poses[i]=r.T@poses[j];changed=True
        if not changed:break
    active=[e for e in edges if e['source'] in poses and e['target'] in poses]
    slots={i:k for k,i in enumerate(sorted(set(poses)-{anchor}))}
    def unpack(x):return {anchor:poses[anchor],**{i:Rotation.from_rotvec(x[k*3:k*3+3]).as_matrix() for i,k in slots.items()}}
    def residual(x):
        rr=unpack(x);values=[]
        for e in active:values.extend(Rotation.from_matrix(np.asarray(e['rotation'])@rr[e['source']]@rr[e['target']].T).as_rotvec())
        for i,r in priors.items():
            if i!=anchor:values.extend(2*Rotation.from_matrix(rr[i]@r.T).as_rotvec())
        return values
    x=np.concatenate([Rotation.from_matrix(poses[i]).as_rotvec() for i in slots]);fit=least_squares(residual,x,loss='soft_l1',f_scale=np.deg2rad(.1),max_nfev=80)
    if not fit.success:raise ValueError(tr('地景姿态优化未收敛，不发布合成结果'))
    rr=unpack(fit.x);checks=[]
    for e in active:
        errors=angular_errors(camera_rays(e['check_a'],graph['intrinsics']),camera_rays(e['check_b'],graph['intrinsics']),rr[e['target']]@rr[e['source']].T)
        checks.append(dict(source=e['source_id'],target=e['target_id'],p95_deg=float(np.percentile(errors,95))))
    return dict(anchor_id=items[anchor]['id'],anchor_time=frame_metadata(items[anchor]['path'])['capture_time'],intrinsics=graph['intrinsics'],poses={items[i]['id']:(r@reflection).tolist() for i,r in rr.items()},checks=checks,fit_success=bool(fit.success),missing_ids=[v['id'] for v in items if v['content_role']=='mixed' and indices[v['id']] not in poses],scope='terrain rotation at reference exposure; nearby parallax may remain; not stellar calibration')


def local_canvas(project,ground,width):
    sky=[v for v in project['sources'] if v.get('content_role')!='ground' and model_current(v.get('astrometry'),v['path'])]
    located=[frame_coverage(v) for v in sky]
    footprints=[v for v in located if v['boundary_icrs_deg']]
    if not located or (not footprints and not ground['poses']):raise ValueError(tr('没有可渲染的天空或地景覆盖'))
    direction=vectors(np.array([v['center_icrs_deg'] for v in footprints or located])).mean(0);direction/=np.linalg.norm(direction)
    center=[float(np.rad2deg(np.arctan2(direction[1],direction[0]))%360),float(np.rad2deg(np.arcsin(direction[2])))]
    # 以地景参考图的图像上方确定展示朝向，不更改星空校准。
    ref=next(i for i in project['sources'] if i['id']==ground['anchor_id']);pose=np.asarray(ground['poses'][ref['id']]);up=pose[1]
    base=StereoCanvas(center,[0,0],1,[1,1]);rotation=np.rad2deg(np.arctan2(up@base.e,up@base.n))
    base=StereoCanvas(center,[0,0],1,[1,1],rotation,mirror_x=True)
    allsky=[np.asarray(f['boundary_icrs_deg']) for f in footprints]
    for item in project['sources']:
        if item['id'] not in ground['poses']:continue
        with tifffile.TiffFile(item['path']) as t:h,w=t.pages[0].shape[:2]
        x=np.linspace(0,w-1,65);y=np.linspace(0,h-1,65)
        points=np.concatenate([np.c_[x,x*0],np.c_[x,x*0+h-1],np.c_[y*0,y],np.c_[y*0+w-1,y]])
        from .ground_camera import rays as ground_rays
        vv=ground_rays(points,ground,item['id'])@np.asarray(ground['poses'][item['id']])
        allsky.append(np.c_[np.rad2deg(np.arctan2(vv[:,1],vv[:,0]))%360,np.rad2deg(np.arcsin(np.clip(vv[:,2],-1,1)))])
    xy=base.sky_to_pixel_points(np.concatenate(allsky));xy=xy[np.isfinite(xy).all(1)]
    low=xy.min(0);high=xy.max(0);padding=(high-low)*.015;low-=padding;high+=padding
    scale=(high[0]-low[0])/(width-1);height=int(np.ceil((high[1]-low[1])/scale))+1
    if height*width>80000000:raise ValueError(tr('覆盖画布过大，需要先调整构图中心'))
    return StereoCanvas(center,low,scale,[width,height],rotation,mirror_x=True)


def mapped_grid(model,canvas,step=12):
    """规则网格插值，独立单元中心检查源像素误差，不合格自动加密。"""
    from .relative_panorama import coordinate_frame
    if coordinate_frame(model) != coordinate_frame(canvas):
        raise ValueError(tr('天空来源与画布的坐标系不一致'))
    w,h=canvas.size
    from .projection_family import family_of
    if family_of(canvas) is not None or coordinate_frame(model) != 'ICRS':
        # Exact blocks never interpolate across longitude / cube face seams.
        dense=np.empty((h,w,2),np.float32)
        for first in range(0,h,128):
            yy,xx=np.mgrid[first:min(h,first+128),:w]
            dense[first:first+len(yy)]=source_pixels(model,canvas.pixel_to_sky_points(np.c_[xx.ravel(),yy.ravel()])).reshape(-1,w,2)
        return dense,dict(grid_spacing=1,method='exact chart blocks',max_source_px=0.)
    for spacing in (step,max(2,step//2),2,1):
        xs=np.linspace(0,w-1,int(np.ceil((w-1)/spacing))+1);ys=np.linspace(0,h-1,int(np.ceil((h-1)/spacing))+1)
        xx,yy=np.meshgrid(xs,ys)
        coords=source_pixels(model,canvas.pixel_to_sky_points(np.c_[xx.ravel(),yy.ravel()])).reshape(len(ys),len(xs),2)
        # 用明确网格像素中心插值，避免 resize 的半像素偏移。
        safe=np.nan_to_num(coords,nan=-100000,posinf=-100000,neginf=-100000).astype('float32')
        from scipy.ndimage import map_coordinates
        dense=np.empty((h,w,2),np.float32)
        for first in range(0,h,128):
            last=min(h,first+128)
            ox,oy=np.meshgrid(np.arange(w)*(len(xs)-1)/(w-1),np.arange(first,last)*(len(ys)-1)/(h-1))
            for k in range(2):dense[first:last,:,k]=map_coordinates(safe[:,:,k],[oy,ox],order=1,mode='nearest',prefilter=False)
        rng=np.random.default_rng(2311);points=np.c_[rng.integers(0,w,240),rng.integers(0,h,240)]
        exact=source_pixels(model,canvas.pixel_to_sky_points(points));valid=np.isfinite(exact).all(1)&(exact[:,0]>=0)&(exact[:,0]<model.image_width_px)&(exact[:,1]>=0)&(exact[:,1]<model.image_height_px)
        errors=np.linalg.norm(dense[points[:,1],points[:,0]]-exact,axis=1)[valid]
        if len(errors) and errors.max()<=.5:return dense,dict(grid_spacing=spacing,check_count=len(errors),max_source_px=float(errors.max()))
        if spacing==1:return dense,dict(grid_spacing=1,check_count=len(errors),max_source_px=float(errors.max()) if len(errors) else None)
    raise RuntimeError(tr('采样网格失败'))
