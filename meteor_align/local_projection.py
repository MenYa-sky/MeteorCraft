"""局部构图：仅改变输出投影，不改动源图校准与地景相对姿态。"""
from .i18n import tr
from pathlib import Path
import json
import numpy as np
import tifffile
from scipy.spatial.transform import Rotation
from .panorama import StereoCanvas
from .catalog_solver import vectors,basis
from .ground_camera import rays as ground_rays
from .project import load_project,signature
from .local_matte import strict_sky_sampling


class MercatorCanvas(StereoCanvas):
    def sky_to_pixel_points(self,sky):
        v=vectors(np.asarray(sky));height=v@self.n
        longitude=np.arctan2(v@self.e,v@self.c)
        with np.errstate(divide='ignore',invalid='ignore'):
            xy=np.c_[longitude,-np.arctanh(np.clip(height,-1,1))]
        xy[np.abs(height)>=1-1e-10]=np.nan
        return (xy-self.origin)/self.scale

    def pixel_to_sky_points(self,pixels):
        xy=np.asarray(pixels)*self.scale+self.origin
        latitude=-np.arctan(np.sinh(np.clip(xy[:,1],-710,710)))
        v=np.cos(latitude)[:,None]*(np.cos(xy[:,0,None])*self.c+np.sin(xy[:,0,None])*self.e)+np.sin(latitude)[:,None]*self.n
        return np.c_[np.degrees(np.arctan2(v[:,1],v[:,0]))%360,np.degrees(np.arcsin(np.clip(v[:,2],-1,1)))]

    def payload(self):
        p=super().payload();p.update(projection='mercator',plane_units='radians and log tangent',horizontal_wrap=False)
        return p


def unit(v):
    v=np.asarray(v,float)
    if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-8:raise ValueError(tr('无效的参考方向'))
    return v/np.linalg.norm(v)




def reference_up(recipe,report):
    ground=report['ground'];ref=recipe.get('level_reference',{})
    if ground.get('coordinate_frame') and ref.get('kind')=='fixed_icrs_up':
        raise ValueError(tr('相对球面不能继承绝对调平方向'))
    if ref.get('kind')=='fixed_icrs_up':return unit(ref['up_vector']),tr('继承已确认的调平参考')
    if ref.get('kind')=='manual_vertical_lines':
        source=ref['source_id']
        if source not in ground['poses']:raise ValueError(tr('竖直参考照片缺少地景定位'))
        lines=np.asarray(ref['lines_px'],float)
        if lines.ndim!=3 or lines.shape[1:]!=(2,2) or len(lines)<2 or not np.isfinite(lines).all():raise ValueError(tr('至少需要两条人工竖直参考线'))
        normals=[]
        for line in lines:
            rays=ground_rays(line,ground,source)@np.asarray(ground['poses'][source])
            normals.append(unit(np.cross(*rays)))
        _,singular,vt=np.linalg.svd(normals,full_matrices=True)
        if singular[1]<.01:raise ValueError(tr('两条竖直参考线过近，不能可靠估计方向'))
        up=unit(vt[-1]);guess=np.asarray(ground['poses'][source])[1]
        if up@guess<0:up=-up
        return up,tr('人工竖直参考（近似水平，非自动测定）')
    center = ground.get('surround_center', {})
    if (ground.get('coordinate_frame') and center.get('status') == 'accepted'):
        if center.get('coordinate_frame') != ground['coordinate_frame']:
            raise ValueError(tr('自动环景参考与配方坐标系不一致'))
        return unit(center['up_vector']), tr('按天空和环绕地景覆盖选择的构图参考（请检查调平）')
    pose=ground['poses'].get(ground['anchor_id'],ground.get('reference_pose'))
    if pose is None:raise ValueError(tr('缺少参考照片方向'))
    note = tr('参考照片朝向（未调平，请手动检查）')
    if ground.get('coordinate_frame') and center.get('status') == 'insufficient':
        note = tr("{note}。{v1}", note=note, v1=center['reason'])
    return unit(np.asarray(pose)[1]), note


def _angular_footprint(sky, center, up):
    sky = np.asarray(sky, float)
    if sky.ndim != 2 or sky.shape[1] != 2 or not len(sky) or not np.isfinite(sky).all():
        raise ValueError(tr('缺少有效的已求解素材覆盖。'))
    rays = vectors(sky)
    side = np.cross(center, up)
    horizontal = np.arctan2(np.abs(rays @ side), rays @ center).max()
    vertical = np.arcsin(np.clip(np.abs(rays @ up).max(), 0., 1.))
    return np.degrees(2 * np.array([horizontal, vertical]))


def make_local_canvas(recipe,project,report,projection='auto',roll_deg=0.,pitch_deg=0.,width=1000,yaw_deg=0.,boundary_sky=None):
    from .projection_family import LOCAL,SURROUND,canvas_class
    if projection not in (*LOCAL,'surround','auto'):raise ValueError(tr('不支持的投影'))
    mode=recipe.get('mode')
    if mode == 'surround' and projection == 'auto':
        projection = 'surround'
    if mode == 'surround' and recipe.get('coordinate_frame') and projection != 'surround':
        raise ValueError(tr('当前相对配方请使用天空居中的 360° 环景投影'))
    if mode=='surround' and projection not in SURROUND:raise ValueError(tr('当前为360°环景，请使用天空居中、地景环绕投影并更新预览'))
    if mode=='local' and projection=='surround':raise ValueError(tr('当前为局部接片，请使用墨卡托或立体投影并更新预览'))
    if not np.isfinite([roll_deg,pitch_deg,width]).all() or abs(roll_deg)>45 or abs(pitch_deg)>60 or int(width)!=width or not 400<=width<=2400:raise ValueError(tr('局部预览参数超出范围'))
    width=int(width)
    if projection=='surround':
        from .surround_projection import make_canvas
        return make_canvas(recipe,project,report,roll_deg,pitch_deg,width)
    if not np.isfinite(yaw_deg) or abs(yaw_deg)>90:raise ValueError(tr('观看方向须在 ±90° 内'))
    up,note=reference_up(recipe,report)
    if 'center_deg' in report['canvas']:
        view=vectors(np.asarray([report['canvas']['center_deg']]))[0]
    else:
        ground=report['ground'];pose=ground['poses'].get(ground['anchor_id'],ground.get('reference_pose'))
        view=unit(np.asarray(pose)[2])
    center=unit(view-up*(view@up))
    decision = None
    sky = None
    if projection == 'auto':
        from .auto_projection import select_projection

        sky = sample_boundaries(project,report) if boundary_sky is None else np.asarray(boundary_sky)
        decision = select_projection(*_angular_footprint(sky, center, up))
        projection = decision['projection']
    up=Rotation.from_rotvec(center*np.deg2rad(roll_deg)).apply(up)
    up=Rotation.from_rotvec(unit(np.cross(center,up))*np.deg2rad(pitch_deg)).apply(up)
    center=unit(center-up*(center@up))
    angles=[float(np.degrees(np.arctan2(center[1],center[0]))%360),float(np.degrees(np.arcsin(center[2])))]
    _,east,north=basis(*angles);rotation=float(np.degrees(np.arctan2(up@east,up@north)))
    cls=canvas_class(projection)
    base=cls(angles,[0,0],1,[2,2],rotation,True)
    neutral=base
    if yaw_deg:
        center=Rotation.from_rotvec(up*np.deg2rad(yaw_deg)).apply(center)
        angles=[float(np.degrees(np.arctan2(center[1],center[0]))%360),float(np.degrees(np.arcsin(center[2])))]
        _,east,north=basis(*angles);rotation=float(np.degrees(np.arctan2(up@east,up@north)))
        base=cls(angles,[0,0],1,[2,2],rotation,True)
    if projection=='cubemap' or (mode=='surround' and projection=='equirectangular'):
        low=np.array([0.,0.]) if projection=='cubemap' else np.array([-np.pi,-np.pi/2])
        span=np.array([6.,4.]) if projection=='cubemap' else np.array([2*np.pi,np.pi])
        # Pixel centers stay inside the chart; preserve exact 2:1 / 3:2 layouts.
        width=width-width%(3 if projection=='cubemap' else 2)
        scale=span[0]/width;height=round(span[1]/scale)
        canvas=cls(angles,low+scale/2,scale,[width,height],rotation,True)
        return canvas,dict(projection=projection,roll_deg=float(roll_deg),pitch_deg=float(pitch_deg),yaw_deg=float(yaw_deg),width=width,level_reference=note,up_vector=up.tolist())
    if mode=='surround' and projection=='fisheye':
        # A finite 360-degree disk: the antipodal point remains undefined/transparent.
        scale=2*np.pi/width
        canvas=cls(angles,[-np.pi+scale/2,-np.pi+scale/2],scale,[width,width],rotation,True)
        return canvas,dict(projection=projection,roll_deg=float(roll_deg),pitch_deg=float(pitch_deg),yaw_deg=float(yaw_deg),width=width,level_reference=note,up_vector=up.tolist())
    if mode=='surround':
        # Explicit finite display window for projections that cannot show a whole sphere.
        # Bounds describe the requested view, never an inferred deletion of source frames.
        windows={'mercator':(150.,110.),'cylindrical':(150.,110.),'vertical_mercator':(110.,150.),
                 'rectilinear':(100.,80.),'panini':(150.,110.),'stereographic':(160.,120.)}
        hfov,vfov=windows[projection]
        lon=np.deg2rad(hfov/2);lat=np.deg2rad(vfov/2)
        ll,bb=np.meshgrid(np.linspace(-lon,lon,25),np.linspace(-lat,lat,19))
        rays=np.cos(bb.ravel())[:,None]*(np.cos(ll.ravel())[:,None]*neutral.c+np.sin(ll.ravel())[:,None]*neutral.e)+np.sin(bb.ravel())[:,None]*neutral.n
        sample=np.c_[np.rad2deg(np.arctan2(rays[:,1],rays[:,0]))%360,np.rad2deg(np.arcsin(rays[:,2]))]
        q=neutral.sky_to_pixel_points(sample);low=q.min(0);high=q.max(0)
        scale=float((high[0]-low[0])/(width-1));height=int(np.ceil((high[1]-low[1])/scale))+1
        canvas=cls(angles,low,scale,[width,height],rotation,True)
        return canvas,dict(projection=projection,roll_deg=float(roll_deg),pitch_deg=float(pitch_deg),yaw_deg=float(yaw_deg),width=width,level_reference=note,up_vector=up.tolist(),selected_view=True,view_limits_deg=[hfov,vfov],scope='selected finite view from full sphere; source geometry and complete project retained')
    if sky is None:
        sky = sample_boundaries(project,report) if boundary_sky is None else np.asarray(boundary_sky)
    v = vectors(sky)
    if projection=='mercator' and (np.max(np.abs(v@up))>np.sin(np.deg2rad(85)) or np.ptp(np.arctan2(v@base.e,v@base.c))>np.deg2rad(340)):
        raise ValueError(tr('覆盖过近投影极点或跨越展开边界，请调整水平参考或改用立体投影；未静默裁切'))
    if projection=='stereographic' and np.min(v@base.c)<-.95:raise ValueError(tr('覆盖接近立体投影背面，请调整方向'))
    xy=base.sky_to_pixel_points(sky)
    if not np.isfinite(xy).all():raise ValueError(tr('投影边界发散，请调整方向'))
    # 观看方向改变时保持原取景窗口，避免自动包围盒把拖动抵消。
    bounds=neutral.sky_to_pixel_points(sky)
    if not np.isfinite(bounds).all():raise ValueError(tr('参考画布边界发散，请调整姿态'))
    low=bounds.min(0);high=bounds.max(0);padding=(high-low)*.015;low-=padding;high+=padding
    span = high - low
    # Automatic portraits fit their long edge instead of stretching a fixed
    # width target into a huge temporary canvas. Explicit widths keep the
    # existing contract and no source footprint is cropped.
    reference_span = max(span) if decision is not None else span[0]
    if reference_span <= 0:
        raise ValueError(tr('已求解素材的投影覆盖范围无效。'))
    scale = float(reference_span / (width - 1))
    size = [width if length == reference_span else max(2, int(np.ceil(length / scale)) + 1)
            for length in span]
    if size[1]>6000 or size[0]*size[1]>6000000:raise ValueError(tr('预览拉伸过大，请调整方向或投影'))
    canvas=cls(angles,low,scale,size,rotation,True)
    if frame := recipe.get('coordinate_frame'):
        canvas.coordinate_frame = frame
    settings=dict(projection=projection,roll_deg=float(roll_deg),pitch_deg=float(pitch_deg),yaw_deg=float(yaw_deg),width=size[0],level_reference=note,up_vector=up.tolist(),scope='composition only; terrain outline is not flattened; no source recalibration')
    if decision is not None:
        settings['projection_decision'] = decision
    return canvas,settings


def sample_boundaries(project,report):
    from .relative_panorama import sky_model

    boundaries=[];ground=report['ground']
    for item in project['sources']:
        if not item.get('enabled', True):
            continue
        m=None
        if item.get('content_role')=='ground':
            with tifffile.TiffFile(item['path']) as t:h,w=t.pages[0].shape[:2]
        else:m=sky_model(item,ground);w,h=m.image_width_px,m.image_height_px
        # 采样边界和内部，避免只检查四角遗漏接近极点的范围。
        x,y=np.meshgrid(np.linspace(0,w-1,25),np.linspace(0,h-1,19));points=np.c_[x.ravel(),y.ravel()]
        if m is not None:
            if not ground.get('coordinate_frame') and strict_sky_sampling(item):
                from .sky_coverage import frame_coverage
                boundary=frame_coverage(item)['boundary_icrs_deg']
                if boundary:boundaries.append(np.asarray(boundary))
            else:
                boundaries.append(m.pixel_to_sky_points(points))
        if item['id'] in ground['poses']:
            from .ground_camera import rays as ground_rays
            v=ground_rays(points,ground,item['id'])@np.asarray(ground['poses'][item['id']])
            boundaries.append(np.c_[np.degrees(np.arctan2(v[:,1],v[:,0]))%360,np.degrees(np.arcsin(np.clip(v[:,2],-1,1)))])
    if not boundaries:raise ValueError(tr('没有可渲染的可信天空或地景覆盖'))
    return np.concatenate(boundaries)
