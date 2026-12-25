from .i18n import tr
from .image_input import premultiplied_rgba, read_image
tr("""同一天球位置的稳健常量色差校正；不拟合天空背景曲面。""")
import numpy as np
import cv2
import tifffile
import hashlib
from .astrometry import bound_model


def collect_background_samples(items,canvas,phase=0.,use_supplied_canvas=False):
    if not 0<=phase<.5:raise ValueError(tr('测量网格偏移须在 0 到 0.5 之间'))
    # 测量画布由输入与投影决定，不使用导出尺寸或裁切后的像素网格。
    # 2400 是版本化的测量分辨率，不是最终输出分辨率。
    from .panorama import make_canvas,SphericalCanvas
    projection=canvas.payload()['projection']
    if projection=='stereographic' and use_supplied_canvas:
        from .panorama import StereoCanvas
        payload=canvas.payload();factor=(canvas.size[0]-1)/1199
        canvas=StereoCanvas(payload['center_deg'],payload['origin_plane'],payload['units_per_pixel']*factor,[1200,round((canvas.size[1]-1)/factor)+1])
    elif projection=='stereographic':canvas=make_canvas(items,2400)
    elif projection=='equirectangular':canvas=SphericalCanvas(2400)
    else:raise ValueError(tr('背景测量不支持此投影'))
    step=8 if canvas.payload()['projection']=='equirectangular' else 32
    if canvas.payload()['projection']=='stereographic':
        from .sky_coverage import frame_coverage
        # 画布扩大后每帧占比下降，保持每帧约千级采样；不降低重叠或验收门槛。
        areas=[]
        for item in items:
            footprint=frame_coverage(item)['boundary_icrs_deg']
            if not footprint:continue
            boundary=canvas.sky_to_pixel_points(footprint)
            if np.isfinite(boundary).all():areas.append(abs(cv2.contourArea(boundary.astype('float32'))))
        if areas:step=min(step,max(4,int(np.sqrt(min(areas)/1200))))
    w,h=canvas.size;yy,xx=np.mgrid[step//2:h:step,step//2:w:step]
    if phase:
        xx=xx.astype(float)+step*phase;yy=yy.astype(float)+step*phase
    sky=canvas.pixel_to_sky_points(np.column_stack((xx.ravel(),yy.ravel())))
    samples=[];masks=[]
    for item in items:
        from .panorama import source_pixels
        model=bound_model(item['astrometry'],item['path']);coords=source_pixels(model,sky)
        image=read_image(item['path']);sh,sw=image.shape[:2]
        valid=np.isfinite(coords).all(axis=1)&(coords[:,0]>40)&(coords[:,0]<sw-41)&(coords[:,1]>40)&(coords[:,1]<sh-41)
        from .sky_region import rendering_region,region_contains
        valid &= region_contains(coords,(sw,sh),rendering_region(item))
        coords[~valid]=-1
        if image.shape[2] == 4:
            image = premultiplied_rgba(image)
        smooth=cv2.GaussianBlur(image,(0,0),3)
        sampled=np.empty((len(coords),image.shape[2]),float)
        for start in range(0,len(coords),4096):
            chunk=coords[start:start+4096].astype('float32')
            sampled[start:start+4096]=cv2.remap(smooth,chunk[:,0].reshape(-1,1),chunk[:,1].reshape(-1,1),cv2.INTER_LINEAR).reshape(-1,image.shape[2])
        if sampled.shape[1] == 4:
            coverage = sampled[:, 3:]
            valid &= coverage[:, 0] > 0
            sampled = np.divide(sampled[:, :3], coverage, out=sampled[:, :3], where=coverage > 0)
        valid &= (sampled.min(axis=1)>256)&(sampled.max(axis=1)<64000)
        samples.append(sampled);masks.append(valid)
    sampling=dict(version='fixed_measurement_canvas_v1',canvas=canvas.payload(),
        sky_sample_count=len(sky),sky_samples_sha256=hashlib.sha256(np.asarray(sky,dtype='<f8').tobytes()).hexdigest(),
        scope='fixed for identical ordered inputs, models, masks, projection and anchor; independent of output size')
    if phase:sampling.update(version='shifted_validation_grid_v1',phase=phase)
    return samples,masks,np.column_stack((xx.ravel()/w,yy.ravel()/h)),step,sampling


def estimate_offsets(items,canvas,anchor=0,use_supplied_canvas=False):
    from .sky_region import recovered_sky_region,rendering_region
    active=[i for i,item in enumerate(items) if not recovered_sky_region(item) or rendering_region(item).any()]
    if not active:raise ValueError(tr('没有可用于天空颜色协调的可信天空覆盖'))
    measured=[items[i] for i in active]
    measure_anchor=min(range(len(active)),key=lambda i:abs(active[i]-anchor))
    samples,masks,_,step,sampling=collect_background_samples(measured,canvas,use_supplied_canvas=use_supplied_canvas)
    values,report=solve_offsets(samples,masks,measure_anchor)
    offsets=np.zeros((len(items),3))
    offsets[active]=values
    if len(active)!=len(items):
        report['anchor']=active[report['anchor']]
        for key in ('pairs','training_pairs'):
            for pair in report.get(key,()):
                pair.update(source=active[pair['source']],target=active[pair['target']])
        if 'offsets_rgb' in report:report['offsets_rgb']=offsets.tolist()
        report['no_sky_coverage_sources']=[item['id'] for i,item in enumerate(items) if i not in active]
    report['sample_grid_step_px']=step
    report['sampling']=sampling
    return offsets,report


def solve_offsets(samples,masks,anchor=0):
    n=len(samples);edges=[];design=[];values=[]
    for i in range(n):
        for j in range(i+1,n):
            ids=np.flatnonzero(masks[i]&masks[j])
            if len(ids)<80:continue
            # 固定分离估计位置与检查位置，不用检查集调整参数。
            train=ids[::2];check=ids[1::2]
            delta=np.median(samples[i][train]-samples[j][train],axis=0)
            row=np.zeros(n);row[i]=-1;row[j]=1
            design.append(row);values.append(delta)
            edges.append((i,j,train,check))
    if n==1:return np.zeros((1,3)),dict(anchor=anchor,pairs=[])
    if not design:raise ValueError(tr('重叠区背景样本不足，不能自动协调'))
    a=np.array(design);b=np.array(values);columns=[i for i in range(n) if i!=anchor]
    if np.linalg.matrix_rank(a[:,columns])<n-1:raise ValueError(tr('背景重叠图不连通，不能统一协调'))
    offsets=np.zeros((n,3));offsets[columns]=np.linalg.lstsq(a[:,columns],b,rcond=None)[0]
    if not np.isfinite(offsets).all():raise ValueError(tr('背景校正含无效数值，拒绝校正'))
    # 多帧重叠可能存在不一致的色差环路。仅在拟合位置选择减弱强度，
    # 预留一半验收容差；检查位置绝不参与强度选择或失败后的重试。
    full_offsets=offsets.copy();strength=None;training=[]
    for candidate in (1.,.5,.25,.125,.0625,.03125):
        # 限制真正施加的校正，不因未采用的全量候选超限而放弃所有部分校正。
        if np.max(abs(full_offsets*candidate))>4096:continue
        trial=[]
        for i,j,train,_ in edges:
            before=samples[i][train]-samples[j][train]
            after=before+candidate*(full_offsets[i]-full_offsets[j])
            trial.append(dict(source=i,target=j,before=float(np.median(abs(before))),after=float(np.median(abs(after)))))
        if all(r['after']<=r['before']+32 for r in trial):
            strength=candidate;training=trial;break
    if strength is None:raise ValueError(tr('拟合区域无法找到保守背景校正，拒绝校正'))
    offsets=full_offsets*strength
    report=[]
    all_before=[];all_after=[]
    for i,j,_,check in edges:
        before=samples[i][check]-samples[j][check]
        after=before+offsets[i]-offsets[j]
        all_before.extend(abs(before).ravel());all_after.extend(abs(after).ravel())
        report.append(dict(source=i,target=j,check_samples=len(check),before_median_rgb=np.median(before,axis=0).tolist(),after_median_rgb=np.median(after,axis=0).tolist(),before_median_abs=float(np.median(abs(before))),after_median_abs=float(np.median(abs(after)))))
    if any(r['after_median_abs']>r['before_median_abs']+64 for r in report):raise ValueError(tr('独立检查点色差恶化，拒绝校正'))
    return offsets,dict(anchor=anchor,offsets_rgb=offsets.tolist(),pairs=report,strength=strength,full_candidate_max_abs=float(np.max(abs(full_offsets))),applied_max_abs=float(np.max(abs(offsets))),applied_limit=4096,training_pairs=training,check_median_abs_before=float(np.median(all_before)),check_median_abs_after=float(np.median(all_after)),method='conservative_constant_rgb_v3; bounded applied correction and strength selected on training positions only; separate check locations; not physical sky subtraction')
