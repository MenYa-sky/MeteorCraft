"""仅用于校准的保守天空区域；不作为最终地景融合蒙版。"""
from .i18n import tr
import hashlib
import cv2
import numpy as np
from .sky_segment import segment_probability,SHA256
from .project import signature


RECOVERY_METHOD = 'automatic_top_connected_v1'
RECOVERY_THRESHOLD = .30
STRICT_THRESHOLD = .95
STRICT_EROSION_CELLS = 2
MIN_SKY_FRACTION = .02


def _recovery_mask(probability):
    # Keep only candidate sky connected to the top edge, not isolated scenery.
    _, labels = cv2.connectedComponents((probability > RECOVERY_THRESHOLD).astype('uint8'), connectivity=8)
    top_labels = np.unique(labels[0])
    mask = np.isin(labels, top_labels[top_labels != 0]).astype('uint8')
    return cv2.erode(mask, np.ones((5, 5), np.uint8))


def strict_sky_mask(probability):
    kernel_size=2*STRICT_EROSION_CELLS+1
    return cv2.erode((probability > STRICT_THRESHOLD).astype('uint8'),
                     np.ones((kernel_size,kernel_size),np.uint8))


def make_sky_region(path,manual=None,*,allow_recovery=False):
    mask,evidence,_=_build_region(path,manual,allow_recovery)
    return mask,evidence


def _build_region(path,manual,allow_recovery):
    before=signature(path)
    if manual is not None:
        import tifffile
        if manual.get('source_signature')!=before:raise ValueError(tr('人工天空区域与原图不一致，请重新圈定'))
        with tifffile.TiffFile(path) as t:h,w=t.pages[0].shape[:2]
        points=np.asarray(manual.get('polygon_px'),float)
        if (points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all()
                or np.any(points<0) or np.any(points>[w-1,h-1])):raise ValueError(tr('人工天空区域坐标无效'))
        mask=np.zeros((320,320),np.uint8)
        cv2.fillPoly(mask,[np.rint(points/[w,h]*320).astype('int32')],1)
        mask=cv2.erode(mask,np.ones((5,5),np.uint8))
        if mask.mean()<=.02:raise ValueError(tr('人工天空区域太小，请保留更多可靠星空'))
        if signature(path)!=before:raise ValueError(tr('生成区域期间原图改变'))
        evidence=dict(source_signature=before,mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),grid_size=[320,320],erosion_cells=2,sky_fraction=float(mask.mean()),method='manual_polygon_v1',scope=tr('人工确认区域，仅用于星表校准，仍需独立星点检验'))
        return mask,evidence,mask
    probability=segment_probability(path)
    if probability is None:raise ValueError(tr('混合照片需要本地天空分割模型'))
    strict_mask=strict_sky_mask(probability)
    mask=strict_mask
    fraction=float(mask.mean())
    strict_fraction=fraction
    ground_fraction=float((probability<.2).mean())
    recovered = False
    if fraction <= MIN_SKY_FRACTION:
        if allow_recovery and ground_fraction > 0:
            mask = _recovery_mask(probability)
            fraction = float(mask.mean())
            recovered = fraction > MIN_SKY_FRACTION
        if not recovered:
            raise ValueError(tr('自动天空蒙版可信区域不足 2%；请检查照片中是否有足够且分布广的可见星点'))
    if ground_fraction == 0:
        raise ValueError(tr('自动蒙版未分出地景；请核实照片类型及天空排除区域'))
    # 已确认含天空的照片允许仅有极少地景；概率阈值和腐蚀仍排除相关像素。
    if signature(path)!=before:raise ValueError(tr('天空区域生成期间输入改变'))
    evidence = dict(source_signature=before, mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                    model_sha256=SHA256, grid_size=[320,320], threshold=STRICT_THRESHOLD,
                    erosion_cells=STRICT_EROSION_CELLS,
                    sky_fraction=fraction, ground_confident_fraction=ground_fraction,
                    scope='calibration only; conservative automatic mask; not final blending alpha')
    if recovered:
        evidence.update(method=RECOVERY_METHOD, threshold=RECOVERY_THRESHOLD, top_connectivity=8,
                        renderable_sky_fraction=strict_fraction,
                        render_mask_sha256=hashlib.sha256(strict_mask.tobytes()).hexdigest(),
                        render_threshold=STRICT_THRESHOLD, render_erosion_cells=STRICT_EROSION_CELLS,
                        scope='automatic candidate; require independent stellar validation; sky region only; not final blending alpha')
    return mask,evidence,strict_mask


def region_contains(points,size,mask):
    points=np.asarray(points,dtype=float).reshape(-1,2)
    if mask is None:return np.ones(len(points),bool)
    w,h=size;valid=np.isfinite(points).all(axis=1)&(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)
    result=np.zeros(len(points),bool);p=points[valid]
    x=np.clip((p[:,0]/w*mask.shape[1]).astype(int),0,mask.shape[1]-1)
    y=np.clip((p[:,1]/h*mask.shape[0]).astype(int),0,mask.shape[0]-1)
    result[valid]=mask[y,x]>0
    return result


def recovered_sky_region(item):
    region=(item.get('astrometry') or {}).get('sky_region') or {}
    return region.get('method') == RECOVERY_METHOD


def _bound_region(item,*,rendering):
    """Verify the fitted region, then choose the appropriate sampling mask."""
    record=(item.get('astrometry') or {}).get('sky_region')
    if item.get('content_role')!='mixed' and not item.get('sky_edge_exclusion_required'):
        if record:raise ValueError(tr('该模型仅限天空区域，尚未授权整图渲染'))
        return None
    if item.get('content_role') not in ('sky','mixed'):raise ValueError(tr('地景或待确认照片不能进入天空底图'))
    if not record:
        raise ValueError(tr('边缘排除区域与校准模型不一致，请先核实区域'))
    recovered = record.get('method') == RECOVERY_METHOD
    mask,current,strict_mask=_build_region(item['path'],item.get('calibration_sky_region'),recovered)
    fields = ('source_signature', 'mask_sha256')
    if recovered:
        fields += ('method', 'model_sha256', 'grid_size', 'threshold', 'erosion_cells', 'top_connectivity',
                   'renderable_sky_fraction', 'render_mask_sha256', 'render_threshold', 'render_erosion_cells')
    if any(current.get(field) != record.get(field) for field in fields):
        raise ValueError(tr('边缘排除区域与校准模型不一致，请先核实区域'))
    # Star residuals validate the geometry, not every pixel in the search mask.
    return strict_mask if rendering and recovered else mask


def calibration_region(item):
    """Return the region used by the accepted star catalogue fit."""
    return _bound_region(item,rendering=False)


def rendering_region(item):
    """Return the independently allowed pixels for projection or meteor selection."""
    return _bound_region(item,rendering=True)


def limited_sky_notice(region):
    if not region or region.get('method') != RECOVERY_METHOD:
        return None
    fraction=region['renderable_sky_fraction']
    if fraction == 0:
        return tr('已通过星表定位验证。此照片没有可供天空投影与流星选区使用的可信天空区域。')
    return tr("已通过星表定位验证。按严格天空排除，天空投影与流星选区的可信范围仅占原图 {fraction:.3%}。", fraction=fraction)


def region_weights(points,size,mask):
    """保守天空区域内的窄边缘过渡；不把区域外像素混入。"""
    if mask is None:return np.ones(len(points),np.float32)
    w,h=size;xy=np.asarray(points,dtype=float)
    valid=region_contains(xy,size,mask)
    maps=(xy+.5)*[mask.shape[1]/w,mask.shape[0]/h]-.5
    maps[~valid]=-1000
    distance=np.clip(cv2.distanceTransform(mask,cv2.DIST_L2,5)/3,0,1)
    weights=np.empty(len(points),np.float32)
    for start in range(0,len(points),4096):
        block=maps[start:start+4096].astype('float32')
        weights[start:start+4096]=cv2.remap(distance,block[:,0].reshape(-1,1),block[:,1].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).ravel()
    weights[~valid]=0
    return weights
