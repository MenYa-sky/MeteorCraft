"""直线投影镜头的星表求解，逐帧验证通过后才发布模型。"""
from .i18n import tr
from datetime import date
from pathlib import Path

import astroalign
import cv2
import numpy as np
import sep
import tifffile
from scipy.spatial import cKDTree

from .catalog_failure import CatalogSolveFailure
from .core import align, preview, star_points, transform_points
from .astrometry import inspect_model, model_class, model_current, bound_model
from .project import signature, save_project
from .material_roles import role_of,ROLES
from .image_input import read_image


WIDE_FOV_DEG = 80
WIDE_EDGE_RADIUS = .85
WIDE_DETECTION_VERSION = 'wide-optical-detections-v4'
WIDE_ASSOCIATION_VERSION = 'wide-association-v6'


def nominal_horizontal_fov(settings):
    return float(np.rad2deg(2*np.arctan(settings['sensor_width_mm']/(2*settings['focal_mm']))))


def validate_settings(settings):
    result=dict(settings)
    for key,low,high in [('ra_deg',0,360),('dec_deg',-80,80),('focal_mm',14,200),('sensor_width_mm',10,60),('search_radius_deg',0,20)]:
        value=float(result[key])
        if not np.isfinite(value) or not low<=value<=high:
            raise ValueError(tr("{key} 超出当前求解支持范围", key=key))
        result[key]=value
    observed=date.fromisoformat(result['date'])
    if not 1900<=observed.year<=2100:
        raise ValueError(tr('拍摄日期需在 1900–2100 年之间'))
    result['epoch']=observed.year+(observed-date(observed.year,1,1)).days/(date(observed.year+1,1,1)-date(observed.year,1,1)).days
    result['reuse_existing']=bool(result.get('reuse_existing',True))
    if 'max_centroid_stars' in result:
        cap=result['max_centroid_stars']
        if not isinstance(cap,int) or not 100<=cap<=4000:raise ValueError(tr('星点数量上限须为 100–4000 的整数'))
    if not 8<=nominal_horizontal_fov(result)<=105:
        raise ValueError(tr('当前工程求解仅支持约 8–105 度水平视场的直线投影镜头'))
    return result


def _wide_edge_quadrants(points, size):
    center = np.asarray(size, dtype=float) / 2
    offsets = (points - center) / center
    codes = (offsets[:, 0]>=0).astype(int) + 2*(offsets[:, 1]>=0)
    return np.where(np.linalg.norm(offsets, axis=1)>=WIDE_EDGE_RADIUS, codes, -1)


def _wide_sky_cells(sky_mask, size):
    rows, cols = np.nonzero(sky_mask)
    return (np.column_stack((cols, rows)) + .5) / sky_mask.shape[::-1] * size


def wide_edge_support(pixels, size, sky_mask=None):
    required = np.ones(4, dtype=bool)
    if sky_mask is not None:
        groups = _wide_edge_quadrants(_wide_sky_cells(sky_mask, size), size)
        counts = np.bincount(groups[groups>=0], minlength=4)
        # Only require edge quadrants with meaningful trusted-sky area.
        required = counts >= max(1, np.count_nonzero(sky_mask)*.01)
    groups = _wide_edge_quadrants(np.asarray(pixels), size)
    n = np.bincount(groups[groups>=0], minlength=4)
    return n.tolist(), np.flatnonzero(required).tolist()


def _holdout_failure(metrics, errors):
    flags = []
    message = None
    if not np.isfinite(errors).all() or metrics['p95_px'] > 3 or metrics['max_px'] > 8:
        flags.append('holdout_accuracy')
        message = tr("保留星未通过：P95 {v0:.2f}，最大 {v1:.2f} 原图像素；要求 ≤3 / ≤8", v0=metrics['p95_px'], v1=metrics['max_px'])
    if 'edge_expected_quadrants' in metrics:
        required = metrics['edge_expected_quadrants']
        quadrants = metrics['edge_holdout_quadrants']
        if not required or sum(quadrants) < 12 or any(quadrants[q] == 0 for q in required):
            flags.append('edge_holdout_coverage')
            if message is None:
                message = tr('广角边缘独立保留星覆盖不足；中央精度不能代表可见边缘，不发布模型')
    if flags:
        return CatalogSolveFailure(message, *flags)
    return None


def basis(ra,dec):
    r,d=np.deg2rad([ra,dec])
    center=np.array([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)])
    east=np.array([-np.sin(r),np.cos(r),0.])
    return center,east,np.cross(center,east)


def vectors(radec):
    ra,dec=np.deg2rad(radec).T
    return np.column_stack((np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)))


def plane(radec,center):
    c,e,n=basis(*center);v=vectors(radec);depth=v@c
    with np.errstate(divide='ignore',invalid='ignore'):
        xy=np.column_stack(((v@e)/depth,-(v@n)/depth))*1500
    xy[depth<=.1]=np.nan
    return xy


def finite_json(value):
    if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [finite_json(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def _gnomonic_basis(center):
    forward, east, north = basis(*center)
    return np.vstack((1500 * east, -1500 * north, forward))


def _wide_image_center(center, matrix, size, training_rays):
    """Keep the seed's pixel mapping and orient it using matched training stars."""
    world_to_pixel = matrix @ _gnomonic_basis(center)
    if not np.isfinite(world_to_pixel).all():
        raise ValueError(tr('广角初始投影方向无效'))
    # The approximate training matches are in the target image, so their
    # rays resolve the homogeneous sign without assuming image handedness.
    depth = training_rays @ world_to_pixel[2]
    orientation = np.count_nonzero(depth > 0) - np.count_nonzero(depth < 0)
    if orientation == 0:
        raise ValueError(tr('广角训练星无法确定目标视场正向'))
    width, height = size
    ray = np.sign(orientation) * np.linalg.solve(world_to_pixel, [width / 2, height / 2, 1.])
    ra = float(np.rad2deg(np.arctan2(ray[1], ray[0])) % 360)
    dec = float(np.rad2deg(np.arctan2(ray[2], np.hypot(ray[0], ray[1]))))
    new_center = [ra, dec]
    rebased = np.linalg.solve(_gnomonic_basis(new_center).T, world_to_pixel.T).T
    if not np.isfinite(ray).all() or not np.isfinite(rebased).all():
        raise ValueError(tr('广角初始投影无法换到目标视场'))
    return new_center, rebased


def _wide_seed_clipping(center, matrix, target_center, size, sky_mask, required):
    """Count trusted edge rays outside the old tangent plane's valid domain."""
    if sky_mask is None:
        sky_mask = np.ones((320, 320), dtype=bool)
    cells = _wide_sky_cells(sky_mask, size)
    groups = _wide_edge_quadrants(cells, size)
    inverse = np.linalg.inv(matrix @ _gnomonic_basis(center))
    image_center = inverse @ [size[0] / 2, size[1] / 2, 1.]
    orientation = np.sign(image_center @ vectors([target_center])[0])
    rays = orientation * (np.column_stack((cells, np.ones(len(cells)))) @ inverse.T)
    depth = (rays @ vectors([center])[0]) / np.linalg.norm(rays, axis=1)
    return {q: dict(samples=int(np.count_nonzero(groups==q)),
                    outside=int(np.count_nonzero((groups==q) & (depth<=.1))))
            for q in required}


def _project_wide_catalog(matrix, points):
    # cv2.perspectiveTransform can turn nonfinite inputs or a zero
    # homogeneous denominator into (0, 0). They are not real observations.
    projected = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    denominator = projected[:, 2]
    finite = np.isfinite(projected).all(axis=1)
    valid = finite & (np.abs(denominator) > np.finfo(float).eps * np.max(np.abs(projected), axis=1))
    pixels = np.full((len(points), 2), np.nan)
    pixels[valid] = projected[valid, :2] / denominator[valid, None]
    return pixels


def _catalog_correspondences(matrix, catalog_xy, points, size, radius, eligible=None, *, wide=False):
    width, height = size
    project = _project_wide_catalog if wide else transform_points
    predicted = project(matrix, catalog_xy)
    inside = (np.isfinite(predicted).all(axis=1)
              & (predicted[:, 0]>20) & (predicted[:, 0]<width-20)
              & (predicted[:, 1]>20) & (predicted[:, 1]<height-20))
    if eligible is not None:
        inside &= eligible
    ids = np.flatnonzero(inside)
    if len(ids)<35:
        raise ValueError(tr('预测视场中星表星点不足'))
    predicted = predicted[inside]
    distance, nearest = cKDTree(points).query(predicted)
    _, reverse = cKDTree(predicted).query(points)
    keep = (distance<radius) & (reverse[nearest]==np.arange(len(ids)))
    return ids[keep], nearest[keep]


def _pilot_basis(points, size):
    x, y = (points / np.asarray(size) * 2 - 1).T
    return np.column_stack((np.ones(len(x)), x, y, x*x, x*y, y*y, x*x*x, x*x*y, x*y*y, y*y*y))


def _wide_pilot(matrix, catalog_xy, points, size, ids, nearest):
    initial = _project_wide_catalog(matrix, catalog_xy)
    design = _pilot_basis(initial[ids], size)
    residual = points[nearest] - initial[ids]
    weights = np.ones(len(ids))
    for _ in range(3):
        coefficients, _, rank, _ = np.linalg.lstsq(design * weights[:, None], residual * weights[:, None], rcond=None)
        if rank < design.shape[1]:
            raise ValueError(tr('广角训练星分布不足，无法建立初步畸变预测'))
        error = np.linalg.norm(residual - design @ coefficients, axis=1)
        weights = np.sqrt(np.minimum(1, 2 / np.maximum(error, 1e-6)))
    valid = np.isfinite(initial).all(axis=1)
    prediction = initial.copy()
    prediction[valid] += _pilot_basis(initial[valid], size) @ coefficients
    return initial, prediction


def _image_star_area(points, size, sky_mask):
    width, height = size
    valid = (np.isfinite(points).all(axis=1) & (points[:, 0]>20) & (points[:, 0]<width-20)
             & (points[:, 1]>20) & (points[:, 1]<height-20))
    if sky_mask is not None:
        from .sky_region import region_contains
        valid &= region_contains(points, size, sky_mask)
    return valid


def _aperture_pairs(prediction, points, hypotheses, targets, blockers=(), cap_competitors=()):
    """Each target has one detection in its aperture and no competing hypothesis."""
    available=np.flatnonzero(hypotheses)
    ids=np.flatnonzero(targets)
    picks=np.full(len(ids), -1, dtype=int)
    ambiguity=np.zeros(len(ids), dtype=bool)
    apertures=cKDTree(points).query_ball_point(prediction[ids], 18, return_sorted=True)
    other=cKDTree(prediction[available])
    blocked = np.zeros(len(ids), dtype=bool)
    if len(blockers):
        blocked = cKDTree(blockers).query_ball_point(prediction[ids], 18, return_length=True)>0
    cap_distance = cKDTree(cap_competitors).query(prediction[ids])[0] if len(cap_competitors) else None
    for index, nearby in enumerate(apertures):
        if not nearby:
            continue
        picks[index]=nearby[0]
        # A lower-ranked measurement can invalidate a lone fit candidate
        # when it is at least as close to the training-only prediction.
        capped_nearer = (cap_distance is not None and
                         cap_distance[index] <= np.linalg.norm(points[nearby[0]] - prediction[ids[index]]))
        ambiguity[index]=(blocked[index] or len(nearby)>1 or capped_nearer
                          or len(other.query_ball_point(points[nearby[0]], 18))>1)
    return ids, picks, ambiguity


def _wide_training_support(pilot, visible, points, nearest, size):
    # Bounding the third-nearest training observation limits distant extrapolation.
    supported = np.zeros(len(pilot), dtype=bool)
    query = cKDTree(points[nearest]).query(pilot[visible], k=3)[0]
    supported[visible] = query[:, -1] <= .20 * min(size)
    return supported


def _wide_training_pairs(pilot, points, visible, predicted_visible, supported, reserved, blockers, cap_competitors):
    train_ids, train_points, ambiguous = _aperture_pairs(
        pilot, points, predicted_visible & ~reserved, visible & supported & ~reserved, blockers, cap_competitors)
    train = (train_points>=0) & ~ambiguous
    return train_ids[train], train_points[train]


def _physical_wide_prediction(profile, hand, rays, ids, pixels):
    observed = profile.pixel_to_camera_ray_points(pixels)
    if not np.isfinite(observed).all():
        raise ValueError(tr('同镜头先验无法映射训练星原图坐标'))
    world = rays[ids]
    weight = np.ones(len(ids))
    angle_scale = 2 / profile.scale_x_px
    for _ in range(4):
        u, _, vt = np.linalg.svd((observed * weight[:, None]).T @ world)
        orientation = hand / np.linalg.det(u @ vt)
        pose = u @ np.diag([1., 1., orientation]) @ vt
        error = np.linalg.norm(world @ pose.T - observed, axis=1)
        weight = np.minimum(1, angle_scale / np.maximum(error, 1e-12))
    return profile.camera_ray_to_pixel_points(rays @ pose.T)


def _grow_wide_profile_training(prediction, visibility, points, size, ids, nearest,
                                reserved, used, blockers, cap_competitors, sky_mask, check):
    grown = []
    for _ in range(2):
        check()
        pilot = prediction(ids, points[nearest])
        predicted_visible = _image_star_area(pilot, size, sky_mask)
        supported = _wide_training_support(pilot, predicted_visible, points, nearest, size)
        train_ids, train_points = _wide_training_pairs(
            pilot, points, visibility, predicted_visible, supported, reserved, blockers, cap_competitors)
        extra = ~np.isin(train_ids, ids) & ~np.isin(train_points, nearest)
        grown.append(int(extra.sum()))
        if not extra.any():
            break
        used[train_points[extra]] = True
        ids, nearest = np.r_[ids, train_ids[extra]], np.r_[nearest, train_points[extra]]
    check()
    return ids, nearest, prediction(ids, points[nearest]), grown


def _freeze_wide_pairs(matrix, catalog_xy, points, size, ids, nearest, reserved, used, sky_mask, blockers=(), shape_rejected_count=0, cap_competitors=(), cap_saturated_count=0, *, prediction=None):
    initial, pilot = _wide_pilot(matrix, catalog_xy, points, size, ids, nearest) if prediction is None else prediction
    visible = _image_star_area(initial, size, sky_mask)
    predicted_visible = _image_star_area(pilot, size, sky_mask)
    supported = _wide_training_support(pilot, predicted_visible, points, nearest, size)
    train_ids, train_points = _wide_training_pairs(
        pilot, points, visible, predicted_visible, supported, reserved, blockers, cap_competitors)
    used[train_points] = True
    held_ids, held_points, held_ambiguous = _aperture_pairs(
        pilot, points, predicted_visible, visible & supported & reserved, blockers, cap_competitors)
    held_present = held_points>=0
    reused = held_present & ~held_ambiguous & used[np.maximum(held_points, 0)]
    held = held_present & ~held_ambiguous & ~reused
    audit = dict(
        version=WIDE_ASSOCIATION_VERSION,
        coarse_training=len(ids),
        quality_candidates=len(points),
        detected_but_unfit=len(blockers)+len(cap_competitors),
        morphology_rejected=shape_rejected_count,
        cap_rejected=len(cap_competitors),
        cap_saturation_rejected=cap_saturated_count,
        saturation_rejected=len(blockers)-shape_rejected_count,
        training_matched=len(train_ids),
        initially_visible=int(np.count_nonzero(visible & reserved)),
        outside_after_prediction=int(np.count_nonzero(visible & reserved & ~predicted_visible)),
        unsupported=int(np.count_nonzero(visible & predicted_visible & reserved & ~supported)),
        no_detection=int(np.count_nonzero(~held_present)),
        ambiguous=int(np.count_nonzero(held_ambiguous)),
        already_used_for_training=int(np.count_nonzero(reused)),
        matched=int(np.count_nonzero(held)),
    )
    return np.concatenate((train_ids, held_ids[held])), np.concatenate((train_points, held_points[held])), audit


_CATALOGS={}

class CatalogSolver:
    def __init__(self,settings,progress=lambda text:None,cancelled=lambda:False):
        self.sky_mask=None
        self.settings=validate_settings(settings)
        self.progress,self.cancelled=progress,cancelled
        path=Path(__file__).resolve().parents[1]/'resources/catalogs/hip_main.dat'
        if self.settings['epoch'] not in _CATALOGS:
            rows=[]
            with path.open(encoding='latin1') as stream:
                for line in stream:
                    try:
                        row=[int(line[8:14]),float(line[51:63]),float(line[64:76]),float(line[41:46]),float(line[87:95]),float(line[96:104])]
                    except ValueError:continue
                    if row[3]<8 and np.isfinite(row).all():rows.append(row)
            self.catalog=np.array(sorted(rows,key=lambda row:row[3]),dtype=np.float64)
            # 一阶自行传播至拍摄日近似历元，不把缺少时区的 EXIF 当成精确 UTC。
            dt=self.settings['epoch']-1991.25
            dec=np.deg2rad(self.catalog[:,2])
            self.catalog[:,1]=(self.catalog[:,1]+dt*self.catalog[:,4]/3600000/np.maximum(np.cos(dec),1e-6))%360
            self.catalog[:,2]+=dt*self.catalog[:,5]/3600000
            self.catalog_vectors=vectors(self.catalog[:,1:3])
            _CATALOGS[self.settings['epoch']]=(self.catalog,self.catalog_vectors)
        self.catalog,self.catalog_vectors=_CATALOGS[self.settings['epoch']]
        self.check_cancel()

    def check_cancel(self):
        if self.cancelled():raise InterruptedError(tr('求解已停止；已经通过检查的模型保留'))

    def locate(self,image):
        if self.settings.get('blind_enabled'):
            from .blind_solver import locate, locate_wide
            search = locate_wide if nominal_horizontal_fov(self.settings)>WIDE_FOV_DEG else locate
            try:return search(self,image)
            except ValueError as error:
                self.progress(str(error))
                if not self.settings.get('hint_search_enabled',False):raise
        original=self.settings
        regions=original.get('hint_regions') or [(original['ra_deg'],original['dec_deg'])]
        flags = []
        try:
            for center in regions:
                self.settings=dict(original,ra_deg=center[0],dec_deg=center[1])
                try:return self.locate_hinted(image)
                except ValueError as error:
                    self.progress(str(error))
                    if isinstance(error, CatalogSolveFailure):
                        flags.extend(error.flags)
        finally:self.settings=original
        raise CatalogSolveFailure(tr('自动定位与所选天区均未通过验证，请检查照片质量或补充其他天区提示'),
                                  'seed_search', *flags)

    def locate_hinted(self,image):
        self.check_cancel()
        small=preview(image)
        excluded=None if self.sky_mask is None else cv2.resize(self.sky_mask,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)==0
        background=sep.Background(small,mask=excluded)
        stars=sep.extract(small-background.back(),5,err=max(background.globalrms,1e-6),minarea=3,mask=excluded)
        stars=stars[(stars['b']>0)&(stars['a']<1.7*stars['b'])]
        if self.sky_mask is not None:
            from .sky_region import region_contains
            stars=stars[region_contains(np.column_stack((stars['x'],stars['y'])),(small.shape[1],small.shape[0]),self.sky_mask)]
        stars=np.sort(stars,order='flux')[::-1]
        points=np.column_stack((stars['x'],stars['y']))[:120]
        if len(points)<25:raise CatalogSolveFailure(tr('可用亮星不足，无法搜索星表对应'), 'insufficient_centroids')
        s=self.settings;radius=s['search_radius_deg']
        offsets=[0] if radius==0 else [0,-radius,radius]
        centers=[((s['ra_deg']+dx)%360,np.clip(s['dec_deg']+dy,-80,80)) for dx in offsets for dy in offsets]
        half_diagonal=np.rad2deg(np.arctan(s['sensor_width_mm']*np.hypot(1,image.shape[0]/image.shape[1])/(2*s['focal_mm'])))
        seed_radius=min(60,max(8,half_diagonal+.5))
        # astroalign 使用模块级容差；无论成功、失败或取消，均恢复原值。
        previous_tolerance=astroalign.PIXEL_TOL
        try:
            astroalign.PIXEL_TOL=8
            for step,center in enumerate(centers):
                self.check_cancel()
                self.progress(tr("搜索天区 {v0}/{v1}：赤经 {v2:.1f}°，赤纬 {v3:.1f}°", v0=step + 1, v1=len(centers), v2=center[0], v3=center[1]))
                c,_,_=basis(*center)
                ids=np.flatnonzero(self.catalog_vectors@c>np.cos(np.deg2rad(seed_radius)))[:100]
                if len(ids)<25:continue
                xy=plane(self.catalog[ids,1:3],center)
                for parity in (1,-1):
                    self.check_cancel()
                    try:
                        transform,_=astroalign.find_transform(xy*[parity,1],points,max_control_points=100)
                    except (astroalign.MaxIterError,ValueError):continue
                    self.check_cancel()
                    predicted=transform(xy*[parity,1])
                    distances,nearest=cKDTree(points).query(predicted)
                    _,reverse=cKDTree(predicted).query(points)
                    keep=(distances<8)&(reverse[nearest]==np.arange(len(ids)))
                    if keep.sum()<18:continue
                    pixels=(points[nearest[keep]]+.5)*np.array([image.shape[1]/small.shape[1],image.shape[0]/small.shape[0]])-.5
                    matrix,inliers=cv2.findHomography(xy[keep],pixels,cv2.RANSAC,20)
                    if matrix is not None and inliers.sum()>=12:
                        return (list(map(float,center)),matrix)
        finally:
            astroalign.PIXEL_TOL=previous_tolerance
        raise CatalogSolveFailure(tr('给定天区内未找到可靠对应，请检查天区、视场或改用人工匹配；未生成模型'), 'seed_search')

    def state_from_model(self,record,path,sky_mask=None):
        model=bound_model(record,path)
        if model.camera_calibration_profile.base_projection_type!='rectilinear':
            raise ValueError(tr('当前生成入口只支持普通照片底图；已有其他投影模型仍可用天球导出'))
        center=list(model.pixel_to_sky(model.image_width_px/2,model.image_height_px/2))
        xy=plane(self.catalog[:,1:3],center)
        # 只在前半球附近求值，避免远处残差模型外推。
        c,_,_=basis(*center);ids=np.flatnonzero(self.catalog_vectors@c>np.cos(np.deg2rad(60)))
        pixels=model.sky_to_pixel_points(self.catalog[ids,1:3])
        valid=np.isfinite(pixels).all(axis=1)&(pixels[:,0]>0)&(pixels[:,0]<model.image_width_px)&(pixels[:,1]>0)&(pixels[:,1]<model.image_height_px)
        if sky_mask is not None:
            from .sky_region import region_contains
            valid &= region_contains(pixels,(model.image_width_px,model.image_height_px),sky_mask)
        matrix,inliers=cv2.findHomography(xy[ids[valid]],pixels[valid],cv2.RANSAC,8)
        if matrix is None or inliers.sum()<35:raise CatalogSolveFailure(tr('现有底图模型不足以提供可靠搜索初值'), 'seed_geometry')
        return center,matrix

    @property
    def wide_association_version(self):
        if nominal_horizontal_fov(self.settings)>WIDE_FOV_DEG:
            return WIDE_DETECTION_VERSION, WIDE_ASSOCIATION_VERSION
        return None

    def _refine_catalog_matches(self, catalog_xy, points, matrix, size, initial_radius, wide,
                                orientation_detections=(), wide_profile=None):
        reserved = (self.catalog[:, 0].astype(int) % 4)==0
        used = np.zeros(len(points), dtype=bool)
        if wide:
            used[np.asarray(orientation_detections, dtype=int)] = True
        self.wide_association = None
        for iteration in range(4):
            self.check_cancel()
            radius = initial_radius if iteration==0 else 18
            ids, nearest = _catalog_correspondences(
                matrix, catalog_xy, points, size, radius, ~reserved if wide else None, wide=wide)
            if wide:
                used[nearest] = True
            if len(ids)<35:
                raise CatalogSolveFailure(tr('可靠星表对应不足'), 'training_association')
            refined, inliers = cv2.findHomography(catalog_xy[ids], points[nearest], cv2.RANSAC, 8)
            if refined is None or inliers is None or inliers.sum()<35:
                raise CatalogSolveFailure(tr('可靠星表对应不足'), 'training_association')
            matrix = refined
            selected = inliers.ravel().astype(bool)
            ids, nearest = ids[selected], nearest[selected]
        if wide:
            self.check_cancel()
            blockers = getattr(self, 'wide_aperture_blockers', ())
            cap_competitors = getattr(self, 'wide_cap_competitors', ())
            prediction_options = {}
            if wide_profile is not None:
                profile, hand = wide_profile
                initial, old_pilot = _wide_pilot(matrix, catalog_xy, points, size, ids, nearest)
                visible = _image_star_area(initial, size, self.sky_mask)
                old_visible = _image_star_area(old_pilot, size, self.sky_mask)
                old_support = _wide_training_support(old_pilot, old_visible, points, nearest, size)
                _, previous_points = _wide_training_pairs(
                    old_pilot, points, visible, old_visible, old_support, reserved, blockers, cap_competitors)
                used[previous_points] = True

                def predict(train_ids, train_pixels):
                    return _physical_wide_prediction(profile, hand, self.catalog_vectors, train_ids, train_pixels)

                ids, nearest, pilot, grown = _grow_wide_profile_training(
                    predict, visible, points, size, ids, nearest, reserved, used,
                    blockers, cap_competitors, self.sky_mask, self.check_cancel)
                prediction_options['prediction'] = (initial, pilot)
            ids, nearest, self.wide_association = _freeze_wide_pairs(
                matrix, catalog_xy, points, size, ids, nearest, reserved, used, self.sky_mask,
                blockers, getattr(self, 'wide_shape_rejected_count', 0), cap_competitors,
                getattr(self, 'wide_cap_saturated_count', 0), **prediction_options)
            if wide_profile is not None:
                self.wide_association['physical_profile_training_added'] = grown
                self.wide_association['original_association_training'] = len(previous_points)
            self.wide_association['orientation_training'] = len(orientation_detections)
        return ids, points[nearest], matrix, reserved[ids]

    def solve(self,path,output_stem,seed_state=None,reference_path=None,seed_only=False,relative_matrix=None,
              initial_state=None,*,profile_prediction_source=None,_wide_retry=None):
        self.check_cancel()
        input_signature=signature(path)
        if profile_prediction_source is not None:
            if (input_signature != profile_prediction_source.target_signature or reference_path is None
                    or signature(reference_path) != profile_prediction_source.reference_signature):
                raise ValueError(tr('同镜头先验验证所需的源图像已变化'))
        if _wide_retry is not None and input_signature != _wide_retry['input_signature']:
            raise ValueError(tr('求解期间输入改变，不发布模型'))
        image=read_image(path)
        if image.shape[2] == 4:
            image = np.where(image[..., 3:] > 0, image[..., :3], 0)
        height,width=image.shape[:2]
        if width<300 or height<300:raise ValueError(tr('图像尺寸过小，无法进行当前星表求解'))
        state=initial_state
        if seed_state is not None and reference_path:
            try:
                if relative_matrix is None:relative,_=align(path,reference_path)
                else:relative=relative_matrix
                state=(seed_state[0],np.linalg.inv(relative)@seed_state[1])
            except (ValueError,astroalign.MaxIterError,np.linalg.LinAlgError):
                if seed_only:raise CatalogSolveFailure(tr('此参考视场未找到可靠重叠，保留其他参考帧机会'), 'reference_overlap')
                self.progress(tr('与底图相对匹配未成功，改为在指定天区搜索本帧'))
        if seed_only and state is None:raise CatalogSolveFailure(tr('多参考帧尝试缺少有效初值'), 'seed_geometry')
        if _wide_retry is not None:
            state = _wide_retry['seed']
        if state is None:state=self.locate(image)
        center,matrix=state
        self.progress(tr('提取原尺寸星点，扩展星表对应…'))
        wide = nominal_horizontal_fov(self.settings)>WIDE_FOV_DEG
        profile_options = {}
        if profile_prediction_source is not None:
            if not wide or _wide_retry is not None:
                raise ValueError(tr('仅广角单次备用验证可以使用同镜头先验'))
            profile_record, profile_path = profile_prediction_source.record, profile_prediction_source.path
            profile_model = bound_model(profile_record, profile_path)
            profile = profile_model.camera_calibration_profile
            if (profile_model.image_width_px, profile_model.image_height_px)!=(width,height) or profile.base_projection_type!='rectilinear':
                raise ValueError(tr('同镜头先验与当前原图投影尺寸不一致'))
            hand = np.sign(np.linalg.det(profile_record['payload']['frame_pose']['icrs_to_camera']))
            if hand not in (-1, 1):
                raise ValueError(tr('同镜头先验缺少可靠方位'))
            profile_options['wide_profile'] = (profile, hand)
        cap = 4000 if wide else int(self.settings.get('max_centroid_stars',1200))
        cache_key=(tuple(input_signature),self.settings.get('centroid_method'),cap,None if self.sky_mask is None else self.sky_mask.tobytes())
        if wide:
            cache_key += (WIDE_DETECTION_VERSION,)
        from .analysis_cache import get,put
        disk_points=get('stars',path,cache_key)
        if disk_points is not None:
            points=disk_points
        elif getattr(self,'_points_key',None)==cache_key:
            points=self._points_cache
        elif wide:
            from .centroids import processed_star_detections
            groups = processed_star_detections(image, sky_mask=self.sky_mask, max_stars=cap)
            points = np.vstack([np.column_stack((group, np.full(len(group), kind)))
                                for kind, group in enumerate(groups)])
        elif self.settings.get('centroid_method')=='processed_tiff':
            from .centroids import processed_star_points
            points=processed_star_points(image,sky_mask=self.sky_mask,max_stars=cap)
        elif self.settings.get('centroid_method')=='gaussian_core':
            from .centroids import fitted_star_points
            points=fitted_star_points(image,sky_mask=self.sky_mask)
        else:
            points=star_points(image,sky_mask=self.sky_mask)
        if self.sky_mask is not None:
            from .sky_region import region_contains
            coordinates = points[:,:2] if wide else points
            points=points[region_contains(coordinates,(width,height),self.sky_mask)]
        if disk_points is None:put('stars',path,cache_key,points)
        self._points_key=cache_key;self._points_cache=points
        if wide:
            fits_shape = points[:, 2]==0
            shape_rejected = points[points[:, 2]==1, :2]
            cap_rejected = points[points[:, 2]==2, :2]
            self.wide_shape_rejected_count = len(shape_rejected)
            points = points[fits_shape, :2]
            x, y = np.rint(np.vstack((points, cap_rejected))).astype(int).T
            plateau = np.sum([image[y+dy,x+dx,1]>=65000 for dy in (-1,0,1) for dx in (-1,0,1)], axis=0)
            saturated, cap_saturated = np.split(plateau>=5, [len(points)])
            self.wide_cap_competitors = cap_rejected[~cap_saturated]
            self.wide_cap_saturated_count = int(cap_saturated.sum())
            # Detections with uncertain centroids still veto association
            # within the full aperture; lower-ranked detections compete separately.
            self.wide_aperture_blockers = np.vstack((shape_rejected, points[saturated], cap_rejected[cap_saturated]))
            points = points[~saturated]
        del image
        if len(points)<40:raise CatalogSolveFailure(tr('未饱和星点不足，无法精修模型'), 'insufficient_centroids')
        initial_radius = 120 if initial_state is not None else 35
        orientation_detections = () if _wide_retry is None else _wide_retry['orientation_detections']
        catalog_xy=plane(self.catalog[:,1:3],center)
        if initial_state is not None and not wide:
            # A coarse ground pose may be displaced by nearby-object parallax.
            # Find a bounded stellar translation before nearest-neighbour
            # association; this is only an initial guess, never acceptance.
            predicted=transform_points(matrix,catalog_xy)
            valid=np.isfinite(predicted).all(axis=1)&(predicted[:,0]>0)&(predicted[:,0]<width)&(predicted[:,1]>0)&(predicted[:,1]<height)
            if self.sky_mask is not None:
                from .sky_region import region_contains
                valid &= region_contains(predicted,(width,height),self.sky_mask)
            probe=predicted[valid][:200];tree=cKDTree(points);best=(0,0,0)
            for dy in range(-120,121,8):
                self.check_cancel()
                for dx in range(-120,121,8):
                    distance,nearest=tree.query(probe+[dx,dy])
                    count=len(np.unique(nearest[distance<7]))
                    if count>best[0]:best=(count,dx,dy)
            if best[0]>=20:
                matrix=np.array([[1,0,best[1]],[0,1,best[2]],[0,0,1.]])@matrix
        # A coarse ground pose may include modest parallax. Later iterations
        # always use the same reciprocal association radius.
        ids, pixels, matrix, heldout = self._refine_catalog_matches(
            catalog_xy, points, matrix, (width,height), initial_radius=initial_radius, wide=wide,
            orientation_detections=orientation_detections, **profile_options)
        if wide:
            stem = Path(output_stem)
            if profile_prediction_source is not None:
                self.wide_association['physical_profile_source'] = dict(
                    image_signature=profile_record['image_signature'], model=profile_record.get('origin'))
            association_path = stem.with_name(stem.name+'_association.json')
            if association_path.exists():
                raise FileExistsError(tr('诊断文件已存在，请使用新批次目录'))
            save_project(association_path, self.wide_association)
        count_flags = []
        if (~heldout).sum() < 30:
            count_flags.append('insufficient_training')
        if heldout.sum() < 12:
            count_flags.append('insufficient_holdout')
        if count_flags:
            raise CatalogSolveFailure(tr('不足 30 颗拟合星或 12 颗保留星，不发布模型'), *count_flags)
        coverage=cv2.contourArea(cv2.convexHull((pixels/[width,height]).astype(np.float32)))
        sky_fraction=1. if self.sky_mask is None else float(self.sky_mask.mean())
        if self.sky_mask is None:
            if coverage<.15:raise CatalogSolveFailure(tr('星表对应覆盖太集中，不发布整幅图模型'), 'field_coverage')
        elif coverage<.03 or coverage/max(sky_fraction,1e-9)<.3:
            raise CatalogSolveFailure(tr('天空区域内星点分布不足，不发布区域模型'), 'field_coverage')
        self.check_cancel();self.progress(tr("拟合 {v0} 颗星，保留 {v1} 颗检验…", v0=int((~heldout).sum()), v1=int(heldout.sum())))
        f=width*self.settings['focal_mm']/self.settings['sensor_width_mm']
        intrinsics=np.array([[f,0,width/2],[0,-f,height/2],[0,0,1.]])
        c,e,n=basis(*center);sky_to_plane=np.vstack((1500*e,-1500*n,c))
        u,_,vt=np.linalg.svd(np.linalg.inv(intrinsics)@matrix@sky_to_plane)
        model_class()
        from meteoralign.source_model import fit_source_astrometric_model
        fit_options = {}
        if wide:
            # Lens distortion is smooth. Interpolating every noisy training
            # centroid exactly can imprint blended stars onto a wide field.
            fit_options['residual_anchor_mask'] = np.zeros(int((~heldout).sum()), dtype=bool)
        if profile_prediction_source is None and getattr(self,'fixed_profile_record',None) is not None:
            from meteoralign.source_model import fit_source_astrometric_model_with_fixed_profile
            profile_source,profile_path=self.fixed_profile_record
            profile_model=bound_model(profile_source,profile_path)
            if (profile_model.image_width_px,profile_model.image_height_px)!=(width,height):raise ValueError(tr('共享镜头模型尺寸不一致'))
            model=fit_source_astrometric_model_with_fixed_profile(self.catalog[ids[~heldout],1:3],pixels[~heldout],(width,height),profile_model.camera_calibration_profile,initial_rotation_matrix=u@vt,profile_source_path=profile_source['origin'],**fit_options)
        else:
            model=fit_source_astrometric_model(self.catalog[ids[~heldout],1:3],pixels[~heldout],(width,height),matching_model='rectilinear',initial_rotation_matrix=u@vt,**fit_options)
        self.check_cancel()
        validation = 'fixed selected correspondences; HIP modulo 4 holdout, not blind validation'
        if wide:
            validation = ('unique fixed correspondences from a training-only optical predictor; HIP modulo 4 excluded from training; '
                          'initial seed may share detections; not blind validation')
        frame = model.to_frame_astrometric_model(fit_metadata=dict(
            catalog='Hipparcos I/239', catalog_epoch=1991.25, proper_motion_epoch=self.settings['epoch'],
            solver='wide_catalog_v1' if wide else 'hinted_catalog_v1', settings=self.settings, validation=validation))
        errors=np.linalg.norm(frame.sky_to_pixel_points(self.catalog[ids[heldout],1:3])-pixels[heldout],axis=1)
        metrics=dict(matched=len(ids),fit=int((~heldout).sum()),heldout=int(heldout.sum()),median_px=float(np.median(errors)),p95_px=float(np.percentile(errors,95)),max_px=float(errors.max()),coverage_fraction=coverage)
        if wide:
            metrics['association'] = self.wide_association
            quadrants, required = wide_edge_support(pixels[heldout], (width,height), self.sky_mask)
            metrics['edge_holdout_quadrants'] = quadrants
            metrics['edge_expected_quadrants'] = required
            radii = np.linalg.norm((pixels[heldout] - [width/2, height/2]) / [width/2, height/2], axis=1)
            edge_errors = errors[radii>=WIDE_EDGE_RADIUS]
            metrics['edge_heldout'] = int(len(edge_errors))
            if len(edge_errors):
                metrics['edge_p95_px'] = float(np.percentile(edge_errors,95))
                metrics['edge_max_px'] = float(edge_errors.max())
        if self.sky_mask is not None:metrics.update(sky_fraction=sky_fraction,coverage_relative_to_sky=coverage/sky_fraction,scope='sky region only; no terrain calibration')
        diagnostic=Path(output_stem).with_name(Path(output_stem).name+'_diagnostic.json')
        if diagnostic.exists():raise FileExistsError(tr('诊断文件已存在，请使用新批次目录'))
        failure = _holdout_failure(metrics, errors)
        save_project(diagnostic, finite_json(dict(settings=self.settings, metrics=metrics,
            heldout_pixels=pixels[heldout].tolist(), errors_px=errors.tolist(),
            failure_flags=[] if failure is None else failure.flags)))
        if failure is not None:
            if wide and _wide_retry is None and required and profile_prediction_source is None:
                return self._try_wide_recenter(path, output_stem, state, (width, height), points,
                                               initial_state, initial_radius, required, input_signature, failure)
            raise failure
        pairs=[dict(hip=int(self.catalog[i,0]),icrs_deg=self.catalog[i,1:3].tolist(),pixel=pixel.tolist(),heldout=bool(hold)) for i,pixel,hold in zip(ids,pixels,heldout)]
        self.check_cancel()
        if signature(path)!=input_signature:raise ValueError(tr('求解期间输入改变，不发布模型'))
        output_stem=Path(output_stem)
        candidate=output_stem.with_name(output_stem.name+'_candidate.json')
        final=output_stem.with_suffix('.json')
        if candidate.exists() or final.exists():raise FileExistsError(tr('模型输出已存在，请使用新的批次目录'))
        save_project(candidate,finite_json(frame.to_json_payload(source_image=dict(path=str(Path(path).resolve())),fit_pairs=pairs)))
        record=inspect_model(candidate,path)
        self.check_cancel()
        if signature(path)!=input_signature:raise ValueError(tr('检查期间输入改变，不发布模型'))
        if profile_prediction_source is not None:
            if (signature(reference_path) != profile_prediction_source.reference_signature
                    or not model_current(profile_record, profile_path)):
                raise ValueError(tr('同镜头先验验证所需的参考图像已变化，不发布模型'))
        candidate.rename(final)
        record['origin']=str(final.resolve());record['validation']=metrics;record['solver_settings']=self.settings
        save_project(output_stem.with_name(output_stem.name+'_validation.json'),dict(metrics=metrics,pairs=pairs))
        record['region_input']=getattr(self,'region_input',None)
        return record,(center,matrix)

    def _try_wide_recenter(self, path, output_stem, state, size, points, initial_state,
                           radius, required, input_signature, failure):
        old_center, initial_matrix = state
        unreserved = (self.catalog[:, 0].astype(int) % 4) != 0
        catalog_xy = plane(self.catalog[:, 1:3], old_center)
        try:
            anchors, used = _catalog_correspondences(initial_matrix, catalog_xy, points, size, radius,
                                                    unreserved, wide=True)
            if len(anchors) < 35:
                raise ValueError(tr('训练匹配不足'))
            center, matrix = _wide_image_center(old_center, initial_matrix, size, self.catalog_vectors[anchors])
            clipping = _wide_seed_clipping(old_center, initial_matrix, center, size, self.sky_mask, required)
        except (ValueError, np.linalg.LinAlgError):
            raise failure from None
        # A wholly clipped required quadrant cannot supply independent evidence
        # through this tangent plane. Partial clipping alone does not justify a retry.
        if not any(row['samples'] and row['outside']==row['samples'] for row in clipping.values()):
            raise failure
        if signature(path) != input_signature:
            raise ValueError(tr('求解期间输入改变，不发布模型'))
        self.check_cancel()
        stem = Path(output_stem)
        audit = dict(old_center=list(old_center), target_center=center, clipped_required_quadrants=clipping,
                     orientation_training=int(len(used)), original_failure=str(failure),
                     original_failure_flags=failure.flags)
        save_project(stem.with_name(stem.name + '_target-centered-seed.json'), audit)
        self.progress(tr('原切平面未覆盖完整可信边缘，使用同一初值换到目标视场重新验证'))
        try:
            record, result_state = self.solve(path, stem.with_name(stem.name + '_target-centered'),
                initial_state=initial_state, _wide_retry=dict(seed=(center, matrix), orientation_detections=used,
                                                              input_signature=input_signature))
        except ValueError as error:
            raise CatalogSolveFailure(tr("{failure}；换到目标视场后：{error}", failure=failure, error=error),
                                      *failure.flags, *getattr(error, 'flags', ())) from error
        record['wide_recenter'] = audit
        return record, result_state


def run_catalog_job(project,settings,output,on_result,progress=lambda text:None,cancelled=lambda:False,solver_class=CatalogSolver):
    """底图优先，单帧失败继续；仅回传通过检查或明确复用的模型。"""
    settings=validate_settings(settings)
    if settings.get('batch_neighbors'):
        from .batch_solver import run_batch_job
        return run_batch_job(project,settings,output,on_result,progress,cancelled,solver_class)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest={'status':'running','settings':settings,'results':[]}
    def write():save_project(output/'solve-result.json',manifest)
    write()
    try:
        solver=solver_class(settings,progress,cancelled)
        solver.check_cancel()
        reference=None;state=None
        if not settings.get('independent',False):
            reference=project['reference'];old=project.get('reference_astrometry')
            if settings['reuse_existing'] and model_current(old,reference):
                state=solver.state_from_model(old,reference);record=old;status='reused'
            else:
                progress(tr('求解共同底图…'))
                record,state=solver.solve(reference,output/'reference_model');status='solved'
            manifest['results'].append(dict(id='reference',status=status,validation=record.get('validation')))
            on_result(-1,record,manifest['results'][-1]);write()
        for index,item in enumerate(project['sources']):
            solver.check_cancel()
            if not item.get('enabled',True):continue
            if role_of(item)!='sky':
                row=dict(id=item['id'],status='skipped',reason=tr('素材类型为')+ROLES[role_of(item)]+tr('；混合画面需天空区域功能，当前不送入求解'))
                manifest['results'].append(row);on_result(index,None,row);write();continue
            progress(tr("素材 {v0}/{v1}：{v2}", v0=index + 1, v1=len(project['sources']), v2=item['id']))
            try:
                old=item.get('astrometry')
                if settings['reuse_existing'] and model_current(old,item['path']):
                    record,status=old,'reused'
                else:
                    record,_=solver.solve(item['path'],output/f'source_{index+1:04d}_model',state,reference)
                    status='solved'
                row=dict(id=item['id'],status=status,validation=record.get('validation'))
                manifest['results'].append(row);on_result(index,record,row)
            except InterruptedError:raise
            except Exception as error:
                row=dict(id=item['id'],status='failed',reason=str(error),old_model_preserved=model_current(item.get('astrometry'),item['path']))
                manifest['results'].append(row);on_result(index,None,row)
            write()
        manifest['status']='completed_with_failures' if any(row['status']=='failed' for row in manifest['results']) else 'completed'
    except InterruptedError as error:
        manifest.update(status='cancelled',reason=str(error))
    except Exception as error:
        manifest.update(status='failed',reason=str(error))
    write()
    return manifest
