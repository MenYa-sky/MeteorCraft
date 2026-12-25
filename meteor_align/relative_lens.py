"""Optional shared optical prior built from camera-only, source-bound evidence."""
from .i18n import tr
import cv2
import numpy as np
from .astrometry import bound_model
from .batch_solver import frame_metadata
from .project import signature
from .wide_profile import optical_identity, wide_validated


def _basis(xy):
    x, y = xy.T
    return np.column_stack((x, y, x*x, x*y, y*y, x*x*x, x*x*y, x*y*y, y*y*y))


def displacement(points, lens):
    xy = (points - np.asarray(lens['center'])) / lens['span']
    return _basis(xy) @ np.asarray(lens['coefficients'])


def sample_grid(size, count):
    w, h = size
    x, y = np.meshgrid(np.linspace(0, w - 1, count), np.linspace(0, h - 1, count))
    return np.c_[x.ravel(), y.ravel()]


def shared_prior(items, initial, size, diagnostics=None):
    evidence = diagnostics if diagnostics is not None else {}
    evidence.update(status='fallback', rejected=[])

    def fallback(reason):
        evidence['reason'] = reason
        return None

    # File signatures are checked separately from optional optics metadata.
    inputs = {item['id']: signature(item['path']) for item in items}
    usable = []
    for item in items:
        record = item.get('astrometry')
        if record is not None:
            if isinstance(record, dict):
                usable.append(item)
            else:
                evidence['rejected'].append(dict(id=item['id'], reason=tr('模型记录格式不可用')))
    optics = []
    for item in items:
        sid, path = item['id'], item['path']
        try:
            optics.append(optical_identity(path, frame_metadata(path)))
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            if signature(path) != inputs[sid]:
                raise ValueError(tr('读取镜头信息期间输入图像已变化：') + sid) from error
            return fallback(tr("{sid}：无法核对同镜头元数据，保留针孔初值", sid=sid))
    def geometry_identity(optical):
        identity, processing, _ = optical
        # ICC conversion and container precision affect colour, not sample
        # positions. Other private processing recipes must fully agree.
        if processing[0] == 'meteorcraft_srgb_working_copy_v1':
            processing = processing[:2]
        return identity, processing

    if not all(geometry_identity(optics[0]) == geometry_identity(other) for other in optics[1:]):
        return fallback(tr('相机、镜头或几何处理标识不一致'))

    models = []
    grid = sample_grid(size, 13)
    for item in usable:
        sid = item['id']
        record = item['astrometry']
        validation = record.get('validation')
        if (not wide_validated(record) or sorted(validation['edge_expected_quadrants']) != [0, 1, 2, 3]
                or not isinstance(validation.get('coverage_fraction'), (float, int))
                or not .55 <= validation['coverage_fraction'] <= 1.
                or validation['heldout'] < 30):
            evidence['rejected'].append(dict(id=sid, reason=tr('模型独立留出或全幅覆盖不足')))
            continue
        if record.get('image_signature') != inputs[sid]:
            evidence['rejected'].append(dict(id=sid, reason=tr('旧模型与当前原片签名不一致')))
            continue
        try:
            model = bound_model(record, item['path'])
            profile = model.camera_calibration_profile
            f = profile.scale_x_px
            cx, cy = profile.principal_point_x_px, profile.principal_point_y_px
            meta = record['payload'].get('fit_metadata') or {}
            if meta.get('solver') not in ('wide_catalog_v1', 'wide_reference_overlap_v1') and not record['payload'].get('fit_pairs'):
                raise ValueError(tr('缺少匹配证据'))
            if (profile.base_projection_type != 'rectilinear' or (model.image_width_px, model.image_height_px) != size
                    or not np.isfinite([f, cx, cy]).all() or abs(f / initial[0] - 1) > .12
                    or np.max(np.abs(np.asarray([cx, cy]) - initial[1:]) / size) > .035):
                raise ValueError(tr('镜头模型投影、大小或参数不兼容'))
            _projection(profile, grid, initial)
            models.append((item, profile, [f, cx, cy]))
        except (AttributeError, ValueError, TypeError, KeyError, IndexError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, cv2.error) as error:
            if signature(item['path']) != inputs[sid]:
                raise ValueError(tr('检查镜头模型期间输入图像已变化：') + sid) from error
            evidence['rejected'].append(dict(id=sid, reason=tr("镜头模型无效：{error}", error=error)))
    while len(models) >= 3:
        intrinsics = np.median([model[2] for model in models], axis=0)
        proposals, valid = [], []
        for entry in models:
            try:
                proposals.append(_projection(entry[1], grid, intrinsics))
                valid.append(entry)
            except (AttributeError, ValueError, TypeError, KeyError, IndexError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, cv2.error) as error:
                evidence['rejected'].append(dict(id=entry[0]['id'], reason=tr("共同内参投影无效：{error}", error=error)))
        if len(valid) == len(models):
            break
        models = valid
    else:
        return fallback(tr('适用且可信的同镜头模型不足三份'))
    if any(signature(item['path']) != inputs[item['id']] for item in items):
        raise ValueError(tr('镜头先验准备期间输入图像已变化'))
    proposals = np.asarray(proposals)
    _, cx, cy = intrinsics
    center = [float(cx), float(cy)]
    span = float(max(size))
    basis = _basis((grid - center) / span)
    block = np.indices((13, 13))
    use = ((block[1] + 2 * block[0]) % 4 != 0).ravel()
    correction = np.median(proposals, axis=0)
    # The averaged field can contain a constant principal-point term.
    shift = correction[84]
    target = correction - shift
    try:
        coefficients = np.linalg.lstsq(basis[use], target[use], rcond=None)[0]
    except np.linalg.LinAlgError:
        return fallback(tr('共享平滑光学初值拟合失败'))
    median_fit = basis @ coefficients - target
    if (np.percentile(np.linalg.norm(proposals - correction, axis=2), 90) > span * .006
            or np.percentile(np.linalg.norm(median_fit[~use], axis=1), 95) > span * .002
            or np.max(np.abs(correction)) > span * .035):
        return fallback(tr('模型间差异或平滑留出误差超限'))
    lens = dict(center=center, span=span, coefficients=coefficients.tolist(),
                shift=shift.tolist())
    check = sample_grid(size, 25)
    error = np.linalg.norm(warp(unwarp(check, lens), lens) - check, axis=1)
    if not np.isfinite(error).all() or error.max() > .01:
        return fallback(tr('共享光学初值正逆投影误差超限'))
    evidence['status'] = 'accepted'
    return dict(intrinsics=intrinsics.tolist(), lens=lens, contributors=[
        dict(id=item['id'], image_signature=inputs[item['id']]) for item, _, _ in models],
        roundtrip_max_px=float(error.max()), fit_p95_px=float(np.percentile(np.linalg.norm(median_fit[~use], axis=1), 95)))


def _projection(profile, grid, intrinsics):
    f, cx, cy = intrinsics
    normalized = (grid - [cx, cy]) / f
    rays = np.c_[normalized[:, 0], -normalized[:, 1], np.ones(len(grid))]
    vectors = rays / np.linalg.norm(rays, axis=1)[:, None]
    projected = np.asarray(profile.camera_ray_to_pixel_points(vectors))
    if projected.shape != grid.shape or not np.isfinite(projected).all():
        raise ValueError(tr('相机射线到像素投影无效'))
    return projected - grid


def warp(points, lens):
    if lens.get('kind') == 'radial_inverse_v1':
        center = np.asarray(lens['center'])
        ideal = (np.asarray(points) - center) / lens['span']
        r2 = np.sum(ideal*ideal, axis=1, keepdims=True)
        scale = np.ones_like(r2)
        for _ in range(7):
            term = lens['k']*r2*scale**2
            scale -= (scale*(1+term)-1)/(1+3*term)
        return center + ideal*scale*lens['span']
    return points + displacement(points, lens) + lens['shift']


def unwarp(points, lens):
    if lens.get('kind') == 'radial_inverse_v1':
        center = np.asarray(lens['center'])
        xy = (np.asarray(points) - center) / lens['span']
        return center + xy*(1+lens['k']*np.sum(xy*xy, axis=1, keepdims=True))*lens['span']
    ideal = np.asarray(points, float).copy()
    for _ in range(7):
        ideal = points - displacement(ideal, lens) - lens['shift']
    return ideal
