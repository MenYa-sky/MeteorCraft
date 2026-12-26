"""Star measurements and camera orientation for an adopted panorama."""
from .i18n import tr
import math

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .blind_solver import engine
from .catalog_solver import vectors
from .image_input import read_image


def check(cancelled):
    if cancelled():
        raise InterruptedError(tr("星点对齐已停止。"))


def peaks(path, *, sky_disk=None, limit=500, upper=False):
    image = read_image(path)
    h, w = image.shape[:2]
    scale = min(1., 2200 / max(h, w))
    green = image[..., 1]
    if image.shape[2] == 4:
        green = np.where(image[..., 3] > 0, green, 0)
    small = cv2.resize(green, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    valid = np.ones(small.shape, bool)
    if image.shape[2] == 4:
        alpha = cv2.resize(image[..., 3], small.shape[::-1], interpolation=cv2.INTER_AREA)
        valid &= cv2.erode(alpha, np.ones((9, 9), np.uint8)) > 0
    del image, green
    stars = _centroids(small, valid, limit, sky_disk, upper)
    return (stars + .5)*[w/small.shape[1], h/small.shape[0]]-.5, np.array([w,h])


def external_peaks(path, cancelled, *, limit=2500):
    """Measure peaks within nontransparent coverage on the native panorama grid."""
    import tifffile
    from .external_tiff import coordinates, preview_rgba
    check(cancelled)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        sample = preview_rgba(path, page, cancelled, max_edge=2200)
        h, w = page.shape[:2]
    check(cancelled)
    valid = cv2.erode(sample[..., 3], np.ones((9, 9), np.uint8)) > 0
    stars = _centroids(sample[..., 1], valid, limit, unique=True)
    pitch, offset = coordinates((w,h), sample.shape[1::-1])
    check(cancelled)
    return stars*pitch + offset, np.array([w,h])


def _centroids(small, valid, limit, sky_disk=None, upper=False, *, unique=False):
    height, width = small.shape
    yy, xx = np.ogrid[:height, :width]
    if sky_disk:
        cx, cy, radius = sky_disk
        valid &= (xx-cx*width)**2 + (yy-cy*height)**2 < (radius*width)**2
    if upper:
        valid &= yy < height*.65
    gray = small.astype(np.float32)
    response = gray-cv2.GaussianBlur(gray, (0, 0), 3)
    smooth = cv2.GaussianBlur(response, (0, 0), .65)
    y, x = np.where(valid & (smooth == maximum_filter(smooth, size=7)) & (smooth > 0))
    dy, dx = np.mgrid[-2:3, -2:3]
    stars = []
    strongest = np.argsort(-smooth[y, x])
    if unique:
        # Each star may land exactly between pixels, producing a plateau of tied maxima.
        claimed = np.zeros(small.shape, bool)
    else:
        strongest = strongest[:limit]
    for index in strongest:
        a, b = x[index], y[index]
        if min(a, b, width-a, height-b) < 4:
            continue
        if unique and claimed[b,a]:
            continue
        patch = response[b-2:b+3, a-2:a+3]
        weight = np.maximum(patch-.18*patch.max(), 0)
        if weight.sum():
            stars.append([a+(weight*dx).sum()/weight.sum(), b+(weight*dy).sum()/weight.sum()])
            if unique:
                claimed[b-3:b+4, a-3:a+4] = True
                if len(stars) >= limit:
                    break
    return np.asarray(stars).reshape(-1, 2)


def rotation(first, second):
    u, _, vt = np.linalg.svd(first.T @ second)
    return u @ vt


def identify(rays, cancelled, *, windows=12):
    """Identify individual stars in tangent windows of a possibly curved field."""
    axes = []
    for axis in rays[:120]:
        if not any(axis @ earlier > .978 for earlier in axes):
            axes.append(axis)
    for axis in [np.array([0., 0., 1.]), *axes[:windows]]:
        check(cancelled)
        right = np.cross([0, 1, 0], axis)
        if np.linalg.norm(right) < .01:
            continue
        right /= np.linalg.norm(right)
        depth = rays @ axis
        xy = 500 + (500/np.tan(np.deg2rad(13)) *
                    np.column_stack([rays@right, rays@np.cross(axis, right)]) /
                    np.maximum(depth, 1e-8)[:, None])
        idx = np.flatnonzero((np.abs(xy-500).max(axis=1)<499) & (depth>0))[:80]
        if len(idx)<10:
            continue
        for flip in (False, True):
            check(cancelled)
            sample = xy[idx].copy()
            if flip:
                sample[:,0] = 1000-sample[:,0]
            # A blind identification may initially use validation stars. Remove
            # them and require an independent solve before adopting the pose.
            active = np.arange(len(sample))
            while len(active) >= 10:
                check(cancelled)
                result = engine().solve_from_centroids(
                    sample[active, ::-1], (1000, 1000), fov_estimate=26, fov_max_error=4,
                    pattern_checking_stars=12, match_radius=.007, match_threshold=1e-7,
                    solve_timeout=700, return_matches=True)
                if result.get("RA") is None or len(result["matched_stars"]) < 8:
                    break
                hits = cKDTree(sample[active]).query(np.asarray(result["matched_centroids"])[:, ::-1])[1]
                hits = active[hits]
                world = vectors(np.asarray(result["matched_stars"])[:, :2])
                cat_idx = cKDTree(engine().star_table[:, 2:5]).query(world)[1]
                reserved = engine().star_catalog_IDs.reshape(-1)[cat_idx] % 4 == 0
                if not reserved.any():
                    return idx[hits], world, rotation(rays[idx[hits]], world)
                active = active[~np.isin(active, hits[reserved])]
    raise ValueError(tr("未能可靠识别重叠星场，请补选同名星。"))


def camera_rays(points, size, kind, focal, params):
    xy = (points - (size-1)/2 - params[4:6]*size) / (focal*np.exp(params[3]))
    radius = np.linalg.norm(xy, axis=1)
    angle = np.arctan(radius) if kind == "rectilinear" else radius
    angle = angle*(1+params[6]*angle**2+params[7]*angle**4)
    return np.column_stack([xy*(np.sin(angle)/np.maximum(radius,1e-12))[:,None], np.cos(angle)])


def monotone(points, size, kind, focal, params):
    center = (size-1)/2 + params[4:6]*size
    radius = np.linalg.norm(points-center, axis=1).max() / (focal*np.exp(params[3]))
    angles = np.linspace(0, np.arctan(radius) if kind=="rectilinear" else radius, 100)
    slope = 1 + 3*params[6]*angles**2 + 5*params[7]*angles**4
    angle = angles[-1]*(1+params[6]*angles[-1]**2+params[7]*angles[-1]**4)
    return slope.min() > 0 and angle < np.pi


def fit_camera(points, rays, size, kind, focal, initial, params=None):
    def residual(v):
        projected = camera_rays(points,size,kind,focal,v) @ initial @ Rotation.from_rotvec(v[:3]).as_matrix()
        return ((projected-rays)*1000).ravel()
    return least_squares(residual, np.zeros(8) if params is None else params, loss='soft_l1',
                         bounds=([-1]*3+[-.8,-.15,-.15,-.7,-.4],[1]*3+[.8,.15,.15,.7,.4]),
                         max_nfev=150).x


def _equivalent_mm(tags):
    # 41989 is 35 mm equivalent. The adjacent physical focal length is not interchangeable.
    try:
        exif = tags.valueof(34665, {})
        value = exif.get('FocalLengthIn35mmFilm') if isinstance(exif, dict) else None
        if value is None:
            value = tags.valueof(41989)
        if isinstance(value, tuple):
            numerator, denominator = value
            value = numerator / denominator
        focal = float(value)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError, OSError):
        return None
    return focal if math.isfinite(focal) and focal > 0 else None


def _camera_trials(w, h, square, equivalent):
    legacy = [('equidistant',w*.8/np.pi), ('rectilinear',w*20/36)]
    if not square:
        legacy.reverse()
    legacy += [('rectilinear',w*14/36), ('rectilinear',w*35/36), ('equidistant',w/np.pi)]
    if equivalent is None:
        return legacy

    # Use diagonal angles so the same EXIF hint works in either orientation.
    diagonal = math.hypot(w, h)
    full_frame_diagonal = math.hypot(36, 24)
    angle = 2 * math.atan2(full_frame_diagonal / 2, equivalent)
    if not math.radians(1) < angle < math.radians(175):
        return legacy
    rectilinear = ('rectilinear', equivalent * (diagonal / full_frame_diagonal))
    # Do not repeat an expensive identification for the same focal seed.
    for trial in legacy:
        if trial[0] == 'rectilinear' and math.isclose(trial[1], rectilinear[1]):
            rectilinear = trial
            break
    # For a diagonal fisheye, opposing corners span roughly pi radians.
    diagonal_fisheye = ('equidistant', diagonal * .98 / math.pi)
    if square:
        trials = [legacy[0], rectilinear, *legacy[1:], diagonal_fisheye]
    elif angle > math.radians(120):
        trials = [diagonal_fisheye, rectilinear, *legacy]
    else:
        trials = [rectilinear, *legacy, diagonal_fisheye]
    return list(dict.fromkeys(trials))


def solve_photo(path, cancelled, *, measurements=None):
    import tifffile
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        h,w = page.imagelength, page.imagewidth
        equivalent = _equivalent_mm(page.tags)
    square = min(w,h)/max(w,h)>.94
    points,size = (peaks(path, sky_disk=(.495,.49,.34) if square else None, upper=not square)
                   if measurements is None else measurements)
    if len(points) < 12:
        raise ValueError(tr("素材可辨星点不足，请在重叠天空补选同名星。"))
    trials = _camera_trials(w, h, square, equivalent)
    catalog = engine().star_table[:,2:5].astype(float)
    tree = cKDTree(catalog)
    hold = engine().star_catalog_IDs.reshape(-1)%4==0
    for kind,focal in trials:
        try:
            seed, sky, initial = identify(camera_rays(points,size,kind,focal,np.zeros(8)),cancelled)
        except ValueError:
            continue
        params = fit_camera(points[seed],sky,size,kind,focal,initial)
        for tol in (.85,.65,.45,.28,.2,.14):
            check(cancelled)
            orient = initial @ Rotation.from_rotvec(params[:3]).as_matrix()
            measured = camera_rays(points,size,kind,focal,params) @ orient
            dist,idx = tree.query(measured)
            reverse = cKDTree(measured).query(catalog)[1]
            good = ((dist<np.deg2rad(tol)) & (reverse[idx]==np.arange(len(points)))
                    & ~hold[idx] & (engine().star_table[idx,5]<6))
            if good.sum()>=13:
                params = fit_camera(points[good],catalog[idx[good]],size,kind,focal,initial,params)
        orient = initial @ Rotation.from_rotvec(params[:3]).as_matrix()
        measured = camera_rays(points,size,kind,focal,params) @ orient
        dist,idx = tree.query(measured)
        reverse = cKDTree(measured).query(catalog)[1]
        good = ((dist<np.deg2rad(.14)) & (reverse[idx]==np.arange(len(points)))
                & ~hold[idx] & (engine().star_table[idx,5]<6))
        if good.sum()>=16 and monotone(points[good],size,kind,focal,params):
            model=dict(size=size.tolist(),kind=kind,focal=float(focal),params=params.tolist(),orientation=orient.tolist())
            return model,points,tree.query(sky)[1]
    raise ValueError(tr("未找到可靠的镜头与星空朝向，请在重叠天空补选同名星。"))
