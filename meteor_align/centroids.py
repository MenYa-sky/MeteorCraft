"""可选的局部星核拟合，避免宽窗口内邻星直接拉动质心。"""
import numpy as np


def fitted_star_points(image,sky_mask=None):
    from scipy.optimize import least_squares
    from .core import star_points
    seeds=star_points(image,sky_mask=sky_mask);points=[]
    yy,xx=np.mgrid[-5:6,-5:6]
    for x,y in seeds:
        ix,iy=round(x),round(y)
        patch=image[iy-5:iy+6,ix-5:ix+6,1].astype(float)
        if patch.shape!=(11,11) or patch.max()>=65000:continue
        low=np.percentile(patch,20);amplitude=patch.max()-low
        if amplitude<=0:continue
        data=(patch-low)/amplitude
        def residual(p):
            cx,cy,sx,sy,amp,bg=p
            return (amp*np.exp(-.5*((xx-cx)**2/sx**2+(yy-cy)**2/sy**2))+bg-data).ravel()
        result=least_squares(residual,[x-ix,y-iy,1.5,1.5,1,0],bounds=([-3,-3,.5,.5,0,-1],[3,3,4,4,3,1]),loss='soft_l1',f_scale=.1,max_nfev=50)
        cx,cy,sx,sy,amp,bg=result.x
        if result.success and max(abs(cx),abs(cy))<2.9 and max(sx,sy)<3.9:
            points.append([ix+cx,iy+cy])
    return np.asarray(points,dtype=float).reshape(-1,2)


def processed_star_points(image, sky_mask=None, max_stars=4000, *, include_shape_rejected=False):
    """已拉伸 TIFF 原尺寸连通星斑质心；不因窗口中的饱和邻星丢弃目标。"""
    fitted, shape_rejected, _ = _processed_star_detections(
        image, sky_mask, max_stars, include_shape_rejected, False)
    return (fitted, shape_rejected) if include_shape_rejected else fitted


def processed_star_detections(image, sky_mask=None, max_stars=4000):
    """Return fit candidates and two kinds of detected-only competitors."""
    return _processed_star_detections(image, sky_mask, max_stars, True, True)


def _processed_star_detections(image, sky_mask, max_stars, include_shape, include_cap):
    import cv2
    import sep
    # SEP subtracts the background in place; never mutate caller-owned luminance.
    plane = np.array(image if image.ndim == 2 else image[:, :, 1], dtype=np.float32, order="C", copy=True)
    excluded = None if sky_mask is None else cv2.resize(
        sky_mask, (plane.shape[1], plane.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
    background = sep.Background(plane, mask=excluded)
    plane -= background.back()
    stars = sep.extract(plane, 5, err=max(background.globalrms, 1e-6),
                        minarea=5, mask=excluded, deblend_cont=.005)
    h, w = plane.shape
    shape_ok = (stars['b'] > .5) & (stars['a'] < 12) & (stars['a'] < 3 * stars['b'])
    inside = ((stars['x'] > 15) & (stars['x'] < w-15)
              & (stars['y'] > 15) & (stars['y'] < h-15))
    ranked = np.sort(stars[inside & shape_ok], order='flux')[::-1]

    def centers(components):
        points = np.column_stack((components['x'], components['y']))
        if sky_mask is not None:
            from .sky_region import region_contains
            points = points[region_contains(points, (w, h), sky_mask)]
        return points

    fitted = centers(ranked[:max_stars])
    shape_rejected = centers(stars[inside & ~shape_ok]) if include_shape else None
    cap_rejected = centers(ranked[max_stars:]) if include_cap else None
    return fitted, shape_rejected, cap_rejected


def native_star_tile(chunk, origin, bounds, per_tile):
    """Measure one overlapping tile and keep the stars owned by its centre region."""
    import cv2
    plane = chunk
    if chunk.ndim == 3:
        plane = chunk[..., 0] if chunk.shape[2] == 2 else cv2.cvtColor(chunk[..., :3], cv2.COLOR_RGB2GRAY)
    mask = None
    if chunk.ndim == 3 and chunk.shape[2] in (2, 4):
        mask = (chunk[..., -1] > 0).astype(np.uint8)
    if mask is not None and not mask.any():
        return None
    pts = processed_star_points(plane, mask, max_stars=per_tile)
    if not len(pts):
        return None
    ij = np.rint(pts).astype(int)
    brightness = plane[ij[:, 1], ij[:, 0]]
    pts += origin
    left, top, right, bottom = bounds
    inside = ((pts >= [left, top]) & (pts < [right, bottom])).all(axis=1)
    return np.column_stack((pts[inside], brightness[inside]))
