"""Offline tetra3 supplies an initial state only; CatalogSolver validates it."""
from .i18n import tr
from pathlib import Path
import sys
import cv2
import numpy as np
import sep

from .catalog_failure import CatalogSolveFailure

_engine=None


def engine():
    global _engine
    if _engine is None:
        root=Path(__file__).resolve().parents[1]/'meteor_align'/'vendor'
        if str(root) not in sys.path:sys.path.insert(0,str(root))
        from tetra3 import Tetra3
        _engine=Tetra3(load_database=Path(__file__).resolve().parents[1]/'resources/catalogs/tetra3-default.npz')
    return _engine


def locate(solver,image):
    from .core import preview
    from .catalog_solver import plane
    from .sky_region import region_contains
    small=preview(image)
    data=np.ascontiguousarray(small,dtype=np.float32); background=sep.Background(data)
    stars=sep.extract(data-background,5,err=background.globalrms)
    stars=stars[(stars['b']>0)&(stars['a']/np.maximum(stars['b'],1e-3)<1.8)]
    if solver.sky_mask is not None:
        stars=stars[region_contains(np.column_stack((stars['x'],stars['y'])),(small.shape[1],small.shape[0]),solver.sky_mask)]
    stars=np.sort(stars,order='flux')[::-1]
    h,w=small.shape; settings=solver.settings
    focal_px=w*settings['focal_mm']/settings['sensor_width_mm']
    # A central crop is still rectilinear; off-axis crops require a new camera
    # rotation and must not be passed to tetra3 as a centered optical field.
    crop_w=min(w,int(2*focal_px*np.tan(np.deg2rad(24/2))));crop_h=min(h,crop_w)
    x0=(w-crop_w)/2;y0=(h-crop_h)/2
    keep=(abs(stars['x']-w/2)<crop_w/2)&(abs(stars['y']-h/2)<crop_h/2)
    points=np.column_stack((stars['y'][keep]-y0,stars['x'][keep]-x0))[:150]
    if len(points)<12:raise CatalogSolveFailure(tr('中央天空区域可用星点不足，自动定位未成功；可提供大致天区或选择天空更多的照片'), 'insufficient_centroids')
    fov=np.rad2deg(2*np.arctan(crop_w/(2*focal_px)))
    if not 10<=fov<=30:raise ValueError(tr('当前离线定位库适用 10–30° 检索窗口；此视场需要天区提示'))
    solver.progress(tr('自动搜索全天星图：正在识别初始星场（无需填写天区）'))
    tetra=engine()
    for parity in (1,-1):
        solver.check_cancel()
        sample=points.copy()
        if parity<0:sample[:,1]=crop_w-sample[:,1]
        result=tetra.solve_from_centroids(sample,(crop_h,crop_w),fov_estimate=fov,fov_max_error=max(2,fov*.2),
            pattern_checking_stars=16,match_radius=.008,match_threshold=1e-6,solve_timeout=12000,
            distortion=[-.08,.08],return_matches=True)
        solver.check_cancel()
        if result.get('RA') is None:continue
        matched=np.asarray(result['matched_centroids'])[:,::-1]
        if parity<0:matched[:,0]=crop_w-matched[:,0]
        pixels=(matched+[x0,y0]+.5)*[image.shape[1]/w,image.shape[0]/h]-.5
        center=[result['RA'],result['Dec']]
        xy=plane(np.asarray(result['matched_stars'])[:,:2],center)
        matrix,inliers=cv2.findHomography(xy,pixels,cv2.RANSAC,12)
        if matrix is not None and inliers.sum()>=10:
            solver.progress(tr("已找到候选星场，{v0} 颗星支持；继续独立星表精度检查", v0=int(inliers.sum())))
            return center,matrix
    raise CatalogSolveFailure(tr('本张自动搜索未找到可靠星场；将尝试其他照片或大致天区提示，未生成错误模型'), 'seed_search')

def _wide_windows(stars, size, focal_px):
    """Project nominal camera rays onto true rotated, centered 24-degree planes."""
    width, height = size
    half_width = np.tan(np.deg2rad(12))
    rays = np.column_stack(((stars - [width / 2, height / 2]) / focal_px, np.ones(len(stars))))
    windows = []
    for y in (-.34, -.18, 0., .18, .34):
        for x in (0., -.30, .30):
            forward = np.array([x * width / focal_px, y * height / focal_px, 1.])
            forward /= np.linalg.norm(forward)
            right = np.cross([0., 1., 0.], forward)
            right /= np.linalg.norm(right)
            down = np.cross(forward, right)
            depth = rays @ forward
            coordinates = np.column_stack((rays @ right, rays @ down)) / np.maximum(depth[:, None], 1e-6)
            keep = (depth > 0) & (np.abs(coordinates).max(axis=1) < half_width)
            if np.count_nonzero(keep) >= 12:
                windows.append((coordinates[keep], stars[keep]))
    return sorted(windows, key=lambda window: -len(window[0]))[:9]


def locate_wide(solver, image):
    """Seed a wide field from limited tangent views; return original pixel coordinates."""
    from scipy.spatial import cKDTree
    from .catalog_solver import plane
    from .centroids import processed_star_points

    solver.check_cancel()
    height, width = image.shape[:2]
    focal_px = width * solver.settings['focal_mm'] / solver.settings['sensor_width_mm']
    stars = processed_star_points(image, solver.sky_mask, max_stars=4000)
    windows = _wide_windows(stars, (width, height), focal_px)
    if not windows:
        raise CatalogSolveFailure(tr('广角天空没有足够可用星点来建立初值'), 'insufficient_centroids')
    tetra = engine()
    side = 1000
    scale = side / (2 * np.tan(np.deg2rad(12)))
    for index, (coords, original) in enumerate(windows, 1):
        solver.progress(tr("自动搜索广角星场 {index}/{v1}", index=index, v1=len(windows)))
        for parity in (1, -1):
            solver.check_cancel()
            sample = coords[:100, ::-1] * scale + side / 2
            if parity < 0:
                sample[:, 1] = side - sample[:, 1]
            result = tetra.solve_from_centroids(
                sample, (side, side), fov_estimate=24, fov_max_error=3,
                pattern_checking_stars=18, match_radius=.006, match_threshold=1e-7,
                solve_timeout=5000, distortion=[-.03, .03], return_matches=True)
            solver.check_cancel()
            if result.get('RA') is None:
                continue
            distance, nearest = cKDTree(sample).query(np.asarray(result['matched_centroids']))
            if np.any(distance > .01) or len(np.unique(nearest)) != len(nearest):
                continue
            center = [result['RA'], result['Dec']]
            coordinates = plane(np.asarray(result['matched_stars'])[:, :2], center)
            matrix, inliers = cv2.findHomography(coordinates, original[nearest], cv2.RANSAC, 12)
            if matrix is not None and inliers is not None and inliers.sum() >= 10:
                solver.progress(tr("广角星场初值获 {v0} 颗星支持，继续原尺寸保留星验证", v0=int(inliers.sum())))
                return center, matrix
    raise CatalogSolveFailure(tr('广角自动搜索未找到可靠星场，未生成校准模型'), 'seed_search')
