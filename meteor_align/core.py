from .i18n import tr
from .image_input import read_image
tr("""有重叠星场的相对对齐与选区导出；全景绝对模型由后续适配器接入。""")

from pathlib import Path

import astroalign
import cv2
import numpy as np
import sep
import tifffile
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt


def preview(image):
    height, width = image.shape[:2]
    size = (min(width, 1600), round(height * min(width, 1600) / width))
    small = cv2.resize(image[:, :, 1], size, interpolation=cv2.INTER_AREA)
    return np.sqrt(small.astype(np.float32))


def star_points(image,sky_mask=None):
    """面积缩小定位星点，再测量原尺寸质心，避免隔点采样漏掉星核。"""
    height, width = image.shape[:2]
    small = cv2.resize(image[:, :, 1], (max(1, width // 3), max(1, height // 3)), interpolation=cv2.INTER_AREA).astype(np.float32)
    excluded=None if sky_mask is None else cv2.resize(sky_mask,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)==0
    background = sep.Background(small,mask=excluded)
    objects = sep.extract(small - background.back(), 5, err=max(background.globalrms,1e-6), minarea=3,mask=excluded)
    objects = objects[(objects['b'] > 0) & (objects['a'] < 1.8 * objects['b'])]
    if sky_mask is not None:
        from .sky_region import region_contains
        objects=objects[region_contains(np.column_stack((objects['x'],objects['y'])),(small.shape[1],small.shape[0]),sky_mask)]
    objects = sorted(objects, key=lambda item: item['flux'], reverse=True)[:1800]
    points = []
    for item in objects:
        x = round((item['x'] + .5) * width / small.shape[1] - .5)
        y = round((item['y'] + .5) * height / small.shape[0] - .5)
        if min(x, y) < 10 or x >= width - 10 or y >= height - 10:
            continue
        patch = np.array(image[y-8:y+9, x-8:x+9, 1], dtype=np.float64)
        if patch.max() >= 65000:
            continue
        weights = np.maximum(patch - np.median(patch), 0)
        yy, xx = np.indices(patch.shape)
        if weights.sum() > 0:
            points.append([x-8+(xx*weights).sum()/weights.sum(), y-8+(yy*weights).sum()/weights.sum()])
    return np.asarray(points, dtype=np.float64)


def transform_points(matrix, points):
    if hasattr(matrix, 'forward'):
        return matrix.forward(np.asarray(points, dtype=np.float64))
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def _relative_points(image):
    alpha = None
    if image.shape[2] == 4:
        alpha = (image[:, :, 3] > 0).astype(np.uint8)
        alpha = cv2.erode(alpha, np.ones((19, 19), np.uint8))
        if not alpha.any():
            return np.empty((0, 2), dtype=np.float64)
    return star_points(image, alpha).reshape(-1, 2)


def read_relative_points(path):
    return _relative_points(read_image(path))


def align(source_path, reference_path):
    source, reference = read_image(source_path), read_image(reference_path)
    sp, tp = _relative_points(source), _relative_points(reference)
    if min(len(sp), len(tp)) < 24:
        raise ValueError(tr("可靠星点不足：素材 {v0}，目标 {v1}，需要人工辅助匹配", v0=len(sp), v1=len(tp)))
    if source.shape[2] == 4 or reference.shape[2] == 4:
        # Use original-pixel catalogs so transparent holes and checkerboard
        # display pixels cannot participate in the coarse correspondence.
        coarse, _ = astroalign.find_transform(sp[:80], tp[:80], max_control_points=80)
        initial = coarse.params
    else:
        source_preview, target_preview = preview(source), preview(reference)
        coarse, _ = astroalign.find_transform(
            source_preview, target_preview, max_control_points=80, detection_sigma=5, min_area=3,
        )

        def scale_matrix(image, small):
            sx, sy = small.shape[1]/image.shape[1], small.shape[0]/image.shape[0]
            return np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])

        initial = np.linalg.inv(scale_matrix(reference, target_preview)) @ coarse.params @ scale_matrix(source, source_preview)
    predicted = transform_points(initial, sp)
    distances, indices = cKDTree(tp).query(predicted)
    _, reverse = cKDTree(predicted).query(tp)
    valid = (distances < 16) & (reverse[indices] == np.arange(len(sp)))
    sp, tp = sp[valid], tp[indices[valid]]
    if len(sp) < 24:
        raise ValueError(tr("可靠星点对不足：{v0}，需要人工辅助校准", v0=len(sp)))
    # 固定划分保留点，保留点不参与拟合及后续模型选择。
    holdout = np.arange(len(sp)) % 4 == 0
    cv2.setRNGSeed(20261109)
    matrix, inliers = cv2.findHomography(sp[~holdout], tp[~holdout], cv2.RANSAC, 3.0)
    if matrix is None or inliers.sum() < 16:
        raise ValueError(tr('星点不足以建立稳定投影变换'))
    errors = np.linalg.norm(transform_points(matrix, sp[holdout]) - tp[holdout], axis=1)
    metrics = {
        'paired_stars': len(sp), 'fit_inliers': int(inliers.sum()), 'holdout_stars': int(holdout.sum()),
        'holdout_median_px': float(np.median(errors)), 'holdout_p95_px': float(np.percentile(errors, 95)),
        'holdout_over_3px': int((errors > 3).sum()),
        'scope': 'relative projective alignment; selected correspondences; not blind absolute astrometry',
    }
    return matrix, metrics


def selection_alpha(size, polygons, feather_px, expansion_px=0):
    """按原图像素先外扩再羽化；预览、范围预检和导出共享此定义。"""
    if not isinstance(expansion_px, (int, np.integer)) or not 0 <= expansion_px <= 200:
        raise ValueError(tr('选区外扩必须为 0–200 的整数像素'))
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 1)
    if not mask.any():
        raise ValueError(tr('选区未覆盖源图'))
    if expansion_px:
        mask = (distance_transform_edt(mask == 0) <= expansion_px).astype(np.uint8)
    alpha = mask.astype(np.float32) if feather_px == 0 else np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 5)/feather_px, 1)
    return mask, alpha


def prepare_region(source_path, matrix, polygons, feather_px, expansion_px=0):
    """只读取一份素材，裁剪选区并生成预乘颜色，供单份及合并导出共用。"""
    source = read_image(source_path)
    mask, alpha = selection_alpha((source.shape[1], source.shape[0]), polygons, feather_px, expansion_px)
    if source.shape[2] == 4:
        alpha *= source[..., 3].astype(np.float32) / 65535
    yy, xx = np.nonzero(mask)
    x0, x1, y0, y1 = max(0, xx.min()-2), min(source.shape[1], xx.max()+3), max(0, yy.min()-2), min(source.shape[0], yy.max()+3)
    crop_alpha = alpha[y0:y1, x0:x1]
    premultiplied = source[y0:y1, x0:x1, :3].astype(np.float32) * crop_alpha[:, :, None]
    cropped_matrix = matrix.with_offset(x0, y0) if hasattr(matrix, 'inverse') else matrix @ np.array([[1., 0, x0], [0, 1., y0], [0, 0, 1.]])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = transform_points(matrix, np.concatenate(contours).reshape(-1, 2))
    return premultiplied, crop_alpha, cropped_matrix, boundary


def region_tiles(prepared, target_size):
    premultiplied, crop_alpha, cropped_matrix, boundary = prepared
    width, height = target_size
    bounds = (0,0,width,height)
    # 连续、可逆且有限的选区轮廓限定其内部覆盖；无效边界回退整幅计算。
    if hasattr(cropped_matrix,'target_bounds'):
        bounds = cropped_matrix.target_bounds(boundary,target_size)
    step = 32 if hasattr(cropped_matrix, 'inverse') else 256
    for top in range(0, height, step):
        rows = min(step, height-top)
        if hasattr(cropped_matrix, 'inverse'):
            x0,y0,x1,y1 = bounds
            y0,y1 = max(top,y0),min(top+rows,y1)
            a=np.zeros((rows,width),np.float32)
            rgb=np.zeros((rows,width,3),np.float32)
            if x1>x0 and y1>y0:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                coords = cropped_matrix.inverse(np.column_stack((xx.ravel(), yy.ravel())))
                coords[~np.isfinite(coords).all(axis=1)] = -1e6
                coords = coords.astype(np.float32).reshape(y1-y0,x1-x0,2)
                a[y0-top:y1-top,x0:x1] = cv2.remap(crop_alpha, coords[:,:,0], coords[:,:,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                rgb[y0-top:y1-top,x0:x1] = cv2.remap(premultiplied, coords[:,:,0], coords[:,:,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        else:
            tile_matrix = np.array([[1., 0, 0], [0, 1., -top], [0, 0, 1.]]) @ cropped_matrix
            a = cv2.warpPerspective(crop_alpha, tile_matrix, (width, rows), flags=cv2.INTER_LINEAR)
            rgb = cv2.warpPerspective(premultiplied, tile_matrix, (width, rows), flags=cv2.INTER_LINEAR)
        yield top, rgb, a


def export_region(source_path, matrix, target_size, polygons, feather_px, rgba_path, mask_path, expansion_px=0, *, cancelled=None):
    """预乘后重采样，再还原直通颜色，避免透明边缘黑边；蒙版取相同 alpha。"""
    rgba_path, mask_path = Path(rgba_path), Path(mask_path)
    if rgba_path.exists() or mask_path.exists():
        raise FileExistsError(tr('导出目标已存在，请选择新的输出目录'))
    prepared = prepare_region(source_path, matrix, polygons, feather_px, expansion_px)
    width, height = target_size
    rgba_path.parent.mkdir(parents=True, exist_ok=True)
    rgba = tifffile.memmap(rgba_path, shape=(height, width, 4), dtype=np.uint16, photometric='rgb', extrasamples='unassalpha', metadata=None)
    output_mask = None
    try:
        output_mask = tifffile.memmap(mask_path, shape=(height, width), dtype=np.uint16,
                                      photometric='minisblack', metadata=None)
        nonzero = 0
        for top, rgb, a in region_tiles(prepared, target_size):
            if cancelled and cancelled():
                raise InterruptedError(tr('相对图层输出已停止'))
            rows = len(a)
            np.divide(rgb, a[:, :, None], out=rgb, where=a[:, :, None] > 1e-6)
            rgb[a <= 1e-6] = 0
            tile_alpha = np.rint(np.clip(a, 0, 1)*65535).astype(np.uint16)
            rgba[top:top+rows, :, :3] = np.rint(np.clip(rgb, 0, 65535)).astype(np.uint16)
            rgba[top:top+rows, :, 3] = tile_alpha
            output_mask[top:top+rows] = tile_alpha
            nonzero += int(np.count_nonzero(tile_alpha))
        rgba.flush()
        output_mask.flush()
    finally:
        del rgba, output_mask
    # 对选区轮廓做密集采样，提示投影后越出固定画布的情况。
    boundary = prepared[3]
    outside = (boundary[:, 0] < 0) | (boundary[:, 0] > width-1) | (boundary[:, 1] < 0) | (boundary[:, 1] > height-1)
    return {'canvas_status': 'outside' if nonzero == 0 else 'clipped' if outside.any() else 'inside', 'alpha_pixels': nonzero, 'size': [width, height]}


def export_merged(sources, target_size, rgba_path, mask_path, progress=None, cancelled=None, mapping_factory=None):
    """按列表顺序正常透明合成，后项在上；底图像素不参与输出。"""
    sources = [item for item in sources if item.get('enabled', True)]
    if not sources:
        raise ValueError(tr('请至少勾选一份素材'))
    rgba_path, mask_path = Path(rgba_path), Path(mask_path)
    partial = rgba_path.with_name(rgba_path.name + '.partial')
    mask_partial = mask_path.with_name(mask_path.name + '.partial')
    if any(path.exists() for path in (rgba_path, mask_path, partial, mask_partial)):
        raise FileExistsError(tr('导出目标已存在，请选择新的输出目录'))
    width, height = target_size
    # 普通 TIFF 便于后期软件读取；超大画布在开始写入前给出明确限制。
    if width * height * 8 >= 4_000_000_000:
        raise ValueError(tr('合并层超过当前普通 TIFF 大小限制，需后续 PSB／大图输出支持'))
    rgba_path.parent.mkdir(parents=True, exist_ok=True)
    rgba = tifffile.memmap(partial, shape=(height, width, 4), dtype=np.uint16,
                          photometric='rgb', extrasamples='unassalpha', metadata=None)
    results = []
    try:
        rgba[:] = 0
        for index, item in enumerate(sources):
            if cancelled and cancelled():
                raise InterruptedError(tr('合并已停止，未生成完整流星合并层；请重新导出'))
            if progress:
                progress(tr("合并 {v0}/{v1}  {v2}", v0=index + 1, v1=len(sources), v2=item['id']))
            mapping = mapping_factory(item) if mapping_factory else np.asarray(item['matrix'])
            prepared = prepare_region(item['path'], mapping, item['polygons'], item['feather_px'], item.get('expansion_px', 0))
            nonzero = 0
            for top, rgb, alpha in region_tiles(prepared, target_size):
                tile = rgba[top:top+len(alpha)]
                previous = tile.astype(np.float32)
                previous_alpha = previous[:, :, 3] / 65535
                out_alpha = alpha + previous_alpha * (1-alpha)
                numerator = rgb + previous[:, :, :3] * (previous_alpha*(1-alpha))[:, :, None]
                color = np.zeros_like(numerator)
                np.divide(numerator, out_alpha[:, :, None], out=color, where=out_alpha[:, :, None] > 1e-6)
                encoded_alpha = np.rint(np.clip(out_alpha, 0, 1)*65535).astype(np.uint16)
                color[encoded_alpha == 0] = 0
                tile[:, :, :3] = np.rint(np.clip(color, 0, 65535)).astype(np.uint16)
                tile[:, :, 3] = encoded_alpha
                nonzero += int(np.count_nonzero(np.rint(alpha*65535)))
                del tile
            boundary = prepared[3]
            outside = (~np.isfinite(boundary).all(axis=1)) | (boundary[:, 0] < 0) | (boundary[:, 0] > width-1) | (boundary[:, 1] < 0) | (boundary[:, 1] > height-1)
            results.append({'id': item['id'], 'canvas_status': 'outside' if nonzero == 0 else 'clipped' if outside.any() else 'inside', 'alpha_pixels': nonzero})
            del prepared
        if cancelled and cancelled():
            raise InterruptedError(tr('合并已停止，未生成完整流星合并层；请重新导出'))
        output_mask = tifffile.memmap(mask_partial, shape=(height, width), dtype=np.uint16, photometric='minisblack', metadata=None)
        try:
            for top in range(0, height, 256):
                output_mask[top:top+256] = rgba[top:top+256, :, 3]
            output_mask.flush()
        finally:
            del output_mask
        rgba.flush()
    finally:
        del rgba
    # 未完成的结果只保留 .partial，避免被当成正式成品；不自动删除文件。
    partial.rename(rgba_path)
    mask_partial.rename(mask_path)
    return {'rgba': str(rgba_path), 'mask': str(mask_path), 'size': list(target_size),
            'blend': 'normal source-over; later list entries on top', 'sources': results}
