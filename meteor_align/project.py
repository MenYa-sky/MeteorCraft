"""项目持久化及界面预览；原始图像只读。"""
from .i18n import tr
import json
import os
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from .core import transform_points, selection_alpha
from .image_input import read_image
from .groups import normalize_groups, invalidate

ALGORITHM = 'relative-homography-v1'


def signature(path):
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def binding(source, reference):
    return [ALGORITHM, signature(source), signature(reference)]


def spherical_reference(project):
    """Choose the spherical review workflow, preserving imported celestial models."""
    metadata = project.get('meteorcraft_ui')
    record = metadata.get('selected_reference') if isinstance(metadata, dict) else None
    if not isinstance(record, dict):
        return False
    return record.get('flavor') == 'desktop_stitch' or (
        record.get('flavor') == 'external'
        and not project.get('reference_astrometry') and not record.get('dependencies')
    )


def reusable(item, reference):
    try:
        valid = item.get('binding') == binding(item['path'], reference) and item.get('matrix') is not None
        calibration = item.get('calibration', {})
        if calibration.get('mode') == 'manual' and calibration.get('approved') is not True:
            return False
        anchor = item.get('calibration', {}).get('anchor_signature')
        if anchor:
            valid = valid and anchor == signature(anchor[0])
        return valid
    except OSError:
        return False


def _json_io_path(path):
    if os.name != 'nt':
        return path
    absolute = os.path.abspath(path)
    network = os.sep * 2
    extended = network + '?' + os.sep
    device = network + '.' + os.sep
    if absolute.startswith((extended, device)) or len(absolute.encode('utf-16-le', errors='surrogatepass')) < 260 * 2:
        return path
    # Win32's ordinary 260-character limit includes the trailing null.
    # Extended UNC paths use a different prefix from drive-letter paths.
    if absolute.startswith(network):
        return Path(extended + 'UNC' + os.sep + absolute[len(network):])
    return Path(extended + absolute)


def save_project(path, project):
    """同目录临时文件替换，避免半份 JSON 覆盖原项目。"""
    path = _json_io_path(Path(path))
    # Use a bounded name independent of the destination length and reserve it
    # exclusively, so concurrent writers never share a work-in-progress file.
    temp = _json_io_path(path.with_name(f'.{uuid.uuid4().hex}.tmp'))
    stream = temp.open('x', encoding='utf-8')
    try:
        with stream:
            json.dump(project, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        # Readers on Windows can briefly hold the old destination open.
        for delay in (.02, .04, .06, .08, .10, .12, .14):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                time.sleep(delay)
        os.replace(temp, path)
    except BaseException:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            # Retain the original write or publication error.
            pass
        raise


def load_project(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    return load_project_data(data, path.parent)


def load_project_data(data, directory):
    """Normalize a freshly decoded project using its original input directory."""
    if data.get('schema_version') != 1 or not isinstance(data.get('sources'), list):
        raise ValueError(tr('不支持的项目格式或版本'))
    data['reference'] = str((directory / data['reference']).resolve()) if data.get('reference') else ''
    stitch_identity = None
    missing_preview = None
    if any(item.get('stitch_alignment') is not None for item in data['sources']):
        from .stitch_meteor import base_identity, current_alignment, geometry
        selected = data.get('meteorcraft_ui', {}).get('selected_reference', {})
        try:
            if (spherical_reference(data) and selected.get('image') == data['reference']
                    and selected.get('image_signature') == signature(data['reference'])):
                chart, _, dependencies = geometry(selected)
                stitch_identity = base_identity(selected, chart, dependencies)
        except FileNotFoundError as error:
            saved = selected.get("image_signature")
            if (selected.get('flavor') == 'desktop_stitch'
                    and error.filename and Path(error.filename) == Path(data["reference"])
                    and isinstance(saved, list) and len(saved) == 3 and saved[0] == data["reference"]):
                missing_preview = saved
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            pass
    ids = set()
    for item in data['sources']:
        if not isinstance(item.get('id'), str) or item['id'] in ids or any(c in item['id'] for c in '<>:"/\\|?*') or item['id'] in ('', '.', '..'):
            raise ValueError(tr('素材名称无效或重复'))
        ids.add(item['id'])
        item['path'] = str((directory / item['path']).resolve())
        if item.get('original_path'):
            item['original_path'] = str((directory / item['original_path']).resolve())
        item.setdefault('enabled', True)
        item.setdefault('polygons', [])
        item.setdefault('feather_px', 12)
        # 旧项目维持原效果，包含已将外扩落实到坐标的示例；仅新增素材默认 20。
        item.setdefault('expansion_px', 0)
        if not isinstance(item['expansion_px'], int) or not 0 <= item['expansion_px'] <= 200:
            raise ValueError(tr('选区外扩必须为 0–200 的整数像素'))
        if not 0 <= item['feather_px'] <= 500:
            raise ValueError(tr('羽化值超出范围'))
        for polygon in item['polygons']:
            points = np.asarray(polygon, dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
                raise ValueError(tr('选区坐标无效'))
        if item.get('matrix') is not None:
            matrix = np.asarray(item['matrix'], dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
                raise ValueError(tr('对齐矩阵无效'))
        if item.get("stitch_migration_error") and item.get("stitch_alignment"):
            item.update(status="待处理", error=item["stitch_migration_error"])
            continue  # Retain source-space review evidence until this frame is repaired.
        if item.get('stitch_alignment') is not None:
            try:
                saved_pair = item.get("binding")
                if (missing_preview and isinstance(saved_pair,list) and len(saved_pair)==3
                        and saved_pair[0] == ALGORITHM and saved_pair[2] == missing_preview):
                    reason = tr("旧底图预览文件缺失，需要在新版底图上重新定位。")
                    item.update(status="待处理", error=reason, stitch_migration_error=reason)
                    continue
                valid = stitch_identity is not None and current_alignment(
                    item, binding(item['path'], data['reference']), stitch_identity,
                )
            except (OSError, ValueError):
                valid = False
            if valid:
                continue
            invalidate(item)
            item.update(status='待处理', error=tr('底图、原片或拼接几何已变化，请重新定位。'))
        if not reusable(item, data['reference']):
            for key in ('matrix', 'metrics', 'binding', 'canvas_status'):
                item.pop(key, None)
            # 失败帧本就没有可复用矩阵；重开不能将未处理失败伪装成普通待办。
            if item.get('status') not in ('失败', '待处理') or not item.get('error'):
                item['status'] = '待对齐'
    groups = {g['id']: g for g in normalize_groups(data)}
    by_id = {item['id']: item for item in data['sources']}
    for item in data['sources']:
        group = groups[item['group_id']]
        calibration = item.get('calibration', {})
        anchor_id = group['anchor_id']
        if item.get('stitch_alignment') is not None:
            continue
        if item.get('status') in ('失败', '待处理') and item.get('error') and not calibration and 'matrix' not in item:
            continue
        if calibration.get('mode') == 'manual':
            if calibration.get('group_id') != group['id']:
                invalidate(item)
            continue
        if calibration.get('anchor_id') != anchor_id or (calibration and calibration.get('group_id') != group['id']):
            invalidate(item)
        elif anchor_id is not None:
            try:
                if calibration.get('anchor_signature') != signature(by_id[anchor_id]['path']):
                    invalidate(item)
                elif calibration.get('anchor_manual_revision') != by_id[anchor_id].get('calibration', {}).get('revision'):
                    invalidate(item)
                elif calibration.get('anchor_manual_revision') and not reusable(by_id[anchor_id], data['reference']):
                    invalidate(item)
            except OSError:
                invalidate(item)
    return data


def read_preview(path, *, preserve_alpha=False):
    image = read_image(path)
    h, w = image.shape[:2]
    size = (min(w, 1600), max(1, round(h * min(w, 1600) / w)))
    if image.shape[2] == 4:
        if preserve_alpha:
            from .image_input import premultiplied_rgba
            small = cv2.resize(premultiplied_rgba(image), size, interpolation=cv2.INTER_AREA)
            coverage = small[..., 3:]
            np.divide(small[..., :3], coverage, out=small[..., :3], where=coverage > 0)
            coverage *= 65535
            return small, (w, h)
        alpha = image[..., 3].astype(np.float32) / 65535
        reduced = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        y, x = np.indices(reduced.shape)
        background = np.where((x//16+y//16)%2, 7000., 11000.) * (1 - reduced)
        small = np.empty((*reduced.shape, 3), np.float32)
        for channel in range(3):
            small[..., channel] = cv2.resize(image[..., channel] * alpha, size, interpolation=cv2.INTER_AREA) + background
    else:
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    return small, (w, h)


def display_rgb(image, white=None):
    white = white or max(1., float(np.percentile(image, 99.8)))
    return np.ascontiguousarray(np.clip(np.sqrt(np.maximum(image, 0) / white), 0, 1) * 255, dtype=np.uint8)


def scale_matrix(size, small):
    sx, sy = small[0] / size[0], small[1] / size[1]
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])


def region_alpha(item, source_size):
    return selection_alpha(source_size, item['polygons'], item['feather_px'], item.get('expansion_px', 0))


def region_status(item, source_size, target_size):
    mask, _ = region_alpha(item, source_size)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = transform_points(np.asarray(item['matrix']), np.concatenate(contours).reshape(-1, 2))
    w, h = target_size
    if not np.isfinite(points).all():
        raise ValueError(tr('投影超出有效范围'))
    outside = (points[:, 0] < 0) | (points[:, 0] > w-1) | (points[:, 1] < 0) | (points[:, 1] > h-1)
    # 范围外最终以实际导出 alpha 为准；边界不在画布内并不等于完全不可见。
    if points[:, 0].max() < 0 or points[:, 1].max() < 0 or points[:, 0].min() > w-1 or points[:, 1].min() > h-1:
        return 'outside'
    return 'clipped' if outside.any() else 'inside'


def composite(reference, reference_size, item, source, source_size, selected_only=True):
    target_small = (reference.shape[1], reference.shape[0])
    source_small = (source.shape[1], source.shape[0])
    matrix = scale_matrix(reference_size, target_small) @ np.asarray(item['matrix']) @ np.linalg.inv(scale_matrix(source_size, source_small))
    if selected_only:
        _, alpha = region_alpha(item, source_size)
        alpha = cv2.resize(alpha, source_small, interpolation=cv2.INTER_AREA)
    else:
        alpha = np.full(source.shape[:2], .5, np.float32)
    if source.shape[2] == 4:
        alpha *= source[..., 3] / 65535
        source = source[..., :3]
    a = cv2.warpPerspective(alpha, matrix, target_small)
    rgb = cv2.warpPerspective(source * alpha[:, :, None], matrix, target_small)
    return reference * (1 - a[:, :, None]) + rgb
