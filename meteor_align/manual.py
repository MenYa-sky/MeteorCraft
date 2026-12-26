"""人工对应点的相对投影拟合，误差仅评价选定点而非绝对天球精度。"""
from .i18n import tr
from uuid import uuid4

import cv2
import numpy as np

from .core import transform_points
from .groups import invalidate, normalize_groups
from .project import binding, reusable


def fit_manual(source_points, target_points, source_size, target_size):
    source = np.asarray(source_points, dtype=np.float64)
    target = np.asarray(target_points, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2 or len(source) < 8:
        raise ValueError(tr('请在两幅图上按相同顺序选择至少 8 对星点'))
    for points, size in ((source, source_size), (target, target_size)):
        if not np.isfinite(points).all() or np.any(points < 0) or np.any(points > np.asarray(size)-1):
            raise ValueError(tr('星点坐标超出图片范围'))
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        if distances.min() < 5:
            raise ValueError(tr('有星点重复或距离过近，请选择不同的星星'))
        normalized = points / np.asarray(size)
        hull_area = cv2.contourArea(cv2.convexHull(normalized.astype(np.float32)))
        singular = np.linalg.svd(normalized - normalized.mean(axis=0), compute_uv=False)
        if hull_area < .01 or singular[1] / max(singular[0], 1e-12) < .08:
            raise ValueError(tr('星点过于集中或接近一条直线，请分散选取到重叠星场各处'))
    matrix, _ = cv2.findHomography(source, target, 0)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError(tr('对应点无法建立稳定映射'))
    width, height = source_size
    corners = np.array([[0, 0, 1], [width-1, 0, 1], [width-1, height-1, 1], [0, height-1, 1.]])
    denominators = corners @ matrix[2]
    if np.any(denominators <= 1e-6):
        raise ValueError(tr('映射在源图内存在投影奇点，请检查对应星点'))
    residuals = np.linalg.norm(transform_points(matrix, source) - target, axis=1)
    leave_one_out = []
    for index in range(len(source)):
        selected = np.arange(len(source)) != index
        trial, _ = cv2.findHomography(source[selected], target[selected], 0)
        if trial is None:
            raise ValueError(tr('去掉单个星点后映射不稳定，请增加分散星点'))
        leave_one_out.append(float(np.linalg.norm(transform_points(trial, source[index:index+1])[0]-target[index])))
    metrics = {'point_count': len(source), 'residuals_px': residuals.tolist(),
               'fit_p95_px': float(np.percentile(residuals, 95)),
               'leave_one_out_px': leave_one_out, 'leave_one_out_max_px': max(leave_one_out),
               'scope': 'manual correspondences; fit and leave-one-out errors in reference original pixels; not blind astrometry'}
    if not np.isfinite(leave_one_out).all() or metrics['fit_p95_px'] > 12 or metrics['leave_one_out_max_px'] > 40:
        raise ValueError(tr("对应点误差过大：拟合 P95 {v0:.1f} 像素，留一最大 {v1:.1f} 像素。请检查点序或重新点选。", v0=metrics['fit_p95_px'], v1=metrics['leave_one_out_max_px']))
    return matrix, metrics


def apply_manual(project, source_id, result):
    """只接收确认后的当前输入结果；参考图更新使依赖它的映射失效。"""
    normalize_groups(project)
    item = next(i for i in project['sources'] if i['id'] == source_id)
    if result['binding'] != binding(item['path'], project['reference']):
        raise ValueError(tr('素材或底图已经变化，请重新打开人工匹配窗口'))
    for group in project['groups']:
        if group['anchor_id'] == source_id:
            for other in project['sources']:
                if other['id'] != source_id and other['group_id'] == group['id']:
                    invalidate(other)
    invalidate(item)
    item.update(matrix=result['matrix'], metrics=result['metrics'], binding=result['binding'],
                manual_points=result['points'], status='人工已确认',
                calibration={'mode': 'manual', 'approved': True, 'revision': uuid4().hex,
                             'group_id': item['group_id'], 'anchor_id': None})


def clear_manual(project, source_id):
    normalize_groups(project)
    item = next(i for i in project['sources'] if i['id'] == source_id)
    for group in project['groups']:
        if group['anchor_id'] == source_id:
            for other in project['sources']:
                if other['group_id'] == group['id']:
                    invalidate(other)
    invalidate(item)


def approved_manual(item, reference):
    return item.get('calibration', {}).get('mode') == 'manual' and reusable(item, reference)
