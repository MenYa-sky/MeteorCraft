"""组参考图到共同底图、组内逐帧到参考图的相对映射。"""
from .i18n import tr
from pathlib import Path

import numpy as np

from .core import align
from .groups import normalize_groups
from .project import binding, signature, reusable


class GroupAlignment:
    def __init__(self, project):
        self.project = project
        self.groups = {g['id']: g for g in normalize_groups(project)}
        self.sources = {i['id']: i for i in project['sources']}
        self.cache = {}

    def pair(self, source, target):
        if Path(source).resolve() == Path(target).resolve():
            return np.eye(3), {'holdout_p95_px': 0., 'scope': 'same input identity; not a measured fit'}
        matrix, metrics = align(source, target)
        if metrics['holdout_p95_px'] > 3:
            raise ValueError(tr('相对匹配误差较大，需人工检查；本轮不允许导出'))
        return matrix, metrics

    def solve(self, item):
        reference = self.project['reference']
        if item.get('calibration', {}).get('mode') == 'manual' and reusable(item, reference):
            return {key: item[key] for key in ('matrix','metrics','calibration','binding','status')}
        group = self.groups[item.get('group_id', 'ungrouped')]
        anchor_id = group['anchor_id']
        if anchor_id is None:
            matrix, metrics = self.pair(item['path'], reference)
            calibration = {'mode': 'direct', 'group_id': group['id'], 'anchor_id': None}
        else:
            anchor = self.sources[anchor_id]
            if anchor_id not in self.cache:
                try:
                    if anchor.get('calibration', {}).get('mode') == 'manual' and reusable(anchor, reference):
                        self.cache[anchor_id] = (np.asarray(anchor['matrix']), anchor['metrics'])
                    else:
                        self.cache[anchor_id] = self.pair(anchor['path'], reference)
                except Exception as error:
                    self.cache[anchor_id] = str(error)
            cached = self.cache[anchor_id]
            if isinstance(cached, str):
                raise ValueError(tr("组参考图 {anchor_id} 匹配失败：{cached}", anchor_id=anchor_id, cached=cached))
            anchor_matrix, anchor_metrics = cached
            local_matrix, local_metrics = self.pair(item['path'], anchor['path'])
            matrix = anchor_matrix @ local_matrix
            if abs(matrix[2, 2]) < 1e-12 or not np.isfinite(matrix).all():
                raise ValueError(tr('组合映射无效'))
            matrix /= matrix[2, 2]
            metrics = {'scope': 'two relative fits; stage errors are not final canvas error',
                       'source_to_anchor': local_metrics, 'anchor_to_reference': anchor_metrics}
            calibration = {'mode': 'group_anchor', 'group_id': group['id'], 'anchor_id': anchor_id,
                           'anchor_signature': signature(anchor['path']), 'anchor_matrix': anchor_matrix.tolist(),
                           'anchor_manual_revision': anchor.get('calibration', {}).get('revision')}
        return dict(matrix=matrix.tolist(), metrics=metrics, calibration=calibration,
                    binding=binding(item['path'], reference), status='已对齐')
