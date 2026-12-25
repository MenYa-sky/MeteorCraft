"""相机／镜头／机位分组；分组信息不等同于镜头或天球标定。"""
from .i18n import tr
from uuid import uuid4


def normalize_groups(project):
    groups = project.setdefault('groups', [])
    if not isinstance(groups, list):
        raise ValueError(tr('分组数据必须为列表'))
    if not any(group.get('id') == 'ungrouped' for group in groups):
        groups.insert(0, dict(id='ungrouped', name=tr('未分组'), camera='', lens='', position='', anchor_id=None))
    ids = set()
    for group in groups:
        if not isinstance(group.get('id'), str) or group['id'] in ids or not group['id']:
            raise ValueError(tr('分组编号无效或重复'))
        ids.add(group['id'])
        for key in ('name', 'camera', 'lens', 'position'):
            group.setdefault(key, '')
            if not isinstance(group[key], str):
                raise ValueError(tr('分组说明必须是文字'))
        group.setdefault('anchor_id', None)
    for item in project['sources']:
        item.setdefault('group_id', 'ungrouped')
        if item['group_id'] not in ids:
            raise ValueError(tr('素材引用了不存在的分组'))
    by_id = {item['id']: item for item in project['sources']}
    for group in groups:
        anchor = group['anchor_id']
        if anchor is not None and (anchor not in by_id or by_id[anchor]['group_id'] != group['id']):
            raise ValueError(tr('组内参考图必须属于该组'))
    return groups


def invalidate(item):
    for key in ('matrix', 'metrics', 'binding', 'canvas_status', 'calibration', 'error', 'stitch_alignment'):
        item.pop(key, None)
    item['status'] = '待对齐'


def create_group(project, name, camera='', lens='', position=''):
    normalize_groups(project)
    group = dict(id=uuid4().hex, name=name.strip(), camera=camera.strip(), lens=lens.strip(), position=position.strip(), anchor_id=None)
    if not group['name']:
        raise ValueError(tr('请输入组名'))
    project['groups'].append(group)
    return group


def update_group(project, group_id, values):
    group = next(g for g in normalize_groups(project) if g['id'] == group_id)
    anchor = values.get('anchor_id')
    if anchor is not None and not any(i['id'] == anchor and i['group_id'] == group_id for i in project['sources']):
        raise ValueError(tr('组内参考图必须属于该组'))
    if not values['name'].strip():
        raise ValueError(tr('请输入组名'))
    changed = group['anchor_id'] != anchor
    group.update({key: values[key].strip() for key in ('name', 'camera', 'lens', 'position')})
    group['anchor_id'] = anchor
    if changed:
        for item in project['sources']:
            if item['group_id'] == group_id:
                invalidate(item)


def move_sources(project, source_ids, target_group):
    groups = normalize_groups(project)
    if target_group not in {g['id'] for g in groups}:
        raise ValueError(tr('目标分组不存在'))
    moving = [i for i in project['sources'] if i['id'] in source_ids and i['group_id'] != target_group]
    moving_ids = {i['id'] for i in moving}
    # 移出参考图后，原组不能继续引用它，原组依赖结果也应作废。
    for group in groups:
        if group['anchor_id'] in moving_ids:
            group['anchor_id'] = None
            for item in project['sources']:
                if item['group_id'] == group['id']:
                    invalidate(item)
    for item in moving:
        item['group_id'] = target_group
        invalidate(item)
