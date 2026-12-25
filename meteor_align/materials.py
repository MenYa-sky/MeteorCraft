from .i18n import tr
from .image_input import validate_page
tr("""项目内素材维护，不删除、移动或改写图像文件。""")
from pathlib import Path
import numpy as np
import tifffile
from .groups import normalize_groups, invalidate


def image_size(path):
    with tifffile.TiffFile(path) as image:
        page=image.pages[0]
        validate_page(page)
        return (page.shape[1],page.shape[0])


def remove_sources(project, ids):
    ids=set(ids)
    for group in normalize_groups(project):
        if group['anchor_id'] in ids:
            group['anchor_id']=None
            for item in project['sources']:
                if item['group_id']==group['id']:invalidate(item)
    project['sources']=[item for item in project['sources'] if item['id'] not in ids]


def relocate_source(project, source_id, path):
    item=next(i for i in project['sources'] if i['id']==source_id)
    resolved=str(Path(path).resolve())
    if any(i['id']!=source_id and str(Path(i['path']).resolve()).casefold()==resolved.casefold() for i in project['sources']):
        raise ValueError(tr('该文件已在项目中，请选择原素材对应的文件'))
    size=image_size(resolved)
    old_size=item.get('image_size') or (item.get('astrometry') or {}).get('report',{}).get('size')
    if Path(item['path']).exists():old_size=image_size(item['path'])
    if old_size and tuple(old_size)!=size:
        raise ValueError(tr('新旧图像尺寸不同，不能保留原选区；请作为新素材添加'))
    for polygon in item['polygons']:
        if any(not (-.5<=x<=size[0]-.5 and -.5<=y<=size[1]-.5) for x,y in polygon):
            raise ValueError(tr('现有选区超出新图尺寸，请核实是否选择了原文件'))
    groups=normalize_groups(project)
    for group in groups:
        if group['anchor_id']==source_id:
            for dependent in project['sources']:
                if dependent['group_id']==group['id']:invalidate(dependent)
    invalidate(item)
    for key in ('astrometry','manual_points','last_catalog_solve'):
        item.pop(key,None)
    item['path']=resolved;item['image_size']=list(size)
    item['status']='已重新定位，需检查选区并重新校准'
