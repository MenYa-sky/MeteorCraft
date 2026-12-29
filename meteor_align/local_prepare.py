"""Inspect source metadata for material intake."""
import tifffile
from .image_input import validate_page
from .astrometry import bound_model
from .batch_solver import frame_metadata
from .sky_segment import MODEL
from .local_matte import restricted_sky
from .project import save_project


def _save_ground_graph(path, graph, *, writer=None):
    """Publish the held-out observations without modifying the solver input."""
    edges = [{key: value for key, value in edge.items() if key not in ('train_a', 'train_b')}
             for edge in graph['edges']]
    (writer or save_project)(path, dict(graph, edges=edges))


def inspect_project(project):
    from .relative_panorama import inspect, uses_relative
    if uses_relative(project):
        return inspect(project, MODEL.exists())
    rows=[];equipment=set();shapes=set()
    items=[i for i in project['sources'] if i.get('enabled',True)]
    for item in items:
        problems=[];role=item.get('content_role','unclassified')
        if role not in ('sky','mixed','ground'):problems.append('先确认素材分类')
        try:
            with tifffile.TiffFile(item['path']) as t:
                shape=t.pages[0].shape;shapes.add(shape[:2])
                validate_page(t.pages[0])
            if role!='ground' and not item.get('astrometry'):
                last=item.get('last_catalog_solve',{})
                problems.append(('自动定位未通过：'+last.get('reason','请补充拍摄信息或大致天区')) if last.get('status')=='failed' else '尚未自动定位：合成时将搜索星图，无需导入旧模型')
            elif role!='ground':
                m=bound_model(item.get('astrometry'),item['path'])
                if m.camera_calibration_profile.base_projection_type!='rectilinear':problems.append('当前仅支持普通镜头模型')
                if shape[:2]!=(m.image_height_px,m.image_width_px):problems.append('模型与图像尺寸不同')
            meta=frame_metadata(item['path']);equipment.add((meta.get('camera'),meta.get('focal_mm')))
            if role=='mixed':
                if meta.get('time_seconds') is None:problems.append('地景处理需要拍摄时间')
        except (OSError,ValueError,KeyError,TypeError) as e:problems.append('定位结果或文件检查未通过：'+str(e).replace('天球校准模型未导入或输入已变化，请重新导入对应模型','照片或定位信息已变化，需要重新自动定位'))
        rows.append(dict(id=item['id'],role=role,problems=problems))
    global_issues=[]
    if not items:global_issues.append('请先导入并勾选素材')
    if items and all(i.get('content_role')=='ground' for i in items):global_issues.append('纯地景需与已校准的含天空照片共同准备')
    if any(i.get('content_role')=='ground' for i in items) and not any(i.get('content_role')=='mixed' for i in items):global_issues.append('纯地景需要有地景区域的已校准照片作为连接参考')
    if len(equipment)>1 or len(shapes)>1:global_issues.append('本阶段先按同相机、同镜头、同尺寸分别准备，多镜头合并尚未接入')
    if any(i.get('content_role')=='mixed' for i in items) and any(not camera or not focal for camera,focal in equipment):global_issues.append('缺少机型或焦距信息，不能自动确认地景分组')
    needs_segmentation = any(i.get('content_role')=='mixed' or
                             (restricted_sky(i) and i.get('calibration_sky_region') is None) for i in items)
    if needs_segmentation and not MODEL.exists():global_issues.append('缺少本地天空分割模型')
    return dict(ready=bool(items) and not global_issues and not any(r['problems'] for r in rows),rows=rows,issues=global_issues,count=len(items))
