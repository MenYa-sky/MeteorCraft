"""Infer initial plate-solving settings from the project and image metadata."""
from .i18n import tr
from .batch_solver import frame_metadata
from .catalog_solver import validate_settings


def initial_settings(project):
    items=[i for i in project['sources'] if i.get('enabled',True) and i.get('content_role') in ('sky','mixed')]
    if not items:raise ValueError(tr('请先确认至少一张含天空照片'))
    meta=frame_metadata(items[0]['path'])
    settings=dict(ra_deg=0,dec_deg=0,search_radius_deg=15,reuse_existing=True,independent=True,batch_neighbors=True,
                  include_mixed=True,centroid_method='processed_tiff',max_centroid_stars=1200,blind_enabled=True,hint_search_enabled=False)
    settings.update(project.get('catalog_solver_settings') or {})
    if meta.get('time_seconds') is not None:settings['date']=meta['capture_time'][:10].replace(':','-')
    try:settings['focal_mm']=float(meta['focal_mm'])
    except (KeyError,TypeError,ValueError):pass
    if meta.get('sensor_width_mm'):settings.setdefault('sensor_width_mm',meta['sensor_width_mm'])
    missing=[name for key,name in [('focal_mm',tr('镜头焦距')),('sensor_width_mm',tr('相机画幅')),('date',tr('拍摄日期'))] if not settings.get(key)]
    if missing:raise ValueError(tr('照片中缺少')+ tr('、').join(missing)+tr('；请在定位设置中补充，不需要填写赤经赤纬'))
    return validate_settings(settings)
