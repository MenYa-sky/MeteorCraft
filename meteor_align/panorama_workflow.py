"""项目构图意图与当前可交付的全景流程。"""
from .i18n import tr
from .astrometry import model_current
from .material_roles import require_sky

MODES={'local':tr('局部星空接片'),'surround':tr('360° 环景（天空居中、地景环绕）')}


def panorama_settings(project):
    value=dict(project.get('panorama',{}))
    value.setdefault('mode','local');value.setdefault('width',2400);value.setdefault('balance',True)
    if value['mode'] not in MODES:raise ValueError(tr('未知全景素材模式'))
    maximum=8000 if value['mode']=='surround' else 6000
    if not isinstance(value['width'],int) or not 256<=value['width']<=maximum:raise ValueError(tr("当前模式输出宽度须为 256–{maximum}", maximum=maximum))
    return value




def composition_for_mode(state, mode):
    """Keep compatible edits; never restore another panorama mode's output."""
    result=dict(state or {})
    from .projection_family import LOCAL,SURROUND
    allowed=SURROUND if mode=='surround' else ('auto', *LOCAL)
    desired=result.get('projection')
    if desired not in allowed:
        result.update(projection=allowed[0],roll=0.,pitch=0.,yaw=0.,framing={})
        result.pop('output',None);result.pop('formal_output',None)
    return result
