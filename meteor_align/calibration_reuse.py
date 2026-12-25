"""仅为同一路径、签名仍有效的原片复用已有工程校准。"""
from .i18n import tr
import copy
from pathlib import Path
from .astrometry import model_current,bound_model


def reuse_calibration(project,previous,include_roles=False):
    by_path={}
    for item in previous.get('sources',[]):by_path.setdefault(str(Path(item['path']).resolve()).casefold(),[]).append(item)
    result={'reused':[],'kept':[],'skipped':[],'roles':[]}
    for item in project['sources']:
        if not item.get('enabled',True):continue
        candidates=by_path.get(str(Path(item['path']).resolve()).casefold(),[])
        valid=[v for v in candidates if model_current(v.get('astrometry'),item['path'])]
        if len(valid)!=1:
            result['skipped'].append({'id':item['id'],'reason':tr('没有唯一且签名有效的同路径校准')});continue
        source=valid[0]
        try:bound_model(source['astrometry'],item['path'])
        except (ValueError,OSError,KeyError,TypeError) as error:
            result['skipped'].append({'id':item['id'],'reason':str(error)});continue
        if model_current(item.get('astrometry'),item['path']):result['kept'].append(item['id'])
        else:item['astrometry']=copy.deepcopy(source['astrometry']);result['reused'].append(item['id'])
        if include_roles and item.get('content_role','unclassified')=='unclassified' and item.get('role_confirmed_by')!='user' and source.get('content_role') in ('sky','mixed','ground'):
            item['content_role']=source['content_role'];item['role_confirmed_by']='reused_project'
            if source.get('sky_edge_exclusion_required'):item['sky_edge_exclusion_required']=True
            result['roles'].append(item['id'])
    return result
