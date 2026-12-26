"""星点初筛与可选天空分割组合；建议不覆盖用户确认。"""
from .i18n import tr
import cv2
import numpy as np
import sep
import tifffile
from .project import signature
from .astrometry import model_current


def classify_image(path):
    before=signature(path)
    image=tifffile.imread(path)
    if image.ndim!=3 or image.shape[2] not in (3,4) or image.dtype not in (np.uint8,np.uint16):
        raise ValueError(tr('分类支持 8/16 位 RGB／RGBA TIFF'))
    h,w=image.shape[:2];size=(1024,max(1,round(h*1024/w)))
    if image.shape[2]==4:
        alpha=cv2.resize(image[:,:,3],size,interpolation=cv2.INTER_AREA)
        if np.any(alpha<np.iinfo(image.dtype).max):
            if signature(path)!=before:raise ValueError(tr('分类期间文件改变'))
            return dict(suggested_role='unclassified',confidence='低',reason=tr('含透明区域，可能是裁切或合成素材；自动分类保留待确认，请检查其用途，不把透明空白当作地景'),image_signature=before,method='transparent-input-review-v1',requires_review=True)
    gray=cv2.resize(image[:,:,1],size,interpolation=cv2.INTER_AREA).astype(np.float32)
    if image.dtype==np.uint16:gray/=257
    bg=sep.Background(gray);stars=sep.extract(gray-bg.back(),8,err=max(bg.globalrms,.5),minarea=3)
    stars=stars[(stars['b']>.4)&(stars['a']<3.5)&(stars['a']<1.6*stars['b'])]
    grid=np.zeros((4,6),int)
    for star in stars:grid[min(3,int(star['y']/gray.shape[0]*4)),min(5,int(star['x']/gray.shape[1]*6))]+=1
    occupied=int((grid>=2).sum());top=int(grid[:2].sum());bottom=int(grid[2:].sum());count=len(stars)
    role='unclassified';reason=tr('星点或分布证据不足，暗天空与地景无法可靠区分');confidence='低'
    if count>=100 and occupied>=20:
        role='sky';reason=tr('点状亮源分布较广，建议检查为星空');confidence='中'
    elif count>=30 and top>max(10,bottom*4) and (grid[:2]>=2).sum()>=5:
        role='mixed';reason=tr('点状亮源集中于上部，可能包含地景或云层');confidence='低'
    if signature(path)!=before:raise ValueError(tr('分类期间文件改变'))
    return dict(suggested_role=role,confidence=confidence,reason=reason,star_candidates=count,occupied_cells=occupied,grid=grid.tolist(),image_signature=before,method='star-distribution-v1',scope='heuristic suggestion only; no trained terrain segmentation; not calibrated confidence')


def classification_for(item):
    result=classify_image(item['path'])
    if result.get('requires_review'):return result
    from .sky_segment import segment_summary,combine_evidence
    try:
        segmentation=segment_summary(item['path'])
        if segmentation is not None:result=combine_evidence(result,segmentation)
    except Exception as error:
        result['model_error']=str(error);result['reason']+=tr('；分割模型不可用，使用星点初筛')
    if signature(item['path'])!=result['image_signature']:raise ValueError(tr('分割期间图片改变'))
    if model_current(item.get('astrometry'),item['path']):
        result['reason']+=tr('；已有天球模型，但不据此证明整幅没有地景')
    return result


def apply_suggestion(item,result):
    item['classification_suggestion']=result
    # Adopt only current, combined evidence; preserve manual and historical roles.
    if item.get('role_confirmed_by')=='user' or item.get('content_role','unclassified')!='unclassified':return False
    if result.get('requires_review') or result.get('error') or result.get('model_error'):return False
    if result.get('method')!='skyseg-and-stars-v3' or result.get('confidence')!='中':return False
    if result.get('suggested_role') not in ('sky','mixed'):return False
    try:
        if result.get('image_signature')!=signature(item['path']):return False
    except OSError:return False
    item['content_role']=result['suggested_role'];item['role_confirmed_by']='automatic_intake'
    if result.get('sky_edge_exclusion_suggested'):item['sky_edge_exclusion_required']=True
    return True
