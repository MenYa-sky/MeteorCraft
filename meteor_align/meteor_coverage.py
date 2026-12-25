"""逐选区范围检查：包含外扩与羽化，分类与抽样比例不当作位置精度证明。"""
from .i18n import tr
import numpy as np,cv2
from .core import selection_alpha
from .astrometry import SkyMapping,bound_model

LABELS={'inside':tr('画布内'),'clipped':tr('部分裁切'),'outside':tr('完全在外'),'unknown':tr('无法可靠判断')}

def inspect_selection(mapping,size,polygons,feather,expansion):
    w,h=size;sw,sh=mapping.source.image_width_px,mapping.source.image_height_px;rows=[]
    for index,polygon in enumerate(polygons):
        try:
            mask,alpha=selection_alpha((sw,sh),[polygon],feather,expansion)
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            boundary=mapping.forward(np.concatenate(contours).reshape(-1,2))
            step=max(1,int(np.ceil(np.sqrt(mask.sum()/20000))))
            yy,xx=np.nonzero(mask[::step,::step]);points=mapping.forward(np.c_[xx*step,yy*step]);all_points=np.concatenate([boundary,points])
            target=mapping.target
            while hasattr(target,'base'):target=target.base
            from .local_projection import MercatorCanvas
            poles=[]
            if isinstance(target,MercatorCanvas):
                poles=[[float(np.degrees(np.arctan2(v[1],v[0]))%360),float(np.degrees(np.arcsin(np.clip(v[2],-1,1))))] for v in (target.n,-target.n)]
            elif hasattr(target,'center'):
                ra,dec=target.center;poles=[[(ra+180)%360,-dec]]
            for pole in poles:
                q=mapping.source.sky_to_pixel_points(np.array([pole]))[0]
                if np.isfinite(q).all() and 0<=q[0]<sw and 0<=q[1]<sh and mask[int(q[1]),int(q[0])]:raise ValueError(tr('选区包含投影奇点'))
            if not np.isfinite(all_points).all():raise ValueError(tr('选区映射包含无效坐标'))
            # 跨展开接缝的边界不可用普通包围框推断。
            for contour in contours:
                q=mapping.forward(contour.reshape(-1,2))
                if len(q)>1 and np.max(np.linalg.norm(np.diff(q,axis=0),axis=1))>max(w,h):raise ValueError(tr('选区可能跨越投影展开边界'))
            inside=(all_points[:,0]>=0)&(all_points[:,0]<=w-1)&(all_points[:,1]>=0)&(all_points[:,1]<=h-1)
            low=all_points.min(0);high=all_points.max(0)
            outside=high[0]<0 or low[0]>w-1 or high[1]<0 or low[1]>h-1
            status='inside' if inside.all() else ('outside' if outside else 'clipped')
            sample_inside=(points[:,0]>=0)&(points[:,0]<=w-1)&(points[:,1]>=0)&(points[:,1]<=h-1)
            rows.append(dict(selection=index+1,status=status,label=LABELS[status],sample_outside_fraction=float(1-sample_inside.mean()) if len(points) else None,bounds=[*low.tolist(),*high.tolist()],scope='source-mask sample fraction, not lost flux or precise output pixel area'))
        except (ValueError,KeyError,TypeError,IndexError) as e:rows.append(dict(selection=index+1,status='unknown',label=LABELS['unknown'],reason=str(e)))
    return rows


def inspect_canvas(project,canvas):
    from .relative_panorama import coordinate_frame
    rows=[];size=canvas.size if hasattr(canvas,'size') else [canvas.image_width_px,canvas.image_height_px]
    for item in project['sources']:
        if not item.get('enabled',True) or not item.get('polygons'):continue
        try:
            if coordinate_frame(canvas) != 'ICRS':
                raise ValueError(tr('相对底图的流星后置对齐尚未接入'))
            mapping=SkyMapping(bound_model(item.get('astrometry'),item['path']),canvas)
            part=inspect_selection(mapping,size,item['polygons'],item.get('feather_px',12),item.get('expansion_px',0))
        except (ValueError,OSError,KeyError,TypeError) as e:part=[dict(selection=k+1,status='unknown',label=LABELS['unknown'],reason=str(e)) for k in range(len(item['polygons']))]
        rows.extend(dict(row,id=item['id']) for row in part)
    counts={s:sum(r['status']==s for r in rows) for s in LABELS}
    return dict(rows=rows,counts=counts,blocked=bool(counts['outside'] or counts['unknown']),size=list(size),scope='selection coverage only; not independent meteor position verification')


def summary(report):
    if not report['rows']:return tr('没有流星选区：输出空透明流星层；未验证流星位置。')
    return tr('流星范围：')+tr('，').join(LABELS[k]+' '+str(v) for k,v in report['counts'].items())
