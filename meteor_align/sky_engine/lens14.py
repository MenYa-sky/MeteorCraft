"""One rectilinear camera per series, only verified 35 mm equivalent sets the scale."""
import math

def value(v):
    if isinstance(v,bool):return None
    try:
        n=float(v[0])/float(v[1]) if isinstance(v,(tuple,list)) and len(v)==2 else float(v)
    except (TypeError,ZeroDivisionError,OverflowError,ValueError,IndexError):return None
    return n if math.isfinite(n) and 0<n<1000 else None

def metadata(row):
    ex=row.tags.get(34665)
    data=(ex.value if ex else {}) or {}
    if not isinstance(data,dict):raise ValueError("损坏的镜头元数据")
    model=str(data.get("LensModel","")).strip().lower()
    if "fisheye" in model.replace(" ","").replace("-","") or "鱼眼" in model:
        raise ValueError("鱼眼不能用本试验的直线镜头模型")
    return value(data.get("FocalLengthIn35mmFilm")),value(data.get("FocalLength"))

def grouped(spec,override):
    eq=[v for v,_ in spec if v is not None]
    real=[v for _,v in spec if v is not None]
    if eq and max(eq)-min(eq)>.5:raise ValueError('原片等效焦距不一致，请分组')
    if real and max(real)-min(real)>max(.05,min(real)*.005):
        raise ValueError("原片实际焦距不同，不可按同一镜头合并")
    if len(eq)<len(spec) and override is None:raise ValueError("缺少 35 mm 等效焦距，请补充本组等效焦距")
    mm=value(override) if override is not None else sum(eq)/len(eq)
    if mm is None or any(abs(mm-t)>.5+1.e-8 for t in eq):raise ValueError("等效焦距和原片不一致")
    return mm

def focal5(size,mm):
    # EXIF full frame equivalent, square pixels and uncropped frames.
    h,w=sorted(size)
    if 3*h==2*w:return w*mm/180
    return math.hypot(w,h)/math.hypot(36,24)*mm/5
