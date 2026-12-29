"""Canonical solver order for uniquely timestamped single camera strips only.
Keep all project indices (including file identity, alpha, seams and poses) in UI order."""
import datetime, numpy as np,tifffile
def sequence(files,projection):
    ids=list(range(len(files)))
    if len(ids)<=8 or projection!='mercator':return ids
    stamps=[];systems=set()
    for path in files:
        try:
            with tifffile.TiffFile(path) as tf:
                row=tf.pages[0]
                ex=row.tags[34665].value
                model=row.tags.valueof('Model','')
                lens=ex.get('LensModel')
                if not (model and lens):return ids
                systems.add((model,lens,str(ex.get('FocalLength')),str(ex.get('BodySerialNumber','')),row.shape))
                stamps.append(datetime.datetime.strptime(ex['DateTimeOriginal'],'%Y:%m:%d %H:%M:%S'))
        except (KeyError,TypeError,ValueError,AttributeError,IndexError):
            return ids
    if len(systems)!=1 or len(set(stamps))!=len(ids):return ids
    order=sorted(ids,key=stamps.__getitem__)
    if any((stamps[j]-stamps[i]).total_seconds()>300 for i,j in zip(order,order[1:])):return ids
    return order

def reorder(b,order):
    """Map an already fused model into the original project slots, not the pixels."""
    if order==list(range(len(order))):return
    back=np.argsort(order)
    assert sorted(order)==list(range(len(order)))
    files,R,*args=b['args']
    assert len(files)==len(order)
    b['args']=[[files[i] for i in back],np.asarray(R)[back],*args]
    if b['zones'] is not None:b['zones']=tuple(np.asarray(x)[back] for x in b['zones'])
    b['masks']=np.asarray(b['masks'])[back]
    m=b['mc']
    if m.max()>=len(order) or m.min()<-1:raise ValueError('接缝图包含无效来源')
    v=m>=0
    q=m.copy();q[v]=np.asarray(order,dtype=m.dtype)[m[v]]
    b['mc']=q

def for_render(b):
    # The owner, source and masks are in user order in the package. Restore
    # the exact fusion order to keep fallback choices and arithmetic identical.
    order=b.get('solver_order')
    if order is None:return b
    n=len(b['args'][0])
    if len(order)!=n or sorted(order)!=list(range(n)):raise ValueError('无效的原片索引')
    mapped=b.copy()
    reorder(mapped,np.argsort(order).tolist())
    return mapped
