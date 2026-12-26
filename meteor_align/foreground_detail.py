"""从近地景暗结构补充粗天空概率图；不将亮流星作为地景。"""
from .i18n import tr
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

METHOD='ground_connected_dark_details_v1'


def validate_record(record):
    if record.get('foreground_detail_method')==METHOD:return
    entries=record.get('cache_manifest',{}).get('entries',[])
    if entries and all(e.get('foreground_detail',{}).get('method')==METHOD for e in entries):return
    raise ValueError(tr('来源蒙版规则已更新：请进入“地景来源与保护区域”，准备／恢复来源缓存并保存独立版本，再生成预览或正式三项；已有校准无需重算'))


def refine_probability(image, probability, role):
    report=dict(method=METHOD,components=0,added_mask_pixels=0)
    if role in ('sky','ground'):return probability,report
    h,w=image.shape[:2];scale=min(1.,1200/max(h,w));size=(max(2,round(w*scale)),max(2,round(h*scale)))
    gray=cv2.resize(image[:,:,1],size,interpolation=cv2.INTER_AREA).astype(np.float32)/65535
    prob=cv2.resize(probability,size,interpolation=cv2.INTER_LINEAR)
    land=prob<.05
    if not land.any():return probability,dict(report,warning=tr('没有可靠地景种子，未自动扩张细地物蒙版'))
    distance=distance_transform_edt(~land)
    background=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
    dark=((background-gray)>np.maximum(.008,background*.08))&(distance<min(size)*.12)
    dark=cv2.morphologyEx(dark.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(dark,8);keep=np.zeros(n,bool)
    for k,(x,y,rw,rh,area) in enumerate(stats[1:],1):
        if area<12 or max(rw,rh)<max(12,min(size)*.025):continue
        region=labels[y:y+rh,x:x+rw]==k
        if np.min(distance[y:y+rh,x:x+rw][region])<=5:keep[k]=True
    detail=keep[labels].astype(np.uint8)
    # 先在检测尺度增加少量安全边界，再以覆盖方式缩小，避免细杆缩没。
    detail=cv2.dilate(detail,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    detail=cv2.resize(detail.astype(np.float32),(probability.shape[1],probability.shape[0]),interpolation=cv2.INTER_AREA)>.01
    detail=cv2.dilate(detail.astype(np.uint8),np.ones((3,3),np.uint8))>0
    result=probability.copy();result[detail]=np.minimum(result[detail],.01)
    report.update(components=int(keep.sum()),added_mask_pixels=int((detail&(probability>=.05)).sum()))
    return result,report
