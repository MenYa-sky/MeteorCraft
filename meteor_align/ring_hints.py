"""规则环拍的候选搜索中心，不是相机校准或闭合证明。"""
from .i18n import tr
import numpy as np
from .catalog_solver import vectors


def ring_candidates(known_indices,known_sky,count):
    if count<4 or len(known_indices)<3 or len(set(known_indices))!=len(known_indices):
        raise ValueError(tr('环拍候选需至少三个不同的已知位置'))
    if min(known_indices)<0 or max(known_indices)>=count:raise ValueError(tr('环拍序号越界'))
    v=vectors(np.asarray(known_sky,float));centered=v-v.mean(axis=0)
    _,s,vt=np.linalg.svd(centered,full_matrices=False)
    if s[1]<.02:raise ValueError(tr('已知视场分布过窄，不能估计环拍轴'))
    axis=vt[-1]
    if np.mean(v@axis)<0:axis=-axis
    trials=[]
    for sign in (-1,1):
        theta=sign*2*np.pi*(np.arange(count)-known_indices[0])/count
        pred=v[0]*np.cos(theta[:,None])+np.cross(axis,v[0])*np.sin(theta[:,None])+axis*(axis@v[0])*(1-np.cos(theta[:,None]))
        error=np.rad2deg(np.arccos(np.clip(np.sum(pred[known_indices]*v,axis=1),-1,1)))
        trials.append((float(error.max()),pred,sign,error))
    maximum,pred,sign,error=min(trials,key=lambda row:row[0])
    if maximum>2:raise ValueError(tr('已知位置不支持当前等间隔环拍假设'))
    sky=np.column_stack((np.rad2deg(np.arctan2(pred[:,1],pred[:,0]))%360,np.rad2deg(np.arcsin(np.clip(pred[:,2],-1,1)))))
    return sky,dict(method='equal_step_ring_candidate_v1',known_indices=list(known_indices),known_sky_deg=np.asarray(known_sky).tolist(),count=count,step_deg=sign*360/count,axis_icrs=axis.tolist(),anchor_error_deg=error.tolist(),scope='candidate hints only; assumes one regular ring; anchors used for fitting; not independent validation')
