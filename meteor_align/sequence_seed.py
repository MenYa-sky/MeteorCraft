"""Infer bounded capture-sequence hypotheses; only independent stars can accept them."""
from .i18n import tr
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from .astrometry import bound_model
from .catalog_solver import plane
from .image_input import read_image
from .centroids import processed_star_points

VERSION = 'validated-sequence-v1'
RATE = 2*np.pi/86164.0905

def hypotheses(items, known, metadata, target):
    """Require three consecutive solved exposures and consistent measured rotation."""
    t = metadata[target].get('time_seconds')
    if t is None:return []
    result=[]
    for a in sorted(known):
        ids=[a,a+1,a+2]
        if not all(i in known for i in ids):continue
        times=[metadata[i].get('time_seconds') for i in ids]
        if any(v is None for v in times) or not all(0<d<180 for d in np.diff(times)):continue
        anchor=min(ids,key=lambda i:abs(i-target))
        if abs(target-anchor)>8 or abs(t-metadata[anchor]['time_seconds'])>300:continue
        rotations=[np.asarray(known[i]['payload']['frame_pose']['icrs_to_camera']) @
                   Rotation.from_rotvec([0,0,RATE*(tt-times[0])]).as_matrix()
                   for i,tt in zip(ids,times)]
        steps=[Rotation.from_matrix(b@a.T).as_rotvec() for a,b in zip(rotations,rotations[1:])]
        if np.rad2deg(np.linalg.norm(steps[0]-steps[1]))>1.:continue
        step=np.mean(steps,axis=0)
        if not 2<np.rad2deg(np.linalg.norm(step))<60:continue
        def predict(i):
            return (Rotation.from_rotvec(step*(i-ids[0])).as_matrix() @ rotations[0] @
                    Rotation.from_rotvec([0,0,-RATE*(metadata[i]['time_seconds']-times[0])]).as_matrix())
        # A solved exposure contradicting the hypothesis marks a row/pointing change.
        checks=[i for i in known if min(target,a)<=i<=max(target,a+2)]
        if any(metadata[i].get('time_seconds') is None or
               np.rad2deg(Rotation.from_matrix(predict(i) @ np.asarray(known[i]['payload']['frame_pose']['icrs_to_camera']).T).magnitude())>2
               for i in checks):continue
        result.append((abs(target-anchor),ids,predict(target),anchor))
    return sorted(result,key=lambda x:x[0])[:3]

def refine(solver,path,rotation,reference_record,reference_path):
    """Translation voting supplies an initial catalog homography, never a solution."""
    image=read_image(path);h,w=image.shape[:2]
    points=processed_star_points(image,solver.sky_mask,max_stars=1200);del image
    if len(points)<35:raise ValueError(tr('序列候选缺少可用星点'))
    profile=bound_model(reference_record,reference_path).camera_calibration_profile
    rays=solver.catalog_vectors@rotation.T;ids=np.flatnonzero(rays[:,2]>.7)
    pred=profile.camera_ray_to_pixel_points(rays[ids]);margin=min(w,h)*.2
    good=np.isfinite(pred).all(axis=1)&(pred[:,0]>-margin)&(pred[:,0]<w+margin)&(pred[:,1]>-margin)&(pred[:,1]<h+margin)
    ids=ids[good];pred=pred[good]
    if len(ids)<35:raise ValueError(tr('序列候选覆盖的星表点不足'))
    cell=max(w,h)/500;bins_count=int(np.ceil(2*margin/cell))+1
    delta=(points[:,None,:]-pred[None,:,:]).reshape(-1,2);delta=delta[(abs(delta)<margin).all(axis=1)]
    bins=np.floor((delta+margin)/cell).astype(int);hist=np.zeros((bins_count,bins_count),np.float32)
    np.add.at(hist,(bins[:,1],bins[:,0]),1);smooth=cv2.GaussianBlur(hist,(5,5),1.)
    peaks=[]
    for k in np.argsort(smooth.ravel())[::-1]:
        y,x=np.unravel_index(k,smooth.shape)
        if all(np.hypot(x-px,y-py)>4 for px,py in peaks):peaks.append((x,y))
        if len(peaks)==12:break
    v=rotation[2];center=[float(np.rad2deg(np.arctan2(v[1],v[0]))%360),float(np.rad2deg(np.arcsin(np.clip(v[2],-1,1))))]
    xy=plane(solver.catalog[ids,1:3],center);tree=cKDTree(points);best=None
    for x,y in peaks:
        solver.check_cancel()
        shifted=pred+np.array([(x+.5)*cell-margin,(y+.5)*cell-margin])
        distance,near=tree.query(shifted);_,reverse=cKDTree(shifted).query(points)
        keep=(distance<3*cell)&(reverse[near]==np.arange(len(near)))
        if keep.sum()<35:continue
        H,inside=cv2.findHomography(xy[keep],points[near[keep]],cv2.RANSAC,cell)
        if H is not None and inside.sum()>=35 and (best is None or inside.sum()>best[0]):best=(int(inside.sum()),H)
    if best is None:raise ValueError(tr('序列候选未找到可靠星表对应'))
    return center,best[1]
