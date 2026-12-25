"""区域隔离的整组特征关系及地景旋转；不把相对关系发布为星表模型。"""
from .i18n import tr
import cv2,json
import numpy as np
import tifffile
from scipy.spatial.transform import Rotation


def image_features(path,mask,width=1800,denoise=False):
    with tifffile.TiffFile(path) as t:
        image=t.asarray()
        try:metadata=json.loads(t.pages[0].description or '{}')
        except ValueError:metadata={}
    # 显式的 8→16 位容器应与原图产生相同特征，避免缩图取整改变匹配。
    if (image.dtype==np.uint16 and metadata.get('source_bits')==8
            and metadata.get('operation')=='uint16 = uint8 * 257; no added precision or colour conversion'):
        if np.any(image%257):raise ValueError(tr('8 位工作副本像素与容器记录不符'))
        image=(image//257).astype(np.uint8)
    return ground_features(image[:, :, 1], mask, width, denoise)


def ground_features(plane, mask, width, denoise):
    h,w=plane.shape
    small=cv2.resize(plane,(width,round(h*width/w)),interpolation=cv2.INTER_AREA).astype('float32')
    if denoise:small=cv2.GaussianBlur(small,(0,0),.8)
    region=cv2.resize(mask.astype('uint8'),(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
    good=small[region>0]
    if len(good)<100:raise ValueError(tr('区域不足'))
    lo,hi=np.percentile(good,[1,99.5]);gray=np.uint8(np.clip((small-lo)/max(hi-lo,1)*255,0,255))
    gray=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
    kp,desc=cv2.SIFT_create(nfeatures=8000 if denoise else 5000,contrastThreshold=.01 if denoise else .015).detectAndCompute(gray,region*255)
    if desc is None:raise ValueError(tr('无区域特征'))
    distance=cv2.distanceTransform(region,cv2.DIST_L2,5)
    keep=[k for k,p in enumerate(kp) if distance[min(int(p.pt[1]),distance.shape[0]-1),min(int(p.pt[0]),distance.shape[1]-1)]>(0 if denoise else p.size*3)]
    if len(keep)<24:raise ValueError(tr('安全区域特征不足'))
    points=(np.array([kp[k].pt for k in keep])+.5)*[w/gray.shape[1],h/gray.shape[0]]-.5
    return points,desc[keep],(w,h)


def descriptor_pairs(a,b):
    da,db=a[1],b[1]
    forward=cv2.BFMatcher().knnMatch(da,db,k=2);reverse=cv2.BFMatcher().match(db,da)
    good=[m[0] for m in forward if len(m)==2 and m[0].distance<.8*m[1].distance and reverse[m[0].trainIdx].trainIdx==m[0].queryIdx]
    return np.asarray([(m.queryIdx,m.trainIdx) for m in good],dtype=np.intp).reshape(-1,2)


def pair_matches(a,b,geometric_tolerance=6.,correspondences=None):
    pa,_,size=a;pb=b[0]
    good=descriptor_pairs(a,b) if correspondences is None else correspondences
    if len(good)<24:raise ValueError(tr('互相对应不足'))
    x=pa[good[:,0]];y=pb[good[:,1]]
    # 检查点不参与 RANSAC、平面初值或姿态拟合。
    held=np.arange(len(x))%5==0
    H,inlier=cv2.findHomography(x[~held],y[~held],cv2.RANSAC,geometric_tolerance)
    if H is None or inlier.sum()<20:raise ValueError(tr('区域几何内点不足'))
    test=cv2.perspectiveTransform(x[held,None].astype('float64'),H)[:,0]
    errors=np.linalg.norm(test-y[held],axis=1)
    accepted=errors<2*geometric_tolerance
    # 保留点中的错误描述子匹配仍记入支持率；不可只展示筛过后的误差。
    if accepted.sum()<6 or accepted.mean()<.65:raise ValueError(tr('保留对应支持不足'))
    used=np.flatnonzero(~held)[inlier.ravel()>0]
    coverage=cv2.contourArea(cv2.convexHull((x[used]/size).astype('float32')))
    if coverage<.015:raise ValueError(tr('区域对应过于集中'))
    return dict(H=H,train_a=x[used],train_b=y[used],check_a=x[held][accepted],check_b=y[held][accepted],
        raw_check_count=len(errors),check_support=float(accepted.mean()),homography_check_p95=float(np.percentile(errors[accepted],95)))


def camera_rays(points,intrinsics):
    fx,cx,cy=intrinsics
    p=np.asarray(points);v=np.column_stack(((p[:,0]-cx)/fx,-(p[:,1]-cy)/fx,np.ones(len(p))))
    return v/np.linalg.norm(v,axis=1)[:,None]


def fit_rotation(a,b):
    u,_,vt=np.linalg.svd(a.T@b);r=vt.T@u.T
    if np.linalg.det(r)<0:vt[-1]*=-1;r=vt.T@u.T
    return r


def angular_errors(a,b,r):
    return np.rad2deg(np.arccos(np.clip(np.sum((a@r.T)*b,axis=1),-1,1)))


def rotation_edge(pair,intrinsics):
    a=camera_rays(pair['train_a'],intrinsics);b=camera_rays(pair['train_b'],intrinsics)
    r=fit_rotation(a,b)
    for _ in range(3):
        errors=angular_errors(a,b,r);keep=errors<.15
        if keep.sum()<20:raise ValueError(tr('地景旋转内点不足，可能有视差或焦距不符'))
        r=fit_rotation(a[keep],b[keep])
    errors=angular_errors(camera_rays(pair['check_a'],intrinsics),camera_rays(pair['check_b'],intrinsics),r)
    if np.percentile(errors,95)>.18:raise ValueError(tr('地景旋转保留点未通过'))
    return r,dict(train_count=int(keep.sum()),check_count=len(errors),p95_deg=float(np.percentile(errors,95)),max_deg=float(errors.max()))


def _guided_descriptors(a,b,rotation,intrinsics,radius):
    from scipy.spatial import cKDTree

    pa,da,_=a;pb,db,_=b
    f,cx,cy=intrinsics
    projected=camera_rays(pa,intrinsics)@rotation.T
    visible=np.flatnonzero(projected[:,2]>.05)
    v=projected[visible]
    predicted=np.column_stack((f*v[:,0]/v[:,2]+cx,-f*v[:,1]/v[:,2]+cy))
    neighbors=cKDTree(pb).query_ball_point(predicted,radius,return_sorted=True)
    forward=[]
    reverse=[[] for _ in range(len(pb))]
    for i, near in zip(visible,neighbors):
        if not near:continue
        distances=np.sum((db[near]-da[i])**2,axis=1)
        for j,distance in zip(near,distances):
            reverse[j].append((distance,i))
        if len(near)<2:continue
        first,second=np.argsort(distances,kind='stable')[:2]
        if distances[first]<.8**2*distances[second]:
            forward.append((i,near[first]))

    good=[]
    for i,j in forward:
        candidates=reverse[j]
        if len(candidates)<2:continue
        (d1,i1),(d2,_)=sorted(candidates)[:2]
        if i1==i and d1<.8**2*d2:
            good.append((i,j))
    return np.asarray(good,dtype=np.intp).reshape(-1,2)


def _fit_ground_rotation(points_a,points_b,intrinsics,initial=None):
    a=camera_rays(points_a,intrinsics);b=camera_rays(points_b,intrinsics)
    rotation=fit_rotation(a,b) if initial is None else initial
    for _ in range(3):
        keep=angular_errors(a,b,rotation)<.15
        if keep.sum()<20:
            raise ValueError(tr('地景引导旋转训练内点不足'))
        rotation=fit_rotation(a[keep],b[keep])
    return rotation,keep


def _hull_coverage(points,size):
    return float(cv2.contourArea(cv2.convexHull((points/size).astype('float32')))) if len(points)>=3 else 0.


def guided_ground_edge(a,b,intrinsics,correspondences,geometric_tolerance=12.):
    """Recover weak overlap using training-only geometry for descriptor search."""
    from scipy.spatial import cKDTree

    pa,_,size_a=a;pb,_,size_b=b
    # Interleaved spatial blocks, frozen before estimating any pose. Keep a
    # margin around training endpoints in both originals for repeated features.
    cell=max(32,2**round(np.log2(max(size_a)/24)))
    grid=np.floor(pa/cell).astype(np.intp)
    validation=(grid[:,0]+2*grid[:,1])%5==0
    initial=correspondences[~validation[correspondences[:,0]]]
    if len(initial)<24:raise ValueError(tr('地景引导的独立训练对应不足'))
    xa,xb=pa[initial[:,0]],pb[initial[:,1]]
    _,mask=cv2.findHomography(xa,xb,cv2.RANSAC,geometric_tolerance)
    if mask is None or mask.sum()<20:raise ValueError(tr('地景引导粗平面内点不足'))
    seed=mask.ravel()>0
    if min(_hull_coverage(xa[seed],size_a),_hull_coverage(xb[seed],size_b))<.015:
        raise ValueError(tr('地景引导粗对应过于集中'))
    coarse,seed_keep=_fit_ground_rotation(xa[seed],xb[seed],intrinsics)

    # The 0.46 degree search window is broader than rotation acceptance. The
    # appearance match must win independently in both local descriptor lists.
    radius=intrinsics[0]*np.tan(np.deg2rad(.465))
    matches=_guided_descriptors(a,b,coarse,intrinsics,radius)
    held=validation[matches[:,0]]
    train=matches[~held];test=matches[held]
    if len(train)<24 or len(test)<12:raise ValueError(tr('地景引导的双向对应不足'))
    separated=np.ones(len(test),bool)
    for k,points in enumerate((pa,pb)):
        training_points=points[np.r_[initial[:,k],train[:,k]]]
        distance=cKDTree(training_points).query(points[test[:,k]])[0]
        separated&=distance>=radius/4
    clean=test[separated]
    if len(clean)<12:raise ValueError(tr('地景引导的独立验证对应不足'))

    ta,tb=pa[train[:,0]],pb[train[:,1]]
    hmat,hmask=cv2.findHomography(ta,tb,cv2.RANSAC,geometric_tolerance*.5)
    if hmask is None or hmask.sum()<20:raise ValueError(tr('地景引导精配准平面内点不足'))
    rotation,keep=_fit_ground_rotation(ta,tb,intrinsics,coarse)
    train_coverage=min(_hull_coverage(ta[keep],size_a),_hull_coverage(tb[keep],size_b))
    if train_coverage<.015:raise ValueError(tr('地景引导精对应过于集中'))

    ca,cb=pa[clean[:,0]],pb[clean[:,1]]
    predicted=cv2.perspectiveTransform(ca[:,None],hmat)[:,0]
    plane_error=np.linalg.norm(predicted-cb,axis=1)
    plane_ok=plane_error<2*geometric_tolerance
    errors=angular_errors(camera_rays(ca,intrinsics),camera_rays(cb,intrinsics),rotation)
    angular_ok=errors<=.18
    angular_support=float(np.mean(angular_ok))
    support=float(np.mean(plane_ok))
    joint_support=float(np.mean(plane_ok & angular_ok))
    if plane_ok.sum()<12 or joint_support<.65:
        raise ValueError(tr('地景引导保留点支持不足'))
    check_coverage=min(_hull_coverage(ca[plane_ok],size_a),_hull_coverage(cb[plane_ok],size_b))
    if check_coverage<.015 or len(np.unique(grid[clean[plane_ok,0]],axis=0))<3:
        raise ValueError(tr('地景引导保留点过于集中'))
    checked=errors[plane_ok]
    p95=float(np.percentile(checked,95))
    if p95>.18:raise ValueError(tr('地景引导旋转保留点未通过'))
    report=dict(
        method='spatial_holdout_ground_rematch',seed_count=int(seed_keep.sum()),
        train_count=int(keep.sum()),train_coverage=train_coverage,
        validation_source_features=int(validation.sum()),validation_matched_count=len(test),
        validation_separated_count=len(clean),check_count=int(plane_ok.sum()),
        check_coverage=check_coverage,check_support=support,angular_support=angular_support,joint_support=joint_support,
        p95_deg=p95,max_deg=float(checked.max()),
        homography_check_p95=float(np.percentile(plane_error[plane_ok],95)),
    )
    return rotation,ca[plane_ok],cb[plane_ok],report
