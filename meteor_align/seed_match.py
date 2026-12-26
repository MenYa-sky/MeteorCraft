"""缓存缩略图特征，提供透视匹配初值；不代替独立星表验收。"""
from .i18n import tr
from functools import lru_cache
import cv2
import numpy as np
import tifffile
from .catalog_failure import CatalogSolveFailure
from .core import preview
from .project import signature
from .image_input import read_image

SEED_VERSION = 'normalized-tiff-features-v2'


@lru_cache(maxsize=64)
def features(path,stamp,mask_bytes=None):
    # Resize the same normalized values for native 8-bit and 16-bit working files.
    # Resizing uint8 directly rounds away faint stars before contrast expansion.
    image=read_image(path);h,w=image.shape[:2];small=preview(image)
    mask=None if mask_bytes is None else np.frombuffer(mask_bytes,dtype=np.uint8).reshape(320,320)
    feature_mask=None if mask is None else cv2.resize(mask*255,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
    lo,hi=np.percentile(small if feature_mask is None else small[feature_mask>0],[1,99.5])
    if hi<=lo:raise CatalogSolveFailure(tr('缺少可用图像特征'), 'insufficient_seed_features')
    small8=np.uint8(np.clip((small-lo)/(hi-lo)*255,0,255))
    kp,des=cv2.SIFT_create(nfeatures=3000).detectAndCompute(small8,feature_mask)
    if mask is not None and des is not None:
        # 描述子采样窗口也留在天空内，避免中心在天空而窗口跨入山体。
        distance=cv2.distanceTransform(feature_mask,cv2.DIST_L2,5)
        keep=[n for n,k in enumerate(kp) if distance[min(int(k.pt[1]),distance.shape[0]-1),min(int(k.pt[0]),distance.shape[1]-1)]>k.size*6]
        kp=[kp[n] for n in keep];des=des[keep]
    if des is None or len(kp)<24:raise CatalogSolveFailure(tr('图像特征不足'), 'insufficient_seed_features')
    sx,sy=small.shape[1]/w,small.shape[0]/h
    scale=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    if tuple(signature(path))!=stamp:raise ValueError(tr('特征计算期间输入改变'))
    return np.array([p.pt for p in kp]),des,scale,small.shape


def match_seed(source,reference,source_mask=None,reference_mask=None):
    sp,sd,ss,shape=features(source,tuple(signature(source)),None if source_mask is None else source_mask.tobytes())
    tp,td,ts,tshape=features(reference,tuple(signature(reference)),None if reference_mask is None else reference_mask.tobytes())
    matches=cv2.BFMatcher().knnMatch(sd,td,k=2)
    # 星空重复点状纹理较多，允许更多初始候选；几何内点、分布及独立星表门槛不变。
    good=[pair[0] for pair in matches if len(pair)==2 and pair[0].distance<.8*pair[1].distance]
    if len(good)<24:raise CatalogSolveFailure(tr('特征对应不足'), 'reference_overlap')
    a=sp[[m.queryIdx for m in good]];b=tp[[m.trainIdx for m in good]]
    cv2.setRNGSeed(20261110)
    matrix,mask=cv2.findHomography(a,b,cv2.RANSAC,2)
    if matrix is None or mask.sum()<24:raise CatalogSolveFailure(tr('透视初值不可靠'), 'seed_geometry')
    keep=mask.ravel().astype(bool)
    for points,size in ((a[keep],shape),(b[keep],tshape)):
        area=cv2.contourArea(cv2.convexHull(points.astype('float32')))/(size[0]*size[1])
        if area<.025:raise CatalogSolveFailure(tr('特征过于集中，不能提供全幅定位初值'), 'seed_geometry')
    return np.linalg.inv(ts)@matrix@ss,dict(method='sift_homography_seed',inliers=int(mask.sum()),scope='initial pose only; requires catalog validation')
