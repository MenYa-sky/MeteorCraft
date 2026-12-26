from .i18n import tr
from .image_input import read_image
tr("""全景候选连接：透视初值 + 原图星点精修；不等同于天球标定。""")
import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree
from .core import star_points, transform_points


def features(image):
    h,w=image.shape[:2];shape=(min(w,2000),round(h*min(w,2000)/w))
    source_green = image[..., 1]
    if image.shape[2] == 4:
        source_green = np.where(image[..., 3] > 0, source_green, 0)
    green=cv2.resize(source_green,shape,interpolation=cv2.INTER_AREA)
    gray=np.clip(green.astype(float)/257,0,255).astype(np.uint8)
    gray=cv2.createCLAHE(2,(8,8)).apply(gray)
    mask = None
    if image.shape[2] == 4:
        mask = cv2.resize((image[..., 3] > 0).astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST)
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    keypoints,descriptors=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.01).detectAndCompute(gray,mask)
    sx,sy=shape[0]/w,shape[1]/h
    scale=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    return keypoints,descriptors,scale


def match_panorama(source_path,target_path):
    images=[read_image(p) for p in (source_path,target_path)]
    a,ad,sa=features(images[0]);b,bd,sb=features(images[1])
    if ad is None or bd is None:raise ValueError(tr('初始特征不足'))
    candidates=cv2.BFMatcher().knnMatch(ad,bd,k=2)
    matches=[pair[0] for pair in candidates if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
    if len(matches)<12:raise ValueError(tr("透视初始匹配不足：{v0}，至少需要 12 个", v0=len(matches)))
    cv2.setRNGSeed(20261110)
    initial,inliers=cv2.findHomography(np.float32([a[m.queryIdx].pt for m in matches]),np.float32([b[m.trainIdx].pt for m in matches]),cv2.RANSAC,2,maxIters=10000)
    if initial is None or inliers.sum()<12:raise ValueError(tr('透视初始一致点不足'))
    initial=np.linalg.inv(sb)@initial@sa
    sp,tp=[star_points(image, (image[..., 3] > 0).astype(np.uint8) if image.shape[2] == 4 else None) for image in images]
    if min(len(sp),len(tp))<40:raise ValueError(tr('原图有效星点不足'))
    predicted=transform_points(initial,sp)
    if not np.isfinite(predicted).all():raise ValueError(tr('初始映射含无效坐标'))
    distance,index=cKDTree(tp).query(predicted)
    _,reverse=cKDTree(predicted).query(tp)
    keep=(distance<12)&(reverse[index]==np.arange(len(sp)))
    sp,tp=sp[keep],tp[index[keep]]
    if len(sp)<40:raise ValueError(tr("原图星点对应不足：{v0}，至少需要 40 对", v0=len(sp)))
    held=np.arange(len(sp))%4==0
    matrix,fit=cv2.findHomography(sp[~held],tp[~held],cv2.RANSAC,3,maxIters=10000)
    if matrix is None or fit.sum()<24:raise ValueError(tr('精修一致星点不足'))
    errors=np.linalg.norm(transform_points(matrix,sp[held])-tp[held],axis=1)
    coverage=[float(cv2.contourArea(cv2.convexHull(points.astype(np.float32)))/(im.shape[0]*im.shape[1])) for points,im in zip((sp,tp),images)]
    metrics=dict(initial_inliers=int(inliers.sum()),paired_stars=len(sp),fit_inliers=int(fit.sum()),heldout=int(held.sum()),median_px=float(np.median(errors)),p95_px=float(np.percentile(errors,95)),max_px=float(errors.max()),coverage_fraction=coverage,scope='selected star correspondences; not blind or absolute calibration; valid only near observed overlap')
    accepted=bool(np.isfinite(errors).all() and metrics['p95_px']<=3 and metrics['max_px']<=8 and min(coverage)>=.01)
    return dict(accepted=accepted,matrix=matrix.tolist() if accepted else None,metrics=metrics,source_stars=sp.tolist(),target_stars=tp.tolist(),heldout=held.tolist())
