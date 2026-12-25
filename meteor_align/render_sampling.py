"""Bounded coordinate blocks; interpolation and source feathering are unchanged."""
from .i18n import tr
import numpy as np
import cv2
from .blend_weights import feather_weights


def ground_coordinates(canvas, ground, source_id, rows=128):
    from .relative_panorama import coordinate_frame
    if coordinate_frame(canvas) != ground.get('coordinate_frame', 'ICRS'):
        raise ValueError(tr('地景来源与画布的坐标系不一致'))
    from .catalog_solver import vectors
    from .ground_camera import pixels
    from .performance import ordered_map
    w,h=canvas.size
    result=np.empty((h,w,2),np.float32)
    rotation=np.asarray(ground['poses'][source_id])
    def block(y):
        yy,xx=np.mgrid[y:min(h,y+rows),:w]
        rays=vectors(canvas.pixel_to_sky_points(np.c_[xx.ravel(),yy.ravel()]))
        # A three-column rotation stays on the worker instead of nesting BLAS threads.
        camera_rays=np.einsum('ij,kj->ik',rays,rotation,optimize=False)
        value=pixels(camera_rays,ground,source_id)
        return y,value.reshape(-1,w,2).astype(np.float32)
    for y,value in ordered_map(block,range(0,h,rows),bytes_per_job=max(256*1024**2,w*rows*200),limit=2):
        result[y:y+len(value)]=value
    return result


def ground_colour_support(data, sky_probability):
    """Use the original sky estimate with a local background check for colour."""
    h, w = data.shape[:2]
    width = min(1200, w)
    size = width, max(2, round(h * width / w))
    green = cv2.resize(data[:, :, 1], size, interpolation=cv2.INTER_AREA).astype(np.float32)
    # Suppress compact bright samples before estimating the background behind
    # narrow dark structures. The actual resampled pixels are checked below.
    background = cv2.morphologyEx(cv2.medianBlur(green, 3), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    background = cv2.GaussianBlur(background, (5, 5), 0)
    return sky_probability, background


def _smoothstep(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3. - 2. * t)


def _ground_colour_matte(terrain, original, coords, source_size, support):
    def sample(field):
        height, width = field.shape
        sw, sh = source_size
        x = ((coords[:, :, 0] + .5) * width / sw - .5).astype(np.float32)
        y = ((coords[:, :, 1] + .5) * height / sh - .5).astype(np.float32)
        return cv2.remap(field, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    probability, background = support
    confidence = _smoothstep((sample(probability) - .72) / .23)
    reference = sample(background)
    darkness = (reference - original[:, :, 1]) / np.maximum(reference, 4000.)
    clear = _smoothstep((.11 - darkness) / .08)
    highlight = _smoothstep((65000. - original.max(2)) / 3500.)
    # The refined silhouette was padded for geometry. Restore sky photometry
    # only where the unpadded source was sky and pixels match its background.
    return terrain * (1. - confidence * clear * highlight)


def sample_region(data,matte,coords,offset,photometry=None,color_strength=0.,color_matte=None,sky_offset=None,antialias=False,*,ground_support=None):
    """Skip remapping outside the source support; keep full-size blend weights."""
    h,w=coords.shape[:2];sh,sw=data.shape[:2];mh,mw=matte.shape
    valid=np.isfinite(coords).all(2)&(coords[:,:,0]>=0)&(coords[:,:,0]<=sw-1)&(coords[:,:,1]>=0)&(coords[:,:,1]<=sh-1)
    rgb=np.zeros((h,w,3),np.float32);edge=np.zeros((h,w),np.float32);alpha=np.zeros((h,w),np.float32)
    yy,xx=np.nonzero(valid)
    if not len(xx):return rgb,edge,alpha
    region=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
    q=np.nan_to_num(coords[region],nan=-10000,posinf=-10000,neginf=-10000).astype(np.float32)
    edge[region]=feather_weights(q.reshape(-1,2),(sw,sh),True).reshape(q.shape[:2])
    alpha[region]=cv2.remap(matte,((q[:,:,0]+.5)*mw/sw-.5).astype(np.float32),((q[:,:,1]+.5)*mh/sh-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if data.shape[2] == 4:
        from .image_input import premultiplied_rgba
        data = premultiplied_rgba(data)
    sampled_data=data;sample_q=q
    if antialias and min(q.shape[:2])>2:
        # Select an isotropic source pyramid from the local sampling Jacobian.
        dx=q[1:-1,2:]-q[1:-1,1:-1];dy=q[2:,1:-1]-q[1:-1,1:-1]
        jac=np.stack([dx[::16,::16],dy[::16,::16]],axis=-1).reshape(-1,2,2)
        finite=np.isfinite(jac).all((1,2));sing=np.linalg.svd(jac[finite],compute_uv=False) if finite.any() else np.empty((0,2))
        shrink=float(np.median(sing[:,-1])) if len(sing) else 1.
        factor=min(16,max(1,int(shrink)))
        if factor>1:
            nw,nh=max(2,sw//factor),max(2,sh//factor)
            sampled_data=cv2.resize(data,(nw,nh),interpolation=cv2.INTER_AREA)
            sample_q=(q+.5)*np.array([nw/sw,nh/sh],np.float32)-.5
    border=cv2.BORDER_REPLICATE if sampled_data is not data else cv2.BORDER_CONSTANT
    sample = cv2.remap(sampled_data, sample_q[..., 0], sample_q[..., 1], cv2.INTER_LINEAR, borderMode=border)
    if sample.shape[2] == 4:
        coverage = sample[..., 3]
        edge[region] *= coverage
        sample = np.divide(sample[..., :3], coverage[..., None], out=sample[..., :3], where=coverage[..., None] > 0)
    rgb[region] = sample.astype(np.float32, copy=False) + np.asarray(offset, np.float32)
    if color_strength and color_matte is not None:
        cmh,cmw=color_matte.shape
        terrain=cv2.remap(color_matte,((q[:,:,0]+.5)*cmw/sw-.5).astype(np.float32),((q[:,:,1]+.5)*cmh/sh-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        original=rgb[region]-np.asarray(offset,np.float32)
        if ground_support is not None:
            terrain = _ground_colour_matte(terrain, original, q, (sw, sh), ground_support)
        # Ownership includes neighbouring sky, but terrain exposure does not.
        # Use the same source-space baseline with and without a fitted model.
        shared=np.asarray(offset,np.float32)
        if sky_offset is not None:
            shared=shared+color_strength*(np.asarray(sky_offset,np.float32)-shared)*(1-terrain[:,:,None])
        baseline=original+shared
        if photometry:
            from .photometric_pipeline import correct_samples
            residual=photometry.get('residual_to_offsets',False)
            corrected=correct_samples(baseline if residual else original,q,(sw,sh),photometry,color_strength,1-terrain)
            # Old offsets belong to the previous model, not the new fit.
            rgb[region]=corrected if residual else corrected+(1-color_strength)*np.asarray(offset,np.float32)
        elif sky_offset is not None:
            rgb[region]=baseline
    return rgb,edge,alpha



def accumulate_sky_color_delta(total, rgb, coords, weight, terrain, size, mask, parameters, strength):
    from .photometric_pipeline import correct_relative_sky, sample_sky_color_weight

    # The original AA/resampling, source coverage and scene ownership are
    # already fixed. Only enclosed confident sky may receive a color change.
    for top in range(0, rgb.shape[0], 64):
        rows = slice(top, top + 64)
        eligible = (weight[rows] > 1e-5) & (terrain[rows] <= 1e-6)
        if not eligible.any():
            continue
        points = coords[rows][eligible]
        trusted = sample_sky_color_weight(mask, points, size)
        original = rgb[rows][eligible]
        corrected = correct_relative_sky(original, points, size, parameters, strength, trusted)
        # No pyramid sees the correction. Each pixel is conditioned only on
        # the trusted source samples under its own level-zero blend weights.
        tile = total[rows]
        tile[eligible] += (corrected - original) * weight[rows][eligible, None]
