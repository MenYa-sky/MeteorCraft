"""Presentation geometry for a local Hugin stitch, in zero-based pixel centres."""
from .i18n import tr
from functools import lru_cache
import json
import math

import cv2
import numpy as np

from . import desktop_stitch as stitch


MARKER = b"# meteorcraft-local-frame-v1 "
DEFAULT = dict(yaw=0., pitch=0., roll=0., zoom=1., vertical=0., rotation=0.,
               left=0., right=0., top=0., bottom=0.)


def raw_chart(composition):
    line, (l, r, t, b), *_ = stitch._composition_parts(composition)
    kind, w, h, field = stitch._panorama_fields(line)
    return dict(kind=kind, center=[(w-1)/2-l, (h-1)/2-t], size=[r-l, b-t],
                scale=w/(2*stitch._field_radius(kind, field/2)))


def allows_wrap_offset(composition):
    """Only move the cut of an uncropped, fully covered longitude axis."""
    line, crop, bounds, _, wrap = stitch._composition_parts(composition)
    kind, width, _, field = stitch._panorama_fields(line)
    return (wrap and kind in (1, 2, 5) and math.isclose(field, 360., abs_tol=1e-7)
            and crop[:2] == (0, width) and bounds[0, 0] <= 0 and bounds[1, 0] >= width - 1)


@lru_cache(maxsize=12)
def unpack(composition):
    marker = composition.find(b"\n"+MARKER)
    if marker < 0:
        return composition, None
    marker += 1
    raw = composition[:marker]
    spec = json.loads(composition[marker+len(MARKER):])
    line,crop,*_ = stitch._composition_parts(raw)
    target = spec["target"]
    if (spec["base"] != raw_chart(raw) or spec["line"] != line.decode("ascii") or spec["crop"] != list(crop)
            or len(target["size"]) != 2 or any(type(n) is not int or not 2 <= n <= 8192 for n in target["size"])
            or len(spec["native"]) != 2 or any(type(n) is not int or n<2 for n in spec["native"])
            or not np.isfinite(target["scale"]) or target["scale"]<=0 or np.shape(target["center"])!=(2,)
            or not np.isfinite(target["center"]).all() or spec["base"]["kind"] != target["kind"]):
        raise ValueError(tr("局部构图与拼接画布不匹配。"))
    for key,n in (("pose",3),("axes",2)):
        matrix = np.asarray(target[key])
        if (matrix.shape != (n,n) or not np.allclose(matrix @ matrix.T,np.eye(n),atol=1e-7)
                or not np.isclose(np.linalg.det(matrix),1.)):
            raise ValueError(tr("局部构图的旋转矩阵无效。"))
    return raw, spec


def pack(composition, spec):
    return composition + MARKER + json.dumps(spec, allow_nan=False, separators=(",", ":")).encode("ascii") + b"\n"


def outline(alpha):
    contours, _ = cv2.findContours((alpha > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError(tr("底图没有有效像素。"))
    return np.concatenate(contours).reshape(-1, 2)


def make_spec(composition, base_native, points, values):
    from scipy.spatial.transform import Rotation
    from .stitch_meteor import chart_pixels, chart_rays
    base = raw_chart(composition)
    angles = [values[k] for k in ("yaw","pitch","roll")]
    if values.get("wrap_offset"):
        if not allows_wrap_offset(composition):
            raise ValueError(tr("水平展开起点仅适用于左右相连的画布。"))
        angles[0] -= values["wrap_offset"]
    pose = Rotation.from_euler("YXZ", angles, degrees=True).as_matrix()
    target = {**base, "pose": pose.tolist()}
    projected = chart_pixels(chart_rays(points, base), target)
    if not np.isfinite(projected).all():
        raise ValueError(tr("该角度使部分素材超出了当前投影，请减小角度或切换投影。"))
    size = np.array(base["size"])
    low = np.minimum(np.floor(projected.min(0)-1), [0,0])
    high = np.maximum(np.ceil(projected.max(0)+1), size-1)
    if not any(values[k] for k in ("yaw","pitch","roll")):
        low,high = np.zeros(2),size-1
    if np.any(high-low > size.max()*16):
        raise ValueError(tr("该角度接近投影极点，请减小角度。"))
    angle = np.radians(values["rotation"])
    axes = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = (high+low)/2
    extent = np.abs(axes) @ (high-low)
    zoom = values["zoom"]
    shift = values["vertical"]*.01*extent[1]
    if zoom <= 1.:
        extent[1] += 2*abs(shift)
    offset = extent/2 + [0., shift]
    offset -= extent*np.array([values["left"], values["top"]])*.01
    extent *= 1-np.array([values["left"]+values["right"], values["top"]+values["bottom"]])*.01
    # Normalize only the working preview. Output pixels keep the original angular pitch.
    factor = min(1., max(size)/max(2., max(extent)+1))
    dest = np.maximum(2, np.ceil((extent+1)*factor)).astype(int)
    origin = (axes @ (np.array(base["center"])-center)*zoom + offset + .5)*factor-.5
    target.update(axes=axes.tolist(), center=origin.tolist(), scale=float(base["scale"]*zoom*factor),
                  size=dest.tolist())
    native = np.maximum(2,np.rint(dest*(base_native[0]/size[0])/(zoom*factor))).astype(int)
    line, crop, *_ = stitch._composition_parts(composition)
    return dict(base=base, target=target, native=native.tolist(), values=dict(values),
                line=line.decode("ascii"), crop=list(crop))


def resize_chart(chart, size):
    factor = size[0]/chart["size"][0]
    center = (np.asarray(chart["center"]) + .5 - np.asarray(chart["size"])/2)*factor + np.asarray(size)/2-.5
    return {**chart, "center":center.tolist(), "scale":chart["scale"]*factor, "size":list(size)}


def raw_size(spec, output_size):
    factor = spec["target"]["scale"]/spec["base"]["scale"] * output_size[0]/spec["target"]["size"][0]
    return tuple(np.maximum(2, np.rint(np.asarray(spec["base"]["size"])*factor)).astype(int).tolist())


def maps(spec, output_size, box, source_size, *, native_canvas=True):
    from .stitch_meteor import chart_pixels, chart_rays
    x,y,r,b = box
    yy,xx = np.mgrid[y:b,x:r].astype(np.float32)
    target = resize_chart(spec["target"],output_size)
    plane = np.column_stack((xx.ravel(),yy.ravel()))
    rays = chart_rays(plane,target)
    source = spec["base"]
    points = chart_pixels(rays,source)
    # Hugin rounds the raw full canvas and crop separately. Inverse sample using
    # exactly the same pixel centres as its native output.
    if native_canvas and "line" in spec:
        pto, crop = spec["line"].encode("ascii"), spec["crop"]
        _,w,h,_ = stitch._panorama_fields(pto)
        canvas, origin = stitch._export_canvas(pto,crop,source_size)
        points = (points+[crop[0],crop[2]]+.5-np.array([w,h])/2)*(canvas[0]/w)+np.array(canvas)/2-.5-origin
    else:
        points = (points+.5)*np.array(source_size)/source["size"]-.5
    # Reject duplicate chart turns (including latitudes past a spherical pole).
    chart_xy = ((plane-target["center"])/target["scale"]) @ target["axes"]
    kind = target["kind"]
    valid = np.ones(len(plane),dtype=bool)
    if kind in (1,2,5):
        valid &= np.abs(chart_xy[:,0])<=np.pi
        if kind == 2:
            valid &= np.abs(chart_xy[:,1])<=np.pi/2
    elif kind == 6:
        valid &= np.abs(chart_xy[:,1])<=np.pi
    points[~valid | ~np.isfinite(points).all(axis=1)] = -65536.
    return tuple(np.ascontiguousarray(col.reshape(b-y,r-x),dtype=np.float32) for col in points.T)


def premultiplied(pixels):
    maxval = np.iinfo(pixels.dtype).max
    rgba = pixels.astype(np.float32)
    rgba[...,:3] *= rgba[...,3:]/maxval
    return rgba


def remap(rgba, mx, my, dtype, *, wrap=False):
    maxval = np.iinfo(dtype).max
    if wrap:
        # Only longitude is periodic. Leave vertical coverage transparent.
        width = rgba.shape[1]
        rgba = cv2.copyMakeBorder(rgba,0,0,1,1,cv2.BORDER_WRAP)
        mx = (mx+1)%width
    warped = cv2.remap(rgba, mx, my, cv2.INTER_LINEAR)
    a = warped[...,3:]
    np.divide(warped[...,:3]*maxval, a, out=warped[...,:3], where=a>0)
    return np.rint(warped).clip(0,maxval).astype(dtype)


def resample(pixels, mx, my):
    return remap(premultiplied(pixels),mx,my,pixels.dtype)


def sample_windows(fetch, size, mx, my, cancelled, wrap):
    """Fetch only touched source windows, including bilinear neighbours across the seam."""
    w,h = size
    x,y = mx.ravel(),my.ravel()
    valid = np.isfinite(x) & np.isfinite(y) & (y > -1) & (y < h)
    if wrap:
        x = (x+1)%w-1
    else:
        valid &= (x > -1) & (x < w)
    indices = np.flatnonzero(valid)
    result = np.zeros((*mx.shape,4),np.uint16)
    if not indices.size:
        return result
    step = 512
    keys = np.floor(y[indices]).clip(0).astype(int)//step*((w+step-1)//step) + np.floor(x[indices]).clip(0).astype(int)//step
    order = np.argsort(keys,kind="stable")
    for group in np.split(indices[order],np.flatnonzero(np.diff(keys[order]))+1):
        stitch._check_cancelled(cancelled)
        l,r = int(np.floor(x[group].min())),int(np.floor(x[group].max()))+2
        t,b = int(np.floor(y[group].min())),int(np.floor(y[group].max()))+2
        x0,x1,y0,y1 = max(0,l),min(w,r),max(0,t),min(h,b)
        block = np.zeros((b-t,r-l,4),np.uint16)
        block[y0-t:y1-t,x0-l:x1-l] = fetch((x0,y0,x1,y1))
        if wrap and l<0:
            block[y0-t:y1-t,:1] = fetch((w-1,y0,w,y1))
        if wrap and r>w:
            block[y0-t:y1-t,-1:] = fetch((0,y0,1,y1))
        def packed(points):
            return np.pad(points,(0,(-len(points))%256),mode="edge").reshape(-1,256)
        colors = resample(block,packed(x[group]-l),packed(y[group]-t))
        result.reshape(-1,4)[group] = colors.reshape(-1,4)[:len(group)]
    return result


def write_framed_tiff(source, destination, spec, size, raw_dims, wrap, native):
    import tifffile
    from .partitioned_panorama import _mapped
    from .panorama_encoding import needs_bigtiff
    with tifffile.TiffFile(source) as tif:
        icc = tif.pages[0].tags[34675].value
    w,h = size
    with _mapped(source,destination.parent) as raw:
        if raw.shape != (raw_dims[1],raw_dims[0],4) or raw.dtype != np.uint16:
            raise ValueError(tr("融合图像尺寸与局部构图不一致。"))
        out = tifffile.memmap(destination,shape=(h,w,4),dtype=np.uint16,photometric="rgb",
                              extrasamples="unassalpha",bigtiff=needs_bigtiff(size,16),metadata=None,
                              iccprofile=icc,resolution=(300,300))
        try:
            def fetch(box):
                l,t,r,b = box
                return raw[t:b,l:r]
            for y in range(0,h,512):
                native.check_space()
                for x in range(0,w,512):
                    stitch._check_cancelled(native.cancelled)
                    r,b = min(w,x+512),min(h,y+512)
                    mx,my = maps(spec,size,(x,y,r,b),raw_dims)
                    out[y:b,x:r] = sample_windows(fetch,raw_dims,mx,my,native.cancelled,wrap)
            out.flush()
        finally:
            out._mmap.close()
    return destination
