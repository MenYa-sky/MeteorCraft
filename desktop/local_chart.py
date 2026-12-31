"""Continuous longitude for open panoramas. Never repeat a texture at the cut."""
import numpy as np
from meteor_align import desktop_framing as framing, desktop_stitch as stitch
from meteor_align.stitch_meteor import chart_pixels, chart_rays
from meteor_align import native29, stitch_meteor

_original_maps = framing.maps
_original_points = stitch_meteor.framed_points
TAU = 2 * np.pi


def present(points, spec):
    base, target = spec["base"], spec["target"]
    xy = chart_pixels(chart_rays(points, base), target)
    if spec.get("continuous"):
        # The ray alone cannot distinguish x and x + one turn. Carry the
        # original sheet through rotation before fitting the output bounds.
        axis = np.asarray(target["axes"])[:, 0]
        heading = np.deg2rad(spec["values"]["yaw"])
        expected = (np.asarray(points)[:, 0] - base["center"][0]) / base["scale"] + heading
        lon = (xy - target["center"]) @ axis / target["scale"]
        xy += np.rint((expected - lon) / TAU)[:, None] * (TAU * target["scale"] * axis)
    return xy


def make_spec(raw, native, points, values):
    base = framing.raw_chart(raw)
    if base["kind"] not in (1, 2, 5) or stitch._composition_parts(raw)[-1]:
        return framing.make_spec(raw, native, points, values)
    if values.get("wrap_offset"):
        raise ValueError("局部接片不能移动环景展开起点")
    from scipy.spatial.transform import Rotation
    pose = Rotation.from_euler("YXZ", [values[k] for k in ("yaw","pitch","roll")], degrees=True)
    target = dict(base, pose=pose.as_matrix().tolist(), axes=np.eye(2).tolist())
    line, crop, *_ = stitch._composition_parts(raw)
    spec = dict(continuous=True, base=base, target=target, values=dict(values),
                line=line.decode("ascii"), crop=list(crop))
    target["open_heading"] = values["yaw"]
    if native29.native(raw):
        focal,_,_,_,w,h,fov = native29.head(raw)["geometry"]
        spec["native_grid"] = [focal,w,h,fov]
    size = np.array(base["size"])
    low, high = np.zeros(2), size - 1
    if any(values[k] for k in ("yaw","pitch","roll")):
        projected = present(points, spec)
        if not np.isfinite(projected).all():
            raise ValueError("构图超出当前投影，请减小角度")
        low = np.minimum(np.floor(projected.min(0)-1), low)
        high = np.maximum(np.ceil(projected.max(0)+1), high)
        if np.any(high-low > size.max()*16):
            raise ValueError("构图接近投影极点，请减小角度")
    angle = np.deg2rad(values["rotation"])
    axes = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    extent = np.abs(axes) @ (high-low+1)-1
    zoom = values["zoom"]
    shift = values["vertical"]*.01*extent[1]
    if zoom <= 1.:
        extent[1] += 2*abs(shift)
    offset = extent/2 + [0., shift] - extent*np.array([values["left"],values["top"]])*.01
    extent *= 1 - np.array([values["left"]+values["right"],values["top"]+values["bottom"]])*.01
    factor = min(1., max(size)/max(2., max(extent)+1))
    dest = np.maximum(2, np.ceil((extent+1)*factor)).astype(int)
    center = (axes @ (np.array(base["center"])-(high+low)/2)*zoom + offset + .5)*factor-.5
    target.update(axes=axes.tolist(), center=center.tolist(), scale=float(base["scale"]*zoom*factor),
                  size=dest.tolist())
    spec["native"] = np.maximum(2,np.rint(dest*(native[0]/size[0])/(zoom*factor))).astype(int).tolist()
    if values == dict(framing.DEFAULT, wrap_offset=0.):
        spec["native"] = list(native)
    return spec


def maps(spec, output_size, box, source_size, *, native_canvas=True):
    if not spec.get("continuous"):
        return _original_maps(spec, output_size, box, source_size, native_canvas=native_canvas)
    base = spec["base"]
    target = framing.resize_chart(spec["target"], output_size)
    x,y,r,b = box
    yy,xx = np.mgrid[y:b,x:r]
    plane = np.column_stack((xx.ravel(), yy.ravel()))
    uv = ((plane - target["center"]) / target["scale"]) @ target["axes"]
    heading = np.deg2rad(spec["values"]["yaw"])
    if not spec["values"]["pitch"] and not spec["values"]["roll"]:
        points = (uv - [heading, 0.]) * base["scale"] + base["center"]
    else:
        points = chart_pixels(chart_rays(plane, target), base)
        lon = (points[:,0] - base["center"][0]) / base["scale"]
        points[:,0] += TAU * base["scale"] * np.rint((uv[:,0]-heading-lon)/TAU)
    if native_canvas and "native_grid" in spec:
        from meteor_align.sky_engine.period16 import mercator_scale
        f,w,h,hf = spec["native_grid"]
        scale = mercator_scale(f,w,h,hf,*source_size)
        points = (points-(np.array([w,h])-1)/2)*scale+(np.asarray(source_size)-1)/2
    elif native_canvas:
        line = spec["line"].encode("ascii")
        crop = spec["crop"]
        _,w,h,_ = stitch._panorama_fields(line)
        canvas, origin = stitch._export_canvas(line,crop,source_size)
        points = (points+[crop[0],crop[2]]+.5-np.array([w,h])/2)*(canvas[0]/w)+np.array(canvas)/2-.5-origin
    else:
        points = (points+.5)*np.array(source_size)/base["size"]-.5
    if base["kind"] == 2:
        points[np.abs(uv[:,1]) > np.pi/2] = -65536.
    points[~np.isfinite(points).all(axis=1)] = -65536.
    return tuple(np.ascontiguousarray(col.reshape(b-y,r-x),dtype=np.float32) for col in points.T)


# The pinned engine looks up this function for both viewport tiles and TIFF
# strips. Limit the adapter to Lab workers and explicitly marked compositions.
def _framed_points(points, chart):
    if "open_heading" in chart and "raw_chart" in chart:
        return present(points,dict(base=chart["raw_chart"], target=chart,
                                   continuous=True, values=dict(yaw=chart["open_heading"])))
    return _original_points(points,chart)


def _forward_pixels(rays, chart):
    xy = chart_pixels(rays,chart)
    if "open_heading" in chart:
        # Sky coordinates alone have no sheet index. Follow the interval
        # centred on the heading. Source pixel pairs use _framed_points.
        axis = np.asarray(chart["axes"])[:,0]
        angle = (xy-chart["center"]) @ axis / chart["scale"]
        turns = np.rint((np.deg2rad(chart["open_heading"])-angle)/TAU)
        xy += turns[:,None] * (TAU * chart["scale"] * axis)
    return xy


framing.maps = maps
stitch_meteor.framed_points = _framed_points
stitch_meteor.chart_pixels = _forward_pixels
