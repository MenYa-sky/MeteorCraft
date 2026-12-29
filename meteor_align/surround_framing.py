"""Rotate a saved stereographic preview and its source-camera composition together."""
from dataclasses import replace
import io
import math

import cv2
import numpy as np
import tifffile

from . import desktop_stitch as stitch


def safe_scale(alpha):
    """Make room for every angle, including legacy square panoramas."""
    height, width = alpha.shape
    center = (width - 1) / 2
    rows = np.flatnonzero(alpha.any(axis=1))
    if width != height or not rows.size:
        raise ValueError("360° 构图需要有覆盖的方形底图。")
    mask = alpha[rows] != 0
    distance = np.maximum(center - mask.argmax(axis=1), width - 1 - mask[:, ::-1].argmax(axis=1) - center)
    radius = np.hypot(distance + .5, np.abs(rows - center) + .5).max()
    return min(1., (width / 2 - 2) / max(1., radius))


def rotated_preview(directory, source, composition, native_size, delta, scale):
    with tifffile.TiffFile(io.BytesIO(source)) as tif:
        page = tif.pages[0]
        pixels = page.asarray()
        profile = page.tags[34675].value
    height, width = pixels.shape[:2]
    center = ((width - 1) / 2, (height - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, -delta, scale)
    # Interpolate straight-alpha color in premultiplied form to protect transparent edges.
    rgba = pixels.astype(np.float32)
    rgba[..., :3] *= rgba[..., 3:] / 65535
    rgba = cv2.warpAffine(rgba, matrix, (width, height))
    alpha = rgba[..., 3:]
    np.divide(rgba[..., :3] * 65535, alpha, out=rgba[..., :3], where=alpha > 0)
    result = np.rint(rgba).clip(0, 65535).astype(np.uint16)
    output = directory / 'framed.tif'
    tifffile.imwrite(output, result, photometric='rgb', extrasamples='unassalpha',
                     iccprofile=profile, compression='lzw', resolution=(300, 300), metadata=None)
    from . import native29
    if native29.native(composition):
        # Preserve the source camera solution and discrete owners. Transform only
        # the presentation, using the exact forward rotation used by warpAffine.
        from . import desktop_framing as framing
        if framing.unpack(composition)[1] is not None:
            raise ValueError("缺少旋转前的原始构图。")
        base = framing.raw_chart(composition)
        if (base["kind"] != 4 or base["size"] != [width,height]
                or native29.head(composition)["preview"] != native29.digest(source)
                or tuple(native29.head(composition)["native"]) != tuple(native_size)):
            raise ValueError("小星球旋转与原始底图不匹配。")
        target = dict(base, scale=base["scale"]*scale, pose=np.eye(3).tolist(),
                      axes=(matrix[:,:2]/scale).tolist())
        line, crop, *_ = stitch._composition_parts(composition)
        dims = tuple(round(n/scale) for n in native_size)
        spec = dict(base=base, target=target, native=list(dims),
                    values=dict(framing.DEFAULT, rotation=delta), line=line.decode("ascii"), crop=list(crop))
        return output, framing.pack(composition,spec), dims
    native = stitch._Native(directory, lambda: False)
    layout = stitch._export_layout(composition, directory/'original.pto', (width, height))
    kind, _, _, field = stitch._parameters(layout.pto)
    if kind != 4:
        raise ValueError('当前底图不是小星球投影。')
    new_field = stitch._field_from_radius(kind, stitch._field_radius(kind, field/2)/scale)
    rotated = native.modify('rotated', layout.pto, f'--rotate=0,0,{delta:.10f}', f'--fov={new_field:.10f}')
    # Discard any input annotations preserved by pano_modify before adding the new bounds.
    rotated.write_bytes(b'\n'.join(row for row in rotated.read_bytes().splitlines()
                                   if not row.startswith(stitch._COMPOSITION_INFO)) + b'\n')
    ys, xs = np.nonzero(result[..., 3])
    bounds = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
    _, _, _, layers, _ = stitch._composition_parts(composition)
    cos, sin = abs(math.cos(math.radians(delta))), abs(math.sin(math.radians(delta)))
    sizes = [(min(width, math.ceil(scale*(w*cos+h*sin))+2),
              min(height, math.ceil(scale*(h*cos+w*sin))+2)) for w,h in layers]
    framed = stitch._saved_composition(replace(layout, pto=rotated), bounds, sizes)
    return output, framed, tuple(round(n/scale) for n in native_size)
