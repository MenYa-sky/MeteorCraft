"""A grayscale matte in the adopted panorama's cropped pixel grid."""
from base64 import b64decode, b64encode
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import struct

import cv2
import numpy as np
from PIL import Image


def radial_chart(record):
    """Choose radial views only when the external projection spans the horizon."""
    if not record.get("external_chart"):
        return None
    from .external_panorama import verified_chart
    chart = verified_chart(record)
    if chart is None or chart["kind"] != 4:
        return None
    size = np.asarray(record["size"])
    center = np.asarray(chart["center"])
    # On a stereographic chart the horizon is one scale unit from the zenith.
    if (max(size) / min(size) > 1.3 or chart["scale"] > min(size) * .55
            or np.any(np.abs(center - (size - 1) / 2) > size * .12)):
        return None
    return chart


def mask_identity(record, *, automatic=False):
    if record.get("flavor") == "external":
        return [record.get("image_signature"), radial_chart(record) if automatic else None]
    return [record.get("image_signature"), record.get("stitch_geometry")]


def matches(project):
    meta = project["meteorcraft_ui"]
    record = meta["selected_reference"]
    mask = meta.get("target_sky_mask")
    return isinstance(mask, dict) and mask.get("base") == mask_identity(record, automatic="origin" in mask)


def _decode(data, size):
    message = f"请选择与已采用底图同尺寸的灰度 PNG（{size[0]} × {size[1]}）。白色为天空，黑色为前景。"
    if Image.MAX_IMAGE_PIXELS and size[0] * size[1] > Image.MAX_IMAGE_PIXELS:
        # A native panorama can exceed Pillow's general image-size limit.
        # Check the user's TIFF dimensions and PNG type before allocating.
        if (len(data) < 33 or data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                or struct.unpack_from(">II", data, 16) != tuple(size)
                or data[24] not in (1, 2, 4, 8) or data[25] != 0):
            raise ValueError(message)
        import imagecodecs
        try:
            mask = imagecodecs.png_decode(data)
        except imagecodecs.PngError as error:
            raise ValueError(message) from error
        if mask.dtype != np.uint8 or mask.shape != tuple(reversed(size)):
            raise ValueError(message)
        return mask
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or image.mode not in ("1", "L") or image.size != tuple(size):
            raise ValueError(message)
        return np.array(image.convert("L"))


def reviewed_mask(record, data):
    _decode(data, record["size"])
    return dict(base=deepcopy(mask_identity(record)), digest=sha256(data).hexdigest(), png=b64encode(data).decode("ascii"))


def png_bytes(pixels):
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return stream.getvalue()


def automatic_mask(record, matte, uncertain):
    result = reviewed_mask(record, png_bytes(matte))
    flags = png_bytes(uncertain)
    result.update(base=deepcopy(mask_identity(record, automatic=True)),
                  origin="auto_v1", uncertain=b64encode(flags).decode("ascii"),
                  uncertain_digest=sha256(flags).hexdigest())
    return result


def cloud_key(record):
    """The parent mask already binds the adopted TIFF and internal PTO.

    An external image can acquire a calibrated projection after adoption.
    Never reuse an uncalibrated cloud estimate for the calibrated view.
    """
    size = record.get("size") or ()
    if len(size) != 2 or min(size) < 64 or max(size) < 256:
        return None
    chart = None
    if record.get("flavor") == "external" and record.get("external_chart"):
        from .external_panorama import verified_chart
        chart = verified_chart(record)
        if chart is not None:
            chart = {k: chart[k] for k in ("kind", "center", "scale", "axes") if k in chart}
    return ["cloud_edges_v1", list(size), chart]


def with_clouds(record, mask, coverage):
    """Keep the terrain digest intact for H-alpha recipes and manual review."""
    if mask.get("origin") != "auto_v1":
        raise ValueError("无法替换人工天空遮罩。")
    data = png_bytes(coverage)
    return dict(mask, clouds=dict(key=deepcopy(cloud_key(record)), terrain=mask["digest"],
                                  size=list(coverage.shape[::-1]), digest=sha256(data).hexdigest(),
                                  png=b64encode(data).decode("ascii")))


def _cloud_pixels(record, mask):
    cloud = mask.get("clouds")
    if not isinstance(cloud, dict) or cloud.get("key") != cloud_key(record) or cloud.get("terrain") != mask["digest"]:
        raise ValueError("当前底图的云层遮挡尚未就绪，请在流星处理页生成。")
    size = record["size"]
    if record.get("flavor") == "external" and max(size) > 3000:
        size = [max(2, round(n * (3000 / max(size)))) for n in size]
    data = b64decode(cloud["png"], validate=True)
    if cloud.get("size") != list(size) or sha256(data).hexdigest() != cloud.get("digest"):
        raise ValueError("已保存的云层遮挡损坏，请重新生成。")
    return _decode(data, size)


def clouds_ready(record, mask):
    if mask.get("base") != mask_identity(record, automatic="origin" in mask):
        return False
    if "origin" not in mask or cloud_key(record) is None:
        return True
    try:
        _cloud_pixels(record, mask)
    except (ValueError, TypeError, KeyError, OSError):
        return False
    return True


def load_meteor_mask(project, *, formal=False):
    """A single combined grid shared by preview, viewport and both TIFF layers."""
    terrain = load_mask(project, formal=formal)
    meta = project["meteorcraft_ui"]
    record, mask = meta["selected_reference"], meta["target_sky_mask"]
    if "origin" not in mask or cloud_key(record) is None:
        return terrain
    clouds = _cloud_pixels(record, mask)
    if clouds.shape == terrain.shape:
        return np.minimum(terrain, clouds)
    # Large external TIFFs retain the exact native alpha and terrain edges.
    # Expand the reduced cloud field by strips, using the preview pixel centres.
    from .external_tiff import coordinates as external_coordinates
    pitch, offset = external_coordinates(record["size"], clouds.shape[::-1])
    inverse = 1./pitch, -offset/pitch
    for start in range(0, len(terrain), 128):
        area = np.s_[start:min(len(terrain), start+128), 0:terrain.shape[1]]
        np.minimum(terrain[area], sample_mask(clouds, inverse, area), out=terrain[area])
    return terrain


def review_flags(record, mask):
    if "origin" not in mask:
        return None
    if mask["origin"] != "auto_v1":
        raise ValueError("天空遮罩版本无法识别，请重新生成或导入。")
    data = b64decode(mask["uncertain"], validate=True)
    if sha256(data).hexdigest() != mask["uncertain_digest"]:
        raise ValueError("天空遮罩复核记录损坏，请重新生成或导入。")
    return _decode(data, record["size"])


def review_regions(project, flags, *, include_clear=False):
    """Include the interpolation margin and curved mapped edges of each retained track."""
    from .stitch_meteor_layer import projected_regions
    if flags is None and not include_clear:
        return []
    regions = []
    for row in project.get("sources", ()):
        if row.get("usage") not in ("meteor", "both") or not row.get("meteor_enabled", row.get("enabled", True)):
            continue
        model = row.get("stitch_alignment") or {}
        for candidate in model.get("candidates", ()):
            if candidate.get("decision") != "accepted":
                continue
            polygon = candidate.get("outline", candidate["source"])
            size = flags.shape[::-1] if flags is not None else project["meteorcraft_ui"]["selected_reference"]["size"]
            for (l,t),(r,b) in projected_regions(polygon, model, size)[0]:
                if include_clear or flags[t:b,l:r].any():
                    regions.append((row["id"], (int(l),int(t),int(r),int(b))))
    return regions


def load_mask(project, *, formal=False):
    metadata = project["meteorcraft_ui"]
    record = metadata["selected_reference"]
    mask = metadata.get("target_sky_mask")
    if not matches(project):
        raise ValueError("这版底图的天空遮罩尚未就绪，请在流星处理页查看生成状态。")
    data = b64decode(mask["png"], validate=True)
    if sha256(data).hexdigest() != mask["digest"]:
        raise ValueError("已保存的天空遮罩损坏，请重新导入。")
    review_flags(record, mask)  # Validate persisted advisory metadata, without gating export.
    return _decode(data, record["size"])


def coordinates(composition, size):
    from . import desktop_stitch as stitch
    from .desktop_framing import unpack
    _, local = unpack(composition)
    if local:
        saved = np.array(local["target"]["size"])
        pitch = saved[0]/size[0]
        return pitch, (saved-1-(np.array(size)-1)*pitch)/2
    from . import native29
    if native29.native(composition):
        return native29.grid(composition, size)
    line, crop, *_ = stitch._composition_parts(composition)
    _, w, h, _ = stitch._panorama_fields(line)
    canvas, origin = stitch._export_canvas(line, crop, size)
    scale = w / canvas[0]
    offset = (np.array(origin) + .5 - np.array(canvas)/2)*scale + np.array([w,h])/2 - .5 - [crop[0], crop[2]]
    return scale, offset


def sample_mask(mask, transform, area):
    ys, xs = area
    if transform is None:
        coverage = mask[area]
    else:
        scale, offset = transform
        x = np.arange(xs.start, xs.stop)*scale + offset[0]
        y = np.arange(ys.start, ys.stop)*scale + offset[1]
        if max(*mask.shape, len(x), len(y)) < 32767:
            xx, yy = np.meshgrid(x.astype(np.float32), y.astype(np.float32))
            coverage = cv2.remap(mask, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            # Remap only the native ROI of each tile, keeping both source and
            # output indices within OpenCV's signed 16-bit coordinate range.
            coverage = np.empty((len(y), len(x)), np.uint8)
            edge = max(1, min(2048, int(32000 / scale)))
            x = x.clip(0, mask.shape[1] - 1)
            y = y.clip(0, mask.shape[0] - 1)
            for row in range(0, len(y), edge):
                ty = y[row:row+edge]
                top, bottom = int(ty[0]), int(ty[-1])+2
                for col in range(0, len(x), edge):
                    tx = x[col:col+edge]
                    left, right = int(tx[0]), int(tx[-1])+2
                    xx, yy = np.meshgrid((tx-left).astype(np.float32), (ty-top).astype(np.float32))
                    coverage[row:row+len(ty), col:col+len(tx)] = cv2.remap(
                        mask[top:bottom,left:right], xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return coverage


def clip_signal(mask, transform, area, alpha, flux):
    weight = sample_mask(mask, transform, area).astype(np.float32)/255
    return alpha*weight, flux*weight[..., None]
