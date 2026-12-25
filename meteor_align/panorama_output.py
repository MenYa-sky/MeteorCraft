"""Panorama export settings and target sampling on a fixed composition."""
from .i18n import tr
import re
import numpy as np

from .scaled_canvas import ScaledCanvas


DEFAULTS = dict(percent=100, width=None, format="tiff", bits=16, color="source",
                acceleration="auto", quality=95, background="#000000")


def normalize(options=None):
    if options is not None and (not isinstance(options, dict) or set(options) - DEFAULTS.keys()):
        raise ValueError(tr("无法识别全景导出规格。"))
    values = {**DEFAULTS, **(options or {})}
    if type(values["percent"]) is not int or values["percent"] not in (25, 50, 100):
        raise ValueError(tr("请选择 25%、50%、100% 或自定义宽度。"))
    width = values["width"]
    if width is not None and (type(width) is not int or width < 2):
        raise ValueError(tr("自定义宽度须为至少 2 的整数。"))
    if values["acceleration"] not in ("auto", "cpu"):
        raise ValueError(tr("请选择自动或仅 CPU 色彩转换。"))
    fmt = values["format"]
    if fmt not in ("tiff", "png", "jpeg") or values["color"] not in ("source", "srgb"):
        raise ValueError(tr("导出格式或目标色彩空间无效。"))
    if type(values["bits"]) is not int or values["bits"] not in ((8, 16) if fmt == "tiff" else (8,)):
        raise ValueError(tr("TIFF 支持 8 或 16 位，PNG 和 JPEG 分享图使用 8 位。"))
    if type(values["quality"]) is not int or not 1 <= values["quality"] <= 100:
        raise ValueError(tr("JPEG 质量须为 1–100。"))
    if not isinstance(values["background"], str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", values["background"]):
        raise ValueError(tr("请选择有效的 JPEG 背景颜色。"))
    values["background"] = values["background"].upper()
    return values


def filename(options=None):
    extension = {"tiff": "tif", "png": "png", "jpeg": "jpg"}
    return "全景图." + extension[normalize(options)["format"]]


def recommended_size(framed, project, ground, fallback, pixel_cells):
    """Match the angular pitch at the projection centre to the finest source."""
    from .catalog_solver import vectors
    from .ground_camera import rays
    from .relative_panorama import sky_model

    offsets = np.array([[-.5, 0], [.5, 0], [0, -.5], [0, .5]])

    def pitch(directions):
        a, b = directions[::2], directions[1::2]
        return np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a*b).sum(axis=1))

    base = framed.base
    center = base.sky_to_pixel_points([base.center])[0]
    view_pitch = pitch(vectors(framed.pixel_to_sky_points(framed.from_base(center) + offsets)))
    source_pitch = []
    shared_lens_measured = False
    for item in project["sources"]:
        sid = item["id"]
        if ground.get("intrinsics") is not None and sid not in ground.get("camera_profiles", {}):
            if not shared_lens_measured:
                principal = np.asarray(ground["intrinsics"][1:])
                source_pitch.extend(pitch(rays(principal + offsets, ground, sid)))
                shared_lens_measured = True
        elif sid in ground.get("camera_profiles", {}):
            from .ground_camera import profile
            camera = profile(ground, sid)
            middle = np.array([camera.principal_point_x_px, camera.principal_point_y_px])
            source_pitch.extend(pitch(camera.pixel_to_camera_ray_points(middle + offsets)))
        elif item.get("content_role") != "ground":
            model = sky_model(item, ground, framed)
            middle = (np.array([model.image_width_px, model.image_height_px]) - 1) / 2
            source_pitch.extend(pitch(vectors(model.pixel_to_sky_points(middle + offsets))))
    valid = [v for v in source_pitch if np.isfinite(v) and v > 0]
    if not valid or not np.all(np.isfinite(view_pitch)) or min(view_pitch) <= 0:
        return list(fallback)
    factor = max(view_pitch) / min(valid)
    offset = 0 if pixel_cells else 1
    size = np.maximum(2, np.rint((np.asarray(framed.size)-offset)*factor).astype(int)+offset)
    if pixel_cells:
        unit = 3 if framed.size[0]*2 == framed.size[1]*3 else 2
        size[0] = max(unit, round(size[0]/unit)*unit)
        size[1] = round(size[0]*framed.size[1]/framed.size[0])
    return size.tolist()


def output_canvas(canvas, options):
    if options is None:
        return canvas
    values = normalize(options)
    w, h = getattr(canvas, "recommended_size", canvas.size)
    width = values["width"] or max(2, round(w * values["percent"] / 100))
    height = max(2, round(width * h / w))
    if canvas.pixel_cells:
        unit = 3 if canvas.size[0] * 2 == canvas.size[1] * 3 else 2
        if values["width"] and width % unit:
            raise ValueError(tr("当前投影的导出宽度须为 {unit} 的倍数。", unit=unit))
        width = max(unit, round(width / unit) * unit)
        height = round(width * h / w)
    if [width, height] == canvas.size:
        return canvas
    return ScaledCanvas(canvas.base, [width, height], pixel_cells=canvas.pixel_cells)
