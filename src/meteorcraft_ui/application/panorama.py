"""Projection settings and persisted panorama records used by the project session."""

from meteor_align.i18n import tr
import copy
import math
from pathlib import Path

from ..backend.preparation import mapping, panorama_mode


PROJECTION_LABELS = {
    "auto": tr("按覆盖范围自动选择"),
    "mercator": tr("墨卡托"),
    "stereographic": tr("立体投影"),
    "equirectangular": tr("等距柱状展开"),
    "cylindrical": tr("圆柱投影"),
    "vertical_mercator": tr("纵向墨卡托"),
    "rectilinear": tr("直线投影"),
    "panini": tr("Panini 宽幅投影"),
    "fisheye": tr("等距鱼眼投影"),
    "cubemap": tr("立方体六面展开"),
    "surround": tr("天空居中环景"),
}
LOCAL_PROJECTIONS = tuple(key for key in PROJECTION_LABELS if key != "surround")
SURROUND_PROJECTIONS = ("surround", "equirectangular", *(
    key for key in LOCAL_PROJECTIONS if key not in ("auto", "equirectangular")
))
FRAMING_DEFAULTS = {
    "rotation": 0., "zoom": 1., "vertical": 0.,
    "left": 0., "right": 0., "top": 0., "bottom": 0.,
}
_PARAMETERS = {
    "projection": "auto", "roll": 0., "pitch": 0., "yaw": 0.,
    "framing": FRAMING_DEFAULTS,
}
_RANGES = {
    "roll": (-45., 45.), "pitch": (-60., 60.), "yaw": (-90., 90.),
    "color_strength": (0., 1.), "rotation": (-180., 180.), "zoom": (.5, 3.),
    "vertical": (-50., 50.), **dict.fromkeys(("left", "right", "top", "bottom"), (0., 45.)),
}


def _number(name, value):
    if isinstance(value, bool):
        raise ValueError(tr("构图参数无效：{name}", name=name))
    number = float(value)
    low, high = _RANGES[name]
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(tr("构图参数超出范围：{name}", name=name))
    return number


def _default(mode):
    defaults = copy.deepcopy(_PARAMETERS)
    return {**defaults, "projection": projection_options(mode)[0]}


def projection_options(mode):
    return SURROUND_PROJECTIONS if mode == "surround" else LOCAL_PROJECTIONS


def _normalize(mode, base, patch):
    if not isinstance(patch, dict) or set(patch) - _PARAMETERS.keys():
        raise ValueError(tr("无法识别构图参数。"))
    if "framing" in patch and (
        not isinstance(patch["framing"], dict) or set(patch["framing"]) - FRAMING_DEFAULTS.keys()
    ):
        raise ValueError(tr("无法识别裁剪或构图参数。"))
    values = {**base, **patch, "framing": {**base["framing"], **patch.get("framing", {})}}
    if values["projection"] not in projection_options(mode):
        raise ValueError(tr("投影与当前底图模式不一致。"))
    values.update({name: _number(name, values[name]) for name in ("roll", "pitch", "yaw")})
    values["framing"] = {name: _number(name, value) for name, value in values["framing"].items()}
    if values["projection"] == "cubemap" and values["framing"] != FRAMING_DEFAULTS:
        raise ValueError(tr("立方体六面保持完整 3:2 布局，请重置平面构图和裁剪。"))
    if values["projection"] == "surround":
        values["yaw"] = 0.
    return values


def _existing_parameters(source, mode, base):
    # Ignore incompatible settings from historical projects without altering their raw values.
    values = {key: source[key] for key in _PARAMETERS if key in source}
    framing = mapping(values.get("framing"))
    values["framing"] = {key: framing[key] for key in FRAMING_DEFAULTS if key in framing}
    if "projection" in values and values["projection"] not in projection_options(mode):
        if mode == "surround":
            return base
        values.pop("projection")
    defaults = {**base, "framing": FRAMING_DEFAULTS} if values.get("projection") == "cubemap" else base
    try:
        return _normalize(mode, defaults, values)
    except (TypeError, ValueError):
        return base


def panorama_parameters(project, patch=None):
    mode = panorama_mode(project)
    metadata = mapping(project.get("meteorcraft_ui"))
    base = _existing_parameters(mapping(metadata.get("projection_preferences")), mode, _default(mode))
    return base if patch is None else _normalize(mode, base, patch)


def signatures_current(signatures, signature):
    try:
        return bool(signatures) and all(
            isinstance(record, list) and len(record) == 3 and signature(record[0]) == record
            for record in signatures
        )
    except (OSError, ValueError, TypeError):
        return False


def reset_panorama_parameters(project):
    return store_parameters(project, _default(panorama_mode(project)))


def store_parameters(project, parameters):
    metadata = mapping(project.get("meteorcraft_ui"))
    return {**project, "meteorcraft_ui": {**metadata, "projection_preferences": copy.deepcopy(parameters)}}
