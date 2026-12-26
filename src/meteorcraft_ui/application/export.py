"""Session settings and read-only input snapshots for external-reference meteor delivery."""

from meteor_align.i18n import tr
import copy
import re
from pathlib import Path

from ..backend.preparation import mapping, panorama_mode
from .meteors import base_record, check_saved_meteors, review_for
from .panorama import PROJECTION_LABELS as PROJECTIONS, panorama_parameters
from .preparation import processing_snapshot

EXPORT_KINDS = ("export_inspect", "export_preview", "export_run")
EXPORT_VIEWS = ("base", "meteors", "composite", "range")
HA_OUTPUTS = {"ha_merged": tr("单通道 Hα 合并 TIFF"), "ha_aligned": tr("各片独立对齐 Hα TIFF"), "ha_rgb": tr("Hα 合成 RGB TIFF")}
DEFAULT_SETTINGS = {"route": "B", "output_directory": "", "background": True, "meteor_layer_only": False,
                    "bits": 16, "percent": 100, "width": None, "include_base": False, "include_meteors": True,
                    **dict.fromkeys(HA_OUTPUTS, False)}
LAYER_OUTPUTS = {"meteors": tr("天球流星合并透明层"), "mask": tr("流星灰度蒙版")}
OUTPUTS = {"base": tr("全景底图"), "meteors": tr("流星合并透明层"), "composite": tr("完整合成图")}


def update_settings(settings, patch):
    if not isinstance(patch, dict) or set(patch) - (DEFAULT_SETTINGS.keys() | {"clipped_confirmation"}):
        raise ValueError(tr("无法识别导出设置。"))
    values = {**DEFAULT_SETTINGS, **settings, **patch}
    if values["route"] != "B" or any(type(values[key]) is not bool for key in ("background", "meteor_layer_only", "include_meteors", *HA_OUTPUTS)):
        raise ValueError(tr("无法识别输出方式或背景设置。"))
    from meteor_align.panorama_output import normalize
    normalize({key: values[key] for key in ("bits", "percent", "width")})
    if type(values["include_base"]) is not bool:
        raise ValueError(tr("独立底图设置无效。"))
    directory = values["output_directory"]
    if not isinstance(directory, str) or "\x00" in directory:
        raise ValueError(tr("导出目录无效。"))
    if directory and not Path(directory).is_absolute():
        raise ValueError(tr("请选择绝对输出路径。"))
    confirmation = values.get("clipped_confirmation", "")
    if not isinstance(confirmation, str) or (confirmation and not re.fullmatch(r"[0-9a-f]{64}", confirmation)):
        raise ValueError(tr("裁切确认无效。"))
    if any(values[key] != settings.get(key, DEFAULT_SETTINGS[key]) for key in DEFAULT_SETTINGS):
        values.pop("clipped_confirmation", None)
    return values


def group_delivery(request):
    return bool(request.get("stitch_group") or (request.get("ha") and any(
        request.get("export_settings", {}).get(key) for key in HA_OUTPUTS)))


def output_items(route, size=None, *, meteor_layer_only=False):
    width, height = size or (None, None)
    labels = LAYER_OUTPUTS if meteor_layer_only else OUTPUTS
    return [dict(key=key, label=name, width=width, height=height, bits=16, dpi=300, alpha=key != "mask", state="pending", path=None, message=tr("待导出")) for key, name in labels.items()]


def input_snapshot(project, path, backend, route, settings=None):
    from meteor_align.project import spherical_reference
    mode = panorama_mode(project)
    if route != "B":
        raise ValueError(tr('旧全景合成流程已退役。桌面拼接入口待重建，可选择外部 TIFF 作为共同底图。'))
    current = check_saved_meteors(project, path, backend)
    metadata = mapping(current.get("meteorcraft_ui"))
    selected = mapping(metadata.get("selected_reference"))
    from .ha import shared_state, adopted_record, DEFAULT_SETTINGS as HA_DEFAULTS
    state = shared_state(current) if metadata.get("ha") else {}
    ready = [row for row in state.get("layers", []) if isinstance(row, dict) and row.get("status") == "ready"
             and row.get("model") and isinstance(row.get("signature"), list) and len(row["signature"]) == 2]
    # Delivery consumes the applied Hα recipe even if a later draft has been edited.
    # An unadopted project can still deliver its currently reviewed Hα layers.
    from meteor_align.ha_adoption import is_recipe, reference_binding
    effect = metadata.get("ha_adoption")
    if is_recipe(effect) and effect.get("reference") == reference_binding(selected):
        state = shared_state(current)
        state["settings"] = effect["settings"]
        ready = [dict(path=row["source"][0], signature=row["source"][1:], mode="register",
                      status="ready", model=row["model"], include=True,
                      separation=row.get("separation", 50),
                      background_samples=row["background_samples"]) for row in effect["layers"]]
    extra = {}
    if ready and state.get("base"):
        stitch = adopted_record(current)
        if stitch:
            from meteor_align.target_sky import matches
            stitch["_project_path"] = str(path)
            if matches(current):
                stitch["_sky_mask"] = metadata["target_sky_mask"]
        has_meteors = any(backend.enabled(row, "meteor") and (
            row.get("polygons") or any(c.get("decision") == "accepted" for c in
                                       (row.get("stitch_alignment") or {}).get("candidates", [])))
            for row in current.get("sources", []))
        if not has_meteors and not spherical_reference(current):
            has_meteors = any(c.get("status") == "accepted" for frame in review_for(current).get("frames", {}).values()
                              for c in frame.get("candidates", []))
        ha_only = (not has_meteors or not (settings or {}).get("include_meteors", True))
        extra = dict(ha=dict(base=state["base"], layers=ready, settings={**HA_DEFAULTS, **state.get("settings", {})},
                             stitch=stitch), ha_only=ha_only, has_meteors=has_meteors)
    if spherical_reference(current) or extra.get("ha_only"):
        snapshot = processing_snapshot(current, backend, "meteor", mode)
        return dict(snapshot={"sources": snapshot["sources"], "reference": snapshot.get("reference"),
                              "meteorcraft_ui": {"selected_reference": selected,
                                                 "ha_adoption": metadata.get("ha_adoption"),
                                                 "target_sky_mask": metadata.get("target_sky_mask")}}, stitch_group=True, **extra)
    adoption = {}
    if metadata.get("selected_reference"):
        from .reference_actions import selected_base

        if selected_base(current, backend) is not None:
            adoption = {**mapping(metadata["selected_reference"]), "selected": True}
    snapshot = processing_snapshot(current, backend, "meteor", mode)
    celestial = {"schema_version": 1, "sources": snapshot["sources"], "reference": snapshot.get("reference", ""),
                 "reference_astrometry": snapshot.get("reference_astrometry")}
    if metadata.get("ha_adoption"):
        celestial["meteorcraft_ui"] = dict(selected_reference=selected, ha_adoption=metadata["ha_adoption"])
    return dict(snapshot=celestial,
                adoption=copy.deepcopy(adoption), review=copy.deepcopy(review_for(current)),
                valid_base=base_record(current, backend) is not None,
                parameters=panorama_parameters(project), **extra)
