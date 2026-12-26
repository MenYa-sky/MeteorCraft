"""Hα image operations shared by interactive review and final delivery."""
from meteor_align.i18n import tr
from pathlib import Path

from ..application.ha import project_signature


def file_signature(path):
    try:
        stat = Path(path).stat()
        return [stat.st_size, stat.st_mtime_ns]
    except (OSError, ValueError):
        return None


def resolve_base(base, record, files_dir, cancelled, report):
    if base["kind"] == "project":
        if not record or base["signature"] != project_signature(record):
            raise ValueError(tr("采用的工程全景已经变化，请重新选定。"))
        path = Path(record["image"])
        if file_signature(path) != record["image_signature"][1:]:
            raise ValueError(tr("采用的工程预览已变化，请重新采用底图。"))
        return path
    path = Path(base["path"])
    if not base["signature"] or file_signature(path) != base["signature"]:
        raise ValueError(tr("外部底图已移动或修改，请重新选择。"))
    return path


def check_source(layer):
    if not layer["signature"] or file_signature(layer["path"]) != layer["signature"]:
        raise ValueError(tr("Hα 文件已移动或修改，请重新加入。"))


def _next_output(directory, stem):
    path = directory / f"{stem}.tif"
    suffix = 2
    while path.exists():
        path = directory / f"{stem}_{suffix}.tif"
        suffix += 1
    return path


def _sampling_model(layer):
    return None if layer["mode"] == "identity" else layer["model"]


def export_layers(base_path, layers, directory, cancelled, report, *, monochrome=False,
                  canvas_size=None, delivery_bits=None):
    from meteor_align import ha_image, ha_registration

    updates = []
    for index, layer in enumerate(layers, 1):
        if cancelled():
            break
        source = Path(layer["path"])
        report(tr("正在输出 {v0}（{index}/{v2}）", v0=source.name, index=index, v2=len(layers)))
        try:
            check_source(layer)
            destination = _next_output(directory, source.stem + ("_Ha_单通道" if monochrome else "_Ha_对齐"))
            path = ha_image.export_aligned(base_path, source, _sampling_model(layer), destination,
                                           inverse_map=ha_registration.inverse_map, cancelled=cancelled, monochrome=monochrome,
                                           canvas_size=canvas_size, delivery_bits=delivery_bits)
            updates.append({"path": str(source), "output": str(path), "export_error": ""})
        except InterruptedError:
            break
        except Exception as error:
            if cancelled():
                break
            updates.append({"path": str(source), "export_error": str(error) or type(error).__name__})
    return updates


def _composition_options(base_path, layers, settings, record, cancelled):
    from meteor_align import ha_registration

    pairs = [(layer["path"], _sampling_model(layer)) for layer in layers]
    mask = settings.get("mask_path")
    if pairs and settings.get("project_mask"):
        if not record or not record.get("_sky_mask"):
            raise ValueError(tr("工程天空遮罩已变化或不可用，请在工程中更新遮罩或调整叠加设置。"))
        from meteor_align.ha_reference import project_mask

        mask = project_mask(record, base_path, cancelled)
    options = {"strength": settings["strength"] / 100, "star_protection": settings["protection"] / 100,
               "region": settings.get("region"), "mask_path": mask,
               "suppress_background": settings["suppress_background"],
               "background_samples": [layer.get("background_samples", []) for layer in layers],
               "separations": [layer.get("separation", 50) for layer in layers],
               "overlap": settings["overlap"], "inverse_map": ha_registration.inverse_map,
               "cancelled": cancelled}
    return pairs, options


def compose(base_path, layers, settings, cancelled, directory=None, *, record=None, view="composite"):
    from meteor_align import ha_image

    if directory is None and view == "base":
        image = ha_image.preview_composite(base_path, [], max_size=1600, cancelled=cancelled, view="base")
        return image, ha_image.base_size(base_path)
    for layer in layers:
        check_source(layer)
    pairs, options = _composition_options(base_path, layers, settings, record, cancelled)
    if directory is None:
        image = ha_image.preview_composite(base_path, pairs, max_size=1600, view=view, **options)
        return image, ha_image.base_size(base_path)
    title = Path(record["_project_path"]).stem if record else base_path.stem
    return ha_image.export_composite(base_path, pairs, _next_output(directory, title + "_Ha_合成"), **options)
