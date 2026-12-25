"""Stage the selected Hα products together with any requested meteor products."""
from meteor_align.i18n import tr
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import tifffile

from ..application.export import HA_OUTPUTS
from . import ha_output
from .export import _cancel, _delivery_parent, mask_spec, tiff_spec
from .preparation import _result


def _legacy_meteors(backend, request, project, report, directory, progress, cancelled):
    """Use the celestial writer for an explicitly combined delivery."""
    from meteor_align.export_progress import ExportProgress
    settings = request["export_settings"]
    layer_only = settings["meteor_layer_only"]
    result = backend.final.export_final(project, directory, settings["background"] and not layer_only,
                                        ExportProgress(progress), cancelled, force_alpha=True,
                                        external_reference=True, meteor_layer_only=layer_only)
    approved = {name for name, _ in report.get("clipped_selections", [])}
    if (result["size"] != report["size"] or not result["sources"] or any(
            src["alpha_pixels"] <= 0 or (src["canvas_status"] != "inside" and not
            (src["canvas_status"] == "clipped" and src["id"] in approved)) for src in result["sources"])):
        raise ValueError(tr("流星选区与已检查的范围不符，未发布成品。"))
    items = [row for row in report["items"] if row["key"] not in HA_OUTPUTS]
    if len(items) != len(result["files"]):
        raise ValueError(tr("天球流星成品数量与清单不符。"))
    files = []
    for item, name in zip(items, result["files"]):
        path = Path(name)
        if item["key"] == "mask":
            mask_spec(path, report["size"])
        else:
            tiff_spec(path, backend.final, report["size"])
        files.append({**item, "filename": path.name})
    return files


def run(backend, request, progress, cancelled):
    from meteor_align import ha_image, ha_panorama, ha_recipe, desktop_stitch, target_sky
    from meteor_align.ha_adoption import active_effect, base_preview, effect_inputs, is_recipe
    from ..application.panorama import signatures_current

    kind, state, settings = request["kind"], request["ha"], request["export_settings"]
    only = request["ha_only"]
    legacy = not request.get("stitch_group")
    if kind == "export_preview" and not only and not legacy:
        return backend._stitch_group(request, progress, cancelled)
    reference = request["adoption"] if legacy else request["snapshot"]["meteorcraft_ui"]["selected_reference"]
    geometry = reference.get("stitch_geometry") or {}
    deps = [reference["image_signature"], *geometry.get("sources", [])]
    if geometry.get("pto"):
        deps.append(geometry["pto"])
    included = [r for r in state["layers"] if r.get("include", True)]
    selected = [k for k in HA_OUTPUTS if settings.get(k)]
    for row in state["layers"] if "ha_aligned" in selected else included:
        deps.append([row["path"], *row["signature"]])
    if mask := state["settings"].get("mask_path"):
        deps.append(backend.signature(mask))
    token = ha_image.scratch_directory.set(request["files_dir"])
    try:
        def current():
            _cancel(cancelled)
            if not signatures_current(deps, backend.signature):
                raise ValueError(tr("底图或 Hα 输入文件已变化，请重新检查。"))

        current()
        base = state["base"]
        record = state["stitch"]
        def resolve():
            return ha_output.resolve_base(base, record, request["files_dir"], cancelled,
                                          lambda text: progress(1, 100, text))

        frozen = active_effect(request["snapshot"])
        ref = recipe = None
        if record:
            ref = ha_panorama.Panorama(frozen["panorama"] if is_recipe(frozen) else record,
                                       cancelled, request["files_dir"])
            recipe = frozen or ha_recipe.make_recipe(ref, included, state["settings"])
        if effect := recipe or frozen:
            deps.extend(effect_inputs(effect))
        if legacy:
            report, meteor_project, dependencies = backend._inspect(request, cancelled)
            deps.extend(dependencies)
        if kind == "export_preview" and legacy:
            if not report["can_preview"]:
                raise ValueError(report["message"])
            pixels, size = backend._preview(request, report, meteor_project, cancelled)
            current()
            view = dict(route="B", view=request["view"], source_size=size)
            return _result(kind, "completed", tr("预览已生成。"), pixels=pixels, record=view,
                           _verified_dependencies=deps, **view)
        if kind == "export_preview":
            if request["view"] not in ("base", "composite"):
                raise ValueError(tr("仅 Hα 输出可预览底图与合成图。"))
            if ref:
                if is_recipe(recipe):
                    with ha_recipe.sampling(recipe, cancelled) as sampler:
                        pixels = sampler.views()[request["view"]]
                else:
                    pixels = base_preview(record, recipe if request["view"] == "composite" else None, cancelled)
                size = ref.native
            elif frozen:
                pixels = base_preview(reference, frozen if request["view"] == "composite" else None, cancelled)
                size = reference["size"]
            else:
                pixels, size = ha_output.compose(resolve(), included, state["settings"], cancelled,
                                                 record=record, view=request["view"])
            current()
            view = dict(route="B", view=request["view"], source_size=list(size))
            return _result(kind, "completed", tr("Hα 预览已生成。"), pixels=pixels, record=view,
                           _verified_dependencies=deps, **view)

        native = ref.native if ref else tuple(reference["size"])
        if only:
            size = desktop_stitch.export_size(native, {k: settings[k] for k in ("percent", "width")})
            report = dict(size=size, issues=[], items=[], can_preview=True, can_export=False, enabled_count=0)
        elif not legacy:
            inspection = backend._stitch_group({**request, "kind": "export_inspect"}, progress, cancelled)
            report = inspection["inspection"]
            deps.extend(inspection["_verified_dependencies"])
        if not only and not report["can_export"]:
            return _result(kind, "completed" if kind == "export_inspect" else "failed",
                           report["message"], inspection=report, _verified_dependencies=deps)
        size = tuple(report["size"])
        bits = 16 if legacy else settings["bits"]
        try:
            parent = _delivery_parent(request, backend.storage.persistent_path)
            if not selected:
                raise ValueError(tr("请勾选要导出的 Hα TIFF。"))
            if not included and any(key != "ha_aligned" for key in selected):
                raise ValueError(tr("请在 Hα 页勾选至少一个已配准的叠加图层。"))
            report["items"].extend(dict(key=k, label=HA_OUTPUTS[k], width=size[0], height=size[1], bits=bits)
                                   for k in selected)
            report.update(can_export=True, message=tr("已就绪。"))
        except (OSError, ValueError) as error:
            report.update(can_export=False, message=str(error))
        values = dict(inspection=report, _verified_dependencies=deps)
        if kind == "export_inspect" or not report["can_export"]:
            return _result(kind, "completed" if kind == "export_inspect" else "failed", report["message"], **values)
        with TemporaryDirectory(dir=parent, prefix=".meteorcraft-incomplete-") as temporary, ExitStack() as scope:
            root = Path(temporary)
            scope.callback(ha_image.scratch_directory.reset, ha_image.scratch_directory.set(root))
            options = {key: settings[key] for key in ("percent","width","bits")}
            if ref:
                if size != desktop_stitch.export_size(ref.native, options):
                    raise ValueError(tr("Hα 与流星的交付画布不一致，请重新检查。"))
                transform = target_sky.coordinates(ref.composition, size)
                grid_step, grid_origin = ref.map_grid(size)
                base_path = root / "base.tif"
                from meteor_align.export_progress import ExportProgress, portion
                rendering = portion(ExportProgress(progress), 1, 45)
                if frozen and not is_recipe(frozen) and ref.seams is None:
                    # Earlier projects saved the native gain plane without a seam archive.
                    # Use their original formal panorama path, at the requested output size.
                    work = root / "panorama"
                    work.mkdir()
                    desktop_stitch.render_export(ref.paths, ref.composition, ref.native,
                        dict(percent=options["percent"], width=options["width"], bits=16, format="tiff", color="source"),
                        work, base_path, rendering, cancelled)
                else:
                    ha_panorama.render_base(ref, size, root, base_path, rendering)
                request = {**request, "_rendered_base": base_path}
            else:
                from meteor_align.external_tiff import coordinates, prepare_base
                source_path = base_path = resolve()
                transform = coordinates(native, size)
                grid_step, grid_origin = transform
                if "ha_rgb" in selected:
                    # Compute the draft gain in original coordinates so masks, samples
                    # and star protection stay registered even at a custom width.
                    recipe = frozen
                    if not recipe:
                        pairs, params = ha_output._composition_options(
                            source_path, included, state["settings"], None, cancelled)
                        plane = root / "gain.tif"
                        ha_image.export_composite(source_path, pairs, plane, gain_only=True, **params)
                        recipe = dict(plane=backend.signature(plane), size=native, grid=[1., [0., 0.]])
                    base_path = root / "base.tif"
                    prepare_base(source_path, base_path, size, root, cancelled)
                    request = {**request, "_rendered_base": base_path}
            start = 45 if ref else 1
            after_meteors = start if only else (70 if ref else 50)

            def meteor_progress(done, total, message):
                value = start + (after_meteors-start)*done//max(1, total)
                progress(value, 100, message)

            if only or legacy:
                stage = root / (".meteorcraft-ready-" + uuid4().hex)
                stage.mkdir()
                files = []
                if legacy:
                    rendered = root / "meteors"
                    rendered.mkdir()
                    files = _legacy_meteors(backend, request, meteor_project, report, rendered,
                                            meteor_progress, cancelled)
                    for item in files:
                        (rendered / tr("成品") / item["filename"]).rename(stage / item["filename"])
            else:
                part = backend._stitch_group({**request, "export_settings": {
                    **settings, "output_directory": str(root)}},
                    meteor_progress, cancelled)
                if part["state"] != "completed":
                    return part
                stage, files = Path(part["staging_directory"]), part["_files"]
            _cancel(cancelled)
            low = after_meteors
            layers = state["layers"]
            if ref or size != native:
                layers = [dict(row, mode="register", model=dict(kind="output_grid", native=row["model"],
                               grid=[grid_step, grid_origin.tolist()])) for row in layers]
            for index, key in enumerate(selected):
                current()
                level = low + (98-low)*index//len(selected)
                progress(level, 100, HA_OUTPUTS[key])
                if key == "ha_aligned":
                    rows = ha_output.export_layers(base_path, layers, stage, cancelled,
                                                   lambda text: progress(level, 100, text),
                                                   canvas_size=size, delivery_bits=bits)
                    _cancel(cancelled)
                    for row in rows:
                        if row.get("export_error"):
                            raise ValueError(row["export_error"])
                    paths = [Path(row["output"]) for row in rows]
                elif key == "ha_rgb":
                    destination = (stage / "Hα_合成.tif" if ref else
                                   ha_output._next_output(stage, source_path.stem + "_Ha_合成"))
                    paths = [ha_recipe.write_rgb(base_path, destination, recipe, size, transform,
                                                 root, bits, cancelled)]
                else:
                    pairs = [(row["path"], ha_output._sampling_model(row)) for row in layers if row.get("include", True)]
                    path = stage / "合并_Ha_单通道.tif"
                    ha_image.export_merged(base_path, pairs, path, overlap=state["settings"]["overlap"],
                                           cancelled=cancelled, canvas_size=size, delivery_bits=bits)
                    paths = [path]
                for path in paths:
                    with tifffile.TiffFile(path) as tif:
                        page = tif.pages[0]
                        if ((page.imagewidth, page.imagelength) != size
                                or page.bitspersample != bits or page.compression.name != "LZW"
                                or (key == "ha_merged" and page.samplesperpixel != 1)
                                or (key == "ha_aligned" and (page.samplesperpixel != 4 or tuple(page.extrasamples) != (2,)))
                                or (key == "ha_rgb" and page.samplesperpixel not in (3, 4))):
                            raise ValueError(tr("Hα 输出规格不符：{v0}", v0=path.name))
                        files.append(dict(key=key, filename=path.name, bits=page.bitspersample,
                                          width=page.imagewidth, height=page.imagelength))
            current()
            target = parent / stage.name
            for item in files:
                stamp = backend.signature(stage / item["filename"])
                item["signature"] = [str(target / item["filename"]), *stamp[1:]]
            progress(99, 100, tr("正在核验并发布导出文件。"))
            stage.rename(target)
        return _result(kind, "completed", tr("已核验 TIFF。"), staging_directory=str(target), _files=files, **values)
    finally:
        ha_image.scratch_directory.reset(token)
