"""Hα registration, preview, and adoption using the pinned 1.3.1 engine."""

from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from processing import changed, selected


def _key(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()


def mask_row(doc):
    custom = doc.get("ha_mask")
    if custom:
        return custom
    sky = doc.get("sky")
    if doc.get("use_sky") and sky and sky.get("confirmed"):
        from sky_mask import terrain_row
        return terrain_row(sky, required=False)
    return None


def model_key(doc, row):
    base = doc["base"]
    pano = (base.get("adopted_pano") or doc["pano"]) if base.get("origin") == "pano" else None
    geometry = ["native89", pano.get("geometry_stamp"), pano.get("stamp")] if pano else None
    return _key([base["stamp"], geometry, row["stamp"],
                 row.get("ha_mode", "register"), row.get("pairs", [])])


def draft_key(doc):
    if not doc.get("base"):
        return None
    fields = [doc.get(name) for name in ("fusion", "strength", "protect", "extract", "overlap", "region")]
    return _key([doc["base"]["stamp"], fields, (mask_row(doc) or {}).get("stamp", "missing-terrain" if doc.get("use_sky") else None),
                 [[row["id"], model_key(doc, row), row["separation"], row.get("samples", [])]
                  for row in selected(doc, "ha")]])


def adopted_current(doc):
    record = doc.get("ha")
    if not record or not doc.get("fusion") or not selected(doc, "ha"):
        return False
    key = record.get("draft_key")
    return key == draft_key(doc) if key else not doc.get("ha_draft_dirty")


def adopted_models(doc):
    record = doc.get("ha")
    if not record or not doc["base"]:
        return {}
    result = {}
    for row in doc["photos"]:
        if row["role"] != "ha":
            continue
        info = record["info"].get(row["id"], {})
        key = info.get("model_key")
        if not key and not doc.get("ha_draft_dirty") and doc["base"].get("origin") != "pano":
            key = model_key(doc, row)
        if key and info.get("model"):
            result[key] = info
    return result


def _vectors_from_mapping(registration, model, source, target):
    """Report measured holdout offsets in native target pixels."""
    import numpy as np

    source, target = np.asarray(source), np.asarray(target)
    def mapped(dx=0, dy=0):
        return np.column_stack(registration.inverse_map(model, target[:, 0] + dx, target[:, 1] + dy))

    mapped_target = mapped()
    delta = mapped_target - source
    dx = (mapped(.25) - mapped(-.25)) * 2
    dy = (mapped(dy=.25) - mapped(dy=-.25)) * 2
    determinant = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
    okay = (np.isfinite(np.column_stack((delta, dx, dy))).all(axis=1)
            & (mapped_target >= 0).all(axis=1) & (abs(determinant) > 1e-8))
    u = (delta[okay, 0] * dy[okay, 1] - delta[okay, 1] * dy[okay, 0]) / determinant[okay]
    v = (dx[okay, 0] * delta[okay, 1] - dx[okay, 1] * delta[okay, 0]) / determinant[okay]
    return np.column_stack((u, v)).tolist()


def _register(registration, path, target, pairs, cancelled):
    """Preserve the engine's accepted fit and retain its measured holdout points."""
    from meteor_align import ha_local_warp

    errors = registration._errors
    sphere = registration._sphere_candidate
    local = ha_local_warp.fit_local_warp
    checks = {}

    def plane_errors(model, source, destination):
        checks[id(model)] = (model, source, destination)
        return errors(model, source, destination)

    def local_fit(predict, size, target_size, a, b, aa, bb, limit, stop, **args):
        model, metrics = local(predict, size, target_size, a, b, aa, bb, limit, stop, **args)
        checks[id(model)] = (model, aa, bb)
        return model, metrics

    def sphere_fit(fitted, metrics, size, pitch, offset, method):
        model, metrics = sphere(fitted, metrics, size, pitch, offset, method)
        if fitted["holdout"]:
            metrics["vectors"] = [[(a - b) / pitch for a, b in zip(item["predicted"], item["target"])]
                                  for item in fitted["holdout"]]
        return model, metrics

    # This worker executes one Hα request. Keep the engine's checks, thresholds,
    # chosen model, and measurements paired while it runs on the same thread.
    with (patch.object(registration, "_errors", plane_errors),
          patch.object(registration, "_sphere_candidate", sphere_fit),
          patch.object(ha_local_warp, "fit_local_warp", local_fit)):
        model, metrics = registration.register(path, target, cancelled=cancelled, pairs=pairs)
    if id(model) in checks:
        _, source, destination = checks[id(model)]
        metrics["vectors"] = _vectors_from_mapping(registration, model, source, destination)
    return model, metrics


def _coarse_feedback(ctx, base, row, model):
    # A visual hint only. Never put an unvalidated model in the draft cache.
    import os
    from PIL import Image
    from meteor_align import ha_image
    try:
        pixels=ha_image.preview_composite(base,[(row["path"],model)],max_size=384,cancelled=ctx.cancelled)
        scratch=ctx.job/"coarse-part.png"
        Image.fromarray(pixels).save(scratch)
        os.replace(scratch,ctx.job/"coarse.png")
    except (OSError, ValueError, TypeError, KeyError):
        ctx.check()


def _prepare(doc, ctx, models, force, failures=None, *, feedback=False):
    from meteor_align import ha_image, ha_registration

    if not doc["fusion"]:
        raise ValueError("请先开启 Hα 星云融合")
    base = ctx.verify(doc["base"])
    rows = selected(doc, "ha")
    if not rows:
        raise ValueError("请启用 Hα 照片，或直接跳过")
    if len({row["id"] for row in rows}) != len(rows) or len({tuple(row["stamp"]) for row in rows}) != len(rows):
        raise ValueError("Hα 照片或标识重复，请先整理素材")
    if doc.get("use_sky") and not mask_row(doc):
        raise ValueError("工程天空遮罩缺少已确认的地景通道，请重新生成并确认")
    ready = []
    if failures is None:
        failures = {}
    target = None
    layers, info = [], {}
    stored = adopted_models(doc)
    stored.update(models or {})
    canvas_size = (doc["base"]["width"], doc["base"]["height"])
    for index,row in enumerate(rows):
        ctx.check()
        try:
            if row["id"] in failures:
                continue
            path = ctx.verify(row)
            key = model_key(doc, row)
            pairs = row.get("pairs") or None
            identity = row.get("ha_mode") == "identity"
            entry = stored.get(key)
            forced = row["id"] in force if isinstance(force, list) else row["id"] == force
            if entry and not forced and entry.get("model"):
                entry = {k: v for k, v in entry.items() if k != "signal"}
            else:
                ctx.progress(f"{index}/{len(rows)} · "+("核对同尺寸素材 · " if identity else "配准 · ")+path.name)
                if identity:
                    model, metrics = {"kind": "identity"}, {}
                    dims = ha_image.ha_size(path)
                    if dims != canvas_size:
                        if doc["base"].get("origin") != "pano":
                            raise ValueError(path.name + " 与底图尺寸不同，不能作为已配准片")
                        import ha_native
                        if target is None:
                            target = ha_native.reference(doc, ctx)
                        if dims != target.native:
                            raise ValueError(path.name + " 与拼接原尺寸不匹配")
                        pitch, offset = target.map_grid(canvas_size)
                        model = dict(kind="output_grid", native=model, grid=[float(pitch),offset.tolist()])
                else:
                    if pairs and len(pairs) < 8:
                        raise ValueError("手工配准需要至少八对分散同名星，或清除同名星后自动配准")
                    if doc["base"].get("origin") == "pano":
                        import ha_native
                        if target is None:
                            target = ha_native.reference(doc, ctx)
                        notify=(lambda model:_coarse_feedback(ctx,base,row,model)) if feedback else None
                        model, metrics = ha_native.register(target, row, canvas_size, ctx, notify)
                    else:
                        if target is None:
                            target = ha_registration.prepare_target(base, None, cancelled=ctx.cancelled)
                        model, metrics = _register(ha_registration, path, target, pairs, ctx.cancelled)
                coverage = ha_image.coverage_info(base, path, None if model["kind"] == "identity" else model,
                                                  cancelled=ctx.cancelled, canvas_size=canvas_size)
                if coverage["ratio"] <= 0:
                    raise ValueError(path.name + " 与底图没有重叠")
                entry = dict(p95=metrics.get("holdout_p95_px"), ratio=float(coverage["ratio"]),
                             validation=metrics.get("validation"), manual=bool(pairs and not identity), holdout_stars=metrics.get("holdout_stars"),
                             outlines=coverage["outlines"], bbox=coverage.get("bbox"), model=model, residuals=metrics.get("vectors", []),
                             distances=metrics.get("residuals_px", []))
            info[row["id"]] = dict(entry, model_key=key)
            active_model = entry["model"]
            layers.append((path, None if active_model.get("kind") == "identity" else active_model))
            ready.append(row)
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            ctx.check()
            failures[row["id"]] = Path(row["path"]).name + " · " + str(exc)
    if not ready:
        if failures and getattr(ctx, "job", None):
            from processing import write_json
            write_json(ctx.job/"ha_failures.json",dict(info={}, failures=failures, draft_key=draft_key(doc)))
        raise ValueError("\n".join(failures.values()))
    rows = ready
    observed = [*rows, doc["base"]]
    opts = dict(strength=doc["strength"] / 100, star_protection=doc["protect"] / 100,
                overlap=doc["overlap"], separations=[row["separation"] for row in rows],
                cancelled=ctx.cancelled, suppress_background=doc["extract"], region=doc["region"],
                background_samples=[row.get("samples", []) for row in rows])
    custom = doc.get("ha_mask")
    if custom:
        if custom["target"] != doc["base"]["stamp"]:
            raise ValueError("Hα 遮罩与当前底图不匹配，请重新选取")
        opts["mask_path"] = ctx.verify(custom)
        observed.append(custom)
    elif doc.get("use_sky"):
        import sky_mask
        sky = sky_mask.checked(doc, ctx)
        terrain = sky_mask.terrain_row(sky)
        opts["mask_path"] = ctx.verify(terrain)
        observed.extend([sky, terrain])
    return base, rows, observed, layers, info, opts


def _write_views(base, rows, layers, info, opts, folder, ctx, *, limit, composite):
    from meteor_align import ha_image
    import tifffile

    def save(name, pixels):
        output = folder / (name + ".tif")
        tifffile.imwrite(output, pixels, photometric="rgb", compression="deflate", metadata=None)
        return str(output)

    ctx.progress("生成星云信号预览")
    if composite:
        rendered = ha_image.preview_views(base, layers, max_size=limit, **opts)
        emission = save("emission", rendered["emission"])
        rgb=rendered["composite"]
        # Restore the exact sampled transparency of an adopted panorama.
        with tifffile.TiffFile(base) as tif:
            page=tif.pages[0]
            if page.samplesperpixel==4:
                import numpy as np
                xs,ys=ha_image._grid(page.imagewidth,page.imagelength,limit)
                if page.is_memmappable and page.planarconfig==1:
                    raw=tifffile.memmap(base,mode="r",page=0)
                    alpha=raw[ys[:,None],xs,3]
                else:
                    from tiff_reader import TiffRaster
                    raster=TiffRaster(base)
                    alpha=np.empty((len(ys),len(xs)),dtype=raster.dtype)
                    height=max(1, (4<<20)//raster.width)
                    for top in range(0,raster.height,height):
                        bottom=min(raster.height,top+height)
                        i,j=np.searchsorted(ys,(top,bottom))
                        if j<=i:continue
                        band,_=raster.read((0,top,raster.width,bottom))
                        alpha[i:j]=band[(ys[i:j]-top)[:,None],xs,3]
                rgb=np.dstack((rgb,ha_image._quantize(alpha/np.iinfo(alpha.dtype).max,np.uint8)))
        result = save("composite",rgb)
    else:
        signal = ha_image.preview_composite(base, layers, max_size=limit, view="emission", **opts)
        emission, result = save("emission", signal), None

    for index, (row, layer) in enumerate(zip(rows, layers)):
        ctx.check()
        # Show the actual per-photo signal independently of the group strength.
        single = dict(opts, strength=1., separations=[opts["separations"][index]],
                      background_samples=[opts["background_samples"][index]])
        views = ha_image.preview_views(base, [layer], max_size=min(limit, 520), **single)
        info[row["id"]]["signal"] = save(f"signal-{index}", views["emission"])
    return emission, result


def _reserve(doc, ctx, full_size, failures):
    from meteor_align import ha_image

    ha_image.scratch_directory.set(ctx.job)
    base = doc["base"]
    if base:
        inputs = [base, *selected(doc, "ha")]
        if mask := mask_row(doc):
            inputs.append(mask)
        # Only TIFFs without a read-only memory map can create a decode spool.
        import tifffile
        decoded = 0
        output = 0
        for item in inputs:
            try:
                path = ctx.verify(item)
                with tifffile.TiffFile(path) as image:
                    page = image.pages[0]
                    if item is base and full_size:
                        output = page.nbytes
                    if (not page.is_memmappable or page.photometric == 0 or
                            page.extrasamples == (tifffile.EXTRASAMPLE.ASSOCALPHA,)):
                        decoded += page.nbytes
            except InterruptedError:
                raise
            except (OSError, ValueError) as exc:
                if item.get("role") != "ha":
                    raise
                failures[item["id"]] = Path(item["path"]).name + " · " + str(exc)
        ctx.space(24_000_000 + decoded + output)


def _snapshot(doc,rows):
    fields = ("id", "path", "stamp", "pairs", "ha_mode", "width", "height", "separation", "samples")
    adopted = [{key: row[key] for key in fields if key in row} for row in rows]
    settings = {key: doc[key] for key in ("strength", "protect", "region", "extract", "use_sky", "overlap")}
    settings.update(mask=mask_row(doc), mask_kind="custom" if doc.get("ha_mask") else "terrain")
    return adopted,settings


def preview(doc, api, ctx, models=None, force=None):
    failures = {}
    _reserve(doc, ctx, False, failures)
    base, rows, inputs, layers, info, opts = _prepare(doc, ctx, models, force, failures, feedback=True)
    # Preview files live beside the task request, outside the deliverable store.
    emission, result = _write_views(base, rows, layers, info, opts, ctx.job, ctx, limit=1000, composite=True)
    inputs_ha,settings=_snapshot(doc,rows)
    doc["_ha_preview"] = dict(path=result, emission=emission, failures=failures, info=info, draft_key=draft_key(doc),
                              inputs=inputs_ha,settings=settings)
    return inputs


def calculate(doc, api, ctx, models=None, force=None):
    from meteor_align import ha_image

    failures = {}
    _reserve(doc, ctx, True, failures)
    base, rows, inputs, layers, info, opts = _prepare(doc, ctx, models, force, failures)
    if failures:
        doc["_ha_partial"] = dict(info=info, failures=failures, draft_key=draft_key(doc))
        return inputs
    emission, _ = _write_views(base, rows, layers, info, opts, ctx.out, ctx, limit=1600, composite=False)
    ctx.progress("按底图尺寸融合 Hα")
    result = ctx.out / "ha.tif"
    ha_image.export_composite(base, layers, result, **opts)
    changed(doc, "ha")
    adopted,settings = _snapshot(doc,rows)
    doc["ha"] = dict(ctx.describe(result), emission=emission, info=info, inputs=adopted, settings=settings,
                     overlap=doc["overlap"], thumb=ctx.thumbnail(api, result), draft_key=draft_key(doc))
    doc["ha_draft_dirty"] = False
    return inputs


def import_mask(doc, ctx, path):
    import tifffile

    base = doc["base"]
    ctx.verify(base)
    source = Path(path).resolve(strict=True)
    if source.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("请选择同尺寸正向 8/16 位灰度 TIFF")
    row = ctx.describe(source)
    with tifffile.TiffFile(source) as image:
        page = image.pages[0]
        if (page.shape != (base["height"], base["width"]) or
                page.photometric not in (0, 1) or page.dtype.kind != "u" or
                row["bits"] not in (8, 16) or row["orientation"] != 1):
            raise ValueError("需要与当前底图尺寸一致的正向 8/16 位灰度 TIFF")
    doc["ha_mask"] = dict(row, target=base["stamp"])
    doc["use_sky"] = False
    changed(doc, "ha_draft")
    return [base, row]
