"""Register against the signed native panorama, project only the finished model to the UI."""
from pathlib import Path
import numpy as np


def reference(doc, ctx):
    from meteor_align import ha_panorama, preview_seams
    import panorama_source
    ref = ha_panorama.Panorama(ctx.stitch_record(doc), ctx.cancelled, ctx.job)
    if ref.seams is None:
        # Native .mcs geometry already embeds the signed ownership plane.
        state = panorama_source.open_pano(doc, ctx)
        if state.model is None and state.data == ref.composition:
            ref.seams=getattr(state,"seams",None)
        if state.model is not None and state.data == ref.composition:
            seams = preview_seams.PreviewSeams(ref.paths)
            seams.owners = state.model["mc"]
            seams.bind(ref.composition)
            ref.seams = seams
    ref.renderer(ref.native)
    return ref


def _fine_residual(predict, a, b, size):
    """Training-only fallback for spatially varying residuals on a spherical stitch."""
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree
    tree = cKDTree(a)
    spacing = float(np.median(tree.query(a, k=2)[0][:, 1]))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("独立星点间距无效")
    # Scale to the local sampling density. Keep a small positive penalty
    # (one tenth of the median spacing, squared) and taper beyond measured stars.
    field = RBFInterpolator(a/spacing, b-predict(a), smoothing=0.01)
    radius = min(3*spacing, min(size)*.16)

    def corrected(points):
        weight = np.clip(2-tree.query(points)[0]/radius, 0., 1.)
        return predict(points)+field(points/spacing)*(weight*weight*(3-2*weight))[:, None]

    return corrected


def register(ref, row, canvas, ctx, notify=None):
    from meteor_align import ha_panorama, ha_local_warp, ha_registration
    from ha_registration import _vectors_from_mapping
    from unittest.mock import patch
    pitch, offset = ref.map_grid(canvas)
    pairs = [dict(source=p["source"], target=(np.asarray(p["target"])*pitch+offset).tolist())
             for p in row.get("pairs", [])]
    layer = dict(row, pairs=pairs)
    checks = {}
    fit = ha_local_warp.fit_local_warp

    def measured(*args, **kwargs):
        n, held = len(args[3]), len(args[5])
        try:
            result, stats = fit(*args, **kwargs)
        except ha_local_warp.InsufficientCoverage as exc:
            raise ValueError(f"{exc} 训练星 {n} 颗，独立核验星 {held} 颗，请检查共同天区或手工配对。") from exc
        except ValueError:
            if not kwargs.get("spherical_retry") or not 128 <= n <= 1024:
                raise
            # Reuse the exact same preassigned check stars, mesh validity tests
            # and forward + inverse native-pixel limit. The engine is worker-local.
            ctx.check()
            ctx.progress("复核球面局部残差 · "+Path(row["path"]).name)
            with patch.object(ha_local_warp,"_smooth_residual",_fine_residual):
                result, stats = fit(*args, **kwargs)
        checks[id(result)] = (result, args[5], args[6])
        return result, stats

    with patch.object(ha_local_warp, "fit_local_warp", measured):
        model, metrics, seeds = ha_panorama.coarse(ref, layer, pairs or None)
        method = "manual"
        if model["kind"] != "local_warp":
            if notify:
                notify(dict(kind="output_grid",native=model,grid=[float(pitch),offset.tolist()]))
                ctx.check()
            ctx.progress("从拼接原片复核独立星点")
            try:
                model, metrics = ha_panorama.refine(ref, layer, model, seeds)
                method = "native"
            except ValueError:
                if not pairs:
                    raise
                model, metrics = ha_panorama.manual_fine(ref, layer, model, pairs)
    ref.check()
    if id(model) in checks:
        _, a, b = checks[id(model)]
        metrics["vectors"] = _vectors_from_mapping(ha_registration, model, a, b)
    metrics["validation"] = method
    if pitch != 1 or np.any(offset):
        model = dict(kind="output_grid", native=model, grid=[float(pitch), offset.tolist()])
    return model, metrics


def adopted_recipe(doc, ctx, mask, dependencies):
    """Recover 1.3.1's native model and preview-based weights from an adopted fit."""
    from meteor_align import ha_recipe
    base, ha = doc["base"], doc["ha"]
    rows, settings = ha.get("inputs"), ha.get("settings")
    if base.get("origin") != "pano" or not rows or not settings:
        return None
    if any(ha["info"][row["id"]].get("validation") not in ("native", "manual") for row in rows):
        return None
    ref = reference(doc, ctx)
    if mask and (mask["width"], mask["height"]) != tuple(ref.native):
        # Preview-sized user masks require the existing output-grid resampler.
        return None
    pitch, offset = ref.map_grid((base["width"], base["height"]))
    layers = []
    for row in rows:
        ctx.verify(row)
        model = ha["info"][row["id"]]["model"]
        if pitch != 1 or np.any(offset):
            if model.get("kind") != "output_grid":
                return None
            scale, bias = model["grid"]
            if abs(scale-pitch) > 1e-12 or not np.allclose(bias, offset, rtol=0, atol=1e-9):
                raise ValueError("Hα 配准与当前构图不一致，请重新配准")
            model = model["native"]
        samples = np.asarray(row.get("samples", [])).reshape(-1, 2)*pitch + offset
        layers.append(dict(path=row["path"], signature=row["stamp"][1:], model=model,
                           separation=row["separation"], background_samples=samples.tolist()))
    region = settings.get("region")
    if region:
        region = ((np.asarray(region)-.5)*pitch + np.tile(offset, 2)+.5).tolist()
    effect = ha_recipe.make_recipe(ref, layers, dict(
        strength=settings["strength"], protection=settings["protect"], overlap=settings["overlap"],
        region=region, mask_path=str(ctx.verify(mask)) if mask else None, project_mask=False,
        suppress_background=settings["extract"]))
    for signed in ha_recipe.dependencies(effect):
        item = dict(path=signed[0], stamp=signed)
        ctx.verify(item)
        dependencies.append(item)
    return effect
