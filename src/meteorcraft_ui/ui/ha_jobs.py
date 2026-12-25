"""Background work for the fixed-canvas Hα workspace."""

from meteor_align.i18n import tr
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PyQt5.QtCore import QObject, QRunnable, QThread, pyqtSignal
from ..application.ha import project_signature
from ..backend.ha_output import (_composition_options, _sampling_model, check_source, compose,
                                 export_layers, file_signature, resolve_base)


class HaJob(QThread):
    progress = pyqtSignal(str, int, int)
    provisional = pyqtSignal(object)

    def __init__(self, parent, operation, files_dir=None):
        super().__init__(parent)
        self.operation = operation
        self.scratch_dir = files_dir
        self.cancel = Event()
        self.result = None
        self.error = ""

    def report(self, message, done=0, total=0):
        self.progress.emit(message, done, total)

    def run(self):
        from meteor_align.ha_image import scratch_directory
        token = scratch_directory.set(self.scratch_dir if self.scratch_dir and self.scratch_dir.is_dir() else None)
        try:
            self.result = self.operation(self.cancel.is_set, self.report)
        except InterruptedError:
            self.cancel.set()
        except Exception as error:
            self.error = str(error) or type(error).__name__
        finally:
            scratch_directory.reset(token)


class _LiveResult(QObject):
    finished = pyqtSignal(object, object, str)


class LivePreview(QRunnable):
    """A replaceable render that leaves the active slider gesture interactive."""
    def __init__(self, operation, files_dir):
        super().__init__()
        self.operation = operation
        self.files_dir = files_dir
        self.cancel = Event()
        self.result = _LiveResult()

    def run(self):
        from meteor_align.ha_image import scratch_directory
        token = scratch_directory.set(self.files_dir if self.files_dir and self.files_dir.is_dir() else None)
        try:
            images = self.operation(self.cancel.is_set)
            self.result.finished.emit(self.cancel, images, "")
        except InterruptedError:
            self.result.finished.emit(self.cancel, None, "")
        except Exception as error:
            self.result.finished.emit(self.cancel, None, str(error) or type(error).__name__)
        finally:
            scratch_directory.reset(token)


def signatures_current(observed):
    return all(file_signature(path) == signature for path, signature in observed)


def register_layers(base_path, record, layers, cancelled, report, *, expected_base=None, settings=None, provisional=None):
    from meteor_align import ha_image, ha_registration

    signature = expected_base if expected_base is not None else file_signature(base_path)

    def check_base():
        if signature is None or file_signature(base_path) != signature:
            raise ValueError(tr("配准期间固定底图已变化，请重新选择底图后再处理。"))

    check_base()
    from meteor_align import ha_panorama
    panorama = ha_panorama.Panorama(record, cancelled) if record else None
    size = panorama.native if panorama else ha_image.base_size(base_path)
    target = None
    target_error = None
    updates = []
    for layer in layers:
        if cancelled():
            break
        check_base()
        source = layer["path"]
        report(tr("正在处理 {v0}（{v1}/{v2}）", v0=Path(source).name, v1=len(updates) + 1, v2=len(layers)), len(updates), len(layers))
        update = {"path": source, "model": None, "coverage": None, "metrics": None,
                  "output": None, "export_error": ""}
        try:
            check_source(layer)
            if layer["mode"] == "identity":
                if ha_image.ha_size(source) != size:
                    raise ValueError(tr("已配准素材的像素尺寸必须与固定底图完全一致。"))
                model, metrics = {"kind": "identity"}, {}
            elif panorama:
                model, metrics, seeds = ha_panorama.coarse(panorama, layer, layer.get("pairs") or None)
                if provisional is not None and settings is not None:
                    from meteor_align.ha_recipe import make_recipe, sampling
                    recipe = make_recipe(panorama, [{**layer, "model": model}], settings)
                    with sampling(recipe, cancelled) as sampler:
                        pixels = sampler.views()["composite"]
                    provisional((pixels, size, source))
                report(tr("正在从原片复核独立星点 · ") + Path(source).name, len(updates), len(layers))
                if model["kind"] != "local_warp":
                    try:
                        model, metrics = ha_panorama.refine(panorama, layer, model, seeds)
                    except ValueError:
                        if not layer.get("pairs"):
                            raise
                        model, metrics = ha_panorama.manual_fine(panorama, layer, model, layer["pairs"])
                panorama.renderer(size)  # Even manual correspondence needs a reproducible seam.
            else:
                if target is None and target_error is None:
                    try:
                        target = ha_registration.prepare_target(base_path, stitch_record=record, cancelled=cancelled)
                    except InterruptedError:
                        raise
                    except Exception as error:
                        target_error = str(error) or type(error).__name__
                if target_error:
                    raise ValueError(target_error)
                model, metrics = ha_registration.register(source, target, cancelled=cancelled, pairs=layer.get("pairs") or None)
            coverage = ha_image.coverage_info(base_path, source, None if layer["mode"] == "identity" else model,
                                              inverse_map=ha_registration.inverse_map, cancelled=cancelled, canvas_size=size)
            if not coverage.get("ratio"):
                raise ValueError(tr("配准结果在底图内没有有效覆盖。"))
            coverage.update(center=list(coverage["center"]), bbox=list(coverage["bbox"]))
            check_source(layer)
            update.update(model=model, metrics=metrics, coverage=coverage, status="ready", error="")
        except InterruptedError:
            break
        except Exception as error:
            if cancelled():
                break
            update.update(status="failed", error=str(error) or type(error).__name__)
        check_base()
        updates.append(update)
    check_base()
    return size, updates


def raw_preview(layer, cancelled):
    from meteor_align import ha_image

    check_source(layer)
    with ha_image._open(layer["path"], "ha") as (pixels, page):
        if cancelled():
            raise InterruptedError()
        if pixels.ndim == 3 and pixels.shape[2] >= 3:
            image = ha_image._display(pixels[..., :3], page)
        else:
            gray = ha_image._channel(pixels)
            image = (gray >> 8).astype(np.uint8) if gray.dtype.itemsize == 2 else gray.copy()
        alpha = ha_image._alpha(pixels)
        if alpha is not None:
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=2)
            opacity = (alpha >> 8).astype(np.uint8) if alpha.dtype.itemsize == 2 else alpha
            image = np.dstack((image, opacity))
    check_source(layer)
    return image


def manual_images(base_path, layer, cancelled):
    from meteor_align import ha_image

    check_source(layer)
    source = ha_image.read_ha(layer["path"])
    height, width = source.shape
    scale = min(1, 2000 / max(width, height))
    if scale < 1:
        source = cv2.resize(source, (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA)
    source = _display_ha(source)
    target = ha_image.preview_composite(base_path, [], max_size=2000, cancelled=cancelled)
    return base_path, source, (width, height), target, ha_image.base_size(base_path)


def _display_ha(signal):
    low, high = np.percentile(signal, (10, 99.99))
    scaled = np.clip((signal.astype(np.float32) - low) / max(1, high - low), 0, 1)
    return np.rint(scaled * 255).astype(np.uint8)


def manual_region(base_path, layer, kind, center, cancelled):
    from meteor_align import ha_image

    if kind == "ha":
        check_source(layer)
    path = base_path if kind == "base" else layer["path"]
    if cancelled():
        raise InterruptedError()
    with ha_image._open(path, kind) as (pixels, page):
        height, width = pixels.shape[:2]
        crop_w, crop_h = min(192, width), min(192, height)
        x, y = center
        left = min(max(0, round(x - (crop_w - 1) / 2)), width - crop_w)
        top = min(max(0, round(y - (crop_h - 1) / 2)), height - crop_h)
        right, bottom = left + crop_w, top + crop_h
        crop = pixels[top:bottom, left:right]
        if kind == "base":
            image = ha_image._display(crop[..., :3], page)
        else:
            signal = ha_image._channel(crop)
            alpha = ha_image._alpha(crop)
            image = _display_ha(signal if alpha is None else np.where(alpha > 0, signal, 0))
    if cancelled():
        raise InterruptedError()
    return image, (left, top, right, bottom)


def adopt_effect(base_path, layers, settings, record, binding, files_dir, draft, cancelled):
    from uuid import uuid4
    from meteor_align import ha_image
    from meteor_align.project import signature

    folder = Path(files_dir) / "ha-adopted"
    if folder.resolve() != folder:
        raise ValueError(tr("工程 Hα 目录不可用。"))
    folder.mkdir(exist_ok=True)
    for layer in layers:
        check_source(layer)
    if record:
        from meteor_align.ha_panorama import Panorama
        from meteor_align.ha_recipe import make_recipe, sampling
        from PIL import Image
        ref = Panorama(record, cancelled, files_dir)
        ref.renderer(ref.native)
        effect = make_recipe(ref, layers, settings)
        preview = folder / (uuid4().hex + ".png")
        owner = preview.with_suffix(".npz")
        try:
            if not record.get("preview_ownership"):
                owner.write_bytes(ref.seams.serialize(ref.composition, ref.path.read_bytes()))
                effect["panorama"]["preview_ownership"] = signature(owner)
            effect.update(reference=binding, draft=draft)
            with sampling(effect, cancelled) as sampler:
                Image.fromarray(sampler.views()["composite"]).save(preview)
            effect["preview"] = signature(preview)
            return effect
        except Exception:
            owner.unlink(missing_ok=True)
            preview.unlink(missing_ok=True)
            raise
    pairs, options = _composition_options(base_path, layers, settings, record, cancelled)
    size = ha_image.base_size(base_path)
    pitch, offset = 1., (0., 0.)
    plane = folder / (uuid4().hex + ".tif")
    ha_image.export_composite(base_path, pairs, plane, gain_only=True, **options)
    from PIL import Image
    from meteor_align.ha_adoption import base_preview
    preview = plane.with_suffix(".png")
    try:
        effect = dict(plane=signature(plane), reference=binding, size=list(size),
                      grid=[float(pitch), list(map(float, offset))], draft=draft)
        display_record = {**binding, "image": binding["image_signature"][0]}
        pixels = base_preview(display_record, effect, cancelled)
        if cancelled():
            raise InterruptedError()
        Image.fromarray(pixels).save(preview)
        effect["preview"] = signature(preview)
    except Exception:
        plane.unlink(missing_ok=True)
        preview.unlink(missing_ok=True)
        raise
    return effect


def render_preview(base_path, layers, settings, cancelled, *, record=None, small_only=False, want_detail=False):
    from meteor_align import ha_image

    # The adopted panorama and its native TIFF are separate files.
    base_inputs = {str(base_path): file_signature(base_path)}
    if record:
        geometry = record.get("stitch_geometry") or {}
        for path, bytes_, mtime in (record["image_signature"], geometry["pto"], *geometry["sources"]):
            base_inputs[path] = [bytes_, mtime]
    if not signatures_current(base_inputs.items()):
        raise ValueError(tr("固定底图已变化，请重新选择。"))
    size = ha_image.base_size(base_path)
    if small_only and size[0] * size[1] > 8_000_000:
        return ()

    layer_inputs = {layer["path"]: file_signature(layer["path"]) for layer in layers}
    active = [layer for layer in layers if layer_inputs[layer["path"]] == layer["signature"]]
    if record:
        from meteor_align.ha_panorama import Panorama
        from meteor_align.ha_recipe import dependencies, make_recipe, sampling
        from meteor_align.ha_adoption import base_preview
        ref = Panorama(record, cancelled)
        if active:
            recipe = make_recipe(ref, active, settings)
            with sampling(recipe, cancelled) as sampler:
                images = sampler.views()
            layer_inputs.update({p: [n, t] for p,n,t in dependencies(recipe)})
        else:
            images = {"base": base_preview(record, None, cancelled)}
        size = ref.native
    elif active:
        from meteor_align.sky_segment import MODEL
        layer_inputs[str(MODEL)] = file_signature(MODEL)
        pairs, options = _composition_options(base_path, active, settings, record, cancelled)
        mask = options["mask_path"]
        if mask and str(mask) not in layer_inputs:
            layer_inputs[str(mask)] = file_signature(mask)
        images = ha_image.preview_views(base_path, pairs, max_size=1600, **options)
    else:
        images = {"base": ha_image.preview_composite(base_path, [], max_size=1600, cancelled=cancelled, view="base")}
    if not signatures_current(base_inputs.items()) or not signatures_current(layer_inputs.items()):
        raise ValueError(tr("生成预览期间有文件发生变化，请更新预览。"))
    result = images, size, tuple(base_inputs.items()), tuple({**layer_inputs, **base_inputs}.items())
    if record and want_detail and active:
        from meteor_align.ha_panorama import DetailSource
        return (*result, DetailSource(ref, recipe))
    return result


def blink_images(base_path, layer, center, cancelled, *, record=None):
    from meteor_align import ha_image, ha_registration

    check_source(layer)
    from meteor_align.ha_panorama import Panorama
    panorama = Panorama(record, cancelled) if record else None
    return ha_image.preview_blink(base_path, layer["path"], _sampling_model(layer), center=center,
                                  inverse_map=ha_registration.inverse_map, cancelled=cancelled, panorama=panorama)


def native_size(record, cancelled):
    from meteor_align.ha_panorama import Panorama
    return Panorama(record, cancelled).native
