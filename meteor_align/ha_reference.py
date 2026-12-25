"""Render the adopted composition once at the fixed native output resolution."""
from .i18n import tr
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import tifffile

from . import desktop_framing, desktop_stitch
from .project import signature
from .reuse_cache import fingerprint
from .stitch_meteor import check, geometry


def _native_size(record, composition, folder, chart, cancelled):
    _, local = desktop_framing.unpack(composition)
    if local:
        return tuple(local["native"])
    size = record.get("native_size")
    if isinstance(size, (list, tuple)) and len(size) == 2 and all(type(v) is int and v >= 2 for v in size):
        return tuple(size)
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        layout = desktop_stitch._export_layout(composition, work / "size.pto", chart["size"])
        return desktop_stitch._native_size(desktop_stitch._Native(work, cancelled), layout)


def _check_inputs(observed):
    if any(signature(row[0]) != row for row in observed):
        raise ValueError(tr("已采用的全景底图或参与拼接的原片已变化，请重新采用底图。"))


def _publish(staged, target):
    try:
        if os.name == "nt":
            staged.rename(target)
        else:
            os.link(staged, target)
    except FileExistsError:
        pass  # Another renderer published this same immutable composition.


def project_base(stitch_record, files_dir, cancelled=lambda: False, progress=lambda text: None):
    """Return a native 16-bit TIFF using only the adopted crop, pose and source files."""
    if not stitch_record or stitch_record.get("flavor") != "desktop_stitch":
        raise ValueError(tr("请先在全景底图页采用工程底图。"))
    check(cancelled)
    chart, pto, dependencies = geometry(stitch_record)
    observed = [stitch_record["image_signature"], *dependencies]
    _check_inputs(observed)
    composition = pto.read_bytes()
    # Native TIFFs can exceed the shared preview cache. Reuse them for this
    # open session without adding reproducible renders to the saved package.
    folder = Path(files_dir) / "ha-reference"
    if folder.resolve() != folder or not folder.parent.is_dir():
        raise ValueError(tr("无法访问工程的配套目录，不能生成原尺寸底图。"))
    folder.mkdir(exist_ok=True)
    size = _native_size(stitch_record, composition, folder, chart, cancelled)
    options = {"percent": 100, "format": "tiff", "bits": 16, "color": "source"}
    key = fingerprint(["ha-native-v1", observed, size, options])
    target = folder / (key + ".tif")
    if target.resolve() != target:
        raise ValueError(tr("工程底图文件路径不能经过链接。"))
    if target.is_file():
        with tifffile.TiffFile(target) as tif:
            page = tif.pages[0]
            if (page.imagewidth, page.imagelength) != size or page.bitspersample != 16:
                raise ValueError(tr("原尺寸底图的尺寸或位深已变化，请检查文件：{target}", target=target))
        return target

    progress(tr("生成已采用全景的原尺寸底图 · {v0} × {v1}", v0=size[0], v1=size[1]))
    paths = [Path(row[0]) for row in dependencies[1:]]
    with TemporaryDirectory(dir=folder, prefix="render-") as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        staged = Path(tmp) / "base.tif"
        desktop_stitch.render_export(paths, composition, size, options, work, staged, progress, cancelled)
        check(cancelled)
        _check_inputs(observed)
        _publish(staged, target)
    return target


def project_mask(stitch_record, base_path, cancelled=lambda: False):
    """Project the adopted sky matte onto exactly the same native grid as the Hα layers."""
    from . import target_sky
    from .ha_image import base_size

    check(cancelled)
    record = stitch_record or {}
    mask = record.get("_sky_mask")
    if not mask:
        raise ValueError(tr("当前工程底图没有匹配的天空遮罩。"))
    project = {"meteorcraft_ui": {"selected_reference": record, "target_sky_mask": mask}}
    matte = target_sky.load_mask(project, formal=True)
    _, pto, _ = geometry(record)
    path = Path(base_path)
    size = base_size(path)
    key = fingerprint(["ha-mask-v1", path.name, size, mask["digest"]])
    target = path.with_name("sky-" + key + ".tif")
    if target.resolve() != target:
        raise ValueError(tr("工程天空遮罩文件不能经过链接。"))
    if target.is_file():
        return target
    transform = target_sky.coordinates(pto.read_bytes(), size)
    w, h = size
    with TemporaryDirectory(dir=target.parent, prefix="mask-") as folder:
        staged = Path(folder) / "sky.tif"
        result = tifffile.memmap(staged, shape=(h, w), dtype="uint8", photometric="minisblack",
                                 bigtiff=w*h >= 2**32 - 2**25, metadata=None)
        try:
            for top in range(0, h, 128):
                check(cancelled)
                for left in range(0, w, 4096):
                    area = (slice(top, min(h, top+128)), slice(left, min(w, left+4096)))
                    result[area] = target_sky.sample_mask(matte, transform, area)
            result.flush()
        finally:
            result._mmap.close()
        check(cancelled)
        _publish(staged, target)
    return target
