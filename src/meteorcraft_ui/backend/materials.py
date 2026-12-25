"""Read-only material inspection for the frontend."""

from meteor_align.i18n import tr
from collections.abc import Callable, Iterable
from pathlib import Path
from struct import error as StructError

import cv2
import numpy as np
import tifffile

Progress = Callable[[int, int, str], None]
Cancelled = Callable[[], bool]
_TIFF_SUFFIXES = {".tif", ".tiff"}
_PREVIEW_LIMIT = 1600


def scan_materials(
    paths: Iterable[str | Path],
    validate_page: Callable,
    progress: Progress | None,
    cancelled: Cancelled | None,
    *, allow_ha=False,
) -> dict:
    """Validate TIFF directories without decoding pixel data."""
    files = list(paths)
    items = []
    issues = []
    if progress is not None:
        progress(0, len(files), tr("正在检查 TIFF 文件"))
    for index, path in enumerate(files, 1):
        if cancelled is not None and cancelled():
            return {"items": [], "issues": issues, "cancelled": True}
        try:
            items.append(_inspect_tiff(Path(path), validate_page, allow_ha))
        except (tifffile.TiffFileError, StructError, IndexError):
            issues.append({"path": str(path), "reason": tr("无法读取 TIFF 文件头或图像目录。")})
        except (OSError, ValueError, OverflowError) as error:
            issues.append({"path": str(path), "reason": str(error)})
        if progress is not None:
            progress(index, len(files), Path(path).name)

    was_cancelled = cancelled is not None and cancelled()
    return {"items": [] if was_cancelled else items, "issues": issues, "cancelled": was_cancelled}


def _single_page(image: tifffile.TiffFile, validate_page: Callable, allow_ha=False) -> tuple[tifffile.TiffPage, int, int]:
    if len(image.pages) != 1:
        raise ValueError(tr("TIFF 须恰好包含一个主图像页面，请选择单张照片。"))
    page = image.pages[0]
    if allow_ha:
        from meteor_align.ha_image import _validate
        _validate(page, 'ha')
        return page, page.imagewidth, page.imagelength
    height, width, _ = validate_page(page)
    if page.axes != "YXS" or height < 1 or width < 1:
        raise ValueError(tr("TIFF 的像素尺寸或 RGB 通道排列不受支持。"))
    if page.bitspersample not in (8, 16):
        raise ValueError(tr("请选择 8 位或 16 位 RGB TIFF。"))
    return page, width, height


def _inspect_tiff(path: Path, validate_page: Callable, allow_ha=False) -> dict:
    if path.suffix.lower() not in _TIFF_SUFFIXES:
        raise ValueError(tr("请选择 .tif 或 .tiff 格式的照片。"))
    path = path.resolve(strict=True)
    with tifffile.TiffFile(path) as image:
        page, width, height = _single_page(image, validate_page, allow_ha)
        offsets = page.dataoffsets
        counts = page.databytecounts
        size = image.filehandle.size
        if not offsets or len(offsets) != len(counts) or any(
            offset < 0 or count < 0 or offset + count > size or (offset == 0 and count > 0)
            for offset, count in zip(offsets, counts)
        ):
            raise ValueError(tr("TIFF 像素数据的目录范围无效或文件已截断。"))
        return {
            "path": str(path), "width": width, "height": height, "bit_depth": page.bitspersample,
        }


def read_material_preview(
    path: str | Path, display_rgb: Callable, validate_page: Callable, *, allow_ha=False,
) -> np.ndarray:
    """Decode the validated TIFF page and bound both dimensions of the preview."""
    from meteor_align.display_color import display_pixels
    from meteor_align.image_input import associated_alpha, normalize

    with tifffile.TiffFile(path) as image:
        page, width, height = _single_page(image, validate_page, allow_ha)
        pixels = normalize(page.asarray(), associated=associated_alpha(page))
        icc = page.tags[34675].value if 34675 in page.tags else None
        grayscale = int(page.photometric) in (0, 1)
        white_is_zero = int(page.photometric) == 0
        has_alpha = bool(page.extrasamples)
    colors = pixels[..., :-1] if has_alpha else pixels
    alpha = pixels[..., -1].astype(np.float32) / 65535 if has_alpha else None
    if grayscale:
        colors = colors.reshape(height, width)
        if white_is_zero:
            colors = 65535 - colors
    if max(width, height) > _PREVIEW_LIMIT:
        scale = _PREVIEW_LIMIT / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if alpha is None:
            colors = cv2.resize(colors, size, interpolation=cv2.INTER_AREA)
        else:
            reduced = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)

            def resize_color(channel):
                signal = cv2.resize(channel * alpha, size, interpolation=cv2.INTER_AREA)
                np.divide(signal, reduced, out=signal, where=reduced > 0)
                return np.rint(signal).clip(0, 65535).astype(np.uint16)

            colors = resize_color(colors) if grayscale else np.stack(
                [resize_color(colors[..., i]) for i in range(3)], axis=-1)
            alpha = reduced
    if grayscale:
        rgb = cv2.cvtColor((colors >> 8).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif icc:
        rgb = display_pixels(colors, False, icc)
    else:
        if alpha is not None:
            colors = np.where(alpha[..., None] > 0, colors, 0)
        rgb = display_rgb(colors.astype(np.float32))
    if alpha is not None:
        y, x = np.ogrid[:alpha.shape[0], :alpha.shape[1]]
        checker = np.where((x // 16 + y // 16) % 2, 19, 9)
        rgb = np.rint(rgb * alpha[..., None] + (checker * (1 - alpha))[..., None]).astype(np.uint8)
    return rgb
