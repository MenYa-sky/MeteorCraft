"""Recover the axial ray omitted by Nona's inverse stereographic transform."""
from .i18n import tr
import ctypes
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from .detail_cache import read_window
from .hugin_geometry import tool


def _write_pixel(path, x, y, rgba):
    # LibTIFF updates just the affected strip and its directory, preserving Nona's
    # offsets, ICC profile, predictors, and Classic TIFF / BigTIFF representation.
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if page.is_tiled or page.shape[-1] != 4 or page.dtype != np.uint16 or page.planarconfig != 1:
            raise ValueError(tr("无法更新此 Nona 重投影图层的中心采样。"))
        strip, row = divmod(y, page.rowsperstrip)
        rows = min(page.rowsperstrip, page.imagelength - strip * page.rowsperstrip)
        buffer = np.empty((rows, page.imagewidth, 4), dtype=np.uint16)
    lib = ctypes.CDLL(str(Path(tool('nona')).with_name('tiff.dll')))
    lib.TIFFOpenW.argtypes = [ctypes.c_wchar_p, ctypes.c_char_p]
    lib.TIFFOpenW.restype = ctypes.c_void_p
    for function in (lib.TIFFReadEncodedStrip, lib.TIFFWriteEncodedStrip):
        function.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_ssize_t]
        function.restype = ctypes.c_ssize_t
    lib.TIFFFlush.argtypes = [ctypes.c_void_p]
    lib.TIFFClose.argtypes = [ctypes.c_void_p]
    lib.TIFFClose.restype = None
    handle = lib.TIFFOpenW(str(path), b'r+')
    if not handle:
        raise OSError(tr("无法打开临时重投影图层：{path}", path=path))
    try:
        args = (handle, strip, buffer.ctypes.data, buffer.nbytes)
        if lib.TIFFReadEncodedStrip(*args) != buffer.nbytes:
            raise OSError(tr("读取中心采样所在的 TIFF 条带失败。"))
        buffer[row, x] = rgba
        if lib.TIFFWriteEncodedStrip(*args) != buffer.nbytes or not lib.TIFFFlush(handle):
            raise OSError(tr("写入中心采样所在的 TIFF 条带失败。"))
    finally:
        lib.TIFFClose(handle)


def repair(native, layout, layers):
    from .desktop_stitch import _panorama_fields, _position

    content = layout.pto.read_bytes()
    line = next(row for row in content.splitlines() if row.startswith(b'p '))
    kind, width, height, hfov = _panorama_fields(line)
    if kind != 4 or width % 2 == 0 or height % 2 == 0:
        return
    cx, cy = width // 2, height // 2
    left, right, top, bottom = layout.crop
    if not (left <= cx < right and top <= cy < bottom):
        return

    def pixel(path, px, py):
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            x, y = px - _position(page, 'X'), py - _position(page, 'Y')
            if not (0 <= x < page.imagewidth and 0 <= y < page.imagelength):
                return None
        return x, y, read_window(path, (x, y, x+1, y+1))[0, 0].copy()

    missing = {}
    for path in layers:
        sample = pixel(path, cx, cy)
        if sample is not None and sample[2][3] == 0:
            index = int(path.stem.split('-')[-1])
            missing[index] = path, sample[0], sample[1]
    if not missing:
        return
    indices = list(missing)
    standard = native.transform(layout.pto, [(i, cx, cy) for i in indices], inverse=True)
    indices = [i for i, xy in zip(indices, standard)
               if not np.isfinite(xy).all() or np.all(xy == -1)]
    if not indices:
        return

    # Same optical axis and local angular pitch; only the 9x9 control chart
    # changes. Nona still applies the source lens, orientation, masks and color.
    focal = width / (4 * math.tan(math.radians(hfov) / 4))
    field = math.degrees(2 * math.atan(9 / (2 * focal)))
    control = re.sub(rb' (?:[fwhv][-+.\dEe]+|S\d+,\d+,\d+,\d+)(?= |$)', b'', line)
    control += f' f0 w9 h9 v{field:.12f} S0,9,0,9'.encode('ascii')
    plan = layout.pto.with_name('axis-control.pto')
    plan.write_bytes(content.replace(line, control, 1))
    mapped = native.transform(plan, [(i, 4, 4) for i in indices], inverse=True)
    with TemporaryDirectory(dir=native.folder, prefix='axis-') as temp:
        for i, xy in zip(indices, mapped):
            if not np.isfinite(xy).all() or np.any(xy < -.5):
                continue
            prefix = Path(temp) / 'sample-'
            native.run('axis-sample', 'nona', '-i', i, '-r', 'ldr', '-p', 'UINT16',
                       '-m', 'TIFF_m', '-z', 'NONE', '-o', prefix, plan)
            target = Path(temp) / f'sample-{i:04d}.tif'
            if target.is_file():
                sample = pixel(target, 4, 4)
                if sample is not None and sample[2][3]:
                    path, x, y = missing[i]
                    _write_pixel(path, x, y, sample[2])
