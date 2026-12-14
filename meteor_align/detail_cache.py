"""Bounded review pointers and read-only TIFF mapping; no copies of originals."""
from collections import OrderedDict
from pathlib import Path
import json,hashlib
import tifffile
import numpy as np
from .image_input import associated_alpha, normalize, validate_page
from .project import signature
from .storage import cache_file, save_cache_index

def read_pixels(path):
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        validate_page(page, allow_associated=True)
        if page.is_memmappable:
            try:
                pixels = tifffile.memmap(path, page=0, mode='r')
            except (ValueError, OSError):
                pixels = page.asarray()
        else:
            pixels = page.asarray()
        return normalize(pixels, associated=associated_alpha(page))


def read_window(path, box, *, channel=None):
    """Read an in-bounds pixel rectangle, optionally retaining one channel."""
    with tifffile.TiffFile(path) as image:
        return window_reader(path, image.pages[0], channel=channel, cache_bytes=0)(box)


def window_reader(path, page, *, channel=None, cache_bytes=32 * 1024**2):
    """Reuse decoded segments only while reading this open TIFF page."""
    height, width, channels = validate_page(page, allow_associated=True)
    if channel is not None and not 0 <= channel < channels:
        raise ValueError('来源颜色通道超出原图')
    associated = associated_alpha(page)
    tw, th = (page.tilewidth, page.tilelength) if page.is_tiled else (width, page.rowsperstrip)
    columns = (width + tw - 1) // tw
    handle = page.parent.filehandle
    cached = OrderedDict()
    # Decoding a tall strip can itself exceed the budget. Retain only that
    # segment in this case, and evict it before allocating the next one.
    segment_bytes = tw * th * channels * page.dtype.itemsize
    capacity = max(1, min(1024, cache_bytes // segment_bytes)) if cache_bytes else 0

    def decode(index):
        if index in cached:
            cached.move_to_end(index)
            return cached[index]
        offset, length = page.dataoffsets[index], page.databytecounts[index]
        if not offset or not length:
            return None
        if capacity and len(cached) == capacity:
            cached.popitem(last=False)
        handle.seek(offset)
        segment, _, _ = page.decode(handle.read(length), index, jpegtables=page.jpegtables)
        if capacity:
            cached[index] = segment
        return segment

    def samples(block):
        if channel is not None and (not associated or channel == 3):
            return normalize(block[..., channel])
        straight = normalize(block, associated=associated)
        return straight if channel is None else straight[..., channel]

    def read(box):
        left, top, right, bottom = box
        if not (0<=left<right<=width and 0<=top<bottom<=height):
            raise ValueError('局部像素范围超出原图')
        if page.is_memmappable:
            pixels = tifffile.memmap(path, mode='r')[top:bottom, left:right]
            return samples(pixels)
        shape = (bottom - top, right - left)
        if channel is None:
            shape += (channels,)
        output = np.zeros(shape, np.uint16)
        for row in range(top//th,(bottom-1)//th+1):
            for col in range(left//tw,(right-1)//tw+1):
                index=row*columns+col
                segment = decode(index)
                if segment is None:
                    continue
                x,y=col*tw,row*th
                x0,y0=max(left,x),max(top,y)
                x1,y1=min(right,x+tw),min(bottom,y+th)
                pixels = segment[0, y0-y:y1-y, x0-x:x1-x]
                output[y0-top:y1-top, x0-left:x1-left] = samples(pixels)
                del pixels, segment
        return output

    return read
