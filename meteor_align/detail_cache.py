"""Bounded review pointers and read-only TIFF mapping; no copies of originals."""
from .i18n import tr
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
    left,top,right,bottom=box
    with tifffile.TiffFile(path) as image:
        page=image.pages[0]
        height,width,channels=validate_page(page, allow_associated=True)
        if not (0<=left<right<=width and 0<=top<bottom<=height):
            raise ValueError(tr('局部像素范围超出原图'))
        if channel is not None and not 0 <= channel < channels:
            raise ValueError(tr('来源颜色通道超出原图'))
        associated = associated_alpha(page)
        def samples(block):
            if channel is not None and (not associated or channel == 3):
                return normalize(block[..., channel])
            straight = normalize(block, associated=associated)
            return straight if channel is None else straight[..., channel]

        if page.is_memmappable:
            pixels = tifffile.memmap(path, mode='r')[top:bottom, left:right]
            return samples(pixels)
        tw,th=(page.tilewidth,page.tilelength) if page.is_tiled else (width,page.rowsperstrip)
        columns=(width+tw-1)//tw
        shape = (bottom - top, right - left)
        if channel is None:
            shape += (channels,)
        output = np.zeros(shape, np.uint16)
        for row in range(top//th,(bottom-1)//th+1):
            for col in range(left//tw,(right-1)//tw+1):
                index=row*columns+col
                offset,length=page.dataoffsets[index],page.databytecounts[index]
                if not offset or not length:
                    continue
                image.filehandle.seek(offset)
                segment,_,_=page.decode(image.filehandle.read(length),index,jpegtables=page.jpegtables)
                x,y=col*tw,row*th
                x0,y0=max(left,x),max(top,y)
                x1,y1=min(right,x+tw),min(bottom,y+th)
                pixels = segment[0, y0-y:y1-y, x0-x:x1-x]
                output[y0-top:y1-top, x0-left:x1-left] = samples(pixels)
        return output
