"""Read-only TIFF input contract: normalize integer samples once, in memory."""
from .i18n import tr
import numpy as np
import tifffile

INPUT_VERSION = 'rgb-alpha-tiff-u8-u16-v2'


def validate_page(page, allow_alpha=True, *, allow_associated=True):
    shape = page.shape
    if page.dtype not in (np.dtype('uint8'), np.dtype('uint16')):
        raise ValueError(tr('输入格式不支持：需要 8 位或 16 位整数 TIFF'))
    if page.axes != 'YXS' or len(shape) != 3 or shape[-1] not in ((3, 4) if allow_alpha else (3,)) or int(page.photometric) != 2:
        raise ValueError(tr('输入格式不支持：需要 RGB TIFF') + (tr('（可带透明通道）') if allow_alpha else tr('，不能使用灰度或透明图')))
    orientation = page.tags.get(274)
    if orientation and int(orientation.value) != 1:
        raise ValueError(tr('输入朝向不支持：请先将照片保存为正常像素朝向，软件不会静默旋转坐标'))
    if shape[-1] == 4 and page.extrasamples != (tifffile.EXTRASAMPLE.UNASSALPHA,):
        if not associated_alpha(page):
            raise ValueError(tr('TIFF 第四通道须明确标记为直通或预乘 Alpha'))
        if not allow_associated:
            raise ValueError(tr('此步骤需要直通 Alpha 的 TIFF'))
    return shape


def associated_alpha(page):
    return page.extrasamples == (tifffile.EXTRASAMPLE.ASSOCALPHA,)


def unpremultiply(pixels):
    """Convert a writable native Gray+A or RGBA buffer in place."""
    if pixels.ndim != 3 or pixels.shape[-1] not in (2, 4):
        raise ValueError(tr('预乘 TIFF 需要灰度或 RGB 颜色通道和一个 Alpha 通道'))
    maximum = int(np.iinfo(pixels.dtype).max)
    rows = max(1, 262144 // pixels.shape[1])
    for top in range(0, len(pixels), rows):
        band = pixels[top:top + rows]
        color, alpha = band[..., :-1], band[..., -1]
        color[alpha == 0] = 0
        partial = (alpha > 0) & (alpha < maximum)
        if partial.any():
            a = alpha[partial, None].astype(np.uint32)
            straight = (color[partial].astype(np.uint32) * maximum + a // 2) // a
            color[partial] = np.minimum(straight, maximum)


def normalize(image, *, associated=False):
    """Return native uint16, converting associated colors to straight only once."""
    dtype = image.dtype.newbyteorder('=')
    if dtype == np.uint8:
        pixels = image.astype(np.uint16)
        pixels *= 257
    elif dtype == np.uint16:
        pixels = image.astype(np.uint16, copy=associated)
    else:
        raise ValueError(tr('输入格式不支持：需要 8 位或 16 位整数 TIFF'))
    if associated:
        unpremultiply(pixels)
    return pixels


def premultiplied_rgba(image):
    """Float RGB in native sample units and coverage in [0, 1] for spatial filtering."""
    result = image.astype(np.float32)
    result[..., 3] /= np.iinfo(image.dtype).max
    result[..., :3] *= result[..., 3:]
    return result


def read_image(path, allow_alpha=True):
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        validate_page(page, allow_alpha, allow_associated=True)
        return normalize(page.asarray(), associated=associated_alpha(page))
