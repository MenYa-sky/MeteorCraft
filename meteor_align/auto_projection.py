"""Choose a native Hugin projection from the solved angular footprint."""
from .i18n import tr
from math import cos, isfinite, radians, sqrt
from numbers import Real


# Hugin output projection IDs (the PTO p-line, not source-lens i-line IDs).
HUGIN_PROJECTIONS = {
    'rectilinear': 0,
    'cylindrical': 1,
    'equirectangular': 2,
    'fisheye': 3,
    'stereographic': 4,
    'surround': 4,
    'mercator': 5,
    'vertical_mercator': 6,
    # Existing canvas uses the standard Pannini equations, Hugin f16.
    'panini': 16,
}


def _coverage(value, limit):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not isfinite(value) or not 0 <= value <= limit):
        raise ValueError(tr('已求解的全景覆盖角度无效。'))
    return float(value)


def select_projection(horizontal_deg, vertical_deg, *, full_sphere=False, override=None):
    """Select a projection for the footprint centered on the proposed view.

    Pass symmetric enclosing horizontal and vertical angles in degrees,
    before output cropping. An explicit Hugin-compatible key is retained;
    the caller must still verify that its projection covers every source.
    """
    horizontal = _coverage(horizontal_deg, 360)
    vertical = _coverage(vertical_deg, 180)
    x = radians(horizontal / 2)
    y = radians(vertical / 2)
    requested = 'auto' if override is None else override
    if not isinstance(requested, str) or (requested != 'auto' and requested not in HUGIN_PROJECTIONS):
        raise ValueError(tr('所选投影不支持原生 Hugin 单图输出。'))

    # On a centered longitude/latitude rectangle, the corner dot product
    # gives the off-axis angle when the footprint stays in the front half.
    # Favor geometry with no more than 2× edge magnification in the relevant
    # direction. This is a rendering preference, not a crop or hard FOV cap.
    corner_cos = cos(x) * cos(y)
    if requested != 'auto':
        projection, reason = requested, tr('使用手动指定的投影。')
    elif full_sphere:
        projection, reason = 'surround', tr('按已确认的 360° 构图使用天空居中的立体投影。')
    elif horizontal < 180 and corner_cos >= sqrt(.5):
        projection, reason = 'rectilinear', tr('覆盖集中在视轴附近，直线投影可保留直线并限制边缘拉伸。')
    elif horizontal > 1.5 * vertical and cos(y) >= sqrt(.5):
        projection, reason = 'cylindrical', tr('横向跨度较大、垂直覆盖有限，采用圆柱投影控制上下拉伸。')
    elif vertical > 1.5 * horizontal and horizontal < 180 and cos(x) >= .5:
        projection, reason = 'vertical_mercator', tr('纵向覆盖较长、两侧跨度有限，采用纵向墨卡托。')
    elif horizontal <= 180:
        projection, reason = 'stereographic', tr('横纵覆盖都较宽，采用立体投影保留局部形状。')
    else:
        projection, reason = 'equirectangular', tr('覆盖跨越前半球且垂直跨度较宽，采用等距柱状展开保留全部覆盖。')

    return dict(projection=projection, hugin_projection=HUGIN_PROJECTIONS[projection],
                requested=requested, reason=reason, horizontal_deg=horizontal, vertical_deg=vertical)

