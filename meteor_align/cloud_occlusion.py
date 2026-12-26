"""Cloud transmission for meteors on the fused, cropped panorama (before adding trails).

Stellar support is measured in sky coordinates. All colour and edge estimates
stay on the adopted image grid. Neither source-frame weather nor H-alpha
emission is fed back into this estimate.
"""
from .i18n import tr
import math

import cv2 as cv
import numpy as np

from .stitch_stars import check


def _blur(a, sigma):
    return cv.GaussianBlur(a, (0, 0), sigma)


def _ramp(x):
    t = np.clip(x, 0, 1)
    return t*t*(3-2*t)


def _guided(x, guide, radius):
    mean = _blur(guide, radius)
    var = _blur(guide**2, radius) - mean**2
    mu = _blur(x, radius)
    slope = (_blur(x*guide, radius) - mu*mean) / (var + 9.)
    return _blur(slope, radius)*guide + _blur(mu-slope*mean, radius)


def _density_factor(shape, chart):
    """Inverse solid angle per pixel, up to a constant absorbed by normalization."""
    if chart is None:
        return 1.
    y, x = np.indices(shape, dtype=np.float32)
    u, v = [((p+.5)*(s/n)-.5-o)/chart["scale"] for p, s, n, o in
            zip((x, y), chart["size"], shape[::-1], chart["center"])]
    if "axes" in chart:
        # Match stitch_meteor.chart_rays, including a rotated local crop.
        axes = np.asarray(chart["axes"], dtype=np.float32)
        u, v = u*axes[0, 0]+v*axes[1, 0], u*axes[0, 1]+v*axes[1, 1]
    kind = chart["kind"]
    if kind == 0:
        return (1+u*u+v*v)**1.5
    if kind == 1:
        return (1+v*v)**1.5
    if kind == 2:
        return 1/np.maximum(.02, np.cos(v))
    if kind == 4:
        return (1+u*u+v*v)**2
    if kind in (5, 6):
        return np.cosh(np.clip(v if kind == 5 else u, -10., 10.))**2
    raise ValueError(tr("云层遮挡不支持此投影。"))


def _features(pixels, radial, cancelled, *, periodic=False):
    """Suppress stellar cores in the colour guide, count compact peaks separately."""
    h, w = pixels.shape[:2]
    small = max(w, h) <= 2100
    # A complete revolution in a preview has very few pixels per degree.
    # Keep single-pixel support there and use prominent, isolated peaks so
    # that the star-density gradient at the Galactic core does not look cloudy.
    if small and periodic:
        step, sigma, ring_radii = 1, .35, (2, 3)
        levels = ((6., 6.), (13.5, 10.), (27., 15.))
    elif small:
        step, sigma, ring_radii = 2, .4, (1, 2)
        levels = ((3., 3.), (6.75, 5.), (13.5, 7.5))
    else:
        step, sigma, ring_radii = 8, 1.35, (4, 6)
        levels = ((4., 4.8), (9., 8.), (18., 12.))
    size = (w//step, h//step)

    def shrink(a):
        return cv.resize(a, size, interpolation=cv.INTER_AREA) if step != 1 else a

    if radial:
        rgb = np.stack([shrink(cv.medianBlur(np.uint8(pixels[:, :, i]/257.), 3 if small else 5))
                        for i in range(3)], axis=-1).astype(np.float32)
    else:
        rgb = _blur(cv.medianBlur(shrink(pixels)[:, :, :3].astype(np.float32)/257, 3), 1.5)
    check(cancelled)
    gray = cv.cvtColor(pixels, cv.COLOR_RGB2GRAY).astype(np.float32)/257
    # On the desktop fusion preview a stellar core can be a single pixel.
    # A native-resolution PSF here would erase faint stars behind thin cloud.
    star = _blur(gray, sigma)
    contrast = star - _blur(gray, 2.1 if small else 4.8)
    noise = _blur(shrink(np.minimum(abs(contrast), 2)), 6)*1.25
    kernel = 3 if small else 7
    peaks = contrast * (cv.dilate(contrast, np.ones((kernel, kernel), np.uint8)) == contrast)
    # Require a falloff on at least seven rays to reject wires and extended edges.
    ys, xs = np.where(peaks > levels[0][0])
    k, r = ring_radii
    ring = np.stack([star[(ys+dy).clip(0, h-1), (xs+dx).clip(0, w-1)]
                     for dx, dy in ((r,0), (k,k), (0,r), (-k,k), (-r,0), (-k,-k), (0,-r), (k,-k))])
    reject = star[ys, xs]-np.partition(ring, -2, axis=0)[-2] < .57*peaks[ys, xs]
    peaks[ys[reject], xs[reject]] = 0.
    check(cancelled)

    def hits(level, multiple):
        threshold = cv.resize(np.maximum(level, noise*multiple), (w, h))
        return shrink(np.float32(peaks > threshold))*1e4

    return rgb, *(hits(*level) for level in levels)


def _open_horizon(rgb, low, mid, high, sky):
    """Large cloud banks on an open Mercator horizon need a wider reference."""
    support = np.float32(sky > .95)
    band = support > 0
    count = low*.49 + mid*.65 + high*.36

    def density(sigma):
        return _blur(count*support, sigma)/np.maximum(.61, _blur(support, sigma))

    coarse = density(9)
    median = float(np.median(coarse[band]))
    if median <= 0:
        return np.ones_like(sky), np.ones_like(sky)
    real = support*_ramp((coarse/median-.19)/.55)

    def large(x):
        q = cv.resize(x, None, fx=.25, fy=.25, interpolation=cv.INTER_AREA)
        return cv.resize(_blur(q, 10.5), x.shape[::-1])

    weight = np.maximum(large(real), .00001)

    def reference(x):
        return large(x*real)/weight

    stars = (.68*density(4.1)+.32*coarse)/reference(coarse).clip(.70*median, 1.7*median)
    opened = cv.morphologyEx(rgb, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11,11)))
    red, green, blue = np.minimum(rgb, _blur(opened, 1.7)+2.).transpose(2, 0, 1)
    luma, tint = red*.29+green*.57+blue*.14, red-blue
    base = reference(luma)
    bright = (luma-base)/np.maximum(15, .23*base)
    warm = (tint-reference(tint))/np.maximum(12, .17*base)
    loss = _ramp((bright*.55+warm*.45-.15)/1.10)*_ramp((1.1-stars)/.68)
    transmit = _ramp((stars-.125*loss-.121)/.62)
    t = np.clip((_guided(transmit, luma+.3*tint, 3.1)-.070)/.847, 0, 1)

    # Only recover isolated stellar haloes if the surrounding field is clear.
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (23,23))
    isolated = cv.dilate(np.float32((rgb-opened).max(axis=-1) > 35), disk)
    safe = _ramp((_blur(np.float32(t > .93), 15)-.48)/.23)
    t += _blur(isolated*safe, 2.1)*(cv.morphologyEx(t, cv.MORPH_CLOSE, disk)-t)
    t = np.clip(t, 0, 1)

    # Reject isolated islands with no continuous star field.
    _, labels, props, _ = cv.connectedComponentsWithStats(np.uint8((t > .06) & band))
    valid = props[:, cv.CC_STAT_AREA] > max(32, .001*band.sum())
    valid[0] = False
    t *= cv.dilate(np.float32(valid[labels]), np.ones((9,9), np.uint8))
    coherent = _blur(np.float32((t > .30) & band), 4)
    n, labels = cv.connectedComponents(np.uint8((t > .12) & band))
    cores = np.bincount(labels.ravel(), weights=(coherent > .62).ravel(), minlength=n)
    allowed = cores >= max(18, band.sum()*.00009)
    allowed[0] = False
    t *= _blur(cv.dilate(np.float32(allowed[labels]), np.ones((11,11), np.uint8)), 1.6)
    return t, stars


def _estimate(rgb, low, mid, high, sky, factor, mercator, cancelled):
    support = np.float32(sky > .98)
    inner = cv.erode(support, np.ones((3,3), np.uint8))
    if not inner.any():
        return np.ones_like(sky)

    def avg(x, w, s):
        return _blur(x*w, s)/_blur(w, s).clip(.00001)

    def ref(x, w, s):
        return np.where(_blur(w, s) > .001, avg(x, w, s), x)

    counts = (low*.53+mid*.38+high*.09)*factor
    broad = avg(counts, inner, 6)
    population = np.median(broad[inner > 0])
    if population < 1.:
        # With no useful stellar reference, keep the existing terrain mask.
        return np.ones_like(sky)
    local = avg(counts, inner, 2.35)*.78 + broad*.22
    weight = (.22+.78*_ramp((broad/population-.22)/.66))*inner
    normal = avg(broad, weight, 14).clip(population*.52, population*2.)
    enough = _ramp((_blur(inner, 5)-.025)/.43)
    drop = _ramp((.97-local/normal)/.83)*enough
    check(cancelled)

    red, green, blue = _blur(cv.medianBlur(rgb, 3), .59).transpose(2, 0, 1)
    bright = (red+2*green+blue)*.25
    yellow = green-blue
    warmth = (red+green)*.5-blue

    def anomaly(x):
        return .68*(x-ref(x, weight, 7))+.32*(x-ref(x, weight, 16))

    d = anomaly(bright)
    hue = anomaly(warmth)
    trusted = inner*_ramp((local/normal-.56)/.45)
    wide = _blur(trusted, 14)
    excess = yellow-ref(yellow, trusted, 14)
    veil = _ramp((d+.60*hue-6.)/12.)*_ramp((.52*excess+.48*hue-4.3)/4.8)
    coherence = _ramp((avg(veil, inner, 1.65)-.06)/.31)
    confidence = _ramp((wide-.045)/.21)*_ramp((enough-.18)/.64)
    thin = veil*_ramp((1.08-local/normal)/.37)*confidence*coherence
    loss = np.maximum(.50*thin, .24*_ramp((excess-6)/5)*_ramp((drop-.26)/.38)*confidence)
    soft = np.clip(_guided(loss, bright+.5*warmth, 1.1), 0, 1)
    check(cancelled)
    if mercator:
        bank, stars = _open_horizon(rgb, low, mid, high, sky)
        return np.clip(bank*(1-soft*_ramp((.94-stars)/.40)), 0, 1)

    # Suppress colour-only responses in the Milky Way and near the horizon.
    change = anomaly(yellow)
    cloud = _ramp((d+.8*change+.55*hue-4.)/23)*_ramp((change+.42*hue-1.2)/9.)
    contrast = _ramp((d+.45*hue-6.)/31.)
    t = 1.-cloud*(.085+.915*_ramp(drop/.74))*(.48+.52*contrast)
    trust = _ramp((_blur(inner, 6)-.08)/.60)*(.18+.82*_ramp((normal/population-.51)/.36))
    dark = _ramp((-d-5)/25.)*_ramp((drop-.55)/.4)
    t = (1.-(1.-t)*trust)*(1.-dark*.35*trust)
    haze = _ramp((excess-2.5)/11.)*_ramp((drop-.10)/.52)*_ramp((wide-.05)/.28)*_ramp((enough-.08)/.67)
    t *= 1.-.56*haze
    t = np.clip(.65*t+.35*_guided(t, bright+warmth, .95), 0, 1)
    t *= 1-soft

    # Neutral cloud needs a coherent contrast excursion AND missing stars.
    signed = bright-ref(bright, trusted, 12)
    amplitude = np.minimum(np.abs(d)*1.35, np.abs(signed))
    patch = _ramp((amplitude-9)/15)*_ramp((.82-local/normal)/.48)
    coherent = avg(patch, inner, 1.85)
    inside = _ramp((_blur(inner, 5)-.58)/.39)
    quality = inside*_ramp((wide-.22)/.36)*_ramp((normal/population-.55)/.42)
    halo = cv.dilate(np.float32((blue-red > 30) & (bright > 148)),
                     cv.getStructuringElement(cv.MORPH_ELLIPSE, (9,9)))
    evidence = patch*_ramp((coherent-.08)/.29)*quality*(1-_blur(halo, 1.4))
    neutral = np.clip(_guided(evidence, bright, 1.35), 0, 1)*(.54+.25*_ramp((amplitude-20)/22))
    intact = _ramp((local/normal-.72)/.32)*_ramp((broad/normal-.68)/.32)
    t = np.minimum(1.-(1.-t)*(1.-.90*intact), 1.-neutral)
    check(cancelled)

    # Compare broad, star-poor banks to the star-rich side of their boundary.
    freq = low*.50+mid*.35+high*.15

    def normalized(x):
        density = avg(x, inner, 4.1)
        return density/np.maximum(np.percentile(density[inner > 0], 60), .01)

    norm, ratio = normalized(freq*factor), normalized(freq)
    rich = inner*_ramp((norm-.5)/.46)
    dl = bright-ref(bright, rich, 19)
    dc = yellow-ref(yellow, rich, 19)
    missing = _ramp((.95-norm)/.55)*_ramp((1.04-ratio)/.60)
    body = _ramp((_blur(inner, 6)-.40)/.46)*_ramp((_blur(rich, 19)-.02)/.16)
    chroma = _ramp((.56*hue+.44*dc-3)/7)*_ramp((d+.45*hue-2)/12)
    neutral = _ramp((np.abs(dl)-8)/20)*_ramp((np.abs(d)-3)/10)
    shield = _ramp((.50-norm)/.38)*_ramp((.56-ratio)/.46)
    peak = np.float32((blue-red > 26) & (bright > 147))
    protect = 1-_blur(cv.dilate(peak, np.ones((9,9), np.uint8)), 2)
    strength = np.maximum.reduce([missing*chroma, missing*.72*neutral, shield*_ramp((np.abs(dl)-7)/17)])
    bank = _guided(np.clip(strength*body*protect, 0, 1), bright, 1.1)
    return np.where(support > 0, np.minimum(t, 1.-.86*np.clip(bank, 0, 1)), 1.).astype(np.float32)


def _refine(t, hard):
    """Redistribute transmission only within each steep edge, conserving its sum."""
    inner = cv.erode(hard, np.ones((5,5), np.uint8)) > .99
    span = cv.dilate(t, None, iterations=3)-cv.erode(t, None, iterations=3)
    core = cv.erode(t, None, iterations=5)
    steep = cv.dilate(cv.dilate(t, None)-cv.erode(t, None), None, iterations=2)
    valid = (steep > .25) & (t > .03) & (t < .97) & inner & (span > .20) & (core < .55)
    if not valid.any():
        return t
    window = (_ramp((steep-.25)/.15)*_ramp((span-.20)/.38)
              *_ramp((np.minimum(t, 1.-t)-.03)/.16)*_ramp((.55-core)/.20))
    diff = np.where(valid, np.clip(.91*window*(_blur(t, 1.5)-t), -.065, .065), 0.)
    n, labels = cv.connectedComponents(valid.astype(np.uint8), connectivity=8)

    def mass(x):
        return np.bincount(labels.ravel(), weights=x.ravel(), minlength=n)

    pos, neg = np.maximum(diff, 0), np.maximum(-diff, 0)
    a, b = mass(pos), mass(neg)
    shared = np.minimum(a, b)
    delta = pos*(shared/a.clip(1e-12))[labels]-neg*(shared/b.clip(1e-12))[labels]
    candidate = (t+delta).astype(np.float32)

    def curvature(q):
        return mass(np.abs(cv.Laplacian(q, cv.CV_32F)))

    keep = (curvature(candidate) < curvature(t)*.995) & (mass(np.abs(delta)) > .015)
    keep[0] = False
    return np.where(keep[labels], candidate, t)


def transmission(pixels, hard, chart, cancelled):
    """Return float transmission on the terrain grid. No full-size render required."""
    check(cancelled)
    kind = chart["kind"] if chart else None
    if min(pixels.shape[:2]) < 64 or max(pixels.shape[:2]) < 256 or not hard.any():
        return hard
    # A full horizontal revolution has no left/right boundary. Work in the
    # actual, cropped chart; ordinary partial panoramas must not wrap.
    wrap = (kind in (1, 2, 5) and abs(chart["size"][0]-2*math.pi*chart["scale"]) <= 1.
            and np.allclose(chart.get("axes", np.eye(2)), np.eye(2)))
    rgb, low, mid, high = _features(pixels, kind == 4, cancelled, periodic=wrap)
    sky = cv.resize(hard, low.shape[::-1], interpolation=cv.INTER_AREA)
    factor = _density_factor(low.shape, chart)
    if wrap:
        pad = min(80, low.shape[1]//3)
        rgb, low, mid, high, sky, factor = [
            cv.copyMakeBorder(a, 0, 0, pad, pad, cv.BORDER_WRAP)
            for a in (rgb, low, mid, high, sky, factor)]
    values = _estimate(rgb, low, mid, high, sky, factor, kind == 5, cancelled)
    check(cancelled)
    if wrap:
        values = values[:, pad:-pad]
    mask = cv.resize(values, hard.shape[::-1], interpolation=cv.INTER_LINEAR).astype(np.float32)*hard
    if not np.isfinite(mask).all():
        raise ValueError(tr("无法估算此底图的云层遮挡，请重试或导入天空遮罩。"))
    if wrap:
        def padded(a):
            return cv.copyMakeBorder(a, 0, 0, 12, 12, cv.BORDER_WRAP)
        mask = _refine(padded(mask), padded(hard))[:, 12:-12]
    else:
        mask = _refine(mask, hard)
    check(cancelled)
    return mask
