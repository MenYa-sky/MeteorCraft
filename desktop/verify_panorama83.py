"""Compare the offscreen D3D11 framing pass with the signed 1.3.1 chart maths."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
from PyQt6.QtGui import QImage

from device import Device


KINDS = {0: "rectilinear", 1: "cylindrical", 2: "equirectangular",
         4: "stereographic", 5: "mercator", 6: "transverse_mercator"}


def make_source(wrap):
    y, x = np.mgrid[0:83, 0:149]
    alpha = np.ones_like(x, dtype=float)
    alpha[(y < 5) | (y > 75) | ((x - 72) ** 2 + (y - 40) ** 2 < 57)] = 0
    alpha[(y == 5) | (y == 75)] *= .35
    if not wrap:
        alpha[(x < 4) | (x > 139)] = 0
    rgb = np.stack([.1 + x * .005, .15 + y * .005, np.full_like(alpha, .65)], axis=-1)
    rgba = np.rint(np.dstack((rgb * alpha[..., None], alpha)) * 65535).astype(np.uint16)
    return rgba, QImage(rgba.data, 149, 83, 149 * 8, QImage.Format.Format_RGBA64)


def reference(framing, spec, rect, clip, pixels, size, wrap):
    """Use 1.3.1 coordinates and full-precision bilinear weights."""
    x, y, w, h = rect
    width, height = size
    sw, sh = pixels.shape[1::-1]
    chart = framing.resize_chart(spec["target"], (w, h))
    chart["center"] = [chart["center"][0] + x, chart["center"][1] + y]
    chart["size"] = size
    mx, my = framing.maps(dict(spec, target=chart), size, (0, 0, *size), (sw, sh),
                          native_canvas=False)
    x0, y0 = np.floor(mx).astype(int), np.floor(my).astype(int)
    dx, dy = mx - x0, my - y0
    output = np.zeros((height, width, 4), dtype=float)
    for ix, iy, weight in ((x0, y0, (1-dx)*(1-dy)), (x0+1, y0, dx*(1-dy)),
                           (x0, y0+1, (1-dx)*dy), (x0+1, y0+1, dx*dy)):
        valid = (iy >= 0) & (iy < sh)
        if wrap:
            ix = ix % sw
        else:
            valid &= (ix >= 0) & (ix < sw)
        output[valid] += pixels[iy[valid], ix[valid]] * weight[valid, None]
    xx, yy = np.meshgrid(np.arange(width) + .5, np.arange(height) + .5)
    covered = ((xx >= max(x, clip[0])) & (xx < min(x+w, clip[2])) &
               (yy >= max(y, clip[1])) & (yy < min(y+h, clip[3])))
    output[~covered] = 0
    return output / 65535


def run(device, pano):
    framing = pano.framing
    size = 229, 137
    clip = 9.25, 7.625, 218.75, 129.125
    overlay = QImage(*size, QImage.Format.Format_ARGB32_Premultiplied)
    overlay.fill(0)
    error = 0.
    cases = 0
    for wrap in (False, True):
        pixels, image = make_source(wrap)
        key = ("synthetic", wrap)
        device.begin(*size)
        device.layer(key, image, (0, 0, *size), (0, 0, *size))
        before = device.uploads
        for kind, projection in KINDS.items():
            if wrap and kind not in (1, 2, 5):
                continue
            dims = (160, 112) if wrap else (176, 102)
            cut = "" if wrap else " S5,173,4,99"
            field = 360 if wrap else 110
            info = dict(bounds=[[0, 0], [dims[0]-1, dims[1]-1]], layers=[[149, 83]], wrap=wrap)
            raw = (f"p f{kind} w{dims[0]} h{dims[1]} v{field}{cut}\ni f0\n".encode()
                   + pano.stitch._COMPOSITION_INFO + json.dumps(info).encode() + b"\n")
            points = np.array([[12, 15], [135, 13], [141, 78], [14, 79]])
            edits = ({}, dict(yaw=13., pitch=6., roll=-4., rotation=15., zoom=.9,
                              vertical=-12., left=11., right=7., top=9., bottom=6.))
            if wrap:
                edits += (dict(wrap_offset=47.3), dict(wrap_offset=-179.75, vertical=16.))
            for index, values in enumerate(edits):
                spec = pano.make_spec(raw, dict(projection=projection, native=[1600, 1120]),
                                      points, dict(pano.DEFAULT, **values))
                w, h = spec["target"]["size"]
                # Use fractional destinations and independently sized overview textures.
                rect = (8.375, -3.25, 1.09*w, 1.09*h)
                device.begin(*size)
                device.panorama(key, image, rect, clip, spec, wrap)
                device.present(overlay)
                actual = device.read(linear=True).astype(float)
                expected = reference(framing, spec, rect, clip, pixels, size, wrap)
                diff = np.abs(actual - expected)
                maximum = diff.max()
                assert maximum < .009 and np.percentile(diff, 99.9) < .004, (
                    kind, wrap, index, maximum, np.unravel_index(diff.argmax(), diff.shape))
                assert np.count_nonzero(actual[..., 3]) and (actual[..., 3] == 0).any()
                assert (actual[..., 2] <= actual[..., 3]).all()
                error = max(error, maximum)
                cases += 1
        assert device.uploads == before, "A different framing uploaded the original overview again"

    # A subpixel longitude shift samples both ends of the fully opaque source.
    # Enabling the longitude wrap must prevent a transparent line down the canvas.
    seam_w, seam_h = 160, 80
    seam_pixels = np.zeros((seam_h, seam_w, 4), dtype=np.uint16)
    seam_pixels[..., 1] = np.arange(seam_w, dtype=np.uint16) * 300
    seam_pixels[..., 3] = 65535
    seam_image = QImage(seam_pixels.data, seam_w, seam_h, seam_w * 8, QImage.Format.Format_RGBA64)
    raw = (b'p f2 w160 h80 v360\ni f0\n' + pano.stitch._COMPOSITION_INFO +
           b'{"bounds":[[0,0],[159,79]],"layers":[[160,80]],"wrap":true}\n')
    spec = pano.make_spec(raw, dict(projection="equirectangular", native=[160, 80]),
                          framing.outline(seam_pixels[..., 3]),
                          dict(pano.DEFAULT, wrap_offset=.75 * 360 / seam_w))
    seam_rect = (0, 0, seam_w, seam_h)
    rows = []
    for wrap in (False, True):
        device.begin(*size)
        device.panorama("seam", seam_image, seam_rect, seam_rect, spec, wrap)
        rows.append(device.read(linear=True)[seam_h // 2, :seam_w].astype(float))
    assert abs(rows[0][-1, 3] - .75) < .004 and np.all(rows[1][:, 3] == 1)
    assert abs(rows[1][-1, 1] - .25 * 159 * 300 / 65535) < .004

    # Check the final transfer function and checker in the same render pass.
    device.begin(*size)
    device.present(overlay)
    frame = device.read()
    assert frame.pixelColor(0, 0).getRgb() == (48, 50, 54, 255)
    assert frame.pixelColor(16, 0).getRgb() == (37, 39, 42, 255)
    print(f"{'WARP' if device.warp else 'hardware'}: {cases} cases, max linear RGBA delta {error:.6f}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True, help="Path to the local 1.3.1 checkout")
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve(strict=True)))
    import panorama_source

    for force_warp in (False, True):
        device = Device(None, warp=force_warp)
        try:
            run(device, panorama_source)
        finally:
            device.close()


if __name__ == "__main__":
    main()
