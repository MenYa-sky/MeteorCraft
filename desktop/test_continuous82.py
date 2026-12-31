"""Regression using the real, unframed wide TIFF and its saved geometry."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import cv2
import tifffile
from PyQt6.QtGui import QImage
from device import Device
from processing import ENGINE, verify

sys.path.insert(0,str(ENGINE))
import panorama_source


def run(doc):
    pano = doc["pano"]
    origin = pano.get("frame_origin") or pano
    raw = Path(origin["geometry"]).read_bytes()
    alpha = tifffile.imread(verify(origin))[...,3]
    h,w = alpha.shape
    outline = panorama_source.framing.outline(alpha)
    period = 2*np.pi*panorama_source.framing.raw_chart(raw)["scale"]
    assert np.ptp(outline[:,0]) > period and not panorama_source.stitch._composition_parts(raw)[-1]
    # Independent left/right channels expose exchanges even if Alpha matches.
    colors = np.zeros((h,w,4),np.uint16)
    colors[...,-1] = alpha
    colors[:,:w//2,0] = alpha[:,:w//2]
    colors[:,w//2:,1] = alpha[:,w//2:]
    image = QImage(colors.data,w,h,w*8,QImage.Format.Format_RGBA64)
    device = Device(None)
    try:
        for edits in ({},dict(yaw=4.),dict(yaw=-4.),dict(yaw=26.),dict(yaw=-26.),
                      dict(pitch=3.,roll=-4.,yaw=6.),dict(rotation=17.),dict(vertical=10.,zoom=.95)):
            spec = panorama_source.make_spec(raw,origin,outline,dict(panorama_source.DEFAULT,**edits))
            restored = panorama_source.framing.unpack(panorama_source.framing.pack(raw,spec))[1]
            dims = tuple(restored["target"]["size"])
            rect = (0,0,*dims)
            mx,my = panorama_source.framing.maps(restored,dims,rect,(w,h),native_canvas=False)
            cpu = cv2.remap(alpha,mx,my,cv2.INTER_LINEAR)
            device.begin(*dims)
            device.panorama("original",image,rect,rect,restored,False)
            gpu = device.read(linear=True).astype(np.float32)
            assert np.max(np.abs(gpu[...,3]-cpu/65535.)) < .04
            if not edits:
                assert np.array_equal(cpu,alpha) and np.array_equal(gpu[...,3]>.5,alpha>32767)
            if set(edits) <= {"yaw"}:
                assert np.all(np.diff(mx,axis=1)>0)
                assert not gpu[:,:dims[0]//4,1].any() and not gpu[:,3*dims[0]//4:,0].any()
                assert gpu[:,:dims[0]//4,0].any() and gpu[:,3*dims[0]//4:,1].any()
            # Test both tips under the true native export grid, independently of GPU.
            xy = panorama_source._present(outline,restored)
            assert (xy.min(0)>=-1e-5).all() and (xy.max(0)<dims).all()
            native = tuple(spec["native"])
            scale = native[0]/dims[0]
            for k in [outline[:,0].argmin(),outline[:,0].argmax()]:
                tx,ty = np.rint((xy[k]+.5-np.array(dims)/2)*scale+np.array(native)/2-.5).astype(int)
                source = panorama_source.framing.raw_size(spec,native)
                sx,sy = panorama_source.framing.maps(restored,native,(tx,ty,tx+1,ty+1),source)
                from meteor_align import native29, stitch_meteor
                step,offset = native29.grid(raw,source)
                np.testing.assert_allclose(np.array([sx.item(),sy.item()])*step+offset,outline[k],atol=.3)
                chart = dict(restored["target"],raw_chart=restored["base"])
                np.testing.assert_allclose(stitch_meteor.framed_points(outline[[k]],chart)[0],xy[k],atol=1e-6)
            print(edits, "OK", native)
    finally:
        device.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("document", type=Path)
    run(json.loads(parser.parse_args().document.read_bytes()))
