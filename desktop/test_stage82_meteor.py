
from pathlib import Path
from copy import deepcopy
from tempfile import mkdtemp
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import auto_target_sky, target_sky
import delivery
import export_meteors
from processing import fresh, changed, selected, stamp, verify
from processing_worker import describe
import sky_mask
import sphere_alignment


def main(cache):
    if cache.name != "stage82-meteor" or cache.parent.name != ".cache":
        raise ValueError("请使用已分配的 .cache/stage82-meteor")
    run = Path(mkdtemp(prefix="pixels-", dir=cache))
    ctx = SimpleNamespace(out=run, job=run, stamp=stamp, describe=describe, selected=selected, verify=verify,
                          changed=changed, progress=lambda _:None, check=lambda:None,
                          stitch_record=lambda _:None, output_space=lambda _:None, cancelled=lambda:False,
                          space=lambda _:None, thumbnail=lambda *_:"")
    w,h = size = (288,128)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    base_path = run/"base.tif"
    source_path = run/"source.tif"
    rgb = np.full((h,w,3),12000,np.uint16)
    tifffile.imwrite(base_path,rgb,photometric="rgb",iccprofile=icc,metadata=None)
    rgb[36:39,22:58] = 47000
    tifffile.imwrite(source_path,rgb,photometric="rgb",iccprofile=icc,metadata=None)
    base = dict(describe(base_path),origin="external")
    doc = fresh()
    doc["base"] = base
    row = dict(describe(source_path),id="src",role="meteor",enabled=True,expansion=0,feather=0,
               alignment=dict(method="relative",matrix=np.eye(3).tolist(),target=base["stamp"],source=stamp(source_path)))
    polygon = [[20,33],[59,33],[59,43],[20,43]]
    row["candidates"] = [dict(id=name,polygon=deepcopy(polygon),state=1,landing=landing)
                         for name,landing in [("sky",[0,0]),("outside",[500,0]),("blocked",[0,52]),("clipped",[-27,0])]]
    doc["photos"] = [row]
    doc["output"].update(preset=4,include=["meteors","sky"],scale=2,background=False)
    doc["bits"] = 16
    terrain = np.full((h,w),255,np.uint8)
    terrain[72:]=0
    cloud = np.full((h,w),255,np.uint8)
    cloud[:,32:52]=64
    cloud[:,52:62]=0

    def detect(record,_):
        return target_sky.with_clouds(record,target_sky.automatic_mask(record,terrain,np.zeros_like(terrain)),cloud)

    with patch.object(auto_target_sky,"meteor_mask",side_effect=detect):
        sky_mask.calculate(doc,ctx)
    sky = doc["sky"]
    sky["confirmed"] = True
    assert tifffile.imread(sky["terrain"]["path"])[37,41] == 255
    assert tifffile.imread(sky["cloud"]["path"])[37,41] == 64
    assert tifffile.imread(sky["tiff"]["path"])[37,41] == 64
    assert tifffile.imread(sky["tiff"]["path"])[37,55] == 0

    doc["use_sky"]=True
    import ha_registration
    assert ha_registration.mask_row(doc)["stamp"]==sky["terrain"]["stamp"]
    assert all(c["state"] == 1 for c in row["candidates"])
    folder = run/"relative"
    folder.mkdir()
    export_meteors.merge(doc,ctx,folder=folder)
    ranges = {r["id"]:r for r in doc["merge"]["ranges"]}
    assert ranges["src/outside"]["skipped"] == "outside", ranges
    assert ranges["src/blocked"]["skipped"] == "blocked", ranges
    assert ranges["src/clipped"]["canvas_status"] == "clipped" and "skipped" not in ranges["src/clipped"], ranges
    alpha = tifffile.imread(doc["merge"]["mask"]["path"])
    assert alpha[37,41] == 64*257 and alpha[37,55] == 0 and alpha[36:47,:10].any()
    assert np.array_equal(alpha,tifffile.imread(doc["merge"]["layer"]["path"])[...,3])
    assert not alpha[72:].any()

    delivery.inspect(doc,ctx)
    report = doc["export_check"]
    assert report["size"] == [w,h] and report["diagnostics"]
    try:
        delivery.prepare(doc,ctx,report["confirmation"])
    except ValueError as exc:
        assert "无法交付" in str(exc)
    else:
        raise AssertionError("混合有效与跳过项未阻断正式交付")
    saved = report["signature"]
    for candidate in row["candidates"]:
        if candidate["id"] in ("outside","blocked"):
            candidate["state"] = 2
    doc["output"]["scale"] = 0
    assert saved != delivery.check_signature(doc)
    delivery.inspect(doc,ctx)
    assert doc["export_check"]["size"] == [72,32]
    resized = {r["id"]:r for r in doc["export_check"]["ranges"]}
    assert resized["src/clipped"]["canvas_status"] == "clipped", resized
    delivered = run/"delivery"
    delivered.mkdir()
    ctx.out=delivered
    ranges=[]
    token = doc["export_check"]["confirmation"]
    assert token and token != report["confirmation"]
    try:
        delivery.prepare(doc,ctx,report["confirmation"],ranges=ranges)
    except ValueError as exc:
        assert "重新检查" in str(exc)
    else:
        raise AssertionError("接受了过期的裁切确认")
    layers=delivery.prepare(doc,ctx,token,ranges=ranges)
    assert doc["export_check"]["ranges"] == ranges
    assert layers["sky"]["width"]==72 and layers["layer"]["width"]==72
    assert tifffile.imread(layers["sky"]["path"])[10,10] == 64
    assert tifffile.imread(layers["mask"]["path"])[9,10] > 0

    for candidate in row["candidates"]:
        candidate["state"] = 1
    doc["output"]["scale"] = 2
    center = [(w-1)/2,(h-1)/2]
    model=dict(chart=dict(kind=0,center=center,scale=240.,size=list(size)),
               camera=dict(kind="rectilinear",focal=240.,size=list(size),params=[0.]*8,
                           orientation=np.eye(3).tolist()))
    row["alignment"]=dict(method="sphere",source=row["stamp"],target=base["stamp"],model=model)
    record=dict(flavor="external")
    spherical=run/"sphere"
    spherical.mkdir()
    with patch.object(sphere_alignment,"_current_model",return_value=(model,(record,None,None))):
        sphere_alignment.merge(doc,ctx,folder=spherical)
    ranges={r["id"]:r for r in doc["merge"]["ranges"]}
    assert ranges["src/outside"]["skipped"] == "outside", ranges
    assert ranges["src/blocked"]["skipped"] == "blocked", ranges
    assert ranges["src/clipped"]["canvas_status"] == "clipped" and "skipped" not in ranges["src/clipped"], ranges
    alpha=tifffile.imread(doc["merge"]["mask"]["path"])
    assert 0 < alpha[37,41] <= 64*257 and alpha[37,55] == 0 and not alpha[72:].any()
    assert all(c["state"] == 1 for c in row["candidates"])
    sphere_layer_only = run/"sphere-layer-only"
    sphere_layer_only.mkdir()
    with patch.object(sphere_alignment,"_current_model",return_value=(model,(record,None,None))):
        sphere_alignment.merge(deepcopy(doc),ctx,folder=sphere_layer_only,layer_only=True)
    assert len(list(sphere_layer_only.iterdir())) == 2
    assert np.array_equal(tifffile.imread(sphere_layer_only/"mask.tif"),alpha)
    assert np.array_equal(tifffile.imread(sphere_layer_only/"流星透明层.tif"),
                          tifffile.imread(doc["merge"]["layer"]["path"]))

    # Exercise adopted RGB Hα and resampled Hα delivery with the exact terrain matte.
    ha_out=run/"ha"
    ha_out.mkdir()
    ctx.out=ha_out
    ha_doc=fresh()
    ha_doc.update(base=base,sky=deepcopy(doc["sky"]),use_sky=True,extract=False,protect=0,strength=100)
    ha_path=run/"ha-source.tif"
    mono=np.full((h,w),24000,np.uint16)
    mono[28:103,14:75]=52000
    tifffile.imwrite(ha_path,mono,photometric="minisblack",metadata=None)
    ha_doc["photos"]=[dict(describe(ha_path),id="ha",role="ha",enabled=True,ha_mode="identity",separation=0,candidates=[])]
    ha_registration.calculate(ha_doc,None,ctx)
    ha_native=tifffile.imread(ha_doc["ha"]["path"])
    assert ha_native[42,27,0] == ha_native[42,41,0] == ha_native[42,55,0] > 12000
    assert np.array_equal(ha_native[90,41],np.full(3,12000,np.uint16))
    assert np.all(ha_native[...,1:] == 12000)
    ha_doc["output"].update(preset=4,include=["rgbHa"],scale=0)
    scaled_out=run/"ha-scaled"
    scaled_out.mkdir()
    ctx.out=scaled_out
    layers=delivery.prepare(ha_doc,ctx,False)
    ha_scaled=tifffile.imread(layers["ha"]["path"])
    assert ha_scaled.shape[:2] == (32,72)
    assert ha_scaled[10,6,0] == ha_scaled[10,10,0] == ha_scaled[10,13,0] > 12000
    assert np.array_equal(ha_scaled[22,10,:3],np.full(3,12000,np.uint16))

    # A manual sky brush clears automatic occlusion only where it overrides the matte.
    brush=run/"brush"
    brush.mkdir()
    ctx.out=brush
    sky_mask.calculate(doc,ctx,strokes=[dict(points=[[41,37]],width=4,sky=True)])
    sky=doc["sky"]
    assert tifffile.imread(sky["tiff"]["path"])[37,41] == 255
    assert tifffile.imread(sky["terrain"]["path"])[37,49] == 255
    assert tifffile.imread(sky["tiff"]["path"])[37,49] == 64
    assert tifffile.imread(sky["tiff"]["path"])[37,55] == 0
    print("sky layers, relative and spherical skips, target-grid preflight/export, RGB Hα and brush override passed")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]).resolve(strict=True))
