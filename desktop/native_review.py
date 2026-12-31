"""Original-pixel checks. Only the isolated worker opens the native panorama."""
from pathlib import Path


def calculate(doc, ctx, *, uid, mode, point=None, model=None, cid=None):
    import numpy as np
    from PIL import Image
    from meteor_align import ha_image, ha_registration
    import ha_native
    base = doc["base"]
    row = next((r for r in doc["photos"] if r["id"] == uid), None)
    if not row or not base:
        raise ValueError("核验对象已更改")
    source, target = ctx.verify(row), ctx.verify(base)
    ctx.progress("核对当前区域的原片像素")
    if mode == "meteor":
        from meteor_blink import render
        first, second, box = render(doc, ctx, uid, cid)
    else:
        ref = ha_native.reference(doc, ctx) if base["origin"] == "pano" else None
        scale, offset = ref.map_grid((base["width"],base["height"])) if ref else (1., np.zeros(2))
        center = np.asarray(point, dtype=float)*scale + offset
        if mode == "snap":
            import sep
            if ref is None:
                raise ValueError("目标不是拼接底图")
            dims = np.array(ref.native)
            start = np.maximum(0,np.minimum(dims-192,np.rint(center).astype(int)-96))
            stop = np.minimum(dims,start+192)
            block = ref.patch(tuple(map(int,(*start,*stop))))
            intensity = np.ascontiguousarray(block[...,1], dtype=np.float32)
            intensity -= np.median(intensity)
            stars = sep.extract(intensity,max(1.,7.413*np.median(np.abs(intensity))),minarea=3)
            candidates = []
            for star in stars:
                if star["b"]<=.4 or star["a"]>min(1.8*star["b"],6) or star["flag"]&2:
                    continue
                x,y = star["x"],star["y"]
                if block.shape[-1]==4 and not block[round(y),round(x),3]:
                    continue
                native = start + [x,y]
                distance = np.linalg.norm(center-native)
                if distance<=24:
                    candidates.append((distance,((native-offset)/scale).tolist()))
            ref.check()
            best = min(candidates,default=(None,point))
            return {"point":best[1],"snapped":bool(candidates)}
        if mode!="ha" or not model:
            raise ValueError("请先完成当前片配准")
        if ref and model["kind"]=="output_grid":
            model=model["native"]
        first,second,box=ha_image.preview_blink(target,source,None if model["kind"]=="identity" else model,
            center=center, size=768, inverse_map=ha_registration.inverse_map,
            cancelled=ctx.cancelled,panorama=ref)
        if ref:ref.check()
    ctx.check()
    ctx.verify(base)
    ctx.verify(row)
    # The panorama renderer supplies RGBA; the registered exposure is RGB.
    if first.ndim==3 and first.shape[-1]==4 and second.shape[-1]==3:
        second=np.dstack((second,first[...,3]))
    if first.shape != second.shape:
        raise ValueError("核验像素范围不一致")
    for name,pixels in (("reference",first),("aligned",second)):
        Image.fromarray(pixels).save(ctx.job/(name+".png"))
    return {"box":list(map(int,box))}


def blink(host):
    if host.task or not host.current or not host.doc["base"]:
        return
    row=host.current
    if host.page==3:
        if not row.get("alignment") or not row["candidates"]:
            host.notice("请先定位并选中一条流星")
            return
        host.submit("native_review",mode="meteor",uid=row["id"],cid=row["candidates"][host.candidate]["id"])
        return
    from ha_live import layer_info
    info=layer_info(host,row)
    if not info.get("model"):
        host.notice("请先完成当前 Hα 配准")
        return
    base=host.doc["base"]
    point=[(base[k]-1)*.5 for k in ("width","height")]
    if host.view[2] in (1,3,4):
        canvas=host.canvas
        x,y,z,_,_,left,width=canvas.geometry_for(canvas.keys()[-1])
        point=[min(base[k]-1,max(0.,v)) for k,v in zip(("width","height"),
            ((left+width*.5-x)/z-.5,(canvas.height()*.5-y)/z-.5))]
    host.submit("native_review",mode="ha",uid=row["id"],point=point,model=info["model"])


def present(host, job, result):
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtGui import QPixmap
    from PyQt6.QtWidgets import QDialog, QLabel, QVBoxLayout
    args=job.submitted_args
    if not host.current or host.current["id"]!=args["uid"]:
        host.notice("已切换素材，忽略上次核验")
        return
    if args["mode"]=="snap":
        if host.tool=="pairs" and host.pair_start==job.source_point:
            host.pair("result",result["point"])
            if not result["snapped"]:host.notice("附近未找到可靠星点，保留点击位置")
        return
    frames=[QPixmap(str(job.folder/(name+".png"))) for name in ("reference","aligned")]
    if any(p.isNull() for p in frames):
        host.notice("原像素核验图读取失败")
        return
    dialog=QDialog(host)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.setWindowTitle("原像素闪烁核验 · "+Path(host.current["path"]).name)
    layout=QVBoxLayout(dialog)
    view=QLabel()
    status=QLabel()
    layout.addWidget(view)
    layout.addWidget(status)
    timer=QTimer(dialog)
    i=1
    def flip():
        nonlocal i
        i=1-i
        frames[i].setDevicePixelRatio(view.devicePixelRatioF())
        view.setPixmap(frames[i])
        status.setText(("原底图","已对齐原片")[i]+"   ·   1:1   ·   "+str(result["box"]))
    timer.timeout.connect(flip)
    flip()
    timer.start(550)
    dialog.open()
