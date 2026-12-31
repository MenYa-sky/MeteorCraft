"""On-demand proof for the final meteor composite using the delivery renderer."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from delivery import check_signature, dimensions


def supported(doc):
    return bool(doc.get("base") and ("base" in doc["output"]["include"] or
                (doc.get("merge") and {"meteors","layerOnly"}.intersection(doc["output"]["include"]))))


def current(host):
    row = getattr(host, "output_proof", None)
    if not row or row["signature"] != check_signature(host.doc):
        return None
    if "views" in row:
        kind={0:"base",1:"layer",2:"composite",3:"composite"}.get(host.view[4])
        row=row["views"].get(kind)
        if not row:return None
    from processing import stamp
    try:
        if stamp(row["path"]) == row["stamp"]:
            return row
    except OSError:
        pass
    return None


def make(doc, ctx):
    import delivery
    if not supported(doc):
        raise ValueError("请先合并并选择流星合成输出")
    work = deepcopy(doc)
    target = dimensions(work)
    if max(target) > 1536:
        work["output"].update(scale=3, width=max(2, round(target[0]*1536/max(target))))
    work["output"]["include"] = ["base"]
    if doc.get("merge"):
        work["output"]["include"].append("meteors" if "meteors" in doc["output"]["include"] else "layerOnly")
    size = dimensions(work)
    if max(size) > 1600:
        raise ValueError("画幅过窄，无法生成有界预览")
    ctx.space(32_000_000 + size[0]*size[1]*54)
    ctx.progress("按交付设置重算合成预览")
    with TemporaryDirectory(dir=ctx.job) as stage:
        sandbox = SimpleNamespace(**vars(ctx))
        sandbox.out = Path(stage)
        dependencies = []
        layers = delivery.prepare(work, sandbox, dependencies=dependencies, proof=True)
        from meteor_align.display_color import tiff_is_linear_srgb
        linear = tiff_is_linear_srgb(ctx.verify(doc["base"]))
        views={}
        for kind in ("base","layer","composite"):
            if kind not in layers:continue
            result=ctx.job/("proof-"+kind+".tif")
            source=layers[kind]
            delivery.encode(source,result,doc["bits"],size,sandbox)
            row=ctx.describe(result)
            delivery.verify_layer(source,result,row,doc["bits"],size,work["base"],linear,sandbox)
            views[kind]=dict(row,proof_kind=kind,target=list(target),signature=check_signature(doc))
        for item in dependencies:
            ctx.verify(item)
        ctx.check()
    doc["_output_proof"] = dict(views.get("composite") or views.get("layer") or views["base"],views=views)
    return []


def caption(host):
    if host.view[4] in (0, 1, 2, 3):
        row = current(host)
        if row:
            what = "缩略校样" if [row["width"],row["height"]] != row["target"] else "输出校样"
            return f"{what} · {row['width']} × {row['height']} · {row['bits']} 位"
    path = host.canvas.images.get(host.canvas.keys()[-1])
    for key in ("merge", "base", "ha", "pano"):
        row = host.doc.get(key)
        if row and str(path) == row["path"]:
            note = ""
            if host.view[4] in (2, 3) and supported(host.doc):
                note = " · 校样已过期" if getattr(host,"output_proof",None) else " · 待生成校样"
            return f"预览源 {row['width']} × {row['height']}" + note
    return "预览源 · " + (path.name if path else "—")
