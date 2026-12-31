"""Keep a candidate's review decision separate from its possible contribution."""
from contextlib import contextmanager
import numpy as np
import tifffile


MESSAGES = {
    "outside": "选区完全位于画布外",
    "blocked": "选区完全被天空遮罩或底图透明区挡住",
    "empty": "选区没有当前网格可用的源像素",
    "no_signal": "选区内没有可合成的流星信号",
    "invalid": "选区投影或采样失败",
    "source_sky": "原片天空区域待核对",
}


def report(row, candidate, bounds, clipped=False):
    status = ("clipped" if clipped else "inside") if bounds else "outside"
    from pathlib import Path
    result = dict(id=row["id"]+"/"+candidate["id"], canvas_status=status, bounds=list(bounds))
    if row.get("path"):
        result["source_name"] = Path(row["path"]).name
    if "index" in candidate:
        result["selection"] = candidate["index"]
    if status == "outside":
        skip(result, status)
    return result


def skip(result, reason, detail=None):
    result.update(skipped=reason, warning=detail or MESSAGES[reason])
    return result


def require_sources(ranges):
    if not ranges:
        raise ValueError("请至少保留一个候选或手工选区")
    reasons = dict.fromkeys(r["warning"] for r in ranges if r.get("skipped"))
    raise ValueError("没有可合成的保留选区 · "+"、".join(reasons))


def quantized(alpha, bits):
    # Delivery first writes 16-bit straight alpha, then reduces to 8-bit.
    minimum = (129-.5)/65535 if bits == 8 else .5/65535
    return alpha > minimum


@contextmanager
def matte(sky, ctx):
    pixels = tifffile.memmap(ctx.verify(sky["tiff"]),mode="r") if sky else None
    try:
        yield pixels
    finally:
        if pixels is not None:
            pixels._mmap.close()


def blocking_reason(doc, row, candidate):
    from processing import classification_block
    if reason := classification_block(row):
        return reason
    projection = candidate.get("projection",{})
    if projection.get("canvas_status") == "outside":
        return MESSAGES["outside"]
    record = candidate.get("validity",{})
    if (record.get("expansion") != row.get("expansion")
            or record.get("target") != (doc.get("base") or {}).get("stamp")
            or record.get("matrix") != (row.get("alignment") or {}).get("matrix")):
        return None
    sky = doc.get("sky") or {}
    # Only a confirmed matte may gate the user's review decision.
    if record.get("status") == "blocked" and sky.get("confirmed") and record["sky"] == sky["stamp"]:
        return MESSAGES["blocked"]
    if record.get("status") == "outside":
        return MESSAGES["outside"]
    return None


def review_row(doc, row, mask, ctx):
    """Report provable visibility failures without changing any candidate vote."""
    method = row.get("alignment", {}).get("method")
    import export_meteors
    size = doc["base"]["width"], doc["base"]["height"]
    sky = (doc.get("sky") or {}).get("stamp")
    identity = dict(expansion=row.get("expansion"),target=doc["base"]["stamp"],
                    matrix=(row.get("alignment") or {}).get("matrix"))
    for candidate in row["candidates"]:
        ctx.check()
        candidate.pop("validity",None)
        projection = candidate.get("projection",{})
        if method == "relative":
            mapping = export_meteors.RelativeMapping(row["alignment"]["matrix"],
                                                      candidate.get("landing",(0,0)),1,np.zeros(2))
            try:
                _,_,boundary = export_meteors._candidate_mask(np.asarray(candidate["polygon"]),row,mapping)
            except ValueError:
                continue
            l,t,r,b = export_meteors._box(boundary,size,1)
            touches = export_meteors._overlaps(boundary,size)
            bounds = [(l,t,r,b)] if touches and l < r and t < b else []
        else:
            if projection.get("canvas_status") == "outside":
                continue
            bounds = [export_meteors._box(np.asarray(line),size,1)
                      for line in projection.get("outlines",[]) if line]
            if not bounds:
                continue
        if not bounds:
            candidate["validity"] = dict(identity,status="outside")
        elif mask is not None and sky and not any(mask[t:b,l:r].any() for l,t,r,b in bounds):
            candidate["validity"] = dict(identity,status="blocked",sky=sky)


def review(doc, ctx, mask=None):
    """Refresh review diagnostics after a new matte; keep local star checks."""
    import sphere_local
    sky = doc.get("sky")
    for row in ctx.selected(doc,"meteor"):
        if row.get("alignment",{}).get("method") in ("sphere","icrs"):
            sphere_local.review(row,mask)
        review_row(doc,row,mask,ctx)
