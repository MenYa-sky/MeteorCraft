"""Migrate signed, reusable external-reference solutions from a 1.3.1 package."""
from copy import deepcopy
import math
from uuid import uuid4

import numpy as np

_ERRORS=(ValueError,KeyError,IndexError,TypeError,OSError,OverflowError,AttributeError)


def _relative(doc,ctx,source,row,rows,originals):
    from meteor_align import project,manual
    import relative_alignment
    base=doc["base"]
    calibration=source.get("calibration") or {}
    if calibration.get("anchor_signature"):
        anchor=rows[calibration["anchor_id"]]
        ctx.verify(anchor)
        if calibration["anchor_signature"]!=anchor["stamp"]:raise ValueError("组参考片签名失效")
    if not project.reusable(dict(source,path=row["path"]),base["path"]):
        raise ValueError("旧相对定位的双图签名或确认状态不匹配")
    if calibration and calibration.get("group_id")!=source.get("group_id"):
        raise ValueError("旧相对定位分组变化")
    matrix=relative_alignment._checked(source["matrix"],relative_alignment._size(row))
    metrics=source.get("metrics") or {}
    result=dict(method="relative",source=row["stamp"],target=(doc.get("ha") or base)["stamp"],
                matrix=matrix.tolist(),metrics=metrics)
    if calibration.get("mode")=="manual":
        points=source["manual_points"]
        if points["binding"]!=source["binding"]:raise ValueError("手工星点签名不匹配")
        a,b=points["pairs"]
        fitted,report=manual.fit_manual(a,b,relative_alignment._size(row),relative_alignment._size(base))
        if not np.allclose(matrix,fitted,rtol=1e-7,atol=1e-7):raise ValueError("重算手工星点与旧矩阵不一致")
        row["pairs"]=[dict(source=x,target=y) for x,y in zip(a,b,strict=True)]
        result.update(manual=True,pairs=deepcopy(row["pairs"]),p95=report["fit_p95_px"])
    else:
        p95=float(metrics["holdout_p95_px"])
        if not math.isfinite(p95) or p95<0:raise ValueError("旧相对定位缺少有效误差")
        result.update(p95=p95)
        key=calibration.get("anchor_id")
        if key:
            anchor=rows[key]
            old=(originals[key].get("calibration") or {}).get("revision")
            revision=relative_alignment._manual_revision(anchor,anchor.get("alignment") or {},doc.get("ha") or base)
            if (calibration.get("anchor_signature")!=anchor["stamp"] or
                    calibration.get("anchor_manual_revision")!=old or bool(old)!=bool(revision)):
                raise ValueError("组参考片的签名或手工定位发生变化")
            result.update(anchor_id=anchor["id"],anchor_stamp=anchor["stamp"],anchor_manual_revision=revision)
    row["alignment"]=result
    relative_alignment.validate(doc,ctx,row)


def _model(record,row,ctx):
    import meteor_icrs
    from processing import write_json
    if record["image_signature"]!=row["stamp"]:raise ValueError("天球模型的图像签名不匹配")
    from project_transfer import _mapping,_local_path
    origin=_mapping(record["payload"].get("source_image")).get("path")
    if origin:_local_path(origin,ctx.out)
    path=ctx.out/("icrs-"+uuid4().hex+".json")
    write_json(path,record["payload"])
    return meteor_icrs.inspect(row,path,ctx)


def restore(doc,portable,rows,ctx,issues):
    base=doc.get("base")
    if not base or base.get("origin")!="external":return
    from meteor_align import astrometry
    import sphere_alignment
    from project_transfer import _mapping
    model=_mapping(portable.get("reference_astrometry"))
    if model.get("payload") and not base.get("astrometry"):
        try:base["astrometry"]=_model(model,base,ctx)
        except _ERRORS as e:issues.append(dict(path=base["path"],reason="模型未绑定 · "+str(e)))
    ref=base.get("astrometry")
    review=_mapping((portable.get("meteorcraft_ui") or {}).get("meteor_review"))
    originals={s["id"]:s for s in portable["sources"]}
    for source in sorted(originals.values(),key=lambda s:_mapping(s.get("calibration")).get("mode")!="manual"):
        row=rows.get(source["id"])
        if not row or row.get("alignment") or row.get("pairs") or source.get("stitch_alignment"):continue
        frame=_mapping(_mapping(review.get("frames")).get(source["id"]))
        model=source.get("astrometry") or (frame.get("astrometry") if review.get("status")=="applied" else None)
        if not model and source.get("matrix") is None:continue
        staged=deepcopy(row)
        try:
            if model:
                if not ref:raise ValueError("缺少可核验的共同底图模型")
                validated=_model(model,row,ctx)
                report=validated["report"]
                camera=dict(kind="legacy_icrs",payload=validated["payload"],size=report["size"])
                if model.get("sky_region"):
                    camera["source_astrometry"]={key:deepcopy(model.get(key))
                                                 for key in ("sky_region","region_input")}
                    staged["sky_edge_exclusion_required"]=True
                staged["alignment"]=dict(method="icrs",source=row["stamp"],target=(doc.get("ha") or base)["stamp"],
                    reference=ref["stamp"],camera=camera,roundtrip_max_px=report["roundtrip_max_px"])
                target=astrometry.bound_model(ref,ctx.verify(base))
                sphere_alignment._icrs_project(staged,base,target,ctx)
            else:
                _relative(doc,ctx,source,staged,rows,originals)
            row.update(staged)
        except _ERRORS as e:
            issues.append(dict(path=row["path"],reason="旧定位未迁移，请重新定位 · "+str(e)))
