"""Bind independent star checks to individual spherical tracks, never to the whole sky."""
from pathlib import Path
import numpy as np
from meteor_align import stitch_meteor as sphere
from meteor_align.stitch_meteor_layer import _wrap_period


def fit_correction(model, polygon, matrix):
    """Approximate a verified local mapping in 1.3.1's native correction basis.

    Fit only inside the source selection's bounding box. The coefficients replace
    any global residual and must never be reused on another selection.
    """
    bare = dict(model)
    bare.pop("correction", None)
    low, high = polygon.min(0), polygon.max(0)
    transform = np.asarray(matrix, dtype=float)
    if transform.shape != (3, 3) or not np.isfinite(transform).all():
        raise ValueError("局部变换无效")

    def sample(n):
        x, y = np.linspace(low, high, n).T
        grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        target = grid @ transform[:, :2].T + transform[:, 2]
        if (np.abs(target[:, 2]) < 1e-8).any():
            raise ValueError("局部映射经过奇点")
        return grid, target[:, :2] / target[:, 2:]

    points, dest = sample(7)
    raw = sphere.forward(points, bare)
    if not np.isfinite(raw).all():
        raise ValueError("选区超出局部变换范围")
    basis = sphere.correction_basis(raw, model["chart"])
    coeff, _, rank, singular = np.linalg.lstsq(basis, dest - raw, rcond=None)
    if rank < 6 or singular[0] > singular[-1]*1e10:
        raise ValueError("局部映射不稳定")
    fitted = dict(bare, correction=coeff.tolist())
    points, dest = sample(16)
    error = np.linalg.norm(sphere.forward(points, fitted) - dest, axis=1).max()
    if not np.isfinite(error) or error > .5:
        raise ValueError("局部曲率变化过大，请缩小选区或手工配对")
    return coeff.tolist(), float(error)


def verify_regions(row, base, model, ctx):
    from local_stars import check_frame
    path = ctx.verify(row)
    target = ctx.verify(base)
    candidates, regions = [], []
    for c in row["candidates"]:
        polygon = np.asarray(c["polygon"], dtype=float)
        predicted = sphere.forward(polygon, model)
        if not np.isfinite(predicted).all():
            continue
        period = _wrap_period(model)
        if period and np.ptp(predicted[:, 0]) > period / 2:
            continue
        regions.append(dict(polygon=polygon.tolist(), predicted=predicted.tolist(),
                            supported=c["projection"]["local_status"] == "附近有核对星"))
        candidates.append(c)
    if not regions:
        return
    ctx.progress("局部星点与相对定位交叉核对 · " + Path(path).name)
    results = check_frame(path, target, regions, ctx.cancelled)
    ctx.check()
    for candidate, result in zip(candidates, results, strict=True):
        check = dict(result)
        matrix = check.pop("matrix", None)
        if check["status"] == "corrected":
            try:
                correction, error = fit_correction(model, np.asarray(candidate["polygon"]), matrix)
            except (ValueError, np.linalg.LinAlgError) as exc:
                check.update(status="uncertain", reason=str(exc))
            else:
                check.update(correction=correction, fit_max=error)
        candidate["projection"]["check"] = check


def corrected(model, candidate, ratio=1.):
    check = candidate.get("projection", {}).get("check", {})
    if check.get("status") != "corrected":
        return model
    coefficients = np.asarray(check["correction"], dtype=float)
    if coefficients.shape != (6, 2) or not np.isfinite(coefficients).all():
        raise ValueError("局部校正参数异常，请重新定位")
    return dict(model, correction=(coefficients * ratio).tolist())


def sky_coverage(lines, mask):
    """Approximate support of the projected polygon, excluding its bounding-box corners."""
    import cv2
    total = visible = 0
    for line in lines:
        points = np.asarray(line)
        x, y = np.maximum(0, np.floor(points.min(0)).astype(int))
        r, b = np.minimum(mask.shape[::-1], np.ceil(points.max(0)).astype(int)+1)
        if r <= x or b <= y:
            continue
        step = max(1, int(np.ceil(max(r-x,b-y)/1024)))
        patch = mask[y:b:step, x:r:step]
        region = np.zeros(patch.shape, np.uint8)
        cv2.fillPoly(region, [np.rint((points-[x,y])/step).astype(np.int32)], 1)
        total += int(region.sum())
        visible += int(patch[region != 0].sum())
    return visible / (255*total) if total else 0.


def review(row, mask=None):
    for candidate in row["candidates"]:
        record = candidate.get("projection")
        if not record:
            continue
        check = record.get("check", {})
        record.pop("warning", None)
        record.pop("sky_warning", None)
        record.pop("sky_fraction", None)
        if check.get("status") == "corrected":
            record["local_status"] = "局部星点已校正"
        elif check.get("status") == "verified":
            record["local_status"] = "局部星点已核对"
        if not record["outlines"]:
            record["warning"] = "落点超出画布"
        elif check.get("status") == "uncertain":
            record["warning"] = check.get("reason") or "局部星点不足，请核对落点"
        elif record["local_status"] == "轨迹位置待核对":
            record["warning"] = "附近缺少核对星，请检查落点"
        if mask is not None and record["outlines"]:
            fraction = sky_coverage(record["outlines"], mask)
            record["sky_fraction"] = fraction
            if fraction < .1:
                record["sky_warning"] = f"天空遮罩仅保留选区 {fraction:.1%}，请检查落点"
