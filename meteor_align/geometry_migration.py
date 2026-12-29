"""Move reviewed meteor registrations between verified desktop panorama bases."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import tifffile

from meteor_align import storage, stitch_meteor as meteor
from meteor_align.desktop_stitch import _Native, _composition_parts, _export_canvas, _panorama_fields
from meteor_align.project import binding, signature


_BAD_DATA = (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, np.linalg.LinAlgError)
_COLOR_FIELDS = set(b"Ra Rb Rc Rd Re Eev Er Eb Vm Va Vb Vc Vd Vx Vy".split())
_FAILURE_STATUS = "待处理"


@dataclass(frozen=True)
class _Base:
    record: dict
    chart: dict
    pto: Path
    deps: list
    line: bytes
    crop: tuple
    wrap: bool
    images: tuple
    masks: tuple

    @cached_property
    def mapper(self):
        # Each side can use a different camera format. Cache for this migration only.
        from .native29 import mapping
        return mapping(self.pto, [Path(row[0]) for row in self.deps[1:]], None)

    @classmethod
    def read(cls, record):
        if record.get("flavor") != "desktop_stitch":
            raise ValueError("只有带有工程拼接几何的底图可迁移流星定位。")
        meteor._check_signatures([record["image_signature"]])
        if record["image_signature"] != signature(record["image"]):
            raise ValueError("采用底图已变化。")
        chart, pto, deps = meteor.geometry(record)
        data = pto.read_bytes()
        line, crop, _, _, wrap = _composition_parts(data)
        from . import desktop_framing, native29
        raw,_ = desktop_framing.unpack(data)
        if native29.native(raw):
            # Reject apparent equivalence from the identical projection label alone.
            return cls(record,chart,pto,deps,line,crop,wrap,(native29.digest(raw),),())
        lines = data.splitlines()
        images = tuple(_camera_fields(row) for row in lines if row.startswith(b"i "))
        masks = tuple(row for row in lines if row.startswith(b"k ") or b" disabled" in row)
        return cls(record, chart, pto, deps, line, crop, wrap, images, masks)

    @property
    def origin(self):
        return self.crop[0], self.crop[2]

    @property
    def identity(self):
        return meteor.base_identity(self.record, self.chart, self.deps)

    @property
    def checks(self):
        return [self.record["image_signature"], *self.deps]


def _camera_fields(row):
    geometry = row.split(b' n"', 1)[0]
    fields = {}
    for token in geometry.split()[1:]:
        key = re.match(rb"[A-Za-z]+", token)
        if key is None:
            raise ValueError("原片的 PTO 几何字段无法识别。")
        name = key.group()
        if name not in _COLOR_FIELDS:
            fields[name] = token[len(name):]
    return fields


def _equivalent(old, new):
    if ("raw_chart" in old.chart or "raw_chart" in new.chart) and old.chart != new.chart:
        return False
    panorama = [re.search(rb' P"[^"]*"', item.line) for item in (old, new)]
    params = [match.group(0) if match else None for match in panorama]
    old_kind, _, _, old_fov = _panorama_fields(old.line)
    new_kind, new_w, new_h, new_fov = _panorama_fields(new.line)
    if (old_kind != new_kind or old_fov != new_fov or params[0] != params[1] or old.wrap != new.wrap
            or old.deps[1:] != new.deps[1:] or old.images != new.images or old.masks != new.masks):
        return False
    ow, oh = old.chart["size"]
    nw, nh = new.chart["size"]
    if (ow, oh) == (nw, nh):
        return old.chart == new.chart and old.crop == new.crop
    if nh != max(2, round(oh*nw/ow)):
        return False
    # Canonical project export preserves the angular crop with integer rounding.
    # Match that placement exactly, including asymmetric crops and pixel center.
    canvas, origin = _export_canvas(old.line,old.crop,(nw,nh))
    return canvas == (new_w,new_h) and new.origin == origin and new.crop == (
        origin[0], origin[0]+nw, origin[1], origin[1]+nh,
    )


def equivalent(old, new):
    """Whether the signed cameras and angular crop coincide, allowing pure resizing."""
    try:
        return _equivalent(_Base.read(old), _Base.read(new))
    except _BAD_DATA:
        return False


def _inside(points, size):
    return (np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1)
            & (points < np.asarray(size)).all(axis=1))


def _project(native, base, rows):
    pixels = (base.mapper or native).transform(base.pto, rows)
    invalid = (pixels == -1).all(axis=1)
    pixels -= base.origin
    pixels[invalid] = np.nan
    return meteor.framed_points(pixels, base.chart)


def _shared_frames(old, new):
    lookup = {tuple(s): index for index, s in enumerate(new.deps[1:])}
    pairs = {s[0]: (index, lookup[tuple(s)]) for index, s in enumerate(old.deps[1:]) if tuple(s) in lookup}
    names = defaultdict(list)
    for path, indices in pairs.items():
        names[Path(path).name].append(indices)
    return pairs, {name: use[0] for name, use in names.items() if len(use) == 1}


def _common_rotation(native, old, new, frames, cancelled):
    if len(frames) < 2:
        raise ValueError("共同原片不足，无法核对新旧底图位置。")
    old_points, new_points = [], []
    grid = np.linspace(.12, .88, 5)
    for path, (left, right) in frames.items():
        meteor.check(cancelled)
        with tifffile.TiffFile(path) as image:
            h, w = image.pages[0].shape[:2]
        for x in grid*w-.5:
            for y in grid*h-.5:
                old_points.append((left, x, y))
                new_points.append((right, x, y))
    a, b = _project(native, old, old_points), _project(native, new, new_points)
    good = _inside(a, old.chart["size"]) & _inside(b, new.chart["size"])
    indices = np.asarray(old_points)[good, 0]
    if len(indices) < 24 or len(np.unique(indices)) < 2:
        raise ValueError("共同原片在新旧底图里的有效投影不足。")
    origin, target = meteor.chart_rays(a[good], old.chart), meteor.chart_rays(b[good], new.chart)
    training = np.arange(len(origin)) % 4 != 0
    _, spread, _ = np.linalg.svd(origin[training], full_matrices=False)
    if spread[-1] / spread[0] < .08:
        raise ValueError("共同原片的投影范围不足以核对换底图。")
    transform = meteor.rotation(origin[training], target[training])
    error = np.linalg.norm(meteor.chart_pixels(origin @ transform, new.chart) - b[good], axis=1)
    if (np.linalg.det(transform) < .999 or not np.isfinite(error).all()
            or np.max(error) > .15*new.chart["size"][0]/1600):
        raise ValueError("共同原片无法验证同一球面变换。请重新定位流星。")
    return transform


def _mapped(points, old, new, transform):
    return meteor.chart_pixels(meteor.chart_rays(points, old) @ transform, new)


def _resized(points, old, new, factor):
    return ((np.asarray(points)-old["center"])*factor+new["center"]).tolist()


def _resize_review(row, model, old, new, before, after):
    factor = new.chart["scale"] / old.chart["scale"]
    if "correction" in model:
        # The correction is expressed in target pixels over a chart-relative
        # polynomial basis. The chart width may round at a different scale
        # than the cropped output, so scale the basis as well as its values.
        ratio = factor*old.chart["size"][0]/new.chart["size"][0]
        factors = factor/ratio**np.array([0,1,1,2,2,2])
        model["correction"] = (np.asarray(model["correction"])*factors[:,None]).tolist()
    for match in model.get("holdout", []):
        for key in ("target","predicted"):
            match[key] = _resized(match[key],old.chart,new.chart,factor)
    for match in model.get("original_pairs", []):
        match["canvas"] = _resized(match["canvas"],old.chart,new.chart,factor)
    points = row.get("manual_points")
    if points and points.get("binding") == before:
        source, targets = points["pairs"]
        points.update(binding=after,pairs=[source,_resized(targets,old.chart,new.chart,factor)])
    metrics = row.get("metrics", {})
    for key, value in metrics.items():
        if key.endswith("_px"):
            if isinstance(value, list):
                metrics[key] = (np.asarray(value)*factor).tolist()
            elif isinstance(value, (float,int)):
                metrics[key] = float(value)*factor


def _transport(model, chart, transform):
    old = model["chart"]
    model["chart"] = deepcopy(chart)
    camera = model["camera"]
    camera["orientation"] = (np.asarray(camera["orientation"]) @ transform).tolist()
    if "correction" not in model:
        return
    correction = np.asarray(model["correction"], dtype=float)
    if correction.shape != (6,2) or not np.isfinite(correction).all():
        raise ValueError("原定位的像素修正无效。")
    if not np.any(correction):
        return
    if old == chart and np.array_equal(transform, np.eye(3)):
        return
    relative = np.asarray(old.get("pose", np.eye(3))) @ transform @ np.asarray(chart.get("pose", np.eye(3))).T
    same_direction = np.allclose(relative,np.eye(3),atol=1e-8,rtol=0)
    axial = (old["kind"] in (0,4) and np.max(np.abs(relative[2] - [0,0,1])) < 1e-8
             and np.max(np.abs(relative[:,2] - [0,0,1])) < 1e-8)
    if old["kind"] != chart["kind"] or not (same_direction or axial):
        raise ValueError("新投影无法精确复用原来的像素修正。请重新定位流星。")

    # With an unchanged view axis this projection is a similarity on the
    # image plane, so its quadratic correction can be changed exactly.
    linear = np.asarray(old.get("axes",np.eye(2))) @ relative[:2,:2] @ np.asarray(chart.get("axes",np.eye(2))).T
    linear *= chart["scale"] / old["scale"]
    samples = np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[1,1]], dtype=float)
    xy = samples*(chart["size"][0]*.18)
    old_xy = xy @ np.linalg.inv(linear) + old["center"]
    rhs = meteor.correction_basis(old_xy, old) @ correction @ linear
    lhs = meteor.correction_basis(xy+chart["center"], chart)
    moved = np.linalg.solve(lhs, rhs)
    model["correction"] = moved.tolist()


def _original_evidence(native, old, new, model, frames, transform, required):
    available = [pair for pair in model.get("original_pairs", []) if pair["frame"] in frames]
    if not available and not required:
        model["original_pairs"] = []
        return {}
    if len(available) < (4 if required else 1):
        raise ValueError("可用的原片同名星不足，无法核对这一张照片。")
    left = [(frames[p["frame"]][0], *p["original"]) for p in available]
    right = [(frames[p["frame"]][1], *p["original"]) for p in available]
    old_xy = _project(native, old, left)
    new_xy = _project(native, new, right)
    reported = np.asarray([p["canvas"] for p in available], dtype=float)
    if (not np.isfinite((old_xy,new_xy,reported)).all()
            or np.any(np.linalg.norm(reported-old_xy, axis=1) > .1*old.chart["size"][0]/1600)
            or np.any(np.linalg.norm(_mapped(old_xy,old.chart,new.chart,transform)-new_xy, axis=1)
                      > .15*new.chart["size"][0]/1600)):
        raise ValueError("原片同名星不能验证新旧底图的落点。")
    actual = meteor.forward([p["source"] for p in available], model)
    errors = np.linalg.norm(actual - new_xy, axis=1)
    if not np.isfinite(errors).all() or np.percentile(errors,95) > 3*new.chart["size"][0]/1600:
        raise ValueError("迁移后的流星原片位置与同名星不符。")
    model["original_pairs"] = [{**p, "canvas": xy.tolist()} for p,xy in zip(available,new_xy)]
    return {"migration_original_stars":len(available), "migration_original_p95_px":float(np.percentile(errors,95))}


def _holdout(model, old, new, transform, stars, manual):
    saved = model["holdout"]
    limits = new.chart["size"]
    mapped = _mapped([row["target"] for row in saved], old.chart, new.chart, transform)
    source = np.asarray([row["source"] for row in saved], dtype=float)
    valid = _inside(mapped, limits)
    if not valid.any() or not len(stars):
        raise ValueError("新底图无法核对这一张照片的留出星。")
    positions, inputs = mapped[valid], source[valid]
    distances, indexes = cKDTree(stars).query(positions)
    reverse = cKDTree(positions).query(stars)[1]
    found = (distances < 2.8*limits[0]/1600) & (reverse[indexes] == np.arange(len(positions)))
    targets = stars[indexes[found]]
    predicted = meteor.forward(inputs[found], model)
    errors = np.linalg.norm(predicted-targets, axis=1)
    if (len(errors) < (2 if manual else 5) or not np.isfinite(errors).all()
            or np.percentile(errors,95) > 3*limits[0]/1600):
        raise ValueError("新底图的留出星定位核对未通过。")
    model["holdout"] = [{**saved[i], "target":a.tolist(), "predicted":b.tolist()}
                        for i,a,b in zip(np.flatnonzero(valid)[found],targets,predicted)]
    return dict(holdout_stars=len(errors), holdout_median_px=float(np.median(errors)),
                holdout_p95_px=float(np.percentile(errors,95)))


def _track_candidates(model, coverage, *, verify_extent=True):
    from .stitch_meteor_layer import _wrap_delta, _wrap_period, projected_regions
    chart, camera = model["chart"], model["camera"]
    period = _wrap_period(model)
    holdout = model.get("holdout", [])
    stars = np.array([row["target"] for row in holdout])
    predictions = np.array([row["predicted"] for row in holdout])
    tree = cKDTree(stars) if len(stars) else None
    for item in model.get("candidates", []):
        source = np.array(item.get("outline",item["source"]), dtype=float)
        if (source.ndim != 2 or source.shape[1] != 2 or len(source) < 3
                or not _inside(source,camera["size"]).all()):
            raise ValueError("原流星轮廓的像素坐标无效。")
        outline = meteor.forward(source, model)
        contour = outline
        accepted = item.get("decision") == "accepted"
        if accepted and verify_extent:
            # Sample the outline edges before declaring a preserved decision
            # visible. Corner checks alone miss projection wraps and holes.
            next_points = np.roll(source,-1,axis=0)
            weights = np.arange(16)[:,None,None] / 16
            edges = source + weights*(next_points-source)
            ordered = edges.transpose(1,0,2).reshape(-1,2)
            contour = meteor.forward(ordered, model)
        visible = _inside(contour, chart["size"]).all()
        if visible and coverage is not None:
            cx, cy = np.floor(contour).astype(int).T
            visible = coverage[cy,cx].all()
        if accepted and verify_extent:
            jumps = _wrap_delta(contour - np.roll(contour, 1, axis=0), period)
            if (not np.isfinite(contour).all() or np.max(np.linalg.norm(jumps, axis=1)) > .25*chart["size"][0]
                    or not meteor.monotone(source, np.asarray(camera["size"]), camera["kind"],
                                           camera["focal"], np.asarray(camera["params"]))):
                raise ValueError("已保留流星的投影无效或不连续，请核对定位。")
            if period is not None or not visible:
                # A wrapped contour can enclose a pole even when every sample is on canvas.
                projected_regions(source, model, chart["size"])
        if not np.isfinite(outline).all():
            item.update(target=[], local_status="超出投影范围")
            item.pop("nearest_distance_px",None)
            item.pop("nearest_error_px",None)
            continue
        supported = False
        if tree is not None:
            distance, index = tree.query(outline.mean(axis=0))
            supported = visible and np.max(tree.query(outline)[0]) <= chart["size"][0]*.04
            item.update(nearest_distance_px=float(distance),
                        nearest_error_px=float(np.linalg.norm(predictions[index]-stars[index])))
        else:
            item.pop("nearest_distance_px",None)
            item.pop("nearest_error_px",None)
        item.update(target=outline.tolist(), local_status="附近有核对星" if supported else "轨迹位置待核对")


def _source_binding(row, new):
    after = binding(row["path"],new.record["image"])
    saved = row.get("binding")
    if not saved or saved[1] != after[1]:
        raise ValueError("流星原片签名已变化，无法沿用原片上的审核选区。")
    return after


def _rebind(row, model, new, after, metrics, manual):
    model.update(geometry_signature=deepcopy(new.deps[0]),base_identity=deepcopy(new.identity))
    for field in ("error","stitch_migration_error","last_export","canvas_status"):
        row.pop(field,None)
    row.update(stitch_alignment=model,binding=after,metrics=metrics,
               status="人工星点已核对" if manual else "星点已核对")
    return row


def _move_row(row, native, old, new, transform, frames, stars, coverage, same):
    before = binding(row["path"],old.record["image"])
    after = _source_binding(row,new)
    if not meteor.current_alignment(row,before,old.identity):
        raise ValueError("旧定位与已采用底图不一致。")
    updated = deepcopy(row)
    model = updated["stitch_alignment"]
    manual = updated.get("calibration", {}).get("mode") == "stitch_manual"
    if same:
        model["chart"] = deepcopy(new.chart)
        if old.chart == new.chart:
            manual_points = updated.get("manual_points")
            if manual_points and manual_points.get("binding") == before:
                manual_points["binding"] = after
        else:
            _resize_review(updated,model,old,new,before,after)
        _track_candidates(model,None,verify_extent=False)
        return _rebind(updated,model,new,after,updated.get("metrics",{}),manual)

    _transport(model, new.chart, transform)
    evidence = _original_evidence(native,old,new,model,frames,transform,not manual)
    metrics = _holdout(model,old,new,transform,stars,manual) | evidence
    _track_candidates(model,coverage)
    manual_points = updated.get("manual_points")
    if manual and manual_points and manual_points.get("binding") == before:
        source, targets = manual_points["pairs"]
        changed = _mapped(targets,old.chart,new.chart,transform)
        if not _inside(changed,new.chart["size"]).all():
            raise ValueError("人工同名星超出新底图。")
        manual_points.update(binding=after,pairs=[source,changed.tolist()])
        residual = np.linalg.norm(meteor.forward(source,model)-changed,axis=1)
        metrics.update(point_count=len(source),residuals_px=residual.tolist())
    return _rebind(updated,model,new,after,metrics,manual)


def _solve_row(row, new, prepared, coverage, cancelled):
    after = _source_binding(row,new)
    updated = deepcopy(row)
    model, metrics = meteor.solve(row["path"],prepared,cancelled)
    meteor._check_signatures(after[1:])
    candidates = updated["stitch_alignment"].get("candidates")
    if isinstance(candidates,list):
        model["candidates"] = candidates
        _track_candidates(model,coverage)
    updated.update(calibration={"mode":"stitch_spherical"})
    updated.pop("manual_points",None)
    return _rebind(updated,model,new,after,metrics,False)


def _mark_failure(row, error):
    message = str(error) or "旧定位无法可靠迁移，请重新定位这一张流星。"
    row.update(stitch_migration_error=message,status=_FAILURE_STATUS,error=message)


def migrate(project, new, cancelled, *, verified_inputs=None):
    """Return copied source rows. A failed row retains its old review evidence."""
    meteor.check(cancelled)
    sources = deepcopy(project["sources"])
    rows = [i for i, row in enumerate(sources) if isinstance(row.get("stitch_alignment"), dict)]
    if not rows:
        return sources
    target = _Base.read(new)
    try:
        current = project["meteorcraft_ui"]["selected_reference"]
        if current["image"] != project["reference"]:
            raise ValueError("旧采用底图已变化。")
        old = _Base.read(current)
    except _BAD_DATA as error:
        old_error = error
        old = None
    else:
        old_error = None

    same = old is not None and _equivalent(old,target)
    observed = [*target.checks,*(old.checks if old else [])]
    coverage, stars, names = None, None, {}
    prepared, prepare_error = None, None
    with TemporaryDirectory(dir=storage.cache_dir("meteor-stitch")) as folder:
        native = _Native(Path(folder),cancelled)
        try:
            if not same:
                with tifffile.TiffFile(target.record["image"]) as tiff:
                    pixels = tiff.pages[0].asarray()
                coverage = pixels[...,3] > 0 if pixels.shape[-1] == 4 else None
                del pixels
            if old_error is not None:
                raise old_error
            if same:
                transform = np.eye(3)
            else:
                pairs, names = _shared_frames(old,target)
                transform = _common_rotation(native,old,target,pairs,cancelled)
                stars, _ = meteor.peaks(target.record["image"],limit=2500)
        except InterruptedError:
            raise
        except _BAD_DATA as error:
            transfer_error = error
        else:
            transfer_error = None

        for index in rows:
            meteor.check(cancelled)
            row = sources[index]
            try:
                if transfer_error is not None:
                    raise transfer_error
                updated = _move_row(row,native,old,target,transform,names,stars,coverage,same)
            except InterruptedError:
                raise
            except _BAD_DATA as migration_error:
                try:
                    # A new blind solve may be useful only when this original still
                    # matches the source pixel coordinates of its reviewed shapes.
                    _source_binding(row,target)
                    if prepare_error is not None:
                        raise prepare_error
                    if prepared is None:
                        try:
                            prepared = meteor.prepare(target.record,cancelled,lambda _: None)
                        except InterruptedError:
                            raise
                        except _BAD_DATA as error:
                            prepare_error = error
                            raise
                    updated = _solve_row(row,target,prepared,coverage,cancelled)
                except InterruptedError:
                    raise
                except _BAD_DATA as solve_error:
                    _mark_failure(row,f"{str(migration_error).rstrip('。')}。自动重新定位未通过。{solve_error}")
                    continue
            observed.append(updated["binding"][1])
            sources[index] = updated
    meteor._check_signatures(observed)
    if verified_inputs is not None:
        verified_inputs.extend(observed)
    meteor.check(cancelled)
    return sources
