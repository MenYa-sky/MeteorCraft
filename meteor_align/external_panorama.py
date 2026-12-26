"""Identify a panorama chart from catalogued stars shared with a meteor exposure.

Target pixels and catalog directions use the row-vector conventions of
stitch_meteor. A saved pose maps chart rays directly into the ICRS frame.
"""
from .i18n import tr
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .project import signature
from .stitch_meteor import chart_pixels, chart_rays, correction_basis, forward
from .stitch_stars import camera_rays, check, engine, external_peaks, rotation, solve_photo


_KINDS = (0, 1, 2, 4, 5, 6)
_NO_MATCH = tr("外部全景与流星照片缺少可靠的共同星点，无法验证投影。请检查天空重叠范围、云层和星点清晰度。")


def _unit(size):
    # Star centroids are measured on a preview at most 2200 pixels across.
    return max(0.7, max(size) / 1600)


def verified_chart(record):
    chart = record.get("external_chart")
    if not isinstance(chart, dict):
        return None
    try:
        pose = np.asarray(chart["pose"], dtype=float)
        center = np.asarray(chart["center"], dtype=float)
        quality = chart["verification"]
        size = chart["size"]
        indices = chart.get("fit_peak_indices", [])
        if (type(indices) is not list or len(indices) > 2500 or
                any(type(i) is not int or not 0 <= i < 2500 for i in indices)
                or type(quality["training_stars"]) is not int or type(quality["holdout_stars"]) is not int):
            return None
        if (not chart["image_signature"] or chart["image_signature"] != record["image_signature"]
                or size != record["size"] or len(size) != 2 or min(size) <= 0
                or type(chart["kind"]) is not int or chart["kind"] not in _KINDS or pose.shape != (3, 3)
                or not np.allclose(pose @ pose.T, np.eye(3), atol=1e-6)
                or center.shape != (2,) or not np.isfinite(center).all()
                or not np.isfinite(chart["scale"]) or chart["scale"] <= 0
                or quality["training_stars"] < 12 or quality["holdout_stars"] < 5
                or not 0 <= quality["holdout_median_px"] <= quality["holdout_p95_px"] <= 3 * _unit(size)):
            return None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return chart


def _triangles(points, neighbors=9):
    """Order each triangle by its opposite edge, independent of orientation."""
    nearby = cKDTree(points).query(points, k=min(neighbors + 1, len(points)))[1][:, 1:]
    pairs = np.asarray(list(combinations(range(nearby.shape[1]), 2)))
    first = np.broadcast_to(np.arange(len(points))[:, None], (len(points), len(pairs)))
    triangles = np.stack((first, nearby[:, pairs[:, 0]], nearby[:, pairs[:, 1]]), axis=-1).reshape(-1, 3)
    triangles = np.unique(np.sort(triangles, axis=1), axis=0)
    vertices = points[triangles]
    lengths = np.linalg.norm(vertices[:, [1, 2, 0]] - vertices[:, [2, 0, 1]], axis=2)
    order = np.argsort(lengths, axis=1)
    triangles = np.take_along_axis(triangles, order, axis=1)
    sides = np.take_along_axis(lengths, order, axis=1)
    ratios = sides[:, :2] / np.maximum(sides[:, 2:], 1e-9)
    # Nearly collinear or isosceles triangles have unstable handedness/order.
    ok = (ratios.sum(axis=1) > 1.12) & (ratios[:, 1] - ratios[:, 0] > .02) & (ratios[:, 1] < .98)
    return triangles[ok], ratios[ok]


def _triangle_seeds(world, targets, size, cancelled):
    """Hash local triangles by side ratios, then vote with unused nearby stars.

    Each source triangle supplies its own tangent plane. This search knows
    neither the panorama's scale, parity, crop, nor celestial orientation.
    """
    source_tri, source_key = _triangles(world)
    target_tri, target_key = _triangles(targets)
    if not len(source_tri) or not len(target_tri):
        return []
    matches = cKDTree(source_key).query_ball_tree(cKDTree(target_key), r=.021)
    lengths = np.asarray([len(row) for row in matches])
    if not lengths.sum():
        return []
    si = np.repeat(np.arange(len(source_tri)), lengths)
    ti = np.concatenate([row for row in matches if row]).astype(int)
    # The first two ordered vertices span the longest side.
    origins, second, third = world[source_tri].transpose(1, 0, 2)
    along = second - origins * (origins * second).sum(axis=1)[:, None]
    along /= np.linalg.norm(along, axis=1)[:, None]
    across = np.cross(origins, along)
    baseline = np.einsum("ij,ij->i", second, along)
    across *= np.sign(np.einsum("ij,ij->i", third, across))[:, None]
    _, nearby = cKDTree(world).query(origins, k=min(24, len(world)))
    neighbors = world[nearby]
    u = np.einsum("ijk,ik->ij", neighbors, along) / baseline[:, None]
    v = np.einsum("ijk,ik->ij", neighbors, across) / baseline[:, None]
    a, b, c = targets[target_tri].transpose(1, 0, 2)
    ab = b - a
    ac = c - a
    normal = ab[:, [1, 0]] * [-1, 1]
    normal *= np.sign((normal * ac).sum(axis=1))[:, None]
    tree = cKDTree(targets)
    # A hit far outside the seed triangle is unlikely to be conformal to it.
    limit = np.minimum(.035 * np.linalg.norm(ab, axis=1) + .55 * _unit(size), 2.7 * _unit(size))
    finalists = []
    for pos in range(0, len(si), 1200):
        check(cancelled)
        s = si[pos:pos+1200]
        t = ti[pos:pos+1200]
        predicted = a[t, None] + ab[t, None] * u[s, :, None] + normal[t, None] * v[s, :, None]
        dist, index = tree.query(predicted)
        weight = np.maximum(0, 1 - (dist / limit[t, None])**2)
        for row in np.flatnonzero(weight.sum(axis=1) >= 5.7):
            keep = weight[row] > 0
            ids = index[row, keep]
            if len(np.unique(ids)) != len(ids):
                continue
            finalists.append((weight[row].sum(), nearby[s[row], keep], ids))
    seeds = []
    for _, source, target in sorted(finalists, key=lambda hit: -hit[0]):
        # Collapse repeated sightings of the same asterism before model fitting.
        pairs = set(zip(source, target))
        if any(len(pairs & previous) >= min(5, .65 * len(pairs)) for previous, _, _ in seeds):
            continue
        seeds.append((pairs, world[source], targets[target]))
        if len(seeds) >= 5:
            break
    return [(rays, pixels, [target for _, target in pairs]) for pairs, rays, pixels in seeds]


def _fit(kind, size, world, measured, initial=None, free_center=True):
    center = (size - 1) / 2
    if initial is None:
        chord = np.linalg.norm(world - world.mean(axis=0), axis=1).mean()
        scale = np.linalg.norm(measured - measured.mean(axis=0), axis=1).mean() / max(chord, .001)
        scale = np.clip(scale * (2 if kind == 4 else 1), max(size) * .025, max(size) * 20)
        nominal = dict(kind=kind, scale=scale, center=center, size=size)
        pose = rotation(chart_rays(measured, nominal), world)
    else:
        center = np.asarray(initial["center"])
        scale = initial["scale"]
        pose = np.asarray(initial["pose"])
    # A horizontal shift for a longitude projection is the same degree of
    # freedom as yaw. Likewise the vertical shift of transverse Mercator.
    movable = [] if not free_center else ([1] if kind in (1, 2, 5) else [0] if kind == 6 else [0, 1])
    def make(v):
        origin = center.copy()
        origin[movable] += v[4:] * max(size)
        return dict(kind=kind, size=size, center=origin, scale=scale * np.exp(v[3]),
                    pose=pose @ Rotation.from_rotvec(v[:3]).as_matrix())

    def residual(v):
        chart = make(v)
        delta = chart_pixels(world, chart) - measured
        return np.nan_to_num(delta, nan=1e6, posinf=1e6, neginf=-1e6).ravel()

    bound = [np.pi] * 3 + [2.5] + [1.5] * len(movable)
    v = least_squares(residual, np.zeros(len(bound)), bounds=(-np.array(bound), bound),
                      loss="soft_l1", f_scale=_unit(size), max_nfev=55).x
    chart = make(v)
    return dict(kind=kind, size=size.tolist(), center=chart["center"].tolist(),
                scale=float(chart["scale"]), pose=chart["pose"].tolist())


def _pairs(chart, world, targets, tree, radius):
    """Distinct nearest neighbours on both sides, limited to the target canvas."""
    if not len(world) or not len(targets):
        empty = np.empty(0, dtype=int)
        return empty, empty, np.empty(0)
    predicted = chart_pixels(world, chart)
    ok = np.isfinite(predicted).all(axis=1) & ((predicted >= 0) & (predicted < chart["size"])).all(axis=1)
    inside = np.flatnonzero(ok)
    if not len(inside):
        return inside, inside, np.empty(0)
    dist, closest = tree.query(predicted[inside])
    reverse = cKDTree(predicted[inside]).query(targets)[1]
    paired = (dist < radius) & (reverse[closest] == np.arange(len(inside)))
    return inside[paired], closest[paired], dist[paired]


def _quality(training, errors):
    return dict(training_stars=int(training), holdout_stars=len(errors),
                holdout_median_px=float(np.median(errors)),
                holdout_p95_px=float(np.percentile(errors, 95)))


def _source_stars(photo, points, catalog):
    world = camera_rays(points, np.asarray(photo["size"]), photo["kind"],
                        photo["focal"], np.asarray(photo["params"])) @ photo["orientation"]
    distance, indices = cKDTree(catalog).query(world)
    reverse = cKDTree(world).query(catalog)[1]
    unique = (distance < np.deg2rad(.14)) & (reverse[indices] == np.arange(len(points)))
    source = np.flatnonzero(unique)
    return source, indices[source]


def _pair_frames(rays, first, second):
    """Local orthonormal frames indexed by the separation of two bright stars."""
    a, b = np.meshgrid(np.arange(min(first, len(rays))), np.arange(min(second, len(rays))), indexing="ij")
    x, y = rays[a.ravel()], rays[b.ravel()]
    cosine = (x * y).sum(axis=1).clip(-1, 1)
    angle = np.arccos(cosine)
    keep = np.flatnonzero((angle > .13) & (angle < 1.45))
    keep = keep[np.argsort(angle[keep])]
    x, y = x[keep], y[keep]
    u = y - cosine[keep, None] * x
    u /= np.linalg.norm(u, axis=1)[:, None]
    return np.stack([x, u, np.cross(x, u)], axis=1), angle[keep]


def _pair_poses(chart, stars, sky_basis, angles, tree, cancelled):
    rays = chart_rays(stars[:40], chart)
    basis, target_angles = _pair_frames(rays, 12, 40)
    lower = np.searchsorted(angles, target_angles - .015)
    upper = np.searchsorted(angles, target_angles + .015)
    if not np.any(upper > lower):
        return []
    ti = np.repeat(np.arange(len(basis)), upper - lower)
    si = np.concatenate([np.arange(lo, hi) for lo, hi in zip(lower, upper)])
    proposals = []
    for start in range(0, len(ti), 1600):
        check(cancelled)
        fields = basis[ti[start:start + 1600]].copy()
        catalog = sky_basis[si[start:start + 1600]]
        for parity in (1, -1):
            fields[:, 2] *= parity
            poses = fields.transpose(0, 2, 1) @ catalog
            distances, _ = tree.query(rays[:38] @ poses)
            score = np.exp(-.5 * (distances / np.deg2rad(.75))**2).sum(axis=1)
            for i in np.argsort(score)[-2:]:
                proposals.append((score[i], poses[i]))
    unique = []
    for score, pose in sorted(proposals, key=lambda v: -v[0]):
        if not any(np.linalg.norm(pose - other) < .04 for other in unique):
            unique.append(pose)
        if len(unique) == 3:
            break
    return unique


def _scale_trials(size, targets, kinds):
    width = max(size)
    radius = np.percentile(np.linalg.norm(targets[:100] - (size - 1) / 2, axis=1), 95)
    # For a stereographic hemisphere the horizon radius is one chart scale.
    # A cropped field gets further focal trials independent of this estimate.
    nominal = {4: max(radius * 1.08, width / 16), 2: width / (2 * np.pi),
               1: width / (2 * np.pi), 5: width / (2 * np.pi),
               6: width / 3, 0: width / 2}
    for factor in (1, 1.035, .966, 1.075, .925, 1.15, .86, 1.35, .70, 1.7, 2.2, 3., 4.5):
        for kind in kinds:
            yield kind, nominal[kind] * factor


def _global_seed(size, targets, catalog, mag, train, kinds, cancelled):
    """Identify bright all-sky pairs, then require a consensus of other stars.

    The panorama can have more visible constellations than the meteor frame.
    A source-only asterism can therefore be outnumbered in its brightest peaks.
    """
    order = np.argsort(mag)
    ids = order[train[order] & (mag[order] < 3.4)]
    vote_ids = np.flatnonzero(train & (mag < 4.0))
    if len(ids) < 5 or len(vote_ids) < 12:
        return []
    basis, angles = _pair_frames(catalog[ids], 35, len(ids))
    tree = cKDTree(catalog[vote_ids])
    stars = targets[:600]
    target_tree = cKDTree(stars)
    unit = _unit(size)
    for kind, scale in _scale_trials(size, targets, kinds):
        chart = dict(kind=kind, size=size.tolist(), center=((size - 1) / 2).tolist(), scale=scale)
        for pose in _pair_poses(chart, targets, basis, angles, tree, cancelled):
            initial = {**chart, "pose": pose}
            i, j, d = _pairs(initial, catalog[vote_ids], stars, target_tree, 4 * unit)
            if len(i) < 10 or (d < 2 * unit).sum() < 6:
                continue
            used = set(range(min(len(targets), 40))).union(j)
            fit = _fit(kind, size, catalog[vote_ids[i]], stars[j], initial)
            i, j, d = _pairs(fit, catalog[vote_ids], stars, target_tree, 2.2 * unit)
            if len(i) >= 12 and _excess(fit, catalog[vote_ids], stars, target_tree, 2.2 * unit, d) >= 5:
                return [(catalog[vote_ids[i]], stars[j], used.union(j))]
    return []


def _excess(chart, world, stars, tree, radius, distances):
    """Compare with shifted catalogs in the same sky and terrain density."""
    def score(d):
        return np.maximum(0, 1 - (d / radius)**2).sum()

    controls = []
    for offset in ((8, 5), (-5, 8), (-8, -5), (5, -8)):
        displaced = {**chart, "center": np.asarray(chart["center"]) + np.asarray(offset) * radius}
        _, _, d = _pairs(displaced, world, stars, tree, radius)
        controls.append(score(d))
    observed = score(distances)
    background = np.mean(controls)
    return (observed - background) / max(1., np.sqrt(background), np.std(controls))


def _select_chart(size, seeds, catalog, mag, hip, targets, kinds, cancelled):
    if not seeds:
        return None
    train = hip % 4 != 0
    unit = _unit(size)
    stages = [(np.flatnonzero(train & (mag < m)), targets[:n], cKDTree(targets[:n]), r * unit)
              for m, n, r in ((4., 450, 5.), (4.5, 700, 3.5), (4.8, 1000, 2.6), (5.3, 1500, 2.1))]
    # Holdout association uses only the brighter target peaks, over the whole
    # canvas. Exclude every target that appeared in that chart's training set.
    held = np.flatnonzero(~train & (mag < 4.8))
    verified = []
    for kind in kinds:
        check(cancelled)
        bright, sparse, sparse_tree, radius = stages[0]
        best = None
        for world, pixels, used in seeds:
            initial = _fit(kind, size, world, pixels)
            i, j, d = _pairs(initial, catalog[bright], sparse, sparse_tree, radius)
            score = np.maximum(0, 1 - (d / radius)**2).sum()
            if best is None or score > best[0]:
                best = score, initial, used
        _, chart, seed_indices = best
        used = set(seed_indices)
        for ids, stars, tree, radius in stages:
            check(cancelled)
            i, j, d = _pairs(chart, catalog[ids], stars, tree, radius)
            if len(i) < 12:
                break
            used.update(j)
            chart = _fit(kind, size, catalog[ids[i]], stars[j], chart)
        else:
            available = np.array([i for i in range(min(900, len(targets))) if i not in used], dtype=int)
            if len(available) < 5:
                continue
            hold_stars = targets[available]
            tree = cKDTree(hold_stars)
            radius = 2.6 * unit
            h, j, d = _pairs(chart, catalog[held], hold_stars, tree, radius)
            if len(h) < 5 or np.median(d) > 1.55 * unit:
                continue
            excess = _excess(chart, catalog[held], hold_stars, tree, radius, d)
            if excess >= 3.3:
                score = np.maximum(0, 1 - (d / radius)**2).sum()
                quality = _quality(len(i), d)
                quality["excess_sigma"] = float(excess)
                chart["fit_peak_indices"] = sorted(map(int, used))
                verified.append((score, chart, quality))
    if verified:
        verified.sort(key=lambda row: row[0], reverse=True)
        score, chart, quality = verified[0]
        if len(verified) > 1:
            next_score, _, next_quality = verified[1]
            if (score - next_score < max(1., .04 * score)
                    and abs(quality["holdout_median_px"] - next_quality["holdout_median_px"]) < .20 * unit):
                raise ValueError(tr("重叠星区不足以区分外部全景的候选投影，请选择覆盖更广星区的流星照片。"))
        chart["verification"] = quality
        return chart
    return None


def discover(size, targets, catalog, mag, hip, frame_ids, cancelled):
    """Fit projection families to catalog directions, reserving HIP % 4 == 0."""
    size = np.asarray(size, dtype=float)
    training = hip % 4 != 0
    ordered = frame_ids[np.argsort(mag[frame_ids])]
    seed_ids = ordered[training[ordered]][:160]
    if len(seed_ids) < 12 or len(targets) < 17:
        raise ValueError(_NO_MATCH)
    kinds = (4, 0, 2, 1, 5, 6) if size[0] / size[1] <= 1.3 else (2, 1, 5, 0, 6, 4)
    seeds = _triangle_seeds(catalog[seed_ids], targets[:200], size, cancelled)
    chart = _select_chart(size, seeds, catalog, mag, hip, targets, kinds, cancelled)
    if chart is None:
        seeds = _global_seed(size, targets, catalog, mag, training, kinds, cancelled)
        chart = _select_chart(size, seeds, catalog, mag, hip, targets, kinds, cancelled)
    if chart is None:
        raise ValueError(_NO_MATCH)
    return chart


def _correct_photo(model, points, measured, quality_ids):
    """Allow a small smooth lens/blend residual only if training CV improves."""
    if len(points) < 48:
        return
    chart = model["chart"]
    predicted = forward(points, model)
    basis = correction_basis(predicted, chart)
    delta = measured - predicted
    test = quality_ids % 3 == 0
    if test.sum() < 8 or (~test).sum() < 24 or np.linalg.cond(basis[~test]) > 150:
        return

    def fit(use):
        start = np.zeros(12)
        return least_squares(lambda c: (basis[use] @ c.reshape(6, 2) - delta[use]).ravel(), start,
                             loss="soft_l1", f_scale=.6 * _unit(chart["size"])).x.reshape(6, 2)

    before = np.linalg.norm(delta[test], axis=1)
    after = np.linalg.norm(delta[test] - basis[test] @ fit(~test), axis=1)
    if np.median(after) > .8 * np.median(before) or np.percentile(after, 90) >= np.percentile(before, 90):
        return
    correction = fit(np.ones(len(test), bool))
    # Reject polynomials that extrapolate strongly away from the trace stars.
    corners = np.array([[u, v] for u in np.linspace(0, chart["size"][0], 5)
                        for v in np.linspace(0, chart["size"][1], 5)])
    if np.linalg.norm(correction_basis(corners, chart) @ correction, axis=1).max() <= 12 * _unit(chart["size"]):
        model["correction"] = correction.tolist()


def verify_frame(photo, points, seeds, chart, targets, catalog, mag, hip, source, ids):
    unit = _unit(chart["size"])
    model = dict(camera=photo, chart=chart)
    hold = hip[ids] % 4 == 0
    stars = targets[:1000]
    tree = cKDTree(stars)
    train = np.flatnonzero(~hold & (mag[ids] < 5.3))
    i, train_target, _ = _pairs(chart, catalog[ids[train]], stars, tree, 2.3 * unit)
    train = train[i]
    used = set(chart.get("fit_peak_indices", ())).union(train_target)
    available = [i for i in range(len(stars)) if i not in used]
    test_stars = stars[available]
    reserved = np.flatnonzero(hold & ~np.isin(ids, seeds) & (mag[ids] < 4.8))
    world = catalog[ids[reserved]]
    test_tree = cKDTree(test_stars)
    i, j, d = _pairs(chart, world, test_stars, test_tree, 2.6 * unit)
    h = reserved[i]
    measured = test_stars[j]
    if len(train) < 10 or len(h) < 5:
        raise ValueError(tr("外部全景重叠星场的共同星点不足（拟合星 {v0} 颗，独立核对星 {v1} 颗）。", v0=len(train), v1=len(h)))
    _correct_photo(model, points[source[train]], stars[train_target], hip[ids[train]])
    predicted = forward(points[source[h]], model)
    errors = np.linalg.norm(measured - predicted, axis=1)
    excess = _excess(chart, world, test_stars, test_tree, 2.6 * unit, d)
    if (excess < 3.1 or not np.isfinite(errors).all() or np.median(errors) > 1.6 * unit
            or np.percentile(errors, 95) > 3 * unit):
        raise ValueError(tr("外部全景的 {v0} 颗独立星核对未通过，无法可靠对齐。", v0=len(h)))
    model["original_pairs"] = [
        dict(hip=int(hip[ids[t]]), source=points[source[t]].tolist(), canvas=xy.tolist())
        for t, xy in zip(train, stars[train_target])]
    model["holdout"] = [
        dict(hip=int(hip[ids[t]]), source=points[source[t]].tolist(), target=xy.tolist(), predicted=p.tolist())
        for t, xy, p in zip(h, measured, predicted)]
    model["seed_hip"] = hip[seeds].astype(int).tolist()
    metrics = _quality(len(train), errors)
    metrics["excess_sigma"] = float(excess)
    return model, metrics


def solve(path, record, cancelled, progress):
    check(cancelled)
    before = signature(record["image"])
    if before != record["image_signature"]:
        raise ValueError(tr("外部全景 TIFF 已变化，请重新选择底图。"))
    progress(tr("正在识别流星照片中的星表恒星"))
    photo, points, seeds = solve_photo(path, cancelled)
    check(cancelled)
    targets, size = external_peaks(record["image"], cancelled, limit=2500)
    if size.tolist() != record["size"] or len(targets) < 17:
        raise ValueError(tr("外部全景的有效天空星点不足或尺寸已变化，无法可靠定位。"))
    table = engine().star_table
    catalog = table[:, 2:5].astype(float)
    hip = engine().star_catalog_IDs.reshape(-1)
    source, ids = _source_stars(photo, points, catalog)
    chart = verified_chart(record)
    if chart is None:
        progress(tr("正在由共同星点识别外部全景投影"))
        chart = discover(size, targets, catalog, table[:, 5], hip, ids, cancelled)
        chart["image_signature"] = before
    progress(tr("正在外部全景上独立核对留出星"))
    model, metrics = verify_frame(photo, points, seeds, chart, targets, catalog, table[:, 5], hip, source, ids)
    check(cancelled)
    if signature(record["image"]) != before:
        raise ValueError(tr("定位期间外部全景 TIFF 已变化，请重新选择底图。"))
    return model, metrics, chart
