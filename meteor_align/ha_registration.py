"""Register H-alpha photographs to immutable, zero-based TIFF pixel centres."""
from .i18n import tr
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
import hashlib
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree

from . import analysis_cache, stitch_meteor
from .centroids import native_star_tile
from .image_input import validate_page
from .performance import workers
from .project import signature
from .stitch_stars import check


@dataclass
class _Target:
    path: Path
    size: tuple
    record: object = None
    chart: object = None
    pitch: float = 1.
    offset: tuple = (0., 0.)
    field: object = None
    stars: object = None
    patterns: object = None


def prepare_target(base_path, stitch_record=None, cancelled=lambda: False):
    """Bind geometry to the actual TIFF. Star measurement is lazy for manual recovery."""
    from .target_sky import coordinates
    check(cancelled)
    path = Path(base_path)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        validate_page(page)
        target = _Target(path, (page.imagewidth, page.imagelength), stitch_record)
    if stitch_record is not None:
        if signature(stitch_record['image']) != stitch_record['image_signature']:
            raise ValueError(tr("已采用底图发生变化，请重新选择工程底图。"))
        chart, pto, _ = stitch_meteor.geometry(stitch_record)
        target.chart = chart
        target.pitch, offset = coordinates(pto.read_bytes(), target.size)
        target.offset = tuple(offset)
    return target


def _parallel_tiles(tiles, count, cancelled):
    """Bound live tile copies and keep raster order independent of completion order."""
    chunks = []
    pending = {}
    try:
        pool = ProcessPoolExecutor(max_workers=count)
    except OSError:
        return None
    with pool:
        for tile in tiles:
            try:
                future = pool.submit(native_star_tile, *tile)
            except OSError:
                return None
            pending[future] = len(chunks)
            chunks.append(None)
            if len(pending) == count:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    chunks[pending.pop(future)] = future.result()
        for future, index in pending.items():
            check(cancelled)
            chunks[index] = future.result()
    return chunks


def _catalog(pixels, cancelled, limit):
    """Measure at native pitch. Consume tiles in raster order for stable brightness ties."""
    height, width = pixels.shape[:2]
    step, halo = 1024, 24
    tile_count = ((height+step-1)//step)*((width+step-1)//step)
    per_tile = min(500, max(16, (limit+tile_count-1)//tile_count))

    def tiles():
        for top in range(0, height, step):
            for left in range(0, width, step):
                check(cancelled)
                x0, y0 = max(0, left-halo), max(0, top-halo)
                yield (pixels[y0:top+step+halo, x0:left+step+halo], (x0, y0),
                       (left, top, left+step, top+step), per_tile)

    # SEP holds Python's interpreter lock during deblending. On large frames
    # give each process only one overlapping tile at a time, never the panorama.
    count = workers(bytes_per_job=256*1024**2, limit=6) if tile_count >= 16 else 1
    chunks = None
    if count > 1:
        try:
            chunks = _parallel_tiles(tiles(), count, cancelled)
        except BrokenProcessPool:
            # Restricted or low-resource Windows sessions can deny process creation.
            check(cancelled)
    if chunks is None:
        chunks = [native_star_tile(*tile) for tile in tiles()]
    check(cancelled)
    chunks = [chunk for chunk in chunks if chunk is not None]
    if not chunks:
        return np.empty((0, 2))
    detections = np.concatenate(chunks)
    ranked = np.argsort(-detections[:, 2], kind="stable")[:limit]
    return detections[ranked, :2]


def _measured_catalog(path, size, role, cancelled):
    """Cache only native star measurements. Each registration fits and checks its own model."""
    import sep
    from .ha_image import _open
    limit = 1600 if role == 'ha' else 32000
    before = signature(path)
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            check(cancelled)
            digest.update(block)
    kind = 'ha-stars-' + role
    key = ('native-stars-v2', digest.hexdigest(), tuple(size), limit, sep.__version__, cv2.__version__)
    try:
        points = analysis_cache.get(kind, path, key)
    except (BadZipFile, EOFError):
        points = None
    valid = (points is not None and points.dtype == np.float64 and points.ndim == 2
             and points.shape[1] == 2 and len(points) <= limit
             and np.isfinite(points).all() and ((points >= 0) & (points < size)).all())
    if not valid:
        with _open(path, role) as (pixels, _):
            if role == 'ha' and pixels.ndim == 3 and pixels.shape[2] >= 3:
                # Red + alpha for RGBA, red alone for RGB.
                pixels = pixels[..., ::3] if pixels.shape[2] == 4 else pixels[..., 0]
            points = _catalog(pixels, cancelled, limit)
    check(cancelled)
    if signature(path) != before:
        raise ValueError(tr("星点测量期间输入图像已改变，请重试。"))
    if not valid:
        analysis_cache.put(kind, path, key, points)
    return points


def _target_catalog(target, cancelled):
    if target.stars is None:
        target.stars = _measured_catalog(target.path, target.size, 'base', cancelled)
    return target.stars


def _patterns(points):
    """Scale/rotation invariant asterisms: record two stars relative to a third star."""
    if len(points) < 8:
        raise ValueError(tr("可辨星点不足，请补选至少 8 对分散的同名星。"))
    neighbors = cKDTree(points).query(points, k=7)[1][:, 1:]
    offsets = points[neighbors] - points[:, None]
    ids = np.asarray(list(combinations(range(6), 3)))
    v = offsets[:, ids[:, 2]]
    u = offsets[:, ids[:, :2]]
    den = (v*v).sum(axis=-1)
    den = np.maximum(den, .001)
    along = (u*v[:, :, None]).sum(axis=-1)/den[:, :, None]
    across = (u[..., 1]*v[:, :, None, 0] - u[..., 0]*v[:, :, None, 1])/den[:, :, None]
    desc = np.concatenate((along, across), axis=2)
    valid = (np.max(abs(across), axis=2) > .16) & (den > 64)
    return desc[valid], np.nonzero(valid)[0]


def _seed_candidates(source, target, cancelled):
    tp = _target_catalog(target, cancelled)
    if target.patterns is None:
        # Two brightness cuts tolerate a different number of detected faint stars.
        patterns = []
        for subset in (tp, tp[:len(tp)//2]):
            check(cancelled)
            if len(subset) >= 8:
                desc, ids = _patterns(subset)
                if len(desc):
                    patterns.append((cKDTree(desc), ids))
        target.patterns = patterns
    all_votes = []
    for subset in (source, source[:len(source)//2]):
        if len(subset) < 8:
            continue
        desc, ids = _patterns(subset)
        for tree, index in target.patterns:
            check(cancelled)
            distance, neighbor = tree.query(desc, k=3, distance_upper_bound=.055)
            for rank in range(3):
                valid = np.isfinite(distance[:, rank])
                all_votes.append(ids[valid]*len(tp) + index[neighbor[valid, rank]])
    if not all_votes:
        raise ValueError(tr("底图缺少可用的星群。"))
    pairs, votes = np.unique(np.concatenate(all_votes), return_counts=True)
    order = np.argsort(-votes, kind="stable")
    order = order[votes[order] >= 2][:300]
    a, b = np.divmod(pairs[order], len(tp))
    if len(a) >= 6:
        matrix, inliers = cv2.estimateAffine2D(source[a], tp[b], ransacReprojThreshold=4,
                                               maxIters=6000, confidence=.999)
        if matrix is not None:
            support = np.unique(a[inliers.ravel().astype(bool)]).size
            H = np.vstack((matrix, [0., 0., 1.]))
            others = np.linalg.norm(_apply(H, source[a])-tp[b], axis=1) > 15.
            if support >= 6 and others.sum() >= max(6, .75*support):
                other, mask = cv2.estimateAffine2D(source[a[others]], tp[b[others]], ransacReprojThreshold=4,
                                                  maxIters=6000, confidence=.999)
                if other is not None and np.unique(a[others][mask.ravel().astype(bool)]).size >= max(6, .75*support):
                    return [H, np.vstack((other, [0., 0., 1.]))]
            if support >= 6:
                return [H]
    raise ValueError(tr("未找到可靠的重叠星群，请在两图补选同名星。"))


def _apply(matrix, points):
    hom = np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix).T
    with np.errstate(divide='ignore', invalid='ignore'):
        return hom[:, :2] / hom[:, 2:]


def _correspond(source, target, prediction, radius):
    finite = np.flatnonzero(np.isfinite(prediction).all(axis=1))
    if not len(finite):
        return source[:0], target[:0]
    d, nearest = cKDTree(target).query(prediction[finite], k=2)
    reverse = cKDTree(prediction[finite]).query(target)[1]
    good = (d[:, 0] < radius) & (d[:, 0] < .65*d[:, 1]) & (reverse[nearest[:, 0]] == np.arange(len(finite)))
    return source[finite[good]], target[nearest[good, 0]]


def _spread(points, extent, minimum):
    if len(points) < 3:
        return False
    norm = np.asarray(points, dtype=np.float64) / np.maximum(extent, 1)
    return cv2.contourArea(cv2.convexHull(norm.astype('float32'))) >= minimum


def _holdout(points):
    # Reserve stars from all four quadrants of the measured field before seeding.
    middle = np.median(points, axis=0)
    group = (points[:, 0] >= middle[0]).astype(int) + 2*(points[:, 1] >= middle[1])
    hold = np.zeros(len(points), bool)
    for quadrant in range(4):
        part = np.flatnonzero(group == quadrant)
        if len(part) >= 2:
            hold[part[1::4]] = True
    return hold


def _basis(points, center, scale):
    x, y = ((points-center)/scale).T
    r2 = x*x+y*y
    return np.column_stack((np.ones(len(x)), x, y, x*x, x*y, y*y, x*r2, y*r2))


def _plane_model(a, b, size, *, robust):
    method = cv2.RANSAC if robust else 0
    H, mask = cv2.findHomography(a, b, method, 3.)
    if H is None or np.linalg.matrix_rank(H) != 3:
        raise ValueError(tr("无法拟合稳定的星场投影。"))
    keep = mask.ravel().astype(bool)
    if keep.sum() < (12 if robust else 4) or not _spread(a[keep], size, .07):
        raise ValueError(tr("匹配星点过少或集中在局部，请在重叠区四周补点。"))
    # Residual distortion uses the same training pairs in both directions.
    # Reserve the independent set entirely for final acceptance.
    if robust:
        coarse = np.linalg.norm(_apply(H, a)-b, axis=1)
        keep |= coarse < 8.
    a, b = a[keep], b[keep]
    H, _ = cv2.findHomography(a, b, 0)
    if H is None or np.linalg.matrix_rank(H) != 3:
        raise ValueError(tr("无法拟合稳定的星场投影。"))
    inv = np.linalg.inv(H)
    model = dict(kind='plane', H=H.tolist(), inverse=inv.tolist(), size=list(size))
    center = b.mean(axis=0)
    scale = max(np.ptp(b, axis=0))
    if len(b) >= 24:
        basis = _basis(b, center, scale)
        residual = a - _apply(inv, b)
        coeff = np.linalg.lstsq(basis, residual, rcond=None)[0]
        # Select curvature on training evidence, accounting for the added coefficients.
        if (np.linalg.cond(basis) < 300 and np.mean(residual**2) > .12**2
                and np.mean((residual-basis@coeff)**2) < .55*np.mean(residual**2)):
            model.update(center=center.tolist(), scale=float(scale), distortion=coeff.tolist())
    corners = np.array([[0,0], [size[0]-1,0], [0,size[1]-1], np.asarray(size)-1])
    divisor = corners@H[2,:2]+H[2,2]
    if np.min(divisor)*np.max(divisor) <= 0:
        raise ValueError(tr("投影奇点穿过素材，请检查点序。"))
    edges = _apply(H, corners)
    pad = np.ptp(edges, axis=0)*.20 + 5
    model['bounds'] = [*(edges.min(0)-pad), *(edges.max(0)+pad)]
    return model, len(a)


def _manual_pairs(pairs, size, target_size):
    try:
        source = np.asarray([p['source'] for p in pairs], dtype=float)
        target = np.asarray([p['target'] for p in pairs], dtype=float)
    except (KeyError, ValueError, TypeError) as ex:
        raise ValueError(tr("手工星点需要成对的素材与底图坐标。")) from ex
    if source.shape != (len(source), 2) or target.shape != source.shape or len(source) < 8:
        raise ValueError(tr("请至少补选 8 对分散的同名星。"))
    for p, extent in ((source, size), (target, target_size)):
        if not np.isfinite(p).all() or (p < 0).any() or (p > np.asarray(extent)-1).any():
            raise ValueError(tr("点选坐标超出图像。"))
        if np.min(cKDTree(p).query(p, k=2)[0][:, 1]) < 2:
            raise ValueError(tr("星点重复或距离过近。"))
    return source, target


def _errors(model, a, b):
    sx, sy = inverse_map(model, b[:, 0], b[:, 1])
    # Convert source residuals to actual target pixels at the measured location.
    dx = _apply(model['H'], a+[1,0]) - _apply(model['H'], a)
    dy = _apply(model['H'], a+[0,1]) - _apply(model['H'], a)
    return np.linalg.norm((sx-a[:,0])[:,None]*dx + (sy-a[:,1])[:,None]*dy, axis=1)


def _predict(model, source):
    ideal = _apply(model['H'], source)
    guess = ideal
    if 'distortion' in model:
        for _ in range(2):
            distorted = _apply(model['inverse'], guess)
            distorted += _basis(guess, model['center'], model['scale']) @ model['distortion']
            guess = guess + ideal - _apply(model['H'], distorted)
    return guess


def _native_chart(target):
    return {**target.chart, 'size': list(target.size), 'scale': target.chart['scale']/target.pitch,
            'center': ((np.asarray(target.chart['center'])-target.offset)/target.pitch).tolist()}


def _shared_stars(reference, candidate):
    """Return candidate source stars measured by both solutions, rejecting conflicting identities."""
    a, b = reference[:2]
    other_a, other_b = candidate[:2]
    distance, index = cKDTree(a).query(other_a)
    common = distance < 1.
    if np.any(np.linalg.norm(b[index[common]] - other_b[common], axis=1) >= 3.):
        raise ValueError(tr("底图中出现多个可能的星群位置，请手工指定重叠区。"))
    return other_a[common]


def _polynomial_prediction(a, b, degree):
    """Fit in centred coordinates so a local patch can guide the next search."""
    center = a.mean(axis=0)
    scale = np.maximum(a.std(axis=0), 1.)

    def basis(xy):
        x, y = ((xy-center)/scale).T
        return np.column_stack([x**i * y**(d-i) for d in range(degree+1) for i in range(d+1)])

    design = basis(a)
    if len(a) < 2*design.shape[1] or np.linalg.cond(design) > 500:
        return None
    coefficients = np.linalg.lstsq(design, b, rcond=None)[0]
    return lambda xy: basis(xy) @ coefficients


def _check_field_coverage(source, held, size, target_size, predict):
    """Require independent evidence in each populated part of the predicted overlap."""
    projected = predict(source)
    inside = ((projected >= 0) & (projected < target_size)).all(axis=1)
    # Small images have fewer disjoint measurement windows.
    bins = min(4, max(2, int(min(size)//500)))
    extent = ((0, size[0]), (0, size[1]))
    def counts(points):
        return np.histogram2d(*points.T, bins=bins, range=extent)[0]
    if np.any((counts(source[inside]) >= 6) & (counts(held) == 0)):
        raise ValueError(tr("重叠区部分区域缺少独立核对星，请在该区域补选同名星。"))


def _select_verified_seed(candidates, source_path, target, train, size, cancelled):
    """Compare measured identities at the same source stars in each candidate."""
    from .ha_neighborhood import verified_pairs

    ambiguous = tr("底图中出现多个可能的星群位置，请手工指定重叠区。")
    probes = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [.5, .5]]) * (np.asarray(size)-1)
    projected = [_apply(matrix, probes) for matrix in candidates]
    for first, second in combinations(projected, 2):
        # Every corner and the centre must stay within a fraction of the narrower field.
        span = min(np.linalg.norm(field[end]-field[0]) for field in (first, second) for end in (1, 2))
        if np.max(np.linalg.norm(first-second, axis=1)) > .5*span:
            raise ValueError(ambiguous)
    solutions = []
    for matrix in candidates:
        check(cancelled)
        controls = verified_pairs(source_path, target.path, lambda xy: _apply(matrix, xy),
                                  train, cancelled, expand=True)
        a, b = controls[:2]
        prediction = None
        if target.chart is not None and len(a) >= 8 and not _spread(a, size, .2):
            # A local affine approximation covers only part of a wide panorama.
            # Project the confirmed training stars through the adopted sky chart.
            try:
                camera, _ = stitch_meteor.fit_camera_candidate(
                    a, b, size, _native_chart(target), holdout=_holdout(a), estimate_focal=True)
            except ValueError:
                pass
            else:
                prediction = lambda xy: stitch_meteor.forward(xy, camera)
        elif target.chart is None and len(a) >= 12 and not _spread(a, size, .2):
            prediction = _polynomial_prediction(a, b, 2)
        if prediction is not None:
            expanded = verified_pairs(source_path, target.path, prediction, train, cancelled, expand=True)
            shared = _shared_stars(controls, expanded)
            if len(expanded[0]) > len(a) and len(shared) >= 6:
                controls = expanded
        solutions.append((matrix, controls))
    solutions.sort(key=lambda solution: len(solution[1][0]), reverse=True)
    _, best = solutions[0]
    a = best[0]
    if len(a) < 12 or not _spread(a, size, .07):
        raise ValueError(ambiguous)
    for _, controls in solutions[1:]:
        common = _shared_stars(best, controls)
        if len(controls[0]) >= 6 and (len(common) < 6 or not _spread(common, size, .035)):
            raise ValueError(ambiguous)
    if target.chart is None:
        # Compatible seeds may cover complementary parts of a curved field.
        # Combine only training identities, then remeasure the complete image.
        a, b = best[:2]
        for _, controls in solutions[1:]:
            extra = cKDTree(a).query(controls[0])[0] >= 1.
            a = np.vstack((a, controls[0][extra]))
            b = np.vstack((b, controls[1][extra]))
        if len(a) > 1.1*len(best[0]):
            prediction = _polynomial_prediction(a, b, 4)
            if prediction is not None:
                expanded = verified_pairs(source_path, target.path, prediction, train, cancelled, expand=True)
                common = _shared_stars((a, b), expanded)
                if len(common) >= .9*len(a) and len(expanded[0]) >= len(best[0]):
                    return solutions[0][0], expanded
                raise ValueError(ambiguous)
    return solutions[0]


def _match_stars(source, size, target, cancelled, source_path):
    if len(source) < 18:
        raise ValueError(tr("Hα 中可辨星点不足，请补选同名星。"))
    hold = _holdout(source)
    train = source[~hold]

    candidates = _seed_candidates(train, target, cancelled)
    if len(candidates) > 1:
        _, controls = _select_verified_seed(candidates, source_path, target, train, size, cancelled)
        a, b, aa, bb = controls
        if len(aa) < max(5, .16*min(len(a), len(source[hold]))):
            raise ValueError(tr("重叠区没有足够独立核对星。"))
        return None, len(a), a, b, aa, bb, controls
    model = dict(H=candidates[0])
    for radius in (12., 7.):
        check(cancelled)
        a, b = _correspond(train, target.stars, _predict(model, train), radius)
        if len(a) < 12:
            raise ValueError(tr("重叠星场可靠对应不足，请补选同名星。"))
        model, fitted = _plane_model(a, b, size, robust=True)
    # Remove training endpoints from the validation candidates.
    dist = cKDTree(b).query(target.stars)[0]
    available = target.stars[dist > .1]
    if len(available) < 8:
        raise ValueError(tr("重叠区没有足够独立核对星。"))
    aa, bb = _correspond(source[hold], available, _predict(model, source[hold]), 8.)
    # The independent sources and their measured target endpoints did not enter the fit.
    if len(aa) < max(5, .16*min(len(a), len(source[hold]))):
        raise ValueError(tr("独立核对星不足，请在重叠区补点。"))
    return model, fitted, a, b, aa, bb, None


def _refine(source_path, target, size, predict, seeds, limit, cancelled, controls=None):
    from .ha_local_warp import fit_local_warp, InsufficientCoverage
    from .ha_neighborhood import verified_pairs

    if controls is None:
        controls = verified_pairs(source_path, target.path, predict, seeds, cancelled,
                                  expand=target.record is None)
    try:
        return fit_local_warp(predict, size, target.size, *controls, limit, cancelled)
    except InsufficientCoverage:
        # Sparse fields can still be accepted by the original independent-star checks.
        return None


def _relative(source_path, source, size, target, cancelled, pairs):
    manual = pairs is not None
    if manual:
        a, b = _manual_pairs(pairs, size, target.size)
        hold = _holdout(a)
        if hold.sum() < 3 or (~hold).sum() < 4:
            raise ValueError(tr("同名星分布太集中，请在四周补点。"))
        model, fitted = _plane_model(a[~hold], b[~hold], size, robust=False)
        aa, bb = a[hold], b[hold]
    else:
        model, fitted, a, b, aa, bb, controls = _match_stars(source, size, target, cancelled, source_path)
        if controls is not None:
            prediction = _polynomial_prediction(a, b, 4)
            if prediction is not None:
                _check_field_coverage(source, aa, size, target.size, prediction)
                refined = _refine(source_path, target, size, prediction, a, 2.5, cancelled, controls)
                if refined is not None:
                    return refined
            model, fitted = _plane_model(a, b, size, robust=True)
        refined = _refine(source_path, target, size, lambda xy: _predict(model, xy),
                          np.vstack((a, aa)), 2.5, cancelled, controls)
        if refined is not None:
            return refined
    errors = _errors(model, aa, bb)
    if (not _spread(aa, size, .035) or not np.isfinite(errors).all()
            or np.percentile(errors, 95) > 2.5):
        if manual and _spread(aa, size, .035):
            prediction = _polynomial_prediction(a[~hold], b[~hold], 4)
            if prediction is not None:
                from .ha_local_warp import fit_local_warp
                return fit_local_warp(prediction, size, target.size, a[~hold], b[~hold], aa, bb, 2.5, cancelled)
        raise ValueError(tr("独立星点分布或残差未通过，请检查点序或增加同名星。"))
    return model, dict(method='manual_stars' if manual else 'relative_stars', fit_inliers=fitted,
                       holdout_stars=len(aa), holdout_median_px=float(np.median(errors)),
                       holdout_p95_px=float(np.percentile(errors, 95)))


def register(source_path, target, cancelled=lambda: False, pairs=None):
    """Return a serializable mapping and per-photograph validation metrics."""
    from .ha_image import ha_size
    check(cancelled)
    size = list(ha_size(source_path))
    if pairs is None:
        points = _measured_catalog(source_path, size, 'ha', cancelled)
    else:
        points = None
    if target.record is None:
        return _relative(source_path, points, size, target, cancelled, pairs)
    if pairs is None:
        # A narrow field can contain too few catalog stars for a blind sky solve.
        # In that case fit the camera to the adopted projection via observed native stars.
        try:
            if target.field is None:
                target.field = stitch_meteor.prepare(target.record, cancelled, lambda msg: None)
            sphere, metrics = stitch_meteor.solve(source_path, target.field, cancelled,
                                                  measurements=(points, np.asarray(size)))
            candidate = _sphere_candidate(sphere, metrics, size, target.pitch, target.offset, 'project_catalog')

            def catalog_pixels(xy):
                return (stitch_meteor.forward(xy, sphere) - target.offset) / target.pitch

            # Catalog identity and lens geometry establish a search region. Judge
            # final precision on native pixels after measuring the local stars.
            refined = _refine(source_path, target, size, catalog_pixels, points, 3., cancelled)
            return refined if refined is not None else _accept_sphere(candidate)
        except (ValueError, FileNotFoundError):
            check(cancelled)
            stitch_meteor.geometry(target.record)
        _, _, a, b, aa, bb, controls = _match_stars(points, size, target, cancelled, source_path)
        hold = np.arange(len(a)+len(aa)) >= len(a)
        a, b = np.vstack((a,aa)), np.vstack((b,bb))
        method = 'project_relative_stars'
    else:
        a, b = _manual_pairs(pairs, size, target.size)
        hold = _holdout(a)
        method = 'project_manual_stars'
    # Express the same PTO chart in native output coordinates, including Hugin crop rounding.
    chart = _native_chart(target)
    if pairs is None:
        sphere, metrics = stitch_meteor.fit_camera_candidate(a, b, size, chart, holdout=hold, estimate_focal=True)
        refined = _refine(source_path, target, size, lambda xy: stitch_meteor.forward(xy, sphere),
                          a, 3., cancelled, controls)
        if refined is not None:
            return refined
        if metrics['holdout_p95_px'] > 3*chart['size'][0]/1600:
            raise ValueError(tr("星群复核覆盖不足，初步投影核对星 P95 为 {v0:.2f} 像素。请补选同名星。", v0=metrics['holdout_p95_px']))
    else:
        sphere, metrics = stitch_meteor.manual_fit(a, b, size, chart, holdout=hold, estimate_focal=True)
    return _accept_sphere(_sphere_candidate(sphere, metrics, size, 1., (0., 0.), method))


def _sphere_candidate(sphere, metrics, size, pitch, offset, method):
    held = np.asarray([p['source'] for p in sphere['holdout']])
    if not _spread(held, size, .02):
        raise ValueError(tr("独立核对星过于集中，请在重叠区四周补点。"))
    metrics = {**metrics, 'method':method}
    for key in ('holdout_p95_px', 'holdout_median_px'):
        metrics[key] /= pitch
    if 'residuals_px' in metrics:
        metrics['residuals_px'] = (np.asarray(metrics['residuals_px'])/pitch).tolist()
    model = dict(kind='sphere', camera=sphere['camera'], chart=sphere['chart'],
                 correction=sphere.get('correction'), pitch=pitch, offset=list(offset))
    # Check that the fitted lens stays invertible over its entire frame before adoption.
    _sphere_inverse(np.asarray([sphere['chart']['center']]), model)
    return model, metrics


def _accept_sphere(candidate):
    _, metrics = candidate
    if not np.isfinite(metrics['holdout_p95_px']) or metrics['holdout_p95_px'] > 3.:
        raise ValueError(tr("原尺寸画布独立核对星残差超过 3 像素，请在重叠区补点。"))
    return candidate


def _sphere_inverse(points, model):
    chart, camera = model['chart'], model['camera']
    measured = points*model['pitch'] + model['offset']
    xy = measured
    coeff = model.get('correction')
    valid = np.ones(len(points), bool)
    if coeff is not None:
        for _ in range(6):
            xy = measured - stitch_meteor.correction_basis(xy, chart) @ coeff
        mismatch = xy + stitch_meteor.correction_basis(xy, chart) @ coeff - measured
        valid &= np.linalg.norm(mismatch, axis=1) < .05*model['pitch']
    rays = stitch_meteor.chart_rays(xy, chart) @ np.asarray(camera['orientation']).T
    size, params = np.asarray(camera['size']), np.asarray(camera['params'])
    focal = camera['focal']*np.exp(params[3])
    center = (size-1)/2 + params[4:6]*size
    radius = np.linalg.norm(np.maximum(center, size-1-center))/focal
    limit = np.arctan(radius) if camera['kind']=='rectilinear' else radius
    theta = np.linspace(0., limit, 4096)
    mapped = theta*(1+params[6]*theta**2+params[7]*theta**4)
    if np.any(np.diff(mapped) <= 0) or mapped[-1] >= np.pi:
        raise ValueError(tr("镜头在素材边界的投影不可逆。"))
    lateral = np.linalg.norm(rays[:, :2], axis=1)
    angle = np.arctan2(lateral, rays[:, 2])
    valid &= angle <= mapped[-1]
    theta = np.interp(angle, mapped, theta)
    r = np.tan(theta) if camera['kind']=='rectilinear' else theta
    result = center + rays[:, :2]*(r*focal/np.maximum(lateral, 1e-15))[:, None]
    result[~valid] = -1
    return result


def inverse_map(model, x, y):
    """Map an arbitrary target block to source pixels. Off-footprint values are out of range."""
    if model['kind'] == 'output_grid':
        scale, offset = model['grid']
        return inverse_map(model['native'], x*scale+offset[0], y*scale+offset[1])
    if model['kind'] == 'local_warp':
        from .ha_local_warp import inverse_local
        return inverse_local(model, x, y)
    x, y = np.broadcast_arrays(x, y)
    if model['kind'] == 'identity':
        return x, y
    points = np.column_stack((x.ravel(), y.ravel())).astype(float)
    if model['kind'] == 'sphere':
        result = _sphere_inverse(points, model)
    elif model['kind'] == 'plane':
        result = _apply(model['inverse'], points)
        if 'distortion' in model:
            result += _basis(points, model['center'], model['scale']) @ model['distortion']
        bounds = model['bounds']
        inside = ((points >= bounds[:2]) & (points <= bounds[2:])).all(axis=1)
        result[~inside | ~np.isfinite(result).all(axis=1)] = -1
    else:
        raise ValueError(tr("未知的 Hα 配准模型。"))
    return result[:, 0].reshape(x.shape), result[:, 1].reshape(y.shape)
