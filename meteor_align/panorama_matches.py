"""Match proxy control points and refine weak overlaps on original panorama photos."""
from .i18n import tr
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from threading import Event
from time import perf_counter

import cv2
import numpy as np

from .panorama_control_geometry import (
    ControlGeometry, control_groups, control_rows, image_sizes, load_control_geometry,
)
from .tiff_luminance import LuminanceReader

_MINIMUM_NEIGHBORS = 2
_MAX_ORIGINAL_SUPPLEMENTS = 4


@dataclass
class PreparedControls:
    raw: dict
    geometry: ControlGeometry | None
    faint_stars: dict | None = None


@dataclass
class _ProxyFeatures:
    xy: np.ndarray
    descriptors: np.ndarray
    scale: np.ndarray


def _tile_features(proxy, sift, check, mask=None):
    # SIFT doubles its input before constructing a float pyramid. Keep just one
    # tile's pyramid live. The halo gives boundary features real image context.
    height, width = proxy.shape
    locations, strengths, descriptors = [], [], []
    for y in range(0, height, 384):
        for x in range(0, width, 384):
            check()
            left, top = max(0, x - 32), max(0, y - 32)
            tile = proxy[top:y + 416, left:x + 416]
            valid = None if mask is None else mask[top:y + 416, left:x + 416]
            keys, desc = sift.detectAndCompute(tile, valid)
            if desc is None:
                continue
            xy = np.asarray([k.pt for k in keys], np.float32) + np.float32([left, top])
            core = ((xy >= [x, y]) & (xy < [x + 384, y + 384])).all(axis=1)
            locations.append(xy[core])
            strengths.append(np.asarray([k.response for k in keys])[core])
            descriptors.append(desc[core])
    if not descriptors:
        return None
    best = np.argsort(-np.concatenate(strengths), kind='stable')[:3000]
    if not len(best):
        return None
    desc = np.concatenate(descriptors)[best]
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1)
    return np.concatenate(locations)[best], np.sqrt(desc, out=desc)


def _proxy_features(originals, check, progress):
    indices = range(len(originals.paths))

    def read(index):
        check()
        originals.get_proxy(index)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for number, _ in enumerate(pool.map(read, indices), 1):
            progress(tr("读取原片缩略亮度 · {number}/{v1} 张", number=number, v1=len(indices)))
    features = []
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=.012)
    for index in indices:
        check()
        progress(tr("提取匹配缩略图特征 · {v0}/{v1} 张", v0=index + 1, v1=len(originals.paths)))
        proxy = originals.get_proxy(index)
        found = _tile_features(proxy, sift, check, originals.proxy_masks.get(index))
        if found is None:
            features.append(None)
            continue
        scale = np.asarray(originals.source_size(index)) / proxy.shape[::-1]
        features.append(_ProxyFeatures(*found, scale))
    return features


def _candidate(features, pair, tree, ratio, checks, minimum):
    left, right = (features[index] for index in pair)
    if left is None or right is None or len(right.xy) < 2:
        return None
    indices, distances = tree.knnSearch(left.descriptors, 2, params=dict(checks=checks))
    scores = distances[:, 0] / np.maximum(distances[:, 1], 1e-12)
    chosen = np.flatnonzero(scores < ratio * ratio)
    chosen = chosen[np.argsort(scores[chosen])]
    _, unique = np.unique(indices[chosen, 0], return_index=True)
    chosen = chosen[np.sort(unique)]
    if len(chosen) < minimum:
        return None
    points = np.c_[left.xy[chosen], right.xy[indices[chosen, 0]]]
    _, mask = cv2.findHomography(points[:, :2], points[:, 2:], cv2.USAC_PROSAC,
                                 ransacReprojThreshold=3.0, maxIters=750, confidence=.995)
    if mask is None or np.count_nonzero(mask) < minimum:
        return None
    valid = mask.ravel().astype(bool)
    points = points[valid]
    if any(cv2.contourArea(cv2.convexHull(np.ascontiguousarray(xy))) < 600
           for xy in (points[:, :2], points[:, 2:])):
        return None
    # Points are sorted by descriptor quality. Limit support from a single textured cell.
    cells = Counter()
    selected = []
    for point in points[np.argsort(scores[chosen][valid])]:
        cell = tuple((point[:2] // 150).astype(int))
        if cells[cell] < 3:
            cells[cell] += 1
            selected.append(point)
        if len(selected) == 54:
            break
    if len(selected) < minimum:
        return None
    scales = np.concatenate((left.scale, right.scale))
    return (np.asarray(selected) + .5) * scales - .5


def _candidate_groups(features, pairs, check, progress, *, supplement=False):
    parameters = (.88, 48, 7) if supplement else (.80, 24, 8)
    groups = {}
    by_target = {}
    for pair in pairs:
        by_target.setdefault(pair[1], []).append(pair)

    def scan(batch):
        check()
        right = features[batch[0][1]]
        if right is None or len(right.xy) < 2:
            return {}
        tree = cv2.flann_Index(right.descriptors, dict(algorithm=1, trees=4))
        matches = {}
        for pair in batch:
            check()
            points = _candidate(features, pair, tree, *parameters)
            if points is not None:
                matches[pair] = points
        return matches

    # Query one index per target and discard it before building the next.
    batches = list(by_target.values())
    stage = tr('补搜弱连接') if supplement else tr('快速缩略图匹配')
    done = 0
    with ThreadPoolExecutor(max_workers=4 if len(pairs) >= 80 else 1) as pool:
        for batch, found in zip(batches, pool.map(scan, batches)):
            groups.update(found)
            done += len(batch)
            progress(tr("{stage} · {done}/{v2} 对", stage=stage, done=done, v2=len(pairs)))
    return {pair: groups[pair] for pair in pairs if pair in groups}


def _affine(points, index):
    point = points[index]
    near = np.argsort(np.linalg.norm(points[:, :2] - point[:2], axis=1))[1:11]
    if len(near) < 3:
        return None
    matrix, _ = cv2.estimateAffine2D(points[near, :2] - point[:2], points[near, 2:] - point[2:],
                                     ransacReprojThreshold=12)
    return matrix[:, :2] if matrix is not None else None


def _native_patch(image, center, size):
    x, y = center
    half = size // 2
    left, top = int(np.floor(x)) - half, int(np.floor(y)) - half
    if left < 0 or top < 0 or left + size >= image.shape[1] or top + size >= image.shape[0]:
        return None
    window = image[top:top + size + 1, left:left + size + 1].astype(np.float32)
    return cv2.getRectSubPix(window, (size, size), (x - left, y - top))


def _correlate(images, point, matrix, grid, smooth):
    src, dst = images
    x, y, X, Y = point
    gx, gy = grid
    tx = matrix[0, 0]*gx + matrix[0, 1]*gy + X
    ty = matrix[1, 0]*gx + matrix[1, 1]*gy + Y
    left, top = int(np.floor(tx.min())), int(np.floor(ty.min()))
    right, bottom = int(np.floor(tx.max())) + 2, int(np.floor(ty.max())) + 2
    if (left < 0 or top < 0 or right > dst.shape[1] or bottom > dst.shape[0]
            or max(right - left, bottom - top) >= 32767):
        return None
    window = dst[top:bottom, left:right].astype(np.float32)
    field = cv2.remap(window, (tx - left).astype('f'), (ty - top).astype('f'), cv2.INTER_LINEAR)
    patch = _native_patch(src, (x, y), 97 if smooth else 25)
    if patch is None:
        return None
    if smooth:
        patch = cv2.GaussianBlur(patch, (0, 0), 1.5)[25:72, 25:72]
        field = cv2.GaussianBlur(field, (0, 0), 1.5)
    # Center native values before OpenCV computes float32 products. Otherwise a
    # large shared sky background can dominate the variance of faint texture.
    patch = patch - patch.mean()
    field -= field.mean()
    response = cv2.matchTemplate(field, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(response)
    if not (0 < u < 14 and 0 < v < 14 and score >= (.55 if smooth else .68) and patch.std() > 1):
        return None
    target = point[2:] + matrix @ np.array([u - 7, v - 7])
    return np.r_[point[:2], target]


def _weak_match(images, point, matrix, sift, matcher, grid):
    patches = []
    for image, (x, y) in zip(images, point.reshape(2, 2)):
        if not (50 < x < image.shape[1] - 50 and 50 < y < image.shape[0] - 50):
            return None
        patch = _native_patch(image, (x, y), 97)
        low, high = np.percentile(patch, [1, 99.8])
        # Only SIFT descriptors require 8-bit samples. Scale the small window
        # locally so a bright foreground elsewhere cannot suppress sky detail.
        patches.append(np.clip((patch - low) * (255 / max(1, high - low)), 0, 255).astype(np.uint8))
    (ka, da), (kb, db) = [sift.detectAndCompute(patch, None) for patch in patches]
    choices = []
    if da is not None and db is not None and min(len(da), len(db)) >= 2:
        reverse = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(db, da, k=2)
                   if a.distance < .86 * b.distance}
        for a, b in matcher.knnMatch(da, db, k=2):
            if a.distance >= .86 * b.distance or reverse.get(a.trainIdx) != a.queryIdx:
                continue
            u, v = np.array(ka[a.queryIdx].pt) - 48, np.array(kb[a.trainIdx].pt) - 48
            if np.linalg.norm(matrix @ u - v) <= 8:
                choices.append((np.linalg.norm(u) + a.distance * .025, u, v))
    if choices:
        _, u, v = min(choices, key=lambda entry: entry[0])
        return point + np.r_[u, v]
    return _correlate(images, point, matrix, grid, True)


def _refine(groups, originals, check, progress):
    axes = [np.arange(-radius, radius + 1, dtype=np.float32) for radius in (19, 30)]
    fine_grid, weak_grid = (np.meshgrid(axis, axis) for axis in axes)
    sift = cv2.SIFT_create(contrastThreshold=.012)
    matcher = cv2.BFMatcher()
    kept = {}
    # Group by the first frame and perform both passes while its partner is resident.
    for number, pair in enumerate(sorted(groups), 1):
        points = np.asarray(groups[pair])
        if len(points) < 4:
            continue
        check()
        if number % 20 == 1:
            progress(tr("原片精配 · {number}/{v1} 对", number=number, v1=len(groups)))
        images = [originals.get_full_raw(i) for i in pair]
        found = []
        for weak in (False, True):
            check()
            if weak and len(found) >= max(10, len(points) * .65):
                break
            for idx, point in enumerate(points):
                if weak and any(np.linalg.norm(q[:2] - point[:2]) < 12 for q in found):
                    continue
                matrix = _affine(points, idx)
                if matrix is None:
                    continue
                det = abs(np.linalg.det(matrix))
                if weak and .25 < det < 4:
                    match = _weak_match(images, point, matrix, sift, matcher, weak_grid)
                elif not weak and .35 < det < 3:
                    match = _correlate(images, point, matrix, fine_grid, False)
                else:
                    continue
                if match is not None:
                    found.append(match)
            if not weak and len(found) < 5:
                found.clear()
        kept[pair] = found
    return [f'c n{i} N{j} x{x:.5f} y{y:.5f} X{X:.5f} Y{Y:.5f} t0'.encode()
            for (i, j), found in kept.items() if len(found) >= 5 for x, y, X, Y in found]


def _rough_input(project, refined, sizes, check):
    """Reduce only the temporary overlap probe on densely connected photo sets."""
    limit = 10
    degrees = Counter(index for pair in refined for index in pair)
    # Keep the original probe for small graphs, weakly supported images, or
    # projects where thinning would retain more than half the observations.
    if (len(refined) < 100 or any(degrees[i] < _MINIMUM_NEIGHBORS for i in range(len(sizes)))
            or sum(map(len, refined.values())) < 2 * sum(min(limit, len(p)) for p in refined.values())):
        return project

    selected = {}
    for pair, points in refined.items():
        check()
        if len(points) <= limit:
            selected[pair] = points
            continue
        # Spread support in both images. Start near the centroid, then take the
        # observation farthest from its nearest previously selected observation.
        coords = np.asarray(points) / sizes[list(pair)].ravel()
        index = int(np.argmin(np.sum((coords - coords.mean(axis=0)) ** 2, axis=1)))
        nearest = np.full(len(coords), np.inf)
        chosen = []
        for _ in range(limit):
            chosen.append(index)
            nearest = np.minimum(nearest, np.sum((coords - coords[index]) ** 2, axis=1))
            nearest[chosen] = -1
            index = int(nearest.argmax())
        selected[pair] = [points[i] for i in sorted(chosen)]

    rows = [row for row in project.read_bytes().splitlines() if not row.startswith(b'c ')]
    probe = project.with_name('overlap-probe-input.pto')
    probe.write_bytes(b'\n'.join(rows + control_rows(selected)) + b'\n')
    return probe


def _weak_pairs(native, project, count, refined, sizes, check):
    degrees = Counter(index for pair in refined for index in pair)
    weak = {pair for pair in combinations(range(count), 2)
            if min(degrees[index] for index in pair) < _MINIMUM_NEIGHBORS and pair not in refined}
    # Use preliminary geometry to find broad overlaps with little control-point support.
    if not refined:
        return weak, [], {}
    probe = _rough_input(project, refined, sizes, check)
    for source_project in dict.fromkeys((probe, project)):
        try:
            targets = _overlap_samples(native, source_project, sizes, reduced=source_project != project)
            break
        except ValueError:
            check()
    else:
        return weak, [], {}
    overlaps = {}
    models = {}
    grid = _overlap_grid(sizes)
    for i in range(count):
        for k, j in enumerate(index for index in range(count) if index != i):
            w, h = sizes[j]
            xy = targets[i, k]
            inside = ((xy >= [0, 0]) & (xy < [w, h])).all(axis=1)
            overlaps[i, j] = int(inside.sum())
            if i < j and inside.sum() >= 4:
                models[i, j] = np.column_stack((grid[i, inside], xy[inside]))
            elif i > j and inside.sum() >= 4:
                reverse = np.column_stack((xy[inside], grid[i, inside]))
                forward = models.get((j, i))
                models[j, i] = reverse if forward is None else np.vstack((forward, reverse))
    rankings = sorted((min(overlaps[i, j], overlaps[j, i]), (i, j))
                      for i, j in combinations(range(count), 2) if len(refined.get((i, j), ())) < 8)
    selected = Counter()
    plausible = []
    for overlap, pair in reversed(rankings):
        if overlap < 5:
            break
        i, j = pair
        if min(selected[i], selected[j]) >= 2:
            continue
        selected.update(pair)
        plausible.append((overlap, pair))
    return weak, plausible, models


def _overlap_grid(sizes):
    fractions = (.12, .3, .5, .7, .88)
    return np.asarray([(x, y) for x in fractions for y in fractions]) * sizes[:, None, :]


def _overlap_samples(native, project, sizes, *, reduced):
    count = len(sizes)
    rough = native.folder / 'rough.pto'
    native.run('rough', 'autooptimiser', '-a', '-o', rough, project)
    equi = native.modify('rough-equi', rough, '--projection=2', '--fov=360x180',
                         '--canvas=3600x1800', '--crop=0,3600,0,1800')
    source = [(i, x, y) for i, points in enumerate(_overlap_grid(sizes)) for x, y in points]
    common = native.transform(equi, source).reshape(count, -1, 2)
    if reduced and (not np.isfinite(common).all() or np.any((common == -1).all(axis=(1, 2)))):
        raise ValueError(tr('粗解投影未覆盖全部照片。'))
    targets = np.array([(j, x, y) for i in range(count) for j in range(count) if i != j
                        for x, y in common[i]])
    return native.transform(equi, targets, inverse=True).reshape(count, count - 1, -1, 2)


def _supplement_originals(native, paths, plausible, controls, check, progress):
    pairs = [pair for overlap, pair in plausible if overlap >= 8 and len(controls.get(pair, ())) < 5]
    pairs = pairs[:_MAX_ORIGINAL_SUPPLEMENTS]
    for number, pair in enumerate(pairs, 1):
        check()
        progress(tr("在原片上补搜弱连接 · {number}/{v1} 对", number=number, v1=len(pairs)))
        i, j = pair
        project = native.folder / f'supplement-{i}-{j}.pto'
        result = native.folder / f'supplement-{i}-{j}-matched.pto'
        try:
            native.run('supplement_init', 'pto_gen', '-o', project, paths[i], paths[j])
            native.run('supplement_original', 'cpfind', '--allpairs', '-p', native.folder, '-c',
                       '-o', result, project)
            found = control_groups(result.read_bytes().splitlines()).get((0, 1), ())
        except (ValueError, FileNotFoundError):
            check()
            continue
        if len(found) >= 5:
            controls[pair] = found


def _sky_seeds(geometry, pair, points):
    if geometry is None or not len(points):
        return np.asarray(points)
    i, j = pair
    points = np.asarray(points)
    return points[(geometry._probabilities(i, points[:, :2]) > .75)
                  & (geometry._probabilities(j, points[:, 2:]) > .75)]


def _supplement_stars(originals, models, controls, geometry, check, progress, timings):
    from .panorama_faint_stars import FaintStarMatcher

    matcher = FaintStarMatcher(originals, masks=geometry.masks if geometry else None, check=check)
    candidates = []
    for pair in sorted(models.keys() | controls.keys()):
        observed = _sky_seeds(geometry, pair, controls.get(pair, ()))
        predicted = _sky_seeds(geometry, pair, models.get(pair, ()))
        if len(observed) >= 12 or max(len(observed), len(predicted)) < 4:
            continue
        # Prefer weak edges with actual sky correspondences to anchor the search.
        candidates.append((pair, observed, predicted))
    candidates.sort(key=lambda item: (len(item[1]) >= 4, len(item[2])), reverse=True)
    selected = Counter()
    evidence = {}
    for pair, observed, predicted in candidates:
        check()
        if all(selected[i] >= 2 for i in pair):
            continue
        selected.update(pair)
        progress(tr("在原片上核对暗星 · {v0} / {v1}", v0=pair[0] + 1, v1=pair[1] + 1))
        for seeds in (observed, predicted):
            if len(seeds) < 4:
                continue
            matched = matcher.match(pair, seeds)
            if len(matched):
                break
        else:
            continue
        old = np.asarray(controls.get(pair, ())).reshape(-1, 4)
        # A separately centroided observation of an existing control must not
        # double its weight in the lens/pose solution.
        fresh = [p for p in matched if not np.any(np.linalg.norm(old[:, :2] - p[:2], axis=1) < 3)]
        if fresh and len(old) + len(fresh) >= 5:
            controls.setdefault(pair, []).extend(fresh)
            evidence[pair] = fresh
    if timings is not None:
        timings.update(matcher.stats)
        timings['faint_star_controls_added'] = sum(map(len, evidence.values()))
    return evidence


def prepare_matches(native, paths, project, progress, validate, check, *, timings=None):
    """Prepare controls from the originals and optionally report elapsed stage seconds.

    Concurrent luminance reads count once. The remaining preparation time covers
    feature extraction, pair search, the overlap probe, refinement and control selection.
    """
    if timings is not None:
        start = perf_counter()
        previous_read = timings.get('read_and_luminance_s', 0.)
        timings.setdefault('color_conversion_s', 0.)
    try:
        return _prepare_matches(native, paths, project, progress, validate, check, timings)
    finally:
        if timings is not None:
            elapsed = perf_counter() - start
            read = timings.get('read_and_luminance_s', 0.) - previous_read
            timings['pair_matching_s'] = timings.get('pair_matching_s', 0.) + elapsed - read


def _prepare_matches(native, paths, project, progress, validate, check, timings):
    initial = project.read_bytes()
    rows = initial.splitlines()
    originals = LuminanceReader(paths, timings=timings)
    features = _proxy_features(originals, check, progress)
    pairs = list(combinations(range(len(paths)), 2))
    groups = _candidate_groups(features, pairs, check, progress)
    controls = control_groups(_refine(groups, originals, check, progress))
    project.write_bytes(b'\n'.join(rows + control_rows(controls)) + b'\n')
    stop_masks = Event()

    def check_masks():
        check()
        if stop_masks.is_set():
            raise InterruptedError(tr('同名点准备已结束'))

    with ThreadPoolExecutor(max_workers=1) as pool:
        geometry_job = pool.submit(load_control_geometry, rows, paths, check_masks, lambda message: None)
        try:
            return _finish_matches(native, paths, project, progress, validate, check, initial, rows,
                                   originals, features, pairs, controls, geometry_job, timings)
        finally:
            stop_masks.set()


def _finish_matches(native, paths, project, progress, validate, check, initial, rows,
                    originals, features, pairs, controls, geometry_job, timings):
    weak, plausible, models = _weak_pairs(native, project, len(paths), controls, image_sizes(rows), check)
    weak.update(pair for _, pair in plausible)
    weak.update(pair for pair in pairs if pair[1] - pair[0] <= 2 and pair not in controls)
    supplement = _candidate_groups(features, sorted(weak), check, progress, supplement=True)
    for pair, refined in control_groups(_refine(supplement, originals, check, progress)).items():
        if len(refined) > len(controls.get(pair, ())):
            controls[pair] = refined
    try:
        geometry = geometry_job.result() if controls or models else None
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        check()
        geometry = None
    stars = _supplement_stars(originals, models, controls, geometry, check, progress, timings)
    _supplement_originals(native, paths, plausible, controls, check, progress)
    raw = b'\n'.join(rows + control_rows(controls)) + b'\n'
    project.write_bytes(raw)
    try:
        validate(project, paths)
    except ValueError:
        check()
        project.write_bytes(initial)
        return None

    try:
        if geometry is None:
            raise ValueError(tr('没有可用的天空概率图。'))
        selected = geometry.select(controls, check)
        project.write_bytes(b'\n'.join(rows + control_rows(selected)) + b'\n')
        validate(project, paths)
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        check()
        progress(tr('使用原片精配结果清理同名点'))
        project.write_bytes(raw)
        try:
            native.run('clean', 'cpclean', '-o', project, project)
            validate(project, paths)
        except ValueError:
            check()
            project.write_bytes(initial)
            return None
        geometry = None
    return PreparedControls(controls, geometry, stars)


