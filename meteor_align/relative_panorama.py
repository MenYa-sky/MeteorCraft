"""Source-bound relative spherical geometry for rectilinear panoramas."""
from hashlib import sha256
import time
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import tifffile

from .batch_solver import frame_metadata
from .catalog_solver import vectors
from .centroids import processed_star_points
from .ground_camera import pixels, rays as source_rays
from .image_input import validate_page
from .local_matte import restricted_sky
from .project import save_project, signature
from .scene_graph import angular_errors, camera_rays, descriptor_pairs, fit_rotation, ground_features

PREFIX = 'relative_panorama_v1:'
LIMIT_DEG = .18
SKY_COLOR_CAPABILITY = 'relative_sky_only_v1'


def has_sky_color(record):
    return record.get('source_color_capability') == SKY_COLOR_CAPABILITY


def effective_color_strength(record, requested, *, relative=None):
    strength = float(requested)
    if not 0 <= strength <= 1:
        raise ValueError('颜色协调强度须在 0 到 1 之间')
    if relative is None:
        relative = bool(record.get('coordinate_frame'))
    return 0. if relative and not has_sky_color(record) else strength


def uses_relative(project, project_dir=None):
    options = project.get('panorama') or {}
    if options.get('mode') != 'surround':
        return False
    if options.get('geometry') in ('icrs', 'relative'):
        return options['geometry'] == 'relative'
    from .astrometry import model_current

    enabled = [item for item in project['sources'] if item.get('enabled', True)]
    if len(enabled) == 1 and enabled[0].get('content_role') == 'sky':
        item = enabled[0]
        if model_current(item.get('astrometry'), item['path']):
            return False
    return True


def frame_id(anchor_id, anchor_signature):
    value = json.dumps([anchor_id, anchor_signature], ensure_ascii=False).encode()
    return PREFIX + sha256(value).hexdigest()


def coordinate_frame(canvas):
    return getattr(canvas, 'coordinate_frame', 'ICRS')


def canvas_frame_name(value):
    return value == 'ICRS' or (
        isinstance(value, str) and value.startswith(PREFIX) and len(value) == len(PREFIX) + 64
        and all(char in '0123456789abcdef' for char in value[len(PREFIX):])
    )


def spherical_angles(rays):
    return np.c_[np.degrees(np.arctan2(rays[:, 1], rays[:, 0])) % 360,
                 np.degrees(np.arcsin(np.clip(rays[:, 2], -1, 1)))]


class RelativeSkyModel:
    def __init__(self, geometry, source_id):
        self.coordinate_frame = geometry['coordinate_frame']
        self.image_width_px, self.image_height_px = geometry['source_size']
        self.geometry = geometry
        self.pose = np.asarray(geometry['sky_poses'][source_id], float)

    def pixel_to_sky_points(self, points):
        return spherical_angles(source_rays(points, self.geometry, None) @ self.pose)

    def sky_to_pixel_points(self, directions):
        return pixels(vectors(directions) @ self.pose.T, self.geometry, None)


def sky_model(item, ground, canvas=None):
    if ground.get('coordinate_frame'):
        model = RelativeSkyModel(ground, item['id'])
    else:
        from .astrometry import bound_model
        model = bound_model(item['astrometry'], item['path'])
    if canvas is not None and coordinate_frame(model) != coordinate_frame(canvas):
        raise ValueError('天空来源与画布的坐标系不一致')
    return model


def _positive(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def inspect(project, segmentation_available, *, auto_srgb=False):
    from PIL import Image
    from .final_export import image_info

    settings = project.get('catalog_solver_settings') or {}
    rows, issues, intrinsics = [], [], None
    shape_set, equipment, focal_ratios, encodings, lenses = set(), set(), [], set(), set()
    items = [item for item in project['sources'] if item.get('enabled', True)]
    for item in items:
        role = item.get('content_role', 'unclassified')
        problems = []
        rows.append(dict(id=item['id'], role=role, problems=problems))
        if role not in ('sky', 'mixed', 'ground'):
            problems.append('先确认素材分类')
        try:
            with tifffile.TiffFile(item['path']) as image:
                page = image.pages[0]
                validate_page(page)
                shape_set.add(page.shape[:2])
            try:
                _, encoding = image_info(item['path'])
                encodings.add(encoding)
            except ValueError as error:
                from .working_image import adobe_rgb_profile
                if auto_srgb and adobe_rgb_profile(item['path']):
                    encodings.add('srgb')
                else:
                    problems.append(f'{error}。请在显影软件中导出带有效 sRGB 或 Adobe RGB (1998) ICC 的 TIFF，再重新关联。')
            meta = frame_metadata(item['path'])
            with Image.open(item['path']) as image:
                exif = image.getexif()
                lens = exif.get_ifd(34665).get(42036) or exif.get(42036) or meta.get('lens_model')
                if isinstance(lens, str) and lens.strip():
                    lenses.add(lens.strip().casefold())
            focal = _positive(meta.get('focal_mm')) or _positive(settings.get('focal_mm'))
            sensor = _positive(meta.get('sensor_width_mm')) or _positive(settings.get('sensor_width_mm'))
            equipment.add((str(meta.get('camera') or '').strip(), focal))
            if focal is None or sensor is None:
                problems.append('相对拼接需要直线镜头焦距和有效画幅宽度')
            else:
                focal_ratios.append(focal / sensor)
            if (role == 'mixed' or (restricted_sky(item) and not item.get('calibration_sky_region'))
                    ) and not segmentation_available:
                problems.append('缺少本地天空分割模型')
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append('照片检查未通过：' + str(error))
    if len(encodings) > 1:
        issues.append('正式 A 需要统一颜色编码，可使用保留原片路径的可追溯 sRGB 工作副本')
    if len(items) < 2:
        issues.append('相对拼接至少需要两张有可靠重叠的照片')
    roles = {row['role'] for row in rows}
    if 'ground' in roles and 'mixed' not in roles:
        issues.append('纯地景需要含天空和地景的照片将两套姿态联接')
    if len(lenses) > 1:
        issues.append('相对拼接素材包含已识别的不同镜头，请分别准备')
    if len(shape_set) > 1 or len(equipment) > 1:
        issues.append('当前相对拼接需要同相机、同固定焦距镜头和同方向尺寸的原片')
    if shape_set and len(focal_ratios) == len(items):
        h, w = next(iter(shape_set))[:2]
        if np.ptp(focal_ratios) > np.median(focal_ratios) * .02:
            issues.append('相对拼接来源的焦距与有效画幅比例不一致')
        else:
            # Metadata reports the long sensor dimension. A rotated TIFF's
            # long side is vertical, but physical pixel pitch is unchanged.
            focal_px = float(max(w, h) * np.median(focal_ratios))
            intrinsics = [focal_px, (w - 1) / 2, (h - 1) / 2]
    return dict(ready=not issues and not any(row['problems'] for row in rows),
                rows=rows, issues=issues, count=len(items), coordinate_mode='relative',
                intrinsics=intrinsics)


def _area(points, size):
    return float(cv2.contourArea(cv2.convexHull((points / size).astype('float32'))))


def _validation_blocks(points, size):
    cell = max(12, min(size) / 12)
    grid = np.floor(points / cell).astype(int)
    return (grid[:, 0] + 2 * grid[:, 1]) % 4 == 0


def _seed_rotation(a, b, intrinsics, size, lens=None):
    cv2.setRNGSeed(0)
    if lens:
        from .relative_lens import unwarp
        a, b = (unwarp(v, lens) for v in (a,b))
    _, mask = cv2.findHomography(a, b, cv2.RANSAC, max(2., max(size) / 1000))
    ra, rb = (camera_rays(p, intrinsics) for p in (a, b))
    if mask is not None and mask.sum() >= 20:
        return fit_rotation(ra[mask.ravel() > 0], rb[mask.ravel() > 0])

    # A wide overlap may have a stable 3-D rotation even when perspective
    # reprojection is poorly conditioned near one image edge. This fallback
    # uses only the unchanged training correspondence set.
    return _ray_rotation_seed(ra, rb)


def _ray_rotation_seed(ra, rb):
    rng = np.random.default_rng(348)
    chosen = np.zeros(len(ra), bool)
    for _ in range(384):
        ids = rng.choice(len(ra), 3, replace=False)
        if abs(np.linalg.det(ra[ids])) < .003 or abs(np.linalg.det(rb[ids])) < .003:
            continue
        estimate = fit_rotation(ra[ids], rb[ids])
        support = angular_errors(ra, rb, estimate) < .28
        if support.sum() > chosen.sum():
            chosen = support
    if chosen.sum() < 20:
        raise ValueError('重叠粗匹配内点不足')
    return fit_rotation(ra[chosen], rb[chosen])


def _guided_stars(a, b, rotation, intrinsics, lens=None):
    first, second = (source_rays(points, dict(intrinsics=intrinsics, relative_lens=lens), None) for points in (a,b))
    rotated = first @ rotation.T
    dist, to_b = cKDTree(second).query(rotated, k=2)
    reverse_dist, to_a = cKDTree(rotated).query(second, k=2)
    j = to_b[:, 0]
    keep = ((dist[:, 0] < np.deg2rad(.36)) & (dist[:, 0] < .55 * dist[:, 1])
            & (to_a[j, 0] == np.arange(len(a))) & (reverse_dist[j, 0] < .55 * reverse_dist[j, 1]))
    return a[keep], b[j[keep]]


def _constellation_features(points, size, intrinsics, lens=None):
    from .relative_stars import patterns

    rays = source_rays(points, dict(intrinsics=intrinsics, relative_lens=lens), None)
    return points, patterns(rays), size


def _check_matches(a, b, rotation, reference_rotation=None):
    errors = angular_errors(a, b, rotation)
    consistent = errors <= LIMIT_DEG
    # The denominator includes every preassigned validation correspondence.
    # The wider residual window reports the tail of plausible matches as well.
    plausible = errors < 2 * LIMIT_DEG
    p95 = float(np.percentile(errors[plausible], 95)) if plausible.any() else None
    support = float(consistent.mean())
    frozen = plausible if reference_rotation is None else angular_errors(a, b, reference_rotation) < 2 * LIMIT_DEG
    frozen_p95 = float(np.percentile(errors[frozen], 95)) if frozen.any() else None
    return consistent, dict(check_count=len(errors), check_support=support, p95_deg=p95,
                            frozen_p95_deg=frozen_p95, full_p95_deg=float(np.percentile(errors, 95)),
                            escaped_reference_count=int(np.count_nonzero(frozen & ~plausible)),
                            max_deg=float(errors.max()), passed=int(consistent.sum()) >= 8
                            and support >= .65 and p95 is not None and p95 <= LIMIT_DEG)


def _guided_terrain(features_a, features_b, train_a, train_b, rotation, geometry):
    pa, da, _ = features_a
    pb, db, _ = features_b
    a, b = pa[train_a], pb[train_b]
    if min(len(a), len(b)) < 24:
        raise ValueError('隔离留出后地景训练特征不足')
    rays_a = source_rays(a, geometry, None)
    rays_b = source_rays(b, geometry, None)
    spacing = np.deg2rad(.65)

    def local_partners(projected, target, descriptors, target_descriptors):
        neighborhoods = cKDTree(target).query_ball_point(projected, spacing)
        result = np.full(len(projected), -1, dtype=int)
        for i, candidates in enumerate(neighborhoods):
            if len(candidates) < 2:
                continue
            distances = np.sum((target_descriptors[candidates] - descriptors[i])**2, axis=1)
            order = np.argsort(distances, kind='stable')[:2]
            if distances[order[0]] < .64 * distances[order[1]]:
                result[i] = candidates[order[0]]
        return result

    forward = local_partners(rays_a @ rotation.T, rays_b, da[train_a], db[train_b])
    inverse = local_partners(rays_b @ rotation, rays_a, db[train_b], da[train_a])
    i = np.flatnonzero(forward >= 0)
    i = i[inverse[forward[i]] == i]
    return a[i], b[forward[i]]


def _edge(features_a, features_b, intrinsics, stars=None, lens=None):
    size_a, size_b = features_a[2], features_b[2]
    if stars is None:
        pairs = descriptor_pairs(features_a, features_b)
    else:
        from .relative_stars import mutual_partners
        pairs = mutual_partners(features_a[1], features_b[1])
    a, b = features_a[0][pairs[:, 0]], features_b[0][pairs[:, 1]]
    held = _validation_blocks(a, size_a)
    if held.sum() < 8 or (~held).sum() < 24:
        raise ValueError('固定空间留出或训练对应不足')

    # Both validation endpoints come from mutual appearance matching alone.
    # Reserve them before homography fitting, including nearby duplicate features.
    a_check, b_check = a[held], b[held]
    margin = max(2., min(size_a) / 144)
    check_tree_a, check_tree_b = cKDTree(a_check), cKDTree(b_check)

    def separated(a_points, b_points):
        return ((check_tree_a.query(a_points)[0] > margin)
                & (check_tree_b.query(b_points)[0] > margin))

    train = ~held & separated(a, b)
    if train.sum() < 24:
        raise ValueError('隔离留出对应后训练样本不足')
    a_train, b_train = a[train], b[train]
    # Global fitting starts from these appearance correspondences. Guided
    # rematches and the inlier decisions below depend on the pair-local fit.
    global_train_a, global_train_b = a_train, b_train
    rotation = _seed_rotation(a_train, b_train, intrinsics, size_a, lens)
    rough_rotation = rotation
    if stars is not None:
        # Guided mutual centroids can refine training geometry only.
        first = stars[0][(~_validation_blocks(stars[0], size_a))
                           & (check_tree_a.query(stars[0])[0] > margin)]
        second = stars[1][check_tree_b.query(stars[1])[0] > margin]
        if min(len(first), len(second)) < 24:
            raise ValueError('隔离留出对应后训练星点不足')
        a_train, b_train = _guided_stars(first, second, rotation, intrinsics, lens)
    geometry = dict(intrinsics=intrinsics, relative_lens=lens)
    if stars is None:
        pa, pb = features_a[0], features_b[0]
        terrain_a = (~_validation_blocks(pa, size_a)) & (check_tree_a.query(pa)[0] > margin)
        terrain_b = check_tree_b.query(pb)[0] > margin
        guided_a, guided_b = _guided_terrain(features_a, features_b, terrain_a, terrain_b, rotation, geometry)
        if len(guided_a) >= 24:
            a_train, b_train = np.vstack([a_train, guided_a]), np.vstack([b_train, guided_b])
            positions = np.unique(np.c_[a_train, b_train], axis=0, return_index=True)[1]
            a_train, b_train = a_train[positions], b_train[positions]
    ra, rb = (source_rays(p, geometry, None) for p in (a_train, b_train))
    for _ in range(3):
        use = angular_errors(ra, rb, rotation) < .15
        if use.sum() < 20:
            raise ValueError('直线镜头旋转内点不足，检查焦距、畸变或视差')
        rotation = fit_rotation(ra[use], rb[use])

    check_a, check_b = (source_rays(p, geometry, None) for p in (a_check, b_check))
    support, metrics = _check_matches(check_a, check_b, rotation)
    training_coverage = min(_area(a_train[use], size_a), _area(b_train[use], size_b))
    if not metrics['passed']:
        raise ValueError(f"独立留出对应未通过：{int(support.sum())}/{len(support)} 个对应在误差限内")
    check_coverage = min(_area(a_check[support], size_a), _area(b_check[support], size_b))
    if min(training_coverage, check_coverage) < .015:
        raise ValueError('独立留出或训练对应的跨画幅分布不足')
    return dict(rotation=rotation, check_a=check_a, check_b=check_b,
                check_pixels_a=a_check, check_pixels_b=b_check,
                train_pixels_a=global_train_a, train_pixels_b=global_train_b,
                train_rays_a=source_rays(global_train_a, geometry, None),
                train_rays_b=source_rays(global_train_b, geometry, None),
                seed_angle_deg=float(np.degrees(Rotation.from_matrix(rough_rotation).magnitude())),
                train_count=int(use.sum()), training_coverage=training_coverage,
                check_coverage=check_coverage, **metrics)


def _propagate(edges, anchor):
    poses = {anchor: np.eye(3)}
    tree = set()
    ranked = sorted(edges, key=lambda edge: (edge['p95_deg'], -edge['check_count']))
    while True:
        for edge in ranked:
            i, j, rotation = edge['source'], edge['target'], edge['rotation']
            if (i in poses) == (j in poses):
                continue
            if i in poses:
                poses[j] = rotation @ poses[i]
            else:
                poses[i] = rotation.T @ poses[j]
            tree.add((i, j))
            break
        else:
            return poses, tree


def _graph_checks(edges, poses, tree, reference_poses=None):
    checks = []
    for edge in edges:
        i, j = edge['source'], edge['target']
        if not {i, j} <= poses.keys():
            continue
        rotation = poses[j] @ poses[i].T
        reference = reference_poses[j] @ reference_poses[i].T if reference_poses is not None else None
        _, metrics = _check_matches(edge['check_a'], edge['check_b'], rotation, reference)
        closing = (i, j) not in tree
        closure = float(np.degrees(Rotation.from_matrix(rotation @ edge['rotation'].T).magnitude()))
        metrics['passed'] = metrics['passed'] and (not closing or closure <= LIMIT_DEG)
        checks.append(dict(source=i, target=j, closure_deg=closure if closing else None, **metrics))
    return checks


_GRAPH_MARGIN_MIN_PX = 2.
_GRAPH_ROBUST_RAD = np.deg2rad(.05)
_GRAPH_PRIVATE_FIELDS = frozenset({
    'rotation', 'check_a', 'check_b', 'check_pixels_a', 'check_pixels_b',
    'train_pixels_a', 'train_pixels_b', 'train_rays_a', 'train_rays_b',
})


def _held_endpoints(channels):
    points = {}
    for edges in channels:
        for edge in edges:
            for side, role in (('a', 'source'), ('b', 'target')):
                points.setdefault(edge[role], []).append(edge[f'check_pixels_{side}'])
    return {sid: cKDTree(np.concatenate(arrays)) for sid, arrays in points.items()}


def _train_graph(edges, poses, held, margin):
    training = []
    evidence = []
    for edge in edges:
        i, j = edge['source'], edge['target']
        if i not in poses or j not in poses:
            continue
        a, b = edge['train_pixels_a'], edge['train_pixels_b']
        keep = (held[i].query(a)[0] > margin) & (held[j].query(b)[0] > margin)
        count = int(keep.sum())
        row = dict(source=i, target=j, isolated=count, excluded=int(len(keep) - count))
        evidence.append(row)
        if count < 20:
            row['status'] = 'insufficient_isolated_training'
            continue
        ra, rb = edge['train_rays_a'][keep], edge['train_rays_b'][keep]
        # Restrict fitting to distributed training-only inliers. The graph's
        # earlier edge rotations and validation residuals never enter this fit.
        seed = fit_rotation(ra, rb)
        inliers = angular_errors(ra, rb, seed) < .15
        if inliers.sum() < max(20, .85 * count):
            try:
                seed = _ray_rotation_seed(ra, rb)
            except ValueError:
                row['status'] = 'no_isolated_training_seed'
                continue
            inliers = angular_errors(ra, rb, seed) < .15
        if inliers.sum() < 20:
            row['status'] = 'insufficient_isolated_inliers'
            continue
        ra, rb = ra[inliers], rb[inliers]
        row['status'] = 'fit'
        row['inliers'] = len(ra)
        training.append(dict(source=i, target=j, rotation=fit_rotation(ra, rb),
                             rays_a=ra, rays_b=rb, p95_deg=0., check_count=0))
    return training, evidence


def _fit_graph(training, initial, anchor, cancelled):
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    names = list(initial)
    nodes = {name: i for i, name in enumerate(names)}
    free = [nodes[name] for name in names if name != anchor]
    slots = {index: offset for offset, index in enumerate(free)}
    matrices = np.asarray([initial[name] for name in names])
    degree = {name: sum(name in (edge['source'], edge['target']) for edge in training) for name in names}
    a, b, left, right, weights = [], [], [], [], []
    for edge in training:
        i, j = edge['source'], edge['target']
        count = len(edge['rays_a'])
        # Limit the leverage of highly textured images and repeated overlap,
        # while using the original rays rather than refitting edge summaries.
        weight = np.sqrt(2. / (max(2, degree[i] + degree[j]) * count))
        a.extend([nodes[i]] * count)
        b.extend([nodes[j]] * count)
        left.append(edge['rays_a'])
        right.append(edge['rays_b'])
        weights.extend([weight] * count)
    a, b = np.asarray(a), np.asarray(b)
    left, right, weight = np.concatenate(left), np.concatenate(right), np.asarray(weights)
    sparse = lil_matrix((3 * len(a), 3 * len(free)), dtype=bool)
    for node, slot in slots.items():
        sparse[np.repeat((a == node) | (b == node), 3), 3*slot:3*slot+3] = True

    def rotation_matrices(theta):
        result = matrices.copy()
        result[free] = Rotation.from_rotvec(theta.reshape(-1, 3)).as_matrix() @ matrices[free]
        return result

    def residual(theta):
        if cancelled():
            raise InterruptedError('相对姿态优化已取消')
        poses = rotation_matrices(theta)
        delta = (np.einsum('ni,nij->nj', left, poses[a], optimize=False)
                 - np.einsum('ni,nij->nj', right, poses[b], optimize=False))
        chord = np.linalg.norm(delta, axis=1)
        # Radial pseudo-Huber loss gives every coordinate the same robust
        # weight, independent of the arbitrary global orientation.
        robust = np.sqrt(2. / (1. + np.hypot(1., chord / _GRAPH_ROBUST_RAD)))
        return (delta * (robust * weight)[:, None]).ravel()

    fit = least_squares(residual, np.zeros(3 * len(free)), jac_sparsity=sparse.tocsr(), max_nfev=65)
    return dict(zip(names, rotation_matrices(fit.x))), bool(fit.success)


def _optimize_graph(edges, initial, anchor, tree, held, margin, cancelled):
    original = _graph_checks(edges, initial, tree)
    report = dict(status='retained_initial', reason='无闭环或锚组件训练不足')
    if len(original) <= len(initial) - 1:
        return initial, original, report
    training, evidence = _train_graph(edges, initial, held, margin)
    report['training_edges'] = evidence
    seed, _ = _propagate(training, anchor)
    if seed.keys() != initial.keys():
        report['reason'] = '全图留出隔离后训练图无法独立连接相同锚组件'
        return initial, original, report
    try:
        candidate, converged = _fit_graph(training, seed, anchor, cancelled)
    except (ValueError, np.linalg.LinAlgError) as error:
        report['reason'] = f'训练图优化失败：{error}'
        return initial, original, report
    shift = max(float(np.degrees(Rotation.from_matrix(candidate[sid] @ pose.T).magnitude()))
                for sid, pose in initial.items())
    report['max_adjustment_deg'] = shift
    if not converged or not np.isfinite(shift) or shift > 2.:
        report['reason'] = '训练优化未收敛或候选姿态位移超限'
        return initial, original, report

    trial = _graph_checks(edges, candidate, tree, reference_poses=initial)
    report['candidate_checks'] = trial
    report['before_failed'] = sum(not row['passed'] for row in original)
    report['candidate_failed'] = sum(not row['passed'] for row in trial)
    from .local_quality import _refinement_rule

    # Apply the established published-pose tolerance to the worst of held-out
    # angular P95 and non-tree closure for each edge. Support can also fail
    # independently of those two measurements.
    def severity(row):
        tail = row['p95_deg'] if row['p95_deg'] is not None else row['max_deg']
        return max(tail, row['closure_deg'] or 0.)

    before_values = np.asarray([severity(row) for row in original])
    after_values = np.asarray([severity(row) for row in trial])
    report['before_max_deg'], report['candidate_max_deg'] = float(before_values.max()), float(after_values.max())
    report['before_median_deg'] = float(np.median(before_values))
    report['candidate_median_deg'] = float(np.median(after_values))
    rule = _refinement_rule(before_values, after_values, converged, shift)
    epsilon = 1e-7
    regressions = []
    for before, after in zip(original, trial):
        tolerance = (.03 if rule == 'reduced_conflicts' else .01) if before['passed'] else epsilon
        # Re-evaluate the same reference-tail population as well as all
        # frozen pairs. A large residual cannot improve the score by exiting
        # the pair check's original plausibility window.
        fields = ('p95_deg', 'frozen_p95_deg', 'full_p95_deg', 'closure_deg')
        worsened = [key for key in fields if before[key] is not None
                    and (after[key] is None or after[key] > before[key] + tolerance)]
        if after['escaped_reference_count']:
            worsened.append('escaped_reference_count')
        if after['check_support'] < before['check_support']:
            worsened.append('check_support')
        if before['passed'] and not after['passed']:
            worsened.append('passed')
        if worsened:
            regressions.append(dict(source=before['source'], target=before['target'], metrics=worsened))
    report['regressed_edges'] = regressions
    if regressions:
        report['reason'] = '冻结留出的支持率、尾部误差或闭环分项退化超过容差'
        return initial, original, report
    if rule is None:
        report['reason'] = '候选未满足逐边容差或坏边数量、最大值与中位数共同改善条件'
        return initial, original, report
    improved = (report['candidate_failed'] < report['before_failed']
                or report['candidate_median_deg'] < report['before_median_deg'] - epsilon
                or report['candidate_max_deg'] < report['before_max_deg'] - epsilon)
    if not improved:
        report['reason'] = '冻结留出检查未获得改善'
        return initial, original, report
    report.update(status='accepted', reason='通过冻结留出与原闭环验收', selection_rule=rule)
    return candidate, trial, report




def _green_plane(path):
    try:
        image = tifffile.memmap(path, mode='r')
    except ValueError:
        image = tifffile.imread(path)
    return np.ascontiguousarray(image[:, :, 1])




def _connection_masks(item):
    """Calibration exclusions are never evidence of ground."""
    from .sky_region import make_sky_region
    from .sky_segment import segment_probability

    role = item['content_role']
    if role == 'mixed':
        probability = segment_probability(item['path'])
        if probability is None or probability.shape != (320, 320) or not np.isfinite(probability).all():
            raise ValueError('缺少有效天空分区')
        sky, ground = probability >= .8, probability <= .15
    else:
        sky = ground = np.ones((320, 320), dtype=bool)
    if role != 'sky':
        yield 'ground', ground
    if role != 'ground':
        manual = item.get('calibration_sky_region')
        if manual or (role == 'sky' and restricted_sky(item)):
            selected, _ = make_sky_region(item['path'], manual)
            sky = sky & (selected != 0)
        yield 'sky', sky


def prepare(project, out, audit, progress, cancelled):
    """Audit relative connections independently of the desktop stitching path.

    The report describes connectivity, not a publishable camera solution.
    A failed ground fit must not suppress the sky diagnostics (or vice versa).
    """
    from .spherical_bundle import solve

    items = [row for row in project['sources'] if row.get('enabled', True)]
    ids = [row['id'] for row in items]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('缺少照片或照片编号重复')
    roles = {row['id']: row['content_role'] for row in items}
    if set(roles.values()) - {'ground', 'mixed', 'sky'}:
        raise ValueError('先确认素材分类')
    intrinsics = audit['intrinsics']
    points, terrain = {}, {}
    failures = []

    def check_cancelled():
        if cancelled():
            raise InterruptedError('相对拼接已取消')

    size = None
    for item in items:
        check_cancelled()
        sid = item['id']
        progress(f'核对相对连接：{sid}')
        plane = _green_plane(item['path'])
        if size and size != plane.shape[::-1]:
            raise ValueError('相对拼接需要同尺寸素材')
        size = plane.shape[::-1]
        domain = roles[sid]
        try:
            for domain, mask in _connection_masks(item):
                check_cancelled()
                if domain == 'ground':
                    try:
                        terrain[sid] = ground_features(plane, mask, min(size[0], 1600), True)
                    except ValueError as exc:
                        failures.append(dict(id=sid, domain=domain, reason=str(exc)))
                else:
                    stars = processed_star_points(plane, mask.astype('uint8'), max_stars=4000)
                    if len(stars) < 24:
                        raise ValueError('天空区域可用星点不足')
                    points[sid] = stars
        except ValueError as exc:
            failures.append(dict(id=sid, domain=domain, reason=str(exc)))

    check_cancelled()
    ground_ids = [sid for sid in ids if roles[sid] != 'sky']
    ground_error = None
    ground_poses, lens = {}, None
    if ground_ids:
        try:
            fit, evidence = solve(terrain, intrinsics, size, cancelled, progress)
        except ValueError as exc:
            ground_error = str(exc)
        else:
            if fit is None:
                ground_error = evidence.get('reason') or '地景整体求解未通过独立核验'
            else:
                ground_poses, intrinsics, radial = fit
                lens = dict(kind='radial_inverse_v1', center=intrinsics[1:], span=max(size), k=radial)
    stars = {sid: _constellation_features(xy, size, intrinsics, lens) for sid, xy in points.items()}
    edges = []
    for left, right in itertools.combinations(stars, 2):
        check_cancelled()
        a, b = stars[left], stars[right]
        try:
            edge = _edge(a, b, intrinsics, (a[0], b[0]), lens)
        except ValueError as exc:
            failures.append(dict(source=left, target=right, domain='sky', reason=str(exc)))
        else:
            edges.append(dict(edge, source=left, target=right))
    # An isolated anchor alone is not evidence of an overlap.
    degree = {sid: 0 for sid in stars}
    for edge in edges:
        degree[edge['source']] += 1
        degree[edge['target']] += 1
    sky_poses, checks = {}, []
    if edges:
        anchor = max(stars, key=lambda sid: (sid in ground_poses, degree[sid]))
        sky_poses, tree = _propagate(edges, anchor)
        checks = _graph_checks(edges, sky_poses, tree)
    sky_pending = [sid for sid in ids if roles[sid] != 'ground' and sid not in sky_poses]
    ground_pending = [sid for sid in ground_ids if sid not in ground_poses]
    connected = not ground_ids or bool(sky_poses.keys() & ground_poses.keys())
    report = dict(ground_bundle_error=ground_error, sky_pending=sky_pending,
                  ground_pending=ground_pending, shared_frame=connected, failures=failures, checks=checks)
    check_cancelled()
    path = Path(out) / 'relative-connections.json'
    save_project(path, report)
    if ground_error or sky_pending or ground_pending or not connected or not all(row['passed'] for row in checks):
        raise ValueError('相对重叠未通过核验，详见 relative-connections.json')
    return path


def geometry_hash(geometry):
    encoded = json.dumps(geometry, sort_keys=True, ensure_ascii=False).encode()
    return sha256(encoded).hexdigest()
