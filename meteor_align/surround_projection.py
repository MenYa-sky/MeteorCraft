"""任意已准备素材的有限立体环景画布；不绑定示例、文件编号或天区。"""
from .i18n import tr
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial.transform import Rotation
from .panorama import StereoCanvas


FULL_COVERAGE_LAYOUT = "full_source_bounds_v1"


def _sphere_grid(count):
    """Approximately equal-area cells with deterministic Fibonacci ordering."""
    index = np.arange(count, dtype=float) + .5
    z = 1. - 2. * index / count
    angle = index * (np.pi * (3. - np.sqrt(5.)))
    radius = np.sqrt(1. - z*z)
    return np.c_[radius*np.cos(angle), radius*np.sin(angle), z]


def _tangent_right(direction, pose):
    for axis in (pose[0], pose[2], pose[1]):
        tangent = axis - (axis @ direction) * direction
        length = np.linalg.norm(tangent)
        if length >= .1:
            return tangent / length
    raise ValueError(tr('无法建立环景构图方向'))


def _region_evidence(project, geometry, probability_folder, directions, cancelled):
    from .ground_camera import pixels

    seen = {name: np.zeros(len(directions), bool) for name in ('sky', 'ground', 'interior_sky')}
    width, height = geometry['source_size']
    margin = .05 * np.asarray([width, height])
    for item in project['sources']:
        if cancelled():
            raise InterruptedError(tr('环景构图参考检查已取消'))
        sid = item['id']
        probability = np.load(Path(probability_folder) / (sid + '-prob.npy'), allow_pickle=False)
        for domain, poses in (('sky', geometry['sky_poses']), ('ground', geometry['poses'])):
            if sid not in poses:
                continue
            image_points = pixels(directions @ np.asarray(poses[sid]).T, geometry, sid)
            valid = (np.isfinite(image_points).all(axis=1) & (image_points >= 0).all(axis=1)
                     & (image_points <= [width - 1, height - 1]).all(axis=1))
            valid_points = image_points[valid]
            indices = ((valid_points + .5) * 320 / [width, height]).astype(int)
            values = probability[indices[:, 1], indices[:, 0]]
            seen[domain][valid] |= values >= .8 if domain == 'sky' else values <= .2
            if domain == 'sky':
                interior = ((valid_points >= margin).all(axis=1)
                            & (valid_points <= np.asarray([width - 1, height - 1]) - margin).all(axis=1))
                seen['interior_sky'][valid] |= interior & (values >= .8)
    return seen


def estimate_center(project, geometry, probability_folder, cancelled, *, evidence=None):
    """Pick a composition direction using only classified, located regions."""
    if not geometry['sky_poses'] or not geometry['poses']:
        return dict(method='relative_surround_regions_v1', status='insufficient',
                    coordinate_frame=geometry['coordinate_frame'], reason=tr('缺少可信的天空或地景姿态'))
    if evidence is None:
        def evidence(directions):
            return _region_evidence(project, geometry, probability_folder, directions, cancelled)
    sphere = _sphere_grid(4096)
    seen = evidence(sphere)
    sky, ground = seen['sky'], seen['ground']
    conflict = sky & ground
    unknown = ~(sky | ground)
    sky, ground = sky & ~conflict, ground & ~conflict
    result = dict(method='relative_surround_regions_v1', status='insufficient',
                  coordinate_frame=geometry['coordinate_frame'], grid_cells=len(sphere),
                  sky_cells=int(sky.sum()), ground_cells=int(ground.sum()),
                  conflict_cells=int(conflict.sum()), unknown_cells=int(unknown.sum()))
    if sky.sum() < 256 or ground.sum() < 192:
        return dict(result, reason=tr('可信天空或地景的球面覆盖不足'))

    # Candidate axes must place certified sky near the center, preserve
    # usable terrain around it, and explain the signed sky/ground split.
    known = sky | ground
    candidate_axes = _sphere_grid(1536)
    supported = []
    for direction in candidate_axes:
        if cancelled():
            raise InterruptedError(tr('环景构图参考检查已取消'))
        elevation = np.einsum('ij,j->i', sphere, direction)
        cap = elevation >= np.cos(np.deg2rad(30))
        if np.count_nonzero(sky & cap) < .78 * cap.sum():
            continue
        ring = (elevation >= np.cos(np.deg2rad(125))) & (elevation <= np.cos(np.deg2rad(65)))
        if np.count_nonzero(ground & ring) < .17 * ring.sum():
            continue
        axis = np.eye(3)[np.argmin(np.abs(direction))]
        right = np.cross(direction, axis)
        forward = np.cross(direction, right)
        ring_cells = sphere[ring]
        azimuth = np.arctan2(np.einsum('ij,j->i', ring_cells, forward),
                             np.einsum('ij,j->i', ring_cells, right))
        bins = np.floor(azimuth * (8/(2*np.pi))).astype(int) % 8
        sectors = np.bincount(bins[ground[ring]], minlength=8)
        upper = elevation > .12
        lower = elevation < -.12
        if (np.count_nonzero(sectors >= 12) < 7 or np.count_nonzero(ground & lower) < 128
                or np.count_nonzero(sky & upper) < 192):
            continue
        wrong = (np.count_nonzero(ground & upper) / ground.sum()
                 + np.count_nonzero(sky & lower) / sky.sum())
        if wrong > .52 or np.count_nonzero(conflict & (cap | ring)) > .18 * np.count_nonzero(cap | ring):
            continue
        signed_separation = float(elevation[sky].mean() - elevation[ground].mean())
        score = signed_separation - .65 * wrong
        supported.append((score, direction, sectors, int(np.count_nonzero(sky & cap)),
                          float(np.count_nonzero(known & ring) / ring.sum())))
    if not supported:
        return dict(result, reason=tr('可信天空中心和多方位地景未同时得到支持'))
    score, direction, sectors, cap_sky, ring_known = max(supported, key=lambda row: row[0])
    # Competing distant solutions of comparable quality indicate that the
    # photographs do not constrain a reliable automatic reference direction.
    if any(other @ direction < np.cos(np.deg2rad(35)) and value >= score - .035
           for value, other, *_ in supported):
        return dict(result, reason=tr('多个明显不同方向获得近似覆盖证据'))
    # Validate the chosen center after ranking. A central hole must not
    # redirect the search to another direction merely to clear this gate.
    axis = np.eye(3)[np.argmin(np.abs(direction))]
    right = np.cross(direction, axis)
    right /= np.linalg.norm(right)
    forward = np.cross(direction, right)
    azimuth = np.arange(16) * (2*np.pi / 16)
    around = np.cos(azimuth)[:, None] * right + np.sin(azimuth)[:, None] * forward
    probes = [direction[None]]
    for radius in np.deg2rad([4., 8.]):
        probes.append(np.cos(radius) * direction + np.sin(radius) * around)
    central = evidence(np.concatenate(probes))
    safe_sky = central['interior_sky'] & ~central['ground']
    central_conflict = central['sky'] & central['ground']
    result.update(center_probe_count=len(safe_sky), center_safe_probe_count=int(safe_sky.sum()),
                  center_conflict_probe_count=int(central_conflict.sum()))
    if not safe_sky[0] or safe_sky.mean() < .90 or central_conflict.any():
        return dict(result, reason=tr('构图中心附近缺少可信天空安全覆盖或存在天地冲突'))
    return dict(result, status='accepted', up_vector=direction.tolist(), ground_sectors=sectors.tolist(),
                center_sky_cells=cap_sky, ring_known_fraction=ring_known, score=score)


def _full_extent(project, geometry, center, frame):
    from .ground_camera import pixels, rays
    from .relative_panorama import sky_model, spherical_angles
    from .catalog_solver import vectors

    plane = StereoCanvas(center, [0, 0], 1, [2, 2], mirror_x=True)
    if frame:
        plane.coordinate_frame = frame
    nadir = -plane.c[None, :]
    nadir_angles = spherical_angles(nadir)
    extent = 0.
    for item in project['sources']:
        if not item.get('enabled', True):
            continue
        with tifffile.TiffFile(item['path']) as image:
            h, w = image.pages[0].shape[:2]
        # Pixel-cell boundaries include the half-pixel support beyond edge centers.
        x = np.arange(w + 1) - .5
        y = np.arange(h + 1) - .5
        border = np.vstack((np.c_[x, np.full_like(x, -.5)], np.c_[x, np.full_like(x, h-.5)],
                            np.c_[np.full_like(y, -.5), y], np.c_[np.full_like(y, w-.5), y]))
        footprints = []
        if item.get('content_role') != 'ground':
            model = sky_model(item, geometry, plane)
            footprints.append((model.pixel_to_sky_points(border), model.sky_to_pixel_points(nadir_angles),
                               model.pixel_to_sky_points))
        sid = item['id']
        if sid in geometry['poses']:
            pose = np.asarray(geometry['poses'][sid])
            def ground_angles(points):
                return spherical_angles(rays(points, geometry, sid) @ pose)
            footprints.append((ground_angles(border), pixels(nadir @ pose.T, geometry, sid), ground_angles))
        for angles, pole, forward in footprints:
            if np.isfinite(pole).all() and ((pole >= -.5) & (pole <= [w-.5, h-.5])).all():
                if (vectors(forward(pole)) @ nadir.T).item() > 1 - 1e-8:
                    raise ValueError(tr("{sid} 包含投影背点，无法用有限方形画布完整显示", sid=sid))
            xy = plane.sky_to_pixel_points(angles)
            if not np.isfinite(xy).all():
                raise ValueError(tr("{sid} 的投影边界无效，无法确认完整覆盖范围", sid=sid))
            extent = max(extent, float(np.abs(xy).max()))
    if extent <= 0:
        raise ValueError(tr('缺少可投影的照片边界'))
    # Same relative margin at every resolution (six pixels per 1600-pixel sample).
    return extent * 800 / 794


def make_canvas(recipe,project,report,roll,pitch,width):
    from .local_projection import reference_up,unit
    up,note=reference_up(recipe,report)
    pose=report['ground'].get('poses',{}).get(report['ground']['anchor_id'],report['ground'].get('reference_pose'))
    pose = np.asarray(pose)
    axis = unit(pose[0])
    if np.linalg.norm(np.cross(axis, up)) < .1:
        axis = _tangent_right(up, pose)
    up = Rotation.from_rotvec(axis*np.deg2rad(pitch)).apply(up)
    axis = unit(np.cross(axis, up))
    up = Rotation.from_rotvec(axis*np.deg2rad(roll)).apply(up)
    center=[float(np.degrees(np.arctan2(up[1],up[0]))%360),float(np.degrees(np.arcsin(np.clip(up[2],-1,1))))]
    frame = recipe.get('coordinate_frame')
    extent = _full_extent(project, report['ground'], center, frame)
    horizontal_fov = float(4 * np.rad2deg(np.arctan(extent / 2)))
    canvas=StereoCanvas(center,[-extent,-extent],2*extent/(width-1),[width,width],mirror_x=True)
    if frame:
        canvas.coordinate_frame = frame
    return canvas,dict(projection='surround',layout_version=FULL_COVERAGE_LAYOUT,roll_deg=float(roll),pitch_deg=float(pitch),width=width,up_vector=up.tolist(),level_reference=note,extent=extent,horizontal_fov_deg=horizontal_fov)
