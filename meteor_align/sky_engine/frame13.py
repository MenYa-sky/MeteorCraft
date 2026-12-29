"""Frame only the current solve. Axes are camera right, down and forward."""
from .framing13 import boundary
import numpy as np


TAU = 2.0 * np.pi


def _unit(v):
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n <= 1e-12:
        raise ValueError("invalid direction")
    return v / n


def _wrap(lon):
    return (lon + np.pi) % TAU - np.pi


def camera_frames(R, up_world=None):
    """返回水平和小星球的世界到视图旋转，均左乘相机到世界矩阵。"""
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 3 or R.shape[1:] != (3, 3) or len(R) == 0:
        raise ValueError("expected N camera-to-world rotations")
    if not np.isfinite(R).all():
        raise ValueError("nonfinite camera rotations")
    if (
        np.max(np.abs(R.transpose(0, 2, 1) @ R - np.eye(3))) > 1e-5
        or np.any(np.linalg.det(R) <= 0)
    ):
        raise ValueError("expected proper camera rotations")

    camera_right = R[:, :, 0]
    camera_down = R[:, :, 1]
    camera_forward = R[:, :, 2]

    if up_world is not None:
        up_world = np.asarray(up_world, dtype=np.float64)
        if up_world.shape != (3,):
            raise ValueError("expected one world up vector")
        down = -_unit(up_world)
    else:
        hint = camera_down.mean(axis=0)
        values, axes = np.linalg.eigh(camera_right.T @ camera_right / len(R))
        if values[1] - values[0] >= 0.02 and values[0] <= 0.25 * values[1]:
            down = axes[:, 0]
            vote = float(down @ hint)
            if abs(vote) < 0.10:
                raise ValueError("camera poses do not resolve up/down")
            down *= np.sign(vote)
        else:
            if values[1] <= 0.02:
                right = axes[:, -1]
                hint = hint - (hint @ right) * right
            if np.linalg.norm(hint) < 0.10:
                raise ValueError("camera poses do not resolve up/down")
            down = _unit(hint)

    heading = camera_forward - (camera_forward @ down)[:, None] * down
    lengths = np.linalg.norm(heading, axis=1)
    mean_heading = heading.sum(axis=0)
    if np.linalg.norm(mean_heading) >= max(0.15 * lengths.sum(), 1e-12):
        forward = _unit(mean_heading)
    elif lengths.max() >= 0.10:
        # 按固定输入顺序选第一个具有足够水平分量的相机。
        forward = _unit(heading[np.flatnonzero(lengths >= 0.10)[0]])
    else:
        right = camera_right - (camera_right @ down)[:, None] * down
        i = np.flatnonzero(np.linalg.norm(right, axis=1) >= 0.10)[0]
        forward = _unit(np.cross(right[i], down))

    right = _unit(np.cross(down, forward))
    forward = np.cross(right, down)
    level = np.stack((right, down, forward))

    # 视图 +z 是投影中心，视图 +y 仍朝画面下方。
    up = -down
    planet = np.stack((right, np.cross(up, right), up))
    return level, planet


def mercator_frame(sizes, R, f, k1, k2, period, min_size=(1, 1),
                   up_world=None):
    """返回世界到 Mercator 视图的总旋转及画布信息。"""
    level, _ = camera_frames(R, up_world)
    cameras = level @ R
    sizes = np.asarray(sizes, dtype=np.float64)
    if sizes.shape != (len(cameras), 2):
        raise ValueError("camera/image count mismatch")
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("invalid image sizes")
    if not np.isfinite([f, k1, k2]).all() or f <= 0:
        raise ValueError("invalid lens")
    if not np.isfinite(period) or period <= 0 or int(period) != period:
        raise ValueError("expected a positive integer pixel period")
    period = int(period)

    points = boundary(sizes, cameras, f, k1, k2)
    if not np.isfinite(points).all():
        raise ValueError("invalid image boundary")

    # 沿用 boundary 的支撑范围，直接检查极点是否落入任一图像。
    # 先限制在边界反畸变的最大半径内，避免用镜头模型的外侧分支。
    radius2 = np.max(np.sum(points * points, axis=-1) - 1.0, axis=1)
    for sign in (-1, 1):
        pole = sign * cameras[:, 1, :]
        front = pole[:, 2] > 1e-12
        uv = pole[:, :2] / np.where(front, pole[:, 2], 1.0)[:, None]
        r2 = np.sum(uv * uv, axis=1)
        use = front & (r2 <= radius2 + 1e-5 * np.maximum(1.0, radius2))
        r2 = r2[use]
        xy = f * uv[use] * (1.0 + k1 * r2 + k2 * r2**2)[:, None]
        if np.any(np.all(np.abs(xy) <= (sizes[use] + 1.0) / 2.0, axis=1)):
            raise ValueError("pole inside footprint")

    points = np.concatenate((points, points[:, :1]), axis=1)
    horizontal = np.hypot(points[..., 0], points[..., 2])
    if np.any(horizontal <= 1e-10):
        raise ValueError("pole on footprint boundary")

    lon = np.unwrap(np.arctan2(points[..., 0], points[..., 2]), axis=1)
    if np.any(np.abs(lon[:, -1] - lon[:, 0]) > 0.1):
        raise ValueError("pole inside footprint")
    lo, hi = lon.min(axis=1), lon.max(axis=1)
    if np.any(hi - lo >= np.pi):
        raise ValueError("unsafe near pole")

    centers = np.arctan2(cameras[:, 0, 2], cameras[:, 2, 2])
    mid = (lo + hi) * 0.5
    centers_on_sheet = mid + _wrap(centers - mid)
    lo, hi = lo - centers_on_sheet, hi - centers_on_sheet
    if np.any(lo > 1e-8) or np.any(hi < -1e-8):
        raise ValueError("footprint longitude is inconsistent")

    choices = []
    for origin in centers:
        lifted = origin + (centers - origin + 1e-10) % TAU - 1e-10
        left = np.min(lifted + lo)
        right = np.max(lifted + hi)
        yaw = -(left + right) * 0.5
        if np.max(np.abs(lifted + yaw)) < np.pi:
            choices.append((right - left, float(_wrap(yaw)), lifted + yaw))
    if not choices:
        raise ValueError("no safe longitude interval")
    best_span = min(item[0] for item in choices)
    span, yaw, sheet_centers = min(
        (item for item in choices if item[0] <= best_span + 1e-10),
        key=lambda item: abs(item[1]),
    )
    if span > np.deg2rad(520):
        raise ValueError("closed set; use periodic longitude")

    c, s = np.cos(yaw), np.sin(yaw)
    yaw_rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    scale = period / TAU
    merc_y = np.arcsinh(points[..., 1] / horizontal)
    # A narrow sweep cannot support inspection or stable seam masks at 1600 px / turn.
    # Keep the previous scale for all broad-angle jobs. Bound the longest side.
    from .tele16 import small_fov
    if small_fov(sizes,f) and period==1600:
        longest=max(span,2*np.abs(merc_y).max())
        if 0<longest<np.pi:
            period=max(period,2*int(min(TAU*1500/longest,TAU*f)/2))
            scale=period/TAU
    width = max(int(min_size[0]), int(np.ceil(span * scale)) + 16)
    height = max(int(min_size[1]), int(np.ceil(2 * np.abs(merc_y).max() * scale)) + 16)
    if height > 2 * width:
        raise ValueError("pole or unsafe Mercator aspect")

    return yaw_rotation @ level, {
        "yaw": float(np.rad2deg(yaw)),
        "angle": float(np.rad2deg(span)),
        "view": ["unrolled", width, height, width * 360.0 / period],
        "period": period,
        "sheet_centers": sheet_centers.tolist(),
    }



def clear_directions(sizes, R, f, k1, k2, level):
    # In view space sample possible pole pairs. Both antipodal directions
    # must lie off every image, with a conservative 2px margin.
    n=16384
    i=np.arange(n)
    y=1-(i+.5)/n
    z=np.sqrt(1-y*y)
    angle=i*(np.pi*(3-5**.5))
    poles=np.stack((z*np.cos(angle),y,z*np.sin(angle)),axis=1)@level
    # A direction outside the corner cone cannot hit the frame.
    edges=boundary(sizes,R,f,k1,k2)
    rmax=(np.sum(edges**2,axis=2)-1).max(axis=1)
    keep=np.ones(n,bool)
    for mat,(width,height),limit in zip(R,sizes,rmax):
        xyz=poles@mat
        face=np.abs(xyz[:,2])
        r2=(1-face**2)/np.maximum(face,1.e-9)**2
        gain=f*(1+k1*r2+k2*r2**2)
        inside=(r2<=limit)&(np.abs(xyz[:,0]*gain)<=(.5*width+2)*face)&(np.abs(xyz[:,1]*gain)<=(.5*height+2)*face)
        keep[inside]=False
    # Nearest to the measured vertical first. Do not bake a fixed cutoff in latitude.
    chosen=[]
    for n in poles[keep]:
        if chosen and max(np.asarray(chosen)@n)>.999:continue
        chosen.append(n)
        yield 'clear-poles',n
        if len(chosen)>=48:break

def layout(sizes,R,f,a,b,projection):
    level,planet=camera_frames(R)
    if projection=='equirectangular':
        return level,dict(view=['equi',1600,800,360.],method='level-equirectangular')
    if projection=='surround':
        # Point the square at the estimated zenith. Maximise coverage with an angular guard.
        rays=boundary(sizes,planet@R,f,a,b)
        angles=np.arctan2(np.linalg.norm(rays[...,:2],axis=2),rays[...,2])
        if any(np.dot(-planet[2],r[:,2])>.999 for r in R):
            raise ValueError('小星球反极点接近镜头中心，请调整构图')
        half=np.rad2deg(angles.max())
        if half>165:raise ValueError('镜头覆盖小星球的反极点，无法完整展开')
        hfov=float(np.ceil((half+1.5)*4)/2)
        return planet,dict(view=['stereo',1600,1600,hfov],extreme=float(half),method='camera-up')
    # Rows made by pitching the camera through the zenith need a transverse Mercator.
    # Prefer an upright horizon whenever that representation includes every footprint.
    row=R[:,:,2]
    _,sigma,vt=np.linalg.svd(row-row.mean(axis=0),full_matrices=False)
    candidates=[('level',level[1])]
    if len(sigma)==3 and sigma[1]>.02:
        normal=vt[-1].copy()
        hint=R[:,:,1].mean(axis=0)
        vote=normal@hint
        if abs(vote)<.12:vote=normal@R[0,:,0]
        if vote<0:normal*=-1
        if abs(normal@level[1])<.99999:candidates.append(('row-plane',normal))
    for axis in [level[0],level[2]]:
        for deg in (8.,-8.,16.,-16.,24.,-24.,35.,-35.):
            u=np.deg2rad(deg)
            candidates.append(('pole-shift',np.cos(u)*level[1]+np.sin(u)*axis))
    failures=[]
    from itertools import chain
    for method,n in chain(candidates,clear_directions(sizes,R,f,a,b,level)):
        try:
            M,info=mercator_frame(sizes,R,f,a,b,1600,(1600,1),-n)
            # Keep the established angular pixel scale and the framing of wide
            # panoramas. For smaller sweeps, remove only empty longitude on each side.
            # Even width keeps the same pixel centres on the 1600 px longitude period.
            mode,width,height,hf=info['view']
            period=info['period']
            extent=int(np.ceil(info['angle']*period/360.0))+16
            if extent*3<2*period:
                width=2*((max(extent,(height+1)//2)+1)//2)
                info['view']=[mode,width,height,width*360./period]
            if info['angle']>390 and method=='level' and len(candidates)>1:
                failures.append('wide');continue
            return M,dict(info,method=method,tilt=float(np.degrees(np.arccos(np.clip(n@level[1],-1,1)))),avoided=failures)
        except ValueError as exc:
            if str(exc) not in ('pole inside footprint','pole on footprint boundary','unsafe near pole','pole or unsafe Mercator aspect','closed set; use periodic longitude','no safe longitude interval'):
                raise
            failures.append(str(exc))
    raise ValueError('墨卡托不能完整容纳当前覆盖范围。请改选等距柱状展开或小星球。'+str(sorted(set(failures))))
