"""Place meteor photographs on the spherical chart of the selected panorama."""
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import storage
from .desktop_stitch import _Native, _composition_parts, _field_radius, _panorama_fields, _validate_alignment
from .hugin_geometry import tool
from .project import signature
from .reuse_cache import fingerprint
from .stitch_stars import camera_rays, check, engine, identify, monotone, peaks, rotation, solve_photo


_FIELD_VERSION = 1
_MAX_FIELD_BYTES = 2_000_000


def detail_record(record, preview):
    """Keep the adopted image's own seam and size when the panorama editor moves on."""
    result = dict(record)
    if (preview and record.get("stitch_geometry") and record["stitch_geometry"] == preview.get("stitch_geometry")
            and record["image_signature"] == preview.get("image_signature")):
        for field in ("preview_ownership", "native_size"):
            if preview.get(field):
                result.setdefault(field, preview[field])
    return result


def display_size(record):
    """Return the physical sampling grid only for a signed native panorama."""
    stamp = (record.get("stitch_geometry") or {}).get("pto")
    size = record.get("native_size")
    if (stamp and str(stamp[0]).lower().endswith(".mcs") and isinstance(size,(list,tuple))
            and len(size)==2 and all(type(v) is int and 2<=v<=500000 for v in size)):
        return list(size)
    return list(record["size"])


def geometry(record):
    if record.get('flavor') == 'external':
        from .external_panorama import verified_chart
        stamp = signature(record['image'])
        if stamp != record.get('image_signature'):
            raise ValueError("外部全景 TIFF 已变化，请重新选择底图并对齐。")
        chart = verified_chart(record)
        if chart is None:
            raise ValueError("外部全景尚无经留出星核对的投影，请先用有共同星场的流星原片自动对齐。")
        return chart, None, [stamp]
    saved = record.get('stitch_geometry') or {}
    if not saved.get('sources'):
        raise ValueError("这张工程底图尚未保存拼接几何，请重新生成并采用底图。")
    deps = [saved.get('pto'), *saved['sources']]
    _check_signatures(deps)
    path = Path(deps[0][0])
    from .desktop_framing import unpack
    data = path.read_bytes()
    _, local = unpack(data)
    line,crop,_,layers,_ = _composition_parts(data)
    size = local["target"]["size"] if local else [crop[1]-crop[0], crop[3]-crop[2]]
    if list(record['size']) != size or len(layers) != len(deps)-1:
        raise ValueError("底图画布或原片张数与拼接几何不一致，请重新生成底图。")
    from . import native29
    raw, _ = unpack(data)
    paths = [Path(row[0]) for row in deps[1:]]
    if native29.native(raw):
        native29.load(raw, paths, None if local else Path(record["image"]).read_bytes())
    else:
        _validate_alignment(path, paths)
    if local:
        return {**local["target"], "raw_chart":local["base"]}, path, deps
    kind,w,h,fov = _panorama_fields(line)
    if kind not in (0,1,2,4,5,6):
        raise ValueError("当前底图投影尚未支持流星定位。")
    return dict(kind=kind, center=[(w-1)/2-crop[0],(h-1)/2-crop[2]],
                scale=w/(2*_field_radius(kind,fov/2)), size=record['size']), path, deps


def _check_signatures(deps):
    if any(not signed or signature(signed[0]) != signed for signed in deps):
        raise ValueError("底图、拼接几何或参与拼接的原片已变化，请重新生成底图。")


def base_identity(record, chart, deps):
    return {"image": record["image_signature"], "chart": chart, "geometry": deps}


def all_stitch_candidates_rejected(row):
    model = row.get("stitch_alignment")
    candidates = model.get("candidates") if isinstance(model, dict) else None
    return isinstance(candidates, list) and bool(candidates) and all(
        isinstance(candidate, dict) and candidate.get("decision") == "rejected" for candidate in candidates
    )


def check_migrated_sources(project):
    for row in project.get("sources", []):
        if (row.get("stitch_migration_error") and row.get("usage") in ("both", "meteor")
                and row.get("meteor_enabled", row.get("enabled", True)) and not all_stitch_candidates_rejected(row)):
            raise ValueError(f"{row['id']} 的新版底图落点待复查，请先核对。")


def current_alignment(source, binding, identity):
    if source.get("stitch_migration_error"):
        return False
    model = source.get("stitch_alignment")
    if not isinstance(model, dict) or source.get("binding") != binding or model.get("chart") != identity["chart"]:
        return False
    if "base_identity" in model:
        return model["base_identity"] == identity
    # Older projects record the source/target pair and the complete PTO identity.
    # Geometry validation also checks the PTO's image order against the live inputs.
    return model.get("geometry_signature") == identity["geometry"][0]


def chart_rays(points, chart):
    plane = (np.asarray(points)-chart['center'])/chart['scale']
    if "axes" in chart:
        plane = plane @ chart["axes"]
    rays = _plane_rays(plane, chart["kind"])
    return rays @ chart["pose"] if "pose" in chart else rays


def _plane_rays(plane, kind):
    u,v = plane.T
    if kind==4:
        r2=u*u+v*v
        return np.column_stack([2*u,2*v,1-r2])/(1+r2)[:,None]
    if kind==0:
        ray=np.column_stack([u,v,np.ones_like(u)])
        return ray/np.linalg.norm(ray,axis=1)[:,None]
    if kind==6:
        return np.column_stack([np.tanh(u),np.sin(v)/np.cosh(u),np.cos(v)/np.cosh(u)])
    lat=v if kind==2 else np.arctan(v) if kind==1 else np.arctan(np.sinh(v))
    return np.column_stack([np.sin(u)*np.cos(lat),np.sin(lat),np.cos(u)*np.cos(lat)])


def chart_pixels(rays, chart):
    if "pose" in chart:
        rays = np.asarray(rays) @ np.asarray(chart["pose"]).T
    x,y,z=np.asarray(rays).T
    kind=chart['kind']
    with np.errstate(divide='ignore',invalid='ignore'):
        if kind in (0,4):
            den=z if kind==0 else 1+z
            xy=np.column_stack([x,y])/np.where(den>1e-10,den,np.nan)[:,None]
        elif kind==6:
            xy=np.column_stack([np.arcsinh(x/np.hypot(y,z)),np.arctan2(y,z)])
        else:
            slope=y/np.hypot(x,z)
            v=np.arctan(slope) if kind==2 else slope if kind==1 else np.arcsinh(slope)
            xy=np.column_stack([np.arctan2(x,z),v])
    if "axes" in chart:
        xy = xy @ np.asarray(chart["axes"]).T
    return xy*chart['scale']+chart['center']


def framed_points(points, chart):
    if "raw_chart" not in chart:
        return points
    return chart_pixels(chart_rays(points, chart["raw_chart"]), chart)


def correction_basis(xy,chart):
    u,v=((xy-chart['center'])/(chart['size'][0]*.18)).T
    return np.column_stack([np.ones(len(u)),u,v,u*u,v*v,u*v])


def forward(points, model):
    photo,chart=model['camera'],model['chart']
    rays=camera_rays(np.asarray(points),np.asarray(photo['size']),photo['kind'],photo['focal'],np.asarray(photo['params']))
    xy=chart_pixels(rays@np.asarray(photo['orientation']),chart)
    if 'correction' in model:
        xy+=correction_basis(xy,chart)@np.asarray(model['correction'])
    return xy


def original_pairs(native, pto, index, path, chart, origin, cancelled):
    stars, _ = peaks(path)
    if len(stars) < 12:
        raise ValueError("原片可辨星点不足。")
    raw = native.transform(pto, np.column_stack([np.full(len(stars), index), stars]))
    raw[(raw == -1).all(axis=1)] = np.nan
    projected = framed_points(raw - origin, chart)
    valid = np.isfinite(projected).all(axis=1) & ((projected >= 0) & (projected < chart["size"])).all(axis=1)
    rays = chart_rays(projected[valid], chart)
    hits, world, orient = identify(rays, cancelled, windows=6)
    catalog = engine().star_table[:, 2:5]
    distances, indices = cKDTree(catalog).query(rays @ orient)
    reverse = cKDTree(rays @ orient).query(catalog)[1]
    paired = (distances < np.deg2rad(.12)) & (reverse[indices] == np.arange(len(rays)))
    anchors = {int(key): dict(frame=path.name, original=point.tolist(), canvas=pixel.tolist())
               for key, point, pixel in zip(indices[paired], stars[valid][paired], projected[valid][paired])}
    return projected[valid][hits], world, orient, anchors


def _measure_field(record, chart, pto, deps, cancelled, progress):
    import tifffile
    sources=[Path(row[0]) for row in deps[1:]]
    _,crop,_,_,_=_composition_parts(pto.read_bytes())
    origin=np.array([crop[0],crop[2]])
    centers=[]
    for i,path in enumerate(sources):
        with tifffile.TiffFile(path) as tif:
            h,w=tif.pages[0].shape[:2]
        centers.append([i,(w-1)/2,(h-1)/2])
    with TemporaryDirectory(dir=storage.cache_dir('meteor-stitch')) as folder:
        from .native29 import mapping
        native=mapping(pto,sources,_Native(Path(folder),cancelled))
        locations=framed_points(native.transform(pto,centers)-origin, chart)
        order=np.argsort(np.linalg.norm(locations-np.asarray(chart['size'])/2,axis=1))
        for i in order:
            check(cancelled)
            progress(f'从拼接原片识别星点 · {sources[i].name}')
            try:
                seed_pixels,world,orient,anchors=original_pairs(native,pto,i,sources[i],chart,origin,cancelled)
                break
            except ValueError:
                continue
        else:
            raise ValueError("拼接原片中未找到可识别的星场，请在底图重叠区补选同名星。")
    frames = dict(pto=pto, origin=origin, paths=sources, centers=locations, scanned={int(i)})
    # Refine the sky-to-canvas mapping on stars actually visible in the blend.
    catalog=engine().star_table
    hip=engine().star_catalog_IDs.reshape(-1)
    sky=catalog[:,2:5].astype(float)@orient.T
    xy=chart_pixels(sky,chart)
    width,height=chart['size']
    inside=np.isfinite(xy).all(axis=1)&((xy>=0)&(xy<[width,height])).all(axis=1)
    if chart['kind']==4:
        # Use the visible region around the calibration stars; widen to cover the sky.
        radius=np.median(np.linalg.norm(seed_pixels-chart['center'],axis=1))+chart['scale']
        inside &= np.linalg.norm(xy-chart['center'],axis=1)<radius
    stars,_=peaks(record['image'],limit=2500)
    # Work in local sky regions to keep terrain peaks from dominating brightness ranks.
    skyset=xy[inside & (catalog[:,5]<4)]
    if not len(skyset) or len(stars)<12:
        raise ValueError("底图上的可辨星点不足，请人工补点。")
    co=np.zeros((6,2))
    basis=correction_basis(xy[inside],chart)
    indices=np.flatnonzero(inside)
    for mag,rad in [(2.9,12),(3.2,8),(3.8,6),(4.8,4)]:
        sel=(hip[indices]%4!=0)&(catalog[indices,5]<mag)
        q=xy[indices[sel]]+basis[sel]@co
        d,j=cKDTree(stars).query(q)
        reverse = cKDTree(q).query(stars)[1] if len(q) else np.empty(0, int)
        good=(d<rad*width/1600) & (reverse[j]==np.arange(len(j)))
        if good.sum()<12:
            continue
        M=basis[sel][good]
        residual=stars[j[good]]-xy[indices[sel][good]]
        if np.linalg.matrix_rank(M)<6 or np.linalg.cond(M)>200:
            co[:] = 0
            co[0] = np.median(residual,axis=0)
            continue
        co=least_squares(lambda c:(M@c.reshape(6,2)-residual).ravel(),co.ravel(),
                         loss='soft_l1',f_scale=.85).x.reshape(6,2)
    seed_ids=cKDTree(catalog[:,2:5]).query(world)[1]
    return chart,orient,co,stars,seed_ids,anchors,frames,deps


def _field_record(prepared, key):
    _, orientation, correction, stars, seeds, anchors, frames, _ = prepared
    return dict(key=key, orientation=orientation.tolist(), correction=correction.tolist(),
                stars=stars.tolist(), seeds=seeds.tolist(), anchors=anchors,
                centers=frames['centers'].tolist(), seed_frame=next(iter(frames['scanned'])))


def _read_field(path, key, chart, pto, deps):
    with storage.cache_file(path).open('rb') as stream:
        raw = stream.read(_MAX_FIELD_BYTES + 1)
    if len(raw) > _MAX_FIELD_BYTES:
        raise ValueError('底图星场缓存过大。')
    data = json.loads(raw)
    if data['key'] != key:
        raise ValueError('底图星场缓存与工程依据不一致。')

    def array(name, shape):
        values = np.asarray(data[name], dtype=np.float64)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError('底图星场缓存数据无效。')
        return values

    paths = [Path(row[0]) for row in deps[1:]]
    orientation = array('orientation', (3, 3))
    correction = array('correction', (6, 2))
    stars = array('stars', (len(data['stars']), 2))
    centers = array('centers', (len(paths), 2))
    seeds = data['seeds']
    frame = data['seed_frame']
    if (not np.allclose(orientation @ orientation.T, np.eye(3), atol=1e-7)
            or not 12 <= len(stars) <= 2500 or not isinstance(seeds, list) or not 8 <= len(seeds) <= 80
            or type(frame) is not int or not 0 <= frame < len(paths) or len(data['anchors']) > 500):
        raise ValueError('底图星场缓存结构无效。')
    catalog_size = len(engine().star_table)
    if any(type(index) is not int or not 0 <= index < catalog_size for index in seeds):
        raise ValueError('底图星场缓存索引无效。')
    anchors = {}
    for index, anchor in data['anchors'].items():
        if (not 0 <= int(index) < catalog_size or anchor['frame'] != paths[frame].name
                or any(np.asarray(anchor[name]).shape != (2,) or not np.isfinite(anchor[name]).all()
                       for name in ('original', 'canvas'))):
            raise ValueError('底图星场缓存锚点无效。')
        anchors[int(index)] = anchor
    _,crop,_,_,_ = _composition_parts(pto.read_bytes())
    frames = dict(pto=pto, origin=np.array([crop[0],crop[2]]), paths=paths, centers=centers, scanned={frame})
    return chart, orientation, correction, stars, np.asarray(seeds, dtype=int), anchors, frames, deps


def prepare(record, cancelled, progress):
    chart, pto, deps = geometry(record)
    observed = [record['image_signature'], *deps]
    _check_signatures(observed)
    check(cancelled)
    cache_path = None
    try:
        database = storage.ROOT / 'resources/catalogs/tetra3-default.npz'
        tools = [signature(database), signature(tool('pano_trafo'))]
        key = fingerprint([_FIELD_VERSION, base_identity(record, chart, deps), tools])
        cache_path = storage.cache_dir('meteor-stitch-fields') / (key + '.json')
        result = _read_field(cache_path, key, chart, pto, deps)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        result = None
    if result is not None:
        _check_signatures([*observed, *tools])
        check(cancelled)
        try:
            os.utime(storage.cache_file(cache_path), None)
        except (OSError, ValueError):
            pass
        progress('复用工程底图星场')
        return result
    result = _measure_field(record, chart, pto, deps, cancelled, progress)
    _check_signatures(observed)
    check(cancelled)
    if cache_path is not None:
        _check_signatures(tools)
        try:
            field = _field_record(result, key)
            payload = json.dumps(field, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
            if len(payload) <= _MAX_FIELD_BYTES:
                storage.save_cache_index(cache_path, field)
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).warning('底图星场缓存未保存：%s', error)
    return result


def solve(path,prepared,cancelled, *, measurements=None):
    chart,orient,co,targets,base_seeds,anchors,frames,_=prepared
    # Extra anchors belong to this photo and must not affect any later solve.
    anchors = anchors.copy()
    frames = {**frames, 'scanned': frames['scanned'].copy()}
    photo,points,seeds=(solve_photo(path,cancelled) if measurements is None else
                        solve_photo(path,cancelled,measurements=measurements))
    catalog=engine().star_table
    hip=engine().star_catalog_IDs.reshape(-1)
    rays=camera_rays(points,np.array(photo['size']),photo['kind'],photo['focal'],np.array(photo['params']))
    world=rays@np.array(photo['orientation'])
    dist,indices=cKDTree(catalog[:,2:5]).query(world)
    reverse=cKDTree(world).query(catalog[:,2:5])[1]
    unique=(reverse[indices]==np.arange(len(points)))
    good=unique&(dist<np.deg2rad(.2))&(catalog[indices,5]<4.8)
    photo['orientation']=(np.array(photo['orientation'])@orient.T).tolist()
    model=dict(camera=photo,chart=chart,correction=co.tolist())
    predicted=forward(points,model)
    inside=np.isfinite(predicted).all(axis=1)&((predicted>=0)&(predicted<chart['size'])).all(axis=1)
    candidates=np.flatnonzero(good&inside&(hip[indices]%4==0)&~np.isin(indices,np.r_[seeds,base_seeds]))
    if len(candidates)<5:
        raise ValueError("重叠星场中的独立核对星不足，请在流星轨迹周围补选同名星。")
    # Identify each holdout by its catalog position, independently of the source pixel prediction.
    cxy=chart_pixels(catalog[indices[candidates],2:5]@orient.T,chart)
    cxy+=correction_basis(cxy,chart)@co
    ds,j=cKDTree(targets).query(cxy)
    rev=cKDTree(cxy).query(targets)[1]
    ok=(ds<2.8*chart['size'][0]/1600)&(rev[j]==np.arange(len(j)))
    use=candidates[ok]
    errors=np.linalg.norm(predicted[use]-targets[j[ok]],axis=1)
    if len(use)<5 or np.percentile(errors,95)>3*chart['size'][0]/1600:
        raise ValueError(f"独立星核对未通过（{len(use)} 颗），请补选分散的同名星。")
    shared = [a for a in np.flatnonzero(good & inside) if int(indices[a]) in anchors]
    if len(shared) < 4:
        center = np.median(predicted[good & inside],axis=0)
        order = np.argsort(np.linalg.norm(frames["centers"]-center,axis=1))
        with TemporaryDirectory(dir=storage.cache_dir("meteor-stitch")) as folder:
            from .native29 import mapping
            native = mapping(frames["pto"],frames["paths"],_Native(Path(folder),cancelled))
            for frame in order:
                check(cancelled)
                if int(frame) in frames["scanned"]:
                    continue
                frames["scanned"].add(int(frame))
                try:
                    _, _, _, more = original_pairs(native, frames["pto"], frame, frames["paths"][frame],
                                                   chart, frames["origin"], cancelled)
                except ValueError:
                    continue
                anchors.update(more)
                shared = [a for a in np.flatnonzero(good & inside) if int(indices[a]) in anchors]
                if len(shared) >= 4:
                    break
    if len(shared) < 4:
        raise ValueError("与已定位拼接原片共同识别的星点不足，请在重叠星区补选同名星。")
    model['original_pairs'] = [dict(hip=int(hip[indices[a]]), source=points[a].tolist(),
                                     **anchors[int(indices[a])]) for a in shared]
    model["seed_hip"] = hip[np.unique(np.r_[seeds,base_seeds])].astype(int).tolist()
    model['holdout']=[dict(hip=int(hip[indices[a]]),source=points[a].tolist(),target=b.tolist(),
                           predicted=predicted[a].tolist()) for a,b in zip(use,targets[j[ok]])]
    return model,dict(holdout_stars=len(use),holdout_median_px=float(np.median(errors)),
                      holdout_p95_px=float(np.percentile(errors,95)))

def manual_fit(source,target,size,chart, *, holdout=None, estimate_focal=False):
    """Reserve distributed pairs before solving the new photograph's camera."""
    model, metrics = fit_camera_candidate(source,target,size,chart,holdout=holdout,estimate_focal=estimate_focal)
    p95 = metrics['holdout_p95_px']
    if p95 > 3*chart['size'][0]/1600:
        raise ValueError(f"补点后的留出星 P95 {p95:.2f} px，请检查点序或在轨迹周围增加同名星。")
    return model, metrics


def fit_camera_candidate(source,target,size,chart, *, holdout, estimate_focal):
    """Fit a physical camera. Callers must validate accuracy before adopting it."""
    from scipy.spatial.transform import Rotation
    source,target=np.asarray(source,float),np.asarray(target,float)
    size=np.asarray(size,float)
    if source.shape!=target.shape or source.ndim!=2 or source.shape[1]!=2 or len(source)<8:
        raise ValueError("请依次选择至少 8 对同名星，包括轨迹附近的星。")
    for xy,extent in ((source,size),(target,np.asarray(chart['size']))):
        if not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>extent-1):
            raise ValueError("点选坐标超出图像。")
        if (cKDTree(xy).query(xy,k=2)[0][:,1]<2).any():
            raise ValueError("有重复或过近的星，请选择分散的同名星。")
        sv=np.linalg.svd(xy-xy.mean(axis=0),compute_uv=False)
        if sv[1]<.07*sv[0]:
            raise ValueError("星点接近直线，请在两侧补点。")
    direction=chart_rays(target,chart)
    hold=np.arange(len(source))%4==0 if holdout is None else np.asarray(holdout, dtype=bool)
    if hold.shape != (len(source),) or hold.sum()<2 or (~hold).sum()<4:
        raise ValueError("留出星分布不足，请在重叠区四周补点。")
    focal = size[0]*.4
    if estimate_focal:
        # The angular scale of training pairs also supports narrow telescope fields.
        from scipy.spatial.distance import pdist
        sample = np.flatnonzero(~hold)
        sample = sample[np.linspace(0,len(sample)-1,min(100,len(sample)),dtype=int)]
        angles = 2*np.arcsin(np.clip(pdist(direction[sample])/2,0,1))
        usable = angles > 1e-7
        if usable.any():
            focal = float(np.median(pdist(source[sample])[usable]/angles[usable]))
    best=None
    for kind in ('rectilinear','equidistant'):
        zero=np.zeros(8)
        initial=rotation(camera_rays(source[~hold],size,kind,focal,zero),direction[~hold])
        def make(v):
            params=zero.copy()
            params[3],params[6]=v[3:]
            camera=dict(params=params.tolist(),size=size.tolist(),focal=focal,kind=kind,
                        orientation=(initial@Rotation.from_rotvec(v[:3]).as_matrix()).tolist())
            return dict(camera=camera,chart=chart)
        def residual(v):
            delta=forward(source[~hold],make(v))-target[~hold]
            return np.nan_to_num(delta,nan=1e5,posinf=1e5,neginf=-1e5).ravel()
        v=least_squares(residual,np.zeros(5),bounds=([-1,-1,-1,-1.4,-.25],[1,1,1,1.4,.25]),
                        loss='soft_l1').x
        cost=np.mean(residual(v)**2)
        if best is None or cost<best[0]:
            best=cost,make(v)
    model=best[1]
    pred=forward(source,model)
    errors=np.linalg.norm(pred-target,axis=1)
    p95=float(np.percentile(errors[hold],95))
    camera = model['camera']
    physical = monotone(source,size,camera['kind'],camera['focal'],np.array(camera['params']))
    if not physical or not np.isfinite(errors).all():
        raise ValueError("拟合的镜头投影不可逆或星点落在无效区域。")
    model['holdout']=[dict(source=a.tolist(),target=b.tolist(),predicted=c.tolist())
                      for a,b,c in zip(source[hold],target[hold],pred[hold])]
    return model,dict(point_count=len(source),holdout_stars=int(hold.sum()),holdout_p95_px=p95,
                      holdout_median_px=float(np.median(errors[hold])),residuals_px=errors.tolist())

def locate_candidates(path, model, reference, cancelled):
    """Keep local evidence beside each candidate; whole-field accuracy alone is insufficient."""
    import tifffile
    from .external_tiff import visible_outlines
    from .meteor_detect import detect
    check(cancelled)
    found = detect(path)
    check(cancelled)
    outlines = [forward(item["polygon"], model) for item in found["candidates"]]
    with tifffile.TiffFile(reference) as tif:
        width = tif.pages[0].imagewidth
        visibility = visible_outlines(tif, outlines, cancelled)
    measured = np.array([row["target"] for row in model["holdout"]])
    predicted = np.array([row["predicted"] for row in model["holdout"]])
    camera = model["camera"]
    candidates = []
    for item, outline, visible in zip(found["candidates"], outlines, visibility):
        points = np.asarray(item["polygon"])
        if not np.isfinite(outline).all():
            candidates.append(dict(id=item["id"], source=item["polygon"], target=[], local_status="超出投影范围"))
            continue
        center = outline.mean(axis=0)
        distances = np.linalg.norm(measured-center, axis=1)
        idx = int(np.argmin(distances))
        in_domain = monotone(points,np.asarray(camera["size"]),camera["kind"],camera["focal"],np.asarray(camera["params"]))
        supported = (visible and in_domain and max(cKDTree(measured).query(outline)[0]) <= width*.04)
        candidates.append(dict(id=item["id"], source=item["polygon"], target=outline.tolist(),
                               local_status="附近有核对星" if supported else "轨迹位置待核对",
                               nearest_distance_px=float(distances[idx]),
                               nearest_error_px=float(np.linalg.norm(predicted[idx]-measured[idx]))))
    return candidates
