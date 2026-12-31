"""Bind and use a 1.3.1 Pixel↔ICRS v3 model on its selected external TIFF."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from meteor_align import astrometry, stitch_meteor, stitch_stars
from meteor_align.external_tiff import coordinates


def inspect(base, path, ctx):
    image = ctx.verify(base)
    file = Path(path).resolve(strict=True)
    if file.suffix.lower() != ".json" or file.stat().st_size > 8_000_000:
        raise ValueError("请选择不超过 8 MB 的天球模型 JSON")
    stamp = ctx.stamp(file)
    validated = astrometry.inspect_model(file, image, allow_alpha=True)
    source = validated["payload"].get("source_image") or {}
    if not isinstance(source,dict):
        raise ValueError("模型的来源记录无效")
    declared = source.get("path")
    if declared:
        if not isinstance(declared,str):
            raise ValueError("模型的来源路径无效")
        recorded = Path(declared)
        if recorded.is_absolute() and recorded.exists():
            belongs = recorded.samefile(image)
        else:
            belongs = recorded.name.casefold() == image.name.casefold()
        if not belongs:
            raise ValueError("模型声明的来源与采用的共同底图不同")
    if ctx.stamp(file) != stamp or validated["image_signature"] != base["stamp"]:
        raise ValueError("检查时模型或底图已变化，请重新选择")
    return dict(validated, path=str(file), stamp=stamp)


def bound(base, ctx):
    record = base.get("astrometry")
    if base["origin"] != "external" or not record:
        raise ValueError("请先导入外部共同底图的 Pixel↔ICRS 模型")
    ctx.verify(record)
    target = astrometry.bound_model(record,ctx.verify(base))
    return target,record


def rays(directions):
    ra,dec = np.radians(directions).T
    return np.column_stack((np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)))


class Mapping:
    """Map source camera samples directly through the exact imported target model."""
    def __init__(self,camera,target,native,size,landing=(0,0),offset=(0,0)):
        self.camera = camera
        self.target = target
        self.native = native
        self.size = size
        self.pitch,self.center = coordinates(native,size)
        self.landing = np.asarray(landing)
        self.offset = np.asarray(offset)
        if camera.get("kind")=="legacy_icrs":
            source=astrometry.parse_model(camera["payload"])
            if [source.image_width_px,source.image_height_px]!=camera["size"]:
                raise ValueError("旧流星模型与原片尺寸不匹配")
            self.legacy=astrometry.SkyMapping(source,target)
            return
        size = np.asarray(camera["size"])
        self.params = np.asarray(camera["params"])
        self.orientation = np.asarray(camera["orientation"])
        self.rectilinear = camera["kind"] == "rectilinear"
        self.focal = camera["focal"]*np.exp(self.params[3])
        self.principal = (size-1)/2+self.params[4:6]*size
        radius = np.linalg.norm(np.maximum(self.principal,size-1-self.principal))/self.focal
        limit = np.arctan(radius) if self.rectilinear else min(radius,np.pi)
        k1,k2 = self.params[6:8]
        turns = np.polynomial.polynomial.polyroots([1,3*k1,5*k2])
        first_turn = min((float(root.real) for root in turns
                          if abs(root.imag) < 1e-12 and root.real > 0),default=np.inf)
        limit = min(limit,np.sqrt(first_turn))
        self.theta = np.linspace(0,limit,8192)
        self.lens_curve = self.theta*(1+k1*self.theta**2+k2*self.theta**4)

    def forward(self,points):
        points = np.asarray(points)+self.offset
        if hasattr(self,"legacy"):
            return (self.legacy.forward(points)+self.landing-self.center)/self.pitch
        camera = self.camera
        world = stitch_stars.camera_rays(points,np.asarray(camera["size"]),
                                         camera["kind"],camera["focal"],self.params)
        radius = np.linalg.norm(points-self.principal,axis=1)/self.focal
        theta = np.arctan(radius) if self.rectilinear else radius
        k1,k2 = self.params[6:8]
        angle = theta*(1+k1*theta**2+k2*theta**4)
        valid = (theta <= self.theta[-1]) & (angle < np.pi)
        world[~valid] = np.nan
        pixels = self.target.icrs_vectors_to_pixel_points(world @ self.orientation)
        return (pixels+self.landing-self.center)/self.pitch

    def inverse(self,points):
        native = np.asarray(points)*self.pitch+self.center-self.landing
        if hasattr(self,"legacy"):
            return self.legacy.inverse(native)-self.offset
        celestial = rays(self.target.pixel_to_sky_points(native))
        camera = celestial @ self.orientation.T
        lateral = np.linalg.norm(camera[:,:2],axis=1)
        angle = np.arctan2(lateral,camera[:,2])
        # At the optical turning point only the inner monotone interval has
        # an unambiguous inverse. Rectangle corners beyond it are transparent.
        valid = np.isfinite(angle) & (angle <= self.lens_curve[-1]) & (angle < np.pi)
        theta = np.interp(angle,self.lens_curve,self.theta)
        radius = np.tan(theta) if self.rectilinear else theta
        direction = camera[:,:2]/np.maximum(lateral,1e-15)[:,None]
        result = self.principal+direction*(radius*self.focal)[:,None]-self.offset
        result[~valid] = -1
        return result

    def with_offset(self,x,y):
        return Mapping(self.camera,self.target,self.native,self.size,self.landing,self.offset+[x,y])

    def target_bounds(self,boundary,size):
        if not np.isfinite(boundary).all():
            raise ValueError("保留选区在投影奇点，请调整选区")
        lo = np.clip(np.floor(boundary.min(axis=0)-2),[0,0],size).astype(int)
        hi = np.clip(np.ceil(boundary.max(axis=0)+3),[0,0],size).astype(int)
        return (*lo,*hi)


def auto(path,base,target,ctx,row=None):
    measurements = evidence = None
    if row is not None:
        from meteor_align.sky_region import region_contains
        from source_sky import fit_region
        mask, evidence = fit_region(row,path)
        if mask is not None:
            points, size = stitch_stars.peaks(path, limit=2500)
            measurements = (points[region_contains(points,size,mask)][:500], size)
    camera, source, seeds = stitch_stars.solve_photo(path,ctx.cancelled,measurements=measurements)
    if evidence:
        camera["source_astrometry"] = evidence
    table = stitch_stars.engine().star_table
    world = table[:,2:5].astype(float)
    hip = stitch_stars.engine().star_catalog_IDs.reshape(-1)
    size = (base["width"],base["height"])
    shape = np.asarray(camera["size"])
    params = np.asarray(camera["params"]).copy()
    kind,focal = camera["kind"],camera["focal"]
    initial = np.asarray(camera["orientation"])
    rendered = stitch_stars.camera_rays(source,shape,kind,focal,params) @ initial
    distance,ids = cKDTree(world).query(rendered)
    reverse = cKDTree(rendered).query(world)[1]
    reserved = hip[ids]%4 == 0
    source_ids = np.flatnonzero((reverse[ids] == np.arange(len(source))) & (distance < np.deg2rad(.2))
                                & (table[ids,5] < 5.3) & (~reserved | ~np.isin(ids,seeds)))
    catalog = target.icrs_vectors_to_pixel_points(world[ids[source_ids]])
    valid = np.isfinite(catalog).all(axis=1) & ((catalog >= 0) & (catalog < size)).all(axis=1)
    catalog,source_ids = catalog[valid],source_ids[valid]
    points,_ = stitch_stars.external_peaks(base["path"],ctx.cancelled)
    if len(points) < 15 or len(catalog) < 15:
        raise ValueError("导入模型与原片的重叠星场缺少独立核对星")
    distances, nearest = cKDTree(points).query(catalog)
    reverse = cKDTree(catalog).query(points)[1]
    unit = max(.7,max(size)/1600)
    matched = (distances <= 2.6*unit) & (reverse[nearest] == np.arange(len(catalog)))
    source_ids = source_ids[matched]
    measured = points[nearest[matched]]
    hold = reserved[source_ids]
    if (~hold).sum() < 10 or hold.sum() < 5:
        raise ValueError("导入模型的拟合星或独立核对星不足，可手工补点")
    training = source[source_ids[~hold]]
    observed = rays(target.pixel_to_sky_points(measured[~hold]))
    if not np.isfinite(observed).all():
        raise ValueError("拟合星超出导入模型的有效范围")
    params[:3] = 0
    params = stitch_stars.fit_camera(training,observed,shape,kind,focal,initial,params)
    if not stitch_stars.monotone(training,shape,kind,focal,params):
        raise ValueError("定位所得镜头投影不可逆，可手工补点")
    camera.update(orientation=(initial @ Rotation.from_rotvec(params[:3]).as_matrix()).tolist(),
                  params=params.tolist())
    predicted = Mapping(camera,target,size,size).forward(source[source_ids[hold]])
    measured = measured[hold]
    errors = np.linalg.norm(predicted-measured,axis=1)
    p95 = float(np.percentile(errors,95))
    if not np.isfinite(p95) or np.median(errors) > 1.6*unit or p95 > 3*unit:
        raise ValueError(f"导入模型独立星核对未通过（{len(errors)} 颗，P95 {p95:.2f} px），可手工补点")
    return camera,p95,measured.tolist()


def manual(row,base,target):
    from meteor_align.sky_region import region_contains
    from source_sky import fit_region
    source = np.asarray([p["source"] for p in row["pairs"]],float)
    extent = (row["width"],row["height"])
    mask, evidence = fit_region(row,row["path"])
    if not region_contains(source,extent,mask).all():
        raise ValueError("同名星位于已排除的原片天空边缘／地景区域")
    destination = np.asarray([p["target"] for p in row["pairs"]],float)
    world = rays(target.pixel_to_sky_points(destination))
    if not np.isfinite(world).all():
        raise ValueError("同名星超出导入模型的有效范围")
    center = world.mean(axis=0)
    if np.linalg.norm(center) < .5:
        raise ValueError("同名星跨越过大范围，请使用当前原片重叠星区")
    center /= np.linalg.norm(center)
    right = np.cross([0,0,1],center)
    if np.linalg.norm(right) < 1e-5:
        right = np.cross([0,1,0],center)
    right /= np.linalg.norm(right)
    down = np.cross(center,right)
    chart = dict(kind=0,size=[4096,4096],center=[2047.5,2047.5],scale=1.,
                 pose=np.stack((right,down,center)).tolist())
    plane = (world @ np.asarray(chart["pose"]).T)
    if np.any(plane[:,2] <= .05):
        raise ValueError("同名星跨度过大，请使用当前原片重叠星区")
    chart["scale"] = 1800/max(.01,float(np.abs(plane[:,:2]/plane[:,2:]).max()))
    model,_ = stitch_meteor.fit_camera_candidate(source,stitch_meteor.chart_pixels(world,chart),
                                                  [row["width"],row["height"]],chart,
                                                  holdout=None,estimate_focal=True)
    camera = dict(model["camera"])
    if evidence:
        camera["source_astrometry"] = evidence
    size = (base["width"],base["height"])
    mapping = Mapping(camera,target,size,size)
    held = np.asarray([star["source"] for star in model["holdout"]])
    indices = cKDTree(source).query(held)[1]
    measured = destination[indices]
    errors = np.linalg.norm(mapping.forward(held)-measured,axis=1)
    p95 = float(np.percentile(errors,95))
    if not np.isfinite(p95) or p95 > max(3.,3*max(size)/1600):
        raise ValueError(f"独立同名星残差过大（P95 {p95:.2f} px），请重新补点")
    return camera,p95,measured.tolist()
