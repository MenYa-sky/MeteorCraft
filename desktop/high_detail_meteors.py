"""Render accepted meteor selections on the same native grid as panorama details."""
import numpy as np
import tifffile

from high_detail import intersection


class ExternalDetail:
    """Read only the original external TIFF footprint needed by the output tile."""

    def __init__(self, source, native, size, ctx):
        from meteor_align.stitch_meteor_layer import meteor_profile

        self.source,self.native,self.size,self.ctx = source,native,tuple(size),ctx
        with tifffile.TiffFile(ctx.verify(source)) as tif:
            self.profile,self.transfer = meteor_profile(tif.pages[0], True)
        self.composite_window = None

    def render(self, folder, box, cancelled, budget=None, *, observe=None):
        import time
        from meteor_align.external_tiff import viewport_rgba

        start = time.perf_counter()
        path = self.ctx.verify(self.source)
        pixels = viewport_rgba(path,self.native,self.size,box,cancelled)
        if observe:
            observe("read_and_remap_s",time.perf_counter()-start)
        if self.composite_window:
            return self.composite_window(pixels,box,self.profile,cancelled)
        return pixels


class MeteorDetail:
    def __init__(self, doc, ctx, size, layer_only, background=None):
        import sky_mask
        from export_grid import transform
        from meteor_align.stitch_meteor_layer import meteor_profile

        self.ctx, self.size, self.layer_only = ctx, size, layer_only
        self.background = background
        self.background_cache = {}
        self.background_bytes = 0
        base = doc["base"]
        merge = doc["merge"]
        self.method = merge["method"]
        sky = sky_mask.checked(doc, ctx)
        if merge["sky_stamp"] != sky["stamp"]:
            raise ValueError("天空遮罩已变化，请重新合并流星")
        self.dependencies = [base, merge, merge["layer"], sky, sky["tiff"]]
        if doc["ha"]:
            self.dependencies.append(doc["ha"])
        if doc.get("proof"):
            self.dependencies.append(doc["proof"])
        self.mask_path = ctx.verify(sky["tiff"])
        with tifffile.TiffFile(ctx.verify(doc["ha"] or base)) as tif:
            self.profile, self.transfer = meteor_profile(tif.pages[0], True)
        self.pitch, self.offset = transform(doc, ctx, size)
        accepted = {item["id"] for item in merge["ranges"] if not item.get("skipped")}
        if self.method == "sphere":
            self.entries = self._sphere_entries(doc, accepted)
        elif self.method in ("relative", "icrs"):
            self.entries = self._relative_entries(doc, accepted)
        else:
            raise ValueError("当前合成没有可重新绘制的定位数据")
        if not self.entries:
            raise ValueError("已合并的流星选区或定位已变化，请重新合并")

    def _relative_entries(self, doc, accepted):
        from export_meteors import _planes, _rows

        rows = [(row, [c for c in candidates if row["id"]+"/"+c["id"] in accepted])
                for row,candidates in _rows(doc,self.ctx)]
        return [(path,row,report,geometry) for path,row,report,geometry in
                _planes(doc,self.ctx,self.size,[(r,c) for r,c in rows if c],self.method,self.dependencies)
                if geometry is not None]

    def _sphere_entries(self, doc, accepted):
        import sphere_alignment
        from meteor_align.stitch_meteor_layer import meteor_profile, projected_regions

        entries, reference = [], None
        for row in self.ctx.selected(doc, "meteor"):
            self.ctx.check()
            candidates = [c for c in row["candidates"] if c["state"] == 1 and row["id"]+"/"+c["id"] in accepted]
            if not candidates:
                continue
            path = self.ctx.verify(row)
            self.dependencies.append(row)
            model, reference = sphere_alignment._current_model(doc,self.ctx,row,reference)
            if self.size != sphere_alignment._size(doc["base"]):
                model,_ = sphere_alignment._display_model(row["alignment"]["model"],self.size,reference[2])
            with tifffile.TiffFile(path) as tif:
                profile,_ = meteor_profile(tif.pages[0], True)
            for candidate in candidates:
                polygon = candidate["polygon"]
                corrected = sphere_alignment.sphere_local.corrected(model,candidate,1/self.pitch)
                local = sphere_alignment._shift_model(corrected,np.asarray(candidate.get("landing",(0,0)))/self.pitch)
                regions,_ = projected_regions(polygon,local,self.size)
                entries.append((path,profile,polygon,local,regions))
        if reference:
            self.dependencies.extend(sphere_alignment._reference_inputs(doc,reference[0]))
        return entries

    def paint(self, base, bounds, profile, cancelled):
        from meteor_align.stitch_meteor_layer import display_meteor_pixels

        self.ctx.check()
        if profile != self.profile or base.ndim != 3 or base.shape[2] != 4:
            raise ValueError("全景与流星合成的源颜色配置不匹配")
        for item in self.dependencies:
            self.ctx.verify(item)
        sky = tifffile.memmap(self.mask_path, mode="r")
        try:
            pixels = self._sphere(base,bounds,sky,cancelled) if self.method == "sphere" else self._relative(base,bounds,sky)
        finally:
            sky._mmap.close()
        for item in self.dependencies:
            self.ctx.verify(item)
        return display_meteor_pixels(pixels, profile, self.transfer)

    def _sphere(self, base, bounds, matte, cancelled):
        from meteor_align.target_sky import clip_signal
        from meteor_align.stitch_meteor_layer import _resample, blend_signal, straight_layer

        x,y = bounds[:2]
        grid = None if self.pitch == 1 and not np.any(self.offset) else (self.pitch,self.offset)
        composite,layer = base.copy(),np.zeros_like(base)
        for path,source_profile,polygon,model,regions in self.entries:
            self.ctx.check()
            for (ys,xs),alpha,flux in _resample(polygon,path,model,source_profile,self.profile,self.transfer,
                                               self.size,cancelled,clip=bounds,boxes=regions):
                alpha,flux = clip_signal(matte,grid,(ys,xs),alpha,flux)
                area = np.s_[ys.start-y:ys.stop-y,xs.start-x:xs.stop-x]
                blend_signal(base[area],composite[area],layer[area],alpha,flux,self.transfer)
        if self.layer_only:
            straight_layer(base,composite,layer)
            return layer
        return composite

    def _background_patch(self, path, row, report, geometry, matte):
        from export_meteors import _box, _sample
        from meteor_align.meteor_background import apply_protected_offset, fit_background_offset, offsets_at
        from meteor_align.stitch_meteor_layer import _linear

        key = report["id"]
        if key in self.background_cache:
            return self.background_cache[key]
        l,t,r,b = _box(geometry[3],self.size,padding=70)
        if (r-l)*(b-t) > 4_000_000:
            raise ValueError("校样流星背景范围过大，请以已生成的校样核对")
        sampled = _sample(path,row,report.copy(),geometry,matte,self.size,self.profile,self.transfer,
                          self.ctx,16,background=True)
        if sampled is None:
            return None
        bounds,rgb,alpha,surround,valid,selection = sampled
        base = self.background(bounds)
        valid &= base[...,3] > 0
        try:
            fit = fit_background_offset(surround,_linear(base[...,:3],self.transfer),valid,selection)
        except ValueError:
            pass  # The delivery renderer also keeps the original signal if the fit cannot be verified.
        else:
            y,x = np.nonzero(alpha > 0)
            rgb[y,x],_ = apply_protected_offset(rgb[y,x],offsets_at(fit,x,y))
        cached = bounds,rgb,alpha
        cost = rgb.nbytes+alpha.nbytes
        if cost <= 24<<20:
            if self.background_bytes+cost > 24<<20:
                self.background_cache.clear()
                self.background_bytes = 0
            self.background_cache[key] = cached
            self.background_bytes += cost
        return cached

    def _relative(self, base, bounds, matte):
        from export_grid import mask_samples
        from export_meteors import _aligned, _box
        from meteor_align.stitch_meteor_layer import _encoded, _linear

        x,y = bounds[:2]
        layer = np.zeros_like(base)
        for path,row,report,geometry in self.entries:
            self.ctx.check()
            mapping,alpha_box,alpha,boundary,pitch,offset,source_sky = geometry
            box = intersection(bounds,_box(boundary,self.size,padding=70 if self.background else 1))
            if box is None:
                continue
            l,t,r,b = box
            if self.background:
                result = self._background_patch(path,row,report,geometry,matte)
                if result is None:
                    continue
                area,rgb,a = result
                l0,t0 = area[:2]
                rgb,a = rgb[t-t0:b-t0,l-l0:r-l0],a[t-t0:b-t0,l-l0:r-l0]
            else:
                coverage = mask_samples(matte,pitch,offset,box).astype(np.float32)/255
                if not coverage.any():
                    continue
                result = _aligned(path,row,mapping,box,alpha_box,alpha,self.profile,self.transfer,self.ctx,source_sky)
                if result is None:
                    continue
                rgb,a,_,_ = result
                a *= coverage
            previous = layer[t-y:b-y,l-x:r-x]
            weight = (previous[...,3].astype(np.float32)/65535)*(1-a)
            total = a+weight
            mix = rgb*a[...,None]+_linear(previous[...,:3],self.transfer)*weight[...,None]
            np.divide(mix,total[...,None],out=mix,where=total[...,None] > 1e-7)
            previous[...,:3] = _encoded(mix,self.transfer)
            previous[...,3] = np.rint(np.clip(total,0,1)*65535).astype(np.uint16)
            previous[previous[...,3] == 0] = 0
        if self.layer_only:
            return layer
        a = layer[...,3:]/np.float32(65535)
        weight = (1-a)*(base[...,3:]/np.float32(65535))
        total = a+weight
        mix = _linear(layer[...,:3],self.transfer)*a+_linear(base[...,:3],self.transfer)*weight
        np.divide(mix,total,out=mix,where=total > 1e-7)
        result = base.copy()
        result[...,:3] = np.where(a > 0,_encoded(mix,self.transfer),base[...,:3])
        result[...,3:4] = np.rint(total*65535).astype(np.uint16)
        return result
