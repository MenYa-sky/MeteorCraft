"""Slider-driven live composition of the current local stitch."""
from copy import copy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from PyQt6 import QtCore, QtGui

from meteor_align import desktop_framing as framing
from meteor_align.panorama_encoding import encode_panorama
from meteor_align.image_input import associated_alpha, normalize
from .application.reference_actions import generated_image, save_preview_ownership


def display(path, folder):
    png = folder/"local-display.png"
    encode_panorama(path,png,dict(format="png",bits=8,color="srgb"))
    image = QtGui.QImage(str(png))
    if image.isNull():
        raise ValueError("构图预览读取失败。")
    return image


class LocalComposition(QtCore.QObject):
    def __init__(self, stitching):
        super().__init__(stitching)
        self.stitch = stitching
        self.page = stitching.page
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(12)
        self.timer.timeout.connect(self.draw)
        self.settle = QtCore.QTimer(self)
        self.settle.setSingleShot(True)
        self.settle.setInterval(140)
        self.settle.timeout.connect(self.commit)
        for slider,_ in self.page.local_sliders.values():
            slider.valueChanged.connect(self.changed)
            slider.sliderReleased.connect(self.commit)
        self.page.reset_local.clicked.connect(self.reset)
        self.page.wrap_slider.valueChanged.connect(self.changed)
        self.page.wrap_slider.sliderReleased.connect(self.commit)
        self.load(None)

    def load(self, record):
        self.timer.stop()
        self.settle.stop()
        self.pending = False
        self.origin = self.pixels = self.proxy = self.points = None
        self.record = record
        composition = self.stitch.composition if record else None
        self.periodic = bool(composition and framing.allows_wrap_offset(composition))
        self.page.wrap_controls.setVisible(self.periodic)
        self.saved = (record or {}).get("local_framing",framing.DEFAULT)
        self.set_values(self.saved)

    def values(self):
        values = {**self.stored_values,
                  **{key: slider.value() / factor for key, (slider, factor) in self.page.local_sliders.items()}}
        values.pop("wrap_offset", None)
        if self.periodic and self.page.wrap_slider.value():
            values["wrap_offset"] = self.page.wrap_slider.value()/10
        return values

    def set_values(self, values):
        # Older projects can carry a crop and framing settings without visible controls.
        self.stored_values = {**framing.DEFAULT, **values}
        self.syncing = True
        try:
            self.page.wrap_slider.setValue(round(self.stored_values.get("wrap_offset", 0.)*10))
            for key,(slider,factor) in self.page.local_sliders.items():
                slider.setValue(round(self.stored_values[key] * factor))
        finally:
            self.syncing = False

    def reset(self):
        if self.stitch.owner.busy or not self.record:
            return
        self.set_values({**self.values(), "wrap_offset": 0.,
                         **{key: framing.DEFAULT[key] for key in self.page.local_sliders}})
        self.changed()
        self.commit()

    def changed(self, *_):
        s = self.stitch
        if getattr(self,"syncing",False) or not self.record or s.owner.busy:
            return
        if not self.pending:
            self.pending = True
            s.overview_timer.stop()
            if s.overview_worker:
                s.overview_worker.requestInterruption()
            s.detail.reset()
            s.loupe.reset()
            self.page.adopt_button.setEnabled(False)
            self.page.export_button.setEnabled(False)
        if not self.timer.isActive():
            self.timer.start()
        if not self.page.wrap_slider.isSliderDown() and not any(w.isSliderDown() for w,_ in self.page.local_sliders.values()):
            self.settle.start()

    def prepare(self):
        if self.proxy is not None:
            return
        s, session = self.stitch, self.stitch.owner.session
        original = self.record.get("local_origin")
        if original:
            root = session.files_dir/"panoramas"
            def verified(signed, suffix):
                path = Path(signed[0]).resolve(strict=True)
                if (path.parent != root or path.suffix != suffix or session._backend.signature(path) != signed):
                    raise ValueError("构图原始预览已经变化。")
                data = path.read_bytes()
                if sha256(data).hexdigest() != path.stem:
                    raise ValueError("构图原始预览校验失败。")
                return data
            pixels = verified(original["image_signature"],".tif")
            signed = original["stitch_geometry"]["pto"]
            raw = verified(signed,".mcs" if Path(signed[0]).suffix == ".mcs" else ".pto")
            backing, spec = framing.unpack(s.composition)
            if not spec or raw != backing or original["stitch_geometry"]["sources"] != self.record["stitch_geometry"]["sources"]:
                raise ValueError("原始构图与当前底图不匹配。")
            with TemporaryDirectory(dir=root) as folder:
                image = display(Path(original["image"]),Path(folder))
            from .stitching import _origin_seams
            seams = _origin_seams(original,raw,pixels,session)
        else:
            original = self.record
            raw,pixels,image,seams = s.composition,s.preview_tiff,s.preview_image,s.preview_seams
            if framing.unpack(raw)[1]:
                raise ValueError("请先恢复局部接片的原始预览。")
        with tifffile.TiffFile(BytesIO(pixels)) as tif:
            page = tif.pages[0]
            self.pixels = normalize(page.asarray(), associated=associated_alpha(page))
            self.icc = page.tags[34675].value
        self.origin = original,raw,pixels,image,seams
        self.points = framing.outline(self.pixels[...,3])
        self.wrap = framing.stitch._composition_parts(raw)[-1]
        self.pixels = framing.premultiplied(self.pixels)
        image = image.scaled(640,640,QtCore.Qt.AspectRatioMode.KeepAspectRatio,QtCore.Qt.TransformationMode.SmoothTransformation).convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
        ptr = image.bits()
        ptr.setsize(image.sizeInBytes())
        proxy = np.frombuffer(ptr,np.uint8).reshape(image.height(),image.bytesPerLine())[:,:image.width()*4]
        self.proxy = framing.premultiplied(proxy.reshape(image.height(),image.width(),4))

    def geometry(self):
        original,raw,*_ = self.origin
        return framing.make_spec(raw,original["native_size"],self.points,self.values())

    def draw(self):
        if not self.pending:
            return
        try:
            self.prepare()
            if self.values() == framing.DEFAULT:
                self.page.view.replace_framed_image(self.origin[3])
                return
            spec = self.geometry()
            size = QtCore.QSize(*spec["target"]["size"]).scaled(640,640,QtCore.Qt.AspectRatioMode.KeepAspectRatio)
            w,h = size.width(),size.height()
            mx,my = framing.maps(spec,(w,h),(0,0,w,h),self.proxy.shape[1::-1],native_canvas=False)
            pixels = framing.remap(self.proxy,mx,my,np.uint8,wrap=self.wrap)
            image = QtGui.QImage(pixels.data,w,h,pixels.strides[0],QtGui.QImage.Format.Format_RGBA8888).copy()
            self.page.view.replace_framed_image(image)
        except (KeyError,OSError,ValueError,RuntimeError) as error:
            self.page.show_detail_error(str(error))

    def commit(self):
        if not self.pending:
            return
        s,session = self.stitch,self.stitch.owner.session
        self.timer.stop()
        self.settle.stop()
        try:
            self.prepare()
            original,raw,tiff,image,seams = self.origin
            values = self.values()
            record = original
            composition = raw
            if values != framing.DEFAULT:
                spec = self.geometry()
                composition = framing.pack(raw,spec)
                w,h = spec["target"]["size"]
                with TemporaryDirectory(dir=Path(original["image"]).parent) as temp:
                    folder = Path(temp)
                    path = folder/"framed.tif"
                    pixels = np.empty((h,w,4),np.uint16)
                    for top in range(0,h,128):
                        bottom = min(h,top+128)
                        mx,my = framing.maps(spec,(w,h),(0,top,w,bottom),self.pixels.shape[1::-1],native_canvas=False)
                        pixels[top:bottom] = framing.remap(self.pixels,mx,my,np.uint16,wrap=self.wrap)
                    if not np.any(pixels[...,3]):
                        raise ValueError("当前构图没有照片覆盖，请调整裁剪。")
                    tifffile.imwrite(path,pixels,photometric="rgb",extrasamples="unassalpha",iccprofile=self.icc,
                                     compression="lzw",resolution=(300,300),metadata=None)
                    image,tiff = display(path,folder),path.read_bytes()
                record = generated_image(session,(None,session.path),tiff,composition,original["stitch_geometry"]["sources"])
                record.update(mode="local",projection=original["projection"],rotation=0.,
                              native_size=spec["native"],local_framing=values,local_origin=original,
                              source_profile=original.get("source_profile"))
                if seams is not None and seams.owners is not None:
                    seams = copy(seams)
                    seams.report = dict(seams.report)
                    seams.bind(composition)
                    save_preview_ownership(session,record,seams,composition,tiff)
            with session.edit():
                session.store_stitch_preview(record)
                session.set_panorama_parameters({**{key:values[key] for key in ("yaw","pitch","roll")},
                    "framing":{key:values[key] for key in framing.DEFAULT if key not in ("yaw","pitch","roll")}})
            self.record,s.frame_record = record,record
            s.composition,s.preview_tiff,s.preview_image,s.preview_seams = composition,tiff,image,seams
            s.native_size = tuple(record["native_size"])
            self.saved = values
            s.outcome = "检查底图预览",f"当前构图 · {image.width()} × {image.height()} 像素"
        except (KeyError,OSError,ValueError,RuntimeError) as error:
            self.set_values(self.saved)
            s.owner.window.show_error(str(error))
        finally:
            self.pending = False
            self.page.view.replace_framed_image(s.preview_image)
            self.page.view._source_size = s.native_size
            self.page.view._show_zoom()
            s.owner._refresh()
            s.overview_timer.start()
