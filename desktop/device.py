"""Owned by the Qt GUI thread. All uploaded pixels are copied before return."""
import ctypes as C
from pathlib import Path
from collections import OrderedDict
from PyQt6.QtGui import QImage
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from app_runtime import BUNDLED, LOGS as CACHE
P, I = C.c_void_p, C.c_int


def library():
    directory=ROOT/'runtime' if BUNDLED else ROOT/'.cache'/'desktop'
    dll = C.CDLL(str(directory / 'MeteorCraftViewer.dll'))
    for name, result, args in (
        ('Create', P, [P,I]), ('Destroy', None, [P]), ('Drop', None, [P,I]),
        ('Upload', I, [P,I,P,I,I,I,I,I]), ('Begin', I, [P,I,I]),
        ('Layer', I, [P,I,P]), ('Panorama', I, [P,I,P]), ('Present', I, [P,P,I,C.c_float]),
        ('Framed', I, [P,I,P,P,I]),
        ('Read', I, [P,P,I,I,I,I])
    ):
        try: entry = getattr(dll, 'View'+name)
        except AttributeError as exc: raise OSError('MeteorCraftViewer 缺少接口 View'+name) from exc
        entry.argtypes, entry.restype = args, result
    return dll


def check(hr):
    if hr < 0:
        hresult = hr & 0xffffffff
        error = OSError(f'D3D11 HRESULT 0x{hresult:08X}')
        error.hresult = hresult
        raise error


class Device:
    def __init__(self, hwnd, warp=False, budget=256 << 20):
        self.lib = library()
        self.hwnd = hwnd
        self.handle = None
        self.budget = budget
        self.textures = OrderedDict()
        self.uploads = self.resident = self.serial = self.frames = self.resets = 0
        self.create(warp)

    def create(self, warp=False):
        self.close()
        self.warp = warp
        self.handle = self.lib.ViewCreate(self.hwnd, int(warp))
        if not self.handle and not warp:
            self.warp = True
            self.handle = self.lib.ViewCreate(self.hwnd, 1)
        if not self.handle:
            raise OSError('D3D11 设备创建失败')
        self.resets += 1

    def close(self):
        if self.handle:
            self.lib.ViewDestroy(self.handle)
            self.handle = None
        self.textures.clear()
        self.resident = 0

    def begin(self, w, h):
        self.dims = w, h
        check(self.lib.ViewBegin(self.handle, w, h))

    def cache(self, key, image, mip=True):
        if key in self.textures:
            self.textures.move_to_end(key)
            return self.textures[key][0]
        high = image.format() == QImage.Format.Format_RGBA64
        if not high:
            image = image.convertToFormat(QImage.Format.Format_ARGB32)
        cost = image.sizeInBytes()
        w,h=image.width(),image.height()
        while mip and (w>1 or h>1):
            w,h=max(1,w//2),max(1,h//2)
            cost+=w*h*(8 if high else 4)
        if cost > self.budget:
            raise ValueError('单纹理超出缓存预算')
        while self.textures and self.resident + cost > self.budget:
            _, (old, size) = self.textures.popitem(last=False)
            self.lib.ViewDrop(self.handle, old)
            self.resident -= size
        self.serial += 1
        check(self.lib.ViewUpload(self.handle, self.serial, int(image.constBits()),
            image.width(), image.height(), image.bytesPerLine(), high, mip))
        self.textures[key] = self.serial, cost
        self.uploads += 1
        self.resident += cost
        return self.serial

    def layer(self, key, image, rect, clip, effect=0, gain=1, rotation=0, projection=0, weights=(1,1,1,1), mip=True):
        if rect[2] <= 0 or rect[3] <= 0 or clip[0] >= clip[2] or clip[1] >= clip[3]:
            return
        args = (C.c_float*16)(*rect, *clip, effect, gain, rotation, projection, *weights)
        check(self.lib.ViewLayer(self.handle, self.cache(key,image,mip), args))

    def panorama(self, key, image, rect, clip, spec, wrap, *, overview_grid=False, encoding=0):
        """Draw the original overview using the chart of the current framing.

        Encoding 0 uses linear premultiplied RGBA64. Other codes from color_management
        use straight source samples on the committed overview grid.
        Pass the same key as its ordinary overview layer to share the GPU upload.
        Rect and clip use physical canvas pixels. Begin and present as usual.
        """
        if image.format() != QImage.Format.Format_RGBA64 or image.isNull():
            raise ValueError('全景构图需要线性预乘 RGBA64 概览')
        try:
            dest = np.asarray(rect, dtype=float).reshape(4)
            bounds = np.asarray(clip, dtype=float).reshape(4)
            base, target = spec['base'], spec['target']
            kinds = base['kind'], target['kind']
            if any(kind not in (0, 1, 2, 4, 5, 6) for kind in kinds):
                raise ValueError('投影类型不受支持')
            if wrap and kinds[0] not in (1, 2, 5):
                raise ValueError('该投影的经度采样不可环绕')
            base_size = np.asarray(base['size'], dtype=float).reshape(2)
            target_size = np.asarray(target['size'], dtype=float).reshape(2)
            base_scale, target_scale = float(base['scale']), float(target['scale'])
            if min(*base_size, *target_size, base_scale, target_scale) <= 0:
                raise ValueError('投影尺寸或比例无效')
            if not np.isfinite(np.r_[dest, bounds, base_size, target_size]).all():
                raise ValueError('投影或画布坐标无效')
            if min(dest[2:]) <= 0 or np.any(bounds[:2] >= bounds[2:]):
                return

            if overview_grid:
                display = (C.c_float*16)(*dest, *bounds)
                dest = np.r_[0., 0., target_size]
                bounds = dest
            # resize_chart() scales angular pitch by width and re-centres both axes.
            factor = dest[2] / target_size[0]
            target_center = np.asarray(target['center'], dtype=float).reshape(2)
            physical_center = dest[:2] + dest[2:] / 2 + (target_center + .5 - target_size / 2) * factor
            base_center = np.asarray(base['center'], dtype=float).reshape(2)
            base_axes = np.asarray(base.get('axes', ((1, 0), (0, 1))), dtype=float).reshape(4)
            target_axes = np.asarray(target.get('axes', ((1, 0), (0, 1))), dtype=float).reshape(4)
            target_pose = np.asarray(target.get('pose', np.eye(3)), dtype=float).reshape(3, 3)
            pose = target_pose @ np.asarray(base['pose'], dtype=float).reshape(3, 3).T if 'pose' in base else target_pose

            params = np.zeros((10, 4), dtype=float)
            params[0], params[1] = dest, bounds
            params[2] = *physical_center, 1 / (target_scale * factor), kinds[1]
            params[3] = *((base_center + .5) / base_size), *(base_scale / base_size)
            params[4], params[5:8, :3], params[8] = target_axes, pose, base_axes
            params[5, 3] = encoding
            params[9, :2] = kinds[0], int(bool(wrap))
            if spec.get('continuous'):
                if wrap:
                    raise ValueError('局部接片不能循环采样')
                values = spec['values']
                params[9, 2:] = 1 if values['pitch'] or values['roll'] else 2, np.deg2rad(values['yaw'])
            if not np.isfinite(params).all() or np.abs(params).max() > np.finfo(np.float32).max:
                raise ValueError('投影参数超出 GPU 支持范围')
        except (KeyError, TypeError, ArithmeticError, ValueError) as error:
            raise ValueError(f'全景构图参数无效：{error}') from error
        constants = params.astype(np.float32)
        if overview_grid:
            main=self.cache(key,image,not encoding)
            detail=getattr(image,'detail',None) if encoding else None
            aux=0
            if detail and detail[1].sizeInBytes()+image.sizeInBytes()<=self.budget:
                offset,layer,_owner=detail
                try:
                    aux=self.cache((key,'panorama_detail'),layer,False)
                    constants[6,3]=offset+1
                except (OSError,ValueError):
                    if encoding==6:
                        raise
            if encoding==6 and not aux:
                raise ValueError('星点纹理不可用')
            check(self.lib.ViewFramed(self.handle,main,constants.ctypes.data,display,aux))
        else:
            check(self.lib.ViewPanorama(self.handle, self.cache(key, image), constants.ctypes.data))

    def source_frame(self,image,spec,wrap):
        w,h=spec['target']['size']
        rect=(0,0,w,h)
        self.begin(1,1)
        self.panorama(('source',image.cacheKey()),image,rect,rect,spec,wrap,overview_grid=True,encoding=6)
        out=np.empty((h,w,4),np.uint16)
        check(self.lib.ViewRead(self.handle,out.ctypes.data,w,h,w*8,2))
        return out

    def present(self, overlay):
        if (overlay.width(),overlay.height()) != self.dims or overlay.format()!=QImage.Format.Format_ARGB32_Premultiplied:
            raise ValueError('画布与叠加层尺寸或格式不匹配')
        check(self.lib.ViewPresent(self.handle, int(overlay.constBits()), overlay.bytesPerLine(),16*overlay.devicePixelRatio()))
        self.frames += 1

    def read(self, linear=False):
        w,h=self.dims
        if linear:
            out=np.empty((h,w,4),np.float16)
            check(self.lib.ViewRead(self.handle, out.ctypes.data, w,h,w*8,1))
            return out
        out=QImage(w,h,QImage.Format.Format_ARGB32)
        check(self.lib.ViewRead(self.handle,int(out.bits()),w,h,out.bytesPerLine(),0))
        return out
