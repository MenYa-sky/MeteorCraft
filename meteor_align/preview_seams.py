"""Native detail ownership captured from a verified desktop preview."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile
from zlib import error as DecompressionError

import numpy as np
import tifffile

from meteor_align import desktop_stitch as stitch
from meteor_align.project import signature
from meteor_align.viewport_renderer import ViewportRenderer


def _owners(native, layers, geometry, frame):
    width, height, x0, y0 = frame
    owners = np.full((height, width), -1, np.int32)
    loaded, skipped, masks = [], set(), {}
    for line in (native.folder / 'blend.log').read_text(errors='replace', encoding='utf8').splitlines():
        match = re.search(r'loading (?:next |first )?image: layer-(\d+)\.tif', line)
        if match:
            loaded.append(int(match[1]))
        if loaded and ('images are redundant' in line or 'images do not overlap' in line):
            skipped.add(loaded[-1])
        match = re.search(r'saving mask "(loupe-\d+\.tif)"', line)
        if match:
            if not loaded or loaded[-1] in masks:
                raise ValueError('接缝遮罩与图层对应关系不明确')
            masks[loaded[-1]] = native.folder / match[1]
    if loaded != list(range(len(layers))) or set(masks.values()) != set(native.folder.glob('loupe-*.tif')):
        raise ValueError('接缝日志与输入图层或遮罩不一致')
    for i, (layer, (x, y, w, h)) in enumerate(zip(layers, geometry)):
        stitch._check_cancelled(native.cancelled)
        valid = tifffile.imread(layer)[..., 3] > 0
        x, y = x-x0, y-y0
        if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
            raise ValueError('图层越过融合画幅')
        region = owners[y:y+h, x:x+w]
        if region.shape != valid.shape:
            raise ValueError('图层越过融合画幅')
        overlap = valid & (region >= 0)
        region[valid & (region < 0)] = i
        if i not in masks:
            if overlap.any() and i not in skipped:
                raise ValueError(f'缺少第 {i+1} 层的接缝')
            continue
        with tifffile.TiffFile(masks[i]) as tif:
            page = tif.pages[0]
            mask = page.asarray()
            mx, my = stitch._position(page, 'X'), stitch._position(page, 'Y')
        if mask.ndim != 2:
            raise ValueError('接缝遮罩维度异常')
        l, t = max(x, mx), max(y, my)
        r, b = min(x+w, mx+mask.shape[1]), min(y+h, my+mask.shape[0])
        if l < r and t < b:
            box = np.s_[t-y:b-y, l-x:r-x]
            region[box][valid[box] & (mask[t-my:b-my,l-mx:r-mx] > 0)] = i
    return owners, len(masks)


class PreviewSeams:
    def __init__(self, paths):
        self.paths = tuple(Path(p).resolve(strict=True) for p in paths)
        self.sources = tuple(map(signature, self.paths))
        self.report = {}
        self.owners = None
        self.from_project = False

    def blend(self, native, args):
        try:
            native.run('blend', 'enblend', '--save-masks=loupe-%n.tif', *args)
        except ValueError:
            # A failed optional side file must not prevent a valid ordinary preview.
            stitch._check_cancelled(native.cancelled)
            log = (native.folder / 'blend.log').read_text(encoding='utf8', errors='replace')
            if not any('mask' in line and any(word in line for word in ('error', 'failed', 'cannot', 'unable', 'could not'))
                       for line in log.lower().splitlines()):
                raise
            self.report['error'] = '本次接缝未能保存'
            native.run('blend', 'enblend', *args)

    def collect(self, native, layout, profile, frame, composition):
        if self.report.get('error'):
            return
        try:
            layers = sorted(native.folder.glob('layer-*.tif'))
            if len(layers) != len(self.paths):
                raise ValueError('重投影图层不完整')
            self.owners, _ = _owners(native, layers, stitch._remap_geometry(layers, profile), frame)
            self.bind(composition)
        except InterruptedError:
            raise
        except (ValueError, OSError, RuntimeError, MemoryError) as error:
            self.report['error'] = str(error)
            self.owners = None

    def bind(self, composition):
        pto, self.crop, _, _, _ = stitch._composition_parts(composition)
        self.chart = stitch._panorama_fields(pto)[1:3]
        self.digest = sha256(composition).hexdigest()
        self.report['owner_sha256'] = sha256(self.owners.tobytes()).hexdigest()
        self.owners.setflags(write=False)

    @staticmethod
    def ownership_key(composition, tiff, sources):
        return ('press-loupe-v1', sha256(composition).hexdigest(), sha256(tiff).hexdigest(), tuple(sources))

    def cache_key(self, composition, tiff):
        return self.ownership_key(composition, tiff, self.sources)

    def store(self, composition, tiff):
        from . import analysis_cache
        if self.owners is not None:
            analysis_cache.put('preview-ownership-' + self.digest, self.paths[0],
                               self.cache_key(composition, tiff), self.owners)

    def serialize(self, composition, tiff):
        if self.digest != sha256(composition).hexdigest():
            raise ValueError('接缝与构图不一致')
        return self.encode_owners(self.cache_key(composition, tiff), self.owners)

    @staticmethod
    def encode_owners(key, owners):
        from .analysis_cache import digest
        stream = BytesIO()
        np.savez_compressed(stream, key=digest(key), value=owners)
        return stream.getvalue()

    @staticmethod
    def _owner_shape(composition):
        _, (l,r,t,b), _, _, _ = stitch._composition_parts(composition)
        return b-t, r-l

    @staticmethod
    def _valid_owners(value, shape, count):
        return (isinstance(value, np.ndarray) and value.dtype == np.int32
                and value.shape == shape and value.min() >= -1
                and 0 <= value.max() < count)

    @classmethod
    def archive_owners(cls, archive, key, composition):
        from . import analysis_cache
        if archive is not None:
            shape = cls._owner_shape(composition)
            try:
                with ZipFile(BytesIO(archive)) as files:
                    if (files.getinfo('value.npy').file_size > shape[0]*shape[1]*4 + 256
                            or files.getinfo('key.npy').file_size > 1024):
                        raise ValueError('接缝文件与工程画幅不一致')
                with np.load(BytesIO(archive), allow_pickle=False) as data:
                    if str(data['key']) == analysis_cache.digest(key):
                        candidate = data['value']
                        if cls._valid_owners(candidate, shape, len(key[-1])):
                            return candidate
            except (ValueError, KeyError, BadZipFile, EOFError, DecompressionError):
                pass
        return None

    @classmethod
    def restore(cls, paths, composition, tiff, archive=None):
        from . import analysis_cache
        instance = cls(paths)
        key = instance.cache_key(composition, tiff)
        owners = cls.archive_owners(archive, key, composition)
        instance.from_project = owners is not None
        for kind in ('preview-ownership-' + sha256(composition).hexdigest(), 'preview-ownership'):
            if owners is not None:
                break
            try:
                candidate = analysis_cache.get(kind, paths[0], key)
                if cls._valid_owners(candidate, cls._owner_shape(composition), len(paths)):
                    owners = candidate
            except (BadZipFile, EOFError, DecompressionError):
                continue
        if owners is None:
            return None
        instance.owners = owners
        instance.bind(composition)
        return instance

    def renderer(self, composition, size, paths):
        from .viewport_renderer import for_presentation
        if self.owners is None or sha256(composition).hexdigest() != self.digest:
            raise ValueError('本次预览尚无匹配的构图接缝')
        def backing(raw,dims,paths):
            from . import native29
            if native29.native(raw):
                return native29.Renderer(raw,dims,paths,self.owners)
            renderer = _Renderer(raw,dims,paths)
            if renderer.signatures != self.sources:
                raise ValueError('底图原片已经变化。')
            renderer.preview = self.owners, self.crop, self.chart
            renderer.ownership = self.report['owner_sha256']
            return renderer
        return for_presentation(composition,size,paths,backing)

    def rotated(self, composition, tiff, angle, scale):
        """Transform discrete ownership on the same pixel centres as rotated_preview."""
        import cv2
        from . import native29
        if native29.native(composition):
            from .desktop_framing import unpack
            raw, spec = unpack(composition)
            if spec is None or sha256(raw).hexdigest() != self.digest:
                raise ValueError("旋转后的画布与接缝源不一致。")
            result = PreviewSeams(self.paths)
            if result.sources != self.sources:
                raise ValueError("构图旋转期间原片已变化。")
            result.owners = self.owners
            result.bind(composition)
            return result
        pixels = tifffile.imread(BytesIO(tiff))
        height, width = self.owners.shape
        if pixels.shape != (height, width, 4):
            raise ValueError("旋转前后接缝画布不一致。")
        affine = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), -angle, scale)
        result = PreviewSeams(self.paths)
        if result.sources != self.sources:
            raise ValueError("构图旋转期间原片已变化。")
        result.owners = cv2.warpAffine(self.owners.astype(np.float32), affine, (width, height),
                                       flags=cv2.INTER_NEAREST, borderValue=-1).astype(np.int32)
        result.owners[pixels[..., 3] == 0] = -1
        result.bind(composition)
        return result


class _Renderer(ViewportRenderer):
    def _read_plan(self, folder, cancelled, budget):
        if self.plan is None:
            sizes, profile = stitch._input_details(self.paths)
            self.job_memory = max(w*h for w,h in sizes) * 32
            full = stitch._export_layout(self.composition, folder / 'full.pto', self.size)
            stitch._validate_alignment(full.pto, self.paths)
            self._check_sources(cancelled)
            self.plan = (profile, full, full.pto.read_bytes(), stitch._parameters(full.pto)[1:3],
                         *self.preview)
        return self.plan
