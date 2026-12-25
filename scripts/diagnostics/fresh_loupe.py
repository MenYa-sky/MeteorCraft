"""Isolated experiment retaining ownership from the first fused preview."""
from meteor_align.i18n import tr
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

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
                raise ValueError(tr('接缝遮罩与图层对应关系不明确'))
            masks[loaded[-1]] = native.folder / match[1]
    if loaded != list(range(len(layers))) or set(masks.values()) != set(native.folder.glob('loupe-*.tif')):
        raise ValueError(tr('接缝日志与输入图层或遮罩不一致'))
    for i, (layer, (x, y, w, h)) in enumerate(zip(layers, geometry)):
        stitch._check_cancelled(native.cancelled)
        valid = tifffile.imread(layer)[..., 3] > 0
        x, y = x-x0, y-y0
        if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
            raise ValueError(tr('图层越过融合画幅'))
        region = owners[y:y+h, x:x+w]
        if region.shape != valid.shape:
            raise ValueError(tr('图层越过融合画幅'))
        overlap = valid & (region >= 0)
        region[valid & (region < 0)] = i
        if i not in masks:
            if overlap.any() and i not in skipped:
                raise ValueError(tr("缺少第 {v0} 层的接缝", v0=i + 1))
            continue
        with tifffile.TiffFile(masks[i]) as tif:
            page = tif.pages[0]
            mask = page.asarray()
            mx, my = stitch._position(page, 'X'), stitch._position(page, 'Y')
        if mask.ndim != 2:
            raise ValueError(tr('接缝遮罩维度异常'))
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

    @contextmanager
    def capture(self):
        normal = stitch._blend

        def capture_blend(native, layout, count, profile, progress, **kwargs):
            self.owners = None
            self.report.clear()
            original = native.run
            frame = None

            def run(stage, executable, *args, **options):
                nonlocal frame
                if (stage, executable) == ('blend', 'enblend'):
                    frame_arg = args[args.index('-f')+1]
                    match = re.fullmatch(r'(\d+)x(\d+)\+(-?\d+)\+(-?\d+)', frame_arg)
                    if match is None:
                        self.report['error'] = tr('无法解析预览画幅')
                        return original(stage, executable, *args, **options)
                    frame = tuple(map(int, match.groups()))
                    start = perf_counter()
                    try:
                        return original(stage, executable, '--save-masks=loupe-%n.tif', *args, **options)
                    except ValueError as error:
                        log = (native.folder / 'blend.log').read_text(encoding='utf8', errors='replace')
                        if 'mask' not in log.lower():
                            raise
                        stitch._check_cancelled(native.cancelled)
                        self.report['error'] = str(error)
                        frame = None
                        return original(stage, executable, *args, **options)
                    finally:
                        self.report['enblend_s'] = perf_counter()-start
                return original(stage, executable, *args, **options)

            with patch.object(native, 'run', run):
                result = normal(native, layout, count, profile, progress, **kwargs)
            if frame is None:
                return result
            start = perf_counter()
            try:
                stitch._validate_alignment(layout.pto, self.paths)
                layers = sorted(native.folder.glob('layer-*.tif'))
                if len(layers) != count or tuple(map(signature, self.paths)) != self.sources:
                    raise ValueError(tr('原片改变或重投影图层不完整'))
                owners, masks = _owners(native, layers, stitch._remap_geometry(layers, profile), frame)
                self.crop = tuple(layout.crop)
                self.chart = tuple(stitch._parameters(layout.pto)[1:3])
                self.digest = sha256(stitch._saved_composition(layout, result[1], result[2])).hexdigest()
                self.report.update(masks=masks, owner_sha256=sha256(owners.tobytes()).hexdigest(),
                                   composition_sha256=self.digest, owner_build_s=perf_counter()-start)
                owners.setflags(write=False)
                self.owners = owners
            except (ValueError, OSError, RuntimeError, MemoryError) as error:
                if isinstance(error, InterruptedError):
                    raise
                self.report['error'] = str(error)
            return result

        with patch.object(stitch, '_blend', capture_blend):
            yield self

    def renderer(self, composition, size, paths):
        renderer = _Renderer(composition, size, paths)
        if self.owners is None or sha256(composition).hexdigest() != self.digest or renderer.signatures != self.sources:
            raise ValueError(tr('本次预览尚无匹配的构图接缝'))
        renderer.preview = self.owners, self.crop, self.chart
        renderer.ownership = self.report['owner_sha256']
        return renderer


class _Renderer(ViewportRenderer):
    def _read_plan(self, folder, cancelled, budget):
        if self.plan is None:
            sizes, profile = stitch._input_details(self.paths)
            self.job_memory = max(w*h for w,h in sizes) * 32
            full = stitch._export_layout(self.composition, folder / 'full.pto', self.size)
            stitch._validate_alignment(full.pto, self.paths)
            if full.wrap:
                raise ValueError(tr('圆镜实验仅支持非周期画布'))
            self._check_sources(cancelled)
            self.plan = (profile, full, full.pto.read_bytes(), stitch._parameters(full.pto)[1:3],
                         *self.preview)
        return self.plan
