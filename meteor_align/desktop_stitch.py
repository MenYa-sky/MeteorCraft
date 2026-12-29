"""Desktop panorama stitching from original photographs with native Hugin tools."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic, sleep

import numpy as np
from PIL import ImageCms
import tifffile

from .auto_projection import HUGIN_PROJECTIONS, select_projection
from .display_color import matching_blend_profiles
from .hugin_geometry import tool
from .image_input import associated_alpha, unpremultiply, validate_page
from .panorama_encoding import _source_blocks, encode_panorama, lzw_tiff_bytes, needs_bigtiff, timed_color
from .panorama_output import normalize
from .project import signature
from .stereo_axis import repair as _repair_stereo_axis


_SIDE = 1600
_MARGIN = 12
_EQ_SIZE = (3600, 1800)
_COMPOSITION_INFO = b"# meteorcraft-render "
_OUTPUT_OPTIONS = (
    '--output-type=NORMAL', '--output-cropped-tiff', '--ldr-file=TIF',
    '--ldr-compression=LZW', '--blender=ENBLEND',
)


def _check_cancelled(cancelled):
    if cancelled():
        raise InterruptedError('全景拼接已取消')


class _JobAccounting(ctypes.Structure):
    _fields_ = [
        ('total_user_time', ctypes.c_longlong), ('total_kernel_time', ctypes.c_longlong),
        ('period_user_time', ctypes.c_longlong), ('period_kernel_time', ctypes.c_longlong),
        ('page_faults', wintypes.DWORD), ('total_processes', wintypes.DWORD),
        ('active_processes', wintypes.DWORD), ('terminated_processes', wintypes.DWORD),
    ]


class _JobLimits(ctypes.Structure):
    _fields_ = [
        ('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
        ('flags', wintypes.DWORD), ('min_working_set', ctypes.c_size_t),
        ('max_working_set', ctypes.c_size_t), ('process_limit', wintypes.DWORD),
        ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD),
        ('scheduling', wintypes.DWORD),
    ]


class _ExtendedJobLimits(ctypes.Structure):
    _fields_ = [('basic', _JobLimits), ('io_counters', ctypes.c_ulonglong * 6),
                ('memory_limits_and_peaks', ctypes.c_size_t * 4)]


class _WindowsJob:
    """Wait for native Hugin's descendants before removing their work directory."""

    def __enter__(self):
        self.api = ctypes.WinDLL('kernel32', use_last_error=True)
        signatures = {
            'CreateJobObjectW': (wintypes.HANDLE, [wintypes.LPVOID, wintypes.LPCWSTR]),
            'OpenProcess': (wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]),
            'AssignProcessToJobObject': (wintypes.BOOL, [wintypes.HANDLE, wintypes.HANDLE]),
            'SetInformationJobObject': (wintypes.BOOL, [wintypes.HANDLE, ctypes.c_int,
                                                      wintypes.LPVOID, wintypes.DWORD]),
            'TerminateJobObject': (wintypes.BOOL, [wintypes.HANDLE, wintypes.UINT]),
            'QueryInformationJobObject': (
                wintypes.BOOL, [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                               wintypes.DWORD, wintypes.LPVOID]),
            'CloseHandle': (wintypes.BOOL, [wintypes.HANDLE]),
        }
        for name, (result, arguments) in signatures.items():
            function = getattr(self.api, name)
            function.restype = result
            function.argtypes = arguments
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _ExtendedJobLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.get_last_error()
            self.api.CloseHandle(self.handle)
            raise ctypes.WinError(error)
        return self

    def assign(self, task):
        # AssignProcessToJobObject requires PROCESS_SET_QUOTA | PROCESS_TERMINATE.
        process = self.api.OpenProcess(0x0100 | 0x0001, False, task.pid)
        if not process:
            if task.poll() is None:
                raise ctypes.WinError(ctypes.get_last_error())
            return
        try:
            if not self.api.AssignProcessToJobObject(self.handle, process) and task.poll() is None:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            self.api.CloseHandle(process)

    def stop(self, task):
        if task.poll() is None:
            if not self.api.TerminateJobObject(self.handle, 1):
                task.kill()
            try:
                task.wait(timeout=3)
            except subprocess.TimeoutExpired:
                task.kill()
                task.wait()
        state = _JobAccounting()
        deadline = monotonic() + 5
        while self.api.QueryInformationJobObject(self.handle, 1, ctypes.byref(state), ctypes.sizeof(state), None):
            if not state.active_processes:
                return
            if monotonic() >= deadline:
                raise RuntimeError('Hugin 子进程未在限定时间内退出。')
            self.api.TerminateJobObject(self.handle, 1)
            sleep(.03)

    def __exit__(self, *_):
        self.api.CloseHandle(self.handle)


def _stop(task, job):
    if job is not None:
        job.stop(task)
    elif task.poll() is None:
        if os.name == 'nt':
            task.kill()
        else:
            try:
                os.killpg(task.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        task.wait()


@dataclass
class _Native:
    folder: Path
    cancelled: object
    budget: int | None = None
    budget_root: Path | None = None
    on_geometry: Callable[[Path], None] | None = None
    on_composition_frame: Callable[[np.ndarray | None], None] | None = None
    composition_shown: bool = False
    timings: dict | None = None
    straight_input_bytes: int = 0

    def check_space(self, extra=0):
        if self.budget is None:
            return
        size = 0
        for path in (self.budget_root or self.folder).rglob('*'):
            try:
                if path.is_file():
                    size += path.stat().st_size
            except FileNotFoundError:
                continue  # A native process may have just removed a temporary file.
        if size + extra > self.budget:
            raise ValueError('全景渲染超过预留的工作空间，请降低导出尺寸。')

    def run(self, stage, executable, *args, coordinates=None, progress=None, omp_threads=None):
        _check_cancelled(self.cancelled)
        # Nona and the Hugin image readers use TIFF alpha as a coverage mask.
        # They do not undo associated color samples before processing them.
        reads_images = executable in ('nona', 'cpfind', 'linefind', 'hugin_executor') or (
            executable == 'autooptimiser' and '-m' in args)
        if reads_images:
            with _straight_input_project(self, executable, args) as args:
                return self._command(stage, executable, args, coordinates, progress, omp_threads)
        return self._command(stage, executable, args, coordinates, progress, omp_threads)

    def _command(self, stage, executable, args, coordinates, progress, omp_threads):
        log = self.folder / f'{stage}.log'
        command = [tool(executable), *map(str, args)]
        windows = os.name == 'nt'
        tree = _WindowsJob() if windows else nullcontext()
        env = {**os.environ, 'TMP': str(self.folder), 'TEMP': str(self.folder), 'TMPDIR': str(self.folder)}
        if omp_threads is not None:
            env['OMP_NUM_THREADS'] = str(omp_threads)
        with tree as job, log.open('wb') as stream, log.open('rb') as monitor:
            offset = 0
            task = subprocess.Popen(
                command, cwd=self.folder, stderr=stream,
                stdin=subprocess.PIPE if coordinates is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE if coordinates is not None else stream,
                creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
                start_new_session=not windows,
                env=env,
            )
            try:
                if job is not None:
                    job.assign(task)
                while True:
                    try:
                        output, _ = task.communicate(coordinates, timeout=.25)
                        break
                    except subprocess.TimeoutExpired:
                        coordinates = None
                        _check_cancelled(self.cancelled)
                        self.check_space()
                        if progress is not None:
                            monitor.seek(offset)
                            block = monitor.read()
                            lines = block[:block.rfind(b'\n') + 1]
                            if lines:
                                offset += len(lines)
                                progress(lines)
            finally:
                _stop(task, job)
        _check_cancelled(self.cancelled)
        if task.returncode:
            with log.open(encoding='utf8', errors='replace') as stream:
                tail = ' '.join(deque((line.strip() for line in stream if line.strip()), maxlen=3))
            raise ValueError(f'{executable} 运行失败（{task.returncode}）。{tail}')
        self.check_space()
        return output

    def modify(self, name, source, *options):
        destination = self.folder / (name + '.pto')
        self.run(name, 'pano_modify', *options, '-o', destination, source)
        return destination

    def transform(self, pto, points, *, inverse=False):
        points = np.asarray(points)
        coordinates = ''.join(f'{int(i)} {x:.7f} {y:.7f}\n' for i, x, y in points)
        output = self.run('inverse' if inverse else 'forward', 'pano_trafo',
                          *(['-r'] if inverse else []), pto, coordinates=coordinates.encode('ascii'))
        result = np.loadtxt(io.BytesIO(output), ndmin=2)
        if result.shape != (len(points), 2):
            raise ValueError('Hugin 返回的几何采样数量与输入不符。')
        return result


_PTO_IMAGE = re.compile(rb'(?m)^(i [^\r\n]*? n")([^"\r\n]+)(")')


def _pto_image_path(project, match):
    try:
        name = match[2].decode('utf8')
    except UnicodeDecodeError:
        name = match[2].decode('mbcs' if os.name == 'nt' else 'utf8')
    return (project.parent / name).resolve()


def _write_straight_input(page, destination, cancelled):
    tag = page.tags.get(34675)
    pixels = tifffile.memmap(destination, shape=page.shape, dtype=page.dtype, photometric='rgb',
                             extrasamples='unassalpha', metadata=None, iccprofile=tag.value if tag else None)
    try:
        page.asarray(out=pixels, maxworkers=1)
        for top in range(0, len(pixels), 128):
            _check_cancelled(cancelled)
            unpremultiply(pixels[top:top+128])
    finally:
        pixels._mmap.close()


@contextmanager
def _straight_input_project(native, executable, args):
    """Bind native image readers to private straight TIFFs for this invocation."""
    project = Path(args[-1])
    content = project.read_bytes()
    paths = []
    working = []
    required_bytes = 0
    disabled = {m.end() for m in re.finditer(rb'(?m)^#-hugin [^\r\n]*\bdisabled\b[^\r\n]*\r?\n', content)}
    indices = {int(args[i+1]) for i, arg in enumerate(args) if arg == '-i'}
    with ExitStack() as stack:
        scratch = None
        for i, match in enumerate(_PTO_IMAGE.finditer(content)):
            path = _pto_image_path(project, match)
            paths.append(path)
            working.append(path)
            if (indices and i not in indices) or (not indices and executable == 'nona' and match.start() in disabled):
                continue
            with tifffile.TiffFile(path) as tif:
                page = tif.pages[0]
                if not associated_alpha(page):
                    continue
                validate_page(page)
                if scratch is None:
                    scratch = Path(stack.enter_context(TemporaryDirectory(dir=native.folder, prefix='alpha-')))
                required = _straight_tiff_bytes(page)
                required_bytes += required
                native.check_space(extra=required)
                if shutil.disk_usage(scratch).free < required:
                    raise ValueError('工作盘空间不足，无法准备预乘 TIFF。')
                straight = scratch / f'{scratch.name}-{i}.tif'
                _write_straight_input(page, straight, native.cancelled)
                working[-1] = straight
        native.straight_input_bytes = max(native.straight_input_bytes, required_bytes)
        if scratch is None:
            yield args
            return

        def bind(data, inputs):
            if len(_PTO_IMAGE.findall(data)) != len(inputs):
                raise ValueError('Hugin 工程与输入照片数量不一致。')
            names = iter(inputs)
            return _PTO_IMAGE.sub(lambda m: m[1] + next(names).as_posix().encode('utf8') + m[3], data)

        temporary = scratch / 'input.pto'
        temporary.write_bytes(bind(content, working))
        yield (*args[:-1], temporary)
        if executable != 'nona':
            # Keep adopted geometry and all published PTOs bound to the originals.
            result = temporary if executable == 'hugin_executor' else Path(args[args.index('-o') + 1])
            destination = project if result == temporary else result
            solved = result.read_bytes()
            if [_pto_image_path(result, m) for m in _PTO_IMAGE.finditer(solved)] != working:
                raise ValueError('Hugin 求解输出与输入照片顺序不一致。')
            destination.write_bytes(bind(solved, paths))


def _straight_tiff_bytes(page):
    if not associated_alpha(page):
        return 0
    tag = page.tags.get(34675)
    return page.nbytes + 65536 + (tag.count if tag else 0)


def straight_input_bytes(paths):
    size = 0
    for path in paths:
        with tifffile.TiffFile(path) as image:
            size += _straight_tiff_bytes(image.pages[0])
    return size


def composition_input_bytes(composition):
    for line in composition.splitlines():
        if line.startswith(_COMPOSITION_INFO):
            return max(0, int(json.loads(line[len(_COMPOSITION_INFO):]).get('straight_input_bytes', 0)))
    return 0


def _input_details(paths, *, timings=None):
    sizes, profiles = [], {}
    for path in paths:
        with tifffile.TiffFile(path) as tiff:
            page = tiff.pages[0]
            height, width, _ = validate_page(page)
            tag = page.tags.get(34675)
            if tag is None:
                raise ValueError(f'{path.name} 缺少嵌入的 RGB ICC 配置。')
            profile = tag.value
            if profile in profiles:
                sizes.append((width, height))
                continue
            try:
                source = timed_color(timings, ImageCms.ImageCmsProfile, io.BytesIO(profile))
                timed_color(timings, ImageCms.buildTransform, source, ImageCms.createProfile('sRGB'), 'RGB', 'RGB')
            except (OSError, TypeError, ValueError, ImageCms.PyCMSError) as error:
                raise ValueError(f'{path.name} 的 RGB ICC 配置无法使用。') from error
            if profiles and not timed_color(timings, matching_blend_profiles, next(iter(profiles)), profile):
                raise ValueError('原片的 ICC 配置不一致。请使用同一色彩配置显影的 TIFF。')
            sizes.append((width, height))
            profiles[profile] = None
    return np.asarray(sizes), next(iter(profiles))


def _validate_alignment(pto, paths):
    lines = pto.read_bytes().splitlines()
    images = [line for line in lines if line.startswith(b'i ')]
    if len(images) != len(paths):
        raise ValueError('Hugin 生成的工程张数与所选原片数量不符。')
    graph = [set() for _ in paths]
    for row, path in zip(images, paths):
        match = re.search(rb' n"([^"]+)"', row)
        codecs = ('utf8', 'mbcs') if os.name == 'nt' else ('utf8',)
        for codec in codecs:
            try:
                if match and (pto.parent / match[1].decode(codec)).resolve() == path:
                    break
            except (UnicodeDecodeError, ValueError, OSError):
                continue
        else:
            raise ValueError(f'Hugin 工程无法对应到原片 {path.name}。')
    for row in lines:
        if row.startswith(b'c '):
            fields = dict(re.findall(rb' ([nNt])(\d+)', row))
            first, second = (int(fields[key]) for key in (b'n', b'N'))
            if fields.get(b't', b'0') == b'0' and first != second:
                graph[first].add(second)
                graph[second].add(first)
    pending = [0]
    connected = set()
    while pending:
        index = pending.pop()
        if index not in connected:
            connected.add(index)
            pending.extend(graph[index] - connected)
    if len(connected) != len(paths):
        missing = '、'.join(path.name for index, path in enumerate(paths) if index not in connected)
        raise ValueError(f'同名点无法连接全部原片。与首张未连通的照片：{missing}。请补充与相邻照片重叠的素材，或在素材页取消这些照片的参与。')


def _solve_prepared(native, paths, result, prepared, progress, check):
    from .panorama_control_geometry import refine_sky_orientation, verify_geometry
    progress('优化相机姿态与镜头')
    lines = native.folder / 'vertical.pto'
    seed = native.folder / 'seed-geometry.pto'
    native.run('seed-lines', 'linefind', '-o', lines, result)
    native.run('seed-geometry', 'autooptimiser', '-a', '-l', '-s', '-o', seed, lines)
    _validate_alignment(seed, paths)
    geometry = seed
    if prepared.geometry is not None:
        progress('核对跨时星点并细化纯天空照片朝向')
        try:
            geometry = refine_sky_orientation(native, seed, prepared.geometry, prepared.raw, check)
            _validate_alignment(geometry, paths)
        except (ValueError, FileNotFoundError, np.linalg.LinAlgError):
            check()
            geometry = seed

    progress('优化全景曝光与暗角')
    args = ('solve-photometry', 'autooptimiser', '-m', '-s', '-o', result, geometry)
    if native.on_geometry is None:
        native.run(*args)
    else:
        # Both readers use the final geometry. Only the photometric solver writes result.
        with ThreadPoolExecutor(max_workers=1) as pool:
            photometry = pool.submit(native.run, *args)
            native.on_geometry(geometry)
            photometry.result()
    verify_geometry(geometry, result)


def _alignment(native, paths, reused, progress, *, timings=None):
    if reused is not None:
        existing = Path(reused).resolve(strict=True)
        _validate_alignment(existing, paths)
        # pano_modify writes absolute input paths when moving a PTO.
        progress('复用已求解的相机姿态与镜头')
        result = native.modify('alignment', existing)
    else:
        result = native.folder / 'alignment.pto'
        progress(f'建立 Hugin 工程 · {len(paths)} 张')
        native.run('initialize', 'pto_gen', '-o', result, *paths)
        progress(f'匹配同名点并求解相机 · {len(paths)} 张')
        images, pairs = set(), 0
        optimizing = False

        def report(lines):
            nonlocal pairs, optimizing
            images.update(re.findall(rb'i(\d+) : Analyzing image', lines))
            matched = len(re.findall(rb'i\d+ <> i\d+ :', lines))
            if b'Iteration:' in lines and not optimizing:
                optimizing = True
                progress('优化相机姿态、镜头与曝光')
            elif matched and (pairs == 0 or pairs // 10 != (pairs + matched) // 10):
                progress(f'匹配同名点 · 已检查 {pairs + matched} 对照片')
            elif re.search(rb'i\d+ : Analyzing image', lines):
                progress(f'提取照片特征 · {len(images)}/{len(paths)} 张')
            pairs += matched

        from .panorama_matches import prepare_matches
        import cv2

        initial = result.read_bytes()
        try:
            def check():
                _check_cancelled(native.cancelled)

            options = {'timings': timings} if timings is not None else {}
            prepared = prepare_matches(native, paths, result, progress, _validate_alignment, check, **options)
            if prepared is not None:
                _solve_prepared(native, paths, result, prepared, progress, check)
                _validate_alignment(result, paths)
                if timings is not None:
                    from .panorama_control_geometry import control_groups
                    solved = control_groups(result.read_bytes().splitlines())
                    retained = 0
                    for pair, points in (prepared.faint_stars or {}).items():
                        actual = np.asarray(solved.get(pair, ())).reshape(-1, 4)
                        # Hugin rounds control coordinates when serializing the PTO.
                        retained += sum(np.any(np.all(np.abs(actual - point) < .02, axis=1)) for point in points)
                    timings['faint_star_controls_in_solved_pto'] = int(retained)
                return result, True
        except (ValueError, FileNotFoundError, cv2.error):
            _check_cancelled(native.cancelled)
            if native.composition_shown:
                native.on_composition_frame(None)
                native.composition_shown = False
        progress('快速匹配未完成，正在从原片执行完整匹配')
        result.write_bytes(initial)
        native.run('solve', 'hugin_executor', '--assistant', result, progress=report)
    _validate_alignment(result, paths)
    return result, False



def _footprint(sizes):
    samples = []
    for index, (width, height) in enumerate(sizes):
        x = np.linspace(-.5, width - .5, math.ceil(width / 8) + 1)
        y = np.linspace(-.5, height - .5, math.ceil(height / 8) + 1)
        vertical = [np.c_[np.full_like(y, edge), y] for edge in (-.5, width - .5)]
        horizontal = [np.c_[x, np.full_like(x, edge)] for edge in (-.5, height - .5)]
        interior = np.stack(np.meshgrid(np.linspace(0, width - 1, 25),
                                        np.linspace(0, height - 1, 17)), axis=-1).reshape(-1, 2)
        points = np.vstack([*vertical, *horizontal, interior])
        samples.append(np.c_[np.full(len(points), index), points])
    return np.vstack(samples)


def _parameters(pto):
    line = next(line for line in pto.read_bytes().splitlines() if line.startswith(b'p '))
    return _panorama_fields(line)


def _panorama_fields(line):
    fields = dict(re.findall(rb' ([fwhv])([-+.\dEe]+)(?= |$)', line))
    return tuple(int(fields[key]) for key in (b'f', b'w', b'h')) + (float(fields[b'v']),)


class _ProjectionLimit(ValueError):
    """The current projection cannot contain the solved footprint."""


def _projected_bounds(native, pto, footprint):
    projected = native.transform(pto, footprint)
    if not np.isfinite(projected).all() or np.any((projected == -1).all(axis=1)):
        raise _ProjectionLimit('所选投影无法完整显示全部原片。请选择其他投影。')
    return projected.min(axis=0), projected.max(axis=0)


def _coverage(native, equi, footprint):
    positions = native.transform(equi, footprint)
    width, height = _EQ_SIZE
    lon = ((positions[:, 0] + .5 - width / 2) * 360 / width) % 360
    lat = (height / 2 - positions[:, 1] - .5) * 360 / width
    if (not np.isfinite(positions).all() or np.any((positions == -1).all(axis=1))
            or (np.abs(lat) > 90.001).any()):
        raise ValueError('无法测量已求解照片的球面范围。')
    longitude = np.sort(lon)
    gaps = np.diff(np.r_[longitude, longitude[0] + 360])
    gap = np.argmax(gaps)
    horizontal = 360 - gaps[gap]
    center_longitude = (longitude[(gap + 1) % len(longitude)] + horizontal / 2 + 180) % 360 - 180
    low, high = max(-90., float(lat.min())), min(90., float(lat.max()))
    return float(horizontal), high - low, float(center_longitude), (high + low) / 2


@dataclass
class _Layout:
    pto: Path
    crop: tuple
    projected_min: np.ndarray
    projected_max: np.ndarray
    wrap: bool = False


def _canvas(native, name, source, projection, field, extent):
    width, height = extent
    return native.modify(name, source, f'--projection={projection}', f'--fov={field:.10f}',
                         f'--canvas={width}x{height}', f'--crop=0,{width},0,{height}', *_OUTPUT_OPTIONS)


def _field_radius(projection, half_fov):
    angle = math.radians(half_fov)
    if projection == 0:
        return math.tan(angle)
    if projection == 4:
        return math.tan(angle / 2)
    if projection == 6:
        return math.asinh(math.tan(angle))
    return angle


def _field_from_radius(projection, radius):
    if projection == 0:
        angle = math.atan(radius)
    elif projection == 4:
        angle = 2 * math.atan(radius)
    elif projection == 6:
        angle = math.atan(math.sinh(min(20., radius)))
    else:
        angle = radius
    return 2 * math.degrees(angle)


def _mercator_limits(field, south, north, poles):
    """Keep representable coverage. Bound each overflowing side independently."""
    scale = _SIDE / math.radians(field)
    max_radius = (_SIDE * 4 - _MARGIN - 1) / scale
    # A polar end gets half a canvas width of Mercator ordinate, equivalent
    # to the familiar square world map at 360 degrees. For an all-polar
    # footprint, reserve this space beyond its nearest visible latitude.
    def side(latitude, opposite, pole):
        radius = math.asinh(math.tan(math.radians(latitude)))
        if not pole and radius <= max_radius:
            return latitude
        inner = math.asinh(math.tan(math.radians(max(0., opposite))))
        limit = min(max_radius, inner + math.radians(field) / 2)
        return math.degrees(math.atan(math.sinh(limit)))

    return -side(-south, -north, 1 in poles), side(north, south, 0 in poles)


_MERCATOR_LIMITS = b'# meteorcraft-mercator-limits '


def mercator_notice(composition):
    if not composition or _MERCATOR_LIMITS not in composition:
        return ''
    for line in composition.splitlines():
        if line.startswith(_MERCATOR_LIMITS):
            try:
                south, north, bottom, top = map(float, line[len(_MERCATOR_LIMITS):].split())
            except ValueError:
                return ''
            break
    else:
        return ''
    if not -90 <= south <= bottom < top <= north <= 90:
        return ''
    cuts = []
    if top < north:
        cuts.append(f'顶部约 {north-top:.2f}°')
    if bottom > south:
        cuts.append(f'底部约 {bottom-south:.2f}°')
    return ('墨卡托取景：' + '、'.join(cuts) + ' 未纳入画面。可切换等距柱状展开查看完整覆盖。'
            if cuts else '')


def _limited_mercator(native, centered, horizontal, south, north, poles):
    south, north = max(-90., south), min(90., north)
    field = 360. if len(poles) else min(360., horizontal * _SIDE / (_SIDE - 2 * _MARGIN))
    if field <= .01:
        raise ValueError('照片覆盖范围过小，无法生成预览。')
    if 0 in poles:
        north = 90.
    if 1 in poles:
        south = -90.
    if not len(poles):
        # The standard layout can also fit tall partial views by zooming out.
        # Test its angular pitch before deciding that an edge needs trimming.
        span = sum(math.asinh(math.tan(math.radians(x))) for x in (north, -south))
        field = min(360., max(field, math.degrees(span) * _SIDE / (_SIDE - 2 * _MARGIN)))
    bottom, top = _mercator_limits(field, south, north, poles)
    if bottom == south and top == north:
        return None
    if bottom >= top:
        raise ValueError('此覆盖过于接近墨卡托极点，请选择等距柱状展开。')
    scale = _SIDE / math.radians(field)
    def edge(latitude):
        return scale * math.asinh(math.tan(math.radians(latitude)))
    # Leave the normal transparent margin on every untrimmed edge.
    upper = math.ceil(edge(top)) + (_MARGIN if top == north else 0)
    lower = math.floor(edge(bottom)) - (_MARGIN if bottom == south else 0)
    half = max(abs(upper), abs(lower))
    chart = _canvas(native, 'local-chart', centered, 5, field, (_SIDE, 2 * half))
    _, width, height, actual_field = _parameters(chart)
    crop = (0, width, half - upper, half - lower)
    final = native.modify('render', chart, '--crop=' + ','.join(map(str, crop)))
    if _parameters(final) != (5, width, height, actual_field):
        raise ValueError('墨卡托取景画布与预期不一致。')
    with final.open('ab') as stream:
        stream.write(b'\n' + _MERCATOR_LIMITS + f'{south} {north} {bottom} {top}\n'.encode('ascii'))
    return _Layout(final, crop, np.array([0, crop[2]]), np.array([width-1, crop[3]-1]),
                   actual_field == 360.)


def _periodic_cut_offset(native, equi, sizes, yaw):
    """Probe the solved cameras on a circular longitude/latitude grid."""
    columns, rows = 144, 48
    width, height = _EQ_SIZE
    x = ((np.arange(columns) / columns + yaw / 360) % 1) * width - .5
    y = (np.arange(rows) + .5) * height / rows - .5
    locations = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    images, hits, _ = _source_coordinates(native, equi, sizes, locations)
    covered = np.zeros((len(sizes), rows, columns), dtype=bool)
    covered[images, hits // columns, hits % columns] = True
    # Require continuous source coverage across every sampled longitude,
    # including the existing wrap, before changing a strip's boundaries.
    if not (covered & np.roll(covered, 1, axis=2)).any(axis=(0, 1)).all():
        return 0.
    count = covered.any(axis=0).sum(axis=0)
    scores = np.convolve(np.pad(count, 1, mode='wrap'), np.ones(3)/3, mode='valid')
    best = int(scores.argmin())
    if min(scores[0], np.median(scores)) - scores[best] < .08 * rows:
        return 0.
    return best * 360 / columns


def _local_layout(native, equi, sizes, footprint, requested):
    horizontal, vertical, yaw, pitch = _coverage(native, equi, footprint)
    is_auto = requested in (None, 'auto')
    selection = select_projection(horizontal, vertical, override=None if is_auto else requested)
    primary = selection['projection']
    candidates = [primary]
    if is_auto:
        candidates.extend(name for name in ('stereographic', 'cylindrical', 'equirectangular')
                          if name != primary)
    centered = native.modify('local-yaw', equi, f'--rotate={-yaw:.10f},0,0')
    pitched = None
    cut_offset = None
    for name in candidates:
        projection = HUGIN_PROJECTIONS[name]
        if projection in (1, 2, 4, 5) and horizontal >= 360 * (_SIDE - 2 * _MARGIN) / _SIDE:
            if cut_offset is None:
                try:
                    cut_offset = _periodic_cut_offset(native, equi, sizes, yaw)
                except ValueError:
                    cut_offset = 0.
            if cut_offset:
                try:
                    shifted = native.modify('local-yaw', equi, f'--rotate={-(yaw + cut_offset):.10f},0,0')
                    if projection == 4:
                        shifted = native.modify('local-pitch', shifted, f'--rotate=0,{-pitch:.10f},0')
                    layout = _fit_local_chart(native, shifted, sizes, footprint, projection,
                                              horizontal=horizontal, vertical=vertical, pitch=pitch)
                    if layout.wrap or projection == 4:
                        return layout, name
                except ValueError:
                    pass
        source = centered
        if projection in (0, 4, 6):
            if pitched is None:
                pitched = native.modify('local-pitch', centered, f'--rotate=0,{-pitch:.10f},0')
            source = pitched
        try:
            return _fit_local_chart(native, source, sizes, footprint, projection,
                                    horizontal=horizontal, vertical=vertical, pitch=pitch), name
        except _ProjectionLimit:
            if not is_auto:
                raise
    raise ValueError('自动尝试的投影均无法完整容纳原片。请手动选择其他投影或调整参与拼接的原片。')


def _fit_local_chart(native, centered, sizes, footprint, projection, *, horizontal=0., vertical=0., pitch=0.):
    periodic = projection in (1, 2, 5)
    field_max = {0: 179., 4: 359., 6: 179.}.get(projection, 360.)
    poles = ()
    if periodic:
        w, h = _EQ_SIZE
        pole_points = [((w - 1) / 2, y) for y in (-.5, h - .5)]
        if projection == 1:
            if _contained(native, centered, sizes, pole_points):
                raise _ProjectionLimit('圆柱投影无法完整展开极点，可选择等距柱状展开或墨卡托取景。')
        elif sizes is not None:
            _, poles, _ = _source_coordinates(native, centered, sizes, pole_points)
    if projection == 5:
        limited = _limited_mercator(native, centered, horizontal, pitch - vertical / 2,
                                    pitch + vertical / 2, poles)
        if limited is not None:
            return limited
    if projection in (0, 4, 6):
        # A back point or pole inside a photograph can be missed by perimeter samples.
        width, height = _EQ_SIZE
        singularities = {
            0: [(-.5, (height - 1) / 2)],
            4: [(-.5, (height - 1) / 2)],
            6: [(x, (height - 1) / 2) for x in (width / 4 - .5, width * .75 - .5)],
        }
        if _contained(native, centered, sizes, singularities[projection]):
            raise _ProjectionLimit('所选投影的奇点位于原片范围内。请切换为「等距柱状展开」或其他投影。')
    probe = _canvas(native, 'local-probe', centered, projection, field_max, (_SIDE, _SIDE))
    _, width, height, probe_field = _parameters(probe)
    low, high = _projected_bounds(native, probe, footprint)
    center = (np.asarray((width, height)) - 1) / 2
    extent = max(2 * np.maximum(center - low, high - center)[0], high[1] - low[1])
    reference = _field_radius(projection, probe_field / 2)
    field = min(field_max, _field_from_radius(projection, reference * extent / (_SIDE - 2 * _MARGIN)))
    if projection == 2 and len(poles):
        # Longitude spans a full turn around an interior pole. Perimeter
        # samples alone may also underestimate the true latitude extent.
        field = 360.
    if field <= .01:
        raise _ProjectionLimit('照片覆盖范围过小，无法生成预览。')
    if not periodic and field >= field_max:
        implied_x = np.maximum(center - low, high - center)[0]
        if implied_x >= _SIDE / 2 - 1:
            raise _ProjectionLimit('所选投影无法完整容纳原片的横向范围。请选择其他投影。')
    # The translation from the crop window into the centered chart is retained in PTO.
    scale = reference / _field_radius(projection, field / 2)
    chart_height = math.ceil(2 * (max(center[1] - low[1], high[1] - center[1]) * scale + _MARGIN))
    if projection == 2:
        chart_height = min(chart_height, math.ceil(180 * _SIDE / field))
        if len(poles):
            chart_height = _SIDE // 2
    if chart_height > _SIDE * 8:
        raise _ProjectionLimit('所选投影产生的拉伸过大。请选择其他投影。')
    chart = _canvas(native, 'local-chart', centered, projection, field, (_SIDE, chart_height))
    _, width, height, actual_field = _parameters(chart)
    low, high = _projected_bounds(native, chart, footprint)
    wrap = periodic and actual_field == 360.
    extends = (low + .5 < -1) | (high + .5 > np.asarray((width, height)) + 1)
    if extends.any():
        raise _ProjectionLimit('所选投影无法在有限画布内保留全部原片。请选择其他投影。')
    left, top = np.maximum(0, np.floor(low + .5 - _MARGIN)).astype(int)
    right, bottom = np.minimum((width, height), np.ceil(high + .5 + _MARGIN)).astype(int)
    if wrap:
        left, right = 0, width
    if projection == 2:
        if 0 in poles:
            top = 0
        if 1 in poles:
            bottom = height
    crop = (int(left), int(right), int(top), int(bottom))
    final = native.modify('render', chart, '--crop=' + ','.join(map(str, crop)))
    if _parameters(final) != (projection, width, height, actual_field):
        raise ValueError('Hugin 修改了最终画布的投影、尺寸或视场。')
    return _Layout(final, crop, low, high, wrap)



def _source_coordinates(native, equi, sizes, positions):
    width, height = _EQ_SIZE
    count = len(positions)
    points = np.c_[np.repeat(np.arange(len(sizes)), count), np.tile(positions, (len(sizes), 1))]
    mapped = native.transform(equi, points, inverse=True)
    source_sizes = np.repeat(sizes, count, axis=0)
    valid = np.flatnonzero(np.isfinite(mapped).all(axis=1) &
                           ((mapped >= -.5) & (mapped <= source_sizes - .5)).all(axis=1))
    if len(valid):
        reprojection = native.transform(equi, np.c_[points[valid, 0], mapped[valid]])
        delta = reprojection - points[valid, 1:]
        delta[:, 0] = (delta[:, 0] + width / 2) % width - width / 2
        polar = np.abs(points[valid, 2] + .5 - height / 2) == height / 2
        delta[polar, 0] = 0  # Longitude is undefined at a pole.
        valid = valid[np.isfinite(delta).all(axis=1) & (np.abs(delta).max(axis=1) < .05)]
    image, position = divmod(valid, count)
    return image, position, mapped[valid]


def _contained(native, equi, sizes, positions):
    return _source_coordinates(native, equi, sizes, positions)[0].size > 0


def _surround_layout(native, equi, sizes, footprint, paths, progress, rotation=0):
    from .sky_segment import segment_probability
    from .surround_projection import estimate_center

    masks = []
    for index, path in enumerate(paths, 1):
        _check_cancelled(native.cancelled)
        progress(f'检查天空和地景 · {index}/{len(paths)}')
        probability = segment_probability(path)
        if probability is None:
            raise ValueError('缺少识别 360° 构图方向所需的天空模型。')
        masks.append(probability)
    width, height = _EQ_SIZE

    def evidence(directions):
        lon = np.arctan2(directions[:, 1], directions[:, 0])
        lat = np.arcsin(directions[:, 2].clip(-1, 1))
        positions = np.c_[(lon / (2 * np.pi) + .5) * width - .5,
                          height / 2 - lat * width / (2 * np.pi) - .5]
        images, cells, mapped = _source_coordinates(native, equi, sizes, positions)
        seen = {name: np.zeros(len(directions), bool) for name in ('sky', 'ground', 'interior_sky')}
        for image, (size, mask) in enumerate(zip(sizes, masks)):
            selected = images == image
            xy = mapped[selected]
            index = np.floor((xy + .5) / size * np.asarray(mask.shape[::-1])).astype(int)
            xx, yy = index.clip(0, np.asarray(mask.shape[::-1]) - 1).T
            values = mask[yy, xx]
            margin = .05 * size
            interior = ((xy >= margin) & (xy <= size - 1 - margin)).all(axis=1)
            seen['sky'][cells[selected]] |= values >= .8
            seen['ground'][cells[selected]] |= values <= .2
            seen['interior_sky'][cells[selected]] |= interior & (values >= .8)
        return seen

    progress('定位天空中心并核对环绕地景')
    geometry = dict(coordinate_frame='Hugin equirectangular', sky_poses=True, poses=True)
    center = estimate_center(None, geometry, None, native.cancelled, evidence=evidence)
    if center['status'] != 'accepted':
        raise ValueError(f"无法确定 360° 构图方向。{center['reason']}。")
    x, y, z = center['up_vector']
    yaw = math.degrees(math.atan2(y, x))
    pitch = math.degrees(math.asin(z))
    yaw_pto = native.modify('surround-yaw', equi, f'--rotate={-yaw:.10f},0,0')
    centered = native.modify('surround-center', yaw_pto, f'--rotate=0,{-pitch:.10f},0')
    if _contained(native, centered, sizes, [(-.5, (height - 1) / 2)]):
        raise ValueError('原片覆盖构图中心的正对方向，无法用有限立体投影完整显示。')

    projection = HUGIN_PROJECTIONS['surround']
    if rotation:
        centered = native.modify('surround-roll', centered, f'--rotate=0,0,{rotation:.10f}')
    probe = _canvas(native, 'surround-probe', centered, projection, 300, (_SIDE, _SIDE))
    midpoint = (_SIDE - 1) / 2
    points = native.transform(probe, footprint)
    if not np.isfinite(points).all() or np.any((points == -1).all(axis=1)):
        raise ValueError('无法测量环景完整边界。')
    extent = np.linalg.norm(points - midpoint, axis=1).max()
    field = _field_from_radius(projection, _field_radius(projection, 150)
                               * extent / (_SIDE / 2 - _MARGIN))
    if not 0 < field < 359:
        raise ValueError('原片覆盖过于接近立体投影背点，无法完整显示。')
    final = _canvas(native, 'render', centered, projection, field, (_SIDE, _SIDE))
    low, high = _projected_bounds(native, final, footprint)
    if min((low + .5).min(), (_SIDE - .5 - high).min()) < _MARGIN - 1:
        raise ValueError('360° 构图无法保留完整照片边界。')
    return _Layout(final, (0, _SIDE, 0, _SIDE), low, high), 'surround'



def _position(page, axis):
    def tag(name, default):
        entry = page.tags.get(name)
        value = entry.value if entry else default
        return value[0] / value[1] if isinstance(value, tuple) else value

    offset = tag(axis + 'Position', 0) * tag(axis + 'Resolution', 1)
    if abs(offset - round(offset)) > .02:
        raise ValueError('Nona 返回的图层位置不是完整像素。')
    return round(offset)


def _remap_geometry(layers, profile, timings=None):
    geometry = []
    for layer in layers:
        with tifffile.TiffFile(layer) as tiff:
            page = tiff.pages[0]
            height, width, channels = validate_page(page)
            if channels != 4 or page.dtype != np.uint16:
                raise ValueError(f'Nona 未生成有效的 16 位 RGBA 图层：{layer.name}。')
            tag = page.tags.get(34675)
            if tag is None or not timed_color(timings, matching_blend_profiles, profile, tag.value):
                raise ValueError(f'Nona 图层没有保留原片的 ICC：{layer.name}。')
            geometry.append((_position(page, 'X'), _position(page, 'Y'), width, height))
    return geometry


@contextmanager
def _remap_coverage(native, layers, layout, profile):
    left, right, top, bottom = layout.crop
    width, height = right - left, bottom - top
    geometry = _remap_geometry(layers, profile, native.timings)
    first_x = min(x for x, _, _, _ in geometry)
    first_y = min(y for _, y, _, _ in geometry)
    last_x = max(x + w for x, _, w, _ in geometry)
    last_y = max(y + h for _, y, _, h in geometry)
    candidates = [origin for origin in dict.fromkeys(((0, 0), (left, top)))
                  if origin[0] <= first_x <= last_x <= origin[0] + width
                  and origin[1] <= first_y <= last_y <= origin[1] + height]
    if not candidates:
        raise ValueError('重投影图层超出画布，无法保证完整覆盖。')

    with TemporaryFile(dir=native.folder) as coverage_file:
        shape = (last_y - first_y, last_x - first_x)
        coverage_file.truncate(math.prod(shape))
        union = np.memmap(coverage_file, shape=shape, dtype=bool, mode='r+')
        low, high = [last_x, last_y], [first_x - 1, first_y - 1]
        try:
            for layer, (x, y, _, _) in zip(layers, geometry):
                found = False
                with tifffile.TiffFile(layer) as tiff:
                    with closing(_source_blocks(layer, tiff.pages[0])) as blocks:
                        for row, col, pixels in blocks:
                            _check_cancelled(native.cancelled)
                            alpha = pixels[..., 3] > 0
                            ys = np.flatnonzero(np.any(alpha, axis=1))
                            if not ys.size:
                                continue
                            xs = np.flatnonzero(np.any(alpha, axis=0))
                            found = True
                            xx, yy = x + col, y + row
                            low = [min(low[0], xx + xs[0]), min(low[1], yy + ys[0])]
                            high = [max(high[0], xx + xs[-1]), max(high[1], yy + ys[-1])]
                            ox, oy = xx - first_x, yy - first_y
                            h, w = alpha.shape
                            union[oy:oy + h, ox:ox + w] |= alpha
                if not found:
                    raise ValueError(f'原片重投影后没有有效像素：{layer.name}。')

            # Nona versions may express layer offsets in the full chart or relative to its crop.
            shift = np.array((left, top))
            low, high = np.asarray(low) + shift, np.asarray(high) + shift

            def difference(origin):
                return (np.abs(low - origin - layout.projected_min).sum()
                        + np.abs(high - origin - layout.projected_max).sum())

            x0, y0 = min(candidates, key=difference)
            bounds = (low - (x0, y0), high - (x0, y0))
            sizes = [(w, h) for _, _, w, h in geometry]
            yield (x0, y0), (first_x - x0, first_y - y0), union, bounds, sizes
        finally:
            union._mmap.close()


def _verify_blend(output, size, profile, coverage, position, cancelled, timings=None):
    width, height = size
    x, y = position
    covered_height, covered_width = coverage.shape
    with tifffile.TiffFile(output) as tiff:
        page = tiff.pages[0]
        if validate_page(page) != (height, width, 4) or page.dtype != np.uint16:
            raise ValueError('融合输出的画布大小或像素格式无效。')
        tag = page.tags.get(34675)
        if tag is None or not timed_color(timings, matching_blend_profiles, profile, tag.value):
            raise ValueError('融合输出未保留原片 ICC。')
        with closing(_source_blocks(output, page)) as blocks:
            for row, col, pixels in blocks:
                _check_cancelled(cancelled)
                h, w = pixels.shape[:2]
                expected = np.zeros((h, w), dtype=bool)
                left, top = max(x, col), max(y, row)
                right, bottom = min(x + covered_width, col + w), min(y + covered_height, row + h)
                if left < right and top < bottom:
                    expected[top - row:bottom - row, left - col:right - col] = (
                        coverage[top - y:bottom - y, left - x:right - x])
                if not np.array_equal(pixels[..., 3] > 0, expected):
                    raise ValueError('融合后透明度覆盖与原片重投影范围不一致。')


def _composition_frame(layers, origin, width, height, profile, cancelled, timings=None):
    """Display the solved framing while Enblend prepares the accepted panorama."""
    from .panorama_encoding import _encode_block
    canvas = np.zeros((height, width, 4), dtype=np.uint16)
    for layer in layers:
        _check_cancelled(cancelled)
        with tifffile.TiffFile(layer) as tiff:
            page = tiff.pages[0]
            x = _position(page, 'X') - origin[0]
            y = _position(page, 'Y') - origin[1]
            pixels = page.asarray()
            h, w = pixels.shape[:2]
            np.copyto(canvas[y:y+h, x:x+w], pixels, where=pixels[..., 3:] > 0)
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    display = np.empty(canvas.shape, dtype=np.uint8)
    timed_color(timings, _encode_block, canvas, display, profile, srgb, None)
    return display


def _layer_progress(progress, pattern, title, count, start, end):
    from .export_progress import ExportProgress
    if not isinstance(progress, ExportProgress):
        return None
    seen = set()
    def update(lines):
        matches = re.findall(pattern, lines)
        if matches:
            seen.update(matches)
            progress.at(start + (end-start)*len(seen)/count,
                        f"{title} · {len(seen)}/{count} 张")
    return update


def _remap_layers(native, layout, count, compression, progress=None):
    left, right, top, bottom = layout.crop
    large = needs_bigtiff((right-left, bottom-top), 16)
    native.run('remap', 'nona', '-v', '-r', 'ldr', '-p', 'UINT16', '-m', 'TIFF_m',
               *(['--bigtiff'] if large else ()),
               '-z', compression, '-o', 'layer-', layout.pto,
               progress=_layer_progress(progress, rb'saving layer-(\d+)\.tif', '重投影原片', count, 3, 32))
    layers = sorted(native.folder.glob('layer-*.tif'))
    if len(layers) != count:
        raise ValueError('重投影图层数量与所选原片数量不符。')
    _repair_stereo_axis(native, layout, layers)
    return layers


def _blend(native, layout, count, profile, progress, *, compression='LZW', preview_seams=None):
    left, right, top, bottom = layout.crop
    width, height = right - left, bottom - top
    large = needs_bigtiff((width, height), 16)
    from .export_progress import stage
    stage(progress, 3, f'重投影原片 · {count} 张')
    layers = _remap_layers(native, layout, count, compression, progress)
    output = native.folder / 'panorama.tif'
    stage(progress, 33, '核对原片重投影覆盖')
    with _remap_coverage(native, layers, layout, profile) as (origin, position, union, bounds, sizes):
        x0, y0 = origin
        on_frame = native.on_composition_frame
        if on_frame is not None and not native.composition_shown:
            try:
                on_frame(_composition_frame(layers, origin, width, height, profile, native.cancelled, native.timings))
            except InterruptedError:
                raise
            except (OSError, ValueError, MemoryError, RuntimeError):
                progress('构图快览不可用，继续生成融合预览')
        stage(progress, 38, '自动选缝与多频段融合')
        args = ('--verbose=2', '-l', 'auto', '--primary-seam-generator=graph-cut',
                   *(['--parameter=export-bigtiff=true'] if large else ()),
                   f'--compression={compression.lower()}', '-d', '16', '-f', f'{width}x{height}+{x0}+{y0}',
                   *(['--wrap=horizontal'] if layout.wrap else ()), '-o', output,
                   '--', *(layer.name for layer in layers))
        if preview_seams is None:
            native.run('blend', 'enblend', *args, progress=_layer_progress(
                progress, rb'loading next image: layer-(\d+)\.tif', '自动选缝与多频段融合', count, 38, 78))
        else:
            preview_seams.blend(native, args)
        stage(progress, 80, '核对融合输出的透明覆盖与色彩配置')
        _verify_blend(output, (width, height), profile, union, position, native.cancelled, native.timings)
    if preview_seams is not None:
        preview_seams.collect(native, layout, profile, (width, height, x0, y0),
                              _saved_composition(layout, bounds, sizes, native.straight_input_bytes))
    return output, bounds, sizes


def rebuild_preview_seams(paths, composition, workdir, progress, cancelled, seams):
    """Replay only the saved preview geometry and bind the new pixels to their own seams."""
    _, crop, bounds, _, wrap = _composition_parts(composition)
    pto = workdir / 'saved-preview.pto'
    pto.write_bytes(composition.split(_COMPOSITION_INFO)[0])
    _validate_alignment(pto, paths)
    _, profile = _input_details(paths)
    layout = _Layout(pto, crop, *bounds, wrap)
    native = _Native(workdir, cancelled)
    tiff, measured, sizes = _blend(native, layout, len(paths), profile,
                                   progress, preview_seams=seams)
    if seams.owners is None:
        raise ValueError(seams.report.get('error') or '当前预览接缝未能保存。')
    if _saved_composition(layout, measured, sizes, native.straight_input_bytes) != composition:
        raise ValueError('原片的重投影范围已变化，无法恢复原构图。')
    if tuple(map(signature, paths)) != seams.sources:
        raise ValueError('原片在接缝重建期间发生变化。')
    image = workdir / 'preview.png'
    encode_panorama(tiff, image, dict(format='png', bits=8, color='srgb'), cancelled=cancelled)
    _check_cancelled(cancelled)
    return tiff, image


def _native_size(native, layout):
    projection, width, _, hfov = _parameters(layout.pto)
    optimal = native.modify('native-size', layout.pto, '--canvas=AUTO')
    auto_projection, auto_width, _, auto_hfov = _parameters(optimal)
    if auto_projection != projection or not math.isclose(auto_hfov, hfov, abs_tol=1e-7):
        raise ValueError('Hugin 无法在当前构图下计算推荐导出尺寸。')
    left, right, top, bottom = layout.crop
    return tuple(max(2, round(length * auto_width / width))
                 for length in (right - left, bottom - top))


def _saved_composition(layout, bounds, sizes, straight_bytes=0):
    details = dict(bounds=[point.tolist() for point in bounds], layers=sizes, wrap=layout.wrap)
    if straight_bytes:
        details['straight_input_bytes'] = straight_bytes
    return (layout.pto.read_bytes().rstrip(b'\r\n') + b'\n' + _COMPOSITION_INFO
            + json.dumps(details, separators=(',', ':')).encode('ascii') + b'\n')


def export_size(native_size, options=None):
    """Return the requested output size in pixels using the recommended crop aspect."""
    values = normalize(options)
    width, height = native_size
    if min(width, height) < 2:
        raise ValueError('全景构图的推荐尺寸无效，请重新生成预览。')
    target_width = values['width'] or max(2, round(width * values['percent'] / 100))
    return target_width, max(2, round(target_width * height / width))


def _composition_parts(composition):
    from . import native29
    if native29.native(composition):
        return native29.parts(composition)
    if not isinstance(composition, bytes):
        raise ValueError('全景构图数据无效，请重新生成预览。')
    lines = composition.splitlines()
    pto_lines = [line for line in lines if line.startswith(b'p ')]
    details = [line[len(_COMPOSITION_INFO):] for line in lines if line.startswith(_COMPOSITION_INFO)]
    try:
        pto, = pto_lines
        info = json.loads(details[0])
        _, width, height, _ = _panorama_fields(pto)
        crop = re.search(rb' S(\d+),(\d+),(\d+),(\d+)(?= |$)', pto)
        crop = tuple(map(int, crop.groups())) if crop else (0, width, 0, height)
        left, right, top, bottom = crop
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError('crop')
        low, high = np.asarray(info['bounds'], dtype=float)
        if low.shape != (2,) or high.shape != (2,) or not np.isfinite((low, high)).all():
            raise ValueError('bounds')
        layer_sizes = info['layers']
        if len(layer_sizes) != sum(line.startswith(b'i ') for line in lines):
            raise ValueError('layers')
        if not all(type(w) is int and type(h) is int and 0 < w <= right - left
                   and 0 < h <= bottom - top for w, h in layer_sizes):
            raise ValueError('layer size')
        if type(info['wrap']) is not bool:
            raise ValueError('wrap')
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError('全景构图数据无效，请重新生成预览。') from error
    return pto, crop, np.stack((low, high)), layer_sizes, info['wrap']


def _uses_partitioned(size, wrap):
    # On a periodic canvas both ends must share the phase of the six-level pyramid.
    return needs_bigtiff(size, 16) and (not wrap or size[0] % 64 == 0)


@lru_cache(maxsize=512)
def _decoded_source_bytes(stamp):
    """Worst-case spill for job13.install_reader, cached by the signed input."""
    path = Path(stamp[0])
    if tuple(signature(path)) != stamp:
        raise ValueError("拼接原片已变化，请核对底图。")
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        if page.dtype == np.uint16 and page.is_memmappable and image.byteorder == ('<' if np.little_endian else '>'):
            return 0
        return page.imagewidth * page.imagelength * 3 * 2


def export_requirements(composition, native_size, options=None):
    """Estimate peak work and output volume needs, including temporary encodings."""
    from . import desktop_framing as framing, native29
    raw, spec = framing.unpack(composition)
    _, crop, _, layers, wrap = _composition_parts(composition)
    width, height = export_size(native_size, options)
    preview_width, preview_height = crop[1] - crop[0], crop[3] - crop[2]
    scale = max(width / preview_width, height / preview_height)
    pixels = width * height
    # Allow for remapper ROI rounding on either edge, DEFLATE overhead and TIFF tables.
    layer_pixels = [min(width, math.ceil((w + 8) * scale) + 2)
                    * min(height, math.ceil((h + 8) * scale) + 2) for w, h in layers]
    tiled = native29.native(raw)
    if tiled:
        # render10 writes one RGBA16 canvas and blends tiles in memory. Even
        # small exports may spill every decoded source under memory pressure.
        spill = sum(_decoded_source_bytes(tuple(row)) for row in native29.head(raw)['sources'])
        work_bytes = 16_000_000 + 10 * pixels + spill
    else:
        work_bytes = 16_000_000 + 9 * sum(layer_pixels) + 10 * pixels + composition_input_bytes(raw)
    values = normalize(options)
    if values['format'] == 'jpeg' and max(width, height) > 65500:
        raise ValueError('JPEG 最长边不能超过 65500 像素，请降低导出尺寸或选择 TIFF。')
    # Enblend's image index is signed 32-bit even with a 64-bit TIFF container.
    if not tiled and _uses_partitioned((width, height), wrap):
        # Low-resolution layers and masks coexist with the full remaps. Allow a
        # scratch copy of the largest layer if its TIFF strips aren't mappable.
        seam_scale = 3200 / max(width, height)
        seam_pixels = math.ceil(width * seam_scale) * math.ceil(height * seam_scale)
        seam_layers = sum(math.ceil(n * seam_scale**2) for n in layer_pixels)
        work_bytes += 8 * max(layer_pixels) + 10 * seam_layers + (len(layers) + 12) * seam_pixels
    elif not tiled and pixels >= 2**31:
        raise ValueError('所选画布超过当前 Enblend 整幅融合的像素上限，请降低导出尺寸。')
    destination_bytes = (lzw_tiff_bytes((width, height), values['bits'])
                         if values['format'] == 'tiff' else 4_000_000 + 9 * pixels)
    if spec:
        dims = framing.raw_size(spec,(width,height))
        raw_work, _ = export_requirements(raw,dims,{"format":"tiff","bits":16})
        work_bytes = raw_work + 8*dims[0]*dims[1] + 8*pixels
    return work_bytes, destination_bytes


def _export_canvas(pto, crop, size):
    projection, width, height, hfov = _panorama_fields(pto)
    left, right, top, bottom = crop
    out_width, out_height = size
    scale = out_width / (right - left)
    canvas_width = max(out_width, round(width * scale))
    # PanoTools uses the horizontal angular pitch on both axes.
    chart_scale = canvas_width / width
    canvas_height = max(out_height, round(height * chart_scale))
    if projection == 2:
        canvas_height = max(out_height, min(canvas_height, math.ceil(180 * canvas_width / hfov)))

    def origin(start, original_canvas, canvas, length):
        centered = canvas / 2 + (start - original_canvas / 2) * chart_scale
        return min(canvas - length, max(0, round(centered)))

    x = origin(left, width, canvas_width, out_width)
    y = origin(top, height, canvas_height, out_height)
    return (canvas_width, canvas_height), (x, y)


def _export_layout(composition, destination, size):
    pto, crop, bounds, _, wrap = _composition_parts(composition)
    _, width, height, _ = _panorama_fields(pto)
    (canvas_width, canvas_height), (x, y) = _export_canvas(pto, crop, size)
    chart_scale = canvas_width / width
    out_width, out_height = size
    render_crop = (x, x + out_width, y, y + out_height)
    remapped = re.sub(rb' [wh]\d+(?= |$)', b'', pto)
    remapped = re.sub(rb' S\d+,\d+,\d+,\d+(?= |$)', b'', remapped)
    crop_text = ','.join(map(str, render_crop))
    remapped = remapped[:1] + f' w{canvas_width} h{canvas_height} S{crop_text}'.encode('ascii') + remapped[1:]
    destination.write_bytes(composition.replace(pto, remapped, 1))
    shifted = (bounds + .5 - np.array((width, height)) / 2) * chart_scale
    shifted += np.array((canvas_width, canvas_height)) / 2 - .5
    return _Layout(destination, render_crop, shifted[0], shifted[1], wrap)


def render_export(paths, composition, native_size, options, workdir, destination, progress, cancelled, *, timings=None):
    """Render the saved preview composition from the original TIFFs."""
    _check_cancelled(cancelled)
    paths = tuple(Path(path).resolve(strict=True) for path in paths)
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('请选择至少两张不同的底图原片。')
    workdir = Path(workdir).resolve(strict=True)
    destination = Path(destination).absolute()
    if any(workdir.iterdir()) or destination.exists() or destination.is_symlink():
        raise ValueError('全景导出需要空的独立工作目录和新的暂存文件。')
    if destination.is_relative_to(workdir):
        raise ValueError('全景导出暂存文件须位于工作目录之外。')
    work_bytes, destination_bytes = export_requirements(composition, native_size, options)
    same_volume = workdir.stat().st_dev == destination.parent.stat().st_dev
    if (shutil.disk_usage(workdir).free < work_bytes + (destination_bytes if same_volume else 0)
            or not same_volume and shutil.disk_usage(destination.parent).free < destination_bytes):
        raise ValueError('磁盘没有足够空间完成全景导出，请降低导出尺寸或腾出空间。')

    initial = [signature(path) for path in paths]
    _, profile = _input_details(paths, timings=timings)
    with TemporaryDirectory(prefix='export-', dir=workdir) as temp:
        native = _Native(Path(temp), cancelled, work_bytes, timings=timings)
        size = export_size(native_size, options)
        from . import desktop_framing as framing
        raw, spec = framing.unpack(composition)
        dims = framing.raw_size(spec,size) if spec else size
        wrap = _composition_parts(raw)[-1]
        from . import native29
        if native29.native(raw):
            if not spec and tuple(native_size)!=tuple(native29.head(raw)["native"]):
                raise ValueError("当前画布与原生构图尺寸不一致")
            tiff = native29.render_file(raw,paths,dims,native.folder,progress,cancelled)
        elif _uses_partitioned(dims, wrap):
            from .partitioned_panorama import render_partitioned
            tiff = render_partitioned(native.folder, paths, raw, dims, profile, progress,
                                      cancelled, budget=work_bytes)
        else:
            layout = _export_layout(raw, native.folder / 'render.pto', dims)
            _validate_alignment(layout.pto, paths)
            tiff, _, _ = _blend(native, layout, len(paths), profile, progress, compression='DEFLATE')
        if spec:
            tiff = framing.write_framed_tiff(tiff,native.folder/'framed.tif',spec,size,dims,wrap,native)
        _check_cancelled(cancelled)
        if [signature(path) for path in paths] != initial:
            raise ValueError('原片在导出期间发生变化，请重新生成预览。')
        from .export_progress import stage
        stage(progress, 85, f'编码全景成片 · {size[0]} × {size[1]}')
        color_detail = encode_panorama(tiff, destination, options, cancelled=cancelled, timings=timings)
        stage(progress, 98, color_detail or "核验全景成片")
        try:
            _check_cancelled(cancelled)
            if [signature(path) for path in paths] != initial:
                raise ValueError('原片在导出期间发生变化，请重新生成预览。')
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    return destination


def _preview_layout(native, solved, sizes, paths, mode, projection, rotation, progress):
    width, height = _EQ_SIZE
    equi = native.modify('equirectangular', solved, '--projection=2', '--fov=360x180',
                         f'--canvas={width}x{height}', f'--crop=0,{width},0,{height}')
    footprint = _footprint(sizes)
    if mode == 'local':
        return _local_layout(native, equi, sizes, footprint, projection)
    return _surround_layout(native, equi, sizes, footprint, paths, progress, rotation)


def render_preview(paths, mode, projection, workdir, progress, cancelled, *, alignment=None, rotation=0,
                   on_composition_frame=None, preview_seams=None, timings=None):
    """Render a private desktop preview and return display PNG, TIFF, and solved PTO paths."""
    _check_cancelled(cancelled)
    paths = tuple(Path(path).resolve(strict=True) for path in paths)
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('请选择至少两张不同的底图原片。')
    if mode not in ('local', 'surround'):
        raise ValueError('未知的全景底图类型。')
    if mode == 'surround' and projection not in (None, 'auto', 'surround'):
        raise ValueError('360° 底图使用天顶居中的立体投影。')
    if mode == 'local' and projection not in (
            None, 'auto', 'rectilinear', 'cylindrical', 'equirectangular',
            'stereographic', 'mercator', 'vertical_mercator'):
        raise ValueError('局部底图不支持所选投影。')

    workdir = Path(workdir).resolve(strict=True)
    if any(workdir.iterdir()):
        raise ValueError('全景预览需要空的独立工作目录。')
    initial = [signature(path) for path in paths]
    if timings is not None:
        for key in ('read_and_luminance_s', 'pair_matching_s', 'color_conversion_s',
                    'faint_star_controls_in_solved_pto'):
            timings.setdefault(key, 0.)
    sizes, profile = _input_details(paths, timings=timings)
    for executable in ('pto_gen', 'hugin_executor', 'pano_modify', 'pano_trafo', 'nona', 'enblend'):
        tool(executable)
    with TemporaryDirectory(prefix='stitch-', dir=workdir) as temp:
        native = _Native(Path(temp), cancelled, timings=timings)
        native.on_composition_frame = on_composition_frame
        if on_composition_frame is not None and alignment is None:
            def preview_geometry(geometry):
                try:
                    with TemporaryDirectory(prefix='framing-', dir=temp) as folder:
                        stage = _Native(Path(folder), cancelled, timings=timings)
                        layout, _ = _preview_layout(stage, geometry, sizes, paths, mode, projection,
                                                    rotation, lambda _: None)
                        layers = _remap_layers(stage, layout, len(paths), 'LZW')
                        left, right, top, bottom = layout.crop
                        with _remap_coverage(stage, layers, layout, profile) as coverage:
                            pixels = _composition_frame(layers, coverage[0], right-left, bottom-top,
                                                        profile, cancelled, timings)
                        on_composition_frame(pixels)
                        native.composition_shown = True
                except InterruptedError:
                    raise
                except (OSError, ValueError, MemoryError, RuntimeError):
                    progress('继续按完整相机解生成构图预览')
            native.on_geometry = preview_geometry
        solved, used_proxy_matches = _alignment(native, paths, alignment, progress, timings=timings)
        progress('测量原片覆盖和投影范围')
        layout, selected = _preview_layout(native, solved, sizes, paths, mode, projection, rotation, progress)
        native_size = _native_size(native, layout)
        tiff, bounds, layer_sizes = _blend(native, layout, len(paths), profile, progress,
                                           **({'preview_seams': preview_seams} if preview_seams is not None else {}))
        composition = _saved_composition(layout, bounds, layer_sizes, native.straight_input_bytes)
        progress('生成色彩管理预览并核对覆盖')
        image = native.folder / 'preview.png'
        encode_panorama(tiff, image, dict(format='png', bits=8, color='srgb'), cancelled=cancelled, timings=timings)
        _check_cancelled(cancelled)
        if [signature(path) for path in paths] != initial:
            raise ValueError('原片在拼接期间发生变化，请重新生成预览。')
        # The source paths were verified in the staging PTO and remain valid after publication.
        published = []
        try:
            for artifact in (solved, tiff, image):
                destination = workdir / artifact.name
                artifact.rename(destination)
                published.append(destination)
            _validate_alignment(published[0], paths)
        except BaseException:
            for destination in published:
                destination.unlink(missing_ok=True)
            raise
    profile_name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile))).strip()
    return dict(source_profile_name=profile_name, alignment=published[0], tiff=published[1], image=published[2], projection=selected,
                composition=composition, native_size=native_size, used_proxy_matches=used_proxy_matches)

