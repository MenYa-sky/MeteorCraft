"""OpenCL interpolation for the verified Adobe RGB to LittleCMS sRGB transform."""
from .i18n import tr
import atexit
import ctypes as ct
import hashlib
import json
import logging
import math
from time import perf_counter
import threading

import numpy as np

from .discrete_gpu import discrete_devices
from .imagecodecs_runtime import require_codec
from . import storage


_SOURCE_HASH = "e5f6ffb83b6d3491301dd750975684cc5cc2a1951c994a14b08cfdaa0d75a041"
_COLD_PIXELS = 10_000_000
_WARM_PIXELS = 750_000
_lock = threading.Lock()
_device = None
_unavailable = False
_log = logging.getLogger(__name__)

# Mirror LittleCMS 2.17's 33-node grid and fixed-point tetrahedral interpolation.
_KERNEL = b"""
__kernel void transform(__global const ushort *source, __global ushort *target,
                        __global const ushort *table) {
    size_t pixel = get_global_id(0);
    int3 position = convert_int3(vload3(pixel, source)) * 32;
    position += (position + 32767) / 65535;
    int3 cell = position >> 16;
    int offset = cell.x * 1089 + cell.y * 33 + cell.z;
    int3 stride = select((int3)(1089, 33, 1), (int3)(0), cell == 32);
    int3 fraction = position & 65535;
    for (int pass = 0; pass < 3; ++pass) {
        int j = pass % 2;
        if (fraction[j] < fraction[j + 1]) {
            int value = fraction[j];
            fraction[j] = fraction[j + 1]; fraction[j + 1] = value;
            value = stride[j];
            stride[j] = stride[j + 1]; stride[j + 1] = value;
        }
    }
    int3 a = convert_int3(vload3(offset, table));
    int3 b = convert_int3(vload3(offset += stride.x, table));
    int3 c = convert_int3(vload3(offset += stride.y, table));
    int3 d = convert_int3(vload3(offset + stride.z, table));
    long3 sum = convert_long3(b-a)*fraction.x + convert_long3(c-b)*fraction.y
              + convert_long3(d-c)*fraction.z + 32769;
    vstore3(convert_ushort3(convert_long3(a) + ((sum + (sum >> 16)) >> 16)), pixel, target);
}
"""

Ptr, UInt, Size, Flags = ct.c_void_p, ct.c_uint, ct.c_size_t, ct.c_uint64


class OpenCLTransform:
    def __init__(self, source, target, candidate):
        self.name = candidate.name
        self.library = ct.WinDLL("OpenCL.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        self.handles = []
        self.buffers = []
        self.capacity = 0
        try:
            self._initialize(source, target, Ptr(candidate.handle))
        except BaseException:
            self.close()
            raise

    def _function(self, name, result, types):
        function = getattr(self.library, "cl" + name)
        function.restype = result
        function.argtypes = types
        return function

    def _call(self, name, types, *args):
        status = self._function(name, ct.c_int, types)(*args)
        if status:
            raise RuntimeError(f"OpenCL {name} failed ({status})")

    def _create(self, name, release, types, *args):
        status = ct.c_int()
        handle = self._function("Create" + name, Ptr, [*types, Ptr])(*args, ct.byref(status))
        if status.value or not handle:
            raise RuntimeError(f"OpenCL {name} failed ({status.value})")
        self.handles.append((release, handle))
        return handle

    def _initialize(self, source, target, device):
        self.context = self._create("Context", "Context", [Ptr, UInt, Ptr, Ptr, Ptr],
                                    None, 1, ct.byref(device), None, None)
        self.queue = self._create("CommandQueue", "CommandQueue", [Ptr, Ptr, Flags], self.context, device, 0)
        code = ct.c_char_p(_KERNEL)
        program = self._create("ProgramWithSource", "Program", [Ptr, UInt, Ptr, Ptr],
                               self.context, 1, ct.byref(code), None)
        self._call("BuildProgram", [Ptr, UInt, Ptr, Ptr, Ptr, Ptr], program, 1, ct.byref(device), None, None, None)
        self.kernel = self._create("Kernel", "Kernel", [Ptr, ct.c_char_p], program, b"transform")
        nodes = np.floor(np.linspace(0, 65535, 33) + 0.5).astype(np.uint16)
        lattice = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1)
        imagecodecs = require_codec("CMS")
        table = imagecodecs.cms_transform(lattice, source, target, colorspace="RGB", outcolorspace="RGB",
                                          outdtype="uint16", intent=1, flags=imagecodecs.CMS.FLAGS.NOOPTIMIZE)
        table[-1, -1, -1] = 65535  # LittleCMS white endpoint correction
        lut = self._create("Buffer", "MemObject", [Ptr, Flags, Size, Ptr], self.context, 36, table.nbytes,
                           table.ctypes.data)
        self._argument(2, lut)

    def _argument(self, index, buffer):
        self._call("SetKernelArg", [Ptr, UInt, Size, Ptr], self.kernel, index, ct.sizeof(Ptr), ct.byref(Ptr(buffer)))

    def _release_buffers(self):
        for handle in self.buffers:
            self._call("ReleaseMemObject", [Ptr], handle)
            self.handles.remove(("MemObject", handle))
        self.buffers.clear()
        self.capacity = 0

    def run(self, pixels):
        source = np.ascontiguousarray(pixels, dtype=np.uint16)
        target = np.empty_like(source)
        size = source.nbytes
        if size > self.capacity:
            self._release_buffers()
            for index, flags in enumerate((4, 2)):
                buffer = self._create("Buffer", "MemObject", [Ptr, Flags, Size, Ptr], self.context, flags, size, None)
                self.buffers.append(buffer)
                self._argument(index, buffer)
            self.capacity = size
        transfer = [Ptr, Ptr, UInt, Size, Size, Ptr, UInt, Ptr, Ptr]
        self._call("EnqueueWriteBuffer", transfer, self.queue, self.buffers[0], 1, 0, size,
                   source.ctypes.data, 0, None, None)
        count = Size(source.size // 3)
        self._call("EnqueueNDRangeKernel", [Ptr, Ptr, UInt, Ptr, Ptr, Ptr, UInt, Ptr, Ptr],
                   self.queue, self.kernel, 1, None, ct.byref(count), None, 0, None, None)
        self._call("EnqueueReadBuffer", transfer, self.queue, self.buffers[1], 1, 0, size,
                   target.ctypes.data, 0, None, None)
        return target

    def close(self):
        while self.handles:
            release, handle = self.handles.pop()
            self._function("Release" + release, ct.c_int, [Ptr])(handle)


_GPU_ERRORS = (AttributeError, OSError, RuntimeError, ValueError, MemoryError)
_SAMPLE_PIXELS = 512 * 512


def _calibrate(candidate, source, target, cpu):
    started = perf_counter()
    device = OpenCLTransform(source, target, candidate)
    try:
        setup = perf_counter() - started
        samples = np.random.default_rng(174).integers(0, 65536, (512, 512, 3), dtype=np.uint16)
        samples[0, :2] = [[0, 0, 0], [65535, 65535, 65535]]
        started = perf_counter()
        reference = cpu(samples, source, target)
        cpu_time = perf_counter() - started
        if not np.array_equal(reference, device.run(samples)):
            return {"verified": False}
        started = perf_counter()
        device.run(samples)
        return {"verified": True, "setup": setup, "cpu": cpu_time,
                "gpu": perf_counter() - started}
    finally:
        device.close()


def _assessment(candidate, source, target, cpu):
    # The built-in target ICC creation timestamp changes between exports.
    fingerprint = hashlib.sha256(b"|".join((
        b"v1", candidate.identity.encode(), candidate.name.encode(), candidate.driver.encode(),
        require_codec("CMS").cms_version().encode(), source, target[:24] + target[36:], _KERNEL))).hexdigest()
    path = None
    try:
        directory = storage.cache_subdirectory(storage.cache_root(), "gpu-color-calibration")
        path = storage.cache_file(directory / (fingerprint + ".json"))
        result = json.loads(path.read_text(encoding="utf8"))
        if isinstance(result, dict) and (result.get("verified") is False or (
                result.get("verified") is True and all(type(result.get(k)) in (float, int)
                and math.isfinite(result[k]) and result[k] > 0 for k in ("setup", "cpu", "gpu")))):
            return result
    except (ValueError, OSError):
        pass
    result = _calibrate(candidate, source, target, cpu)
    result.update(name=candidate.name, driver=candidate.driver)
    if path is not None:
        storage.save_cache_index(path, result)
    return result


def _choose_device(pixel_count, source, target, cpu):
    ranked = []
    for candidate in discrete_devices():
        try:
            result = _assessment(candidate, source, target, cpu)
        except _GPU_ERRORS as error:
            _log.info(tr("跳过显卡 %s：%s"), candidate.name, error)
            continue
        if result["verified"]:
            blocks = pixel_count / _SAMPLE_PIXELS
            estimate = result["setup"] + blocks * result["gpu"]
            if estimate < blocks * result["cpu"]:
                ranked.append((estimate, candidate))
    for _, candidate in sorted(ranked, key=lambda pair: pair[0]):
        try:
            return OpenCLTransform(source, target, candidate)
        except _GPU_ERRORS as error:
            _log.info(tr("无法启动显卡 %s：%s"), candidate.name, error)
    return None


def select_converter(pixel_count, source, target, cpu, *, used=None):
    """Called only for TIFF16 conversions to the application's built-in sRGB."""
    with _lock:
        minimum = _WARM_PIXELS if _device is not None else _COLD_PIXELS
        if _unavailable or pixel_count < minimum:
            return cpu
    if hashlib.sha256(source).hexdigest() != _SOURCE_HASH or require_codec("CMS").cms_version() != "lcms2 2.17.0":
        return cpu

    skip_gpu = False

    def convert(pixels, source_icc, target_icc):
        global _device, _unavailable
        nonlocal skip_gpu
        with _lock:
            if not skip_gpu and not _unavailable:
                try:
                    if _device is None:
                        _device = _choose_device(pixel_count, source_icc, target_icc, cpu)
                    if _device is None:
                        skip_gpu = True
                    else:
                        result = _device.run(pixels)
                        if used:
                            used(_device.name)
                        return result
                except _GPU_ERRORS as error:
                    _log.warning(tr("GPU 色彩转换不可用，当前块起使用 CPU：%s"), error)
                    _unavailable = True
                    if _device is not None:
                        _device.close()
                        _device = None
        return cpu(pixels, source_icc, target_icc)

    return convert


@atexit.register
def _shutdown():
    with _lock:
        if _device is not None:
            _device.close()
