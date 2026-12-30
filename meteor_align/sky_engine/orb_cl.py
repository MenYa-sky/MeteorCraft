import sys,os
# orb_cl.py
import ctypes as ct
import os

import numpy as np

from .feature_distance import hits as cpu_hits, native


P = ct.c_void_p
I = ct.c_int32
U = ct.c_uint32
Z = ct.c_size_t
Bits = ct.c_uint64
BATCH = 32
LANES = 64

SOURCE = r"""
#define LANES 64

__kernel __attribute__((reqd_work_group_size(LANES, 1, 1)))
void best2(__global const uint *bank,
           __global const uint *jobs,
           __global int4 *out)
{
    const uint row = get_group_id(0);
    const uint lane = get_local_id(0);
    __global const uint *job = jobs + 5 * get_group_id(1);
    if (row >= job[2])
        return;

    const uint8 query = vload8((size_t)job[0] + row, bank);
    uint first = 0xffffffffu;
    uint second = 0xffffffffu;

    for (uint j = lane; j < job[3]; j += LANES) {
        const uint8 other = vload8((size_t)job[1] + j, bank);
        const uint8 d = popcount(query ^ other);
        const uint distance = d.s0 + d.s1 + d.s2 + d.s3
                            + d.s4 + d.s5 + d.s6 + d.s7;
        const uint key = (distance << 16) | j;
        second = min(second, max(first, key));
        first = min(first, key);
    }

    __local uint2 partial[LANES];
    partial[lane] = (uint2)(first, second);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint step = LANES / 2; step > 0; step >>= 1) {
        if (lane < step) {
            const uint2 rhs = partial[lane + step];
            second = min(min(second, rhs.y), max(first, rhs.x));
            first = min(first, rhs.x);
            partial[lane] = (uint2)(first, second);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0) {
        out[(size_t)job[4] + row] = (int4)(
            first & 0xffffu, second & 0xffffu, first >> 16, second >> 16);
    }
}
"""


class OpenCLError(RuntimeError):
    pass


def check(status, call):
    if status:
        raise OpenCLError(f"{call} returned {status}")


def bind_opencl():
    cl = ct.WinDLL("OpenCL.dll", winmode=0x800)
    ptr = ct.POINTER
    signatures = {
        "GetPlatformIDs": (I, [U, ptr(P), ptr(U)]),
        "GetDeviceIDs": (I, [P, Bits, U, ptr(P), ptr(U)]),
        "GetDeviceInfo": (I, [P, U, Z, P, ptr(Z)]),
        "CreateContext": (P, [P, U, ptr(P), P, P, ptr(I)]),
        "CreateCommandQueue": (P, [P, P, Bits, ptr(I)]),
        "CreateProgramWithSource": (P, [P, U, ptr(ct.c_char_p), ptr(Z), ptr(I)]),
        "BuildProgram": (I, [P, U, ptr(P), ct.c_char_p, P, P]),
        "GetProgramBuildInfo": (I, [P, P, U, Z, P, ptr(Z)]),
        "CreateKernel": (P, [P, ct.c_char_p, ptr(I)]),
        "CreateBuffer": (P, [P, Bits, Z, P, ptr(I)]),
        "SetKernelArg": (I, [P, U, Z, P]),
        "EnqueueWriteBuffer": (I, [P, P, U, Z, Z, P, U, P, P]),
        "EnqueueReadBuffer": (I, [P, P, U, Z, Z, P, U, P, P]),
        "EnqueueNDRangeKernel": (I, [P, P, U, ptr(Z), ptr(Z), ptr(Z), U, P, P]),
        "Finish": (I, [P]),
    }
    for name in ("Context", "CommandQueue", "Program", "Kernel", "MemObject"):
        signatures[f"Release{name}"] = (I, [P])
    for name, (result, args) in signatures.items():
        func = getattr(cl, f"cl{name}")
        func.restype, func.argtypes = result, args
    return cl


def info_text(func, *args):
    size = Z()
    check(func(*args, 0, None, ct.byref(size)), func.__name__)
    data = ct.create_string_buffer(max(1, size.value))
    check(func(*args, size.value, data, None), func.__name__)
    return data.value.decode("utf-8", "replace")


def find_device(cl):
    count = U()
    check(cl.clGetPlatformIDs(0, None, ct.byref(count)), "clGetPlatformIDs")
    platforms = (P * count.value)()
    check(cl.clGetPlatformIDs(len(platforms), platforms, None), "clGetPlatformIDs")
    for platform in platforms:
        status = cl.clGetDeviceIDs(platform, 4, 0, None, ct.byref(count))
        if status == -1:  # CL_DEVICE_NOT_FOUND
            continue
        check(status, "clGetDeviceIDs")
        devices = (P * count.value)()
        check(cl.clGetDeviceIDs(platform, 4, len(devices), devices, None), "clGetDeviceIDs")
        for device in devices:
            name = info_text(cl.clGetDeviceInfo, device, 0x102B)  # CL_DEVICE_NAME
            if "RTX 3060 TI" in name.upper():
                little = U()
                check(cl.clGetDeviceInfo(device, 0x1026, ct.sizeof(little),
                                         ct.byref(little), None), "CL_DEVICE_ENDIAN_LITTLE")
                if little.value:
                    return P(device)
    raise OpenCLError("未找到小端 RTX 3060 Ti OpenCL 设备")


class _DeviceMatcher:
    def __init__(self, banks):
        self.cl = cl = bind_opencl()
        self.resources = []
        self.queue = None
        self.bases = {}
        self.used = 0

        try:
            capacity = sum(map(len, banks.values()))
            max_rows = max(map(len, banks.values()), default=0)
            if capacity > 0xffffffff or max_rows * BATCH > 0xffffffff:
                raise OpenCLError("描述符或输出偏移超出 uint32 范围")
            device = find_device(cl)
            ctx = self.create("Context", "Context", None, 1, ct.byref(device), None, None)
            self.queue = self.create("CommandQueue", "CommandQueue", ctx, device, 0)
            source = ct.c_char_p(SOURCE.encode("ascii"))
            program = self.create(
                "ProgramWithSource", "Program", ctx, 1, ct.byref(source), None)
            status = cl.clBuildProgram(program, 1, ct.byref(device), b"-cl-std=CL1.2",
                                       None, None)
            if status:
                log = info_text(cl.clGetProgramBuildInfo, program, device, 0x1183)
                raise OpenCLError(f"clBuildProgram returned {status}\n{log}")
            self.kernel = self.create("Kernel", "Kernel", program, b"best2")
            self.bank = self.create("Buffer", "MemObject", ctx, 4, max(32, capacity * 32), None)
            self.jobs = self.create("Buffer", "MemObject", ctx, 4, BATCH * 5 * 4, None)
            self.out = self.create("Buffer", "MemObject", ctx, 2, max(16, BATCH * max_rows * 16),
                                   None)
            for index, handle in enumerate((self.bank, self.jobs, self.out)):
                arg = P(handle)
                check(cl.clSetKernelArg(self.kernel, index, ct.sizeof(arg), ct.byref(arg)),
                      "clSetKernelArg")
        except BaseException:
            self.close()
            raise

    def create(self, name, release, *args):
        error = I()
        handle = getattr(self.cl, f"clCreate{name}")(*args, ct.byref(error))
        check(error.value, f"clCreate{name}")
        if not handle:
            raise OpenCLError(f"clCreate{name} returned NULL")
        self.resources.append((getattr(self.cl, f"clRelease{release}"), handle))
        return handle

    def write(self, buffer, offset, data):
        if data.nbytes:
            check(self.cl.clEnqueueWriteBuffer(self.queue, buffer, 1, offset, data.nbytes,
                                               data.ctypes.data, 0, None, None),
                  "clEnqueueWriteBuffer")

    def run(self, block, banks):
        max_rows = max(len(banks[a]) for a, _ in block)
        if max_rows == 0:
            return [np.empty((0, 4), np.int32) for _ in block]
        if any(len(banks[b]) > 65536 for _, b in block):
            raise OpenCLError("训练集超过 GPU 内核的 65536 行上限")

        missing = [key for key in dict.fromkeys(key for pair in block for key in pair)
                   if key not in self.bases]
        if missing:
            staging = np.empty((sum(len(banks[key]) for key in missing), 32), np.uint8)
            end = 0
            for key in missing:
                data = banks[key]
                self.bases[key] = self.used + end
                staging[end:end + len(data)] = data
                end += len(data)
            self.write(self.bank, self.used * 32, staging)
            self.used += end

        meta = np.empty((len(block), 5), np.uint32)
        offsets = [0]
        for index, (a, b) in enumerate(block):
            n = len(banks[a])
            meta[index] = (self.bases[a], self.bases[b], n, len(banks[b]), offsets[-1])
            offsets.append(offsets[-1] + n)

        result = np.empty((offsets[-1], 4), np.int32)
        self.write(self.jobs, 0, meta)
        global_size = (Z * 2)(max_rows * LANES, len(block))
        local_size = (Z * 2)(LANES, 1)
        cl = self.cl
        check(cl.clEnqueueNDRangeKernel(self.queue, self.kernel, 2, None, global_size,
                                        local_size, 0, None, None), "clEnqueueNDRangeKernel")
        check(cl.clEnqueueReadBuffer(self.queue, self.out, 1, 0, result.nbytes,
                                     result.ctypes.data, 0, None, None), "clEnqueueReadBuffer")
        return [result[start:stop] for start, stop in zip(offsets, offsets[1:])]

    def close(self):
        if self.queue:
            self.cl.clFinish(self.queue)
            self.queue = None
        while self.resources:
            release, handle = self.resources.pop()
            release(handle)


class BatchBest2:
    def __init__(self, features, *, verify=None):
        self.banks = {(i, k): view for i, (_, views, _) in enumerate(features)
                      for k, view in enumerate(views)}
        if any(a.dtype != np.uint8 or a.ndim != 2 or a.shape[1] != 32
               for a in self.banks.values()):
            raise ValueError("描述符必须是形状为 (n, 32) 的 uint8 数组")
        self.verify = bool(os.getenv("HAM_VERIFY")) if verify is None else verify
        self.fallback_reason = None
        self.gpu = None
        try:
            self.gpu = _DeviceMatcher(self.banks)
        except (OSError, AttributeError, OpenCLError) as exc:
            self.fallback_reason = str(exc)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.gpu is not None:
            self.gpu.close()
            self.gpu = None

    def match(self, jobs):
        results = []
        for start in range(0, len(jobs), BATCH):
            block = jobs[start:start + BATCH]
            arrays = [(self.banks[a], self.banks[b]) for a, b in block]
            if any(len(b) < 2 for _, b in arrays):
                raise ValueError("训练集至少需要两条描述符")

            if self.gpu is not None:
                try:
                    batch = self.gpu.run(block, self.banks)
                except OpenCLError as exc:
                    self.fallback_reason = str(exc)
                    self.gpu.close()
                    self.gpu = None
                else:
                    if self.verify:
                        for pair, actual, (a, b) in zip(block, batch, arrays):
                            np.testing.assert_array_equal(
                                actual, native(a, b), err_msg=f"OpenCL best2 {pair}")
                    results.extend(batch)
                    continue

            results.extend(cpu_hits(a, b) if len(a) else np.empty((0, 4), np.int32)
                           for a, b in arrays)
        return results
