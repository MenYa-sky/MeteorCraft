"""Native memory measurements for bounded parallel processing."""
import ctypes,os
import subprocess
import sys


def available_memory():
    if sys.platform == 'darwin':
        try:
            stats = subprocess.check_output(['/usr/bin/vm_stat'], text=True, timeout=2)
            pages = dict(line.split(':', 1) for line in stats.splitlines() if ':' in line)
            reclaimable = sum(int(pages[key].strip().rstrip('.')) for key in ('Pages free', 'Pages inactive'))
            return reclaimable * os.sysconf('SC_PAGE_SIZE')
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            return None
    if os.name!='nt':return None
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(name,ctypes.c_ulonglong) for name in ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]
    info=Memory();info.length=ctypes.sizeof(info)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):raise OSError('无法读取可用内存')
    return int(info.available)


def process_memory():
    if sys.platform == 'darwin':
        import resource
        return dict(peak_working_set_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if os.name!='nt':return {}
    class Counters(ctypes.Structure):
        _fields_=[('size',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(name,ctypes.c_size_t) for name in ('peak_working_set','working_set','quota_peak_paged','quota_paged','quota_peak_nonpaged','quota_nonpaged','pagefile','peak_pagefile','private')]
    kernel=ctypes.windll.kernel32;kernel.GetCurrentProcess.restype=ctypes.c_void_p
    psapi=ctypes.windll.psapi;psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    info=Counters();info.size=ctypes.sizeof(info)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(info),info.size):raise OSError('无法读取进程内存')
    return dict(peak_working_set_bytes=int(info.peak_working_set),peak_commit_bytes=int(info.peak_pagefile))
