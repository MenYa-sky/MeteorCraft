"""Lease formal panorama work outside the shared preview/cache storage."""

from .i18n import tr
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import errno
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import time
from uuid import uuid4

from .storage import ROOT, _is_link, alive, cache_root, settings_home


_LOG = logging.getLogger(__name__)
_RESERVE = 256 * 1024**2
_SLOT = re.compile(r"[0-9a-f]{32}")
_NATIVE = {
    "hugin_executor.exe", "nona.exe", "enblend.exe", "enfuse.exe",
    "pano_modify.exe", "pano_trafo.exe", "pto_gen.exe", "checkpto.exe",
}
_INDETERMINATE = object()


def _plain(path, *, directory):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if _is_link(info) or not expected(info.st_mode):
        raise ValueError(tr("正式导出路径的类型或链接状态无效：{path}", path=path))
    return info


def _directory(path):
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(tr("正式导出需要绝对目录：{path}", path=path))
    for component in (*reversed(path.parents), path):
        info = _plain(component, directory=True)
        if info is None:
            raise FileNotFoundError(tr("正式导出目录不可用：{component}", component=component))
    return info


def _parent(path):
    info = _directory(path)
    for root in (cache_root(), ROOT / ".cache"):
        if path.is_relative_to(root.resolve()):
            raise ValueError(tr("正式导出目录须位于项目缓存之外：{path}", path=path))
    return info


def _identity(info):
    # POSIX ctime changes when an entry is created in a directory. Windows
    # st_ctime is its creation time on the supported Python versions.
    birth = getattr(info, "st_birthtime_ns", info.st_ctime_ns if os.name == "nt" else 0)
    return [info.st_dev, info.st_ino, birth]


@contextmanager
def _registry():
    home = settings_home()
    _directory(home)
    root = home / "formal-exports"
    root.mkdir(exist_ok=True)
    _directory(root)
    lock_path = root / "registry.lock"
    before = _plain(lock_path, directory=False)
    with lock_path.open("a+b") as lock:
        opened = os.fstat(lock.fileno())
        current = _plain(lock_path, directory=False)
        if (current is None or opened.st_nlink != 1 or not os.path.samestat(current, opened)
                or (before is not None and not os.path.samestat(before, opened))):
            raise ValueError(tr("正式导出登记锁无效：{lock_path}", lock_path=lock_path))
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(.025)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield root


def _write(slot, record):
    pending = slot.with_suffix(".tmp")
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(slot)


def _windows_api(*signatures):
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, result, arguments in signatures:
        method = getattr(api, name)
        method.restype = result
        method.argtypes = arguments
    return api


def _process_birth(pid):
    """Return a process creation token, None for exited, or indeterminate."""
    if os.name == "nt":
        api = _windows_api(
            ("OpenProcess", wintypes.HANDLE, (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)),
            ("GetProcessTimes", wintypes.BOOL,
             (wintypes.HANDLE, *(ctypes.POINTER(wintypes.FILETIME),) * 4)),
            ("WaitForSingleObject", wintypes.DWORD, (wintypes.HANDLE, wintypes.DWORD)),
            ("CloseHandle", wintypes.BOOL, (wintypes.HANDLE,)),
        )
        handle = api.OpenProcess(0x1000 | 0x100000, False, pid)
        if not handle:
            return None if ctypes.get_last_error() == 87 else _INDETERMINATE
        try:
            wait = api.WaitForSingleObject(handle, 0)
            if wait == 0:
                return None
            if wait != 258:
                return _INDETERMINATE
            times = [wintypes.FILETIME() for _ in range(4)]
            if api.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
                return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
            return _INDETERMINATE
        finally:
            api.CloseHandle(handle)
    try:
        info = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if info[0] in ("Z", "X"):
            return None
        return int(info[19])
    except (OSError, ValueError, IndexError):
        return _INDETERMINATE if alive(pid) else None


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
        ("default_heap", ctypes.c_size_t), ("module", wintypes.DWORD),
        ("threads", wintypes.DWORD), ("parent", wintypes.DWORD),
        ("priority", wintypes.LONG), ("flags", wintypes.DWORD), ("exe", wintypes.WCHAR * 260),
    ]


def _native_running(owner=None, work=None):
    if os.name != "nt":
        if work is None or not Path("/proc").is_dir():
            return False
        for process in Path("/proc").iterdir():
            if not process.name.isdecimal():
                continue
            try:
                cwd = (process / "cwd").readlink()
                if cwd.is_relative_to(work):
                    return True
            except (OSError, ValueError):
                continue
        return False
    api = _windows_api(
        ("CreateToolhelp32Snapshot", wintypes.HANDLE, (wintypes.DWORD, wintypes.DWORD)),
        ("Process32FirstW", wintypes.BOOL, (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry))),
        ("Process32NextW", wintypes.BOOL, (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry))),
        ("CloseHandle", wintypes.BOOL, (wintypes.HANDLE,)),
    )
    snapshot = api.CreateToolhelp32Snapshot(2, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        return True
    try:
        entry = _ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        more = api.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            if entry.exe.lower() in _NATIVE and (owner is None or owner == entry.parent):
                return True
            more = api.Process32NextW(snapshot, ctypes.byref(entry))
        return ctypes.get_last_error() != 18  # ERROR_NO_MORE_FILES
    finally:
        api.CloseHandle(snapshot)


def _paths(token, record):
    work_parent = Path(record["work_parent"])
    output_parent = Path(record["output_parent"])
    if (_identity(_parent(work_parent)) != record["work_parent_id"]
            or _identity(_parent(output_parent)) != record["output_parent_id"]):
        raise ValueError(tr("正式导出的父目录已变化。"))
    return (work_parent / f".meteorcraft-work-{token}",
            output_parent / f".meteorcraft-{token}.part")


def _filename(name):
    return (isinstance(name, str) and name not in ("", ".", "..")
            and Path(name).name == name and (os.name != "nt" or ":" not in name))


def _read(slot):
    info = _plain(slot, directory=False)
    if info is None or info.st_nlink != 1 or not 0 < info.st_size <= 32768:
        raise ValueError(tr("正式导出登记文件无效。"))
    record = json.loads(slot.read_text(encoding="utf-8"))
    name = record["destination"]
    if (type(record["version"]) is not int or record["version"] != 1
            or not _filename(name) or type(record["pid"]) is not int
            or not 0 < record["pid"] < 2**31
            or (record["birth"] is not None and (type(record["birth"]) is not int or record["birth"] <= 0))
            or any(type(record[key]) is not int or record[key] < 0 for key in ("work_bytes", "output_bytes"))):
        raise ValueError(tr("正式导出登记内容无效。"))
    for field in ("work_parent_id", "output_parent_id", "work_id", "stage_id"):
        value = record.get(field) if field == "stage_id" else record[field]
        if field in ("work_id", "stage_id") and value is None:
            continue
        if not isinstance(value, list) or len(value) != 3 or any(type(n) is not int for n in value):
            raise ValueError(tr("正式导出登记目录身份无效。"))
    return record


def _validate_tree(path):
    for child in path.iterdir():
        info = child.lstat()
        if _is_link(info):
            raise ValueError(tr("正式导出工作目录中存在链接：{child}", child=child))
        if stat.S_ISDIR(info.st_mode):
            _validate_tree(child)
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(tr("正式导出工作目录中存在无法确认的文件：{child}", child=child))


def _clean(slot, record):
    work, stage = _paths(slot.stem, record)
    info = _plain(work, directory=True)
    if record["work_id"] is None:
        # An interruption between mkdir and recording the identity can
        # only leave an empty directory. Never recurse on an unverified one.
        if info is not None:
            work.rmdir()
    else:
        if info is not None:
            if _identity(info) != record["work_id"]:
                raise ValueError(tr("正式导出工作目录身份已变化：{work}", work=work))
            _validate_tree(work)
        directory_output = "stage_id" in record
        stage_info = _plain(stage, directory=directory_output)
        if stage_info is not None:
            if directory_output:
                if record["stage_id"] is None:
                    stage.rmdir()
                elif record["stage_id"] == _identity(stage_info):
                    _validate_tree(stage)
                    shutil.rmtree(stage)
                else:
                    raise ValueError(tr("正式导出暂存目录身份无法确认：{stage}", stage=stage))
            else:
                if stage_info.st_nlink != 1:
                    published = _plain(stage.with_name(record["destination"]), directory=False)
                    if published is None or not os.path.samestat(stage_info, published):
                        raise ValueError(tr("正式导出暂存文件身份无法确认：{stage}", stage=stage))
                stage.unlink()
        if info is not None:
            current = _plain(work, directory=True)
            if current is None or _identity(current) != record["work_id"]:
                raise ValueError(tr("正式导出工作目录身份已变化：{work}", work=work))
            shutil.rmtree(work)
    slot.unlink()


def _slots(root):
    for slot in root.glob("*.json"):
        if _SLOT.fullmatch(slot.stem):
            try:
                yield slot, _read(slot)
            except (ValueError, OSError, KeyError, TypeError) as error:
                _LOG.warning(tr("无法核对正式导出登记 %s：%s"), slot, error)


def _recover(root, records):
    removed = 0
    for pending in root.glob("*.tmp"):
        if not _SLOT.fullmatch(pending.stem):
            continue
        try:
            info = _plain(pending, directory=False)
            if info is not None and info.st_nlink == 1:
                pending.unlink()
        except (ValueError, OSError) as error:
            _LOG.warning(tr("无法清理正式导出的登记暂存 %s：%s"), pending, error)
    native_running = None
    for slot, record in records:
        birth = _process_birth(record["pid"])
        if birth is _INDETERMINATE or (birth is not None and record["birth"] in (None, birth)):
            continue
        try:
            work, _ = _paths(slot.stem, record)
            if os.name == "nt":
                # Native workers may still be exiting after their owner
                # died. A descendant can outlive its immediate parent.
                if native_running is None:
                    native_running = _native_running()
                if native_running:
                    continue
            elif _native_running(work=work):
                continue
            _clean(slot, record)
            removed += 1
        except (ValueError, OSError, KeyError, TypeError) as error:
            _LOG.warning(tr("已保留无法安全回收的正式导出任务 %s：%s"), slot, error)
    return removed


def recover_workspaces():
    """Remove verified abandoned export artifacts and return the number of jobs reclaimed."""
    try:
        with _registry() as root:
            return _recover(root, list(_slots(root)))
    except (OSError, ValueError) as error:
        _LOG.warning(tr("无法打开正式导出登记目录：%s"), error)
        return 0


def _check_space(work, output, record, records):
    needed = {}
    paths = {}
    for path, prefix in ((work, "work"), (output, "output")):
        device = record[prefix + "_parent_id"][0]
        paths[device] = path
        needed[device] = needed.get(device, 0) + record[prefix + "_bytes"]
    for slot, active in records:
        if not slot.exists():
            continue
        birth = _process_birth(active["pid"])
        if birth is None or (birth is not _INDETERMINATE and active["birth"] not in (None, birth)):
            continue
        for prefix in ("work", "output"):
            device = active[prefix + "_parent_id"][0]
            if device in needed:
                needed[device] += active[prefix + "_bytes"]
    for device, path in paths.items():
        required = needed[device] + _RESERVE
        free = shutil.disk_usage(path).free
        if free < required:
            raise ValueError(tr("正式导出磁盘空间不足：{path}。需要 {v1:,.2f} GB（含余量及在途任务），可用 {v2:,.2f} GB。", path=path, v1=required / 1000000000.0, v2=free / 1000000000.0))


@contextmanager
def workspace(destination, work_parent, work_bytes, output_bytes, *, directory_output=False):
    """Yield an empty job directory and an unused, sibling output staging path."""
    if any(type(n) is not int or n < 0 for n in (work_bytes, output_bytes)):
        raise ValueError(tr("正式导出空间估算须为非负整数。"))
    destination = Path(destination)
    output_parent = destination.parent
    work_parent = output_parent if work_parent is None else Path(work_parent)
    with _registry() as root:
        records = list(_slots(root))
        _recover(root, records)
        if not _filename(destination.name):
            raise ValueError(tr("目标文件名称无效，请选择新文件名。"))
        if os.path.lexists(destination):
            raise FileExistsError(tr("目标文件已存在，请选择新文件名。"))
        pid = os.getpid()
        birth = _process_birth(pid)
        record = dict(version=1, pid=pid, birth=None if birth is _INDETERMINATE else birth,
                      destination=destination.name, work_parent=str(work_parent), output_parent=str(output_parent),
                      work_parent_id=_identity(_parent(work_parent)),
                      output_parent_id=_identity(_parent(output_parent)),
                      work_bytes=work_bytes, output_bytes=output_bytes, work_id=None)
        _check_space(work_parent, output_parent, record, records)
        if directory_output:
            record["stage_id"] = None
        token = uuid4().hex
        slot = root / f"{token}.json"
        work, stage = _paths(token, record)
        if destination in (work, stage) or any(os.path.lexists(path) for path in (slot, work, stage)):
            raise FileExistsError(tr("正式导出临时路径已被占用，请重试。"))
        _write(slot, record)
        try:
            work.mkdir(mode=0o700)
        except BaseException:
            slot.unlink(missing_ok=True)
            raise
        try:
            record["work_id"] = _identity(_directory(work))
            _write(slot, record)
            if directory_output:
                # This directory becomes the final delivery and must inherit
                # the selected output directory's ordinary access permissions.
                stage.mkdir()
                record["stage_id"] = _identity(_directory(stage))
                _write(slot, record)
        except BaseException:
            if directory_output and record.get("stage_id") is not None:
                stage.rmdir()
            work.rmdir()
            slot.unlink(missing_ok=True)
            raise
    try:
        yield work, stage
    finally:
        try:
            with _registry() as root:
                if slot.parent != root:
                    raise ValueError(tr("正式导出登记目录已变化。"))
                if _native_running(owner=pid, work=work):
                    _LOG.warning(tr("正式导出子进程尚在运行，暂缓回收工作空间 %s"), work)
                else:
                    _clean(slot, record)
        except (ValueError, OSError) as error:
            _LOG.warning(tr("正式导出工作空间待下次启动回收 %s：%s"), work, error)

