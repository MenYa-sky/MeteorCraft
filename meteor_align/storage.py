"""Keep project data separate from disposable backend caches and logs."""

from contextlib import contextmanager
import errno
import json
import os
import re
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
PROJECT_CACHE_LIMIT = 5_000_000_000
MIB = 1024 ** 2
CACHE_FOLDERS = {"cache": "backend", "logs": "backend-logs"}
DEFAULT_CACHE_MB = (PROJECT_CACHE_LIMIT + MIB - 1) // MIB
REPARSE_POINT = 0x400
EDITABLE_SETTINGS = frozenset(("performance_mode", "max_workers", "gpu_sky", "wheel_detail", "press_loupe", "cache_mb", "logs_mb"))
_DEFAULT_SETTINGS = dict(cache_mb=DEFAULT_CACHE_MB, logs_mb=200, performance_mode="auto", max_workers=4,
                         gpu_sky=True, wheel_detail=True, press_loupe=True)


class CacheSpaceError(ValueError):
    """The shared cache has insufficient capacity for an operation."""


class CacheInventoryUnavailable(CacheSpaceError):
    """A sibling workspace prevented a complete cache size check."""


def settings_home():
    path = Path(os.environ.get("METEOR_CONFIG_HOME", ROOT / ".local/runtime")).absolute()
    return _plain_directory(path)


def _is_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & REPARSE_POINT
    )


def _plain_directory(path):
    """Reject symlinks and Windows junctions at managed boundaries."""
    if path.resolve() != path or (path.exists() and _is_link(path.lstat())):
        raise ValueError(f"缓存路径不能通过符号链接或目录联接：{path}")
    path.mkdir(parents=True, exist_ok=True)
    if _is_link(path.lstat()) or path.resolve() != path:
        raise ValueError(f"缓存路径不能通过符号链接或目录联接：{path}")
    return path


def cache_root():
    return Path(os.path.abspath(os.environ.get("METEOR_CACHE_ROOT", ROOT / ".cache")))


def _config_path():
    path = settings_home() / "storage.json"
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if _is_link(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"设置文件路径无效：{path}")
    return path


def _validate_config(value, *, legacy=False):
    if type(value["press_loupe"]) is not bool:
        raise ValueError("圆镜设置必须为布尔值。")
    if type(value["wheel_detail"]) is not bool:
        raise ValueError("滚轮高清预览设置必须为布尔值。")
    if type(value["gpu_sky"]) is not bool:
        raise ValueError("GPU 天空分割设置必须为布尔值。")
    if value["performance_mode"] not in ("auto", "eco", "custom"):
        raise ValueError("未知性能模式。")
    if type(value["max_workers"]) is not int or not 1 <= value["max_workers"] <= 32:
        raise ValueError("最大并发数须为 1–32 的整数。")
    for kind in CACHE_FOLDERS:
        key = kind + "_mb"
        maximum = 5120 if legacy else DEFAULT_CACHE_MB
        if type(value[key]) is not int or not 10 <= value[key] <= maximum:
            raise ValueError(f"容量范围为 10–{DEFAULT_CACHE_MB} MiB 的整数。")
        value[key] = min(value[key], DEFAULT_CACHE_MB)


def config():
    path = _config_path()
    value = dict(_DEFAULT_SETTINGS)
    if path.exists():
        try:
            recorded = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(recorded, dict):
                raise ValueError("顶层须为 JSON 对象。")
            value.update(recorded)
            _validate_config(value, legacy=True)
        except (ValueError, OSError) as error:
            raise ValueError(f"无法读取设置 {path}：{error}") from error
    # Legacy storage.json may name directories outside the shared cache.
    for kind, folder in CACHE_FOLDERS.items():
        value[kind + "_dir"] = str(cache_root() / folder)
    return value


def save_config(value):
    """Apply only editable fields under the same guard used to publish task leases."""
    if not isinstance(value, dict):
        raise ValueError("存储设置须为对象。")
    with _cache_guard():
        if not set(value) <= {"wheel_detail", "press_loupe"} and _is_busy():
            raise ValueError("有任务正在运行，完成或停止后再保存设置。")
        current = config()
        for kind in CACHE_FOLDERS:
            key = kind + "_dir"
            if key in value and Path(value[key]).absolute() != Path(current[key]):
                raise ValueError("此版本使用固定存储目录。")
        updated = {**current, **{key: value[key] for key in EDITABLE_SETTINGS if key in value}}
        _validate_config(updated)
        if updated != current:
            from .project import save_project
            save_project(_config_path(), updated)
        return updated


@contextmanager
def _cache_guard():
    """Serialize cleanup and lease changes across backend processes."""
    path = _plain_directory(cache_root()) / ".backend-cache.lock"
    try:
        info = path.lstat()
    except FileNotFoundError:
        pass
    else:
        if _is_link(info) or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"无效的缓存锁：{path}")
    with path.open("a+b") as lock:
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
                    time.sleep(.05)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _managed(kind):
    root = _plain_directory(cache_root())
    path = _plain_directory(root / CACHE_FOLDERS[kind])
    marker = path / ".meteor-managed.json"
    if not marker.exists() and not marker.is_symlink():
        if any(path.iterdir()):
            raise ValueError(f"缓存目录含有未登记文件，请核对目录：{path}")
        marker.write_text(json.dumps({"kind": kind}), encoding="utf-8")
    info = marker.lstat()
    if _is_link(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"无效的缓存目录标记：{marker}")
    if json.loads(marker.read_text(encoding="utf-8")).get("kind") != kind:
        raise ValueError(f"存储目录用途不一致：{path}")
    return path


def managed(kind):
    with _cache_guard():
        return _managed(kind)


def cache_dir(name=""):
    relative = Path(name)
    if relative.anchor or ".." in relative.parts:
        raise ValueError("无效的缓存子目录")
    return cache_subdirectory(managed("cache"), *relative.parts)


def cache_subdirectory(path, *parts):
    root = cache_root()
    path = Path(path).absolute().joinpath(*parts)
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"无效的后端缓存路径：{path}")
    return _plain_directory(path)


def cache_file(path):
    path = Path(path)
    if (not path.is_relative_to(cache_root()) or path.resolve() != path or
            (path.exists() and _is_link(path.lstat()))):
        raise ValueError(f"无效的后端缓存文件：{path}")
    return path


def logs_dir():
    return managed("logs")


def persistent_path(path):
    path = Path(path)
    if path.resolve().is_relative_to(cache_root().resolve()):
        raise ValueError(f"工程任务数据须位于项目缓存根目录之外：{path}")
    return path


def publish_new_file(staged, destination):
    """Publish a completed file on the same volume without claiming an existing name."""
    if os.name == "nt":
        os.rename(staged, destination)
        return
    try:
        os.link(staged, destination)
        return
    except OSError as error:
        if error.errno != errno.ENOTSUP:
            raise

    # exFAT on macOS supports neither hard links nor RENAME_EXCL. Reserve the
    # name exclusively, then replace only our empty reservation with the TIFF or project.
    destination = Path(destination)
    with destination.open("xb") as reservation:
        identity = os.fstat(reservation.fileno())

        def still_reserved():
            try:
                current = destination.lstat()
            except FileNotFoundError:
                return False
            return current.st_size == 0 and os.path.samestat(identity, current)

        if not still_reserved():
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))
        try:
            os.replace(staged, destination)
        except OSError:
            if still_reserved():
                destination.unlink(missing_ok=True)
            raise


def task_data_path(path):
    """Allow task data in a managed project's files directory or outside the cache."""
    path = Path(path)
    workspaces = cache_root() / CACHE_FOLDERS["cache"] / "project-workspaces"
    if path.is_relative_to(workspaces):
        parts = path.relative_to(workspaces).parts
        if len(parts) < 2 or parts[1] != "files" or path.resolve() != path:
            raise ValueError(f"工程工作目录无效：{path}")
        return path
    return persistent_path(path)


def task_root():
    value = os.environ.get("METEOR_PROJECT_DATA")
    path = task_data_path(Path(value) if value else settings_home() / "unsaved-project")
    task_data_path(path / "outputs").mkdir(parents=True, exist_ok=True)
    return path


def bind_project(path):
    if path:
        path = Path(path).absolute()
        os.environ["METEOR_PROJECT_DATA"] = str(path.with_name(path.stem + "_files"))
    else:
        os.environ.pop("METEOR_PROJECT_DATA", None)


def alive(pid):
    if os.name == "nt":
        import ctypes
        dll = ctypes.windll.kernel32
        dll.OpenProcess.restype = ctypes.c_void_p
        handle = dll.OpenProcess(0x1000, False, pid)
        if not handle:
            # Access denied is inconclusive and must protect the lease.
            return dll.GetLastError() == 5
        code = ctypes.c_ulong()
        dll.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        dll.CloseHandle.argtypes = [ctypes.c_void_p]
        ok = dll.GetExitCodeProcess(handle, ctypes.byref(code))
        dll.CloseHandle(handle)
        return not ok or code.value == 259
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_lease(slot):
    try:
        info = slot.lstat()
        if _is_link(info) or not stat.S_ISREG(info.st_mode):
            raise ValueError("无效的任务标记文件")
        record = json.loads(slot.read_text(encoding="utf-8"))
        if (type(record["pid"]) is not int or record["pid"] <= 0 or
                type(record["running"]) is not bool):
            raise ValueError("无效的任务状态")
        if "reservation" in record and (
                not isinstance(record["reservation"], str) or not record["reservation"] or
                type(record["bytes"]) is not int or record["bytes"] < 0):
            raise ValueError("无效的缓存预留")
        return record
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise CacheSpaceError(f"无法核对后端缓存任务标记，请检查：{slot}") from error


def _publish_lease(slot, record):
    temp = slot.with_suffix(".tmp")
    try:
        temp.write_text(record, encoding="utf-8")
        temp.replace(slot)
    finally:
        temp.unlink(missing_ok=True)


def _is_busy():
    roots = (settings_home() / "active", _managed("cache") / "_active_tasks")
    for root in roots:
        if not root.exists() and not root.is_symlink():
            continue
        root = _plain_directory(root)
        for slot in root.glob("*.json"):
            try:
                record = _read_lease(slot)
                if record["running"] and alive(record["pid"]):
                    return True
            except CacheSpaceError:
                return True
    return False


def is_busy():
    with _cache_guard():
        return _is_busy()


def _entries(root, excluded_dirs=()):
    def onerror(error):
        if not isinstance(error, FileNotFoundError):
            raise error

    for folder, dirs, names in os.walk(root, onerror=onerror, followlinks=False):
        folder = Path(folder)
        safe_dirs = []
        for name in dirs:
            try:
                if name not in excluded_dirs and not _is_link((folder / name).lstat()):
                    safe_dirs.append(name)
            except FileNotFoundError:
                continue
        dirs[:] = safe_dirs
        for name in names:
            path = folder / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode) and not _is_link(info):
                yield path, info.st_size, info.st_mtime_ns


def _files(kind):
    root = _managed(kind)
    return [
        entry for entry in _entries(root, ("_active_tasks",))
        if entry[0].name != ".meteor-managed.json"
    ]


def files(kind):
    with _cache_guard():
        return _files(kind)


def _budget(kind, value):
    return min(PROJECT_CACHE_LIMIT, int(value[kind + "_mb"]) * MIB)


def _accounted_files():
    root = cache_root()
    try:
        yield from _entries(root)
    except PermissionError as error:
        blocked = Path(error.filename) if error.filename else None
        if blocked is None or not blocked.is_relative_to(root):
            raise
        if blocked == root or any(blocked.is_relative_to(root / name) for name in CACHE_FOLDERS.values()):
            raise
        # Unknown occupancy cannot finance a cache write. Read-only tasks can
        # still use their project inputs and hold the normal cleanup lease.
        raise CacheInventoryUnavailable(f"无法统计项目缓存，目录不可读：{blocked}") from error


def _cache_occupancy():
    backend = _managed("cache")
    tasks = backend / "_active_tasks"
    reservations = {}
    if tasks.exists():
        for marker in _plain_directory(tasks).glob("*.json"):
            record = _read_lease(marker)
            if "reservation" not in record or not record["running"] or not alive(record["pid"]):
                continue
            path = backend / record["reservation"]
            if path.resolve() != path or backend not in path.parents:
                raise CacheSpaceError(f"无法核对后端缓存预留目录，请检查：{marker}")
            reservations[path] = record["bytes"]

    used = 0
    by_kind = dict.fromkeys(CACHE_FOLDERS, 0)
    folders = {cache_root() / folder: kind for kind, folder in CACHE_FOLDERS.items()}
    for path, size, _ in _accounted_files():
        used += size
        for parent in path.parents:
            if parent in folders:
                by_kind[folders[parent]] += size
                break
        if reservations:
            for parent in path.parents:
                if parent in reservations:
                    reservations[parent] -= size
                    break
    # Consumed bytes are already counted in used.
    reserved = sum(max(0, remaining) for remaining in reservations.values())
    return used, reserved, by_kind


def _cache_usage():
    used, reserved, _ = _cache_occupancy()
    return used, reserved


def cleanup_plan(kind, all_files=False):
    with _cache_guard():
        candidates = _cleanup_candidates(kind, _managed(kind))
        ordered = sorted(candidates.items(), key=lambda item: item[1][1])
        if not all_files:
            excess = sum(size for _, size, _ in _files(kind)) - _budget(kind, config())
            used, reserved = _cache_usage()
            needed = max(excess, _space_needed(0, used, reserved))
            plan = []
            for path, identity in ordered:
                if needed <= 0:
                    break
                plan.append((path, identity))
                needed -= identity[0]
            ordered = plan
        return [(path, identity[0], identity[1]) for path, identity in ordered]


def clean(kind, plan):
    with _cache_guard():
        if _is_busy():
            raise ValueError("有任务正在运行，完成或停止后再清理")
        allowed = _cleanup_candidates(kind, _managed(kind))
        checked = {Path(path): allowed[Path(path)] for path, size, stamp in plan
                   if allowed.get(Path(path), ())[:2] == (size, stamp)}
        return _remove_candidates(checked)[1]


_ANALYSIS = re.compile(r"(?:stars|sky|detail-matte|panorama-seams|preview-ownership(?:-[a-f0-9]{64})?)-[a-f0-9]{64}\.npz")
_STITCH_FIELD = re.compile(r"[a-f0-9]{64}\.json")
_SLOT = re.compile(r"slot-[0-2]\.json")
_REUSE = re.compile(r"[a-f0-9]{64}\.(?:npz|json)")
_PROJECT_KEY = re.compile(r"[a-f0-9]{16}")
_PREVIEW_KEY = re.compile(r"[a-f0-9]{64}")
_PREVIEW_ATTEMPT = re.compile(r"[a-f0-9]{32}")
_SOFTWARE_LOG = re.compile(r"software-[0-9]{8}\.log")
_REUSE_FOLDERS = {"preparation", "photometry", "photometry-samples", "scene-appearance"}
_PREVIEW_FILES = {"局部星空与地景底图.tif", "局部星空与地景底图.partial.tif", "预览.jpg", "颜色调整前.jpg",
                  "project.json", "report.json", "performance.json", "颜色协调.json", "统一画质方案.json",
                  "ground-tone.json", "ground-diagnostics.npz", "fusion-layers.npz", "天空地景过渡.json",
                  "衔接颜色检查.json"}


def _cleanup_allowed(kind, relative):
    parts = relative.parts
    if kind == "logs":
        return len(parts) == 1 and _SOFTWARE_LOG.fullmatch(parts[0]) is not None
    if len(parts) == 2:
        folder, name = parts
        return (folder == "analysis" and _ANALYSIS.fullmatch(name) is not None
                or folder == "meteor-stitch-fields" and _STITCH_FIELD.fullmatch(name) is not None
                or folder == "detail-index" and _SLOT.fullmatch(name) is not None)
    if len(parts) < 4 or parts[0] != "projects" or not _PROJECT_KEY.fullmatch(parts[1]):
        return False
    folder, name = parts[2], parts[-1]
    if len(parts) == 4:
        return (folder in _REUSE_FOLDERS and _REUSE.fullmatch(name) is not None
                or folder == "native-results" and _SLOT.fullmatch(name) is not None)
    if folder != "preview-base" or not _PREVIEW_KEY.fullmatch(parts[3]):
        return False
    return (len(parts) == 5 and name == "ready.json"
            or len(parts) == 6 and _PREVIEW_ATTEMPT.fullmatch(parts[4]) is not None and name in _PREVIEW_FILES)


def _cleanup_identity(path):
    info = path.lstat()
    if (_is_link(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve() != path):
        return None
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino


def _cleanup_candidates(kind, root):
    found = {}
    for path, _, _ in _files(kind):
        if _cleanup_allowed(kind, path.relative_to(root)):
            try:
                if identity := _cleanup_identity(path):
                    found[path] = identity
            except FileNotFoundError:
                continue
    return found


def _usage(kind, root, busy):
    used, reserved = _cache_usage()
    return dict(kind=kind, path=str(root), bytes=sum(item[1] for item in _files(kind)),
                project_cache_bytes=used, project_cache_reserved_bytes=reserved,
                filesystem_free_bytes=shutil.disk_usage(root).free, busy=busy,
                cache_limit_bytes=PROJECT_CACHE_LIMIT)


def storage_usage(kind):
    with _cache_guard():
        root = _managed(kind)
        return _usage(kind, root, _is_busy())


def plan_manual_cleanup(kind):
    with _cache_guard():
        if _is_busy():
            raise ValueError("有任务正在运行，完成或停止后再清理。")
        root = _managed(kind)
        return root, _cleanup_candidates(kind, root)


def apply_manual_cleanup(kind, root, planned):
    """Require the same confirmed directory, candidate files and identities before unlinking."""
    with _cache_guard():
        if _is_busy():
            raise ValueError("有任务正在运行，完成或停止后再清理。")
        if _managed(kind) != root:
            raise ValueError("存储目录已变化，请重新计算清理清单。")
        allowed = _cleanup_candidates(kind, root)
        if any(allowed.get(path) != identity for path, identity in planned.items()):
            raise ValueError("清单中的文件已变化，请重新计算清理清单。")
        count, removed = _remove_candidates(planned)
        return count, removed, _usage(kind, root, False)


def _remove_candidates(candidates, needed=None):
    removed = count = 0
    ordered = candidates.items() if needed is None else sorted(candidates.items(), key=lambda item: item[1][1])
    for path, identity in ordered:
        if needed is not None and removed >= needed:
            break
        try:
            if _cleanup_identity(path) != identity:
                continue
            path.unlink()
            removed += identity[0]
            count += 1
        except (PermissionError, FileNotFoundError):
            continue
    return count, removed


def _space_needed(required, used, reserved):
    return max(
        0,
        used + reserved + required - PROJECT_CACHE_LIMIT,
        reserved + required - shutil.disk_usage(cache_root()).free,
    )


def _enforce_limits(required=0, *, write_kind=None):
    used, reserved, by_kind = _cache_occupancy()
    value = config()

    def kind_excess(kind):
        upcoming = required if kind == write_kind else 0
        pending = reserved if kind == "cache" else 0
        return by_kind[kind] + upcoming + pending - _budget(kind, value)

    if not _is_busy():
        for kind in CACHE_FOLDERS:
            excess = kind_excess(kind)
            if excess > 0:
                _, removed = _remove_candidates(_cleanup_candidates(kind, _managed(kind)), excess)
                used -= removed
                by_kind[kind] -= removed
        excess = _space_needed(required, used, reserved)
        if excess:
            candidates = {path: identity for kind in CACHE_FOLDERS
                          for path, identity in _cleanup_candidates(kind, _managed(kind)).items()}
            _remove_candidates(candidates, excess)
            used, reserved, by_kind = _cache_occupancy()
    if _space_needed(required, used, reserved):
        raise CacheSpaceError(
            f"项目缓存上限为 {PROJECT_CACHE_LIMIT:,} 字节，或磁盘可用空间不足。"
            "可安全轮换的后端缓存不足，请等待其他任务结束或腾出空间后重试。"
        )
    checked = (write_kind,) if write_kind else CACHE_FOLDERS
    for kind in checked:
        if kind_excess(kind) > 0:
            label = "处理缓存" if kind == "cache" else "软件日志"
            raise CacheSpaceError(f"{label}超过设置上限，可安全轮换的文件不足。")


@contextmanager
def cache_write(required):
    """Check capacity and serialize a bounded disposable cache write."""
    with _cache_guard():
        _enforce_limits(required, write_kind="cache")
        yield


@contextmanager
def reserve_cache(attempt, required):
    """Budget one new render directory without holding the writer lock while rendering."""
    with _cache_guard():
        backend = _managed("cache")
        attempt = Path(attempt).absolute()
        if (backend not in attempt.parents or attempt.resolve() != attempt or
                attempt.exists()):
            raise ValueError(f"缓存预留必须使用后端缓存下的独立新目录：{attempt}")
        slots = _plain_directory(backend / "_active_tasks")
        slot = slots / (uuid.uuid4().hex + ".json")
        record = json.dumps(dict(pid=os.getpid(), running=True,
                                 reservation=str(attempt.relative_to(backend)), bytes=required))
        _enforce_limits(required + len(record.encode("utf-8")), write_kind="cache")
        _publish_lease(slot, record)
    try:
        yield
    finally:
        _finish_task(slot)


def reserve_preview_work(stack, attempt, budget, project_path):
    """Prefer budgeted cache space. A private preview job can also run beside its project."""
    try:
        stack.enter_context(reserve_cache(attempt, budget))
        return attempt
    except (CacheInventoryUnavailable, PermissionError) as error:
        if isinstance(error, PermissionError):
            if not error.filename or not Path(error.filename).is_relative_to(cache_root()):
                raise
        if not project_path:
            raise
        parent = Path(project_path).resolve().parent
        if parent.is_relative_to(cache_root().resolve()):
            # Never write unaccounted temporary data back into the shared cache.
            parent = settings_home()
            if parent.is_relative_to(cache_root().resolve()):
                raise
        if shutil.disk_usage(parent).free < budget + 256 * MIB:
            raise CacheSpaceError("工程所在磁盘空间不足，无法创建预览工作区。") from error
        temp = stack.enter_context(TemporaryDirectory(prefix=".meteor-preview-", dir=parent))
        return Path(temp) / "job"


def save_cache_index(path, record):
    """Publish an optional JSON pointer after budgeting its complete temp file."""
    required = len(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))
    try:
        with cache_write(required):
            from .project import save_project
            save_project(cache_file(path), record)
    except (ValueError, OSError):
        return


def begin_task():
    with _cache_guard():
        try:
            _enforce_limits()
        except CacheSpaceError:
            # Some tasks only read the cache or can proceed without a cache write.
            pass
        root = _plain_directory(_managed("cache") / "_active_tasks")
        slot = root / (uuid.uuid4().hex + ".json")
        _publish_lease(slot, json.dumps(dict(pid=os.getpid(), running=True)))
        return slot


def end_task(slot):
    if slot:
        with _cache_guard():
            folder = _plain_directory(_managed("cache") / "_active_tasks")
            path = Path(slot)
            if path.parent == folder:
                path.unlink(missing_ok=True)


def enforce_limits():
    with _cache_guard():
        _enforce_limits()


@contextmanager
def cache_task():
    """Hold the backend cleanup guard for an operation that uses cached inputs."""
    slot = begin_task()
    try:
        yield
    finally:
        _finish_task(slot, enforce=True)


def _finish_task(slot, enforce=False):
    try:
        end_task(slot)
        if enforce:
            enforce_limits()
    except (ValueError, OSError) as error:
        import logging
        logging.getLogger(__name__).warning("后端缓存收尾未完成：%s", error)


def recent_software_log():
    """Read only recognized software logs, with a bounded export size."""
    remaining = 512 * 1024
    chunks = []
    with _cache_guard():
        root = _managed("logs")
        candidates = sorted(
            (path for path in root.iterdir() if _SOFTWARE_LOG.fullmatch(path.name)),
            reverse=True,
        )
        for path in candidates[:7]:
            identity = _cleanup_identity(path)
            if identity is None or not identity[0]:
                continue
            size = identity[0]
            count = min(size, remaining)
            with path.open("rb") as stream:
                stream.seek(size - count)
                chunk = stream.read(count)
            if count < size:
                _, newline, chunk = chunk.partition(b"\n")
                chunk = b"[earlier entries omitted]\n" + (chunk if newline else b"")
            chunks.append(f"\n[{path.name}]\n" + chunk.decode("utf-8", errors="replace"))
            remaining -= count
            if remaining <= 0:
                break
    return "".join(reversed(chunks))


def log_event(message):
    payload = (time.strftime("%H:%M:%S ") + message + "\n").encode("utf-8")
    with _cache_guard():
        _enforce_limits(len(payload), write_kind="logs")
        path = cache_file(_managed("logs") / time.strftime("software-%Y%m%d.log"))
        with path.open("ab") as stream:
            stream.write(payload)


def scratch_root():
    path = task_data_path(task_root() / "tasks")
    task_data_path(path / "outputs").mkdir(parents=True, exist_ok=True)
    return path
