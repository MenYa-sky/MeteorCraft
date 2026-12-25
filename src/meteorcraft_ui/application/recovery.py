"""Three project-state recovery slots, independent of render checkpoints."""

from meteor_align.i18n import tr
import copy
import errno
import hashlib
import json
import os
import re
import stat
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4

from ..backend.project import ProjectBackend
from .project_lock import ProjectInUseError, ProjectLock
from .project_package import read_document, read_package, write_package

_SCOPE = "meteorcraft_project_state"
_VERSION = 1
_ID = re.compile(r"[a-f0-9]{32}")
_ORIGIN_DIGEST = re.compile(r"[a-f0-9]{64}")
_METADATA = "meteorcraft_ui"


def _process_created(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
        kernel.GetProcessTimes.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
                return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        finally:
            kernel.CloseHandle(handle)
    return None


def project_signature(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
        info = os.fstat(file.fileno())
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, digest.hexdigest()]


def _checksum(value):
    data = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def _plain(path, directory=False):
    if path.resolve() != path:
        raise ValueError(tr("恢复资料路径不能经过符号链接或目录联接：{path}", path=path))
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400
            or (directory and not stat.S_ISDIR(info.st_mode))
            or (not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1))):
        raise ValueError(tr("恢复资料路径无效：{path}", path=path))
    return path


class SnapshotFence:
    """Protect the current session revision against older queued writers."""

    def __init__(self):
        self.lock = RLock()
        self.session_id = uuid4().hex
        self.revision = 0
        self.retired = False
        self.source_path = None

    def advance(self):
        with self.lock:
            self.revision += 1


class RecoveryStore:
    def __init__(self, backend_root: Path | str | ProjectBackend):
        backend = backend_root if isinstance(backend_root, ProjectBackend) else ProjectBackend(backend_root)
        modules = backend._verified_imports(("project", "storage"))
        self.root = modules["storage"].persistent_path(modules["storage"].settings_home() / "recovery")
        self._save = modules["project"].save_project
        self._alive = modules["storage"].alive

    @contextmanager
    def _locked(self):
        _plain(self.root, directory=True).mkdir(exist_ok=True)
        _plain(self.root, directory=True)
        path = _plain(self.root / ".snapshots.lock")
        with path.open("a+b") as lock:
            opened = os.fstat(lock.fileno())
            current = _plain(path).stat()
            if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
                raise ValueError(tr("恢复资料锁文件已变化，请重试。"))
            end = time.monotonic() + 10
            while True:
                lock.seek(0)
                try:
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or time.monotonic() >= end:
                        raise ValueError(tr("恢复资料暂时无法锁定，请重试。")) from error
                    time.sleep(.05)
            yield

    def _slots(self):
        for index in range(3):
            # Legacy JSON-project slots can coexist with the package recovery ring.
            path = self.root / f"snapshot-slot-mcproj-{index}.json"
            try:
                record = json.loads(_plain(path).read_text(encoding="utf-8"))
                self._validate(record)
            except FileNotFoundError:
                yield path, None, ""
            except (OSError, ValueError, TypeError) as error:
                yield path, None, str(error)
            else:
                yield path, record, ""

    @staticmethod
    def _validate(record):
        if (not isinstance(record, dict) or type(record.get("version")) is not int
                or record["version"] != _VERSION or record.get("scope") != _SCOPE):
            raise ValueError(tr("恢复资料版本或类型不受支持。"))
        doc = record.get("document")
        if (not isinstance(doc, dict) or type(doc.get("schema_version")) is not int or doc["schema_version"] != 1
                or not isinstance(doc.get("sources"), list)):
            raise ValueError(tr("恢复资料中的工程格式不受支持。"))
        if (not all(isinstance(record.get(key), str) and _ID.fullmatch(record[key]) for key in ("id", "session_id"))
                or type(record.get("revision")) is not int or record["revision"] < 1
                or type(record.get("pid")) is not int or record["pid"] <= 0
                or type(record.get("retired")) is not bool
                or not isinstance(record.get("source_path"), str) or not Path(record["source_path"]).is_absolute()
                or Path(record["source_path"]).suffix.lower() != ".mcproj"
                or not isinstance(record.get("updated_at"), str) or not isinstance(record.get("baseline"), list)
                or len(record["baseline"]) != 5 or any(type(value) is not int for value in record["baseline"][:4])
                or not isinstance(record["baseline"][4], str) or not _ORIGIN_DIGEST.fullmatch(record["baseline"][4])):
            raise ValueError(tr("恢复资料记录损坏。"))
        if record.get("checksum") != _checksum({key: value for key, value in record.items() if key != "checksum"}):
            raise ValueError(tr("恢复资料校验失败。"))

    def _write_slot(self, path, record):
        data = {key: value for key, value in record.items() if key != "checksum"}
        value = {**data, "checksum": _checksum(data)}
        self._save(_plain(path), value)
        return value

    def _payload(self, row):
        return _plain(self.root / f"snapshot-{row['id']}.mcproj")

    def _remove_payload(self, row):
        try:
            self._payload(row).unlink(missing_ok=True)
        except OSError:
            pass  # The slot is already committed. A locked payload is harmless.

    def write(self, snapshot):
        fence = snapshot.get("_fence")
        if not isinstance(fence, SnapshotFence):
            raise ValueError(tr("恢复快照必须由当前工程会话捕获。"))
        with fence.lock:
            if fence.retired or (snapshot["session_id"], snapshot["revision"]) != (fence.session_id, fence.revision):
                return None
            source = Path(snapshot["source_path"])
            if str(source) != fence.source_path:
                raise ValueError(tr("恢复资料原工程位置无效。"))
            if project_signature(source) != snapshot["baseline"]:
                raise ValueError(tr("原工程已变化，保留上次有效恢复资料。"))
            with self._locked():
                slots = list(self._slots())
                candidates = [(path, row) for path, row, error in slots if not error]
                own = [(path, row) for path, row in candidates if row is not None
                       and row["session_id"] == fence.session_id and row["source_path"] == str(source)]
                if own:
                    path, last = own[0]
                    if last["retired"] or last["revision"] >= snapshot["revision"]:
                        return None
                else:
                    if not candidates:
                        raise ValueError(tr("三个恢复槽均无法验证，现有文件已保留。"))
                    path, last = min(candidates, key=lambda entry: (
                        0 if entry[1] is None else 1 if entry[1]["retired"] else 2,
                        entry[1]["updated_at"] if entry[1] else "", str(entry[0]),
                    ))
                row = {key: copy.deepcopy(snapshot[key]) for key in
                       ("source_path", "session_id", "revision", "baseline")}
                row.update(id=uuid4().hex, scope=_SCOPE, version=_VERSION, pid=os.getpid(), retired=False,
                           owner_created=_process_created(os.getpid()),
                           updated_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"))
                # Slot metadata points to an immutable package. Publishing it last
                # keeps the previous recovery point usable if packing fails.
                payload = self._payload(row)
                try:
                    write_package(payload, snapshot["document"], snapshot["_files_dir"])
                    row["document"] = read_document(payload)
                    row["checksum"] = _checksum(row)
                    self._validate(row)
                    if project_signature(source) != snapshot["baseline"]:
                        raise ValueError(tr("原工程已变化，保留上次有效恢复资料。"))
                    saved = self._write_slot(path, row)
                except BaseException:
                    self._remove_payload(row)
                    raise
                if last:
                    self._remove_payload(last)
                return self._metadata(saved, False, tr("已记录未保存工程快照。"))

    def _metadata(self, row, can_restore, message):
        source = Path(row["source_path"])
        name = row["document"].get("name")
        return dict(id=row["id"], source_path=str(source), name=name if isinstance(name, str) and name else source.stem,
                    updated_at=row["updated_at"], can_restore=can_restore, message=message)

    def _describe(self, row):
        source = Path(row["source_path"])
        issues = _missing_sources(row["document"], source.parent)
        if not self._payload(row).is_file():
            issues = tr("恢复工程包缺失。")
        try:
            unchanged = project_signature(source) == row["baseline"]
        except OSError:
            unchanged = False
        message = (issues or (tr("原工程已变化或已移走，可恢复为独立副本。") if not unchanged else tr("可恢复为独立副本。")))
        return self._metadata(row, not issues, message)

    def _owner(self, row):
        """Return running only with identity evidence; surface indeterminate lock state."""
        pid = row["pid"]
        if not self._alive(pid):
            return "available"
        old = row.get("owner_created")
        now = _process_created(pid)
        if type(old) is int and now is not None:
            return "running" if old == now else "available"
        source = Path(row["source_path"])
        if not source.parent.is_dir():
            return "unknown"
        try:
            lock = ProjectLock(source)
        except ProjectInUseError:
            return "unknown"
        except OSError:
            return "unknown"
        lock.close()
        return "available"

    @staticmethod
    def _already_saved(row):
        try:
            path = Path(row["source_path"])
            written = row.get("save_signature")
            return written is not None and project_signature(path) == written
        except (OSError, ValueError):
            return False

    @staticmethod
    def _already_restored(row):
        intent = row.get("restore_intent")
        if not isinstance(intent, dict) or not isinstance(intent.get("path"), str):
            return False
        path = Path(intent["path"])
        if not path.is_absolute():
            return False
        try:
            return project_signature(_plain(path)) == intent.get("signature")
        except (OSError, ValueError):
            return False

    def list_snapshots(self):
        rows = []
        with self._locked():
            for path, row, error in self._slots():
                if error:
                    rows.append(dict(id="", source_path="", name=path.name, updated_at="", can_restore=False,
                                     message=tr("{v0}：{error}", v0=path.name, error=error)))
                elif row and not row["retired"]:
                    owner = self._owner(row)
                    if owner == "running" or self._already_saved(row) or self._already_restored(row):
                        continue
                    if owner == "unknown":
                        rows.append(self._metadata(row, False, tr("无法确认原工程会话已退出，请关闭原工程后重试。")))
                    else:
                        rows.append(self._describe(row))
        return sorted(rows, key=lambda row: row["updated_at"], reverse=True)

    def _get(self, snapshot_id):
        if not isinstance(snapshot_id, str) or not _ID.fullmatch(snapshot_id):
            raise ValueError(tr("恢复资料编号无效。"))
        for path, row, _ in self._slots():
            if row and row["id"] == snapshot_id:
                status = self._describe(row)
                if (row["retired"] or self._owner(row) != "available" or self._already_saved(row)
                        or self._already_restored(row)):
                    raise ValueError(tr("恢复资料已使用或原工程仍在运行。"))
                if not status["can_restore"]:
                    raise ValueError(status["message"])
                return path, row
        raise ValueError(tr("恢复资料已轮换或损坏，请刷新后重试。"))

    def get(self, snapshot_id):
        with self._locked():
            return self._get(snapshot_id)[1]

    def retire(self, retirement):
        if retirement is None:
            return
        fence = retirement["_fence"]
        if (not isinstance(fence, SnapshotFence) or fence.session_id != retirement["session_id"]
                or fence.source_path != retirement["source_path"]):
            raise ValueError(tr("会话快照失效记录无效。"))
        with fence.lock:
            if self.root.exists() or self.root.is_symlink():
                with self._locked():
                    self._retire_epoch(fence)
            fence.retired = True

    def _retire_epoch(self, fence):
        for path, row, _ in self._slots():
            if (row and not row["retired"] and row["session_id"] == fence.session_id
                    and row["source_path"] == fence.source_path):
                self._write_slot(path, {**row, "retired": True})
                self._remove_payload(row)

    @contextmanager
    def saving(self, fence):
        # An intent is durable before replacement. A crash immediately after
        # replacement is distinguishable from a failed save by the new contents.
        with fence.lock:
            if self.root.exists() or self.root.is_symlink():
                with self._locked():
                    intents = []
                    def publish_intent(staged):
                        for path, row, _ in self._slots():
                            if (row and not row["retired"] and row["session_id"] == fence.session_id
                                    and row["source_path"] == fence.source_path):
                                intents.append(self._write_slot(path, {
                                    **row, "save_signature": project_signature(staged),
                                }))

                    yield publish_intent
                    fence.retired = True
                    try:
                        self._retire_epoch(fence)
                    except (OSError, ValueError):
                        # The project has already been published. Only tolerate
                        # finalization failure when every durable intent proves
                        # that exact file was saved; never hide a publish error.
                        if not intents or not all(
                            project_signature(Path(row["source_path"])) == row["save_signature"]
                            for row in intents
                        ):
                            raise
            else:
                yield lambda staged: None
                fence.retired = True

    @contextmanager
    def restore(self, snapshot, destination, files_dir):
        with self._locked():
            path, current = self._get(snapshot["id"])
            if current != snapshot:
                raise ValueError(tr("选中的恢复资料已变化，请刷新后重试。"))
            payload = self._payload(current)
            if read_document(payload) != current["document"]:
                raise ValueError(tr("恢复工程包与快照记录不一致。"))
            document = read_package(payload, files_dir)
            intent = None

            def before_publish(staged):
                nonlocal intent
                intent = self._write_slot(path, {**current, "restore_intent": {
                    "path": str(destination), "signature": project_signature(staged),
                }})

            yield document, before_publish
            try:
                self._write_slot(path, {**intent, "retired": True})
                self._remove_payload(current)
            except (OSError, ValueError):
                # The durable intent identifies the newly published file even
                # if updating the slot after publication fails.
                if not self._already_restored(intent):
                    raise


def _absolute(value, base):
    if not isinstance(value, str) or not value:
        raise ValueError(tr("快照中的素材或依赖路径无效。"))
    return str((base / value).resolve())


def _missing_sources(document, base):
    try:
        reference = document.get("reference")
        model = document.get("reference_astrometry")
        generated = isinstance(model, dict) and model.get("kind") in ("native_panorama_v1", "relative_panorama_target_v1")
        if reference and not generated and not reference.startswith("files/") and not Path(_absolute(reference, base)).is_file():
            return tr("原始参考图缺失，无法恢复：{v0}", v0=_absolute(reference, base))
        for source in document["sources"]:
            paths = (source["path"], source.get("original_path"))
            for path in (value for value in paths if value is not None):
                if not path.startswith("files/") and not Path(_absolute(path, base)).is_file():
                    return tr("原始素材缺失，无法恢复：{v0}", v0=_absolute(path, base))
    except (AttributeError, KeyError, TypeError, OSError, ValueError) as error:
        return tr("恢复资料中的素材路径不可用：{error}", error=error)
    return ""


def _paths(record, keys, base):
    if isinstance(record, dict):
        for key in keys:
            if record.get(key):
                record[key] = _absolute(record[key], base)


def _model_paths(record, base):
    _paths(record, ("origin",), base)


def _signed_path(signature, base):
    if isinstance(signature, list) and len(signature) == 3 and isinstance(signature[0], str) and signature[0]:
        signature[0] = _absolute(signature[0], base)


def _model_signatures(record, base):
    if not isinstance(record, dict):
        return
    _signed_path(record.get("image_signature"), base)
    for field in ("region_input", "sky_region"):
        if isinstance(record.get(field), dict):
            _signed_path(record[field].get("source_signature"), base)


def resolve_input_paths(document, base):
    """Anchor external input references before a project can move to another folder."""
    original = copy.deepcopy(document)
    _paths(original, ("reference",), base)
    _model_paths(original.get("reference_astrometry"), base)
    _model_signatures(original.get("reference_astrometry"), base)
    for source in original.get("sources", []):
        _paths(source, ("path", "original_path"), base)
        _model_paths(source.get("astrometry"), base)
        _model_signatures(source.get("astrometry"), base)
        _signed_path(source.get("manual_selection_signature"), base)
        if isinstance(source.get("calibration_sky_region"), dict):
            _signed_path(source["calibration_sky_region"].get("source_signature"), base)
        if isinstance(source.get("calibration"), dict):
            _signed_path(source["calibration"].get("anchor_signature"), base)
        if isinstance(source.get("binding"), list) and len(source["binding"]) == 3:
            for evidence in source["binding"][1:]:
                _signed_path(evidence, base)
        _paths(source.get("last_export"), ("path", "output"), base)
    metadata = original.get(_METADATA)
    review = metadata.get("meteor_review") if isinstance(metadata, dict) else None
    if isinstance(review, dict):
        frames = review.get("frames", {})
        if isinstance(frames, dict):
            for frame in frames.values():
                if not isinstance(frame, dict):
                    continue
                _model_paths(frame.get("astrometry"), base)
                _model_signatures(frame.get("astrometry"), base)
    return original
