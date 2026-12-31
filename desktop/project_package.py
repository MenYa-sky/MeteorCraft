"""Portable Lab projects and process-owned writer locks."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import BadZipFile, ZIP_STORED, ZipFile
import zipfile

FORMAT = 'meteorcraft-lab-project'
MANIFEST = dict(format=FORMAT, format_version=1, app_version='1.4.0')
LIMIT = 32_000_000
MAX_ENTRIES = 20_000
MEMBER = re.compile(r'assets/[0-9]{6}(?:\.[a-z0-9]{1,9})?')
DIGEST = re.compile(r'[0-9a-f]{64}')
ISSUE = '工程引用或配套文件无效'


def _json(value):
    result = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
    if len(result) > LIMIT:
        raise ValueError('工程清单超出大小限制')
    return result


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('工程包含重复字段')
        result[key] = value
    return result


def _read(archive, name):
    info = archive.getinfo(name)
    if info.file_size > LIMIT or info.compress_type != ZIP_STORED:
        raise ValueError('工程清单超出支持范围')
    return json.loads(archive.read(info), object_pairs_hook=_unique)


def _plain(path):
    for part in (*reversed(path.parents), path):
        attrs = part.lstat()
        if stat.S_ISLNK(attrs.st_mode) or getattr(attrs, 'st_file_attributes', 0) & 0x400:
            raise ValueError('工程配套文件不能通过链接或目录联接')
    if not stat.S_ISREG(attrs.st_mode):
        raise ValueError(ISSUE)
    return attrs


@contextmanager
def _open(path):
    _plain(path)
    try:
        with path.open('rb') as stream:
            directory = zipfile._EndRecData(stream)
            if (not directory or directory[zipfile._ECD_ENTRIES_TOTAL] > MAX_ENTRIES
                    or directory[zipfile._ECD_SIZE] > LIMIT):
                raise ValueError('无效的工程包目录')
            with ZipFile(stream) as archive:
                yield archive
    except (BadZipFile, UnicodeError, KeyError, RecursionError) as exc:
        raise ValueError('无效的 .mcproj 工程包') from exc


def is_portable_project(path):
    with _open(Path(path).absolute()) as archive:
        manifest = _read(archive, 'manifest.json')
        if not isinstance(manifest, dict):
            raise ValueError('无效的工程清单')
        return manifest.get('format') == FORMAT


def map_references(value, paths, stamps):
    """Keep exact references and captured stamps synchronized throughout state."""
    if isinstance(value, dict):
        return {paths.get(k, k): map_references(v, paths, stamps) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if (len(value) == 3 and isinstance(value[0], str)
                and all(type(n) is int for n in value[1:])):
            result = stamps.get(tuple(value))
            return list(result) if result is not None else list(value)
        return [map_references(child, paths, stamps) for child in value]
    return paths.get(value, value) if isinstance(value, str) else value


def _reference_strings(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _reference_strings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _reference_strings(child)
    elif isinstance(value, str):
        yield value


def _copy(source, target):
    digest = sha256()
    while block := source.read(1024 * 1024):
        target.write(block)
        digest.update(block)
    return digest.hexdigest()


def _sources(document, runs):
    found = {}
    offline={row['path'] for row in document['photos'] if row.get('offline')}
    base=document.get('base') or {}
    if base.get('origin')=='external' and base.get('offline'):
        offline.add(base['path'])
    explicit={row['path'] for row in (document.get('ha_mask'),(document.get('base') or {}).get('astrometry'),
                                    ((document.get('ha') or {}).get('settings') or {}).get('mask')) if row}
    for value in _reference_strings(document):
        try:
            path = Path(value)
            if (not path.is_absolute() or value in offline
                    or (value not in explicit and not path.is_relative_to(runs))):
                continue
        except ValueError:
            continue
        if value not in explicit and not path.resolve().is_relative_to(runs):
            raise ValueError(ISSUE)
        info = _plain(path)
        if value in found:
            continue
        suffix = path.suffix.lower()
        if not re.fullmatch(r'\.[a-z0-9]{1,9}', suffix):
            suffix = ''
        name = f'assets/{len(found):06d}{suffix}'
        found[value] = (path, info, name)
    return found


CONFLICT = '工程在磁盘上已更改或移走，当前编辑已保留，请另存为新工程'


def signature(path):
    """Bind the path, the opened file identity and the actual contents."""
    def key(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

    before = key(_plain(path))
    digest = sha256()
    with path.open('rb') as stream:
        if key(os.fstat(stream.fileno())) != before:
            raise ValueError(CONFLICT)
        while block := stream.read(1 << 20):
            digest.update(block)
        if key(os.fstat(stream.fileno())) != before:
            raise ValueError(CONFLICT)
    if key(_plain(path)) != before:
        raise ValueError(CONFLICT)
    return before, digest.digest()


def publish_copy(source,target):
    """Transfer a compatible archive to a chosen volume without clobbering a file."""
    if target.suffix.lower()!='.mcproj' or target.exists():
        raise ValueError('兼容副本必须使用新文件名')
    before=signature(source)
    with ProjectLock(target) as lock:
        temp=target.with_name('.'+uuid4().hex+'.part')
        try:
            with source.open('rb') as src,temp.open('xb') as dst:
                copied=_copy(src,dst)
                dst.flush()
                os.fsync(dst.fileno())
            if copied!=before[1].hex() or signature(temp)[1]!=before[1]:
                raise ValueError('兼容副本校验失败')
            lock.check(target)
            if os.name=='nt':temp.rename(target)
            else:os.link(temp,target)
        finally:
            temp.unlink(missing_ok=True)


def write(path, document, runs, *, replace=False, guard=None):
    if replace and guard is None:raise ValueError(CONFLICT)
    if guard is not None:
        guard.check(path)
    attachments = _sources(document, runs)
    if len(attachments) + 2 > MAX_ENTRIES:
        raise ValueError('工程包含过多配套文件')
    paths = {old: name for old, (_, _, name) in attachments.items()}
    stamps = {(old, info.st_size, info.st_mtime_ns): [name, info.st_size, info.st_mtime_ns]
              for old, (_, info, name) in attachments.items()}
    from project_geometry import rebind_state
    data = rebind_state(document, paths, stamps)
    available = shutil.disk_usage(path.parent).free
    if sum(info.st_size for _, info, _ in attachments.values()) + 2 * LIMIT > available:
        raise ValueError('空间不足，原工程已保留')
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix='.mc-lab-', suffix='.tmp', delete=False) as pending:
            temp = Path(pending.name)
            with ZipFile(pending, 'w', compression=ZIP_STORED, allowZip64=True) as archive:
                manifest = dict(MANIFEST, assets={})
                for file, info, name in attachments.values():
                    with file.open('rb') as source, archive.open(name, 'w', force_zip64=True) as target:
                        digest = _copy(source, target)
                    current = _plain(file)
                    if (info.st_size, info.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
                        raise ValueError('保存期间工程配套文件已变化')
                    manifest['assets'][name] = dict(size=info.st_size, mtime_ns=info.st_mtime_ns, sha256=digest)
                archive.writestr('manifest.json', _json(manifest))
                archive.writestr('project.json', _json(data))
            pending.flush()
            os.fsync(pending.fileno())
        if guard is not None:
            published = signature(temp)
            if getattr(guard,'before_publish',None):
                guard.before_publish(path,published)
            guard.check(path)
        if replace:
            temp.replace(path)
        else:
            # A single name is published only after all entries and the directory are durable.
            if os.name=='nt':
                temp.rename(path)
            else:
                os.link(temp, path)
        if guard is not None:
            guard.baseline = published
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def restore(path, runs, finish):
    folder = runs / uuid4().hex
    try:
        with _open(path) as archive:
            manifest = _read(archive, 'manifest.json')
            if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in MANIFEST.items()):
                raise ValueError('不支持的 1.4 工程包版本')
            assets = manifest.get('assets')
            if not isinstance(assets, dict) or len(assets) + 2 > MAX_ENTRIES:
                raise ValueError(ISSUE)
            entries = archive.infolist()
            names = {row.filename for row in entries}
            if len(names) != len(entries) or names != set(assets) | {'manifest.json', 'project.json'}:
                raise ValueError('工程配套目录不完整或出现重名')
            observed = _read(archive, 'project.json')
            if not isinstance(observed, dict):
                raise ValueError('工程文档无效')
            references = set(_reference_strings(observed))
            for ref in references:
                if Path(ref).is_absolute() and Path(ref).is_relative_to(runs):
                    raise ValueError('工程不能直接引用其他本机任务的附件')
            if not set(assets) <= references or any(MEMBER.fullmatch(ref) and ref not in assets for ref in references):
                raise ValueError('工程包包含未引用的配套文件')
            for name, row in assets.items():
                info = archive.getinfo(name)
                mode = stat.S_IFMT(info.external_attr >> 16)
                if (not MEMBER.fullmatch(name) or not isinstance(row, dict)
                        or info.compress_type != ZIP_STORED or info.flag_bits & 1
                        or mode not in (0, stat.S_IFREG) or info.external_attr & 0x400
                        or type(row.get('size')) is not int or row['size'] != info.file_size
                        or type(row.get('mtime_ns')) is not int or not 0 <= row['mtime_ns'] < 10**19
                        or not isinstance(row.get('sha256'), str) or not DIGEST.fullmatch(row['sha256'])):
                    raise ValueError(ISSUE)
            paths, stamps = {}, {}
            if assets:
                folder.mkdir(parents=True)
                if sum(row['size'] for row in assets.values()) > shutil.disk_usage(folder).free:
                    raise ValueError('空间不足，无法打开工程配套文件')
            for name, row in assets.items():
                destination = folder / Path(name).name
                with archive.open(name) as source, destination.open('xb') as target:
                    if _copy(source, target) != row['sha256']:
                        raise ValueError('工程配套文件校验失败')
                os.utime(destination, ns=(row['mtime_ns'], row['mtime_ns']))
                info = destination.stat()
                paths[name] = str(destination)
                stamps[(name, row['size'], row['mtime_ns'])] = [str(destination), info.st_size, info.st_mtime_ns]
        from project_geometry import rebind_state
        return finish(rebind_state(observed,paths,stamps))
    except Exception:
        if folder.exists():
            shutil.rmtree(folder)
        raise


class ProjectLock:
    """One cooperating session for each saved project. The OS releases it on exit."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        token = sha256(os.path.normcase(self.path.name).encode('utf-8')).hexdigest()
        lock = self.path.with_name(f'.meteorcraft-lab-{token}.lock')
        self._fd = None
        self.baseline = None
        try:
            if os.name == 'nt':
                flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY
                self._fd = os.open(lock, flags, 0o600)
            else:
                import fcntl
                self._fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.path.suffix.lower() == '.mcproj' and os.path.lexists(self.path):
                self.baseline = signature(self.path)
        except (OSError, ValueError) as exc:
            self.close()
            if isinstance(exc, (FileExistsError, BlockingIOError)) or (
                    isinstance(exc, PermissionError) and os.path.lexists(lock)):
                raise ValueError('工程正在另一个窗口中编辑') from exc
            raise

    def check(self, path):
        if self._fd is None or self.path != path:
            raise ValueError(CONFLICT)
        try:
            current = signature(path) if os.path.lexists(path) else None
        except (OSError, ValueError) as exc:
            raise ValueError(CONFLICT) from exc
        if current != self.baseline:
            raise ValueError(CONFLICT)

    def close(self):
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
