"""Single-file desktop projects. Only workspace assets travel with the document."""

from meteor_align.i18n import tr
import json
import os
import re
import shutil
import stat
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from .. import __version__
from .ha import remap_bindings as remap_ha_bindings
from .package_checkpoint import CheckpointKeys


_MANIFEST = {"format": "meteorcraft-project", "format_version": 1, "app_version": __version__}
_LEGACY = tr("当前版本使用专属 .mcproj 工程文件，不再支持旧版 .json 工程。")
_HISTORY = re.compile(r"[0-9a-f]{32}\.json")
_OUTPUT = re.compile(r"[a-z_]+-[0-9a-f]{32}")
_TEXT_FIELDS = {"message", "phase", "reason", "error", "user_note"}


def package_path(path):
    path = Path(path)
    return path if path.suffix.lower() == ".mcproj" else path.with_name(path.name + ".mcproj")


def require_package_path(path):
    path = Path(path)
    if path.suffix.lower() != ".mcproj":
        raise ValueError(_LEGACY)
    return path


def _parts(name):
    """Validate ZIP names with Windows and POSIX extraction rules on every OS."""
    parts = name.split("/")
    for part in parts:
        if (not part or part in (".", "..") or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                or any(c in '<>:"\\|?*' or ord(c) < 32 for c in part)):
            raise ValueError(tr("工程包包含无效路径：{name}", name=name))
    return parts


def _asset_parts(name):
    parts = _parts(name)
    if parts[0] != "files":
        raise ValueError(tr("工程包包含未知路径：{name}", name=name))
    return parts[1:]


def _register_path(paths, name, directory):
    """Require consistent spelling and types for implicit parent directories as well."""
    parts = name.split("/")
    for length in range(1, len(parts) + 1):
        parent = "/".join(parts[:length])
        entry = parent, directory or length < len(parts)
        if paths.setdefault(parent.casefold(), entry) != entry:
            raise ValueError(tr("工程包路径冲突：{name}", name=name))


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")


def _map(value, path_value):
    """Apply the same path mapping to references and nested backend signatures."""
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            name = path_value(key, None) if isinstance(key, str) else key
            # Diagnostic text and user notes can quote a missing file verbatim.
            result[name] = child if key in _TEXT_FIELDS and isinstance(child, str) else _map(child, path_value)
        return result
    if isinstance(value, (list, tuple)):
        if len(value) == 3 and isinstance(value[0], str) and all(type(n) is int for n in value[1:]):
            return path_value(value[0], value[1:])
        return [_map(child, path_value) for child in value]
    return path_value(value, None) if isinstance(value, str) else value


def _plain(path):
    if path.resolve() != path or getattr(path.lstat(), "st_file_attributes", 0) & 0x400:
        raise ValueError(tr("工程配套资料不能使用链接：{path}", path=path))
    return path


def _map_document(document, path_value):
    rebound = _map(document, path_value)
    remap_ha_bindings(document, rebound, path_value)
    return rebound


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class _WorkspaceAssets:
    def __init__(self, root):
        self.root = _plain(root)
        self.members = {}
        self.checkpoints = CheckpointKeys(root)

    def gather(self, path):
        # Output manifests and recipes can refer to adjacent files by basename.
        # The job directory is their smallest self-contained unit.
        parts = path.relative_to(self.root).parts
        if len(parts) >= 2 and parts[0] == "outputs":
            self._walk(self.root.joinpath(*parts[:2]))
        else:
            self._walk(path)

    def _walk(self, path):
        if path in self.members:
            return
        info = _plain(path).stat()
        self.members[path] = info
        if stat.S_ISDIR(info.st_mode):
            for child in path.iterdir():
                self._walk(child)
        elif not stat.S_ISREG(info.st_mode):
            raise ValueError(tr("工程配套资料类型无效：{path}", path=path))

    def portable(self, value, stamp):
        # Most strings are metadata. In particular, avoid treating large base64
        # masks as filesystem paths.
        if value == "files/" and stamp is None:
            return value
        if value.startswith(("files/", "files\\")):
            path = self.root.joinpath(*_asset_parts(value))
        elif value.startswith(("/", "\\")) or value[1:2] == ":":
            path = Path(value)
        else:
            return value if stamp is None else [value, *stamp]
        if not path.is_relative_to(self.root):
            return value if stamp is None else [value, *stamp]
        relative = path.relative_to(self.root)
        if not relative.parts and stamp is None:
            return "files/"
        name = "files/" + relative.as_posix()
        _asset_parts(name)
        self.gather(path)
        if stamp is None:
            return name
        info = self.members[path]
        stamp = stamp if list(stamp) == [info.st_size, info.st_mtime_ns] else [-1, -1]
        return [name, *stamp]

    def write(self, archive, document):
        history = self.root / "task-history"
        if history.exists():
            for record in _plain(history).glob("*.json"):
                if _HISTORY.fullmatch(record.name):
                    self.gather(record)
        archive.writestr("project.json", _json_bytes(_map_document(document, self.portable)))
        visited = set()
        archive_paths = {}
        while pending := self.members.keys() - visited:
            for path in sorted(pending, key=lambda p: (self.members[p].st_mtime_ns, p)):
                self._write_member(archive, path, archive_paths)
                visited.add(path)

    def _write_member(self, archive, path, archive_paths):
        name = "files/" + path.relative_to(self.root).as_posix()
        _asset_parts(name)
        expected = self.members[path]
        _register_path(archive_paths, name, stat.S_ISDIR(expected.st_mode))
        if stat.S_ISDIR(expected.st_mode):
            archive.writestr(name + "/", b"")
            return
        with _plain(path).open("rb") as source:
            if _identity(os.fstat(source.fileno())) != _identity(expected):
                raise ValueError(tr("保存期间工程配套资料发生变化：{path}", path=path))
            with archive.open(name, "w", force_zip64=True) as output:
                if path.suffix.lower() == ".json":
                    raw = source.read()
                    try:
                        data = json.loads(raw)
                    except (UnicodeError, ValueError):
                        pass  # Interrupted tasks may leave incomplete diagnostic output.
                    else:
                        if path.parent == self.root / "task-history" and isinstance(data, dict):
                            job = data.get("output")
                            if isinstance(job, str) and _OUTPUT.fullmatch(job):
                                folder = self.root / "outputs" / job
                                if folder.exists():
                                    self.gather(folder)
                        rebound = _map_document(data, self.portable)
                        rebound = self.checkpoints.remap(path, data, rebound, lambda binding: _map(binding, self.portable))
                        if rebound != data:
                            raw = _json_bytes(rebound)
                    output.write(raw)
                else:
                    shutil.copyfileobj(source, output, 1024 * 1024)
        if _identity(_plain(path).stat()) != _identity(expected):
            raise ValueError(tr("保存期间工程配套资料发生变化：{path}", path=path))


@contextmanager
def stage_package(path, document, files_dir):
    """Yield a complete, fsynced package in the destination's directory."""
    path = Path(path)
    stream = NamedTemporaryFile(dir=path.parent, prefix=".meteorcraft-save-", suffix=".mcproj", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
                archive.writestr("manifest.json", _json_bytes(_MANIFEST))
                _WorkspaceAssets(Path(files_dir).absolute()).write(archive, document)
            stream.flush()
            os.fsync(stream.fileno())
        yield temp
    finally:
        temp.unlink(missing_ok=True)


def write_package(path, document, files_dir):
    """Publish a staged ZIP_STORED package in one atomic replacement."""
    path = package_path(path)
    with stage_package(path, document, files_dir) as temp:
        os.replace(temp, path)


@contextmanager
def _open_package(path):
    try:
        with ZipFile(require_package_path(path)) as archive:
            names = set()
            archive_paths = {}
            for info in archive.infolist():
                name = info.filename.removesuffix("/")
                if (info.orig_filename != info.filename or info.compress_type != ZIP_STORED or info.flag_bits & 1
                        or stat.S_ISLNK(info.external_attr >> 16)):
                    raise ValueError(tr("工程包包含不受支持的条目。"))
                if name in ("manifest.json", "project.json"):
                    if info.is_dir():
                        raise ValueError(tr("工程包清单或文档类型无效。"))
                else:
                    _asset_parts(name)
                    if name == "files" and not info.is_dir():
                        raise ValueError(tr("工程包 files 目录无效。"))
                key = name.casefold()
                if key in names:
                    raise ValueError(tr("工程包含重复路径：{name}", name=name))
                names.add(key)
                _register_path(archive_paths, name, info.is_dir())
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            if (not isinstance(manifest, dict) or manifest.get("format") != _MANIFEST["format"]
                    or type(manifest.get("format_version")) is not int or manifest["format_version"] != 1
                    or not isinstance(manifest.get("app_version"), str) or not manifest["app_version"].strip()):
                raise ValueError(tr("无法识别 .mcproj 工程包类型或版本。"))
            project = json.loads(archive.read("project.json").decode("utf-8"))
            if not isinstance(project, dict):
                raise ValueError(tr("工程包内 project.json 顶层须为 JSON 对象。"))
            yield archive, project
    except (BadZipFile, KeyError, UnicodeError, json.JSONDecodeError, EOFError) as error:
        raise ValueError(tr("无效的 .mcproj 工程包：{error}", error=error)) from error


def read_document(path):
    """Read the portable document and verify the archive layout without extracting assets."""
    with _open_package(path) as (_, document):
        return document


def read_package(path, files_dir):
    """Extract into a fresh workspace and bind the project to these copies."""
    root = Path(files_dir).absolute()
    root.mkdir(parents=True, exist_ok=True)
    if any(_plain(root).iterdir()):
        raise ValueError(tr("读取工程包需要空的工作目录。"))
    with _open_package(path) as (archive, document):
        json_assets = set()
        checkpoints = CheckpointKeys(root)
        for info in archive.infolist():
            if info.filename in ("manifest.json", "project.json"):
                continue
            target = root.joinpath(*_asset_parts(info.filename.removesuffix("/")))
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                if target.suffix.lower() == ".json":
                    json_assets.add(target)

        rewriting = set()

        def local(value, stamp):
            if value == "files/" and stamp is None:
                return str(root)
            if not value.startswith(("files/", "files\\")):
                return value if stamp is None else [value, *stamp]
            target = root.joinpath(*_asset_parts(value))
            if not target.exists():
                raise ValueError(tr("工程包缺少配套资料：{value}", value=value))
            if stamp is None:
                return str(target)
            if list(stamp) == [-1, -1]:
                return [str(target), -1, -1]
            rewrite_json(target)
            info = target.stat()
            return [str(target), info.st_size, info.st_mtime_ns]

        def rewrite_json(target):
            # Signed JSON reports need their final size and mtime before other
            # documents can record their signatures.
            if target not in json_assets:
                return
            if target in rewriting:
                raise ValueError(tr("工程配套 JSON 存在循环签名。"))
            rewriting.add(target)
            try:
                data = json.loads(target.read_bytes())
            except (UnicodeError, ValueError):
                pass
            else:
                rebound = _map_document(data, local)
                rebound = checkpoints.remap(target, data, rebound, lambda binding: _map(binding, local))
                if rebound != data:
                    target.write_bytes(_json_bytes(rebound))
            rewriting.remove(target)
            json_assets.remove(target)

        for asset in sorted(json_assets):
            rewrite_json(asset)
        return _map_document(document, local)
