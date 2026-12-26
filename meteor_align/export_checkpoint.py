"""Resumable external-base meteor delivery and publication records."""
from .i18n import tr
import json
import os
import re
from pathlib import Path

from .local_checkpoint import LocalCheckpoint, ROOT, file_hash, plain_checkpoint_path
from .project import save_project, signature


class TileCheckpoint:
    """Publish a durable tile before advancing the resumable manifest."""

    def __init__(self, marker, tile_ids):
        self.marker = marker
        self.ids = tile_ids
        restored = marker.read()
        self.rows = restored[0]["checks"] if restored else []

    def _path(self, index):
        return plain_checkpoint_path(self.marker.array_folder / f"tile-{index}.npy")

    def read_tile(self, index, tile_id):
        import numpy as np
        if self.ids[index] != tile_id:
            raise ValueError(tr("渲染块顺序与任务不一致。"))
        if index >= len(self.rows):
            return None
        row = self.rows[index]
        path = self._path(index)
        if row["id"] != tile_id or file_hash(path) != row["sha256"]:
            raise ValueError(tr("已保存的渲染块损坏，请重新开始此导出。"))
        return np.load(path, allow_pickle=False)

    def save_tile(self, index, tile_id, rgba):
        import numpy as np
        if index != len(self.rows) or self.ids[index] != tile_id or rgba.dtype != np.uint16:
            raise ValueError(tr("正式分块记录与渲染任务不一致。"))
        pending = plain_checkpoint_path(self.marker.array_folder / "tile.pending")
        with pending.open("wb") as stream:
            np.save(stream, rgba, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        path = self._path(index)
        pending.replace(path)
        self.rows.append(dict(id=tile_id, sha256=file_hash(path)))
        self.marker.write(index + 1, self.rows, None, {})


def export_task_directory(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"export_run-[0-9a-f]{32}", name):
        raise ValueError(tr("正式导出任务目录无效。"))
    directory = plain_checkpoint_path(Path(root) / name)
    if not directory.is_dir():
        raise ValueError(tr("缺少原正式导出任务目录。"))
    return directory


def validate_export_job(job):
    if job.get("route") != "B":
        raise ValueError(tr("无法识别导出方式。"))
    if job.get("external_reference") is not True:
        raise ValueError(tr("请选择外部 TIFF 作为共同底图。"))


def export_binding(job):
    validate_export_job(job)
    # Packaged tasks carry their source settings so extracted paths and file
    # signatures can be rebound before the full comparison on resume.
    inputs = ("request_inputs",) if "request_inputs" in job else ("project_path", "request_digest")
    return {key: job[key] for key in (
        *inputs, "route", "project", "size", "background",
        "dependencies", "parent", "parent_identity", "clipped_selections", "external_reference", "meteor_layer_only",
    )}


_FORMAL_NAMES = {"01_全景底图.tif", "02_流星合并透明层.tif", "03_完整合成图.tif"}
_LAYER_NAMES = {"流星合并层_天球校准.tif", "流星合并层_天球校准_mask.tif"}


def _identity(path):
    info = path.stat()
    return [info.st_dev, info.st_ino]


def _matches(directory, identity, files):
    return (directory.is_dir() and _identity(directory) == identity
            and {path.name for path in directory.iterdir()} == set(files)
            and all(signature(plain_checkpoint_path(directory / name))[1:] == expected
                    for name, expected in files.items()))


def _publication_paths(job, intent):
    validate_export_job(job)
    parent = plain_checkpoint_path(Path(job["parent"]))
    stage_name, target_name = intent["stage"], intent["target"]
    names = _LAYER_NAMES if job["meteor_layer_only"] else _FORMAL_NAMES
    if (_identity(parent) != job["parent_identity"]
            or not re.fullmatch(r"\.meteorcraft-incomplete-[a-z0-9_]{8}", stage_name)
            or not re.fullmatch(r"MeteorCraft_\d{8}_\d{6}_" + re.escape(stage_name[-8:]), target_name)
            or set(intent["files"]) != names):
        raise ValueError(tr("正式发布意图与任务输出位置或文件清单不一致。"))
    return plain_checkpoint_path(parent / stage_name / "ready"), plain_checkpoint_path(parent / target_name)


def record_publication(owner, job, ready, target, files):
    intent = dict(version=1, stage=ready.parent.name, target=target.name, ready_identity=_identity(ready),
                  files={item["filename"]: item["signature"][1:] for item in files})
    if _publication_paths(job, intent) != (ready, target):
        raise ValueError(tr("正式发布路径不一致。"))
    path = plain_checkpoint_path(owner / "publication-intent.json")
    save_project(path, intent)
    return signature(path)


def _check_publication(owner, job):
    if plain_checkpoint_path(owner / "published.json").exists():
        raise ValueError(tr("此正式导出任务已发布成品。"))
    path = plain_checkpoint_path(owner / "publication-intent.json")
    if not path.exists():
        return
    try:
        intent = json.loads(path.read_text(encoding="utf-8"))
        if intent["version"] != 1:
            raise ValueError(tr("无法识别正式发布意图。"))
        ready, target = _publication_paths(job, intent)
        identity, files = intent["ready_identity"], intent["files"]
        if target.exists():
            published = _matches(target, identity, files)
        elif _matches(ready, identity, files):
            # The atomic rename had not happened. Keep the old staging intact.
            return
        else:
            published = False
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(tr("无法确认上次正式发布状态，请检查原输出位置。")) from error
    if published:
        raise ValueError(tr("此任务已发布成品：{target}", target=target))
    raise ValueError(tr("无法确认上次正式发布状态，请检查原输出位置。"))


def checkpoint(owner, job, source_ids=(), *, slot=None, existing=False):
    binding = export_binding(job)
    if not binding["dependencies"] or any(signature(row[0]) != row for row in binding["dependencies"]):
        raise ValueError(tr("正式导出输入已变化，请重新检查。"))
    source = plain_checkpoint_path(owner / "export-request.json")
    prior = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(prior, dict) or prior.get("recovery") or export_binding(prior) != binding:
        raise ValueError(tr("正式导出路线、目录或输入已变化，请核对原设置。"))
    settings = dict(kind="export_run_v1", binding=binding,
                    worker=file_hash(ROOT / "scripts/meteorcraft_export_job.py"))
    marker = LocalCheckpoint(owner / "checkpoints", source, settings,
                             [source, *(row[0] for row in binding["dependencies"])],
                             strict_resume=existing or slot is not None)
    try:
        _check_publication(owner, job)
        if slot:
            marker.expect_resume(source_ids, slot)
            marker.validate(source_ids=source_ids, expected=slot)
        return marker
    except BaseException:
        marker.close()
        raise


def inspect_checkpoint(owner, job, source_ids):
    # A missing or invalid slot stays unavailable. Reading it under the lock
    # prevents an inspector from accepting a concurrently rotated slot.
    marker = checkpoint(owner, job, existing=True)
    try:
        row, _ = marker.validate(source_ids=source_ids)
        return dict(index=row["index"], total=len(source_ids), sha256=row["sha256"])
    finally:
        marker.close()
