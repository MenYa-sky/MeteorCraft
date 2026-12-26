"""Expose the verified backend's runtime settings and confirmed cleanup."""

from meteor_align.i18n import tr
from pathlib import Path

from .. import __version__
from .project import ProjectBackend


class SettingsBackend:
    def __init__(self, backend_root: Path | str):
        backend = ProjectBackend(backend_root)
        modules = backend._verified_imports(("storage", "performance"))
        self.storage = modules["storage"]
        self.performance = modules["performance"]

    def _describe(self, value):
        return {**{key: value[key] for key in self.storage.EDITABLE_SETTINGS},
                "cache_dir": value["cache_dir"], "logs_dir": value["logs_dir"],
                "settings_dir": str(self.storage.settings_home()),
                "cache_limit_bytes": self.storage.PROJECT_CACHE_LIMIT,
                "cache_limit_mib": self.storage.DEFAULT_CACHE_MB,
                "effective_workers": self.performance.workers(), "busy": self.storage.is_busy()}

    def load(self):
        return self._describe(self.storage.config())

    def save(self, patch):
        if not isinstance(patch, dict) or set(patch) - self.storage.EDITABLE_SETTINGS:
            raise ValueError(tr("无法识别或修改该设置。"))
        return self._describe(self.storage.save_config(patch))

    def diagnostic_log(self, destination):
        if Path(destination).resolve().is_relative_to(self.storage.logs_dir()):
            raise ValueError(tr("请选择软件日志目录之外的保存位置。"))
        body = self.storage.recent_software_log()
        return (
            tr("MeteorCraft {__version__} 软件诊断日志\n仅含近期软件运行记录，不包含工程文件或照片。错误信息可能含本地路径，请在分享前检查。\n\n", __version__=__version__)
            + (body or tr("暂无可导出的软件运行记录。\n"))
        )

    def _validate_kind(self, kind):
        if kind not in self.storage.CACHE_FOLDERS:
            raise ValueError(tr("无法识别存储类型。"))

    def usage(self, kind):
        self._validate_kind(kind)
        return self.storage.storage_usage(kind)

    def plan_cleanup(self, kind):
        self._validate_kind(kind)
        root, entries = self.storage.plan_manual_cleanup(kind)
        items = [{"path": str(path), "bytes": identity[0], "_identity": identity}
                 for path, identity in sorted(entries.items())]
        return dict(kind=kind, path=str(root), items=items, bytes=sum(item["bytes"] for item in items), busy=False)

    def apply_cleanup(self, plan):
        kind = plan["kind"]
        self._validate_kind(kind)
        root = Path(plan["path"])
        entries = {Path(item["path"]): tuple(item["_identity"]) for item in plan["items"]}
        count, removed, usage = self.storage.apply_manual_cleanup(kind, root, entries)
        return dict(kind=kind, path=str(root), removed_count=count, removed_bytes=removed, usage=usage)
