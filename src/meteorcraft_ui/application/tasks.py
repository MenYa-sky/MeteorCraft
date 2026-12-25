"""Persistent, typed records for tasks started by the current project."""

from meteor_align.i18n import tr
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4

from ..backend.preparation import _contained_path, _json, _plain_path
from ..backend.tasks import RECOVERY_KINDS

KINDS = frozenset(("stitch_export", "stitch_preview", "import", "classify", "solve", "settings", "meteor_detect", "meteor_adopt",
                   "meteor_preview", "export_inspect", "export_preview", "export_run"))
TERMINAL = frozenset(("completed", "cancelled", "failed", "stale", "blocked"))
_ID = re.compile(r"[a-f0-9]{32}")
_OUTPUT = re.compile(r"(?:" + "|".join(sorted(KINDS)) + r")-[a-f0-9]{32}")
_HISTORY_LIMIT = 200


def _now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class TaskStore:
    def __init__(self, files_dir, on_write=None):
        self.files = _plain_path(Path(files_dir))
        self.on_write = on_write
        self.folder = self.files / "task-history"
        self._active = {}
        self._last_write = {}

    def _directory(self, create=False):
        for path in (self.files, self.folder):
            _plain_path(path)
            if create:
                path.mkdir(exist_ok=True)
            _plain_path(path)
        return self.folder

    def _file(self, task_id):
        if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
            raise ValueError(tr("任务编号无效。"))
        return _plain_path(self._directory() / (task_id + ".json"))

    def _write(self, row):
        self._directory(create=True)
        path = self._file(row["id"])
        pending = path.with_suffix(f".{uuid4().hex}.tmp")
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(row, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
        if self.on_write:
            self.on_write(self.files)

    def begin(self, kind, *, resumed_from=None):
        if kind not in KINDS:
            raise ValueError(tr("任务类型无效。"))
        if resumed_from is not None and (kind not in RECOVERY_KINDS or not isinstance(resumed_from, str) or not _ID.fullmatch(resumed_from)):
            raise ValueError(tr("恢复来源无效。"))
        task_id = uuid4().hex
        timestamp = _now()
        row = dict(version=1, id=task_id, kind=kind, state="running", started_at=timestamp,
                   updated_at=timestamp, done=0, total=0, phase=tr("准备"), message=tr("正在准备任务。"), output="",
                   resumed_from=resumed_from)
        self._write(row)
        self._active[task_id] = row
        self._last_write[task_id] = monotonic()
        return task_id

    def progress(self, task_id, done, total, message, *, stopping=False):
        row = self._active.get(task_id)
        if row is None:
            return
        if type(done) is int and type(total) is int and 0 <= done <= total and (total or not row["total"]):
            row.update(done=done, total=total)
        phase = str(message).strip()
        row.update(message=phase[-4096:], updated_at=_now())
        if phase and not stopping:
            row["phase"] = phase[:240]
        if monotonic() - self._last_write[task_id] >= 1:
            self._write(row)
            self._last_write[task_id] = monotonic()

    def launched(self, task_id, launch):
        row = self._active.get(task_id)
        if row and launch.get("output"):
            row["output"] = self._normal_output(launch["output"], row["kind"])
            self._write(row)

    def finish(self, task_id, result):
        row = self._active.pop(task_id, None)
        self._last_write.pop(task_id, None)
        if row is None:
            return
        requested = result.get("state")
        state = requested if requested in TERMINAL else "failed"
        output = result.get("output") or row["output"]
        row.update(state=state, message=str(result.get("message") or tr("任务结束。"))[-4096:], updated_at=_now())
        if output:
            row["output"] = self._normal_output(output, row["kind"])
        if state == "completed":
            total = row["total"] or 1
            row.update(done=total, total=total)
            if row["kind"] == "preview" and "first_preview_seconds" in result:
                row["first_preview_seconds"] = result["first_preview_seconds"]
        if type(result.get("restored_index")) is int and result["restored_index"] > 0:
            row["restored_index"] = result["restored_index"]
        self._write(row)

    def _normal_output(self, value, kind):
        path = Path(value)
        root = _plain_path(self.files / "outputs")
        try:
            if not _OUTPUT.fullmatch(path.name) or not path.name.startswith(kind + "-"):
                return ""
            if path.is_absolute() and path.parent != root:
                return ""
            if not path.is_absolute() and path != Path(path.name):
                return ""
            return _contained_path(root, path.name, directory=True).name
        except (OSError, ValueError):
            return ""

    def get(self, task_id):
        row = self._active.get(task_id) or _json(self._file(task_id))
        if not all((row.get("version") == 1, row.get("id") == task_id, row.get("kind") in KINDS,
                    row.get("state") in TERMINAL | {"running"}, isinstance(row.get("message"), str),
                    isinstance(row.get("started_at"), str), isinstance(row.get("updated_at"), str),
                    type(row.get("done")) is int, type(row.get("total")) is int)):
            raise ValueError(tr("任务记录无效。"))
        row = dict(row)
        row["phase"] = row["phase"][:240] if isinstance(row.get("phase"), str) else ""
        name = self._normal_output(row.get("output") or "", row["kind"])
        row["output"] = str(self.files / "outputs" / name) if name else ""
        if row["state"] == "running" and task_id not in self._active:
            row["state"] = "unconfirmed"
            row["message"] = tr("上次运行状态未确认。")
        return row

    def records(self):
        rows, candidates = [], []
        for path in self._directory().glob("*.json"):
            if _ID.fullmatch(path.stem):
                try:
                    candidates.append((path.lstat().st_mtime_ns, path.stem))
                except OSError:
                    continue
        for _, task_id in sorted(candidates, reverse=True)[:_HISTORY_LIMIT]:
            try:
                rows.append(self.get(task_id))
            except (OSError, ValueError, TypeError):
                continue
        return sorted(rows, key=lambda row: (row["started_at"], row["id"]), reverse=True)
