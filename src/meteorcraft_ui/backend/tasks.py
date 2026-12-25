"""Resolve constrained task-history records to a verified recovery or restart."""

from meteor_align.i18n import tr
import hashlib
import json
import re
from pathlib import Path

from .preparation import _contained_path, _json, _plain_path

_OUTPUT = re.compile(r"export_run-[a-f0-9]{32}")
RECOVERY_KINDS = frozenset(("export_run",))
_RECOVERABLE = ("cancelled", "failed", "unconfirmed")


def resume_request(request, record):
    kind = request.get("kind")
    if kind not in RECOVERY_KINDS or record.get("kind") != kind or record.get("state") not in _RECOVERABLE:
        raise ValueError(tr("此任务类型或状态没有可恢复记录。"))
    output = Path(record.get("output") or "")
    if (output.parent != request["files_dir"] / "outputs" or not output.name.startswith(kind + "-")
            or not _OUTPUT.fullmatch(output.name)):
        raise ValueError(tr("缺少当前工程对应的任务目录。"))
    return {**request, "recovery_output": output.name}


def inspect_recovery(backend, request, record, *, export=None, export_inputs=None, cancelled=lambda: False):
    try:
        request = resume_request(request, record)
        slot = export.inspect_recovery(request, cancelled, inputs=export_inputs)
        return dict(can_resume=True, index=slot["index"], total=slot["total"],
                    message=tr("已验证计算检查点 {v0}/{v1}，可以继续。", v0=slot['index'], v1=slot['total']))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        return dict(can_resume=False, index=None, total=None, message=str(error))
