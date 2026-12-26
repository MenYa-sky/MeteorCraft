"""Render into private same-volume staging. It is published by the project session."""

from meteor_align.i18n import tr
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteor_align import final_export
from meteor_align.export_progress import ExportProgress
from meteor_align.export_checkpoint import checkpoint, export_task_directory, validate_export_job
from meteor_align.local_checkpoint import plain_checkpoint_path
from meteor_align.meteor_coverage import inspect_canvas
from meteor_align.astrometry import bound_model
from meteor_align.project import save_project, signature
from meteor_align.render_resources import available_memory
from meteor_align.storage import cache_task, persistent_path, task_data_path, task_root


def report(done, total, message):
    print("@@FLOW " + json.dumps(dict(done=done, total=total, message=message)), flush=True)


def _check_resources(size, staging, owner, total):
    pixels = size[0] * size[1]
    memory = pixels * 80 + 1024 ** 3
    available = available_memory()
    if available is not None and available < memory:
        raise ValueError(tr("正式大图保守预估需 {v0:.1f} GB 可用内存。", v0=memory / 1024 ** 3))
    required = pixels * 24 + 16 * 1024 ** 2
    checkpoint_bytes = pixels * 8 * min(4, (total + 4) // 5 + 1) + 16 * 1024 ** 2
    if staging.stat().st_dev == owner.stat().st_dev:
        required += checkpoint_bytes
    elif shutil.disk_usage(owner).free < checkpoint_bytes:
        raise ValueError(tr("工程盘空间不足，无法继续保存正式输出检查点。"))
    if shutil.disk_usage(staging).free < required:
        raise ValueError(tr("目标盘空间不足，无法写入正式输出。"))


def _identity(path):
    info = path.stat()
    return [info.st_dev, info.st_ino]


def _inputs(job):
    project = job["project"]
    target = bound_model(project["reference_astrometry"], project["reference"])
    coverage = inspect_canvas(project, target)
    clipped = [[row["id"], row["selection"]] for row in coverage["rows"] if row["status"] == "clipped"]
    if coverage["blocked"] or clipped != job["clipped_selections"]:
        raise ValueError(tr("流星范围与已确认的部分裁切选区不一致。"))
    return [item["id"] for item in project["sources"]]


@cache_task()
def run(job, owner):
    validate_export_job(job)
    staging = plain_checkpoint_path(persistent_path(Path(job["staging"])))
    if (staging.parent != Path(job["parent"]) or not staging.name.startswith(".meteorcraft-incomplete-")
            or not staging.is_dir() or _identity(staging) != job["staging_identity"]
            or _identity(staging.parent) != job["parent_identity"]):
        raise ValueError(tr("正式导出暂存目录已变化。"))
    dependencies = job["dependencies"]
    if not dependencies or any(signature(item[0]) != item for item in dependencies):
        raise ValueError(tr("正式导出的输入已变化，请重新检查。"))
    size = job["size"]
    source_ids = _inputs(job)
    slot = job.get("recovery")
    marker = checkpoint(owner, job, source_ids, slot=slot)
    try:
        _check_resources(size, staging, owner, len(source_ids))
        ready = staging / "ready"
        ready.mkdir()
        with TemporaryDirectory(prefix="work-", dir=staging) as work:
            result = final_export.export_final(job["project"], work, job["background"], ExportProgress(report),
                                               checkpoint=marker, force_alpha=True,
                                               external_reference=job["external_reference"],
                                               meteor_layer_only=job["meteor_layer_only"])
            approved = {identifier for identifier, _ in job["clipped_selections"]}
            if result["size"] != size or not result["sources"] or any(
                source["alpha_pixels"] <= 0 or (source["canvas_status"] != "inside"
                                                and (source["canvas_status"] != "clipped" or source["id"] not in approved))
                for source in result["sources"]
            ):
                raise ValueError(tr("有流星选区未生成有效范围内像素，无法发布正式输出。"))
            files = [ready / Path(path).name for path in result["files"]]
            for path, destination in zip(result["files"], files):
                Path(path).rename(destination)
        if slot and marker.restored_index != slot["index"]:
            raise ValueError(tr("未从验证的检查点继续，无法发布正式输出。"))
        if any(signature(item[0]) != item for item in dependencies):
            raise ValueError(tr("正式导出过程中输入已变化，未发布成品。"))
        return dict(files=[signature(path) for path in files], restored_index=marker.restored_index)
    finally:
        marker.close()


if __name__ == "__main__":
    owner = plain_checkpoint_path(task_data_path(Path(sys.argv[2])))
    owner = export_task_directory(owner.parent, owner.name)
    entry = plain_checkpoint_path(Path(sys.argv[1]))
    if entry.name != "export-request.json" or (
        entry.parent != owner and (
            entry.parent.parent != owner or not re.fullmatch(r"resume-[0-9a-f]{32}", entry.parent.name)
        )
    ):
        raise ValueError(tr("正式导出请求超出当前任务目录。"))
    payload = entry.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sys.argv[3]:
        raise ValueError(tr("正式导出请求在任务启动前已变化。"))
    job = json.loads(payload)
    if task_root() / "outputs" != owner.parent:
        raise ValueError(tr("正式导出目录与工程不一致。"))
    result_path = plain_checkpoint_path(entry.parent / "job.json")
    try:
        save_project(result_path, dict(status="staged", **run(job, owner)))
    except Exception as error:
        save_project(result_path, dict(status="failed", error=str(error)))
        raise
