"""Prepare a review-only matte for the adopted base without owning the workbench."""
import time
from pathlib import Path

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

import task_center
from processing import Job, STORE, adopted_doc, classification_block, selected, stamp, verify, validate_sky


def binding(doc, check=False):
    base = doc.get("base")
    if not base:
        return None
    if check:
        verify(base)
    key = (base["origin"], tuple(base["stamp"]), base["width"], base["height"])
    if base["origin"] != "pano":
        return key
    pano = adopted_doc(doc)["pano"]
    if not pano:
        return None
    rows = selected(doc, "pano")
    if pano["sources"] != [p["id"] for p in rows]:
        return None
    geometry = pano.get("geometry_stamp") or stamp(pano["geometry"])
    if check:
        verify(pano)
        if stamp(pano["geometry"]) != geometry:
            raise ValueError("全景几何文件已变化，请重新拼接")
        for row in rows:
            verify(row)
    return key + (tuple(pano["stamp"]), tuple(geometry), tuple(pano["native"]),
                  tuple((p["id"], tuple(p["stamp"])) for p in rows))


def diagnostics(doc, result):
    # Votes, manual landings, projections and new detections belong to the editor.
    # Only transfer derived warnings for trajectories that still match the worker.
    rows = {r["id"]: r for r in selected(result, "meteor")}
    fields = ("sky_fraction", "sky_warning", "local_status", "warning")
    for row in selected(doc, "meteor"):
        old = rows.get(row["id"])
        if (not old or classification_block(old) or classification_block(row)
                or any(row.get(k) != old.get(k) for k in ("stamp","alignment","expansion"))):
            continue
        candidates = {c["id"]: c for c in old["candidates"]}
        for current in row["candidates"]:
            other = candidates.get(current["id"])
            if not other or any(current.get(k) != other.get(k) for k in ("polygon","landing")):
                continue
            dst, src = current.get("projection", {}), other.get("projection", {})
            if any(dst.get(k) != src.get(k) for k in dst.keys() | src.keys() if k not in fields):
                continue
            for k in fields:
                if k in src:
                    dst[k] = src[k]
                else:
                    dst.pop(k, None)
            if "validity" in other:
                current["validity"] = other["validity"]
            else:
                current.pop("validity", None)


class SkyPreparation:
    def __init__(self, host):
        self.host = host
        self.job = self.target = None
        self.status = ""
        self.timer = QTimer(host)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.tick)

    def start(self, *, explicit=False):
        h = self.host
        doc = h.doc
        if h.closing or h.task or not doc["base"] or doc["sky"] or doc["merge"]:
            return
        if not explicit and not h.preferences["auto_sky"]:
            return
        try:
            target = binding(doc)
            if not target or (self.job and self.target == target):
                return
            if self.job:
                self.cancel()
            if not explicit and h.auto_sky_stamp == target:
                return
            job = Job("sky_auto", doc, automatic=True)
        except (OSError, RuntimeError, ValueError) as error:
            self.status = str(error)
            h.tasks.setToolTip(self.status)
            return
        self.job, self.target = job, target
        h.auto_sky_stamp = target
        job.started = time.time()
        self.status = "正在后台生成天空遮罩"
        task_center.record(h, job, "运行中", status=self.status)
        self.timer.start()
        self.update_ui()

    def update_ui(self):
        h = self.host
        if not h.closing:
            h.sync_status()
            if h.page in (3, 4) and not h.canvas.file_path and not h.tool:
                h.refresh()

    def finish(self, state, status, quiet=False):
        self.timer.stop()
        job, self.job = self.job, None
        self.status = status
        task_center.record(self.host, job, state, status=status)
        if not quiet:
            self.update_ui()

    def cancel(self, *, quiet=False):
        if not self.job:
            return
        try:
            self.job.cancel()
        except OSError:
            pass  # Detach even when a busy worker cannot yet see its cancel file.
        self.finish("已取消", "已取消", quiet)

    def tick(self):
        h, job = self.host, self.job
        if not job:
            return
        try:
            if h.closing or h.doc["sky"] or h.doc["merge"] or binding(h.doc) != self.target:
                self.cancel()
                return
            self.status = job.progress()
            if job.process.poll() is None:
                return
            # A foreground job or save owns an earlier snapshot. Merge only when
            # it has finished, and never replace the active document or its undo stack.
            if (h.task or h.saving or QApplication.mouseButtons() or
                    (QApplication.activeModalWidget() and not getattr(h, "_task_center", False))):
                return
            result = job.finish()
            sky = result["sky"]
            folder = (STORE / "runs" / job.id).resolve()
            parts = [sky, sky["tiff"], *(sky[k] for k in ("terrain","cloud","review_flags") if sky.get(k))]
            if (binding(h.doc, check=True) != self.target or binding(result) != self.target
                    or sky["confirmed"] or any(Path(item["path"]).resolve().parent != folder for item in parts)):
                raise ValueError("天空遮罩与当前底图不匹配")
            validate_sky(h.doc["base"], sky)
            diagnostics(h.doc, result)
            from copy import deepcopy
            for previous in (*getattr(h, "undo_stack", ()), *getattr(h, "redo_stack", ())):
                if previous.get("sky") or previous.get("merge"):
                    continue
                try:
                    if binding(previous) != self.target:
                        continue
                except (KeyError, OSError, ValueError):
                    continue
                previous["sky"] = deepcopy(sky)
                previous["export_check"] = None
                diagnostics(previous, result)
            h.doc["sky"] = sky
            h.doc["export_check"] = None
            self.finish("完成", "天空遮罩已生成，待复核")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
            if self.job is job:
                self.finish("失败", str(error))
            else:
                raise
