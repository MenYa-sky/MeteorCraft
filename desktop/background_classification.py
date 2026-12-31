"""Independent automatic classification. The worker never owns the open document."""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import time

from processing import Job, fresh, verify, write_json

FIELDS = ("classification_suggestion", "content_role", "role_confirmed_by", "sky_edge_exclusion_required")


def foreground_reading(host):
    """A slow read can outlast the short user-input debounce interval."""
    canvas = getattr(host, "canvas", None)
    return any(loader.loading for loader in getattr(canvas, "loaders", {}).values())


def eligible(row):
    return (row["role"] in ("meteor", "pano") and row["enabled"] and not row.get("offline")
            and row.get("content_role") == "unclassified"
            and row.get("role_confirmed_by") != "user" and not row.get("classification_suggestion"))


def matches(row, source):
    return (row is not None and eligible(row)
            and all(row.get(k) == source.get(k) for k in ("role", "id", "stamp", "path", "astrometry", *FIELDS)))


def merge_result(row, source, result, doc):
    """Never replay worker state over a user's document or ignore changed inputs."""
    if not matches(row, source):
        return False
    if result["id"] != row["id"] or result["stamp"] != row["stamp"]:
        raise ValueError("分类结果与原片不匹配")
    try:
        verify(row)
    except (OSError, ValueError):
        return False
    from material_classification import role_state, invalidate
    previous = role_state(row)
    fields = result["fields"]
    if fields.get("content_role", "unclassified") not in ("sky", "mixed", "unclassified"):
        raise ValueError("分类结果无效")
    row.update({k: fields[k] for k in FIELDS if k in fields})
    row.pop("classification_pending", None)
    invalidate(doc, row, previous)
    return True


def shared_key(row):
    return tuple(row["stamp"]), json.dumps(row.get("astrometry"), sort_keys=True)


def timeline(host):
    return (host.doc, *getattr(host, "undo_stack", ()), *getattr(host, "redo_stack", ()))


def propagate(host, source, result):
    # A completed analysis belongs to the matching exposure, not an edit.
    # Re-check each snapshot; never change a manual decision or another file.
    for doc in timeline(host):
        for row in doc["photos"]:
            if not eligible(row) or shared_key(row) != shared_key(source):
                continue
            equivalent = dict(source, role=row["role"], id=row["id"])
            if matches(row, equivalent):
                merge_result(row, equivalent, dict(result, id=row["id"]), doc)


class Classifier:
    def __init__(self, host):
        from PyQt6.QtCore import QTimer
        self.host = host
        self.timer = QTimer(host)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self.tick)
        self.queue = deque()
        self.pending = {}
        self.job = None
        self.running = None
        self.retired = []
        self.idle_after = 0
        self.next_hint = 0
        self.failed = set()
        self.status = ""
        self.failure = ""

    def resume(self):
        self.enqueue([r['id'] for r in self.host.doc['photos']
                      if r.get('classification_pending') and not matches(r, self.pending.get(r['id'], {}))])

    def enqueue(self, ids):
        if not ids:
            return
        ids = set(ids)
        for row in self.host.doc["photos"]:
            if row["id"] in ids and eligible(row):
                source = deepcopy(row)
                self.failed.discard(tuple(row["stamp"]))
                self.pending[row["id"]] = source
                self.queue.append(source)
        if self.pending:
            self.idle_after = time.monotonic() + .24
            self.failure = ""
            self.timer.start()
            self.update_status()

    def label(self, row):
        source = self.pending.get(row["id"])
        if source and matches(row, source):
            return "分类中" if source is self.running else "待分类"
        return ""

    def update_status(self):
        total = len(self.batch) if self.job else 0
        if self.job or self.queue:
            self.status = f"{self.done if self.job else 0}/{total+len(self.queue)}"
        if self.running:
            self.status += " · " + Path(self.running["path"]).name
        self.host.sync_status()

    def yield_to_user(self):
        self.idle_after = time.monotonic() + .35

    def record(self, state):
        import task_center
        task_center.record(self.host, self.job, state, status=self.status)

    def cancel(self, *, closing=False):
        if self.job:
            try:
                self.job.cancel()
            except OSError:
                # No result from this job can be applied after detaching.
                pass
            self.record("已取消")
            self.retired.append(self.job)
        self.job = self.running = None
        if not closing:
            for doc in timeline(self.host):
                for row in doc["photos"]:
                    if row["id"] in self.pending:
                        row.pop("classification_pending", None)
        self.pending.clear()
        self.queue.clear()
        self.status = ""
        self.failure = ""
        if closing:
            self.failed.clear()
            self.timer.stop()
        else:
            self.repaint(final=True)

    def repaint(self, final=False):
        self.update_status()
        import real_source
        real_source.sync_classification(self.host, final)

    def launch(self):
        rows = {r["id"]: r for r in self.host.doc["photos"]}
        self.batch = []
        seen = set()
        while self.queue:
            source = self.queue.popleft()
            uid = source["id"]
            if self.pending.get(uid) is not source:
                continue
            if matches(rows.get(uid), source):
                key = shared_key(source)
                if key in seen:
                    self.pending.pop(uid)
                    continue
                seen.add(key)
                self.batch.append(source)
            else:
                self.pending.pop(uid)
        if not self.batch:
            self.repaint(final=True)
            return
        self.done = self.errors = 0
        self.retry_after = None
        self.next_hint = 0
        doc = fresh()
        doc["photos"] = self.batch
        self.job = Job("intake_classify", doc, automatic=True)
        self.job.started = time.time()
        self.running = self.batch[0]
        self.update_status()
        self.record("运行中")
        self.repaint()

    def tick(self):
        from PyQt6.QtWidgets import QApplication
        import task_center
        self.retired[:] = [j for j in self.retired if j.process.poll() is None]
        if not self.queue and not self.job:
            if not self.retired:
                self.timer.stop()
            return
        h = self.host
        busy = h.task or h.saving or h.sky_worker.job or task_center.live_job(h) or (QApplication.activeModalWidget() and not getattr(h, "_task_center", False))
        if busy or foreground_reading(h) or time.monotonic() < self.idle_after:
            if self.job and time.monotonic() >= self.next_hint:
                self.next_hint = time.monotonic() + .18
                try:
                    write_json(self.job.folder / "yield.json", time.time() + .4)
                except OSError:
                    pass
            return
        try:
            if not self.job:
                if not self.retired:
                    self.launch()
                return
            try:
                self.collect()
                self.retry_after = None
            except PermissionError:
                # File sharing can briefly deny a just-published JSON on Windows.
                # Retry on the next tick, never sleep in the Qt event loop.
                if self.retry_after is None:
                    self.retry_after = time.monotonic() + 2.
                elif time.monotonic() >= self.retry_after:
                    raise
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            self.failure = str(exc)
            self.status = self.failure
            if self.job:
                self.record("失败")
                if self.job.process.poll() is None:
                    try:self.job.cancel()
                    except OSError:pass
                    self.retired.append(self.job)
            for source in self.batch:
                if self.pending.get(source["id"]) is source:
                    self.pending.pop(source["id"])
                    self.failed.add(tuple(source["stamp"]))
            self.job = self.running = None
            self.repaint(final=True)

    def collect(self):
        job = self.job
        result = job.finish()
        changed = False
        while self.done < len(self.batch):
            path = job.folder / f"photo-{self.done}.json"
            try:
                data = json.loads(path.read_bytes())
            except PermissionError:
                if changed:
                    self.repaint()
                raise
            except FileNotFoundError:
                if result is None:
                    break
                raise ValueError("缺少单张分类结果")
            source = self.batch[self.done]
            uid = source["id"]
            if self.pending.get(uid) is source:
                self.pending.pop(uid)
                row = next((r for r in self.host.doc["photos"] if r["id"] == uid), None)
                if merge_result(row, source, data, self.host.doc):
                    propagate(self.host, source, data)
                    hint = row.get("classification_suggestion") or {}
                    self.errors += int(bool(hint.get("error") or hint.get("model_error")))
            self.done += 1
            self.running = self.batch[self.done] if self.done < len(self.batch) else None
            changed = True
        if changed:
            self.repaint()
        if result is not None:
            self.status = f"{self.done}/{len(self.batch)}"
            if self.errors:
                self.status += f" · {self.errors} 张分类失败"
            self.record("失败" if self.errors else "完成")
            self.job = self.running = None
            self.repaint(final=True)
