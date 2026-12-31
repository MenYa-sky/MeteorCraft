"""Task history is local to one project, including before the first save."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import task_center as tasks
from project_package import signature


class ProjectHistory(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        scope = patch.object(tasks, "RECORDS", self.root / "tasks")
        scope.start()
        self.addCleanup(scope.stop)
        self.host = SimpleNamespace(task_scope=tasks.project_scope(), last_save=None,
                                    project_name=lambda: "未命名工程", status="启动")

    def start(self, t=1):
        job = SimpleNamespace(id=uuid.uuid4().hex, kind="scan", started=t)
        tasks.record(self.host, job, "运行中")
        return job

    def test_filter_before_limit_and_ignore_unowned(self):
        old = self.host.task_scope
        job = self.start()
        self.host.task_scope = tasks.project_scope()
        for t in range(2, 85):
            self.start(t)
        tasks.record(self.host, job, "完成")
        legacy = dict(tasks.recent()[0], id=uuid.uuid4().hex)
        legacy.pop("scope")
        tasks.write_json(tasks.RECORDS / (legacy["id"] + ".json"), legacy)
        (tasks.RECORDS / "invalid.json").write_text("[]")
        rows = tasks.recent(old)
        self.assertEqual([(r["id"], r["state"]) for r in rows], [(job.id, "完成")])
        self.assertEqual(len(tasks.recent(self.host.task_scope)), 80)
        self.assertFalse(tasks.recent(tasks.project_scope()))

    def test_save_copy_and_replaced_project(self):
        a, b = (self.root / name / "同名.mcproj" for name in ("A", "B"))
        original = self.host.task_scope
        self.start()
        for path in (a, a, b):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(uuid.uuid4().bytes)
            guard = SimpleNamespace(baseline=signature(path))
            self.assertFalse(tasks.saved(self.host, path, guard))
            self.host.last_save = path
            self.assertEqual(tasks.project_scope(path, guard), self.host.task_scope)
        self.assertNotEqual(original, self.host.task_scope)
        self.assertFalse(tasks.recent(self.host.task_scope))
        identity = lambda: tasks.project_scope(a, SimpleNamespace(baseline=signature(a)))
        self.assertEqual(identity(), original)
        a.write_bytes(b"replacement")
        self.assertNotEqual(identity(), original)
