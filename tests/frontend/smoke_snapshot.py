"""Windows native recovery smoke, including an actual ungraceful worker exit."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from meteorcraft_ui.qt_runtime import prepare_qt
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtTest import QTest

from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.recovery import RecoveryStore
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.ui.dialogs import UnsavedChangesDialog
from meteorcraft_ui.ui.recovery import RecoveryDialog
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from tests.frontend.qt_smoke import smoke_window


def init(backend_root):
    prepare_qt()
    app = QtWidgets.QApplication([])
    apply_theme(app)
    window = MainWindow()
    session = ProjectSession(backend_root)
    controller = ProjectController(session, window)
    window.show()
    return app, window, session, controller


def wait(app, condition):
    until = time.monotonic() + 10
    while not condition() and time.monotonic() < until:
        app.processEvents()
        QTest.qWait(10)
    assert condition(), "等待快照流程超时"


def crashed(backend_root, directory, name):
    app, window, session, controller = init(backend_root)
    session.create(name, directory)
    controller._refresh()
    controller.recovery._timer.setInterval(40)
    window._nav_buttons["panorama"].click()
    wait(app, lambda: controller.recovery._recorded_revision == session.recovery_revision)
    os._exit(23)


def main():
    command = argparse.ArgumentParser()
    command.add_argument("--backend-root", type=Path, required=True)
    command.add_argument("--cache-root", type=Path, required=True)
    command.add_argument("--source", type=Path)
    command.add_argument("--crash-name")
    args = command.parse_args()
    if args.crash_name:
        crashed(args.backend_root, args.source, args.crash_name)
        return

    work = Path(tempfile.mkdtemp(dir=args.cache_root))
    source = work / "source"
    source.mkdir()
    os.environ["METEOR_CONFIG_HOME"] = str(work / "runtime")
    os.environ["METEOR_CACHE_ROOT"] = str(work / "cache")
    for index in range(4):
        result = subprocess.run([
            sys.executable, "-B", __file__, "--backend-root", str(args.backend_root),
            "--cache-root", str(args.cache_root), "--source", str(source),
            "--crash-name", f"异常退出-{index}",
        ], timeout=20, check=False)
        assert result.returncode == 23, result

    app, window, session, controller = init(args.backend_root)
    with smoke_window(controller):
        store = RecoveryStore(args.backend_root)
        initial = store.list_snapshots()
        assert len(initial) == 3 and all(row["can_restore"] for row in initial)
        assert all(Path(row["source_path"]).stem != "异常退出-0" for row in initial)
        assert len(list((work / "runtime" / "recovery").glob("snapshot-slot-*.json"))) == 3
        recorded = initial[0]["id"]
        original = Path(initial[0]["source_path"])
        preserved = original.read_bytes()
        destination = work / "恢复的新工程.mcproj"

        for accept in (False, True):
            observed = []
            timer = QtCore.QTimer()
            timer.setInterval(15)

            def select():
                dialog = app.activeModalWidget()
                if isinstance(dialog, RecoveryDialog):
                    timer.stop()
                    observed.append(dialog.selection.get("id"))
                    for width, height in ((720, 550), (1280, 800)):
                        window.resize(width, height)
                        app.processEvents()
                        if not dialog.grab().save(str(args.cache_root / f"recovery-{width}.png")):
                            observed.append("截图失败")
                    if accept:
                        QTest.mouseClick(dialog.restore, QtCore.Qt.MouseButton.LeftButton)
                    else:
                        dialog.reject()

            timer.timeout.connect(select)
            timer.start()
            with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(destination), "")):
                controller.choose_project()
                wait(app, lambda: not controller.recovery.running and bool(observed))
            timer.stop()
            assert observed == [recorded], observed
            assert destination.exists() is accept
        assert original.read_bytes() == preserved
        assert session.path == destination and session.last_page == "panorama"
        assert len(store.list_snapshots()) == 2

        # Real saves and explicit abandonment retire only the active epoch.
        def snapshot():
            controller.recovery._tick()
            wait(app, lambda: not controller.recovery.running)
            return session.recovery_retirement()

        window._nav_buttons["materials"].click()
        saved = snapshot()
        assert controller.save()
        wait(app, lambda: not controller.recovery.running)
        snapshot_dir = work / "runtime" / "recovery"

        def retired(token):
            from json import loads
            return any(
                record.get("session_id") == token["session_id"] and record.get("retired")
                for record in (loads(path.read_text(encoding="utf-8")) for path in snapshot_dir.glob("snapshot-slot-*.json"))
            )

        assert retired(saved)
        window._nav_buttons["panorama"].click()
        abandoned = snapshot()
        with patch.object(UnsavedChangesDialog, "exec", return_value=QtWidgets.QDialog.DialogCode.Rejected):
            controller.return_home()
        assert session.path == destination and session.dirty and not retired(abandoned)
        with patch.object(UnsavedChangesDialog, "exec", return_value=UnsavedChangesDialog.DISCARD):
            controller.return_home()
        wait(app, lambda: session.path is None)
        assert retired(abandoned)
    print("Recovery native flow passed. Isolated exercise folder:", work)


if __name__ == "__main__":
    main()
