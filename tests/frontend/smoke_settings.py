"""Native Windows settings exercise against isolated config and cache roots."""
import argparse
import os
from pathlib import Path
import tempfile

from meteorcraft_ui.qt_runtime import prepare_qt
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtTest import QTest

from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.backend.settings import SettingsBackend
from meteorcraft_ui.ui.settings import CleanupDialog, SECTIONS
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from tests.frontend.qt_smoke import smoke_window


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(dir=args.cache_root))
    os.environ["METEOR_CONFIG_HOME"] = str(work / "config")
    os.environ["METEOR_CACHE_ROOT"] = str(work / "cache")
    prepare_qt()
    app = QtWidgets.QApplication([])
    apply_theme(app)
    window = MainWindow()
    session = ProjectSession(args.backend_root)
    controller = ProjectController(session, window)
    with smoke_window(controller):
        session.create("设置验收", work)
        controller._refresh()
        window.show()
        page = window._settings
        backend = SettingsBackend(args.backend_root)

        def idle():
            deadline = QtCore.QElapsedTimer()
            deadline.start()
            while controller.settings.running and deadline.elapsed() < 8000:
                app.processEvents()
                QTest.qWait(10)
            app.processEvents()
            assert not controller.settings.running, page.feedback.text()

        QTest.mouseClick(window._nav_buttons["settings"], QtCore.Qt.MouseButton.LeftButton)
        idle()
        assert page.values()["performance_mode"] == "auto", page.feedback.text()
        assert page.storage["cache"].directory.text() == str(work / "cache" / "backend")
        QTest.mouseClick(page.sections["performance"], QtCore.Qt.MouseButton.LeftButton)
        QTest.mouseClick(page.modes["custom"], QtCore.Qt.MouseButton.LeftButton)
        page.workers.setValue(2)
        QTest.mouseClick(page.save_button, QtCore.Qt.MouseButton.LeftButton)
        assert controller.busy
        assert not controller._may_leave()
        idle()
        settings = backend.load()
        assert settings["performance_mode"] == "custom" and settings["max_workers"] == 2
        assert 1 <= backend.performance.workers() <= 2

        page.workers.setValue(3)
        QTest.mouseClick(window._nav_buttons["materials"], QtCore.Qt.MouseButton.LeftButton)
        QTest.mouseClick(window._nav_buttons["settings"], QtCore.Qt.MouseButton.LeftButton)
        idle()
        assert page.workers.value() == 3 and page.save_button.isEnabled()
        page.workers.setValue(2)

        card = page.storage["cache"]
        QTest.mouseClick(page.sections["storage"], QtCore.Qt.MouseButton.LeftButton)
        managed = Path(settings["cache_dir"]) / "analysis"
        managed.mkdir(parents=True)
        cache_file = managed / ("stars-" + "a" * 64 + ".npz")
        cache_file.write_bytes(b"recreatable")
        sentinel = managed / "private.txt"
        sentinel.write_bytes(b"retain")
        QTest.mouseClick(card.calculate, QtCore.Qt.MouseButton.LeftButton)
        idle()
        assert "17 字节" in card.usage.text(), card.usage.text()

        for approve in (False, True):
            seen = []
            errors = []
            timer = QtCore.QTimer()
            timer.setInterval(10)

            def answer():
                dialog = app.activeModalWidget()
                if isinstance(dialog, CleanupDialog):
                    timer.stop()
                    text = dialog.findChild(QtWidgets.QPlainTextEdit).toPlainText()
                    if str(cache_file) not in text or str(sentinel) in text:
                        errors.append(text)
                        dialog.reject()
                        return
                    seen.append(text)
                    if approve:
                        QTest.mouseClick(dialog.confirm, QtCore.Qt.MouseButton.LeftButton)
                    else:
                        dialog.reject()

            timer.timeout.connect(answer)
            timer.start()
            QTest.mouseClick(card.clean, QtCore.Qt.MouseButton.LeftButton)
            idle()
            timer.stop()
            assert not errors, errors
            assert len(seen) == 1 and cache_file.exists() != approve and sentinel.exists()
        assert "1 个文件" in page.feedback.text() and "6 字节" in card.usage.text()

        window.show_error("")
        page.set_message("")
        session.save()
        controller._refresh()
        for width, height in ((1280, 800), (720, 550)):
            window.resize(width, height)
            for key in SECTIONS:
                QTest.mouseClick(page.sections[key], QtCore.Qt.MouseButton.LeftButton)
                app.processEvents()
                assert window.width() == width
                assert window.grab().save(str(args.cache_root / f"settings-{key}-{width}.png"))
    print("Settings native flow passed. Isolated exercise folder:", work)


if __name__ == "__main__":
    main()
