"""Run the real panorama preview worker in a non-activating Windows test window."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter


def file_mark(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def run(root, project, cache, scale):
    cache.mkdir(parents=True, exist_ok=True)
    work = cache / "work"
    store = cache / "store"
    for key in ("TMP", "TEMP", "METEOR_CACHE_ROOT", "METEOR_CONFIG_HOME", "METEOR_PROJECT_DATA",
                "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
        os.environ[key] = str(cache)
    os.environ["QT_QPA_PLATFORM"] = "windows"
    os.environ["QT_SCALE_FACTOR"] = str(scale)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["P10_READERS"] = "2"
    sys.path.insert(0, str(root / "desktop"))

    import main
    import processing
    from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent, QWheelEvent
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMessageBox
    import pano_view
    import preferences
    import project_session
    import task_center
    import workbench

    doc = processing.validate(json.loads(project.read_bytes()))
    panorama = doc["pano"]
    paths = [project, Path(panorama["path"]), Path(panorama["geometry"])]
    for row in (panorama, panorama.get("frame_origin")):
        if row:
            paths.extend(Path(row[k]) for k in ("path", "geometry") if row.get(k))
    paths.extend(Path(row["path"]) for row in doc["photos"] if row["id"] in panorama["sources"])
    markers = {path: file_mark(path) for path in paths}
    source_files = [root / "desktop" / f for f in ("pano_view.py", "pano_preview.py", "tiles.py")]
    source_marks = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}

    processing.WORK = pano_view.WORK = task_center.WORK = work
    processing.STORE = task_center.STORE = workbench.STORE = store
    processing.PROJECTS = store / "projects"
    preferences.FILE = store / "preferences.json"
    project_session.HOME = store / "recovery"
    task_center.RECORDS = store / "tasks"
    main.CACHE = cache / "desktop"  # Device still loads the existing DLL read-only.

    def stop_dialog(*args, **kwargs):
        raise AssertionError("Unexpected dialog in the background test")

    QMessageBox.warning = stop_dialog
    QMessageBox.critical = stop_dialog
    app = main.application()
    assert app.platformName() == "windows"
    h = workbench.ProcessingWindow()
    h.confirm_leave = lambda: True
    h.setWindowFlag(Qt.WindowType.Tool)
    h.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
    h.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    h.resize(1920, 1080)
    h.move(-18000, -18000)
    foreground_window = ctypes.windll.user32.GetForegroundWindow
    foreground_window.restype = ctypes.c_void_p
    h.show()
    handles = {int(h.winId()), int(h.canvas.winId())}

    def wait(condition, label, timeout=55):
        start = perf_counter()
        while not condition():
            QTest.qWait(30)
            assert foreground_window() not in handles, "Test window became active"
            if perf_counter() - start > timeout:
                preview = h.canvas.panorama
                raise AssertionError((label, h.status, h.toast, h.canvas.last_error, h.canvas.loader.problem,
                                      sorted(preview.pending), preview.active and preview.active[1],
                                      preview.process.state().name, preview.failed))
        return round(perf_counter() - start, 3)

    try:
        h.replace_document(doc, project)
        h.preferences.update(press_loupe=True, wheel_detail=True, recovery=False)
        h.go(1)
        canvas = h.canvas
        preview = canvas.panorama
        wait(lambda: canvas.gpu and canvas.gpu.frames and canvas.loader.source and not canvas.loader.loading
             and preview.prepared == tuple(panorama["stamp"]) and preview.active is None
             and not preview.origin.loading, "Real panorama and preview process")
        assert canvas.native and not canvas.gpu.warp and not canvas.last_error

        point = QPointF(canvas.width() / 2, canvas.height() * .43)
        dpr = canvas.devicePixelRatioF()
        src = canvas.loader.source
        for fraction in (.43, .52, .58, .36, .66):
            point = QPointF(canvas.width() / 2, canvas.height() * fraction)
            x, y = map(int, canvas.image_point("file", point))
            if 0 <= x < src.width and 0 <= y < src.height and src.raw_region((x, y, x+1, y+1))[0, 0, 3]:
                break
        else:
            raise AssertionError("No covered source point in the panorama")

        screen = canvas.mapToGlobal(point)

        def mouse(kind, pressed):
            event = QMouseEvent(kind, point, screen, Qt.MouseButton.LeftButton,
                                Qt.MouseButton.LeftButton if pressed else Qt.MouseButton.NoButton,
                                Qt.KeyboardModifier.NoModifier)
            QCoreApplication.sendEvent(canvas, event)

        canvas.render()
        before = canvas.gpu.read()
        mouse(QEvent.Type.MouseButtonPress, True)
        wait(lambda: preview.lens is not None, "Hold gesture")
        lens = preview.lens
        assert lens["rect"].width() == 320 and lens["scale"] * dpr == .5
        assert lens["rect"].left() > point.x() and not lens["failed"]
        lens_sec = wait(lambda: lens["failed"] or lens["count"] == lens["total"], "Real lens tiles")
        assert lens["count"] == lens["total"] and not lens["failed"]
        assert lens["image"].width() == round(640 * dpr)
        center = lens["image"].pixelColor(lens["image"].width() // 2, lens["image"].height() // 2)
        assert center.alpha() > 0
        canvas.render()
        after = canvas.gpu.read()
        rect = lens["rect"]
        tx, ty = round(rect.center().x() * dpr), round(rect.center().y() * dpr)
        assert before.pixel(tx, ty) != after.pixel(tx, ty), "Rendered lens center did not change"
        mouse(QEvent.Type.MouseButtonRelease, False)
        assert preview.lens is None

        labels = []
        badge = canvas.badge

        def record_badge(painter, x, y, text, *args, **kwargs):
            if text.startswith("正在加载高清细节"):
                labels.append(text)
            return badge(painter, x, y, text, *args, **kwargs)

        canvas.badge = record_badge
        for _ in range(24):
            if canvas.geometry_for("file")[2] * preview._mapping()[0] * dpr >= .32:
                break
            event = QWheelEvent(point, screen, QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                                Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
            QCoreApplication.sendEvent(canvas, event)
        canvas.render()
        boxes = preview._detail_boxes()
        assert boxes and labels and not preview.tiles
        detail_sec = wait(lambda: all(box in preview.tiles for box in boxes), "Real zoom tiles")
        canvas.render()
        assert not preview.failed and all(not preview.tiles[box].isNull() for box in boxes)
        assert h.task is None and preview.process.processId() > 0
        assert foreground_window() not in handles
        return dict(dpr=dpr, qt_platform=app.platformName(), canvas=[canvas.width(), canvas.height()],
                    hardware_d3d11=not canvas.gpu.warp, lens_tiles=lens["total"], lens_s=lens_sec,
                    zoom_tiles=len(boxes), zoom_s=detail_sec, first_progress=labels[0],
                    latest_progress=labels[-1], foreground_untouched=True)
    finally:
        h.close()
        app.processEvents()
        assert all(file_mark(path) == mark for path, mark in markers.items())
        assert all(hashlib.sha256(path.read_bytes()).hexdigest() == mark for path, mark in source_marks.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repository", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    repository, project, cache = (args.repository.resolve(strict=True), args.project.resolve(strict=True),
                                  args.cache.resolve())
    sandbox = (Path(__file__).resolve().parents[1] / ".cache" / "stage82-tiff").resolve(strict=True)
    if cache == sandbox or not cache.is_relative_to(sandbox):
        parser.error("Choose a subdirectory under this worktree's dedicated test cache")
    report = run(repository, project, cache, args.scale)
    report["test_cache_bytes"] = sum(path.stat().st_size for path in cache.rglob("*") if path.is_file())
    assert report["test_cache_bytes"] <= 40_000_000
    print(json.dumps(report, ensure_ascii=False))
