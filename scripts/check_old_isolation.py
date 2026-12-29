"""Small runtime audit: refuse OLD access while loading the production UI/resources."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    old = os.path.normcase(str(ROOT / "OLD"))
    attempts = []

    def guard(event, args):
        if event not in ("open", "os.listdir", "os.scandir") or not args:
            return
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            value = os.path.normcase(os.path.abspath(os.fsdecode(path)))
            if value == old or value.startswith(old + os.sep):
                attempts.append(value)
                raise PermissionError("Isolation audit forbids OLD access")
    sys.addaudithook(guard)

    import numpy as np
    import tifffile
    from meteorcraft_ui.qt_runtime import prepare_qt
    prepare_qt()
    from PyQt6.QtWidgets import QApplication
    from meteorcraft_ui.app import ProjectController
    from meteorcraft_ui.application.session import ProjectSession
    from meteorcraft_ui.ui.window import MainWindow
    from meteor_align import sky_segment, blind_solver
    from meteor_align.catalog_solver import CatalogSolver

    cache = Path(os.environ["METEORCRAFT_TEST_CACHE_ROOT"])
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="isolation-", dir=cache) as folder:
        photo = Path(folder) / "synthetic.tif"
        tifffile.imwrite(photo, np.full((40, 60, 3), 120, dtype=np.uint8), photometric="rgb")
        probability = sky_segment.segment_probability(photo)
        assert probability.shape == (320, 320) and np.isfinite(probability).all()
        solver = CatalogSolver(dict(ra_deg=30, dec_deg=30, focal_mm=35, sensor_width_mm=36,
                                    search_radius_deg=15, date="2026-11-17"))
        assert solver.catalog.shape[0] > 1000 and np.isfinite(solver.catalog_vectors).all()
        engine = blind_solver.engine()
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        session = ProjectSession(ROOT)
        controller = ProjectController(session, window)
        session.create("isolation", folder)
        scan = session._backend.scan_materials([photo])
        session.apply_material_import(scan, "base", session.material_token)
        session.save()
        path = session.path
        session.close()
        session.open(path)
        controller._refresh()
        window.show()
        app.processEvents()
        if controller._preview_thread is not None:
            controller._preview_thread.wait()
            app.processEvents()
        session.close()
        window.hide()
        loaded = {name: str(Path(module.__file__).resolve()) for name, module in sys.modules.items()
                  if name.startswith(("meteor_align", "meteorcraft_ui")) and getattr(module, "__file__", None)}
        assert all(Path(path).is_relative_to(ROOT) for path in loaded.values())
        assert not attempts
        print(json.dumps(dict(root=str(ROOT), blocked_old_attempts=attempts,
                              production_modules=len(loaded), segmentation_shape=list(probability.shape),
                              catalog_stars=len(solver.catalog), blind_engine=type(engine).__name__,
                              project_roundtrip=True), ensure_ascii=False))


if __name__ == "__main__":
    main()
