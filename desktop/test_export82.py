"""Compare advanced delivery with the pinned exporter on one local real project."""
from copy import deepcopy
from io import StringIO
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


def main(engine, project, cache):
    if cache != Path(__file__).resolve().parents[1] / ".cache" / "finish82":
        raise ValueError("请使用分配的 .cache/finish82 验证目录")
    os.environ.update(QT_QPA_PLATFORM="offscreen", PYTHONDONTWRITEBYTECODE="1", OPENCV_OPENCL_CACHE_ENABLE="0")
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(engine), str(engine / "src")]
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache, prefix="verify-") as temp:
        verify(engine, project, Path(temp), cache)


def verify(engine, project, run, cache):
    import numpy as np
    from PIL import Image
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QApplication, QPushButton, QToolButton, QVBoxLayout, QWidget
    import tifffile

    for key, value in dict(METEOR_CACHE_ROOT=run / "backend", METEOR_CONFIG_HOME=run / "config",
                           METEOR_PROJECT_DATA=run / "data", TEMP=run, TMP=run).items():
        os.environ[key] = str(value)
    import export_plan
    from export_ui import Settings
    from meteor_align import desktop_framing, desktop_stitch
    import panorama_source
    import panorama_frame
    import processing
    from processing_worker import selected
    import real_export

    initial = json.loads(project.read_bytes())
    original = deepcopy(initial)
    initial["output"].update(preset=1, include=["base"])
    adopted = initial["base"]["adopted_pano"]
    assert adopted["stamp"] != initial["pano"]["stamp"]
    assert export_plan.delivery_source(initial) == adopted
    assert export_plan.delivery_source(dict(initial, base=None)) == initial["pano"]
    assert export_plan.delivery_source(dict(initial, base=dict(origin="external"))) is None

    app = QApplication([])
    panel = QWidget()
    layout = QVBoxLayout(panel)
    jobs = []
    canvas = SimpleNamespace(update=lambda: None)
    host = SimpleNamespace(doc=initial, destination=run, task=None, canvas=canvas, scope=canvas,
                           width=lambda: 1920, height=lambda: 1080, _meteor_sections={},
                           icon=lambda *args: QIcon(), checkpoint=lambda: None,
                           submit=lambda kind, **opts: jobs.append((kind, opts)))
    with patch.object(Settings, "estimate", lambda _: None):
        real_export._settings(host, layout)
        assert "全景高级设置" in [b.text() for b in panel.findChildren(QPushButton)]
        assert "仅全景" in [b.text() for b in panel.findChildren(QToolButton)]
        options_panel = panel.findChildren(QWidget)
        combo = next(w for w in options_panel if w.accessibleName() == "文件格式")
        jpeg_quality = next(w for w in options_panel if w.accessibleName() == "JPEG 质量")
        assert jpeg_quality.parentWidget().isHidden()
        combo.setCurrentIndex(combo.findData("jpeg"))
        assert not jpeg_quality.parentWidget().isHidden()
        assert real_export.panorama_caption(initial) == "JPEG   ·   8 位"
        assert real_export.publish_panorama(host)
        combo.setCurrentIndex(combo.findData("png"))
        assert jpeg_quality.parentWidget().isHidden()
        panel.close()
    kind, submitted = jobs[0]
    assert kind == "pano_export" and submitted["delivery"] and submitted["options"]["format"] == "jpeg"
    assert Path(submitted["work_parent"]) == run

    work = run / "selected-work"
    work.mkdir()
    marker = work / "用户原有文件.txt"
    marker.write_text("existing data", encoding="utf-8")
    paths = tuple(Path(p["path"]) for p in selected(initial, "pano"))
    raw = Path(adopted["geometry"]).read_bytes()
    settings = dict(format="tiff", bits=16, color="source", width=512)
    query = dict(pano={key: adopted[key] for key in ("geometry", "native", "geometry_stamp")}, settings=settings)
    response = StringIO()
    with (patch.object(processing, "ENGINE", engine),
          patch("sys.stdin", StringIO(json.dumps(query) + "\n")), patch("sys.stdout", response)):
        export_plan._estimate_session()
    assert json.loads(response.getvalue())["estimates"] == list(
        desktop_stitch.export_requirements(raw, adopted["native"], settings)
    )
    outcomes = []
    cases = (
        dict(format="tiff", bits=16, color="source"),
        dict(format="tiff", bits=8, color="srgb"),
        dict(format="png", bits=8, color="srgb"),
        dict(format="jpeg", bits=8, color="srgb", quality=78, background="#274689"),
    )
    for request in cases:
        doc = deepcopy(initial)
        options = dict(request, percent=100, width=512, acceleration="cpu")
        doc["output"]["panorama"] = options
        options = export_plan.options(doc)
        size = desktop_stitch.export_size(adopted["native"], options)
        estimates = desktop_stitch.export_requirements(raw, adopted["native"], options)
        out = run / f"{options["format"]}-{options["bits"]}"
        out.mkdir()
        stopped = False

        def check():
            if stopped:
                raise InterruptedError("测试取消")

        def space(need):
            consumed = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file())
            if consumed + need > 150_000_000:
                raise ValueError("使用量和预估超出 150 MB 测试预算")

        ctx = SimpleNamespace(out=out, job=run, verify=processing.verify, stamp=processing.stamp,
                              selected=selected, check=check, cancelled=lambda: stopped,
                              space=space, progress=lambda text: None, write_json=processing.write_json)
        space(sum(estimates))
        panorama_frame.export(doc, None, ctx, options=options, delivery=True, work_parent=str(work), output_parent=str(run))
        record = doc["pano_export"]
        record["directory"] = str(out / "ready")
        assert real_export.panorama_result(doc) == record
        doc["output"]["panorama"]["width"] = 513
        assert real_export.panorama_result(doc) is None
        assert doc["base"] == original["base"] and doc["pano"] == original["pano"]
        item, = record["files"]
        rendered = Path(record["directory"]) / item["path"]
        with rendered.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == item["sha256"]
        direct = out / ("formal" + rendered.suffix)
        with TemporaryDirectory(dir=out, prefix="formal-") as reference_work:
            # Use the unmodified 1.3.1 sampling for the adopted, unframed composition.
            with patch.object(desktop_framing, "maps", panorama_source.local_chart._original_maps):
                desktop_stitch.render_export(paths, raw, adopted["native"], options, Path(reference_work), direct,
                                             lambda _: None, lambda: False)
        if options["format"] == "tiff":
            expected, observed = tifffile.imread(direct), tifffile.imread(rendered)
            assert np.array_equal(observed, expected)
            assert np.any(observed[..., 3] == 0) and np.any(observed[..., 3] > 0)
            if options["color"] == "source":
                assert item["profile"] == adopted["profile"]
            else:
                assert item["icc"] == "sRGB built-in"
        else:
            with Image.open(rendered) as actual, Image.open(direct) as reference:
                assert np.array_equal(np.asarray(actual), np.asarray(reference))
                assert actual.size == size
                if options["format"] == "png":
                    assert actual.mode == "RGBA" and actual.getchannel("A").getextrema() == (0, 255)
                else:
                    assert actual.mode == "RGB"
                    assert max(abs(a - b) for a, b in zip(actual.getpixel((0, 0)), (39, 70, 137))) <= 3
        outcomes.append(dict(format=options["format"], bits=item["bits"], profile=item["icc"],
                             size=size, work_bytes=estimates[0], output_bytes=estimates[1], pixels="equal"))
        assert list(work.iterdir()) == [marker]

    abort_out = run / "cancelled"
    abort_out.mkdir()
    ctx.out = abort_out
    stopped = False

    def cancel_during_render(*_, **_kwargs):
        nonlocal stopped
        stopped = True
        ctx.check()

    failed_doc = deepcopy(initial)
    with patch.object(desktop_stitch, "render_export", cancel_during_render):
        try:
            panorama_frame.export(failed_doc, None, ctx, options=options, delivery=True,
                          work_parent=str(work), output_parent=str(run))
        except InterruptedError:
            pass
        else:
            raise AssertionError("取消必须中断导出")
    assert list(work.iterdir()) == [marker] and marker.read_text(encoding="utf-8") == "existing data"
    assert not list(abort_out.iterdir()) and failed_doc["pano_export"] == initial["pano_export"]

    with patch("export_plan.shutil.disk_usage", return_value=SimpleNamespace(free=123)):
        assert export_plan.disk_budget(work, run, (200, 300))[2] is not None

    print(json.dumps(dict(results=outcomes, cancellation=True, retained_user_file=True,
                          gui="offscreen 1920 × 1080 inspector test host"), ensure_ascii=False, indent=2))
    app.quit()


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
