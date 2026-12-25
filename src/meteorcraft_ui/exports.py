"""Coordinate export inspections, previews and explicit delivery requests."""
from meteor_align.i18n import tr
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets


class ExportController(QtCore.QObject):
    def __init__(self, controller):
        super().__init__(controller)
        self.controller = controller
        self.window = controller.window
        self.session = controller.session
        self.inspect_pending = False
        self.preview_pending = None
        self.query = None
        self.active_query = None
        self.detail = self.detail_source = self.base_tiles = None
        page = getattr(self.window, "_export", None)
        if page is not None and hasattr(page, "preview_cleared"):
            page.preview_cleared.connect(self._clear_detail)
        self.window.export_settings_requested.connect(self.settings)
        self.window.export_inspect_requested.connect(self.inspect)
        self.window.export_preview_requested.connect(self.preview)
        self.window.export_run_requested.connect(self.run)
        self.window.export_choose_directory_requested.connect(self.choose_directory)
        self.window.export_open_directory_requested.connect(self.open_directory)
        self.window.export_navigation_requested.connect(self.navigate)

    @property
    def pending(self):
        return self.inspect_pending or self.preview_pending is not None

    def reset(self):
        self.inspect_pending = False
        self.preview_pending = self.query = self.active_query = None
        self.window.set_export_preview(QtGui.QImage(), {})
        self.base_tiles = None

    def _clear_detail(self):
        self.detail_source = None
        if self.detail is not None:
            self.detail.reset()
            self.detail.renderer_factory = None
            self.detail.cached_inputs_current = lambda: True
        self.window._export.image.setToolTip("")

    def _bind_detail(self, request):
        from meteor_align.meteor_viewport import MeteorBaseTiles, MeteorViewportSource
        from .viewport_detail import ViewportDetail
        page = self.window._export
        from meteor_align.ha_adoption import reference_binding
        metadata = request.get("snapshot", {}).get("meteorcraft_ui", {})
        reference = metadata.get("selected_reference", {})
        has_ha = (metadata.get("ha_adoption") or {}).get("reference") == reference_binding(reference)
        if request.get("ha_only"):
            page.image.setToolTip(tr("当前视图显示 Hα 输出预览。"))
            return
        if not request.get("stitch_group") or (reference.get("flavor") == "external" and not has_ha):
            page.image.setToolTip(tr("当前视图使用外部 TIFF 预览。"))
            return
        if self.detail is None:
            self.detail = ViewportDetail(page.image, lambda: (
                self.detail_source.context if self.detail_source and page.active else None), True, minimum_scale=1.,
                get_project_path=lambda: self.session.path)
            self.detail.detail_error.connect(self._detail_error)
            QtWidgets.QApplication.instance().aboutToQuit.connect(self.detail.stop)
        if self.base_tiles is None:
            self.base_tiles = MeteorBaseTiles()
        try:
            source = MeteorViewportSource(request["snapshot"], base_tiles=self.base_tiles,
                                         base_only=request["view"]=="base", layer_only=request["view"]=="meteors")
        except (ValueError,OSError,TypeError,KeyError) as error:
            self._detail_error(str(error))
            return
        self.detail_source = source
        self.detail.renderer_factory = source.renderer
        self.detail.cached_inputs_current = source.current

    def _detail_error(self, message):
        self.window._export.set_detail_error(message)

    def refresh(self):
        self.window.set_export_context(self.session.export_status)

    def settings(self, patch):
        if self.controller.busy or self.session.path is None:
            return
        try:
            self.session.set_export_settings(patch)
            self.refresh()
            if "clipped_confirmation" in patch:
                self.inspect()
        except Exception as error:
            self.window.show_error(str(error))

    def choose_directory(self):
        if self.controller.busy or self.session.path is None:
            return
        current = self.session.export_status.get("output_directory") or str(self.session.path.parent)
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.window, tr("选择成品保存位置"), current)
        if folder:
            self.settings({"output_directory": folder})

    def open_directory(self, directory):
        delivery = self.session.export_status.get("delivery") or {}
        expected = delivery.get("delivery_directory") or delivery.get("directory")
        if not expected or not directory:
            return
        try:
            path = Path(directory).resolve(strict=True)
            if path != Path(expected).resolve(strict=True) or not path.is_dir():
                raise ValueError(tr("输出目录与当前交付记录不一致。"))
            if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
                raise ValueError(tr("无法打开输出目录。"))
        except (OSError, ValueError) as error:
            self.window.show_error(str(error))

    def navigate(self, page):
        if page in ("panorama", "meteors"):
            self.inspect_pending = False
            self.preview_pending = None
            self.window._navigate(page)

    def inspect(self):
        if self.session.path is not None:
            self.inspect_pending = True
            QtCore.QTimer.singleShot(0, self.flush)

    def preview(self, view):
        if self.session.path is None or view not in ("base", "meteors", "composite", "range"):
            return
        self.query = view
        self.preview_pending = view
        self.window.set_export_preview(QtGui.QImage(), {"route": "B", "view": view, "state": "loading"})
        QtCore.QTimer.singleShot(0, self.flush)

    def flush(self):
        if self.controller.busy or self.session.path is None:
            return
        if self.inspect_pending:
            self.inspect_pending = False
            kind, settings = "export_inspect", None
        elif self.preview_pending is not None:
            view, self.preview_pending = self.preview_pending, None
            self.active_query = view
            kind, settings = "export_preview", {"view": view}
        else:
            return
        if not self.controller.processing.start(kind, settings=settings):
            self.window.set_export_task_result({"kind": kind, "state": "failed",
                                               "message": tr("检查未启动，请核对当前工程和导出条件。")})
            QtCore.QTimer.singleShot(0, self.flush)

    def run(self):
        if self.controller.busy or self.session.path is None:
            return
        self.inspect_pending = False
        self.preview_pending = None
        if not self.controller.processing.start("export_run"):
            self.window.set_export_task_result({"kind": "export_run", "state": "failed",
                                               "message": tr("导出未启动，请检查输出位置和范围检查结果。")})

    def is_current(self, request):
        if request["kind"] != "export_preview":
            return True
        page = getattr(self.window, "_export", None)
        if page is not None and (not page.active or page.view != self.active_query):
            return False
        return (
            self.active_query == self.query and self.preview_pending is None
        )

    def completed(self, request, result):
        if self.is_current(request):
            result = dict(result, kind=request["kind"])
            self.window.set_export_task_result(result)
            if request["kind"] == "export_preview" and result.get("state") == "completed":
                if self._show_pixels(result) and hasattr(getattr(self.window, "_export", None), "image"):
                    self._bind_detail(request)
        QtCore.QTimer.singleShot(0, self.flush)

    def _show_pixels(self, result):
        try:
            import numpy as np
            pixels = result.get("pixels")
            if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                    or pixels.ndim != 3 or pixels.shape[2] not in (3, 4)
                    or not 0 < pixels.shape[0] * pixels.shape[1] <= 16_000_000):
                raise ValueError(tr("导出查看图像格式或尺寸无效。"))
            pixels = np.ascontiguousarray(pixels)
            height, width, channels = pixels.shape
            fmt = QtGui.QImage.Format_RGB888 if channels == 3 else QtGui.QImage.Format_RGBA8888
            image = QtGui.QImage(pixels.data, width, height, pixels.strides[0], fmt).copy()
            if image.isNull():
                raise ValueError(tr("无法建立查看图像。"))
            self.window.set_export_preview(image, {key: value for key, value in result.items() if key != "pixels"})
            return True
        except Exception as error:
            self.window.set_export_task_result({"kind": "export_preview", "state": "failed", "message": str(error)})
            self.window.show_error(str(error))
