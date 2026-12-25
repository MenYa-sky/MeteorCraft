"""Coordinate meteor review without moving computation into widgets."""
from meteor_align.i18n import tr
import json
from copy import deepcopy

from PyQt5 import QtCore, QtGui, QtWidgets

class MeteorController(QtCore.QObject):
    def __init__(self, controller):
        super().__init__(controller)
        self.controller = controller
        self.session = controller.session
        self.window = controller.window
        self.pending = None
        self.generation = 0
        self.context = None
        self.query = None
        self.active_query = None
        self.group_preview_key = None
        self.base_tiles = None
        self.window.meteor_detect_requested.connect(lambda: self.start("meteor_detect"))
        self.window.meteor_adopt_requested.connect(lambda: self.start("meteor_adopt"))
        self.window.meteor_decision_requested.connect(self.decide)
        self.window.meteor_batch_decision_requested.connect(self.decide_many)
        self.window.meteor_parameters_requested.connect(self.parameters)
        self.window.meteor_preview_requested.connect(self.preview)
        self.page = self.window._meteors
        self.detail = self.dialog_detail = self.detail_source = None
        self.page.manual_status_requested.connect(self.refresh_manual)
        self.page.manual_begin_requested.connect(self.begin_manual)
        self.page.manual_apply_requested.connect(self.apply_manual)
        self.page.manual_undo_requested.connect(self.undo_manual)
        self.page.manual_parameters_requested.connect(self.manual_parameters)
        self.page.manual_draft_blocked.connect(self.window.show_error)

    def _detail_context(self):
        if (self.detail_source is not None and self.page.generated_target and self.page.view == "composite"
                and self.page._preview[1].get("state") == "completed"):
            return self.detail_source.context

    def _reset_detail(self):
        self.detail_source = None
        if self.detail is None:
            return
        for detail in (self.detail, self.dialog_detail):
            if detail is not None:
                detail.reset()
                detail.renderer_factory = None
                detail.cached_inputs_current = lambda: True
        for canvas in self._detail_canvases():
            canvas.show_detail_error()

    def _detail_canvases(self):
        return self.page.canvas, self.page.dialog.canvas

    def _make_detail(self, canvas):
        from .viewport_detail import ViewportDetail
        detail = ViewportDetail(canvas.image, self._detail_context, True, minimum_scale=1.,
                                get_project_path=lambda: self.session.path)
        detail.detail_error.connect(canvas.show_detail_error)
        QtWidgets.QApplication.instance().aboutToQuit.connect(detail.stop)
        return detail

    def _bind_detail(self, project):
        from meteor_align.meteor_viewport import MeteorBaseTiles, MeteorViewportSource
        if self.detail is None:
            self.detail, self.dialog_detail = (self._make_detail(c) for c in self._detail_canvases())
        self._reset_detail()
        try:
            if self.base_tiles is None:
                self.base_tiles = MeteorBaseTiles()
            source = MeteorViewportSource(project, base_tiles=self.base_tiles)
            stitching = getattr(self.controller, "stitching", None)
            if (source.record.get("flavor") != "external" and stitching and stitching.composition == source.plan.composition
                    and stitching.frame_record):
                if stitching.frame_record.get("image_signature") == source.record["image_signature"]:
                    seams = stitching.preview_seams
                    if seams is not None and seams.owners is not None:
                        source.seams = seams
                    if stitching.native_size:
                        source.context = source.plan.composition, stitching.native_size, tuple(source.plan.paths)
            self.detail_source = source
            for detail in (self.detail, self.dialog_detail):
                detail.renderer_factory = source.renderer
                detail.cached_inputs_current = source.current
        except (ValueError, OSError, KeyError, TypeError) as error:
            for canvas in self._detail_canvases():
                canvas.show_detail_error(str(error))
            import logging
            logging.getLogger(__name__).info(tr("整组预览使用普通画面：%s"), error)

    @property
    def running(self):
        # Pixel decoding/rendering already runs in ProcessingThread under busy.
        return False

    def reset(self):
        self._reset_detail()
        self.base_tiles = None
        self.generation += 1
        self.pending = self.query = None
        self.active_query = None
        self.group_preview_key = None
        self.context = None
        self.window.set_meteor_preview(QtGui.QImage(), {})

    def refresh(self, project):
        metadata = project.get("meteorcraft_ui", {})
        if not isinstance(metadata, dict):
            metadata = {}
        context = (self.session.material_token, json.dumps({
            "reference": project.get("reference"),
            "review": metadata.get("meteor_review"),
            "base": metadata.get("selected_reference"),
            "ha_adoption": metadata.get("ha_adoption"),
            "stale": metadata.get("material_stale"),
            "manual": [(source.get("id"), source.get("polygons"), source.get("polygons_enabled"),
                        source.get("expansion_px"), source.get("feather_px"))
                       for source in project.get("sources", [])],
        }, sort_keys=True))
        if context != self.context:
            self.generation += 1
            self.context = context
            self._reset_detail()
        elif self.detail_source is not None and self.group_preview_key != self.page._preview_key():
            self._reset_detail()
        self.window.set_meteor_context(self.session.meteor_status)
        self.refresh_manual(self.page.source_id)

    def refresh_manual(self, source_id):
        if source_id:
            self.page.set_manual_status(source_id, self.session.manual_selection_status(source_id))

    def begin_manual(self, source_id, modify):
        if self.controller.busy or self.session.path is None or not self.page.manual_image_ready:
            return
        try:
            edit = self.session.create_manual_edit(source_id)
            record = self.page.manual_image_record
            if (edit["source_id"] != record.get("source_id")
                    or list(edit["source_size"]) != list(record.get("source_size", ()))
                    or edit["signature"] != record.get("signature")):
                raise ValueError(tr("原图已变化。请重新读取当前照片后再编辑选区。"))
            self.page.start_manual_edit(edit, modify)
            self.window.show_error("")
        except Exception as error:
            self.window.show_error(str(error))
            self.page.retry_preview()

    def apply_manual(self, edit, polygons):
        if self.controller.busy or self.session.path is None:
            return
        modifying = self.page.manual_dialog.isVisible()
        try:
            result = self.session.apply_manual_edit(edit, polygons)
        except Exception as error:
            if modifying:
                self.page.manual_dialog.set_error(str(error))
            else:
                self.window.show_error(str(error))
            return
        self.page.manual_committed(result, appending=not modifying, modifying=modifying)
        self.controller._refresh()

    def undo_manual(self, source_id):
        if self.controller.busy or self.session.path is None:
            return
        try:
            result = self.session.undo_manual_selection(source_id)
        except Exception as error:
            self.window.show_error(str(error))
            return
        self.page.manual_committed(result)
        self.controller._refresh()

    def manual_parameters(self, source_id, patch):
        self._change(self.session.set_manual_selection_parameters, source_id, patch)

    def start(self, kind):
        if self.controller.busy:
            return
        self.generation += 1
        self.pending = None
        if not self.controller.processing.start(kind, purpose="meteor"):
            self.window.set_meteor_task_result({"kind": kind, "state": "failed",
                                               "message": tr("任务未启动，请检查当前工程和素材状态。")})

    def _change(self, method, *args):
        if self.controller.busy or self.session.path is None:
            return
        try:
            method(*args)
            self.controller._refresh()
        except Exception as error:
            self.window.show_error(str(error))

    def decide(self, source_id, candidate_id, status):
        self._change(self.session.set_meteor_candidate_decision, source_id, candidate_id, status)

    def decide_many(self, source_id, status):
        self._change(self.session.set_meteor_candidate_decisions, source_id, status)

    def parameters(self, source_id, patch):
        self._change(self.session.set_meteor_selection_parameters, source_id, patch)

    def preview(self, source_id, candidate_id, view):
        if self.session.path is None or not source_id:
            return
        self._reset_detail()
        self.query = (source_id, candidate_id, view)
        self.generation += 1
        self.pending = {"source_id": source_id, "candidate_id": candidate_id, "view": view}
        self.window.set_meteor_preview(QtGui.QImage(), dict(self.pending, state="loading"))
        QtCore.QTimer.singleShot(0, self.flush)

    def flush(self):
        if self.controller.busy or not self.pending or self.session.path is None:
            return
        settings, self.pending = self.pending, None
        self.active_query = tuple(settings[key] for key in ("source_id", "candidate_id", "view"))
        self.group_preview_key = deepcopy(self.page._preview_key()) if (
            settings["view"] == "composite" and self.page.generated_target) else None
        if not self.controller.processing.start("meteor_preview", purpose="meteor", settings=settings):
            self.window.set_meteor_task_result(dict(settings, kind="meteor_preview", state="failed",
                                                    message=tr("无法读取当前流星预览，请检查工程状态后重试。")))

    def is_current(self, request):
        if request.get("stitch_group") and self.group_preview_key != self.page._preview_key():
            return False
        return (request["kind"] != "meteor_preview"
                or (self.active_query == self.query and not self.pending))

    def completed(self, request, result):
        result = dict(result, kind=request["kind"])
        if not self.is_current(request):
            QtCore.QTimer.singleShot(0, self.flush)
            return
        self.window.set_meteor_task_result(result)
        if result.get("state") == "completed" and request["kind"] == "meteor_preview":
            shown = dict(result.get("record") or {})
            shown.update({key: value for key, value in result.items() if key != "pixels"})
            actual = tuple(shown.get(key, "") for key in ("source_id", "candidate_id", "view"))
            if self.query == actual and not self.pending:
                self._show_pixels(result.get("pixels"), shown)
                if request.get("stitch_group") and self.page._preview[0] is not None:
                    self._bind_detail(request["snapshot"])
        # Signals from set_project may queue a request while computation was busy.
        QtCore.QTimer.singleShot(0, self.flush)

    def _show_pixels(self, pixels, record):
        try:
            import numpy as np
            if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                    or pixels.ndim != 3 or pixels.shape[2] not in (3, 4)
                    or not 0 < pixels.shape[0] * pixels.shape[1] <= 16_000_000):
                raise ValueError(tr("查看图像格式或尺寸无效。"))
            pixels = np.ascontiguousarray(pixels)
            height, width, channels = pixels.shape
            fmt = QtGui.QImage.Format_RGB888 if channels == 3 else QtGui.QImage.Format_RGBA8888
            image = QtGui.QImage(pixels.data, width, height, pixels.strides[0], fmt).copy()
            if image.isNull():
                raise ValueError(tr("无法建立查看图像。"))
            self.window.set_meteor_preview(image, record)
        except Exception as error:
            message = tr("流星预览读取失败：") + str(error)
            self.window.set_meteor_task_result(dict(record, state="failed", message=message))
            self.window.show_error(message)
