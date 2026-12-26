"""Select, locate and view an external common TIFF for meteor processing."""

from meteor_align.i18n import tr
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from .application import calibration_actions as calibration, reference_actions as actions
from .backend.preparation import mapping
from .calibration_actions import CalibrationThread
from .ui.item_hover import HoverMenu
from .ui.panorama import PanoramaCanvas


def install(controller):
    return ReferenceActions(controller)


class ReferenceActions(QtCore.QObject):
    progress = QtCore.pyqtSignal(str)

    def __init__(self, controller):
        super().__init__(controller)
        self.controller, self.window, self.session = controller, controller.window, controller.session
        self.worker = None
        self.reference_dialog = None
        self.progress.connect(self._show_progress)
        page = self.window._meteors
        self.button = page.reference_button
        self.button.setIconSize(QtCore.QSize(48, 28))
        self._preview_signature = None
        self.menu = HoverMenu(self.button)
        self.button.setMenu(self.menu)
        panorama = self.window._panorama
        panorama.adopt_button.clicked.connect(lambda: self._advance(panorama.has_ha))
        panorama.skip_ha.clicked.connect(lambda: self._advance(False))
        panorama.external_import.clicked.connect(self.choose_reference)
        self.align = self.menu.addAction(tr("重新进行星点对齐"), lambda: controller.relative_tools.solve(None))
        self.model = self.menu.addAction(tr("导入共同底图天球模型…"), self.choose_model)
        self.view = self.menu.addAction(tr("查看共同底图…"), self.view_reference)
        self.menu.aboutToShow.connect(self._update_menu)
        self._update_key = None
        self._dismissed_key = None
        self._automatic = False
        from .sky_mask_controller import SkyMasks
        self.sky_masks = SkyMasks(self)
        page.switch_base_button.clicked.connect(self._switch_base)
        page.keep_base_button.clicked.connect(self._keep_base)
        page.sky_mask_button.clicked.connect(self._import_sky_mask)
        page.stitch_review_requested.connect(lambda source_id, candidate_id: self.controller.relative_tools.review_stitch(source_id, candidate_id))
        page.alignment_requested.connect(lambda: self.controller.relative_tools.solve(None))
        self.window.cancel_processing_requested.connect(self.cancel)
        self.window.settings_project_busy_changed.connect(self._set_busy)
        self.refresh()

    def refresh(self):
        self._set_busy(self.controller.busy)
        self.sky_masks.refresh()
        if self._preview_signature is not None:
            selected = mapping(mapping((self.session.project or {}).get(actions.META)).get(actions.FIELD))
            if selected.get("image_signature") != self._preview_signature:
                self.button.setIcon(QtGui.QIcon())
                self._preview_signature = None

        project = self.session.project or {}
        meta = project.get(actions.META, {})
        old, new = meta.get(actions.FIELD) or {}, meta.get("stitch_preview") or {}
        def sources(record):
            return {tuple(s) for s in mapping(record.get("stitch_geometry")).get("sources", ())
                    if isinstance(s, (list, tuple)) and s}
        related = (old.get("flavor") == new.get("flavor") == "desktop_stitch"
                   and bool(sources(old) & sources(new)))
        def identity(record):
            return (record.get("image_signature"), record.get("stitch_geometry"), record.get("preview_ownership"))
        key = (self.session.path, identity(old), identity(new)) if related and identity(old) != identity(new) else None
        if key != self._update_key:
            self._update_key = key
            self._dismissed_key = None
            self._automatic = False
            if key:
                from meteor_align.geometry_migration import equivalent
                self._automatic = equivalent(old, new)
        self.window._meteors.base_update.setVisible(bool(key and self._dismissed_key != key))
        if key and self._automatic and not self.controller.busy:
            QtCore.QTimer.singleShot(0, self._auto_switch)

    def _auto_switch(self):
        if self._automatic and self._update_key and not self.controller.busy:
            self._switch_base(automatic=True)

    def _import_sky_mask(self):
        captured = self._capture()
        if not captured:
            return
        meta = captured[2][actions.META]
        base = meta[actions.FIELD]
        size = base["size"]
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, tr("当前底图天空遮罩 · {v0} × {v1} · 白色天空，黑色前景", v0=size[0], v1=size[1]),
            str(Path(base["image"]).parent), tr("灰度遮罩 (*.png)"))
        if not path:
            return
        current = self._capture()
        if (current is None or current[0] is not captured[0] or
                current[2].get(actions.META, {}).get(actions.FIELD) != base):
            self.window.show_error(tr("当前底图已变化，请重新选择遮罩。"))
            return
        captured = current
        if self.sky_masks.worker:
            self.sky_masks.worker.cancelled.set()
        from meteor_align.target_sky import reviewed_mask
        def complete(mask):
            with self.session._mutex:
                active = calibration._check_current(self.session, captured)
                self.sky_masks.publish(active, mask)
            self.controller._refresh()
            return tr("已应用当前底图的天空遮罩。")
        self._start(captured, tr("正在核对天空遮罩…"),
                    lambda cancelled: reviewed_mask(base, Path(path).read_bytes()), complete)

    def _keep_base(self):
        self._automatic = False
        self._dismissed_key = self._update_key
        self.window._meteors.base_update.hide()

    def _switch_base(self, checked=False, *, open_meteors=False, via_ha=False, automatic=False):
        captured = self._capture()
        if captured is None or not self._update_key:
            return
        self._automatic = False
        project = captured[2]
        new = project[actions.META]["stitch_preview"]
        from meteor_align.geometry_migration import migrate
        verified_inputs = []
        def complete(sources):
            actions.apply_internal_update(self.session, captured, new, sources, verified_inputs=verified_inputs)
            self.controller._refresh()
            if open_meteors:
                self._after_adopt(via_ha)
            if not automatic:
                self._confirm_base_change()
            return tr("已切换到新版底图。")
        self._start(captured, tr("正在核对并迁移流星落点…"),
                    lambda cancelled: migrate(project, new, cancelled, verified_inputs=verified_inputs), complete)

    def _set_busy(self, busy):
        if not busy and self._automatic:
            QtCore.QTimer.singleShot(0, self._auto_switch)
        self.window._meteors.switch_base_button.setEnabled(not busy)
        self.window._meteors.keep_base_button.setEnabled(not busy)
        self.window._meteors.sky_mask_button.setEnabled(not busy)
        self.window._meteors.sky_retry_button.setEnabled(not busy)
        self._update_menu()
        self.button.setEnabled(not busy and self.session.path is not None
                               and any(action.isEnabled() for action in self.menu.actions()))

    @staticmethod
    def _external_reference(project):
        selected = mapping(mapping(project.get(actions.META)).get(actions.FIELD))
        if (selected.get("flavor") == "external" and selected.get("image")
                and selected["image"] == project.get("reference")):
            return selected
        return None

    def _update_menu(self):
        from meteor_align.project import spherical_reference
        project = self.session.project or {}
        selected = mapping(mapping(project.get(actions.META)).get(actions.FIELD))
        align = spherical_reference(project) and (selected.get("flavor") == "external" or selected.get("stitch_geometry"))
        self.align.setEnabled(bool(align and self.window._meteors.sources))
        available = self._external_reference(project) is not None
        self.model.setEnabled(available)
        self.view.setEnabled(available)

    def _capture(self):
        if self.controller.busy or self.session.path is None or self.window._meteors.block_manual_draft():
            return None
        try:
            return calibration.capture(self.session)
        except Exception as error:
            self.window.show_error(str(error))
            return None

    def _start(self, captured, message, operation, complete):
        if self.controller.busy or self.session.material_token is not captured[0]:
            return
        self.controller.busy = True
        worker = CalibrationThread(operation, complete, captured, message, self)
        self.worker = worker
        worker.finished.connect(self._finish)
        self.window.show_error("")
        self.window.set_processing_state(True, message=message)
        worker.start()

    def cancel(self):
        if self.worker is not None:
            self.worker.cancelled.set()
            if self.reference_dialog is not None:
                self.reference_dialog.reject()
            self.window.set_processing_state(True, message=tr("正在停止…"), stopping=True)

    @QtCore.pyqtSlot()
    def _finish(self):
        worker = self.worker
        if worker is None or self.sender() is not worker:
            return
        worker.wait()
        message, error_text = "", ""
        try:
            calibration.check_current(self.session, worker.captured)
            if worker.cancelled.is_set():
                message = tr("已停止，工程未改动。")
            elif worker.error:
                raise ValueError(worker.error)
            else:
                message = worker.complete(worker.result) or ""
        except Exception as error:
            error_text = str(error)
        finally:
            self.worker = None
            self.controller.busy = False
            self.window.set_processing_state(False, message=message)
            worker.deleteLater()
        if error_text:
            self.window.show_error(error_text)
        self.controller.processing.flush_pending()

    def _apply(self, captured, record, model=None, *, after_apply=None):
        if self.worker.cancelled.is_set():
            return tr("已停止，工程未改动。")
        changed = actions.apply(self.session, captured, record, model)
        if changed:
            if model is None:
                self.sky_masks.adopted = self.sky_masks.current_key()
            self.controller._refresh()
        if after_apply is not None:
            after_apply()
        if changed:
            self._confirm_base_change()
            if model and model.get("kind") == "relative_panorama_target_v1":
                return tr("已采用相对坐标底图。天球流星对齐需要 ICRS 底图，请保存工程。")
            if model:
                return tr("共同底图和天球坐标已绑定，请保存工程。")
            return tr("已采用工程底图。")
        return tr("共同底图未变化。")

    def view_reference(self):
        captured = self._capture()
        if captured and self._external_reference(captured[2]):
            self._start(captured, tr("正在读取共同底图预览…"),
                        lambda cancelled: self._read_reference(captured, cancelled), self._show_reference)

    def _read_reference(self, captured, cancelled):
        import tifffile
        from meteor_align.external_tiff import preview_rgba
        from meteor_align.stitch_meteor_layer import display_meteor_pixels, meteor_profile

        path = captured[2]["reference"]
        record = actions.inspect_image(self.session, path)
        if record["image_signature"] != self._external_reference(captured[2]).get("image_signature"):
            raise ValueError(tr("外部共同底图已变化，请重新选择。"))
        if cancelled():
            return
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            preview = preview_rgba(path, page, cancelled, max_edge=1600)
            pixels = display_meteor_pixels(preview, *meteor_profile(page, True))
        if cancelled():
            return
        if self.session._backend.signature(path) != record["image_signature"]:
            raise ValueError(tr("读取期间底图已变化，请重新打开。"))
        return record, self._qimage(pixels)

    @staticmethod
    def _qimage(pixels):
        height, width, channels = pixels.shape
        image_format = QtGui.QImage.Format_RGBA8888 if channels == 4 else QtGui.QImage.Format_RGB888
        return QtGui.QImage(pixels.data, width, height, pixels.strides[0], image_format).copy()

    def _show_reference(self, data):
        record, image = data
        dialog = QtWidgets.QDialog(self.window)
        dialog.setWindowTitle("共同底图")
        dialog.resize(900, 640)
        layout = QtWidgets.QVBoxLayout(dialog)
        canvas = PanoramaCanvas()
        width, height = record["size"]
        canvas.set_status(Path(record["image"]).name, "共同底图", f"{width}×{height}")
        canvas.image.set_image(image)
        layout.addWidget(canvas, 1)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        close.rejected.connect(dialog.reject)
        layout.addWidget(close)
        self.reference_dialog = dialog
        try:
            dialog.exec_()
        finally:
            self.reference_dialog = None
            dialog.deleteLater()

    def _show_progress(self, message):
        if self.worker is not None and not self.worker.cancelled.is_set():
            self.window.set_processing_state(True, message=message)

    def _after_adopt(self, via_ha):
        self.window._navigate("ha" if via_ha else "meteors")

    def _confirm_base_change(self):
        page = {"panorama": self.window._panorama, "ha": self.window._ha,
                "meteors": self.window._meteors}.get(self.window.current_page)
        if page is not None:
            page.confirm_base_adoption()

    def _advance(self, via_ha):
        if self.window._panorama.showing_external:
            self._after_adopt(via_ha)
        else:
            self.choose_generated(open_meteors=True, via_ha=via_ha)

    def choose_generated(self, *, open_meteors=False, via_ha=False):
        if open_meteors and self.controller.busy:
            self.window.show_error(tr("工程正在处理，请稍后采用底图。"))
            return
        if self._update_key:
            self._switch_base(open_meteors=open_meteors, via_ha=via_ha)
            return
        captured = self._capture()
        if captured is None:
            return
        stitch = self.controller.stitching
        stitch.refresh(captured[2])
        pixels = stitch.preview_tiff
        preview_image = stitch.preview_image
        saved = captured[2].get(actions.META, {}).get("generated_reference")
        if pixels:
            composition = stitch.composition
            # Published reference records use the backend's path/size/mtime signature.
            signatures = tuple(row[:3] for row in stitch.geometry_key[1])
            operation = lambda cancelled: actions.generated_image(
                self.session, captured, pixels, composition, signatures)
        elif saved and not open_meteors:
            def operation(cancelled):
                record = actions.inspect_image(self.session, saved["image"], allow_associated=False)
                if record["image_signature"] != saved["image_signature"]:
                    raise ValueError(tr("工程底图文件已变化，请重新生成。"))
                return {**saved, **record, "flavor": "desktop_stitch"}
        else:
            self.window.show_error(tr("请先在全景底图页生成预览。"))
            return

        def completed(record):
            def advance():
                self._preview_signature = record["image_signature"]
                self.button.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(preview_image)))
                self.window._meteors.show_adopted_preview(record["image_signature"], preview_image)
                self._after_adopt(via_ha)
            return self._apply(captured, record, after_apply=advance if open_meteors else None)

        self._start(captured, tr("正在采用工程底图…"), operation, completed)

    def choose_reference(self):
        captured = self._capture()
        if captured is None:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, tr("选择外部全景 TIFF"), str(captured[1].parent), "TIFF (*.tif *.tiff)")
        if path:
            self._start(captured, tr("正在核对外部共同底图…"),
                        lambda cancelled: actions.inspect_image(self.session, path),
                        lambda record: self._apply(captured, record))

    def choose_model(self):
        captured = self._capture()
        if captured is None or not self._external_reference(captured[2]):
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, tr("选择共同底图 Pixel↔ICRS 模型 v3"), str(captured[1].parent), "JSON (*.json)")
        if path:
            self._start(captured, tr("正在核对共同底图天球模型…"),
                        lambda cancelled: actions.inspect_model(self.session, captured, path),
                        lambda result: self._confirm(captured, *result))

    def _confirm(self, captured, record, model):
        answer = QtWidgets.QMessageBox.question(
            self.window, tr("确认共同底图模型归属"),
            record["image"] + "\n\n" + calibration.model_report(model)
            + tr("\n\n请确认模型来自该 TIFF，分辨率、裁剪和朝向一致。数值一致性检查不能验证实际星点位置。"),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel,
        )
        return self._apply(captured, record, model) if answer == QtWidgets.QMessageBox.Yes else None
