"""Connect the material actions menu to the relative editing and output path."""

from meteor_align.i18n import tr
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import Event

from PyQt5 import QtCore, QtWidgets as W

from .application import relative_tools as actions
from .backend.relative_tools import RelativeBackend, check_dependencies
from .calibration_actions import CalibrationThread
from .ui.calibration_actions import show_report
from .ui.relative_tools import ExportDialog, GroupDialog, RelativePreviewDialog, StarPairsDialog


def install(controller):
    return RelativeTools(controller)


class RelativeWorker(CalibrationThread):
    progress = QtCore.pyqtSignal(str, int, int)

    def __init__(self, operation, complete, captured, message, parent):
        super().__init__(lambda cancelled: operation(cancelled, self.report), complete, captured, message, parent)

    def report(self, message, done=0, total=0):
        self.progress.emit(message, done, total)


class RelativeTools(QtCore.QObject):
    def __init__(self, controller):
        super().__init__(controller)
        self.controller, self.session, self.window = controller, controller.session, controller.window
        self.page = self.window._materials
        self.worker = None
        self._dialog_cancelled = None
        self.window.cancel_processing_requested.connect(self.cancel)

    def _capture(self):
        if self.controller.busy:
            raise ValueError(tr("请等待当前操作结束。"))
        return actions.capture(self.session)

    @contextmanager
    def _reserve_dialog(self, captured, message):
        if self.controller.busy:
            raise ValueError(tr("请等待当前操作结束。"))
        actions.check_current(self.session, captured)
        cancelled = Event()
        self._dialog_cancelled = cancelled
        self.controller.busy = True
        outcome = {}
        try:
            self.window.show_error("")
            self.window.set_processing_state(True, message=message)
            yield cancelled, outcome
        finally:
            self._dialog_cancelled = None
            self.controller.busy = False
            self.window.set_processing_state(
                False, message=tr("相对处理已停止。") if cancelled.is_set() else outcome.get("message", ""),
            )
            self.controller.processing.flush_pending()

    def _launch(self, captured, message, operation, complete):
        actions.check_current(self.session, captured)
        self.controller.busy = True
        self.window.show_error("")
        self.window.set_processing_state(True, message=message)
        self.worker = RelativeWorker(operation, complete, captured, message, self)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    @QtCore.pyqtSlot(str, int, int)
    def _progress(self, message, done, total):
        if self.worker is not None and self.sender() is self.worker and not self.worker.cancelled.is_set():
            self.window.set_processing_state(True, done, total, message=message)

    @QtCore.pyqtSlot()
    def cancel(self):
        if self.worker is not None:
            self.worker.cancelled.set()
        elif self._dialog_cancelled is not None:
            self._dialog_cancelled.set()
        else:
            return
        self.window.set_processing_state(True, message=tr("正在停止，等待当前相对处理步骤结束…"), stopping=True)

    @QtCore.pyqtSlot()
    def _finished(self):
        worker = self.worker
        if worker is None or self.sender() is not worker:
            return
        worker.wait()
        message = ""
        try:
            actions.check_current(self.session, worker.captured)
            if worker.error and not worker.cancelled.is_set():
                raise ValueError(worker.error)
            if worker.result is None or (worker.cancelled.is_set() and not isinstance(worker.result, Path)):
                message = worker.error or tr("相对处理已停止。")
            else:
                message = worker.complete(worker.result) or ""
        except Exception as error:
            self.window.show_error(str(error))
        finally:
            if self.worker is worker:
                self.worker = None
                self.controller.busy = False
                self.window.set_processing_state(False, message=message)
                self.controller.processing.flush_pending()
            worker.deleteLater()

    def edit_stars(self, source_id):
        try:
            captured = self._capture()
            source = actions.source_for(captured[2], source_id)
            reference = actions.reference_for(captured[2])
            backend = RelativeBackend(self.session._backend)
            self._launch(captured, tr("正在读取星点配对预览…"),
                         lambda cancelled, progress: backend.images(source, reference, cancelled),
                         lambda data: self._stars_dialog(captured, backend, source, data))
        except Exception as error:
            self.window.show_error(str(error))

    def _stars_dialog(self, captured, backend, source, data):
        record = captured[2].get("meteorcraft_ui", {}).get("selected_reference", {})
        chart = None
        if record.get("flavor") == "desktop_stitch" or record.get("external_chart"):
            from meteor_align.stitch_meteor import geometry
            chart, _, _ = geometry(record)
        dialog = StarPairsDialog(self.window, backend, source, data, chart=chart)
        try:
            if dialog.exec_() == W.QDialog.Accepted and dialog.adopt.isEnabled() and not self.worker.cancelled.is_set():
                actions.manual_result(self.session, captured, source["id"], dialog.binding, dialog.points, dialog.sizes)
                self.controller._refresh()
                return tr("已采用人工星点定位，请保存工程。")
        finally:
            dialog.deleteLater()

    def review_stitch(self, source_id, candidate_id=""):
        from meteor_align import stitch_meteor
        from .ui.relative_tools import StitchReviewDialog
        try:
            captured = self._capture()
            project = captured[2]
            reference = actions.reference_for(project)
            backend = RelativeBackend(self.session._backend)
            page = self.window._meteors
            record = project["meteorcraft_ui"]["selected_reference"]
            chart, _, deps = stitch_meteor.geometry(record)
            identity = stitch_meteor.base_identity(record, chart, deps)

            def load_source(key):
                actions.check_current(self.session, captured)
                source = actions.source_for(captured[2], key)
                binding = backend.project.binding(source["path"], reference)
                if not stitch_meteor.current_alignment(source, binding, identity):
                    raise ValueError(tr("定位依据已变化，请重新进行星点对齐。"))
                return source

            def commit(key, rows):
                nonlocal captured
                updated = deepcopy(captured[2])
                source = actions.source_for(updated, key)
                source["stitch_alignment"]["candidates"] = rows
                signatures = {r[0]: r for r in [*deps, *source["binding"][1:]]}
                with self.session.edit():
                    actions.apply(self.session, captured, updated, signatures)
                captured = actions.capture(self.session)
                self.controller._refresh()

            dialog = StitchReviewDialog(self.window, backend, reference, (source_id, candidate_id),
                                        load_source, commit, page.stitch_review_state)
            try:
                if dialog.exec_() == W.QDialog.Accepted:
                    if page.dialog.isVisible():
                        page.dialog.reject()
                    page.show_source()
                    page.select(*dialog.target)
                    if dialog.group_complete:
                        anchor = page.inspector.action if page.inspector.action.isVisible() else page.compact_action
                        W.QToolTip.showText(anchor.mapToGlobal(anchor.rect().center()), tr("流星检查已完成"), anchor)
            finally:
                dialog.deleteLater()
        except (KeyError, OSError, ValueError, actions.ProjectError) as error:
            self.window.show_error(str(error))

    def _formal_pair(self):
        from meteor_align.formal_meteor_export import export_pair, plan_export
        from .ui.stitch_export_dialog import StitchExportDialog
        current = self._capture()
        folder = W.QFileDialog.getExistingDirectory(self.window, tr("选择正式双图保存目录"), str(current[1].parent))
        if not folder:
            return
        plan = plan_export(current[2], folder)
        dialog = StitchExportDialog(plan.native_size, self.window, composition=plan.composition,
                                    default_directory=folder, pair_plan=plan)
        try:
            if dialog.exec_() != W.QDialog.Accepted:
                return
            options, work = dialog.options(), dialog.work_parent
        finally:
            dialog.deleteLater()
        self._launch(current, tr("正在准备正式流星双图…"),
                     lambda cancelled, progress: export_pair(plan, options, folder, work, progress, cancelled),
                     lambda result: tr("正式流星双图已导出至 {result}", result=result))

    def _show_stitch_export(self, folder):
        show_report(self.window, tr("流星小样已导出"), str(folder))
        return tr("透明层与合成图已导出。")

    def restore(self, source_id):
        try:
            captured = self._capture()
            actions.source_for(captured[2], source_id)
            with self._reserve_dialog(captured, tr("正在确认恢复自动匹配…")) as (cancelled, outcome):
                answer = W.QMessageBox.question(
                    self.window, tr("恢复自动匹配"),
                    tr("清除当前相对映射。人工对应点和选区保留。若该素材是本组参考图，组员也需重新相对匹配。"),
                    W.QMessageBox.Yes | W.QMessageBox.Cancel, W.QMessageBox.Cancel,
                )
                if answer == W.QMessageBox.Yes and not cancelled.is_set():
                    actions.restore_automatic(self.session, captured, source_id)
                    self.controller._refresh()
                    outcome["message"] = tr("已恢复自动匹配，请重新匹配当前组并保存工程。")
        except Exception as error:
            self.window.show_error(str(error))

    def edit_group(self, source_id):
        try:
            captured = self._capture()
            project = captured[2]
            group, members = {}, []
            if source_id:
                group_id = actions.source_for(project, source_id).get("group_id", "ungrouped")
                group = next(row for row in project["groups"] if row["id"] == group_id)
                members = [row for row in project["sources"] if row.get("group_id", "ungrouped") == group_id]
            with self._reserve_dialog(captured, tr("正在编辑同镜头分组…")) as (cancelled, _):
                dialog = GroupDialog(self.window, group, members)
                try:
                    if dialog.exec_() == W.QDialog.Accepted and not cancelled.is_set():
                        actions.group_edit(self.session, captured, group.get("id"), dialog.values())
                        self.controller._refresh()
                finally:
                    dialog.deleteLater()
        except Exception as error:
            self.window.show_error(str(error))

    def move(self, ids):
        try:
            captured = self._capture()
            groups = captured[2]["groups"]
            labels = [f"{index}. {group['name']}" for index, group in enumerate(groups, 1)]
            with self._reserve_dialog(captured, tr("正在选择目标分组…")) as (cancelled, _):
                choice, confirmed = W.QInputDialog.getItem(
                    self.window, tr("移动素材到组"), tr("选择目标组。移动后相关相对映射需要重新计算。"),
                    labels, 0, False,
                )
                if confirmed and not cancelled.is_set():
                    actions.move(self.session, captured, ids, groups[labels.index(choice)]["id"])
                    self.controller._refresh()
        except Exception as error:
            self.window.show_error(str(error))

    def solve(self, source_id):
        try:
            captured = self._capture()
            group_id = None
            if source_id:
                group_id = actions.source_for(captured[2], source_id).get("group_id", "ungrouped")
            processed_ids = []
            self._launch(captured, tr("正在计算相对映射…"),
                         lambda cancelled, progress: actions.solve(self.session, captured, group_id, cancelled, progress,
                                                                   processed_ids=processed_ids, counted=progress),
                         lambda result: self._solve_result(captured, result, processed_ids))
        except Exception as error:
            self.window.show_error(str(error))

    def _solve_result(self, captured, result, processed_ids):
        project, dependencies, outcomes = result
        actions.apply(self.session, captured, project, dependencies)
        self.controller._refresh()
        if processed_ids and self.window.current_page == "meteors":
            self.window._meteors.select(processed_ids[0])
        header = tr("误差以所选底图的像素计。")
        record = project.get("meteorcraft_ui", {}).get("selected_reference") or {}
        from meteor_align.external_panorama import verified_chart
        if record.get("flavor") == "external" and (chart := verified_chart(record)):
            names = {0: tr("直线投影"), 1: tr("圆柱投影"), 2: tr("等距柱状展开"), 4: tr("立体投影"),
                     5: tr("墨卡托"), 6: tr("横轴墨卡托")}
            quality = chart["verification"]
            header = (tr("外部全景 · {v0}\n底图留出星 {v1} 颗 · 中位误差 {v2:.2f} px · P95 {v3:.2f} px", v0=names[chart['kind']], v1=quality['holdout_stars'], v2=quality['holdout_median_px'], v3=quality['holdout_p95_px']))
        show_report(self.window, tr("星点匹配结果"), header + "\n\n"
                    + "\n".join(f"{source_id} · {outcome}" for source_id, outcome in outcomes))
        return tr("相对匹配已结束，请检查结果并保存工程。")

    def preview(self, source_id, mode, title):
        try:
            captured = self._capture()
            self._launch(captured, tr("正在读取相对映射预览…"),
                         lambda cancelled, progress: actions.preview(
                             self.session, captured, source_id, mode, cancelled, progress,
                         ), lambda result: self._show_preview(title, result))
        except Exception as error:
            self.window.show_error(str(error))

    def _show_preview(self, title, result):
        pixels, ids, signatures = result
        check_dependencies(self.session._backend, signatures)
        dialog = RelativePreviewDialog(self.window, title, pixels, ids)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def export(self):
        try:
            captured = self._capture()
            self._launch(captured, tr("正在检查相对图层输出…"),
                         lambda cancelled, progress: actions.inspect(self.session, captured, cancelled, progress),
                         lambda result: self._confirm_export(captured, result))
        except Exception as error:
            self.window.show_error(str(error))

    def _confirm_export(self, captured, inspected):
        dialog = ExportDialog(self.window, inspected)
        try:
            if dialog.exec_() != W.QDialog.Accepted or self.worker.cancelled.is_set():
                return
            mode, allow_clip = dialog.mode.currentData(), dialog.clip.isChecked()
        finally:
            dialog.deleteLater()
        where = W.QFileDialog.getExistingDirectory(self.window, tr("选择相对 TIFF 输出位置"), str(captured[1].parent))
        if where and not self.worker.cancelled.is_set():
            self._launch(captured, tr("正在导出相对 TIFF 图层…"),
                         lambda cancelled, progress: actions.export(
                             self.session, captured, inspected, where, mode, allow_clip, cancelled, progress,
                         ), self._export_done)

    def _export_done(self, path):
        show_report(self.window, tr("已导出相对图层"), str(path))
        return tr("相对 TIFF 图层已导出。")
