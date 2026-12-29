"""Project lifecycle controller. Widgets never write project files."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

from .qt_runtime import prepare_qt
from PyQt6 import QtCore, QtGui, QtWidgets

from .application.ha import adopted_record, shared_state
from .application.session import ProjectError, ProjectSession
from .application.material_tasks import MaterialPreviewThread, MaterialScanThread
from .ui.dialogs import NewProjectDialog, UnsavedChangesDialog
from .ui.item_hover import HoverMenu
from .ui.motion import highlight
from .ui.theme import apply_theme
from .ui.appearance import saved_theme
from .ui.window import MainWindow

from .processing import ProcessingController
from .meteors import MeteorController
from .exports import ExportController
from .stitching import StitchController
from .tasks import TaskController
from .settings import SettingsController
from .recovery import RecoveryController
from .reference_actions import install as install_reference_actions
from .reference_calibration import install as install_reference_calibration
from .relative_tools import install as install_relative_tools


class ProjectController(QtCore.QObject):
    def __init__(self, session: ProjectSession, window: MainWindow):
        super().__init__(window)
        self.session = session
        self.window = window
        self._first_save = None
        self._busy = False
        self._import_thread = None
        self._preview_thread = None
        self._preview_request = None
        self._shown_material_token = None
        self._import_report = None
        window.new_requested.connect(self.new_project)
        window.open_requested.connect(self.choose_project)
        self._pending_snapshot_save = None
        window.save_requested.connect(self._request_manual_save)
        window.save_as_requested.connect(self.choose_save_as)
        window.history_requested.connect(self.history_step)
        window.remove_materials_requested.connect(self.remove_material_selection)
        window.relink_material_requested.connect(self.relink_material_selection)
        window._materials.relink_folder_action.triggered.connect(self.relink_material_folder)
        window.home_requested.connect(self.return_home)
        window.page_requested.connect(self.page_changed)
        window._ha.adoption_requested.connect(self._apply_ha)
        window._ha.panorama_requested.connect(lambda: window._navigate("panorama"))
        window._ha.export_requested.connect(lambda: window._navigate("export"))
        window._ha.skip_requested.connect(lambda: window._navigate("meteors"))
        window._ha.import_requested.connect(lambda paths: self.import_materials(paths, "ha"))
        window._ha.state_changed.connect(self._save_ha_state)
        window.import_materials_requested.connect(self.choose_materials)
        window.import_material_files_requested.connect(self.import_materials)
        window.cancel_import_requested.connect(self.cancel_import)
        window.material_enabled_requested.connect(self.set_material_enabled)
        window.material_usage_requested.connect(self.set_material_usage)
        window.material_preview_requested.connect(self.request_material_preview)
        self.processing = ProcessingController(self)
        window._ha.busy_changed.connect(self._ha_busy_changed)
        self.reference_actions = install_reference_actions(self)
        self._refresh_reference_calibration = install_reference_calibration(self)
        self.relative_tools = install_relative_tools(self)
        self.window._materials.manage_menu.addAction("查看上次导入报告…", self.show_last_import_report)
        empty = self.window._materials.empty
        empty.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        empty.customContextMenuRequested.connect(lambda point: self._import_report_menu(empty, point))
        empty.setToolTip("右键查看上次导入报告。")
        self.meteors = MeteorController(self)
        self.exports = ExportController(self)
        self.tasks = TaskController(self)
        self.stitching = StitchController(self)
        self.settings = SettingsController(self)
        self.recovery = RecoveryController(self)
        table = self.window._materials.table
        table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(self._material_menu)
        self._thumbnail_timer = QtCore.QTimer(self)
        self._thumbnail_timer.setSingleShot(True)
        self._thumbnail_timer.setInterval(85)
        self._thumbnail_timer.timeout.connect(self._start_visible_thumbnail)
        self.window._materials.visible_thumbnail_requested.connect(self._thumbnail_timer.start)
        self.recovery.finished.connect(self._thumbnail_timer.start)
        self.recovery.finished.connect(self._finish_manual_save)
        self.recovery.finished.connect(self.stitching.resume_preview_click)
        self._recovery_to_retire = None
        # Finish the first ignored closeEvent before asking to close again.
        # Re-entering QWidget.close() inside closeEvent is suppressed by Qt.
        window.close_requested.connect(self.request_close, QtCore.Qt.ConnectionType.QueuedConnection)
        window.show_home()

    @property
    def busy(self) -> bool:
        return self._busy or self.window._ha.busy

    @busy.setter
    def busy(self, value: bool):
        self._busy = value
        self.window._ha.setEnabled(not value)
        self.window._ha.inspector.setEnabled(not value)
        self._refresh_history()

    def _refresh_history(self):
        self.window.set_history_state(self.session.can_undo and not self._busy,
                                      self.session.can_redo and not self._busy)

    def _ha_busy_changed(self, busy):
        if not busy:
            self.processing.flush_pending()

    def history_step(self, redo=False):
        if (self.busy or self.tasks.running or self.recovery.running or self.meteors.running
                or self.exports.pending or self.reference_actions.sky_masks.worker
                or self.window._meteors.block_manual_draft()):
            return
        try:
            if self.session.history_step(redo=redo):
                opposite = self.window.undo_button if redo else self.window.redo_button
                available = opposite.isEnabled()
                self._refresh()
                if not available and opposite.isEnabled():
                    highlight(opposite)
        except (ValueError, ProjectError) as error:
            self.window.show_error(str(error))

    def _apply_ha(self, effect):
        previous = self.window._ha._adoption
        try:
            self.session.set_ha_adoption(effect)
        except (ValueError, OSError, ProjectError) as error:
            self.window.show_error(str(error))
            return
        self._refresh()
        if effect:
            self.window._navigate("meteors")
            if previous != effect and self.window.current_page == "meteors":
                self.window._meteors.confirm_base_adoption()
        elif previous:
            self.window._ha.confirm_base_adoption()

    def _save_ha_state(self, state):
        if self.session.path:
            if self.session.set_ha_state(state):
                project = self.session.project
                self.window.set_materials(project)
                self.stitching.refresh(project)
            self.exports.refresh()
            self.window.set_save_state(self.session.dirty)
            self._refresh_history()

    def _refresh(self) -> None:
        if self.session.path is None:
            self.window.show_home()
            return
        project = self.session.project or {}
        self.window.show_project(
            self.session.name, str(self.session.path), self.session.dirty,
            page=self.session.last_page,
            source_count=len(project.get("sources", [])),
        )
        if self._shown_material_token != self.session.material_token:
            self._close_import_report()
            self.window.reset_materials()
            self._preview_request = None
            self._shown_material_token = self.session.material_token
            self.meteors.reset()
            self.exports.reset()
        self.window.set_materials(project)
        metadata = project.get("meteorcraft_ui") or {}
        stitch = adopted_record(project)
        if stitch:
            stitch["_project_path"] = str(self.session.path)
            from meteor_align.target_sky import matches
            if matches(project):
                stitch["_sky_mask"] = metadata["target_sky_mask"]
        self.window._ha.set_context(self.session.path, shared_state(project), stitch, files_dir=self.session.files_dir)
        target = metadata.get("selected_reference")
        self.window._ha.set_adoption_context(target, metadata.get("ha_adoption"))
        self.stitching.refresh(project)
        self.meteors.refresh(project)
        self.exports.refresh()
        self.tasks.bind()
        self.reference_actions.refresh()
        self._refresh_reference_calibration()
        self._refresh_history()

    def _may_leave(self) -> bool:
        if self.window._meteors.block_manual_draft():
            return False
        if self.busy:
            self.window.show_error("当前任务仍在运行，请等待结束后再离开工程。")
            return False
        if self.tasks.running:
            self.window.show_error("恢复资料仍在检查，请等待结束后再离开工程。")
            return False
        if self._preview_thread is not None:
            self.window.show_error("照片预览仍在读取，请等待结束后再离开工程。")
            return False
        if self.meteors.running or self.meteors.pending is not None:
            self.window.show_error("流星预览仍在读取，请等待结束后再离开工程。")
            return False
        if self.exports.pending:
            self.window.show_error("输出检查或预览仍在等待处理，请完成后再离开工程。")
            return False
        self._recovery_to_retire = None
        if not self.session.dirty:
            return True
        choice = UnsavedChangesDialog(self.window).exec()
        if choice == UnsavedChangesDialog.SAVE:
            return self.save()
        if choice == UnsavedChangesDialog.DISCARD:
            self._recovery_to_retire = self.session.recovery_retirement()
            return True
        return False

    def _take_recovery_retirement(self):
        token, self._recovery_to_retire = self._recovery_to_retire, None
        return token

    @QtCore.pyqtSlot(str)
    def choose_materials(self, purpose: str) -> None:
        if self.busy or self.session.path is None:
            return
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self.window, {"base": "导入底图照片", "ha": "导入 Hα 照片", "meteor": "导入流星照片"}[purpose],
            str(self.session.path.parent), "TIFF 照片 (*.tif *.tiff)",
        )
        if paths:
            self.import_materials(paths, purpose)

    def import_materials(self, paths, purpose: str) -> bool:
        if self.busy or self.session.path is None or not paths:
            return False
        if purpose not in ("base", "ha", "meteor"):
            self.window.show_error("请选择素材用途。")
            return False
        try:
            self.tasks.begin("import")
        except Exception as error:
            self.window.show_error(str(error))
            return False
        self.busy = True
        worker = MaterialScanThread(
            self.session, paths, purpose, self.session.material_token, self,
        )
        self._import_thread = worker
        worker.progress.connect(self._import_progress)
        worker.finished.connect(self._import_finished)
        self.window.set_import_state(True, 0, len(worker.paths), "正在检查 TIFF 素材…")
        self.window.show_error("")
        worker.start()
        return True

    @QtCore.pyqtSlot(int, int, str)
    def _import_progress(self, done: int, total: int, message: str) -> None:
        worker = self._import_thread
        if worker is not None:
            stopping = worker.cancelled.is_set()
            self.tasks.progress(done, total, message, stopping)
            self.window.set_import_state(
                True, done, total, "正在停止，本批次不会加入工程…" if stopping else message,
                stopping=stopping,
            )

    @QtCore.pyqtSlot()
    def cancel_import(self) -> None:
        if self._import_thread is not None:
            self._import_thread.cancelled.set()
            self.tasks.progress(0, 0, "正在停止，本批次不会加入工程…", True)
            self.window.set_import_state(
                True, message="正在停止，本批次不会加入工程…", stopping=True,
            )

    @QtCore.pyqtSlot()
    def _import_finished(self) -> None:
        worker = self._import_thread
        if worker is None or self.sender() is not worker:
            return
        # finished can precede OS thread-local cleanup; wait only after finished.
        worker.wait()
        self._import_thread = None
        self.busy = False
        message = "导入已取消，本批次未加入工程。"
        issues = []
        applied = False
        affected_ids = []
        state = "cancelled"
        try:
            if worker.cancelled.is_set():
                pass
            elif worker.error:
                raise ProjectError(worker.error)
            else:
                report = self.session.apply_material_import(
                    worker.result, worker.purpose, worker.token,
                )
                applied = True
                state = "completed" if not report.get("cancelled") else "cancelled"
                issues = report.get("issues", [])
                if not report.get("cancelled"):
                    affected_ids = report["affected_ids"]
                    message = (
                        f"新增 {report['added']} 张 · 共用 {report['shared']} 张 · "
                        f"重复 {report['duplicates']} 张 · 未导入 {len(issues)} 项"
                    )
            self._refresh()
        except Exception as error:
            state = "failed"
            message = "导入检查已结束，但界面更新失败。" if applied else "导入失败，本批次未加入工程。"
            self.window.show_error(f"{message}\n{error}")
        finally:
            self.tasks.finish({"state": state, "message": message})
            self.window.set_import_state(False, message=message)
            worker.deleteLater()
        if state == "completed" and affected_ids:
            self.window._materials.import_completed(worker.purpose, affected_ids)
        if issues:
            self._show_import_issues(issues)
        if (state == "completed" and affected_ids and worker.purpose == "meteor"
                and self.window.current_page != "meteors"):
            self.processing.flow.classify_import(worker.purpose, affected_ids)
        QtCore.QTimer.singleShot(0, self.meteors.flush)
        QtCore.QTimer.singleShot(0, self.exports.flush)

    def _show_import_issues(self, issues, title="未导入的素材", caption_text="以下文件未加入工程；原文件保持不变。") -> None:
        self._close_import_report()
        dialog = QtWidgets.QDialog(self.window)
        dialog.setWindowTitle(title)
        dialog.resize(640, 360)
        layout = QtWidgets.QVBoxLayout(dialog)
        caption = QtWidgets.QLabel(caption_text)
        caption.setWordWrap(True)
        layout.addWidget(caption)
        details = QtWidgets.QPlainTextEdit()
        details.setReadOnly(True)
        details.setPlainText("\n\n".join(
            f"{item.get('path', '')}\n{item.get('reason', '无法导入')}" for item in issues
        ))
        layout.addWidget(details)
        close = QtWidgets.QPushButton("关闭")
        close.clicked.connect(dialog.close)
        layout.addWidget(close, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        self._import_report = dialog
        dialog.show()

    def _close_import_report(self) -> None:
        if self._import_report is not None:
            self._import_report.close()
            self._import_report.deleteLater()
            self._import_report = None

    @QtCore.pyqtSlot(str, str, bool)
    def set_material_enabled(self, source_id: str, purpose: str, enabled: bool) -> None:
        if self.busy:
            return
        try:
            self.session.set_material_enabled(source_id, purpose, enabled)
            self._refresh()
        except ProjectError as error:
            self.window.show_error(str(error))

    @QtCore.pyqtSlot(str, str)
    def set_material_usage(self, source_id: str, usage: str) -> None:
        if self.busy:
            return
        try:
            self.session.set_material_usage(source_id, usage)
            self._refresh()
        except ProjectError as error:
            self.window.show_error(str(error))

    @QtCore.pyqtSlot(str)
    def request_material_preview(self, source_id: str) -> None:
        project = self.session.project or {}
        source = next((item for item in project.get("sources", []) if item.get("id") == source_id), None)
        if source is None:
            self._preview_request = None
            return
        self._preview_request = (self.session.material_token, source_id, source.get("path", ""))
        # Only one full-image decode at a time; rapidly selected rows replace the pending request.
        if self._preview_thread is None:
            self._start_material_preview()

    def _start_visible_thumbnail(self):
        if self.busy or self._preview_thread is not None or self._preview_request is not None:
            return
        page = self.window._materials
        material = page.next_visible_thumbnail()
        if material is None:
            return
        token = self.session.material_token
        if token is None or token is not self._shown_material_token:
            return
        page.model.set_thumbnail_pending(material)
        self._start_material_preview((token, material.source_id, material.path))

    def _start_material_preview(self, request=None) -> None:
        request = request or self._preview_request
        if request is None:
            return
        worker = MaterialPreviewThread(self.session, request, self)
        self._preview_thread = worker
        worker.finished.connect(self._preview_finished)
        worker.start()

    @QtCore.pyqtSlot()
    def _preview_finished(self) -> None:
        worker = self._preview_thread
        if worker is None or self.sender() is not worker:
            return
        worker.wait()
        self._preview_thread = None
        current = self._preview_request
        token, source_id, path = worker.request
        if self.session.material_token is token:
            if current == worker.request:
                self._preview_request = None
                self.window.set_material_preview(source_id, worker.image, worker.error)
            else:
                self.window._materials.set_visible_thumbnail(source_id, path, worker.image, worker.error)
        worker.deleteLater()
        if self._preview_request is not None:
            self._start_material_preview()
        else:
            self._start_visible_thumbnail()

    def remove_material_selection(self) -> None:
        page = self.window._materials
        if self.busy or self.session.path is None:
            return
        source_ids = page.selected_material_ids()
        if not source_ids or page._purpose not in ("base", "ha", "meteor"):
            return
        purpose = page._purpose
        entries = {item.source_id: item.name for item in page.model.rows}
        listing = "\n".join(entries[item] for item in source_ids[:10])
        if len(source_ids) > 10:
            listing += f"\n……共 {len(source_ids)} 张"
        scope = {"base": "底图照片", "ha": "Hα 照片", "meteor": "流星照片"}[purpose]
        answer = QtWidgets.QMessageBox.question(
            self.window, "移出所选素材",
            f"从{scope}中移出所选 {len(source_ids)} 张照片？\n\n{listing}\n\n"
            "共用素材仍保留另一用途及选区，只有当前用途的素材会移出工程。磁盘原片保持不变。",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No, QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes or self.busy:
            return
        try:
            self.session.remove_from_material_purpose(source_ids, purpose)
            self._refresh()
        except ProjectError as error:
            self.window.show_error(str(error))

    def relink_material_selection(self) -> None:
        page = self.window._materials
        ids = page.selected_material_ids()
        if self.busy or self.session.path is None or len(ids) != 1:
            return
        material = next(item for item in page.model.rows if item.source_id == ids[0])
        token = self.session.material_token
        target, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, f"选择 {material.name}，并查找同目录缺失素材", str(Path(material.path).parent),
            "TIFF 照片 (*.tif *.tiff)",
        )
        self._scan_relinks(material.source_id, target, token)

    def relink_material_folder(self):
        if self.busy or not self.session.path:
            return
        token = self.session.material_token
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self.window, "查找全工程缺失素材（含子文件夹）", str(self.session.path.parent),
        )
        self._scan_relinks(None, folder, token)

    def _scan_relinks(self, source_id, target, token):
        if not target or self.busy or token is not self.session.material_token:
            return
        if self.recovery._start(lambda: self.session.plan_material_relink(source_id, target),
                                self._confirm_relinks, loading=True):
            self.window.set_loading(True, "正在查找并核对缺失素材…")

    def _confirm_relinks(self, plan, error):
        if error:
            self.window.show_error(error)
            return
        if not plan.matches:
            if plan.issues:
                self._show_import_issues(plan.issues, "未匹配的素材", "没有可自动关联的照片，请核对路径或单独选择原照片。")
            else:
                self.window.show_error("没有需要重关联的素材。")
            return
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Question, "确认重关联照片",
                                   f"可重关联 {len(plan.matches)} 张，未匹配 {len(plan.issues)} 张。",
                                   QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No, self.window)
        box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.No)
        message = "请在详细信息中核对新旧路径，确认照片内容、方向和裁剪一致。"
        if plan.moves:
            message += f"\n{len(plan.moves)} 张与工程记录相符，将复用匹配的底图和配准结果。"
        if len(plan.matches) > len(plan.moves):
            message += "\n其余照片保留原片选区和 Hα 手工点位，受影响的结果需重新定位或配准。"
        box.setInformativeText(message)
        details = [f"{old}\n→ {updates['path']}" for old, updates, _ in plan.matches.values()]
        details.extend(f"{row['path']}\n未匹配 · {row['reason']}" for row in plan.issues)
        box.setDetailedText("\n\n".join(details))
        if box.exec() != QtWidgets.QMessageBox.StandardButton.Yes or self.busy:
            return
        try:
            if self.session.apply_material_relink(plan):
                self._refresh()
                if plan.issues:
                    self._show_import_issues(plan.issues, "未匹配的素材",
                                             f"已重关联 {len(plan.matches)} 张。以下 {len(plan.issues)} 张保留原路径。")
        except ProjectError as error:
            self.window.show_error(str(error))

    def choose_save_as(self) -> None:
        if self.session.path is None or self.window._meteors.block_manual_draft():
            return
        if (self.busy or self.tasks.running or self._preview_thread is not None
                or self.meteors.running or self.meteors.pending is not None or self.exports.pending):
            self.window.show_error("当前工程任务仍在运行，暂不能另存。")
            return
        source = self.session.path
        suggested = source.with_name(source.stem + "-副本.mcproj")
        target, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.window, "另存项目", str(suggested), "MeteorCraft 工程 (*.mcproj)",
            options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite,
        )
        if not target:
            return
        was_dirty = self.session.dirty
        def finished(retirement, error):
            if error:
                self.window.show_error(f"无法另存项目：{error}")
                return
            self._first_save = None
            self._refresh()
            self.window.set_save_state(False, datetime.now().strftime("%H:%M"), confirmed_change=was_dirty)
            self.recovery.retire(retirement)

        if self.recovery._start(lambda: self.session.save_as(target), finished, loading=True):
            self.window.set_loading(True, "正在保存工程副本…")

    def _material_menu(self, point):
        page = self.window._materials
        if self.busy:
            return
        index = page.table.indexAt(point)
        if not index.isValid():
            self._import_report_menu(page.table.viewport(), point)
            return
        if not page.table.selectionModel().isSelected(index):
            page.table.setCurrentIndex(index)
        menu = HoverMenu(page)
        menu.addAction(page.remove_materials_action)
        material = page.model.rows[index.row()]
        if not Path(material.path).is_file():
            if len(page.selected_material_ids()) == 1:
                relink = HoverMenu(page.relink_material_action.text(), menu)
                relink.addAction("选择文件并关联同目录素材…", self.relink_material_selection)
                relink.addAction(page.relink_folder_action)
                menu.addMenu(relink)
            else:
                menu.addAction(page.relink_folder_action)
        menu.exec(page.table.viewport().mapToGlobal(point))

    def _import_report_menu(self, widget, point):
        menu = HoverMenu(widget)
        menu.addAction("查看上次导入报告…", self.show_last_import_report)
        menu.exec(widget.mapToGlobal(point))

    def show_last_import_report(self):
        project = self.session.project or {}
        report = project.get("meteorcraft_ui", {}).get("last_import_report", {})
        if not report and isinstance(project.get("import_report"), dict):
            old = project["import_report"]
            report = {"added": old.get("imported", 0), "issues": [
                {"path": item.get("name", ""), "reason": item.get("reason", "")}
                for item in old.get("skipped", []) if isinstance(item, dict)
            ]}
        caption = (f"新增 {report.get('added', 0)} 张 · 共用 {report.get('shared', 0)} 张 · "
                   f"重复 {report.get('duplicates', 0)} 张") if report else "此工程尚无已记录的导入报告。"
        self._show_import_issues(report.get("issues", []), title="上次导入报告", caption_text=caption)

    @QtCore.pyqtSlot()
    def new_project(self) -> None:
        if not self._may_leave():
            return
        token = self._take_recovery_retirement()
        folder = str(self.session.path.parent) if self.session.path else str(Path.home() / "Pictures")
        dialog = NewProjectDialog(self.window, default_directory=folder)

        def create(name: str, directory: str) -> None:
            try:
                self.session.create(name, directory)
                self._first_save = (self.session.path if name == "未命名项目" and Path(directory) == Path(folder) else None)
            except ProjectError as error:
                dialog.set_error(str(error))
                return
            dialog.accept()
            self._refresh()
            self.recovery.retire(token)

        dialog.create_requested.connect(create)
        dialog.exec()

    @QtCore.pyqtSlot()
    def choose_project(self) -> None:
        self.recovery.choose_open()

    def choose_project_file(self) -> None:
        folder = str(self.session.path.parent) if self.session.path else str(Path.home() / "Pictures")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.window, "打开项目", folder, "MeteorCraft 工程 (*.mcproj)")
        if path:
            self.open_project(path)

    def open_project(self, path: str | Path) -> bool:
        if not self._may_leave():
            return False
        token = self._take_recovery_retirement()
        previous = self.session.material_token
        self.busy = True
        self.window.set_loading(True)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.session.open(path)
            self._first_save = None
        except ProjectError as error:
            self.window.show_error(f"无法打开项目：{error}")
            return False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.window.set_loading(False)
            self.busy = False
        self._refresh()
        if self.session.material_token is not previous:
            self.recovery.retire(token)
        return True

    @QtCore.pyqtSlot()
    def _request_manual_save(self):
        # Only defer an explicit Save click during a snapshot. Never defer a
        # synchronous save requested by the close/open confirmation dialog.
        if self.busy and self.recovery.capturing:
            revision = self.session.recovery_revision
            if revision is not None and self.session.path is not None:
                self._pending_snapshot_save = (self.session.path, revision)
                return
        self.save()

    def _finish_manual_save(self):
        expected, self._pending_snapshot_save = self._pending_snapshot_save, None
        if expected is None:
            return
        if (self.session.path, self.session.recovery_revision) != expected:
            if self.session.path == expected[0] and self.session.dirty:
                self.window.show_error("工程在快照期间有新变更，请重新保存。")
            return
        self.save()

    @QtCore.pyqtSlot()
    def save(self) -> bool:
        if self.window._meteors.block_manual_draft():
            return False
        if self.session.path is None:
            return False
        if self.busy:
            self.window.show_error("当前工程任务仍在运行，暂不能保存。")
            return False
        was_dirty = self.session.dirty
        try:
            if self._first_save == self.session.path:
                target, _ = QtWidgets.QFileDialog.getSaveFileName(
                    self.window, "保存项目", str(self.session.path), "MeteorCraft 工程 (*.mcproj)",
                    options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite)
                if not target:
                    return False
                from .application.project_package import package_path
                if package_path(Path(target)).resolve() != self.session.path:
                    self.recovery.retire(self.session.save_as(target))
                    self._refresh()
                else:
                    self.session.save()
                self._first_save = None
            else:
                self.session.save()
        except ProjectError as error:
            self.window.show_error(f"保存失败：{error}")
            return False
        self.window.set_save_state(False, datetime.now().strftime("%H:%M"), confirmed_change=was_dirty)
        return True

    @QtCore.pyqtSlot(str)
    def page_changed(self, page: str) -> None:
        if self.session.path is None:
            return
        try:
            self.session.set_last_page(page)
        except ProjectError as error:
            self.window.show_error(str(error))
            return
        self.window.set_save_state(self.session.dirty)

    @QtCore.pyqtSlot()
    def return_home(self) -> None:
        if self._may_leave():
            self.recovery.retire(self._take_recovery_retirement(), self._return_home)

    def _return_home(self):
        self._close_import_report()
        self.session.close()
        self.tasks.bind()
        self.window.show_home()

    @QtCore.pyqtSlot()
    def request_close(self) -> None:
        if self._may_leave():
            self.recovery.retire(self._take_recovery_retirement(), self._close_window)

    def _close_window(self):
        if self.meteors.detail is not None:
            self.meteors.detail.stop()
            self.meteors.dialog_detail.stop()
        self.stitching.detail.stop()
        self.window._ha.detail.stop()
        self._thumbnail_timer.stop()
        self._close_import_report()
        self.session.close()
        self.window.allow_close = True
        self.window.close()


def run(session: ProjectSession, project: Path | None = None) -> int:
    from threading import Thread
    from meteor_align.formal_workspace import recover_workspaces

    Thread(target=recover_workspaces, name="panorama-workspace-recovery", daemon=True).start()
    prepare_qt()
    app = QtWidgets.QApplication([sys.argv[0]])
    app.setApplicationName("MeteorCraft")
    from . import __version__
    app.setApplicationVersion(__version__)
    apply_theme(app, saved_theme())
    icon = Path(__file__).parent / "assets" / "meteorcraft-icon.svg"
    app.setWindowIcon(QtGui.QIcon(str(icon)))
    window = MainWindow()
    controller = ProjectController(session, window)
    app.aboutToQuit.connect(session.close)
    if app.platformName() == "windows":
        # Let Windows UI Automation finish pending close notifications while
        # Qt's COM apartment is still servicing messages. Never block closeEvent.
        app.setQuitOnLastWindowClosed(False)
        app.lastWindowClosed.connect(lambda: QtCore.QTimer.singleShot(100, QtCore.QCoreApplication.quit))
    window.show()
    if project is not None:
        QtCore.QTimer.singleShot(0, lambda: controller.open_project(project))
    try:
        return app.exec()
    finally:
        # Release the widget tree while the application and its platform plugin still exist.
        window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
