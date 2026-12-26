"""The MeteorCraft home screen and project workspace."""

from meteor_align.i18n import language, tr
from pathlib import Path
import sys
from PyQt5.QtCore import QEvent, QPoint, QSettings, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QKeySequence
from PyQt5.QtWidgets import (
    QBoxLayout, QButtonGroup, QGraphicsDropShadowEffect, QGraphicsView, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QPushButton, QShortcut, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import diagnostics
from .export import ExportPage
from .frameless import NativeFrame, WindowControls
from .ha import HaPage
from .home_motion import HomeBrand
from .import_dialog import ImportMaterialsDialog
from .materials import MaterialsPage, _can_preview_drop, _collect_dropped_tiffs
from .navigation_motion import ChromeTransition, NavigationMarker
from .meteors import MeteorPage
from .preparation import PanoramaPreparation
from .settings import SettingsPage
from .tasks import TasksPage
from .task_progress import TaskProgress
from .theme import TOKENS
from .widgets import (
    BRAND_ASSET, ErrorStripe, HomeBackdrop, HomeTile, NavigationButton, ProjectTitle, SaveStatus,
    bind_glyph, brand_pixmap, frame, label,
)
from .workflow_motion import MaterialDropOverlay


PAGES = {
    "materials": tr("素材"), "panorama": tr("全景底图"), "ha": tr("Hα 对齐与叠加"),
    "meteors": tr("流星处理"), "export": tr("检查与导出"), "settings": tr("设置与帮助"),
}


class MainWindow(QMainWindow):
    new_requested = pyqtSignal()
    open_requested = pyqtSignal()
    save_requested = pyqtSignal()
    save_as_requested = pyqtSignal()
    history_requested = pyqtSignal(bool)
    home_requested = pyqtSignal()
    page_requested = pyqtSignal(str)
    close_requested = pyqtSignal()
    import_materials_requested = pyqtSignal(str)
    import_material_files_requested = pyqtSignal(list, str)
    material_enabled_requested = pyqtSignal(str, str, bool)
    material_usage_requested = pyqtSignal(str, str)
    material_preview_requested = pyqtSignal(str)
    remove_materials_requested = pyqtSignal()
    relink_material_requested = pyqtSignal()
    cancel_import_requested = pyqtSignal()
    classify_materials_requested = pyqtSignal(str)
    review_classifications_requested = pyqtSignal(str)
    material_role_requested = pyqtSignal(str, str)
    cancel_processing_requested = pyqtSignal()
    meteor_detect_requested = pyqtSignal()
    meteor_adopt_requested = pyqtSignal()
    meteor_decision_requested = pyqtSignal(str, str, str)
    meteor_batch_decision_requested = pyqtSignal(str, str)
    meteor_parameters_requested = pyqtSignal(str, dict)
    meteor_preview_requested = pyqtSignal(str, str, str)
    export_settings_requested = pyqtSignal(dict)
    export_inspect_requested = pyqtSignal()
    export_preview_requested = pyqtSignal(str)
    export_run_requested = pyqtSignal()
    export_choose_directory_requested = pyqtSignal()
    export_open_directory_requested = pyqtSignal(str)
    export_navigation_requested = pyqtSignal(str)
    tasks_requested = pyqtSignal()
    task_resume_requested = pyqtSignal(str)
    task_directory_requested = pyqtSignal(str)
    task_reason_requested = pyqtSignal(str)
    recover_project_requested = pyqtSignal()
    settings_requested = pyqtSignal()
    settings_project_busy_changed = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self._frame = NativeFrame(self)
        self.allow_close = False
        self._current_page = "materials"
        self._project_path = ""
        self._project_name = ""
        self._drawer_open = False
        self._tasks_open = False
        self._settings_busy = False
        self._recovery_busy = False
        self._recovery_available = False
        self._active_task = None
        self._task_kind = ''
        self._history_available = (False, False)

        self.setWindowTitle("MeteorCraft")
        self.setWindowIcon(QIcon(str(BRAND_ASSET)))
        self.setMinimumSize(720, 550)
        self.resize(1280, 800)

        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._banner = self._build_banner()
        self._banner.setParent(root)
        self._screens = QStackedWidget()
        outer.addWidget(self._screens, 1)
        self.setCentralWidget(root)

        self._home = self._build_home()
        self._workspace = self._build_workspace()
        self._drop_overlay = self._build_drop_overlay()
        self.setAcceptDrops(True)
        self.progress_overlay = TaskProgress(self)
        self._screens.addWidget(self._home)
        self._screens.addWidget(self._workspace)

        self._shortcuts = {
            "new": QShortcut(QKeySequence(QKeySequence.New), self),
            "open": QShortcut(QKeySequence(QKeySequence.Open), self),
            "save_as": QShortcut(QKeySequence("Ctrl+Shift+S"), self),
            "undo": QShortcut(QKeySequence("Ctrl+Z"), self),
            "redo": QShortcut(QKeySequence("Ctrl+Y"), self),
            "redo_alt": QShortcut(QKeySequence("Ctrl+Shift+Z"), self),
            "save": QShortcut(QKeySequence(QKeySequence.Save), self),
            "discard_manual": QShortcut(QKeySequence(Qt.Key_Escape), self),
        }
        self._shortcuts["new"].activated.connect(self.new_requested.emit)
        self._shortcuts["open"].activated.connect(self.open_requested.emit)
        self._shortcuts["save_as"].activated.connect(self.save_as_requested.emit)
        for key in ("undo", "redo", "redo_alt"):
            self._shortcuts[key].activated.connect(lambda key=key: self._history_shortcut(key != "undo"))
        self._shortcuts["save"].activated.connect(self.save_requested.emit)
        self._shortcuts["discard_manual"].activated.connect(self._escape_workspace)
        self._loading = frame("panel")
        self._loading.setParent(root)
        loading_layout = QVBoxLayout(self._loading)
        loading_layout.addStretch()
        self._loading_message = label(tr("正在读取项目…"), "heading")
        loading_layout.addWidget(self._loading_message, 0, Qt.AlignCenter)
        loading_layout.addWidget(label(tr("请稍候"), "muted"), 0, Qt.AlignCenter)
        loading_layout.addStretch()
        self._loading.hide()
        self._native_caption = self._frame.install()
        self._home_bar.setVisible(self._native_caption)
        self._workspace_controls.setVisible(self._native_caption)
        self._geometry_settings = QSettings("MeteorCraft", "DesktopWindow") if self._native_caption else None
        if self._native_caption:
            from ..bootstrap import installed_runtime
            if installed_runtime():
                from meteor_align.storage import settings_home
                self._geometry_settings = QSettings(str(settings_home() / "window.ini"), QSettings.IniFormat)
        self._restore_placement = bool(self._geometry_settings)
        self.show_home()

    def showEvent(self, event):
        super().showEvent(event)
        self._share_icon_with_window_class()
        if getattr(self, "_restore_placement", False):
            self._restore_placement = False
            QTimer.singleShot(0, lambda: self._frame.restore(self._geometry_settings))

    def _share_icon_with_window_class(self):
        # The taskbar showed the generic class icon (python.exe has none) instead of WM_SETICON's.
        if sys.platform != "win32" or getattr(self, "_class_icon_set", False):
            return
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        user32.SendMessageW.restype = ctypes.c_void_p
        user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.SetClassLongPtrW.restype = ctypes.c_void_p
        user32.SetClassLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        hwnd = int(self.winId())
        for size, index in ((1, -14), (0, -34)):  # ICON_BIG -> GCLP_HICON, ICON_SMALL -> GCLP_HICONSM
            if handle := user32.SendMessageW(hwnd, 0x7F, size, 0):
                user32.SetClassLongPtrW(hwnd, index, handle)
                self._class_icon_set = True

    def event(self, event):
        if event.type() in (QEvent.PaletteChange, QEvent.ApplicationPaletteChange):
            color = QColor(TOKENS["float_shadow"])
            for shadow in (getattr(self, "_banner_shadow", None), getattr(self, "_home_shadow", None)):
                if shadow is not None:
                    shadow.setColor(color)
        return super().event(event)

    def nativeEvent(self, kind, message):
        frame = getattr(self, "_frame", None)
        result = frame.event(kind, message) if frame else None
        return result if result is not None else super().nativeEvent(kind, message)

    def set_loading(self, loading, message=tr("正在读取项目…")):
        self._loading_message.setText(message)
        self._screens.setEnabled(not loading)
        self._loading.setGeometry(self.centralWidget().rect())
        self._loading.setVisible(loading)
        if loading:
            self._drop_overlay.hide()
            self._loading.raise_()
            self._loading.repaint()

    @property
    def current_page(self) -> str:
        return self._current_page

    @property
    def tasks_visible(self):
        return self._tasks_open

    @property
    def settings_visible(self):
        return self._screens.currentWidget() == self._workspace and self._current_page == "settings" and not self._tasks_open

    def set_settings_busy(self, busy):
        self._settings_busy = busy
        if busy:
            self._drop_overlay.hide()
        self._nav_buttons["settings"].setToolTip(tr("正在处理本地设置") if busy else tr("设置与帮助"))
        self._settings.set_worker_busy(busy)

    def show_tasks(self):
        if not self._project_path or self._meteors.block_manual_draft():
            return
        if not self._tasks_open:
            self._tasks_open = True
            self._drop_overlay.hide()
            self._page_cue.cancel()
            self._drawer_cue.cancel()
            self._header_cue.cancel()
            self._materials.set_active(False)
            self._meteors.set_active(False)
            self._export.set_active(False)
            self._nav_buttons["settings"].setChecked(True)
            self._stage_pages.setCurrentWidget(self._tasks)
            self._update_responsive_layout()
            self._nav_marker.select("settings", animate=True)
            self._tasks.back_button.setFocus(Qt.OtherFocusReason)
        self.tasks_requested.emit()

    def set_tasks(self, current, rows, busy=False, recovery_available=None):
        self._active_task = current
        if recovery_available is not None:
            self._recovery_available = recovery_available
        self._tasks.set_tasks(current, rows, busy, self._recovery_available)
        self._tasks.set_recovery_state(self._recovery_available, self._recovery_busy)

    def set_recovery_available(self, available):
        self._recovery_available = available
        self._tasks.set_recovery_state(available, self._recovery_busy)

    def set_recovery_busy(self, busy):
        self._recovery_busy = busy
        if busy:
            self._drop_overlay.hide()
        self._tasks.set_recovery_state(self._recovery_available, busy)

    def show_home(self):
        self._tasks_open = False
        self._drop_overlay.hide()
        self._meteors.set_active(False)
        self._export.set_active(False)
        self._materials.set_active(False)
        if self._project_path:
            self._project_path = ""
            self._ha.set_context(None, {}, None)
            self.reset_materials()
        self._banner.hide()
        self._screens.setCurrentWidget(self._home)
        self._home_bar.setGeometry(0, 0, self._home.width(), TOKENS["header_height"])
        self._home.setFocus(Qt.OtherFocusReason)
        self.set_history_state(False, False)
        self._shortcuts["new"].setEnabled(True)
        self._shortcuts["open"].setEnabled(True)
        for key in ("save", "save_as", "undo", "redo", "redo_alt"):
            self._shortcuts[key].setEnabled(False)

    def show_project(self, name: str, path: str, dirty: bool,
                     page: str = "materials", source_count: int = 0):
        if path != self._project_path:
            self._project_path = path
            self._tasks_open = False
            self._drawer_open = False
            self.reset_materials()
        self._project_name = name
        self._name.setText(name)
        self._name.setToolTip(f"{name}\n{path}")
        self._name.setAccessibleName(name)
        self._set_material_count(source_count)
        self.set_save_state(dirty)
        self._banner.hide()
        self._screens.setCurrentWidget(self._workspace)
        self._shortcuts["new"].setEnabled(False)
        self._shortcuts["open"].setEnabled(False)
        for key in ("save", "save_as", "undo", "redo", "redo_alt"):
            self._shortcuts[key].setEnabled(True)
        if not self._tasks_open:
            self._select_page(page if page in PAGES else "materials")

    def reset_materials(self):
        self._materials.reset()
        self._meteors.reset()
        self._export.reset()
        self.set_tasks(None, [])
        self._materials.inspector.set_meteor_base_valid(False)
        self._set_task_state("", False, 0, 0, "", False)

    def set_materials(self, project: dict):
        """Apply the controller's read-only project snapshot."""
        self._set_material_count(len(project.get("sources", [])))
        project_dir = Path(self._project_path).parent if self._project_path else None
        self._materials.set_project(project, project_dir)
        self._meteors.set_project(project)
        self._materials.inspector.set_meteor_base_valid(self._meteors.valid_base)

    def set_meteor_context(self, status):
        self._meteors.set_context(status)
        self._materials.inspector.set_meteor_base_valid(self._meteors.valid_base)

    def set_meteor_task_result(self, result: dict):
        self._meteors.set_task_result(result)

    def set_meteor_preview(self, image, record: dict):
        self._meteors.set_preview(image, record)

    def open_export(self, route):
        if self._meteors.block_manual_draft():
            return
        self._export.request_route(route)
        self._navigate("export")

    def set_export_context(self, context: dict):
        self._export.set_context(context)

    def set_export_task_result(self, result: dict):
        self._export.set_task_result(result)

    def set_export_preview(self, image, result: dict):
        self._export.set_preview(image, result)

    def set_material_preview(self, source_id, image, error=""):
        self._materials.set_preview(source_id, image, error)

    def set_import_state(self, running: bool, done=0, total=0, message="", stopping=False):
        self._set_task_state("import", running, done, total, message, stopping)

    def set_processing_state(self, running: bool, done=0, total=0, message="", stopping=False):
        self._set_task_state("processing", running, done, total, message, stopping)

    def _set_task_state(self, kind, running, done, total, message, stopping):
        if not running and kind and self._task_kind not in ("", kind):
            return
        self._task_kind = kind if running else ""
        self.set_history_state(*self._history_available)
        if running:
            self._drop_overlay.hide()
            task = self._active_task or {}
            if stopping and task:
                done, total = task.get("done", done), task.get("total", total)
            self._tasks.set_current({
                **task, "state": "running", "stopping": stopping,
                "name": task.get("name") or (tr("导入照片") if kind == "import" else ""),
                "message": message or task.get("message", ""), "done": done, "total": total,
            })
        else:
            self._active_task = None
            self._tasks.set_current(None)
        self._materials.set_busy(running)
        self._meteors.set_busy(running, stopping, message, done, total)
        self._export.set_busy(running)
        self._settings.set_project_busy(running)
        self.settings_project_busy_changed.emit(running)
        self.progress_overlay.stop_button.setEnabled(running and not stopping)
        default = tr("正在导入照片…") if kind == "import" else tr("正在处理…")
        if running:
            exporting = task.get("kind") in ("export_run", "stitch_export")
            if exporting and total <= 0:
                done, total = max(1, min(99, task.get("done", 0))), 100
            self.progress_overlay.show_progress(message or default, done, total, show_percent=exporting,
                                                indeterminate=self._ha.busy and total <= 0)
        elif not self.progress_overlay.progress_timeout.isActive():
            self.progress_overlay.finish_progress(False)

    def _import_meteors(self):
        self.import_materials_requested.emit("meteor")

    def _build_drop_overlay(self):
        overlay = MaterialDropOverlay(self._workspace)
        overlay.setObjectName("materialsDropOverlay")
        layout = QVBoxLayout(overlay)
        layout.setContentsMargins(12, 12, 12, 20)
        layout.addStretch()
        caption = label(tr("松开以导入照片并选择用途"))
        caption.setObjectName("materialsDropCaption")
        caption.setAlignment(Qt.AlignCenter)
        layout.addWidget(caption, 0, Qt.AlignHCenter)
        overlay.hide()
        return overlay

    def _can_drop_materials(self):
        return (self._screens.currentWidget() is self._workspace and self._screens.isEnabled()
                and bool(self._project_path)
                and not (self._task_kind or self._ha.busy or self._settings_busy or self._recovery_busy)
                and not self._tasks_open and self._current_page != "settings")

    def _local_drop_paths(self, event):
        if not self._can_drop_materials() or not (event.possibleActions() & Qt.CopyAction):
            return []
        return [Path(path) for url in event.mimeData().urls() if url.isLocalFile() and (path := url.toLocalFile())]

    def eventFilter(self, watched, event):
        if (event.type() == QEvent.DragEnter and isinstance(watched, QLineEdit)
                and any(url.isLocalFile() for url in event.mimeData().urls())):
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event):
        self.dragMoveEvent(event)

    def dragMoveEvent(self, event):
        paths = self._local_drop_paths(event)
        highlight = any(_can_preview_drop(path) for path in paths)
        if highlight:
            self._drop_overlay.setGeometry(self._workspace.rect())
            self._drop_overlay.raise_()
        self._drop_overlay.setVisible(highlight)
        if paths:
            # Accept local drags so unsupported files can show a notice on drop.
            event.setDropAction(Qt.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._drop_overlay.hide()
        event.accept()

    def dropEvent(self, event):
        self._drop_overlay.hide()
        paths = self._local_drop_paths(event)
        if not paths:
            event.ignore()
            return
        files = _collect_dropped_tiffs(paths)
        if not files:
            event.ignore()
            self.show_error(tr("仅支持导入 .tif / .tiff 照片。"))
            return

        event.setDropAction(Qt.CopyAction)
        event.accept()
        self._drop_overlay.confirm_drop()
        default_purpose = {"ha": "ha", "meteors": "meteor"}.get(self._current_page, "base")
        project_path = self._project_path
        dialog = ImportMaterialsDialog(default_purpose, self)

        def import_files(purpose):
            if self._project_path == project_path and self._can_drop_materials():
                self.import_material_files_requested.emit(files, purpose)

        dialog.purpose_chosen.connect(import_files)
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def _cancel_task(self):
        if self._task_kind == "import":
            self.cancel_import_requested.emit()
        elif self._ha.busy:
            self._ha.cancel()
        elif self._task_kind == "processing":
            self.cancel_processing_requested.emit()

    def set_history_state(self, can_undo, can_redo):
        self._history_available = can_undo, can_redo
        self.undo_button.setEnabled(can_undo and not self._task_kind)
        self.redo_button.setEnabled(can_redo and not self._task_kind)

    def set_save_state(self, dirty: bool, saved_at: str = "", *, confirmed_change=False):
        self._save_state.set_state(dirty, saved_at, confirmed_change=confirmed_change)

    def show_error(self, message: str):
        changed = not self._banner.isVisible() or self._banner_text.text() != message
        if message:
            diagnostics.record(tr("界面报错"), message)
        self._banner_text.setText(message)
        self._banner.setVisible(bool(message))
        if message:
            self._position_banner()
            self._banner.raise_()
            if changed:
                self._error_stripe.announce()

    def _position_banner(self):
        root = self.centralWidget()
        width = min(360, root.width() - 40)
        height = min(root.height() - 40, max(self._banner.minimumSizeHint().height(),
                     self._banner.layout().heightForWidth(width)))
        self._banner.setGeometry(root.width()-20-width, root.height()-20-height, width, height)

    def closeEvent(self, event):
        if self.allow_close:
            if self._geometry_settings:
                self._frame.save(self._geometry_settings)
            event.accept()
        else:
            event.ignore()
            self.close_requested.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_workspace"):
            self._drawer_cue.cancel()
            self._header_cue.cancel()
            self._page_cue.cancel()
            self._update_responsive_layout()
        if hasattr(self, "_loading"):
            self._loading.setGeometry(self.centralWidget().rect())
            self._home_bar.setGeometry(0, 0, self.centralWidget().width(), TOKENS["header_height"])
            if self._banner.isVisible():
                self._position_banner()

    def _build_banner(self):
        container = frame("errorToast")
        shadow = QGraphicsDropShadowEffect(container)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(TOKENS["float_shadow"]))
        container.setGraphicsEffect(shadow)
        self._banner_shadow = shadow
        row = QHBoxLayout(container)
        row.setContentsMargins(10, 10, 10, 10)
        self._error_stripe = ErrorStripe()
        row.addWidget(self._error_stripe)
        self._banner_text = label(role="error", wrap=True)
        self._banner_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self._banner_text, 1)
        dismiss = QPushButton(tr("关闭提示"))
        dismiss.setProperty("role", "subtle")
        dismiss.clicked.connect(container.hide)
        row.addWidget(dismiss, 0, Qt.AlignVCenter)
        container.hide()
        return container

    def _build_home(self):
        home = HomeBackdrop()
        home.setFocusPolicy(Qt.ClickFocus)
        layout = QVBoxLayout(home)
        layout.setContentsMargins(24, 32, 24, 32)
        layout.setSpacing(0)
        layout.addStretch(1)

        icon = HomeBrand(BRAND_ASSET)
        shadow = QGraphicsDropShadowEffect(icon)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 10)
        shadow.setColor(QColor(TOKENS["float_shadow"]))
        icon.setGraphicsEffect(shadow)
        self._home_shadow = shadow
        layout.addWidget(icon, 0, Qt.AlignHCenter)
        layout.addSpacing(14)
        title = label("MeteorCraft", "display")
        title_font = title.font()
        title_font.setLetterSpacing(QFont.AbsoluteSpacing, 1.2)
        title.setFont(title_font)
        layout.addWidget(title, 0, Qt.AlignHCenter)
        layout.addSpacing(6)
        subtitle = label(tr("星空全景拼接与流星合成"), "muted")
        layout.addWidget(subtitle, 0, Qt.AlignHCenter)
        layout.addSpacing(31)

        actions = QHBoxLayout()
        actions.setSpacing(16)
        actions.addStretch()
        new = HomeTile("new", tr("新建项目"), tr("创建空白工程，随后导入底图或流星照片"))
        new.clicked.connect(self.new_requested.emit)
        actions.addWidget(new)
        open_project = HomeTile("open", tr("打开项目"), tr("读取 .mcproj 工程文件，恢复上次工作进度"))
        open_project.clicked.connect(self.open_requested.emit)
        actions.addWidget(open_project)
        actions.addStretch()
        layout.addLayout(actions)

        layout.addSpacing(24)
        foot = label(tr("支持 8／16 位 RGB TIFF · 原片只读"), "homeFoot")
        layout.addWidget(foot, 0, Qt.AlignHCenter)
        icon.bind_content(title, subtitle, new, open_project, foot)
        layout.addStretch(1)
        self._home_bar = QWidget(home)
        self._home_bar.setGeometry(0, 0, home.width(), TOKENS["header_height"])
        bar = QHBoxLayout(self._home_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addStretch()
        controls = WindowControls(self)
        bar.addWidget(controls)
        self._frame.bars.append((self._home_bar, controls, None))
        return home

    def _build_workspace(self):
        workspace = QWidget()
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        upper = QHBoxLayout()
        upper.setSpacing(0)
        self._sidebar = self._build_sidebar()
        upper.addWidget(self._sidebar)
        layout.addLayout(upper, 1)

        content = QVBoxLayout()
        content.setSpacing(0)
        upper.addLayout(content, 1)
        self._workspace_header = self._build_header()
        content.addWidget(self._workspace_header)
        self._page_title = label(role="heading")
        self._page_title.setContentsMargins(20, 0, 20, 0)
        self._page_title.setFixedHeight(48)
        content.addWidget(self._page_title)
        self._panorama = PanoramaPreparation(self)
        self._export = ExportPage()
        self._export.settings_requested.connect(self.export_settings_requested.emit)
        self._export.inspect_requested.connect(self.export_inspect_requested.emit)
        self._export.preview_requested.connect(self.export_preview_requested.emit)
        self._export.run_requested.connect(self.export_run_requested.emit)
        self._export.choose_directory_requested.connect(self.export_choose_directory_requested.emit)
        self._export.open_directory_requested.connect(self.export_open_directory_requested.emit)
        self._export.navigation_requested.connect(self.export_navigation_requested.emit)
        self._export.expanded_requested.connect(self._canvas_expansion_changed)
        self._export.issue_located.connect(self._show_export_issue)



        body = QHBoxLayout()
        body.setContentsMargins(20, 8, 20, 16)
        body.setSpacing(16)
        content.addLayout(body, 1)
        self._stage_pages = QStackedWidget()
        self._stage_pages.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self._settings = SettingsPage()
        self._materials = MaterialsPage()
        self._materials.import_requested.connect(self.import_materials_requested.emit)
        self._materials.enabled_requested.connect(self.material_enabled_requested.emit)
        self._materials.inspector.usage_requested.connect(self.material_usage_requested.emit)
        self._materials.inspector.role_requested.connect(self.material_role_requested.emit)
        self._materials.inspector.classify_requested.connect(self.classify_materials_requested.emit)
        self._materials.inspector.review_requested.connect(self.review_classifications_requested.emit)
        self._materials.inspector.panorama_requested.connect(lambda: self._navigate("panorama"))
        self._materials.inspector.ha_requested.connect(lambda: self._navigate("ha"))
        self._materials.inspector.meteor_requested.connect(lambda: self._navigate("meteors"))
        self._materials.preview_requested.connect(self.material_preview_requested.emit)
        self._materials.remove_requested.connect(self.remove_materials_requested.emit)
        self._materials.relink_requested.connect(self.relink_material_requested.emit)
        self._stage_pages.addWidget(self._settings)
        self._stage_pages.addWidget(self._materials)
        self._stage_pages.addWidget(self._panorama.stage)
        self._meteors = MeteorPage(self)
        self._meteors.detect_requested.connect(self.meteor_detect_requested.emit)
        self._meteors.adopt_requested.connect(self.meteor_adopt_requested.emit)
        self._meteors.decision_requested.connect(self.meteor_decision_requested.emit)
        self._meteors.batch_requested.connect(self.meteor_batch_decision_requested.emit)
        self._meteors.parameters_requested.connect(self.meteor_parameters_requested.emit)
        self._meteors.preview_requested.connect(self.meteor_preview_requested.emit)
        self._meteors.import_requested.connect(self._import_meteors)
        self._meteors.navigate_requested.connect(self._navigate_from_meteors)
        self._meteors.expand_requested.connect(self._canvas_expansion_changed)
        self._meteors.cancel_requested.connect(self.cancel_processing_requested.emit)
        self._stage_pages.addWidget(self._meteors)
        self._ha = HaPage()
        self._ha.expanded_changed.connect(self._canvas_expansion_changed)
        self._ha.processing_changed.connect(self.set_processing_state)
        self._ha.task_failed.connect(self.show_error)
        self._stage_pages.addWidget(self._ha.stage)
        self._stage_pages.addWidget(self._export)
        self._tasks = TasksPage()
        self._tasks.back_requested.connect(lambda: self._navigate("settings"))
        self._tasks.stop_requested.connect(self._cancel_task)
        self._tasks.resume_requested.connect(self.task_resume_requested.emit)
        self._tasks.directory_requested.connect(self.task_directory_requested.emit)
        self._tasks.reason_requested.connect(self.task_reason_requested.emit)
        self._tasks.recover_project_requested.connect(self.recover_project_requested.emit)
        self._stage_pages.addWidget(self._tasks)
        body.addWidget(self._stage_pages, 1)
        self._inspector = self._build_inspector()
        body.addWidget(self._inspector)
        self._drawer_cue = ChromeTransition(workspace, QPoint(4, 0))
        self._header_cue = ChromeTransition(workspace, QPoint(0, -4))
        self._page_cue = ChromeTransition(workspace, QPoint(-4, 0))

        # Let TIFF drops reach the window when they land on a graphics canvas.
        for view in workspace.findChildren(QGraphicsView):
            view.setAcceptDrops(False)
            view.viewport().setAcceptDrops(False)
        # Inspector fields still receive text drags, while local files reach the window.
        for field in self._inspector.findChildren(QLineEdit):
            field.installEventFilter(self)

        return workspace

    def _build_sidebar(self):
        sidebar = frame("sidebar")
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(10, 18, 10, 12)
        layout.setSpacing(3)
        brand = QHBoxLayout()
        brand.setSpacing(10)
        brand_icon = label()
        brand_icon.setFixedSize(28, 28)
        brand_icon.setPixmap(brand_pixmap(28))
        brand.addSpacing(8)
        brand.addWidget(brand_icon)
        self._brand_text = label("MeteorCraft", "tileTitle")
        brand.addWidget(self._brand_text)
        brand.addStretch()
        layout.addLayout(brand)
        layout.addSpacing(20)

        self._nav_buttons = {}
        self._nav_group = QButtonGroup(sidebar)
        def nav_button(key, title):
            button = NavigationButton()
            button.setProperty("role", "nav")
            button.setText(title)
            button.setAccessibleName(title)
            button.setToolTip(title)
            bind_glyph(button, key, 20)
            button.setIconSize(QSize(20, 20))
            button.setFocusPolicy(Qt.StrongFocus)
            button.setFixedHeight(TOKENS["toolbar_height"])
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            layout.addWidget(button)
            return button

        for key, title in PAGES.items():
            if key == "settings":
                layout.addStretch()
                self._home_button = nav_button("home", tr("返回首页"))
                self._home_button.clicked.connect(self.home_requested.emit)
            button = nav_button(key, title)
            button.setCheckable(True)
            button.clicked.connect(lambda checked, key=key: self._navigate(key))
            self._nav_group.addButton(button)
            self._nav_buttons[key] = button

        materials = self._nav_buttons["materials"]
        badge_row = QHBoxLayout(materials)
        badge_row.setContentsMargins(0, 0, 12, 0)
        badge_row.addStretch()
        self._material_count = label("0", "materialCount")
        self._material_count.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._material_count.setAttribute(Qt.WA_TransparentForMouseEvents)
        badge_row.addWidget(self._material_count)
        self._summary = QPushButton(materials)
        self._summary.setToolTip(tr("查看工程素材"))
        self._summary.hide()
        self._summary.clicked.connect(lambda: self._navigate("materials"))
        self._set_material_count(0)
        self._nav_marker = NavigationMarker(sidebar, self._nav_buttons)
        return sidebar

    def _set_material_count(self, count):
        self._summary.setText(tr("素材 {count} 张", count=count))
        self._material_count.setText(str(count))
        self._nav_buttons["materials"].setToolTip(tr("素材（{count} 张）", count=count))

    def _escape_workspace(self):
        for page in (self._ha, self._meteors, self._export):
            if page.expanded:
                page.toggle_canvas()
                return
        self._meteors.discard_manual_draft()

    def _history_shortcut(self, redo):
        from PyQt5.QtWidgets import QApplication, QAbstractSpinBox, QPlainTextEdit, QTextEdit
        if not isinstance(QApplication.focusWidget(), (QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit)):
            self.history_requested.emit(redo)

    def _build_header(self):
        header = QWidget()
        header.setFixedHeight(TOKENS["header_height"])
        row = QHBoxLayout(header)
        row.setContentsMargins(20, 0, 0, 0)
        row.setSpacing(8)
        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        self._name = ProjectTitle()
        title_row.addWidget(self._name)
        self._save_state = SaveStatus()
        self._save_state.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._save_state.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        title_row.addWidget(self._save_state)
        row.addLayout(title_row)
        row.addStretch(1)

        self._drawer_button = QPushButton(tr("上下文面板"))
        self._drawer_button.setCheckable(True)
        self._drawer_button.clicked.connect(lambda visible: self._toggle_drawer(visible, animate=True))
        row.addWidget(self._drawer_button)
        self.undo_button = QPushButton()
        self.redo_button = QPushButton()
        for button, glyph, name, key in ((self.undo_button, "undo", tr("撤销"), "Ctrl+Z"),
                                         (self.redo_button, "redo", tr("重做"), "Ctrl+Y")):
            bind_glyph(button, glyph, 18, disabled_token="text_tertiary")
            button.setIconSize(QSize(18, 18))
            button.setFixedWidth(TOKENS["control_md"])
            button.setAccessibleName(name)
            button.setToolTip(tr("{name}（{key}）", name=name, key=key))
            button.setProperty("historyIcon", True)
            button.setProperty("headerSecondary", True)
            button.clicked.connect(lambda checked=False, redo=button is self.redo_button: self.history_requested.emit(redo))
            row.addWidget(button)
        self.save_as_button = QPushButton(tr("另存为"))
        self.save_as_button.setToolTip(tr("另存为（Ctrl+Shift+S）"))
        self.save_as_button.setProperty("headerSecondary", True)
        self.save_as_button.clicked.connect(self.save_as_requested.emit)
        row.addWidget(self.save_as_button)
        save = QPushButton(tr("保存项目"))
        save.setToolTip(tr("保存项目（Ctrl+S）"))
        save.clicked.connect(self.save_requested.emit)
        row.addWidget(save)
        save.setProperty("headerSecondary", True)
        self._header_actions = (save, self.save_as_button, self._drawer_button, self.undo_button, self.redo_button)
        for button in self._header_actions:
            button.setProperty("role", "headerAction")
            button.setFixedHeight(TOKENS["control_md"])
        self._workspace_controls = WindowControls(self)
        row.addWidget(self._workspace_controls, 0, Qt.AlignTop)
        self._frame.bars.append((header, self._workspace_controls, self._name))
        return header

    def _build_inspector(self):
        inspector = frame("panel")
        outer = QVBoxLayout(inspector)
        outer.setContentsMargins(14, 14, 14, 14)
        self._inspector_pages = QStackedWidget()
        self._inspector_pages.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self._inspector_titles = {}
        for page in (self._materials.inspector, self._panorama.context, self._ha.inspector,
                     self._meteors.inspector, self._export.inspector):
            self._inspector_pages.addWidget(page)
            self._inspector_titles[page] = next(
                (title for title in page.findChildren(QLabel) if title.property("role") == "tileTitle"), None)
        outer.addWidget(self._inspector_pages)
        return inspector

    def _navigate_from_meteors(self, key):
        if key == "export":
            self.open_export("B")
        else:
            self._navigate(key)

    def _navigate(self, key):
        if self._tasks_open or key != self._current_page:
            if self._ha.busy and self._current_page == "ha":
                self._nav_buttons["settings" if self._tasks_open else "ha"].setChecked(True)
                self.show_error(tr("Hα 任务正在运行，请等待完成或取消任务后切换页面。"))
                return
            if self._meteors.block_manual_draft():
                self._nav_buttons["settings" if self._tasks_open else self._current_page].setChecked(True)
                return
            changed = key != self._current_page
            self._select_page(key, animate=True)
            if changed:
                self.page_requested.emit(key)

    def _select_page(self, key, *, animate=False):
        entering_settings = key == "settings" and self._stage_pages.currentWidget() != self._settings
        changing_page = self._tasks_open or key != self._current_page
        self._tasks_open = False
        if changing_page:
            self._drawer_open = False
            self._drop_overlay.hide()
            self._drawer_cue.cancel()
            self._header_cue.cancel()
            self._page_cue.cancel()
        self._current_page = key
        self._meteors.set_active(key == "meteors")
        self._export.set_active(key == "export")
        self._materials.set_active(key == "materials")
        if key != "ha" and self._ha.expanded:
            self._ha.toggle_canvas()
        self._nav_buttons[key].setChecked(True)
        self._page_title.setText(PAGES[key])
        stages = {"materials": self._materials, "panorama": self._panorama.stage, "ha": self._ha.stage,
                  "meteors": self._meteors, "export": self._export, "settings": self._settings}
        inspectors = {"materials": self._materials.inspector, "panorama": self._panorama.context,
                      "ha": self._ha.inspector, "meteors": self._meteors.inspector, "export": self._export.inspector}
        self._stage_pages.setCurrentWidget(stages[key])
        if key in inspectors:
            self._inspector_pages.setCurrentWidget(inspectors[key])
        if animate and changing_page and key in inspectors:
            self._page_cue.switch(self._inspector_titles[inspectors[key]], True, self._update_responsive_layout)
        else:
            self._update_responsive_layout()
        self._nav_marker.select(key, animate=animate and changing_page)
        nav = self._nav_buttons[key]
        if changing_page and (not nav.hasFocus() or key == "ha" and not nav.property("keyboardFocus")):
            stages[key].setFocus(Qt.OtherFocusReason)
        if entering_settings:
            self.settings_requested.emit()

    def _canvas_expansion_changed(self, expanded):
        current = {"ha": self._ha, "meteors": self._meteors, "export": self._export}.get(self._current_page)
        if current is self.sender() and self._workspace.isVisible():
            self._header_cue.switch(self._save_state, not expanded, self._update_responsive_layout)
        else:
            self._update_responsive_layout()

    def _show_export_issue(self):
        if self._drawer_open:
            self._toggle_drawer(False)

    def _toggle_drawer(self, visible, *, animate=False):
        changed = self._drawer_open != visible
        self._drawer_open = visible
        self._page_cue.cancel()
        if animate and changed and self._drawer_button.isVisible():
            title = self._inspector_titles.get(self._inspector_pages.currentWidget())
            self._drawer_cue.switch(title, visible, self._update_responsive_layout)
        else:
            self._update_responsive_layout()

    def _update_responsive_layout(self):
        width = self.width()
        compact = width < 940
        sidebar_width = 64 if compact else (176 if width < 1200 else 224)
        if not compact and language() != "zh":
            sidebar_width += 48  # English nav labels are longer
        available = width - sidebar_width - 40
        context_width = min(320, max(216, round(width * 0.21)))
        if language() != "zh":
            context_width = min(376, context_width + 64)  # English inspector labels are longer
        drawer = width < 880 or available - 16 - context_width < 360
        if not drawer:
            self._drawer_open = False
        expanded = not self._tasks_open and (
            self._current_page == "meteors" and self._meteors.expanded
            or self._current_page == "ha" and self._ha.expanded
            or self._current_page == "export" and self._export.expanded
        )
        self._sidebar.setVisible(not expanded)
        self._workspace_header.setVisible(not expanded)
        self._page_title.hide()
        self._export.toolbar.setVisible(self._current_page == "export" and not expanded and not self._tasks_open)
        self._sidebar.setFixedWidth(sidebar_width)
        self._brand_text.setVisible(not compact)
        for button in (*self._nav_buttons.values(), self._home_button):
            button.setToolButtonStyle(Qt.ToolButtonIconOnly if compact else Qt.ToolButtonTextBesideIcon)
        self._material_count.setVisible(not compact)
        has_inspector = self._current_page in ("materials", "panorama", "ha", "meteors", "export")
        self._drawer_button.setVisible(drawer and not self._tasks_open and has_inspector)
        self._drawer_button.setChecked(self._drawer_open)
        only_inspector = drawer and self._drawer_open and has_inspector and not self._tasks_open
        self._inspector.setFixedWidth(available if only_inspector else context_width)
        show_inspector = (not expanded and not self._tasks_open and has_inspector
                          and (not drawer or self._drawer_open))
        self._inspector.setVisible(show_inspector)
        self._panorama.canvas_tools.setDirection(
            QBoxLayout.TopToBottom if drawer and show_inspector else QBoxLayout.LeftToRight)
        self._meteors.set_inspector_visible(show_inspector)
        self._stage_pages.setVisible(expanded or not only_inspector)
        for button in (self.undo_button, self.redo_button):
            button.setVisible(width >= 820)
        header = self._workspace_header.layout()
        header.setContentsMargins(8 if compact else 20, 0, 0 if self._workspace_controls.isVisibleTo(self._workspace_header) else 12, 0)
        header.setSpacing(8)
        for button in self._header_actions:
            if button.property("compact") != compact:
                button.setProperty("compact", compact)
                button.style().unpolish(button)
                button.style().polish(button)
        header.activate()
