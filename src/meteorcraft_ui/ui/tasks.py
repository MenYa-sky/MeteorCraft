"""Display the project's controller-verified task history and recovery actions."""

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QHeaderView, QHBoxLayout, QPushButton, QSizePolicy,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .motion import highlight
from .theme import TOKENS
from .widgets import bind_glyph, frame, label


TASK_STATES = {
    "running": ("处理中", "st_run"),
    "stopping": ("正在停止…", "st_wait"),
    "completed": ("完成", "st_ok"),
    "cancelled": ("已停止", "st_wait"),
    "failed": ("失败", "st_err"),
    "blocked": ("需处理", "st_err"),
    "stale": ("需重新计算", "st_wait"),
    "unconfirmed": ("上次运行未确认", "st_wait"),
}


def _button(text, callback, role=None):
    button = QPushButton(text)
    if role:
        button.setProperty("role", role)
    button.clicked.connect(callback)
    return button


def _set_badge(widget, state, text=None):
    fallback, tone = TASK_STATES.get(state, ("○ 当前无运行任务", "st_idle"))
    widget.setText(text or fallback)
    if widget.property("tone") != tone:
        widget.setProperty("tone", tone)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def _cell_value(text, *, numeric=False):
    item = QTableWidgetItem(text or "—")
    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
    item.setToolTip(text or "")
    if numeric:
        item.setFont(QFont("Consolas"))
    return item


class TasksPage(QWidget):
    back_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    resume_requested = pyqtSignal(str)
    directory_requested = pyqtSignal(str)
    reason_requested = pyqtSignal(str)
    recover_project_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._rows = None
        self._busy = False
        self._recovery_busy = False
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)

        bar = QWidget()
        bar.setFixedHeight(TOKENS["toolbar_height"])
        toolbar = QHBoxLayout(bar)
        toolbar.setContentsMargins(0, 0, 0, 0)
        self.back_button = _button("‹ 设置与帮助", self.back_requested.emit, "subtle")
        toolbar.addWidget(self.back_button)
        toolbar.addStretch()
        box.addWidget(bar)
        box.addWidget(self._build_current())
        box.addWidget(self._build_history(), 1)

        footer = QHBoxLayout()
        footer.addWidget(label("只恢复仍有效的检查点。素材、参数或版本改变时需重新建立任务。", "caption", wrap=True), 1)
        self.recover_button = _button("恢复未保存项目…", self.recover_project_requested.emit)
        footer.addWidget(self.recover_button, 0, Qt.AlignmentFlag.AlignVCenter)
        box.addLayout(footer)
        self.set_tasks(None, [])

    def _build_current(self):
        card = frame("panel")
        row = QHBoxLayout(card)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(10)
        self.current_status = label(role="taskBadge")
        row.addWidget(self.current_status, 0, Qt.AlignmentFlag.AlignVCenter)
        self.current_name = label(role="tileTitle")
        row.addWidget(self.current_name)
        self.current_details = label(role="caption", wrap=True)
        self.current_details.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.current_details, 1)
        self.current_spacer = QWidget()
        row.addWidget(self.current_spacer, 1)
        self.current_time = label()
        row.addWidget(self.current_time)
        self.stop_button = _button("停止", self.stop_requested.emit, "taskStop")
        row.addWidget(self.stop_button)
        return card

    def _build_history(self):
        panel = frame("historyPanel")
        box = QVBoxLayout(panel)
        box.setContentsMargins(1, 1, 1, 1)
        box.setSpacing(0)
        self.history = QTableWidget(0, 5)
        self.history.setObjectName("taskHistory")
        self.history.setAccessibleName("历史任务")
        self.history.setHorizontalHeaderLabels(["任务", "阶段", "状态", "时间", "操作"])
        self.history.verticalHeader().hide()
        self.history.verticalHeader().setDefaultSectionSize(44)
        self.history.setShowGrid(False)
        self.history.setWordWrap(False)
        self.history.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.history.setTabKeyNavigation(False)
        self.history.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.history.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        header = self.history.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setMinimumSectionSize(50)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for col, width in ((0, 112), (1, 84), (3, 88), (4, 126)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.history.setColumnWidth(col, width)
        box.addWidget(self.history)
        self.empty = label("暂无任务记录", "caption")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.empty_space = QWidget()
        empty_layout = QVBoxLayout(self.empty_space)
        empty_layout.addStretch()
        icon = label()
        bind_glyph(icon, "info", 40, "text_tertiary")
        empty_layout.addWidget(icon, 0, Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self.empty, 0, Qt.AlignmentFlag.AlignCenter)
        empty_layout.addStretch()
        box.addWidget(self.empty_space, 1)
        return panel

    def set_tasks(self, current, rows, busy=False, recovery_available=False):
        self.set_current(current)
        if rows != self._rows or busy != self._busy:
            self._rows = rows[:]
            self._busy = busy
            self._render_history(rows, busy)
        self.set_recovery_state(recovery_available, self._recovery_busy)

    def set_recovery_state(self, recovery_available, recovery_busy=False):
        self._recovery_busy = recovery_busy
        busy = self._busy or self._recovery_busy
        self.recover_button.setEnabled(recovery_available and not busy)
        self.recover_button.setToolTip(
            "当前有任务运行，请等待结束。" if busy else
            "尚无可恢复的未保存项目快照。" if not recovery_available else ""
        )

    def set_current(self, current):
        current = current or {}
        running = bool(current)
        stopping = current.get("stopping") or current.get("state") == "stopping"
        state = "stopping" if stopping else current.get("state", "running" if running else "idle")
        previous = self.current_status.property("taskState")
        _set_badge(self.current_status, state, current.get("status") if not stopping else None)
        if previous != state:
            self.current_status.setProperty("taskState", state)
            if previous and running:
                highlight(self.current_status)
        name = current.get("name", "")
        details = " · ".join(dict.fromkeys(filter(None, (current.get("phase"), current.get("message")))))
        total = current.get("total", 0) or 0
        done = current.get("done", 0) or 0
        if running and total:
            details = f"{details} {done}/{total}"
        time = ("已用 " + current["time"]) if current.get("time") else ""
        for widget, text in ((self.current_name, name), (self.current_details, details), (self.current_time, time)):
            widget.setText(text)
            widget.setToolTip(text)
            widget.setVisible(bool(text))
        self.current_spacer.setVisible(not details)
        active = running and state in ("running", "stopping")
        self.stop_button.setVisible(active)
        self.stop_button.setEnabled(running and not stopping)
        self.stop_button.setText("正在停止…" if stopping else "停止")

    def _render_history(self, rows, busy):
        scroll = self.history.verticalScrollBar().value()
        self.history.setRowCount(0)
        self.history.setRowCount(len(rows))
        self.empty.setVisible(not rows)
        self.empty_space.setVisible(not rows)
        self.history.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding if rows else QSizePolicy.Policy.Fixed)
        self.history.setMaximumHeight(16777215 if rows else self.history.horizontalHeader().height() + 4)
        for index, task in enumerate(rows):
            for column, key in ((0, "name"), (1, "phase"), (3, "time")):
                self.history.setItem(index, column, _cell_value(task.get(key), numeric=key == "time"))
            self._render_state(index, task)
            self._render_actions(index, task, busy)
        self.history.verticalScrollBar().setValue(scroll)

    def _render_state(self, index, task):
        widget = QWidget()
        status_row = QHBoxLayout(widget)
        status_row.setContentsMargins(4, 0, 4, 0)
        status_row.setSpacing(4)
        state = task.get("state")
        badge = label(role="taskBadge")
        _set_badge(badge, state, task.get("status"))
        messages = tuple(dict.fromkeys(filter(None, (task.get("message"), task.get("recovery_reason")))))
        badge.setToolTip("\n".join(messages) or badge.text())
        status_row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        task_id = task.get("id")
        can_show_reason = task.get("can_show_reason", state in ("failed", "blocked", "stale", "unconfirmed"))
        completed_export = state == "completed" and task.get("kind") == "stitch_export"
        if task_id and messages and (can_show_reason or completed_export):
            reason = _button("详情 ›" if completed_export else "查看原因 ›", lambda: self.reason_requested.emit(task_id), "taskLink")
            reason.setAccessibleName(f"查看 {task.get('name', '')} 的" + ("详情" if completed_export else "原因"))
            status_row.addWidget(reason, 0, Qt.AlignmentFlag.AlignVCenter)
        status_row.addStretch()
        self.history.setCellWidget(index, 2, widget)

    def _render_actions(self, index, task, busy):
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(4, 0, 4, 0)
        row.setSpacing(3)
        task_id = task.get("id")
        if task_id and task.get("can_resume"):
            action = "重启" if task.get("restart") else "继续"
            resume = _button(action, lambda: self.resume_requested.emit(task_id), "taskAction")
            resume.setAccessibleName(f"{action} {task.get('name', '')}")
            resume.setEnabled(not busy)
            row.addWidget(resume)
        if task_id and task.get("output"):
            directory = _button("目录", lambda: self.directory_requested.emit(task_id), "taskLink")
            directory.setAccessibleName(f"打开 {task.get('name', '')} 的目录")
            row.addWidget(directory)
        row.addStretch()
        self.history.setCellWidget(index, 4, widget)
