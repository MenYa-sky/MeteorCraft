"""Check the active output route and present verified deliveries."""

from meteor_align.i18n import language, tr
from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QHBoxLayout, QLineEdit, QMessageBox, QPushButton,
    QShortcut, QSizePolicy, QStackedWidget, QStyle, QStyleOptionButton, QStylePainter, QVBoxLayout, QWidget,
)

from ..application.export import HA_OUTPUTS
from .materials import detail_group
from .meteors import MeteorImageView
from .motion import highlight
from .workflow_motion import EmptyPreviewExit
from .theme import TOKENS
from .widgets import CanvasEmptyState, CanvasStage, frame, label, scroll_area, set_action_height


VIEWS = {"base": tr("底图"), "meteors": tr("流星层"), "composite": tr("完整合成"), "range": tr("范围检查")}
OUTPUT_NAMES = {
    "base": tr("全景底图 · 真实缺口保留透明"),
    "meteors": tr("流星合并透明层 · 全部启用选区同一图层"),
    "composite": tr("完整合成图 · 与底图同一画布"),
    "mask": tr("天球流星蒙版 · 等同透明层 Alpha"),
}
ITEM_STATES = {
    "idle": (tr("待导出"), "st_idle"),
    "running": (tr("处理中"), "st_run"),
    "completed": (tr("已导出"), "st_ok"),
    "failed": (tr("导出失败"), "st_err"),
    "cancelled": (tr("已取消"), "st_wait"),
    "stale": (tr("需重新导出"), "st_wait"),
}
NAVIGATION = {
    "panorama": tr("前往全景底图"),
    "meteors": tr("返回流星处理排除候选"),
}


def _button(text, action, role=None):
    button = QPushButton(text)
    if role:
        button.setProperty("role", role)
    button.clicked.connect(action)
    return button


def _segments(options, action):
    bar = frame("meteorViewModes")
    row = QHBoxLayout(bar)
    row.setContentsMargins(3, 2, 3, 2)
    row.setSpacing(2)
    group = QButtonGroup(bar)
    buttons = {}
    for key, text in options.items():
        button = _button(text, lambda checked, key=key: action(key), "panoramaMode")
        button.setCheckable(True)
        group.addButton(button)
        row.addWidget(button)
        buttons[key] = button
    return bar, buttons


def _tag(widget, text, tone):
    widget.setText(text)
    if widget.property("tone") != tone:
        widget.setProperty("tone", tone)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class _InspectorCheckBox(QCheckBox):
    def __init__(self, first, second):
        gap = "" if language() == "zh" else " "  # English needs a space between the two halves
        first, second = first.rstrip() + gap, second.lstrip()
        super().__init__(first + second)
        self._wrapped_text = first.rstrip() + "\n" + second
        policy = QSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def heightForWidth(self, width):
        height = self.sizeHint().height()
        if width < self.sizeHint().width():
            height += self.fontMetrics().lineSpacing()
        return height

    def paintEvent(self, event):
        option = QStyleOptionButton()
        self.initStyleOption(option)
        if self.width() < self.sizeHint().width():
            option.text = self._wrapped_text
        QStylePainter(self).drawControl(QStyle.CE_CheckBox, option)

    def hitButton(self, pos):
        if self.width() < self.sizeHint().width():
            return self.rect().contains(pos)
        return super().hitButton(pos)


def _value_row(layout, name, text="", numeric=False):
    row = QHBoxLayout()
    row.addWidget(label(name, "caption"))
    value = label(text, "numeric" if numeric else None, wrap=True)
    value.setMinimumWidth(0)
    value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    row.addWidget(value, 1)
    layout.addLayout(row)
    return value


class OutputRow(QWidget):
    def __init__(self, index, key, open_directory):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 4, 12, 4)
        row.setSpacing(10)
        self.number = label(f"{index:02d}", "numeric")
        row.addWidget(self.number)
        row.addWidget(label("TIFF", "caption"))
        row.addWidget(label(OUTPUT_NAMES[key], wrap=True), 1)
        self.badge = label(role="exportBadge")
        row.addWidget(self.badge)
        self.index = index
        self.filename = _button("", self._open, "exportLink")
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.filename.setMaximumWidth(190)
        row.addWidget(self.filename, 1)
        self._open_directory = open_directory
        self._directory = ""

    def show_record(self, record):
        state = record.get("state")
        path = record.get("path", "") if state == "completed" else ""
        text, tone = ITEM_STATES.get(state, ITEM_STATES["idle"])
        _tag(self.badge, text, tone)
        self._directory = (record.get("directory") or str(Path(path).parent)) if path else ""
        self.badge.setToolTip(record.get("message") or path)
        self.filename.setVisible(bool(path))
        self.filename.setToolTip(path)
        self.filename.setEnabled(bool(path))
        if path:
            name = Path(path).name
            self.filename.setAccessibleName(tr("打开 {name} 所在目录", name=name))
            self._set_filename_text()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._set_filename_text()

    def _set_filename_text(self):
        path = self.filename.toolTip()
        if path:
            name = self.filename.fontMetrics().elidedText(
                Path(path).name, Qt.ElideMiddle, max(24, self.width() // 4 - 12),
            )
            self.filename.setText(name)

    def _open(self):
        if self._directory:
            self._open_directory(self._directory)


class ExportPage(QWidget):
    preview_cleared = pyqtSignal()
    settings_requested = pyqtSignal(dict)
    inspect_requested = pyqtSignal()
    preview_requested = pyqtSignal(str)
    run_requested = pyqtSignal()
    choose_directory_requested = pyqtSignal()
    open_directory_requested = pyqtSignal(str)
    navigation_requested = pyqtSignal(str)
    expanded_requested = pyqtSignal(bool)
    issue_located = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._request_check_or_preview)
        self.active = False
        self.expanded = False
        self._build_toolbar()
        self._build_stage()
        self._build_inspector()
        self.reset()

    def _build_toolbar(self):
        self.toolbar = QWidget()
        row = QHBoxLayout(self.toolbar)
        self.toolbar.setFixedHeight(TOKENS["toolbar_height"])
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.view_segment, self.views = _segments(VIEWS, self.set_view)
        row.addWidget(self.view_segment)
        row.addStretch()

    def _build_stage(self):
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        box.addWidget(self.toolbar)
        canvas = CanvasStage()
        self.image = MeteorImageView(viewport_checker=True)
        self.image.setAccessibleName(tr("输出参考画布"))
        self.canvas_stack = QStackedWidget()
        self.canvas_stack.addWidget(self.image)
        self.empty_overlay = CanvasEmptyState("export")
        self.retry_preview = _button(tr("重试预览"), self._retry_preview)
        self.empty_overlay.add_action(self.retry_preview)
        self.canvas_stack.addWidget(self.empty_overlay)
        self._empty_exit = EmptyPreviewExit(self.canvas_stack, self.empty_overlay)
        canvas.body.addWidget(self.canvas_stack, 1)
        self.canvas_tag = label(role="badge")
        self.canvas_tag.setParent(self.image.viewport())
        self.canvas_tag.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.canvas_tag.move(12, 12)
        self.preview_notice = label(role="caption", wrap=True)
        self.preview_notice.setAlignment(Qt.AlignCenter)
        self.preview_notice.setProperty("canvasCaption", True)
        self.preview_notice.setAttribute(Qt.WA_TransparentForMouseEvents)
        viewport_layout = QVBoxLayout(self.image.viewport())
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        viewport_layout.addWidget(self.preview_notice, 0, Qt.AlignBottom)
        box.addWidget(canvas, 1)

        self.outputs = frame("panel")
        outputs_box = QVBoxLayout(self.outputs)
        outputs_box.setContentsMargins(0, 3, 0, 3)
        outputs_box.setSpacing(0)
        self.output_rows = {}
        for index, key in enumerate(OUTPUT_NAMES, 1):
            row = OutputRow(index, key, self.open_directory_requested.emit)
            self.output_rows[key] = row
            outputs_box.addWidget(row)
        canvas.body.addWidget(self.outputs)

        self._shortcuts = []
        for key, action in (
            ("F", self.toggle_canvas), ("0", self.image.fit_image), ("1", self.image.original_pixels),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)
            self._shortcuts.append(shortcut)

    def _build_inspector(self):
        self.inspector = QWidget()
        outer = QVBoxLayout(self.inspector)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)
        outer.addWidget(label(tr("检查与导出"), "tileTitle"))
        content = QWidget()
        box = QVBoxLayout(content)
        box.setContentsMargins(0, 0, 8, 0)
        box.setSpacing(8)
        box.addWidget(self._build_range_checks())
        box.addWidget(self._build_specifications())
        box.addStretch()
        settings_scroll = scroll_area(content)
        settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.hint = label(role="caption", wrap=True)
        self.hint.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer.addWidget(self.hint)
        self.action = _button("", self.run_requested.emit, "primary")
        set_action_height(self.action)
        outer.addWidget(self.action)
        self.open_output = _button(tr("打开输出目录"), self.open_delivery, "exportLink")
        outer.addWidget(self.open_output, 0, Qt.AlignLeft)
        outer.addWidget(settings_scroll, 1)

    def _build_range_checks(self):
        self.range_checks, box = detail_group(tr("范围检查"))
        self.inspect_button = _button(tr("检查范围"), self._inspect)
        box.addWidget(self.inspect_button)
        self.enabled_count = _value_row(box, tr("启用选区"))
        self.boundary_count = _value_row(box, tr("触及边界"))
        self.issues = QComboBox()
        self.issues.setAccessibleName(tr("范围检查问题"))
        self.issues.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.issues.currentIndexChanged.connect(self._show_issue)
        box.addWidget(self.issues)
        self.issue_detail = label(role="caption", wrap=True)
        box.addWidget(self.issue_detail)
        self.locate_issue = _button(tr("定位问题"), self._locate_issue)
        box.addWidget(self.locate_issue, 0, Qt.AlignLeft)
        self.confirm_clipped = _button(tr("确认保留画布内部分"), self._confirm_clipping)
        box.addWidget(self.confirm_clipped, 0, Qt.AlignLeft)
        self.range_nav = {}
        for target, text in NAVIGATION.items():
            button = _button(text, lambda checked, target=target: self.navigation_requested.emit(target))
            self.range_nav[target] = button
            box.addWidget(button, 0, Qt.AlignLeft)
        self.background = _InspectorCheckBox(tr("匹配流星背景"), tr("（保留位置）"))
        self.background.setToolTip(tr("背景匹配只调整正式流星输出的色值，保留流星位置。"))
        self.background.clicked.connect(lambda value: self.settings_requested.emit({"background": value}))
        box.addWidget(self.background)
        return self.range_checks

    def _build_specifications(self):
        card, fields = detail_group(tr("输出规格"))
        self.legacy_spec = QWidget()
        legacy = QVBoxLayout(self.legacy_spec)
        legacy.setContentsMargins(0, 0, 0, 0)
        _value_row(legacy, tr("颜色位深"), tr("16 位"))
        _value_row(legacy, tr("像素下限"), tr("不低于原片长／短边"))
        _value_row(legacy, tr("分辨率标记"), "300 DPI")
        fields.addWidget(self.legacy_spec)
        self.group_spec = QWidget()
        specs = QVBoxLayout(self.group_spec)
        specs.setContentsMargins(0, 0, 0, 0)
        self.depth = QComboBox()
        for bits in (16, 8):
            self.depth.addItem(tr("TIFF · {bits} 位", bits=bits), bits)
        self.depth.activated.connect(lambda: self.settings_requested.emit({"bits": self.depth.currentData()}))
        specs.addWidget(self.depth)
        self.scale = QComboBox()
        for percent in (25, 50, 100):
            self.scale.addItem(f"{percent}%", percent)
        self.scale.addItem(tr("自定义宽度"), None)
        self.scale.activated.connect(self._change_scale)
        specs.addWidget(self.scale)
        self.width_edit = QLineEdit()
        from PyQt5.QtGui import QIntValidator
        self.width_edit.setValidator(QIntValidator(2, 2147483647, self.width_edit))
        self.width_edit.setPlaceholderText(tr("宽度（像素）"))
        self.width_edit.editingFinished.connect(self._change_width)
        specs.addWidget(self.width_edit)
        self.dimensions = _value_row(specs, tr("实际输出尺寸"))
        self.include_base = _InspectorCheckBox(tr("同时导出"), tr("独立全景底图"))
        self.include_base.clicked.connect(lambda checked: self.settings_requested.emit({"include_base": checked}))
        specs.addWidget(self.include_base)
        fields.addWidget(self.group_spec)
        self.ha_choices = {}
        for key, text in {"include_meteors": tr("同时导出流星"), **HA_OUTPUTS}.items():
            choice = QCheckBox(text)
            choice.setToolTip(tr("按输出规格写出所选 Hα 图层。") if key != "include_meteors" else tr("同时写出已采用的流星。"))
            choice.clicked.connect(lambda checked, key=key: self.settings_requested.emit({key: checked}))
            fields.addWidget(choice)
            self.ha_choices[key] = choice
        self.layer_only = _InspectorCheckBox(tr("高级输出："), tr("天球流星层与蒙版"))
        self.layer_only.setToolTip(tr("按当前共同底图的天球坐标输出 RGBA 与灰度蒙版。"))
        self.layer_only.clicked.connect(lambda value: self.settings_requested.emit({"meteor_layer_only": value}))
        fields.addWidget(self.layer_only)
        fields.addSpacing(4)
        fields.addWidget(label(tr("输出位置"), "caption"))
        directory_row = QHBoxLayout()
        directory_row.setSpacing(6)
        self.directory = QLineEdit()
        self.directory.setMinimumWidth(0)
        self.directory.setObjectName("exportDirectory")
        self.directory.setAccessibleName(tr("输出位置"))
        self.directory.setPlaceholderText(tr("请选择输出位置"))
        self.directory.setReadOnly(True)
        self.directory.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        directory_row.addWidget(self.directory, 1)
        self.choose_directory = _button(tr("选择…"), self.choose_directory_requested.emit)
        directory_row.addWidget(self.choose_directory)
        fields.addLayout(directory_row)
        return card

    def _change_scale(self):
        percent = self.scale.currentData()
        if percent is None:
            self.width_edit.show()
            self.width_edit.setText(str((self.context.get("size") or [1600])[0]))
            self.width_edit.setFocus()
            self.width_edit.selectAll()
            highlight(self.width_edit)
            self._change_width()
        else:
            self.settings_requested.emit({"percent": percent, "width": None})

    def _change_width(self):
        if self.scale.currentData() is None and self.width_edit.hasAcceptableInput():
            self.settings_requested.emit({"width": int(self.width_edit.text())})

    def reset(self):
        self._empty_exit.reset()
        self._preview_timer.stop()
        self.view = "base"
        self.busy = False
        self.context = {}
        self.task_result = {}
        self._output_result = {}
        self._inspection_requested = None
        self._clear_preview()
        self._refresh()

    def set_active(self, active):
        self.active = active
        if active:
            self._schedule_preview()
        else:
            self._preview_timer.stop()
            if self._preview_loading:
                self._clear_preview()
                self._refresh_canvas()
            if self.expanded:
                self.toggle_canvas()

    def request_route(self, route):
        if route != "B":
            raise ValueError(tr("无法识别导出方式。"))

    def set_view(self, view):
        if view == self.view or view not in VIEWS:
            return
        self.view = view
        self._clear_preview()
        self._refresh()
        self._schedule_preview()

    def set_context(self, context):
        old_context = self.context
        self.request_route(context.get("route", "B"))
        self.context = context
        layer_only = context.get("meteor_layer_only", False)
        changed_output = layer_only != old_context.get("meteor_layer_only", False)
        if context.get("ha_only") and self.view in ("meteors", "range"):
            self.view = "composite"
        if context.get("stitch_group") and not old_context.get("stitch_group"):
            self.view = "composite"
        elif not context.get("stitch_group") and (changed_output or old_context.get("stitch_group")):
            self.view = "meteors" if layer_only else "base"
        if old_context.get("inspection_key") != context.get("inspection_key"):
            self.task_result = {}
            self._output_result = {}
        if (changed_output or (context.get("inspection") and not context.get("can_preview"))
                or old_context.get("background") != context.get("background")
                or old_context.get("preview_key") != context.get("preview_key")):
            self._clear_preview()
        self._refresh()
        self._schedule_preview()

    def set_task_result(self, result):
        if result.get("route", "B") != "B":
            return
        kind = result.get("kind")
        state = result.get("state")
        newly_delivered = (kind == "export_run" and state == "completed"
                           and self._output_result != result)
        self.task_result = result
        if kind == "export_run":
            self._output_result = result
        if kind == "export_preview" and state in ("failed", "cancelled", "stale"):
            if self._requested == self.view:
                self._shown = self._requested
                self._preview_message = result.get("message") or tr("无法读取当前预览，请重试。")
                self._preview_failed = True
                self._preview_loading = False
        self._refresh()
        if newly_delivered and self.isVisible():
            overlay = getattr(self.window(), "progress_overlay", None)
            if not overlay or not overlay.progress_card.isVisible():
                self._mark_delivery()

    def _mark_delivery(self):
        from .task_progress import _ShimmerProgressBar
        for row in self.output_rows.values():
            if row.filename.isVisible() and row.filename.isEnabled():
                mark = _ShimmerProgressBar()
                mark.setParent(row)
                mark.setAttribute(Qt.WA_TransparentForMouseEvents)
                mark.resize(18, 12)
                mark.move(row.number.x(), row.height() - mark.height())
                mark.show()
                mark.complete()
                QTimer.singleShot(800, mark.deleteLater)
                return
        highlight(self.open_output)

    def set_busy(self, running):
        if self.busy == running:
            return
        self.busy = running
        self._refresh()
        if not running:
            self._schedule_preview()

    def set_preview(self, image, record):
        if not record:
            self._clear_preview()
            self._refresh_canvas()
            return
        if record.get("route", "B") != "B" or record.get("view") != self.view:
            return
        if not self.context.get("can_preview") and (
                self._requested != self.view or self.context.get("inspection")):
            return
        self._preview_message = record.get("message", "")
        self._preview_failed = False
        self._shown = self.view
        self._preview_loading = record.get("state") == "loading"
        self.image.set_preview(image, record.get("source_size"))
        self._show_issue()
        self._refresh_canvas()

    def toggle_canvas(self):
        self.expanded = not self.expanded
        self.expanded_requested.emit(self.expanded)
        self._update_output_visibility()
        if self.expanded:
            target = self.image if self.image.isVisible() else self
            target.setFocus(Qt.OtherFocusReason)

    @property
    def delivery_directory(self):
        return (self.context.get("delivery") or {}).get("delivery_directory", "")

    @property
    def run_result(self):
        return self._output_result

    def open_delivery(self):
        directory = self.delivery_directory
        if directory and not self.busy:
            self.open_directory_requested.emit(directory)

    def _clear_preview(self):
        self._detail_error_message = ""
        self.image.setToolTip("")
        self.preview_cleared.emit()
        self._requested = None
        self._shown = None
        self._preview_message = ""
        self._preview_failed = False
        self._preview_loading = False
        self.image.set_point(None)
        self.image.set_preview(None, None)

    def _inspection_key(self):
        return (self.context.get("inspection_key"),)

    def _needs_inspection(self):
        return (self.context.get("can_inspect") and not self.context.get("inspection")
                and self._inspection_requested != self._inspection_key())

    def _needs_preview(self):
        return self.context.get("can_preview") and self._requested != self.view

    def _update_output_visibility(self):
        has_outputs = (self.context.get("can_preview") or self.context.get("can_export")
                       or self.delivery_directory or self._output_result)
        self.outputs.setVisible(bool(has_outputs) and not self.expanded and not self.context.get("ha_only"))

    def _inspect(self):
        self._inspection_requested = self._inspection_key()
        self.inspect_requested.emit()

    def _schedule_preview(self):
        if self.active and not self.busy and (self._needs_inspection() or self._needs_preview()):
            self._preview_timer.start(0)

    def _request_check_or_preview(self):
        if not self.active or self.busy:
            return
        if self._needs_inspection():
            self._inspect()
        elif self._needs_preview():
            self._requested = self.view
            self.preview_requested.emit(self.view)

    def _refresh(self):
        for key, button in self.views.items():
            button.setChecked(self.view == key)
        self.views["composite"].setVisible(not self.context.get("meteor_layer_only", False))
        self._update_output_visibility()
        self._refresh_checks()
        self._refresh_canvas()
        self._refresh_items()

        directory = self.context.get("output_directory", "")
        self.directory.setText(directory)
        self.directory.setToolTip(directory)
        self.choose_directory.setEnabled(not self.busy)
        layer_only = self.context.get("meteor_layer_only", False)
        self.layer_only.setChecked(layer_only)
        self.layer_only.setEnabled(not self.busy)
        self.background.setChecked(self.context.get("background", True) and not layer_only)
        self.background.setEnabled(not self.busy and not layer_only)
        title = tr("导出天球流星层与蒙版") if layer_only else tr("导出正式三项")
        group = self.context.get("stitch_group", False)
        self.view_segment.setVisible(True)
        self.views["range"].setVisible(not group)
        self.range_checks.setVisible(not group)
        self.layer_only.setVisible(not group)
        ha_only = self.context.get("ha_only", False)
        for key, choice in self.ha_choices.items():
            choice.setVisible(self.context.get("ha_available", False))
            available = key != "include_meteors" or self.context.get("has_meteors")
            choice.setChecked(bool(available and self.context.get(key, False)))
            choice.setEnabled(not self.busy and bool(available))
        self.views["meteors"].setVisible(not ha_only)
        self.group_spec.setVisible(group)
        self.include_base.setVisible(not ha_only)
        self.legacy_spec.setVisible(not group)
        if group:
            title = tr("导出 TIFF")
            self.depth.setCurrentIndex(self.depth.findData(self.context["bits"]))
            width = self.context.get("width")
            self.scale.setCurrentIndex(3 if width else self.scale.findData(self.context["percent"]))
            self.width_edit.setVisible(bool(width))
            if width and not self.width_edit.hasFocus():
                self.width_edit.setText(str(width))
            self.include_base.setChecked(self.context["include_base"])
            self.group_spec.setEnabled(not self.busy)
            size = self.context.get("size")
            self.dimensions.setText(tr("{v0} × {v1} 像素", v0=size[0], v1=size[1]) if size else tr("待检查"))
            self.output_rows["base"].setVisible(self.include_base.isChecked())
        if group:
            # Keep the image viewport fixed while the optional third delivery row changes.
            self.outputs.setFixedHeight(3 * max(34, self.fontMetrics().height()+16) + 12)
        else:
            self.outputs.setMinimumHeight(0)
            self.outputs.setMaximumHeight(16777215)
        self.action.setText(title)
        self.action.setEnabled(bool(self.context.get("can_export")) and not self.busy)
        self.open_output.setVisible(bool(self.delivery_directory))
        self.open_output.setEnabled(not self.busy)
        message = self.task_result.get("message") or self.context.get("message", "")
        if not message and not self.context.get("can_preview") and not self.context.get("can_export"):
            message = tr("采用底图后，可在此检查输出范围与规格。")
        self.hint.setText(message)
        self.hint.setVisible(bool(message))

    def _refresh_canvas(self):
        if self._shown == self.view:
            if self._preview_loading:
                tag = tr("正在读取预览…")
            elif self._preview_failed:
                tag = tr("需处理")
            elif self._detail_error_message and self.image._pixmap is not None:
                tag = tr("普通预览 · 高清不可用")
            else:
                tag = tr("范围检查") if self.view == "range" else tr("已采用")
            message = self._preview_message
        elif self.context.get("can_preview"):
            tag = tr("待查看")
            message = tr("正在读取预览…")
        else:
            tag = tr("待准备")
            message = tr("正在检查工程底图与流星选区。") if self.context.get("stitch_group") else tr("采用底图后，可在此预览导出效果。")
        no_image = self.image._pixmap is None
        departing = self._empty_exit.prepare(not no_image and not self._preview_loading)
        self.empty_overlay.hint.setText(message or tr("等待导出预览。"))
        self.canvas_stack.setCurrentWidget(self.empty_overlay if no_image else self.image)
        if departing:
            self._empty_exit.play()
        self.preview_notice.setText(message)
        self.preview_notice.setVisible(bool(message) and not no_image)
        show_status = self._preview_loading or self._preview_failed or bool(self._detail_error_message)
        self.canvas_tag.setVisible(not no_image and show_status)
        self.canvas_tag.setText(tag)
        self.canvas_tag.adjustSize()
        self.canvas_tag.raise_()
        self.retry_preview.setVisible(self._preview_failed)
        self.retry_preview.setEnabled(not self.busy)

    def set_detail_error(self, message):
        self._detail_error_message = message
        self.image.setToolTip(message)
        self._refresh_canvas()

    def _retry_preview(self):
        self._clear_preview()
        self._refresh_canvas()
        self._schedule_preview()

    def _refresh_items(self):
        delivery = self.context.get("delivery") or {}
        records = {
            item["key"]: {**item, "state": "completed", "directory": self.delivery_directory}
            for item in delivery.get("files", [])
        }
        state = self._output_result.get("state")
        layer_only = self.context.get("meteor_layer_only", False)
        for key, row in self.output_rows.items():
            row.setVisible(key in ("meteors", "mask") if layer_only else key != "mask")
            index = {"meteors": 1, "mask": 2}.get(key, row.index) if layer_only else row.index
            row.number.setText(f"{index:02d}")
            record = records.get(key, {})
            if state in ("running", "failed", "cancelled", "stale"):
                record = {"state": state, "message": self._output_result.get("message", "")}
            row.show_record(record)

    def _refresh_checks(self):
        inspection = self.context.get("inspection") or {}
        for name, widget in (("enabled_count", self.enabled_count), ("boundary_count", self.boundary_count)):
            count = inspection.get(name, self.context.get(name))
            widget.setText(tr("未检查") if count is None else str(count))
            if widget.property("uncheckedRange") != (count is None):
                widget.setProperty("uncheckedRange", count is None)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
        can_inspect = bool(self.context.get("can_inspect", self.context.get("can_preview"))) and not self.busy
        self.inspect_button.setEnabled(can_inspect)
        issues = inspection.get("issues", [])
        previous = self.issues.currentIndex()
        with QSignalBlocker(self.issues):
            self.issues.clear()
            for index, issue in enumerate(issues, 1):
                if issue.get("code") == "clipped":
                    severity = tr("已确认") if issue.get("severity") == "warning" else tr("待确认")
                else:
                    severity = tr("需处理") if issue.get("severity") == "error" else tr("提示")
                self.issues.addItem(f"{severity} · {index}", issue)
            if issues:
                self.issues.setCurrentIndex(max(0, min(previous, len(issues) - 1)))
        self.issues.setVisible(bool(issues))
        self.confirm_clipped.setVisible(bool(inspection.get("clipped_confirmation")))
        self.confirm_clipped.setEnabled(not self.busy)
        self._show_issue()

    def _confirm_clipping(self):
        inspection = self.context.get("inspection") or {}
        token = inspection.get("clipped_confirmation")
        if not token or self.busy:
            return
        issues = [issue["message"] for issue in inspection["issues"] if issue.get("code") == "clipped"]
        message = tr("正式输出会保留下列选区在画布内的像素。\n\n") + "\n".join(issues)
        if QMessageBox.question(self, tr("确认部分裁切"), message, QMessageBox.Yes | QMessageBox.Cancel,
                                QMessageBox.Cancel) == QMessageBox.Yes:
            self.settings_requested.emit({"clipped_confirmation": token})

    def _issue(self):
        return self.issues.currentData() or {}

    def _show_issue(self, index=-1):
        issue = self._issue()
        description = issue.get("message", "")
        self.issue_detail.setText(description)
        self.issue_detail.setVisible(bool(description))
        bbox = issue.get("bbox")
        self.locate_issue.setVisible(bbox is not None)
        self.locate_issue.setEnabled(bool(self.context.get("can_preview")))
        target = issue.get("target") or self.context.get("navigation")
        for key, button in self.range_nav.items():
            button.setVisible(key == target or bbox is not None)
            button.setEnabled(not self.busy)
        if self.view != "range" or not bbox:
            self.image.set_point(None)
            return
        left, top, right, bottom = bbox
        self.image.set_point(
            ((left + right) / 2, (top + bottom) / 2), (left, top, right - left, bottom - top),
        )

    def _locate_issue(self):
        self.set_view("range")
        self.image.fit_image()
        self._show_issue()
        self.issue_located.emit()
        highlight(self.views["range"])
