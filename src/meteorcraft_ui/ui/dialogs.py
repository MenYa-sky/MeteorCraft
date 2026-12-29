"""Project dialogs."""

from datetime import date
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout,
)

from ..sky_hints import DEFAULT_RADIUS, REGIONS, UNKNOWN_SKY, hint_settings, merge_hint_settings, named_regions
from .motion import highlight


class NewProjectDialog(QDialog):
    """Collect project details and leave creation to the application controller."""

    create_requested = pyqtSignal(str, str)

    def __init__(self, parent=None, default_directory: str = ""):
        super().__init__(parent)
        self.setWindowTitle("新建项目")
        self.setMinimumWidth(430)
        self.resize(640, self.sizeHint().height())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 20)
        layout.setSpacing(16)

        heading = QLabel("新建项目")
        heading.setProperty("role", "heading")
        layout.addWidget(heading)

        self.name_edit = QLineEdit("未命名项目")
        self.name_edit.setAccessibleName("项目名称")
        self.directory_edit = QLineEdit(default_directory or str(Path.home()))
        self.directory_edit.setAccessibleName("保存位置")
        browse = QPushButton("浏览…")
        browse.setAutoDefault(False)
        browse.clicked.connect(self._browse)
        directory_row = QHBoxLayout()
        directory_row.setSpacing(8)
        directory_row.addWidget(self.directory_edit, 1)
        directory_row.addWidget(browse)

        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)
        form.addRow("项目名称", self.name_edit)
        form.addRow("保存位置", directory_row)
        layout.addLayout(form)

        help_text = QLabel("将创建单个 .mcproj 工程文件，原片保留在原位置。")
        help_text.setProperty("role", "caption")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)

        self._error = QLabel()
        self._error.setProperty("role", "error")
        self._error.setTextFormat(Qt.TextFormat.PlainText)
        self._error.setWordWrap(True)
        self._error.hide()
        layout.addWidget(self._error)
        self.name_edit.textEdited.connect(self._error.hide)
        self.directory_edit.textChanged.connect(self._error.hide)

        cancel = QPushButton("取消")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        create = QPushButton("创建并进入")
        create.setProperty("role", "primary")
        create.setDefault(True)
        create.clicked.connect(self._request_create)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(create)
        layout.addLayout(buttons)

        self.name_edit.setFocus()
        self.name_edit.selectAll()

    def set_error(self, message: str, field=None):
        self._error.setText(message)
        self._error.setVisible(bool(message))
        if message:
            highlight(field if field is not None else self._error, error=True)

    def _browse(self):
        directory = QFileDialog.getExistingDirectory(
            self, "选择项目保存位置", self.directory_edit.text(),
        )
        if directory:
            self.directory_edit.setText(directory)

    def _request_create(self):
        name = self.name_edit.text().strip()
        directory = self.directory_edit.text().strip()
        if not name:
            self.set_error("请输入项目名称。", self.name_edit)
            self.name_edit.setFocus()
        elif not directory:
            self.set_error("请选择项目的保存位置。", self.directory_edit)
            self.directory_edit.setFocus()
        else:
            self.create_requested.emit(name, directory)


class UnsavedChangesDialog(QDialog):
    """A themed, deterministic confirmation with an explicit choice."""

    SAVE = 1
    DISCARD = 2

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("保存项目")
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 20)
        layout.setSpacing(16)
        heading = QLabel("项目有未保存的修改。")
        heading.setProperty("role", "heading")
        layout.addWidget(heading)
        layout.addWidget(QLabel("离开前是否保存？"))
        actions = QHBoxLayout()
        cancel = QPushButton("取消")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        discard = QPushButton("不保存")
        discard.setAutoDefault(False)
        discard.clicked.connect(lambda: self.done(self.DISCARD))
        save = QPushButton("保存并继续")
        save.setProperty("role", "primary")
        save.setDefault(True)
        save.clicked.connect(lambda: self.done(self.SAVE))
        actions.addWidget(cancel)
        actions.addStretch()
        actions.addWidget(discard)
        actions.addWidget(save)
        layout.addLayout(actions)


class SolverSettingsDialog(QDialog):
    """Confirm the photo and optional sky information for automatic positioning."""

    _LENS_FIELDS = (
        ("focal_mm", "镜头焦距（mm）", 14, 200),
        ("sensor_width_mm", "传感器宽度（mm）", 10, 60),
    )
    _HINT_FIELDS = (
        ("ra_deg", "赤经（°）", 0, 360),
        ("dec_deg", "赤纬（°）", -80, 80),
        ("search_radius_deg", "搜索半径（°）", 0, 20),
    )

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("自动定位设置")
        self.setMinimumWidth(430)
        self._settings = dict(settings)
        self._saved_hint = merge_hint_settings(settings, {})
        self._result = {}
        self.fields = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 20)
        layout.setSpacing(12)
        heading = QLabel("自动定位设置")
        heading.setProperty("role", "heading")
        layout.addWidget(heading)
        form = QFormLayout()
        form.setVerticalSpacing(8)
        self._add_field(form, "date", "拍摄日期", "YYYY-MM-DD", value=settings.get("date"))
        for key, name, low, high in self._LENS_FIELDS:
            self._add_field(form, key, name, f"{low}–{high}", value=settings.get(key))
        self.sky_hint = QComboBox()
        self.sky_hint.setEditable(True)
        self.sky_hint.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.sky_hint.setAccessibleName("大致拍摄天区")
        self.sky_hint.addItem(UNKNOWN_SKY)
        self.sky_hint.addItems(REGIONS)
        self._saved_hint_option = None
        if self._saved_hint["hint_search_enabled"]:
            label = self._saved_hint["sky_hint"].strip()
            if not label or label == UNKNOWN_SKY:
                label = "坐标提示"
            else:
                listed = named_regions(label)
                saved = self._saved_hint["hint_regions"]
                if listed and len(saved) == 1 and saved[0] != listed[0]:
                    label = f"自定义坐标（原提示：{label}）"
            self._saved_hint_option = f"沿用已保存的提示：{label}"
            self.sky_hint.addItem(self._saved_hint_option)
            self.sky_hint.setCurrentIndex(self.sky_hint.count() - 1)
        self.sky_hint.currentTextChanged.connect(self._clear_error)
        form.addRow("大致拍摄天区（可选）", self.sky_hint)
        layout.addLayout(form)

        note = QLabel("不知道拍向哪里也能开始。选择常见天区可缩小搜索范围，定位仍需通过星点验证。")
        note.setWordWrap(True)
        note.setProperty("role", "caption")
        layout.addWidget(note)
        self.advanced = QCheckBox("高级：按赤经／赤纬提示")
        layout.addWidget(self.advanced)
        self.hints = QFormLayout()
        self.hints.setVerticalSpacing(8)
        for key, name, low, high in self._HINT_FIELDS:
            value = (self._saved_hint[key] if self._saved_hint["hint_search_enabled"]
                     else DEFAULT_RADIUS if key == "search_radius_deg" else None)
            self._add_field(self.hints, key, name, f"{low}–{high}", value=value)
        layout.addLayout(self.hints)
        self.advanced.toggled.connect(self._update_hints)
        self._update_hints(False)

        self._error = QLabel()
        self._error.setProperty("role", "error")
        self._error.setWordWrap(True)
        self._error.hide()
        layout.addWidget(self._error)
        buttons = QHBoxLayout()
        cancel = QPushButton("取消")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        confirm = QPushButton("开始自动定位")
        confirm.setProperty("role", "primary")
        confirm.setDefault(True)
        confirm.clicked.connect(self._confirm)
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(confirm)
        layout.addLayout(buttons)

    def _add_field(self, form, key, name, placeholder, *, value):
        edit = QLineEdit("" if value is None else str(value))
        edit.setAccessibleName(name)
        edit.setPlaceholderText(placeholder)
        edit.textChanged.connect(self._clear_error)
        self.fields[key] = edit
        form.addRow(name, edit)

    def _clear_error(self):
        if hasattr(self, "_error"):
            self._error.hide()

    def _update_hints(self, enabled):
        self.sky_hint.setEnabled(not enabled)
        for key, *_ in self._HINT_FIELDS:
            edit = self.fields[key]
            edit.setVisible(enabled)
            self.hints.labelForField(edit).setVisible(enabled)
        if enabled:
            highlight(self.fields[self._HINT_FIELDS[0][0]])
        self._clear_error()

    def _show_error(self, key, message):
        self._error.setText(message)
        self._error.show()
        field = self.sky_hint if key == "sky_hint" else self.fields[key]
        field.setFocus(Qt.FocusReason.OtherFocusReason)
        highlight(field, error=True)

    def _confirm(self):
        day = self.fields["date"].text().strip()
        try:
            parsed = date.fromisoformat(day)
            if parsed.isoformat() != day or not 1900 <= parsed.year <= 2100:
                raise ValueError
        except ValueError:
            self._show_error("date", "请输入 1900–2100 年内的拍摄日期（YYYY-MM-DD）。")
            return
        use_coordinates = self.advanced.isChecked()
        settings = dict(self._settings, date=day, blind_enabled=True)
        limits = self._LENS_FIELDS + (self._HINT_FIELDS if use_coordinates else ())
        for key, name, low, high in limits:
            try:
                value = float(self.fields[key].text().strip())
                if not low <= value <= high:
                    raise ValueError
            except ValueError:
                self._show_error(key, f"请输入 {low}–{high} 范围内的{name}。")
                return
            settings[key] = value
        if use_coordinates:
            hint = hint_settings("", [[settings["ra_deg"], settings["dec_deg"]]], settings["search_radius_deg"])
        else:
            text = self.sky_hint.currentText().strip()
            if text == self._saved_hint_option:
                hint = self._saved_hint
            elif not text or text == UNKNOWN_SKY:
                hint = hint_settings()
            else:
                regions = named_regions(text)
                if not regions:
                    self._show_error("sky_hint", "未收录这个名称。请选择列表中的天区，或选“不知道，自动识别”。")
                    return
                hint = hint_settings(text, regions)
        self._result = {**settings, **hint}
        self.accept()

    def result_settings(self):
        return dict(self._result)
