"""Read-only material views and requests for project mutations."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
import stat

from PyQt6.QtCore import (
    QAbstractTableModel, QEvent, QItemSelectionModel, QModelIndex, QSize, QSignalBlocker, Qt, pyqtSignal,
)
from PyQt6.QtGui import QAction, QColor, QImage, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QBoxLayout, QButtonGroup, QComboBox, QHeaderView, QHBoxLayout,
    QLineEdit, QPushButton, QSizePolicy, QStackedWidget, QStyle, QStyledItemDelegate,
    QVBoxLayout, QWidget,
)

from .import_dialog import ImportMaterialsDialog
from .item_hover import HoverMenu
from .motion import highlight
from .theme import TOKENS
from .widgets import bind_glyph, frame, glyph_pixmap, label, scroll_area, set_action_height
from .workflow_motion import DisclosureArrow, DisclosureButton, MaterialTable


PURPOSES = {"base": "底图照片", "ha": "Hα 照片", "meteor": "流星照片", "unknown": "用途待确认"}
USAGES = {"base": "底图", "ha": "Hα", "meteor": "流星", "both": "底图＋流星"}
ROLES = {"sky": "含天空", "mixed": "含天空（局部地景）", "ground": "纯地景"}
ROLE_CHOICES = dict(ROLES, unclassified="待分类")
FILTERS = {"all": "全部", "waiting": "待确认", "problem": "需处理", "disabled": "未参与"}
_TIFF_SUFFIXES = {".tif", ".tiff"}


def _drop_path_mode(path):
    try:
        info = path.lstat()
    except (OSError, ValueError):
        return 0
    if getattr(info, "st_reparse_tag", None) == stat.IO_REPARSE_TAG_MOUNT_POINT:
        return 0
    return info.st_mode


def _is_dropped_tiff(path, mode):
    return path.suffix.lower() in _TIFF_SUFFIXES and stat.S_ISREG(mode)


def _can_preview_drop(path):
    mode = _drop_path_mode(path)
    return stat.S_ISDIR(mode) or _is_dropped_tiff(path, mode)


def _collect_dropped_tiffs(paths):
    files = {}
    for path in paths:
        mode = _drop_path_mode(path)
        if _is_dropped_tiff(path, mode):
            files[path] = None
        elif stat.S_ISDIR(mode):
            try:
                children = sorted(path.iterdir(), key=lambda child: (child.name.casefold(), child.name))
            except OSError:
                continue
            for child in children:
                if child.suffix.lower() in _TIFF_SUFFIXES and stat.S_ISREG(_drop_path_mode(child)):
                    files[child] = None
    return [str(path) for path in files]


def _record(value):
    return value if isinstance(value, dict) else {}


def _text(value):
    return value if isinstance(value, str) else ""


@dataclass(frozen=True)
class Material:
    source_id: str
    path: str
    usage: str
    role: str
    size: tuple
    depth: str
    base_enabled: bool
    meteor_enabled: bool
    location: str
    status: str
    recorded_problem: str
    confirmed_by: str = ""
    suggested_role: str = ""
    classification_reason: str = ""
    preview_error: str = ""
    group_id: str = "ungrouped"
    group_name: str = ""
    source_problem: str = ""
    ha_enabled: bool = True

    @classmethod
    def from_source(cls, source, groups=None):
        astrometry = _record(source.get("astrometry"))
        solve = _record(source.get("last_catalog_solve"))
        suggestion = _record(source.get("classification_suggestion"))
        role = _text(source.get("content_role"))
        status = _text(source.get("status"))
        problem = _text(source.get("error"))
        if solve.get("status") == "failed":
            location = "需处理"
            problem = _text(solve.get("reason")) or problem or "自动定位未通过"
        elif solve.get("status") in ("solved", "reused") or (
            isinstance(astrometry.get("image_signature"), (list, tuple)) and _record(astrometry.get("payload"))
        ):
            location = "有定位记录"
        elif role == "ground":
            location = "—"
        else:
            location = "尚未定位"

        size = source.get("image_size") or _record(astrometry.get("report")).get("size")
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            size = ()
        depth = source.get("bit_depth") or source.get("bits_per_sample")
        group_id = source.get("group_id") or "ungrouped"
        return cls(
            source["id"], source.get("path", ""), _text(source.get("usage")),
            role, tuple(size), f"{depth} 位" if depth else "—",
            bool(source.get("base_enabled", source.get("enabled", True))),
            bool(source.get("meteor_enabled", source.get("enabled", True))),
            location, status, problem,
            _text(source.get("role_confirmed_by")),
            _text(suggestion.get("suggested_role")),
            _text(suggestion.get("error")) or _text(suggestion.get("reason")),
            group_id=group_id, group_name=(groups or {}).get(group_id, ""),
            ha_enabled=bool(source.get("ha_enabled", source.get("enabled", True))),
            source_problem=_text(source.get("error")),
        )

    @property
    def key(self):
        return self.source_id, self.path

    @property
    def name(self):
        return PureWindowsPath(self.path).name or self.source_id

    @property
    def problem(self):
        return " · ".join(filter(None, (self.recorded_problem, self.preview_error)))

    @property
    def waiting(self):
        return self.usage not in USAGES or (self.usage != "ha" and self.role not in ROLES)

    @property
    def classification(self):
        if self.role in ROLES:
            return ROLES[self.role]
        if self.suggested_role in ROLES:
            return f"待确认 · 建议{ROLES[self.suggested_role]}"
        return "待确认"

    def belongs_to(self, purpose):
        if purpose == "unknown":
            return self.usage not in USAGES
        return self.usage == purpose or (self.usage == "both" and purpose in ("base", "meteor"))

    def participates(self, purpose):
        if not self.belongs_to(purpose) or purpose == "unknown":
            return None
        if purpose == "ha":
            return self.ha_enabled
        return self.base_enabled if purpose == "base" else self.meteor_enabled

    def matches(self, status, purpose):
        return {
            "all": True,
            "waiting": self.waiting,
            "problem": bool(self.problem),
            "disabled": self.participates(purpose) is False,
        }[status]


def base_position_step(project, project_dir=None):
    mode = _record(project.get("panorama")).get("mode")
    if project.get("panorama_mode_confirmed") is True and mode in ("local", "surround"):
        return "relative"
    return "type"


class MaterialThumbnailDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        pixmap = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(pixmap, QPixmap):
            style_option = type(option)(option)
            self.initStyleOption(style_option, index)
            style_option.icon = type(style_option.icon)()
            style_option.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, style_option, painter, style_option.widget)
            logical = pixmap.size() / pixmap.devicePixelRatioF()
            rect = QStyle.alignedRect(Qt.LayoutDirection.LeftToRight, Qt.AlignmentFlag.AlignCenter, logical, option.rect)
            painter.drawPixmap(rect, pixmap)
        else:
            super().paint(painter, option, index)
        if option.state & QStyle.StateFlag.State_Selected:
            stripe = option.rect.adjusted(0, 2, 0, -2)
            stripe.setWidth(2)
            painter.fillRect(stripe, QColor(TOKENS["accent_outline"]))


class MaterialsModel(QAbstractTableModel):
    enabled_requested = pyqtSignal(str, str, bool)

    HEADERS = ("缩略图", "文件名", "参与", "类型", "定位", "位深", "问题", "操作")
    THUMBNAIL, NAME, PARTICIPATION, ROLE, LOCATION, DEPTH, PROBLEM, REMOVE = range(len(HEADERS))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []
        self.purpose = "base"
        self.busy = False
        self._thumbnails = OrderedDict()
        self._thumbnail_errors = OrderedDict()
        self._thumbnail_pending = None
        self.thumbnail_capacity = 128
        self.refresh_colors()

    def set_rows(self, rows, purpose):
        if self.rows == rows and self.purpose == purpose:
            return
        self.beginResetModel()
        self.rows = rows
        self.purpose = purpose
        self.endResetModel()

    def set_busy(self, busy):
        if self.busy != busy:
            self.busy = busy
            if self.rows:
                self.dataChanged.emit(
                    self.index(0, self.PARTICIPATION),
                    self.index(len(self.rows) - 1, self.PARTICIPATION),
                )

    def refresh_colors(self):
        self._placeholder = glyph_pixmap("materials", 20, "text_tertiary")
        if self.rows:
            self.dataChanged.emit(
                self.index(0, self.THUMBNAIL), self.index(len(self.rows) - 1, self.LOCATION),
                [Qt.ItemDataRole.DecorationRole, Qt.ItemDataRole.ForegroundRole],
            )

    def set_thumbnail(self, material, image, error=""):
        if self._thumbnail_pending == material.key:
            self._thumbnail_pending = None
        self._thumbnail_errors.pop(material.key, None)
        if image is not None and not image.isNull():
            thumb = image.scaled(56, 37, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self._thumbnails[material.key] = QPixmap.fromImage(thumb)
            self._thumbnails.move_to_end(material.key)
            while len(self._thumbnails) > self.thumbnail_capacity:
                self._thumbnails.popitem(last=False)
        else:
            self._thumbnails.pop(material.key, None)
        if error:
            self._thumbnail_errors[material.key] = error
            while len(self._thumbnail_errors) > self.thumbnail_capacity:
                self._thumbnail_errors.popitem(last=False)
        self._refresh_thumbnail(material)

    def thumbnail_known(self, material):
        return material.key in self._thumbnails or material.key in self._thumbnail_errors

    def set_thumbnail_pending(self, material):
        self._thumbnail_pending = material.key
        self._refresh_thumbnail(material)

    def _refresh_thumbnail(self, material):
        for row, value in enumerate(self.rows):
            if value.key == material.key:
                index = self.index(row, self.THUMBNAIL)
                self.dataChanged.emit(index, index)
                break

    def clear_thumbnails(self):
        self._thumbnails.clear()
        self._thumbnail_errors.clear()
        self._thumbnail_pending = None

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter if section in (self.NAME, self.PROBLEM) else Qt.AlignmentFlag.AlignCenter)
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole and 0 <= section < len(self.HEADERS):
            return self.HEADERS[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        material = self.rows[index.row()]
        column = index.column()
        if role == Qt.ItemDataRole.TextAlignmentRole and column in (self.THUMBNAIL, self.DEPTH, self.PARTICIPATION):
            return int(Qt.AlignmentFlag.AlignCenter)
        name = material.name
        if material.usage == "both":
            name += "  ·  共用"

        if material.group_id != "ungrouped" and material.group_name:
            name += f"  ·  {material.group_name}"

        values = (
            "", name, "—" if material.participates(self.purpose) is None else "",
            material.classification, material.location, material.depth,
            material.problem or ("请确认用途" if material.usage not in USAGES else ""), "",
        )
        if role == Qt.ItemDataRole.DisplayRole:
            if column == self.THUMBNAIL:
                if material.key in self._thumbnail_errors:
                    return "读取失败"
                if material.key == self._thumbnail_pending:
                    return "加载中…"
            return values[column]
        if role == Qt.ItemDataRole.DecorationRole and column == self.THUMBNAIL:
            if material.key in self._thumbnail_errors or material.key == self._thumbnail_pending:
                return None
            return self._thumbnails.get(material.key, self._placeholder)
        if role == Qt.ItemDataRole.CheckStateRole and column == self.PARTICIPATION:
            participating = material.participates(self.purpose)
            if participating is not None:
                return Qt.CheckState.Checked if participating else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.ToolTipRole:
            if column == self.THUMBNAIL and material.key not in self._thumbnails:
                return self._thumbnail_errors.get(material.key, "缩略图尚未加载")
            if column == self.NAME:
                return material.path + (f"\n同镜头组 · {material.group_name}" if material.group_name else "")
            if column == self.ROLE and material.classification_reason:
                return f"{material.classification}\n{material.classification_reason}"
            return values[column]
        if role == Qt.ItemDataRole.ForegroundRole:
            if column == self.ROLE and material.role not in ROLES:
                return QColor(TOKENS["st_wait"])
            if column == self.LOCATION and material.location == "需处理":
                return QColor(TOKENS["st_err"])
        return None

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid() and index.column() == self.PARTICIPATION and not self.busy:
            if self.rows[index.row()].participates(self.purpose) is not None:
                flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.CheckStateRole or not (self.flags(index) & Qt.ItemFlag.ItemIsUserCheckable):
            return False
        material = self.rows[index.row()]
        checked = value == Qt.CheckState.Checked
        if material.participates(self.purpose) == checked:
            return False
        self.enabled_requested.emit(material.source_id, self.purpose, checked)
        return True


class MaterialPreview(QWidget):
    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self._label = label()
        self._label.setObjectName("materialPreview")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setWordWrap(True)
        self._label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        box.addWidget(self._label)
        self.setFixedHeight(150)
        self._image = QImage()

    def set_result(self, image=None, message=""):
        self._image = image if image is not None else QImage()
        self._label.setToolTip(message)
        if self._image.isNull():
            self._label.setText(message)
        else:
            self._fit()

    def _fit(self):
        if not self._image.isNull():
            ratio = self.devicePixelRatioF()
            width, height = self.width() - 12, self.height() - 12
            size = QSize(max(1, round(width * ratio)), max(1, round(height * ratio)))
            scaled = self._image.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            pixmap = QPixmap.fromImage(scaled)
            pixmap.setDevicePixelRatio(ratio)
            self._label.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


def detail_group(title, *, expanded=True, hint="", summary=None):
    card = frame("group")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(12, 7, 12, 8)
    layout.setSpacing(0)
    toggle = DisclosureButton()
    toggle.setAccessibleName(title)
    toggle.setProperty("role", "group")
    toggle.setFixedHeight(24)
    toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    toggle.setCheckable(True)
    toggle.setChecked(expanded)
    toggle_row = QHBoxLayout(toggle)
    toggle_row.setContentsMargins(0, 0, 0, 0)
    toggle_row.setSpacing(6)
    caption = label(title, "groupTitle")
    arrow = DisclosureArrow()
    for child in (caption, arrow):
        child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    toggle_row.addWidget(caption)
    if hint:
        toggle.setToolTip(hint)
    toggle_row.addStretch()
    if summary is not None:
        summary.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        toggle_row.addWidget(summary)
    toggle_row.addWidget(arrow)
    layout.addWidget(toggle)
    if hint:
        layout.addSpacing(8)
        layout.addWidget(label(hint, "groupHint", wrap=True))
    body = QWidget()
    body_layout = QVBoxLayout(body)
    body_layout.setContentsMargins(0, 0, 0, 0)
    body_layout.setSpacing(8)
    layout.addWidget(toggle.bind_body(body, arrow))
    return card, body_layout


class MaterialInspector(QWidget):
    ha_requested = pyqtSignal()
    usage_requested = pyqtSignal(str, str)
    role_requested = pyqtSignal(str, str)
    classify_requested = pyqtSignal(str)
    review_requested = pyqtSignal(str)
    panorama_requested = pyqtSignal()
    meteor_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)
        outer.addWidget(label("当前照片", "tileTitle"))
        details = QWidget()
        box = QVBoxLayout(details)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        self.no_selection = label("选择列表中的照片查看详情。", "caption", wrap=True)
        box.addWidget(self.no_selection)
        self.empty_guide = QWidget()
        guide = QVBoxLayout(self.empty_guide)
        guide.setContentsMargins(0, 0, 0, 0)
        guide.addWidget(label("导入素材后，可在此查看照片详情", "caption", wrap=True))
        for number, step in enumerate(("导入底图、Hα 或流星照片", "生成全景底图", "检测并合成流星"), 1):
            line = QHBoxLayout()
            badge = label(str(number))
            badge.setObjectName("materialStepNumber")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedSize(22, 22)
            line.addWidget(badge)
            line.addWidget(label(step, "caption", wrap=True), 1)
            guide.addLayout(line)
        box.addWidget(self.empty_guide)
        self.preview = MaterialPreview()
        box.addWidget(self.preview)
        self.retry_preview = QPushButton("重新读取预览")
        self.retry_preview.hide()
        box.addWidget(self.retry_preview)
        self.metadata, fields = detail_group("照片信息")
        self.values = {}
        for name in ("文件", "尺寸", "用途", "类型", "状态"):
            row = QHBoxLayout()
            caption = label(name, "caption")
            caption.setFixedWidth(56)
            row.addWidget(caption)
            if name == "类型":
                self.role_caption = caption
            value = label(wrap=True)
            value.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row.addWidget(value, 1)
            fields.addLayout(row)
            self.values[name] = value

        path = QLineEdit()
        path.setReadOnly(True)
        path.setMinimumWidth(0)
        path.setAccessibleName("原片路径")
        self.path = path
        fields.addWidget(label("原片路径", "caption"))
        fields.addWidget(path)
        box.addWidget(self.metadata)

        self.classification_card, classification = detail_group("分类确认")
        self.classification_note = label(role="caption", wrap=True)
        classification.addWidget(self.classification_note)
        self.role_choice = QComboBox()
        self.role_choice.setAccessibleName("照片类型")
        for key, name in ROLE_CHOICES.items():
            self.role_choice.addItem(name, key)
        self.role_choice.currentIndexChanged.connect(self._update_edit_controls)
        classification.addWidget(self.role_choice)
        self.apply_role = QPushButton("应用分类")
        self.apply_role.clicked.connect(self._request_role)
        classification.addWidget(self.apply_role)
        box.addWidget(self.classification_card)

        self.processing_card, processing = detail_group("高级处理", expanded=False)
        self.classify_button = QPushButton("重新检查分类")
        self.classify_button.hide()
        self.classify_button.clicked.connect(self._request_classify)
        processing.addWidget(self.classify_button)
        self.manage_materials = QPushButton("管理所选素材…")
        processing.addWidget(self.manage_materials)
        box.addWidget(self.processing_card)

        self.usage_card, controls_layout = detail_group("修改用途")
        self.usage_choice = QComboBox()
        self.usage_choice.setAccessibleName("素材用途")
        self.usage_choice.addItem("选择用途", "")
        for key, name in USAGES.items():
            self.usage_choice.addItem(name, key)
        self.usage_choice.currentIndexChanged.connect(self._update_edit_controls)
        controls_layout.addWidget(self.usage_choice)
        self.apply_usage = QPushButton("应用用途")
        self.apply_usage.setProperty("role", "primary")
        set_action_height(self.apply_usage)
        self.apply_usage.clicked.connect(self._request_usage)
        controls_layout.addWidget(self.apply_usage)
        box.addWidget(self.usage_card)
        box.addStretch()

        outer.addWidget(scroll_area(details), 1)
        self.summary = label(role="caption", wrap=True)
        outer.addWidget(self.summary)
        self.next_action = QPushButton()
        self.next_action.setObjectName("materialNext")
        set_action_height(self.next_action)
        self.next_action.setProperty("role", "primary")
        self.next_action.setEnabled(False)
        self.next_action.clicked.connect(self._request_next_page)
        self._show_next_hint = True
        self.next_hint = label(role="caption", wrap=True)
        outer.addWidget(self.next_hint)
        self.base_link = QPushButton("前往全景底图 →")
        self.base_link.setProperty("role", "subtle")
        self.base_link.clicked.connect(self.panorama_requested.emit)
        self.base_link.hide()
        outer.addWidget(self.base_link)
        outer.addWidget(self.next_action)

        self._material = None
        self._busy = False
        self._purpose = "base"
        self._base_step = "type"
        self._participating = 0
        self._pending_classifications = 0
        self._valid_meteor_base = False
        self._current_stale = False
        self.set_material(None, "base")

    def set_material(self, material, purpose, show_location=True):
        previous = self._material
        self._material = material
        self.no_selection.setVisible(material is None)
        for widget in (self.preview, self.metadata, self.classification_note,
                       self.role_choice, self.apply_role):
            widget.setVisible(material is not None)
        self.usage_card.setVisible(material is not None and purpose == "unknown")
        self.classification_card.hide()
        self.role_caption.hide()
        self.values["类型"].hide()
        if material is None:
            self._update_edit_controls()
            return
        usage = USAGES.get(material.usage, "待确认")
        size = " × ".join(map(str, material.size)) if material.size else "—"
        participation = material.participates(purpose)
        state = "待确认用途" if participation is None else ("参与" if participation else "未参与")
        statuses = [state, material.location] if show_location else [state]
        if show_location and material.status and material.status not in ("待对齐", state, material.location):
            statuses.append(material.status)
        if material.problem:
            statuses.append(material.problem)
        self.values["文件"].setText(material.name)
        self.values["尺寸"].setText(f"{size}  ·  {material.depth}")
        self.values["用途"].setText(usage + ("（共用）" if material.usage == "both" else ""))
        self.values["类型"].setText(material.classification)
        confirmed = {
            "user": "已人工确认",
            "automatic_intake": "已自动采用",
            "automatic_star_validation": "已自动采用",
            "reused_project": "已复用已有分类",
        }.get(material.confirmed_by, "待确认" if material.role not in ROLES else "已有分类记录")
        suggested = ROLE_CHOICES.get(material.suggested_role, "暂无")
        note = f"{confirmed} · 分类建议：{suggested}"
        if material.classification_reason:
            note += "\n" + material.classification_reason
        self.classification_note.setText(note)
        self.values["状态"].setText(" · ".join(statuses))
        if self.path.text() != material.path:
            self.path.setText(material.path)
            self.path.setCursorPosition(0)
            self.path.setToolTip(material.path)
        if previous is None or previous.key != material.key or previous.usage != material.usage:
            self.usage_choice.setCurrentIndex(max(0, self.usage_choice.findData(material.usage)))
        if previous is None or previous.key != material.key or previous.role != material.role:
            self.role_choice.setCurrentIndex(self.role_choice.findData(
                material.role if material.role in ROLES else "unclassified",
            ))
        self._update_edit_controls()

    def set_busy(self, busy):
        self._busy = busy
        self._update_edit_controls()

    def set_meteor_base_valid(self, valid):
        if self._valid_meteor_base != valid:
            self._valid_meteor_base = valid
            self._update_edit_controls()
            self._update_next_hint()

    def _update_edit_controls(self):
        self.usage_choice.setEnabled(not self._busy)
        self.role_choice.setEnabled(not self._busy and self._purpose == "meteor")
        editable = not self._busy and self._material is not None
        self.apply_role.setEnabled(
            editable and self._purpose == "meteor" and (
                self.role_choice.currentData() != (self._material.role or "unclassified")
                or self._material.confirmed_by != "user"
            )
        )
        can_process = not self._busy and self._purpose in ("base", "meteor") and self._participating > 0
        self.classify_button.setEnabled(can_process and self._purpose == "meteor")
        can_advance = (self._pending_classifications or self._purpose == "base"
                       or self._purpose in ("ha", "meteor"))
        self.next_action.setEnabled(bool(can_advance) and self._participating > 0 and not self._busy)
        self.base_link.setVisible(False)
        self.base_link.setEnabled(not self._busy)
        value = self.usage_choice.currentData()
        self.apply_usage.setEnabled(
            not self._busy and self._material is not None and bool(value) and value != self._material.usage
        )

    def _request_usage(self):
        if self._material is not None and self.apply_usage.isEnabled():
            self.usage_requested.emit(self._material.source_id, self.usage_choice.currentData())

    def _request_role(self):
        if self.apply_role.isEnabled():
            self.role_requested.emit(self._material.source_id, self.role_choice.currentData())

    def _request_classify(self):
        if self.classify_button.isEnabled():
            self.classify_requested.emit(self._purpose)

    def _request_next_page(self):
        if self.next_action.isEnabled():
            if self._purpose == "ha":
                self.ha_requested.emit()
            elif self._pending_classifications:
                self.review_requested.emit(self._purpose)
            else:
                request = self.meteor_requested if self._purpose == "meteor" else self.panorama_requested
                request.emit()

    def set_summary(self, purpose, materials, stale, base_step="type", *, show_next_hint=True):
        self._base_step = base_step
        self._show_next_hint = show_next_hint
        participating = sum(material.participates(purpose) is True for material in materials)
        waiting = sum(material.waiting for material in materials)
        problems = sum(bool(material.problem) for material in materials)
        self._purpose = purpose
        self._participating = participating
        self._pending_classifications = 0
        self.classification_card.hide()
        self.processing_card.hide()
        self._current_stale = stale
        self._update_edit_controls()
        self.summary.setText(f"参与 {participating} 张  ·  需处理 {problems}")
        if purpose == "base":
            self.next_action.setText("选择底图类型 →" if self._base_step == "type" else "前往底图预览 →")
        elif purpose == "ha":
            self.next_action.setText("前往 Hα 对齐与叠加 →")
        elif purpose == "meteor":
            self.next_action.setText("前往流星处理 →")
        self.next_action.setVisible(purpose != "unknown" and participating > 0)
        self._update_next_hint()

    def _update_next_hint(self):
        purpose = self._purpose
        if purpose == "unknown":
            hint = "请先为旧素材确认用途。"
        elif self._pending_classifications:
            hint = "请核对自动分类建议，或手动指定照片类型。"
        elif purpose == "base":
            hint = ""
            if not self._participating:
                hint = "先导入并勾选底图照片。"
            elif self._base_step == "type":
                hint = "选择局部接片或 360° 全景。"
        elif purpose == "ha":
            hint = "" if self._participating else "先导入并勾选 Hα 照片。"
        elif not self._valid_meteor_base:
            hint = "可在流星处理页选择目标底图。"
        else:
            hint = "" if self._participating else "先导入并勾选流星照片。"
        if self._current_stale and purpose == "meteor":
            hint = "\n".join(filter(None, (hint, "素材已变化，需重新标记与对齐。")))
        self.next_hint.setText(hint)
        self.next_hint.setVisible(self._show_next_hint and bool(hint))


class MaterialsPage(QWidget):
    import_requested = pyqtSignal(str)
    enabled_requested = pyqtSignal(str, str, bool)
    preview_requested = pyqtSignal(str)
    remove_requested = pyqtSignal()
    relink_requested = pyqtSignal()
    visible_thumbnail_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(0)
        self._materials = []
        self._stale = {}
        self._base_step = "type"
        self._purpose = "base"
        self._filter = "all"
        self._selected = None
        self._preview_key = None
        self._preview_errors = OrderedDict()
        self._active = False
        self._busy = False
        self.inspector = MaterialInspector()
        self.inspector.retry_preview.clicked.connect(self._retry_preview)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)
        self.tools_bar = QWidget()
        self.toolbar = QBoxLayout(QBoxLayout.Direction.LeftToRight, self.tools_bar)
        self.toolbar.setContentsMargins(0, 0, 0, 0)
        self.toolbar.setSpacing(8)
        tools = QHBoxLayout()
        tools.setSpacing(3)
        purpose_bar = frame("materialPurposeBar")
        purpose_bar.setFixedHeight(TOKENS["toolbar_height"])
        purpose_row = QHBoxLayout(purpose_bar)
        purpose_row.setContentsMargins(3, 2, 3, 2)
        purpose_row.setSpacing(2)
        self.purpose_buttons = self._build_buttons(
            purpose_row, {key: PURPOSES[key] for key in ("base", "ha", "meteor")}, "base", self._change_purpose,
            exclusive=False, role="materialPurpose",
        )
        tools.addWidget(purpose_bar, 0, Qt.AlignmentFlag.AlignVCenter)
        tools.addStretch()
        self.legacy_button = QPushButton()
        self.legacy_button.setProperty("role", "materialFilter")
        self.legacy_button.setCheckable(True)
        self.legacy_button.clicked.connect(
            lambda checked: self._change_purpose("unknown" if checked else "base")
        )
        tools.addWidget(self.legacy_button)
        self.toolbar.addLayout(tools, 1)

        search_row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setAcceptDrops(False)
        self.search.setMinimumWidth(0)
        self.search.setPlaceholderText("按文件名查找")
        self.search.setAccessibleName("按文件名查找")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._refresh)
        search_row.addWidget(self.search, 1)
        self.import_button = self._build_import_button()
        search_row.addWidget(self.import_button)
        self.toolbar.addLayout(search_row)
        outer.addWidget(self.tools_bar)

        self.filters_bar = QWidget()
        filters = QHBoxLayout(self.filters_bar)
        filters.setContentsMargins(0, 0, 0, 0)
        filters.setSpacing(4)
        self.filter_buttons = self._build_buttons(filters, FILTERS, "all", self._change_filter)
        filters.addStretch()
        self.group_filter = QComboBox()
        self.group_filter.setMinimumContentsLength(7)
        self.group_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.group_filter.setAccessibleName("按同镜头组筛选")
        self.group_filter.addItem("全部组", None)
        self.group_filter.currentIndexChanged.connect(self._refresh)
        self.group_filter.hide()
        filters.addWidget(self.group_filter)
        outer.addWidget(self.filters_bar)

        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.table = MaterialTable()
        self.table.setObjectName("materialsTable")
        self.table.setAccessibleName("工程素材")
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.table.setToolTip("Ctrl 或 Shift 选择多张照片。右键可移出当前用途或重关联原照片。")
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setIconSize(QSize(56, 37))
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(44)
        self.model = MaterialsModel(self)
        self.model.enabled_requested.connect(self.enabled_requested.emit)
        self.table.setModel(self.model)
        self.model.modelAboutToBeReset.connect(self.table.stop_import_feedback)
        self.table.setItemDelegateForColumn(self.model.THUMBNAIL, MaterialThumbnailDelegate(self.table))
        self.table.setMouseTracking(True)
        self._hover_row = -1
        self.table.viewport().installEventFilter(self)
        self.table.verticalScrollBar().valueChanged.connect(self._queue_visible_thumbnails)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(44)
        header.setHighlightSections(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        header.setSectionResizeMode(self.model.PROBLEM, QHeaderView.ResizeMode.Stretch)
        for col, width in enumerate((76, 176, 56, 113, 82, 57, 122, 64)):
            self.table.setColumnWidth(col, width)
        self.table.selectionModel().currentRowChanged.connect(self._selection_changed)
        self.table.selectionModel().selectionChanged.connect(self._update_material_actions)
        self.remove_materials_action = QAction(self)
        self.remove_materials_action.triggered.connect(self.remove_requested.emit)
        self.relink_material_action = QAction("重关联原照片…", self)
        self.relink_material_action.triggered.connect(self.relink_requested.emit)
        self.relink_folder_action = QAction("按文件夹关联缺失素材…", self)
        self.manage_menu = HoverMenu(self.inspector.manage_materials)
        self.manage_menu.addAction(self.remove_materials_action)
        self.manage_menu.addAction(self.relink_material_action)
        self.manage_menu.addAction(self.relink_folder_action)
        self.inspector.manage_materials.setMenu(self.manage_menu)
        self.stack.addWidget(self.table)

        self.empty = frame("stage")
        self.empty_card = self.empty  # The canvas now hosts the empty content directly.
        stage = QVBoxLayout(self.empty)
        stage.setContentsMargins(24, 16, 24, 16)
        stage.setSpacing(0)
        stage.addStretch(42)
        icon = label()
        bind_glyph(icon, "materials", 40, "text_tertiary")
        stage.addWidget(icon, 0, Qt.AlignmentFlag.AlignHCenter)
        stage.addSpacing(16)
        self.empty_title = label(role="heading", wrap=True)
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stage.addWidget(self.empty_title)
        self.empty_hint = label(role="muted", wrap=True)
        self.empty_hint.setContentsMargins(0, 8, 0, 0)
        self.empty_hint.setMaximumWidth(360)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stage.addWidget(self.empty_hint, 0, Qt.AlignmentFlag.AlignHCenter)
        self.empty_import_button = self._build_import_button()
        self.empty_import_button.setObjectName("emptyImportButton")
        self.empty_import_button.setProperty("role", "primary")
        self.empty_import_button.setMinimumWidth(168)
        set_action_height(self.empty_import_button)
        stage.addWidget(self.empty_import_button, 0, Qt.AlignmentFlag.AlignHCenter)
        stage.addStretch(58)
        self.stack.addWidget(self.empty)
        outer.addWidget(self.stack, 1)

        self._refresh()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "model"):
            self.model.refresh_colors()

    def _queue_visible_thumbnails(self):
        if self._active and not self._busy:
            self.visible_thumbnail_requested.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        horizontal = event.size().width() >= 630
        self.toolbar.setDirection(QBoxLayout.Direction.LeftToRight if horizontal else QBoxLayout.Direction.TopToBottom)
        self.search.setMaximumWidth(200 if horizontal else 16777215)

    def import_completed(self, purpose, source_ids):
        if not self.isVisible() or not source_ids:
            return
        if self.table.isVisible():
            affected = set(source_ids)
            viewport = self.table.viewport().rect()
            first = max(0, self.table.rowAt(0))
            for row in range(first, self.model.rowCount()):
                if self.table.rowViewportPosition(row) >= viewport.height():
                    break
                if self.model.rows[row].source_id in affected:
                    self.table.confirm_import(row)
                    return
        if purpose in self.purpose_buttons:
            highlight(self.purpose_buttons[purpose])

    def eventFilter(self, watched, event):
        if watched is self.table.viewport() and event.type() in (QEvent.Type.MouseMove, QEvent.Type.Leave):
            row = self.table.indexAt(event.pos()).row() if event.type() == QEvent.Type.MouseMove else -1
            if row != self._hover_row:
                for number, active in ((self._hover_row, False), (row, True)):
                    button = self.table.indexWidget(self.model.index(number, self.model.REMOVE))
                    if button is not None:
                        button.setProperty("rowHover", active)
                self._hover_row = row
        if event.type() in (QEvent.Type.Show, QEvent.Type.Resize) and watched is self.table.viewport():
            self._queue_visible_thumbnails()
        return super().eventFilter(watched, event)

    def _build_buttons(self, layout, names, default, change, *, exclusive=True, role="materialFilter"):
        group = QButtonGroup(self)
        group.setExclusive(exclusive)
        buttons = {}
        for key, text in names.items():
            button = QPushButton(text)
            button.setProperty("role", role)
            button.setCheckable(True)
            button.setChecked(key == default)
            button.clicked.connect(lambda checked, key=key: change(key))
            group.addButton(button)
            layout.addWidget(button)
            buttons[key] = button
        return buttons

    def selected_material_ids(self):
        return [self.model.rows[index.row()].source_id
                for index in sorted(self.table.selectionModel().selectedRows(), key=lambda index: index.row())]

    def _update_material_actions(self):
        count = len(self.selected_material_ids())
        self.remove_materials_action.setEnabled(not self._busy and count > 0 and self._purpose != "unknown")
        self.relink_material_action.setEnabled(not self._busy and count == 1)
        self.relink_folder_action.setEnabled(not self._busy and count > 0)
        self.remove_materials_action.setText(f"移出所选素材（{count} 张）…" if count else "移出所选素材…")
        self.inspector.manage_materials.setEnabled(
            self.remove_materials_action.isEnabled() or self.relink_material_action.isEnabled()
        )

    def _build_import_button(self):
        button = QPushButton("导入素材")
        button.clicked.connect(self._choose_import)
        return button

    def _choose_import(self):
        dialog = ImportMaterialsDialog(self._purpose, self.window())
        dialog.purpose_chosen.connect(self._request_import)
        dialog.exec()
        dialog.deleteLater()

    def _request_import(self, purpose):
        if not self._busy and self._purpose != "unknown":
            self.import_requested.emit(purpose)

    def _change_purpose(self, purpose):
        if purpose != self._purpose:
            self.table.clearSelection()
            self._selected = None
        self._purpose = purpose
        self._refresh()

    def _change_filter(self, status):
        self._filter = status
        self._refresh()

    def set_active(self, active):
        self._active = active
        if active:
            self._request_preview()
            self._queue_visible_thumbnails()

    def set_project(self, project, project_dir=None):
        groups = {row["id"]: row.get("name") or row["id"] for row in project.get("groups", [])}
        self._base_step = base_position_step(project, project_dir)
        self._materials = [Material.from_source(source, groups) for source in project.get("sources", [])]
        self._set_groups(groups)
        if self._preview_errors:
            keys = {material.key for material in self._materials}
            self._preview_errors = OrderedDict(
                (key, error) for key, error in self._preview_errors.items() if key in keys
            )
        metadata = _record(project.get("meteorcraft_ui"))
        self._stale = _record(metadata.get("material_stale"))
        self._refresh()

    def _set_groups(self, groups):
        selected = self.group_filter.currentData()
        with QSignalBlocker(self.group_filter):
            self.group_filter.clear()
            self.group_filter.addItem("全部组", None)
            for key, name in groups.items():
                self.group_filter.addItem(name, key)
            self.group_filter.setCurrentIndex(max(0, self.group_filter.findData(selected)))
        self.group_filter.setVisible(any(key != "ungrouped" for key in groups))

    def reset(self):
        self._base_step = "type"
        self._materials = []
        self._set_groups({})
        self._stale = {}
        self._purpose = "base"
        self._filter = "all"
        self._selected = None
        self._preview_errors.clear()
        self.model.clear_thumbnails()
        with QSignalBlocker(self.search):
            self.search.clear()
        self.filter_buttons["all"].setChecked(True)
        self._refresh()

    def set_busy(self, busy):
        self._busy = busy
        self.import_button.setEnabled(not busy)
        self.empty_import_button.setEnabled(not busy)
        for row in range(self.model.rowCount()):
            button = self.table.indexWidget(self.model.index(row, self.model.REMOVE))
            if button is not None:
                button.setEnabled(not busy and self._purpose != "unknown")
        self.group_filter.setEnabled(not busy)
        self.model.set_busy(busy)
        self.inspector.set_busy(busy)
        self._update_material_actions()
        self._queue_visible_thumbnails()

    def next_visible_thumbnail(self):
        if self._busy or not self._active or not self.table.isVisible() or not self.model.rows:
            return None
        viewport = self.table.viewport()
        if viewport.height() <= 0:
            return None
        first = max(0, self.table.rowAt(0))
        last = self.table.rowAt(viewport.height() - 1)
        if last < 0:
            last = len(self.model.rows) - 1
        self.model.thumbnail_capacity = max(128, last - first + 1)
        for material in self.model.rows[first:last + 1]:
            if not self.model.thumbnail_known(material):
                return material
        return None

    def set_visible_thumbnail(self, source_id, path, image, error):
        material = next((item for item in self._materials if item.source_id == source_id and item.path == path), None)
        if material is not None:
            self.model.set_thumbnail(material, image, error)

    def set_preview(self, source_id, image, error):
        if self._selected is None or self._selected.source_id != source_id:
            return
        self.inspector.preview.set_result(image, error or ("无预览" if image is None else ""))
        self.model.set_thumbnail(self._selected, image, error)
        self.inspector.retry_preview.setVisible(bool(error))
        self.inspector.retry_preview.setEnabled(bool(error))
        key = self._selected.key
        previous = self._preview_errors.pop(key, "")
        if error:
            self._preview_errors[key] = error
            if len(self._preview_errors) > 128:
                self._preview_errors.popitem(last=False)
        if previous != error:
            self._refresh()

    def _refresh(self):
        sources = [
            replace(material, preview_error=self._preview_errors[material.key])
            if material.key in self._preview_errors else material
            for material in self._materials
        ]
        by_purpose = {
            key: [material for material in sources if material.belongs_to(key)]
            for key in PURPOSES
        }
        by_purpose["base"] = [
            replace(material, recorded_problem=material.source_problem) if material.location == "需处理" else material
            for material in by_purpose["base"]
        ]
        legacy_count = len(by_purpose["unknown"])
        if self._purpose == "unknown" and not legacy_count:
            self._purpose = "base"
        for key, button in self.purpose_buttons.items():
            button.setText(f"{PURPOSES[key]} {len(by_purpose[key])}")
            button.setChecked(key == self._purpose)
        self.legacy_button.setText(f"{PURPOSES['unknown']} {legacy_count}")
        self.legacy_button.setVisible(bool(legacy_count))
        self.legacy_button.setChecked(self._purpose == "unknown")
        project_empty = not sources
        self.tools_bar.setVisible(not project_empty)
        self.filters_bar.setVisible(not project_empty)
        self.import_button.setVisible(not project_empty and self._purpose != "unknown")
        self.empty_import_button.setVisible(project_empty)
        self.empty_title.setContentsMargins(0, 0, 0, 24 if project_empty else 0)

        if self._purpose != "unknown" and self._filter == "waiting":
            self._filter = "all"
            self.filter_buttons["all"].setChecked(True)
        self.filter_buttons["waiting"].setVisible(self._purpose == "unknown")
        materials = by_purpose[self._purpose]
        query = self.search.text().strip().casefold()
        group = self.group_filter.currentData()
        matching_name = [material for material in materials
                         if query in material.name.casefold() and (group is None or material.group_id == group)]
        rows = [material for material in matching_name if material.matches(self._filter, self._purpose)]
        for key, button in self.filter_buttons.items():
            count = sum(material.matches(key, self._purpose) for material in matching_name)
            button.setText(f"{FILTERS[key]} {count}")

        selected_key = self._selected.key if self._selected else None
        selection = self.table.selectionModel()
        selected_ids = set(self.selected_material_ids())
        old_index = self.table.currentIndex()
        old_row = old_index.row()
        vertical_scroll = self.table.verticalScrollBar()
        offset = vertical_scroll.value()
        with QSignalBlocker(self.table.selectionModel()):
            self.model.set_rows(rows, self._purpose)
            for index, entry in enumerate(rows):
                cell = self.model.index(index, self.model.REMOVE)
                if self.table.indexWidget(cell) is not None:
                    continue
                button = QPushButton("移出")
                button.setProperty("role", "materialRemove")
                button.setAccessibleName(f"移出 {entry.name}")
                button.setEnabled(not self._busy and self._purpose != "unknown")
                button.clicked.connect(lambda checked=False, i=index: self._remove_row(i))
                self.table.setIndexWidget(self.model.index(index, self.model.REMOVE), button)
            if rows:
                row = next((i for i, material in enumerate(rows) if material.key == selected_key), 0)
                same_selection = selected_key == rows[row].key
                column = old_index.column() if same_selection and old_index.isValid() else self.model.NAME
                current = self.model.index(row, column)
                selection.clearSelection()
                selection.setCurrentIndex(current, QItemSelectionModel.SelectionFlag.NoUpdate)
                self.table.scrollTo(current)
                restore_rows = [i for i, material in enumerate(rows) if material.source_id in selected_ids] or [row]
                for selected_row in restore_rows:
                    selection.select(self.model.index(selected_row, self.model.NAME),
                                     QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
                if same_selection and row == old_row:
                    vertical_scroll.setValue(offset)
            else:
                self.table.setCurrentIndex(QModelIndex())
        self.table.setColumnHidden(self.model.ROLE, True)
        self.table.setColumnHidden(self.model.LOCATION, self._purpose in ("base", "ha"))
        self._selection_changed(self.table.currentIndex())
        self._update_material_actions()
        self.stack.setCurrentWidget(self.table if rows else self.empty)
        self._queue_visible_thumbnails()
        self.empty_hint.setVisible(not project_empty)
        if project_empty:
            self.empty_title.setText("还没有素材")
            self.empty_hint.clear()
        elif not materials:
            self.empty_title.setText("还没有" + PURPOSES[self._purpose])
            self.empty_hint.setText("可导入同一相机、同一镜头显影后的 8／16 位 RGB TIFF。")
        elif not rows:
            self.empty_title.setText("没有匹配的照片")
            self.empty_hint.setText("更改文件名搜索、状态或分组筛选。")
        self.inspector.empty_guide.setVisible(project_empty)
        self.inspector.no_selection.setVisible(not project_empty and not rows)
        self.inspector.summary.setVisible(not project_empty)
        stale = self._stale.get(self._purpose) is True
        self.inspector.set_summary(self._purpose, materials, stale, self._base_step,
                                   show_next_hint=not project_empty)

    def _remove_row(self, row):
        if not self._busy and self._purpose != "unknown":
            self.table.clearSelection()
            self.table.selectRow(row)
            self.remove_requested.emit()

    def _selection_changed(self, current, previous=QModelIndex()):
        self._selected = self.model.rows[current.row()] if current.isValid() else None
        self.inspector.set_material(self._selected, self._purpose, show_location=self._purpose == "meteor")
        self.inspector.retry_preview.setVisible(bool(self._selected and self._selected.preview_error))
        self._request_preview()

    def _retry_preview(self):
        self._preview_key = None
        self._request_preview()

    def _request_preview(self):
        if self._selected is None and self._preview_key is not None:
            self._preview_key = None
            self.preview_requested.emit("")
        elif self._selected is not None and self._active and self._selected.key != self._preview_key:
            self._preview_key = self._selected.key
            self.inspector.retry_preview.setEnabled(False)
            self.inspector.preview.set_result(message="正在读取预览…")
            self.preview_requested.emit(self._selected.source_id)
