"""Meteor detection, candidate review and image inspection."""

from meteor_align.i18n import tr
from functools import partial
from math import isfinite
from pathlib import PureWindowsPath

from PyQt5.QtCore import QSignalBlocker, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QBrush, QColor, QKeySequence, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QAbstractItemView, QButtonGroup, QComboBox, QDialog, QGridLayout, QHBoxLayout, QPushButton,
    QShortcut, QSizePolicy, QSpinBox, QStackedWidget, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from ..application.relative_tools import reference_for
from ..application.session import ProjectError
from .manual import ManualDialog, manual_outline, scene_point, source_point
from .materials import _record, _text, detail_group
from .motion import highlight, reveal
from .panorama import CanvasZoomBar, PreviewImageView, ResetLabel
from .theme import TOKENS
from .widgets import CanvasEmptyState, CanvasStage, PhotoStepper, frame, label, scroll_area, set_action_height
from .workflow_motion import EmptyPreviewExit, confirm_review


VIEWS = {
    "source": tr("原图与选区"),
    "composite": tr("合成预览"),
}
REVIEW_TEXT = tr("检查亮轨迹候选")  # also compared against the button text, so keep one value
DECISIONS = {"accepted": tr("保留"), "rejected": tr("排除"), "pending": tr("待定")}
FRAME_STATES = {
    "none": (tr("未发现候选"), "st_idle"),
    "no_candidates": (tr("未发现候选"), "st_idle"),
    "skipped": (tr("未检测"), "st_idle"),
}
FAILURES = {"read": tr("读取失败"), "locate": tr("定位失败"), "detect": tr("检测失败")}
PREVIEW_TERMINALS = ("failed", "stale", "blocked", "cancelled", "canceled")
PANORAMA_LINK = tr("前往全景底图")
PANORAMA_HINT = tr("请先在全景底图页生成底图或导入外部全景 TIFF。")


def _review_frames(value):
    frames = {}
    for source_id, info in _record(value).items():
        frame_info = _record(info)
        candidates = frame_info.get("candidates")
        if not isinstance(candidates, (list, tuple)):
            candidates = []
        frames[source_id] = {
            **frame_info, "candidates": [
                item for item in candidates if isinstance(item, dict) and isinstance(item.get("id"), str)
            ],
        }
    return frames


def _polygon(value):
    if isinstance(value, (list, tuple)) and len(value) >= 3 and all(
        isinstance(point, (list, tuple)) and len(point) == 2
        and all(isinstance(coordinate, (int, float)) and isfinite(coordinate) for coordinate in point)
        for point in value
    ):
        return value
    return ()


def _layout(widget, margins=(0, 0, 0, 0), spacing=8):
    box = QVBoxLayout(widget)
    box.setContentsMargins(*margins)
    box.setSpacing(spacing)
    return box


def _button(text, action=None, *, role=None):
    button = QPushButton(text)
    if role:
        button.setProperty("role", role)
    if action is not None:
        button.clicked.connect(action)
    return button


def _segments(options, selected):
    bar = frame("panoramaMode")
    row = QHBoxLayout(bar)
    row.setContentsMargins(3, 2, 3, 2)
    row.setSpacing(2)
    group = QButtonGroup(bar)
    buttons = {}
    for key, text in options.items():
        button = _button(text, role="panoramaMode")
        button.setCheckable(True)
        button.setChecked(key == selected)
        group.addButton(button)
        row.addWidget(button, 1)
        buttons[key] = button
    return bar, buttons


def _stitch_frame(alignment):
    candidates = [
        {"id": row["id"], "polygon": row.get("outline", row.get("source")),
         "status": row.get("decision", "pending"),
         "stitch": True}
        for row in alignment.get("candidates", []) if isinstance(row.get("id"), str)
    ]
    return {"stitch": True, "candidates": candidates}


def _status(info, source=None):
    if (source or {}).get("status") == "待处理" and source.get("error") and (not info or info.get("stitch")):
        return tr("需处理"), "st_err"
    if info.get("stitch"):
        rows = info["candidates"]
        accepted = sum(row["status"] == "accepted" for row in rows)
        rejected = sum(row["status"] == "rejected" for row in rows)
        pending = len(rows) - accepted - rejected
        if not rows:
            return tr("已检测 · 无候选"), "st_ok"
        state = tr("检查中") if pending else tr("已检查")
        return (tr("{state} · 待确认 {pending} · 保留 {accepted} · 排除 {rejected}", state=state, pending=pending, accepted=accepted, rejected=rejected),
                "st_rev" if pending else "st_ok")
    alignment = (source or {}).get("stitch_alignment")
    if alignment and not info:
        if not isinstance(alignment.get("candidates"), list):
            return tr("已对齐 · 待检测"), "st_rev"
        count = len(alignment.get("candidates", []))
        return tr("已定位 · 候选 {count}", count=count), "st_rev" if count else "st_ok"
    failure = _text(info.get("failure_stage"))
    if failure in FAILURES:
        return FAILURES[failure], "st_err"
    if info.get("alignment_error"):
        return tr("定位失败"), "st_err"
    state = info.get("status")
    if state == "failed":
        return tr("检测失败"), "st_err"
    if state == "candidates":
        return tr("候选 {v0}", v0=len(info.get('candidates', []))), "st_rev"
    return FRAME_STATES.get(state, (tr("待检测"), "st_idle"))


def _candidate_status(candidate):
    if candidate.get("stitch"):
        return {"accepted": (tr("已保留"), "st_ok"), "rejected": (tr("已排除"), "st_idle")}.get(
            candidate.get("status"), (tr("待确认"), "st_rev"))
    if candidate.get("applied"):
        return tr("已采用"), "st_ok"
    if candidate.get("alignment_error"):
        decision = DECISIONS.get(candidate.get("status"), tr("待定"))
        return tr("{decision} · 定位失败", decision=decision), "st_err"
    return DECISIONS.get(candidate.get("status"), tr("待定")), (
        "st_idle" if candidate.get("status") == "rejected" else "st_rev"
    )


def _shade(widget, tone):
    widget.setProperty("tone", tone)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class _StatusTreeItem(QTreeWidgetItem):
    def __init__(self, parent, text, key, tone):
        self._tone = tone
        super().__init__(parent, [text])
        self.setData(0, Qt.UserRole, key)

    def data(self, column, role):
        if column == 0 and role == Qt.ForegroundRole:
            return QBrush(QColor(TOKENS[self._tone]))
        return super().data(column, role)


class MeteorImageView(PreviewImageView):
    source_clicked = pyqtSignal(list)
    """Draw source-coordinate selections over the real downsampled preview."""

    def __init__(self, *, viewport_checker=True):
        super().__init__(viewport_checker=viewport_checker)
        self.setObjectName("meteorImage")
        self._outlines = []
        self._comparing = False
        self._source_press = None
        self.compare_toggled.connect(self._hide_outlines)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._source_press = event.pos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        press, self._source_press = self._source_press, None
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and press is not None and (press - event.pos()).manhattanLength() < 5:
            point = source_point(self, event.pos())
            if point is not None:
                self.source_clicked.emit(point)

    def set_preview(self, image, source_size):
        self._source_size = source_size
        self._outlines.clear()
        self.set_image(image)
        self.fit_image()

    def set_outlines(self, candidates, selected):
        for outline in self._outlines:
            self.scene().removeItem(outline)
        self._outlines.clear()
        if self._pixmap is None or not self._source_size:
            return
        for candidate in candidates:
            polygon = _polygon(candidate.get("polygon"))
            if not polygon:
                continue
            points = QPolygonF([scene_point(self, point) for point in polygon])
            selected_item = candidate.get("id") == selected
            color = "canvas_error" if candidate.get("stale") else "canvas_accent" if selected_item else (
                "canvas_muted" if candidate.get("status") == "rejected" else "canvas_outline"
            )
            pen = QPen(QColor(TOKENS[color]))
            confirmed = candidate.get("applied") or (candidate.get("stitch") and candidate.get("status") == "accepted")
            pen.setStyle(Qt.SolidLine if confirmed else Qt.DashLine)
            pen.setCosmetic(True)
            pen.setWidth(2 if selected_item else 1)
            item = self.scene().addPolygon(points, pen)
            item.setZValue(2 if selected_item else 1)
            item.setVisible(not self._comparing)
            self._outlines.append(item)

    def set_draft(self, points):
        if self._pixmap is None or not self._source_size:
            return
        locations = [scene_point(self, point) for point in points]
        pen = QPen(QColor(TOKENS["canvas_accent"]))
        pen.setWidth(2)
        pen.setCosmetic(True)
        for start, end in zip(locations, locations[1:]):
            edge = self.scene().addLine(start.x(), start.y(), end.x(), end.y(), pen)
            edge.setZValue(3)
            self._outlines.append(edge)
        for point in locations:
            marker = self.scene().addEllipse(-3, -3, 6, 6, pen, QColor(TOKENS["canvas"]))
            marker.setFlag(marker.ItemIgnoresTransformations)
            marker.setPos(point)
            marker.setZValue(4)
            self._outlines.append(marker)
        self._hide_outlines(self._comparing)

    def _hide_outlines(self, hidden):
        self._comparing = hidden
        for item in self._outlines:
            item.setVisible(not hidden)

class MeteorCanvas(CanvasStage):
    retry_requested = pyqtSignal()
    panorama_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        outer = self.body

        self.image = MeteorImageView()
        self.image.setAccessibleName(tr("流星影像检查画布"))
        self.image.setToolTip(tr("拖动平移，滚轮缩放。原图上按住空格查看无标记影像。"))
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.stack.addWidget(self.image)
        empty = CanvasEmptyState("meteors")
        self.placeholder = empty.hint
        self.go_panorama = _button(PANORAMA_LINK, self.panorama_requested.emit, role="subtle")
        self.go_panorama.hide()
        empty.add_action(self.go_panorama)
        self.retry = _button(tr("重新读取预览"), self.retry_requested.emit)
        self.retry.hide()
        empty.add_action(self.retry)
        self.stack.addWidget(empty)
        self.empty_exit = EmptyPreviewExit(self.stack, empty)
        image_area = QWidget()
        layers = QGridLayout(image_area)
        layers.setContentsMargins(0, 0, 0, 0)
        layers.addWidget(self.stack, 0, 0)
        outer.addWidget(image_area, 1)

        self.zoom_bar = CanvasZoomBar(self.image, layers)
        self.fit, self.pixels = self.zoom_bar.fit, self.zoom_bar.pixels
        self.minus, self.scale, self.plus = self.zoom_bar.minus, self.zoom_bar.scale, self.zoom_bar.plus
        notes = QHBoxLayout()
        self.detail_notice = label("", "caption")
        self.detail_notice.setMinimumWidth(0)
        self.detail_notice.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        notes.addWidget(self.detail_notice, 1)
        self.legend = label(tr("实线＝已采用／手工　虚线＝候选"), "caption")
        notes.addWidget(self.legend)
        outer.addLayout(notes)
        for key, action in (
            ("0", self.fit.click), ("1", self.pixels.click),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)
        self.set_preview(None, (), VIEWS["source"], tr("开始自动标记与对齐后，可在此查看照片与选区。"))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.legend.setVisible(self.width() >= 378 and bool(self.image._outlines))

    def show_detail_error(self, error=""):
        message = ""
        if error:
            lowered = error.lower()  # messages come from the backend in the active language
            if "接缝" in error or tr("接缝") in lowered:
                message = tr("普通预览 · 此底图缺少匹配接缝")
            elif "原片" in error or "素材" in error or tr("原片") in lowered or tr("素材").lower() in lowered:
                message = tr("普通预览 · 请检查原片")
            else:
                message = tr("普通预览 · 高清补绘不可用")
        self.detail_notice.setText(message)
        self.detail_notice.setVisible(bool(message))
        self.detail_notice.setToolTip(error)
        self.detail_notice.setAccessibleDescription(error)

    def set_preview(self, image, source_size, title, message=""):
        self.show_detail_error()
        ready = image is not None and not image.isNull()
        leaving_empty = self.empty_exit.prepare(ready)
        self.image.set_preview(image, source_size)
        self.image.setAccessibleDescription(title)
        self.placeholder.setText(message)
        self.stack.setCurrentIndex(0 if ready else 1)
        self.zoom_bar.setVisible(ready)
        self.legend.setVisible(ready and self.width() >= 378)
        for control in (self.fit, self.pixels, self.minus, self.plus):
            control.setEnabled(ready)
        if leaving_empty:
            self.empty_exit.play()
            reveal(self.scale)


class MeteorInspector(QWidget):
    parameter_changed = pyqtSignal(str, int)

    def __init__(self, owner, *, review=False):
        super().__init__()
        outer = _layout(self)
        content = QWidget()
        groups = _layout(content)
        self.heading = label(tr("流星标记"), "tileTitle")
        outer.addWidget(self.heading)
        self.action_hint = label(role="caption", wrap=True)
        outer.addWidget(self.action_hint)
        self.action = _button("", owner.primary_action, role="primary")
        set_action_height(self.action)
        outer.addWidget(self.action)
        info = QHBoxLayout()
        self.badge = label(tr("待检测"), "meteorBadge")
        self.length = label()
        info.addWidget(self.badge)
        info.addWidget(self.length, 1)
        groups.addLayout(info)
        self.note = label(role="caption", wrap=True)
        groups.addWidget(self.note)

        self.decision_bar, self.decisions = _segments({"accepted": tr("保留"), "rejected": tr("排除")}, None)
        for key, button in self.decisions.items():
            button.clicked.connect(owner.keep_candidate if key == "accepted" else owner.reject_candidate)
        self.decision_bar.hide()
        groups.addWidget(self.decision_bar)

        self.edges, fields = detail_group(tr("选区边缘"))
        self.fields = {}
        for key, title, maximum, default in (
            ("expansion_px", tr("外扩（原图像素）"), 200, 20),
            ("feather_px", tr("羽化（原图像素）"), 500, 12),
        ):
            caption = ResetLabel(title)
            caption.setProperty("role", "caption")
            caption.setWordWrap(True)
            field = QSpinBox()
            field.setObjectName("meteorValue")
            field.setButtonSymbols(QSpinBox.NoButtons)
            field.setRange(0, maximum)
            field.setKeyboardTracking(False)
            field.setAccessibleName(title)
            field.setToolTip(title)
            caption.reset_requested.connect(partial(field.setValue, default))
            field.valueChanged.connect(partial(self.parameter_changed.emit, key))
            self.fields[key] = field
            field.setMaximumWidth(60)
            field_row = QHBoxLayout()
            field_row.addWidget(caption, 1)
            field_row.addWidget(field)
            fields.addLayout(field_row)
        fields.addWidget(label(tr("先外扩再羽化。启用的选区最终合入一个透明层。"), "caption", wrap=True))
        groups.addWidget(self.edges)
        if not review:
            self.reference_card, reference = detail_group(tr("底图与对齐"))
            self.reference_button = _button(tr("底图与对齐…"))
            reference.addWidget(self.reference_button)
            self.review_button = _button(REVIEW_TEXT, owner.open_review)
            groups.addWidget(self.review_button)
            groups.addWidget(self.reference_card)
            edit_card, edit = detail_group(tr("编辑选区"), expanded=False, hint=tr("补充，正常流程无需手动圈选"))
            self.manual_group = edit_card.layout().itemAt(0).widget()
            self.manual_group.toggled.connect(owner.set_manual_mode)
            self.manual_hint = label(role="caption", wrap=True)
            edit.addWidget(self.manual_hint)
            self.manual_close = _button(tr("闭合选区"), owner.close_manual_draft)
            self.manual_modify = _button(tr("修改已有选区"), owner.modify_manual)
            self.manual_undo = _button(tr("撤销最后选区"), owner.undo_manual)
            for button in (self.manual_close, self.manual_modify, self.manual_undo):
                edit.addWidget(button)
            groups.addWidget(edit_card)
            self.edit_card = edit_card

        more_card, more_options = detail_group(tr("更多检查方式"), expanded=False)
        self.more_card = more_card
        self.view_choice = QComboBox()
        self.view_choice.setAccessibleName(tr("更多检查方式"))
        for key, name in VIEWS.items():
            self.view_choice.addItem(name, key)
        self.view_choice.activated[int].connect(lambda index: owner.set_view(self.view_choice.itemData(index)))
        more_options.addWidget(self.view_choice)
        self.recheck = _button(tr("复查当前照片选区"), owner.review_current_stitch)
        more_options.addWidget(self.recheck)
        groups.addWidget(more_card)
        groups.addStretch()
        self.details = scroll_area(content)
        outer.addWidget(self.details, 1)
        outer.addStretch()
        self.review = review
        self.parameter_changed.connect(owner.edit_parameter)

    def refresh(self, owner, source, info, candidate):
        manual = owner.is_manual_selected
        if manual:
            self.heading.setText(tr("手工选区 #{v0}", v0=owner.manual_index + 1))
            status, tone = (tr("原图已变化"), "st_err") if owner.manual_selection_stale else (tr("手工选区"), "st_ok")
        elif candidate:
            number = next((number for number, item in enumerate(info.get("candidates", []), 1)
                           if item.get("id") == owner.candidate_id), 0)
            self.heading.setText(tr("亮轨迹候选 #{number}", number=number))
            status, tone = _candidate_status(candidate)
        else:
            self.heading.setText(tr("当前照片") if source else tr("流星标记"))
            status, tone = _status(info, source)
        has_base = bool(owner.target_name or owner.valid_base)
        self.details.setVisible(has_base or self.review)
        if not has_base and not self.review:
            self.heading.setText(tr("流星标记"))
        self.badge.setVisible(has_base or self.review)
        self.badge.setText(status)
        _shade(self.badge, tone)
        length = candidate.get("length_px")
        self.length.setText(tr("长度 {length:.0f} px", length=length) if isinstance(length, (int, float)) else "")
        notice = _text(candidate.get("hint")) or _text(candidate.get("classification_hint"))
        if not notice:
            notice = _text(candidate.get("reason"))
        details = [message for message in (
            owner.manual_status.get("reason") if manual else "",
            _text(source.get("error")) if owner.generated_target else "",
            _text(info.get("error")), _text(info.get("alignment_error")),
            _text(candidate.get("alignment_error")), notice,
        ) if message]
        if info.get("crowded"):
            details.append(tr("候选较多，仅列出前 80 项，请逐个检查亮轨迹。"))
        self.note.setText("\n".join(dict.fromkeys(details)))
        self.note.setVisible(bool(details))
        self.decision_bar.setVisible(bool(candidate) and not manual and not owner.generated_target)
        for key, button in self.decisions.items():
            # With no decision both buttons remain unchecked.
            button.group().setExclusive(False)
            button.setChecked(candidate.get("status") == key)
            button.group().setExclusive(True)
            button.setEnabled(owner.can_decide and bool(candidate) and not manual and not owner.manual_draft)
        with QSignalBlocker(self.view_choice):
            for index, view in enumerate(VIEWS):
                self.view_choice.model().item(index).setEnabled(owner._view_available(view))
            self.view_choice.setCurrentIndex(self.view_choice.findData(owner.view))
        for key, field in self.fields.items():
            values = owner.manual_status.get("parameters", {}) if manual else info
            value = values.get(key, source.get(key, 0 if key == "expansion_px" else 12))
            with QSignalBlocker(field):
                field.setValue(int(value) if isinstance(value, (int, float)) else 0)
            field.setEnabled(not owner.manual_draft and (owner.can_edit_manual if manual else owner.can_decide and bool(info)))
        if not self.review:
            self.refresh_manual(owner)
            self.edit_card.setVisible(bool(source) and (not owner.generated_target or bool(source.get("stitch_alignment"))))
        self.edges.setVisible(bool(source) and (not owner.generated_target or bool(source.get("stitch_alignment"))))
        self.more_card.setVisible(not owner.generated_target or bool(source.get("stitch_alignment")))
        self.recheck.setVisible(owner.generated_target and bool(info.get("stitch")))
        self.recheck.setEnabled(not (owner.busy or owner.working or owner.manual_draft))


    def refresh_manual(self, owner):
        ready = owner.manual_image_ready and owner.can_edit_manual
        self.manual_close.setEnabled(ready and len(owner.manual_draft) >= 3)
        self.manual_modify.setEnabled(ready and bool(owner.manual_polygons()) and not owner.manual_draft)
        self.manual_undo.setEnabled(ready and bool(owner.manual_polygons()) and not owner.manual_draft)
        if owner.manual_draft:
            text = tr("已放置 {v0} 个顶点。至少 3 点可闭合，按 Esc 放弃。", v0=len(owner.manual_draft))
        elif owner.manual_status.get("reason"):
            text = owner.manual_status["reason"]
        elif ready:
            text = tr("正常流程无需手动圈选。单击原图加点，拖动平移。")
        else:
            text = tr("请在原图与选区视图等待当前照片加载。")
        self.manual_hint.setText(text)


class MeteorPipelineDialog(QDialog):
    """Modal review stage for per-photo decisions and the explicit adoption step."""

    def __init__(self, owner, parent):
        super().__init__(parent)
        self.setWindowTitle(tr("流星处理 · 检查亮轨迹候选"))
        self.setModal(True)
        self.setMinimumSize(680, 500)
        self.resize(1080, 680)
        outer = _layout(self, (12, 12, 12, 12), 10)
        body = QHBoxLayout()
        body.setSpacing(10)
        outer.addLayout(body, 1)
        self.list_panel = frame("panel")
        items = _layout(self.list_panel, (9, 10, 9, 10), 6)
        items.addWidget(label(tr("照片与候选"), "tileTitle"))
        self.counts = label(role="caption", wrap=True)
        items.addWidget(self.counts)
        self.tree = QTreeWidget()
        self.tree.setObjectName("meteorTree")
        self.tree.setAccessibleName(tr("照片与亮轨迹候选"))
        self.tree.setHeaderHidden(True)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tree.setTextElideMode(Qt.ElideMiddle)
        self.tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tree.setUniformRowHeights(True)
        self.tree.setIndentation(13)
        self.tree.setMouseTracking(True)
        self.tree.currentItemChanged.connect(self._selected)
        items.addWidget(self.tree, 1)
        batch = QHBoxLayout()
        batch.setSpacing(4)
        for decision, text in (("accepted", tr("全部保留")), ("rejected", tr("全部排除"))):
            action = owner.keep_all if decision == "accepted" else owner.reject_all
            button = _button(text, action)
            batch.addWidget(button, 1)
            setattr(self, decision, button)
        items.addLayout(batch)
        body.addWidget(self.list_panel)

        middle = QWidget()
        middle.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        center = _layout(middle, spacing=4)
        self.modes, self.view_buttons = owner.view_controls()
        center.addWidget(self.modes)
        self.canvas = MeteorCanvas()
        shortcut = QShortcut(QKeySequence("F"), self)
        shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        shortcut.activated.connect(self.toggle_canvas)
        self.canvas.retry_requested.connect(owner.retry_preview)
        center.addWidget(self.canvas, 1)
        body.addWidget(middle, 1)

        self.context = frame("panel")
        context = _layout(self.context, (10, 10, 10, 10))
        self.inspector = MeteorInspector(owner, review=True)
        context.addWidget(self.inspector)
        body.addWidget(self.context)

        footer = QHBoxLayout()
        self.status = label(role="caption")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.status, 1)
        self.stop = _button(tr("停止任务"), owner.cancel_requested.emit)
        self.stop.hide()
        footer.addWidget(self.stop)
        self.retry = _button(tr("重新标记与对齐"), owner.start_detection, role="subtle")
        footer.addWidget(self.retry)
        self.close_button = _button(tr("返回流星处理"), self.reject, role="subtle")
        footer.addWidget(self.close_button)
        outer.addLayout(footer)
        self._expanded = False
        self._tree_data = None
        self._tree_items = {}
        self._layout_widths(1080)

    def _selected(self, item, previous):
        if item is not None:
            self.parent().select(*item.data(0, Qt.UserRole))

    def update_tree(self, sources, frames, manual_counts, stale_manual_source, selected):
        tree_data = tuple((key, source.get("path"), frames.get(key), manual_counts.get(key, 0),
                           key == stale_manual_source, _status(_record(frames.get(key)), source))
                          for key, source in sources.items())
        with QSignalBlocker(self.tree):
            if tree_data != self._tree_data:
                expanded = {item.data(0, Qt.UserRole)[0] for item in self._tree_items.values()
                            if item.parent() is None and item.isExpanded()}
                previous_frames = {key for key, *_ in self._tree_data or ()}
                self._tree_data = tree_data
                self._tree_items.clear()
                self.tree.clear()
                for source_id, source in sources.items():
                    info = _record(frames.get(source_id))
                    status, tone = _status(info, source)
                    name = PureWindowsPath(source.get("path", "")).name or source_id
                    item = _StatusTreeItem(self.tree, f"{name} · {tr(status)}", (source_id, ""), tone)
                    item.setToolTip(0, "\n".join(filter(None, (
                        name, status, _text(info.get("error")), _text(info.get("alignment_error")),
                    ))))
                    self._tree_items[source_id, ""] = item
                    for number, candidate in enumerate(info.get("candidates", []), 1):
                        candidate_id = candidate.get("id")
                        if not isinstance(candidate_id, str) or not candidate_id:
                            continue
                        state, tone = _candidate_status(candidate)
                        label = tr("手动流星 #{v0}", v0=int(candidate_id[7:]) + 1) if candidate_id.startswith("manual:") and candidate_id[7:].isascii() and candidate_id[7:].isdecimal() and len(candidate_id[7:]) < 8 else f"#{number}"
                        child = _StatusTreeItem(item, f"{label} · {tr(state)}", (source_id, candidate_id), tone)
                        detail = _text(candidate.get("alignment_error"))
                        child.setToolTip(0, tr("亮轨迹候选 #{number} · {state}", number=number, state=state) + (f"\n{detail}" if detail else ""))
                        self._tree_items[source_id, candidate_id] = child
                    for index in range(manual_counts.get(source_id, 0)):
                        candidate_id = f"manual:{index}"
                        if (source_id, candidate_id) in self._tree_items:
                            continue
                        stale = source_id == stale_manual_source
                        text = tr("手工选区 #{v0}", v0=index + 1) + (tr(" · 待重绘") if stale else "")
                        child = _StatusTreeItem(item, text, (source_id, candidate_id), "st_err" if stale else "st_ok")
                        self._tree_items[source_id, candidate_id] = child
                    item.setExpanded(source_id in expanded or source_id == selected[0]
                                     or source_id not in previous_frames and len(sources) == 1)
            item = self._tree_items.get(selected)
            if item is not self.tree.currentItem():
                if item is not None and item.parent() is not None:
                    item.parent().setExpanded(True)
                self.tree.setCurrentItem(item)

    def toggle_canvas(self):
        self._expanded = not self._expanded
        self.list_panel.setVisible(not self._expanded)
        self.context.setVisible(not self._expanded)
        self.canvas.image.setFocus(Qt.OtherFocusReason)

    def _layout_widths(self, width):
        self.list_panel.setFixedWidth(min(230, max(156, round(width * 0.19))))
        self.context.setFixedWidth(min(264, max(184, round(width * 0.22))))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_widths(event.size().width())

    def keyPressEvent(self, event):
        if self._expanded and event.key() == Qt.Key_Escape:
            self.toggle_canvas()
            event.accept()
            return
        super().keyPressEvent(event)

    def reject(self):
        if not self.parent().working and not self.parent().busy:
            super().reject()



class MeteorPage(QWidget):
    detect_requested = pyqtSignal()
    adopt_requested = pyqtSignal()
    decision_requested = pyqtSignal(str, str, str)
    batch_requested = pyqtSignal(str, str)
    parameters_requested = pyqtSignal(str, dict)
    preview_requested = pyqtSignal(str, str, str)
    alignment_requested = pyqtSignal()
    stitch_review_requested = pyqtSignal(str, str)
    import_requested = pyqtSignal()
    navigate_requested = pyqtSignal(str)
    expand_requested = pyqtSignal(bool)
    cancel_requested = pyqtSignal()
    manual_status_requested = pyqtSignal(str)
    manual_begin_requested = pyqtSignal(str, bool)
    manual_apply_requested = pyqtSignal(dict, list)
    manual_undo_requested = pyqtSignal(str)
    manual_parameters_requested = pyqtSignal(str, dict)
    manual_draft_blocked = pyqtSignal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.setMinimumWidth(0)
        self.target_name = ""
        self.generated_target = False
        self._adopted_preview = None
        self.sources = {}
        self.frames = {}
        self.review = {}
        self.source_id = ""
        self.candidate_id = ""
        self.view = "source"
        self.active = False
        self.busy = False
        self.working = False
        self._editing_stitch = False
        self.stopping = False
        self.expanded = False
        self._pending_kind = ""
        self._last_preview = None
        self._preview = (None, {})
        self._project_stamp = None
        self._composite_stamp = ()
        self._ha_effect_stamp = None
        self.ensure_composite_mask = None
        self.composite_mask_ready = None
        self._task_message = ""
        self._inspector_visible = True
        self.manual_status = {}
        self.manual_draft = []
        self.manual_guard = {}

        outer = _layout(self)
        toolbar_widget = QWidget()
        toolbar_widget.setFixedHeight(TOKENS["toolbar_height"])
        self.toolbar = toolbar = QHBoxLayout(toolbar_widget)
        toolbar.setContentsMargins(0, 0, 0, 0)
        modes, self.view_buttons = self.view_controls()
        toolbar.addWidget(modes)
        toolbar.addStretch()
        self.sky_mask_button = QPushButton(tr("导入天空遮罩…"))
        self.sky_mask_button.hide()
        self.sky_retry_button = QPushButton(tr("重试生成遮罩"))
        self.sky_retry_button.hide()
        toolbar.addWidget(self.sky_mask_button)
        self.import_button = _button(tr("导入流星照片"), self.import_requested.emit)
        self.compact_action = _button("", self.primary_action, role="primary")
        set_action_height(self.compact_action)
        toolbar.addWidget(self.compact_action)
        toolbar.addWidget(self.import_button)
        outer.addWidget(toolbar_widget)
        self.canvas = MeteorCanvas()
        outer.addWidget(self.canvas, 1)
        notices = QWidget()
        notices_box = _layout(notices)
        self.canvas.body.insertWidget(1, notices)
        self.sky_status = label("", "caption", wrap=True)
        notices_box.addWidget(self.sky_status)
        self.sky_status.hide()
        self.sky_actions = QWidget()
        mask_actions = QHBoxLayout(self.sky_actions)
        mask_actions.setContentsMargins(0, 0, 0, 0)
        mask_actions.addWidget(self.sky_retry_button)
        mask_actions.addStretch()
        notices_box.addWidget(self.sky_actions)
        self.sky_actions.hide()

        self.base_update = frame("panel")
        notice = QHBoxLayout(self.base_update)
        notice.addWidget(label(tr("全景底图已更新"), "caption"), 1)
        self.keep_base_button = QPushButton(tr("继续使用当前底图"))
        self.switch_base_button = QPushButton(tr("切换到新版底图"))
        notice.addWidget(self.keep_base_button)
        notice.addWidget(self.switch_base_button)
        notices_box.addWidget(self.base_update)
        self.base_update.hide()

        self.banner = frame("panel")
        banner = QHBoxLayout(self.banner)
        banner.setContentsMargins(10, 4, 8, 4)
        self.banner_text = label(role="caption", wrap=True)
        banner.addWidget(self.banner_text, 1)
        self.base_link = _button(PANORAMA_LINK, self.go_to_panorama, role="subtle")
        banner.addWidget(self.base_link)
        notices_box.addWidget(self.banner)

        self.stepper = PhotoStepper(self.step_photo)
        self.canvas.body.insertWidget(0, self.stepper)
        self.canvas.setFocusPolicy(Qt.ClickFocus)
        shortcut = QShortcut(QKeySequence("F"), self)
        shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        shortcut.activated.connect(self.toggle_canvas)
        self.canvas.retry_requested.connect(self.retry_preview)
        self.canvas.image.source_clicked.connect(self.add_manual_point)
        self.inspector = MeteorInspector(self)
        self.reference_button = self.inspector.reference_button
        self.review_button = self.inspector.review_button
        self.reference_button.hide()
        self.inspector.reference_card.hide()
        self.dialog = MeteorPipelineDialog(self, self)
        self.dialog.finished.connect(self._closed)
        for canvas in (self.canvas, self.dialog.canvas):
            canvas.panorama_requested.connect(self.go_to_panorama)
        self.manual_dialog = ManualDialog(self, MeteorImageView())
        self.manual_dialog.apply_requested.connect(self.manual_apply_requested.emit)
        self.manual_dialog.finished.connect(lambda _: self._refresh())
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._request_preview)
        self._refresh()

    def view_controls(self):
        modes, buttons = _segments(VIEWS, self.view)
        modes.setObjectName("meteorViewModes")
        for column in range(modes.layout().count()):
            modes.layout().setStretch(column, 0)
        for key, action in (("source", self.show_source), ("composite", self.show_composite)):
            buttons[key].clicked.connect(action)
        return modes, buttons

    def show_source(self):
        self.set_view("source")

    def show_composite(self):
        self.set_view("composite")

    def resume_composite(self):
        if self.view != "composite":
            self.show_composite()
        elif (self._last_preview != self._preview_key()
              or self._preview[1].get("state") in PREVIEW_TERMINALS):
            self.retry_preview()

    @property
    def valid_base(self):
        return bool(self.review.get("valid_base"))

    @property
    def can_decide(self):
        return not self.generated_target and self.valid_base and self.review.get("status") in ("ready", "applied") and not self.busy and not self.working

    @property
    def _info(self):
        return _record(self.frames.get(self.source_id))

    @property
    def _candidate(self):
        return next((item for item in self._info.get("candidates", [])
                     if item.get("id") == self.candidate_id), {})

    def manual_polygons(self, source_id=None):
        source = self.sources.get(self.source_id if source_id is None else source_id, {})
        polygons = source.get("polygons")
        return polygons if isinstance(polygons, list) else []

    @property
    def has_manual_polygons(self):
        return any(
            self.manual_polygons(source_id) and source.get("polygons_enabled", True)
            for source_id, source in self.sources.items()
        )

    @property
    def manual_index(self):
        if self.candidate_id.startswith("manual:"):
            _, _, index = self.candidate_id.partition(":")
            if index.isascii() and index.isdecimal() and len(index) < 8:
                return int(index)
        return -1

    @property
    def is_manual_selected(self):
        return 0 <= self.manual_index < len(self.manual_polygons())

    @property
    def can_edit_manual(self):
        return bool(self.manual_status.get("can_edit")) and not self.busy and not self.working

    @property
    def manual_selection_stale(self):
        return bool(self.manual_polygons() and self.manual_status.get("reason"))

    @property
    def manual_image_ready(self):
        image, record = self._preview
        return (image is not None and not image.isNull() and self.view == "source"
                and record.get("view") == "source" and self.source_id == record.get("source_id")
                and bool(record.get("source_size")) and bool(record.get("signature")))

    def set_manual_status(self, source_id, status):
        if source_id == self.source_id:
            self.manual_status = status
            if self.view != "source" and not self._view_available(self.view):
                self.view = "source"
            self._refresh()
            self._schedule_preview()

    def set_manual_mode(self, enabled):
        if enabled and not self.manual_draft:
            self.set_view("source")
        self.inspector.refresh_manual(self)

    @property
    def manual_image_record(self):
        return self._preview[1]

    def block_manual_draft(self):
        if self.manual_dialog.isVisible():
            self.manual_dialog.set_error(tr("请先应用或取消当前选区修改。"))
            return True
        if not self.manual_draft:
            return False
        self.manual_draft_blocked.emit(tr("请闭合当前手工选区，或按 Esc 放弃草稿。"))
        return True

    def start_manual_edit(self, edit, modify):
        if edit.get("source_id") != self.source_id or not self.manual_image_ready:
            return
        if modify:
            self.manual_dialog.open_edit(edit, self._preview[0], self.manual_index)
        else:
            self.manual_guard = edit

    def add_manual_point(self, point):
        if not self.inspector.manual_group.isChecked() or not self.can_edit_manual or not self.manual_image_ready:
            return
        if not self.manual_draft:
            self.manual_begin_requested.emit(self.source_id, False)
        if self.manual_guard:
            self.manual_draft.append(point)
            self._refresh()
            self._show_preview()

    def close_manual_draft(self):
        if self.manual_image_ready and self.can_edit_manual and len(self.manual_draft) >= 3 and self.manual_guard:
            self.manual_apply_requested.emit(
                self.manual_guard, [*self.manual_guard["polygons"], self.manual_draft[:]],
            )

    def modify_manual(self):
        if not self.block_manual_draft() and self.manual_image_ready and self.can_edit_manual and self.manual_polygons():
            self.manual_begin_requested.emit(self.source_id, True)

    def undo_manual(self):
        if not self.block_manual_draft() and self.manual_image_ready and self.can_edit_manual and self.manual_polygons():
            self.manual_undo_requested.emit(self.source_id)

    def _discard_manual_draft(self):
        self.manual_draft = []
        self.manual_guard = {}

    def discard_manual_draft(self):
        if self.manual_draft:
            self._discard_manual_draft()
            self.manual_draft_blocked.emit("")
            self._refresh()
            self._schedule_preview()

    def manual_committed(self, result, *, appending=False, modifying=False):
        if modifying:
            index = self.manual_dialog.selection.currentIndex()
            self.manual_dialog.accept()
        elif appending:
            index = len(result["polygons"]) - 1
        else:
            index = min(self.manual_index, len(result["polygons"]) - 1)
        self._discard_manual_draft()
        self.candidate_id = f"manual:{index}" if index >= 0 else ""
        self._last_preview = self._preview_key()
        confirm_review(self.inspector.manual_hint)

    def reset(self):
        self.canvas.empty_exit.reset()
        self.dialog.canvas.empty_exit.reset()
        self._adopted_preview = None
        self.dialog.hide()
        self.manual_dialog.reject()
        self._discard_manual_draft()
        self.manual_status = {}
        self.inspector.manual_group.setChecked(False)
        if self.dialog._expanded:
            self.dialog.toggle_canvas()
        if self.expanded:
            self.toggle_canvas()
        self.target_name = ""
        self.generated_target = False
        self.sources = {}
        self.inspector.reference_card.hide()
        self.reference_button.hide()
        self.sky_mask_button.hide()
        self.frames = {}
        self.review = {}
        self.source_id = self.candidate_id = ""
        self.view = "source"
        self._pending_kind = ""
        self._project_stamp = None
        self._composite_stamp = ()
        self._ha_effect_stamp = None
        self._last_preview = None
        self._preview = (None, {})
        self._task_message = ""
        self.working = False
        self._preview_timer.stop()
        self._refresh()
        self._show_preview()

    def set_inspector_visible(self, visible):
        self._inspector_visible = visible
        self._refresh_actions()

    def set_active(self, active):
        self.active = active
        if active:
            self._schedule_preview()
        elif self.expanded:
            self.toggle_canvas()

    def set_project(self, project):
        metadata = _record(project.get("meteorcraft_ui"))
        signature = _record(metadata.get("selected_reference")).get("image_signature")
        if self._adopted_preview and self._adopted_preview[0] != signature:
            self._adopted_preview = None
        from meteor_align.ha_adoption import reference_binding, effect_inputs
        adopted = metadata.get("ha_adoption") or {}
        preview = (adopted.get("preview") if adopted.get("reference") ==
                   reference_binding(metadata.get("selected_reference") or {}) else None)
        if getattr(self, "_ha_thumbnail", None) != preview:
            self._ha_thumbnail = preview
            self._ha_thumbnail_image = None
            if preview:
                from meteor_align.project import signature as file_stamp
                try:
                    if file_stamp(preview[0]) == preview and all(file_stamp(s[0]) == s for s in effect_inputs(adopted)):
                        image = QImage(preview[0])
                        if not image.isNull():
                            self._ha_thumbnail_image = image
                except OSError:
                    pass
        self.generated_target = False
        try:
            name = PureWindowsPath(reference_for(project)).name
            selected = metadata["selected_reference"]
            if selected.get("flavor") == "desktop_stitch":
                project_name = _text(project.get("name"))
                name = tr("{project_name} · 全景底图", project_name=project_name) if project_name else tr("本工程生成的全景")
            from meteor_align.project import spherical_reference
            self.generated_target = spherical_reference(project)
            self.target_name = name
        except ProjectError:
            self.target_name = ""
        review = _record(metadata.get("meteor_review"))
        self.sources = {
            source["id"]: source for source in project.get("sources", [])
            if source.get("usage") in ("meteor", "both")
            and source.get("meteor_enabled", source.get("enabled", True))
        }
        self.frames = _review_frames(review.get("frames"))
        if self.generated_target:
            self.frames = {key: _stitch_frame(src["stitch_alignment"])
                           for key, src in self.sources.items()
                           if isinstance(_record(src.get("stitch_alignment")).get("candidates"), list)}
        self.review = review
        if self.source_id not in self.sources or not self.source_id:
            self.source_id = next((key for key in self.sources if self.frames.get(key, {}).get("candidates")),
                                  next(iter(self.sources), ""))
            self.candidate_id = ""
        if self.manual_draft and (
                self.source_id != self.manual_guard.get("source_id")
                or self.manual_polygons() != self.manual_guard.get("polygons")):
            self.manual_draft_blocked.emit(tr("手工选区来源已变化。请按 Esc 放弃当前草稿后重试。"))
        if self.candidate_id and not self._candidate and not self.is_manual_selected:
            self.candidate_id = ""
        if self.view != "source" and not self._view_available(self.view):
            self.view = "source"

        # Full snapshots also arrive when a preview finishes. Refresh that preview
        # only when its actual selection, input frame, or common base changes.
        reference = _record(metadata.get("selected_reference"))
        self.sky_mask_button.setVisible(self.generated_target)
        self.inspector.reference_card.setVisible(bool(self.target_name))
        self.reference_button.setVisible(bool(self.target_name))
        self._project_stamp = (self.review.get("status"), reference,
                               _record(metadata.get("target_sky_mask")).get("digest"),
                               _record(metadata.get("target_sky_mask")).get("uncertain_digest"),
                               _record(_record(metadata.get("target_sky_mask")).get("clouds")).get("digest"))
        self._ha_effect_stamp = metadata.get("ha_adoption")
        self._composite_stamp = tuple(
            (source_id, source.get("path"), source.get("binding"), source.get("polygons"), source.get("polygons_enabled"),
             source.get("expansion_px"), source.get("feather_px"), source.get("stitch_alignment"))
            for source_id, source in self.sources.items()
        )
        self._refresh()
        self._schedule_preview()

    def set_context(self, status):
        self.review = {**self.review, **status}
        if self.view != "source" and not self._view_available(self.view):
            self.view = "source"
        self._refresh()
        self._schedule_preview()

    def set_busy(self, busy, stopping=False, message="", done=0, total=0):
        was_busy = self.busy
        self.busy = busy
        self.stopping = stopping
        running = self.working or self.busy
        self.dialog.stop.setVisible(running)
        self.dialog.stop.setEnabled(self.busy and not stopping)
        self.dialog.stop.setText(tr("正在停止…") if stopping else tr("停止任务"))
        self.dialog.close_button.setEnabled(not running)
        self.manual_dialog.apply_button.setEnabled(not running)
        status = message or self._task_message
        self.dialog.status.setText(status)
        self.dialog.status.setToolTip(status)
        self._refresh()
        if was_busy and not busy:
            self._schedule_preview()

    def set_task_result(self, result):
        kind, state = result.get("kind"), result.get("state")
        if kind == "meteor_preview":
            if state in PREVIEW_TERMINALS:
                self.set_preview(None, {
                    "source_id": self._preview_source_id, "candidate_id": self._preview_candidate_id, "view": self.view,
                    **result,
                })
            return
        if kind not in ("meteor_detect", "meteor_adopt"):
            return
        self._pending_kind = kind if state in ("running", "loading") else ""
        self.working = bool(self._pending_kind)
        self._task_message = _text(result.get("message"))
        self.set_busy(self.busy, self.stopping, self._task_message)
        if not self.working:
            self._schedule_preview()

    def _view_available(self, view):
        if view == "source":
            return True
        if self.generated_target and view == "composite":
            return bool(self.frames)
        if not self.valid_base:
            return False
        review_ready = self.review.get("status") in ("ready", "applied")
        if view == "composite":
            return self.has_manual_polygons or (review_ready and any(
                candidate.get("status") == "accepted" and candidate.get("mapped_polygon")
                for frame_info in self.frames.values() for candidate in frame_info["candidates"]
            ))
        return False

    def review_current_stitch(self):
        self._check_stitch_candidate(self.source_id, self.candidate_id)

    def _check_stitch_candidate(self, source_id, candidate_id):
        self._editing_stitch = True
        try:
            self.select(source_id, candidate_id)
            self.stitch_review_requested.emit(source_id, candidate_id)
        finally:
            self._editing_stitch = False
            self._schedule_preview()

    def _group_preview(self):
        if self.dialog.isVisible():
            self.dialog.reject()
        if self.view == "composite":
            if self.ensure_composite_mask and not self.ensure_composite_mask():
                return
            self.retry_preview()
        else:
            self.show_composite()

    def _return_to_stitch_review(self):
        self.show_source()
        if self.dialog.isVisible() and self._info.get("candidates"):
            self.review_current_stitch()
        else:
            self.open_review()

    def stitch_review_state(self):
        """Collect reviewable candidates and outstanding work in project order."""
        from meteor_align.stitch_meteor import all_stitch_candidates_rejected
        pending = []
        missing = []
        failed = []
        migration = []
        kept = 0
        for source_id, source in self.sources.items():
            if source.get("stitch_migration_error"):
                if all_stitch_candidates_rejected(source):
                    continue
                migration.append(source_id)
            elif source_id not in self.frames and source.get("stitch_alignment"):
                missing.append(source_id)
            elif source.get("status") == "待处理" and source.get("error"):
                failed.append(source_id)
            elif source_id not in self.frames:
                missing.append(source_id)
            else:
                for candidate in self.frames[source_id]["candidates"]:
                    if candidate["status"] == "accepted":
                        kept += 1
                    elif candidate["status"] != "rejected":
                        pending.append((source_id, candidate["id"]))
        return pending, missing, failed, migration, kept

    def _stitch_step(self):
        """Return the next action across all participating meteor photos."""
        pending, missing, failed, migration, kept = self.stitch_review_state()
        problems = []
        for label, ids in ((tr("待检测"), missing), (tr("对齐失败"), failed), (tr("换底图后无法复用定位"), migration)):
            if ids:
                names = tr("、").join(PureWindowsPath(self.sources[i].get("path") or i).name for i in ids)
                problems.append(tr("{label} {v1} 张：{names}", label=label, v1=len(ids), names=names))
        hint = " · ".join(problems)
        if pending:
            target = next((row for row in pending if row[0] == self.source_id), pending[0])
            hint = " · ".join(filter(None, (tr("整组剩余 {v0} 条待确认", v0=len(pending)), hint)))
            return tr("检查下一条待确认"), hint, lambda: self._check_stitch_candidate(*target)
        if missing:
            return tr("对齐星点并检测流星"), hint, self.alignment_requested.emit
        if failed:
            return tr("重试失败照片"), hint, self.alignment_requested.emit
        if migration:
            return tr("需处理旧底图定位"), hint + tr(" · 可切回原底图以保留原定位。"), None
        if not kept:
            return tr("返回检查流星选区"), tr("流星检查已完成 · 整组未保留流星，没有可导出的流星。"), self._return_to_stitch_review
        hint = tr("流星检查已完成 · 已保留 {kept} 条", kept=kept)
        if self.view == "composite":
            image, record = self._preview
            if self.composite_mask_ready and not self.composite_mask_ready():
                return tr("查看整组合成预览"), hint, self._group_preview
            if self._last_preview == self._preview_key() and record.get("view") == self.view:
                if record.get("state") == "completed" and image is not None and not image.isNull():
                    if record.get("occluded"):
                        hint = " · ".join(filter(None, (hint, tr("完全被前景遮挡：") + tr("、").join(record["occluded"]))))
                    if record.get("outside"):
                        hint = " · ".join(filter(None, (hint, tr("{v0} 条流星位于画布外，未参与合成", v0=len(record['outside'])))))
                    return tr("前往检查与导出"), hint, lambda: self.navigate("export")
                if record.get("state") in PREVIEW_TERMINALS:
                    return tr("重试整组合成预览"), record.get("message") or tr("预览未完成。"), self._group_preview
            return tr("正在生成整组合成预览…"), hint, None
        return tr("查看整组合成预览"), hint, self._group_preview

    def action_state(self):
        if self.manual_draft:
            return tr("开始自动标记与对齐"), False, tr("请闭合当前选区，或按 Esc 放弃。")
        if self.working:
            name = tr("正在采用…") if self._pending_kind == "meteor_adopt" else tr("正在自动标记与对齐…")
            return name, False, self._task_message
        reason = _text(self.review.get("reason")) or _text(self.review.get("blocked_reason"))
        if self.generated_target or not self.valid_base:
            if not self.target_name:
                return PANORAMA_LINK, not self.busy, PANORAMA_HINT
            if not self.sources:
                return tr("导入流星照片"), not self.busy, self.target_name
            if self.generated_target:
                text, hint, action = self._stitch_step()
                return text, not self.busy and action is not None, hint
            return tr("对齐星点并检测流星"), not self.busy, tr("目标底图 · {v0}", v0=self.target_name)
        if self.review.get("status") == "applied":
            return tr("检查与导出 →"), not self.busy, ""
        if self.review.get("status") == "ready" and self.review.get("can_adopt"):
            if not self.dialog.isVisible():
                return REVIEW_TEXT, not self.busy, ""
            return tr("采用保留候选"), not self.busy, ""
        if self.review.get("status") == "ready" and any(
            info.get("candidates") for info in self.frames.values()
        ):
            return tr("采用保留候选"), False, reason or tr("保留至少一个可映射的候选。")
        return (tr("重新标记与对齐") if self.frames else tr("开始自动标记与对齐"),
                not self.busy and bool(self.review.get("can_detect")),
                reason if self.frames or not self.review.get("can_detect") else "")

    def primary_action(self):
        if not self.action_state()[1]:
            return
        if self.generated_target or not self.valid_base:
            if not self.target_name:
                self.go_to_panorama()
            elif not self.sources:
                self.import_requested.emit()
            elif self.generated_target:
                self._stitch_step()[2]()
            else:
                self.alignment_requested.emit()
            return
        state = self.review.get("status")
        if state == "applied":
            self.navigate("export")
        elif state == "ready" and self.review.get("can_adopt"):
            # Review stays accessible from the workspace, but the irreversible
            # workflow action always happens in the candidate dialog.
            if self.dialog.isVisible():
                self._start("meteor_adopt", self.adopt_requested)
            else:
                self.open_review()
        else:
            self.start_detection()

    def start_detection(self):
        if self.manual_draft or self.busy or self.working or not self.review.get("can_detect"):
            return
        self.open_review()
        self._start("meteor_detect", self.detect_requested)

    def _start(self, kind, request):
        self._pending_kind = kind
        self.working = True
        self._task_message = tr("正在采用保留候选…") if kind == "meteor_adopt" else tr("正在自动标记与对齐…")
        if self._preview[1].get("state") == "loading":
            self._last_preview = None
        self.set_busy(self.busy, message=self._task_message)
        request.emit()

    def navigate(self, destination):
        self.dialog.reject()
        self.navigate_requested.emit(destination)

    def open_review(self):
        if self.block_manual_draft():
            return
        if not self.dialog.isVisible():
            self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
        self._refresh()
        self._schedule_preview()

    def _closed(self, result):
        self._schedule_preview()

    def toggle_canvas(self):
        self.expanded = not self.expanded
        self.expand_requested.emit(self.expanded)
        target = self.canvas.image if self.canvas.image.isVisible() else self.canvas
        target.setFocus(Qt.OtherFocusReason)

    def go_to_panorama(self):
        if not (self.busy or self.working or self.block_manual_draft()):
            self.navigate("panorama")

    def confirm_base_adoption(self):
        highlight(self.inspector.action if self.inspector.action.isVisible() else self.compact_action)

    def keep_candidate(self):
        self.decide("accepted")

    def reject_candidate(self):
        self.decide("rejected")

    def keep_all(self):
        self.batch_decide("accepted")

    def reject_all(self):
        self.batch_decide("rejected")

    def decide(self, status):
        if self.block_manual_draft():
            return
        if self.can_decide and self._candidate and not self.is_manual_selected:
            old = self._candidate.get("status")
            self.decision_requested.emit(self.source_id, self.candidate_id, status)
            if old != status and self._candidate.get("status") == status:
                inspector = self.dialog.inspector if self.dialog.isVisible() else self.inspector
                confirm_review(inspector.badge)

    def batch_decide(self, status):
        if self.can_decide:
            summary = self.dialog.counts.text()
            self.batch_requested.emit("", status)
            if self.dialog.counts.text() != summary:
                confirm_review(self.dialog.counts)

    def edit_parameter(self, key, value):
        if self.manual_draft:
            return
        if self.is_manual_selected:
            if self.can_edit_manual:
                self.manual_parameters_requested.emit(self.source_id, {key: value})
        elif self.source_id and self.can_decide and self._info:
            self.parameters_requested.emit(self.source_id, {key: value})

    def step_photo(self, delta):
        if self.view == "composite":
            return
        ids = list(self.sources)
        if self.source_id in ids:
            index = ids.index(self.source_id) + delta
            if 0 <= index < len(ids):
                if ((index == 0 and self.stepper.previous.hasFocus()) or
                        (index == len(ids) - 1 and self.stepper.next.hasFocus())):
                    self.canvas.setFocus(Qt.OtherFocusReason)
                self.select(ids[index])
                if self.source_id == ids[index] and delta:
                    highlight(self.stepper.filename)

    def select(self, source_id, candidate_id=""):
        if (source_id, candidate_id) == (self.source_id, self.candidate_id):
            return
        if source_id not in self.sources:
            return
        if self.block_manual_draft():
            self._refresh()
            return
        previous_source = self.source_id
        self.source_id, self.candidate_id = source_id, candidate_id
        if source_id != previous_source:
            self.manual_status = {}
            self.manual_status_requested.emit(source_id)
        if not self._view_available(self.view):
            self.view = "source"
        self._refresh()
        self._schedule_preview()

    def set_view(self, view):
        if view != self.view and self._view_available(view):
            if self.block_manual_draft():
                self._refresh()
                return
            if (view == "composite" and self.generated_target and self.ensure_composite_mask
                    and not self.ensure_composite_mask()):
                self._refresh()
                return
            self.view = view
            self._refresh()
            self._schedule_preview()

    def _refresh(self):
        source = _record(self.sources.get(self.source_id))
        ids = list(self.sources)
        position = ids.index(self.source_id) + 1 if self.source_id in self.sources else 0
        show_photo_navigation = bool(ids) and self.view != "composite"
        can_switch = show_photo_navigation and not (self.busy or self.working or self.manual_draft)
        self.stepper.setVisible(show_photo_navigation)
        if show_photo_navigation:
            name = PureWindowsPath(source.get("path", "")).name or self.source_id
            self.stepper.set_photo(position - 1, len(ids), name, can_switch)
        info, candidate = self._info, self._candidate
        for inspector in (self.inspector, self.dialog.inspector):
            inspector.refresh(self, source, info, candidate)
        for view, button in self.view_buttons.items():
            enabled = self._view_available(view)
            for control in (button, self.dialog.view_buttons[view]):
                control.setEnabled(enabled)
                control.setChecked(view == self.view)
        self.import_button.setEnabled(not self.busy and not self.working and not self.manual_draft)
        self._refresh_actions()
        self.review_button.setEnabled(bool(self.sources) and not self.busy and not self.working)
        manual_counts = {source_id: len(self.manual_polygons(source_id)) for source_id in self.sources}
        stale_source = self.source_id if self.manual_selection_stale else ""
        self.dialog.update_tree(self.sources, self.frames, manual_counts, stale_source,
                                (self.source_id, self.candidate_id))

        counts = dict.fromkeys(DECISIONS, 0)
        has_review_candidates = False
        for source_id, source in self.sources.items():
            frame = self.frames.get(source_id)
            if frame:
                candidates = frame["candidates"]
                has_review_candidates |= bool(candidates)
                decision_key = "status"
            else:
                candidates = _record(source.get("stitch_alignment")).get("candidates", [])
                decision_key = "decision"
            for candidate in candidates:
                decision = candidate.get(decision_key)
                counts[decision if decision in counts else "pending"] += 1
        self.dialog.counts.setText(
            tr("{v0} 张 · 候选 {v1}\n保留 {v2} · 排除 {v3} · 待定 {v4}", v0=len(self.sources), v1=sum(counts.values()), v2=counts['accepted'], v3=counts['rejected'], v4=counts['pending']),
        )
        for button in (self.dialog.accepted, self.dialog.rejected):
            button.setVisible(not self.generated_target)
            button.setEnabled(self.can_decide and has_review_candidates)
        self.dialog.retry.setVisible(bool(self.frames) and not self.generated_target)
        self.dialog.retry.setEnabled(not self.busy and not self.working and bool(self.review.get("can_detect")))

    def _refresh_actions(self):
        text, enabled, hint = self.action_state()
        for inspector in (self.inspector, self.dialog.inspector):
            inspector.action.setText(text)
            inspector.action.setEnabled(enabled)
            inspector.action_hint.setText(hint)
            inspector.action_hint.setVisible(bool(hint))
        compact = not self._inspector_visible and not self.expanded
        self.compact_action.setText(text)
        self.compact_action.setEnabled(enabled)
        self.compact_action.setToolTip(hint)
        self.compact_action.setVisible(compact)
        has_base = bool(self.target_name or self.valid_base)
        self.review_button.setVisible(has_base and (
            any(source.get("stitch_alignment") for source in self.sources.values())
            if self.generated_target else text != REVIEW_TEXT))
        stale = not self.generated_target and self.review.get("status") == "stale"
        needs_base = compact and not self.valid_base and not self.target_name
        banner = (PANORAMA_HINT if needs_base else
                  tr("底图或流星素材已变化，请重新标记与对齐。"))
        self.banner_text.setText(banner if stale or needs_base else "")
        self.base_link.setVisible(needs_base)
        can_navigate = not (self.busy or self.working or self.manual_draft)
        self.base_link.setEnabled(can_navigate)
        for canvas in (self.canvas, self.dialog.canvas):
            canvas.go_panorama.setEnabled(can_navigate)
        self.banner.setVisible(stale or (needs_base and bool(self.sources)))

    def _schedule_preview(self):
        if not self.active and not self.dialog.isVisible():
            return
        if not self.source_id:
            self._preview = (None, {})
            self._last_preview = None
            self._show_preview()
            return
        if self._waiting_for_mask():
            self._preview_timer.stop()
            self._last_preview = None
            return
        key = self._preview_key()
        if self._last_preview != key:
            self._preview = (None, {
                "state": "loading", "source_id": self._preview_source_id, "candidate_id": self._preview_candidate_id,
                "view": self.view,
            })
            self._show_preview()
            self._preview_timer.start(0)
        else:
            self._show_preview()

    @property
    def _preview_source_id(self):
        if self.generated_target and self.view == "composite":
            return next(iter(self.sources), "")
        return self.source_id

    @property
    def _preview_candidate_id(self):
        if self.generated_target and self.view == "composite":
            return ""
        if self.generated_target and self.view == "source" and not self.is_manual_selected:
            return ""
        return self.candidate_id

    def _preview_key(self):
        source = _record(self.sources.get(self.source_id))
        if self.view == "source":
            stamp = (source.get("path"), self._info.get("input_signature"))
        elif self.view == "composite":
            stamp = (self._project_stamp, self.frames, self._composite_stamp, self._ha_effect_stamp, self.valid_base)
        else:
            stamp = (self._project_stamp, self._info, self.valid_base, self._composite_stamp)
        return self._preview_source_id, self._preview_candidate_id, self.view, stamp

    def retry_preview(self):
        if not self.busy and not self.working:
            self._last_preview = None
            self._schedule_preview()

    def _waiting_for_mask(self):
        return (self.generated_target and self.view == "composite" and self.composite_mask_ready
                and not self.composite_mask_ready())

    def _request_preview(self):
        visible = self.active or self.dialog.isVisible()
        if not self.source_id or not visible or self.working or self.busy or self.manual_draft or self._editing_stitch:
            return
        if self._waiting_for_mask():
            return
        key = self._preview_key()
        if key != self._last_preview:
            self._last_preview = key
            self.preview_requested.emit(self._preview_source_id, self._preview_candidate_id, self.view)

    def set_preview(self, image, record):
        if (record.get("source_id"), record.get("candidate_id") or "", record.get("view")) != (
            self._preview_source_id, self._preview_candidate_id, self.view,
        ):
            return
        self._last_preview = self._preview_key()
        self._preview = (image, record)
        self._show_preview()
        self._refresh_actions()

    def show_adopted_preview(self, signature, image):
        self._adopted_preview = (signature, image)
        self._show_preview()

    def _show_preview(self):
        image, record = self._preview
        source = _record(self.sources.get(self.source_id))
        name = PureWindowsPath(source.get("path", "")).name or self.source_id
        title = f"{name} · {VIEWS[self.view]}" if name and self.view != "composite" else VIEWS[self.view]
        if self.generated_target and self.view == "composite":
            count = sum(candidate["status"] == "accepted" for frame in self.frames.values()
                        for candidate in frame["candidates"])
            title = tr("整组合成预览 · 已保留 {count} 条", count=count)
        state = record.get("state")
        needs_base = not self.valid_base and not self.target_name
        if state in ("loading", "running"):
            message = tr("正在读取预览…")
        elif state in PREVIEW_TERMINALS:
            message = _text(record.get("message")) or tr("读取预览失败。")
        elif needs_base:
            message = PANORAMA_HINT
        elif not self.sources:
            message = tr("导入流星照片后，可开始自动标记与对齐。")
        else:
            message = tr("开始自动标记与对齐后，可在此查看照片与选区。")
        size = record.get("source_size")
        if not isinstance(size, (list, tuple)) or len(size) != 2 or not all(
            isinstance(value, (int, float)) and value > 0 for value in size
        ):
            size = ()
        candidates = self._info.get("candidates", []) if (
            self.view == "source" and (self.generated_target or self.review.get("status") != "stale")
        ) else []
        if self.view == "source":
            mapped = {candidate.get("id") for candidate in candidates}
            candidates = [*candidates, *(manual_outline(index, polygon, stale=self.manual_selection_stale)
                           for index, polygon in enumerate(self.manual_polygons()) if f"manual:{index}" not in mapped)]
        if getattr(self, "_ha_thumbnail_image", None) is not None and not self.sources:
            image = self._ha_thumbnail_image
            title = tr("已采用的 Hα 底图")
            size = (image.width(), image.height())
        elif self._adopted_preview and not self.sources:
            _, image = self._adopted_preview
            title = tr("本工程生成的全景")
            size = (image.width(), image.height())
        for canvas in (self.canvas, self.dialog.canvas):
            render_key = (image.cacheKey() if image is not None else None, size, title, message)
            if getattr(canvas, "render_key", None) != render_key:
                canvas.render_key = render_key
                canvas.set_preview(image, size, title, message)
            canvas.image.set_outlines(candidates, self.candidate_id)
            if canvas is self.canvas and self.view == "source" and self.manual_draft:
                canvas.image.set_draft(self.manual_draft)
            canvas.retry.setVisible(state in PREVIEW_TERMINALS)
            canvas.retry.setEnabled(not self.busy and not self.working)
            canvas.go_panorama.setVisible(needs_base)
            canvas.legend.setVisible(bool(canvas.image._outlines) and canvas.width() >= 378)
        self.inspector.refresh_manual(self)
