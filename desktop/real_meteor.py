"""V2.1 meteor review panels backed by the current processing document."""
from localization import tr
from dataclasses import dataclass
from math import atan2, cos, sin
from pathlib import Path

from PyQt6.QtCore import QPointF, QRect, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QApplication, QAbstractSpinBox, QFileDialog, QMessageBox, QSpinBox

import meteor as ui
import meteor_edit
from meteor_validity import blocking_reason
from controls import inspector_tabs, footer as style_footer
from processing import changed, selected
from meteor_guard import manual_pending
from processing import classification_block


@dataclass(frozen=True)
class _ReviewEntry:
    index: int
    photo: dict
    number: int = 0
    candidate: dict | None = None

    @property
    def key(self):
        return self.index, self.number

    @property
    def state(self):
        if self.candidate is not None:
            return self.candidate["state"]
        if self.photo.get("problem"):
            return 4
        return 3

    @property
    def name(self):
        return Path(self.photo["path"]).name


def _entries(h):
    entries = []
    for index, photo in enumerate(h.rows):
        if not photo["enabled"] or classification_block(photo):
            continue
        candidates = photo["candidates"]
        entries.extend(_ReviewEntry(index, photo, j, candidate) for j, candidate in enumerate(candidates))
        if not candidates:
            entries.append(_ReviewEntry(index, photo))
    return entries


def _current_key(h):
    return min(h.indices[3], max(0, len(h.rows) - 1)), h.candidate


def _current_entry(h, entries):
    key = _current_key(h)
    return next((entry for entry in entries if entry.key == key), None)


def _visible(h, entries):
    return [entry for entry in entries if h.filter == -1 or h.filter == entry.state]


def _manual_draft(h):
    if manual_pending(h):
        return True
    if meteor_edit.draft(h):
        h.notice("请先应用轨迹修改或按 Esc 退出")
        return True
    return False


def _choose(h, entry):
    if h.task or _manual_draft(h):
        return
    h.choose(entry.index)
    h.select_candidate(entry.number)


def index_total(h):
    """Return the current zero-based timeline index and visible entry count."""
    if h.page != 3:
        return -1, 0
    visible = _visible(h, _entries(h))
    key = _current_key(h)
    return next((i for i, entry in enumerate(visible) if entry.key == key), -1), len(visible)


def advance(h, delta):
    if h.page != 3 or h.task or not delta:
        return
    visible = _visible(h, _entries(h))
    if not visible:
        return
    key = _current_key(h)
    active = next((i for i, entry in enumerate(visible) if entry.key == key), -1)
    index = 0 if active < 0 else min(len(visible) - 1, max(0, active + delta))
    if delta==-1 and (edit:=meteor_edit.draft(h)):
        _,candidate=meteor_edit.current(h)
        if edit.polygon!=candidate["polygon"] or edit.landing!=candidate.get("landing",[0.,0.]):
            h.notice("请先应用轨迹修改或按 Esc 退出")
            return
        previous=next((e for e in reversed(visible[:max(0,active)]) if e.candidate),None)
        if not previous:
            h.notice("当前已是第一条候选")
            return
        h.stop_tools()
        _choose(h,previous)
        meteor_edit.start(h)
        return
    _choose(h, visible[index])


def next_pending(h):
    if h.task or _manual_draft(h):
        return
    pending = [entry for entry in _entries(h) if entry.state == 0]
    if not pending:
        h.notice("没有待定候选")
        return
    key = _current_key(h)
    if h.filter in (1, 2):
        h.filter = -1
    _choose(h, next((entry for entry in pending if entry.key > key), pending[0]))


def vote(h, state, apply):
    """Call the host vote handler and keep the timeline selection visible."""
    if h.task or _manual_draft(h):
        return
    entry = _current_entry(h, _entries(h))
    if entry is None or entry.candidate is None or entry.state == state:
        return
    if state == 1 and (reason := blocking_reason(h.doc,entry.photo,entry.candidate)):
        h.notice(reason+"，请调整落点或遮罩")
        return
    apply(state)
    if h.filter not in (-1, state):
        remaining = _visible(h, _entries(h))
        if remaining:
            _choose(h, next((item for item in remaining if item.key > entry.key), remaining[0]))
        else:
            h.filter = -1
            h.refresh()


def batch(h, state):
    if state not in (1,2) or h.task or (h.page == 3 and _manual_draft(h)):
        return
    candidates = [(row,candidate) for row in selected(h.doc,"meteor")
                  for candidate in row["candidates"] if candidate["state"] != state]
    updates = [candidate for row,candidate in candidates
               if state == 2 or not blocking_reason(h.doc,row,candidate)]
    skipped = len(candidates)-len(updates)
    if not updates:
        h.notice("无可更改候选" if not skipped else f"{skipped} 条候选无有效落点，保留原审阅状态")
        return
    title = "全部保留" if state == 1 else "全部排除"
    message = f"将 {len(updates)} 条启用候选设为“{ui.VOTES[state]}”？可通过撤销恢复。"
    if skipped:
        message += f"\n{skipped} 条无有效落点的候选保留原审阅状态。"
    choices = QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No
    if QMessageBox.question(h,title,message,choices,QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
        return
    h.checkpoint()
    for candidate in updates:
        candidate["state"] = state
    changed(h.doc,"meteor")
    if h.page == 3 and h.filter not in (-1,state):
        h.filter = -1
    h.refresh()
    h.notice(f"已{ui.VOTES[state]} {len(updates)} 条候选"+(f" · {skipped} 条待核对" if skipped else ""))


def _extent(candidate):
    points = candidate["polygon"]
    cx = sum(x for x, _ in points) / len(points)
    cy = sum(y for _, y in points) / len(points)
    xx = sum((x - cx) ** 2 for x, _ in points)
    yy = sum((y - cy) ** 2 for _, y in points)
    xy = sum((x - cx) * (y - cy) for x, y in points)
    angle = atan2(2 * xy, xx - yy) / 2
    axis_x, axis_y = cos(angle), sin(angle)
    along = [x * axis_x + y * axis_y for x, y in points]
    return round(max(along) - min(along))


def _track_thumbnail(entry, width, height, original=None):
    photo, candidate = entry.photo, entry.candidate
    if original is None:
        if not photo.get("thumb") and photo.get("stamp"):
            from thumbnails import Deferred
            return Deferred(photo, lambda image: _track_thumbnail(entry, width, height, image))
        original = QPixmap(photo.get("thumb", ""))
    if original.isNull() or candidate is None:
        return original
    sx, sy = original.width() / photo["width"], original.height() / photo["height"]
    points = [(x * sx, y * sy) for x, y in candidate["polygon"]]
    xs, ys = zip(*points)
    center_x, center_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    aspect = width / height
    crop_width = min(original.width(), original.height() * aspect,
                     max(14, (max(xs) - min(xs)) * 1.45, (max(ys) - min(ys)) * 1.45 * aspect))
    crop_height = crop_width / aspect
    left = max(0, min(original.width() - crop_width, center_x - crop_width / 2))
    top = max(0, min(original.height() - crop_height, center_y - crop_height / 2))
    crop = QRect(round(left), round(top), max(1, round(crop_width)), max(1, round(crop_height)))
    image = original.copy(crop).scaled(width, height, Qt.AspectRatioMode.IgnoreAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor("#ff7666"), 1.1, Qt.PenStyle.DashLine))
    painter.drawPolygon(QPolygonF([
        QPointF((x - crop.x()) * width / crop.width(), (y - crop.y()) * height / crop.height())
        for x, y in points
    ]))
    painter.end()
    return image


def _automatic_sphere(h):
    if h.task or _manual_draft(h):
        return
    manual = [row for row in selected(h.doc, "meteor")
              if row.get("alignment", {}).get("manual")
              and row["alignment"].get("method") in ("sphere", "icrs")]
    if not manual:
        h.submit("sphere")
        return
    buttons = QMessageBox.StandardButton
    choice = QMessageBox.question(h, tr("自动球面定位"),
        tr("有 {count} 张原片已手工定位，是否同时重算？").format(count=len(manual))+"\n"+
        tr("选择“否”将保留有效的手工定位，仅计算其余原片。重算失败时保留原手工定位。"),
        buttons.Yes | buttons.No | buttons.Cancel, buttons.No)
    if choice in (buttons.Yes, buttons.No):
        h.submit("sphere", replace_manual=choice == buttons.Yes)


def _select_tool(h):
    if _manual_draft(h):
        return
    if h.view[3] in (3, 4):
        h.mode(1)
    else:
        h.stop_tools()
        h.refresh()


def _toggle_brush(h):
    if h.task or _manual_draft(h):
        return
    if h.tool == "matte":
        h.stop_tools()
        h.refresh()
    elif h.doc["sky"]:
        h.panel = 1
        if h.view[3] != 3:
            h.mode(3)
        h.brush(h.sky_brush)
    else:
        h.panel = 1
        h.refresh()


class _TimelineStates(list):
    def __getitem__(self, index):
        # The shared bar looks up the selected state even with no current clip.
        return 3 if index == len(self) else super().__getitem__(index)


class _Timeline:
    """Expose real candidate rows to the shared V2.1 timeline renderer."""

    page = 3
    issue = staticmethod(lambda _: "")

    def __init__(self, h, entries):
        self.host = h
        self.entries = entries
        self.icon = h.icon
        self.canvas = h.canvas
        self.sel = [0, 0, next((i for i, entry in enumerate(entries) if entry.key == _current_key(h)), len(entries))]
        self.data = {
            "states": _TimelineStates(entry.state for entry in entries),
            "mask": True,  # The real mask tool handles availability itself.
            "sourceIds": [entry.index for entry in entries],
            "polys": {str(i): True for i, entry in enumerate(entries)
                      if entry.candidate and entry.candidate.get("manual")},
        }
        if not hasattr(h, "_meteor_scroll"):
            h._meteor_scroll = {}
        self._meteor_scroll = h._meteor_scroll
        self._meteor_last_strip = getattr(h, "_meteor_last_strip", None)
        self._meteor_last_selection = getattr(h, "_meteor_last_selection", None)

    @property
    def thumbnail_width(self):
        return self.host.thumbnail_width

    @thumbnail_width.setter
    def thumbnail_width(self, value):
        self.host.thumbnail_width = value

    @property
    def tool(self):
        return "brush" if self.host.tool == "matte" else self.host.tool

    @property
    def filter(self):
        return self.host.filter

    @filter.setter
    def filter(self, value):
        self.host.filter = value

    def ordered(self):
        return [i for i, entry in enumerate(self.entries)
                if entry.candidate and self.filter in (-1, entry.state)]

    def file(self, _group, index):
        return self.entries[index].name if index < len(self.entries) else ""

    def track(self, index):
        candidate = self.entries[index].candidate if index < len(self.entries) else None
        return 0, 0, _extent(candidate) * 1672 / 8256 if candidate else 0, 0

    def thumb(self, _group, index, width, height, _mode):
        return _track_thumbnail(self.entries[index], width, height)

    def notice(self, text):
        self.host.notice(text)

    def choose(self, index):
        _choose(self.host, self.entries[index])

    def toggle_tool(self, tool):
        if tool == "manual":
            if self.host.tool != "manual":
                self.host.stop_tools()
            self.host.manual_mode()
        elif tool == "brush":
            _toggle_brush(self.host)
        else:
            _select_tool(self.host)

    def next_pending(self):
        next_pending(self.host)

    def vote(self, state):
        self.host.vote(state)

    def refresh(self):
        self.host.refresh()


def _add(parent, button, enabled=True):
    button.setEnabled(bool(enabled))
    parent.addWidget(button)
    return button


def _body_info(layout, title, value, color=ui.TEXT):
    label = ui.info_label(value, color)
    label.setMinimumWidth(0)
    label.setWordWrap(True)
    item, row = ui._container(False, gap=8)
    item.setMinimumHeight(20)
    row.addWidget(ui.info_label(title, ui.MUTED))
    row.addStretch()
    row.addWidget(label)
    layout.addWidget(item)


def _select_tab(h, index):
    if _manual_draft(h):
        return
    h.panel = index
    if (h.view[3] == 3 and index != 1) or (h.view[3] == 4 and index != 2):
        h.mode(1)
    else:
        h.refresh()


def _section(h, column, key, title, tail=None, opened=True):
    body, content = ui._body(13, 19, 14, 17) if h.width() >= 1680 and h.height() >= 950 else ui._body(9, 16, 12, 13)
    column.addWidget(ui._section(h, key, title, body, tail, opened))
    return content


def _parameter(h, title, initial, low, high, default, edit):
    box, row = ui._container(False, gap=11 if h.width()>=1680 and h.height()>=950 else 7)
    name = ui.info_label(title, ui.TEXT)
    name.setMinimumWidth(54)
    row.addWidget(name)
    slider = ui._ResetSlider(lambda: synchronize(default))
    slider.setRange(low, high)
    slider.setValue(initial)
    slider.setAccessibleName(title)
    slider.setStyleSheet("""
        QSlider::groove:horizontal {height:3px; background:#101113; border-radius:1px;}
        QSlider::sub-page:horizontal {background:#bfc1c5;}
        QSlider::handle:horizontal {background:#d8dadd; width:10px; margin:-4px 0; border-radius:5px;}
    """)
    row.addWidget(slider, 1)
    spin = QSpinBox()
    spin.setRange(low, high)
    spin.setValue(initial)
    spin.setAccessibleName(title + "像素数")
    spin.setSuffix(" px")
    spin.setFixedSize(60, 24)
    spin.setKeyboardTracking(False)
    spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    spin.setAlignment(Qt.AlignmentFlag.AlignRight)
    spin.setStyleSheet("QSpinBox {background:#17181a; border:1px solid #3a3c41; border-radius:3px; color:#d6d8dc; font:600 12px Consolas;}")
    row.addWidget(spin)
    drag_started = False
    value = initial

    def synchronize(new_value):
        nonlocal value, drag_started
        if value == new_value:
            return
        value = new_value
        slider.setValue(new_value)
        spin.setValue(new_value)
        edit(new_value, not drag_started)
        drag_started = slider.isSliderDown()

    def release():
        nonlocal drag_started
        drag_started = False

    slider.sliderReleased.connect(release)
    slider.valueChanged.connect(synchronize)
    spin.valueChanged.connect(synchronize)
    row.addWidget(ui._tool(h, "reset", "重置" + title, lambda: synchronize(default), width=18))
    return box


class _CandidateDetail(ui._ImageButton):
    def bind_source(self,entry):
        self.entry=entry
        self.host.canvas.loader.switched.connect(self.refresh_source)
        self.refresh_source()

    def refresh_source(self):
        # Draw the individual track from the decoded source, not the small strip thumbnail.
        from PyQt6.QtGui import QColorSpace
        import numpy as np
        src=self.host.canvas.loader.source
        if not src or list(src.uid)!=self.entry.photo["stamp"]:return
        points=np.asarray(self.entry.candidate["polygon"])
        center=(points.max(axis=0)+points.min(axis=0))/2
        aspect=440/175
        side=min(src.width,int(src.height*aspect),max(96,int(1.6*max(np.ptp(points[:,0]),aspect*np.ptp(points[:,1])))))
        height=max(1,round(side/aspect))
        left=max(0,min(src.width-side,int(center[0]-side/2)))
        top=max(0,min(src.height-height,int(center[1]-height/2)))
        step=max(1,side//880)
        try:
            src.check()
            image=src.image_region((left,top,left+side,top+height),step=step)
            view=image.convertedToColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
            if view.isNull():return
            patch=QPixmap.fromImage(view).scaled(440,175,Qt.AspectRatioMode.IgnoreAspectRatio,
                                                Qt.TransformationMode.SmoothTransformation)
        except (OSError,ValueError):return
        painter=QPainter(patch)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#ff7666"),1.1,Qt.PenStyle.DashLine))
        painter.drawPolygon(QPolygonF([QPointF((a-left+.5)*440/side,(b-top+.5)*175/height) for a,b in points]))
        painter.end()
        from thumbnails import bind
        bind(self,patch)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        self.host.icon("search", 15, "#f1f2f4", adaptive=False).paint(painter, self.width() - 22, self.height() - 22, 15, 15)
        painter.end()


def _selection(h, column, entry):
    candidate = entry.candidate if entry else None
    photo = h.current
    title = "亮轨迹候选" if candidate else "当前照片"
    tail = ui._label(entry.name if entry else "", ui.MUTED, 11, True)
    tail.setMinimumWidth(0)
    tail.setToolTip(tail.text())
    body = _section(h, column, "candidate", title, tail)
    detail = None
    if candidate:
        def locate():
            if _manual_draft(h):
                return
            if h.view[3] >= 2:
                h.mode(1)
            h.rawMarks = h.follow = True
            h.canvas.locate("file")

        detail = _CandidateDetail(h, _track_thumbnail(entry, 440, 175), "在原图中定位轨迹", locate, "real")
        detail.bind_source(entry)
        detail.setFixedHeight(100)
        body.addWidget(detail)
        info, row = ui._container(False, gap=13)
        info.setMinimumHeight(19)
        row.addWidget(ui._label(f"候选 {entry.number + 1:02d}", ui.MUTED, 12))
        row.addWidget(ui._line())
        row.addWidget(ui._label(f"{_extent(candidate)} px", ui.TEXT, 12, True, True))
        row.addStretch()
        row.addWidget(ui._state(h, ui.VOTES[entry.state], ui.VOTE_COLORS[entry.state]))
        body.addWidget(info)
        decisions, row = ui._container(False, gap=7)
        fills = ("#4c3a20", "#253e37", "#462e2f")
        for state in (1, 0, 2):
            color = ui.VOTE_COLORS[state]
            style = ui.STANDARD
            if state == entry.state:
                style += f"QPushButton {{background:{fills[state]}; color:{color}; border-color:{color};}}"
            row.addWidget(ui._button(h, ui.VOTES[state], lambda value=state:h.vote(value),
                                     ui.VOTE_ICONS[state], color, style), 1)
        body.addWidget(decisions)
    else:
        if not photo:
            message = "导入流星照片后开始审阅。"
        elif not photo["enabled"]:
            message = "当前照片未参与处理。"
        elif photo.get("problem"):
            message = photo["problem"]
        elif photo.get("detected"):
            message = "本片未发现候选，可使用手工圈选补充轨迹。"
        else:
            message = "尚未检测候选，可在对齐面板检测或手工圈选。"
        body.addWidget(ui._note(message))

    if candidate:
        projection = candidate.get("projection", {})
        warning = blocking_reason(h.doc,photo,candidate) or projection.get("sky_warning") or projection.get("warning")
        if warning:
            body.addWidget(ui._note(warning, ui.AMBER))
        elif projection.get("check", {}).get("status") == "corrected":
            body.addWidget(ui._note("已按附近星点校正落点 · 详见对齐", ui.GREEN))
    spherical = (photo or {}).get("alignment", {}).get("method") in ("sphere", "icrs")
    editing = meteor_edit.draft(h)
    if candidate and editing:
        operations,row = ui._container(False,gap=6)
        row.addWidget(ui._button(h,"取消修改",
                                 lambda:meteor_edit.start(h),"polygon"),1)
        body.addWidget(operations)
        body.addWidget(ui._note("拖动原图顶点、端点或宽度。按住 Shift 可优先选中端点或宽度。"))
        if editing.outlines:
            body.addWidget(ui._note("拖动底图上的十字移动整条轨迹。"))
        body.addWidget(ui._button(h,"应用并检查下一条",lambda:meteor_edit.apply(h,True),
                                  "check","#171819",ui.ACCENT_BUTTON))
    def apply_edges():
        enabled = selected(h.doc, "meteor")
        values = {key:photo[key] for key in ("expansion", "feather")}
        updates = [row for row in enabled if any(row[key] != value for key, value in values.items())]
        if updates:
            h.checkpoint()
            for row in updates:
                row.update(values)
            changed(h.doc, "meteor")
            h.refresh()
        h.notice("已应用到全部启用流星照片")

    apply = ui._button(h, "应用到全部", apply_edges, style=ui.PLAIN, height=23)
    apply.setEnabled(bool(photo and photo["enabled"] and not spherical and not editing))
    body = _section(h, column, "edge", "选区边缘", apply)
    for key, caption, default in (("expansion", "外扩", 20), ("feather", "羽化", 12)):
        if not photo:
            break
        editor = _parameter(h, caption, photo[key], 0, 500 if key == "feather" else 200, default,
                            lambda value, checkpoint, k=key: h.edit(photo, k, value, "meteor", checkpoint, False))
        editor.setEnabled(photo["enabled"] and not spherical and not editing)
        body.addWidget(editor)
    explanation = ("球面定位按投影边界和天空遮罩处理。" if spherical else
                   "按原图像素计算，先外扩再羽化。" if photo else "选择流星照片后可调整选区边缘。")
    body.addWidget(ui._note(explanation))

    manual = h.tool == "manual"
    hand = bool(candidate and candidate.get("manual"))
    body = _section(h, column, "hand", "手工选区", opened=hand or manual)
    if candidate and not editing:
        _add(body,ui._button(h,"编辑当前选区  E",lambda:meteor_edit.start(h),"polygon"),not manual)
    _add(body, ui._button(h, "结束圈选" if manual else "手动圈选", h.manual_mode, "polygon"),
         photo and photo["enabled"] and not editing)
    if hand and not editing:
        def remove():
            if _manual_draft(h):
                return
            h.checkpoint()
            photo["candidates"].pop(entry.number)
            h.candidate = min(entry.number, max(0, len(photo["candidates"]) - 1))
            changed(h.doc, "meteor")
            h.refresh()

        _add(body, ui._button(h, "撤销手工选区", remove, "undo"))
    return detail


def _mask(h, column):
    sky = h.doc["sky"]
    generating = bool(h.sky_worker.job)
    have_base = bool(h.doc["base"])
    mask_toggle = ui._tool(h, "eye", "预览天空遮罩", lambda:h.mode(1 if h.view[3] == 3 else 3),
                           h.view[3] == 3)
    mask_toggle.setEnabled(bool(sky))
    body = _section(h, column, "mask", "天空遮罩", mask_toggle)
    if sky:
        state = "已确认" if sky["confirmed"] else "待复核"
        _body_info(body, sky["source"], state, ui.GREEN if sky["confirmed"] else ui.AMBER)
        _body_info(body, "平均透过率", f'{sky["coverage"]:.1%}')
        if sky.get("uncertain") is not None:
            _body_info(body, "需复核区域", f'{sky["uncertain"]:.1%}', ui.AMBER)
            if sky.get("review_flags"):
                reviewing=h.view[3]==3 and h.show_uncertain
                def review():
                    if manual_pending(h):return
                    h.show_uncertain=not reviewing
                    h.mode(3)
                _add(body,ui._button(h,"返回天空遮罩" if reviewing else "查看需复核区域",review,"eye"))
    else:
        body.addWidget(ui._note("采用底图后可生成或导入天空遮罩。" if not have_base else
                                 "正在后台生成天空遮罩" if generating else "尚无天空遮罩。"))
    _add(body, ui._button(h, "导入天空遮罩…", h.pick_sky, "import"), have_base)
    _add(body, ui._button(h, "重新生成遮罩" if sky else "自动生成遮罩", lambda:h.submit("sky") if sky or h.doc["merge"]
         else h.sky_worker.start(explicit=True), "spark"), have_base and not generating)
    if sky:
        if not sky["confirmed"]:
            _add(body, ui._button(h, "确认使用当前遮罩", h.accept_sky, "check",
                                  "#171819", ui.ACCENT_BUTTON))
        _add(body, ui._button(h, "停用当前遮罩", h.detach_sky))
    body = _section(h, column, "brush", "修正遮罩")
    body.addWidget(ui._note("右侧白色为需复核区域。修订时自动切回天空遮罩。" if h.show_uncertain and h.view[3]==3 and sky and sky.get("review_flags") else "左侧为底图，右侧白色保留天空，黑色排除地景。"))
    width = _parameter(h, "笔刷直径", h.brush_width, 1, 1024, 36,
                       lambda value, _: setattr(h, "brush_width", value))
    _add(body, width, sky)
    options, row = ui._container(False, gap=6)
    for value, name in ((False, "涂为前景"), (True, "涂为天空")):
        def switch(which=value):
            h.sky_brush = which
            h.refresh()

        button = ui._button(h, name, switch, style=ui.STANDARD + """
            QPushButton:checked {background:#3c3535; border-color:#815651; color:#ffab9e;}
        """, checked=value == h.sky_brush)
        row.addWidget(button, 1)
    _add(body, options, sky)
    _add(body, ui._button(h, "完成修正" if h.tool == "matte" else "开始修正", lambda:_toggle_brush(h),
                          "brush"), sky)


def _alignment(h, column):
    doc, photo = h.doc, h.current
    base, sky = doc["base"], doc["sky"]
    body = _section(h, column, "base", "共同底图")
    if base:
        _body_info(body, "来源", "外部全景 TIFF" if base["origin"] == "external" else "工程拼接")
        _body_info(body, "当前底图", "Hα 合成底图" if doc["ha"] else "全景底图")
        if base["origin"] == "external":
            def pick_model():
                path,_ = QFileDialog.getOpenFileName(h,tr("选择 Pixel↔ICRS v3 模型"),
                                                     str(Path(base["path"]).parent),"JSON (*.json)")
                if path:
                    h.submit("sphere_reference",path=path)
            ref = base.get("astrometry")
            if ref:
                _body_info(body,"Pixel↔ICRS v3",Path(ref["path"]).name,ui.GREEN)
            _add(body,ui._button(h,"更换天球模型…" if ref else "导入天球模型…",pick_model,"import"))
    else:
        body.addWidget(ui._note("尚未采用底图。"))
    _add(body, ui._button(h, "查看全景底图", lambda:h.go(1), "pano"))

    body = _section(h, column, "align", "星点对齐")
    align = photo.get("alignment", {}) if photo else {}
    if photo:
        _body_info(body, "当前照片", Path(photo["path"]).name)
        status = "已定位" if align else "定位失败" if photo.get("problem") else "待定位"
        color = ui.GREEN if align else ui.RED if photo.get("problem") else ui.AMBER
        _body_info(body, "定位", status, color)
        if align:
            if align.get("method") == "icrs":
                model = "解算模型" if (h.doc["base"].get("astrometry") or {}).get("solver_settings") else "导入模型"
                method = model + (" · 手工补点" if align.get("manual") else " · 自动核对")
            elif align.get("method") == "sphere":
                method = "手工球面" if align.get("manual") else "自动球面"
            else:
                method = "手工平面" if align.get("manual") else "组内参考图" if align.get("anchor_id") else "相对星点"
            legacy=align.get("camera",{}).get("kind")=="legacy_icrs"
            _body_info(body, "定位方式", "1.3.1 · ICRS" if legacy else method)
            label = "拟合 P95" if method=="手工平面" else "两段 P95 较大值" if align.get("anchor_id") else "留出星 P95"
            if legacy:_body_info(body, "往返最大误差", f'{align["roundtrip_max_px"]:.4f} px')
            else:_body_info(body, label, f'{align["p95"]:.2f} px')
        problem = photo.get("detection_error") or photo.get("problem")
        if problem:
            body.addWidget(ui._note(problem, ui.AMBER))
        detected = photo.get("detected")
        if detected:
            if photo["candidates"]:
                pending,kept,rejected = (sum(c["state"]==s for c in photo["candidates"]) for s in range(3))
                detected = f"待确认 {pending}  ·  保留 {kept}  ·  排除 {rejected}"
            body.addWidget(ui._note(detected))
        if h.candidate < len(photo["candidates"]):
            projection = photo["candidates"][h.candidate].get("projection", {})
            check = projection.get("check", {})
            if projection.get("local_status"):
                body.addWidget(ui._note(projection["local_status"]))
            if check.get("p95") is not None:
                _body_info(body, "局部 P95", f'{check["p95"]:.2f} px · {check["matches"]} 对')
            if check.get("cross_px") is not None:
                _body_info(body, "相对定位偏差", f'{check["cross_px"]:.2f} px')
            if check.get("delta_px") is not None:
                _body_info(body, "与球面解偏差", f'{check["delta_px"]:.1f} px')
            warning = projection.get("sky_warning") or projection.get("warning")
            if warning:
                body.addWidget(ui._note(warning, ui.AMBER))

    inputs = selected(doc, "meteor")
    _add(body, ui._button(h, "检测启用片", lambda:h.submit("detect",force=bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)), "search"), inputs)
    if photo and photo.get("enabled"):
        region=photo.get("calibration_sky_region")
        _add(body,ui._button(h,"重画原片天空范围" if region else "圈定原片天空范围",h.draw_sky_region,"polygon"),not h.task)
        if region:_add(body,ui._button(h,"清除原片天空范围",lambda:h.sky_region(None),"undo"),not h.task)
    _add(body, ui._button(h, "自动球面定位", lambda:_automatic_sphere(h), "spark"), base and inputs)
    relative = _add(body, ui._button(h, "相对星点定位", lambda:h.submit("align")), base and inputs)
    relative.setToolTip("仅适合同星场、近似平面的局部对齐，请核对选区和落点。")
    _add(body, ui._button(h, "返回双画布" if h.view[3] == 4 else "手工配对星点…",
                          lambda:h.mode(1 if h.view[3] == 4 else 4), "target"),
         base and photo and photo["enabled"])
    if h.view[3] == 4 and photo:
        n = len(photo.get("pairs", ()))
        body.addWidget(ui._note("先点左侧原片，再点右侧底图的同一颗星。至少标记 8 对分散星点。"))
        _body_info(body, "已选同名星", f"{n} 对")
        body.addWidget(ui._note(("吸附已开" if h.snap_pairs else "吸附已关")+" · S 切换，Alt 临时关闭，Ctrl 拖动画面"))
        _add(body, ui._button(h, "预览手工平面映射", lambda:h.submit("manual_relative",uid=photo["id"])),
             base and photo["enabled"] and n>=8)
        if base and base["origin"] == "external" and not base.get("astrometry") and not any(
            row.get("alignment", {}).get("method") == "sphere" for row in inputs
        ):
            body.addWidget(ui._note("外部底图需先有一次成功的自动球面定位。", ui.AMBER))
        _add(body, ui._button(h, "撤回上一对", h.remove_pair, "undo"), n or h.pair_start)
        _add(body, ui._button(h, "清空补点", lambda:h.remove_pair(True)), n or h.pair_start)
        _add(body, ui._button(h, "应用手工定位", lambda:h.submit("manual_sphere", uid=photo["id"]),
                              "check", "#171819", ui.ACCENT_BUTTON), base and photo["enabled"] and n >= 8)

    kept = [row for row in inputs if any(c["state"] == 1 for c in row["candidates"])]
    if not kept:
        return
    body = _section(h, column, "merge", "合成流星层")
    methods = {row.get("alignment", {}).get("method", "relative") for row in kept if row.get("alignment")}
    message = ""
    if not base or any(not row.get("alignment") for row in kept):
        message = "请定位所有保留选区的原片。"
    elif len(methods) > 1:
        message = "请统一保留原片的星点定位方式。"
    elif not (sky and sky["confirmed"]):
        message = "请在遮罩面板复核并确认天空遮罩。"
    if message:
        body.addWidget(ui._note(message, ui.AMBER))
    _add(body, ui._button(h, "合并保留选区", lambda:h.submit("merge"), "stack"),
         not message)
    if doc["merge"] and "visible_pixels" in doc["merge"]:
        _body_info(body, "有效流星像素", f'{doc["merge"]["visible_pixels"]:,} px')


def _right(h, entries, counts):
    panel, layout = ui._container()
    entries_tabs = (("选区", "polygon"), ("遮罩", "horizon"), ("对齐", "spark"))
    layout.addWidget(inspector_tabs(h, entries_tabs, h.panel, lambda i: _select_tab(h, i)))
    scroll = ui._scroll_area()
    contents, column = ui._container()
    ui._background(contents, ui.SIDEBAR)
    detail = None
    if h.panel == 1:
        _mask(h, column)
    elif h.panel == 2:
        _alignment(h, column)
    else:
        detail = _selection(h, column, _current_entry(h, entries))
    column.addStretch(1)
    scroll.setWidget(contents)
    layout.addWidget(scroll, 1)
    QTimer.singleShot(0, ui._scroll_memory(h, ("right", 3, h.panel), scroll.verticalScrollBar(), lambda:None))
    footer, row = ui._container(False, (16, 12, 16, 12))
    style_footer(footer)
    if counts[0]:
        button = ui._button(h, f"检查下一条待定 （{counts[0]}） ›", lambda:next_pending(h), height=32)
    else:
        button = ui._button(h, "检查与导出", lambda:h.go(4), "rocket", "#171819", ui.ACCENT_BUTTON, 32)
    row.addWidget(button, 1)
    layout.addWidget(footer)
    panel.setEnabled(not h.task)
    if detail is not None:
        panel.resizeEvent = lambda event:detail.setFixedHeight(max(64, min(128, round(event.size().height() * .135))))
    return panel


def _layers(h, layers, group=None, solo=False):
    if _manual_draft(h):
        return
    flags = h.meteor_layers
    if group is None:
        flags[:] = [True] * 3
    elif solo:
        is_solo = all(flags[i] == (i == group) for i, available in layers.items() if available)
        flags[:] = [is_solo or i == group for i in range(3)]
    else:
        flags[group] = not flags[group]
    if h.doc["ha"] and h.doc["merge"] and flags[0] and flags[2] and not flags[1]:
        # The rendered composite includes Hα. Do not label it as a raw-base composite.
        if group == 1:
            flags[2] = False
            h.notice("流星定位基于 Hα 合成图，已同时隐藏流星层")
        else:
            flags[1] = True
            h.notice("流星定位基于 Hα 合成图，已同时显示 Hα")
    if h.view[3] != 2:
        h.mode(2)
    else:
        h.refresh()


def _layer_row(h, group, title, description, image, groups):
    shown = h.meteor_layers[group]
    enabled = groups[group]
    solo = shown and all(other == group or not h.meteor_layers[other] for other, available in groups.items() if available)
    panel, row = ui._container(False, (15, 2, 9, 2), 3)
    ui._background(panel, "#302d2d" if solo else ui.SIDEBAR, "#292a2c")
    tile = ui._button(h, "", lambda:_layers(h, groups, group, True), style=ui.PLAIN, height=42,
                      tooltip="单独预览" + title)
    content = ui.QHBoxLayout(tile)
    content.setContentsMargins(0, 0, 0, 0)
    content.setSpacing(11)
    thumbnail = ui.QLabel()
    thumbnail.setFixedSize(72, 42)
    preview = QPixmap(image) if image else QPixmap()
    if preview.isNull():
        thumbnail.setStyleSheet("background:#191a1d; border:1px solid #36383e;")
        thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        from theme import set_label_icon
        set_label_icon(thumbnail,h.icon("meteor" if group == 2 else "pano", 20, ui.MUTED),20)
    else:
        thumbnail.setToolTip(title)
    content.addWidget(thumbnail)
    text, column = ui._container(gap=4)
    column.addWidget(ui._label(title, ui.TEXT if shown else "#878a90", 13))
    subtitle = ui._label(description, ui.MUTED if shown else "#878a90", 12 if h.height()>=950 else 11)
    column.addWidget(subtitle)
    tile.setToolTip("单独预览" + title + " · " + description)

    def fit(height):
        size = min(42, height - 4)
        tile.setFixedHeight(size)
        subtitle.setVisible(size >= 42)
        if thumbnail.height() == size and thumbnail.property("ready"):
            return
        thumbnail.setFixedHeight(size)
        if not preview.isNull():
            pm = preview.scaled(72, size, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                Qt.TransformationMode.SmoothTransformation)
            thumbnail.setPixmap(pm.copy((pm.width()-72)//2, (pm.height()-size)//2, 72, size))
        thumbnail.setProperty("ready", True)
    panel.fit_layer = fit
    fit(40)
    content.addWidget(text, 1)
    for child in (thumbnail, text):
        child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    row.addWidget(tile, 1)
    eye = ui._tool(h, "eye" if shown else "blind", ("隐藏" if shown else "显示") + title,
                   lambda:_layers(h, groups, group))
    tile.setEnabled(enabled)
    eye.setEnabled(enabled)
    row.addWidget(eye)
    return panel


def _left(h, counts, timeline):
    panel, layout = ui._container()
    scroll = ui._scroll_area()
    contents, column = ui._container()
    ui._background(contents, ui.SIDEBAR)
    total = sum(counts)
    reviewed = total - counts[0]
    column.addWidget(ui._bar("审阅进度", f"{reviewed} / {total}"))
    stats, body = ui._body(14, 16, 16, 16) if h.height() > 875 else ui._body(11, 15, 14, 15)
    track, row = ui._container(False)
    track.setFixedHeight(4)
    ui._background(track, "#131517")
    if reviewed:
        fill, _ = ui._container()
        ui._background(fill, "#66c1a3")
        row.addWidget(fill, reviewed)
        row.addStretch(counts[0])
    body.addWidget(track)
    filters, row = ui._container(False)
    for i, state in enumerate((1, 0, 2)):
        if i:
            row.addStretch()
        row.addWidget(ui._filter_button(timeline, state, counts[state], h.filter == state))
    body.addWidget(filters)
    current = h.current
    _body_info(body, "当前照片", Path(current["path"]).name if current else "—")
    if current and current.get("alignment"):
        body.addWidget(ui._info("对齐状态", ui._state(h, "已定位", icon="ok")))
    else:
        status = "定位失败" if current and current.get("problem") else "待定位" if current else "—"
        _body_info(body, "对齐状态", status, ui.AMBER if current else ui.MUTED)
    column.addWidget(stats)
    doc = h.doc
    base, ha, merge = doc["base"], doc["ha"], doc["merge"]
    groups = {2:bool(merge), 0:bool(base)}
    if ha:
        groups = {2:bool(merge), 1:True, 0:bool(base)}
    column.addWidget(ui._bar("合成图层", ui._tool(h, "stack", "显示所有图层", lambda:_layers(h, groups), width=19)))
    rows = {
        0: ("全景底图", "外部全景 TIFF" if base and base["origin"] == "external" else
            f"工程拼接 · {len(selected(doc, 'pano'))} 张" if base else "尚未采用", base and base.get("thumb")),
        1: ("Hα 叠加", f"{len(ha.get('info', {}))} 张 · 强度 {doc['strength']}%" if ha else "", ha and ha.get("thumb")),
        2: ("流星层", f"{counts[1]} 条已保留", None),
    }
    layers = [_layer_row(h, index, *rows[index], groups) for index in groups]
    for layer in layers:
        column.addWidget(layer)
    column.addStretch(1)
    scroll.setWidget(contents)
    layout.addWidget(scroll)
    panel.setEnabled(not h.task)
    QTimer.singleShot(0, ui._scroll_memory(h, ("left", 3), scroll.verticalScrollBar(), lambda:None))

    def resize(event):
        height = max(40, min(78, round(h.workspace_height * .165) - 45))
        for layer in layers:
            layer.setFixedHeight(height)
            layer.fit_layer(height)

    panel.resizeEvent = resize
    return panel


def build(h):
    """Build the three meteor panels for an empty or populated ProcessingWindow."""
    entries = _entries(h)
    counts = tuple(sum(entry.state == state for entry in entries) for state in range(3))
    timeline = _Timeline(h, entries)
    tray = ui._bottom_panel(timeline)
    h._meteor_last_selection = timeline._meteor_last_selection
    h._meteor_last_strip = timeline._meteor_last_strip
    tray.setEnabled(not h.task)
    return _left(h, counts, timeline), _right(h, entries, counts), tray
