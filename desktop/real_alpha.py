"""Hα panels for the real processing workbench, using the V2.1 Qt controls."""

from localization import tr
from functools import partial
from pathlib import Path

from PyQt6 import sip
from PyQt6.QtCore import QPointF, QRectF, QSignalBlocker, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QFrame, QWidget
from controls import CheckBox, ComboBox

from alpha import (
    ACCENT, DIALS, EXPAND, GREEN, IGNORE, INK, MUTED, PANEL,
    _AssetRow, _Assets, _Console, _FusionSwitch, _Graph, _Inspector,
    _Panel, _button, _column, _header, _icon, _label, _row, _scroll,
)
from processing import changed
from ha_registration import adopted_current
from ha_live import (
    adopt, failures, identity_size, canvas_paths, clear_mask, layer_info, mask_path, pause, pick_mask, preview_data,
    register, reset, schedule, set_identity, set_project_mask, signal_path,
)


def _filename(photo):
    return Path(photo["path"]).name if photo else "未选择 Hα 照片"


def _caption(text, color=INK, size=12):
    caption = _label(text, color, size)
    caption.setTextFormat(Qt.TextFormat.PlainText)
    caption.setSizePolicy(IGNORE, caption.sizePolicy().verticalPolicy())
    caption.setToolTip(text)
    return caption


class _GraphState:
    """Adapt processing records to the shared drawing and dial components."""

    def __init__(self, host):
        self.host = host
        self.rows = host.rows
        self.index = min(host.indices[2], len(self.rows) - 1) if self.rows else 0
        self.photo = self.rows[self.index] if self.rows else None
        self.positions = host.positions
        self.icon = host.icon
        self.sel = (0, self.index)
        self.pixmaps = {}
        self.activeNode = host.ha_layer or (str(self.index) if self.photo else "blend")
        self.sync()

    @property
    def doc(self):
        return self.host.doc

    @property
    def can_register(self):
        return bool(self.doc["base"] and self.doc.get("fusion", True) and self.enabled_count)

    @property
    def enabled_count(self):
        return sum(photo["enabled"] for photo in self.rows)

    def info(self, photo):
        return layer_info(self.host, photo)

    def status(self, photo):
        if photo is None:
            return "等待导入", MUTED
        if not photo["enabled"]:
            return "未参与", MUTED
        job=getattr(getattr(self.host,"_ha_live",None),"job",None)
        if getattr(job,"registration",False) and not job.cancelled and not self.info(photo):
            return "配准中", "#efb96b"
        if photo["id"] in failures(self.host):
            return "配准失败", "#efb96b"
        if photo.get("ha_mode") == "identity":
            base = self.doc["base"]
            if base and identity_size(photo, base):
                return "已配准片", GREEN
            return "尺寸待核对", "#efb96b"
        if self.info(photo):
            return "已对齐", GREEN
        return "待配准", "#efb96b"

    def sync(self):
        doc = self.doc
        self.external = (doc["base"] or {}).get("origin") == "external"
        self.data = dict(
            total=(0, len(self.rows)),
            haReady=[bool(self.info(photo)) for photo in self.rows],
            haHidden={str(i): not photo["enabled"] for i, photo in enumerate(self.rows)},
            bg={str(i): photo["separation"] for i, photo in enumerate(self.rows)},
            extract=doc.get("extract", True), overlap=doc["overlap"] == "mean",
            fusion=doc.get("fusion", True) and bool(self.enabled_count and
                                                   (preview_data(self.host) or doc["ha"])),
            haSky=bool(doc["base"] and self.host.ha_base_visible), strength=doc["strength"], protect=doc["protect"],
            panoUsed={"source": self.external},
        )

    def thumb(self, group, index, width, height, kind):
        record = self.rows[index] if group else self.doc["ha" if kind == "haResult" else "base"]
        path = (record or {}).get("thumb")
        if not group and record and not path:
            path=record.get("path")
        if kind == "haSlice":
            path = signal_path(self.host, index) or path
        if kind == "haResult" and (preview := preview_data(self.host)):
            path = preview["path"]
        if not path:
            if group and record:
                from thumbnails import Deferred
                return Deferred(record)
            return QPixmap()
        if path not in self.pixmaps:
            if Path(path).suffix.lower() in (".tif",".tiff"):
                from tiles import bounded_thumbnail
                try:
                    self.pixmaps[path]=QPixmap.fromImage(bounded_thumbnail(Path(path),(width,height)))
                except (ValueError,OSError,RuntimeError):
                    self.pixmaps[path]=QPixmap(str((record or {}).get("thumb") or ""))
            else:
                self.pixmaps[path] = QPixmap(str(path))
        return self.pixmaps[path]

    def select(self, index):
        self.host.meta = False
        self.host.choose(index)
        self.host.ha_layer = str(index)
        self.host.showArea = True

    def select_signal(self, index):
        self.select(index)
        self.select_layer(str(index))

    def select_layer(self, key):
        self.host.meta = False
        self.host.ha_layer = key
        if not key.isdecimal():self.host.showArea = False
        mode = 2 if key.isdecimal() else {"base": 1, "mix": 2, "blend": 3}[key]
        self.host.mode(mode)

    def set_enabled(self, photo, enabled):
        self.host.edit(photo, "enabled", enabled, "ha_draft")

    def toggle_base(self):
        self.host.ha_base_visible = not self.host.ha_base_visible
        self.host.refresh()

    def enable_all(self):
        host = self.host
        if not host.ha_base_visible:
            self.toggle_base()
        if self.enabled_count == len(self.rows) or host.task:
            return
        host.checkpoint()
        for photo in self.rows:
            photo["enabled"] = True
        changed(self.doc, "ha_draft")
        host.status = "已启用全部 Hα 照片"
        host.refresh()

    def edit(self, key, value):
        self.host.edit(self.doc, key, value, "ha_draft")


class _RealAssetRow(_AssetRow):
    def __init__(self, state, index=None):
        QFrame.__init__(self)
        host = state.host
        base = index is None
        photo = state.doc["base"] if base else state.rows[index]
        active = host.view[2] == 1 if base else host.view[2] != 1 and index == state.index
        muted = not host.ha_base_visible if base else not photo["enabled"]
        name = "全景底图" if base else _filename(photo)
        self.setObjectName("haAsset")
        self.setStyleSheet(
            f"QFrame#haAsset{{background:{'#393b3f' if active else PANEL};"
            f"border-left:2px solid {ACCENT if active else 'transparent'};"
            "border-bottom:1px solid #1d1e20;}"
            f"QFrame#haAsset:hover{{background:{'#393b3f' if active else '#292a2d'};}}"
        )
        layout = _row(self, (13, 0, 9, 0), 9)
        action = partial(state.select_layer, "base") if base else partial(state.select, index)
        jump = _button(host, "", action, tooltip=name)
        jump.setAccessibleName(f"查看 {name}")
        jump.setMinimumHeight(0)
        jump.setMaximumHeight(16777215)
        jump.setSizePolicy(EXPAND, EXPAND)
        jump.setStyleSheet(
            "QPushButton{background:transparent;border:0;padding:0;}"
            "QPushButton:focus{border:1px solid #6b6d72;}"
        )
        jump.setEnabled(bool(photo))
        details = _row(jump, gap=11)
        self.picture = _label()
        self.picture.setScaledContents(True)
        self.picture.setStyleSheet("background:#18191c;border:1px solid #303236;border-radius:2px;")
        pixmap = state.thumb(0, 0, 144, 86, "layer") if base else state.thumb(1, index, 144, 86, "input")
        from thumbnails import bind
        bind(self.picture, pixmap)
        details.addWidget(self.picture, 0, Qt.AlignmentFlag.AlignVCenter)
        caption = _column(gap=2)
        caption.addStretch()
        caption.addWidget(_caption(name, MUTED if muted else "#ebedf0", 13))
        if base:
            detail = (
                "尚未采用底图" if not photo else
                "外部全景 TIFF" if state.external else
                f"工程拼接 · {sum(item['role'] == 'pano' and item['enabled'] for item in state.doc['photos'])} 张"
            )
            color = MUTED
            self.detail = _caption(detail, color, 11)
        else:
            self.detail = _caption("", size=11)
            self.sync_status(state, photo)
        caption.addWidget(self.detail)
        caption.addStretch()
        details.addLayout(caption, 1)
        layout.addWidget(jump, 1)
        eye = _icon(
            host, "blind" if muted else "eye",
            ("显示底图" if muted else "隐藏底图") if base else ("启用 " if muted else "停用 ") + name,
            state.toggle_base if base else partial(state.set_enabled, photo, muted), width=25,
        )
        eye.setEnabled(bool(photo))
        layout.addWidget(eye)

    def sync_status(self, state, photo):
        detail, color = state.status(photo)
        info = state.info(photo)
        coverage = f"　覆盖 {info['ratio']:.1%}" if "ratio" in info else ""
        self.detail.setTextFormat(Qt.TextFormat.RichText)
        from theme import theme_color
        muted=theme_color(MUTED).name()
        self.detail.setText(tr(f'{detail}<span style="color:{muted}">{coverage}</span>'))
        self.detail.setToolTip(tr(failures(state.host).get(photo['id'],detail + coverage)))
        self.detail.setStyleSheet(f"background:transparent;color:{color};font-size:11px;")


class _RealAssets(_Assets):
    def __init__(self, state):
        _Panel.__init__(self)
        host = state.host
        self.setSizePolicy(EXPAND, EXPAND)
        self.setObjectName("haAssets")
        title, bar = _header("Hα 素材", 40)
        bar.addWidget(_label(f"{state.enabled_count} / {len(state.rows)} 参与", MUTED, 11))
        enable_all = _icon(host, "stack", "启用全部 Hα 照片", state.enable_all, width=20)
        enable_all.setEnabled(state.enabled_count < len(state.rows) or not host.ha_base_visible)
        bar.addWidget(enable_all)
        root = _column(self)
        root.addWidget(title)
        body = QWidget()
        rows = _column(body)
        self.entries = [_RealAssetRow(state, i) for i in range(len(state.rows))]
        self.selected = self.entries[state.index] if self.entries else None
        for entry in self.entries:
            rows.addWidget(entry)
        import_row = QWidget()
        padding = _row(import_row, (14, 9, 14, 9))
        self.add = _button(host, "导入 Hα 照片", partial(host.pick, "ha"), "plus", height=33)
        self.add.setStyleSheet(
            "QPushButton{background:transparent;border:1px dashed #4b4e55;color:#b5b9c0;border-radius:3px;}"
            "QPushButton:hover{background:#303236;color:#e5e7eb;}"
        )
        padding.addWidget(self.add)
        rows.addWidget(import_row)
        rows.addStretch()
        self.scroll = _scroll(body, name="haAssetScroll")
        root.addWidget(self.scroll, 1)
        divider = QFrame()
        divider.setFixedHeight(2)
        divider.setStyleSheet("background:#101113;")
        root.addWidget(divider)
        self.base = _RealAssetRow(state)
        root.addWidget(self.base)

    def sync_status(self, state):
        for entry, photo in zip(self.entries, state.rows):
            entry.sync_status(state, photo)


class _RealGraph(_Graph):
    def add(self, key, text, width, x, y, group=0, index=0, kind=""):
        super().add(key, text, width, x, y, group, index, kind)
        node = self.nodes[key]
        state = self.host
        host = state.host
        if key.isdecimal():
            node.setToolTip(f"{_filename(state.rows[index])} · 拖动排列")
            node.clicked.connect(partial(state.select, index))
        else:
            node.clicked.connect(partial(state.select_layer, key))
            if key == "base" and not state.doc["base"]:
                node.setText(tr("全景底图"))

class _RealInspector(_Inspector):
    def __init__(self, state):
        _Panel.__init__(self)
        self.state = state
        self.host = host = state.host
        self.setSizePolicy(EXPAND, EXPAND)
        root = _column(self)
        self.heading, title = _header("图层节点", 39, icon=host.icon("nodes", 16, "#f79382"))
        title.addWidget(_icon(host, "reset", "整理节点", self.reset, width=20))
        root.addWidget(self.heading)
        self.graph = _RealGraph(state)
        self.scroll = _scroll(self.graph, name="haNodeScroll", background="#1b1c20")
        root.addWidget(self.scroll, 1)
        self.restore_scroll = getattr(host, "_ha_graph_scroll", 0)
        scroll_bar = self.scroll.verticalScrollBar()
        scroll_bar.valueChanged.connect(self.remember_scroll)
        scroll_bar.rangeChanged.connect(self.restore_graph_scroll)

        node = state.activeNode
        photo = state.photo
        info = QWidget()
        pane = _column(info)
        heading = _filename(photo) if node.isdecimal() else {
            "base": "全景底图", "mix": "重叠区域", "blend": "星云融合",
        }[node]
        self.info_header, bar = _header(heading, 32)
        self.info_header.setStyleSheet("QFrame{background:#262729;border-top:1px solid #101113;border-bottom:1px solid #17181a;}")
        heading_label = bar.itemAt(0).widget()
        heading_label.setTextFormat(Qt.TextFormat.PlainText)
        heading_label.setSizePolicy(IGNORE, heading_label.sizePolicy().verticalPolicy())
        heading_label.setToolTip(heading)
        bar.setStretch(0, 1)
        bar.setStretch(1, 0)
        if node.isdecimal():
            bar.addWidget(_label("当前片", MUTED, 11))
        pane.addWidget(self.info_header)
        self.fields = _column(margins=(14, 8, 14, 13), gap=7)
        pane.addLayout(self.fields)
        self.detail_rows = []
        self.status_value = self.parameter = self.count = None
        if node.isdecimal() and photo:
            self.status_value = self.add_detail("当前照片", "")
            self.parameter = self.add_detail("背景分离", "")
            command = _row(gap=8)
            active = photo["enabled"]
            command.addWidget(_button(host, "停用当前片" if active else "启用当前片",
                                      partial(state.set_enabled, photo, not active),
                                      "eye" if active else "blind"), 1)
            command.addWidget(_button(host, "查看星云信号", partial(state.select_signal, state.index)), 1)
            self.fields.addLayout(command)
        elif node == "base":
            self.add_detail("来源", "外部全景 TIFF" if state.external else
                            "工程拼接" if state.doc["base"] else "尚未采用底图")
            self.fields.addWidget(_button(host, "查看原底图", partial(host.mode, 1)))
        elif node == "mix":
            mean = state.doc["overlap"] == "mean"
            self.add_detail("重叠方式", "取平均信号" if mean else "取最强信号")
            self.fields.addWidget(_button(host, "切换为" + ("取最强信号" if mean else "取平均信号"),
                                          partial(state.edit, "overlap", "max" if mean else "mean")))
        else:
            self.count = self.add_detail("参与叠加", "")
            self.parameter = self.add_detail("星云强度", "")
            self.fields.addWidget(_button(host, "查看合成效果", partial(host.mode, 3)))
        info.setStyleSheet(f"background:{PANEL};")
        root.addWidget(info)

        footer = QFrame()
        footer.setStyleSheet(f"QFrame{{background:{PANEL};border-top:1px solid #101113;}}")
        self.footer_box = _row(footer, (16, 10, 16, 12))
        self.advance = _button(host, "", self.adopt, height=33)
        self.advance.setObjectName("haAdvance")
        self.footer_box.addWidget(self.advance)
        self.skip = _icon(host, "arrow", "跳过 Hα 并前往流星合成", host.skip)
        self.footer_box.addWidget(self.skip)
        root.addWidget(footer)
        self.sync()

    def sync(self):
        state = self.state
        doc = state.doc
        photo = state.photo
        if self.status_value:
            self.status_value.setText(tr(state.status(photo)[0]))
        if self.parameter:
            if state.activeNode == "blend":
                self.parameter.setText(tr(f"{doc['strength']}%"))
            else:
                self.parameter.setText(tr(f"{photo['separation']}%" if state.data["extract"] else "原始信号"))
        if self.count:
            self.count.setText(tr(f"{sum(state.data['haReady'])} 张"))
        from thumbnails import bind
        for index in range(len(state.rows)):
            node=self.graph.nodes[str(index)]
            node.setToolTip(tr(failures(self.host).get(state.rows[index]["id"],f"{_filename(state.rows[index])} · 拖动排列")))
            bind(node, state.thumb(1, index, 328, 180, "haSlice"))
        self.graph.nodes["blend"].pixmap = state.thumb(0, 0, 328, 180, "haResult")
        self.graph.layout_nodes()
        pending = preview_data(self.host)
        needs_adoption = state.can_register and (pending or not adopted_current(doc))
        skip = bool(not state.enabled_count or not doc.get("fusion", True))
        text = ("采用 Hα 融合" if needs_adoption else "跳过 Hα，前往流星合成" if skip
                else "前往流星合成")
        restoring=skip and bool(doc.get("ha"))
        if restoring:text="恢复原底图…"
        failed={} if skip else failures(self.host)
        blocked=bool(failed and len(failed)>=state.enabled_count)
        if failed:
            text = "配准失败，请核对" if blocked else "核对失败片并采用…"
        self.advance.setText(tr(text))
        tip = "按底图尺寸计算并采用当前 Hα 草稿" if needs_adoption else text
        self.advance.setToolTip(tip if doc["base"] or skip else "请先采用全景底图")
        self.advance.setEnabled(not blocked and (bool(doc["base"]) or skip))
        self.advance.setIcon(self.host.icon("spark" if needs_adoption else "arrow", 15, INK))
        self.advance.setLayoutDirection(
            Qt.LayoutDirection.LeftToRight if needs_adoption else Qt.LayoutDirection.RightToLeft
        )
        self.skip.setVisible(bool(restoring or (not skip and needs_adoption)))
        if restoring:self.skip.setToolTip(tr("保留已采用的 Hα，直接前往流星合成"))

    def adopt(self):
        adopt(self.host)


class _MeasuredResiduals(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.setSizePolicy(IGNORE, IGNORE)

    def paintEvent(self, event):
        from theme import theme_color
        info = self.state.info(self.state.photo)
        vectors = info.get("residuals") or ()
        error = info.get("p95")
        count = info.get("holdout_stars")
        identity = (info.get("model") or {}).get("kind") == "identity"
        width, height = self.width(), self.height()
        size = min(height - 6, width * .57, 140)
        if size <= 0:
            return
        ruler = 20
        gap = max(6, min(18, width * .06))
        start = max(3, (width - size - gap - 64) / 2)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.save()
        painter.translate(start, (height - size) / 2)
        painter.scale(size / 140, size / 140)
        painter.setClipRect(QRectF(0, 0, 140, 140))
        center = QPointF(70, 70)
        painter.setPen(QPen(theme_color("#42454b","border"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for radius in (20, 40, 60):
            painter.drawEllipse(center, radius, radius)
        painter.drawLine(QPointF(0, 70), QPointF(140, 70))
        painter.drawLine(QPointF(70, 0), QPointF(70, 140))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme_color(QColor(255, 225, 212, 186)))
        for dx, dy in vectors:
            if abs(dx) <= 3 and abs(dy) <= 3:
                painter.drawEllipse(QPointF(70 + dx * ruler, 70 + dy * ruler), .94, .94)
        if error is not None:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(theme_color("#ff816f"), 1, Qt.PenStyle.DashLine))
            painter.drawEllipse(center, error * ruler, error * ruler)
        painter.restore()

        rows = (
            (-24, "P95", MUTED, 11),
            (-3, f"{error:.2f}" if error is not None else "—", "#ff9985", 17),
            (22, f"{count} 颗" if count is not None else "已配准片" if identity else "待配准", MUTED, 11),
        )
        x = start + size + gap
        for offset, text, color, pixels in rows:
            font = QFont(self.font())
            font.setPixelSize(pixels)
            painter.setFont(font)
            painter.setPen(theme_color(color))
            painter.drawText(QRectF(x, height / 2 + offset - 9, width - x, 19),
                             Qt.AlignmentFlag.AlignVCenter, tr(text))
            if pixels == 17 and error is not None:
                left = x + painter.fontMetrics().horizontalAdvance(text) + 3
                font.setPixelSize(11)
                painter.setFont(font)
                painter.drawText(QPointF(left, height / 2 + 3), "px")


class _RealConsole(_Console):
    def __init__(self, state, inspector, assets):
        _Panel.__init__(self)
        self.state = self.host = state
        self.inspector = inspector
        self.assets = assets
        self.setObjectName("haConsole")
        self.setSizePolicy(EXPAND, EXPAND)
        self.headers = []
        self.contents = []
        self.dials = {}
        root = _row(self)
        host = state.host
        doc = state.doc
        photo = state.photo
        pairs = host.tool == "pairs"

        registration, _, body = self.section("配准与核验")
        narrow = host.width() <= 1000
        slim = host.width() <= 1160
        root.addWidget(registration, 218 if narrow else 22 if slim else 20)
        status = _row(gap=5)
        status.addWidget(_caption(_filename(photo)), 1)
        self.registration_status = _label()
        self.registered = _label()
        self.registered.setPixmap(host.icon("ok", 13, GREEN).pixmap(13, 13))
        status.addWidget(self.registered)
        status.addWidget(self.registration_status)
        body.addStretch()
        body.addLayout(status)
        body.addStretch()
        include = CheckBox("参与合成叠加")
        include.setChecked(bool(photo and photo["enabled"]))
        include.setEnabled(bool(photo))
        if photo:
            include.toggled.connect(partial(state.set_enabled, photo))
        body.addWidget(include)
        body.addStretch()
        pairing = _row(gap=8)
        self.register = _button(host, "", host.ha_register)
        pairing.addWidget(self.register, 1)
        manual = _button(host, "退出手工配对" if pairs else "手工配对星点…",
                         partial(host.mode, 0 if pairs else 4))
        if not pairs:
            manual.setToolTip(tr("手工配对星点…"))
            manual.setAccessibleName(manual.toolTip())
        identity = bool(photo and photo.get("ha_mode") == "identity")
        manual.setEnabled(bool(photo and doc["base"] and not identity))
        if photo:
            def options():
                host.popup([(tr("改为重新配准" if identity else "标为已配准"), partial(set_identity, host))])
            extra = _icon(host, "down", "配准选项", options, width=18)
            extra.setEnabled(bool(doc["base"]))
            pairing.addWidget(extra)
        pairing.addWidget(manual, 1)
        body.addLayout(pairing)
        body.addStretch()
        if pairs and photo:
            tools = _row(gap=8)
            amount = len(photo.get("pairs", ()))
            counter=_label(f"{amount} / 8 对", GREEN if amount >= 8 else MUTED)
            counter.setToolTip(("吸附已开" if host.snap_pairs else "吸附已关")+" · S 切换，Alt 临时关闭，Ctrl 拖动")
            tools.addWidget(counter)
            undo = _button(host, "撤回", host.remove_pair)
            undo.setEnabled(bool(amount or host.pair_start is not None))
            tools.addWidget(undo, 1)
            clear = _button(host, "清空", partial(host.remove_pair, True))
            clear.setEnabled(undo.isEnabled())
            tools.addWidget(clear, 1)
            body.addLayout(tools)

        self.fusion, head, content = self.section("Hα 星云融合", scroll=False)
        root.addWidget(self.fusion, 385 if narrow else 37 if slim else 38)
        toggle = _FusionSwitch(doc.get("fusion", True))
        toggle.toggled.connect(partial(state.edit, "fusion"))
        head.insertWidget(0, toggle)
        self.overlap_label = _label("重叠区域", "#bdc0c5")
        head.addWidget(self.overlap_label)
        self.overlap = ComboBox()
        self.overlap.setAccessibleName("重叠区域")
        self.overlap.addItems(["取最强信号", "取平均信号"])
        self.overlap.setCurrentIndex(int(doc["overlap"] == "mean"))
        self.overlap.setFixedSize(116, 24)
        self.overlap.activated.connect(lambda index: state.edit("overlap", ("max", "mean")[index]))
        head.addWidget(self.overlap)
        self.extract = CheckBox("提取星云信号")
        self.extract.setChecked(doc.get("extract", True))
        self.extract.toggled.connect(partial(state.edit, "extract"))
        head.addWidget(self.extract)
        dials = _row(gap=7)
        for key, label, scope, default, color in DIALS:
            dial_widget = self.make_dial(key, label, scope, default, color)
            dial_widget.setEnabled(doc.get("fusion", True) and
                                   (key != "separate" or bool(photo and doc.get("extract", True))))
            dials.addWidget(dial_widget, 1)
        content.addLayout(dials, 1)
        content.setContentsMargins(28, 6, 28, 10)

        area, _, scope = self.section("范围与遮罩")
        root.addWidget(area, 248 if narrow else 24)
        engine = _row(gap=5)
        sky = CheckBox("使用工程天空遮罩")
        sky.setChecked(doc["use_sky"])
        sky.setEnabled(bool((doc["sky"] or {}).get("confirmed")))
        sky.toggled.connect(partial(set_project_mask, host))
        engine.addWidget(sky)
        engine.addStretch()
        eye = _icon(host, "eye", "查看遮罩", host.ha_mask)
        eye.setCheckable(True)
        eye.setChecked(bool(host.mask))
        eye.setEnabled(bool(mask_path(host)))
        engine.addWidget(eye)
        custom = doc.get("ha_mask")
        if custom:
            clear_custom = _icon(host, "reset", "移除 Hα 遮罩", partial(clear_mask, host))
            engine.addWidget(clear_custom)
        scope.addStretch()
        scope.addLayout(engine)
        scope.addStretch()
        region = _row(gap=8)
        region_text = ("取消框选" if host.tool == "region" else
                       "清除合成范围" if doc.get("region") else "框选合成范围")
        toggle_region = _button(host, region_text, self.toggle_region)
        toggle_region.setEnabled(bool(doc["base"]))
        region.addWidget(toggle_region, 1)
        mask = _button(host, "替换遮罩 TIFF…" if custom else "选取遮罩 TIFF…", partial(pick_mask, host),
                       tooltip=Path(custom["path"]).name if custom else "独立 Hα 遮罩")
        mask.setEnabled(bool(doc["base"]))
        region.addWidget(mask, 1)
        scope.addLayout(region)
        scope.addStretch()
        sample = _row(gap=8)
        self.sample = _button(host, "完成选点" if host.tool == "sample" else "选择空天样本",
                              partial(host.ha_tool, "sample"))
        sample.addWidget(self.sample, 1)
        amount = len(photo.get("samples", ())) if photo else 0
        clear = _button(host, f"清除 {amount} 处样本" if amount else "自动估计底色", self.clear_samples)
        clear.setEnabled(bool(amount))
        clear.setStyleSheet(
            "QPushButton{background:transparent;border:0;color:#d4d7db;}"
            "QPushButton:hover{background:#393b40;}"
            "QPushButton:disabled{background:transparent;color:#66686d;}"
        )
        sample.addWidget(clear, 1)
        scope.addLayout(sample)
        scope.addStretch()

        residuals, bar, chart = self.section("星点残差", separator=False, scroll=False)
        root.addWidget(residuals, 193 if narrow else 17 if slim else 18)
        bar.addWidget(_label("±3 px", MUTED, 11))
        chart.setContentsMargins(0, 0, 0, 0)
        self.residuals = _MeasuredResiduals(state)
        chart.addWidget(self.residuals, 1)
        self.sync()

    def sync(self):
        state = self.state
        status, color = state.status(state.photo)
        self.registration_status.setText(tr(status))
        self.registration_status.setToolTip(tr(failures(state.host).get((state.photo or {}).get("id"),status)))
        self.registered.setVisible(color == GREEN)
        self.registration_status.setStyleSheet(f"background:transparent;color:{color};")
        amount = len(state.photo.get("pairs", ())) if state.photo else 0
        identity = bool(state.photo and state.photo.get("ha_mode") == "identity")
        valid_pairs = identity or not amount or amount >= 8
        text = "计算预览" if identity else "手工配准" if amount else "重新配准" if state.info(state.photo) else "开始配准"
        errors = failures(state.host)
        if errors:
            text = "重试失败片"
            valid_pairs = True
        self.register.setText(tr(text))
        self.register.setEnabled(bool(state.can_register and state.photo and
                                      (state.photo["enabled"] or errors) and valid_pairs))
        self.register.setToolTip("至少标记八对分散的同名星" if not valid_pairs else self.register.text())
        if errors:
            self.register.setToolTip("\n".join(errors.values()))
        self.sample.setEnabled(bool(state.host.tool == "sample" or
                                    state.info(state.photo) and state.data["extract"]))
        details = state.info(state.photo)
        p95 = details.get("p95")
        label = f"星点残差 P95 {p95:.2f} px" if p95 is not None else "已配准片" if identity else "星点残差，待配准"
        self.residuals.setAccessibleName(label)
        self.residuals.update()

    def set_dial(self, key, value, checkpoint=True):
        state = self.state
        if key == "separate":
            if not state.photo or not state.data["extract"]:
                return
            obj, field = state.photo, "separation"
        else:
            obj, field = state.doc, key
        if obj[field] == value or state.host.task:
            return
        state.host.edit(obj, field, value, "ha_draft", checkpoint=checkpoint, rebuild=False)
        schedule(state.host)
        dial, spin = self.dials[key]
        dial.setValue(value)
        dial.update()
        with QSignalBlocker(spin):
            spin.setValue(value)
        state.sync()
        self.inspector.sync()
        self.assets.sync_status(state)
        self.sync()

    def toggle_region(self):
        state = self.state
        if state.doc.get("region") and state.host.tool != "region":
            state.edit("region", None)
        else:
            state.host.ha_tool("region")

    def clear_samples(self):
        state = self.state
        if state.photo and state.photo.get("samples"):
            state.host.edit(state.photo, "samples", [], "ha_draft")


def build(host):
    """Return the real Hα assets, node inspector and adjustment console."""
    state = _GraphState(host)
    inspector = _RealInspector(state)
    assets = _RealAssets(state)
    console = _RealConsole(state, inspector, assets)
    tray = console
    if host.width() <= 1000:
        # V2.1 keeps four readable sections on a horizontally scrolling dock.
        console.setMinimumWidth(218 + 385 + 248 + 193)
        tray = _scroll(console, name="haConsoleScroll", background="#242528")
        tray.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        tray.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    panels = assets, inspector, tray

    def sync_preview():
        if sip.isdeleted(console):
            host.refresh()
            return
        state.pixmaps.clear()
        state.sync()
        assets.sync_status(state)
        inspector.sync()
        console.sync()
        host.update_images()
        host.sync_status()

    host._ha_sync = sync_preview
    schedule(host)
    if host.task:
        for panel in panels:
            panel.setEnabled(False)
    return panels
