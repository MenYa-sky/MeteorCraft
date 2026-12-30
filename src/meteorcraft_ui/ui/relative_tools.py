"""Dialogs for relative star pairing, same-lens groups, and layer export."""

from meteor_align.i18n import tr
from copy import deepcopy

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as W

from .manual import scene_point, source_point
from .motion import highlight
from .panorama import ImageView
from .theme import TOKENS
from .widgets import label


def _image(pixels):
    height, width = pixels.shape[:2]
    return QtGui.QImage(pixels.data, width, height, pixels.strides[0], QtGui.QImage.Format_RGB888).copy()


def _button_box(layout, accept_label, accepted, rejected):
    buttons = W.QDialogButtonBox()
    apply = buttons.addButton(accept_label, W.QDialogButtonBox.AcceptRole)
    apply.setProperty("role", "primary")
    buttons.addButton(tr("取消"), W.QDialogButtonBox.RejectRole)
    buttons.accepted.connect(accepted)
    buttons.rejected.connect(rejected)
    if isinstance(layout, W.QFormLayout):
        layout.addRow(buttons)
    else:
        layout.addWidget(buttons)
    return apply


class PointView(ImageView):
    picked = QtCore.pyqtSignal(object)

    def __init__(self, pixels, size):
        super().__init__()
        self._source_size = size
        self.markers = []
        self.set_image(_image(pixels))

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and not event.modifiers() & QtCore.Qt.ControlModifier:
            point = source_point(self, event.pos())
            if point is not None:
                self.picked.emit(point)
            event.accept()
        else:
            super().mousePressEvent(event)

    def draw_points(self, points):
        scene = self.scene()
        for marker in self.markers:
            scene.removeItem(marker)
        self.markers.clear()
        color = QtGui.QColor(TOKENS["canvas_accent"])
        pen = QtGui.QPen(color)
        for index, point in enumerate(points, 1):
            position = scene_point(self, point)
            circle = scene.addEllipse(-4, -4, 8, 8, pen)
            circle.setPos(position)
            number = scene.addSimpleText(str(index))
            number.setBrush(color)
            number.setPos(position)
            for marker in (circle, number):
                marker.setFlag(marker.ItemIgnoresTransformations)
                marker.setZValue(3)
                self.markers.append(marker)


class StarPairsDialog(W.QDialog):
    def __init__(self, parent, backend, source, payload, *, chart=None):
        super().__init__(parent)
        self.core, self.project, self.manual = backend.core, backend.project, backend.manual
        self.images, self.binding = payload
        self.sizes = [size for _, size, _ in self.images]
        self.chart = chart
        self.matrix = None
        saved = source.get("manual_points", {})
        self.points = deepcopy(saved["pairs"]) if saved.get("binding") == self.binding else [[], []]
        self.setWindowTitle(tr("人工星点配对 · {v0}", v0=source['id']))
        self.resize(1120, 740)
        layout = W.QVBoxLayout(self)
        layout.addWidget(label(tr("依次点击素材和共同底图中的同一颗星，至少选 8 对并分散于重叠星场。"
                               "滚轮缩放，Ctrl＋左键拖动。这里的误差只衡量相对匹配。"), "caption", wrap=True))
        self.tabs = W.QTabWidget()
        body = W.QWidget()
        pair_layout = W.QHBoxLayout(body)
        self.views = []
        self._titles = []
        for index, name in enumerate(("素材", "共同底图")):
            preview, size, _ = self.images[index]
            view = PointView(self.project.display_rgb(preview), size)
            view.setAccessibleName(tr(name))
            view.picked.connect(lambda point, side=index: self._pick(side, point))
            column = W.QVBoxLayout()
            title = label(tr(name))
            column.addWidget(title)
            self._titles.append(title)
            column.addWidget(view, 1)
            pair_layout.addLayout(column, 1)
            self.views.append(view)
        self.tabs.addTab(body, tr("对应星点"))
        overlay_page = W.QWidget()
        overlay_layout = W.QVBoxLayout(overlay_page)
        self.overlay = ImageView()
        overlay_layout.addWidget(self.overlay, 1)
        blend_row = W.QHBoxLayout()
        blend_row.addWidget(label(tr("共同底图")))
        self.blend = W.QSlider(QtCore.Qt.Horizontal)
        self.blend.setProperty("role", "panoramaParameter")
        self.blend.setRange(0, 100)
        self.blend.setValue(50)
        self.blend.setAccessibleName(tr("素材叠加强度"))
        self.blend.valueChanged.connect(self._preview)
        blend_row.addWidget(self.blend)
        blend_row.addWidget(label(tr("配对素材")))
        overlay_layout.addLayout(blend_row)
        self.tabs.addTab(overlay_page, tr("叠加检查"))
        layout.addWidget(self.tabs, 1)
        self.table = W.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([tr("素材坐标"), tr("底图坐标"), tr("残差（原图 px）")])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setMaximumHeight(128)
        layout.addWidget(self.table)
        actions = W.QHBoxLayout()
        self.snap = W.QCheckBox(tr("吸附 24 像素内的星点"))
        self.snap.setChecked(True)
        actions.addWidget(self.snap)
        for name, action in ((tr("撤销最后一步"), self._undo), (tr("重新点选"), self._reset), (tr("拟合并预览"), self._fit)):
            button = W.QPushButton(name)
            button.clicked.connect(action)
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        self.status = label(role="caption", wrap=True)
        layout.addWidget(self.status)
        self.adopt = _button_box(layout, tr("确认采用人工映射"), self.accept, self.reject)
        self._changed()

    def _pick(self, side, point):
        expected = int(len(self.points[0]) > len(self.points[1]))
        if side != expected:
            self.status.setText(tr("请先点击素材中的星点。") if not expected else tr("请点击共同底图中的同一颗星。"))
            return
        stars = self.images[side][2]
        if self.snap.isChecked() and len(stars):
            distances = np.linalg.norm(stars - point, axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] <= 24:
                point = stars[nearest].tolist()
        self.points[side].append(point)
        self._changed()
        highlight(self._titles[1 - side])

    def _undo(self):
        if self.points[0]:
            if len(self.points[0]) == len(self.points[1]):
                self.points[1].pop()
            self.points[0].pop()
            self._changed()

    def _reset(self):
        self.points = [[], []]
        self._changed()

    def _changed(self):
        self.matrix = None
        self.adopt.setEnabled(False)
        self.overlay.set_image(None)
        self.tabs.setTabEnabled(1, False)
        for view, points in zip(self.views, self.points):
            view.draw_points(points)
        self.table.clearContents()
        self.table.setRowCount(len(self.points[0]))
        for side, points in enumerate(self.points):
            for row, (x, y) in enumerate(points):
                self.table.setItem(row, side, W.QTableWidgetItem(f"{x:.1f}, {y:.1f}"))
        self.status.setText(tr("已选 {v0} 对。", v0=len(self.points[1])))

    def _fit(self):
        self.adopt.setEnabled(False)
        try:
            if self.chart is not None:
                from meteor_align.stitch_meteor import manual_fit
                self.matrix, metrics = manual_fit(*self.points, self.sizes[0], self.chart)
                for row, value in enumerate(metrics["residuals_px"]):
                    self.table.setItem(row, 2, W.QTableWidgetItem(f"{value:.2f}"))
                self.status.setText(tr("球面定位 · {v0} 颗留出星，P95 {v1:.2f} px", v0=metrics['holdout_stars'], v1=metrics['holdout_p95_px']))
                self.adopt.setEnabled(True)
                return
            self.matrix, metrics = self.manual.fit_manual(*self.points, *self.sizes)
            for row, residual in enumerate(metrics["residuals_px"]):
                self.table.setItem(row, 2, W.QTableWidgetItem(f"{residual:.2f}"))
            self._prepare_preview()
            self._preview()
        except (ValueError, cv2.error) as error:
            self.matrix = None
            self.status.setText(str(error))
            return
        self.status.setText(tr("拟合 P95 {v0:.2f} px，留一最大 {v1:.2f} px。请检查重叠区星点后再采用。", v0=metrics['fit_p95_px'], v1=metrics['leave_one_out_max_px']))
        self.tabs.setTabEnabled(1, True)
        self.tabs.setCurrentIndex(1)
        self.adopt.setEnabled(True)

    def _prepare_preview(self):
        source, reference = [image for image, _, _ in self.images]
        target = reference.shape[1::-1]
        matrix = (self.project.scale_matrix(self.sizes[1], target) @ self.matrix
                  @ np.linalg.inv(self.project.scale_matrix(self.sizes[0], source.shape[1::-1])))
        self._warp = cv2.warpPerspective(source, matrix, target)
        self._coverage = cv2.warpPerspective(np.ones(source.shape[:2], np.float32), matrix, target)[:, :, None]
        self._white = max(1, float(np.percentile(reference, 99.8)))

    def _preview(self):
        if self.matrix is not None and self.chart is None:
            amount = self.blend.value() / 100
            blend = self.images[1][0] * (1 - amount * self._coverage) + self._warp * amount
            self.overlay.set_image(_image(self.project.display_rgb(blend, self._white)))


class _StitchReviewPhoto(W.QWidget):
    def __init__(self, source, candidate_id, reference_image, size):
        super().__init__()
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        model = source["stitch_alignment"]
        metrics = source["metrics"]
        layout.addWidget(label(tr("留出星 {v0} 颗 · P95 {v1:.2f} px　青圈为底图星点，橙十字为预测位置，粉线为待确认轨迹。", v0=metrics['holdout_stars'], v1=metrics['holdout_p95_px'])))
        image = reference_image.copy()
        sx, sy = image.width()/size[0], image.height()/size[1]
        def point(xy):
            return QtCore.QPointF((xy[0]+.5)*sx-.5, (xy[1]+.5)*sy-.5)
        painter = QtGui.QPainter(image)
        for row in model["holdout"]:
            painter.setPen(QtGui.QPen(QtGui.QColor("#57dce9"), 1))
            painter.drawEllipse(point(row["target"]), 4., 4.)
            p = point(row["predicted"])
            painter.setPen(QtGui.QPen(QtGui.QColor("#ffac3d"), 1))
            for step in (QtCore.QPointF(3, 0), QtCore.QPointF(0, 3)):
                painter.drawLine(p-step, p+step)
        painter.end()
        for candidate in model.get("candidates", []):
            evidence = tr(candidate.get("local_status", ""))
            if "nearest_distance_px" in candidate:
                evidence += (tr(" · 最近留出星距离 {v0:.1f} px，该星偏差 {v1:.2f} px", v0=candidate['nearest_distance_px'], v1=candidate['nearest_error_px']))
            layout.addWidget(label(f"{candidate['id']} · {evidence}"))
        self.view = ImageView()
        self.view.set_image(image)
        from .stitch_candidates import CandidateEditor
        tabs = W.QTabWidget()
        self.editor = CandidateEditor(source, candidate_id=candidate_id)
        tabs.addTab(self.editor, tr("原片选区"))
        tabs.addTab(self.view, tr("底图定位"))

        def refresh_outlines(index):
            if index != 1:
                return
            from meteor_align.stitch_meteor import forward
            overlay = image.copy()
            painter = QtGui.QPainter(overlay)
            painter.setPen(QtGui.QPen(QtGui.QColor("#ff79bd"), 1))
            for row in self.editor.rows:
                if row.get("decision") != "rejected":
                    xy = forward(row.get("outline",row["source"]),model)
                    if np.isfinite(xy).all():
                        painter.drawPolygon(QtGui.QPolygonF([point(p) for p in xy]))
            painter.end()
            self.view.set_image(overlay)

        tabs.currentChanged.connect(refresh_outlines)
        layout.addWidget(tabs)


class StitchReviewDialog(W.QDialog):
    def __init__(self, parent, backend, reference, target, load_source, commit, review_state):
        super().__init__(parent)
        self.resize(960, 760)
        self._load_source = load_source
        self._commit = commit
        self._review_state = review_state
        self._history = []
        self._photo = None
        self.group_complete = False
        pixels, self._size = backend.project.read_preview(reference)
        self._image = _image(backend.project.display_rgb(pixels))
        self.body = W.QVBoxLayout(self)
        self.message = label(role="caption", wrap=True)
        self.body.addWidget(self.message)
        buttons = W.QHBoxLayout()
        self.previous = W.QPushButton(tr("上一条"))
        self.primary = W.QPushButton()
        self.primary.setProperty("role", "primary")
        self.primary.setDefault(True)
        self.previous.clicked.connect(self._back)
        self.primary.clicked.connect(self.finish_selection)
        buttons.addWidget(self.previous)
        buttons.addStretch(1)
        buttons.addWidget(self.primary)
        self.body.addLayout(buttons)
        self._load(target)
        self._update_buttons()

    def _load(self, target):
        source_id, candidate_id = target
        source = self._load_source(source_id)
        photo = _StitchReviewPhoto(source, candidate_id, self._image, self._size)
        if self._photo:
            self.body.removeWidget(self._photo)
            self._photo.hide()
            self._photo.deleteLater()
        self.body.insertWidget(0, photo, 1)
        self._photo = photo
        self.editor = photo.editor
        self._saved = deepcopy(self.editor.rows)
        self.target = (source_id, self.editor.choice.currentText())
        self.editor.choice.currentTextChanged.connect(self._selected)
        self.setWindowTitle(tr("星点定位 · {source_id}", source_id=source_id))
        self.message.hide()

    def _selected(self, candidate_id):
        if candidate_id != self.target[1]:
            self._history.append(self.target)
            self.target = (self.target[0], candidate_id)
            self.message.hide()
            self._update_buttons()

    def _update_buttons(self):
        pending, missing, failed, migration, _ = self._review_state()
        more = any(item != self.target for item in pending)
        if more:
            text = tr("应用并检查下一条")
        elif missing or failed or migration:
            text = tr("应用并返回流星处理")
        else:
            text = tr("应用并完成检查")
        self.primary.setText(text)
        self.previous.setEnabled(bool(self._history))

    def _notice(self, text):
        self.message.setText(text)
        self.message.show()

    def _back(self):
        if not self._history:
            return
        if self.editor.rows != self._saved:
            confirm = W.QMessageBox(
                W.QMessageBox.Question, tr("返回上一条"), tr("当前修改尚未应用。放弃这些修改并返回上一条？"),
                W.QMessageBox.Discard | W.QMessageBox.Cancel, self,
            )
            confirm.button(W.QMessageBox.Discard).setText(tr("放弃修改并返回"))
            confirm.button(W.QMessageBox.Cancel).setText(tr("继续编辑"))
            confirm.setDefaultButton(W.QMessageBox.Cancel)
            answer = confirm.exec_()
            confirm.deleteLater()
            if answer != W.QMessageBox.Discard:
                return
        try:
            self._load(self._history[-1])
        except Exception as error:
            self._notice(str(error))
            return
        self._history.pop()
        self._update_buttons()
        highlight(self.editor.choice)

    def finish_selection(self):
        try:
            source_id, _ = self.target
            index = self.editor.index
            pending_hint = tr("当前轨迹仍待确认，请先选择「保留」或「排除」。")
            if index >= 0 and self.editor.rows[index].get("decision") not in ("accepted", "rejected"):
                self._notice(pending_hint)
                return
            rows = self.editor.decisions()
            self._commit(source_id, rows)
            self._saved = deepcopy(rows)
            pending, missing, failed, migration, _ = self._review_state()
            if self.target in pending:
                self._update_buttons()
                self._notice(pending_hint)
                return
            if not pending:
                self.group_complete = not (missing or failed or migration)
                self.accept()
                return
            same_photo = [item for item in pending if item[0] == source_id]
            target = same_photo[0] if same_photo else pending[0]
            later_ids = {row["id"] for row in rows[index + 1:]}
            target = next((item for item in same_photo if item[1] in later_ids), target)
            previous = self.target
            self._load(target)
            self._history.append(previous)
            self._update_buttons()
            highlight(self.editor.choice)
        except Exception as error:
            self._notice(str(error))


class GroupDialog(W.QDialog):
    def __init__(self, parent, group, members):
        super().__init__(parent)
        self.setWindowTitle(tr("同镜头分组"))
        self.resize(480, 250)
        form = W.QFormLayout(self)
        self.fields = {}
        for key, title in (("name", tr("组名")), ("camera", tr("相机")), ("lens", tr("镜头与焦距")), ("position", tr("机位或构图"))):
            field = W.QLineEdit(group.get(key, ""))
            self.fields[key] = field
            form.addRow(title, field)
        self.anchor = W.QComboBox()
        self.anchor.addItem(tr("逐张直接匹配共同底图"), None)
        for member in members:
            self.anchor.addItem(member["id"], member["id"])
        self.anchor.setCurrentIndex(max(0, self.anchor.findData(group.get("anchor_id"))))
        form.addRow(tr("组内参考图"), self.anchor)
        form.addRow(label(tr("仅把同一相机、同一镜头的素材放入一组。组员须与参考图重叠，参考图须与共同底图重叠。"
                          "更换参考图会使本组旧相对映射失效。"), "caption", wrap=True))
        apply = _button_box(form, tr("保存分组"), self.accept, self.reject)
        name = self.fields["name"]
        name.textChanged.connect(lambda text: apply.setEnabled(bool(text.strip())))
        apply.setEnabled(bool(name.text().strip()))

    def values(self):
        return {**{key: field.text() for key, field in self.fields.items()}, "anchor_id": self.anchor.currentData()}


class RelativePreviewDialog(W.QDialog):
    def __init__(self, parent, title, pixels, ids):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(920, 640)
        layout = W.QVBoxLayout(self)
        canvas = ImageView()
        canvas.setAccessibleName(title)
        tools = W.QHBoxLayout()
        for name, action in ((tr("适应窗口"), canvas.fit_image), (tr("预览像素"), canvas.original_pixels)):
            button = W.QPushButton(name)
            button.setProperty("role", "canvasTool")
            button.clicked.connect(action)
            tools.addWidget(button)
        tools.addStretch()
        layout.addLayout(tools)
        layout.addWidget(canvas, 1)
        layout.addWidget(label(tr("基于工程中的相对映射 · {v0} 份素材", v0=len(ids)), "caption"))
        buttons = W.QDialogButtonBox()
        buttons.addButton(tr("关闭"), W.QDialogButtonBox.RejectRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        canvas.set_image(_image(pixels))


class ExportDialog(W.QDialog):
    def __init__(self, parent, inspected):
        super().__init__(parent)
        self.setWindowTitle(tr("检查并导出相对图层"))
        self.resize(640, 450)
        size, _, rows = inspected
        layout = W.QVBoxLayout(self)
        layout.addWidget(label(tr("{v0} 份启用的流星素材 · {v1}×{v2} px · 16 位 TIFF", v0=len(rows), v1=size[0], v2=size[1])))
        layout.addWidget(label(tr("输出当前手工选区的相对投影。叠加按素材顺序合成，后项在上，透明层不含底图。"
                               "以下误差仅用于检查相对匹配。"), "caption", wrap=True))
        report = W.QPlainTextEdit("\n".join(
            f"{item['id']} · {tr('可能被画布裁切') if boundary == 'clipped' else tr('在画布内')}\n  {quality}"
            for item, boundary, quality in rows
        ))
        report.setReadOnly(True)
        layout.addWidget(report, 1)
        self.mode = W.QComboBox()
        for value, text in (("individual", tr("逐素材 RGBA 与独立蒙版")), ("merged", tr("相对叠加 RGBA 与独立蒙版")),
                            ("both", tr("逐素材及相对叠加"))):
            self.mode.addItem(text, value)
        layout.addWidget(self.mode)
        self.clip = W.QCheckBox(tr("确认按当前画布裁切标记素材"))
        clipped = any(boundary == "clipped" for _, boundary, _ in rows)
        if clipped:
            layout.addWidget(self.clip)
        apply = _button_box(layout, tr("选择输出文件夹…"), self.accept, self.reject)
        apply.setEnabled(not clipped)
        self.clip.toggled.connect(apply.setEnabled)
