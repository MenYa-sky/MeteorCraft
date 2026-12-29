"""Desktop panorama preview and its current action."""
from PyQt6 import QtCore, QtGui, QtWidgets

from ..application.panorama import PROJECTION_LABELS
from .materials import detail_group
from .motion import highlight, reveal
from .zoom28 import PreviewImageView
from .theme import TOKENS
from .widgets import CanvasEmptyState, CanvasStage, frame, label, scroll_area, set_action_height
from .workflow_motion import EmptyPreviewExit


class PanoramaChoice(QtWidgets.QComboBox):
    def __init__(self):
        super().__init__()
        self.setProperty("panoramaChoice", True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, self.sizePolicy().verticalPolicy())

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS["text_secondary" if self.isEnabled() else "text_tertiary"]), 1.5))
        x, y = self.width() - 14, self.height() // 2
        painter.drawPolyline(QtGui.QPolygon([QtCore.QPoint(x - 4, y - 2), QtCore.QPoint(x, y + 2),
                                              QtCore.QPoint(x + 4, y - 2)]))


class _LocalAngleSlider(QtWidgets.QSlider):
    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.setValue(0)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class PanoramaPreviewView(PreviewImageView):
    """Keep the display raster matched to the viewport's physical pixels."""
    image_replaced = QtCore.pyqtSignal()
    first_preview = QtCore.pyqtSignal()

    def __init__(self):
        self._source_image = None
        self.frame_angle = 0.
        self.frame_scale = 1.
        super().__init__(viewport_checker=True)
        empty = QtWidgets.QVBoxLayout(self.viewport())
        empty.setContentsMargins(0, 0, 0, 0)
        self.empty_state = CanvasEmptyState("panorama", "生成底图预览后在此显示")
        self.empty_message = self.empty_state.hint
        empty.addWidget(self.empty_state)
        self.empty_exit = EmptyPreviewExit(self.viewport(), self.empty_state)

    def drawBackground(self, painter, rect):
        if self._pixmap is None:
            # Match the rounded empty state, including the four exposed corners.
            painter.fillRect(rect, QtGui.QColor(TOKENS["stage_bg"]))
            return
        super().drawBackground(painter, rect)

    def set_image(self, image, frame_scale=1.):
        leaving_empty = self.empty_exit.prepare(image is not None and not image.isNull())
        self.image_replaced.emit()
        self._source_size = ()
        self._source_image = image
        self.frame_angle = 0.
        self.frame_scale = frame_scale
        self._fit = True
        super().set_image(image)
        self.empty_state.setVisible(self._pixmap is None)
        if leaving_empty:
            self.empty_exit.play()
            self.first_preview.emit()

    def replace_framed_image(self, image):
        if self._fit or self._source_image is None:
            self.set_image(image)
            return
        old = self._source_image.size()
        center = self.mapToScene(self.viewport().rect().center())
        scale = self.transform().m11() * old.width() / image.width()
        self.set_image(image)
        self._fit = False
        self._scrollbars(fit=False)
        self.setTransform(QtGui.QTransform.fromScale(scale, scale))
        self.centerOn(center.x()*image.width()/old.width(), center.y()*image.height()/old.height())
        self._show_zoom()

    def frame_rotation(self, angle):
        self.frame_angle = angle
        if self._pixmap is not None:
            bounds = self._pixmap.boundingRect()
            source = self._source_image
            transform = QtGui.QTransform()
            transform.translate(source.width()/2, source.height()/2)
            transform.rotate(angle)
            transform.scale(self.frame_scale*source.width()/bounds.width(),
                            self.frame_scale*source.height()/bounds.height())
            transform.translate(-bounds.width()/2, -bounds.height()/2)
            self._pixmap.setTransform(transform)

    def fit_image(self):
        self._sequence = None
        image = self._source_image
        if image is not None and self._pixmap is not None and not self._changing_view:
            self._scrollbars(fit=True)
            viewport = self.viewport().size() - QtCore.QSize(4, 4)
            size = image.size().scaled(viewport * self.devicePixelRatioF(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)
            if not size.isEmpty() and size != self._pixmap.pixmap().size():
                raster = image.scaled(size, QtCore.Qt.AspectRatioMode.IgnoreAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)
                pixmap = QtGui.QPixmap.fromImage(raster)
                pixmap.setDevicePixelRatio(1)
                self._pixmap.setPixmap(pixmap)
                self._pixmap.setTransform(QtGui.QTransform.fromScale(
                    image.width() / size.width(), image.height() / size.height()))
        if self._pixmap is not None and not self._changing_view:
            self._fit = True
            self._changing_view = True
            try:
                self.fitInView(self.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)
                self._show_zoom()
            finally:
                self._changing_view = False
            self.frame_rotation(self.frame_angle)

    def _refit_if_shown(self):
        if self.isVisible() and self._fit and self._pixmap is not None:
            self.fit_image()

    def showEvent(self, event):
        super().showEvent(event)
        if self._fit and self._pixmap is not None:
            QtCore.QTimer.singleShot(0, self._refit_if_shown)

    def _preview_scale(self):
        if self._source_size and self._source_image is not None:
            return self._source_image.width() / self._source_size[0]
        return 1.

    def _restore_raster(self):
        if self._fit and self._source_image is not None and self._pixmap is not None:
            pixmap = QtGui.QPixmap.fromImage(self._source_image)
            pixmap.setDevicePixelRatio(1.)
            self._pixmap.setPixmap(pixmap)
            self.frame_rotation(self.frame_angle)

    def _button_zoom(self, zoom):
        # Toolbar changes have no anchor in the image. Qt's cursor anchor may
        # still refer to the preceding project until the next real mouse move.
        if self._pixmap is None:
            return
        before = self.sceneRect().center() if self._fit else self.mapToScene(self.viewport().rect()).boundingRect().center()
        old = self.transformationAnchor()
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.NoAnchor)
        try:
            self._restore_raster()
            zoom()
            if self._fit:
                self.fit_image()
            else:
                self.centerOn(before)
                pt = self.viewportTransform().map(before)
                for bar, delta in ((self.horizontalScrollBar(), pt.x()-self.viewport().width()/2),
                                   (self.verticalScrollBar(), pt.y()-self.viewport().height()/2)):
                    bar.setValue(round(bar.value()+delta))
        finally:
            self.setTransformationAnchor(old)

    def original_pixels(self):
        self._button_zoom(super().original_pixels)

    def zoom(self, factor):
        base = super().zoom
        self._button_zoom(lambda: base(factor))

    def wheelEvent(self, event):
        if self._pixmap is None or not event.angleDelta().y():
            return super().wheelEvent(event)
        pos = QtCore.QPointF(event.position())
        bars = self.horizontalScrollBar(), self.verticalScrollBar()
        if not self._sequence or self._sequence[0] != self._wheel_state(pos, bars):
            self._from_fit = self._fit
        self._restore_raster()
        super().wheelEvent(event)
        if self._fit or (self._from_fit and self._sequence and self._sequence[3] == 0):
            self.fit_image()


class _PreviewSignals(QtCore.QObject):
    loaded = QtCore.pyqtSignal(object, object, str)


class _ExternalPreview(QtCore.QRunnable):
    def __init__(self, record):
        super().__init__()
        from threading import Event
        self.record = record
        self.cancel = Event()
        self.signals = _PreviewSignals()

    def run(self):
        from meteor_align.ha_adoption import base_preview
        from meteor_align.project import signature
        image = None
        error = ""
        try:
            path = self.record["image"]
            expected = self.record["image_signature"]
            if signature(path) != expected:
                raise ValueError("外部底图已变化，请重新导入。")
            pixels = base_preview(self.record, None, self.cancel.is_set)
            if signature(path) != expected:
                raise ValueError("读取期间外部底图已变化。")
            fmt = QtGui.QImage.Format.Format_RGBA8888 if pixels.shape[2] == 4 else QtGui.QImage.Format.Format_RGB888
            image = QtGui.QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], fmt).copy()
        except Exception as exc:
            error = str(exc)
        if not self.cancel.is_set():
            self.signals.loaded.emit(self, image, error)


class PanoramaPreparation(QtCore.QObject):
    def __init__(self, parent):
        super().__init__(parent)
        self.stage = frame("panoramaStage")
        self.context = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(self.stage)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.toolbar = QtWidgets.QWidget()
        self.toolbar.setFixedHeight(TOKENS["toolbar_height"])
        toolbar = QtWidgets.QHBoxLayout(self.toolbar)
        toolbar.setContentsMargins(0, 0, 0, 0)
        self.status = label("照片拼接 · 底图预览", "caption")
        toolbar.addWidget(self.status)
        from .panorama import CanvasZoomBar
        toolbar.addStretch()
        layout.addWidget(self.toolbar)
        canvas = CanvasStage()
        layout.addWidget(canvas, 1)
        self.detail_notice = label("", "caption", wrap=True)
        toolbar.addWidget(self.detail_notice)
        self.detail_notice.hide()
        self.view = PanoramaPreviewView()
        self.empty_materials = QtWidgets.QPushButton("前往素材页")
        self.empty_materials.clicked.connect(lambda: parent._navigate("materials"))
        self.view.empty_state.add_action(self.empty_materials)
        self.preview_stack = QtWidgets.QStackedWidget()
        self.external_view = PanoramaPreviewView()
        for view in (self.view, self.external_view):
            view.first_preview.connect(lambda pane=view: reveal(self.status) if pane.isVisible() else None)
        self.preview_stack.addWidget(self.view)
        self.preview_stack.addWidget(self.external_view)
        self.zoom = CanvasZoomBar(self.view, QtWidgets.QGridLayout())
        self.zoom.scale.setMinimumWidth(self.zoom.scale.fontMetrics().horizontalAdvance("1000%")+4)
        toolbar.insertWidget(1,self.zoom)
        self.preview_stack.currentChanged.connect(lambda i: self.zoom.setVisible(i==0))
        self._external_key = None
        self._project_path = None
        self._external_job = None
        self._layout_state = None
        self.detail_toggle = QtWidgets.QCheckBox("滚轮放大时显示高清细节")
        self.detail_toggle.setToolTip("使用当前构图已有的接缝，从原片补绘可见区域。")
        self.loupe_enabled = QtWidgets.QCheckBox("按住查看 50% 原片细节")
        self.canvas_tools_bar = frame("meteorZoomBar")
        shadow = QtWidgets.QGraphicsDropShadowEffect(self.canvas_tools_bar)
        shadow.setBlurRadius(12)
        shadow.setOffset(0, 3)
        shadow.setColor(QtGui.QColor(TOKENS["float_shadow"]))
        self.canvas_tools_bar.setGraphicsEffect(shadow)
        self.canvas_tools = tools = QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.Direction.LeftToRight, self.canvas_tools_bar)
        tools.setContentsMargins(10, 4, 10, 4)
        tools.setSpacing(12)
        tools.addWidget(self.detail_toggle)
        tools.addWidget(self.loupe_enabled)
        area = QtWidgets.QWidget()
        layers = QtWidgets.QGridLayout(area)
        layers.setContentsMargins(0, 0, 0, 0)
        layers.addWidget(self.preview_stack, 0, 0)
        floating = QtWidgets.QVBoxLayout()
        floating.setContentsMargins(10, 0, 10, 8)
        floating.addStretch()
        floating.addWidget(self.canvas_tools_bar, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        layers.addLayout(floating, 0, 0)
        self.canvas_tools_bar.raise_()
        canvas.body.addWidget(area, 1)
        context_layout = QtWidgets.QVBoxLayout(self.context)
        context_layout.setContentsMargins(0, 0, 0, 0)
        context_layout.setSpacing(8)
        content = QtWidgets.QWidget()
        options = QtWidgets.QVBoxLayout(content)
        options.setContentsMargins(0, 0, 8, 0)
        options.setSpacing(8)
        self.step = label(role="tileTitle")
        context_layout.addWidget(self.step)
        self.hint = label(role="caption", wrap=True)
        context_layout.addWidget(self.hint)
        self.mode = PanoramaChoice()
        self.mode.addItem("请选择底图类型", "")
        self.mode.model().item(0).setEnabled(False)
        self.mode.addItem("局部接片", "local")
        self.mode.addItem("360° 全景", "surround")
        self.mode.setAccessibleName("底图类型")
        self.mode_card, mode_layout = detail_group("底图类型")
        options.addWidget(self.mode_card)
        mode_layout.addWidget(self.mode)
        self.projection = PanoramaChoice()
        for key in ("auto", "rectilinear", "cylindrical", "equirectangular", "stereographic", "mercator", "vertical_mercator"):
            self.projection.addItem(PROJECTION_LABELS[key], key)
        self.projection.setAccessibleName("局部接片投影")
        self.projection_card, projection_layout = detail_group("自动选择")
        options.addWidget(self.projection_card)
        projection_layout.addWidget(self.projection)
        self.local_card, local_layout = detail_group("局部构图")
        options.addWidget(self.local_card)
        self.local_card.hide()
        self.wrap_controls = QtWidgets.QWidget()
        wrap_layout = QtWidgets.QVBoxLayout(self.wrap_controls)
        wrap_layout.setContentsMargins(0, 0, 0, 0)
        wrap_row = QtWidgets.QHBoxLayout()
        wrap_row.addWidget(label("水平展开起点", "caption"))
        wrap_row.addStretch()
        wrap_degrees = label("0°", "numeric")
        wrap_row.addWidget(wrap_degrees)
        wrap_layout.addLayout(wrap_row)
        self.wrap_slider = _LocalAngleSlider(QtCore.Qt.Orientation.Horizontal)
        self.wrap_slider.setProperty("role", "panoramaParameter")
        self.wrap_slider.setAccessibleName("水平展开起点")
        self.wrap_slider.setToolTip("双击滑块将该项归零")
        self.wrap_slider.setRange(-1800, 1800)
        self.wrap_slider.valueChanged.connect(lambda v: wrap_degrees.setText(f"{v/10:g}°"))
        wrap_layout.addWidget(self.wrap_slider)
        local_layout.addWidget(self.wrap_controls)
        self.wrap_controls.hide()
        self.local_sliders = {}
        for name, title, limit in (("pitch", "球面俯仰", 600), ("roll", "球面倾斜", 450),
                                   ("rotation", "画面旋转", 1800)):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(label(title, "caption"))
            value = label("0°", "numeric")
            row.addStretch()
            row.addWidget(value)
            local_layout.addLayout(row)
            slider = _LocalAngleSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setProperty("role", "panoramaParameter")
            slider.setAccessibleName(title)
            slider.setToolTip("双击滑块将该项归零")
            slider.setRange(-limit, limit)
            slider.valueChanged.connect(lambda angle, caption=value: caption.setText(f"{angle / 10:g}°"))
            local_layout.addWidget(slider)
            self.local_sliders[name] = slider, 10
        self.reset_local = QtWidgets.QPushButton("重置构图")
        local_layout.addWidget(self.reset_local)
        self.rotation = QtWidgets.QDoubleSpinBox()
        self.rotation.setProperty("role", "numeric")
        self.rotation.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.rotation.setRange(-180, 180)
        self.rotation.setDecimals(1)
        self.rotation.setSuffix("°")
        self.rotation.setFixedWidth(72)
        self.rotation.setAccessibleName("360° 构图旋转角度")
        self.rotation.setToolTip("正值顺时针；按回车应用角度")
        self.rotation_card, rotation_layout = detail_group("构图旋转")
        options.addWidget(self.rotation_card)
        self.rotation_card.hide()
        self.rotation_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.rotation_slider.setProperty("role", "panoramaParameter")
        self.rotation_slider.setRange(-1800, 1800)
        self.rotation_slider.setSingleStep(1)
        self.rotation_slider.setPageStep(100)
        self.rotation_slider.setAccessibleName("实时旋转构图")
        rotation_row = QtWidgets.QHBoxLayout()
        rotation_row.addWidget(self.rotation_slider, 1)
        rotation_row.addWidget(self.rotation)
        rotation_layout.addLayout(rotation_row)
        self.adoption_actions = QtWidgets.QWidget()
        self._adoption_layout = QtWidgets.QVBoxLayout(self.adoption_actions)
        self._adoption_layout.setContentsMargins(0, 0, 0, 0)
        self._adoption_layout.setSpacing(8)
        context_layout.addWidget(self.adoption_actions)
        self.adopt_button = QtWidgets.QPushButton("采用底图并前往流星处理")
        set_action_height(self.adopt_button)
        self._adoption_layout.addWidget(self.adopt_button)
        self.has_ha = False
        self.skip_ha = QtWidgets.QPushButton("直接前往流星处理")
        set_action_height(self.skip_ha)
        self._adoption_layout.addWidget(self.skip_ha)
        self.start = QtWidgets.QPushButton("生成底图预览")
        self.start.setProperty("role", "primary")
        self.start.setObjectName("generatePanorama")
        set_action_height(self.start)
        context_layout.addWidget(self.start)
        self.export_button = QtWidgets.QPushButton("导出全景图…")
        self.export_button.hide()
        options.addWidget(self.export_button)
        self.materials = QtWidgets.QPushButton("返回素材页")
        set_action_height(self.materials)
        self.materials.clicked.connect(lambda: parent._navigate("materials"))
        context_layout.addWidget(self.materials)
        reference_card, self._reference_layout = detail_group("底图来源")
        options.addWidget(reference_card)
        self.external_import = QtWidgets.QPushButton("导入外部全景 TIFF")
        self._reference_layout.addWidget(self.external_import)
        self.calibrate_reference = QtWidgets.QPushButton("自动定位外部共同底图…")
        self.calibrate_reference.hide()
        self._reference_layout.addWidget(self.calibrate_reference)
        self.switch_canvas = QtWidgets.QPushButton()
        set_action_height(self.switch_canvas)
        self.switch_canvas.clicked.connect(self._toggle_external)
        self._reference_layout.addWidget(self.switch_canvas)
        options.addStretch()
        context_layout.addWidget(scroll_area(content), 1)
        self.update("", "auto", 0, False, None)

    @property
    def showing_external(self):
        return self.preview_stack.currentWidget() is self.external_view

    def _toggle_external(self):
        self.preview_stack.setCurrentWidget(self.view if self.showing_external else self.external_view)
        if self._layout_state:
            self.update(*self._layout_state)

    def set_shared_reference(self, record, project_path):
        if self._project_path != project_path:
            self._project_path = project_path
            self.view.empty_exit.reset()
            self.external_view.empty_exit.reset()
        key = (project_path, tuple(record["image_signature"])) if record else None
        if key == self._external_key:
            return
        self._external_key = key
        if self._external_job:
            self._external_job.cancel.set()
            self._external_job = None
        self.external_view.set_image(None)
        self.preview_stack.setCurrentWidget(self.external_view if record else self.view)
        if record:
            self.external_view.empty_message.setText("正在读取外部全景…")
            job = self._external_job = _ExternalPreview(record)
            job.signals.loaded.connect(self._external_loaded)
            QtCore.QThreadPool.globalInstance().start(job)

    @QtCore.pyqtSlot(object, object, str)
    def _external_loaded(self, job, image, error):
        if self._external_job is job:
            self._external_job = None
            self.external_view.set_image(image)
            self.external_view.empty_message.setText(error)

    def confirm_base_adoption(self):
        highlight(self.step if self.step.isVisible() else self.status)

    def show_detail_error(self, message=""):
        if message and "接缝" in message:
            message = "普通预览 · 缺少匹配接缝。请点“重新生成预览”恢复高清。"
        elif message:
            message = "普通预览 · " + message
        self.detail_notice.setText(message)
        self.detail_notice.setVisible(bool(message))

    def update(self, mode, projection, count, busy, outcome, can_export=False):
        self._layout_state = mode, projection, count, busy, outcome, can_export
        external = self.showing_external
        self.status.setText("外部全景 · 底图预览" if external else "照片拼接 · 底图预览")
        switch_layout = self._adoption_layout if external else self._reference_layout
        if switch_layout.indexOf(self.switch_canvas) < 0:
            switch_layout.addWidget(self.switch_canvas)
        self.switch_canvas.setVisible(bool(self._external_key))
        self.switch_canvas.setText("使用素材拼接底图" if external else "查看已采用的外部全景")
        self.switch_canvas.setEnabled(not busy)
        self.mode_card.setVisible(not external)
        self.start.setVisible(not external and count >= 2)
        show_tools = not external and count >= 2
        self.canvas_tools_bar.setVisible(show_tools)
        self.detail_toggle.setVisible(show_tools)
        self.loupe_enabled.setVisible(show_tools)
        self.empty_materials.setVisible(count < 2)
        self.empty_materials.setEnabled(not busy)
        self.external_import.setEnabled(not busy)
        for widget, value in ((self.mode, mode), (self.projection, projection)):
            with QtCore.QSignalBlocker(widget):
                widget.setCurrentIndex(widget.findData(value))
        needs_type = count >= 2 and not mode
        for control, prop, value in ((self.mode, "currentStep", needs_type),
                                     (self.materials, "role", "primary" if count < 2 and not external else ""),
                                     (self.start, "role", "primary" if count >= 2 and not can_export else ""),
                                     (self.adopt_button, "role", None if external else "primary"),
                                     (self.skip_ha, "role", None if external else "subtle")):
            if control.property(prop) != value:
                control.setProperty(prop, value)
                control.style().unpolish(control)
                control.style().polish(control)
        self.mode.setEnabled(not busy and count >= 2)
        self.projection_card.setVisible(mode == "local")
        self.local_card.setVisible(mode == "local" and can_export)
        self.rotation_card.setVisible(mode == "surround" and can_export)
        self.projection.setVisible(mode == "local")
        self.rotation.setVisible(mode == "surround")
        self.rotation_slider.setVisible(mode == "surround")
        self.rotation_slider.setEnabled(not busy)
        self.rotation.setEnabled(not busy)
        self.projection.setEnabled(not busy)
        self.start.setEnabled(not busy and bool(mode) and count >= 2)
        can_advance = external or can_export
        self.adoption_actions.setVisible(can_advance)
        advance_to = " Hα 对齐与叠加" if self.has_ha else "流星处理"
        advance_prefix = "前往" if external else "采用底图并前往"
        self.adopt_button.setText(advance_prefix + advance_to)
        self.adopt_button.setVisible(can_advance)
        self.adopt_button.setEnabled(can_advance and not busy)
        self.skip_ha.setVisible(self.has_ha and can_advance)
        self.skip_ha.setEnabled(can_advance and not busy)
        self.export_button.setVisible(can_export)
        self.export_button.setEnabled(can_export and not busy)
        self.materials.setEnabled(not busy)
        self.materials.setVisible(count < 2 or bool(outcome and outcome[0] == "预览未完成"))
        if count < 2:
            title, message = "添加底图照片", "请在素材页选入至少两张相互重叠的照片。"
        elif not mode:
            title, message = "选择底图类型", f"已选入 {count} 张照片。请选择局部接片或 360° 全景。"
        elif outcome:
            title, message = outcome
        else:
            title = "生成底图预览"
            message = f"{count} 张照片 · " + ("天空居中，地景环绕。" if mode == "surround" else "按照片覆盖范围选择投影，也可手动指定。")
        if external:
            from pathlib import Path
            title, message = "已采用外部全景", Path(self._external_key[1][0]).name
            for control in (self.local_card, self.rotation_card, self.projection_card, self.export_button,
                            self.materials):
                control.hide()
        self.step.setText(title)
        self.hint.setText(message)
        self.hint.setVisible(bool(message))
        self.start.setText("重新生成预览" if can_export else "生成底图预览")
