"""Shared draggable task progress for the desktop workspace."""
from PyQt6 import QtCore, QtGui, QtWidgets

from .motion import SpringValue, reduced_motion
from .theme import TOKENS
from .widgets import frame, label


class _ShimmerProgressBar(QtWidgets.QProgressBar):
    _cycle_ms = 1400
    _sweep_ms = 1150
    _busy_cycle_ms = 1800

    def __init__(self):
        super().__init__()
        self.setTextVisible(False)
        self.setFixedHeight(12)
        self._finish = QtCore.QVariantAnimation(self)
        self._finish.setDuration(250)
        self._finish.setStartValue(0.)
        self._finish.setEndValue(1.)
        self._finish.valueChanged.connect(lambda _: self.update())
        self._complete = False
        self._clock = QtCore.QElapsedTimer()
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(16)
        self._timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self.update)
        self.valueChanged.connect(self._sync_animation)

    def _sync_animation(self):
        busy = self.minimum() == self.maximum() == 0
        active = (self.isVisible() and not self._complete and not reduced_motion()
                  and (busy or self.minimum() < self.value() < self.maximum()))
        if active and not self._timer.isActive():
            self._clock.start()
            self._timer.start()
        elif not active:
            self._timer.stop()

    def complete(self):
        self._complete = True
        self._finish.stop()
        self._sync_animation()
        if self.isVisible() and not reduced_motion():
            self._finish.start()
        self.update()

    def resume_progress(self):
        if self._complete:
            self._complete = False
            self._finish.stop()
            self.update()

    def _paint_completion(self, painter, track):
        # Let the bright end of the line become the first stroke of the tick.
        t = (float(self._finish.currentValue()) if self._finish.state() == self._finish.State.Running
             and not reduced_motion() else 1.)
        ink = QtGui.QColor(TOKENS["accent"])
        h = track.height()
        y = track.center().y()
        a = QtCore.QPointF(1.5, y)
        b = QtCore.QPointF(h * .41, h * .84)
        c = QtCore.QPointF(h * 1.12, h * .12)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        if t < .72:
            remaining = (1 - t / .72) ** 2
            width = (track.width() - 2) * remaining
            height = 2 + (h - 2) * remaining
            painter.setBrush(ink)
            painter.drawRoundedRect(QtCore.QRectF(a.x(), y - height/2, width, height), height/2, height/2)
        stroke = min(1., max(0., (t - .34) / .66))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.setPen(QtGui.QPen(ink, 2., QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
        if stroke:
            path = QtGui.QPainterPath(a)
            path.lineTo(a + (b-a) * min(1., stroke/.35))
            if stroke > .35:
                path.lineTo(b + (c-b) * ((stroke-.35)/.65))
            painter.drawPath(path)

    def setRange(self, minimum, maximum):
        super().setRange(minimum, maximum)
        self._sync_animation()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_animation()

    def hideEvent(self, event):
        self._timer.stop()
        self._finish.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        # Qt can also change the range or reset the value without emitting valueChanged.
        self._sync_animation()
        track = QtCore.QRectF(self.rect())
        radius = track.height() / 2
        outline = QtGui.QPainterPath()
        outline.addRoundedRect(track, radius, radius)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        if self._complete:
            self._paint_completion(painter, track)
            return
        painter.fillPath(outline, QtGui.QColor(TOKENS["recessed"]))
        painter.setClipPath(outline)

        busy = self.minimum() == self.maximum() == 0
        cycle = self._busy_cycle_ms if busy else self._cycle_ms
        phase = self._clock.elapsed() % cycle if self._timer.isActive() else 0
        if busy:
            # Keep a moving block visible even at the two ends of the track.
            width = track.width() * 0.30
            travel = 1 - abs(2 * phase / cycle - 1)
            left = (track.width() - width) * travel
        else:
            if self.value() <= self.minimum():
                return
            fraction = (self.value() - self.minimum()) / (self.maximum() - self.minimum())
            width = track.width() * fraction
            left = 0

        fill = QtCore.QRectF(left, 0, width, track.height())
        filled_path = QtGui.QPainterPath()
        filled_path.addRoundedRect(fill, min(radius, width / 2), radius)
        accent = QtGui.QColor(TOKENS["accent"])
        if busy:
            painter.fillPath(filled_path, accent)
            return
        base = QtGui.QLinearGradient(fill.topLeft(), fill.topRight())
        base.setColorAt(0, QtGui.QColor(TOKENS["accent_press"]))
        base.setColorAt(1, accent)
        painter.fillPath(filled_path, base)
        if not self._timer.isActive() or phase >= self._sweep_ms:
            return

        painter.setClipPath(filled_path, QtCore.Qt.ClipOperation.IntersectClip)
        band = max(84.0, min(160.0, track.width() * 0.18))
        # A gradient normal with slope 0.4 tilts the light band 22° from vertical.
        start = -band - radius + (width + band + 2 * radius) * phase / self._sweep_ms
        dx = band / (1 + 0.4 ** 2)
        gradient = QtGui.QLinearGradient(start, radius, start + dx, radius + dx * 0.4)
        light = QtGui.QColor(255, 255, 255)
        for position, alpha in ((0, 0), (0.28, 36), (0.46, 150), (0.50, 195),
                                (0.54, 150), (0.72, 36), (1, 0)):
            light.setAlpha(alpha)
            gradient.setColorAt(position, light)
        painter.fillRect(fill, gradient)


class TaskProgress(QtCore.QObject):
    def __init__(self, window, *, stop=None):
        super().__init__(window)
        self.progress_card = frame("panel")
        self.progress_card.setParent(window)
        shadow = QtWidgets.QGraphicsDropShadowEffect(self.progress_card)
        shadow.setOffset(0, 4)
        shadow.setBlurRadius(16)
        shadow.setColor(QtGui.QColor(TOKENS["float_shadow"]))
        self.progress_card.setGraphicsEffect(shadow)
        self.progress_active = False
        self.show_percent = False
        self.progress_offset = QtCore.QPoint()
        self._entry = SpringValue(self, self._position_card, settle_ms=170)
        self.drag_origin = None
        self.progress_card.setFixedHeight(100)
        card = QtWidgets.QVBoxLayout(self.progress_card)
        card.setContentsMargins(12, 12, 12, 12)
        card.setSpacing(8)
        card.addStretch(1)
        self.phase_label = label("", "caption", wrap=True)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(self.phase_label, 1)
        self.elapsed_label = label("00:00", "caption")
        header.addWidget(self.elapsed_label)
        self.stop_button = QtWidgets.QToolButton()
        self.stop_button.setText("×")
        self.stop_button.setAccessibleName("停止当前任务")
        self.stop_button.setToolTip("停止当前任务")
        self.stop_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.stop_button.setFixedSize(26, 26)
        self.stop_button.setProperty("role", "progressStop")
        self.stop_button.clicked.connect(stop or window._cancel_task)
        header.addWidget(self.stop_button)
        card.addLayout(header)
        self.total_progress = _ShimmerProgressBar()
        self.total_progress.setRange(0, 100)
        self.total_progress.setFormat("%p%")
        self.total_progress.setAccessibleName("任务总进度")
        card.addWidget(self.total_progress)
        card.addStretch(1)
        for widget in (self.phase_label, self.elapsed_label, self.total_progress):
            widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.progress_card.installEventFilter(self)
        self.progress_card.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        self.progress_card.setToolTip("按住拖动进度浮窗")
        self.clock = QtCore.QElapsedTimer()
        self.tick = QtCore.QTimer(self)
        self.tick.setInterval(200)
        self.tick.timeout.connect(self.update_display)
        self.progress_card.hide()
        self.progress_timeout = QtCore.QTimer(self)
        self.progress_timeout.setSingleShot(True)
        self.progress_timeout.timeout.connect(self._hide_progress)

    def _place_progress(self):
        if not self.progress_active:
            return
        window = self.parent()
        priority = getattr(window, "priority_progress", None)
        if priority is not None and priority is not self and priority.progress_active:
            self.progress_card.hide()
            return
        dialog = window._meteors.dialog
        anchor = (dialog.canvas if dialog.isVisible() else
                  window._panorama.view.viewport() if window._panorama.view.isVisible() else window._stage_pages)
        host = anchor.window()
        if self.progress_card.parentWidget() is not host:
            self.progress_card.setParent(host)
        self.progress_card.setFixedWidth(anchor.width())
        center = anchor.mapTo(host, anchor.rect().center())
        self.progress_anchor = center - self.progress_card.rect().center()
        self._position_card(self._entry.value)
        self.progress_card.show()
        self.progress_card.raise_()

    def _position_card(self, offset):
        if self.progress_active and hasattr(self, "progress_anchor"):
            host = self.progress_card.parentWidget()
            pos = self.progress_anchor + self.progress_offset + QtCore.QPoint(0, round(offset))
            self.progress_card.move(max(0, min(pos.x(), host.width()-self.progress_card.width())),
                                    max(0, min(pos.y(), host.height()-self.progress_card.height())))

    def eventFilter(self, obj, event):
        if obj is getattr(self, "progress_card", None):
            if event.type() in (QtCore.QEvent.Type.PaletteChange, QtCore.QEvent.Type.ApplicationPaletteChange):
                obj.graphicsEffect().setColor(QtGui.QColor(TOKENS["float_shadow"]))
            if event.type() == QtCore.QEvent.Type.MouseButtonPress and event.button() == QtCore.Qt.MouseButton.LeftButton:
                self.progress_offset += QtCore.QPoint(0, round(self._entry.value))
                self._entry.snap(0)
                self.drag_origin = event.globalPosition().toPoint() - obj.pos()
                obj.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
                return True
            if event.type() == QtCore.QEvent.Type.MouseMove and self.drag_origin is not None:
                self.progress_offset = event.globalPosition().toPoint() - self.drag_origin - self.progress_anchor
                self._place_progress()
                return True
            if event.type() == QtCore.QEvent.Type.MouseButtonRelease and self.drag_origin is not None:
                self.drag_origin = None
                obj.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
                return True
        return super().eventFilter(obj, event)

    def _hide_progress(self):
        self.tick.stop()
        self.progress_active = False
        self._entry.snap(0)
        self.progress_card.hide()
        self.drag_origin = None
        self.progress_card.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)

    def update_display(self):
        seconds = self.clock.elapsed() // 1000
        clock = f"{seconds//60:02d}:{seconds%60:02d}"
        if self.show_percent:
            value = self.total_progress.value()
            clock = f"{value}%　 {clock}"
        self.elapsed_label.setText(clock)
        self._place_progress()

    def show_progress(self, message, done, total, *, indeterminate=False, show_percent=False):
        if not self.tick.isActive() or self.progress_timeout.isActive():
            self.clock.start()
            self.tick.start()
        entering = not self.progress_active
        self.progress_timeout.stop()
        self.total_progress.resume_progress()
        self.phase_label.setText(message)
        self.show_percent = show_percent
        self.total_progress.setVisible(total > 0 or indeterminate)
        if indeterminate:
            self.total_progress.setRange(0, 0)
        if total > 0:
            self.total_progress.setRange(0, total)
            self.total_progress.setValue(done)
        self.progress_active = True
        if entering and not reduced_motion():
            self._entry.snap(4)
        self.update_display()
        if entering:
            if self.progress_card.isVisible():
                self._entry.move_to(0)
            else:
                self._entry.snap(0)

    def finish_progress(self, success, message="底图预览已完成"):
        if success:
            self.total_progress.show()
            self.phase_label.setText(message)
            self.total_progress.setRange(0, 100)
            self.total_progress.setValue(100)
            self.update_display()
            self.total_progress.complete()
            self.progress_timeout.start(1000)
        else:
            self.progress_timeout.stop()
            self._hide_progress()

