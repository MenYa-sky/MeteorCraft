"""Hold to inspect the original pixels of a fused desktop preview."""
from collections import OrderedDict
from math import floor

from PyQt6 import QtCore, QtGui, QtWidgets, sip

from meteorcraft_ui.viewport_detail import _RenderThread, _Request, detail_to_item


DEFAULT_DIAMETER = 320


def lens_geometry(point, viewport, diameter=DEFAULT_DIAMETER):
    """Fit a square beside the pointer, preferring the upper-right quadrant."""
    gap = 12
    x, y = point.x(), point.y()
    width, height = viewport.width(), viewport.height()
    extent = min(diameter, max(width-x, x)-gap, max(height-y, y)-gap)
    if extent < 1:
        return QtCore.QRect()
    left = x+gap if x+gap+extent <= width else x-gap-extent
    top = y-gap-extent if y >= extent+gap else y+gap
    return QtCore.QRect(left, top, extent, extent)


class _PreviewThread(_RenderThread):

    def run(self):
        try:
            if self.renderer is None:
                self.renderer = self.factory(*self.request.context)
            super().run()
        except (ValueError, OSError, RuntimeError) as error:
            self.error = str(error)


class _Lens(QtWidgets.QWidget):
    def __init__(self, host, owner):
        super().__init__(host)
        self.owner = owner
        self.image = QtGui.QImage()
        self.source = QtCore.QRectF()
        self.details = None
        self.loading = True
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        rect = QtCore.QRectF(self.rect())
        circle = QtGui.QPainterPath()
        circle.addEllipse(rect)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setClipPath(circle)
        painter.fillRect(rect, QtGui.QColor(18, 18, 18))
        painter.drawImage(rect, self.image, self.source)
        painter.setPen(QtGui.QPen(QtGui.QColor(210, 210, 210), 1))
        painter.drawEllipse(rect.adjusted(.5, .5, -.5, -.5))
        if self.loading:
            painter.setPen(QtCore.Qt.GlobalColor.white)
            painter.fillRect(rect.adjusted(0, rect.height()/2-12, 0, -rect.height()/2+12), QtGui.QColor(24,24,24,210))
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, "正在读取原片")
        painter.end()
        if self.details is not None:
            details, self.details = self.details, None
            self.owner.observe('paint', details)


class PressLoupe(QtCore.QObject):
    """Show two native output pixels per physical display pixel along each axis."""

    def __init__(self, view, get_context, renderer_factory, diameter=DEFAULT_DIAMETER, *,
                 get_project_path=lambda: None):
        super().__init__(view)
        self.view, self.surface = view, view.viewport()
        self.get_context, self.diameter = get_context, diameter
        self.get_project_path = get_project_path
        self.native_scale = .5
        self.renderer_factory = renderer_factory
        self.observe = lambda *args: None
        self.lens = _Lens(self.surface, self)
        self.worker = self.renderer = self.request = None
        self.center = self.circle = self.context = None
        self.held = self.closed = False
        self.generation = 0
        self.cache = OrderedDict()
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._start)
        self.anchor = None
        self.hold_timer = QtCore.QTimer(self)
        self.hold_timer.setSingleShot(True)
        self.hold_timer.setInterval(150)
        self.hold_timer.timeout.connect(self._held_still)
        self.view.view_changed.connect(self.release)
        self.view.image_replaced.connect(self.release)
        self.view.viewport_resized.connect(self.release)
        self.surface.installEventFilter(self)
        self.view.installEventFilter(self)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.stop)

    def eventFilter(self, obj, event):
        if self.closed:
            return False
        kind = event.type()
        if kind in (QtCore.QEvent.Type.Hide, QtCore.QEvent.Type.FocusOut, QtCore.QEvent.Type.Wheel, QtCore.QEvent.Type.UngrabMouse):
            self.release()
        if obj is self.surface:
            if kind == QtCore.QEvent.Type.MouseButtonPress and event.button() == QtCore.Qt.MouseButton.LeftButton:
                self.release()
                if self.get_context():
                    self.held = True
                    self.anchor = event.pos()
                    self.hold_timer.start()
            elif kind == QtCore.QEvent.Type.MouseMove and self.held:
                if (event.pos()-self.anchor).manhattanLength() >= QtWidgets.QApplication.startDragDistance():
                    self.release()
            elif kind == QtCore.QEvent.Type.MouseButtonRelease and event.button() == QtCore.Qt.MouseButton.LeftButton:
                self.release()
        # Let the existing graphics view receive the entire pan / wheel gesture.
        return False

    def _held_still(self):
        if self.held:
            self._point(self.anchor)

    def reset(self):
        self.release()
        self.context = self.renderer = None
        self.cache.clear()

    def _cancel(self):
        self.generation += 1
        self.timer.stop()
        if self.worker is not None:
            self.worker.requestInterruption()
        self.request = None
        self.lens.details = None

    def release(self):
        self.hold_timer.stop()
        self._cancel()
        self.held = False
        if not sip.isdeleted(self.lens):
            self.lens.hide()

    def _point(self, pos):
        self._cancel()
        ctx = self.get_context()
        pix = self.view._pixmap
        if not ctx or pix is None or self.view.frame_angle:
            self.lens.hide()
            return
        comp, size, paths = ctx
        context = comp, tuple(size), tuple(paths)
        if self.context != context:
            self.renderer = None
            self.cache.clear()
            self.context = context
        bounds = pix.boundingRect()
        transform = detail_to_item(comp, size, bounds)
        inv, ok = transform.inverted()
        pt = inv.map(pix.mapFromScene(self.view.mapToScene(pos)))
        cx, cy = floor(pt.x()), floor(pt.y())
        w, h = size
        placement = lens_geometry(pos, self.surface.size(), self.diameter)
        if placement.isEmpty():
            return
        physical = max(1, round(placement.width() * self.surface.devicePixelRatioF()))
        d = round(physical / self.native_scale)
        x, y = cx-d//2, cy-d//2
        if not ok or not (0 <= cx < w and 0 <= cy < h):
            self.lens.hide()
            return
        self.center, self.circle = (cx, cy), (x, y, x+d, y+d)
        self.lens.setGeometry(placement)
        image = self.view._source_image
        sampled = transform.mapRect(QtCore.QRectF(x,y,d,d))
        self.lens.loading = True
        self.lens.image = image
        self.lens.source = QtCore.QRectF(sampled.x()*image.width()/bounds.width(),
                                         sampled.y()*image.height()/bounds.height(),
                                         sampled.width()*image.width()/bounds.width(),
                                         sampled.height()*image.height()/bounds.height())
        self.lens.show()
        self.lens.raise_()
        self.lens.update()
        box = max(0, x), max(0, y), min(w, x+d), min(h, y+d)
        self.request = _Request(image.cacheKey(), context, box)
        self.timer.start(0)

    def _start(self):
        if not self.held or self.request is None or self.worker is not None:
            return
        entry = self.cache.get(self.circle)
        if entry is not None and self.renderer is not None:
            try:
                self.renderer._check_sources(lambda: False)
            except (ValueError, OSError):
                self.cache.clear()
                self.renderer = None
            else:
                self.cache.move_to_end(self.circle)
                self._display(entry, {}, True)
                return
        self.worker = _PreviewThread(self.request, self.generation, self.renderer, 350_000_000, self)
        self.worker.project_path = self.get_project_path()
        self.worker.factory = self.renderer_factory
        self.worker.finished.connect(self._finished)
        self.observe('start', dict(center=self.center, box=self.circle, render_box=self.request.box))
        self.worker.start()

    def _display(self, image, metrics, cached):
        self.lens.loading = False
        self.lens.image = image
        self.lens.source = QtCore.QRectF(image.rect())
        self.lens.details = dict(center=self.center, box=self.circle, render_box=self.request.box,
                                 cached=cached, metrics=metrics)
        self.lens.update()

    def _finished(self):
        worker, self.worker = self.worker, None
        current = self.held and self.request == worker.request and worker.generation == self.generation
        if current and not worker.isInterruptionRequested():
            self.renderer = worker.renderer
        if not current or worker.isInterruptionRequested():
            self.observe('discard', dict(generation=worker.generation, box=worker.request.box))
        elif worker.image is None:
            self.lens.hide()
            self.observe('failed', dict(error=worker.error, box=worker.request.box))
        else:
            context = self.get_context()
            if (not context or (context[0], tuple(context[1]), tuple(context[2])) != worker.request.context
                    or self.view._source_image is None or self.view._source_image.cacheKey() != self.request.source_key):
                self.release()
                worker.deleteLater()
                return
            x, y, right, bottom = self.circle
            left, top, _, _ = worker.display_box
            native = worker.image.copy(x-left, y-top, right-x, bottom-y)
            physical = round(native.width() * self.native_scale)
            image = native.scaled(physical, physical,
                                  QtCore.Qt.AspectRatioMode.IgnoreAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)
            self.cache[self.circle] = image
            while len(self.cache) > 16:
                self.cache.popitem(last=False)
            self._display(image, worker.measurements, bool(worker.measurements.get('view_cache')))
        worker.deleteLater()
        if self.held and not current and self.request is not None:
            self.timer.start(0)

    def stop(self):
        if self.closed:
            return
        self.closed = True
        if not sip.isdeleted(self.surface):
            self.surface.removeEventFilter(self)
            self.view.removeEventFilter(self)
        self.release()
        if self.worker is not None:
            self.worker.wait()
