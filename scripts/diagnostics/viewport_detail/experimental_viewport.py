"""Opt-in adapter for testing native viewport detail on the existing Qt page."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

from PyQt6 import QtCore, QtGui, QtWidgets, sip
from meteor_align import desktop_stitch as stitch
from meteor_align.project import signature

from .optimized_loupe import ViewportRenderer


@dataclass(frozen=True)
class _Request:
    source_key: int
    context: tuple
    box: tuple


class _ZoomLocator(QtWidgets.QWidget):
    """Keep the saved overview at fit scale while a first native view loads."""

    def __init__(self, view):
        super().__init__(view.viewport())
        self.view = view
        self.target = QtCore.QRectF()
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    def locate(self, target):
        self.target = target
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self.view.backgroundBrush())
        image = self.view._source_image
        if image is None or image.isNull():
            return
        factor = min(self.width()/image.width(), self.height()/image.height())
        size = QtCore.QSizeF(image.width()*factor, image.height()*factor)
        frame = QtCore.QRectF(QtCore.QPointF(), size)
        frame.moveCenter(QtCore.QRectF(self.rect()).center())
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(frame, image)
        painter.setPen(QtGui.QPen(QtGui.QColor(242, 182, 92), 1))
        painter.drawRect(QtCore.QRectF(frame.left()+self.target.x()*frame.width(),
                                       frame.top()+self.target.y()*frame.height(),
                                       self.target.width()*frame.width(), self.target.height()*frame.height()))


def detail_to_item(composition, size, bounds):
    """Map export crop edges into the overview pixmap's local coordinates."""
    pto, crop, _, _, _ = stitch._composition_parts(composition)
    _, w, h, _ = stitch._panorama_fields(pto)
    (cw, ch), (x, y) = stitch._export_canvas(pto, crop, size)
    # Both axes use horizontal angular pitch; independently rounded crop and
    # canvas extents can move the two coordinate origins by a subpixel.
    pitch = w / cw
    sx = bounds.width() / (crop[1] - crop[0])
    sy = bounds.height() / (crop[3] - crop[2])
    tx = bounds.left() + sx * ((x - cw / 2) * pitch + w / 2 - crop[0])
    ty = bounds.top() + sy * ((y - ch / 2) * pitch + h / 2 - crop[2])
    return QtGui.QTransform(sx * pitch, 0, 0, sy * pitch, tx, ty)


class _RenderThread(QtCore.QThread):
    def __init__(self, request, generation, renderer, workdir, budget, parent):
        super().__init__(parent)
        self.request, self.generation, self.renderer = request, generation, renderer
        self.workdir, self.budget = workdir, budget
        self.image = None
        self.display_box = request.box
        self.error = ''
        self.measurements = {}

    def run(self):
        try:
            # Keep first-use OpenCL initialization off this latency-sensitive
            # preview path. This one-shot QThread owns its execution context.
            import cv2
            cv2.ocl.setUseOpenCL(False)
            if self.renderer is None:
                composition, size, paths = self.request.context
                self.renderer = ViewportRenderer(composition, size, paths)
            with TemporaryDirectory(dir=self.workdir) as temp:
                self.display_box, rgba = self.renderer.render(
                    Path(temp), self.request.box, self.isInterruptionRequested, self.budget,
                    observe=self.measurements.__setitem__, include_margin=True)
            if not (rgba[..., 3] == 255).all():
                rgba = self.renderer._crop_box(rgba, self.display_box, self.request.box)
                self.display_box = self.request.box
                if not (rgba[..., 3] == 255).all():
                    # QGraphicsItem alpha-over would retain base-image pixels there.
                    return
            h, w = rgba.shape[:2]
            self.image = QtGui.QImage(rgba.data, w, h, rgba.strides[0], QtGui.QImage.Format.Format_RGBA8888).copy()
        except Exception as error:
            self.error = str(error)


class ExperimentalViewportDetail(QtCore.QObject):
    """Attach only in the opt-in harness; resize, zoom and pan share one queue."""

    def __init__(self, view, get_context, workdir, budget, *, observe=lambda *args: None):
        super().__init__(view)
        self.view, self.get_context, self.workdir = view, get_context, workdir
        self.budget, self.observe = budget, observe
        self.generation = 0
        self.renderer = None
        self.renderer_context = None
        self.pending = False
        self.worker = None
        self.overlay = None
        self.displayed_request = None
        self.recent = OrderedDict()
        self.recent_bytes = 0
        self.recent_signatures = ()
        self.zoom_base = None
        self.base_source = None
        self.base_context = None
        self.base_ownership = None
        self.locator = _ZoomLocator(view)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._request_current)
        view.view_changed.connect(self.invalidate)
        view.zoom_changed.connect(self.invalidate)
        view.viewport_resized.connect(self.invalidate)
        view.installEventFilter(self)

    def eventFilter(self, _watched, event):
        if event.type() == QtCore.QEvent.Type.Hide:
            self.invalidate()
        return False

    def install_overview(self, identity, image):
        """Attach a prepared, same-seam display layer while still at fit."""
        context = self.get_context()
        source = self.view._pixmap
        if not self.view._fit or source is None or context is None or image.isNull():
            return False
        composition, size, paths = context
        expected = tuple(max(2, round(n * 3200 / max(size))) for n in size)
        if (image.width(), image.height()) != expected or not identity.matches(composition, size, paths):
            return False
        self._clear_base()
        self.zoom_base = self.view.scene().addPixmap(QtGui.QPixmap.fromImage(image))
        self.zoom_base.setParentItem(source)
        self.zoom_base.setZValue(.5)
        self.zoom_base.setTransformationMode(QtCore.Qt.TransformationMode.SmoothTransformation)
        self.zoom_base.hide()
        self.base_source = self.view._source_image.cacheKey()
        self.base_context = composition, tuple(size), tuple(paths)
        self.base_ownership = identity.ownership
        return True

    def _clear_base(self):
        if self.zoom_base is not None and not sip.isdeleted(self.zoom_base):
            self._set_base_visible(False)
            self.view.scene().removeItem(self.zoom_base)
        self.zoom_base = self.base_source = self.base_context = self.base_ownership = None
        self._remove_overlay()
        self.recent.clear()
        self.recent_bytes = 0

    def _set_base_visible(self, visible):
        # Draw exactly one overview, including at partially transparent edges.
        parent = self.zoom_base.parentItem()
        if parent is not None:
            parent.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemHasNoContents, visible)
        self.zoom_base.setVisible(visible)

    def _show_base(self, request):
        base = self.zoom_base
        if base is None or sip.isdeleted(base):
            return False
        if request is None:
            # Use the prepared overview on the first zoom step, including
            # intermediate views too wide to qualify for native detail.
            context = self.get_context()
            valid = (not self.view._fit and not self.view.frame_angle and self.view.isVisible()
                     and self.view._source_image is not None and context is not None
                     and self.view._source_image.cacheKey() == self.base_source
                     and (context[0], tuple(context[1]), tuple(context[2])) == self.base_context)
            if valid:
                image = base.pixmap()
                base.setTransform(detail_to_item(context[0], (image.width(), image.height()),
                                                 self.view._pixmap.boundingRect()))
            self._set_base_visible(valid)
            return False
        if self.base_source != request.source_key or self.base_context != request.context:
            self._clear_base()
            return False
        image = base.pixmap()
        base.setTransform(detail_to_item(request.context[0], (image.width(), image.height()),
                                         self.view._pixmap.boundingRect()))
        self._set_base_visible(True)
        return True

    def _remove_overlay(self):
        if self.overlay is not None and not sip.isdeleted(self.overlay):
            self.view.scene().removeItem(self.overlay)
        self.overlay = None
        self.displayed_request = None

    def _display(self, request, pixmap):
        if request == self.displayed_request and self.overlay is not None and not sip.isdeleted(self.overlay):
            return
        self._remove_overlay()
        source = self.view._pixmap
        composition, size, _ = request.context
        transform = detail_to_item(composition, size, source.boundingRect())
        transform.translate(*request.box[:2])
        item = self.view.scene().addPixmap(pixmap)
        item.setParentItem(source)
        item.setZValue(1)
        item.setTransform(transform)
        item.setTransformationMode(QtCore.Qt.TransformationMode.SmoothTransformation)
        self.overlay = item
        self.displayed_request = request

    def _restore_visible(self, request):
        """Keep genuine previously painted pixels in their panorama coordinates."""
        best, area = None, 0
        for saved in reversed(self.recent):
            if saved.source_key != request.source_key or saved.context != request.context:
                continue
            l, t, r, b = saved.box
            x, y, right, bottom = request.box
            common = max(0, min(r, right)-max(l, x)) * max(0, min(b, bottom)-max(t, y))
            if common > area:
                best, area = saved, common
        if best is None:
            self._remove_overlay()
            return False
        try:
            valid_sources = tuple(map(signature, request.context[2])) == self.recent_signatures
        except OSError:
            valid_sources = False
        if not valid_sources:
            self.recent.clear()
            self.recent_bytes = 0
            self._remove_overlay()
            return False
        self._display(best, self.recent[best])
        self.recent.move_to_end(best)
        return area == (request.box[2]-request.box[0]) * (request.box[3]-request.box[1])

    def invalidate(self, *_args):
        self.generation += 1
        self.timer.stop()
        self.pending = False
        if self.worker is not None:
            self.worker.requestInterruption()
        request = self.snapshot()
        has_base = self._show_base(request)
        if request is None:
            self.locator.hide()
            self._remove_overlay()
            return
        complete = self._restore_visible(request)
        if complete or has_base:
            self.locator.hide()
        else:
            source = self.view._pixmap
            bounds = source.boundingRect()
            area = source.mapFromScene(self.view.mapToScene(self.view.viewport().rect())).boundingRect()
            self.locator.locate(QtCore.QRectF(area.x()/bounds.width(), area.y()/bounds.height(),
                                              area.width()/bounds.width(), area.height()/bounds.height()))
        if not complete:
            self.timer.start()

    def snapshot(self):
        view, source = self.view, self.view._pixmap
        if source is None or view._fit or not view.isVisible() or view.frame_angle:
            return None
        context = self.get_context()
        if context is None:
            return None
        composition, (width, height), paths = context
        context = composition, (width, height), tuple(paths)
        bounds = source.boundingRect()
        viewport = source.mapFromScene(view.mapToScene(view.viewport().rect())).boundingRect()
        if viewport.width() < 1 or viewport.height() < 1:
            return None
        # Choose the existing render level only once base-image pixels are enlarged.
        screen_scale = view.viewport().width()*view.devicePixelRatioF()/viewport.width()
        if screen_scale < 1.3:
            return None
        transform = detail_to_item(composition, (width, height), bounds)
        inverse, valid = transform.inverted()
        if not valid:
            return None
        box = inverse.mapRect(viewport.intersected(bounds))
        # Project visible bounds outwards. The view can extend outside the image.
        x = max(0, floor(box.left()))
        y = max(0, floor(box.top()))
        r = min(width, ceil(box.right()))
        b = min(height, ceil(box.bottom()))
        if not (x < r and y < b) or max(r-x, b-y) > 1536:
            return None
        return _Request(view._source_image.cacheKey(), context, (x, y, r, b))

    def _request_current(self):
        if self.worker is not None:
            self.pending = True
            return
        request = self.snapshot()
        if request is None:
            return
        if request.context != self.renderer_context:
            self.renderer = None
            self.renderer_context = request.context
        self.worker = _RenderThread(request, self.generation, self.renderer, self.workdir, self.budget, self)
        self.observe('start', self.worker)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _finished(self):
        worker, self.worker = self.worker, None
        self.renderer = worker.renderer
        stale = (worker.generation != self.generation or worker.isInterruptionRequested()
                 or worker.request != self.snapshot())
        if stale:
            self.observe('discard', worker)
        elif worker.image is not None and (self.base_ownership is None
                                           or worker.renderer.ownership == self.base_ownership):
            pixmap = QtGui.QPixmap.fromImage(worker.image)
            display_request = replace(worker.request, box=worker.display_box)
            self._display(display_request, pixmap)
            self.locator.hide()
            self.recent_signatures = getattr(worker.renderer, 'signatures', ())
            previous = self.recent.pop(display_request, None)
            if previous is not None:
                self.recent_bytes -= previous.width() * previous.height() * 4
            self.recent[display_request] = pixmap
            self.recent_bytes += pixmap.width() * pixmap.height() * 4
            while self.recent_bytes > 24 * 1024 * 1024:
                _, oldest = self.recent.popitem(last=False)
                self.recent_bytes -= oldest.width() * oldest.height() * 4
            self.observe('publish', worker)
        else:
            self.locator.hide()
            self.observe('failed', worker)
        worker.deleteLater()
        if self.pending:
            self.pending = False
            self._request_current()

    def stop(self):
        self.invalidate()
        self.timer.stop()
        if self.worker is not None:
            self.worker.wait()
        self._clear_base()
        self.locator.hide()
