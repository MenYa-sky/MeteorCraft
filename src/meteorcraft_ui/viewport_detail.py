"""Wheel-driven panorama detail for the visible desktop canvas."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from math import ceil, floor, log2
from contextlib import ExitStack, nullcontext
from pathlib import Path
from uuid import uuid4
from tempfile import TemporaryDirectory

from PyQt6 import QtCore, QtGui, QtWidgets, sip
from meteor_align import storage

from meteorcraft_ui.ui.motion import reduced_motion


@dataclass(frozen=True)
class _Request:
    source_key: int
    context: tuple
    box: tuple


def detail_to_item(composition, size, bounds):
    """Map export crop edges into the overview pixmap's local coordinates."""
    if composition is None:
        # External TIFF previews use one sampling pitch, centered on both grids.
        pitch = bounds.width() / size[0]
        return QtGui.QTransform(pitch, 0, 0, pitch, bounds.left(), bounds.center().y() - size[1]*pitch/2)
    from meteor_align import desktop_stitch as stitch
    from meteor_align.desktop_framing import unpack
    _, local = unpack(composition)
    if local:
        w, h = local["target"]["size"]
        pitch = w / size[0]
        return QtGui.QTransform(bounds.width()/w*pitch, 0, 0, bounds.height()/h*pitch,
                                bounds.left(), bounds.center().y()-bounds.height()/h*pitch*size[1]/2)
    from meteor_align import native29
    if native29.native(composition):
        pitch, _ = native29.grid(composition,size)
        w, h = native29.head(composition)['geometry'][4:6]
        sx, sy = bounds.width()/w*pitch, bounds.height()/h*pitch
        return QtGui.QTransform(sx,0,0,sy,bounds.center().x()-size[0]*sx/2,
                                bounds.center().y()-size[1]*sy/2)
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


class _RenderThread(QtCore.QObject):
    """Run Python work on a Python-owned thread; signal results to the UI."""
    finished = QtCore.pyqtSignal()

    def start(self):
        import threading
        self._thread = threading.Thread(target=self._invoke, name="DetailRender")
        self._thread.start()

    def _invoke(self):
        try:
            self.run()
        finally:
            self.finished.emit()

    def requestInterruption(self):
        self._interrupt.set()

    def isInterruptionRequested(self):
        return self._interrupt.is_set()

    def isRunning(self):
        return self._thread is not None and self._thread.is_alive()

    def wait(self, msecs=None):
        if self._thread is not None:
            self._thread.join(None if msecs is None else msecs / 1000.)
        return not self.isRunning()


    def __init__(self, request, generation, renderer, budget, parent):
        super().__init__(parent)
        import threading
        self._thread = None
        self._interrupt = threading.Event()
        self.request, self.generation, self.renderer = request, generation, renderer
        self.budget = budget
        self.project_path = None
        self.image = None
        self.display_box = request.box
        self.error = ''
        self.measurements = {}
        self.preview_seams = None
        self.renderer_factory = None
        self.inputs_current = lambda: True

    def run(self):
        try:
            # Keep first-use OpenCL initialization off this latency-sensitive
            # preview path. Each worker owns a separate execution context.
            import cv2
            cv2.ocl.setUseOpenCL(False)
            if self.renderer is None and self.renderer_factory is not None:
                self.renderer = self.renderer_factory(*self.request.context)
            if self.renderer is None and self.preview_seams is not None:
                self.renderer = self.preview_seams.renderer(*self.request.context)
            if self.renderer is None:
                from meteor_align import analysis_cache
                from meteor_align.viewport_renderer import ViewportRenderer
                composition, size, paths = self.request.context
                if not analysis_cache.location('panorama-seams', paths[0]).is_file():
                    self.error = "当前构图尚无可复用的全景接缝，显示普通预览。"
                    return
                from meteor_align.viewport_renderer import for_presentation
                self.renderer = for_presentation(composition,size,paths,
                    lambda raw,dims,inputs: ViewportRenderer(raw,dims,inputs,cached_seams_only=True))
            with ExitStack() as stack:
                budget = self.budget
                attempt = None
                if self.request.context[0] is not None:
                    from meteor_align.desktop_stitch import composition_input_bytes
                    budget += composition_input_bytes(self.request.context[0])
                    attempt = storage.cache_dir('viewport-detail') / uuid4().hex
                    attempt = storage.reserve_preview_work(stack, attempt, budget, self.project_path)
                    attempt.mkdir()
                    stack.callback(attempt.rmdir)
                left, top, right, bottom = self.request.box
                from meteor_align.partitioned_panorama import CORE
                for y in range(top, bottom, CORE):
                    for x in range(left, right, CORE):
                        box = x, y, min(right, x+CORE), min(bottom, y+CORE)
                        with TemporaryDirectory(dir=attempt) if attempt is not None else nullcontext() as temp:
                            bounds, tile = self.renderer.render(
                                Path(temp) if temp is not None else None, box, self.isInterruptionRequested, budget,
                                observe=self.measurements.__setitem__, include_margin=True)
                        if box == self.request.box:
                            self.display_box, rgba = bounds, tile
                        else:
                            if x == left and y == top:
                                import numpy as np
                                rgba = np.empty((bottom-top, right-left, 4), np.uint8)
                            rgba[y-top:box[3]-top, x-left:box[2]-left] = self.renderer._crop_box(tile, bounds, box)
            if not self.inputs_current():
                raise ValueError("预览素材已变化。")
            h, w = rgba.shape[:2]
            self.image = QtGui.QImage(rgba.data, w, h, rgba.strides[0], QtGui.QImage.Format.Format_RGBA8888).copy()
        except Exception as error:
            self.error = str(error)


class _DetailPixmap(QtWidgets.QGraphicsPixmapItem):
    """Replace the underlying overview, including transparent edges of the tile."""

    def __init__(self, pixmap, source, view):
        super().__init__(pixmap, source)
        self.view = view

    def paint(self, painter, option, widget=None):
        clip = self.boundingRect()
        to_device = painter.deviceTransform()
        if to_device.type().value <= QtGui.QTransform.TransformationType.TxScale.value:
            to_item, valid = to_device.inverted()
            if valid:
                rect = to_device.mapRect(clip)
                left, top = ceil(rect.left()), ceil(rect.top())
                right, bottom = floor(rect.right()), floor(rect.bottom())
                if right <= left or bottom <= top:
                    return
                clip = to_item.mapRect(
                    QtCore.QRectF(left, top, right - left, bottom - top)
                )

        painter.save()
        try:
            painter.setClipRect(clip, QtCore.Qt.ClipOperation.IntersectClip)
            painter.save()
            try:
                if self.view._viewport_checker:
                    painter.resetTransform()
                    painter.fillRect(self.view.viewport().rect(), self.view._checker)
                else:
                    to_scene, valid = self.sceneTransform().inverted()
                    if valid:
                        painter.setWorldTransform(to_scene, True)
                        painter.fillRect(self.sceneBoundingRect(), self.view._checker)
            finally:
                painter.restore()
            super().paint(painter, option, widget)
        finally:
            painter.restore()


class _DetailWaitHint(QtWidgets.QWidget):
    text = "正在加载高清细节…"

    def __init__(self, surface):
        super().__init__(surface)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setAccessibleName(self.text)
        self.clock = QtCore.QElapsedTimer()
        self.spinner = QtCore.QTimer(self)
        self.spinner.setInterval(32)
        self.spinner.timeout.connect(lambda: self.update(self.ring_bounds))
        self.hide()

    def present(self):
        surface = self.parentWidget()
        width = self.fontMetrics().horizontalAdvance(self.text) + 44
        height = max(30, self.fontMetrics().height() + 10)
        if surface.width() < width or surface.height() < height + 16:
            return
        self.setGeometry((surface.width() - width) // 2, 16, width, height)
        self.ring_bounds = QtCore.QRect(9, (height - 18) // 2, 18, 18)
        self.clock.start()
        self.show()
        self.raise_()
        if not reduced_motion():
            self.spinner.start()

    def hideEvent(self, event):
        self.spinner.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(26, 26, 26, 220))
        painter.drawRoundedRect(QtCore.QRectF(self.rect()), 8, 8)
        ring = QtCore.QRectF(self.ring_bounds.adjusted(2, 2, -2, -2))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.setPen(QtGui.QPen(QtGui.QColor(108, 108, 108), 1.6))
        painter.drawEllipse(ring)
        painter.setPen(QtGui.QPen(QtGui.QColor(242, 180, 96), 1.8, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
        painter.drawArc(ring, -int(self.clock.elapsed() % 1100 * 5760 / 1100), 105 * 16)
        painter.setPen(QtGui.QColor(242, 242, 242))
        painter.drawText(self.rect().adjusted(33, 0, -8, 0), QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft, self.text)


class ViewportDetail(QtCore.QObject):
    status_hint = QtCore.pyqtSignal(str)
    detail_error = QtCore.pyqtSignal(str)

    def __init__(self, view, get_context, enabled, *, get_seams=lambda: None, minimum_scale=1.3,
                 get_project_path=lambda: None):
        super().__init__(view)
        self.view, self.get_context, self.enabled = view, get_context, enabled
        self.minimum_scale = minimum_scale
        self.get_seams = get_seams
        self.get_project_path = get_project_path
        self.renderer_factory = None
        self.cached_inputs_current = lambda: True
        self.surface = view.viewport()
        if hasattr(view, "original_requested"):
            view.original_requested.connect(self.arm)
        self.closed = False
        self.armed = False
        self.dragging = False
        self.observe = lambda *args: None
        self.generation = 0
        self.renderer = self.renderer_context = self.worker = None
        self.overlay = self.displayed_request = None
        self.pending = False
        self.recent = OrderedDict()
        self.recent_bytes = 0
        self.recent_signatures = ()
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._request_current)
        self.wait_hint = _DetailWaitHint(self.surface)
        self.wait_delay = QtCore.QTimer(self)
        self.wait_delay.setSingleShot(True)
        self.wait_delay.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.wait_delay.setInterval(500)
        self.wait_delay.timeout.connect(self._show_wait_hint)
        self.surface.installEventFilter(self)
        view.installEventFilter(self)
        view.view_changed.connect(self.invalidate)
        view.zoom_changed.connect(self.invalidate)
        view.viewport_resized.connect(self.invalidate)

    def eventFilter(self, watched, event):
        if self.closed or sip.isdeleted(self.view):
            return False
        if event.type() == QtCore.QEvent.Type.Wheel and watched is self.surface:
            self.arm()
            self._clear_wait_hint()
            if self.armed and (self.timer.isActive() or self.worker is not None or self.pending):
                self.wait_delay.start()
        elif watched is self.surface and event.type() in (
                QtCore.QEvent.Type.MouseButtonPress, QtCore.QEvent.Type.MouseButtonRelease):
            if event.button() == QtCore.Qt.MouseButton.LeftButton and self.armed:
                self.dragging = event.type() == QtCore.QEvent.Type.MouseButtonPress
                self.invalidate()
        elif event.type() == QtCore.QEvent.Type.Hide and watched is self.view:
            self.reset()
        return False

    def arm(self):
        self.armed = self.enabled and not self.closed

    def reset(self):
        self.armed = False
        self.dragging = False
        self.invalidate()
        self.recent.clear()
        self.recent_bytes = 0
        self.renderer = self.renderer_context = None

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.reset()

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
        item = _DetailPixmap(pixmap, source, self.view)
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
            from meteor_align.project import signature
            valid_sources = tuple(map(signature, request.context[2])) == self.recent_signatures
        except OSError:
            valid_sources = False
        if not valid_sources or not self.cached_inputs_current():
            self.recent.clear()
            self.recent_bytes = 0
            self._remove_overlay()
            return False
        self._display(best, self.recent[best])
        self.recent.move_to_end(best)
        return area == (request.box[2]-request.box[0]) * (request.box[3]-request.box[1])

    def _clear_wait_hint(self):
        self.wait_delay.stop()
        if not sip.isdeleted(self.wait_hint):
            self.wait_hint.hide()

    def _show_wait_hint(self):
        if self.closed or self.dragging:
            return
        request = self.snapshot()
        worker = self.worker
        if request is not None and (self.pending or (
                worker is not None and worker.generation == self.generation and worker.request == request
                and worker.isRunning() and not worker.isInterruptionRequested())):
            self.wait_hint.present()

    def invalidate(self, *_args):
        self.generation += 1
        self.timer.stop()
        self._clear_wait_hint()
        self.pending = False
        if self.worker is not None:
            self.worker.requestInterruption()
        request = self.snapshot()
        if request is None:
            had_detail = self.displayed_request is not None or self.armed
            self._remove_overlay()
            if had_detail and not self.closed and self.view._fit:
                self.status_hint.emit("")
                self.detail_error.emit("")
            return
        if self._restore_visible(request):
            self.detail_error.emit("")
        elif not self.dragging:
            self.timer.start()
            self.wait_delay.start()

    def snapshot(self):
        view, source = self.view, self.view._pixmap
        if not self.armed or not self.enabled or source is None or view._fit or not view.isVisible() or getattr(view, "frame_angle", 0):
            return None
        context = self.get_context()
        if context is None:
            return None
        composition, (width, height), paths = context
        bounds = source.boundingRect()
        if composition is None and width == bounds.width() and height == bounds.height():
            return None  # The external overview already contains every native pixel.
        viewport = source.mapFromScene(view.mapToScene(view.viewport().rect())).boundingRect()
        if viewport.width() < 1 or viewport.height() < 1:
            return None
        # Choose the existing render level only once base-image pixels are enlarged.
        screen_scale = view.viewport().width()*view.devicePixelRatioF()/viewport.width()
        if min(width, height) < 2 or not paths:
            return None
        # Match the displayed zoom after DPI conversion. A native stop must never
        # round *down* to the previous binary preview level, even on portrait grids.
        sy = view.viewport().height() * view.devicePixelRatioF() / viewport.height()
        native_scale = max(screen_scale * bounds.width() / width, sy * bounds.height() / height)
        if max(screen_scale, sy) <= 1:
            return None
        if native_scale < .995 - 1e-9:
            if screen_scale < self.minimum_scale:
                return None
            # Keep the existing discrete levels and cache keys at lower zoom.
            target = max(bounds.width(), bounds.height()) * 2**max(1, round(log2(screen_scale)))
            factor = min(1., target / max(width, height))
            width, height = max(2, round(width*factor)), max(2, round(height*factor))
        context = composition, (width, height), tuple(paths)
        try:
            transform = detail_to_item(composition, (width, height), bounds)
        except (ValueError, TypeError, ArithmeticError):
            return None
        inverse, valid = transform.inverted()
        if not valid:
            return None
        box = inverse.mapRect(viewport.intersected(bounds))
        # Project visible bounds outwards. The view can extend outside the image.
        x = max(0, floor(box.left()))
        y = max(0, floor(box.top()))
        r = min(width, ceil(box.right()))
        b = min(height, ceil(box.bottom()))
        if not (x < r and y < b):
            return None
        image = getattr(view, "_source_image", None)
        key = image.cacheKey() if image is not None else source.pixmap().cacheKey()
        return _Request(key, context, (x, y, r, b))

    def _request_current(self):
        if self.closed:return
        if self.worker is not None:
            self.pending = True
            return
        request = self.snapshot()
        if request is None:
            return
        if request.context != self.renderer_context:
            self.renderer = None
            self.renderer_context = request.context
        self.worker = _RenderThread(request, self.generation, self.renderer, 350_000_000, self)
        self.worker.project_path = self.get_project_path()
        self.detail_error.emit("")
        self.worker.renderer_factory = self.renderer_factory
        self.worker.inputs_current = self.cached_inputs_current
        seams = self.get_seams()
        if seams is not None and seams.owners is not None:
            self.worker.preview_seams = seams
        self.observe('start', self.worker)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _finished(self):
        worker = self.worker
        if worker is None:
            return
        if hasattr(worker,"wait"):
            worker.wait()
        self.worker = None
        try:
            if not self.closed:
                self._consume(worker)
        finally:
            worker.deleteLater()
            if self.pending and not self.closed:
                self.pending = False
                self._request_current()

    def _consume(self,worker):
        if worker.request.context == self.renderer_context and worker.renderer_factory == self.renderer_factory:
            self.renderer = worker.renderer
        stale = (worker.generation != self.generation or worker.isInterruptionRequested()
                 or worker.request != self.snapshot())
        if not stale and worker.image is not None and not self.cached_inputs_current():
            worker.error = "预览素材已变化，显示普通预览。"
            worker.image = None
        if stale:
            self.observe('discard', worker)
        elif worker.image is not None:
            pixmap = QtGui.QPixmap.fromImage(worker.image)
            display_request = replace(worker.request, box=worker.display_box)
            self._display(display_request, pixmap)
            self.recent_signatures = getattr(worker.renderer, 'signatures', ())
            previous = self.recent.pop(display_request, None)
            if previous is not None:
                self.recent_bytes -= previous.width() * previous.height() * 4
            self.recent[display_request] = pixmap
            self.recent_bytes += pixmap.width() * pixmap.height() * 4
            while self.recent_bytes > 24 * 1024 * 1024:
                _, oldest = self.recent.popitem(last=False)
                self.recent_bytes -= oldest.width() * oldest.height() * 4
            self.detail_error.emit("")
            self.observe('publish', worker)
            self.status_hint.emit("已从原片补绘当前视区。")
        else:
            self._remove_overlay()
            self.detail_error.emit(worker.error or "当前区域无法补绘")
            self.status_hint.emit(worker.error or "当前视区包含未覆盖区域，显示普通预览。")
            self.observe('failed', worker)
        if worker.generation == self.generation:
            self._clear_wait_hint()

    def stop(self):
        if self.closed:
            return
        self.closed = True
        if not sip.isdeleted(self.surface):
            self.surface.removeEventFilter(self)
        if not sip.isdeleted(self.view):
            self.view.removeEventFilter(self)
            self.view.view_changed.disconnect(self.invalidate)
            self.view.zoom_changed.disconnect(self.invalidate)
            self.view.viewport_resized.disconnect(self.invalidate)
        self.set_enabled(False)
        if self.worker is not None:
            self.worker.wait()
