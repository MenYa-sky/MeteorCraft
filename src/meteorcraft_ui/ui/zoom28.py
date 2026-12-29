"""P27. Keep the wheel's image anchor at subpixel precision in the isolated viewer."""
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtWidgets import QGraphicsView
from meteorcraft_ui.ui.panorama import PreviewImageView as BaseView


class PreviewImageView(BaseView):
    original_requested = pyqtSignal()
    _sequence = None

    def original_pixels(self):
        self._sequence = None
        if self._pixmap is not None:
            self.original_requested.emit()
        super().original_pixels()

    def _wheel_state(self, pos, bars):
        return (pos, self._pixmap, tuple(self._source_size or ()), self.devicePixelRatioF(),
                self.viewport().size(), self.transform(), self._fit,
                tuple((b.minimum(), b.value(), b.maximum()) for b in bars))

    def _scrolled(self):
        if not self._changing_view:
            self._sequence = None
        super()._scrolled()

    def mousePressEvent(self, event):
        self._sequence = None
        super().mousePressEvent(event)

    def fit_image(self):
        self._sequence = None
        super().fit_image()

    def set_image(self, image):
        self._sequence = None
        super().set_image(image)

    def zoom(self, factor):
        self._sequence = None
        super().zoom(factor)

    def wheelEvent(self, event):
        angle = event.angleDelta().y()
        prev, self._sequence = self._sequence, None
        if not angle:
            event.ignore()
            return
        if (self._pixmap is None or event.buttons() or
                self.transformationAnchor() != QGraphicsView.ViewportAnchor.AnchorUnderMouse or self.isRightToLeft()):
            return super().wheelEvent(event)
        event.accept()
        step = 1 if angle > 0 else -1
        pos = QPointF(event.position())
        bars = self.horizontalScrollBar(), self.verticalScrollBar()
        same = prev is not None and self._wheel_state(pos, bars) == prev[0]
        if same:
            _, anchor, start, steps = prev
        else:
            inv, ok = self.viewportTransform().inverted()
            if not ok:
                return
            anchor, start, steps = inv.map(pos), self.transform(), 0
        steps += step
        transform = type(start)(start)
        if steps:
            ratio = 1.2 ** steps
            transform.scale(ratio, ratio)
        if not .001 <= transform.m11() * self.devicePixelRatioF() * self._preview_scale() <= 8:
            if same:
                self._sequence = prev
            return
        # Wheel positions and bars are logical. Only the zoom limits use physical pixels.
        # Round once at the Qt scrollbar, never feed its rounding back into the next zoom.
        self._fit = False
        self._changing_view = True
        old = self.transformationAnchor()
        try:
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
            self.setTransform(transform)
            self._scrollbars(fit=False)
            diff = self.viewportTransform().map(anchor) - pos
            for bar, offset in zip(bars, (diff.x(), diff.y())):
                target = round(bar.value() + offset)
                bar.setValue(target)
            # A limit can move the anchor temporarily. Retain its scene position so
            # reversing the same gesture can recover it without accumulating drift.
            self._sequence = self._wheel_state(pos, bars), anchor, start, steps
            self._show_zoom()
        finally:
            self.setTransformationAnchor(old)
            self._changing_view = False
        self.view_changed.emit()
