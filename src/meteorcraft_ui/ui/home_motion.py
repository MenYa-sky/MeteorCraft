"""One opening registration of the two plates in the existing brand artwork."""

from xml.dom import minidom

from PyQt6.QtCore import QByteArray, QEasingCurve, QEvent, QPointF, QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QIcon, QPainter
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QApplication, QGraphicsDropShadowEffect, QGraphicsEffect, QLabel, QWidget

from . import motion


def _plate_renderers(asset):
    # Keep the original viewBox, transforms and referenced SVG definitions in
    # every layer. Rendering a named QtSvg element alone would fit its own bounds.
    renderers = []
    original = minidom.parse(str(asset))
    for layer in ("tile", "back-print", "sky-print", "meteor", "panorama"):
        document = original.cloneNode(deep=True)
        for group in list(document.getElementsByTagName("g")):
            key = group.getAttribute("id")
            if key in ("tile", "back-print", "sky-print", "meteor", "panorama") and key != layer:
                group.parentNode.removeChild(group)
        renderers.append(QSvgRenderer(QByteArray(document.toxml(encoding="UTF-8"))))
        document.unlink()
    original.unlink()
    return renderers


class _RiseIn:
    """Keep hit areas and layout fixed while painting the short upward reveal."""
    amount = 1.0
    rise = 10.0

    def set_amount(self, amount):
        if self.amount != amount:
            bounds_changed = (self.amount == 1) != (amount == 1)
            self.amount = amount
            if bounds_changed:
                self.updateBoundingRect()
            self.update()

    def boundingRectFor(self, rect):
        bounds = super().boundingRectFor(rect)
        return bounds if self.amount == 1 else bounds.adjusted(0, 0, 0, self.rise)

    def draw(self, painter):
        if self.amount <= 0:
            return
        if self.amount >= 1:
            return self._draw_content(painter)
        painter.save()
        painter.setOpacity(painter.opacity() * self.amount)
        painter.translate(0, self.rise * (1 - self.amount))
        self._draw_content(painter)
        painter.restore()


class HomeCardShadow(_RiseIn, QGraphicsDropShadowEffect):
    """The tile uses this same shadow for its opening, hover and press."""

    def _draw_content(self, painter):
        QGraphicsDropShadowEffect.draw(self, painter)


class _LabelEntrance(_RiseIn, QGraphicsEffect):
    def _draw_content(self, painter):
        # Composite only the label. Qt's direct drawSource path may bypass the
        # painter's opacity when the widget has an opaque system text palette.
        pixmap, origin = self.sourcePixmap(Qt.CoordinateSystem.LogicalCoordinates, QGraphicsEffect.PixmapPadMode.NoPad)
        painter.drawPixmap(QPointF(origin), pixmap)


def _portion(time, start, end):
    return max(0.0, min(1.0, (time - start) / (end - start)))


class _OpeningIcon(QWidget):
    def __init__(self, host, layers, shadow):
        super().__init__(host)
        self.layers = layers
        self.assembly = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        shade = QGraphicsDropShadowEffect(self)
        shade.setColor(shadow.color())
        shade.setOffset(shadow.offset())
        shade.setBlurRadius(shadow.blurRadius())
        self.setGraphicsEffect(shade)

    def place(self, rect, assembly):
        geometry = rect.toAlignedRect()
        self.bounds = rect.translated(-geometry.x(), -geometry.y())
        self.assembly = assembly
        self.setGeometry(geometry)
        self.update()

    def paintEvent(self, event):
        tile, back, sky, meteor, ridge = self.layers
        bounds = self.bounds
        painter = QPainter(self)
        tile.render(painter, bounds)
        offset = bounds.height() * (1 - _portion(self.assembly, 0, .76)) ** 3
        back.render(painter, bounds.translated(0, .04 * offset))
        upper = bounds.translated(0, -.034 * offset)
        sky.render(painter, upper)
        trail = _portion(self.assembly, .48, 1)
        if trail:
            painter.save()
            if trail < 1:
                painter.setClipRect(QRectF(bounds.x(), bounds.y(), bounds.width() * (.19 + .76 * trail),
                                           bounds.height()))
            meteor.render(painter, upper)
            painter.restore()
        ridge.render(painter, upper)


class HomeBrand(QLabel):
    _seen = False
    _duration = 1530

    def __init__(self, asset):
        super().__init__()
        self.setFixedSize(68, 68)
        self.setPixmap(QIcon(str(asset)).pixmap(68, 68))
        self._asset = asset
        self._layers = ()
        self._opening = None
        self._entrances = []
        self._content = ()
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(self._duration)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(float(self._duration))
        self._animation.valueChanged.connect(self._advance)
        self._animation.finished.connect(self._finish)

    def bind_content(self, title, subtitle, new, open_project, foot):
        # The heading starts once the lower edge of the traveling icon clears it.
        self._content = ((title, 1050), (subtitle, 1090), (new, 1130), (open_project, 1160), (foot, 1190))

    def showEvent(self, event):
        super().showEvent(event)
        if HomeBrand._seen:
            return
        HomeBrand._seen = True
        if motion.reduced_motion() or not self._asset.is_file():
            return
        self._layers = _plate_renderers(self._asset)
        host = self.parentWidget()
        self._opening = _OpeningIcon(host, self._layers, self.graphicsEffect())
        for widget, start in self._content:
            effect = widget.graphicsEffect()
            if effect is None:
                effect = _LabelEntrance(widget)
                widget.setGraphicsEffect(effect)
            self._entrances.append((widget, effect, start))
        self._advance(0)
        self._opening.show()
        self._opening.raise_()
        QApplication.instance().installEventFilter(self)
        self._animation.start()

    def _advance(self, time):
        if self._opening is None:
            return
        host = self.parentWidget()
        destination = QRectF(self.geometry())
        size = max(destination.width(), min(960., min(host.width(), host.height()) * .52))
        travel = QEasingCurve(QEasingCurve.Type.InOutCubic).valueForProgress(_portion(time, 650, 1190))
        side = size + (destination.width() - size) * travel
        center = QRectF(host.rect()).center() * (1 - travel) + destination.center() * travel
        self._opening.place(QRectF(center.x() - side/2, center.y() - side/2, side, side),
                            _portion(time, 0, 640))
        for _, effect, start in self._entrances:
            progress = _portion(time, start, start + 340)
            effect.set_amount(1 - (1 - progress) ** 3)

    def eventFilter(self, watched, event):
        if (event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride)
                and isinstance(watched, QWidget) and watched.window() is self.window()):
            self._finish()
        return False

    def _finish(self):
        if self._opening is None:
            return
        self._animation.stop()
        QApplication.instance().removeEventFilter(self)
        self._opening.hide()
        self._opening.deleteLater()
        self._opening = None
        self._layers = ()
        for widget, effect, _ in self._entrances:
            if isinstance(effect, _LabelEntrance):
                widget.setGraphicsEffect(None)
            else:
                effect.set_amount(1)
        self._entrances.clear()
        self.update()

    def hideEvent(self, event):
        self._finish()
        super().hideEvent(event)

    def paintEvent(self, event):
        if self._opening is None:
            super().paintEvent(event)
