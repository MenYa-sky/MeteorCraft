"""Visible thumbnails only. Cache display pixels in RAM, never in the project."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from weakref import WeakSet

from PyQt6 import sip
from PyQt6.QtCore import QObject, QEvent, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QLabel


def decode(key, cancelled=None):
    from processing import stamp
    from tiles import bounded_thumbnail
    path = Path(key[0])
    try:
        if tuple(stamp(path)) == key:
            image = bounded_thumbnail(path, (328, 180), cancelled=cancelled)
            if tuple(stamp(path)) == key:
                return image
    except Exception:
        # Full viewer reports decoding errors. Keep a failed thumbnail blank.
        pass
    return QImage()


class _Cache(QObject):
    done = pyqtSignal(object, object)

    def __init__(self, app):
        super().__init__(app)
        self.ready = OrderedDict()
        self.pending = OrderedDict()
        from threading import Event
        self.closing = Event()
        self.active = set()
        self.retry = QTimer(self)
        self.retry.setSingleShot(True)
        self.retry.timeout.connect(self.pump)
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="visible-thumb")
        self.done.connect(self.finish, Qt.ConnectionType.QueuedConnection)
        app.aboutToQuit.connect(self.stop)

    def stop(self):
        self.closing.set()
        self.retry.stop()
        self.pending.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def request(self, target):
        key = target.key
        if key in self.ready:
            self.ready.move_to_end(key)
            target.apply(self.ready[key])
            return
        self.pending.setdefault(key, WeakSet()).add(target)
        if not self.retry.isActive():
            self.pump()

    def pump(self):
        while not self.closing.is_set() and len(self.active) < 2:
            key = next((k for k in self.pending if k not in self.active), None)
            if key is None:
                break
            visible = next((t for t in self.pending[key] if not sip.isdeleted(t) and t.visible()), None)
            if visible is None:
                del self.pending[key]
                continue
            # Don't compete with the current TIFF for cold disk reads. A
            # single timer also wakes the queue after a cancelled/failed read.
            from background_classification import foreground_reading
            if foreground_reading(visible.parent().window()):
                if not self.retry.isActive():
                    self.retry.start(80)
                return
            self.active.add(key)
            self.pool.submit(decode, key, self.closing.is_set).add_done_callback(partial(self.notify, key))

    def notify(self, key, future):
        if not self.closing.is_set() and not future.cancelled() and not sip.isdeleted(self):
            self.done.emit(key, future.result())

    def finish(self, key, image):
        self.active.discard(key)
        pixmap = self.ready[key] = QPixmap.fromImage(image)
        if len(self.ready) > 128:
            self.ready.popitem(last=False)
        for target in list(self.pending.pop(key, ())):
            if not sip.isdeleted(target):
                target.apply(pixmap)
        self.pump()


class Deferred:
    def __init__(self, photo, transform=None):
        self.key = tuple(photo["stamp"])
        self.transform = transform


class _Target(QObject):
    def __init__(self, widget, request):
        super().__init__(widget)
        self.key = request.key
        self.transform = request.transform
        widget.installEventFilter(self)

    def visible(self):
        return not sip.isdeleted(self) and self.parent().isVisible() and not self.parent().visibleRegion().isEmpty()

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.Paint:
            app = QApplication.instance()
            if not hasattr(app, "_thumbs85"):
                app._thumbs85 = _Cache(app)
            app._thumbs85.request(self)
        return False

    def apply(self, pixmap):
        widget = self.parent()
        if widget._thumb_target is not self:
            return
        widget.removeEventFilter(self)
        if self.transform and not pixmap.isNull():
            pixmap = self.transform(pixmap)
        if isinstance(widget, QLabel):
            widget.setPixmap(pixmap)
        else:
            widget.pixmap = pixmap
        widget._thumb_target = None
        self.deleteLater()
        widget.update()


def bind(widget, picture):
    """Attach to a QLabel or a custom card with a pixmap attribute."""
    previous = getattr(widget, "_thumb_target", None)
    if previous is not None:
        widget.removeEventFilter(previous)
        previous.deleteLater()
        widget._thumb_target = None
    if isinstance(picture, Deferred):
        widget._thumb_target = _Target(widget, picture)
        picture = QPixmap()
    if isinstance(widget, QLabel):
        widget.setPixmap(picture)
    else:
        widget.pixmap = picture
