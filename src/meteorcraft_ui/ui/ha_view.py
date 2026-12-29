"""Hα image inspection and manual pixel correspondences."""

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QTransform
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QPushButton, QVBoxLayout

from .ha_jobs import HaJob
from .motion import highlight
from .panorama import ImageView
from .zoom28 import PreviewImageView
from .theme import TOKENS
from .widgets import label


def qimage(array):
    array = np.ascontiguousarray(array, dtype=np.uint8)
    height, width = array.shape[:2]
    format_ = (QImage.Format.Format_Grayscale8 if array.ndim == 2 else
               QImage.Format.Format_RGBA8888 if array.shape[2] == 4 else QImage.Format.Format_RGB888)
    return QImage(array.data, width, height, array.strides[0], format_).copy()


def image_point(x, y, size):
    return [round(x * (size[0] - 1), 3), round(y * (size[1] - 1), 3)]


class HaCanvas(PreviewImageView):
    def __init__(self):
        super().__init__(selectable=True, viewport_checker=True)
        self._coverage_paths = []
        self._background_samples = []

    def set_overview(self, pixmap, source_size, *, keep_position=False):
        self._source_size = source_size
        if keep_position and self._pixmap is not None and self.sceneRect().size().toSize() == pixmap.size():
            self._pixmap.setPixmap(pixmap)
            return
        self.set_image(pixmap.toImage())
        self.fit_image()

    def set_background_samples(self, points, size):
        self._background_samples = [(x / max(1, size[0] - 1), y / max(1, size[1] - 1))
                                    for x, y in points if 0 <= x < size[0] and 0 <= y < size[1]] if size else []
        self.viewport().update()

    def coverage_contains(self, point, size):
        x, y = point
        normalized = QPointF((x + .5) / size[0], (y + .5) / size[1])
        return any(path.contains(normalized) for path in self._coverage_paths)

    def set_coverage_outlines(self, groups, size):
        self._coverage_paths = []
        if size:
            width, height = size
            for outlines, bbox in groups:
                path = QPainterPath()
                if outlines:
                    for outline in outlines:
                        points = [((min(max(x, 0), width - 1) + .5) / width,
                                   (min(max(y, 0), height - 1) + .5) / height) for x, y in outline]
                        path.moveTo(*points[0])
                        for point in points[1:]:
                            path.lineTo(*point)
                        path.closeSubpath()
                else:
                    x0, y0, x1, y1 = bbox
                    left, right = (min(max(x, 0), width) / width for x in (x0, x1))
                    top, bottom = (min(max(y, 0), height) / height for y in (y0, y1))
                    if left < right and top < bottom:
                        path.addRect(left, top, right - left, bottom - top)
                self._coverage_paths.append(path)
        self.viewport().update()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self._pixmap is None or not (self._coverage_paths or self._background_samples):
            return
        bounds = self._pixmap.boundingRect()
        transform = QTransform.fromScale(bounds.width(), bounds.height())
        colors = ("canvas_run", "canvas_outline", "canvas_error")
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        edge = QPen(QColor(TOKENS["canvas"]), 3)
        edge.setCosmetic(True)
        for index, path in enumerate(self._coverage_paths):
            mapped = transform.map(path)
            pen = QPen(QColor(TOKENS[colors[index % len(colors)]]), 1.5)
            pen.setCosmetic(True)
            painter.setPen(edge)
            painter.drawPath(mapped)
            painter.setPen(pen)
            painter.drawPath(mapped)
        painter.resetTransform()
        for x, y in self._background_samples:
            mark = self.mapFromScene(QPointF(.5 + x * (bounds.width() - 1), .5 + y * (bounds.height() - 1)))
            painter.setPen(edge)
            painter.drawEllipse(mark, 5, 5)
            painter.setPen(QPen(QColor(TOKENS["canvas_accent"]), 1.5))
            painter.drawEllipse(mark, 5, 5)
        painter.restore()


class PairView(ImageView):
    def __init__(self, size, image, name):
        super().__init__(selectable=True, viewport_checker=True)
        self.size_px = size
        self.points = []
        self._overview = qimage(image)
        self.region = None
        self.setAccessibleName(name)
        self.set_image(self._overview)

    def show_region(self, image, region):
        self.region = region
        self.set_image(qimage(image))
        self.fit_image()

    def show_overview(self):
        self.region = None
        self.set_image(self._overview)
        self.fit_image()

    def point_at(self, x, y):
        if self.region is None:
            return image_point(x, y, self.size_px)
        left, top, right, bottom = self.region
        u, v = image_point(x, y, (right - left, bottom - top))
        return [left + u, top + v]

    def show_points(self, pairs):
        self.points = pairs
        self.viewport().update()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if not self.points or self._pixmap is None:
            return
        bounds = self._pixmap.boundingRect()
        left, top, right, bottom = self.region or (0, 0, *self.size_px)
        marks = [self.mapFromScene(QPointF(
            .5 + (x - left) * (bounds.width() - 1) / max(1, right - left - 1),
            .5 + (y - top) * (bounds.height() - 1) / max(1, bottom - top - 1),
        )) if left <= x < right and top <= y < bottom else None for x, y in self.points]
        painter.save()
        painter.resetTransform()
        painter.setPen(QPen(QColor(TOKENS["canvas_accent"]), 1.5))
        for index, mark in enumerate(marks, 1):
            if mark is not None:
                painter.drawEllipse(mark, 5, 5)
                painter.drawText(mark.x() + 7, mark.y() - 4, str(index))
        painter.restore()


class ManualPairsDialog(QDialog):
    MIN_PAIRS = 8

    def __init__(self, parent, source, source_size, target, target_size, pairs, read_region, *, files_dir=None):
        super().__init__(parent)
        self.setWindowTitle("手工对应星点")
        if parent is None:
            self.resize(960, 550)
        else:
            self.resize(min(960, parent.window().width()), min(550, parent.window().height()))
        self.pairs = list(pairs)
        self._pending = None
        self._job = None
        self._reject_after_job = False
        self._read_region = read_region
        self._files_dir = files_dir
        self._views = {}
        self._titles = {}
        self._overview_buttons = {}
        layout = QVBoxLayout(self)
        self.instructions = label(wrap=True)
        layout.addWidget(self.instructions)
        row = QHBoxLayout()
        for kind, title, size, image in (("ha", "Hα 原图", source_size, source),
                                         ("base", "固定底图", target_size, target)):
            column = QVBoxLayout()
            self._titles[kind] = label(title, "groupTitle")
            column.addWidget(self._titles[kind])
            view = PairView(size, image, title)
            column.addWidget(view, 1)
            fit = QPushButton("适应画面")
            fit.clicked.connect(view.fit_image)
            overview = QPushButton("返回总览")
            overview.clicked.connect(lambda checked=False, pane=view: self._restore_overview(pane))
            actions = QHBoxLayout()
            actions.addStretch()
            actions.addWidget(overview)
            actions.addWidget(fit)
            column.addLayout(actions)
            row.addLayout(column, 1)
            self._views[kind] = view
            self._overview_buttons[kind] = overview
        layout.addLayout(row, 1)
        self.source, self.target = self._views["ha"], self._views["base"]
        self.source.point_selected.connect(self._source_point)
        self.target.point_selected.connect(self._target_point)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.apply.setText("用对应点重试")
        self.apply.setProperty("role", "primary")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.undo = buttons.addButton("撤销上一点", QDialogButtonBox.ButtonRole.ActionRole)
        self.undo.clicked.connect(self._undo)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()

    def _source_point(self, x, y):
        point = self.source.point_at(x, y)
        if self.source.region is None:
            if self.target.region is not None:
                self.target.show_overview()
            self._open_region("ha", point)
            return
        self._pending = point
        self.source.show_overview()
        self._refresh()
        highlight(self._titles["base"])

    def _target_point(self, x, y):
        if self._pending is not None:
            point = self.target.point_at(x, y)
            if self.target.region is None:
                self._open_region("base", point)
                return
            self.pairs.append({"source": self._pending, "target": point})
            self._pending = None
            self.target.show_overview()
            self._refresh()
            highlight(self._titles["ha"])

    def _restore_overview(self, view):
        view.show_overview()
        self._refresh()

    def _open_region(self, kind, point):
        if self._job is not None:
            return
        self._job = job = HaJob(self, lambda cancelled, report: self._read_region(kind, point, cancelled), self._files_dir)
        job.finished.connect(lambda: self._region_finished(job, kind))
        self._refresh()
        job.start()

    def _region_finished(self, job, kind):
        self._job = None
        job.deleteLater()
        if self._reject_after_job:
            super().reject()
            return
        if job.result is not None:
            self._views[kind].show_region(*job.result)
        self._refresh()
        if job.error:
            self.instructions.setText(job.error)

    def reject(self):
        if self._job is not None:
            self._reject_after_job = True
            self._job.cancel.set()
            self.instructions.setText("正在取消原像素读取…")
        else:
            super().reject()

    def closeEvent(self, event):
        if self._job is not None:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)

    def _undo(self):
        if self._pending is not None:
            self._pending = None
            self.target.show_overview()
        elif self.pairs:
            self.pairs.pop()
        self._refresh()

    def _refresh(self):
        source = [pair["source"] for pair in self.pairs]
        if self._pending is not None:
            source.append(self._pending)
        self.source.show_points(source)
        self.target.show_points([pair["target"] for pair in self.pairs])
        if self._job is not None:
            action = "正在读取局部原像素"
        elif self.source.region is not None:
            action = "在左侧原像素局部点击星心"
        elif self.target.region is not None:
            action = "在右侧原像素局部点击同一星心"
        elif self._pending is not None:
            action = "在右侧总览点击同一颗星附近"
        else:
            action = "先在左侧总览点击一颗星附近"
        self.instructions.setText(f"已选 {len(self.pairs)} 对。{action}。至少选择 {self.MIN_PAIRS} 对分散星点。")
        idle = self._job is None
        for kind, view in self._views.items():
            view.setEnabled(idle)
            self._overview_buttons[kind].setEnabled(idle and view.region is not None)
        self.apply.setEnabled(idle and len(self.pairs) >= self.MIN_PAIRS and self._pending is None
                              and self.source.region is None)
        self.undo.setEnabled(idle and bool(source))
