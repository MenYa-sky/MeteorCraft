"""Review and edit a meteor outline in original TIFF pixel coordinates."""
from meteor_align.i18n import tr
from copy import deepcopy

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as W

from meteor_align.display_color import display_pixels, embedded_profile, tiff_is_linear_srgb
from meteor_align.detail_cache import read_window
from ..application.manual import validate_polygon
from .workflow_motion import confirm_review


class Vertex(W.QGraphicsEllipseItem):
    def __init__(self, point, changed):
        super().__init__(-3,-3,6,6)
        self.changed = changed
        self.setFlag(self.ItemIsMovable)
        self.setFlag(self.ItemIgnoresTransformations)
        self.setFlag(self.ItemSendsGeometryChanges)
        self.setBrush(QtGui.QColor("#ffad42"))
        self.setZValue(2)
        self.setPos(point)

    def itemChange(self, change, value):
        result = super().itemChange(change,value)
        if change == self.ItemPositionHasChanged and self.scene():
            self.changed()
        return result


class CandidateEditor(W.QWidget):
    def __init__(self, source, parent=None, *, candidate_id=""):
        super().__init__(parent)
        self.rows = deepcopy(source["stitch_alignment"].get("candidates",[]))
        self.size = source["stitch_alignment"]["camera"]["size"]
        self.path = source["path"]
        self.index = -1
        self.handles = []
        layout = W.QVBoxLayout(self)
        bar = W.QHBoxLayout()
        self.choice = W.QComboBox()
        self.choice.addItems([row["id"] for row in self.rows])
        bar.addWidget(self.choice)
        for title, decision in ((tr("保留"),"accepted"),(tr("排除"),"rejected"),(tr("待确认"),"pending")):
            button = W.QPushButton(title)
            button.clicked.connect(lambda _, value=decision: self.decide(value))
            bar.addWidget(button)
        layout.addLayout(bar)
        self.status = W.QLabel()
        layout.addWidget(self.status)
        self.scene = W.QGraphicsScene(self)
        self.view = W.QGraphicsView(self.scene)
        self.view.setRenderHint(QtGui.QPainter.Antialiasing)
        layout.addWidget(self.view)
        if self.rows:
            index = self.choice.findText(candidate_id) if candidate_id else 0
            if index < 0:
                raise ValueError(tr("轨迹已变化，请重新打开检查窗口。"))
            self.choice.setCurrentIndex(index)
            self.select(index)
        else:
            self.status.setText(tr("当前照片没有轨迹候选。"))
        self.choice.currentIndexChanged.connect(self.select)

    def select(self,index):
        if index < 0:
            return
        self.index = index
        row = self.rows[index]
        points = np.array(row.get("outline",row["source"]))
        radius = max(25, .35*np.ptp(points,axis=0).max())
        self.origin = np.maximum(0,np.floor(points.min(axis=0)-radius)).astype(int)
        end = np.minimum(self.size,np.ceil(points.max(axis=0)+radius+1)).astype(int)
        crop = read_window(self.path, (*self.origin, *end))
        rgb = np.ascontiguousarray(display_pixels(crop,tiff_is_linear_srgb(self.path),embedded_profile(self.path)))
        image = QtGui.QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],
                             QtGui.QImage.Format_RGBA8888 if rgb.shape[2] == 4 else QtGui.QImage.Format_RGB888).copy()
        self.handles = []
        self.scene.clear()
        self.scene.addPixmap(QtGui.QPixmap.fromImage(image))
        self.border = self.scene.addPolygon(QtGui.QPolygonF(),QtGui.QPen(QtGui.QColor("#ff75b5"),.7))
        self.ends = [self.scene.addSimpleText(name) for name in (tr("端点 1"), tr("端点 2"))]
        for text in self.ends:
            text.setBrush(QtGui.QColor("#fff5b5"))
            text.setFlag(text.ItemIgnoresTransformations)
            text.setZValue(2)
            text.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.handles = [Vertex(QtCore.QPointF(*point),self.edited) for point in points-self.origin]
        for handle in self.handles:
            self.scene.addItem(handle)
        self.scene.setSceneRect(QtCore.QRectF(image.rect()))
        self.redraw()
        self.fit()

    def fit(self):
        if self.rows:
            self.view.fitInView(self.scene.sceneRect(),QtCore.Qt.KeepAspectRatio)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.fit()

    def showEvent(self,event):
        super().showEvent(event)
        self.fit()

    def redraw(self):
        points = [h.pos() for h in self.handles]
        self.border.setPolygon(QtGui.QPolygonF(points))
        mid = len(points)//2
        for text, (a,b) in zip(self.ends, ((points[0],points[-1]),(points[mid-1],points[mid]))):
            text.setPos((a+b)*.5 + QtCore.QPointF(1,2))
        state = self.rows[self.index].get("decision","pending")
        self.status.setText({"pending":tr("待确认"),"accepted":tr("已保留"),"rejected":tr("已排除")}[state]
                            +tr("　拖动边界顶点可调整两端及宽度。"))

    def edited(self):
        row = self.rows[self.index]
        row["outline"] = [[float(h.x()+self.origin[0]),float(h.y()+self.origin[1])] for h in self.handles]
        row["decision"] = "pending"
        self.redraw()

    def decide(self, decision):
        if self.index >= 0 and self.rows[self.index].get("decision", "pending") != decision:
            self.rows[self.index]["decision"] = decision
            self.redraw()
            confirm_review(self.status)

    def decisions(self):
        for row in self.rows:
            validate_polygon(row.get("outline",row["source"]),self.size)
        return self.rows
