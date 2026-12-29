"""Review the target panorama at the location of a retained meteor."""
import cv2
import numpy as np
import tifffile
from PyQt6 import QtCore, QtGui, QtWidgets

from meteor_align import target_sky
from meteor_align.display_color import display_pixels, is_linear_srgb
from meteor_align.image_input import associated_alpha, normalize


class SkyPatch(QtWidgets.QLabel):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(440, 340)
        self.previous = None

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.previous = None
            self.draw(event.pos())

    def mouseMoveEvent(self, event):
        if event.buttons() & QtCore.Qt.MouseButton.LeftButton:
            self.draw(event.pos())

    def draw(self, pos):
        pix = self.pixmap()
        if pix is None:
            return
        l,t,r,b = self.editor.box
        x = pos.x() - (self.width()-pix.width())//2
        y = pos.y() - (self.height()-pix.height())//2
        if not (0 <= x < pix.width() and 0 <= y < pix.height()):
            self.previous = None
            return
        point = (l + x*(r-l)//pix.width(), t + y*(b-t)//pix.height())
        for data, color in ((self.editor.matte, self.editor.paint_color.currentData()), (self.editor.flags, 0)):
            cv2.line(data, self.previous or point, point, color, self.editor.brush.value())
        self.previous = point
        self.editor.paint_patch()


class SkyMaskReview(QtWidgets.QDialog):
    def __init__(self, project, parent):
        super().__init__(parent)
        self.setWindowTitle("修正流星落点的天空遮罩")
        meta = project["meteorcraft_ui"]
        self.base = meta["selected_reference"]
        self.matte = target_sky.load_mask(project)
        flags = target_sky.review_flags(self.base, meta["target_sky_mask"])
        self.automatic = flags is not None
        self.flags = flags if self.automatic else np.zeros_like(self.matte)
        with tifffile.TiffFile(self.base["image"]) as image:
            page = image.pages[0]
            icc = page.tags.get(34675)
            pixels = normalize(page.asarray(), associated=associated_alpha(page))
            self.rgb = display_pixels(pixels, is_linear_srgb(page), icc.value if icc else None)[...,:3]
        self.places = target_sky.review_regions(project, self.flags, include_clear=True)
        if not self.places:
            raise ValueError("请先采用至少一条流星，再修正其落点的遮罩。")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("红色为前景，黄色为待核对边界。对照底图，可直接在图上修正。"))
        self.select = QtWidgets.QComboBox()
        for i,(name,(l,t,r,b)) in enumerate(self.places):
            state = "待复核" if self.flags[t:b,l:r].any() else "可检查"
            self.select.addItem(f"{i+1} · {name}（{state}）")
        layout.addWidget(self.select)
        self.patch = SkyPatch(self)
        layout.addWidget(self.patch,1)
        bar = QtWidgets.QHBoxLayout()
        self.overlay = QtWidgets.QCheckBox("显示遮罩")
        self.overlay.setChecked(True)
        bar.addWidget(self.overlay)
        self.paint_color = QtWidgets.QComboBox()
        self.paint_color.addItem("涂为前景", 0)
        self.paint_color.addItem("涂为天空", 255)
        bar.addWidget(self.paint_color)
        self.brush = QtWidgets.QSpinBox()
        self.brush.setRange(1,40)
        self.brush.setValue(3)
        self.brush.setSuffix(" px")
        bar.addWidget(self.brush)
        layout.addLayout(bar)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.select.currentIndexChanged.connect(self.paint_patch)
        self.overlay.toggled.connect(self.paint_patch)
        self.paint_patch()

    def paint_patch(self):
        _,(l,t,r,b) = self.places[self.select.currentIndex()]
        h,w = self.flags.shape
        self.box = max(0,l-12),max(0,t-12),min(w,r+12),min(h,b+12)
        x,y,right,bottom = self.box
        roi = np.s_[y:bottom,x:right]
        rgb = self.rgb[roi].copy(order="C")
        if self.overlay.isChecked():
            for mask,color in ((self.matte[roi]<128,[200,45,45]), (self.flags[roi]>0,[240,190,55])):
                rgb[mask] = .64*rgb[mask]+.36*np.asarray(color)
        image = QtGui.QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QtGui.QImage.Format.Format_RGB888)
        self.patch.setPixmap(QtGui.QPixmap.fromImage(image).scaled(440,340,QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                                                  QtCore.Qt.TransformationMode.FastTransformation))
