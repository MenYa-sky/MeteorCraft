"""Batch purpose chooser shared by both import buttons."""
import sys

from PyQt5.QtCore import QEvent, Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout

from .theme import TOKENS
from .motion import PanelEntranceShadow
from .widgets import HomeTile, frame, label


class _PurposeTile(HomeTile):
    glyph_size = 20


class ImportMaterialsDialog(QDialog):
    purpose_chosen = pyqtSignal(str)

    def __init__(self, purpose, parent):
        super().__init__(parent, Qt.Dialog | Qt.FramelessWindowHint)
        self.setWindowTitle("导入素材")
        self.setObjectName("importMaterialsDialog")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowModality(Qt.ApplicationModal if sys.platform == "darwin" else Qt.WindowModal)
        outer = QVBoxLayout(self)
        if sys.platform == "darwin":
            outer.setContentsMargins(0, 0, 0, 0)
            self.setFixedSize(640, 320)
        else:
            outer.setContentsMargins(32, 20, 32, 40)
        panel = frame("importMaterialsPanel")
        panel.setFixedSize(640, 320)
        shadow = PanelEntranceShadow(panel)
        shadow.setBlurRadius(32)
        shadow.setOffset(0, 12)
        shadow.setColor(QColor(TOKENS["float_shadow"]))
        panel.setGraphicsEffect(shadow)
        self._panel_shadow = shadow
        outer.addWidget(panel)
        body = QVBoxLayout(panel)
        body.setContentsMargins(24, 24, 24, 24)
        body.setSpacing(0)
        heading = QHBoxLayout()
        heading.addWidget(label("导入素材", "tileTitle"), 1)
        close = QPushButton("×")
        close.setObjectName("importClose")
        close.setAccessibleName("关闭")
        close.setFixedSize(28, 28)
        close.setAutoDefault(False)
        close.clicked.connect(self.reject)
        heading.addWidget(close)
        body.addLayout(heading)
        body.addWidget(label("选择这批照片的用途", "caption"))
        body.addSpacing(20)
        cards = QHBoxLayout()
        cards.setSpacing(10)
        self.choices = {}
        for key, glyph, title, description in (
            ("base", "panorama", "底图照片", "拼接星空与地景"),
            ("ha", "ha", "Hα 照片", "对齐并叠加红色星云"),
            ("meteor", "meteors", "流星照片", "检测并合成流星轨迹"),
        ):
            card = _PurposeTile(glyph, title, description, width=190, height=148, lift_on_focus=False)
            card.clicked.connect(lambda checked=False, value=key: self._choose(value))
            cards.addWidget(card)
            self.choices[key] = card
        body.addLayout(cards)
        body.addStretch()
        footer = QHBoxLayout()
        footer.addWidget(label("8／16 位 TIFF · Hα 支持灰度及 RGB · 原片只读", "homeFoot"), 1)
        cancel = QPushButton("取消")
        cancel.setAutoDefault(False)
        cancel.setFixedHeight(32)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        body.addLayout(footer)
        self.initial_card = self.choices.get(purpose, self.choices["base"])

    def event(self, event):
        if event.type() in (QEvent.PaletteChange, QEvent.ApplicationPaletteChange):
            if hasattr(self, "_panel_shadow"):
                self._panel_shadow.setColor(QColor(TOKENS["float_shadow"]))
        return super().event(event)

    def showEvent(self, event):
        super().showEvent(event)
        self.move(self.parentWidget().frameGeometry().center() - self.rect().center())
        self.initial_card.setFocus(Qt.OtherFocusReason)
        self._panel_shadow.play()

    def hideEvent(self, event):
        self._panel_shadow.finish()
        super().hideEvent(event)

    def _choose(self, purpose):
        self.accept()
        self.purpose_chosen.emit(purpose)
