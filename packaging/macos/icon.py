"""Render the existing app icon at Finder icon resolutions."""
import io
import sys
from PIL import Image
from PyQt5.QtCore import QByteArray, QBuffer, QIODevice, Qt
from PyQt5.QtGui import QGuiApplication, QImage, QPainter
from PyQt5.QtSvg import QSvgRenderer

app = QGuiApplication([])
svg = QSvgRenderer("src/meteorcraft_ui/assets/meteorcraft-icon.svg")
if not svg.isValid():
    raise ValueError("Invalid MeteorCraft icon")
image = QImage(1024, 1024, QImage.Format_ARGB32)
image.fill(Qt.transparent)
painter = QPainter(image)
svg.render(painter)
painter.end()
data = QByteArray()
buffer = QBuffer(data)
buffer.open(QIODevice.WriteOnly)
image.save(buffer, "PNG")
Image.open(io.BytesIO(bytes(data))).save(sys.argv[1], format="ICNS")
