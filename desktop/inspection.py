"""Temporary read-only photo browser, independent of the active project."""
from localization import tr
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QIcon, QPixmap, QColorSpace, QImage
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QListWidget, QListWidgetItem,
                             QAbstractItemView, QListView, QHBoxLayout, QPushButton)
from art import icon


class Inspection:
    def __init__(self, window):
        self.window = window
        self.left, self.right, self.tray = QWidget(), QWidget(), QWidget()
        self.rows = self.make_list(self.left, f'照片列表     {len(window.files)}')
        self.strip = self.make_list(self.tray, '只读序列     ·     ← / → 切换照片')
        self.strip.setViewMode(QListView.ViewMode.IconMode)
        self.strip.setFlow(QListView.Flow.LeftToRight)
        self.strip.setMovement(QListView.Movement.Static)
        self.strip.setWrapping(False)
        self.strip.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.strip.setIconSize(QSize(126, 64))
        self.strip.setGridSize(QSize(145, 92))
        self.strip.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        empty = icon('pic', 32, '#787c84')
        self.indices = {path:i for i,path in enumerate(window.files)}
        for i, path in enumerate(window.files):
            name = f'{i+1:02d}   {path.name}'
            row = QListWidgetItem(name, self.rows)
            card = QListWidgetItem(window.previews.get(path, empty), path.name, self.strip)
            card.setSizeHint(QSize(141, 90))
            for item in (row, card):
                item.setToolTip(str(path))
        for view in (self.rows, self.strip):
            view.itemClicked.connect(lambda item: window.select_file(item.listWidget().row(item)))

        layout = QVBoxLayout(self.right)
        layout.setContentsMargins(15, 12, 15, 12)
        layout.setSpacing(10)
        heading = self.text(layout, '照片信息')
        heading.setStyleSheet('font-weight:600;')
        self.preview = self.text(layout)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setFixedHeight(104)
        self.preview.setStyleSheet('background:#161719;')
        self.name = self.text(layout)
        self.name.setWordWrap(True)
        self.name.setStyleSheet('font-size:13px;font-weight:600;')
        self.detail = self.text(layout)
        self.detail.setWordWrap(True)
        self.status = self.text(layout)
        self.status.setWordWrap(True)
        self.status.setStyleSheet('color:#efb96b')
        layout.addStretch()
        tools = QHBoxLayout()
        for title, scale in [('适应窗口', 0), ('原像素', 100)]:
            b = QPushButton(title)
            b.clicked.connect(lambda _, v=scale: window.set_zoom(v))
            tools.addWidget(b)
        layout.addLayout(tools)
        self.sync()

    @staticmethod
    def text(layout, value=''):
        label = QLabel(value)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setMinimumWidth(0)
        layout.addWidget(label)
        return label

    def make_list(self, box, title):
        layout = QVBoxLayout(box)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(0)
        heading = self.text(layout, title)
        heading.setStyleSheet('font-weight:600;padding-left:10px;')
        heading.setFixedHeight(32)
        view = QListWidget()
        view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        view.setUniformItemSizes(True)
        view.setStyleSheet("""
            QListWidget {background:transparent;border:0;outline:none;}
            QListWidget::item {padding:6px;border:1px solid transparent;color:#bfc1c5;}
            QListWidget::item:hover {background:#303236;}
            QListWidget::item:selected {background:#393a3e;color:white;border-color:#ff725b;}
        """)
        layout.addWidget(view)
        return view

    def thumbnail(self, src):
        w = self.window
        if src.path not in w.previews or w.preview_uids.get(src.path) != src.uid:
            thumb = src.overview.scaled(192, 104, Qt.AspectRatioMode.KeepAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation)
            thumb = thumb.convertedToColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb),
                                                QImage.Format.Format_RGB32)
            w.previews[src.path] = QIcon(QPixmap.fromImage(thumb))
            w.preview_uids[src.path] = src.uid
            if src.path in self.indices:
                self.strip.item(self.indices[src.path]).setIcon(w.previews[src.path])
        return w.previews[src.path]

    def sync(self):
        w = self.window
        c = w.canvas
        loader = c.loader
        src = loader.source
        for view in (self.rows, self.strip):
            if view.currentRow() != w.file_index:
                view.setCurrentRow(w.file_index)
                view.scrollToItem(view.currentItem())
        if src:
            picture = self.thumbnail(src)
            self.preview.setPixmap(picture.pixmap(192, 104))
            self.name.setText(src.path.name)
            self.name.setToolTip(str(src.path))
            self.detail.setText(tr(f'{src.width} × {src.height}    ·    {src.bits} 位\n\n{src.profile_label}'))
        else:
            self.name.setText('尚未显示照片')
        if loader.problem:
            self.status.setText(tr(f'{c.file_path.name} 读取失败\n{loader.problem}'))
        elif loader.loading:
            self.status.setText(tr('正在读取  ' + c.file_path.name))
        else:
            self.status.setText('')
