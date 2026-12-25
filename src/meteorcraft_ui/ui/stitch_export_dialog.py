"""Output settings for the current panorama composition."""
from meteor_align.i18n import tr
from pathlib import Path
import shutil

from PyQt5.QtCore import QLocale, Qt
from PyQt5.QtGui import QColor, QFont, QIcon, QIntValidator, QPixmap
from PyQt5.QtWidgets import (
    QColorDialog, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLayout, QLineEdit, QPushButton, QVBoxLayout,
)

from meteor_align.desktop_stitch import export_requirements, export_size
from meteor_align.panorama_output import DEFAULTS, normalize

from .motion import highlight


class StitchExportDialog(QDialog):
    def __init__(self, native_size, parent=None, *, composition=None, default_directory=None, source_profile_name=None, pair_plan=None):
        super().__init__(parent)
        self._native_size = tuple(native_size)
        self._composition = composition
        self._default_directory = Path(default_directory) if default_directory else None
        self.work_parent = None
        self._background = QColor(DEFAULTS["background"])
        self._pair_plan = pair_plan
        self.setWindowTitle(tr("正式导出流星双图") if pair_plan else tr("导出全景图"))
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 20)
        layout.setSpacing(16)
        layout.setSizeConstraint(QLayout.SetFixedSize)

        card = QFrame()
        card.setObjectName("group")
        card.setMinimumWidth(392)
        self._form = QGridLayout(card)
        self._labels = {}
        self._form.setColumnMinimumWidth(0, 88)
        self._form.setColumnStretch(1, 1)
        self._form.setContentsMargins(16, 14, 16, 16)
        self._form.setHorizontalSpacing(18)
        self._form.setVerticalSpacing(10)
        layout.addWidget(card)

        number_font = QFont(self.font())
        number_font.setFamilies(["Cascadia Mono", "Consolas"])

        self.scale = QComboBox()
        for label, percent in (("25%", 25), ("50%", 50), (tr("100%（原尺寸）"), 100), (tr("自定义宽度"), None)):
            self.scale.addItem(label, percent)
        self.scale.setCurrentIndex(self.scale.findData(DEFAULTS["percent"]))
        self._add_row(tr("输出比例"), self.scale)

        self.width_edit = QLineEdit(str(self._native_size[0]))
        self.width_edit.setFont(number_font)
        self.width_edit.setAccessibleName(tr("自定义宽度（像素）"))
        width_validator = QIntValidator(2, 2_147_483_647, self.width_edit)
        width_locale = QLocale.c()
        width_locale.setNumberOptions(QLocale.RejectGroupSeparator)
        width_validator.setLocale(width_locale)
        self.width_edit.setValidator(width_validator)
        self._add_row(tr("宽度（像素）"), self.width_edit)

        self.dimensions = QLabel()
        self.dimensions.setFont(number_font)
        self._add_row(tr("输出尺寸"), self.dimensions)
        self.work_drive = QComboBox()
        self.work_drive.addItem(tr("跟随最终保存目录"), None)
        self.work_drive.addItem(tr("选择其他工作目录…"), "browse")
        self.work_drive.activated.connect(self._select_workspace)
        self._add_row(tr("临时工作盘"), self.work_drive)
        self.capacity_hint = QLabel()
        self.capacity_hint.setWordWrap(True)
        self._add_row(tr("工作空间"), self.capacity_hint)

        self.format = QComboBox()
        for label, fmt in (("TIFF", "tiff"), (tr("PNG（8 位）"), "png"), (tr("JPEG（8 位）"), "jpeg")):
            self.format.addItem(label, fmt)
        self.format.setCurrentIndex(self.format.findData(DEFAULTS["format"]))
        self._add_row(tr("文件格式"), self.format)

        self.depth = QComboBox()
        for bits in (16, 8):
            self.depth.addItem(tr("{bits} 位", bits=bits), bits)
        self.depth.setCurrentIndex(self.depth.findData(DEFAULTS["bits"]))
        self._add_row(tr("位深"), self.depth)

        self.color = QComboBox()
        label = tr("与原片一致")
        if source_profile_name:
            name = source_profile_name.replace("Adobe RGB (1998)", "Adobe RGB 1998")
            label += tr("（{name}）", name=name)
        self.color.addItem(label, "source")
        self.color.addItem(tr("sRGB（网页与分享）"), "srgb")
        self.color.setCurrentIndex(self.color.findData(DEFAULTS["color"]))
        self._add_row(tr("输出色彩空间"), self.color)

        self.acceleration = QComboBox()
        self.acceleration.addItem(tr("自动"), "auto")
        self.acceleration.addItem(tr("仅 CPU"), "cpu")
        self._add_row(tr("色彩转换加速"), self.acceleration)

        self.quality = QDoubleSpinBox()
        self.quality.setDecimals(0)
        self.quality.setProperty("role", "panoramaValue")
        self.quality.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.quality.setFont(number_font)
        self.quality.setRange(1, 100)
        self.quality.setValue(DEFAULTS["quality"])
        self.quality.setMinimumHeight(30)
        self._add_row(tr("JPEG 质量"), self.quality)

        self.background_button = QPushButton()
        self.background_button.setFont(number_font)
        self.background_button.setAutoDefault(False)
        self.background_button.clicked.connect(self._choose_background)
        self._update_background()
        self._add_row(tr("透明区背景"), self.background_button)

        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton(tr("取消"))
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        self.next_button = QPushButton(tr("选择保存位置…"))
        self.next_button.setProperty("role", "primary")
        self.next_button.setDefault(True)
        self.next_button.clicked.connect(self.accept)
        actions.addWidget(cancel)
        actions.addWidget(self.next_button)
        layout.addLayout(actions)

        if pair_plan:
            for field, value in ((self.format, "tiff"), (self.depth, 16), (self.color, "source")):
                field.setCurrentIndex(field.findData(value))
                field.setEnabled(False)
            self.format.setItemText(self.format.currentIndex(), "BigTIFF · LZW")
            self.next_button.setText(tr("开始导出"))
            self._add_row(tr("保存目录"), QLabel(str(self._default_directory)))

        self.scale.currentIndexChanged.connect(self._update_size)
        self.scale.activated.connect(self._focus_custom_width)
        self.width_edit.textChanged.connect(self._update_size)
        self.format.currentIndexChanged.connect(self._update_format)
        self.depth.currentIndexChanged.connect(self._update_format)
        self.color.currentIndexChanged.connect(self._update_format)
        self._update_size()
        self._update_format()
        self.scale.setFocus()

    def _add_row(self, name, field):
        label = QLabel(name)
        label.setBuddy(field)
        row = len(self._labels)
        self._labels[field] = label
        self._form.addWidget(label, row, 0)
        self._form.addWidget(field, row, 1)

    def _show_row(self, field, show):
        newly_exposed = show and field.isHidden() and self.isVisible()
        self._labels[field].setVisible(show)
        field.setVisible(show)
        if newly_exposed:
            highlight(field)

    def _select_workspace(self, index):
        value = self.work_drive.itemData(index)
        if value == "browse":
            folder = QFileDialog.getExistingDirectory(self, tr("选择正式导出临时工作目录"),
                                                      str(self.work_parent or self._default_directory or ""))
            if folder:
                self.work_parent = Path(folder)
                if self.work_drive.count() == 3:
                    self.work_drive.removeItem(1)
                self.work_drive.insertItem(1, folder, folder)
        else:
            self.work_parent = Path(value) if value else None
        self.work_drive.setCurrentIndex(1 if self.work_parent else 0)
        self._update_size()

    def _focus_custom_width(self):
        if self.scale.currentData() is None:
            self.width_edit.setFocus()
            self.width_edit.selectAll()

    def _size_options(self):
        percent = self.scale.currentData()
        return {
            "percent": 100 if percent is None else percent,
            "width": int(self.width_edit.text()) if percent is None else None,
        }

    def _update_size(self):
        custom = self.scale.currentData() is None
        self._show_row(self.width_edit, custom)
        valid = not custom or self.width_edit.hasAcceptableInput()
        self.next_button.setEnabled(valid)
        if valid:
            width, height = export_size(self._native_size, self._size_options())
            self.dimensions.setText(f"{width} × {height} px")
            if self._pair_plan or self._composition is not None:
                try:
                    if self._pair_plan:
                        from meteor_align.formal_meteor_export import requirements
                        work, output = requirements(self._pair_plan, self.options())
                    else:
                        work, output = export_requirements(self._composition, self._native_size, self.options())
                    summary = tr("临时文件约 {v0:.2f} GB，输出预留 {v1:.2f} GB。", v0=work / 1000000000.0, v1=output / 1000000000.0)
                    directory = self.work_parent or self._default_directory
                    if directory:
                        free = shutil.disk_usage(directory).free
                        summary += tr("\n{v0}可用 {v1:.1f} GB。", v0=tr('工作盘') if self.work_parent else tr('默认保存盘'), v1=free / 1000000000.0)
                    if self._pair_plan:
                        target = self._default_directory
                        shared = directory.stat().st_dev == target.stat().st_dev
                        target_free = free if shared else shutil.disk_usage(target).free
                        if not shared:
                            summary += tr(" 保存盘可用 {v0:.1f} GB。", v0=target_free / 1000000000.0)
                        reserve = 256 * 1024**2
                        if free < work + (output if shared else 0) + reserve or target_free < output + reserve:
                            summary += tr("\n空间不足，请调整输出尺寸或工作盘。")
                            self.next_button.setEnabled(False)
                    self.capacity_hint.setText(summary)
                except (OSError, ValueError) as error:
                    self.capacity_hint.setText(str(error))
                    self.next_button.setEnabled(False)
        else:
            self.dimensions.setText(tr("请输入至少 2 像素的宽度"))
        self._show_row(self.capacity_hint, valid and (self._pair_plan is not None or self._composition is not None))

    def _update_format(self):
        fmt = self.format.currentData()
        self._show_row(self.acceleration, fmt == "tiff" and self.depth.currentData() == 16
                       and self.color.currentData() == "srgb")
        self._show_row(self.depth, fmt == "tiff")
        self._show_row(self.quality, fmt == "jpeg")
        self._show_row(self.background_button, fmt == "jpeg")
        self._update_size()

    def _update_background(self):
        value = self._background.name().upper()
        swatch = QPixmap(14, 14)
        swatch.fill(self._background)
        self.background_button.setIcon(QIcon(swatch))
        self.background_button.setText(value + "…")
        self.background_button.setAccessibleName(tr("选择 JPEG 透明区背景颜色，当前 {value}", value=value))

    def _choose_background(self):
        selected = QColorDialog.getColor(
            self._background, self, tr("选择 JPEG 背景颜色"), QColorDialog.DontUseNativeDialog,
        )
        if selected.isValid():
            self._background = selected
            self._update_background()

    def options(self):
        fmt = self.format.currentData()
        settings = {
            **self._size_options(),
            "format": fmt,
            "bits": self.depth.currentData() if fmt == "tiff" else 8,
            "color": self.color.currentData(),
            "acceleration": self.acceleration.currentData(),
        }
        if fmt == "jpeg":
            settings.update(quality=int(self.quality.value()), background=self._background.name())
        return normalize(settings)
