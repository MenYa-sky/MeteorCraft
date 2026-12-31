"""V2.1 inspector controls for advanced panorama delivery."""
from localization import tr
import json
from pathlib import Path
import sys

from PyQt6.QtCore import QProcess, QTimer, QObject, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import QColorDialog, QFileDialog, QSpinBox

from controls import ComboBox, field
import export_plan as export
import meteor as ui


def _settings_header(free_work, free_output, estimates):
    work, output = estimates
    return (f"临时文件约 {work / 1e9:.2f} GB，输出预留 {output / 1e9:.2f} GB。\n"
            f"工作盘可用 {free_work / 1e9:.2f} GB · 输出盘可用 {free_output / 1e9:.2f} GB")


class Settings(QObject):
    """One inspector section, with persistent settings and a private estimate process."""

    ready = pyqtSignal(bool)

    def __init__(self, h, body, layout, pano, default_target, *, direct=False):
        super().__init__(body)
        self.h, self.body, self.pano = h, body, pano
        self.default_target = default_target
        # The direct dialog uses a private draft. Cancel must not touch the project,
        # adopted framing, undo history or the delivery inspector's work volume.
        self.direct = direct
        self.doc = dict(h.doc, output=h.doc["output"].copy()) if direct else h.doc
        self.target = Path(h.destination or default_target)
        self.work_override = getattr(h, "_panorama_work_parent", None)
        self.settings = export.options(self.doc)
        scale = 0 if self.settings["width"] is not None else self.settings["percent"]

        def choose(label, name, choices, value):
            control = ComboBox()
            control.setAccessibleName(label)
            control.setFixedHeight(28)
            for text, key in choices:
                control.addItem(text, key)
            control.setCurrentIndex(control.findData(value))
            row = field(label, control)
            layout.addWidget(row)
            if name:
                control.currentIndexChanged.connect(lambda _: self.change(**{name: control.currentData()}))
            return row, control

        def spin(label, name, low, high, value):
            control = QSpinBox()
            control.setAccessibleName(label)
            control.setRange(low, high)
            control.setValue(value)
            control.setKeyboardTracking(False)
            row = field(label, control)
            layout.addWidget(row)
            if name:
                control.valueChanged.connect(lambda value: self.change(**{name: value}))
            return row, control

        self.scale = choose("输出比例", None, (("25%", 25), ("50%", 50), ("100%（原尺寸）", 100),
                                             ("自定义宽度", 0)), scale)[1]
        self.width_row, self.width = spin("宽度", None, 2, 500_000,
                                          self.settings["width"] or pano["native"][0])
        self.width.setSuffix(" px")
        self.dimensions = ui._label("", ui.TEXT, mono=True)
        layout.addWidget(field("实际尺寸", self.dimensions))
        draft = h.doc.get("pano")
        if draft and draft.get("stamp") != pano.get("stamp"):
            layout.addWidget(ui._note("将导出已采用的底图。若要使用最新构图，请先回全景拼接页采用底图。"))
        self.format = choose("文件格式", "format", (("TIFF · LZW", "tiff"), ("PNG · 8 位", "png"),
                                                   ("JPEG · 8 位", "jpeg")), self.settings["format"])[1]
        self.bits_row, self.depth = choose("颜色位深", "bits", (("16 位", 16), ("8 位", 8)),
                                           export.depth(h.doc))
        profile = pano.get("icc")
        label = "与原片一致" + (f"（{profile.replace('Adobe RGB (1998)', 'Adobe RGB 1998')}）" if profile else "")
        self.color = choose("色彩空间", "color", ((label, "source"), ("sRGB", "srgb")),
                            self.settings["color"])[1]
        self.accel_row, self.accel = choose("转换加速", "acceleration", (("自动", "auto"), ("仅 CPU", "cpu")),
                                           self.settings["acceleration"])
        self.quality_row, self.quality = spin("JPEG 质量", "quality", 1, 100, self.settings["quality"])
        self.background = ui._button(h, "", self.pick_background, height=28)
        self.background_row = field("透明区背景", self.background)
        layout.addWidget(self.background_row)
        self.work = ComboBox()
        self.work.setAccessibleName("临时工作盘")
        self.work.setFixedHeight(28)
        self.work.activated.connect(self.pick_work)
        layout.addWidget(field("临时工作盘", self.work))
        self.capacity = ui._note("")
        self.capacity.setAccessibleName("工作空间估计")
        layout.addWidget(self.capacity)

        self.process = QProcess(self)
        body.destroyed.connect(self.stop)
        self.process.readyReadStandardOutput.connect(self.estimated)
        self.process.started.connect(self.send)
        self.process.errorOccurred.connect(self.failed)
        self.process.finished.connect(self.exited)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.estimate)
        self.pending = None
        self.buffer = b""
        self.shortage = None
        self.error = None
        self.estimates = None
        self.scale.currentIndexChanged.connect(self.change_scale)
        self.width.valueChanged.connect(self.change_scale)
        self.show_options()

    def stop(self):
        if getattr(self, "_stopped", False):
            return
        self._stopped = True
        self.timer.stop()
        for signal, callback in ((self.process.readyReadStandardOutput, self.estimated),
                                 (self.process.started, self.send),
                                 (self.process.errorOccurred, self.failed),
                                 (self.process.finished, self.exited)):
            signal.disconnect(callback)
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(500)

    def change_scale(self):
        percent = self.scale.currentData()
        self.change(percent=percent or 100, width=None if percent else self.width.value())

    def change(self, **updates):
        if self.h.task:
            return
        if not self.direct:
            self.h.checkpoint()
        # Keep the preferred TIFF depth while a share format is selected.
        stored = dict(export.preferences(self.doc))
        self.doc["output"]["panorama"] = stored
        if "bits" not in stored:
            stored["bits"] = self.depth.currentData()
        stored.update(updates)
        self.settings = export.options(self.doc)
        self.show_options()
        if self.direct:
            return
        self.h.canvas.update()
        self.h.scope.update()
        from real_export import panorama_caption
        label = getattr(self.h, "export_caption_label", None)
        if label is not None:
            label.setText(tr(panorama_caption(self.h.doc)))
        label = getattr(self.h, "_panorama_size_label", None)
        if label is not None:
            label.setText(tr(self.dimensions.text().removesuffix(" px")))
        previous = getattr(self.h, "_panorama_previous", None)
        if previous is not None:
            previous.hide()

    def show_options(self):
        width, height = export.size(self.pano["native"], self.settings)
        fmt, bits, color = (self.settings[name] for name in ("format", "bits", "color"))
        self.dimensions.setText(tr(f"{width} × {height} px"))
        self.width_row.setVisible(self.scale.currentData() == 0)
        self.bits_row.setVisible(fmt == "tiff")
        self.accel_row.setVisible(fmt == "tiff" and bits == 16 and color == "srgb")
        self.quality_row.setVisible(fmt == "jpeg")
        self.background_row.setVisible(fmt == "jpeg")
        self.show_background()
        self.show_work()
        self.error = self.shortage = self.estimates = None
        self.ready.emit(False)
        self.capacity.setText(tr("正在估算全景导出空间…"))
        self.timer.start(200)

    def show_background(self):
        name = self.settings["background"]
        swatch = QPixmap(14, 14)
        swatch.fill(QColor(name))
        self.background.setIcon(QIcon(swatch))
        self.background.setText(tr(name + "…"))
        self.background.setAccessibleName("选择 JPEG 透明区背景颜色")

    def pick_background(self):
        selected = QColorDialog.getColor(QColor(self.settings["background"]), self.body, tr("选择 JPEG 背景颜色"),
                                         QColorDialog.ColorDialogOption.DontUseNativeDialog)
        if selected.isValid():
            self.change(background=selected.name().upper())

    def destination(self):
        return self.target if self.direct else self.h.destination or self.default_target

    def work_parent(self):
        return self.work_override or self.destination()

    def show_work(self):
        self.work.clear()
        self.work.addItem(tr("跟随输出位置"), None)
        current = self.work_override
        if current:
            self.work.addItem(Path(current).name or str(current), current)
            self.work.setToolTip(str(current))
        else:
            self.work.setToolTip(str(self.destination()))
        self.work.addItem(tr("选择其他工作目录…"), "browse")
        self.work.setCurrentIndex(int(bool(current)))

    def pick_work(self, index):
        current = self.work_override
        value = self.work.itemData(index)
        if value == "browse":
            selected = QFileDialog.getExistingDirectory(self.body, tr("选择全景导出临时工作目录"),
                                                        str(self.work_parent()))
            value = Path(selected) if selected else current
        self.work_override = value
        if not self.direct:
            self.h._panorama_work_parent = value
        self.show_options()

    def estimate(self):
        if self.pending is not None:
            return
        if self.process.state() == QProcess.ProcessState.NotRunning:
            self.buffer = b""
            self.process.start(sys.executable, ["-I", "-B", "-X", "utf8", "-u", export.__file__])

    def send(self):
        pano = dict(native=self.pano["native"], geometry=self.pano["geometry"],
                    geometry_stamp=self.pano.get("geometry_stamp"))
        key = (self.settings.copy(), self.work_parent(), self.destination())
        self.pending = key
        self.process.write((json.dumps(dict(pano=pano, settings=key[0])) + "\n").encode("utf-8"))
        self.process.closeWriteChannel()

    def estimated(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        line, newline, self.buffer = self.buffer.partition(b"\n") if b"\n" in self.buffer else (b"", b"", self.buffer)
        if not newline:
            return
        key = self.pending
        self.pending = None
        if key != (self.settings, self.work_parent(), self.destination()):
            return
        try:
            reply = json.loads(line)
            if "error" in reply:
                raise ValueError(reply["error"])
            self.estimates = reply["estimates"]
            free_work, free_output, self.shortage = export.disk_budget(
                key[1], key[2], self.estimates,
            )
            text = _settings_header(free_work, free_output, self.estimates)
            if self.shortage:
                text += f"\n空间不足 · {self.shortage}"
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.error = str(error)
            text = self.error
        self.capacity.setText(tr(text))
        self.ready.emit(self.error is None and not self.shortage)

    def failed(self, _):
        self.pending = None
        self.capacity.setText(tr("暂时无法估算，开始导出时将核对工作空间。"))
        self.ready.emit(True)

    def exited(self, code, _):
        if code or self.pending is not None:
            self.failed(None)
        elif self.estimates is None and self.error is None:
            self.timer.start(0)
