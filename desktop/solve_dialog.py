"""V2.1 parameter and result dialog for the adopted external reference."""
from localization import tr
from datetime import date
import json
from math import atan, degrees
from pathlib import Path

import tifffile
from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit

from controls import ComboBox


_UNKNOWN = "不知道，自动识别"
_CUSTOM = "指定赤经／赤纬"
_REGIONS = ("猎户座", "冬季银河", "英仙座", "M31 / 仙女座", "仙后座",
            "天鹅座 / 夏季银河", "银河中心 / 人马座")
_LENS_FIELDS = (("focal_mm", "镜头焦距（mm）", 14., 200.),
                ("sensor_width_mm", "传感器宽度（mm）", 10., 60.))
_COORD_FIELDS = (("ra_deg", "赤经（°）", 0., 360.),
                 ("dec_deg", "赤纬（°）", -80., 80.),
                 ("search_radius_deg", "搜索半径（°）", 0., 20.))


def _metadata(path):
    """Read only TIFF and EXIF tags. Leave unknown lens values for confirmation."""
    result = {}
    try:
        with tifffile.TiffFile(path) as tiff:
            tags = json.loads(tiff.pages[0].description or "{}")
        if isinstance(tags, dict):
            result.update({field: tags[field] for field in ("capture_time", "focal_mm", "sensor_width_mm")
                           if tags.get(field) not in (None, "")})
    except (OSError, ValueError):
        pass
    try:
        with Image.open(path) as photo:
            exif = photo.getexif()
            values = dict(exif)
            values.update(exif.get_ifd(34665))
        for field, tag in (("capture_time", 36867), ("focal_mm", 37386)):
            if tag in values:
                result.setdefault(field, values[tag])
        focal = float(result.get("focal_mm", 0))
        equivalent = float(values.get(41989, 0))
        if focal > 0 and equivalent > 0:
            result.setdefault("sensor_width_mm", 36 * focal / equivalent)
    except (OSError, ValueError, TypeError, OverflowError):
        pass
    capture_time = result.get("capture_time")
    if isinstance(capture_time, str):
        result["date"] = capture_time[:10].replace(":", "-")
    for key, _, *_ in _LENS_FIELDS:
        try:
            result[key] = float(result[key])
        except (KeyError, ValueError, TypeError, OverflowError):
            result.pop(key, None)
    return result


def quality_text(record):
    metrics = record.get("validation")
    if not isinstance(metrics, dict):
        return ""
    try:
        return (f'拟合星 {metrics["fit"]} 颗 · 独立保留星 {metrics["heldout"]} 颗\n'
                f'P95 {metrics["p95_px"]:.2f} px · 最大 {metrics["max_px"]:.2f} px\n'
                f'星点覆盖 {metrics["coverage_fraction"]:.1%}')
    except (KeyError, TypeError, ValueError):
        return ""


def options_dialog(parent, base):
    dialog = QDialog(parent)
    dialog.setWindowTitle("外部共同底图天球解算")
    dialog.setMinimumWidth(450)
    form = QFormLayout(dialog)
    form.setVerticalSpacing(9)
    form.addRow("共同底图", QLabel(Path(base["path"]).name))
    note = QLabel("适用于单张 RGB 直线投影 TIFF。解算通过独立保留星核对后，模型将用于流星球面定位。")
    note.setWordWrap(True)
    form.addRow(note)

    record = base.get("astrometry") or {}
    summary = quality_text(record)
    if summary:
        result=QLabel(tr(summary))
        result.setFixedHeight(max(60,result.fontMetrics().lineSpacing()*3+9))
        form.addRow("上次解算", result)
        model = QLabel(Path(record["path"]).name)
        model.setToolTip(record["path"])
        model.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("模型文件", model)
    previous = record.get("solver_settings") or {}
    values = {"search_radius_deg": 15., **_metadata(base["path"]), **previous}
    edits = {}

    def add_field(key, label, placeholder):
        value = values.get(key)
        edit = QLineEdit("" if value is None else str(value))
        edit.setPlaceholderText(placeholder)
        edit.setAccessibleName(label)
        form.addRow(label, edit)
        edits[key] = edit

    add_field("date", "拍摄日期", "YYYY-MM-DD")
    for key, label, low, high in _LENS_FIELDS:
        add_field(key, label, f"{low:g}–{high:g}")

    hint = ComboBox()
    hint.setAccessibleName("天区提示")
    for key in (_UNKNOWN, *_REGIONS, _CUSTOM):
        hint.addItem(tr(key),key)
    if previous.get("hint_search_enabled"):
        label = previous.get("sky_hint")
        hint.setCurrentIndex(hint.findData(label if label in _REGIONS else _CUSTOM))
    form.addRow("天区提示（可选）", hint)
    for key, label, low, high in _COORD_FIELDS:
        add_field(key, label, f"{low:g}–{high:g}")
    error = QLabel()
    error.setWordWrap(True)
    error.setStyleSheet("color:#ffab9e")
    form.addRow(error)
    error.hide()

    def update_hint():
        custom = hint.currentData() == _CUSTOM
        for key, *_ in _COORD_FIELDS:
            form.setRowVisible(edits[key], custom)
        error.hide()
        if dialog.isVisible():dialog.adjustSize()

    hint.currentIndexChanged.connect(update_hint)
    update_hint()
    for edit in edits.values():
        edit.textChanged.connect(error.hide)

    settings = {}

    def invalid(key, text):
        error.setText(tr(text))
        error.show()
        dialog.adjustSize()
        edits[key].setFocus()

    def confirm():
        day = edits["date"].text().strip()
        try:
            parsed = date.fromisoformat(day)
            if parsed.isoformat() != day or not 1900 <= parsed.year <= 2100:
                raise ValueError
        except ValueError:
            invalid("date", "请输入 1900–2100 年内的拍摄日期（YYYY-MM-DD）。")
            return

        selected = hint.currentData()
        fields = _LENS_FIELDS + (_COORD_FIELDS if selected == _CUSTOM else ())
        numbers = {}
        for key, label, low, high in fields:
            try:
                value = float(edits[key].text().strip())
                if not low <= value <= high:
                    raise ValueError
            except ValueError:
                invalid(key, f"{label}须在 {low:g}–{high:g} 范围内。")
                return
            numbers[key] = value
        fov = degrees(2 * atan(numbers["sensor_width_mm"] / (2 * numbers["focal_mm"])))
        if not 8 <= fov <= 105:
            invalid("focal_mm", "水平视场须在 8–105° 范围内，请核对镜头焦距和传感器宽度。")
            return

        settings.update(numbers, date=day, sky_hint=selected)
        if selected == _CUSTOM:
            settings.update(sky_hint="", hint_regions=[[numbers["ra_deg"], numbers["dec_deg"]]])
        dialog.accept()

    actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    actions.button(QDialogButtonBox.StandardButton.Ok).setText(tr("开始解算"))
    actions.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("取消"))
    actions.accepted.connect(confirm)
    actions.rejected.connect(dialog.reject)
    form.addRow(actions)
    dialog.adjustSize()
    return settings if dialog.exec() == QDialog.DialogCode.Accepted else None
