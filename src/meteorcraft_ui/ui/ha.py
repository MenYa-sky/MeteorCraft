"""Desktop workspace for aligning and combining Hα on a fixed panorama."""

from meteor_align.i18n import tr
from copy import deepcopy
from math import isfinite
from pathlib import Path

from PyQt5.QtCore import (
    QElapsedTimer, QEvent, QLineF, QRectF, Qt, QSignalBlocker, QThreadPool, QTimer, pyqtSignal, pyqtSlot,
)
from PyQt5.QtGui import QColor, QKeySequence, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QPushButton, QSizePolicy, QShortcut, QSlider, QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

from . import ha_jobs
from .ha_strip import HaStrip
from .materials import detail_group
from .motion import highlight, reduced_motion, reveal
from .ha_view import HaCanvas, ManualPairsDialog, image_point, qimage
from .panorama import CanvasZoomBar, ResetLabel
from .theme import TOKENS
from .widgets import CanvasEmptyState, CanvasStage, PhotoStepper, frame, label, scroll_area, set_action_height
from .workflow_motion import EmptyPreviewExit


TIFF_FILTER = tr("TIFF 图像 (*.tif *.tiff)")
from ..application.ha import DEFAULT_SETTINGS

PREVIEW_MODES = {"emission": tr("原图与星云"), "composite": tr("合成预览")}
VIEW_NAMES = {"raw": tr("Hα 原图"), "base": tr("原底图"), "emission": tr("星云信号"), "composite": tr("合成效果")}
PANORAMA_LINK = tr("前往全景底图")
PANORAMA_HINT = tr("请先在全景底图页生成底图或导入外部全景 TIFF。")
ADOPT_LINK = tr("采用 Hα 底图并前往流星处理")
MANUAL_LINK = tr("手工配对星点并重试")
LIVE_PREVIEW_TEXT = {"emission": tr("正在更新星云信号预览…"), "composite": tr("正在更新合成预览…")}
COMPOSITE_ONLY_SETTINGS = {"strength", "protection", "overlap"}


def _state_from(record, *, project_mask_available=False):
    record = deepcopy(record) if isinstance(record, dict) else {}
    settings = {**DEFAULT_SETTINGS, "project_mask": project_mask_available}
    saved = record.get("settings")
    if isinstance(saved, dict):
        for key in ("strength", "protection"):
            if isinstance(saved.get(key), int):
                settings[key] = min(100, max(0, saved[key]))
        if saved.get("overlap") in ("max", "mean"):
            settings["overlap"] = saved["overlap"]
        for key in ("project_mask", "suppress_background"):
            if isinstance(saved.get(key), bool):
                settings[key] = saved[key]
        if isinstance(saved.get("mask_path"), str):
            settings["mask_path"] = saved["mask_path"] or None
        region = saved.get("region")
        if _coordinates(region, 4, integers=True) and 0 <= region[0] < region[2] and 0 <= region[1] < region[3]:
            settings["region"] = list(region)
    base = record.get("base")
    if isinstance(base, dict) and base.get("kind") == "project" and isinstance(base.get("signature"), str):
        base = {"kind": "project", "signature": base["signature"]}
    elif (isinstance(base, dict) and base.get("kind") == "external" and isinstance(base.get("path"), str)
          and _coordinates(base.get("signature"), 2, integers=True)):
        base = {"kind": "external", "path": base["path"], "signature": list(base["signature"])}
    else:
        base = None
    if base is None or base["kind"] != "project" or settings["mask_path"]:
        settings["project_mask"] = False
    seen = set()
    layers = []
    saved_layers = record.get("layers")
    for item in saved_layers if isinstance(saved_layers, list) else ():
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"] or item["path"] in seen:
            continue
        signature = item.get("signature")
        mode = "identity" if item.get("mode") == "identity" else "register"
        layer = _new_layer(item["path"], list(signature) if _coordinates(signature, 2, integers=True) else None,
                           mode=mode, include=item.get("include") is not False,
                           separation=item.get("separation", 50))
        coverage = item.get("coverage")
        model = item.get("model")
        if (base and item.get("status") == "ready" and isinstance(model, dict) and
                model.get("kind") in ("identity", "plane", "sphere", "local_warp") and _valid_coverage(coverage)):
            layer.update(status="ready", model=model, coverage=coverage)
        elif item.get("status") == "failed":
            layer["status"] = "failed"
        pairs = item.get("pairs")
        if isinstance(pairs, list) and all(isinstance(pair, dict) and _coordinates(pair.get("source"), 2) and
                                           _coordinates(pair.get("target"), 2) for pair in pairs):
            layer["pairs"] = pairs
        samples = item.get("background_samples")
        if base and isinstance(samples, list):
            layer["background_samples"] = [list(point) for point in samples
                                           if _coordinates(point, 2) and min(point) >= 0]
        if isinstance(item.get("metrics"), dict):
            layer["metrics"] = item["metrics"]
        for key in ("error", "output", "export_error"):
            if isinstance(item.get(key), str):
                layer[key] = item[key]
        seen.add(item["path"])
        layers.append(layer)
    return {"base": base, "layers": layers, "settings": settings,
            **{key: record[key] if isinstance(record.get(key), str) else "" for key in ("directory", "composite")}}


def _coordinates(values, size, *, integers=False):
    expected = int if integers else (int, float)
    return (isinstance(values, (list, tuple)) and len(values) == size and
            all(isinstance(value, expected) and (isinstance(value, int) or isfinite(value)) for value in values))


def _valid_coverage(coverage):
    return (isinstance(coverage, dict) and isinstance(coverage.get("ratio"), (int, float)) and
            0 < coverage["ratio"] <= 1 and _coordinates(coverage.get("bbox"), 4, integers=True) and
            _coordinates(coverage.get("center"), 2))


def _coverage_outlines(coverage):
    outlines = coverage.get("outlines")
    return [path for path in outlines if isinstance(path, list) and len(path) >= 3 and
            all(_coordinates(point, 2) for point in path)] if isinstance(outlines, list) else []


def _new_layer(path, signature, *, mode="register", include=True, separation=50):
    return {"path": str(path), "signature": signature, "mode": mode, "include": include,
            "separation": min(100, max(0, separation)) if type(separation) is int else 50,
            "status": "pending", "error": "", "model": None, "metrics": None, "coverage": None,
            "pairs": None, "background_samples": [], "output": None, "export_error": ""}


class _PreviewStatus(QWidget):
    """Mouse-transparent canvas status with timers scoped to its visibility."""

    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setFixedHeight(30)
        self.message = label(role="caption")
        self.message.setStyleSheet(f"color: {TOKENS['canvas_outline']};")
        row = QHBoxLayout(self)
        row.setContentsMargins(32, 0, 12, 0)
        row.addWidget(self.message)
        self._state = None
        self._next_info = None
        self._clock = QElapsedTimer()
        self._spinner = QTimer(self, interval=40)
        self._spinner.timeout.connect(self._advance_spinner)
        self._timeout = QTimer(self, singleShot=True)
        self._timeout.timeout.connect(self._expire)
        self.hide()

    def show_loading(self, text):
        self._present("loading", text)

    def show_done(self):
        self._present("done", tr("预览已更新"))

    def show_info(self, text):
        if self._state == "loading":
            self._next_info = text
        else:
            self._present("info", text)

    def dismiss(self):
        self._state = self._next_info = None
        self.hide()

    def _present(self, state, text):
        self._state = state
        self.message.setText(text)
        if self.isVisible():
            self._start_timer()
        else:
            self.show()
            self.raise_()
        self.update()

    def _start_timer(self):
        if self._state == "loading":
            self._timeout.stop()
            if reduced_motion():
                self._spinner.stop()
            elif not self._spinner.isActive():
                self._clock.start()
                self._spinner.start()
        else:
            self._spinner.stop()
            self._timeout.start(1200 if self._state == "done" else 2000)

    def _advance_spinner(self):
        if reduced_motion():
            self._spinner.stop()
        self.update()

    def _expire(self):
        if self._next_info:
            text, self._next_info = self._next_info, None
            self.show_info(text)
        else:
            self.dismiss()

    def showEvent(self, event):
        super().showEvent(event)
        self._start_timer()

    def hideEvent(self, event):
        self._spinner.stop()
        self._timeout.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        background = QColor(TOKENS["canvas_checker"]).lighter(170)
        background.setAlpha(232)
        border = QColor(TOKENS["canvas_outline"])
        border.setAlpha(34)
        painter.setPen(border)
        painter.setBrush(background)
        bounds = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.drawRoundedRect(bounds, bounds.height() / 2, bounds.height() / 2)

        y = self.height() / 2
        if self._state == "loading":
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(TOKENS["canvas_run"]), 1.8, Qt.SolidLine, Qt.RoundCap))
            angle = -int(self._clock.elapsed() % 1000 * 5760 / 1000) if self._spinner.isActive() else 90 * 16
            painter.drawArc(QRectF(10, y - 6, 12, 12), angle, 105 * 16)
        elif self._state == "done":
            painter.setPen(QPen(QColor(TOKENS["canvas_outline"]), 1.8, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(QLineF(11, y, 14.5, y + 3.5))
            painter.drawLine(QLineF(14.5, y + 3.5, 21, y - 3.5))
        else:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(TOKENS["canvas_run"]))
            painter.drawEllipse(QRectF(13, y - 3, 6, 6))


class HaPage(QWidget):
    import_requested = pyqtSignal(list)
    state_changed = pyqtSignal(dict)
    busy_changed = pyqtSignal(bool)
    processing_changed = pyqtSignal(bool, int, int, str, bool)
    expanded_changed = pyqtSignal(bool)
    task_failed = pyqtSignal(str)
    adoption_requested = pyqtSignal(object)
    panorama_requested = pyqtSignal()
    export_requested = pyqtSignal()
    skip_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._project = None
        self._files_dir = None
        self._stitch_record = None
        self._stitch_signature = None
        self._target = None
        self._adoption = None
        self._state = _state_from(None)
        self._job = None
        self._counts = (0, 0)
        self.expanded = False
        self._comparing = False
        self._image_size = None
        self._overview = None
        self._photo_index = 0
        self._preview_cache = {}
        self._emission_path = None
        self._preview_mode = "composite"
        self._auto_preview_attempted = False
        self._blink_frames = None
        self._blink_index = 0
        self._blink_bbox = None
        self._point = None
        self._region_start = None
        self._selecting_region = False
        self._sampling_path = None
        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(600)
        self._blink_timer.timeout.connect(self._tick_blink)
        self._initial_preview_timer = QTimer(self)
        self._initial_preview_timer.setSingleShot(True)
        self._initial_preview_timer.timeout.connect(self._initial_preview)
        self._live_timer = QTimer(self, interval=180, singleShot=True)
        self._live_timer.timeout.connect(self._run_live_preview)
        self._live_pool = QThreadPool(self)
        self._live_pool.setMaxThreadCount(1)
        self._live_cancel = None
        self._build()
        self._sync()

    @property
    def busy(self):
        return self._job is not None

    def cancel(self):
        if self._job is not None:
            self._job.cancel.set()
            self.processing_changed.emit(True, *self._counts, tr("正在取消 Hα 任务…"), True)

    def set_adoption_context(self, target, adoption):
        if self._target == target and self._adoption == adoption:
            return
        self._target = target
        self._adoption = adoption
        self._refresh_controls()

    def confirm_base_adoption(self):
        highlight(self.base_label if self.base_label.isVisible() else self.add_button)

    def _matches_target(self):
        base, target = self._state["base"], self._target
        if not base or not target or not self._base_current():
            return False
        if base["kind"] == "external":
            return (target.get("flavor") == "external" and Path(target["image"]) == Path(base["path"])
                    and target["image_signature"][1:] == base["signature"])
        return target.get("flavor") == "desktop_stitch" and bool(self._stitch_record)

    def _draft_key(self):
        from meteor_align.reuse_cache import fingerprint
        layers = []
        for row in self._ready_layers():
            if row["include"]:
                entry = [row.get(key) for key in ("signature", "mode", "model", "background_samples")]
                # Preserve the saved fingerprint of an automatic (legacy) adoption.
                if row["separation"] != 50:
                    entry.append(row["separation"])
                layers.append(entry)
        settings = dict(self._state["settings"])
        if settings.get("project_mask"):
            mask = (self._stitch_record or {}).get("_sky_mask") or {}
            settings["mask_digest"] = mask.get("digest")
        return fingerprint([layers, settings])

    def _adopt(self):
        if not self._matches_target() or not self._files_dir:
            return
        from meteor_align.ha_adoption import reference_binding
        binding = reference_binding(self._target)
        layers = deepcopy([row for row in self._ready_layers() if row["include"]])
        if not layers:
            return
        settings, draft, folder = deepcopy(self._state["settings"]), self._draft_key(), self._files_dir
        self._base_job(tr("正在生成工程 Hα 星云层…"), lambda path, record, cancelled, report:
                       ha_jobs.adopt_effect(path, layers, settings, record, binding, folder, draft, cancelled),
                       self.adoption_requested.emit)

    def set_context(self, project_path, state, stitch_record, *, files_dir=None):
        project_path = Path(project_path) if project_path is not None else None
        stitch_record = stitch_record if isinstance(stitch_record, dict) else None
        state = _state_from(state, project_mask_available=bool((stitch_record or {}).get("_sky_mask")))
        current = self._stitch_signature
        incoming = ha_jobs.project_signature(stitch_record)
        same_mask = (self._stitch_record or {}).get("_sky_mask") == (stitch_record or {}).get("_sky_mask")
        same_workspace = project_path == self._project and files_dir == self._files_dir
        if same_workspace and state == self._state and current == incoming and same_mask:
            return
        if self.busy:
            return
        if not same_workspace:
            self.empty_exit.reset()
        same_canvas = (same_workspace and state["base"] == self._state["base"] and
                       (state["base"] is None or state["base"]["kind"] != "project" or current == incoming))
        refresh_mode = self._preview_mode if same_workspace and self._overview else None
        selected = self._current_layer() if same_workspace else None
        layers = state["layers"]
        if selected:
            fallback = max(0, min(self._photo_index, len(layers) - 1))
            self._photo_index = next((i for i, row in enumerate(layers) if row["path"] == selected["path"]), fallback)
        else:
            self._photo_index = 0
        self._project, self._state, self._stitch_record = project_path, state, deepcopy(stitch_record)
        self._files_dir = files_dir
        self._stitch_signature = incoming
        if not same_canvas:
            self._clear_view()
        else:
            self._invalidate_preview_cache()
            if self._overview and self._overview[1] != "base":
                self._overview = None
                self._auto_preview_attempted = False
                self._show_overview()
        if refresh_mode == "emission" and layers:
            self._preview_mode = "emission"
        elif not layers:
            self._preview_mode = "composite"
        self._sync()
        if self._preview_mode == "emission" and self.isVisible():
            self._preview("emission")
        elif not self._project:
            self._message(tr("请先打开或新建项目。"))
        elif self._state["base"] and not self._base_current():
            self._message(tr("固定底图已变化或不可用，请重新选择。"))
        elif self._state["base"]:
            self._message(tr("在合成预览中按住空格可对比原底图。"))
            if refresh_mode == "composite" and self.isVisible():
                self._preview("composite")
            else:
                self._queue_initial_preview()
        else:
            self._message("")

    @property
    def stage(self):
        return self

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.base_label = label(role="caption", wrap=True)
        self.toolbar = QWidget()
        self.toolbar.setFixedHeight(TOKENS["toolbar_height"])
        controls = QHBoxLayout(self.toolbar)
        controls.setContentsMargins(0, 0, 0, 0)
        mode_bar = frame("meteorViewModes")
        modes = QHBoxLayout(mode_bar)
        modes.setContentsMargins(3, 2, 3, 2)
        modes.setSpacing(2)
        group = QButtonGroup(mode_bar)
        self.preview_modes = {}
        for key, title in PREVIEW_MODES.items():
            button = self._button(title, lambda checked=False, view=key: self._select_preview(view))
            button.setCheckable(True)
            button.setProperty("role", "panoramaMode")
            group.addButton(button)
            modes.addWidget(button)
            self.preview_modes[key] = button
        self.preview_modes["emission"].setToolTip(tr("配准前查看 Hα 原图，配准后查看当前片的星云信号。"))
        controls.addWidget(mode_bar)
        controls.addStretch(1)
        self.add_button = self._button(tr("导入 Hα 照片"), self._add_layers)
        controls.addWidget(self.add_button)
        layout.addWidget(self.toolbar)
        canvas = CanvasStage()
        self.stepper = PhotoStepper(self.step_photo)
        canvas.body.addWidget(self.stepper)
        layout.addWidget(canvas, 1)
        self.strip_panel = frame("panel")
        strip_layout = QVBoxLayout(self.strip_panel)
        strip_layout.setContentsMargins(0, 0, 0, 0)
        self.strip = HaStrip()
        strip_layout.addWidget(self.strip)
        self.strip.currentRowChanged.connect(self._select_photo)
        self.strip.itemChanged.connect(self._strip_include)
        layout.addWidget(self.strip_panel)
        self.image = HaCanvas()
        from ..viewport_detail import ViewportDetail
        self._detail_source = None
        self.detail = ViewportDetail(self.image, self._detail_context, True,
                                     get_project_path=lambda: self._project)
        self.detail.status_hint.connect(self._message)
        self.image.setAccessibleName(tr("Hα 固定底图、星云和合成预览画布"))
        self.image.setToolTip(tr("选择一张已配准的素材可查看覆盖轮廓，并为该片选择空天样本。"))
        self.image.setAcceptDrops(False)
        self.image.viewport().setAcceptDrops(False)
        self.image.point_selected.connect(self._canvas_point)
        self.image.compare_toggled.connect(self._compare_base)
        self.canvas_stack = QStackedWidget()
        self.canvas_stack.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.canvas_stack.addWidget(self.image)
        self.empty_canvas = CanvasEmptyState("ha", PANORAMA_HINT)
        self.canvas_hint = self.empty_canvas.hint
        self.go_panorama = self._button(PANORAMA_LINK, self.panorama_requested.emit)
        self.empty_canvas.add_action(self.go_panorama)
        self.canvas_stack.addWidget(self.empty_canvas)
        self.empty_exit = EmptyPreviewExit(self.canvas_stack, self.empty_canvas)
        area = QWidget()
        layers = QGridLayout(area)
        layers.setContentsMargins(0, 0, 0, 0)
        layers.addWidget(self.canvas_stack, 0, 0)
        self.zoom_bar = CanvasZoomBar(self.image, layers)
        self.preview_status = _PreviewStatus()
        floating = QVBoxLayout()
        floating.setContentsMargins(0, 12, 0, 0)
        floating.addWidget(self.preview_status, 0, Qt.AlignTop | Qt.AlignHCenter)
        floating.addStretch()
        layers.addLayout(floating, 0, 0)
        canvas.body.addWidget(area, 1)
        for key, action in (("0", self.image.fit_image), ("1", self.image.original_pixels),
                            ("F", self.toggle_canvas)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

        self.inspector = self._inspector()
        expand = QShortcut(QKeySequence("F"), self.inspector)
        expand.setContext(Qt.WidgetWithChildrenShortcut)
        expand.activated.connect(self.toggle_canvas)

    def toggle_canvas(self):
        self.expanded = not self.expanded
        self.toolbar.setVisible(not self.expanded)
        self._refresh_controls()
        self.expanded_changed.emit(self.expanded)
        self.setFocus(Qt.OtherFocusReason)

    def _inspector(self):
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)
        outer.addWidget(label(tr("Hα 对齐与叠加"), "tileTitle"))
        self.guidance_hint = self.panorama_hint = self.adoption_hint = label(role="caption", wrap=True)
        outer.addWidget(self.guidance_hint)
        self.panorama_button = self._button(PANORAMA_LINK, self.panorama_requested.emit, primary=True)
        self.prepare_button = self._button("", self._run_guidance_action, primary=True)
        self.adopt_button = self._button(ADOPT_LINK, self._run_guidance_action, primary=True)
        guidance_slot = QGridLayout()
        for button in (self.panorama_button, self.prepare_button, self.adopt_button):
            guidance_slot.addWidget(button, 0, 0)
        outer.addLayout(guidance_slot)
        outer.addWidget(self.base_label)
        self.activity_hint = label(role="caption", wrap=True)
        self.activity_hint.hide()
        outer.addWidget(self.activity_hint)
        content = QWidget()
        groups = QVBoxLayout(content)
        groups.setContentsMargins(0, 0, 0, 0)
        groups.setSpacing(8)
        card, box = detail_group(tr("配准与核验"))
        groups.addWidget(card)
        self.include_photo = QCheckBox(tr("参与合成叠加"))
        self.include_photo.toggled.connect(self._toggle_include)
        box.addWidget(self.include_photo)
        actions = QHBoxLayout()
        self.identity_button = self._button(tr("标为已配准"), self._set_identity)
        self.remove_button = self._button(tr("移出当前片"), self._remove_layer)
        actions.addWidget(self.identity_button)
        actions.addWidget(self.remove_button)
        box.addLayout(actions)
        self.register_button = self._button(tr("处理所有待配准素材"), self._register_pending)
        self.manual_button = self._button(MANUAL_LINK, self._manual)
        box.addWidget(self.register_button)
        box.addWidget(self.manual_button)
        self.blink_button = self._button(tr("原像素闪烁"), self._blink)
        box.addWidget(self.blink_button)
        self.detail_label = label(tr("选择一张 Hα 素材查看配准和覆盖。"), "caption", wrap=True)
        self.detail_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.detail_label)

        card, box = detail_group(tr("Hα 星云融合"))
        groups.addWidget(card)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.strength = self._percent(form, tr("星云强度"), lambda v: self._set_setting("strength", v))
        self.protection = self._percent(form, tr("底图星点保护"), lambda v: self._set_setting("protection", v))
        self.overlap = QComboBox()
        self.overlap.addItem(tr("取最强信号"), "max")
        self.overlap.addItem(tr("取平均信号"), "mean")
        self.overlap.currentIndexChanged.connect(lambda: self._set_setting("overlap", self.overlap.currentData()))
        form.addRow(tr("重叠区域"), self.overlap)
        box.addLayout(form)
        self.suppress_background = QCheckBox(tr("提取星云信号"))
        self.suppress_background.setToolTip(tr("去除各片天空底色并减弱星晕。关闭后直接叠加原始 Hα 强度。"))
        self.suppress_background.toggled.connect(lambda checked: self._set_setting("suppress_background", checked))
        box.addWidget(self.suppress_background)
        self.separation_row = QWidget()
        separation_form = QFormLayout(self.separation_row)
        separation_form.setContentsMargins(0, 0, 0, 0)
        separation_form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.separation_label = ResetLabel(tr("背景分离"))
        self.separation = self._percent(separation_form, self.separation_label, self._set_separation)
        self.separation_label.reset_requested.connect(lambda: self.separation.setValue(50))
        self.separation_row.setToolTip(tr("0% 保留全部星云与背景 · 50% 自动分离 · 100% 全不叠加"))
        box.addWidget(self.separation_row)

        self.advanced_card, box = detail_group(tr("高级范围与遮罩"), expanded=False)
        groups.addWidget(self.advanced_card)
        self.sample_button = self._button(tr("选择空天样本"), self._select_samples)
        self.clear_samples_button = self._button(tr("清除本片样本"), self._clear_samples)
        box.addWidget(self.sample_button)
        box.addWidget(self.clear_samples_button)
        self.sample_label = label(role="caption", wrap=True)
        box.addWidget(self.sample_label)
        self.region_button = self._button(tr("框选合成范围"), self._select_region)
        self.clear_region_button = self._button(tr("清除范围"), self._clear_region)
        box.addWidget(self.region_button)
        box.addWidget(self.clear_region_button)
        self.region_label = label(role="caption", wrap=True)
        box.addWidget(self.region_label)
        self.mask_button = self._button(tr("选取遮罩 TIFF"), self._choose_mask)
        self.clear_mask_button = self._button(tr("清除遮罩"), lambda: self._set_setting("mask_path", None))
        box.addWidget(self.mask_button)
        box.addWidget(self.clear_mask_button)
        self.mask_label = label(role="caption", wrap=True)
        box.addWidget(self.mask_label)
        self.project_mask = QCheckBox(tr("使用工程天空遮罩"))
        self.project_mask.toggled.connect(lambda checked: self._set_setting("project_mask", checked))
        box.addWidget(self.project_mask)
        self.preview_button = self._button(tr("更新合成预览"), lambda: self._preview(self._preview_mode))
        box.addWidget(self.preview_button)

        self.restore_button = self._button(tr("恢复原始底图"), lambda: self.adoption_requested.emit(None))
        groups.addWidget(self.restore_button)
        self.skip_button = self._button(tr("跳过并前往流星处理"), self.skip_requested.emit)
        self.go_export = self._button(tr("前往检查与导出"), self.export_requested.emit)
        for button in (self.skip_button, self.go_export):
            button.setProperty("role", "subtle")
            set_action_height(button)
            groups.addWidget(button)
        groups.addStretch()
        self.inspector_details = scroll_area(content)
        outer.addWidget(self.inspector_details, 1)
        outer.addStretch()
        return panel

    def _percent(self, form, title, on_change):
        control = QSpinBox()
        control.setProperty("role", "numeric")
        control.setRange(0, 100)
        control.setSuffix(" %")
        control.valueChanged.connect(on_change)
        slider = QSlider(Qt.Horizontal)
        slider.setProperty("role", "panoramaParameter")
        slider.setAccessibleName(title if isinstance(title, str) else title.text())
        slider.setRange(0, 100)
        slider.sliderReleased.connect(self._persist)
        slider.valueChanged.connect(control.setValue)
        control.valueChanged.connect(slider.setValue)
        control.slider = slider
        row = QHBoxLayout()
        row.addWidget(slider, 1)
        row.addWidget(control)
        form.addRow(title, row)
        return control

    @staticmethod
    def _button(title, handler, *, primary=False):
        button = QPushButton(title)
        if primary:
            button.setProperty("role", "primary")
            set_action_height(button)
        button.clicked.connect(handler)
        return button

    def _message(self, text):
        self.activity_hint.setVisible(bool(text))
        self.activity_hint.setText(text)
        self.activity_hint.setToolTip(text)

    def _sync(self):
        settings = self._state["settings"]
        with QSignalBlocker(self.strength), QSignalBlocker(self.protection), QSignalBlocker(self.overlap):
            self.strength.setValue(settings["strength"])
            self.protection.setValue(settings["protection"])
            self.overlap.setCurrentIndex(self.overlap.findData(settings["overlap"]))
            for control in (self.strength, self.protection):
                with QSignalBlocker(control.slider):
                    control.slider.setValue(control.value())
        with QSignalBlocker(self.suppress_background):
            self.suppress_background.setChecked(settings["suppress_background"])
        self._refresh_controls()

    def _current_layer(self):
        layers = self._state["layers"]
        return layers[self._photo_index] if layers else None

    def step_photo(self, delta):
        self._select_photo(self._photo_index + delta)

    def _select_photo(self, index):
        if self.busy or index == self._photo_index or not 0 <= index < len(self._state["layers"]):
            return
        self._photo_index = index
        self.image.setFocus(Qt.OtherFocusReason)
        self._photo_changed()
        highlight(self.stepper.filename)

    def _photo_changed(self):
        self._point = self._sampling_path = self._region_start = None
        self._selecting_region = False
        if self._preview_mode == "emission":
            self._overview = None
            self._show_overview()
            self._preview("emission" if self._current_layer() else "composite")
        elif self._blink_frames is not None:
            self._show_overview()
        self._refresh_controls()

    def _base_current(self):
        base = self._state["base"]
        if base is None:
            return False
        signature = (self._stitch_signature if base["kind"] == "project"
                     else ha_jobs.file_signature(base["path"]))
        return signature is not None and signature == base["signature"]

    def _status_of(self, layer, base_current):
        if ha_jobs.file_signature(layer["path"]) != layer["signature"] or not layer["signature"]:
            return "文件已变化"
        if layer["status"] == "ready" and not base_current:
            return tr("需重新配准")
        if layer["status"] == "failed":
            return "处理失败"
        if layer["mode"] == "identity":
            return tr("已配准") if layer["status"] == "ready" else tr("待验证尺寸")
        return tr("已对齐") if layer["status"] == "ready" else tr("待配准")

    def _run_guidance_action(self):
        if self._guidance_action is not None:
            self._guidance_action()

    def _refresh_guidance(self, enabled, fixed, available, has_signal, can_manual):
        base, layers = self._state["base"], self._state["layers"]
        pending_count = sum(layer["status"] == "pending" for layer in layers)
        applicable = has_signal and self._matches_target()
        adoption = self._adoption
        changed_reference = False
        if adoption:
            from meteor_align.ha_adoption import reference_binding
            changed_reference = adoption["reference"] != reference_binding(self._target or {})

        primary = self.prepare_button
        register = manual_primary = False
        register_text = tr("处理所有待配准素材")
        if not base:
            primary = self.panorama_button
            hint, title, action, active = PANORAMA_HINT, PANORAMA_LINK, None, not self.busy
        elif not layers:
            hint = tr("导入需要叠加的 Hα 照片，或跳过此步。")
            title, action, active = tr("导入 Hα 照片"), self._add_layers, enabled
        elif pending_count and not applicable:
            hint = tr("待配准 {pending_count} 张 Hα 照片，点击开始自动星点配准。", pending_count=pending_count)
            title, action, active = tr("开始配准 Hα 素材"), self._register_pending, fixed
        elif not available:
            hint = tr("自动配准未成功，请为当前照片手工配对星点后重试。")
            title, action, active = MANUAL_LINK, self._manual, can_manual
            register = any(layer["status"] == "failed" for layer in layers)
            register_text, manual_primary = tr("重新自动配准"), True
        else:
            primary = self.adopt_button
            title, action, active = ADOPT_LINK, self._adopt, enabled and applicable
            register = applicable and pending_count > 0
            if not has_signal:
                hint = tr("请勾选至少一张已配准 Hα 照片参与合成。")
            elif changed_reference:
                hint = tr("流星底图已切换，请重新采用 Hα。")
            elif not applicable:
                hint = tr("请选择与流星处理相同的固定底图后采用。")
            elif not adoption:
                hint = tr("调节星云融合参数，满意后采用并继续。")
            elif adoption["draft"] != self._draft_key():
                hint = tr("Hα 设置已更改，重新采用后更新后续底图。")
            else:
                hint = tr("流星处理与导出已使用当前 Hα 效果。")
                title, action = tr("前往流星处理"), self.skip_requested.emit

        self.guidance_hint.setText(hint)
        self._guidance_action = action
        primary.setText(title)
        for button in (self.panorama_button, self.prepare_button, self.adopt_button):
            button.setVisible(button is primary)
            button.setEnabled(button is primary and active)
        self.skip_button.setVisible(bool(base) and not applicable and not adoption)
        self.skip_button.setEnabled(enabled)
        self.restore_button.setVisible(bool(base and adoption))
        self.restore_button.setEnabled(enabled)
        self.register_button.setVisible(register)
        self.register_button.setText(register_text)
        self.register_button.setEnabled(fixed and register)
        self.manual_button.setVisible(not manual_primary)
        self.manual_button.setEnabled(can_manual and not manual_primary)

    def _refresh_controls(self):
        enabled = self._project is not None and not self.busy
        base = self._state["base"]
        base_current = self._base_current()
        fixed = enabled and base_current
        layers = self._state["layers"]
        current = self._current_layer()
        settings = self._state["settings"]
        single = self._preview_mode == "emission" and bool(current)
        self.strip_panel.setVisible(single and not self.expanded)
        self.strip.setEnabled(enabled)
        if single or not layers:
            self.strip.sync_layers(layers, self._photo_index, lambda row: self._status_of(row, base_current))
        self.stepper.setVisible(single)
        if single:
            self.stepper.set_photo(self._photo_index, len(layers), Path(current["path"]).name,
                                   enabled, self._status_of(current, base_current))
        has_context = bool(base or single)
        show_image = has_context and (self._overview is not None or self._blink_frames is not None)
        self.canvas_stack.setCurrentWidget(self.image if show_image else self.empty_canvas)
        self.zoom_bar.setVisible(show_image)
        self.go_panorama.setVisible(not has_context)
        if not show_image:
            hint = PANORAMA_HINT
            if has_context:
                hint = tr("正在读取预览…") if self.busy else tr("等待有效预览。")
            if self.canvas_hint.text() != hint:
                self.canvas_hint.setText(hint)
        self.inspector_details.setVisible(bool(base or layers))
        self.setFocusProxy(self.image if base or single else self.go_panorama)
        self.go_panorama.setEnabled(not self.busy)
        self.base_label.setVisible(bool(base))
        base_text = ""
        if base:
            base_text = tr("工程全景") if base["kind"] == "project" else Path(base["path"]).name
            if self._image_size:
                base_text += f"  ·  {self._image_size[0]} × {self._image_size[1]} px"
        self.base_label.setText(base_text)
        self.base_label.setToolTip(base.get("path", base_text) if base else "")
        self.add_button.setEnabled(enabled)
        for control in (self.include_photo, self.remove_button, self.identity_button):
            control.setEnabled(enabled and bool(current))
        with QSignalBlocker(self.include_photo):
            self.include_photo.setChecked(bool(current and current["include"]))
        self.identity_button.setText(tr("改为重新配准") if current and current["mode"] == "identity" else tr("标为已配准"))
        available = self._ready_layers() if base_current else []
        ready = available if fixed else []
        self.separation_row.setVisible(single)
        self.separation_row.setEnabled(single and current in ready and settings["suppress_background"])
        with QSignalBlocker(self.separation), QSignalBlocker(self.separation.slider):
            self.separation.setValue(current["separation"] if current else 50)
            self.separation.slider.setValue(self.separation.value())
        has_signal = any(layer["include"] for layer in available)
        can_manual = bool(fixed and current and current["mode"] != "identity" and current["signature"] and
                          ha_jobs.file_signature(current["path"]) == current["signature"])
        self._refresh_guidance(enabled, fixed, available, has_signal, can_manual)
        self.go_export.setEnabled(enabled and bool(available))
        self.blink_button.setEnabled(bool(fixed and current in ready))
        self.blink_button.setText(tr("结束闪烁") if self._blink_frames is not None else tr("原像素闪烁"))
        self.zoom_bar.setEnabled(self._overview is not None or self._blink_frames is not None)
        if single:
            self._show_layer_detail(current, current in ready)
        else:
            included = sum(1 for row in available if row["include"])
            self.detail_label.setText(
                tr("当前参与合成：{included} / {v1} 张 Hα 素材", included=included, v1=len(layers)) if layers else tr("尚未导入 Hα 素材。")
            )
        self.preview_modes["emission"].setEnabled(enabled and bool(layers))
        self.preview_modes["composite"].setEnabled(fixed or (enabled and single))
        self.preview_modes[self._preview_mode].setChecked(True)
        self.preview_button.setText(tr("更新{v0}预览", v0=VIEW_NAMES[self._refresh_view(available)]))

        blending = enabled and has_signal
        for control in (self.strength, self.strength.slider, self.protection, self.protection.slider,
                        self.overlap, self.mask_button):
            control.setEnabled(blending)
        self.suppress_background.setEnabled(blending or (single and current in ready))
        self.preview_button.setEnabled(blending or (single and current in ready))
        if not has_signal:
            self._sampling_path = self._region_start = None
            self._selecting_region = False
        self._refresh_sample_controls(current, current in available, blending)
        show_outline = single or (self._sampling_path is not None and current is not None
                                  and self._sampling_path == current["path"])
        self._update_coverage_overlay([current] if show_outline and current in available else [])
        self.region_button.setEnabled(blending and self._overview is not None and self._overview[1] != "raw")
        self.region_button.setText(tr("取消框选") if self._selecting_region else tr("框选合成范围"))
        self.clear_region_button.setEnabled(blending and settings["region"] is not None)
        region = settings["region"]
        self.region_label.setText(tr("合成范围  ({v0}, {v1}) – ({v2}, {v3})", v0=region[0], v1=region[1], v2=region[2], v3=region[3])
                                  if region else tr("合成范围为整张底图"))
        self._update_region_overlay()
        mask_path = settings["mask_path"]
        self.clear_mask_button.setEnabled(blending and mask_path is not None)
        self.mask_label.setText(Path(mask_path).name if mask_path else tr("自动估计底图天空"))
        self.mask_label.setToolTip(mask_path or "")
        project_mask_available = bool((self._stitch_record or {}).get("_sky_mask"))
        self.project_mask.setVisible(bool(base and base["kind"] == "project"))
        self.project_mask.setEnabled(blending and (project_mask_available or settings["project_mask"]))
        self.project_mask.setToolTip(tr("工程全景还没有匹配的天空遮罩。") if not project_mask_available else tr("用工程天空遮罩限制叠加。"))
        with QSignalBlocker(self.project_mask):
            self.project_mask.setChecked(settings["project_mask"])
        if settings["project_mask"]:
            self.mask_label.setText(tr("工程天空遮罩") if project_mask_available else tr("工程天空遮罩已不可用"))

    def _refresh_view(self, available):
        if self._preview_mode == "emission":
            return "emission" if self._current_layer() in available else "raw"
        return "composite" if any(row["include"] for row in available) else "base"

    def _refresh_sample_controls(self, layer, ready, blending):
        extraction = self._state["settings"]["suppress_background"]
        can_sample = ready and extraction and self._overview is not None and self._blink_frames is None
        if not can_sample or self._sampling_path != layer["path"]:
            self._sampling_path = None
        samples = layer["background_samples"] if ready else []
        self.sample_button.setEnabled(blending and can_sample)
        self.sample_button.setText(tr("完成选点") if self._sampling_path else tr("选择空天样本"))
        self.clear_samples_button.setEnabled(blending and bool(samples))
        if not ready:
            note = tr("请先配准当前 Hα 照片。")
        elif not extraction:
            note = tr("开启星云提取后使用空天样本。")
        elif self._sampling_path:
            note = tr("已选 {v0} 处。点击轮廓内几处没有星云和亮星的天空。", v0=len(samples))
        elif samples:
            note = tr("本片已选 {v0} 处空天样本。", v0=len(samples))
        else:
            note = tr("自动估计本片天空底色，也可手动选样本。")
        self.sample_label.setText(note)
        self.image.set_background_samples(samples if self._blink_frames is None else [], self._image_size)

    def _show_layer_detail(self, layer, ready):
        if not layer:
            self.detail_label.setText(tr("选择一张 Hα 素材查看配准和覆盖。"))
            return
        details = [f"{Path(layer['path']).name} · {tr(self._status_of(layer, self._base_current()))}"]
        if ready:
            coverage = layer["coverage"]
            details.append(tr("估算覆盖 {v0:.1%}", v0=coverage['ratio']))
            if bbox := coverage.get("bbox"):
                details.append(tr("范围 ({v0}, {v1}) – ({v2}, {v3}) px", v0=bbox[0], v1=bbox[1], v2=bbox[2], v3=bbox[3]))
            metrics = layer.get("metrics") or {}
            if (layer.get("model") or {}).get("kind") == "local_warp":
                method = tr("局部形变校正") if metrics.get("correction_method") == "local" else tr("初步投影")
                details.append(tr("{method} · {v1} 颗独立核对星", method=method, v1=metrics.get('holdout_stars', 0)))
            residual = metrics.get("holdout_p95_px")
            if isinstance(residual, (int, float)):
                details.append(tr("独立星点残差 P95 {residual:.2f} px", residual=residual))
            if layer.get("output"):
                details.append(tr("已输出 {v0}", v0=Path(layer['output']).name))
        if layer.get("pairs"):
            details.append(tr("已录入 {v0} 对手工星点", v0=len(layer['pairs'])))
        details.extend(layer[key] for key in ("error", "export_error") if layer.get(key))
        self.detail_label.setText("\n".join(details))

    def _persist(self):
        self.state_changed.emit(deepcopy(self._state))

    def _set_detail_source(self, source):
        self._reset_detail()
        if source:
            self._detail_source = source
            self.detail.renderer_factory = source.renderer
            self.detail.cached_inputs_current = source.current

    def _detail_context(self):
        if (self._detail_source and self._overview and self._overview[1] == "composite"
                and not self._comparing and self._blink_frames is None and not self.busy):
            return self._detail_source.context
        return None

    def _reset_detail(self):
        self.detail.reset()
        self._detail_source = None
        self.detail.renderer_factory = None
        self.detail.cached_inputs_current = lambda: True

    def _invalidate_preview_cache(self, *, cancel_live=True):
        if cancel_live:
            self._cancel_live_preview()
        self._reset_detail()
        self._preview_cache.pop("emission", None)
        self._preview_cache.pop("composite", None)
        if (self._preview_mode == "composite" and "base" in self._preview_cache
                and not any(row["include"] for row in self._ready_layers())):
            self._use_preview("base")

    def _start_path(self):
        return str(self._project.parent) if self._project else ""

    def _add_layers(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr("批量加入 Hα TIFF"), self._start_path(), TIFF_FILTER)
        self._import_layers(paths)

    def _import_layers(self, paths):
        if not paths:
            return
        if self.receivers(self.import_requested):
            self.import_requested.emit(list(paths))
            return
        layers = self._state["layers"]
        entries = {layer["path"]: index for index, layer in enumerate(layers)}
        updated = 0
        for entry in paths:
            path = str(Path(entry).resolve())
            signature = ha_jobs.file_signature(path)
            if path in entries:
                index = entries[path]
                old = layers[index]
                if old["signature"] == signature:
                    continue
                layers[index] = _new_layer(path, signature, mode=old["mode"], include=old["include"],
                                           separation=old["separation"])
            else:
                entries[path] = len(layers)
                layers.append(_new_layer(path, signature))
            updated += 1
        if updated:
            self._invalidate_preview_cache()
            self._persist()
            self._message(tr("已加入或更新 {updated} 张 Hα 素材。", updated=updated))
            self._photo_changed()

    def _remove_layer(self):
        layer = self._state["layers"].pop(self._photo_index)
        self._photo_index = min(self._photo_index, max(0, len(self._state["layers"]) - 1))
        self._invalidate_preview_cache()
        self._persist()
        self._message(tr("已移出 {v0}。", v0=Path(layer['path']).name))
        self._photo_changed()

    def _set_identity(self):
        layer = self._current_layer()
        mode = "register" if layer["mode"] == "identity" else "identity"
        updated = _new_layer(layer["path"], layer["signature"], mode=mode, include=layer["include"],
                             separation=layer["separation"])
        updated["background_samples"] = layer["background_samples"]
        self._state["layers"][self._photo_index] = updated
        self._invalidate_preview_cache()
        self._persist()
        self._photo_changed()
        if mode == "identity":
            self._message(tr("已标为同画布素材。处理时会核对像素尺寸。"))
        else:
            self._message(tr("已改为重新配准。"))

    def _toggle_include(self, checked):
        self._set_include(self._current_layer(), checked)

    def _strip_include(self, item):
        self._set_include(self._state["layers"][self.strip.row(item)], item.checkState() == Qt.Checked)

    def _set_include(self, layer, checked):
        if layer["include"] == checked:
            return
        layer["include"] = checked
        self._invalidate_preview_cache()
        self._refresh_controls()
        self._persist()
        self._message(tr("参与合成的素材已更新，请刷新预览。"))

    def _set_separation(self, value):
        layer = self._current_layer()
        if not layer or layer["separation"] == value:
            return
        layer["separation"] = value
        live = self._preview_mode == "emission"
        self._invalidate_preview_cache(cancel_live=not live)
        self._refresh_controls()
        if not self.separation.slider.isSliderDown():
            self._persist()
        if live:
            self._schedule_live_preview()

    def _live_layers(self):
        if self.busy or not self.isEnabled() or not self._base_current():
            return []
        ready = self._ready_layers()
        if self._preview_mode == "emission":
            current = self._current_layer()
            return [current] if current in ready else []
        return [layer for layer in ready if layer["include"]]

    def _schedule_live_preview(self):
        if not self._live_layers():
            self._cancel_live_preview()
            return
        self._cancel_live_worker()
        self._initial_preview_timer.stop()
        self.preview_status.show_loading(LIVE_PREVIEW_TEXT[self._preview_mode])
        self._live_timer.start()

    def _run_live_preview(self):
        selected = self._live_layers()
        if not selected:
            self._cancel_live_preview()
            return
        view = self._preview_mode
        layers = [self._preview_layer(layer) for layer in selected]
        base = deepcopy(self._state["base"])
        settings = deepcopy(self._state["settings"])
        want_detail = view == "composite"
        record = self._stitch_record if base["kind"] == "project" else None
        files_dir = self._files_dir

        def render(cancelled):
            path = ha_jobs.resolve_base(base, record, files_dir, cancelled, lambda text: None)
            if cancelled():
                raise InterruptedError()
            result = ha_jobs.render_preview(path, layers, settings, cancelled, record=record, want_detail=want_detail)
            return view, layers, result

        job = ha_jobs.LivePreview(render, files_dir)
        self._live_cancel = job.cancel
        job.result.finished.connect(self._live_preview_ready, Qt.QueuedConnection)
        self._live_pool.start(job)

    def _cancel_live_preview(self):
        self._live_timer.stop()
        self._cancel_live_worker()
        self.preview_status.dismiss()

    def _cancel_live_worker(self):
        if self._live_cancel is not None:
            self._live_cancel.set()
            self._live_cancel = None
            self._live_pool.clear()

    @pyqtSlot(object, object, str)
    def _live_preview_ready(self, cancel, result, error):
        if cancel is not self._live_cancel:
            return
        self._live_cancel = None
        if error:
            self.preview_status.dismiss()
            self._message(error)
            return
        if result is None:
            self.preview_status.dismiss()
            return
        view, layers, preview = result
        if view not in preview[0]:
            self.preview_status.dismiss()
            self._message(tr("预览素材已变化，请更新预览。"))
            self._refresh_controls()
            return
        self._cache_rendered_preview(preview, view, layers)
        self._refresh_controls()
        self.preview_status.show_done()

    def _set_setting(self, key, value):
        settings = self._state["settings"]
        if settings[key] == value:
            return
        settings[key] = value
        if value and key == "project_mask":
            settings["mask_path"] = None
        elif value and key == "mask_path":
            settings["project_mask"] = False
        composite_only = key in COMPOSITE_ONLY_SETTINGS
        other_tab = composite_only and self._preview_mode == "emission"
        live = key == "suppress_background" or (composite_only and not other_tab)
        self._invalidate_preview_cache(cancel_live=not (live or other_tab))
        self._refresh_controls()
        if not any(control.slider.isSliderDown() for control in (self.strength, self.protection)):
            self._persist()
        if live:
            self._schedule_live_preview()
        elif self._base_current() and any(layer["include"] for layer in self._ready_layers()):
            if other_tab:
                self.preview_status.show_info(tr("参数已保存，切换至「合成预览」查看效果"))
            else:
                self._message(tr("合成设置已更新，请刷新预览。"))

    def _choose_mask(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("选择与固定底图同尺寸的遮罩 TIFF"),
                                              self._start_path(), TIFF_FILTER)
        if path:
            self._set_setting("mask_path", str(Path(path).resolve()))

    def _base_job(self, message, operation, callback, *, base=None, partial=False):
        if self.busy:
            return
        base = deepcopy(base if base is not None else self._state["base"])
        if base is None:
            return
        # set_context owns and replaces this record at once. Workers only read it.
        record = self._stitch_record if base["kind"] == "project" else None
        files_dir = self._files_dir

        def perform(cancelled, report):
            path = ha_jobs.resolve_base(base, record, files_dir, cancelled, report)
            if cancelled():
                raise InterruptedError()
            return operation(path, record, cancelled, report)

        self._start_job(message, perform, callback, partial)

    def _start_job(self, message, operation, callback, partial=False):
        self._cancel_live_preview()
        worker = ha_jobs.HaJob(self, operation, self._files_dir)
        worker.progress.connect(self._progress)
        worker.provisional.connect(self._provisional)
        worker.finished.connect(lambda: self._finish_job(worker, callback, partial))
        self._job = worker
        self._counts = (0, 0)
        self._progress(message)
        self.busy_changed.emit(True)
        self._refresh_controls()
        worker.start()

    def _provisional(self, result):
        worker = self.sender()
        if self._job is not worker or worker.cancel.is_set():
            return
        pixels, self._image_size, path = result
        self._overview = (QPixmap.fromImage(qimage(pixels)), "coarse")
        self._show_overview(keep_position=True)
        self._message(tr("{v0} · 初步叠加，正在按原片精校。", v0=Path(path).name))

    def _progress(self, text, done=0, total=0):
        if self._job is not None and not self._job.cancel.is_set():
            self._counts = done, total
            self.processing_changed.emit(True, done, total, text, False)

    def _finish_job(self, worker, callback, partial):
        self._job = None
        self.processing_changed.emit(False, 0, 0, "", False)
        worker.deleteLater()
        if worker.result is not None:
            if partial:
                callback(worker.result, cancelled=worker.cancel.is_set())
            elif not worker.cancel.is_set():
                callback(worker.result)
        if (worker.error or worker.cancel.is_set()) and self._overview and self._overview[1] == "coarse":
            self._overview = (self._preview_cache["base"][1], "base") if "base" in self._preview_cache else None
            self._show_overview(keep_position=True)
        if worker.cancel.is_set():
            self._message(tr("任务已取消。已完成的输出或配准结果已保留。") if partial else tr("任务已取消。"))
        elif worker.error:
            self._message(worker.error)
            self.task_failed.emit(worker.error)
        self._refresh_controls()
        if not self.busy:
            self.busy_changed.emit(False)

    def _merge_layers(self, updates):
        keyed = {update["path"]: update for update in updates}
        changed = False
        for layer in self._state["layers"]:
            update = keyed.get(layer["path"], {})
            changed |= any(layer.get(key) != value for key, value in update.items())
            layer.update(update)
        if any("model" in update for update in updates):
            self._invalidate_preview_cache()
        self._persist()
        return changed

    def _register_pending(self):
        pending = [layer for layer in self._state["layers"] if layer["status"] != "ready"]
        if pending:
            self._register(pending)

    def _register(self, layers):
        layers = deepcopy(layers)
        base = self._state["base"]
        expected_base = base["signature"] if base["kind"] == "external" else None

        previous_overview = self._overview

        def settled(result, *, cancelled=False):
            self._image_size, updates = result
            changed = self._merge_layers(updates)
            ready = sum(update["status"] == "ready" for update in updates)
            self._message(tr("{ready} 张对齐，{v1} 张处理失败。选择单片查看详情。", ready=ready, v1=len(updates) - ready))
            if changed and ready and not cancelled:
                highlight(self.activity_hint)
            if self._overview and self._overview[1] == "coarse":
                self._overview = (self._preview_cache["base"][1], "base") if "base" in self._preview_cache else previous_overview
                self._show_overview()
            if self._preview_mode == "emission":
                self._photo_changed()
            elif self._stitch_record and ready:
                self._preview("composite")

        settings = deepcopy(self._state["settings"])
        self._base_job(tr("正在准备固定底图和星场…"), lambda path, record, cancelled, report:
                       ha_jobs.register_layers(path, record, layers, cancelled, report, expected_base=expected_base,
                                               settings=settings, provisional=self._job.provisional.emit if record else None),
                       settled, partial=True)

    def _manual(self):
        layer = self._current_layer()
        if not layer:
            return
        snapshot = deepcopy(layer)
        record = self._stitch_record if self._state["base"]["kind"] == "project" else None

        def pick(result):
            content, native_size = result
            base_path, *images = content
            if not self.isVisible():
                return

            if record:
                images[-1] = native_size
            def read_region(kind, point, cancelled):
                if record and kind == "base":
                    from meteor_align.ha_panorama import Panorama
                    ref = Panorama(record, cancelled, self._files_dir)
                    w, h = ref.native
                    x, y = [max(0, min(max(0, n-192), round(v-95.5))) for v,n in zip(point,(w,h))]
                    box = (x, y, min(w,x+192), min(h,y+192))
                    return ref.display_patch(box), box
                return ha_jobs.manual_region(base_path, snapshot, kind, point, cancelled)

            dialog = ManualPairsDialog(self, *images, snapshot["pairs"] or [], read_region, files_dir=self._files_dir)
            if dialog.exec_() == QDialog.Accepted:
                layer["pairs"] = dialog.pairs
                self._persist()
                self._register([layer])
            else:
                self._message(tr("已关闭手工对应点。"))
            dialog.deleteLater()

        self._base_job(tr("正在准备手工对应点画面…"), lambda path, record, cancelled, report:
                       (ha_jobs.manual_images(path, snapshot, cancelled),
                        ha_jobs.native_size(record, cancelled) if record else None), pick)

    def _ready_layers(self):
        return [layer for layer in self._state["layers"] if self._has_model(layer) and
                ha_jobs.file_signature(layer["path"]) == layer["signature"]]

    @staticmethod
    def _has_model(layer):
        return bool(layer["status"] == "ready" and layer.get("model") and layer["signature"])

    def showEvent(self, event):
        super().showEvent(event)
        self._queue_initial_preview()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.EnabledChange and self.isEnabled() and hasattr(self, "_initial_preview_timer"):
            self._queue_initial_preview()

    def _queue_initial_preview(self):
        if self.isVisible() and self._overview is None and not self._auto_preview_attempted:
            self._initial_preview_timer.start(0)

    def _initial_preview(self):
        if self._preview_mode == "emission" and self.isVisible() and self.isEnabled() and not self._overview:
            self._preview("emission")
            return
        base = self._state["base"]
        if (not self.isVisible() or not self.isEnabled() or self.busy or self._overview is not None or self._auto_preview_attempted or
                not base or not self._base_current()):
            return
        self._auto_preview_attempted = True

        adopted = self._adoption
        restore = (adopted and adopted.get("kind") == "panorama_recipe_v1" and
                   adopted.get("draft") == self._draft_key() and self._matches_target())
        def ready(result):
            if len(result) == 5:
                *preview, source = result
                self._store_preview(preview, "composite")
                self._set_detail_source(source)
                self._message(tr("已恢复工程保存的 Hα 合成。"))
                return
            if result:
                self._store_preview(result, "base")
                self._message(tr("固定底图预览已载入。"))
                if any(layer["include"] for layer in self._ready_layers()):
                    self._preview("composite")
            else:
                self._message(tr("在画布顶部选择要查看的预览。"))

        record = self._stitch_record if base["kind"] == "project" else None
        def overview(cancelled, report):
            from meteor_align.ha_adoption import base_preview
            from meteor_align.ha_image import base_size
            path = record["image"] if record else base["path"]
            stamp = record["image_signature"][1:] if record else base["signature"]
            if ha_jobs.file_signature(path) != stamp:
                raise ValueError(tr("底图已变化，请重新选择。"))
            size = record.get("native_size") if record else base_size(path)
            if not size and record:
                from meteor_align.ha_panorama import Panorama
                size = Panorama(record, cancelled, self._files_dir).native
            binding = record or dict(flavor="external", image=path, size=size)
            image = base_preview(binding, None, cancelled)
            if ha_jobs.file_signature(path) != stamp:
                raise ValueError(tr("底图在读取期间发生变化。"))
            inputs = ((path, stamp),)
            if record and restore:
                from meteor_align.ha_adoption import active_effect
                from meteor_align.ha_panorama import Panorama, DetailSource
                from meteor_align.ha_recipe import dependencies
                from PIL import Image
                import numpy as np
                metadata = dict(selected_reference=record, target_sky_mask=record.get("_sky_mask"), ha_adoption=adopted)
                saved = adopted.get("preview")
                if (active_effect(dict(reference=path, meteorcraft_ui=metadata)) and saved
                        and ha_jobs.file_signature(saved[0]) == saved[1:]):
                    ref = Panorama(adopted["panorama"], cancelled, self._files_dir)
                    with Image.open(saved[0]) as stored:
                        if stored.size == ref.preview:
                            stamps = tuple((p,[n,t]) for p,n,t in dependencies(adopted))
                            return ({"base": image, "composite": np.array(stored)}, ref.native,
                                    inputs, stamps, DetailSource(ref, adopted))
            return {"base": image}, size, inputs, inputs

        self._start_job(tr("正在读取工程底图预览…"), overview, ready)

    def _select_preview(self, view):
        self.image.setFocus(Qt.OtherFocusReason)
        self._preview(view)

    @staticmethod
    def _preview_layer(layer):
        return {"path": layer["path"], "signature": layer["signature"], "mode": layer["mode"],
                "separation": layer["separation"], "model": layer["model"],
                "background_samples": deepcopy(layer["background_samples"])}

    def _preview(self, view):
        if self.busy or not self.isEnabled():
            return
        self._cancel_live_preview()
        current = self._current_layer()
        self._preview_mode = "emission" if view == "emission" and current else "composite"
        base_current = self._base_current()
        available = self._ready_layers() if base_current else []
        view = self._refresh_view(available)
        if view == "raw":
            self._initial_preview_timer.stop()
            self._auto_preview_attempted = True
            self._overview = None
            self._show_overview()
            layer = deepcopy(current)

            def show_raw(array):
                self._overview = (QPixmap.fromImage(qimage(array)), "raw")
                self._show_overview()
                self._message(tr("正在查看当前 Hα 原图。"))

            self._start_job(tr("正在读取 Hα 原图…"), lambda cancelled, report: ha_jobs.raw_preview(layer, cancelled),
                            show_raw)
            return
        if view == "emission" and self._emission_path != current["path"]:
            self._preview_cache.pop("emission", None)
        if view == "base":
            self._invalidate_preview_cache()
        cached = self._preview_cache.get(view)
        if cached and ha_jobs.signatures_current(cached[0]):
            self._use_preview(view)
            self._refresh_controls()
            self._message(tr("正在查看{v0}。", v0=VIEW_NAMES[view]))
            return
        if cached:
            if view == "base":
                self._preview_cache.clear()
            else:
                self._invalidate_preview_cache()
        if not base_current:
            self._overview = None
            self._show_overview()
            self._refresh_controls()
            self._message(tr("固定底图已变化或不可用，请重新选择。") if self._state["base"] else PANORAMA_HINT)
            return
        if self._overview and self._overview[1] == "raw":
            self._overview = None
            self._show_overview()
        if self._blink_frames is not None:
            self._show_overview()

        # Models are replaced wholesale on re-registration and only read by preview workers.
        selected = [current] if view == "emission" else [layer for layer in available if layer["include"]]
        layers = [self._preview_layer(layer) for layer in selected]
        settings = deepcopy(self._state["settings"]) if layers else DEFAULT_SETTINGS

        def ready(result):
            rendered = self._cache_rendered_preview(result, view, layers)
            self._preview_mode = "composite" if rendered == "base" else rendered
            self._message(tr("{v0}预览已更新。", v0=VIEW_NAMES[rendered]))

        self._base_job(tr("正在生成预览…"), lambda path, record, cancelled, report:
                       ha_jobs.render_preview(path, layers, settings, cancelled, record=record, want_detail=True), ready)

    def _cache_rendered_preview(self, result, view, layers):
        images, size, base_inputs, signal_inputs, *sources = result
        if view == "composite":
            self._set_detail_source(sources[0] if sources else None)
        # Keep group composites and individual emission previews in their own cache entries.
        if view == "emission":
            images.pop("composite", None)
        if len(layers) != 1:
            images.pop("emission", None)
        elif "emission" in images:
            self._emission_path = layers[0]["path"]
        return self._store_preview((images, size, base_inputs, signal_inputs), view)

    def _store_preview(self, result, view):
        images, size, base_inputs, signal_inputs = result
        for mode, array in images.items():
            self._preview_cache[mode] = (base_inputs if mode == "base" else signal_inputs,
                                         QPixmap.fromImage(qimage(array)))
        self._image_size = size
        rendered = view if view in images else "base"
        self._use_preview(rendered)
        return rendered

    def _use_preview(self, view):
        comparing, self._comparing = self._comparing, False
        image = self._preview_cache[view][1]
        if comparing or self._overview is None or self._overview[0] is not image or self._blink_frames is not None:
            self._overview = (image, view)
            self._show_overview(keep_position=True)

    def _show_overview(self, *, keep_position=False):
        keep_position = keep_position and self._blink_frames is None
        self._stop_blink()
        if self._overview is not None:
            image, view = self._overview
            size = (image.width(), image.height()) if view == "raw" else self._image_size
            leaving_empty = self.empty_exit.prepare(not image.isNull())
            self.canvas_stack.setCurrentWidget(self.image)
            self.image.set_overview(image, size, keep_position=keep_position)
            self.zoom_bar.show()
            if leaving_empty:
                self.empty_exit.play()
                reveal(self.zoom_bar.scale)
        else:
            self.empty_exit.prepare(False)
            self.image.set_image(None)
        self.detail.invalidate()
        self._update_region_overlay()

    def _clear_view(self):
        self._cancel_live_preview()
        self._reset_detail()
        self._overview = None
        self._comparing = False
        self._preview_cache.clear()
        self._preview_mode = "composite"
        self._image_size = None
        self._auto_preview_attempted = False
        self._selecting_region = False
        self._region_start = None
        self._sampling_path = None
        self._point = None
        self._show_overview()

    def _compare_base(self, pressed):
        if not pressed:
            if self._comparing:
                self._comparing = False
                self._show_overview(keep_position=True)
            return
        base = self._preview_cache.get("base")
        if (base and self._overview and self._overview[1] == "composite"
                and not self.busy and self._blink_frames is None):
            self._comparing = True
            self.detail.invalidate()
            self.image.set_overview(base[1], self._image_size, keep_position=True)
            self.image.set_crop_overlay(None)

    def _blink(self):
        if self._blink_frames is not None:
            self._show_overview()
            self._refresh_controls()
            return
        layer = deepcopy(self._current_layer())
        if layer:
            center = self._point or layer["coverage"].get("center")
            self._base_job(tr("正在读取原像素核验区域…"), lambda path, record, cancelled, report:
                           ha_jobs.blink_images(path, layer, center, cancelled, record=record), self._start_blink)

    def _start_blink(self, result):
        if not self.isVisible():
            return
        base, warped, self._blink_bbox = result
        self._selecting_region = False
        self._region_start = None
        self._sampling_path = None
        self._blink_frames = (qimage(base), qimage(warped))
        self._blink_index = 1
        self.image.set_crop_overlay(None)
        self.image.set_coverage_outlines([], None)
        self.image.set_background_samples([], None)
        self._tick_blink()
        self.image.original_pixels()
        self._blink_timer.start()
        self._message(tr("正在交替查看固定底图和选中 Hα 的同一片原像素。"))

    def _tick_blink(self):
        self.image._source_size = ()
        self._blink_index = 1 - self._blink_index
        self.image.set_image(self._blink_frames[self._blink_index])
        title = tr("Hα 原像素") if self._blink_index else tr("固定底图原像素")
        x, y = self._blink_bbox[:2]
        self._message(tr("{title}  ·  左上角 ({x}, {y}) px", title=title, x=x, y=y))

    def _stop_blink(self):
        self._blink_timer.stop()
        self._blink_frames = None
        self._blink_bbox = None

    def hideEvent(self, event):
        self._sampling_path = None
        if self._blink_frames is not None:
            self._show_overview()
        self._refresh_controls()
        super().hideEvent(event)

    def closeEvent(self, event):
        self._cancel_live_preview()
        super().closeEvent(event)

    def _select_region(self):
        if self._blink_frames is not None:
            self._show_overview()
        self._sampling_path = None
        self._selecting_region = not self._selecting_region
        self._region_start = None
        self._refresh_controls()
        self._message(tr("在画面上点击矩形的第一个角。") if self._selecting_region else tr("已取消框选。"))

    def _canvas_point(self, x, y):
        if (self._image_size is None or not self._overview or self._overview[1] == "raw"
                or self._blink_frames is not None or self.busy or not self._base_current()):
            return
        point = image_point(x, y, self._image_size)
        if self._sampling_path:
            self._add_sample([round(value) for value in point])
        elif not self._selecting_region:
            self._point = point
            self._message(tr("原像素核验中心设为 ({v0}, {v1})。", v0=round(point[0]), v1=round(point[1])))
        elif self._region_start is None:
            self._region_start = point
            self._message(tr("点击矩形的对角。"))
        else:
            start, self._region_start = self._region_start, None
            self._selecting_region = False
            x0, x1 = sorted((round(start[0]), round(point[0])))
            y0, y1 = sorted((round(start[1]), round(point[1])))
            self._set_setting("region", [x0, y0, x1 + 1, y1 + 1])
            self._refresh_controls()

    def _select_samples(self):
        if self._sampling_path:
            self._sampling_path = None
            self._message(tr("已结束选点。刷新星云或合成预览可查看变化。"))
        elif layer := self._current_layer():
            self._sampling_path = layer["path"]
            self._selecting_region = False
            self._region_start = None
            self._message(tr("在所选片的覆盖轮廓内，点击几处没有星云和亮星的天空。"))
        self._refresh_controls()

    def _add_sample(self, point):
        layer = self._current_layer()
        if not layer or layer["path"] != self._sampling_path or layer not in self._ready_layers():
            self._sampling_path = None
            self._refresh_controls()
            return
        if not self.image.coverage_contains(point, self._image_size):
            self._message(tr("请选择当前片覆盖范围内的天空。"))
            return
        samples = layer["background_samples"]
        if point not in samples:
            samples.append(point)
            self._invalidate_preview_cache()
            self._refresh_controls()
            self._persist()
            self._message(tr("已记录本片第 {v0} 处空天样本 ({v1}, {v2})。", v0=len(samples), v1=point[0], v2=point[1]))

    def _clear_samples(self):
        layer = self._current_layer()
        if layer and layer["background_samples"]:
            layer["background_samples"].clear()
            self._invalidate_preview_cache()
            self._refresh_controls()
            self._persist()
            self._message(tr("已清除本片空天样本。刷新预览后使用自动估计。"))

    def _clear_region(self):
        self._selecting_region = False
        self._region_start = None
        self._set_setting("region", None)

    def _update_region_overlay(self):
        region = self._state["settings"]["region"]
        if (region and self._image_size and self._overview and self._overview[1] != "raw" and self._blink_frames is None and not self._sampling_path and
                (self._selecting_region or self._overview is not None and self._overview[1] != "base")):
            width, height = self._image_size
            self.image.set_crop_overlay([region[0] / width, region[1] / height,
                                         region[2] / width, region[3] / height])
        else:
            self.image.set_crop_overlay(None)

    def _update_coverage_overlay(self, chosen):
        groups = []
        if self._overview is not None and self._overview[1] != "raw" and self._blink_frames is None:
            for layer in chosen:
                if coverage := layer.get("coverage"):
                    groups.append((_coverage_outlines(coverage), coverage["bbox"]))
        self.image.set_coverage_outlines(groups, self._image_size)
