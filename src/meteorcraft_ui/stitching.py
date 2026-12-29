"""Run the desktop panorama preview with the project's current base photos."""
from base64 import b64decode, b64encode
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4

from PyQt6 import QtCore, QtGui, QtWidgets

from .application.panorama import PROJECTION_LABELS, panorama_parameters
from .backend.preparation import panorama_mode
from .stitch_export import StitchExportWorker


# Approximate workflow completion; counted stages advance with actual work units.
_PREVIEW_STAGES = (
    ("建立 Hugin", 2, 2), ("匹配同名点并求解", 3, 3),
    ("读取原片缩略亮度", 3, 4), ("提取匹配缩略图特征", 4, 12), ("快速缩略图匹配", 12, 25),
    ("原片精配", 25, 37), ("补搜弱连接", 37, 42),
    ("原片补配弱连接", 42, 55), ("在原片上核对暗星", 54, 55), ("在原片上补搜弱连接", 55, 59),
    ("快速匹配未完成", 60, 60), ("提取照片特征", 60, 63),
    ("匹配同名点 ·", 63, 63), ("优化相机姿态", 64, 64),
    ("核对跨时星点", 68, 68), ("优化全景曝光", 72, 72),
    ("复用已求解", 76, 76), ("测量原片覆盖", 77, 77),
    ("检查天空和地景", 78, 83), ("定位天空中心", 84, 84),
    ("重投影原片", 85, 85), ("核对原片重投影", 89, 89),
    ("自动选缝与多频段融合", 90, 90), ("核对融合输出", 97, 97),
    ("生成色彩管理预览", 99, 99),
)


def _preview_percent(message, previous):
    for prefix, start, end in _PREVIEW_STAGES:
        if message.startswith(prefix):
            fraction = re.search(r"(\d+)/(\d+)", message)
            if fraction and int(fraction[2]):
                start += (end - start) * min(int(fraction[1]), int(fraction[2])) // int(fraction[2])
            return max(previous, start)
    return previous


def _selection(project):
    return tuple(Path(row["path"]) for row in project.get("sources", [])
                 if row.get("usage") in ("base", "both") and row.get("base_enabled", row.get("enabled", True)))


def _origin_seams(record, geometry, pixels, session):
    from meteor_align.preview_seams import PreviewSeams
    from .application.reference_actions import _plain_path
    saved = record["stitch_geometry"]
    signed = record.get("preview_ownership")
    archive = None
    if signed:
        path = _plain_path(Path(signed[0]))
        root = session.files_dir / "panoramas"
        if path.parent == root and path.suffix == ".npz" and session._backend.signature(path) == signed:
            data = path.read_bytes()
            if sha256(data).hexdigest() == path.stem:
                archive = data
    seams = PreviewSeams.restore([row[0] for row in saved["sources"]], geometry, pixels, archive)
    return seams if seams and list(seams.sources) == saved["sources"] else None


def _signature(paths):
    result = []
    for path in paths:
        info = path.stat()
        result.append((str(path.resolve()), info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino))
    return tuple(result)


# Bump when the control-point, lens or camera solving recipe changes.
_SOLVER = "native-luminance-stars-v2"
_FULL_SOLVER = "hugin-assistant-v1"
# Previously saved, validated camera poses remain usable for their original photos.
_READABLE_SOLVERS = (_SOLVER, _FULL_SOLVER, "original-stars-sky-pose-v1", "proxy-original-weak-links-v1")


def _saved_alignment(project, signatures):
    metadata = project.get("meteorcraft_ui")
    record = metadata.get("camera_solution") if isinstance(metadata, dict) else None
    if (not isinstance(record, dict) or record.get("solver") not in _READABLE_SOLVERS
            or record.get("sources") != [list(item) for item in signatures]):
        return None
    try:
        data = b64decode(record["pto"], validate=True)
    except (KeyError, TypeError, ValueError):
        return None
    return data if data and sha256(data).hexdigest() == record.get("sha256") else None


class StitchWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(str)
    composition_frame = QtCore.pyqtSignal(QtGui.QImage)

    def publish_frame(self, pixels):
        if pixels is None:
            self.composition_frame.emit(QtGui.QImage())
            return
        height, width = pixels.shape[:2]
        image = QtGui.QImage(pixels.data, width, height, pixels.strides[0], QtGui.QImage.Format.Format_RGBA8888)
        self.composition_frame.emit(image.copy())

    def __init__(self, paths, mode, projection, alignment, parent):
        super().__init__(parent)
        self.project_path = None
        self.paths, self.mode, self.projection = paths, mode, projection
        self.cancelled = Event()
        self.alignment = alignment
        self.rotation = 0.
        self.reused_alignment = False
        self.preview_seams = None
        self.replay_geometry = None
        self.showing_composition = False
        self.solver = None
        self.image = QtGui.QImage()
        self.source_profile_name = None
        self.preview_tiff = None
        self.chosen = ""
        self.composition = self.native_size = None
        self.error = ""

    def run(self):
        from meteor_align import storage
        try:
            from meteor_align.desktop_stitch import _validate_alignment, render_preview, straight_input_bytes

            from meteor_align.native29 import run_preview
            if run_preview(self):
                return
            attempt = storage.cache_dir("desktop-stitch") / uuid4().hex
            # Photometry and the initial framing preview can read originals concurrently.
            budget = 100_000_000 + 16_000_000 * len(self.paths) + 2 * straight_input_bytes(self.paths)
            from contextlib import ExitStack
            with ExitStack() as stack:
                attempt = storage.reserve_preview_work(stack, attempt, budget, self.project_path)
                attempt.mkdir()
                try:
                    with TemporaryDirectory(dir=attempt) as temp:
                        root = Path(temp)
                        previous = None
                        if self.alignment:
                            previous = root / "previous.pto"
                            previous.write_bytes(self.alignment)
                            try:
                                _validate_alignment(previous, tuple(path.resolve() for path in self.paths))
                            except (ValueError, KeyError, IndexError):
                                previous = None
                                self.progress.emit("已保存的相机解无效，正在重新匹配原片")
                        work = root / "render"
                        work.mkdir()
                        from meteor_align.preview_seams import PreviewSeams
                        self.preview_seams = PreviewSeams(self.paths)
                        if self.replay_geometry is not None:
                            from meteor_align.desktop_stitch import rebuild_preview_seams
                            self.composition, self.native_size, self.source_profile_name = self.replay_geometry
                            tiff, image = rebuild_preview_seams(self.paths, self.composition, work,
                                self.progress.emit, self.cancelled.is_set, self.preview_seams)
                            self.preview_tiff = tiff.read_bytes()
                            self.image = QtGui.QImage(str(image))
                            if self.image.isNull():
                                raise ValueError("无法读取重建的底图预览。")
                            self.chosen = self.projection
                            self.reused_alignment = True
                            return
                        result = render_preview(self.paths, self.mode, self.projection, work,
                                                self.progress.emit, self.cancelled.is_set,
                                                alignment=previous, rotation=self.rotation,
                                                on_composition_frame=self.publish_frame,
                                                preview_seams=self.preview_seams)
                        if self.cancelled.is_set():
                            return
                        self.image = QtGui.QImage(str(result["image"]))
                        if self.image.isNull():
                            raise ValueError("无法读取生成的预览。")
                        display_space = QtGui.QColorSpace(QtGui.QColorSpace.NamedColorSpace.SRgb)
                        if self.image.colorSpace().isValid() and self.image.colorSpace() != display_space:
                            self.image = self.image.convertedToColorSpace(display_space)
                        self.source_profile_name = result.get('source_profile_name')
                        self.preview_tiff = Path(result["tiff"]).read_bytes()
                        self.chosen = result["projection"]
                        self.composition = result["composition"]
                        self.native_size = result["native_size"]
                        if self.preview_seams is not None:
                            try:
                                self.preview_seams.store(self.composition, self.preview_tiff)
                            except (ValueError, OSError, MemoryError):
                                pass  # The current session can still use its in-memory ownership.
                        self.alignment = Path(result["alignment"]).read_bytes()
                        self.reused_alignment = previous is not None
                        self.solver = _SOLVER if result["used_proxy_matches"] else _FULL_SOLVER
                finally:
                    attempt.rmdir()
        except Exception as exc:
            self.error = str(exc) or exc.__class__.__name__


class OverviewWorker(QtCore.QThread):
    """Refine the overview from the saved camera solution at display resolution."""

    def run(self):
        from contextlib import ExitStack
        from meteor_align import storage
        from meteor_align.desktop_stitch import export_requirements, render_export

        try:
            options = dict(width=self.width, format="png", bits=8, color="srgb")
            work, output = export_requirements(self.composition, self.native_size, options)
            with ExitStack() as stack:
                attempt = storage.cache_dir("desktop-stitch") / uuid4().hex
                attempt = storage.reserve_preview_work(stack, attempt, work + output, self.project_path)
                attempt.mkdir()
                stack.callback(attempt.rmdir)
                root = Path(stack.enter_context(TemporaryDirectory(dir=attempt)))
                scratch = root / "work"
                scratch.mkdir()
                png = root / "overview.png"
                render_export(self.paths, self.composition, self.native_size, options, scratch, png,
                              lambda _: None, self.isInterruptionRequested)
                self.image = QtGui.QImage(str(png))
                if self.image.isNull():
                    raise ValueError("无法读取高清总览。")
        except Exception as exc:
            self.error = str(exc)


class StitchController(QtCore.QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.page = owner.window._panorama
        self.overview_worker = None
        self.page.rotation.editingFinished.connect(self._rotate)
        slider = self.page.rotation_slider
        slider.valueChanged.connect(self._slide)
        slider.sliderReleased.connect(self._rotate)
        self.frame_base = None
        self.frame_record = None
        self.overview_timer = QtCore.QTimer(self)
        self.overview_timer.setSingleShot(True)
        self.overview_timer.setInterval(450)
        self.overview_timer.timeout.connect(self._refine_overview)
        self.page.view.viewport_resized.connect(self.overview_timer.start)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self._stop_overview)
        self.worker = None
        self.geometry_key = self.view_key = None
        self.controls = None
        self.preview_image = None
        self._pending_mode = None
        self._pending_preview_click = None
        self.alignment = None
        self.composition = self.native_size = None
        self.source_profile_name = None
        self.preview_tiff = None
        self.outcome = None
        self.preview_seams = None
        self.page.mode.activated.connect(self.set_mode)
        self.page.projection.activated.connect(self.set_projection)
        self.page.start.clicked.connect(self.start)
        self.page.export_button.clicked.connect(self.choose_export)
        owner.window.cancel_processing_requested.connect(self.cancel)
        owner.window.settings_project_busy_changed.connect(self.busy_changed)
        from meteor_align import storage
        from .viewport_detail import ViewportDetail
        try:
            enabled = storage.config()["wheel_detail"]
        except (ValueError, OSError) as error:
            enabled = False
            self.page.detail_toggle.setToolTip(str(error))
        self.page.detail_toggle.setChecked(enabled)
        self.detail = ViewportDetail(self.page.view, self._detail_context, enabled,
                                     get_seams=lambda: self.preview_seams, get_project_path=lambda: owner.session.path)
        self.detail.detail_error.connect(self.page.show_detail_error)
        self.page.view.image_replaced.connect(self.page.show_detail_error)
        self.detail.status_hint.connect(self.page.detail_toggle.setToolTip)
        self.page.detail_toggle.toggled.connect(self._set_detail)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.detail.stop)

        from .press_loupe import PressLoupe
        try:
            loupe_enabled = storage.config()["press_loupe"]
        except (ValueError, OSError):
            loupe_enabled = False
        self.page.loupe_enabled.setChecked(loupe_enabled)
        self.loupe = PressLoupe(self.page.view, self._loupe_context, self._loupe_renderer,
                                get_project_path=lambda: owner.session.path)
        self.page.loupe_enabled.toggled.connect(self._set_loupe)
        from .local_composition import LocalComposition
        self.local = LocalComposition(self)

    def _loupe_context(self):
        if (self.page.loupe_enabled.isChecked() and self.preview_seams is not None
                and self.preview_seams.owners is not None):
            return self._detail_context()

    def _loupe_renderer(self, composition, size, paths):
        seams = self.preview_seams
        if seams is None:
            raise ValueError("当前构图没有可用的圆镜接缝。")
        return seams.renderer(composition, size, paths)

    def _set_loupe(self, enabled):
        from meteor_align import storage
        try:
            storage.save_config({"press_loupe": enabled})
        except (OSError, ValueError) as error:
            with QtCore.QSignalBlocker(self.page.loupe_enabled):
                self.page.loupe_enabled.setChecked(not enabled)
            self.owner.window.show_error(str(error))
            return
        self.loupe.reset()

    def _detail_context(self):
        if (not self.local.pending and self.composition is not None and self.native_size and not self.owner.busy
                and not self.page.rotation_slider.isSliderDown() and self.owner.session.project):
            return self.composition, self.native_size, _selection(self.owner.session.project)
        return None

    def _set_detail(self, enabled):
        from meteor_align import storage
        try:
            storage.save_config({"wheel_detail": enabled})
        except (OSError, ValueError) as error:
            with QtCore.QSignalBlocker(self.page.detail_toggle):
                self.page.detail_toggle.setChecked(self.detail.enabled)
            self.owner.window.show_error(str(error))
            return
        self.page.show_detail_error()
        self.detail.set_enabled(enabled)

    def _stop_overview(self):
        self.overview_timer.stop()
        if self.overview_worker:
            self.overview_worker.requestInterruption()
            self.overview_worker.wait()

    def _slide(self, value):
        if not self.view_key or self.view_key[1] != "surround" or self.owner.busy:
            return
        angle = value / 10.
        self.page.rotation.setValue(angle)
        self.page.view.frame_rotation(angle - self.view_key[3])
        if not self.page.rotation_slider.isSliderDown():
            self._rotate()

    def _sync_rotation(self, angle):
        self.page.rotation.setValue(angle)
        with QtCore.QSignalBlocker(self.page.rotation_slider):
            self.page.rotation_slider.setValue(round(angle*10))

    def _rotate(self):
        if self.owner.busy or not self.view_key or self.view_key[1] != "surround":
            return
        angle = self.page.rotation.value()
        self._sync_rotation(angle)
        if angle == self.view_key[3]:
            return
        session = self.owner.session
        if self.composition is None:
            session.set_panorama_parameters({"framing": {"rotation": angle}})
            self.owner._refresh()
            return
        from meteor_align.surround_framing import rotated_preview
        from meteor_align import storage
        from meteor_align.panorama_encoding import encode_panorama
        from .application.reference_actions import generated_image
        self.page.view.frame_rotation(angle - self.view_key[3])
        if self.overview_worker:
            self.overview_worker.requestInterruption()
        try:
            if self.frame_base is None:
                self.frame_base = (self.preview_tiff, self.composition, self.native_size, self.view_key[3],
                                   self.page.view.frame_scale, self.frame_record)
            pixels, geometry, size, original_angle, scale, original_record = self.frame_base
            with ExitStack() as stack:
                attempt = storage.cache_dir("desktop-stitch") / uuid4().hex
                estimate = self.preview_image.width()*self.preview_image.height()*36 + 16_000_000
                attempt = storage.reserve_preview_work(stack, attempt, estimate, session.path)
                attempt.mkdir()
                stack.callback(attempt.rmdir)
                folder = Path(stack.enter_context(TemporaryDirectory(dir=attempt)))
                output, framed, native = rotated_preview(folder, pixels, geometry, size, angle-original_angle, scale)
                png = folder / "display.png"
                encode_panorama(output, png, dict(format="png", bits=8, color="srgb"))
                image = QtGui.QImage(str(png))
                if image.isNull():
                    raise ValueError("无法读取旋转构图。")
                tiff = output.read_bytes()
            record = generated_image(session, (None, session.path), tiff, framed,
                                     [row[:3] for row in self.geometry_key[1]])
            record.update(mode="surround", projection="surround", rotation=angle, native_size=list(native),
                          source_profile=self.source_profile_name, rotation_ready=True)
            if original_record:
                record["rotation_origin"] = original_record
            seams = None
            if original_record:
                from .application.reference_actions import save_preview_ownership
                try:
                    origin = _origin_seams(original_record, geometry, pixels, session)
                    if origin:
                        seams = origin.rotated(framed, tiff, angle-original_angle, scale)
                        save_preview_ownership(session, record, seams, framed, tiff)
                except (OSError, KeyError, ValueError, MemoryError):
                    seams = None
            with session.edit():
                session.store_stitch_preview(record)
                session.set_panorama_parameters({"framing": {"rotation": angle}})
            self.view_key = (*self.view_key[:3], angle)
            self.frame_record = record
            self.preview_image, self.preview_tiff = image, tiff
            self.loupe.reset()
            self.preview_seams = seams
            self.composition, self.native_size = framed, native
            self.page.view.replace_framed_image(image)
            self.page.view._source_size = self.native_size
            self.page.view._show_zoom()
            self.overview_timer.start()
            self.owner._refresh()
        except (OSError, ValueError, RuntimeError) as error:
            self.page.view.frame_rotation(0)
            self._sync_rotation(self.view_key[3])
            self.owner.window.show_error(str(error))

    def _refine_overview(self):
        view = self.page.view
        if not self.native_size or not view.isVisible() or not view._fit or self.owner.busy or self.local.pending:
            return
        viewport = view.viewport().size() - QtCore.QSize(4, 4)
        target = QtCore.QSize(*self.native_size).scaled(viewport * view.devicePixelRatioF(),
                                                       QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        width = min(target.width(), self.native_size[0])
        if view._source_image is None or width <= view._source_image.width():
            return
        if self.overview_worker:
            return
        worker = self.overview_worker = OverviewWorker(self)
        worker.composition, worker.native_size = self.composition, self.native_size
        worker.project_path = self.owner.session.path
        worker.paths = _selection(self.owner.session.project)
        worker.width, worker.key = width, self.view_key
        worker.error, worker.image = "", None
        worker.finished.connect(self._overview_ready)
        worker.start()

    def _overview_ready(self):
        worker = self.overview_worker
        self.overview_worker = None
        if worker.key == self.view_key and not self.owner.busy and not worker.isInterruptionRequested():
            if worker.error:
                self.page.status.setToolTip("高清总览：" + worker.error)
            elif self.page.view._fit and not self.page.rotation_slider.isSliderDown():
                self.page.view.set_image(worker.image, self.page.view.frame_scale)
                self.page.status.setToolTip("")
                self.overview_timer.start()
        elif self.native_size:
            self.overview_timer.start()
        worker.deleteLater()

    def set_mode(self, index):
        mode = self.page.mode.itemData(index)
        if self.owner.busy:
            if self.owner.recovery.capturing:
                self._pending_mode = mode
            return
        self.owner.session.set_panorama_mode(mode)
        self.owner._refresh()

    def flush_mode(self):
        mode, self._pending_mode = self._pending_mode, None
        if mode is not None:
            self.owner.session.set_panorama_mode(mode)
            self.owner._refresh()

    def set_projection(self, index):
        if not self.owner.busy:
            projection = self.page.projection.itemData(index)
            if self.view_key and self.view_key[2] == projection:
                return
            rerender = self.alignment is not None
            framing = self.local.values() if self.local.record else None
            self.owner.session.set_panorama_parameters({"projection": projection})
            self.owner._refresh()
            if rerender:
                self._start_preview(framing)

    def busy_changed(self, busy):
        if busy:
            self.detail.reset()
            self.loupe.reset()
        self.page.context.setEnabled(not busy)
        if not busy and self.controls is not None:
            self.page.update(*self.controls, self.owner.busy, self._display_outcome(),
                             can_export=self.composition is not None)

    def refresh(self, project):
        reference = (project.get("meteorcraft_ui") or {}).get("selected_reference") or {}
        external = reference if (reference.get("flavor") == "external" and reference.get("image_signature")
                                 and reference.get("image") == project.get("reference")) else None
        self.page.set_shared_reference(external, self.owner.session.path)
        self.page.has_ha = any(row.get("usage") == "ha" and row.get("ha_enabled", row.get("enabled", True))
                               for row in project.get("sources", []))
        mode = panorama_mode(project) if project.get("panorama_mode_confirmed") else ""
        projection = "surround" if mode == "surround" else panorama_parameters(project)["projection"]
        paths = _selection(project)
        try:
            signatures = _signature(paths)
        except OSError:
            signatures = tuple(str(p) for p in paths)
        geometry = (self.owner.session.material_token, signatures)
        if geometry != self.geometry_key:
            self.alignment = _saved_alignment(project, signatures)
            self.geometry_key = geometry
        angle = panorama_parameters(project)["framing"]["rotation"] if mode == "surround" else 0.
        view = (geometry, mode, projection, angle)
        if view != self.view_key:
            self.local.load(None)
            self.detail.reset()
            self.loupe.reset()
            self.preview_seams = None
            self._sync_rotation(angle)
            self.frame_base = self.frame_record = None
            if self.overview_worker:
                self.overview_worker.requestInterruption()
            self.page.view.set_image(None)
            self.source_profile_name = None
            self.preview_tiff = None
            self.preview_image = None
            self.outcome = None
            self.composition = self.native_size = None
            self.view_key = view
            self._restore_preview(project, signatures, mode, projection)
            if mode == "local" and self.composition and self.frame_record:
                self.local.load(dict(self.frame_record,native_size=list(self.native_size),projection=projection))
        self.page.loupe_enabled.setToolTip(
            "按住左键在指针旁查看 50% 原片细节，松开收起；直接拖动可平移。"
            if self.preview_seams is not None and self.preview_seams.owners is not None
            else "生成融合预览并取得当前构图接缝后，可按住左键查看原片细节。")
        self.controls = mode, projection, len(paths)
        self.page.update(*self.controls, self.owner.busy, self._display_outcome(),
                         can_export=self.composition is not None)

    def _display_outcome(self):
        from meteor_align.desktop_stitch import mercator_notice
        notice = mercator_notice(self.composition)
        if self.outcome and notice:
            title, message = self.outcome
            return title, message + ' · ' + notice
        return self.outcome

    def _restore_preview(self, project, signatures, mode, projection):
        from meteor_align.desktop_stitch import _Native, _native_size, _export_layout, _composition_parts, _panorama_fields
        from meteor_align.panorama_encoding import encode_panorama
        from .application.reference_actions import _plain_path
        meta = project.get("meteorcraft_ui", {})
        record = meta.get("stitch_preview") or meta.get("generated_reference")
        if not isinstance(record, dict) or not mode or not self.owner.session.path:
            return
        try:
            geometry = record["stitch_geometry"]
            missing_inputs = bool(signatures) and isinstance(signatures[0], str)
            if missing_inputs:
                if [Path(row[0]) for row in geometry["sources"]] != list(_selection(project)):
                    return
            elif geometry["sources"] != [list(row[:3]) for row in signatures]:
                self.outcome = "请检查底图原片", "原片不可用或参与拼接的素材已变化，已暂停恢复已保存的几何与接缝。"
                return
            if record.get("rotation", 0.) != self.view_key[3]:
                return
            if "mode" in record and (record["mode"], record["projection"]) != (mode, projection):
                return
            root = self.owner.session.files_dir / "panoramas"
            def verified(signed, suffix):
                path = _plain_path(Path(signed[0]))
                if path.parent != root or path.suffix != suffix or self.owner.session._backend.signature(path) != signed:
                    raise ValueError("工程预览文件已变化")
                data = path.read_bytes()
                if sha256(data).hexdigest() != path.stem:
                    raise ValueError("工程预览内容已变化")
                return data
            from meteor_align import native29
            composition = verified(geometry["pto"], ".mcs" if Path(geometry["pto"][0]).suffix == ".mcs" else ".pto")
            if "mode" not in record:
                # Historical 360 projects always use the zenith-centred stereographic view.
                if mode != "surround" or _panorama_fields(_composition_parts(composition)[0])[0] != 4:
                    return
            pixels = verified(record["image_signature"], ".tif")
            with TemporaryDirectory(dir=root) as folder:
                directory = Path(folder)
                png = directory / "display.png"
                encode_panorama(Path(record["image_signature"][0]), png, dict(format="png", bits=8, color="srgb"))
                image = QtGui.QImage(str(png))
                if image.isNull():
                    return
                if missing_inputs:
                    self.page.view.set_image(image)
                    self.outcome = "请检查底图原片", "当前显示已保存的普通预览。重新连接原片后可查看高清细节。"
                    return
                native = record.get("native_size") or _native_size(_Native(directory, lambda: False),
                    _export_layout(composition, directory / "layout.pto", record["size"]))
            from meteor_align.desktop_framing import unpack as unpack_native
            raw, _local = unpack_native(composition)
            if native29.native(raw):
                native29.load(raw, _selection(project), None if _local else pixels)
                if _local:
                    origin = record.get("local_origin") or record.get("rotation_origin")
                    if not origin or tuple(native) != tuple(_local["native"]) or list(record["size"]) != _local["target"]["size"]:
                        raise ValueError("构图缺少匹配的原始画布")
                    if verified(origin["stitch_geometry"]["pto"], ".mcs") != raw:
                        raise ValueError("原始构图已变化")
                    native29.load(raw, _selection(project), verified(origin["image_signature"], ".tif"))
                if not _local and tuple(native) != tuple(native29.head(raw)["native"]):
                    raise ValueError("底图原生尺寸不符")
            self.preview_tiff, self.preview_image = pixels, image
            self.composition, self.native_size = composition, tuple(native)
            self.source_profile_name = record.get("source_profile")
            self.frame_record = record
            from meteor_align.preview_seams import PreviewSeams
            archive = None
            if record.get("preview_ownership"):
                try:
                    archive = verified(record["preview_ownership"], ".npz")
                except (OSError, ValueError, IndexError, KeyError, TypeError):
                    pass
            try:
                self.preview_seams = PreviewSeams.restore(_selection(project), composition, pixels, archive)
                if self.preview_seams is not None and not self.preview_seams.from_project:
                    from .application.reference_actions import save_preview_ownership
                    migrated = dict(record)
                    try:
                        save_preview_ownership(self.owner.session, migrated, self.preview_seams, composition, pixels)
                        self.owner.session.store_stitch_preview(migrated)
                        self.frame_record = record = migrated
                    except (ValueError, OSError):
                        pass
            except (ValueError, OSError, MemoryError):
                self.preview_seams = None
            scale = 1.
            if mode == "surround":
                from meteor_align.surround_framing import safe_scale
                import io
                import tifffile
                def padding(data, saved):
                    return 1. if saved.get("rotation_ready") else safe_scale(tifffile.imread(io.BytesIO(data))[..., 3])
                scale = padding(pixels, record)
                original = record.get("rotation_origin")
                if original:
                    try:
                        if original["stitch_geometry"]["sources"] != geometry["sources"]:
                            raise ValueError("旋转前后的参与原片不一致。")
                        original_pixels = verified(original["image_signature"], ".tif")
                        original_pto = verified(original["stitch_geometry"]["pto"], ".mcs" if native29.native(raw) else ".pto")
                        if native29.native(raw) and original_pto != raw:
                            raise ValueError("原始构图与预览不一致")
                        original_size = original["native_size"]
                        self.frame_base = (original_pixels, original_pto, original_size, original.get("rotation", 0.),
                                           padding(original_pixels, original), original)
                    except (KeyError, IndexError, TypeError, OSError, ValueError):
                        self.frame_base = None
                if self.frame_base and self.preview_seams is None:
                    from meteor_align.surround_framing import rotated_preview
                    from .application.reference_actions import save_preview_ownership
                    import numpy as np
                    try:
                        origin = _origin_seams(original, original_pto, original_pixels, self.owner.session)
                        if origin:
                            delta = record["rotation"] - original.get("rotation", 0.)
                            factor = self.frame_base[4]
                            with TemporaryDirectory(dir=root) as folder:
                                replay, expected, expected_size = rotated_preview(
                                    Path(folder), original_pixels, original_pto, original_size, delta, factor)
                                def geometry_lines(pto):
                                    return [line for line in pto.splitlines() if line.strip() and
                                            (not line.startswith(b"#") or line.startswith(b"# meteorcraft-render "))]
                                if (geometry_lines(expected) != geometry_lines(composition)
                                        or tuple(native) != tuple(expected_size)
                                        or not np.array_equal(tifffile.imread(replay), tifffile.imread(io.BytesIO(pixels)))):
                                    raise ValueError("旋转谱系与当前画面或机位不一致。")
                            seams = origin.rotated(composition, pixels, delta, factor)
                            migrated = dict(record)
                            save_preview_ownership(self.owner.session, migrated, seams, composition, pixels)
                            self.owner.session.store_stitch_preview(migrated)
                            self.preview_seams, record = seams, migrated
                    except (KeyError, OSError, TypeError, ValueError, MemoryError) as error:
                        import logging
                        logging.getLogger(__name__).info("旋转接缝未恢复：%s", error)
                self.frame_record = dict(record, native_size=list(native))
            self.page.view.set_image(image, scale)
            self.page.view._source_size = self.native_size
            self.page.view._show_zoom()
            self.overview_timer.start()
            self.outcome = "检查底图预览", f"已恢复工程预览 · {image.width()} × {image.height()} 像素"
            if self.preview_seams is None and _composition_parts(composition)[-1]:
                self.page.show_detail_error("此环绕底图缺少匹配接缝。请点“重新生成预览”补建高清细节。")
            if self.preview_seams is None and self.page.loupe_enabled.isChecked():
                self.outcome = self.outcome[0], self.outcome[1] + " · 此构图缺少匹配的接缝，圆镜暂不可用。"
        except (KeyError, OSError, ValueError, IndexError, TypeError):
            return

    def choose_export(self):
        from .ui.stitch_export_dialog import StitchExportDialog
        from meteor_align.panorama_output import filename

        if self.owner.busy or not self.owner.session.path:
            return
        self.refresh(self.owner.session.project)
        if self.composition is None:
            self.owner.window.show_error("素材或构图已变化，请先重新生成底图预览。")
            return
        dialog = StitchExportDialog(self.native_size, self.owner.window, composition=self.composition,
                                    source_profile_name=self.source_profile_name, default_directory=self.owner.session.path.parent)
        try:
            if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                return
            options = dialog.options()
            work_parent = dialog.work_parent
        finally:
            dialog.deleteLater()
        extension = Path(filename(options)).suffix
        suggested = self.owner.session.path.with_name(self.owner.session.path.stem + "-全景" + extension)
        target, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.owner.window, "导出全景图（新文件）", str(suggested),
            f"{options['format'].upper()} (*{extension})", options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite)
        if target:
            dest = Path(target)
            if not dest.suffix:
                dest = dest.with_suffix(extension)
            valid = {"tiff": {".tif", ".tiff"}, "png": {".png"}, "jpeg": {".jpg", ".jpeg"}}
            if dest.suffix.lower() not in valid[options["format"]]:
                self.owner.window.show_error("文件扩展名与选定的导出格式不一致。")
                return
            self.start_export(dest, options, work_parent=work_parent)

    def start_export(self, destination, options, *, work_parent=None):
        if self.owner.busy or not self.owner.session.path:
            return
        project = self.owner.session.project
        self.refresh(project)
        if self.composition is None:
            self.owner.window.show_error("请先重新生成底图预览。")
            return
        try:
            self.owner.tasks.begin("stitch_export")
        except Exception as error:
            self.owner.window.show_error(str(error))
            return
        self.owner.busy = True
        self.worker = StitchExportWorker(_selection(project), self.geometry_key[1], self.composition,
                                         self.native_size, options, destination, self, work_parent=work_parent)
        self.worker.total_progress.connect(self.progress)
        self.worker.finished.connect(self.export_finished)
        self.owner.window.show_error("")
        self.progress("正在检查导出空间和原片…")
        self.worker.start()

    def export_finished(self):
        worker = self.worker
        worker.wait()
        if worker.published:
            state, title, message = "completed", "全景图已导出", str(worker.destination)
        elif worker.cancelled.is_set():
            state, title, message = "cancelled", "导出已停止", "可调整设置后再次导出。"
        else:
            state, title, message = "failed", "导出未完成", worker.error
        self.worker = None
        self.owner.busy = False
        self.outcome = title, message
        details = "\n".join(filter(None, (message, worker.color_detail)))
        if worker.published:
            self.owner.window.progress_overlay.finish_progress(True, "全景图已导出")
        self.owner.tasks.finish({"state": state, "message": details})
        self.owner.window.set_processing_state(False)
        self.owner._refresh()
        self.owner.processing.flush_pending()
        worker.deleteLater()

    def start(self):
        if self.owner.busy and self.owner.recovery.capturing:
            ss = self.owner.session
            if ss.path and ss.recovery_revision is not None:
                self._pending_preview_click = (ss.path, ss.recovery_revision, self.view_key)
            return
        self._start_preview()

    def resume_preview_click(self):
        requested, self._pending_preview_click = self._pending_preview_click, None
        if requested is None or self.owner.window.current_page != "panorama":
            return
        ss = self.owner.session
        if requested == (ss.path, ss.recovery_revision, self.view_key) and not self.owner.busy:
            self._start_preview()

    def _start_preview(self, framing=None):
        if self.owner.busy or not self.owner.session.path:
            return
        project = self.owner.session.project
        self.refresh(project)
        _, mode, projection, angle = self.view_key
        paths = _selection(project)
        if not mode or len(paths) < 2:
            return
        try:
            if _signature(paths) != self.geometry_key[1]:
                raise ValueError("原片刚刚发生变化，请重新生成预览。")
            self.owner.tasks.begin("stitch_preview")
        except Exception as error:
            self.owner.window.show_error(str(error))
            return
        self.owner.busy = True
        self.job_key = self.view_key
        self.worker = StitchWorker(paths, mode, projection, self.alignment, self)
        if mode == "local" and framing is None and self.local.record:
            framing = self.local.values()
        self.worker.local_values = framing if mode == "local" else None
        if self.composition and self.native_size and self.preview_seams is None and not (self.frame_record or {}).get("local_framing"):
            from meteor_align.desktop_stitch import _composition_parts
            if _composition_parts(self.composition)[-1]:
                self.worker.replay_geometry = self.composition, self.native_size, self.source_profile_name
        self.worker.previous_frame = self.page.view._source_image, self.page.view.frame_scale
        self.worker.rotation = angle
        self.preview_percent = 1
        self.worker.project_path = self.owner.session.path
        self.worker.progress.connect(self.progress)
        self.worker.composition_frame.connect(self.show_composition_frame)
        self.worker.finished.connect(self.finished)
        self.owner.window.show_error("")
        self.progress("正在准备照片…")
        self.worker.start()

    def show_composition_frame(self, image):
        if self.sender() is self.worker and self.view_key == self.job_key and not self.worker.cancelled.is_set():
            self.worker.showing_composition = not image.isNull()
            if image.isNull():
                self.page.view.set_image(*self.worker.previous_frame)
            else:
                self.page.view.set_image(image)
            if self.worker.showing_composition:
                self.page.step.setText("构图预览 · 正在处理曝光与融合")

    def progress(self, message, export_percent=1):
        if self.worker is None or self.worker.cancelled.is_set():
            return
        if isinstance(self.worker, StitchExportWorker):
            self.page.step.setText("正在导出全景图")
        elif self.worker.showing_composition:
            self.page.step.setText("构图预览 · 正在处理曝光与融合")
        else:
            self.page.step.setText("正在生成底图预览")
        self.page.hint.setText(message)
        done = total = 0
        if isinstance(self.worker, StitchExportWorker):
            done, total = export_percent, 100
        elif isinstance(self.worker, StitchWorker):
            self.preview_percent = _preview_percent(message, self.preview_percent)
            done, total = self.preview_percent, 100
        self.owner.tasks.progress(done, total, message)
        self.owner.window.set_processing_state(True, done, total, message=message)

    def cancel(self):
        if self.worker:
            self.worker.cancelled.set()
            self.owner.tasks.progress(0, 0, "正在停止拼接…", True)
            self.owner.window.set_processing_state(True, message="正在停止拼接…", stopping=True)

    def finished(self):
        worker = self.worker
        worker.wait()
        cancelled = worker.cancelled.is_set()
        self.worker = None
        self.owner.busy = False
        self.refresh(self.owner.session.project or {})
        if cancelled:
            state, title, message = "cancelled", "预览已停止", "可重新生成预览。"
        elif self.view_key != self.job_key:
            state, title, message = "stale", "素材已变化", "请重新生成预览。"
        elif worker.error:
            state, title, message = "failed", "预览未完成", worker.error
        else:
            state, title = "completed", "检查底图预览"
            message = f"预览完成 100% · {PROJECTION_LABELS.get(worker.chosen, worker.chosen)} · {worker.image.width()} × {worker.image.height()} 像素"
            self.page.view.set_image(worker.image)
            self.frame_base = self.frame_record = None
            self.overview_timer.start()
            self.preview_image = worker.image
            self.source_profile_name = worker.source_profile_name
            self.preview_tiff = worker.preview_tiff
            if worker.alignment is not None and not worker.reused_alignment:
                self.owner.session.store_camera_solution({
                    "solver": worker.solver, "sources": [list(item) for item in self.geometry_key[1]],
                    "sha256": sha256(worker.alignment).hexdigest(),
                    "pto": b64encode(worker.alignment).decode("ascii"),
                })
            self.alignment = worker.alignment
            self.loupe.reset()
            self.preview_seams = getattr(worker, "preview_seams", None)
            self.composition, self.native_size = worker.composition, worker.native_size
            self.detail.reset()
            self.page.view._source_size = self.native_size
            self.page.view._show_zoom()
            try:
                from .application.reference_actions import generated_image
                record = generated_image(self.owner.session, (None, self.owner.session.path), worker.preview_tiff,
                                         worker.composition, [row[:3] for row in self.geometry_key[1]])
                self.frame_record = dict(record, mode=self.view_key[1], projection=self.view_key[2],
                    rotation=worker.rotation, rotation_ready=True, native_size=list(worker.native_size),
                    source_profile=worker.source_profile_name)
                if self.preview_seams is not None and self.preview_seams.owners is not None:
                    from .application.reference_actions import save_preview_ownership
                    try:
                        save_preview_ownership(self.owner.session, self.frame_record, self.preview_seams,
                                               worker.composition, worker.preview_tiff)
                    except (OSError, ValueError, MemoryError) as error:
                        message += f" · 高清接缝未能随工程保存：{error}"
                self.owner.session.store_stitch_preview(self.frame_record)
                if self.view_key[1] == "local":
                    self.local.load(self.frame_record)
                    if getattr(worker,"local_values",None) and worker.local_values != self.local.saved:
                        self.local.set_values(worker.local_values)
                        self.local.changed()
                        self.local.commit()
            except (OSError, ValueError) as error:
                message += f" · 预览未能随工程保存：{error}"
        if state != "completed" and worker.showing_composition and self.view_key == self.job_key:
            self.page.view.set_image(*worker.previous_frame)
        self.outcome = title, message
        self.owner.window.progress_overlay.finish_progress(state == "completed")
        self.owner.tasks.finish({"state": state, "message": message})
        self.owner.window.set_processing_state(False)
        self.owner._refresh()
        if state == "completed" and self.owner.window.current_page == "panorama":
            self.owner.window._toggle_drawer(True)
        self.owner.processing.flush_pending()
        worker.deleteLater()
