"""Controls and source-resolution inspection for the real panorama canvas."""
from collections import OrderedDict
from math import ceil, floor
from pathlib import Path
import json
import sys

from PyQt6.QtCore import QByteArray, QEvent, QObject, QProcess, QProcessEnvironment, QRectF, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QColorSpace, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QApplication

from processing import ENGINE, WORK, selected
from high_detail import DetailCache, intersection, plan, visible_box
from tiles import TileLoader


DETAIL_EDGE = 512
LENS_DIAMETER = 320


def _timer(parent, delay, callback):
    timer = QTimer(parent)
    timer.setSingleShot(True)
    timer.setInterval(delay)
    timer.timeout.connect(callback)
    return timer


def _centre_box(point, size, edge):
    x, y = point
    w, h = size
    l, t = round(x) - edge // 2, round(y) - edge // 2
    return (max(0, l), max(0, t), min(w, l + edge), min(h, t + edge)), (l, t)


def _lens_geometry(point, width, height):
    gap = 12
    x, y = point.x(), point.y()
    edge = min(LENS_DIAMETER, max(width - x, x) - gap, max(height - y, y) - gap)
    if edge < 24:
        return QRectF()
    left = x + gap if x + gap + edge <= width else x - gap - edge
    top = y - gap - edge if y >= edge + gap else y + gap
    return QRectF(left, top, edge, edge)


class PanoramaInteraction(QObject):
    lens_ready = pyqtSignal(int, object)

    def __init__(self, canvas, *, adopted=False, comparison=False):
        super().__init__(canvas)
        self.canvas, self.host = canvas, canvas.host
        self.adopted = adopted
        self.comparison = comparison
        self.key = "file"
        self.composite = None
        self.meteors = None
        self.proof = None
        self.external_record = None
        self.levels = []
        self.detail_maximum = self.native_grid = None
        self.level = 0
        self.record = self.identity = self.proxy = self.proxy_image = None
        self.origin = TileLoader(self)
        self.origin.changed.connect(canvas.update)
        self.gpu_failed = False
        self.gpu_generation = None
        self.rendered_revision = -1
        self.gpu_frames = self.cpu_frames = 0
        self.draft = {}
        self.changing = self.committing = self.closed = False
        self.request_id = self.revision = 0
        self.gesture = 0
        self.prepared = None
        self.pending = {}
        self.active = None
        self.blank_press = None
        self.anchor = self.lens = self.lens_job = None
        self.lens_ready.connect(self._external_lens_ready, Qt.ConnectionType.QueuedConnection)
        self.detail_cache = DetailCache()
        self.tiles = {}
        self.failed = set()
        self.failed_levels = {}
        self.lens_cache = OrderedDict()
        self.response_header = None
        self.detail_timings = []
        self.detail_jobs = 1
        self.view_stamp = self.frame_camera = None
        self.canvas.loader.switched.connect(self._restore_camera)
        self.preload_timer = _timer(self, 100, self._preload_detail)
        for loader in (self.origin, self.canvas.loader):
            loader.switched.connect(self.preload_timer.start)
        # Coalesce changes in one event-loop turn. The pending proxy slot already
        # bounds the queue to one newest draft while the worker is busy.
        self.proxy_timer = _timer(self, 0, self._proxy)
        self.detail_timer = _timer(self, 65, self._detail)
        self.detail_watch = _timer(self, 20000, self._detail_stalled)
        self.stalled = self.retried_view = None
        self.spin_timer = _timer(self, 65, self.canvas.update)
        self.hold_timer = _timer(self, 150, self._hold)
        self.process = QProcess(self)
        self.process.started.connect(self._send)
        self.process.readyReadStandardOutput.connect(self._received)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        if not adopted:self.canvas.installEventFilter(self)

    @property
    def detail_loader(self):
        if self.comparison:
            return next((loader for loader in self.canvas.loaders.values()
                         if loader.source and loader.source.path == self.display_path),
                        self.canvas.compare)
        return self.canvas.loaders[self.key]

    @property
    def display_path(self):
        if self.comparison:
            path = self.canvas.compare_path
            return Path(path) if path else None
        return self.canvas.images.get(self.key)

    @property
    def force_detail(self):
        c = self.canvas
        return bool(self.levels and not self.adopted and not c.cams[self.key][0]
                    and c.geometry_for(self.key)[2]*c.devicePixelRatioF() >= .5)

    def _context(self):
        h = self.host
        if self.canvas.file_path:
            return None
        if not self.adopted:
            pano = h.doc["pano"]
            if h.page == 1 and h.view[1] == 0 and not h.tool and pano and self.display_path == Path(pano["path"]):
                return pano
            return None
        if h.page < 2 or (h.tool and h.tool not in ("sample", "region", "pairs", "manual", "matte")):
            return None
        if self.comparison and (not (h.wipe or h.holding or h.blink.isActive()) or h.mask):
            return None
        base = h.doc.get("base") or {}
        pano = base.get("adopted_pano") if base.get("origin") == "pano" else None
        row = self.proof or (self.meteors["shown"] if self.meteors else self.composite or base)
        if (pano or self.external_record) and row.get("path") and self.display_path == Path(row["path"]):
            return pano or self.external_record
        if not base and h.page == 4:
            from export_plan import delivery_source
            pano = delivery_source(h.doc)
            if pano and self.display_path == Path((self.proof or pano)["path"]):
                return pano
        return None

    def bind(self, pano):
        identity = tuple(pano["stamp"]) if pano else None
        if identity and self.composite:
            identity=(*identity,self.composite["path"],self.composite.get("draft_key"))
        if identity and self.meteors:
            identity=(*identity,*self.meteors["shown"]["stamp"],self.meteors["layer_only"])
        if identity and self.proof:
            identity=(*identity,*self.proof["stamp"],self.proof.get("proof_kind"))
        if self.identity != identity:
            if self.adopted and not identity and self.identity and self.process.state()==QProcess.ProcessState.Running:
                # Drop mapped Hα inputs after the current request finishes, even
                # if no other panorama is opened during this session.
                self.process.write(b'{"kind":"release"}\n')
            if not self.committing or not pano or self.host.page != 1 or self.host.view[1] != 0:
                self.frame_camera = None
            self.seams=None
            self.levels, self.level = [], 0
            self.detail_maximum = self.native_grid = None
            self.identity, self.record = identity, pano
            self.draft = (pano.get("framing") or {}).copy() if pano else {}
            self.revision += 1
            self.proxy_image = self.proxy = None
            self.gpu_failed = False
            origin = pano.get("frame_origin") if pano else None
            if not origin or not self.origin.source or list(self.origin.source.uid) != origin["stamp"]:
                self.origin.reset()
            self.prepared = None
            self._cancel_active()
            self.pending.clear()
            self.detail_cache.clear()
            self.tiles.clear()
            self.failed_levels.clear()
            self.failed = set()
            self.lens_cache.clear()
            self.detail_timings.clear()
            self.retried_view = None
            self.view_stamp = None
            self.changing = self.committing = False
            self._release()

    def _preload_detail(self):
        # Keep all D3D calls on the GUI thread. Never upload during a gesture
        # or pre-empt the ordinary canvas when the texture budget is small.
        if self.closed or self.changing or not self._context() or not self.record:
            return
        origin = self.record.get("frame_origin")
        loader = self.origin if origin else self.canvas.loader
        src, gpu = loader.source, self.canvas.gpu
        if (not gpu or loader.loading or loader.problem or not src or
                list(src.uid) != (origin or self.record)["stamp"] or not src.framing_encoding):
            return
        image = src.framing_overview
        detail = getattr(image, "detail", None)
        if not detail or image.sizeInBytes()+detail[1].sizeInBytes()+(48<<20)>gpu.budget:
            return
        try:
            src.check()
            key = (src.uid, "framing")
            gpu.cache(key, image, False)
            gpu.cache((key, "panorama_detail"), detail[1], False)
        except (OSError, ValueError, MemoryError):
            pass  # The first interactive draw can retry or use the CPU.

    def sync(self):
        self.composite = self.meteors = self.proof = self.external_record = None
        if self.adopted:
            self.key = self.canvas.keys()[-1]
            if not self.comparison:
                from ha_live import preview_data
                live = self.host.page == 2 and self.host.view[2] == 3
                ha = (preview_data(self.host) if live else None) or self.host.doc.get("ha")
                if ha and ha.get("inputs") and ha.get("settings") and self.display_path == Path(ha["path"]):
                    self.composite = ha
                proof_kind = None
                if self.host.page == 4 and self.host.view[4] in (0,1,2,3):
                    from output_preview import current
                    candidate = current(self.host)
                    if (candidate and self.display_path == Path(candidate["path"])
                            and [candidate["width"],candidate["height"]] != candidate["target"]):
                        proof_kind = candidate.get("proof_kind","composite")
                        self.proof = candidate
                merge = self.host.doc.get("merge")
                if merge and merge.get("method") and merge.get("ranges") and self.host.page in (3,4):
                    layer = merge.get("layer")
                    shown = next((row for row in (merge,layer) if row and self.display_path == Path(row["path"])),None)
                    if proof_kind in ("layer","composite"):
                        shown = self.proof
                    if shown is not None:
                        self.meteors = dict(shown=shown,layer_only=shown is layer or proof_kind=="layer",
                                            proof=self.proof,background=bool(proof_kind=="composite"
                                            and merge["method"] != "sphere" and self.host.doc["output"].get("background",True)))
                base = self.host.doc.get("base") or {}
                if base.get("origin") == "external" and (self.meteors or proof_kind=="base"):
                    self.external_record = dict(base,native=[base["width"],base["height"]],
                                                projection="external",requested_projection="external")
                elif self.meteors and ha and ha.get("inputs") and ha.get("settings"):
                    self.composite = ha
        self.bind(self._context() if self.adopted else self.host.doc["pano"])
        if (not self.adopted and not self.closed and self.host.page == 1 and self.host.task
                and self.host.task.kind in ("stitch", "hugin")
                and self.process.state() == QProcess.ProcessState.NotRunning):
            try:
                self._start()
            except OSError:
                # A speculative start must not interrupt stitching. Report errors
                # through the regular request path if a real preview is needed.
                pass
        if self._context() and self.prepared!=self.identity and not self.changing:
            self.prepared=self.identity
            if not self.adopted and self.record.get("frame_origin"):
                self.origin.open(Path(self.record["frame_origin"]["path"]))
            rows=self.record.get("footprints") or []
            legacy=not self.adopted and (not rows or "coverage" not in rows[0])
            args=dict(coverage=legacy)
            if self.composite:
                args["fusion"]={k:self.composite[k] for k in ("inputs","settings","info")}
            self._request("prepare","proxy",args,self.revision)
        if self._context() is None:
            self.view_stamp=None
            self._cancel_detail()
            self.detail_timer.stop()
            self._release()
        elif self.changing and not self.committing and self.rendered_revision!=self.revision:
            self.proxy_timer.start()

    def edit(self, values, active=False):
        if not self.record or self.host.task:
            return
        self.draft = dict(values)
        if self.host.page == 1 and self.host.view[1] != 0:
            self.host.view[1] = 0
            self.host.update_images()
        self.revision += 1
        if not self.changing:
            self.gesture=self.revision
        dirty = self.changing
        stored = self.record.get("framing", {})
        self.changing = any(value != stored.get(key, 1 if key=="zoom" else 0)
                            for key,value in self.draft.items())
        if dirty != self.changing:
            self.host.sync_status()
        if not self.changing:
            self.pending.pop("proxy",None)
            self.proxy = self.proxy_image = None
            self.canvas.update()
            return
        self._release()
        self._cancel_detail()
        if not self.proxy_timer.isActive():
            self.proxy_timer.start()

    def settle(self):
        # Release keeps the GPU draft. Only an explicit action starts precision work.
        if self.changing and not self.proxy_timer.isActive() and self.rendered_revision!=self.revision:
            self.proxy_timer.start()

    def discard(self):
        if self.host.task or not self.changing:return
        self.revision+=1
        self.changing=False
        self.proxy_timer.stop()
        self.pending.pop("proxy",None)
        self.proxy=self.proxy_image=None
        self.draft=dict(self.record.get("framing",{}))
        self.host.refresh()

    def commit(self):
        if self.committing or not self.changing or not self.record or self.closed:
            return False
        current = self.host.doc.get("pano")
        if not current or tuple(current["stamp"]) != self.identity:
            return False
        if self.host.task:
            return False
        stored = self.record.get("framing", {})
        if all(value == stored.get(key, 1 if key == "zoom" else 0)
               for key, value in self.draft.items()):
            self.changing = False
            self.proxy_image = self.proxy = None
            self.canvas.update()
            return False
        self.committing = True
        self.frame_camera = list(self.canvas.cams["file"]) if self._context() else None
        self.host.submit("frame", values=dict(self.draft))
        if self.host.task is None:
            self.frame_camera = None
            self.committing = False
            return False
        return True

    def frame_failed(self):
        if self.committing:
            self.frame_camera = None
            self.committing = False
            self.canvas.update()

    def _restore_camera(self):
        if self.frame_camera and not self.committing and not self.canvas.loader.loading:
            src = self.canvas.loader.source
            if not self._context() or not src or tuple(src.uid) != self.identity:
                self.frame_camera = None
                return
            self.canvas.cams["file"] = self.frame_camera
            self.frame_camera = None
            self.canvas.update()

    def _doc(self):
        def compact(record):
            pano = {key: value for key, value in record.items()
                    if key not in ("angle_guides", "footprints")}
            if pano.get("frame_origin"):
                pano["frame_origin"] = compact(pano["frame_origin"])
            return pano
        pano = compact(self.record)
        photos = [{key: row[key] for key in ("path", "stamp", "role", "enabled", "id")}
                  for row in selected(self.host.doc, "pano")]
        projection = pano.get("requested_projection",pano["projection"]) if self.adopted else self.host.doc["projection"]
        result = dict(pano=pano,photos=photos,projection=projection,proof=self.proof,external=bool(self.external_record),
                      fusion_key=(self.composite["path"],self.composite.get("draft_key")) if self.composite else None)
        if self.meteors:
            doc = self.host.doc
            result["meteors"] = {key:doc.get(key) for key in ("base","ha","merge","sky","photos","bits","use_sky")}
            result["meteors"].update(self.meteors)
        return result

    def _proxy(self):
        if self.changing and self._context():
            gpu = self.canvas.gpu
            if gpu and (id(gpu), gpu.resets) != self.gpu_generation:
                self.gpu_failed = False
            if not self.record.get("frame_origin") and all(
                    v == (1 if key == "zoom" else 0) for key, v in self.draft.items()):
                self.pending.pop("proxy", None)
                self.proxy = self.proxy_image = None
                self.gesture = self.revision
                self.rendered_revision = self.revision
                self.canvas.update()
                return
            if self.gpu_failed:
                self._request("frame", "proxy", dict(values=self.draft, edge=640), self.revision)
            else:
                self._request("geometry", "proxy", dict(values=self.draft), self.revision)

    def _request(self, kind, purpose, arguments, version=None):
        self.request_id += 1
        doc = None if self.meteors and kind in ("tile","tiles") else self._doc()
        request = dict(kind=kind, number=self.request_id, doc=doc, **arguments)
        self.pending[purpose] = (self.identity, purpose, version, request)
        self._send()

    def _start(self):
        cache = WORK / "panorama-preview"
        cache.mkdir(parents=True, exist_ok=True)
        env = QProcessEnvironment.systemEnvironment()
        for key in ("TMP", "TEMP", "METEOR_CACHE_ROOT", "METEOR_CONFIG_HOME", "METEOR_PROJECT_DATA"):
            env.insert(key, str(cache))
        devtools = str(ENGINE.parent / "DevTools") if ENGINE.name=="engine" else env.value("AI_STUDIO_DEVTOOLS") or str(ENGINE.parent / "DevTools")
        env.insert("HUGIN_BIN", str(Path(devtools) / "Hugin/2026.0.0/Hugin/bin"))
        from preferences import DEFAULT, worker_limit
        preferences = dict(DEFAULT, **getattr(self.host, "preferences", {}))
        workers = worker_limit(preferences)
        self.detail_jobs = 2 if workers >= 4 else 1
        env.insert("OMP_NUM_THREADS", str(min(4, workers)))
        env.insert("P10_READERS", str(min(4, max(1,workers//self.detail_jobs))))
        env.insert("OPENBLAS_NUM_THREADS", "1")
        # Match 1.3.1's viewport_detail policy in every rendering lane.
        # OpenCV's per-thread default otherwise initializes OpenCL on the
        # first multiband blend. D3D11 and export run in separate processes.
        env.insert("OPENCV_OPENCL_RUNTIME", "disabled")
        script = Path(__file__).with_name("pano_preview.py")
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(cache))
        self.process.start(str(Path(sys.executable).with_name("python.exe")),
                           ["-I", "-B", "-X", "utf8", "-u", str(script), str(ENGINE), str(cache)])

    def _send(self):
        if self.closed or self.active or self.stalled or not self.pending:
            return
        if self.process.state() == QProcess.ProcessState.NotRunning:
            try:
                self._start()
            except OSError as error:
                self._drop_preview_requests()
                self.host.notice(str(error))
            return
        if self.process.state() != QProcess.ProcessState.Running:
            return
        purpose = next(key for key in ("proxy", "lens", "tile") if key in self.pending)
        self.active = self.pending.pop(purpose)
        request = self.active[-1]
        self.process.write((json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8"))
        # Only a standalone native panorama tile carries its complete recipe.
        # Never restart an export, Hugin, or a prepared multi-layer session.
        if purpose == "tile" and self.levels and not self.adopted:
            self.detail_watch.start()

    def _detail_stalled(self):
        if self.closed or not self.active or self.active[1] != "tile":
            return
        self.stalled = self.active
        self.active = None
        self.process.kill()

    def _cancel_active(self):
        if self.active and self.process.state() == QProcess.ProcessState.Running:
            request = dict(kind="cancel", number=self.active[-1]["number"])
            self.process.write((json.dumps(request)+"\n").encode("ascii"))

    def _cancel_detail(self):
        self.pending.pop("tile", None)
        if self.active and self.active[1] == "tile":
            self._cancel_active()

    def _received(self):
        while True:
            if self.response_header is None:
                if not self.process.canReadLine():
                    return
                self.response_header = json.loads(bytes(self.process.readLine()))
            payload = self.response_header
            size = payload.get("raw_size", 0)
            if self.process.bytesAvailable() < size:
                return
            if size:
                payload["raw"] = bytes(self.process.read(size))
            self.response_header = None
            active = self.active
            if active and payload["number"] == active[-1]["number"]:
                if self.detail_watch.isActive():
                    self.detail_watch.start()
                if payload.get("progress"):
                    continue
                if payload.get("partial"):
                    request = dict(active[-1], box=payload["box"])
                    request["boxes"].remove(payload["box"])
                    self._apply((*active[:-1],request), payload)
                else:
                    self.detail_watch.stop()
                    self.active = None
                    if not payload.get("complete"):
                        self._apply(active, payload)
                    # Preparing the geometry is not a request to render the
                    # fit view. Leave the user time to zoom to a point first.
                    self.detail_timer.start(600 if active[-1]["kind"] == "prepare" and self.force_detail else 0)
            self._send()

    def _apply(self, active, payload):
        identity, purpose, version, request = active
        if payload.get("cancelled"):
            self.detail_timer.start(0)
            return
        if request["kind"] == "prepare":
            if identity==self.identity:
                self.seams=payload.get("seams")
                self.levels=payload.get("levels",[])
                self.detail_maximum = payload.get("maximum")
                self.native_grid = payload.get("native_grid")
                self.view_stamp=None
                self.canvas.update()
            return
        if identity != self.identity or self._context() is None:
            return
        if purpose == "proxy":
            # One FIFO worker, one outstanding frame. Display intermediate drag
            # frames even if the pointer moved while the worker was resampling.
            if self.gesture <= version <= self.revision and self.changing:
                if payload.get("error"):
                    if version == self.revision:
                        if payload.get("invalid_projection"):
                            self.proxy = self.proxy_image = None
                            self.canvas.update()
                            self.host.notice(payload["error"])
                        elif request["kind"] == "geometry":
                            self._request("frame", "proxy", dict(values=self.draft, edge=640), version)
                        else:
                            self.host.notice(payload["error"])
                else:
                    payload["revision"] = version
                    self.proxy_image = self._image(payload) if "image" in payload else None
                    outer = payload.get("surroundings")
                    if outer and "image" in outer:
                        outer["pixels"] = self._image(outer)
                        del outer["image"]
                    self.proxy = payload
                    self.canvas.update()
            return
        if "box" not in request:
            if payload.get("error"):
                self.failed_levels.setdefault(self.level,set()).update(map(tuple,request["boxes"]))
                self.host.notice(payload["error"])
                self.canvas.update()
            return
        box = tuple(request["box"])
        if self.changing or self.host.task:
            return
        if purpose == "lens":
            if not self.lens or version != self.lens["serial"]:
                return
            if payload.get("error"):
                self.lens["failed"] = True
                self.host.notice(payload["error"])
            else:
                image = self._image(payload)
                if image.isNull():
                    self.lens["failed"] = True
                else:
                    l, t, _, _ = self.lens["box"]
                    painter = QPainter(self.lens["image"])
                    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
                    painter.drawImage(box[0] - l, box[1] - t, image)
                    painter.end()
                    self.lens["count"] += 1
                    self._remember_lens()
                    self._next_lens_tile()
            self.canvas.update()
            return
        level = request.get("level", 0)
        image = None if payload.get("error") else self._image(payload)
        if image is None or image.isNull():
            failed = self.failed_levels.setdefault(level, set())
            failed.add(box)
            if self.composite:
                # A lost dependency can invalidate earlier tiles from this recipe.
                self.detail_cache.clear()
                failed.update(self._detail_boxes())
            self.host.notice(payload.get("error") or "无法读取高清块")
        else:
            image_box = tuple(payload.get("image_box", box))
            image = self._gpu_image(image)
            visible = {(self.level, item) for item in self._detail_boxes()}
            self.detail_cache.put(level, box, (image_box, image), visible | {(level,box)})
            if timings := payload.get("timings"):
                self.detail_timings.append(timings)
                del self.detail_timings[:-128]
        self.detail_timer.start(0)
        self.canvas.update()

    @staticmethod
    def _gpu_image(image):
        image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
        image = image.convertedToColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgbLinear),
                                            QImage.Format.Format_RGBA64)
        image = image.convertToFormat(QImage.Format.Format_RGBA64_Premultiplied)
        image.reinterpretAsFormat(QImage.Format.Format_RGBA64)
        return image

    @staticmethod
    def _image(payload):
        if "raw" in payload:
            l,t,r,b = payload["image_box"]
            width,height = r-l,b-t
            if width <= 0 or height <= 0 or len(payload["raw"]) != width*height*4:
                return QImage()
            return QImage(payload["raw"], width, height, width*4, QImage.Format.Format_RGBA8888).copy()
        return QImage.fromData(QByteArray.fromBase64(payload["image"].encode("ascii")), "PNG")

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._finished(-1)

    def _drop_preview_requests(self):
        failed = [self.active] if self.active else []
        failed.extend(self.pending.values())
        self.pending.clear()
        self.active = None
        if failed and not self.closed:
            if any(row[1] == "tile" for row in failed):
                self.failed.update(self._detail_boxes())
            if self.lens and any(row[1] == "lens" and row[2] == self.lens["serial"] for row in failed):
                self.lens["failed"] = True
            self.canvas.update()
        return bool(failed)

    def _finished(self, code, _status=None):
        self.detail_watch.stop()
        self.response_header = None
        if self.stalled and not self.closed:
            identity, _, _, request = self.stalled
            self.stalled = None
            self.process.readAllStandardOutput()
            self.process.readAllStandardError()
            # Replan against the current viewport. Never replay an old recipe
            # after a pan, switch, or composition edit during the restart.
            if identity == self.identity and self._context() and not self.changing:
                visible = set(self._detail_boxes())
                missing = visible.intersection(self._request_boxes(request)) - self.tiles.keys()
                if missing and self.level == request.get("level",0):
                    view = (identity, self.view_stamp)
                    if self.retried_view == view:
                        self.failed.update(missing)
                        self.host.notice("部分高清细节不可用，保留概览")
                    else:
                        self.retried_view = view
                    self.canvas.update()
            self.detail_timer.start(0)
            QTimer.singleShot(0, self._send)
            return
        if self._drop_preview_requests() and code and not self.closed:
            lines = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace").splitlines()
            self.host.notice(lines[-1] if lines else "无法启动全景原片预览")

    def _mapping(self):
        grid = self.native_grid or self.record.get("grid")
        if grid:
            pitch, dx, dy = grid
            return pitch, pitch, dx + .5 - pitch / 2, dy + .5 - pitch / 2
        w, h = self.record["native"]
        return self.record["width"] / w, self.record["height"] / h, 0, 0

    def zoom_native(self):
        if self.changing:
            self.host.notice("请先确认构图或撤销调整")
            return True
        if not self._context():
            return False
        pitch, _, _, _ = self._detail_mapping(0)
        self.canvas.zoom(1 / (pitch * self.canvas.devicePixelRatioF()), self.key)
        return True

    def _detail_mapping(self, level=None):
        px,py,dx,dy=self._mapping()
        level = self.level if level is None else level
        if level:
            _,pitch,x,y=self.levels[level-1]
            px,py,dx,dy=pitch,pitch,x+.5-pitch/2,y+.5-pitch/2
        src = self.detail_loader.source
        if src:
            width,height = self.canvas.dimensions(self.key)
            sx,sy=width/self.record["width"],height/self.record["height"]
            return px*sx,py*sy,dx*sx,dy*sy
        return px,py,dx,dy

    def _detail_boxes(self):
        if not getattr(self.host, "preferences", {}).get("wheel_detail", True):
            if self.view_stamp is not None:
                self._cancel_detail()
                self.view_stamp = None
            return ()
        if not self._context() or self.changing or self.host.task:
            return ()
        loader = self.detail_loader
        if (not loader.source or loader.loading or loader.problem
                or not self.record or loader.source.path != self.display_path):
            return ()
        geometry = self.canvas.geometry_for(self.key)
        zoom = geometry[2]*self.canvas.devicePixelRatioF()
        if zoom <= 1 and not self.force_detail:
            return ()
        width,height = self.canvas.dimensions(self.key)
        scale = max(width/self.record["width"],height/self.record["height"])
        level = max((i for i,(_,pitch,*_) in enumerate(self.levels,1) if zoom*scale*pitch < 1-1e-9), default=0)
        self.level = level
        entries = self.detail_cache.entries(level)
        self.tiles = {box: image for box,(_,image) in entries.items()}
        self.failed = self.failed_levels.setdefault(level, set())
        size = self.levels[level-1][0] if level else self.detail_maximum or self.record["native"]
        framed = self.record.get("frame_origin")
        edge = 2048 if self.levels and not framed else 1024 if self.levels else DETAIL_EDGE
        visible = visible_box(geometry, self._detail_mapping(), size, self.canvas.height())
        covered = list(entries) + sorted(self.failed)
        if self.active and self.active[1] == "tile" and self.active[0] == self.identity:
            request = self.active[-1]
            if request.get("level",0) == level and visible:
                covered.extend(box for box in self._request_boxes(request) if intersection(box,visible))
        dual=bool(self.detail_jobs>1 and self.levels and not (framed or self.composite or self.meteors))
        return plan(visible, covered, edge, dual=dual)

    @staticmethod
    def _request_boxes(request):
        return tuple(map(tuple,request["boxes"])) if "boxes" in request else (tuple(request["box"]),)

    def _detail(self):
        if self.lens or self.active or self.stalled or self.pending.get("proxy"):
            return
        boxes = [box for box in self._detail_boxes() if box not in self.tiles and box not in self.failed]
        if not boxes:
            return
        # Framed views keep the exact same 1024px partitions and source
        # margins. Only dispatch independent, already planned tiles together.
        if (len(boxes) > 1 and self.detail_jobs > 1 and self.levels
                and not (self.composite or self.meteors or self.external_record)):
            self._request("tiles", "tile", dict(boxes=[list(box) for box in boxes[:self.detail_jobs]],
                                                level=self.level))
        else:
            self._request("tile", "tile", dict(box=boxes[0], level=self.level, wire=True))

    def _external_source(self):
        h, c = self.host, self.canvas
        if h.page != 1 or h.view[1] != 0 or c.file_path or h.tool or self._context():
            return None
        loader = c.loader
        src = loader.source
        if not src or loader.problem or loader.loading or src.path != c.images.get("file"):
            return None
        return src

    def _paint_detail_progress(self, painter, boxes):
        if self.lens or not boxes:
            return
        success = sum(box in self.tiles for box in boxes)
        errors = sum(box in self.failed for box in boxes)
        if success+errors < len(boxes):
            self._loading(painter, success, len(boxes), errors)
        elif errors:
            self.canvas.badge(painter,self.canvas.width()/2,38,"部分高清细节不可用，重新缩放重试",center=True)

    def _loading(self,painter,done,total,errors=0):
        c=self.canvas
        preparing=any(row and row[-1].get("kind")=="prepare" for row in (self.active,self.pending.get("proxy")))
        label="正在加载高清细节…" if preparing else f"正在加载高清细节… {done}/{total}"
        if errors:
            label += f" · {errors} 块失败"
        c.badge(painter,c.width()/2,38,label,center=True)
        if painter is None:return
        import time
        from localization import tr
        x=c.width()/2-painter.fontMetrics().horizontalAdvance(tr(label))/2-30
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor('#65c7a8'),2))
        painter.drawArc(QRectF(x,43,14,14),-int((time.monotonic()%1)*360*16),260*16)
        painter.restore()
        if not self.spin_timer.isActive():self.spin_timer.start()

    def visible_proxy(self, key):
        if key == "file" and self.changing and self.proxy and self._context():
            return self.proxy
        return None

    def paint_proxy(self, painter, key, dpr):
        if not self.visible_proxy(key):
            return False
        c = self.canvas
        gpu = "spec" in self.proxy
        image = self.proxy_image
        if not gpu and (image is None or image.isNull()):
            return False
        # Wheel, drag, fit, grid and output all reference the same draft pixels.
        x, y, z, *_ = c.geometry_for(key)
        width, height = self.proxy["size"]
        w, h = width * z, height * z
        frame = QRectF(x, y, w, h)
        outer = self.proxy.get("surroundings")
        if outer and not frame.contains(QRectF(c.rect())):
            dx, dy = outer["offset"]
            k = outer["ratio"]
            area = QRectF(x + dx*z, y + dy*z, w*k, h*k)
        else:
            outer = None
        if gpu:
            generation = (id(c.gpu), c.gpu.resets)
            if generation != self.gpu_generation:
                self.gpu_failed, self.gpu_generation = False, generation
            if self.gpu_failed:
                return False
            origin = self.record.get("frame_origin")
            loader = self.origin if origin else c.loader
            if loader.loading:
                return False
            src = loader.source
            try:
                if not src or loader.problem or list(src.uid) != (origin or self.record)["stamp"]:
                    raise ValueError("原始概览不可用")
                src.check()
                encoding = src.framing_encoding
                def draw(rect, spec):
                    c.gpu.panorama((src.uid, "framing" if encoding else "overview"),
                                   src.framing_overview if encoding else src.overview,
                                   tuple(v*dpr for v in rect.getRect()), (0,0,*c.gpu.dims),
                                   spec, self.proxy["wrap"], overview_grid=True, encoding=encoding)
                # Paint the context first. The exact output pass replaces it
                # inside the frame, including transparent pixels and mip levels.
                spec = self.proxy["spec"]
                if outer:
                    draw(area, dict(spec, target=outer["target"]))
                draw(frame, spec)
            except OSError as exc:
                # Device loss must reach Viewport.paintEvent for recreation.
                if getattr(exc, "hresult", None) in (0x887A0005,0x887A0006,0x887A0007,0x887A0020):
                    raise
                self.gpu_failed = True
                self.host.notice(f"构图已切换 CPU 预览 · {exc}")
                self.proxy_timer.start()
                return False
            except ValueError as exc:
                self.gpu_failed = True
                self.host.notice(f"构图已切换 CPU 预览 · {exc}")
                self.proxy_timer.start()
                return False
            self.gpu_frames += 1
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            if outer:
                painter.save()
                clip = QPainterPath()
                clip.addRect(QRectF(c.rect()))
                clip.addRect(frame)
                painter.setClipPath(clip)
                painter.drawImage(area, outer["pixels"])
                painter.restore()
            painter.drawImage(frame, image)
            self.cpu_frames += 1
        self.host.zoom_label.setText(f"{round(z*100*dpr)}%")
        if outer:
            painter.save()
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#88ffffff"), 1 / dpr))
            # Place the stroke entirely outside the last covered device pixel.
            # At 125% a 731 DIP view ends at 913.75, inside its last pixel.
            left = ceil(frame.left()*dpr - .5) - .5
            top = ceil(frame.top()*dpr - .5) - .5
            right = floor(frame.right()*dpr + .5) + .5
            bottom = floor(frame.bottom()*dpr + .5) + .5
            painter.drawRect(QRectF(left/dpr, top/dpr, (right-left)/dpr, (bottom-top)/dpr))
            painter.restore()
        self.rendered_revision = self.proxy["revision"]
        if self.host.gridLines:
            painter.save()
            painter.setPen(QPen(QColor("#88ffffff"), 1))
            for k in (1/3, 2/3):
                painter.drawLine(round(x+w*k), round(y), round(x+w*k), round(y+h))
                painter.drawLine(round(x), round(y+h*k), round(x+w), round(y+h*k))
            painter.restore()
        width, height = self.proxy["native"]
        c.badge(painter, 10, 8, f"构图预览  ·  {width} × {height}")
        if self.host.frames or self.host.pano_pin>=0 or self.host.pano_hover>=0:
            c.badge(painter,10,c.height()-38,"确认构图后更新接缝范围")
        return True

    def paint_native(self, painter, key, dpr, clip_right=None):
        if key != self.key:
            return
        if self.changing or self.host.task:
            if self.view_stamp is not None:
                self._cancel_detail()
                self.view_stamp = None
            return
        c = self.canvas
        if not self._context() or not self.record:
            if self.view_stamp is not None:
                self._cancel_detail()
                self.view_stamp=None
            if not self.comparison and (self._external_source() or self.adopted):
                progress = self.detail_loader.detail_progress
                if (progress and not self.lens
                        and getattr(self.host, "preferences", {}).get("wheel_detail", True)):
                    done, total = progress
                    self._loading(painter,done,total)
                self._paint_lens(painter)
            return
        x,y,z,_,_,left,width = c.geometry_for(key)
        stamp = (x,y,z,left,width,c.height(),dpr)
        if stamp != self.view_stamp:
            if self.view_stamp is not None:
                self.failed_levels.clear()
            self.view_stamp = stamp
            self.pending.pop("tile", None)
            boxes = self._detail_boxes()
            if self.active and self.active[1] == "tile":
                request = self.active[-1]
                if request.get("level",0) != self.level or not any(box in boxes for box in self._request_boxes(request)):
                    self._cancel_active()
            self.detail_timer.start(600 if self.force_detail else 65)
        else:
            boxes = self._detail_boxes()
        if boxes:
            # Every tile replaces the overview as straight-alpha imagery in
            # the D3D target. The final checkerboard is composited only once.
            screen = (left*dpr,0,min(left+width,clip_right if clip_right is not None else left+width)*dpr,c.height()*dpr)
            tiers = {level for level, _ in self.detail_cache.items}
            for level in sorted(tiers-{self.level},reverse=True)+[self.level]:
                px,py,dx,dy = self._detail_mapping(level)
                def device_rect(box):
                    l,t,r,b = box
                    return ((x+z*(l*px+dx))*dpr,(y+z*(t*py+dy))*dpr,
                            (x+z*(r*px+dx))*dpr,(y+z*(b*py+dy))*dpr)
                for box,(image_box,image) in self.detail_cache.entries(level).items():
                    area = intersection(device_rect(box),screen)
                    if area is None:
                        continue
                    a,b,r,t = device_rect(image_box)
                    c.gpu.layer(("panodetail",image.cacheKey()),image,(a,b,r-a,t-b),area)
                    self.detail_cache.items.move_to_end((level,box))
            if not self.comparison:
                self._paint_detail_progress(painter, boxes)
        self._paint_lens(painter)

    def _hold(self):
        if not self.anchor or self.changing or self.host.task:
            return
        stitched = self._context()
        external = None if stitched else self._external_source()
        if not stitched and not external:
            return
        c = self.canvas
        x, y = c.image_point("file", self.anchor)
        if stitched:
            loader = c.loader
            if (not loader.source or loader.loading or loader.problem
                    or tuple(loader.source.uid) != self.identity):
                return
            px, py, dx, dy = self._mapping()
            coord = (x - dx) / px, (y - dy) / py
            w, h = self.record["native"]
        else:
            coord, (w, h) = (x, y), (external.width, external.height)
        if not (0 <= coord[0] < w and 0 <= coord[1] < h):
            return
        rect = _lens_geometry(self.anchor, c.width(), c.height())
        if rect.isEmpty():
            return
        scale = .5 / c.devicePixelRatioF()
        box, origin = _centre_box(coord, (w, h), round(rect.width() / scale))
        l, t, r, b = box
        self.request_id += 1
        serial = self.request_id
        image = QImage(r - l, b - t, QImage.Format.Format_RGBA8888)
        image.fill(Qt.GlobalColor.transparent)
        parts = [(i, j, min(r, i + DETAIL_EDGE), min(b, j + DETAIL_EDGE))
                 for j in range(t, b, DETAIL_EDGE) for i in range(l, r, DETAIL_EDGE)]
        parts.sort(key=lambda part: (coord[0] - (part[0] + part[2]) / 2)**2 +
                                    (coord[1] - (part[1] + part[3]) / 2)**2)
        cache_key = (self.identity if stitched else external.uid,box)
        self.lens = dict(rect=rect, box=box, origin=origin, scale=scale, serial=serial,
                         image=image, count=0, total=len(parts) if stitched else 1,
                         parts=iter(parts), failed=False, cache_key=cache_key)
        if cache_key in self.lens_cache:
            self.lens_cache.move_to_end(cache_key)
            self.lens.update(image=self.lens_cache[cache_key],count=self.lens["total"])
        elif stitched:
            self._cancel_detail()
            self._next_lens_tile()
        else:
            self.lens_job = c.loader.pool.submit(self._read_external_lens, external, box)
            self.lens_job.add_done_callback(self._external_done(serial))
        c.update()

    @staticmethod
    def _read_external_lens(source, box):
        image = source.image_region(box, linear_premultiplied=False)
        return image.convertedToColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))

    def _external_done(self, serial):
        def notify(job):
            if not self.closed and not job.cancelled():
                self.lens_ready.emit(serial, job)
        return notify

    def _external_lens_ready(self, serial, job):
        if not self.lens or self.lens["serial"] != serial or job is not self.lens_job:
            return
        self.lens_job = None
        if not self._external_source():
            self._release()
            return
        error = job.exception()
        if error or job.result().isNull():
            self.lens["failed"] = True
            if error:
                self.host.notice(str(error))
        else:
            self.lens["image"] = job.result()
            self.lens["count"] = 1
            self._remember_lens()
        self.canvas.update()

    def _remember_lens(self):
        lens = self.lens
        if lens["count"] != lens["total"]:
            return
        self.lens_cache[lens["cache_key"]] = lens["image"]
        while len(self.lens_cache) > 16 or sum(im.sizeInBytes() for im in self.lens_cache.values()) > 24<<20:
            self.lens_cache.popitem(last=False)

    def _next_lens_tile(self):
        box = next(self.lens["parts"], None)
        if box is not None:
            self._request("tile", "lens", dict(box=box), self.lens["serial"])

    def _paint_lens(self, painter):
        lens = self.lens
        if not lens:
            return
        rect = lens["rect"]
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        circle = QPainterPath()
        circle.addEllipse(rect)
        painter.setClipPath(circle)
        painter.fillRect(rect, QColor("#121315"))
        if lens["count"]:
            l, t, r, b = lens["box"]
            x, y = lens["origin"]
            scale = lens["scale"]
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(QRectF(rect.x() + (l - x) * scale, rect.y() + (t - y) * scale,
                                     (r - l) * scale, (b - t) * scale), lens["image"])
        done, total = lens["count"], lens["total"]
        label = ("原片读取失败" if lens["failed"] else "50%" if done == total
                 else f"正在读取原片 {done}/{total}")
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(rect.adjusted(0, 0, 0, -7), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, label)
        painter.setClipping(False)
        painter.setPen(QPen(QColor("#b9bcbe"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(rect)
        painter.restore()

    def _blank(self, point):
        # Coordinates are logical Qt pixels. Use the displayed overview, not
        # just its bounding box: circular projections have transparent corners.
        c = self.canvas
        loader = c.loader
        src = loader.source
        if (not self._context() or self.changing or self.host.task or self.host.pano_pin < 0
                or not src or loader.loading or loader.problem or tuple(src.uid) != self.identity
                or not c.rect().contains(point.toPoint())):
            return False
        x, y = c.image_point("file", point)
        if not (0 <= x < src.width and 0 <= y < src.height):
            return True
        image = src.overview
        return image.pixelColor(int(x * image.width() / src.width),
                                int(y * image.height() / src.height)).rgba64().alpha() == 0

    def _release(self):
        self.blank_press = None
        self.hold_timer.stop()
        self.anchor = None
        self.pending.pop("lens", None)
        if self.active and self.active[1] == "lens":
            self._cancel_active()
        if self.lens_job:
            self.lens_job.cancel()
            self.lens_job = None
        if self.lens:
            self.lens = None
            self.canvas.update()
            self.detail_timer.start(180)

    def eventFilter(self, target, event):
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._release()
            if not event.modifiers() and self._blank(event.position()):
                self.blank_press = event.position()
            if (getattr(self.host, "preferences", {}).get("press_loupe", True)
                    and (self._context() or self._external_source()) and not event.modifiers()
                    and not self.changing and not self.host.task):
                self.anchor = event.position()
                self.hold_timer.start()
        elif kind == QEvent.Type.MouseMove:
            if self.blank_press is not None and (event.position() - self.blank_press).manhattanLength() >= 2:
                self.blank_press = None
            if self.anchor and (event.position() - self.anchor).manhattanLength() >= QApplication.startDragDistance():
                self._release()
        elif kind == QEvent.Type.MouseButtonRelease:
            if (self.blank_press is not None and self.lens is None and not event.modifiers()
                    and event.button() == Qt.MouseButton.LeftButton
                    and (event.position() - self.blank_press).manhattanLength() < 2
                    and self.canvas.drag and self.canvas.drag[0] == 'pan' and self._blank(event.position())):
                from real_source import clear_pano_selection
                clear_pano_selection(self.host)
            self._release()
        elif kind in (QEvent.Type.MouseButtonDblClick, QEvent.Type.Wheel, QEvent.Type.Hide,
                      QEvent.Type.FocusOut, QEvent.Type.UngrabMouse, QEvent.Type.Resize):
            self._release()
        return False

    def close(self):
        self.closed = True
        self._release()
        self.origin.close()
        for timer in (self.proxy_timer, self.detail_timer, self.hold_timer, self.preload_timer,self.spin_timer,self.detail_watch):
            timer.stop()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self._cancel_active()
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(400):
                self.process.kill()
                self.process.waitForFinished(400)
