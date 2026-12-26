"""Material and meteor task execution for the desktop."""
from meteor_align.i18n import tr
import codecs
import json

from PyQt5 import QtCore, QtWidgets

from .application.processing_tasks import ProcessingThread
from .preparation_flow import PreparationFlow


class ProcessingController(QtCore.QObject):
    def __init__(self, controller):
        super().__init__(controller)
        self.controller = controller
        self.session = controller.session
        self.window = controller.window
        self.worker = None
        self.process = None
        self.request = None
        self.launch = None
        self.stopping = False
        self._decoder = None
        self._tail = ""
        self._line_buffer = ""
        self._process_error = ""
        self._kill_timer = QtCore.QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._kill)
        self.flow = PreparationFlow(self)
        self.window.classify_materials_requested.connect(self.flow.recheck_classification)
        self.window.review_classifications_requested.connect(self.flow.review_materials)
        self.window.cancel_processing_requested.connect(self.cancel)
        self.window.material_role_requested.connect(self.set_role)

    def start(self, kind, purpose="base", settings=None, resume_record=None, source_ids=None):
        if self.controller.busy or self.session.path is None:
            return False
        try:
            request = self.session.create_processing_request(kind, purpose=purpose, settings=settings)
            if kind == "classify" and source_ids is not None:
                request["snapshot"]["sources"] = [
                    source for source in request["snapshot"]["sources"] if source["id"] in source_ids
                ]
                if not request["snapshot"]["sources"]:
                    return False
            if resume_record is not None:
                from .backend.tasks import resume_request
                request = resume_request(request, resume_record)
            self.controller.tasks.begin(kind, resumed_from=resume_record["id"] if resume_record else None)
        except Exception as error:
            self.window.show_error(str(error))
            return False
        self.request = request
        self.export_percent = 1
        self.launch = None
        self.stopping = False
        self.controller.busy = True
        self.window.show_error("")
        self.window.set_processing_state(True, message={
            "classify": tr("正在自动分类…"), "settings": tr("正在读取照片定位参数…"),
            "solve": tr("正在自动定位…"),
            "meteor_detect": tr("正在自动标记亮轨迹候选并核验映射…"),
            "meteor_adopt": tr("正在核验并采用保留候选…"),
            "meteor_preview": tr("正在生成流星检查预览…"),
            "export_inspect": tr("正在核验正式输出规格与范围…"),
            "export_preview": tr("正在生成输出检查预览…"),
            "export_run": tr("正在生成并核验正式成品…"),
        }.get(kind, "正在处理…"))
        if kind.startswith("export_"):
            self.window.set_export_task_result({"kind": kind, "state": "running"})
        self._run(lambda progress, cancelled: self.session.run_processing_request(
            request, progress=progress, cancelled=cancelled,
        ))
        return True

    def _run(self, action):
        worker = ProcessingThread(action, self)
        self.worker = worker
        worker.progress.connect(self._progress)
        worker.finished.connect(self._finished)
        worker.start()

    @QtCore.pyqtSlot(int, int, str)
    def _progress(self, done, total, message):
        if self.request and self.request["kind"] == "export_run":
            if total > 0:
                self.export_percent = max(self.export_percent, min(99, done*100//total))
            done, total = self.export_percent, 100
        self.controller.tasks.progress(done, total,
                                       tr("正在停止，等待当前步骤结束…") if self.stopping else message,
                                       self.stopping)
        self.window.set_processing_state(
            True, done, total,
            tr("正在停止，等待当前步骤结束…") if self.stopping else message,
            stopping=self.stopping,
        )

    @QtCore.pyqtSlot()
    def _finished(self):
        worker = self.worker
        if worker is None or self.sender() is not worker:
            return
        worker.wait()
        self.worker = None
        result, error = worker.result, worker.error
        worker.deleteLater()
        if error:
            self._complete({"kind": self.request["kind"], "state": "failed", "message": error})
        elif result and result.get("state") == "launch":
            if self.stopping:
                self._complete({"kind": self.request["kind"], "state": "cancelled", "message": tr("任务已取消。"),
                                "staging_directory": result.get("staging_directory")})
            else:
                self._launch(result)
        else:
            self._complete(result or {"kind": self.request["kind"], "state": "failed",
                                      "message": tr("任务没有返回结果。")})

    def _launch(self, result):
        self.launch = result
        try:
            self.controller.tasks.launched(result)
        except Exception as error:
            self._complete({"kind": self.request["kind"], "state": "failed",
                            "message": tr("无法保存任务启动记录：{error}", error=error)})
            return
        spec = result["process"]
        process = QtCore.QProcess(self)
        self.process = process
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        for key, value in spec.get("environment", {}).items():
            environment.insert(str(key), str(value))
        environment.insert("PYTHONIOENCODING", "utf-8")
        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(spec["working_directory"])
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._tail = ""
        self._line_buffer = ""
        self._process_error = ""
        process.readyReadStandardOutput.connect(self._read_output)
        process.errorOccurred.connect(self._process_failed)
        process.finished.connect(self._process_finished)
        process.start(spec["program"], spec["arguments"])

    def _read_output(self):
        if self.process is None:
            return
        chunk = self._decoder.decode(bytes(self.process.readAllStandardOutput()))
        self._tail = (self._tail + chunk)[-8192:]
        self._line_buffer += chunk
        lines = self._line_buffer.split("\n")
        self._line_buffer = lines.pop()[-8192:]
        for line in lines:
            line = line.strip()
            if not line:
                continue
            prefix = next((p for p in ("METEOR_FRAME ", "@@FLOW ", "@@RENDER ") if line.startswith(p)), None)
            if prefix:
                try:
                    event = json.loads(line[len(prefix):])
                    self._progress(int(event.get("done", 0)), int(event.get("total", 0)),
                                   str(event.get("message") or event.get("stage") or event.get("state") or tr("正在处理…")))
                    continue
                except (ValueError, TypeError, AttributeError):
                    pass
            self._progress(0, 0, line[-240:])

    def _process_failed(self, error):
        if self.process is None:
            return
        self._process_error = self.process.errorString()
        if error == QtCore.QProcess.FailedToStart:
            self._process_finished(-1, QtCore.QProcess.CrashExit)

    def _process_finished(self, exit_code, exit_status):
        process = self.process
        if process is None:
            return
        self._kill_timer.stop()
        self._read_output()
        self.process = None
        process.deleteLater()
        request, launch = self.request, self.launch
        failed = self._process_error or self._tail[-1800:]

        def collect(progress, cancelled):
            result = self.session.collect_processing_result(
                request, launch,
                exit_code if exit_status == QtCore.QProcess.NormalExit and not self._process_error else -1,
                self.stopping or cancelled(),
            )
            if result.get("state") == "failed" and failed:
                result["message"] = f"{result.get('message', '任务失败。')}\n{failed}"
            return result

        self._run(collect)

    @QtCore.pyqtSlot()
    def cancel(self):
        if not self.controller.busy or self.request is None:
            return
        self.stopping = True
        if self.worker is not None:
            self.worker.cancelled.set()
        if self.process is not None:
            self.process.terminate()
            self._kill_timer.start(1500)
        self._progress(0, 0, "")

    def _kill(self):
        if self.process is not None and self.process.state() != QtCore.QProcess.NotRunning:
            self.process.kill()

    def _complete(self, result):
        request = self.request
        kind = request["kind"]
        halt_chain = self.stopping
        current = (kind != "meteor_preview" or self.controller.meteors.is_current(request))
        if kind == "export_preview":
            current = self.controller.exports.is_current(request)
        # Cancellation can arrive after computation finishes but before Qt
        # delivers finished. Recheck at the GUI publication boundary.
        if self.stopping and result.get("state") not in ("cancelled", "stale"):
            result = dict(result, state="cancelled", partial=kind in ("classify", "solve"),
                          message=tr("任务已停止；已完成的分类或定位结果已核对保留。")
                          if kind in ("classify", "solve") else tr("任务已取消。"))
            if kind not in ("classify", "solve"):
                result.pop("recipe", None)
        try:
            # Completed classifications/solutions may survive cancellation;
            # the session validates each input before publishing that subset.
            result = self.session.apply_processing_result(request, result)
            self.controller._refresh()
            if current and result.get("state") in ("failed", "blocked"):
                self.window.show_error(result.get("message", "任务未完成，请检查素材。"))
        except Exception as error:
            halt_chain = True
            result = {"kind": kind, "state": "failed", "message": str(error)}
            if current:
                self.window.show_error(str(error))
        finally:
            self.controller.busy = False
            self.request = None
            if kind == "export_run" and result.get("state") == "completed":
                self.window.progress_overlay.finish_progress(True, tr("正式导出已完成"))
            self.controller.tasks.finish(result)
            self.window.set_processing_state(False, message=result.get("message", tr("处理结束。"))
                                             if current else tr("正在切换查看预览…"))
        if kind.startswith("export_"):
            self.controller.exports.completed(request, result)
        elif kind.startswith("meteor_"):
            self.controller.meteors.completed(request, result)
        handled = self.flow.completed(request, result, halt=halt_chain)
        if kind in ("classify", "solve") and not handled:
            items = result.get("items", [])
            failed = [item for item in items if item.get("state") == "failed"]
            if failed:
                name = tr("分类") if kind == "classify" else tr("定位")
                self.window.set_processing_state(
                    False, message=tr("{v0} {v1} 张{name}未完成，可查看原因。", v0=result.get('message', ''), v1=len(failed), name=name),
                )
                self.controller._show_import_issues(
                    [{"path": item.get("path") or item.get("id", ""),
                      "reason": item.get("message", "处理失败")} for item in failed],
                    title=tr("{name}未完成的素材", name=name), caption_text=tr("以下素材未完成本次处理，请按原因检查后重试。"),
                )
        if kind == "settings" and not handled and result.get("state") == "completed":
            settings = self.flow.prompt_settings(result.get("settings", {}))
            if settings is not None and request["token"] is self.session.material_token:
                self.start("solve", request["purpose"], settings)
        self.flush_pending()

    def flush_pending(self):
        if hasattr(self.controller, "meteors"):
            QtCore.QTimer.singleShot(0, self.controller.meteors.flush)
        if hasattr(self.controller, "exports"):
            QtCore.QTimer.singleShot(0, self.controller.exports.flush)

    def set_role(self, source_id, role):
        if self.controller.busy:
            return
        try:
            self.session.set_material_role(source_id, role)
            self.controller._refresh()
        except Exception as error:
            self.window.show_error(str(error))
