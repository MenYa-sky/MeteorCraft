"""Sequence material classification, review and catalogue positioning."""

from meteor_align.i18n import tr
from PyQt5 import QtWidgets

from .backend.preparation import material_role
from .ui.classification_review import ClassificationReview


class PreparationFlow:
    def __init__(self, processing):
        self.processing = processing
        self.controller = processing.controller
        self.session = processing.session
        self.window = processing.window
        self._token = None
        self._purpose = "base"
        self._mode = ""
        self._stage = ""

    def _begin(self, mode, purpose):
        if self.controller.busy or self._token is not None or self.session.path is None:
            return False
        self._token = self.session.material_token
        self._purpose = purpose
        self._mode = mode
        return True

    def _end(self):
        self._token = None
        self._stage = ""

    def _run(self, kind, *, source_ids=None, settings=None):
        self._stage = kind
        if self._token is self.session.material_token and self.processing.start(
            kind, self._purpose, settings=settings, source_ids=source_ids,
        ):
            return
        self._end()

    def _sources(self, source_ids=None):
        key = f"{self._purpose}_enabled"
        project = self.session.project or {}
        return [
            source for source in project.get("sources", [])
            if source.get("usage") in (self._purpose, "both")
            and source.get(key, source.get("enabled", True))
            and (source_ids is None or source["id"] in source_ids)
        ]

    def _pending(self, source_ids=None):
        return [source for source in self._sources(source_ids)
                if material_role(source) == "unclassified"]

    def classify_import(self, purpose, source_ids):
        if purpose != "meteor" or not self._begin("import", purpose):
            return
        pending = {source["id"] for source in self._pending(source_ids)
                   if source.get("role_confirmed_by") != "user"}
        if pending:
            self._run("classify", source_ids=pending)
        else:
            self._end()

    def recheck_classification(self, purpose):
        if purpose == "meteor" and self._begin("recheck", purpose):
            self._run("classify")

    def review_materials(self, purpose):
        if purpose == "meteor" and self._begin("review", purpose):
            self._classify_or_review()

    def _classify_or_review(self):
        pending = self._pending()
        missing = {source["id"] for source in pending
                   if not source.get("classification_suggestion") and source.get("role_confirmed_by") != "user"}
        if missing:
            self._run("classify", source_ids=missing)
        else:
            self._review_and_end(pending)

    def _review_and_end(self, candidates):
        try:
            if candidates:
                self._review(candidates)
        finally:
            self._end()

    def _review(self, sources):
        self.controller.busy = True
        try:
            dialog = ClassificationReview(self.session, self._token, sources, self.window)
            try:
                dialog.exec_()
            finally:
                dialog.deleteLater()
        finally:
            self.controller.busy = False
            self.controller._refresh()
            self.processing.flush_pending()

    def prompt_settings(self, settings):
        from .ui.dialogs import SolverSettingsDialog
        self.controller.busy = True
        try:
            dialog = SolverSettingsDialog(settings, self.window)
            try:
                return dialog.result_settings() if dialog.exec_() == QtWidgets.QDialog.Accepted else None
            finally:
                dialog.deleteLater()
        finally:
            self.controller.busy = False

    def completed(self, request, result, *, halt=False):
        if self._token is None or request["token"] is not self._token or request["kind"] != self._stage:
            return False
        if halt or self._token is not self.session.material_token or result.get("state") in ("cancelled", "stale"):
            self._end()
            return True
        kind = request["kind"]
        if kind == "classify" and result.get("state") == "completed":
            review_ids = {item["id"] for item in result.get("items", []) if item.get("state") == "review"}
            failed = [item for item in result.get("items", []) if item.get("state") == "failed"]
            if failed:
                details = "\n".join(tr("{v0}：{v1}", v0=item['id'], v1=item['message']) for item in failed)
                self.window.show_error(tr("{v0} 张照片未能自动分类。请检查文件或人工确认类型。\n{details}", v0=len(failed), details=details))
            candidates = self._pending() if self._mode == "review" else self._pending(review_ids)
            self._review_and_end(candidates)
        elif kind == "settings" and result.get("state") == "completed":
            self._use_settings(result)
        elif kind == "solve" and self._mode == "position":
            self._end()
            return False
        else:
            self._end()
        return True

    def _use_settings(self, result):
        settings = result["settings"]
        if result.get("missing"):
            settings = self.prompt_settings(settings)
            if settings is None:
                self._end()
                return
        self._run("solve", settings=settings)
