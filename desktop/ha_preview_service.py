"""An isolated, reusable Hα preview process for one workbench session."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4

# The Windows launcher starts scripts with -I.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from processing import BASELINE, ROOT, WORK, adopted_doc, read_result, verify, write_json


_JOB_NAME = re.compile(r"[0-9a-f]{32}")


class PreviewServiceError(RuntimeError):
    """The service stopped before it could return a completed request."""


class _Request:
    def __init__(self, service, folder):
        self.service = service
        self.id = folder.name
        self.kind = "ha_preview"
        self.folder = folder
        self.cancelled = False

    def cancel(self):
        (self.folder / "cancel").touch()
        self.cancelled = True

    def finish(self):
        try:
            result = read_result(self.folder)
        except FileNotFoundError:
            if self.service.process.poll() is None:
                return None
            raise PreviewServiceError("Hα 预览进程已退出") from None
        if self.cancelled:
            raise InterruptedError("Hα 预览已取消")
        return result


class PreviewService:
    def __init__(self):
        self.folder = WORK / ("ha-live-" + uuid4().hex)
        self.folder.mkdir(parents=True)
        from preferences import configure,read,worker_limit
        prefs=read()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                   TEMP=str(self.folder), TMP=str(self.folder),
                   METEOR_CACHE_ROOT=str(WORK / "backend"),
                   METEOR_CONFIG_HOME=configure(self.folder,prefs),
                   METEOR_PROJECT_DATA=str(self.folder), OMP_NUM_THREADS=str(worker_limit(prefs)), OPENBLAS_NUM_THREADS="1")
        exe = Path(sys.executable).with_name("python.exe")
        script = ROOT / "desktop" / "ha_preview_service.py"
        with (self.folder / "run.log").open("wb") as log:
            self.process = subprocess.Popen([str(exe), "-I", "-B", "-X", "utf8", "-u", str(script)],
                                            cwd=self.folder, env=env, stdin=subprocess.PIPE,
                                            stdout=log, stderr=subprocess.STDOUT,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
        from processing import track
        track(self.process)

    def submit(self, doc, **args):
        if self.process.poll() is not None:
            raise PreviewServiceError("Hα 预览进程已退出")
        folder = WORK / uuid4().hex
        folder.mkdir()
        write_json(folder / "request.json", dict(kind="ha_preview", doc=doc, args=args))
        request = _Request(self, folder)
        try:
            self.process.stdin.write((folder.name + "\n").encode("ascii"))
            self.process.stdin.flush()
        except (OSError, ValueError):
            # Return this request so the caller owns cleanup and can use its
            # ordinary process-failure fallback path.
            self.close()
        return request

    def close(self):
        try:
            self.process.stdin.close()
        except (OSError, ValueError):
            pass


def serve():
    import processing_worker as worker
    import ha_registration
    from resources import activate

    api = None
    active_resources = None
    root = WORK.resolve()
    for line in sys.stdin.buffer:
        token = line.decode("ascii").strip()
        if not _JOB_NAME.fullmatch(token):
            continue
        folder = WORK / token
        if folder.is_symlink() or folder.resolve().parent != root:
            continue
        worker.job = worker.out = folder
        try:
            request = json.loads((folder / "request.json").read_bytes())
            original = request["doc"]
            if original["engine"] != BASELINE or request["kind"] != "ha_preview":
                raise ValueError("Hα 预览请求或引擎版本无效")
            worker.check()
            if api is None:
                worker.progress("正在校验处理组件")
                api = worker.backend()
            doc = adopted_doc(original)
            stars = (doc["base"] or {}).get("origin") == "pano"
            if active_resources is None or (stars and not active_resources):
                activate(stars=stars)
                active_resources = stars
            inputs = ha_registration.preview(doc, api, worker, **request["args"])
            worker.check()
            for row in inputs:
                verify(row)
            write_json(folder / "result.json",
                       dict(base=doc["base"], ha=doc["ha"], _ha_preview=doc["_ha_preview"]))
        except Exception as exc:
            write_json(folder / "result.json", dict(error=str(exc) or type(exc).__name__))


if __name__ == "__main__":
    serve()
