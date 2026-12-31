"""Run with the frozen interpreter, private LOCALAPPDATA and a real 1.3.1 test copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep
from unittest.mock import patch
from zipfile import ZipFile

os.environ["QT_QPA_PLATFORM"]="offscreen"
import main
from PyQt6.QtCore import QPointF, Qt, QMimeData, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import QFileDialog, QMessageBox
import processing
import project_package
from device import Device
from app_runtime import BUNDLED, STORE


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def test(old,folder):
    assert BUNDLED and STORE.resolve().is_relative_to(folder.resolve())
    assert old.is_file() and old.parent==folder and not processing.is_portable_project(old)
    before=digest(old)
    app=main.application()
    win=main.Window()
    errors=[]
    previous=sys.excepthook
    sys.excepthook=lambda kind,error,tb: errors.append(repr(error))
    win.show()
    def wait(predicate):
        end=monotonic()+90
        while monotonic()<end:
            app.processEvents()
            if errors or win.last_error:raise RuntimeError((errors,win.last_error))
            if predicate():return
            sleep(.01)
        raise TimeoutError(win.status)
    def drop(paths):
        mime=QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
        pos=win.rect().center()
        args=(Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
        for event in (QDragEnterEvent(pos,*args),QDropEvent(QPointF(pos),*args)):
            app.sendEvent(win.windowHandle(),event)
        return event.isAccepted()
    def fail(*args,**kwargs):
        raise RuntimeError(str(args[-1]))
    QMessageBox.warning=QMessageBox.critical=fail
    win.confirm_leave=lambda:True
    try:
        wait(lambda:win.canvas.gpu and win.canvas.gpu.frames)
        original=Device.read
        def lose_first(device,*args,**kwargs):
            Device.read=original
            raise OSError("test readback device removal")
        with patch.object(Device,"read",lose_first):
            win.canvas.repaint()
            wait(lambda:win.warp and win.canvas.gpu.warp)
        assert not win.canvas.last_error
        identity=int(win.winId())
        assert not drop([old,old])
        assert drop([old])
        wait(lambda:not win.task)
        assert win.doc['photos'] and win.doc['package']['source'] and win.last_save is None
        originals={Path(p['path']):digest(Path(p['path'])) for p in win.doc['photos']}
        assert len(originals)==8
        target=folder/"首次保存.mcproj"
        start=win.doc['strength']
        with patch.object(QFileDialog,'getSaveFileName',return_value=(str(target),'')) as pick:
            win.save_project()
            pick.assert_called_once()
        assert win.saving
        win.doc['strength']=start+1 if start<100 else start-1
        wait(lambda:not win.saving)
        assert win.last_save==target and win.doc!=win.saved_doc
        assert processing.restore(target)['strength']==start
        with patch.object(QFileDialog,'getSaveFileName',return_value=(str(old),'')):
            win.save_legacy_copy()
        assert not win.task and digest(old)==before
        win.save_project()
        wait(lambda:not win.saving)
        assert win.doc==win.saved_doc
        try:
            project_package.ProjectLock(target)
        except ValueError:pass
        else:raise AssertionError('second writer accepted')
        win.new_processing()
        moved=folder/'移动位置'/'已搬迁工程.mcproj'
        moved.parent.mkdir()
        target.rename(moved)
        assert drop([moved]) and win.last_save==moved
        assert win.doc['strength']!=start
        compatible=folder/'兼容副本.mcproj'
        with patch.object(QFileDialog,'getSaveFileName',return_value=(str(compatible),'')):
            win.save_legacy_copy()
        wait(lambda:not win.task)
        assert compatible.is_file() and digest(old)==before
        with ZipFile(compatible) as package:
            assert json.loads(package.read('manifest.json'))['app_version']=='1.3.1'
        assert int(win.winId())==identity and all(digest(p)==v for p,v in originals.items())
        print("PASS real originals, read-only migration, Save As, concurrent edit, reopen, drop, old copy, WARP",flush=True)
    finally:
        sys.excepthook=previous
        win.close()
        app.processEvents()
        processing.drain()
        assert not list(folder.rglob('.meteorcraft-lab-*.lock')),list(folder.rglob('.meteorcraft-lab-*.lock'))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('copy',type=Path)
    args=parser.parse_args()
    test(args.copy,args.copy.parent)
